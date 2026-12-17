"""Production UV-free AnyHair flow network and shared mesh packing helpers.

The network is deliberately built from ordinary PyTorch operators so the exported
graph remains usable by ONNX Runtime 17/18.  The NumPy packer at the bottom is
also used by training and real-mesh inference; keeping it here prevents the two
paths from drifting apart.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


class SerializedWindowBlock(nn.Module):
    """Shifted serialized attention with learned 3-D relative positional bias."""

    def __init__(self, dim: int, window: int, heads: int = 5, shift: int = 0) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.window = int(window)
        self.shift = int(shift)
        self.heads = int(heads)
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.pos_mlp = nn.Sequential(nn.Linear(3, dim // 2), nn.GELU(), nn.Linear(dim // 2, dim))
        self.relative_mlp = nn.Sequential(nn.Linear(3, 24), nn.GELU(), nn.Linear(24, heads))
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: Tensor, pos: Tensor, point_mask: Tensor) -> Tensor:
        b, n, c = x.shape
        point_mask_f = point_mask.to(dtype=x.dtype)
        residual = self.norm1(x + self.pos_mlp(pos))
        x = residual
        if self.shift:
            x = torch.roll(x, shifts=-self.shift, dims=1)
            pos = torch.roll(pos, shifts=-self.shift, dims=1)
            point_mask_f = torch.roll(point_mask_f, shifts=-self.shift, dims=1)

        # Always pad. This avoids tensor-dependent Python branches in tracing;
        # the normal packer uses N divisible by 32/64/128 by default.
        pad = (self.window - n % self.window) % self.window
        x = F.pad(x, (0, 0, 0, pad))
        pos = F.pad(pos, (0, 0, 0, pad))
        point_mask_f = F.pad(point_mask_f, (0, pad))
        nw = x.shape[1] // self.window
        bw = b * nw
        xw = x.reshape(bw, self.window, c)
        pw = pos.reshape(bw, self.window, 3)
        mw = point_mask_f.reshape(bw, self.window)

        qkv = self.qkv(xw).reshape(bw, self.window, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        relative = pw.unsqueeze(2) - pw.unsqueeze(1)
        relative = self.relative_mlp(relative).permute(0, 3, 1, 2)
        logits = logits + relative
        logits = logits + (1.0 - mw[:, None, None, :]) * -10000.0
        attn = torch.softmax(logits, dim=-1)
        y = torch.matmul(attn, v).transpose(1, 2).reshape(bw, self.window, c)
        y = self.proj(y).reshape(b, nw * self.window, c)[:, :n]
        if self.shift:
            y = torch.roll(y, shifts=self.shift, dims=1)
        y = y * point_mask.to(dtype=y.dtype).unsqueeze(-1)
        z = residual + y
        z = z + self.ff(self.norm2(z))
        return z * point_mask.to(dtype=z.dtype).unsqueeze(-1)


class EdgeAggregationStage(nn.Module):
    """Order-invariant edge messages and symmetric residual scatter-add."""

    def __init__(self, dim: int, edge_dim: int) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(dim * 2 + edge_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.node_norm = nn.LayerNorm(dim)
        self.node_ff = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: Tensor, edge_index: Tensor, edge_geom: Tensor, edge_mask: Tensor) -> tuple[Tensor, Tensor]:
        ia = edge_index[..., 0].long()
        ib = edge_index[..., 1].long()
        xa = torch.gather(x, 1, ia.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        xb = torch.gather(x, 1, ib.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        edge_latent = self.edge_mlp(torch.cat((xa + xb, torch.abs(xa - xb), edge_geom), -1))
        edge_latent = edge_latent * edge_mask.to(dtype=x.dtype).unsqueeze(-1)

        endpoint_ids = torch.cat((ia, ib), dim=1)
        endpoint_messages = torch.cat((edge_latent, edge_latent), dim=1)
        endpoint_valid = torch.cat((edge_mask, edge_mask), dim=1).to(dtype=x.dtype)
        endpoint_messages = endpoint_messages * endpoint_valid.unsqueeze(-1)
        expanded = endpoint_ids.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        messages = torch.zeros_like(x).scatter_add(1, expanded, endpoint_messages)
        degree = torch.zeros((x.shape[0], x.shape[1], 1), dtype=x.dtype, device=x.device)
        degree = degree.scatter_add(1, endpoint_ids.unsqueeze(-1), endpoint_valid.unsqueeze(-1))
        x = x + messages / (degree + 1.0)
        x = x + self.node_ff(self.node_norm(x))
        return x, edge_latent


class EdgeAggregation(nn.Module):
    """Two-stage symmetric edge aggregation used by the production model."""

    def __init__(self, dim: int, edge_dim: int) -> None:
        super().__init__()
        self.stages = nn.ModuleList([EdgeAggregationStage(dim, edge_dim), EdgeAggregationStage(dim, edge_dim)])

    def forward(self, x: Tensor, edge_index: Tensor, edge_geom: Tensor, edge_mask: Tensor) -> tuple[Tensor, Tensor]:
        edge_latent = torch.zeros(
            (x.shape[0], edge_index.shape[1], x.shape[-1]), dtype=x.dtype, device=x.device
        )
        for stage in self.stages:
            x, edge_latent = stage(x, edge_index, edge_geom, edge_mask)
        return x, edge_latent


class AnyHairFlowNet(nn.Module):
    """PTv3-Lite v2 style UV-free flow/cut predictor."""

    def __init__(
        self,
        geom_dim: int = 13,
        edge_dim: int = 3,
        width: int = 160,
        num_blocks: int = 6,
        heads: int = 5,
    ) -> None:
        super().__init__()
        if num_blocks not in (4, 5, 6):
            raise ValueError("num_blocks must be 4, 5, or 6")
        self.config = {
            "geom_dim": int(geom_dim),
            "edge_dim": int(edge_dim),
            "width": int(width),
            "num_blocks": int(num_blocks),
            "heads": int(heads),
        }
        self.input = nn.Sequential(nn.Linear(6 + geom_dim, width), nn.LayerNorm(width), nn.GELU())
        schedule = [(32, 0), (32, 16), (64, 0), (64, 32), (128, 0), (128, 64)][:num_blocks]
        self.blocks = nn.ModuleList([SerializedWindowBlock(width, w, heads, s) for w, s in schedule])
        self.edge = EdgeAggregation(width, edge_dim)
        hidden = max(width // 2, 32)
        self.flow_head = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 3))
        self.conf_head = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.cut_head = nn.Sequential(nn.Linear(width + 2 + edge_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(
        self,
        pos: Tensor,
        normal: Tensor,
        geom_feats: Tensor,
        edge_index: Tensor,
        edge_geom: Tensor,
        point_mask: Tensor | None = None,
        edge_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if point_mask is None:
            point_mask = torch.ones(pos.shape[:2], dtype=pos.dtype, device=pos.device)
        if edge_mask is None:
            edge_mask = torch.ones(edge_index.shape[:2], dtype=pos.dtype, device=pos.device)
        point_mask_f = point_mask.to(dtype=pos.dtype)
        edge_mask_f = edge_mask.to(dtype=pos.dtype)
        x = self.input(torch.cat((pos, normal, geom_feats), -1)) * point_mask_f.unsqueeze(-1)
        for block in self.blocks:
            x = block(x, pos, point_mask_f)
        x, edge_latent = self.edge(x, edge_index, edge_geom, edge_mask_f)

        n = F.normalize(normal, dim=-1, eps=1e-6)
        flow = self.flow_head(x)
        flow = flow - n * (flow * n).sum(-1, keepdim=True)
        flow = F.normalize(flow, dim=-1, eps=1e-6) * point_mask_f.unsqueeze(-1)
        confidence = torch.sigmoid(self.conf_head(x)) * point_mask_f.unsqueeze(-1)

        ia = edge_index[..., 0].long()
        ib = edge_index[..., 1].long()
        flow_a = torch.gather(flow, 1, ia.unsqueeze(-1).expand(-1, -1, 3))
        flow_b = torch.gather(flow, 1, ib.unsqueeze(-1).expand(-1, -1, 3))
        flow_dot = (flow_a * flow_b).sum(-1, keepdim=True)
        flow_delta = torch.linalg.vector_norm(flow_a - flow_b, dim=-1, keepdim=True)
        cut_logits = self.cut_head(torch.cat((edge_latent, flow_dot, flow_delta, edge_geom), -1))
        return flow, confidence, cut_logits * edge_mask_f.unsqueeze(-1)


def _masked_mean(value: Tensor, mask: Tensor) -> Tensor:
    mask = mask.to(dtype=value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def flow_loss(
    pred_flow: Tensor,
    gt_flow: Tensor,
    pred_confidence: Tensor,
    pred_cut: Tensor,
    gt_cut: Tensor,
    convex_ridge: Tensor | None = None,
    point_mask: Tensor | None = None,
    edge_mask: Tensor | None = None,
) -> Tensor:
    """FP32-safe masked flow/cut objective with explicit hard-flip suppression."""

    with torch.amp.autocast(device_type=pred_flow.device.type, enabled=False):
        pred_flow_f = pred_flow.float()
        gt_flow_f = F.normalize(gt_flow.float(), dim=-1, eps=1e-6)
        pred_conf_f = pred_confidence.float()
        pred_cut_f = pred_cut.float()
        gt_cut_f = gt_cut.float()
        pm = torch.ones(pred_flow_f.shape[:2], device=pred_flow.device) if point_mask is None else point_mask.float()
        em = torch.ones(pred_cut_f.shape[:2], device=pred_cut.device) if edge_mask is None else edge_mask.float()
        pvm = pm.unsqueeze(-1)
        evm = em.unsqueeze(-1)

        cosine = (pred_flow_f * gt_flow_f).sum(-1, keepdim=True).clamp(-1.0, 1.0)
        angular = 1.0 - cosine
        hard_flip = torch.relu(-cosine) * 2.0
        angular_loss = _masked_mean(angular + hard_flip, pvm)
        confidence_target = (cosine > 0.5).float().detach()
        confidence_loss = _masked_mean(
            F.binary_cross_entropy(pred_conf_f.clamp(1e-5, 1.0 - 1e-5), confidence_target, reduction="none"),
            pvm,
        )

        bce = F.binary_cross_entropy_with_logits(pred_cut_f, gt_cut_f, reduction="none")
        prob = torch.sigmoid(pred_cut_f)
        pt = prob * gt_cut_f + (1.0 - prob) * (1.0 - gt_cut_f)
        alpha = 0.25 * gt_cut_f + 0.75 * (1.0 - gt_cut_f)
        focal = alpha * (1.0 - pt).pow(2.0) * bce
        cut_loss = _masked_mean(focal, evm)
        loss = angular_loss + 0.20 * confidence_loss + 0.60 * cut_loss
        if convex_ridge is not None:
            loss = loss + 0.25 * _masked_mean(prob * convex_ridge.float(), evm)
        return loss


# ---------------------------------------------------------------------------
# Shared deterministic NumPy packer used by train.py and infer.py.


def morton3d_codes(points: np.ndarray, bits: int = 21) -> np.ndarray:
    """Return stable 3-D Morton/Z-order codes for normalized points."""

    p = np.asarray(points, np.float64)
    if len(p) == 0:
        return np.empty((0,), dtype=np.uint64)
    lo, hi = p.min(0), p.max(0)
    q = np.rint((p - lo) / np.maximum(hi - lo, 1e-12) * ((1 << bits) - 1)).astype(np.uint64)
    code = np.zeros(len(q), dtype=np.uint64)
    for bit in range(bits):
        code |= ((q[:, 0] >> bit) & 1) << (3 * bit)
        code |= ((q[:, 1] >> bit) & 1) << (3 * bit + 1)
        code |= ((q[:, 2] >> bit) & 1) << (3 * bit + 2)
    return code


def _as_column(value: np.ndarray, length: int) -> np.ndarray:
    a = np.asarray(value, np.float32).reshape(-1, 1)
    if len(a) < length:
        out = np.zeros((length, 1), np.float32)
        out[: len(a)] = a
        return out
    return a[:length]


def _default_geom(pos: np.ndarray, normal: np.ndarray) -> np.ndarray:
    return np.concatenate(
        (pos, normal, np.zeros((len(pos), 3), np.float32), pos, np.zeros((len(pos), 1), np.float32)), axis=1
    ).astype(np.float32)


def _pack_numpy_sample(sample: Mapping[str, Any], n_points: int, n_edges: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    from .geometry import voxel_cluster_downsample

    original_pos = np.asarray(sample["pos"], np.float32)
    original_n = len(original_pos)
    if original_n == 0:
        raise ValueError("sample has no face centers")
    normal = np.asarray(sample["normal"], np.float32)
    flow = np.asarray(sample["flow"], np.float32)
    geom = np.asarray(sample.get("geom_feats", _default_geom(original_pos, normal)), np.float32)
    reps, inverse = voxel_cluster_downsample(original_pos, max_points=n_points)
    reps = np.asarray(reps, np.int64)
    inverse = np.asarray(inverse, np.int64)
    order = np.argsort(morton3d_codes(original_pos[reps]), kind="stable")
    reps = reps[order]
    node_remap = np.full(len(order), -1, np.int64)
    node_remap[order] = np.arange(len(order), dtype=np.int64)
    face_to_node = node_remap[inverse]

    pos = original_pos[reps]
    normal = normal[reps]
    flow = flow[reps]
    geom = geom[reps]

    raw_edges = np.asarray(sample.get("edge_index", np.empty((0, 2))), np.int64).reshape(-1, 2)
    raw_edge_geom = np.asarray(sample.get("edge_geom", np.zeros((len(raw_edges), 3))), np.float32)
    raw_cut = _as_column(sample.get("cut_edge", np.zeros(len(raw_edges))), len(raw_edges))
    raw_convex = _as_column(sample.get("is_convex_ridge", np.zeros(len(raw_edges))), len(raw_edges))
    grouped: dict[tuple[int, int], list[Any]] = {}
    for ei, (fa, fb) in enumerate(raw_edges):
        if fa < 0 or fb < 0 or fa >= original_n or fb >= original_n:
            continue
        na, nb = int(face_to_node[fa]), int(face_to_node[fb])
        if na == nb:
            continue
        key = (na, nb) if na < nb else (nb, na)
        geom_row = raw_edge_geom[ei] if ei < len(raw_edge_geom) else np.zeros(3, np.float32)
        grouped.setdefault(key, []).append((ei, geom_row))

    edge_rows: list[tuple[int, int]] = []
    edge_geom_rows: list[np.ndarray] = []
    edge_cut_rows: list[float] = []
    edge_convex_rows: list[float] = []
    for key in sorted(grouped):
        items = grouped[key]
        sharp = max(items, key=lambda item: (abs(float(item[1][0])) if len(item[1]) else 0.0, -item[0]))
        ids = [item[0] for item in items]
        edge_rows.append(key)
        edge_geom_rows.append(np.asarray(sharp[1], np.float32).reshape(-1))
        edge_cut_rows.append(float(np.max(raw_cut[ids])))
        edge_convex_rows.append(float(np.max(raw_convex[ids])))

    edge_count = min(len(edge_rows), n_edges)
    edge_rows = edge_rows[:edge_count]
    edge_geom_rows = edge_geom_rows[:edge_count]
    edge_cut_rows = edge_cut_rows[:edge_count]
    edge_convex_rows = edge_convex_rows[:edge_count]
    edge_dim = int(raw_edge_geom.shape[1]) if raw_edge_geom.ndim == 2 and raw_edge_geom.shape[1] else 3
    packed = {
        "pos": np.zeros((n_points, 3), np.float32),
        "normal": np.zeros((n_points, 3), np.float32),
        "geom": np.zeros((n_points, geom.shape[1]), np.float32),
        "flow": np.zeros((n_points, 3), np.float32),
        "point_mask": np.zeros((n_points,), np.float32),
        "edge_index": np.zeros((n_edges, 2), np.int64),
        "edge_geom": np.zeros((n_edges, edge_dim), np.float32),
        "cut": np.zeros((n_edges, 1), np.float32),
        "convex": np.zeros((n_edges, 1), np.float32),
        "edge_mask": np.zeros((n_edges,), np.float32),
    }
    node_count = min(len(pos), n_points)
    packed["pos"][:node_count] = pos[:node_count]
    packed["normal"][:node_count] = normal[:node_count]
    packed["geom"][:node_count] = geom[:node_count]
    packed["flow"][:node_count] = flow[:node_count]
    packed["point_mask"][:node_count] = 1.0
    for i, (a, b) in enumerate(edge_rows):
        packed["edge_index"][i] = (a, b)
        row = edge_geom_rows[i]
        packed["edge_geom"][i, : min(edge_dim, len(row))] = row[:edge_dim]
        packed["cut"][i, 0] = edge_cut_rows[i]
        packed["convex"][i, 0] = edge_convex_rows[i]
        packed["edge_mask"][i] = 1.0
    meta = {
        "face_to_node": face_to_node.astype(np.int64),
        "node_representatives": reps.astype(np.int64),
        "edge_pairs": np.asarray(edge_rows, np.int64).reshape(-1, 2),
    }
    return packed, meta


def prepare_numpy_sample(sample: Mapping[str, Any], n_points: int = 8192, n_edges: int = 24576) -> dict[str, np.ndarray]:
    """Downsample, Morton-sort, remap/aggregate edges, and pad one sample."""

    return _pack_numpy_sample(sample, n_points, n_edges)[0]


def prepare_numpy_sample_with_meta(
    sample: Mapping[str, Any], n_points: int = 8192, n_edges: int = 24576
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Inference variant returning face/edge scatter metadata as well."""

    return _pack_numpy_sample(sample, n_points, n_edges)
