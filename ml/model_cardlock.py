"""AnyHair-CardLock multi-head model, packing, augmentation, and loss."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .model import AnyHairFlowNet, _pack_numpy_sample, flow_loss


class AnyHairCardLockNet(AnyHairFlowNet):
    """FlowNet backbone plus symmetric seam, per-face UV, and role heads."""

    def __init__(self, geom_dim: int = 13, edge_dim: int = 3, width: int = 160,
                 num_blocks: int = 6, heads: int = 5) -> None:
        super().__init__(geom_dim, edge_dim, width, num_blocks, heads)
        self.config = dict(self.config, task="cardlock", role_classes=5)
        hidden = max(width // 2, 32)
        self.lock_seam_head = nn.Sequential(nn.Linear(width * 2 + edge_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.card_uv_head = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 2))
        self.lock_role_head = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 5))

    def _features(self, pos: Tensor, normal: Tensor, geom_feats: Tensor, edge_index: Tensor,
                  edge_geom: Tensor, point_mask: Tensor, edge_mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        pm = point_mask.to(dtype=pos.dtype); em = edge_mask.to(dtype=pos.dtype)
        x = self.input(torch.cat((pos, normal, geom_feats), -1)) * pm.unsqueeze(-1)
        for block in self.blocks: x = block(x, pos, pm)
        return (*self.edge(x, edge_index, edge_geom, em),)

    def forward(self, pos: Tensor, normal: Tensor, geom_feats: Tensor, edge_index: Tensor,
                edge_geom: Tensor, point_mask: Tensor | None = None,
                edge_mask: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        point_mask = torch.ones(pos.shape[:2], dtype=pos.dtype, device=pos.device) if point_mask is None else point_mask
        edge_mask = torch.ones(edge_index.shape[:2], dtype=pos.dtype, device=pos.device) if edge_mask is None else edge_mask
        x, edge_latent = self._features(pos, normal, geom_feats, edge_index, edge_geom, point_mask, edge_mask)
        pm, em = point_mask.to(pos.dtype), edge_mask.to(pos.dtype)
        n = F.normalize(normal, dim=-1, eps=1e-6)
        flow = self.flow_head(x); flow = F.normalize(flow - n * (flow * n).sum(-1, keepdim=True), dim=-1, eps=1e-6) * pm[..., None]
        confidence = torch.sigmoid(self.conf_head(x)) * pm[..., None]
        ia, ib = edge_index[..., 0].long(), edge_index[..., 1].long()
        xa = torch.gather(x, 1, ia[..., None].expand(-1, -1, x.shape[-1]))
        xb = torch.gather(x, 1, ib[..., None].expand(-1, -1, x.shape[-1]))
        flow_a = torch.gather(flow, 1, ia[..., None].expand(-1, -1, 3)); flow_b = torch.gather(flow, 1, ib[..., None].expand(-1, -1, 3))
        flow_dot = (flow_a * flow_b).sum(-1, keepdim=True); flow_delta = torch.linalg.vector_norm(flow_a - flow_b, dim=-1, keepdim=True)
        cut_logits = self.cut_head(torch.cat((edge_latent, flow_dot, flow_delta, edge_geom), -1)) * em[..., None]
        seam_input = torch.cat((xa + xb, torch.abs(xa - xb), edge_geom), -1)
        seam_logits = self.lock_seam_head(seam_input) * em[..., None]
        card_uv = torch.sigmoid(self.card_uv_head(x)) * pm[..., None]
        role_logits = self.lock_role_head(x) * pm[..., None]
        return flow, confidence, cut_logits, seam_logits, card_uv, role_logits


def load_flow_backbone_weights(model: AnyHairCardLockNet, ckpt_path: str) -> list[str]:
    """Load only the backwards-compatible FlowNet portion of a checkpoint."""
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    if not isinstance(state, Mapping): raise ValueError("checkpoint has no state dict")
    cleaned = {str(k).removeprefix("module.").removeprefix("model."): v for k, v in state.items()}
    own = model.state_dict(); compatible = {k: v for k, v in cleaned.items() if k in own and own[k].shape == v.shape and not k.startswith(("lock_seam_head", "card_uv_head", "lock_role_head"))}
    model.load_state_dict(compatible, strict=False)
    return sorted(set(own) - set(compatible))


def prepare_cardlock_sample(sample: Mapping[str, Any], n_points: int = 8192, n_edges: int = 24576) -> dict[str, np.ndarray]:
    packed, meta = _pack_numpy_sample(sample, n_points, n_edges)
    original_pos = np.asarray(sample["pos"], np.float32)
    def node_value(key: str, default: float = 0.0) -> np.ndarray:
        raw = np.asarray(sample.get(key, np.full(len(original_pos), default)), np.float32)
        return raw[meta["node_representatives"]]
    packed["gt_abs_u"] = np.zeros((n_points, 1), np.float32); packed["gt_v_progress"] = np.zeros((n_points, 1), np.float32)
    packed["gt_lock_role"] = np.zeros((n_points,), np.int64); packed["az"] = np.zeros((n_points, 1), np.float32)
    count = min(len(meta["node_representatives"]), n_points)
    packed["gt_abs_u"][:count, 0] = node_value("gt_abs_u")[:count]
    packed["gt_v_progress"][:count, 0] = node_value("gt_v_progress")[:count]
    packed["gt_lock_role"][:count] = node_value("gt_lock_role").astype(np.int64)[:count]
    packed["az"][:count, 0] = np.arctan2(packed["pos"][:count, 1], packed["pos"][:count, 0])
    packed["gt_lock_seam"] = np.zeros((n_edges, 1), np.float32); packed["edge_azimuth"] = np.zeros((n_edges, 1), np.float32)
    raw_edges = np.asarray(sample.get("edge_index", np.empty((0, 2))), np.int64).reshape(-1, 2)
    raw_seam = np.asarray(sample.get("gt_lock_seam", np.zeros((len(raw_edges), 1))), np.float32).reshape(-1)
    raw_map: dict[tuple[int, int], float] = {}
    for i, pair in enumerate(raw_edges):
        a, b = int(pair[0]), int(pair[1]); na, nb = int(meta["face_to_node"][a]), int(meta["face_to_node"][b])
        if na == nb: continue
        key = (na, nb) if na < nb else (nb, na); raw_map[key] = max(raw_map.get(key, 0.0), float(raw_seam[i]) if i < len(raw_seam) else 0.0)
    edge_count = min(len(meta["edge_pairs"]), n_edges)
    for i, (a, b) in enumerate(meta["edge_pairs"][:edge_count]):
        packed["gt_lock_seam"][i, 0] = raw_map.get((int(a), int(b)), raw_map.get((int(b), int(a)), 0.0))
        packed["edge_azimuth"][i, 0] = np.arctan2((packed["pos"][a, 1] + packed["pos"][b, 1]) * .5, (packed["pos"][a, 0] + packed["pos"][b, 0]) * .5)
    return packed


def _augment_cardlock_packed(packed: dict[str, np.ndarray], rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
    rng = rng or np.random.default_rng()
    out = {k: v.copy() for k, v in packed.items()}
    if rng.random() < .5:
        for key in ("pos", "normal", "flow"):
            if key in out: out[key][:, 1] *= -1
        if "geom" in out:
            out["geom"][:, 1] *= -1; out["geom"][:, 4] *= -1; out["geom"][:, 10] *= -1
        if "edge_geom" in out: out["edge_geom"][:, 0] *= -1
        if "az" in out: out["az"][:, 0] *= -1
        if "edge_azimuth" in out: out["edge_azimuth"][:, 0] *= -1
    return out


def _weighted_mean(value: Tensor, mask: Tensor, weight: Tensor | None = None) -> Tensor:
    m = mask.float(); w = torch.ones_like(m) if weight is None else weight.float()
    return (value.float() * m * w).sum() / (m * w).sum().clamp_min(1.0)


def cardlock_loss(pred_flow: Tensor, gt_flow: Tensor, pred_confidence: Tensor, pred_cut: Tensor, gt_cut: Tensor,
                  lock_seam_logits: Tensor, gt_lock_seam: Tensor, card_uv: Tensor, gt_card_uv: Tensor,
                  lock_role_logits: Tensor, gt_lock_role: Tensor, convex_ridge: Tensor | None = None,
                  point_mask: Tensor | None = None, edge_mask: Tensor | None = None,
                  edge_azimuth: Tensor | None = None, class_weights: Tensor | None = None) -> Tensor:
    """FP32-only combined objective; safe when the caller runs bf16 autocast."""
    with torch.amp.autocast(device_type=pred_flow.device.type, enabled=False):
        pm = torch.ones(pred_flow.shape[:2], device=pred_flow.device) if point_mask is None else point_mask.float()
        em = torch.ones(lock_seam_logits.shape[:2], device=pred_flow.device) if edge_mask is None else edge_mask.float()
        base = flow_loss(pred_flow.float(), gt_flow.float(), pred_confidence.float(), pred_cut.float(), gt_cut.float(), convex_ridge, pm, em)
        seam_target = gt_lock_seam.float(); logits = lock_seam_logits.float(); az = torch.zeros_like(em) if edge_azimuth is None else edge_azimuth.squeeze(-1).float()
        absaz = torch.rad2deg(torch.abs(az)); spatial = torch.where(absaz <= 50, 1.8, torch.where(absaz <= 75, 1.35, 1.0))
        bce = F.binary_cross_entropy_with_logits(logits, seam_target, pos_weight=torch.tensor(6.0, device=logits.device), reduction="none").squeeze(-1)
        prob = torch.sigmoid(logits).squeeze(-1); truth = seam_target.squeeze(-1)
        dice = 1.0 - (2 * (prob * truth * em).sum(1) + 1.0) / ((prob * em).sum(1) + (truth * em).sum(1) + 1.0)
        # Keep the azimuth multiplier in the numerator; normalizing by the
        # plain valid-edge count preserves the requested 1.8x/1.35x effect.
        seam = _weighted_mean(bce * spatial, em) * .5 + dice.mean() * .5
        uv_target = gt_card_uv.float(); uv_err = F.smooth_l1_loss(card_uv.float(), uv_target, reduction="none").mean(-1)
        v = uv_target[..., 1]; uv_weight = torch.where((v < .12) | (v > .85), 2.0, 1.0)
        uv_loss = _weighted_mean(uv_err, pm, uv_weight)
        role = gt_lock_role.long(); weights = class_weights.float().to(role.device) if class_weights is not None else None
        if weights is None:
            counts = torch.bincount(role[pm > .5].reshape(-1), minlength=5).float().clamp_min(1.0); weights = torch.rsqrt(counts); weights = weights / weights.mean().clamp_min(1e-6); weights = weights.clamp(.35, 3.0)
        role_loss = F.cross_entropy(lock_role_logits.float().transpose(1, 2), role, weight=weights, reduction="none")
        role_loss = _weighted_mean(role_loss, pm)
        return base + seam + uv_loss + role_loss

