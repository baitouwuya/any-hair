"""Leakage-safe mixed-precision trainer for AnyHairFlowNet."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .cleanroom import (atomic_write, dataset_provenance, read_verified_sample, require_checkpoint_provenance,
                        safe_path, verify_cleanroom_dataset)
from .model import AnyHairFlowNet, flow_loss, prepare_numpy_sample
from .paths import PATHS


_STYLE_SUFFIX = re.compile(r"-(?:volumetric|ridge|clean|welded|stylized|lock)$", re.IGNORECASE)


def sample_group(path: Path) -> tuple[str, str]:
    """Return (USC/VRoid source, base hairstyle id) for leakage-free splitting."""

    stem = _STYLE_SUFFIX.sub("", path.stem)
    lowered = stem.lower()
    source = "vroid" if lowered.startswith("vroid") or lowered.startswith("hair-") else "usc"
    return source, stem


def stratified_group_split(
    files: list[Path], seed: int = 7, val_fraction: float = 0.10,
    records: dict[Path, dict] | None = None,
) -> tuple[list[Path], list[Path]]:
    groups: dict[tuple[str, str], list[Path]] = {}
    for path in files:
        source, group = (sample_group(path) if records is None
                         else (records[path]["source"], records[path]["group"]))
        groups.setdefault((source, group), []).append(path)
    train, val = [], []
    for source in sorted({source for source, _ in groups}):
        source_groups = sorted(group for (src, group) in groups if src == source)
        offset = {"usc": 0, "vroid": 1009}.get(source)
        if offset is None:
            offset = int.from_bytes(hashlib.sha256(source.encode()).digest()[:4], "big")
        rng = random.Random(seed + offset)
        rng.shuffle(source_groups)
        count = int(round(len(source_groups) * val_fraction))
        if len(source_groups) == 1:
            count = 0
        else:
            count = max(1, count)
            count = min(count, len(source_groups) - 1)
        val_groups = set(source_groups[:count])
        for group in source_groups:
            (val if group in val_groups else train).extend(sorted(groups[(source, group)]))
    return sorted(train), sorted(val)


def _augment(sample: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Apply one consistent 3-D transform to every geometric/vector channel."""

    out = {k: np.asarray(v).copy() for k, v in sample.items()}
    if rng.random() < 0.5:
        mirror_m = np.diag([1.0, -1.0, 1.0]).astype(np.float32)
        for key in ("pos", "normal", "flow"):
            out[key] = out[key] @ mirror_m.T
        geom = out.get("geom_feats")
        if geom is not None and geom.shape[1] >= 12:
            geom[:, [1, 4, 10]] *= -1.0
        edge_geom = out.get("edge_geom")
        if edge_geom is not None and edge_geom.shape[1] >= 1:
            # Reflection reverses the signed dihedral orientation. Convex is a
            # semantic label and stays invariant in channel 2.
            edge_geom[:, 0] *= -1.0

    yaw = np.deg2rad(rng.uniform(-15.0, 15.0))
    pitch = np.deg2rad(rng.uniform(-10.0, 10.0))
    roll = np.deg2rad(rng.uniform(-10.0, 10.0))
    cz, sz = np.cos(yaw), np.sin(yaw)
    cy, sy = np.cos(pitch), np.sin(pitch)
    cx, sx = np.cos(roll), np.sin(roll)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], np.float32)
    rot = rz @ ry @ rx
    scale = float(rng.uniform(0.90, 1.10))
    jitter = rng.normal(0.0, 0.002, size=3).astype(np.float32)
    out["pos"] = (out["pos"] @ rot.T) * scale + jitter
    out["normal"] = out["normal"] @ rot.T
    out["flow"] = out["flow"] @ rot.T
    geom = out.get("geom_feats")
    if geom is not None and geom.shape[1] >= 12:
        geom[:, 0:3] = (geom[:, 0:3] @ rot.T) * scale + jitter
        geom[:, 3:6] = geom[:, 3:6] @ rot.T
        geom[:, 9:12] = (geom[:, 9:12] @ rot.T) * scale + jitter
    out["normal"] /= np.maximum(np.linalg.norm(out["normal"], axis=1, keepdims=True), 1e-8)
    out["flow"] /= np.maximum(np.linalg.norm(out["flow"], axis=1, keepdims=True), 1e-8)
    return out


def _augment_packed(packed: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Fast vectorized 3-D augmentation directly on pre-packed Morton tensors (preserving zero padding)."""

    out = {k: np.asarray(v).copy() for k, v in packed.items()}
    pm = out["point_mask"] > 0.5
    em = out["edge_mask"] > 0.5
    if rng.random() < 0.5:
        out["pos"][pm, 1] *= -1.0
        out["normal"][pm, 1] *= -1.0
        out["flow"][pm, 1] *= -1.0
        geom = out["geom"]
        if geom.shape[1] >= 12:
            geom[pm, 1] *= -1.0
            geom[pm, 4] *= -1.0
            geom[pm, 10] *= -1.0
        if out["edge_geom"].shape[1] >= 1:
            out["edge_geom"][em, 0] *= -1.0

    yaw = np.deg2rad(rng.uniform(-15.0, 15.0))
    pitch = np.deg2rad(rng.uniform(-10.0, 10.0))
    roll = np.deg2rad(rng.uniform(-10.0, 10.0))
    cz, sz = np.cos(yaw), np.sin(yaw)
    cy, sy = np.cos(pitch), np.sin(pitch)
    cx, sx = np.cos(roll), np.sin(roll)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], np.float32)
    rot = rz @ ry @ rx
    scale = float(rng.uniform(0.90, 1.10))
    jitter = rng.normal(0.0, 0.002, size=3).astype(np.float32)

    out["pos"][pm] = (out["pos"][pm] @ rot.T) * scale + jitter
    out["normal"][pm] = out["normal"][pm] @ rot.T
    out["flow"][pm] = out["flow"][pm] @ rot.T
    geom = out["geom"]
    if geom.shape[1] >= 12:
        geom[pm, 0:3] = (geom[pm, 0:3] @ rot.T) * scale + jitter
        geom[pm, 3:6] = geom[pm, 3:6] @ rot.T
        geom[pm, 9:12] = geom[pm, 9:12] @ rot.T
    out["normal"][pm] /= np.maximum(np.linalg.norm(out["normal"][pm], axis=1, keepdims=True), 1e-8)
    out["flow"][pm] /= np.maximum(np.linalg.norm(out["flow"][pm], axis=1, keepdims=True), 1e-8)
    return out


def _read_raw_npz(path: Path, digest: str | None = None) -> dict[str, np.ndarray]:
    source = path if digest is None else io.BytesIO(read_verified_sample(path, digest))
    with np.load(source, allow_pickle=False) as z:
        sample: dict[str, np.ndarray] = {}
        wanted = {"pos", "normal", "flow", "geom_feats", "edge_index", "edge_geom", "cut_edge", "is_convex_ridge"}
        for key in (set(z.files) & wanted):
            if key in {"faces", "vertices", "edge_index"}:
                sample[key] = np.asarray(z[key], np.int64)
            else:
                sample[key] = np.asarray(z[key], np.float32)
    sample["edge_index"] = np.asarray(sample["edge_index"], np.int64)
    return sample


def _pack_one_file(args: tuple[str, int, int]) -> tuple[str, dict[str, np.ndarray]]:
    path_str, n_points, n_edges = args
    sample = _read_raw_npz(Path(path_str))
    return path_str, prepare_numpy_sample(sample, n_points, n_edges)


def build_or_load_packed_cache(
    files: list[Path], n_points: int, n_edges: int, cache_path: Path | None, workers: int = 12
) -> dict[str, dict[str, np.ndarray]]:
    if cache_path is not None and cache_path.exists():
        loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            loaded.get("n_points") == n_points
            and loaded.get("n_edges") == n_edges
            and all(str(p) in loaded.get("items", {}) for p in files)
        ):
            print(f"[CACHE] Loaded {len(files)} pre-packed samples from {cache_path}", flush=True)
            return loaded["items"]
    n_workers = max(1, min(workers, os.cpu_count() or 1))
    print(f"[CACHE] Pre-packing {len(files)} samples with {n_workers} workers...", flush=True)
    items: dict[str, dict[str, np.ndarray]] = {}
    tasks = [(str(p), n_points, n_edges) for p in files]
    if n_workers > 1 and len(tasks) > 8:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            for done_idx, (k, v) in enumerate(pool.map(_pack_one_file, tasks, chunksize=4), 1):
                items[k] = v
                if done_idx % 100 == 0 or done_idx == len(tasks):
                    print(f"[CACHE] Packed {done_idx}/{len(tasks)}", flush=True)
    else:
        for t in tasks:
            k, v = _pack_one_file(t)
            items[k] = v
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"n_points": n_points, "n_edges": n_edges, "items": items}, cache_path)
        print(f"[CACHE] Saved packed cache to {cache_path}", flush=True)
    return items


class NpzHairDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        n_points: int = 8192,
        n_edges: int = 24576,
        files: list[Path] | None = None,
        augment: bool = False,
        cache_ram: bool = False,
        prepacked: dict[str, dict[str, np.ndarray]] | None = None,
        records: dict[Path, dict] | None = None,
    ) -> None:
        self.files = sorted(files if files is not None else Path(root).glob("*.npz"))
        self.n_points, self.n_edges = n_points, n_edges
        self.augment = augment
        self.cache_ram = cache_ram
        self.records = records
        if not self.files:
            raise FileNotFoundError(f"No .npz samples under {root}")
        self._packed_cache: list[dict[str, np.ndarray] | None] = [None] * len(self.files)
        if prepacked is not None:
            for i, p in enumerate(self.files):
                self._packed_cache[i] = prepacked[str(p)]
        elif cache_ram:
            for i, p in enumerate(self.files):
                digest = records[p]["sha256"] if records is not None else None
                self._packed_cache[i] = prepare_numpy_sample(_read_raw_npz(p, digest), n_points, n_edges)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        packed = self._packed_cache[index]
        if packed is not None:
            if self.augment:
                packed = _augment_packed(packed, np.random.default_rng())
            return {key: torch.from_numpy(value) for key, value in packed.items()}
        sample = _read_raw_npz(self.files[index], self.records[self.files[index]]["sha256"] if self.records is not None else None)
        if self.augment:
            sample = _augment(sample, np.random.default_rng())
        packed = prepare_numpy_sample(sample, self.n_points, self.n_edges)
        return {key: torch.from_numpy(value) for key, value in packed.items()}


def _metrics(
    flow: Tensor,
    gt: Tensor,
    cut: Tensor,
    gt_cut: Tensor,
    convex: Tensor,
    point_mask: Tensor | None = None,
    edge_mask: Tensor | None = None,
) -> dict[str, float]:
    pm = torch.ones(flow.shape[:2], device=flow.device) if point_mask is None else point_mask.float()
    em = torch.ones(cut.shape[:2], device=cut.device) if edge_mask is None else edge_mask.float()
    cos = (flow * torch.nn.functional.normalize(gt, dim=-1, eps=1e-6)).sum(-1).clamp(-1, 1)
    point_valid = pm > 0.5
    edge_valid = em.unsqueeze(-1) > 0.5
    pred = cut.sigmoid() > 0.5
    truth = gt_cut > 0.5
    tp = (pred & truth & edge_valid).sum().item()
    fp = (pred & ~truth & edge_valid).sum().item()
    fn = (~pred & truth & edge_valid).sum().item()
    convex_mask = (convex > 0.5) & edge_valid
    convex_den = convex_mask.float().sum().clamp_min(1.0)
    angular = torch.rad2deg(torch.acos(cos[point_valid])).mean() if point_valid.any() else torch.tensor(0.0)
    return {
        "mean_angular_error_deg": float(angular),
        "flip_rate_cos_lt_-0.5": float((cos[point_valid] < -0.5).float().mean()) if point_valid.any() else 0.0,
        "edge_cut_f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "convex_ridge_false_cut_rate": float((pred & convex_mask).float().sum() / convex_den),
    }


def _composite(metrics: dict[str, float]) -> float:
    # Higher is better: reward cut F1 and penalize angular error, flips, and
    # protected convex-ridge cuts. The raw components remain logged separately.
    return float(
        metrics["edge_cut_f1"]
        - metrics["mean_angular_error_deg"] / 180.0
        - metrics["flip_rate_cos_lt_-0.5"]
        - metrics["convex_ridge_false_cut_rate"]
    )


def _batch_to_device(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def run(args: argparse.Namespace) -> None:
    ledger = getattr(args, "cleanroom_ledger", None)
    records = verify_cleanroom_dataset(args.data, ledger) if ledger is not None else None
    all_files = sorted(records if records is not None else Path(args.data).glob("*.npz"))
    train_files, val_files = stratified_group_split(all_files, args.seed, records=records)
    if not val_files or not train_files:
        raise ValueError("Need at least two hairstyle groups in one source for validation")
    proof, split, resume = None, None, None
    if records is not None:
        if args.packed_cache is not None:
            raise PermissionError("Clean-room training cannot use an external packed cache; use --cache-ram")
        for output in (args.checkpoint, Path(args.checkpoint).parent / "best.pt", args.metrics, args.logdir):
            safe_path(output)
        proof = dataset_provenance({row["file"]: row for row in records.values()})
        split = {"train": [records[p]["file"] for p in train_files],
                 "validation": [records[p]["file"] for p in val_files]}
        if args.resume:
            resume = torch.load(safe_path(args.resume), map_location="cpu", weights_only=True)
            if require_checkpoint_provenance(resume, proof) != split:
                raise PermissionError("Clean-room resume requires the same train/validation split")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    prepacked = None
    if records is None and (args.cache_ram or args.packed_cache is not None):
        prepacked = build_or_load_packed_cache(
            all_files, args.n_points, args.n_edges, args.packed_cache, workers=max(args.workers, 12)
        )
    train_ds = NpzHairDataset(
        args.data, args.n_points, args.n_edges, train_files, augment=True, cache_ram=args.cache_ram,
        prepacked=prepacked, records=records,
    )
    val_ds = NpzHairDataset(
        args.data, args.n_points, args.n_edges, val_files, augment=False, cache_ram=args.cache_ram,
        prepacked=prepacked, records=records,
    )
    loader_kwargs = dict(batch_size=args.batch, pin_memory=True, num_workers=args.workers, persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    probe = train_ds[0]
    model = AnyHairFlowNet(
        geom_dim=probe["geom"].shape[-1],
        edge_dim=probe["edge_geom"].shape[-1],
        width=args.width,
        num_blocks=args.blocks,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * max(len(train_loader), 1))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp == "fp16" and device.type == "cuda")
    start, best_score = 0, -float("inf")
    if resume is not None or (records is None and args.resume and Path(args.resume).exists()):
        ckpt = resume if resume is not None else torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            sched.load_state_dict(ckpt["scheduler"])
        if scaler.is_enabled() and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start, best_score = int(ckpt.get("epoch", 0)), float(ckpt.get("best_score", best_score))

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(args.logdir)
    except Exception:
        pass
    metrics_path = Path(args.metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    for epoch in range(start, args.epochs):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = _batch_to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            use_amp = args.amp != "off" and device.type == "cuda"
            dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                pred_flow, pred_conf, pred_cut = model(
                    batch["pos"], batch["normal"], batch["geom"], batch["edge_index"], batch["edge_geom"], batch["point_mask"], batch["edge_mask"]
                )
                loss = flow_loss(
                    pred_flow, batch["flow"], pred_conf, pred_cut, batch["cut"], batch["convex"], batch["point_mask"], batch["edge_mask"]
                )
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            sched.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        outputs: list[Tensor] = []
        targets: list[Tensor] = []
        edge_logits: list[Tensor] = []
        edge_targets: list[Tensor] = []
        convexes: list[Tensor] = []
        point_masks: list[Tensor] = []
        edge_masks: list[Tensor] = []
        with torch.no_grad():
            for batch in val_loader:
                batch = _batch_to_device(batch, device)
                pf, _, pc = model(
                    batch["pos"], batch["normal"], batch["geom"], batch["edge_index"], batch["edge_geom"], batch["point_mask"], batch["edge_mask"]
                )
                outputs.append(pf.cpu())
                targets.append(batch["flow"].cpu())
                edge_logits.append(pc.cpu())
                edge_targets.append(batch["cut"].cpu())
                convexes.append(batch["convex"].cpu())
                point_masks.append(batch["point_mask"].cpu())
                edge_masks.append(batch["edge_mask"].cpu())
        val_metrics = _metrics(
            torch.cat(outputs), torch.cat(targets), torch.cat(edge_logits), torch.cat(edge_targets), torch.cat(convexes), torch.cat(point_masks), torch.cat(edge_masks)
        )
        score = _composite(val_metrics)
        record = {"epoch": epoch + 1, "train_loss": float(np.mean(train_losses)), "val_composite": score, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(record)
        metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        if writer:
            writer.add_scalar("train/loss", record["train_loss"], epoch)
            writer.add_scalar("val/composite", score, epoch)
            for key, value in val_metrics.items():
                writer.add_scalar(f"val/{key}", value, epoch)
        ckpt = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "model_config": model.config,
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            "best_score": max(best_score, score),
            "train_files": [str(p) for p in train_files],
            "val_files": [str(p) for p in val_files],
        }
        if proof is not None:
            ckpt.update(cleanroom_provenance=proof, cleanroom_split=split)
        output_dir = Path(args.checkpoint).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        destinations = [Path(args.checkpoint)]
        if score > best_score:
            best_score = score
            if output_dir / "best.pt" not in destinations:
                destinations.append(output_dir / "best.pt")
        if proof is not None:
            buffer = io.BytesIO()
            torch.save(ckpt, buffer)
            payload = buffer.getvalue()
            for destination in destinations:
                atomic_write(destination, payload)
        else:
            for destination in destinations:
                torch.save(ckpt, destination)
        print(json.dumps(record, separators=(",", ":")), flush=True)
    if writer:
        writer.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cleanroom-ledger", nargs="?", const=PATHS.cleanroom_ledger, type=Path,
                    help="Require verified clean-room inputs and embed checkpoint provenance")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--metrics", type=Path)
    ap.add_argument("--logdir", type=Path)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache-ram", action="store_true")
    ap.add_argument("--packed-cache", type=Path, help="Optional ext4 .pt file to save/load pre-packed Morton tensors")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-points", type=int, default=8192)
    ap.add_argument("--n-edges", type=int, default=24576)
    ap.add_argument("--width", type=int, default=160)
    ap.add_argument("--blocks", type=int, choices=(4, 5, 6), default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--amp", choices=("bf16", "fp16", "off"), default="bf16")
    ap.add_argument("--device")
    args = ap.parse_args()
    if args.cleanroom_ledger is not None:
        args.data = args.data or args.cleanroom_ledger.parent
        args.checkpoint = args.checkpoint or PATHS.cleanroom_checkpoints / "last.pt"
        output = PATHS.cleanroom_output
    else:
        args.data = args.data or PATHS.processed
        output = PATHS.output
        args.checkpoint = args.checkpoint or output / "last.pt"
    args.metrics = args.metrics or output / "metrics.json"
    args.logdir = args.logdir or output / "tensorboard"
    run(args)


if __name__ == "__main__":
    main()
