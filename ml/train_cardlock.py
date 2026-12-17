"""Train AnyHair-CardLock with clean-room provenance gates."""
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

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .cleanroom import (
    dataset_provenance,
    read_verified_sample,
    require_checkpoint_provenance,
    safe_path,
    verify_cleanroom_dataset,
)
from .model_cardlock import (
    AnyHairCardLockNet,
    _augment_cardlock_packed,
    cardlock_loss,
    load_flow_backbone_weights,
    prepare_cardlock_sample,
)
from .train import stratified_group_split

_CARDLOCK_SUFFIX = re.compile(r"-(?:variant_[abc]|volumetric|ridge|clean|welded|stylized|lock)$", re.IGNORECASE)


def _cardlock_group_split(files: list[Path], seed: int, val_fraction: float = 0.10) -> tuple[list[Path], list[Path]]:
    """Leakage-free split across Variant A/B/C of the same hairstyle for Track B."""
    groups: dict[tuple[str, str], list[Path]] = {}
    for path in files:
        stem = _CARDLOCK_SUFFIX.sub("", path.stem)
        lowered = stem.lower()
        source = "vroid" if lowered.startswith("hair-") or lowered.startswith("vroid") else "cc0"
        groups.setdefault((source, stem), []).append(path)
    train, val = [], []
    for source in sorted({s for s, _ in groups}):
        source_groups = sorted(g for (s, g) in groups if s == source)
        offset = int.from_bytes(hashlib.sha256(source.encode()).digest()[:4], "big")
        rng = random.Random(seed + offset)
        rng.shuffle(source_groups)
        count = 0 if len(source_groups) == 1 else min(max(1, int(round(len(source_groups) * val_fraction))), len(source_groups) - 1)
        val_groups = set(source_groups[:count])
        for g in source_groups:
            (val if g in val_groups else train).extend(sorted(groups[(source, g)]))
    return sorted(train), sorted(val)


def _pack_one_cardlock(args: tuple[str, int, int, str | None]) -> tuple[str, dict[str, np.ndarray]]:
    path_str, n_points, n_edges, digest = args
    path = Path(path_str)
    src = path if digest is None else io.BytesIO(read_verified_sample(path, digest))
    with np.load(src, allow_pickle=False) as z:
        sample = {k: z[k] for k in z.files}
    return path_str, prepare_cardlock_sample(sample, n_points, n_edges)


def _prepack_cardlock(
    files: list[Path],
    n_points: int,
    n_edges: int,
    cache_path: Path | None,
    records: dict[Path, dict] | None,
    workers: int = 12,
) -> dict[str, dict[str, np.ndarray]]:
    if cache_path is not None and records is None and cache_path.exists():
        loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
        if loaded.get("n_points") == n_points and loaded.get("n_edges") == n_edges and all(str(p) in loaded.get("items", {}) for p in files):
            print(f"[CACHE] Loaded {len(files)} pre-packed CardLock samples from {cache_path}", flush=True)
            return loaded["items"]
    n_workers = max(1, min(workers, os.cpu_count() or 1))
    print(f"[CACHE] Pre-packing {len(files)} CardLock samples with {n_workers} workers...", flush=True)
    tasks = [(str(p), n_points, n_edges, records[p]["sha256"] if records is not None else None) for p in files]
    items: dict[str, dict[str, np.ndarray]] = {}
    if n_workers > 1 and len(tasks) > 8:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            for done_idx, (k, v) in enumerate(pool.map(_pack_one_cardlock, tasks, chunksize=4), 1):
                items[k] = v
                if done_idx % 100 == 0 or done_idx == len(tasks):
                    print(f"[CACHE] Packed {done_idx}/{len(tasks)}", flush=True)
    else:
        for t in tasks:
            k, v = _pack_one_cardlock(t)
            items[k] = v
    if cache_path is not None and records is None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"n_points": n_points, "n_edges": n_edges, "items": items}, cache_path)
        print(f"[CACHE] Saved CardLock packed cache to {cache_path}", flush=True)
    return items


class CardLockDataset(Dataset):
    def __init__(self, files, n_points, n_edges, augment=False, cache_ram=False, prepacked=None, records=None):
        self.files, self.n_points, self.n_edges, self.augment = list(files), n_points, n_edges, augment
        self.records = records
        self.cache = [None] * len(self.files)
        if prepacked is not None:
            for i, p in enumerate(self.files):
                self.cache[i] = prepacked[str(p)]
        elif cache_ram:
            for i, p in enumerate(self.files):
                self.cache[i] = self._load(p)

    def _load(self, path):
        digest = self.records[path]["sha256"] if self.records is not None else None
        src = path if digest is None else io.BytesIO(read_verified_sample(path, digest))
        with np.load(src, allow_pickle=False) as z:
            sample = {k: z[k] for k in z.files}
        return prepare_cardlock_sample(sample, self.n_points, self.n_edges)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        packed = self.cache[i] if self.cache[i] is not None else self._load(self.files[i])
        if self.augment:
            packed = _augment_cardlock_packed(packed)
        return {k: torch.from_numpy(v) for k, v in packed.items()}


def _device(args):
    return torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))


def _verify_cleanroom_warmstart(ckpt: dict) -> None:
    """Verify a warm-start Flow checkpoint has valid clean-room commercial provenance."""
    init_proof = ckpt.get("cleanroom_provenance")
    if not isinstance(init_proof, dict) or not isinstance(init_proof.get("samples"), dict) or not init_proof["samples"]:
        raise PermissionError("Clean-room warm-start checkpoint is missing valid cleanroom_provenance")
    recomputed = dataset_provenance(init_proof["samples"])
    if recomputed != init_proof:
        raise PermissionError("Clean-room warm-start checkpoint provenance hash/schema verification failed")
    require_checkpoint_provenance(ckpt, init_proof)


def _metrics(outputs, batch):
    flow, _, _, seam, uv, role = outputs
    pm, em = batch["point_mask"].bool(), batch["edge_mask"].bool()
    cos = (flow.float() * torch.nn.functional.normalize(batch["flow"].float(), dim=-1, eps=1e-6)).sum(-1).clamp(-1, 1)
    seam_pred, seam_true = seam.float().sigmoid() > .5, batch["gt_lock_seam"] > .5
    tp = (seam_pred & seam_true & em[..., None]).sum().item()
    fp = (seam_pred & ~seam_true & em[..., None]).sum().item()
    fn = (~seam_pred & seam_true & em[..., None]).sum().item()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    frontal = em & (torch.rad2deg(torch.abs(batch["edge_azimuth"].squeeze(-1))) <= 50)
    tfp = (seam_pred.squeeze(-1) & ~seam_true.squeeze(-1) & frontal).sum().item()
    ttp = (seam_pred.squeeze(-1) & seam_true.squeeze(-1) & frontal).sum().item()
    tfn = ((~seam_pred.squeeze(-1)) & seam_true.squeeze(-1) & frontal).sum().item()
    frontal_f1 = 2 * ttp / max(2 * ttp + tfp + tfn, 1)
    pred_role = role.argmax(-1)
    true_role = batch["gt_lock_role"]
    macro = []
    for c in range(5):
        m = pm & (true_role == c)
        p = pred_role == c
        c_tp, c_fp, c_fn = (m & p).sum().item(), ((~m) & p & pm).sum().item(), (m & ~p).sum().item()
        macro.append(2 * c_tp / max(2 * c_tp + c_fp + c_fn, 1))
    uv_err = (uv.float() - torch.cat((batch["gt_abs_u"], batch["gt_v_progress"]), -1).float()).abs()[pm].mean().item() if pm.any() else 0.0
    return {
        "mean_angular_error_deg": float(torch.rad2deg(torch.acos(cos[pm])).mean()),
        "flip_rate_cos_lt_-0.5": float((cos[pm] < -.5).float().mean()),
        "seam_f1": f1,
        "seam_f1_frontal": frontal_f1,
        "uv_mae": uv_err,
        "role_macro_f1": float(np.mean(macro)),
    }


def run(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.data = Path(args.data).expanduser().absolute().resolve()
    proof = records = None
    if args.cleanroom_ledger:
        records = verify_cleanroom_dataset(args.data, args.cleanroom_ledger)
        proof = dataset_provenance({p.relative_to(args.data).as_posix(): row for p, row in records.items()})
        if args.packed_cache:
            raise PermissionError("clean-room training refuses external --packed-cache")
        safe_path(args.checkpoint)
        if args.metrics:
            safe_path(args.metrics)
    files = sorted(records if records is not None else Path(args.data).glob("*.npz"))
    if records is not None:
        train_files, val_files = stratified_group_split(files, args.seed, records=records)
    else:
        train_files, val_files = _cardlock_group_split(files, args.seed)
    if not train_files or not val_files:
        raise ValueError("CardLock training requires at least one train and validation group")
    device = _device(args)
    model = AnyHairCardLockNet(width=args.width, num_blocks=args.blocks, heads=args.heads).to(device)
    if args.init_flow_checkpoint:
        init_path = safe_path(args.init_flow_checkpoint) if args.cleanroom_ledger else Path(args.init_flow_checkpoint)
        ckpt = torch.load(init_path, map_location="cpu", weights_only=True)
        if args.cleanroom_ledger:
            _verify_cleanroom_warmstart(ckpt)
        load_flow_backbone_weights(model, str(init_path))
        print(f"[INIT] Warm-started AnyHair-Flow backbone from {init_path}", flush=True)

    prepacked = None
    if args.cache_ram or args.packed_cache is not None:
        prepacked = _prepack_cardlock(
            files, args.n_points, args.n_edges, args.packed_cache, records=records, workers=max(args.workers, 12)
        )
    loader_kw = dict(batch_size=args.batch_size, pin_memory=(device.type == "cuda"), num_workers=args.workers, persistent_workers=(args.workers > 0))
    train_loader = DataLoader(CardLockDataset(train_files, args.n_points, args.n_edges, True, args.cache_ram, prepacked, records), shuffle=True, **loader_kw)
    val_loader = DataLoader(CardLockDataset(val_files, args.n_points, args.n_edges, False, args.cache_ram, prepacked, records), shuffle=False, **loader_kw)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * max(len(train_loader), 1))
    use_amp = args.amp != "off" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp == "fp16" and device.type == "cuda"))

    best = -float("inf")
    out = Path(args.checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.metrics) if args.metrics else None
    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(batch["pos"], batch["normal"], batch["geom"], batch["edge_index"], batch["edge_geom"], batch["point_mask"], batch["edge_mask"])
                loss = cardlock_loss(
                    outputs[0], batch["flow"], outputs[1], outputs[2], batch["cut"],
                    outputs[3], batch["gt_lock_seam"], outputs[4],
                    torch.cat((batch["gt_abs_u"], batch["gt_v_progress"]), -1),
                    outputs[5], batch["gt_lock_role"],
                    convex_ridge=batch.get("convex"), point_mask=batch["point_mask"],
                    edge_mask=batch["edge_mask"], edge_azimuth=batch["edge_azimuth"],
                )
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            sched.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        agg = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(batch["pos"], batch["normal"], batch["geom"], batch["edge_index"], batch["edge_geom"], batch["point_mask"], batch["edge_mask"])
                agg.append(_metrics(outputs, batch))
        metrics = {k: float(np.mean([m[k] for m in agg])) for k in agg[0]}
        score = metrics["seam_f1"] + 0.5 * metrics["seam_f1_frontal"] + metrics["role_macro_f1"] - metrics["uv_mae"] - metrics["mean_angular_error_deg"] / 180 - metrics["flip_rate_cos_lt_-0.5"]
        rec = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_composite": score, **{f"val_{k}": v for k, v in metrics.items()}}
        history.append(rec)
        if metrics_path is not None:
            metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(rec, separators=(",", ":")), flush=True)
        ckpt = {"epoch": epoch + 1, "model": model.state_dict(), "model_config": model.config, "optimizer": opt.state_dict(), "best_score": max(best, score)}
        if proof is not None:
            ckpt.update(
                cleanroom_provenance=proof,
                cleanroom_split={
                    "train": [p.relative_to(args.data).as_posix() for p in train_files],
                    "validation": [p.relative_to(args.data).as_posix() for p in val_files],
                },
            )
        torch.save(ckpt, out.parent / "last.pt")
        if score > best:
            best = score
            torch.save(ckpt, out.parent / "best.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--metrics", type=Path)
    ap.add_argument("--cleanroom-ledger", type=Path)
    ap.add_argument("--packed-cache", type=Path)
    ap.add_argument("--cache-ram", action="store_true")
    ap.add_argument("--init-flow-checkpoint", type=Path)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", choices=("bf16", "fp16", "off"), default="bf16")
    ap.add_argument("--n-points", type=int, default=8192)
    ap.add_argument("--n-edges", type=int, default=24576)
    ap.add_argument("--width", type=int, default=160)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--heads", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
