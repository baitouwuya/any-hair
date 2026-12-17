"""Track A/Track B VRM hair-card extraction with isolated research-NC output."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .cleanroom import (SOURCE_NAMES, VROID_LICENSE, credit, evidence, publish_sample, safe_path,
                        sha256_file)
from .data_cardlock_common import CardSpec, finalize_source, fuse_variants
from .data_cleanroom_vrm import _embedded_license, avatar_queue, extract_hair, glb, stock_queue
from .paths import PATHS


def _roles(vertices: np.ndarray, faces: np.ndarray, locks: np.ndarray, uv: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    """Deterministic geometry-only five-class role assignment per UV island."""
    centers = vertices[faces].mean(1)
    result = np.zeros(len(faces), np.int64)
    for lock in np.unique(locks):
        ids = np.flatnonzero(locks == lock)
        c = centers[ids].mean(0); az = np.rad2deg(np.arctan2(c[1] - center[1], c[0] - center[0]))
        uv_local = uv[ids]
        width = float(np.ptp(uv_local[:, :, 0]))
        length = float(np.ptp(uv_local[:, :, 1]))
        rel_z = float((c[2] - center[2]) / max(radius, 1e-6))
        if rel_z > .92 or (length < .55 and width / max(length, 1e-6) > .30):
            role = 4
        elif abs(az) <= 50 and float(np.quantile(uv_local[:, :, 1], .95)) >= .45 and width >= .45:
            role = 1
        elif abs(az) > 75 and c[0] < center[0] + .02 and width >= .35:
            role = 2
        elif abs(az) > 50 and abs(c[1] - center[1]) > .045 and (c[0] < center[0] + .035):
            role = 3
        else:
            role = 0
        result[ids] = role
    return result


def extract_source(path: Path) -> dict[str, np.ndarray]:
    payload = path.read_bytes(); doc, blob = glb(payload)
    vertices, faces, flow, locks, uv, radius, rejected = extract_hair(doc, blob)
    center = np.zeros(3, np.float32)
    u_raw = uv[:, :, 0].mean(1).astype(np.float32)
    v_raw = uv[:, :, 1].mean(1).astype(np.float32)
    abs_u = np.zeros(len(faces), np.float32)
    vprog = np.zeros(len(faces), np.float32)
    # Normalize each UV island to [0, 1] x [0, 1] so texture-atlas sub-tiles
    # or tiled UVs > 1.0 map cleanly to canonical card-local (abs_u, v_progress).
    # Verify root-to-tip UV polarity independently of the derivative sign.
    for lock in np.unique(locks):
        ids = np.flatnonzero(locks == lock)
        u_lo, u_hi = float(uv[ids, :, 0].min()), float(uv[ids, :, 0].max())
        v_lo, v_hi = float(uv[ids, :, 1].min()), float(uv[ids, :, 1].max())
        u_norm = np.clip((u_raw[ids] - u_lo) / max(u_hi - u_lo, 1e-6), 0.0, 1.0)
        v_norm = np.clip((v_raw[ids] - v_lo) / max(v_hi - v_lo, 1e-6), 0.0, 1.0)
        dist = np.linalg.norm(vertices[faces[ids]].mean(1) - center, axis=1)
        if len(ids) > 2 and np.std(dist) > 1e-7 and np.std(v_norm) > 1e-7:
            if np.corrcoef(dist, v_norm)[0, 1] < 0:
                v_norm = 1.0 - v_norm
                flow[ids] *= -1
        abs_u[ids] = np.abs(2.0 * u_norm - 1.0)
        vprog[ids] = v_norm
    roles = _roles(vertices, faces, locks, uv, center, radius)
    specs = [CardSpec(int(k), int(np.bincount(roles[locks == k], minlength=5).argmax()),
                      vertices[faces[locks == k]].mean((0, 1)), vertices[faces[locks == k]].mean((0, 1)), .005, .1, 0.)
             for k in np.unique(locks)]
    return dict(vertices=vertices, faces=faces, gt_card_id=locks.astype(np.int64), gt_abs_u=abs_u,
                gt_v_progress=np.clip(vprog, 0, 1), gt_flow=flow.astype(np.float32), gt_lock_role=roles,
                _specs=specs, skull_center=center, skull_radius=np.float32(radius), skipped_primitives=np.asarray(rejected))


def _raw_to_fused(source: dict[str, np.ndarray], seed: int) -> list[tuple[str, dict[str, np.ndarray]]]:
    return fuse_variants(finalize_source(source, source["_specs"], float(source["skull_radius"])), seed,
                         float(source["skull_radius"]))


def _research_output(path: Path) -> Path:
    p = path.expanduser().absolute().resolve()
    marker = "_quarantine_nc" in str(p).casefold() or "research-nc" in str(p).casefold()
    if not marker or PATHS.cleanroom_root.resolve() in p.parents:
        raise PermissionError("Track B refuses output outside a _quarantine_nc/research-nc directory")
    return p


def extract_file(path: Path, output: Path, *, research_nc: bool = False, seed: int = 0,
                 input_root: Path | None = None, extra_inputs: list[dict] | None = None,
                 source_name: str = SOURCE_NAMES[2], license_spdx: str = VROID_LICENSE,
                 group: str | None = None, attribution: list[dict] | None = None) -> list[Path]:
    path = path.expanduser().absolute().resolve()
    source = extract_source(path)
    written: list[Path] = []
    if research_nc:
        output = _research_output(output); output.mkdir(parents=True, exist_ok=True)
        for variant, sample in _raw_to_fused(source, seed):
            name = f"{path.stem}-{variant}.npz"; dest = output / name
            np.savez_compressed(dest, **{k: v for k, v in sample.items() if not k.startswith("_")})
            written.append(dest)
        return written
    root = safe_path(input_root or path.parent)
    out = safe_path(output)
    digest = sha256_file(path)
    attrs = attribution or [credit(path.stem, "VRoid Studio / reviewed stock export", "https://vroid.com/en/studio/guidelines",
                                    license_spdx, "Extracted UV-card labels and applied deterministic CardLock fusion variants.")]
    inputs = [evidence(path, root, "asset")] + list(extra_inputs or [])
    for variant, sample in _raw_to_fused(source, seed):
        payload = {k: v for k, v in sample.items() if not k.startswith("_")}
        name = f"{source_name[:2]}-cardlock-{digest[:20]}-{variant}.npz"
        written.append(publish_sample(out, name, payload, source=source_name, group=group or path.stem,
                                      variant=variant, license_spdx=license_spdx, inputs=inputs, attribution=attrs))
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=PATHS.cleanroom_root / "03_vroid_commercial" / "vroid-synth-presets")
    ap.add_argument("--output", type=Path, default=PATHS.cleanroom_processed / "cardlock-vrm")
    ap.add_argument("--stock-review", type=Path)
    ap.add_argument("--source", choices=("stock", "avatars", "both"), default="stock")
    ap.add_argument("--research-nc", action="store_true")
    ap.add_argument("--vrm", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.research_nc:
        _research_output(args.output)
        root = Path(args.root).expanduser().absolute().resolve()
        files = [args.vrm.resolve()] if args.vrm else sorted(root.glob("*.vrm"))
        if args.limit: files = files[:args.limit]
        for i, path in enumerate(files):
            for out in extract_file(path, args.output, research_nc=True, seed=i): print(out, flush=True)
        if not files: raise SystemExit("No VRM files found for --research-nc")
        return
    if args.source in {"stock", "both"} and args.stock_review is None:
        raise SystemExit("Track A stock extraction requires --stock-review (or use --research-nc)")
    root = safe_path(args.root); count = 0
    queues = []
    if args.source in {"stock", "both"}:
        queues.append(stock_queue(root, args.stock_review))
    if args.source in {"avatars", "both"}:
        queues.append(avatar_queue(root))
    for queue in queues:
      for path, digest, group, spdx, attrs, docs in queue:
        if args.limit and count >= args.limit: break
        # stock_queue already verified manifest/review hashes; repeat the exact
        # bytes check before parsing to keep the converter race-safe.
        if sha256_file(path) != digest: raise PermissionError(f"VRM changed after review: {path}")
        _embedded_license(glb(path.read_bytes())[0], spdx)
        license_input = []
        if docs:
            license_path = Path(docs[-1])
            license_input = [{"path": license_path.name, "sha256": sha256_file(license_path), "role": "license"}]
        source_name = SOURCE_NAMES[2] if spdx == VROID_LICENSE else SOURCE_NAMES[3]
        for out in extract_file(path, args.output, research_nc=False, seed=count, input_root=root, extra_inputs=license_input, source_name=source_name, license_spdx=spdx, group=group, attribution=attrs): print(out, flush=True)
        count += 1
    if not count: raise SystemExit("No reviewed stock VRM converted")


if __name__ == "__main__":
    main()
