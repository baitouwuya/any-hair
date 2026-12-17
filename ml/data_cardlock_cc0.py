"""Track A: deterministic CC0 AnyHair-CardLock hair-card synthesis.

The generated cards are parametric four-point diamond ribbons.  Fusion is a
domain-degradation step, never the source of labels: every fused face receives
its labels from the pre-fusion card surface using normal-aware nearest-surface
transfer.
"""
from __future__ import annotations

import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np

from .cleanroom import SOURCE_NAMES, credit, publish_sample, sha256_file, safe_path
from .data_cardlock_common import card_specs, finalize_source, fuse_variants, make_card_mesh
from .paths import PATHS


STYLES = ("straight", "wavy", "c-curl", "spiral-drill", "high-ponytail", "twin-tails",
          "updo-bun", "side-swept-bangs", "twin-braids", "layered-bob", "short-crop")


def _head_radius(path: Path, digest: str | None, blender: Path, object_name: str | None) -> float:
    """Read the reviewed official CC0 head through the existing Blender extractor."""
    from .data_blender_cc0 import _call_blender, _official
    with tempfile.TemporaryDirectory(prefix="anyhair-cardlock-head-") as tmp:
        asset = _official(path, digest, path.parent, "head")
        extracted = Path(tmp) / "head.npz"
        _call_blender(blender, "head", asset, sha256_file(asset), object_name or "Head - Generic Topology", extracted)
        data = np.load(extracted)
        v = np.asarray(data["vertices"], np.float32)
        # Match the established canonical cranial normalization approximately;
        # generated card geometry remains in metres and uses the measured median.
        centered = v - np.median(v, axis=0)
        return float(np.clip(np.quantile(np.linalg.norm(centered, axis=1), .72), .075, .12))


def generate(seed: int, styles: list[str], output: Path, *, locks: int = 36, head_blend: Path | None = None,
             head_sha256: str | None = None, head_object: str | None = None, blender: Path | None = None) -> list[Path]:
    if seed < 0 or locks < 8:
        raise ValueError("seed must be nonnegative and locks must be at least 8")
    if not styles or any(style not in STYLES for style in styles):
        raise ValueError(f"styles must be selected from {STYLES}")
    radius = .095
    inputs = [{"path": Path(__file__).name, "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "role": "generator"}]
    if head_blend is not None:
        if blender is None:
            blender = PATHS.blender_executable
        radius = _head_radius(head_blend, head_sha256, blender, head_object)
        inputs.append({"path": head_blend.name, "sha256": sha256_file(head_blend), "role": "scalp"})
    attrs = [credit("AnyHair-CardLock procedural generator", "AnyHair project", "https://creativecommons.org/publicdomain/zero/1.0/",
                    "CC0-1.0", "Deterministic parametric four-point diamond hair cards and voxel/Taubin degradation.")]
    output = safe_path(output)
    written: list[Path] = []
    for style in styles:
        specs = card_specs(style, seed, locks, radius)
        source = finalize_source(make_card_mesh(specs, radius), specs, radius)
        for variant, sample in fuse_variants(source, seed, radius):
            payload = {k: v for k, v in sample.items() if not k.startswith("_")}
            filename = f"01-cardlock-{style}-{seed}-{variant}.npz"
            path = publish_sample(output, filename, payload, source=SOURCE_NAMES[0], group=f"cardlock:{style}:{seed}",
                                  variant=variant, license_spdx="CC0-1.0", inputs=inputs, attribution=attrs)
            written.append(path)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=PATHS.cleanroom_processed / "cardlock")
    ap.add_argument("--styles", nargs="+", choices=STYLES, default=["straight", "side-swept-bangs", "twin-tails", "twin-braids"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--locks", type=int, default=36)
    ap.add_argument("--head-blend", type=Path)
    ap.add_argument("--head-sha256")
    ap.add_argument("--head-object", default="Head - Generic Topology")
    ap.add_argument("--blender", type=Path, default=PATHS.blender_executable)
    args = ap.parse_args()
    for path in generate(args.seed, args.styles, args.output, locks=args.locks, head_blend=args.head_blend,
                         head_sha256=args.head_sha256, head_object=args.head_object, blender=args.blender):
        print(path, flush=True)


if __name__ == "__main__":
    main()
