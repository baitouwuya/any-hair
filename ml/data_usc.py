"""USC-HairSalon strand parsing and UV-free synthetic supervision."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import struct
from pathlib import Path

import numpy as np

from .geometry import (
    extract_manifold_edges,
    face_centers,
    face_normals,
    geometric_features,
    signed_dihedral_angles,
)
from .paths import canonicalize_points, usc_yup_posz_to_native


def _valid_strands(strands: list[np.ndarray]) -> list[np.ndarray]:
    return [s.astype(np.float32) for s in strands if len(s) >= 2 and np.isfinite(s).all()]


def parse_usc_data(path: str | Path) -> list[np.ndarray]:
    """Parse the common USC ``.data`` layout: count, point-count, float xyz.

    USC releases have appeared with either uint32 or int32 counts. The parser
    accepts both little-endian forms and validates all byte boundaries before
    returning, so a malformed file fails loudly instead of yielding geometry.
    """

    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"USC .data file is too small: {path}")
    candidates: list[list[np.ndarray]] = []
    for count_fmt in ("<I", "<i"):
        try:
            count = struct.unpack_from(count_fmt, raw, 0)[0]
            if not 0 < count < 10_000_000:
                continue
            off = 4
            out = []
            for _ in range(count):
                if off + 4 > len(raw):
                    raise ValueError
                n = struct.unpack_from(count_fmt, raw, off)[0]
                off += 4
                # USC uses a one-vertex record for an empty scalp root. It is
                # still part of the binary stream and must be consumed before
                # filtering it from the active strand list.
                if not 1 <= n <= 100_000 or off + 12 * n > len(raw):
                    raise ValueError
                out.append(np.frombuffer(raw, dtype="<f4", count=3 * n, offset=off).reshape(n, 3).copy())
                off += 12 * n
            if off == len(raw):
                candidates.append(out)
        except (struct.error, ValueError):
            continue
    if not candidates:
        raise ValueError(f"Unsupported USC .data binary layout or trailing bytes: {path}")
    return _valid_strands(candidates[0])


def canonicalize_strands(
    strands: list[np.ndarray],
    origin_world: np.ndarray | None = None,
    world_units_per_canonical_unit: float = 1.0,
    front_axis: str = "POS_X",
    usc_yup: bool = True,
) -> list[np.ndarray]:
    """Apply the native frame contract (+X forward, +Z up) to every USC strand without using UVs."""

    converted = [usc_yup_posz_to_native(s) if usc_yup else np.asarray(s, dtype=np.float32) for s in strands]
    if origin_world is None and converted:
        roots = np.stack([s[0] for s in converted], axis=0)
        origin_world = roots.mean(axis=0).astype(np.float32)
    return [canonicalize_points(s, origin_world, world_units_per_canonical_unit, front_axis) for s in converted]


def _sample_strand(strand: np.ndarray, count: int = 12) -> np.ndarray:
    if len(strand) == count:
        return strand
    t = np.linspace(0, len(strand) - 1, count)
    lo, hi = np.floor(t).astype(int), np.ceil(t).astype(int)
    a = (t - lo)[:, None]
    return strand[lo] * (1 - a) + strand[hi] * a


def _require_kdtree():
    try:
        from scipy.spatial import cKDTree
    except Exception as exc:  # pragma: no cover - data preparation requires SciPy
        raise RuntimeError("USC mesh supervision requires scipy.spatial.cKDTree") from exc
    return cKDTree


def _macro_lock_clusters(
    strands: list[np.ndarray], min_locks: int = 60, max_locks: int = 160, iterations: int = 6
) -> tuple[list[np.ndarray], np.ndarray]:
    """Cluster root/mid/tip descriptors and average each group into one lock."""

    if not strands:
        return [], np.empty(0, np.int64)
    sampled = np.stack([_sample_strand(s, 32) for s in strands])
    desc = sampled[:, (0, 15, 31)].reshape(len(sampled), 9)
    lo, span = desc.min(0), np.maximum(desc.max(0) - desc.min(0), 1e-6)
    desc = (desc - lo) / span
    n = len(strands)
    k = min(max_locks, max(1, min(min_locks, n) if n >= min_locks else n))
    if n > max_locks:
        k = min(max_locks, max(min_locks, int(round(np.sqrt(n)))))
    cKDTree = _require_kdtree()
    seed_ids = np.linspace(0, n - 1, k).round().astype(np.int64)
    centers = desc[seed_ids].copy()
    labels = np.zeros(n, np.int64)
    for _ in range(iterations):
        labels = cKDTree(centers).query(desc, k=1)[1].astype(np.int64)
        for j in range(k):
            ids = np.flatnonzero(labels == j)
            if len(ids):
                centers[j] = desc[ids].mean(0)
    macros = []
    for j in range(k):
        ids = np.flatnonzero(labels == j)
        if len(ids):
            macros.append(sampled[ids].mean(0).astype(np.float32))
    remap = np.full(k, -1, np.int64)
    remap[np.unique(labels)] = np.arange(len(macros))
    return macros, remap[labels]


def _tube_mesh(strands: list[np.ndarray], radius: float, sharp_ridge: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts, faces, owners = [], [], []
    sides = 8
    for sid, strand in enumerate(strands):
        p = _sample_strand(strand, 20)
        if len(p) < 2:
            continue
        for i, c in enumerate(p):
            t = p[min(i + 1, len(p) - 1)] - p[max(i - 1, 0)]
            t /= max(float(np.linalg.norm(t)), 1e-8)
            ref = np.array([0, 0, 1], np.float32) if abs(t[2]) < 0.9 else np.array([0, 1, 0], np.float32)
            u = np.cross(t, ref)
            u /= max(float(np.linalg.norm(u)), 1e-8)
            v = np.cross(t, u)
            rr = radius * (0.75 + 0.35 * (i / max(len(p) - 1, 1)))
            for j in range(sides):
                theta = 2 * np.pi * j / sides
                profile = 1.8 if sharp_ridge and j == 0 else 1.0
                verts.append(c + rr * profile * (np.cos(theta) * u + np.sin(theta) * v))
        base = len(verts) - len(p) * sides
        for i in range(len(p) - 1):
            for j in range(sides):
                a, b = base + i * sides + j, base + i * sides + (j + 1) % sides
                c, d = base + (i + 1) * sides + (j + 1) % sides, base + (i + 1) * sides + j
                faces.extend(((a, b, c), (a, c, d)))
                owners.extend((sid, sid))
    return np.asarray(verts, np.float32), np.asarray(faces, np.int64), np.asarray(owners, np.int64)


def _volumetric_mesh(strands: list[np.ndarray], voxel: float = 0.025) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sampled = [_sample_strand(s, 32) for s in strands]
    points = np.concatenate(sampled, axis=0)
    point_owner = np.concatenate([np.full(len(s), i, np.int64) for i, s in enumerate(sampled)])
    lo, hi = points.min(0) - voxel * 3, points.max(0) + voxel * 3
    dims = np.ceil((hi - lo) / voxel).astype(int) + 1
    if np.prod(dims) > 3_000_000:
        scale = (3_000_000 / np.prod(dims)) ** (1 / 3)
        voxel /= max(scale, 1e-3)
        dims = np.ceil((hi - lo) / voxel).astype(int) + 1
    grid = np.zeros(tuple(dims), np.float32)
    ijk = np.clip(np.floor((points - lo) / voxel).astype(int), 0, dims - 1)
    grid[tuple(ijk.T)] = 1.0
    try:
        from scipy.ndimage import gaussian_filter
        from skimage.measure import marching_cubes

        smooth = gaussian_filter(grid, sigma=1.2)
        vv, ff, _, _ = marching_cubes(smooth, level=0.22, spacing=(voxel, voxel, voxel))
        vv = vv[:, [0, 1, 2]] + lo
        centers = vv[ff].mean(1)
        nearest = _require_kdtree()(points).query(centers, k=1)[1]
        return vv.astype(np.float32), ff.astype(np.int64), point_owner[nearest].astype(np.int64)
    except Exception:
        from scipy.spatial import ConvexHull

        hull = ConvexHull(points)
        centers = points[hull.simplices].mean(1)
        nearest = _require_kdtree()(points).query(centers, k=1)[1]
        return points.astype(np.float32), hull.simplices.astype(np.int64), point_owner[nearest].astype(np.int64)


def _nearest_tangent(strands: list[np.ndarray], points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    samples, tangents, ids = [], [], []
    for sid, s in enumerate(strands):
        d = np.gradient(s, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-8)
        samples.append(s), tangents.append(d), ids.extend([sid] * len(s))
    samples, tangents = np.concatenate(samples), np.concatenate(tangents)
    nearest = _require_kdtree()(samples).query(points, k=1)[1]
    return tangents[nearest].astype(np.float32), np.asarray(ids, np.int64)[nearest]


def build_source_mesh(
    strands: list[np.ndarray],
    style: str = "volumetric",
    radius: float = 0.008,
    voxel: float = 0.006,
    partial_weld: bool = False,
) -> dict[str, np.ndarray]:
    """Build volumetric or hard-ridge lock geometry and exact tangent/cut labels."""

    strands = _valid_strands(strands)
    if not strands:
        raise ValueError("No valid strands")
    macro_strands, _ = _macro_lock_clusters(strands)
    if not macro_strands:
        raise ValueError("No macro locks after clustering")
    dense_step = max(1, len(strands) // 2500)
    dense_strands = strands[::dense_step]
    if style == "volumetric":
        vertices, faces, _ = _volumetric_mesh(dense_strands, voxel)
    elif style in ("ridge", "stylized", "lock"):
        vertices, faces, _ = _tube_mesh(macro_strands, radius, sharp_ridge=True)
    else:
        raise ValueError("style must be 'volumetric' or 'ridge'")
    if partial_weld:
        vertices = np.round(vertices / max(radius * 0.22, 1e-6)) * max(radius * 0.22, 1e-6)
    normals, _ = face_normals(vertices, faces)
    centers = face_centers(vertices, faces)
    if style == "volumetric":
        tangents, _ = _nearest_tangent(dense_strands, centers)
        _, owner = _nearest_tangent(macro_strands, centers)
    else:
        tangents, owner = _nearest_tangent(macro_strands, centers)
    tangents -= normals * (tangents * normals).sum(1, keepdims=True)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-8)
    edges = extract_manifold_edges(vertices, faces)
    angle, facing, convex = signed_dihedral_angles(vertices, faces, edges, normals)
    cut = (edges.edge_faces[:, 1] < 0) | edges.nonmanifold
    if len(edges.edge_faces):
        fa, fb = edges.edge_faces[:, 0], edges.edge_faces[:, 1]
        valid = fb >= 0
        flow_dot = np.sum(tangents[fa[valid]] * tangents[fb[valid]], axis=1)
        distinct = owner[fa[valid]] != owner[fb[valid]]
        discontinuous = flow_dot < 0.65
        concave_or_step = distinct & (~convex[valid]) & ((facing[valid] < 0.40) | (angle[valid] < -0.05))
        cut[valid] = discontinuous | concave_or_step
        # Convex ridges are intentionally not cuts when they are shared faces;
        # true open boundaries remain cuts above.
        cut[valid & convex] = False
    reciprocal = np.zeros((len(edges.edge_faces), 2), np.int64)
    reciprocal[:, 0] = np.maximum(edges.edge_faces[:, 0], 0)
    reciprocal[:, 1] = np.maximum(edges.edge_faces[:, 1], 0)
    roots = np.stack([s[0] for s in macro_strands])
    head_center = roots.mean(0)
    skull_radius = float(np.median(np.linalg.norm(roots - head_center, axis=1)))
    geom_feats = geometric_features(vertices, faces, head_center, max(skull_radius, radius))[
        "features"
    ]
    return {
        "pos": centers.astype(np.float32),
        "normal": normals.astype(np.float32),
        "geom_feats": geom_feats.astype(np.float32),
        "flow": tangents.astype(np.float32),
        "faces": faces.astype(np.int64),
        "vertices": vertices.astype(np.float32),
        "edge_index": reciprocal,
        "edge_geom": np.stack((angle, facing, np.asarray(convex, np.float32)), axis=1).astype(np.float32),
        "cut_edge": cut.astype(np.float32)[:, None],
        "is_convex_ridge": convex.astype(np.float32)[:, None],
    }


def save_sample(path: str | Path, sample: dict[str, np.ndarray]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **sample)


def _convert_one(task: tuple[str, str]) -> list[str]:
    raw_path, out_dir = task
    raw = Path(raw_path)
    out = Path(out_dir)
    outputs = []
    strands = canonicalize_strands(parse_usc_data(raw))
    for style in ("volumetric", "ridge"):
        target = out / f"{raw.stem}-{style}.npz"
        outputs.append(str(target))
        if target.exists():
            continue
        save_sample(target, build_source_mesh(strands, style=style))
    return outputs


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    one = sub.add_parser("one")
    one.add_argument("input", type=Path)
    one.add_argument("output", type=Path)
    one.add_argument("--style", choices=("volumetric", "ridge"), default="volumetric")
    one.add_argument("--radius", type=float, default=0.008)
    one.add_argument("--voxel", type=float, default=0.006)
    one.add_argument("--front-axis", default="POS_X", help="Native front axis after USC Y-up -> Z-up conversion")
    batch = sub.add_parser("batch")
    batch.add_argument("raw_dir", type=Path)
    batch.add_argument("out_dir", type=Path)
    batch.add_argument("--workers", type=int, default=max(1, min(8, mp.cpu_count() - 1)))
    args = ap.parse_args()
    if args.command == "one":
        strands = canonicalize_strands(parse_usc_data(args.input), front_axis=args.front_axis)
        save_sample(args.output, build_source_mesh(strands, args.style, args.radius, args.voxel))
    else:
        raw_files = sorted(args.raw_dir.glob("*.data"))
        args.out_dir.mkdir(parents=True, exist_ok=True)
        tasks = [(str(p), str(args.out_dir)) for p in raw_files]
        with mp.Pool(processes=args.workers) as pool:
            for outputs in pool.imap_unordered(_convert_one, tasks):
                print(json.dumps({"completed": outputs}))


if __name__ == "__main__":
    main()
