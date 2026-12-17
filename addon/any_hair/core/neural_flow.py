"""Phase 2 ONNX flow inference; no training or Blender dependencies.

Node/edge packing mirrors ml.model.prepare_numpy_sample. The voxel sampler and
local PCA are also used by ml.geometry so training and Blender share those steps.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError:  # SciPy is not bundled with Blender.
    cKDTree = None

N_POINTS = 8192
N_EDGES = 24576
_OUTPUT_NAMES = ("flow", "confidence", "cut_logits")


class FlowPrediction(NamedTuple):
    face_dir_canonical_xyz: np.ndarray
    face_confidence: np.ndarray
    halfedge_cut_prob: np.ndarray


def canonical_vertices(vertices, frame) -> np.ndarray:
    """Use the native double translate/scale, float cast, then cardinal yaw."""
    v = np.asarray(vertices, np.float32).astype(np.float64)
    v = ((v - np.asarray(frame.origin_world)) / frame.world_units_per_canonical_unit).astype(np.float32)
    axis = frame.resolved_front_axis
    if axis == 1:  # +X
        return v
    if axis == 2:  # -X
        v[:, :2] *= -1
        return v
    if axis in (3, 4):  # +Y -> (y, -x, z); -Y -> (-y, x, z)
        v = v[:, [1, 0, 2]]
        v[:, 1 if axis == 3 else 0] *= -1
        return v
    raise ValueError(f"Native canonical frame has unresolved front axis: {axis}")


def _voxel_keys(offset, pitch):
    keys = np.floor(offset / pitch).astype(np.int64)
    ny, nz = keys.max(axis=0)[1:] + 1
    if (int(keys[:, 0].max()) + 1) * int(ny) * int(nz) <= 2**63:
        return (keys[:, 0] * ny + keys[:, 1]) * nz + keys[:, 2]
    return keys


def voxel_cluster_downsample(points: np.ndarray, max_points: int = N_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Choose the finest well-populated voxelization under the point budget."""
    if max_points < 1:
        raise ValueError("max_points must be positive")
    p = np.asarray(points, np.float32)
    if len(p) <= max_points:
        ids = np.arange(len(p), dtype=np.int64)
        return ids, ids.copy()
    offset = p.astype(np.float64) - p.min(axis=0)
    span = float(offset.max())
    if span == 0:
        return np.zeros(1, np.int64), np.zeros(len(p), np.int64)
    # Search log-pitch: a path, shell, and solid fill different fractions of a
    # 3-D grid. Keep the fullest feasible probe since occupancy can wobble as
    # cell boundaries shift. The coarse endpoint is guaranteed to be feasible.
    low, high = -24.0, 0.0
    best = np.zeros(len(p), np.int64)
    best_count = 1
    for _ in range(10):
        mid = (low + high) * 0.5
        keys = _voxel_keys(offset, span * (2.0 ** mid))
        count = len(np.unique(keys, axis=0))
        if count <= max_points:
            if count > best_count:
                best, best_count = keys, count
            high = mid
            if count == max_points:
                break
        else:
            low = mid
    _, first, inverse = np.unique(best, axis=0, return_index=True, return_inverse=True)
    return first.astype(np.int64, copy=False), inverse.reshape(-1).astype(np.int64, copy=False)


def _grid_neighbors(points: np.ndarray, k: int) -> np.ndarray:
    """Exact local k-NN via occupied bins and a distance bound on unexplored bins."""
    p = np.asarray(points, np.float64)
    p = p - p.min(axis=0)
    width = float(p.max()) / max(1.0, np.sqrt(len(p) / k))
    if width == 0.0:
        return np.broadcast_to(np.arange(k), (len(p), k))
    cells = np.floor(p / width).astype(np.int64)
    occupied, group = np.unique(cells, axis=0, return_inverse=True)
    group = group.reshape(-1)
    order = np.argsort(group, kind="stable")
    buckets = np.split(order, np.flatnonzero(np.diff(group[order])) + 1)
    by_cell = {tuple(cell): ids for cell, ids in zip(occupied, buckets)}
    offsets = {r: tuple(product(range(-r, r + 1), repeat=3)) for r in (1, 2, 4)}
    result = np.empty((len(p), k), np.int64)
    for cell, queries in by_cell.items():
        cell_array = np.asarray(cell)
        # Most hair sheets fit the first 3x3x3 neighborhood. For sparse cells,
        # expand, with a bounded-memory exhaustive finish for exceptional gaps.
        for radius in (1, 2, 4, None):
            if radius is None:
                candidates = order
            else:
                candidates = np.concatenate([
                    rows for off in offsets[radius]
                    if (rows := by_cell.get(tuple(c + d for c, d in zip(cell, off)))) is not None
                ])
            if len(candidates) < k:
                continue
            unresolved = []
            chunk = max(1, 131072 // len(candidates))
            for start in range(0, len(queries), chunk):
                ids = queries[start:start + chunk]
                delta = p[ids, None, :] - p[candidates][None, :, :]
                dist = np.einsum("ijk,ijk->ij", delta, delta)
                nearest = np.argpartition(dist, k - 1, axis=1)[:, :k]
                if radius is None or len(candidates) == len(p):
                    result[ids] = candidates[nearest]
                    continue
                bounds = np.minimum(p[ids] - (cell_array - radius) * width,
                                    (cell_array + radius + 1) * width - p[ids]).min(axis=1)
                found = np.take_along_axis(dist, nearest, axis=1).max(axis=1) < bounds**2
                result[ids[found]] = candidates[nearest[found]]
                unresolved.append(ids[~found])
            if not unresolved:
                break
            queries = np.concatenate(unresolved)
            if not len(queries):
                break
    return result


def local_pca(centers: np.ndarray, k: int = 16) -> np.ndarray:
    """Eigenvalues of neighbor offsets about each face center, largest first."""
    k = min(k, len(centers))
    out = np.empty((len(centers), 3), np.float32)
    if k == 0:
        return out
    if cKDTree is None:
        ids = _grid_neighbors(centers, k)
    else:
        _, ids = cKDTree(centers).query(centers, k=k)
        ids = ids.reshape(len(centers), k)
    for start in range(0, len(centers), 4096):
        rows = slice(start, start + 4096)
        q = centers[ids[rows]] - centers[rows, None, :]
        cov = (q.swapaxes(1, 2) @ q) / k
        out[rows] = np.linalg.eigvalsh(cov)[:, ::-1]
    return out


def _welded_edges(vertices, faces, area2):
    """Native opposite-corner slots for reversed, exactly-two incidences."""
    _, reps, inv = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    welded = reps[inv.reshape(-1)][faces]
    a = welded[:, (1, 2, 0)].ravel()
    b = welded[:, (2, 0, 1)].ravel()
    slots = np.flatnonzero(np.repeat(area2 > 1e-16, 3))
    lo, hi = np.minimum(a[slots], b[slots]), np.maximum(a[slots], b[slots])
    order = np.lexsort((hi, lo))
    if not len(order):
        empty = np.empty((0, 2), np.int64)
        return empty, empty
    sorted_lo, sorted_hi = lo[order], hi[order]
    starts = np.r_[0, 1 + np.flatnonzero((np.diff(sorted_lo) != 0) | (np.diff(sorted_hi) != 0))]
    pairs = starts[np.diff(np.r_[starts, len(order)]) == 2]
    left, right = slots[order[pairs]], slots[order[pairs + 1]]
    reverse = (a[left] < b[left]) != (a[right] < b[right])
    left, right = left[reverse], right[reverse]
    # Preserve the input incidence order for equal-sharpness edge aggregation.
    order = np.argsort(left)
    return np.column_stack((left[order], right[order])), np.column_stack((a[left[order]], b[left[order]]))


def _morton_codes(points):
    p = np.asarray(points, np.float64)
    lo, hi = p.min(axis=0), p.max(axis=0)
    q = np.rint((p - lo) / np.maximum(hi - lo, 1e-12) * ((1 << 21) - 1)).astype(np.uint64)
    code = np.zeros(len(p), np.uint64)
    for bit in range(21):
        code |= (((q[:, 0] >> bit) & 1) << (3 * bit)
                 | ((q[:, 1] >> bit) & 1) << (3 * bit + 1)
                 | ((q[:, 2] >> bit) & 1) << (3 * bit + 2))
    return code


def _pack(pos, normal, geom, edge_faces, edge_geom, n_points, n_edges):
    reps, inverse = voxel_cluster_downsample(pos, n_points)
    order = np.argsort(_morton_codes(pos[reps]), kind="stable")
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    face_to_node = remap[inverse]
    reps = reps[order]

    valid = np.all((edge_faces >= 0) & (edge_faces < len(pos)), axis=1)
    edge_ids = np.flatnonzero(valid)
    pair = np.sort(face_to_node[edge_faces[edge_ids]], axis=1)
    keep = pair[:, 0] != pair[:, 1]
    pair, edge_ids = pair[keep], edge_ids[keep]
    # Group by lexicographic node pair, then keep the sharpest dihedral
    # (ties go to the first original edge, just as in the training packer).
    order = np.lexsort((edge_ids, -np.abs(edge_geom[edge_ids, 0]), pair[:, 1], pair[:, 0]))
    pair, edge_ids = pair[order], edge_ids[order]
    first = np.r_[True, np.any(pair[1:] != pair[:-1], axis=1)][:len(pair)]
    row = np.cumsum(first, dtype=np.int64) - 1
    representatives = edge_ids[first][:n_edges]
    edge_to_row = np.full(len(edge_faces), -1, np.int64)
    edge_to_row[edge_ids[row < n_edges]] = row[row < n_edges]

    feeds = {
        "pos": np.zeros((1, n_points, 3), np.float32),
        "normal": np.zeros((1, n_points, 3), np.float32),
        "geom_feats": np.zeros((1, n_points, 13), np.float32),
        "edge_index": np.zeros((1, n_edges, 2), np.int64),
        "edge_geom": np.zeros((1, n_edges, 3), np.float32),
        "point_mask": np.zeros((1, n_points), np.float32),
        "edge_mask": np.zeros((1, n_edges), np.float32),
    }
    count = len(reps)
    feeds["pos"][0, :count] = pos[reps]
    feeds["normal"][0, :count] = normal[reps]
    feeds["geom_feats"][0, :count] = geom[reps]
    feeds["point_mask"][0, :count] = 1.0
    count = len(representatives)
    feeds["edge_index"][0, :count] = pair[first][:count]
    feeds["edge_geom"][0, :count] = edge_geom[representatives]
    feeds["edge_mask"][0, :count] = 1.0
    return feeds, face_to_node, edge_to_row


def prepare_onnx_inputs(vertices, triangles, head_center, skull_radius, *, n_points=N_POINTS, n_edges=N_EDGES):
    """Pack native-canonical mesh geometry and retain original face/slot scatter maps."""
    v = np.asarray(vertices, np.float32)
    f = np.asarray(triangles, np.int64)
    if not len(f):
        raise ValueError("Neural flow requires at least one source face")
    tri = v[f]
    pos = tri.mean(axis=1)
    twice = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(twice, axis=1)
    normal = twice / np.maximum(area2[:, None], 1e-12)
    rel = (pos - np.asarray(head_center, np.float32)) / max(float(skull_radius), 1e-8)
    geom = np.concatenate((pos, normal, local_pca(pos), rel, np.log1p(area2[:, None])), axis=1)

    slots, vertices_by_edge = _welded_edges(v, f, area2)
    edge_faces = slots // 3
    na, nb = normal[edge_faces[:, 0]], normal[edge_faces[:, 1]]
    a, b = vertices_by_edge.T
    axis = v[np.maximum(a, b)] - v[np.minimum(a, b)]
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
    facing = np.clip(np.sum(na * nb, axis=1), -1.0, 1.0)
    angle = np.arctan2(np.sum(axis * np.cross(na, nb), axis=1), facing)
    edge_geom = np.column_stack((angle, facing, angle > np.deg2rad(4.0))).astype(np.float32)
    return (*_pack(pos, normal, geom, edge_faces, edge_geom, n_points, n_edges), slots)


@lru_cache(maxsize=4)
def _session(model_path: Path):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Neural flow requires onnxruntime in Blender's Python environment") from exc
    avail = set(ort.get_available_providers())
    preferred = [
        p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
        if p in avail
    ]
    if not preferred:
        preferred = ["CPUExecutionProvider"]
    try:
        return ort.InferenceSession(str(model_path), providers=preferred)
    except Exception:
        return ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])


def predict(model_path: str | Path, vertices, triangles, frame) -> FlowPrediction:
    """Run ONNX and scatter the prior back in original input index order."""
    session = _session(Path(model_path).expanduser().resolve())
    feeds, face_to_node, edge_to_row, slots = prepare_onnx_inputs(
        canonical_vertices(vertices, frame), triangles, frame.head_center, frame.skull_radius,
    )
    flow, confidence, logits = session.run(list(_OUTPUT_NAMES), feeds)
    if flow.shape != (1, N_POINTS, 3) or confidence.shape != (1, N_POINTS, 1) or logits.shape != (1, N_EDGES, 1):
        raise ValueError("ONNX outputs do not match the AnyHair Flow V1 model contract")
    directions = np.ascontiguousarray(flow[0, face_to_node], dtype=np.float32)
    conf = np.ascontiguousarray(confidence[0, face_to_node, 0], dtype=np.float32)
    valid = np.isfinite(directions).all(axis=1) & np.isfinite(conf)
    directions[~valid] = 0
    conf[~valid] = 0
    np.clip(conf, 0, 1, out=conf)
    cuts = np.full((len(face_to_node), 3), -1.0, np.float32)
    predicted = edge_to_row >= 0
    values = logits[0, edge_to_row[predicted], 0]
    finite = np.isfinite(values)
    # Collapsed, truncated, boundary and invalid predictions keep native behavior.
    probability = 1.0 / (1.0 + np.exp(-np.clip(values[finite], -80.0, 80.0)))
    cuts.ravel()[slots[predicted][finite]] = probability[:, None]
    return FlowPrediction(directions, conf, cuts)
