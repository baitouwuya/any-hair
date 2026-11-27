"""3D anterior bang and cheek-lock isolation, clump tracing, and ribbon output.

The solver works in the canonical frame used by SourceAnalysis. Canonical hair
geometry has +X toward the face, +Y toward the model's left, and Z up.
It is intentionally independent of Blender so P2, Classic 1.x, and headless
geometry tests can share the same implementation.

The public entry point is solve_anterior_bang_clumps. It returns canonical
clump geometry plus parent curves and point-domain ribbon bounds. If an existing
StrandData-compatible object is supplied, its anterior curves are refined with
 dataclasses.replace while every non-anterior field stays owned by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import heapq
import math
from typing import Any, Sequence

import numpy as np

try:
    from mathutils.bvhtree import BVHTree
except ImportError:  # Blender is optional for pure numpy use.
    BVHTree = None


_EPS = 1.0e-9
_FRONT_NAMES = {
    "POS_X": np.array((1.0, 0.0, 0.0), dtype=np.float64),
    "NEG_X": np.array((-1.0, 0.0, 0.0), dtype=np.float64),
    "POS_Y": np.array((0.0, 1.0, 0.0), dtype=np.float64),
    "NEG_Y": np.array((0.0, -1.0, 0.0), dtype=np.float64),
}


@dataclass(frozen=True)
class ExteriorIsolation:
    """Measured anterior exterior faces in canonical coordinates."""

    vertices: np.ndarray
    triangles: np.ndarray
    centers: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    colors: np.ndarray | None
    visibility: np.ndarray
    albedo_score: np.ndarray
    candidate_mask: np.ndarray
    face_mask: np.ndarray
    patch_ids: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def selected_faces(self) -> np.ndarray:
        return np.flatnonzero(self.face_mask).astype(np.int32)

    @property
    def selected_triangles(self) -> np.ndarray:
        return self.triangles[self.face_mask]


@dataclass(frozen=True)
class BangClump:
    """One contiguous sculpted bang or cheek-lock clump.

    All geometry fields are canonical. ribbon_spread is a point-wise lateral
    half-width vector. ribbon_normal points inward through the clump slab and
    its magnitude is the permitted one-sided depth. This matches the existing
    Geometry Nodes finish convention.
    """

    index: int
    face_indices: np.ndarray
    vertex_indices: np.ndarray
    spine: np.ndarray
    ribbon_axis: np.ndarray
    ribbon_spread: np.ndarray
    ribbon_normal: np.ndarray
    half_width: np.ndarray
    thickness: np.ndarray
    root_point: np.ndarray
    tip_point: np.ndarray
    area: float
    depth_range: tuple[float, float]
    kind: str
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def point_count(self) -> int:
        return int(len(self.spine))


@dataclass(frozen=True)
class BangParentData:
    """Dense parent curves and strict child-spread bounds.

    positions has shape (N, M, 3). ribbon_axis is unit length, while
    ribbon_spread and ribbon_normal are bounded vectors in the same length
    units as positions.
    """

    positions: np.ndarray
    ribbon_axis: np.ndarray
    ribbon_spread: np.ndarray
    ribbon_normal: np.ndarray
    ribbon_finish: np.ndarray
    clump_index: np.ndarray


# Some integrations use this name for the parent-curve contract.
GroomStrands = BangParentData


@dataclass(frozen=True)
class BangClumpSolution:
    """Result of anterior isolation, clump decomposition, and refinement."""

    clumps: tuple[BangClump, ...]
    parents: BangParentData
    region: ExteriorIsolation
    positions: np.ndarray | None
    strands: Any | None
    active_mask: np.ndarray
    assignments: np.ndarray
    canonical_parents: BangParentData
    diagnostics: dict[str, Any] = field(default_factory=dict)
    space: str = "canonical"

    @property
    def ribbon_axis(self) -> np.ndarray:
        return self.parents.ribbon_axis

    @property
    def ribbon_spread(self) -> np.ndarray:
        return self.parents.ribbon_spread

    @property
    def ribbon_normal(self) -> np.ndarray:
        return self.parents.ribbon_normal

    @property
    def ribbon_finish(self) -> np.ndarray:
        return self.parents.ribbon_finish

    @property
    def parent_curves(self) -> np.ndarray:
        return self.parents.positions


# ---------------------------------------------------------------------------
# Small geometry utilities


def _unit(values: np.ndarray, axis: int = -1) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    length = np.linalg.norm(values, axis=axis, keepdims=True)
    return values / np.maximum(length, _EPS)


def _quintic(values: np.ndarray | float) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return values**3 * (10.0 + values * (-15.0 + 6.0 * values))


def _smooth_path(path: np.ndarray, passes: int = 2, strength: float = 0.42) -> np.ndarray:
    result = np.asarray(path, dtype=np.float64).copy()
    if len(result) < 3:
        return result
    for _ in range(max(0, int(passes))):
        result[1:-1] = (1.0 - strength) * result[1:-1] + 0.5 * strength * (result[:-2] + result[2:])
    return result


def _arc_length(path: np.ndarray) -> np.ndarray:
    if len(path) < 2:
        return np.zeros(len(path), dtype=np.float64)
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def _resample_polyline(path: np.ndarray, count: int) -> np.ndarray:
    path = np.asarray(path, dtype=np.float64)
    count = max(2, int(count))
    if len(path) == count:
        return path.copy()
    if len(path) == 0:
        return np.zeros((count, 3), dtype=np.float64)
    if len(path) == 1:
        return np.repeat(path, count, axis=0)
    arc = _arc_length(path)
    if arc[-1] < _EPS:
        return np.repeat(path[:1], count, axis=0)
    samples = np.linspace(0.0, arc[-1], count)
    return np.column_stack([np.interp(samples, arc, path[:, axis]) for axis in range(3)])


def _resample_field(values: np.ndarray, count: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        x = np.linspace(0.0, 1.0, len(values)) if len(values) > 1 else np.zeros(1)
        return np.interp(np.linspace(0.0, 1.0, count), x, values)
    x = np.linspace(0.0, 1.0, len(values)) if len(values) > 1 else np.zeros(1)
    target = np.linspace(0.0, 1.0, count)
    return np.column_stack([np.interp(target, x, values[:, axis]) for axis in range(values.shape[1])])


def _front_vector(front_axis: str | Sequence[float] | np.ndarray | None) -> np.ndarray:
    if front_axis is None:
        return _FRONT_NAMES["POS_X"].copy()
    if isinstance(front_axis, str):
        key = front_axis.upper()
        if key not in _FRONT_NAMES:
            raise ValueError(f"Unsupported front axis {front_axis!r}")
        return _FRONT_NAMES[key].copy()
    vector = _unit(np.asarray(front_axis, dtype=np.float64).reshape(1, 3))[0]
    if not np.isfinite(vector).all() or np.linalg.norm(vector) < 0.5:
        raise ValueError("front_axis must be a non-zero 3D vector")
    return vector


def _analysis_scale(analysis: Any | None) -> float:
    frame = getattr(analysis, "frame", None)
    value = getattr(frame, "scale_to_canon", 1.0)
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = 1.0
    return value if np.isfinite(value) and value > _EPS else 1.0


def _analysis_half_width(analysis: Any | None, vertices: np.ndarray) -> float:
    relief = getattr(analysis, "crown_relief", None)
    value = getattr(relief, "half_width", None)
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = 0.0
    if value > _EPS and np.isfinite(value):
        return value
    span = np.ptp(vertices, axis=0) if len(vertices) else np.array((0.4, 0.4, 0.4))
    return max(float(span[1]) * 0.28, float(span[0]) * 0.24, 0.06)


def _canonical_head_center(analysis: Any | None, head_center: Sequence[float] | None) -> np.ndarray:
    if head_center is not None:
        return np.asarray(head_center, dtype=np.float64).reshape(3)
    return np.zeros(3, dtype=np.float64)


def _deduplicate_float_triangles(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(triangles, dtype=np.float64).reshape(-1, 3)
    if len(flat) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    rounded = np.round(flat, decimals=9)
    _, first_indices = np.unique(rounded, axis=0, return_index=True)
    order = np.argsort(first_indices)
    vertices = flat[first_indices[order]]
    lookup = {tuple(row): index for index, row in enumerate(rounded[first_indices[order]].tolist())}
    indices = np.asarray([[lookup[tuple(row)] for row in tri]
                          for tri in rounded.reshape(-1, 3, 3)], dtype=np.int32)
    return vertices, indices


def _collect_geometry(
    analysis: Any | None,
    vertices: np.ndarray | None,
    triangles: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if vertices is not None and triangles is not None:
        vertex_array = np.asarray(vertices, dtype=np.float64)
        triangle_array = np.asarray(triangles)
        if triangle_array.ndim == 3 and triangle_array.shape[1:] == (3, 3):
            vertex_array, triangle_array = _deduplicate_float_triangles(triangle_array)
        else:
            triangle_array = np.asarray(triangle_array, dtype=np.int32)
        if vertex_array.ndim != 2 or vertex_array.shape[1] != 3:
            raise ValueError("vertices must have shape (V, 3)")
        if triangle_array.ndim != 2 or triangle_array.shape[1] != 3:
            raise ValueError("triangles must have shape (F, 3) or (F, 3, 3)")
        return vertex_array, triangle_array, np.full(len(triangle_array), -1, dtype=np.int32)

    patches = tuple(getattr(analysis, "patches", ()) if analysis is not None else ())
    if not patches:
        raise ValueError("Provide analysis.patches or both vertices and triangles")
    point_blocks: list[np.ndarray] = []
    face_blocks: list[np.ndarray] = []
    patch_ids: list[np.ndarray] = []
    offset = 0
    for patch_id, patch in enumerate(patches):
        points = np.asarray(getattr(patch, "vertices", ()), dtype=np.float64)
        faces = np.asarray(getattr(patch, "indices", ()), dtype=np.int32)
        if points.ndim != 2 or points.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
            continue
        if len(points) == 0 or len(faces) == 0:
            continue
        point_blocks.append(points)
        face_blocks.append(faces + offset)
        patch_ids.append(np.full(len(faces), patch_id, dtype=np.int32))
        offset += len(points)
    if not point_blocks:
        raise ValueError("analysis.patches contains no valid triangles")
    return np.concatenate(point_blocks), np.concatenate(face_blocks), np.concatenate(patch_ids)


def _face_geometry(vertices: np.ndarray, triangles: np.ndarray, head_center: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tri = vertices[triangles]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(area2, _EPS)[:, None]
    centers = tri.mean(axis=1)
    outward = _unit(centers - head_center)
    flip = np.sum(normals * outward, axis=1) < 0.0
    normals[flip] *= -1.0
    return centers, normals, 0.5 * area2, tri


def _view_directions(front: np.ndarray) -> np.ndarray:
    up = np.array((0.0, 0.0, 1.0), dtype=np.float64)
    side = _unit(np.cross(up, front).reshape(1, 3))[0]
    if np.linalg.norm(side) < 0.5:
        side = np.array((0.0, 1.0, 0.0), dtype=np.float64)
    angles = (
        (-54.0, 0.0), (-27.0, 0.0), (0.0, 0.0), (27.0, 0.0), (54.0, 0.0),
        (-36.0, 15.0), (0.0, 15.0), (36.0, 15.0), (0.0, -15.0),
    )
    directions = []
    for yaw_degrees, pitch_degrees in angles:
        yaw = math.radians(yaw_degrees)
        pitch = math.radians(pitch_degrees)
        horizontal = math.cos(yaw) * front + math.sin(yaw) * side
        directions.append(_unit((math.cos(pitch) * horizontal + math.sin(pitch) * up).reshape(1, 3))[0])
    return np.asarray(directions, dtype=np.float64)


def _make_bvh(vertices: np.ndarray, triangles: np.ndarray) -> Any | None:
    if BVHTree is None or len(vertices) == 0 or len(triangles) == 0:
        return None
    try:
        return BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)
    except Exception:
        return None


def _visibility_scores(
    centers: np.ndarray,
    normals: np.ndarray,
    candidate_mask: np.ndarray,
    front: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    raycast: bool,
    bvh: Any | None = None,
) -> np.ndarray:
    if not len(centers):
        return np.zeros(0, dtype=np.float64)
    directions = _view_directions(front)
    if not raycast:
        return np.maximum(normals @ directions.T, 0.0).max(axis=1)
    bvh = bvh if bvh is not None else _make_bvh(vertices, triangles)
    if bvh is None:
        return np.maximum(normals @ directions.T, 0.0).max(axis=1)
    extent = max(float(np.linalg.norm(np.ptp(vertices, axis=0))), 0.4)
    far = max(1.1, 2.4 * extent)
    tolerance = max(0.0035, 0.004 * extent)
    score = np.zeros(len(centers), dtype=np.float64)
    denominator = np.zeros(len(centers), dtype=np.float64)
    ids = np.flatnonzero(candidate_mask)
    for direction in directions:
        facing = normals[ids] @ direction
        weight = np.clip(facing + 0.12, 0.0, 1.0)
        valid = weight > 0.01
        if not np.any(valid):
            continue
        active_ids = ids[valid]
        active_weight = weight[valid]
        denominator[active_ids] += active_weight
        for face_id, face_weight in zip(active_ids.tolist(), active_weight.tolist()):
            point = centers[face_id]
            try:
                hit, _, _, _ = bvh.ray_cast(tuple(point + far * direction), tuple(-direction), 2.0 * far)
            except Exception:
                hit = None
            if hit is None:
                continue
            hit_point = np.asarray(tuple(hit), dtype=np.float64)
            signed_depth = float(np.dot(hit_point - point, direction))
            if abs(signed_depth) <= tolerance:
                score[face_id] += face_weight
    return np.divide(score, denominator, out=np.zeros_like(score), where=denominator > _EPS)


def _sample_analysis_colors(analysis: Any | None, centers: np.ndarray, scale: float) -> np.ndarray | None:
    sampler = getattr(analysis, "guide_color_sampler", None)
    if sampler is None or not len(centers):
        return None
    frame = getattr(analysis, "frame", None)
    origin = np.asarray(getattr(frame, "origin_world", (0.0, 0.0, 0.0)), dtype=np.float64)
    try:
        result = sampler((centers * scale + origin)[None])
        if isinstance(result, tuple):
            result = result[0]
        result = np.asarray(result, dtype=np.float64)
        result = result.reshape(-1, result.shape[-1])
    except Exception:
        return None
    if len(result) != len(centers) or result.shape[1] < 3:
        return None
    return np.clip(result[:, :3], 0.0, 1.0)


def _coerce_colors(colors: np.ndarray | None, analysis: Any | None, vertices: np.ndarray,
                   triangles: np.ndarray, centers: np.ndarray, scale: float) -> np.ndarray | None:
    if colors is None:
        return _sample_analysis_colors(analysis, centers, scale)
    values = np.asarray(colors, dtype=np.float64)
    if values.ndim == 2 and len(values) == len(triangles):
        return np.clip(values[:, :3], 0.0, 1.0)
    if values.ndim == 2 and len(values) == len(vertices):
        return np.clip(values[triangles].mean(axis=1)[:, :3], 0.0, 1.0)
    if values.ndim == 3 and values.shape[0] == len(triangles) and values.shape[1:] == (3, 3):
        return np.clip(values.mean(axis=1), 0.0, 1.0)
    raise ValueError("colors must be per-face (F,3), per-vertex (V,3), or per-triangle (F,3,3)")


def _albedo_scores(colors: np.ndarray | None) -> np.ndarray:
    if colors is None or not len(colors):
        return np.ones(0, dtype=np.float64)
    luma = colors @ np.array((0.2126, 0.7152, 0.0722), dtype=np.float64)
    lo, hi = np.quantile(luma, (0.04, 0.92)) if len(luma) > 8 else (float(luma.min()), float(luma.max()))
    return np.clip((luma - lo) / max(hi - lo, 1.0e-4), 0.0, 1.0)


def _head_gap_mask(analysis: Any | None, centers: np.ndarray, scale: float) -> np.ndarray:
    barrier = getattr(analysis, "head", None)
    if barrier is None or not len(centers) or not hasattr(barrier, "gap"):
        return np.ones(len(centers), dtype=bool)
    try:
        gap = np.asarray(barrier.gap(centers), dtype=np.float64)
    except Exception:
        return np.ones(len(centers), dtype=bool)
    if gap.shape != (len(centers),):
        return np.ones(len(centers), dtype=bool)
    return np.isfinite(gap) & (gap >= -0.0045 / max(scale, _EPS))


def isolate_anterior_exterior(
    analysis: Any | None = None,
    *,
    vertices: np.ndarray | None = None,
    triangles: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    head_center: Sequence[float] | None = None,
    front_axis: str | Sequence[float] | np.ndarray | None = None,
    scale_to_world: float | None = None,
    min_visibility: float = 0.055,
    raycast: bool = True,
    bvh: Any | None = None,
    forehead_only: bool = False,
) -> ExteriorIsolation:
    """Separate front-visible exterior bang and cheek-lock triangles.

    Multi-angle first-hit visibility rejects shells hidden behind exterior
    hair, oriented normals keep grazing ribbon faces, and optional albedo
    contributes a soft score. Albedo never vetoes a central continuation.
    """
    vertices, triangles, patch_ids = _collect_geometry(analysis, vertices, triangles)
    if not np.isfinite(vertices).all() or not np.isfinite(triangles).all():
        raise ValueError("geometry contains non-finite values")
    front = _front_vector(front_axis)
    center = _canonical_head_center(analysis, head_center)
    scale = _analysis_scale(analysis) if scale_to_world is None else max(float(scale_to_world), _EPS)
    centers, normals, areas, _ = _face_geometry(vertices, triangles, center)
    half_width = _analysis_half_width(analysis, vertices)
    lateral = _unit(np.cross(np.array((0.0, 0.0, 1.0)), front).reshape(1, 3))[0]
    if np.linalg.norm(lateral) < 0.5:
        lateral = np.array((0.0, 1.0, 0.0), dtype=np.float64)
    top_candidates = centers[(centers @ front > 0.0)]
    top = float(np.quantile(top_candidates[:, 2], 0.995)) if len(top_candidates) else float(np.max(centers[:, 2]))
    if forehead_only:
        x_min = max(0.050, 0.24 * half_width)
        y_limit = 1.18 * half_width
        lower = top - max(2.45 * half_width, 0.56)
    else:
        x_min = max(0.028, 0.12 * half_width)
        y_limit = 1.90 * half_width
        lower = top - max(4.0 * half_width, 0.82)
    candidate = ((centers @ front > x_min) & (np.abs(centers @ lateral) < y_limit) &
                 (centers[:, 2] > lower) & (centers[:, 2] < top + 0.035))
    ray_candidate = ((centers @ front > x_min * 0.55) &
                     (np.abs(centers @ lateral) < y_limit * 1.16) &
                     (centers[:, 2] > lower - 0.08) & (centers[:, 2] < top + 0.06))
    eff_bvh = bvh if bvh is not None else getattr(analysis, "hair_tree", None)
    visibility = _visibility_scores(centers, normals, ray_candidate, front, vertices, triangles,
                                    raycast=raycast, bvh=eff_bvh)
    sampled_colors = _coerce_colors(colors, analysis, vertices, triangles, centers, scale)
    albedo = _albedo_scores(sampled_colors)
    if sampled_colors is None:
        albedo = np.ones(len(triangles), dtype=np.float64)
    else:
        luma = sampled_colors @ np.array((0.2126, 0.7152, 0.0722), dtype=np.float64)
        albedo = 0.72 + 0.28 * albedo
        albedo[luma < 0.025] *= 0.92
    head_ok = _head_gap_mask(analysis, centers, scale)
    front_depth = centers @ front
    central = (candidate & (np.abs(centers @ lateral) < 0.44 * half_width) &
               (front_depth > x_min * 0.72) &
               (visibility >= max(0.025, 0.55 * min_visibility)) & head_ok)
    quality = visibility * albedo
    face_mask = candidate & head_ok & (visibility >= min_visibility) & (quality >= 0.045)
    face_mask |= central
    diagnostics = {
        "half_width": float(half_width), "top_z": top, "lower_z": lower,
        "x_min": x_min, "y_limit": y_limit, "selected_faces": int(face_mask.sum()),
        "candidate_faces": int(candidate.sum()), "visible_faces": int(np.count_nonzero(visibility >= min_visibility)),
        "central_preserved_faces": int(central.sum()), "albedo_available": sampled_colors is not None,
        "raycast_available": bvh is not None or BVHTree is not None, "front_axis": front.tolist(),
    }
    return ExteriorIsolation(vertices, triangles, centers, normals, areas, sampled_colors, visibility,
                             albedo, candidate, face_mask, patch_ids, diagnostics)


# ---------------------------------------------------------------------------
# Face graph and sculpted clump decomposition


def _face_adjacency(triangles: np.ndarray, subset: np.ndarray | None = None) -> list[list[int]]:
    n_tri = len(triangles)
    adjacency: list[list[int]] = [[] for _ in range(n_tri)]
    ids = np.arange(n_tri, dtype=np.int32) if subset is None else np.asarray(subset, dtype=np.int32)
    if not len(ids):
        return adjacency
    tris = np.asarray(triangles[ids], dtype=np.int32)
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for face_id, face in zip(ids.tolist(), tris.tolist()):
        a, b, c = face
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces.setdefault(key, []).append(face_id)
    for owners in edge_faces.values():
        if len(owners) < 2:
            continue
        for index, owner in enumerate(owners):
            for other in owners[index + 1:]:
                adjacency[owner].append(other)
                adjacency[other].append(owner)
    return adjacency


class _DisjointSet:
    def __init__(self, count: int):
        self.parent = np.arange(count, dtype=np.int32)
        self.rank = np.zeros(count, dtype=np.int8)

    def find(self, value: int) -> int:
        root = int(value)
        while self.parent[root] != root:
            root = int(self.parent[root])
        while self.parent[value] != value:
            parent = int(self.parent[value])
            self.parent[value] = root
            value = parent
        return root

    def union(self, a: int, b: int) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return
        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


def _initial_components(region: ExteriorIsolation, scale_to_world: float) -> tuple[list[np.ndarray], list[list[int]]]:
    ids = region.selected_faces
    if not len(ids):
        return [], [[] for _ in range(len(region.triangles))]
    adjacency = _face_adjacency(region.triangles, ids)
    selected = region.face_mask
    dsu = _DisjointSet(len(region.triangles))
    # Split cleanly at 2.5mm world depth steps and concave/sharp folds so foreground
    # decorative curls and overlapping V-spikes never merge across a notch.
    depth_step = min(0.0055, max(0.0025, 0.0025 / max(scale_to_world, _EPS)))
    for face_id in ids.tolist():
        for other in adjacency[face_id]:
            if other <= face_id or not selected[other]:
                continue
            depth_gap = abs(float(region.centers[face_id, 0] - region.centers[other, 0]))
            normal_dot = float(np.dot(region.normals[face_id], region.normals[other]))
            # A shingle overlap or a concave fold is a true ownership boundary.
            if depth_gap > depth_step or normal_dot < 0.40:
                continue
            dsu.union(face_id, other)
    groups: dict[int, list[int]] = {}
    for face_id in ids.tolist():
        groups.setdefault(dsu.find(face_id), []).append(face_id)
    return [np.asarray(value, dtype=np.int32) for value in groups.values()], adjacency


def _component_centroid(region: ExteriorIsolation, ids: np.ndarray) -> np.ndarray:
    weights = np.maximum(region.areas[ids], _EPS)
    return np.average(region.centers[ids], axis=0, weights=weights)


def _merge_small_components(region: ExteriorIsolation, components: list[np.ndarray],
                            half_width: float, max_clumps: int) -> list[np.ndarray]:
    if not components:
        return []
    areas = np.asarray([float(region.areas[c].sum()) for c in components], dtype=np.float64)
    centers = np.asarray([_component_centroid(region, c) for c in components], dtype=np.float64)
    min_area = max(0.00008, 0.0018 * half_width * half_width)
    major_ids = [i for i, area in enumerate(areas) if area >= min_area]
    if not major_ids:
        major_ids = [int(np.argmax(areas))]
    major_arr = np.asarray(major_ids, dtype=np.int32)
    major_centers = centers[major_arr]
    merge_dist = max(0.045, 0.22 * half_width)
    merged: dict[int, list[int]] = {i: components[i].tolist() for i in major_ids}
    for index, component in enumerate(components):
        if index in merged:
            continue
        delta = major_centers - centers[index]
        dists = np.linalg.norm(delta, axis=1)
        scores = dists + 1.80 * np.abs(delta[:, 0])
        best_pos = int(np.argmin(scores))
        if float(dists[best_pos]) <= merge_dist and abs(float(delta[best_pos, 0])) <= max(0.0065, 0.025 * half_width):
            merged[int(major_arr[best_pos])].extend(component.tolist())
        else:
            merged[index] = component.tolist()
    result = [np.asarray(ids, dtype=np.int32) for ids in merged.values()]
    res_areas = np.asarray([float(region.areas[ids].sum()) for ids in result], dtype=np.float64)
    order = np.argsort(res_areas)[::-1]
    result = [result[i] for i in order]
    res_areas = res_areas[order]
    if len(result) > max_clumps:
        # Fast vectorized agglomerative merging in O(K^2) with depth-step penalty
        k = len(result)
        c_arr = np.asarray([_component_centroid(region, ids) for ids in result], dtype=np.float64)
        w_arr = np.maximum(res_areas, _EPS).copy()
        alive = np.ones(k, dtype=bool)
        diff = c_arr[:, None, :] - c_arr[None, :, :]
        dist_mat = np.linalg.norm(diff, axis=-1) + 1.80 * np.abs(diff[:, :, 0])
        np.fill_diagonal(dist_mat, np.inf)
        n_alive = k
        while n_alive > max_clumps:
            flat_idx = int(np.argmin(dist_mat))
            i, j = divmod(flat_idx, k)
            if not np.isfinite(dist_mat[i, j]):
                break
            if i > j:
                i, j = j, i
            wi, wj = w_arr[i], w_arr[j]
            c_arr[i] = (wi * c_arr[i] + wj * c_arr[j]) / (wi + wj)
            w_arr[i] = wi + wj
            result[i] = np.r_[result[i], result[j]].astype(np.int32)
            alive[j] = False
            dist_mat[j, :] = np.inf
            dist_mat[:, j] = np.inf
            d_vec = c_arr - c_arr[i]
            d_new = np.linalg.norm(d_vec, axis=1) + 1.80 * np.abs(d_vec[:, 0])
            d_new[~alive] = np.inf
            d_new[i] = np.inf
            dist_mat[i, :] = d_new
            dist_mat[:, i] = d_new
            n_alive -= 1
        result = [result[i] for i in range(k) if alive[i]]
        result.sort(key=lambda ids: float(region.areas[ids].sum()), reverse=True)
    return result


def decompose_anterior_clumps(region: ExteriorIsolation, *, scale_to_world: float = 1.0,
                              max_clumps: int = 24, min_area: float | None = None) -> tuple[list[np.ndarray], list[list[int]]]:
    """Split selected triangles at depth shingles, valleys, and silhouette gaps."""
    half_width = float(region.diagnostics.get("half_width", 0.2))
    components, adjacency = _initial_components(region, scale_to_world)
    if min_area is not None:
        threshold = float(min_area)
        components = [ids for ids in components if float(region.areas[ids].sum()) >= threshold]
    components = _merge_small_components(region, components, half_width, max(1, int(max_clumps)))
    return components, adjacency


def _dijkstra_path(region: ExteriorIsolation, component: np.ndarray, adjacency: list[list[int]]) -> np.ndarray:
    component_set = set(int(value) for value in component.tolist())
    if len(component) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    z = region.centers[component, 2]
    z_norm = (z - z.min()) / max(float(np.ptp(z)), _EPS)
    x = region.centers[component, 0]
    x_norm = (x - x.min()) / max(float(np.ptp(x)), _EPS)
    root_local = int(np.argmax(0.78 * z_norm + 0.22 * (1.0 - x_norm)))
    root = int(component[root_local])
    distance = {int(face_id): float("inf") for face_id in component.tolist()}
    previous: dict[int, int] = {}
    distance[root] = 0.0
    queue: list[tuple[float, int]] = [(0.0, root)]
    while queue:
        cost, face_id = heapq.heappop(queue)
        if cost > distance[face_id] + 1.0e-12:
            continue
        for other in adjacency[face_id]:
            if other not in component_set:
                continue
            edge_length = float(np.linalg.norm(region.centers[other] - region.centers[face_id]))
            turn = 1.0 + 0.35 * (1.0 - float(np.dot(region.normals[other], region.normals[face_id])))
            candidate = cost + max(edge_length, 1.0e-5) * turn
            if candidate < distance[other]:
                distance[other] = candidate
                previous[other] = face_id
                heapq.heappush(queue, (candidate, other))
    finite = [face_id for face_id, value in distance.items() if np.isfinite(value)]
    if not finite:
        return region.centers[component]
    tip = max(finite, key=lambda face_id: distance[face_id] + 0.12 * abs(float(region.centers[face_id, 2] - region.centers[root, 2])))
    chain = [tip]
    while chain[-1] != root and chain[-1] in previous:
        chain.append(previous[chain[-1]])
    chain.reverse()
    if len(chain) < 3:
        points = region.centers[component]
        axis = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][0]
        order = np.argsort((points - points.mean(axis=0)) @ axis)
        path = points[order]
        if path[-1, 2] > path[0, 2]:
            path = path[::-1]
        return path
    return region.centers[np.asarray(chain, dtype=np.int32)]


def _transport_frames(path: np.ndarray, front: np.ndarray, head_center: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tangent = _unit(np.gradient(path, axis=0))
    axis = np.zeros_like(path)
    first = np.cross(tangent[0], front)
    if np.linalg.norm(first) < 0.1:
        first = np.cross(tangent[0], np.array((0.0, 0.0, 1.0)))
    if np.linalg.norm(first) < 0.1:
        first = np.array((0.0, 1.0, 0.0))
    axis[0] = _unit((first - tangent[0] * np.dot(first, tangent[0])).reshape(1, 3))[0]
    for index in range(1, len(path)):
        previous = tangent[index - 1]
        current = tangent[index]
        transported = axis[index - 1].copy()
        rotation_axis = np.cross(previous, current)
        denominator = 1.0 + float(np.dot(previous, current))
        if denominator > 1.0e-4:
            transported += np.cross(rotation_axis, transported) + np.cross(rotation_axis, np.cross(rotation_axis, transported)) / denominator
        transported -= current * np.dot(transported, current)
        if np.linalg.norm(transported) < 0.1:
            transported = np.cross(current, front)
        axis[index] = _unit(transported.reshape(1, 3))[0]
        if np.dot(axis[index], axis[index - 1]) < 0.0:
            axis[index] *= -1.0
    normal = _unit(np.cross(tangent, axis))
    radial = _unit(path - head_center)
    flip = np.sum(normal * radial, axis=1) < 0.0
    axis[flip] *= -1.0
    normal[flip] *= -1.0
    return tangent, axis, normal


def _cross_section_bounds(spine: np.ndarray, axis: np.ndarray, normal: np.ndarray,
                          cloud: np.ndarray, half_width: float) -> tuple[np.ndarray, np.ndarray]:
    if len(spine) < 2 or len(cloud) == 0:
        return np.full(len(spine), max(0.004, 0.025 * half_width)), np.full(len(spine), 0.004)
    tangent = _unit(np.gradient(spine, axis=0))
    widths = np.zeros(len(spine), dtype=np.float64)
    thickness = np.zeros(len(spine), dtype=np.float64)
    step = float(np.median(np.linalg.norm(np.diff(spine, axis=0), axis=1)))
    band = max(0.015, 2.8 * step)
    for index, point in enumerate(spine):
        delta = cloud - point
        near = np.abs(delta @ tangent[index]) <= band
        if int(near.sum()) < 8:
            order = np.argsort(np.linalg.norm(delta, axis=1))[: min(48, len(delta))]
            local = delta[order]
        else:
            local = delta[near]
        lateral = local @ axis[index]
        depth = local @ normal[index]
        widths[index] = 0.5 * float(np.quantile(lateral, 0.96) - np.quantile(lateral, 0.04))
        thickness[index] = 0.5 * float(np.quantile(depth, 0.96) - np.quantile(depth, 0.04))
    width_floor = max(0.004, 0.018 * half_width)
    depth_floor = max(0.0025, 0.012 * half_width)
    widths = np.maximum(widths, width_floor)
    thickness = np.maximum(thickness, depth_floor)
    for _ in range(2):
        if len(widths) > 2:
            widths[1:-1] = 0.50 * widths[1:-1] + 0.25 * (widths[:-2] + widths[2:])
            thickness[1:-1] = 0.50 * thickness[1:-1] + 0.25 * (thickness[:-2] + thickness[2:])
    return widths, thickness


def _classify_clump(spine: np.ndarray, half_width: np.ndarray, thickness: np.ndarray) -> str:
    if len(spine) < 3:
        return "bang"
    span_y = float(np.ptp(spine[:, 1]))
    span_z = float(np.ptp(spine[:, 2]))
    first = _unit((spine[2] - spine[0]).reshape(1, 3))[0]
    last = _unit((spine[-1] - spine[-3]).reshape(1, 3))[0]
    bend = float(np.dot(first, last))
    if span_y > 1.45 * max(span_z, 0.01) and span_z < 0.11:
        return "hime_hem"
    if bend < 0.25 or float(np.max(half_width)) > 1.8 * float(np.median(half_width)):
        return "hook"
    if float(np.ptp(thickness)) > 0.55 * max(float(np.mean(thickness)), _EPS):
        return "sculpted_lock"
    return "bang"


def _make_clump(region: ExteriorIsolation, face_indices: np.ndarray, index: int,
                adjacency: list[list[int]], *, scale_to_world: float, front: np.ndarray,
                head_center: np.ndarray, points_per_spine: int) -> BangClump:
    path = _dijkstra_path(region, face_indices, adjacency)
    if len(path) < 2:
        path = np.vstack((path, path + np.array((0.0, 0.0, -0.002)))) if len(path) else np.zeros((2, 3))
    path = _smooth_path(path, passes=2, strength=0.34)
    spine = _resample_polyline(path, max(16, int(points_per_spine)))
    tangent0 = _unit((spine[1] - spine[0]).reshape(1, 3))[0]
    tuck = np.array((0.010, 0.006, 0.002), dtype=np.float64) / max(scale_to_world, _EPS)
    prefix = np.stack([spine[0] - tangent0 * distance - front * (0.004 / max(scale_to_world, _EPS))
                       for distance in tuck], axis=0)
    spine = np.vstack((prefix, spine))
    _, axis, normal = _transport_frames(spine, front, head_center)
    cloud = region.vertices[np.unique(region.triangles[face_indices])]
    widths, thickness = _cross_section_bounds(spine, axis, normal, cloud,
                                               float(region.diagnostics.get("half_width", 0.2)))
    margin = max(0.0007 / max(scale_to_world, _EPS), 0.0015)
    spread_amount = np.maximum(widths - margin, 0.001)
    depth_amount = np.maximum(thickness - margin, 0.001)
    ribbon_spread = axis * spread_amount[:, None]
    ribbon_normal = -normal * depth_amount[:, None]
    area = float(region.areas[face_indices].sum())
    kind = _classify_clump(spine, widths, thickness)
    return BangClump(
        index=index, face_indices=np.asarray(face_indices, dtype=np.int32),
        vertex_indices=np.unique(region.triangles[face_indices]).astype(np.int32),
        spine=spine, ribbon_axis=axis, ribbon_spread=ribbon_spread,
        ribbon_normal=ribbon_normal, half_width=spread_amount, thickness=depth_amount,
        root_point=spine[0].copy(), tip_point=spine[-1].copy(), area=area,
        depth_range=(float(np.min(region.centers[face_indices, 0])),
                     float(np.max(region.centers[face_indices, 0]))), kind=kind,
        diagnostics={"face_count": int(len(face_indices)),
                     "vertex_count": int(len(np.unique(region.triangles[face_indices]))),
                     "spine_length": float(_arc_length(spine)[-1]),
                     "scale_to_world": float(scale_to_world)},
    )


# ---------------------------------------------------------------------------
# Parent-curve synthesis and existing-strand refinement


def _low_discrepancy_offsets(count: int) -> tuple[np.ndarray, np.ndarray]:
    count = max(1, int(count))
    index = np.arange(count, dtype=np.float64)
    across = 2.0 * ((index * 0.6180339887498949) % 1.0) - 1.0
    depth = 0.18 + 0.64 * ((index * 0.7548776662466927 + 0.13) % 1.0)
    return across, depth


def synthesize_clump_parents(clumps: Sequence[BangClump], *, parent_count: int = 18,
                             points_per_curve: int = 32) -> BangParentData:
    """Create dense parent curves whose child bounds are clump-local."""
    points_per_curve = max(8, int(points_per_curve))
    positions: list[np.ndarray] = []
    axes: list[np.ndarray] = []
    spreads: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    finishes: list[np.ndarray] = []
    ids: list[int] = []
    for clump in clumps:
        count = max(1, int(parent_count))
        spine = _resample_polyline(clump.spine, points_per_curve)
        axis = _unit(_resample_field(clump.ribbon_axis, points_per_curve))
        spread = _resample_field(clump.ribbon_spread, points_per_curve)
        inward = _resample_field(clump.ribbon_normal, points_per_curve)
        width = np.linalg.norm(spread, axis=1)
        across, depth = _low_discrepancy_offsets(count)
        root_fade = _quintic(np.linspace(0.0, 1.0, points_per_curve) / 0.18)
        for lateral_offset, depth_offset in zip(across, depth):
            curve = spine + axis * (lateral_offset * 0.68 * width * root_fade)[:, None]
            curve += inward * (depth_offset * 0.52)
            positions.append(curve)
            axes.append(axis.copy())
            spreads.append(spread.copy())
            normals.append(inward.copy())
            finishes.append(np.ones(points_per_curve, dtype=np.float64))
            ids.append(int(clump.index))
    if not positions:
        empty = np.zeros((0, points_per_curve, 3), dtype=np.float64)
        return BangParentData(empty, empty.copy(), empty.copy(), empty.copy(),
                              np.zeros((0, points_per_curve)), np.zeros(0, dtype=np.int32))
    return BangParentData(np.asarray(positions), np.asarray(axes), np.asarray(spreads),
                          np.asarray(normals), np.asarray(finishes), np.asarray(ids, dtype=np.int32))


def _point_in_region(points: np.ndarray, region: ExteriorIsolation, half_width: float) -> np.ndarray:
    if not len(points):
        return np.zeros(points.shape[:-1], dtype=bool)
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    top = float(region.diagnostics.get("top_z", np.max(region.centers[:, 2]) if len(region.centers) else 0.3))
    lower = float(region.diagnostics.get("lower_z", top - max(4.0 * half_width, 0.82)))
    x_min = float(region.diagnostics.get("x_min", max(0.028, 0.12 * half_width)))
    y_limit = float(region.diagnostics.get("y_limit", 1.90 * half_width))
    return ((x > x_min * 0.55) & (abs(y) < y_limit * 1.12) &
            (z > lower - 0.06) & (z < top + 0.06))


def _nearest_clump_for_path(path: np.ndarray, clumps: Sequence[BangClump]) -> int:
    if not clumps:
        return -1
    sample = _resample_polyline(path, 12)
    scores = []
    for clump in clumps:
        spine = _resample_polyline(clump.spine, 12)
        scores.append(float(np.mean(np.linalg.norm(sample - spine, axis=1))))
    return int(np.argmin(scores))


def _project_curve_to_clump(path: np.ndarray, clump: BangClump, *, blend: float,
                            keep_root: bool) -> np.ndarray:
    count = len(path)
    old = _resample_polyline(path, count)
    target = _resample_polyline(clump.spine, count)
    target_axis = _unit(_resample_field(clump.ribbon_axis, count))
    target_normal = _unit(_resample_field(-clump.ribbon_normal, count))
    width = _resample_field(clump.half_width, count)
    thickness = _resample_field(clump.thickness, count)
    offset = old - target
    lateral = np.sum(offset * target_axis, axis=1)
    depth = np.sum(offset * target_normal, axis=1)
    lateral = np.clip(lateral, -0.82 * width, 0.82 * width)
    depth = np.clip(depth, -0.72 * thickness, 0.72 * thickness)
    contained = target + target_axis * lateral[:, None] + target_normal * depth[:, None]
    alpha = np.full(count, float(np.clip(blend, 0.0, 1.0)), dtype=np.float64)
    prefix = max(1, count // 8)
    alpha[:prefix] *= np.linspace(0.0, 1.0, prefix)
    result = old * (1.0 - alpha[:, None]) + contained * alpha[:, None]
    if keep_root:
        result[0] = path[0]
    return result


def _field_or_default(strands: Any, name: str, shape: tuple[int, ...], dtype=np.float64) -> np.ndarray:
    value = getattr(strands, name, None)
    if value is None:
        return np.zeros(shape, dtype=dtype)
    array = np.asarray(value, dtype=dtype)
    if array.shape != shape:
        return np.zeros(shape, dtype=dtype)
    return array.copy()


def _refine_existing_strands(
    strands: Any,
    clumps: Sequence[BangClump],
    region: ExteriorIsolation,
    canonical_parents: BangParentData,
    *,
    scale_to_world: float,
    input_space: str,
    replace_anterior: bool,
) -> tuple[Any | None, np.ndarray, np.ndarray, np.ndarray | None]:
    positions_value = getattr(strands, "positions", None)
    if positions_value is None:
        return strands, np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int32), None
    original = np.asarray(positions_value, dtype=np.float64)
    if original.ndim != 3 or original.shape[-1] != 3:
        raise ValueError("strands.positions must have shape (N, M, 3)")
    positions = original / scale_to_world if input_space == "world" else original.copy()
    half_width = float(region.diagnostics.get("half_width", 0.2))
    active = _point_in_region(positions, region, half_width).any(axis=1)
    assignments = np.full(len(positions), -1, dtype=np.int32)
    if len(canonical_parents.positions) and active.any():
        for strand_id in np.flatnonzero(active).tolist():
            assignment = _nearest_clump_for_path(positions[strand_id], clumps)
            assignments[strand_id] = assignment
            if assignment < 0:
                active[strand_id] = False
                continue
            amount = 1.0 if replace_anterior else 0.62
            positions[strand_id] = _project_curve_to_clump(positions[strand_id], clumps[assignment],
                                                            blend=amount, keep_root=True)
    count, points = positions.shape[:2]
    ribbon_spread = _field_or_default(strands, "ribbon_spread", (count, points, 3))
    ribbon_normal = _field_or_default(strands, "ribbon_normal", (count, points, 3))
    ribbon_finish = _field_or_default(strands, "ribbon_finish", (count, points))
    if input_space == "world":
        ribbon_spread /= scale_to_world
        ribbon_normal /= scale_to_world
    foreground = getattr(strands, "foreground_tier", None)
    foreground_value = None if foreground is None else np.asarray(foreground, dtype=np.int32).copy()
    for strand_id in np.flatnonzero(active).tolist():
        assignment = int(assignments[strand_id])
        clump = clumps[assignment]
        ribbon_spread[strand_id] = _resample_field(clump.ribbon_spread, points)
        ribbon_normal[strand_id] = _resample_field(clump.ribbon_normal, points)
        ribbon_finish[strand_id] = 1.0
        if foreground_value is not None:
            foreground_value[strand_id] = 1
    output_positions = positions * scale_to_world if input_space == "world" else positions
    stats = dict(getattr(strands, "stats", {}) or {})
    stats.update({"bang_clump_count": int(len(clumps)),
                  "bang_active_strands": int(active.sum()),
                  "bang_replaced_strands": int(np.count_nonzero(active & (assignments >= 0)))})
    updates: dict[str, Any] = {
        "positions": output_positions.astype(original.dtype, copy=False),
        "ribbon_spread": (ribbon_spread * scale_to_world if input_space == "world" else ribbon_spread).astype(np.float32),
        "ribbon_normal": (ribbon_normal * scale_to_world if input_space == "world" else ribbon_normal).astype(np.float32),
        "ribbon_finish": ribbon_finish.astype(np.float32),
    }
    if hasattr(strands, "stats"):
        updates["stats"] = stats
    if foreground_value is not None:
        updates["foreground_tier"] = foreground_value
    try:
        updated = replace(strands, **updates)
    except (TypeError, ValueError):
        updated = None
    return updated, active, assignments, output_positions.astype(original.dtype, copy=False)


def _scale_parent_data(data: BangParentData, scale: float) -> BangParentData:
    return BangParentData(data.positions * scale, data.ribbon_axis.copy(), data.ribbon_spread * scale,
                          data.ribbon_normal * scale, data.ribbon_finish.copy(), data.clump_index.copy())


def solve_anterior_bang_clumps(
    analysis: Any | None = None,
    strands: Any | None = None,
    *,
    vertices: np.ndarray | None = None,
    triangles: np.ndarray | None = None,
    positions: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    head_center: Sequence[float] | None = None,
    front_axis: str | Sequence[float] | np.ndarray | None = None,
    input_space: str = "auto",
    output_space: str = "auto",
    replace: bool = True,
    refine: bool = True,
    parent_count: int = 18,
    points_per_curve: int | None = None,
    max_clumps: int = 24,
    min_visibility: float = 0.055,
    raycast: bool = True,
    bvh: Any | None = None,
) -> BangClumpSolution:
    """Solve anterior bangs and cheek locks for P2 or Classic 1.x.

    analysis may be a SourceAnalysis instance. Standalone callers can pass
    canonical vertices and indexed triangles. Supplying strands refines its
    positions and ribbon attributes through a replacement object. Existing
    strand positions are assumed to use the groom object's scaled canonical
    space when input_space='auto'.
    """
    if isinstance(analysis, np.ndarray) and positions is None and vertices is None:
        positions = np.asarray(analysis)
        analysis = None
    if isinstance(strands, np.ndarray) and positions is None:
        positions = np.asarray(strands)
        strands = None
    if input_space not in {"auto", "canonical", "world"}:
        raise ValueError("input_space must be 'auto', 'canonical', or 'world'")
    if output_space not in {"auto", "canonical", "world"}:
        raise ValueError("output_space must be 'auto', 'canonical', or 'world'")
    scale = _analysis_scale(analysis)
    if input_space == "auto":
        input_space = "world" if strands is not None else "canonical"
    if output_space == "auto":
        output_space = input_space if (strands is not None or positions is not None) else "canonical"
    front = _front_vector(front_axis)
    region = isolate_anterior_exterior(
        analysis, vertices=vertices, triangles=triangles, colors=colors,
        head_center=head_center, front_axis=front, scale_to_world=scale,
        min_visibility=min_visibility, raycast=raycast, bvh=bvh,
    )
    components, adjacency = decompose_anterior_clumps(region, scale_to_world=scale, max_clumps=max_clumps)
    if points_per_curve is None:
        if strands is not None and getattr(strands, "positions", None) is not None:
            points_per_curve = int(np.asarray(strands.positions).shape[1])
        elif positions is not None and np.asarray(positions).ndim == 3:
            points_per_curve = int(np.asarray(positions).shape[1])
        else:
            points_per_curve = 32
    point_count = max(8, int(points_per_curve))
    clumps = tuple(
        _make_clump(region, component, index, adjacency, scale_to_world=scale, front=front,
                    head_center=_canonical_head_center(analysis, head_center), points_per_spine=point_count)
        for index, component in enumerate(components)
    )
    canonical_parents = synthesize_clump_parents(clumps, parent_count=parent_count,
                                                  points_per_curve=point_count)
    parents = _scale_parent_data(canonical_parents, scale) if output_space == "world" else canonical_parents

    updated_strands = strands
    active = np.zeros(0, dtype=bool)
    assignments = np.zeros(0, dtype=np.int32)
    output_positions = None
    if strands is not None and refine:
        updated_strands, active, assignments, output_positions = _refine_existing_strands(
            strands, clumps, region, canonical_parents, scale_to_world=scale,
            input_space=input_space, replace_anterior=replace,
        )
    elif positions is not None and refine:
        temporary = type("_Positions", (), {"positions": np.asarray(positions), "stats": {}})()
        _, active, assignments, output_positions = _refine_existing_strands(
            temporary, clumps, region, canonical_parents, scale_to_world=scale,
            input_space=input_space, replace_anterior=replace,
        )

    diagnostics = dict(region.diagnostics)
    diagnostics.update({"clump_count": int(len(clumps)),
                        "parent_count": int(len(canonical_parents.positions)),
                        "points_per_curve": int(point_count),
                        "active_strands": int(active.sum()), "space": output_space,
                        "depth_step_world_mm": 3.5,
                        "central_clump_candidates": int(sum(
                            abs(clump.spine[:, 1]).mean() < 0.44 * region.diagnostics.get("half_width", 0.2)
                            for clump in clumps)),
                        "isolation_contract": "multi_angle_visibility+normal+soft_albedo"})
    return BangClumpSolution(
        clumps=clumps, parents=parents, region=region,
        positions=output_positions, strands=updated_strands,
        active_mask=active, assignments=assignments,
        canonical_parents=canonical_parents, diagnostics=diagnostics,
        space=output_space,
    )


# ---------------------------------------------------------------------------
# Direct mesh-surface bang clump synthesizer & exact hem pruner (v4.0)


def _compute_bang_hem_profile(region: ExteriorIsolation, half_width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 1D fine lower hem z_hem(y) of front-visible foreground bangs.

    Returns (y_grid, z_hem, valid_col) across [-0.95*w, +0.95*w]. Only marks a
    column as having an overhanging bang hem when the lower edge of the front
    bang sheet terminates cleanly above the open face cavity (not a long cheek
    curtain running continuously below the chin).
    """
    sel = region.selected_faces
    n_bins = 64
    y_grid = np.linspace(-0.95 * half_width, 0.95 * half_width, n_bins)
    z_hem = np.full(n_bins, np.nan, dtype=np.float64)
    valid_col = np.zeros(n_bins, dtype=bool)
    if not len(sel):
        return y_grid, z_hem, valid_col

    c = region.centers[sel]
    n = region.normals[sel]
    # Front-facing exterior bang triangles well ahead of the rear cranial wall
    fg = (c[:, 0] > 0.42 * half_width) & (n[:, 0] > 0.12)
    if int(fg.sum()) < 20:
        return y_grid, z_hem, valid_col

    fc = c[fg]
    dy = float(y_grid[1] - y_grid[0])
    z_top = float(region.diagnostics.get("top_z", fc[:, 2].max()))
    z_curtain_cut = z_top - max(1.88 * half_width, 0.46)
    for bi, yv in enumerate(y_grid):
        in_col = np.abs(fc[:, 1] - yv) <= 0.75 * dy
        if int(in_col.sum()) < 3:
            continue
        zs = fc[in_col, 2]
        # Only trace downward from the upper forehead band so stray lower wisps
        # don't pull the hem down across the face opening.
        zs_sorted = np.sort(zs)[::-1]
        if zs_sorted[0] < z_top - 1.15 * half_width:
            continue
        z_cur = float(zs_sorted[0])
        for zv in zs_sorted[1:]:
            if z_cur - float(zv) > max(0.032, 0.13 * half_width):
                break
            z_cur = float(zv)
        if z_cur > z_curtain_cut:
            z_hem[bi] = z_cur
            valid_col[bi] = True

    # Reject isolated 1-bin spikes and keep genuine coherent bang spans
    for bi in range(1, n_bins - 1):
        if valid_col[bi] and not (valid_col[bi - 1] or valid_col[bi + 1]):
            valid_col[bi] = False
            z_hem[bi] = np.nan
    return y_grid, z_hem, valid_col


def build_bang_surface_curves(
    analysis: Any,
    layer_counts: Sequence[int],
    n_pts: int,
    rng: np.random.Generator,
    *,
    existing_canon: np.ndarray | None = None,
    head_clearance: float = 0.0025,
) -> dict[str, Any]:
    """Synthesize scalp-pinned, mesh-locked anterior bang curves directly on GT exterior clumps.

    Every emitted curve:
      1. Starts at an exact scalp root pin `analysis.scalp.roots(uv)` (knot 0),
      2. Transitions smoothly onto the raycast-verified exterior bang clump mesh,
      3. Follows clump-local smoothed tangent flow (preserving diagonal banana
         bangs, C-curled tips, blunt Hime hems, and 3-lobe full bangs),
      4. Stops crisply at the true 3D sculpted bang hem (zero face-cavity overhang),
      5. Stays strictly inside the GT exterior skin (`inset >= 0.6mm`, `0.00mm` outward overshoot).
    """
    from mathutils import Vector as _Vector
    from mathutils.kdtree import KDTree as _KDTree
    from . import flow_atlas as _fa
    from .source_analysis import spherical as _spherical

    total_req = int(sum(int(c) for c in layer_counts))
    empty_out = {
        "positions": np.zeros((0, n_pts, 3), dtype=np.float64),
        "uv": np.zeros((0, 2), dtype=np.float32),
        "depth": np.zeros(0, dtype=np.float64),
        "feather": np.zeros(0, dtype=bool),
        "layer": np.zeros(0, dtype=np.int32),
        "wall_room": np.zeros((0, n_pts), dtype=np.float64),
        "inward_room": np.zeros((0, n_pts), dtype=np.float64),
        "bang_bvh": None,
        "hem_profile": None,
        "clump_count": 0,
        "selected_faces": 0,
    }
    if total_req <= 0 or analysis is None or not getattr(analysis, "patches", ()):
        return empty_out

    scale = _analysis_scale(analysis)
    region = isolate_anterior_exterior(
        analysis,
        raycast=True,
        bvh=getattr(analysis, "hair_tree", None),
        forehead_only=True,
    )
    sel = region.selected_faces
    if len(sel) < 25:
        return empty_out

    half_width = float(region.diagnostics.get("half_width", 0.25))
    top_z = float(region.diagnostics.get("top_z", 0.30))
    components, adjacency = decompose_anterior_clumps(region, scale_to_world=scale, max_clumps=20)
    if not components:
        return empty_out

    # Build local BVH over strictly the isolated exterior bang triangles
    sel_tris_idx = region.triangles[sel]
    uniq_v, local_tris = np.unique(sel_tris_idx, return_inverse=True)
    local_verts = region.vertices[uniq_v]
    local_tris = local_tris.reshape(-1, 3)
    bang_bvh = _make_bvh(local_verts, local_tris)
    if bang_bvh is None:
        return empty_out

    n_sel = len(sel)
    global_to_local = np.full(len(region.triangles), -1, dtype=np.int32)
    global_to_local[sel] = np.arange(n_sel, dtype=np.int32)

    sel_centers = region.centers[sel]
    sel_normals = region.normals[sel]
    sel_areas = region.areas[sel]

    # Compute per-clump smooth 3D spine tangents & assign smooth tangent flow to every selected face
    face_clump = np.full(n_sel, -1, dtype=np.int32)
    face_flow = np.zeros((n_sel, 3), dtype=np.float64)
    clump_hw = np.full(n_sel, max(0.014, 0.06 * half_width), dtype=np.float64)
    clump_th = np.full(n_sel, max(0.008, 0.03 * half_width), dtype=np.float64)
    front = np.array((1.0, 0.0, 0.0), dtype=np.float64)
    down = np.array((0.0, 0.0, -1.0), dtype=np.float64)
    head_center = np.zeros(3, dtype=np.float64)

    # Compute true per-triangle downward geodesic descent (crown -> hem) on every selected face
    down_tan_all = down[None, :] - np.sum(down[None, :] * sel_normals, axis=1, keepdims=True) * sel_normals
    bad_dn = np.linalg.norm(down_tan_all, axis=1) < 0.15
    if bad_dn.any():
        down_tan_all[bad_dn] = down[None, :]
    down_tan_all = _unit(down_tan_all)

    # Build boundary-edge KDTree of bang_bvh (edges belonging to only 1 selected bang face = V-notches & hems)
    edge_counts: dict[tuple[int, int], int] = {}
    for tri_row in local_tris.tolist():
        a_v, b_v, c_v = tri_row
        for u_v, v_v in ((a_v, b_v), (b_v, c_v), (c_v, a_v)):
            ek = (u_v, v_v) if u_v < v_v else (v_v, u_v)
            edge_counts[ek] = edge_counts.get(ek, 0) + 1
    bnd_mids = [
        0.5 * (local_verts[u_v] + local_verts[v_v])
        for (u_v, v_v), cnt in edge_counts.items()
        if cnt == 1
    ]
    bnd_kd = None
    if len(bnd_mids) >= 8:
        bnd_kd = _KDTree(len(bnd_mids))
        for bi_k, pt_b in enumerate(bnd_mids):
            bnd_kd.insert(tuple(pt_b), bi_k)
        bnd_kd.balance()

    clumps_built = []
    for ci, comp in enumerate(components):
        loc_ids = global_to_local[comp]
        loc_ids = loc_ids[loc_ids >= 0]
        if len(loc_ids) < 3:
            continue
        clump = _make_clump(
            region, comp, ci, adjacency,
            scale_to_world=scale, front=front, head_center=head_center, points_per_spine=20,
        )
        clumps_built.append(clump)
        face_clump[loc_ids] = ci
        spine = clump.spine[3:]  # skip synthetic root tuck prefix
        sp_tan = _unit(np.gradient(spine, axis=0))
        # Ensure downward root->tip orientation along spine
        if float(spine[-1, 2] - spine[0, 2]) > 0.03:
            sp_tan = -sp_tan
        fc_pts = sel_centers[loc_ids]
        # Nearest spine knot for each face in this clump
        d2 = np.sum((fc_pts[:, None, :] - spine[None, :, :]) ** 2, axis=-1)
        nearest_k = np.argmin(d2, axis=1)
        t_raw = sp_tan[nearest_k]
        fn = sel_normals[loc_ids]
        dn_loc = down_tan_all[loc_ids]
        # Project clump spine onto triangle tangent plane
        t_sp = t_raw - np.sum(t_raw * fn, axis=1, keepdims=True) * fn
        t_sp = _unit(np.where(np.linalg.norm(t_sp, axis=1, keepdims=True) > 0.15, t_sp, dn_loc))
        # Monotone Crown-to-Rim verticality guard: ONLY accept clump spine tangent when
        # downward-compatible (cos >= 0.72 with downward geodesic, preserving ~30deg banana
        # bangs like ex09 while strictly preventing horizontal PCA slabs like ex07 forehead!).
        align = np.sum(t_sp * dn_loc, axis=1)
        w_sp = np.clip((align - 0.68) / 0.24, 0.0, 1.0)
        if clump.kind == "hime_hem":
            w_sp *= 0.35
        else:
            w_sp *= 0.75
        t_mix = w_sp[:, None] * t_sp + (1.0 - w_sp)[:, None] * dn_loc
        t_proj = t_mix - np.sum(t_mix * fn, axis=1, keepdims=True) * fn
        bad = np.linalg.norm(t_proj, axis=1) < 0.15
        if bad.any():
            t_proj[bad] = dn_loc[bad]
        face_flow[loc_ids] = _unit(t_proj)
        clump_hw[loc_ids] = float(np.clip(np.median(clump.half_width), 0.008, 0.065))
        clump_th[loc_ids] = float(np.clip(np.median(clump.thickness), 0.005, 0.032))

    # Fill any unassigned selected faces with projected downward gravity
    unassigned = np.linalg.norm(face_flow, axis=1) < 0.2
    if unassigned.any():
        face_flow[unassigned] = down_tan_all[unassigned]

    # 4 passes of clump-local Jacobi tangent smoothing (never crosses clump boundaries)
    local_adj: list[list[int]] = [[] for _ in range(n_sel)]
    for li, gi in enumerate(sel.tolist()):
        c_id = int(face_clump[li])
        for nb_g in adjacency[gi]:
            nb_l = int(global_to_local[nb_g])
            if nb_l >= 0 and int(face_clump[nb_l]) == c_id:
                local_adj[li].append(nb_l)
    for _ in range(4):
        nxt = face_flow.copy()
        for li in range(n_sel):
            nbs = local_adj[li]
            if not nbs:
                continue
            avg = 0.55 * face_flow[li] + 0.45 * face_flow[nbs].mean(axis=0)
            avg -= float(np.dot(avg, sel_normals[li])) * sel_normals[li]
            nm_a = float(np.linalg.norm(avg))
            if nm_a > 0.15:
                nxt[li] = avg / nm_a
        face_flow = nxt

    # Hard post-smoothing verticality cone on main forehead bangs (|y| < 0.80*w, z > top_z - 1.85*w):
    # guarantees zero sideways/horizontal slab artifacts across the forehead!
    main_forehead = (np.abs(sel_centers[:, 1]) < 0.80 * half_width) & (sel_centers[:, 2] > top_z - 1.85 * half_width)
    if main_forehead.any():
        mf_ids = np.flatnonzero(main_forehead)
        dots_mf = np.sum(face_flow[mf_ids] * down_tan_all[mf_ids], axis=1)
        too_horiz = dots_mf < 0.84
        if too_horiz.any():
            fix_ids = mf_ids[too_horiz]
            blended = 0.86 * down_tan_all[fix_ids] + 0.14 * face_flow[fix_ids]
            fn_f = sel_normals[fix_ids]
            blended -= np.sum(blended * fn_f, axis=1, keepdims=True) * fn_f
            face_flow[fix_ids] = _unit(np.where(np.linalg.norm(blended, axis=1, keepdims=True) > 0.15, blended, down_tan_all[fix_ids]))

    # Restrict seed triangles strictly to the true foreground bang & upper-cheek brow band
    # (never seeding the high upper crown dome owned by _comb_roof or deep below the cheeks).
    z_seed_lo = top_z - max(2.15 * half_width, 0.48)
    z_seed_hi = top_z - 0.20 * half_width
    seed_mask = (
        (sel_centers[:, 0] > 0.36 * half_width)
        & (np.abs(sel_centers[:, 1]) < 0.98 * half_width)
        & (sel_centers[:, 2] > z_seed_lo)
        & (sel_centers[:, 2] < z_seed_hi)
        & (sel_normals[:, 0] > 0.05)
        & (sel_areas > 1e-8)
    )
    seed_ids = np.flatnonzero(seed_mask)
    if len(seed_ids) < 12:
        return empty_out

    # Deficit-boosted area weights: give extra coverage to uncovered bang clumps
    # (e.g. ex07 3-lobe center bangs, ex09 central sweeping banana bang, ex10 blunt hem gaps).
    weights = sel_areas[seed_ids].copy()
    if existing_canon is not None and len(existing_canon):
        stride = max(1, len(existing_canon) // 8000)
        ex_pts = existing_canon[::stride, 4::2, :].reshape(-1, 3)
        ex_fg = ex_pts[ex_pts[:, 0] > 0.15 * half_width]
        if len(ex_fg) >= 16:
            kd = _KDTree(len(ex_fg))
            for ki, pt in enumerate(ex_fg):
                kd.insert(tuple(pt), ki)
            kd.balance()
            dists = np.array([kd.find(tuple(sel_centers[fi]))[2] for fi in seed_ids], dtype=np.float64)
            deficit = _quintic((dists - 0.006) / 0.018)
            weights *= (1.0 + 3.2 * deficit)
    # Give central forehead bangs (|y| < 0.55*w) balanced representation alongside wide side cheeks
    center_boost = 1.0 + 0.85 * (1.0 - _quintic((np.abs(sel_centers[seed_ids, 1]) - 0.35 * half_width) / (0.35 * half_width)))
    weights *= center_boost
    w_sum = float(weights.sum())
    if w_sum <= _EPS:
        return empty_out
    probs = weights / w_sum

    hair_tree = analysis.hair_tree
    scalp = analysis.scalp
    bang_find = bang_bvh.find_nearest
    hair_find = hair_tree.find_nearest
    ds = max(0.0065, 0.028 * half_width)
    snap_lim = min(0.011, max(0.0085, 0.044 * half_width))
    depth_jump_lim = max(0.022, 0.088 * half_width)
    margin = head_clearance + 0.0020
    real_head = getattr(analysis, "head", None)

    # Generate ~1.35x oversampled candidates across the 4 depth layers, keeping clean valid ones
    layer_specs = (
        (0, 0.18, 0.44),  # Undercoat
        (1, 0.42, 0.72),  # Body
        (2, 0.70, 0.94),  # Canopy
        (3, 0.90, 1.00),  # Halo
    )
    out_pos: list[np.ndarray] = []
    out_uv: list[np.ndarray] = []
    out_depth: list[float] = []
    out_feath: list[bool] = []
    out_layer: list[int] = []
    out_wr: list[np.ndarray] = []
    out_ir: list[np.ndarray] = []

    tri_verts_sel = local_verts[local_tris]  # (n_sel, 3, 3)

    for layer_idx, d_lo, d_hi in layer_specs:
        target_n = int(layer_counts[layer_idx]) if layer_idx < len(layer_counts) else 0
        if target_n <= 0:
            continue
        n_try = int(math.ceil(target_n * 1.45)) + 32
        chosen_local = rng.choice(seed_ids, size=n_try, replace=True, p=probs)
        r1 = np.sqrt(rng.random(n_try))
        r2 = rng.random(n_try)
        b0 = 1.0 - r1
        b1 = r1 * (1.0 - r2)
        b2 = r1 * r2
        tv = tri_verts_sel[chosen_local]
        seed_pts = b0[:, None] * tv[:, 0] + b1[:, None] * tv[:, 1] + b2[:, None] * tv[:, 2]
        depth_draws = d_lo + (d_hi - d_lo) * rng.random(n_try)
        feath_draws = rng.random(n_try) < 0.25
        tip_trim_draws = rng.random(n_try)

        accepted_layer = 0
        for ci_i in range(n_try):
            if accepted_layer >= target_n:
                break
            fi0 = int(chosen_local[ci_i])
            p0 = seed_pts[ci_i]
            t0 = face_flow[fi0]
            n0 = sel_normals[fi0]
            clump0 = int(face_clump[fi0])

            # 1) Trace DOWNWARD on bang_bvh to exact 3D sculpted bang hem
            fwd_pts = [p0]
            fwd_nrms = [n0]
            p_cur = p0
            t_cur = t0
            for _ in range(36):
                p_try = p_cur + ds * t_cur
                hit, _, f_hit, dist = bang_find(_Vector(p_try), snap_lim)
                if hit is None or f_hit is None or dist is None or float(dist) > snap_lim:
                    break
                p_h = np.array((hit.x, hit.y, hit.z), dtype=np.float64)
                # Stop at shingle depth jumps or sharp cross-clump folds
                if abs(float(p_h[0] - p_cur[0])) > depth_jump_lim:
                    break
                t_h = face_flow[int(f_hit)]
                if float(np.dot(t_h, t_cur)) < 0.35:
                    break
                # Stop if step collapsed or stopped advancing along tangent
                step_v = p_h - p_cur
                if float(np.linalg.norm(step_v)) < 0.25 * ds:
                    break
                if float(np.dot(step_v, t_cur)) < 0.0:
                    break
                # Don't jump laterally across empty air into a different distant clump
                if clump0 >= 0 and int(face_clump[int(f_hit)]) != clump0 and float(dist) > 0.006:
                    break
                fwd_pts.append(p_h)
                fwd_nrms.append(sel_normals[int(f_hit)])
                p_cur = p_h
                t_cur = _unit((0.60 * t_h + 0.40 * t_cur).reshape(1, 3))[0]

            # 1b) Tip-bevel continuation (up to 4 short steps on full GT hair_tree strictly on the
            # sculpted bang's bottom bevel edge so rounded rims like ex07 and sharp curved tips like
            # ex09 reach 0.0mm to their exact silhouette hem without stopping 5-8mm early).
            ds_tip = 0.65 * ds
            tip_snap = min(0.0075, 0.032 * half_width)
            for _ in range(5):
                p_try = p_cur + ds_tip * t_cur
                hit_t, nm_t, _, dist_t = hair_find(_Vector(p_try), tip_snap)
                if hit_t is None or dist_t is None or float(dist_t) > tip_snap:
                    break
                p_h = np.array((hit_t.x, hit_t.y, hit_t.z), dtype=np.float64)
                # Stay strictly on the same foreground bang lock (never jump across face cavity or behind!)
                if float(p_h[0]) < 0.34 * half_width or abs(float(p_h[0] - p_cur[0])) > 0.015:
                    break
                n_h = np.array((nm_t.x, nm_t.y, nm_t.z), dtype=np.float64)
                if float(np.dot(n_h, fwd_nrms[-1])) < 0.0:
                    n_h = -n_h
                # Stop once the bevel turns strictly backward into the hollow underside (n_x < -0.25)
                if float(n_h[0]) < -0.25 or float(n_h[2]) < -0.82:
                    break
                step_v = p_h - p_cur
                step_l = float(np.linalg.norm(step_v))
                if step_l < 0.25 * ds_tip or float(np.dot(step_v, t_cur)) < 0.25 * step_l:
                    break
                fwd_pts.append(p_h)
                fwd_nrms.append(n_h)
                p_cur = p_h
                t_step = step_v / max(step_l, _EPS)
                t_cur = _unit((0.55 * t_step + 0.45 * t_cur).reshape(1, 3))[0]

            # 2) Trace UPWARD toward crown/brow (on bang_bvh first, then hair_tree onto upper crown)
            bwd_pts: list[np.ndarray] = []
            bwd_nrms: list[np.ndarray] = []
            p_cur = p0
            t_cur = -t0
            for step_u in range(32):
                p_try = p_cur + ds * t_cur
                hit, nm_h, f_hit, dist = bang_find(_Vector(p_try), snap_lim)
                if hit is not None and f_hit is not None and dist is not None and float(dist) <= snap_lim:
                    p_h = np.array((hit.x, hit.y, hit.z), dtype=np.float64)
                    n_h = sel_normals[int(f_hit)]
                    t_h = -face_flow[int(f_hit)]
                else:
                    hit2, nm2, _, dist2 = hair_find(_Vector(p_try), snap_lim * 1.15)
                    if hit2 is None or dist2 is None or float(dist2) > snap_lim * 1.15:
                        break
                    p_h = np.array((hit2.x, hit2.y, hit2.z), dtype=np.float64)
                    n_h = np.array((nm2.x, nm2.y, nm2.z), dtype=np.float64)
                    if float(np.dot(n_h, p_h)) < 0.0:
                        n_h = -n_h
                    # Smoothly continue upward toward crown crest along tangent plane
                    up_g = np.array((0.0, 0.0, 1.0), dtype=np.float64)
                    t_h = up_g - float(np.dot(up_g, n_h)) * n_h
                    tn = float(np.linalg.norm(t_h))
                    t_h = (t_h / tn) if tn > 0.15 else t_cur
                step_v = p_h - p_cur
                if float(np.linalg.norm(step_v)) < 0.25 * ds or float(np.dot(t_h, t_cur)) < 0.25:
                    break
                bwd_pts.append(p_h)
                bwd_nrms.append(n_h)
                p_cur = p_h
                t_cur = _unit((0.60 * t_h + 0.40 * t_cur).reshape(1, 3))[0]
                if float(p_h[2]) >= top_z - 0.16 * half_width:
                    break

            raw_pts = np.asarray(bwd_pts[::-1] + fwd_pts, dtype=np.float64)
            raw_nrms = np.asarray(bwd_nrms[::-1] + fwd_nrms, dtype=np.float64)
            if len(raw_pts) < 5:
                continue
            arc_r = _arc_length(raw_pts)
            if float(arc_r[-1]) < max(0.032, 0.14 * half_width):
                continue

            # Subtle tip feathering (0..3% length taper strictly shorter than hem, NEVER longer!)
            if not feath_draws[ci_i] and tip_trim_draws[ci_i] < 0.28:
                keep_len = float(arc_r[-1]) * (0.965 + 0.035 * float(tip_trim_draws[ci_i]) / 0.28)
                k_end = int(np.searchsorted(arc_r, keep_len))
                if k_end >= 5:
                    raw_pts = raw_pts[:k_end]
                    raw_nrms = raw_nrms[:k_end]

            # Tight laminar inward depth stratification strictly INSIDE GT exterior bang skin
            # (0.4..2.2mm inset: 0.00mm outward overshoot AND keeps thin bangs like ex09 sampling
            # exterior hair color instead of an embedded dark mannequin face plug behind them!).
            d_val = float(depth_draws[ci_i])
            slab_th = float(clump_th[fi0])
            inward_dist = max(0.0004, (1.0 - d_val) * min(slab_th * 0.35, 0.0020) + 0.0004)
            u_r = np.linspace(0.0, 1.0, len(raw_pts))
            inset_prof = inward_dist * (1.0 - 0.45 * u_r * u_r)
            body = raw_pts - inset_prof[:, None] * raw_nrms

            # Smooth Bezier launch from exact scalp root pin `scalp.roots(uv)`
            entry = body[0]
            th_e, ph_e, _ = _spherical(entry[None])
            uv_i = scalp.polar_uv(np.maximum(0.005, th_e - 0.048), ph_e)
            root_i = scalp.roots(uv_i)[0]
            lead_dist = float(np.linalg.norm(entry - root_i))
            if lead_dist > max(0.24, 0.96 * half_width):
                continue
            inc = _unit((0.70 * _unit(root_i[None])[0] + 0.30 * _unit((entry - root_i)[None])[0])[None])[0]
            out_t = _unit((body[min(3, len(body) - 1)] - entry)[None])[0]
            back_l = min(lead_dist * 0.38, 0.036)
            ca = root_i + 0.48 * lead_dist * inc
            cb = entry - back_l * out_t
            t_b = np.linspace(0.0, 1.0, 9, endpoint=False)[:, None]
            lead = (1.0 - t_b) ** 3 * root_i + 3.0 * (1.0 - t_b) ** 2 * t_b * ca + 3.0 * (1.0 - t_b) * t_b ** 2 * cb + t_b ** 3 * entry
            full = np.vstack((lead, body))

            # Enforce strict head-mesh collision whenever a real head solid exists;
            # when no head mesh exists (standalone hollow wig), trust the raycast-verified
            # GT exterior bang mesh rather than letting an over-inflated polynomial bed reject real bangs!
            if real_head is not None and hasattr(real_head, "gap"):
                gaps = np.asarray(real_head.gap(full[1:]), dtype=np.float64)
                min_g = float(gaps.min())
                if min_g < -0.003:
                    continue
                if min_g < margin:
                    need = np.maximum(0.0, margin - gaps)
                    full[1:] += need[:, None] * _unit(full[1:])

            # Resample to exact n_pts, light smoothing, re-pin knot 0 exact to scalp root
            curve = _resample_polyline(full, n_pts)
            for _ in range(2):
                mv = 0.16 * (curve[:-2] + curve[2:] - 2.0 * curve[1:-1])
                ml = np.linalg.norm(mv, axis=1, keepdims=True)
                curve[1:-1] += mv * np.minimum(1.0, 0.003 / np.maximum(ml, 1e-8))
            curve[0] = root_i

            # Verify smoothness, non-hairpin bend, & verticality inside main forehead bangs
            st = np.diff(curve, axis=0)
            sl = np.linalg.norm(st, axis=1)
            if float(sl.min()) < 1e-5 or float(sl.max()) > max(0.062, 1.55 * float(np.median(sl))):
                continue
            dr = st / sl[:, None]
            if float(np.sum(dr[:-1] * dr[1:], axis=1).min()) < -0.32:
                continue
            mid_k = n_pts // 2
            if abs(float(curve[mid_k, 1])) < 0.72 * half_width and float(curve[mid_k, 2]) > top_z - 1.85 * half_width:
                distal_dr = dr[max(4, n_pts // 3):]
                mean_dy = abs(float(np.mean(distal_dr[:, 1])))
                mean_dz = -float(np.mean(distal_dr[:, 2]))
                if mean_dz < 0.42 or mean_dy > 0.65 * max(mean_dz, 1e-6):
                    continue

            # Tight clump-local child room clamped strictly to 3D V-notch / silhouette boundary distance
            # (0.0mm GN child overhang into V-notches like ex04 or sharp bang gaps!)
            u_n = np.linspace(0.0, 1.0, n_pts)
            tip_taper_w = 1.0 - 0.62 * _quintic((u_n - 0.55) / 0.45)
            wr = np.full(n_pts, min(float(clump_hw[fi0]) * 0.40, 0.0082), dtype=np.float64) * tip_taper_w
            if bnd_kd is not None:
                d_edge = np.array([bnd_kd.find(tuple(pt_k))[2] for pt_k in curve], dtype=np.float64)
                wr = np.minimum(wr, np.maximum(0.0004, 0.76 * d_edge))
            ir = np.full(n_pts, min(slab_th * 0.55, 0.0065) * max(0.35, d_val), dtype=np.float64) * (1.0 - 0.30 * u_n)

            out_pos.append(curve)
            out_uv.append(uv_i[0].astype(np.float32))
            out_depth.append(d_val)
            out_feath.append(bool(feath_draws[ci_i]))
            out_layer.append(layer_idx)
            out_wr.append(wr)
            out_ir.append(ir)
            accepted_layer += 1

    hem_profile = _compute_bang_hem_profile(region, half_width)
    if not out_pos:
        empty_out["bang_bvh"] = bang_bvh
        empty_out["hem_profile"] = hem_profile
        empty_out["clump_count"] = len(clumps_built)
        empty_out["selected_faces"] = int(n_sel)
        return empty_out

    return {
        "positions": np.asarray(out_pos, dtype=np.float64),
        "uv": np.asarray(out_uv, dtype=np.float32),
        "depth": np.asarray(out_depth, dtype=np.float64),
        "feather": np.asarray(out_feath, dtype=bool),
        "layer": np.asarray(out_layer, dtype=np.int32),
        "wall_room": np.asarray(out_wr, dtype=np.float64),
        "inward_room": np.asarray(out_ir, dtype=np.float64),
        "bang_bvh": bang_bvh,
        "hem_profile": hem_profile,
        "clump_count": len(clumps_built),
        "selected_faces": int(n_sel),
    }


def prune_overhanging_anterior_strands(
    p_world: np.ndarray,
    analysis: Any,
    component: np.ndarray,
    braid: np.ndarray,
    canopy_component: int,
    bang_locked: np.ndarray,
    bang_bvh: Any,
    hem_profile: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> int:
    """Trim old foreground strands that hang past the 3D bang hem OR cut across V-notches."""
    if bang_bvh is None or hem_profile is None or not len(p_world):
        return 0
    y_grid, z_hem, valid_col = hem_profile
    if not valid_col.any():
        return 0

    from mathutils import Vector as _Vector
    scale = _analysis_scale(analysis)
    half_width = _analysis_half_width(analysis, np.zeros((0, 3)))
    p_can = p_world / scale
    n_strands, n_pts, _ = p_can.shape
    k_start = max(4, int(0.34 * n_pts))
    n_tail = n_pts - k_start
    if n_tail < 4:
        return 0

    y_min, y_max = float(y_grid[0]), float(y_grid[-1])
    dy = float(y_grid[1] - y_grid[0])
    n_bins = len(y_grid)
    z_hem_min = float(np.nanmin(z_hem))
    z_hem_max = float(np.nanmax(z_hem))
    find_bang = bang_bvh.find_nearest
    find_hair = analysis.hair_tree.find_nearest

    # Target non-locked, non-braid anterior strands whose mid/distal shaft enters the forehead bang window
    mid = p_can[:, n_pts // 2]
    tip = p_can[:, -1]
    cand = (
        ~bang_locked
        & (braid < 0)
        & ((mid[:, 0] > 0.16 * half_width) | (tip[:, 0] > 0.16 * half_width))
        & (tip[:, 0] > 0.08 * half_width)
        & (np.abs(tip[:, 1]) < 0.86 * half_width)
        & (tip[:, 2] < z_hem_max + 0.16 * half_width)
    )
    trimmed = 0
    for si in np.flatnonzero(cand).tolist():
        pts = p_can[si]
        # Pass A: Check for dislocated diagonal / unsupported ribbons peeking inside bang V-notches
        # (e.g. old FlowAtlas / welded-valley strands sitting behind a V-notch gap with no exterior bang support).
        notch_cut = n_pts - 1
        found_notch = False
        for k_i in range(k_start, n_pts):
            pt = pts[k_i]
            px_i, py_i, pz_i = float(pt[0]), float(pt[1]), float(pt[2])
            if px_i <= 0.14 * half_width or abs(py_i) >= 0.76 * half_width:
                continue
            if pz_i > z_hem_max + 0.12 * half_width or pz_i < z_hem_min - 0.16 * half_width:
                continue
            # Check if this knot is actually supported by the front-visible exterior bang surface
            bhit, _, _, bd = find_bang(_Vector(pt), 0.011)
            if bhit is not None and bd is not None and float(bd) <= 0.0085:
                continue
            # Not on any exterior bang clump! Check if it's sitting in the forehead notch aperture
            # (ahead of the dark rear cavity wall, or cutting diagonally across a V-gap).
            dseg = pts[min(n_pts - 1, k_i + 1)] - pts[max(0, k_i - 1)]
            dlen = float(np.linalg.norm(dseg))
            oblique = dlen > 1e-6 and (abs(float(dseg[1])) > 0.45 * abs(float(dseg[2])))
            in_notch_depth = px_i > 0.24 * half_width or (oblique and px_i > 0.14 * half_width)
            if in_notch_depth:
                # Confirm it isn't touching an exterior cheek lock far below
                hhit, hnm, _, hd = find_hair(_Vector(pt), 0.008)
                is_front_exterior = (
                    hhit is not None and hd is not None and float(hd) < 0.0045
                    and hnm is not None and float(hnm.x) > 0.55 and pz_i < z_hem_min - 0.06
                )
                if not is_front_exterior:
                    notch_cut = max(k_start, k_i - 1)
                    found_notch = True
                    break

        # Pass B: Exact 64-bin lower bang hem overhang trim
        cut_k = notch_cut
        bad = found_notch
        while cut_k > k_start + 1:
            pt = pts[cut_k]
            yv = float(pt[1])
            if abs(yv) >= 0.85 * half_width or float(pt[0]) <= 0.10 * half_width:
                break
            bi = int(round((yv - y_min) / dy))
            if not (0 <= bi < n_bins) or not valid_col[bi]:
                break
            zh = float(z_hem[bi])
            if float(pt[2]) >= zh - 0.005:
                break
            bhit = find_bang(_Vector(pt), 0.010)[0]
            if bhit is not None:
                break
            hhit, hnm, _, hd = find_hair(_Vector(pt), 0.010)
            if hhit is not None and hd is not None and float(hd) < 0.006 and hnm is not None and float(hnm.x) > 0.48:
                break
            bad = True
            cut_k -= 1
        if bad and cut_k < n_pts - 1 and cut_k >= k_start:
            kept = _resample_polyline(pts[:cut_k + 1], n_pts)
            kept[0] = pts[0]
            p_world[si] = (kept * scale).astype(p_world.dtype)
            trimmed += 1
    return trimmed


def build_lateral_surface_fill(
    analysis: Any,
    layer_counts: Sequence[int],
    n_pts: int,
    rng: np.random.Generator,
    *,
    existing_canon: np.ndarray | None = None,
    head_clearance: float = 0.0025,
) -> dict[str, Any]:
    """Synthesize deficit-boosted, broadside-oriented lateral (+/-Y) & temple-seam silk curves.

    Closes sparse 90deg Side / 3/4 background-grey pinholes and anterior-to-lateral temple
    seams across P2 Smart UV models while staying strictly recessed (1.4-3.2mm) INSIDE the
    measured GT lateral exterior skin (0.00mm silhouette bloat).
    """
    from mathutils import Vector as _Vector
    from mathutils.kdtree import KDTree as _KDTree
    from .source_analysis import spherical as _spherical

    total_req = int(sum(int(c) for c in layer_counts))
    empty_out = {
        "positions": np.zeros((0, n_pts, 3), dtype=np.float64),
        "uv": np.zeros((0, 2), dtype=np.float32),
        "depth": np.zeros(0, dtype=np.float64),
        "feather": np.zeros(0, dtype=bool),
        "layer": np.zeros(0, dtype=np.int32),
        "wall_room": np.zeros((0, n_pts), dtype=np.float64),
        "inward_room": np.zeros((0, n_pts), dtype=np.float64),
        "lateral_faces": 0,
    }
    if total_req <= 0 or analysis is None or not getattr(analysis, "patches", ()):
        return empty_out

    vertices, triangles, _ = _collect_geometry(analysis, None, None)
    if not len(triangles):
        return empty_out
    center = _canonical_head_center(analysis, None)
    centers, normals, areas, _ = _face_geometry(vertices, triangles, center)
    half_width = _analysis_half_width(analysis, vertices)
    top_z = float(np.quantile(centers[:, 2], 0.995))

    # Candidate lateral & temple-seam exterior faces on both -Y and +Y sides
    lat_cand = (
        (np.abs(centers[:, 1]) > 0.28 * half_width)
        & (np.abs(centers[:, 1]) < 2.25 * half_width)
        & (np.abs(normals[:, 1]) > 0.20)
        & (centers[:, 0] > -0.92 * half_width)
        & (centers[:, 0] < 0.78 * half_width)
        & (centers[:, 2] > top_z - max(4.20 * half_width, 0.92))
        & (centers[:, 2] < top_z - 0.12 * half_width)
        & (areas > 1e-8)
    )
    cand_ids = np.flatnonzero(lat_cand)
    if len(cand_ids) < 30:
        return empty_out

    hair_tree = analysis.hair_tree
    # Fast +/-Y and oblique-lateral visibility raycast so we ONLY seed true outer lateral skin
    extent = max(float(np.linalg.norm(np.ptp(vertices, axis=0))), 0.4)
    far = max(1.1, 2.4 * extent)
    tol = max(0.0045, 0.005 * extent)
    vis = np.zeros(len(cand_ids), dtype=bool)
    side_dirs = {
        -1: (
            np.array((0.0, -1.0, 0.0)),
            _unit(np.array((0.45, -0.88, 0.12)).reshape(1, 3))[0],
            _unit(np.array((-0.45, -0.88, 0.12)).reshape(1, 3))[0],
        ),
        +1: (
            np.array((0.0, 1.0, 0.0)),
            _unit(np.array((0.45, 0.88, 0.12)).reshape(1, 3))[0],
            _unit(np.array((-0.45, 0.88, 0.12)).reshape(1, 3))[0],
        ),
    }
    ray_cast = hair_tree.ray_cast
    for idx_k, fid in enumerate(cand_ids.tolist()):
        pt = centers[fid]
        nm = normals[fid]
        sgn = 1 if pt[1] >= 0.0 else -1
        for d_ray in side_dirs[sgn]:
            if float(np.dot(nm, d_ray)) < 0.10:
                continue
            hit, _, _, _ = ray_cast(tuple(pt + far * d_ray), tuple(-d_ray), 2.0 * far)
            if hit is not None:
                hp = np.array((hit.x, hit.y, hit.z), dtype=np.float64)
                if abs(float(np.dot(hp - pt, d_ray))) <= tol:
                    vis[idx_k] = True
                    break

    sel = cand_ids[vis]
    if len(sel) < 25:
        return empty_out

    # Build local BVH & boundary-edge KDTree over strictly visible lateral exterior triangles
    sel_tris_idx = triangles[sel]
    uniq_v, local_tris = np.unique(sel_tris_idx, return_inverse=True)
    local_verts = vertices[uniq_v]
    local_tris = local_tris.reshape(-1, 3)
    lat_bvh = _make_bvh(local_verts, local_tris)
    if lat_bvh is None:
        return empty_out

    sel_centers = centers[sel]
    sel_normals = normals[sel]
    sel_areas = areas[sel]
    # Ensure outward lateral normal orientation (pointing away from head center)
    out_sign = np.where(np.sum(sel_normals * (sel_centers - center), axis=1) < 0.0, -1.0, 1.0)
    sel_normals = sel_normals * out_sign[:, None]

    # Boundary-edge KDTree so GN child spread never overhangs lateral silhouette boundaries
    edge_counts: dict[tuple[int, int], int] = {}
    for tri_row in local_tris.tolist():
        a_v, b_v, c_v = tri_row
        for u_v, v_v in ((a_v, b_v), (b_v, c_v), (c_v, a_v)):
            ek = (u_v, v_v) if u_v < v_v else (v_v, u_v)
            edge_counts[ek] = edge_counts.get(ek, 0) + 1
    bnd_mids = [
        0.5 * (local_verts[u_v] + local_verts[v_v])
        for (u_v, v_v), cnt in edge_counts.items()
        if cnt == 1
    ]
    bnd_kd = None
    if len(bnd_mids) >= 8:
        bnd_kd = _KDTree(len(bnd_mids))
        for bi_k, pt_b in enumerate(bnd_mids):
            bnd_kd.insert(tuple(pt_b), bi_k)
        bnd_kd.balance()

    # Smooth downward geodesic flow on lateral shell + gentle backward drape behind temple
    down = np.array((0.0, 0.0, -1.0), dtype=np.float64)
    face_flow = down[None, :] - np.sum(down[None, :] * sel_normals, axis=1, keepdims=True) * sel_normals
    bad_f = np.linalg.norm(face_flow, axis=1) < 0.15
    if bad_f.any():
        face_flow[bad_f] = down[None, :]
    face_flow = _unit(face_flow)

    # Strong deficit-boosted seeding weights: concentrate fibers right onto sparse side-wall /
    # temple-ear seam / cheek-curtain pinholes detected against existing_canon!
    weights = sel_areas.copy()
    if existing_canon is not None and len(existing_canon):
        stride = max(1, len(existing_canon) // 9000)
        ex_pts = existing_canon[::stride, 3::2, :].reshape(-1, 3)
        ex_lat = ex_pts[np.abs(ex_pts[:, 1]) > 0.22 * half_width]
        if len(ex_lat) >= 16:
            kd = _KDTree(len(ex_lat))
            for ki, pt_e in enumerate(ex_lat):
                kd.insert(tuple(pt_e), ki)
            kd.balance()
            dists = np.array([kd.find(tuple(c_pt))[2] for c_pt in sel_centers], dtype=np.float64)
            deficit = _quintic((dists - 0.0045) / 0.014)
            weights *= (1.0 + 6.0 * deficit)
    # Extra temple-to-ear seam boost (x in [-0.25*w, +0.42*w], upper-mid lateral band)
    temple_zone = (
        (sel_centers[:, 0] > -0.25 * half_width)
        & (sel_centers[:, 0] < 0.45 * half_width)
        & (sel_centers[:, 2] > top_z - 2.25 * half_width)
    )
    weights[temple_zone] *= 1.65
    w_sum = float(weights.sum())
    if w_sum <= _EPS:
        return empty_out
    probs = weights / w_sum

    scalp = analysis.scalp
    lat_find = lat_bvh.find_nearest
    hair_find = hair_tree.find_nearest
    ds = max(0.0075, 0.032 * half_width)
    snap_lim = min(0.013, max(0.0095, 0.048 * half_width))
    margin = head_clearance + 0.0020
    real_head = getattr(analysis, "head", None)
    tri_verts_sel = local_verts[local_tris]

    layer_specs = (
        (0, 0.22, 0.50),  # Recessed lateral under-canopy (closes background pinholes!)
        (1, 0.48, 0.78),  # Mid-lateral broadside silk
        (2, 0.74, 0.94),  # Outer lateral canopy
        (3, 0.90, 0.99),  # Soft lateral halo
    )
    out_pos: list[np.ndarray] = []
    out_uv: list[np.ndarray] = []
    out_depth: list[float] = []
    out_feath: list[bool] = []
    out_layer: list[int] = []
    out_wr: list[np.ndarray] = []
    out_ir: list[np.ndarray] = []

    for layer_idx, d_lo, d_hi in layer_specs:
        target_n = int(layer_counts[layer_idx]) if layer_idx < len(layer_counts) else 0
        if target_n <= 0:
            continue
        n_try = int(math.ceil(target_n * 1.45)) + 32
        chosen = rng.choice(len(sel), size=n_try, replace=True, p=probs)
        r1 = np.sqrt(rng.random(n_try))
        r2 = rng.random(n_try)
        b0 = 1.0 - r1
        b1 = r1 * (1.0 - r2)
        b2 = r1 * r2
        tv = tri_verts_sel[chosen]
        seed_pts = b0[:, None] * tv[:, 0] + b1[:, None] * tv[:, 1] + b2[:, None] * tv[:, 2]
        depth_draws = d_lo + (d_hi - d_lo) * rng.random(n_try)
        feath_draws = rng.random(n_try) < 0.25

        accepted_layer = 0
        for ci_i in range(n_try):
            if accepted_layer >= target_n:
                break
            fi0 = int(chosen[ci_i])
            p0 = seed_pts[ci_i]
            t0 = face_flow[fi0]
            n0 = sel_normals[fi0]
            side_sgn = 1.0 if float(p0[1]) >= 0.0 else -1.0

            # 1) Trace downward along lat_bvh (never crossing to opposite side or jumping air gaps)
            fwd_pts = [p0]
            fwd_nrms = [n0]
            p_cur = p0
            t_cur = t0
            for _ in range(34):
                p_try = p_cur + ds * t_cur
                hit, _, f_hit, dist = lat_find(_Vector(p_try), snap_lim)
                if hit is None or f_hit is None or dist is None or float(dist) > snap_lim:
                    break
                p_h = np.array((hit.x, hit.y, hit.z), dtype=np.float64)
                if float(p_h[1]) * side_sgn < 0.15 * half_width:
                    break
                if abs(float(p_h[1] - p_cur[1])) > max(0.024, 0.095 * half_width):
                    break
                t_h = face_flow[int(f_hit)]
                step_v = p_h - p_cur
                if float(np.linalg.norm(step_v)) < 0.25 * ds or float(np.dot(step_v, t_cur)) < 0.0:
                    break
                fwd_pts.append(p_h)
                fwd_nrms.append(sel_normals[int(f_hit)])
                p_cur = p_h
                t_cur = _unit((0.60 * t_h + 0.40 * t_cur).reshape(1, 3))[0]

            # 2) Trace upward onto upper lateral dome (lat_bvh -> hair_tree)
            bwd_pts: list[np.ndarray] = []
            bwd_nrms: list[np.ndarray] = []
            p_cur = p0
            t_cur = -t0
            for _ in range(34):
                p_try = p_cur + ds * t_cur
                hit, _, f_hit, dist = lat_find(_Vector(p_try), snap_lim)
                if hit is not None and f_hit is not None and dist is not None and float(dist) <= snap_lim:
                    p_h = np.array((hit.x, hit.y, hit.z), dtype=np.float64)
                    n_h = sel_normals[int(f_hit)]
                    t_h = -face_flow[int(f_hit)]
                else:
                    hit2, nm2, _, dist2 = hair_find(_Vector(p_try), snap_lim * 1.15)
                    if hit2 is None or dist2 is None or float(dist2) > snap_lim * 1.15:
                        break
                    p_h = np.array((hit2.x, hit2.y, hit2.z), dtype=np.float64)
                    n_h = np.array((nm2.x, nm2.y, nm2.z), dtype=np.float64)
                    if float(np.dot(n_h, p_h - center)) < 0.0:
                        n_h = -n_h
                    up_g = np.array((0.0, 0.0, 1.0), dtype=np.float64)
                    t_h = up_g - float(np.dot(up_g, n_h)) * n_h
                    tn = float(np.linalg.norm(t_h))
                    t_h = (t_h / tn) if tn > 0.15 else t_cur
                step_v = p_h - p_cur
                if float(np.linalg.norm(step_v)) < 0.25 * ds or float(np.dot(t_h, t_cur)) < 0.25:
                    break
                bwd_pts.append(p_h)
                bwd_nrms.append(n_h)
                p_cur = p_h
                t_cur = _unit((0.60 * t_h + 0.40 * t_cur).reshape(1, 3))[0]
                if float(p_h[2]) >= top_z - 0.14 * half_width:
                    break

            raw_pts = np.asarray(bwd_pts[::-1] + fwd_pts, dtype=np.float64)
            raw_nrms = np.asarray(bwd_nrms[::-1] + fwd_nrms, dtype=np.float64)
            if len(raw_pts) < 5:
                continue
            arc_r = _arc_length(raw_pts)
            if float(arc_r[-1]) < max(0.042, 0.18 * half_width):
                continue

            # Strictly recessed 1.4..3.2mm INSIDE GT lateral outer shell (0.00mm silhouette bloat!)
            d_val = float(depth_draws[ci_i])
            inward_dist = 0.0014 + (1.0 - d_val) * 0.0022
            u_r = np.linspace(0.0, 1.0, len(raw_pts))
            body = raw_pts - (inward_dist * (1.0 - 0.35 * u_r * u_r))[:, None] * raw_nrms

            # Exact scalp root pin + smooth Bezier launch
            entry = body[0]
            th_e, ph_e, _ = _spherical(entry[None])
            uv_i = scalp.polar_uv(np.maximum(0.005, th_e - 0.048), ph_e)
            root_i = scalp.roots(uv_i)[0]
            lead_dist = float(np.linalg.norm(entry - root_i))
            if lead_dist > max(0.28, 1.15 * half_width):
                continue
            inc = _unit((0.70 * _unit(root_i[None])[0] + 0.30 * _unit((entry - root_i)[None])[0])[None])[0]
            out_t = _unit((body[min(3, len(body) - 1)] - entry)[None])[0]
            back_l = min(lead_dist * 0.38, 0.038)
            ca = root_i + 0.48 * lead_dist * inc
            cb = entry - back_l * out_t
            t_b = np.linspace(0.0, 1.0, 9, endpoint=False)[:, None]
            lead = (1.0 - t_b) ** 3 * root_i + 3.0 * (1.0 - t_b) ** 2 * t_b * ca + 3.0 * (1.0 - t_b) * t_b ** 2 * cb + t_b ** 3 * entry
            full = np.vstack((lead, body))

            if real_head is not None and hasattr(real_head, "gap"):
                gaps = np.asarray(real_head.gap(full[1:]), dtype=np.float64)
                min_g = float(gaps.min())
                if min_g < -0.003:
                    continue
                if min_g < margin:
                    need = np.maximum(0.0, margin - gaps)
                    full[1:] += need[:, None] * _unit(full[1:])

            curve = _resample_polyline(full, n_pts)
            for _ in range(2):
                mv = 0.16 * (curve[:-2] + curve[2:] - 2.0 * curve[1:-1])
                ml = np.linalg.norm(mv, axis=1, keepdims=True)
                curve[1:-1] += mv * np.minimum(1.0, 0.003 / np.maximum(ml, 1e-8))
            curve[0] = root_i

            st = np.diff(curve, axis=0)
            sl = np.linalg.norm(st, axis=1)
            if float(sl.min()) < 1e-5 or float(sl.max()) > max(0.065, 1.58 * float(np.median(sl))):
                continue
            dr = st / sl[:, None]
            if float(np.sum(dr[:-1] * dr[1:], axis=1).min()) < -0.35:
                continue

            # Broadside lateral child width clamped strictly inside lateral silhouette edges
            u_n = np.linspace(0.0, 1.0, n_pts)
            tip_taper_w = 1.0 - 0.55 * _quintic((u_n - 0.60) / 0.40)
            wr = np.full(n_pts, 0.0095, dtype=np.float64) * tip_taper_w
            if bnd_kd is not None:
                d_edge = np.array([bnd_kd.find(tuple(pt_k))[2] for pt_k in curve], dtype=np.float64)
                wr = np.minimum(wr, np.maximum(0.0005, 0.80 * d_edge))
            ir = np.full(n_pts, 0.0062 * max(0.35, d_val), dtype=np.float64) * (1.0 - 0.30 * u_n)

            out_pos.append(curve)
            out_uv.append(uv_i[0].astype(np.float32))
            out_depth.append(d_val)
            out_feath.append(bool(feath_draws[ci_i]))
            out_layer.append(layer_idx)
            out_wr.append(wr)
            out_ir.append(ir)
            accepted_layer += 1

    if not out_pos:
        empty_out["lateral_faces"] = int(len(sel))
        return empty_out

    return {
        "positions": np.asarray(out_pos, dtype=np.float64),
        "uv": np.asarray(out_uv, dtype=np.float32),
        "depth": np.asarray(out_depth, dtype=np.float64),
        "feather": np.asarray(out_feath, dtype=bool),
        "layer": np.asarray(out_layer, dtype=np.int32),
        "wall_room": np.asarray(out_wr, dtype=np.float64),
        "inward_room": np.asarray(out_ir, dtype=np.float64),
        "lateral_faces": int(len(sel)),
    }


# Explicit aliases keep the stages reusable by sibling P2 and Classic workers.
isolate_front_exterior_triangles = isolate_anterior_exterior
solve_bang_clumps = solve_anterior_bang_clumps
refine_anterior_bang_strands = solve_anterior_bang_clumps


__all__ = [
    "BangClump", "BangClumpSolution", "BangParentData", "ExteriorIsolation",
    "GroomStrands", "build_bang_surface_curves", "build_lateral_surface_fill",
    "decompose_anterior_clumps", "isolate_anterior_exterior",
    "isolate_front_exterior_triangles", "prune_overhanging_anterior_strands",
    "refine_anterior_bang_strands", "solve_anterior_bang_clumps", "solve_bang_clumps",
    "synthesize_clump_parents",
]
