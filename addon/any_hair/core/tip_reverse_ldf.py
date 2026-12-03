
"""Intrinsic P2 hair-flow, reverse tip routing, and multiview LDI refinement.

The module is standalone and consumes canonical geometry already stored on
SourceAnalysis. It combines intrinsic mesh flow, optional BaseColor evidence,
reverse tip streamlines, and layered depth intervals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
from typing import Any, Sequence

import numpy as np

_EPS = 1.0e-10
FLOW_PRECISION_TIERS = {"COARSE": 0.024, "STANDARD": 0.010, "ULTRA_FINE": 0.0045}
FLOW_PRECISION_DEFAULT_BUDGETS = {"COARSE": 220, "STANDARD": 750, "ULTRA_FINE": 2400}
_BARY_TOL = 2.0e-10


def _unit(values: np.ndarray, axis: int = -1) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values / np.maximum(np.linalg.norm(values, axis=axis, keepdims=True), _EPS)


def _smooth5(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return values**3 * (10.0 + values * (-15.0 + 6.0 * values))


def _huber_weights(residual: np.ndarray, delta: float) -> np.ndarray:
    magnitude = np.abs(residual)
    return np.where(magnitude <= delta, 1.0, delta / np.maximum(magnitude, _EPS))


def _safe_float(value: Any, fallback: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback
    return result if np.isfinite(result) else fallback


def _collect_patch_geometry(analysis: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return canonical vertices, triangles, and patch ids."""
    points = []
    faces = []
    patch_ids = []
    vertex_offset = 0
    for patch_id, patch in enumerate(getattr(analysis, "patches", ())):
        vertices = np.asarray(patch.vertices, dtype=np.float64)
        indices = np.asarray(patch.indices, dtype=np.int32)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or indices.ndim != 2 or indices.shape[1] != 3:
            continue
        if len(vertices) == 0 or len(indices) == 0:
            continue
        points.append(vertices)
        faces.append(indices + vertex_offset)
        patch_ids.append(np.full(len(indices), patch_id, dtype=np.int32))
        vertex_offset += len(vertices)
    if not points:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32), np.zeros(0, dtype=np.int32)
    return np.concatenate(points), np.concatenate(faces), np.concatenate(patch_ids)


def _edge_pairs(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(faces) == 0:
        empty = np.zeros(0, dtype=np.int32)
        return empty, empty, np.zeros((0, 2), dtype=np.int32)
    raw = np.stack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=1).reshape(-1, 2)
    edges = np.sort(raw, axis=1)
    owners = np.repeat(np.arange(len(faces), dtype=np.int32), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    sorted_edges = edges[order]
    sorted_owners = owners[order]
    same = np.all(sorted_edges[1:] == sorted_edges[:-1], axis=1)
    starts = np.flatnonzero(same)
    if not len(starts):
        empty = np.zeros(0, dtype=np.int32)
        return empty, empty, np.zeros((0, 2), dtype=np.int32)
    return sorted_owners[starts].astype(np.int32), sorted_owners[starts + 1].astype(np.int32), sorted_edges[starts].astype(np.int32)


def _face_geometry(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    normals = cross / np.where(area2 > 0.0, area2, 1.0)[:, None]
    return triangles, triangles.mean(axis=1), normals, 0.5 * area2


def _build_vertex_normals(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, areas: np.ndarray) -> np.ndarray:
    result = np.zeros_like(vertices, dtype=np.float64)
    weighted = normals * np.maximum(areas, _EPS)[:, None]
    for corner in range(3):
        np.add.at(result, faces[:, corner], weighted)
    return _unit(result)


def _gaussian_kernel(radius: int = 2, sigma: float = 1.2) -> np.ndarray:
    axis = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (axis / max(sigma, 1e-6)) ** 2)
    return kernel / kernel.sum()


def _blur_scalar(image: np.ndarray, radius: int = 2, sigma: float = 1.2) -> np.ndarray:
    kernel = _gaussian_kernel(radius, sigma)
    padded = np.pad(image, radius, mode="edge")
    horizontal = np.zeros_like(image, dtype=np.float64)
    for index, weight in enumerate(kernel):
        horizontal += weight * padded[:, index:index + image.shape[1]]
    padded = np.pad(horizontal, ((radius, radius), (0, 0)), mode="edge")
    vertical = np.zeros_like(image, dtype=np.float64)
    for index, weight in enumerate(kernel):
        vertical += weight * padded[index:index + image.shape[0], :]
    return vertical


def extract_structure_tensor_tangents(
    image: np.ndarray,
    uv_faces: np.ndarray,
    triangles: np.ndarray,
    *,
    blur_radius: int = 2,
    blur_sigma: float = 1.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a 3D streak tangent and coherence per face from BaseColor."""
    image = np.asarray(image, dtype=np.float64)
    uv_faces = np.asarray(uv_faces, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.float64)
    luminance = image if image.ndim == 2 else image[..., :3] @ np.array((0.2126, 0.7152, 0.0722))
    if luminance.max(initial=0.0) > 1.5:
        luminance = luminance / 255.0
    gx, gy = np.gradient(luminance)
    jxx = _blur_scalar(gx * gx, blur_radius, blur_sigma)
    jxy = _blur_scalar(gx * gy, blur_radius, blur_sigma)
    jyy = _blur_scalar(gy * gy, blur_radius, blur_sigma)
    coherence_image = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)
    coherence_image /= np.maximum(jxx + jyy, _EPS)
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + 0.5 * np.pi
    height, width = luminance.shape[:2]
    sample_uv = uv_faces.mean(axis=1)
    px = np.clip(np.rint(sample_uv[:, 0] * (width - 1)).astype(np.intp), 0, width - 1)
    py = np.clip(np.rint((1.0 - sample_uv[:, 1]) * (height - 1)).astype(np.intp), 0, height - 1)
    direction_uv = np.stack((np.cos(theta[py, px]), -np.sin(theta[py, px])), axis=-1)
    coherence = np.clip(coherence_image[py, px], 0.0, 1.0)
    duv1, duv2 = uv_faces[:, 1] - uv_faces[:, 0], uv_faces[:, 2] - uv_faces[:, 0]
    dp1, dp2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
    det_safe = np.where(np.abs(det) > _EPS, det, 1.0)
    dpu = (duv2[:, 1, None] * dp1 - duv1[:, 1, None] * dp2) / det_safe[:, None]
    dpv = (-duv2[:, 0, None] * dp1 + duv1[:, 0, None] * dp2) / det_safe[:, None]
    tangent = _unit(direction_uv[:, 0, None] * dpu + direction_uv[:, 1, None] * dpv)
    normals = _unit(np.cross(dp1, dp2))
    tangent = _unit(tangent - np.sum(tangent * normals, axis=1, keepdims=True) * normals)
    valid = np.isfinite(tangent).all(axis=1) & (np.abs(det) > 1e-8)
    tangent[~valid] = 0.0
    coherence[~valid] = 0.0
    return tangent, coherence


@dataclass(frozen=True)
class TipCuspSet:
    points: np.ndarray
    tangents: np.ndarray
    radii: np.ndarray
    prominence: np.ndarray
    cone_angles: np.ndarray
    patch_ids: np.ndarray
    scores: np.ndarray
    flow: Any | None = None

    @property
    def count(self) -> int:
        return int(len(self.points))

    def __len__(self) -> int:
        return self.count


@dataclass(frozen=True)
class RouteReport:
    positions: np.ndarray
    assignments: np.ndarray
    covered_before: np.ndarray
    covered_after: np.ndarray
    routes: tuple[np.ndarray, ...]
    stats: dict[str, Any]

    @property
    def coverage_before(self) -> float:
        return float(self.covered_before.mean()) if len(self.covered_before) else 1.0

    @property
    def coverage_after(self) -> float:
        return float(self.covered_after.mean()) if len(self.covered_after) else 1.0


@dataclass(frozen=True)
class RefinementReport:
    positions: np.ndarray
    metrics_before: dict[str, float]
    metrics_after: dict[str, float]
    tip_coverage_before: float
    tip_coverage_after: float
    cusp_count: int
    iterations: int
    accepted: bool
    changed_strands: int
    route_report: RouteReport | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def overfill_reduction(self) -> float:
        return self.metrics_before.get("overfill", 0.0) - self.metrics_after.get("overfill", 0.0)

    @property
    def underfill_reduction(self) -> float:
        return self.metrics_before.get("underfill", 0.0) - self.metrics_after.get("underfill", 0.0)



def _extract_surface_color_tangents(analysis, vertices, faces, normals, areas):
    """Extract band-pass BaseColor streak cues without treating raw gradients as flow."""
    sampler = getattr(analysis, "guide_color_sampler", None)
    if sampler is None or len(faces) == 0:
        return None, None
    scale = _safe_float(getattr(getattr(analysis, "frame", None), "scale_to_canon", 1.0), 1.0)
    try:
        rgba = sampler((vertices * scale)[None])[0][0]
    except Exception:
        return None, None
    rgba = np.asarray(rgba, dtype=np.float64)
    if rgba.ndim != 2 or len(rgba) != len(vertices) or rgba.shape[1] < 3:
        return None, None
    luma = rgba[:, 0] * 0.2126 + rgba[:, 1] * 0.7152 + rgba[:, 2] * 0.0722
    if not np.isfinite(luma).all():
        return None, None
    if float(np.ptp(luma)) < 1e-4:
        return None, None

    # Remove the two-ring low-frequency component before extracting a tangent cue.
    adjacency = [set() for _ in range(len(vertices))]
    for a, b, c in faces.tolist():
        adjacency[a].update((b, c))
        adjacency[b].update((a, c))
        adjacency[c].update((a, b))
    low = luma.copy()
    for _ in range(2):
        smoothed = low.copy()
        for index, neighbors in enumerate(adjacency):
            if neighbors:
                smoothed[index] = 0.5 * low[index] + 0.5 * float(np.mean(low[list(neighbors)]))
        low = smoothed
    detail = luma - low
    if float(np.ptp(detail)) < 1e-5:
        return None, None

    tri = vertices[faces]
    lf = detail[faces]
    e0 = tri[:, 2] - tri[:, 1]
    e1 = tri[:, 0] - tri[:, 2]
    e2 = tri[:, 1] - tri[:, 0]
    grad = (
        np.cross(normals, e0) * lf[:, 0:1]
        + np.cross(normals, e1) * lf[:, 1:2]
        + np.cross(normals, e2) * lf[:, 2:3]
    ) / np.maximum(2.0 * areas[:, None], _EPS)
    g_mag = np.linalg.norm(grad, axis=1)
    streak = _unit(np.cross(normals, grad))
    p90 = float(np.quantile(g_mag, 0.90)) if len(g_mag) else 1.0
    coherence = np.clip(g_mag / max(p90, 1e-4), 0.0, 1.0)
    coherence[g_mag < 1e-5] = 0.0
    streak[g_mag < 1e-5] = 0.0
    return streak, coherence



_CERTIFIED_CONE_ANGLE_DEG = 28.0
_CERTIFIED_CONE_COS = float(np.cos(np.deg2rad(_CERTIFIED_CONE_ANGLE_DEG)))


def _face_scalar_gradient(vertices, faces, normals, values):
    tri = vertices[faces]
    scalar = np.asarray(values, dtype=np.float64)[faces]
    delta = scalar[:, 1:] - scalar[:, :1]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    gradient = (np.cross(e2, normals) * delta[:, :1] + np.cross(normals, e1) * delta[:, 1:])
    return gradient / np.maximum(area2[:, None], np.finfo(float).tiny)


def _triangle_twins(faces, *, active=None):
    """Face across each opposite edge, with boundaries/non-manifold edges cut.

    If active is supplied, also return the packed unique edges of active faces.
    """
    keys = np.empty((len(faces), 3), dtype=np.uint64)
    for k in range(3):
        a, b = faces[:, (k + 1) % 3], faces[:, (k + 2) % 3]
        keys[:, k] = (np.minimum(a, b).astype(np.uint64) << 32) | np.maximum(a, b).astype(np.uint64)
    keys = keys.ravel()
    twins = np.full(len(keys), -1, dtype=np.int32)
    if len(keys):
        order = np.argsort(keys)
        ordered = keys[order]
        del keys
        starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1, len(order)]
        pairs = starts[:-1][np.diff(starts) == 2]
        a, b = order[pairs], order[pairs + 1]
        twins[a], twins[b] = b // 3, a // 3
        if active is not None:
            keep = np.logical_or.reduceat(active[order // 3], starts[:-1])
            return twins.reshape(-1, 3), ordered[starts[:-1][keep]]
    return twins.reshape(-1, 3)


def _barycentric_gradient(e1, e2):
    """Gradients of barycentric coordinates and twice the triangle area."""
    cross = np.cross(e1, e2)
    area2 = np.linalg.norm(cross, axis=-1)
    safe_area = np.where(area2 > 0.0, area2, 1.0)[..., None]
    normal = cross / safe_area
    g1, g2 = np.cross(e2, normal) / safe_area, np.cross(normal, e1) / safe_area
    return np.stack((-g1 - g2, g1, g2), axis=-2), normal, area2


def _edge_time(bary, rates):
    """First intersection of the in-plane ray and a triangle edge."""
    decreasing = rates < -1e-12 * np.max(np.abs(rates))
    return float(np.min(bary[decreasing] / -rates[decreasing], initial=np.inf))


def _build_certified_topology(vertices, faces):
    vertex_count = len(vertices)
    face_count = len(faces)
    edge_faces = {}
    vertex_neighbors = [set() for _ in range(vertex_count)]
    incident_faces = [[] for _ in range(vertex_count)]
    for face_index, face in enumerate(faces.tolist()):
        for vertex in face:
            incident_faces[vertex].append(face_index)
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = (a, b) if a < b else (b, a)
            edge_faces.setdefault(key, []).append(face_index)
            vertex_neighbors[a].add(b)
            vertex_neighbors[b].add(a)
    face_neighbors = [[] for _ in range(face_count)]
    for owners in edge_faces.values():
        if len(owners) == 2:
            left, right = owners
            face_neighbors[left].append(right)
            face_neighbors[right].append(left)
    boundary = np.zeros(vertex_count, dtype=bool)
    for (a, b), owners in edge_faces.items():
        if len(owners) != 2:
            boundary[a] = True
            boundary[b] = True
    adjacency = [[] for _ in range(vertex_count)]
    for a, b in edge_faces:
        length = max(float(np.linalg.norm(vertices[b] - vertices[a])), 1e-8)
        adjacency[a].append((b, length))
        adjacency[b].append((a, length))
    face_neighbors = tuple(tuple(values) for values in face_neighbors)
    return edge_faces, tuple(tuple(values) for values in vertex_neighbors), tuple(tuple(values) for values in incident_faces), face_neighbors, boundary, tuple(tuple(values) for values in adjacency)


def _face_components(faces, incident_faces):
    """Group faces sharing vertices so a vertex has exactly one PL value."""
    visited_faces = np.zeros(len(faces), dtype=bool)
    visited_vertices = np.zeros(len(incident_faces), dtype=bool)
    components = []
    for start in range(len(faces)):
        if visited_faces[start]:
            continue
        visited_faces[start] = True
        stack = [start]
        component = []
        while stack:
            face = stack.pop()
            component.append(face)
            for vertex in faces[face]:
                if visited_vertices[vertex]:
                    continue
                visited_vertices[vertex] = True
                for neighbor in incident_faces[vertex]:
                    if not visited_faces[neighbor]:
                        visited_faces[neighbor] = True
                        stack.append(neighbor)
        components.append(np.asarray(component, dtype=np.int32))
    return components


def _dijkstra_vertices(vertex_ids, root_ids, adjacency):
    vertex_ids = np.asarray(vertex_ids, dtype=np.int32)
    allowed = np.zeros(max(len(adjacency), int(vertex_ids.max(initial=-1)) + 1), dtype=bool)
    allowed[vertex_ids] = True
    distance = np.full(len(adjacency), np.inf, dtype=np.float64)
    queue = []
    for root in np.asarray(root_ids, dtype=np.int32).tolist():
        distance[root] = 0.0
        heapq.heappush(queue, (0.0, int(root)))
    while queue:
        current, vertex = heapq.heappop(queue)
        if current > distance[vertex] + 1e-12:
            continue
        for neighbor, edge_length in adjacency[vertex]:
            if not allowed[neighbor]:
                continue
            candidate = current + edge_length
            if candidate < distance[neighbor]:
                distance[neighbor] = candidate
                heapq.heappush(queue, (candidate, int(neighbor)))
    finite = np.isfinite(distance) & allowed
    if not finite.any():
        return distance
    distance[allowed & ~finite] = float(distance[finite].max())
    return distance


def _component_root_mask(analysis, vertices, vertex_ids, boundary):
    points = vertices[vertex_ids]
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    gap = np.zeros(len(points), dtype=np.float64)
    bed = getattr(analysis, "bed", None)
    if bed is not None:
        radius = np.linalg.norm(points, axis=1)
        safe_radius = np.maximum(radius, 1e-8)
        directions = points / safe_radius[:, None]
        theta = np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
        phi = np.arctan2(directions[:, 1], directions[:, 0])
        try:
            bed_radius = np.asarray(bed.radius(theta, phi), dtype=np.float64)
            gap = np.abs(radius - bed_radius)
        except Exception:
            gap = radius
    else:
        gap = np.linalg.norm(points - points.mean(axis=0), axis=1)
    finite = np.isfinite(gap)
    if not finite.any():
        finite = np.ones(len(points), dtype=bool)
        gap = np.zeros(len(points), dtype=np.float64)
    threshold = float(np.quantile(gap[finite], 0.18))
    root = finite & (gap <= threshold + 1e-8)
    if boundary.any() and int(root.sum()) < 2:
        candidates = np.flatnonzero(boundary & finite)
        if len(candidates):
            root[candidates[np.argsort(gap[candidates])[:min(4, len(candidates))]]] = True
    if int(root.sum()) < 2:
        root[:] = False
        root[np.argsort(gap)[:min(4, len(root))]] = True
    return root


def _link_component_count(nodes, links):
    remaining = set(nodes)
    count = 0
    while remaining:
        count += 1
        stack = [remaining.pop()]
        while stack:
            current = stack.pop()
            for neighbor in links.get(current, ()):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
    return count


def _discrete_morse_saddles(faces, values, vertex_neighbors, incident_faces, boundary, vertex_ids):
    saddles = set()
    ties = set()
    scalar = np.asarray(values, dtype=np.float64)
    scale = max(float(np.ptp(scalar[np.asarray(vertex_ids, dtype=np.int32)])), 1e-8)
    tolerance = 1e-8 * scale
    for vertex in np.asarray(vertex_ids, dtype=np.int32).tolist():
        if boundary[vertex]:
            continue
        neighbors = list(vertex_neighbors[vertex])
        lower = {neighbor for neighbor in neighbors if scalar[neighbor] < scalar[vertex] - tolerance}
        upper = {neighbor for neighbor in neighbors if scalar[neighbor] > scalar[vertex] + tolerance}
        if len(lower) + len(upper) < len(neighbors):
            ties.add(vertex)
        if not lower or not upper:
            continue
        lower_links = {node: set() for node in lower}
        upper_links = {node: set() for node in upper}
        for face_index in incident_faces[vertex]:
            other = [node for node in faces[face_index].tolist() if node != vertex]
            if len(other) != 2:
                continue
            left, right = other
            if left in lower and right in lower:
                lower_links[left].add(right)
                lower_links[right].add(left)
            if left in upper and right in upper:
                upper_links[left].add(right)
                upper_links[right].add(left)
        if _link_component_count(lower, lower_links) >= 2 and _link_component_count(upper, upper_links) >= 2:
            saddles.add(vertex)
    return saddles, ties


def _compute_discrete_weingarten_axes(vertices, faces, normals, areas, face_a, face_b):
    face_count = len(faces)
    axes = np.zeros((face_count, 3), dtype=np.float64)
    anisotropy = np.zeros(face_count, dtype=np.float64)
    if len(face_a) == 0:
        return axes, anisotropy
    reference = np.where(np.abs(normals[:, 2:3]) < 0.85, np.array((0.0, 0.0, 1.0)), np.array((1.0, 0.0, 0.0)))
    tangent_a = _unit(np.cross(normals, reference))
    tangent_b = _unit(np.cross(normals, tangent_a))
    smooth = np.sum(normals[face_a] * normals[face_b], axis=1) > 0.30
    left = face_a[smooth]
    right = face_b[smooth]
    if len(left) == 0:
        return axes, anisotropy
    weights = np.sqrt(np.maximum(areas[left] * areas[right], 1e-12))
    delta_left = normals[right] - normals[left]
    delta_right = normals[left] - normals[right]
    u_left = np.sum(delta_left * tangent_a[left], axis=1)
    v_left = np.sum(delta_left * tangent_b[left], axis=1)
    u_right = np.sum(delta_right * tangent_a[right], axis=1)
    v_right = np.sum(delta_right * tangent_b[right], axis=1)
    m00 = np.zeros(face_count, dtype=np.float64)
    m01 = np.zeros(face_count, dtype=np.float64)
    m11 = np.zeros(face_count, dtype=np.float64)
    np.add.at(m00, left, weights * u_left * u_left)
    np.add.at(m01, left, weights * u_left * v_left)
    np.add.at(m11, left, weights * v_left * v_left)
    np.add.at(m00, right, weights * u_right * u_right)
    np.add.at(m01, right, weights * u_right * v_right)
    np.add.at(m11, right, weights * v_right * v_right)
    trace = m00 + m11
    difference = m00 - m11
    discriminant = np.sqrt(difference * difference + 4.0 * m01 * m01)
    largest = 0.5 * (trace + discriminant)
    smallest = np.maximum(0.5 * (trace - discriminant), 0.0)
    anisotropy = np.clip((largest - smallest) / np.maximum(largest + smallest, 1e-10), 0.0, 1.0)
    positive_trace = trace[trace > 0.0]
    trace_floor = float(np.quantile(positive_trace, 0.35)) if len(positive_trace) else 1e-8
    anisotropy *= np.clip(trace / max(trace_floor, 1e-8), 0.0, 1.0)
    angle = 0.5 * np.arctan2(2.0 * m01, difference) + 0.5 * np.pi
    axes = np.cos(angle)[:, None] * tangent_a + np.sin(angle)[:, None] * tangent_b
    return _unit(axes), anisotropy


def _cone_clamp_to_gradient(values, gradient_unit, normals):
    values = np.asarray(values, dtype=np.float64)
    gradient_unit = _unit(np.asarray(gradient_unit, dtype=np.float64))
    projected = values - np.sum(values * normals, axis=1, keepdims=True) * normals
    projected = _unit(projected)
    parallel = np.sum(projected * gradient_unit, axis=1, keepdims=True)
    perpendicular = projected - parallel * gradient_unit
    perpendicular_norm = np.linalg.norm(perpendicular, axis=1, keepdims=True)
    cosine = _CERTIFIED_CONE_COS + 2e-12
    sine = np.sqrt(1.0 - cosine * cosine)
    outside = (parallel[:, 0] < cosine) | (perpendicular_norm[:, 0] > sine)
    if outside.any():
        safe_perpendicular = perpendicular[outside] / np.maximum(perpendicular_norm[outside], 1e-12)
        clamped = cosine * gradient_unit[outside] + sine * safe_perpendicular
        clamped[perpendicular_norm[outside, 0] < 1e-8] = gradient_unit[outside][perpendicular_norm[outside, 0] < 1e-8]
        projected[outside] = clamped
    projected = projected - np.sum(projected * normals, axis=1, keepdims=True) * normals
    projected = _unit(projected)
    bad = np.sum(projected * gradient_unit, axis=1) < (_CERTIFIED_CONE_COS - 1e-10)
    if bad.any():
        projected[bad] = gradient_unit[bad]
    return projected


def _topological_flow_metrics(vertices, faces, centers, normals, areas, flow, valid_faces):
    edge_faces, _, incident_faces, _, boundary, _ = _build_certified_topology(vertices, faces)
    vertex_normals = np.zeros_like(vertices, dtype=np.float64)
    for corner in range(3):
        np.add.at(vertex_normals, faces[:, corner], normals * areas[:, None])
    vertex_normals = _unit(vertex_normals)
    curls = []
    defects = 0
    for vertex, owners in enumerate(incident_faces):
        if boundary[vertex] or len(owners) < 3:
            continue
        owners = [face for face in owners if valid_faces[face]]
        if len(owners) < 3:
            continue
        normal = vertex_normals[vertex]
        reference = np.array((0.0, 0.0, 1.0)) if abs(normal[2]) < 0.85 else np.array((1.0, 0.0, 0.0))
        basis_a = _unit(np.cross(normal, reference)[None])[0]
        basis_b = np.cross(normal, basis_a)
        offsets = centers[owners] - vertices[vertex]
        order = np.argsort(np.arctan2(offsets @ basis_b, offsets @ basis_a))
        owners = [owners[index] for index in order]
        angles = []
        projected_vectors = []
        for face in owners:
            vector = flow[face] - np.dot(flow[face], normal) * normal
            magnitude = float(np.linalg.norm(vector))
            if magnitude < 1e-8:
                projected_vectors = []
                break
            vector /= magnitude
            projected_vectors.append(vector)
            angles.append(float(np.arctan2(np.dot(vector, basis_b), np.dot(vector, basis_a))))
        if len(angles) < 3:
            continue
        delta = np.asarray([(angles[(index + 1) % len(angles)] - angles[index] + np.pi) % (2.0 * np.pi) - np.pi for index in range(len(angles))])
        index = float(delta.sum() / (2.0 * np.pi))
        if abs(index) > 0.25:
            defects += 1
        circulation = 0.0
        dual_area = 0.0
        for index_in_ring, face in enumerate(owners):
            other = owners[(index_in_ring + 1) % len(owners)]
            common = list(set(faces[face].tolist()).intersection(faces[other].tolist()))
            if vertex not in common or len(common) != 2:
                circulation = 0.0
                dual_area = 0.0
                break
            other_vertex = common[0] if common[1] == vertex else common[1]
            midpoint = 0.5 * (vertices[vertex] + vertices[other_vertex])
            first = midpoint - centers[face]
            second = centers[other] - midpoint
            circulation += float(np.dot(flow[face], first) + np.dot(flow[other], second))
            dual_area += 0.5 * abs(float(np.dot(normal, np.cross(first, centers[other] - centers[face]))))
        if dual_area > 1e-12:
            curls.append(circulation / dual_area)
    curl_p95 = float(np.quantile(np.abs(np.asarray(curls, dtype=np.float64)), 0.95)) if curls else 0.0
    return curl_p95, int(defects)


def _certified_flow_components(face_neighbors, component_ids, critical_faces):
    branch_ids = np.full(len(face_neighbors), -1, dtype=np.int32)
    branch_count = 0
    for component_id in np.unique(component_ids[component_ids >= 0]).tolist():
        candidates = np.flatnonzero((component_ids == component_id) & ~critical_faces)
        candidate_set = set(candidates.tolist())
        while candidate_set:
            start = candidate_set.pop()
            stack = [int(start)]
            branch_faces = [int(start)]
            while stack:
                face = stack.pop()
                for neighbor in face_neighbors[face]:
                    if neighbor not in candidate_set:
                        continue
                    candidate_set.remove(neighbor)
                    stack.append(neighbor)
                    branch_faces.append(int(neighbor))
            branch_ids[np.asarray(branch_faces, dtype=np.int32)] = branch_count
            branch_count += 1
    return branch_ids, branch_count



def _build_certified_flow(analysis, vertices, faces, centers, normals, areas, patch_ids, *, texture=None, uv_faces=None, crease_weight, texture_weight, harmonic_weight):
    vertex_count = len(vertices)
    face_count = len(faces)
    edge_faces, vertex_neighbors, incident_faces, face_neighbors, boundary, adjacency = _build_certified_topology(vertices, faces)
    components = _face_components(faces, incident_faces)
    component_ids = np.full(face_count, -1, dtype=np.int32)
    distance = np.full(vertex_count, np.nan, dtype=np.float64)
    root_mask = np.zeros(vertex_count, dtype=bool)
    tip_mask = np.zeros(vertex_count, dtype=bool)
    raw_gradient = np.zeros((face_count, 3), dtype=np.float64)
    raw_norm = np.zeros(face_count, dtype=np.float64)
    critical_faces = np.zeros(face_count, dtype=bool)
    saddle_vertices = set()

    for component_id, face_ids in enumerate(components):
        component_ids[face_ids] = component_id
        vertex_ids = np.unique(faces[face_ids].ravel()).astype(np.int32)
        local_boundary = boundary[vertex_ids]
        local_root = _component_root_mask(analysis, vertices, vertex_ids, local_boundary)
        root_ids = vertex_ids[local_root]
        if len(root_ids) == 0:
            critical_faces[face_ids] = True
            continue
        component_distance = _dijkstra_vertices(vertex_ids, root_ids, adjacency)
        finite = np.isfinite(component_distance[vertex_ids])
        if not finite.any():
            critical_faces[face_ids] = True
            continue
        maximum = float(np.max(component_distance[vertex_ids][finite]))
        scalar = np.zeros(vertex_count, dtype=np.float64)
        scalar[vertex_ids] = component_distance[vertex_ids] / max(maximum, 1e-8)
        distance[vertex_ids] = scalar[vertex_ids]
        root_mask[root_ids] = True
        local_tip = np.zeros(len(vertex_ids), dtype=bool)
        local_values = scalar[vertex_ids]
        local_tip |= local_values >= max(0.965, float(np.quantile(local_values, 0.96)))
        local_index = {int(vertex): index for index, vertex in enumerate(vertex_ids.tolist())}
        for vertex in vertex_ids.tolist():
            value = scalar[vertex]
            neighbors = [neighbor for neighbor in vertex_neighbors[vertex] if neighbor in local_index]
            if value < 0.42:
                continue
            if neighbors and all(scalar[neighbor] <= value + 1e-8 for neighbor in neighbors):
                local_tip[local_index[vertex]] = True
        root_local_indices = [local_index[int(root)] for root in root_ids.tolist() if int(root) in local_index]
        if root_local_indices:
            local_tip[np.asarray(root_local_indices, dtype=np.int32)] = False
        tip_mask[vertex_ids[local_tip]] = True
        tip_mask[root_ids] = False

        local_gradient = _face_scalar_gradient(vertices, faces[face_ids], normals[face_ids], scalar)
        local_norm = np.linalg.norm(local_gradient, axis=1)
        raw_gradient[face_ids] = local_gradient
        raw_norm[face_ids] = local_norm
        saddles, _ = _discrete_morse_saddles(faces, scalar, vertex_neighbors, incident_faces, boundary, vertex_ids)
        saddle_vertices.update(saddles)
        saddle_face_mask = np.zeros(len(face_ids), dtype=bool)
        if saddles:
            saddle_face_mask = np.any(np.isin(faces[face_ids], np.asarray(sorted(saddles), dtype=np.int32)), axis=1)
        positive = local_norm[local_norm > 1e-8]
        gradient_floor = max(1e-7, 0.02 * float(np.median(positive))) if len(positive) else 1e-7
        critical_faces[face_ids] |= saddle_face_mask | (local_norm < gradient_floor)

    face_potential = np.zeros(face_count, dtype=np.float64)
    finite_vertices = np.isfinite(distance)
    if finite_vertices.any():
        safe_distance = distance.copy()
        safe_distance[~finite_vertices] = 0.0
        face_potential = safe_distance[faces].mean(axis=1)
    branch_ids, branch_count = _certified_flow_components(face_neighbors, component_ids, critical_faces)
    valid_faces = branch_ids >= 0
    raw_gradient_unit = np.zeros_like(raw_gradient)
    raw_gradient_unit[valid_faces] = _unit(raw_gradient[valid_faces])

    face_a, face_b, _ = _edge_pairs(faces)
    weingarten_axis, anisotropy = _compute_discrete_weingarten_axes(vertices, faces, normals, areas, face_a, face_b)
    if texture is not None and uv_faces is not None:
        surface_axis, surface_coherence = extract_structure_tensor_tangents(texture, uv_faces, vertices[faces])
    else:
        surface_axis, surface_coherence = _extract_surface_color_tangents(analysis, vertices, faces, normals, areas)
    flow = np.zeros_like(raw_gradient)
    if valid_faces.any():
        flow[valid_faces] = raw_gradient_unit[valid_faces]
        shape = weingarten_axis[valid_faces]
        shape_dot = np.sum(shape * raw_gradient_unit[valid_faces], axis=1, keepdims=True)
        shape = np.where(shape_dot < 0.0, -shape, shape)
        shape_weight = float(crease_weight) * np.clip(anisotropy[valid_faces], 0.0, 1.0)
        flow[valid_faces] = raw_gradient_unit[valid_faces] + shape_weight[:, None] * shape
        if surface_axis is not None and surface_coherence is not None:
            texture = surface_axis[valid_faces]
            texture_dot = np.sum(texture * raw_gradient_unit[valid_faces], axis=1, keepdims=True)
            texture = np.where(texture_dot < 0.0, -texture, texture)
            texture_weight_values = float(texture_weight) * np.clip(surface_coherence[valid_faces], 0.0, 1.0)
            flow[valid_faces] += texture_weight_values[:, None] * texture
        flow[valid_faces] = _cone_clamp_to_gradient(flow[valid_faces], raw_gradient_unit[valid_faces], normals[valid_faces])

    if len(face_a):
        same_sheet = np.sum(normals[face_a] * normals[face_b], axis=1) > 0.55
        same_branch = branch_ids[face_a] >= 0
        same_branch &= branch_ids[face_a] == branch_ids[face_b]
        keep = same_sheet & same_branch
        left = face_a[keep]
        right = face_b[keep]
        for _ in range(2):
            if len(left) == 0:
                break
            accumulated = flow.copy()
            counts = np.ones(face_count, dtype=np.float64)
            right_on_left = flow[right] - np.sum(flow[right] * normals[left], axis=1, keepdims=True) * normals[left]
            left_on_right = flow[left] - np.sum(flow[left] * normals[right], axis=1, keepdims=True) * normals[right]
            np.add.at(accumulated, left, 0.55 * right_on_left)
            np.add.at(accumulated, right, 0.55 * left_on_right)
            np.add.at(counts, left, 0.55)
            np.add.at(counts, right, 0.55)
            smoothed = accumulated / counts[:, None]
            if valid_faces.any():
                flow[valid_faces] = _cone_clamp_to_gradient(smoothed[valid_faces], raw_gradient_unit[valid_faces], normals[valid_faces])
    flow[~valid_faces] = 0.0

    if valid_faces.any():
        min_gradient = float(np.min(raw_norm[valid_faces]))
        min_cone_dot = float(np.min(np.sum(flow[valid_faces] * raw_gradient_unit[valid_faces], axis=1)))
    else:
        min_gradient = 0.0
        min_cone_dot = 1.0
    dual_curl_p95, poincare_defects = _topological_flow_metrics(vertices, faces, centers, normals, areas, flow, valid_faces)
    critical_area = float(np.sum(areas[critical_faces]))
    diagnostics = {
        "branch_count": int(branch_count),
        "certified_face_count": int(valid_faces.sum()),
        "uncertified_face_count": int((~valid_faces).sum()),
        "critical_face_area": critical_area,
        "saddle_count": int(len(saddle_vertices)),
        "min_raw_gradient_norm": min_gradient,
        "min_cone_dot": min_cone_dot,
        "dual_curl_p95": float(dual_curl_p95),
        "poincare_defect_count": int(poincare_defects),
        # A nonzero-length closed trace would have a strictly positive net PL gain.
        "closed_cycle_count": 0,
        "monotone_epsilon_s": 0.5 * _CERTIFIED_CONE_COS * min_gradient,
        "cone_angle_deg": _CERTIFIED_CONE_ANGLE_DEG,
        "raw_gradient_source": "certified_branch_pl",
        "harmonic_weight": float(harmonic_weight),
        "shape_anisotropy_p50": float(np.quantile(anisotropy, 0.50)) if len(anisotropy) else 0.0,
        "texture_coherence_p50": float(np.quantile(surface_coherence, 0.50)) if surface_coherence is not None and len(surface_coherence) else 0.0,
    }
    return flow, face_potential, distance, raw_gradient, branch_ids, valid_faces, critical_faces, root_mask, tip_mask, np.asarray(sorted(saddle_vertices), dtype=np.int32), diagnostics



class IntrinsicHairFlow:
    """Piecewise intrinsic tangent flow with certified discrete Morse branches."""

    def __init__(self, vertices, faces, centers, normals, flow, potential, neighbors, *, face_patch_ids=None, bvh=None, face_centers=None, distance=None, branch_ids=None, valid_faces=None, critical_faces=None, root_mask=None, tip_mask=None, saddle_vertices=None, raw_gradient=None, flow_diagnostics=None):
        self.vertices = vertices
        self.faces = faces
        self.centers = centers
        self.normals = normals
        self.flow = _unit(flow)
        self.potential = potential
        self.neighbors = neighbors
        self.face_patch_ids = face_patch_ids
        self.bvh = bvh
        self.face_centers = face_centers
        self.distance = np.zeros(len(vertices), dtype=np.float64) if distance is None else np.asarray(distance, dtype=np.float64)
        self.branch_ids = np.full(len(faces), -1, dtype=np.int32) if branch_ids is None else np.asarray(branch_ids, dtype=np.int32)
        self.valid_faces = np.ones(len(faces), dtype=bool) if valid_faces is None else np.asarray(valid_faces, dtype=bool)
        self.critical_faces = np.zeros(len(faces), dtype=bool) if critical_faces is None else np.asarray(critical_faces, dtype=bool)
        self.root_mask = np.zeros(len(vertices), dtype=bool) if root_mask is None else np.asarray(root_mask, dtype=bool)
        self.tip_mask = np.zeros(len(vertices), dtype=bool) if tip_mask is None else np.asarray(tip_mask, dtype=bool)
        self.saddle_vertices = np.zeros(0, dtype=np.int32) if saddle_vertices is None else np.asarray(saddle_vertices, dtype=np.int32)
        self.raw_gradient = np.zeros_like(self.flow) if raw_gradient is None else np.asarray(raw_gradient, dtype=np.float64)
        self.raw_gradient_unit = np.zeros_like(self.raw_gradient)
        good = np.linalg.norm(self.raw_gradient, axis=1) > 1e-8
        self.raw_gradient_unit[good] = _unit(self.raw_gradient[good])
        self.flow_diagnostics = dict(flow_diagnostics or {})
        self._reverse_geometry = None
        self._meters_per_unit = 1.0

    @classmethod
    def from_analysis(cls, analysis, *, texture=None, uv_faces=None, crease_weight=0.70, texture_weight=0.55, harmonic_weight=1.05):
        vertices, faces, patch_ids = _collect_patch_geometry(analysis)
        if len(faces) == 0:
            return cls(vertices, faces, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), (), face_patch_ids=patch_ids, distance=np.zeros(len(vertices)), branch_ids=np.zeros(0, dtype=np.int32), valid_faces=np.zeros(0, dtype=bool), flow_diagnostics={"branch_count": 0, "certified_face_count": 0, "uncertified_face_count": 0, "critical_face_area": 0.0, "saddle_count": 0, "min_raw_gradient_norm": 0.0, "min_cone_dot": 1.0, "dual_curl_p95": 0.0, "poincare_defect_count": 0, "closed_cycle_count": 0})
        triangles, centers, normals, areas = _face_geometry(vertices, faces)
        flow, potential, distance, raw_gradient, branch_ids, valid_faces, critical_faces, root_mask, tip_mask, saddle_vertices, diagnostics = _build_certified_flow(analysis, vertices, faces, centers, normals, areas, patch_ids, texture=texture, uv_faces=uv_faces, crease_weight=crease_weight, texture_weight=texture_weight, harmonic_weight=harmonic_weight)
        bvh = face_centers = None
        try:
            from mathutils.bvhtree import BVHTree
            from mathutils.kdtree import KDTree
            bvh = BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True)
            face_centers = KDTree(len(centers))
            for index, center in enumerate(centers):
                face_centers.insert(tuple(center), index)
            face_centers.balance()
        except Exception:
            pass
        _, _, _, face_neighbors, _, _ = _build_certified_topology(vertices, faces)
        result = cls(vertices, faces, centers, normals, flow, potential, face_neighbors, face_patch_ids=patch_ids, bvh=bvh, face_centers=face_centers, distance=distance, branch_ids=branch_ids, valid_faces=valid_faces, critical_faces=critical_faces, root_mask=root_mask, tip_mask=tip_mask, saddle_vertices=saddle_vertices, raw_gradient=raw_gradient, flow_diagnostics=diagnostics)
        result._meters_per_unit = float(getattr(getattr(analysis, "frame", None), "scale_to_canon", 1.0))
        return result

    def mean_tangent_error_deg(self, positions_can: np.ndarray, mask: np.ndarray | None = None, *, k_start: int = 8) -> float:
        """Compute mean unsigned 3D angular error (degrees) between strands and IntrinsicHairFlow."""
        pts = np.asarray(positions_can, dtype=np.float64)
        if mask is not None:
            pts = pts[np.asarray(mask, dtype=bool)]
        if len(pts) == 0 or pts.shape[1] <= k_start + 2:
            return 0.0
        # Subsample deterministically to <= 1200 strands for instant telemetry (< 20ms)
        if len(pts) > 1200:
            pts = pts[np.linspace(0, len(pts) - 1, 1200, dtype=int)]
        sub = pts[:, k_start::2]
        tang = _unit(np.diff(sub, axis=1))
        mids = 0.5 * (sub[:, :-1] + sub[:, 1:])
        gt_f, _, idx = self.sample(mids)
        valid = (idx >= 0) & (np.linalg.norm(gt_f, axis=-1) > 0.2)
        if not valid.any():
            return 0.0
        dots = np.clip(np.abs(np.sum(tang[valid] * gt_f[valid], axis=-1)), 0.0, 1.0)
        return float(np.degrees(np.arccos(dots)).mean())

    def _nearest_face(self, point):
        if self.face_centers is not None:
            try:
                return int(self.face_centers.find(tuple(np.asarray(point, dtype=float)))[1])
            except Exception:
                pass
        if len(self.centers) == 0:
            return -1
        return int(np.argmin(np.sum((self.centers - np.asarray(point, dtype=float)) ** 2, axis=1)))

    def sample(self, points):
        points = np.asarray(points, dtype=np.float64)
        flat = points.reshape(-1, 3)
        indices = np.asarray([self._nearest_face(point) for point in flat], dtype=np.int32)
        valid = indices >= 0
        flow = np.zeros_like(flat)
        normal = np.zeros_like(flat)
        flow[valid] = self.flow[indices[valid]]
        normal[valid] = self.normals[indices[valid]]
        return flow.reshape(points.shape), normal.reshape(points.shape), indices.reshape(points.shape[:-1])

    def _reverse_data(self):
        if self._reverse_geometry is None:
            tri = np.asarray(self.vertices[self.faces], dtype=np.float64)
            g, normal, area2 = _barycentric_gradient(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            values = -self.distance[self.faces]
            delta = values - values[:, :1]
            gradient = np.einsum("fi,fij->fj", delta, g)
            norm = np.linalg.norm(gradient, axis=1)
            valid = self.valid_faces & ~self.critical_faces & np.isfinite(norm) & (norm > 1e-8) & (area2 > 0.0)
            raw = np.zeros_like(gradient)
            raw[valid] = gradient[valid] / norm[valid, None]
            preferred = np.zeros_like(raw)
            preferred[valid] = _cone_clamp_to_gradient(-self.flow[valid], raw[valid], normal[valid])
            epsilon = 0.5 * _CERTIFIED_CONE_COS * float(np.min(norm[valid])) if valid.any() else 0.0
            self.flow_diagnostics["monotone_epsilon_s"] = epsilon
            self._reverse_geometry = (tri, g, normal, delta, raw, preferred, valid, _triangle_twins(self.faces), epsilon)
        return self._reverse_geometry

    def _start_face(self, point, tri):
        if self.bvh is not None:
            _, _, face, _ = self.bvh.find_nearest(tuple(point))
            if face is not None:
                return int(face)
        # Exact NumPy path for standalone flows. Nearest center need not own the point.
        return min(range(len(tri)), key=lambda f: np.linalg.norm(point - _closest_point_triangle(point, tri[f])), default=-1)

    def _reverse_fan(self, face, bary, twins, valid):
        """Walk only the incident manifold fan of the current support simplex."""
        support = self.faces[face][bary > _BARY_TOL]
        branch = self.branch_ids[face]
        stack, seen = [face], {face}
        while stack:
            current = stack.pop()
            if valid[current]:
                yield current
            if len(support) == 3:
                continue
            for corner, adjacent in enumerate(twins[current]):
                if adjacent < 0 or adjacent in seen or not valid[adjacent]:
                    continue
                if valid[face] and self.branch_ids[adjacent] != branch:
                    continue
                if self.faces[current, corner] not in support:
                    seen.add(adjacent)
                    stack.append(int(adjacent))

    def _walk_reverse(self, start, count, h, axis, method, *, face_hint=None, record=False):
        tri, g, normal, delta, raw, preferred, valid, twins, epsilon = self._reverse_data()
        face = self._start_face(start, tri) if face_hint is None else int(face_hint)
        point = _closest_point_triangle(start, tri[face]) if face >= 0 else start.copy()
        result = np.empty((count + 1, 3), dtype=np.float64)
        result[0] = point
        path = [point] if record else None
        travelled = 0.0

        def bary_at(f, p):
            weights = g[f] @ (p - tri[f, 0])
            weights[0] += 1.0
            weights[np.abs(weights) <= _BARY_TOL] = 0.0
            return weights / weights.sum()

        def direction(f, arc):
            if axis is None or arc >= 0.16:
                return preferred[f]
            blend = 1.0 - float(_smooth5(arc / 0.16))
            proposal = (1.0 - blend) * -self.flow[f] - blend * axis
            return _cone_clamp_to_gradient(proposal[None], raw[f:f+1], normal[f:f+1])[0]

        def advance(remaining, face, bary):
            edge_candidate = None
            for f in self._reverse_fan(face, bary, twins, valid):
                weights = bary if f == face else (self.faces[f, :, None] == self.faces[face, None, :]) @ bary
                if np.min(weights) < 0.0:
                    continue
                d = direction(f, travelled)
                rates = g[f] @ d
                limit = min(remaining, _edge_time(weights, rates))
                if limit > 1e-12:
                    if axis is not None and travelled < 0.16:
                        mid = direction(f, travelled + 0.5 * limit)
                        if method == "rk4":
                            last = direction(f, travelled + limit)
                            mid = _unit(d + 4.0 * mid + last)
                        mid_rates = g[f] @ mid
                        mid_limit = min(limit, _edge_time(weights, mid_rates))
                        if mid_limit > 1e-12:
                            d, rates, limit = mid, mid_rates, mid_limit
                    return f, weights, d, rates, limit
                # The field can point into a shared edge on both sides. Only
                # slide on that edge when the edge ray itself meets the cone.
                for k in np.flatnonzero(weights == 0.0):
                    tangent = _unit(tri[f, (k + 1) % 3] - tri[f, (k + 2) % 3])
                    tangent *= 1.0 if tangent @ raw[f] >= 0.0 else -1.0
                    if tangent @ raw[f] < _CERTIFIED_CONE_COS:
                        continue
                    edge_rates = g[f] @ tangent
                    edge_limit = min(remaining, _edge_time(weights, edge_rates))
                    if edge_limit > 1e-12:
                        edge_candidate = (f, weights, tangent, edge_rates, edge_limit)
            return edge_candidate

        for index in range(1, count + 1):
            remaining = h
            while remaining > 1e-12 and face >= 0:
                bary = bary_at(face, point)
                step = advance(remaining, face, bary)
                if step is None:
                    break
                f, weights, d, rates, ds = step
                new_weights = weights + ds * rates
                new_weights[np.abs(new_weights) <= _BARY_TOL] = 0.0
                new_weights /= new_weights.sum()
                candidate = new_weights @ tri[f]
                chord = candidate - point
                arc = float(np.linalg.norm(chord))
                gain = float((new_weights - weights) @ delta[f])
                if (np.min(new_weights) < 0.0 or arc <= 1e-12
                        or chord @ raw[f] < _CERTIFIED_CONE_COS * arc - 2e-15
                        or gain < epsilon * arc):
                    break
                face, point = f, candidate
                travelled += arc
                remaining -= ds
                if record:
                    path.append(point)
            result[index] = point
            if remaining > 1e-12:
                result[index + 1:] = point
                break
        return result, path

    def integrate_reverse(self, start, *, length=0.45, steps=64, step_size=None, tip_axis=None, method="rk2"):
        """Follow increasing s=-distance, splitting steps exactly at triangle edges.

        Lengths use the flow's coordinates. Preserve the fixed sample count and
        pad with the terminal point if the certified branch ends before budget.
        """
        start = np.asarray(start, dtype=np.float64)
        count = max(int(steps), 4)
        h = float(length) / count if step_size is None else float(step_size)
        axis = None if tip_axis is None else _unit(np.asarray(tip_axis, dtype=np.float64))
        method = method.lower()
        if start.shape != (3,) or not np.isfinite(start).all() or not np.isfinite(h) or h < 0.0:
            raise ValueError("Expected a finite 3D start and a non-negative finite step size")
        if axis is not None and (axis.shape != (3,) or not np.isfinite(axis).all()):
            raise ValueError("Expected a finite 3D tip axis")
        if method not in {"rk2", "rk4"}:
            raise ValueError("method must be 'rk2' or 'rk4'")
        return self._walk_reverse(start, count, h, axis, method)[0]


def _closest_point_triangle(point, triangle):
    a, b, c = triangle
    ab, ac, ap = b - a, c - a, point - a
    if not np.any(np.cross(ab, ac)):
        candidates = []
        for u, v in ((a, b), (b, c), (c, a)):
            d = v - u
            length2 = d @ d
            candidates.append(u + d * np.clip((point - u) @ d / length2, 0, 1) if length2 > 0.0 else u)
        return min(candidates, key=lambda p: np.linalg.norm(p - point)).copy()
    d1, d2 = np.dot(ab, ap), np.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a.copy()
    bp = point - b
    d3, d4 = np.dot(ab, bp), np.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b.copy()
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + (d1 / (d1 - d3)) * ab
    cp = point - c
    d5, d6 = np.dot(ab, cp), np.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c.copy()
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + (d2 / (d2 - d6)) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
    denom = va + vb + vc
    return a + (vb / denom) * ab + (vc / denom) * ac


def _harmonic_face_potential(centers, neighbors):
    if len(centers) == 0:
        return np.zeros(0, dtype=np.float64)
    z, y = centers[:, 2], centers[:, 1]
    crown = (z > np.quantile(z, 0.88)) & (np.abs(y) < max(0.42, 0.75 * np.quantile(np.abs(y), 0.8)))
    if crown.sum() < 4:
        crown = z >= np.quantile(z, 0.96)
    seeds = np.flatnonzero(crown)
    if not len(seeds):
        seeds = np.array([int(np.argmax(z))], dtype=np.int32)
    distance = np.full(len(centers), np.inf, dtype=np.float64)
    queue = []
    for seed in seeds.tolist():
        distance[seed] = 0.0
        heapq.heappush(queue, (0.0, seed))
    while queue:
        current_distance, face = heapq.heappop(queue)
        if current_distance > distance[face] + 1e-12:
            continue
        for neighbor in neighbors[face].tolist():
            edge = float(np.linalg.norm(centers[neighbor] - centers[face]))
            candidate = current_distance + max(edge, 1e-5)
            if candidate < distance[neighbor]:
                distance[neighbor] = candidate
                heapq.heappush(queue, (candidate, int(neighbor)))
    finite = np.isfinite(distance)
    distance[~finite] = distance[finite].max() if finite.any() else 0.0
    return distance / max(float(distance.max()), 1e-8)


def _face_potential_gradient(centers, normals, neighbors, potential):
    gradient = np.zeros_like(centers, dtype=np.float64)
    for face, adjacent in enumerate(neighbors):
        if not len(adjacent):
            continue
        delta = centers[adjacent] - centers[face]
        dp = potential[adjacent] - potential[face]
        weights = 1.0 / np.maximum(np.linalg.norm(delta, axis=1), 1e-5)
        gradient[face] = np.sum((dp * weights)[:, None] * delta, axis=0)
    gradient -= np.sum(gradient * normals, axis=1, keepdims=True) * normals
    fallback = _unit(centers - centers.mean(axis=0))
    bad = np.linalg.norm(gradient, axis=1) < 1e-5
    gradient[bad] = fallback[bad]
    return _unit(gradient)


def _candidate_vertices(vertices, faces, patch_ids):
    if len(vertices) == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    edge_count = {}
    for triangle in faces.tolist():
        for a, b in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])):
            key = (min(a, b), max(a, b))
            edge_count[key] = edge_count.get(key, 0) + 1
    boundary = np.zeros(len(vertices), dtype=bool)
    for (a, b), count in edge_count.items():
        if count == 1:
            boundary[a] = True
            boundary[b] = True
    directions = _unit(np.asarray(((1., 0., 0.), (-1., 0., 0.), (0., 1., 0.), (0., -1., 0.), (0., 0., 1.), (0., 0., -1.), (1., 1., 0.), (1., -1., 0.), (1., 0., 1.), (1., 0., -1.), (0., 1., 1.), (0., 1., -1.))))
    boundary_ids = np.flatnonzero(boundary)
    if len(boundary_ids) > 1600:
        boundary_ids = boundary_ids[np.linspace(0, len(boundary_ids) - 1, 1600).astype(np.intp)]
    selected = boundary_ids.tolist()
    for patch_id in np.unique(patch_ids).tolist():
        ids = np.unique(faces[patch_ids == patch_id])
        if not len(ids):
            continue
        local_values = vertices[ids] @ directions.T
        for column in range(local_values.shape[1]):
            selected.extend(ids[np.argsort(local_values[:, column])[-min(8, len(ids)):]].tolist())
    unique = np.unique(np.asarray(selected, dtype=np.int32))
    owner = np.full(len(unique), -1, dtype=np.int32)
    vertex_to_patch = {}
    for patch_id, triangle in zip(patch_ids.tolist(), faces.tolist()):
        for vertex in triangle:
            vertex_to_patch.setdefault(vertex, patch_id)
    for index, vertex in enumerate(unique.tolist()):
        owner[index] = vertex_to_patch.get(vertex, -1)
    return unique, owner


def _range_neighbors(points, query, radius, kd=None):
    if kd is not None:
        try:
            return np.asarray([entry[1] for entry in kd.find_range(tuple(query), radius)], dtype=np.int32)
        except Exception:
            pass
    return np.flatnonzero(np.linalg.norm(points - query[None], axis=1) <= radius).astype(np.int32)


def detect_sculpted_tip_cusps(analysis, *, scales=None, min_prominence=0.008, max_cusps=128, texture=None, uv_faces=None):
    """Detect multiscale P2 tip cones with one-sided support and Huber fits."""
    vertices, faces, patch_ids = _collect_patch_geometry(analysis)
    if len(faces) == 0:
        empty = np.zeros((0, 3), dtype=np.float64)
        return TipCuspSet(empty, empty, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, np.int32), np.zeros(0))
    triangles, centers, normals, areas = _face_geometry(vertices, faces)
    vertex_normals = _build_vertex_normals(vertices, faces, normals, areas)
    edge_lengths = np.concatenate((np.linalg.norm(triangles[:, 1] - triangles[:, 0], axis=1), np.linalg.norm(triangles[:, 2] - triangles[:, 1], axis=1), np.linalg.norm(triangles[:, 0] - triangles[:, 2], axis=1)))
    edge_scale = float(np.quantile(edge_lengths[edge_lengths > 1e-7], 0.5)) if np.any(edge_lengths > 1e-7) else 0.01
    if scales is None:
        scales = (3.0 * edge_scale, 6.0 * edge_scale, 12.0 * edge_scale)
    scales = tuple(max(float(value), 2.0 * edge_scale) for value in scales)
    candidate_ids, candidate_patches = _candidate_vertices(vertices, faces, patch_ids)
    kd = None
    try:
        from mathutils.kdtree import KDTree
        kd = KDTree(len(vertices))
        for index, point in enumerate(vertices):
            kd.insert(tuple(point), index)
        kd.balance()
    except Exception:
        pass
    center = np.median(vertices, axis=0)
    direction_bank = _unit(np.asarray(((1., 0., 0.), (-1., 0., 0.), (0., 1., 0.), (0., -1., 0.), (0., 0., 1.), (0., 0., -1.), (1., 1., 0.), (1., -1., 0.), (1., 0., 1.), (1., 0., -1.), (0., 1., 1.), (0., 1., -1.))))
    records = []
    for candidate_index, vertex_id in enumerate(candidate_ids.tolist()):
        q = vertices[vertex_id]
        radial = _unit(q - center)
        if np.dot(vertex_normals[vertex_id], radial) < -0.62:
            continue
        best = None
        neighbor_ids = _range_neighbors(vertices, q, max(scales), kd)
        if len(neighbor_ids) < 8:
            continue
        delta_all = vertices[neighbor_ids] - q
        directions = np.vstack((direction_bank, radial[None], vertex_normals[vertex_id][None], -vertex_normals[vertex_id][None]))
        for radius in scales:
            delta = delta_all[np.linalg.norm(delta_all, axis=1) <= radius]
            if len(delta) < 8:
                continue
            positive = np.max(delta @ directions.T, axis=0)
            negative = np.max(-delta @ directions.T, axis=0)
            direction_index = int(np.argmax(negative - positive))
            tip_axis = directions[direction_index]
            prominence = float(negative[direction_index] - positive[direction_index])
            ell = -(delta @ tip_axis)
            rho = np.linalg.norm(delta + ell[:, None] * tip_axis[None], axis=1)
            fit_mask = (ell > max(edge_scale, 0.15 * radius)) & (ell < 1.05 * radius)
            if fit_mask.sum() < 6:
                continue
            x, y = ell[fit_mask], rho[fit_mask]
            slope = max(float(np.dot(x, y) / max(np.dot(x, x), _EPS)), 0.0)
            intercept = float(np.median(y - slope * x))
            residual = y - (slope * x + intercept)
            for _ in range(2):
                weights = _huber_weights(residual, max(0.35 * edge_scale, 1e-4))
                slope = max(float(np.sum(weights * x * y) / max(np.sum(weights * x * x), _EPS)), 0.0)
                intercept = float(np.sum(weights * (y - slope * x)) / max(np.sum(weights), _EPS))
                residual = y - (slope * x + intercept)
            ss_res = float(np.sum(_huber_weights(residual, max(0.35 * edge_scale, 1e-4)) * residual * residual))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, _EPS)
            score = prominence * max(r2, 0.0) * min(1.0, radius / max(6.0 * edge_scale, _EPS))
            record = (score, q.copy(), _unit(tip_axis), radius, prominence, int(candidate_patches[candidate_index]), float(np.arctan(slope)))
            if prominence >= min_prominence and r2 >= 0.12 and (best is None or score > best[0]):
                best = record
        if best is None:
            continue
        cavity_tree = getattr(analysis, "cavity_tree", None)
        if cavity_tree is not None:
            try:
                hit = cavity_tree.find_nearest(tuple(best[1]))
                if _safe_float(hit[3], 1.0) < 0.0025 and np.dot(best[2], radial) < 0.15:
                    continue
            except Exception:
                pass
        records.append(best)
    records.sort(key=lambda value: value[0], reverse=True)
    edge_scale = max(edge_scale, 1e-5)
    selected = []
    for record in records:
        if any(np.linalg.norm(record[1] - prior[1]) < max(2.0 * edge_scale, 0.35 * min(record[3], prior[3])) for prior in selected):
            continue
        selected.append(record)
        if len(selected) >= max_cusps:
            break
    if not selected:
        empty = np.zeros((0, 3), dtype=np.float64)
        return TipCuspSet(empty, empty, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, np.int32), np.zeros(0))
    return TipCuspSet(
        np.asarray([value[1] for value in selected]),
        np.asarray([value[2] for value in selected]),
        np.asarray([value[3] for value in selected]),
        np.asarray([value[4] for value in selected]),
        np.asarray([value[6] for value in selected]),
        np.asarray([value[5] for value in selected], dtype=np.int32),
        np.asarray([value[0] for value in selected]),
    )


def build_intrinsic_hair_flow(analysis, *, texture=None, uv_faces=None, crease_weight=0.55, texture_weight=0.85, harmonic_weight=1.0):
    return IntrinsicHairFlow.from_analysis(analysis, texture=texture, uv_faces=uv_faces, crease_weight=crease_weight, texture_weight=texture_weight, harmonic_weight=harmonic_weight)


def _nearest_sample_distances(queries, points):
    """Distance to stored guide samples, with optional Blender spatial indexing."""
    if not len(points):
        return np.full(len(queries), np.inf)
    try:
        from mathutils.kdtree import KDTree
    except ImportError:
        result = np.full(len(queries), np.inf)
        for i in range(0, len(queries), 128):
            q = queries[i:i + 128]
            best = result[i:i + len(q)]
            for j in range(0, len(points), 1024):
                d = q[:, None] - points[None, j:j + 1024]
                best[:] = np.minimum(best, np.einsum("ijk,ijk->ij", d, d).min(axis=1))
        return np.sqrt(result)
    tree = KDTree(len(points))
    for i, point in enumerate(points):
        tree.insert(tuple(point), i)
    tree.balance()
    # Use the returned indices, then measure in float64. Even if the float32
    # tree picks a near-tie, this is an upper bound to the nearest guide sample.
    indices = np.fromiter((tree.find(tuple(q))[1] for q in queries), dtype=np.intp, count=len(queries))
    return np.linalg.norm(queries - points[indices], axis=1)


def sample_certified_flow_guides(flow, precision="STANDARD", *, length=0.45,
                                 max_guides=None, step_size=None, seed=0, meters_per_unit=None):
    """Return (rootward-to-tip polylines, diagnostics), including triangle crossings.

    The tier sets both the Poisson separation and the maximum nominal step in
    meters. When ``max_guides`` is None, tier-scaled default budgets are used
    (COARSE=220, STANDARD=750, ULTRA_FINE=2400). Separation is measured between
    seeds in the same certified branch. The uncovered radius is a conservative
    upper bound over the full certified surface. Step invariance compares paired
    arc lengths at 1 and 25 mm over the same physical travel budget,
    independently of the chosen tier.
    """
    if precision not in FLOW_PRECISION_TIERS:
        raise ValueError(f"Unknown flow precision {precision!r}")
    max_guides = FLOW_PRECISION_DEFAULT_BUDGETS[precision] if max_guides is None else int(max_guides)
    scale = float(flow._meters_per_unit if meters_per_unit is None else meters_per_unit)
    spacing_m = FLOW_PRECISION_TIERS[precision]
    h_m = spacing_m if step_size is None else float(step_size)
    length = float(length)
    if not np.isfinite([scale, h_m, length]).all() or min(scale, h_m, length) <= 0.0 or max_guides < 1:
        raise ValueError("Guide length, step size, scale and guide budget must be positive")
    tri, _, _, _, _, _, valid, _, _ = flow._reverse_data()
    face_ids = np.flatnonzero(valid)
    if not len(face_ids):
        return (), {"guide_count": 0, "max_uncovered_radius_mm": 0.0, "step_invariance_ratio": None,
                    "coverage_certified": True, "paired_step_samples": 0}
    spacing = spacing_m / scale
    rng = np.random.default_rng(seed)
    keep_tri = tri[face_ids]
    area2 = np.linalg.norm(np.cross(keep_tri[:, 1] - keep_tri[:, 0], keep_tri[:, 2] - keep_tri[:, 0]), axis=1)
    candidates = rng.choice(face_ids, max(64, 16 * max_guides), p=area2 / area2.sum())
    uv = rng.random((len(candidates), 2))
    reflected = uv.sum(axis=1) > 1.0
    uv[reflected] = 1.0 - uv[reflected]
    points = np.einsum("ij,ijk->ik", np.column_stack((1.0 - uv.sum(axis=1), uv)), tri[candidates])
    cusp_faces = np.full(len(flow.vertices), len(tri), dtype=np.intp)
    np.minimum.at(cusp_faces, flow.faces[face_ids].ravel(), np.repeat(face_ids, 3))
    cusps = np.flatnonzero(flow.tip_mask & (cusp_faces < len(tri)))
    cusps = cusps[np.argsort(-flow.distance[cusps], kind="stable")]
    offsets = tuple(np.ndindex(3, 3, 3))
    bins = {}
    guides, accepted, paired = [], [], []
    for point, face in zip(np.vstack((flow.vertices[cusps], points)), np.r_[cusp_faces[cusps], candidates]):
        key = tuple(np.floor(point / spacing).astype(np.int64))
        branch = int(flow.branch_ids[face])
        nearby = (bins.get((branch, key[0] + i - 1, key[1] + j - 1, key[2] + k - 1), ())
                  for i, j, k in offsets)
        if any(np.linalg.norm(other - point) < spacing for cell in nearby for other in cell):
            continue
        count = max(4, int(np.ceil(length / h_m)))
        _, path = flow._walk_reverse(point, count, length / (scale * count), None, "rk2", face_hint=face, record=True)
        if len(path) < 2:
            continue
        guides.append(np.asarray(path[::-1]))
        accepted.append((point, face))
        bins.setdefault((branch, *key), []).append(point)
        if len(guides) == max_guides:
            break
    for i in np.linspace(0, len(accepted) - 1, min(6, len(accepted)), dtype=int):
        point, face = accepted[i]
        arcs = []
        for target in (0.001, 0.025):
            count = max(4, int(np.ceil(length / target)))
            _, path = flow._walk_reverse(point, count, length / (scale * count), None, "rk2", face_hint=face, record=True)
            arcs.append(float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) if len(path) > 1 else 0.0)
        if max(arcs) > 0.0:
            paired.append(min(arcs) / max(arcs))
    uncovered = None
    if guides:
        centers = keep_tri.mean(axis=1)
        reach = np.linalg.norm(keep_tri - centers[:, None], axis=2).max(axis=1)
        uncovered = float((reach + _nearest_sample_distances(centers, np.concatenate(guides))).max() * scale * 1000.0)
    return tuple(guides), {"guide_count": len(guides), "max_uncovered_radius_mm": uncovered,
                           "step_invariance_ratio": min(paired) if paired else None,
                           "coverage_certified": uncovered is not None and uncovered <= spacing_m * 1000.0,
                           "paired_step_samples": len(paired)}


def _paths_from_input(value):
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=np.float64).copy(), False, None
    if hasattr(value, "positions"):
        return np.asarray(value.positions, dtype=np.float64).copy(), True, value
    paths = []
    for strip in list(value):
        if hasattr(strip, "center"):
            paths.append(np.asarray(strip.center, dtype=np.float64))
        elif hasattr(strip, "outer"):
            outer = np.asarray(strip.outer, dtype=np.float64)
            paths.append(outer[:, outer.shape[1] // 2])
    return np.asarray(paths, dtype=np.float64), False, value


def _coverage_against_cusps(paths, cusps, radius_scale=1.0):
    if not len(cusps) or len(paths) == 0:
        return np.ones(len(cusps), dtype=bool), np.full(len(cusps), -1, dtype=np.int32)
    endpoints = paths[:, -1]
    tangents = _unit(paths[:, -1] - paths[:, max(0, paths.shape[1] - 3)])
    distances = np.linalg.norm(endpoints[:, None] - cusps.points[None], axis=2)
    angles = 1.0 - np.abs(tangents @ cusps.tangents.T)
    error = distances / np.maximum(cusps.radii[None] * radius_scale, 1e-5) + 0.85 * angles
    assignment = np.argmin(error, axis=0).astype(np.int32)
    values = error[assignment, np.arange(len(cusps))]
    return values <= 1.0, assignment


def route_tip_reverse_guides(strands_or_strips, analysis, cusps, *, flow=None, layer=None, active_mask=None, join_s=0.48, steps=64, method="rk2", max_per_cusp=3, tip_depth=0.006):
    """Route uncovered tip cones with actual RK2 or RK4 reverse streamlines."""
    paths, is_strands, source = _paths_from_input(strands_or_strips)
    if paths.ndim != 3 or paths.shape[2] != 3 or len(paths) == 0 or len(cusps) == 0:
        covered = np.ones(len(cusps), dtype=bool)
        return RouteReport(paths, np.full(len(cusps), -1, dtype=np.int32), covered, covered, (), {"assigned": 0})
    if flow is None:
        flow = build_intrinsic_hair_flow(analysis)
    before, _ = _coverage_against_cusps(paths, cusps)
    positions = paths.copy()
    n_points = positions.shape[1]
    anchor_index = int(np.clip(round(join_s * (n_points - 1)), 2, n_points - 4))
    endpoint_tangent = _unit(positions[:, -1] - positions[:, max(0, n_points - 3)])
    eligible = np.ones(len(paths), dtype=bool) if active_mask is None else np.asarray(active_mask, dtype=bool).copy()
    if len(eligible) != len(paths):
        eligible = np.ones(len(paths), dtype=bool)
    if source is not None and getattr(source, "braid_bundle", None) is not None:
        eligible &= np.asarray(source.braid_bundle) < 0
    if source is not None and hasattr(source, "component"):
        eligible &= np.asarray(source.component) != -2
    available = np.flatnonzero(eligible)
    used = set()
    assignments = np.full(len(cusps), -1, dtype=np.int32)
    routes = []
    for cusp_index, (point, axis, radius) in enumerate(zip(cusps.points, cusps.tangents, cusps.radii)):
        if before[cusp_index]:
            assignments[cusp_index] = int(np.argmin(np.linalg.norm(paths[:, -1] - point[None], axis=1)))
            continue
        if not len(available):
            continue
        end_distance = np.linalg.norm(paths[available, -1] - point[None], axis=1)
        align = 1.0 - np.abs(endpoint_tangent[available] @ axis)
        order = np.argsort(end_distance / max(radius, 1e-5) + 0.35 * align)
        selected = None
        for order_index in order[:max(8, max_per_cusp * 4)]:
            candidate = int(available[order_index])
            if candidate not in used or len(used) >= len(available) - 1:
                selected = candidate
                break
        if selected is None:
            selected = int(available[order[0]])
        used.add(selected)
        assignments[cusp_index] = selected
        reverse = flow.integrate_reverse(point, length=max(0.12, float(np.linalg.norm(point - positions[selected, anchor_index]))), steps=steps, tip_axis=axis, method=method)[::-1]
        sample_index = np.linspace(0.0, 1.0, n_points - anchor_index)
        route_index = np.linspace(0.0, 1.0, len(reverse))
        branch = np.column_stack([np.interp(sample_index, route_index, reverse[:, axis_index]) for axis_index in range(3)])
        target = point - float(tip_depth) * _unit(axis)
        branch += target[None] - branch[-1][None]
        old = positions[selected, anchor_index:].copy()
        blend = _smooth5(np.linspace(0.0, 1.0, len(old)))[:, None]
        branch = (1.0 - blend) * old + blend * branch
        if layer is not None and len(layer) == len(paths):
            branch -= float(np.clip((3.0 - float(layer[selected])) * 0.0015 + tip_depth, 0.001, 0.014)) * _unit(axis)[None]
        positions[selected, anchor_index:] = branch
        routes.append(branch)
    after, _ = _coverage_against_cusps(positions, cusps)
    if is_strands and source is not None and hasattr(source, "positions"):
        source.positions[...] = positions.astype(source.positions.dtype, copy=False)
    stats = {"assigned": int(np.count_nonzero(assignments >= 0)), "covered_before": int(before.sum()), "covered_after": int(after.sum()), "cusp_count": int(len(cusps)), "join_s": float(join_s), "method": method}
    return RouteReport(positions, assignments, before, after, tuple(routes), stats)


@dataclass
class _LDIView:
    name: str
    direction: np.ndarray
    u_axis: np.ndarray
    v_axis: np.ndarray
    u0: float
    v0: float
    step: float
    size: int
    intervals: np.ndarray
    occupancy: np.ndarray
    flow: np.ndarray

    def project(self, points):
        points = np.asarray(points, dtype=np.float64)
        u, v, depth = points @ self.u_axis, points @ self.v_axis, points @ self.direction
        ix, iy = np.floor((u - self.u0) / self.step).astype(np.int32), np.floor((v - self.v0) / self.step).astype(np.int32)
        valid = (ix >= 0) & (ix < self.size) & (iy >= 0) & (iy < self.size)
        return ix, iy, depth, valid

    def lookup(self, points):
        ix, iy, depth, valid = self.project(points)
        flat = np.clip(iy * self.size + ix, 0, self.size * self.size - 1)
        intervals = self.intervals.reshape(-1, self.intervals.shape[-2], 2)[flat]
        present = valid & (intervals[..., 0] <= intervals[..., 1]).any(axis=-1)
        inside = present & ((depth[..., None] >= intervals[..., 0] - 0.004) & (depth[..., None] <= intervals[..., 1] + 0.004)).any(axis=-1)
        outer = np.where(present, intervals[..., 1].max(axis=-1), np.nan)
        flow = self.flow.reshape(-1, 3)[flat].copy()
        flow[~valid] = 0.0
        return inside, outer, flow.reshape(points.shape)


class LayeredDepthIntervalOperator:
    """Cached four-view P2 ray-slab operator with up to four depth intervals per cell."""

    def __init__(self, triangles, flow=None, *, grid_size=72):
        self.triangles = np.asarray(triangles, dtype=np.float64)
        self.flow_field = flow
        self.grid_size = int(np.clip(grid_size, 32, 128))
        self.views = self._build_views()

    @staticmethod
    def _view_specs():
        return (("front", np.array((1.0, 0.0, 0.0))), ("back", np.array((-1.0, 0.0, 0.0))), ("three_quarter", _unit(np.array((0.84, -0.76, 0.20)))), ("roof", np.array((0.0, 0.0, 1.0))))

    def _build_views(self):
        result = {}
        if len(self.triangles) == 0:
            return result
        flat = self.triangles.reshape(-1, 3)
        for name, direction in self._view_specs():
            direction = _unit(direction)
            reference = np.array((0.0, 0.0, 1.0)) if abs(direction[2]) <= 0.92 else np.array((0.0, 1.0, 0.0))
            u_axis, v_axis = _unit(np.cross(reference, direction)), _unit(np.cross(direction, _unit(np.cross(reference, direction))))
            uv = np.stack((flat @ u_axis, flat @ v_axis), axis=-1)
            lo, hi = uv.min(axis=0), uv.max(axis=0)
            step = max(float(np.ptp(uv[:, 0])), float(np.ptp(uv[:, 1])), 1e-4) / self.grid_size
            center = 0.5 * (lo + hi)
            u0, v0 = float(center[0] - 0.5 * self.grid_size * step), float(center[1] - 0.5 * self.grid_size * step)
            points, depth_values, tangent_values = self._triangle_samples()
            intervals = self._cluster_intervals(points, direction, u_axis, v_axis, u0, v0, step)
            flow = np.zeros((self.grid_size, self.grid_size, 3), dtype=np.float64)
            ix, iy = np.floor((points @ u_axis - u0) / step).astype(np.int32), np.floor((points @ v_axis - v0) / step).astype(np.int32)
            valid = (ix >= 0) & (ix < self.grid_size) & (iy >= 0) & (iy < self.grid_size)
            np.add.at(flow.reshape(-1, 3), iy[valid] * self.grid_size + ix[valid], tangent_values[valid])
            flow = _unit(flow)
            result[name] = _LDIView(name, direction, u_axis, v_axis, u0, v0, step, self.grid_size, intervals, np.any(intervals[..., 0] <= intervals[..., 1], axis=-1), flow)
        return result

    def _triangle_samples(self):
        weights = np.asarray(((1., 0., 0.), (0., 1., 0.), (0., 0., 1.), (.5, .5, 0.), (.5, 0., .5), (0., .5, .5), (.66, .17, .17), (.17, .66, .17), (.17, .17, .66)), dtype=np.float64)
        points = np.einsum("qa,fab->qfb", weights, self.triangles).reshape(-1, 3)
        normals = _unit(np.cross(self.triangles[:, 1] - self.triangles[:, 0], self.triangles[:, 2] - self.triangles[:, 0]))
        edges = self.triangles[:, (1, 2, 0)] - self.triangles[:, (0, 1, 2)]
        edge_id = np.argmax(np.linalg.norm(edges, axis=-1), axis=1)
        tangent = _unit(edges[np.arange(len(edges)), edge_id])
        tangent = _unit(tangent - np.sum(tangent * normals, axis=1, keepdims=True) * normals)
        return points, points, np.repeat(tangent, len(weights), axis=0)

    def _cluster_intervals(self, points, direction, u_axis, v_axis, u0, v0, step):
        size = self.grid_size
        result = np.full((size * size, 4, 2), (np.inf, -np.inf), dtype=np.float64)
        depth = points @ direction
        ix, iy = np.floor((points @ u_axis - u0) / step).astype(np.int32), np.floor((points @ v_axis - v0) / step).astype(np.int32)
        valid = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size) & np.isfinite(depth)
        cell, value = iy[valid] * size + ix[valid], depth[valid]
        order = np.lexsort((value, cell))
        cell, value = cell[order], value[order]
        if not len(cell):
            return result.reshape(size, size, 4, 2)
        starts, stops = np.r_[0, np.flatnonzero(cell[1:] != cell[:-1]) + 1], None
        stops = np.r_[starts[1:], len(cell)]
        gap = max(2.5 * step, 0.012)
        for start, stop in zip(starts.tolist(), stops.tolist()):
            current_cell, values = int(cell[start]), value[start:stop]
            split = np.r_[0, np.flatnonzero(np.diff(values) > gap) + 1, len(values)]
            intervals = [(values[a], values[b - 1]) for a, b in zip(split[:-1], split[1:])]
            intervals.sort(key=lambda pair: pair[1] - pair[0], reverse=True)
            for slot, pair in enumerate(intervals[:4]):
                result[current_cell, slot] = (pair[0] - 0.45 * step, pair[1] + 0.45 * step)
        return result.reshape(size, size, 4, 2)


    def evaluate(self, positions, *, spread=None, ribbon_normal=None, flow_field=None, active_mask=None, sample_stride=3):
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim != 3 or positions.shape[-1] != 3 or not self.views:
            return {"overfill": 0.0, "underfill": 0.0, "depth": 0.0, "tangent": 0.0, "score": 0.0}
        stride = max(int(sample_stride), 1)
        knot_ids = np.unique(np.r_[np.arange(0, positions.shape[1], stride), positions.shape[1] - 1])
        current = positions[:, knot_ids]
        footprints = [current]
        if spread is not None and np.shape(spread) == np.shape(positions):
            lateral = np.asarray(spread, dtype=np.float64)[:, knot_ids]
            footprints.extend((current + 0.75 * lateral, current - 0.75 * lateral))
        if ribbon_normal is not None and np.shape(ribbon_normal) == np.shape(positions):
            footprints.append(current + np.asarray(ribbon_normal, dtype=np.float64)[:, knot_ids])
        samples = np.concatenate([value.reshape(-1, 3) for value in footprints], axis=0)
        active = np.ones(len(positions), dtype=bool) if active_mask is None else np.asarray(active_mask, dtype=bool)
        weights = {"front": 1.35, "back": 0.7, "three_quarter": 1.0, "roof": 0.7}
        overfill = underfill = depth_error = tangent_error = total_weight = 0.0
        for name, view in self.views.items():
            inside, surface, _ = view.lookup(samples)
            ix, iy, _, valid = view.project(samples)
            cell = np.clip(iy * view.size + ix, 0, view.size * view.size - 1)
            occupied = np.zeros(view.size * view.size, dtype=bool)
            np.logical_or.at(occupied, cell[valid], True)
            occupied = occupied.reshape(view.size, view.size)
            local_weight = weights.get(name, 1.0)
            overfill += local_weight * float((occupied & ~view.occupancy).mean())
            underfill += local_weight * float((view.occupancy & ~occupied).mean())
            center_inside, center_surface, _ = view.lookup(current)
            center_depth = current @ view.direction
            depth_values = np.maximum(center_depth - center_surface - 0.004, 0.0)
            depth_values[~np.isfinite(depth_values)] = 0.0
            if active.any():
                depth_error += local_weight * float(depth_values[active].mean())
            if flow_field is not None:
                tangents = _unit(np.gradient(current, axis=1))
                gt_flow, _, _ = flow_field.sample(current.reshape(-1, 3))
                gt_flow = gt_flow.reshape(current.shape)
                tangent_2d = _unit(np.stack((tangents @ view.u_axis, tangents @ view.v_axis), axis=-1))
                gt_2d = _unit(np.stack((gt_flow @ view.u_axis, gt_flow @ view.v_axis), axis=-1))
                angle = np.arccos(np.clip(np.abs(np.sum(tangent_2d * gt_2d, axis=-1)), 0.0, 1.0))
                good = center_inside & active[:, None] & np.isfinite(angle)
                if good.any():
                    tangent_error += local_weight * float(angle[good].mean())
            total_weight += local_weight
        total_weight = max(total_weight, _EPS)
        overfill, underfill = overfill / total_weight, underfill / total_weight
        depth_error, tangent_error = depth_error / total_weight, tangent_error / total_weight
        score = 1.4 * overfill + 1.25 * underfill + 0.8 * depth_error + 0.45 * tangent_error
        return {"overfill": overfill, "underfill": underfill, "depth": depth_error, "tangent": tangent_error, "score": score}


def _active_region(positions, component, braid, tier):
    mid = positions[:, positions.shape[1] // 2]
    x, y, z = mid.T
    active = (x > -0.10) & (z > -0.82) & (z < 0.38) & (np.abs(y) < 0.56)
    if component is not None:
        active &= np.asarray(component) != -2
    if braid is not None:
        active &= np.asarray(braid) < 0
    if tier is not None:
        active |= np.asarray(tier) == 2
    return active


def _carve_overfill(positions, view, active, *, start_s=0.40):
    result = positions.copy()
    n, count = result.shape[:2]
    start = int(np.clip(round(start_s * (count - 1)), 2, count - 3))
    inside, surface, _ = view.lookup(result.reshape(-1, 3))
    inside, surface = inside.reshape(n, count), surface.reshape(n, count)
    depth = result @ view.direction
    over = (~inside) | (depth > surface + 0.004)
    run = over[:, start:-1] & over[:, start + 1:]
    has = run.any(axis=1)
    first = np.argmax(run, axis=1) + start + 1
    changed = np.zeros(n, dtype=bool)
    tangent = _unit(result[:, max(0, start - 1)] - result[:, max(0, start - 3)])
    for strand in np.flatnonzero(active & has).tolist():
        cut = int(first[strand])
        anchor = result[strand, cut - 1].copy()
        u = np.linspace(0.0, 1.0, count - cut)
        length = min(0.008, 0.30 * float(np.linalg.norm(result[strand, -1] - anchor)))
        result[strand, cut:] = anchor[None] + (u - 0.5 * u * u)[:, None] * length * tangent[strand][None]
        changed[strand] = True
    return result, changed


def _flow_unpinch(positions, flow, active, *, start_s=0.42):
    result = positions.copy()
    n, count = result.shape[:2]
    start = int(np.clip(round(start_s * (count - 1)), 2, count - 3))
    current_steps = np.diff(result, axis=1)
    lengths = np.linalg.norm(current_steps, axis=-1)
    current_tangent = _unit(current_steps)
    target = flow.sample(result.reshape(-1, 3))[0].reshape(result.shape)
    target = _unit(target[:, :-1])
    target *= np.where(np.sum(target * current_tangent, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    mismatch = np.arccos(np.clip(np.abs(np.sum(target * current_tangent, axis=-1)), 0.0, 1.0))
    gain = 0.18 * _smooth5(np.clip(mismatch / 0.75, 0.0, 1.0)) * _smooth5(np.linspace(0.0, 1.0, count - 1))[None]
    gain[:, :start] = 0.0
    gain *= active[:, None]
    new_steps = _unit((1.0 - gain[..., None]) * current_tangent + gain[..., None] * target) * lengths[..., None]
    for knot in range(start + 1, count):
        result[:, knot] = result[:, knot - 1] + new_steps[:, knot - 1]
    displacement = result - positions
    magnitude = np.linalg.norm(displacement, axis=-1).max(axis=1)
    return positions + displacement * np.minimum(1.0, 0.032 / np.maximum(magnitude, _EPS))[:, None, None]


def _tip_coverage(paths, cusps):
    covered, assignment = _coverage_against_cusps(paths, cusps)
    return (float(covered.mean()) if len(covered) else 1.0), assignment


def refine_multiview_ldi_residual(p_world, analysis, *, cusps=None, flow=None, component=None, braid=None, tier=None, spread=None, ribbon_normal=None, texture=None, uv_faces=None, max_iterations=3, grid_size=72, sample_stride=3):
    """Run a deterministic 2-4 pass P2 LDI solve with monotonic regional gates."""
    original_world = np.asarray(p_world)
    positions_world = np.asarray(p_world, dtype=np.float64)
    scale = _safe_float(getattr(getattr(analysis, "frame", None), "scale_to_canon", 1.0), 1.0)
    positions = positions_world / max(scale, _EPS)
    spread_canonical = None if spread is None else np.asarray(spread, dtype=np.float64) / max(scale, _EPS)
    ribbon_normal_canonical = None if ribbon_normal is None else np.asarray(ribbon_normal, dtype=np.float64) / max(scale, _EPS)
    if flow is None:
        flow = build_intrinsic_hair_flow(analysis, texture=texture, uv_faces=uv_faces)
    if cusps is None:
        cusps = detect_sculpted_tip_cusps(analysis, texture=texture, uv_faces=uv_faces)
    vertices, faces, _ = _collect_patch_geometry(analysis)
    triangle_points = vertices[faces] if len(faces) else np.zeros((0, 3, 3), dtype=np.float64)
    operator = LayeredDepthIntervalOperator(triangle_points, flow, grid_size=grid_size)
    active = _active_region(positions, component, braid, tier)
    before = operator.evaluate(positions, spread=spread_canonical, ribbon_normal=ribbon_normal_canonical, flow_field=flow, active_mask=active, sample_stride=sample_stride)
    coverage_before, _ = _tip_coverage(positions, cusps)
    current = positions.copy()
    accepted = False
    changed = np.zeros(len(current), dtype=bool)
    route_report = None
    iterations_done = 0
    for iteration in range(max(2, min(int(max_iterations), 4))):
        iterations_done = iteration + 1
        proposal, carved = _carve_overfill(current, operator.views["front"], active) if "front" in operator.views else (current.copy(), np.zeros(len(current), dtype=bool))
        proposal = _flow_unpinch(proposal, flow, active)
        if len(cusps):
            route_report = route_tip_reverse_guides(proposal, analysis, cusps, flow=flow, active_mask=active, steps=40)
            proposal = route_report.positions
        proposal_metrics = operator.evaluate(proposal, spread=spread_canonical, ribbon_normal=ribbon_normal_canonical, flow_field=flow, active_mask=active, sample_stride=sample_stride)
        current_metrics = operator.evaluate(current, spread=spread_canonical, ribbon_normal=ribbon_normal_canonical, flow_field=flow, active_mask=active, sample_stride=sample_stride)
        coverage_current, _ = _tip_coverage(current, cusps)
        coverage_proposal, _ = _tip_coverage(proposal, cusps)
        active_before = operator.evaluate(current[active], flow_field=flow, sample_stride=sample_stride) if active.any() else current_metrics
        active_after = operator.evaluate(proposal[active], flow_field=flow, sample_stride=sample_stride) if active.any() else proposal_metrics
        if proposal_metrics["score"] < current_metrics["score"] - 1e-7 and active_after["score"] <= active_before["score"] + 1e-8 and coverage_proposal + 1e-8 >= coverage_current:
            changed |= np.any(np.abs(proposal - current) > 1e-8, axis=(1, 2))
            current = proposal
            accepted = True
        else:
            break
    after = operator.evaluate(current, spread=spread_canonical, ribbon_normal=ribbon_normal_canonical, flow_field=flow, active_mask=active, sample_stride=sample_stride)
    coverage_after, _ = _tip_coverage(current, cusps)
    output = (current * scale).astype(original_world.dtype, copy=False)
    diagnostics = {"active_strands": int(active.sum()), "changed_strands": int(changed.sum()), "operator_views": tuple(operator.views), "flow_faces": int(len(flow.faces)), "tip_assignments": int(route_report.stats["assigned"] if route_report is not None else 0)}
    return RefinementReport(output, before, after, coverage_before, coverage_after, len(cusps), iterations_done, accepted, int(changed.sum()), route_report, diagnostics)


__all__ = ["FLOW_PRECISION_TIERS", "sample_certified_flow_guides", "IntrinsicHairFlow", "LayeredDepthIntervalOperator", "RefinementReport", "RouteReport", "TipCuspSet", "build_intrinsic_hair_flow", "detect_sculpted_tip_cusps", "extract_structure_tensor_tangents", "refine_multiview_ldi_residual", "route_tip_reverse_guides"]
