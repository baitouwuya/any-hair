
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
    normals = cross / np.maximum(area2[:, None], _EPS)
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
    """Extract 3D UV-seam-free BaseColor streak tangents from guide_color_sampler."""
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
    if not np.isfinite(luma).all() or float(np.ptp(luma)) < 1e-4:
        return None, None
    # Surface gradient of luminance on each triangle: grad_S(L) = (n x e_i * L_i) / (2A)
    tri = vertices[faces]
    lf = luma[faces]
    e0 = tri[:, 2] - tri[:, 1]
    e1 = tri[:, 0] - tri[:, 2]
    e2 = tri[:, 1] - tri[:, 0]
    grad = (
        np.cross(normals, e0) * lf[:, 0:1]
        + np.cross(normals, e1) * lf[:, 1:2]
        + np.cross(normals, e2) * lf[:, 2:3]
    ) / np.maximum(2.0 * areas[:, None], _EPS)
    g_mag = np.linalg.norm(grad, axis=1)
    # Hair streak runs perpendicular to intensity gradient inside the triangle plane
    streak = _unit(np.cross(normals, grad))
    p90 = float(np.quantile(g_mag, 0.90)) if len(g_mag) else 1.0
    coherence = np.clip(g_mag / max(p90, 1e-4), 0.0, 1.0)
    coherence[g_mag < 1e-5] = 0.0
    return streak, coherence


class IntrinsicHairFlow:
    """Piecewise intrinsic tangent flow over canonical P2 patch geometry."""

    def __init__(self, vertices, faces, centers, normals, flow, potential, neighbors, *, face_patch_ids=None, bvh=None, face_centers=None):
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

    @classmethod
    def from_analysis(cls, analysis, *, texture=None, uv_faces=None, crease_weight=0.70, texture_weight=0.55, harmonic_weight=1.05):
        vertices, faces, patch_ids = _collect_patch_geometry(analysis)
        if len(faces) == 0:
            return cls(vertices, faces, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), ())
        triangles, centers, normals, areas = _face_geometry(vertices, faces)
        fa, fb, shared_edges = _edge_pairs(faces)
        neighbor_lists = [[] for _ in range(len(faces))]
        edge_q = np.zeros((len(faces), 3, 3), dtype=np.float64)
        edge_flow = np.zeros((len(faces), 3), dtype=np.float64)
        identity = np.eye(3, dtype=np.float64)
        if len(fa):
            edge_vec = _unit(vertices[shared_edges[:, 1]] - vertices[shared_edges[:, 0]])
            angle = np.arccos(np.clip(np.sum(normals[fa] * normals[fb], axis=1), -1.0, 1.0))
            weight = np.maximum(angle, 0.08) * np.sqrt(np.maximum(areas[fa] * areas[fb], _EPS))
            for i, j in zip(fa.tolist(), fb.tolist()):
                neighbor_lists[i].append(j)
                neighbor_lists[j].append(i)
            q_edge = 2.0 * edge_vec[:, :, None] * edge_vec[:, None, :] - identity
            np.add.at(edge_q, fa, weight[:, None, None] * q_edge)
            np.add.at(edge_q, fb, weight[:, None, None] * q_edge)
            np.add.at(edge_flow, fa, weight[:, None] * edge_vec)
            np.add.at(edge_flow, fb, weight[:, None] * edge_vec)
        neighbors = tuple(np.asarray(values, dtype=np.int32) for values in neighbor_lists)
        potential = _harmonic_face_potential(centers, neighbors)
        harmonic = _face_potential_gradient(centers, normals, neighbors, potential)
        harmonic_q = 2.0 * harmonic[:, :, None] * harmonic[:, None, :] - identity
        crease = _unit(edge_flow)
        crease_q = 2.0 * crease[:, :, None] * crease[:, None, :] - identity
        crease_q[~np.isfinite(crease_q)] = 0.0
        q_total = harmonic_weight * harmonic_q + crease_weight * crease_q
        if texture is not None and uv_faces is not None:
            texture_flow, coherence = extract_structure_tensor_tangents(texture, uv_faces, triangles)
            texture_q = 2.0 * texture_flow[:, :, None] * texture_flow[:, None, :] - identity
            q_total += texture_weight * coherence[:, None, None] * texture_q
        else:
            surf_flow, surf_coh = _extract_surface_color_tangents(analysis, vertices, faces, normals, areas)
            if surf_flow is not None:
                texture_q = 2.0 * surf_flow[:, :, None] * surf_flow[:, None, :] - identity
                q_total += texture_weight * surf_coh[:, None, None] * texture_q
        q_total += 0.25 * identity[None]
        _, vectors = np.linalg.eigh(q_total)
        flow = _unit(vectors[:, :, -1] - np.sum(vectors[:, :, -1] * normals, axis=1, keepdims=True) * normals)
        sign = np.sum(flow * harmonic, axis=1) < 0.0
        flow[sign] *= -1.0
        bad = np.linalg.norm(flow, axis=1) < 0.1
        flow[bad] = harmonic[bad]
        # 14 passes of smooth normal-consistent face-neighbor tangent diffusion so
        # high-frequency BaseColor/triangle micro-noise vanishes and adjacent strands
        # curve coherently together as silky, low-curvature hair ribbons.
        if len(fa):
            same_sheet = np.sum(normals[fa] * normals[fb], axis=1) > 0.60
            ga, gb = fa[same_sheet], fb[same_sheet]
            for _ in range(14):
                acc = flow.copy()
                cnt = np.ones(len(flow), dtype=np.float64)
                aligned_b = flow[gb] * np.where(np.sum(flow[ga] * flow[gb], axis=1, keepdims=True) < 0.0, -1.0, 1.0)
                aligned_a = flow[ga] * np.where(np.sum(flow[ga] * flow[gb], axis=1, keepdims=True) < 0.0, -1.0, 1.0)
                np.add.at(acc, ga, 0.72 * aligned_b)
                np.add.at(acc, gb, 0.72 * aligned_a)
                np.add.at(cnt, ga, 0.72)
                np.add.at(cnt, gb, 0.72)
                sm = acc / cnt[:, None]
                sm = sm - np.sum(sm * normals, axis=1, keepdims=True) * normals
                sm = _unit(sm)
                flip = np.sum(sm * harmonic, axis=1) < 0.0
                sm[flip] *= -1.0
                flow = sm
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
        return cls(vertices, faces, centers, normals, flow, potential, neighbors, face_patch_ids=patch_ids, bvh=bvh, face_centers=face_centers)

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

    def _project(self, point):
        if self.bvh is not None:
            try:
                hit = self.bvh.find_nearest(tuple(np.asarray(point, dtype=float)))
                if hit[0] is not None:
                    return np.asarray(hit[0], dtype=np.float64)
            except Exception:
                pass
        face = self._nearest_face(point)
        return np.asarray(point, dtype=np.float64) if face < 0 else _closest_point_triangle(np.asarray(point, dtype=float), self.vertices[self.faces[face]])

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

    def integrate_reverse(self, start, *, length=0.45, steps=64, step_size=None, tip_axis=None, method="rk2"):
        point = self._project(np.asarray(start, dtype=np.float64))
        count = max(int(steps), 4)
        h = float(length) / count if step_size is None else float(step_size)
        result = np.empty((count + 1, 3), dtype=np.float64)
        result[0] = point
        axis = None if tip_axis is None else _unit(np.asarray(tip_axis, dtype=float))

        def direction(x, amount):
            tangent = self.sample(x[None])[0][0]
            if np.linalg.norm(tangent) < 0.1:
                tangent = _unit(np.asarray(x, dtype=float) - self.centers.mean(axis=0)) if len(self.centers) else np.array((0., 0., 1.))
            reverse = -tangent
            if axis is not None and amount < 0.16:
                blend = 1.0 - float(_smooth5(np.array(amount / 0.16)))
                reverse = _unit((1.0 - blend) * reverse - blend * axis)
            normal = self.sample(x[None])[1][0]
            reverse = reverse - np.dot(reverse, normal) * normal
            return _unit(reverse)

        for index in range(count):
            current = result[index]
            travelled = index * h
            k1 = direction(current, travelled)
            if method.lower() == "rk4":
                k2 = direction(self._project(current + 0.5 * h * k1), travelled + 0.5 * h)
                k3 = direction(self._project(current + 0.5 * h * k2), travelled + 0.5 * h)
                k4 = direction(self._project(current + h * k3), travelled + h)
                delta = h * _unit(k1 + 2.0 * k2 + 2.0 * k3 + k4)
            else:
                midpoint = self._project(current + 0.5 * h * k1)
                delta = h * direction(midpoint, travelled + 0.5 * h)
            result[index + 1] = self._project(current + delta)
        return result


def _closest_point_triangle(point, triangle):
    a, b, c = triangle
    ab, ac, ap = b - a, c - a, point - a
    d1, d2 = np.dot(ab, ap), np.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a.copy()
    bp = point - b
    d3, d4 = np.dot(ab, bp), np.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b.copy()
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + (d1 / max(d1 - d3, _EPS)) * ab
    cp = point - c
    d5, d6 = np.dot(ab, cp), np.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c.copy()
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + (d2 / max(d2 - d6, _EPS)) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        return b + ((d4 - d3) / max((d4 - d3) + (d5 - d6), _EPS)) * (c - b)
    denom = max(va + vb + vc, _EPS)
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


__all__ = ["IntrinsicHairFlow", "LayeredDepthIntervalOperator", "RefinementReport", "RouteReport", "TipCuspSet", "build_intrinsic_hair_flow", "detect_sculpted_tip_cusps", "extract_structure_tensor_tangents", "refine_multiview_ldi_residual", "route_tip_reverse_guides"]
