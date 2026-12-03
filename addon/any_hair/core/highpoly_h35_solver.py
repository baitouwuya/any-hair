"""Topology-constrained H35 guide tracing on NumPy triangle meshes (Z up, meters).

Dense geometry stays in compact arrays. Local frames are built only along
traces. Mesh snapshots require neither Blender datablocks nor SciPy.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .tip_reverse_ldf import (_BARY_TOL, _barycentric_gradient, _closest_point_triangle,
                             _edge_time, _nearest_sample_distances, _triangle_twins, _unit)

_TILE = 131_072
_CARDINALS = {"+X": (1., 0., 0.), "-X": (-1., 0., 0.), "+Y": (0., 1., 0.), "-Y": (0., -1., 0.)}
_LATERAL_COS_42 = float(np.cos(np.deg2rad(42.0)))
_MAX_CHILD_DETACHMENT_M = 0.0015


def _smoothstep01(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _project_unit_tangent(vector, normal):
    vector = np.asarray(vector, dtype=np.float64)
    normal = _unit(np.asarray(normal, dtype=np.float64))
    projected = vector - np.sum(vector * normal, axis=-1, keepdims=True) * normal
    length = np.linalg.norm(projected, axis=-1, keepdims=True)
    return projected / np.maximum(length, 1e-12)


def _coherent_directed_face_field(vertices, triangles, twins, normals, field, *, valid=None, iterations=2):
    """Bilateral directed edge kernel for a tangent vector field.

    Neighbor vectors are projected into the receiving face tangent plane. A
    neighbor contributes only when both sheet normals and directed tangents
    agree. Opposing sheets therefore receive zero weight and are never sign
    flipped into one another.
    """
    raw = np.asarray(field, dtype=np.float64).copy()
    normals = _unit(np.asarray(normals, dtype=np.float64))
    if raw.shape != normals.shape or raw.shape != (len(triangles), 3):
        raise ValueError("field and normals must have shape (face_count, 3)")
    active = np.ones(len(triangles), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if active.shape != (len(triangles),):
        raise ValueError("valid must be indexed by face")
    raw = _project_unit_tangent(raw, normals)
    raw[~active] = 0.0
    face_ids = np.repeat(np.arange(len(triangles), dtype=np.int32), 3)
    corners = np.tile(np.arange(3, dtype=np.int32), len(triangles))
    neighbors = np.asarray(twins, dtype=np.int32).ravel()
    pair = (neighbors >= 0) & (face_ids < neighbors) & active[face_ids] & active[np.maximum(neighbors, 0)]
    left = face_ids[pair]
    right = neighbors[pair]
    corner = corners[pair]
    if len(left):
        edge_a = triangles[left, (corner + 1) % 3]
        edge_b = triangles[left, (corner + 2) % 3]
        edge_length = np.linalg.norm(vertices[edge_a] - vertices[edge_b], axis=1)
        positive_edges = edge_length[edge_length > 1e-12]
        edge_scale = float(np.median(positive_edges)) if len(positive_edges) else 1.0
    else:
        edge_length = np.empty(0, dtype=np.float64)
        edge_scale = 1.0
    for _ in range(max(0, int(iterations))):
        if not len(left):
            break
        normal_dot = np.sum(normals[left] * normals[right], axis=1)
        tangent_dot = np.sum(raw[left] * raw[right], axis=1)
        weight = ((edge_scale / np.maximum(edge_length, 1e-12))
                  * np.maximum(normal_dot, 0.0) ** 4
                  * np.maximum(tangent_dot, 0.0) ** 2)
        left_to_right = raw[right] - np.sum(raw[right] * normals[left], axis=1, keepdims=True) * normals[left]
        right_to_left = raw[left] - np.sum(raw[left] * normals[right], axis=1, keepdims=True) * normals[right]
        left_to_right = _unit(left_to_right)
        right_to_left = _unit(right_to_left)
        finite = np.isfinite(weight) & (weight > 1e-12)
        accumulated = raw.copy()
        total = active.astype(np.float64)
        np.add.at(accumulated, left[finite], 0.35 * weight[finite, None] * left_to_right[finite])
        np.add.at(accumulated, right[finite], 0.35 * weight[finite, None] * right_to_left[finite])
        np.add.at(total, left[finite], 0.35 * weight[finite])
        np.add.at(total, right[finite], 0.35 * weight[finite])
        candidate = accumulated / np.maximum(total[:, None], 1e-12)
        candidate = _project_unit_tangent(candidate, normals)
        # Keep the original directed branch when a mixed neighborhood would
        # turn more than 90 degrees. This is a rejection, never a sign flip.
        branch = np.sum(candidate * raw, axis=1) >= 0.0
        raw[branch & active] = candidate[branch & active]
        raw[active & ~branch] = raw[active & ~branch]
    return raw


def _raw_curvature_axis(triangle, face_normal, vertex_normals):
    """Estimate the least-changing normal-variation axis in the face plane."""
    x = _unit(triangle[1] - triangle[0])
    y = _unit(np.cross(face_normal, x))
    grad_bary, _, _ = _barycentric_gradient(triangle[1] - triangle[0], triangle[2] - triangle[0])
    jacobian = (vertex_normals - vertex_normals[0]).T @ grad_bary @ np.column_stack((x, y))
    values, vectors = np.linalg.eigh(jacobian.T @ jacobian)
    anisotropy = float(np.clip((values[1] - values[0]) / max(values[1], 1e-12), 0.0, 1.0))
    return anisotropy * (vectors[0, 0] * x + vectors[1, 0] * y)


@dataclass(frozen=True)
class HighpolyH35Result:
    """Rootward-to-distal control polylines and optional point-domain RGB(A)."""

    guides: tuple[np.ndarray, ...]
    source_color: tuple[np.ndarray, ...] | None
    exterior_faces: np.ndarray
    front_axis: np.ndarray
    diagnostics: dict
    guide_normals: tuple[np.ndarray, ...] | None = None


def sample_point_basecolor(basecolor, uv_faces, face_indices, barycentric, *, origin="TOP_LEFT", wrap="REPEAT"):
    """Sample RGB(A) at every control, using the UV corners of its supporting face.

    Float images retain their supplied color space. Unsigned integer pixels
    are normalized. Use BOTTOM_LEFT for Blender image pixel buffers.
    """
    image = np.asarray(basecolor)
    faces = np.asarray(face_indices)
    weights = np.asarray(barycentric, dtype=np.float64)
    texcoords = np.asarray(uv_faces)
    if image.ndim != 3 or image.shape[2] not in (3, 4) or min(image.shape[:2]) == 0:
        raise ValueError("basecolor must have shape (height, width, 3 or 4)")
    if image.dtype.kind not in "fu":
        raise ValueError("BaseColor pixels must be floating point or unsigned integer")
    if (texcoords.ndim != 3 or texcoords.shape[1:] != (3, 2) or faces.dtype.kind not in "iu"
            or np.any(faces < 0) or np.any(faces >= len(texcoords)) or weights.shape != (*faces.shape, 3)
            or not np.isfinite(weights).all() or np.any(weights < -_BARY_TOL)
            or not np.allclose(weights.sum(axis=-1), 1.0, rtol=0.0, atol=1e-8)):
        raise ValueError("Expected valid face indices and normalized barycentric weights per point")
    uv = np.einsum("...i,...ij->...j", weights, texcoords[faces])
    if not np.isfinite(uv).all() or origin not in {"TOP_LEFT", "BOTTOM_LEFT"} or wrap not in {"REPEAT", "CLAMP"}:
        raise ValueError("Expected finite UVs and a valid image origin/wrap mode")
    uv = np.mod(uv, 1.0) if wrap == "REPEAT" else np.clip(uv, 0.0, 1.0)
    if origin == "TOP_LEFT":
        uv[..., 1] = 1.0 - uv[..., 1]
    h, w = image.shape[:2]
    pixel = uv * (w, h) - 0.5
    base = np.floor(pixel)
    x0, y0 = np.moveaxis(base.astype(np.intp), -1, 0)
    fx, fy = np.moveaxis(pixel - base, -1, 0)[..., None]
    if wrap == "REPEAT":
        x1, y1 = (x0 + 1) % w, (y0 + 1) % h
        x0, y0 = x0 % w, y0 % h
    else:
        x1, y1 = np.clip(x0 + 1, 0, w - 1), np.clip(y0 + 1, 0, h - 1)
        x0, y0 = np.clip(x0, 0, w - 1), np.clip(y0, 0, h - 1)
    color = ((1.0 - fy) * ((1.0 - fx) * image[y0, x0] + fx * image[y0, x1])
             + fy * ((1.0 - fx) * image[y1, x0] + fx * image[y1, x1]))
    if image.dtype.kind == "u":
        color /= np.iinfo(image.dtype).max
    return color.astype(np.float32)


def _arc_length(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def taubin_fair_curve(points, *, lambda_=0.42, mu=-0.43, iterations=4, length_tolerance=0.005):
    """Endpoint-fixed two-pass Taubin fairing with a relative arc-length bound.

    Both signs matter. The length guard is separate from the spectral filter
    since an open polyline has no enclosed volume.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected a finite (points, 3) polyline")
    if not (0.0 < lambda_ < 1.0 and -1.0 < mu < -lambda_ and iterations >= 0 and 0.0 <= length_tolerance < 1.0):
        raise ValueError("Expected Taubin 0 < lambda < -mu < 1 and a valid length tolerance")
    if abs((1.0 - 2.0 * lambda_) * (1.0 - 2.0 * mu)) >= 1.0:
        raise ValueError("Taubin coefficients must attenuate the highest Laplacian frequency")
    result = points.copy()
    length = _arc_length(points)
    for _ in range(iterations):
        for weight in (lambda_, mu):
            result[1:-1] += weight * (0.5 * (result[:-2] + result[2:]) - result[1:-1])
    displacement = result - points
    for scale in 0.5 ** np.arange(12):
        candidate = points + scale * displacement
        if abs(_arc_length(candidate) - length) <= length_tolerance * length:
            return candidate
    return points.copy()  # The exact input satisfies a constraint an edit cannot.


def _axis_ray_hits(vertices, triangles, center, radius, axis):
    """Nearest hits in both directions of each of the parallel cardinal rays."""
    across = 1 - axis
    offsets = radius * np.array([(u, z) for u in (-0.56, -0.28, 0.0, 0.28, 0.56)
                                 for z in (-0.67, -0.43, -0.20, 0.03)])
    hits = np.full((2, len(offsets)), np.inf)
    bottom, top = offsets.min(axis=0), offsets.max(axis=0)
    for begin in range(0, len(triangles), _TILE):
        tri = vertices[triangles[begin:begin + _TILE]] - center
        flat = tri[..., [across, 2]]
        lo, hi = flat.min(axis=1), flat.max(axis=1)
        mask = np.all((lo <= top) & (hi >= bottom), axis=1)
        lo, hi, flat, depth = lo[mask], hi[mask], flat[mask], tri[mask, :, axis]
        for i, offset in enumerate(offsets):
            candidates = np.all((lo <= offset) & (hi >= offset), axis=1)
            a, b, c = np.moveaxis(flat[candidates], 1, 0)
            u, v, w = b - a, c - a, offset - a
            denominator = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            nonparallel = np.abs(denominator) > np.finfo(float).eps * np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            denominator = np.where(nonparallel, denominator, 1.0)
            p = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / denominator
            q = (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / denominator
            inside = nonparallel & (p >= -_BARY_TOL) & (q >= -_BARY_TOL) & (p + q <= 1.0 + _BARY_TOL)
            z = np.einsum("ij,ij->i", np.column_stack((1.0 - p - q, p, q))[inside], depth[candidates][inside])
            hits[0, i] = min(hits[0, i], np.min(z[z > 1e-9], initial=np.inf))
            hits[1, i] = min(hits[1, i], np.min(-z[z < -1e-9], initial=np.inf))
    return hits


def _front(vertices, triangles, center, radius, front_axis):
    if front_axis is not None:
        if isinstance(front_axis, str):
            if front_axis not in _CARDINALS:
                raise ValueError("front_axis must be a cardinal name or horizontal direction")
            front_axis = _CARDINALS[front_axis]
        axis = np.asarray(front_axis, dtype=np.float64)
        if axis.shape != (3,) or not np.isfinite(axis).all() or abs(axis[2]) > 1e-9 or np.linalg.norm(axis) < 1e-8:
            raise ValueError("front_axis must be a finite horizontal direction")
        return _unit(axis), {}, None, True
    scores = {}
    for index, names in enumerate((("+X", "-X"), ("+Y", "-Y"))):
        for name, hits in zip(names, _axis_ray_hits(vertices, triangles, center, radius, index)):
            escape = ~np.isfinite(hits)
            scores[name] = float(np.mean(escape + (0.20 * ~escape) * np.clip(hits / (2.0 * radius), 0.0, 1.0)))
    best, second = sorted(scores, key=scores.get, reverse=True)[:2]
    margin = scores[best] - scores[second]
    return np.asarray(_CARDINALS[best]), scores, margin, margin >= 0.06


def _exterior(vertices, triangles, center, radius, front, front_confident, excluded,
              *, uv_faces=None, basecolor=None, image_origin="TOP_LEFT", uv_wrap="REPEAT"):
    centers = np.empty((len(triangles), 3), dtype=np.float64)
    normals = np.empty((len(triangles), 3), dtype=np.float32)
    areas = np.empty(len(triangles), dtype=np.float64)
    for begin in range(0, len(triangles), _TILE):
        tile = slice(begin, begin + _TILE)
        tri = vertices[triangles[tile]]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area2 = np.linalg.norm(cross, axis=1)
        centers[tile] = tri.mean(axis=1)
        normals[tile] = cross / np.where(area2 > 0.0, area2, 1.0)[:, None]
        areas[tile] = 0.5 * area2
    offset = (centers - center) / radius
    z = offset[:, 2]
    radial = np.linalg.norm(offset[:, :2], axis=1)
    normal_radial = np.einsum("ij,ij->i", normals[:, :2], offset[:, :2])
    outward = np.einsum("ij,ij->i", normals, offset)
    # Keep cavity strictly inside the inner cranial hollow (never carve outer side/temple/back hair locks!)
    cavity = (
        (radial < 0.66) & (z > -1.05) & (z < 0.78)
        & ((outward < -0.32) | ((radial > 0.14) & (normal_radial < -0.40 * radial)))
    )
    plug = np.zeros(len(triangles), dtype=bool)
    lip_depth = None
    if front_confident:
        anterior = offset @ front
        lateral = np.abs(offset @ np.array((-front[1], front[0], 0.0)))
        facing = normals @ front
        brow = (lateral < 0.72) & (z > 0.14) & (z < 0.95) & (anterior > 0.35) & (facing > 0.15) & (areas > 0.0)
        if brow.any():
            depths = anterior[brow]
            order = np.argsort(depths)
            mass = np.cumsum(areas[brow][order])
            lip_depth = float(depths[order[np.searchsorted(mass, 0.80 * mass[-1])]])
            # Strictly central recessed face-plug behind the front bang arch (lateral < 0.42, z < 0.12);
            # NEVER carve outer temples, side-crown dome, or posterior back-hair curtains!
            plug = (
                (lateral < 0.42) & (z > -0.95) & (z < 0.12)
                & (anterior > 0.04) & (anterior < lip_depth - 0.24)
                & (facing > 0.35)
            )
            # Exclude matte-black / dark-neutral inner mannequin face socket strictly inside central face oval
            if basecolor is not None and uv_faces is not None:
                oval_idx = np.flatnonzero(
                    (lateral < 0.52) & (z > -1.05) & (z < 0.28)
                    & (anterior > -0.22) & (anterior < lip_depth - 0.06) & (areas > 0.0)
                )
                if len(oval_idx):
                    bary_c = np.full((len(oval_idx), 3), 1.0 / 3.0, dtype=np.float64)
                    rgb_c = sample_point_basecolor(
                        basecolor, uv_faces, oval_idx, bary_c, origin=image_origin, wrap=uv_wrap
                    )[:, :3]
                    luma_c = 0.2126 * rgb_c[:, 0] + 0.7152 * rgb_c[:, 1] + 0.0722 * rgb_c[:, 2]
                    sat_c = rgb_c.max(axis=1) - rgb_c.min(axis=1)
                    plug[oval_idx[(luma_c < 0.065) & (sat_c < 0.055)]] = True
    active = (areas > 0.0) & ~(cavity | plug | excluded)
    return active, centers, normals, areas, {"cavity_faces": int(cavity.sum()), "face_plug_faces": int(plug.sum()),
                                             "front_lip_depth_skull_radii": lip_depth}


def _edge_graph(vertices, packed):
    a = (packed >> 32).astype(np.int32)
    b = (packed & np.uint64(0xffffffff)).astype(np.int32)
    sources = np.r_[a, b]
    targets = np.r_[b, a]
    order = np.argsort(sources)
    degree = np.bincount(sources, minlength=len(vertices))
    offsets = np.r_[0, np.cumsum(degree)]
    lengths = np.empty(len(sources), dtype=np.float64)
    for i in range(0, len(order), _TILE):
        tile = order[i:i + _TILE]
        lengths[i:i + len(tile)] = np.linalg.norm(vertices[sources[tile]] - vertices[targets[tile]], axis=1)
    return a, b, offsets, targets[order], lengths


def _proximal_roots(vertices, a, b, active, crown):
    parent = np.arange(len(vertices), dtype=np.int32)
    while True:
        changed = False
        for i in range(0, len(a), _TILE):
            x, y = parent[a[i:i + _TILE]], parent[b[i:i + _TILE]]
            if np.any(x != y):
                changed = True
                np.minimum.at(parent, np.maximum(x, y), np.minimum(x, y))
        if not changed:
            break
        while True:
            compressed = parent[parent]
            if np.array_equal(compressed, parent):
                break
            parent = compressed
    ids = np.flatnonzero(active)
    groups = parent[ids]
    d = vertices[ids] - crown
    score = np.einsum("ij,ij->i", d, d)
    minimum = np.full(len(vertices), np.inf)
    np.minimum.at(minimum, groups, score)
    nearest = score == minimum[groups]
    selected = np.full(len(vertices), len(vertices), dtype=np.int32)
    np.minimum.at(selected, groups[nearest], ids[nearest])
    return selected[selected < len(vertices)]


def _geodesic(offsets, targets, lengths, roots):
    """Multi-source weighted mesh-edge distance, with bounded frontier batches."""
    distance = np.full(len(offsets) - 1, np.inf)
    distance[roots] = 0.0
    frontier = roots
    while len(frontier):
        updated = []
        for i in range(0, len(frontier), _TILE // 8):
            ids = frontier[i:i + _TILE // 8]
            counts = offsets[ids + 1] - offsets[ids]
            end = np.cumsum(counts)
            edges = np.arange(end[-1]) + np.repeat(offsets[ids] + counts - end, counts)
            candidate = np.repeat(distance[ids], counts) + lengths[edges]
            neighbor = targets[edges]
            improve = candidate < distance[neighbor]
            if improve.any():
                neighbor = neighbor[improve]
                np.minimum.at(distance, neighbor, candidate[improve])
                updated.append(np.unique(neighbor))
        frontier = np.unique(np.concatenate(updated)) if updated else np.empty(0, np.int32)
    return distance


def _curve_metrics(points):
    edges = np.diff(points, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    dirs = edges / np.maximum(lengths[:, None], 1e-12)
    turn = 2.0 * np.arcsin(np.minimum(1.0, 0.5 * np.linalg.norm(np.diff(dirs, axis=0), axis=1)))
    curvature = float(np.max(turn / np.maximum(1e-12, 0.5 * (lengths[1:] + lengths[:-1])), initial=0.0))
    if len(dirs) < 2:
        return curvature, 1.0
    first = float(dirs[0] @ dirs[1])
    predicted = _unit(2.0 * dirs[1:-1] - dirs[:-2])
    return curvature, float(np.min(np.einsum("ij,ij->i", dirs[2:], predicted), initial=first))


@dataclass(frozen=True)
class _OnSurface:
    face: int
    weights: np.ndarray
    point: np.ndarray
    scalar: float


@dataclass(frozen=True)
class _SurfaceStep:
    end: _OnSurface
    first_edge: float | None
    last_edge: float | None
    saddle: bool = False


class _SurfaceFlow:
    def __init__(self, vertices, triangles, twins, valid, geo, vertex_normals, directions,
                 *, field=None, proximity=None, surface_tolerance=_MAX_CHILD_DETACHMENT_M):
        self.vertices, self.triangles, self.twins, self.valid = vertices, triangles, twins, valid
        self.geo, self.vertex_normals, self.directions = geo, vertex_normals, directions
        self.field = None if field is None else _unit(np.asarray(field, dtype=np.float64))
        self.proximity = proximity
        self.surface_tolerance = float(surface_tolerance)
        self.saddle_steps = 0
        self.geometry = lru_cache(maxsize=16_384)(self._geometry)
        self._tube_axis = lru_cache(maxsize=16_384)(self._raw_tube_axis)

    def _raw_tube_axis(self, face):
        ids = self.triangles[int(face)]
        if self.vertex_normals is None:
            return np.zeros(3, dtype=np.float64)
        tri = self.vertices[ids]
        normal = _unit(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
        return _raw_curvature_axis(tri, normal, self.vertex_normals[ids])

    def _coherent_tube_hint(self, face, raw, normal):
        magnitude = float(np.linalg.norm(raw))
        if magnitude <= 1e-12:
            return np.zeros(3, dtype=np.float64)
        base = raw / magnitude
        accumulated = raw.copy()
        total = 1.0
        for corner, neighbor in enumerate(self.twins[int(face)]):
            if neighbor < 0 or not self.valid[int(neighbor)]:
                continue
            neighbor_raw = self._tube_axis(int(neighbor))
            neighbor_length = float(np.linalg.norm(neighbor_raw))
            if neighbor_length <= 1e-12:
                continue
            neighbor_triangle = self.vertices[self.triangles[int(neighbor)]]
            neighbor_normal = _unit(np.cross(neighbor_triangle[1] - neighbor_triangle[0],
                                               neighbor_triangle[2] - neighbor_triangle[0]))
            normal_dot = max(0.0, float(normal @ neighbor_normal))
            tangent_dot = max(0.0, float(base @ (neighbor_raw / neighbor_length)))
            edge = self.vertices[self.triangles[int(face), (corner + 1) % 3]] - self.vertices[self.triangles[int(face), (corner + 2) % 3]]
            edge_length = float(np.linalg.norm(edge))
            weight = (max(edge_length, 1e-12) ** -1
                      * normal_dot ** 4 * tangent_dot ** 2)
            transported = neighbor_raw - float(neighbor_raw @ normal) * normal
            transported_length = float(np.linalg.norm(transported))
            if weight <= 1e-12 or transported_length <= 1e-12:
                continue
            transported /= transported_length
            if transported @ base <= 0.0:
                continue
            accumulated += 0.35 * weight * transported
            total += 0.35 * weight
        return _project_unit_tangent(accumulated / max(total, 1e-12), normal) * min(1.0, magnitude)

    def _geometry(self, face):
        ids = self.triangles[face]
        tri, values = self.vertices[ids], self.geo[ids]
        grad_bary, normal, _ = _barycentric_gradient(tri[1] - tri[0], tri[2] - tri[0])
        grad = (values - values[0]) @ grad_bary
        if self.directions is not None:
            hint = np.array(self.directions[face], dtype=np.float64)
            hint = _project_unit_tangent(hint, normal)
        else:
            field = grad if self.field is None else np.asarray(self.field[face], dtype=np.float64)
            field = _project_unit_tangent(field, normal)
            tube = self._coherent_tube_hint(face, self._tube_axis(face), normal)
            field_norm = float(np.linalg.norm(field))
            tube_norm = float(np.linalg.norm(tube))
            if field_norm > 1e-12 and tube_norm > 1e-12:
                alignment = float((tube / tube_norm) @ (field / field_norm))
                # A circumferential scrunchie groove is orthogonal to the
                # directed geodesic field. Its curvature weight vanishes below
                # 42 degrees of alignment and returns smoothly above it.
                gate = _smoothstep01((abs(alignment) - _LATERAL_COS_42) / (1.0 - _LATERAL_COS_42))
                if alignment < 0.0:
                    tube = -tube
                hint = _unit(field + 0.35 * gate * tube)
            else:
                hint = field if field_norm > 1e-12 else tube
        return tri, values, grad_bary, normal, grad, hint

    def state(self, face, point=None):
        tri, values, grad_bary, _, _, _ = self.geometry(face)
        bary = np.full(3, 1.0 / 3.0) if point is None else grad_bary @ (point - tri[0]) + (1.0, 0.0, 0.0)
        bary[np.abs(bary) <= _BARY_TOL] = 0.0
        bary /= bary.sum()
        return _OnSurface(face, bary, bary @ tri, float(bary @ values))

    def advance(self, state, direction, length, sign):
        remaining = float(length)
        first_edge = last_edge = None
        used_saddle = False
        zero_crossings = set()
        while remaining > 1e-10:
            face = state.face
            tri, values, grads, _, grad, _ = self.geometry(face)
            rates = grads @ direction
            alignment = float(sign * (grad @ direction))
            saddle_here = False
            if alignment <= 1e-8:
                grad_norm = float(np.linalg.norm(grad))
                near_saddle = abs(alignment) <= max(1e-8, 0.18 * grad_norm)
                probe_length = min(remaining, max(0.5 * self.surface_tolerance, 0.25 * remaining))
                probe_bary = state.weights + probe_length * rates
                probe_point = probe_bary @ tri if np.min(probe_bary) >= -_BARY_TOL else state.point
                if (not near_saddle or self.proximity is None
                        or self.proximity.segment_clearance(state.point, probe_point) > self.surface_tolerance + 1e-9):
                    break
                saddle_here = True
                used_saddle = True
                self.saddle_steps += 1
            step = min(remaining, _edge_time(state.weights, rates))
            if step > 1e-10:
                bary = state.weights + step * rates
                bary[np.abs(bary) <= _BARY_TOL] = 0.0
                bary /= bary.sum()
                scalar = float(bary @ values)
                progress = float(sign * (scalar - state.scalar))
                if (np.min(bary) < 0.0 or progress < -1e-8
                        or (progress <= 0.0 and not saddle_here)):
                    break
                state = _OnSurface(face, bary, bary @ tri, scalar)
                remaining -= step
                zero_crossings.clear()
            if remaining <= 1e-10:
                break
            crossings = np.flatnonzero((state.weights <= _BARY_TOL) & (rates < -1e-12 * max(float(np.max(np.abs(rates))), 1e-12)))
            zero_crossings.add(face)
            crossed = False
            for k in crossings:
                other = int(self.twins[face, k])
                if other < 0 or not self.valid[other] or other in zero_crossings:
                    continue
                _, _, other_grads, _, other_grad, _ = self.geometry(other)
                edge = _unit(tri[(k + 1) % 3] - tri[(k + 2) % 3])
                face_ids = self.triangles[face]
                other_ids = self.triangles[other]
                common = other_ids[:, None] == face_ids[None, :]
                outside = np.flatnonzero(~common.any(axis=1))
                if len(outside) != 1:
                    continue
                inward = _unit(other_grads[outside[0]])
                transported = _unit((direction @ edge) * edge - (direction @ _unit(grads[k])) * inward)
                if sign * (other_grad @ transported) <= 1e-8 and not saddle_here:
                    continue
                new_state = _OnSurface(other, common @ state.weights, state.point, state.scalar)
                if np.min(new_state.weights) < -_BARY_TOL:
                    continue
                if first_edge is None:
                    first_edge = state.scalar
                last_edge = state.scalar
                state, direction, crossed = new_state, transported, True
                break
            if not crossed:
                break
        return _SurfaceStep(state, first_edge, last_edge, saddle=used_saddle)

    def trace(self, start, sign, step, count, cone, kappa, history=()):
        states = [start]
        links = []
        chords = list(history)
        for _ in range(count):
            state = states[-1]
            _, _, _, normal, gradient, hint = self.geometry(state.face)
            gradient_norm = float(np.linalg.norm(gradient))
            if gradient_norm > 1e-8:
                geo = sign * gradient / gradient_norm
            elif np.linalg.norm(hint) > 0.5:
                geo = _unit(hint)
            else:
                break
            if np.linalg.norm(hint) > 1e-12 and hint @ geo > 0.0:
                field = _unit(0.70 * hint + 0.30 * geo)
            else:
                # Preserve the directed branch. An opposing hint is rejected,
                # never reflected across a crease by a nematic sign flip.
                field = geo
            predicted = (_unit(2.0 * chords[-1][0] - chords[-2][0]) if len(chords) >= 2
                         else (chords[-1][0] if chords else field))
            lead = predicted - (predicted @ normal) * normal
            if np.linalg.norm(lead) <= 1e-12:
                lead = field
            target = _unit(0.60 * lead + 0.40 * field)
            around = np.cross(normal, target)
            proposals = (target, _unit(lead), field, geo, _unit(target + 0.35 * around),
                         _unit(target - 0.35 * around), _unit(target + 0.75 * around), _unit(target - 0.75 * around))
            accepted = None
            for length in (step, 0.5 * step):
                for proposal in proposals:
                    if gradient_norm > 1e-8 and proposal @ geo <= 1e-6:
                        continue
                    trial = self.advance(state, proposal, length, sign)
                    displacement = trial.end.point - state.point
                    ds = float(np.linalg.norm(displacement))
                    progress = float(sign * (trial.end.scalar - state.scalar))
                    if ds < 0.22 * step or (progress <= 0.0 and not trial.saddle) or progress < -1e-8:
                        continue
                    direction = displacement / ds
                    if chords:
                        old, old_ds = chords[-1]
                        turn = 2.0 * np.arcsin(min(1.0, 0.5 * float(np.linalg.norm(direction - old))))
                        if direction @ predicted < cone or turn > kappa * 0.5 * (ds + old_ds):
                            continue
                        if sign < 0 and len(chords) >= 2 and chords[-2][0] @ _unit(2.0 * old - direction) < cone:
                            continue
                    accepted = trial, direction, ds
                    break
                if accepted is not None:
                    break
            if accepted is None:
                break
            trial, direction, ds = accepted
            links.append((state.face, trial.first_edge, trial.last_edge, trial.end.face))
            states.append(trial.end)
            chords.append((direction, ds))
            if len(chords) > 2:
                del chords[0]
        return states, links

    def fair(self, states, links, cone, kappa, iterations):
        if iterations == 0:
            return states, "disabled", 0.0
        points = np.stack([state.point for state in states])
        length = _arc_length(points)
        proposal = taubin_fair_curve(points, iterations=iterations)
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidates = [states[0]]
            for i, state in enumerate(states[1:-1], 1):
                if links[i - 1][3] != links[i][0] or np.min(state.weights) <= _BARY_TOL:
                    candidates.append(state)
                    continue
                target = state.point + scale * (proposal[i] - state.point)
                tri = self.geometry(state.face)[0]
                candidates.append(self.state(state.face, _closest_point_triangle(target, tri)))
            candidates.append(states[-1])
            moved = np.linalg.norm(np.stack([state.point for state in candidates]) - points, axis=1) > 1e-10
            if not moved.any():
                break
            curve = np.stack([state.point for state in candidates])
            drift = abs(_arc_length(curve) / length - 1.0)
            curvature, dot = _curve_metrics(curve)
            if drift > 0.005 or curvature > kappa or dot < cone:
                continue
            # Preserve the PL ordering through the original edge knots. The
            # only changed subsegments remain in the respective endpoint faces.
            for i, (_, first, last, _) in enumerate(links):
                a, b = candidates[i], candidates[i + 1]
                if b.scalar < a.scalar - 1e-8:
                    break
                if first is not None and ((moved[i] and a.scalar >= first) or (moved[i + 1] and b.scalar <= last)):
                    break
            else:
                return candidates, "accepted", drift
        return states, "unchanged", 0.0


def _canopy_witnesses(vertices, triangles, centers, mask, radius):
    """Cover the chosen triangles by conservative representative balls."""
    ids = np.flatnonzero(mask)
    if not len(ids):
        return ids, np.empty(0, np.float64)
    origins = centers[ids]
    voxel = np.floor((origins - origins.min(axis=0)) / (0.5 * radius)).astype(np.int64)
    _, first, bins = np.unique(voxel, axis=0, return_index=True, return_inverse=True)
    reps = ids[first]
    ball = np.zeros(len(reps), dtype=np.float64)
    for i in range(0, len(ids), _TILE):
        j = bins[i:i + _TILE]
        tri = vertices[triangles[ids[i:i + _TILE]]]
        bounds = np.linalg.norm(tri - centers[reps[j], None], axis=2).max(axis=1)
        np.maximum.at(ball, j, bounds)
    return reps, ball


def _gap_is_uncovered(point, edge_starts, edge_deltas, norm2, radius):
    if not len(edge_starts):
        return True
    offset = point - edge_starts
    t = np.clip(np.einsum("ij,ij->i", offset, edge_deltas) / norm2, 0.0, 1.0)
    delta = offset - t[:, None] * edge_deltas
    return bool(np.min(np.einsum("ij,ij->i", delta, delta)) > radius * radius)


class _SurfaceProximity:
    """Lazy nearest-point certificate for the retained outer manifold."""

    def __init__(self, vertices, triangles, active_faces, centers):
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.triangles = np.asarray(triangles, dtype=np.int32)
        self.active_faces = np.asarray(active_faces, dtype=np.int32)
        self.centers = np.asarray(centers, dtype=np.float64)[self.active_faces]
        self._bvh = None
        self._kd = None

    def _ensure_accelerator(self):
        if self._bvh is not None or self._kd is not None:
            return
        try:
            from mathutils.bvhtree import BVHTree
            self._bvh = BVHTree.FromPolygons(
                self.vertices.tolist(), self.triangles[self.active_faces].tolist(), all_triangles=True
            )
            return
        except (ImportError, RuntimeError, ValueError):
            self._bvh = None
        try:
            from mathutils.kdtree import KDTree
            self._kd = KDTree(len(self.centers))
            for index, center in enumerate(self.centers):
                self._kd.insert(tuple(center), index)
            self._kd.balance()
        except (ImportError, RuntimeError, ValueError):
            self._kd = None

    def nearest(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        locations = np.empty_like(points)
        normals = np.zeros_like(points)
        face_ids = np.full(len(points), -1, dtype=np.int32)
        distances = np.full(len(points), np.inf, dtype=np.float64)
        self._ensure_accelerator()
        if self._bvh is not None:
            for index, point in enumerate(points):
                hit = self._bvh.find_nearest(tuple(point))
                if hit[0] is None:
                    continue
                locations[index] = np.asarray(hit[0], dtype=np.float64)
                normals[index] = _unit(np.asarray(hit[1], dtype=np.float64))
                local_face = int(hit[2])
                face_ids[index] = self.active_faces[local_face] if local_face >= 0 else -1
                distances[index] = float(hit[3])
            return locations, normals, face_ids, distances
        if self._kd is not None:
            for index, point in enumerate(points):
                candidates = self._kd.find_n(tuple(point), min(12, len(self.centers)))
                best = (np.inf, None, None, None)
                for _, local_face, _ in candidates:
                    face = int(self.active_faces[local_face])
                    closest = _closest_point_triangle(point, self.vertices[self.triangles[face]])
                    distance = float(np.linalg.norm(point - closest))
                    if distance < best[0]:
                        tri = self.vertices[self.triangles[face]]
                        normal = _unit(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
                        best = (distance, closest, normal, face)
                if best[1] is not None:
                    distances[index], locations[index], normals[index], face_ids[index] = best
            return locations, normals, face_ids, distances
        for index, point in enumerate(points):
            best_distance = np.inf
            for begin in range(0, len(self.active_faces), _TILE):
                faces = self.active_faces[begin:begin + _TILE]
                tri = self.vertices[self.triangles[faces]]
                near_centers = np.linalg.norm(tri.mean(axis=1) - point, axis=1)
                for local in np.argsort(near_centers)[:min(32, len(faces))]:
                    face = int(faces[local])
                    closest = _closest_point_triangle(point, tri[local])
                    distance = float(np.linalg.norm(point - closest))
                    if distance < best_distance:
                        best_distance = distance
                        locations[index] = closest
                        normals[index] = _unit(np.cross(tri[local, 1] - tri[local, 0], tri[local, 2] - tri[local, 0]))
                        face_ids[index] = face
            distances[index] = best_distance
        return locations, normals, face_ids, distances

    def segment_clearance(self, start, end, *, samples=(0.25, 0.5, 0.75)):
        start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
        query = np.stack([(1.0 - t) * start + t * end for t in samples])
        return float(np.max(self.nearest(query)[3], initial=0.0))

    def certificate(self, points, *, tolerance=_MAX_CHILD_DETACHMENT_M, support_faces=None):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            raise ValueError("points must have shape (N, 3) with at least two samples")
        midpoint = np.stack((0.25 * points[:-1] + 0.75 * points[1:],
                             0.50 * points[:-1] + 0.50 * points[1:],
                             0.75 * points[:-1] + 0.25 * points[1:]), axis=1).reshape(-1, 3)
        midpoint_distance = self.nearest(midpoint)[3] if len(midpoint) else np.zeros(0)
        if support_faces is None:
            state_distance = self.nearest(points)[3]
        else:
            support_faces = np.asarray(support_faces, dtype=np.int32)
            if support_faces.shape != (len(points),):
                raise ValueError("support_faces must match points")
            state_distance = np.zeros(len(points), dtype=np.float64)
            for index, (point, face) in enumerate(zip(points, support_faces)):
                if face < 0 or face >= len(self.triangles):
                    state_distance[index] = np.inf
                else:
                    state_distance[index] = np.linalg.norm(
                        point - _closest_point_triangle(point, self.vertices[self.triangles[face]])
                    )
        max_state = float(np.max(state_distance, initial=0.0))
        max_midpoint = float(np.max(midpoint_distance, initial=0.0))
        max_distance = max(max_state, max_midpoint)
        return {
            "passed": bool(max_distance <= tolerance + 1e-9),
            "max_surface_distance_m": max_distance,
            "max_surface_distance_mm": 1000.0 * max_distance,
            "max_midpoint_clearance_mm": 1000.0 * max_midpoint,
            "sample_count": int(len(points) + len(midpoint)),
        }


def surface_proximity_certificate(vertices, triangles, points, *, active_faces=None,
                                  tolerance=_MAX_CHILD_DETACHMENT_M, support_faces=None):
    """Certify guide samples and quarter/midpoint chords against an outer mesh."""
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int32)
    active = np.arange(len(triangles), dtype=np.int32) if active_faces is None else np.flatnonzero(active_faces)
    centers = vertices[triangles[active]].mean(axis=1)
    return _SurfaceProximity(vertices, triangles, active, centers).certificate(
        points, tolerance=float(tolerance), support_faces=support_faces
    )


def conformal_child_projection(guide_points, guide_normals, lateral_offsets, *, surface=None,
                               surface_vertices=None, surface_triangles=None, surface_faces=None,
                               surface_tolerance=_MAX_CHILD_DETACHMENT_M, surface_curvature=None):
    """Wrap lateral child offsets onto a compatible outer surface.

    With a surface mesh, each offset is snapped to the nearest point whose
    normal has dot product at least 0.55 with the guide normal. Offsets are
    bisected until the linear tangent-plane detachment is at most 1.5 mm. A
    mesh-free call requires a supplied perpendicular curvature and uses the
    osculating-cylinder map with the same bound.
    """
    points = np.asarray(guide_points, dtype=np.float64)
    normals = _unit(np.asarray(guide_normals, dtype=np.float64))
    offsets = np.asarray(lateral_offsets, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape:
        raise ValueError("guide_points and guide_normals must have shape (N, 3)")
    if offsets.ndim == 1:
        offsets = offsets[:, None]
    if offsets.ndim != 2 or offsets.shape[0] != len(points) or not np.isfinite(offsets).all():
        raise ValueError("lateral_offsets must have shape (N,) or (N, K)")
    tangent = _unit(np.gradient(points, axis=0))
    binormal = _unit(np.cross(tangent, normals))
    normals = _unit(np.cross(binormal, tangent))
    tau = float(surface_tolerance)
    if not np.isfinite(tau) or tau <= 0.0 or tau > _MAX_CHILD_DETACHMENT_M + 1e-12:
        raise ValueError("surface_tolerance must be in (0, 1.5 mm]")
    linear = points[:, None, :] + offsets[:, :, None] * binormal[:, None, :]
    if surface is None and surface_vertices is not None and surface_triangles is not None:
        surface_triangles = np.asarray(surface_triangles, dtype=np.int32)
        centers = np.asarray(surface_vertices, dtype=np.float64)[surface_triangles].mean(axis=1)
        surface = _SurfaceProximity(surface_vertices, surface_triangles,
                                    np.arange(len(surface_triangles), dtype=np.int32), centers)
    clipped = offsets.copy()
    projected = linear.copy()
    distances = np.zeros_like(offsets)
    compatible = np.ones_like(offsets, dtype=bool)
    if surface is not None:
        flat = linear.reshape(-1, 3)
        hit_locations, hit_normals, _, hit_distances = surface.nearest(flat)
        normal_ref = np.repeat(normals, offsets.shape[1], axis=0)
        compatible = ((np.sum(hit_normals * normal_ref, axis=1) > 0.55)
                      & np.isfinite(hit_distances)).reshape(offsets.shape)
        distances = hit_distances.reshape(offsets.shape)
        projected = hit_locations.reshape(linear.shape)
        for i in range(len(points)):
            for j in range(offsets.shape[1]):
                if compatible[i, j] and distances[i, j] <= tau:
                    continue
                sign = 1.0 if offsets[i, j] >= 0.0 else -1.0
                lo, hi = 0.0, abs(offsets[i, j])
                best = points[i].copy()
                for _ in range(14):
                    mid = 0.5 * (lo + hi)
                    candidate = points[i] + sign * mid * binormal[i]
                    location, hit_normal, _, distance = surface.nearest(candidate[None])
                    ok = bool(np.isfinite(distance[0]) and hit_normal[0] @ normals[i] > 0.55)
                    if ok and distance[0] <= tau:
                        lo, best = mid, location[0]
                    else:
                        hi = mid
                clipped[i, j] = sign * lo
                projected[i, j] = best
                distances[i, j] = float(np.linalg.norm(linear[i, j] - best))
                compatible[i, j] = True
    else:
        if surface_curvature is None:
            raise ValueError("surface or surface_curvature is required for conformal projection")
        curvature = np.asarray(surface_curvature, dtype=np.float64)
        curvature = np.broadcast_to(curvature, (len(points),))
        if not np.isfinite(curvature).all() or np.any(curvature < 0.0):
            raise ValueError("surface_curvature must be finite and non-negative")
        width = np.sqrt(2.0 * tau / np.maximum(curvature, 1e-12))
        clipped = np.clip(offsets, -width[:, None], width[:, None])
        angle = curvature[:, None] * clipped
        radius = np.where(curvature[:, None] > 1e-12, 1.0 / np.maximum(curvature[:, None], 1e-12), 0.0)
        projected = points[:, None, :] + radius[..., None] * (
            np.sin(angle)[..., None] * binormal[:, None, :]
            + (np.cos(angle) - 1.0)[..., None] * normals[:, None, :]
        )
        distances = np.linalg.norm(projected - linear, axis=-1)
        compatible = distances <= tau + 1e-9
    return projected, {
        "max_detachment_mm": float(1000.0 * np.max(distances, initial=0.0)),
        "clamped_fraction": float(np.mean(np.abs(clipped - offsets) > 1e-12)),
        "normal_compatible_fraction": float(np.mean(compatible)),
        "surface_tolerance_mm": 1000.0 * tau,
        "lateral_offsets": clipped,
    }


project_conformal_children = conformal_child_projection


def solve_highpoly_h35_groom(vertices, triangles, *, head_center=None, skull_radius=None, front_axis=None,
                             root_vertices=None, excluded_faces=None, canopy_mask=None, face_directions=None,
                             uv_faces=None, basecolor=None, image_origin="TOP_LEFT", uv_wrap="REPEAT",
                             step_size=0.003, max_steps=256, max_guides=192, coverage_radius=0.012,
                             kappa_max=450.0, forward_cone_deg=55.0, fair_iterations=4, seed=0):
    """Trace increasing mesh-edge geodesic distance on oriented triangles, in meters.

    Head center/radius and front may be supplied by a source analyzer. Auto
    front scores escape rays along the Z-up cardinals. A low score margin
    disables face-plug carving and is reported. Coverage is Euclidean over
    retained canopy triangles. Gap seeds must lie outside the requested radius
    from every accepted guide segment. Budgets can leave unresolved gaps.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3 or not np.isfinite(vertices).all()
            or triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles) or triangles.dtype.kind not in "iu"
            or triangles.min() < 0 or triangles.max() >= len(vertices) or len(vertices) >= 2**31):
        raise ValueError("Expected finite (N,3) vertices and non-empty (F,3) integer triangle indices")
    triangles = triangles.astype(np.int32, copy=False)
    if (not np.isfinite([step_size, coverage_radius, kappa_max, forward_cone_deg]).all()
            or min(step_size, coverage_radius, kappa_max) <= 0.0 or not 0.0 < forward_cone_deg < 90.0
            or not all(isinstance(x, (int, np.integer)) for x in (max_steps, max_guides, fair_iterations))
            or min(max_steps, max_guides) < 1 or fair_iterations < 0):
        raise ValueError("Expected positive trace/coverage budgets, curvature, and a forward cone below 90 degrees")
    n = len(triangles)
    excluded = np.zeros(n, dtype=bool) if excluded_faces is None else np.asarray(excluded_faces, dtype=bool)
    canopy = np.ones(n, dtype=bool) if canopy_mask is None else np.asarray(canopy_mask, dtype=bool)
    if excluded.shape != (n,) or canopy.shape != (n,):
        raise ValueError("Face masks must be indexed by input triangle")
    directions = None if face_directions is None else np.asarray(face_directions)
    if directions is not None and (directions.shape != (n, 3) or not np.isfinite(directions).all()):
        raise ValueError("face_directions must provide finite tangent hints for every triangle")
    if (basecolor is None) != (uv_faces is None) or (uv_faces is not None and np.shape(uv_faces) != (n, 3, 2)):
        raise ValueError("Supply BaseColor with one (3,2) UV array per triangle")
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    extent = hi - lo
    # Weld spatially coincident UV-seam vertices so geodesic & surface tracing flow
    # seamlessly across glTF/Smart-UV seams (uv_faces stays per-triangle, untouched!).
    weld_eps = max(float(np.max(extent)) * 1e-5, 1e-6)
    q_verts = np.round(vertices / weld_eps).astype(np.int64)
    _, first_v, inv_v = np.unique(q_verts, axis=0, return_index=True, return_inverse=True)
    if len(first_v) < len(vertices):
        vertices = vertices[first_v]
        triangles = inv_v[triangles].astype(np.int32)
    estimate = min(0.55 * min(extent[:2]), 0.45 * extent[2])
    if estimate <= 1e-8:
        estimate = 0.25 * float(np.max(extent))
    radius = float(estimate if skull_radius is None else skull_radius)
    center = 0.5 * (lo + hi) if head_center is None else np.asarray(head_center, dtype=np.float64)
    if head_center is None:
        center[2] = hi[2] - min(0.28 * extent[2], 0.8 * radius)
    if not np.isfinite(radius) or radius <= 1e-8 or center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Expected a real skull radius and center")
    front, scores, margin, confident = _front(vertices, triangles, center, radius, front_axis)
    active, centers, normals, areas, masks = _exterior(
        vertices, triangles, center, radius, front, confident, excluded,
        uv_faces=uv_faces, basecolor=basecolor, image_origin=image_origin, uv_wrap=uv_wrap,
    )
    if not active.any():
        raise ValueError("No exterior triangle survived H35 carrier classification")
    twins, keys = _triangle_twins(triangles, active=active)
    a, b, offsets, targets, lengths = _edge_graph(vertices, keys)
    roots = (_proximal_roots(vertices, a, b, np.diff(offsets) > 0, center + radius * np.array((0., 0., 0.8)))
             if root_vertices is None else np.asarray(root_vertices))
    if (roots.ndim != 1 or not len(roots) or roots.dtype.kind not in "iu" or roots.min() < 0
            or roots.max() >= len(vertices) or np.any(offsets[roots + 1] == offsets[roots])):
        raise ValueError("Root indices must belong to the retained exterior carrier")
    roots = np.unique(roots)
    geo = _geodesic(offsets, targets, lengths, roots)
    del keys, a, b, offsets, targets, lengths
    valid = active & np.all(np.isfinite(geo)[triangles], axis=1)
    eligible = np.flatnonzero(valid)
    vertex_normals = np.zeros_like(vertices)
    face_normals = np.zeros((len(triangles), 3), dtype=np.float64)
    for i in range(0, len(eligible), _TILE):
        tile = eligible[i:i + _TILE]
        tri = vertices[triangles[tile]]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        face_normals[tile] = _unit(cross)
        weighted = normals[tile] * areas[tile, None]
        for k in range(3):
            np.add.at(vertex_normals, triangles[tile, k], weighted)
    vlen = np.linalg.norm(vertex_normals, axis=1)
    vertex_normals /= np.where(vlen > 0.0, vlen, 1.0)[:, None]
    geo_field = np.zeros_like(face_normals)
    for i in range(0, len(eligible), _TILE):
        tile = eligible[i:i + _TILE]
        tri = vertices[triangles[tile]]
        grad_bary, _, _ = _barycentric_gradient(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        face_values = geo[triangles[tile]]
        geo_field[tile] = _unit(np.einsum("fi,fij->fj", face_values - face_values[:, :1], grad_bary))
    if directions is not None:
        directions = _coherent_directed_face_field(
            vertices, triangles, twins, face_normals, directions, valid=active, iterations=3
        )
        field = None
    else:
        field = _coherent_directed_face_field(
            vertices, triangles, twins, face_normals, geo_field, valid=valid, iterations=3
        )
    proximity = _SurfaceProximity(vertices, triangles, np.flatnonzero(active), centers)
    surface_tolerance = min(_MAX_CHILD_DETACHMENT_M, max(0.00025, 0.45 * float(step_size)))
    del normals, face_normals, geo_field
    flow = _SurfaceFlow(
        vertices, triangles, twins, valid, geo, vertex_normals, directions,
        field=field, proximity=proximity, surface_tolerance=surface_tolerance,
    )
    cone = float(np.cos(np.deg2rad(forward_cone_deg)))
    families, rejected, attempts, fairing = Counter(), Counter(), set(), Counter()
    guides, guide_normals, colors, drifts, root_gaps = [], [], [], [], []
    surface_certificates, conformal_certificates = [], []
    min_arc_len = max(5.0 * step_size, 0.22 * radius)

    def _sample_guide_normals(states_seq) -> np.ndarray:
        f_ids = np.array([s.face for s in states_seq], dtype=np.int32)
        w_b = np.stack([s.weights for s in states_seq], axis=0)
        tri_vn = vertex_normals[triangles[f_ids]]
        n_g = np.einsum("ij,ijk->ik", w_b, tri_vn)
        n_g = _unit(n_g)
        points = np.stack([s.point for s in states_seq])
        tangent = _unit(np.gradient(points, axis=0))
        for _ in range(3):
            candidate = n_g.copy()
            for index in range(1, len(n_g) - 1):
                accumulated = n_g[index].copy()
                total = 1.0
                for neighbor in (index - 1, index + 1):
                    normal_dot = max(0.0, float(n_g[index] @ n_g[neighbor]))
                    tangent_dot = max(0.0, float(tangent[index] @ tangent[neighbor]))
                    weight = normal_dot ** 4 * tangent_dot ** 2
                    if weight <= 1e-12:
                        continue
                    accumulated += 0.25 * weight * n_g[neighbor]
                    total += 0.25 * weight
                candidate[index] = accumulated / max(total, 1e-12)
            candidate = candidate - np.sum(candidate * tangent, axis=1, keepdims=True) * tangent
            candidate = _unit(candidate)
            n_g = np.where((np.sum(candidate * n_g, axis=1) >= 0.0)[:, None], candidate, n_g)
        return n_g

    def add(face, family, *, strict_len: bool = True):
        face = int(face)
        attempts.add(face)
        if not valid[face]:
            rejected["unrooted_seeds"] += 1
            return
        start = flow.state(face)
        backward, back_links = flow.trace(start, -1.0, step_size, max_steps, cone, kappa_max)
        history = []
        for proximal, distal in zip(backward[1:3], backward[:2]):
            d = distal.point - proximal.point
            ds = float(np.linalg.norm(d))
            history.insert(0, (d / ds, ds))
        forward, front_links = flow.trace(start, 1.0, step_size, max_steps, cone, kappa_max, history)
        states = backward[::-1] + forward[1:]
        links = [(b1, last, first, a1) for a1, first, last, b1 in back_links[::-1]] + front_links
        min_pts = 6 if strict_len else 3
        if len(states) < min_pts or (len(backward) < 2 and len(forward) < 5):
            rejected["short_or_blocked_seeds"] += 1
            return
        points = np.stack([state.point for state in states])
        eff_min_len = (
            max(4.0 * step_size, 0.12 * radius)
            if (family == "gap_fill_guides" and float(points[:, 2].mean()) > float(center[2]))
            else min_arc_len
        )
        if strict_len and _arc_length(points) < eff_min_len:
            rejected["short_stub_guides"] += 1
            return
        k, dot = _curve_metrics(points)
        if k > kappa_max or dot < cone or any(b0.scalar < a0.scalar - 1e-8 for a0, b0 in zip(states, states[1:])):
            rejected["uncertified_joins"] += 1
            return
        states, status, drift = flow.fair(states, links, cone, kappa_max, fair_iterations)
        fairing[status] += 1
        drifts.append(drift)
        points = np.stack([state.point for state in states])
        support = np.asarray([state.face for state in states], dtype=np.int32)
        proximity_report = proximity.certificate(points, tolerance=surface_tolerance, support_faces=support)
        if not proximity_report["passed"]:
            rejected["surface_bridge_guides"] += 1
            return
        root_gaps.append(states[0].scalar)
        surface_certificates.append(proximity_report)
        normals_for_guide = _sample_guide_normals(states)
        child_indices = np.linspace(0, len(points) - 1, min(5, len(points)), dtype=np.int32)
        child_width = min(0.032 * 0.55 * float(np.max(extent)), 0.25 * radius)
        _, conformal_report = conformal_child_projection(
            points[child_indices], normals_for_guide[child_indices],
            np.column_stack((-np.full(len(child_indices), child_width), np.full(len(child_indices), child_width))),
            surface=proximity, surface_tolerance=surface_tolerance,
        )
        conformal_certificates.append(conformal_report)
        guides.append(points)
        guide_normals.append(normals_for_guide)
        if basecolor is not None:
            colors.append(sample_point_basecolor(basecolor, uv_faces, np.array([s.face for s in states]),
                                                 np.stack([s.weights for s in states]), origin=image_origin, wrap=uv_wrap))
        families[family] += 1

    # Draw by area, then favor distal starts within the draw; reserve 40% budget for gap-fill across upper side-crown dome.
    if len(eligible):
        rng = np.random.default_rng(seed)
        draws = rng.choice(eligible, min(len(eligible), 5 * max_guides), replace=False,
                           p=areas[eligible] / areas[eligible].sum())
        rank = geo[triangles[draws]].mean(axis=1)
        base_budget = max(1, int(0.60 * max_guides))
        for f in draws[np.argsort(-rank, kind="stable")]:
            add(f, "primary_guides", strict_len=True)
            if len(guides) >= base_budget:
                break
        if not guides:
            for f in draws[np.argsort(-rank, kind="stable")]:
                add(f, "primary_guides", strict_len=False)
                if len(guides) >= base_budget:
                    break

    reps, ball = _canopy_witnesses(vertices, triangles, centers, active & canopy, coverage_radius)
    witness_points = centers[reps]
    samples = np.concatenate(guides) if guides else np.empty((0, 3))
    distances = _nearest_sample_distances(witness_points, samples)
    considered = np.zeros(len(reps), dtype=bool)
    # Cap gap-fill attempts to keep runtime crisp even on dense meshes
    gap_tries = 0
    max_gap_tries = max(256, 3 * max_guides)
    while len(guides) < max_guides and len(reps) and gap_tries < max_gap_tries:
        starts = np.concatenate([g[:-1] for g in guides]) if guides else samples
        deltas = np.concatenate([np.diff(g, axis=0) for g in guides]) if guides else samples
        norm2 = np.einsum("ij,ij->i", deltas, deltas)
        starting_count = len(guides)
        candidates = np.flatnonzero(~considered & (distances > coverage_radius))
        for i in candidates[np.argsort(-distances[candidates], kind="stable")]:
            considered[i] = True
            gap_tries += 1
            if gap_tries > max_gap_tries:
                break
            f = int(reps[i])
            if f in attempts or not _gap_is_uncovered(witness_points[i], starts, deltas, norm2, coverage_radius):
                continue
            add(f, "gap_fill_guides", strict_len=True)
            if len(guides) > starting_count:
                distances = np.minimum(distances, _nearest_sample_distances(witness_points, guides[-1]))
                break
        if len(guides) == starting_count:
            break
    flow.geometry.cache_clear()
    upper = ball + distances
    radius_bound = float(np.max(upper, initial=0.0))
    metrics = [_curve_metrics(g) for g in guides]
    diagnostics = {**masks, "front_scores": scores, "front_score_margin": margin, "front_ambiguous": not confident,
                   "exterior_faces": int(active.sum()), "unrooted_faces": int(np.count_nonzero(active & ~valid)),
                   "root_count": len(roots), "guide_count": len(guides), "primary_guides": families["primary_guides"],
                   "gap_fill_guides": families["gap_fill_guides"], "trace_rejections": dict(rejected), "fairing": dict(fairing),
                   "max_proximal_root_gap_mm": 1000.0 * max(root_gaps) if root_gaps else None,
                   "max_discrete_curvature_per_m": max((m[0] for m in metrics), default=None),
                   "min_prediction_dot": min((m[1] for m in metrics), default=None),
                   "max_fair_length_drift": max(drifts, default=None), "canopy_witness_count": len(reps),
                   "uncertified_canopy_witnesses": int(np.count_nonzero(upper > coverage_radius)),
                   "canopy_coverage_certified": bool(radius_bound <= coverage_radius),
                   "max_uncovered_radius_mm": 1000.0 * radius_bound if np.isfinite(radius_bound) else None,
                   "directed_field_kernel": "edge_inverse_length_normal_dot_pow4_tangent_dot_pow2",
                   "curvature_axis_gate_deg": 42.0,
                   "surface_tolerance_mm": 1000.0 * surface_tolerance,
                   "saddle_traversal_count": int(flow.saddle_steps),
                   "surface_certificate_count": len(surface_certificates),
                   "surface_bridge_rejection_count": int(rejected["surface_bridge_guides"]),
                   "max_surface_detachment_mm": max((r["max_surface_distance_mm"] for r in surface_certificates), default=0.0),
                   "max_midpoint_clearance_mm": max((r["max_midpoint_clearance_mm"] for r in surface_certificates), default=0.0),
                   "max_conformal_child_detachment_mm": max((r["max_detachment_mm"] for r in conformal_certificates), default=0.0),
                   "conformal_child_normal_compatible_fraction": min((r["normal_compatible_fraction"] for r in conformal_certificates), default=1.0)}
    return HighpolyH35Result(
        tuple(guides),
        None if basecolor is None else tuple(colors),
        active,
        front,
        diagnostics,
        guide_normals=tuple(guide_normals),
    )


__all__ = ["HighpolyH35Result", "sample_point_basecolor", "solve_highpoly_h35_groom", "taubin_fair_curve", "surface_proximity_certificate", "conformal_child_projection", "project_conformal_children"]
