"""Fit sculpted anime locks directly from the evaluated hair surface.

The input mesh supplies welded topology, crease costs, section contours, and
pigment samples. The output consists of newly lofted quad grids in world
space, with root-to-tip UVs and a six-tile Cards ABI v1 atlas.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from mathutils.bvhtree import BVHTree

from .native_bridge import (
    AH_CARD_RGBA8_BASE_ALPHA_SRGB,
    AH_CARD_RGBA8_DATA_ID_ROOT_DEPTH_AO_LINEAR,
    AH_CARD_RGBA8_TANGENT_NORMAL_LINEAR,
)

_UP = np.array([0., 0., 1.])
_AXES = {"POS_X": 0, "POS_Y": 1, "NEG_X": 2, "NEG_Y": 3}
_TIPS = ("BLUNT", "MULTI_TIP", "SINGLE_TIP")
_STATIONS = 57
_RANGE_DTYPE = np.dtype([(name, np.int32) for name in (
    "first_vertex", "vertex_count", "first_index", "index_count", "layer", "tile_id",
)])


def _read(collection, name, width, dtype=np.float32):
    result = np.empty((len(collection), width), dtype=dtype)
    collection.foreach_get(name, result.ravel())
    return result


def _length(value):
    return np.linalg.norm(value, axis=-1)


def _unit(value):
    return value / np.maximum(_length(value)[..., None], 1.e-12)


def _ease(value):
    t = np.clip(value, 0., 1.)
    return t * t * (3. - 2. * t)


def _smooth(values, passes=2):
    """Filter along the lock while holding both authored endpoints."""
    v = values.copy()
    for _ in range(passes):
        v[1:-1] = .25 * v[:-2] + .5 * v[1:-1] + .25 * v[2:]
    return v


def _source_pigment(mesh, loops, polygons):
    """Read point/corner color and the usual glTF base-color image in linear RGB."""
    color = np.ones((len(loops), 3, 3), dtype=np.float32)
    active = mesh.color_attributes.active_color
    if active is not None:
        values = _read(active.data, "color", 4)[:, :3]
        if active.domain == "CORNER":
            color *= values[loops]
        elif active.domain == "POINT":
            color *= values[_read(mesh.loops, "vertex_index", 1, np.int32).ravel()[loops]]
    elif not len(mesh.materials):
        color[:] = (.24, .16, .12)

    material_attr = mesh.attributes.get("material_index")
    material_ids = (np.zeros(len(polygons), dtype=np.int32) if material_attr is None else
                    _read(material_attr.data, "value", 1, np.int32).ravel()[polygons])
    uv_cache, image_cache = {}, {}
    for index, material in enumerate(mesh.materials):
        if material is None:
            continue
        selection = material_ids == index
        if not np.any(selection):
            continue
        tree = material.node_tree
        shader = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if tree else None
        if shader is None:
            color[selection] *= material.diffuse_color[:3]
            continue
        base = shader.inputs["Base Color"]
        node = base.links[0].from_node if base.is_linked else None
        while node is not None and node.type == "REROUTE":
            node = node.inputs[0].links[0].from_node if node.inputs[0].is_linked else None
        image = node.image if node is not None and node.type == "TEX_IMAGE" else None
        if image is None or min(image.size) < 1:
            color[selection] *= base.default_value[:3]
            continue
        uv_layer = mesh.uv_layers.active
        vector = node.inputs["Vector"]
        uv_node = vector.links[0].from_node if vector.is_linked else None
        if uv_node is not None and uv_node.type == "UVMAP":
            uv_layer = mesh.uv_layers.get(uv_node.uv_map) or uv_layer
        if uv_layer is None:
            color[selection] *= base.default_value[:3]
            continue
        if uv_layer.name not in uv_cache:
            uv_cache[uv_layer.name] = _read(uv_layer.uv, "vector", 2)
        width, height = image.size[:]
        if image.name not in image_cache:
            pixels = np.empty(width * height * 4, dtype=np.float32)
            try:
                image.pixels.foreach_get(pixels)
            except RuntimeError:  # An unpacked image may be missing on disk.
                continue
            image_cache[image.name] = pixels.reshape(height, width, 4)
        uv = uv_cache[uv_layer.name][loops[selection]]
        uv = uv % 1. if node.extension == "REPEAT" else np.clip(uv, 0, 1)
        x = np.minimum((uv[..., 0] * width).astype(np.intp), width - 1)
        y = np.minimum((uv[..., 1] * height).astype(np.intp), height - 1)
        sample = np.maximum(image_cache[image.name][y, x, :3], 0)
        if not image.is_float and image.colorspace_settings.name == "sRGB":
            sample = np.where(sample < .04045, sample / 12.92, ((sample + .055) / 1.055) ** 2.4)
        color[selection] *= sample
    return np.nan_to_num(np.clip(color, 0, 1), nan=0.)


@dataclass
class _Surface:
    points: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    pigment: np.ndarray
    groups: list[np.ndarray]
    group_faces: list[np.ndarray]
    group_edges: list[np.ndarray]
    graph: list[list[tuple[int, float, float]]]
    concavity: np.ndarray
    boundary: np.ndarray
    area: np.ndarray
    tree: BVHTree
    origin: np.ndarray
    scale: float

    def component_tree(self, group):
        ids = self.groups[group]
        faces = np.searchsorted(ids, self.faces[self.group_faces[group]])
        return BVHTree.FromPolygons(self.points[ids].tolist(), faces.tolist(), all_triangles=True)


def _surface(source, context):
    depsgraph = context.evaluated_depsgraph_get() if context is not None else None
    obj = source.evaluated_get(depsgraph) if depsgraph is not None else source
    mesh = obj.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph) if depsgraph else obj.to_mesh()
    try:
        xyz = _read(mesh.vertices, "co", 3).astype(np.float64)
        transform = np.asarray(obj.matrix_world)
        xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
        mesh.calc_loop_triangles()
        faces = _read(mesh.loop_triangles, "vertices", 3, np.int32)
        if not len(faces):
            raise ValueError("Anime cards require a source mesh with faces")
        loops = _read(mesh.loop_triangles, "loops", 3, np.int32)
        polygons = _read(mesh.loop_triangles, "polygon_index", 1, np.int32).ravel()
        pigment = _source_pigment(mesh, loops, polygons)
    finally:
        obj.to_mesh_clear()

    origin = .5 * (xyz.min(axis=0) + xyz.max(axis=0))
    scale = float(np.ptp(xyz, axis=0).max())
    if scale < 1.e-9 or not np.isfinite(xyz).all():
        raise ValueError("Anime cards require a finite source mesh of nonzero size")
    xyz = (xyz - origin) / scale
    # Weld imported UV seams without mutating the object or losing corner colors.
    _, first, inverse = np.unique(np.rint(xyz * 500_000).astype(np.int32), axis=0,
                                  return_index=True, return_inverse=True)
    points = xyz[first]
    faces = inverse.ravel()[faces].astype(np.int32)
    if np.linalg.det(transform[:3, :3]) < 0:
        faces = faces[:, [0, 2, 1]]
        pigment = pigment[:, [0, 2, 1]]
    a, b, c = points[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    good = _length(cross) > 1.e-10
    faces, cross, pigment = faces[good], cross[good], pigment[good]
    if not len(faces):
        raise ValueError("Anime cards require nondegenerate source faces")
    areas = _length(cross) * .5
    normals = np.zeros_like(points)
    vertex_pigment = np.zeros_like(points)
    weight = np.zeros(len(points))
    for i in range(3):
        np.add.at(normals, faces[:, i], cross)
        np.add.at(vertex_pigment, faces[:, i], pigment[:, i] * areas[:, None])
        np.add.at(weight, faces[:, i], areas)
    normals = _unit(normals)
    vertex_pigment /= np.maximum(weight[:, None], 1.e-20)

    # Signed hinge angles on oriented half-edges. A negative hinge is a valley.
    half_edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    keys = np.sort(half_edges, axis=1).astype(np.int64)
    packed = keys[:, 0] * len(points) + keys[:, 1]
    order = np.argsort(packed, kind="stable")
    _, first, counts = np.unique(packed[order], return_index=True, return_counts=True)
    edges = keys[order[first]].astype(np.int32)
    two = first[counts == 2]
    e1, e2 = order[two], order[two + 1]
    direction = _unit(points[half_edges[e1, 1]] - points[half_edges[e1, 0]])
    face_normals = _unit(cross)
    n1, n2 = face_normals[e1 // 3], face_normals[e2 // 3]
    hinge = np.arctan2(np.einsum("ij,ij->i", np.cross(n1, n2), direction),
                       np.einsum("ij,ij->i", n1, n2))
    valley = np.zeros(len(edges))
    valley[counts == 2] = np.clip((-hinge - .09) / .95, 0., 1.)
    concavity = np.zeros(len(points))
    np.maximum.at(concavity, edges[:, 0], valley)
    np.maximum.at(concavity, edges[:, 1], valley)
    boundary = np.zeros(len(points), dtype=bool)
    boundary[edges[counts == 1].ravel()] = True
    distance = _length(points[edges[:, 1]] - points[edges[:, 0]])
    graph = [[] for _ in points]
    for (i, j), length, crease in zip(edges.tolist(), distance.tolist(), valley.tolist()):
        graph[i].append((j, length, crease))
        graph[j].append((i, length, crease))

    label = np.full(len(points), -1, dtype=np.int32)
    visited = [False] * len(points)
    groups = []
    for i, links in enumerate(graph):
        if visited[i] or not links:
            continue
        component = [i]
        visited[i] = True
        for vertex in component:
            for neighbor, _, _ in graph[vertex]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    component.append(neighbor)
        ids = np.sort(component).astype(np.int32)
        label[ids] = len(groups)
        groups.append(ids)
    face_label = label[faces[:, 0]]
    edge_label = label[edges[:, 0]]
    group_area = np.bincount(face_label, weights=areas)
    ranking = np.argsort(-group_area, kind="stable")
    return _Surface(points, faces, normals, vertex_pigment, [groups[i] for i in ranking],
                    [np.flatnonzero(face_label == i) for i in ranking],
                    [edges[edge_label == i] for i in ranking], graph, concavity, boundary,
                    group_area[ranking], BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True),
                    origin, scale)


def _geodesic(surface, seeds, *, crease_weight, exterior=None, allowed=None):
    """Shortest connected surface travel, biased against crossing sculpted valleys."""
    distance = [math.inf] * len(surface.points)
    parent = [-1] * len(surface.points)
    roots = [int(i) for i in seeds]
    queue = [(0., i) for i in roots]
    heapq.heapify(queue)
    for i in roots:
        distance[i] = 0.
    while queue:
        d, i = heapq.heappop(queue)
        if d != distance[i]:
            continue
        for j, length, crease in surface.graph[i]:
            if allowed is not None and not allowed[j]:
                continue
            penalty = 0. if exterior is None or exterior[j] else .9
            nd = d + length * (1. + crease_weight * crease + penalty)
            if nd < distance[j]:
                distance[j], parent[j] = nd, i
                heapq.heappush(queue, (nd, j))
    return np.asarray(distance), np.asarray(parent, dtype=np.int32)


@dataclass
class _Strip:
    points: np.ndarray
    normals: np.ndarray
    color: np.ndarray
    kind: int
    variant: int
    layer: int
    component: int
    circularity: float
    priority: float

    @property
    def arc(self):
        return float(_length(np.diff(self.points.mean(axis=1), axis=0)).sum())


def _palette(samples, fallback=None):
    """Reject dark cavity and occlusion outliers before averaging the pigment."""
    if not len(samples):
        return fallback if fallback is not None else np.array([.24, .16, .12])
    luma = samples @ np.array([.2126, .7152, .0722])
    keep = luma >= max(float(np.quantile(luma, .38)), .37 * float(np.quantile(luma, .84)))
    return np.clip(samples[keep].mean(axis=0), .001, 1.)


def _tile_bounds(size, tile, baked):
    if not baked:
        return (tile + .012) / 6, (tile + .988) / 6, .006, .994
    px, py = max(2, round(size * .003)), max(2, round(size * .008))
    return ((tile * size // 6 + px + .5) / size, ((tile + 1) * size // 6 - px - .5) / size,
            (py + .5) / size, 1 - (py + .5) / size)


def _profile_columns(profile, accent=False):
    return np.linspace(-1., 1., 2 if accent else (4 if profile == "ARCH" else 3))


@dataclass
class _Cap:
    anchor: np.ndarray
    size: float
    pole: float
    angles: np.ndarray
    samples: np.ndarray
    end: np.ndarray
    tip_faces: np.ndarray
    faces: np.ndarray
    front_name: str
    fringe: np.ndarray | None


def _fringe_rim(surface, anchor, size, front_name):
    """Read the foremost rim in a transverse projection, across welded seams."""
    angle = _AXES[front_name] * math.pi / 2
    forward = np.array([math.cos(angle), math.sin(angle), 0.])
    side = np.cross(_UP, forward)
    local = (surface.points - anchor) / size
    x, y, z = local @ forward, local @ side, local[:, 2]
    # The depth gate keeps the front cut separate from hair seen through it.
    region = (x > .62) & (z > -.91) & (z < .30)
    samples = []
    for u in np.linspace(-.59, .59, 21):
        ids = region & (abs(y - u) < .065)
        if np.count_nonzero(ids) < 6:
            continue
        hem_z = float(np.quantile(z[ids], .08))
        tip = ids & (z < hem_z + .055)
        if np.any(tip):
            samples.append((float(np.quantile(x[tip], .66)), u, hem_z))
    if len(samples) < 16:
        return None
    end = np.asarray(samples)
    core = end[abs(end[:, 1]) < .50, 2]
    # A straight cut has a sustained shelf across the forehead. Isolated tips
    # that happen to align with one or two lateral bins don't make a shelf.
    q10, q90 = np.quantile(core, (.10, .90))
    if q90 - q10 > .17 or np.median(core) > -.12:
        return None
    end = _smooth(end, 3)
    theta = np.arctan2(end[:, 1], end[:, 0])
    phi = np.arctan2(_length(end[:, :2]), end[:, 2])
    return np.column_stack((theta, phi, size * _length(end)))[theta.argsort(kind="stable")]


def _cap_envelope(surface, front_axis):
    """Sample a connected outside envelope. Rays that enter the cavity stop the course."""
    pts = surface.points[surface.groups[0]]
    top = float(np.quantile(pts[:, 2], .995))
    height = top - float(np.quantile(pts[:, 2], .03))
    upper = pts[pts[:, 2] >= top - max(.035, .32 * height)]
    bounds = np.quantile(upper[:, :2], (.025, .975), axis=0)
    size = max(.036, .5 * float(np.sqrt(np.prod(bounds[1] - bounds[0]))))
    part = pts[pts[:, 2] >= top - max(.016, .13 * size)]
    pole = np.median(part[:, :2], axis=0)
    anchor = np.r_[.65 * bounds.mean(axis=0) + .35 * pole, top - .95 * size]
    tree = surface.component_tree(0)
    faces = surface.group_faces[0]
    n_theta = 288
    theta = np.arange(n_theta) * math.tau / n_theta
    angles = np.linspace(0., 2.88, 103)
    radial = np.stack((np.cos(theta), np.sin(theta)), axis=1)
    directions = np.empty((len(angles), len(theta), 3))
    directions[..., :2] = np.sin(angles)[:, None, None] * radial[None, :, :]
    directions[..., 2] = np.cos(angles)[:, None]
    radius = np.zeros(directions.shape[:2])
    normals = np.zeros_like(directions)
    hit_faces = np.full(radius.shape, -1, dtype=np.int32)
    for i, row in enumerate(directions):
        for j, ray in enumerate(row):
            hit, normal, index, distance = tree.ray_cast(anchor + 1.8 * ray, -ray, 1.78)
            if index is not None and 1.8 - distance > .43 * size and np.dot(normal, ray) > (-.43 if angles[i] < 1.45 else -.24):
                radius[i, j] = 1.8 - distance
                hit_faces[i, j] = faces[index]
                normals[i, j] = normal
    last = np.zeros(len(theta), dtype=np.int32)
    for j in range(len(theta)):
        valid = np.flatnonzero(radius[:, j] > 0)
        if not len(valid):
            continue
        # Keep the outer run. A branch across a void starts a separate domain.
        breaks = np.flatnonzero((np.diff(valid) > (6 if size > .19 else 5)) |
                                ((radius[valid[:-1], j] - radius[valid[1:], j] > .42 * size) &
                                 (valid[1:] > len(angles) // 2)))
        if len(breaks):
            valid = valid[:breaks[0] + 1]
        last[j] = valid[-1]
        rows = np.arange(len(angles))
        radius[:, j] = np.interp(rows, valid, radius[valid, j])
        for k in range(3):
            normals[:, j, k] = np.interp(rows, valid, normals[valid, j, k])
    end = np.median(np.stack([np.roll(angles[last], k) for k in range(-3, 4)]), axis=0)
    # Isolated short ray runs inside a crease inherit the neighboring cap
    # envelope. Keep longer runs so distinct source tips stay distinct.
    stride = max(2, n_theta // 64)
    neighbor_end = .5 * (np.roll(end, stride) + np.roll(end, -stride))
    end = np.maximum(end, neighbor_end - .24)
    if front_axis not in _AXES:
        offsets = np.arange(-n_theta // 14, n_theta // 14 + 1)
        bands = np.asarray([np.median(end[(k * n_theta // 4 + offsets) % n_theta]) for k in range(4)])
        # The face opening usually ends nearer the crown than the nape.
        scores = np.roll(bands, 2) - bands + np.array([.025, 0., 0., 0.])
        front_axis = tuple(_AXES)[int(np.argmax(scores))]
    used_faces = hit_faces[(np.arange(len(angles))[:, None] <= last[None, :]) & (hit_faces >= 0)]
    if len(used_faces) < 12 or np.count_nonzero(end > .56) < .64 * n_theta:
        return None
    samples = np.concatenate((radius[..., None], normals), axis=-1)
    return _Cap(anchor, size, top, angles, samples, end,
                hit_faces[last, np.arange(len(last))], np.unique(used_faces), front_axis,
                _fringe_rim(surface, anchor, size, front_axis))


def _polar_at(cap, angle, theta):
    """Interpolate the envelope at polar and azimuth stations, including the seam."""
    h, w = cap.samples.shape[:2]
    x = (theta / math.tau * w) % w
    y = np.clip(angle / cap.angles[-1] * (h - 1), 0, h - 1.001)
    i, j = np.floor(y).astype(np.intp), np.floor(x).astype(np.intp) % w
    j2 = (j + 1) % w
    fx, fy = (x % 1)[..., None], (y % 1)[..., None]
    a = cap.samples
    low = a[i, j] * (1 - fx) + a[i, j2] * fx
    high = a[i + 1, j] * (1 - fx) + a[i + 1, j2] * fx
    value = low * (1 - fy) + high * fy
    ray = np.stack((np.sin(angle) * np.cos(theta), np.sin(angle) * np.sin(theta), np.cos(angle)), axis=-1)
    normal = _unit(.75 * value[..., 1:] + .25 * ray)
    return cap.anchor + value[..., :1] * ray, normal


def _tip_profile(lengths, section):
    """Measure the broad terminal run and count prominent staggered peaks."""
    tolerance = max(.0013, .20 * section)
    full = float(np.mean(lengths >= lengths.max() - tolerance))
    peaks = [i for i in range(1, len(lengths) - 1)
             if lengths[i] >= lengths[i - 1] and lengths[i] > lengths[i + 1]]
    forks = sum(min(lengths[a], lengths[b]) - lengths[a:b + 1].min() > .38 * tolerance
                for a, b in zip(peaks, peaks[1:]) if b - a >= 3)
    if full >= .73 and not forks:
        return 0
    # Wide, scalloped cuts and two or more separated ends keep a forked tile.
    return 1 if forks or full >= .46 else 2


def _cap_strips(surface, cap, count, profile, dense_base):
    pts = surface.points
    w = len(cap.end)
    period = np.arange(w + 1) * math.tau / w
    end_curve = np.r_[cap.end, cap.end[0]]
    front = _AXES[cap.front_name] * math.pi / 2
    exterior = np.zeros(len(pts), dtype=bool)
    exterior[surface.faces[cap.faces].ravel()] = True
    visible_ids = np.flatnonzero(exterior)
    upper = visible_ids[pts[visible_ids, 2] >= cap.pole - .022 * max(cap.size / .20, .5)]
    if not len(upper):
        upper = visible_ids[np.argsort(-pts[visible_ids, 2])[:3]]
    _, parent = _geodesic(surface, upper.tolist(), crease_weight=3.4, exterior=exterior.tolist())

    # Trace terminal seeds towards the crown. Shared lane boundaries regularize
    # compression at the part and keep neighbors in their natural order.
    step = math.tau / count
    centers = front + np.arange(count) * step
    t = np.linspace(0., 1., _STATIONS)
    drift = np.zeros((count, len(t)))
    sep = np.arange(-max(1, w // (4 * count)), max(1, w // (4 * count)) + 1)
    for i, center in enumerate(centers):
        candidates = (round(center * w / math.tau) + sep) % w
        j = int(candidates[np.argmax(cap.end[candidates] - .024 * sep ** 2)])
        face = cap.tip_faces[j]
        if face < 0:
            continue
        tip_ids = surface.faces[face]
        scores = (_length(pts[tip_ids] - cap.anchor) + .014 * surface.boundary[tip_ids]
                  - .012 * surface.concavity[tip_ids])
        vertex = int(tip_ids[scores.argmax()])
        path = []
        while vertex != -1:
            path.append(vertex)
            vertex = int(parent[vertex])
        q = pts[path[::-1]] - cap.anchor
        if len(q) < 4:
            continue
        elevation = np.arctan2(_length(q[:, :2]), q[:, 2])
        azimuth = np.unwrap(np.arctan2(q[:, 1], q[:, 0]))
        delta = (azimuth - center + math.pi) % math.tau - math.pi
        order = np.argsort(elevation, kind="stable")
        sample = np.interp(t * cap.end[j], elevation[order], np.clip(delta[order], -.60 * step, .60 * step))
        drift[i] = .56 * _smooth(sample, 8) * _ease(t / .18)

    def ends(theta):
        hem = np.interp(theta % math.tau, period, end_curve)
        if cap.fringe is None:
            return hem
        off = (theta - front + math.pi) % math.tau - math.pi
        angle, rim, _ = cap.fringe.T
        weight = _ease((min(-angle[0], angle[-1]) + .11 - np.abs(off)) / .18)
        return (1 - weight) * hem + weight * np.interp(off, angle, rim)

    pigment_global = _palette(surface.pigment[visible_ids])
    side = pts[visible_ids] - cap.anchor
    az = np.arctan2(side[:, 1], side[:, 0])
    strips = []
    columns = _profile_columns(profile)
    for i, center in enumerate(centers):
        left = center - .5 * step + .5 * (drift[i] + drift[i - 1])
        right = center + .5 * step + .5 * (drift[i] + drift[(i + 1) % count])
        middle = (left + right) * .5
        width = right - left
        theta_tip = middle[-1] + .50 * width[-1] * np.linspace(-1., 1., 25)
        measures = ends(theta_tip)
        if measures.max() < .14:
            continue
        section = cap.size * width[-1] * max(.34, np.sin(np.median(measures)))
        is_fringe = (cap.fringe is not None and
                     abs((center - front + math.pi) % math.tau - math.pi) < .52)
        kind = 0 if is_fringe else _tip_profile(measures * cap.size, section)
        retention = (.90, .73, .018)[kind]
        peak = float(np.mean(theta_tip[measures >= measures.max() - .06 * section / cap.size]))
        center_bias = (peak - middle[-1]) if kind == 2 else 0.
        taper = _ease((t - (.65 if kind == 2 else .78)) / (.35 if kind == 2 else .22))
        spread = 1.065 if dense_base else 1.005
        theta = (middle + center_bias * taper)[:, None] + (
            .5 * width * (spread + (retention - spread) * taper))[:, None] * columns
        terminal = ends(theta[-1])
        middle_hem = float(np.median(measures))
        hem = np.clip(terminal, middle_hem - .19, middle_hem + .23)
        if kind == 2:
            hem[:] = max(float(np.median(terminal)), .86 * float(measures.max()))
        start = .0038 + .0015 * (i % 3)
        mean_hem = float(np.mean(hem))
        polar = start + t[:, None] * (mean_hem - start) + _ease((t - .65) / .35)[:, None] * (hem - mean_hem)
        grid, normal = _polar_at(cap, polar, theta)
        if is_fringe:
            sweep = (theta[-1] - front + math.pi) % math.tau - math.pi
            rim_theta, _, rim_r = cap.fringe.T
            radius = np.interp(sweep, rim_theta, rim_r)
            foot = cap.anchor + radius[:, None] * _unit(grid[-1] - cap.anchor)
            adjust = np.clip(foot - grid[-1], -.23 * cap.size, .23 * cap.size)
            grid += _ease((t - .68) / .32)[:, None, None] * adjust
        grid = _smooth(grid, 8)
        normal = _unit(_smooth(normal, 9))
        lift = (.0012 + .0035 * cap.size * np.sin(math.pi * t))[:, None]
        arch = 1. - (abs(columns) if profile == "VFOLD" else columns ** 2)
        if profile == "FLAT":
            arch[:] = 0.
        # Lap the outer edges of neighboring locks to keep their seams stable.
        roll = (.010 * arch + .006 * columns) * cap.size
        grid += (lift + np.sin(math.pi * t * .82)[:, None] * roll)[..., None] * normal
        sector = np.abs((az - center + math.pi) % math.tau - math.pi) < .56 * step
        color = .70 * _palette(surface.pigment[visible_ids[sector]], pigment_global) + .30 * pigment_global
        colors = np.broadcast_to(color, grid.shape).copy()
        strips.append(_Strip(grid, normal, colors, kind, i % 2, 1, 0, .08, 3.))
    return strips


def _nape_strips(surface, cap, profile, dense_base, count):
    """Fit lower courses from horizontal sections under the crown lofts."""
    if count < 1:
        return []
    tree = surface.component_tree(0)
    points = surface.points[surface.groups[0]]
    root = cap.anchor[2] + .61 * cap.size
    low = max(float(np.quantile(points[:, 2], .025)), cap.anchor[2] - 1.95 * cap.size)
    z = np.linspace(root, low, 75)
    front = _AXES[cap.front_name] * math.pi / 2
    half_arc = .65 * math.pi
    angles = np.linspace(front + math.pi - half_arc, front + math.pi + half_arc, 7 * count + 9)
    radial = np.stack((np.cos(angles), np.sin(angles), np.zeros(len(angles))), axis=1)
    radius = np.zeros((len(z), len(angles)))
    for k, direction in enumerate(radial):
        for j, h in enumerate(z):
            origin = np.r_[cap.anchor[:2], h] + 1.5 * direction
            hit, normal, _, distance = tree.ray_cast(origin, -direction, 1.49)
            if hit is not None and 1.5 - distance > .34 * cap.size and np.dot(normal, direction) > -.34:
                radius[j, k] = 1.5 - distance
            if h > cap.anchor[2] + .08 * cap.size or abs(angles[k] - front - math.pi) > .44 * math.pi:
                continue
            hit, normal, _, distance = surface.tree.ray_cast(origin, -direction, 1.49)
            if hit is not None and .48 * cap.size < 1.5 - distance < 1.48 * cap.size:
                rear_normal = np.dot(normal, direction)
                if rear_normal > .27 and (radius[j, k] == 0. or abs(1.5 - distance - radius[j, k]) < .22 * cap.size):
                    radius[j, k] = 1.5 - distance
    end = np.zeros(len(angles), dtype=np.int32)
    rows = np.arange(len(z))
    for k in range(len(angles)):
        valid = np.flatnonzero(radius[:, k] > 0.)
        if not len(valid) or valid[0] > 8:
            continue
        cuts = np.flatnonzero(np.diff(valid) > 7)
        if len(cuts):
            valid = valid[:cuts[0] + 1]
        end[k] = valid[-1]
        radius[:, k] = np.interp(rows, valid, radius[valid, k])
    radius = _smooth(radius, 6)
    # Smooth across a few angles where adjacent lofts sample the same section.
    radius = _smooth(radius.T, 2).T
    end = np.median(np.stack((end[:-2], end[1:-1], end[2:])), axis=0)
    end = np.r_[end[0], end, end[-1]]
    t = np.linspace(0., 1., _STATIONS)
    columns = _profile_columns(profile)
    color = _palette(surface.pigment[surface.faces[cap.faces].ravel()])
    span = 2 * half_arc / (count + .45)
    strips = []
    for k in range(count):
        middle = front + math.pi + (k + .5 - count * .5) * span
        terminal = np.interp(middle + .5 * span * np.linspace(-1., 1., 17), angles, end)
        if np.median(terminal) < .39 * len(z):
            continue
        window = z[0] - float(np.median(np.interp(terminal, rows, z)))
        kind = _tip_profile(-np.interp(terminal, rows, z), span * cap.size)
        # Leave a shingled shoulder beneath the upper layer and keep authored
        # variation along the nape hem. Ribbons sit well behind the forehead.
        target = (.94, .76, .032)[kind]
        body_width = 1.10 if dense_base else 1.02
        width = body_width + (target - body_width) * _ease((t - .865) / .135)
        theta = middle + .5 * span * width[:, None] * columns
        offset = .075 * cap.size * (k % 3)
        h = root - offset - t[:, None] * (window - offset)
        h = np.broadcast_to(h, theta.shape).copy()
        source_hem = np.interp(np.interp(theta[-1], angles, end), rows, z)
        h += _ease((t - .60) / .40)[:, None] * np.clip(source_hem - h[-1], -.20 * cap.size, .20 * cap.size)
        fy = np.clip((h - z[0]) / (z[-1] - z[0]) * (len(z) - 1), 0, len(z) - 1.001)
        fx = np.clip((theta - angles[0]) / (angles[-1] - angles[0]) * (len(angles) - 1), 0, len(angles) - 1.001)
        i, j = fy.astype(np.intp), fx.astype(np.intp)
        w = fx % 1.
        r0 = (1 - w) * radius[i, j] + w * radius[i, j + 1]
        r1 = (1 - w) * radius[i + 1, j] + w * radius[i + 1, j + 1]
        r = r0 * (1 - fy % 1.) + r1 * (fy % 1.)
        inset = .027 - .019 * t[:, None] - .004 * columns
        r = np.maximum(r - cap.size * inset, .26 * cap.size)
        n = np.stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)), axis=-1)
        grid = cap.anchor + r[..., None] * n
        grid[..., 2] = h
        grid = _smooth(grid, 8)
        pigment = np.broadcast_to(.91 * color, grid.shape).copy()
        strips.append(_Strip(grid, n, pigment, kind, k % 2, 0, 0, .13, 2.8))
    return strips


def _visibility(surface, ids, anchor, size):
    """Estimate exposed area by testing surfaces from each lock's outside."""
    sample = ids[np.linspace(0, len(ids) - 1, min(len(ids), 52), dtype=np.intp)]
    pts = surface.points[sample]
    radial = pts - anchor
    radial[:, 2] = np.maximum(radial[:, 2], -.20 * size)
    radial = _unit(radial)
    normals = surface.normals[sample]
    seen = np.zeros(len(sample), dtype=bool)
    for i, p in enumerate(pts):
        for direction in (radial[i], normals[i]):
            if np.dot(direction, normals[i]) < -.12 or _length(direction) < .5:
                continue
            _, _, index, _ = surface.tree.ray_cast(p + direction * .0025, direction, 1.25)
            if index is None:
                seen[i] = True
                break
    return float(seen.mean()), sample[seen]


def _sections(surface, ids, edges, size, anchor, crown_accent=False, allowed=None, terminal_low=False):
    """Intersect a geodesic chart with the source edges to measure sections in 3D."""
    pts = surface.points[ids]
    z = pts[:, 2]
    gap = _length(pts - anchor)
    hanging = float(np.ptp(z)) > .50 * size and z.min() < anchor[2] - .30 * size
    if crown_accent:
        start = int(ids[np.argmin(z + .65 * gap)])
    elif hanging:
        start = int(ids[np.argmax(z - .24 * gap)])
    else:
        start = int(ids[np.argmin(gap)])
    d0, _ = _geodesic(surface, [start], crease_weight=.42, allowed=allowed)
    if terminal_low:
        terminal_ids = ids[z <= np.quantile(z, .095)]
    else:
        terminal_ids = ids[d0[ids] >= np.quantile(d0[ids], .96)]
    rank = d0[terminal_ids] + .014 * surface.boundary[terminal_ids]
    end = int(terminal_ids[np.argmax(rank)])
    d1, _ = _geodesic(surface, [end], crease_weight=.42, allowed=allowed)
    path_length = d0[end]
    if path_length < .018:
        return None
    if terminal_low:
        # Prune side paths just outside the terminal geodesic, such as a fine
        # accessory curl that happens to touch the body of the forelock.
        near_path = d0 + d1 <= path_length + .32 * size
        edges = edges[near_path[edges].all(axis=1)]
        ids = ids[near_path[ids]]
        pts = surface.points[ids]
    # The opposing wave cancels much of the distance around a round section.
    flow = np.zeros(len(surface.points))
    flow[ids] = np.clip(.5 * (1 + (d0[ids] - d1[ids]) / path_length), 0., 1.)
    u0, u1 = flow[edges].T
    a, b = surface.points[edges].transpose(1, 0, 2)
    iso = np.linspace(.018, .982, _STATIONS)
    sections, median = [], []
    for u in iso:
        crosses = (u >= np.minimum(u0, u1)) & (u < np.maximum(u0, u1))
        if np.count_nonzero(crosses) >= 3:
            ratio = (u - u0[crosses]) / (u1[crosses] - u0[crosses])
            ring = a[crosses] + ratio[:, None] * (b[crosses] - a[crosses])
        else:
            ring = pts[np.argsort(np.abs(flow[ids] - u))[:min(len(ids), 7)]]
        sections.append(ring)
        lo, hi = np.quantile(ring, (.10, .90), axis=0)
        median.append(.5 * (lo + hi))
    return _smooth(np.asarray(median), 6), sections


def _cheek_strips(surface, cap, profile):
    """Extract the connected lower branches alongside a measured fringe."""
    if cap.fringe is None:
        return [], set()
    angle = _AXES[cap.front_name] * math.pi / 2
    forward = np.array([math.cos(angle), math.sin(angle), 0.])
    side = np.cross(_UP, forward)
    local = (surface.points - cap.anchor) / cap.size
    depth, lateral, z = local @ forward, local @ side, local[:, 2]
    rim = float(np.median(cap.fringe[:, 2] * np.cos(cap.fringe[:, 1]))) / cap.size
    keep = (.06 < depth) & (depth < 1.28) & (z < rim + .21)
    edges = np.concatenate(surface.group_edges)
    labels = np.full(len(local), -1, dtype=np.int32)
    for group, ids in enumerate(surface.groups):
        labels[ids] = group
    strips, consumed = [], set()
    for sign in (-1, 1):
        mask = keep & (sign * lateral > .43) & (sign * lateral < 1.07)
        visited = set()
        branches = []
        for start in np.flatnonzero(mask & (z < rim - .60)):
            if int(start) in visited:
                continue
            branch = [int(start)]
            visited.add(int(start))
            for i in branch:
                for j, _, _ in surface.graph[i]:
                    if mask[j] and j not in visited:
                        visited.add(j)
                        branch.append(j)
            ids = np.array(branch, dtype=np.int32)
            if len(ids) < 26:
                continue
            width = np.quantile(lateral[ids], .91) - np.quantile(lateral[ids], .09)
            if z[ids].min() > rim - .60 or width > .57 or z[ids].max() < rim - .38:
                continue
            # Prioritize the deep, coherent curl instead of disconnected noise.
            merit = -float(np.quantile(z[ids], .08)) + .023 * math.sqrt(len(ids)) - .33 * width
            branches.append((merit, ids))
        if not branches:
            continue
        ids = max(branches, key=lambda branch: branch[0])[1]
        allowed = np.zeros(len(local), dtype=bool)
        allowed[ids] = True
        branch_edges = edges[allowed[edges].all(axis=1)]
        fit = _sections(surface, ids, branch_edges, cap.size, cap.anchor, allowed=allowed.tolist(),
                        terminal_low=True)
        if fit is None:
            continue
        center, rings = fit
        t = np.linspace(0., 1., len(center))
        direction = _unit(np.gradient(center, axis=0))
        across = _unit(_smooth(np.cross(direction, forward), 4))
        normal = _unit(np.cross(across, direction))
        widths = []
        for i, ring in enumerate(rings):
            x = (ring - center[i]) @ across[i]
            lo, hi = np.quantile(x, (.04, .96))
            center[i] += .5 * (hi + lo) * across[i]
            widths.append(.5 * (hi - lo))
        center = _smooth(center, 3)
        width = _smooth(np.asarray(widths), 3)
        width = np.clip(width, .0017, .071 * cap.size)
        width *= 1 - .972 * _ease((t - .78) / .22)
        if _length(np.diff(center, axis=0)).sum() < .51 * cap.size:
            continue
        group = int(labels[ids[0]])
        if group > 0:
            consumed.add(group)
        for other, part in enumerate(surface.groups[1:], 1):
            if not .0006 < surface.area[other] < .16 * cap.size ** 2:
                continue
            p = surface.points[part]
            if p[:, 2].min() < center[-1, 2] + .30 * cap.size and p[:, 2].max() > center[0, 2] - .40 * cap.size:
                near = (_length(p[::max(1, len(part) // 36), None] - center[None]) < .13 * cap.size).any(axis=1)
                if np.mean(near) > .62:
                    consumed.add(other)
        columns = _profile_columns(profile)
        curve = (1 - columns ** 2) * .22
        grid = center[:, None] + width[:, None, None] * (
            across[:, None] * columns[None, :, None] + normal[:, None] * curve[None, :, None])
        _, samples = _visibility(surface, ids, cap.anchor, cap.size)
        pigment = _palette(surface.pigment[samples if len(samples) else ids])
        strips.append(_Strip(grid, np.broadcast_to(normal[:, None], grid.shape).copy(),
                             np.broadcast_to(pigment, grid.shape).copy(), 2, 0, 2, group, .23, 4.5))
    return strips, consumed


def _transport(center, rings, guide):
    tangent = _unit(np.gradient(center, axis=0))
    lateral = np.empty_like(tangent)
    depth = np.empty_like(tangent)
    major = np.zeros(len(center))
    minor = np.zeros(len(center))
    for row, (c, t, ring) in enumerate(zip(center, tangent, rings)):
        direction = guide if row == 0 else lateral[row - 1]
        ax = direction - t * np.dot(t, direction)
        if _length(ax) < .10:
            ax = np.cross(t, (0., 1., 0.) if abs(t[1]) < .8 else (1., 0., 0.))
        ax = _unit(ax)
        az = _unit(np.cross(ax, t))
        coordinates = (ring - c) @ np.stack((ax, az)).T
        vals, vecs = np.linalg.eigh(coordinates.T @ coordinates / len(ring))
        if vals[1] > 1.7 * max(vals[0], 1.e-9):
            major_axis = vecs[0, 1] * ax + vecs[1, 1] * az
            if np.dot(major_axis, ax) < 0:
                major_axis = -major_axis
            ax = _unit(.38 * ax + .62 * major_axis)
            az = _unit(np.cross(ax, t))
        lateral[row], depth[row] = ax, az
        x, y = ((ring - c) @ np.stack((ax, az)).T).T
        lo_x, hi_x = np.quantile(x, (.035, .965))
        lo_y, hi_y = np.quantile(y, (.035, .965))
        center[row] += .5 * ((hi_x + lo_x) * ax + (hi_y + lo_y) * az)
        major[row], minor[row] = (hi_x - lo_x) * .5, (hi_y - lo_y) * .5
    return (_smooth(center, 4), _unit(_smooth(lateral, 4)), _unit(_smooth(depth, 4)),
            _smooth(major, 4), _smooth(minor, 4))


def _component_strips(surface, cap, group, profile, dense_base, card_goal):
    ids = surface.groups[group]
    if len(ids) < (4 if group == 0 else 12):
        return []
    pts = surface.points[ids]
    anchor = cap.anchor if cap is not None else np.median(pts, axis=0)
    size = cap.size if cap is not None else .26
    span = float(np.ptp(pts, axis=0).max())
    if span < max(.014, .067 * size) or surface.area[group] < .00009:
        return []
    visible, sample = _visibility(surface, ids, anchor, size)
    prominence = surface.area[group]
    if group != 0 and visible < .065:
        return []
    z = pts[:, 2]
    crown_accent = cap is not None and np.quantile(z, .55) > cap.pole - .016
    if cap is not None and not crown_accent:
        front = _AXES[cap.front_name] * math.pi / 2
        forward = np.array([math.cos(front), math.sin(front), 0.])
        side = np.cross(_UP, forward)
        local = pts - anchor
        # Reject recessed fragments in the face opening, including thin
        # interior spans on imported scans that connect the two sides.
        lateral = local @ side
        depth = local @ forward
        low = np.quantile(local[:, 2], .75) < .05 * size
        in_cavity = np.quantile(abs(lateral), .93) < .49 * size and np.quantile(depth, .90) < .43 * size
        crosses_cavity = (np.quantile(lateral, .16) < -.39 * size and
                          np.quantile(lateral, .84) > .39 * size and
                          np.quantile(depth, .82) < .21 * size)
        if low and visible < .37 and (in_cavity or crosses_cavity):
            return []
    fitted = _sections(surface, ids, surface.group_edges[group], size, anchor, crown_accent)
    if fitted is None:
        return []
    center, rings = fitted
    radial = center[len(center) // 2] - anchor
    if crown_accent:
        radial = _UP
        hit, _, _, _ = surface.component_tree(0).find_nearest(center[0], .060 * max(size / .18, .8))
        if hit is not None:
            t = np.linspace(0, 1, len(center))
            contact = np.asarray(hit) - center[0] - .0013 * _UP
            center += (1 - _ease(t / .29))[:, None] * contact
    guide = np.cross(_unit(radial), _unit(center[-1] - center[0]))
    center, across, normal, major, minor = _transport(center, rings, guide)
    arc = float(_length(np.diff(center, axis=0)).sum())
    if arc < .023:
        return []
    width = max(float(np.median(major[6:-7])), .00045)
    circularity = float(np.clip(np.median(minor[6:-7]) / width, 0., 1.))
    t = np.linspace(0., 1., len(center))
    if circularity < .42 and np.median(normal[6:-7] @ radial) < 0:
        across, normal = -across, -normal
    # Near-terminal sections distinguish a blunt shelf from a narrowing point.
    ratio = float(np.median(major[-8:-3]) / max(np.median(major[-26:-10]), .00045))
    twig = crown_accent or (width < .012 * max(size / .26, .6) and arc > 6 * width)
    last = rings[-6] - center[-6]
    lobes = np.sort(last @ across[-6])
    forked = bool(len(lobes) > 9 and np.max(np.diff(lobes[2:-2]), initial=0) > .28 * width and ratio > .48)
    if twig or ratio < .55:
        kind = 2
    elif forked or ratio < .78:
        kind = 1
    else:
        kind = 0
    pigment = _palette(surface.pigment[sample if len(sample) else ids])
    tube = circularity >= .36 and width > .0055 and not twig
    volume_lock = tube and prominence > 1.15 * size ** 2
    if tube:
        # Smaller curls need only a few curved strips. Allocate most of the
        # circumference subdivisions to thick tails and plaits.
        nominal = 4 + round(6 * min(1., math.sqrt(prominence / .22))) if dense_base else 4
        count = int(np.clip(round(nominal * (card_goal / 125) ** .32), 3, 12))
    else:
        count = 1 if twig or width < .010 else (3 if width > .030 else 2)
    columns = _profile_columns(profile, twig and arc < .23)
    if volume_lock:
        # Fit broad attachments with neighboring surface support. Long tails
        # and short plait lobes both terminate in open editable bands at a join.
        others = np.ones(len(surface.points), dtype=bool)
        others[ids] = False
        nearby = surface.points[others]
        if len(nearby):
            for root in (True, False):
                row = 0 if root else -1
                ref = 5 if root else -6
                delta = nearby - center[row]
                distance = _length(delta)
                axis = _unit(center[row] - center[ref])
                valid = (delta @ axis > -.24 * width) & (distance < min(.19 * size, .75 * width + .012))
                if not np.any(valid):
                    continue
                link = delta[valid][np.argmin(distance[valid])]
                fade = 1 - _ease((t if root else 1 - t) / .16)
                center += .48 * fade[:, None] * link
                major = np.maximum(major, .50 * width * fade)
                minor = np.maximum(minor, .47 * circularity * width * fade)
                if not root and arc < 1.9 * size and major[-1] > .40 * width:
                    kind = 0
    taper = _ease((t - (.82 if tube else .73)) / (.18 if tube else .27))
    retention = (.89, .73, .025)[kind]
    major = np.maximum(major, max(.00016, width * .016))
    minor = np.maximum(minor, max(.00009, width * .009))
    tip_major = min(major[-5], width) * retention if kind < 2 else width * retention
    tip_minor = min(minor[-5], width * circularity) * retention if kind < 2 else width * .019
    major = major * (1 - taper) + taper * tip_major
    minor = minor * (1 - taper) + taper * tip_minor
    surface_tree = surface.component_tree(group) if volume_lock else None
    strips = []
    for i in range(count):
        if tube:
            # A transport frame keeps a ribbon on the same side of a twisting lock.
            angle = math.tau / count * (i + columns * (.55 if dense_base else .51))
            x, y = np.cos(angle), np.sin(angle)
            offset = (across[:, None] * major[:, None, None] * x[None, :, None] +
                      normal[:, None] * minor[:, None, None] * y[None, :, None])
            n = _unit(across[:, None] * x[None, :, None] / major[:, None, None] +
                      normal[:, None] * y[None, :, None] / minor[:, None, None])
            grid = center[:, None] + offset
            if surface_tree is not None:
                # Retain sculpted lobe bulges that a single ellipse would miss.
                # A capped correction keeps a nearby fold from taking over a row.
                depth_axis = _unit(offset)
                radius = _length(offset)
                delta = np.zeros_like(grid)
                for row, col in np.ndindex(grid.shape[:2]):
                    if not .062 < t[row] < .93:
                        continue
                    direction = depth_axis[row, col]
                    span = max(.006, 1.15 * radius[row, col])
                    start = grid[row, col] + span * direction
                    hit, hit_n, _, distance = surface_tree.ray_cast(start, -direction, 1.65 * span)
                    if hit is not None and np.dot(hit_n, direction) > .14:
                        move = np.clip(span - distance, -.52 * radius[row, col], .52 * radius[row, col])
                        delta[row, col] = .84 * move * direction
                grid += _smooth(delta, 7)
            # Slightly shingle overlapping tube edges to avoid z-fighting.
            grid += (.00055 + .00042 * columns)[None, :, None] * n
        else:
            x = -1 + (2 * i + 1 + 1.075 * columns) / count
            arch = np.sqrt(np.maximum(0., 1. - np.clip(x, -1, 1) ** 2)) if profile != "FLAT" else np.full_like(x, .6)
            grid = (center[:, None] + across[:, None] * major[:, None, None] * x[None, :, None]
                    + normal[:, None] * (minor[:, None] * arch + .00035)[..., None])
            n = _unit(normal[:, None] + .40 * x[None, :, None] * across[:, None])
        colors = np.broadcast_to(pigment, grid.shape).copy()
        priority = .4 + 1.7 * visible + 1.1 * min(1., arc / .28) + .30 * min(1., width / .018)
        if volume_lock:
            priority += .35
        if crown_accent:
            priority += 1.5
        strips.append(_Strip(grid, n, colors, kind, (i + group) % 2, 2 if twig else (0 if tube else 1),
                             group, circularity, priority))
    return strips


def _split_width(strip):
    """Subdivide a broad loft into overlapping, independently editable lanes."""
    new = []
    for interval in ((0., .535), (.465, 1.)):
        u = np.linspace(*interval, strip.points.shape[1]) * (strip.points.shape[1] - 1)
        index = np.minimum(u.astype(np.intp), strip.points.shape[1] - 2)
        w = (u - index)[None, :, None]

        def interpolate(field):
            return (1 - w) * field[:, index] + w * field[:, index + 1]

        points, normals = interpolate(strip.points), _unit(interpolate(strip.normals))
        points += (.00015 if interval[0] == 0 else -.00015) * normals
        new.append(_Strip(points, normals, interpolate(strip.color), strip.kind, strip.variant,
                          strip.layer, strip.component, strip.circularity, strip.priority * .90))
    return new


def _trim_against_head(strips, head_obj, context, origin, scale):
    obj = head_obj.evaluated_get(context.evaluated_depsgraph_get()) if context is not None else head_obj
    mesh = obj.to_mesh()
    try:
        matrix = np.asarray(obj.matrix_world)
        p = (_read(mesh.vertices, "co", 3) @ matrix[:3, :3].T + matrix[:3, 3] - origin) / scale
        mesh.calc_loop_triangles()
        f = _read(mesh.loop_triangles, "vertices", 3, np.int32)
        if np.linalg.det(matrix[:3, :3]) < 0:
            f = f[:, [0, 2, 1]]
    finally:
        obj.to_mesh_clear()
    if len(f) == 0:
        return
    tree = BVHTree.FromPolygons(p.tolist(), f.tolist(), all_triangles=True)
    for strip in strips:
        move = np.zeros_like(strip.points)
        for index in np.ndindex(strip.points.shape[:2]):
            point = strip.points[index]
            hit, normal, _, _ = tree.find_nearest(point, .033)
            if hit is not None:
                outward = np.asarray(normal)
                signed = float((point - hit) @ outward)
                if signed < .001 and np.dot(outward, strip.normals[index]) > .14:
                    move[index] = (.001 - signed) * outward
        strip.points += _smooth(move, 5)


def _emit(strips, surface, budget, atlas_size, baked):
    if not strips:
        raise RuntimeError("Anime cards could not fit any visible locks")
    costs = np.asarray([2 * (s.points.shape[1] - 1) for s in strips])
    arcs = np.asarray([s.arc for s in strips])
    rows = np.full(len(strips), 10, dtype=np.int32)
    available = budget - int(costs @ (rows - 1))
    # Spend the budget on along-flow resolution, biased to long and curved locks.
    factor = np.clip(np.sqrt(arcs / max(np.median(arcs), .001)), .62, 1.8)
    ideal = available / float(costs @ factor) * factor
    extra = np.minimum(np.floor(ideal).astype(np.int32), 67)
    rows += extra
    available -= int(costs @ extra)
    order = np.argsort(-(ideal - extra), kind="stable")
    while available >= costs.min():
        changed = False
        for i in order:
            if costs[i] <= available and rows[i] < 77:
                available -= int(costs[i])
                rows[i] += 1
                changed = True
        if not changed:
            break
    pieces = {name: [] for name in ("vertices", "normals", "uvs", "colors", "quads", "indices")}
    ranges, used_rows, fitted_strips = [], [], []
    vertices, index = 0, 0
    tip_counts = dict.fromkeys(_TIPS, 0)
    for strip, row_count in zip(strips, rows):
        cols = strip.points.shape[1]
        centers = strip.points.mean(axis=1)
        arc = np.r_[0., np.cumsum(np.maximum(_length(np.diff(centers, axis=0)), 1.e-8))]
        positions = np.interp(np.linspace(0, arc[-1], row_count), arc, np.arange(len(arc)))
        i = np.minimum(positions.astype(np.intp), len(arc) - 2)
        f = (positions - i)[:, None, None]

        def sample(field):
            return (1 - f) * field[i] + f * field[i + 1]

        grid = sample(strip.points)
        fit_normal = _unit(sample(strip.normals))
        cross = np.cross(np.gradient(grid, axis=1), np.gradient(grid, axis=0))
        sign = 1 if np.sum(cross * fit_normal) >= 0 else -1
        geom = sign * _unit(cross)
        # Stabilize outward normals at nearly flat tips.
        normals = _unit(.55 * geom + .45 * fit_normal)
        tile = 2 * strip.kind + strip.variant
        u0, u1, v0, v1 = _tile_bounds(atlas_size, tile, baked)
        uv = np.stack(np.meshgrid(np.linspace(u0, u1, cols), np.linspace(v0, v1, row_count)), axis=-1)
        a = (np.arange(row_count - 1)[:, None] * cols + np.arange(cols - 1)).ravel() + vertices
        faces = np.stack((a, a + 1, a + cols + 1, a + cols), axis=1)
        if sign < 0:
            faces = faces[:, [0, 3, 2, 1]]
        tri = faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
        bary = grid.reshape(-1, 3)[tri - vertices]
        if np.min(_length(np.cross(bary[:, 1] - bary[:, 0], bary[:, 2] - bary[:, 0]))) <= 1.e-12:
            continue
        pieces["vertices"].append((grid.reshape(-1, 3) * surface.scale + surface.origin).astype(np.float32))
        pieces["normals"].append(normals.reshape(-1, 3).astype(np.float32))
        pieces["uvs"].append(uv.reshape(-1, 2).astype(np.float32))
        pieces["colors"].append(np.column_stack((sample(strip.color).reshape(-1, 3), np.ones(row_count * cols))).astype(np.float32))
        pieces["quads"].append(faces.astype(np.int32))
        pieces["indices"].append(tri.astype(np.int32))
        ranges.append((vertices, len(grid) * cols, index, tri.size, strip.layer, tile))
        used_rows.append(int(row_count))
        fitted_strips.append(strip)
        vertices += len(grid) * cols
        index += tri.size
        tip_counts[_TIPS[strip.kind]] += 1
    if not ranges:
        raise RuntimeError("Anime cards could not loft a nondegenerate quad strip")
    data = {key: np.concatenate(values, axis=0) for key, values in pieces.items()}
    data["card_ranges"] = np.asarray(ranges, dtype=_RANGE_DTYPE)
    data["metadata"] = {
        "solver": "anime_welded_lock_lofts",
        "source_triangle_count": 0,
        "native_curve_count": 0,
        "card_count": len(ranges),
        "triangle_count": int(len(data["indices"])),
        "triangle_budget": int(budget),
        "tip_archetype_counts": tip_counts,
        "card_grid": "curved_quad_strip",
        "row_count_min": min(used_rows),
        "row_count_max": max(used_rows),
        "card_component_count": len({s.component for s in fitted_strips}),
        "wrapped_card_count": sum(s.layer == 0 and s.circularity >= .36 for s in fitted_strips),
    }
    return data


def _rgba8(array):
    return np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)


def _anime_tile(tile, width, height, rng):
    u = np.linspace(-1, 1, width, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    variant, kind = tile % 2, tile // 2
    edge = .989 - .025 * np.sin(v * math.pi) ** 2
    if kind == 0:
        stop = .997 - (.014 + .011 * variant) * u ** 4 + .005 * variant * u
        shape = np.minimum((edge - abs(u)) * width * .5, (stop - v) * height)
    elif kind == 1:
        count = 2 if not variant else 4
        merge = .83 if not variant else .80
        shape = np.minimum((edge - abs(u)) * width * .5, (merge + .035 - v) * height)
        for i in range(count):
            x = -1 + (2 * i + 1) / count
            stop = .994 - (.009 if i % 2 == 0 else .036) - .009 * abs(x)
            f = np.clip((v - merge) / (stop - merge), 0., 1.)
            mid = x * (1 - .24 * f) + (.04 if i % 2 == 0 else -.04) * f
            envelope = (1.13 / count) * np.maximum(0, 1 - f) ** .59
            lobe = np.minimum((envelope - abs(u - mid)) * width * .5, (stop - v) * height)
            shape = np.maximum(shape, lobe)
    else:
        f = _ease((v - (.78 if variant else .87)) / (.22 if variant else .13))
        envelope = edge * (1 - .71 * f)
        stop = .996 - .014 * (u + .10 * variant) ** 2
        shape = np.minimum((envelope - abs(u + .10 * variant * f)) * width * .5, (stop - v) * height)
    alpha = _ease((shape + .6) / 2.8)
    # Broad sheen and fine, continuous strand relief. Neutral albedo respects
    # saturated source colors when multiplied by the linear vertex pigment.
    phase = u + .024 * np.sin(math.tau * v + rng.uniform(-1, 1)) + .012 * np.sin(5 * math.pi * v + 2 * u)
    fine = .5 + .5 * np.cos(math.tau * (8.8 * phase + .15 * np.sin(7 * phase)))
    glint = np.exp(-((v - .44 - .06 * u - .05 * u ** 2) / .125) ** 2)
    pigment = .74 + .14 * glint + .08 * (1 - u ** 2) + .065 * (fine - .45)
    pigment *= .88 + .12 * _ease(v / .32)
    srgb = 1.055 * np.clip(pigment, 0., 1.) ** (1 / 2.4) - .055
    color = _rgba8(np.stack((srgb, srgb * .998, srgb * .993, alpha), axis=-1))
    nx = .095 * u + .067 * np.sin(math.tau * 8.8 * phase)
    ny = .022 * np.sin(math.tau * v + 4 * phase)
    nz = np.sqrt(np.maximum(0., 1 - nx * nx - ny * ny))
    normal = _rgba8(np.stack((.5 * nx + .5, .5 * ny + .5, .5 * nz + .5, np.ones_like(alpha)), axis=-1))
    fiber = (np.floor((phase + 1.25) * 9) % 23 + 1) / 24
    data = _rgba8(np.stack((fiber, np.broadcast_to(v, alpha.shape), .70 + .13 * fine,
                            .92 + .08 * fine), axis=-1))
    return color, normal, data


def _dilate(color, normal, data):
    """Fill transparent RGB and UV gutters with the nearest visible strand."""
    h, w = color.shape[:2]
    occupied = color[..., 3] > 0
    valid_rows = np.flatnonzero(occupied.any(axis=1))
    x = np.arange(w)[None, :]
    y = np.arange(h)
    left = np.maximum.accumulate(np.where(occupied, x, -2 * w), axis=1)
    right = np.minimum.accumulate(np.where(occupied, x, 2 * w)[:, ::-1], axis=1)[:, ::-1]
    closest = np.where(x - left <= right - x, left, right)
    pivot = np.searchsorted(valid_rows, y)
    a = valid_rows[np.maximum(pivot - 1, 0)]
    b = valid_rows[np.minimum(pivot, len(valid_rows) - 1)]
    src_y = np.where(y - a <= b - y, a, b)[:, None]
    src_x = closest[src_y, x]
    color[..., :3] = color[src_y, src_x, :3]
    normal[:] = normal[src_y, src_x]
    root = data[:, :, 1].copy()
    data[:] = data[src_y, src_x]
    data[:, :, 1] = root


def _atlas(size, seed):
    if size < 96:
        raise ValueError("Anime atlas resolution must be at least 96 pixels")
    planes = [np.zeros((size, size, 4), dtype=np.uint8) for _ in range(3)]
    px, py = max(2, round(size * .003)), max(2, round(size * .008))
    for tile in range(6):
        x0, x1 = tile * size // 6, (tile + 1) * size // 6
        targets = [plane[:, x0:x1] for plane in planes]
        baked = _anime_tile(tile, x1 - x0 - 2 * px, size - 2 * py,
                           np.random.default_rng((int(seed) + 7919 * tile) % 2**32))
        for target, pixels in zip(targets, baked):
            target[py:-py, px:-px] = pixels
        targets[2][py:-py, :, 1] = baked[2][:, :1, 1]
        targets[2][-py:, :, 1] = 255
        _dilate(*targets)
    ids = (AH_CARD_RGBA8_BASE_ALPHA_SRGB, AH_CARD_RGBA8_TANGENT_NORMAL_LINEAR,
           AH_CARD_RGBA8_DATA_ID_ROOT_DEPTH_AO_LINEAR)
    return {semantic: dict(pixels=pixels, width=size, height=size, row_order=0, format=1,
                           byte_stride=size * 4) for semantic, pixels in zip(ids, planes)}


def fit_anime_cards(
    source_obj: Any,
    *,
    head_obj: Any = None,
    context: Any = None,
    triangle_budget: int = 15000,
    profile: str = "ARCH",
    dense_base: bool = True,
    front_axis: str = "AUTO",
    atlas_size: int = 2048,
    bake_atlas: bool = True,
    seed: int = 519201,
) -> dict[str, Any]:
    """Return newly lofted anime cards in the Cards ABI v1 Python layout."""
    start = perf_counter()
    budget = int(triangle_budget)
    if budget < 54:
        raise ValueError("Anime cards require a budget of at least 54 triangles")
    if source_obj is None or source_obj.type != "MESH":
        raise ValueError("Anime cards require a mesh source object")
    profile = profile if profile in {"ARCH", "FLAT", "VFOLD"} else "ARCH"
    surface = _surface(source_obj, context)
    inspected = perf_counter()
    cap = _cap_envelope(surface, front_axis)
    card_goal = min(174, max(1, round((130 + min(24, len(surface.groups) // 4)) * (budget / 15000) ** .62)))
    consumed = set()
    if cap is not None:
        cap_count = min(card_goal, int(np.clip(round(20 + 28 * cap.size), 18, 36)))
        strips = _cap_strips(surface, cap, cap_count, profile, dense_base)
        if dense_base:
            nape = min(card_goal // 9, round(.52 * cap_count))
            strips.extend(_nape_strips(surface, cap, profile, dense_base, nape))
        cheeks, consumed = _cheek_strips(surface, cap, profile)
        strips.extend(cheeks[:max(0, card_goal - len(strips))])
    else:
        strips = []
    candidates = []
    for group in range(1 if cap is not None else 0, len(surface.groups)):
        if group in consumed:
            continue
        bundle = _component_strips(surface, cap, group, profile, dense_base, card_goal)
        if bundle:
            candidates.append(bundle)
    # Keep wraps intact. Choosing individually would leave holes around the
    # circumference of the lower-ranked plait and tail components.
    major_limit = 1.15 * (cap.size if cap is not None else .26) ** 2
    candidates.sort(key=lambda group: (surface.area[group[0].component] < major_limit, -group[0].priority))
    for bundle in candidates:
        if len(strips) + len(bundle) <= card_goal:
            strips.extend(bundle)
    minimum = min(card_goal, round(94 * (budget / 15000) ** .62))
    while strips and len(strips) < minimum:
        merit = [s.arc ** .55 * float(np.median(_length(s.points[:, -1] - s.points[:, 0]))) for s in strips]
        i = int(np.argmax(merit))
        strips[i:i + 1] = _split_width(strips[i])
    while strips and sum(18 * (s.points.shape[1] - 1) for s in strips) > budget:
        strips.pop()
    if head_obj is not None:
        _trim_against_head(strips, head_obj, context, surface.origin, surface.scale)
    fitted = perf_counter()
    solved = _emit(strips, surface, budget, int(atlas_size), bake_atlas)
    solved["atlas_planes"] = _atlas(int(atlas_size), seed) if bake_atlas else {}
    end = perf_counter()
    solved["metadata"].update({
        "frame": {"front_axis": cap.front_name if cap is not None else (front_axis if front_axis in _AXES else "POS_X")},
        "profile": profile,
        "atlas_resolution": int(atlas_size),
        "tile_count": 6,
        "abi_version": 1,
        "welded_component_count": len(surface.groups),
        "timings_ms": {"source": round(1000 * (inspected - start), 2),
                       "fit": round(1000 * (fitted - inspected), 2),
                       "emit_atlas": round(1000 * (end - fitted), 2)},
    })
    return solved
