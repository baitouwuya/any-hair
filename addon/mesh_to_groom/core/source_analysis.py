"""Measure evaluated hair in a normalized, +X-front frame and fit a UV scalp."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations
from math import cos, radians, tau

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .types import GroomConfig, PARTING_MODE_VALUES


UV_NAME = "UVMap"
_FRONTS = {"POS_X": 0., "POS_Y": tau / 4, "NEG_X": tau / 2, "NEG_Y": -tau / 4}
_FOLD_COSINE = cos(radians(32))
_POWERS = [(i, j, k) for k in range(2) for i in range(5) for j in range(5 - i - k)]
_SOURCE_POLYGON = "mesh_to_groom:source_polygon"


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def quintic(t):
    t = np.clip(t, 0., 1.)
    return t**3 * (10. + t * (-15. + 6. * t))


def _positive(t, width):
    """C2 positive part, exact outside [-width, width]."""
    x = np.clip(0.5 + t / (2 * width), 0., 1.)
    return np.maximum(t - width, 0.) + 2 * width * x**3 * (1. - 0.5 * x)


def spherical(points):
    x, y, z = np.moveaxis(points, -1, 0)
    return np.arctan2(np.hypot(x, y), z), np.arctan2(y, x), np.linalg.norm(points, axis=-1)


def polar_vectors(theta, phi):
    s = np.sin(theta)
    return np.stack((s * np.cos(phi), s * np.sin(phi), np.cos(theta)), axis=-1)


def polar_limit(phi):
    x = np.cos(phi)
    return 1.46 - .515 * np.maximum(x, 0.)**4 + .36 * np.minimum(x, 0.)**2


def _tree(vertices, triangles):
    return BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)


def _mesh_snapshot(evaluated):
    mesh = evaluated.data
    mesh.calc_loop_triangles()
    if not mesh.loop_triangles:
        raise ValueError(f"{evaluated.name}: the evaluated mesh has no faces")
    xyz = np.empty((len(mesh.vertices), 3), np.float32)
    triangles = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.vertices.foreach_get("co", xyz.ravel())
    mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
    transform = np.asarray(evaluated.matrix_world, dtype=np.float64)
    xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
    if not np.isfinite(xyz).all():
        raise ValueError(f"{evaluated.name}: non-finite evaluated vertices")
    if np.linalg.det(transform[:3, :3]) < 0.:
        triangles = triangles[:, ::-1].copy()
    return xyz, triangles


@dataclass(frozen=True)
class CanonicalFrame:
    origin_world: np.ndarray
    scale_to_canon: float  # world length per canonical unit
    front_axis: str

    @property
    def angle(self):
        return _FRONTS[self.front_axis]

    @property
    def axes(self):
        c, s = np.cos(self.angle), np.sin(self.angle)
        return np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))

    def to_canonical(self, world):
        return (world - self.origin_world) @ self.axes / self.scale_to_canon


def _opening_scores(hair, origin=(0., 0., 0.), *, local_fit=False):
    """Distinguish a through-aperture from a shell that is simply farther away."""
    theta, offsets = np.meshgrid(np.deg2rad(np.linspace(87, 151, 17)),
                                 np.deg2rad(np.linspace(-32, 32, 13)), indexing="ij")
    weights = (.4 + .6 * quintic((theta - 1.52) / .56)) * np.cos(1.45 * offsets)**2
    pivots = np.asarray(origin) + np.array(((0., 0., 0.), (.05, 0., -.02), (-.05, 0., -.02),
                                           (0., .05, .015), (0., -.05, .015)))
    if local_fit:
        pivots = pivots[:1]
    aperture, nape = {}, {}
    for axis, angle in _FRONTS.items():
        directions = polar_vectors(theta, offsets + angle).reshape(-1, 3).tolist()
        depths = np.array([[hair.ray_cast(p, d, 1.65)[3] for d in directions]
                           for p in pivots.tolist()], dtype=float).reshape(-1, *theta.shape)
        near_open = quintic((np.nan_to_num(depths, nan=.64) - .40) / .24)
        if local_fit:
            aperture[axis] = float(np.average(near_open[0], weights=weights))
            continue
        distal = (depths > .57) & np.isfinite(depths)
        # A distant wall must be coherent across nearby rays; isolated flyaways
        # are not nape evidence. The median rejects a single bad pivot.
        adjacent = distal[:, 1:-1, 1:-1] & ((distal[:, :-2, 1:-1] & distal[:, 2:, 1:-1]) |
                                           (distal[:, 1:-1, :-2] & distal[:, 1:-1, 2:]))
        deep_wall = np.zeros_like(near_open)
        deep_wall[:, 1:-1, 1:-1] = adjacent * near_open[:, 1:-1, 1:-1]
        aperture[axis] = float(np.median(np.average(near_open - 1.32 * deep_wall, weights=weights, axis=(1, 2))))
        continuous = np.isfinite(depths[:, :-1]) & np.isfinite(depths[:, 1:])
        continuous &= np.abs(np.nan_to_num(depths[:, :-1] - depths[:, 1:], nan=2.)) < .18
        nape[axis] = float(np.median(np.average(continuous, weights=weights[1:], axis=(1, 2))))
    if local_fit:
        return aperture
    axes = tuple(_FRONTS)
    return {axis: aperture[axis] + .14 * nape[axes[(i+2) % 4]] for i, axis in enumerate(axes)}


def _select_front(scores):
    front, runner_up = sorted(scores, key=scores.__getitem__, reverse=True)[:2]
    if scores[front] - scores[runner_up] < .065:
        raise ValueError("AUTO cannot distinguish a facial opening; choose a front axis explicitly")
    return front


def _frame(vertices, triangles, head_points, requested_axis, main):
    # The top band determines cranial scale; the hem and world location do not.
    points = vertices[np.unique(triangles)]
    lo, hi = np.quantile(points[:, :2], (.02, .98), axis=0)
    top = np.quantile(points[:, 2], .997)
    crown = points[points[:, 2] >= top - .43 * np.mean(hi - lo)]
    lo, hi = np.quantile(crown[:, :2], (.02, .98), axis=0)
    scale = float(np.mean(hi - lo) / .68)
    if not scale > 0.:
        raise ValueError("The hair mesh has no measurable crown width")
    origin = np.r_[.5 * (lo + hi), top - .328 * scale]
    # Fit deep drapes from the proximal crown, not their wide distal skirt.
    # Area, not an extremal tip or the length of one welded component, is
    # the evidence for using this tighter crown estimate.
    main_top = np.quantile(main[:, 2], .995)
    tri = vertices[triangles]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    z = (tri[..., 2].mean(axis=1) - origin[2]) / scale
    draped = area[z < -.55].sum() > .17 * area.sum()
    if draped:
        for _ in range(6):
            cap = main[main[:, 2] >= main_top - .36 * scale]
            width = np.diff(np.quantile(cap[:, :2], (.01, .99), axis=0), axis=0).mean()
            scale = .35 * scale + .65 * width / .68
        apex = main[main[:, 2] >= main_top - .21 * scale]
        origin = np.r_[np.median(apex[:, :2], axis=0), main_top - .37 * scale]
    if head_points is not None:
        distance = (head_points - origin) / scale
        band = head_points[(abs(distance[:, 2]) < .12) & (np.hypot(distance[:, 0], distance[:, 1]) < .56)]
        if len(band) >= 6:
            lo, hi = np.quantile(band[:, :2], (.05, .95), axis=0)
            origin[:2] += .45 * np.clip(.5 * (lo + hi) - origin[:2], -.12 * scale, .12 * scale)

    scores = _opening_scores(_tree((vertices - origin) / scale, triangles)) if requested_axis == "AUTO" else {}
    front = _select_front(scores) if scores else requested_axis

    # The crown silhouette includes the fringe; center the bed slightly behind it.
    origin[:2] += (.055 if draped else -.04) * scale * np.array((np.cos(_FRONTS[front]), np.sin(_FRONTS[front])))
    return CanonicalFrame(origin, scale, front), scores, bool(draped)


@contextmanager
def _canonical_bmesh(evaluated, frame):
    bm = bmesh.new()
    try:
        bm.from_mesh(evaluated.data)
        provenance = bm.faces.layers.int.new(_SOURCE_POLYGON)
        for f in bm.faces:
            f[provenance] = f.index
        transform = np.asarray(evaluated.matrix_world, dtype=np.float64)
        mapping = np.eye(4)
        linear = frame.axes.T / frame.scale_to_canon
        mapping[:3, :3] = linear @ transform[:3, :3]
        mapping[:3, 3] = linear @ (transform[:3, 3] - frame.origin_world)
        bm.transform(Matrix(mapping.tolist()))
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
        if np.linalg.det(mapping[:3, :3]) < 0.:
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) != 3])
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_area() < 1e-12], context="FACES_ONLY")
        if not bm.faces:
            raise ValueError(f"{evaluated.name}: no usable faces remain after welding")
        bm.normal_update()
        bm.verts.index_update()
        bm.faces.index_update()
        yield bm
    finally:
        bm.free()


def _polygon_ids(bm):
    layer = bm.faces.layers.int[_SOURCE_POLYGON]
    return np.array([f[layer] for f in bm.faces], dtype=np.int32)


def _uv_island_data(evaluated):
    """Return polygon UV-island labels without making UV seams geometry seams."""
    mesh = evaluated.data
    layer = next((uv for uv in mesh.uv_layers if uv.active_render), mesh.uv_layers.active)
    if layer is None or not len(mesh.polygons):
        return None
    parent = np.arange(len(mesh.polygons), dtype=np.int32)

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    # Build the face-edge table with Blender's bulk property access. The old
    # dict-of-sets plus combinations pass was quadratic on high-density GLBs,
    # even though only sorted shared-edge runs are needed here.
    face_count = len(mesh.polygons)
    loop_count = len(mesh.loops)
    loop_start = np.empty(face_count, dtype=np.int32)
    loop_total = np.empty(face_count, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", loop_start)
    mesh.polygons.foreach_get("loop_total", loop_total)
    vertex_index = np.empty(loop_count, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", vertex_index)
    uv_flat = np.empty(2 * loop_count, dtype=np.float64)
    layer.data.foreach_get("uv", uv_flat)
    uv = uv_flat.reshape(-1, 2)

    polygon_area = np.empty(face_count, dtype=np.float64)
    mesh.polygons.foreach_get("area", polygon_area)
    polygon_triangles = np.maximum(loop_total - 2, 1).astype(np.int32)

    edge_face = np.repeat(np.arange(face_count, dtype=np.int32), loop_total)
    edge_loop = np.arange(loop_count, dtype=np.int32)
    edge_start = np.repeat(loop_start, loop_total)
    edge_width = np.repeat(loop_total, loop_total)
    edge_offset = edge_loop - edge_start
    next_loop = edge_start + (edge_offset + 1) % np.maximum(edge_width, 1)
    raw_vertices = np.column_stack((vertex_index, vertex_index[next_loop]))
    edge_vertices = np.sort(raw_vertices, axis=1)
    edge_uv = np.stack((uv[edge_loop], uv[next_loop]), axis=1)
    flip = raw_vertices[:, 0] > raw_vertices[:, 1]
    edge_uv[flip] = edge_uv[flip][:, ::-1]

    order = np.lexsort((edge_vertices[:, 1], edge_vertices[:, 0]))
    if len(order) > 1:
        same_edge = np.all(edge_vertices[order[:-1]] == edge_vertices[order[1:]], axis=1)
        a = order[:-1][same_edge]
        b = order[1:][same_edge]
        different_face = edge_face[a] != edge_face[b]
        uv_match = np.max(np.linalg.norm(edge_uv[a] - edge_uv[b], axis=-1), axis=-1) <= 2e-5
        for fa, fb in zip(edge_face[a[different_face & uv_match]], edge_face[b[different_face & uv_match]]):
            union(int(fa), int(fb))

    roots = np.asarray([find(i) for i in range(len(parent))], dtype=np.int32)
    compact = {root: i for i, root in enumerate(sorted(set(roots.tolist())))}
    labels = np.asarray([compact[root] for root in roots], dtype=np.int32)
    area = np.bincount(labels, weights=polygon_area, minlength=len(compact))
    triangles = np.bincount(labels, weights=polygon_triangles, minlength=len(compact)).astype(np.int32)
    return labels, area, triangles, layer.name


def _main_points(source, vertices):
    rough = CanonicalFrame(vertices.mean(axis=0), float(np.ptp(vertices, axis=0).max()), "POS_X")
    with _canonical_bmesh(source, rough) as bm:
        components = _components(bm)
        normalized = np.array([tuple(v.co) for v in bm.verts])
        main = normalized[components[0][0]] * rough.scale_to_canon + rough.origin_world
    return main


def _measure_frame(source, vertices, triangles, head_points, axis):
    return _frame(vertices, triangles, head_points, axis, _main_points(source, vertices))


def _refine_crown_frame(vertices, triangles, frame):
    """Only move an ill-supported pivot, measuring the crown at every trial."""
    points = frame.to_canonical(vertices)
    tree = _tree(points, triangles)
    directions = _disk_directions(_disk_grid(7, 40)[0])
    prior = 1. / np.linalg.norm(directions / (.275, .268, .341), axis=1)

    def loss(center, scale):
        hits = np.array([tree.ray_cast(c, -d, .54 * scale)[3]
                         for c, d in zip(center + .66 * scale * directions, directions)], dtype=float)
        residual = np.nan_to_num(.66 - hits / scale - prior, nan=.22)
        return float(np.minimum(abs(residual), .22).mean())

    initial = loss(np.zeros(3), 1.)
    if initial <= .096:
        return frame
    best = initial, np.zeros(3), 1.
    for scale in (1., 1.20, 1.42, 1.67, 1.90):
        for x in (-.76, -.56, -.36, -.16, 0., .16):
            for y in (-.10, 0., .10):
                center = np.array((x, y, -.31 * (scale - 1.)))
                score = loss(center, scale) + .010 * abs(x) + .009 * (scale - 1.)
                if score < best[0]:
                    best = score, center, scale
    return CanonicalFrame(frame.origin_world + frame.scale_to_canon * (best[1] @ frame.axes.T),
                          best[2] * frame.scale_to_canon, frame.front_axis)


def _cascade_geometry(source, frame, config, detect_insert=False, solids=None):
    with _canonical_bmesh(source, frame) as bm:
        points = np.array([tuple(v.co) for v in bm.verts])
        tris = np.array([tuple(v.index for v in f.verts) for f in bm.faces], np.int32)
        groups = _components(bm)
        provenance = _polygon_ids(bm)
        insert = _convex_insert(points, tris, groups, solids) if detect_insert and config.exclude_cavity_lining else None
        patches, accessories, rejected, inner, neck = _cascade_source(
            points, tris, groups, config, anatomy=insert, provenance=provenance)
        excluded = provenance[insert] if insert is not None else np.empty(0, np.int32)
    return (patches, accessories, rejected, inner, neck, points, len(tris), None), excluded


def _measure_source(source, vertices, triangles, head_points, config):
    gathered = _measure_gathered(source, vertices, config)
    if gathered is not None:
        return gathered
    axis = config.front_axis
    solids = []
    main = _main_points(source, vertices)
    links = list(_base_color_links(source.data)) if config.exclude_cavity_lining or config.separate_accessories else []
    if links:
        frame, _, cascade = _frame(vertices, triangles, head_points, "POS_X", main)
        if cascade:
            pivot = CanonicalFrame(frame.origin_world - (.055 * frame.scale_to_canon, 0., 0.),
                                   frame.scale_to_canon, "POS_X")
            with _canonical_bmesh(source, pivot) as bm:
                points = np.array([v.co[:] for v in bm.verts])
                faces = list(bm.faces)
                tris = np.array([[v.index for v in f.verts] for f in faces], np.int32)
                core, neutral, transition, sampled = _color_evidence(bm, links)
                area = np.array([f.calc_area() for f in faces])
                if area[sampled & ~transition].sum() > .15 * area.sum() and core.any():
                    p = points[tris].mean(axis=1)
                    normals = np.array([f.normal[:] for f in faces])
                    anatomy, facing, center = _face_plug(bm, p, normals, area, core, neutral, transition)
                    if not config.exclude_cavity_lining:
                        anatomy[:] = False
                        facing, center = None, np.zeros(3)
                    band = np.zeros(len(tris), dtype=bool)
                    if config.separate_accessories:
                        band_axis = facing or (axis if axis != "AUTO" else
                                               _select_front(_opening_scores(_tree(points, tris))))
                        band = _crown_band(p, area, core, neutral, band_axis, anatomy)
                    if anatomy.any() or band.any():
                        exterior = _tree(points, tris[~(anatomy | band)])
                        if facing is not None and head_points is None:
                            center, aperture = _supported_pivot(exterior, center, facing)
                        else:
                            center, aperture = np.zeros(3), _opening_scores(exterior)
                        scores = aperture if axis == "AUTO" else {}
                        # A proved facial surface is directional evidence; ray
                        # depth is only an aperture heuristic (e.g. long bangs).
                        front = (facing or _select_front(scores)) if scores else axis
                        angle = _FRONTS[front]
                        center += .055 * np.array((np.cos(angle), np.sin(angle), 0.))
                        frame = CanonicalFrame(pivot.origin_world + center * pivot.scale_to_canon,
                                               pivot.scale_to_canon, front)
                        points = (points - center) @ frame.axes
                        provenance = _polygon_ids(bm)
                        components = _components(bm)
                        if config.exclude_cavity_lining:
                            anatomy |= _convex_insert(points, tris, components, solids)
                            band &= ~anatomy
                        geometry = _cascade_source(points, tris, components, config, anatomy, band, provenance)
                        evidence = dict(material_anatomy_axis=facing, material_anatomy_triangles=int(anatomy.sum()),
                                        material_band_triangles=int(band.sum()), flow_mode="DRAPE",
                                        _anatomy_polygons=provenance[anatomy], _insert_solids=tuple(solids))
                        return frame, scores, True, (*geometry, points, len(tris), None), evidence
    frame, scores, draped = _frame(vertices, triangles, head_points, axis, main)
    if draped and head_points is None:
        frame = _refine_crown_frame(vertices, triangles, frame)
    geometry, excluded = _cascade_geometry(source, frame, config, detect_insert=True, solids=solids)
    patches, accessories = geometry[:2]
    all_area = sum(p.area for p in patches)
    dominance = max(p.area for p in patches) / max(all_area, 1e-12) if patches else 0.
    compact = (not draped and dominance > .50 and
               np.quantile(frame.to_canonical(vertices)[:, 2], .02) > -.53 and not len(excluded))
    if compact or (not draped and _compact_bun(_component_shapes(patches)) is not None):
        return frame, scores, False, None, {"flow_mode": "COMPACT_SHELL"}
    inherited_drape = draped and bool(accessories) and not len(excluded)
    return frame, scores, True, geometry, dict(flow_mode="DRAPE" if inherited_drape else "CONNECTED",
                                              excluded_face_insert_triangles=int(len(excluded)),
                                               _anatomy_polygons=excluded, _insert_solids=tuple(solids))


@dataclass(frozen=True)
class Patch:
    component: int
    index: int
    vertices: np.ndarray
    indices: np.ndarray
    area: float
    accessory_kind: int = -1
    source_polygons: np.ndarray | None = None

    @property
    def triangles(self):
        return self.vertices[self.indices]


@dataclass(frozen=True)
class GatheredAttachment:
    component: int
    contact: np.ndarray


@dataclass(frozen=True)
class GatheredCrown:
    components: tuple[int, ...]
    attachments: tuple[GatheredAttachment, ...]


def _gathered_crown(points, tris, components):
    """Require a broad bridge between two rising, long, unilateral shells.

    A pair of low side drapes is not evidence of a gathered crown. Compare
    contact height to the intervening shell, not the global top (which can
    be a narrow tuft), and prove proximity to that shell on both sides.
    """
    clouds = [points[ids] for ids, _ in components]
    face_ids = [np.array([f.index for f in faces]) for _, faces in components]
    areas = np.array([sum(f.calc_area() for f in faces) for _, faces in components])
    lo, hi = np.quantile(points[:, :2], (.015, .985), axis=0)
    mid, span = .5 * (lo + hi), hi - lo
    large = np.flatnonzero(areas >= .14 * areas.max())
    # Test complete shells first. If the dome is split into sculpted leaves,
    # also test adjacent compact pieces that can form a traversable crown.
    enough = np.flatnonzero(areas >= .04 * areas.max())
    single = [(int(i),) for i in sorted(enough, key=lambda i: -areas[i])]
    compact = [int(i) for i in enough if np.ptp(clouds[i][:, 2]) < .56 * np.ptp(points[:, 2])]
    unions = []
    for i, j in combinations(compact, 2):
        a, b = clouds[i], clouds[j]
        width = np.ptp(np.concatenate((a, b)), axis=0).max()
        separation = np.maximum(a.min(axis=0) - b.max(axis=0), b.min(axis=0) - a.max(axis=0))
        if np.linalg.norm(np.maximum(separation, 0.)) <= .12 * width:
            unions.append((i, j))
    for cap in (*single, *sorted(unions, key=lambda c: -(areas[c[0]] + areas[c[1]]))):
        shell = np.concatenate([clouds[i] for i in cap])
        low, high = np.quantile(shell, (.01, .99), axis=0)
        center = .5 * (low + high)
        widths = high[:2] - low[:2]
        width = widths.mean()
        top = np.quantile(shell[:, 2], .995)
        if (width <= 0. or widths.min() < .62 * widths.max() or
                np.any(abs(center[:2] - mid) > .22 * span) or
                not .70 * width < high[2] - low[2] < 1.65 * width):
            continue
        tree = _tree(points, tris[np.concatenate([face_ids[i] for i in cap])])
        for lateral in (0, 1):
            pair = {}
            for i in large:
                if i in cap:
                    continue
                v = clouds[i]
                dz = v[:, 2] - top
                if np.quantile(dz, .05) > -1.90 * width or np.quantile(dz, .99) < -.14 * width:
                    continue
                u = v[:, lateral] - center[lateral]
                side = 1 if np.median(u) > 0. else -1
                u *= side
                if np.quantile(u, .04) < .19 * width or np.quantile(u, .65) < .61 * width:
                    continue
                upper = dz > -.39 * width
                if upper.sum() < 12:
                    continue
                inward = np.quantile(u[upper], .025)
                near = upper & (u <= inward + .040 * width)
                contact = np.median(v[near], axis=0)
                distal = upper & (u > inward + .17 * width)
                gap = tree.find_nearest(contact)[3]
                if (distal.sum() < 10 or gap > .095 * width or
                        np.quantile(v[distal, 2], .92) - contact[2] < .075 * width or
                        not .27 * width < side * (contact[lateral] - center[lateral]) < .69 * width):
                    continue
                if side not in pair or areas[i] > areas[pair[side].component]:
                    pair[side] = GatheredAttachment(int(i), contact)
            if len(pair) == 2:
                # Tie positions interpolate the shell center only in the
                # transverse dimension. Their rearward sweep isn't the pivot.
                center[lateral] = .75 * center[lateral] + .25 * (.5 * (pair[-1].contact + pair[1].contact))[lateral]
                origin = np.r_[center[:2], top - .56 * width]
                # A union of adjacent fringe or decorative pieces does not
                # qualify without continuous upward support between the ties.
                s = width / .68
                theta, phi = np.meshgrid((.05, .22, .40, .55), np.arange(12) * tau / 12., indexing="ij")
                rays = polar_vectors(theta, phi).reshape(-1, 3)
                coverage = []
                for d in rays:
                    _, n, _, hit = tree.ray_cast(origin + .58 * s * d, -d, .39 * s)
                    coverage.append(hit is not None and np.dot(n, d) > .16)
                if np.mean(coverage) >= .80:
                    return origin, s, lateral, GatheredCrown(cap, tuple(pair.values()))
    return None


def _gathered_opening(canon, triangles, candidates):
    # Start high enough to see a short nape. A column below both hems is not
    # directional evidence; incidence suppresses grazing intersections.
    theta, offsets = np.meshgrid(np.deg2rad(np.linspace(83, 147, 17)),
                                 np.deg2rad(np.linspace(-30, 30, 15)), indexing="ij")
    scores = {}
    for axis in candidates:
        points = canon @ CanonicalFrame(np.zeros(3), 1., axis).axes
        insert = _embedded_face_insert(points, triangles)
        tree = _tree(points, triangles[~insert])
        vectors = polar_vectors(theta, offsets).reshape(-1, 3)
        coverage = []
        for d in vectors:
            _, normal, _, length = tree.ray_cast(.59 * d, -d, .40)
            incidence = np.dot(d, normal) if length is not None else 0.
            coverage.append(quintic((incidence - .20) / .58))
        scores[axis] = float(1. - np.average(np.reshape(coverage, theta.shape), weights=np.cos(1.4 * offsets)**2))
    return scores


def _embedded_face_insert(points, tris):
    """Detect a broad central anterior plate *inside* the cranial envelope.

    Low saturation is not evidence. Recess, coherent anterior flux, centered
    width and area must all agree before removing an insert and its back wall.
    """
    t = points[tris]
    p = t.mean(axis=1)
    x, y, z = p.T
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = .5 * np.linalg.norm(n, axis=1)
    front = unit(n)[:, 0]
    recess = (x > .055) & (x < .285) & (abs(y) < .25) & (z > -.52) & (z < .105)
    # A plate has significant cross-midline coverage, including lower down;
    # the legitimate crown closes only above this bay and locks skirt its sides.
    core = recess & (front > .72) & (np.linalg.norm(p, axis=1) < .375)
    mask = np.zeros(len(tris), dtype=bool)
    if area[core & (abs(y) < .12) & (z < -.065)].sum() < .018 or area[core].sum() < .038:
        return mask
    ap = area[core]
    if (abs(np.average(y[core], weights=ap)) > .055 or
            _area_quantile(y[core], ap, .10) > -.086 or _area_quantile(y[core], ap, .90) < .086 or
            _area_quantile(z[core], ap, .85) - _area_quantile(z[core], ap, .15) < .13):
        return mask
    basis = np.column_stack((np.ones(core.sum()), y[core], z[core]))
    weight = np.sqrt(ap)
    fit, *_ = np.linalg.lstsq(basis * weight[:, None], x[core] * weight, rcond=None)
    slip = abs(x[core] - basis @ fit)
    # The lower bowl of the real nape also crosses the mask's radial band
    # if the tentative frame is reversed. Its steep slope is not a plate.
    if np.linalg.norm(fit[1:]) > .47 or _area_quantile(slip, ap, .90) > .035:
        return mask
    # Complete the doubled wall only inside the measured bay. This cannot
    # absorb a foreground fringe or the lateral ends of an attached plate.
    lo, hi = p[core].min(axis=0), p[core].max(axis=0)
    limits = np.array((.026, .023, .027))
    plate = fit[0] + fit[1] * y + fit[2] * z
    mask = ((p >= lo - limits) & (p <= hi + limits)).all(axis=1) & (abs(x - plate) < .047)
    return mask


def _measure_gathered(source, vertices, config):
    scale = float(np.ptp(vertices, axis=0).max())
    if scale <= 0.:
        return None
    rough = CanonicalFrame(vertices.mean(axis=0), scale, "POS_X")
    with _canonical_bmesh(source, rough) as bm:
        points = np.array([tuple(v.co) for v in bm.verts])
        tris = np.array([[v.index for v in f.verts] for f in bm.faces], np.int32)
        components = _components(bm)
        found = _gathered_crown(points, tris, components)
        if found is None:
            return None
        origin, width_scale, lateral, gathered = found
        canon = (points - origin) / width_scale
        crown_faces = np.array([f.index for i in gathered.components for f in components[i][1]])
        axial = ("POS_Y", "NEG_Y") if lateral == 0 else ("POS_X", "NEG_X")
        axis = config.front_axis
        scores = _gathered_opening(canon, tris[crown_faces], axial) if axis == "AUTO" else {}
        if scores:
            axis = _select_front(scores)
        elif axis not in axial:
            raise ValueError("The chosen front axis runs between the gathered attachments; use a perpendicular axis")
        frame = CanonicalFrame(rough.origin_world + origin * scale, width_scale * scale, axis)
        points = canon @ frame.axes
        gathered = GatheredCrown(gathered.components, tuple(sorted(
            (GatheredAttachment(a.component, ((a.contact - origin) / width_scale) @ frame.axes)
             for a in gathered.attachments), key=lambda a: a.contact[1])))

        insert = _embedded_face_insert(points, tris) if config.exclude_cavity_lining else np.zeros(len(tris), bool)
        remove = insert.copy()
        if config.exclude_cavity_lining:
            shell = points[tris[crown_faces]]
            center = shell.mean(axis=1)
            normal = unit(np.cross(shell[:, 1] - shell[:, 0], shell[:, 2] - shell[:, 0]))
            direction = unit(center)
            radius = np.linalg.norm(center, axis=1)
            tree = _tree(points, tris[crown_faces[~insert[crown_faces]]])
            inward = (radius < .46) & ((normal * direction).sum(axis=1) < -.43)
            for i in np.flatnonzero(inward):
                d = direction[i]
                _, n, _, length = tree.ray_cast(.58 * d, -d, .49)
                if length is not None and .006 < .58 - length - radius[i] < .10 and np.dot(n, d) > .45:
                    remove[crown_faces[i]] = True

        # Protect the measured cap and ties from the detached headwear test.
        protected = {*gathered.components, *(a.component for a in gathered.attachments)}
        density = sum(len(components[i][0]) for i in gathered.components) / sum(
            f.calc_area() for i in gathered.components for f in components[i][1])
        density *= width_scale**2
        patches, accessories = [], []
        provenance = _polygon_ids(bm)
        for i, (ids, faces) in enumerate(components):
            indices = np.array([f.index for f in faces if not remove[f.index]], dtype=np.intp)
            if not len(indices):
                continue
            kind = _accessory(points[ids], faces, density) if config.separate_accessories and i not in protected else -1
            patch = _patch(points, tris[indices], i, 0, kind, provenance[indices])
            (patches if kind < 0 else accessories).append(patch)
    evidence = dict(gathered_crown_components=list(gathered.components),
                    gathered_attachments={str(a.component): a.contact.tolist() for a in gathered.attachments},
                    excluded_face_insert_triangles=int(insert.sum()), flow_mode="GATHERED",
                    _anatomy_polygons=provenance[insert])
    return frame, scores, True, (patches, accessories, int(remove.sum()), None, None, points, len(tris), gathered), evidence


def _face_groups(faces, smooth=False):
    unseen = set(faces)
    for seed in faces:
        if seed not in unseen:
            continue
        unseen.remove(seed)
        stack, group = [seed], []
        while stack:
            f = stack.pop()
            group.append(f)
            for edge in f.edges:
                for other in edge.link_faces:
                    if other in unseen and (not smooth or f.normal.dot(other.normal) > _FOLD_COSINE):
                        unseen.remove(other)
                        stack.append(other)
        yield sorted(group, key=lambda f: f.index)


def _base_color_links(mesh):
    """Trace only Base Color sources whose sampling coordinates are known."""
    for index, material in enumerate(mesh.materials):
        if material is None or not material.use_nodes:
            continue
        output = material.node_tree.get_output_node("ALL")
        if output is None or not output.inputs["Surface"].is_linked:
            continue
        shader = output.inputs["Surface"].links[0].from_node
        if shader.type != "BSDF_PRINCIPLED" or not shader.inputs["Base Color"].is_linked:
            continue
        link = shader.inputs["Base Color"].links[0]
        node = link.from_node
        if link.from_socket.name != "Color" or node.mute:
            continue
        if node.type in {"VERTEX_COLOR", "ATTRIBUTE"}:
            name = node.layer_name if node.type == "VERTEX_COLOR" else node.attribute_name
            attr = mesh.color_attributes.get(name) if name else mesh.color_attributes.active_color
            if attr is not None and attr.domain in {"POINT", "CORNER"}:
                yield index, attr.domain, attr.name, attr.data_type
        elif node.type == "TEX_IMAGE" and node.image is not None:
            if node.projection != "FLAT" or node.interpolation not in {"Linear", "Closest"}:
                continue
            layer = next((uv for uv in mesh.uv_layers if uv.active_render), mesh.uv_layers.active)
            if node.inputs["Vector"].is_linked:
                uv_link = node.inputs["Vector"].links[0]
                uv_node = uv_link.from_node
                if uv_node.type == "UVMAP" and not uv_node.from_instancer:
                    layer = mesh.uv_layers.get(uv_node.uv_map) if uv_node.uv_map else layer
                elif uv_node.type != "TEX_COORD" or uv_link.from_socket.name != "UV" or uv_node.from_instancer:
                    continue
            image = node.image
            space = image.colorspace_settings.name
            if layer is not None and image.source in {"FILE", "GENERATED"} and (
                    space == "sRGB" or (image.is_float and space in {"Linear", "Linear Rec.709"})):
                yield index, "UV", layer.name, node


def _srgb_encode(rgb):
    rgb = np.clip(rgb, 0., 1.)
    return np.where(rgb < .0031308, 12.92 * rgb, 1.055 * rgb**(1. / 2.4) - .055)


def _srgb_decode(rgb):
    return np.where(rgb <= .04045, rgb / 12.92, ((np.maximum(rgb, 0.) + .055) / 1.055)**2.4)


def _image_pixels(image):
    w, h = image.size
    if not w or not h:
        return None
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape(h, w, -1)


def _uv_color(coords, node, pixels=None, *, linear=False):
    image = node.image
    if pixels is None:
        pixels = _image_pixels(image)
        if pixels is None:
            return None
    h, w = pixels.shape[:2]
    size = np.array((w, h))

    def texel(ij):
        if node.extension == "REPEAT":
            ix, iy = np.moveaxis(ij % size, -1, 0)
        elif node.extension == "MIRROR":
            folded = ij % (2 * size)
            ix, iy = np.moveaxis(np.minimum(folded, 2 * size - 1 - folded), -1, 0)
        else:
            ix, iy = np.moveaxis(np.clip(ij, 0, size - 1), -1, 0)
        value = pixels[iy, ix, :3]
        if linear and not image.is_float:
            value = _srgb_decode(value)
        if node.extension == "CLIP":
            value = np.where(((ij >= 0) & (ij < size)).all(axis=-1)[..., None], value, 0.)
        return value

    sample = coords * size
    if node.interpolation == "Closest":
        color = texel(np.floor(sample).astype(np.intp))
    else:
        sample -= .5
        base = np.floor(sample).astype(np.intp)
        x, y = np.moveaxis(sample - base, -1, 0)[..., None]
        color = ((1. - y) * ((1. - x) * texel(base) + x * texel(base + (1, 0))) +
                 y * ((1. - x) * texel(base + (0, 1)) + x * texel(base + (1, 1))))
    # Byte image pixels are in storage space; float image buffers are scene-linear.
    return _srgb_encode(color) if image.is_float and not linear else color


def _barycentric(point, triangles):
    origin = triangles[:, 0]
    a, b = np.moveaxis(triangles[:, 1:] - origin[:, None], 1, 0)
    p = point - origin
    aa, ab, bb, pa, pb = ((x*y).sum(axis=1) for x, y in ((a, a), (a, b), (b, b), (p, a), (p, b)))
    d = np.maximum(aa*bb - ab*ab, 1e-24)
    v, w = (bb*pa - ab*pb)/d, (aa*pb - ab*pa)/d
    weights = np.clip(np.column_stack((1. - v - w, v, w)), 0., 1.)
    return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)


def _source_color_slot(material, fallback):
    if material is None:
        return fallback
    if material.use_nodes:
        output = material.node_tree.get_output_node("ALL")
        surface = output.inputs["Surface"] if output else None
        if surface and surface.is_linked:
            shader = surface.links[0].from_node
            if shader.type == "BSDF_PRINCIPLED":
                return tuple(shader.inputs["Base Color"].default_value[:3])
    return tuple(material.diffuse_color[:3])


def sample_source_colors(context, source, frame, positions, fallback, provenance=None):
    """Bake evaluated Base Color in scene-linear RGB, independent of the scalp UVs."""
    evaluated = source.evaluated_get(context.evaluated_depsgraph_get())
    mesh = evaluated.data
    world, triangles = _mesh_snapshot(evaluated)
    vertices = frame.to_canonical(world)
    slots = np.empty(len(mesh.loop_triangles), np.int32)
    mesh.loop_triangles.foreach_get("material_index", slots)
    materials = list(mesh.materials) or [None]
    palette = np.asarray([_source_color_slot(m, fallback) for m in materials], np.float32)
    slots = np.minimum(slots, len(palette)-1)
    links = {index: (domain, name, node) for index, domain, name, node in _base_color_links(mesh)}
    attr = mesh.color_attributes.active_color
    if attr is not None and attr.domain in {"POINT", "CORNER"}:
        for index, material in enumerate(materials):
            if material is None:
                links.setdefault(index, (attr.domain, attr.name, attr.data_type))

    loops = np.empty_like(triangles)
    mesh.loop_triangles.foreach_get("loops", loops.ravel())
    if evaluated.matrix_world.to_3x3().determinant() < 0.:
        loops = loops[:, ::-1]
    fields = {}
    image_cache = {}
    for index, (domain, name, node) in links.items():
        if domain == "UV":
            samples = np.empty((len(mesh.loops), 2), np.float32)
            mesh.uv_layers[name].uv.foreach_get("vector", samples.ravel())
            if node.image not in image_cache:
                image_cache[node.image] = _image_pixels(node.image)
            pixels = image_cache[node.image]
            if pixels is not None:
                fields[index] = samples, loops, node, pixels
        else:
            attribute = mesh.color_attributes[name]
            samples = np.empty((len(attribute.data), 4), np.float32)
            attribute.data.foreach_get("color", samples.ravel())
            fields[index] = samples[:, :3], triangles if domain == "POINT" else loops, None, None

    colors = np.ones((*positions.shape[:-1], 4), np.float32)
    flat = colors.reshape(-1, 4)
    if not fields and len(palette) == 1:
        flat[:, :3] = palette[0]
        return colors, ()

    kept = np.arange(len(triangles)) if provenance is None else provenance.exterior_triangles
    surface = _tree(vertices, triangles[kept])
    nearest = surface.find_nearest
    paths = positions.reshape(-1, 3)
    for start in range(0, len(flat), 32768):
        path = paths[start:start+32768] / frame.scale_to_canon
        hits = [nearest(p) for p in path.tolist()]
        ids = kept[np.fromiter((hit[2] for hit in hits), np.intp, count=len(hits))]
        material_ids = slots[ids]
        result = palette[material_ids].copy()
        if fields:
            closest = np.array([hit[0][:] for hit in hits])
            for index, (samples, indices, node, pixels) in fields.items():
                mask = material_ids == index
                if not mask.any():
                    continue
                picked = ids[mask]
                weight = _barycentric(closest[mask], vertices[triangles[picked]])
                value = np.einsum("ij,ijk->ik", weight, samples[indices[picked]])
                result[mask] = value if node is None else _uv_color(value, node, pixels, linear=True)
        flat[start:start+len(path), :3] = np.nan_to_num(result, nan=0., posinf=1., neginf=0.).clip(0., 1.)
    return colors, tuple(sorted(fields))


def _color_evidence(bm, links):
    bary = np.array(((1/3, 1/3, 1/3), (.60, .20, .20), (.20, .60, .20), (.20, .20, .60)))
    evidence = np.zeros((4, len(bm.faces)), dtype=bool)
    for index, domain, name, source in links:
        faces = [f for f in bm.faces if f.material_index == index]
        if not faces:
            continue
        if domain == "UV":
            layer = bm.loops.layers.uv.get(name)
            if layer is None:
                continue
            uv = np.array([[loop[layer].uv[:] for loop in f.loops] for f in faces])
            color = _uv_color(bary @ uv, source)
            if color is None:
                continue
        else:
            layers = bm.verts.layers if domain == "POINT" else bm.loops.layers
            layer = (layers.float_color if source == "FLOAT_COLOR" else layers.color).get(name)
            if layer is None:
                continue
            rgb = np.array([[item[layer][:3] for item in (f.verts if domain == "POINT" else f.loops)]
                            for f in faces])
            if source == "BYTE_COLOR":
                # BMesh exposes byte color storage values, not linear RGB.
                rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
            color = _srgb_encode(bary @ rgb)
        ids = [f.index for f in faces]
        low, high = color.min(axis=-1), color.max(axis=-1)
        evidence[:, ids] = [((low > floor) & (low > (1. - saturation) * high)).sum(axis=1) >= 3
                            for floor, saturation in ((.48, .23), (.30, .33), (.21, .46), (.0, 1.))]
    return evidence


def _area_quantile(values, area, fraction):
    order = np.argsort(values)
    cumulative = np.cumsum(area[order])
    return values[order[np.searchsorted(cumulative, fraction * cumulative[-1])]]


def _face_plug(bm, p, normals, area, core, neutral, transition):
    # The plug can lie *behind* the initial crown pivot. Use its integrated
    # outward normal, not its position or a top tuft, as directional evidence.
    z = p[:, 2]
    possible = neutral & (z > -1.04) & (z < .25) & (np.linalg.norm(p[:, :2], axis=1) < .74)
    candidates = []
    for faces in _face_groups([f for f in bm.faces if possible[f.index]]):
        ids = np.array([f.index for f in faces])
        a = area[ids]
        if a.sum() < .048 or a[core[ids]].sum() < .012 or a[z[ids] > -.23].sum() < .016:
            continue
        flux = a @ normals[ids, :2]
        dim = int(np.argmax(abs(flux)))
        side = 1 - dim
        if (abs(flux[dim]) < max(.22 * a.sum(), 1.35 * abs(flux[side])) or
                abs(a @ p[ids, side] / a.sum()) > .19 or np.ptp(p[ids, 2]) < .22 or
                np.ptp(p[ids, side]) < .115):
            continue
        candidates.append((ids, dim, np.sign(flux[dim]), abs(flux[dim])))
    mask = np.zeros(len(p), dtype=bool)
    if not candidates:
        return mask, None, np.zeros(3)
    seed, dim, sign, _ = max(candidates, key=lambda entry: entry[-1])
    direction = np.zeros(3)
    direction[dim] = sign
    depth, side = p @ direction, p[:, 1 - dim]
    level = _area_quantile(depth[seed], area[seed], .5)
    cluster = np.concatenate([ids for ids, d, s, _ in candidates if (d, s) == (dim, sign) and
                              abs(_area_quantile(depth[ids], area[ids], .5) - level) < .19])
    mask[cluster] = True
    lo, hi = p[cluster].min(axis=0), p[cluster].max(axis=0)
    # Complete the shadowed/antialiased edges only inside the measured bay.
    margin = np.full(3, .050)
    margin[dim] = .080  # collapsed faces and the back of a double-walled plug
    mask |= transition & ((p >= lo - margin) & (p <= hi + margin)).all(axis=1)
    front = next(axis for axis, angle in _FRONTS.items()
                 if np.dot(direction[:2], (np.cos(angle), np.sin(angle))) > .99)
    facing = cluster[(normals[cluster] @ direction > .50) & (z[cluster] > -.41)]
    if not len(facing):
        facing = cluster
    # Place the aperture rays behind the actual forehead/cheeks, not in front
    # of them when a swept fringe or an ahoge dominates the crown bounds.
    shift = (_area_quantile(depth[facing], area[facing], .72) - .235) * direction
    shift[1 - dim] = np.clip(_area_quantile(side[cluster], area[cluster], .5), -.09, .09)
    return mask, front, shift


def _crown_band(p, area, core, neutral, axis, anatomy):
    # A band is a transverse, elevated arch in a shallow front/back strip,
    # not just a bright triangle, a pale fringe, or a pair of white ears.
    x, y, z = (p @ CanonicalFrame(np.zeros(3), 1., axis).axes).T
    upper = ~anatomy & (z > .075) & (abs(y) < .55) & (abs(x) < .40)
    sample = upper & core
    if area[sample].sum() < .09:
        return np.zeros(len(p), dtype=bool)
    middle = _area_quantile(x[sample], area[sample], .5)
    sample &= abs(x - middle) < .125
    sections = [sample & (y < -.16), sample & (abs(y) < .135), sample & (y > .16)]
    if min(area[s].sum() for s in sections) < .021:
        return np.zeros(len(p), dtype=bool)
    left, crest, right = (_area_quantile(z[s], area[s], .5) for s in sections)
    if crest < max(left, right) + .032:
        return np.zeros(len(p), dtype=bool)
    return upper & neutral & (abs(x - middle) < .15)


def _supported_pivot(exterior, anatomical, axis):
    # The scanned face locates the bay, but not necessarily the center of the
    # hair shell. Fit only along that displacement and score actual hair hits.
    axes = CanonicalFrame(np.zeros(3), 1., axis).axes
    disk, _ = _disk_grid(5, 32)
    directions = _disk_directions(disk) @ axes.T
    trials = []
    for fraction in np.linspace(0., 1., 7):
        origin = fraction * anatomical
        anchor = origin + .055 * axes[:, 0]
        supported = np.mean([exterior.ray_cast(anchor + .17 * d, d, .27)[0] is not None for d in directions])
        # Facing is independently proved. Here the near cavity locates its
        # pivot; distant walls are relevant only to deciding unknown facing.
        opening = _opening_scores(exterior, origin, local_fit=True)
        gap = opening[axis] - max(v for k, v in opening.items() if k != axis)
        trials.append((gap + supported - .10 * np.linalg.norm(origin), origin))
    origin = max(trials, key=lambda trial: trial[0])[1]
    return origin, _opening_scores(exterior, origin)


def _components(bm):
    """Welded vertex components; contour connectivity is computed on edges separately."""
    remaining = set(bm.verts)
    result = []
    for seed in bm.verts:
        if seed not in remaining:
            continue
        remaining.remove(seed)
        vertices, pending, faces = [], [seed], set()
        while pending:
            v = pending.pop()
            vertices.append(v.index)
            faces.update(v.link_faces)
            for edge in v.link_edges:
                other = edge.other_vert(v)
                if other in remaining:
                    remaining.remove(other)
                    pending.append(other)
        if faces:
            result.append((np.array(sorted(vertices)), sorted(faces, key=lambda f: f.index)))
    return sorted(result, key=lambda item: (-len(item[0]), item[0][0]))


def _convex_insert(points, tris, components, solids=None):
    """Exclude a nested solid only after observing its front and rear surfaces."""
    xyz = points[tris]
    p = xyz.mean(axis=1)
    cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    area = .5 * np.linalg.norm(cross, axis=1)
    normals = unit(cross)
    front = ((p[:, 0] > .09) & (abs(p[:, 1]) < .34) & (p[:, 2] > -.46) &
             (p[:, 2] < .22) & (normals[:, 0] > .20))
    removed = np.zeros(len(tris), dtype=bool)
    for _, faces in components:
        group = np.array([f.index for f in faces], dtype=np.intp)
        ix = group[front[group]]
        if len(ix) < 24 or not .055 < area[ix].sum() < .50 or area[ix].sum() < .32 * area[group].sum():
            continue
        q, n, w = p[ix], normals[ix], area[ix]
        a = np.column_stack((2. * q, np.ones(len(q))))
        sw = np.sqrt(w)
        fit = np.linalg.lstsq(a * sw[:, None], (q*q).sum(axis=1) * sw, rcond=None)[0]
        c = fit[:3]
        r = np.sqrt(max(0., fit[3] + c @ c))
        if not .15 < r < .37 or not .085 < c[0] < .42 or abs(c[1]) > .10 or not -.22 < c[2] < .12:
            continue
        radial = q - c
        good = (abs(np.linalg.norm(radial, axis=1) - r) < .075 * r) & ((unit(radial) * n).sum(axis=1) > .73)
        if w[good].sum() < .71 * w.sum():
            continue
        extent = np.ptp(np.quantile(q[good], (.05, .95), axis=0), axis=0)
        if np.min(extent[1:]) < .90 * r or extent[0] > 1.12 * r:
            continue
        radial_all = p[group] - c
        near_fit = abs(np.linalg.norm(radial_all, axis=1) - r) < .19 * r
        if area[group[near_fit]].sum() < .79 * area[group].sum():
            continue
        # A curved fringe can fit a sphere extremely well on its front. Its
        # thin lining faces inward and is not the other side of a solid head.
        radial_unit = unit(radial_all)
        outward = (radial_unit * normals[group]).sum(axis=1) > .67
        back_cap = near_fit & outward & (radial_unit[:, 0] < -.48)
        if area[group[back_cap]].sum() < .45 * r*r:
            continue
        local = _tree(points, tris[group])
        pick = np.flatnonzero(good & (n[:, 0] > .58))[::max(1, good.sum() // 100)]
        if len(pick) < 8:
            continue
        paired = []
        for point in q[pick]:
            hit, normal, _, distance = local.ray_cast(point - (.002, 0., 0.), (-1., 0., 0.), 2.2*r)
            paired.append(hit is not None and normal.x < -.43 and abs(distance - 2.*(point[0] - c[0])) < .32*r)
        if np.mean(paired) < .60:
            continue
        outer = np.ones(len(tris), dtype=bool)
        outer[group] = False
        if not outer.any():
            continue
        tree = _tree(points, tris[outer])
        pick = np.flatnonzero(good)[::max(1, good.sum() // 160)]
        q, n = q[pick], unit(radial[pick])
        contact = np.array([tree.find_nearest(point, .045)[0] is not None for point in q])
        nested = np.array([tree.ray_cast(point + .004 * d, d, .24)[0] is not None for point, d in zip(q, n)])
        if np.mean(contact | nested) > .23 and (nested.any() or np.mean(contact) > .47):
            # Preserve any unrelated fringe triangles welded to the solid.
            removed[group[near_fit]] = True
            if solids is not None:
                # Use the fit only after paired front/rear and nesting tests.
                # The extra radius covers the measured shell, not its forelock.
                radii = np.linalg.norm(points[np.unique(tris[group[near_fit & outward]])] - c, axis=1)
                solids.append(SphereBarrier(c, float(max(r, np.quantile(radii, .98)))))
    return removed


def _accessory(vertices, faces, baseline):
    span = np.ptp(vertices, axis=0)
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    center = np.median(vertices, axis=0)
    density = len(vertices) / sum(f.calc_area() for f in faces)
    if len(vertices) < 70 or density < 3.4 * baseline:
        return -1
    edges = {e for f in faces for e in f.edges}
    boundary = sum(e.is_boundary for e in edges) / len(edges)
    sharp = sum(e.is_manifold and e.calc_face_angle() > .7854 for e in edges) / len(edges)
    # A dense band must span the crown transversely, not just have small triangles.
    band = (len(vertices) > 450 and span[1] > .54 and span[0] < .30 * span[1] and
            lo[1] < -.16 < .16 < hi[1] and lo[2] > -.08 and center[2] > .17 and sharp > .08)
    lobe = (len(vertices) > 350 and boundary < .008 and sharp < .09 and .20 < span[2] < .42
            and span.min() > .19 and span.max() < .49 and abs(center[1]) > .33
            and -.32 < center[2] < -.04 and -.28 < center[0] < .08)
    ornament = (density > 10 * baseline and span.max() < .125 and span.min() > .022
                and span.min() > .36 * span.max() and boundary < .055 and sharp < .095
                and abs(center[1]) > .32 and -.14 < center[2] < .13 and abs(center[0]) < .20)
    return 0 if band else 1 if lobe else 2 if ornament else -1


def _patch(points, triangles, component, index, accessory_kind=-1, source_polygons=None):
    used, indices = np.unique(triangles, return_inverse=True)
    vertices, indices = points[used], indices.reshape(-1, 3)
    a, b, c = np.moveaxis(vertices[indices], 1, 0)
    area = .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    return Patch(component, index, vertices, indices, float(area), accessory_kind, source_polygons)


def _smart_uv_summary(uv_data, patches):
    if uv_data is None:
        return None, False
    labels, area, triangles, layer_name = uv_data
    used = np.concatenate([p.source_polygons for p in patches
                           if p.source_polygons is not None and len(p.source_polygons)]) if patches else np.empty(0, np.int32)
    used = used[(used >= 0) & (used < len(labels))]
    if not len(used):
        return dict(layer=layer_name, total_islands=int(len(area)), comp0_islands=0,
                    micro_islands=0, total_area=float(area.sum()), raw_confetti=False), False
    exterior = np.unique(labels[np.unique(used)])
    comp0_ids = np.concatenate([p.source_polygons for p in patches if p.component == 0 and
                                p.source_polygons is not None and len(p.source_polygons)])
    comp0_ids = comp0_ids[(comp0_ids >= 0) & (comp0_ids < len(labels))]
    comp0 = np.unique(labels[np.unique(comp0_ids)]) if len(comp0_ids) else np.empty(0, np.int32)
    total_area = float(max(area.sum(), 1e-12))
    micro = (area / total_area < .0025) | (triangles < 40)
    raw_confetti = len(comp0) > 600 or len(exterior) > 1500
    stats = dict(layer=layer_name, total_islands=int(len(area)), comp0_islands=int(len(comp0)),
                 exterior_islands=int(len(exterior)), micro_islands=int(micro.sum()),
                 total_area=total_area, raw_confetti=bool(raw_confetti))
    return stats, not raw_confetti


def _azimuth_span(points):
    phi = np.sort(np.arctan2(points[:, 1], points[:, 0]))
    return tau - np.diff(phi, append=phi[0] + tau).max()


def _cavity_face_mask(triangles, tree, ray_end, head_tree=None):
    """Identify inner lining faces using two independent visibility tests.

    ``outer_gap`` proves that another hair surface is visible beyond the face
    along the local core-to-surface ray.  ``core_los`` proves that the face is
    on the cavity side of that shell rather than being an exterior nape fold.
    The tests are intentionally face-local so a welded component can retain
    its real exterior locks while only the lining is peeled.
    """
    if not len(triangles):
        return np.zeros(0, dtype=bool)
    tri = np.asarray(triangles, dtype=np.float64)
    center = tri.mean(axis=1)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = .5 * np.linalg.norm(cross, axis=1)
    normal = unit(cross)
    radius = np.linalg.norm(center, axis=1)
    radial = unit(center)
    candidate = ((area > 1e-10) & (center[:, 2] > -1.20) & (center[:, 2] < .30) &
                 (radius < .72) & ((normal * radial).sum(axis=1) < -.16))
    mask = np.zeros(len(tri), dtype=bool)
    ids = np.flatnonzero(candidate)
    if not len(ids):
        return mask
    outer_gap = np.full(len(ids), -np.inf, dtype=np.float64)
    core_los = np.zeros(len(ids), dtype=bool)
    for j, i in enumerate(ids):
        direction = radial[i]
        hit, _, _, distance = tree.ray_cast(tuple((ray_end + .002) * direction),
                                             tuple(-direction), ray_end + .004)
        if hit is not None and distance is not None:
            outer_gap[j] = ray_end + .002 - distance - radius[i]
        origin = center[i] - .003 * direction
        limit = max(.10, min(.66, radius[i] - .035))
        if head_tree is not None:
            hit, _, _, distance = head_tree.ray_cast(tuple(origin), tuple(-direction), limit)
            core_los[j] = hit is not None and distance is not None and distance > .006
        else:
            hit, _, _, distance = tree.ray_cast(tuple(origin), tuple(-direction), limit)
            # A clean line toward the inferred head core may terminate at the
            # opposite cavity wall; only a near fold invalidates the LOS.
            core_los[j] = hit is None or distance is None or distance > .085
    enclosed = outer_gap > .022
    interior = core_los & (radius[ids] < .61)
    # Exterior rear/nape folds are allowed when they have an escape ray. This
    # keeps a long rear-facing lock from being mistaken for a neck lining.
    rear_escape = ((center[ids, 0] < -.025) & (center[ids, 2] < -.28) & (outer_gap < .062))
    mask[ids] = enclosed & interior & ~rear_escape
    return mask


def _cavity_lining(patch, tree, ray_end, head_tree=None):
    tri = patch.triangles
    a, b, c = np.moveaxis(tri, 1, 0)
    normals = np.cross(b - a, c - a)
    area = np.linalg.norm(normals, axis=1)
    center = tri.mean(axis=1)
    cumulative = np.cumsum(area)
    # Area sampling keeps the decision independent of dense local tessellation.
    ids = (np.searchsorted(cumulative, (np.arange(128) + .5) * cumulative[-1] / 128)
           if len(tri) > 128 else np.arange(len(tri)))
    center, normals = center[ids], normals[ids]
    weights = np.ones(len(ids)) if len(tri) > 128 else area
    radii = np.linalg.norm(center, axis=1)
    directions = unit(center)
    facing = np.sum(unit(normals) * directions, axis=1)
    shadow = np.zeros(len(ids))
    for i, (d, r) in enumerate(zip(directions, radii)):
        _, _, _, distance = tree.ray_cast(tuple(ray_end * d), tuple(-d), ray_end)
        if distance is not None:
            shadow[i] = ray_end - distance - r
    exposed = np.average(shadow < .012, weights=weights)
    inward = np.average(facing < -.28, weights=weights)
    enclosing = (_azimuth_span(center) > np.pi and exposed < .54 and np.median(shadow) > .042
                 and np.quantile(patch.vertices[:, 2], .95) < .215)
    # A long closed lock can have inward-facing folds unrelated to the cranial cavity.
    near_bed = np.average((center[:, 2] > -.37) & (radii < .43), weights=weights) > .68
    return enclosing or (near_bed and inward > .64 and exposed < .31)


def _source_patches(evaluated, frame, config):
    with _canonical_bmesh(evaluated, frame) as bm:
        points = np.array([tuple(v.co) for v in bm.verts])
        tris = np.array([tuple(v.index for v in f.verts) for f in bm.faces], np.int32)
        islands = _components(bm)
        accessory, retained = _partition_accessories(points, islands, config.separate_accessories)
        provenance = _polygon_ids(bm)
        def patch(group, component, index, kind=-1):
            ids = [f.index for f in group]
            return _patch(points, tris[ids], component, index, kind, provenance[ids])
        accessories = [patch(group, i, 0, kind) for i, kind, group in accessory]
        retained_faces = sorted((f for _, _, group in retained for f in group), key=lambda f: f.index)
        components = sorted(_face_groups(retained_faces), key=lambda group: -sum(f.calc_area() for f in group))
        canopy = _tree(points, tris[[f.index for f in components[0]]])
        retained_triangles = tris[[f.index for f in retained_faces]]
        full = _tree(points, retained_triangles)
        ray_end = float(np.linalg.norm(points[np.unique(retained_triangles)], axis=1).max() + .025)
        patches, cavity_triangles, rejected = [], [], 0
        for component, faces in enumerate(components):
            groups = list(_face_groups(faces, smooth=True))
            if component and sum(f.calc_area() for f in faces) < .035:
                groups = [faces]  # Preserve both sides of narrow disconnected locks.
            for index, group in enumerate(groups):
                p = patch(group, component, index)
                if component == 0 and (len(p.indices) < 29 or p.area < .0042 or np.ptp(p.vertices[:, 2]) < .18):
                    continue
                if p.area < .00012 or np.ptp(p.vertices, axis=0).max() < .028:
                    continue
                if config.exclude_cavity_lining and _cavity_lining(p, full, ray_end):
                    cavity_triangles.append(p.triangles)
                    rejected += len(p.triangles)
                    continue
                patches.append(p)
    return patches, accessories, rejected, canopy, full, ray_end, cavity_triangles


def _partition_accessories(points, components, enabled):
    density = len(components[0][0]) / sum(f.calc_area() for f in components[0][1])
    accessories, hair = [], []
    for i, (ids, faces) in enumerate(components):
        kind = _accessory(points[ids], faces, density) if enabled and i else -1
        if kind >= 0:
            accessories.append((i, kind, faces))
        else:
            hair.append((i, ids, faces))
    return accessories, hair


def _cascade_source(points, tris, components, config, anatomy=None, band=None, provenance=None):
    """Remove accessory islands and the merged anatomical stump before computing flow."""
    accessory, retained = _partition_accessories(points, components, config.separate_accessories)
    def patch(ids, component, kind=-1):
        return _patch(points, tris[ids], component, 0, kind, provenance[ids] if provenance is not None else None)
    accessories = [patch([f.index for f in group], i, kind) for i, kind, group in accessory]
    rejected = 0
    if anatomy is not None:
        removed = anatomy if band is None else anatomy | band
        # A welded face/neck plug can share the source component with valid
        # rear-facing nape locks. Preserve those exterior faces before either
        # the anatomy pass or the later cavity/plug mask sees them.
        xyz = points[tris]
        centers = xyz.mean(axis=1)
        normal = unit(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]))
        removed &= ~((normal[:, 0] < -.18) & (centers[:, 0] < -.06))
        if band is not None and band.any():
            accessories.append(patch(np.flatnonzero(band), len(components), 0))
        retained = [(i, ids, [f for f in group if not removed[f.index]]) for i, ids, group in retained]
        rejected = int(anatomy.sum())
    retained_tris = _tree(points, tris[[f.index for _, _, group in retained for f in group]])
    reach = float(np.linalg.norm(points, axis=1).max() + .03)
    hair, inset_shell, neck = [], None, None
    for index, _, faces in retained:
        ids = np.array([f.index for f in faces], dtype=np.intp)
        triangles = tris[ids]
        if len(triangles) and not index and config.exclude_cavity_lining:
            tri = points[triangles]
            centers = tri.mean(axis=1)
            x, y, z = centers.T
            normal = unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
            mask = _cavity_face_mask(tri, retained_tris, reach)
            # A coplanar downward interior cluster is evidence of a neck plug, not a lock.
            central = (x > -.29) & (x < .37) & (abs(y) < .32)
            floor_candidates = central & (z > -.68) & (z < -.29) & (normal[:, 2] < -.55)
            area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * .5
            h = np.arange(-.68, -.27, .022)
            bins, _ = np.histogram(z[floor_candidates], h, weights=area[floor_candidates])
            winner = int(np.argmax(bins))
            if bins[winner] > .018 and (anatomy is None or not anatomy.any()):
                floor = (h[winner] + h[winner+1]) * .5
                plug = central & (abs(z-floor) < .025) & (normal[:, 2] < -.68)
                footprint = centers[plug, :2]
                if len(footprint) >= 8 and np.all(np.ptp(footprint, axis=0) > .10):
                    lo, hi = np.quantile(footprint, (.035, .965), axis=0)
                    center, half = (lo + hi) * .5, (hi - lo) * .5
                    neck = (float(floor), float(center[0]), float(center[1]), *half.tolist())
                    # Remove only the measured floor itself. A broad oval
                    # expansion deletes rear-facing nape hair welded to the
                    # same component, which is not a cavity lining.
                    mask |= plug
            # The peeled sheet is open at the face/neck rim. Its rear-facing
            # exterior nape faces are valid hair, even when the cavity test
            # classifies their local winding as an interior wall.
            rear_nape = (normal[:, 0] < -.18) & (centers[:, 0] < -.06)
            mask &= ~rear_nape
            rejected += int(np.count_nonzero(mask))
            if mask.any():
                inset_shell = triangles[mask]
                ids = ids[~mask]
        if len(ids):
            hair.append(patch(ids, index))
    return hair, accessories, rejected, inset_shell, neck


def _basis(directions):
    x, y, z = directions.T
    xx = [np.ones_like(x), x, x*x, x*x*x, x*x*x*x]
    yy = [np.ones_like(y), y, y*y, y*y*y, y*y*y*y]
    return np.column_stack([xx[i] * yy[j] * (z if k else 1.) for i, j, k in _POWERS])


@dataclass(frozen=True)
class CranialBed:
    coefficients: np.ndarray
    inset: float
    neck_fit: tuple[float, float, float, float, float] | None = None
    crown_recess: float = 0.
    rear_relief: np.ndarray | None = None

    def cap_radius(self, directions):
        radii = np.einsum("ij,j->i", _basis(directions), self.coefficients) - self.inset
        if self.crown_recess:
            # A function of direction.z is regular through the pole. Fade into
            # the unchanged hairline without a circular step or slope break.
            z = directions[:, 2]
            radii -= self.crown_recess * quintic((z - cos(.64)) / (cos(.32) - cos(.64)))
        return radii

    def radius(self, theta, phi):
        rim = polar_limit(phi)
        t = np.maximum(theta - rim, 0.) / (np.pi - rim)
        edge = self.cap_radius(polar_vectors(np.minimum(theta, rim), phi))
        return edge - .056 * t*t * (3. - 2. * t)

    def _field(self, points):
        theta, phi, r = spherical(points)
        z = points[:, 2]
        neck = quintic((-.216 - z) / .090)
        floor, cx, cy, nx, ny = self.neck_fit or (-.61, -.033, 0., .075, .075)
        dx, dy = points[:, 0] - cx * neck, points[:, 1] - cy * neck
        rx = .220 + neck * (nx - .220) + (1 - neck) * .062 * quintic((dx + .047) / .16)
        ry = .225 + neck * (ny - .225)
        oval = (np.hypot(dx / rx, dy / ry) - 1.) * ry
        blend = 1. - (1. - quintic((theta - polar_limit(phi)) / .47)) * (1. - neck)
        cap = blend < 1.
        field = oval.copy()
        field[cap] = (blend[cap] * oval[cap] + (1. - blend[cap]) *
                      (r[cap] - self.cap_radius(polar_vectors(theta[cap], phi[cap]))))
        # End the inferred neck below the shoulders; it is not an infinite cylinder.
        floor = floor - z
        field += _positive(floor - field, .045)
        if self.rear_relief is not None:
            lateral = np.clip((points[:, 1] + .34)/.68, 0., 1.)*(self.rear_relief.shape[1]-1)
            height = np.clip((z + .36)/.49, 0., 1.)*(self.rear_relief.shape[0]-1)
            i, j = np.minimum(height.astype(int), self.rear_relief.shape[0]-2), np.minimum(lateral.astype(int), self.rear_relief.shape[1]-2)
            f, g = height-i, lateral-j
            fit = self.rear_relief
            correction = (1.-f)*((1.-g)*fit[i,j]+g*fit[i,j+1]) + f*((1.-g)*fit[i+1,j]+g*fit[i+1,j+1])
            field += correction * quintic((-points[:, 0]-.045)/.078)
        return field, blend, dx, dy, floor > field + .045

    def gap(self, points):
        return self._field(points.reshape(-1, 3))[0].reshape(points.shape[:-1])

    def keep_outside(self, points, margin):
        flat = points.reshape(-1, 3)
        ids = np.arange(len(flat))
        margins = np.broadcast_to(margin, points.shape[:-1]).reshape(-1)
        for _ in range(8):
            gap, blend, dx, dy, below = self._field(flat[ids])
            hit = gap < margins[ids]
            if not hit.any():
                break
            ids = ids[hit]
            p = flat[ids]
            radial = unit(p)
            radial[np.linalg.norm(p, axis=1) < 1e-10] = (0., 0., 1.)
            side = np.column_stack((dx[hit], dy[hit], np.zeros(len(ids))))
            side[np.hypot(side[:, 0], side[:, 1]) < 1e-10] = (-1., 0., 0.)
            direction = (1. - blend[hit, None]) * radial + blend[hit, None] * unit(side)
            direction[below[hit]] = (0., 0., -1.)
            flat[ids] = p + (1.22 * (margins[ids] - gap[hit]) + .00004)[:, None] * direction


@dataclass(frozen=True)
class HeadBarrier:
    tree: BVHTree
    lo: np.ndarray
    hi: np.ndarray

    def _box_distance(self, points):
        return np.linalg.norm(np.maximum(np.maximum(self.lo - points, points - self.hi), 0.), axis=1)

    def exit_ray(self, direction):
        ray = Vector(direction)
        start = Vector((0., 0., 0.))
        for _ in range(8):
            hit, normal, _, _ = self.tree.ray_cast(start, ray, .64 - start.length)
            if hit is None:
                break
            incidence = normal.dot(ray)
            if incidence > .055:
                return hit.dot(ray), incidence
            start = hit + .00012 * ray
            if start.length >= .64:
                break
        return None

    def gap(self, points, limit=.075):
        """Signed nearest-triangle distance, or an exterior lower bound far from the mesh."""
        flat = points.reshape(-1, 3)
        distance = self._box_distance(flat)
        for i in np.flatnonzero(distance < limit):
            p = Vector(flat[i])
            hit, normal, _, d = self.tree.find_nearest(p)
            distance[i] = d if (p - hit).dot(normal) >= 0. else -d
        return distance.reshape(points.shape[:-1])

    def keep_outside(self, points, margin):
        flat = points.reshape(-1, 3)
        margins = np.broadcast_to(margin, points.shape[:-1]).reshape(-1)
        for i in np.flatnonzero(self._box_distance(flat) < margins):
            p = Vector(flat[i])
            for _ in range(5):
                hit, normal, _, distance = self.tree.find_nearest(p)
                delta = p - hit
                inside = delta.dot(normal) < 0.
                if not inside and distance >= margins[i] - 1e-7:
                    break
                direction = normal if distance < 1e-7 else delta * ((-1. if inside else 1.) / distance)
                p = hit + (float(margins[i]) + .00004) * direction
            flat[i] = p


@dataclass(frozen=True)
class SphereBarrier:
    center: np.ndarray
    radius: float

    def gap(self, points):
        return np.linalg.norm(points - self.center, axis=-1) - self.radius

    def exit_ray(self, direction):
        along = float(np.dot(self.center, direction))
        delta = self.radius**2 - (self.center @ self.center - along**2)
        if delta > 0. and along + np.sqrt(delta) > 0.:
            depth = float(np.sqrt(delta))
            return along + depth, max(.055, depth / self.radius)
        return None

    def keep_outside(self, points, margin):
        delta = points - self.center
        length = np.linalg.norm(delta, axis=-1)
        target = self.radius + np.broadcast_to(margin, length.shape)
        need = length < target
        normal = unit(delta[need])
        normal[length[need] < 1e-10] = (0., 0., 1.)
        points[need] = self.center + (target[need] + .00004)[:, None] * normal


@dataclass(frozen=True)
class SolidUnion:
    solids: tuple[HeadBarrier | SphereBarrier, ...]

    def gap(self, points):
        return np.minimum.reduce([solid.gap(points) for solid in self.solids])

    def exit_ray(self, direction):
        return max((hit for solid in self.solids if (hit := solid.exit_ray(direction)) is not None),
                   default=None, key=lambda hit: hit[0])

    def keep_outside(self, points, margin):
        for _ in range(3):
            for solid in self.solids:
                solid.keep_outside(points, margin)
            if np.all(self.gap(points) >= np.asarray(margin) - .00002):
                break


def _mesh_tree(triangles):
    """Build a raw BVH for segment tests against an open peeled sheet."""
    if triangles is None or not len(triangles):
        return None
    tri = np.asarray(triangles, dtype=np.float64)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    good = np.linalg.norm(cross, axis=1) > 1e-9
    tri, cross = tri[good], cross[good]
    if not len(tri):
        return None
    vertices, faces = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    return BVHTree.FromPolygons(vertices.tolist(), faces.reshape(-1, 3).tolist(), all_triangles=True)


def _source_cavity_triangles(evaluated, frame, head_eval=None):
    with _canonical_bmesh(evaluated, frame) as bm:
        points = np.array([tuple(v.co) for v in bm.verts])
        triangles = np.array([tuple(v.index for v in f.verts) for f in bm.faces], np.int32)
        if not len(triangles):
            return np.empty((0, 3, 3), dtype=np.float64)
        tree = _tree(points, triangles)
        ray_end = float(np.linalg.norm(points, axis=1).max() + .03)
        head_tree = None if head_eval is None else _head_barrier(head_eval, frame).tree
        mask = _cavity_face_mask(points[triangles], tree, ray_end, head_tree)
        return points[triangles[mask]]


def _head_barrier(evaluated, frame):
    with _canonical_bmesh(evaluated, frame) as bm:
        # Closed islands admit coherent outward normals; open surfaces retain input winding.
        for group in _face_groups(list(bm.faces)):
            if all(edge.is_manifold for f in group for edge in f.edges):
                bmesh.ops.recalc_face_normals(bm, faces=group)
        points = np.array([tuple(v.co) for v in bm.verts if v.link_faces])
        tree = BVHTree.FromBMesh(bm)
    return HeadBarrier(tree, points.min(axis=0), points.max(axis=0))


def _radial_hit(tree, d, prior):
    ray = Vector(d)
    t = max(.085, prior - .095)
    stop = prior + .10
    best = None
    while t < stop:
        _, n, _, length = tree.ray_cast(t * ray, ray, stop - t)
        if length is None:
            break
        r = t + length
        incidence = abs(n.dot(ray))
        if incidence > .18:
            candidate = (abs(r - prior) + .023 * (1 - incidence) + .20 * max(r - prior, 0.), r, incidence)
            if best is None or candidate < best:
                best = candidate
        t = r + .00024
    return best


def _fit_bed(canopy, full, head, directions, inset):
    axes = np.column_stack((np.where(directions[:, 0] > 0., .276, .254),
                            np.full(len(directions), .264), np.full(len(directions), .331)))
    prior = 1. / np.linalg.norm(directions / axes, axis=1)
    observed, weights = prior.copy(), np.full(len(prior), .085)
    hair_hits, head_hits = 0, 0
    for i, (d, r) in enumerate(zip(directions, prior)):
        exit_hit = head.exit_ray(d) if head is not None else None
        if exit_hit is not None:
            observed[i], weights[i] = exit_hit[0], max(.35, exit_hit[1])
            head_hits += 1
            continue
        a, b = _radial_hit(canopy, d, r), _radial_hit(full, d, r)
        if a is not None and (b is None or a[0] < b[0] + .015):
            observed[i], weights[i] = a[1:]
            hair_hits += 1
        elif b is not None:
            observed[i], weights[i] = b[1], .55 * b[2]
            hair_hits += 1
    if hair_hits + head_hits < .12 * len(prior):
        raise ValueError("Too little cranial coverage to infer a scalp; supply an aligned head mesh")
    fit = _basis(directions)
    ridge = np.diag([.003 * (i + j + k)**4 for i, j, k in _POWERS])
    w = weights
    for _ in range(5):
        coeff = np.linalg.solve(fit.T @ (w[:, None] * fit) + ridge, fit.T @ (w * observed))
        error = fit @ coeff - observed
        w = weights * np.minimum(1., .015 / np.maximum(abs(error), 1e-8)) * np.where(error > 0., 1.45, 1.)
    return CranialBed(coeff, inset), hair_hits, head_hits


def _recess_crown(bed, exterior, directions, reach):
    apex = directions[directions[:, 2] >= cos(.32)]
    fitted = bed.cap_radius(apex)
    # Measure the exposed V from above/outside, not the far wall of a thin
    # shell or an isolated inward-facing piece of lining.
    hits = np.array([exterior.ray_cast(reach * d, -d, reach - .12)[3] for d in apex], dtype=float)
    surface = reach - hits
    valid = np.isfinite(surface) & (surface > fitted - 3. * bed.inset)
    # Recess by a shell thickness in addition to the base bed inset: local
    # launches occupy the shell, not necessarily its outermost ray hit.
    reserve = bed.inset + .0017
    recess = max(2. * bed.inset, float(np.max(fitted[valid] + reserve - surface[valid], initial=0.)))
    return CranialBed(bed.coefficients, bed.inset, bed.neck_fit, recess)


def _fit_rear_relief(bed, tree):
    """Bound the inferred solid by a coherent, observed rear hair layer."""
    zz, yy = np.meshgrid(np.linspace(-.36,.13,37),np.linspace(-.34,.34,43),indexing='ij')
    pts, ids = [], []
    for i,(y,z) in enumerate(zip(yy.ravel(),zz.ravel())):
        p, n, _, _ = tree.ray_cast((-1.12,y,z),(1.,0.,0.),1.02)
        if p is not None and n.x < -.32 and -.55 < p.x < -.108:
            pts.append((p.x+.021,p.y,p.z))
            ids.append(i)
    if len(pts) < 90:
        return bed
    # Several adjacent observed hits must agree. This cannot recess an
    # explicit head, and isolated projecting strands do not move the bed.
    required = np.maximum(.008-bed.gap(np.asarray(pts)),0.)
    if np.sum(required > .018) < 28:
        return bed
    correction = np.zeros_like(zz)
    correction.ravel()[ids] = np.clip(required,0.,.122)
    for _ in range(4):
        p = np.pad(correction,1)
        correction = (.52*correction + .12*(p[:-2,1:-1]+p[2:,1:-1]+p[1:-1,:-2]+p[1:-1,2:]))
    gate = quintic((.34-abs(yy))/.11)*quintic((zz+.36)/.086)*quintic((.13-zz)/.076)
    return CranialBed(bed.coefficients, bed.inset, bed.neck_fit, bed.crown_recess,
                      correction*gate)


@dataclass(frozen=True)
class StyleEnvelope:
    radii: np.ndarray
    support: np.ndarray

    def sample(self, theta, phi):
        nu, nv = self.radii.shape
        row = np.minimum(theta * ((nu - 1) / np.pi), nu - 1.00001)
        col = (phi % tau) * (nv / tau)
        i, j = row.astype(np.intp), col.astype(np.intp)
        s, t = row - i, col - j
        j, k = j % nv, (j + 1) % nv

        def blend(a):
            return (1-s) * ((1-t)*a[i, j] + t*a[i, k]) + s * ((1-t)*a[i+1, j] + t*a[i+1, k])

        confidence = blend(self.support)
        return blend(self.radii) / np.maximum(confidence, 1e-8), confidence


def _envelope(canopy, full, ray_end):
    nu, nv = 65, 96
    theta, phi = np.meshgrid(np.linspace(0., np.pi, nu), tau * np.arange(nv) / nv, indexing="ij")
    dirs = polar_vectors(theta, phi).reshape(-1, 3)
    raw, support = np.zeros(len(dirs)), np.zeros(len(dirs))
    for i, d in enumerate(dirs):
        origin, direction = tuple(ray_end * d), tuple(-d)
        far = full.ray_cast(origin, direction, ray_end - .10)[3]
        if far is not None:
            main = canopy.ray_cast(origin, direction, ray_end - .10)[3]
            raw[i] = ray_end - (far if main is None else max(far, main - .055))
            support[i] = .70 if main is None else 1.
    field = (raw * support).reshape(nu, nv)
    support = support.reshape(nu, nv)
    for a in (field, support):
        for _ in range(6):
            a[:] = .60 * a + .20 * (np.roll(a, 1, axis=1) + np.roll(a, -1, axis=1))
            pad = np.pad(a, ((1, 1), (0, 0)), mode="edge")
            a[:] = .60 * a + .20 * (pad[:-2] + pad[2:])
        a[[0, -1]] = a[[0, -1]].mean(axis=1, keepdims=True)
    return StyleEnvelope(field, support)


@dataclass(frozen=True)
class CranialCanopy:
    surface: StyleEnvelope
    hem: np.ndarray
    scalp_rim: np.ndarray
    crest_height: float

    @staticmethod
    def _ring(values, phi):
        x = (phi % tau) * len(values) / tau
        j = x.astype(np.intp)
        d = x - j
        return (1. - d) * values[j % len(values)] + d * values[(j + 1) % len(values)]

    def limits(self, phi):
        return self._ring(self.hem, phi), self._ring(self.scalp_rim, phi)

    def hem_directions(self, disk):
        phi = np.arctan2(disk[..., 1], disk[..., 0])
        theta = np.linalg.norm(disk, axis=-1) * self._ring(self.hem, phi)
        return polar_vectors(theta, phi)

    def accent(self, path):
        # An accent rises away from its crest; a high rim that only falls is a sheet.
        z = path[:, 2]
        return z.max() > self.crest_height + .093 and z.max() - z[0] > .067 and z.min() > .065

    @staticmethod
    def azimuth(theta, lane):
        # One continuous, modest lateral sweep. Its derivative in lane stays
        # positive, so neighboring routes cannot exchange order.
        return lane + .24 * np.sin(2. * lane) * quintic(theta / 1.45)

    def lane(self, theta, phi):
        lane = phi.copy()
        for _ in range(8):
            lane += phi - self.azimuth(theta, lane)
        return lane

    def normal(self, theta, phi):
        def point(a, b):
            r, _ = self.surface.sample(np.clip(a, 0., np.pi), b)
            return r[..., None] * polar_vectors(a, b)

        along = point(theta + .008, phi) - point(theta - .008, phi)
        across = point(theta, phi + .013) - point(theta, phi - .013)
        return unit(np.cross(along, across))


def _gathered_canopy(tree):
    """Survey the short cranial shell in its own chart, without the tail arches."""
    nu, nv = 121, 160
    step = np.pi / (nu - 1)
    theta = np.arange(nu) * step
    az = tau * np.arange(nv) / nv
    t, p = np.meshgrid(theta, az, indexing="ij")
    radius = np.zeros_like(t)
    for i, row in enumerate(polar_vectors(t, p)):
        for j, d in enumerate(row):
            _, normal, _, distance = tree.ray_cast(.61 * d, -d, .44)
            if distance is not None and np.dot(d, normal) > .14:
                radius[i, j] = .61 - distance
    support = (radius > 0.).astype(float)
    if support[theta < .52].mean() < .82:
        raise ValueError("The gathered crown has insufficient exterior support above the ties")
    crest = radius[theta < .41] * np.cos(t[theta < .41])
    crest_height = float(np.quantile(crest[crest > 0.], .82))
    for field in (radius, support):
        for _ in range(3):
            field[:] = .56 * field + .22 * (np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1))
            v = np.pad(field, ((1, 1), (0, 0)), mode="edge")
            field[:] = .65 * v[1:-1] + .175 * (v[:-2] + v[2:])
        field[0] = field[0].mean()
    bound = 2.77 - 1.30 * np.maximum(np.cos(az), 0.)**1.65
    hem = bound.copy()
    for j in range(nv):
        broken = np.flatnonzero((theta > .47) & (support[:, j] < .44))
        if len(broken):
            hem[j] = min(hem[j], theta[broken[0]] - step)
    for _ in range(6):
        hem = .55 * hem + .225 * (np.roll(hem, 1) + np.roll(hem, -1))
    rim = np.minimum(hem - .15, np.minimum(bound - .11, 2.46))
    return CranialCanopy(StyleEnvelope(radius, support), hem, rim, crest_height)


def _cranial_canopy(patches, bed, head):
    """Measure a contiguous upper styling shell, not the global tail envelope."""
    apex = float(bed.cap_radius(np.array([[0., 0., 1.]]))[0])
    near = []
    for patch in patches:
        z = patch.vertices[:, 2]
        if z.min() > .075 and z.max() > apex + .19 and np.median(z) > apex + .035:
            continue  # projecting crown accent, not a bulk surface sample
        t = patch.triangles
        p = t.mean(axis=1)
        # The center rear can continue into a covered nape. Extend only where
        # the measured source is actually behind the head and close to its
        # sagittal band; the side shoulders remain owned by their own locks.
        rear = quintic((-unit(p)[:, 0] - .34) / .38)
        center_rear = (quintic((-.16 - p[:, 0]) / .30) *
                       quintic((.27 - abs(p[:, 1])) / .22) *
                       quintic((-.16 - p[:, 2]) / .28))
        rear = np.maximum(rear, center_rear)
        near.append(t[(p[:, 2] > -.44 - .107 * rear) & (np.linalg.norm(p, axis=1) < .80) & (p[:, 2] < apex + .14)])
    tri = np.concatenate(near)
    if not len(tri):
        return None
    tree = _tree(tri.reshape(-1, 3), np.arange(tri.size // 3).reshape(-1, 3))
    nu, nv = 101, 144
    step = np.pi / (nu - 1)
    az = tau * np.arange(nv) / nv
    t, p = np.meshgrid(np.arange(nu) * step, az, indexing="ij")
    hit = np.zeros((nu, nv))
    # A fixed near-head reach rules out migration to a separate curl when an
    # angular column loses its cranial surface.
    for i, row in enumerate(polar_vectors(t[:88], p[:88])):
        for j, d in enumerate(row):
            _, normal, _, dist = tree.ray_cast(.86 * d, -d, .70)
            if dist is not None and abs(np.dot(normal, d)) > .14:
                hit[i, j] = .86 - dist
    theta = t[:, 0]
    crest = hit[theta < .53] * np.cos(theta[theta < .53, None])
    crest_height = float(np.quantile(crest[crest > 0], .83)) if np.any(crest > 0) else apex + .055

    # Fit only the first connected run of radial support. A few missing samples
    # may be UV/scan holes; a sustained aperture is not part of the hairstyle.
    support = (hit > 0.).astype(float)
    if np.mean(support[theta < .62]) < .32:
        return None
    radii = hit.copy()
    for a in (radii, support):
        for _ in range(4):
            a[:] = .54 * a + .23 * (np.roll(a, 1, axis=1) + np.roll(a, -1, axis=1))
            v = np.pad(a, ((1, 1), (0, 0)), mode="edge")
            a[:] = .64 * a + .18 * (v[:-2] + v[2:])
        a[0] = a[0].mean()
    surface = StyleEnvelope(radii, support)
    x = np.cos(az)
    face = np.maximum(x, 0.)
    max_hem = 2.35 - .79 * face**1.30 + .27 * quintic((-x - .24) / .68)
    hem = np.empty(nv)
    for j in range(nv):
        bad = np.flatnonzero((theta > .36) & (support[:, j] < .33))
        hem[j] = min(max_hem[j], theta[bad[0]] - 2. * step if len(bad) else max_hem[j])
    for _ in range(5):
        hem = np.minimum(max_hem, .6 * hem + .2 * (np.roll(hem, 1) + np.roll(hem, -1)))

    # Probe below the old UV rim. Only a connected, recessed, rear-facing strip
    # can extend it. Never extrapolate this extension over an explicit head.
    base = polar_limit(az)
    target = .50 * quintic((.10 - x) / .84)
    extra = target.copy()
    for f in np.linspace(.125, 1., 8):
        k = base + f * target
        shell, confidence = surface.sample(k, az)
        safe = (confidence > .82) & (shell > bed.radius(k, az) + .035) & (k + .095 < hem)
        extra = np.where(safe, extra, np.minimum(extra, (f - .125) * target))
    extra = np.minimum(extra, .60 * extra + .20 * (np.roll(extra, 1) + np.roll(extra, -1)))
    return CranialCanopy(surface, hem, base if head is not None else base + extra, crest_height)


@dataclass(frozen=True)
class UpdoBun:
    center: np.ndarray
    axes: np.ndarray        # local coordinates (two transverse axes and coil axis) in the crown frame
    radii: np.ndarray
    component: int

    def distance(self, xyz):
        return np.linalg.norm(((xyz - self.center) @ self.axes) / self.radii, axis=-1)


@dataclass(frozen=True)
class BunSeat:
    center: np.ndarray  # Center and radial reach of the overlap in the canopy's hem disk.
    reach: np.ndarray

    def hem_distance(self, directions):
        projection = directions @ self.center
        return np.sqrt(1. - self.center @ self.center + projection**2) - projection

    def distance(self, azimuth):
        return CranialCanopy._ring(self.reach, azimuth)


@dataclass(frozen=True)
class PlaitProfile:
    center: np.ndarray
    across: np.ndarray
    outward: np.ndarray
    width: np.ndarray       # fitted half width of the entire plait
    depth: np.ndarray
    phase: np.ndarray       # a full 2*pi rotation visits all three pairs of lobes
    woven: np.ndarray       # blends the plait into its terminal unplaited fibers
    components: tuple[int, ...]
    tassels: tuple[np.ndarray, ...] = ()


@dataclass(frozen=True)
class Updo:
    bun: UpdoBun
    canopy: CranialCanopy
    seat: BunSeat
    hanging: PlaitProfile | None
    temple: PlaitProfile | None


def _component_shapes(patches):
    grouped = {}
    for patch in patches:
        grouped.setdefault(patch.component, []).append(patch)
    result = []
    for component, group in grouped.items():
        vertices = np.unique(np.concatenate([p.vertices for p in group]), axis=0)
        low, mid, high = np.quantile(vertices, (.04, .50, .96), axis=0)
        result.append((component, sum(p.area for p in group), low, mid, high, vertices))
    return sorted(result, key=lambda row: -row[1])


def _compact_bun(shapes):
    _, shell_area, shell_lo, _, shell_hi, shell = shapes[0]
    if shell_lo[1] > -.10 or shell_hi[1] < .10:
        return None
    crown = shell[np.linalg.norm(shell[:, :2], axis=1) < .23]
    if len(crown) < 30:
        return None
    roof = np.quantile(crown[:, 2], .94)
    if roof < .14:
        return None
    candidates = []
    for component, area, lo, mid, hi, points in shapes[1:]:
        span = hi - lo
        if (area < max(.095, .085 * shell_area) or area > .55 * shell_area or
                mid[0] > .08 or np.min(span) < .145 or np.max(span) > .475 or
                span.min() / span.max() < .52 or hi[2] < roof + .052 or mid[2] < roof - .09 or
                not .125 < np.linalg.norm(mid[:2]) < .49):
            continue
        # A broad upper mass has appreciable cross sections even near its crown;
        # a tie, curled spike or doubled sheet does not.
        top = points[(points[:, 2] > lo[2] + .56*span[2]) & (points[:, 2] < hi[2])]
        if len(top) < 40 or np.min(np.ptp(top[:, :2], axis=0)) < .65 * span[:2].min():
            continue
        xy = unit(mid[:2])
        axis = unit(np.r_[.76*xy, .70])
        axis_x = unit(np.cross((0., 0., 1.), axis))
        axes = np.column_stack((axis_x, np.cross(axis, axis_x), axis))
        bottom, top = np.quantile(points @ axes, (.025, .975), axis=0)
        radii = .525 * (top - bottom)
        center = (.5 * (top + bottom)) @ axes.T
        candidates.append((area * (hi[2] - roof), UpdoBun(center, axes, radii, component)))
    return max(candidates, key=lambda row: row[0])[1] if candidates else None


def _angular_blur(a, iterations):
    for _ in range(iterations):
        a = .56*a + .22*(np.roll(a, -1, axis=1) + np.roll(a, 1, axis=1))
        p = np.pad(a, ((1, 1), (0, 0)), mode="edge")
        a = .64*a + .18*(p[:-2] + p[2:])
    a[0] = a[0].mean()
    return a


def _updo_canopy(tree, bed):
    # Survey the connected cranial shell only. The caller supplies a crown-only
    # tree, so bun and braid occlusion cannot turn a ray miss into a false
    # hairline or a hollow transition beneath the bun.
    nu, nv = 101, 144
    theta, phi = np.linspace(0., np.pi, nu), tau * np.arange(nv) / nv
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    dirs = polar_vectors(th, ph)
    front, rear = np.maximum(np.cos(phi), 0.), np.maximum(-np.cos(phi), 0.)
    # The old curve is only a bounded prior. Expand the survey so the connected
    # crown can contribute its real ear/nape cushion instead of being clipped at
    # the analytic side hem. The prior still bounds unsupported extrapolation.
    hem_prior = 2.04 + .69*rear**.83 - .88*front**2.8
    scan_hem = np.minimum(np.pi - .08, hem_prior + .62)
    raw = np.zeros(th.shape)
    for i, j in zip(*np.nonzero(th < scan_hem + .12)):
        d = dirs[i, j]
        r = .72
        while r > .155:
            p, normal, _, length = tree.ray_cast(r*d, -d, r - .155)
            if p is None:
                break
            r -= length
            # Inward-facing cap lining is a cavity wall, not exterior hair.
            # Accept only the outward radial face when recovering the hem.
            if np.dot(normal, d) > .21:
                raw[i, j] = r
                break
            r -= .002
    observed = raw > 0.
    weight = _angular_blur(observed.astype(float), 12)
    mean = _angular_blur(raw, 12) / np.maximum(weight, 1e-8)
    # Reject isolated radial spikes before rebuilding a continuous surface.
    stable = observed & ((abs(raw - mean) < .053) | (weight < .16))
    weight = _angular_blur(stable.astype(float), 30)
    broad = _angular_blur(raw * stable, 30) / np.maximum(weight, 1e-8)
    local_weight = _angular_blur(stable.astype(float), 4)
    local = _angular_blur(raw * stable, 4) / np.maximum(local_weight, 1e-8)
    bed_radius = bed.radius(th.ravel(), ph.ravel()).reshape(th.shape)
    if not stable.any():
        raise ValueError("The updo crown has no measurable radial shell")
    prior = bed_radius + np.median((raw - bed_radius)[stable])
    radii = prior + quintic(weight / .25) * (broad - prior)
    radii += .64*quintic(local_weight / .58)*(local - radii)
    radii = _angular_blur(radii, 4)
    # Recover the lower edge from the last supported run in each angular
    # column. Using the last run, rather than the first hole, preserves the
    # broad connected nape while still ignoring isolated lower wisps after the
    # support field has been blurred.
    support = _angular_blur(stable.astype(float), 8)
    measured = np.empty(nv)
    for j in range(nv):
        supported = np.flatnonzero((theta > .36) & (support[:, j] > .28))
        measured[j] = theta[min(supported[-1] + 2, nu - 1)] if len(supported) else hem_prior[j]
    for _ in range(5):
        measured = .58*measured + .21*(np.roll(measured, 1) + np.roll(measured, -1))
    hem = np.clip(measured, hem_prior - .10, scan_hem)
    rim = np.minimum(2.58, hem - .08)
    return CranialCanopy(StyleEnvelope(radii, np.ones_like(radii)), hem, rim, float(radii[0, 0]))


def _seat_bun(bun, canopy):
    """Embed a broad lower cross-section and recover its overlap with the cap."""
    theta, phi, height = spherical(bun.center)
    hem, _ = canopy.limits(phi)
    center = (theta / hem) * np.array((np.cos(phi), np.sin(phi)))
    if center @ center >= 1.:
        raise ValueError("The fitted bun lies outside the cranial hairline")
    bearing = bun.center / height
    # In unit-bun coordinates this is the normal of a section transverse to
    # the skull bearing. Its circular ring becomes an ellipse in head space.
    normal = unit((bearing @ bun.axes) * bun.radii)
    across = unit(np.cross(normal, np.eye(3)[np.argmin(abs(normal))]))
    side = np.cross(normal, across)
    azimuth = tau * np.arange(144) / 144
    directions = np.column_stack((np.cos(azimuth), np.sin(azimuth)))
    # A wide lower section embeds the bun into the dome instead of reducing it
    # to a narrow vertical neck. The subsequent radial solve seats this section
    # slightly inside the measured crown shell.
    width = .72
    ring = width * (directions @ np.stack((across, side))) - np.sqrt(1. - width**2)*normal
    base = (ring * bun.radii) @ bun.axes.T

    def clearance(level):
        theta, phi, r = spherical(level * bearing + base)
        shell, _ = canopy.surface.sample(theta, phi)
        return (r - shell).max()

    overlap = .012
    if clearance(height) > -overlap:
        lo, hi = -float(base.mean(axis=0) @ bearing), height
        if clearance(lo) > -overlap:
            raise ValueError("The fitted bun is too wide to seat on the cranial shell")
        for _ in range(14):
            mid = .5*(lo + hi)
            if clearance(mid) <= -overlap:
                lo = mid
            else:
                hi = mid
        bun = UpdoBun(lo*bearing, bun.axes, bun.radii, bun.component)

    def on_shell(disk):
        d = canopy.hem_directions(disk)
        theta, phi, _ = spherical(d)
        r, _ = canopy.surface.sample(theta, phi)
        return d*r[..., None]

    # Trace the contact boundary in the same chart that the strands will use.
    # Reserve room for a hairline even if the bun overhangs the disk edge.
    if bun.distance(on_shell(center)) >= .98:
        raise ValueError("The fitted bun has no embedded center on the cranial shell")
    projection = directions @ center
    lo = np.zeros_like(azimuth)
    hi = .92*(np.sqrt(1. - center @ center + projection**2) - projection)
    for _ in range(14):
        mid = .5*(lo + hi)
        occupied = bun.distance(on_shell(center + mid[:, None]*directions)) <= .992
        lo, hi = np.where(occupied, mid, lo), np.where(occupied, hi, mid)
    if np.quantile(lo, .08) < .012:
        # Do not allow a single occluded azimuth to collapse the contact rim to
        # a point. This is a conservative geometric floor inside the measured
        # bun footprint, not an asset-specific placement rule.
        lo = np.maximum(lo, .012)
    return bun, BunSeat(center, lo)


def _plait_phase(arc, offsets, weights, min_period, max_period):
    """Fit alternating lobe centers, rather than assuming a braid pitch."""
    periods = np.linspace(min_period, max_period, 128)
    wave = np.exp(-1j * tau * arc[:, None] / periods)
    strength = (weights * offsets) @ wave
    score = abs(strength) / max(float(np.sum(weights*abs(offsets))), 1e-10)
    score[np.ptp(arc) / periods < 2.65] = 0.
    best = int(np.argmax(score))
    return float(periods[best]), float(np.angle(strength[best])), float(score[best])


def _side_plaits(patches):
    """Fit compact hanging lobes with measured alternating phase on either side."""
    from .flow_atlas import fair, plait_axis, plait_tassels

    shapes = _component_shapes(patches)
    plaits = []
    for sign in (-1., 1.):
        lobes = [row for row in shapes if .004 < row[1] < .42 and
                 .22 < sign*row[3][1] < .64 and -.82 < row[3][2] < -.27 and row[4][2] < -.09 and
                 .05 < row[4][2] - row[2][2] < .45 and max((row[4] - row[2])[:2]) < .24]
        if len(lobes) < 5 or sum(row[1] for row in lobes) < .14:
            continue
        mid = np.stack([row[3] for row in lobes])
        w = np.sqrt([row[1] for row in lobes])
        lobe_z = mid[:, 2]
        design = np.column_stack((np.ones(len(mid)), lobe_z))
        coarse = np.linalg.lstsq(design*w[:, None], mid[:, :2]*w[:, None], rcond=None)[0]
        alternating = mid[:, 0] - design @ coarse[:, 0]
        _, _, evidence = _plait_phase(lobe_z.max() - lobe_z, alternating, w, .058, .165)
        if evidence < .68 or np.ptp(alternating) < .043 or min((alternating > .004).sum(), (alternating < -.004).sum()) < 2:
            continue
        cloud = np.concatenate([row[5] for row in lobes])
        z = np.linspace(np.quantile(cloud[:, 2], .977), np.quantile(cloud[:, 2], .089), 81)
        sections = [cloud[abs(cloud[:, 2] - level) < .021, :2] for level in z]
        if min(map(len, sections)) < 7:
            continue
        lower, upper = np.moveaxis(np.stack([np.quantile(s, (.045, .955), axis=0) for s in sections]), 1, 0)
        initial = fair(np.column_stack((.5*(upper + lower), z)), 125.)
        measured = plait_axis(cloud, initial, np.array((0., sign, 0.)))
        if measured is None:
            continue
        center, across, outward, reach, arc = measured
        # Detrend the lobe offsets against the curved axis, not a line in Z.
        axis = fair(center, 1400.)
        nearest = np.linalg.norm(mid[:, None] - axis[None], axis=2).argmin(axis=1)
        aa = unit(np.gradient(axis, axis=0))
        direction = unit((1., 0., 0.) - aa[:, :1]*aa)
        offsets = ((mid - axis[nearest])*direction[nearest]).sum(axis=1)
        period, phase, confidence = _plait_phase(arc[nearest], offsets, w, .058, .176)
        if confidence < .53 or np.ptp(offsets) < .035:
            period, phase, _ = _plait_phase(arc[nearest], alternating, w, .058, .176)
        wave = (tau * arc / period + phase + np.pi) / 3.
        tassels = plait_tassels(patches, center, float(reach[-1].max() + .025))
        plaits.append(PlaitProfile(center, across, outward, np.clip(reach[:, 0], .017, .095),
                                   np.clip(reach[:, 1], .016, .083), wave, np.ones_like(arc),
                                   tuple(row[0] for row in lobes), tassels))
    return tuple(plaits)


def _hanging_plait(shapes, bun, canopy, patches=()):
    lateral = unit(np.cross(bun.axes[:, 2], (0., 0., 1.)))
    near = []
    for component, area, lo, mid, hi, points in shapes:
        span = hi - lo
        if (component != bun.component and .009 < area < .075 and .047 < span[2] < .205 and
                .037 < span[:2].min() and span[:2].max() < .175 and
                mid[2] < bun.center[2] - .038 and np.linalg.norm(mid[:2] - bun.center[:2]) < .19):
            near.append((component, area, lo, mid, hi, points))
    # Test for multiple successive lobes on both sides of an elongated axis.
    if len(near) < 7:
        return None
    start = min(bun.center[2] - .038, max(p[4][2] for p in near))
    areas = np.array([p[1] for p in near])
    floor = max(.013, float(np.quantile(areas, .53)))
    shaft = [p for p in near if p[1] >= floor and p[3][2] < start - .067]
    if len(shaft) < 7:
        return None
    mid = np.array([p[3] for p in shaft])
    weight = np.sqrt([p[1] for p in shaft])
    direction = np.column_stack((np.ones(len(mid)), mid[:, 2]))
    regression = np.linalg.lstsq(direction * weight[:, None], mid[:, :2] * weight[:, None], rcond=None)[0]
    offset = (mid[:, :2] - direction @ regression) @ lateral[:2]
    vertical = np.ptp(mid[:, 2])
    if vertical < .50 or min(np.count_nonzero(offset > .007), np.count_nonzero(offset < -.007)) < 3:
        return None
    period, shift, confidence = _plait_phase(start - mid[:, 2], offset, weight, .066, .195)
    if confidence < .53:
        return None
    near = [p for p in near if np.linalg.norm(p[3][:2] - np.array((1., p[3][2])) @ regression) < .061]
    woven_end = min(p[3][2] for p in near) - .050
    # Find the attached terminal tassel, excluding any detached forelocks.
    tuft = []
    end_xy = np.array((1., woven_end)) @ regression
    for component, area, lo, mid, hi, points in shapes:
        if (area > .007 and lo[2] < woven_end - .034 and hi[2] > woven_end - .10 and
                hi[2] < woven_end + .12 and np.linalg.norm(mid[:2] - end_xy) < .095):
            tuft.append((component, lo[2], points))
    end = min([woven_end - .075, *(p[1] for p in tuft)])
    z = np.linspace(start, end, 129)
    predicted = np.column_stack((np.ones_like(z), z)) @ regression
    cloud = np.concatenate([p[5] for p in near] + [p[2] for p in tuft])
    xy = predicted.copy()
    span = np.tile((.055, .043), (len(z), 1))
    out = unit(np.cross((0., 0., -1.), lateral))
    if out[:2] @ bun.center[:2] < 0.:
        out *= -1
    for i, level in enumerate(z):
        window = .055 if level >= woven_end else .034
        local = cloud[abs(cloud[:, 2] - level) < window, :2]
        if len(local) < 15:
            continue
        q = local @ np.column_stack((lateral[:2], out[:2]))
        lo, hi = np.quantile(q, (.06, .94), axis=0)
        xy[i] = (.5*(lo + hi)) @ np.stack((lateral[:2], out[:2]))
        span[i] = .5*(hi - lo)
    for _ in range(9):
        for arr in (xy, span):
            arr[1:-1] = .54*arr[1:-1] + .23*(arr[:-2] + arr[2:])
    center = np.column_stack((xy, z))
    theta, phi, r = spherical(center)
    shell, _ = canopy.surface.sample(theta, phi)
    hem, _ = canopy.limits(phi)
    # Along the nape the braid sits on the shell; down the free length it is
    # governed only by its own cross sections and tassel.
    contact = 1. - quintic((theta - hem + .035)/.23)
    contact *= quintic((z - woven_end)/.30)
    outward = unit(np.column_stack((xy, np.zeros_like(z))))
    center += (np.clip(shell - r + .031, 0., .113)*contact)[:, None]*outward
    from .flow_atlas import arc_length, plait_tassels, resample, transport

    phase = (tau*(start - z) / period + shift + np.pi) / 3.
    woven = quintic((z - woven_end + .040) / .105)
    arc = arc_length(center)
    step = np.linspace(0.,arc[-1],len(z))
    center = resample(center,len(z))
    normal, side = transport(center,out)
    if side[0] @ lateral < 0.:
        side *= -1.
    span = np.column_stack([np.interp(step,arc,col) for col in span.T])
    tangent = unit(np.gradient(center,axis=0))
    for i,(point,d,u,v) in enumerate(zip(center,tangent,side,normal)):
        off = cloud-point
        near_plane = off[(abs(off @ d)<.026)&(np.linalg.norm(off,axis=1)<.087)]
        if len(near_plane)>13:
            low, high = np.quantile(near_plane @ np.column_stack((u,v)),(.06,.94),axis=0)
            span[i] = .67*span[i]+.165*(high-low)
    width,depth = np.clip(1.12*span[:,0],.016,.086),np.clip(1.04*span[:,1],.014,.068)
    phase,woven = np.interp(step,arc,phase), np.interp(step,arc,woven)
    departure = np.flatnonzero(woven>.03)[-1]
    owners = tuple(p[0] for p in near) + tuple(p[0] for p in tuft)
    tassels = plait_tassels([p for p in patches if p.component in owners],center[:departure+1],.062)
    return PlaitProfile(center, side, normal, width, depth, phase, woven, owners, tassels)


def _temple_plait(shapes, canopy, bun, hanging):
    heading = float(np.arctan2(bun.center[1], bun.center[0]))
    if abs(heading) < 1.12:
        return None
    sign = np.sign(heading)
    terminal = min(abs(heading) - .13, 2.68)
    phi = sign * np.linspace(.22, terminal, 101)
    t = np.linspace(0., 1., len(phi))
    polar = .64 + 1.40 * np.sin(.5*np.pi*t)**.91 - .29*quintic((t - .77)/.23)
    # Measure the sloping band from compact, protruding fragments, independently
    # of the hanging plait. Compact fragments trim the path but cannot seed it.
    components = []
    residual = np.zeros_like(phi)
    weights = np.full_like(phi, .19)
    for component, area, lo, mid, hi, _ in shapes:
        th, ph, r = spherical(mid)
        if not (.004 < area < .064 and .28 < sign*ph < terminal and
                .055 < hi[0]-lo[0] < .30 and hi[2]-lo[2] < .265 and
                component != bun.component and (hanging is None or component not in hanging.components)):
            continue
        expected = np.interp(sign*ph, sign*phi, polar)
        shell, _ = canopy.surface.sample(np.asarray(th), np.asarray(ph))
        if abs(th - expected) > .37 or r < shell - .062:
            continue
        components.append(component)
        w = 3. * np.sqrt(area) * np.exp(-.5*((phi - ph)/.21)**2)
        residual += w*(th - expected)
        weights += w
    if len(components) < 4 or np.mean(weights > .35) < .36:
        return None
    polar += residual / weights
    hem, _ = canopy.limits(phi)
    # The fitted strip cannot veer below the supported shell, including at
    # the temple where sculpted nape and fringe paths overlap.
    polar = np.minimum(polar, hem - .132)
    r, _ = canopy.surface.sample(polar, phi)
    radial = polar_vectors(polar, phi)
    lift = .015 + .006*np.sin(np.pi*t) - .030*quintic((t - .88)/.12)
    center = (r + lift)[:, None]*radial
    tangent = unit(np.gradient(center, axis=0))
    across = unit(np.cross(tangent, radial))
    normal = unit(np.cross(across, tangent))
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))]
    width = (.026 + .015*np.sin(np.pi*t)**.70) * (1. - .43*quintic((t - .86)/.14))
    depth = .72*width
    period = np.clip(.158 * arc[-1], .054, .096)
    return PlaitProfile(center, across, normal, width, depth, tau*arc/(3.*period),
                        1. - .83*quintic((t - .92)/.08), tuple(components))


def _measure_updo(patches, crown_tree, bed, cascade):
    if len(patches) < 2:
        return None
    shapes = _component_shapes(patches)
    bun = _compact_bun(shapes)
    if bun is None:
        return None
    # Rebuild the canopy ray tree from the largest measured crown component.
    # This excludes the detected bun and braid components before canopy fitting
    # and makes ray misses behind those volumes harmless. Cascade patches are
    # whole exterior components; their largest patch is the same crown support.
    crown_component = shapes[0][0]
    crown_patches = [patch for patch in patches if patch.component == crown_component]
    if crown_patches:
        crown_triangles = np.concatenate([patch.triangles for patch in crown_patches])
        crown_tree = _tree(crown_triangles.reshape(-1, 3),
                           np.arange(crown_triangles.size // 3).reshape(-1, 3))
    canopy = _updo_canopy(crown_tree, bed)
    hanging = _hanging_plait(shapes, bun, canopy, patches)
    temple = _temple_plait(shapes, canopy, bun, hanging)
    bun, seat = _seat_bun(bun, canopy)
    return Updo(bun, canopy, seat, hanging, temple)


def _disk_grid(rings, spokes):
    phi = tau * np.arange(spokes) / spokes
    circle = np.column_stack((np.cos(phi), np.sin(phi)))
    disk = np.vstack((np.zeros((1, 2)), (np.arange(1, rings+1)[:, None, None] / rings * circle).reshape(-1, 2)))
    faces = []
    for j in range(spokes):
        a, b = 1 + j, 1 + (j + 1) % spokes
        faces.append((0, a, b))
        for _ in range(rings - 1):
            c, d = a + spokes, b + spokes
            faces.extend(((a, c, d), (a, d, b)))
            a, b = c, d
    return disk, np.array(faces, np.int32)


def _disk_directions(disk):
    phi = np.arctan2(disk[:, 1], disk[:, 0])
    return polar_vectors(np.linalg.norm(disk, axis=1) * polar_limit(phi), phi)


@dataclass(frozen=True)
class UVScalp:
    vertices: np.ndarray  # Blender object-local meters, rounded to Blender's storage precision
    uv: np.ndarray
    faces: np.ndarray
    chart: BVHTree
    frame: CanonicalFrame
    canopy: CranialCanopy | None = None

    def polar_uv(self, theta, phi):
        rim = polar_limit(phi) if self.canopy is None else self.canopy.limits(phi)[1]
        disk = np.clip(theta / rim, 0., .984)
        return np.asarray(.5 + .48 * disk[..., None] * np.column_stack((np.cos(phi), np.sin(phi))), np.float32)

    def pins(self, uv):
        hit = [self.chart.ray_cast((u, v, 1.), (0., 0., -1.), 2.)[2] for u, v in uv.tolist()]
        if None in hit:
            raise ValueError("A generated root lies outside the scalp UV disk")
        hit = np.asarray(hit, dtype=np.int32)
        indices = self.faces[hit]
        a, b, c = np.moveaxis(self.uv[indices].astype(np.float64), 1, 0)
        ab, ac, aq = b - a, c - a, uv - a
        det = ab[:, 0]*ac[:, 1] - ab[:, 1]*ac[:, 0]
        v = (aq[:, 0]*ac[:, 1] - aq[:, 1]*ac[:, 0]) / det
        w = (ab[:, 0]*aq[:, 1] - ab[:, 1]*aq[:, 0]) / det
        bary = np.column_stack((1. - v - w, v, w))
        bary = np.clip(bary, 0., 1.)
        bary /= bary.sum(axis=1, keepdims=True)
        return hit, bary

    def roots(self, uv):
        hit, bary = self.pins(uv)
        return np.einsum("ij,ijk->ik", bary, self.vertices[self.faces[hit]]) / self.frame.scale_to_canon


@dataclass(frozen=True)
class PartingProfile:
    """Measured roof parting used by both root launches and crown relief."""

    mode: str
    detected_mode: str
    offset: float
    slope: float
    whorl_center: np.ndarray
    half_width: float
    confidence: float
    valley_score: float
    world_scale: float
    line_extent: tuple[float, float] | None = None  # canonical x interval supported by the roof

    @property
    def resolved_mode(self):
        return self.detected_mode

    def line_y(self, x, z=None):
        x = np.asarray(x)
        return self.offset + self.slope * x

    def signed_distance(self, points):
        x, y, z = np.moveaxis(np.asarray(points), -1, 0)
        if self.detected_mode == "WHORL":
            tangent = np.stack((-(y - self.whorl_center[1]), x - self.whorl_center[0]), axis=-1)
            return np.sign(tangent[..., 0] + 1e-8) * np.linalg.norm(tangent, axis=-1)
        return y - self.line_y(x, z)

    def active(self, points):
        points = np.asarray(points)
        x, y, z = np.moveaxis(points, -1, 0)
        return (z > .06) & (np.hypot(x, y) < .62)

    def root_direction(self, directions, side=None, amount=None):
        directions = np.asarray(directions, dtype=np.float64)
        signed = self.signed_distance(directions)
        if side is None:
            side = np.where(signed >= 0., 1., -1.)
        side = np.asarray(side, dtype=np.float64)
        if amount is None:
            amount = np.full(signed.shape, max(.004, .55 * self.half_width))
        amount = np.asarray(amount, dtype=np.float64)
        if self.detected_mode == "WHORL":
            x, y, _ = np.moveaxis(directions, -1, 0)
            tangent = np.stack((-(y - self.whorl_center[1]), x - self.whorl_center[0],
                                np.zeros_like(x)), axis=-1)
            tangent = unit(tangent)
        else:
            tangent = np.broadcast_to(np.array((-self.slope, 1., 0.), dtype=np.float64), directions.shape)
            tangent = unit(tangent)
        return unit(directions + side[..., None] * amount[..., None] * tangent)


def _roof_parting(tree, bed, world_scale, half_width):
    """Find a persistent bilateral trough on the visible roof in head space."""
    pole = bed.cap_radius(np.array(((0., 0., 1.),)))[0]
    span = float(np.mean(bed.cap_radius(np.array(((0., 1., 0.), (0., -1., 0.))))))
    x = span * np.linspace(-.80, .93, 57)
    y = span * np.linspace(-1.20, 1.20, 121)
    top = pole + 1.45 * span
    hits = [tree.ray_cast((a, b, top), (0., 0., -1.), top - .25*pole)[0] for a in x for b in y]
    h = np.array([p.z if p is not None else 0. for p in hits]).reshape(len(x), len(y))
    valid = (h > .54*pole).astype(float)
    # Blur height and support together; a missing hit is not a valley.
    h *= valid
    for field in (h, valid):
        field[1:-1] = .20*field[:-2] + .60*field[1:-1] + .20*field[2:]
        for _ in range(2):
            field[:, 1:-1] = .22*field[:, :-2] + .56*field[:, 1:-1] + .22*field[:, 2:]
    h /= np.maximum(valid, 1e-8)
    offset, slope = np.meshgrid(span*np.linspace(-.42, .42, 87), np.linspace(-.38, .38, 31))
    offset, slope = offset.ravel(), slope.ravel()
    line = offset[:, None] + slope[:, None]*x

    def sample(values, a):
        u = np.clip((a - y[0]) / (y[1] - y[0]), 0., len(y) - 1.00001)
        i = u.astype(np.intp)
        k = np.arange(len(x))
        return values[k, i] + (u - i)*(values[k, i + 1] - values[k, i])

    center = sample(h, line)
    trough = np.zeros_like(center)
    for sep in span * np.array((.078, .126, .18)):
        lo, hi = sample(h, line - sep), sample(h, line + sep)
        tilt = (sample(h, line + 1.65*sep) - sample(h, line - 1.65*sep)) / 3.30
        support = np.minimum(sample(valid, line - 1.65*sep), sample(valid, line + 1.65*sep))
        paired = .55*(.5*(lo + hi) - center) + .45*(np.minimum(lo + tilt, hi - tilt) - center)
        trough += np.where(support > .98, paired, 0.) / 3.
    trough *= (sample(valid, line) > .98) & (abs(line) < .53*span)
    # A short, well-supported forelock part can also be real. An isolated
    # dimple or a gap at one side cannot win the windowed vote on depth alone.
    depth = np.clip(trough / span, 0., .052)
    usable = depth > .008
    depth_sum = np.pad(np.cumsum(depth, axis=1), ((0, 0), (1, 0)))
    hit_sum = np.pad(np.cumsum(usable, axis=1), ((0, 0), (1, 0)))
    best = (0., 0, 0, 0)
    for size in (24, 34, 45):
        # A genuine cranial part must cross the upper roof, not sit solely in a
        # distal forehead fringe gap between bangs.
        starts = np.flatnonzero((x[:len(x)-size+1] <= .14*span) & (x[size-1:] >= .26*span))
        if not len(starts):
            continue
        ends = starts + size
        coherence = (hit_sum[:, ends] - hit_sum[:, starts]) / size
        strength = (depth_sum[:, ends] - depth_sum[:, starts]) / size
        score = strength * coherence**1.8 * (size/34.)**.75
        score *= (1. - .55*abs(slope[:, None])) * (1. - .25*abs(offset[:, None])/span)
        # Reward sustained support over the central crown as well as anterior roof.
        crown_lo = np.maximum(starts, np.searchsorted(x, -.25*span))
        crown_hi = np.minimum(ends, np.searchsorted(x, .45*span))
        crown_hits = (hit_sum[:, crown_hi] - hit_sum[:, crown_lo]) / np.maximum(crown_hi - crown_lo, 1)
        score *= .45 + .55*crown_hits
        j, k = np.unravel_index(score.argmax(), score.shape)
        if score[j, k] > best[0]:
            best = float(score[j, k]), j, starts[k], ends[k]
    score, index, start, stop = best
    peak = float(np.max(trough[index, start:stop], initial=0.))
    cx = float(x[np.argmax(np.median(h[:, abs(y) < .19*span], axis=1))])
    if score < .0145:
        return PartingProfile("AUTO", "WHORL", 0., 0., np.array((cx, 0.)), half_width,
                              float(np.clip(1. - score/.0145, 0., 1.)), peak, world_scale)
    a, b = float(offset[index]), float(slope[index])
    # Classify center vs side by the parting line's position across the crown
    # midpoint rather than its minimum distance at one extreme end.
    mid_x = .5 * (x[start] + x[stop - 1])
    mid_y = a + b * mid_x
    near_axis = abs(mid_y) < .16*span and abs(a) < .22*span
    mode = "CENTER" if near_axis else "LEFT_SIDE" if mid_y > 0. else "RIGHT_SIDE"
    extent = (float(x[start]), float(x[stop - 1]))
    return PartingProfile("AUTO", mode, a, b, np.zeros(2), half_width,
                          float(np.clip(score / .032, 0., 1.)), peak, world_scale, extent)


def _solve_parting_profile(hair_tree, bed, world_scale, requested, *, connected=False):
    requested = requested if requested in PARTING_MODE_VALUES else "AUTO"
    half_width = min(.014 / max(world_scale, 1e-6), .14 * float(np.mean(
        bed.cap_radius(np.array(((0., 1., 0.), (0., -1., 0.)))))))
    if requested != "AUTO":
        if requested == "CENTER":
            offset, slope, resolved = 0., 0., "CENTER"
        elif requested == "LEFT_SIDE":
            offset, slope, resolved = 2.8 * half_width, 0., "LEFT_SIDE"
        elif requested == "RIGHT_SIDE":
            offset, slope, resolved = -2.8 * half_width, 0., "RIGHT_SIDE"
        else:
            offset, slope, resolved = 0., 0., "WHORL"
        return PartingProfile(requested, resolved, offset, slope, np.zeros(2), half_width, 1., 0., world_scale)

    if connected:
        return _roof_parting(hair_tree, bed, world_scale, half_width)

    # Compact and drape solvers retain the older anterior launch chart.
    theta = np.linspace(.16, .90, 20)
    phi = np.linspace(-np.pi, np.pi, 144, endpoint=False)
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    directions = polar_vectors(th, ph)
    prior = bed.radius(th.ravel(), ph.ravel())
    radius = np.full(len(prior), np.nan)
    for i, (direction, guess) in enumerate(zip(directions.reshape(-1, 3), prior)):
        hit = _radial_hit(hair_tree, direction, float(guess))
        if hit is not None:
            radius[i] = hit[1]
    radius = radius.reshape(th.shape)
    valid = np.isfinite(radius)
    if not valid.any():
        return PartingProfile("AUTO", "CENTER", 0., 0., np.zeros(2), half_width, 0., 0., world_scale)
    fill = np.where(valid, radius, np.nanmedian(radius, axis=1)[:, None])
    smooth = .25 * (np.roll(fill, -1, axis=1) + np.roll(fill, 1, axis=1) +
                    np.roll(fill, -2, axis=1) + np.roll(fill, 2, axis=1))
    valley = np.maximum(smooth - fill, 0.)
    row_peak = np.max(valley, axis=1)
    candidates = []
    for i, peak in enumerate(row_peak):
        if peak < max(.0025, .42 * float(np.quantile(valley[i], .90))):
            continue
        ids = np.argsort(valley[i], kind="stable")[-4:]
        ids = ids[valley[i, ids] >= max(.0025, .48 * peak)]
        if len(ids):
            points = radius[i, ids, None] * directions[i, ids]
            candidates.extend((p, valley[i, j]) for p, j in zip(points, ids) if np.isfinite(p).all())
    if not candidates:
        candidates = [(radius[i, j] * directions[i, j], valley[i, j])
                      for i, j in zip(*np.unravel_index(np.argsort(valley.ravel())[-24:], valley.shape))
                      if valid[i, j]]
    points = np.array([p for p, _ in candidates], dtype=np.float64)
    weights = np.maximum(np.array([w for _, w in candidates]), 1e-6)
    peak_score = float(np.quantile(weights, .78)) if len(weights) else 0.
    if len(points) >= 6:
        design = np.column_stack((np.ones(len(points)), points[:, 0]))
        fit = np.linalg.lstsq(design * weights[:, None], points[:, 1] * weights, rcond=None)[0]
        residual = points[:, 1] - design @ fit
        coherence = float(np.exp(-np.median(abs(residual)) / max(.018, 2. * half_width)))
        offset, slope = float(fit[0]), float(np.clip(fit[1], -.55, .55))
    else:
        coherence, offset, slope = 0., 0., 0.
    phi0 = np.argmin(abs(phi))
    phipi = np.argmin(abs(np.arctan2(np.sin(phi - np.pi), np.cos(phi - np.pi))))
    center_score = float(np.median(np.maximum(valley[:, phi0], valley[:, phipi])))
    peak_score = max(peak_score, float(np.max(valley)))
    confidence = float(np.clip(18. * peak_score * coherence, 0., 1.))
    if peak_score < .006 or coherence < .34:
        resolved = "WHORL"
        offset = slope = 0.
    elif abs(offset) < max(.018, 1.4 * half_width):
        resolved = "CENTER"
        offset = slope = 0.
    elif offset > 0.:
        resolved = "LEFT_SIDE"
    else:
        resolved = "RIGHT_SIDE"
    return PartingProfile("AUTO", resolved, offset, slope, np.zeros(2), half_width,
                          max(confidence, float(np.clip((peak_score - center_score) * 24., 0., 1.))),
                          peak_score, world_scale)


@dataclass(frozen=True)
class CrownRelief:
    """Head-space roof footprint; independent of the binding scalp and the hem."""

    crest: float
    half_width: float
    world_scale: float
    parting: PartingProfile | None = None

    def vertical_offset(self, points):
        x, y, z = np.moveaxis(points, -1, 0)
        w = self.half_width
        # Round the tip of a shallow V, leaving the surveyed shoulders alone.
        # The part ends on the roof, never on the descending occipital shell.
        depth = min(.0028 / self.world_scale, .036 * w)
        width = min(.009 / self.world_scale, .094 * w)
        profile = self.parting
        if profile is not None and profile.detected_mode != "CENTER":
            width = max(width, profile.half_width)
            if profile.detected_mode == "WHORL":
                center = 1. - quintic(np.hypot(x - profile.whorl_center[0],
                                                 y - profile.whorl_center[1]) / width)
            else:
                center = 1. - quintic(abs(y - profile.line_y(x, z)) / width)
        else:
            center = 1. - quintic(abs(y) / width)
        length = quintic((.77 - abs(x / w + .02)) / .32)
        height = quintic((z - self.crest + .36*w) / (.22*w))
        return -depth * center * length * height


def _crown_relief(patches, canopy, bed, scale, parting=None):
    width = float(np.mean(bed.cap_radius(np.array(((0., 1., 0.), (0., -1., 0.))))))
    if canopy is not None:
        return CrownRelief(canopy.crest_height, width, scale, parting)
    area = max(p.area for p in patches)
    points = np.concatenate([p.vertices for p in patches if p.area >= .10 * area])
    roof = points[(abs(points[:, 0]) < .64 * width) & (abs(points[:, 1]) < .48 * width), 2]
    crest = np.quantile(roof, .95) if len(roof) else bed.cap_radius(np.array([[0., 0., 1.]]))[0]
    return CrownRelief(float(crest), width, scale, parting)


@dataclass(frozen=True)
class SourceFaceProvenance:
    """Indices in the original evaluated mesh's loop_triangles, never a solve proxy."""

    exterior_triangles: np.ndarray
    anatomy_triangles: np.ndarray
    accessory_triangles: np.ndarray


def _face_provenance(mesh, patches, accessories, anatomy):
    indices = np.empty(len(mesh.loop_triangles), np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", indices)

    def ids(items):
        return np.concatenate([p.source_polygons for p in items]) if items else np.empty(0, np.int32)

    is_anatomy = np.isin(indices, anatomy)
    is_accessory = np.isin(indices, ids(accessories)) & ~is_anatomy
    is_exterior = np.isin(indices, ids(patches)) & ~(is_anatomy | is_accessory)
    return SourceFaceProvenance(*(np.flatnonzero(mask).astype(np.int32)
                                  for mask in (is_exterior, is_anatomy, is_accessory)))


@dataclass(frozen=True)
class SourceAnalysis:
    frame: CanonicalFrame
    patches: list[Patch]
    scalp: UVScalp
    bed: CranialBed
    envelope: StyleEnvelope
    head: HeadBarrier | SphereBarrier | SolidUnion | None
    cavity_folds_excluded: int
    stats: dict
    cascade: bool
    accessories: list[Patch]
    hair_tree: BVHTree
    accessory_tree: BVHTree | None
    accessory_bounds: tuple
    crown_relief: CrownRelief
    parting_profile: PartingProfile
    roof_fill: bool = False
    fused_crown_band: bool = False
    gathered_crown: GatheredCrown | None = None
    updo: Updo | None = None
    flow_mode: str = "DRAPE"
    face_provenance: SourceFaceProvenance | None = None
    guide_color_sampler: Callable | None = None
    side_plaits: tuple[PlaitProfile, ...] = ()
    cavity_tree: BVHTree | None = None
    uv_islands: np.ndarray | None = None
    smart_uv_clean: bool = False
    smart_uv_stats: dict | None = None

    @property
    def cranial_canopy(self):
        return self.scalp.canopy


def analyze_source(context, source, head_obj, config: GroomConfig):
    depsgraph = context.evaluated_depsgraph_get()
    source_eval = source.evaluated_get(depsgraph)
    head_eval = head_obj.evaluated_get(depsgraph) if head_obj is not None else None
    vertices, triangles = _mesh_snapshot(source_eval)
    head_points = _mesh_snapshot(head_eval)[0] if head_eval is not None else None
    uv_data = _uv_island_data(source_eval)
    # Classify once on the native evaluated mesh. Every solve face retains its
    # native polygon ID through welding and into the texture provenance.
    frame, scores, cascade, geometry, material_stats = _measure_source(
        source_eval, vertices, triangles, head_points, config)
    flow_mode = material_stats.get("flow_mode", "DRAPE" if cascade else "COMPACT_SHELL")
    anatomy = material_stats.pop("_anatomy_polygons", np.empty(0, np.int32))
    inserts = material_stats.pop("_insert_solids", ())
    neck = gathered = None
    peeled = []
    if cascade:
        patches, accessories, rejected, inner, neck, points, solve_faces, gathered = geometry
        main_triangles = (patches[0].triangles if gathered is None else
                          np.concatenate([p.triangles for p in patches if p.component in gathered.components]))
        if inner is not None and flow_mode != "CONNECTED":
            main_triangles = np.concatenate((main_triangles, points[inner]))
        canopy = _tree(main_triangles.reshape(-1, 3), np.arange(main_triangles.size // 3).reshape(-1, 3))
        retained = np.concatenate([p.triangles for p in patches])
        full = _tree(retained.reshape(-1, 3), np.arange(retained.size // 3).reshape(-1, 3))
        if flow_mode == "CONNECTED":
            canopy = full  # Proximal locks may belong to several welded components.
        ray_end = float(np.linalg.norm(retained.reshape(-1, 3), axis=1).max() + .025)
    else:
        patches, accessories, rejected, canopy, full, ray_end, peeled = _source_patches(source_eval, frame, config)
    cavity_triangles = (np.concatenate(peeled) if peeled else
                        _source_cavity_triangles(source_eval, frame, head_eval)
                        if config.exclude_cavity_lining else np.empty((0, 3, 3), dtype=np.float64))
    provenance = _face_provenance(source_eval.data, patches, accessories, anatomy)
    solids = ((_head_barrier(head_eval, frame),) if head_eval is not None else ()) + inserts
    head = None if not solids else solids[0] if len(solids) == 1 else SolidUnion(solids)
    cavity_tree = _mesh_tree(cavity_triangles) if config.exclude_cavity_lining else None
    uv_stats, smart_uv_clean = _smart_uv_summary(uv_data, patches)
    fit_disk, _ = _disk_grid(12, 72)
    bed, hair_hits, head_hits = _fit_bed(canopy, full if gathered is None else canopy, head,
                                       _disk_directions(fit_disk), config.scalp_inset_ratio)
    if neck is not None and head is None:
        bed = CranialBed(bed.coefficients, bed.inset, neck)
    updo = _measure_updo(patches, canopy, bed, cascade) if gathered is None else None
    disk, faces = _disk_grid(36, 112)
    directions = _disk_directions(disk)
    if cascade and head is None and gathered is None:
        bed = _recess_crown(bed, full, directions, ray_end)
        if flow_mode == "CONNECTED":
            bed = _fit_rear_relief(bed, full)
    parting = _solve_parting_profile(full, bed, frame.scale_to_canon, config.parting_mode,
                                     connected=flow_mode == "CONNECTED")
    cranial_canopy = (updo.canopy if updo is not None else _gathered_canopy(canopy) if gathered is not None else
                      _cranial_canopy(patches, bed, head) if cascade and config.cranial_share > 0. else None)
    roof_fill = False
    if (cranial_canopy is None and not cascade and gathered is None and updo is None and
            head is None and config.cranial_share > 0.):
        candidate = _cranial_canopy(patches, bed, head)
        canonical_height = float(np.ptp(vertices[:, 2]) / max(frame.scale_to_canon, 1e-8))
        roof_fill = (candidate is not None and canonical_height > .92 and
                     candidate.crest_height > bed.cap_radius(np.array([[0., 0., 1.]]))[0] + .010)
        if roof_fill:
            cranial_canopy = candidate
    if (gathered is not None or updo is not None) and head is not None:
        c = cranial_canopy
        az = tau * np.arange(len(c.hem)) / len(c.hem)
        cranial_canopy = CranialCanopy(c.surface, c.hem, np.maximum(c.scalp_rim, polar_limit(az)), c.crest_height)
    if cranial_canopy is not None and (head is None or gathered is not None or updo is not None):
        q = np.linalg.norm(disk, axis=1)
        _, phi, _ = spherical(directions)
        _, rim = cranial_canopy.limits(phi)
        extended = q * rim
        directions = polar_vectors(extended, phi)
    r = bed.cap_radius(directions) + .0017  # triangle sag at the single-chart proxy
    if updo is not None:
        shell, _ = cranial_canopy.surface.sample(extended, phi)
        r = shell - config.scalp_inset_ratio - .027
    elif gathered is not None:
        shell, confidence = cranial_canopy.surface.sample(extended, phi)
        tuck = config.scalp_inset_ratio + .022
        weight = quintic((confidence - .34) / .45)
        r = r + weight * (shell - tuck - r)
    elif cranial_canopy is not None and head is None:
        original = polar_limit(phi)
        beyond = extended > original
        if beyond.any():
            shell, _ = cranial_canopy.surface.sample(extended[beyond], phi[beyond])
            tucked = np.minimum(bed.radius(extended[beyond], phi[beyond]), shell - .037)
            a = quintic((extended[beyond] - original[beyond]) / .135)
            r[beyond] += a * (tucked - r[beyond])
            r[beyond] = np.minimum(r[beyond], shell - .027)
    if cranial_canopy is not None and head is None and not accessories and updo is None and flow_mode != "CONNECTED":
        # Near the exposed part, roots sit a hair thickness below the curved
        # exterior, not at the bottom of the bulk volume fit. Keep the deeper
        # fit on the forehead, lateral walls and occiput.
        theta, phi, _ = spherical(directions)
        shell, confidence = cranial_canopy.surface.sample(theta, phi)
        crest = quintic((.80 - theta) / .24) * quintic((.40 - abs(directions[:, 1])) / .28)
        crest *= quintic((confidence - .65) / .29)
        reserve = (.0042 / frame.scale_to_canon + .025 * abs(directions[:, 1]))
        r += crest * np.maximum(shell - reserve - r, 0.)
    if r.min() <= .08:
        raise ValueError("The inferred scalp has nonphysical radii; supply an aligned head mesh")
    if head is not None:
        clearance = config.head_clearance_mm * .001 + .003
        for i, d in enumerate(directions):
            exit_hit = head.exit_ray(d)
            if exit_hit is not None:
                r[i] = max(r[i], exit_hit[0] + clearance / exit_hit[1])
        # Keep the radial chart embedded, even where the head has open or concave features.
        for _ in range(6):
            gap = head.gap(r[:, None] * directions)
            need = gap < clearance - 1e-6
            if not need.any():
                break
            r[need] += 1.6 * (clearance - gap[need]) + .0002
        if np.any(head.gap(r[:, None] * directions) < clearance - 1e-5):
            raise ValueError("The head does not admit an exterior radial scalp at the inferred crown")

    uv = np.asarray(.5 + .48 * disk, dtype=np.float32)
    xyz = np.asarray(frame.scale_to_canon * r[:, None] * directions, dtype=np.float32)
    chart = _tree(np.column_stack((uv, np.zeros(len(uv)))), faces)
    scalp = UVScalp(xyz, uv, faces, chart, frame, cranial_canopy)
    rear_triangles = np.concatenate([p.triangles for p in patches]) if patches else np.empty((0, 3, 3))
    if len(rear_triangles):
        rear_centers = rear_triangles.mean(axis=1)
        rear_cross = np.cross(rear_triangles[:, 1] - rear_triangles[:, 0], rear_triangles[:, 2] - rear_triangles[:, 0])
        rear_area = .5 * np.linalg.norm(rear_cross, axis=1)
        rear_normal = unit(rear_cross)
        rear_mask = (rear_centers[:, 0] < -.05) & (rear_centers[:, 2] < -.45)
        # "Center rear" is the nape contract, not an arbitrary narrow Y
        # slice. Count the rear-facing exterior faces that the plug guard
        # protects, including welded side-to-center nape locks.
        center_rear_mask = rear_mask & (rear_normal[:, 0] < -.18) & (rear_centers[:, 0] < -.06)
        rear_cap_mask = ((rear_centers[:, 0] < -.10) & (np.abs(rear_centers[:, 1]) < .26) &
                         (rear_centers[:, 2] > -.45) & (rear_centers[:, 2] < .32) &
                         (rear_normal[:, 0] < -.18))
        measured_rear_area = float(rear_area[rear_mask].sum())
        measured_center_rear_area = float(rear_area[center_rear_mask].sum())
        measured_rear_cap_area = float(rear_area[rear_cap_mask].sum())
        measured_rear_components = sorted({p.component for p in patches
                                            if np.any((p.triangles.mean(axis=1)[:, 0] < -.05) &
                                                      (p.triangles.mean(axis=1)[:, 2] < -.45))})
    else:
        measured_rear_area = measured_center_rear_area = measured_rear_cap_area = 0.0
        measured_rear_components = []
    stats = dict(front_scores=scores, scale_to_canon=frame.scale_to_canon,
                 origin_world=frame.origin_world.tolist(), scalp_fit_hair_rays=hair_hits,
                 scalp_fit_head_rays=head_hits, source_bbox_world=[vertices.min(0).tolist(), vertices.max(0).tolist()],
                 accessory_components=[p.component for p in accessories],
                  measured_rear_area=measured_rear_area,
                  measured_center_rear_area=measured_center_rear_area,
                  measured_rear_cap_area=measured_rear_cap_area,
                  measured_rear_components=measured_rear_components,
                 excluded_anatomy_faces=rejected if cascade else 0, measured_neck_plug=neck is not None,
                 **material_stats)
    stats.update(smart_uv_mode=config.smart_uv_mode,
                 smart_uv_clean=bool(smart_uv_clean and config.smart_uv_mode != "OFF"),
                 smart_uv_raw_confetti=bool(uv_stats and uv_stats.get("raw_confetti")),
                 smart_uv_stats=uv_stats or {},
                 cavity_barrier_triangles=int(len(cavity_triangles)))
    if cascade:
        stats.update(native_triangles=len(triangles), solve_triangles=solve_faces, dense_proxy=False,
                     crown_recess_ratio=bed.crown_recess, cranial_surface=cranial_canopy is not None)
    if roof_fill:
        stats.update(cranial_surface=True, cranial_roof_fill=True)
    stats.update(parting_mode=parting.mode, parting_detected_mode=parting.detected_mode,
                 parting_confidence=parting.confidence, parting_offset=parting.offset,
                 parting_valley_score=parting.valley_score)
    if updo is not None:
        stats.update(cranial_surface=True, updo_bun_center=updo.bun.center.tolist(),
                     updo_bun_radii=updo.bun.radii.tolist(), updo_bun_axis=updo.bun.axes[:, 2].tolist(),
                     updo_hanging_lobes=list(updo.hanging.components) if updo.hanging is not None else [],
                     updo_temple_lobes=list(updo.temple.components) if updo.temple is not None else [])
    accessory_tree = None
    accessory_bounds = tuple((p.vertices.min(axis=0), p.vertices.max(axis=0)) for p in accessories)
    if accessories:
        accessory_triangles = np.concatenate([p.triangles for p in accessories])
        accessory_tree = _tree(accessory_triangles.reshape(-1, 3),
                                np.arange(accessory_triangles.size // 3).reshape(-1, 3))
    guide_color_sampler = None
    if config.shader_mode == "SOURCE_TEXTURE":
        def guide_color_sampler(positions):
            return sample_source_colors(context, source, frame, positions, config.root_color, provenance)
    return SourceAnalysis(frame, patches, scalp, bed, _envelope(canopy, full, ray_end), head, rejected, stats,
                           cascade, accessories, full, accessory_tree, accessory_bounds,
                           _crown_relief(patches, cranial_canopy, bed, frame.scale_to_canon, parting),
                           parting, roof_fill=roof_fill,
                           fused_crown_band=bool(material_stats.get("material_band_triangles")), gathered_crown=gathered,
                           updo=updo, flow_mode="UPDO" if updo is not None else flow_mode,
                           face_provenance=provenance, guide_color_sampler=guide_color_sampler,
                           side_plaits=_side_plaits(patches) if flow_mode == "CONNECTED" and updo is None else (),
                           cavity_tree=cavity_tree,
                           uv_islands=None if uv_data is None else uv_data[0],
                           smart_uv_clean=bool(smart_uv_clean and config.smart_uv_mode != "OFF"),
                           smart_uv_stats=uv_stats)
