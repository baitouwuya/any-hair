"""Pure strand-to-card fitting and the Cards ABI v1 fiber atlas.

Cards are built from native groom trajectories. An optional read-only BVH
supplies local outward normals and a bounded drift correction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from mathutils.bvhtree import BVHTree

from . import native_bridge
from .card_mesh_strips import MIN_STRIP_ROWS, TIP_ARCHETYPES, CardStrip, fit_strand_ribbons


_STATIONS = 65
_AXES = {
    "POS_X": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "NEG_X": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
    "POS_Y": np.array([0.0, 1.0, 0.0], dtype=np.float32),
    "NEG_Y": np.array([0.0, -1.0, 0.0], dtype=np.float32),
}


@dataclass
class _GroomData:
    path: np.ndarray
    color: np.ndarray
    arc: np.ndarray
    root_direction: np.ndarray
    region: np.ndarray
    plait: np.ndarray
    component: np.ndarray
    foreground: np.ndarray
    surface_normal: np.ndarray
    origin: np.ndarray
    scale: float


def _unit(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    return value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-8)


def _smoothstep(value: np.ndarray | float) -> np.ndarray | float:
    t = np.clip(value, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)



def _unorm8(value: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(value, 0.0, 1.0) * 255.0).astype(np.uint8)


def _linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    x = np.clip(linear, 0.0, 1.0)
    return np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * (np.maximum(x, 1e-12) ** (1.0 / 2.4)) - 0.055,
    )


def extract_groom_from_native(
    out: Any,
    max_curves: int = 12000,
) -> tuple[_GroomData, np.ndarray, np.ndarray, str]:
    """Read native trajectories and normalize them into head space."""
    split = int(out.stats.guide_curve_count)
    total = int(out.curve_count)
    if total < 4:
        raise RuntimeError("Native groom returned too few curves for hair cards fitting")

    curve_offsets = native_bridge._view(out.curves.offsets, total + 1, 1).ravel()
    component = native_bridge._view(out.curves.source_component, total, 1).ravel()
    foreground = native_bridge._view(out.curves.foreground_tier, total, 1).ravel()
    braid_id = native_bridge._view(out.curves.braid_bundle, total, 1).ravel()
    attach_comp = native_bridge._view(out.curves.attachment_component, total, 1).ravel()
    updo_region = native_bridge._view(out.curves.updo_region, total, 1).ravel()
    pos_all = native_bridge._view(out.points.positions_xyz, int(out.point_count), 3)
    col_all = native_bridge._view(out.points.source_color_rgba, int(out.point_count), 4)[:, :3]
    normal_all = native_bridge._view(out.points.surf_normal_xyz, int(out.point_count), 3)

    if total <= max_curves:
        selected = np.arange(total, dtype=np.int32)
    else:
        labels, counts = np.unique(component, return_counts=True)
        sparse = labels[(labels >= 0) & (counts >= 5) & (counts <= 64)]
        reserved = np.flatnonzero(np.isin(component, sparse))
        if len(reserved) > max_curves // 8:
            reserved = reserved[np.linspace(0, len(reserved) - 1, max_curves // 8, dtype=int)]
        # Reserve extra samples of authored braid bundles. A proportional draw
        # of the entire groom would leave only a few dozen curves per plait.
        braid_samples = []
        braid_labels = np.unique(braid_id[braid_id >= 0])
        limit_per_braid = max(1, max_curves // (6 * max(len(braid_labels), 1)))
        for label in braid_labels:
            ids = np.flatnonzero(braid_id == label)
            count = min(len(ids), limit_per_braid, max(120, len(ids) // 2))
            braid_samples.append(ids[np.linspace(0, len(ids) - 1, count, dtype=int)])
        if braid_samples:
            reserved = np.unique(np.concatenate((reserved, *braid_samples)))
        available = np.ones(total, dtype=bool)
        available[reserved] = False
        limit = max_curves - len(reserved)
        guides = np.flatnonzero(available[:split])
        fibers = np.flatnonzero(available[split:]) + split
        guide_count = min(len(guides), max(limit // 3, limit - len(fibers)))
        fiber_count = min(len(fibers), limit - guide_count)
        guide_samples = guides[np.linspace(0, len(guides) - 1, guide_count, dtype=int)] if guide_count else np.empty(0, dtype=np.int32)
        fiber_samples = fibers[np.linspace(0, len(fibers) - 1, fiber_count, dtype=int)] if fiber_count else np.empty(0, dtype=np.int32)
        selected = np.sort(np.concatenate((reserved, guide_samples, fiber_samples))).astype(np.int32)

    roots_world = pos_all[curve_offsets[selected]]
    r05, r95 = np.quantile(roots_world, [0.05, 0.95], axis=0)
    span = np.ptp(np.quantile(roots_world, [0.005, 0.995], axis=0), axis=0)
    scale = float(max(float(np.max(span)), 1e-6))
    origin = ((r05 + r95) * 0.5).astype(np.float32)

    region = np.where(attach_comp[selected] > 0, attach_comp[selected], 0).astype(np.int32)
    updo = updo_region[selected]
    coil_mask = (region == 0) & (updo > 0)
    region[coil_mask] = 1000 + updo[coil_mask]
    braid = braid_id[selected]
    plait = np.zeros(len(selected), dtype=bool)
    for braid_index in np.unique(braid[braid >= 0]):
        members = braid == braid_index
        if int(np.count_nonzero(members)) >= 12:
            region[members] = -int(braid_index) - 1
            plait[members] = True

    phases = np.linspace(0.0, 1.0, _STATIONS, dtype=np.float32)
    count = len(selected)
    paths = np.empty((count, _STATIONS, 3), dtype=np.float32)
    colors = np.empty((count, _STATIONS, 3), dtype=np.float32)
    normals = np.empty_like(paths)
    lengths = np.zeros(count, dtype=np.float32)
    root_direction = np.zeros((count, 3), dtype=np.float32)

    for output_index, curve_index in enumerate(selected):
        start, end = int(curve_offsets[curve_index]), int(curve_offsets[curve_index + 1])
        points = (pos_all[start:end] - origin) / scale
        if len(points) < 2:
            continue
        segments = np.linalg.norm(np.diff(points, axis=0), axis=1)
        arc = np.empty(len(points), dtype=np.float32)
        arc[0] = 0.0
        np.cumsum(segments, out=arc[1:])
        length = float(arc[-1])
        lengths[output_index] = length
        if length <= 1e-7:
            continue
        sample = phases * length
        source_color = col_all[start:end]
        source_normal = normal_all[start:end]
        for axis in range(3):
            paths[output_index, :, axis] = np.interp(sample, arc, points[:, axis])
            colors[output_index, :, axis] = np.interp(sample, arc, source_color[:, axis])
            normals[output_index, :, axis] = np.interp(sample, arc, source_normal[:, axis])
            root_direction[output_index, axis] = float(
                np.interp(min(0.075, length), arc, points[:, axis]) - points[0, axis]
            )

    valid = np.isfinite(lengths) & (lengths > 1e-5)
    if np.count_nonzero(valid) < 4:
        raise RuntimeError("Native groom returned too few nondegenerate strands")
    groom = _GroomData(
        path=paths[valid],
        color=np.clip(colors[valid], 0.0, 1.0),
        arc=lengths[valid],
        root_direction=_unit(root_direction[valid]),
        region=region[valid],
        plait=plait[valid],
        component=component[selected][valid],
        foreground=foreground[selected][valid],
        surface_normal=_unit(normals[valid]),
        origin=origin,
        scale=scale,
    )

    if out.scalp.vertex_count >= 3:
        scalp = native_bridge._view(out.scalp.positions_xyz, int(out.scalp.vertex_count), 3)
        scalp_space = (scalp - origin) / scale
        head_center = scalp_space.mean(axis=0).astype(np.float32)
        head_center[2] -= 0.14
    else:
        head_center = groom.path[:, 0].mean(axis=0).astype(np.float32)
        head_center[2] -= 0.24

    front_index = int(out.frame.front_axis)
    front_name = native_bridge.FRONTS[front_index] if 0 <= front_index < len(native_bridge.FRONTS) else "NEG_Y"
    front = _AXES.get(front_name, _AXES["NEG_Y"]).copy()
    return groom, head_center, front, front_name


class _SurfaceReference:
    """An evaluated source BVH used only for nearby smooth normals and drift."""

    def __init__(self, context, source, groom: _GroomData):
        evaluated = source.evaluated_get(context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            transform = np.asarray(evaluated.matrix_world, dtype=np.float64)
            points = np.empty((len(mesh.vertices), 3), dtype=np.float32)
            mesh.vertices.foreach_get("co", points.ravel())
            points = (points @ transform[:3, :3].T + transform[:3, 3] - groom.origin) / groom.scale
            triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
            loops = np.empty_like(triangles)
            mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
            mesh.loop_triangles.foreach_get("loops", loops.ravel())
            normals = np.empty((len(mesh.corner_normals), 3), dtype=np.float32)
            mesh.corner_normals.foreach_get("vector", normals.ravel())
            normals = _unit(normals @ np.linalg.pinv(transform[:3, :3]))
            self.tree = BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True) if len(triangles) else None
            self.points = points
            self.triangles = triangles
            self.normals = normals[loops]
        finally:
            evaluated.to_mesh_clear()

    def front_depth(self, points: np.ndarray, front: np.ndarray) -> np.ndarray:
        """Find nearby forward-facing fringe at a given height and lateral position."""
        depths = np.full(len(points), np.nan, dtype=np.float32)
        if self.tree is not None:
            for i, point in enumerate(points):
                hit, normal, _, _ = self.tree.ray_cast(point + 0.26 * front, -front, 0.46)
                if hit is not None and np.dot(normal, front) > 0.06:
                    depths[i] = np.dot(hit, front)
        return depths

    def crown_height(self, points: np.ndarray) -> np.ndarray:
        """Measure nearby upward-facing support for the crown under-ribbons."""
        heights = np.full(len(points), np.nan, dtype=np.float32)
        if self.tree is not None:
            up = np.array([0.0, 0.0, 0.115], dtype=np.float32)
            for i in np.flatnonzero(points[:, 2] > points[:, 2].max() - 0.18):
                hit, normal, _, _ = self.tree.ray_cast(points[i] + up, (0.0, 0.0, -1.0), 0.155)
                if hit is not None and normal.z > 0.15:
                    heights[i] = hit.z
        return heights

    def __call__(self, center: np.ndarray, native: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hits = [] if self.tree is None else [self.tree.find_nearest(point, 0.105) for point in center.tolist()]
        index = np.asarray([i for i, hit in enumerate(hits) if hit[2] is not None], dtype=np.int32)
        normals = np.zeros_like(center)
        offset = np.zeros_like(center)
        confidence = np.zeros(len(center), dtype=np.float32)
        if not len(index):
            return offset, normals, confidence

        hit_points = np.asarray([hits[i][0] for i in index], dtype=np.float32)
        face = np.asarray([hits[i][2] for i in index], dtype=np.int32)
        a, b, c = self.points[self.triangles[face]].transpose(1, 0, 2)
        ab, ac, ap = b - a, c - a, hit_points - a
        dot = lambda x, y: np.einsum("ij,ij->i", x, y)
        xx, xy, yy = dot(ab, ab), dot(ab, ac), dot(ac, ac)
        px, py = dot(ap, ab), dot(ap, ac)
        denominator = np.maximum(xx * yy - xy * xy, 1e-24)
        u = (yy * px - xy * py) / denominator
        v = (xx * py - xy * px) / denominator
        normals[index] = _unit(np.einsum("ij,ijk->ik", np.stack((1 - u - v, u, v), axis=1), self.normals[face]))
        agreement = dot(normals[index], _unit(native[index]))
        distance = np.asarray([hits[i][3] for i in index], dtype=np.float32)
        reliability = _smoothstep((agreement - 0.08) / 0.65) * (1 - _smoothstep(distance / 0.105))
        confidence[index] = 0.73 * reliability
        signed = dot(center[index] - hit_points, normals[index])
        # Only correct bounded normal drift on the same local surface. The
        # queried positions are never used as ribbon stations or mesh vertices.
        displacement = np.clip(0.002 - signed, -0.022, 0.052)
        offset[index] = (displacement * reliability)[:, None] * normals[index]
        return offset, normals, confidence


def _tessellate_to_budget(
    sheets: list[CardStrip],
    groom: _GroomData,
    triangle_budget: int,
    atlas_size: int | None,
) -> dict[str, Any]:
    if not sheets:
        raise RuntimeError("Realistic ribbon fitter produced no cards")

    vertices_list: list[np.ndarray] = []
    normals_list: list[np.ndarray] = []
    uvs_list: list[np.ndarray] = []
    colors_list: list[np.ndarray] = []
    indices_list: list[np.ndarray] = []
    quads_list: list[np.ndarray] = []
    card_ranges: list[tuple[int, int, int, int, int, int]] = []
    vertex_offset = 0
    index_offset = 0

    if atlas_size is not None:
        pad_x, pad_y = _atlas_padding(atlas_size, atlas_size)

    for sheet in sheets:
        grid = np.ascontiguousarray(sheet.points, dtype=np.float32)
        rows, width = grid.shape[:2]
        if rows < MIN_STRIP_ROWS or width not in (2, 3, 4):
            raise RuntimeError(f"Realistic card has invalid grid {grid.shape[:2]}")
        if sheet.layer not in (0, 1, 2) or not 0 <= sheet.tile < 2 * len(TIP_ARCHETYPES):
            raise RuntimeError("Realistic card has an invalid layer or atlas tile")
        if not np.all(np.diff(sheet.v) > 0):
            raise RuntimeError("Realistic card arc length must increase from root to tip")
        if triangle_budget == 15000:
            widths = np.linalg.norm(grid[:, -1] - grid[:, 0], axis=1)
            length = np.linalg.norm(np.diff(grid.mean(axis=1), axis=0), axis=1).sum()
            if length <= 2.0 * np.median(widths):
                raise RuntimeError(f"Realistic {sheet.kind} card has invalid proportions on layer {sheet.layer}")
        normal = _unit(sheet.normals)
        color = np.clip(np.asarray(sheet.colors, dtype=np.float32), 0.0, 1.0)
        if color.shape != grid.shape:
            raise RuntimeError("Realistic card color grid does not match geometry grid")

        tile = int(sheet.tile)
        if atlas_size is None:
            u0, u1 = (tile + 0.012) / 6.0, (tile + 0.988) / 6.0
            v0, v1 = 0.006, 0.994
        else:
            u0 = (tile * atlas_size // 6 + pad_x) / atlas_size
            u1 = ((tile + 1) * atlas_size // 6 - pad_x) / atlas_size
            v0, v1 = pad_y / atlas_size, 1.0 - pad_y / atlas_size
        u_values = np.linspace(u0, u1, width, dtype=np.float32)
        phase = np.clip(np.asarray(sheet.v, dtype=np.float32), 0.0, 1.0)
        if sheet.layer == 1 and sheet.kind in {"long_tail", "plait_lobe"}:
            # Preserve the dense fiber body through the visible return of the curl.
            # The atlas tip is compressed into the overlap between neighboring locks.
            strength = 0.18 if sheet.kind == "long_tail" else 0.09
            phase -= strength * phase ** 3 * (1.0 - phase ** 6)
        v_values = v0 + phase * (v1 - v0)
        uu, vv = np.meshgrid(u_values, v_values)
        uv = np.column_stack((uu.ravel(), vv.ravel())).astype(np.float32)

        a = (np.arange(rows - 1)[:, None] * width + np.arange(width - 1)[None, :]).ravel()
        b = a + 1
        c = a + width + 1
        d = a + width
        quads = np.column_stack((a, b, c, d)).astype(np.int32) + vertex_offset
        tri = np.stack((np.column_stack((a, b, c)), np.column_stack((a, c, d))), axis=1)
        tri = tri.reshape(-1, 3).astype(np.int32) + vertex_offset
        local = grid.reshape(-1, 3)[tri - vertex_offset]
        area = np.linalg.norm(np.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0]), axis=1)
        if not np.all(area > 1e-10):
            raise RuntimeError("Realistic card contains a collapsed triangle")

        vertices = grid.reshape(-1, 3) * groom.scale + groom.origin
        normals = normal.reshape(-1, 3)
        colors_rgba = np.column_stack((color.reshape(-1, 3), np.ones(len(vertices), dtype=np.float32)))
        index_count = len(tri) * 3
        card_ranges.append((vertex_offset, len(vertices), index_offset, index_count, int(sheet.layer), tile))
        vertex_offset += len(vertices)
        index_offset += index_count
        vertices_list.append(vertices.astype(np.float32))
        normals_list.append(normals.astype(np.float32))
        uvs_list.append(uv)
        colors_list.append(colors_rgba.astype(np.float32))
        indices_list.append(tri)
        quads_list.append(quads)

    indices = np.concatenate(indices_list, axis=0)
    if len(indices) > triangle_budget:
        raise RuntimeError(f"Realistic card output exceeds triangle budget {triangle_budget}")
    if triangle_budget == 15000 and len(groom.path) >= 240:
        if not 150 <= len(sheets) <= 240 or len(indices) < 60 * len(sheets):
            raise RuntimeError("Default realistic output failed the card count or triangle density gate")
    range_dtype = np.dtype([
        ("first_vertex", np.int32),
        ("vertex_count", np.int32),
        ("first_index", np.int32),
        ("index_count", np.int32),
        ("layer", np.int32),
        ("tile_id", np.int32),
    ])
    ranges = np.asarray(card_ranges, dtype=range_dtype)
    layer_counts = tuple(int(np.sum(ranges["layer"] == layer)) for layer in range(4))
    tip_counts = np.bincount(ranges["tile_id"] // 2, minlength=len(TIP_ARCHETYPES))
    return {
        "vertices": np.concatenate(vertices_list, axis=0),
        "normals": np.concatenate(normals_list, axis=0),
        "uvs": np.concatenate(uvs_list, axis=0),
        "colors": np.concatenate(colors_list, axis=0),
        "indices": indices,
        "quads": np.concatenate(quads_list, axis=0),
        "card_ranges": ranges,
        "metadata": {
            "solver": "v11_clean_silky_leaf_cards",  # Stable identifier for the strip fitter.
            "tip_model": "v12_adaptive",
            "tip_archetype_counts": dict(zip(TIP_ARCHETYPES, map(int, tip_counts))),
            "source_triangle_count": 0,
            "card_count": int(len(ranges)),
            "triangle_count": int(len(indices)),
            "layer_counts": layer_counts,
            "triangle_budget": int(triangle_budget),
            "card_grid": "long_curved_quad_ribbon",
            "row_count_min": min(len(sheet.points) for sheet in sheets),
            "row_count_max": max(len(sheet.points) for sheet in sheets),
        },
    }


def fit_v11_cards(
    native_groom: Any,
    *,
    context: Any,
    source_obj: Any | None,
    triangle_budget: int,
    profile: str,
    dense_base: bool,
    atlas_size: int,
    bake_atlas: bool,
    seed: int,
) -> dict[str, Any]:
    """Fit realistic ribbons; retain the v11 entry point for the Cards ABI."""
    groom, head_center, front, front_name = extract_groom_from_native(native_groom)
    surface = _SurfaceReference(context, source_obj, groom) if source_obj is not None else None
    sheets = fit_strand_ribbons(groom, head_center, front, triangle_budget, profile, dense_base, surface)
    solved = _tessellate_to_budget(sheets, groom, triangle_budget, atlas_size if bake_atlas else None)
    solved["metadata"].update({
        "frame": {"front_axis": front_name},
        "profile": profile,
        "atlas_resolution": int(atlas_size),
        "native_curve_count": len(groom.path),
    })
    solved["atlas_planes"] = bake_v5_atlas_6tile(atlas_size, atlas_size, seed=seed) if bake_atlas else {}
    return solved


# Keep the earlier Python entry points forwarding to the current fitter.
fit_v10_cards = fit_v9_cards = fit_v11_cards


def _bake_fiber_tile(kind: int, w: int, h: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bake a straight hem, a forked lock, or a tapered strand bundle."""
    rng = np.random.default_rng(seed)
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    blunt, forked, airy = kind < 2, 2 <= kind < 4, kind == 5
    lanes = (15, 16, 12, 16, 11, 8)[kind]
    per_lane = (10, 9, 7, 6, 6, 3)[kind]
    per_lane = max(2, round(per_lane * min(1.0, math.sqrt(w / 320))))
    count = lanes * per_lane
    lane = np.repeat(np.arange(lanes), per_lane)
    lane_u = (lane + 0.5 + rng.uniform(-0.11, 0.11, lanes)[lane]) / lanes
    fine_u = ((np.tile(np.arange(per_lane), lanes) + rng.uniform(0.35, 0.65, count)) / per_lane - 0.5) / lanes
    lateral = 2.0 * lane_u - 1.0
    opacity = rng.uniform(0.92, 1.0, count)
    pigment = np.clip(0.90 + rng.uniform(-0.17, 0.12, lanes)[lane] + rng.uniform(-0.095, 0.095, count), 0.63, 1.05)
    height = rng.uniform(0.16, 0.94, count)
    widths = rng.uniform(1.45, 2.02, count) / count
    if airy:
        widths *= 0.70
    roots_v = rng.uniform(-0.052, 0.055 if airy else -0.008, count)
    # Stable weave with enough drift to avoid ruler-straight synthetic texture.
    bend = rng.uniform(-0.006, 0.006, lanes)[lane] + rng.uniform(-0.0018, 0.0018, count)
    ids = rng.permutation(np.linspace(0.012, 0.988, count, dtype=np.float32))

    start_u = 0.5 + (lane_u - 0.5) * (0.89 if airy else 0.96)
    end_u = start_u.copy()
    if blunt:
        # Feather along the cut by a few fiber widths, without drawing the
        # two sides of the card into the middle of the tile.
        cut_line = 0.945 - (0.008 if kind == 1 else 0.003) * lateral ** 2
        tips = cut_line + rng.uniform(-0.010, 0.010, lanes)[lane] + rng.uniform(-0.030, 0.025, count)
        tips = np.clip(tips, 0.88, 0.98)
    elif forked:
        fork_ends = np.array((0.929, 0.989, 0.887) if kind == 2 else (0.969, 0.908, 0.990, 0.939))
        forks = len(fork_ends)
        fork = lane // (lanes // forks)
        centers = (np.arange(forks) + 0.5 + rng.uniform(-0.095, 0.095, forks)) / forks
        end_u = centers[fork]
        edge = np.clip(2.0 * forks * np.abs(start_u + fine_u - end_u), 0.0, 1.0)
        tips = fork_ends[fork] - 0.048 * edge + rng.uniform(-0.019, 0.010, count)
        tips = np.clip(tips, 0.80, 0.998)
    else:
        end_u = 0.5 + (0.09 if airy else 0.24) * (start_u - 0.5)
        tips = 0.990 - (0.14 if airy else 0.085) * np.abs(lateral) ** 1.4
        tips += rng.uniform(-0.045 if airy else -0.028, 0.009, count)
        tips = np.clip(tips, 0.78, 0.998)

    reach = math.ceil(float(widths.max()) * w * 0.5 + 0.5)
    rows = np.arange(h)[:, None]
    offsets = np.arange(-reach, reach + 1)[None, :]
    canvas = np.zeros((h, w + 2 * (reach + 1), 7), dtype=np.float32)
    for i in range(count):
        lo = max(0, int(roots_v[i] * h))
        hi = min(h, math.ceil(tips[i] * h))
        if hi - lo < 2:
            continue
        phase_rows = v[lo:hi]
        t = np.clip((phase_rows - roots_v[i]) / max(tips[i] - roots_v[i], 1e-6), 0.0, 1.0)
        gather = _smoothstep((phase_rows - 0.22) / 0.25)
        if blunt:
            pinch = 0.0
            strand_spacing = 0.96 - 0.24 * gather
        else:
            pinch_start = 0.70 if forked or airy else 0.80
            pinch = _smoothstep((phase_rows - pinch_start) / max(tips[i] - pinch_start, 0.05))
            strand_spacing = (0.96 - (0.46 if airy else 0.26) * gather) * (1.0 - 0.86 * pinch)
        path = start_u[i] + (end_u[i] - start_u[i]) * pinch + fine_u[i] * strand_spacing
        path += bend[i] * np.sin(math.pi * t)
        px = np.clip(path, 0.009, 0.991) * w - 0.5
        root_fade = _smoothstep((phase_rows - roots_v[i]) / (0.047 if airy else 0.023))
        remaining = np.maximum(0.0, tips[i] - phase_rows)
        tip_fade = _smoothstep(remaining / (0.012 if blunt else 0.017))
        needle = np.sqrt(np.clip(remaining / (0.032 if blunt else 0.10), 0.0, 1.0))
        section = 1.0 - (0.19 if airy else 0.07) * gather
        radius = widths[i] * section * needle * w * 0.5
        edge = 0.93 + 0.07 * (1.0 - lateral[i] ** 2)
        column = np.floor(px + 0.5).astype(np.intp)[:, None] + offsets
        delta = column - px[:, None]
        r = radius[:, None]
        area = np.maximum(0.0, np.minimum(delta + 0.5, r) - np.maximum(delta - 0.5, -r))
        coverage = (area * root_fade[:, None] * tip_fade[:, None] * edge * opacity[i]).astype(np.float32)
        ii = column + reach + 1
        row_index = rows[lo:hi]
        old = canvas[row_index, ii]
        old[..., 0] += coverage * (1.0 - old[..., 0])
        score = coverage * (0.55 + 0.45 * height[i])
        hit = (score > old[..., 1]) & (coverage > 0.0)
        cross = np.clip(delta / np.maximum(r + 0.24, 0.5), -1.0, 1.0)
        crest = np.sqrt(np.maximum(0.0, 1.0 - cross * cross))
        np.copyto(old[..., 1], score, where=hit)
        np.copyto(old[..., 2], 0.49 * cross, where=hit)
        flow = np.clip(np.gradient(path) * h, -0.45, 0.45)
        np.copyto(old[..., 3], -0.24 * flow[:, None] * cross, where=hit)
        np.copyto(old[..., 4], pigment[i] * (0.78 + 0.22 * crest), where=hit)
        np.copyto(old[..., 5], ids[i], where=hit)
        np.copyto(old[..., 6], height[i], where=hit)
        canvas[row_index, ii] = old

    alpha, peak, nx, ny, tone, fiber_id, depth = canvas[:, reach + 1:reach + 1 + w].transpose(2, 0, 1)
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.0))
    neutral = np.stack((nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5, np.ones_like(alpha)), axis=-1)
    body_tone = 0.94 + 0.06 * _smoothstep((v[:, None] + 0.03) / 0.62)
    linear = np.clip((0.06 + 0.94 * tone) * body_tone, 0.0, 1.0)
    rgb = _linear_to_srgb(np.stack((linear, linear * 0.993, linear * 0.983), axis=-1))
    color = np.concatenate((rgb, alpha[..., None]), axis=2)
    data = np.stack((fiber_id, np.broadcast_to(v[:, None], (h, w)), depth,
                     np.clip(0.79 + 0.13 * peak + 0.08 * tone, 0.0, 1.0)), axis=-1)
    return _unorm8(color), _unorm8(neutral), _unorm8(data)


def _dilate_fiber_tile(color: np.ndarray, normal: np.ndarray, data: np.ndarray) -> None:
    """Extend the nearest visible fiber across U, then bridge empty root/tip rows.

    Looking across the flow first preserves phase (and therefore tip color and strand
    ID). This also fills the entire tile gutter without sampling adjacent tiles.
    """
    visible = color[..., 3] > 0
    h, w = visible.shape
    occupied = np.flatnonzero(visible.any(axis=1))
    if not len(occupied):
        return
    cols = np.arange(w, dtype=np.int32)[None, :]
    valid = visible[occupied]
    left = np.maximum.accumulate(np.where(valid, cols, -w), axis=1)
    right = np.minimum.accumulate(np.where(valid, cols, 2 * w)[:, ::-1], axis=1)[:, ::-1]
    nearest_u = np.where(cols - left <= right - cols, left, right)
    row = np.arange(h)
    index = np.searchsorted(occupied, row)
    prev = np.maximum(0, index - 1)
    nxt = np.minimum(len(occupied) - 1, index)
    nearest = np.where(row - occupied[prev] <= occupied[nxt] - row, prev, nxt)
    src_row = occupied[nearest, None]
    src_col = nearest_u[nearest]
    color[..., :3] = color[src_row, src_col, :3]
    # Extend packed lighting data only through the filter footprint. Distant empty
    # areas have neutral normals and AO so coarser mip levels don't pick up ridges.
    near = (np.abs(src_col - cols) <= 3) & (np.abs(src_row - row[:, None]) <= 3)
    normal[...] = np.where(near[..., None], normal[src_row, src_col], (128, 128, 255, 255))
    # G stays a continuous root-to-tip ramp in every texel.
    for channel, neutral in ((0, 128), (2, 128), (3, 255)):
        data[..., channel] = np.where(near, data[src_row, src_col, channel], neutral)


def _atlas_padding(width: int, height: int) -> tuple[int, int]:
    return max(2, width // 192), max(2, height // 192)


def bake_v5_atlas_6tile(width: int, height: int, seed: int) -> dict[int, dict[str, Any]]:
    """Return the three RGBA8 planes in the six-strip Cards ABI v1 layout."""
    color_img, norm_img, data_img = (np.zeros((height, width, 4), dtype=np.uint8) for _ in range(3))
    pad_x, pad_y = _atlas_padding(width, height)
    for tile in range(6):
        x0, x1 = tile * width // 6, (tile + 1) * width // 6
        tw, th = x1 - x0 - 2 * pad_x, height - 2 * pad_y
        baked = _bake_fiber_tile(tile, tw, th, int(seed) + 14783 + tile * 97)
        target = (color_img[:, x0:x1], norm_img[:, x0:x1], data_img[:, x0:x1])
        for plane, pixels in zip(target, baked):
            plane[pad_y:-pad_y, pad_x:-pad_x] = pixels
        target[2][pad_y:-pad_y, :, 1] = baked[2][:, :1, 1]
        target[2][-pad_y:, :, 1] = 255
        _dilate_fiber_tile(*target)

    return {
        native_bridge.AH_CARD_RGBA8_BASE_ALPHA_SRGB: {
            "width": width,
            "height": height,
            "pixels": color_img,
        },
        native_bridge.AH_CARD_RGBA8_TANGENT_NORMAL_LINEAR: {
            "width": width,
            "height": height,
            "pixels": norm_img,
        },
        native_bridge.AH_CARD_RGBA8_DATA_ID_ROOT_DEPTH_AO_LINEAR: {
            "width": width,
            "height": height,
            "pixels": data_img,
        },
    }
