"""Procedural, editable quad caps for explicit scalp binding (world Z up)."""
from __future__ import annotations

from math import pi

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from numpy.lib.stride_tricks import sliding_window_view


_SOURCE = "any_hair_prefab_source"
_FORWARD = "any_hair_prefab_forward"
_UP = Vector((0, 0, 1))
_CARDINALS = {"POS_X": (1, 0, 0), "NEG_X": (-1, 0, 0),
              "POS_Y": (0, 1, 0), "NEG_Y": (0, -1, 0)}
_AZIMUTHS = np.arange(48) * (2 * pi / 48)
_PLANAR = np.column_stack((np.cos(_AZIMUTHS), np.sin(_AZIMUTHS)))
_QUAD_TRIANGLES = ((0, 1, 2), (0, 2, 3), (0, 1, 3), (1, 2, 3))
# Forehead, recession, temporal tab, above-ear arch, retroauricular dip, nape.
_HAIRLINE_AZIMUTH = np.radians([0, 24, 48, 70, 85, 103, 122, 142, 163, 180])
_REALISTIC_HAIRLINE = np.radians([65, 68, 63, 83, 95, 78, 87, 107, 114, 116])
_ANIME_HAIRLINE = np.radians([59, 62, 58, 77, 89, 75, 84, 103, 111, 114])


class _Surface:
    def __init__(self, obj, depsgraph):
        if obj.type != "MESH":
            raise ValueError(f"{obj.name}: expected a mesh object")
        evaluated = obj.evaluated_get(depsgraph)
        if not len(evaluated.data.polygons):
            raise ValueError(f"{obj.name}: the evaluated mesh has no faces")
        self.world = evaluated.matrix_world.copy()
        try:
            self.local = self.world.inverted()
        except ValueError as exc:
            raise ValueError(f"{obj.name}: the world transform is singular") from exc
        self.local_linear = self.local.to_3x3()
        self.world_normal = self.local_linear.transposed()
        corners = np.array([self.world @ Vector(co) for co in evaluated.bound_box])
        if not np.isfinite(corners).all():
            raise ValueError(f"{obj.name}: the world bounds are invalid")
        self.low, self.high = corners.min(axis=0), corners.max(axis=0)
        # Blender builds the evaluated triangle BVH in C. Avoid copying the
        # vertices or triangles of multi-million-face scans into Python.
        self.tree = BVHTree.FromObject(obj, depsgraph, deform=True, cage=False)

    def hit(self, origin, direction, distance):
        local_direction = self.local_linear @ direction
        point, normal, _, _ = self.tree.ray_cast(
            self.local @ origin, local_direction, distance * local_direction.length)
        if point is not None:
            return self.world @ point, (self.world_normal @ normal).normalized()
        return None, None

    def distance(self, origin, direction, limit):
        point, _ = self.hit(origin, direction, limit)
        return (point - origin).length if point is not None else limit


def _profile_blend(preset, aspect):
    if preset == "AUTO":
        return float(np.clip((aspect - 0.83) / 0.24, 0, 1))
    if preset == "REALISTIC":
        return 0.0
    if preset == "ANIME":
        return 1.0
    raise ValueError(f"Unknown prefab scalp preset: {preset!r}")


def _grid(resolution):
    if not isinstance(resolution, int) or not 12 <= resolution <= 96:
        raise ValueError("Prefab scalp resolution must be an integer from 12 to 96")
    core_segments = resolution // 2
    rings = resolution - core_segments
    side = core_segments + 1
    u, v = np.meshgrid(np.linspace(-0.34, 0.34, side), np.linspace(-0.34, 0.34, side))
    disk = [np.column_stack((u.ravel(), v.ravel()))]
    ids = np.arange(side * side).reshape(side, side)
    faces = [np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), axis=-1).reshape(-1, 4)]

    # A square core transitions to concentric quad rings. The circular UV
    # island has no seams or poles, and its outer ring uses even azimuths.
    rim = np.concatenate((ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]))
    x, y = disk[0][rim].T
    start_radius = np.hypot(x, y)
    start_angles = np.unwrap(np.arctan2(x, y))
    end_angles = start_angles[0] - np.arange(rim.size) * (2 * pi / rim.size)
    for ring in range(1, rings + 1):
        fraction = ring / rings
        radius = start_radius + fraction * (1 - start_radius)
        angle = start_angles + fraction * (end_angles - start_angles)
        disk.append(radius[:, None] * np.column_stack((np.sin(angle), np.cos(angle))))
        outer = side * side + (ring - 1) * rim.size + np.arange(rim.size)
        faces.append(np.column_stack((rim, outer, np.roll(outer, -1), np.roll(rim, -1))))
        rim = outer
    disk = np.concatenate(disk)
    x, y = disk.T
    return np.minimum(np.hypot(x, y), 1), np.arctan2(x, y), np.concatenate(faces), disk * 0.49 + 0.5


def _hairline(azimuth, blend):
    angles = np.abs(azimuth)
    profile = (1 - blend) * _REALISTIC_HAIRLINE + blend * _ANIME_HAIRLINE
    segment = np.clip(np.searchsorted(_HAIRLINE_AZIMUTH, angles) - 1, 0, len(profile) - 2)
    t = (angles - _HAIRLINE_AZIMUTH[segment]) / np.diff(_HAIRLINE_AZIMUTH)[segment]
    eased = (1 - np.cos(pi * t)) * 0.5
    return profile[segment] + eased * (profile[segment + 1] - profile[segment])


def _shape(radius, azimuth, blend, axes, hairline=None):
    limit = _hairline(azimuth, blend) if hairline is None else hairline
    # Keep the crown evenly sampled. Apply the angle-dependent hairline
    # gradually over the outer rings to avoid pinching at the temples.
    progress = np.clip((radius - 0.30) / 0.70, 0, 1)
    progress = progress * progress * (3 - 2 * progress)
    half_chord = 0.64 + progress * (np.sin(limit * 0.5) - 0.64)
    polar = 2 * np.arcsin(radius * half_chord)
    lateral = np.sin(polar) * np.sin(azimuth)
    anterior = np.sin(polar) * np.cos(azimuth)
    height = np.cos(polar)
    # Tuck the lateral nape in below the occiput, leaving the ear arch crisp.
    lateral *= 1 - 0.24 * np.maximum(-height, 0) * np.maximum(-np.cos(azimuth), 0)
    width, front, back, dome_height = axes
    return np.column_stack((lateral * width, anterior * np.where(anterior >= 0, front, back),
                            height * dome_height))


def _new_mesh(name, xyz, faces, uv):
    mesh = bpy.data.meshes.new(name)
    try:
        mesh.from_pydata(xyz.tolist(), [], faces.tolist(), shade_flat=False)
        mesh.update()
        layer = mesh.uv_layers.new(name="UVMap", do_init=False)
        layer.uv.foreach_set("vector", uv[faces].astype(np.float32).ravel())
        layer.active_render = True
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise
    return mesh


def build_prefab_scalp_mesh(preset="REALISTIC", *, resolution=40):
    """Return an unlinked quad-disk Mesh in canonical +Y-forward space (metres)."""
    blend = _profile_blend(preset, 0.92)
    radius, azimuth, faces, uv = _grid(resolution)
    axes = (0.091 + blend * 0.012, 0.103, 0.109, 0.094 + blend * 0.008)
    return _new_mesh("PrefabScalp", _shape(radius, azimuth, blend, axes), faces, uv)


def _largest_patch(mask):
    """4-connected roof patch, rejecting isolated flyaways and accessory tips."""
    unseen = {tuple(cell) for cell in np.argwhere(mask)}
    largest = []
    # Row-major traversal gives a deterministic result for equally sized patches.
    for cell in np.argwhere(mask):
        root = tuple(cell)
        if root not in unseen:
            continue
        unseen.remove(root)
        todo = [root]
        patch = []
        while todo:
            y, x = todo.pop()
            patch.append((y, x))
            for neighbor in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    todo.append(neighbor)
        if len(patch) > len(largest):
            largest = patch
    return np.asarray(largest, dtype=np.intp)


def _roof_patch(depths, height_band):
    neighborhoods = sliding_window_view(np.pad(depths, 1, constant_values=-np.inf), (3, 3))
    filtered = np.median(neighborhoods, axis=(2, 3))
    valid = filtered[np.isfinite(filtered)]
    if valid.size < 12:
        return None
    ceiling = np.quantile(valid, 0.95)
    patch = _largest_patch(filtered >= ceiling - height_band)
    if len(patch) < 9:
        return None
    rows, cols = patch.T
    return rows, cols, float(np.quantile(depths[rows, cols], 0.78))


def _roof_seed(hair):
    width = hair.high[:2] - hair.low[:2]
    pitch = width.max() / 61
    if pitch <= 0 or width.min() < 3 * pitch:
        raise ValueError("The hair mesh is too narrow to locate a cranial cavity")
    xs, ys = (np.arange(lo + pitch * 0.5, hi, pitch) for lo, hi in zip(hair.low[:2], hair.high[:2]))
    floor, sky = hair.low[2] - pitch, hair.high[2] + pitch
    travel = sky - floor
    underside = np.full((len(ys), len(xs)), -np.inf)
    exterior = np.full_like(underside, -np.inf)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            point, _ = hair.hit(Vector((x, y, floor)), _UP, travel)
            if point is not None:
                underside[row, col] = point.z
            point, _ = hair.hit(Vector((x, y, sky)), -_UP, travel)
            if point is not None:
                exterior[row, col] = point.z

    height_band = 0.11 * width.min()
    lower = _roof_patch(underside, height_band)
    upper = _roof_patch(exterior, height_band)
    if lower is None and upper is None:
        raise ValueError("The hair has insufficient cranial coverage for a prefab scalp")

    use_upper = lower is None
    if upper is not None and lower is not None:
        upper_radius = np.sqrt(len(upper[0]) / pi) * pitch
        # Normal linings and layered braids still use the underside roof. A
        # broad exterior well above its underside fit signals an occluded dome.
        use_upper = upper[2] - lower[2] > 0.35 * upper_radius

    rows, cols, ceiling = upper if use_upper else lower
    xy = np.array((xs[cols].mean(), ys[rows].mean()))
    scale = max(float(np.sqrt(len(rows) / pi) * pitch), 3 * pitch)
    if use_upper:
        # Start the upward probe just under each column's outer crown. This
        # still finds a thin lining, even when locks block it from below.
        depth = 0.32 * scale
        heights = []
        for row, col in zip(rows, cols):
            top = exterior[row, col]
            if np.isfinite(top):
                point, _ = hair.hit(Vector((xs[col], ys[row], top - depth)), _UP, depth + pitch * 0.01)
                heights.append(point.z if point is not None else top)
        ceiling = float(np.quantile(heights, 0.78))
    return xy, ceiling, scale, use_upper


def _section(surface, xy, z, scale, offsets=(0.0,), *, limit=3.0):
    center = Vector((*xy, z))
    distances = np.empty(len(_PLANAR))
    for index, direction in enumerate(_PLANAR):
        ray = Vector((*direction, 0))
        lateral = ray.cross(_UP)
        rays = [surface.distance(center + lateral * (offset * scale), ray, limit * scale)
                for offset in offsets]
        distances[index] = np.median(rays) / scale
    return distances


def _center_sections(surface, xy, top, scale):
    """Balance opposing interior wall hits between the crown and equator."""
    xy = xy.copy()
    half = len(_PLANAR) // 2
    heights = (0.60, 0.82, 1.04)
    for _ in range(2):
        sections = np.array([_section(surface, xy, top - drop * scale, scale) for drop in heights])
        near, far = sections[:, :half], sections[:, half:]
        paired = (np.minimum(near, far) > 0.21) & (np.maximum(near, far) < 2.5)
        directions = np.broadcast_to(_PLANAR[:half], (*paired.shape, 2))[paired]
        if len(directions) < 8:
            raise ValueError("Could not locate opposing cranial cavity walls")
        asymmetry = (near - far)[paired] * (0.5 * scale)
        correction, *_ = np.linalg.lstsq(directions, asymmetry, rcond=None)
        length = np.linalg.norm(correction)
        xy += 0.85 * correction * min(1.0, 0.6 * scale / max(length, 1e-20))
    walls = _section(surface, xy, top - 0.90 * scale, scale)
    supported = walls[(walls > 0.23) & (walls < 2.6)]
    if len(supported) < 12:
        raise ValueError("Could not estimate the head-sized cross-section")
    return xy, float(np.median(supported) * scale)


def _facing(hair, xy, top, scale, explicit):
    if isinstance(explicit, str) and explicit != "AUTO":
        if explicit not in _CARDINALS:
            raise ValueError(f"Unknown front axis: {explicit!r}")
        return Vector(_CARDINALS[explicit])
    if not isinstance(explicit, str):
        axis = np.asarray(explicit, dtype=float)
        if axis.shape != (3,) or not np.isfinite(axis).all() or abs(axis[2]) > 1e-8:
            raise ValueError("Prefab scalp front must be a finite horizontal direction")
        if np.linalg.norm(axis[:2]) <= 1e-8:
            raise ValueError("Prefab scalp front must be nonzero")
        return Vector((axis[0], axis[1], 0)).normalized()

    # A face aperture makes many parallel rays escape at several lip heights.
    # Contrast opposite directions so bilateral open gaps do not set the sign.
    profiles = np.array([_section(hair, xy, top - drop * scale, scale, (-0.4, -0.2, 0, 0.2, 0.4))
                         for drop in (0.85, 1.05, 1.25, 1.45, 1.65, 1.85)])
    openings = np.clip((profiles - 1.05) / 0.8, 0, 1).mean(axis=0)
    moment = openings @ _PLANAR / len(_PLANAR)
    if np.linalg.norm(moment) < 0.025:
        raise ValueError("The face opening is ambiguous. Set the Front Axis and fit the prefab again.")
    return Vector((*moment, 0)).normalized()


def _cranial_axes(surface, xy, top, scale, forward):
    # Parallel offsets avoid undersizing an entire axis because of one thin
    # stray lock, and the opposing side median ignores remote ponytail hits.
    right = forward.cross(_UP)
    extents = []
    for direction in (right, -right, forward, -forward):
        cross = direction.cross(_UP)
        hits = []
        for drop in (0.64, 0.80, 0.96):
            center = Vector((*xy, top - scale * drop))
            for shift in (-0.18, 0.0, 0.18):
                distance = surface.distance(center + cross * (shift * scale), direction, 1.65 * scale)
                if 0.35 * scale <= distance < 1.64 * scale:
                    hits.append(distance)
        extents.append(float(np.median(hits)) if len(hits) >= 3 else scale)
    side_a, side_b, front, back = extents
    return (side_a + side_b) * 0.5, front, back


def _head_frame(head, xy, scale, forward):
    heights = []
    for x in (-0.28, 0, 0.28):
        for y in (-0.28, 0, 0.28):
            point, _ = head.hit(Vector((xy[0] + x * scale, xy[1] + y * scale, head.high[2] + scale)),
                                -_UP, head.high[2] - head.low[2] + 2 * scale)
            if point is not None:
                heights.append(point.z)
    if len(heights) < 5:
        raise ValueError("The head does not overlap the detected hair crown")
    top = float(np.quantile(heights, 0.85))
    xy, scale = _center_sections(head, xy, top, scale)
    width, front, back = _cranial_axes(head, xy, top, scale, forward)
    height = 0.88 * (width + back) * 0.5
    return Vector((*xy, top - height)), (width, front, back, height)


def _cavity_height(hair, xy, ceiling, scale, occluded):
    height = 0.81 * scale
    center_z = ceiling - height
    if occluded:
        # Keep the ray origin above any broad lower wall of the upper crown.
        # Solid remeshed crowns can have this wall much higher than loose locks.
        start_z = ceiling - 0.36 * scale
        floors = []
        for x in (-0.18, 0, 0.18):
            for y in (-0.18, 0, 0.18):
                start = Vector((xy[0] + x * scale, xy[1] + y * scale, start_z))
                point, _ = hair.hit(start, -_UP, height)
                floors.append(point.z if point is not None else center_z - scale)
        wall = float(np.quantile(floors, 0.75))
        rise = max(0.0, wall + 0.11 * scale - center_z)
        center_z += rise
        height -= rise + min(0.12 * scale, 0.5 * rise)
        if height < 0.25 * scale:
            raise ValueError("The upper crown is too shallow for a prefab scalp")
    return center_z, height


def _laplace(scales, bounds, neighbors, steps=14):
    receivers, senders, count = neighbors
    for _ in range(steps):
        total = np.bincount(receivers, weights=scales[senders], minlength=len(scales))
        scales = np.minimum(bounds, 0.35 * scales + 0.65 * (total / count))
    return scales


def _neighbors(faces, vertex_count):
    edges = np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))
    receivers, senders = np.unique(np.concatenate((edges, edges[:, ::-1])), axis=0).T
    return receivers, senders, np.bincount(receivers, minlength=vertex_count)


def _cavity_bounds(hair, origin, offsets, scale):
    clearance = scale * 0.018
    lengths = np.linalg.norm(offsets, axis=1)
    bounds = np.ones_like(lengths)
    for index, (offset, length) in enumerate(zip(offsets, lengths)):
        ray = Vector(offset).normalized()
        # The near hit bounds the lining. Give the reverse probe enough room
        # to find the outer shell without using distant accessories as support.
        inside = hair.distance(origin, ray, float(length) + clearance)
        reverse_start = float(length) + 0.55 * scale
        outside, _ = hair.hit(origin + ray * reverse_start, -ray, reverse_start)
        limit = min(inside, (outside - origin).length if outside is not None else inside)
        bounds[index] = min(1.0, (limit - clearance) / length)
    return bounds


def _fit_in_cavity(hair, origin, offsets, faces, scale, radius):
    bounds = _cavity_bounds(hair, origin, offsets, scale)
    # Lower the whole dome when many crown rays see a shallow or corrugated
    # lining. This keeps a continuous skull arc instead of tracing each lock.
    crown_support = np.quantile(bounds[radius < 0.56], 0.08)
    dome_adjustment = np.clip(1 - crown_support, 0, 0.23)
    offsets = offsets.copy()
    offsets[:, 2] *= 1 - dome_adjustment
    bounds = _cavity_bounds(hair, origin, offsets, scale)

    # Preserve the template silhouette where the cavity allows it. Spreading
    # sharp inward constraints before averaging suppresses needle-like dents.
    local_origin = hair.local @ origin
    to_local = np.asarray(hair.local_linear)
    polygons = faces.tolist()
    neighbors = _neighbors(faces, len(offsets))
    receivers, senders, _ = neighbors
    step_limit = 0.34 * np.linalg.norm(offsets[receivers] - offsets[senders], axis=1) / scale
    for _ in range(12):
        if bounds.min() < 0.25:
            break
        factors = np.minimum(bounds, np.quantile(bounds, 0.10))
        for _ in range(24):
            np.minimum.at(factors, receivers, factors[senders] + step_limit)
        factors = _laplace(factors, factors, neighbors, steps=32)
        xyz = offsets * factors[:, None]
        # Vertex rays alone cannot certify the quads between them. Test the
        # surface against all hair triangles and tighten any affected bounds.
        local = xyz @ to_local.T + np.asarray(local_origin)
        candidate = BVHTree.FromPolygons(local.tolist(), polygons)
        overlaps = hair.tree.overlap(candidate)
        if not overlaps:
            return xyz
        touched_faces = np.fromiter((face for _, face in overlaps), dtype=np.intp)
        touched = np.unique(faces[touched_faces])
        bounds[touched] = np.minimum(bounds[touched], factors[touched] * 0.91)
    raise ValueError("The hair cavity is obstructed or too open for a clean prefab fit")


def _project_to_head(head, origin, offsets, scale, skin_offset):
    if skin_offset > 0.025 * scale:
        raise ValueError("Prefab scalp skin offset must be at most 2.5% of the cranial radius")
    xyz = np.empty_like(offsets)
    for index, offset in enumerate(offsets):
        direction = Vector(offset).normalized()
        point, normal = head.hit(origin, direction, float(np.linalg.norm(offset)) * 1.85)
        if point is None or (point - origin).length < 0.28 * scale or normal.dot(direction) <= 0:
            raise ValueError("The evaluated head has no outward cranial surface along a prefab ray")
        xyz[index] = point + normal * skin_offset - origin
    return xyz


def _head_hair_coverage(hair, origin, xyz, scale):
    uncovered = []
    reach = 1.65 * scale
    spacing = 0.05 * scale
    for index, vertex in enumerate(xyz):
        point = origin + Vector(vertex)
        direction = Vector(vertex).normalized()
        # An outer hit in front of the head is sufficient. If the centre ray
        # falls through a strand gap, look for the surrounding envelope.
        start = point + direction * reach
        if hair.hit(start, -direction, reach)[0] is not None:
            continue
        across = direction.cross(_UP).normalized()
        if across.length == 0:
            across = Vector((1, 0, 0))
        along = across.cross(direction)
        if not any(hair.hit(start + (across * x + along * y) * spacing, -direction, reach)[0] is not None
                   for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))):
            uncovered.append(index)
    return np.asarray(uncovered, dtype=np.intp)


def _contact_rim(azimuth, radius, contacts):
    # Bound the rim by the innermost contact in each sector. Spread and
    # smooth the setback around the disk so tight turns cannot fold quads.
    sectors = 72
    angle_step = 2 * pi / sectors
    angles = np.arange(sectors) * angle_step
    bins = np.rint(azimuth[contacts] / angle_step).astype(np.intp) % sectors
    limits = np.ones(sectors)
    np.minimum.at(limits, bins, radius[contacts] - 0.026)
    if limits.min() < 0.18:
        raise ValueError("The hair intersects the head too close to the crown for a clean prefab fit")
    distance = np.abs((angles[:, None] - angles + pi) % (2 * pi) - pi)
    rim = np.min(limits + 0.65 * distance, axis=1)
    smooth = 0.5 * rim + 0.25 * (np.roll(rim, 1) + np.roll(rim, -1))
    return np.interp(azimuth, angles, np.minimum(rim, smooth), period=2 * pi)


def _fit_on_head(hair, head, origin, axes, basis, radius, azimuth, faces, blend, skin_offset):
    hairline = _hairline(azimuth, blend)
    rim = np.ones_like(radius)
    local_origin = np.asarray(hair.local @ origin)
    to_local = np.asarray(hair.local_linear)
    # Check both diagonals because Blender can tessellate either way.
    triangles = np.concatenate([faces[:, corners] for corners in _QUAD_TRIANGLES]).tolist()
    for _ in range(10):
        fitted_radius = radius * rim
        offsets = _shape(fitted_radius, azimuth, blend, axes, hairline) @ basis.T
        xyz = _project_to_head(head, origin, offsets, axes[0], skin_offset)
        local = xyz @ to_local.T + local_origin
        candidate = BVHTree.FromPolygons(local.tolist(), triangles, all_triangles=True)
        overlaps = hair.tree.overlap(candidate)
        if overlaps:
            touched_faces = np.fromiter((face % len(faces) for _, face in overlaps), dtype=np.intp)
            contacts = np.unique(faces[touched_faces])
            rim = np.minimum(rim, _contact_rim(azimuth, fitted_radius, contacts))
            continue
        uncovered = _head_hair_coverage(hair, origin, xyz, axes[0])
        if not len(uncovered):
            return xyz
        if np.any(radius[uncovered] < 0.55):
            break
        # Raise the open rim smoothly where exact projection would extend
        # beyond the hair. Use bilateral corrections so the anatomical arcs
        # remain readable even if the hairstyle itself is asymmetric.
        openings = np.abs(azimuth[uncovered])
        openings = np.where(openings < 0.40, 0., openings)
        distance = np.min(np.abs(np.abs(azimuth[:, None]) - openings), axis=1)
        taper = 0.5 + 0.5 * np.cos(pi * np.minimum(distance / 0.62, 1))
        hairline = np.maximum(np.radians(48), hairline - np.radians(4) * taper)
    raise ValueError("The evaluated head extends beyond the cranial hair coverage")


def _check_winding(xyz, faces):
    # Radial rays keep the mapped cap simple. Check both possible quad
    # diagonals so Blender's tessellation can never invert a binding triangle.
    for corners in _QUAD_TRIANGLES:
        a, b, c = np.moveaxis(xyz[faces[:, corners]], 1, 0)
        outward = np.einsum("ij,ij->i", np.cross(b - a, c - a), a + b + c)
        if not np.all(outward > 0):
            raise ValueError("The fitted cap contains collapsed or reversed triangles")


def _publish(hair, head, center, forward, xyz, faces, uv, context):
    name = f"{hair.name}_PrefabScalp"
    previous = next((obj for obj in context.scene.objects if obj != hair and obj != head
                     and obj.type == "MESH" and obj.get(_SOURCE) == hair), None)
    if previous and (previous.modifiers or previous.constraints):
        raise ValueError(f"{previous.name}: remove modifiers and constraints before refitting the prefab scalp")
    mesh = _new_mesh(name, xyz, faces, uv)
    if previous is None:
        obj = bpy.data.objects.new(name, mesh)
        collection = next((c for c in hair.users_collection if c in tuple(context.scene.collection.children_recursive)),
                          context.scene.collection)
        try:
            collection.objects.link(obj)
        except Exception:
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(mesh)
            raise
        obj[_SOURCE] = hair
        obj["is_groom_scalp"] = True
        obj.add_rest_position_attribute = True
        obj.hide_render = True
        obj.color = (0.14, 0.64, 0.52, 1.0)
    else:
        obj = previous
        old_mesh = obj.data
        for material in old_mesh.materials:
            mesh.materials.append(material)
        obj.data = mesh
        if old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
            mesh.name = name
    obj.matrix_world = Matrix.Translation(center)
    obj[_FORWARD] = tuple(forward)
    return obj


def fit_prefab_scalp_to_hair(hair_obj, head_obj=None, preset="AUTO", *, front_axis="AUTO",
                            skin_offset=0.0, resolution=40, context=None):
    """Create or refit the editable scalp for a Z-up hair mesh.

    With a head, project the cap onto evaluated skin and trim hair contacts.
    Otherwise seat the cap in the upper cavity and smooth within its walls.
    skin_offset is in world units.
    Passing a cardinal or a horizontal vector overrides aperture detection.
    Source objects are read through the dependency graph and never modified.
    """
    if hair_obj is None or hair_obj == head_obj:
        raise ValueError("Choose a hair mesh distinct from the optional head mesh")
    if not np.isfinite(skin_offset) or skin_offset < 0 or (head_obj is None and skin_offset != 0):
        raise ValueError("Use a nonnegative skin offset only when a head mesh is supplied")
    _profile_blend(preset, 0.92)
    radius, azimuth, faces, uv = _grid(resolution)
    context = context or bpy.context
    depsgraph = context.evaluated_depsgraph_get()
    hair = _Surface(hair_obj, depsgraph)
    xy, ceiling, scale, occluded = _roof_seed(hair)
    xy, scale = _center_sections(hair, xy, ceiling, scale)
    forward = _facing(hair, xy, ceiling, scale, front_axis)
    right = forward.cross(_UP)
    basis = np.column_stack((np.asarray(right), np.asarray(forward), np.asarray(_UP)))
    if head_obj is not None:
        head = _Surface(head_obj, depsgraph)
        center, axes = _head_frame(head, xy, scale, forward)
    else:
        width, front, back = _cranial_axes(hair, xy, ceiling, scale, forward)
        # A bang can be far in front of the skin. Use the occipital depth as
        # the prior where the frontal interior wall is absent or unreliable.
        front = min(front, 1.02 * back)
        center_z, height = _cavity_height(hair, xy, ceiling, scale, occluded)
        center, axes = Vector((*xy, center_z)), (width, front, back, height)
    width, front, back, _ = axes
    blend = _profile_blend(preset, width / (0.5 * (front + back)))
    if head_obj is not None:
        xyz = _fit_on_head(hair, head, center, axes, basis, radius, azimuth, faces, blend, skin_offset)
    else:
        offsets = _shape(radius, azimuth, blend, axes) @ basis.T
        xyz = _fit_in_cavity(hair, center, offsets, faces, scale, radius)
    _check_winding(xyz, faces)
    return _publish(hair_obj, head_obj, center, forward, xyz, faces, uv, context)
