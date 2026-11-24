"""Measured-skin checks for the sculpted crescent and rear locks of the flagship."""

from math import pi

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from verify_flagship import _fiber_raster, attribute, world_curves
from benchmark_blue_hair import FLAGSHIP_SIZE


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def _tree(patch):
    return BVHTree.FromPolygons(patch.vertices.tolist(), patch.indices.tolist(), all_triangles=True)


def _crescent_alignment(patch, points):
    # The test uses independent +X mesh rays. Recover both sides of each
    # visible crescent below their fork, not the field used to synthesize it.
    tree = _tree(patch)
    z = np.arange(.217, -.119, -.007)
    y = np.arange(-.56, .561, .0025)
    boundaries = np.full((len(z), 2, 2, 3), np.nan)
    for row, height in enumerate(z):
        hits = [tree.ray_cast((1.5, col, height), (-1., 0., 0.), 1.25) for col in y]
        for side, sign in enumerate((-1, 1)):
            ids = np.array([i for i, (p, normal, _, _) in enumerate(hits)
                            if sign * y[i] > .055 and p is not None and p.x > .42 and normal.x > .13], dtype=int)
            span = max(np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1), key=len)
            if len(span) >= 12:
                for end, edge in enumerate((span[:3], span[-3:])):
                    boundaries[row, side, end] = np.mean([hits[i][0][:] for i in edge], axis=0)
    data = [[], []]
    probes = [0, 0]
    a, b = points[:, :-1].reshape(-1, 3), points[:, 1:].reshape(-1, 3)
    step = b - a
    for i in range(3, len(z) - 3):
        height = z[i]
        crosses = (np.minimum(a[:, 2], b[:, 2]) < height) & (np.maximum(a[:, 2], b[:, 2]) >= height)
        d = step[crosses]
        q = a[crosses] + d * ((height - a[crosses, 2]) / d[:, 2])[:, None]
        directions = _unit(d)
        for side in range(2):
            raw = boundaries[i-3:i+4, side]
            if not np.isfinite(raw).all():
                continue
            tangents = _unit(np.einsum('i,ijk->jk', np.arange(-3, 4), raw))
            edges = raw[3]
            for j, interval in enumerate(((.10, .25), (.75, .90))):
                for f in np.linspace(*interval, 7):
                    probes[side] += 1
                    pos = edges[0] + f * (edges[1] - edges[0])
                    near = np.flatnonzero((abs(q[:, 1] - pos[1]) < .0045) & (abs(q[:, 0] - pos[0]) < .095))
                    if len(near):
                        foremost = near[q[near, 0].argmax()]
                        angle = np.arccos(np.clip(abs(tangents[j] @ directions[foremost]), 0., 1.))
                        data[side].append(float(np.rad2deg(angle)))
    return {wing: dict(samples=len(angles), probes=total,
                       median_deg=float(np.median(angles)) if angles else None,
                       p90_deg=float(np.quantile(angles, .9)) if angles else None)
            for wing, angles, total in zip(('negative_y', 'positive_y'), data, probes)}


def _rear_relief(patch, points, scale):
    """Compare high-pass radial depths at the same angular bins on source and groom."""
    t0, p0, spacing = .67, pi - .66, .025
    nt, np_ = 37, 53
    theta, phi = np.meshgrid(t0 + spacing * np.arange(nt), p0 + spacing * np.arange(np_), indexing='ij')
    d = np.stack((np.cos(phi) * np.sin(theta), np.sin(phi) * np.sin(theta), np.cos(theta)), axis=-1)
    tree = _tree(patch)
    raw = np.array([1.35 - hit if (hit := tree.ray_cast(1.35 * axis, -axis, 1.20)[3]) is not None else np.nan
                    for axis in d.reshape(-1, 3)]).reshape(d.shape[:2])
    groom = np.full(raw.shape, -np.inf)
    a, b = points[:, :-1], points[:, 1:]
    for u in (.125, .375, .625, .875):
        pos = a + u * (b - a)
        r = np.linalg.norm(pos, axis=-1)
        t = np.arccos(np.clip(pos[..., 2] / np.maximum(r, 1e-10), -1., 1.))
        p = np.arctan2(pos[..., 1], pos[..., 0]) % (2 * pi)
        i = np.rint((t - t0) / spacing).astype(int)
        j = np.rint((p - p0) / spacing).astype(int)
        keep = (i >= 0) & (i < nt) & (j >= 0) & (j < np_)
        np.maximum.at(groom, (i[keep], j[keep]), r[keep])
    valid = np.isfinite(raw) & np.isfinite(groom)
    # A symmetric low-pass removes overall bowl curvature; the residual is
    # millimeter-scale lock relief rather than silhouette height or position.
    def residual(field):
        value = np.where(valid, field, 0.)
        weight = valid.astype(float)
        for _ in range(8):
            for k in (0, 1):
                for a in (value, weight):
                    a[:] = .50 * a + .25 * (np.roll(a, -1, axis=k) + np.roll(a, 1, axis=k))
        return (field - value / np.maximum(weight, 1e-8))[6:-6, 6:-6]

    compare = valid[6:-6, 6:-6]
    skin = residual(raw)[compare]
    hair = residual(groom)[compare]
    span = lambda a: float(np.ptp(np.quantile(a, (.1, .9))) * scale * 1000.)
    return dict(bins=int(compare.sum()), source_p10_p90_mm=span(skin), groom_p10_p90_mm=span(hair),
                matched_relief_gain=float(np.dot(hair, skin) / np.dot(skin, skin)),
                source_groom_correlation=float(np.corrcoef(hair, skin)[0, 1]),
                absolute_depth_error_p90_mm=float(np.quantile(abs(raw[valid] - groom[valid]), .9) * scale * 1000.))


def _rear_intrusion(world, radius, tag, patches, crest):
    """Low-origin tails appearing in front of the long surface in the annotated fin box."""
    scene = bpy.context.scene
    cam = scene.objects['Groom Camera | Back']
    left, top = np.min(np.array(cam.data.view_frame(scene=scene))[:, 0]), np.max(np.array(cam.data.view_frame(scene=scene))[:, 1])
    matrix = np.array(cam.matrix_world)
    a, b, back = matrix[:3, :3].T
    k = 1200 / np.ptp(np.array(cam.data.view_frame(scene=scene))[:, 0])
    m = np.stack((k * a, -k * b, -back), axis=1)
    offset = np.array([-k * left - .5, k * top - .5, 0.]) - matrix[:3, 3] @ m
    box = (545, 195, 595, 295)
    leading = _fiber_raster(world, radius, m, offset, k, box)[0]
    main = _fiber_raster(world[tag == 0], radius[tag == 0], m, offset, k, box)[0]
    tail = [n for n, patch in patches.items() if n and patch.vertices[:, 2].max() < crest - .16 and patch.vertices[:, 2].min() < -.43]
    offenders = {}
    subpixel = {}
    # The tapered, buried launch can graze a sample ray at a diameter below
    # 1/32 of a native preview pixel. Keep that evidence separate from fins.
    min_radius = .5 / 32 * 1200 / FLAGSHIP_SIZE
    for c in tail:
        curves, radii = world[tag == c], radius[tag == c]
        depth = _fiber_raster(curves, radii, m, offset, k, box, subdivisions=16)[0]
        hit = np.isfinite(depth) & (depth <= leading + .00025) & (depth < main - .0005)
        if hit.any():
            resolved = _fiber_raster(curves, radii, m, offset, k, box, subdivisions=16,
                                     min_projected_radius=min_radius)[0]
            finite = hit & np.isfinite(resolved) & (resolved <= leading + .00025) & (resolved < main - .0005)
            if finite.any():
                offenders[int(c)] = int(finite.sum())
            if (hit & ~finite).any():
                subpixel[int(c)] = int((hit & ~finite).sum())
    return dict(box=list(box), tested_components=tail, foremost_intrusion_pixels=offenders,
                subpixel_only_pixels=subpixel, min_native_diameter_px=1 / 32,
                total_intrusion_pixels=sum(offenders.values()))


def lock_flow_snapshot(groom, analysis):
    patches = {p.component: p for p in analysis.patches}
    ev = groom.evaluated_get(bpy.context.evaluated_depsgraph_get())
    world, radius = world_curves(ev, 32)
    tag = attribute(ev.data, 'source_component', dtype=np.int32)
    canonical = analysis.frame.to_canonical(world.reshape(-1, 3)).reshape(world.shape)
    parent_tag = attribute(groom.data, 'source_component', dtype=np.int32)
    return dict(fringe=_crescent_alignment(patches[3], canonical[tag == 3]),
                back=_rear_relief(patches[0], canonical[tag == 0], analysis.frame.scale_to_canon),
                fin=_rear_intrusion(world, radius, tag, patches, analysis.cranial_canopy.crest_height),
                fin_source_parents=int(np.count_nonzero(parent_tag == 4)))
