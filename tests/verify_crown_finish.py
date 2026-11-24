"""Native-pixel and evaluated-curve probes for the crown finish."""

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from verify_flagship import _fiber_raster, attribute, mesh_snapshot, native_box, read_preview, world_curves
from verify_parting import _camera_projection


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def _quantile(x):
    return np.round(np.quantile(x, [.1, .5, .9]), 5).tolist()


def crown_apex(groom):
    scene = bpy.context.scene
    deps = bpy.context.evaluated_depsgraph_get()
    cap = groom.data.surface
    m, shift, k, ray = _camera_projection(scene.objects['Groom Camera | Front'].evaluated_get(deps), scene)
    xyz, radii = world_curves(groom.evaluated_get(deps), 32)
    tag = attribute(groom.evaluated_get(deps).data, 'source_component', dtype=np.int32)
    # Compare the annotated groove with the flanks at the same image rows.
    x, y, u, v = box = (550, 152, 647, 172)
    grouped = [tag == -2, tag == 3, tag == 5, (tag != -2) & (tag != 3) & (tag != 5)]
    depth = np.stack([_fiber_raster(xyz[g], radii[g], m, shift, k, box)[0] for g in grouped])
    lead = depth.min(0)
    winner = depth.argmin(0)
    xx, yy = np.meshgrid(np.arange(x, u+1), np.arange(y, v+1))
    center = (xx >= 580) & (xx <= 615)
    left = np.where(xx < 577, lead, np.nan)
    right = np.where(xx > 620, lead, np.nan)
    flank_l, flank_r = (np.nanmedian(np.where(np.isfinite(d), d, np.nan), axis=1) for d in (left, right))
    ref = .5 * (flank_l + flank_r)
    vg, fc = mesh_snapshot(cap)
    tree = BVHTree.FromPolygons(vg.tolist(), fc.tolist(), all_triangles=True)
    origin = ((np.stack((xx, yy, np.zeros_like(xx)), axis=-1)-shift) @ np.linalg.inv(m)).reshape(-1, 3)
    cap_z = [tree.ray_cast(p, ray, 20.)[3] for p in origin]
    cap_z = np.array([np.inf if d is None else d for d in cap_z]).reshape(lead.shape)
    valid = center & np.isfinite(lead) & np.isfinite(ref[:, None])
    recession = 1000. * (lead[valid] - np.broadcast_to(ref[:, None], lead.shape)[valid])
    positions = (np.stack((xx[valid], yy[valid], lead[valid]), axis=-1)-shift) @ np.linalg.inv(m)
    canonical = (positions - np.array(cap.matrix_world)[:3, 3]) @ np.array(cap.matrix_world)[:3, :3]
    canonical /= groom['scale_to_canon']
    p, r = world_curves(groom, 32)
    parent_tag = attribute(groom.data, 'source_component', dtype=np.int32)
    q = p @ m + shift
    crest_segment = ((q[..., 0] >= 566) & (q[..., 0] <= 630) & (q[..., 1] >= y) & (q[..., 1] <= 245))
    crest_segment &= np.isin(parent_tag[:, None], (3, 5)) & (np.arange(p.shape[1]) < 10)
    return dict(box=[580, y, 615, v], sampled=int(center.sum()),
                valid_flank_samples=int(valid.sum()),
                scalp_pixels=int((center & (cap_z < lead)).sum()),
                uncovered_pixels=int((center & ~np.isfinite(np.minimum(cap_z, lead))).sum()),
                recession_mm_p10_p50_p90=_quantile(recession),
                deep_pixels=int((recession > 20.).sum()),
                foremost_pixels=dict(zip(('undercoat', 'outer_wing', 'inner_wing', 'other'),
                                         np.bincount(winner[valid], minlength=4).tolist())),
                exposed_xyz_bounds=np.round(np.quantile(canonical, [.1, .5, .9], axis=0), 4).tolist(),
                early_wing_radius_samples=int(crest_segment.sum()),
                early_wing_radius_mm_p10_p50_p90=_quantile(r[crest_segment] * 1000.))


def finish_lift(groom):
    """Decompose evaluated children in the canonical radial frame."""
    p, _ = world_curves(groom, 32)
    deps = bpy.context.evaluated_depsgraph_get()
    ev, _ = world_curves(groom.evaluated_get(deps), 32)
    ev = ev.reshape(len(p), -1, *p.shape[1:])
    frame = np.array(groom.data.surface.matrix_world)
    axes = frame[:3, :3]
    relative = p - frame[:3, 3]
    canonical = relative @ axes / groom['scale_to_canon']
    comp = attribute(groom.data, 'source_component', dtype=np.int32)
    layer = attribute(groom.data, 'volume_layer', dtype=np.int32)
    inward = attribute(groom.data, 'finish_allowance').reshape(p.shape[:2])
    offset = ev[:, 1:] - p[:, None]
    projected = np.einsum('ncpi,npi->ncp', offset, _unit(relative))
    outside = projected > inward[:, None] + 2e-6
    scalp_zone = (canonical[..., 2] > .05) & (np.linalg.norm(canonical, axis=-1) < .74)
    surface = scalp_zone & (comp[:, None] >= 0) & (layer[:, None] >= 2)
    zone = np.broadcast_to(surface[:, None], projected.shape)
    values = 1000. * projected[zone]
    return dict(samples=len(values), max_outward_mm=float(values.max(initial=0.)),
                outward_p99_mm=float(np.quantile(values, .99)),
                outward_over_2_15_mm=int((values > 2.15).sum()),
                samples_beyond_old_cap=int((outside & zone).sum()),
                inward_over_budget=int(((-projected > inward[:, None]+2e-6) & zone).sum()),
                child_root_delta_mm=float(1000. * np.max(np.linalg.norm(ev[:, :, 0] - p[:, None, 0], axis=-1))))


def outward_spline_clearance(groom, analysis):
    """Check the evaluated Catmull-Rom spans in the extra-lift neighborhood."""
    p, _ = world_curves(groom, 32)
    deps = bpy.context.evaluated_depsgraph_get()
    ev, _ = world_curves(groom.evaluated_get(deps), 32)
    copies = ev.reshape(len(p), -1, *p.shape[1:]).shape[1]
    room = attribute(groom.data, 'outward_allowance').reshape(p.shape[:2])
    eligible = room.max(axis=1) > 0.
    points = ev.reshape(len(p), copies, *p.shape[1:])[eligible, 1:]
    points = analysis.frame.to_canonical(points.reshape(-1, 3)).reshape(-1, p.shape[1], 3)
    mask = np.repeat(room[eligible] > 0., copies-1, axis=0)
    # A changed knot participates in the adjacent cubic control hulls.
    controls = np.pad(mask, ((0, 0), (1, 1)))
    spans = np.logical_or.reduce([controls[:, i:i+p.shape[1]-1] for i in range(4)])
    a, b = points[:, :-1][spans], points[:, 1:][spans]
    before = np.concatenate((points[:, :1], points[:, :-2]), axis=1)[spans]
    after = np.concatenate((points[:, 2:], points[:, -1:]), axis=1)[spans]
    left, right = .5*(b-before), .5*(after-a)
    minimum = np.inf
    penetration = 0
    for t in (.125, .25, .375, .50, .625, .75, .875):
        eased = t*t*(3.-2.*t)
        x = (1.-eased)*a + eased*b + t*(1.-t)*((1.-t)*left - t*right)
        gap = analysis.bed.gap(x)
        minimum = min(minimum, gap.min(initial=np.inf))
        penetration += np.count_nonzero(gap < -1e-5)
    return dict(span_count=int(len(a)), sampled_penetrations=int(penetration),
                min_canonical_gap=float(minimum))


def strand_contrast(path):
    """Measure robust high-frequency contrast on interior lit fringe pixels.

    A local linear gradient vanishes under the symmetric high-pass. Median,
    P75 and transverse-versus-vertical detail keep edge pixels from setting the score.
    """
    image = read_preview(path)
    lum = image @ np.array([.2126, .7152, .0722], dtype=np.float32)
    lum = np.log(.07 + lum)
    result = {}
    step = max(1, round(2 * len(image) / 1200))
    for name, box in {
        'left_wing': (500, 175, 560, 226), 'right_wing': (634, 172, 699, 232),
        'apex': (580, 154, 615, 171), 'center_fringe': (564, 220, 628, 265),
    }.items():
        x, y, u, v = native_box(box, len(image))
        box = lum[y:v, x:u]
        dx = np.abs(box - .5*(lum[y:v, x+step:u+step] + lum[y:v, x-step:u-step]))
        dy = np.abs(box - .5*(lum[y+step:v+step, x:u] + lum[y-step:v-step, x:u]))
        result[name] = dict(transverse_p50_p75=np.quantile(dx, [.50, .75]).tolist(),
                            vertical_p50_p75=np.quantile(dy, [.50, .75]).tolist())
    return result
