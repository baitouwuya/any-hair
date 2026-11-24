"""Spline and camera-space probes for the anterior crown parting."""

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from verify_flagship import _fiber_raster, attribute, mesh_snapshot, world_curves


def lateral_part_metrics(points, departure, scale):
    """Use the established lateral body to resolve the handedness of the launch."""
    j = departure
    step = points[:, j + 1] - points[:, j]
    side = np.sign(step[:, 1])
    x, y, z = np.moveaxis(points, -1, 0)
    y = side[:, None] * y
    cohort = ((x[:, j] > .027) & (x[:, j] < .178) & (z[:, j] > .172) &
              (y[:, j] > .025) & (y[:, j] < .205) & (abs(step[:, 1]) > 1.1 * abs(step[:, 0])) &
              (x[:, 0] > .035) & (z[:, 0] > .190) & (abs(y[:, 0]) < .052))
    early = slice(0, j + 1)
    crossing = cohort & (y[:, early].min(1) < -.0003)
    # A hook is a positive X excursion to the outside of both the launch
    # and the downstream direction; exclude sub-millimetre texture wander.
    t = np.diff(x[:, :j + 2], axis=1)
    peak = x[:, 1:j].max(1) - np.maximum(x[:, 0], x[:, j])
    hook = cohort & (peak > .0025) & (t[:, :j].min(1) < -.0015) & (t[:, :j].max(1) > .0015)
    return dict(sampled=int(cohort.sum()), cross_parting=int(crossing.sum()), x_hooks=int(hook.sum()),
                crossing_pct=float(100 * crossing.sum() / max(1, cohort.sum())),
                max_hook_mm=float(1000 * scale * max(0., peak[cohort].max(initial=0.))))


def _camera_projection(cam, scene, resolution=1200):
    frame = np.array(cam.data.view_frame(scene=scene))
    matrix = np.array(cam.matrix_world)
    u, v, back = matrix[:3, :3].T
    k = resolution / np.ptp(frame[:, 0])
    m = np.stack((k * u, -k * v, -back), axis=1)
    shift = np.array([-k * frame[:, 0].min() - .5, k * frame[:, 1].max() - .5, 0.]) - matrix[:3, 3] @ m
    return m, shift, k, -back


def blue_parting_metrics(groom):
    scene = bpy.context.scene
    camera = scene.objects['Groom Camera | Three Quarter']
    assert camera.data.type == 'ORTHO'
    m, shift, k, ray = _camera_projection(camera, scene)
    p, _ = world_curves(groom, 32)
    tag = attribute(groom.data, 'source_component', dtype=np.int32)
    ev = groom.evaluated_get(bpy.context.evaluated_depsgraph_get())
    xyz, radii = world_curves(ev, 32)
    ev_tag = attribute(ev.data, 'source_component', dtype=np.int32)

    box = (345, 152, 410, 188)
    x, y, u, v = box
    q = p @ m + shift
    inside = (q[..., 0] >= x) & (q[..., 0] <= u) & (q[..., 1] >= y) & (q[..., 1] <= v)
    wing = tag == 3
    cap = groom.data.surface
    frame = np.array(cap.matrix_world)
    scale = float(groom['scale_to_canon'])
    canon = (p - frame[:3, 3]) @ frame[:3, :3] / scale
    lead = _fiber_raster(xyz, radii, m, shift, k, box)[0]
    vx, fc = mesh_snapshot(cap)
    tree = BVHTree.FromPolygons(vx.tolist(), fc.tolist(), all_triangles=True)
    xx, yy = np.meshgrid(np.arange(x, u + 1), np.arange(y, v + 1))
    screen = np.stack((xx, yy, np.zeros_like(xx)), axis=-1)
    starts = ((screen - shift) @ np.linalg.inv(m)).reshape(-1, 3)
    d = [tree.ray_cast(point, ray, 20.)[3] for point in starts]
    skin = np.asarray([np.inf if a is None else a for a in d]).reshape(lead.shape)

    # Short routes ending above the temple were suspected of making the
    # knot. Separately count actual silhouette-relevant foremost hits.
    stub = wing & inside.any(1) & (p[:, -1, 2] > .30)
    if stub.any():
        ev_stub = np.repeat(stub, len(xyz) // len(p)) & (ev_tag == 3)
        front_stub = _fiber_raster(xyz[ev_stub], radii[ev_stub], m, shift, k, box)[0]
    else:
        front_stub = np.full_like(lead, np.inf)

    station = min(15, p.shape[1] - 2)
    hand = np.sign(canon[:, station, 1])
    owned = (wing & (canon[:, 0, 0] > .14) & (abs(canon[:, 0, 1]) < .11) &
             (canon[:, 0, 2] > .125) & (hand * (canon[:, station, 1] - canon[:, 0, 1]) > .028))
    early = canon[:, :station + 1, 1] * hand[:, None]
    cross = owned & (early.min(1) < -.0011)
    roots = canon[:, 0]
    sagittal = wing & (roots[:, 0] > .088) & (roots[:, 0] < .195) & (roots[:, 2] > .25) & (abs(roots[:, 1]) < .014)
    pinned = abs(roots[sagittal, 1]) * (1000. * scale)
    side = np.sign(roots[sagittal, 1, None])
    proximal = canon[sagittal, :11, 1] * side
    exposed = np.isfinite(skin) & (skin < lead)
    pz = p[..., 2][inside & wing[:, None]]
    return dict(box=list(box), short_outer_routes=int(stub.sum()),
                short_foremost_pixels=int((np.isfinite(front_stub) & (front_stub <= lead + .00025)).sum()),
                cross_parting=int(cross.sum()), owned_wing_curves=int(owned.sum()),
                sagittal_wing_curves=int(sagittal.sum()),
                sagittal_cross_parting=int((proximal.min(axis=1) < 0.).sum()),
                sagittal_root_offset_mm=np.quantile(pinned, [.1, .5, .9]).tolist() if pinned.size else [],
                peak_wing_z_mm=float(1000 * pz.max(initial=0.)),
                wing_z_p95_mm=float(1000 * np.quantile(pz, .95)) if len(pz) else 0.,
                sampled_pixels=int(lead.size), scalp_exposed_pixels=int(exposed.sum()),
                uncovered_pixels=int((~np.isfinite(np.minimum(skin, lead))).sum()))
