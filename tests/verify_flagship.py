"""Geometry/pixel comparison for the four original 1200px flagship annotations.

Run with Blender: --python tests/verify_flagship.py -- BEFORE.blend AFTER.blend BEFORE_PNG_DIR AFTER_PNG_DIR
The curve probe is a quarter-span Catmull-Rom raster, not a beauty renderer.
"""

import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree


def rectangle(x, y, u, v):
    return [(x, y), (u, y), (u, v), (x, v)]


VIEWS = (
    ("Front", "Front", (433, 80), {
        "pocket": [(116, 114), (129, 100), (145, 92), (166, 96), (183, 105), (180, 121), (151, 129), (132, 123)],
        "straps": rectangle(125, 82, 221, 124),
    }),
    ("ThreeQuarter", "Three Quarter", (289, 114), {
        "hole": [(99, 81), (145, 76), (165, 99), (158, 129), (146, 158), (117, 164), (106, 140)],
        "zipper": [(62, 75), (94, 41), (142, 42), (194, 56), (231, 82), (209, 116), (156, 91), (108, 89)],
    }),
    ("Side", "Side", (227, 123), {
        "slit": [(231, 57), (243, 63), (260, 82), (268, 101), (274, 125), (256, 122), (244, 102)],
    }),
    ("Back", "Back", (402, 195), {
        "upper": rectangle(143, 25, 251, 121), "rim": rectangle(168, 112, 234, 138),
        "lower": rectangle(121, 137, 235, 274),
    }),
)

# Full-frame coordinates at the reference studio's 1200px framing.
HEM_WINDOWS = {
    "Front": (448, 278, 752, 460), "ThreeQuarter": (438, 318, 762, 519),
    "Side": (435, 278, 735, 467), "Back": (445, 275, 755, 462),
}
UNDER_BANG = (638, 317, 656, 351)
PARTING_CREASE = (538, 174, 595, 221)  # Half-open reference image bounds.
UNDERCOAT_COMPONENT = -2  # Stored component tag, including in archived 1.3.0 blends.
FRINGE_WINDOWS = {"Front": (480, 200, 647, 265), "ThreeQuarter": (244, 205, 443, 266)}


def attribute(data, name, field="value", width=1, dtype=np.float32):
    a = data.attributes[name]
    values = np.empty((len(a.data), width), dtype)
    a.data.foreach_get(field, values.ravel())
    return values if width > 1 else values[:, 0]


def world_curves(obj, knots):
    points = attribute(obj.data, "position", "vector", 3).reshape(-1, knots, 3)
    matrix = np.array(obj.matrix_world, np.float32)
    return points @ matrix[:3, :3].T + matrix[:3, 3], attribute(obj.data, "radius").reshape(-1, knots)


def mesh_snapshot(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    world = np.empty((len(mesh.vertices), 3), np.float32)
    faces = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.vertices.foreach_get("co", world.ravel())
    mesh.loop_triangles.foreach_get("vertices", faces.ravel())
    matrix = np.array(obj.matrix_world, np.float32)
    return world @ matrix[:3, :3].T + matrix[:3, 3], faces


def read_preview(path):
    image = bpy.data.images.load(str(path), check_existing=False)
    w, h = image.size
    try:
        assert w == h and w > 0, (w, h)
        buf = np.empty((h, w, 4), np.float32)
        image.pixels.foreach_get(buf.ravel())
    finally:
        bpy.data.images.remove(image)
    return buf[::-1, :, :3]


def native_box(box, size):
    """Map half-open 1200-space ROI edges to native image pixels."""
    return tuple(round(p * size / 1200) for p in box)


def pixel_probe(buf, xy, select):
    # Geometry is still sampled on the reference grid. Map pixel centers.
    ix, iy = np.floor((xy[select] + .5) * (len(buf) / 1200)).astype(int).T
    rgb = buf[iy, ix]
    bg = np.linalg.norm(rgb - buf[0, -1], axis=1) < .035
    return dict(dark_pct=100 * np.mean((rgb.mean(1) < .36) & ~bg), background_pct=100 * np.mean(bg))


def fringe_band(image, window, step=5):
    return _fringe_luminance_band(image.mean(axis=2), window, step)


def _fringe_luminance_band(image, window, step):
    x, y, u, v = window
    luminance = image[:, x:u]
    broad_reference = .5 * (luminance[y-step:v-step] + luminance[y+step:v+step])
    return float(100 * (broad_reference - luminance[y:v] > .075).mean(axis=1).max())


def reference_fringe_band(image, window):
    """Keep the calibrated broad-band test at its original spatial bandwidth."""
    luminance = image.mean(axis=2)
    size = len(luminance)
    if size != 1200:
        edge = np.arange(1201) * (size / 1200)
        cell = np.minimum(edge.astype(np.intp), size - 1)
        for axis in (0, 1):
            rows = np.moveaxis(luminance, axis, 0)
            integral = np.vstack((np.zeros_like(rows[:1]), np.cumsum(rows, axis=0, dtype=np.float64)))
            integral = integral[cell] + (edge - cell)[:, None] * rows[cell]
            luminance = np.moveaxis(np.diff(integral, axis=0) * (1200 / size), 0, axis)
    return _fringe_luminance_band(luminance, window, 5)


def polygon_mask(poly, X, Y):
    mask = np.zeros(X.shape, bool)
    for (a, b), (c, d) in zip(poly, poly[1:] + poly[:1]):
        if b != d:
            mask ^= ((Y < b) != (Y < d)) & (X < (c - a) * (Y - b) / (d - b) + a)
    return mask


def _fiber_raster(points, radii, m, offset, pixels_per_unit, box, directions=False, *, subdivisions=4,
                  min_projected_radius=0.):
    x, y, x1, y1 = box
    w, h = x1 - x + 1, y1 - y + 1
    stride = w * h
    bins = 12 if directions else 0
    depth = np.full((bins + 1) * stride, np.inf, np.float32)
    u = np.linspace(0., 1., subdivisions + 1, dtype=np.float32)[None, :, None]
    ease = u*u*(3. - 2.*u)
    for start in range(0, len(points), 2400):
        p = points[start:start+2400] @ m + offset
        a, b = p[:, :-1], p[:, 1:]
        prev = np.concatenate((p[:, :1], p[:, :-2]), axis=1)
        after = np.concatenate((p[:, 2:], p[:, -1:]), axis=1)
        t0, t1 = .5*(b-prev), .5*(after-a)
        c, d = a + t0/3., b - t1/3.
        rad = radii[start:start+len(p)] * pixels_per_unit
        expansion = np.maximum(rad[:, :-1], rad[:, 1:])
        low = np.minimum(np.minimum(a, b), np.minimum(c, d))[..., :2] - expansion[..., None]
        high = np.maximum(np.maximum(a, b), np.maximum(c, d))[..., :2] + expansion[..., None]
        keep = ((low[..., 0] <= x1) & (high[..., 0] >= x) & (low[..., 1] <= y1) & (high[..., 1] >= y))
        if not keep.any():
            continue
        da, db = t0[keep, None], t1[keep, None]
        mid = a[keep, None]*(1-ease) + b[keep, None]*ease + u*(1-u)*((1-u)*da-u*db)
        r = rad[:, :-1][keep, None] + u[0, :, 0] * (rad[:, 1:]-rad[:, :-1])[keep, None]
        ax, ay, az = mid[:, :-1].reshape(-1, 3).T
        dx, dy, dz = np.diff(mid, axis=1).reshape(-1, 3).T
        r0, r1 = r[:, :-1].ravel(), r[:, 1:].ravel()
        limit = np.maximum(r0, r1)
        lx = np.maximum(np.ceil(np.minimum(ax, ax+dx)-limit), x).astype(int)
        ly = np.maximum(np.ceil(np.minimum(ay, ay+dy)-limit), y).astype(int)
        hx = np.minimum(np.floor(np.maximum(ax, ax+dx)+limit), x1).astype(int)
        hy = np.minimum(np.floor(np.maximum(ay, ay+dy)+limit), y1).astype(int)
        width = np.maximum(0, hx-lx+1)
        size = width * np.maximum(0, hy-ly+1)
        j = np.repeat(np.arange(len(size)), size)
        i = np.arange(len(j)) - (size.cumsum() - size)[j]
        px, py = lx[j]+i % width[j], ly[j]+i // width[j]
        qx, qy = px-ax[j], py-ay[j]
        f = np.clip((qx*dx[j]+qy*dy[j]) / np.maximum(dx[j]**2+dy[j]**2, 1e-10), 0., 1.)
        r = r0[j] + f*(r1-r0)[j]
        cross = r*r - (qx-f*dx[j])**2 - (qy-f*dy[j])**2
        hit = (cross >= 0.) & (r >= min_projected_radius)
        pix = px[hit]-x+(py[hit]-y)*w
        z = az[j[hit]] + f[hit]*dz[j[hit]] - np.sqrt(cross[hit])/pixels_per_unit
        np.minimum.at(depth, pix, z)
        if directions:
            angle = np.arctan2(dy[j[hit]], dx[j[hit]]) % np.pi
            orient = np.minimum((angle*bins/np.pi).astype(int), bins-1)
            np.minimum.at(depth, pix+(1+orient)*stride, z)
    return depth.reshape(bins+1, h, w)


def _angle_overlap(depth, solid, mask, separation=.018):
    # Two differently oriented fibers within 18 mm of the first visible
    # layer. This is a projected overlap count, not a 3D intersection count.
    depths = depth[1:]
    hit = np.isfinite(depths) & (depths < solid) & (depths < depth[0]+separation)
    return 100 * np.mean((hit & (np.roll(hit, 2, axis=0) | np.roll(hit, 3, axis=0))).any(axis=0)[mask])


def _source_crossings(points, radii, component, leading, solid, m, offset, k, bounds):
    """Different source shells only, excluding the volumetric fill and same-lock fibers."""
    limit = np.minimum(solid, leading)[None] + np.array([.004, .018])[:, None, None]
    previous = np.zeros((2, 12, *leading.shape), dtype=bool)
    crossing = np.zeros((2, *leading.shape), dtype=bool)
    for source in np.unique(component[component >= 0]):
        belongs = component == source
        depth = _fiber_raster(points[belongs], radii[belongs], m, offset, k, bounds, directions=True)[1:]
        hit = (depth[None] < solid) & (depth[None] < limit[:, None])
        different = (np.roll(previous, 2, axis=1) | np.roll(previous, -2, axis=1) |
                     np.roll(previous, 3, axis=1) | np.roll(previous, -3, axis=1))
        crossing |= (hit & different).any(axis=1)
        previous |= hit
    return crossing


def _max_gap(covered):
    bad = np.flatnonzero(~covered)
    return max(map(len, np.split(bad, np.flatnonzero(np.diff(bad) != 1)+1)))


def _layer_continuity(name, curves, radius, support, m, offset, k):
    box = HEM_WINDOWS[name]
    drape = _fiber_raster(curves[~support], radius[~support], m, offset, k, box)[0]
    undercoat = _fiber_raster(curves[support], radius[support], m, offset, k, box)[0]
    depth = np.minimum(drape, undercoat)
    has_hair = np.isfinite(depth)
    leads = (undercoat < drape) & has_hair
    stride = 10
    jointly_covered = has_hair[:-stride] & has_hair[stride:]
    jump = np.where(jointly_covered, depth[stride:], 0.) - np.where(jointly_covered, depth[:-stride], 0.)
    shelf = leads[:-stride] & ~leads[stride:] & jointly_covered & (jump > .004)
    # A shelf is a coherent depth step from short to long, not a few
    # discontinuities at the edges of separate silhouette locks.
    column_count = jointly_covered.sum(1)
    fraction = shelf.sum(1) / np.maximum(column_count, 1)
    result = dict(undercoat_foremost_pct=100 * leads.sum() / max(has_hair.sum(), 1),
                  max_hem_step_row_pct=100 * fraction[column_count >= 60].max(initial=0.))
    if name == "Back":
        # Compare the old center-back buckle with its four immediate neighbors.
        # Report local positive relief, not the curvature of the entire dome.
        x, y, u, v = (582, 265, 622, 299)
        depth = _fiber_raster(curves, radius, m, offset, k, (x, y, u, v))[0]
        sy, sx = (np.arange(275, 289) - y)[:, None], (np.arange(594, 610) - x)[None, :]
        best_neighbor = np.minimum.reduce([depth[sy-6, sx], depth[sy+6, sx],
                                           depth[sy, sx-7], depth[sy, sx+7]])
        center = depth[sy, sx]
        finite = np.isfinite(best_neighbor) & np.isfinite(center)
        relief = best_neighbor[finite] - center[finite]
        result["center_bump_mm"] = float(1000 * relief.max(initial=0.))
    return result


def _finish_volume(groom, p, positions, canonical, comp):
    data = groom.data
    if "ribbon_spread" not in data.attributes:
        return {}
    spread = attribute(data, "ribbon_spread", "vector", 3).reshape(p.shape)
    usable = (attribute(data, "ribbon_finish").reshape(p.shape[:2]) > .8) & (np.linalg.norm(spread, axis=-1) > .0002)
    transverse = spread @ np.array(groom.matrix_world, np.float32)[:3, :3].T
    normal = np.cross(transverse, np.gradient(p, axis=1))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    depth = abs(np.einsum("nckj,nkj->nck", positions[:, 1:] - positions[:, :1], normal)) * 1000.
    clump = np.linalg.norm(attribute(data, "clump_offset", "vector", 3).reshape(p.shape), axis=-1) * 1000.
    x, y, z = np.moveaxis(canonical, -1, 0)
    front = (x > .19) & (z > .08) & (abs(y) < .36)
    result = {}
    for name, tag in [("front_source_locks", comp >= 0), ("front_undercoat", comp == UNDERCOAT_COMPONENT)]:
        mask = usable & front & tag[:, None]
        if not mask.any():
            continue
        measured = depth.transpose(0, 2, 1)[mask]
        result[name] = dict(normal_child_offset_mm_p50_p90=np.quantile(measured, [.5, .9]).tolist(),
                            clump_mm_p90=float(np.quantile(clump[mask], .9)),
                            band_parent_count=int(mask.any(axis=1).sum()))
    return result


def snapshot(groom, image_dir=None, *, region_cameras=True):
    scene, deps = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    p, pr = world_curves(groom, 32)
    g, gr = world_curves(groom.evaluated_get(deps), 32)
    assert len(g) == 3*len(p)
    scalp = groom.data.surface
    scale = float(groom["scale_to_canon"])
    frame = np.array(scalp.matrix_world)
    canonical = (p-frame[:3, 3]) @ frame[:3, :3] / scale
    x, y, z = np.moveaxis(canonical, -1, 0)
    rear = (x < -.10) & (abs(y) < .24) & (z > -.15) & (z < .32)
    tail = z < -.45
    v, f = mesh_snapshot(scalp)
    edges, count = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1),
                             axis=0, return_counts=True)
    rim = v[np.unique(edges[count == 1])]
    rim_c = (rim-frame[:3, 3]) @ frame[:3, :3] / scale
    rim = rim[(rim_c[:, 0] < -.10) & (abs(rim_c[:, 1]) < .1)]
    cap = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
    surface_gap = max(cap.find_nearest(pos)[3] for pos in p[:, 0].tolist())
    source = scene.mesh_to_groom.source_mesh if hasattr(scene, "mesh_to_groom") else None
    if source is None:
        source = next(obj for obj in scene.objects if obj.type == "MESH" and obj.hide_render and obj != scalp)
    v, f = mesh_snapshot(source)
    raw = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
    positions = g.reshape(-1, 3, 32, 3)
    root_dif = np.max(np.linalg.norm(positions[:, :, 0] - p[:, None, 0], axis=-1))
    satellite_gap = np.linalg.norm(positions[:, 1:]-positions[:, :1], axis=-1)
    comp = attribute(groom.data, "source_component", dtype=np.int32)
    geometry_digest = hashlib.sha256()
    for value in (p, pr, comp):
        geometry_digest.update(value.tobytes())
    tail_strands = (tail & (comp[:, None] >= 0)).any(axis=1)
    tip_mask = (comp[:, None] >= 0) & (z > .46)
    materials = scalp.data.materials
    material = materials[0] if len(materials) else None
    opaque = bool(material and material.name == "Scalp | Matte Root Cap" and any(
        n.type == "BSDF_PRINCIPLED" and not n.inputs["Alpha"].is_linked and n.inputs["Alpha"].default_value == 1.
        for n in material.node_tree.nodes))
    canopy = comp == UNDERCOAT_COMPONENT
    stats = dict(front=groom["detected_front_axis"], parents=len(p), evaluated=len(g), canopy=int(canopy.sum()),
                 parent_geometry_sha256=geometry_digest.hexdigest(),
                 primary_long_parents=int(np.count_nonzero(comp == 0)),
                 canopy_tip_world_z_quantiles=np.quantile(p[canopy, -1, 2], [.05, .25, .50, .75, .95]).tolist(),
                 root_delta_mm=float(root_dif*1000), ahoge_z=float(z.max()), ahoge_strands=int(tip_mask.any(1).sum()),
                 root_to_scalp_mm=float(surface_gap * 1000),
                 distal_parents=int(tail_strands.sum()), distal_z=float(z[comp >= 0].min()),
                 distal_non_primary_parents=int(np.count_nonzero(tail_strands & (comp != 0))),
                 rear_parents=int(rear.any(axis=1).sum()), rear_rim_world_z=[float(rim[:, 2].min()), float(rim[:, 2].max())],
                 rear_stacked_pct=100*np.mean(satellite_gap[np.broadcast_to(rear[:, None], satellite_gap.shape)] < 1e-6),
                 opaque_scalp=not scalp.hide_render and opaque,
                 no_occluder=not any("Head Occluder" in o.name for o in scene.objects))
    stats["volumetric_finish"] = _finish_volume(groom, p, positions, canonical, comp)
    if not region_cameras:
        return stats
    ev_component = attribute(groom.evaluated_get(deps).data, "source_component", dtype=np.int32)
    ev_support = ev_component == UNDERCOAT_COMPONENT
    for name, camera_name, shift, masks in VIEWS:
        cam = scene.objects[f"Groom Camera | {camera_name}"].evaluated_get(deps)
        assert cam.data.type == "ORTHO"
        box = np.array([xy for poly in masks.values() for xy in poly])
        lo, hi = box.min(axis=0), box.max(axis=0)
        if name == "Side":
            hi[0] = max(hi[0], 277)
        X, Y = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1))
        matrix = np.array(cam.matrix_world, np.float32)
        frame = np.array(cam.data.view_frame(scene=scene))
        left, bottom = frame[:, :2].min(0)
        right, top = frame[:, :2].max(0)
        k, k_y = 1200/(right-left), 1200/(top-bottom)
        a, b, ray = matrix[:3, :3].T
        ray = -ray
        m = np.stack((k*a, -k_y*b, ray), axis=1)
        origin = matrix[:3, 3]
        offset = np.array([-k*left-.5-shift[0], k_y*top-.5-shift[1], 0], np.float32) - origin @ m
        start = origin + (left+(X+shift[0]+.5)/k)[..., None]*a + (top-(Y+shift[1]+.5)/k_y)[..., None]*b
        def depths(bvh):
            value = [bvh.ray_cast(pos, ray, 20.)[3] for pos in start.reshape(-1, 3)]
            return np.array([z if z is not None else np.inf for z in value]).reshape(X.shape)
        cap_z, raw_z = depths(cap), depths(raw)
        bounds = (*lo, *hi)
        evaluated = _fiber_raster(g, gr, m, offset, k, bounds, directions=name in ("Front", "ThreeQuarter"))
        fiber_z = evaluated[0]
        report = {"camera_matrix": matrix.tolist(), "camera_frame": frame.tolist()}
        report["vertical_continuity"] = _layer_continuity(name, g, gr, ev_support, m,
                                                          offset + np.array((*shift, 0.), dtype=np.float32), k)
        image = read_preview(image_dir/f"Blue_Preview_{name}.png") if image_dir is not None else None
        if image is not None:
            size = len(image)
            report["image_size"] = size
            if name in FRINGE_WINDOWS:
                report["fringe_band_peak_row_pct"] = reference_fringe_band(image, FRINGE_WINDOWS[name])
                report["fringe_band_peak_row_pct_native"] = fringe_band(
                    image, native_box(FRINGE_WINDOWS[name], size), max(1, round(5 * size / 1200)))
        if name in ("Front", "ThreeQuarter"):
            under = _fiber_raster(g[ev_support], gr[ev_support], m, offset, k, bounds)[0]
            source = _fiber_raster(g[~ev_support], gr[~ev_support], m, offset, k, bounds)[0]
            crossings = _source_crossings(g, gr, ev_component, fiber_z, cap_z, m, offset, k, bounds)
        for key, poly in masks.items():
            mask = polygon_mask(poly, X, Y)
            covered = fiber_z < cap_z
            d = fiber_z[mask & covered & np.isfinite(raw_z)]-raw_z[mask & covered & np.isfinite(raw_z)]
            report[key] = dict(scalp_visible_pct=100*np.mean((cap_z[mask] < fiber_z[mask])),
                               groom_background_pct=100*np.mean(~np.isfinite(np.minimum(cap_z[mask], fiber_z[mask]))),
                               raw_covered_pct=100*np.mean(np.isfinite(raw_z[mask])),
                               visible_fiber_depth_p90_mm=float(np.quantile(d, .9)*1000) if len(d) else None)
            if len(evaluated) > 1:
                report[key]["overlap_pct"] = _angle_overlap(evaluated, cap_z, mask)
                report[key]["surface_overlap_pct"] = _angle_overlap(evaluated, cap_z, mask, separation=.004)
                report[key]["source_cross_shell_surface_pct"], report[key]["source_cross_shell_overlap_pct"] = (
                    (100. * crossings[:, mask].mean(axis=1)).tolist())
                visible = mask & covered
                report[key]["undercoat_foremost_pct"] = float(100 * np.count_nonzero(visible & (under < source)) /
                                                              max(1, np.count_nonzero(visible)))
                on_source = visible & (source <= under) & np.isfinite(raw_z)
                offset_from_raw = source[on_source] - raw_z[on_source]
                report[key]["source_leading_depth_p90_mm"] = (float(1000 * np.quantile(offset_from_raw, .9))
                                                              if len(offset_from_raw) else None)
            if image is not None:
                report[key].update(pixel_probe(image, np.stack((X, Y), -1)+shift, mask))
        if name == "Front" and image is not None:
            x, y, u, v = UNDER_BANG
            x, y, u, v = native_box((x, y, u+1, v+1), size)
            examined = image[y:v, x:u]
            report["under_bang"] = dict(near_black_pixels=int(np.count_nonzero(examined.max(2) < .01)),
                                        sampled_pixels=examined.shape[0]*examined.shape[1])
            x, y, u, v = native_box(PARTING_CREASE, size)
            examined = image[y:v, x:u]
            luminance = examined @ np.array([.2126, .7152, .0722], dtype=np.float32)
            report["parting_crease"] = dict(
                near_black_pixels=int(np.count_nonzero(examined.max(2) < .01)),
                sampled_pixels=luminance.size, luminance_p10=float(np.quantile(luminance, .10)))
        if name == "Side":
            editable = _fiber_raster(p, pr, m, offset, k, bounds)[0]
            line = (Y == 100) & (X >= 236) & (X <= 277)
            report["parent_gap_px"] = _max_gap(editable[line] < cap_z[line])
            report["finished_gap_px"] = _max_gap(fiber_z[line] < cap_z[line])
        stats[name] = report
    return stats


if __name__ == "__main__":
    bp, ap, br, ar = map(Path, sys.argv[sys.argv.index("--")+1:])
    values = {}
    for name, blend, imgs in (("1.2.1", bp, br), ("1.3.0", ap, ar)):
        bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
        groom, = (o for o in bpy.context.scene.objects if o.type == "CURVES")
        values[name] = snapshot(groom, imgs)
    for v, *_ in VIEWS:
        for k in ("camera_matrix", "camera_frame"):
            assert np.array_equal(values["1.2.1"][v][k], values["1.3.0"][v][k]), (v, k)
            for row in values.values():
                row[v].pop(k)
    print(json.dumps(values, indent=2, default=lambda x: x.item()), flush=True)
