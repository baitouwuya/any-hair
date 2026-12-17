"""CC0 procedural hairstyles and read-only Blender 5.3 extraction.

python -m ml.data_blender_cc0 --styles high-ponytail updo-bun --count 1
Optional official geometry: --head-blend PATH --head-sha256 HASH --head-object NAME
Optional CC0 fur guides: --groom-blend PATH --groom-sha256 HASH --groom-object NAME
Add --list-heads or --list-grooms to inspect approved files without generating.
--blender-noise uses the bundled Hair Curves Noise tool on our own CC0 guides;
no node graphs, meshes, or Blender source code are included in the samples.
The official female Hair Styles demo is CC-BY-SA and is never read by this pipeline.
Requires NumPy, SciPy and scikit-image; no Blender dependency for the dome modes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

STYLES = ("straight", "wavy", "c-curl", "spiral-drill", "high-ponytail", "twin-tails",
          "updo-bun", "side-swept-bangs", "twin-braids", "layered-bob", "short-crop")
DEMO_URL = "https://www.blender.org/download/demo-files/"


def unit(x):
    return x / np.maximum(1e-15, np.linalg.norm(x, axis=-1, keepdims=True))


class Scalp:
    """Canonical +X forward, +Z up, in metres; query upper head along a radial ray."""
    def __init__(self, radii=(.094, .077, .098), head=None):
        self.radii = np.asarray(radii, float)
        self.head = self.faces = self.tree = None
        if head is not None:
            from scipy.spatial import cKDTree
            self.head, self.faces = head
            self.tree = cKDTree(self.head[self.faces].mean(axis=1))

    def surface(self, direction):
        target = unit(direction) * self.radii
        if self.head is None:
            return target
        # Moller-Trumbore ray hit of the head, seeded by the ellipsoid's predicted surface.
        flat = target.reshape(-1, 3)
        rays = unit(flat)
        idx = self.tree.query(flat, k=min(72, len(self.faces)))[1].reshape(len(flat), -1)
        a, b, c = self.head[self.faces[idx]].transpose(2, 0, 1, 3)
        ab, ac = b - a, c - a
        p = np.cross(rays[:, None, :], ac)
        det = (ab * p).sum(-1)
        valid_det = np.abs(det) > 1e-12
        safe = np.where(valid_det, det, 1.)
        q = np.cross(-a, ab)
        u, v = (-a * p).sum(-1) / safe, (rays[:, None, :] * q).sum(-1) / safe
        depth = (ac * q).sum(-1) / safe
        hits = np.where(valid_det & (u >= 0) & (v >= 0) & (u + v <= 1) & (depth > .02), depth, 0.)
        chosen = hits.max(1)
        if not np.all(chosen > 0):
            # Do not pretend a fallback dome is sampled from a real head.
            raise ValueError("Head ray missed the upper mesh; choose a complete centered head asset")
        return (chosen[:, None] * rays).reshape(target.shape)


def _rotate_on_dome(a, b, t):
    dot = np.clip(a @ b, -.999999, .999999)
    omega = np.arccos(dot)
    return unit(np.sin((1-t) * omega)[:, None] * a + np.sin(t * omega)[:, None] * b)


def _smooth(t):
    return t * t * (3 - 2 * t)


def _cubic(a, b, c, d, t):
    t = t[:, None]
    return (1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t*t*c + t**3*d


def procedural_locks(style, seed, scalp=None, count=34):
    """Root-indexed macro locks with related, spatially coherent crown guide fields."""
    if style not in STYLES or count < 8:
        raise ValueError("Choose a known style and at least eight locks")
    rng = np.random.default_rng(seed)
    scalp = scalp or Scalp((rng.uniform(.086, .101), rng.uniform(.071, .085), rng.uniform(.092, .110)))
    radii = scalp.radii
    curves, widths = [], []
    # Fibonacci dome with a higher front hairline and longer low nape layer.
    zpart = (np.arange(count) + .45) / count
    phi = np.arange(count) * np.pi * (3 - np.sqrt(5.)) + rng.uniform(-np.pi, np.pi)
    phi += rng.normal(0, .08, count)
    front = np.cos(phi)
    floor = -.47 + .65 * np.maximum(front, 0.)
    z = 1 - zpart * (1 - floor)
    roots = np.column_stack((np.sqrt(1-z*z)*np.cos(phi), np.sqrt(1-z*z)*np.sin(phi), z))
    part = rng.uniform(-.18, .18)
    tilt = rng.uniform(-.19, .11)
    toward = np.array([np.cos(tilt), np.sin(tilt), 0.])
    tied = style in {"high-ponytail", "twin-tails", "updo-bun", "twin-braids"}
    main_length = {"straight": .235, "wavy": .225, "c-curl": .130, "spiral-drill": .143,
                   "high-ponytail": .205, "twin-tails": .155, "updo-bun": .085,
                   "side-swept-bangs": .138, "twin-braids": .213, "layered-bob": .117,
                   "short-crop": .043}[style] * rng.uniform(.85, 1.15)
    crown_t = np.linspace(0, 1, 22)
    tail_t = np.linspace(0, 1, 48 if style in {"spiral-drill", "updo-bun", "twin-braids"} else 30)
    lift = rng.uniform(.009, .020)
    for i, r in enumerate(roots):
        side = 1. if r[1] > part else -1.
        radial = unit(np.array([r[0], r[1], 0.]))
        swirl = unit(np.cross([0., 0., 1.], radial))
        radial = unit(radial + swirl * (.43 * z[i]**3) - toward * .24)
        lock_width = rng.uniform(.73, 1.25) * (.014 if style == "short-crop" else .020) * (34 / count)**.45
        if tied:
            anchor = {"high-ponytail": [-.57, 0., .83], "updo-bun": [-.38, 0., .93],
                      "twin-tails": [-.27, side*.84, .52], "twin-braids": [-.78, side*.61, -.19]}[style]
            anchor = unit(np.asarray(anchor))
            path_direction = _rotate_on_dome(r, anchor, .93 * _smooth(crown_t*.72) / _smooth(.72))
            p = scalp.surface(path_direction) + path_direction * (lift * np.sin(np.pi * crown_t / 2))[:, None]
            root = p[0]
            join = p[-1]
            incoming = unit(p[-1] - p[-2])
            handle = join + incoming * .035
            tail = join + np.array([-.075, side*.04 if style != "high-ponytail" else .01*side, -main_length])
            if style == "updo-bun":
                a = 2*np.pi*(1.08*tail_t + i/count)
                # Curl around a common bun core, with a continuously attached feed into the coil.
                core = anchor * (radii + np.array([.027, .017, .036]))
                orbit = core + np.column_stack((.026*np.cos(a), .037*np.sin(a), .024*np.cos(a+.7)))
                orbit = (orbit - core) * (1-.45*tail_t[:, None]) + core
                mix = _smooth(np.minimum(1., tail_t/.29))[:, None]
                q = (1-mix)*(join + tail_t[:, None]*(handle-join)*2) + mix*orbit
                lock_width *= .72
            elif style == "twin-braids":
                t = tail_t
                ribbon = _cubic(join, handle, tail+np.array([.018, -.017*side, .075]), tail, t)
                a = 2*np.pi*(3.0*t + (i % 3)/3.)
                grip = _smooth(np.minimum(1., t/.22)) * (1-.52*t)
                q = ribbon + grip[:, None]*np.column_stack((.018*np.cos(a), .020*np.sin(a), .003*np.cos(2*a)))
                lock_width *= .66
            else:
                q = _cubic(join, handle, tail+np.array([-.052, side*.026, .071]), tail, tail_t)
                lock_width *= .79
        else:
            front_bang = style == "side-swept-bangs" and r[0] > .29
            if front_bang:
                side = 1. if part >= 0 else -1.
                radial = unit(np.array([.73, side*.67, 0.]))
            end_z = max(-.40, min(.73, r[2] - (.18 if style == "short-crop" else .54)))
            edge = unit(np.array([radial[0], radial[1], end_z]))
            path_direction = _rotate_on_dome(r, edge, .98*crown_t)
            p = scalp.surface(path_direction) + path_direction * (lift * np.sin(np.pi * crown_t / 2))[:, None]
            root = p[0]
            join = p[-1]
            incoming = unit(p[-1] - p[-2])
            length = main_length * rng.uniform(.71, 1.27) * (.79 + .22*max(0., r[2]))
            t = tail_t
            sideway = unit(np.cross([0., 0., 1.], radial))
            if style == "short-crop":
                tail = join + radial*.022 + sideway*.012 - np.array([0., 0., length*.24])
            elif front_bang:
                tail = join + np.array([.008, side*.062, -length*.59])
                lock_width *= 1.12
            else:
                tail = join + radial*.033 + np.array([-.024, 0., -length])
            end_handle = tail + radial*.01 + np.array([0., 0., length*.37])
            if style == "layered-bob":
                tail[2] = -.055 + .21 * roots[i, 0] * .20 + rng.normal(0., .014)
                tail[:2] -= .026*radial[:2]  # rolled ends
                end_handle = tail + radial*.042 + np.array([0., 0., length*.30])
            q = _cubic(join, join + incoming*min(.045, length*.36), end_handle, tail, t)
            blend = _smooth(np.minimum(1., t/.27))
            phase = .62*np.sin(phi[i]) + .18*rng.uniform(-1., 1.)
            if style == "wavy":
                a = 2*np.pi*(1.50*t + phase)
                q += blend[:, None] * (.016*np.sin(a)[:, None]*radial + .011*np.cos(a)[:, None]*sideway)
            if style == "c-curl":
                a = 1.25*np.pi*t
                displacement = .041*(1.-np.cos(a))[:, None]*radial - .075*(t - np.sin(a)/(1.25*np.pi))[:, None]*np.array([0, 0, -1])
                q += displacement * blend[:, None]
            if style == "spiral-drill":
                a = 2*np.pi*(2.7*t + phase)
                q += (blend*(.030-.010*t))[:, None]*(np.sin(a)[:, None]*radial + np.cos(a)[:, None]*sideway)
                lock_width *= .77
        centerline = np.vstack((p, q[1:]))
        if not np.array_equal(root, centerline[0]):
            raise ValueError("Lost root during curve generation")
        curves.append(centerline)
        widths.append(lock_width)
    return scalp, curves, np.asarray(widths)


def _curve_setup(curves, widths):
    result = []
    for points, width in zip(curves, widths, strict=True):
        points = np.asarray(points, np.float64)
        points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 2e-7]]
        if len(points) < 3 or not np.isfinite(points).all() or not np.isfinite(width) or width <= 0:
            raise ValueError("Invalid directed centerline")
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        t = s / s[-1]
        # Smooth crown bulk and resilient taper with an asymmetric ridge cross-section.
        profile = width * ((.56 + .44 * _smooth(np.minimum(1., t/.20))) * (1 - .88 * t**2.2))
        result.append((points, profile, s))
    return result


def _tube(locks, seed):
    rng = np.random.default_rng(seed)
    verts, faces, labels, segment = [], [], [], []
    sides = int(rng.choice([7, 8, 9]))
    theta = np.linspace(0, 2*np.pi, sides, endpoint=False)
    cos, sin = np.cos(theta), np.sin(theta)
    offset = 0
    # All ring triangles have an exact source segment (including the terminal caps).
    for k, (p, width, s) in enumerate(locks):
        # Adaptively decimate rings, preserving all centerline vertices in label provenance.
        tang = unit(np.diff(p, axis=0))
        straight = (tang[1:] * tang[:-1]).sum(1) > .998
        keep = np.r_[True, ~straight | (rng.random(len(p) - 2) > .27), True]
        ids = np.flatnonzero(keep)
        p, width = p[ids], width[ids]
        steps = unit(np.diff(p, axis=0))
        axis = unit(np.vstack((steps[0], steps[1:] + steps[:-1], steps[-1])))
        # Parallel-transport-like projection of the last normal, with a stable initial axis.
        initial = np.eye(3)[np.argmin(np.abs(axis[0]))]
        normal, right = [], initial
        for tangent in axis:
            right = unit(right - tangent*(right @ tangent))
            if np.linalg.norm(right) < .9:
                right = unit(np.cross(tangent, np.eye(3)[np.argmin(np.abs(tangent))]))
            normal.append(right)
        normal = np.asarray(normal)
        cross = np.cross(axis, normal)
        ridge = 1 + .17 * np.cos(3*theta + .22)
        ring = (p[:, None, :] + width[:, None, None] * ridge[None, :, None] *
                (normal[:, None, :]*cos[None, :, None] + .67*cross[:, None, :]*sin[None, :, None]))
        verts.append(np.vstack((ring.reshape(-1, 3), p[[0, -1]])))
        i, j = np.meshgrid(np.arange(len(p)-1), np.arange(sides), indexing='ij')
        a, b = i*sides+j, i*sides+(j+1)%sides
        quads = np.stack((a, b, b+sides, a+sides), -1).reshape(-1, 4)
        side = np.stack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]), 1).reshape(-1, 3)
        j = np.arange(sides)
        last = (len(p)-1)*sides
        low = np.column_stack((np.full(sides, len(p)*sides), (j+1)%sides, j))
        high = np.column_stack((np.full(sides, len(p)*sides+1), last+j, last+(j+1)%sides))
        f = np.vstack((side, low, high))
        faces.append(f + offset)
        labels.append(np.full(len(f), k))
        # Pick the untouched source segment closest to the middle of each retained span.
        at = np.searchsorted(s, .5*(s[ids[1:]]+s[ids[:-1]]), side="right") - 1
        segment.append(np.r_[np.repeat(at, 2*sides), np.zeros(sides, int), np.full(sides, len(s)-2)])
        offset += len(verts[-1])
    return np.vstack(verts), np.vstack(faces), np.concatenate(labels), np.concatenate(segment)


def _volume(locks, seed, voxel):
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    rng = np.random.default_rng(seed)
    points = np.vstack([row[0] for row in locks])
    widest = max(float(r.max()) for _, r, _ in locks)
    pitch = voxel * rng.uniform(.89, 1.13)
    margin = widest + 5*pitch
    lo, hi = points.min(0)-margin, points.max(0)+margin
    size = np.ceil((hi-lo)/pitch).astype(int) + 1
    if np.prod(size, dtype=np.int64) > 20_000_000:
        raise ValueError("Voxel grid exceeds budget. Increase --voxel.")
    field = np.full(tuple(size), -5*pitch, np.float32)
    for p, radii, arc in locks:
        # Sub-voxel arc samples of a tapered swept-sphere SDF; sample only its support.
        x = np.linspace(0., arc[-1], int(np.ceil(arc[-1]/(.72*pitch))) + 1)
        swept = np.column_stack([np.interp(x, arc, col) for col in p.T])
        for pos, r in zip(swept, np.maximum(np.interp(x, arc, radii), 1.2*pitch)):
            idx = (pos-lo)/pitch
            ext = r/pitch + 3
            start = np.maximum(np.floor(idx-ext).astype(int), 0)
            end = np.minimum(np.ceil(idx+ext).astype(int)+1, size)
            gx, gy, gz = np.ogrid[start[0]:end[0], start[1]:end[1], start[2]:end[2]]
            d = r - pitch*np.sqrt((gx-idx[0])**2 + (gy-idx[1])**2 + (gz-idx[2])**2)
            block = field[tuple(slice(a,b) for a,b in zip(start, end))]
            np.maximum(d, block, out=block)
    field = gaussian_filter(field, .65)
    noise = gaussian_filter(rng.standard_normal(tuple(size), dtype=np.float32), 1.15)
    field += pitch*.47*noise
    # Keep the isosurface off grid corners to avoid sub-float32 sliver faces.
    field = np.copysign(np.maximum(np.abs(field), .012*pitch), field)
    if any(np.take(field, [0,-1], axis=a).max() >= 0. for a in range(3)):
        raise ValueError("Voxel surface reached grid boundary")
    v, f, _, _ = marching_cubes(field, level=0., spacing=(pitch,)*3, allow_degenerate=False)
    v += lo
    # Make outward winding independent of the skimage gradient convention.
    t = v[f]
    if (t[:, 0] * np.cross(t[:, 1], t[:, 2])).sum() < 0:
        f = f[:, [0, 2, 1]]
    return v, f


def _closest_segment(locks, centers):
    """Exact nearest segment: expand midpoints by the global half-segment bound."""
    from scipy.spatial import cKDTree
    a = np.vstack([p[:-1] for p, _, _ in locks])
    b = np.vstack([p[1:] for p, _, _ in locks])
    k = np.repeat(np.arange(len(locks)), [len(p)-1 for p, _, _ in locks])
    j = np.concatenate([np.arange(len(p)-1) for p, _, _ in locks])
    d, mids = b-a, (a+b)*.5
    half = np.linalg.norm(d, axis=1)*.5
    tree = cKDTree(mids)
    _, nearest = tree.query(centers)
    best = np.empty(len(centers), int)

    def metric(q, idx):
        delta = q-a[idx]
        u = np.clip((delta*d[idx]).sum(-1)/(4*half[idx]**2), 0., 1.)
        residual = delta - u[..., None]*d[idx]
        return (residual*residual).sum(-1)

    bound = np.sqrt(metric(centers, nearest)) + half.max() + 1e-10
    for start in range(0, len(centers), 2048):
        end = min(start+2048, len(centers))
        xs = centers[start:end]
        possible = tree.query_ball_point(xs, bound[start:end], return_sorted=True)
        counts = np.fromiter(map(len, possible), dtype=np.int64, count=len(xs))
        row = np.repeat(np.arange(len(xs)), counts)
        idx = np.concatenate(possible).astype(np.int64, copy=False)
        distances = metric(xs[row], idx)
        order = np.lexsort((idx, distances, row))
        best[start:end] = idx[order[np.r_[0, np.cumsum(counts[:-1])]]]
    return k[best], j[best]


def build_samples(curves, widths, scalp, seed, voxel=.004):
    from .data_cleanroom_vrm import mesh_sample
    locks = _curve_setup(curves, widths)
    # Preserve the original directed guides, not only per-face unit vectors.
    all_points = np.vstack([p for p, _, _ in locks])
    offsets = np.r_[0, np.cumsum([len(p) for p, _, _ in locks])]
    for name in ("ridge", "volumetric"):
        if name == "ridge":
            v, f, lock_id, seg = _tube(locks, seed)
        else:
            v, f = _volume(locks, seed, voxel)
            lock_id, seg = _closest_segment(locks, v[f].mean(1))
        root_to_tip = offsets[lock_id] + seg
        flow = unit(all_points[root_to_tip+1] - all_points[root_to_tip])
        arrays = dict(guide_points=all_points, guide_offsets=offsets, guide_segment=seg)
        if scalp.head is not None:
            arrays.update(head_vertices=scalp.head, head_faces=scalp.faces)
        yield name, mesh_sample(v, f, flow, lock_id, np.zeros(3), float(np.mean(scalp.radii)), closed=True, **arrays)


def _bpy_curves(obj):
    import bpy
    # Realize instances then convert non-poly curves to their evaluated polyline geometry.
    mod = obj.modifiers.new("AnyHair extraction (not saved)", "NODES")
    group = bpy.data.node_groups.new("AnyHair Curve Samples", "GeometryNodeTree")
    mod.node_group = group
    group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    entry = group.nodes.new("NodeGroupInput")
    realize = group.nodes.new("GeometryNodeRealizeInstances")
    sample = group.nodes.new("GeometryNodeResampleCurve")
    if hasattr(sample, "mode"):
        sample.mode = "EVALUATED"
    else:
        sample.inputs["Mode"].default_value = "Evaluated"
    out = group.nodes.new("NodeGroupOutput")
    group.links.new(entry.outputs["Geometry"], realize.inputs["Geometry"])
    group.links.new(realize.outputs["Geometry"], sample.inputs["Curve"])
    group.links.new(sample.outputs["Curve"], out.inputs["Geometry"])
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    geometry = ev.evaluated_geometry()  # keep the owning GeometrySet alive
    curves = geometry.curves
    if curves is None:
        raise ValueError("Evaluated modifier stack does not expose curves; select a guide object instead of a final mesh")
    pos = np.empty((len(curves.points), 3), np.float32)
    offsets = np.empty(len(curves.curves) + 1, np.int32)
    curves.attributes["position"].data.foreach_get("vector", pos.ravel())
    curves.curve_offset_data.foreach_get("value", offsets)
    m = np.asarray(ev.matrix_world)
    return pos @ m[:3, :3].T + m[:3, 3], offsets


def _bpy_essentials_noise(filename, output):
    import bpy
    expected = (Path(bpy.utils.resource_path("LOCAL")) / "datafiles" / "assets" / "nodes"
                / "procedural_hair_node_assets.blend").resolve()
    if Path(filename).resolve() != expected:
        raise PermissionError("Only Blender's bundled procedural hair node library is allowed")
    with np.load(Path(output).with_name("guides.npz"), allow_pickle=False) as z:
        points, offsets, seed = z["points"], z["offsets"], int(z["seed"])
    with bpy.data.libraries.load(filename, link=False) as (_, dest):
        dest.node_groups = ["Hair Curves Noise"]
    group = dest.node_groups[0]
    if group is None:
        raise ValueError("Bundled Hair Curves Noise group not found")
    data = bpy.data.hair_curves.new("CC0 guides")
    data.add_curves(np.diff(offsets).tolist())
    data.attributes["position"].data.foreach_set("vector", np.asarray(points, dtype=np.float32).ravel())
    obj = bpy.data.objects.new("CC0 guides", data)
    bpy.context.scene.collection.objects.link(obj)
    mod = obj.modifiers.new("Bundled Hair Curves Noise (tool)", "NODES")
    wrapper = bpy.data.node_groups.new("CC0 guide perturbation wrapper", "GeometryNodeTree")
    mod.node_group = wrapper
    wrapper.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    wrapper.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    entry, end = wrapper.nodes.new("NodeGroupInput"), wrapper.nodes.new("NodeGroupOutput")
    noise = wrapper.nodes.new("GeometryNodeGroup")
    noise.node_tree = group
    for name, value in {"Distance": .0015, "Factor": 1., "Scale": 8., "Seed": seed % 2**31}.items():
        noise.inputs[name].default_value = value
    poly = wrapper.nodes.new("GeometryNodeCurveSplineType")
    poly.spline_type = "POLY"
    wrapper.links.new(entry.outputs["Geometry"], poly.inputs["Curve"])
    wrapper.links.new(poly.outputs["Curve"], noise.inputs["Geometry"])
    output_poly = wrapper.nodes.new("GeometryNodeCurveSplineType")
    output_poly.spline_type = "POLY"
    wrapper.links.new(noise.outputs["Geometry"], output_poly.inputs["Curve"])
    wrapper.links.new(output_poly.outputs["Curve"], end.inputs["Geometry"])
    bpy.context.view_layer.update()
    p, offs = _bpy_curves(obj)
    if not np.array_equal(offsets, offs):
        raise ValueError(f"Noise tool changed guide topology ({offsets[:5]} to {offs[:5]})")
    # Preserve exact scalp attachments even if the node version starts moving roots.
    p -= np.repeat(p[offs[:-1]] - points[offs[:-1]], np.diff(offs), axis=0)
    if not np.isfinite(p).all() or np.max(np.linalg.norm(p-points, axis=1)) > .01:
        raise ValueError("Bundled noise tool did not produce a bounded shape perturbation")
    np.savez(output, points=p, offsets=offs)


def _worker(argv):
    import bpy
    sys.dont_write_bytecode = True
    if bpy.app.version < (5, 3, 0):
        raise RuntimeError("Blender 5.3+ is required for evaluated GeometrySet extraction")
    role, filename, digest, objname, output = argv
    if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
        raise PermissionError("Blend file changed after review")
    if role == "noise":
        _bpy_essentials_noise(filename, output)
    elif role in {"head", "list-head"}:
        with bpy.data.libraries.load(filename, link=False) as (src, dest):
            dest.texts = [n for n in src.texts if n.casefold() == "readme"]
            if role == "list-head":
                print("Head objects: " + ", ".join(n for n in src.objects if "head" in n.casefold() and not n.startswith("GEO-")))
                return
            if objname not in src.objects:
                raise ValueError("No such head object in the CC0 bundle")
            dest.objects = [objname]
        if not any(t is not None and "public domain under the CC0 license" in t.as_string() for t in dest.texts):
            raise PermissionError("Missing expected CC0 asset bundle notice")
        obj = dest.objects[0]
        if obj.type != "MESH":
            raise ValueError("Select a head mesh")
        # The CC0 kit places objects in a gallery: ignore gallery translation.
        m = np.asarray(obj.matrix_basis)[:3, :3]
        obj.data.calc_loop_triangles()
        vertices = np.asarray([v.co[:] for v in obj.data.vertices]) @ m.T
        faces = np.asarray([f.vertices[:] for f in obj.data.loop_triangles])
        np.savez(output, vertices=vertices, faces=faces)
    else:
        bpy.ops.wm.open_mainfile(filepath=filename, load_ui=False, use_scripts=False)
        if not any("License: CC0" in text.as_string() for text in bpy.data.texts if text.name.casefold() == "license"):
            raise PermissionError("Missing expected CC0 fur demo notice")
        # The official file remembers Blender's sculpt brush asset; it cannot supply geometry.
        brushes = Path(bpy.utils.resource_path("LOCAL")) / "datafiles" / "assets" / "brushes"
        for lib in bpy.data.libraries:
            linked = Path(bpy.path.abspath(lib.filepath)).resolve()
            if linked != (brushes / "essentials_brushes-curve_sculpt.blend").resolve():
                raise PermissionError("Unexpected external .blend library dependency")
            if any(obj.library == lib for obj in bpy.data.objects) or any(g.library == lib for g in bpy.data.node_groups):
                raise PermissionError("External object / node group libraries are not imported")
        if role == "list-groom":
            print("Curve / GN objects: " + ", ".join(o.name for o in bpy.context.scene.objects
                  if o.type in {"CURVES", "CURVE"} or any(m.type == "NODES" for m in o.modifiers)))
            return
        obj = bpy.context.view_layer.objects.get(objname)
        if obj is None:
            raise ValueError("No visible groom object with that name")
        p, offsets = _bpy_curves(obj)
        np.savez(output, points=p, offsets=offsets)


def _call_blender(blender, role, asset, digest, objname, output):
    from .cleanroom import safe_path
    from .paths import is_wsl
    exe = safe_path(blender)

    def native(path):
        if is_wsl() and exe.suffix.casefold() == ".exe":
            return subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()
        return str(path)

    cmd = [str(exe), "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "3",
           "--python", native(Path(__file__).resolve()), "--", "--extract-worker", role,
           native(asset), digest, objname or "-", native(output)]
    subprocess.run(cmd, check=True)


def _normalize_head(vertices, faces):
    # Blender kit faces -Y. Use an upper cranial band to exclude neck and jaw.
    v = np.column_stack((-vertices[:, 1], vertices[:, 0], vertices[:, 2]))
    high, low = np.max(v[:, 2]), np.min(v[:, 2])
    cap = v[v[:, 2] > high - .54*(high-low)]
    lo, hi = np.quantile(cap, [.015, .985], axis=0)
    midpoint = (lo + hi)*.5
    midpoint[2] = high - .45*(high-low)
    scale = .195 / (2*(high - midpoint[2]))
    v = (v-midpoint) * scale
    r = np.r_[(hi[:2]-lo[:2])*.5*scale, .0975]
    if not np.all((r > .035) & (r < .16)):
        raise ValueError("Choose a standalone human head, not a full-body asset")
    return Scalp(r, (v, faces))


def _official(path, digest, root, role):
    from .cleanroom import safe_path, sha256_file
    path = safe_path(path, within=root)
    if role == "head":
        ok = path.name == "human_base_meshes_bundle.blend" and "human-base-meshes-bundle-v1.4.1" in path.parts
    else:
        ok = path.name == "hair_nodes-animal_fur_examples.blend"
    if not ok:
        raise PermissionError(f"Not an approved CC0 {role} file. Hair Styles (female) is CC-BY-SA.")
    if not digest or sha256_file(path) != digest.casefold():
        raise PermissionError(f"{role} requires a SHA-256 pin from a reviewed official download")
    return path


def main():
    from .cleanroom import SOURCE_NAMES, credit, evidence, publish_sample, safe_path
    from .paths import PATHS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--styles", nargs="+", choices=STYLES, default=STYLES)
    ap.add_argument("--count", type=int, default=1, help="Seeds per hairstyle")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--locks", type=int, default=34)
    ap.add_argument("--voxel", type=float, default=.004)
    ap.add_argument("--output", type=Path, default=PATHS.cleanroom_processed)
    ap.add_argument("--source-dir", type=Path, default=PATHS.cleanroom_root / SOURCE_NAMES[0])
    ap.add_argument("--blender", type=Path, default=PATHS.blender_executable)
    ap.add_argument("--blender-noise", action="store_true")
    ap.add_argument("--node-library", type=Path, default=PATHS.blender_executable.parent / "5.3" / "datafiles" / "assets" / "nodes" / "procedural_hair_node_assets.blend")
    for role in ("head", "groom"):
        ap.add_argument(f"--{role}-blend", type=Path)
        ap.add_argument(f"--{role}-sha256")
        ap.add_argument(f"--{role}-object")
        ap.add_argument(f"--list-{role}s", action="store_true")
    args = ap.parse_args()
    if (args.count < 1 or args.locks < 8 or args.seed < 0
            or not np.isfinite(args.voxel) or not .0005 <= args.voxel <= .015):
        ap.error("Require positive count, >=8 locks, nonnegative seed, and voxel size 0.0005..0.015 m")
    out, src = safe_path(args.output), safe_path(args.source_dir)
    generator = evidence(Path(__file__).resolve(), Path(__file__).resolve().parent, "generator")
    cc0 = "CC0-1.0"
    base = credit("Procedural clean-room grooms", "AnyHair contributors", "https://github.com/baitouwuya/any-hair", cc0,
                  "CC0 dedication for the generated geometry and labels, not the generator code.")
    inputs, attrs, scalp, imported = [generator], [base], None, None
    for role in ("head", "groom"):
        blend = getattr(args, f"{role}_blend")
        listing = getattr(args, f"list_{role}s")
        name = getattr(args, f"{role}_object")
        digest = getattr(args, f"{role}_sha256")
        if blend is None:
            if listing or name or digest:
                ap.error(f"--{role}-blend is required")
            continue
        if not listing and not name:
            ap.error(f"--{role}-object is required (list objects with --list-{role}s)")
        path = _official(blend, digest, src, role)
        inputs.append(dict(path=path.relative_to(src).as_posix(), sha256=digest.casefold(), role="scalp" if role == "head" else "asset"))
        attrs.append(credit("Human Base Meshes v1.4.1" if role == "head" else "Animal Fur Examples", "Blender Studio and contributors" if role == "head" else "Simon Thommes / Blender Studio",
                            DEMO_URL, cc0, f"Extracted evaluated geometry from {name or role}."))
        if listing:
            _call_blender(args.blender, f"list-{role}", path, digest.casefold(), name, out)
            return
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out, prefix=".blender-extract-") as work:
            sidecar = Path(work) / "geometry.npz"
            _call_blender(args.blender, role, path, digest.casefold(), name, sidecar)
            with np.load(sidecar, allow_pickle=False) as z:
                if role == "head":
                    scalp = _normalize_head(z["vertices"], z["faces"])
                else:
                    imported = [p for p in np.split(z["points"], z["offsets"][1:-1]) if len(p) > 2]
    noise_path = None
    if args.blender_noise:
        noise_path = safe_path(args.node_library)
        noise_evidence = evidence(noise_path, noise_path.parent, "generator")
        inputs.append(noise_evidence)
    settings = dict(seed=args.seed, locks=args.locks, voxel=args.voxel, head=args.head_object,
                    groom=args.groom_object, blender_noise=args.blender_noise)
    if imported is not None:
        # Preserve the Blender polyline shape, but transfer the attachment to a human scalp.
        # Animal-fur growth direction is the curve's first point convention.
        h = scalp or Scalp()
        roots = np.asarray([p[0] for p in imported])
        spread = float(np.linalg.norm(np.ptp(roots, axis=0)))
        if not np.isfinite(spread) or spread < 1e-6:
            raise ValueError("Selected groom does not have distributed roots")
        rng = np.random.default_rng(args.seed)
        subset = sorted(rng.choice(len(imported), min(args.locks, len(imported)), replace=False))
        center = np.median(roots, axis=0)
        attached = []
        for i in subset:
            p = imported[i]
            shifted = (p - p[0])*(.28/spread)
            outward = unit((p[0]-center)/spread + np.array([0., 0., .43]))
            tip = unit(shifted[1])
            # Rigidly rotate the first segment outward, preserving evaluated shape.
            cross = np.cross(tip, outward)
            sin, cos = np.linalg.norm(cross), np.clip(tip @ outward, -1., 1.)
            if cos < -.999999:
                axis = unit(np.cross(tip, np.eye(3)[np.argmin(np.abs(tip))]))
                shifted = 2*(shifted @ axis)[:, None]*axis - shifted
            elif sin > 1e-7:
                axis = cross/sin
                shifted = shifted*cos + np.cross(axis, shifted)*sin + (shifted @ axis)[:, None]*axis*(1-cos)
            attached.append(shifted + h.surface(outward))
        name = "cc0-evaluated-" + hashlib.sha256(args.groom_object.encode()).hexdigest()[:10]
        examples = [(name, args.seed, h, attached, np.full(len(attached), .008))]
    else:
        examples = ((style, seed, *procedural_locks(style, seed, scalp, args.locks))
                    for style in args.styles for seed in range(args.seed, args.seed + args.count))
    settings.pop("seed")  # the per-sample seed is already in its name and group
    pin = hashlib.sha256(json.dumps([settings, inputs], sort_keys=True).encode()).hexdigest()[:12]
    for style, seed, h, curves, widths in examples:
        if noise_path is not None:
            out.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=out, prefix=".blender-noise-") as work:
                work = Path(work)
                np.savez(work / "guides.npz", points=np.vstack(curves),
                         offsets=np.r_[0, np.cumsum([len(p) for p in curves])], seed=seed)
                _call_blender(args.blender, "noise", noise_path, noise_evidence["sha256"], None, work / "evaluated.npz")
                with np.load(work / "evaluated.npz", allow_pickle=False) as z:
                    curves = np.split(z["points"], z["offsets"][1:-1])
        group = f"{style}:{seed}" if imported is None else f"evaluated:{args.groom_sha256.casefold()}"
        for variant, sample in list(build_samples(curves, widths, h, seed, args.voxel)):
            sample.update(source_style=np.asarray(style), generator_seed=np.asarray(seed),
                          generator_options=np.asarray(json.dumps(settings, sort_keys=True)))
            filename = f"01-{style}-{seed}-{pin}-{variant}.npz"
            print(publish_sample(out, filename, sample, source=SOURCE_NAMES[0], group=group,
                                 variant=variant, license_spdx=cc0, inputs=inputs, attribution=attrs), flush=True)


if __name__ == "__main__":
    if "--extract-worker" in sys.argv:
        _worker(sys.argv[sys.argv.index("--extract-worker") + 1:])
    else:
        main()
