"""Post-synthesis surface refinement for the Tripo P2 hair profile.

Analysis patches are in head-normalized coordinates (+X faces forward).
StrandData and the optional cavity recipe are in groom-local length units.
This module edits no Blender datablocks until create_cavity_lining is called.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .types import CANOPY_COMPONENT, GroomConfig

CAVITY_LINING_TAG = "mesh_to_groom_posterior_lining"

if TYPE_CHECKING:
    from .source_analysis import SourceAnalysis
    from .strand_synthesis import StrandData


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _smooth(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3. - 2. * x)


@dataclass(frozen=True)
class CavityLining:
    """Inward-facing posterior lining. Keep it separate from the hair export."""

    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    legacy_shadow_gain: float = .45


class _Surface:
    """Original patch connectivity, with edge crossings restricted to manifold twins."""

    def __init__(self, patches):
        vertices, faces, components = [], [], []
        offset = 0
        for patch in patches:
            vertices.append(patch.vertices)
            faces.append(patch.indices + offset)
            components.extend([patch.component] * len(patch.indices))
            offset += len(patch.vertices)
        self.vertices = np.concatenate(vertices).astype(np.float64)
        self.faces = np.concatenate(faces).astype(np.int32)
        self.component = np.array(components, np.int32)
        triangles = self.vertices[self.faces]
        edges = np.roll(triangles, -1, axis=1) - triangles
        cross = np.cross(edges[:, 0], -edges[:, 2])
        self.area = .5 * np.linalg.norm(cross, axis=1)
        self.normal = _unit(cross)
        self.center = triangles.mean(axis=1)
        self.gradient = np.cross(self.normal[:, None, :], np.roll(edges, -1, axis=1))
        self.gradient /= np.maximum(2. * self.area[:, None, None], 1e-12)
        self.tree = BVHTree.FromPolygons(self.vertices.tolist(), self.faces.tolist(), all_triangles=True)

        edges_idx = np.sort(np.stack((np.roll(self.faces, -1, axis=1), np.roll(self.faces, 1, axis=1)), axis=-1)
                            .reshape(-1, 2), axis=1)
        key = edges_idx[:, 0].astype(np.int64) * len(self.vertices) + edges_idx[:, 1]
        order = np.argsort(key)
        sorted_key = key[order]
        start = np.flatnonzero(np.r_[True, sorted_key[1:] != sorted_key[:-1]])
        pairs = start[np.diff(np.r_[start, len(key)]) == 2]
        a, b = order[pairs], order[pairs + 1]
        keep = (_dot(self.normal[a // 3], self.normal[b // 3]) > .12) & (a // 3 != b // 3)
        twins = np.full(len(key), -1, np.int32)
        twins[a[keep]], twins[b[keep]] = b[keep], a[keep]
        self.twins = twins.reshape(-1, 3)
        self.neighbors = self.twins // 3
        sn = np.zeros_like(self.vertices)
        np.add.at(sn, self.faces.ravel(), np.repeat(cross, 3, axis=0))
        self.vertex_normal = _unit(sn)
        self.basis = np.stack((_unit(edges[:, 0]), np.cross(self.normal, _unit(edges[:, 0]))), axis=1)

    def blur(self, values, iterations):
        neighbors = self.neighbors
        valid = (neighbors >= 0).reshape(neighbors.shape + (1,) * (values.ndim - 1))
        denominator = 1. + valid.sum(axis=1)
        for _ in range(iterations):
            values = (values + (values[neighbors] * valid).sum(axis=1)) / denominator
        return values

    def nearest(self, points, distance):
        hits = [self.tree.find_nearest(p, distance) for p in points.tolist()]
        face = np.fromiter((hit[2] if hit[2] is not None else -1 for hit in hits), np.int32, len(hits))
        gap = np.fromiter((hit[3] if hit[3] is not None else np.inf for hit in hits), np.float64, len(hits))
        return face, gap

    def directions(self, tangent_moment):
        # Min-curvature axis follows the long direction on a swept lock. The
        # observed line field steers flat patches and resolves noisy triangulation.
        derivative = np.einsum("fvi,fvj->fij", self.vertex_normal[self.faces], self.gradient)
        local = derivative @ self.basis.transpose(0, 2, 1)
        bend = local.transpose(0, 2, 1) @ local
        normalized = bend / np.maximum(np.trace(bend, axis1=1, axis2=2)[:, None, None], 1e-8)
        intrinsic = np.eye(2)[None, :, :] - normalized
        intrinsic = self.basis.transpose(0, 2, 1) @ intrinsic @ self.basis
        observed = self.blur(tangent_moment, 4)
        observed /= np.maximum(np.trace(observed, axis1=1, axis2=2)[:, None, None], 1e-9)
        symmetric = self.basis @ (.63 * observed + .61 * self.blur(intrinsic, 2)) @ self.basis.transpose(0, 2, 1)
        vertical = self.basis[:, :, 2]
        symmetric += .07 * vertical[:, :, None] * vertical[:, None, :]
        angle = .5 * np.arctan2(2. * symmetric[:, 1, 0], symmetric[:, 0, 0] - symmetric[:, 1, 1])
        return np.cos(angle[:, None]) * self.basis[:, 0] + np.sin(angle[:, None]) * self.basis[:, 1]

    def trace(self, face, weights, field, heading, step, count):
        """Walk the PL mesh with barycentric edge intersections and hinge transport."""
        face = face.copy()
        weights = weights.copy()
        point = np.einsum("fi,fij->fj", weights, self.vertices[self.faces[face]])
        alive = np.ones(len(face), bool)
        points, faces, bary = [point.copy()], [face.copy()], [weights.copy()]
        for _ in range(count):
            axis = field[face]
            axis = np.where((_dot(axis, heading) < 0.)[:, None], -axis, axis)
            heading = _unit(.58 * heading + .42 * axis)
            remaining = step * alive.astype(float)
            for _ in range(12):
                ids = np.flatnonzero(remaining > 1e-7)
                if not len(ids):
                    break
                f, v = face[ids], heading[ids]
                dw = _dot(self.gradient[f], v[:, None, :])
                until = np.where(dw < -1e-10, -weights[ids] / np.minimum(dw, -1e-10), np.inf)
                edge = until.argmin(axis=1)
                ds = np.maximum(0., until[np.arange(len(ids)), edge])
                move = np.minimum(ds, remaining[ids])
                point[ids] += move[:, None] * v
                weights[ids] = np.maximum(weights[ids] + move[:, None] * dw, 0.)
                remaining[ids] -= move
                crosses = remaining[ids] > 1e-7
                across = ids[crosses]
                source_face, source_edge = f[crosses], edge[crosses]
                edge_id = self.twins[source_face, source_edge]
                dead = across[edge_id < 0]
                remaining[dead], alive[dead] = 0., False
                ok = edge_id >= 0
                if not ok.any():
                    continue
                crossing = across[ok]
                old_f, old_e = source_face[ok], source_edge[ok]
                new_f = edge_id[ok] // 3
                first = self.vertices[self.faces[old_f, (old_e + 1) % 3]]
                second = self.vertices[self.faces[old_f, (old_e + 2) % 3]]
                hinge = _unit(second - first)
                old_cross = np.cross(self.normal[old_f], hinge)
                new_cross = np.cross(self.normal[new_f], hinge)
                h = heading[crossing]
                heading[crossing] = _unit(_dot(h, hinge)[:, None] * hinge + _dot(h, old_cross)[:, None] * new_cross)
                face[crossing] = new_f
                root = self.vertices[self.faces[new_f, 0]]
                w = _dot(self.gradient[new_f], (point[crossing] - root)[:, None, :])
                w[:, 0] += 1.
                w = np.maximum(w, 1e-9)
                weights[crossing] = w / w.sum(axis=1, keepdims=True)
            alive &= remaining < 1e-7
            points.append(point.copy())
            faces.append(face.copy())
            bary.append(weights.copy())
        return np.stack(points, axis=1), np.stack(faces, axis=1), np.stack(bary, axis=1)


def _central_fringe(points, width):
    x, y, z = np.moveaxis(points, -1, 0)
    return (x > .46 * width) & (np.abs(y) < .58 * width) & (z > -.64 * width)


def _visible_sides(surface, width):
    center, normal = surface.center, surface.normal
    y, z = center[:, 1:].T
    roof = float(np.quantile(z, .985))
    candidate = (np.abs(y) > .42 * width) & (z < roof - .26 * width) & (surface.area > 1e-9)
    # The center of the front remains under the anterior solver's control.
    candidate &= ~_central_fringe(center, width)
    sign = np.zeros(len(center))
    confidence = np.zeros(len(center))
    far = 2. * np.linalg.norm(np.ptp(surface.vertices, axis=0))
    for side in (-1., 1.):
        for dx, dz in ((0., 0.), (.72, .08), (-.63, .07), (2.1, .03)):
            view = _unit(np.array((dx, side, dz)))
            dot = normal @ view
            mask = candidate & (side * y > 0.) & (np.abs(dot) > np.maximum(.15, confidence))
            for index, p in zip(np.flatnonzero(mask), center[mask]):
                _, _, hit, _ = surface.tree.ray_cast(p + far * view, -view, 2. * far)
                if hit == index:
                    confidence[index], sign[index] = abs(dot[index]), np.sign(dot[index])
    return confidence, sign


def _coverage(surface, points, strands, scale, width, cfg):
    n = points.shape[1]
    # One midpoint per interval measures actual arclength, so a cluster of
    # tiny knots or coincident roots does not count as coverage.
    knots = np.unique(np.linspace(max(1, int(n * .12)), n - 1, min(14, n - 1), dtype=int))
    a, b = points[:, knots[:-1]], points[:, knots[1:]]
    mid = .5 * (a + b)
    delta = b - a
    length = np.linalg.norm(delta, axis=2)
    lateral = np.abs(mid[:, :, 1]) > .29 * width
    rows, cols = np.where(lateral & (length > 1e-6))
    face, gap = surface.nearest(mid[rows, cols], .070)
    sample_face = np.full(lateral.shape, -1, np.int32)
    sample_gap = np.full(lateral.shape, np.inf, np.float32)
    sample_face[rows, cols], sample_gap[rows, cols] = face, gap
    keep = face >= 0
    f, d = face[keep], gap[keep]
    r, c = rows[keep], cols[keep]
    direction = _unit(delta[r, c])
    normal = surface.normal[f]
    across = _dot(direction, normal)
    direction = _unit(direction - across[:, None] * normal)
    soft = np.exp(-(d / .020) ** 2) * np.maximum(0., 1. - across**2)
    radius = .5 * (strands.radius[r, knots[c]] + strands.radius[r, knots[c + 1]]) / scale
    area_hit = 2. * radius * length[r, c] * (1. + .57 * max(0, cfg.gn_children - 1)) * soft
    hits = np.bincount(f, weights=area_hit, minlength=len(surface.faces))
    coverage = surface.blur(hits, 4) / np.maximum(surface.blur(surface.area, 4), 1e-8)
    moment = np.zeros((len(surface.faces), 3, 3))
    np.add.at(moment, f, (length[r, c] * soft)[:, None, None] * direction[:, :, None] * direction[:, None, :])
    return knots, sample_face, sample_gap, coverage, moment


def _blend_profile(samples, indices, n):
    x = np.arange(n)
    right = np.clip(np.searchsorted(indices, x), 1, len(indices) - 1)
    blend = np.clip((x - indices[right - 1]) / (indices[right] - indices[right - 1]), 0., 1.)
    return samples[:, right - 1] * (1. - blend) + samples[:, right] * blend


def _radius_pass(surface, points, strands, confidence, coverage, knots, sample_face, sample_gap, width):
    mid_index = .5 * (knots[:-1] + knots[1:])
    roof = float(np.quantile(surface.center[:, 2], .985))
    f = sample_face
    near = (f >= 0) & (sample_gap < .034)
    lateral = near * confidence[f]
    under = _smooth((1.35 - coverage[f]) / 1.05)
    inflation = 1.42 * lateral * under * np.exp(-(sample_gap / .027) ** 2)
    no_braid = np.ones(len(points), bool) if strands.braid_bundle is None else strands.braid_bundle < 0
    inflation *= no_braid[:, None] & (strands.component != CANOPY_COMPONENT)[:, None]
    n = points.shape[1]
    factor = 1. + _blend_profile(inflation, mid_index, n) * _smooth(np.arange(n) / (.29 * n))

    # A large mesh distance alone also describes the middle of a thick lock.
    # Test a 3D point against full source chords before thinning a loose loop.
    _, y, z = points.transpose(2, 0, 1)
    tail = (np.arange(n)[None, :] >= .62 * n) & (z < roof - 1.05 * width) & (np.abs(y) > .54 * width)
    suspect = tail & no_braid[:, None] & (_blend_profile((sample_gap > .020).astype(float), mid_index, n) > .6)
    rr, cc = np.where(suspect)
    q = points[rr, cc]
    _, distance = surface.nearest(q, .032)
    q = q[distance > .012]
    bad = np.zeros(tail.shape)
    misses = np.zeros(len(q), np.int8)
    far = 2. * np.linalg.norm(np.ptp(surface.vertices, axis=0))
    for view in ((1., 0., 0.), (0., 1., 0.), (.707, .707, 0.), (.707, -.707, 0.)):
        v = np.array(view)
        for i, p in enumerate(q):
            if misses[i] < 2 and surface.tree.ray_cast(p + far * v, -v, 2. * far)[0] is None:
                misses[i] += 1
    r, c = rr[distance > .012][misses >= 2], cc[distance > .012][misses >= 2]
    bad[r, c] = 1.
    bad[r, np.maximum(0, c - 1)] = np.maximum(bad[r, np.maximum(0, c - 1)], .42)
    bad[r, np.minimum(n - 1, c + 1)] = np.maximum(bad[r, np.minimum(n - 1, c + 1)], .42)
    return (strands.radius * factor * (1. - .97 * bad)).astype(strands.radius.dtype), bad


def _resample(path, count):
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if length[-1] < 1e-9:
        return np.broadcast_to(path[0], (count, 3)).copy()
    return np.column_stack([np.interp(np.linspace(0., length[-1], count), length, axis) for axis in path.T])


def _new_routes(surface, strands, points, sign, confidence, coverage, moment, width, rng, analysis, cfg):
    from .strand_synthesis import _offset_at, _spline_offsets
    # Allocate by exposed area and physical fiber deficit; darker texels and
    # empty space between separate curls do not participate in this measure.
    x, y, z = surface.center.T / width
    # Temporal and cheek ridges resolve to small exposed patches at head scale.
    # A bounded area multiplier keeps long tails from consuming their budget.
    cheek = (_smooth((x + .80) / 1.10) * _smooth((1.65 - np.abs(y)) / .55)
             * _smooth((z + 1.53) / .68) * _smooth((.88 - z) / .55))
    deficit = .10 + _smooth((2.05 - coverage) / 1.8)
    weight = surface.area * confidence**.65 * deficit * (1. + 2.9 * cheek)
    count = min(round(.42 * len(points)), 27_000, 180_000 - len(points))
    if not np.any(weight > 0.) or count < 1:
        return None
    seeds = rng.choice(len(weight), count, p=weight / weight.sum())
    a = np.sqrt(rng.random(count))
    b = rng.random(count)
    bary = np.column_stack((1. - a, a * (1. - b), a * b))
    flow = surface.directions(moment)
    heading = flow[seeds]
    heading *= np.where(heading[:, 2:3] > 0, -1., 1.)
    step = np.clip(.022 * width, .005, .011)
    ahead, fa, wa = surface.trace(seeds, bary, flow, heading, step, 21)
    back, fb, wb = surface.trace(seeds, bary, flow, -heading, step, 13)
    slit = slice(None, 0, -1)
    paths = np.concatenate((back[:, slit], ahead), axis=1)
    faces = np.concatenate((fb[:, slit], fa), axis=1)
    barycentric = np.concatenate((wb[:, slit], wa), axis=1)
    # Orient smoothed normals from the exposure witness instead of a radial
    # head vector. A C-hook can face inward even when it is fully exposed.
    smooth_n = np.einsum("...i,...ij->...j", barycentric, surface.vertex_normal[surface.faces[faces]])
    nrm_sign = sign[faces]
    nrm_sign = np.where(nrm_sign == 0., sign[seeds, None], nrm_sign)
    embed = min(.0061 * width, .0024)
    paths -= (embed * nrm_sign)[..., None] * _unit(smooth_n)

    n = points.shape[1]
    slots = np.unique(np.r_[np.arange(2, n - 1, max(1, n // 10)), n - 2])
    allowed = (strands.component != CANOPY_COMPONENT)
    if strands.braid_bundle is not None:
        allowed &= strands.braid_bundle < 0
    ids, k = np.where((np.abs(points[:, slots, 1]) > .32 * width) & allowed[:, None])
    if not len(ids):
        return None
    k = slots[k]
    attach = points[ids, k]
    kd = KDTree(len(attach))
    for index, p in enumerate(attach):
        kd.insert(p, index)
    kd.balance()
    attach_tan = _unit(points[ids, k + 1] - points[ids, k - 1])
    limit = min(.068 * width, .022)
    prefix_count = n // 2
    results, donors, components = [], [], []
    for row, path in enumerate(paths):
        unique = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > .20 * step]
        path = path[unique]
        if len(path) < 8:
            continue
        best = None
        for route in (path, path[::-1]):
            for j in range(0, min(len(route) - 7, 16), 3):
                delta = route[j + 2] - route[j]
                tangent = delta / max(np.linalg.norm(delta), 1e-8)
                for _, index, distance in kd.find_n(route[j], 5):
                    if distance > limit:
                        break
                    alignment = float(attach_tan[index] @ tangent)
                    if alignment < .32:
                        continue
                    score = distance / limit + .47 * (1. - alignment) + .024 * j
                    if best is None or score < best[0]:
                        best = score, index, route[j:]
        if best is None:
            continue
        _, anchor, body = best
        donor, knot = ids[anchor], k[anchor]
        prefix = points[donor, :knot + 1]
        # Gradually remove the launch offset while staying on the same local
        # branch. The path outside this overlap is entirely surface-traced.
        body = body.copy()
        join = min(5, len(body) - 1)
        body[:join] += (prefix[-1] - body[0]) * (1. - _smooth(np.arange(join) / join))[:, None]
        curve = np.concatenate((_resample(prefix, prefix_count), _resample(body, n - prefix_count + 1)[1:]))
        results.append(curve)
        donors.append(donor)
        components.append(surface.component[seeds[row]])
    if not results:
        return None
    routes = np.array(results)
    donors, components = np.array(donors, np.intp), np.array(components, np.int32)
    # Check the cubic evaluated by the writer. Give the blend into the donor
    # a wider tolerance than the rest of the surface-following route.
    join = prefix_count - 1
    starts = routes[:, join:-1]
    segment = np.diff(routes, axis=1)
    left, right = (value[:, join:] for value in _spline_offsets(segment))
    segment = segment[:, join:]
    tolerance = np.full(starts.shape[1], min(.0095, .035 * width))
    tolerance[:3] = max(.016, limit)
    accepted = np.ones(len(routes), bool)
    for f in (.25, .5, .75, 1.):
        idx = np.flatnonzero(accepted)
        if not len(idx):
            break
        interp = starts[idx] + f * segment[idx] + _offset_at(f, left[idx], right[idx])
        _, distances = surface.nearest(interp.reshape(-1, 3), tolerance.max())
        valid = (distances.reshape(interp.shape[:2]) <= tolerance).all(axis=1)
        valid &= ~_central_fringe(interp, width).any(axis=1)
        if analysis.head is not None:
            clearance = cfg.head_clearance_mm * .001
            gap = analysis.head.gap(interp.reshape(-1, 3)).reshape(interp.shape[:2])
            valid &= (gap >= clearance).all(axis=1)
        accepted[idx] = valid
    return routes[accepted], donors[accepted], components[accepted], prefix_count


def _assemble(strands, new, scale, width, cfg, rng, updates):
    if new is None or not len(new[0]):
        return replace(strands, **updates)
    from .strand_synthesis import _CHEEK, _LAYERS

    positions, donors, component, prefix = new
    count, n = positions.shape[:2]
    u = np.arange(n) / (n - 1.)
    v = np.clip((np.arange(n) - prefix + 1) / (n - prefix), 0., 1.)
    density = rng.random(count, dtype=np.float32)
    taper = .035 + .965 * _smooth((v + .02) / .19) * _smooth((1. - v) / .26)
    skin_radius = min(.0044 * width, .00129) * scale
    if cfg.auto_scale_radius:
        base_radius = min(skin_radius, skin_radius * cfg.root_radius_mm / .38)
    else:
        base_radius = min(skin_radius, cfg.root_radius_mm * .001)
    radius = base_radius * rng.uniform(.78, 1.23, (count, 1)) * taper[None, :]
    new_pos = positions * scale
    new_pos[:, 0] = strands.positions[donors, 0]
    allowed = np.broadcast_to(base_radius * 2.2 * _smooth(v / .2) * _smooth((1. - v) / .12), (count, n))
    tangent = _unit(np.gradient(positions, axis=1))
    transverse = _unit(np.cross(tangent, _unit(positions)))
    fade = np.broadcast_to(u, (count, n))
    additions = dict(
        positions=new_pos, root_uv=strands.root_uv[donors], radius=radius,
        clump_offset=np.zeros_like(new_pos), finish_allowance=allowed,
        layer=np.full(count, 2), depth=np.full(count, .90), feather=np.zeros(count, bool),
        density_key=density, flyaway_key=rng.random(count, dtype=np.float32), component=component,
        ombre_factor=fade, ribbon_spread=transverse * allowed[..., None],
        ribbon_finish=np.ones((count, n)), outward_allowance=np.zeros((count, n)),
        attachment_component=None, flyaway_gain=np.zeros((count, n)), foreground_tier=np.full(count, _CHEEK),
        updo_region=None, braid_bundle=np.full(count, -1), ribbon_normal=np.zeros_like(new_pos),
    )
    for name, value in additions.items():
        old = updates.get(name, getattr(strands, name))
        if old is not None:
            value = old[donors] if value is None else value
            updates[name] = np.concatenate((old, value.astype(old.dtype, copy=False)))
    layer_counts = {name: int(np.count_nonzero(updates["layer"] == i))
                    for i, (name, *_) in enumerate(_LAYERS)}
    updates["stats"]["layer_counts"] = layer_counts
    return replace(strands, **updates)


def _posterior_lining(analysis, cfg, width, rear_extent):
    if analysis.head is not None or not cfg.exclude_cavity_lining:
        return None, 0
    scale = analysis.frame.scale_to_canon
    surface, cavity = analysis.hair_tree, analysis.cavity_tree
    ny, nz = 143, 156
    yy, zz = np.meshgrid(np.linspace(-1.12, 1.12, ny) * width, np.linspace(-1.59, 1.30, nz) * width)
    probe = np.column_stack((np.full(yy.size, -.16 * width), yy.ravel(), zz.ravel()))
    vertices = np.full_like(probe, np.nan)
    facing = (-1., 0., 0.)

    def rear_hit(origin):
        hit = surface.ray_cast(origin, facing, rear_extent)[0]
        extra = cavity.ray_cast(origin, facing, rear_extent)[0] if cavity is not None else None
        if extra is not None and (hit is None or 0. < extra.x - hit.x < .11 * width):
            hit = extra
        return hit if hit is not None and hit.x < -.31 * width else None

    for i, origin in enumerate(probe):
        hit = rear_hit(origin)
        if hit is not None:
            vertices[i] = hit
    ids = np.arange(ny * nz).reshape(nz, ny)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
    faces = np.concatenate((np.stack((a, b, c), axis=-1).reshape(-1, 3), np.stack((b, d, c), axis=-1).reshape(-1, 3)))
    triangles = vertices[faces]
    covered = np.isfinite(triangles).all(axis=(1, 2))
    covered &= np.ptp(triangles[:, :, 0], axis=1) < .110 * width
    faces = faces[covered]
    # Keep connected posterior sheets that reach the central hollow. A cheek
    # or a strand beyond the bottom of the nape cannot become its own liner.
    if not len(faces):
        return None, len(probe)
    depth = vertices[:, 0].reshape(nz, ny)
    contiguous = np.zeros_like(depth, dtype=bool)
    central = np.isfinite(depth) & (np.abs(yy) < .32 * width) & (np.abs(zz) < .68 * width)
    if np.count_nonzero(central) < 0.20 * np.count_nonzero((np.abs(yy) < .32 * width) & (np.abs(zz) < .68 * width)):
        return None, len(probe)
    seed = np.flatnonzero(central)
    rear_med = float(np.median(depth.ravel()[seed]))
    seed = seed[np.abs(depth.ravel()[seed] - rear_med) < .22 * width]
    contiguous.ravel()[seed] = True
    queue = deque(divmod(i, ny) for i in seed.tolist())
    while queue:
        i, j = queue.popleft()
        for row, col in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if (0 <= row < nz and 0 <= col < ny and not contiguous[row, col]
                    and abs(depth[row, col] - depth[i, j]) < .107 * width):
                contiguous[row, col] = True
                queue.append((row, col))
    faces = faces[contiguous.ravel()[faces].all(axis=1)]
    if not len(faces):
        return None, len(probe)
    # A triangle's centroid must agree with a fresh depth witness. The grid
    # cannot bridge a narrow open seam or connect unrelated depth tiers.
    centers = vertices[faces].mean(axis=1)
    accepted = np.zeros(len(centers), bool)
    for i, (x, y, z) in enumerate(centers):
        hit = rear_hit((-.16 * width, y, z))
        accepted[i] = hit is not None and abs(hit.x - x) < .045 * width
    faces = faces[accepted]
    if not len(faces):
        return None, len(probe)
    used, inverse = np.unique(faces, return_inverse=True)
    vertices = vertices[used]
    pts = vertices * scale
    colors = np.broadcast_to(np.asarray(cfg.root_color), pts.shape).copy()
    if analysis.guide_color_sampler is not None:
        rgba, _ = analysis.guide_color_sampler(pts[:, None, :])
        colors = rgba[:, 0, :3]
    colors = np.clip(.17 * colors + .003, 0., 1.)
    vertices[:, 0] += .051 * width
    return CavityLining(vertices * scale, inverse.reshape(-1, 3), colors), len(probe)


def _open_ahoge_ring_tips(points, surface, width):
    """Open closed O-ring crown ahoge loops into crisp C-crescents matching GT."""
    if len(points) < 2:
        return 0
    roof = float(np.quantile(surface.vertices[:, 2], .985))
    n = points.shape[1]
    zmax = points[:, :, 2].max(axis=1)
    apex_k = np.argmax(points[:, :, 2], axis=1)
    apex_y = points[np.arange(len(points)), apex_k, 1]
    tip_drop = zmax - points[:, -1, 2]
    # Strictly target tall isolated crown ahoges whose tip curls way back down toward the crown.
    cand = (
        (zmax > roof + .08 * width)
        & (np.abs(apex_y) < .55 * width)
        & (apex_k >= int(.35 * n))
        & (apex_k <= int(.82 * n))
        & (tip_drop > .16 * width)
    )
    opened = 0
    for idx in np.flatnonzero(cand).tolist():
        ak = int(apex_k[idx])
        rem = (n - 1) - ak
        if rem < 4:
            continue
        # Keep the clean upper C-crescent hook (~30% past apex), trimming the O-ring return tail.
        k_cut = min(n - 2, ak + max(2, int(round(.30 * rem))))
        if k_cut < 6:
            continue
        root = points[idx, 0].copy()
        points[idx] = _resample(points[idx, :k_cut + 1], n)
        points[idx, 0] = root
        opened += 1
    return opened


def _posterior_undercoat_curves(analysis, strands, points, width, rear_extent, rng, cfg):
    """Build 100% pure vertical posterior undercoat Hair Curves sealing central cavity slits.

    Strictly confined to central rear |y| <= 0.38 * width and hit.x < -0.31 * width,
    inset only +0.004 * width inside the measured rear wall so zero lateral poke-through
    can ever appear in 90deg Side or 3/4 views, while completely sealing vertical midline
    slits (e.g. ex07 y~0 between bilateral twin-tail halves) using real Hair Curves.
    """
    if analysis.head is not None or not cfg.exclude_cavity_lining or len(points) < 2:
        return None, 0
    surface, cavity = analysis.hair_tree, analysis.cavity_tree
    ny, nz = 65, 112
    y_vals = np.linspace(-.38, .38, ny) * width
    z_vals = np.linspace(-1.45, 1.05, nz) * width
    yy, zz = np.meshgrid(y_vals, z_vals)
    probe = np.column_stack((np.full(yy.size, -.16 * width), yy.ravel(), zz.ravel()))
    depth = np.full((nz, ny), np.nan, dtype=np.float64)
    facing = (-1., 0., 0.)

    def rear_hit(origin):
        hit = surface.ray_cast(origin, facing, rear_extent)[0]
        extra = cavity.ray_cast(origin, facing, rear_extent)[0] if cavity is not None else None
        if extra is not None and (hit is None or 0. < extra.x - hit.x < .11 * width):
            hit = extra
        return hit if hit is not None and hit.x < -.31 * width else None

    for idx_p, origin in enumerate(probe):
        hit = rear_hit(origin)
        if hit is not None:
            r_i, c_i = divmod(idx_p, ny)
            depth[r_i, c_i] = float(hit.x)

    central = np.isfinite(depth) & (np.abs(yy) < .32 * width) & (np.abs(zz) < .68 * width)
    denom = max(1, int(np.count_nonzero((np.abs(yy) < .32 * width) & (np.abs(zz) < .68 * width))))
    if np.count_nonzero(central) < .18 * denom:
        return None, len(probe)

    seed = np.flatnonzero(central)
    rear_med = float(np.median(depth.ravel()[seed]))
    seed = seed[np.abs(depth.ravel()[seed] - rear_med) < .24 * width]
    if not len(seed):
        return None, len(probe)

    contiguous = np.zeros_like(depth, dtype=bool)
    contiguous.ravel()[seed] = True
    queue = deque(divmod(i, ny) for i in seed.tolist())
    while queue:
        i, j = queue.popleft()
        for row, col in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if (0 <= row < nz and 0 <= col < ny and not contiguous[row, col]
                    and np.isfinite(depth[row, col]) and abs(depth[row, col] - depth[i, j]) < .107 * width):
                contiguous[row, col] = True
                queue.append((row, col))

    # Build nearest-donor KDTree from upper-crown / posterior scalp roots so every
    # undercoat curve inherits a genuine pinned scalp root & UV.
    n = points.shape[1]
    roots = points[:, 0]
    donor_pool = np.flatnonzero((roots[:, 0] < .12 * width) & (np.abs(roots[:, 1]) < .60 * width))
    if len(donor_pool) < 8:
        donor_pool = np.arange(len(points), dtype=np.intp)
    kd = KDTree(len(donor_pool))
    for i_d, p_d in enumerate(roots[donor_pool]):
        kd.insert(tuple(p_d), i_d)
    kd.balance()

    dy = float(y_vals[1] - y_vals[0])
    inset_x = .004 * width
    # Emit staggered vertical hair curves along every contiguous central-rear column
    curves_per_col = max(4, min(28, int(round(1200.0 / max(1, int(contiguous.any(axis=0).sum()))))))
    routes, donors = [], []
    for col in range(ny):
        valid_rows = np.flatnonzero(contiguous[:, col])
        if len(valid_rows) < 6:
            continue
        # Split into contiguous vertical runs (top -> bottom)
        splits = np.flatnonzero(np.diff(valid_rows) > 2) + 1
        runs = np.split(valid_rows, splits)
        run = max(runs, key=len)
        if len(run) < 6:
            continue
        # Order top-to-bottom (descending z)
        run_desc = run[::-1]
        z_col = z_vals[run_desc]
        x_col = depth[run_desc, col] + inset_x
        # Light 1D smoothing on x(z) for silky vertical flow without depth jumps
        if len(x_col) >= 5:
            for _ in range(2):
                x_col[1:-1] = .50 * x_col[1:-1] + .25 * (x_col[:-2] + x_col[2:])
        y_center = float(y_vals[col])
        top_pt = np.array((float(x_col[0]), y_center, float(z_col[0])), dtype=np.float64)
        _, near_idx, _ = kd.find(tuple(top_pt))
        donor_id = int(donor_pool[near_idx])
        root_pt = roots[donor_id]

        # Build smooth launch prefix from pinned scalp root to top of central rear wall
        t_lead = np.linspace(0., 1., 6, endpoint=False)[:, None]
        lead = (1. - t_lead) * root_pt[None, :] + t_lead * top_pt[None, :]
        # Slightly arc lead outward toward crown crest so it stays clear of inner cavity
        lead[1:, 2] += .012 * width * np.sin(np.pi * t_lead[1:, 0])

        for rep in range(curves_per_col):
            jitter_y = ((rep + .5) / curves_per_col - .5) * .96 * dy
            # Subtle length stagger at very bottom nape only (0..4% shorter, never longer!)
            trim_end = len(z_col) - (1 if (rep % 3 == 2 and len(z_col) > 8) else 0)
            y_lane = np.clip(y_center + jitter_y, -.38 * width, .38 * width)
            body = np.column_stack((x_col[:trim_end], np.full(trim_end, y_lane), z_col[:trim_end]))
            full = np.vstack((lead, body))
            curve = _resample(full, n)
            curve[0] = root_pt
            routes.append(curve)
            donors.append(donor_id)

    if not routes:
        return None, len(probe)
    return (np.asarray(routes, dtype=np.float64), np.asarray(donors, dtype=np.intp)), len(probe)


def _append_posterior_undercoat(strands, undercoat, scale, width, cfg, rng):
    if undercoat is None or not len(undercoat[0]):
        return strands
    from .strand_synthesis import _LAYERS

    positions, donors = undercoat
    count, n = positions.shape[:2]
    u = np.arange(n) / (n - 1.)
    density = rng.random(count, dtype=np.float32)
    skin_radius = min(.0052 * width, .00155) * scale
    if cfg.auto_scale_radius:
        base_radius = min(skin_radius, skin_radius * cfg.root_radius_mm / .38)
    else:
        base_radius = min(skin_radius, cfg.root_radius_mm * .001)
    # Full-bodied along vertical rear curtain, clean root & tip taper
    taper = .12 + .88 * _smooth(u / .14) * (1. - .65 * _smooth((u - .82) / .18))
    radius = base_radius * rng.uniform(.90, 1.18, (count, 1)) * taper[None, :]
    new_pos = positions * scale
    new_pos[:, 0] = strands.positions[donors, 0]
    # Broadside horizontal (+Y) ribbon spread so 3 GN children seal the vertical midline slit watertightly
    allow = base_radius * 2.6 * _smooth(u / .18) * _smooth((1. - u) / .14)
    allowed = np.broadcast_to(allow, (count, n))
    spread = np.zeros_like(new_pos)
    spread[:, :, 1] = allowed
    fade = np.broadcast_to(u, (count, n))
    additions = dict(
        positions=new_pos, root_uv=strands.root_uv[donors], radius=radius,
        clump_offset=np.zeros_like(new_pos), finish_allowance=allowed,
        layer=np.zeros(count, dtype=np.int32), depth=np.full(count, .18), feather=np.zeros(count, bool),
        density_key=density, flyaway_key=rng.random(count, dtype=np.float32), component=np.zeros(count, dtype=np.int32),
        ombre_factor=fade, ribbon_spread=spread,
        ribbon_finish=np.ones((count, n)), outward_allowance=np.zeros((count, n)),
        attachment_component=None, flyaway_gain=np.zeros((count, n)), foreground_tier=np.zeros(count, dtype=np.int32),
        updo_region=None, braid_bundle=np.full(count, -1), ribbon_normal=np.zeros_like(new_pos),
    )
    updates = dict(stats=dict(strands.stats))
    for name, value in additions.items():
        old = getattr(strands, name)
        if old is not None:
            value = old[donors] if value is None else value
            updates[name] = np.concatenate((old, value.astype(old.dtype, copy=False)))
    layer_counts = {name: int(np.count_nonzero(updates["layer"] == i))
                    for i, (name, *_) in enumerate(_LAYERS)}
    updates["stats"]["layer_counts"] = layer_counts
    updates["stats"]["effective_strand_count"] = int(len(updates["positions"]))
    return replace(strands, **updates)


def refine_p2_lateral_and_cheek(
    analysis: SourceAnalysis, strands: StrandData, cfg: GroomConfig,
) -> tuple[StrandData, CavityLining | None]:
    """Return a 100% pure-curves refined StrandData (and None for mesh lining).

    The first N roots and UVs remain identical. Local lateral/cheek fill fibers and
    central posterior undercoat curves inherit an existing pinned scalp root and UV.
    Zero visible MESH objects are emitted; all geometry is pure bpy.data.hair_curves.
    """
    if (cfg.source_profile != "TRIPO_P2" or analysis.flow_mode != "CONNECTED"
            or not analysis.patches or analysis.updo is not None or len(strands.positions) < 2):
        return strands, None
    scale = analysis.frame.scale_to_canon
    width = max(.12, float(analysis.crown_relief.half_width))
    rng = np.random.default_rng(cfg.seed ^ 0x50324C43)
    surface = _Surface(analysis.patches)
    points = strands.positions.astype(np.float64) / scale
    ahoge_opened = _open_ahoge_ring_tips(points, surface, width)
    confidence, sign = _visible_sides(surface, width)
    knots, sample_face, sample_gap, coverage, moment = _coverage(surface, points, strands, scale, width, cfg)
    radius, fade = _radius_pass(surface, points, strands, confidence, coverage, knots, sample_face, sample_gap, width)
    new = _new_routes(surface, strands, points, sign, confidence, coverage, moment, width, rng, analysis, cfg)
    rear_extent = -float(surface.vertices[:, 0].min()) + .04 * width
    undercoat, probes = _posterior_undercoat_curves(analysis, strands, points, width, rear_extent, rng, cfg)
    added = len(new[0]) if new is not None else 0
    post_added = len(undercoat[0]) if undercoat is not None else 0
    notes = dict(added_parents=added, posterior_undercoat_curves=post_added,
                 ahoge_opened=ahoge_opened,
                 exposed_triangles=int(np.count_nonzero(confidence)),
                 coverage_p50=round(float(np.median(coverage[confidence > 0.])), 3) if confidence.any() else 0.,
                 thickened_parents=int(np.count_nonzero(np.any(radius > 1.1 * strands.radius, axis=1))),
                 thinned_distal_points=int(np.count_nonzero(fade)),
                 lining_probe_count=probes, lining_triangles=0)
    updates = dict(radius=radius, stats={**strands.stats, "p2_lateral_refiner": notes,
                                         "effective_strand_count": len(points) + added + post_added})
    if ahoge_opened > 0:
        updates["positions"] = (points * scale).astype(strands.positions.dtype)
    assembled = _assemble(strands, new, scale, width, cfg, rng, updates)
    assembled = _append_posterior_undercoat(assembled, undercoat, scale, width, cfg, rng)
    return assembled, None


def create_cavity_lining(groom, recipe: CavityLining):
    """Optional Blender adapter. Parent and track the lining with the groom."""
    import bpy

    name = "Mesh to Groom | Posterior Lining"
    mesh = bpy.data.meshes.new(name)
    mesh["mesh_to_groom_owned"] = True
    mesh.from_pydata(recipe.vertices.tolist(), [], recipe.faces.tolist(), shade_flat=False)
    mesh.update()
    colors = np.column_stack((recipe.colors, np.ones(len(recipe.colors), np.float32)))
    mesh.color_attributes.new(name="lining_color", type="FLOAT_COLOR", domain="POINT").data.foreach_set(
        "color", np.ascontiguousarray(colors, dtype=np.float32).ravel())
    material = bpy.data.materials.new(name)
    material["mesh_to_groom_owned"] = True
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    mix = nodes.new("ShaderNodeMixShader")
    normal = nodes.new("ShaderNodeNewGeometry")
    color = nodes.new("ShaderNodeVertexColor")
    color.layer_name = "lining_color"
    diffuse = nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Roughness"].default_value = .85
    clear = nodes.new("ShaderNodeBsdfTransparent")
    link = material.node_tree.links.new
    link(color.outputs["Color"], diffuse.inputs["Color"])
    link(normal.outputs["Backfacing"], mix.inputs[0])
    link(diffuse.outputs[0], mix.inputs[1])
    link(clear.outputs[0], mix.inputs[2])
    link(mix.outputs[0], out.inputs["Surface"])
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    groom.users_collection[0].objects.link(obj)
    obj.parent = groom
    obj.hide_select = True
    obj[CAVITY_LINING_TAG] = True
    for previous in tuple(groom.children):
        if previous == obj or not previous.get(CAVITY_LINING_TAG):
            continue
        data = previous.data
        materials = list(data.materials)
        bpy.data.objects.remove(previous, do_unlink=True)
        if data.users == 0 and data.get("mesh_to_groom_owned"):
            bpy.data.meshes.remove(data)
        for old in materials:
            if old is not None and old.users == 0 and old.get("mesh_to_groom_owned"):
                bpy.data.materials.remove(old)
    return obj


__all__ = ["CAVITY_LINING_TAG", "CavityLining", "refine_p2_lateral_and_cheek", "create_cavity_lining"]
