"""Recover measured ribbon flow and fill it with four layers of editable fibers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from heapq import heapify, heappop, heappush

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .source_analysis import Patch, SourceAnalysis, StyleEnvelope, polar_limit, polar_vectors, quintic, spherical, unit
from .types import BUN_STYLE_DEFAULT, BUN_STYLE_VALUES, CANOPY_COMPONENT, GroomConfig, GuideData


_ROWS = 36
_ACROSS = np.linspace(.025, .975, 11)
_BATCH = 512
_LAYERS = (
    ("Undercoat", .10, .42, .16, .090, .060, 1.01),
    ("Body", .38, .76, .09, .025, .075, 1.06),
    ("Canopy", .70, .98, .043, 0., .105, 1.),
    ("Halo", .86, 1.07, .027, .003, .100, .72),
)

_BODY, _CHEEK, _FRINGE = range(3)


def _foreground_tier(path, relief, excluded=False):
    """Classify a supported guide by its brow/temple passage, not its root or object ID."""
    w = relief.half_width
    q = path[:, path.shape[1]//4: max(path.shape[1]//4 + 1, 3*path.shape[1]//4)] / w
    x, y, z = np.moveaxis(q, -1, 0)
    front = (x > .55) & (x > .56*abs(y)) & (z > -1.03) & (z < relief.crest/w - .04)
    brow = front & (x > .70) & (abs(y) < .49)
    owned = (front.mean(axis=1) >= .36) & ~np.asarray(excluded, dtype=bool)
    return np.where(owned, np.where(brow.mean(axis=1) >= .42, _FRINGE, _CHEEK), _BODY)


def _style_relief(points, relief, tier, *, accent=False, bridge=0, recessed=False, strength=1.):
    """Shape the 3D path before clearance. The surface binding at knot zero stays fixed."""
    x, y, z = np.moveaxis(points, -1, 0)
    w = relief.half_width
    distance = np.cumsum(np.linalg.norm(np.diff(points, axis=1, prepend=points[:, :1]), axis=-1), axis=1)
    emerge = quintic(distance / (.25*w))
    if bridge:
        emerge *= quintic(np.arange(points.shape[1]) / (bridge + 1.))
    rank = np.broadcast_to(tier, (len(points),))[:, None]
    active = ~np.broadcast_to(accent, (len(points),))[:, None]
    crease = relief.vertical_offset(points)
    # The anterior part arc stays below the crown proper. In the brow and
    # temple, round the locks in the radial direction, not in camera depth.
    launch = quintic((relief.crest - z - .10*w) / (.39*w))
    near_face = quintic((x/w - .36) / .45) * quintic((z/w + 1.15) / .67)
    anterior = quintic((x/w - .48) / .39)
    crease *= 1. - .88 * anterior * (rank != _BODY)
    clear = np.where(rank == _FRINGE, .102, np.where(rank == _CHEEK, .074, -.034 if recessed else 0.))
    radial = unit(points + np.stack((.31*w*np.ones_like(x), np.zeros_like(y), -.22*z), axis=-1))
    points += radial * (w * clear * launch * near_face * emerge * active * strength)[..., None]
    points[..., 2] += crease * emerge * active * strength


def _tier_finish(points, tiers, relief, allowance, clump, spread, outward, connected=False):
    """Keep a volumetric child cross-section within each foreground band's relief."""
    gain = np.ones(points.shape[:2], dtype=np.float32)
    for start in range(0, len(points), _BATCH):
        s = slice(start, start + _BATCH)
        w = relief.half_width
        x, y, z = np.moveaxis(points[s], -1, 0) / w
        fore = quintic((x - .34) / .46) * quintic((z + 1.14) / .63)
        part = quintic((.23 - abs(y))/.18) * quintic((.72 - abs(x))/.34)
        part *= quintic((z - relief.crest/w + .25)/.23)
        border = np.maximum(fore * np.where(tiers[s, None] == _BODY, .53, 1.), part)
        gain[s] = 1. - (.72 if connected else .86) * border
        allowance[s] *= 1. - (.40 if connected else .59) * border
        clump[s] *= (1. - (.18 if connected else .30) * border)[..., None]
        if spread is not None:
            spread[s] *= (1. - (.26 if connected else .58) * border)[..., None]
        if outward is not None:
            outward[s] *= 1. - .82 * border
    return gain


def _segments(triangles, values):
    next_values = np.roll(values, -1, axis=1)
    face, edge = np.where((values > 0.) != (next_values > 0.))
    f = values[face, edge] / (values[face, edge] - next_values[face, edge])
    a, b = triangles[face, edge], triangles[face, (edge + 1) % 3]
    segments = (a + f[:, None] * (b - a)).reshape(-1, 2, 3)
    return segments[np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) > 1e-8]


def _profile(segments, width, normal):
    if len(segments) == 0:
        return None
    a, b = segments[:, 0], segments[:, 1]
    u, v = a @ width, b @ width
    lo, hi = np.minimum(u, v), np.maximum(u, v)
    bands = []
    for i in np.argsort(lo):
        if bands and lo[i] <= bands[-1][1] + .003:
            bands[-1][1] = max(bands[-1][1], hi[i])
        else:
            bands.append([lo[i], hi[i]])
    left, right = max(bands, key=lambda band: band[1] - band[0])
    if right - left < 1e-6:
        return None
    lanes = left + (right - left) * _ACROSS
    step = v - u
    t = (lanes[None, :] - u[:, None]) / np.where(abs(step) > 1e-10, step, np.inf)[:, None]
    valid = (t >= 0.) & (t <= 1.) & (abs(step[:, None]) > 1e-10)
    counts = valid.sum(axis=0)
    good = counts > 0
    if good.sum() < 7 or not good[0] or not good[-1]:
        return None
    hits = a[:, None, :] + t[..., None] * (b - a)[:, None, :]
    # Do not interpolate from one disconnected section band to another.
    order = np.argsort(np.where(valid, hits @ normal, np.inf), axis=0)
    lanes_i = np.flatnonzero(good)
    quantiles = (counts[good] - 1)[:, None] * np.array((.14, .89))
    i, j = np.floor(quantiles).astype(int), np.ceil(quantiles).astype(int)
    order = order[:, good]
    low = hits[np.take_along_axis(order, i.T, axis=0).T, lanes_i[:, None]]
    high = hits[np.take_along_axis(order, j.T, axis=0).T, lanes_i[:, None]]
    parts = (low + (quantiles - i)[..., None] * (high - low)).reshape(-1, 6)
    return np.column_stack([np.interp(_ACROSS, _ACROSS[good], col) for col in parts.T]).reshape(-1, 2, 3)


def _rear_sheet_profile(segments, width, normal):
    """Resample radial quantiles on fixed lanes without switching section islands."""
    if not len(segments):
        return None
    u, rho = segments @ width, segments @ normal
    lo, hi = u.min(), u.max()
    if hi - lo < 1e-6:
        return None
    lateral = lo + (hi - lo) * _ACROSS
    step = u[:, 1] - u[:, 0]
    t = (lateral[None] - u[:, :1]) / np.where(abs(step) > 1e-10, step, np.inf)[:, None]
    valid = (t >= 0.) & (t <= 1.) & (abs(step[:, None]) > 1e-10)
    good = valid.any(axis=0)
    if good.sum() < 2:
        return None
    hit = rho[:, :1] + t * (rho[:, 1:] - rho[:, :1])
    limits = np.array([np.quantile(hit[m, j], (.14, .88)) for j, m in enumerate(valid.T) if good[j]])
    radii = np.column_stack([np.interp(_ACROSS, _ACROSS[good], col) for col in limits.T])
    return lateral[:, None, None] * width + radii[..., None] * normal


def _regularize(data, strength):
    n = len(data)
    lap = np.diff(np.eye(n), n=2, axis=0)
    lap = strength * (lap.T @ lap)
    flat = data.reshape(n, -1)
    w = np.ones(n)
    w[[0, -1]] = 4.
    fit = np.linalg.solve(lap + np.diag(w), w[:, None] * flat)
    robust = w * np.minimum(1., .014 / np.maximum(np.median(abs(flat - fit), axis=1), 1e-9))
    return np.linalg.solve(lap + np.diag(robust), robust[:, None] * flat).reshape(data.shape)


@dataclass(frozen=True)
class Ribbon:
    sections: np.ndarray  # section, lane, inner/outer, xyz
    normals: np.ndarray
    width: float
    weight: float
    spatial: bool
    component: int = -1
    role: str = "upper"
    honey: float = .14

    def sample(self, t, u):
        k = np.minimum(t, 1.) * (_ROWS - 1)
        i = np.minimum(k.astype(np.intp), _ROWS - 2)
        f = (k - i)[..., None, None]
        u = np.clip((u - _ACROSS[0]) / (_ACROSS[1] - _ACROSS[0]), 0., len(_ACROSS) - 1)
        j = np.minimum(u.astype(np.intp), len(_ACROSS) - 2)
        w = (u - j)[..., None, None]

        def row(idx):
            a = self.sections[idx, j]
            return a + w * (self.sections[idx, j+1] - a)

        a, b = row(i), row(i+1)
        m = .5 * (b - row(np.maximum(i - 1, 0)))
        n = .5 * (row(np.minimum(i + 2, _ROWS - 1)) - a)
        section = a + f * (m + f * (3 * (b - a) - 2*m - n + f * (2 * (a - b) + m + n)))
        over = t > 1.
        if over.any():
            # One-sided derivative of the final span, at the same transverse lane.
            section[over] += n[over] * ((t[over] - 1.) * (_ROWS - 1))[:, None, None]
        normal = unit((1. - f[..., 0]) * self.normals[i] + f[..., 0] * self.normals[i+1])
        across_a = self.sections[i, j+1, 1] - self.sections[i, j, 1]
        across_b = self.sections[i+1, j+1, 1] - self.sections[i+1, j, 1]
        width = unit(across_a + f[..., 0] * (across_b - across_a))
        return section[..., 0, :], section[..., 1, :], normal, width


def _ribbon(rows, normals, patch, spatial):
    ok = np.array([i for i, row in enumerate(rows) if row is not None])
    if len(ok) < 8:
        return None
    run = max(np.split(ok, np.flatnonzero(np.diff(ok) > 3) + 1), key=len)
    if len(run) < 8 or (run[-1] - run[0]) < .55 * (_ROWS - 1):
        return None
    t = np.linspace(run[0], run[-1], _ROWS)
    data = np.stack([rows[i] for i in run]).reshape(len(run), -1)
    section = np.column_stack([np.interp(t, run, col) for col in data.T]).reshape(_ROWS, len(_ACROSS), 2, 3)
    section = _regularize(section, 6. if patch.area < .016 else 60. if patch.component == 0 else 28.)
    normals = unit(np.column_stack([np.interp(t, run, col) for col in np.asarray(normals)[run].T]))
    path = section[:, len(_ACROSS)//2, 1]
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    width = float(np.median(np.linalg.norm(section[5:-5, -1, 1] - section[5:-5, 0, 1], axis=1)))
    if length < .033 or width < .001:
        return None
    x, y = np.median(patch.vertices[:, :2], axis=0)
    hem, crown = np.quantile(patch.vertices[:, 2], (.035, .94))
    if x > .28 and abs(y) < .16:
        role, honey = "bang", 0.
    elif x > .21 and hem > -.25:
        role, honey = "face", .075
    elif hem < -.28:
        role, honey = "hem", float(np.clip(.60 + 3.25 * (-hem - .28), .55, 1.))
    else:
        role, honey = "upper", .14
    if patch.component >= 0 and ((width < .027 and patch.area < .015) or patch.area < .0065):
        role, honey = "wisp", .48 * honey
    weight = min(patch.area, length * (width + .010))**.85
    if crown < .17:
        weight *= .52
    if role == "wisp":
        weight *= .14
    return Ribbon(section, normals, width, weight, spatial, patch.component, role, honey)


def _is_rear_sheet(patch, out):
    return out[0] < -.7 and patch.area > .09 and np.ptp(patch.vertices @ (-out[1], out[0], 0.)) > .24


def _angular_ribbon(patch, out):
    width = np.array((-out[1], out[0], 0.))
    profile = _rear_sheet_profile if _is_rear_sheet(patch, out) else _profile

    def angle(xyz):
        a = np.arctan2(xyz @ out, xyz[..., 2])
        return np.where(a < -.55, a + 2*np.pi, a)

    lo, hi = np.quantile(angle(patch.vertices), (.005, .995))
    if hi - lo < .14 or hi - lo > 2.95:
        return None
    tri = patch.triangles
    angles = angle(tri)
    amin, amax = angles.min(axis=1), angles.max(axis=1)
    rows, normals = [], []
    for a in np.linspace(lo, hi, _ROWS):
        normal = np.sin(a) * out + (0., 0., np.cos(a))
        plane = np.cos(a) * out - (0., 0., np.sin(a))
        cut = tri[(amin < a) & (amax > a)]
        rows.append(profile(_segments(cut, cut @ plane), width, normal))
        normals.append(normal)
    if sum(row is not None for row in rows) < .78 * _ROWS:
        return None
    return _ribbon(rows, normals, patch, False)


def _geodesic(patch):
    """Intrinsic flow coordinate for bent locks that are not single-valued in theta."""
    v, f = patch.vertices, patch.indices
    edges = np.unique(np.sort(np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), axis=1), axis=0)
    lengths = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    adj = [[] for _ in v]
    for (i, j), length in zip(edges.tolist(), lengths.tolist()):
        adj[i].append((j, length))
        adj[j].append((i, length))
    theta, _, radius = spherical(v)
    crown = theta + 1.45 * np.maximum(radius - .32, 0.)
    seeds = np.flatnonzero(crown <= np.quantile(crown, .035))
    distance = np.full(len(v), np.inf)
    distance[seeds] = 0.
    pending = [(0., i) for i in seeds.tolist()]
    heapify(pending)
    while pending:
        d, i = heappop(pending)
        if d != distance[i]:
            continue
        for j, length in adj[i]:
            step = d + length
            if step < distance[j]:
                distance[j] = step
                heappush(pending, (step, j))
    return distance


def _spatial_ribbon(patch):
    distance = _geodesic(patch)
    end = np.quantile(distance, .997)
    if end < .04:
        return None
    tri, coords = patch.triangles, distance[patch.indices]
    slices = [_segments(tri, coords - t) for t in np.linspace(.008 * end, end, _ROWS)]
    occupied = [i for i, section in enumerate(slices) if len(section)]
    if len(occupied) < 8:
        return None
    spine = []
    for i in occupied:
        seg = slices[i]
        spine.append(np.average(seg.mean(axis=1), axis=0, weights=np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)))
    spine = np.column_stack([np.interp(np.arange(_ROWS), occupied, col) for col in np.asarray(spine).T])
    tangent = unit(np.gradient(_regularize(spine, 5.), axis=0))
    previous = None
    rows, normals = [], []
    for seg, direction, center in zip(slices, tangent, spine):
        if np.linalg.norm(direction) < .5:
            rows.append(None)
            normals.append((0., 0., 1.))
            continue
        side = np.cross(direction, center) if previous is None else previous - direction * (previous @ direction)
        if np.linalg.norm(side) < .05:
            side = np.cross(direction, np.eye(3)[np.argmin(abs(direction))])
        side = unit(side)
        normal = np.cross(side, direction)
        if previous is None and normal @ center < 0.:
            side, normal = -side, -normal
        previous = side
        rows.append(_profile(seg, side, normal))
        normals.append(normal)
    return _ribbon(rows, normals, patch, True)


def recover_ribbon(patch: Patch):
    v = patch.vertices
    horizontal = np.median(v[:, :2], axis=0)
    distal = v[v[:, 2] <= np.median(v[:, 2]), :2]
    if np.linalg.norm(horizontal) < .045:
        horizontal += .7 * np.median(distal, axis=0)
    _, _, radii = spherical(v)
    long = np.quantile(v[:, 2], .035) < -.51 or np.quantile(radii, .965) > .56
    out = unit(np.r_[horizontal, 0.])
    rear_sheet = _is_rear_sheet(patch, out)
    if (not long or patch.component == 0 or rear_sheet) and np.linalg.norm(horizontal) > 1e-6:
        ribbon = _angular_ribbon(patch, out)
        if ribbon is not None:
            return ribbon
    return _spatial_ribbon(patch) if patch.component != 0 and not rear_sheet else None


@dataclass(frozen=True)
class Cascade:
    component: int
    path: np.ndarray
    weight: float
    local_tree: BVHTree
    anterior: bool
    hem: float
    attached: bool
    measured_skin: bool = False


def _mesh_flow(patch, seeds):
    v, f = patch.vertices, patch.indices
    pairs = np.sort(f[:, ((0, 1), (1, 2), (2, 0))], axis=-1)
    edges, inverse = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
    adj = [[] for _ in v]
    lengths = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    for (i, j), length in zip(edges.tolist(), lengths.tolist()):
        adj[i].append((j, length))
        adj[j].append((i, length))
    distance = np.full(len(v), np.inf)
    parent = np.full(len(v), -1, dtype=np.int32)
    queue = [(0., i) for i in seeds.tolist()]
    distance[seeds] = 0.
    heapify(queue)
    while queue:
        d, i = heappop(queue)
        if distance[i] != d:
            continue
        for j, length in adj[i]:
            candidate = d + length
            if candidate < distance[j]:
                distance[j], parent[j] = candidate, i
                heappush(queue, (candidate, j))
    return edges, inverse.reshape(-1, 3), distance, parent


def _contour_leaves(edges, face_edges, distance):
    """Sweep the PL distance field. Crossings sharing a triangle lie on the same contour."""
    ed = distance[edges]
    valid = np.isfinite(ed).all(1)
    low, high = np.where(ed[:, 0] <= ed[:, 1], edges.T, edges.T[::-1])
    lower, upper = distance[low], distance[high]
    finite = distance[np.isfinite(distance)]
    end = finite.max()
    if end < .025:
        return []
    step = min(.057, end / 9.)
    nodes, used, previous = [], set(), {}
    last = 0.

    def groups(mask, faces):
        parents = {}

        def root(key):
            while parents[key] != key:
                parents[key] = parents[parents[key]]
                key = parents[key]
            return key

        for row in faces:
            keys = row[mask[row]].tolist()
            for key in keys:
                parents.setdefault(key, key)
            key = root(keys[0])
            for other in keys[1:]:
                parents[root(other)] = key
        return {key: root(key) for key in parents}

    for level in np.arange(step * .65, end, step):
        active = valid & (lower < level) & (upper >= level)
        faces = face_edges[np.any(active[face_edges], axis=1)]
        contours = {}
        for edge, region in groups(active, faces).items():
            contours.setdefault(region, []).append(edge)
        slab = valid & (lower < level) & (upper >= last)
        slab_faces = face_edges[np.any(slab[face_edges], axis=1)]
        regions = groups(slab, slab_faces)
        old_by_region = {}
        for edge in previous:
            if edge in regions:
                old_by_region.setdefault(regions[edge], set()).add(previous[edge])
        current = {}
        for group in contours.values():
            ids = np.unique(high[group])
            used.update(old_by_region.get(regions[group[0]], ()))
            current.update((edge, len(nodes)) for edge in group)
            nodes.append((level, ids, len(group)))
        previous, last = current, level
    return [(ids, width) for i, (level, ids, width) in enumerate(nodes)
            if i not in used and level > .035]


def _mesh_path(vertices, parent, terminal):
    ids = [terminal]
    while parent[ids[-1]] >= 0:
        ids.append(int(parent[ids[-1]]))
    ids = np.array(ids[::-1])
    return ids, vertices[ids]


def _terminal_paths(patch, flow):
    edges, face_edges, distance, parent = flow
    leaves = _contour_leaves(edges, face_edges, distance)
    v = patch.vertices
    # Keep geometric extremities even when a very short terminal contour collapses between levels.
    valid = np.flatnonzero(np.isfinite(distance))
    extrema = [valid[np.argmin(v[valid, 2])], valid[np.argmax(v[valid, 2])], valid[np.argmax(distance[valid])]]
    candidates = [(int(i), 3) for i in extrema if distance[i] > .03]
    for ids, width in leaves:
        candidates.append((int(ids[np.argmax(distance[ids])]), width))
    candidates.sort(key=lambda item: -distance[item[0]])
    occupied = np.zeros(len(v), dtype=bool)
    paths = []
    for terminal, width in candidates:
        ids, path = _mesh_path(v, parent, terminal)
        arc = np.linalg.norm(np.diff(path, axis=0), axis=1)
        novelty = arc[~occupied[ids[1:]]].sum()
        if novelty < .046 or len(ids) < 4:
            continue
        if width < 3 and novelty < .095 and terminal not in extrema:
            continue
        occupied[ids] = True
        paths.append((path, novelty))
    return paths


def _clearance_samples(tree, path):
    return np.array([tree.find_nearest(p)[3] for p in path.tolist()])


def _smooth_path(path, tree):
    # Smooth only within a measured surface corridor. Preserve original endpoints and tight turns.
    out = path.copy()
    for _ in range(2):
        delta = .23 * (out[:-2] + out[2:] - 2 * out[1:-1])
        proposal = out[1:-1] + delta
        accepted = _clearance_samples(tree, proposal) < .019
        out[1:-1][accepted] = proposal[accepted]
    return out


def _fair_crown(path, tree, bed, budget):
    """Remove tessellation-scale turns without straightening unsupported curls."""
    for _ in range(4):
        a, p, b = path[:-2], path[1:-1], path[2:]
        incoming, outgoing = p - a, b - p
        before, after = np.linalg.norm(incoming, axis=1), np.linalg.norm(outgoing, axis=1)
        mid = a + (before / np.maximum(before + after, 1e-12))[:, None] * (b - a)
        candidates = (.5 * (p + mid))
        theta, phi, r = spherical(p)
        # Fair the cranial contact region, not the free curls or the ahoge.
        cap = (theta < polar_limit(phi)) & (r < bed.radius(theta, phi) + 4. * budget)
        if not np.any(cap):
            break
        allowed = _clearance_samples(tree, candidates[cap]) <= budget + _clearance_samples(tree, p[cap])
        p[np.flatnonzero(cap)[allowed]] = candidates[cap][allowed]


def _surface_field(patch, flow, potential=None, boundary=None):
    edges, face_edges, distance, _ = flow
    v, f = patch.vertices, patch.indices
    reachable = np.isfinite(distance)
    valid = reachable[f].all(axis=1)
    i, j = edges[reachable[edges].all(axis=1)].T
    w = 1. / np.maximum(np.linalg.norm(v[j] - v[i], axis=1), .002)
    ids, adj = np.r_[i, j], np.r_[j, i]
    w = np.tile(w, 2)
    weight = np.bincount(ids, w, minlength=len(v))
    distance = np.where(reachable, distance, 0.)
    free = (distance > 0.) & (weight > 0.)
    if potential is None:
        for _ in range(5):
            average = np.bincount(ids, w * distance[adj], minlength=len(v))
            distance[free] = .40 * distance[free] + .60 * average[free] / weight[free]
    else:
        distance = potential

    tri = patch.triangles
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    normal = np.cross(a, b)
    square_area = np.einsum("ij,ij->i", normal, normal)
    valid &= square_area > 1e-24
    gradients = np.stack((np.cross(b, normal), np.cross(normal, a)), axis=1)
    np.divide(gradients, square_area[:, None, None], out=gradients, where=valid[:, None, None])
    gradients[~valid] = 0.
    gradients = np.concatenate((-gradients.sum(axis=1, keepdims=True), gradients), axis=1)
    tangent = unit(np.einsum("ijk,ij->ik", gradients, distance[f]))
    area = .5 * np.sqrt(square_area)
    weighted = tangent * (area * valid)[:, None]
    field = np.zeros_like(v)
    for corner in f.T:
        np.add.at(field, corner, weighted)
    field = unit(field)
    if boundary is not None:
        rim = edges[np.bincount(face_edges.ravel(), minlength=len(edges)) == 1]
        rim = rim[~boundary[rim].any(axis=1)]
        delta = distance[rim[:, 1]] - distance[rim[:, 0]]
        along = unit(v[rim[:, 1]] - v[rim[:, 0]]) * np.sign(delta)[:, None]
        tangent = np.zeros_like(v)
        for end in rim.T:
            np.add.at(tangent, end, along)
        lateral = np.linalg.norm(tangent, axis=1) > .25
        field[lateral] = unit(tangent[lateral])

    # Edge slots correspond to the barycentric coordinate that vanishes. Do not
    # jump to a nearby fold; cross only a topologically shared triangle edge.
    edge_ids = face_edges[:, [1, 2, 0]].ravel()
    face_ids = np.repeat(np.arange(len(f), dtype=np.int32), 3)
    order = np.argsort(edge_ids, kind="stable")
    sorted_edges = edge_ids[order]
    begin = np.r_[0, np.flatnonzero(np.diff(sorted_edges)) + 1, len(order)]
    paired = begin[:-1][np.diff(begin) == 2]
    ea, eb = order[paired], order[paired+1]
    usable = valid[face_ids[ea]] & valid[face_ids[eb]]
    ea, eb = ea[usable], eb[usable]
    if patch.component != 0:
        directions = unit(normal)
        da, db = directions[face_ids[ea]], directions[face_ids[eb]]
        # A steep fold is a lock boundary, not a transition between flow lanes.
        keep = np.einsum("ij,ij->i", da, db) > -.05
        ea, eb = ea[keep], eb[keep]
    neighbor = np.full(len(edge_ids), -1, np.int32)
    neighbor[ea], neighbor[eb] = face_ids[eb], face_ids[ea]
    return distance, gradients, field[f], neighbor.reshape(-1, 3), area * valid


def _march_surface(tri, distance, gradients, tangent, neighbor, face, bary, sign):
    """Integrate an interpolated intrinsic field in barycentric coordinates."""
    n = len(face)
    path = np.empty((n, 385, 3))
    node = np.empty((n, 385), dtype=np.int32)
    end = np.zeros(n, dtype=np.int32)
    path[:, 0] = np.einsum("nij,ni->nj", tri[face], bary)
    node[:, 0] = face
    ids = np.arange(n)
    old = np.full(n, -1, np.int32)
    travel = np.zeros(n)
    for k in range(1, path.shape[1]):
        if not len(ids):
            break
        g = gradients[face]
        vector = sign * np.einsum("nij,ni->nj", tangent[face], bary)
        rate = np.einsum("nij,nj->ni", g, vector)
        # Only advance in the chosen direction of the scalar field, including at saddles.
        good = sign * np.einsum("ij,ij->i", rate, distance[face]) > .02
        duration = np.where(rate < -1e-8, bary / np.maximum(-rate, 1e-8), np.inf)
        edge = duration.argmin(axis=1)
        row = np.arange(len(ids))
        step = np.minimum(.020, duration[row, edge])
        cross = duration[row, edge] < .020
        dest = np.where(cross, neighbor[face, edge], face)
        q = np.maximum(bary + step[:, None] * rate, 0.)
        q /= q.sum(axis=1, keepdims=True)
        pos = np.einsum("nij,ni->nj", tri[face], q)
        path[ids, k], node[ids, k], end[ids] = pos, face, k
        travel[ids] += np.linalg.norm(pos - path[ids, k-1], axis=1)
        progress = np.ones(len(ids), dtype=bool)
        if k >= 10:
            progress = np.linalg.norm(pos - path[ids, k-10], axis=1) > .007
        go = (dest >= 0) & good & progress & (~cross | (dest != old[ids])) & (travel[ids] < 4.8)
        ids, dest, face, q, pos, cross = (x[go] for x in (ids, dest, face, q, pos, cross))
        old[ids[cross]] = face[cross]
        q[cross, 1:] = np.einsum("nij,nj->ni", gradients[dest[cross], 1:], pos[cross] - tri[dest[cross], 0])
        q[cross, 0] = 1. - q[cross, 1:].sum(axis=1)
        bary = np.maximum(q, 1e-7)
        bary /= bary.sum(axis=1, keepdims=True)
        face = dest
    return path, node, end


def _area_samples(area, n, rng):
    cumulative = np.cumsum(area)
    face = np.searchsorted(cumulative, (np.arange(n) + rng.random(n)) * cumulative[-1] / n, side="right")
    a, b = rng.random((2, n))
    a = np.sqrt(a)
    return face, np.column_stack((1. - a, a * (1. - b), a * b))


def _streamlines(patch, flow, n, rng):
    distance, grad, tangent, neighbor, area = _surface_field(patch, flow)
    tri = patch.triangles
    scalar = distance[patch.indices]
    face, bary = _area_samples(area, n, rng)
    up, uf, ui = _march_surface(tri, scalar, grad, tangent, neighbor, face, bary, -1.)
    dn, _, di = _march_surface(tri, scalar, grad, tangent, neighbor, face, bary, 1.)
    results = []
    for k, (u, d) in enumerate(zip(ui.tolist(), di.tolist())):
        start = up[k, u]
        vertices = patch.indices[uf[k, u]]
        downstream = dn[k, 1:d+1]
        trace = np.vstack((up[k, u::-1], downstream))
        # A nearest vertex can be *downstream* of the first trace point. Only
        # join predecessors with a forward turn at both ends of the splice.
        head = next((q - start for q in trace[1:] if np.linalg.norm(q - start) > 1e-5), None)
        if head is None:
            continue
        prefixes = []
        for vertex in vertices:
            _, prefix = _mesh_path(patch.vertices, flow[3], vertex)
            step = start - prefix[-1]
            length = np.linalg.norm(step)
            if length <= 1e-5:
                if len(prefix) == 1 or np.dot(prefix[-1] - prefix[-2], head) > 0.:
                    prefixes.append((0., prefix[:-1]))
            elif np.dot(step, head) > 0. and (len(prefix) == 1 or np.dot(step, prefix[-1] - prefix[-2]) > 0.):
                prefixes.append((length, prefix))
        if not prefixes:
            continue
        prefix = min(prefixes, key=lambda item: item[0])[1]
        path = np.vstack((prefix, trace))
        keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-5]
        path = path[keep]
        if len(path) > 2 and np.linalg.norm(np.diff(path, axis=0), axis=1).sum() > .024:
            results.append(path)
    return results


def _front_sheet(patch, tree, cap):
    tri = patch.triangles
    p = tri.mean(axis=1)
    normal = unit(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]))
    # Cull only surfaces proved to be inward AND occluded by the same lock.
    # A curled tip turning away from the camera is not in itself a back wall.
    view = unit(np.column_stack((np.ones(len(p)), .60*p[:, 1], .65*np.maximum(p[:, 2], 0.))))
    inward = np.einsum("ij,ij->i", normal, view) < -.15
    lip = inward & (p[:, 2] > .06) & (normal[:, 2] > .45)
    top = patch.vertices[:, 2].max() + .001
    keep = np.ones(len(tri), dtype=bool)
    for i in np.flatnonzero(inward):
        _, _, _, hit = tree.ray_cast(p[i] + .36*view[i], -view[i], .359)
        keep[i] = hit is None
        if not keep[i] and lip[i] and cap.find_nearest(p[i], .065)[0] is not None:
            # Preserve exposed upper rim, not inward faces hidden below another layer.
            x, y, z = p[i]
            keep[i] = tree.ray_cast((x, y, top), (0., 0., -1.), top - z - .001)[0] is None
    ids, idx = np.unique(patch.indices[keep], return_inverse=True)
    return Patch(patch.component, patch.index, patch.vertices[ids], idx.reshape(-1, 3), patch.area)


def _root_seeds(vertices, upper, gap, crown_sheet, root_band):
    z = vertices[:, 2]
    if not len(upper):
        return np.empty(0, dtype=np.int32)
    # Start broad sheets at one crest of proximal crown contact. A remote ahoge
    # is not the crest, and a low temple cannot create its own local zero set.
    contact = (gap <= gap.min() + 2. * root_band) & (gap < .25)
    if crown_sheet:
        top = z[upper[contact]].max()
        contact &= z[upper] >= top - 2. * root_band
    return upper[contact]


def _exterior_crown_seeds(vertices, seeds, analysis, reach):
    theta, phi, radius = spherical(vertices)
    if np.median(theta[seeds]) < .55:
        return seeds
    # A detached crown sheet can contain a visible crest but touch the bed
    # first at a low temple. Seed its supported upper edge, not that contact.
    region = (theta < .55) & (abs(vertices[:, 1]) < .09) & (radius < .49)
    ids = np.flatnonzero(region)
    if len(ids) < 6 or np.ptp(vertices[ids, 0]) < .065:
        return seeds
    directions = polar_vectors(theta[ids], phi[ids])
    exterior = np.array([analysis.hair_tree.ray_cast(reach * d, -d, reach - .12)[3]
                         for d in directions], dtype=float)
    ridge = ids[np.abs(reach - exterior - radius[ids]) < .012]
    if len(ridge) < 6 or np.ptp(vertices[ridge, 0]) < .065:
        return seeds
    # Distribute along the measured center crest without imposing an azimuth
    # at the pole or replacing the lateral fall farther down the sheet.
    _, inverse = np.unique(np.floor(vertices[ridge, 0] / .016), return_inverse=True)
    order = np.argsort(abs(vertices[ridge, 1]), kind="stable")
    _, first = np.unique(inverse[order], return_index=True)
    return np.sort(ridge[order[first]])


def _lock_potential(patch, edges, face_edges, crest, tip):
    """Positive cotangent Laplacian with Dirichlet ends and a free lateral boundary."""
    v, faces = patch.vertices, patch.indices
    tri = v[faces]
    area = np.maximum(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1), 1e-10)
    cot = [np.sum((tri[:, i] - tri[:, k]) * (tri[:, j] - tri[:, k]), axis=1) / area
           for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))]
    weight = np.maximum(.5 * np.bincount(face_edges.ravel(), np.stack(cot, axis=1).ravel(), minlength=len(edges)), .015)
    i, j = edges.T
    row, col = np.r_[i, j], np.r_[j, i]
    weight = np.tile(weight, 2)
    diag = np.bincount(row, weight, minlength=len(v))
    free = ~(crest | tip)

    def product(u):
        out = diag * u - np.bincount(row, weight * u[col], minlength=len(v))
        out[~free] = 0.
        return out

    # Preconditioned CG on the free vertices. End values remain exact.
    u = np.full(len(v), .5)
    u[crest], u[tip] = 0., 1.
    residual = -product(u)
    inverse = 1. / np.maximum(diag, 1e-10)
    direction = residual * inverse
    norm = float(np.sum(residual * direction))
    target = max(norm * 1e-11, 1e-14)
    for _ in range(480):
        if norm < target:
            break
        step = product(direction)
        alpha = norm / max(float(np.sum(direction * step)), 1e-20)
        u += alpha * direction
        residual -= alpha * step
        scaled = residual * inverse
        next_norm = float(np.sum(residual * scaled))
        direction = scaled + (next_norm / norm) * direction
        norm = next_norm
    return np.clip(u, 0., 1.)


def _skin_mesh(points, valid):
    """Triangulate the visible locks without crossing a silhouette or depth break."""
    grid = np.arange(valid.size).reshape(valid.shape)
    valid = valid.ravel()
    corners = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]), axis=-1).reshape(-1, 4)
    a, b, c, d = corners.T
    left = valid[a] & valid[d]
    right = valid[b] & valid[c]
    use_left = left & (~right | (np.linalg.norm(points[a] - points[d], axis=1) <=
                                np.linalg.norm(points[b] - points[c], axis=1)))
    one = np.column_stack((a, b, np.where(use_left, d, c)))
    two = np.column_stack((np.where(use_left, a, b), d, c))
    faces = np.vstack((one, two))
    tri = points[faces]
    valid_faces = valid[faces].all(axis=1) & (np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1) < .052)
    return faces[valid_faces]


def _continue_crest_routes(partial, complete, tree):
    """Connect unfinished chart traces to an established lane on the same lock."""
    if not partial or not complete:
        return []
    # Share the measured inner crest across valid exits. The candidates
    # must continue forward on the same side and stay close to the mesh.
    lanes = np.stack([_polyline_sample(path, 40) for path, _ in complete])
    starts = lanes[:, 4:-6].reshape(-1, 3)
    tangent = unit(np.gradient(lanes, axis=1)[:, 4:-6]).reshape(-1, 3)
    result = []
    u = np.linspace(0., 1., 9)[1:-1, None]
    for stub, weight in partial:
        prefix = _polyline_sample(stub, 24)
        for j in (21, 18, 15):
            p = prefix[j]
            heading = unit(prefix[j] - prefix[j - 2])
            delta = starts - p
            distance = np.linalg.norm(delta, axis=1)
            direction = delta / np.maximum(distance[:, None], 1e-8)
            agreement = direction @ heading
            approach = np.sum(tangent * direction, axis=1)
            own = p[1] * starts[:, 1] >= 0.
            valid = own & (distance > .009) & (distance < .135) & (agreement > .12) & (approach > .18)
            if not valid.any():
                continue
            ids = np.flatnonzero(valid)
            cost = distance[ids] * (1.75 - .33 * agreement[ids] - .32 * approach[ids])
            for k in ids[np.argsort(cost, kind="stable")[:8]]:
                end = starts[k]
                lead = .31 * distance[k]
                mid = p + u**2 * (3. - 2. * u) * (end - p)
                mid += 3. * u * (1. - u) * lead * ((1. - u) * heading - u * tangent[k])
                if _clearance_samples(tree, mid).max() > .021:
                    continue
                lane, knot = divmod(k, lanes.shape[1] - 10)
                path = np.vstack((prefix[:j + 1], mid, lanes[lane, knot + 4:]))
                # These paths still cover the area sampled by the measured
                # crest fragment; their extra length is not a second vote.
                result.append((path, 1.45 * weight))
                break
            else:
                continue
            break
    return result


def _fringe_skin_paths(patch, tree, crown, rng, tip_height):
    """Recover intrinsic root-to-tip routes on the visible skin of a sculpted lock."""
    theta, phi, radius = spherical(patch.vertices)
    near = (theta < 1.45) & (radius < .84) & (patch.vertices[:, 0] > .04)
    if np.count_nonzero(near) < 12:
        return []
    lo, hi = np.quantile(crown.lane(theta[near], phi[near]), (.015, .985))
    if hi - lo < .24:
        return []
    reach = max(.9, float(radius.max()) + .02)
    paths = []
    # A shallow, entirely forward-facing lock can be recovered in one chart.
    # Adding a second polar field on the same skin crosses its own flow.
    extent = np.ptp(patch.vertices, axis=0)
    front_only = patch.vertices[:, 0].min() > .20 and extent[0] < .65 * extent[1]

    def trace(origins, directions, frontal):
        shape = origins.shape[:2]
        vertices = np.zeros((shape[0] * shape[1], 3))
        visible = np.zeros(len(vertices), dtype=bool)
        for i, (p, d) in enumerate(zip(origins.reshape(-1, 3), directions.reshape(-1, 3))):
            hit, normal, _, _ = tree.ray_cast(p, -d, reach - .12)
            if hit is not None and np.dot(normal, d) > .10:
                vertices[i] = hit
                visible[i] = True
        faces = _skin_mesh(vertices, visible.reshape(shape))
        if len(faces) < 20:
            return
        used, faces = np.unique(faces, return_inverse=True)
        v = vertices[used]
        sheet = Patch(patch.component, patch.index, v, faces.reshape(-1, 3), patch.area)
        station = used // shape[1]
        # Seed every visible crest, including the two sides of a bifurcating
        # bang. Side boundaries are left free, not turned into false tips.
        first = station.min()
        crest = (station <= first + 3) & (v[:, 2] > .12)
        if not crest.any():
            return
        flow = _mesh_flow(sheet, np.flatnonzero(crest))
        edges, face_edges, dist, _ = flow
        tip = np.zeros(len(v), dtype=bool)
        for ids, width in _contour_leaves(edges, face_edges, dist):
            if width >= 2 and dist[ids].max() > .10:
                tip[ids] = True
        if not tip.any():
            reachable = np.isfinite(dist) & (v[:, 2] <= tip_height)
            if not reachable.any():
                return
            tip = reachable & (dist > .93 * dist[reachable].max())
        tip &= ~crest
        potential = _lock_potential(sheet, edges, face_edges, crest | ~np.isfinite(dist), tip)
        u, grad, tangent, neighbor, area = _surface_field(sheet, flow, potential, crest | tip)
        scalar = u[sheet.indices]
        # Sample the actual area of the field; independent seeds still follow
        # the same continuous stream and converge only at a distal outlet.
        area *= (scalar.mean(axis=1) > (.036 if frontal else .10)) & (scalar.mean(axis=1) < .93)
        if area.sum() < .001:
            return
        n = int(np.clip(3400 * area.sum(), 32, 310))
        face, bary = _area_samples(area, n, rng)
        tri = sheet.triangles
        up, uf, ui = _march_surface(tri, scalar, grad, tangent, neighbor, face, bary, -1.)
        down, df, di = _march_surface(tri, scalar, grad, tangent, neighbor, face, bary, 1.)
        complete, partial = [], []
        for k, (a, b) in enumerate(zip(ui, di)):
            origin = scalar[uf[k, a]].min()
            outlet = scalar[df[k, b]].max()
            if origin > .24:
                continue
            points = np.concatenate((up[k, a::-1], down[k, 1:b+1]))
            points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-5]]
            if len(points) < 5 or points[0, 2] < .105:
                continue
            length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
            if length > .075:
                _, azimuth, _ = spherical(points)
                # Keep overlapping charts from carrying two fields through
                # the same crest. Assign the entire route at its origin.
                front = quintic((.45 - abs(azimuth[0])) / .22)
                quota = 1. if front_only else (front if frontal else 1. - front)
                if quota > .015:
                    weight = quota * area.sum() / (n * length)
                    if outlet >= .72 and down[k, b, 2] <= tip_height:
                        complete.append((points, weight))
                    elif frontal and origin < .18 and points[0, 2] > .215:
                        partial.append((points, weight))
        paths.extend(complete)
        paths.extend(_continue_crest_routes(partial, complete, tree))

    z, y = np.meshgrid(np.arange(.405, max(-.61, patch.vertices[:, 2].min() - .012), -.009),
                       np.arange(patch.vertices[:, 1].min(), patch.vertices[:, 1].max() + .010, .010), indexing="ij")
    origins = np.stack((np.full_like(z, reach), y, z), axis=-1)
    trace(origins, np.broadcast_to((1., 0., 0.), origins.shape), True)
    if not front_only or not paths:
        theta, lane = np.meshgrid(np.arange(.27, 2.39, .022), np.arange(lo - .040, hi + .056, .024), indexing="ij")
        directions = polar_vectors(theta, crown.azimuth(theta, lane))
        trace(reach * directions, directions, False)
    return paths


def _cascade_guides(analysis, seed):
    guides, distal, rooted, excluded, undersized = [], [], [], [], []
    scalp = analysis.scalp
    scale = scalp.frame.scale_to_canon
    cap = BVHTree.FromPolygons((scalp.vertices / scale).tolist(), scalp.faces.tolist(), all_triangles=True)
    rng = np.random.default_rng(seed)
    skin_rng = np.random.default_rng(np.random.SeedSequence((seed, 1)))
    rear_rng = np.random.default_rng(np.random.SeedSequence((seed, 2)))
    total_area = sum(p.area for p in analysis.patches)
    reach = max(np.linalg.norm(p.vertices, axis=1).max() for p in analysis.patches) + .025
    measured_rear_components = set(analysis.stats.get("measured_rear_components", ()))

    def add(patch, flow, prefix, tree, anterior):
        v = patch.vertices
        salient = bool(patch.component and (np.quantile(v[:, 0], .95) > .10 or v[:, 2].max() > .38))
        wide_fringe = anterior and patch.area > .14 and np.ptp(v[:, 1]) > .30 and np.ptp(v[:, 2]) > .30
        area_scale = float(np.clip(total_area / 4.2, .85, 1.55)) if analysis.flow_mode == "CONNECTED" else 1.
        budget = (1000 if salient else 750) * area_scale
        n = max(2, round(budget * patch.area / total_area))
        if wide_fringe:
            n = max(n, 224)
        streams = _streamlines(patch, flow, n, rng)
        mass = np.ones(len(streams))
        if (streams and patch.component == 0 and analysis.cranial_canopy is not None and
                (analysis.flow_mode != "CONNECTED" or patch.component in measured_rear_components)):
            details = _streamlines(patch, flow, 3 * n, rear_rng)
            if details:
                # Refine the drape without letting extra traces reallocate its
                # tightly wound ends to a different set of distal branches.
                end = np.array([path[:, 2].min() for path in (*streams, *details)])
                share = .08 + .59 * quintic((end + .82) / .43)
                mass = np.r_[(1. - share[:len(streams)]) / len(streams), share[len(streams):] / len(details)]
                streams.extend(details)
        terminals = _terminal_paths(patch, flow)
        crown = analysis.cranial_canopy
        projecting = crown is not None and v[:, 2].min() > .075 and v[:, 2].max() > crown.crest_height + .093
        skin = []
        if wide_fringe and crown is not None and prefix is None and not projecting:
            high = np.quantile(v[:, 2], .90)
            tip_height = high - .40 * (high - v[:, 2].min())
            skin = _fringe_skin_paths(patch, tree, crown, skin_rng, tip_height)
            # Neither the intrinsic field nor the geodesic field should form
            # a free tip on the crest of a continuing anterior curtain.
            keep = np.array([p[-1, 2] <= tip_height for p in streams], dtype=bool)
            streams = [p for p, use in zip(streams, keep) if use]
            mass = mass[keep]
            terminals = [(p, w) for p, w in terminals if p[-1, 2] <= tip_height]
        if not streams and not terminals and not skin:
            return False
        if streams:
            mass /= mass.sum()
        # Terminal contours preserve silhouette extremes; area samples carry the sheet density.
        fraction = (.88 if anterior else .86) if streams and terminals else float(bool(streams))
        weight = sum(w for _, w in terminals)
        skin_share = .79 if skin and (streams or terminals) else float(bool(skin))
        skin_area = sum(w for _, w in skin)
        entries = [*((p, (1. - skin_share) * fraction * w, False) for p, w in zip(streams, mass)),
                   *((p, (1. - skin_share) * (1. - fraction) * w / weight, False) for p, w in terminals),
                   *((p, skin_share * w / skin_area, True) for p, w in skin)]
        for path, w, measured_skin in entries:
            if prefix is not None:
                path = np.vstack((prefix, path))
                path = path[np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-5]]
            wide_fringe = anterior and np.ptp(v[:, 1]) > .36 and v[:, 2].min() > -.35
            if analysis.flow_mode == "CONNECTED":
                salience = 1.65 if wide_fringe else 1.25 if salient else 1.
            else:
                salience = 3.35 if wide_fringe else 2.25 if salient else 1.
            guides.append(Cascade(patch.component, _smooth_path(path, tree), patch.area * w * salience,
                                  tree, anterior, float(v[:, 2].min()), prefix is not None, measured_skin))
        return True

    for patch in analysis.patches:
        v = patch.vertices
        # Features smaller than the minimum recovered lane extent cannot be
        # resolved by the guide and should not consume one sampling quota each.
        if np.linalg.norm(np.ptp(v, axis=0)) < .024:
            undersized.append(patch.component)
            continue
        center = np.median(v, axis=0)
        anterior = patch.component != 0 and center[0] > .09
        tree = BVHTree.FromPolygons(v.tolist(), patch.indices.tolist(), all_triangles=True) if patch.component else analysis.hair_tree
        if anterior and patch.area < .0035 and center[0] > .24 and abs(center[1]) < .25 and center[2] < .06:
            if np.ptp(v[:, 2]) < .055 and _clearance_samples(cap, v).min() > .12:
                excluded.append(patch.component)
                continue
        if anterior and np.ptp(v[:, 1]) > .20 and center[2] > -.21:
            patch = _front_sheet(patch, tree, cap)
            v = patch.vertices
        z = v[:, 2]
        upper = np.flatnonzero(z > -.31)
        if len(upper):
            gap = _clearance_samples(cap, v[upper])
            best = np.min(gap)
        else:
            best = np.inf
        if best >= .25:
            distal.append((patch, tree, anterior))
            continue
        # The primary canopy can carry a fused fringe; its component ID does
        # not exempt it from the same crest rule as a detached frontal sheet.
        crown_sheet = patch.component == 0 or (anterior and np.ptp(v[:, 1]) > .20)
        root_band = max(analysis.bed.inset, float(np.median(np.linalg.norm(
            v[patch.indices[:, 1]] - v[patch.indices[:, 0]], axis=1))))
        seeds = _root_seeds(v, upper, gap, crown_sheet, root_band)
        if patch.component and analysis.bed.crown_recess:
            seeds = _exterior_crown_seeds(v, seeds, analysis, reach)
        flow = _mesh_flow(patch, seeds)
        rooted.append((v, flow[3], np.flatnonzero(np.isfinite(flow[2]))))
        add(patch, flow, None, tree, anterior)
    if not guides:
        raise ValueError("No cascade has a usable connection to the cranial scalp")

    skipped = []
    for patch, tree, anterior in distal:
        # Compare actual parent vertices with child triangles; never attach across an empty gap.
        child = BVHTree.FromPolygons(patch.vertices.tolist(), patch.indices.tolist(), all_triangles=True)
        v = patch.vertices
        rear = v[:, 0].max() < -.34
        upper_z = v[:, 2].min() + (.09 if rear else .34) * np.ptp(v[:, 2])
        limit = .108 if rear else .068
        candidates = []
        lo, hi = v.min(axis=0) - limit, v.max(axis=0) + limit
        for i, (vertices, _, reachable) in enumerate(rooted):
            points = vertices[reachable]
            near = np.flatnonzero(np.all((points >= lo) & (points <= hi), axis=1))
            for j, point in zip(reachable[near], points[near].tolist()):
                hit, _, _, gap = child.find_nearest(point, limit)
                if hit is not None and hit.z >= upper_z:
                    candidates.append((gap + .10*(hi[2]-hit.z), i, j, np.array(hit)))
        for _, i, j, contact in sorted(candidates, key=lambda it: it[0]):
            vertices, parents, _ = rooted[i]
            p = vertices[j]
            path = p + np.linspace(0., 1., 9)[:, None]*(contact-p)
            rear_source = (rear and len(v) >= 8 and patch.area >= .012 and
                           np.ptp(v[:, 1]) > .035 and np.ptp(v[:, 2]) > .12)
            support_limit = (.052 if rear_source else .036) if analysis.flow_mode == "CONNECTED" else (
                .052 if rear and p[0] < -.34 else .028)
            if (_clearance_samples(analysis.hair_tree, path).max() > support_limit
                    or analysis.bed.gap(path).min() < .002):
                continue
            seed = np.argmin(np.linalg.norm(v - contact, axis=1))
            _, prefix = _mesh_path(vertices, parents, j)
            # Carry the donor's connected route to its cranial end. Starting
            # at the contact alone would replace that path with an air span.
            if np.linalg.norm(prefix[-1]-contact) > 1e-7 and np.linalg.norm(v[seed]-contact) > 1e-7:
                prefix = np.vstack((prefix, contact))
            if add(patch, _mesh_flow(patch, np.array([seed])), prefix, tree, anterior):
                break
        else:
            skipped.append(patch.component)
    return guides, skipped, excluded, undersized


def _polyline_sample(path, n):
    """Allocate knots to curvature as well as arc length; preserve the terminal turn."""
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.r_[0., np.cumsum(steps)]
    directions = unit(np.diff(path, axis=0))
    bend = np.r_[0., np.linalg.norm(np.diff(directions, axis=0), axis=1), 0.]
    metric = s + .021 * np.r_[0., np.cumsum(.5 * (bend[1:] + bend[:-1]))]
    knots = np.interp(np.linspace(0., metric[-1], n), metric, s)
    return np.column_stack([np.interp(knots, s, col) for col in path.T])


def _transport(path):
    tangent = unit(np.gradient(path, axis=0))
    normal = np.empty_like(path)
    first = tangent[0]
    candidate = path[0] - first * (first @ path[0])
    if np.linalg.norm(candidate) < 1e-6:
        candidate = np.cross(first, np.eye(3)[np.argmin(abs(first))])
    normal[0] = unit(candidate)
    a, b = tangent[:-1], tangent[1:]
    axis = np.cross(a, b)
    dot = np.einsum("ij,ij->i", a, b)
    axis[dot <= -.9999] = 0.
    x, y, z = axis.T
    skew = np.zeros((len(axis), 3, 3))
    skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -z, y, -x
    skew -= skew.transpose(0, 2, 1).copy()
    rotation = np.eye(3) + skew + (skew @ skew) / np.maximum(1. + dot, 1e-4)[:, None, None]
    for i, (mat, direction) in enumerate(zip(rotation, b), 1):
        p = normal[i-1]
        p = mat @ p
        p -= (p @ direction) * direction
        normal[i] = p / max(np.linalg.norm(p), 1e-12)
    return normal, unit(np.cross(tangent, normal))


@dataclass(frozen=True)
class PreparedCascade:
    component: int
    weight: float
    body: np.ndarray
    lateral: np.ndarray
    width_neg: np.ndarray
    width_pos: np.ndarray
    sink: np.ndarray
    arc: np.ndarray
    hem: float
    anterior: bool
    accent: bool = False
    sheet: bool = False
    sheet_weight: float = 1.
    measured_skin: bool = False
    local_launch: bool = False


def _tuck_covered_fringe(path, tree, lock, bed):
    """Reserve depth for a different exterior lock, not for the lining."""
    theta, phi, rho = spherical(path)
    normal = unit(path)
    weight = quintic((normal[:, 0] - .66) / .23) * quintic((path[:, 2] + .025) / .17)
    separation = np.zeros(len(path))
    for i in np.flatnonzero(weight > 0.):
        d = normal[i]
        origin = path[i] + .14 * d
        outer, facing, _, gap = tree.ray_cast(origin, -d, .18)
        if outer is None or np.dot(facing, d) < .25:
            continue
        local, _, _, own_gap = lock.ray_cast(origin, -d, .18)
        if local is not None:
            separation[i] = own_gap - gap
    tuck = weight * quintic((separation - .006) / .025)
    # Ease the transition when a traced guide moves past the overlap edge.
    for _ in range(2):
        a = np.pad(tuck, (1, 1), mode="edge")
        tuck = .64 * a[1:-1] + .18 * (a[:-2] + a[2:])
    room = np.maximum(rho - bed.radius(theta, phi) - .016, 0.)
    path -= np.minimum(.032 * tuck, room)[:, None] * normal


def _prepare_cascade(guide, analysis, config, n):
    tree = analysis.hair_tree
    path = _polyline_sample(guide.path, n)
    _fair_crown(path, guide.local_tree, analysis.bed, analysis.bed.inset)
    normal, lateral = _transport(path)
    skin_normal = np.empty_like(normal)
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    # Area per flow length gives a spacing estimate, bounded by local surface support.
    spacing = np.clip(guide.weight / max(length, .06), .006, .032 if guide.anterior else .053)
    thickness = np.full(n, .003 if guide.component else .014)
    width_neg, width_pos = np.empty(n), np.empty(n)
    local = guide.local_tree
    half = max(spacing * (.34 if guide.anterior else .55), .002)
    limit = .048 if guide.anterior else .072
    probes = (half, .5 * (half + limit), limit)
    for i, (p, side) in enumerate(zip(path, lateral)):
        probe_tree = local
        nearest, face_normal, _, gap = probe_tree.find_nearest(p)
        if guide.attached and gap > .025:
            probe_tree = tree
            nearest, face_normal, _, gap = probe_tree.find_nearest(p)
        face_normal = np.asarray(face_normal)
        skin_normal[i] = face_normal
        hit, facing, _, distance = probe_tree.ray_cast(tuple(np.asarray(nearest) - .001 * face_normal), tuple(-face_normal), .044)
        if hit is not None and np.dot(facing, face_normal) < -.25:
            thickness[i] = np.clip(distance + .001, .003, .038 if guide.component else .045)
        if guide.component:
            normal[i] = face_normal
        tolerance = (.004 if guide.anterior else .010) + min(gap, .005)
        for direction, target in ((-1., width_neg), (1., width_pos)):
            target[i] = 0.
            axis = direction * side
            for delta in probes:
                projected, facing, _, distance = probe_tree.find_nearest((p + delta * axis).tolist())
                if distance > tolerance or np.dot(facing, face_normal) < .15:
                    break
                width = (np.asarray(projected) - p) @ axis
                target[i] = max(target[i], min(delta, width))
    margin = config.head_clearance_mm * .001
    measured = path.copy()
    _keep_outside(path, analysis, margin + .005)
    # An interior stub can be pushed onto an unrelated outer sheet and pass
    # a nearest-hair test there. Clearance must not replace the measured lane.
    displacement = np.linalg.norm(path - measured, axis=1)
    if np.median(displacement) > max(length, 2.5 * analysis.bed.inset):
        return None
    delta = np.diff(path, axis=0)
    sample = path[:-1, None] + np.array((0., .25, .5, .75, 1.))[None, :, None] * delta[:, None]
    gaps = _clearance_samples(tree, sample.reshape(-1, 3)).reshape(-1, 5)
    # A finite knot budget cannot represent every possible loop. Reject unresolved guides,
    # rather than replace their missed bends with a free-space segment.
    if gaps.max() > .053:
        return None
    if analysis.accessory_tree is not None:
        # An occluded source strip is not an exterior lane. Discard the complete
        # guide, not individual intervals that would leave disconnected stubble.
        left, right = _spline_offsets(delta[None])
        curve = path[:-1, None] + np.linspace(0., 1., 5)[None, :, None] * delta[:, None]
        curve += _offset_at(np.linspace(0., 1., 5)[None, :, None], left[0, :, None], right[0, :, None])
        start, end = curve[:, :-1], curve[:, 1:]
        step = end - start
        mask = np.zeros(step.shape[:2], dtype=bool)
        for lo, hi in analysis.accessory_bounds:
            mask |= ((np.minimum(start, end) <= hi) & (np.maximum(start, end) >= lo)).all(axis=-1)
        for point, direction, length in zip(start[mask].tolist(), step[mask].tolist(),
                                            np.linalg.norm(step[mask], axis=-1).tolist()):
            if analysis.accessory_tree.ray_cast(point, direction, length)[0] is not None:
                return None
    theta, phi, rho = spherical(path)
    _, confidence = analysis.envelope.sample(theta, phi)
    inner = analysis.bed.radius(theta, phi)
    radial = (quintic((path[:, 2]+.315)/.15) * quintic((.54-rho)/.15) * quintic(confidence/.70)
              * quintic((.05-path[:, 0])/.12)) if guide.component == 0 else np.zeros(n)
    sink = (1. - radial[:, None]) * thickness[:, None] * normal
    sink += (radial * np.clip(rho - inner - .003, .009, .105))[:, None] * unit(path)
    if guide.measured_skin or guide.component == 0:
        # Orient and fair facet normals along the actual path. Construct the
        # cross-section perpendicular to it, including on a curved crescent.
        direction = unit(path)
        skin_normal *= np.where(np.sum(skin_normal * direction, axis=1) < 0., -1., 1.)[:, None]
        for _ in range(4):
            p = np.pad(skin_normal, ((1, 1), (0, 0)), mode="edge")
            skin_normal = unit(.52 * p[1:-1] + .24 * (p[:-2] + p[2:]))
        tangent = unit(np.gradient(path, axis=0))
        basis = unit(skin_normal - np.sum(skin_normal * tangent, axis=1)[:, None] * tangent)
        cross = unit(np.cross(tangent, basis))
        sign = np.sign(np.median(np.sum(cross * lateral, axis=1)))
        weight = np.ones(n) if guide.measured_skin else quintic((path[:, 2] + .48) / .32)
        lateral = unit(lateral + weight[:, None] * (sign * cross - lateral))
        # Use the measured normal without letting a triangle-sized thickness
        # change cause a fold in a short lock's offset curves.
        extent = (np.clip(np.median(thickness), .018, .040) if guide.measured_skin else
                  np.clip(.57 * (rho - inner), .014, .069))
        sink = sink + weight[:, None] * (np.asarray(extent)[..., None] * basis - sink)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    crown = analysis.cranial_canopy
    accent = crown is not None and crown.accent(path)
    sheet, boost = False, 1.
    if crown is not None and not (accent or guide.attached):
        surface, confidence = crown.surface.sample(theta, phi)
        upper = (path[:, 2] > -.03) & (rho > surface - .076) & (confidence > .58)
        # The quota follows a crest-originating sheet, not a tail island that
        # happens to have borrowed a crown prefix from another guide.
        sheet = path[0, 2] > .17 and rho[0] < surface[0] + .068 and np.count_nonzero(upper) >= 3
        if sheet:
            width = np.median((width_neg + width_pos)[upper])
            continuation = quintic((.08 - np.min(path[:, 2])) / .52)
            breadth = quintic((width - .012) / .059)
            boost += .50 + .75 * breadth + continuation * (1.25 + 2.65 * breadth)
            if guide.measured_skin:
                boost *= 1.18
            # A measured connected shell can support overlap even when two
            # isolated centerlines lie farther apart than their local probes.
            hem, _ = crown.limits(phi)
            supported = quintic((confidence - .50) / .37) * quintic((hem - theta) / .29)
            supported *= quintic((path[:, 2] + .39) / .29)
            breadth = quintic((width - .014) / .064)
            width_floor = ((.012 + .014 * breadth) if guide.anterior else (.018 + .028 * breadth)) * supported
            width_neg = np.maximum(width_neg, width_floor)
            width_pos = np.maximum(width_pos, width_floor)
            if guide.measured_skin:
                width_neg[:] = np.clip(np.median(width_neg), .009, .018)
                width_pos[:] = np.clip(np.median(width_pos), .009, .018)
    local_launch = not guide.anterior and (guide.attached or (crown is not None and guide.hem < -.43 and
                           guide.path[:, 2].max() < crown.crest_height - .16))
    if crown is not None and guide.anterior and not (accent or guide.attached):
        _tuck_covered_fringe(path, tree, local, analysis.bed)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return PreparedCascade(guide.component, guide.weight, path, lateral, width_neg, width_pos,
                            sink, arc / arc[-1], guide.hem, guide.anterior, accent, sheet, boost, guide.measured_skin,
                            local_launch)


def _fit_outer_sheet(body, measured, depth, analysis, sheets, measured_skin, exterior):
    """Keep the long exterior at the measured skin; align nearby lower layers beneath it."""
    crown = analysis.cranial_canopy
    theta, phi, rho = spherical(body)
    rt, rp, rr = spherical(measured)
    reference, _ = crown.surface.sample(rt, rp)
    owner = quintic((rr - reference + .055) / .045)
    front = quintic((np.cos(phi) - .12) / .64)
    lip = front * quintic((rt[:, :1] - .97) / .15) * quintic((rt[:, :1] + .42 - theta) / .28)
    owner *= 1. - lip
    hem, _ = crown.limits(phi)
    surface, support = crown.surface.sample(theta, phi)
    amount = (quintic((hem + .13 - theta) / .43) * quintic((support - .36) / .40) *
              quintic((body[..., 2] + .45) / .34) * sheets[:, None] * front)
    # Use the downstream shoulder to select the common field lane. A far-off
    # azimuth belongs to another lock and must not be pulled across it.
    exit_index = np.minimum(np.sum(np.cumprod(theta < hem - .19, axis=1), axis=1), body.shape[1] - 1)
    row = np.arange(len(body))
    lane = crown.lane(theta[row, exit_index], phi[row, exit_index])
    turn = crown.azimuth(theta, lane[:, None]) - phi
    turn = np.arctan2(np.sin(turn), np.cos(turn))
    turn *= (.66 - .30 * owner + front * (.27 + .25 * owner)) * amount
    turn *= 1. - quintic((abs(turn) - .29) / .39)
    azimuth = phi + turn
    aligned, confidence = crown.surface.sample(theta, azimuth)
    azimuth = np.where(confidence > .54, azimuth, phi)
    surface = np.where(confidence > .54, aligned, surface)
    bed = analysis.bed.radius(theta.ravel(), azimuth.ravel()).reshape(theta.shape)
    depth_band = np.clip(.48 * (surface - bed), .005, .031)
    relief = .58 * np.clip(rr - reference, -.032, .021)
    skin = np.maximum(bed + .0035, surface + relief - .0025 - (1. - np.minimum(depth[:, None], 1.)) * depth_band)
    lower = np.minimum(rho, np.maximum(bed + .0035, skin - .010 - .078 * lip))
    radial = lower + owner * (skin - lower)
    # The traced lock already has an intrinsic flow and a measured radius.
    traced = measured_skin[:, None]
    azimuth = np.where(traced, phi, phi + amount * (azimuth - phi))
    radial = np.where(traced, rho, radial)
    body[:] = polar_vectors(theta, azimuth) * (rho + amount * (radial - rho))[..., None]
    # Short launch lips are not a second exterior on the roof. Blend them
    # underneath the continuous part field, without moving their lower locks.
    theta, phi, rho = spherical(body)
    surface, support = crown.surface.sample(theta, phi)
    roof = quintic((1.08 - theta) / .30) * quintic((support - .48) / .36) * exterior[:, None]
    end = np.arange(body.shape[1])[None, :] / (body.shape[1] - 1)
    cutback = quintic((.88 - theta[:, -1:]) / .27) * quintic((end - .54) / .46)
    inset = .007 + .013 * (1. - np.clip(depth[:, None], 0., 1.)) + .025 * cutback
    radial = rho - roof * np.maximum(rho - surface + inset, 0.)
    body[:] = unit(body) * radial[..., None]


def _primary_skin(analysis):
    """Sample just the near-head exterior of the continuous rear shell."""
    patch = next(p for p in analysis.patches if p.component == 0)
    tri = patch.triangles
    center = tri.mean(axis=1)
    tri = tri[(center[:, 2] > -.56) & (np.linalg.norm(center, axis=1) < .88)]
    nu, nv = 161, 240
    theta, phi = np.meshgrid(np.linspace(0., np.pi, nu), np.arange(nv) * (2. * np.pi / nv), indexing="ij")
    field = np.zeros((nu, nv))
    if len(tri):
        tree = BVHTree.FromPolygons(tri.reshape(-1, 3).tolist(), np.arange(len(tri)*3).reshape(-1, 3).tolist(), all_triangles=True)
        mask = (np.cos(phi) < .40) & (theta < 2.42)
        dirs = polar_vectors(theta[mask], phi[mask])
        hits = np.zeros(len(dirs))
        for i, d in enumerate(dirs):
            hit, normal, _, dist = tree.ray_cast(.90 * d, -d, .75)
            if hit is not None and np.dot(normal, d) > .14:
                hits[i] = .90 - dist
        field[mask] = hits
    support = (field > 0.).astype(float)
    # Fill single cells across tessellation cracks without blurring the
    # transverse ridge and valley profile of a lock.
    for a in (field, support):
        a[:] = .78 * a + .11 * (np.roll(a, 1, axis=1) + np.roll(a, -1, axis=1))
        pad = np.pad(a, ((1, 1), (0, 0)), mode="edge")
        a[:] = .78 * a + .11 * (pad[:-2] + pad[2:])
    return StyleEnvelope(field, support)


def _seat_rear_shell(points, skin, analysis, eligible, depth=None, arch=None, inner_margin=.005):
    """Use measured radial depth without replacing the lock's angular trajectory."""
    if not eligible.any():
        return
    region = points[eligible]
    theta, phi, r = spherical(region)
    skin_r, certainty = skin.sample(theta, phi)
    weight = (quintic((certainty - .48) / .46) * quintic((.18 - np.cos(phi)) / .50) *
              quintic((region[..., 2] + .49) / .27))
    if depth is None:
        # A root can be correct while its first visible body span still
        # rides over the main shell. Recess the entire cranial intersection.
        target = np.minimum(r, skin_r - .092)
    else:
        inset = .054 * np.maximum(1. - depth[eligible], 0.)
        target = skin_r - .0025 - inset + .46 * arch[eligible]
    bed = analysis.bed.radius(theta.ravel(), phi.ravel()).reshape(r.shape)
    radius = r + weight * (np.maximum(target, bed + inner_margin) - r)
    points[eligible] = region * (radius / np.maximum(r, 1e-10))[..., None]


def _rear_spline_clearance(points, skin, eligible, bed, margin):
    """Keep Catmull-Rom overshoot off the measured rear surface between knots."""
    if not eligible.any():
        return
    curves = points[eligible].copy()
    for _ in range(2):
        step = np.diff(curves, axis=1)
        left, right = _spline_offsets(step)
        overshoot = np.zeros(curves.shape[:2])
        for t in np.linspace(0., 1., 11):
            pos = curves[:, :-1] + t * step + _offset_at(t, left, right)
            theta, phi, r = spherical(pos)
            surface, coverage = skin.sample(theta, phi)
            weight = (quintic((coverage - .75) / .20) * quintic((-.28 - np.cos(phi)) / .32) *
                      quintic((pos[..., 2] + .31) / .19))
            excess = weight * np.maximum(r - surface + .0028, 0.)
            overshoot[:, :-1] = np.maximum(overshoot[:, :-1], excess)
            overshoot[:, 1:] = np.maximum(overshoot[:, 1:], excess)
        ct, cp, cr = spherical(curves)
        floor = bed.radius(ct.ravel(), cp.ravel()).reshape(cr.shape) + margin + .0035
        drop = np.minimum(np.minimum(overshoot, .023), np.maximum(cr - floor, 0.))
        drop[:, 0] = 0.
        curves -= unit(curves) * drop[..., None]
    points[eligible] = curves


def _rear_route_budget(points, allowance, skin, eligible, clearance, bed=None):
    """Validate the relaxed cubic and reserve clearance for the child finish."""
    clear = np.ones(len(points), dtype=bool)
    if not eligible.any():
        return clear
    curves = points[eligible]
    step = np.diff(curves, axis=1)
    left, right = _spline_offsets(step)
    span = np.full(step.shape[:2], np.inf)
    for t in (0., .125, .25, .375, .50, .625, .75, .875, 1.):
        pos = curves[:, :-1] + t * step + _offset_at(t, left, right)
        theta, phi, r = spherical(pos)
        surface, coverage = skin.sample(theta, phi)
        valid = (coverage > .87) & (np.cos(phi) < (.10 if bed is not None else -.15)) & (pos[..., 2] > -.22)
        # Fade the budget as it leaves the head rather than pinning a tail.
        slack = surface - r - clearance
        if bed is not None:
            inner = bed.radius(theta.ravel(), phi.ravel()).reshape(r.shape)
            slack = np.maximum(slack, inner + .009 - r)
        slack += .09 * (1. - quintic((pos[..., 2] + .22) / .12))
        span = np.minimum(span, np.where(valid, slack, np.inf))
    clear[eligible] = (span >= -.0027).all(axis=1)
    safe = np.minimum(np.pad(span, ((0, 0), (1, 0)), mode="edge"),
                      np.pad(span, ((0, 0), (0, 1)), mode="edge"))
    allowance[eligible] = np.minimum(allowance[eligible], np.maximum(safe + .0025, .0009))
    return clear


def _ribbon_finish(points, allowance, arc, analysis, weight, amplitude, local_normal=None):
    theta, phi, _ = spherical(points)
    normal = analysis.cranial_canopy.normal(theta, phi)
    if local_normal is not None:
        axes, mix = local_normal
        normal = unit(normal + mix[..., None] * (axes - normal))
    side = unit(np.cross(unit(np.gradient(points, axis=1)), normal))
    width = np.minimum(allowance, amplitude * quintic(arc / .12) * (1. - .83 * arc**5))
    return side * (width * (weight > 0.))[..., None] * analysis.frame.scale_to_canon


def _cascade_radius_scale(scale, auto_scale, height=None):
    """Scale cranial fibers to the head, independent of total cascade length."""
    if not auto_scale:
        return .001
    # Keep just enough optical weight in open ringlets, without applying
    # their larger spatial scale to the forehead or the cranial support.
    distal = 0. if height is None else quintic((-.45 - height) / .62)
    return .001 * scale * (1.17 + .41 * distal)


def _anterior_part(points, parting=None):
    x, y, z = np.moveaxis(points, -1, 0)
    if parting is not None and parting.detected_mode != "CENTER":
        y = y - parting.line_y(x, z)
    return quintic((x - .10) / .19) * quintic((.17 - abs(y)) / .13) * quintic((z - .17) / .15)


def _same_side(points, side, clearance):
    """Smoothly keep an owned launch inside its sagittal half-space."""
    y = points[..., 1] * side
    d = y - clearance
    limited = clearance + .5 * (d + np.hypot(d, .0025))
    points[..., 1] = np.where(side != 0., side * limited, points[..., 1])


def _exterior_lift(points, allowance, arc, analysis, sheet, primary, depth):
    """Extra radial room for near-head strands with no external obstacle."""
    if analysis.head is not None or analysis.accessory_tree is not None:
        return np.zeros_like(allowance)
    theta, phi, rho = spherical(points)
    surface, confidence = analysis.cranial_canopy.surface.sample(theta, phi)
    upper = quintic((points[..., 2] + .16) / .25) * quintic((.77 - rho) / .22)
    exterior = quintic((rho - surface + .056) / .046) * quintic((confidence - .40) / .36)
    # Leave the measured center-back drape and anterior parting low, and do
    # not give borrowed tail prefixes the main shell's outward clearance.
    rear = quintic((-.20 - np.cos(phi)) / .43)
    restraint = (1. - rear * primary[:, None]) * (1. - .85 * _anterior_part(points, analysis.parting_profile))
    layer = quintic((depth[:, None] - .39) / .47)
    profile = quintic(arc / .16) * (1. - quintic((arc - .76) / .24))
    lift = .023 * upper * exterior * restraint * layer * profile * sheet[:, None]
    # Adjacent cubic spans share these knots. Smooth knot-wise steps in the
    # radial budget while preserving hard zero clearance near obstacles.
    smooth = allowance.copy()
    for _ in range(4):
        smooth[:, 1:-1] = .5 * smooth[:, 1:-1] + .25 * (smooth[:, :-2] + smooth[:, 2:])
    smooth[:, 0] = 0.
    cap = np.minimum(2. * smooth, 4.5 * allowance)
    return np.minimum(lift, cap) * analysis.frame.scale_to_canon


def _make_cascade(bank, ids, components, hems, index, rng, analysis, config, bridge_points, accents, sheets, skins, local, primary_skin, tiers):
    _, lo, hi, _, _, lead, radius_factor = _LAYERS[index]
    path, lateral, width_neg, width_pos, sink, source_arc = (x[ids] for x in bank)
    count, knots = path.shape[:2]
    rand = rng.random((count, 12))
    depth = lo + (hi - lo) * rand[:, 4]
    feather = rand[:, 5] < config.tip_feather_fraction
    s = np.linspace(0., 1., knots)[None, :]
    upper = (components[ids] != 0) & (hems[ids] > -.35)
    span = np.where(feather, .98 + .020 * rand[:, 6]**.32,
                    np.where(upper, .925 + .066 * rand[:, 6]**.75, .855 + .125 * rand[:, 6]**.75))
    traced = skins[ids]
    is_sheet = sheets[ids]
    local_sheet = traced | (is_sheet & (components[ids] == 0))
    tier = tiers[ids]
    # The outer layers keep a measured outline while the deeper fibers
    # terminate at different heights. Never shorten a deep curl this way.
    shallow = local_sheet * quintic((path[:, -1, 2] + .48) / .23)
    shortest = (.80, .86, .92, .94)[index]
    feathered = np.where(feather, .982 + .018 * rand[:, 6]**.48,
                        shortest + (.99 - shortest) * rand[:, 6]**.70)
    span = np.where(traced, .986 + .014 * rand[:, 6], span)
    span += shallow * (feathered - span)
    arc = source_arc - (1. - span[:, None]) * source_arc**2.5
    row = np.arange(count)[:, None]
    k = np.minimum(np.count_nonzero(source_arc[:, None, :] <= arc[..., None], axis=-1) - 1, knots - 2)
    f = (arc - source_arc[row, k]) / np.maximum(source_arc[row, k+1] - source_arc[row, k], 1e-9)

    def sample(a):
        return a[row, k] + f[..., None] * (a[row, k+1] - a[row, k])

    measured = sample(path)
    lateral = unit(sample(lateral))
    width_neg = sample(width_neg[..., None])[..., 0]
    width_pos = sample(width_pos[..., None])[..., 0]
    sink = sample(sink)
    sculpt = local_sheet[:, None] * np.where(traced[:, None], 1., quintic((measured[..., 2] + .53) / .32))
    crest_taper = quintic((s - .76) / .24)
    peak = np.sin(np.pi * s)**2
    taper = 1. - .79 * crest_taper + sculpt * (.31 * crest_taper - .13 * peak)
    side_seed = 2 * rand[:, 8, None] - 1.
    # Each guide has staggered sub-lock centers. Sample an overlapping
    # ellipse around each spine, with the thickness coupled to lateral reach.
    phase = .13 * np.sin(29. * path[:, 0, 1:2] + 23. * path[:, 0, 0:1])
    lane = 1.5 * (side_seed + 1.) + phase
    center = np.clip((np.floor(lane) + .5 - phase) / 1.5 - 1., -.94, .94)
    angle = 2. * np.pi * rand[:, 11, None]
    disk = np.sqrt(rand[:, 4, None])
    ellipse_mix = .54 * sculpt
    lateral_sample = np.clip(center + .49 * disk * np.cos(angle), -.995, .995)
    side_random = side_seed + ellipse_mix * (lateral_sample - side_seed)
    depth_sample = lo + (hi - lo) * (.50 + .49 * disk * np.sin(angle))
    flow_depth = depth[:, None] + ellipse_mix * (depth_sample - depth[:, None])
    side_width = np.where(side_random < 0., width_neg, width_pos)
    side_width *= 1. - .38 * traced[:, None] * (1. - quintic(s / .28))
    side_width *= np.where((tier != _BODY)[:, None], .82 + .18 * crest_taper, 1.)
    side = side_random * side_width * taper
    distance_to_spine = (center - side_random) * side_width * taper
    convergence = sculpt * (.40 * peak + .45 * quintic((s - .30) / .70))
    convergence *= 1. - .72 * feather[:, None] * crest_taper
    side += distance_to_spine * convergence
    wave = 2. * np.pi * rand[:, 7, None] + (5.2 + 4.6 * rand[:, 11, None]) * s
    air = config.wander_strength * sculpt * (.0012 + .0031 * rand[:, 10, None]) * quintic(s / .17)
    drift = (1. - sculpt) * .0015 * config.wander_strength * np.sin(2. * np.pi * rand[:, 7, None] + 6.2*s)
    drift += air * np.cos(wave)
    drift *= np.where((tier != _BODY)[:, None], .46, 1.)
    wander = np.clip(side + drift * taper,
                     -width_neg * taper, width_pos * taper) - side
    loft = flow_depth * config.volume_loft - 1.
    body = measured + (side + wander)[..., None] * lateral + loft[..., None] * sink
    convex = np.maximum(1. - (3. * (side_random - center))**2, 0.)**1.6
    arch = .0058 * config.volume_loft * convex * sculpt * (.50 + .50 * flow_depth)
    arch *= 1. - traced[:, None] * (1. - quintic(s / .17))
    arch += .72 * air * np.sin(wave)
    if index == 3:
        arch += sculpt * config.wander_strength * (.002 + .006 * rand[:, 6, None]**2) * peak
    part_weight = (_anterior_part(measured, analysis.parting_profile) * quintic((.35 - s) / .24) *
                   (~accents[ids, None]))
    arch *= 1. - .90 * part_weight
    body += arch[..., None] * unit(sink)
    margin = config.head_clearance_mm * .001
    crown = analysis.cranial_canopy
    if crown is not None:
        _fit_outer_sheet(body, measured, depth, analysis, is_sheet, traced, ~accents[ids] & (tier == _BODY))
    part_side = np.zeros(count)
    if crown is not None:
        # Use the established wing, not the sign of a seed at the saddle.
        shoulder = measured[:, min(6, knots - 1)]
        wing = np.sign(shoulder[:, 1])
        crest = measured[:, 0]
        owned = (local_sheet & ~accents[ids] & ~local[ids] & (crest[:, 0] > .12) &
                 (crest[:, 2] > .12) & (abs(crest[:, 1]) < .19) &
                 (abs(shoulder[:, 1]) > .022) & (wing * (shoulder[:, 1] - crest[:, 1]) > .014))
        part_side[owned] = wing[owned]
        _same_side(body[:, :7], part_side[:, None], .002 + .003 * rand[:, 2, None])
    if primary_skin is not None:
        _seat_rear_shell(body, primary_skin, analysis, (components[ids] == 0) & ~accents[ids], flow_depth, arch)
    _keep_outside(body, analysis, margin)
    points, uv, tucked = _cascade_bridge(body, analysis, rand, lead, bridge_points, is_sheet, accents[ids], traced,
                                          depth, local[ids], part_side)
    if primary_skin is not None:
        roots = points[:, 0].copy()
        _seat_rear_shell(points, primary_skin, analysis, local[ids], inner_margin=margin + .0048)
        points[:, 0] = roots
        _rear_spline_clearance(points, primary_skin, (components[ids] == 0) & ~accents[ids], analysis.bed, margin)
    _style_relief(points, analysis.crown_relief, tier, accent=accents[ids], bridge=bridge_points - 2)
    finish = _sheet_finish_weight(points, crown, is_sheet | traced) if crown is not None else None
    lengths, allowance, route_clear = _route(points, analysis, margin, sheet_finish=finish)
    if primary_skin is not None:
        route_clear &= _rear_route_budget(points, allowance, primary_skin, (components[ids] == 0) & ~accents[ids], -.0020)
        route_clear &= _rear_route_budget(points, allowance, primary_skin, local[ids], .025, analysis.bed)
    accessory_clear = _accessory_clearance(points, allowance, analysis)
    launch_clear = route_clear & _forward_launch(points, bridge_points, analysis.bed)
    if crown is not None:
        launch_clear &= accents[ids] | _upper_flow(points)
    if crown is not None:
        eligible = ~local[ids] & ~accents[ids] & (tier != _FRINGE)
        part_ids, route, root_uv = _sagittal_launch(body, analysis, rand, depth, eligible, bridge_points)
        if len(part_ids):
            _style_relief(route, analysis.crown_relief, tier[part_ids], bridge=bridge_points - 2)
            weight = _sheet_finish_weight(route, crown, np.ones(len(route), dtype=bool))
            route_length, room, valid = _route(route, analysis, margin, sheet_finish=weight)
            valid &= _forward_launch(route, bridge_points, analysis.bed) & _upper_flow(route)
            valid &= _accessory_clearance(route, room, analysis)
            if primary_skin is not None:
                valid &= _rear_route_budget(route, room, primary_skin, components[ids[part_ids]] == 0, -.0020)
            put = part_ids[valid]
            points[put], uv[put] = route[valid], root_uv[valid]
            lengths[put], allowance[put], finish[put] = route_length[valid], room[valid], weight[valid]
            tucked[put] = False
            launch_clear[put] = True
            accessory_clear[put] = True
        launch_clear &= _aperture_clear(points, analysis)
        near_join = points[:, :bridge_points + 3]
        theta, phi, _ = spherical(near_join)
        hem = crown.limits(phi)[0]
        outside = local[ids, None] & (theta > hem + .05)
        launch_clear &= _source_supported(near_join, outside, analysis.hair_tree, .26 * analysis.crown_relief.half_width)
    arc = np.column_stack((np.zeros(count), np.cumsum(lengths, axis=1)))
    arc /= np.maximum(arc[:, -1:], 1e-12)
    spread = None
    if finish is not None:
        axes = unit(np.concatenate((np.repeat(sink[:, :1], bridge_points, axis=1), sink), axis=1))
        blend = local_sheet[:, None] * quintic((np.arange(points.shape[1]) - bridge_points + 1.) / 6.)
        spread = _ribbon_finish(points, allowance, arc, analysis, finish, .0064, (axes, blend))
    scale = analysis.frame.scale_to_canon
    bounds = analysis.stats["source_bbox_world"]
    rad_scale = _cascade_radius_scale(scale, config.auto_scale_radius, points[..., 2])
    root = config.root_radius_mm * radius_factor * (.85 + .30 * rand[:, 9, None])
    tip = config.tip_radius_mm * (.8 + .4 * rand[:, 10, None])
    radius = rad_scale * (tip + (root - tip) * (1. - arc**2.1)**1.3)
    if finish is not None:
        # Slightly more optical body on the cranial sheets. The tips and
        # free spiral locks retain their head-scale radius.
        polar, _, _ = spherical(points)
        cranial = quintic((points[..., 2] - .04) / .20) * (1. - quintic((polar - .99) / .30))
        radius *= 1. + .12 * (is_sheet & ~accents[ids])[:, None] * cranial
        # Only a verified low, internal approach feathers in. UV-pinned
        # roots belonging to an exposed crest keep their complete radius.
        emerge = quintic(arc / np.maximum(arc[:, bridge_points + 2:bridge_points + 3], 1e-12))
        radius *= 1. - .74 * (traced & tucked)[:, None] * (1. - emerge)
    if primary_skin is not None and local[ids].any():
        recessed = local[ids]
        th, ph, rr = spherical(points[recessed])
        cap = analysis.bed.radius(th.ravel(), ph.ravel()).reshape(th.shape)
        conceal = (quintic((.047 - (rr - cap)) / .029) * quintic((.06 - np.cos(ph)) / .64) *
                   quintic((points[recessed, :, 2] + .31) / .18))
        radius[recessed] *= 1. - .997 * conceal
    clump = np.zeros_like(points)
    pull = -.45 * side * quintic(s) * (1. - sculpt * crest_taper)
    pull += .60 * convergence * distance_to_spine
    clump[:, bridge_points:] = pull[..., None] * lateral
    floor = (bounds[0][2] - analysis.frame.origin_world[2])/scale
    crown = (bounds[1][2] - analysis.frame.origin_world[2])/scale
    drop = np.clip((crown - points[..., 2]) / (crown-floor), 0., 1.)
    ombre = .90 * drop + .10 * arc**1.8
    spiral = (components[ids] != 0) & (hems[ids] < -.45)
    ombre[upper] = .19 * arc[upper]**1.5
    ombre[spiral] = .04 * ombre[spiral] + .96 * arc[spiral]**2.1
    if config.shader_mode == "SAPPHIRE_BLUE":
        # Local arc length is not a height measurement. A curled lane can
        # complete its arc at the crown or return there after dipping below it.
        cobalt = np.clip(config.ombre_start - .08 * config.color_variation, 0., 1.)
        ceiling = 1. - (1. - cobalt) * quintic((points[..., 2] + .085) / .12)
        ombre = np.minimum(ombre, ceiling)
    lift = None if finish is None else _exterior_lift(points, allowance, arc, analysis,
        local_sheet & ~local[ids] & ~accents[ids], components[ids] == 0, depth)
    return (points * scale, uv, radius, clump * scale, allowance * scale, depth, feather, ombre), spread, finish, lift, accessory_clear, launch_clear


def _outer_sheet_coverage(positions, analysis):
    """Angular density and outer radius of accepted strands near the source skin."""
    surface = analysis.cranial_canopy.surface
    nu, nv = surface.radii.shape
    field = np.zeros((nu, nv))
    outer = np.zeros_like(field)
    for start in range(0, len(positions), 2048):
        p = positions[start:start+2048] / analysis.frame.scale_to_canon
        a, b = p[:, :-1], p[:, 1:]
        for t in (.125, .375, .625, .875):
            theta, phi, radius = spherical(a + t * (b - a))
            shell, support = surface.sample(theta, phi)
            near = quintic((radius - shell + .043) / .033) * quintic((shell + .048 - radius) / .035)
            i = np.round(theta * ((nu - 1) / np.pi)).astype(np.intp)
            j = np.round(phi * (nv / (2*np.pi))).astype(np.intp) % nv
            np.add.at(field, (i, j), near * support)
            present = (near > .33) & (support > .42)
            np.maximum.at(outer, (i[present], j[present]), radius[present])
    # Angular voxels get much narrower at the pole. Use a density per area,
    # normalized to the parent budget (not a fixed count at one resolution).
    theta = np.linspace(0, np.pi, nu)
    field *= (49000 / len(positions)) / np.maximum(np.sin(theta[:, None]), .20)
    for _ in range(9):
        field = .56 * field + .22 * (np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1))
        pad = np.pad(field, ((1, 1), (0, 0)), mode="edge")
        field = .54 * field + .23 * (pad[:-2] + pad[2:])
    field[0] = field[0].mean()
    present = (outer > 0.).astype(float)
    for a in (outer, present):
        for _ in range(3):
            a[:] = .54 * a + .23 * (np.roll(a, 1, axis=1) + np.roll(a, -1, axis=1))
            pad = np.pad(a, ((1, 1), (0, 0)), mode="edge")
            a[:] = .54 * a + .23 * (pad[:-2] + pad[2:])
        a[0] = a[0].mean()
    return StyleEnvelope(field, np.ones_like(field)), StyleEnvelope(outer, present)


def _shell_departure(skin, bed, shell, roots, emergence):
    """Carry the root's fractional clearance through the changing shell depth."""
    gap = np.maximum(skin - bed, .001)
    fraction = (np.linalg.norm(roots, axis=1, keepdims=True) - bed[:, :1]) / gap[:, :1]
    start = bed + gap * np.clip(fraction, 0., 1.)
    return start + emergence * (shell - start)


def _make_canopy(count, layer, rng, analysis, config, coverage, drape_skin, primary_skin):
    crown = analysis.cranial_canopy
    scale = analysis.frame.scale_to_canon
    _, low, high, _, _, _, radius_factor = _LAYERS[layer]
    rand = rng.random((count, 10))
    # Lead more support into open frontal lanes; densely covered sides and
    # nape still get a sparse, staggered lining.
    edges = np.linspace(-np.pi, np.pi, 145)
    centers = .5 * (edges[1:] + edges[:-1])
    drape, _ = coverage.sample(.99, crown.azimuth(.99, centers))
    need = quintic((np.cos(centers) + .06) / .66) * (1. - quintic((drape - 125.) / 260.))
    # The lower occiput needs its own density estimate: an opaque upper
    # crown can hide a sparse drape farther along the same azimuth.
    hem, _ = crown.limits(crown.azimuth(1.50, centers))
    rear_drape, _ = coverage.sample(.77 * hem, crown.azimuth(.77 * hem, centers))
    rear_need = quintic((-.24 - np.cos(centers)) / .45) * (1. - quintic((rear_drape - 50.) / 390.))
    cdf = np.r_[0., np.cumsum(1. + 2.1 * need + .46 * rear_need)]
    # Stratify azimuth while still jittering the start, depth, and endpoint.
    # Fine fibers can otherwise leave holes between randomly crowded lanes.
    sample = (np.arange(count) + rand[:, 0]) / count
    lane = np.interp(sample, cdf / cdf[-1], edges)
    # Local starts at staggered elevations keep the whorl from having a
    # singular root and keep the covered dome from reading as one solid shell.
    start = .008 + .28 * rand[:, 1]**2.0 + .45 * rand[:, 2]**2.6
    hem, rim = crown.limits(crown.azimuth(1.50, lane))
    feather = rand[:, 3] < config.tip_feather_fraction
    front = quintic((np.cos(lane) - .06) / .75)
    density, _ = coverage.sample(.65 * hem, crown.azimuth(.65 * hem, lane))
    open_lane = front * (1. - quintic((density - 125.) / 260.))
    rear_open = quintic((-.20 - np.cos(lane)) / .57) * (1. - quintic((density - 50.) / 350.))
    shortest = .35 + .48 * open_lane + .25 * rear_open
    length = np.where(feather, .93 + .067 * rand[:, 4], shortest + (.99 - shortest) * rand[:, 4]**.69)
    end = np.maximum(.12, hem - .025) * length
    # Some fine backing fibers continue past a covered occipital rim. Use
    # the local drape density and taper inside the measured shell, not at a
    # common height or across the open forehead.
    rim_density, _ = coverage.sample(rim, crown.azimuth(rim, lane))
    lining = quintic((-.24 - np.cos(lane)) / .45) * (1. - quintic((rim_density - 45.) / 315.))
    reach = np.minimum(hem - .025, rim + .10 + .20 * rand[:, 4])
    end += lining * np.maximum(reach - end, 0.)
    start = np.minimum(start, .47 * end)
    t = np.linspace(0., 1., config.points_per_strand)[None, :]
    theta = start[:, None] + (end - start)[:, None] * t
    phi = crown.azimuth(theta, lane[:, None])
    # Let the inner crown fibers flare away from the part before merging
    # with the long drape. Use a continuous signed flow, including at y=0.
    sweep = (quintic((theta - .30) / .44) * quintic((1.06 - theta) / .23) *
             quintic((.48 - abs(lane[:, None])) / .36))
    phi += .085 * sweep * np.tanh(lane[:, None] / .11)
    phi += .018 * config.wander_strength * np.sin(5.2*t + 6.28*rand[:, 5, None]) * np.sin(np.pi*t)**2
    d = polar_vectors(theta, phi)
    meridian, latitude = _crown_angles(d)
    hand = np.where(lane < 0., -1., 1.)
    root_m = (.24 + .35 * rand[:, 1]**1.45) * np.cos(lane)
    root_b = hand * np.minimum(.014 + .062 * rand[:, 2]**2, .30 * abs(np.sin(lane)))
    distance = theta - theta[:, :1]
    # Anchor the roof to a line, not to the coordinate pole. Converge to
    # the measured shoulder drape with an ordered, bilateral departure.
    fade = 1. - quintic(distance / (.38 + .14 * rand[:, 6:7]))
    meridian += fade * (root_m[:, None] - meridian[:, :1])
    latitude += fade * (root_b[:, None] - latitude[:, :1])
    d = _crown_directions(meridian, latitude)
    profile = analysis.parting_profile
    if profile is not None:
        root_dir = d[:, 0]
        distance = profile.signed_distance(root_dir)
        near = profile.active(root_dir) & (abs(distance) < 2.8 * profile.half_width)
        side = np.where(distance >= 0., 1., -1.)
        side = np.where(abs(distance) < .35 * profile.half_width,
                        np.where(rand[:, 0] < .5, -1., 1.), side)
        amount = (0.56 + .62 * rand[:, 1]) * profile.half_width
        root_dir = root_dir.copy()
        root_dir[near] = profile.root_direction(root_dir[near], side[near], amount[near])
        d[:, 0] = root_dir
        if d.shape[1] > 1:
            d[:, 1] = unit(.78 * d[:, 1] + .22 * root_dir)
    theta, phi, _ = spherical(d)
    uv = analysis.scalp.polar_uv(theta[:, 0], phi[:, 0])
    root = analysis.scalp.roots(uv)
    surface, support = crown.surface.sample(theta, phi)
    bed = analysis.bed.radius(theta.ravel(), phi.ravel()).reshape(theta.shape)
    depth = low + (high - low) * rand[:, 6]
    gap = np.maximum(surface - bed, .008)
    # Always leave room for the full-length exterior, including at the back
    # whorl. The undercoat fades both optically and in depth instead of ending
    # as a second, outward-facing hairstyle.
    occupied, _ = coverage.sample(theta, phi)
    backed = quintic((occupied - 110.) / 300.)
    window = front[:, None] * (1. - backed)
    # A covered exterior must stay in front regardless of the support density.
    # The radial fill may rise locally in a window, not fashion a second hem.
    inset = np.minimum(.64 * gap, .024 + .041 * gap - .012 * window)
    bound = surface - inset
    real_skin, confidence = drape_skin.sample(theta, phi)
    # Under an established drape, leave extra room for its children and
    # underlying body fibers. Reserve the shallower fill for open valleys.
    real_clearance = np.minimum((.41 + .08 * backed) * gap, .014 + .042 * gap + .010 * backed)
    bound -= quintic((confidence - .22) / .52) * np.maximum(bound - real_skin + real_clearance, 0.)
    # Once the shaped fringe carries a strip, keep its lining farther
    # inside. Angular occupancy alone undercounts steep transverse locks.
    bound -= .009 * front[:, None] * quintic((confidence - .16) / .56) * quintic(gap / .14)
    outer_backing = quintic((confidence - .18) / .57) * quintic((real_skin - bed - .018) / .065)
    shoulder = quintic((abs(d[..., 1]) - .045) / .15)
    # Away from the shoulder, a few raised tips are not a backing sheet.
    # Recess that part of the lining only where the outer field is dense.
    bound -= .054 * front[:, None] * outer_backing * (shoulder + .24 * (1. - shoulder) * backed)
    # Use the long outer locks to close the part. Leave the lining recessed
    # through the open crown as well as behind the temple drape.
    bound -= .030 * front[:, None] * outer_backing * quintic((occupied - 75.) / 195.)
    if primary_skin is not None:
        rear_r, rear_coverage = primary_skin.sample(theta, phi)
        rear = quintic((-.25 - np.cos(phi)) / .41) * quintic((rear_coverage - .50) / .42)
        bound -= rear * np.maximum(bound - rear_r + .012, 0.)
    thickness = np.minimum(gap * .38, .042 * config.volume_loft)
    shell = np.maximum(bed + .0038, bound - (1. - np.minimum(depth, 1.))[:, None] * thickness)
    roof = quintic((1.15 - theta) / .29) * quintic((support - .38) / .38)
    roof_surface = surface - (.003 + .020 * (1. - np.minimum(depth, 1.)))[:, None]
    shell += roof * (np.maximum(bed + .0038, roof_surface) - shell)
    tuck_start = .64 + .09 * lining[:, None]
    tuck = quintic((t - tuck_start) / (1. - tuck_start))
    # The forehead can transition from open to covered within one strand.
    # Keep its taper depth coherent along a lane: following pointwise density
    # here folds the undercoat in front of the inner fringe as it emerges.
    tuck_depth = shell - bed - .0038
    tuck_depth += front[:, None] * (np.minimum(tuck_depth, .022) - tuck_depth)
    shell -= tuck * tuck_depth
    travel = np.cumsum(np.linalg.norm(np.diff(d, axis=1, prepend=d[:, :1]), axis=-1), axis=1)
    emergence = quintic(travel / (.107 + .14 * rand[:, 7, None]))
    radius = _shell_departure(surface, bed, shell, root, emergence)
    points = d * radius[..., None]
    points[:, 0] = root
    _style_relief(points, analysis.crown_relief, _BODY, recessed=True, strength=.62)
    routed = _route(points, analysis, config.head_clearance_mm*.001, sheet_finish=1.)
    if analysis.cascade:
        lengths, allowance, clear = routed
    else:
        lengths, allowance = routed
        clear = np.ones(count, dtype=bool)
    if primary_skin is not None:
        clear &= _rear_route_budget(points, allowance, primary_skin, np.ones(count, dtype=bool), .0045)
    routed_clear = clear.copy()
    support_clear = (support > .25).all(axis=1)
    upper_clear = _upper_flow(points)
    forward_clear = _forward_launch(points, 3, analysis.bed)
    accessory_clear = _accessory_clearance(points, allowance, analysis)
    clear &= support_clear & upper_clear & forward_clear & accessory_clear
    if not analysis.cascade:
        # A non-cascade roof fill has no measured cascade guide to prove every
        # knot's support. The scalp-safe route is the hard constraint; retain
        # only a shallow supported corridor instead of rejecting the entire
        # roof quota on upper-flow heuristics.
        corridor = (support > .06).all(axis=1)
        clear |= routed_clear & accessory_clear & corridor
    elif analysis.cranial_canopy is not None and analysis.accessory_tree is None:
        # Tight merged headpieces are not separated solids. Their measured
        # source corridor can be safely tucked under the canopy when routing
        # already certifies scalp clearance.
        corridor = (support > .06).all(axis=1)
        clear |= routed_clear & corridor & accessory_clear
    arc = np.column_stack((np.zeros(count), np.cumsum(lengths, axis=1)))
    arc /= np.maximum(arc[:, -1:], 1e-12)
    lateral = _ribbon_finish(points, allowance, arc, analysis, np.ones_like(arc), .0045 + .0018 * lining[:, None])
    # Small, smooth convergence within neighboring undercoat lanes. It is
    # subordinate to the measured clearance and vanishes at the pinned root.
    group = np.sin(32. * lane) * .32
    clump = lateral * (group[:, None] * np.sin(np.pi * arc)**2)[..., None]
    bounds = analysis.stats["source_bbox_world"]
    rad_scale = _cascade_radius_scale(scale, config.auto_scale_radius)
    root_r = config.root_radius_mm * radius_factor * (.85 + .30 * rand[:, 8, None])
    tip_r = config.tip_radius_mm * (.80 + .40 * rand[:, 9, None])
    taper_start = .65 + .09 * lining[:, None]
    feather_out = 1. - .96 * quintic((arc - taper_start) / (1. - taper_start))**(1. + 1.6 * window)
    fiber = rad_scale * (tip_r + (root_r - tip_r) * (1. - arc**2)) * feather_out
    # Keep enough optical coverage through the covered occipital chart.
    # This is the recessed lining only; preserve the long locks and tip fade.
    posterior = quintic((-.35 - np.cos(phi)) / .38)
    rim_fill = posterior * quintic((theta - .62 * rim[:, None]) / (.20 * rim[:, None]))
    fiber *= 1. + .45 * rim_fill
    # Drape a darker upper layer over the opaque root chart without dyeing
    # short crown tips as if they were the ends of a full-length spiral.
    drop = (bounds[1][2] - analysis.frame.origin_world[2]) / scale - points[..., 2]
    height = (bounds[1][2] - bounds[0][2]) / scale
    ombre = np.clip(.94 * drop / height + .06 * arc**1.7, 0., 1.)
    return (points * scale, uv, fiber, clump, allowance * scale, depth, feather, ombre), lateral, clear


def _project_volume(inner, outer, normal, depth, flow, analysis, loft, ribbon):
    theta, phi, rho = spherical(outer)
    field, confidence = analysis.envelope.sample(theta, phi)
    bed = analysis.bed.radius(theta.ravel(), phi.ravel()).reshape(rho.shape)
    envelope_weight = .08 if ribbon.role == "wisp" else .22 if ribbon.role in {"bang", "face"} else .56
    direction = unit(outer)
    surface = rho + envelope_weight * (1. - .67 * flow**2.5) * np.minimum(1.8 * confidence, 1.) * np.clip(field - rho, -.076, .118)
    surface += .012 * np.maximum(direction[..., 2], 0.)**1.65
    radial = direction * (bed + depth * loft * np.maximum(surface - bed, .017))[..., None]
    if not ribbon.spatial:
        return radial

    # Single-sided source sheets still define an exterior; give them a thin interior slab.
    slab = outer - inner
    thickness = np.linalg.norm(slab, axis=-1)
    slab += np.maximum(.010 - thickness, 0.)[..., None] * normal
    local = outer - (1. - depth * loft)[..., None] * slab
    local_weight = 1. - (1. - quintic((-.24 - outer[..., 2]) / .18)) * (
        1. - quintic((rho - .40) / .18)) * quintic(confidence / .55)
    return radial + local_weight[..., None] * (local - radial)


def _keep_outside(points, analysis, margin):
    flat = points.reshape(-1, 3)
    target = points if np.shares_memory(flat, points) else np.ascontiguousarray(points)
    analysis.bed.keep_outside(target, margin)
    if analysis.head is not None:
        analysis.head.keep_outside(target, margin + .0012)
    if target is not points:
        points[...] = target


def _aperture_clear(body, analysis):
    """Only source-supported foreground shafts may pass below the brow rim."""
    w = analysis.crown_relief.half_width
    x, y, z = np.moveaxis(body, -1, 0)
    theta, phi, _ = spherical(body)
    rim = analysis.cranial_canopy.limits(phi)[1]
    near = (x > .82*w) & (abs(y) < 1.05*w) & (z < -.46*w) & (theta > rim + .07)
    # Check in head space: a rear strand seen through an empty opening is
    # not a foreground strand and is left alone.
    return _source_supported(body, near, analysis.hair_tree, .27*w)


def _source_supported(points, near, tree, tolerance):
    good = np.ones(len(points), dtype=bool)
    for row in np.flatnonzero(near.any(axis=1)):
        distance = _clearance_samples(tree, points[row, near[row]])
        good[row] = np.max(distance, initial=0.) < tolerance
    return good


def _sheet_finish_weight(points, crown, sheet):
    theta, phi, rho = spherical(points)
    shell, confidence = crown.surface.sample(theta, phi)
    return (sheet[:, None] * quintic((points[..., 2] + .44) / .32) *
            quintic((confidence - .40) / .35) * quintic((shell + .032 - rho) / .034))


def _sagittal_launch(body, analysis, random, depth, eligible, bridge_points):
    """Trace an uphill continuation of an exterior lock back to the part."""
    crown = analysis.cranial_canopy
    entry = body[:, 2]
    downstream = unit(body[:, 3] - entry)
    theta, phi, radius = spherical(entry)
    survey, support = crown.surface.sample(theta, phi)
    m, b = _crown_angles(entry)
    next_m, next_b = _crown_angles(entry + .002 * downstream)
    side = np.sign(b)
    rate = side * (next_b - b) / .002
    slope = ((next_m - m) / .002) / np.maximum(rate, .15)
    # A side-going shoulder can extend to the part. A low curl or a lock
    # already turning back across its own wing needs a local launch instead.
    eligible &= ((theta < 1.14) & (support > .62) & (abs(radius - survey) < .065) &
                 (abs(b) > .07) & (rate > .42) & (abs(m) < 1.04) & (abs(slope) < 2.25))
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return ids, None, None
    u = (np.arange(4 * bridge_points) / (4 * bridge_points))[None, :]
    width = .008 + .040 * random[ids, 2]**1.7
    travel = abs(b[ids]) - width
    turn = np.clip(slope[ids] * travel, -.54, .54)
    first_m = np.clip(m[ids] - turn, -.66, .66)
    dm = m[ids] - first_m
    correction = np.clip(turn - dm, -.22, .22)
    meridian = first_m[:, None] + dm[:, None] * u + correction[:, None] * (u - 1.) * u**3
    latitude = side[ids, None] * (width[:, None] + travel[:, None] * u)
    direction = _crown_directions(meridian, latitude)
    polar, az, _ = spherical(direction)
    skin, confidence = crown.surface.sample(polar, az)
    bottom = analysis.bed.radius(polar.ravel(), az.ravel()).reshape(polar.shape)
    # Fit depth relative to the curved envelope; no world-Z ceiling or
    # shoulder boost. The measured join supplies its own radial derivative.
    rho = radius[ids]
    inset = np.clip(survey[ids] - rho, .004, .046) + .006 * (1. - np.minimum(depth[ids], 1.))
    profile = skin - inset[:, None]
    radial_rate = np.einsum('ij,ij->i', downstream[ids], unit(entry[ids]))
    finish = rho[:, None] + (u - 1.) * np.clip(travel * radial_rate / rate[ids], -.22, .22)[:, None]
    profile += quintic((u - .57) / .43) * (finish - profile)
    distance = np.cumsum(np.linalg.norm(np.diff(direction, axis=1, prepend=direction[:, :1]), axis=-1), axis=1)
    emergence = quintic(distance / (.072 + .070 * random[ids, 3:4]))
    covered = (confidence > .48).all(axis=1)
    ids = ids[covered]
    d = direction[covered]
    if not len(ids):
        return ids, None, None
    t, p, _ = spherical(d[:, 0])
    uv = analysis.scalp.polar_uv(t, p)
    roots = analysis.scalp.roots(uv)
    profile = _shell_departure(skin[covered], bottom[covered], np.maximum(profile, bottom + .004)[covered],
                               roots, emergence[covered])
    route = d * profile[..., None]
    route[:, 0] = roots
    return ids, _splice_launch(route, body[ids], roots, bridge_points), uv


def _cascade_bridge(body, analysis, random, lead, bridge_points, sheets, accents, traced, depth, local, part_side):
    """Launch upstream in a regular tangent plane, not a fixed meridian."""
    # A seed can lie on the inner lip of a sheet. Match the established lane
    # after its first resampled edge, not the short seed-to-field splice.
    join = 2
    entry = body[:, join]
    first = body[:, join + 1] - entry
    downstream = unit(first)
    normal = unit(entry)
    tangent = downstream - normal * np.sum(downstream * normal, axis=1, keepdims=True)
    upstream = -unit(tangent)
    radius = np.linalg.norm(entry, axis=1)
    # Stop before closest approach to the pole. Oblique upstream directions
    # remain oblique, rather than borrowing the opposite meridian past theta=0.
    pole = np.arctan2(upstream[:, 2], normal[:, 2])
    seed = unit(body[:, 0])
    seed_bearing = np.arctan2(np.sum(seed * upstream, axis=1), np.sum(seed * normal, axis=1))
    # The skipped seed lip still locates the root. Using only one edge at the
    # later tangent station can put the entire bridge below the crown crest.
    requested = np.maximum(np.maximum(seed_bearing, 0.) + lead * (.55 + .90 * random[:, 1]),
                           np.linalg.norm(first, axis=1) / radius)
    crown = analysis.cranial_canopy
    supported = np.zeros(len(body), dtype=bool)
    tucked = supported.copy()
    if crown is not None:
        th, ph, _ = spherical(normal)
        seed_theta, _, _ = spherical(seed)
        surface, confidence = crown.surface.sample(th, ph)
        hem, rim = crown.limits(ph)
        supported = (~accents & (th < hem - .05) & (confidence > .59) &
                     (abs(radius - surface) < .103) & (entry[:, 2] > -.14))
        low_lip = (np.cos(ph) > .20) & (seed_theta > 1.01)
        crown_exterior = (th < .78) & (radius > surface - .022) & ~low_lip
        tucked = supported & ((~sheets & ~crown_exterior) | low_lip) & (th < rim + .26)
        requested = np.where(tucked, .064 + .064 * random[:, 1], requested)
        # Give measured sheets enough run to rise tangentially through the
        # local thickness. A sheet with a low lip still gets a local tuck,
        # but not the steep rise of a narrow, detached fragment.
        bed_r = analysis.bed.radius(th, ph)
        approach = np.clip(1.8 * (radius - bed_r) / radius, .16, .40)
        approach *= .78 + .44 * random[:, 1]
        # Vary the emergence footprint, not just the profile at one start
        # station. Most low rims start locally; a few run farther under cover.
        local_approach = .084 + .155 * random[:, 1]**3.0
        approach = np.where(tucked, np.minimum(approach, local_approach), approach)
        requested = np.where(supported & ((traced & sheets) | crown_exterior), np.maximum(requested, approach), requested)
        requested = np.where(supported, np.minimum(requested, .53), requested)
    arc = np.where((normal[:, 2] > 0.) & (upstream[:, 2] > 0.), np.minimum(requested, pole), requested)
    arc = np.where(local, np.minimum(arc, .105 + .028 * random[:, 1]), arc)
    # A wing that already sweeps away from its own measured crest has no
    # reason to continue its launch into the opposite wing's starting lane.
    across_part = -np.sign(normal[:, 1]) * upstream[:, 1]
    same_wing = body[:, 0, 1] * entry[:, 1] > 0.
    cannot_cross = traced & same_wing & (normal[:, 0] > .40) & (across_part > .18)
    until_part = np.arctan2(abs(normal[:, 1]), np.maximum(across_part, .01))
    arc = np.where(cannot_cross, np.minimum(arc, until_part), arc)
    part = np.zeros(len(body))
    if analysis.bed.crown_recess:
        # Intersect the backwards great-circle tangent with the sagittal
        # plane. Only lanes that already flow away from a nearby upper part
        # can start there; cheek locks and near-axial back lanes stay intact.
        across = -np.sign(normal[:, 1]) * upstream[:, 1]
        seam_arc = np.arctan2(abs(normal[:, 1]), np.maximum(across, 0.))
        seam_z = np.cos(seam_arc) * normal[:, 2] + np.sin(seam_arc) * upstream[:, 2]
        compatible = (across > .24) & (seam_z > np.cos(.40)) & (normal[:, 2] > np.cos(.77))
        compatible &= (seam_arc < .64) & (radius < .49)
        part = (compatible & ~local).astype(float)
        if not analysis.fused_crown_band:
            # An exposed part starts at a nearby inner crest. A removed fused
            # band instead interrupts that crest; its under-band launches are
            # checked against the separated solid by _accessory_clearance.
            part *= (quintic((seed[:, 2] - np.cos(.51)) / (np.cos(.33) - np.cos(.51))) *
                     quintic((.19 - abs(seed[:, 1])) / .09))
        # Keep a narrow, irregular part and never transfer roots across it.
        half_width = .006 + .012 * random[:, 2]
        amplitude = np.hypot(normal[:, 1], upstream[:, 1])
        start_arc = np.maximum(seam_arc - np.arcsin(np.minimum(half_width / np.maximum(amplitude, 1e-8), 1.)), 0.)
        arc += part * (start_arc - arc)
        arc = np.where(tucked, np.minimum(requested, arc), arc)
        part[tucked] = 0.
    # The final join must also lie below the surveyed exterior before we
    # classify a visually tucked root as internal for the radius taper.
    buried_launch = np.zeros(len(body), dtype=bool)
    if crown is not None:
        buried_launch = tucked & (part_side == 0.) & (radius < surface - .012)
    u = (np.arange(4 * bridge_points) / (4 * bridge_points))[None, :]
    root_dir = np.cos(arc)[:, None] * normal + np.sin(arc)[:, None] * upstream
    if supported.any():
        a = arc[supported, None] * (1. - u)
        d = np.cos(a)[..., None] * normal[supported, None] + np.sin(a)[..., None] * upstream[supported, None]
        # The supported fringe follows the same field as the gap fill. Blend
        # back into the measured azimuth derivative only near the join.
        ts, ps = th[supported], ph[supported]
        east = np.column_stack((-np.sin(ps), np.cos(ps), np.zeros_like(ps)))
        south = polar_vectors(ts + .5 * np.pi, ps)
        theta_rate = np.sum(downstream[supported] * south, axis=1)
        phi_rate = np.sum(downstream[supported] * east, axis=1) / np.maximum(np.sin(ts), .1)
        walk = np.minimum(arc[supported], ts - .016)
        ct = ts[:, None] - walk[:, None] * (1. - u)
        lane = crown.lane(ts, ps)
        slope = (crown.azimuth(ts+.005, lane) - crown.azimuth(ts-.005, lane)) / .01
        delta = walk * np.clip(phi_rate / np.maximum(theta_rate, .15) - slope, -1.8, 1.8)
        cp = crown.azimuth(ct, lane[:, None]) + delta[:, None] * (u - 1.) * quintic((u - .56) / .44)
        # Bound the direction change near the side and at glancing joins.
        align = (quintic((np.cos(ps) - .12) / .55) * quintic((theta_rate - .14) / .50) *
                 (~traced[supported] | tucked[supported]))[:, None]
        d = unit(d + align[..., None] * (polar_vectors(ct, cp) - d))
        _same_side(d, part_side[supported, None], .006 + .007 * random[supported, 2, None])
        d = unit(d)
        root_dir[supported] = d[:, 0]
    _same_side(root_dir, np.where(supported, 0., part_side), .006 + .007 * random[:, 2])
    tr, pr, _ = spherical(root_dir)
    uv = analysis.scalp.polar_uv(tr, pr)
    roots = analysis.scalp.roots(uv)
    chord = entry - roots
    projection = np.sum(chord * downstream, axis=1)
    # Ordered Bezier controls along the downstream direction, with an exact
    # downstream endpoint derivative. The root is the actual UV triangle point.
    third = 1. / 3.
    length = np.linalg.norm(chord, axis=1)
    handle = np.minimum(length, np.maximum(projection, 0.)) * third
    start = chord * third
    start += (.22 * part * handle)[:, None] * root_dir
    finish = downstream * handle[:, None]
    t = u[..., None]
    bridge = (roots[:, None] + t**2 * (3. - 2. * t) * chord[:, None] +
              3. * t * (1. - t) * ((1. - t) * start[:, None] - t * finish[:, None]))
    if supported.any():
        # Walk the measured shell along the incoming tangent. The radius
        # follows that shell between a local root emergence and a C1 join.
        theta, phi, _ = spherical(d)
        surf, certainty = crown.surface.sample(theta, phi)
        inner = analysis.bed.radius(theta.ravel(), phi.ravel()).reshape(theta.shape)
        entry_r = radius[supported, None]
        entry_shell = surface[supported, None]
        relative = np.clip(entry_r - entry_shell, -.075, .033)
        shell = np.maximum(inner + .004, surf + relative)
        # Do not transfer a fringe across an unsupported opening. Blend its
        # depth into the local continuation where the angular fit loses support.
        shell = entry_r + quintic((certainty - .38) / .30) * (shell - entry_r)
        radial_slope = np.sum(downstream[supported] * normal[supported], axis=1)
        angular_speed = np.linalg.norm(tangent[supported], axis=1)
        angular_travel = arc[supported] + align[:, 0] * (walk - arc[supported])
        end_speed = angular_speed + align[:, 0] * (theta_rate - angular_speed)
        dr = angular_travel * radius[supported] * np.clip(radial_slope / np.maximum(end_speed, .32), -.7, .7)
        end = entry_r + (u - 1.) * dr[:, None]
        shell += quintic((u - .72) / .28) * (end - shell)
        emergence_span = np.where(tucked[supported], .082, .115)
        rise = quintic((u * arc[supported, None]) / emergence_span[:, None])
        rise += quintic((u - .60) / .40) * (1. - rise)
        # Stagger lift continuously through the approach, keeping both
        # endpoint derivatives. A hard minimum can crease the interpolant
        # where the two ramps exchange ownership.
        skew = .86 * (random[supported, 3, None] - .50)
        takeoff = u + skew * u * (1. - u)
        # Keep lower layers inside the loft during the approach; let the
        # surface fibers carry the exposed transition onto the lock.
        lower_layer = 1. - quintic((depth[supported, None] - .56) / .43)
        buried = np.where(tucked[supported], 1., .58 * quintic((np.cos(ps) - .38) / .50))[:, None]
        exponent = 1. + buried * lower_layer * (.85 + .54 * random[supported, 3, None])
        traced_rise = quintic(takeoff**exponent)
        rise = np.where(traced[supported, None], traced_rise, rise)
        radial = _shell_departure(surf, inner, shell, roots[supported], rise)
        # Correct the chart-limit clamp, without transporting the root's
        # radial offset onto the roof.
        root_d = unit(roots[supported])
        adjustment = (1. - quintic(u / .57))[..., None] * (root_d - d[:, 0])[:, None]
        routed = unit(d + adjustment) * radial[..., None]
        routed[:, 0] = roots[supported]
        bridge[supported] = routed
    return _splice_launch(bridge, body, roots, bridge_points), uv, buried_launch


def _splice_launch(bridge, body, roots, bridge_points):
    # Uniform Catmull-Rom can overshoot when a tiny bridge step abuts a
    # long body step, even with perfectly aligned endpoint derivatives.
    # Redistribute the transition knots along its arc before routing.
    join, splice = 2, 4
    path = np.concatenate((bridge, body[:, join:splice + 1]), axis=1)
    arc = np.column_stack((np.zeros(len(path)), np.cumsum(np.linalg.norm(np.diff(path, axis=1), axis=-1), axis=1)))
    s = arc[:, -1:] * np.linspace(0., 1., bridge_points + splice + 1)[None, :]
    k = np.minimum(np.sum(arc[:, None, :] <= s[..., None], axis=-1) - 1, arc.shape[1] - 2)
    rows = np.arange(len(path))[:, None]
    f = (s - arc[rows, k]) / np.maximum(arc[rows, k+1] - arc[rows, k], 1e-12)
    prefix = path[rows, k] + f[..., None] * (path[rows, k+1] - path[rows, k])
    prefix[:, 0] = roots
    return np.concatenate((prefix, body[:, splice + 1:]), axis=1)


def _forward_launch(points, bridge, bed):
    """Test the routed join, including the cubic, not just the fitted controls."""
    step = np.diff(points[:, :bridge + 4], axis=1)
    axis = unit(step[:, :-1])
    d = np.linalg.norm(step[:, :-1], axis=-1)
    prev = np.concatenate((np.zeros_like(step[:, :1]), step[:, :-2]), axis=1)
    incoming = np.sum(prev * axis, axis=-1)
    following = np.sum(step[:, 1:] * axis, axis=-1)
    # Catmull-Rom derivative in Bernstein form: positive outer controls,
    # then the middle control 4*d_i - d_(i-1) - d_(i+1).
    middle = 4. * d - incoming - following
    outer_a = incoming + d
    outer_b = d + following
    # A quadratic can stay positive even with a negative middle control.
    # With positive ends its minimum is nonnegative iff B >= -sqrt(A*C).
    forward = (outer_a > 0.) & (outer_b > 0.) & (
        middle >= -np.sqrt(np.maximum(outer_a * outer_b, 0.)))
    chord = points[:, bridge] - points[:, 0]
    downstream = points[:, bridge + 2] - points[:, bridge]
    start = bridge + 3
    later = points[:, start:-1]
    theta, phi, rho = spherical(later)
    cap = (theta < polar_limit(phi)) & (rho < bed.radius(theta.ravel(), phi.ravel()).reshape(rho.shape) + 4. * bed.inset)
    entering = later - points[:, start-1:-2]
    leaving = points[:, start+1:] - later
    folded = np.sum(entering * leaving, axis=-1) <= 0.
    return (forward.all(axis=1) & (following > 0.).all(axis=1) &
            (np.sum(chord * downstream, axis=1) > 0.) & ~(cap & folded).any(axis=1))


def _upper_flow(points):
    """Disallow reverse turns on the dome, not on sculpted spiral ends."""
    step = np.diff(points, axis=1)
    p = points[:, 1:-1]
    on_head = (p[..., 2] > -.15) & (np.linalg.norm(p, axis=-1) < .79)
    return ~np.any(on_head & (np.sum(step[:, :-1] * step[:, 1:], axis=-1) <= 0.), axis=1)


def meridian_arch(body, analysis, random, lead, bridge_points, compact=None):
    if not analysis.cascade:
        theta, phi, radius = spherical(body[:, :8])
        stride = .003 * np.arange(theta.shape[1])
        opening = np.minimum.accumulate((theta - stride)[:, ::-1], axis=1)[:, ::-1] + stride
        opening = np.maximum(opening, .006 + stride)
        body[:, :7] = polar_vectors(opening[:, :7], phi[:, :7]) * radius[:, :7, None]
    theta, phi, radius = spherical(body[:, 0])
    if compact is not None:
        compact = compact | (body[:, 0, 0] > .07)
    jitter = .15 if compact is None else np.where(compact, .040, .15)
    root_phi = phi + jitter * (random[:, 0] - .5)
    limit = polar_limit(root_phi)
    if compact is not None:
        lead = np.where(compact, .22 * lead, lead)
    root_t = np.minimum(theta - lead * (.20 + 1.35 * random[:, 1]), limit * (.940 + .044 * random[:, 2]))
    profile = analysis.parting_profile
    if profile is not None:
        root_direction = polar_vectors(root_t, root_phi)
        distance = profile.signed_distance(root_direction)
        near = profile.active(body[:, 0]) & (abs(distance) < 2.6 * profile.half_width)
        side = np.where(distance >= 0., 1., -1.)
        side = np.where(abs(distance) < .35 * profile.half_width,
                        np.where(random[:, 0] < .5, -1., 1.), side)
        amount = (0.62 + .58 * random[:, 2]) * profile.half_width
        root_direction[near] = profile.root_direction(root_direction[near], side[near], amount[near])
        root_t, root_phi, _ = spherical(root_direction)
        root_t = np.minimum(root_t, limit * .978)
    uv = analysis.scalp.polar_uv(np.maximum(root_t, .001 * limit), root_phi)
    roots = analysis.scalp.roots(uv)
    tr, pr, rr = spherical(roots)
    k = np.arange(bridge_points)[None, :] / bridge_points
    ease = quintic(k)
    a = tr[:, None] + (theta - tr)[:, None] * (.45 * k + .55 * ease)
    dphi = np.arctan2(np.sin(phi - pr), np.cos(phi - pr))
    b = pr[:, None] + dphi[:, None] * ease
    bed = analysis.bed
    radial = bed.radius(a.ravel(), b.ravel()).reshape(a.shape)
    radial += (rr - bed.radius(tr, pr))[:, None] * (1. - ease)
    radial += (radius - bed.radius(theta, phi))[:, None] * ease
    arch = (.003 + .0015 * random[:, 3]) * (body[:, 0, 0] <= .04)
    for lo, hi in analysis.accessory_bounds:
        near = ((body[:, 0] >= lo - .06) & (body[:, 0] <= hi + .06)).all(axis=1)
        arch[near] = 0.
    radial += arch[:, None] * (4 * k * (1 - k))**2
    if compact is not None:
        b[compact] = pr[compact, None] + dphi[compact, None] * k
        radial[compact] = rr[compact, None] + (radius[compact]-rr[compact])[:, None]*k
    bridge = polar_vectors(a, b) * radial[..., None]
    bridge[:, 0] = roots
    return bridge, uv


def _smooth_launch(points, bridge):
    """Fair the join before collision routing, without touching the UV root."""
    stop = min(bridge + 5, points.shape[1] - 1)
    weight = .24 * (1. - quintic((np.arange(1, stop) - bridge) / 5.))
    for _ in range(2):
        points[:, 1:stop] += weight[None, :, None] * (
            points[:, :stop-1] + points[:, 2:stop+1] - 2. * points[:, 1:stop])


def _cap_height(xy, radius):
    """Intersect a vertical line with the upper radial bed."""
    r = np.linalg.norm(xy, axis=-1)
    phi = np.arctan2(xy[..., 1], xy[..., 0])
    low, high = np.zeros_like(r), np.full_like(r, .80)
    for _ in range(19):
        z = .5 * (low + high)
        theta = np.arctan2(r, z)
        inside = np.hypot(r, z) < radius(theta.ravel(), phi.ravel()).reshape(theta.shape)
        low = np.where(inside, z, low)
        high = np.where(inside, high, z)
    return high


def _fair_lateral_part(points, uv, allowance, scalp, radius, first_join, margin, head=None, parting=None):
    """Reconnect only the anterior, side-sweeping launches on their UV cap.

    All arrays use canonical length units. The downstream join and every
    later knot are preserved. The scalp supplies polar_uv() and roots().
    """
    x, y, z = points[:, 0].T
    line0 = np.zeros_like(x) if parting is None else parting.line_y(x, z)
    local_y = y - line0
    pending = (x > .029) & (abs(local_y) < .078) & (z > .189)
    changed = np.zeros(len(points), bool)
    for j in range(max(3, first_join), min(first_join + 6, points.shape[1] - 2)):
        t = points[:, j + 1] - points[:, j]
        if parting is None:
            line_j = np.zeros_like(x)
            line_next = line_j
        else:
            line_j = parting.line_y(points[:, j, 0], points[:, j, 2])
            line_next = parting.line_y(points[:, j + 1, 0], points[:, j + 1, 2])
        lateral_step = t[:, 1] - (line_next - line_j)
        side = np.sign(lateral_step)
        side = np.where(side == 0., np.where(local_y >= 0., 1., -1.), side)
        hand = side * (points[:, j, 1] - line_j)
        start = np.minimum(np.maximum(abs(local_y), .0015), hand - .018)
        dx = t[:, 0] / np.maximum(abs(lateral_step), 1e-10)
        root_x = points[:, j, 0] - dx * (hand - start)
        take = pending & ~changed & (hand > .023) & (hand < .224) & (abs(lateral_step) > .004)
        take &= (abs(dx) < .94) & (root_x > .025) & (root_x < .243)
        take &= (points[:, j, 2] > .145) & (points[:, j, 0] > .018)
        if not take.any():
            continue
        ids = np.flatnonzero(take)
        u = np.arange(j + 1)[None, :] / j
        join = points[ids, j]
        z0 = _cap_height(np.column_stack((root_x[ids], side[ids] * start[ids])), radius)
        target_y = side[ids] * start[ids]
        if parting is not None:
            target_y += parting.line_y(root_x[ids], z0)
        target = np.column_stack((root_x[ids], target_y))
        z0 = _cap_height(target, radius)
        theta, phi, _ = spherical(np.column_stack((target, z0)))
        keys = scalp.polar_uv(theta, phi)
        root = scalp.roots(keys)
        speed = np.clip(j * abs(t[ids, 1]) / np.maximum(hand[ids] - start[ids], .012), .62, 1.70)
        s = u + (speed[:, None] - 1.) * (u - 1.) * u**2
        xy = root[:, None, :2] + s[..., None] * (join[:, None, :2] - root[:, None, :2])
        bed_z = _cap_height(xy, radius)
        g0 = root[:, 2] - bed_z[:, 0]
        g1 = join[:, 2] - bed_z[:, -1]
        dh = u**2 * (3. - 2. * u)
        last = join[:, :2] + t[ids, :2]
        last_gap = (join[:, 2] + t[ids, 2]) - _cap_height(last, radius)
        dg = np.clip(j * (last_gap - g1), -.032, .086)
        lift = g0[:, None] + (g1 - g0)[:, None] * dh + dg[:, None] * u**2 * (u - 1.)
        # A tangent entry can be nearly flush with the chart. Ramp the
        # interior margin between the pinned UV point and measured join.
        interior = np.maximum(.0020, margin * 1.65) * np.sin(np.pi * u)**2
        lift = np.maximum(lift, g0[:, None] + (g1 - g0)[:, None] * u + interior)
        prefix = np.concatenate((xy, (bed_z + lift)[..., None]), axis=2)
        prefix[:, 0] = root
        prefix[:, -1] = join
        # Check the actual interpolant, including the first unchanged span.
        trial = np.concatenate((prefix, points[ids, j+1:j+3]), axis=1)
        delta = np.diff(trial, axis=1)
        left, right = _spline_offsets(delta)
        minimum = np.full((len(ids), j + 1), np.inf)
        clear_side = np.ones(len(ids), bool)
        clear_head = np.ones(len(ids), bool)
        for f in (.0, .125, .25, .375, .50, .625, .75, .875, 1.):
            p = trial[:, :j+1] + f * delta[:, :j+1] + _offset_at(f, left[:, :j+1], right[:, :j+1])
            th, ph, rho = spherical(p)
            gap = rho - radius(th.ravel(), ph.ravel()).reshape(th.shape)
            minimum = np.minimum(minimum, gap)
            if parting is None:
                local_p_y = p[..., 1]
            else:
                local_p_y = p[..., 1] - parting.line_y(p[..., 0], p[..., 2])
            clear_side &= (side[ids, None] * local_p_y > 0.).all(1)
            if head is not None:
                hg = head.gap(p)
                clear_head &= (hg[:, 1:] > margin + .003).all(1) & (hg[:, 0] > .0005)
        # The on-surface root can sit just below the analytic radius on a
        # triangulated cap. The moving body still needs positive clearance.
        accept = (clear_side & clear_head & (minimum[:, 0] > -.00030) &
                  (minimum[:, 1:].min(1) > .00020) & (np.linalg.norm(delta, axis=-1).min(1) > 1.e-6))
        keep = ids[accept]
        points[keep, :j] = prefix[accept, :j]
        uv[keep] = keys[accept]
        room = np.minimum(minimum[accept, :j], np.pad(minimum[accept, :j-1], ((0, 0), (1, 0)), mode="edge"))
        room = np.minimum(.42 * np.maximum(room - .00020, 0.), .45 * abs(prefix[accept, :j, 1]))
        allowance[keep, :j] = np.minimum(allowance[keep, :j], room)
        changed[keep] = True
    return changed


def _launch(points):
    theta, phi, radius = spherical(points[:, :4])
    rising = np.maximum.accumulate(theta, axis=1)
    mask = rising > theta + 1e-7
    points[:, :4][mask] = radius[mask, None] * polar_vectors(rising[mask], phi[mask])


def _head_violations(head, start, step, length, gap, margin):
    """Use Lipschitz distance bounds to certify the entire segment against the head."""
    d0, d1 = gap[:, :-1], gap[:, 1:]
    slack = .5 * (d0 + d1 - length)
    margins = np.broadcast_to(margin, length.shape).ravel()
    ids = np.flatnonzero(slack.ravel() < margins)
    start, step = start.reshape(-1, 3), step.reshape(-1, 3)
    left, right = np.zeros(len(ids)), np.ones(len(ids))
    d0, d1, length = d0.ravel()[ids], d1.ravel()[ids], length.ravel()
    flagged, witnesses, distances = [], [], []
    for level in range(8):
        if not len(ids):
            break
        t = .5 * (left + right)
        mid = start[ids] + t[:, None] * step[ids]
        dm = head.gap(mid)
        half_len = (right - left) * .5 * length[ids]
        target = margins[ids]
        low = .5 * (d0 + dm - half_len) < target
        high = .5 * (dm + d1 - half_len) < target
        bad = (dm < target) | ((low | high) if level == 7 else False)
        if bad.any():
            flagged.extend(ids[bad])
            witnesses.extend(mid[bad])
            distances.extend(dm[bad])
        lo, hi = low & ~bad, high & ~bad
        ids, left, right, d0, d1 = (np.concatenate((ids[lo], ids[hi])),
            np.concatenate((left[lo], t[hi])), np.concatenate((t[lo], right[hi])),
            np.concatenate((d0[lo], dm[hi])), np.concatenate((dm[lo], d1[hi])))
    if not flagged:
        return np.empty(0, np.intp), np.empty((0, 3)), slack
    # One correction per original segment, even when both halves need work.
    order = np.argsort(distances, kind="stable")
    keys = np.asarray(flagged)[order]
    _, first = np.unique(keys, return_index=True)
    return keys[first], np.asarray(witnesses)[order[first]], slack


def _spline_offsets(step):
    # Control polygon offsets of Blender's uniform Catmull-Rom from its straight chord.
    prev = np.concatenate((np.zeros_like(step[:, :1]), step[:, :-1]), axis=1)
    nxt = np.concatenate((step[:, 1:], np.zeros_like(step[:, :1])), axis=1)
    return (prev - step) / 6., (step - nxt) / 6.


def _offset_at(u, left, right):
    return 3. * u * (1. - u) * ((1. - u) * left + u * right)


def _accessory_clearance(points, allowance, analysis):
    clear = np.ones(len(points), dtype=bool)
    if analysis.accessory_tree is None:
        return clear
    a, b = points[:, :-1], points[:, 1:]
    step = b - a
    l, r = _spline_offsets(step)
    c, d = a + step / 3. + l, b - step / 3. + r
    low = np.minimum(np.minimum(a, b), np.minimum(c, d))
    high = np.maximum(np.maximum(a, b), np.maximum(c, d))
    near, test = np.zeros(a.shape[:2], bool), np.zeros(a.shape[:2], bool)
    margin = .001
    for lo, hi in analysis.accessory_bounds:
        near |= ((low <= hi + .023) & (high >= lo - .023)).all(axis=-1)
        test |= ((low <= hi + margin) & (high >= lo - margin)).all(axis=-1)
    rows, cols = np.where(near)
    # These are the four knots that control the affected Catmull-Rom span.
    for offset in (-1, 0, 1, 2):
        allowance[rows, np.clip(cols + offset, 0, points.shape[1] - 1)] = 0.

    nearest = analysis.accessory_tree.find_nearest
    rows = np.where(test)[0]
    hull = np.stack((a[test], c[test], d[test], b[test]), axis=1)
    for level in range(7):
        if not len(rows):
            break
        edge = .5 * (hull[:, :-1] + hull[:, 1:])
        pair = .5 * (edge[:, :-1] + edge[:, 1:])
        mid = .5 * (pair[:, 0] + pair[:, 1])
        # The control hull bounds the entire cubic. Uncertified contact is rejected.
        radius = np.linalg.norm(hull - mid[:, None], axis=-1).max(axis=1)
        gap = np.array([result if (result := nearest(p, r)[3]) is not None else np.inf
                        for p, r in zip(mid.tolist(), (radius + margin).tolist())])
        clear[rows[gap <= (margin if level < 6 else np.finfo(float).max)]] = False
        pending = np.isfinite(gap) & clear[rows]
        rows = np.tile(rows[pending], 2)
        h, e, p, m = hull[pending], edge[pending], pair[pending], mid[pending]
        hull = np.concatenate((np.stack((h[:, 0], e[:, 0], p[:, 0], m), axis=1),
                               np.stack((m, p[:, 1], e[:, 2], h[:, 3]), axis=1)))
    return clear


def _route(points, analysis, margin, *, sheet_finish=None):
    """Check the Catmull-Rom curve between knots; never clip a tip."""
    bed, head = analysis.bed, analysis.head
    for attempt in range(10):
        if not analysis.cascade:
            _launch(points)
        movable = np.ascontiguousarray(points[:, 1:])
        _keep_outside(movable, analysis, margin)
        points[:, 1:] = movable
        a, b = points[:, :-1], points[:, 1:]
        step = b - a
        length = np.linalg.norm(step, axis=-1)
        left, right = _spline_offsets(step)
        bow = .75 * np.maximum(np.linalg.norm(left, axis=-1), np.linalg.norm(right, axis=-1))
        bed_gap = bed.gap(points)
        worst_pt = (a + b) * .5 + _offset_at(.5, left, right)
        worst_gap = bed.gap(worst_pt)
        near = np.minimum(bed_gap[:, :-1], bed_gap[:, 1:]) < 1.4 * (length + bow)
        def check_spans(mask, fractions):
            idx_r, idx_c = np.where(mask)
            origin, tangent, ca, cb = a[mask], step[mask], left[mask], right[mask]
            for weight in fractions:
                cand = origin + weight * tangent + _offset_at(weight, ca, cb)
                cgap = bed.gap(cand)
                take = cgap < worst_gap[idx_r, idx_c]
                if take.any():
                    worst_gap[idx_r[take], idx_c[take]] = cgap[take]
                    worst_pt[idx_r[take], idx_c[take]] = cand[take]
        if near.any():
            check_spans(near, (.125, .25, .375, .625, .75, .875))
        # The smooth cheek/neck blend can be narrower than a long strand span.
        close_bed = near & (worst_gap < .006) & (length + bow > .017)
        if close_bed.any():
            check_spans(close_bed, (.0625, .1875, .3125, .4375, .5625, .6875, .8125, .9375))
        hit = worst_gap < .00030
        launch_ok = analysis.cascade or np.all(np.diff(spherical(points[:, :4])[0], axis=1) >= -2e-6)
        allowance = np.maximum(np.minimum(worst_gap, .5 * (bed_gap[:, :-1] + bed_gap[:, 1:] -
                                                            1.8 * (length + 2. * bow))), 0.)

        collision = np.empty(0, np.intp)
        if head is not None:
            head_gap = head.gap(points)
            if np.any(head_gap[:, 0] <= 0.):
                raise ValueError("A UV root lies inside the supplied head; the proxy scalp does not fit")
            head_slack = .5 * (head_gap[:, :-1] + head_gap[:, 1:] - length) - bow
            close = head_slack < margin
            if close.any():
                u = np.linspace(0., 1., 9)[None, :, None]
                ca, cb = left[close], right[close]
                knots = a[close, None] + u * step[close, None] + _offset_at(u, ca[:, None], cb[:, None])
                substep = np.diff(knots, axis=1)
                fine_gap = head.gap(knots)
                # Error of a secant over h is bounded by h^2/8 times max |P''|.
                acceleration = np.maximum(np.linalg.norm(6. * cb - 12. * ca, axis=1),
                                          np.linalg.norm(6. * ca - 12. * cb, axis=1))
                invalid, witnesses, _ = _head_violations(head, knots[:, :-1], substep,
                    np.linalg.norm(substep, axis=-1), fine_gap, margin + acceleration[:, None] / 512. - 1e-5)
                collision = np.flatnonzero(close)[invalid // 8]
                if len(collision):
                    priority = np.argsort(head.gap(witnesses), kind="stable")
                    _, first = np.unique(collision[priority], return_index=True)
                    keep = priority[first]
                    collision, witnesses = collision[keep], witnesses[keep]
            allowance = np.minimum(allowance, np.maximum(head_slack - margin, 0.))
            invalid_head = head_gap[:, 1:] < margin - 1e-5
        else:
            invalid_head = np.zeros_like(bed_gap[:, 1:], dtype=bool)

        invalid_bed = bed_gap[:, 1:] < margin - 1e-5
        valid = ~(hit.any(axis=1) | invalid_bed.any(axis=1) | invalid_head.any(axis=1))
        valid[collision // length.shape[1]] = False
        if (valid.all() and launch_ok) or (analysis.cascade and attempt == 9):
            distinct = (length > 1e-7).all(axis=1)
            if not analysis.cascade and not distinct.all():
                raise ValueError("A reconstructed ribbon contains coincident strand knots")
            # Either neighboring segment limits its endpoint; the root never moves in the finish graph.
            padded = np.pad(allowance, ((0, 0), (2, 2)), mode="edge")
            safe = np.minimum.reduce([padded[:, i:i + points.shape[1]] for i in range(4)]) * .32
            safe *= quintic((np.arange(points.shape[1]) - 4.) / 5.)
            if sheet_finish is not None:
                # These are dense, smoothly sampled trajectories. Use the
                # measured local span clearance, not a fixed 10-knot lockout.
                span = np.minimum(worst_gap, np.minimum(bed_gap[:, :-1], bed_gap[:, 1:]))
                if head is not None:
                    span = np.minimum(span, head_slack)
                span = np.maximum(span - margin, 0.)
                sheet_safe = .42 * np.minimum(np.pad(span, ((0, 0), (1, 0)), mode="edge"),
                                              np.pad(span, ((0, 0), (0, 1)), mode="edge"))
                safe += sheet_finish * (np.minimum(sheet_safe, .006) - safe)
                safe[:, 0] = 0.
            if analysis.cascade:
                return length, safe, valid & distinct
            return length, safe

        if hit.any():
            row, col = np.where(hit)
            wpt = worst_pt[row, col]
            nearest = wpt.copy()
            bed.keep_outside(nearest, margin + .003 + .003 * attempt + .18 * length[row, col])
            delta = nearest - wpt
            gain = np.where(col == 0, 2.2, 1.0)[:, None]
            np.add.at(points, (row, col + 1), gain * delta)
            np.add.at(points, (row[col > 0], col[col > 0]), delta[col > 0])
        if len(collision):
            row, col = np.unravel_index(collision, length.shape)
            moved = witnesses.copy()
            head.keep_outside(moved, margin + .002 + .003 * attempt + .18 * length[row, col])
            delta = moved - witnesses
            gain = np.where(col == 0, 2.2, 1.0)[:, None]
            np.add.at(points, (row, col + 1), gain * delta)
            np.add.at(points, (row[col > 0], col[col > 0]), delta[col > 0])

    raise ValueError(f"Could not route hair outside the scalp/head at this resolution "
                     f"(bed chords: {hit.sum()}, head chords: {len(collision)}, "
                     f"bed knots: {invalid_bed.sum()}, head knots: {invalid_head.sum()}, monotonic launch: {launch_ok})")


def _make_lock(ribbon, index, count, rng, analysis, config, bridge_points, tier):
    _, lo, hi, advance, shorten, lead, thickness_factor = _LAYERS[index]
    rand = rng.random((count, 20))
    nlanes = int(np.clip(np.rint(ribbon.width / .022), 1, 18))
    centers = (np.arange(nlanes) + rng.uniform(.28, .72, nlanes)) / nlanes
    lane = np.minimum((rand[:, 4] * nlanes).astype(int), nlanes - 1)
    center = centers[lane, None]
    phase = 2 * np.pi * rand[:, 5]
    disk = np.sqrt(rand[:, 6])
    s = np.linspace(0., 1., config.points_per_strand - bridge_points)[None, :]
    peak = np.exp(-((s - .54) / .24)**2) * np.sin(.5 * np.pi * s) * (1. - .82 * s**3)
    u = center + (.78 * disk * np.cos(phase) / nlanes)[:, None] * (1. - .20 * peak + .32 * s**4)
    depth = lo + (hi - lo) * (.50 + .48 * disk * np.sin(phase))
    flow_depth = depth[:, None] + .035 * (rand[:, 7, None] - .5) * np.sin(np.pi * s)
    feather = rand[:, 8] < config.tip_feather_fraction
    end = np.where(feather, .935 + .095 * rand[:, 9]**.78, .715 + .225 * rand[:, 9]**.75)
    if tier != _BODY:
        end = .52 * end + .48 * (.955 + .045 * rand[:, 9])
    end = np.clip(end + .080 * (rand[:, 10] - .5) - shorten, .52, 1.045)
    face = ribbon.role in {"bang", "face"}
    start = (.006 + advance * rand[:, 11]**.7) * (.55 if face else 1.)
    if index < 2 and not face:
        start += .20 * rand[:, 12] * (rand[:, 13] < (.44 if index == 0 else .23))
    t = start[:, None] + (end - start)[:, None] * s
    inner, outer, normal, width_axis = ribbon.sample(t, u)
    body = _project_volume(inner, outer, normal, flow_depth, s, analysis, config.volume_loft, ribbon)
    tangent = unit(np.gradient(body, axis=1))
    side = unit(np.cross(tangent, normal))
    loft_direction = unit(np.cross(side, tangent))
    wave = 2 * np.pi * rand[:, 14, None] + (4.2 + 5.9 * rand[:, 15, None]) * s
    amp = config.wander_strength * (.0012 + .0031 * rand[:, 16, None]) * (.15 + .85 * s**1.25)
    if tier != _BODY:
        amp *= .43
    outward = amp * .72 * np.sin(wave)
    if index == 3:
        outward += config.wander_strength * (.002 + .007 * rand[:, 17, None]**2) * np.sin(np.pi * (.10 + .88 * s))
    body += (amp * np.cos(wave))[..., None] * side + outward[..., None] * loft_direction

    margin = config.head_clearance_mm * .001
    _keep_outside(body, analysis, margin + .001)
    bridge, uv = meridian_arch(body, analysis, rand, lead, bridge_points)
    points = np.concatenate((bridge, body), axis=1)
    _smooth_launch(points, bridge_points)
    _style_relief(points, analysis.crown_relief, tier, bridge=bridge_points - 2)
    routed = _route(points, analysis, margin)
    if analysis.cascade:
        lengths, allowance, valid = routed
        if not valid.all():
            raise ValueError("A native volumetric lock failed connected clearance routing")
    else:
        lengths, allowance = routed
    changed = _fair_lateral_part(points, uv, allowance, analysis.scalp, analysis.bed.radius,
                                 bridge_points, margin, analysis.head, analysis.parting_profile)
    lengths[changed] = np.linalg.norm(np.diff(points[changed], axis=1), axis=-1)
    arc = np.column_stack((np.zeros(count), np.cumsum(lengths, axis=1)))
    arc /= arc[:, -1:]
    scale = analysis.frame.scale_to_canon
    radius_scale = .001 * (scale if config.auto_scale_radius else 1.)
    radius0 = config.root_radius_mm * thickness_factor * (.85 + .30 * rand[:, 18, None])
    radius1 = config.tip_radius_mm * (.78 + .44 * rand[:, 19, None])
    radius = radius_scale * (radius1 + (radius0 - radius1) * (1 - arc**2.1)**1.3)
    pull = np.clip((center - u) * ribbon.width, -.012, .012)
    clump = np.zeros_like(points)
    clump[:, bridge_points:] = peak[..., None] * (width_axis * pull[..., None] +
        loft_direction * ((.5 * (lo + hi) - depth) * .047)[:, None, None])
    drop = np.maximum.accumulate(np.maximum(points[:, :1, 2] - points[..., 2], 0.), axis=1)
    spatial = np.divide(drop, drop[:, -1:], out=arc.copy(), where=drop[:, -1:] > 1e-5)
    dye = (.68 * arc + .32 * spatial) * (.65 + .35 * ribbon.honey)
    return points * scale, uv, radius, clump * scale, allowance * scale, depth, feather, dye


def _allocate(count, weights):
    weights = np.asarray(weights)
    exact = count * weights / weights.sum()
    result = exact.astype(int)
    result[np.argsort(result - exact, kind="stable")[:count - result.sum()]] += 1
    return result


@dataclass(frozen=True)
class StrandData:
    positions: np.ndarray
    root_uv: np.ndarray
    radius: np.ndarray
    clump_offset: np.ndarray
    finish_allowance: np.ndarray
    layer: np.ndarray
    depth: np.ndarray
    feather: np.ndarray
    density_key: np.ndarray
    flyaway_key: np.ndarray
    component: np.ndarray
    ombre_factor: np.ndarray
    stats: dict
    ribbon_spread: np.ndarray | None = None
    ribbon_finish: np.ndarray | None = None
    outward_allowance: np.ndarray | None = None
    attachment_component: np.ndarray | None = None
    flyaway_gain: np.ndarray | None = None
    foreground_tier: np.ndarray | None = None
    updo_region: np.ndarray | None = None
    braid_bundle: np.ndarray | None = None
    guides: GuideData | None = None


@dataclass(frozen=True)
class _SupportedLane:
    patch: Patch
    path: np.ndarray
    weight: float
    attachment: int | None


def _arc_points(path, count):
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return np.column_stack([np.interp(np.linspace(0., arc[-1], count), arc, a) for a in path.T])


def _trace_lane_patch(patch, seeds, rng, attachment):
    """Area samples carry the sheet; geodesic leaves carry curls and fine tips."""
    flow = _mesh_flow(patch, seeds)
    distance = flow[2]
    end = distance[np.isfinite(distance)].max()
    if end < .026:
        return []
    streams = _streamlines(patch, flow, max(26, round(260 * patch.area**.70)), rng)
    terminals = _terminal_paths(patch, flow)
    # More than one converged streamline is needed near the open ends of a
    # broad sheet. Sample the actual contour, not just its lowest vertex.
    high = np.flatnonzero(np.isfinite(distance) & (distance > .69 * end))
    if len(high):
        for i in rng.choice(high, size=min(len(high), max(12, round(110 * patch.area**.65))), replace=False):
            _, p = _mesh_path(patch.vertices, flow[3], int(i))
            if len(p) > 3:
                terminals.append((p, .07))

    def long_enough(p):
        return np.linalg.norm(np.diff(p, axis=0), axis=1).sum() > max(.024, .20 * end)

    streams = [p for p in streams if long_enough(p)]
    terminals = [(p, w) for p, w in terminals if long_enough(p)]
    share = .76 if streams and terminals else float(bool(streams))
    loft = [(p, share / len(streams)) for p in streams]
    total = sum(w for _, w in terminals)
    loft.extend((p, (1. - share) * w / total) for p, w in terminals)
    tree = BVHTree.FromPolygons(patch.vertices.tolist(), patch.indices.tolist(), all_triangles=True)
    result = []
    for p, w in loft:
        length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        path = _arc_points(p, max(12, min(290, round(length / .009))))
        for _ in range(8):
            a = .50 * path[1:-1] + .25 * (path[:-2] + path[2:])
            valid = _clearance_samples(tree, a) < .013
            path[1:-1][valid] = a[valid]
        result.append(_SupportedLane(patch, path, w * patch.area, attachment))
    return result


def _lane_index(lanes):
    samples = [(i, j) for i, lane in enumerate(lanes) for j in range(1, len(lane.path) - 2, 3)]
    tree = KDTree(len(samples))
    for index, (i, j) in enumerate(samples):
        tree.insert(lanes[i].path[j], index)
    tree.balance()
    return tree, samples


def _join_lane(lane, hosts, index, host_shell, branch_shell):
    tree, samples = index
    p = lane.path
    direction = unit(p[min(4, len(p)-1)] - p[0])
    choices = []
    for _, i, gap in tree.find_range(p[0], .048):
        host, k = samples[i]
        q = hosts[host].path
        along = unit(q[k+1] - q[k-1])
        turn = float(np.dot(direction, along))
        gap_dir = unit(p[0] - q[k])
        # Feet on adjacent folds can be close without supporting a forward
        # transition. Reject reverse and nearly normal joins beyond a small seam.
        if turn < .28 or (gap > .018 and min(along @ gap_dir, direction @ gap_dir) < -.23):
            continue
        choices.append((gap + .016 * (1. - turn), host, k, gap, along))
    t = np.linspace(0., 1., 7)[1:-1, None]
    for _, host, k, gap, along in sorted(choices, key=lambda item: item[:3])[:12]:
        base = hosts[host]
        q = base.path[k]
        a, b = q + .36 * gap * along, p[0] - .36 * gap * direction
        bridge = (1.-t)**3 * q + 3.*t*(1.-t)**2 * a + 3.*t**2*(1.-t) * b + t**3 * p[0]
        slack = np.minimum(_clearance_samples(host_shell, bridge), _clearance_samples(branch_shell, bridge))
        if slack.max() <= .019:
            return _SupportedLane(lane.patch, np.vstack((base.path[:k+1], bridge, p)), lane.weight, base.attachment)
    return None


def _gathered_lanes(analysis, rng):
    crown = analysis.gathered_crown
    tri = np.concatenate([p.triangles for p in analysis.patches if p.component in crown.components])
    tree = BVHTree.FromPolygons(tri.reshape(-1, 3).tolist(), np.arange(tri.size // 3).reshape(-1, 3).tolist(), all_triangles=True)
    by_id = {p.component: p for p in analysis.patches}
    hosts = {}
    for tie in crown.attachments:
        patch = by_id[tie.component]
        dist = np.linalg.norm(patch.vertices - tie.contact, axis=1)
        seeds = np.flatnonzero(dist <= dist.min() + .026)
        paths = _trace_lane_patch(patch, seeds, rng, tie.component)
        if not paths:
            raise ValueError(f"No continuous surface lane from high attachment {tie.component}")
        hosts[tie.component] = paths
    indices = {k: _lane_index(v) for k, v in hosts.items()}
    lanes = [lane for group in hosts.values() for lane in group]
    satellites, unresolved = {}, []
    front = []
    for patch in sorted(analysis.patches, key=lambda p: -p.area):
        if patch.component in hosts or patch.component in crown.components:
            continue
        v = patch.vertices
        if np.linalg.norm(np.ptp(v, axis=0)) < .026:
            unresolved.append(patch.component)
            continue
        mid = np.median(v, axis=0)
        side = next((a for a in crown.attachments if a.contact[1] * mid[1] > 0.), None)
        if side is not None and abs(mid[1]) > abs(side.contact[1]) + .13:
            satellites[patch.component] = (patch, side.component)
            continue
        gap = _clearance_samples(tree, v)
        top = np.quantile(v[:, 2], .965)
        projecting = v[:, 2].min() > .16 and top > analysis.cranial_canopy.crest_height + .09
        # For an ascending hook the source endpoint is at the bottom, not at
        # the extremum. Regular locks begin at their proximal upper contact.
        upper = np.arange(len(v)) if projecting else np.flatnonzero(v[:, 2] > top - .10)
        anchor = gap[upper].min()
        if anchor <= .102:
            keep = upper[gap[upper] < anchor + (.012 if projecting else .027)]
            paths = _trace_lane_patch(patch, keep, rng, None)
            for lane in paths:
                emphasis = 5.8 if projecting else 1.75 if mid[0] > .12 else .80
                front.append(_SupportedLane(patch, lane.path, lane.weight * emphasis, None))
            if paths:
                continue
        satellites[patch.component] = (patch, None)

    def shell(group):
        tri = np.concatenate([p.triangles for p in {lane.patch.component: lane.patch for lane in group}.values()])
        return BVHTree.FromPolygons(tri.reshape(-1, 3).tolist(), np.arange(tri.size // 3).reshape(-1, 3).tolist(), all_triangles=True)

    front_index = _lane_index(front) if front else None
    host_shells = {owner: shell(group) for owner, group in hosts.items()}
    if front:
        host_shells[None] = shell(front)
    for patch, owner in satellites.values():
        bases, spatial = (hosts[owner], indices[owner]) if owner is not None else (front, front_index)
        if spatial is None:
            unresolved.append(patch.component)
            continue
        v = patch.vertices
        tree, _ = spatial
        nearest = np.array([hit if (hit := tree.find(p)[2]) is not None else np.inf for p in v])
        reach = nearest < .040
        if not reach.any():
            unresolved.append(patch.component)
            continue
        top = np.quantile(v[:, 2], .98)
        # Score the proximal part of a fragment; a distal loop meeting the
        # core isn't an appropriate base for tracing an outer ribbon backwards.
        cost = nearest + .19 * np.maximum(top - v[:, 2], 0.)
        seed = np.flatnonzero(reach)[np.argmin(cost[reach])]
        seeds = np.flatnonzero(reach & (np.linalg.norm(v - v[seed], axis=1) < .025))
        traced = _trace_lane_patch(patch, seeds, rng, owner)
        branch = BVHTree.FromPolygons(v.tolist(), patch.indices.tolist(), all_triangles=True)
        joined = [j for lane in traced if (j := _join_lane(lane, bases, spatial, host_shells[owner], branch)) is not None]
        if not joined:
            unresolved.append(patch.component)
        else:
            weight = patch.area / sum(lane.weight for lane in joined)
            lanes.extend(_SupportedLane(patch, lane.path, lane.weight * weight, owner) for lane in joined)
    return lanes + front, sorted(unresolved)


def _crown_angles(p):
    d = unit(p)
    return np.arctan2(d[..., 0], d[..., 2]), np.arcsin(np.clip(d[..., 1], -1., 1.))


def _crown_directions(meridian, latitude):
    c = np.cos(latitude)
    return np.stack((c * np.sin(meridian), np.sin(latitude), c * np.cos(meridian)), axis=-1)


def _crown_sample(canopy, meridian, latitude):
    d = _crown_directions(meridian, latitude)
    theta, phi, _ = spherical(d)
    return d, theta, phi, *canopy.surface.sample(theta, phi)


def _tie_flow(meridian, latitude, tie_meridian, tie_latitude):
    """Characteristics of a lateral flow with a bounded sink at the tie."""
    s = np.minimum(latitude * np.sign(tie_latitude) / (abs(tie_latitude) + .063), .995)
    return tie_meridian + (meridian - tie_meridian) * (1. - s)**1.38


def _fringe_flow(meridian):
    # The label of a strand is its latitude divided by this positive scale.
    # Labels stay ordered between patch boundaries; the fan never folds back.
    return .19 + .81 * quintic((meridian - .35) / 1.12)


def _anterior_lane(lane, canopy, tier):
    p = lane.path
    a, b = _crown_angles(p)
    if lane.attachment is not None or np.median(p[:, 0]) < .105 or canopy.accent(p):
        return p, False
    # A lower floating fragment still uses the shared finish, but cannot
    # invent an unsupported guide back across a visible face aperture.
    if a[0] > 1.30 or p[0, 2] < .065:
        return p, True
    # Retain the actual curl and terminal splay after the guide leaves the
    # forehead. For long cheek locks that happens well before the free curl.
    reach = max(a[0] + .16, 1.48)
    through = np.flatnonzero((a > reach) & (p[:, 2] < .070))
    leave = int(through[0]) if len(through) else int(.74 * (len(p)-1))
    leave = min(leave, len(p)-3)
    if leave < 3 or a[leave] < a[0] + .15:
        return p, True
    join = min(.31, .50*(a[leave] - a[0]))
    insight = (a >= a[leave] - join) & (np.arange(len(a)) <= leave)
    label = np.median(b[insight] / _fringe_flow(a[insight]))
    # Begin under the adjacent part wing; side locks begin farther out
    # toward the temple, but share the same fan through the upper fringe.
    # A curved sub-crown start. Fringe starts in front of the part proper;
    # cheek lanes start farther round the temples and keep their free curls.
    launch = .52 + .29 * quintic((abs(label)-.14)/.64)
    start = min(launch, a[leave] - .24)
    if tier == _BODY or start < .32:
        return p, True
    meridian = np.linspace(start, a[leave], max(14, leave + 8))
    latitude = label * _fringe_flow(meridian)
    d, _, _, shell, support = _crown_sample(canopy, meridian, latitude)
    if support[0] < .77:
        return p, True
    # Retain the original guide depth on the forehead. During the upstream
    # extension use the crown survey, not a chord from part to lower bang.
    radius = np.linalg.norm(p, axis=-1)
    ascending = np.maximum.accumulate(a[:leave+1]) + 1e-7*np.arange(leave+1)
    measured = np.interp(meridian, ascending, radius[:leave+1])
    blend = quintic((meridian - max(start + .16, a[0] - .09)) / .43)
    blend = np.maximum(blend, 1. - quintic((support - .22)/.54))
    outer = shell - .014 + .031 * quintic((meridian - .54)/.47)
    r = outer + blend * (measured - outer)
    for _ in range(3):
        r[1:-1] = .50*r[1:-1] + .25*(r[:-2] + r[2:])
    r = np.maximum(r, np.where(support > .75, shell - .019, r))
    # Match the first derivative of the retained downstream curve across
    # the last segment of the shared field, not just its endpoint.
    q = r[:, None] * d
    fraction = quintic((meridian - a[leave] + join) / join)
    tangent = (p[leave+1] - p[leave-1]) / max(a[leave+1] - a[leave-1], .016)
    tangent = unit(tangent) * min(np.linalg.norm(tangent), .49)
    anchor = p[leave] + (meridian - a[leave])[:, None] * tangent
    q += fraction[:, None] * (anchor - q)
    path = np.vstack((q[:-1], p[leave:]))
    # Blend the intrinsic guide near the change of chart instead of keeping
    # its triangle-scale kinks as visible lateral wisps.
    transition = len(q) - 1
    for _ in range(5):
        mix = .30 * np.exp(-((np.arange(1, len(path)-1) - transition)/4.)**2)
        path[1:-1] += mix[:, None] * (path[:-2] + path[2:] - 2.*path[1:-1])
    return path, True


def _gathered_bank(lanes, knots, canopy, tiers):
    cache = {}
    body, normals, laterals, widths, combed = [], [], [], [], []
    for lane, tier in zip(lanes, tiers):
        patch = lane.patch
        if patch.component not in cache:
            cache[patch.component] = BVHTree.FromPolygons(patch.vertices.tolist(), patch.indices.tolist(), all_triangles=True)
        tree = cache[patch.component]
        path, anterior = _anterior_lane(lane, canopy, tier)
        p = _polyline_sample(path, knots)
        normal, lateral = _transport(p)
        hits = [tree.find_nearest(q) for q in p]
        measured = np.array([n[:] for _, n, _, _ in hits])
        margin = np.array([d for _, _, _, d in hits])
        tangent = unit(np.gradient(p, axis=0))
        align = np.sum(measured * normal, axis=1)
        # Align the transported frame without a sign flip when a guide turns
        # across the back of a ribbon or travels along its host prefix.
        desired = unit(measured - np.sum(measured * tangent, axis=1)[:, None] * tangent)
        desired *= np.where(align < 0., -1., 1.)[:, None]
        trust = (.20 if anterior else .60) * quintic((.038 - margin) / .033) * quintic((abs(align) - .20) / .56)
        normal = unit((1. - trust[:, None]) * normal + trust[:, None] * desired)
        lateral = unit(np.cross(tangent, normal))
        side = np.broadcast_to(np.asarray((-.014, .014)), (knots, 2)).copy()
        for x, sign in enumerate((-1., 1.)):
            for probe in (.008, .016, .026):
                clearance = _clearance_samples(tree, p + sign * probe * lateral)
                valid = (clearance < .0055 + .23 * probe) & (margin < .02)
                side[valid, x] = probe * sign
        if anterior:
            for _ in range(3):
                side[1:-1] = .52*side[1:-1] + .24*(side[:-2] + side[2:])
        body.append(p)
        normals.append(normal)
        laterals.append(lateral)
        widths.append(side)
        combed.append(anterior)
    return tuple(np.array(a) for a in (body, normals, laterals, widths, combed))


def _gathered_launch(body, analysis, rnd, knots, attachment, contacts):
    theta, phi, _ = spherical(body[:, 0])
    tangent = unit(body[:, 1] - body[:, 0])
    theta -= .018 + .048 * rnd[:, 0]
    phi += .070 * (rnd[:, 1] - .5)
    tail = attachment >= 0
    if tail.any():
        am, lat = _crown_angles(body[tail, 0])
        tm, tl = contacts[attachment[tail]].T
        side = np.sign(tl)
        upstream = lat - side * (.10 + .082*rnd[tail, 0])
        # Backtrack the measured tie characteristic rather than dropping in
        # along the scalp normal. Bound noisy starts at the contact boundary.
        core = _tie_flow(np.ones(len(am)), lat, np.zeros(len(am)), tl)
        label = tm + np.clip((am - tm) / np.maximum(core, .17), -1.36, 1.36)
        start = _tie_flow(label, upstream, tm, tl)
        start += .045*(rnd[tail, 1] - .5)
        v = _crown_directions(start, upstream)
        theta[tail], phi[tail], _ = spherical(v)
    uv = analysis.scalp.polar_uv(theta, phi)
    root = analysis.scalp.roots(uv)
    start = body[:, 0]
    radial = unit(root)
    step = start - root
    length = np.linalg.norm(step, axis=1)[:, None]
    a = root + .34 * length * unit(step + .38 * length * radial)
    b = start - .25 * length * tangent
    t = (np.arange(knots) / knots)[None, :, None]
    bridge = (1.-t)**3 * root[:, None] + 3.*t*(1.-t)**2 * a[:, None] + 3.*t**2*(1.-t) * b[:, None] + t**3 * start[:, None]
    if tail.any():
        # Tangential surface run followed by a smooth lift into the proximal
        # tail. The endpoint derivative comes from the supported source lane.
        m0, l0 = _crown_angles(root[tail])
        m1, l1 = _crown_angles(body[tail, 0])
        k = np.arange(knots)[None, :] / knots
        near_lat = l0[:, None] + (l1-l0)[:, None] * k
        vote = _tie_flow(label[:, None], near_lat, tm[:, None], tl[:, None])
        m = vote + (m0 - vote[:, 0])[:, None] * (1. - k)
        m += (m1 - _tie_flow(label, l1, tm, tl))[:, None] * k
        vec, theta, phi, shell, confidence = _crown_sample(analysis.cranial_canopy, m, near_lat)
        r0 = np.linalg.norm(root[tail], axis=1)
        r1 = np.linalg.norm(body[tail, 0], axis=1)
        surface = shell - shell[:, :1]
        surface *= quintic((confidence - .42)/.38)
        arc = r0[:, None] + surface + quintic(k) * (r1[:, None] - r0[:, None] - surface[:, -1:])
        # In the last span, follow the initial tangent of the measured tail.
        # Starting on the UV shell lets the first span carry real lateral run.
        surf = arc[..., None] * vec
        blend = quintic((k - .46) / .54)[..., None]
        bridge[tail] = surf + blend * (bridge[tail] - surf)
        bridge[tail, 0] = root[tail]
    return np.concatenate((bridge, body), axis=1), uv


def _gathered_cap(analysis, random, points, depth, config, lining, contacts):
    canopy = analysis.cranial_canopy
    t = np.linspace(0., 1., points)[None, :]
    side = np.where(random[:, 2] < .5, -1., 1.)
    tie_m, tie_lat = contacts[(side > 0.).astype(np.intp)].T
    front = canopy.limits(np.array([0.]))[0][0]
    swept = (random[:, 8] < .68) & ~lining

    # One family of characteristics spans the part, temple and under-ear
    # region. Stagger roots across the whole cross-section, not two bands.
    shoulder_seed = random[:, 9]**1.75
    b0 = side * (.003 + .058 * random[:, 1]**2 + 1.47 * shoulder_seed)
    fore = min(1.95, 1.28 * front)
    near_part = 1. - quintic(shoulder_seed / .54)
    m0 = tie_m + (fore - tie_m) * random[:, 3]**(.86 + .32*near_part)
    m0 -= .32 * near_part * (1. - random[:, 3])
    m1 = tie_m + .135 * (2.*random[:, 0] - 1.)
    b1 = tie_lat + side * (.013 + .105 * (random[:, 5] - .40))
    origin = _crown_directions(m0, b0)
    contact = _crown_directions(m1, b1)
    angle = np.arccos(np.clip(np.sum(origin * contact, axis=1), -.99999, .99999))[:, None]

    # The descending rear chart has neither left/right ownership nor a
    # crossover penalty. Adjacent locks interleave across the centerline.
    back = (random[:, 6] < .80) | lining
    lane = np.where(back, np.pi + 2.87*(random[:, 0]-.5), 3.92*(random[:, 0]-.5))
    hem, _ = canopy.limits(lane)
    end = hem * (.86 + .12 * random[:, 7]**.74) + .031 * np.sin(13.*lane + .54)
    start = np.where(back, .33 + .34*random[:, 1], .26 + .32*random[:, 1])
    end = np.maximum(end, start + .19)

    def directions(progress):
        theta = start[:, None] + (end-start)[:, None] * progress
        rib = (11.*lane[:, None] + 1.38*progress)
        phi = lane[:, None] + .056 * np.sin(rib) * np.sin(np.pi*progress)**2
        phi += .045 * np.sin(3.5*lane[:, None] + 2.6*progress) * np.sin(np.pi*progress)
        lateral = quintic((abs(np.sin(lane)) - .52) / .42)
        phi -= .15 * np.sign(np.sin(lane))[:, None] * lateral[:, None] * quintic(progress)
        free = polar_vectors(theta, phi)
        comb = (np.sin((1. - progress) * angle)[..., None] * origin[:, None] +
                np.sin(progress * angle)[..., None] * contact[:, None]) / np.sin(angle)[..., None]
        return np.where(swept[:, None, None], comb, free)

    d = directions(t)
    theta, phi, _ = spherical(d)
    r, confidence = canopy.surface.sample(theta, phi)
    if np.any(confidence < .37):
        # Trim an unsupported free end, never run a whole span along a
        # clamped angular rim. The upper chart is surveyed independently.
        valid = confidence >= .37
        first = np.argmax(valid, axis=1)
        if not valid.any(axis=1).all():
            raise ValueError('A gathered crown lane has no source support')
        last = np.where((~valid) & (np.arange(points) > first[:, None]), np.arange(points), points).min(axis=1) - 1
        a, b = first[:, None] / (points-1), last[:, None] / (points-1)
        d = directions(a + (b-a)*t)
        theta, phi, _ = spherical(d)
        r, _ = canopy.surface.sample(theta, phi)

    rib = np.where(swept, m0, lane)[:, None]
    ridges = .0043 * np.sin(12.*rib + 1.62*t)**2 + .0018 * np.cos(17.*rib - 1.3*t)
    loft = .007 + .036 * (depth[:, None] - .42) + ridges
    # Roll a continuous outer panel over the occiput. The swept covers lie
    # on top at the shoulders, not in place of the descending side fibers.
    occiput = quintic((-d[..., 0]-.40)/.41)
    free_weight = (~swept & ~lining)[:, None]
    curtain = occiput * free_weight * quintic((theta-.48)/.57) * (1.-.62*quintic((theta-2.22)/.49))
    loft += (.006 + .010*np.exp(-(d[..., 1]/.33)**2)) * curtain
    shoulder = quintic((abs(d[..., 1])-.23)/.39)
    loft += swept[:, None] * (.003 + .018*shoulder) * (1. - .54 * occiput)
    forehead = quintic((d[..., 0]-.49)/.36) * quintic((.77-abs(d[..., 1]))/.54)
    loft -= .025 * forehead
    roof = quintic((d[..., 2] - .58) / .25)
    loft += roof * (-(.0035 + .012 * (1. - np.minimum(depth, 1.)))[:, None] - loft)
    r += config.volume_loft * loft
    if lining.any():
        r[lining] -= (loft[lining]*config.volume_loft + config.scalp_inset_ratio + .033 +
                      .019*random[lining, 5:6])
    uv = analysis.scalp.polar_uv(theta[:, 0], phi[:, 0])
    root = analysis.scalp.roots(uv)
    arc = np.cumsum(np.linalg.norm(np.diff(d, axis=1, prepend=d[:, :1]), axis=-1), axis=1)
    emerge = quintic(arc / np.where(swept[:, None], .078 + .105*random[:, 7:8], .18 + .10*random[:, 7:8]))
    r += (np.linalg.norm(root, axis=1) - r[:, 0])[:, None] * (1.-emerge)
    path = r[..., None] * d
    path[:, 0] = root
    _style_relief(path, analysis.crown_relief, _BODY, accent=lining, strength=.88)
    return path, uv, unit(np.cross(unit(path), np.gradient(path, axis=1))), swept


def _synthesize_gathered(analysis, config):
    count, knots = config.strand_count, config.points_per_strand
    if not 0. <= config.cranial_share <= .65:
        raise ValueError("Cranial canopy share must be between zero and 65 percent")
    bridge = max(3, min(5, knots // 6))
    scale = analysis.frame.scale_to_canon
    rng = np.random.default_rng(config.seed)
    lanes, unresolved = _gathered_lanes(analysis, rng)
    canopy = analysis.cranial_canopy
    accents = np.array([canopy.accent(lane.path) for lane in lanes])
    owner = np.array([lane.attachment if lane.attachment is not None else -1 for lane in lanes])
    guides = np.stack([_polyline_sample(lane.path, 20) for lane in lanes])
    tiers = _foreground_tier(guides, analysis.crown_relief, accents | (owner >= 0))
    paths, normals, laterals, widths, combed = _gathered_bank(lanes, knots - bridge, canopy, tiers)
    weights = np.array([lane.weight for lane in lanes])
    source = np.array([lane.patch.component for lane in lanes], dtype=np.int32)
    contacts = np.zeros((max(owner)+1, 2))
    for tie in analysis.gathered_crown.attachments:
        contacts[tie.component] = _crown_angles(tie.contact)
    halo = config.halo_layer_fraction
    budgets = _allocate(count, (*((1. - halo) * np.array((.28, .36, .26)) / .90), halo))
    layer = np.repeat(np.arange(4, dtype=np.int32), budgets)
    # Reserve the requested support quota in addition to a measured cap share.
    area = sum(p.area for p in analysis.patches if p.component in analysis.gathered_crown.components)
    share = area / (area + weights.sum())
    cap_share = config.cranial_share + (1. - config.cranial_share) * share
    flags = np.concatenate([np.arange(n) < round(n * cap_share) for n in budgets])
    rnd = rng.random((count, 11))
    choice = rng.choice(len(lanes), count, p=weights / weights.sum())
    component = np.where(flags, CANOPY_COMPONENT, source[choice])
    tier = np.where(flags, _BODY, tiers[choice]).astype(np.int32)
    feather = rnd[:, 5] < config.tip_feather_fraction
    lo, hi = np.asarray([row[1:3] for row in _LAYERS])[layer].T
    depth = lo + (hi - lo) * rnd[:, 4]
    points = np.empty((count, knots, 3), np.float32)
    uv = np.empty((count, 2), np.float32)
    radius = np.empty((count, knots), np.float32)
    clump, spread = np.empty_like(points), np.empty_like(points)
    allowance, ombre = np.empty_like(radius), np.empty_like(radius)
    flyaway = np.empty_like(radius)
    t = np.linspace(0., 1., knots)[None, :]
    u = np.linspace(0., 1., knots - bridge)[None, :]
    for start in range(0, count, _BATCH):
        sl = slice(start, start + _BATCH)
        cap, ids, r = flags[sl], choice[sl], rnd[sl]
        body = paths[ids].copy()
        normal = normals[ids]
        lateral = laterals[ids]
        wide = widths[ids]
        tail = owner[ids] >= 0
        polished = combed[ids] & ~cap
        side = (2. * r[:, 6:7] - 1.) * np.where(r[:, 6:7] < .5, -wide[..., 0], wide[..., 1])
        emerge = quintic(u / .18)
        taper = 1. - .70 * quintic((u - .78) / .22)
        wave = 6.2831853 * r[:, 7:8] + (6. + 4.*r[:, 8:9]) * u
        drift = (.0010 + .0024 * r[:, 9:10]) * config.wander_strength * emerge
        drift *= np.where(polished[:, None], .20, 1.)
        cross = side * taper + drift * np.sin(wave)
        cross *= 1. - .34 * polished[:, None] * (1. - quintic((u-.28)/.37))
        thickness = np.clip(.39 * (wide[..., 1] - wide[..., 0]), .009, .022)
        thickness *= np.where(tail[:, None], 1.32, .85)
        thickness *= 1. - .32 * polished[:, None] * (1. - quintic((u-.25)/.46))
        underside = (2. * r[:, 4:5] - 1.) * thickness * config.volume_loft * taper
        loose = (layer[sl] == 3)[:, None] * (.002 + .010*r[:, 10:11]**4)
        loose *= np.where(polished[:, None], .10, 1.)
        underside += (drift * np.cos(wave) + loose*np.sin(np.pi*u)**2)
        body += emerge[..., None] * (cross[..., None] * lateral + underside[..., None] * normal)
        # Feather before the bend at the very end, with enough full-length
        # fibers left to preserve the source's returned, curled tips.
        pull = (.014 + .045 * r[:, 5:6]) * (~feather[sl, None]) * u**6
        tloc = (u - pull) * (body.shape[1] - 1)
        j = np.minimum(tloc.astype(np.intp), body.shape[1] - 2)
        row = np.arange(len(body))[:, None]
        body = body[row, j] + (tloc - j)[..., None] * (body[row, j+1] - body[row, j])
        pts, root_uv = _gathered_launch(body, analysis, r, bridge, owner[ids], contacts)
        _style_relief(pts, analysis.crown_relief, tier[sl], accent=accents[ids] | tail | cap, bridge=bridge-2)
        side_frame = np.concatenate((np.repeat(lateral[:, :1], bridge, axis=1), lateral), axis=1)
        lining = cap & (r[:, 10] < .20) & (analysis.head is None)
        swept = np.zeros(len(cap), bool)
        if cap.any():
            pts[cap], root_uv[cap], side_frame[cap], swept[cap] = _gathered_cap(
                analysis, r[cap], knots, depth[sl][cap], config, lining[cap], contacts[[a.component for a in analysis.gathered_crown.attachments]])
        # Use the actual UV chart as the cranial clearance reference; the
        # longer drape route's extrapolated neck is not a support here.
        theta, phi, rr = spherical(pts)
        rim = analysis.cranial_canopy.limits(phi)[1]
        near = (theta <= rim) & (rr < .45) & ~lining[:, None]
        near[:, 0] = False
        if near.any():
            snap = analysis.scalp.polar_uv(theta[near], phi[near])
            floor = np.linalg.norm(analysis.scalp.roots(snap), axis=1)
            pts[near] *= np.maximum(rr[near], floor + .0015)[:, None] / np.maximum(rr[near, None], 1e-9)
        gap = np.broadcast_to((.001 + .014 * quintic(t / .32)) * (1. - .44 * quintic((t-.74)/.26)), pts.shape[:2]).copy()
        gap *= np.where(polished[:, None], .62, 1.)
        gap[:, 0] = 0.
        if analysis.head is not None:
            _, safe, clear = _route(pts, analysis, config.head_clearance_mm * .001)
            if not clear.all():
                raise ValueError("The fitted head obstructs supported gathered lanes")
            gap = np.minimum(gap, safe)
        if not _accessory_clearance(pts, gap, analysis).all():
            raise ValueError("A supported gathered lane intersects separated headwear")
        profile = .60 + .40 * (1. - quintic(t / .21)) - .58 * quintic((t - .50) / .50)
        base = config.root_radius_mm * profile + config.tip_radius_mm * quintic((t - .51) / .49)
        base = base * _cascade_radius_scale(scale, config.auto_scale_radius, pts[..., 2])
        base *= (.75 + .48 * r[:, 2:3]) * np.asarray((1.13, 1.02, .88, .63))[layer[sl], None]
        # The UV seed is enclosed by the cap; visible roots gain radius along
        # the flow instead of lighting up as scattered short collar hairs.
        conceal = np.where(polished | (tail & ~cap), .83, np.where(swept, .33, 0.))[:, None]
        base *= 1. - conceal * (1. - quintic(t / .21))
        base[:, -1] = config.tip_radius_mm * _cascade_radius_scale(scale, config.auto_scale_radius) * .54
        points[sl], uv[sl], radius[sl] = pts * scale, root_uv, base
        pull = (2. * r[:, 6:7] - 1.) * np.where(polished[:, None], .0075, .005)
        clump[sl] = -side_frame * (pull * quintic(t / .25) * scale)[..., None]
        width = np.where(polished[:, None], .0049, .013)
        width = width * np.where(swept[:, None], .67 * (1. - .72 * quintic((t - .68)/.32)), 1.)
        spread[sl] = side_frame * (width * quintic(t / .30) * (1. - .72 * quintic((t - .80) / .20)) * scale)[..., None]
        gain = np.where(polished[:, None] | lining[:, None], .17, 1.)
        gain = gain * np.where(tail[:, None] & ~cap[:, None], .12 + .88 * quintic((t - .13)/.23), 1.)
        flyaway[sl] = gain * np.where(swept[:, None], .32 * (1. - .85*quintic((t-.55)/.45)), 1.)
        allowance[sl] = gap * scale
        ombre[sl] = t**1.48
    attachment = np.where(flags, -1, owner[choice]).astype(np.int32)
    routes = {str(a.component): int(np.count_nonzero(attachment == a.component))
              for a in analysis.gathered_crown.attachments}
    unresolved_area = sum(p.area for p in analysis.patches if p.component in unresolved)
    unresolved_fraction = unresolved_area / sum(p.area for p in analysis.patches)
    if unresolved_fraction > .025:
        raise ValueError(f"No supported flow for {unresolved_fraction:.1%} of the gathered hairstyle (shells {unresolved})")
    stats = dict(source_ribbons=len(lanes), spatial_ribbons=len(lanes), bridge_points=bridge,
                 layer_counts=dict(zip((row[0] for row in _LAYERS), budgets.tolist())), face_trimmed_strands=0,
                 unresolved_components=unresolved, unrouted_shell_area_fraction=unresolved_fraction,
                 cranial_parents=int(flags.sum()), gathered_parents=routes)
    flyaway *= _tier_finish(points / scale, tier, analysis.crown_relief, allowance, clump, spread, None)
    return StrandData(points, uv, radius, clump, allowance, layer, depth, feather, rng.random(count, dtype=np.float32),
                      rng.random(count, dtype=np.float32), component, ombre, stats, spread,
                      np.ones_like(radius), attachment_component=attachment, flyaway_gain=flyaway, foreground_tier=tier)


_UPDO_CAP, _UPDO_COIL, _UPDO_PLAIT, _UPDO_TEMPLE, _UPDO_LOCK = range(5)


def _updo_surface(canopy, directions):
    theta, phi, _ = spherical(directions)
    shell, _ = canopy.surface.sample(theta, phi)
    return directions * shell[..., None]


def _updo_root(analysis, directions):
    theta, phi, _ = spherical(directions)
    uv = analysis.scalp.polar_uv(theta, phi)
    return analysis.scalp.roots(uv), uv


def _direction_2d(angle):
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1)


def _bun_root_direction(updo, random):
    azimuth = 2.*np.pi*random[:, 0]
    radius = updo.seat.distance(azimuth) * (.90*np.sqrt(random[:, 1]))
    disk = updo.seat.center + radius[:, None]*_direction_2d(azimuth)
    return updo.canopy.hem_directions(disk)


def _cap_sweep(analysis, random, t, depth, config):
    canopy, seat = analysis.updo.canopy, analysis.updo.seat
    rim_lane = _direction_2d(2.*np.pi*random[:, 0]) - seat.center
    lane = np.arctan2(rim_lane[:, 1:2], rim_lane[:, :1])
    # Nested rings in the hem disk: the angular shear keeps positive lane
    # order at every radial level. Fringe locks and plaits layer over this
    # sweep; neither takes lanes out of the cap behind the temple.
    azimuth = lane + .27*np.sin(2.*lane)*np.sin(np.pi*t)**2
    heading = _direction_2d(azimuth)
    inner = np.maximum(seat.distance(azimuth), .018)
    outer = np.maximum(seat.hem_distance(heading), inner + .045)
    start = .993 - .16*random[:, 1:2]**4 - .08*random[:, 2:3]**8
    end = .67 + .28*random[:, 3:4]
    sweep = t*(.28 + .72*t)
    reach = inner + (1. - sweep)*(outer - inner)*start - sweep*inner*(1. - end)
    directions = canopy.hem_directions(seat.center + reach[..., None]*heading)
    points = _updo_surface(canopy, directions)
    lift = config.volume_loft * ((depth[:, None] - .50)*.038 + .003)
    grain = np.sin(13.*lane + 1.9*np.sin(5.*lane))
    lift = lift + .0045*grain*np.sin(np.pi*t)**2
    lift *= 1. - quintic((t - .87)/.13)
    points += lift[..., None]*directions
    theta, phi, _ = spherical(directions[:, 0])
    hem, rim = canopy.limits(phi)
    root_theta = np.minimum(.98*theta*rim/np.maximum(hem, 1e-6), rim - .025)
    roots, uv = _updo_root(analysis, polar_vectors(np.maximum(root_theta, .02), phi))
    emerge = quintic(t / (.126 + .046*random[:, 9:10]))
    points += (1. - emerge)[..., None]*(roots - points[:, 0])[:, None]
    points[:, 0] = roots
    binding = np.cross(np.gradient(points, axis=1), directions)
    return points, uv, unit(binding), np.ones(len(points), bool)


def _coil_paths(bun, random, t, depth, config):
    style = getattr(config, "bun_style", BUN_STYLE_DEFAULT)
    if style not in BUN_STYLE_VALUES:
        raise ValueError(f"Unknown bun style: {style}")
    across = 2.*random[:, 1:2] - 1.
    lift = .018 + .14*config.volume_loft*(depth[:, None] - .56)
    loose = np.zeros(len(random), bool)
    bundle = np.full(len(random), -1, np.int32)
    if style in {"TWISTED_CHIGNON", "MESSY_LOOP"}:
        # Two transverse charts, each with four broad ribbons. A ribbon wraps
        # through the crown, never toward its own pole; the other chart covers
        # its ends. Opposite height at the crossings gives alternating laps.
        group = (8*random[:, :1]).astype(np.intp)
        family, band = group//4, group % 4
        axis = .34 + .5*np.pi*family
        normal = np.stack((np.cos(axis), np.sin(axis), np.zeros_like(axis)), axis=-1)
        crown = np.array((0., 0., 1.))
        side = np.cross(normal, crown)
        middle = .49*(band - 1.5)
        lead = .82*band + .72*family + 1.3*random[:, 2:3] + .31*across
        turns = 1.07 + .12*random[:, 3:4]
        if style == "MESSY_LOOP":
            loose = random[:, 8] < config.tip_feather_fraction
            lead += 2.1*(random[:, 4:5] - .5)
            turns = .87 + .38*random[:, 3:4] + .13*loose[:, None]
        phase = lead + (2.*np.pi)*turns*t
        latitude = middle + .27*across + .14*np.sin(phase + 1.3*middle) + .06*np.sin(2.*phase - .84*band)
        relief = .064*(1. - across**2) + .072*(1. - 2.*family)*np.cos(phase) + .024*np.cos(2.*phase - band)
        if style == "MESSY_LOOP":
            latitude += .11*config.wander_strength*np.sin(1.6*phase + 3.*random[:, 5:6])*np.sin(np.pi*t)**2
            relief += loose[:, None]*(.12 + .19*random[:, 7:8])*np.sin(np.pi*t)**1.6
        ring = np.cos(phase)[..., None]*crown + np.sin(phase)[..., None]*side
        direction = np.cos(latitude)[..., None]*ring + np.sin(latitude)[..., None]*normal
    elif style in {"SMOOTH_COIL", "BRAIDED_BUN"}:
        band = (6*random[:, :1]).astype(np.intp)
        middle = (band - 2.5)/3.
        if style == "SMOOTH_COIL":
            phase = (2.*np.pi)*(.34*(band % 3) + .20*random[:, 2:3] + (1.10 + .09*random[:, 3:4])*t)
            latitude = 1.12*middle + .21*across + .60*(t - .5)
            relief = .046*(1. - across**2)
        else:
            phase = (2.*np.pi)*(.31*(band % 3) + (.98 + .05*random[:, 3:4])*t) + .13*(random[:, 4:5] - .5)
            bundle = (3*random[:, 2]).astype(np.int32)
            # The second harmonic alternates crossings above and below; a
            # round three-start helix would make rope. Resolve both harmonics
            # even at the lowest supported control-point count.
            cycles = min(4., (t.shape[1] - 1)/7.)
            weave = (2.*np.pi)*(cycles*t + bundle[:, None]/3.) + .61*band
            latitude = 1.05*middle + .37*(t - .5) + .18*np.sin(weave) + .086*across
            relief = .035*(1. - across**2) + .094*np.sin(2.*weave)
        x, y, z = np.moveaxis(polar_vectors(np.pi/2. - latitude, phase), -1, 0)
        tilt = .24*middle
        c, s = np.cos(tilt), np.sin(tilt)
        direction = np.stack((x, c*y - s*z, s*y + c*z), axis=-1)
    else:
        raise ValueError(f"Unknown bun style: {style}")

    enter, exit = quintic(t/.13), quintic((1. - t)/.13)
    radius = 1. + (lift + relief)*enter*exit - .16*(1. - enter) - .11*(1. - exit)
    points = bun.center + (radius[..., None]*direction*bun.radii) @ bun.axes.T
    outward = unit((direction/bun.radii) @ bun.axes.T)
    side = unit(np.cross(np.gradient(points, axis=1), outward))
    return points, side, outward, loose, bundle


def _interp_profile(values, t):
    domain = np.linspace(0., 1., len(values))
    if values.ndim == 1:
        return np.interp(t, domain, values)
    return np.stack([np.interp(t, domain, col) for col in values.T], axis=-1)


def _plait_paths(profile, random, t, depth, config, tassel):
    bundle = np.minimum(2, (3.*random[:, 0]).astype(np.int32))
    if tassel:
        # The tassel fans out into uneven, independently tapered tips.
        t = t - (.006 + .102*random[:, 1:2]**2.3)*quintic((t - .77)/.23)
    else:
        t = (.015*random[:, 1:2] + t*(.955 + .035*random[:, 2:3]))
    center = _interp_profile(profile.center, t)
    side = _interp_profile(profile.across, t)
    out = _interp_profile(profile.outward, t)
    width, height, phase, woven = (_interp_profile(f, t) for f in
                                    (profile.width, profile.depth, profile.phase, profile.woven))
    theta = phase + (2.*np.pi/3.)*bundle[:, None]
    # The second harmonic passes alternate crossings over and under. A
    # three-start helix would read as rope, not alternating chevrons.
    x = .51*width*np.sin(theta)*woven
    y = .49*height*np.sin(2.*theta)*woven
    wiggle = 2.*np.pi*random[:, 3:4] + .38*np.cos(theta)
    disk = np.sqrt(random[:, 4:5]) * (.74 + .30*depth[:, None])
    bulb = .98 - .085*np.cos(2.*theta)
    if tassel:
        loose = quintic((t - .83)/.17)
        end = 1. - .87*quintic((t - .85)/.15)
        bulb = (woven*bulb + .95*(1.-woven))*end
        x += (.006 + .023*random[:, 5:6])*loose*np.sin(wiggle)
        y += (.004 + .010*random[:, 6:7])*loose*np.cos(wiggle)
    hand = np.cos(wiggle)*disk
    loft = np.sin(wiggle)*disk*config.volume_loft
    axis = center + x[..., None]*side + y[..., None]*out
    tangent = unit(np.gradient(axis, axis=1))
    strand_side = unit(side - (side*tangent).sum(axis=-1, keepdims=True)*tangent)
    strand_out = unit(out - (out*tangent).sum(axis=-1, keepdims=True)*tangent -
                      (out*strand_side).sum(axis=-1, keepdims=True)*strand_side)
    points = axis + (.65*width*bulb*hand)[..., None]*strand_side
    points += (.53*height*bulb*loft)[..., None]*strand_out
    fineness = (.0003 + .0021*random[:, 10:11]**5)*config.wander_strength
    drift = fineness*np.sin(phase*.56 + 6.*random[:, 11:12])
    points += drift[..., None]*strand_side
    return points, strand_side, strand_out, bundle


def _updo_lock_ribbons(analysis):
    updo = analysis.updo
    braids = (updo.hanging, updo.temple)
    owned = {updo.bun.component, *(i for p in braids if p is not None for i in p.components)}
    lanes = []
    for patch in analysis.patches:
        # Component zero is the connected cranial shell. Its small retained
        # fragments are cap evidence, not independent locks; treating them as
        # free locks produces a blunt stubble ledge at the measured hem.
        if patch.component == 0 or patch.component in owned or not .0038 < patch.area < .35:
            continue
        lo, center, hi = np.quantile(patch.vertices, (.035, .50, .965), axis=0)
        if hi[0] < .19 or center[0] < .084 or hi[2] - lo[2] < .13:
            continue
        ribbon = recover_ribbon(patch)
        if ribbon is None or ribbon.width < .007:
            continue
        path = ribbon.sections[:, len(_ACROSS)//2, 1]
        blocked = False
        for profile in braids:
            if profile is None:
                continue
            delta = path[:, None] - profile.center
            distance = np.linalg.norm(delta, axis=-1)
            if ((distance < 1.04*profile.width[None]).any(axis=1)).mean() > .23:
                blocked = True
                break
        if not blocked:
            lanes.append(ribbon)
    return lanes


def _updo_lock_paths(ribbon, random, t, depth, config):
    end = .70 + .303*random[:, 0:1]**1.1
    lane = .04 + .92*random[:, 1:2]
    lanes = int(np.clip(ribbon.width/.012, 2, 9))
    packet = .045*np.sin(2.*np.pi*lanes*lane)
    u = lane + (packet + .10*(lane - .5))*np.sin(np.pi*t)**2
    u += .056*np.sin(2.*np.pi*t + 6.*random[:, 2:3])*np.sin(np.pi*t)
    inner, outer, normal, side = ribbon.sample(t*end, np.broadcast_to(u, (len(random), t.shape[1])))
    section = outer - inner
    inset = np.minimum(np.linalg.norm(section, axis=-1), .048) * (1. - depth[:, None])*.81
    body = outer - config.volume_loft*inset[..., None]*unit(section)
    lift = (depth[:, None] - .40)*.009 + .022*packet*np.sin(np.pi*t)
    drift = (.0025 + .0095*random[:, 4:5]**6)*config.wander_strength
    drift = drift*np.sin(5.*t + 6.*random[:, 3:4])*t**1.4
    body += lift[..., None]*normal + drift[..., None]*side
    flared = quintic((t - .64)/.36)
    body += (.007 + .016*random[:, 4:5]**4)[..., None] * (lane - .5)[..., None] * flared[..., None]*side
    return body, side, normal


def _updo_surface_bridge(body, outward, analysis, roots, bridge, *, depth):
    """Use a buried, tangent-matched spline before joining a canopy lock."""
    join = body[:, 2]
    tangent = unit(body[:, 3] - join)
    normal = outward[:, 0]
    theta, phi, join_radius = spherical(join)
    shell, _ = analysis.updo.canopy.surface.sample(theta, phi)
    tuck = np.clip(.30*np.maximum(shell - join_radius, 0.) + .006*(1. - np.minimum(depth, 1.)), .006, .035)
    hidden = .50*(roots + join) - tuck[:, None]*normal
    c1 = roots + .72*(hidden - roots)
    handle = np.minimum(.35*np.linalg.norm(join - roots, axis=1), .045)
    c2 = join - handle[:, None]*tangent
    u = np.linspace(0., 1., 4 * bridge, endpoint=False)[None, :, None]
    s = 1. - u
    route = (s**3*roots[:, None] + 3.*s*s*u*c1[:, None] +
             3.*s*u*u*c2[:, None] + u**3*join[:, None])
    route[:, 0] = roots
    return _splice_launch(route, body, roots, bridge)


def _bind_updo(body, outward, roots, bridge, *, inside=None, analysis=None, depth=None):
    """Let canopy-launched locks follow the measured shell into their tangent."""
    if inside is None and analysis is not None:
        return _updo_surface_bridge(body, outward, analysis, roots, bridge, depth=depth)
    tip = body[:, 0]
    tangent = unit(body[:, 1] - tip)
    normal = outward[:, 0]
    lead = tip - .020*tangent - .013*normal
    hide = .50*(lead + roots) - .025*normal if inside is None else inside
    control = np.stack((roots, hide, lead, tip), axis=1)
    # A short cubic handles both cap-bound loose locks and buried bun roots.
    t = np.linspace(0., 1., bridge, endpoint=False)
    s = 1. - t
    weight = np.array((s**3, 3*s*s*t, 3*s*t*t, t**3)).T
    return np.concatenate((weight @ control, body), axis=1)


def _synthesize_updo(analysis, config):
    count, knots = config.strand_count, config.points_per_strand
    scale, updo = analysis.frame.scale_to_canon, analysis.updo
    rng = np.random.default_rng(config.seed)
    ribbons = _updo_lock_ribbons(analysis)
    categories = [_UPDO_CAP, _UPDO_COIL]
    weights = [max(.30, config.cranial_share + .13), .202]
    if updo.hanging is not None:
        categories.append(_UPDO_PLAIT)
        weights.append(.21)
    if updo.temple is not None:
        categories.append(_UPDO_TEMPLE)
        weights.append(.103)
    if ribbons:
        categories += [_UPDO_LOCK]*len(ribbons)
        local = np.array([r.weight for r in ribbons])
        weights += (.245*local/local.sum()).tolist()
    batches = _allocate(count, weights)
    budgets = _allocate(count, (*((1. - config.halo_layer_fraction)*np.array((.26, .38, .26))/.90),
                                config.halo_layer_fraction))
    layer = rng.permutation(np.repeat(np.arange(4, dtype=np.int32), budgets))
    lo, hi = np.asarray([row[1:3] for row in _LAYERS])[layer].T
    random = rng.random((count, 13))
    depth = (lo + (hi-lo)*random[:, -1]).astype(np.float32)
    points = np.empty((count, knots, 3), np.float32)
    uv = np.empty((count, 2), np.float32)
    radius = np.empty((count, knots), np.float32)
    clump = np.zeros_like(points)
    spread = np.zeros_like(points)
    allowance, ombre = np.empty_like(radius), np.empty_like(radius)
    finish, flyaway = np.ones_like(radius), np.empty_like(radius)
    owners = np.empty(count, np.int32)
    region = np.repeat(np.asarray(categories, np.int32), batches)
    tier = np.zeros(count, np.int32)
    bundle_ids = np.full(count, -1, np.int32)
    feather = random[:, 10] < config.tip_feather_fraction
    bridge = max(3, min(5, knots//6))
    t = np.linspace(0., 1., knots)[None]
    u = np.linspace(0., 1., knots - bridge)[None]
    cursor, lock = 0, 0
    for kind, budget in zip(categories, batches):
        ribbon = ribbons[lock] if kind == _UPDO_LOCK else None
        lock += int(kind == _UPDO_LOCK)
        for start in range(cursor, cursor+budget, _BATCH):
            sl = slice(start, min(start+_BATCH, cursor+budget))
            r, d = random[sl], depth[sl]
            if kind == _UPDO_CAP:
                path, root_uv, across, loose = _cap_sweep(analysis, r, t, d, config)
                component = CANOPY_COMPONENT
                width, lift = .0028, .36
                gain = .33*(1. - .89*quintic((t - .52)/.48))
                taper = (.063 + .937*quintic(t/.18))*(1. - .98*quintic((t - .76)/.24))
            else:
                if kind == _UPDO_COIL:
                    body, side, normal, loose, bundle_ids[sl] = _coil_paths(updo.bun, r, u, d, config)
                    feather[sl] = loose
                    direction = _bun_root_direction(updo, r[:, 6:8])
                    inside = .62*updo.bun.center + .38*body[:, 0]
                    component = updo.bun.component
                    width, lift = .0027, .23
                    gain = np.where(loose[:, None], .72, .22)
                    taper = (1. - .29*loose[:, None]) * (1. - .97*quintic((t - .79)/.21))
                elif kind in {_UPDO_PLAIT, _UPDO_TEMPLE}:
                    hanging = kind == _UPDO_PLAIT
                    profile = updo.hanging if hanging else updo.temple
                    body, side, normal, bundle_ids[sl] = _plait_paths(profile, r, u, d, config, hanging)
                    direction = (_bun_root_direction(updo, r[:, 6:8]) if hanging else
                                 unit(profile.center[0] + .12*(r[:, 6:9] - .5)))
                    inside = .55*updo.bun.center + .45*body[:, 0] if hanging else None
                    component = profile.components[0]
                    width, lift = (.0027, .26) if hanging else (.0022, .20)
                    gain = .12 + (.50*quintic((t - .75)/.25) if hanging else 0.)
                    taper = 1. - .99*quintic((t - (.72 if hanging else .82))/(.28 if hanging else .18))
                    loose = feather[sl]
                else:
                    body, side, normal = _updo_lock_paths(ribbon, r, u, d, config)
                    direction = unit(body[:, 0] + np.column_stack((-.044*np.ones(len(r)), .021*(r[:, 6] - .5),
                                                                    .079 + .021*r[:, 7])))
                    inside = None
                    component = ribbon.component
                    width, lift = .0037, .85
                    taper, gain = (1. - t**2.6)**1.4, .61
                    tier[sl] = _foreground_tier(body, analysis.crown_relief)
                    loose = feather[sl]
                roots, root_uv = _updo_root(analysis, direction)
                path = _bind_updo(body, normal, roots, bridge, inside=inside, analysis=analysis, depth=d)
                across = np.concatenate((np.zeros((len(r), bridge, 3)), side), axis=1)
            if analysis.head is not None:
                body_clear = np.ascontiguousarray(path[:, 1:])
                analysis.head.keep_outside(body_clear, config.head_clearance_mm*.001)
                path[:, 1:] = body_clear
            points[sl] = path * scale
            uv[sl], owners[sl] = root_uv, component
            edge = quintic(t/.17)
            spread[sl] = (width*scale*edge)[..., None]*across
            allowance[sl] = scale*width*edge*(.96 + .24*lift*loose[:, None])
            flyaway[sl] = gain
            rad_unit = .001*(scale if config.auto_scale_radius else 1.)
            large = config.root_radius_mm * (.76 + .35*r[:, 11:12]) * np.where(layer[sl, None] == 3, .73, 1.)
            small = config.tip_radius_mm*(.82 + .35*r[:, 12:13])
            radius[sl] = rad_unit*(small + (large-small)*taper)
            if kind != _UPDO_CAP:
                radius[sl, :bridge] *= .16 + .84*quintic(t[:, :bridge]/(bridge/(knots-1)))
            top = updo.bun.center[2] + float(updo.bun.radii.max())
            low = (analysis.stats["source_bbox_world"][0][2] - analysis.frame.origin_world[2])/scale
            ombre[sl] = np.clip(.87*(top - path[..., 2])/(top - low) + .13*t, 0., 1.)
        cursor += budget
    totals = np.bincount(region, minlength=5).tolist()
    stats = dict(source_ribbons=len(categories), spatial_ribbons=len(categories), bridge_points=bridge,
                 layer_counts=dict(zip((row[0] for row in _LAYERS), budgets.tolist())), face_trimmed_strands=0,
                 cranial_parents=totals[_UPDO_CAP], bun_style=config.bun_style, updo_parent_counts=dict(zip(
                     ("cranial", "coil", "hanging_plait", "temple_plait", "free_locks"), totals)),
                 unresolved_components=[])
    return StrandData(points, uv, radius, clump, allowance, layer, depth, feather, rng.random(count, dtype=np.float32),
                      rng.random(count, dtype=np.float32), owners, ombre, stats, spread, finish,
                      flyaway_gain=flyaway, foreground_tier=tier, updo_region=region, braid_bundle=bundle_ids)


def _arc_sample(path, n):
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    u = np.linspace(0., distance[-1], n)
    return np.column_stack([np.interp(u, distance, xyz) for xyz in path.T])


def _coherent_locks(guides):
    """Combine samples of the same lock without joining opposite flows."""
    shapes = np.stack([_arc_sample(g.path, 9) for g in guides])
    tangents = unit(shapes[:, 2:] - shapes[:, :-2])
    tree = KDTree(len(shapes))
    for i, shape in enumerate(shapes):
        tree.insert(shape[4], i)
    tree.balance()
    used = np.zeros(len(shapes), bool)
    locks = []
    for i in np.argsort([-g.weight for g in guides], kind="stable"):
        if used[i]:
            continue
        guide = guides[i]
        candidates = sorted(j for _, j, _ in tree.find_range(shapes[i, 4], .090)
                            if not used[j] and guides[j].component == guide.component)
        difference = np.linalg.norm(shapes[candidates] - shapes[i], axis=-1)
        alignment = (tangents[candidates] * tangents[i]).sum(axis=-1)
        near = ((difference.max(axis=1) < .106) & (difference.mean(axis=1) < .052) &
                (alignment.mean(axis=1) > .80) & (alignment.min(axis=1) > .13))
        matches = np.asarray(candidates)[near]
        used[matches] = True
        locks.append(replace(guide, weight=sum(guides[j].weight for j in matches)))
    return locks


def _route_samples(points):
    step = np.diff(points, axis=-2)
    return points[..., :-1, None, :] + np.array((0., .25, .5, .75, 1.))[..., None] * step[..., None, :]


def _solid_gap(analysis, points):
    gap = analysis.bed.gap(points)
    if analysis.head is not None:
        gap = np.minimum(gap, analysis.head.gap(points))
    return gap


def _fair_connected_rows(values, spacings, strength=.55):
    """Arc-indexed tension; smaller stencils near the fixed endpoints."""
    out = values.copy()
    row = np.arange(1, len(out) - 1)
    for spacing in spacings:
        k = np.minimum(spacing, np.minimum(row, len(out) - 1 - row))
        out[row] += strength*(.5*(out[row - k] + out[row + k]) - out[row])
    return out


def _safe_fair_connected(points, spacings, strength, tree, max_shift):
    """Smooth tessellation kinks without pulling curved locks or J-hooks off the mesh."""
    fair = _fair_connected_rows(points, spacings, strength)
    delta = fair - points
    shift = np.linalg.norm(delta, axis=1)
    cap = np.asarray(max_shift, dtype=np.float64)
    delta *= np.minimum(1., cap / np.maximum(shift, 1e-8))[:, None]
    proposal = points + delta
    orig_gap = _clearance_samples(tree, points)
    new_gap = _clearance_samples(tree, proposal)
    allowed = np.maximum(orig_gap + .006, .022)
    excess = new_gap > allowed
    if excess.any():
        # Halve displacement on over-straightened bends (e.g. distal J-hooks).
        scale = np.where(excess, np.clip((allowed - orig_gap) / np.maximum(new_gap - orig_gap, 1e-6), 0., .5), 1.)
        proposal = points + delta * scale[:, None]
        still = _clearance_samples(tree, proposal) > allowed
        if still.any():
            proposal[still] = points[still]
    proposal[0] = points[0]
    proposal[-1] = points[-1]
    return proposal


def _curvature_arc_sample(path, n):
    """Blend arc-length and curvature sampling so long curved J-hooks keep smooth tips."""
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.r_[0., np.cumsum(steps)]
    total = float(s[-1])
    if total <= 1.15 or len(path) < 6:
        return _arc_sample(path, n)
    dirs = unit(np.diff(path, axis=0))
    bend = np.r_[0., np.linalg.norm(np.diff(dirs, axis=0), axis=1), 0.]
    metric = s + .016 * np.r_[0., np.cumsum(.5 * (bend[1:] + bend[:-1]))]
    knots = np.interp(np.linspace(0., metric[-1], n), metric, s)
    return np.column_stack([np.interp(knots, s, col) for col in path.T])


def _connected_lock(guide, analysis, config, *, plait=False):
    """Trace to a local scalp port and admit only a supported, smooth route."""
    scalp, tree = analysis.scalp, analysis.hair_tree
    margin = config.head_clearance_mm * .001
    n = config.points_per_strand
    dense = _arc_sample(guide.path, max(80, 3*n))
    theta, phi, radius = spherical(dense)
    crown = analysis.cranial_canopy
    rim = polar_limit(phi) if crown is None else crown.limits(phi)[1]
    # A detached lock can join at actual contact, but cannot start off the
    # scalp rim and be pulled to an unrelated chart cell.
    test = np.flatnonzero((theta < rim + .15) & (np.arange(len(theta)) < len(theta)*.34))
    if not len(test):
        return None
    start_theta = np.maximum(theta[test] - .024, .004)
    uv = scalp.polar_uv(start_theta, phi[test])
    roots = scalp.roots(uv)
    distance = np.linalg.norm(roots - dense[test], axis=1)
    possible = np.flatnonzero(distance < .130)
    if not len(possible):
        return None
    pick = possible[np.argmin(distance[possible] + .0028 * test[possible])]
    start, root, root_uv = test[pick], roots[pick], uv[pick]
    body = dense[start:].copy()
    body_len = float(np.linalg.norm(np.diff(body, axis=0), axis=1).sum())
    chord_len = float(np.linalg.norm(body[-1] - body[0]))
    if not plait and not guide.attached:
        # Reject short choppy mid-forehead stubs on the fused primary sheet where
        # the continuous combed canopy and full-length bangs already flow smoothly.
        if (guide.component == 0 and crown is not None and body_len < .085 and
                body[-1, 2] > crown.crest_height - .14 and body[-1, 0] > .08):
            return None
        # Reject tight U-turn hairball loops on the upper head that double back
        # onto themselves instead of flowing root-to-tip.
        if body_len < .32 and chord_len < .38 * body_len and body[-1, 2] > .12:
            return None
    _keep_outside(body, analysis, margin + .003)
    anterior_lock = (not plait) and (float(np.median(body[:, 0])) > .14) and (float(np.median(body[:, 2])) > -.22)
    spacing = (1,)*5 if plait else (2, 4, 6, 4, 2) if anterior_lock else (2, 4, 4, 2)
    distal_mask = (np.linalg.norm(body, axis=1) > .56) | (body[:, 2] < -.30)
    body_cap = np.where(distal_mask, .011, .020 if anterior_lock else .016)
    body = _safe_fair_connected(body, spacing, .34 if plait else .52 if anterior_lock else .46, tree, body_cap)
    chord = body[0] - root
    length = np.linalg.norm(chord)
    if length > .132:
        return None
    look = min(4 if plait else 9, len(body)-1)
    outgoing = unit(body[look] - body[0])
    incoming = unit(.65 * unit(chord) + .35 * unit(root))
    t = np.linspace(0., 1., 13)[:-1, None]
    bridge = ((1. - t)**2 * (1. + 2.*t) * root + t*t * (3. - 2.*t) * body[0] +
              t*(1. - t)**2 * (.64*length*incoming) - t*t*(1. - t) * (.48*length*outgoing))
    path = np.concatenate((bridge, body))
    # The pinned root is immutable; only the departing fiber can be nudged.
    _keep_outside(path[1:], analysis, margin + .002)
    points = _curvature_arc_sample(path, n)
    # Smooth folds over arc length while strictly honoring mesh support on distal curls/hooks.
    fair_stencils = (1,)*4 if plait else (1, 2, 3, 2, 1)
    distal_pts = (np.linalg.norm(points, axis=1) > .56) | (points[:, 2] < -.30)
    limit = np.where(distal_pts, .010, .016 + .014*quintic((points[:, 0] - .12)/.18)*quintic((points[:, 2] + .24)/.26))
    points = _safe_fair_connected(points, fair_stencils, .26 if plait else .48 if anterior_lock else .42, tree, limit)
    step = np.diff(points, axis=0)
    if np.min(np.linalg.norm(step, axis=1)) < 1e-5:
        return None
    step_dot = (unit(step[1:]) * unit(step[:-1])).sum(axis=1)
    if np.min(step_dot) < (.15 if anterior_lock else -.15):
        return None
    if anterior_lock and float(np.arccos(np.clip(step_dot, -1., 1.)).sum()) > 3.05 and points[-1, 2] > .10:
        return None
    samples = _route_samples(points).reshape(-1, 3)
    distances = _clearance_samples(tree, samples)
    traveled = np.linalg.norm(samples - root, axis=1)
    # Root emergence is local; from there every span must stay near hair.
    collar = .048 + .056 * quintic((.105 - traveled) / .105)
    if np.any(distances > collar) or np.min(_solid_gap(analysis, samples.reshape(-1, 5, 3)[1:])) < -.0025:
        return None
    if analysis.accessory_tree is not None and not _accessory_clearance(points[None], np.zeros((1, n)), analysis)[0]:
        return None
    return points, root_uv, guide.component, guide.weight


def _connected_tie_anchors(analysis):
    """Geometrically detect bilateral twin-tail tie-ins and side-braid entries."""
    anchors = []
    plait_comps = set()
    for profile in analysis.side_plaits:
        anchor = profile.center[0].copy()
        side = 1. if anchor[1] >= 0. else -1.
        look = min(8, len(profile.center) - 1)
        entry_dir = unit(profile.center[look] - profile.center[0])
        comps = set(profile.components)
        plait_comps.update(comps)
        anchors.append(dict(side=side, anchor=anchor, entry_dir=entry_dir, components=comps, kind="BRAID"))

    # Detect gathered lateral hanging tails (e.g. twin-tails) from patch geometry.
    side_best = {}
    for patch in analysis.patches:
        if patch.component == 0 or patch.component in plait_comps or patch.area < .28:
            continue
        v = patch.vertices
        side = 1. if float(np.median(v[:, 1])) >= 0. else -1.
        sy = side * v[:, 1]
        if float(np.median(sy)) <= .24 or float(np.quantile(sy, .05)) <= .12:
            continue
        q90 = float(np.quantile(sy, .90))
        if q90 <= .43 or float(v[:, 2].min()) >= -.50:
            continue
        if side not in side_best or patch.area > side_best[side].area:
            side_best[side] = patch

    # Require bilateral symmetry or an unmistakable massive lateral tail.
    qualified = []
    if len(side_best) == 2:
        qualified = list(side_best.items())
    else:
        for side, patch in side_best.items():
            if patch.area > 1.5 and float(np.quantile(side * patch.vertices[:, 1], .90)) > .65:
                qualified.append((side, patch))

    for side, patch in qualified:
        v = patch.vertices
        z_hi = float(v[:, 2].max())
        upper = v[v[:, 2] >= max(z_hi - .24, -.28)]
        if len(upper) < 8:
            upper = v[v[:, 2] >= np.quantile(v[:, 2], .88)]
        sy_u = side * upper[:, 1]
        inward_cut = float(np.quantile(sy_u, .16))
        near = upper[sy_u <= inward_cut + .035]
        anchor = np.median(near, axis=0)
        # Measure downstream entry direction just below the tie-in neck.
        below = v[(v[:, 2] < anchor[2] - .05) & (v[:, 2] > anchor[2] - .36)]
        if len(below) >= 8:
            entry_dir = unit(np.median(below, axis=0) - anchor)
        else:
            entry_dir = unit(np.median(v, axis=0) - anchor)
        comps = {patch.component}
        # Include small satellite strands hugging the same hanging tail.
        tail_tree = BVHTree.FromPolygons(v.tolist(), patch.indices.tolist(), all_triangles=True)
        for other in analysis.patches:
            if other.component == 0 or other.component in comps or other.component in plait_comps:
                continue
            ov = other.vertices
            if float(np.median(side * ov[:, 1])) > .32 and float(ov[:, 2].max()) < anchor[2] + .10:
                sample = ov[::max(1, len(ov) // 16)]
                if float(np.min(_clearance_samples(tail_tree, sample))) < .055:
                    comps.add(other.component)
        anchors.append(dict(side=side, anchor=anchor, entry_dir=entry_dir, components=comps, kind="TAIL"))
    return anchors


def _build_tie_prefix(anchor, side_sign, seed_u, seed_v, analysis, skin, kind, config):
    """Build a crown-hugging confluence sweep from a distributed scalp root into a tie-in anchor."""
    crown = analysis.cranial_canopy
    if crown is None or skin is None:
        return None
    margin = config.head_clearance_mm * .001
    a_th, a_ph, a_r = spherical(anchor)
    a_ph_abs = abs(float(a_ph))
    # Fan scalp origins across temple, side crown, and rear occiput on the same hemisphere,
    # keeping arc distance bounded so CV spacing stays smooth even at 32 CVs.
    if kind == "BRAID":
        az_lo = max(.48, a_ph_abs - .88)
        az_hi = min(2.75, a_ph_abs + .88)
        th_lo = .34
    else:
        az_lo = max(.34, a_ph_abs - 1.15)
        az_hi = min(2.92, a_ph_abs + .78)
        th_lo = .22
    phi_root = side_sign * (az_lo + (az_hi - az_lo) * seed_u)
    _, rim_r = crown.limits(np.array([phi_root]))
    th_hi = float(min(rim_r[0] - .09, 1.34 if kind == "BRAID" else 1.18))
    if th_hi <= th_lo + .08:
        return None
    theta_root = th_lo + (th_hi - th_lo) * seed_v
    part = analysis.parting_profile
    if part.detected_mode != "WHORL":
        # Never seed across a linear roof part.
        probe_dir = polar_vectors(theta_root, phi_root)
        sd = float(part.signed_distance(probe_dir * analysis.crown_relief.crest))
        if sd * side_sign < .024:
            theta_root = min(th_hi, theta_root + .18)
    uv_arr = analysis.scalp.polar_uv(np.array([theta_root]), np.array([phi_root]))
    uv_root = uv_arr[0]
    root_xyz = analysis.scalp.roots(uv_arr)[0]
    d0 = unit(root_xyz)
    d1 = unit(anchor)
    omega = float(np.arccos(np.clip(np.dot(d0, d1), -.9999, .9999)))
    if omega < .05 or omega > 1.55:
        return None
    k = np.linspace(0., 1., 18)
    sin_o = max(np.sin(omega), 1e-6)
    dirs = (np.sin((1. - k) * omega)[:, None] * d0 + np.sin(k * omega)[:, None] * d1) / sin_o
    dirs = unit(dirs)
    th_k, ph_k, _ = spherical(dirs)
    shell, bed, support = _connected_roof(analysis, skin, th_k, ph_k)
    r0 = float(np.linalg.norm(root_xyz))
    r_surf = np.maximum(bed + .006, shell - .005)
    rise = quintic(k / .26)
    arrive = quintic((k - .60) / .40)
    r_k = r0 + rise * (r_surf - r0)
    r_k = r_k + arrive * (float(a_r) - r_k)
    r_k = np.maximum(r_k, bed + .004)
    prefix = dirs * r_k[:, None]
    prefix[0] = root_xyz
    prefix[-1] = anchor
    _keep_outside(prefix[1:], analysis, margin + .003)
    if np.min(_solid_gap(analysis, prefix[1:])) < -.0025:
        return None
    # Verify crown sweep stays supported by the hair volume (never bridges open air).
    gaps = _clearance_samples(analysis.hair_tree, prefix[2:-2])
    if len(gaps) and float(np.max(gaps)) > .072:
        return None
    return prefix, uv_root


def _tie_confluence_routes(candidates, anchors, analysis, skin, config):
    """Route gathered twin-tail locks continuously from distributed crown roots through each tie-in."""
    tail_anchors = [a for a in anchors if a["kind"] == "TAIL"]
    if not candidates or not tail_anchors or skin is None:
        return []
    n = config.points_per_strand
    margin = config.head_clearance_mm * .001
    tree = analysis.hair_tree
    comp_to_anchor = {c: a for a in tail_anchors for c in a["components"]}
    rng = np.random.default_rng(np.random.SeedSequence((config.seed, 29)))
    routed = []
    for idx, guide in candidates:
        anc = comp_to_anchor.get(guide.component)
        if anc is None:
            continue
        dense = _arc_sample(guide.path, max(84, 3 * n))
        anchor = anc["anchor"]
        # Find where this tail lock passes closest to the tie-in hub (in its upper 35%).
        upper_n = max(6, int(len(dense) * .38))
        d_anc = np.linalg.norm(dense[:upper_n] - anchor, axis=1)
        j = int(np.argmin(d_anc))
        if d_anc[j] > .34:
            continue
        body = dense[j:].copy()
        if len(body) < 8:
            continue
        _keep_outside(body, analysis, margin + .003)
        distal_mask = (np.linalg.norm(body, axis=1) > .56) | (body[:, 2] < -.30)
        body = _safe_fair_connected(body, (2, 4, 4, 2), .40, tree, np.where(distal_mask, .010, .016))
        # Try up to 6 distributed scalp origins on the tie hemisphere for a clean supported sweep.
        for attempt in range(6):
            su = float(rng.uniform(.04, .96))
            sv = float(rng.uniform(.06, .92))
            built = _build_tie_prefix(anchor, anc["side"], su, sv, analysis, skin, "TAIL", config)
            if built is None:
                continue
            prefix, root_uv = built
            # Smooth C1 Hermite funnel from anchor into body[0].
            p0, p1 = prefix[-1], body[0]
            gap_ab = float(np.linalg.norm(p1 - p0))
            t0 = unit(prefix[-1] - prefix[-2])
            look = min(5, len(body) - 1)
            t1 = unit(body[look] - body[0])
            if gap_ab > .006:
                u = np.linspace(0., 1., 9)[1:-1, None]
                funnel = ((1. - u)**2 * (1. + 2.*u) * p0 + u*u * (3. - 2.*u) * p1 +
                          u*(1. - u)**2 * (.55*gap_ab*t0) - u*u*(1. - u) * (.55*gap_ab*t1))
                full = np.vstack((prefix, funnel, body))
            else:
                full = np.vstack((prefix[:-1], body))
            _keep_outside(full[1:], analysis, margin + .002)
            points = _curvature_arc_sample(full, n)
            distal_pts = (np.linalg.norm(points, axis=1) > .56) | (points[:, 2] < -.30)
            points = _safe_fair_connected(points, (1, 2, 2, 1), .32, tree, np.where(distal_pts, .009, .015))
            step = np.diff(points, axis=0)
            if np.min(np.linalg.norm(step, axis=1)) < 1e-5:
                continue
            step_dot = (unit(step[1:]) * unit(step[:-1])).sum(axis=1)
            if np.min(step_dot) < -.18:
                continue
            samples = _route_samples(points).reshape(-1, 3)
            if np.min(_solid_gap(analysis, samples.reshape(-1, 5, 3)[1:])) < -.0025:
                continue
            traveled = np.linalg.norm(samples - prefix[0], axis=1)
            collar = .052 + .062 * quintic((.14 - traveled) / .14)
            if np.any(_clearance_samples(tree, samples) > collar):
                continue
            if analysis.accessory_tree is not None and not _accessory_clearance(points[None], np.zeros((1, n)), analysis)[0]:
                continue
            routed.append((idx, (points, root_uv, guide.component, guide.weight)))
            break
    return routed


def _graft_surface_routes(rejected, accepted, analysis, config, plait=False):
    """Recover high ties and disconnected lobe chains through measured contact."""
    if not rejected or not accepted:
        return []
    donors = np.stack([r[0] for r in accepted])
    on_shell = np.linalg.norm(donors - donors[:, :1], axis=-1) < (.70 if plait else .44)
    r, k = np.where(on_shell & (np.arange(donors.shape[1])[None, :] >= 2))
    if not len(r):
        return []
    tree = KDTree(len(r))
    for i, point in enumerate(donors[r, k]):
        tree.insert(point, i)
    tree.balance()
    joined = []
    for index, guide in enumerate(rejected):
        path = _arc_sample(guide.path, 60)
        choices = []
        for j in range(0, 11 if plait else 23, 2):
            for _, i, gap in tree.find_n(path[j], 4):
                if gap > (.155 if plait else .065) or (not plait and accepted[r[i]][2] == guide.component):
                    continue
                p = donors[r[i], k[i]]
                contact = path[j] - p
                if np.dot(unit(contact), unit(path[j+2] - path[j])) < -.31:
                    continue
                choices.append((gap + .002*j, i, j))
        for _, i, j in sorted(choices)[:12 if plait else 6]:
            prefix = donors[r[i], :k[i]+1]
            u = np.linspace(.08, .92, 13 if plait else 5)[:, None]
            bridge = prefix[-1] + u * (path[j] - prefix[-1])
            if _clearance_samples(analysis.hair_tree, bridge).max() > (.027 if plait else .034):
                continue
            p = np.vstack((prefix[2:], bridge, path[j:]))
            route = _connected_lock(replace(guide, path=p, attached=True), analysis, config, plait=plait)
            if route is not None:
                joined.append((index, route))
                break
    return joined


def _braided_surface_bank(analysis, config, donors, skin=None):
    """Build scalp-to-braid confluent 3-bundle braids with crisp woven geometry."""
    output = []
    rng = np.random.default_rng(np.random.SeedSequence((config.seed, 17)))
    n = config.points_per_strand
    margin = config.head_clearance_mm * .001
    for profile in analysis.side_plaits:
        patches = [p for p in analysis.patches if p.component in profile.components]
        if not patches:
            continue
        per_bundle = 8
        total = 3 * per_bundle
        random = rng.uniform(.22, .78, (total, 13))
        random[:, 0] = np.repeat((.12, .46, .80), per_bundle)
        random[:, 4] *= .042
        t = np.linspace(0., 1., 97)[None, :]
        body, _, _, bundle = _plait_paths(profile, random, t, np.full(total, .60), config, tassel=False)
        # Slightly tighten transverse weave offset so the 3 bundles stay crisp with deep
        # chevron grooves while eliminating tiny see-through pinholes between lobes.
        c_full = _interp_profile(profile.center, t[0])
        body = c_full[None] + .86 * (body - c_full[None])
        area = sum(p.area for p in patches)
        dominant = max(patches, key=lambda p: p.area).component
        weight = 1.35 * area / total
        anchor = profile.center[0].copy()
        side_sign = 1. if anchor[1] >= 0. else -1.
        # Lift the gathering funnel top cleanly into the lower side/back crown curtain.
        funnel_anchor = anchor + np.array((-.015, -side_sign * .026, .085))
        built_routes = []
        fallback_candidates = []
        for idx in range(total):
            p_body = body[idx]
            # Taper the weave amplitude smoothly in at the braid entry so bundles split organically.
            k_in = np.linspace(0., 1., len(p_body))
            c_pts = _interp_profile(profile.center, k_in)
            weave_in = quintic(k_in / .14)[:, None]
            p_body = c_pts + weave_in * (p_body - c_pts)
            attached_route = None
            if skin is not None and analysis.cranial_canopy is not None:
                # Fan scalp origins evenly around the side & rear crown of this hemisphere.
                b_slot = idx % per_bundle
                for attempt in range(5):
                    su = float(np.clip((b_slot + .5 + .35 * (rng.random() - .5)) / per_bundle, .04, .96))
                    sv = float(rng.uniform(.14, .88)) if attempt == 0 else float(rng.uniform(.08, .92))
                    built = _build_tie_prefix(funnel_anchor, side_sign, su, sv, analysis, skin, "BRAID", config)
                    if built is None:
                        continue
                    prefix, root_uv = built
                    p0, p1 = prefix[-1], p_body[0]
                    t0 = unit(prefix[-1] - prefix[-2])
                    t1 = unit(p_body[4] - p_body[0])
                    d_join = float(np.linalg.norm(p1 - p0))
                    u = np.linspace(0., 1., 9)[1:-1, None]
                    bridge = ((1. - u)**2 * (1. + 2.*u) * p0 + u*u * (3. - 2.*u) * p1 +
                              u*(1. - u)**2 * (.52*d_join*t0) - u*u*(1. - u) * (.52*d_join*t1))
                    full = np.vstack((prefix, bridge, p_body))
                    _keep_outside(full[1:], analysis, margin + .002)
                    points = _arc_sample(full, n)
                    points = _fair_connected_rows(points, (1, 1, 1), .24)
                    points[0] = prefix[0]
                    step = np.diff(points, axis=0)
                    if np.min(np.linalg.norm(step, axis=1)) < 1e-5 or np.max(np.linalg.norm(step, axis=1)) > .058:
                        continue
                    step_dot = (unit(step[1:]) * unit(step[:-1])).sum(axis=1)
                    if np.min(step_dot) < -.20:
                        continue
                    samples = _route_samples(points).reshape(-1, 3)
                    if np.min(_solid_gap(analysis, samples.reshape(-1, 5, 3)[1:])) < -.0025:
                        continue
                    if analysis.accessory_tree is not None and not _accessory_clearance(points[None], np.zeros((1, n)), analysis)[0]:
                        continue
                    attached_route = (points, root_uv, dominant, weight)
                    break
            if attached_route is not None:
                built_routes.append((idx, attached_route))
            else:
                fallback_candidates.append((idx, Cascade(dominant, p_body, weight, analysis.hair_tree,
                                                         False, float(p_body[-1, 2]), True)))
        if fallback_candidates:
            fb_guides = [g for _, g in fallback_candidates]
            fb_routes = _graft_surface_routes(fb_guides, donors, analysis, config, plait=True)
            for local_i, route in fb_routes:
                built_routes.append((fallback_candidates[local_i][0], route))
        if {int(bundle[i]) for i, _ in built_routes} != {0, 1, 2}:
            continue
        output.extend((route, int(bundle[i]), profile) for i, route in built_routes)
    return output


def _cell_index(uv, rings=7, sectors=36):
    disk = (uv - .5) / .48
    radial = np.minimum((rings * np.linalg.norm(disk, axis=-1)).astype(np.int32), rings - 1)
    azimuth = np.arctan2(disk[..., 1], disk[..., 0]) % (2.*np.pi)
    return radial * sectors + np.minimum((sectors * azimuth / (2.*np.pi)).astype(np.int32), sectors - 1)


def _coverage_lanes(analysis, config):
    """Seed the support shell by actual scalp triangle area and radial visibility."""
    scalp = analysis.scalp
    crown = analysis.cranial_canopy
    n = config.points_per_strand
    if crown is None:
        return [], np.zeros(252)
    xyz = scalp.vertices[scalp.faces] / analysis.frame.scale_to_canon
    area = .5 * np.linalg.norm(np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0]), axis=1)
    uv = scalp.uv[scalp.faces].mean(axis=1)
    roots = xyz.mean(axis=1)
    theta, phi, radius = spherical(roots)
    shell, confidence = crown.surface.sample(theta, phi)
    hem, _ = crown.limits(phi)
    eligible = (theta < hem - .038) & (confidence > .38) & (shell > radius + .009)
    ids = np.flatnonzero(eligible)
    directions = unit(roots[ids])
    # Probe from the fitted shell inward. A patch on the far side of the
    # skull or distal side of a tail is not evidence for a nape route.
    hit = np.array([analysis.hair_tree.ray_cast((r + .055)*v, -v, r + .055 - inner)[3]
                    for r, v, inner in zip(shell[ids], directions, radius[ids])], dtype=float)
    eligible[ids] &= np.isfinite(hit)
    cells = _cell_index(uv)
    areas = np.bincount(cells[eligible], weights=area[eligible], minlength=252)
    lanes = []
    for cell in np.flatnonzero(areas):
        faces = np.flatnonzero(eligible & (cells == cell))
        goal = np.quantile(faces, (.16, .40, .64, .85)).astype(np.intp)
        for k in np.unique([faces[np.argmin(abs(faces-i))] for i in goal]):
            t0, p0 = theta[k], phi[k]
            length = min(.43, hem[k] - .020 - t0)
            if length < .062:
                continue
            lane = crown.lane(np.array([t0]), np.array([p0]))[0]
            for span in (length, .56*length):
                t = t0 + np.linspace(0., span, n*2)
                p = crown.azimuth(t, lane)
                r, conf = crown.surface.sample(t, p)
                end, _ = crown.limits(p)
                if np.any((conf < .32) | (t > end - .012)):
                    continue
                sweep = polar_vectors(t, p)
                bed = analysis.bed.radius(t, p)
                lifted = np.maximum(bed + .006, r - .007)
                launch = quintic(np.linspace(0., 1., len(t)) * span / .16)
                shape = sweep * ((bed + (radius[k] - bed[0]) * (1. - launch)) * (1. - launch) + lifted * launch)[:, None]
                shape[0] = roots[k]
                _keep_outside(shape[1:], analysis, config.head_clearance_mm * .001 + .003)
                shape = _arc_sample(shape, n)
                samples = _route_samples(shape).reshape(-1, 3)
                allowed = .044 + .055 * quintic((.084 - np.linalg.norm(samples - roots[k], axis=1))/.084)
                if np.any(_clearance_samples(analysis.hair_tree, samples) > allowed):
                    continue
                if np.min(_solid_gap(analysis, samples.reshape(-1, 5, 3)[1:])) < -.0025:
                    continue
                if analysis.accessory_tree is not None and not _accessory_clearance(shape[None], np.zeros((1, n)), analysis)[0]:
                    continue
                part = analysis.parting_profile
                if part.detected_mode != "WHORL":
                    lo, hi = part.line_extent or (-.64*analysis.crown_relief.half_width, .72*analysis.crown_relief.half_width)
                    on_roof = ((shape[:, 2] > analysis.crown_relief.crest - .30*analysis.crown_relief.half_width) &
                               (shape[:, 0] >= lo - .02) & (shape[:, 0] <= hi + .02))
                    sd = part.signed_distance(shape)
                    if np.any(on_roof[:-1] & on_roof[1:] & (abs(sd[:-1]) < .08) & (abs(sd[1:]) < .08) & (sd[:-1]*sd[1:] < -1e-6)):
                        continue
                lanes.append((shape, uv[k], CANOPY_COMPONENT, areas[cell], int(cell)))
                break
    return lanes, areas


def _scalp_coverage(analysis, positions, per_curve=False):
    """Return area-normalized cell visits, using 3D segments above the scalp."""
    scalp, crown = analysis.scalp, analysis.cranial_canopy
    size = 252
    visits = np.zeros((len(positions), size) if per_curve else size, dtype=np.float64)
    for start in range(0, len(positions), 2048):
        p = positions[start:start+2048]
        span = np.linalg.norm(np.diff(p, axis=1), axis=-1).ravel()
        for f in (.25, .75):
            x = (p[:, :-1] + f * (p[:, 1:] - p[:, :-1])).reshape(-1, 3)
            t, a, r = spherical(x)
            _, rim = crown.limits(a) if crown is not None else (None, polar_limit(a))
            base = analysis.bed.radius(t, a)
            if crown is not None:
                shell, support = crown.surface.sample(t, a)
                near = (r > base + .003) & (r > shell - .082) & (r < shell + .058) & (support > .32)
            else:
                near = (r > base + .003) & (r < base + .105)
            near &= t < rim
            cells = _cell_index(scalp.polar_uv(t[near], a[near]))
            if per_curve:
                curve = np.flatnonzero(near) // (p.shape[1] - 1)
                field = np.bincount(curve*size + cells, weights=span[near], minlength=len(p)*size)
                visits[start:start+len(p)] += .5 * field.reshape(len(p), size)
            else:
                visits += .5 * np.bincount(cells, weights=span[near], minlength=size)
    return visits


_SECTION_COLUMNS = np.linspace(-1., 1., 9)
_SECTION_REACH = (.006, .013, .022, .033, .047, .065, .086, .112, .142)


def _connected_section(path, tree, analysis, telemetry=None):
    """Measure a local strip normal to a validated route, not to the head axes.

    Follow successive hits on the same layer out to each edge; a ray past
    the edge is not permission to connect to the next lock. Measure the
    inward chord separately at every column. Open sheets have a thin backing.
    """
    along = unit(np.gradient(path, axis=0))
    transported, _ = _transport(path)
    hits = [tree.find_nearest(p, .054) for p in path]
    center = path.copy()
    normal = transported.copy()
    found = np.array([hit[0] is not None for hit in hits])
    initial_found = found.copy()
    fallback = np.zeros(len(path), dtype=bool)
    polar, azimuth, radius = spherical(path)
    if analysis.cranial_canopy is not None:
        shell, confidence = analysis.cranial_canopy.surface.sample(polar, azimuth)
        hem, _ = analysis.cranial_canopy.limits(azimuth)
        support_gate = ((confidence > .30) & (polar < hem - .012) &
                        (radius > shell - .085) & (radius < shell + .065))
    else:
        support_gate = np.ones(len(path), dtype=bool)
    # A nearest hit can be rejected when its triangle normal runs nearly along
    # the route. Re-probe the same local layer along the transported frame,
    # but only where the measured shell says that layer exists.
    for k in np.flatnonzero(~found & support_gate):
        p0, d0 = path[k], transported[k]
        candidates = []
        for sign in (-1., 1.):
            hit, n, _, gap = tree.ray_cast(p0 + sign*.032*d0, -sign*d0, .080)
            if hit is not None and gap is not None and np.dot(n, sign*d0) > .08:
                candidates.append((gap, np.asarray(hit), np.asarray(n)))
        if candidates:
            gap, hit, n = min(candidates, key=lambda item: item[0])
            center[k] += np.clip(1. - np.linalg.norm(hit - p0) / .080, 0., 1.) * (hit - center[k])
            normal[k] = unit(n - np.dot(n, along[k]) * along[k])
            hits[k] = (hit, n, -1, gap)
            found[k] = True
            fallback[k] = True
            continue
        hit, n, _, gap = tree.find_nearest(p0, .080)
        if hit is not None and gap is not None and gap <= .080:
            center[k] += np.clip(1. - gap / .080, 0., 1.) * (np.asarray(hit) - center[k])
            normal[k] = transported[k]
            hits[k] = (hit, n, -1, gap)
            found[k] = True
            fallback[k] = True
    for k in np.flatnonzero(found):
        hit, outward, _, gap = hits[k]
        n = np.asarray(outward) - np.dot(outward, along[k]) * along[k]
        if np.linalg.norm(n) < .33:
            found[k] = False
            continue
        center[k] += np.clip(1. - gap / .055, 0., 1.) * (np.asarray(hit) - center[k])
        normal[k] = unit(n)
    # In the proximal crown the radial field disambiguates opposite sides of
    # thin overlapping shells. Distal curls retain their true facet normals.
    radial = unit(path - (path*along).sum(axis=1)[:, None]*along)
    if analysis.cranial_canopy is not None:
        _, confidence = analysis.cranial_canopy.surface.sample(polar, azimuth)
        upper = .76*quintic((.97 - polar)/.49)*quintic((.63 - radius)/.19)*confidence
        normal = unit(normal + upper[:, None]*(radial - normal))
    # Fit twist in a parallel-transported frame. Averaging normals in world
    # space can snap the measured columns through 180 degrees on narrow curls.
    transport_side = unit(np.cross(along, transported))
    angle = np.unwrap(np.arctan2((normal*transport_side).sum(axis=1), (normal*transported).sum(axis=1)))
    good_angle = np.flatnonzero(found)
    if len(good_angle):
        stable = np.unwrap(angle[good_angle])
        for k in range(1, len(stable)):
            stable[k] = stable[k - 1] + np.clip(stable[k] - stable[k - 1], -.54, .54)
        angle = _fair_connected_rows(np.interp(np.arange(len(path)), good_angle, stable), (1, 2, 3, 2, 1))
        normal = transported*np.cos(angle[:, None]) + transport_side*np.sin(angle[:, None])
    side = unit(np.cross(along, normal))
    columns = np.broadcast_to(path[:, None, :], (len(path), len(_SECTION_COLUMNS), 3)).copy()
    depths = np.zeros_like(columns)
    face = (path[:, 0] > .18) & (path[:, 0] > abs(path[:, 1])) & (path[:, 2] > -.16)
    has_canopy = analysis.cranial_canopy is not None
    row_width = np.zeros(len(path), dtype=bool)
    for k in np.flatnonzero(found):
        p, d, a = center[k], normal[k], side[k]
        widths = []
        is_face = bool(face[k]) and has_canopy
        reach_steps = _SECTION_REACH[:6] if is_face else _SECTION_REACH
        min_dot = .18 if is_face else .13
        for sign in (-1., 1.):
            prev = p
            width = 0.
            for step in reach_steps:
                q, n, _, _ = tree.ray_cast(p + sign*step*a + .033*d, -d, .070)
                if (q is None or np.dot(n, d) < min_dot or
                        abs(np.dot(np.asarray(q) - prev, d)) > (.022 if is_face else .020)):
                    break
                width, prev = step, np.asarray(q)
            widths.append(width)
        row_width[k] = max(widths, default=0.) > 0.
        for j, u in enumerate(_SECTION_COLUMNS):
            q = p + u * widths[int(u > 0.)] * a
            hit, n, _, _ = tree.ray_cast(q + .034*d, -d, .071)
            if hit is None or np.dot(n, d) < .12:
                continue
            q = np.asarray(hit)
            _, back, _, gap = tree.ray_cast(q - .0012*d, -d, .20)
            thickness = (gap + .0012 if gap is not None and np.dot(back, d) < -.14 else .012)
            columns[k, j] = q
            depths[k, j] = min(thickness, .054 if is_face else .108) * d
    # Smoothing across a short scan hole must not leave a zero-width strip in
    # an otherwise measured lock. Copy only from a nearby same-layer row that
    # passed the support gate; long unsupported runs remain invalid telemetry.
    measured_rows = np.flatnonzero(row_width)
    if len(measured_rows):
        for k in np.flatnonzero(~row_width & support_gate):
            local = measured_rows[abs(measured_rows - k) <= 3]
            if len(local):
                j = local[np.argmin(abs(local - k))]
                delta = path[k] - path[j]
                columns[k] = columns[j] + delta
                depths[k] = depths[j]
                row_width[k] = True
                fallback[k] = True
    # Keep the measured width and broad curvature; do not copy the normal
    # height of each small clay ridge into every strand in the section.
    offset = columns - path[:, None, :]
    cross = (offset*side[:, None]).sum(axis=2)
    height = (offset*normal[:, None]).sum(axis=2)
    center_height = height[:, len(_SECTION_COLUMNS)//2, None]
    rim = np.clip(height[:, (0, -1)] - center_height, -.032, .010)
    roll = center_height + rim[:, (_SECTION_COLUMNS > 0.).astype(np.intp)]*_SECTION_COLUMNS**2
    fair = .50 + .35*face[:, None]
    height += fair*(roll - height)
    cross = _fair_connected_rows(cross, (1, 2, 3, 2, 1))
    height = _fair_connected_rows(height, (1, 2, 3, 2, 1))
    columns = path[:, None] + side[:, None]*cross[..., None] + normal[:, None]*height[..., None]
    thickness = _fair_connected_rows(np.linalg.norm(depths, axis=2), (1, 2, 3, 2, 1))
    depth_room = np.maximum(_solid_gap(analysis, columns) - .004, 0.)
    depths = normal[:, None]*np.minimum(thickness, depth_room)[..., None]
    elevated = (path[:, 2] > .142) & (np.linalg.norm(path, axis=1) > .36)
    if analysis.cranial_canopy is not None and elevated.any():
        # Smoothing may interpolate across a swept spike's narrow shoulder.
        # Keep measured columns, but pull unsupported loft back toward its axis.
        shape = columns[elevated]
        center = path[elevated, None]
        gap = _clearance_samples(analysis.hair_tree, center[:, 0])[:, None]
        delta = shape - center
        # A tip can be supported while a chord between its two outer columns
        # crosses an empty bay. Bound the entire section at projecting locks.
        radius = np.linalg.norm(path[elevated], axis=1)
        theta, phi, _ = spherical(path[elevated])
        shell, confidence = analysis.cranial_canopy.surface.sample(theta, phi)
        projecting = quintic((radius - shell - .015)/.06)*confidence
        extrema = np.linalg.norm(delta, axis=2) + np.linalg.norm(depths[elevated], axis=2)
        gain = np.minimum(1., np.maximum(.045 - gap, .005)/np.maximum(extrema, 1e-8))
        gain = 1. - projecting[:, None]*(1. - gain)
        columns[elevated] = center + delta*gain[..., None]
        depths[elevated] *= gain[..., None]
    width = np.linalg.norm(np.diff(columns, axis=1), axis=2).sum(axis=1)
    area = .79 * width * np.linalg.norm(depths, axis=2).mean(axis=1)
    offsets = columns - path[:, None, :]
    offsets[0] = depths[0] = 0.
    if telemetry is not None:
        telemetry["rows"] = telemetry.get("rows", 0) + len(path)
        telemetry["initial_hits"] = telemetry.get("initial_hits", 0) + int(initial_found.sum())
        telemetry["fallback_rows"] = telemetry.get("fallback_rows", 0) + int(fallback.sum())
        telemetry["invalid_rows"] = telemetry.get("invalid_rows", 0) + int((~row_width).sum())
    return offsets, depths, side, area


def _smooth_connected_profile(values, strength=.74):
    """Remove facet-scale oscillation while retaining the measured macro envelope."""
    out = np.asarray(values, dtype=np.float64).copy()
    for spacings in ((1, 2, 3, 4, 3, 2, 1), (2, 4, 6, 4, 2)):
        out = _fair_connected_rows(out, spacings, strength)
    return out


def _smooth_volumetric_section(path, measured, donor=None):
    """Build a smooth volumetric curtain from a connected route's broad support."""
    offsets, depths, measured_side, measured_area = measured
    along = unit(np.gradient(path, axis=0))
    transported, _ = _transport(path)
    radial = unit(path - (path * along).sum(axis=1)[:, None] * along)
    normal = unit(.72 * transported + .28 * radial)

    target_t = np.linspace(0., 1., len(path))
    if donor is not None:
        source_t = np.linspace(0., 1., len(donor.sections))
        donor_width = np.linalg.norm(donor.sections[:, -1, 1] - donor.sections[:, 0, 1], axis=1)
        donor_depth = np.linalg.norm(donor.sections[:, len(_ACROSS) // 2, 1] -
                                     donor.sections[:, len(_ACROSS) // 2, 0], axis=1)
        half_width = .5 * np.interp(target_t, source_t, donor_width)
        thickness = np.interp(target_t, source_t, donor_depth)
        donor_normal = np.column_stack([
            np.interp(target_t, source_t, donor.normals[:, axis]) for axis in range(3)
        ])
        if float(np.median((normal * donor_normal).sum(axis=1))) < 0.:
            donor_normal = -donor_normal
        normal = unit(.78 * normal + .22 * donor_normal)
    else:
        half_width = None
        thickness = None

    center = len(_SECTION_COLUMNS) // 2
    depth_normal = unit(depths[:, center])
    valid = np.linalg.norm(depths[:, center], axis=1) > 1e-6
    if valid.any() and float(np.median((normal[valid] * depth_normal[valid]).sum(axis=1))) < 0.:
        normal = -normal
    side = unit(np.cross(along, normal))
    if float(np.median((side * measured_side).sum(axis=1))) < 0.:
        side = -side

    cross = (offsets * measured_side[:, None]).sum(axis=2)
    if half_width is None:
        half_width = _smooth_connected_profile(.5 * np.ptp(cross, axis=1))
    else:
        half_width = _smooth_connected_profile(half_width)
    half_width = np.maximum(half_width, .0012)
    if thickness is None:
        thickness = _smooth_connected_profile(np.linalg.norm(depths, axis=2).mean(axis=1))
    else:
        thickness = _smooth_connected_profile(thickness)
    thickness = np.maximum(thickness, .0025)
    center_height = (np.zeros(len(path), dtype=np.float64) if donor is not None else
                     _smooth_connected_profile((offsets * normal[:, None]).sum(axis=2)[:, center]))

    u = _SECTION_COLUMNS[None, :]
    arch = np.sqrt(np.maximum(1. - .88 * u**2, 0.))
    offsets = (side[:, None] * (u * half_width[:, None])[..., None] +
               normal[:, None] * (center_height[:, None] +
                                   .18 * thickness[:, None] * (arch - arch[:, center, None]))[..., None])
    depths = normal[:, None] * (thickness[:, None] * (.70 + .30 * arch))[..., None]
    offsets[0] = depths[0] = 0.

    area = _smooth_connected_profile(np.asarray(measured_area, dtype=np.float64))
    area = np.maximum(area, 1.58 * half_width * thickness)
    return offsets, depths, side, area


def _native_ribbon_centerline(ribbon, samples=48):
    """Sample the native ribbon spine without converting it to a connected bank."""
    return _arc_sample(ribbon.sections[:, len(_ACROSS) // 2, 1], samples)


def _native_ribbon_overlaps_plait(center, width, profiles):
    """Reject native sheets that geometrically belong to a measured side plait."""
    for profile in profiles:
        if profile is None or len(profile.center) < 2:
            continue
        delta = center[:, None] - profile.center[None, :]
        nearest = np.linalg.norm(delta, axis=-1).argmin(axis=1)
        distance = np.linalg.norm(delta[np.arange(len(center)), nearest], axis=-1)
        threshold = .62 * profile.width[nearest] + .55 * width
        if float(np.mean(distance < threshold)) > .16:
            return True
    return False


def _native_ribbon_rejection_reason(ribbon, tier, analysis, side_plaits):
    """Explain why a native ribbon is unsafe for direct volumetric locks."""
    roles = {"bang", "face", "wisp", "upper"} if tier != _BODY else {"face", "upper", "wisp"}
    min_width = .006 if tier != _BODY else .014
    if ribbon.role not in roles or ribbon.width < min_width:
        return "role_or_width"
    if tier == _FRINGE and ribbon.width > .24:
        return "wide_fused_fringe"

    center = _native_ribbon_centerline(ribbon)
    if not np.isfinite(center).all():
        return "non_finite"
    if tier == _BODY and (float(center[:, 2].max()) < -.05 or float(np.median(center[:, 0])) < -.22):
        return "lower_or_rear_body"
    # Keep projecting crown accents on the connected accent path; never let an
    # upward-flared native crown-edge ribbon pop a stray vertical tuft above crest.
    crest = float(analysis.crown_relief.crest)
    if float(center[:, 2].max()) > crest + .024 and float(center[:, 2].max() - center[0, 2]) > .022:
        return "upward_crown_tuft"
    step = np.diff(center, axis=0)
    length = float(np.linalg.norm(step, axis=1).sum())
    chord = float(np.linalg.norm(center[-1] - center[0]))
    if length < .070 or chord < .018:
        return "too_short"
    tangent = unit(step)
    turn = np.arccos(np.clip((tangent[:-1] * tangent[1:]).sum(axis=1), -1., 1.))
    if float(turn.max(initial=0.)) > 1.35:
        return "folded_turn"
    if float(turn.sum()) > 2.30 and chord < .52 * length:
        return "folded_return"

    # A folded sheet often survives ribbon recovery with a plausible spine but
    # reverses its transverse ordering or collapses its local thickness.
    mid = len(_ACROSS) // 2
    sections = ribbon.sections
    span = np.linalg.norm(sections[:, -1, 1] - sections[:, 0, 1], axis=1)
    thickness = np.linalg.norm(sections[:, mid, 1] - sections[:, mid, 0], axis=1)
    if (float(np.quantile(span, .08)) < .25 * float(np.median(span)) or
            float(np.quantile(span, .95)) > 3.0 * float(np.median(span)) or
            (ribbon.spatial and
             float(np.quantile(thickness, .08)) < .25 * max(float(np.median(thickness)), .002))):
        return "collapsed_section"
    if float(np.median(thickness)) > .001:
        slab = unit(sections[:, mid, 1] - sections[:, mid, 0])
        normal = unit(ribbon.normals)
        orientation = (slab * normal).sum(axis=1)
        if float(np.median(orientation)) < .12 or float(np.mean(orientation < -.25)) > .18:
            return "reversed_section"

    # Self-overlapping and folded paths are not safe to turn into a volumetric
    # lane packet. Ignore nearby samples on the same local span.
    pairwise = np.linalg.norm(center[:, None] - center[None, :], axis=-1)
    separated = np.triu(np.ones(pairwise.shape, dtype=bool), max(5, len(center) // 9))
    if float(np.min(pairwise[separated], initial=np.inf)) < max(.012, .18 * ribbon.width):
        return "self_overlap"

    if _native_ribbon_overlaps_plait(center, ribbon.width, side_plaits):
        return "side_plait"

    # A foreground ribbon that sweeps from one side of the face to the other
    # is a source crossing, not a safe lock. Keep central bangs, which stay
    # close to the midline, but reject a wide signed lateral transit.
    w = max(float(analysis.crown_relief.half_width), 1e-6)
    x, y, z = np.moveaxis(center, -1, 0)
    front = (x / w > .56) & (x / w > .56 * abs(y / w)) & (z < analysis.crown_relief.crest / w - .04)
    front_ids = np.flatnonzero(front)
    if len(front_ids) >= 6:
        front_y = y[front_ids] / w
        if float(np.ptp(front_y)) > 1.10 and abs(float(front_y[0] - front_y[-1])) > .55:
            return "face_crossing"
        for a, b in zip(front_ids[:-1], front_ids[1:]):
            if b == a + 1 and y[a] * y[b] < 0. and min(abs(y[a]), abs(y[b])) > .16 * w:
                return "face_crossing"
        part = analysis.parting_profile
        if part.detected_mode != "WHORL":
            signed = part.signed_distance(center[front_ids])
            far = abs(signed) > 1.35 * max(part.half_width, .001)
            if (far[:-1] & far[1:] & (signed[:-1] * signed[1:] < 0.)).any():
                return "parting_crossing"
    return None


def _native_ribbon_eligible(ribbon, tier, analysis, side_plaits):
    """Admit only smooth, single-valued foreground ribbons to native lock synthesis."""
    return _native_ribbon_rejection_reason(ribbon, tier, analysis, side_plaits) is None


def _match_volumetric_ribbon(path, tier, ribbons, analysis=None, side_plaits=(), used=None):
    """Match a connected route to one safe native face-group ribbon."""
    if not ribbons:
        return None
    route = _arc_sample(path, 9)
    best, best_score = None, np.inf
    max_score = .15 if tier != _BODY else .10
    preferred = {"bang", "face", "upper", "wisp"} if tier == _FRINGE else {"face", "upper", "wisp"}
    for ribbon in ribbons:
        if used is not None and id(ribbon) in used:
            continue
        if analysis is not None and not _native_ribbon_eligible(ribbon, tier, analysis, side_plaits):
            continue
        center = _arc_sample(ribbon.sections[:, len(_ACROSS) // 2, 1], 9)
        score = float(np.linalg.norm(route - center, axis=1).mean())
        score += .35 * float(np.linalg.norm(route[-1] - center[-1]))
        if ribbon.role not in preferred:
            score += .018
        if score < best_score and score < max_score:
            best, best_score = ribbon, score
    return best


def _connected_plait_section(path, profile, analysis, bundle=0):
    """Shape each braid bundle as a crisp, distinct woven hair ribbon with a plush gathered neck."""
    z = profile.center[:, 2]
    t = np.interp(path[:, 2], z[::-1], np.linspace(1., 0., len(z)))
    along = unit(np.gradient(path, axis=0))
    x = _interp_profile(profile.across, t)
    y = _interp_profile(profile.outward, t)
    side = unit(x - (x*along).sum(axis=1)[:, None]*along)
    normal = unit(y - (y*along).sum(axis=1)[:, None]*along - (y*side).sum(axis=1)[:, None]*side)
    center = _interp_profile(profile.center, t)
    gap = np.linalg.norm(path[:, :2] - center[:, :2], axis=1)
    entry = quintic((z[0] + .038 - path[:, 2]) / .068) * quintic((.12 - gap) / .055)
    theta_b = _interp_profile(profile.phase, t) + (2.*np.pi/3.) * bundle
    end = 1. - .76 * quintic((t - .83) / .17)
    # Fuller on outer chevron lobes, neatly pinched at over/under crossings so all 3 bundles stay crisp.
    bulb = (.94 - .16 * np.cos(2. * theta_b)) * end
    width = .48 * _interp_profile(profile.width, t) * bulb
    height = .54 * _interp_profile(profile.depth, t) * bulb
    cross = _SECTION_COLUMNS[None, :]
    flank = (width[:, None] * cross)[..., None] * side[:, None]
    loft = (height[:, None] * np.sqrt(np.maximum(1. - .92*cross**2, .0)))[..., None] * normal[:, None]
    prefix, sink, prefix_side, area = _connected_section(path, analysis.hair_tree, analysis)
    # Plush continuous gathering funnel from the side/back crown smoothly into the top of the braid.
    funnel = quintic((.19 - abs(path[:, 2] - (z[0] + .065))) / .14) * (1. - entry)
    funnel_w = (.042 * _SECTION_COLUMNS[None, :])[..., None] * prefix_side[:, None]
    funnel_d = (.034 * np.sqrt(np.maximum(1. - .82*_SECTION_COLUMNS[None, :]**2, 0.)))[..., None] * normal[:, None]
    prefix_w = np.linalg.norm(prefix[:, -1] - prefix[:, 0], axis=-1)
    need_funnel = (funnel * quintic((.072 - prefix_w) / .042))[:, None, None]
    prefix = (1. - need_funnel) * prefix + need_funnel * funnel_w
    sink = (1. - need_funnel) * sink + need_funnel * funnel_d
    blend = entry[:, None, None]
    offset = (1. - blend)*prefix + blend*(flank + .44*loft)
    depth = (1. - blend)*sink + blend*(.90*loft)
    offset[0] = depth[0] = 0.
    return offset, depth, unit((1. - entry[:, None])*prefix_side + entry[:, None]*side), (
        (1. - entry)*np.maximum(area, .0016*funnel) + entry*np.pi*width*height*.78)


def _spatial_bins(points, cell_size):
    """Build a bounded uniform grid for local neighbor scans."""
    cells = np.floor(np.asarray(points) / cell_size).astype(np.int64)
    bins = {}
    for i, cell in enumerate(cells):
        key = (int(cell[0]), int(cell[1]), int(cell[2]))
        bins.setdefault(key, []).append(i)
    return cells, bins


def _spatial_candidates(cells, bins, index, radius_cells=1):
    cell = cells[index]
    result = []
    for dx in range(-radius_cells, radius_cells + 1):
        for dy in range(-radius_cells, radius_cells + 1):
            for dz in range(-radius_cells, radius_cells + 1):
                result.extend(bins.get((int(cell[0] + dx), int(cell[1] + dy), int(cell[2] + dz)), ()))
    return result


def _confluent_parent_trunks(bank, weights, component, plait_bundles, tie_components, analysis):
    """Align compatible upper-and-mid lock shafts into shared parent trunks before branching to tips."""
    m, n, _ = bank.shape
    if m < 6:
        return bank
    crest = analysis.crown_relief.crest
    zpath = bank[..., 2]
    accent = (zpath.max(axis=1) > crest + .059) & (zpath[:, -1] > crest - .105)
    tier = _foreground_tier(bank, analysis.crown_relief, False)
    eligible = (plait_bundles < 0) & ~accent & ~np.isin(component, list(tie_components))
    if eligible.sum() < 4:
        return bank
    k0, k1 = max(3, int(round(.14 * (n - 1)))), max(7, int(round(.58 * (n - 1))))
    mid_pts = bank[:, k0:k1 + 1]
    centroids = mid_pts.mean(axis=1)
    tangents = unit(bank[:, k1] - bank[:, k0])
    radii = np.linalg.norm(centroids, axis=1)
    part = analysis.parting_profile
    linear = part.detected_mode != "WHORL"
    sides = np.where(part.signed_distance(bank[:, max(2, k0 - 1)]) >= 0., 1, -1) if linear else np.zeros(m, np.int32)
    cells, bins = _spatial_bins(centroids, .16)
    assigned = np.zeros(m, dtype=bool)
    order = np.argsort(-np.asarray(weights, dtype=np.float64), kind="stable")
    out = bank.copy()
    u = np.linspace(0., 1., n)
    u_rise = quintic(u / .12)
    u_release_fg = 1. - quintic((u - .44) / .34)
    u_release_body = 1. - quintic((u - .54) / .34)
    hair_tree = analysis.hair_tree
    for i in order:
        if not eligible[i] or assigned[i]:
            continue
        is_fg = tier[i] != _BODY
        rad_lim = .068 if is_fg else .108
        max_lim = .105 if is_fg else .160
        members = [int(i)]
        for j in _spatial_candidates(cells, bins, int(i), 1):
            if j == i or not eligible[j] or assigned[j]:
                continue
            dist = float(np.linalg.norm(centroids[j] - centroids[i]))
            if dist > rad_lim * 1.45:
                continue
            if (tier[j] != _BODY) != is_fg:
                continue
            if linear and sides[j] != sides[i] and bank[j, k0, 2] > crest - .35:
                continue
            if abs(radii[j] - radii[i]) > .065:
                continue
            if float(np.dot(tangents[i], tangents[j])) < (.78 if is_fg else .68):
                continue
            diff = np.linalg.norm(mid_pts[j] - mid_pts[i], axis=-1)
            if float(diff.mean()) < rad_lim and float(diff.max()) < max_lim:
                members.append(int(j))
        assigned[members] = True
        if len(members) < 2:
            continue
        w_m = np.maximum(np.asarray([weights[j] for j in members], dtype=np.float64), 1e-8)
        w_m /= w_m.sum()
        trunk = np.tensordot(w_m, bank[members], axes=(0, 0))
        trunk = _fair_connected_rows(trunk, (1, 2, 1), .40)
        strength = .56 if is_fg else .58
        base_alpha = strength * u_rise * (u_release_fg if is_fg else u_release_body)
        for j in members:
            p = bank[j]
            orig_gap = _clearance_samples(hair_tree, p)
            allowed = np.maximum(orig_gap + .010, .038)
            scale = 1.
            for _ in range(4):
                cand = p + (scale * base_alpha)[:, None] * (trunk - p)
                cand[0] = p[0]
                if (np.all(_clearance_samples(hair_tree, cand) <= allowed) and
                        np.min(_solid_gap(analysis, cand[1:])) >= -.0025):
                    out[j] = cand
                    break
                scale *= .5
    return out


def _connected_volume_weights(bank, section_area, weights, bundle, analysis, component=None):
    """Pay for cross-sectional volume, discounted where routes overlap, with balanced rear fullness."""
    k = (bank.shape[1] * np.array((.25, .42, .58, .75))).astype(np.intp)
    xyz = bank[:, k].reshape(-1, 3)
    tangents = unit(np.gradient(bank, axis=1)[:, k]).reshape(-1, 3)
    owners = np.repeat(np.arange(len(bank)), len(k))
    cells, bins = _spatial_bins(xyz, .075)
    overlap = np.ones(len(xyz))
    for i, p in enumerate(xyz):
        owner_i = owners[i]
        for j in _spatial_candidates(cells, bins, i, 1):
            if j == i or owners[j] == owner_i:
                continue
            distance = float(np.linalg.norm(xyz[j] - p))
            if distance > .075:
                continue
            bi, bj = int(bundle[owner_i]), int(bundle[owners[j]])
            same_braid = bi >= 0 and bi == bj
            same_regular = (bi < 0 and bj < 0 and component is not None and
                            int(component[owner_i]) == int(component[owners[j]]))
            if (same_braid or same_regular) and np.dot(tangents[i], tangents[j]) > .59:
                overlap[i] += (1. - distance/.075)**2
    length = np.linalg.norm(np.diff(bank, axis=1), axis=-1).sum(axis=1)
    volume = length * np.mean(section_area[:, k] / overlap.reshape(-1, len(k)), axis=1)
    volume /= max(volume.sum(), 1e-10)
    weight = np.asarray(weights) / np.sum(weights)
    # Give short forelocks a modest floor without starving lush rear-hemisphere volume.
    x, y, z = np.moveaxis(bank[:, k], -1, 0) / analysis.crown_relief.half_width
    anterior = quintic((x - .55)/.44) * quintic((1.0 - abs(y))/.68) * quintic((z + .53)/.64)
    frontage = weight * anterior.mean(axis=1)
    f_sum = float(frontage.sum())
    blend = min(.20, max(.09 if f_sum > .005 else 0., 1.80 * f_sum))
    return (1. - blend)*(.50*weight + .50*volume) + blend*frontage/max(f_sum, 1e-10)


def _connected_crown_field(analysis):
    """Fit the proximal layer without jumps to more distant overlapping locks."""
    skin = analysis.cranial_canopy.surface
    nu, nv = skin.radii.shape
    theta, phi = np.meshgrid(np.linspace(0., np.pi, nu), 2.*np.pi*np.arange(nv)/nv, indexing="ij")
    bed = analysis.bed.radius(theta.ravel(), phi.ravel()).reshape(theta.shape)
    height = np.clip(analysis.cranial_canopy.crest_height - bed[0, 0], .04, .15)
    headroom = .74*height + .043 + .027*quintic((np.cos(phi) + .4)/1.1)
    headroom *= 1. - .23*quintic((theta - 1.25)/1.)
    shell = np.clip(skin.radii / np.maximum(skin.support, 1e-8), bed + .004, bed + headroom)
    # Fair the measured surface itself. Fairing just its distance from the
    # strongly recessed binding bed imprints the bed's circular collar again.
    field = shell * skin.support
    confidence = skin.support.copy()
    for a in (field, confidence):
        for _ in range(10):
            a[:] = .48*a + .26*(np.roll(a, 1, axis=1) + np.roll(a, -1, axis=1))
            pad = np.pad(a, ((1, 1), (0, 0)), mode="edge")
            a[:] = .48*pad[1:-1] + .26*(pad[:-2] + pad[2:])
        a[0] = a[0].mean()
    return StyleEnvelope(field, confidence)


def _connected_roof(analysis, skin, theta, phi):
    """The cap and source locks share this faired proximal surface."""
    surface, support = skin.sample(theta, phi)
    bed = analysis.bed.radius(theta.ravel(), phi.ravel()).reshape(theta.shape)
    crown = quintic((.99 - theta)/.49) * quintic((support - .46)/.47)
    shell = np.maximum(bed + .004, surface) + .005*crown
    part = analysis.parting_profile
    if part.detected_mode != "WHORL":
        width = analysis.crown_relief.half_width
        q = polar_vectors(theta, phi)*shell[..., None]
        lo, hi = part.line_extent or (-.64*width, .72*width)
        edge = quintic((q[..., 0] - lo + .055)/.095)*quintic((hi + .065 - q[..., 0])/.105)
        part_width = np.clip(.45*part.half_width, .007, .013)
        cross = part.signed_distance(q)/part_width
        # Tight shallow hairline crease flanked by plush soft root-lift pillows.
        shell += edge*crown*(-.0016*np.exp(-2.2*cross**2) + .0026*np.exp(-1.35*(abs(cross)-1.55)**2))
    return shell, bed, support


def _recess_connected_launch(p, arc, analysis, skin, accent):
    """Keep only the immediate parting/whorl crest clean while letting sculpted locks surface naturally."""
    theta, phi, radius = spherical(p)
    shell, bed, support = _connected_roof(analysis, skin, theta, phi)
    above = radius - shell
    hem, _ = analysis.cranial_canopy.limits(phi)
    # Limit recess to the upper crown crest so real locks emerge naturally over the shoulders
    # instead of hiding beneath a smooth helmet dome down to the eyebrows/ears.
    reach = np.minimum(.86, .34 + .38*hem)
    cover = (quintic((reach - theta)/.42) * quintic((support - .42)/.52) * quintic(arc/.095))
    proud = quintic((above - .030)/.036)
    cover *= 1. - .98*np.maximum(accent[:, None]*quintic((above - .016)/.036), proud)
    front_brow = quintic((np.cos(phi) - .38)/.42) * quintic((theta - .66)/.32)
    cover *= 1. - .88*front_brow
    part = analysis.parting_profile
    extra_part = 0.
    if part.detected_mode != "WHORL":
        w = analysis.crown_relief.half_width
        lo, hi = part.line_extent or (-.64*w, .72*w)
        on_part = (quintic((p[..., 0] - lo + .05)/.08) * quintic((hi + .05 - p[..., 0])/.08) *
                   quintic((.84 - theta)/.28) * quintic((support - .45)/.40) *
                   np.exp(-(.62*part.signed_distance(p)/max(part.half_width, .011))**2))
        on_part *= 1. - proud
        extra_part = .015 * on_part * quintic(arc/.08)
    amount = np.maximum(cover * np.clip(above + .009, 0., .032), extra_part)
    amount = np.minimum(amount, np.maximum(radius - bed - .004, 0.))
    limit = .43 * np.linalg.norm(np.diff(p, axis=1), axis=2)
    for k in range(1, p.shape[1]):
        amount[:, k] = np.minimum(amount[:, k], amount[:, k-1] + limit[:, k-1])
    for k in range(p.shape[1] - 2, -1, -1):
        amount[:, k] = np.minimum(amount[:, k], amount[:, k+1] + limit[:, k])
    p *= (1. - amount / np.maximum(radius, 1e-8))[..., None]


def _connected_exit_field(bank, analysis):
    """Estimate angular turning from measured, outward-running shoulders."""
    mid = .5*(bank[:, 1:] + bank[:, :-1])
    theta, phi, radius = spherical(mid)
    t, f, _ = spherical(bank)
    dt, da = np.diff(t, axis=1), np.diff(f, axis=1)
    da = (da + np.pi) % (2.*np.pi) - np.pi
    shell, support = analysis.cranial_canopy.surface.sample(theta, phi)
    weight = (quintic((theta - .66)/.26)*quintic((1.57 - theta)/.38)*
              quintic((.080 - abs(radius - shell))/.069)*support*np.maximum(dt, 0.))
    angular = np.clip(da/np.maximum(dt, .003), -.87, .87)
    cells = ((phi % (2.*np.pi)) * (72/(2.*np.pi))).astype(np.intp) % 72
    mass = np.bincount(cells.ravel(), weights=weight.ravel(), minlength=72)
    drift = np.bincount(cells.ravel(), weights=(weight*angular).ravel(), minlength=72)
    for a in (mass, drift):
        for _ in range(13):
            a[:] = .50*a + .25*(np.roll(a, 1) + np.roll(a, -1))
    return drift / (mass + .14)


def _comb_directions(theta, lane, crown, part, width, turn_rate, pad=None, tie_anchors=()):
    """Nested rails or a plush filled whorl open smoothly into shoulders and any tie-in hubs."""
    # Note: keep s_path signed on cross_shingle so undercoat seam strands actually overlap
    # by 4mm across the parting rail before sweeping cleanly to their own side!
    linear = part.detected_mode != "WHORL"
    distance = theta if linear else np.maximum(theta, 0.)
    abs_dist = np.abs(distance)
    fade = 1. - quintic((abs_dist - .20)/1.28)
    handoff = np.clip(abs_dist - .54, 0., .84)*quintic((abs_dist - .53)/.48)
    az = crown.azimuth(abs_dist, lane) + crown._ring(turn_rate, lane)*handoff
    if linear:
        lo, hi = part.line_extent or (-.46*width, .38*width)
        lo = max(min(lo, -.34*width), -.54*width)
        hi = min(max(hi, .24*width), .42*width)
        span = np.clip(.46*(hi - lo)/width, .32, .52)
        stagger = 0. if pad is None else pad
        # Stagger forward/backward launches well behind both endpoints of the parting rail
        # AND allow signed cross-shingle along x so zero pinhole opens at the front/back tips!
        s_eff = span * (1. - 1.15*stagger*np.cos(az)**2)
        x = (distance + s_eff*fade)*np.cos(az) + .50*(lo + hi)/width*fade
        fade_part = 1. - quintic((abs_dist - .58)/1.12)
        y_base = np.clip(part.offset/width + part.slope*x, -.44, .44)
        r0 = np.hypot(x, y_base)
        inv_sinc = np.clip(r0 / np.maximum(np.sin(r0), 1e-6), 1., 1.22)
        y_rail = np.clip((part.offset/width)*inv_sinc + part.slope*x, -.48, .48)
        y = distance*np.sin(az) + fade_part*y_rail
    else:
        # Plush, filled, un-pinched crown whorl: staggered disk roots with tangential swirl.
        swirl = az + .72*fade
        cx = np.clip(part.whorl_center[0]/width, -.24, .24)
        ox, oy = (0., 0.) if pad is None else pad
        x = distance*np.cos(swirl) + fade*(cx + ox)
        y = distance*np.sin(swirl) + fade*oy
    d = polar_vectors(np.hypot(x, y), np.arctan2(y, x))
    if tie_anchors:
        # Smoothly sweep side/rear crown strands toward same-hemisphere twin-tail or braid tie-ins.
        for anc in tie_anchors:
            side = anc["side"]
            a_dir = unit(anc["anchor"])
            a_th, _, _ = spherical(a_dir)
            d_th, _, _ = spherical(d)
            same_hemi = quintic((d[..., 1] * side - .04) / .24)
            not_fore = quintic((.42 - d[..., 0]) / .38)
            progress_w = quintic((d_th - .24) / .50) * (1. - .55 * quintic((d_th - float(a_th) - .35) / .45))
            strength = .56 if anc["kind"] == "TAIL" else .40
            w = strength * same_hemi * not_fore * progress_w
            d = unit(d + w[..., None] * (a_dir - d))
    return d


def _connected_canopy(analysis, config, random, layer, skin, turn_rate, tie_anchors=()):
    """Offer zero-crater parted/whorl combed crown sweeps with silky ribbon texture."""
    crown, scalp = analysis.cranial_canopy, analysis.scalp
    count, n = len(random), config.points_per_strand
    part = analysis.parting_profile
    linear = part.detected_mode != "WHORL"
    width = analysis.crown_relief.crest
    edges = np.linspace(-np.pi, np.pi, 145)
    mids = .5*(edges[:-1] + edges[1:])
    rail_fill = (1. + 1.15*abs(np.sin(mids)) + .35*np.cos(mids)**2) if linear else 1.
    # Balanced rear-vs-front angular distribution so back crowns are full and lush.
    density = rail_fill * (1. + .16*quintic((np.cos(mids) + .1)/.9))
    cdf = np.r_[0., np.cumsum(density)]
    lane = np.interp((np.arange(count) + random[:, 0]) / count, cdf/cdf[-1], edges)
    if linear:
        pad_2d = random[:, 6:7]
        pad_1d = random[:, 6]
    else:
        pad_r = .082 * np.sqrt(random[:, 6])
        pad_a = 2.*np.pi*random[:, 7]
        ox, oy = pad_r*np.cos(pad_a), pad_r*np.sin(pad_a)
        pad_2d = (ox[:, None], oy[:, None])
        pad_1d = (ox, oy)

    probe_s = np.linspace(.02, 2.55, 48)[None, :]
    probe_d = _comb_directions(probe_s, lane[:, None], crown, part, width, turn_rate, pad_2d, tie_anchors)
    pt, pp, _ = spherical(probe_d)
    _, psup = crown.surface.sample(pt, pp)
    pallow, _ = crown.limits(pp)
    pok = (psup > .31) & (pt < pallow - .020)
    bad_after = ~pok & (probe_s > .18)
    first_bad = np.where(bad_after.any(axis=1), np.argmax(bad_after, axis=1), probe_s.shape[1])
    max_reach = probe_s[0, np.maximum(first_bad - 1, 0)]

    near_face = quintic((np.cos(lane) + .14) / .83)
    t = np.linspace(0., 1., n)[None, :]
    feather = random[:, 3] < config.tip_feather_fraction
    short = .63 + .20*near_face
    length = short + (.98 - short) * random[:, 4]**.51
    length = np.where(feather, .955 + .035*random[:, 4], length)
    end = np.maximum(max_reach - .025, .10) * length
    # Dense plush roots all the way to the hairline part / filled whorl center.
    start = (.54 + .22*(1. - near_face))*random[:, 1]**(5.2 if linear else 3.8)
    start = np.clip(start, 0., np.maximum(.66*end, .012))
    max_span = min(1.52, (n - 1) * max(.042, 1.32/(n - 1)) / max(width, .25))
    start = np.maximum(start, end - (max_span + .15*random[:, 7]))
    # Undercoat + inner-mid seam floor: start tightly along the parting rail/whorl at full
    # roof height (never 8cm deep in shadow) so zero dark crater or end pinhole opens on any roof.
    seam_floor = (layer <= 1) & (random[:, 2] < (.72 if layer == 0 else .32)) & (start < .14)
    start = np.where(seam_floor, 0., np.maximum(start, .0004 if linear else 0.))
    back = (.024 + .036*random[:, 2]) * quintic(start / .12)
    root_s = np.maximum(.0002 if linear else 0., start - back)
    progress = np.linspace(0., 1., 2*n)
    s_path = start[:, None] + (end - start)[:, None]*progress
    # For linear parting seam-floor strands, start slightly across the centerline and behind
    # the front/back rail endpoints underneath so left/right & end fans seal the entire seam.
    if linear:
        cross_shingle = np.where(seam_floor[:, None], -.024 * (1. - quintic(progress / .16))[None, :], 0.)
        s_path = s_path + cross_shingle
    d = _comb_directions(s_path, lane[:, None], crown, part, width, turn_rate, pad_2d, tie_anchors)
    theta, phi, _ = spherical(d)
    root_dir = _comb_directions(root_s, lane, crown, part, width, turn_rate, pad_1d, tie_anchors)
    root_theta, root_phi, _ = spherical(root_dir)
    uv = scalp.polar_uv(root_theta, root_phi)
    roots = scalp.roots(uv)
    _, support = crown.surface.sample(theta, phi)
    surface, bed, _ = _connected_roof(analysis, skin, theta, phi)
    _, lo, hi, _, _, _, _ = _LAYERS[layer]
    depth = lo + (hi-lo)*random[:, 5]
    thickness = np.clip((surface - bed) * .62, .004, .072) * config.volume_loft
    roof = quintic((1.05-theta)/.44)
    inset = .010 - .008*roof + (1. - np.minimum(depth, 1.))[:, None]*thickness
    # Keep the seam floor flush just beneath the visible parting surface (3–5mm, never a dark abyss).
    inset = np.where(seam_floor[:, None], np.minimum(inset, .004 + .016*quintic(progress/.32)), inset)
    handoff = quintic((progress - .59)/.41)*quintic((theta - .82)/.35)
    inset += .016*handoff + .010*quintic((theta - 1.55)/.7)
    # Combed macro-ribbon relief so the crown reads as glossy layered hair locks, not a plastic helmet.
    ribbon_phase = 22. * lane[:, None] + 1.35 * progress
    ribbon_relief = .0034 * np.cos(ribbon_phase) * quintic(theta / .32) * (1. - .45 * quintic((theta - 1.15) / .45))
    shell = np.maximum(bed + .004, surface - inset + ribbon_relief * config.volume_loft)
    body = d*shell[..., None]
    if linear and abs(part.offset) > .005:
        near_part = (start < .18) & (body[:, 0, 2] > .15)
        if near_part.any():
            r_bed = np.linalg.norm(roots[near_part], axis=1)
            xy = body[near_part, 0, :2].copy()
            xy_r = np.linalg.norm(xy, axis=1)
            cap_xy = .86 * r_bed
            shrink = np.minimum(1., cap_xy / np.maximum(xy_r, 1e-8))
            xy *= shrink[:, None]
            z_root = np.sqrt(np.maximum(r_bed**2 - (xy**2).sum(axis=1), 1e-6))
            v_dir = unit(np.column_stack((xy, z_root)))
            vt, vp, _ = spherical(v_dir)
            new_uv = scalp.polar_uv(vt, vp)
            new_roots = scalp.roots(new_uv)
            sd_body = part.signed_distance(body[near_part, 0])
            sd_old = part.signed_distance(roots[near_part])
            sd_new = part.signed_distance(new_roots)
            improved = (sd_body * sd_new >= sd_body * sd_old) & (np.linalg.norm(body[near_part, 0] - new_roots, axis=1) < .16)
            if improved.any():
                idx = np.flatnonzero(near_part)[improved]
                uv[idx] = new_uv[improved]
                roots[idx] = new_roots[improved]
                root_dir[idx] = v_dir[improved]
    tangent = unit(body[:, 2] - body[:, 0])
    span = np.linalg.norm(body[:, 0] - roots, axis=1)[:, None]
    # Convex root-lift emergence: rise steeply along root_dir right up to surface height,
    # arching smoothly outward with ZERO sunken crater or pinch dimple!
    away_from_part = quintic(start / .14)[:, None]
    part_arch = (1. - away_from_part) * (.0055 + .0035*depth[:, None])
    first = roots + (.74 - .24*away_from_part)*span*unit(root_dir + (.03 + .18*away_from_part)*tangent)
    back_pull = np.minimum(.016 + .18*away_from_part*span, .38*span)
    last = body[:, 0] - (back_pull * away_from_part)*tangent + (part_arch - .005*away_from_part)*d[:, 0]
    v = np.linspace(0., 1., 11)[:-1, None]
    lead = ((1.-v)**3*roots[:, None] + 3.*v*(1.-v)**2*first[:, None] +
            3.*v**2*(1.-v)*last[:, None] + v**3*body[:, :1])
    p = np.concatenate((lead, body), axis=1)
    # Only gently smooth the buried lead shaft below the roof; keep body[:, 0:] pinned at full height!
    p[:, 1:9] = .60*p[:, 1:9] + .20*(p[:, :8] + p[:, 2:10])
    arc = np.column_stack((np.zeros(count), np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2), axis=1)))
    p = np.stack([np.column_stack([np.interp(t[0]*s[-1], s, q) for q in shape.T]) for s, shape in zip(arc, p)])
    side = unit(np.cross(np.gradient(p, axis=1), unit(p)))
    # Combed ribbon lateral clumping signal matching the 22 macro-ribbons.
    clump_sig = -.26 * np.sin(22. * lane[:, None] + 1.35 * t) * quintic(t / .24) * (1. - .35 * t)
    allowed, _ = crown.limits(phi)
    good = ((support > .29) & (theta < allowed - .012)).all(axis=1) & ((end - start) > .06)
    speed = np.linalg.norm(np.diff(p, axis=1), axis=2)
    good &= speed.max(axis=1) < max(.047, 1.45/(n-1))
    return p, uv, side, good, depth, feather, clump_sig


def _synthesize_connected(analysis, config):
    rng = np.random.default_rng(config.seed)
    paths, skipped, excluded, undersized = _cascade_guides(analysis, config.seed)
    locks = _coherent_locks(paths)
    cap_skin = _connected_crown_field(analysis) if analysis.cranial_canopy is not None else None
    tie_anchors = _connected_tie_anchors(analysis)
    tail_components = {c for a in tie_anchors if a["kind"] == "TAIL" for c in a["components"]}
    accepted, rejected = [], []
    tail_candidates = []
    for lane in locks:
        if lane.component in tail_components and cap_skin is not None:
            tail_candidates.append(lane)
            continue
        route = _connected_lock(lane, analysis, config)
        if route is None:
            rejected.append(lane)
        else:
            accepted.append(route)
    if tail_candidates:
        tie_routed = _tie_confluence_routes(list(enumerate(tail_candidates)), tie_anchors, analysis, cap_skin, config)
        routed_idx = {i for i, _ in tie_routed}
        accepted.extend(route for _, route in tie_routed)
        for i, lane in enumerate(tail_candidates):
            if i not in routed_idx:
                route = _connected_lock(lane, analysis, config)
                if route is not None:
                    accepted.append(route)
                else:
                    rejected.append(lane)
    grafts = _graft_surface_routes(rejected, accepted, analysis, config)
    accepted.extend(route for _, route in grafts)
    if not accepted:
        raise ValueError("No source routes pass local scalp and surface support; supply an aligned head")
    braided = _braided_surface_bank(analysis, config, accepted, skin=cap_skin)
    braid_start = len(accepted)
    plait_bundles = np.r_[np.full(braid_start, -1, np.int32), np.asarray([b for _, b, _ in braided], np.int32)]
    accepted.extend(route for route, _, _ in braided)
    caps, areas = _coverage_lanes(analysis, config)
    cap_share = config.cranial_share if caps else 0.
    count, n, scale = config.strand_count, config.points_per_strand, analysis.frame.scale_to_canon
    halo = config.halo_layer_fraction
    budgets = _allocate(count, (*((1. - halo) * np.array((.28, .36, .26)) / .90), halo))
    reserve = _allocate(round(count*cap_share), budgets) if cap_share else np.zeros(4, dtype=int)
    allocated = [np.empty(0, dtype=np.intp) for _ in budgets]
    if caps:
        preliminary = _scalp_coverage(analysis, np.stack([r[0] for r in accepted]))
        expected = preliminary.sum() * areas / max(areas.sum(), 1e-12)
        exposure = _scalp_coverage(analysis, np.stack([c[0] for c in caps]), per_curve=True)
        missing = (areas > 0.) & (preliminary < .20 * expected) & (exposure.max(axis=0) > .0005)
        missing_cells = np.flatnonzero(missing)[np.argsort(-areas[missing], kind="stable")]
        compulsory = np.array(list(dict.fromkeys(exposure[:, missing_cells].argmax(axis=0))))[:reserve.sum()]
        compulsory = compulsory.astype(np.intp)
        baseline = _allocate(len(compulsory), reserve) if len(compulsory) else np.zeros(4, dtype=int)
        allocated = np.split(compulsory, np.cumsum(baseline)[:-1])
    routes, uv, comp, weights = zip(*accepted)
    bank = np.stack(routes)
    root_uv = np.asarray(uv)
    component = np.asarray(comp, dtype=np.int32)
    bank = _confluent_parent_trunks(bank, weights, component, plait_bundles, tail_components, analysis)
    trees = {g.component: g.local_tree for g in locks}
    section_telemetry = {}
    route_tier = _foreground_tier(bank[:braid_start], analysis.crown_relief).astype(np.int32)
    smooth_foreground = route_tier != _BODY
    native_ribbons = tuple(
        ribbon for patch in analysis.volumetric_patches
        if (ribbon := recover_ribbon(patch)) is not None
    )
    plait_components = {component for profile in analysis.side_plaits for component in profile.components}
    native_for_route = [None] * braid_start
    used_native = set()
    sections = []
    for index, (path, c) in enumerate(zip(bank[:braid_start], component[:braid_start])):
        measured = _connected_section(path, trees.get(c, analysis.hair_tree), analysis, section_telemetry)
        donor = None
        native_candidate = smooth_foreground[index] or (
            float(path[:, 2].max()) > -.05 and float(np.median(path[:, 0])) > -.22
        )
        if (native_candidate and c not in plait_components and c not in tail_components):
            donor = _match_volumetric_ribbon(
                path, route_tier[index], native_ribbons, analysis=analysis,
                side_plaits=analysis.side_plaits, used=used_native)
            if donor is not None:
                native_for_route[index] = donor
                used_native.add(id(donor))
        sections.append(_smooth_volumetric_section(path, measured, donor) if smooth_foreground[index] else measured)
    sections.extend(_connected_plait_section(route[0], profile, analysis, b) for route, b, profile in braided)
    offsets, depths, across, area = map(np.stack, zip(*sections))
    weights = _connected_volume_weights(bank, area, weights, plait_bundles, analysis, component)
    if not caps:
        cap_skin = None
    turn_rate = _connected_exit_field(bank[:braid_start], analysis) if caps else None
    # Preserve the local scalp ports and measured branch centerlines; the
    # extra dimensions are a cross-section, not a replacement route.
    if caps:
        bank = np.concatenate((bank, np.stack([c[0] for c in caps])))
        root_uv = np.concatenate((root_uv, np.stack([c[1] for c in caps])))
        component = np.r_[component, np.full(len(caps), CANOPY_COMPONENT, dtype=np.int32)]
        plait_bundles = np.r_[plait_bundles, np.full(len(caps), -1, dtype=np.int32)]
        zero = np.zeros((len(caps), n, len(_SECTION_COLUMNS), 3))
        offsets = np.concatenate((offsets, zero))
        depths = np.concatenate((depths, zero))
        cap_side = np.stack([_transport(c[0])[1] for c in caps])
        across = np.concatenate((across, cap_side))
    tier = _foreground_tier(bank, analysis.crown_relief, component == CANOPY_COMPONENT).astype(np.int32)
    zpath = bank[..., 2]
    crest = analysis.crown_relief.crest
    accent = (zpath.max(axis=1) > crest + .059) & (zpath[:, -1] > crest - .105)
    face, barycentric = analysis.scalp.pins(root_uv)
    root_vertices = analysis.scalp.faces[face]
    scalp_xyz = analysis.scalp.vertices[root_vertices] / scale
    scalp_uv = analysis.scalp.uv[root_vertices]
    progress = np.linspace(0., 1., n)[None, :]
    launch = quintic(progress/.29)
    margin = config.head_clearance_mm * .001
    native_bridge = max(3, min(7, n // 5))
    # Keep one final allocation for the requested strand budget. Per-batch
    # temporaries stay bounded by _BATCH instead of multiplying a 96k x 56
    # point peak through repeated list concatenation.
    positions = np.empty((count, n, 3), dtype=np.float32)
    radii = np.empty((count, n), dtype=np.float32)
    roots = np.empty((count, 2), dtype=np.float32)
    layers = np.empty(count, dtype=np.int32)
    depth = np.empty(count, dtype=np.float32)
    ids = np.empty(count, dtype=np.intp)
    dye = np.empty((count, n), dtype=np.float32)
    clumps = np.empty((count, n, 3), dtype=np.float32)
    room = np.empty((count, n), dtype=np.float32)
    feathers = np.empty(count, dtype=bool)
    spread = np.empty((count, n, 3), dtype=np.float32)
    finish = np.empty((count, n), dtype=np.float32)
    cursor = 0
    native_volumetric_strands = 0
    native_volumetric_fallbacks = 0
    for i, budget in enumerate(budgets):
        quotas = _allocate(budget - reserve[i], weights)
        a = np.repeat(np.arange(len(accepted)), quotas)
        extra = reserve[i] - len(allocated[i])
        lanes = rng.random((extra, 8)) if extra else None
        if extra:
            canopy_parts = []
            for canopy_start in range(0, extra, _BATCH):
                canopy_parts.append(_connected_canopy(
                    analysis, config, lanes[canopy_start:canopy_start + _BATCH],
                    i, cap_skin, turn_rate, tie_anchors))
            cp, cuv, ca, good, cz, cf, cclump = tuple(
                np.concatenate(parts, axis=0) for parts in zip(*canopy_parts))
            valid = np.flatnonzero(good)
            if len(valid):
                fallback = valid[rng.integers(0, len(valid), size=extra)]
                keep = np.where(good, np.arange(extra), fallback)
            else:
                lanes = None
        fill = np.arange(extra, dtype=np.intp) % len(caps) if extra else np.empty(0, np.intp)
        b = len(accepted) + np.r_[allocated[i], fill]
        ix = np.r_[a, b]
        rank = np.r_[np.arange(len(a)) - np.repeat(np.cumsum(quotas) - quotas, quotas), np.zeros(len(b))]
        for start in range(0, len(ix), _BATCH):
            sl = slice(start, start + _BATCH)
            use = ix[sl]
            m = len(use)
            rand = rng.random((m, 8))
            native_mask = np.zeros(m, dtype=bool)
            native_points = np.empty((m, n, 3), dtype=np.float64)
            native_uv = np.empty((m, 2), dtype=np.float64)
            native_radius = np.empty((m, n), dtype=np.float64)
            native_clump = np.empty((m, n, 3), dtype=np.float64)
            native_allowance = np.empty((m, n), dtype=np.float64)
            native_depth = np.empty(m, dtype=np.float64)
            native_feather = np.empty(m, dtype=bool)
            native_ombre = np.empty((m, n), dtype=np.float64)
            for route_index in np.unique(use):
                route_index = int(route_index)
                if route_index >= len(native_for_route):
                    continue
                ribbon = native_for_route[route_index]
                if ribbon is None:
                    continue
                rows = np.flatnonzero(use == route_index)
                try:
                    values = _make_lock(ribbon, i, len(rows), rng, analysis, config, native_bridge,
                                        int(tier[route_index]))
                except ValueError:
                    # The connected route remains the verified fallback when a
                    # randomized native lane cannot satisfy the same clearance contract.
                    native_volumetric_fallbacks += len(rows)
                    continue
                pts_c = values[0] / scale
                if not accent[route_index] and float(pts_c[..., 2].max()) > max(float(bank[route_index, :, 2].max()), crest) + .032:
                    native_volumetric_fallbacks += len(rows)
                    continue
                native_mask[rows] = True
                native_points[rows] = pts_c
                native_uv[rows] = values[1]
                native_radius[rows] = values[2]
                native_clump[rows] = values[3] / scale
                native_allowance[rows] = values[4] / scale
                native_depth[rows] = values[5]
                native_feather[rows] = values[6]
                native_ombre[rows] = values[7]
                native_volumetric_strands += len(rows)
            _, low, high, _, _, _, fiber = _LAYERS[i]
            z = low + (high - low)*rand[:, 0]
            sector = (rank[sl] + rand[:, 1]) / np.r_[quotas, np.ones(len(caps))][use]
            regular_lock = plait_bundles[use] < 0
            fg_lock = regular_lock & (tier[use] != _BODY)
            edge_dist = 2.*sector - 1.
            width_exp = np.where(fg_lock, 1.08, 1.24)
            feathered_width = .50 + .50*np.sign(edge_dist)*abs(edge_dist)**width_exp
            column = np.where(regular_lock, feathered_width, sector)
            u = (.026 + .948*column) * (len(_SECTION_COLUMNS)-1)
            j = u.astype(np.intp)
            mix = (u-j)[:, None, None]
            a0, a1 = offsets[use, :, j], offsets[use, :, j+1]
            d0, d1 = depths[use, :, j], depths[use, :, j+1]
            lateral = a0 + mix*(a1-a0)
            inward = d0 + mix*(d1-d0)
            vertical = (.10 + .84*(1. - z)) * (1. - .29*abs(2.*sector - 1.)**2)
            vertical = np.minimum(vertical * config.volume_loft, .96)
            tuck_gain = np.where(fg_lock, .38, .44)
            tuck_start = np.where(fg_lock, .78, .66)[:, None]
            tuck = tuck_gain[:, None] * quintic((progress - tuck_start) / (1. - tuck_start))
            window = launch * (1. - regular_lock[:, None]*tuck)
            offset = (lateral - vertical[:, None, None]*inward)*window[..., None]
            base = bank[use]
            p = base + offset
            reference_step = np.linalg.norm(np.diff(base, axis=1), axis=2).max(axis=1)
            for _ in range(3):
                spans = np.diff(p, axis=1)
                tangents = unit(spans)
                bad = (np.min((tangents[:, :-1]*tangents[:, 1:]).sum(axis=-1), axis=1) < -.23)
                bad |= np.linalg.norm(spans, axis=-1).max(axis=1) > np.maximum(.049, 1.15*reference_step)
                if not bad.any():
                    break
                offset[bad] *= .55
                p[bad] = base[bad] + offset[bad]
            triangle_sample = rand[:, 5:8] / rand[:, 5:8].sum(axis=1, keepdims=True)
            pin = barycentric[use] + .28*(triangle_sample - barycentric[use])
            root = np.einsum("ij,ijk->ik", pin, scalp_xyz[use])
            uv_sample = np.einsum("ij,ijk->ik", pin, scalp_uv[use])
            if fg_lock.any():
                shift = lateral[fg_lock, min(5, n - 1)] * .50
                shift_norm = np.linalg.norm(shift, axis=1, keepdims=True)
                shift *= np.minimum(1., .018 / np.maximum(shift_norm, 1e-8))
                cand = root[fg_lock] + shift
                ct, cp_ang, _ = spherical(cand)
                _, crim = analysis.cranial_canopy.limits(cp_ang) if analysis.cranial_canopy is not None else (None, polar_limit(cp_ang))
                ok_shift = ct < crim - .05
                if analysis.parting_profile.detected_mode != "WHORL":
                    sd0 = analysis.parting_profile.signed_distance(root[fg_lock])
                    sd1 = analysis.parting_profile.signed_distance(cand)
                    ok_shift &= (sd0 * sd1 >= 0.) | (abs(sd0) < .012)
                if ok_shift.any():
                    fg_idx = np.flatnonzero(fg_lock)[ok_shift]
                    new_uv = analysis.scalp.polar_uv(ct[ok_shift], cp_ang[ok_shift])
                    uv_sample[fg_idx] = new_uv
                    root[fg_idx] = analysis.scalp.roots(new_uv)
            p += (root - base[:, 0])[:, None] * (1. - quintic(progress/.20))[..., None]
            p[:, 0] = root
            feather = rand[:, 4] < config.tip_feather_fraction
            soft_edge = abs(edge_dist)**2 * regular_lock
            fg_pull = np.where(feather, .004, .008 if i >= 1 else .012)
            base_pull = np.where(fg_lock, fg_pull, np.where(feather, .006, .025))
            edge_pull = np.where(fg_lock, .010, .035)
            pull = (base_pull + edge_pull*soft_edge)*rand[:, 2]**.72
            t = (progress - pull[:, None]*quintic((progress-.55)/.45)) * (n-1)
            j = np.minimum(t.astype(np.intp), n-2)
            row = np.arange(m)[:, None]
            p = p[row, j] + (t-j)[..., None]*(p[row, j+1] - p[row, j])
            if cap_skin is not None:
                _recess_connected_launch(p, progress, analysis, cap_skin, accent[use])
            side = across[use].copy()
            cap_mask = np.arange(start, start+m) - (len(a) + len(allocated[i]))
            canopy_clump = None
            if lanes is not None and (mask := cap_mask >= 0).any():
                source = keep[cap_mask[mask]]
                p[mask], uv_sample[mask], side[mask] = cp[source], cuv[source], ca[source]
                z[mask], feather[mask] = cz[source], cf[source]
                canopy_clump = (mask, cclump[source])
            _keep_outside(p[:, 1:], analysis, margin + .001)
            if native_mask.any():
                # Restore the native lock after connected-only launch shaping;
                # its roots, lane path, and volumetric sculpt remain authoritative.
                p[native_mask] = native_points[native_mask]
                uv_sample[native_mask] = native_uv[native_mask]
                z[native_mask] = native_depth[native_mask]
                feather[native_mask] = native_feather[native_mask]
            length = np.linalg.norm(np.diff(p, axis=1), axis=-1)
            arc = np.column_stack((np.zeros(m), np.cumsum(length, axis=1)))
            arc /= np.maximum(arc[:, -1:], 1e-12)
            r0 = config.root_radius_mm * fiber * (1.24 + .32*rand[:, 2, None])
            r1 = config.tip_radius_mm * fiber * (1.04 + .32*rand[:, 3, None])
            taper = np.maximum(1. - arc**2.1, 0.)**1.24
            radius = (r1 + (r0-r1)*taper) * _cascade_radius_scale(
                scale, config.auto_scale_radius, p[..., 2])
            tip_thin = (np.full(m, .18) if i == len(_LAYERS) - 1 else
                        np.where(fg_lock, .035, .065))[:, None]
            edge_thin = (np.full(m, .10) if i == len(_LAYERS) - 1 else
                         np.where(fg_lock, .018, .035))[:, None]
            radius *= 1. - tip_thin*quintic((arc - .73)/.27)
            radius *= 1. - edge_thin*soft_edge[:, None]*quintic((arc - .18)/.51)
            if native_mask.any():
                radius[native_mask] = native_radius[native_mask]
            clear = np.clip(_solid_gap(analysis, p) - margin, 0., .016)
            amplitude = np.minimum(clear*.50, .0062) * quintic(arc/.19) * (1. - .86*arc**4)
            finish_profile = np.linalg.norm(offsets[use, :, -1] - offsets[use, :, 0], axis=-1)
            finish_profile += 1.5 * np.linalg.norm(depths[use, :, len(_SECTION_COLUMNS)//2], axis=-1)
            measured_finish = np.clip(finish_profile / .060, 0., 1.)
            measured_finish = np.clip(.02 + .12 * measured_finish, .02, .16)
            if i == len(_LAYERS) - 1:
                measured_finish *= .55
            measured_finish *= np.where(fg_lock[:, None], .72, 1.)
            # Native recovered foreground ribbons already have a volumetric
            # lane envelope. Do not flatten them back into measured sheets.
            measured_finish = np.where(fg_lock[:, None], 0., measured_finish)
            positions[cursor:cursor + m] = p.astype(np.float32)
            radii[cursor:cursor + m] = radius.astype(np.float32)
            roots[cursor:cursor + m] = uv_sample.astype(np.float32)
            layers[cursor:cursor + m] = i
            depth[cursor:cursor + m] = z.astype(np.float32)
            feathers[cursor:cursor + m] = feather
            ids[cursor:cursor + m] = use
            dye[cursor:cursor + m] = arc.astype(np.float32)
            if native_mask.any():
                dye[cursor:cursor + m][native_mask] = native_ombre[native_mask].astype(np.float32)
            # Plush cohesive bangs (gentle late tip gather), silky wave ripples, and crisp braid sub-strands.
            gather = -edge_dist[:, None] * (.16 * (1. - .45*feather[:, None])) * quintic((arc - .52)/.48)
            braid_rib = .34 * np.sin(14.*sector[:, None]) * np.sin(np.pi*arc)
            ripple = .20 * np.sin(9.*sector[:, None]) * np.sin(np.pi*arc)**2
            clump_wave = np.where(fg_lock[:, None], gather, np.where(regular_lock[:, None], ripple, braid_rib))
            if canopy_clump is not None:
                cmask, cwave = canopy_clump
                clump_wave[cmask] = cwave
            clumps[cursor:cursor + m] = (side * (amplitude*clump_wave)[..., None]).astype(np.float32)
            room[cursor:cursor + m] = amplitude.astype(np.float32)
            spread_gain = np.where(fg_lock, .76, np.where(regular_lock, 1., .68))[:, None, None]
            spread[cursor:cursor + m] = (side * amplitude[..., None] * spread_gain).astype(np.float32)
            finish[cursor:cursor + m] = measured_finish.astype(np.float32)
            if native_mask.any():
                clumps[cursor:cursor + m][native_mask] = native_clump[native_mask].astype(np.float32)
                room[cursor:cursor + m][native_mask] = native_allowance[native_mask].astype(np.float32)
                spread[cursor:cursor + m][native_mask] = 0.
                finish[cursor:cursor + m][native_mask] = 0.
            cursor += m
    if cursor != count:
        raise RuntimeError(f"Connected strand allocation mismatch: wrote {cursor}, expected {count}")
    p, radius, uv, layer, ombre, clump, allowance, lateral = positions, radii, roots, layers, dye, clumps, room, spread
    visits = _scalp_coverage(analysis, p)
    measured = areas > 0.
    component_area = {}
    for patch in analysis.patches:
        component_area[patch.component] = component_area.get(patch.component, 0.) + patch.area
    resolved_components = {int(c) for c in comp}
    unresolved_components = (set(skipped) |
                            (set(component_area) - resolved_components))
    unresolved_area = float(sum(component_area.get(c, 0.) for c in unresolved_components))
    total_source_area = float(sum(component_area.values()))
    unresolved_fraction = unresolved_area / max(total_source_area, 1e-12)
    stats = dict(source_ribbons=len(accepted), raw_flow_paths=len(paths), flow_clusters=len(locks),
                 spatial_ribbons=len(accepted), bridge_points=0, cranial_parents=int(reserve.sum()), contact_routes=len(grafts),
                 braid_flow_paths=len(braided), tie_anchors=len(tie_anchors),
                 native_volumetric_candidates=len(native_ribbons),
                 native_volumetric_routes=sum(ribbon is not None for ribbon in native_for_route),
                 native_volumetric_strands=int(native_volumetric_strands),
                 native_volumetric_fallback_strands=int(native_volumetric_fallbacks),
                 section_width_p50=float(np.median(np.linalg.norm(offsets[:len(accepted), 1:-1, -1] -
                                                                   offsets[:len(accepted), 1:-1, 0], axis=-1))),
                 section_depth_p50=float(np.median(np.linalg.norm(depths[:len(accepted), 1:-1, len(_SECTION_COLUMNS)//2],
                                                                  axis=-1))),
                 layer_counts=dict(zip((r[0] for r in _LAYERS), budgets.tolist())), face_trimmed_strands=0,
                 unrouted_detached_components=sorted(skipped), excluded_facial_slivers=sorted(excluded),
                  undersized_components=sorted(undersized), unresolved_components=sorted(unresolved_components),
                  unresolved_component_area=unresolved_area,
                  unresolved_component_area_fraction=unresolved_fraction,
                  section_initial_hit_rows=int(section_telemetry.get("initial_hits", 0)),
                  section_fallback_rows=int(section_telemetry.get("fallback_rows", 0)),
                  section_invalid_rows=int(section_telemetry.get("invalid_rows", 0)),
                  section_fallback_rate=float(section_telemetry.get("fallback_rows", 0) /
                                              max(section_telemetry.get("rows", 0), 1)),
                 supported_scalp_cells=int(measured.sum()),
                 uncovered_scalp_area_fraction=float(areas[measured & (visits <= .0005)].sum() / max(areas.sum(), 1e-12)))
    tiers = tier[ids]
    gain = _tier_finish(p, tiers, analysis.crown_relief, allowance, clump, lateral, None, connected=True)
    return StrandData(p*scale, uv, radius, clump*scale, allowance*scale, layer, depth, feathers,
                      rng.random(count, dtype=np.float32), rng.random(count, dtype=np.float32), component[ids], ombre,
                      stats, ribbon_spread=lateral*scale, ribbon_finish=finish,
                      flyaway_gain=gain, foreground_tier=tiers,
                      braid_bundle=plait_bundles[ids] if braided else None)


def _synthesize_parents(analysis: SourceAnalysis, config: GroomConfig):
    count, points = config.strand_count, config.points_per_strand
    if not 2000 <= count <= 180000 or not 12 <= points <= 64:
        raise ValueError("Expected 2,000-180,000 strands with 12-64 points each")
    if not 0. <= config.cranial_share <= .65:
        raise ValueError("Cranial canopy share must be between zero and 65 percent")
    if analysis.updo is not None:
        return _synthesize_updo(analysis, config)
    if analysis.gathered_crown is not None:
        return _synthesize_gathered(analysis, config)
    if analysis.flow_mode == "CONNECTED":
        return _synthesize_connected(analysis, config)
    bridge = max(3, min(7, points // 5))
    skipped, excluded, undersized, unresolved = [], [], [], set()
    if analysis.cascade:
        guides, skipped, excluded, undersized = _cascade_guides(analysis, config.seed)
        ribbons = [r for guide in guides if (r := _prepare_cascade(guide, analysis, config, points - bridge)) is not None]
        unresolved = {g.component for g in guides} - {r.component for r in ribbons}
        spatial_count = len(ribbons)
    else:
        ribbons = [r for p in analysis.patches if (r := recover_ribbon(p)) is not None]
        spatial_count = sum(r.spatial for r in ribbons)
    if not ribbons:
        raise ValueError("No exterior hair patches provide continuous ribbon flow")
    weights = [r.weight for r in ribbons]
    layered = analysis.cranial_canopy is not None
    primary_skin = _primary_skin(analysis) if analysis.cascade and layered else None
    if analysis.cascade:
        bank = tuple(np.stack([getattr(r, k) for r in ribbons])
                     for k in ("body", "lateral", "width_neg", "width_pos", "sink", "arc"))
        components = np.array([r.component for r in ribbons], np.int32)
        hems = np.array([r.hem for r in ribbons])
        accents = np.array([r.accent for r in ribbons])
        sheets = np.array([r.sheet for r in ribbons])
        skins = np.array([r.measured_skin for r in ribbons])
        local_launch = np.array([r.local_launch for r in ribbons])
        if layered:
            weights = np.array(weights) * np.array([r.sheet_weight for r in ribbons])
    source_count = len(ribbons)
    if analysis.cascade:
        guide_tiers = _foreground_tier(bank[0], analysis.crown_relief, accents | local_launch)
    else:
        spines = np.stack([r.sections[:, len(_ACROSS)//2, 1] for r in ribbons])
        guide_tiers = _foreground_tier(spines, analysis.crown_relief)
        guide_tiers = np.array([_FRINGE if r.role == 'bang' else _CHEEK if r.role == 'face' else t
                                for r, t in zip(ribbons, guide_tiers)])

    halo = config.halo_layer_fraction
    budgets = _allocate(count, (*((1. - halo) * np.array((.28, .36, .26)) / .90), halo))
    canopy_budgets = np.zeros(4, dtype=int)
    if layered:
        canopy_budgets = _allocate(round(count * config.cranial_share), budgets * np.array((1.16, 1.06, .88, .62)))
    layers = np.repeat(np.arange(4, dtype=np.int32), budgets)
    shape = count, points
    positions = np.empty((*shape, 3), np.float32)
    clump = np.empty_like(positions)
    radius = np.empty(shape, np.float32)
    allowance = np.empty_like(radius)
    ombre = np.empty_like(radius)
    uv = np.empty((count, 2), np.float32)
    depth = np.empty(count, np.float32)
    feather = np.empty(count, np.bool_)
    component = np.empty(count, np.int32)
    tier = np.zeros(count, np.int32)
    spread = np.zeros_like(positions) if layered else None
    finish = np.zeros(shape, np.float32) if layered else None
    outward = np.zeros(shape, np.float32) if layered else None
    rng = np.random.default_rng(config.seed)
    cursor = 0
    reallocated = 0
    launch_retries = 0
    support_slots = []
    for i, budget in enumerate(budgets):
        if analysis.roof_fill:
            remaining = int(canopy_budgets[i])
            if remaining:
                support_slots.append((i, np.arange(cursor, cursor + remaining)))
                component[cursor:cursor + remaining] = CANOPY_COMPONENT
                cursor += remaining
            source_budget = int(budget) - remaining
            for r, n, role in zip(ribbons, _allocate(source_budget, weights), guide_tiers):
                for start in range(0, n, _BATCH):
                    step = min(n - start, _BATCH)
                    sl = slice(cursor, cursor + step)
                    positions[sl], uv[sl], radius[sl], clump[sl], allowance[sl], depth[sl], feather[sl], ombre[sl] = _make_lock(
                        r, i, step, rng, analysis, config, bridge, role
                    )
                    component[sl] = r.component
                    tier[sl] = role
                    cursor += step
            continue
        if analysis.cascade:
            outputs = positions, uv, radius, clump, allowance, depth, feather, ombre
            remaining = int(canopy_budgets[i])
            if remaining:
                support_slots.append((i, np.arange(cursor, cursor + remaining)))
                component[cursor:cursor + remaining] = CANOPY_COMPONENT
                cursor += remaining
            # The quota comes from regular source layers, not from the high
            # projecting accent. Give its narrow silhouette its prior density.
            regular = _allocate(int(budget), weights)
            detail = regular.copy()
            if remaining:
                keep = accents if regular[accents].sum() < budget - remaining else np.zeros_like(accents)
                detail[~keep] = _allocate(int(budget - remaining - regular[keep].sum()), np.asarray(weights)[~keep])
            ids = np.repeat(np.arange(len(ribbons)), detail)
            rejected = []
            accepted_by_guide = np.zeros(len(ribbons), dtype=np.int32)
            outputs = positions, uv, radius, clump, allowance, depth, feather, ombre
            for start in range(0, len(ids), _BATCH):
                batch = ids[start:start + _BATCH]
                sl = slice(cursor, cursor + len(batch))
                values, lateral, blend, lift, accessory_clear, launch_clear = _make_cascade(
                    bank, batch, components, hems, i, rng, analysis, config, bridge, accents, sheets, skins, local_launch, primary_skin, guide_tiers
                )
                launch_retries += np.count_nonzero(~launch_clear)
                clear = accessory_clear & launch_clear
                for out, data in zip(outputs, values):
                    out[sl] = data
                if layered:
                    spread[sl], finish[sl] = lateral, blend
                    outward[sl] = lift
                component[sl] = components[batch]
                tier[sl] = guide_tiers[batch]
                rejected.extend(cursor + np.flatnonzero(~clear))
                np.add.at(accepted_by_guide, batch[clear], 1)
                cursor += len(batch)
            # Resample whole strands from paths of the same component and depth layer.
            pending = np.asarray(rejected, dtype=np.intp)
            def pool(mask):
                indices = np.flatnonzero(mask & (accepted_by_guide > 0))
                # Accepted mass estimates the feasible share of the original
                # area distribution; one lucky sample is not a high-yield lane.
                probability = accepted_by_guide[indices]
                return indices, probability / probability.sum() if len(indices) else probability

            candidates = {comp: pool(components == comp) for comp in np.unique(components)}
            layer_candidates = pool(np.ones(len(ribbons), dtype=bool))
            if len(pending) and not len(layer_candidates[0]):
                raise ValueError(f"No collision-free, forward launch in layer {_LAYERS[i][0]}")
            for attempt in range(12):
                if not len(pending):
                    break
                next_pending = []
                for part in np.array_split(pending, (len(pending) + _BATCH - 1) // _BATCH):
                    batch = np.empty(len(part), dtype=np.intp)
                    for comp in np.unique(component[part]):
                        mask = component[part] == comp
                        local = candidates[comp]
                        indexes, probability = local if len(local[0]) and attempt < 8 else layer_candidates
                        batch[mask] = rng.choice(indexes, mask.sum(), p=probability)
                    values, lateral, blend, lift, accessory_clear, launch_clear = _make_cascade(
                        bank, batch, components, hems, i, rng, analysis, config, bridge, accents, sheets, skins, local_launch, primary_skin, guide_tiers
                    )
                    launch_retries += np.count_nonzero(~launch_clear)
                    clear = accessory_clear & launch_clear
                    for out, data in zip(outputs, values):
                        out[part[clear]] = data[clear]
                    accepted = part[clear]
                    if layered:
                        spread[accepted], finish[accepted] = lateral[clear], blend[clear]
                        outward[accepted] = lift[clear]
                    new_component = components[batch[clear]]
                    reallocated += np.count_nonzero(component[accepted] != new_component)
                    component[accepted] = new_component
                    tier[accepted] = guide_tiers[batch[clear]]
                    next_pending.extend(part[~clear])
                pending = np.asarray(next_pending, dtype=np.intp)
            if len(pending):
                raise ValueError(f"No collision-free, forward launch for {len(pending)} strands in layer {_LAYERS[i][0]}")
            continue
        for r, n, role in zip(ribbons, _allocate(int(budget), weights), guide_tiers):
            for start in range(0, n, _BATCH):
                step = min(n - start, _BATCH)
                sl = slice(cursor, cursor + step)
                positions[sl], uv[sl], radius[sl], clump[sl], allowance[sl], depth[sl], feather[sl], ombre[sl] = _make_lock(
                    r, i, step, rng, analysis, config, bridge, role
                )
                component[sl] = r.component
                tier[sl] = role
                cursor += step

    if support_slots:
        coverage, drape_skin = _outer_sheet_coverage(positions[component != CANOPY_COMPONENT], analysis)
        outputs = positions, uv, radius, clump, allowance, depth, feather, ombre
        for i, pending in support_slots:
            for _ in range(16):
                if not len(pending):
                    break
                unplaced = []
                for slots in np.array_split(pending, (len(pending) + _BATCH - 1) // _BATCH):
                    values, lateral, clear = _make_canopy(len(slots), i, rng, analysis, config, coverage, drape_skin,
                                                         primary_skin)
                    good = slots[clear]
                    for out, data in zip(outputs, values):
                        out[good] = data[clear]
                    spread[good] = lateral[clear]
                    finish[good] = 1.
                    unplaced.extend(slots[~clear])
                pending = np.asarray(unplaced, dtype=np.intp)
            if len(pending):
                raise ValueError("Could not route the cranial undercoat with scalp and accessory clearance")

    stats = dict(source_ribbons=source_count, spatial_ribbons=spatial_count, bridge_points=bridge,
                 layer_counts=dict(zip((row[0] for row in _LAYERS), budgets.tolist())), face_trimmed_strands=0,
                 unrouted_detached_components=sorted(skipped), unresolved_components=sorted(unresolved),
                 excluded_facial_slivers=sorted(excluded), accessory_reallocated_strands=reallocated)
    if analysis.cascade:
        stats["rejected_launch_samples"] = int(launch_retries)
        stats["undersized_components"] = sorted(undersized)
        stats["cranial_parents"] = int(canopy_budgets.sum())
        stats["primary_guides"] = int(np.count_nonzero(components == 0))
        stats["sculpted_skin_guides"] = int(np.count_nonzero(skins))
    if analysis.roof_fill:
        stats["cranial_parents"] = int(canopy_budgets.sum())
        stats["cranial_roof_fill"] = True
    gain = _tier_finish(positions / analysis.frame.scale_to_canon, tier, analysis.crown_relief,
                        allowance, clump, spread, outward)
    return StrandData(positions, uv, radius, clump, allowance, layers, depth, feather,
                      rng.random(count, dtype=np.float32), rng.random(count, dtype=np.float32), component, ombre,
                      stats, spread, finish, outward, flyaway_gain=gain, foreground_tier=tier)


def _guide_regions(strands, analysis):
    names = ("Crown", "Fringe", "Nape", "Left Tail", "Right Tail", "Bun", "Hanging Braid", "Temple Braid",
             "Left Side Braid", "Right Side Braid")
    end = strands.positions[:, -1] / analysis.frame.scale_to_canon
    group = np.zeros(len(end), dtype=np.int32)
    tail = (end[:, 2] < -.35) & (np.abs(end[:, 1]) > .23)
    group[(end[:, 0] < -.13) & (end[:, 2] < -.14)] = 2
    group[tail] = np.where(end[tail, 1] >= 0., 3, 4)
    if strands.foreground_tier is not None:
        group[strands.foreground_tier == _FRINGE] = 1
    group[strands.component == CANOPY_COMPONENT] = 0
    if analysis.gathered_crown is not None and strands.attachment_component is not None:
        for attachment in analysis.gathered_crown.attachments:
            group[strands.attachment_component == attachment.component] = 3 if attachment.contact[1] >= 0. else 4
    if strands.updo_region is not None:
        group[strands.updo_region == _UPDO_COIL] = 5
        group[strands.updo_region == _UPDO_PLAIT] = 6
        group[strands.updo_region == _UPDO_TEMPLE] = 7
    elif strands.braid_bundle is not None:
        woven = strands.braid_bundle >= 0
        group[woven] = np.where(end[woven, 1] >= 0., 8, 9)
    return group, names


def _guide_candidate(parent, analysis, tree, n):
    """Re-sample an accepted parent; reject rather than straighten a sharp curl."""
    p = _arc_sample(parent, n)
    for i in range(4):
        step = np.diff(p, axis=0)
        dot = (unit(step[:-1]) * unit(step[1:])).sum(axis=1)
        if np.min(dot) > .20:
            break
        if i == 3:
            return None
        candidate = p.copy()
        candidate[1:-1] += .28 * (.5 * (p[:-2] + p[2:]) - p[1:-1])
        p = _arc_sample(candidate, n)
    step = np.diff(p, axis=0)
    length = np.linalg.norm(step, axis=1)
    if length.min() < 1e-5 or length.max() > 1.5 * length.min():
        return None
    samples = _route_samples(p)
    if analysis.head is not None and np.min(analysis.head.gap(samples)) < -1e-5:
        return None
    # Check actual scalp triangles, not the inner fitted proxy. Ignore only
    # the surface contact at knot zero and reject later intersections.
    _, normal, _, _ = tree.find_nearest(p[0])
    if np.dot(step[0], normal) < -1e-7:
        return None
    for a, d, length_i in zip(p[:-1], step, length):
        ray = d / length_i
        if tree.ray_cast(a + .00002*ray, ray, length_i - .00002)[0] is not None:
            return None
    if np.max(np.linalg.norm(p - _arc_sample(parent, n), axis=1)) > .027:
        return None
    return p


def _build_guides(strands, analysis, config):
    scale = analysis.frame.scale_to_canon
    scalp = analysis.scalp
    group, names = _guide_regions(strands, analysis)
    v = scalp.vertices / scale
    tree = BVHTree.FromPolygons(v.tolist(), scalp.faces.tolist(), all_triangles=True)
    faces = v[scalp.faces]
    area = .5 * np.linalg.norm(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1)
    area_by_cell = np.bincount(_cell_index(scalp.uv[scalp.faces].mean(axis=1)), weights=area, minlength=252)
    cells = _cell_index(strands.root_uv)
    preferred = np.argsort(abs(strands.depth - .58), kind="stable")
    keys = np.column_stack((group, cells))
    buckets = {}
    unique = set()
    alternates = []
    for parent in preferred.tolist():
        key = tuple(keys[parent])
        uv_key = key[0], *np.round(strands.root_uv[parent].astype(float), 5)
        if uv_key in unique:
            alternates.append(parent)
            continue
        unique.add(uv_key)
        buckets.setdefault(key, []).append(parent)
    slots = []
    for key, parents in sorted(buckets.items()):
        share = area_by_cell[key[1]] / sum((other[1] == key[1]) for other in buckets)
        for i, parent in enumerate(parents):
            slots.append(((i + .5) / max(share, 1e-9), parent))
    order = [p for _, p in sorted(slots)]
    # Reserve representation for small physical regions before distributing
    # the remaining guide budget by sampled scalp area.
    first = np.unique(group[order], return_index=True)[1]
    priority = [order[i] for i in sorted(first)]
    priority_set = set(priority)
    priority.extend(parent for parent in order if parent not in priority_set)
    priority.extend(alternates)
    guides, ids, widths, dye = [], [], [], []
    n = config.points_per_guide
    u = np.linspace(0., 1., n)
    for i in priority:
        p = strands.positions[i] / scale
        shape = _guide_candidate(p, analysis, tree, n)
        if shape is None:
            continue
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        arc /= arc[-1]
        widths.append(2.*np.interp(u, arc, strands.radius[i]))
        dye.append(np.interp(u, arc, strands.ombre_factor[i]))
        ids.append(i)
        guides.append(shape * scale)
        if len(guides) == config.guide_count:
            break
    if len(guides) < 150:
        raise ValueError(f"Only {len(guides)} clear, smooth physics guides; increase guide CVs or provide a fitted head")
    ids = np.asarray(ids, np.int32)
    uv = strands.root_uv[ids].copy()
    tri, bary = scalp.pins(uv)
    p = np.asarray(guides, np.float32)
    p[:, 0] = np.einsum("ij,ijk->ik", bary, scalp.vertices[scalp.faces[tri]])
    palette = np.array((config.root_color, config.mid_color, config.tip_color))
    sample = np.array((0., config.ombre_start, 1.))
    color = np.stack([np.interp(dye, sample, rgb) for rgb in palette.T], axis=-1)
    if analysis.guide_color_sampler is not None:
        color = analysis.guide_color_sampler(p)[0][..., :3]
    return GuideData(p, uv, group[ids], np.arange(len(ids), dtype=np.int32), np.asarray(widths, np.float32),
                     np.asarray(color, np.float32), tri, bary.astype(np.float32), ids, names)


def resolve_auto_budget(analysis: SourceAnalysis, config: GroomConfig) -> GroomConfig:
    """Derive strand, CV, guide, and cranial-share budgets purely from source mesh geometry."""
    if not config.auto_budget:
        return config
    patches = analysis.patches
    total_area = float(sum(p.area for p in patches))
    all_v = np.concatenate([p.vertices for p in patches]) if patches else np.zeros((1, 3))
    crest = float(analysis.crown_relief.crest)
    p95_drop = max(0., crest - float(np.quantile(all_v[:, 2], .05)))
    p95_reach = float(np.quantile(np.linalg.norm(all_v - (0., 0., crest * .4), axis=1), .95))
    length_metric = max(p95_drop, p95_reach)
    n_sig = sum(1 for p in patches if p.area >= .015)
    has_braids = bool(analysis.side_plaits) or (analysis.updo is not None and analysis.updo.hanging is not None)
    area_norm = float(np.clip((total_area - 1.8) / 6.5, 0., 1.))
    comp_bonus = float(np.clip((n_sig - 8) / 45., 0., 1.))
    braid_bonus = .12 if has_braids else 0.
    strand_count = int(1000 * round(np.clip(30000. + 48000. * area_norm + 12000. * comp_bonus + 8000. * braid_bonus,
                                            28000., 96000.) / 1000.))
    points_per_strand = int(2 * round(np.clip(16. + 19.5 * length_metric + (4. if has_braids else 0.), 24., 56.) / 2.))
    guide_count = int(10 * round(np.clip(180. + 140. * area_norm + 90. * comp_bonus + (40. if has_braids else 0.),
                                         150., 450.) / 10.))
    points_per_guide = points_per_strand
    # Estimate cranial canopy area share to total hair area.
    canopy_area = 0.
    for p in patches:
        tri = p.triangles
        c = tri.mean(axis=1)
        upper = (c[:, 2] > -.25) & (np.linalg.norm(c, axis=1) < .68)
        if upper.any():
            canopy_area += float(.5 * np.linalg.norm(
                np.cross(tri[upper, 1] - tri[upper, 0], tri[upper, 2] - tri[upper, 0]), axis=1).sum())
    cranial_ratio = canopy_area / max(total_area, 1e-8)
    cranial_share = round(float(np.clip(.14 + .20 * np.clip((cranial_ratio - .25) / .55, 0., 1.), .14, .34)), 3)
    return replace(
        config,
        strand_count=strand_count,
        points_per_strand=points_per_strand,
        guide_count=guide_count,
        points_per_guide=points_per_guide,
        cranial_share=cranial_share,
    )


def synthesize_strands(analysis: SourceAnalysis, config: GroomConfig):
    """Synthesize editable render parents and independent, solver-ready guides."""
    effective = resolve_auto_budget(analysis, config)
    budget_stats = dict(
        auto_budget=bool(config.auto_budget),
        effective_strand_count=int(effective.strand_count),
        effective_points_per_strand=int(effective.points_per_strand),
        effective_guide_count=int(effective.guide_count) if effective.generate_guides else 0,
        effective_guide_points=int(effective.points_per_guide) if effective.generate_guides else 0,
        effective_cranial_share=float(effective.cranial_share),
    )
    if not effective.generate_guides:
        strands = _synthesize_parents(analysis, effective)
        return replace(strands, stats={**strands.stats, **budget_stats})
    if not 150 <= effective.guide_count <= 450 or not 16 <= effective.points_per_guide <= 96:
        raise ValueError("Expected 150-450 guides with 16-96 points each")
    strands = _synthesize_parents(analysis, effective)
    guides = _build_guides(strands, analysis, effective)
    return replace(strands, guides=guides, stats={**strands.stats, **budget_stats, "guide_count": len(guides.positions)})
