"""Native-face strip atlas. Section geometry and reachability precede sampling."""

from __future__ import annotations

from dataclasses import dataclass, replace
from heapq import heapify, heappop, heappush

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .source_analysis import Patch, polar_limit, quintic, spherical, unit


ROWS = 48
LANES = 11


def arc_length(path):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def resample(path, count):
    s = arc_length(path)
    return np.column_stack([np.interp(np.linspace(0., s[-1], count), s, col) for col in path.T])


def fair(values, strength, limit=None):
    """Fair in index/arc space while preserving measured endpoints."""
    if len(values) <= 3:
        return values.copy()
    stencil = np.diff(np.eye(len(values)), n=2, axis=0)
    lap = strength * (stencil.T @ stencil)
    lap[1:-1, 1:-1] += np.eye(len(values)-2)
    a = values.reshape(len(values), -1)
    fit = a.copy()
    fit[1:-1] = np.linalg.solve(lap[1:-1, 1:-1], a[1:-1] - lap[1:-1, (0, -1)] @ a[[0, -1]])
    fit = fit.reshape(values.shape)
    if limit is not None:
        delta = fit - values
        fit = values + delta * np.minimum(1., limit / np.maximum(1e-10, np.linalg.norm(delta, axis=-1)))[..., None]
    return fit


def transport(path, preferred=None):
    """Rotation-minimizing frame, with a consistently oriented initial normal."""
    tangent = unit(np.gradient(path, axis=0))
    normal = np.zeros_like(path)
    ref = path[0] if preferred is None else preferred
    first = ref - tangent[0] * np.dot(tangent[0], ref)
    if np.linalg.norm(first) < 1e-6:
        first = np.cross(tangent[0], np.eye(3)[np.argmin(abs(tangent[0]))])
    normal[0] = unit(first)
    for i, (a, b) in enumerate(zip(tangent[:-1], tangent[1:]), 1):
        axis = np.cross(a, b)
        p = normal[i-1]
        if a @ b > -.999:
            q = np.cross(axis, p)
            p = p + q + np.cross(axis, q) / (1. + a @ b)
        normal[i] = unit(p - b * (p @ b))
    return normal, unit(np.cross(tangent, normal))


def _chart_components(patch, *, dot_threshold=.80):
    """Separate hard folds and vertex-only/non-manifold contacts."""
    f = patch.indices
    tri = patch.triangles
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area, normal = .5*np.linalg.norm(cross, axis=1), unit(cross)
    pairs = np.sort(f[:, ((0, 1), (1, 2), (2, 0))], axis=-1).reshape(-1, 2)
    order = np.lexsort(pairs.T[::-1])
    split = np.flatnonzero(np.any(np.diff(pairs[order], axis=0), axis=1)) + 1
    seams = np.r_[0, split, len(order)]
    two = seams[:-1][np.diff(seams) == 2]
    a, b = order[two]//3, order[two + 1]//3
    same = (normal[a] * normal[b]).sum(axis=1) > dot_threshold
    adj = [[] for _ in f]
    for i, j in zip(a[same].tolist(), b[same].tolist()):
        adj[i].append(j)
        adj[j].append(i)
    visited = np.zeros(len(f), bool)
    result = []
    for seed in range(len(f)):
        if visited[seed]:
            continue
        visited[seed] = True
        pending, faces = [seed], []
        while pending:
            i = pending.pop()
            faces.append(i)
            for j in adj[i]:
                if not visited[j]:
                    visited[j] = True
                    pending.append(j)
        mass = float(area[faces].sum())
        if mass < .00065 or len(faces) < 5:
            continue
        faces = np.sort(faces)
        ids, inds = np.unique(f[faces], return_inverse=True)
        polygons = None if patch.source_polygons is None else patch.source_polygons[faces]
        chart = Patch(patch.component, patch.index, patch.vertices[ids], inds.reshape(-1, 3), mass,
                      source_polygons=polygons)
        if np.linalg.norm(np.ptp(chart.vertices, axis=0)) >= .036:
            result.append(chart)
    return result


def _semantic_blocks(patch, analysis, *, smart_uv):
    """Coalesce source UV regions by local 3D adjacency and curvature.

    The graph is built from actual shared mesh edges. UV seams are only the
    initial region labels; they do not authorize a merge across a concave
    valley or a sharp silhouette blade. With no usable UV, every triangle is a
    seed and the same graph becomes the geometric fallback.
    """
    faces = patch.indices
    triangles = patch.triangles
    count = len(faces)
    if count < 2:
        return [patch]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = .5 * np.linalg.norm(cross, axis=1)
    normal = unit(cross)
    centers = triangles.mean(axis=1)
    if smart_uv and analysis.uv_islands is not None and patch.source_polygons is not None:
        source = np.asarray(patch.source_polygons, dtype=np.int64)
        labels = -np.arange(count, dtype=np.int64) - 1
        good = (source >= 0) & (source < len(analysis.uv_islands))
        labels[good] = analysis.uv_islands[source[good]]
    else:
        labels = np.arange(count, dtype=np.int64)
    _, nodes = np.unique(labels, return_inverse=True)
    node_count = int(nodes.max()) + 1
    parent = np.arange(node_count, dtype=np.int32)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    def union(a, b):
        a, b = find(int(a)), find(int(b))
        if a != b:
            parent[max(a, b)] = min(a, b)

    node_area = np.bincount(nodes, weights=area, minlength=node_count)
    node_faces = np.bincount(nodes, minlength=node_count)
    edge_faces = np.repeat(np.arange(count, dtype=np.int32), 3)
    edge_vertices = np.sort(faces[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2), axis=1)
    order = np.lexsort(edge_vertices.T[::-1])
    pairs = edge_vertices[order]
    changes = np.flatnonzero(np.any(np.diff(pairs, axis=0), axis=1)) + 1
    runs = np.r_[0, changes, len(order)]
    # Each RAG boundary stores length-weighted signed dihedral statistics.
    # The sign is the actual 3D fold sign: negative is a concave valley and
    # positive is a convex ridge. A radial outward test cannot distinguish
    # those two cases on an exterior lock.
    rag = {}
    for start, end in zip(runs[:-1], runs[1:]):
        if end - start != 2:
            continue
        fa, fb = edge_faces[order[start]], edge_faces[order[start + 1]]
        na, nb = nodes[fa], nodes[fb]
        if na == nb:
            continue
        edge = pairs[start]
        length = float(np.linalg.norm(patch.vertices[edge[1]] - patch.vertices[edge[0]]))
        midpoint = .5 * (patch.vertices[edge[0]] + patch.vertices[edge[1]])
        dot = float(np.clip(normal[fa] @ normal[fb], -1., 1.))
        angle = float(np.degrees(np.arccos(dot)))
        across = (float((centers[fb] - centers[fa]) @ normal[fa]) -
                  float((centers[fa] - centers[fb]) @ normal[fb]))
        signed_deg = -angle if across > 0. else angle
        edge_dir = patch.vertices[edge[1]] - patch.vertices[edge[0]]
        edge_dir /= max(float(np.linalg.norm(edge_dir)), 1e-12)
        average_normal = normal[fa] + normal[fb]
        average_normal /= max(float(np.linalg.norm(average_normal)), 1e-12)
        downward = np.array((0., 0., -1.))
        flow = downward - average_normal * float(downward @ average_normal)
        if np.linalg.norm(flow) < 1e-8:
            flow = midpoint.copy()
        if np.linalg.norm(flow) < 1e-8:
            flow = np.array((1., 0., 0.))
        flow /= np.linalg.norm(flow)
        transverse = abs(float(edge_dir @ flow)) < .48
        key = tuple(sorted((int(na), int(nb))))
        entry = rag.setdefault(key, [0., 0., 0., 0., 0., np.inf, -np.inf])
        entry[0] += length
        entry[1] += length * signed_deg
        entry[2] = max(entry[2], angle)
        if -30. < signed_deg < 45.:
            entry[3] += length
        if transverse:
            entry[4] += length
        entry[5] = min(entry[5], signed_deg)
        entry[6] = max(entry[6], signed_deg)

    # Remove marching-cubes crumbs first, using only their longest smooth
    # boundary. This makes the operation stable under tessellation density.
    total = max(float(node_area.sum()), 1e-12)
    micro = (node_area / total < .0025) | (node_faces < 40)
    neighbors = [[] for _ in range(node_count)]
    for (a, b), (length, signed_sum, angle, nonblade_length, transverse_length, _, _) in rag.items():
        if nonblade_length > 1e-8:
            mean = signed_sum / max(length, 1e-12)
            neighbors[a].append((nonblade_length, -abs(mean), b))
            neighbors[b].append((nonblade_length, -abs(mean), a))
    for node in np.argsort(node_area):
        if not micro[node] or not neighbors[node]:
            continue
        _, _, target = max(neighbors[node])
        union(node, target)

    # Heal flush relief seams and transverse mid-shaft cuts. Do not let a
    # boundary mean hide a real valley or a sharp silhouette blade.
    for (a, b), (length, signed_sum, angle, nonblade_length, transverse_length,
                 signed_min, signed_max) in sorted(rag.items()):
        mean = signed_sum / max(length, 1e-12)
        gentle = -14. <= mean <= 32.
        transverse_flush = abs(mean) <= 18. and transverse_length / max(length, 1e-12) >= .55
        if (gentle or transverse_flush) and signed_min >= -16. and signed_max <= 40.:
            union(a, b)

    groups = {}
    for face, node in enumerate(nodes):
        groups.setdefault(find(node), []).append(face)
    result = []
    for face_ids in sorted(groups.values(), key=lambda ids: -area[ids].sum()):
        ids = np.asarray(face_ids, dtype=np.intp)
        vertices, indices = np.unique(faces[ids], return_inverse=True)
        source = None if patch.source_polygons is None else patch.source_polygons[ids]
        result.append(Patch(patch.component, patch.index, patch.vertices[vertices],
                            indices.reshape(-1, 3), float(area[ids].sum()),
                            patch.accessory_kind, source))
    return result


def _hanging_tube(patch):
    v = patch.vertices
    side = np.sign(np.median(v[:, 1]))
    lateral = v[:, 1] * side
    h = np.ptp(np.quantile(v[:, 2], (.02, .98)))
    return (patch.area > .38 and h > .68 and np.quantile(lateral, .06) > .17 and
            np.median(lateral) > .28 and np.quantile(v[:, 2], .06) < -.61)


def _intrinsic(vertices, faces, seeds):
    pairs = faces[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2)
    edges = np.unique(np.sort(pairs, axis=1), axis=0)
    length = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)
    dist = np.full(len(vertices), np.inf)
    dist[seeds] = 0.
    adj = [[] for _ in vertices]
    for (i, j), d in zip(edges.tolist(), length.tolist()):
        adj[i].append((j, d))
        adj[j].append((i, d))
    parent = np.full(len(vertices), -1, np.int32)
    queue = [(0., i) for i in seeds.tolist()]
    heapify(queue)
    while queue:
        d, i = heappop(queue)
        if d != dist[i]:
            continue
        for j, span in adj[i]:
            if d + span < dist[j]:
                dist[j], parent[j] = d + span, i
                heappush(queue, (d + span, j))
    return dist, parent, edges, length


def _progress(chart):
    v = chart.vertices
    horizontal = np.median(v[:, :2], axis=0)
    theta, _, radius = spherical(v)
    height = np.ptp(v[:, 2])
    # Angular layers handle the crest without radial poles; free hanging
    # hooks instead retain their full intrinsic geodesic continuation.
    if np.linalg.norm(horizontal) > .15 and np.quantile(v[:, 2], .03) > -.47:
        angle = np.arctan2(v[:, :2] @ unit(horizontal), v[:, 2])
        angle = np.where(angle < -.60, angle + 2.*np.pi, angle)
        if .14 < np.ptp(angle) < 2.65:
            return angle * .36
    proximal = theta + 1.4 * np.maximum(radius - .35, 0.)
    if v[:, 2].max() < -.10 and height > .11:
        proximal = -v[:, 2] + .30 * radius
    seeds = np.flatnonzero(proximal <= np.quantile(proximal, .04))
    dist, _, edges, length = _intrinsic(v, chart.indices, seeds)
    if not np.isfinite(dist).all():
        return None
    i, j = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    w = 1. / np.maximum(np.tile(length, 2), .003)
    mass = np.maximum(np.bincount(i, w, minlength=len(v)), 1e-8)
    for _ in range(8):
        dist += .44 * (np.bincount(i, w * dist[j], minlength=len(v))/mass - dist)
    return dist


def _sections(chart, progress):
    """Cut each triangle in its own chart, then connect by shared edge IDs."""
    f = chart.indices
    v = chart.vertices
    val = progress[f]
    lo, hi = val.min(axis=1), val.max(axis=1)
    start, end = np.quantile(progress, (.012, .996))
    if end - start < .027:
        return []
    result = []
    for s in np.linspace(start, end, ROWS):
        ids = f[(lo < s) & (hi > s)]
        if not len(ids):
            result.append([])
            continue
        values = progress[ids] - s
        r, c = np.where((values < 0.) != (np.roll(values, -1, axis=1) < 0.))
        u, w = ids[r, c], ids[r, (c + 1) % 3]
        blend = (s - progress[u]) / (progress[w] - progress[u])
        endpt = v[u] + blend[:, None]*(v[w] - v[u])
        code = (np.minimum(u, w).astype(np.int64)*len(v) + np.maximum(u, w)).reshape(-1, 2)
        ends = endpt.reshape(-1, 2, 3)
        neighbors = {}
        for j, (a, b) in enumerate(code.tolist()):
            neighbors.setdefault(a, []).append(j)
            neighbors.setdefault(b, []).append(j)
        chains = []
        remaining = set(range(len(code)))
        while remaining:
            i = min(remaining)
            remaining.remove(i)
            pending, chain = [i], []
            while pending:
                k = pending.pop()
                chain.append(k)
                for key in code[k]:
                    for j in neighbors[key]:
                        if j in remaining:
                            remaining.remove(j)
                            pending.append(j)
            loop = all(len(neighbors[k]) == 2 for k in code[chain].ravel())
            seg = ends[chain]
            lengths = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
            total = lengths.sum()
            if total > .004:
                center = np.average(seg.mean(axis=1), axis=0, weights=lengths)
                chains.append((float(total), center, seg, loop))
        result.append(chains)
    return result


def _section_profile(segments, across, normal, loop):
    a, b = segments[:, 0], segments[:, 1]
    x, y = a @ across, b @ across
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    if hi - lo < .002:
        return None
    lanes = np.linspace(lo+.002*(hi-lo), hi-.002*(hi-lo), LANES)
    t = (lanes[None] - x[:, None]) / np.where(abs(y-x) > 1e-9, y - x, np.inf)[:, None]
    valid = (t >= 0.) & (t <= 1.) & (abs(y-x)[:, None] > 1e-9)
    good = np.flatnonzero(valid.any(axis=0))
    if len(good) < LANES-2:
        return None
    hits = a[:, None] + t[..., None]*(b-a)[:, None]
    highest = np.argmax(np.where(valid, hits @ normal, -np.inf), axis=0)
    low = np.argmin(np.where(valid, hits @ normal, np.inf), axis=0)
    outer = hits[highest[good], good]
    backing = (outer - hits[low[good], good]) @ normal
    reliable = loop & (valid[:, good].sum(axis=0) >= 2) & (backing > .006) & (backing < .18)
    width = hi-lo
    # The backing prior is a depth bound, not evidence of more exterior area.
    prior = np.clip(.21*width, .007, .052)
    backing = np.where(reliable, backing, prior)
    all_lanes = np.arange(LANES)
    surface = np.column_stack([np.interp(all_lanes, good, x) for x in outer.T])
    return surface, np.interp(all_lanes, good, backing), np.interp(all_lanes, good, reliable.astype(float))


@dataclass(frozen=True)
class Strip:
    outer: np.ndarray  # row, lane, canonical xyz
    inner: np.ndarray
    support: Patch
    area: float
    volume: float
    prefix: np.ndarray | None = None
    bundle: int = -1
    posterior: bool = False
    sheet_backing: bool = False
    valley_bridge: bool = False

    @property
    def center(self):
        return self.outer[:, LANES//2]


@dataclass(frozen=True)
class RearExterior:
    """Canonical rear YZ cross sections measured against retained hair only."""

    y: np.ndarray
    z: np.ndarray
    x: np.ndarray
    owner: np.ndarray
    step: float
    basis: np.ndarray

    def depth(self, points, grid=None):
        """Interpolate within a coherent surface cell, never across an air gap."""
        x = self.x if grid is None else grid
        if min(x.shape) < 2:
            return np.full(points.shape[:-1], np.nan)
        u = (points[..., 1] - self.y[0]) / self.step
        v = (self.z[0] - points[..., 2]) / self.step
        inside = (u >= 0.) & (u < len(self.y)-1) & (v >= 0.) & (v < len(self.z)-1)
        i = np.clip(np.floor(u).astype(np.intp), 0, len(self.y)-2)
        j = np.clip(np.floor(v).astype(np.intp), 0, len(self.z)-2)
        a, b = u-i, v-j
        depths = np.stack((x[j, i], x[j, i+1], x[j+1, i], x[j+1, i+1]))
        spread = depths.max(axis=0) - depths.min(axis=0)
        return np.where(inside & (spread < 4.*self.step),
                        (1.-b)*((1.-a)*depths[0]+a*depths[1]) + b*((1.-a)*depths[2]+a*depths[3]), np.nan)


def measure_rear_exterior(analysis, angle=0.):
    c, s = np.cos(angle), np.sin(angle)
    basis = np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
    vertices = np.concatenate([p.vertices for p in analysis.patches])
    view = vertices @ basis
    lo, hi = view.min(axis=0), view.max(axis=0)
    w = analysis.crown_relief.half_width
    step = .008
    y = np.arange(max(lo[1], -1.83*w), min(hi[1], 1.83*w) + step, step)
    z = np.arange(-.15*w, max(lo[2], -3.10*w) - step, -step)
    # The BVH was built from the same retained triangles in patch order.
    offsets = np.cumsum([len(p.indices) for p in analysis.patches])
    x = np.full((len(z), len(y)), np.nan)
    owner = np.full(x.shape, -1, np.int32)
    ray_start = lo[0] - .01
    direction = tuple(basis[:, 0])
    for row, height in enumerate(z):
        for col, across in enumerate(y):
            start = (ray_start*c - across*s, ray_start*s + across*c, height)
            point, _, face, distance = analysis.hair_tree.ray_cast(start, direction)
            if point is not None and point.x < -.10*w:
                if angle and -np.sign(angle)*point.y < .72*w:
                    continue  # The oblique scan only supplies the near-side bank.
                x[row, col] = ray_start + distance
                owner[row, col] = np.searchsorted(offsets, face, side="right")
    return RearExterior(y, z, x, owner, step, basis)


def _sheet_tracks(rear, half_width):
    """Match laterally continuous runs on the same surface through successive rows."""
    if min(rear.x.shape) < 3:
        return [], 0.
    x, owner, h = rear.x, rear.owner, rear.step
    tracks, previous = [], []
    area = broad = 0
    for r, height in enumerate(rear.z):
        valid = (owner[r] >= 0) & (x[r] > -2.23*half_width)
        continuous = valid[1:] & valid[:-1] & (owner[r, 1:] == owner[r, :-1])
        continuous &= np.abs(np.diff(x[r])) <= 2.5*h
        cuts = np.r_[0, np.flatnonzero(~continuous) + 1, x.shape[1]]
        runs = [(r, a, b) for a, b in zip(cuts[:-1], cuts[1:]) if valid[a]]
        if height < -.62*half_width:
            area += int(valid.sum())
            broad += sum(b-a for _, a, b in runs if (b-a)*h >= .36*half_width)
        runs = [span for span in runs if span[2] - span[1] >= 3]
        edges = []
        for i, (_, a, b) in enumerate(runs):
            for track in previous:
                p, l, u = tracks[track][-1]
                if owner[p, l] != owner[r, a]:
                    continue
                left, right = max(a, l), min(b, u)
                overlap = (right - left) / min(b-a, u-l)
                if overlap < .44:
                    continue
                if np.max(np.abs(x[r, left:right] - x[p, left:right])) > 3.1*h:
                    continue
                edges.append((-overlap, abs(l-a) + abs(u-b), -len(tracks[track]), i, track))
        matched, linked, next_row = set(), set(), []
        for _, _, _, i, track in sorted(edges):
            if i not in matched and track not in linked:
                tracks[track].append(runs[i])
                next_row.append(track)
                matched.add(i)
                linked.add(track)
        for i, span in enumerate(runs):
            if i not in matched:
                next_row.append(len(tracks))
                tracks.append([span])
        # Keep the row-to-row assignment ordered across the sheet. The
        # overlap score can otherwise accept a pair of equally good matches
        # in reverse order, which turns a rear backing bank into diagonal
        # lanes even though every individual strip is locally smooth.
        next_row.sort(key=lambda track: tracks[track][-1][1])
        previous = next_row
    result = []
    for track in tracks:
        width = np.asarray([(b-a-1)*h for _, a, b in track])
        if (len(track)*h >= .49*half_width and np.count_nonzero(width >= .32*half_width)*h >= .24*half_width
                and rear.z[track[-1][0]] < -.72*half_width):
            result.append(track)
    return result, broad / max(area, 1)


def _sheet_strips(analysis, rear, tracks, exclude):
    """Recover supported transverse area lost at the longitudinal UV chart banks."""
    w = analysis.crown_relief.half_width
    result = []
    for track in tracks:
        row, start, _ = track[0]
        patch = analysis.patches[rear.owner[row, start]]
        if patch.component in exclude or _hanging_tube(patch):
            continue
        profile = []
        for row, a, b in track:
            cols = np.linspace(a, b-1, LANES)
            y = np.interp(cols, np.arange(len(rear.y)), rear.y)
            x = np.interp(cols, np.arange(a, b), rear.x[row, a:b])
            profile.append(np.column_stack((x, y, np.full(LANES, rear.z[row]))))
        outer = fair(np.stack(profile) @ rear.basis.T, 8., .014)
        width = np.linalg.norm(np.diff(outer, axis=1), axis=2).sum(axis=1)
        thickness = np.minimum(np.clip(.27*width[:, None], .009, .033),
                               np.maximum(solid_gap(analysis, outer) - .005, 0.))
        inner = outer + thickness[..., None]*rear.basis[:, 0]
        area = rear.step * width.sum()
        result.append(Strip(outer, inner, patch, float(area), 0., posterior=True, sheet_backing=True))
    return result


def sheet_backing_strips(analysis, rear, exclude=()):
    w = analysis.crown_relief.half_width
    tracks, fraction = _sheet_tracks(rear, w)
    # A few broad shoulders on a tubular style don't establish a sheet bank.
    if fraction < .23:
        return [], fraction
    result = _sheet_strips(analysis, rear, tracks, exclude)
    # A tall isolated tail can contain one flat section. A bank must have
    # several rear runs before sharing support with oblique measurements.
    if len(result) < 3:
        return [], fraction
    for angle in (-.52, .52):
        side = measure_rear_exterior(analysis, angle)
        tracks, _ = _sheet_tracks(side, w)
        result.extend(_sheet_strips(analysis, side, tracks, exclude))
    return result, fraction


def welded_valley_strips(analysis, primary_strips, exclude=()):
    """Recover uncovered watertight GT exterior valleys (s < s_bifurcate) directly.

    Casts inward cylindrical radial rays onto the retained GT hair surface across
    the upper/mid head, identifies laterally watertight runs containing triangles
    uncovered by primary strips (>4.5mm), and terminates tracks cleanly at every
    3D hem notch or face/cavity opening (|dr| > 16mm). Every emitted point lies
    directly on the true GT mesh exterior (z <= 1.00, 0.00mm outward overshoot).
    """
    if not primary_strips or not analysis.patches:
        return []
    prim_pts = np.concatenate([s.outer[::2, ::2].reshape(-1, 3) for s in primary_strips])
    if not len(prim_pts):
        return []
    pkd = KDTree(len(prim_pts))
    for i, p in enumerate(prim_pts):
        pkd.insert(p, i)
    pkd.balance()

    offsets = np.cumsum([len(p.indices) for p in analysis.patches])
    n_phi = 160
    phi = np.linspace(-np.pi, np.pi, n_phi, endpoint=False)
    cp, sp = np.cos(phi), np.sin(phi)
    z_top = float(analysis.crown_relief.crest) - .075
    z_bot = -.48
    step_z = .008
    if z_top <= z_bot + 4. * step_z:
        return []
    zs = np.arange(z_top, z_bot, -step_z)
    n_z = len(zs)
    r_start = .85

    hit_xyz = np.full((n_z, n_phi, 3), np.nan)
    hit_r = np.full((n_z, n_phi), np.nan)
    hit_n = np.zeros((n_z, n_phi, 3))
    hit_owner = np.full((n_z, n_phi), -1, dtype=np.int32)
    uncov = np.zeros((n_z, n_phi), dtype=bool)
    part = analysis.parting_profile
    check_part = part is not None and part.detected_mode != "WHORL"

    for r_i, zv in enumerate(zs):
        zf = float(zv)
        for c_i in range(n_phi):
            dx, dy = float(cp[c_i]), float(sp[c_i])
            pt, nm, face, dist = analysis.hair_tree.ray_cast(
                (r_start * dx, r_start * dy, zf), (-dx, -dy, 0.), r_start - .14)
            if pt is None:
                continue
            p_idx = int(np.searchsorted(offsets, face, side="right"))
            if analysis.patches[p_idx].component in exclude:
                continue
            rad_dot = float(nm.x * dx + nm.y * dy)
            if rad_dot < .28:
                continue
            r_val = r_start - float(dist)
            # Keep upper roof dome (theta < 0.52, owned by _comb_roof) and
            # projecting spikes untouched; reject deep open face wall.
            if r_val < 1e-6 or float(np.arctan2(r_val, zf)) < .52:
                continue
            if r_val > .42 and zf > .16:
                continue
            if dx > .25 and zf < -.10 and r_val < .23:
                continue
            p_arr = np.array((pt.x, pt.y, pt.z), dtype=np.float64)
            if float(solid_gap(analysis, p_arr[None])[0]) < .004:
                continue
            hit_xyz[r_i, c_i] = p_arr
            hit_r[r_i, c_i] = r_val
            hit_n[r_i, c_i] = (nm.x, nm.y, nm.z)
            hit_owner[r_i, c_i] = p_idx
            if pkd.find(p_arr)[2] > .0045:
                uncov[r_i, c_i] = True

    valid = hit_owner >= 0
    # Watertight lateral adjacency on the circular phi ring (never across a 3D
    # air notch, opposing surface fold, or upper crown parting line).
    next_valid = np.roll(valid, -1, axis=1)
    next_r = np.roll(hit_r, -1, axis=1)
    next_n = np.roll(hit_n, -1, axis=1)
    cont_right = (valid & next_valid &
                  (np.abs(hit_r - next_r) < .016) &
                  ((hit_n * next_n).sum(axis=2) > -.15))
    if check_part:
        next_xyz = np.roll(hit_xyz, -1, axis=1)
        upper_front = valid & next_valid & (hit_xyz[..., 2] > .08) & (hit_xyz[..., 0] > -.02)
        if upper_front.any():
            sd_a = part.signed_distance(np.where(valid[..., None], hit_xyz, 0.))
            sd_b = part.signed_distance(np.where(next_valid[..., None], next_xyz, 0.))
            cont_right &= ~(upper_front & (sd_a * sd_b <= 0.))
    cont_left = np.roll(cont_right, 1, axis=1)

    # Active cells: uncovered valley pixels + 2 watertight shoulder columns on each
    # side so the valley curtain welds flush (0.00mm crack) onto neighbor locks.
    active = uncov.copy()
    for _ in range(2):
        active = active | (cont_right & np.roll(active, -1, axis=1)) | (cont_left & np.roll(active, 1, axis=1))
    active &= valid

    # Extract linear runs per row (break circular wrap at col n_phi-1 cleanly)
    tracks, previous = [], []
    max_span = 10
    for r_i in range(n_z):
        row_act = active[r_i]
        if not row_act.any():
            previous = []
            continue
        cont = row_act[:-1] & row_act[1:] & cont_right[r_i, :-1]
        cuts = np.r_[0, np.flatnonzero(~cont) + 1, n_phi]
        runs = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            if not row_act[a] or (b - a) < 2:
                continue
            if not uncov[r_i, a:b].any():
                continue
            if b - a <= max_span:
                runs.append((r_i, int(a), int(b)))
            else:
                # Split wide continuous curtains into overlapping sub-panels so
                # LANES=11 retains sharp local curvature across the whole sheet.
                n_sub = int(np.ceil((b - a) / 7.))
                edges = np.linspace(a, b, n_sub + 1, dtype=int)
                for s_a, s_b in zip(edges[:-1], edges[1:]):
                    lo = max(int(a), int(s_a) - (1 if s_a > a else 0))
                    hi = min(int(b), int(s_b) + (1 if s_b < b else 0))
                    if hi - lo >= 2 and uncov[r_i, lo:hi].any():
                        runs.append((r_i, lo, hi))
        edges_match = []
        for i, (_, a, b) in enumerate(runs):
            for tr in previous:
                p_r, l, u = tracks[tr][-1]
                # Enforce strictly vertical downward laminar flow: never allow a
                # valley curtain border to jump sideways by >1 azimuth column
                # (2.25 deg) per 8mm vertical row (prevents diagonal brow bands).
                if abs(a - l) > 1 or abs(b - u) > 1:
                    continue
                left, right = max(a, l), min(b, u)
                if right <= left:
                    continue
                overlap = (right - left) / min(b - a, u - l)
                if overlap < .55:
                    continue
                dr = np.max(np.abs(hit_r[r_i, left:right] - hit_r[p_r, left:right]))
                if not np.isfinite(dr) or dr > .020:
                    continue
                edges_match.append((-overlap, abs(l - a) + abs(u - b), -len(tracks[tr]), i, tr))
        matched, linked, next_row = set(), set(), []
        for _, _, _, i, tr in sorted(edges_match):
            if i not in matched and tr not in linked:
                tracks[tr].append(runs[i])
                next_row.append(tr)
                matched.add(i)
                linked.add(tr)
        for i, span in enumerate(runs):
            if i not in matched:
                next_row.append(len(tracks))
                tracks.append([span])
        next_row.sort(key=lambda tr: tracks[tr][-1][1])
        previous = next_row

    result = []
    for track in tracks:
        if len(track) < 4:
            continue
        uncov_hits = sum(int(uncov[r_i, a:b].sum()) for r_i, a, b in track)
        total_hits = sum(b - a for _, a, b in track)
        if uncov_hits / max(total_hits, 1) < .24:
            continue
        profile = []
        normals = []
        owners = []
        for r_i, a, b in track:
            cols = np.linspace(0., b - a - 1., LANES)
            idx = np.arange(b - a, dtype=np.float64)
            pts_row = hit_xyz[r_i, a:b]
            n_row = hit_n[r_i, a:b]
            profile.append(np.column_stack([np.interp(cols, idx, pts_row[:, c]) for c in range(3)]))
            normals.append(unit(np.column_stack([np.interp(cols, idx, n_row[:, c]) for c in range(3)])))
            owners.append(int(hit_owner[r_i, (a + b) // 2]))
        raw_outer = np.stack(profile)
        outer = fair(raw_outer, 5., .005)
        # Never allow fairing to bulge radially outside the measured GT surface!
        r_raw = np.linalg.norm(raw_outer[..., :2], axis=-1)
        r_fair = np.linalg.norm(outer[..., :2], axis=-1)
        over = r_fair > r_raw
        if over.any():
            scale_xy = np.where(over, r_raw / np.maximum(r_fair, 1e-8), 1.)
            outer[..., 0] *= scale_xy
            outer[..., 1] *= scale_xy
        n_arr = np.stack(normals)
        width = np.linalg.norm(np.diff(outer, axis=1), axis=2).sum(axis=1)
        thickness = np.minimum(np.clip(.24 * width[:, None], .010, .024),
                               np.maximum(solid_gap(analysis, outer) - .005, 0.))
        # Gently tuck the top emergence rows (first ~3.2cm) inward underneath the
        # upper crown shell so valley curtains glide out seamlessly with zero
        # visible horizontal step line across the forehead or upper back.
        row_u = np.arange(len(outer), dtype=np.float64)
        top_tuck = (1. - quintic(row_u / 4.2))[:, None] * np.minimum(.009, .55 * thickness)
        outer = outer - top_tuck[..., None] * n_arr
        inner = outer - np.maximum(thickness - top_tuck, .003)[..., None] * n_arr
        area = float(step_z * width.sum())
        if area < .0008:
            continue
        owner_idx = max(set(owners), key=owners.count)
        patch = analysis.patches[owner_idx]
        is_post = float(np.median(outer[:, LANES // 2, 0])) < -.055
        result.append(Strip(outer, inner, patch, area, 0., posterior=is_post, valley_bridge=True))
    return result


def backing_mass(strips, backing):
    """Give more backing quota to source area not reached by the primary chart banks."""
    controls = np.concatenate([s.outer[::3, ::2].reshape(-1, 3) for s, extra in zip(strips, backing) if not extra])
    tree = KDTree(len(controls))
    for i, p in enumerate(controls):
        tree.insert(p, i)
    tree.balance()
    weights = []
    for s in (s for s, extra in zip(strips, backing) if extra):
        distances = np.array([tree.find(p)[2] for p in s.outer[::2, 1::2].reshape(-1, 3)])
        deficit = np.mean(quintic((distances-.009)/.027))
        weights.append(s.area*(.22 + .78*deficit))
    return np.asarray(weights)


def _rear_protrusions(path, rear, analysis, eligible):
    """Locate unsupported material in front of a coherent rear wall, off the scalp pins."""
    w = analysis.crown_relief.half_width
    x, y, z = np.moveaxis(path, -1, 0)
    inside = np.broadcast_to(eligible, (len(path),))[:, None]
    inside = inside & (abs(y) < .76*w) & (z < -.25*w) & (z > -1.75*w)
    inside[:, 0] = False
    # Farther forward than the observed rear shaft, but still below the face.
    # Do not move a valid, sculpted return of an exterior wave.
    r, c = np.where(inside & (x > -.38))
    if not len(r):
        return r, c, np.empty(0)
    p = path[r, c]
    limit = rear.depth(p) + .026
    need = np.isfinite(limit) & (p[:, 0] > limit + .013)
    ids = np.flatnonzero(need)
    unsupported = np.array([analysis.hair_tree.find_nearest(pt, .016)[0] is None for pt in p[ids]], dtype=bool)
    ids = ids[unsupported]
    return r[ids], c[ids], p[ids, 0] - limit[ids]


def wrap_rear_opening(path, rear, analysis, eligible=True):
    """Keep unsupported posterior controls on the rear wall of the neck opening."""
    clear = np.ones(len(path), dtype=bool)
    r, c, excess = _rear_protrusions(path, rear, analysis, eligible)
    if not len(r):
        return clear
    shift = np.zeros(path.shape[:2])
    shift[r, c] = excess
    # Fade across neighboring controls and keep the same y/z path. The
    # following solid and spline checks still certify the displaced lead.
    for _ in range(3):
        shift[:, 1:-1] = np.maximum(shift[:, 1:-1], .46*(shift[:, :-2]+shift[:, 2:]))
    field = rear.depth(path)
    x = path[..., 0]
    shift = np.where(np.isfinite(field), np.minimum(shift, np.maximum(x-field-.014, 0.)), 0.)
    shift[:, 0] = 0.
    x -= shift
    affected = (shift[:, :-1] > 0.) | (shift[:, 1:] > 0.)
    r, c = np.where(affected)
    clear[r[_cavity_hits(analysis.cavity_tree, path[r, c], path[r, c+1])]] = False
    return clear


def rear_opening_clear(path, rear, analysis, eligible):
    """Check the final, clearance-projected controls of a posterior lane."""
    n = path.shape[1]
    posterior = eligible & (path[:, n//4:3*n//4, 0].mean(axis=1) < -.055)
    row, _, _ = _rear_protrusions(path, rear, analysis, posterior)
    clear = np.ones(len(path), dtype=bool)
    clear[row] = False
    return clear


def measure_front_opening(analysis, rear):
    """Find the first retained surface behind each ray through the face opening."""
    x = np.full_like(rear.x, np.nan)
    w = analysis.crown_relief.half_width
    origin = max(p.vertices[:, 0].max() for p in analysis.patches) + .02
    rows = np.flatnonzero((rear.z < -.20*w) & (rear.z > -1.85*w))
    for col in np.flatnonzero(abs(rear.y) < .91*w):
        for row in rows:
            point, _, _, _ = analysis.hair_tree.ray_cast((origin, rear.y[col], rear.z[row]), (-1., 0., 0.))
            if point is not None:
                x[row, col] = point.x
    return x


def opening_span_clear(path, analysis, rear, front):
    """Reject sustained frontal shortcuts, including near-vertical contact routes."""
    w = analysis.crown_relief.half_width
    x, y, z = np.moveaxis(path, -1, 0)
    near = (x > .18*w) & (abs(y) < .80*w) & (-1.75*w < z) & (z < -.28*w)
    near[:, :max(3, path.shape[1]//5)] = False
    r, c = np.where(near)
    clear = np.ones(len(path), dtype=bool)
    if not len(r):
        return clear
    points = path[r, c]
    ahead = points[:, 0] > rear.depth(points, front) + .033
    unsupported = np.zeros(path.shape[:2], dtype=bool)
    unsupported[r[ahead], c[ahead]] = [analysis.hair_tree.find_nearest(p, .027)[0] is None
                                        for p in points[ahead]]
    clear &= ~(unsupported[:, :-1] & unsupported[:, 1:]).any(axis=1)
    return clear


def trim_opening_ends(path, analysis, rear, front, *, roof=False):
    """Shorten only unsupported terminal spans; keep real bangs and all root pins."""
    w = analysis.crown_relief.half_width
    x, y, z = np.moveaxis(path, -1, 0)
    near = (abs(y) < .80*w) & (z < -.28*w) & (z > -1.75*w)
    # A source-owned body tip may be visible deep in the opening. Only the
    # inferred roof hand-off is tested there; body tips need frontal evidence.
    if not roof:
        near &= x > .18*w
    starts = np.flatnonzero(near[:, -1])
    trimmed = np.zeros(len(path), dtype=bool)
    if not len(starts):
        return trimmed
    p = path[starts]
    limit = rear.depth(p, front) + .028
    end = np.arange(path.shape[1])
    excess = near[starts] & (p[..., 0] > limit) & (end >= path.shape[1]//3)
    for i in np.flatnonzero(excess[:, -1] & excess[:, -2]):
        k = path.shape[1] - 1
        while k > 0 and excess[i, k] and analysis.hair_tree.find_nearest(p[i, k], .023)[0] is None:
            k -= 1
        if k < path.shape[1] - 2 and arc_length(p[i, :k+1])[-1] > .075:
            path[starts[i]] = resample(p[i, :k+1], path.shape[1])
            trimmed[starts[i]] = True
    return trimmed


def _fit_chart(chart, gap, selection=None):
    progress = _progress(chart)
    rows = [] if progress is None else _sections(chart, progress)
    if len(rows) < 8:
        return None
    if selection is None:
        chosen, previous = [], None
        for i, sections in enumerate(rows):
            if not sections:
                continue
            if previous is None:
                best = max(sections, key=lambda s: s[0])
            else:
                best = max(sections, key=lambda s: s[0] / (1. + (np.linalg.norm(s[1]-previous)/.04)**2))
            previous = best[1]
            chosen.append((i, *best))
    else:
        chosen = [(i, *rows[i][j]) for i, j in selection if i < len(rows) and j < len(rows[i])]
    if len(chosen) < 8:
        return None
    spine = fair(np.stack([a[2] for a in chosen]), 14., .028)
    chart_normal = np.cross(chart.triangles[:, 1]-chart.triangles[:, 0], chart.triangles[:, 2]-chart.triangles[:, 0]).sum(axis=0)
    outward = unit(chart_normal) if np.linalg.norm(chart_normal) > chart.area*.38 else None
    if outward is not None and outward @ spine[len(spine)//2] < 0.:
        outward = -outward
    normal, across = transport(spine, outward)
    profiles, valid = [], []
    for k, ((i, _, _, segments, loop), n, u) in enumerate(zip(chosen, normal, across)):
        prof = _section_profile(segments, u, n, loop)
        if prof is not None:
            valid.append(k)
            profiles.append(prof)
    if len(valid) < 8:
        return None
    runs = np.split(np.arange(len(valid)), np.flatnonzero(np.diff([chosen[k][0] for k in valid]) > 3) + 1)
    keep = max(runs, key=len)
    if len(keep) < 8:
        return None
    valid = np.asarray(valid)[keep]
    outer, depth, paired = map(np.stack, zip(*(profiles[k] for k in keep)))
    outer = fair(outer, 18., .023)
    # Keep lateral shading smooth without replacing the observed silhouette.
    outer[:, 1:-1] = .64*outer[:, 1:-1] + .18*(outer[:, :-2] + outer[:, 2:])
    normal = normal[valid]
    depth = np.minimum(fair(depth, 12.), np.maximum(gap(outer) - .003, 0.))
    depth = np.maximum(depth, 0.)
    inner = outer - depth[..., None]*normal[:, None]
    length = arc_length(outer[:, LANES//2])
    if length[-1] < .031:
        return None
    area = chart.area * (chosen[valid[-1]][0] - chosen[valid[0]][0] + 1) / ROWS
    width = np.linalg.norm(np.diff(outer, axis=1), axis=2).sum(axis=1)
    volume = float(length[-1] * np.mean(width * np.mean(depth*paired, axis=1)))
    return Strip(outer, inner, chart, area, volume)


def _branch_sequences(rows, limit=6):
    """Track multiple continuous Reeb contour branches through section rows."""
    states = []
    for row_index, sections in enumerate(rows):
        if not sections:
            continue
        current = []
        for section_index, section in enumerate(sections):
            best_score, best_path = float(section[0]), [(row_index, section_index)]
            for score, path in states:
                previous_row, previous_index = path[-1]
                if row_index - previous_row > 3:
                    continue
                previous = rows[previous_row][previous_index]
                distance = float(np.linalg.norm(section[1] - previous[1]))
                if distance > .17:
                    continue
                candidate = score + section[0] / (1. + (distance / .045) ** 2) - .012 * (row_index - previous_row - 1)
                if candidate > best_score:
                    best_score, best_path = candidate, [*path, (row_index, section_index)]
            current.append((best_score, best_path))
        states = sorted(current, key=lambda row: row[0], reverse=True)[:32]
    selected = []
    for _, path in sorted(states, key=lambda row: row[0], reverse=True):
        if len(path) < 8:
            continue
        overlap = False
        for other in selected:
            common = 0
            for row, index in path:
                if any(r == row and np.linalg.norm(rows[r][j][1] - rows[row][index][1]) < .055
                       for r, j in other):
                    common += 1
            if common / max(1, min(len(path), len(other))) > .72:
                overlap = True
                break
        if overlap:
            continue
        selected.append(path)
        if len(selected) >= limit:
            break
    return selected


def _fit_chart_branches(chart, gap):
    progress = _progress(chart)
    rows = [] if progress is None else _sections(chart, progress)
    if len(rows) < 8:
        return []
    limit = min(6, max(2, int(np.ceil(chart.area / .12))))
    result = []
    for selection in _branch_sequences(rows, limit):
        if (strip := _fit_chart(chart, gap, selection)) is not None:
            center = resample(strip.center, 32)
            if not any(np.mean(np.linalg.norm(center - resample(other.center, 32), axis=1)) < .018
                       for other in result):
                result.append(strip)
    return result


def solid_gap(analysis, points):
    gap = analysis.bed.gap(points)
    if analysis.head is not None:
        gap = np.minimum(gap, analysis.head.gap(points))
    return gap


def _distance(tree, points):
    return np.array([tree.find_nearest(p)[3] for p in points], dtype=float)


def _cavity_hits(tree, starts, ends):
    """Return segment hits against the open peeled cavity sheet.

    The sheet has no valid inside/outside sign. It is therefore only queried
    as a ray target, and zero-length/self hits at an endpoint are ignored.
    """
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    shape = starts.shape[:-1]
    flat_start, flat_end = starts.reshape(-1, 3), ends.reshape(-1, 3)
    hit = np.zeros(len(flat_start), dtype=bool)
    if tree is None:
        return hit.reshape(shape)
    for i, (a, b) in enumerate(zip(flat_start, flat_end)):
        delta = b - a
        length = float(np.linalg.norm(delta))
        if length <= 1e-7:
            continue
        point, _, _, distance = tree.ray_cast(Vector(a), Vector(delta / length), length)
        hit[i] = point is not None and distance is not None and 1e-5 < distance < length - 1e-5
    return hit.reshape(shape)


def _cavity_polyline_hits(analysis, path):
    path = np.asarray(path, dtype=float)
    if analysis.cavity_tree is None or path.shape[-2] < 2:
        return np.zeros(path.shape[:-2], dtype=bool)
    return _cavity_hits(analysis.cavity_tree, path[..., :-1, :], path[..., 1:, :]).any(axis=-1)


def _posterior_contact_bridge(a, b, analysis):
    """Make a local source-supported bridge when a rear contact crosses the bed."""
    bridge = np.asarray(a, dtype=float) + np.array((0., .28, .62, 1.))[:, None] * (np.asarray(b, dtype=float) - a)
    survey = resample(bridge, 13)
    if _cavity_polyline_hits(analysis, survey[None])[0]:
        return None
    if solid_gap(analysis, survey).min() >= -.004:
        return bridge
    # Some posterior locks are welded into the inferred scalp bed. For this
    # local contact, the measured hair surface is the stronger exterior proof;
    # reject only if the bridge leaves that source surface by a real air gap.
    if _distance(analysis.hair_tree, survey).max() <= .034:
        return bridge
    return None


def _direct(strip, analysis):
    center = strip.center
    p = center[0]
    theta, phi, _ = spherical(p[None])
    crown = analysis.cranial_canopy
    rim = polar_limit(phi) if crown is None else crown.limits(phi)[1]
    uv = analysis.scalp.polar_uv(np.maximum(theta - .052, .013), phi)
    root = analysis.scalp.roots(uv)[0]
    length = float(np.linalg.norm(root - p))
    if theta[0] > rim[0] + .33 or length > .192:
        return None
    # Only inspect the late air span after scalp emergence. The earlier part
    # is a launch path, not a cavity-wall crossing test.
    segment = root + np.linspace(.68, 1., 5)[:, None]*(p - root)
    if np.min(solid_gap(analysis, segment)) < -.009 or _cavity_polyline_hits(analysis, segment[None])[0]:
        return None
    # Cost is measured below both the exterior sheet and the chart rim.
    return length + .19 * max(0., theta[0] - rim[0])


def _native_routes(analysis):
    """Multi-source reachability on native edges and sampled surface contacts."""
    patches = analysis.patches
    starts = np.r_[0, np.cumsum([len(p.vertices) for p in patches])]
    vertices = np.concatenate([p.vertices for p in patches])
    owners = np.repeat(np.arange(len(patches)), np.diff(starts))
    edges = np.concatenate([np.unique(np.sort(p.indices[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2), axis=1), axis=0) + start
                            for p, start in zip(patches, starts)])
    lengths = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)
    adj = [[] for _ in vertices]
    for (i, j), d in zip(edges.tolist(), lengths.tolist()):
        adj[i].append((j, d))
        adj[j].append((i, d))
    trees = [BVHTree.FromPolygons(p.vertices.tolist(), p.indices.tolist(), all_triangles=True) for p in patches]
    bounds = [(p.vertices.min(axis=0)-.037, p.vertices.max(axis=0)+.037) for p in patches]
    for i, patch in enumerate(patches):
        # Include actual extrema, plus a deterministic sample covering the
        # face surface. Query neighboring triangles rather than vertex pairs.
        vertices_i = patch.vertices
        samples = np.unique(np.r_[np.linspace(0, len(vertices_i)-1, min(235,len(vertices_i)), dtype=int),
                                  np.argsort(-vertices_i[:, 2])[:65]])
        for j in range(i):
            lo, hi = bounds[j]
            near = samples[np.all((vertices_i[samples] >= lo) & (vertices_i[samples] <= hi), axis=1)]
            if not len(near):
                continue
            candidates = []
            for k in near:
                p = vertices_i[k]
                q, normal, face, distance = trees[j].find_nearest(p, .036)
                if q is None:
                    continue
                triangle = patches[j].indices[face]
                k2 = triangle[np.linalg.norm(patches[j].vertices[triangle] - np.asarray(q), axis=1).argmin()]
                span = float(np.linalg.norm(p - patches[j].vertices[k2]))
                if span > .045:
                    continue
                candidates.append((distance + .12*span, int(k), int(k2)))
            chosen = []
            for _, k, k2 in sorted(candidates):
                p, q = vertices_i[k], patches[j].vertices[k2]
                if any(np.linalg.norm(p-v) < .034 for v in chosen):
                    continue
                chord = p + np.array((.2,.4,.6,.8))[:,None]*(q-p)
                cavity_hit = _cavity_hits(analysis.cavity_tree, p + .2*(q-p), q - .2*(q-p))
                if (_distance(analysis.hair_tree, chord).max() > .0185 or
                        solid_gap(analysis,chord).min() < -.004 or cavity_hit):
                    continue
                span = float(np.linalg.norm(p-q))
                u, w = int(starts[i]+k), int(starts[j]+k2)
                adj[u].append((w, .044+1.6*span))
                adj[w].append((u, .044+1.6*span))
                chosen.append(p)
                if len(chosen) == 8:
                    break
    theta, phi, radius = spherical(vertices)
    crown = analysis.cranial_canopy
    rim = polar_limit(phi) if crown is None else crown.limits(phi)[1]
    candidates = np.flatnonzero((theta < rim+.19)&(radius < .70))
    # Ports sampled per patch, not per GLB triangle density.
    chosen = []
    for a,b in zip(starts[:-1],starts[1:]):
        pool = candidates[(candidates>=a)&(candidates<b)]
        if len(pool):
            chosen.extend(pool[np.linspace(0,len(pool)-1,min(210,len(pool)),dtype=int)])
    chosen = np.asarray(chosen,dtype=int)
    uv = analysis.scalp.polar_uv(np.maximum(.005,theta[chosen]-.050),phi[chosen])
    root = analysis.scalp.roots(uv)
    gap = np.linalg.norm(root-vertices[chosen],axis=1)
    spans = root[:,None]+np.linspace(.18,1.,7)[None,:,None]*(vertices[chosen]-root)[:,None]
    legal = (gap<.184)&(solid_gap(analysis,spans).min(axis=1)>-.007)
    cost = gap+.13*np.maximum(theta[chosen]-rim[chosen],0.)
    distance = np.full(len(vertices),np.inf)
    distance[chosen[legal]] = cost[legal]
    queue = [(float(d),int(i)) for d,i in zip(cost[legal],chosen[legal])]
    heapify(queue)
    parent = np.full(len(vertices),-1,np.int32)
    while queue:
        d,i = heappop(queue)
        if d != distance[i]:
            continue
        for j, span in adj[i]:
            if d+span < distance[j]:
                distance[j], parent[j] = d+span, i
                heappush(queue,(d+span,j))
    tree = KDTree(len(vertices))
    for i,v in enumerate(vertices):
        tree.insert(v,i)
    tree.balance()
    return vertices, owners, distance, parent, tree


def attach_strips(strips, analysis):
    """Recover an acyclic route to each chart, including same-weld contacts."""
    if not strips:
        return [], 0
    vertices, owners, distance, parent, tree = _native_routes(analysis)
    components = np.asarray([p.component for p in analysis.patches])
    result, contacts = [], 0
    for strip in strips:
        if _direct(strip, analysis) is not None:
            result.append(strip)
            continue
        p = strip.center[0]
        tangent = unit(strip.center[min(5,len(strip.center)-1)]-p)
        posterior = strip.posterior or (strip.bundle < 0 and float(strip.center[:, 0].mean()) < -.035)
        choices = []
        for _, i, gap in tree.find_n(p,48):
            if not np.isfinite(distance[i]) or gap > (.075 if strip.bundle >= 0 else .052):
                continue
            q = vertices[i]
            if gap > .014 and unit(p-q) @ tangent < -.52:
                continue
            chord = q + np.array((.33,.67))[:,None]*(p-q)
            cavity_hit = _cavity_hits(analysis.cavity_tree, q + .33*(p-q), p - .33*(p-q))
            bridge = None
            solid_bad = solid_gap(analysis, chord).min() < -.005
            if posterior and solid_bad:
                bridge = _posterior_contact_bridge(q, p, analysis)
                solid_bad = bridge is None
            if ((gap > .014 and _distance(analysis.hair_tree, chord).max() > .029) or
                    solid_bad or cavity_hit):
                continue
            mismatch = components[owners[i]] != strip.support.component
            h = i
            for _ in range(6):
                if parent[h] < 0 or np.linalg.norm(vertices[h]-q) > .032:
                    break
                h = int(parent[h])
            align = unit(q-vertices[h]) @ tangent
            choices.append((2.6*gap+.16*distance[i]+.028*mismatch+.12*max(0.,-align), i, bridge))
        if not choices:
            continue
        _, i, bridge = min(choices)
        chain = [i]
        while parent[chain[-1]] >= 0:
            chain.append(int(parent[chain[-1]]))
        path = vertices[chain[::-1]]
        if len(path) > 1:
            path = fair(resample(path, max(7,min(43,int(arc_length(path)[-1]/.012)+1))), 18., .020)
        if bridge is not None:
            path = np.vstack((path, bridge[1:]))
        if len(path) > 1 and np.linalg.norm(path[-1]-p) < .010:
            path = path[:-1]
        result.append(replace(strip,prefix=path))
        contacts += 1
    return result, contacts


def build(analysis, exclude=()):
    gap = lambda points: solid_gap(analysis, points)
    partitions, long = [], []
    for p in analysis.patches:
        if p.component in exclude:
            continue
        # OFF is the deliberately fast geometric fallback. It has no clean
        # UV contract to coalesce, so avoid the full triangle RAG and split
        # the native patch directly at extreme normal reversals.
        blocks = (_semantic_blocks(p, analysis, smart_uv=True)
                  if analysis.smart_uv_clean else [p])
        for block in blocks:
            if _hanging_tube(block):
                strip = _fit_chart(block, gap)
                if strip is not None:
                    long.append(strip)
                    continue
            # Clean Smart UV islands have already been coalesced by the RAG.
            # Keep their broad sheets intact; only disconnects and extreme
            # reversals (dot < .25) get chart-split before branch fitting.
            partitions.extend(_chart_components(
                block, dot_threshold=.25 if analysis.smart_uv_clean else .80))
    measured = [*long]
    for chart in partitions:
        measured.extend(_fit_chart_branches(chart, gap))
    return measured, len(partitions)+len(long)


def mass(strips):
    area = np.asarray([s.area for s in strips])
    positive = np.asarray([s.volume for s in strips])
    base = area / area.sum()
    if not positive.any():
        return base
    # Use measured cross-sectional volume only as a small density increment.
    # A single-sided strip gets the same area entitlement as a closed one.
    return base + .22 * positive / positive.sum()


def sample_pair(strip, lanes, ends, count, inner_override=None):
    """Evaluate outer and inner strip surfaces in one pass."""
    arc = arc_length(strip.center)
    arc /= arc[-1]
    u = np.clip(lanes*(LANES-1), 0., LANES-1.000001)
    j = u.astype(np.intp)
    mix = (u-j)[:, None, None]
    outer_src = (1.-mix)*strip.outer[:, j].transpose(1, 0, 2) + mix*strip.outer[:, j+1].transpose(1, 0, 2)
    inner_arr = strip.inner if inner_override is None else inner_override
    inner_src = (1.-mix)*inner_arr[:, j].transpose(1, 0, 2) + mix*inner_arr[:, j+1].transpose(1, 0, 2)
    t = ends[:, None] * np.linspace(0., 1., count)
    i = np.minimum(np.maximum(np.searchsorted(arc, t)-1, 0), len(arc)-2)
    f = ((t-arc[i])/np.maximum(arc[i+1]-arc[i], 1e-9))[..., None]
    row = np.arange(len(u))[:, None]
    outer = (1.-f)*outer_src[row, i] + f*outer_src[row, i+1]
    inner = (1.-f)*inner_src[row, i] + f*inner_src[row, i+1]
    return outer, inner


def sample(strip, lanes, ends, depth, count):
    """Evaluate the same connected strip at distinct lateral and depth lanes."""
    arc = arc_length(strip.center)
    arc /= arc[-1]
    u = np.clip(lanes*(LANES-1), 0., LANES-1.000001)
    j = u.astype(np.intp)
    mix = (u-j)[:, None, None]
    outer = (1.-mix)*strip.outer[:, j].transpose(1, 0, 2) + mix*strip.outer[:, j+1].transpose(1, 0, 2)
    inner = (1.-mix)*strip.inner[:, j].transpose(1, 0, 2) + mix*strip.inner[:, j+1].transpose(1, 0, 2)
    # One physical depth lane over the full shaft; no late cross-section tuck.
    body = outer + (1. - depth[:, None, None])*(inner - outer)
    t = ends[:, None] * np.linspace(0., 1., count)
    i = np.minimum(np.maximum(np.searchsorted(arc, t)-1, 0), len(arc)-2)
    f = ((t-arc[i])/np.maximum(arc[i+1]-arc[i], 1e-9))[..., None]
    row = np.arange(len(u))[:, None]
    return (1.-f)*body[row, i] + f*body[row, i+1]


def plait_axis(cloud, initial, outward):
    """Bounded perpendicular sections around a provisional 3D lobe centerline."""
    center = resample(initial, 81)
    reach = None
    for _ in range(3):
        tangent = unit(np.gradient(center, axis=0))
        normal, across = transport(center, outward)
        centers, span = [], []
        for p, t, u, v in zip(center, tangent, across, normal):
            delta = cloud - p
            along = delta @ t
            norm = np.linalg.norm(delta, axis=1)
            near = delta[(abs(along) < .021) & (norm < .125)]
            if len(near) < 9:
                centers.append(p)
                span.append(None)
                continue
            local = near @ np.stack((u, v), axis=1)
            lo, hi = np.quantile(local, (.046, .954), axis=0)
            shift = .5*(lo + hi)
            centers.append(p + .65*(shift[0]*u + shift[1]*v))
            span.append(.5*(hi-lo))
        ok = np.array([i for i, q in enumerate(span) if q is not None])
        if len(ok) < .72*len(center):
            return None
        reach = np.stack([span[i] for i in ok])
        reach = np.column_stack([np.interp(np.arange(len(center)), ok, col) for col in reach.T])
        center = fair(np.array(centers), 38., .018)
    arc = arc_length(center)
    axial = np.linspace(0., arc[-1], len(center))
    center = resample(center, len(center))
    reach = np.column_stack([np.interp(axial, arc, col) for col in fair(reach, 29.).T])
    normal, across = transport(center, outward)
    return center, across, normal, reach, axial


def plait_tassels(patches, center, radius):
    """Trace distal continuations on their own surface, including upward returns."""
    tip, tangent = center[-1], unit(center[-1]-center[-6])
    candidates = []
    for p in patches:
        vertices = p.vertices
        offset = vertices-tip
        length = np.linalg.norm(offset, axis=1)
        forward = offset @ tangent
        if p.area > .48 or np.min(length) > max(.053, radius) or np.max(forward) < .038:
            continue
        # Traverse a surface-connected lobe, not a vertical projection.
        seeds = np.flatnonzero((length < max(.037, .65*radius)) & (forward < .027) & (forward > -.036))
        if not len(seeds):
            continue
        dist, parent, _, _ = _intrinsic(vertices, p.indices, seeds)
        end = np.flatnonzero(np.isfinite(dist) & (dist > .076) & (forward > -.013) & (length < .265))
        if not len(end):
            continue
        corners = np.argsort(dist[end], kind='stable')
        for i in end[corners[np.linspace(max(0, len(end)-54), len(end)-1, min(13,len(end)), dtype=int)]]:
            chain = [int(i)]
            while parent[chain[-1]] >= 0:
                chain.append(int(parent[chain[-1]]))
            path = fair(resample(vertices[chain[::-1]], 33), 16., .012)
            distance = arc_length(path)[-1]
            if not .084 < distance < .35 or np.linalg.norm(path[0]-tip) > .068:
                continue
            start_dir = unit(path[5]-path[0])
            if start_dir @ tangent < -.57 or np.max((path-tip) @ tangent) < .052:
                continue
            upswing = max(0., path[-1,2]-path[:,2].min())
            score = distance + 1.45*upswing - .29*np.linalg.norm(path[0]-tip)
            candidates.append((float(score),path))
    selected = []
    for _, path in sorted(candidates, key=lambda row:-row[0]):
        if any(np.mean(np.linalg.norm(path-q,axis=1)) < .026 for q in selected):
            continue
        selected.append(path)
        if len(selected) == 3:
            break
    return tuple(selected)


def woven_strips(analysis):
    """Three rounded, alternating bundles on the measured arc-length profile."""
    result = []
    for profile in analysis.side_plaits:
        owners = [p for p in analysis.patches if p.component in profile.components]
        if not owners:
            continue
        owner = max(owners, key=lambda p: p.area)
        area = sum(p.area for p in owners) / 3.
        center, side, normal = profile.center, profile.across, profile.outward
        length = arc_length(center)
        s = length / length[-1]
        width, depth = profile.width, profile.depth
        for b in range(3):
            phase = profile.phase + b*(2.*np.pi/3.)
            weave = quintic(s/.15) * profile.woven
            x = .55*width*np.sin(phase)*weave
            y = .26*depth*np.sin(2.*phase)*weave
            path = center + x[:, None]*side + y[:, None]*normal
            frame, across = transport(path, normal[0])
            bulb = .98 - .07*np.cos(2.*phase)
            w = .46*width*bulb
            h = .49*depth*bulb
            terminal = profile.tassels[b % len(profile.tassels)] if profile.tassels else None
            if terminal is not None:
                keep = len(path)-4
                terminal = terminal.copy()
                u = np.linspace(0., 1., len(terminal))
                terminal += (1. - quintic(u/.38))[:, None]*(path[keep-1] - terminal[0])
                path = np.vstack((path[:keep], terminal[1:]))
                path = fair(path, 14., .017)
                frame, across = transport(path, normal[0])
                flare = (1. - .79*quintic((u[1:]-.24)/.76))*(.81 + .19*np.sin(np.pi*u[1:]))
                w = np.r_[w[:keep], w[keep-1]*flare]
                h = np.r_[h[:keep], h[keep-1]*flare]
            else:
                w *= 1. - .64*quintic((s-.87)/.13)
                h *= 1. - .64*quintic((s-.87)/.13)
            u = np.linspace(-.972, .972, LANES)
            ext = np.sqrt(1. - u*u)
            surface = path[:, None] + (w[:, None]*u)[..., None]*across[:, None]
            shell = (h[:, None]*ext)[..., None]*frame[:, None]
            result.append(Strip(surface+shell, surface-shell, owner, area,
                                float(np.trapezoid(np.pi*w*h, x=arc_length(path))), bundle=b))
    return result
