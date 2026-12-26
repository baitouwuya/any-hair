"""Classic XGen preparation. All geometry and distances here are in Maya cm."""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import pairwise
import math
import zlib

import numpy as np


COLUMNS = ("root_triangle", "source_component", "foreground_tier", "updo_region",
           "braid_bundle", "scalp_gather_end")


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def _basis(n, u):
    """Four nonzero Cox-de Boor weights per row on the clamped [0,n-3] domain."""
    x = np.asarray(u) * (n - 3)
    first = np.minimum(x.astype(np.int64), n - 4)
    span = first + 3
    knots = np.clip(np.arange(n + 4) - 3, 0, n - 3)
    weights = np.zeros((len(x), 4))
    weights[:, 0] = 1
    for degree in range(1, 4):
        carry = 0.
        for j in range(degree):
            left = knots[span + j + 1 - degree]
            right = knots[span + j + 1]
            w = weights[:, j] / (right - left)
            weights[:, j] = carry + (right - x) * w
            carry = (x - left) * w
        weights[:, degree] = carry
    return first[:, None] + np.arange(4), weights


def evaluate(points, u):
    index, weights = _basis(len(points), u)
    return np.einsum("ij,ijk->ik", weights, points[index])


def _matrix(n, u):
    index, weights = _basis(n, u)
    matrix = np.zeros((len(u), n))
    matrix[np.arange(len(u))[:, None], index] = weights
    return matrix


def _greville(n):
    knots = np.clip(np.arange(n + 4) - 3, 0, n - 3)
    return (knots[1:n+1] + knots[2:n+2] + knots[3:n+3]) / (3. * (n - 3))


def _arc(points):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def fit_cubic(points, count, gather=0, surface=None, comb=None):
    """Return controls, fractional CV stations and clearance status, or None for lines."""
    p = points.astype(np.float64) - points[0]
    lengths = np.linalg.norm(p, axis=1)
    if not lengths.max():
        raise ValueError("Cannot resample a zero-length XGen guide")
    tangent = _unit(p[np.flatnonzero(lengths)[0]])
    if np.max(np.linalg.norm(np.cross(p, tangent), axis=1)) <= 1e-6 * lengths.max():
        return None

    # Integrate a positive metric along the evaluated curve. Allocate additional
    # parameter space at the launch and around a known gather departure.
    u = np.linspace(0., 1., max(192, 12 * (len(p) - 3)) + 1)
    samples = evaluate(p, u)
    arc = _arc(samples)
    length = arc[-1]
    extra = min(.32, .055 * (count - 3)) * length
    metric = arc + extra * (1. - np.exp(-arc / 1.45))
    source_stations = _greville(len(p))
    if 1 < gather < len(p) - 1:
        throat = np.interp(source_stations[gather], u, arc)
        metric += .16 * length * (1. + np.tanh((arc - throat) / 1.2)) * .5
    metric -= metric[0]
    metric /= metric[-1]
    # Uniform target samples keep the normal equations well conditioned even
    # when the source has very long spans or repeated controls.
    v = np.linspace(0., 1., len(u))
    source_u = np.interp(v, metric, u)
    target = evaluate(p, source_u)
    if comb is not None:
        normal, direction = comb
        # Turn the projected displacement, retaining the authored loft and
        # section radius. Fade back to the donor before its distal lock.
        s = np.interp(v, metric, arc)
        fade = np.clip((s - 1.5) / 5., 0., 1.)
        blend = .85 * (1. - fade**2 * (3. - 2.*fade)) * np.minimum(1., (length-s) / 2.)
        flat = target - (target @ normal)[:, None] * normal
        radius = np.linalg.norm(flat, axis=1, keepdims=True)
        turned = _unit(flat * (1. - blend[:, None]) + direction * radius * blend[:, None])
        target += turned * radius - flat
        pitch = np.clip(tangent @ normal, .26, .74)
        tangent = direction * np.sqrt(1. - pitch*pitch) + normal * pitch
    basis = _matrix(count, v)
    reg = np.diff(np.eye(count), n=2, axis=0) * .04
    design = np.vstack((basis, reg))
    rhs = np.vstack((target, np.zeros((count - 2, 3)))) - design[:, -1:] * p[-1]
    # Eliminate Q2..Q(m-2), solve the remaining scalar problem for alpha,
    # then back-substitute. Clipping alpha still gives the constrained optimum.
    free = design[:, 2:-1]
    axis = design[:, 1:2] * tangent
    solution = np.linalg.solve(free.T @ free, free.T @ np.hstack((rhs, axis)))
    base, slope = solution[:, :3], solution[:, 3:]
    residual = axis - free @ slope
    alpha = np.sum(residual * (rhs - free @ base)) / np.sum(residual * residual)
    step = np.interp(1. / (count - 3), metric, arc)
    upper = min(.75 * step, 1.2)
    alpha = np.clip(alpha, min(.025 * step, upper), upper)
    q = np.vstack((np.zeros(3), alpha * tangent, base - alpha * slope, p[-1])) + points[0]
    q[-1] = points[-1]
    clear = surface is None or _clear_launch(q, surface, comb is not None)
    stations = np.interp(np.interp(_greville(count), metric, u), source_stations, np.arange(len(p)))
    return q, stations, clear


def _clear_launch(q, surface, comb=False):
    """Project violated sample constraints onto the free near-root controls."""
    tangent = _unit(q[1] - q[0])
    handle = np.linalg.norm(q[1] - q[0])
    u = np.linspace(0., 1., 32 * (len(q) - 3) + 1)
    original = q.copy()
    pin_clear = None
    for _ in range(24):
        # Avoid a short, folded second edge after fitting or lifting Q2.
        # Shorten on the ray first. A combed handle can also follow the chord.
        if comb and tangent @ _unit(q[2] - q[1]) < .78:
            chord = q[2] - q[0]
            handle = min(handle, .35 * np.linalg.norm(chord))
            tangent = _unit(tangent * .3 + _unit(chord) * .7)
            q[1] = q[0] + tangent * handle
        # Locate the first 35 mm, then sample at <= 0.125 mm arc intervals.
        arc = _arc(evaluate(q, u))
        end = min(3.5, arc[-1])
        stations = np.linspace(0., end, 289)[1:]
        v = np.interp(stations, arc, u)
        basis = _matrix(len(q), v)
        positions = np.vstack((q[0], basis @ q, q[-1]))
        closest, triangles = surface.closest(positions)
        normals = surface.outward[triangles]
        signed = np.einsum("ij,ij->i", positions - closest, normals)
        # Distant tips may project behind an unrelated fold. Their signed
        # distance says nothing about the launch and must never mask it.
        if arc[-1] > 3.5:
            signed[-1] = 0.
        if pin_clear is None:
            pin_clear = signed[0] >= -1e-5 and signed[-1] >= -1e-5
        # An authored pin below the skin cannot have zero clearance at the
        # endpoint. Fade its existing depth smoothly, without allowing an
        # arbitrarily large correction through a vanishing basis weight.
        for depth, distance in ((-signed[0], stations), (-signed[-1], arc[-1] - stations)):
            if depth > 0.:
                ramp = np.minimum(1., distance / min(.25 * arc[-1], max(.25, 4. * depth)))
                signed[1:-1] += depth * (1. - ramp*ramp*(3. - 2.*ramp))
        signed, normals = signed[1:-1], normals[1:-1]
        if pin_clear:
            signed = signed - (.025 if comb else .008) * np.minimum(1., stations / .18)
        # Normally Q2 and Q3 cover the immediate launch. Beyond their core
        # support, retain Q4..Q(m-2) so mid-stem chords clear convex skulls.
        weights = basis[:, 2:-1].copy()
        near = weights[:, :2].sum(1) > .75
        weights[near, 2:] = 0.
        strength = np.sum(weights * weights, axis=1)
        # Combed launches share the lift across both handles so a grazing
        # first span cannot amplify a tiny violation through Q2 alone.
        ray = basis[:, 1] * (normals @ tangent)
        if comb:
            strength += basis[:, 1]**2
        bad = (signed < -1e-6) & (strength > 1e-12)
        if not bad.any():
            return True
        severity = np.where(bad, -signed / np.sqrt(np.maximum(strength, 1e-12)), 0.)
        i = severity.argmax()
        deficit = -signed[i] * 1.02 + 1e-5
        if comb:
            lift = deficit / strength[i]
            q[1] += basis[i, 1] * normals[i] * lift
            tangent = _unit(q[1] - q[0])
        else:
            alpha = np.dot(q[1] - q[0], tangent)
            change = np.clip(deficit * ray[i] / (strength[i] + ray[i]**2),
                             .25 * handle - alpha, min(1.2, 1.5 * handle) - alpha)
            q[1] += change * tangent
            lift = (deficit - change * ray[i]) / strength[i]
        q[2:-1] += weights[i, :, None] * normals[i] * lift
        offset = q[2:-1] - original[2:-1]
        limit = min(3.5, arc[-1])
        q[2:-1] = original[2:-1] + offset / np.maximum(1., np.linalg.norm(offset, axis=1, keepdims=True) / limit)
    return False


def _triangle_points(p, tri, normals):
    """Closest points for corresponding query/triangle pairs, including edges."""
    a, b, c = tri.transpose(1, 0, 2)
    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)
    projected = p - dot(p - a, normals)[:, None] * normals
    inside = np.ones(len(p), bool)
    best = np.full(len(p), np.inf)
    nearest = a.copy()
    for start, stop in ((a, b), (b, c), (c, a)):
        edge = stop - start
        inside &= dot(np.cross(edge, p - start), normals) >= 0.
        t = np.clip(dot(p - start, edge) / np.maximum(dot(edge, edge), 1e-30), 0., 1.)
        foot = start + t[:, None] * edge
        d = dot(p - foot, p - foot)
        use = d < best
        nearest[use], best[use] = foot[use], d[use]
    nearest[inside] = projected[inside]
    return nearest


class Surface:
    """Face dual graph for geodesics and a triangle AABB tree for exact projections."""
    def __init__(self, scalp):
        vertices = np.asarray(scalp.vertices, np.float64)
        faces = scalp.faces
        counts = np.array(list(map(len, faces)))
        corners = np.concatenate(faces).astype(np.int64)
        starts = np.cumsum(counts) - counts
        self.centers = np.add.reduceat(vertices[corners], starts) / counts[:, None]
        self.faces = faces
        self.graph = [[] for _ in faces]
        edges = {}
        for i, face in enumerate(faces):
            for a, b in zip(face, (*face[1:], face[0])):
                key = (min(a, b), max(a, b))
                j = edges.setdefault(key, i)
                if i != j:
                    d = math.dist(self.centers[i], self.centers[j])
                    self.graph[i].append((j, d))
                    self.graph[j].append((i, d))
        # Fan triangulation retains polygon IDs for the Maya face payload.
        owners = np.repeat(np.arange(len(faces)), counts - 2)
        k = np.arange(len(owners)) + 2 * owners + 1
        tri = vertices[corners[np.column_stack((starts[owners], k, k + 1))]]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.area = np.bincount(owners, .5 * np.linalg.norm(normal, axis=1), minlength=len(faces))
        valid = np.linalg.norm(normal, axis=1) > 0.
        if not valid.any():
            raise ValueError("The binding scalp has no non-degenerate triangles")
        self.tri, self.owner = tri[valid], owners[valid]
        self.normals = _unit(normal[valid])
        self.outward = self.normals.copy()
        if scalp.normals is not None:
            face_normals = np.add.reduceat(scalp.normals, starts)
            reverse = np.sum(face_normals[self.owner] * self.normals, axis=1) < 0.
            self.outward[reverse] *= -1
        low, high = self.tri.min(1), self.tri.max(1)
        centers = low + high

        def build(ids):
            lo, hi = low[ids].min(0), high[ids].max(0)
            if len(ids) <= 16:
                return lo, hi, ids, None
            axis = (hi - lo).argmax()
            mid = len(ids) // 2
            ids = ids[np.argpartition(centers[ids, axis], mid)]
            return lo, hi, build(ids[:mid]), build(ids[mid:])
        self.tree = build(np.arange(len(self.tri)))

    def closest(self, points, hints=None):
        points = np.asarray(points, np.float64)
        ids = np.zeros(len(points), dtype=np.int64)
        if hints is not None:
            ids = np.where((hints >= 0) & (hints < len(self.tri)), hints, 0)
        nearest = _triangle_points(points, self.tri[ids], self.normals[ids])
        best = np.sum((nearest - points)**2, axis=1)

        def visit(node, rows):
            lo, hi, left, right = node
            p = points[rows]
            outside = np.maximum(np.maximum(lo - p, p - hi), 0.)
            rows = rows[np.sum(outside**2, axis=1) < best[rows]]
            if not len(rows):
                return
            if right is not None:
                center = points[rows].mean(0)
                if math.dist(center, (left[0]+left[1])*.5) > math.dist(center, (right[0]+right[1])*.5):
                    left, right = right, left
                visit(left, rows)
                visit(right, rows)
                return
            p = np.repeat(points[rows], len(left), axis=0)
            candidates = np.tile(left, len(rows))
            q = _triangle_points(p, self.tri[candidates], self.normals[candidates])
            d = np.sum((p - q)**2, axis=1).reshape(len(rows), -1)
            j = d.argmin(1)
            distance = d[np.arange(len(rows)), j]
            take = distance < best[rows]
            chosen = rows[take]
            best[chosen], ids[chosen] = distance[take], left[j[take]]
            nearest[chosen] = q.reshape(len(rows), -1, 3)[take, j[take]]
        visit(self.tree, np.arange(len(points)))
        return nearest, ids

    def flood(self, seeds, distances=None):
        """Multi-source Dijkstra. A prior distance field prunes incremental FPS updates."""
        if distances is None:
            distances = np.full(len(self.graph), np.inf)
        owners = np.full(len(distances), -1, dtype=np.int64)
        queue = []
        for face, label in seeds:
            if distances[face] > 0:
                distances[face], owners[face] = 0., label
                heappush(queue, (0., int(face), label))
        while queue:
            d, face, label = heappop(queue)
            if d > distances[face]:
                continue
            for other, cost in self.graph[face]:
                if d + cost < distances[other]:
                    distances[other], owners[other] = d + cost, label
                    heappush(queue, (d + cost, other, label))
        return owners


def _layers(points, offsets, columns):
    """Native MTG_UPDO_* and MTG_TIER_* values. Lock IDs are not structures."""
    n = len(offsets) - 1
    missing = np.full(n, -1)
    updo = columns.get("updo_region", missing)
    tier = columns.get("foreground_tier", missing)
    bundles = columns.get("braid_bundle", missing)
    component = columns.get("source_component", missing)
    gather = columns.get("scalp_gather_end", missing)
    names = np.full(n, "base_hair", dtype=object)
    roots = points[offsets[:-1]].astype(np.float64)
    fringe = (tier == 2) | (updo == 3)
    # Tier is a foreground hint, not an anatomical label. Infer the front
    # from the dominant footprint in the Maya horizontal plane (any yaw).
    if fringe.sum() >= 6 and not fringe.all():
        horizontal = roots[:, [0, 2]]
        span = np.ptp(horizontal, axis=0)
        radial = horizontal - (horizontal.min(0) + .5 * span)
        front = np.median(radial[fringe], axis=0)
        if np.linalg.norm(front) > .1 * span.max():
            fringe &= (radial @ _unit(front) > .18 * span.max())
    names[fringe] = "fringe"
    names[updo == 1] = "bun"
    braids = {}
    for i in np.flatnonzero((bundles >= 0) | (updo == 2)):
        key = ("bundle", bundles[i]) if bundles[i] >= 0 else ("component", component[i])
        names[i] = braids.setdefault(key, f"braid_{len(braids)+1:02d}")

    # Ordinary scalp ramps also have a gather index. Require convergence from
    # separated roots before treating an untagged ramp as a ponytail.
    eligible = (names == "base_hair") & (updo < 0) & (gather > 1) & (gather < np.diff(offsets) - 1)
    # A partial stream can omit gather indices altogether. A tight waist
    # shared by several members of one source component supplies a fallback.
    if "source_component" in columns:
        gather = gather.copy()
        unknown = (component >= 0) & (updo < 0) & (names == "base_hair") & (gather <= 0)
        for key in np.unique(component[unknown]):
            rows = np.flatnonzero(unknown & (component == key))
            if len(rows) < 3:
                continue
            spread = np.linalg.norm(np.ptp(roots[rows], axis=0))
            if spread < 1.:
                continue
            stations = np.rint((np.diff(offsets)[rows, None]-1) * np.linspace(.15, .75, 13)).astype(int)
            samples = points[offsets[rows, None] + stations]
            widths = np.linalg.norm(np.ptp(samples, axis=0), axis=1)
            k = widths.argmin()
            if widths[k] < min(.8, .25 * spread) and widths[-1] > 1.5 * widths[k]:
                gather[rows] = stations[:, k]
                eligible[rows] = (gather[rows] > 1) & (gather[rows] < np.diff(offsets)[rows]-1)
    clusters = []
    for i in np.flatnonzero(eligible):
        throat = points[offsets[i] + gather[i]]
        if math.dist(roots[i], throat) < .6:
            continue
        nearest = min(clusters, key=lambda item: math.dist(item[0], throat), default=None)
        if nearest is None or math.dist(nearest[0], throat) > 1.25:
            clusters.append((throat, [i]))
        else:
            nearest[1].append(i)
    tail = 0
    min_members = max(2, int(math.ceil(.045 * n)))
    min_spread = 2.2 if n >= 45 else .6
    max_ratio = .42 if n >= 45 else .6
    for _, rows in clusters:
        if len(rows) < min_members:
            continue
        throat = points[offsets[rows] + gather[rows]]
        spread = np.linalg.norm(np.ptp(roots[rows], axis=0))
        if spread >= min_spread and np.linalg.norm(np.ptp(throat, axis=0)) < max_ratio * spread:
            tail += 1
            names[rows] = f"tail_{tail:02d}"
    return names


def _stem(points, degree):
    if degree == 3:
        points = evaluate(points, np.linspace(0., 1., max(32, 3 * len(points))))
    arc = _arc(points)
    # Short strands use their middle section. Never compare the distant tips.
    a = min(.3, .2 * arc[-1])
    def heading(distance):
        b = min(distance, .85 * arc[-1])
        return _unit(np.array([np.interp(b, arc, axis) - np.interp(a, arc, axis) for axis in points.T]))
    return heading(1.5) + .55 * heading(4.5)


def _flow_patches(surface, rows, faces, roots, flow, components, quality):
    """Connect neighboring surface Voronoi cells across coherent stem directions."""
    cells = {}
    for i in rows:
        cells.setdefault(faces[i], []).append(i)
    distances = np.full(len(surface.graph), np.inf)
    field = surface.flood(((f, group[0]) for f, group in cells.items()), distances)
    neighbors = {i: set() for i in rows}
    gaps = {}
    for group in cells.values():
        for i in group:
            if i != group[0]:
                neighbors[i].add(group[0])
                neighbors[group[0]].add(i)
    for f, links in enumerate(surface.graph):
        i = field[f]
        if i < 0:
            continue
        for g, cost in links:
            j = field[g]
            if j != i and j >= 0:
                neighbors[i].add(j)
                gaps[i, j] = min(gaps.get((i, j), np.inf), distances[f] + cost + distances[g])

    parent = {i: i for i in rows}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # A single counter-flow hair should not earn a protected region of its own.
    smooth = {}
    for i, near in neighbors.items():
        local = [j for j in sorted(near) if gaps.get((i, j), 0.) <= 2.5 and math.dist(roots[i], roots[j]) <= 2.5]
        smooth[i] = flow[i]
        if not local:
            continue
        mean = flow[local].mean(0)
        agreement = float(flow[i] @ mean)
        quality[i] = np.clip(.72 + .28 * agreement, .3, 1.)
        # Opposing trajectories that converge within the launch interval
        # are crossings. Diverging parting banks should not be penalized.
        delta = roots[local] - roots[i]
        relative = flow[i] - flow[local]
        speed2 = np.sum(relative**2, axis=1)
        t = np.sum(relative * delta, axis=1) / np.maximum(speed2, 1e-12)
        misses = np.linalg.norm(delta - relative * t[:, None], axis=1)
        if np.any((t > 0.) & (t < 1.5) & (misses < .12) & (speed2 > .25)):
            quality[i] *= .5
        if len(local) >= 2 and agreement < -.5:
            smooth[i] = _unit(mean)
            quality[i] = .15
    cluster_sum = {i: np.asarray(smooth[i], dtype=np.float64).copy() for i in rows}
    cluster_members = {i: [i] for i in rows}
    for i, near in neighbors.items():
        for j in sorted(near):
            if i >= j:
                continue
            ra, rb = find(i), find(j)
            if ra == rb:
                continue
            same = components[i] < 0 or components[j] < 0 or components[i] == components[j]
            distance = max(gaps.get((i, j), 0.), math.dist(roots[i], roots[j]))
            same_face = faces[i] == faces[j]
            if not same_face:
                if not (distance <= (4. if same else 2.5) and float(smooth[i] @ smooth[j]) >= (.55 if same else .70)):
                    continue
                merged_sum = cluster_sum[ra] + cluster_sum[rb]
                merged_norm = float(np.linalg.norm(merged_sum))
                if merged_norm <= 1e-12:
                    continue
                merged_dir = merged_sum / merged_norm
                if (any(float(smooth[m] @ merged_dir) < .58 for m in cluster_members[ra]) or
                        any(float(smooth[m] @ merged_dir) < .58 for m in cluster_members[rb])):
                    continue
            parent[rb] = ra
            cluster_sum[ra] = cluster_sum[ra] + cluster_sum[rb]
            cluster_members[ra].extend(cluster_members[rb])
    # Keep the dual edges for a second pass with the actual export counts.
    # Prefer short, aligned boundaries. A distant matching lock across a part
    # cannot annex a cell on the other side of the head.
    edges = sorted((max(gaps.get((i, j), 0.), math.dist(roots[i], roots[j])) +
                    2. * (1. - float(smooth[i] @ smooth[j])), i, j)
                   for i, near in neighbors.items() for j in near if i < j)
    labels = {}
    return [labels.setdefault(find(i), len(labels) + 1) for i in rows], field, edges


def _consolidate(regions, rows, picked, edges, minimum):
    """Union entire neighboring cells, including cells with no surviving seed."""
    counts = np.bincount(regions[picked], minlength=int(regions[rows].max()) + 1)
    parent = list(range(len(counts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, i, j in edges:
        a, b = find(regions[i]), find(regions[j])
        if a != b and min(counts[a], counts[b]) < minimum:
            parent[b] = a
            counts[a] += counts[b]
    labels = {}
    regions[rows] = [labels.setdefault(find(regions[i]), len(labels)+1) for i in rows]


@dataclass(frozen=True)
class Layout:
    layers: np.ndarray
    regions: np.ndarray
    face_regions: dict[str, np.ndarray]
    topology: tuple[int, int] | None

    def payload(self):
        """Run-length encode zero (inactive) and positive per-face region labels."""
        def runs(values):
            if not len(values):
                return []
            edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
            return [(int(b - a), int(values[a])) for a, b in pairwise(edges)]

        layers = []
        for name in sorted(set(self.layers)):
            rows = np.flatnonzero(self.layers == name)
            labels = self.face_regions.get(name, np.empty(0, int))
            layers.append((name, (rows + 1).tolist(), self.regions[rows].tolist(), runs(labels)))
        if len(layers) == 1 and not layers[0][-1]:
            return None
        return self.topology, layers


def _topology(faces):
    # Vertex order around an individual polygon may reverse during ABC import.
    checksum = 0
    for face in faces:
        checksum = zlib.crc32(np.asarray([len(face), *sorted(face)], dtype="<i4").tobytes(), checksum)
    return len(faces), checksum & 0xffffffff


class Preparation:
    def __init__(self, data, offsets, scalp):
        self.roots = data.points[offsets[:-1]].astype(np.float64)
        q_idx = offsets[:-1, None] + np.rint((np.diff(offsets)[:, None] - 1) * np.array([.25, .5, .75, 1.])).astype(np.int64)
        self.body = data.points[q_idx].astype(np.float64)
        columns = data.semantics or {}
        self.layers = _layers(data.points, offsets, columns)
        n = len(self.roots)
        self.quality = np.ones(n)
        self.regions = np.ones(n, int)
        self.surface = None
        self.fields = {}
        self.combs = {}
        if scalp is None:
            return
        self.surface = surface = Surface(scalp)
        _, triangles = surface.closest(self.roots, columns.get("root_triangle"))
        self.faces = surface.owner[triangles]
        self.normals = normals = surface.outward[triangles]
        stems = _unit(np.array([_stem(data.points[a:b], data.degree) for a, b in pairwise(offsets)]))
        projected = stems - normals * np.sum(stems * normals, axis=1)[:, None]
        flow = np.where(np.linalg.norm(projected, axis=1)[:, None] > .15, _unit(projected), stems)
        self.flow = flow
        self.edges = {}
        self.owner = surface.flood(zip(self.faces, range(n)))
        components = columns.get("source_component", np.full(n, -1))
        for name in sorted(set(self.layers)):
            rows = np.flatnonzero(self.layers == name)
            self.regions[rows], self.fields[name], self.edges[name] = _flow_patches(
                surface, rows, self.faces, self.roots, flow, components, self.quality)
            if len(rows) >= 6:
                _consolidate(self.regions, rows, rows, self.edges[name], 6)

    def select(self, cap):
        """Area-weighted coverage with distal plait reach and per-description floor."""
        _, root_ids = np.unique(self.roots, axis=0, return_inverse=True)
        available = np.ones(len(self.roots), bool)
        layers = {}
        for i, name in enumerate(self.layers):
            layers.setdefault(name, []).append(i)
        valid = self.owner >= 0
        area = np.bincount(self.owner[valid], self.surface.area[valid], minlength=len(self.roots))
        mean_area = area.sum() / max(1, len(self.roots))
        weights = {}
        patch_area = np.zeros(len(area))
        for name, rows in layers.items():
            layers[name] = rows = np.array(rows)
            sizes = np.bincount(self.regions[rows], area[rows])
            patch_area[rows] = sizes[self.regions[rows]]
            layer_area = sizes.sum()
            if name.startswith("tail_"):
                w = .65 * layer_area
            elif name.startswith("braid_"):
                w = .58 * layer_area + .42 * len(rows) * mean_area
            else:
                w = layer_area
            weights[name] = max(1.e-9, w)
        seats = {name: 0 for name in layers}
        used = np.zeros(len(area))
        selected = []
        dist = np.full(len(self.surface.faces), np.inf)
        nearest = np.full(len(self.roots), np.inf)
        body_nearest = np.full(len(self.roots), np.inf)

        def priority(name):
            return (min(3, seats[name]), (seats[name] + 1) / weights[name])

        while len(selected) < cap and available.any():
            # Depleted strata (including roots shared with another layer) give
            # their seats back to the pool. Ties follow the first source row.
            active = [name for name, rows in layers.items() if available[rows].any()]
            name = min(active, key=priority)
            members = layers[name]
            candidates = members[available[members]]
            # Avoid consuming the last usable root of another protected layer.
            if len(candidates) > 1 and len(active) > 1:
                reserved = []
                for other in active:
                    if other != name and not seats[other]:
                        ids = np.unique(root_ids[available & (self.layers == other)])
                        if len(ids) == 1:
                            reserved.append(ids[0])
                free = candidates[~np.isin(root_ids[candidates], reserved)]
                if len(free):
                    candidates = free
            d = nearest[candidates]
            if name.startswith("braid_") and seats[name] > 0:
                db = np.where(np.isinf(body_nearest[candidates]), 0., body_nearest[candidates])
                d = np.where(d < .08, d, .35 * d + .65 * db)
            # Prefer disconnected components, then progressively relax the
            # exclusion radius as the remaining uncovered area shrinks.
            radius = .55 * d.max()
            demand = patch_area[candidates] / (1. + used[candidates])
            coverage = 1. + .18 * demand / max(1.e-9, demand.max())
            scores = np.where(d >= radius, np.where(np.isinf(d), 1., d) *
                              np.sqrt(self.quality[candidates]) * coverage, -1.)
            i = candidates[scores.argmax()]
            selected.append(i)
            seats[name] += 1
            used[members[self.regions[members] == self.regions[i]]] += 1
            available[root_ids == root_ids[i]] = False
            face = self.faces[i]
            self.surface.flood([(face, i)], dist)
            # The graph measures center-to-center steps. Blend the chord in
            # for roots near an edge without joining disconnected sheets.
            chord = np.linalg.norm(self.roots - self.roots[i], axis=1)
            distance = .35 * dist[self.faces] + .65 * chord
            same = self.faces == face
            distance[same] = chord[same]
            np.minimum(nearest, distance, out=nearest)
            np.minimum(body_nearest[members], np.linalg.norm(self.body[members] - self.body[i], axis=2).mean(1),
                       out=body_nearest[members])
        return np.sort(selected)

    def comb(self, rows):
        regions = self.regions.copy()
        for name in sorted(set(self.layers[rows])):
            members = np.flatnonzero(self.layers == name)
            picked = rows[self.layers[rows] == name]
            if len(members) >= 6:
                _consolidate(regions, members, picked, self.edges[name], 3)
                self._comb(picked, regions)

    def _comb(self, picked, regions):
        # Two normalized diffusion steps in each local tangent plane.
        # Keep each pin's elevation and leave separate parting banks alone.
        for label in np.unique(regions[picked]):
            ids = picked[regions[picked] == label]
            if len(ids) < 3:
                continue
            roots = self.roots[ids]
            normal = self.normals[ids]
            flow = self.flow[ids]
            d2 = np.sum((roots[:, None] - roots)**2, axis=2)
            weights = np.maximum(0., 1. - d2 / 9.)**2 * self.quality[ids]
            for _ in range(2):
                mean = weights @ flow
                flat = mean - normal * np.sum(mean * normal, axis=1, keepdims=True)
                flow = _unit(flat + .3 * flow)
            for i, direction in zip(ids, flow):
                if np.linalg.norm(direction) > .9:
                    self.combs[i] = self.normals[i], direction

    def fit_selection(self, data, offsets, rows, limit):
        """Replace an unfit launch only with a clear guide from its own bank."""
        fits = {}
        gather = (data.semantics or {}).get("scalp_gather_end")
        taken = set(map(tuple, self.roots[rows]))

        def fit(i):
            if i not in fits:
                path = data.points[offsets[i]:offsets[i+1]]
                fits[i] = (fit_cubic(path, limit, 0 if gather is None else gather[i], self.surface,
                                     self.combs.get(i)) if len(path) > limit else None)
            return fits[i]

        rows = rows.copy()
        for k, i in enumerate(rows):
            fitted = fit(i)
            if fitted is None or fitted[2]:
                continue
            # A narrow concavity may impose contradictory lift constraints.
            # Do not let an oscillating projection escape to the archive.
            bank = np.flatnonzero((self.layers == self.layers[i]) & (self.regions == self.regions[i]))
            for j in sorted(bank, key=lambda j: math.dist(self.roots[i], self.roots[j])):
                if tuple(self.roots[j]) in taken:
                    continue
                if i in self.combs:
                    n = self.normals[j]
                    direction = self.combs[i][1]
                    self.combs[j] = n, _unit(direction - n * (direction @ n))
                trial = fit(j)
                if trial is not None and trial[2]:
                    taken.add(tuple(self.roots[j]))
                    rows[k] = j
                    break
        return np.sort(rows), fits

    def layout(self, rows):
        names = self.layers[rows]
        regions = self.regions.copy()
        maps = {}
        if self.surface is not None:
            multiple = len(set(names)) > 1
            owner = self.owner
            for name in sorted(set(names)):
                picked = rows[names == name]
                members = np.flatnonzero(self.layers == name)
                if len(members) >= 6 or len(picked) < len(members):
                    _consolidate(regions, members, picked, self.edges[name], 3)
                field = self.fields[name]
                labels = np.where(field >= 0, regions[field], 0)
                labels[~np.isin(labels, regions[picked])] = 0
                if multiple:
                    # Partition by the original root footprint. Overlapping
                    # structures always retain their own occupied root faces.
                    mask = (owner >= 0) & (self.layers[owner] == name)
                    mask[self.faces[picked]] = True
                    labels[~mask] = 0
                elif len(set(regions[picked])) == 1:
                    continue
                if np.any(labels == 0) or labels.max() != labels.min():
                    maps[name] = labels
        topology = _topology(self.surface.faces) if maps else None
        return Layout(names, regions[rows], maps, topology)

