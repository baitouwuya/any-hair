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


def _guard_tip(q, reference, exit_direction):
    """Keep the fitted derivative in the forward half-space of each distal chord."""
    # A clamped cubic's derivative is a positive combination of consecutive
    # control edges. A least-squares handle can point backwards even when
    # every sampled position has small error. Retreat to the sampled polygon
    # only where necessary, without changing the pinned launch or endpoint.
    first = max(2, len(q) - 1 - math.ceil(.25 * (len(q) - 1)))
    axis = _unit(np.diff(reference[first-1:], axis=0))
    original = q[first:-1].copy()
    for scale in (1., .5, .25, .125, 0.):
        q[first:-1] = reference[first:-1] + scale * (original - reference[first:-1])
        edges = _unit(np.diff(q[first-1:], axis=0))
        if (edges[-1] @ exit_direction >= .35 and
                np.all(np.sum(edges * axis, axis=1) >= .35) and
                np.all(np.sum(edges[:-1] * edges[1:], axis=1) >= 0.)):
            return
    # With very few CVs the last Greville chord can span a whole curl.
    # Anchor the derivative to the actual incoming tangent in that case.
    if edges[-1] @ exit_direction < .35:
        handle = min(np.linalg.norm(q[-1] - q[-2]), .35 * np.linalg.norm(q[-1] - q[-3]))
        q[-2] = q[-1] - exit_direction * handle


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
    # Budget the launch and throat in spans. A percentage of total length
    # over-samples long straight ramps at the expense of plait and curl turns.
    spans = count - 3
    extra = min(.32, .055 * spans, 2.2 / spans) * length
    metric = arc + extra * (1. - np.exp(-arc / 1.45))
    source_stations = _greville(len(p))
    if 1 < gather < len(p) - 1:
        throat = np.interp(source_stations[gather], u, arc)
        metric += min(.16, 1. / spans) * length * (1. + np.tanh((arc - throat) / 1.2)) * .5
    # A third of a local span per radian, bounded so noisy tiny wiggles
    # cannot consume the arc-length budget.
    if spans >= 8:
        dirs = _unit(np.diff(samples, axis=0))
        bends = np.linalg.norm(np.diff(dirs, axis=0), axis=1).cumsum()
        metric += np.r_[0., bends, bends[-1]] * length / max(3. * spans, 3. * bends[-1])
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
    parameter = np.interp(_greville(count), metric, u)
    _guard_tip(q, evaluate(p, parameter) + points[0], _unit(samples[-1] - samples[-2]))
    stations = np.interp(parameter, source_stations, np.arange(len(p)))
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

    def crosses(self, q):
        """Test the launch polyline against actual triangles, including concave folds."""
        path = evaluate(q, np.linspace(0., 1., 64 * (len(q) - 3) + 1))
        arc = _arc(path)
        if arc[-1] <= .005:
            return False
        stations = np.r_[.005, arc[(arc > .005) & (arc < 3.)], min(3., arc[-1])]
        path = np.stack([np.interp(stations, arc, axis) for axis in path.T], axis=1)
        low, high = path.min(0), path.max(0)
        cells = []

        def visit(node):
            lo, hi, left, right = node
            if np.any(hi < low) or np.any(lo > high):
                return
            if right is None:
                cells.append(left)
            else:
                visit(left)
                visit(right)
        visit(self.tree)
        if not cells:
            return False
        ids = np.concatenate(cells)
        tri, normal = self.tri[ids], self.normals[ids]
        height = path @ normal.T - np.sum(tri[:, 0] * normal, axis=1)
        hit = (height[:-1] * height[1:] <= 0.) & (np.abs(np.diff(height, axis=0)) > 1.e-12)
        i, j = np.nonzero(hit)
        if not len(i):
            return False
        t = height[i, j] / (height[i, j] - height[i+1, j])
        point = path[i] + t[:, None] * (path[i+1] - path[i])
        foot = _triangle_points(point, tri[j], normal[j])
        return bool(np.any(np.linalg.norm(point - foot, axis=1) < 1.e-7))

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

    def pin_edges(self, field, picked, faces, roots):
        """Cover both faces of a shared edge when float32 cannot resolve the pin."""
        occupied = set(faces[picked])
        pairs = [(i, j) for i in picked for j, _ in self.graph[faces[i]] if j not in occupied]
        if not pairs:
            return list(occupied)
        # The reader may choose the other face after transforming cm to scene
        # units. Never change the root or overwrite another selected pin.
        ids, neighbors = np.asarray(pairs).T
        lo = np.searchsorted(self.owner, neighbors)
        hi = np.searchsorted(self.owner, neighbors, side="right")
        tri = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])
        ids = np.repeat(ids, hi - lo)
        p = roots[ids]
        foot = _triangle_points(p, self.tri[tri], self.normals[tri])
        touch = np.linalg.norm(foot - p, axis=1) <= 2.e-5
        for i, j in zip(ids[touch], self.owner[tri[touch]]):
            if j not in occupied:
                field[j] = i
                occupied.add(j)
        return list(occupied)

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
    # MTG_TIER_CHEEK and MTG_TIER_FRINGE are both foreground. A side
    # part, yaw or a swept root behind the ear must not change that label.
    fringe = (tier == 1) | (tier == 2) | (updo == 3)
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
    # Find untagged bangs by their distal envelope, never by clipping
    # tagged roots. Averaging unit bearings limits the leverage of long
    # asymmetric cheek locks. Leave ambiguous or sparse streams alone.
    fringe = names == "fringe"
    if fringe.sum() >= 6:
        horizontal = roots[:, [0, 2]]
        span = np.ptp(horizontal, axis=0)
        center = horizontal.min(0) + .5 * span
        tips = points[offsets[1:] - 1]
        bearing = tips[:, [0, 2]] - center
        falling = fringe & (tips[:, 1] < roots[:, 1] - .1 * span.max())
        axis = _unit(bearing[falling if falling.sum() >= 6 else fringe]).mean(0)
        if span.max() > 0. and np.linalg.norm(axis) > .45:
            front = bearing @ _unit(axis)
            framing = (front > .32 * span.max()) & (tips[:, 1] < roots[:, 1] - .1 * span.max())
            names[framing & (names == "base_hair") & (updo < 0)] = "fringe"
            # A swept tier can end at a rear tie. Growing that stroke on
            # an overlapping bangs patch sprays another tuft above the tie.
            swept = (front < -.12 * span.max()) & (tips[:, 1] > roots[:, 1])
            names[fringe & swept & (updo < 0)] = "base_hair"
    return names


def _trajectory(points, degree):
    """Launch directions in physical cm and the evaluated lock at equal arc fractions."""
    if degree == 3:
        points = evaluate(points, np.linspace(0., 1., max(32, 3 * len(points))))
    arc = _arc(points)
    a = min(.3, .2 * arc[-1])
    stations = np.r_[a, min(1.5, .85 * arc[-1]), min(4.5, .85 * arc[-1]),
                     arc[-1] * np.arange(1, 25) / 24.]
    sample = np.stack([np.interp(stations, arc, axis) for axis in points.T], axis=1)
    launch = _unit(sample[1]-sample[0])
    stem = launch + .55 * _unit(sample[2]-sample[0])
    return _unit(stem), sample[3:], launch


def _project_flow(direction, normal):
    flat = direction - normal * np.sum(direction * normal, axis=-1, keepdims=True)
    return np.where(np.linalg.norm(flat, axis=-1, keepdims=True) > .15, _unit(flat), direction)


def _coincident(path, others):
    """Test both shafts against finite segments, independent of root/arc alignment."""
    # A short contact (a crossover, tie or braid) is harmless. Suppress a
    # second driver if half the mid-to-distal stroke occupies the same tube.
    radius = .21  # cm, includes 0.1 mm for chordal sampling error
    hit = np.zeros(len(others), bool)
    near = np.flatnonzero(np.all((others.max(1) >= path.min(0)-radius) &
                                 (others.min(1) <= path.max(0)+radius), axis=1))
    if not len(near):
        return hit

    def covered(a, b):
        # Ignore the socket on both curves. A long scalp approach can pass
        # under every short lock in a different anatomical layer.
        b = b[:, 4:]
        v = np.diff(b, axis=1)[:, None]
        d = a[:, 6:, None] - b[:, None, :-1]
        t = np.clip(np.sum(d*v, axis=-1) / np.maximum(np.sum(v*v, axis=-1), 1.e-20), 0., 1.)
        gap = d - v * t[..., None]
        return (np.sum(gap*gap, axis=-1).min(-1) < radius**2).sum(1) >= 9

    for start in range(0, len(near), 128):
        ids = near[start:start+128]
        hit[ids] = covered(path[None], others[ids]) | covered(others[ids], path[None])
    return hit


def _jaw_clearance(centers, body, tier, paths=None):
    """Estimate room for XGen's root-relative translation on a populated scalp."""
    tips = body[tier == 2, -1]
    if len(tips) < 6:
        return None
    rays = tips - .5 * (centers.max(0) + centers.min(0))
    rays[:, 1] = 0.
    bearing = _unit(rays).mean(0)
    if np.linalg.norm(bearing) < .45:
        return None
    front = _unit(bearing)
    side = np.array([-front[2], 0., front[0]])
    across, along = centers @ side, centers @ front
    radius = .5 * np.ptp(across)
    if radius < 1.e-6:
        return None
    # The inferred cap stops above the temples. Use its breadth and roof
    # rather than the midpoint of its (often cropped) vertical extent.
    center = side * (.5 * (across.max() + across.min()))
    center += front * (.5 * (along.max() + along.min()) + .10 * radius)
    center[1] = centers[:, 1].max() - 1.12 * radius
    p = ((body if paths is None else paths) - center) / radius
    z = p[:, :, 1]
    jaw = np.clip((z + 1.35) / .82, 0., 1.)
    x = (p @ front + .07 - .26 * jaw) / (.60 + .20 * jaw)
    y = (p @ side) / (.565 + .10 * jaw)
    return np.maximum.reduce([.60 * (np.hypot(x, y)-1.), z+.37, -z-2.25]).min(1) * radius


class _Crown:
    """Upper support of the native curves, in 5 mm cells in the scalp plane."""

    def __init__(self, surface, body):
        centers = surface.centers
        self.island = np.full(len(centers), -1)
        for i in range(len(centers)):
            if self.island[i] >= 0:
                continue
            queue = [i]
            self.island[i] = i
            for face in queue:
                for j, _ in surface.graph[face]:
                    if self.island[j] < 0:
                        self.island[j] = i
                        queue.append(j)
        self.origin = centers.mean(0)
        self.low = centers[:, 1].max() - 2.
        heights = {}
        for x, y, z in body[body[:, :, 1] >= self.low - 1.] - self.origin:
            cell = math.floor(2*x), math.floor(2*z)
            heights[cell] = max(heights.get(cell, -np.inf), y)
        # Allow for sub-cell motion and the space between neighboring locks.
        self.ceiling = {}
        for (x, z), y in heights.items():
            for i in range(x-1, x+2):
                for j in range(z-1, z+2):
                    self.ceiling[i, j] = max(self.ceiling.get((i, j), -np.inf), y + .55)

    def unsupported(self, points):
        high = np.where(points[:, :, 1] >= self.low)
        p = points[high] - self.origin
        keys = np.floor(p[:, [0, 2]] * 2.).astype(np.int64)
        limit = np.fromiter((self.ceiling.get((i, j), -np.inf) for i, j in keys), float, len(p))
        bad = np.zeros(len(points), bool)
        bad[high[0][p[:, 1] > limit]] = True
        return bad


def _fringe_crossings(body, rows):
    """Opposing diagonals through the same descending curtain, in the front view."""
    conflicts = {}
    if len(rows) < 2:
        return conflicts
    paths = body[rows, 8:]
    # Estimate the width axis from the distal bearings of the foreground.
    # Only sample below the crest. Comparing equal parameters on different
    # lengths can mistake two parallel, staggered prongs for a crossing.
    center = .5 * (body[:, 0].max(0) + body[:, 0].min(0))
    front = _unit(paths[:, -1, [0, 2]] - center[[0, 2]]).mean(0)
    if np.linalg.norm(front) < .45:
        return conflicts
    side = _unit(np.array([-front[1], 0., front[0]]))
    depth = _unit(np.array([front[0], 0., front[1]]))
    # About 1 mm per level on a typical curtain. A coarser grid
    # straddles the final bend of a short prong and averages out its slope.
    height = np.linspace(paths[:, :, 1].min(), paths[:, :, 1].max(), 129)
    cuts = np.full((len(rows), len(height)), np.nan)
    depths = np.full_like(cuts, np.nan)
    for k, path in enumerate(paths):
        if np.any(np.diff(path[:, 1]) > .05) or path[0, 1] - path[-1, 1] < 2.:
            continue
        cuts[k] = np.interp(height, path[::-1, 1], path[::-1] @ side, left=np.nan, right=np.nan)
        depths[k] = np.interp(height, path[::-1, 1], path[::-1] @ depth, left=np.nan, right=np.nan)
    slopes = np.diff(cuts, axis=1)
    for k, i in enumerate(rows):
        diff = cuts - cuts[k]
        # A projected crossing of two distinct curtains, or strokes swept
        # together over the crown, is not a diagonal through the fringe.
        cross = ((diff[:, 1:] * diff[:, :-1] <= 0.) &
                 (np.abs(depths[:, 1:] - depths[k, 1:]) < 1.8) &
                 (slopes * slopes[k] <= 0.) &
                 (np.abs(np.diff(diff, axis=1)) > .48 * (height[1] - height[0]))).any(1)
        conflicts[i] = rows[cross]
    return conflicts


def _neighbors(surface, rows, faces):
    """Adjacent cells and geodesic distances on the scalp dual graph."""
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

    return field, neighbors, gaps


def _launch_quality(neighbors, gaps, roots, flow, quality):
    for i, near in neighbors.items():
        local = [j for j in sorted(near) if gaps.get((i, j), 0.) <= 2.5 and math.dist(roots[i], roots[j]) <= 2.5]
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
            quality[i] = .15


def _lock_gap(a, b, root_delta):
    # Parallel translates and converging gathers are both legitimate. Compare
    # each cross section in world and root-relative coordinates, so matching
    # endpoints cannot hide a loop which separates in the middle.
    delta = a - b
    relative = delta - root_delta[..., None, :]
    # Unequal lengths stagger the ends of otherwise parallel locks. Discount
    # separation *along* their shared tangent, never across the lock.
    ta = _unit(np.diff(a, axis=-2))
    tb = _unit(np.diff(b, axis=-2))
    axis = _unit(ta + tb)
    axis *= (np.sum(ta * tb, axis=-1) > .5)[..., None]

    def width(v):
        squared = np.sum(v*v, axis=-1)
        squared[..., 1:] -= .75 * np.sum(v[..., 1:, :] * axis, axis=-1)**2
        return squared
    return np.sqrt(np.maximum(0., np.minimum(width(delta), width(relative)).max(axis=-1)))


def _patch_gap(a, b, root_delta, layer):
    """Measure cross-lock width separately from stagger along a flowing sheet."""
    gap = _lock_gap(a, b, root_delta)
    da, db = np.diff(a, axis=-2), np.diff(b, axis=-2)
    ta, tb = _unit(da), _unit(db)
    agreement = np.sum(ta * tb, axis=-1)
    # Similar tips alone are ambiguous. A shared bend must also agree in the
    # middle, and sustained counterflow at the ends marks separate branches.
    if layer.startswith("fringe"):
        return np.where((agreement[..., -6:].mean(-1) < .40) | (agreement.mean(-1) < .65),
                        np.inf, gap * 1.12)
    length = np.minimum(np.linalg.norm(da, axis=-1).sum(-1), np.linalg.norm(db, axis=-1).sum(-1))
    coherent = (agreement.mean(-1) >= .76) & (agreement[..., -6:].mean(-1) >= .45)
    along = _unit(ta + tb)
    delta = a[..., 1:, :] - b[..., 1:, :]
    def width(v):
        return np.sqrt(np.maximum(0., np.sum(v*v, axis=-1) -
                                  .94 * np.sum(v*along, axis=-1)**2 * (agreement > .5)))
    transverse = np.minimum(width(delta), width(delta - root_delta[..., None, :]))
    # Long parallel locks can diverge gradually. Bound the peak as well as
    # the mean so an isolated loop or a distant curl cannot bridge a part.
    allowance = 1. + np.clip((length - 8.) / 35., 0., .85)
    width_cost = np.maximum(transverse.max(-1), .76 * gap) / allowance
    return np.where(coherent, np.minimum(gap, width_cost), gap)


def _flow_patches(surface, rows, faces, roots, flow, launch, components, body, layer):
    """Join the most similar neighboring locks first, without single-link chaining."""
    field, neighbors, gaps = _neighbors(surface, rows, faces)
    parent = {i: i for i in rows}
    members = {i: [i] for i in rows}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = []
    for i, near in neighbors.items():
        # A thin intervening Voronoi sliver can separate two parallel locks.
        # Consider the next ring for consolidation only.
        extended = near.union(*(neighbors[k] for k in near))
        for j in extended:
            if j <= i:
                continue
            d = max(gaps.get((i, j), 0.), math.dist(roots[i], roots[j]))
            if d > 5.5 and faces[i] != faces[j]:
                continue
            gap = _patch_gap(body[i], body[j], roots[i]-roots[j], layer)
            if gap > 5.4 and faces[i] != faces[j]:
                continue
            # Two locks can agree at 45 mm but leave the scalp in opposite
            # directions. Check the local exits even when pairing singletons.
            agreement = float(flow[i] @ flow[j])
            if math.dist(roots[i], roots[j]) <= 1.6 and launch[i] @ launch[j] < .36:
                agreement = min(agreement, float(launch[i] @ launch[j]))
            same = components[i] < 0 or components[j] < 0 or components[i] == components[j]
            cost = d + gap + 2. * (1. - agreement) + (0. if j in near else 1.)
            # A constant Ptex face is indivisible. Incompatible guides on
            # one face have already been put into different descriptions.
            shared = faces[i] == faces[j]
            coherent = j in near and d <= (4.5 if same else 3.5) and agreement >= (.55 if same else .70)
            edges.append((-1. if shared else cost, i, j, coherent, d))

    edges.sort()
    # Give isolated strokes a compatible partner before growing larger
    # regions. Certify every cross-pair, including in the wider pass.
    for pairing, relax in ((True, False), (True, True), (False, False), (False, True)):
        if relax and len(rows) < 3:
            continue
        for cost, i, j, coherent, d in edges:
            a, b = find(i), find(j)
            if a == b:
                continue
            left, right = members[a], members[b]
            if cost >= 0.:
                if pairing and max(len(left), len(right)) > 1:
                    continue
                if relax:
                    if min(len(left), len(right)) >= 3 or d > 5.5:
                        continue
                elif not coherent:
                    continue
                # Short stubble can have a noisy tangent. Significant locks
                # must also agree locally at the launch, including after union.
                l, r = np.asarray(left)[:, None], np.asarray(right)
                delta = roots[l] - roots[r]
                width = _patch_gap(body[l], body[r], delta, layer)
                limit = 4.25 if relax else 3.6
                if relax and not layer.startswith("fringe"):
                    # Residual pairs in a long sheet or curl may lie on
                    # opposite edges of the lock. Require a common heading.
                    ta, tb = _unit(np.diff(body[l], axis=-2)), _unit(np.diff(body[r], axis=-2))
                    aligned = np.sum(ta * tb, axis=-1)
                    limit = np.where((aligned.mean(-1) > .68) & (aligned[..., -6:].mean(-1) > .4), 5.4, limit)
                if np.any(width > limit):
                    continue
                distance = np.linalg.norm(delta, axis=-1)
                close = distance < 2.5
                opposite = np.sum(flow[l] * flow[r], axis=-1) < np.where(distance <= 1.6, .50, .36)
                opposite |= (distance <= 1.6) & (np.sum(launch[l] * launch[r], axis=-1) < .36)
                if np.any(close & opposite) or float(flow[i] @ flow[j]) < .36:
                    if (not relax or (len(rows) < 6 and d > 1.5) or min(len(left), len(right)) > 1 or
                            any(math.dist(roots[k], body[k, -1]) > 1.5 for k in left + right)):
                        continue
            parent[b] = a
            left.extend(right)
    # A complete-link merge can strand a compatible neighbor of a large
    # patch. Lend it one independent pin without splitting a Ptex face.
    owners = {i: find(i) for i in rows}
    for cost, i, j, coherent, _ in edges:
        if not coherent or cost < 0.:
            continue
        if len(members[owners[j]]) == 1:
            i, j = j, i
        solo, group = members[owners[i]], members[owners[j]]
        if len(solo) != 1 or len(group) < 3 or any(k != j and faces[k] == faces[j] for k in group):
            continue
        if _patch_gap(body[i], body[j], roots[i]-roots[j], layer) <= 3.6:
            group.remove(j)
            solo.append(j)
            owners[j] = owners[i]
    labels = {}
    return np.array([labels.setdefault(owners[i], len(labels) + 1) for i in rows]), field


@dataclass(frozen=True)
class Layout:
    layers: np.ndarray
    regions: np.ndarray
    face_regions: dict[str, np.ndarray]
    topology: tuple[int, int] | None
    density: dict[str, tuple[int, list[int]]] | None = None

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


def _restore_detail(path, witness):
    """Recover sub-lock bends suppressed by macro fairing, with a fixed launch and tip."""
    if len(path) < 8 or len(witness) < 8:
        return path
    u = np.linspace(0., 1., 129)
    original, donor = evaluate(path, u), evaluate(witness, u)
    arc, other = _arc(original), _arc(donor)
    if arc[-1] < 8. or not .8 * arc[-1] < other[-1] < 1.4 * arc[-1]:
        return path
    # Match physical stations, not control indices. Reject stale lock IDs or
    # artist-edited masters whose render followers no longer track the guide.
    match = np.interp(arc / arc[-1] * other[-1], other, u)
    delta = evaluate(witness, match) - original
    if np.max(np.linalg.norm(delta, axis=1)) > 4.:
        return path
    # Remove the affine drift of a different-length follower over the whole
    # lock. Forcing that drift to zero in the last 2 cm can reverse the tip.
    delta -= delta[0] + (arc / arc[-1])[:, None] * (delta[-1] - delta[0])
    fade = np.clip((arc - 3.) / 3., 0., 1.)
    delta *= (fade**2 * (3. - 2.*fade))[:, None]
    # Fit the residual on the original knot vector. Three Jacobi corrections
    # at Greville stations recover curvature without amplifying high frequencies.
    stations = _greville(len(path))
    target = np.stack([np.interp(stations, u, axis) for axis in delta.T], axis=1)
    correction = np.zeros_like(target)
    design = _matrix(len(path), stations)
    for _ in range(3):
        correction[3:-2] += (target - design @ correction)[3:-2]
    correction /= np.maximum(1., np.linalg.norm(correction, axis=1, keepdims=True) / 2.)
    # The last two controls fix the exact exit derivative. Limit only the
    # offending neighborhood so a socket constraint cannot erase a plait.
    base = _unit(np.diff(path, axis=0))
    threshold = np.minimum(.71, np.sum(base[:-1] * base[1:], axis=1) - 1.e-6)
    for _ in range(16):
        trial = path + correction
        edges = _unit(np.diff(trial, axis=0))
        bad = np.sum(edges * base, axis=1) < .65
        sharp = np.sum(edges[:-1] * edges[1:], axis=1) < threshold
        bad[:-1] |= sharp
        bad[1:] |= sharp
        if not bad.any():
            return trial
        correction[np.r_[bad, False] | np.r_[False, bad]] *= .7
    return path


class Preparation:
    def __init__(self, data, offsets, scalp, render_groups=None, render_points=None, render_offsets=None):
        self.roots = data.points[offsets[:-1]].astype(np.float64)
        columns = data.semantics or {}
        self.layers = _layers(data.points, offsets, columns)
        n = len(self.roots)
        self.quality = np.ones(n)
        self.regions = np.ones(n, int)
        self.surface = None
        self.combs = {}
        self.support = None
        self.clearance = None
        self.eligible = np.ones(n, bool)
        self.witnesses = {}
        if scalp is None:
            return
        # Only a one-to-one motion lock stream can identify a guide's actual
        # followers. Never infer votes from repeated macro lock IDs.
        if render_groups is not None and len(render_groups) > n:
            ids = data.groom_group_id
            groups, counts = np.unique(render_groups, return_counts=True)
            order = np.argsort(ids)
            if len(groups) == n and np.array_equal(ids[order], groups):
                self.support = np.empty(n, dtype=np.float64)
                self.support[order] = counts
                if (render_points is not None and render_offsets is not None and
                        len(render_offsets) == len(render_groups) + 1 and "scalp_gather_end" in columns):
                    # Pick an actual representative by both endpoints, not an
                    # average of different winding phases in the lock.
                    bound = order[np.searchsorted(groups, render_groups)]
                    crest = np.full(n, -np.inf)
                    np.maximum.at(crest, bound, np.maximum.reduceat(render_points[:, 1], render_offsets[:-1]))
                    self.eligible &= np.maximum.reduceat(data.points[:, 1], offsets[:-1]) <= crest + 1.25
                    tail = data.points[offsets[1:] - 1]
                    error = np.linalg.norm(render_points[render_offsets[:-1]] - self.roots[bound], axis=1)
                    error += np.linalg.norm(render_points[render_offsets[1:] - 1] - tail[bound], axis=1)
                    error[np.diff(render_offsets) < 8] = np.inf
                    best = np.full(n, np.inf)
                    np.minimum.at(best, bound, error)
                    for j in np.flatnonzero((error == best[bound]) & (error < 3.)):
                        i = bound[j]
                        if i not in self.witnesses:
                            self.witnesses[i] = render_points[render_offsets[j]:render_offsets[j+1]]
        self.surface = surface = Surface(scalp)
        _, triangles = surface.closest(self.roots, columns.get("root_triangle"))
        self.faces = surface.owner[triangles]
        self.normals = normals = surface.outward[triangles]
        for i, witness in self.witnesses.items():
            self.witnesses[i] = _restore_detail(data.points[offsets[i]:offsets[i+1]], witness)
        paths = (_trajectory(self.witnesses.get(i, data.points[a:b]), data.degree)
                 for i, (a, b) in enumerate(pairwise(offsets)))
        stems, body, launch = zip(*paths)
        self.body = np.array(body)
        if self.support is not None:
            # A high, free crest has a tiny growth footprint even if the
            # motion solver attached a whole fan of followers to its spine.
            height = self.body[:, :, 1]
            peaks = height.max(1)
            roof = max(surface.centers[:, 1].max() + 2.8, np.sort(peaks)[int(.98 * (n-1))] + 1.4)
            wisp = ((self.layers == "base_hair") & (columns.get("updo_region", np.full(n, -1)) < 0) &
                    (peaks > roof) &
                    (height.min(1) > self.roots[:, 1] - 3.))
            self.layers[wisp] = "ahoge"
        self.flow = _project_flow(np.array(stems), normals)
        self.launch = _project_flow(np.array(launch), normals)
        self.owner = surface.flood(zip(self.faces, range(n)))
        self.components = columns.get("source_component", np.full(n, -1))
        self.tier = columns.get("foreground_tier", np.full(n, -1))
        self.cubic = data.degree == 3
        if self.support is not None and self.cubic:
            self.clearance = _jaw_clearance(surface.centers, self.body, self.tier)
            if self.clearance is not None:
                safe = self.eligible & (self.clearance >= .55)
                if safe.any():
                    self.eligible = safe
        for name in sorted(set(self.layers)):
            rows = np.flatnonzero(self.layers == name)
            _, neighbors, gaps = _neighbors(surface, rows, self.faces)
            _launch_quality(neighbors, gaps, self.roots, self.flow, self.quality)

    def select(self, cap):
        """Balance scalp coverage against foreground and gathered lock diversity."""
        _, root_ids = np.unique(self.roots, axis=0, return_inverse=True)
        available = self.eligible.copy()
        self.crossings = _fringe_crossings(self.body, np.flatnonzero(self.layers == "fringe")) if self.cubic else {}
        layers = {}
        for i, name in enumerate(self.layers):
            layers.setdefault(name, []).append(i)
        valid = self.owner >= 0
        area = np.bincount(self.owner[valid], self.surface.area[valid], minlength=len(self.roots))
        mean_area = area.sum() / max(1, len(self.roots))
        weights = {}
        reach = np.linalg.norm(self.body - self.roots[:, None], axis=2).max(1)
        drop = self.roots[:, 1] - self.body[:, :, 1].min(1)
        # A returning ahoge may end at crown height. Measure the whole arc.
        peak = self.body[:, :, 1].max(1) - self.surface.centers[:, 1].max()
        importance = np.ones(len(area))
        for name, rows in layers.items():
            layers[name] = rows = np.array(rows)
            layer_area = area[rows].sum()
            structural = name != "base_hair"
            complexity = min(1., max(0., (reach[rows].mean() - 1.5) / 5.))
            # Small sockets can drive a large fraction of the visible volume.
            # Native donor count measures detail even without render followers.
            mass = len(rows) * mean_area
            if self.support is not None:
                mass = .65 * mass + .35 * self.support[rows].sum() * area.sum() / self.support.sum()
            w = layer_area + .82 * complexity * (mass - layer_area)
            if structural:
                w *= 1. + complexity * (1.35 if name == "fringe" else .85 if name == "bun" else .55)
            weights[name] = max(1.e-9, w)
            if name.startswith("braid_"):
                # Plait phases are often pinned only millimeters apart.
                importance[rows] += 3. * (np.maximum(drop[rows], 0.) / max(12., drop[rows].max()))**2
            if name in ("base_hair", "fringe", "ahoge"):
                importance[rows] += 4. * ((peak[rows] > 2.) & (drop[rows] < 3.))
            if name == "fringe":
                # Short locks finish over the forehead, while the longer
                # side locks already score well by distal separation.
                importance[rows] += np.clip((20. - reach[rows]) / 8., 0., 1.)
                importance[rows] *= np.where(self.tier[rows] == 2, 1.6, 1.)
                for i in rows:
                    importance[i] /= 1. + .5 * len(self.crossings.get(i, ()))
        if "base_hair" in layers and len(layers) > 1:
            others = sum(w for name, w in weights.items() if name != "base_hair")
            weights["base_hair"] = max(weights["base_hair"], .9 * others)
        # Protect donors at exposed boundaries. Root-to-root distances alone
        # cannot see the empty margin beyond the last row of pins.
        radius = np.zeros(len(area))
        delta = self.surface.centers[valid] - self.roots[self.owner[valid]]
        np.maximum.at(radius, self.owner[valid], np.linalg.norm(delta, axis=1))
        importance *= 1. + np.clip((radius - 1.6) * 2., 0., 2.)
        seats = {name: 0 for name in layers}
        selected = []
        dist = np.full(len(self.surface.faces), np.inf)
        nearest = np.full(len(self.roots), np.inf)
        body_nearest = np.full(len(self.roots), np.inf)

        def priority(name):
            return (min(3, seats[name]), (seats[name] + 1) / weights[name])

        while True:
            if len(selected) >= cap or not available.any():
                # Thinning can shift the inferred front and uncover a crossing
                # in the remaining curtain. Retire the less supported stroke
                # and refill only from unused roots. Each root is tried once.
                ids = np.sort(np.asarray(selected, dtype=int))
                if not self.cubic:
                    break
                conflicts = _fringe_crossings(self.body[ids], np.flatnonzero(self.layers[ids] == "fringe"))
                bad = [k for k, others in conflicts.items() if len(others)]
                if not bad:
                    break
                k = min(bad, key=lambda k: (-len(conflicts[k]), self.support[ids[k]] if self.support is not None else 0, k))
                i = ids[k]
                selected.remove(i)
                seats[self.layers[i]] -= 1
                continue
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
            if self.cubic and seats[name]:
                # Use a bounded body term so one long outlier cannot displace
                # a disconnected sheet or open a large crown hole.
                blend = .30 if name == "base_hair" else .67
                d = (1. - blend) * d + blend * np.minimum(5., body_nearest[candidates])
            scores = np.where(np.isinf(d), 1., d) * np.sqrt(self.quality[candidates])
            scores *= importance[candidates]
            if self.support is not None:
                votes = self.support[candidates] / self.support.mean()
                scores *= .83 + .17 * np.sqrt(np.minimum(votes, 6.))
            scores[d < .55 * d.max() / importance[candidates]] = -1.
            i = candidates[scores.argmax()]
            selected.append(i)
            seats[name] += 1
            available[root_ids == root_ids[i]] = False
            if self.cubic:
                if i in self.crossings:
                    available[self.crossings[i]] = False
                free = np.flatnonzero(available)
                available[free[_coincident(self.body[i], self.body[free])]] = False
            face = self.faces[i]
            self.surface.flood([(face, i)], dist)
            # The graph measures center-to-center steps. Blend the chord in
            # for roots near an edge without joining disconnected sheets.
            chord = np.linalg.norm(self.roots - self.roots[i], axis=1)
            distance = .35 * dist[self.faces] + .65 * chord
            same = self.faces == face
            distance[same] = chord[same]
            np.minimum(nearest, distance, out=nearest)
            delta = np.linalg.norm(self.body[members] - self.body[i], axis=2)
            body_nearest[members] = np.minimum(body_nearest[members], .55 * delta.mean(1) + .45 * delta.max(1))
        return np.sort(selected)

    def _banks(self, rows):
        # One face cannot have two Ptex colors. Put conflicting trajectories
        # on that face in another description, retaining both exact CV0s.
        names = self.layers.copy()
        cells = {}
        footprints = {}
        for i in rows:
            name = names[i]
            # Neighboring bangs fan out over overlapping scalp patches. A
            # single Voronoi partition cuts those patches into narrow strips.
            # Reuse descriptions once pins are 3 cm apart. Reserve up to three
            # overlapping patches for bangs and two for longer framing locks.
            budget = 1
            if name == "fringe" and self.support is not None:
                budget = 3 if self.tier[i] == 2 else 2
                if self.tier[i] != 2:
                    name = names[i] = "fringe_under"
            plait = (self.support is not None and name.startswith("braid_") and
                     self.roots[i, 1] - self.body[i, :, 1].min() > 14.)
            if plait:
                budget = 3
                if self.roots[i, 1] - self.body[i, :, 1].min() > 24.:
                    # A long hanging section and its wrapped cap can share
                    # the same pins. Keep the cap from clipping its socket.
                    name = names[i] = name + "_hanging"
            lanes = cells.setdefault((name, self.faces[i]), {})
            centers = footprints.setdefault(name, {})
            best = -1.
            for rank in range(max(budget, max(lanes, default=-1) + 2)):
                if not all(_patch_gap(self.body[i], self.body[j], self.roots[i]-self.roots[j], name) <= 3.6
                           and ((self.flow[i] @ self.flow[j] >= (.50 if math.dist(self.roots[i], self.roots[j]) <= 1.6 else .36)
                                 and (math.dist(self.roots[i], self.roots[j]) > 1.6 or self.launch[i] @ self.launch[j] >= .36)) or
                                max(math.dist(self.roots[k], self.body[k, -1]) for k in (i, j)) <= 1.5)
                           for j in lanes.get(rank, ())):
                    continue
                space = 3.
                if plait:
                    # Distinct winding phases share a tiny socket. One
                    # Voronoi partition there averages the braid to a cord.
                    # Keep local groups of two or three like-running lanes.
                    near = [j for j in centers.get(rank, ()) if math.dist(self.roots[i], self.roots[j]) < 2.]
                    if near:
                        gap = min(_patch_gap(self.body[i], self.body[j], self.roots[i]-self.roots[j], name)
                                  for j in near)
                        space = 4. - min(3., gap / 3.) - .75 * (len(near) >= 3)
                elif budget > 1:
                    # Keep neighboring guides on the same prong in one
                    # description. Only distinct bangs need overlapping masks.
                    for j in centers.get(rank, ()):
                        distance = math.dist(self.roots[i], self.roots[j])
                        if distance < 3.:
                            gap = _patch_gap(self.body[i], self.body[j], self.roots[i]-self.roots[j], name)
                            if gap < 2.8 and self.flow[i] @ self.flow[j] > .55:
                                space = 6. - gap
                                break
                            space = min(space, distance)
                if space > best:
                    best, chosen = space, rank
                if (not plait and space > 3.) or rank >= budget-1:
                    break
            lanes.setdefault(chosen, []).append(i)
            centers.setdefault(chosen, []).append(i)
            if chosen:
                names[i] = f"{name}_part_{chosen+1:02d}"
        regions = self.regions.copy()
        fields = {}
        for name in sorted(set(names[rows])):
            picked = rows[names[rows] == name]
            regions[picked], fields[name] = _flow_patches(
                self.surface, picked, self.faces, self.roots, self.flow, self.launch, self.components, self.body, name)
        return names, regions, fields

    def comb(self, rows):
        names, regions, _ = self._banks(rows)
        for name in sorted(set(names[rows])):
            picked = rows[names[rows] == name]
            if len(picked) >= 6:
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

        def clear(q):
            a, b = np.diff(q[:3], axis=0)
            return a @ b >= .71 * np.linalg.norm(a) * np.linalg.norm(b) and not self.surface.crosses(q)

        def fit(i):
            if i not in fits:
                path = self.witnesses.get(i, data.points[offsets[i]:offsets[i+1]])
                stations = None
                if len(path) > limit:
                    fitted = fit_cubic(path, limit, 0 if gather is None else gather[i], comb=self.combs.get(i))
                    if fitted is None:
                        fits[i] = None
                        return None
                    q, stations, _ = fitted
                else:
                    q = path.astype(np.float64)
                # A signed nearest projection can flip to the opposite wall
                # of a fold. Test the actual spline before and after lifting.
                valid = clear(q)
                if not valid:
                    initial = q.copy()
                    _clear_launch(q, self.surface, True)
                    valid = clear(q)
                    if not valid:
                        # Recover the master's exit from a tight socket before
                        # considering any swap. Preserve distal spans and tip.
                        q = initial
                        for k in range(2, min(5, len(q)-1)):
                            q[1:k+1] = path[1:k+1]
                            if stations is not None:
                                stations[1:k+1] = np.minimum(np.arange(1, k+1), stations[k+1])
                            valid = clear(q)
                            if valid:
                                break
                fits[i] = (q, stations, valid)
            return fits[i]

        rows = rows.copy()
        for k, i in enumerate(rows):
            fitted = fit(i)
            if fitted is None or fitted[2]:
                continue
            # A narrow concavity may impose contradictory lift constraints.
            # Do not let an oscillating projection escape to the archive.
            gap = _lock_gap(self.body, self.body[i], self.roots - self.roots[i])
            bank = np.flatnonzero((self.layers == self.layers[i]) & (gap <= 3.2) & (self.flow @ self.flow[i] >= .36))
            for j in sorted(bank, key=lambda j: gap[j] + math.dist(self.roots[i], self.roots[j])):
                if not self.eligible[j] or tuple(self.roots[j]) in taken:
                    continue
                if j in self.crossings and np.isin(self.crossings[j], rows[rows != i]).any():
                    continue
                if _coincident(self.body[j], self.body[rows[rows != i]]).any():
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

    def fitted_rows(self, rows, fits):
        """Account for actual emitted strokes after CV reduction or socket repair."""
        changed = set()
        for i in rows:
            fitted = fits.get(i)
            if fitted is None:
                continue
            stem, path, launch = _trajectory(fitted[0], 3)
            if np.max(np.abs(self.body[i] - path)) <= 1.e-6:
                continue
            self.body[i] = path
            normal = self.normals[i]
            self.flow[i] = _project_flow(stem, normal)
            self.launch[i] = _project_flow(launch, normal)
            changed.add(i)
        if not changed:
            return rows
        # A fit can erase the sole bend separating two plait phases. Prefer
        # undisturbed paths, then keep at most one of the collapsed pair.
        crossings = _fringe_crossings(self.body, rows[self.layers[rows] == "fringe"])
        kept = [i for i in rows if i not in changed]
        for i in rows:
            if i in changed and not np.isin(crossings.get(i, ()), kept).any() and (
                    not kept or not _coincident(self.body[i], self.body[kept]).any()):
                kept.append(i)
        return np.sort(kept)

    def _guard_growth(self, crown, field, mask, occupied, distance, picked, regions, base):
        """Check a relative stroke translated to a face, preserving all pin and edge ties."""
        check = (mask | base) & (field >= 0) & (distance > .45)
        check[occupied] = False
        centers = self.surface.centers
        faces = np.flatnonzero(check)
        ids = field[faces]
        shift = centers[faces] - self.roots[ids]
        unsafe = crown.unsupported(self.body[ids] + shift[:, None])
        if base:
            unsafe |= distance[faces] > np.maximum(.8, .7 * self.clearance[ids])
            unsafe |= shift[:, 1] > 1.25
        bad = faces[unsafe]
        if not base:
            mask[bad] = False
            return
        # Try a nearby patch at its actual height before leaving a cap
        # cell to the overlapping descriptions. Never cross scalp islands.
        for start in range(0, len(bad), 128):
            pending = bad[start:start+128]
            delta = centers[pending, None] - self.roots[picked]
            nearest = picked[np.argsort(np.sum(delta*delta, axis=2), kind="stable")[:, :8]]
            for rank in range(nearest.shape[1]):
                j = nearest[:, rank]
                move = centers[pending] - self.roots[j]
                valid = ((regions[j] != regions[field[pending]]) & (move[:, 1] <= 1.25) &
                         (crown.island[self.faces[j]] == crown.island[pending]) &
                         (np.linalg.norm(move, axis=1) <= np.minimum(5., .7 * self.clearance[j])))
                valid &= ~crown.unsupported(self.body[j] + move[:, None])
                field[pending[valid]] = j[valid]
                pending, nearest = pending[~valid], nearest[~valid]
                if not len(pending):
                    break
            mask[pending] = False

    def layout(self, rows):
        if self.surface is None:
            return Layout(self.layers[rows], self.regions[rows], {}, None)
        names, regions, fields = self._banks(rows)
        maps = {}
        crown = _Crown(self.surface, self.body) if self.clearance is not None else None
        for name, field in fields.items():
            picked = rows[names[rows] == name]
            occupied = self.surface.pin_edges(field, picked, self.faces, self.roots)
            labels = np.where(field >= 0, regions[field], 0)
            if len(fields) > 1:
                # Grow only on this structure's native footprint. Extra lanes
                # occupy the shared faces, never the rest of the scalp.
                owners = self.layers[self.owner]
                mask = (self.owner >= 0) & (owners == name)
                if self.support is not None and name in ("fringe", "fringe_under"):
                    mask = (self.owner >= 0) & (owners == "fringe") & (
                        (self.tier[self.owner] == 2) == (name == "fringe"))
                if self.support is not None:
                    # Gathered locks and fringe grow over the underlying cap.
                    # A single triangle at a pin is much smaller than the
                    # footprint of a lock with hundreds of render followers.
                    radius = np.clip(.55 + .75 * np.sqrt(self.support[field] / self.support.mean()), .65, 2.)
                    distance = np.linalg.norm(self.surface.centers - self.roots[field], axis=1)
                    if name.startswith("fringe"):
                        radius = np.minimum(3., 1.8 * radius)
                    elif name == "base_hair":
                        radius = 2.2
                    elif name.startswith("ahoge"):
                        mask[:] = False
                        radius = .36
                    elif name.startswith(("bun", "tail_", "braid_")):
                        mask[:] = False
                        if name.startswith("braid_"):
                            drop = self.roots[field, 1] - self.body[field, :, 1].min(1)
                            radius = np.where(drop > 24., 2.25, np.where(drop > 14., 2.15, np.minimum(radius, 1.1)))
                        else:
                            radius = np.minimum(radius, .72 if name.startswith("bun") else 1.15)
                    mask |= distance <= radius
                    if name.startswith("tail_"):
                        # A cap cell directly above a collar lifts the entire
                        # relative arch. Leave it for the coverage pass below.
                        mask &= self.surface.centers[:, 1] - self.roots[field, 1] <= .35
                    if self.clearance is not None and name.startswith(("fringe", "braid_")):
                        # A valid guide can still translate through the chin
                        # when it is copied onto a distant scalp polygon.
                        check = np.flatnonzero(mask & (field >= 0) & (distance > .45))
                        if len(check):
                            # Allow lateral fan-out around the forehead when
                            # the actual translated stroke still clears the jaw.
                            shift = self.surface.centers[check] - self.roots[field[check]]
                            moved = self.body[field[check]] + shift[:, None]
                            room = _jaw_clearance(self.surface.centers, self.body, self.tier, moved)
                            margin = 1.2 if name.startswith("fringe") else .6
                            mask[check] = (room >= margin) & (distance[check] <= radius[check])
                    if crown is not None:
                        self._guard_growth(crown, field, mask, occupied, distance, picked, regions,
                                           name == "base_hair")
                        labels = np.where(field >= 0, regions[field], 0)
                mask[occupied] = True
                labels[~mask] = 0
            # A full-surface, single-color layer still consumes its share of
            # the common density budget when another description overlaps it.
            if (self.support is not None and len(fields) > 1) or np.any(labels == 0) or labels.max() != labels.min():
                maps[name] = labels
        if "base_hair" in maps and self.support is not None:
            # An uncovered collar still needs a driver. The nearest root
            # alone can translate an entire tied arch above the crown.
            field = fields["base_hair"]
            blank = (np.maximum.reduce(list(maps.values())) == 0) & (field >= 0)
            centers = self.surface.centers
            tied = np.array([name.startswith("tail_") for name in names[rows]])
            tails = rows[tied]
            if len(tails) and crown is not None:
                candidates = rows[(names[rows] == "base_hair") | tied]
                for face in np.flatnonzero(blank):
                    p = centers[face]
                    if np.linalg.norm(self.roots[tails] - p, axis=1).min() > 3.:
                        continue
                    # Penalize vertical displacement of the region, including
                    # the other two guides which contribute at the same face.
                    ids = candidates[crown.island[self.faces[candidates]] == crown.island[face]]
                    shift = p - self.roots[ids]
                    distance = np.linalg.norm(shift, axis=1)
                    near = np.argsort(distance, kind="stable")[:16]
                    if not len(near):
                        continue
                    cost = distance + 3. * np.maximum(0., shift[:, 1] - .3)
                    cost[near] += 4. * crown.unsupported(self.body[ids[near]] + shift[near, None])
                    for k in near:
                        same = (names[ids] == names[ids[k]]) & (regions[ids] == regions[ids[k]])
                        group = np.flatnonzero(same)
                        group = group[np.argsort(distance[group], kind="stable")[:3]]
                        weight = 1. / np.maximum(.01, distance[group]**2)
                        lift = weight @ shift[group, 1] / weight.sum()
                        cost[k] += 3. * max(0., lift - .3)
                    i = ids[near[cost[near].argmin()]]
                    maps[names[i]][face] = regions[i]
                    blank[face] = False
            maps["base_hair"][blank] = regions[field[blank]]
        topology = _topology(self.surface.faces) if maps else None
        density = self._density(rows, names, regions, maps) if maps and self.support is not None else None
        return Layout(names[rows], regions[rows], maps, topology, density)

    def _density(self, rows, names, regions, maps):
        """Transfer render population to retained trajectories, then divide by active area."""
        votes = self.support.copy()
        missing = np.ones(len(votes), bool)
        missing[rows] = False
        for name in set(self.layers[rows]):
            picked = rows[self.layers[rows] == name]
            for i in np.flatnonzero(missing & (self.layers == name)):
                error = np.linalg.norm(self.body[picked] - self.body[i], axis=2).mean(1)
                error += .35 * np.linalg.norm(self.roots[picked] - self.roots[i], axis=1)
                votes[picked[error.argmin()]] += votes[i]
        # Keep a lone crest slim at the default 32k preview population.
        wisp = rows[self.layers[rows] == "ahoge"]
        if len(wisp):
            votes[wisp] *= min(1., .0014 * votes[rows].sum() / votes[wisp].sum())
        total = votes[rows].sum()
        result = {}
        # Overlapping growth patches share a single population budget.
        active_area = sum(self.surface.area[labels > 0].sum() for name, labels in maps.items()
                          if not name.startswith("ahoge"))
        floor = .10 * self.surface.area.sum() / max(active_area, 1.e-9)
        for name, labels in maps.items():
            picked = rows[names[rows] == name]
            mass = np.bincount(regions[picked], votes[picked])
            area = np.bincount(labels, self.surface.area, minlength=len(mass))
            # Store multipliers in ten-thousandths to keep the loader portable.
            # A small uniform floor preserves the scalp under very sparse locks.
            multiplier = self.surface.area.sum() / total
            def rate(count, size):
                base = 0. if name.startswith("ahoge") else floor
                return round(10000 * (base + (.90 if active_area else 1.) * multiplier * count / max(size, 1.e-9)))
            result[name] = (rate(mass.sum(), area[1:].sum()),
                            [0] + [rate(m, a) for m, a in zip(mass[1:], area[1:])])
        return result
