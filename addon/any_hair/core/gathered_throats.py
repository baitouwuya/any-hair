# SPDX-License-Identifier: Apache-2.0
"""Measure outgoing collar sections on the rooted 3D groom, in skull radii."""

from dataclasses import dataclass

import numpy as np

ATTR_TIE_GROUP = 'xpbd_tie_group'
ATTR_TIE_INDEX = 'xpbd_tie_index'
ATTR_TAIL_BIND_U = 'xpbd_tail_u'
ATTR_MOTION_LOCK = 'xpbd_motion_lock'


@dataclass(frozen=True)
class Collar:
    center: np.ndarray
    normal: np.ndarray
    reach: float
    side: int
    min_depth: float
    region: int | None = None


def _packed_indices(starts, sizes):
    """Expand contiguous ranges, omitting curves that failed the broad phase."""
    end = np.cumsum(sizes, dtype=starts.dtype)
    if not end.size:
        return np.empty(0, dtype=starts.dtype)
    return np.arange(end[-1], dtype=starts.dtype) + np.repeat(starts + sizes - end, sizes)


class Paths:
    def __init__(self, points, offsets):
        self.points = points
        self.roots, self.tips = offsets[:-1], offsets[1:] - 1
        sizes = np.diff(offsets)
        self.width = int(sizes[0]) if sizes.size and np.all(sizes == sizes[0]) else 0
        # Only the arc is dense on the point domain. Build edge addresses for
        # the candidate curves when they are actually needed.
        edge = np.diff(points, axis=0)
        lengths = np.empty(len(points), dtype=np.result_type(points.dtype, np.float32))
        if not len(lengths):
            self.arc = np.empty(0, dtype=np.float64)
            return
        lengths[0] = 0
        np.einsum('ij,ij->i', edge, edge, out=lengths[1:])
        np.sqrt(lengths[1:], out=lengths[1:])
        lengths[self.roots] = 0
        if self.width:
            self.arc = np.cumsum(lengths.reshape(-1, self.width), axis=1, dtype=np.float64).ravel()
        else:
            self.arc = np.cumsum(lengths, dtype=np.float64)
            self.arc -= np.repeat(self.arc[self.roots], sizes)

    def eligible_edges(self, eligible, *, skip_root=0, skip_tip=0):
        roots = self.roots[eligible] + skip_root
        return _packed_indices(roots, np.maximum(self.tips[eligible] - skip_tip - roots, 0))

    def curve_rows(self, edges):
        return edges // self.width if self.width else np.searchsorted(self.tips, edges)

    def sample(self, rows, distances):
        hi = np.broadcast_to(self.tips[rows, None], distances.shape)
        lo = np.broadcast_to(self.roots[rows, None], distances.shape)
        stations = np.clip(distances, 0, self.arc[hi])
        while np.any(hi - lo > 1):
            mid = (hi + lo) // 2
            left = self.arc[mid] <= stations
            lo = np.where(left, mid, lo)
            hi = np.where(left, hi, mid)
        span = self.arc[hi] - self.arc[lo]
        t = np.divide(stations - self.arc[lo], span, out=np.zeros_like(stations), where=span > 0)
        return self.points[lo] + t[..., None] * (self.points[hi] - self.points[lo])

    def projections(self, edges, axis):
        # A vertical collar (including the plait scan) only needs the Z column.
        if axis[0] == 0 and axis[1] == 0:
            dtype = np.result_type(self.points.dtype, axis.dtype)
            return (np.multiply(self.points[edges, 2], axis[2], dtype=dtype),
                    np.multiply(self.points[edges + 1, 2], axis[2], dtype=dtype))
        if len(edges) < len(self.points) // 4:
            return self.points[edges] @ axis, self.points[edges + 1] @ axis
        projected = self.points @ axis
        return projected[edges], projected[edges + 1]

    def crossings(self, edges, axis, level, *, projections=None):
        before, after = self.projections(edges, axis) if projections is None else projections
        hit = (before <= level) & (after > level)
        edges = edges[hit]
        before, after = before[hit] - level, after[hit] - level
        t = before / (before - after)
        start = self.points[edges]
        pos = start + t[:, None] * (self.points[edges + 1] - start)
        s = self.arc[edges] + t * (self.arc[edges + 1] - self.arc[edges])
        return edges, pos, s


def _spread(points, center=None):
    centered = points - (np.median(points, axis=0) if center is None else center)
    distance2 = np.einsum('...i,...i->...', centered, centered)
    return np.quantile(np.sqrt(distance2), .8, axis=0)


def _lateral_candidates(paths, side):
    p, tips = paths.points, paths.points[paths.tips]
    n = len(tips)
    edges = paths.eligible_edges(tips[:, 2] < -.90)
    ends = edges + 1
    edges = edges[(side * p[ends, 1] > .66) & (p[ends, 2] > -.42) & (p[ends, 2] < 1.12)]
    if len(edges) < .065 * n:
        return []
    yz0, yz1 = p[edges, 1:], p[edges + 1, 1:]
    candidates = []
    # Oblique sections allow a tie to turn downward or depart radially. The
    # evidence comes from the same tracks on both sides of a compact section.
    for tilt in (0., .45, .95, 1.5):
        normal = np.array([0., side * np.sin(tilt), -np.cos(tilt)], dtype=np.float32)
        cross_axis = np.array([0., side * np.cos(tilt), np.sin(tilt)], dtype=np.float32)
        s0, s1 = yz0 @ normal[1:], yz1 @ normal[1:]
        forward = s1 > s0
        direction_edges = edges[forward]
        s0, s1 = s0[forward], s1[forward]
        for level in np.arange(-.98, 1.64, .085):
            hit = np.flatnonzero((s0 <= level) & (s1 > level))
            if len(hit) < .065 * n:
                continue
            edge = direction_edges[hit]
            alpha = (level - s0[hit]) / (s1[hit] - s0[hit])
            start = p[edge]
            pos = start + alpha[:, None] * (p[edge + 1] - start)
            lateral = side * pos[:, 1]
            keep = ((lateral > .76) & (lateral < 1.58) & (pos[:, 0] > -.92) & (pos[:, 0] < .30) &
                    (pos[:, 2] > -.28) & (pos[:, 2] < .95))
            edge, alpha, pos = edge[keep], alpha[keep], pos[keep]
            if len(edge) < .065 * n:
                continue
            xy = np.column_stack((pos[:, 0], pos @ cross_axis))
            cell_width = .125
            cell = np.floor((xy + 2) / cell_width).astype(np.int32)
            # A two-dimensional occupancy map finds independent stream peaks
            # instead of assuming every strand on this side belongs to the tail.
            hist = np.bincount(cell[:, 0] * 40 + cell[:, 1], minlength=1600).reshape(40, 40)
            density = hist + np.roll(hist, -1, axis=0) + np.roll(hist, 1, axis=0)
            density = density + np.roll(density, -1, axis=1) + np.roll(density, 1, axis=1)
            seeds = []
            for peak in np.argsort(-density.ravel(), kind='stable')[:32]:
                seed = (np.asarray(divmod(int(peak), 40)) + .5) * cell_width - 2
                if density.flat[peak] < .05 * n or any(np.linalg.norm(seed - old) < .32 for old in seeds):
                    continue
                seeds.append(seed)
                near = np.linalg.norm(xy - seed, axis=1) < .27
                if np.count_nonzero(near) < .05 * n:
                    continue
                center = np.median(xy[near], axis=0)
                selected = np.flatnonzero(np.linalg.norm(xy - center, axis=1) < .31)
                rows = paths.curve_rows(edge[selected])
                first = np.r_[True, rows[1:] != rows[:-1]][:len(rows)]
                rows, selected = rows[first], selected[first]
                i = edge[selected]
                s = paths.arc[i] + alpha[selected] * (paths.arc[i + 1] - paths.arc[i])
                full = (s > .26) & (paths.arc[paths.tips[rows]] > s + .60)
                if np.count_nonzero(full) < .07 * n:
                    continue
                rows, s, section = rows[full], s[full], pos[selected][full]
                stations = paths.sample(rows, s[:, None] + np.array([-.38, -.17, .18, .62]))
                entry, before, after, tail = np.median(stations, axis=0)
                outward = side * (tail[1] - entry[1])
                if outward < .22:
                    continue
                direction = after - before
                direction /= max(np.linalg.norm(direction), 1e-8)
                advance = np.einsum('ij,j->i', stations[:, 2] - stations[:, 1], direction)
                alignment = np.mean(advance > .25)
                if alignment < .58:
                    continue
                center = np.median(section, axis=0)
                waist = float(_spread(section, center))
                if waist > .26:
                    continue
                downstream = _spread(stations[:, -1], tail)
                if downstream < max(.22, 1.52 * waist):
                    continue
                footprint = _spread(p[paths.roots[rows]])
                if footprint < .13:
                    continue
                upstream = _spread(stations[:, 0], entry)
                waist_scale = max(.05, waist)
                contrast = .25 * min(upstream / waist_scale, 3) + .75 * min(downstream / waist_scale, 4)
                confidence = ((len(rows) / n)**.6 * contrast * alignment * min(1., outward / .4) *
                              min(1., footprint / .30) / max(.09, waist)**.3)
                # The median flow approximates a transverse plane at the tie.
                candidates.append((confidence, Collar(center, direction, np.clip(2.2 * waist, .21, .36),
                                                       side, -.62)))
    return sorted(candidates, key=lambda item: -item[0])[:24]


def _plait_collars(paths, regions):
    """Look for a low neck followed by a thick plait, with local lobe witnesses."""
    p = paths.points
    tips = p[paths.tips]
    normal = np.array([0., 0., -1.], dtype=np.float32)
    result = []
    for side in (-1, 1):
        witness = (regions == 2) & (side * tips[:, 1] > 1.18) & (tips[:, 2] < -1.65)
        if np.count_nonzero(witness) < .022 * len(tips):
            return []
        edges = paths.eligible_edges(witness)
        before, after = paths.projections(edges, normal)
        forward = after > before
        edges = edges[forward]
        projections = before[forward], after[forward]
        sections = []
        for depth in np.arange(.75, 1.64, .05):
            edge, points, _ = paths.crossings(edges, normal, depth, projections=projections)
            rows = paths.curve_rows(edge)
            first = np.r_[True, rows[1:] != rows[:-1]][:len(rows)]
            points = points[first]
            if len(points) >= .021 * len(tips):
                center = np.median(points, axis=0)
                sections.append((center, float(_spread(points, center))))
        peaks = []
        for i in range(4, len(sections) - 5):
            center, radius = sections[i]
            before, after = sections[i - 4][1], sections[i + 5][1]
            if side * center[1] > 1.43 and center[0] < -.23 and .20 < radius < .66 and before > 1.17 * radius:
                if after > .93 * radius:
                    peaks.append((radius, Collar(center, normal, min(.62, radius * 1.32), side, -1.55)))
        if not peaks:
            return []
        result.append(min(peaks, key=lambda item: item[0])[1])
    return result


def find_collars(paths, regions, mount=None):
    if mount is not None:
        # The volumetric updo detector supplies the mount. Cap and coil are
        # already fully held. The hanging plait departs through its lower lip.
        direction = np.array([0., 0., -1.], dtype=np.float32)
        center = mount + .15 * direction
        return [Collar(center, direction, .53, 0, -.60, region=2)]
    left, right = (_lateral_candidates(paths, side) for side in (-1, 1))
    pairs = [(a + b, l, r) for a, l in left for b, r in right
             if min(a, b) >= .62 and abs(l.center[2] - r.center[2]) < .43 and
             abs(l.center[1] + r.center[1]) < .41]
    if pairs:
        _, l, r = max(pairs, key=lambda pair: pair[0])
        return [l, r]
    plaits = _plait_collars(paths, regions)
    if plaits:
        return plaits
    return [candidates[0][1] for candidates in (left, right) if candidates and candidates[0][0] >= 1.14]


def label_collars(paths, regions, collars):
    """Require an actual forward crossing, then hold through its outgoing control."""
    labels = np.zeros(len(paths.roots), dtype=np.int32)
    index = np.full(len(labels), -1, dtype=np.int32)
    cost = np.full(len(labels), np.inf)
    tip_points = paths.points[paths.tips]
    for group, collar in enumerate(collars, 1):
        eligible = tip_points[:, 2] < collar.min_depth
        if collar.side:
            eligible &= collar.side * tip_points[:, 1] > .54
        if collar.region is not None:
            eligible &= regions == collar.region
        edges = paths.eligible_edges(eligible, skip_root=1, skip_tip=2)
        level = float(collar.center @ collar.normal) + .045
        edges, pos, travel = paths.crossings(edges, collar.normal, level)
        rows = paths.curve_rows(edges)
        distance = np.linalg.norm(pos - collar.center, axis=1)
        ok = (distance < collar.reach) & ((paths.arc[paths.tips[rows]] - travel) > .38)
        edges, rows, distance, travel = edges[ok], rows[ok], distance[ok], travel[ok]
        next_pos = paths.sample(rows, travel[:, None] + np.array([.18, .37]))
        advance = (next_pos[:, 0] - collar.center) @ collar.normal
        ok = (advance > .08) & ((next_pos[:, 1] - collar.center) @ collar.normal > .14)
        if collar.side:
            ok &= collar.side * next_pos[:, 1, 1] > .73
        edges, rows, distance = edges[ok], rows[ok], distance[ok]
        if not len(rows):
            continue
        # Edges are in curve order. Reduce over runs and preserve the first
        # edge at an equal distance, just as in the stable distance sort.
        repeated = rows[1:] == rows[:-1]
        if np.any(repeated):
            first = np.r_[0, np.flatnonzero(~repeated) + 1]
            minima = np.minimum.reduceat(distance, first)
            best = distance == np.repeat(minima, np.diff(first, append=len(rows)))
            edges, rows, distance = edges[best], rows[best], distance[best]
            first = np.r_[True, rows[1:] != rows[:-1]]
            edges, rows, distance = edges[first], rows[first], distance[first]
        better = distance < cost[rows]
        edges, rows, distance = edges[better], rows[better], distance[better]
        labels[rows] = group
        # Preserve the collar's cubic support through the first outgoing span.
        index[rows] = edges + 2 - paths.roots[rows]
        cost[rows] = distance
    return labels, index


def _nearest_rest_paths(target, donor):
    """Exact batched nearest neighbors in rest-feature space using NumPy only."""
    # Partition all nodes of each level at once. A small leaf gives an initial
    # distance bound and makes the remaining AABB-pruned comparisons cheap.
    count = 1 << ((len(donor) - 1) // 32).bit_length()
    width = (len(donor) + count - 1) // count
    order = np.minimum(np.arange(count * width, dtype=np.int32), len(donor) - 1)
    for level in range(count.bit_length() - 1):
        rows = order.reshape(1 << level, -1)
        points = donor[rows]
        axis = np.ptp(points, axis=1).argmax(axis=1)
        projection = np.take_along_axis(points, axis[:, None, None], axis=2)[..., 0]
        split = np.argpartition(projection, rows.shape[1] // 2, axis=1)
        rows[:] = np.take_along_axis(rows, split, axis=1)
    leaves = order.reshape(count, width)
    points = donor[leaves]
    lower = np.empty((2 * count, donor.shape[1]), dtype=donor.dtype)
    upper = np.empty_like(lower)
    first = np.empty(2 * count, dtype=np.int32)
    lower[count:], upper[count:], first[count:] = points.min(axis=1), points.max(axis=1), leaves.min(axis=1)
    for begin in (1 << level for level in reversed(range(count.bit_length() - 1))):
        left, right = slice(2 * begin, 4 * begin, 2), slice(2 * begin + 1, 4 * begin, 2)
        lower[begin:2 * begin] = np.minimum(lower[left], lower[right])
        upper[begin:2 * begin] = np.maximum(upper[left], upper[right])
        first[begin:2 * begin] = np.minimum(first[left], first[right])

    def box_distance(query, nodes):
        delta = np.maximum(np.maximum(lower[nodes] - query, query - upper[nodes]), 0.)
        return np.einsum('ij,ij->i', delta, delta)

    def leaf_nearest(query, nodes):
        candidates = leaves[nodes - count]
        delta = query[:, None] - donor[candidates]
        distance = np.einsum('ijk,ijk->ij', delta, delta)
        best = distance.min(axis=1)
        ids = np.where(distance == best[:, None], candidates, len(donor)).min(axis=1)
        return best, ids

    result = np.empty(len(target), dtype=np.int32)
    for start in range(0, len(target), 1024):
        query = target[start:start + 1024]
        rows = np.arange(len(query), dtype=np.int32)
        seed = np.ones(len(query), dtype=np.int32)
        while seed[0] < count:
            left = 2 * seed
            seed = left + (box_distance(query, left) > box_distance(query, left + 1))
        best, ids = leaf_nearest(query, seed)
        nodes = np.ones(len(query), dtype=np.int32)
        while len(nodes) and nodes[0] < count:
            nodes = (2 * nodes[:, None] + np.array([0, 1], dtype=np.int32)).ravel()
            rows = np.repeat(rows, 2)
            bound = box_distance(query[rows], nodes)
            keep = (bound < best[rows]) | ((bound == best[rows]) & (first[nodes] < ids[rows]))
            nodes, rows = nodes[keep], rows[keep]
        keep = nodes != seed[rows]
        nodes, rows = nodes[keep], rows[keep]
        # Limit the temporary candidate-by-feature table even when many
        # reference paths share the same neighborhood.
        for offset in range(0, len(rows), 4096):
            batch = rows[offset:offset + 4096]
            d, i = leaf_nearest(query[batch], nodes[offset:offset + 4096])
            previous = best[batch]
            np.minimum.at(best, batch, d)
            minimum = best[batch]
            ids[batch[minimum < previous]] = len(donor)
            closer = d == minimum
            np.minimum.at(ids, batch[closer], i[closer])
        result[start:start + len(query)] = ids
    return result


def motion_locks(target, source, target_labels, source_labels, locks, donor_locks, tier, donor_tier):
    """Reassign the loose edge of a split lock to an actual loose rest donor."""
    loose = source_labels == 0
    missing = (target_labels == 0) & ~np.isin(locks, donor_locks[loose])
    result = locks.copy()
    if not np.any(missing):
        return result
    sources = np.flatnonzero(loose)
    if not len(sources):
        raise ValueError('The loose render fibers have no loose master guides')

    def features(paths, rows):
        end = paths.arc[paths.tips[rows]]
        sample = paths.sample(rows, end[:, None] * np.array([0., .35, .65, 1.]))
        return (sample * np.array([1., 1., 1., 1.3])[None, :, None]).reshape(-1, 12)

    target_rows = np.flatnonzero(missing)
    source_features = features(source, sources)
    target_features = features(target, target_rows)
    source_tier, target_tier = donor_tier[sources], tier[target_rows]
    for value in np.unique(target_tier):
        rows = np.flatnonzero(target_tier == value)
        same = source_tier == value
        if np.any(same):
            nearest = sources[same][_nearest_rest_paths(target_features[rows], source_features[same])]
        else:
            nearest = sources[_nearest_rest_paths(target_features[rows], source_features)]
        result[target_rows[rows]] = donor_locks[nearest]
    return result


def apply_cinch(paths, labels, index, station, hold):
    """Rebase tied stations onto the free tail and ease out in physical arc length."""
    tied = np.flatnonzero(labels > 0)
    for start in range(0, len(tied), 4096):
        rows = tied[start:start + 4096]
        roots, tips = paths.roots[rows], paths.tips[rows]
        collar = paths.arc[roots + index[rows]]
        free_length = paths.arc[tips] - collar
        count = tips - roots + 1
        points = _packed_indices(roots, count)
        distance = np.maximum(0., paths.arc[points] - np.repeat(collar, count))
        nozzle = np.repeat(np.minimum(.27, .26 * free_length), count)
        s = distance / np.repeat(free_length, count)
        # Broaden the release in station space so a typical 16-knot proxy
        # samples its compliant section and acquires the authored exit tangent.
        station[points] = s + .14 * (1. - s) * -np.expm1(-2.0 * distance / nozzle)
        t = np.minimum(distance / nozzle, 1.)
        hold[points] = 1. - t**3 * (10. + t * (-15. + 6. * t))


def couple_card_guides(points, tangents, guides, radius, *, hanging_only=False):
    """Resolve bundle followers from original donors, then build effective neighborhoods."""
    from mathutils.kdtree import KDTree

    starts = guides['first_point'].astype(np.intp)
    release = starts + guides['emergence_index']
    end = starts + guides['point_count']
    samples = np.stack([np.rint(release + (end - release - 1) * u).astype(np.intp)
                        for u in np.linspace(.25, 1., 7)], axis=1)
    owner = np.repeat(np.arange(len(guides)), guides['point_count'])
    tree = KDTree(sum(end - release))
    for start, stop in zip(release, end, strict=True):
        for i in range(start, stop):
            tree.insert(points[i], i)
    tree.balance()
    kind = guides['group_kind']
    groups = guides['motion_group_id']
    effective = guides.copy()
    # A braid donor can run all the way back over the scalp. Proximity to
    # its approach is useful for neighbors, but cannot make a cap a follower.
    hanging = points[:, 2] < -.35 * radius if hanging_only else None
    neighbors = []
    for row, stations in enumerate(samples):
        tracks = {}
        hanging_matches = {}
        # Repeating a short guide's endpoint is not independent evidence.
        stations = np.unique(stations)
        for i in stations:
            hits = {}
            for _, j, distance in tree.find_range(points[i], .22 * radius):
                other = owner[j]
                if other == row or np.dot(tangents[i], tangents[j]) < .68:
                    continue
                if distance < hits.get(other, np.inf):
                    hits[other] = distance
            for other, distance in hits.items():
                tracks.setdefault(other, []).append(distance / radius)
                if hanging is not None and hanging[i] and kind[other] == 2:
                    hanging_matches[other] = hanging_matches.get(other, 0) + 1
        required = max(2, (len(stations) + 1) // 2)
        sustained = {other: float(np.mean(gaps)) for other, gaps in tracks.items() if len(gaps) >= required}
        neighbors.append(sustained)
        if kind[row] != 0:
            continue
        bundles = [other for other in sustained if kind[other] > 0 and
                   sustained[other] < (.19 if kind[other] == 2 else .14) and
                   (kind[other] != 2 or hanging is None or hanging_matches.get(other, 0) >= 2)]
        if bundles:
            other = min(bundles, key=lambda j: (sustained[j], j))
            effective['group_kind'][row] = kind[other]
            effective['motion_group_id'][row] = groups[other]
            # A follower has no inherited tail pin. Only a measured crossing
            # in card_section_cages can establish a collar on its own path.
            effective['throat_index'][row] = (guides['emergence_index'][row] if kind[other] == 2 else -1)
    domain = effective['motion_group_id']
    for i, matches in enumerate(neighbors):
        neighbors[i] = {j: gap for j, gap in matches.items() if domain[i] == domain[j]}
    return effective, neighbors



def card_guide_field(points, domains, query, query_domains, radius):
    """Fixed compact RBF stencil. Only samples from the same motion domain contribute."""
    from mathutils.kdtree import KDTree

    trees = {}
    for domain in np.unique(domains):
        members = np.flatnonzero(domains == domain)
        tree = KDTree(len(members))
        for index in members:
            tree.insert(points[index], int(index))
        tree.balance()
        trees[domain] = tree
    offsets, indices, weights = [0], [], []
    for position, domain in zip(query, query_domains, strict=True):
        hits = trees[domain].find_range(position, radius)
        if hits:
            _, sites, distances = zip(*hits, strict=True)
            u = np.asarray(distances) / radius
            # Wendland C2: the field and its first two derivatives vanish at
            # the support boundary. A zero rest site regularizes empty support.
            weight = np.maximum(1. - u, 0.)**4 * (1. + 4. * u)
            indices.extend(sites)
            weights.extend(weight / (.035 + weight.sum()))
        offsets.append(len(indices))
    return np.repeat(np.arange(len(query)), np.diff(offsets)), np.asarray(indices, dtype=np.intp), np.asarray(weights)

def card_section_cages(points, guides, skull_radius, head_center, front_axis):
    """Address transverse XPBD links at shared physical sections of each group.

    A constraint endpoint is an interpolated point on an original Stage-2
    segment. Braid planes are shared by the group even when its guides start at
    different heights, have unequal lengths, or cross different lobes.
    """
    starts = guides['first_point'].astype(np.intp)
    ends = starts + guides['point_count']
    paths = Paths(points, np.r_[starts, len(points)])
    groups = guides['motion_group_id']
    kind = guides['group_kind']
    offsets = np.r_[starts, len(points)]
    # Read the same canonical +front/+lateral/+up convention as the curves path.
    front = {1: (0, 1), 2: (0, -1), 3: (1, 1), 4: (1, -1)}[int(front_axis)]
    axis, sign = front
    canonical = ((points - head_center) / skull_radius)[:, [axis, 1 - axis, 2]]
    canonical *= np.array([sign, sign if axis == 0 else -sign, 1])
    normalized = Paths(canonical, offsets)
    collar_records = find_collars(normalized, np.zeros(len(guides), np.int32)) if np.any(kind == 1) else []
    collar_records = [collar for collar in collar_records if collar.side and collar.center[2] > -.38]
    labels, measured = label_collars(normalized, np.zeros(len(guides), np.int32), collar_records)
    throat = guides['throat_index'].astype(np.intp).copy()
    # The native guide provides an outgoing station. Where multiple lanes
    # actually cross a common collar, refine the section to that measured plane.
    for group in np.unique(groups[kind == 1]):
        members = np.flatnonzero(groups == group)
        departure = starts[members] + guides['emergence_index'][members]
        candidate = starts[members] + np.maximum(throat[members], 0)
        throat[members[(throat[members] < 0) | (canonical[candidate, 2] < -.38) |
                       (canonical[departure, 2] < -.38)]] = -1
        votes = np.bincount(labels[members])
        if len(votes) > 1 and votes[1:].max() >= 3:
            label = 1 + votes[1:].argmax()
            found = members[labels[members] == label]
            throat[found] = np.maximum(guides['emergence_index'][found], measured[found])
            collar = collar_records[label - 1]
            # A guide whose shell entry is already downstream of the measured
            # tie (even if its hidden scalp prefix crossed the tie) follows the
            # bundle. Its first render station is not a tie.
            departures = canonical[starts[members] + guides['emergence_index'][members]]
            downstream = (departures - collar.center) @ collar.normal
            throat[members[(downstream > .16) | (departures[:, 2] < -.38)]] = -1

    sections = {1: [], 2: []}
    for group in np.unique(groups[kind > 0]):
        members = np.flatnonzero(groups == group)
        group_kind = int(kind[members[0]])
        if len(members) < 2:
            continue
        if group_kind == 1:
            members = members[throat[members] >= 0]
            roots = starts[members] + throat[members]
            # The tie itself is kinematic. Bracing the first two free rings
            # constrains flare just below it without pinning dangling lengths.
            for ring in (0, 1, 2):
                ids = roots + ring
                ids = ids[ids < ends[members]]
                sections[1].append((ids, np.zeros(len(ids))))
            continue
        # Use a plane family in the principal direction of the hanging plait.
        entry = starts[members] + np.maximum(guides['emergence_index'][members], throat[members])
        direction = np.median(points[ends[members] - 1] - points[entry], axis=0)
        norm = np.linalg.norm(direction)
        if norm < 1e-8:
            continue
        direction /= norm
        first = np.quantile(points[entry] @ direction, .2)
        last = np.quantile(points[ends[members] - 1] @ direction, .8)
        if last - first < .12 * skull_radius:
            continue
        edges = paths.eligible_edges(groups == group)
        edges = edges[edges >= (starts + guides['emergence_index'])[paths.curve_rows(edges)]]
        projections = paths.projections(edges, direction)
        section_count = int(np.clip(np.ceil((last - first) / (.13 * skull_radius)), 5, 20))
        for level in np.linspace(first, last, section_count, endpoint=False):
            ids, pos, _ = paths.crossings(edges, direction, level, projections=projections)
            if len(ids) < 2:
                continue
            members_at_plane = paths.curve_rows(ids)
            # Prefer crossings nearest the plait axis when a lobe doubles back.
            distance = np.linalg.norm(pos - np.median(pos, axis=0), axis=1)
            order = np.lexsort((distance, members_at_plane))
            _, unique = np.unique(members_at_plane[order], return_index=True)
            ids, pos = ids[order[unique]], pos[order[unique]]
            delta = points[ids + 1] - points[ids]
            fraction = np.einsum('ij,ij->i', pos - points[ids], delta) / np.einsum('ij,ij->i', delta, delta)
            sections[2].append((ids, np.clip(fraction, 0., 1.)))

    links = {}
    for group_kind, group_sections in sections.items():
        pairs = []
        for ids, fraction in group_sections:
            if len(ids) < 2:
                continue
            # A zero-fraction collar can coincide with the last guide point.
            end = ids + (fraction > 0.)
            sample = points[ids] + fraction[:, None] * (points[end] - points[ids])
            dist = np.linalg.norm(sample[:, None] - sample[None, :], axis=2)
            np.fill_diagonal(dist, np.inf)
            # Local ring bracing plus one nonlocal diagonal per station.
            # Symmetric unique edges keep the stiffness independent of ordering.
            near = np.argsort(dist, axis=1, kind='stable')[:, :min(3, len(ids) - 1)]
            far = np.argmax(np.where(np.isfinite(dist), dist, -1.), axis=1)
            neighbors = np.column_stack((near, far))
            a = np.broadcast_to(np.arange(len(ids))[:, None], neighbors.shape).ravel()
            edge = np.unique(np.sort(np.column_stack((a, neighbors.ravel())), axis=1), axis=0)
            pairs.append((ids[edge], fraction[edge]))
        links[group_kind] = ((np.concatenate([pair[0] for pair in pairs]),
                              np.concatenate([pair[1] for pair in pairs])) if pairs else
                             (np.empty((0, 2), np.intp), np.empty((0, 2))))
    return throat, links
