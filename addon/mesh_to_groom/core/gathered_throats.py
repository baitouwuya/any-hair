# SPDX-License-Identifier: GPL-2.0-or-later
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


class Paths:
    def __init__(self, points, offsets):
        self.points = points
        self.roots, self.tips = offsets[:-1], offsets[1:] - 1
        sizes = np.diff(offsets)
        self.rows = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        lengths[self.roots[1:] - 1] = 0
        arc = np.r_[0., np.cumsum(lengths, dtype=np.float64)]
        self.arc = arc - np.repeat(arc[self.roots], sizes)
        self.edges = np.flatnonzero(self.rows[:-1] == self.rows[1:])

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

    def crossings(self, edges, axis, level):
        signed = self.points @ axis - level
        edges = edges[(signed[edges] <= 0) & (signed[edges + 1] > 0)]
        t = signed[edges] / (signed[edges] - signed[edges + 1])
        pos = self.points[edges] + t[:, None] * (self.points[edges + 1] - self.points[edges])
        s = self.arc[edges] + t * (self.arc[edges + 1] - self.arc[edges])
        return edges, pos, s


def _spread(points):
    centered = points - np.median(points, axis=0)
    return np.quantile(np.linalg.norm(centered, axis=-1), .8, axis=0)


def _lateral_candidates(paths, side):
    p, tips = paths.points, paths.points[paths.tips]
    n = len(tips)
    edges = paths.edges
    edges = edges[(side * p[edges + 1, 1] > .66) & (p[edges + 1, 2] > -.42) &
                  (p[edges + 1, 2] < 1.12) & (tips[paths.rows[edges], 2] < -.90)]
    candidates = []
    # Oblique sections allow a tie to turn downward or depart radially. The
    # evidence comes from the same tracks on both sides of a compact section.
    for tilt in (0., .45, .95, 1.5):
        normal = np.array([0., side * np.sin(tilt), -np.cos(tilt)], dtype=np.float32)
        cross_axis = np.array([0., side * np.cos(tilt), np.sin(tilt)], dtype=np.float32)
        s0, s1 = p[edges] @ normal, p[edges + 1] @ normal
        for level in np.arange(-.98, 1.64, .085):
            hit = np.flatnonzero((s0 <= level) & (s1 > level))
            if len(hit) < .065 * n:
                continue
            edge = edges[hit]
            alpha = (level - s0[hit]) / (s1[hit] - s0[hit])
            pos = p[edge] + alpha[:, None] * (p[edge + 1] - p[edge])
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
            density = sum(np.roll(np.roll(hist, i, axis=0), j, axis=1)
                          for i in (-1, 0, 1) for j in (-1, 0, 1))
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
                rows, unique = np.unique(paths.rows[edge[selected]], return_index=True)
                selected = selected[unique]
                i = edge[selected]
                s = paths.arc[i] + alpha[selected] * (paths.arc[i + 1] - paths.arc[i])
                full = (s > .26) & (paths.arc[paths.tips[rows]] > s + .60)
                if np.count_nonzero(full) < .07 * n:
                    continue
                rows, s, section = rows[full], s[full], pos[selected][full]
                stations = paths.sample(rows, s[:, None] + np.array([-.38, -.17, .18, .36, .62]))
                entry, before, after, _, tail = np.median(stations, axis=0)
                direction = after - before
                direction /= max(np.linalg.norm(direction), 1e-8)
                center = np.median(section, axis=0)
                waist = float(_spread(section))
                upstream, _, _, _, downstream = _spread(stations)
                footprint = _spread(p[paths.roots[rows]])
                alignment = np.mean((stations[:, 2] - stations[:, 1]) @ direction > .25)
                outward = side * (tail[1] - entry[1])
                if (outward < .22 or footprint < .13 or waist > .26 or alignment < .58 or
                        downstream < max(.22, 1.52 * waist)):
                    continue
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
        edges = paths.edges
        edges = edges[witness[paths.rows[edges]]]
        sections = []
        for depth in np.arange(.75, 1.64, .05):
            edge, points, _ = paths.crossings(edges, normal, depth)
            _, first = np.unique(paths.rows[edge], return_index=True)
            points = points[first]
            if len(points) >= .021 * len(tips):
                center = np.median(points, axis=0)
                sections.append((center, float(_spread(points))))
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
        edges = paths.edges[eligible[paths.rows[paths.edges]]]
        level = float(collar.center @ collar.normal) + .045
        edges, pos, travel = paths.crossings(edges, collar.normal, level)
        rows = paths.rows[edges]
        distance = np.linalg.norm(pos - collar.center, axis=1)
        ok = ((distance < collar.reach) & ((paths.arc[paths.tips[rows]] - travel) > .38) &
              (edges >= paths.roots[rows] + 1) & (edges + 2 < paths.tips[rows]))
        edges, rows, distance, travel = edges[ok], rows[ok], distance[ok], travel[ok]
        next_pos = paths.sample(rows, travel[:, None] + np.array([.18, .37]))
        advance = (next_pos[:, 0] - collar.center) @ collar.normal
        ok = (advance > .08) & ((next_pos[:, 1] - collar.center) @ collar.normal > .14)
        if collar.side:
            ok &= collar.side * next_pos[:, 1, 1] > .73
        edges, rows, distance = edges[ok], rows[ok], distance[ok]
        order = np.argsort(distance, kind='stable')
        rows, first = np.unique(rows[order], return_index=True)
        best = order[first]
        better = distance[best] < cost[rows]
        selected, rows = best[better], rows[better]
        labels[rows] = group
        # Preserve the collar's cubic support through the first outgoing span.
        index[rows] = edges[selected] + 2 - paths.roots[rows]
        cost[rows] = distance[selected]
    return labels, index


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

    source_features = features(source, sources)
    for value in np.unique(tier[missing]):
        rows = np.flatnonzero(missing & (tier == value))
        same = donor_tier[sources] == value
        pool = np.flatnonzero(same) if np.any(same) else np.arange(len(sources))
        for start in range(0, len(rows), 64):
            batch = rows[start:start + 64]
            delta = features(target, batch)[:, None] - source_features[pool]
            nearest = pool[np.argmin(np.einsum('ijk,ijk->ij', delta, delta), axis=1)]
            result[batch] = donor_locks[sources[nearest]]
    return result


def apply_cinch(paths, labels, index, station, hold):
    """Rebase tied stations onto the free tail and ease out in physical arc length."""
    tied = labels > 0
    if not np.any(tied):
        return
    roots, tips = paths.roots[tied], paths.tips[tied]
    collar = paths.arc[roots + index[tied]]
    free_length = paths.arc[tips] - collar
    count = tips - roots + 1
    points = tied[paths.rows]
    distance = np.maximum(0., paths.arc[points] - np.repeat(collar, count))
    nozzle = np.repeat(np.minimum(.27, .26 * free_length), count)
    s = distance / np.repeat(free_length, count)
    # Broaden the release in station space so a typical 16-knot proxy
    # samples its compliant section and acquires the authored exit tangent.
    station[points] = s + .14 * (1. - s) * -np.expm1(-2.0 * distance / nozzle)
    t = np.minimum(distance / nozzle, 1.)
    hold[points] = 1. - t**3 * (10. + t * (-15. + 6. * t))
