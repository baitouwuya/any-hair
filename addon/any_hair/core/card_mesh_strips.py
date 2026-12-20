"""Comb independent base and hero quad ribbons from native strand trajectories."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from mathutils.bvhtree import BVHTree


_LUMINANCE = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
# Each archetype occupies two consecutive tiles in the realistic atlas.
TIP_ARCHETYPES = ("blunt", "multi_tip", "single_tip")
_BLUNT, _MULTI_TIP, _SINGLE_TIP = range(len(TIP_ARCHETYPES))
_POINT_TIP_FRACTION = 0.014
MIN_STRIP_ROWS = 10


@dataclass
class CardStrip:
    points: np.ndarray   # station × rail × XYZ in normalized groom space
    colors: np.ndarray   # station × rail × linear RGB
    normals: np.ndarray  # station × rail × XYZ in world axes
    v: np.ndarray        # normalized longitudinal arc length
    tile: int
    layer: int
    kind: str


@dataclass
class _Cohort:
    ids: np.ndarray
    kind: str
    bundle: np.ndarray | None = None


def _unit(value: np.ndarray) -> np.ndarray:
    return value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-9)


def _smoothstep(value: np.ndarray | float) -> np.ndarray | float:
    t = np.clip(value, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _relax(values: np.ndarray, amount: float, passes: int = 1) -> np.ndarray:
    result = values.copy()
    for _ in range(passes):
        result[1:-1] += 0.5 * amount * (result[:-2] + result[2:] - 2.0 * result[1:-1])
    return result


def _cohorts(groom, head: np.ndarray, front: np.ndarray) -> list[_Cohort]:
    """Protect attachment flows, fringe, cheek locks and upward curls before splitting."""
    paths = groom.path
    z = paths[..., 2]
    side = np.cross([0.0, 0.0, 1.0], front).astype(np.float32)
    distal = paths[:, 3 * len(paths[0]) // 5:].mean(axis=1) - head
    low = z.min(axis=1) - head[2]
    lateral = distal @ side
    depth = distal @ front
    claimed = np.zeros(len(paths), dtype=bool)
    groups: list[_Cohort] = []

    def add(mask: np.ndarray, kind: str, bundle: np.ndarray | None = None) -> None:
        ids = np.flatnonzero(mask & ~claimed)
        if len(ids):
            groups.append(_Cohort(ids, kind, bundle))
            claimed[ids] = True

    def add_bundle(mask: np.ndarray, kind: str, bundle: np.ndarray) -> None:
        if np.count_nonzero(mask & ~claimed) < 24 or len(bundle) < 2:
            add(mask, kind, bundle)
            return
        # Split a cylindrical attachment into measured azimuths so projected
        # widths cannot span from the near face through to the far face.
        station = 2 * (paths.shape[1] - 1) // 3
        center = paths[:, station]
        axis = np.column_stack((np.interp(center[:, 2], bundle[:, 0], bundle[:, 1]),
                                np.interp(center[:, 2], bundle[:, 0], bundle[:, 2])))
        radial = center[:, :2] - axis
        support = groom.surface_normal[:, station, :2]
        ray = radial + 0.028 * support
        azimuth = np.floor((np.arctan2(ray[:, 1], ray[:, 0]) + math.pi) / (math.pi / 2)) % 4
        for sector in range(4):
            add(mask & (azimuth == sector), kind, bundle)

    for label in np.unique(groom.region[groom.plait]):
        braid = groom.plait & (groom.region == label)
        sign = np.sign(np.median(lateral[braid]))
        flank = float(np.quantile(sign * lateral[braid], 0.22))
        tip_depth = float(np.median(low[braid]))
        # Some strands continue the plait under their source component ID.
        # Use their distal courses only when they stay on the same side and
        # behind the cheek locks. The native plait itself remains its own group.
        continuation = (
            ~groom.plait & (groom.foreground == 0)
            & (sign * lateral > max(0.24, flank - 0.045))
            & (low < tip_depth - 0.025)
            & (depth < np.quantile(depth[braid], 0.75) + 0.29)
        )
        # The observed center sections give an orientation hint, not geometry.
        bundle = _bundle_axis(paths[braid | continuation])
        add_bundle(braid, "plait", bundle)
        if np.any(continuation):
            # Even a few long courses can carry a separate curl. Protect them
            # from averaging with the more numerous, shorter plait endings.
            end = float(low[continuation].min())
            terminal = continuation & (low <= end + 0.046)
            add_bundle(terminal, "plait_tip", bundle)
            remaining = continuation & ~claimed
            if np.any(remaining):
                deepest = remaining & (low <= np.quantile(low[remaining], 0.10))
                add_bundle(deepest, "plait_tip", bundle)
                add_bundle(remaining, "plait_tail", bundle)

    crown = float(np.quantile(z[:, 0], 0.992))
    peak = z.max(axis=1)
    raised = (peak > crown + 0.055) & (peak - z[:, 0] > 0.065) & (z[:, -1] > crown - 0.16)
    add(raised, "raised")
    # Fill the transition between the labelled fringe and the temples with
    # the outward-running strands already present in the groom.
    front_ids = (groom.foreground == 2) & ~claimed
    if np.any(front_ids):
        tip = paths[:, -1] - head
        edge = float(np.quantile(np.abs(lateral[front_ids]), 0.75))
        min_depth = float(np.quantile(depth[front_ids], 0.30)) - 0.065
        fringe_floor = float(np.quantile(low[front_ids], 0.25)) - 0.035
        exterior = (groom.surface_normal[:, paths.shape[1] // 2] @ front) > 0.17
        fill = (depth >= min_depth) & exterior & (tip @ front > min_depth)
        add(front_ids | (fill & (np.abs(lateral) < edge + 0.12) & (low >= fringe_floor)), "fringe")
        add((groom.foreground == 1) | (fill & (np.abs(lateral) >= edge + 0.025)
            & (low > fringe_floor - 0.65)), "cheek")
    else:
        add(groom.foreground == 1, "cheek")

    for sign in (-1, 1):
        rear_tail = ~claimed & (sign * lateral > 0.48) & (low < -1.45) & (groom.arc > 1.80)
        if np.count_nonzero(rear_tail & (low < -2.2)) >= 36:
            add_bundle(rear_tail, "long_tail", _bundle_axis(paths[rear_tail]))

    for sign in (-1, 1):
        flank = ~claimed & (sign * lateral > 0.29)
        if np.count_nonzero(flank) >= 40:
            tips = flank & (low <= np.quantile(low[flank], 0.045))
            add(tips, "outline_tip")

    components, counts = np.unique(groom.component[~claimed], return_counts=True)
    for label in components[(components >= 0) & (counts >= max(25, len(paths) // 130))]:
        add(groom.component == label, "body")
    add(~claimed, "body")
    return groups


def _bundle_axis(paths: np.ndarray) -> np.ndarray:
    """Measure bundle center by height so long and short strands share a frame."""
    points = paths[:, ::2].reshape(-1, 3)
    low, high = np.quantile(points[:, 2], [0.015, 0.985])
    centers = []
    for height in np.linspace(low, high, 25):
        window = np.abs(points[:, 2] - height) < max((high - low) / 18, 0.015)
        if np.any(window):
            centers.append((height, *np.median(points[window, :2], axis=0)))
    return np.asarray(centers, dtype=np.float32).reshape(-1, 3)


def _path_features(groom) -> tuple[np.ndarray, np.ndarray]:
    path = groom.path
    stations = np.linspace(0, len(path[0]) - 1, 9, dtype=int)
    positions = path[:, stations]
    tangent = _unit(np.gradient(path, axis=1))
    turns = np.linalg.norm(np.diff(tangent, axis=1), axis=2).sum(axis=1)
    arc = np.minimum(groom.arc, 2.1)
    # Tip courses and intermediate tangents keep closely rooted locks apart.
    weights = np.linspace(0.90, 1.24, len(stations), dtype=np.float32)
    features = np.column_stack((
        (positions * weights[None, :, None]).reshape(len(path), -1),
        0.15 * tangent[:, stations[1:-1:2]].reshape(len(path), -1),
        0.22 * groom.root_direction,
        0.20 * arc,
    )).astype(np.float32)
    return features, turns


def _split(ids: np.ndarray, feature: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Bisect a local fan on its main flow axis, preserving contiguous courses."""
    if len(ids) < 4:
        return None
    values = feature[ids]
    centered = values - values.mean(axis=0)
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered)
    if eigenvalues[-1] < 1e-8:
        return None
    axis = axes[:, -1]
    axis *= np.sign(axis[np.argmax(np.abs(axis))])
    projection = centered @ axis
    order = np.argsort(projection, kind="stable")
    # Prefer a genuine separation in flow when it is near the midpoint.
    lo, hi = max(2, len(ids) // 3), min(len(ids) - 2, 2 * len(ids) // 3)
    gaps = np.diff(projection[order])[lo - 1:hi]
    cut = lo + int(gaps.argmax())
    return ids[order[:cut]], ids[order[cut:]]


def _clumps(groups: list[_Cohort], feature: np.ndarray, limit: int) -> list[_Cohort]:
    """Split trajectories by within-clump error and reserve cards for narrow features."""
    queue: list[tuple[float, int, _Cohort]] = []
    done: list[_Cohort] = []
    serial = 0
    importance = {"plait": 3.7, "plait_tail": 2.5, "plait_tip": 3.35,
                  "fringe": 3.6, "cheek": 2.7, "raised": 3.1, "outline_tip": 2.2}

    def offer(group: _Cohort) -> None:
        nonlocal serial
        values = feature[group.ids]
        scatter = float(np.square(values - values.mean(axis=0)).sum() / len(values))
        weight = importance.get(group.kind, 1.0)
        priority = scatter * len(values) ** 0.60 * weight
        heapq.heappush(queue, (-priority, serial, group))
        serial += 1

    for group in groups:
        offer(group)
    while queue and len(queue) + len(done) < limit:
        _, _, group = heapq.heappop(queue)
        split = _split(group.ids, feature)
        if split is None:
            done.append(group)
        else:
            for ids in split:
                offer(_Cohort(ids, group.kind, group.bundle))
    return sorted(done + [item[2] for item in queue], key=lambda group: int(group.ids[0]))


def _phase_register(paths: np.ndarray, center: np.ndarray, tangent: np.ndarray) -> np.ndarray:
    station = np.arange(len(center), dtype=np.float32)
    speed = np.sum(np.gradient(paths, axis=1) * tangent[None], axis=2)
    shift = -np.sum((paths - center[None]) * tangent[None], axis=2) / np.maximum(speed, 0.004)
    shift = np.clip(shift, -3.0, 3.0) * _smoothstep(station / 7) * _smoothstep(station[::-1] / 10)
    phase = np.clip(station[None] + 0.6 * shift, 0.0, station[-1])
    first = np.minimum(phase.astype(np.int32), len(center) - 2)
    mix = (phase - first)[..., None]
    strand = np.arange(len(paths))[:, None]
    return (1.0 - mix) * paths[strand, first] + mix * paths[strand, first + 1]


def _transport_frame(tangent: np.ndarray, outward: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Steer a rotation-minimizing frame with measured outward normals."""
    projected = outward - np.sum(outward * tangent, axis=1, keepdims=True) * tangent
    strength = np.linalg.norm(projected, axis=1)
    hints = _unit(projected)
    phase = np.linspace(0, 1, len(tangent))
    anchor = int(np.argmax(strength * (1 - 0.55 * np.abs(phase - 0.33))))
    normals = np.empty_like(tangent)
    if strength[anchor] > 1e-5:
        normals[anchor] = hints[anchor]
    else:
        t = tangent[anchor]
        axis = np.eye(3, dtype=np.float32)[int(np.argmin(np.abs(t)))]
        normals[anchor] = _unit(axis - t * float(t @ axis))

    for stride in (1, -1):
        stop = len(tangent) if stride > 0 else -1
        for i in range(anchor + stride, stop, stride):
            prev = i - stride
            a, b = tangent[prev], tangent[i]
            carried = normals[prev] - (a + b) * (float(normals[prev] @ b) / max(1 + float(a @ b), 1e-4))
            carried = _unit(carried - b * float(carried @ b))
            if np.linalg.norm(carried) < 1e-5:
                carried = hints[i] if strength[i] > 1e-5 else normals[anchor]
            across = np.cross(b, carried)
            angle = math.atan2(float(across @ hints[i]), float(carried @ hints[i]))
            correction = float(np.clip(0.33 * angle, -0.21, 0.21) * _smoothstep(strength[i] / 0.30))
            normals[i] = math.cos(correction) * carried + math.sin(correction) * across
    across = _unit(np.cross(tangent, normals))
    return across, _unit(np.cross(across, tangent))


def _longitudinal_tangent(path: np.ndarray) -> np.ndarray:
    tangent = _relax(np.gradient(path, axis=0), 0.24)
    good = np.linalg.norm(tangent, axis=1) > 1e-7
    if not np.any(good):
        raise ValueError("Card trajectory has no longitudinal direction")
    stations = np.arange(len(path))
    for axis in range(3):
        tangent[~good, axis] = np.interp(stations[~good], stations[good], tangent[good, axis])
    return _unit(tangent)



def _smooth_curve(values: np.ndarray, passes: int = 5) -> np.ndarray:
    """Suppress station noise while preserving the authored ends."""
    result = np.asarray(values, dtype=np.float32).copy()
    for _ in range(passes):
        result[1:-1] = (result[:-2] + 4.0 * result[1:-1] + result[2:]) / 6.0
    return result


def _smootherstep(value: np.ndarray | float) -> np.ndarray | float:
    t = np.clip(value, 0.0, 1.0)
    return np.clip(t ** 3 * (10.0 + t * (-15.0 + 6.0 * t)), 0.0, 1.0)


def _leaf_envelope(
    phase: np.ndarray, trunk: float, taper_start: float = 0.59, *, tip_fraction: float = _POINT_TIP_FRACTION,
) -> np.ndarray:
    """Keep a slender shoulder and blend down to the fitted terminal width."""
    root_tuck = trunk + (1.0 - trunk) * _smootherstep(phase / 0.24)
    tip_blend = _smootherstep((phase - taper_start) / (1.0 - taper_start))
    return root_tuck * (1.0 - (1.0 - tip_fraction) * tip_blend)


def _fit_tip(
    paths: np.ndarray, center: np.ndarray, tangent: np.ndarray, across: np.ndarray,
    spans: np.ndarray, length: float, kind: str, wisp: bool,
) -> tuple[int, float]:
    """Choose a terminal envelope from registered transverse span and the actual end line."""
    stations = np.linspace(0.0, 1.0, len(spans))
    mid, distal = np.interp((0.45, 0.90), stations, spans)
    ratio = distal / max(mid, 1e-5)
    end_ratio = spans[-1] / max(mid, 1e-5)
    # Discount brief fans just before the tips and sparse ends at the last station.
    retention = min(ratio, end_ratio) + 0.22 * abs(ratio - end_ratio)
    if kind.startswith("base_"):
        # Under-ribbons are clipped windows in continuous flows. Their end line
        # is imposed by the coverage boundary rather than by free strand ends.
        return _BLUNT, 0.81 + 0.06 * float(_smoothstep((ratio - 0.58) / 0.55))
    if wisp or kind in {"raised", "outline_tip", "plait_tip"} or len(paths) < 3:
        return _SINGLE_TIP, _POINT_TIP_FRACTION

    ends = paths[:, -1] - center[-1]
    u, v = ends @ across[-1], ends @ tangent[-1]
    u -= np.median(u)
    v -= np.median(v)
    # An oblique straight cut still has a flat terminal line. Bound the fit so
    # a steep diagonal made of genuinely staggered ends cannot pass as blunt.
    slope = np.clip(float(u @ v) / max(float(u @ u), 1e-9), -0.65, 0.65)
    stagger = float(np.ptp(np.quantile(v - slope * u, [0.11, 0.89])))
    if kind == "fringe":
        # Thin adjacent lanes of the same fringe may be sampled at different
        # heights. Use the lock scale as well as its lateral span in this case.
        flatness = stagger / max(0.22 * length, 2.15 * mid, 1e-5)
        if retention >= 0.51 and flatness <= 1.02:
            return _BLUNT, 0.80 + 0.07 * float(_smoothstep((retention - 0.51) / 0.72))
        if retention >= 0.34:
            return _MULTI_TIP, 0.63 + 0.09 * float(_smoothstep((retention - 0.34) / 0.80))
        return _SINGLE_TIP, _POINT_TIP_FRACTION

    turn = 1.0 - float(tangent[-16] @ tangent[-1])
    if kind == "cheek" and (np.min(tangent[-30:] @ tangent[-1]) < 0.78 or distal < 0.049):
        return _SINGLE_TIP, _POINT_TIP_FRACTION
    if retention >= 0.78 and stagger <= min(0.10 * length, 1.15 * max(mid, distal)) and turn < 0.18:
        return _BLUNT, 0.77 + 0.09 * float(_smoothstep((retention - 0.78) / 0.60))
    if retention >= 0.63 and distal >= 0.047:
        return _MULTI_TIP, 0.61 + 0.11 * float(_smoothstep((retention - 0.63) / 0.66))
    return _SINGLE_TIP, _POINT_TIP_FRACTION


@dataclass
class _LeafCourse:
    center: np.ndarray
    across: np.ndarray
    normal: np.ndarray
    pigment: np.ndarray
    half_width: float
    crown: float
    kind: str
    spread: np.ndarray | None = None
    flow_normal: np.ndarray | None = None
    tip_archetype: int = _SINGLE_TIP
    tip_fraction: float = _POINT_TIP_FRACTION


def _course_frame(center: np.ndarray, outward: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _transport_frame(_longitudinal_tangent(center), _unit(_smooth_curve(outward, 9)))


def _clean_pigment(samples: np.ndarray) -> np.ndarray:
    """Average real sample colors near p88 luminance without mixing RGB percentiles."""
    lightness = samples @ _LUMINANCE
    bright = np.quantile(lightness, 0.88, axis=0)
    bandwidth = np.maximum(0.015, 0.085 * bright)
    weight = np.exp(-0.5 * np.square((lightness - bright) / bandwidth))
    total = weight.sum(axis=0)
    nearest = np.take_along_axis(samples, np.abs(lightness - bright).argmin(axis=0)[None, ..., None], axis=0)[0]
    weighted = (samples * weight[..., None]).sum(axis=0) / np.maximum(total[..., None], 1e-8)
    return np.where((total > 1e-8)[..., None], weighted, nearest).astype(np.float32)


def _rephase(values: np.ndarray, start: float, end: float) -> np.ndarray:
    """Sample a window of already equally spaced stations, including both endpoints."""
    phase = np.linspace(start, end, values.shape[-2], dtype=np.float32) * (values.shape[-2] - 1)
    lo = np.minimum(phase.astype(np.intp), values.shape[-2] - 2)
    mix = (phase - lo).astype(np.float32)[:, None]
    return values[..., lo, :] * (1 - mix) + values[..., lo + 1, :] * mix


def _fit_course(
    groom, group: _Cohort, surface_sample, side: np.ndarray, ridge: float, crown_height: float,
    *, window: tuple[float, float] = (0.0, 1.0), wisp: bool = False,
) -> _LeafCourse:
    ids = group.ids
    paths = _rephase(groom.path[ids], *window)
    phase = np.linspace(0.0, 1.0, paths.shape[1], dtype=np.float32)
    terminal = 1.0 + 0.42 * _smoothstep((phase - 0.48) / 0.52)
    error = (np.square(paths - paths.mean(axis=0)).sum(axis=2) * terminal).mean(axis=1)
    seed_local = int(error.argmin())
    seed = paths[seed_local]
    proximity = np.mean(np.square(paths - seed), axis=(1, 2))
    core = np.argsort(proximity, kind="stable")[:max(3, round(0.76 * len(paths)))]
    fringe = group.kind == "fringe"
    seed_weight = (0.31 if fringe else 0.48) + 0.18 * _smoothstep((phase - 0.62) / 0.38)
    center = _smooth_curve(seed_weight[:, None] * seed + (1 - seed_weight[:, None]) * paths[core].mean(axis=0), 13)

    native = _rephase(groom.surface_normal[ids[core]], *window)
    guide = native[np.flatnonzero(core == seed_local)[0]]
    agrees = (native * guide).sum(axis=2) > 0.15
    measured = _unit((native * agrees[..., None]).sum(axis=0))
    outward = _unit(0.27 * guide + 0.73 * measured)
    if group.bundle is not None and len(group.bundle) > 1:
        radial = center.copy()
        radial[:, :2] -= _axis_xy(group.bundle, center[:, 2])
        radial[:, 2] = 0.0
        strength = _smootherstep(np.linalg.norm(radial, axis=1) / 0.095)
        radial = _unit(radial)
        use_radial = 0.45 * strength * _smoothstep(((radial * outward).sum(axis=1) + 0.24) / 0.98)
        outward = _unit((1 - use_radial[:, None]) * outward + use_radial[:, None] * radial)

    crown = 0.0
    if group.kind not in {"raised", "long_tail", "plait_tip"} and window[0] < 0.04:
        root_flow = float((center[7] - center[0]) @ side)
        crown = float(_smootherstep((center[0, 2] - crown_height + 0.19) / 0.12))
        crown *= float(_smootherstep(abs(root_flow) / 0.047))
        direction = float(np.sign(root_flow))
        to_ridge = direction * (float(center[0] @ side) - ridge)
        extension = float(np.clip(to_ridge + 0.024, 0.0, 0.078)) * crown
        decay = 1 - _smootherstep(phase / 0.28)
        center -= (decay * extension * direction)[:, None] * side
        center[:, 2] += decay * (0.009 * crown)

    if surface_sample is not None and group.kind != "raised":
        offset, surface_normal, confidence = surface_sample(center, outward)
        outward = _unit((1 - confidence[:, None]) * outward + confidence[:, None] * surface_normal)
        center += _smooth_curve(offset, 12) * (0.70 + 0.30 * _smootherstep(phase / 0.20))[:, None]
    center = _smooth_curve(center, 8)
    across, normal = _course_frame(center, outward)

    tangent = _longitudinal_tangent(center)
    local = _phase_register(paths, center, tangent) - center
    span = np.einsum("ijk,jk->ij", local, across)
    lo, hi = np.quantile(span, [0.11, 0.89], axis=0)
    measured_width = _smooth_curve(0.5 * (hi - lo), 16)
    spread = float(np.quantile(measured_width[9:-8], 0.66))
    length = float(np.linalg.norm(np.diff(center, axis=0), axis=1).sum())
    scale = {"raised": 0.68, "fringe": 1.17, "cheek": 1.04, "base_crown": 1.42,
             "base_flank": 1.16, "long_tail": 1.04}.get(group.kind, 1.03)
    long_tail = group.kind == "long_tail"
    floor = min(0.058 if long_tail else 0.038, 0.082 * length)
    width = float(np.clip(scale * spread, floor, max(floor, min(0.133 if long_tail else 0.116, 0.153 * length))))
    if fringe:
        width = min(width, 0.076)
    if group.kind == "raised":
        # The native crescent has a full leading edge and a tapered return.
        width = min(0.074, max(width, 0.060 * length))
    if wisp:
        width = min(0.021, max(0.005, 0.036 * length))
    shape = np.clip(measured_width / max(spread, 1e-5), 0.65, 1.25)
    shape = (0.75 + 0.25 * shape) if not wisp else None
    pigment = _clean_pigment(_rephase(groom.color[ids], *window))
    archetype, tip_fraction = _fit_tip(paths, center, tangent, across, hi - lo, length, group.kind, wisp)
    return _LeafCourse(center, across, normal, _smooth_curve(pigment, 17), width, crown, group.kind,
                       shape, tip_archetype=archetype, tip_fraction=tip_fraction)


def _axis_xy(bundle: np.ndarray, height: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(height, bundle[:, 0], bundle[:, i]) for i in (1, 2)])


def _plait_courses(groom, groups: list[_Cohort], limit: int) -> list[_LeafCourse]:
    """Fit staggered lobe leaves from cross-sections of native braid trajectories."""
    bundles: dict[int, list[_Cohort]] = {}
    for group in groups:
        if group.kind.startswith("plait") and group.bundle is not None and len(group.bundle) > 1:
            bundles.setdefault(id(group.bundle), []).append(group)
    if not bundles:
        return []
    courses = []
    per_bundle = limit // len(bundles)
    for family in bundles.values():
        authored = [group.ids for group in family if group.kind == "plait"]
        if not authored or per_bundle < 3:
            continue
        ids = np.concatenate([group.ids for group in family])
        tracks = groom.path[ids]
        strands = groom.path[np.concatenate(authored)]
        bundle = family[0].bundle
        # The native braid labels stop early on some attachments. Measure the
        # continuation of the braid separately from its few longest tip curls.
        top = float(np.median(strands[:, :, 2].min(axis=1))) + 0.34
        bottom = min(float(np.quantile(tracks[:, :, 2].min(axis=1), 0.075)) + 0.015, top - 0.28)
        if top - bottom < 0.30:
            continue
        z = np.linspace(bottom - 0.018, top + 0.058, 29, dtype=np.float32)
        xyz = tracks.reshape(-1, 3)
        axis = _axis_xy(bundle, z)
        sample_window = 0.065
        azimuths = np.linspace(0.0, math.tau, 25, endpoint=False)
        unit_dirs = np.column_stack((np.cos(azimuths), np.sin(azimuths)))
        radii = np.empty((len(z), len(azimuths)), dtype=np.float32)
        tint = np.empty((len(z), 3), dtype=np.float32)
        sample_tints = groom.color[ids].reshape(-1, 3)
        for i, height in enumerate(z):
            near = np.abs(xyz[:, 2] - height) < sample_window
            if not near.any():
                near[np.argmin(np.abs(xyz[:, 2] - height))] = True
            offset = xyz[near, :2] - axis[i]
            radii[i] = np.quantile(offset @ unit_dirs.T, 0.88, axis=0)
            tint[i] = _clean_pigment(sample_tints[near])
        radii = np.clip(_smooth_curve(radii, 6), 0.046, 0.201)
        tint = _smooth_curve(tint, 4)
        phases = np.linspace(0.0, 1.0, tracks.shape[1], dtype=np.float32)
        lanes = 4 if per_bundle >= 12 else 3
        tiers = min(4, per_bundle // lanes)
        step = (top - bottom) / tiers
        handedness = 1 if float(np.median(bundle[:, 1])) >= 0 else -1
        for band in range(tiers):
            for lane in range(lanes):
                # Adjacent lobes overlap lengthwise and sweep past each other.
                # Offset their starts so that the three tips do not ring the
                # same axial level and leave a thin waist across the braid.
                start = top - step * (band + 0.065 * lane)
                end = max(bottom - 0.040, start - step * (1.85 - 0.09 * lane))
                height = start + (end - start) * phases
                a0 = math.tau * lane / lanes + (band % 2) * 0.62 + 0.31
                angle = a0 + handedness * (-1) ** band * (0.27 + 0.73 * phases)
                outward = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
                table_u = (angle % math.tau) * (len(azimuths) / math.tau)
                ia = table_u.astype(np.int32)
                mix = table_u - ia
                ia %= len(azimuths)
                table_v = (z.size - 1) * (height - z[0]) / (z[-1] - z[0])
                iz = np.clip(table_v.astype(np.int32), 0, len(z) - 2)
                vz = np.clip(table_v - iz, 0.0, 1.0)
                r0 = (1 - mix) * radii[iz, ia] + mix * radii[iz, (ia + 1) % len(azimuths)]
                r1 = (1 - mix) * radii[iz + 1, ia] + mix * radii[iz + 1, (ia + 1) % len(azimuths)]
                radius = (1 - vz) * r0 + vz * r1
                pad = (0.015 + 0.063 * np.sin(math.pi * phases) ** 2) * (1 - 0.09 * band)
                xy = _axis_xy(bundle, height) + outward[:, :2] * (radius + pad)[:, None]
                center = _smooth_curve(np.column_stack((xy, height)), 9)
                across, normal = _course_frame(center, outward)
                pigment = np.column_stack([np.interp(height, z, tint[:, i]) for i in range(3)])
                length = float(np.linalg.norm(np.diff(center, axis=0), axis=1).sum())
                half_width = min(0.132, 0.96 * float(np.quantile(radius, 0.67)) + 0.025, 0.218 * length)
                if half_width > 0.007:
                    mid, distal = np.interp((0.45, 0.90), phases, radius)
                    tip_fraction = 0.62 + 0.08 * float(_smoothstep((distal / mid - 0.65) / 0.55))
                    courses.append(_LeafCourse(center, across, normal, pigment, half_width, 0.0, "plait_lobe",
                                               tip_archetype=_MULTI_TIP, tip_fraction=tip_fraction))
    return courses


def _make_leaf(course: _LeafCourse, layer: int, serial: int, profile: str, dense_base: bool) -> CardStrip:
    center, across, outward = course.center, course.across, course.normal
    distances = np.linalg.norm(np.diff(center, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(np.maximum(distances, 1e-7), dtype=np.float64)]
    phase = (arc / arc[-1]).astype(np.float32)
    root_width = (0.96, 0.83, 0.63)[layer]
    root_width += (0.99 - root_width) * course.crown
    scale = (1.07 if dense_base else 0.86) if layer == 0 else 1.0
    archetype = course.tip_archetype
    taper = {"fringe": 0.77, "cheek": 0.69, "long_tail": 0.80, "raised": 0.57,
             "plait_lobe": 0.69}.get(course.kind, 0.62)
    if archetype == _BLUNT:
        taper = 0.75
    if layer == 2:
        taper = 0.57
    if course.spread is not None and archetype != _SINGLE_TIP:
        trunk = _leaf_envelope(phase, root_width, tip_fraction=1.0) * course.spread
        taper_mix = _smootherstep((phase - taper) / (1.0 - taper))
        envelope = (1.0 - taper_mix) * trunk + taper_mix * (course.tip_fraction * trunk.max())
    else:
        envelope = _leaf_envelope(phase, root_width, taper, tip_fraction=course.tip_fraction)
        if course.spread is not None:
            envelope *= course.spread
    if course.kind == "long_tail" and layer == 1:
        # Keep more of the measured bend visible as the tail turns back in.
        envelope *= 1.0 + 0.10 * _smootherstep((phase - 0.58) / 0.27)
    width = course.half_width * scale * envelope
    rails = _cols(layer, profile)
    u = np.linspace(-1.0, 1.0, rails, dtype=np.float32)
    arch = (0.12 if profile == "ARCH" else 0.085) if rails > 2 else 0.0
    if course.kind == "plait_lobe":
        arch *= 3.75
    elif course.kind == "long_tail":
        arch *= 1.65
    elif course.kind == "fringe" and archetype == _BLUNT:
        arch *= 1.35
    relief = arch * width[:, None] * (1 - u ** 2)
    if layer == 0:
        inset = 0.036
        if course.kind == "base_crown":
            # Sit just under the crown at the parting, then return beneath the hero layer.
            inset = 0.036 - 0.021 * (1.0 - _smootherstep((phase - 0.11) / 0.35))[:, None]
        relief -= inset + arch * width[:, None]
    elif layer == 1:
        relief += 0.009
    else:
        relief += 0.015
    grid = (center[:, None] + across[:, None] * (width[:, None] * u)[..., None]
            + outward[:, None] * relief[..., None]).astype(np.float32)
    if archetype == _BLUNT and rails > 2:
        # Round the two corners with a shallow longitudinal bevel. Interior
        # rails carry the cut line so the hem stays broad in opaque geometry.
        bevel = (0.28 if course.kind == "fringe" else 0.18) * width
        bevel *= _smootherstep((phase - 0.82) / 0.18)
        grid -= _longitudinal_tangent(center)[:, None] * (bevel[:, None] * u ** 2)[..., None]
    geometry = _unit(np.cross(np.gradient(grid, axis=1), np.gradient(grid, axis=0)))
    geometry = np.where((geometry * outward[:, None]).sum(axis=2, keepdims=True) < 0, -geometry, geometry)
    macro = outward if course.flow_normal is None else course.flow_normal
    relief_weight = 0.36 if course.kind == "plait_lobe" else 0.20
    shading = _unit((1 - relief_weight) * macro[:, None] + relief_weight * geometry).astype(np.float32)
    colors = np.repeat(np.asarray(course.pigment, dtype=np.float32)[:, None], rails, axis=1)
    variant = int(layer == 2) if archetype == _SINGLE_TIP else serial % 2
    return CardStrip(grid, colors, shading, phase, 2 * archetype + variant, layer, course.kind)


def _cols(layer: int, profile: str) -> int:
    if layer == 2 or profile == "FLAT":
        return 2
    return 4 if layer == 1 and profile == "ARCH" else 3


def _adaptive_rows(cards: list[CardStrip], budget: int) -> list[CardStrip]:
    """Spend the remaining triangles where strip curvature needs more rows."""
    selected: list[set[int]] = []
    queue: list[tuple[float, int, int, int, int]] = []
    cost = [2 * (card.points.shape[1] - 1) for card in cards]
    widths = [float(np.median(np.linalg.norm(c.points[:, -1] - c.points[:, 0], axis=1))) for c in cards]
    detail = {
        "raised": 2.3,
        "fringe": 1.5,
        "cheek": 1.35,
        "plait": 1.4,
        "plait_lobe": 1.75,
        "plait_tip": 1.35,
        "outline_tip": 1.2,
    }
    minimum_rows = MIN_STRIP_ROWS

    def interval(index: int, a: int, b: int) -> tuple[float, int, int, int, int] | None:
        if b <= a + 1:
            return None
        card = cards[index]
        points = card.points
        blend = (card.v[a + 1:b] - card.v[a]) / max(float(card.v[b] - card.v[a]), 1e-7)
        delta = points[b] - points[a]
        line = points[a] + blend[:, None, None] * delta
        error = np.linalg.norm(points[a + 1:b] - line, axis=2).max(axis=1)
        error += 0.070 * float(np.linalg.norm(delta.mean(axis=0))) * blend * (1.0 - blend)
        middle = int(error.argmax())
        gain = float(error[middle]) * (1.0, 1.14, 0.62)[card.layer] * detail.get(card.kind, 1.0)
        gain /= math.sqrt((widths[index] + 0.028) * cost[index])
        return -gain, index, a, b, a + middle + 1

    minimum_cost = (minimum_rows - 1) * sum(cost)
    if minimum_cost > budget:
        raise RuntimeError(f"Triangle budget cannot fit {minimum_rows} rows on every card")
    budget_left = budget - minimum_cost
    row_targets = [minimum_rows] * len(cards)
    if budget >= 15000:
        for i, card in enumerate(cards):
            target = {"raised": 26, "plait_lobe": 12, "plait_tip": 14, "fringe": 14}.get(card.kind, 11)
            extra = cost[i] * (target - minimum_rows)
            if extra <= budget_left:
                row_targets[i] = target
                budget_left -= extra

    for index, card in enumerate(cards):
        end = len(card.points) - 1
        knots = {0, end}
        local = [interval(index, 0, end)]
        while len(knots) < row_targets[index]:
            if not local:
                break
            _, _, a, b, cut = heapq.heappop(local)
            knots.add(cut)
            for start, finish in ((a, cut), (cut, b)):
                entry = interval(index, start, finish)
                if entry is not None:
                    heapq.heappush(local, entry)
        selected.append(knots)
        for item in local:
            heapq.heappush(queue, item)

    while queue and budget_left >= min(cost):
        _, index, a, b, cut = heapq.heappop(queue)
        if cost[index] > budget_left:
            continue
        selected[index].add(cut)
        budget_left -= cost[index]
        for start, finish in ((a, cut), (cut, b)):
            entry = interval(index, start, finish)
            if entry is not None:
                heapq.heappush(queue, entry)

    fitted = []
    for card, stations in zip(cards, selected):
        rows = sorted(stations)
        points, phase = card.points[rows], card.v[rows]
        archetype = card.tile // 2
        if archetype != _SINGLE_TIP:
            # The row budget and collision tucks can shrink the shoulder by a
            # different amount than the hem. Finish the bevel on the final grid.
            widths = np.linalg.norm(points[:, -1] - points[:, 0], axis=1)
            lo, hi = (0.72, 0.92) if archetype == _BLUNT else (0.55, 0.78)
            tip = np.clip(widths[-1], lo * widths.max(), hi * widths[phase <= 0.83].max())
            hem = _smootherstep((phase - 0.83) / 0.17)
            center = points.mean(axis=1, keepdims=True)
            points += (tip / max(widths[-1], 1e-7) - 1.0) * hem[:, None, None] * (points - center)
        fitted.append(CardStrip(points, card.colors[rows], card.normals[rows], phase,
                                card.tile, card.layer, card.kind))
    return fitted


def _fringe_lanes(groom, group: _Cohort, front: np.ndarray, side: np.ndarray, count: int) -> list[_Cohort]:
    """Assign transverse lanes using the settled portion of the fringe."""
    paths = groom.path[group.ids]
    mid = paths[:, 27:58:3].mean(axis=1)
    level = np.quantile(paths[:, -1, 2], 0.60) + 0.12
    at_hem = paths[np.arange(len(paths)), 30 + np.abs(paths[:, 30:, 2] - level).argmin(axis=1)]
    order = (0.79 * at_hem + 0.21 * mid) @ side
    depth = mid @ front
    ends = np.linspace(*np.quantile(order, [0.018, 0.982]), count + 1)
    lanes = np.searchsorted(ends[1:-1], order)
    groups = []
    for lane in np.unique(lanes):
        members = np.flatnonzero(lanes == lane)
        if len(members) > 12:
            # Keep the exposed course when labeled strands cross behind the hem.
            cutoff = np.quantile(depth[members], 0.36)
            members = members[depth[members] >= cutoff]
        groups.append(_Cohort(group.ids[members], "fringe"))
    return groups


def _comb_fringe(courses: list[_LeafCourse], front, side, surface) -> None:
    """Keep fringe lanes in order across shared height slices and follow the hem."""
    if len(courses) < 3:
        return
    lo = min(float(c.center[-1, 2]) for c in courses)
    hi = max(float(c.center[:, 2].max()) for c in courses)
    heights = np.linspace(lo, hi, 65)
    chart = []
    for course in courses:
        path = course.center[int(course.center[:, 2].argmax()):]
        z = np.minimum.accumulate(path[:, 2])
        chart.append(np.interp(heights, z[::-1], (path @ side)[::-1]))
    chart = np.asarray(chart)
    ordered = np.sort(chart, axis=0)
    left, right = ordered[0], ordered[-1]
    evenly = left + np.linspace(0, 1, len(courses))[:, None] * (right - left)
    target = 0.49 * ordered + 0.51 * evenly
    phase = np.linspace(0, 1, len(courses[0].center))
    for i, course in enumerate(courses):
        center = course.center.copy()
        current = center @ side
        lateral = np.interp(center[:, 2], heights, target[i])
        apply = _smootherstep((phase - 0.10) / 0.55)
        center += (apply * np.clip(lateral - current, -0.13, 0.13))[:, None] * side
        if surface is not None:
            look = np.tile(center[-1], (29, 1))
            dz = np.linspace(0.082, -0.126, len(look))
            curve = center[-1] - center[-13]
            angle = float(np.clip((curve @ side) / min(float(curve[2]), -0.043), -0.46, 0.46))
            look += (dz * angle)[:, None] * side
            look[:, 2] += dz
            edge_depth = surface.front_depth(look, front)
            supported = np.flatnonzero(np.isfinite(edge_depth))
            if len(supported) >= 4:
                last = int(supported[-1])
                shift = float(np.clip(dz[last] - 0.029, -0.138, 0.070))
                end_mix = _smootherstep((phase - 0.59) / 0.41)
                center[:, 2] += end_mix * shift
                center += (end_mix * shift * angle)[:, None] * side
                # A local ridge in the depth scan gives a fuller rolled hem.
                # Reject depth discontinuities into a different lock or the nape.
                delta = edge_depth[last] - float(center[-1] @ front)
                center += (end_mix * np.clip(delta, -0.048, 0.068))[:, None] * front
                edge = edge_depth[supported[-7:]]
                if course.tip_archetype == _BLUNT and np.ptp(edge) < 0.105:
                    early = _unit(center[-10] - center[-23])
                    late = _unit(center[-1] - center[-10])
                    surface_turn = (float(edge.max() - edge[0]) - 0.012) / 0.060
                    flow_turn = (float((late - early) @ front) - 0.18) / 0.47
                    roll = float(_smoothstep(max(surface_turn, flow_turn)))
                    lip = _smootherstep((phase - 0.73) / 0.27) * roll
                    center += lip[:, None] * (0.041 * front + np.array([0.0, 0.0, 0.024]))
            depths = surface.front_depth(center, front)
            offset = np.nan_to_num(depths - center @ front)
            drift = _smooth_curve(np.clip(offset, -0.048, 0.102), 20)
            center += (drift * (0.52 + 0.43 * apply))[:, None] * front
        course.center = _smooth_curve(center, 10)
        course.across, course.normal = _course_frame(course.center, 0.62 * course.normal + 0.38 * front)
        # A little overlap under the mask preserves a smooth hem without wide petals.
        gap = (target[min(i + 1, len(courses) - 1)] - target[max(0, i - 1)]) / (1 if i in (0, len(courses) - 1) else 2)
        span = np.interp(center[21:54, 2], heights, gap)
        course.half_width = float(np.clip(max(course.half_width, 0.91 * np.quantile(span, 0.69)), 0.045, 0.077))
        # Overlap the upper shoulders under the parting, leaving the cut line
        # and silhouette edges as fitted. The shingling pass sets their depth order.
        interior = 1.0 - float(_smoothstep(abs(2.0 * i / (len(courses) - 1) - 1.0)))
        shoulder = _smootherstep((phase - 0.04) / 0.17) * (1 - _smootherstep((phase - 0.48) / 0.27))
        course.spread *= 1.0 + 0.23 * interior * shoulder


def _base_courses(groom, head, front, side, surface, ridge, crown, groups, count) -> list[_LeafCourse]:
    """Comb short inset leaves from the parting to the rear of the head."""
    if count <= 0:
        return []
    paths = groom.path - head
    steps = paths.shape[1] - 1
    relative_crown = crown - head[2]
    fringe = [group.ids for group in groups if group.kind == "fringe"]
    hem = (float(np.quantile(paths[np.concatenate(fringe), -1, 2], 0.63)) if fringe
           else relative_crown - 0.49)
    front_floor = max(hem + 0.115, relative_crown - 0.58)
    result = []
    nape_slots = count // 6 if count >= 30 else 0
    cap_slots = count - nape_slots
    stations = len(paths[0])
    phases = np.linspace(0, 1, stations)
    high_roots = paths[paths[:, 0, 2] >= relative_crown - 0.055, 0]
    apex = np.median(high_roots, axis=0)
    up = np.array([0, 0, 1], dtype=np.float32)
    rows = (
        ((cap_slots + 1) // 2, 0, 13, 28, "base_crown"),
        (cap_slots // 2, 7, 20, 39, "base_flank"),
        (nape_slots, 16, 29, 48, "base_nape"),
    )
    for row, (slots, first, mid, last, kind) in enumerate(rows):
        depth = paths[:, mid, :2] @ front[:2]
        width = paths[:, mid, :2] @ side[:2]
        azimuth = np.arctan2(width, depth)
        starts_high = paths[:, first, 2] > relative_crown - 0.18 - 0.16 * row
        radial = np.linalg.norm(paths[:, mid, :2], axis=1)
        for i in range(slots):
            pivot = (math.pi + 2.50 * ((i + 0.5) / slots - 0.5) if row == 2
                     else math.tau * (i + 0.5 * row) / slots - math.pi)
            front_weight = float(_smoothstep((math.cos(pivot) - 0.02) / 0.55))
            floor = front_weight * front_floor + (1 - front_weight) * (relative_crown - 0.59 - 0.13 * row)
            dist = np.abs((azimuth - pivot + math.pi) % math.tau - math.pi)
            fit = (starts_high & (paths[:, mid, 2] > floor) & (radial > 0.20) & (radial < 0.72))
            candidates = np.flatnonzero(fit & (dist < min(0.40, 1.6 * math.pi / slots)))
            if not len(candidates):
                candidates = np.flatnonzero(fit & (dist < min(0.54, 2.7 * math.pi / slots)))
            if not len(candidates):
                continue
            merit = dist[candidates] - 0.22 * paths[candidates, first, 2]
            ids = candidates[np.argsort(merit, kind="stable")[:28]]
            end = np.median(paths[ids, :last + 1, 2], axis=0)
            below = np.flatnonzero(end[mid:] < floor)
            finish = min(last, mid + int(below[0]) - 1) if len(below) else last
            course = _fit_course(groom, _Cohort(ids, kind), surface, side, ridge, crown,
                                 window=(first / steps, finish / steps))
            # Recheck the fitted center, accounting for the surface correction.
            # The frontal row stops above the shortest nearby fringe, including
            # its edge rails. Rear cap leaves never extend into the nape.
            if front_weight > 0.10:
                safe = course.center[:, 2] >= head[2] + floor + 0.018
                if not safe[-1] or not safe.all():
                    cut = np.flatnonzero(~safe)[0]
                    if cut < 12:
                        continue
                    end = (cut - 1) / (len(safe) - 1)
                    course.center = _rephase(course.center, 0.0, end)
                    course.pigment = _rephase(course.pigment, 0.0, end)
                    course.across, course.normal = _course_frame(course.center, _rephase(course.normal, 0.0, end))
            relative = course.center - head
            position_angle = np.arctan2(relative @ side, relative @ front)
            turn = np.clip((position_angle - pivot + math.pi) % math.tau - math.pi, -0.34, 0.34)
            # Keep the observed sweep, but space the courses around their own
            # azimuths so two leaves do not leave their neighbor's sector bare.
            angle = pivot + 0.54 * _smooth_curve(turn, 16)
            ray = np.cos(angle)[:, None] * front + np.sin(angle)[:, None] * side
            r = np.linalg.norm(relative[:, :2], axis=1)
            center = head + r[:, None] * ray + relative[:, 2, None] * up
            if row == 0:
                root = head + apex + 0.024 * ray[0] - 0.011 * up
                close_parting = 1 - _smootherstep(phases / 0.46)
                center += (root - center[0]) * close_parting[:, None]
            # A bounded adjustment toward the groom preserves asymmetric
            # partings and undercuts while keeping the radial sequence.
            course.center = _smooth_curve(0.25 * course.center + 0.75 * center, 10)
            if row == 0 and surface is not None:
                # Raise the upper under-ribbons where radial combing left them
                # below a supported crown ridge. The fitted shoulder is unchanged.
                top = surface.crown_height(course.center)
                lift = np.clip(np.nan_to_num(top - course.center[:, 2] + 0.010), 0.0, 0.084)
                high = _smootherstep((course.center[:, 2] - crown + 0.14) / 0.12)
                root = 1.0 - _smootherstep((phases - 0.17) / 0.26)
                course.center[:, 2] += _smooth_curve(lift * high * root, 8)
            radial_normal = _unit(ray * r[:, None] + np.maximum(relative[:, 2], -0.10)[:, None] * up)
            course.across, course.normal = _course_frame(course.center, 0.42 * course.normal + 0.58 * radial_normal)
            length = float(np.linalg.norm(np.diff(course.center, axis=0), axis=1).sum())
            if length < 0.11:
                continue
            desired = (0.054 + 0.012 * row) * (25 / max(slots, 15))
            course.half_width = min(max(course.half_width, desired), 0.195 * length, 0.091)
            result.append(course)
    return result


def _harmonize_courses(courses: list[_LeafCourse]) -> None:
    """Smooth the shared flow and recover a lock's pigment from adjacent lit samples."""
    reference = np.concatenate([course.center[::6] for course in courses])
    normal = np.concatenate([course.normal[::6] for course in courses])
    pigment = np.concatenate([course.pigment[::6] for course in courses])
    lightness = pigment @ _LUMINANCE
    for course in courses:
        # Do not blend a narrow return curl with the surrounding cap.
        if course.kind == "raised":
            continue
        distance = np.square(course.center[:, None] - reference).sum(axis=2)
        nearby = np.argpartition(distance, min(23, len(reference) - 1), axis=1)[:, :24]
        d = np.take_along_axis(distance, nearby, axis=1)
        alignment = (normal[nearby] * course.normal[:, None]).sum(axis=2)
        weights = np.exp(-d / 0.010) * _smoothstep((alignment - 0.39) / 0.51)
        smooth = (weights[..., None] * normal[nearby]).sum(axis=1)
        flow_blend = 0.30 if course.kind == "plait_lobe" else 0.50
        course.flow_normal = _unit(_smooth_curve((1.0 - flow_blend) * course.normal + flow_blend * _unit(smooth), 13))
        tint = course.pigment
        luminance = tint @ _LUMINANCE
        anchor = _clean_pigment(tint)
        hue = tint / np.maximum(luminance[:, None], 0.045)
        nearby_hue = pigment[nearby] / np.maximum(lightness[nearby, None], 0.045)
        comparable = np.linalg.norm(hue[:, None] - nearby_hue, axis=2) < 0.38
        recovery = np.exp(-d / 0.014) * (d < 0.043) * comparable
        recovery *= _smoothstep((lightness[nearby] - luminance[:, None] * 1.11) / 0.22)
        strength = recovery.sum(axis=1)
        neighbor = (recovery[..., None] * pigment[nearby]).sum(axis=1) / np.maximum(strength[:, None], 1e-7)
        blend = 0.74 * _smoothstep(strength / 2.6)
        tint = (1 - blend[:, None]) * tint + blend[:, None] * neighbor
        low = _smoothstep(((anchor @ _LUMINANCE) * 0.78 - tint @ _LUMINANCE) / 0.30)
        course.pigment = _smooth_curve((1 - low[:, None]) * tint + low[:, None] * anchor, 20)


def _shingle(cards: list[CardStrip]) -> None:
    """Resolve actual ribbon crossings with bounded offsets and local edge tucks.

    Use a coarse strip BVH to locate contacts, then spread each correction over
    neighboring stations. Retain the centerline and silhouette away from those
    contacts. Base/hero contacts always put the base on the inner side.
    """
    stations = np.linspace(0, len(cards[0].points) - 1, 19, dtype=int)
    sample_count = len(stations)
    i = np.arange(sample_count - 1) * 3
    faces = np.stack((np.column_stack((i, i + 1, i + 4, i + 3)),
                      np.column_stack((i + 1, i + 2, i + 5, i + 4))), axis=1).reshape(-1, 4)
    cell_count = len(faces)
    faces = (np.arange(len(cards))[:, None, None] * (3 * sample_count) + faces).reshape(-1, 4)
    station_index = np.arange(len(cards[0].points))
    kernel = np.exp(-0.5 * np.square((station_index[None, :] - (stations[:-1] + stations[1:])[:, None] * 0.5) / 4.5))
    layers = np.asarray([card.layer for card in cards])
    for _ in range(4):
        centers = np.asarray([card.points.mean(axis=1) for card in cards])
        proxy = np.asarray([np.stack((card.points[stations, 0], centers[j, stations], card.points[stations, -1]), axis=1)
                            for j, card in enumerate(cards)])
        tree = BVHTree.FromPolygons(proxy.reshape(-1, 3).tolist(), faces.tolist())
        hits = np.asarray(tree.overlap(tree), dtype=np.int32).reshape(-1, 2)
        owners = hits // cell_count
        hits = hits[owners[:, 0] < owners[:, 1]]
        if not len(hits):
            break
        cells = np.unique(hits // 2, axis=0)
        a, b = (cells // (sample_count - 1)).T
        ia, ib = (cells % (sample_count - 1)).T
        sa = (stations[ia] + stations[ia + 1]) // 2
        sb = (stations[ib] + stations[ib + 1]) // 2
        normal = np.asarray([_unit(card.normals.mean(axis=1)) for card in cards])
        na, nb = normal[a, sa], normal[b, sb]
        parallel = (na * nb).sum(axis=1)
        signed = ((centers[a, sa] - centers[b, sb]) * _unit(na + nb)).sum(axis=1)
        # Use the occupied pair's depth order as a tie-breaker at near-coplanar
        # contacts so the same two ribbons do not keep swapping here.
        pair = a * len(cards) + b
        aligned = _smoothstep((parallel - 0.15) / 0.68)
        order = np.bincount(pair, weights=signed * aligned)[pair]
        outer = np.where(np.abs(signed) > 0.010, signed, order) > 0.0
        different_layer = layers[a] != layers[b]
        ma = np.where(different_layer, layers[a] > layers[b], outer)
        step = (0.009 + 0.007 * different_layer) * aligned
        tuck = 0.055 + 0.055 * (1 - aligned)
        delta = np.zeros((len(cards), sample_count - 1), dtype=np.float32)
        weight = np.zeros_like(delta)
        narrow = np.zeros_like(delta)
        for owner, station, move in ((a, ia, np.where(ma, step, -step)), (b, ib, np.where(ma, -step, step))):
            np.add.at(delta, (owner, station), move)
            np.add.at(weight, (owner, station), 1)
            np.maximum.at(narrow, (owner, station), tuck)
        for j, card in enumerate(cards):
            if not np.any(weight[j]):
                continue
            influence = (weight[j] > 0) @ kernel
            offset = (delta[j] / np.maximum(weight[j], 1)) @ kernel / np.maximum(influence, 1)
            shrink = np.max(narrow[j, :, None] * kernel, axis=0)
            if card.tile // 2 != _SINGLE_TIP:
                # Separate broad hems in depth without pinching their terminal rails.
                shrink *= 1.0 - 0.42 * _smootherstep((card.v - 0.73) / 0.27)
            if card.kind == "fringe":
                shrink *= 0.72 + 0.28 * _smootherstep((card.v - 0.33) / 0.38)
            card.points += ((centers[j, :, None] - card.points) * shrink[:, None, None]
                            + normal[j, :, None] * offset[:, None, None])


def fit_strand_ribbons(groom, head, front, budget, profile, dense_base, surface_sample) -> list[CardStrip]:
    """Fit independent combed base courses, surface locks, and silhouette tips."""
    feature, turns = _path_features(groom)
    groups = _cohorts(groom, head, front)
    n = len(groom.path)
    hero_goal = min(n, int(np.clip(round(104 + 0.0016 * budget), 128, 152))
                    if budget >= 15000 else max(5, round(budget / 158)))
    base_goal = min(n, 60 if budget >= 15000 else max(0, round(budget / 270)))
    wisp_goal = min(n, int(np.clip(round(16 + budget / 5000), 19, 24))
                    if budget >= 15000 else max(0, round(budget / 950)))
    strip_cost = 2 * (MIN_STRIP_ROWS - 1)
    while strip_cost * (hero_goal * (_cols(1, profile) - 1) + base_goal * (_cols(0, profile) - 1) + wisp_goal) > budget:
        if base_goal > 0:
            base_goal -= 1
        elif wisp_goal > 0:
            wisp_goal -= 1
        elif hero_goal > 1:
            hero_goal -= 1
        else:
            raise ValueError(f"Triangle budget is too small for a {MIN_STRIP_ROWS}-row card")

    lobes = _plait_courses(groom, groups, min(32, hero_goal // 3 + 3))
    side = np.cross([0.0, 0.0, 1.0], front).astype(np.float32)
    roots = groom.path[:, 0]
    crown = float(np.quantile(roots[:, 2], 0.99))
    ridge = float(np.median(roots[roots[:, 2] >= np.quantile(roots[:, 2], 0.91)] @ side))
    base = _base_courses(groom, head, front, side, surface_sample, ridge, crown, groups, base_goal)
    fringe = []
    remaining = []
    for group in groups:
        if group.kind == "fringe" and hero_goal >= 24:
            fringe = _fringe_lanes(groom, group, front, side, min(21, hero_goal // 6))
        elif group.kind != "plait_tail" or not lobes:
            remaining.append(group)
    limit = max(0, hero_goal - len(lobes) - len(fringe))
    if len(remaining) > limit:
        remaining = sorted(remaining, key=lambda group: (-len(group.ids), int(group.ids[0])))[:limit]
    primary = fringe + _clumps(remaining, feature, limit)

    def fit(group, wisp=False):
        start = 0.50 if wisp else 0.0
        if group.kind == "long_tail" and not wisp:
            path = np.median(groom.path[group.ids], axis=0) - head
            attachment = np.flatnonzero(np.abs(path @ side) > 0.47)
            if len(attachment):
                start = min(0.24, max(0.0, (int(attachment[0]) - 2) / (len(path) - 1)))
        return _fit_course(groom, group, surface_sample, side, ridge, crown, window=(start, 1.0), wisp=wisp)

    hero = [fit(group) for group in primary]
    _comb_fringe(hero[:len(fringe)], front, side, surface_sample)
    wisps = []
    ranked = []
    for index, (group, course) in enumerate(zip(primary, hero)):
        if group.kind in {"raised", "fringe", "plait"} or len(group.ids) < 3:
            continue
        tail = groom.path[group.ids, 40:] - head
        radius = np.linalg.norm(tail[:, :, :2], axis=2).mean(axis=1)
        outside = np.linalg.norm(tail - (course.center[None, 40:] - head), axis=2).mean(axis=1)
        scores = radius + 0.30 * outside + 0.027 * np.minimum(turns[group.ids], 6.0)
        order = np.argsort(scores, kind="stable")[-max(1, len(tail) // 8):]
        merit = float(scores[order].mean()) + (0.18 if group.kind in {"cheek", "outline_tip", "plait_tip"} else 0.0)
        tip = tail[order, -1].mean(axis=0)
        # Distribute accents around the silhouette, including the crown sides.
        sector = int(12 * ((math.atan2(float(tip @ side), float(tip @ front)) / math.tau) % 1.0))
        ranked.append((merit, index, sector, group.ids[order]))
    used: dict[tuple[str, int], int] = {}
    last_tips = []
    for _, index, sector, ids in sorted(ranked, key=lambda item: (-item[0], item[1])):
        if len(wisps) >= wisp_goal:
            break
        source = primary[index]
        key = (source.kind, sector)
        cap = 2 if source.kind == "long_tail" else 3
        if used.get(key, 0) >= cap:
            continue
        tip = groom.path[ids, -1].mean(axis=0)
        if any(np.linalg.norm(tip - previous) < 0.048 for previous in last_tips):
            continue
        last_tips.append(tip)
        used[key] = used.get(key, 0) + 1
        wisps.append(fit(_Cohort(ids, source.kind, source.bundle), wisp=True))

    hero.extend(lobes)
    _harmonize_courses(hero + base + wisps)
    cards = [_make_leaf(course, layer, serial, profile, dense_base)
             for layer, courses in enumerate((base, hero, wisps)) for serial, course in enumerate(courses)]
    _shingle(cards)
    return _adaptive_rows(cards, budget)
