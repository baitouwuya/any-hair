"""Fit and synthesize woven braid bundles in a measured 3D sagittal envelope."""

from __future__ import annotations

from math import tau
import numpy as np


BRAID_STYLE_CLASSIC_3 = "CLASSIC_3"
BRAID_STYLE_PANCAKED_3 = "PANCAKED_3"
BRAID_STYLE_ROPE_2 = "ROPE_2"
BRAID_STYLE_FISHTAIL_4 = "FISHTAIL_4"
BRAID_STYLE_SCALP_UPDO = "SCALP_UPDO"


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _quintic(t):
    t = np.clip(t, 0.0, 1.0)
    return t**3 * (10.0 + t * (-15.0 + 6.0 * t))


def _fit_phase(
    arc: np.ndarray,
    offsets: np.ndarray,
    weights: np.ndarray,
    min_period: float,
    max_period: float,
    min_cycles: float = 2.35,
):
    """Fit dominant alternating lobe period, phase, and coherence score."""
    periods = np.linspace(min_period, max_period, 128)
    wave = np.exp(-1j * tau * arc[:, None] / periods)
    strength = (weights * offsets) @ wave
    score = np.abs(strength) / max(float(np.sum(weights * np.abs(offsets))), 1e-10)
    score[np.ptp(arc) / periods < min_cycles] = 0.0
    best = int(np.argmax(score))
    return float(periods[best]), float(np.angle(strength[best])), float(score[best])


def _principal_frame_orientation(cloud: np.ndarray, center: np.ndarray, tangent: np.ndarray, sign: float) -> np.ndarray:
    """Anchor B to anterior X unless the sculpt is unmistakably wider along X."""
    mid = slice(len(center) // 5, 4 * len(center) // 5)
    t = _unit(tangent[mid].mean(axis=0))
    anterior = np.array((1.0, 0.0, 0.0))
    lateral = np.array((0.0, sign, 0.0))
    projected = anterior - (anterior @ t) * t
    if np.linalg.norm(projected) < 0.2:
        return lateral
    x = _unit(projected)
    y = _unit(np.cross(t, x))
    indices = np.linspace(mid.start, mid.stop - 1, 15, dtype=int)
    spans = []
    for i in indices:
        local = _slice_offsets(cloud, center[i], tangent[i])
        if len(local) >= 9:
            lo, hi = np.quantile(local @ np.column_stack((x, y)), (0.025, 0.975), axis=0)
            spans.append(hi - lo)
    if spans:
        front_back, side_to_side = np.median(spans, axis=0)
        if side_to_side < 0.74 * front_back:
            return y if y @ lateral >= 0.0 else -y
    return anterior


def _twist_free_frame(center: np.ndarray, outward_ref: np.ndarray, sign: float) -> tuple[np.ndarray, np.ndarray]:
    """Track a continuous orthogonal B,N frame, rolling toward a stable view axis."""
    from .flow_atlas import transport

    t = _unit(np.gradient(center, axis=0))
    normal, _ = transport(center, outward_ref)
    projected = outward_ref - (t @ outward_ref)[:, None] * t
    roll_weight = _quintic((np.linalg.norm(projected, axis=1) - 0.20) / 0.30)
    for i in range(len(center)):
        if i:
            a, b = t[i - 1], t[i]
            turn = np.cross(a, b)
            prev = normal[i - 1]
            if a @ b > -0.999:
                turn_prev = np.cross(turn, prev)
                prev = prev + turn_prev + np.cross(turn, turn_prev) / (1.0 + a @ b)
            normal[i] = _unit(prev - (prev @ b) * b)
        target = _unit(projected[i])
        if normal[i] @ target < 0.0:
            target = -target
        normal[i] = _unit((1.0 - roll_weight[i]) * normal[i] + roll_weight[i] * target)
    across = _unit(np.cross(t, normal))
    if float(np.median(across[:, 1])) * sign < 0.0:
        across = -across
    return normal, across


def _slice_offsets(cloud, center, tangent):
    d = cloud - center
    along = d @ tangent
    # Limit capture to the local braid shaft without pulling in distant curled C-hook loops
    # or neighboring nape hair. Orthogonal projection preserves sagittal bows cleanly.
    keep = (np.abs(along) < 0.024) & (np.einsum("ij,ij->i", d, d) < 0.155**2)
    return d[keep] - along[keep, None] * tangent


_SECTION_ANGLES = np.linspace(0.0, tau, 16, endpoint=False)
_SECTION_DIRECTIONS = np.column_stack((np.cos(_SECTION_ANGLES), np.sin(_SECTION_ANGLES)))


def _section_centroid(offsets):
    """Centroid of the convex, quantile-trimmed section, independent of sample density inside it."""
    limit = float(np.abs(offsets).max()) + 1e-8
    polygon = limit * np.array(((-1., -1.), (1., -1.), (1., 1.), (-1., 1.)))
    supports = np.quantile(offsets @ _SECTION_DIRECTIONS.T, 0.985, axis=0)
    for direction, support in zip(_SECTION_DIRECTIONS, supports):
        residual = polygon @ direction - support
        clipped = []
        for k in range(len(polygon)):
            before, after = residual[k - 1], residual[k]
            if (before <= 0.0) != (after <= 0.0):
                clipped.append(polygon[k - 1] + before / (before - after) * (polygon[k] - polygon[k - 1]))
            if after <= 0.0:
                clipped.append(polygon[k])
        if len(clipped) < 3:
            return None
        polygon = np.asarray(clipped)
    nxt = np.roll(polygon, -1, axis=0)
    wedge = polygon[:, 0] * nxt[:, 1] - polygon[:, 1] * nxt[:, 0]
    area2 = float(wedge.sum())
    return None if area2 <= 1e-12 else wedge @ (polygon + nxt) / (3.0 * area2)


def measure_full_braid_axis(cloud: np.ndarray, initial: np.ndarray, sign: float):
    """Return the arc-length centerline, N, B, independent half-extents, and arc."""
    from .flow_atlas import arc_length, fair, resample

    cloud = np.asarray(cloud, dtype=np.float64)
    initial = np.asarray(initial, dtype=np.float64)
    if len(cloud) < 9 or len(initial) < 2 or arc_length(initial)[-1] <= 1e-8:
        return None
    center = resample(initial, 81)
    stations = np.arange(len(center))
    tangent = _unit(np.gradient(center, axis=0))
    outward_ref = _principal_frame_orientation(cloud, center, tangent, sign)
    s_grid = np.linspace(0.0, 1.0, len(center))
    root_anchor = _quintic(s_grid / 0.14)[:, None]
    initial_resampled = center.copy()
    for _ in range(4):
        tangent = _unit(np.gradient(center, axis=0))
        normal, across = _twist_free_frame(center, outward_ref, sign)
        measured, shifts = [], []
        for i, (point, t, n, b) in enumerate(zip(center, tangent, across, normal)):
            local = _slice_offsets(cloud, point, t)
            if len(local) < 9:
                continue
            centroid = _section_centroid(local @ np.column_stack((n, b)))
            if centroid is not None:
                measured.append(i)
                shifts.append(centroid[0] * n + centroid[1] * b)
        if len(measured) < 0.68 * len(center):
            return None
        delta = np.column_stack([np.interp(stations, measured, col) for col in np.asarray(shifts).T])
        # Clamp per-station centroid pull so a curling distal tassel cannot yank the
        # lower woven shaft sideways or upward, and anchor top 14% smoothly to ear root
        # so attach_strips reliably binds all N bundles on BOTH left and right braids!
        d_norm = np.linalg.norm(delta, axis=1, keepdims=True)
        delta = np.where(d_norm > 0.045, delta * (0.045 / np.maximum(d_norm, 1e-12)), delta)
        delta *= root_anchor
        cand = fair(center + 0.78 * delta, 32.0)
        cand = (1.0 - root_anchor) * initial_resampled + root_anchor * cand
        if initial[-1, 2] < initial[0, 2] - 0.10:
            cut = int(0.75 * len(cand))
            for k in range(cut, len(cand)):
                if cand[k, 2] > cand[k - 1, 2] - 1e-4:
                    cand[k, 2] = cand[k - 1, 2] - 0.002
        center = resample(cand, len(center))

    tangent = _unit(np.gradient(center, axis=0))
    normal, across = _twist_free_frame(center, outward_ref, sign)
    measured, spans = [], []
    for i, (point, t, n, b) in enumerate(zip(center, tangent, across, normal)):
        local = _slice_offsets(cloud, point, t)
        if len(local) >= 9:
            lo, hi = np.quantile(local @ np.column_stack((n, b)), (0.030, 0.970), axis=0)
            measured.append(i)
            spans.append(0.5 * (hi - lo))
    if len(measured) < 0.68 * len(center):
        return None
    arc = arc_length(center)
    axial = np.linspace(0.0, arc[-1], len(center))
    reach = np.column_stack([np.interp(stations, measured, col) for col in np.asarray(spans).T])
    reach = np.column_stack([np.interp(axial, arc, col) for col in fair(reach, 26.0).T])
    # Natural top-heavy braid taper: keep fat pillowy upper ear puffs and crisp dainty bottom tips
    n_r = len(reach)
    s_r = np.linspace(0.0, 1.0, n_r)
    k_lo, k_hi = max(4, int(0.10 * n_r)), min(n_r - 2, int(0.56 * n_r))
    k_neck = max(4, int(0.32 * n_r))
    taper_ceil = 1.0 - 0.44 * _quintic((s_r - 0.44) / 0.56)
    top_boost = 1.12 - 0.12 * _quintic((s_r - 0.45) / 0.55)
    for col in range(2):
        upper_ref = float(np.quantile(reach[k_lo:k_hi, col], 0.80))
        reach[:k_neck, col] = np.maximum(reach[:k_neck, col], 0.90 * upper_ref)
        reach[:, col] = np.minimum(reach[:, col], upper_ref * taper_ceil)
        reach[:, col] *= top_boost
    return center, across, normal, reach, axial


def classify_braid_style(
    width: np.ndarray,
    depth: np.ndarray,
    phase_confidence: float,
    lobe_count: int,
    *,
    is_updo: bool = False,
) -> tuple[str, int]:
    """Automatically classify 3D braid topology and strand count from lobe geometry."""
    if is_updo:
        return BRAID_STYLE_SCALP_UPDO, 3
    w_med = float(np.median(width))
    d_med = max(float(np.median(depth)), 1e-4)
    w_p90 = float(np.quantile(width, 0.90))
    aspect = w_med / d_med
    lobe_mod = float(np.ptp(width)) / max(w_med, 1e-4)

    if aspect >= 1.58 and phase_confidence < 0.72 and lobe_count >= 7:
        return BRAID_STYLE_FISHTAIL_4, 4
    if aspect < 1.04 and w_p90 < 0.068 and phase_confidence < 0.58:
        return BRAID_STYLE_ROPE_2, 2
    if w_p90 >= 0.082 or (aspect >= 1.10 and lobe_mod >= 0.35):
        return BRAID_STYLE_PANCAKED_3, 3
    return BRAID_STYLE_CLASSIC_3, 3


def _build_nonstationary_phase(
    arc: np.ndarray,
    width: np.ndarray,
    period: float,
    phase0: float,
    n_strands: int,
) -> np.ndarray:
    """Integrate non-stationary local braid phase adapting pitch to tapered lobe width.

    Fat upper pancaked puffs get wider wavelength while tight distal segments
    coil proportionally tighter, preserving exact measured total lobe cycles!
    """
    if len(arc) < 3 or period <= 1e-6:
        return (tau * arc / max(period, 0.08) + phase0 + np.pi) / max(n_strands, 2)
    w_med = max(float(np.median(width)), 0.03)
    # Local frequency scales gently inversely with lobe width (omega ~ (W_med / W)^0.38)
    rel_freq = np.clip((w_med / np.maximum(width, 0.025)) ** 0.38, 0.78, 1.32)
    ds = np.diff(arc)
    mid_f = 0.5 * (rel_freq[:-1] + rel_freq[1:])
    raw_int = np.r_[0.0, np.cumsum(ds * mid_f)]
    if raw_int[-1] > 1e-8:
        raw_int *= arc[-1] / raw_int[-1]
    else:
        raw_int = arc
    divisor = 2.0 if n_strands == 2 else (4.0 if n_strands == 4 else 3.0)
    return (tau * raw_int / period + phase0 + np.pi) / divisor


def fit_side_plaits(patches, shapes, *, style_override: str = "AUTO"):
    """Detect and fit full-envelope volumetric side braids (ear root to curled tassel).

    Stage A requires alternating-lobe evidence. Stage B harvests adjacent upper
    ear-level lobes and extends the centerline into the ear/nape braid neck,
    measuring true full-envelope (W(s), D(s)), style, and non-stationary phase.
    """
    from .flow_atlas import fair, plait_tassels
    from .source_analysis import PlaitProfile

    all_verts = np.concatenate([p.vertices for p in patches]) if patches else np.zeros((0, 3))
    plaits = []

    for sign in (-1.0, 1.0):
        # Stage A: Require strict alternating-lobe evidence.
        seed_lobes = [
            row for row in shapes
            if 0.004 < row[1] < 0.42
            and 0.22 < sign * row[3][1] < 0.64
            and -0.82 < row[3][2] < -0.27
            and row[4][2] < -0.09
            and 0.05 < row[4][2] - row[2][2] < 0.45
            and max((row[4] - row[2])[:2]) < 0.24
        ]
        if len(seed_lobes) < 5 or sum(row[1] for row in seed_lobes) < 0.14:
            continue
        mid = np.stack([row[3] for row in seed_lobes])
        w = np.sqrt([row[1] for row in seed_lobes])
        lobe_z = mid[:, 2]
        design = np.column_stack((np.ones(len(mid)), lobe_z))
        coarse = np.linalg.lstsq(design * w[:, None], mid[:, :2] * w[:, None], rcond=None)[0]
        alternating = mid[:, 0] - design @ coarse[:, 0]
        _, _, evidence = _fit_phase(lobe_z.max() - lobe_z, alternating, w, 0.058, 0.165)
        if (
            evidence < 0.66
            or np.ptp(alternating) < 0.043
            or min(int((alternating > 0.004).sum()), int((alternating < -0.004).sum())) < 2
        ):
            continue

        # Stage B: Harvest adjacent upper/side braid lobes up to ear level (z <= +0.02)
        # while protecting forward facial tendrils (x > axis_x + 0.14)!
        seed_ids = {row[0] for row in seed_lobes}
        lobes = list(seed_lobes)
        z_seed_top = float(max(row[4][2] for row in seed_lobes))
        z_seed_bot = float(min(row[2][2] for row in seed_lobes))

        for row in shapes:
            comp, area, lo, r_mid, hi, _ = row
            if comp in seed_ids or area <= 0.003 or area >= 0.22:
                continue
            # Only harvest compact braid lobes below the rear hair cap (hi_z < -0.16,
            # span_z < 0.18) so rear cap locks (c=59, c=57) are NEVER stolen from flow_atlas!
            if not (0.20 < sign * r_mid[1] < 0.62 and z_seed_bot - 0.04 <= r_mid[2] <= min(-0.20, z_seed_top + 0.10)):
                continue
            if hi[2] >= -0.16 or max((hi - lo)[:2]) > 0.20 or (hi[2] - lo[2]) > 0.18:
                continue
            pred_xy = np.array((1.0, float(r_mid[2]))) @ coarse
            dist_xy = float(np.linalg.norm(r_mid[:2] - pred_xy))
            if dist_xy < 0.135 and float(r_mid[0]) < float(pred_xy[0]) + 0.13:
                lobes.append(row)
                seed_ids.add(comp)

        cloud_lobes = np.concatenate([row[5] for row in lobes])

        # Extend cloud upward smoothly into the exterior ear-level braid neck (z up to -0.19)
        # so upper puffs connect seamlessly with bright exterior color and zero gap!
        z_top_lobe = float(np.quantile(cloud_lobes[:, 2], 0.992))
        z_bot_lobe = float(np.quantile(cloud_lobes[:, 2], 0.035))
        z_neck_hi = min(-0.19, max(z_top_lobe + 0.085, -0.24))
        neck_verts = np.zeros((0, 3), dtype=np.float64)
        if len(all_verts) and z_neck_hi > z_top_lobe - 0.02:
            upper_mask = cloud_lobes[:, 2] >= 0.5 * (z_top_lobe + z_bot_lobe)
            u_pts = cloud_lobes[upper_mask] if upper_mask.sum() >= 20 else cloud_lobes
            u_des = np.column_stack((np.ones(len(u_pts)), u_pts[:, 2]))
            u_fit = np.linalg.lstsq(u_des, u_pts[:, :2], rcond=None)[0]
            u_fit[1] = np.clip(u_fit[1], -0.65, 0.65)
            band = (
                (all_verts[:, 2] >= z_top_lobe - 0.04)
                & (all_verts[:, 2] <= z_neck_hi)
                & (sign * all_verts[:, 1] > 0.25)
            )
            cand_v = all_verts[band]
            if len(cand_v):
                pred_v = np.column_stack((np.ones(len(cand_v)), cand_v[:, 2])) @ u_fit
                d_v = np.linalg.norm(cand_v[:, :2] - pred_v, axis=1)
                keep_v = (d_v < 0.135) & (cand_v[:, 0] < pred_v[:, 0] + 0.12)
                if keep_v.sum() >= 25:
                    neck_verts = cand_v[keep_v]

        cloud = np.vstack((cloud_lobes, neck_verts)) if len(neck_verts) else cloud_lobes
        z_start = float(np.quantile(cloud[:, 2], 0.982))
        # End woven shaft at 0.092 quantile so curled distal C-hook tassels are cleanly traced!
        z_end = float(np.quantile(cloud_lobes[:, 2], 0.092))
        if z_start - z_end < 0.16:
            continue

        z = np.linspace(z_start, z_end, 81)
        sections = [cloud[np.abs(cloud[:, 2] - level) < 0.024, :2] for level in z]
        if min(map(len, sections)) < 7:
            # Fallback to lobe-only z span if ear neck was sparse
            cloud = cloud_lobes
            z = np.linspace(float(np.quantile(cloud[:, 2], 0.985)), float(np.quantile(cloud[:, 2], 0.065)), 81)
            sections = [cloud[np.abs(cloud[:, 2] - level) < 0.024, :2] for level in z]
            if min(map(len, sections)) < 7:
                continue

        lower, upper = np.moveaxis(np.stack([np.quantile(s, (0.02, 0.98), axis=0) for s in sections]), 1, 0)
        initial = fair(np.column_stack((0.5 * (upper + lower), z)), 55.0)
        measured = measure_full_braid_axis(cloud, initial, sign)
        if measured is None:
            continue

        center, across, outward, reach, arc = measured
        # Detrend lobe centers against the smooth curved braid axis along the wide face
        axis = fair(center, 1200.0)
        lobe_mids = np.stack([row[3] for row in lobes])
        lobe_w = np.sqrt([row[1] for row in lobes])
        nearest = np.linalg.norm(lobe_mids[:, None] - axis[None], axis=2).argmin(axis=1)

        width = np.maximum(reach[:, 0], 0.018)
        depth = np.maximum(reach[:, 1], 0.016)

        # Keep lobe period inside [0.088, 0.125] so BOTH left and right braids
        # produce symmetric, crisp interlocking < > < > chevron lobes (~10-11.5 rad)
        # that stay smooth for physics guides without 2x aliasing or noodle collapse!
        p_min, p_max = 0.088, 0.125

        # Check alternating lobe offsets along BOTH across and outward (take stronger signal)
        off_u = np.sum((lobe_mids - axis[nearest]) * across[nearest], axis=1)
        off_v = np.sum((lobe_mids - axis[nearest]) * outward[nearest], axis=1)
        p_u, ph_u, c_u = _fit_phase(arc[nearest], off_u, lobe_w, p_min, p_max, min_cycles=1.65)
        p_v, ph_v, c_v = _fit_phase(arc[nearest], off_v, lobe_w, p_min, p_max, min_cycles=1.65)
        if c_u >= c_v and c_u >= 0.45 and np.ptp(off_u) >= 0.028:
            period, phase0, conf = p_u, ph_u, c_u
        elif c_v >= 0.45 and np.ptp(off_v) >= 0.028:
            period, phase0, conf = p_v, ph_v, c_v
        else:
            period, phase0, conf = _fit_phase(
                arc[nearest],
                alternating[:len(nearest)] if len(alternating) == len(nearest) else off_u,
                lobe_w,
                p_min,
                p_max,
                min_cycles=1.65,
            )

        style, n_strands = classify_braid_style(width, depth, conf, len(lobes), is_updo=False)
        override_strands = {
            BRAID_STYLE_CLASSIC_3: 3,
            BRAID_STYLE_PANCAKED_3: 3,
            BRAID_STYLE_ROPE_2: 2,
            BRAID_STYLE_FISHTAIL_4: 4,
            BRAID_STYLE_SCALP_UPDO: 3,
        }
        if style_override in override_strands:
            style = style_override
            n_strands = override_strands[style_override]
        wave = _build_nonstationary_phase(arc, width, period, phase0, n_strands)

        # Capture curled C-hook tassels cleanly on BOTH braids (retry slightly higher along shaft if < n_strands)
        t_rad = min(0.095, max(0.065, float(reach[-1].max() + 0.025)))
        tassels = plait_tassels(patches, center, t_rad)
        if len(tassels) < min(n_strands, 3):
            best_trim, best_t = 0, tassels
            for trim in (2, 4, 6):
                cand_t = plait_tassels(patches, center[:-trim], max(t_rad, 0.095))
                if len(cand_t) > len(best_t):
                    best_trim, best_t = trim, cand_t
                    if len(best_t) >= min(n_strands, 3):
                        break
            if best_trim > 0:
                center = center[:-best_trim]
                across = across[:-best_trim]
                outward = outward[:-best_trim]
                width = width[:-best_trim]
                depth = depth[:-best_trim]
                wave = wave[:-best_trim]
                arc = arc[:-best_trim]
                tassels = best_t
        lobe_pts = tuple(tuple(float(c) for c in row[3]) for row in lobes)
        plaits.append(
            PlaitProfile(
                center=center,
                across=across,
                outward=outward,
                width=width,
                depth=depth,
                phase=wave,
                woven=np.ones_like(arc),
                components=tuple(row[0] for row in lobes),
                tassels=tassels,
                style=style,
                n_strands=n_strands,
                lobe_centers=lobe_pts,
            )
        )
    return tuple(plaits)


def _woven_section(profile, weave, count, style):
    """Return bundle offsets and elliptical radii (compensated at s=0 for zero pinch)."""
    phase = profile.phase[None] + tau * np.arange(count)[:, None] / count
    if style == BRAID_STYLE_ROPE_2 and count == 2:
        ax, ay = 0.44, 0.44
        return (
            ax * np.cos(phase) * weave,
            ay * np.sin(phase) * weave,
            np.broadcast_to((0.56 + (1.0 - weave) * ax)[None], phase.shape).copy(),
            np.broadcast_to((0.56 + (1.0 - weave) * ay)[None], phase.shape).copy(),
        )
    fundamental = np.sin(phase)
    harmonic = np.sin(2.0 * phase)
    if style == BRAID_STYLE_FISHTAIL_4 and count == 4:
        ax, ay = 0.52, 0.32
        bulb = 0.98 + 0.08 * fundamental**2
        return (
            ax * fundamental * weave,
            ay * harmonic * weave,
            0.45 * bulb + (1.0 - weave) * ax,
            0.64 * bulb + (1.0 - weave) * ay,
        )
    if style == BRAID_STYLE_PANCAKED_3:
        ax, ay = 0.48, 0.40
        wide_bulb = 0.93 + 0.15 * fundamental**2
        deep_bulb = 0.95 + 0.08 * np.cos(phase)**2
        return (
            ax * fundamental * weave,
            ay * harmonic * weave,
            0.52 * wide_bulb + (1.0 - weave) * ax,
            0.67 * deep_bulb + (1.0 - weave) * ay,
        )
    if style == BRAID_STYLE_SCALP_UPDO:
        ax, ay = 0.40, 0.25
        bulb = 0.98 + 0.06 * fundamental**2
        return (
            ax * fundamental * weave,
            ay * harmonic * weave,
            0.55 * bulb + (1.0 - weave) * ax,
            0.70 * bulb + (1.0 - weave) * ay,
        )
    ax, ay = 0.44, 0.36
    bulb = 0.98 + 0.06 * fundamental**2
    return (
        ax * fundamental * weave,
        ay * harmonic * weave,
        0.55 * bulb + (1.0 - weave) * ax,
        0.70 * bulb + (1.0 - weave) * ay,
    )


def synthesize_woven_strips(analysis):
    """Synthesize plump full-envelope multi-style woven strips with 3/3 scalp attachment."""
    from .flow_atlas import LANES, Strip, arc_length, fair, transport

    result = []
    lanes = np.linspace(-0.976, 0.976, LANES)
    shell_height = np.sqrt(1.0 - lanes**2)
    for profile in analysis.side_plaits:
        owners = [p for p in analysis.patches if p.component in profile.components]
        if not owners:
            continue
        owner = max(owners, key=lambda p: p.area)
        owner_area = sum(p.area for p in owners)
        center, side, normal = profile.center, profile.across, profile.outward
        arc = arc_length(center)
        weave = _quintic(arc / max(0.18 * float(arc[-1]), 1e-8)) * profile.woven
        count = int(getattr(profile, "n_strands", 3))
        style = getattr(profile, "style", BRAID_STYLE_CLASSIC_3)
        ux, vy, rw, rh = _woven_section(profile, weave, count, style)
        x = ux * profile.width[None]
        y = vy * profile.depth[None]
        widths = rw * profile.width[None]
        depths = rh * profile.depth[None]

        for bundle, (u, v, w, h) in enumerate(zip(x, y, widths, depths)):
            path = center + u[:, None] * side + v[:, None] * normal
            frame, across = normal, side
            terminal = profile.tassels[bundle % len(profile.tassels)] if profile.tassels else None
            if terminal is not None:
                keep = len(path) - 4
                u_t = np.linspace(0.0, 1.0, len(terminal))
                terminal = terminal + (1.0 - _quintic(u_t / 0.38))[:, None] * (path[keep - 1] - terminal[0])
                seam_start = max(8, keep - 6)
                tip = fair(np.vstack((path[seam_start:keep], terminal[1:])), 10.0, 0.015)
                tip[0] = path[seam_start]
                path = np.vstack((path[:seam_start], tip))
                tip_frame, tip_across = transport(tip, normal[seam_start])
                if tip_across[0] @ side[seam_start] < 0.0:
                    tip_across = -tip_across
                frame = np.vstack((normal[:seam_start], tip_frame))
                across = np.vstack((side[:seam_start], tip_across))
                flare = (1.0 - 0.76 * _quintic((u_t[1:] - 0.16) / 0.84)) * (0.64 + 0.08 * np.sin(np.pi * u_t[1:]))
                w = np.r_[w[:keep], w[keep - 1] * flare]
                h = np.r_[h[:keep], h[keep - 1] * flare]

            surface = path[:, None] + (w[:, None] * lanes)[..., None] * across[:, None]
            shell = (h[:, None] * shell_height)[..., None] * frame[:, None]
            path_arc = arc_length(path)
            geom_area = 0.46 * float(np.trapezoid(np.pi * np.sqrt(2.0 * (w * w + h * h)), x=path_arc))
            bundle_area = max(owner_area / count, geom_area)
            volume = float(np.trapezoid(np.pi * w * h, x=path_arc))
            result.append(Strip(surface + shell, surface - shell, owner, bundle_area, volume, bundle=bundle))
    return result
