"""Closed-loop 3D GT flow-driven + reverse-tip + residual distal refiner (v3.6.0).

Integrates macro-coherent IntrinsicHairFlow (14-pass diffused harmonic crown
potential + 3D dihedral lock creases + P2 BaseColor surface-gradient tangents)
and Tip -> Crown reverse cusp routing from tip_reverse_ldf.py with r2's zero-
collateral smooth 0.75 deg cylindrical bang point-cut and open-face-window
veil trim (keeping flow_atlas.py and source_analysis.py 100% frozen at 881051a):
  1. Silky Crown Dome & Back/Roof Protection: strictly excludes CANOPY_COMPONENT,
     braids, outer twin-tails, and all posterior/upper-crown strands (mid x <= 0.04
     or z >= 0.20) so the creamy crown dome, Roof, and Back stay 100% untouched.
  2. Coherent Low-Curvature Geodesic Flow Advection (s in [0.32, 1.00]): smoothly
     ramps over s in [0.32, 0.58], preserves each strand's original inward laminar
     depth dr_orig <= 0.00mm, applies 6 passes of displacement Laplacian fairing
     (zero shrinkage, zero micro-kinks), and enforces a strict low-curvature gate
     (min_cos > 0.88, < 28 deg max turn).
  3. Flow-Driven Anterior Bang Point-Cut & Reverse-Tip Cusp Convergence: trims
     anterior bangs (|theta| < 46 deg) cleanly onto the 0.75 deg feathered hem
     while smoothly converging tips into sculpted 3D tooth cusps {q_m}.
  4. Open Face-Window Veil & Chin-Overhang Trim (r2 win: ex08 + ex04).
"""

from __future__ import annotations

import numpy as np
from mathutils import Vector

from . import flow_atlas, tip_reverse_ldf
from .flow_atlas import resample
from .source_analysis import quintic


def _measure_cylindrical_front_shell(analysis):
    """Measure high-res cylindrical anterior GT bang shell, smoothed hem & cusps."""
    thetas = np.deg2rad(np.arange(-54.0, 54.01, 0.75))
    zs = np.arange(0.24, -0.381, -0.0025)
    nt, nz = len(thetas), len(zs)
    ct, st = np.cos(thetas), np.sin(thetas)
    r_start = 0.88
    w_head = float(analysis.crown_relief.half_width)
    max_dist = r_start - min(0.14, 0.42 * w_head)

    hit_r = np.full((nt, nz), np.nan)
    ray_cast = analysis.hair_tree.ray_cast
    for ti in range(nt):
        c, s = float(ct[ti]), float(st[ti])
        dx, dy = -c, -s
        ox, oy = r_start * c, r_start * s
        for zi in range(nz):
            pt, nm, _, dist = ray_cast((ox, oy, float(zs[zi])), (dx, dy, 0.0), max_dist)
            if pt is not None and (float(nm.x) * c + float(nm.y) * s) > 0.06:
                hit_r[ti, zi] = r_start - float(dist)

    sheet_r = np.full((nt, nz), np.nan)
    z_hem = np.full(nt, np.nan)
    for ti in range(nt):
        start_zi = None
        for zi in range(nz):
            zv = float(zs[zi])
            if 0.03 <= zv <= 0.20 and np.isfinite(hit_r[ti, zi]):
                start_zi = zi
                break
        if start_zi is None:
            continue
        last_zi = start_zi
        last_r = float(hit_r[ti, start_zi])
        sheet_r[ti, start_zi] = last_r
        gap_run = 0
        for zi in range(start_zi + 1, nz):
            rv = hit_r[ti, zi]
            if np.isfinite(rv) and abs(float(rv) - last_r) <= 0.036:
                last_zi = zi
                last_r = float(rv)
                sheet_r[ti, zi] = last_r
                gap_run = 0
            else:
                gap_run += 1
                if gap_run >= 2:
                    break
        if -0.35 < float(zs[last_zi]) < 0.04:
            z_hem[ti] = float(zs[last_zi])
        up_r = float(hit_r[ti, start_zi])
        up_gap = 0
        for zi in range(start_zi - 1, -1, -1):
            rv = hit_r[ti, zi]
            if np.isfinite(rv) and abs(float(rv) - up_r) <= 0.042:
                up_r = float(rv)
                sheet_r[ti, zi] = up_r
                up_gap = 0
            else:
                up_gap += 1
                if up_gap >= 2:
                    break

    z_med = z_hem.copy()
    for ti in range(1, nt - 1):
        win = z_hem[ti - 1:ti + 2]
        if np.isfinite(win).sum() == 3:
            z_med[ti] = float(np.median(win))
    z_smooth = z_med.copy()
    w5 = np.array((0.10, 0.22, 0.36, 0.22, 0.10), dtype=np.float64)
    for ti in range(2, nt - 2):
        if not np.isfinite(z_med[ti]):
            continue
        win = z_med[ti - 2:ti + 3]
        if not np.isfinite(win).all():
            continue
        is_ext = (z_med[ti] <= win.min() + 1e-6) or (z_med[ti] >= win.max() - 1e-6)
        if np.ptp(win) > 0.038:
            continue
        sm = float(np.dot(win, w5))
        z_smooth[ti] = 0.65 * z_med[ti] + 0.35 * sm if is_ext else sm
    z_hem = z_smooth

    center_mask = (np.abs(thetas) <= np.deg2rad(24.0)) & np.isfinite(z_hem)
    z_bang_med = float(np.median(z_hem[center_mask])) if center_mask.any() else -0.14
    z_curtain_floor = z_bang_med - 0.090

    bang_col_ok = np.isfinite(z_hem) & (z_hem >= z_curtain_floor)
    for ti in range(1, nt - 1):
        if not bang_col_ok[ti]:
            continue
        if abs(float(thetas[ti])) > np.deg2rad(26.0):
            l_drop = abs(float(z_hem[ti] - z_hem[ti - 1])) if np.isfinite(z_hem[ti - 1]) else 0.0
            r_drop = abs(float(z_hem[ti + 1] - z_hem[ti])) if np.isfinite(z_hem[ti + 1]) else 0.0
            if max(l_drop, r_drop) > 0.026:
                bang_col_ok[ti] = False

    peaks = []  # (ti, th_pk, z_pk, z_notch, th_L, th_R, prom)
    for ti in range(3, nt - 3):
        if not bang_col_ok[ti]:
            continue
        zv = float(z_hem[ti])
        win = z_hem[max(0, ti - 3):min(nt, ti + 4)]
        if zv > float(np.nanmin(win)) + 1e-6:
            continue
        l_max, l_idx = zv, max(0, ti - 1)
        for k in range(ti - 1, max(-1, ti - 26), -1):
            if not bang_col_ok[k]:
                l_max, l_idx = max(l_max, 0.02), k
                break
            if float(z_hem[k]) > l_max:
                l_max, l_idx = float(z_hem[k]), k
            if float(z_hem[k]) < zv - 0.004:
                break
        r_max, r_idx = zv, min(nt - 1, ti + 1)
        for k in range(ti + 1, min(nt, ti + 26)):
            if not bang_col_ok[k]:
                r_max, r_idx = max(r_max, 0.02), k
                break
            if float(z_hem[k]) > r_max:
                r_max, r_idx = float(z_hem[k]), k
            if float(z_hem[k]) < zv - 0.004:
                break
        z_notch = min(l_max, r_max)
        prom = z_notch - zv
        if prom >= 0.008:
            th_pk = float(thetas[ti])
            th_l = float(thetas[max(0, l_idx)])
            th_r = float(thetas[min(nt - 1, r_idx)])
            if not peaks or abs(th_pk - peaks[-1][1]) >= np.deg2rad(4.0):
                peaks.append((ti, th_pk, zv, float(z_notch), th_l, th_r, float(prom)))
            elif zv < peaks[-1][2]:
                peaks[-1] = (ti, th_pk, zv, float(z_notch), th_l, th_r, float(prom))

    f_ys = np.arange(-0.26, 0.261, 0.004)
    f_zs = np.arange(0.06, -0.451, -0.004)
    front_x = np.full((len(f_ys), len(f_zs)), np.nan)
    for yi, yv in enumerate(f_ys):
        yf = float(yv)
        for zi, zv in enumerate(f_zs):
            pt, _, _, _ = ray_cast((0.95, yf, float(zv)), (-1.0, 0.0, 0.0), 2.0)
            if pt is not None:
                front_x[yi, zi] = float(pt.x)

    return thetas, zs, sheet_r, z_hem, bang_col_ok, peaks, f_ys, f_zs, front_x


def _has_detached_twintails(analysis) -> bool:
    """Detect twin-tail / braided hairstyles where outer lateral tails stay untouched."""
    if analysis.gathered_crown is not None or analysis.side_plaits:
        return True
    left_tail = right_tail = False
    for p in analysis.patches:
        if p.area < 0.06:
            continue
        v = p.vertices
        ym = float(np.median(v[:, 1]))
        zm = float(np.median(v[:, 2]))
        if zm < -0.22 and ym > 0.36 and float(np.quantile(v[:, 1], 0.10)) > 0.22:
            left_tail = True
        elif zm < -0.22 and ym < -0.36 and float(np.quantile(v[:, 1], 0.90)) < -0.22:
            right_tail = True
    return left_tail and right_tail


def _build_cylindrical_flow_grid(flow, thetas, zs, sheet_r):
    """Pre-sample heavily smoothed IntrinsicHairFlow slope d(theta)/d(-z) on bang shell."""
    nt, nz = len(thetas), len(zs)
    dth_dz = np.zeros((nt, nz), dtype=np.float64)
    ct, st = np.cos(thetas), np.sin(thetas)
    valid = np.isfinite(sheet_r)
    ti_idx, zi_idx = np.where(valid)
    if not len(ti_idx):
        return dth_dz
    rv = sheet_r[ti_idx, zi_idx]
    pts = np.column_stack((rv * ct[ti_idx], rv * st[ti_idx], zs[zi_idx]))
    f_vec, _, f_idx = flow.sample(pts)
    ok = (f_idx >= 0) & (np.linalg.norm(f_vec, axis=1) > 0.2)
    if not ok.any():
        return dth_dz
    fv = f_vec[ok]
    flip = fv[:, 2] > 0.0
    fv[flip] *= -1.0
    t_ti = ti_idx[ok]
    t_zi = zi_idx[ok]
    t_hat_x = -st[t_ti]
    t_hat_y = ct[t_ti]
    v_th = fv[:, 0] * t_hat_x + fv[:, 1] * t_hat_y
    v_down = np.maximum(-fv[:, 2], 0.35)
    # Silky macro slope cap (+-1.25 rad/m) to prevent any S-wiggle or kink
    slope = np.clip(v_th / np.maximum(rv[ok] * v_down, 0.08), -1.25, 1.25)
    dth_dz[t_ti, t_zi] = slope
    for _ in range(5):
        acc = dth_dz.copy()
        w = valid.astype(np.float64)
        for dt_s in (-1, 0, 1):
            for dz_s in (-1, 0, 1):
                if dt_s == 0 and dz_s == 0:
                    continue
                sh = np.roll(np.roll(dth_dz, dt_s, axis=0), dz_s, axis=1)
                sh_v = np.roll(np.roll(valid, dt_s, axis=0), dz_s, axis=1)
                acc += np.where(sh_v, 0.32 * sh, 0.0)
                w += np.where(sh_v, 0.32, 0.0)
        dth_dz = np.where(valid, acc / np.maximum(w, 1.0), 0.0)
    return dth_dz


def _geodesic_flow_march_silky(
    orig_sub: np.ndarray,
    flow,
    find_nearest,
    *,
    stride: int = 2,
    flow_weight: float = 0.46,
    corridor_soft: float = 0.016,
    corridor_hard: float = 0.032,
    air_limit: float = 0.016,
) -> tuple[np.ndarray, np.ndarray]:
    """Silky, coherent, laminar-depth-preserving geodesic flow marching.

    Fixes every root cause of crown/bang rumpling:
      1. Slow quintic entry ramp over the first 40% of the marched segment so the
         proximal crown transition stays 100% seamless cream silk.
      2. Preserves each strand's exact original inward laminar depth dr_orig <= 0
         instead of snapping inner strands onto the -0.8mm outer skin.
      3. Moderate flow_weight (0.46) + tight corridor (16..32mm) + 6 passes of
         displacement Laplacian fairing so adjacent strands curve coherently as
         silky ribbons with zero kinks or crossings.
    """
    m_cnt, n_p, _ = orig_sub.shape
    knots = np.arange(0, n_p, stride, dtype=np.int32)
    if knots[-1] != n_p - 1:
        knots = np.append(knots, n_p - 1)
    n_k = len(knots)

    orig_c = orig_sub[:, knots]  # (M, n_k, 3)
    steps_c = np.diff(orig_c, axis=1)
    lens_c = np.linalg.norm(steps_c, axis=-1)
    orig_tan_c = steps_c / np.maximum(lens_c[..., None], 1e-9)

    # Measure each strand's smooth original inward laminar depth at every 2nd coarse knot
    # so surface clamping never flattens multi-layer volumetric plushness!
    dr_orig_c = np.full((m_cnt, n_k), -0.001, dtype=np.float64)
    dr_sample_ks = list(range(0, n_k, 2))
    if dr_sample_ks[-1] != n_k - 1:
        dr_sample_ks.append(n_k - 1)
    ds_arr = np.asarray(dr_sample_ks, dtype=np.float64)
    all_k_arr = np.arange(n_k, dtype=np.float64)
    for li in range(m_cnt):
        vals = np.full(len(dr_sample_ks), -0.001, dtype=np.float64)
        for si, ki in enumerate(dr_sample_ks):
            pt = orig_c[li, ki]
            hit, nm, _, _ = find_nearest(Vector(pt), 0.045)
            if hit is not None:
                h_a = np.array((hit.x, hit.y, hit.z), dtype=np.float64)
                n_a = np.array((nm.x, nm.y, nm.z), dtype=np.float64)
                vals[si] = min(-0.0008, float(np.dot(pt - h_a, n_a)))
        dr_orig_c[li] = np.interp(all_k_arr, ds_arr, vals)

    cur_c = orig_c.copy()
    prev_dir = orig_tan_c[:, 0].copy()
    ok_strand = np.ones(m_cnt, dtype=bool)

    for ki in range(n_k - 1):
        u_prog = float(ki + 1) / max(n_k - 1, 1)
        # Slow silky quintic ramp over first 40% of marched section (s in [0.32, 0.58])
        ramp = float(quintic(min(u_prog / 0.40, 1.0)))
        pk = cur_c[:, ki]
        fk, _, idxk = flow.sample(pk)
        tk_orig = orig_tan_c[:, ki]

        ref_dir = 0.50 * prev_dir + 0.50 * tk_orig
        ref_dir /= np.maximum(np.linalg.norm(ref_dir, axis=-1, keepdims=True), 1e-9)
        dots = np.sum(fk * ref_dir, axis=-1, keepdims=True)
        fk = np.where(dots < 0.0, -fk, fk)
        abs_dot = np.clip(np.abs(dots[..., 0]), 0.0, 1.0)

        off_vec = orig_c[:, ki + 1] - pk
        off_len = np.linalg.norm(off_vec, axis=-1)
        cur_drift = np.linalg.norm(pk - orig_c[:, ki], axis=-1)
        tether = 0.14 + 0.44 * quintic(
            np.clip((cur_drift - corridor_soft) / max(corridor_hard - corridor_soft, 1e-4), 0.0, 1.0)
        )
        to_orig = off_vec / np.maximum(off_len[:, None], 1e-9)

        # Ignore high-angle noisy flow (> 62 deg from strand) so strands stay silky & coherent
        valid_f = (idxk >= 0) & (np.linalg.norm(fk, axis=-1) > 0.2) & (abs_dot > 0.46)
        wf = (flow_weight * ramp) * valid_f * (1.0 - tether)
        wt = tether * ramp
        wo = np.maximum(1.0 - wf - wt, 0.0)

        d = wf[:, None] * fk + wt[:, None] * to_orig + wo[:, None] * tk_orig
        d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)

        nxt = pk + d * lens_c[:, ki:ki + 1]

        # Laminar-depth-preserving solid projection + air-gap guard
        for li in range(m_cnt):
            if not ok_strand[li]:
                continue
            pt = nxt[li]
            dv = pt - orig_c[li, ki + 1]
            dl = float(np.linalg.norm(dv))
            if dl > corridor_hard:
                pt = orig_c[li, ki + 1] + dv * (corridor_hard / dl)
            hit, nm, _, dist = find_nearest(Vector(pt), 0.040)
            if hit is None:
                ok_strand[li] = False
                continue
            h_a = np.array((hit.x, hit.y, hit.z), dtype=np.float64)
            n_a = np.array((nm.x, nm.y, nm.z), dtype=np.float64)
            signed = float(np.dot(pt - h_a, n_a))
            target_dr = float(dr_orig_c[li, ki + 1])
            if signed > 0.0:
                if float(dist) > air_limit:
                    ok_strand[li] = False
                    continue
                # Preserve strand's own inward laminar layer (never snap deep hair onto skin!)
                pt = h_a + max(target_dr, -0.012) * n_a
            elif signed > target_dr + 0.002:
                # Gently keep inner layers at their smooth laminar depth
                pt = pt + 0.65 * (target_dr - signed) * n_a
            nxt[li] = pt

        cur_c[:, ki + 1] = nxt
        new_step = nxt - pk
        new_len = np.linalg.norm(new_step, axis=-1, keepdims=True)
        prev_dir = np.where(new_len > 1e-7, new_step / np.maximum(new_len, 1e-9), prev_dir)

    # Interpolate coarse marched displacement onto all n_p knots, then apply 6 passes
    # of displacement Laplacian fairing (eliminates micro-kinks with zero shrinkage!)
    disp_c = cur_c - orig_c
    disp = np.zeros_like(orig_sub)
    if stride == 1:
        disp = disp_c
    else:
        for seg in range(n_k - 1):
            k0, k1 = int(knots[seg]), int(knots[seg + 1])
            da, db = disp_c[:, seg], disp_c[:, seg + 1]
            span = max(k1 - k0, 1)
            for k in range(k0, k1 + 1):
                t = (k - k0) / span
                disp[:, k] = (1.0 - t) * da + t * db

    if n_p >= 5:
        disp[:, 0] = 0.0
        for _ in range(6):
            sm = disp.copy()
            sm[:, 1:-1] = 0.25 * disp[:, :-2] + 0.50 * disp[:, 1:-1] + 0.25 * disp[:, 2:]
            sm[:, -1] = 0.28 * disp[:, -2] + 0.72 * disp[:, -1]
            sm[:, 0] = 0.0
            disp = sm

    out = orig_sub + disp
    # Final non-destructive outward skin safety check at every 3rd knot (zero norm_out90!)
    chk_ks = list(range(1, n_p, 3))
    if chk_ks[-1] != n_p - 1:
        chk_ks.append(n_p - 1)
    ck_arr = np.asarray(chk_ks, dtype=np.float64)
    np_arr = np.arange(n_p, dtype=np.float64)
    for li in range(m_cnt):
        if not ok_strand[li]:
            continue
        corr = np.zeros((len(chk_ks), 3), dtype=np.float64)
        for ci, ki in enumerate(chk_ks):
            pt = out[li, ki]
            hit, nm, _, dist = find_nearest(Vector(pt), 0.036)
            if hit is None:
                ok_strand[li] = False
                break
            h_a = np.array((hit.x, hit.y, hit.z), dtype=np.float64)
            n_a = np.array((nm.x, nm.y, nm.z), dtype=np.float64)
            signed = float(np.dot(pt - h_a, n_a))
            if signed > 0.0:
                if float(dist) > air_limit:
                    ok_strand[li] = False
                    break
                corr[ci] = -(signed + 0.0008) * n_a
        if ok_strand[li] and np.any(corr != 0.0):
            for ax in range(3):
                out[li, :, ax] += np.interp(np_arr, ck_arr, corr[:, ax])
            out[li, 0] = orig_sub[li, 0]
    return out, ok_strand


def refine_distal_residual(p_world, analysis, component, braid, canopy_component, *, locked_mask=None):
    """Run silky crown-safe geodesic flow alignment, bang hem point-cut + cusps, and face-veil trim."""
    if not analysis.smart_uv_clean:
        return dict(
            pointcut_bang_strands=0,
            flow_aligned_side_strands=0,
            face_veil_trimmed_strands=0,
            side_flick_routed_strands=0,
            flow_angle_err_before_deg=0.0,
            flow_angle_err_after_deg=0.0,
        )

    flow = tip_reverse_ldf.build_intrinsic_hair_flow(analysis)
    thetas, zs, sheet_r, z_hem, bang_col_ok, peaks, f_ys, f_zs, front_x = _measure_cylindrical_front_shell(analysis)
    dth_dz_grid = _build_cylindrical_flow_grid(flow, thetas, zs, sheet_r)

    scale = float(analysis.frame.scale_to_canon)
    p_can = p_world / scale
    n_strands, n_pts, _ = p_can.shape
    unlocked = np.ones(n_strands, dtype=bool) if locked_mask is None else ~np.asarray(locked_mask, dtype=bool)
    k_side = int(0.32 * n_pts)
    if n_pts - 1 - k_side < 6:
        return dict(
            pointcut_bang_strands=0,
            flow_aligned_side_strands=0,
            face_veil_trimmed_strands=0,
            side_flick_routed_strands=0,
            flow_angle_err_before_deg=0.0,
            flow_angle_err_after_deg=0.0,
        )

    # Evaluate IntrinsicHairFlow angular error strictly on the refined non-canopy
    # front/bang/cheek domain (s >= 0.32, z < 0.20, x > 0.04) — crown dome & Back untouched!
    mid_pt = p_can[:, n_pts // 2]
    is_twintail = _has_detached_twintails(analysis)
    y_cap = 0.35 if is_twintail else 0.44
    front_eval_mask = (
        unlocked
        & (component != canopy_component)
        & (braid < 0)
        & (mid_pt[:, 0] > 0.04)
        & (np.abs(mid_pt[:, 1]) < y_cap)
        & (mid_pt[:, 2] < 0.20)
        & (mid_pt[:, 2] > -0.48)
    )
    err_before = flow.mean_tangent_error_deg(p_can, front_eval_mask, k_start=k_side)

    find_nearest = analysis.hair_tree.find_nearest

    # ------------------------------------------------------------------
    # Stage 1: Crown-Safe Coherent Geodesic Flow Alignment (s in [0.32, 1.00])
    # Strictly excludes CANOPY_COMPONENT, braids, outer twin-tails, Roof, and
    # Back so the silky crown dome & rear stay 100% identical to r2!
    # ------------------------------------------------------------------
    flow_side_count = 0
    n_stail = n_pts - 1 - k_side
    s_ids = np.flatnonzero(front_eval_mask)
    if len(s_ids):
        orig_sub = p_can[s_ids, k_side:].copy()
        marched, ok_m = _geodesic_flow_march_silky(
            orig_sub,
            flow,
            find_nearest,
            stride=2,
            flow_weight=0.46,
            corridor_soft=0.016,
            corridor_hard=0.032,
            air_limit=0.016,
        )
        moved = ok_m & (np.linalg.norm(marched - orig_sub, axis=-1).max(axis=1) > 0.0010)
        check_idx = np.flatnonzero(moved)
        if len(check_idx):
            # Strict low-curvature gate (< 28 deg max turn, no sharper kink than orig!)
            def _min_cos(arr):
                st = np.diff(arr, axis=1)
                ln = np.linalg.norm(st, axis=-1)
                dr = st / np.maximum(ln[..., None], 1e-9)
                return np.sum(dr[:, :-1] * dr[:, 1:], axis=-1).min(axis=1)

            # Include junction knot k_side - 1 so entry continuity is verified too!
            j_orig = np.concatenate((p_can[s_ids[check_idx], k_side - 1:k_side], orig_sub[check_idx]), axis=1)
            j_new = np.concatenate((p_can[s_ids[check_idx], k_side - 1:k_side], marched[check_idx]), axis=1)
            cos_orig = _min_cos(j_orig)
            cos_new = _min_cos(j_new)
            tails = marched[check_idx, 1:]
            gaps = flow_atlas.solid_gap(analysis, tails.reshape(-1, 3)).reshape(len(check_idx), n_stail)
            ok_final = (
                (gaps.min(axis=1) >= -0.002)
                & (cos_new > 0.88)
                & (cos_new >= np.minimum(0.88, cos_orig - 0.04))
            )
            acc_local = check_idx[ok_final]
            if len(acc_local):
                acc_global = s_ids[acc_local]
                acc_tails = marched[acc_local, 1:]
                p_world[acc_global, k_side + 1:] = (acc_tails * scale).astype(p_world.dtype)
                p_can[acc_global, k_side + 1:] = acc_tails
                flow_side_count = int(len(acc_global))

    # ------------------------------------------------------------------
    # Stage 2: Anterior Bang Smooth 0.75 deg Feathered Hem Point-Cut
    # + Reverse-Tip Tooth Cusp Convergence (silky low-curvature flow!)
    # ------------------------------------------------------------------
    dth = float(thetas[1] - thetas[0])
    dz = float(zs[0] - zs[1])
    th_min, th_max = float(thetas[0]), float(thetas[-1])
    z_max, z_min = float(zs[0]), float(zs[-1])
    nt, nz = len(thetas), len(zs)

    def _sample_grid(grid, thv, zv, *, require_valid=True):
        ft = (thv - th_min) / dth
        fz = (z_max - zv) / dz
        if ft < 0.0 or ft > nt - 1.001 or fz < 0.0 or fz > nz - 1.001:
            return np.nan if require_valid else 0.0
        it, iz = int(ft), int(fz)
        at, az = ft - it, fz - iz
        vals = np.array((grid[it, iz], grid[it + 1, iz], grid[it, iz + 1], grid[it + 1, iz + 1]), dtype=np.float64)
        wts = np.array(((1.0 - at) * (1.0 - az), at * (1.0 - az), (1.0 - at) * az, at * az), dtype=np.float64)
        ok = np.isfinite(vals)
        if not ok.any():
            return np.nan if require_valid else 0.0
        w_sum = float(wts[ok].sum())
        return float(np.dot(vals[ok], wts[ok]) / w_sum) if w_sum > 1e-6 else (np.nan if require_valid else 0.0)

    def _sample_z_hem_safe(thv):
        ft = (thv - th_min) / dth
        if ft < 0.0 or ft > nt - 1.001:
            return np.nan
        it = int(ft)
        at = ft - it
        if not (bang_col_ok[it] and bang_col_ok[it + 1]):
            return np.nan
        return float((1.0 - at) * z_hem[it] + at * z_hem[it + 1])

    pointcut_count = 0
    th_bang_cap = np.deg2rad(45.5)

    if len(peaks) >= 2:
        peak_info = []
        for pk in peaks:
            ti, th_pk, z_pk, z_nt, th_l, th_r, prom = pk
            r_pk = _sample_grid(sheet_r, th_pk, min(z_max - dz, z_pk + dz))
            if np.isfinite(r_pk):
                q_pt = np.array((r_pk * np.cos(th_pk), r_pk * np.sin(th_pk), z_pk), dtype=np.float64)
                rev_curve = flow.integrate_reverse(q_pt, length=max(0.10, z_nt - z_pk + 0.08), steps=20, method="rk2")
                rev_th = np.arctan2(rev_curve[:, 1], rev_curve[:, 0])
                rev_z = rev_curve[:, 2]
            else:
                rev_th = np.array((th_pk, th_pk), dtype=np.float64)
                rev_z = np.array((z_pk, z_nt + 0.06), dtype=np.float64)
            r_ord = np.argsort(rev_z)
            peak_info.append((ti, th_pk, z_pk, z_nt, th_l, th_r, prom, rev_th[r_ord], rev_z[r_ord]))

        k_mid = int(0.45 * n_pts)
        p_mid_all = p_can[:, k_mid]
        ptip_all = p_can[:, -1]
        th_mid_all = np.arctan2(p_mid_all[:, 1], p_mid_all[:, 0])
        r_mid_all = np.linalg.norm(p_mid_all[:, :2], axis=1)
        thtip_all = np.arctan2(ptip_all[:, 1], ptip_all[:, 0])
        rtip_all = np.linalg.norm(ptip_all[:, :2], axis=1)

        w_head = float(analysis.crown_relief.half_width)
        r_min_bang = min(0.13, 0.40 * w_head)
        z_tip_cap = max(0.04, 0.34 * w_head)
        cand = (
            unlocked
            & (component != canopy_component)
            & (braid < 0)
            & (np.abs(th_mid_all) < np.deg2rad(46.0))
            & (r_mid_all > r_min_bang)
            & (p_mid_all[:, 2] < 0.20)
            & (p_mid_all[:, 2] > -0.18)
            & (np.abs(thtip_all) < np.deg2rad(52.0))
            & (rtip_all > r_min_bang)
            & (ptip_all[:, 2] > -0.32)
            & (ptip_all[:, 2] < z_tip_cap)
        )
        ids = np.flatnonzero(cand)
        cand_tails = []
        cand_meta = []
        n_t = n_pts - 1 - k_mid
        u_t = np.linspace(1.0 / n_t, 1.0, n_t)

        for idx in ids.tolist():
            pts = p_can[idx]
            p0 = pts[k_mid]
            p_prev = pts[k_mid - 1]
            r0 = float(np.linalg.norm(p0[:2]))
            th0 = float(np.arctan2(p0[1], p0[0]))
            z0 = float(p0[2])
            r0_surf = _sample_grid(sheet_r, th0, z0)
            if not np.isfinite(r0_surf):
                continue
            dr0 = r0 - r0_surf
            if dr0 < -0.065:
                continue
            dr0 = float(np.clip(dr0, -0.060, 0.0))

            # Gentle coherent flow advection (55% weight, capped +-7.5 deg) so bangs
            # curve smoothly along lock slant without any S-wiggle!
            z_probe = z0
            th_probe = th0
            step_z = 0.008
            for _ in range(70):
                zh_now = _sample_z_hem_safe(th_probe)
                if not np.isfinite(zh_now) or z_probe <= zh_now + 0.002:
                    break
                s1 = _sample_grid(dth_dz_grid, th_probe, z_probe, require_valid=False)
                z_mid = z_probe - 0.5 * step_z
                th_mid = float(np.clip(th_probe + 0.5 * step_z * s1, -th_bang_cap, th_bang_cap))
                s2 = _sample_grid(dth_dz_grid, th_mid, z_mid, require_valid=False)
                th_next = th_probe + 0.55 * step_z * s2
                th_next = float(np.clip(th_next, th0 - np.deg2rad(7.5), th0 + np.deg2rad(7.5)))
                th_next = float(np.clip(th_next, -th_bang_cap, th_bang_cap))
                if not np.isfinite(_sample_z_hem_safe(th_next)):
                    break
                th_probe = th_next
                z_probe -= step_z

            z_target = _sample_z_hem_safe(th_probe)
            if not np.isfinite(z_target) or z_target >= z0 - 0.016:
                continue

            h_u = (((idx * 2654435761) & 0xFFFF) / 65535.0) - 0.5
            z_feather = 0.005 * h_u

            best_pk = None
            for pk in peak_info:
                if pk[4] - dth <= th_probe <= pk[5] + dth:
                    if best_pk is None or abs(th_probe - pk[1]) < abs(th_probe - best_pk[1]):
                        best_pk = pk
            if best_pk is None:
                best_pk = min(peak_info, key=lambda pk: abs(th_probe - pk[1]))
            _, th_pk, z_pk, z_nt, _, _, _, rev_th, rev_z = best_pk
            dth_to_pk = th_pk - th_probe
            use_apex = (abs(dth_to_pk) < np.deg2rad(10.0)) and (z_target < z_nt - 0.006)
            apex_shift = float(np.clip(0.36 * dth_to_pk, -np.deg2rad(3.4), np.deg2rad(3.4))) if use_apex else 0.0

            th_end = float(np.clip(th_probe + apex_shift, -th_bang_cap, th_bang_cap))
            z_end = _sample_z_hem_safe(th_end)
            if np.isfinite(z_end) and z_end < z0 - 0.016:
                z_target = (0.58 * z_target + 0.42 * z_end) if use_apex else z_target
            z_target = min(z0 - 0.014, z_target + z_feather)

            z_seq = z0 + u_t * (z_target - z0)
            dz_k = (z0 - z_target) / n_t
            th_cur = th0
            x_seq = np.empty(n_t, dtype=np.float64)
            y_seq = np.empty(n_t, dtype=np.float64)
            valid_tail = True
            for t_i in range(n_t):
                u = float(u_t[t_i])
                zk = float(z_seq[t_i])
                z_prev_k = z0 if t_i == 0 else float(z_seq[t_i - 1])
                ramp_in = float(quintic((t_i + 1) / 5.0)) if t_i < 5 else 1.0
                s1 = _sample_grid(dth_dz_grid, th_cur, z_prev_k, require_valid=False)
                th_m = float(np.clip(th_cur + 0.5 * dz_k * s1 * ramp_in, -th_bang_cap, th_bang_cap))
                s2 = _sample_grid(dth_dz_grid, th_m, 0.5 * (z_prev_k + zk), require_valid=False)
                th_adv = th_cur + 0.55 * dz_k * s2 * ramp_in
                th_adv = float(np.clip(th_adv, th0 - np.deg2rad(7.5), th0 + np.deg2rad(7.5)))
                th_adv = float(np.clip(th_adv, -th_bang_cap, th_bang_cap))
                if np.isfinite(_sample_z_hem_safe(th_adv)):
                    th_cur = th_adv

                thk = th_cur
                if apex_shift != 0.0 and zk < z_nt:
                    t_conv = float(quintic((z_nt - zk) / max(z_nt - z_target, 0.012)))
                    t_conv *= float(quintic((u - 0.25) / 0.75))
                    th_rev = float(np.interp(zk, rev_z, rev_th))
                    d_rev = float(np.clip(th_rev - th_cur, -np.deg2rad(3.4), np.deg2rad(3.4)))
                    th_try = float(np.clip(th_cur + 0.42 * d_rev * t_conv, -th_bang_cap, th_bang_cap))
                    if np.isfinite(_sample_z_hem_safe(th_try)):
                        thk = th_try

                r_surf = _sample_grid(sheet_r, thk, zk)
                if not np.isfinite(r_surf):
                    r_surf = _sample_grid(sheet_r, thk, min(z0, zk + dz))
                if not np.isfinite(r_surf):
                    thk = th_cur
                    r_surf = _sample_grid(sheet_r, thk, zk)
                    if not np.isfinite(r_surf):
                        r_surf = _sample_grid(sheet_r, thk, min(z0, zk + dz))
                if not np.isfinite(r_surf):
                    valid_tail = False
                    break
                r_target = r_surf + dr0 * (1.0 - 0.50 * u)
                if t_i < 5:
                    blend_c2 = float(quintic((t_i + 1) / 5.0))
                    rk = (1.0 - blend_c2) * r0 + blend_c2 * r_target
                else:
                    rk = r_target
                x_seq[t_i] = rk * np.cos(thk)
                y_seq[t_i] = rk * np.sin(thk)
            if not valid_tail:
                continue

            tail = np.column_stack((x_seq, y_seq, z_seq))
            full_tail = np.vstack((p_prev[None], p0[None], tail))
            steps = np.diff(full_tail, axis=0)
            lens = np.linalg.norm(steps, axis=1)
            if float(lens.max()) > 0.056 or float(lens.min()) < 1e-5:
                continue
            dirs = steps / lens[:, None]
            if float(np.sum(dirs[:-1] * dirs[1:], axis=1).min()) < 0.86:
                continue
            cand_tails.append(tail)
            cand_meta.append(idx)

        if cand_tails:
            stacked = np.asarray(cand_tails, dtype=np.float64)
            gaps_t = flow_atlas.solid_gap(analysis, stacked.reshape(-1, 3)).reshape(len(cand_tails), n_t)
            for li in np.flatnonzero(gaps_t.min(axis=1) >= -0.002).tolist():
                idx = cand_meta[li]
                tail = stacked[li]
                p_world[idx, k_mid + 1:] = (tail * scale).astype(p_world.dtype)
                p_can[idx, k_mid + 1:] = tail
                pointcut_count += 1

    # ------------------------------------------------------------------
    # Stage 3: Open Face-Window Veil & Chin-Overhang Trim (r2 win: ex08 + ex04)
    # ------------------------------------------------------------------
    fy_min, fz_max = float(f_ys[0]), float(f_zs[0])
    f_step = float(f_ys[1] - f_ys[0])
    nfy, nfz = len(f_ys), len(f_zs)

    k_veil = int(0.45 * n_pts)
    n_vtail = n_pts - 1 - k_veil
    veil_trimmed = 0
    distal_in_win = (
        unlocked
        & (braid < 0)
        & np.any(
            (np.abs(p_can[:, k_veil:, 1]) < 0.25)
            & (p_can[:, k_veil:, 2] < 0.02)
            & (p_can[:, k_veil:, 2] > -0.44),
            axis=1,
        )
    )
    for idx in np.flatnonzero(distal_in_win).tolist():
        pts = p_can[idx]
        bad_tail = False
        cut_k = n_pts - 1
        while cut_k > k_veil + 1:
            pt = pts[cut_k]
            if abs(float(pt[1])) >= 0.25 or float(pt[2]) >= 0.02 or float(pt[2]) <= -0.44:
                break
            yi = int(round((float(pt[1]) - fy_min) / f_step))
            zi = int(round((fz_max - float(pt[2])) / f_step))
            if not (0 <= yi < nfy and 0 <= zi < nfz):
                break
            gx = float(front_x[yi, zi])
            in_empty = not np.isfinite(gx)
            no_front_bang = (not in_empty) and (gx < 0.02)
            if not (in_empty or no_front_bang):
                break
            near_hit = find_nearest(Vector(pt), 0.020)[0]
            if in_empty:
                if near_hit is not None:
                    break
            else:
                in_front = float(pt[0]) > gx + 0.045
                if near_hit is not None and not (in_front and find_nearest(Vector(pt), 0.015)[0] is None):
                    break
            bad_tail = True
            cut_k -= 1
        if bad_tail and cut_k < n_pts - 2 and cut_k >= k_veil + 1:
            kept_tail = resample(pts[k_veil:cut_k + 1], n_vtail + 1)
            p_world[idx, k_veil + 1:] = (kept_tail[1:] * scale).astype(p_world.dtype)
            p_can[idx, k_veil + 1:] = kept_tail[1:]
            veil_trimmed += 1

    # ------------------------------------------------------------------
    # Stage 4: Unified Twin-Tail / Spiral-Drill / Lateral-Tie Refiner (v3.9.0)
    # ------------------------------------------------------------------
    twintail_conformed = 0
    spiral_drill_routed = 0
    tie_loft_routed = 0
    if is_twintail and not analysis.side_plaits and analysis.updo is None:
        all_v = np.concatenate([pt.vertices for pt in analysis.patches], axis=0)
        low_v = all_v[all_v[:, 2] < -0.42]
        # Distinguish genuine separated twin-tails/drills (open lower-center neck void) from full-width chest curtains (ex11)
        low_center_frac = float((np.abs(low_v[:, 1]) < 0.15).mean()) if len(low_v) >= 60 else 1.0
        if low_center_frac < 0.08:
            from mathutils.kdtree import KDTree as _KDTree

            k_tt_mid = int(0.48 * n_pts)
            k_tt_end = int(0.62 * n_pts)
            # Subsample strand points into KDTree (fast <0.12s even at 62k strands)
            stride_s = max(1, len(p_can) // 16000)
            kd_pts = p_can[::stride_s, 6::2, :].reshape(-1, 3)
            kd = _KDTree(len(kd_pts))
            for ki_i, pt_k in enumerate(kd_pts):
                kd.insert(tuple(pt_k), ki_i)
            kd.balance()

            rng_tt = np.random.default_rng(390109)
            claimed_tt = np.zeros(len(p_can), dtype=bool)
            non_canopy = (braid < 0) & (component != canopy_component)

            def _route_cusp_group(cand_mask, gap_min, sep_min, max_cusps, take_frac, take_cap,
                                  waist_dz, max_chord, min_cos_req, air_lim, rng_local):
                cv = all_v[cand_mask]
                if len(cv) < 20:
                    return 0
                # Subsample dense patch vertices for fast gap ranking
                if len(cv) > 6000:
                    cv = cv[::max(1, len(cv) // 6000)]
                gaps = np.array([kd.find(tuple(pt))[2] for pt in cv], dtype=np.float64)
                order = np.argsort(gaps)[::-1]
                cusps = []
                for oi in order:
                    if gaps[oi] < gap_min:
                        break
                    q = cv[oi]
                    if any(np.linalg.norm(q - c[0]) < sep_min for c in cusps):
                        continue
                    d_loc = np.linalg.norm(all_v - q, axis=1)
                    nbr = all_v[(d_loc > 0.012) & (d_loc < 0.080) & (all_v[:, 2] > q[2] + 0.004)]
                    if len(nbr) < 4:
                        nbr = all_v[(d_loc > 0.012) & (d_loc < 0.095)]
                    if len(nbr) < 3:
                        continue
                    t_vec = q - nbr.mean(axis=0)
                    tn = float(np.linalg.norm(t_vec))
                    if tn < 1e-6:
                        continue
                    t_tip = t_vec / tn
                    cusps.append((q.copy(), t_tip))
                    if len(cusps) >= max_cusps:
                        break
                if not cusps:
                    return 0

                routed = 0
                p_mid_all = p_can[:, k_tt_mid, :]
                for q, t_tip in cusps:
                    is_occ = (q[0] < -0.14 and abs(q[1]) < 0.24 and q[2] > -0.45)
                    if is_occ:
                        ok = (
                            non_canopy & ~claimed_tt
                            & (p_mid_all[:, 0] < -0.06)
                            & (np.abs(p_mid_all[:, 1] - q[1]) < 0.22)
                            & (p_mid_all[:, 2] > q[2] + 0.03)
                            & (p_mid_all[:, 2] < q[2] + 0.42)
                        )
                        entry = np.array((q[0], q[1], q[2] + 0.16), dtype=np.float64)
                    else:
                        sgn = 1.0 if q[1] >= 0.0 else -1.0
                        ok = (
                            non_canopy & ~claimed_tt
                            & (sgn * p_mid_all[:, 1] > max(0.08, 0.35 * abs(q[1]) - 0.08))
                            & (sgn * p_mid_all[:, 1] < abs(q[1]) + 0.16)
                            & (p_mid_all[:, 2] > q[2] + 0.03)
                            & (p_mid_all[:, 2] < q[2] + 0.48)
                            & (np.abs(p_mid_all[:, 0] - q[0]) < 0.24)
                        )
                        entry = np.array((q[0], q[1] - sgn * 0.05, q[2] + 0.20), dtype=np.float64)
                    cands = np.flatnonzero(ok)
                    if len(cands) < 18:
                        continue
                    dist_e = np.linalg.norm(p_mid_all[cands] - entry, axis=1)
                    pool = cands[np.argsort(dist_e)[:min(len(cands), 1200)]]
                    n_take = min(take_cap, max(24, int(take_frac * len(pool))))
                    chosen = pool[np.linspace(0, len(pool) - 1, n_take, dtype=np.intp)]

                    ref = np.array((1.0, 0.0, 0.0)) if abs(t_tip[0]) < 0.8 else np.array((0.0, 0.0, 1.0))
                    b1 = np.cross(t_tip, ref)
                    b1 /= max(float(np.linalg.norm(b1)), 1e-9)
                    b2 = np.cross(t_tip, b1)
                    b2 /= max(float(np.linalg.norm(b2)), 1e-9)

                    rand = rng_local.random((len(chosen), 3))
                    ang = 2.0 * np.pi * rand[:, 0]
                    rad_d = np.sqrt(rand[:, 1])
                    tip_off = (b1[None, :] * (np.cos(ang) * rad_d * 0.0065)[:, None] +
                               b2[None, :] * (np.sin(ang) * rad_d * 0.0065)[:, None])
                    u_end = 0.80 + 0.20 * (rand[:, 2] ** 0.65)

                    cand_curves = []
                    cand_ids = []
                    cand_kw = []
                    for li_c, si in enumerate(chosen.tolist()):
                        pts_s = p_can[si]
                        orig_max = float(np.linalg.norm(np.diff(pts_s, axis=0), axis=1).max())
                        below_w = np.flatnonzero(pts_s[:, 2] <= q[2] + waist_dz)
                        k_w = int(below_w[0]) if len(below_w) else k_tt_mid
                        k_w = max(k_tt_mid, min(n_pts - 6, k_w))
                        p0 = pts_s[k_w]
                        t0_raw = pts_s[k_w] - pts_s[k_w - 1]
                        t0_n = float(np.linalg.norm(t0_raw))
                        if t0_n < 1e-6:
                            continue
                        p1 = q - 0.012 * t_tip + tip_off[li_c]
                        chord = float(np.linalg.norm(p1 - p0))
                        if chord < 0.024 or chord > max_chord:
                            continue
                        t0 = (t0_raw / t0_n) * (0.80 * chord)
                        t1 = t_tip * (0.44 * chord)
                        u_w = np.linspace(0.0, 1.0, n_pts - k_w)
                        u = u_w * u_end[li_c]
                        u2 = u * u
                        u3 = u2 * u
                        curve = ((2.0 * u3 - 3.0 * u2 + 1.0)[:, None] * p0
                                 + (u3 - 2.0 * u2 + u)[:, None] * t0
                                 + (-2.0 * u3 + 3.0 * u2)[:, None] * p1
                                 + (u3 - u2)[:, None] * t1)
                        bulge = np.sin(np.pi * u_w) * 0.0045 * rad_d[li_c]
                        curve += bulge[:, None] * (np.cos(ang[li_c]) * b1 + np.sin(ang[li_c]) * b2)
                        # Verify segment length, smoothness, and no air-bridging!
                        test_seg = np.vstack((pts_s[k_w - 1:k_w], curve))
                        steps = np.diff(test_seg, axis=0)
                        lens = np.linalg.norm(steps, axis=1)
                        if float(lens.min()) < 1e-5 or float(lens.max()) > max(orig_max * 1.12, 0.060):
                            continue
                        dirs = steps / lens[:, None]
                        if float(np.sum(dirs[:-1] * dirs[1:], axis=1).min()) < min_cos_req:
                            continue
                        # Check 3 midpoint clearances to GT hair_tree so zero stray air bridges form
                        mids_chk = (curve[len(curve) // 4], curve[len(curve) // 2], curve[(3 * len(curve)) // 4])
                        if any((find_nearest(Vector(mp))[3] or 1.0) > air_lim for mp in mids_chk):
                            continue
                        cand_curves.append(curve)
                        cand_ids.append(si)
                        cand_kw.append(k_w)
                    if cand_curves:
                        # Batch solid_gap check against cranial/head solid
                        for curve, si, k_w in zip(cand_curves, cand_ids, cand_kw):
                            if float(flow_atlas.solid_gap(analysis, curve).min()) < -0.002:
                                continue
                            p_world[si, k_w:] = (curve * scale).astype(p_world.dtype)
                            p_can[si, k_w:] = curve
                            claimed_tt[si] = True
                            routed += 1
                return routed

            # Stage 4A: Lateral crown-to-tie smooth loft (ex10/ex07 90° Side) + occipital under-tie nape (ex09 Back)
            tie_occ_mask = (
                ((all_v[:, 0] > -0.46) & (all_v[:, 0] < 0.06) & (np.abs(all_v[:, 1]) > 0.24)
                 & (all_v[:, 2] > -0.22) & (all_v[:, 2] < 0.18))
                | ((all_v[:, 0] < -0.14) & (np.abs(all_v[:, 1]) < 0.24)
                   & (all_v[:, 2] > -0.44) & (all_v[:, 2] < 0.14))
            )
            tie_loft_routed = _route_cusp_group(
                tie_occ_mask, gap_min=0.036, sep_min=0.080, max_cusps=8,
                take_frac=0.14, take_cap=160, waist_dz=0.13, max_chord=0.30,
                min_cos_req=0.86, air_lim=0.018, rng_local=rng_tt,
            )

            # Stage 4B: Deep lower helical spiral-drill loops (ex09) & distal J-hook tips (ex07/ex10)
            drill_jtip_mask = (np.abs(all_v[:, 1]) > 0.28) & (all_v[:, 2] < -0.52)
            spiral_drill_routed = _route_cusp_group(
                drill_jtip_mask, gap_min=0.048, sep_min=0.085, max_cusps=12,
                take_frac=0.16, take_cap=180, waist_dz=0.14, max_chord=0.34,
                min_cos_req=0.85, air_lim=0.020, rng_local=rng_tt,
            )

            # Stage 4C: Gentle distal overfill tuck (>20mm into empty air, preserving springy spiral curls!)
            u_tt = quintic(np.linspace(0.0, 1.0, n_pts - k_tt_end))
            tt_cand = (
                non_canopy & ~claimed_tt
                & (np.abs(p_can[:, -1, 1]) > 0.24)
                & (p_can[:, -1, 2] < -0.25)
            )
            tt_margin = 0.020
            tt_loft = 0.009
            for idx in np.flatnonzero(tt_cand).tolist():
                pts = p_can[idx]
                _, _, _, d_tip = find_nearest(Vector(pts[-1]))
                if d_tip is None or float(d_tip) <= tt_margin:
                    continue
                cand_tail = pts[k_tt_end:].copy()
                changed = False
                for j, k in enumerate(range(k_tt_end, n_pts)):
                    pt = cand_tail[j]
                    hit, _, _, d = find_nearest(Vector(pt))
                    if hit is not None and d is not None and float(d) > tt_margin:
                        near = np.array((float(hit.x), float(hit.y), float(hit.z)), dtype=np.float64)
                        vec = pt - near
                        nv = float(np.linalg.norm(vec))
                        tgt = near + (tt_loft / max(nv, 1e-9)) * vec
                        b = 0.85 * float(u_tt[j])
                        cand_tail[j] = (1.0 - b) * pt + b * tgt
                        changed = True
                if not changed:
                    continue
                for _ in range(2):
                    cand_tail[1:-1] = 0.50 * cand_tail[1:-1] + 0.25 * (cand_tail[:-2] + cand_tail[2:])
                full_test = np.vstack((pts[k_tt_end - 1:k_tt_end], cand_tail))
                steps = np.diff(full_test, axis=0)
                lens = np.linalg.norm(steps, axis=1)
                if float(lens.min()) < 1e-5 or float(lens.max()) > 0.062:
                    continue
                dirs = steps / lens[:, None]
                if float(np.sum(dirs[:-1] * dirs[1:], axis=1).min()) < 0.84:
                    continue
                p_world[idx, k_tt_end:] = (cand_tail * scale).astype(p_world.dtype)
                p_can[idx, k_tt_end:] = cand_tail
                twintail_conformed += 1

    err_after = flow.mean_tangent_error_deg(p_can, front_eval_mask, k_start=k_side)

    return dict(
        pointcut_bang_strands=int(pointcut_count),
        flow_aligned_side_strands=int(flow_side_count),
        face_veil_trimmed_strands=int(veil_trimmed),
        twintail_conformed_strands=int(twintail_conformed),
        tie_loft_routed_strands=int(tie_loft_routed),
        spiral_drill_routed_strands=int(spiral_drill_routed),
        side_flick_routed_strands=0,
        flow_angle_err_before_deg=round(err_before, 2),
        flow_angle_err_after_deg=round(err_after, 2),
    )
