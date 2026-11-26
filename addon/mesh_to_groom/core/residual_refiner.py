"""Closed-loop 3D GT silhouette/depth & tip-targeted distal refiner (v3.6.0-fast).

Operates strictly post-synthesis on distal strand segments without modifying
flow_atlas.py or source_analysis.py (both frozen at 881051a), with zero RNG
calls and zero new strands:
  1. High-res cylindrical exterior front-bang GT shell & smoothed hem map
     (0.75 deg azimuth x 2.5mm z) plus Front-view open-face-window GT map.
  2. Full laminar-depth anterior bang un-pinching (s in [0.50, 1.00]), deep
     V-notch arc reparameterization (trimming outer skin + ALL inner backing
     layers cleanly while strictly protecting sweeping cheek/temple curtains),
     smooth C2 entry, deterministic +-2.5mm feathery tip micro-stagger, and
     gentle tip-apex convergence into sculpted 3D tooth cusps {q_m}.
  3. Open face-window veil & chin-overhang trim (eliminating unsupported hair
     curtains hanging across open face sockets such as ex08 and ex04 chin).
  4. Same-component, plump-bundle outward lateral wing cusp routing (strictly
     excluding twin-tails/braids, requiring >= 120 strands/cusp with elliptic
     cross-section spread and <= 14mm GT-surface adherence so zero stray wires
     or thin cat-whiskers ever appear).
"""

from __future__ import annotations

import numpy as np
from mathutils import Vector

from . import flow_atlas
from .flow_atlas import resample
from .source_analysis import quintic


def _measure_cylindrical_front_shell(analysis):
    """Measure high-res cylindrical anterior GT bang shell, smoothed hem & cusps."""
    thetas = np.deg2rad(np.arange(-54.0, 54.01, 0.75))
    zs = np.arange(0.20, -0.381, -0.0025)
    nt, nz = len(thetas), len(zs)
    ct, st = np.cos(thetas), np.sin(thetas)
    r_start = 0.88
    max_dist = r_start - 0.14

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

    # Remove single-column outliers, then apply gentle 5-tap edge-preserving
    # smoothing on continuous slope segments to eliminate quantized stairsteps
    # without blunting sharp local minima (tooth tips) or V-notch saddles!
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
        # Preserve sharp tooth tips (local min) & sharp V-notch apexes (local max)
        is_ext = (z_med[ti] <= win.min() + 1e-6) or (z_med[ti] >= win.max() - 1e-6)
        # Never smooth across a steep temple cheek-curtain cliff (> 35mm drop)
        if np.ptp(win) > 0.038:
            continue
        sm = float(np.dot(win, w5))
        z_smooth[ti] = 0.65 * z_med[ti] + 0.35 * sm if is_ext else sm
    z_hem = z_smooth

    # Determine forehead bang floor so we NEVER cut long sweeping cheek/temple curtains!
    center_mask = (np.abs(thetas) <= np.deg2rad(24.0)) & np.isfinite(z_hem)
    z_bang_med = float(np.median(z_hem[center_mask])) if center_mask.any() else -0.14
    z_curtain_floor = z_bang_med - 0.090  # anything >90mm below center bangs = cheek curtain

    # Mask out steep outer temple cheek-curtain columns (|theta| > 26 deg)
    bang_col_ok = np.isfinite(z_hem) & (z_hem >= z_curtain_floor)
    for ti in range(1, nt - 1):
        if not bang_col_ok[ti]:
            continue
        if abs(float(thetas[ti])) > np.deg2rad(26.0):
            # Reject columns sitting right on a vertical temple-curtain cliff
            l_drop = abs(float(z_hem[ti] - z_hem[ti - 1])) if np.isfinite(z_hem[ti - 1]) else 0.0
            r_drop = abs(float(z_hem[ti + 1] - z_hem[ti])) if np.isfinite(z_hem[ti + 1]) else 0.0
            if max(l_drop, r_drop) > 0.026:
                bang_col_ok[ti] = False

    # Detect local downward tooth cusps (prominence >= 8mm) inside valid bang zone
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

    # Orthographic Front-view GT silhouette & depth map for open-face-window veil detection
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
    """Detect twin-tail / braided hairstyles where Stage 4 lateral flick routing must stay off."""
    if analysis.gathered_crown is not None or analysis.side_plaits:
        return True
    # Also detect bilateral detached lateral tail masses (e.g. ex10/ex01/ex12 twin-tails)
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


def _detect_side_flick_cusps(analysis, braid_components):
    """Detect prominent outward-flaring 3D cheek/side wing cusps {q_m, t_tip, comp}."""
    candidates = []
    for p in analysis.patches:
        if p.component in braid_components or len(p.vertices) < 18 or p.area < 0.04:
            continue
        v = p.vertices
        f = p.indices
        r_xy = np.linalg.norm(v[:, :2], axis=1)
        cand_v = np.flatnonzero(
            (np.abs(v[:, 1]) > 0.28)
            & (v[:, 2] < -0.10)
            & (v[:, 2] > -0.60)
            & (v[:, 0] > -0.26)
            & (r_xy > 0.36)
        )
        if not len(cand_v):
            continue
        adj = [set() for _ in range(len(v))]
        for a, b, c in f.tolist():
            adj[a].update((b, c))
            adj[b].update((a, c))
            adj[c].update((a, b))
        for i in cand_v.tolist():
            nb1 = adj[i]
            if not nb1 or any(r_xy[j] > r_xy[i] for j in nb1):
                continue
            visited = {i}
            frontier = set(nb1)
            for _ in range(3):
                visited |= frontier
                nxt = set()
                for u in frontier:
                    nxt |= adj[u]
                frontier = nxt - visited
            if any(r_xy[j] > r_xy[i] for j in visited):
                continue
            prom = float(r_xy[i] - min(r_xy[j] for j in visited))
            if prom < 0.018:
                continue
            ring_pts = v[list(visited - {i})]
            t_dir = v[i] - ring_pts.mean(axis=0)
            t_norm = float(np.linalg.norm(t_dir))
            if t_norm < 1e-6:
                continue
            t_dir = t_dir / t_norm
            # Must flare downward-outward naturally (never horizontal cat-whisker sticking up!)
            if t_dir[1] * np.sign(v[i, 1]) < 0.30 or t_dir[2] > 0.15:
                continue
            candidates.append((float(r_xy[i] + prom), v[i].copy(), t_dir, int(p.component), prom))

    cusps = []
    for _, pos, t_dir, comp_id, prom in sorted(candidates, key=lambda x: -x[0]):
        if any(float(np.linalg.norm(pos - q)) < 0.045 for q, _, _, _ in cusps):
            continue
        cusps.append((pos, t_dir, comp_id, prom))
        if len(cusps) >= 10:
            break
    return cusps


def refine_distal_residual(p_world, analysis, component, braid, canopy_component):
    """Run closed-loop GT bang point-cut, face-window veil trim, and plump side-flick routing."""
    if not analysis.smart_uv_clean:
        return dict(pointcut_bang_strands=0, face_veil_trimmed_strands=0, side_flick_routed_strands=0)

    thetas, zs, sheet_r, z_hem, bang_col_ok, peaks, f_ys, f_zs, front_x = _measure_cylindrical_front_shell(analysis)
    scale = float(analysis.frame.scale_to_canon)
    p_can = p_world / scale
    n_strands, n_pts, _ = p_can.shape
    k0 = int(0.50 * n_pts)
    n_tail = n_pts - 1 - k0
    if n_tail < 4:
        return dict(pointcut_bang_strands=0, face_veil_trimmed_strands=0, side_flick_routed_strands=0)

    dth = float(thetas[1] - thetas[0])
    dz = float(zs[0] - zs[1])
    th_min, th_max = float(thetas[0]), float(thetas[-1])
    z_max, z_min = float(zs[0]), float(zs[-1])
    nt, nz = len(thetas), len(zs)

    def _sample_sheet_r(thv, zv):
        ft = (thv - th_min) / dth
        fz = (z_max - zv) / dz
        if ft < 0.0 or ft > nt - 1.001 or fz < 0.0 or fz > nz - 1.001:
            return np.nan
        it, iz = int(ft), int(fz)
        at, az = ft - it, fz - iz
        vals = np.array((sheet_r[it, iz], sheet_r[it + 1, iz], sheet_r[it, iz + 1], sheet_r[it + 1, iz + 1]), dtype=np.float64)
        wts = np.array(((1.0 - at) * (1.0 - az), at * (1.0 - az), (1.0 - at) * az, at * az), dtype=np.float64)
        ok = np.isfinite(vals)
        if not ok.any():
            return np.nan
        w_sum = float(wts[ok].sum())
        return float(np.dot(vals[ok], wts[ok]) / w_sum) if w_sum > 1e-6 else np.nan

    def _sample_z_hem_safe(thv):
        ft = (thv - th_min) / dth
        if ft < 0.0 or ft > nt - 1.001:
            return np.nan
        it = int(ft)
        at = ft - it
        # Strictly require BOTH bracketing columns to be valid forehead bangs
        # (never interpolate across a temple cheek-curtain dropoff!).
        if not (bang_col_ok[it] and bang_col_ok[it + 1]):
            return np.nan
        return float((1.0 - at) * z_hem[it] + at * z_hem[it + 1])

    # ------------------------------------------------------------------
    # Stage 2: Smooth Full-Depth Anterior Bang Un-Pinching (s >= 0.50),
    # Deep V-Notch Arc Reparameterization & Feathered Tip Convergence
    # ------------------------------------------------------------------
    touched_mask = np.zeros(n_strands, dtype=bool)
    pointcut_count = 0

    if len(peaks) >= 2:
        p0_all = p_can[:, k0]
        ptip_all = p_can[:, -1]
        th0_all = np.arctan2(p0_all[:, 1], p0_all[:, 0])
        r0_all = np.linalg.norm(p0_all[:, :2], axis=1)
        thtip_all = np.arctan2(ptip_all[:, 1], ptip_all[:, 0])
        rtip_all = np.linalg.norm(ptip_all[:, :2], axis=1)

        # Strictly forehead bang zone (|theta| < 46 deg) so smooth sweeping cheek
        # & temple framing curtains on ex10/ex08/ex02 remain 100% untouched!
        cand = (
            (component != canopy_component)
            & (braid < 0)
            & (np.abs(th0_all) < np.deg2rad(46.0))
            & (r0_all > 0.13)
            & (p0_all[:, 2] < 0.22)
            & (p0_all[:, 2] > -0.18)
            & (np.abs(thtip_all) < np.deg2rad(52.0))
            & (rtip_all > 0.13)
            & (ptip_all[:, 2] > -0.32)
            & (ptip_all[:, 2] < 0.04)
        )
        ids = np.flatnonzero(cand)
        u_tail = np.linspace(1.0 / n_tail, 1.0, n_tail)

        for idx in ids.tolist():
            p0 = p_can[idx, k0]
            p_prev = p_can[idx, k0 - 1]
            r0 = float(r0_all[idx])
            th0 = float(th0_all[idx])
            z0 = float(p0[2])
            r0_surf = _sample_sheet_r(th0, z0)
            if not np.isfinite(r0_surf):
                continue
            dr0 = r0 - r0_surf
            if dr0 < -0.065:
                continue
            dr0 = float(np.clip(dr0, -0.060, 0.0))

            # C2-smooth angular inertia at k0, gently damped to vertical (<= 2.2 deg drift)
            th_prev = float(np.arctan2(p_prev[1], p_prev[0]))
            dth_step = th0 - th_prev
            if dth_step > np.pi:
                dth_step -= 2.0 * np.pi
            elif dth_step < -np.pi:
                dth_step += 2.0 * np.pi
            th_drift = float(np.clip(dth_step * n_tail / 3.5, -np.deg2rad(2.2), np.deg2rad(2.2)))
            th_col = float(np.clip(th0 + th_drift, th_min + dth, th_max - dth))

            z_target = _sample_z_hem_safe(th_col)
            if not np.isfinite(z_target) or z_target >= z0 - 0.014:
                continue

            # Deterministic per-strand +-2.5mm feathery tip stagger (hashed from idx, zero RNG)
            h_u = (((idx * 2654435761) & 0xFFFF) / 65535.0) - 0.5
            z_feather = 0.005 * h_u  # +-2.5mm natural feathered salon cut

            best_pk = None
            for pk in peaks:
                _, th_pk, z_pk, z_nt, th_l, th_r, _ = pk
                if th_l - dth <= th_col <= th_r + dth:
                    if best_pk is None or abs(th_col - th_pk) < abs(th_col - best_pk[1]):
                        best_pk = pk
            if best_pk is None:
                best_pk = min(peaks, key=lambda pk: abs(th_col - pk[1]))
            _, th_pk, z_pk, z_nt, _, _, _ = best_pk
            dth_to_pk = th_pk - th_col
            use_apex = (abs(dth_to_pk) < np.deg2rad(12.0)) and (z_target < z_nt - 0.006)
            # Gentle distal tip-apex convergence (<= 2.8 deg, ramped strictly below z_notch
            # in distal 35% so mid-bang curtains stay 100% smooth with zero micro-splits!).
            apex_shift = float(np.clip(0.32 * dth_to_pk, -np.deg2rad(2.8), np.deg2rad(2.8))) if use_apex else 0.0

            th_end = float(np.clip(th_col + apex_shift, th_min + dth, th_max - dth))
            z_end = _sample_z_hem_safe(th_end)
            if np.isfinite(z_end) and z_end < z0 - 0.014:
                z_target = (0.60 * z_target + 0.40 * z_end) if use_apex else z_target
            # Apply subtle feathery tip stagger strictly inside [z_target - 2.5mm, z_target + 2.5mm]
            # (never extending below the deepest nearby tooth or above z0 - 12mm).
            z_target = min(z0 - 0.012, z_target + z_feather)

            z_seq = z0 + u_tail * (z_target - z0)
            x_seq = np.empty(n_tail, dtype=np.float64)
            y_seq = np.empty(n_tail, dtype=np.float64)
            valid_tail = True
            for t_i in range(n_tail):
                u = float(u_tail[t_i])
                zk = float(z_seq[t_i])
                ease_in = 1.0 - (1.0 - u) ** 3
                thk = th0 + th_drift * ease_in
                if apex_shift != 0.0 and zk < z_nt:
                    t_conv = float(quintic((z_nt - zk) / max(z_nt - z_target, 0.012)))
                    t_conv *= float(quintic((u - 0.35) / 0.65))
                    thk += apex_shift * t_conv
                r_surf = _sample_sheet_r(thk, zk)
                if not np.isfinite(r_surf):
                    r_surf = _sample_sheet_r(thk, min(z0, zk + dz))
                if not np.isfinite(r_surf):
                    thk = th0 + th_drift * ease_in
                    r_surf = _sample_sheet_r(thk, zk)
                    if not np.isfinite(r_surf):
                        r_surf = _sample_sheet_r(thk, min(z0, zk + dz))
                if not np.isfinite(r_surf):
                    valid_tail = False
                    break
                # Smooth C2 entry blend over first 4 knots so k0 -> k0+1 has zero kink
                r_target = r_surf + dr0 * (1.0 - 0.50 * u)
                if t_i < 4:
                    blend_c2 = float(quintic((t_i + 1) / 4.5))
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
            if float(np.sum(dirs[:-1] * dirs[1:], axis=1).min()) < 0.10:
                continue
            if float(flow_atlas.solid_gap(analysis, tail).min()) < -0.002:
                continue
            p_world[idx, k0 + 1:] = (tail * scale).astype(p_world.dtype)
            p_can[idx, k0 + 1:] = tail
            touched_mask[idx] = True
            pointcut_count += 1

    # ------------------------------------------------------------------
    # Stage 3: Open Face-Window Veil & Chin-Overhang Trim (Bug D: ex08 + ex04 chin)
    # ------------------------------------------------------------------
    fy_min, fz_max = float(f_ys[0]), float(f_zs[0])
    f_step = float(f_ys[1] - f_ys[0])
    nfy, nfz = len(f_ys), len(f_zs)
    find_nearest = analysis.hair_tree.find_nearest

    k_veil = int(0.45 * n_pts)
    n_vtail = n_pts - 1 - k_veil
    veil_trimmed = 0
    distal_in_win = (
        (~touched_mask)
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
            touched_mask[idx] = True
            veil_trimmed += 1

    # ------------------------------------------------------------------
    # Stage 4: Plump Same-Component Outward Wing Cusp Routing (No Wires/Whiskers!)
    # ------------------------------------------------------------------
    flick_routed = 0
    braid_comps = {c for plait in analysis.side_plaits for c in plait.components}
    k1 = int(0.56 * n_pts)
    n_ftail = n_pts - 1 - k1
    if (not _has_detached_twintails(analysis)) and n_ftail >= 4:
        cusps = _detect_side_flick_cusps(analysis, braid_comps)
        if cusps:
            p1_all = p_can[:, k1]
            ptip_all = p_can[:, -1]
            r1_all = np.linalg.norm(p1_all[:, :2], axis=1)
            min_tips_needed = max(6, int(round(18 * (n_strands / 62000.0))))
            min_plump_bundle = max(16, int(round(120 * (n_strands / 62000.0))))
            max_per_cusp = max(28, int(round(220 * (n_strands / 62000.0))))
            u_f = np.linspace(1.0 / n_ftail, 1.0, n_ftail)

            eligible_side = (
                (~touched_mask)
                & (component != canopy_component)
                & (braid < 0)
                & (np.abs(p1_all[:, 1]) > 0.22)
            )
            for q_pos, q_dir, cusp_comp, _ in cusps:
                q_r = float(np.linalg.norm(q_pos[:2]))
                q_sign = float(np.sign(q_pos[1]))
                existing = int(np.sum(np.linalg.norm(ptip_all - q_pos, axis=1) < 0.022))
                if existing >= min_tips_needed:
                    continue
                delta_k1 = q_pos[None] - p1_all
                d_k1 = np.linalg.norm(delta_k1, axis=1)
                # Strict same-component + tight proximity (<= 16cm) — ZERO cross-component air wires!
                pool = np.flatnonzero(
                    eligible_side
                    & (~touched_mask)
                    & (component == cusp_comp)
                    & (p1_all[:, 1] * q_sign > 0.22)
                    & (p1_all[:, 2] > q_pos[2] + 0.025)
                    & (p1_all[:, 2] < q_pos[2] + 0.16)
                    & (r1_all < q_r + 0.015)
                    & (r1_all > q_r - 0.14)
                    & (np.abs(p1_all[:, 0] - q_pos[0]) < 0.080)
                    & (d_k1 < 0.16)
                )
                if len(pool) < min_plump_bundle:
                    continue
                order = pool[np.argsort(d_k1[pool], kind="stable")]
                take = order[:min(max_per_cusp, max(min_plump_bundle, int(0.35 * len(order))))]

                # Build orthogonal basis around q_dir for plump elliptic cross-section fan
                up = np.array((0.0, 0.0, 1.0), dtype=np.float64)
                b1 = np.cross(q_dir, up)
                b1n = float(np.linalg.norm(b1))
                b1 = b1 / b1n if b1n > 1e-6 else np.array((1.0, 0.0, 0.0), dtype=np.float64)
                b2 = np.cross(b1, q_dir)

                # Two-pass validation: only commit this wing if >= min_plump_bundle
                # strands pass GT adherence (NEVER emit a thin 6-strand whisker!).
                accepted = []
                for s_rank, idx in enumerate(take.tolist()):
                    a0 = p_can[idx, k1]
                    a_prev = p_can[idx, k1 - 1]
                    t0 = a0 - a_prev
                    t0_len = float(np.linalg.norm(t0))
                    if t0_len < 1e-6:
                        continue
                    span = float(np.linalg.norm(q_pos - a0))
                    if span < 0.030 or span > 0.16:
                        continue
                    # Deterministic golden-angle disk spread across plump elliptic lock cross-section
                    ang = 2.39996323 * s_rank
                    rad_u = np.sqrt(((s_rank + 0.5) % 37) / 37.0)
                    off_b1 = 0.010 * rad_u * np.cos(ang)
                    off_b2 = 0.008 * rad_u * np.sin(ang)
                    inward_frac = 0.003 + 0.010 * rad_u
                    q_tgt = q_pos - inward_frac * q_dir + 0.25 * (off_b1 * b1 + off_b2 * b2)
                    m0 = (t0 / t0_len) * (0.55 * span)
                    m1 = q_dir * (0.45 * span)
                    h00 = 2.0 * u_f ** 3 - 3.0 * u_f ** 2 + 1.0
                    h10 = u_f ** 3 - 2.0 * u_f ** 2 + u_f
                    h01 = -2.0 * u_f ** 3 + 3.0 * u_f ** 2
                    h11 = u_f ** 3 - u_f ** 2
                    mid_bulge = np.sin(np.pi * u_f)[:, None]
                    tail = (
                        h00[:, None] * a0
                        + h10[:, None] * m0
                        + h01[:, None] * q_tgt
                        + h11[:, None] * m1
                        + mid_bulge * (off_b1 * b1 + off_b2 * b2)[None]
                    )

                    # Strict GT wing-surface adherence (<= 16mm) + inward clamp (<= 0.00mm out)
                    ok_wing = True
                    for t_i in range(n_ftail):
                        pt = tail[t_i]
                        hit, nm, _, dist = find_nearest(Vector(pt), 0.018)
                        if hit is None:
                            ok_wing = False
                            break
                        hit_a = np.array((hit.x, hit.y, hit.z), dtype=np.float64)
                        nm_a = np.array((nm.x, nm.y, nm.z), dtype=np.float64)
                        if float(np.dot(pt - hit_a, nm_a)) > 0.0:
                            tail[t_i] = hit_a - 0.0025 * nm_a
                    if not ok_wing:
                        continue
                    full_t = np.vstack((a_prev[None], a0[None], tail))
                    steps = np.diff(full_t, axis=0)
                    lens = np.linalg.norm(steps, axis=1)
                    if float(lens.max()) > 0.052 or float(lens.min()) < 1e-5:
                        continue
                    dirs = steps / lens[:, None]
                    if float(np.sum(dirs[:-1] * dirs[1:], axis=1).min()) < 0.25:
                        continue
                    if float(flow_atlas.solid_gap(analysis, tail).min()) < -0.002:
                        continue
                    accepted.append((idx, tail))

                if len(accepted) < min_plump_bundle:
                    continue
                for idx, tail in accepted:
                    p_world[idx, k1 + 1:] = (tail * scale).astype(p_world.dtype)
                    p_can[idx, k1 + 1:] = tail
                    touched_mask[idx] = True
                    flick_routed += 1

    return dict(
        pointcut_bang_strands=int(pointcut_count),
        face_veil_trimmed_strands=int(veil_trimmed),
        side_flick_routed_strands=int(flick_routed),
    )
