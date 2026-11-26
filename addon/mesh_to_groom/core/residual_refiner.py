"""Closed-loop 3D GT silhouette/depth & tip-targeted distal refiner (v3.6.0-fast).

Operates strictly post-synthesis on distal strand segments without modifying
flow_atlas.py or source_analysis.py (both frozen at 881051a), with zero RNG
calls and zero new strands:
  1. Cylindrical front/side exterior GT shell & hem map (theta in [-66, +66] deg)
     plus Front-view open-face-window GT silhouette map.
  2. Full laminar-depth anterior bang un-pinching (s in [0.45, 1.00]), deep
     V-notch arc reparameterization (trimming outer skin + ALL inner backing
     layers cleanly to deep notches), and tip-apex streamline convergence into
     sculpted 3D tooth cusps {q_m}.
  3. Open face-window veil & chin-overhang trim (eliminating unsupported hair
     curtains hanging across open face sockets such as ex08 and ex04 chin).
  4. Outward side-flick / cheek-wing cusp streamline convergence (s in [0.60, 1.00])
     routing exterior sub-bundles directly into under-covered 3D wing cusps {q_m}
     strictly within the GT mesh envelope (norm_out90 <= 0.00mm).
"""

from __future__ import annotations

import numpy as np
from mathutils import Vector

from . import flow_atlas
from .flow_atlas import resample
from .source_analysis import quintic


def _measure_cylindrical_front_shell(analysis):
    """Measure cylindrical front/side exterior GT bang shell, hem & tooth cusps.

    Casts inward radial rays across theta in [-66, +66] deg and z in [+0.20, -0.40],
    tracing continuously down from the upper forehead to capture curved temple
    bangs as well as central bangs, plus an orthographic Front-view GT hit map
    to distinguish genuine open face windows from supported hair.
    """
    thetas = np.deg2rad(np.arange(-66.0, 66.1, 1.5))
    zs = np.arange(0.20, -0.401, -0.003)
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
            if np.isfinite(rv) and abs(float(rv) - last_r) <= 0.038:
                last_zi = zi
                last_r = float(rv)
                sheet_r[ti, zi] = last_r
                gap_run = 0
            else:
                gap_run += 1
                if gap_run >= 2:
                    break
        if -0.37 < float(zs[last_zi]) < 0.04:
            z_hem[ti] = float(zs[last_zi])

    # Mild 3-tap median to remove single-triangle edge jitter without blunting V-notches
    z_clean = z_hem.copy()
    for ti in range(1, nt - 1):
        win = z_hem[ti - 1:ti + 2]
        if np.isfinite(win).sum() == 3:
            z_clean[ti] = float(np.median(win))
    z_hem = z_clean

    # Detect local downward tooth cusps (prominence >= 8mm) and their V-notch basins
    peaks = []  # (ti, th_pk, z_pk, z_notch, th_L, th_R, prom)
    for ti in range(2, nt - 2):
        if not np.isfinite(z_hem[ti]):
            continue
        zv = float(z_hem[ti])
        win = z_hem[max(0, ti - 2):min(nt, ti + 3)]
        if zv > float(np.nanmin(win)) + 1e-6:
            continue
        l_max, l_idx = zv, max(0, ti - 1)
        for k in range(ti - 1, max(-1, ti - 14), -1):
            if not np.isfinite(z_hem[k]):
                l_max, l_idx = max(l_max, 0.02), k
                break
            if float(z_hem[k]) > l_max:
                l_max, l_idx = float(z_hem[k]), k
            if float(z_hem[k]) < zv - 0.004:
                break
        r_max, r_idx = zv, min(nt - 1, ti + 1)
        for k in range(ti + 1, min(nt, ti + 14)):
            if not np.isfinite(z_hem[k]):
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

    return thetas, zs, sheet_r, z_hem, peaks, f_ys, f_zs, front_x


def _detect_side_flick_cusps(analysis, braid_components):
    """Detect prominent outward-flaring 3D cheek/side wing cusps {q_m} on non-braid patches."""
    candidates = []
    for p in analysis.patches:
        if p.component in braid_components or len(p.vertices) < 12:
            continue
        v = p.vertices
        f = p.indices
        r_xy = np.linalg.norm(v[:, :2], axis=1)
        # Fast pre-filter: outward lateral wing candidates only
        cand_v = np.flatnonzero((np.abs(v[:, 1]) > 0.26) & (v[:, 2] < -0.05) & (v[:, 2] > -0.62) & (v[:, 0] > -0.28) & (r_xy > 0.34))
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
            if prom < 0.015:
                continue
            # Outward tip direction from 3-ring centroid -> tip apex
            ring_pts = v[list(visited - {i})]
            t_dir = v[i] - ring_pts.mean(axis=0)
            t_norm = float(np.linalg.norm(t_dir))
            if t_norm < 1e-6:
                continue
            t_dir = t_dir / t_norm
            # Must flare genuinely outward laterally (not pointing inward or straight up)
            if t_dir[1] * np.sign(v[i, 1]) < 0.25 or t_dir[2] > 0.45:
                continue
            candidates.append((float(r_xy[i] + prom), v[i].copy(), t_dir, prom))

    cusps = []
    for _, pos, t_dir, prom in sorted(candidates, key=lambda x: -x[0]):
        if any(float(np.linalg.norm(pos - q)) < 0.038 for q, _, _ in cusps):
            continue
        cusps.append((pos, t_dir, prom))
        if len(cusps) >= 16:
            break
    return cusps


def refine_distal_residual(p_world, analysis, component, braid, canopy_component):
    """Run closed-loop GT bang point-cut, face-window veil trim, and side-flick routing.

    Returns dict of refiner stats for telemetry & verification.
    """
    if not analysis.smart_uv_clean:
        return dict(pointcut_bang_strands=0, face_veil_trimmed_strands=0, side_flick_routed_strands=0)

    thetas, zs, sheet_r, z_hem, peaks, f_ys, f_zs, front_x = _measure_cylindrical_front_shell(analysis)
    scale = float(analysis.frame.scale_to_canon)
    p_can = p_world / scale
    n_strands, n_pts, _ = p_can.shape
    k0 = int(0.45 * n_pts)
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

    def _sample_z_hem(thv):
        ft = (thv - th_min) / dth
        if ft < 0.0 or ft > nt - 1.001:
            return np.nan
        it = int(ft)
        at = ft - it
        z0h, z1h = z_hem[it], z_hem[it + 1]
        if np.isfinite(z0h) and np.isfinite(z1h):
            return float((1.0 - at) * z0h + at * z1h)
        if np.isfinite(z0h):
            return float(z0h)
        if np.isfinite(z1h):
            return float(z1h)
        return np.nan

    # ------------------------------------------------------------------
    # Stage 2: Full-Depth Anterior Bang Un-Pinching (s >= 0.45),
    # Deep V-Notch Arc Reparameterization & Tip-Apex Convergence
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

        # Capture outer skin + ALL inner laminar backing layers of anterior bangs
        # and temple fringe (excluding crown canopy, braids, rear/side/twin-tail locks).
        cand = (
            (component != canopy_component)
            & (braid < 0)
            & (np.abs(th0_all) < np.deg2rad(60.0))
            & (r0_all > 0.13)
            & (p0_all[:, 2] < 0.24)
            & (p0_all[:, 2] > -0.18)
            & (np.abs(thtip_all) < np.deg2rad(66.0))
            & (rtip_all > 0.13)
            & (ptip_all[:, 2] > -0.35)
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
            # Must belong to the front bang laminar thickness (up to 65mm inward backing,
            # never the distant rear nape wall behind the head).
            dr0 = r0 - r0_surf
            if dr0 < -0.065:
                continue
            dr0 = float(np.clip(dr0, -0.060, 0.0))

            # C1-continuous angular slope at k0, gently damped to vertical (<= 2.6 deg drift)
            th_prev = float(np.arctan2(p_prev[1], p_prev[0]))
            dth_step = th0 - th_prev
            if dth_step > np.pi:
                dth_step -= 2.0 * np.pi
            elif dth_step < -np.pi:
                dth_step += 2.0 * np.pi
            th_drift = float(np.clip(dth_step * n_tail / 3.2, -np.deg2rad(2.6), np.deg2rad(2.6)))
            th_col = float(np.clip(th0 + th_drift, th_min + dth, th_max - dth))

            z_target = _sample_z_hem(th_col)
            if not np.isfinite(z_target) or z_target >= z0 - 0.014:
                continue

            # Find containing tooth basin for distal tip-apex streamline convergence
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
            use_apex = (abs(dth_to_pk) < np.deg2rad(14.0)) and (z_target < z_nt - 0.005)
            # Curve up to 48% laterally toward the tooth's 3D apex below the V-notch
            # (capped at +-4.5 deg so strands converge cleanly into sharp anime tips
            # without crossing out of the tooth envelope).
            apex_shift = float(np.clip(0.48 * dth_to_pk, -np.deg2rad(4.5), np.deg2rad(4.5))) if use_apex else 0.0

            # If converging toward apex, also softly match hem height at converged tip
            th_end = float(np.clip(th_col + apex_shift, th_min + dth, th_max - dth))
            z_end = _sample_z_hem(th_end)
            if np.isfinite(z_end) and z_end < z0 - 0.014:
                z_target = min(z_target, 0.55 * z_target + 0.45 * z_end) if use_apex else z_target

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
                    t_conv = float(quintic((z_nt - zk) / max(z_nt - z_target, 0.010)))
                    # Ramp convergence cleanly over s in [0.60, 1.00] (u >= 0.27)
                    t_conv *= float(quintic((u - 0.20) / 0.75))
                    thk += apex_shift * t_conv
                r_surf = _sample_sheet_r(thk, zk)
                if not np.isfinite(r_surf):
                    r_surf = _sample_sheet_r(thk, min(z0, zk + dz))
                if not np.isfinite(r_surf):
                    # Try un-converged column if apex convergence stepped past edge
                    thk = th0 + th_drift * ease_in
                    r_surf = _sample_sheet_r(thk, zk)
                    if not np.isfinite(r_surf):
                        r_surf = _sample_sheet_r(thk, min(z0, zk + dz))
                if not np.isfinite(r_surf):
                    valid_tail = False
                    break
                # Inner backing layers taper cleanly behind outer tooth bevel (<= 0.00mm out)
                rk = r_surf + dr0 * (1.0 - 0.52 * u)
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
            if float(np.sum(dirs[:-1] * dirs[1:], axis=1).min()) < 0.05:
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

    veil_trimmed = 0
    # Check ALL non-braid strands (including cranial canopy!) whose distal half
    # enters the Front open face window and floats unsupported in open air.
    distal_in_win = (
        (~touched_mask)
        & (braid < 0)
        & np.any(
            (np.abs(p_can[:, k0:, 1]) < 0.25)
            & (p_can[:, k0:, 2] < 0.02)
            & (p_can[:, k0:, 2] > -0.44),
            axis=1,
        )
    )
    for idx in np.flatnonzero(distal_in_win).tolist():
        pts = p_can[idx]
        # Scan backward from tip to trim any distal tail hanging unsupported inside
        # the open face window (either pure GT empty background or open cavity in
        # front of a distant/back-facing rear wall with > 19mm air gap).
        bad_tail = False
        cut_k = n_pts - 1
        while cut_k > k0 + 1:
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
                # Inside open face socket (no front bang in GT): trim if floating > 20mm
                # off any hair triangle OR floating > 45mm in front of the rear wall.
                in_front = float(pt[0]) > gx + 0.045
                if near_hit is not None and not (in_front and find_nearest(Vector(pt), 0.015)[0] is None):
                    break
            bad_tail = True
            cut_k -= 1
        if bad_tail and cut_k < n_pts - 2 and cut_k >= k0 + 1:
            # Keep 0..k0 100% unchanged; smoothly reparameterize k0..cut_k across k0..n_pts-1
            kept_tail = resample(pts[k0:cut_k + 1], n_tail + 1)
            p_world[idx, k0 + 1:] = (kept_tail[1:] * scale).astype(p_world.dtype)
            p_can[idx, k0 + 1:] = kept_tail[1:]
            touched_mask[idx] = True
            veil_trimmed += 1

    # ------------------------------------------------------------------
    # Stage 4: Outward Side-Flick / Wing Cusp Streamline Convergence (s >= 0.52)
    # ------------------------------------------------------------------
    braid_comps = {c for plait in analysis.side_plaits for c in plait.components}
    cusps = _detect_side_flick_cusps(analysis, braid_comps)
    flick_routed = 0
    k1 = int(0.52 * n_pts)
    n_ftail = n_pts - 1 - k1
    if cusps and n_ftail >= 4:
        p1_all = p_can[:, k1]
        ptip_all = p_can[:, -1]
        r1_all = np.linalg.norm(p1_all[:, :2], axis=1)
        min_tips_needed = max(6, int(round(18 * (n_strands / 62000.0))))
        max_per_cusp = max(18, int(round(180 * (n_strands / 62000.0))))
        u_f = np.linspace(1.0 / n_ftail, 1.0, n_ftail)

        eligible_side = (
            (~touched_mask)
            & (component != canopy_component)
            & (braid < 0)
            & (np.abs(p1_all[:, 1]) > 0.20)
        )
        for q_pos, q_dir, _ in cusps:
            q_r = float(np.linalg.norm(q_pos[:2]))
            q_sign = float(np.sign(q_pos[1]))
            existing = int(np.sum(np.linalg.norm(ptip_all - q_pos, axis=1) < 0.020))
            if existing >= min_tips_needed:
                continue
            delta_k1 = q_pos[None] - p1_all
            d_k1 = np.linalg.norm(delta_k1, axis=1)
            pool = np.flatnonzero(
                eligible_side
                & (~touched_mask)
                & (p1_all[:, 1] * q_sign > 0.20)
                & (p1_all[:, 2] > q_pos[2] + 0.020)
                & (p1_all[:, 2] < q_pos[2] + 0.26)
                & (r1_all < q_r + 0.025)
                & (r1_all > q_r - 0.22)
                & (np.abs(p1_all[:, 0] - q_pos[0]) < 0.12)
                & (d_k1 < 0.25)
            )
            if len(pool) < 6:
                continue
            order = pool[np.argsort(d_k1[pool], kind="stable")]
            take = order[:min(max_per_cusp, max(6, int(0.35 * len(order))))]

            for s_rank, idx in enumerate(take.tolist()):
                a0 = p_can[idx, k1]
                a_prev = p_can[idx, k1 - 1]
                t0 = a0 - a_prev
                t0_len = float(np.linalg.norm(t0))
                if t0_len < 1e-6:
                    continue
                span = float(np.linalg.norm(q_pos - a0))
                if span < 0.030 or span > 0.26:
                    continue
                inward_frac = 0.002 + 0.010 * ((s_rank % 9) / 8.0)
                q_tgt = q_pos - inward_frac * q_dir
                m0 = (t0 / t0_len) * (0.55 * span)
                m1 = q_dir * (0.45 * span)
                h00 = 2.0 * u_f ** 3 - 3.0 * u_f ** 2 + 1.0
                h10 = u_f ** 3 - 2.0 * u_f ** 2 + u_f
                h01 = -2.0 * u_f ** 3 + 3.0 * u_f ** 2
                h11 = u_f ** 3 - u_f ** 2
                tail = (h00[:, None] * a0 + h10[:, None] * m0 + h01[:, None] * q_tgt + h11[:, None] * m1)

                # Snap/clamp every point smoothly inside the GT wing surface (0.00mm overshoot)
                ok_wing = True
                for t_i in range(n_ftail):
                    pt = tail[t_i]
                    hit, nm, _, dist = find_nearest(Vector(pt), 0.048)
                    if hit is None:
                        ok_wing = False
                        break
                    hit_a = np.array((hit.x, hit.y, hit.z), dtype=np.float64)
                    nm_a = np.array((nm.x, nm.y, nm.z), dtype=np.float64)
                    out_d = float(np.dot(pt - hit_a, nm_a))
                    if out_d > 0.0:
                        tail[t_i] = hit_a - 0.0025 * nm_a
                    elif float(dist) > 0.015:
                        tail[t_i] = 0.45 * pt + 0.55 * (hit_a - 0.0025 * nm_a)
                if not ok_wing:
                    continue
                full_t = np.vstack((a_prev[None], a0[None], tail))
                steps = np.diff(full_t, axis=0)
                lens = np.linalg.norm(steps, axis=1)
                if float(lens.max()) > 0.056 or float(lens.min()) < 1e-5:
                    continue
                dirs = steps / lens[:, None]
                if float(np.sum(dirs[:-1] * dirs[1:], axis=1).min()) < 0.05:
                    continue
                if float(flow_atlas.solid_gap(analysis, tail).min()) < -0.002:
                    continue
                p_world[idx, k1 + 1:] = (tail * scale).astype(p_world.dtype)
                p_can[idx, k1 + 1:] = tail
                touched_mask[idx] = True
                flick_routed += 1

    return dict(
        pointcut_bang_strands=int(pointcut_count),
        face_veil_trimmed_strands=int(veil_trimmed),
        side_flick_routed_strands=int(flick_routed),
    )
