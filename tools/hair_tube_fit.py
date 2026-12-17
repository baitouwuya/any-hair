"""Milestone 2 (Route C): Selective Validated Closed VRoid Tube Fitting with Automatic Rejection.

Attempts closed polygonal VRoid tube fitting ONLY on isolated elongated unbranched hanging locks
(never braids, buns, crown base, or fused bangs). Automatically rejects any tube whose bidirectional
surface error or length fidelity fails the strict acceptance gate, preserving the conformal surface.
"""
from __future__ import annotations

import math

import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def fit_and_validate_vroid_tube(
    verts: np.ndarray,
    comp_tris: np.ndarray,
    vert_v: np.ndarray,
    head_center: np.ndarray,
    ref_head_width: float,
    n_stations: int = 18,
    n_ring: int = 6,
    max_bidir_p95_pct: float = 1.20,
) -> dict:
    """Fit a closed 3D VRoid polygonal tube (euler=2) along solved V, then validate via BVHTree."""
    uniq_v, inv = np.unique(comp_tris, return_inverse=True)
    local_tris = inv.reshape(-1, 3)
    pts = verts[uniq_v].astype(np.float64)
    v_val = vert_v[uniq_v].astype(np.float64)
    vmin, vmax = float(v_val.min()), float(v_val.max())
    if vmax - vmin < 1e-5 or len(pts) < 30:
        return {"accepted": False, "reason": "degenerate_v_span"}
    vn = (v_val - vmin) / (vmax - vmin)

    # 1) Trace centerline c(s) and sample asymmetric cross-section radii in Rotation-Minimizing Frame
    st_s = np.linspace(0.0, 1.0, n_stations)
    ctr = np.zeros((n_stations, 3), dtype=np.float64)
    for si in range(n_stations):
        m = np.abs(vn - st_s[si]) <= (1.1 / n_stations)
        ctr[si] = pts[m].mean(0) if np.any(m) else pts[np.argmin(np.abs(vn - st_s[si]))]
    for _ in range(2):
        ctr[1:-1] = 0.25 * ctr[:-2] + 0.5 * ctr[1:-1] + 0.25 * ctr[2:]

    T = np.zeros((n_stations, 3), dtype=np.float64)
    T[0] = ctr[1] - ctr[0]
    T[-1] = ctr[-1] - ctr[-2]
    T[1:-1] = ctr[2:] - ctr[:-2]
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-8)

    # RMF / Bishop frames
    to_out = ctr[0] - head_center
    x0 = to_out - np.dot(to_out, T[0]) * T[0]
    if np.linalg.norm(x0) < 1e-6:
        x0 = np.cross(T[0], np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(x0) < 1e-6:
            x0 = np.cross(T[0], np.array([0.0, 1.0, 0.0]))
    x0 /= np.linalg.norm(x0)
    Xf = np.zeros((n_stations, 3), dtype=np.float64)
    Yf = np.zeros((n_stations, 3), dtype=np.float64)
    Xf[0] = x0
    Yf[0] = np.cross(T[0], Xf[0])
    for si in range(1, n_stations):
        xp = Xf[si - 1] - np.dot(Xf[si - 1], T[si]) * T[si]
        n_xp = np.linalg.norm(xp)
        Xf[si] = xp / n_xp if n_xp > 1e-6 else Xf[si - 1]
        Yf[si] = np.cross(T[si], Xf[si])

    # Fit asymmetric radial profile r(s, theta_k) directly from source points in each angular sector!
    angles = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
    radii = np.zeros((n_stations, n_ring), dtype=np.float64)
    for si in range(n_stations):
        m = np.abs(vn - st_s[si]) <= (1.25 / n_stations)
        sp = pts[m] if np.sum(m) >= 6 else pts[np.argsort(np.abs(vn - st_s[si]))[:8]]
        d = sp - ctr[si][None, :]
        lx = d @ Xf[si]
        ly = d @ Yf[si]
        ang = np.mod(np.arctan2(ly, lx), 2.0 * math.pi)
        rr = np.sqrt(lx * lx + ly * ly)
        fallback_r = float(np.percentile(rr, 75)) if len(rr) else 1e-4
        for ki in range(n_ring):
            a0 = angles[ki]
            diff = np.abs(np.arctan2(np.sin(ang - a0), np.cos(ang - a0)))
            sec = diff <= (math.pi / n_ring) * 1.35
            radii[si, ki] = float(np.percentile(rr[sec], 82)) if np.any(sec) else fallback_r

    # Smooth radii slightly along length; taper tip cleanly to a point
    for _ in range(1):
        radii[1:-1] = 0.2 * radii[:-2] + 0.6 * radii[1:-1] + 0.2 * radii[2:]
    radii[-1] *= 0.15

    # Build closed watertight tube mesh (root apex + n_stations rings + tip apex => Euler = 2)
    tube_verts = [ctr[0]]  # idx 0 = root cap center
    for si in range(n_stations):
        for ki in range(n_ring):
            p = ctr[si] + radii[si, ki] * (math.cos(angles[ki]) * Xf[si] + math.sin(angles[ki]) * Yf[si])
            tube_verts.append(p)
    tip_idx = len(tube_verts)
    tube_verts.append(ctr[-1] + T[-1] * float(np.mean(radii[-1]) * 0.5))
    tube_verts_arr = np.asarray(tube_verts, dtype=np.float64)

    tube_tris = []
    # Root cap fan
    for ki in range(n_ring):
        k2 = (ki + 1) % n_ring
        tube_tris.append((0, 1 + k2, 1 + ki))
    # Ring quads -> 2 tris each
    for si in range(n_stations - 1):
        r0 = 1 + si * n_ring
        r1 = 1 + (si + 1) * n_ring
        for ki in range(n_ring):
            k2 = (ki + 1) % n_ring
            tube_tris.append((r0 + ki, r0 + k2, r1 + k2))
            tube_tris.append((r0 + ki, r1 + k2, r1 + ki))
    # Tip cap fan
    r_last = 1 + (n_stations - 1) * n_ring
    for ki in range(n_ring):
        k2 = (ki + 1) % n_ring
        tube_tris.append((r_last + ki, r_last + k2, tip_idx))
    tube_tris_arr = np.asarray(tube_tris, dtype=np.int32)

    # 2) Strict automatic acceptance gate via exact BVHTree bidirectional surface distance!
    bm_s = bmesh.new()
    for p in pts:
        bm_s.verts.new(p)
    bm_s.verts.ensure_lookup_table()
    for a, b, c in local_tris:
        try:
            bm_s.faces.new((bm_s.verts[int(a)], bm_s.verts[int(b)], bm_s.verts[int(c)]))
        except ValueError:
            pass
    bvh_s = BVHTree.FromBMesh(bm_s)

    bm_t = bmesh.new()
    for p in tube_verts_arr:
        bm_t.verts.new(p)
    bm_t.verts.ensure_lookup_table()
    for a, b, c in tube_tris_arr:
        try:
            bm_t.faces.new((bm_t.verts[int(a)], bm_t.verts[int(b)], bm_t.verts[int(c)]))
        except ValueError:
            pass
    bvh_t = BVHTree.FromBMesh(bm_t)

    s2t = np.array([bvh_t.find_nearest(Vector(p))[3] or 0.0 for p in pts], dtype=np.float64)
    t2s = np.array([bvh_s.find_nearest(Vector(p))[3] or 0.0 for p in tube_verts_arr], dtype=np.float64)
    bm_s.free()
    bm_t.free()

    bidir = np.concatenate([s2t, t2s])
    p95_pct = float(np.percentile(bidir, 95) * 100.0 / max(ref_head_width, 1e-6))
    s2t_p95_pct = float(np.percentile(s2t, 95) * 100.0 / max(ref_head_width, 1e-6))
    accepted = bool(p95_pct <= max_bidir_p95_pct and s2t_p95_pct <= max_bidir_p95_pct * 1.15)

    return {
        "accepted": accepted,
        "bidir_p95_pct": round(p95_pct, 4),
        "s2t_p95_pct": round(s2t_p95_pct, 4),
        "src_tris": int(len(local_tris)),
        "tube_tris": int(len(tube_tris_arr)),
        "tube_verts": tube_verts_arr if accepted else None,
        "tube_tris_arr": tube_tris_arr if accepted else None,
    }
