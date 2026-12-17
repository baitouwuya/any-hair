"""Milestone 2 (Route C): Geometry-Driven Hair Region & Part Classifier.

Partitions a welded M1 preserved hair mesh into semantic VRoid regions WITHOUT tearing geometry:
  0 = CROWN_BASE       (main cranial cap & back hair mass)
  1 = BANGS            (forward forehead fringe)
  2 = HANGING_LOCK     (isolated elongated unbranched lock; eligible for selective tube validation)
  3 = BRAID_OR_BUN     (braids with periodic lobe modulation or compact upper buns/accessories; conformal-locked)
  4 = TWIN_TAIL_MASS   (large multi-strand hanging tail bundle; conformal-locked with grouped SpringBone)
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

REGION_NAMES = {
    0: "CROWN_BASE",
    1: "BANGS",
    2: "HANGING_LOCK",
    3: "BRAID_OR_BUN",
    4: "TWIN_TAIL_MASS",
}


def estimate_head_frame(verts: np.ndarray) -> tuple[np.ndarray, float]:
    """Estimate skull center and radius from the upper 45% crown envelope of a hair mesh."""
    bmin, bmax = verts.min(0), verts.max(0)
    z_hi = bmax[2] - 0.42 * (bmax[2] - bmin[2])
    crown = verts[verts[:, 2] >= z_hi]
    if len(crown) < 20:
        crown = verts
    xy_center = 0.5 * (crown[:, :2].min(0) + crown[:, :2].max(0))
    rx = 0.5 * (crown[:, 0].max() - crown[:, 0].min())
    ry = 0.5 * (crown[:, 1].max() - crown[:, 1].min())
    radius = float(max(0.5 * (rx + ry) * 0.84, 1e-4))
    z_center = float(bmax[2] - radius * 1.05)
    head_center = np.array([xy_center[0], xy_center[1], z_center], dtype=np.float64)
    return head_center, radius


def connected_components_from_tris(n_verts: int, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Return (vert_comp_id, face_comp_id, list_of_face_indices_per_comp) sorted descending by face count."""
    parent = np.arange(n_verts, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in tris:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        if ra != rb:
            parent[rb] = ra
        if ra != rc:
            parent[rc] = ra

    roots = np.array([find(i) for i in range(n_verts)], dtype=np.int32)
    face_roots = roots[tris[:, 0]]
    comp_faces_map: dict[int, list[int]] = defaultdict(list)
    for fi, r in enumerate(face_roots):
        comp_faces_map[int(r)].append(fi)

    ordered = sorted(comp_faces_map.items(), key=lambda kv: len(kv[1]), reverse=True)
    root_to_cid = {r: idx for idx, (r, _) in enumerate(ordered)}
    vert_comp = np.array([root_to_cid.get(int(r), 0) for r in roots], dtype=np.int32)
    face_comp = np.array([root_to_cid[int(r)] for r in face_roots], dtype=np.int32)
    comp_face_lists = [np.asarray(fl, dtype=np.int32) for _, fl in ordered]
    return vert_comp, face_comp, comp_face_lists


def classify_hair_regions(
    verts: np.ndarray,
    tris: np.ndarray,
    face_normals: np.ndarray,
    head_center: np.ndarray,
    skull_radius: float,
    front_axis: int = 1,
) -> dict:
    """Classify components and forehead bangs into VRoid semantic regions."""
    n_verts = len(verts)
    n_faces = len(tris)
    vert_comp, face_comp, comp_face_lists = connected_components_from_tris(n_verts, tris)

    fvec = {
        1: np.array([1.0, 0.0, 0.0]),
        2: np.array([-1.0, 0.0, 0.0]),
        3: np.array([0.0, 1.0, 0.0]),
        4: np.array([0.0, -1.0, 0.0]),
    }.get(front_axis, np.array([1.0, 0.0, 0.0]))
    rvec = np.array([-fvec[1], fvec[0], 0.0])

    face_centers = verts[tris].mean(axis=1)
    rel_fc = (face_centers - head_center[None, :]) / max(skull_radius, 1e-6)
    f_proj = rel_fc @ fvec
    r_proj = rel_fc @ rvec
    az_deg = np.degrees(np.arctan2(r_proj, f_proj))

    face_region = np.zeros(n_faces, dtype=np.int32)
    comp_meta = []
    tube_candidates = []

    for cid, flist in enumerate(comp_face_lists):
        c_tris = tris[flist]
        c_vids = np.unique(c_tris)
        pts = verts[c_vids]
        n_f = len(flist)
        rel = (pts - head_center[None, :]) / max(skull_radius, 1e-6)
        ctr = pts.mean(0)
        rel_ctr = (ctr - head_center) / max(skull_radius, 1e-6)
        bbox = pts.max(0) - pts.min(0)
        diag_R = float(np.linalg.norm(bbox) / max(skull_radius, 1e-6))

        # PCA elongation & cross-section modulation (braid lobe detector!)
        c_pts = pts - ctr
        _, svals, vt = np.linalg.svd(c_pts, full_matrices=False)
        s0, s1, s2 = float(svals[0]), float(svals[1]), float(svals[2])
        elong = s0 / max(s1, 1e-6)
        axis_p = vt[0]
        proj = c_pts @ axis_p
        pmin, pmax = float(proj.min()), float(proj.max())
        axis_len_R = (pmax - pmin) / max(skull_radius, 1e-6)

        # Cross-section radius variation along PCA axis (detects periodic braid knots / wide multi-strand bundles)
        n_bins = 12
        bin_r = []
        rad_perp = np.linalg.norm(c_pts - np.outer(proj, axis_p), axis=1) / max(skull_radius, 1e-6)
        for bi in range(n_bins):
            lo = pmin + (pmax - pmin) * (bi / n_bins)
            hi = pmin + (pmax - pmin) * ((bi + 1) / n_bins)
            m = (proj >= lo) & (proj <= hi)
            if m.sum() >= 5:
                bin_r.append(float(np.percentile(rad_perp[m], 85)))
        mean_rad_R = float(np.mean(bin_r)) if bin_r else 0.0
        # High-frequency longitudinal oscillation (braids oscillate up/down along slices)
        osc_energy = 0.0
        if len(bin_r) >= 6:
            diffs = np.diff(bin_r)
            sign_changes = int(np.sum(diffs[:-1] * diffs[1:] < 0))
            osc_energy = float(sign_changes / max(1, len(diffs) - 1)) * float(np.std(bin_r) / max(mean_rad_R, 1e-6))

        # Local surface roughness / normal variance relative to cylinder normal
        c_nrm = face_normals[flist]
        nrm_spread = float(1.0 - np.linalg.norm(c_nrm.mean(0)))

        # Decide component semantic role
        c_front_frac = float(np.mean((f_proj[flist] > 0.20) & (np.abs(az_deg[flist]) < 55.0)))
        z_top_R = float(rel[:, 2].max())
        z_bot_R = float(rel[:, 2].min())
        radial_xy = float(np.linalg.norm(rel_ctr[:2]))
        area_frac = float(n_f / max(1, n_faces))

        role = 0  # CROWN_BASE
        is_tube_candidate = False

        if cid == 0 and area_frac >= 0.25:
            role = 0  # Primary cranial mass
        elif diag_R < 0.72 and z_top_R > 0.35 and elong < 2.1 and radial_xy > 0.45:
            # Compact high-crown protrusion: buns (ex09) or bow accessory (ex10)
            role = 3  # BRAID_OR_BUN
        elif axis_len_R >= 1.15 and n_f >= 250 and (
            osc_energy > 0.065 or (mean_rad_R > 0.24 and elong < 3.6 and n_f > 700)
        ):
            # Thick modulated hanging mass: braids (ex08) or thick multi-curl twin-tails (ex07/ex09)
            role = 3 if osc_energy > 0.085 else 4
        elif n_f >= 1200 and axis_len_R >= 1.4 and z_bot_R < -1.1:
            # Large multi-strand hanging tail bundle (ex07/ex09 twin-tails)
            role = 4  # TWIN_TAIL_MASS
        elif c_front_frac >= 0.65 and z_bot_R > -0.85 and diag_R < 1.35:
            role = 1  # BANGS
        elif (
            elong >= 2.35
            and axis_len_R >= 0.65
            and mean_rad_R <= 0.24
            and osc_energy <= 0.075
            and 60 <= n_f <= 1600
        ):
            # Clean, isolated, unbranched elongated lock (e.g. ex02 side-locks, detached hanging curls, ahoge)
            role = 2  # HANGING_LOCK
            is_tube_candidate = True
        elif z_bot_R < -0.9 and area_frac < 0.22 and elong >= 1.65:
            role = 4 if n_f > 1100 else 2
            if role == 2 and mean_rad_R <= 0.24 and osc_energy <= 0.075:
                is_tube_candidate = True
        else:
            role = 1 if c_front_frac > 0.55 and z_bot_R > -0.95 else 0

        face_region[flist] = role
        meta = {
            "cid": cid,
            "n_tris": int(n_f),
            "role": REGION_NAMES[role],
            "role_id": int(role),
            "elongation": round(elong, 3),
            "axis_len_R": round(axis_len_R, 3),
            "mean_rad_R": round(mean_rad_R, 3),
            "osc_energy": round(osc_energy, 4),
            "nrm_spread": round(nrm_spread, 3),
            "tube_candidate": bool(is_tube_candidate),
        }
        comp_meta.append(meta)
        if is_tube_candidate:
            tube_candidates.append(cid)

    # Inside CROWN_BASE (role 0), also tag forehead fringe faces cleanly as BANGS for UI/SpringBone grouping
    bangs_mask = (
        (face_region == 0)
        & (f_proj > 0.35)
        & (np.abs(az_deg) <= 50.0)
        & (rel_fc[:, 2] < 0.65)
        & (rel_fc[:, 2] > -0.85)
    )
    face_region[bangs_mask] = 1

    role_counts = {REGION_NAMES[k]: int(np.sum(face_region == k)) for k in REGION_NAMES}
    return {
        "head_center": head_center,
        "skull_radius": float(skull_radius),
        "vert_comp": vert_comp,
        "face_comp": face_comp,
        "comp_face_lists": comp_face_lists,
        "face_region": face_region,
        "comp_meta": comp_meta,
        "tube_candidates": tube_candidates,
        "role_face_counts": role_counts,
    }
