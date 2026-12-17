"""Milestone 2 (Route C): Flow-Aligned Longitudinal UV Parameterizer & R2 Neural Flow A/B Adapter.

Computes root-to-tip longitudinal V and orthogonal periodic transverse U on preserved 3D hair meshes
WITHOUT geometrically cutting or distorting a single 3D vertex (UV seam != geometric cut).
Compares:
  - Deterministic flow (surface-projected crown-outward + gravity with smooth valley-aware diffusion)
  - AnyHair-Flow R2 pure-CC0 ONNX neural directed flow + occlusion cut_prob (CPUExecutionProvider safe with OptiX)
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

ROOT = Path(r"D:\Projects\Blender\mesh-to-groom")
if str(ROOT / "addon") not in sys.path:
    sys.path.insert(0, str(ROOT / "addon"))

from any_hair.core.neural_flow import N_EDGES, N_POINTS, prepare_onnx_inputs

R2_COMMERCIAL_ONNX = Path(
    r"D:\Library\AI-Models\AnyHair-Flow\cleanroom-commercial\anyhair_flow_commercial_v1.onnx"
)


@lru_cache(maxsize=2)
def _cpu_ort_session(model_path: str):
    """Strict CPUExecutionProvider session so ORT never conflicts with Blender Cycles OptiX/CUDA."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


def compute_face_geometry(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    centers = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norm
    normals = cross / np.maximum(norm[:, None], 1e-12)
    return centers, normals, areas


def _project_to_tangent(vec: np.ndarray, normals: np.ndarray) -> np.ndarray:
    dot = np.sum(vec * normals, axis=1, keepdims=True)
    proj = vec - dot * normals
    n = np.linalg.norm(proj, axis=1, keepdims=True)
    return proj / np.maximum(n, 1e-12)


def _build_face_dual_edges(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return undirected adjacent face pairs (f0, f1) sharing an edge."""
    n_f = len(tris)
    e0 = tris[:, [0, 1]]
    e1 = tris[:, [1, 2]]
    e2 = tris[:, [2, 0]]
    edges = np.concatenate([e0, e1, e2], axis=0)
    fids = np.tile(np.arange(n_f, dtype=np.int32), 3)
    lo = np.minimum(edges[:, 0], edges[:, 1])
    hi = np.maximum(edges[:, 0], edges[:, 1])
    order = np.lexsort((hi, lo))
    slo, shi, sf = lo[order], hi[order], fids[order]
    same = (slo[1:] == slo[:-1]) & (shi[1:] == shi[:-1])
    idx = np.flatnonzero(same)
    f0 = sf[idx]
    f1 = sf[idx + 1]
    keep = f0 != f1
    return f0[keep], f1[keep]


def compute_deterministic_flow(
    verts: np.ndarray,
    tris: np.ndarray,
    head_center: np.ndarray,
    skull_radius: float,
    smooth_iters: int = 10,
) -> np.ndarray:
    """Baseline deterministic root-to-tip tangent flow field (crown-radial + gravity, valley-smoothed)."""
    centers, normals, areas = compute_face_geometry(verts, tris)
    apex = head_center + np.array([0.0, 0.0, skull_radius * 1.15])
    from_apex = centers - apex[None, :]
    from_apex_n = from_apex / np.maximum(np.linalg.norm(from_apex, axis=1, keepdims=True), 1e-8)

    # Near top of crown, flow radiates outward from apex; below crown, gravity dominates
    z_rel = (centers[:, 2] - head_center[2]) / max(skull_radius, 1e-6)
    crown_w = np.clip((z_rel - 0.15) / 0.85, 0.0, 1.0)[:, None]
    grav = np.broadcast_to(np.array([[0.0, 0.0, -1.0]]), centers.shape)
    raw = crown_w * from_apex_n + (1.0 - 0.55 * crown_w) * grav
    flow = _project_to_tangent(raw, normals)

    f0, f1 = _build_face_dual_edges(tris)
    if len(f0) > 0:
        # Smooth only across faces with small dihedral angle (avoid diffusing across sharp lock valleys)
        cos_ang = np.sum(normals[f0] * normals[f1], axis=1)
        w = np.clip((cos_ang - 0.45) / 0.55, 0.0, 1.0)
        keep = w > 0.05
        f0, f1, w = f0[keep], f1[keep], w[keep]
        for _ in range(smooth_iters):
            acc = flow * areas[:, None]
            w_tot = areas.copy()
            np.add.at(acc, f0, flow[f1] * (w * areas[f1])[:, None])
            np.add.at(acc, f1, flow[f0] * (w * areas[f0])[:, None])
            np.add.at(w_tot, f0, w * areas[f1])
            np.add.at(w_tot, f1, w * areas[f0])
            flow = _project_to_tangent(acc / np.maximum(w_tot[:, None], 1e-12), normals)
    return flow.astype(np.float32)


def compute_r2_neural_flow(
    verts: np.ndarray,
    tris: np.ndarray,
    head_center: np.ndarray,
    skull_radius: float,
    front_axis: int = 1,
    model_path: Path = R2_COMMERCIAL_ONNX,
) -> dict:
    """Run pure-CC0 AnyHair-Flow R2 ONNX model in canonical frame and scatter tangent flow + cut_prob."""
    centers, normals, _ = compute_face_geometry(verts, tris)
    det_flow = compute_deterministic_flow(verts, tris, head_center, skull_radius)

    # Canonical transform matching neural_flow.canonical_vertices (origin=head_center, scale=skull_radius, front=+X)
    scale = max(float(skull_radius), 1e-6)
    v_can = ((verts.astype(np.float64) - head_center[None, :]) / scale).astype(np.float32)
    if front_axis == 2:
        v_can[:, :2] *= -1.0
    elif front_axis == 3:
        v_can = v_can[:, [1, 0, 2]].copy()
        v_can[:, 1] *= -1.0
    elif front_axis == 4:
        v_can = v_can[:, [1, 0, 2]].copy()
        v_can[:, 0] *= -1.0

    feeds, face_to_node, edge_to_row, slots = prepare_onnx_inputs(
        v_can, tris.astype(np.int64), np.zeros(3, dtype=np.float32), 1.0,
        n_points=N_POINTS, n_edges=N_EDGES,
    )
    sess = _cpu_ort_session(str(model_path.resolve()))
    flow_out, conf_out, logits_out = sess.run(["flow", "confidence", "cut_logits"], feeds)

    raw_dir = np.ascontiguousarray(flow_out[0, face_to_node], dtype=np.float32)
    # Rotate predicted canonical flow back to world axes if front_axis != 1
    if front_axis == 2:
        raw_dir[:, :2] *= -1.0
    elif front_axis == 3:
        raw_dir = np.column_stack([-raw_dir[:, 1], raw_dir[:, 0], raw_dir[:, 2]])
    elif front_axis == 4:
        raw_dir = np.column_stack([raw_dir[:, 1], -raw_dir[:, 0], raw_dir[:, 2]])

    conf = np.clip(np.ascontiguousarray(conf_out[0, face_to_node, 0], dtype=np.float32), 0.0, 1.0)
    bad = ~np.isfinite(raw_dir).all(axis=1) | (np.linalg.norm(raw_dir, axis=1) < 1e-5)
    raw_dir[bad] = det_flow[bad]
    conf[bad] = 0.0

    # Blend smoothly only where R2 confidence is very low (< 0.25)
    blend_w = np.clip((conf - 0.15) / 0.25, 0.0, 1.0)[:, None]
    r2_tan = _project_to_tangent(raw_dir, normals)
    final_flow = _project_to_tangent(blend_w * r2_tan + (1.0 - blend_w) * det_flow, normals)

    # Edge cut probabilities
    predicted = edge_to_row >= 0
    cut_probs = np.zeros(len(edge_to_row), dtype=np.float32)
    if np.any(predicted):
        vals = logits_out[0, edge_to_row[predicted], 0]
        cut_probs[predicted] = 1.0 / (1.0 + np.exp(-np.clip(vals, -60.0, 60.0)))

    # Measure angular difference between R2 and deterministic baseline
    cos_diff = np.clip(np.sum(final_flow * det_flow, axis=1), -1.0, 1.0)
    diff_deg = np.degrees(np.arccos(cos_diff))
    return {
        "flow": final_flow.astype(np.float32),
        "det_flow": det_flow.astype(np.float32),
        "confidence": conf,
        "cut_prob_mean": float(cut_probs[predicted].mean()) if np.any(predicted) else 0.0,
        "cut_prob_high_frac": float(np.mean(cut_probs[predicted] > 0.5)) if np.any(predicted) else 0.0,
        "det_vs_r2_angle_p50": round(float(np.percentile(diff_deg, 50)), 2),
        "det_vs_r2_angle_p90": round(float(np.percentile(diff_deg, 90)), 2),
        "r2_conf_p50": round(float(np.percentile(conf, 50)), 3),
    }


def _solve_component_v_poisson(
    pts: np.ndarray,
    local_tris: np.ndarray,
    flow: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
) -> np.ndarray:
    """Solve sparse least-squares min_V sum_f A_f ||grad_f V - F_f||^2 on one connected component."""
    n_v = len(pts)
    n_f = len(local_tris)
    if n_v < 3 or n_f == 0:
        return np.zeros(n_v, dtype=np.float64)

    v0 = pts[local_tris[:, 0]]
    v1 = pts[local_tris[:, 1]]
    v2 = pts[local_tris[:, 2]]
    inv_2a = 1.0 / np.maximum(2.0 * areas, 1e-12)

    # Basis function gradients per triangle: grad(phi_i) = (N x e_opposite) / (2A)
    b0 = np.cross(normals, v2 - v1) * inv_2a[:, None]
    b1 = np.cross(normals, v0 - v2) * inv_2a[:, None]
    b2 = np.cross(normals, v1 - v0) * inv_2a[:, None]
    B = [b0, b1, b2]

    rows, cols, vals = [], [], []
    rhs = np.zeros(n_v, dtype=np.float64)

    for a_idx in range(3):
        ia = local_tris[:, a_idx]
        ba = B[a_idx]
        # RHS: sum_f A_f (b_a . F_f)
        rhs_contrib = areas * np.sum(ba * flow, axis=1)
        np.add.at(rhs, ia, rhs_contrib)
        for b_idx in range(3):
            ib = local_tris[:, b_idx]
            bb = B[b_idx]
            mat_val = areas * np.sum(ba * bb, axis=1)
            rows.append(ia)
            cols.append(ib)
            vals.append(mat_val)

    # Pin global constant via weak anchor on the highest-Z (root-most) vertex so matrix is SPD
    reg = float(np.median(areas)) * 1e-4 + 1e-10
    rows.append(np.arange(n_v, dtype=np.int32))
    cols.append(np.arange(n_v, dtype=np.int32))
    vals.append(np.full(n_v, reg, dtype=np.float64))

    A_mat = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_v, n_v),
    ).tocsc()
    v_sol = spsolve(A_mat, rhs)
    if not np.all(np.isfinite(v_sol)):
        v_sol = -(pts[:, 2] - pts[:, 2].max())

    vmin, vmax = float(np.percentile(v_sol, 1)), float(np.percentile(v_sol, 99))
    span = max(vmax - vmin, 1e-6)
    return np.clip((v_sol - vmin) / span, 0.0, 1.0)


def solve_flow_aligned_uv(
    verts: np.ndarray,
    tris: np.ndarray,
    flow: np.ndarray,
    comp_face_lists: list[np.ndarray],
    head_center: np.ndarray,
    skull_radius: float,
) -> dict:
    """Compute per-loop (U, V) flow-aligned longitudinal hair UVs WITHOUT cutting 3D geometry.

    Returns:
      - loop_uv: shape (n_faces, 3, 2) float32 array in [0, 1] x [0, 1] (periodic U seam resolved per face)
      - vert_v: per-vertex longitudinal coordinate V in [0, 1]
      - metrics: exact flow-to-gradV alignment angle (P50/P95), UV foldover %, aspect consistency
    """
    centers, normals, areas = compute_face_geometry(verts, tris)
    n_verts = len(verts)
    n_faces = len(tris)
    vert_v = np.zeros(n_verts, dtype=np.float64)
    loop_uv = np.zeros((n_faces, 3, 2), dtype=np.float32)

    # Global crown apex Z for consistent Angel-Ring highlight band across all hair components
    z_apex = float(verts[:, 2].max())
    z_min_global = float(verts[:, 2].min())
    total_z_span = max(z_apex - z_min_global, skull_radius * 1.5)

    grad_align_angles = []
    foldover_count = 0
    total_valid_faces = 0

    for cid, flist in enumerate(comp_face_lists):
        c_tris = tris[flist]
        uniq_v, inv = np.unique(c_tris, return_inverse=True)
        local_tris = inv.reshape(-1, 3)
        pts = verts[uniq_v]
        c_flow = flow[flist]
        c_nrm = normals[flist]
        c_area = areas[flist]

        # 1) Exact sparse Poisson root-to-tip longitudinal coordinate V_local in [0, 1]
        v_local = _solve_component_v_poisson(pts, local_tris, c_flow, c_nrm, c_area)

        # Anchor V globally by root Z so Angel-Ring highlight forms a continuous halo across separate bangs/side-locks!
        root_z = float(np.percentile(pts[v_local < 0.15, 2], 90)) if np.any(v_local < 0.15) else float(pts[:, 2].max())
        tip_z = float(np.percentile(pts[v_local > 0.85, 2], 10)) if np.any(v_local > 0.85) else float(pts[:, 2].min())
        v_start = float(np.clip((z_apex - root_z) / total_z_span, 0.0, 0.55))
        v_end = float(np.clip((z_apex - tip_z) / total_z_span, v_start + 0.12, 1.0))
        v_global = v_start + v_local * (v_end - v_start)
        vert_v[uniq_v] = v_global

        # 2) Compute orthogonal transverse U wrapped cleanly around local V-slice centerlines (or skull axis for crown)
        c_bbox = pts.max(0) - pts.min(0)
        is_crown_dome = (cid == 0 and len(flist) > 0.25 * n_faces) or (
            float(np.linalg.norm(c_bbox[:2])) > skull_radius * 1.55
        )
        u_vert = np.zeros(len(pts), dtype=np.float64)

        if is_crown_dome:
            # Azimuthal wrap around skull center; seam placed cleanly at rear -X
            rel = pts - head_center[None, :]
            theta = np.arctan2(rel[:, 1], rel[:, 0])  # [-pi, pi], seam at -X
            u_vert = (theta + math.pi) / (2.0 * math.pi)
            u_freq = 4.0  # 4 tiled strand cycles around full skull perimeter
        else:
            # Slice centerline c(v_local) for elongated locks/tails/braids + Rotation-Minimizing Frame
            n_st = 14
            st_v = np.linspace(0.0, 1.0, n_st)
            st_ctr = np.zeros((n_st, 3), dtype=np.float64)
            for si in range(n_st):
                m = np.abs(v_local - st_v[si]) <= (1.2 / n_st)
                st_ctr[si] = pts[m].mean(0) if np.any(m) else pts[np.argmin(np.abs(v_local - st_v[si]))]
            # Smooth centerline gently
            for _ in range(2):
                st_ctr[1:-1] = 0.25 * st_ctr[:-2] + 0.5 * st_ctr[1:-1] + 0.25 * st_ctr[2:]

            # Rotation-Minimizing Frame (Bishop frame) along centerline
            T = np.zeros((n_st, 3), dtype=np.float64)
            T[0] = st_ctr[1] - st_ctr[0]
            T[-1] = st_ctr[-1] - st_ctr[-2]
            T[1:-1] = st_ctr[2:] - st_ctr[:-2]
            T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-8)

            # Initialize X0 pointing toward skull center so seam (theta=+-pi) hides on inward side!
            to_in = head_center - st_ctr[0]
            x0 = to_in - np.dot(to_in, T[0]) * T[0]
            if np.linalg.norm(x0) < 1e-6:
                x0 = np.cross(T[0], np.array([1.0, 0.0, 0.0]))
                if np.linalg.norm(x0) < 1e-6:
                    x0 = np.cross(T[0], np.array([0.0, 1.0, 0.0]))
            x0 /= np.linalg.norm(x0)
            X_f = np.zeros((n_st, 3), dtype=np.float64)
            Y_f = np.zeros((n_st, 3), dtype=np.float64)
            X_f[0] = x0
            Y_f[0] = np.cross(T[0], X_f[0])
            for si in range(1, n_st):
                # Parallel transport X_f[si-1] onto plane normal to T[si]
                xp = X_f[si - 1] - np.dot(X_f[si - 1], T[si]) * T[si]
                n_xp = np.linalg.norm(xp)
                X_f[si] = xp / n_xp if n_xp > 1e-6 else X_f[si - 1]
                Y_f[si] = np.cross(T[si], X_f[si])

            # Interpolate frame per vertex & compute angle
            s_pos = v_local * (n_st - 1)
            i0 = np.clip(np.floor(s_pos).astype(np.int32), 0, n_st - 2)
            al = (s_pos - i0)[:, None]
            ctr_v = (1.0 - al) * st_ctr[i0] + al * st_ctr[i0 + 1]
            xv = (1.0 - al) * X_f[i0] + al * X_f[i0 + 1]
            yv = (1.0 - al) * Y_f[i0] + al * Y_f[i0 + 1]
            rad_v = pts - ctr_v
            theta = np.arctan2(np.sum(rad_v * yv, axis=1), np.sum(rad_v * xv, axis=1))
            u_vert = (theta + math.pi) / (2.0 * math.pi)
            # Match physical fiber scale relative to lock girth
            mean_rad = float(np.median(np.linalg.norm(rad_v, axis=1)))
            u_freq = max(1.0, min(3.0, (2.0 * math.pi * mean_rad) / max(skull_radius * 0.45, 1e-5)))

        # Resolve periodic U seam strictly on per-face loops (zero 3D geometric split!)
        u_tri = u_vert[local_tris]  # (n_cf, 3)
        v_tri = v_global[local_tris]
        u_span = u_tri.max(axis=1) - u_tri.min(axis=1)
        cross_seam = u_span > 0.5
        if np.any(cross_seam):
            u_fix = u_tri[cross_seam]
            u_fix = np.where(u_fix < 0.5, u_fix + 1.0, u_fix)
            u_tri[cross_seam] = u_fix

        loop_uv[flist, :, 0] = (u_tri * u_freq).astype(np.float32)
        loop_uv[flist, :, 1] = v_tri.astype(np.float32)

        # 3) Measure exact grad(V) vs 3D flow alignment angle & UV foldover rate
        v0p, v1p, v2p = pts[local_tris[:, 0]], pts[local_tris[:, 1]], pts[local_tris[:, 2]]
        inv_2a = 1.0 / np.maximum(2.0 * c_area, 1e-12)
        b0 = np.cross(c_nrm, v2p - v1p) * inv_2a[:, None]
        b1 = np.cross(c_nrm, v0p - v2p) * inv_2a[:, None]
        b2 = np.cross(c_nrm, v1p - v0p) * inv_2a[:, None]
        grad_v = (
            v_tri[:, 0:1] * b0 + v_tri[:, 1:2] * b1 + v_tri[:, 2:3] * b2
        )
        gv_norm = np.linalg.norm(grad_v, axis=1)
        valid_g = gv_norm > 1e-7
        if np.any(valid_g):
            cos_a = np.clip(
                np.sum((grad_v[valid_g] / gv_norm[valid_g, None]) * c_flow[valid_g], axis=1),
                -1.0,
                1.0,
            )
            grad_align_angles.append(np.degrees(np.arccos(cos_a)))

        # Signed UV triangle area (check orientation consistency per component)
        du1 = u_tri[:, 1] - u_tri[:, 0]
        dv1 = v_tri[:, 1] - v_tri[:, 0]
        du2 = u_tri[:, 2] - u_tri[:, 0]
        dv2 = v_tri[:, 2] - v_tri[:, 0]
        uv_area2 = du1 * dv2 - dv1 * du2
        valid_f = c_area > 1e-10
        if np.any(valid_f):
            # Majority winding sign on this component defines positive orientation; opposite sign = foldover
            pos_cnt = int(np.sum(uv_area2[valid_f] > 0))
            neg_cnt = int(np.sum(uv_area2[valid_f] < 0))
            foldover_count += min(pos_cnt, neg_cnt)
            total_valid_faces += int(np.sum(valid_f))

    all_ang = np.concatenate(grad_align_angles) if grad_align_angles else np.zeros(1)
    return {
        "loop_uv": loop_uv,
        "vert_v": vert_v.astype(np.float32),
        "metrics": {
            "flow_to_gradV_deg_p50": round(float(np.percentile(all_ang, 50)), 2),
            "flow_to_gradV_deg_p90": round(float(np.percentile(all_ang, 90)), 2),
            "flow_reversed_pct": round(float(np.mean(all_ang > 90.0) * 100.0), 2),
            "uv_foldover_pct": round(100.0 * foldover_count / max(1, total_valid_faces), 2),
        },
    }
