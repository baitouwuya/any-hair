"""Milestone 1 Anatomy Audit: Real VRoid CC0 VRM Hair Meshes + 12 Tripo Input GLBs.

Measures exact topology, watertightness, enclosed volume/thickness, transverse ring structure,
vertex vs geometric normals, UV monotonicity, base-hair vs locks, and VRM 0.x/1.0 SpringBone chains.
"""
from __future__ import annotations

import glob
import json
import math
import os
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load_glb(path: str | Path) -> tuple[dict, bytes]:
    with open(path, "rb") as f:
        magic, ver, length = struct.unpack("<III", f.read(12))
        if magic != 0x46546C67:
            raise ValueError(f"Not a GLB/VRM binary file: {path}")
        clen, ctype = struct.unpack("<II", f.read(8))
        gltf = json.loads(f.read(clen).decode("utf-8"))
        bin_data = b""
        if f.tell() < length:
            blen, btype = struct.unpack("<II", f.read(8))
            bin_data = f.read(blen)
    return gltf, bin_data


def read_accessor(gltf: dict, bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    dtype_map = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    dt = np.dtype(dtype_map[acc["componentType"]])
    nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
    count = acc["count"]
    stride = bv.get("byteStride", dt.itemsize * nc)
    if stride == dt.itemsize * nc:
        arr = np.frombuffer(bin_data, dtype=dt, count=count * nc, offset=off)
        return arr.reshape(count, nc) if nc > 1 else arr.copy()
    out = np.empty((count, nc), dtype=dt)
    for i in range(count):
        o = off + i * stride
        out[i] = np.frombuffer(bin_data, dtype=dt, count=nc, offset=o)
    return out[:, 0] if nc == 1 else out


def weld_vertices(pos: np.ndarray, tol: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    q = np.round(pos / tol).astype(np.int64)
    _, first_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return pos[first_idx], inv


def analyze_mesh_topology(pos: np.ndarray, idx: np.ndarray, nrm: np.ndarray | None, uv: np.ndarray | None) -> dict:
    tris = idx.reshape(-1, 3)
    # Raw edge stats
    raw_edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    raw_edges.sort(axis=1)
    _, raw_counts = np.unique(raw_edges, axis=0, return_counts=True)
    raw_boundary = int(np.sum(raw_counts == 1))
    raw_nonman = int(np.sum(raw_counts > 2))

    # Position-welded edge stats
    wpos, inv = weld_vertices(pos, tol=1e-4)
    wtris = inv[tris]
    valid_mask = (wtris[:, 0] != wtris[:, 1]) & (wtris[:, 1] != wtris[:, 2]) & (wtris[:, 2] != wtris[:, 0])
    wtris = wtris[valid_mask]
    wedges = np.concatenate([wtris[:, [0, 1]], wtris[:, [1, 2]], wtris[:, [2, 0]]], axis=0)
    wedges.sort(axis=1)
    uniq_e, wcounts = np.unique(wedges, axis=0, return_counts=True)
    w_boundary = int(np.sum(wcounts == 1))
    w_nonman = int(np.sum(wcounts > 2))

    # Connected components (welded)
    n_v = len(wpos)
    parent = np.arange(n_v, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in uniq_e:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    comp_tris = Counter(find(int(t[0])) for t in wtris)
    comp_sizes = sorted(comp_tris.values(), reverse=True)

    # Signed volume & surface area & thickness proxy
    v0 = wpos[wtris[:, 0]]
    v1 = wpos[wtris[:, 1]]
    v2 = wpos[wtris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = float(areas.sum())
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    bbox = wpos.max(0) - wpos.min(0)
    diag = float(np.linalg.norm(bbox))
    # Mean thickness proxy for closed shell: 2 * |V| / A (for a slab/tube of thickness t, 2V/A ~ t/2..t)
    equiv_thick = (2.0 * abs(signed_vol) / total_area) if total_area > 1e-12 else 0.0

    # Euler characteristic V - E + F (welded, only used vertices)
    used_v = len(np.unique(wtris))
    euler = used_v - len(uniq_e) + len(wtris)

    # Ring & normal & UV stats
    res = {
        "raw_verts": int(len(pos)),
        "welded_verts": int(used_v),
        "tris": int(len(wtris)),
        "components": int(len(comp_sizes)),
        "top5_comp_tris": comp_sizes[:5],
        "raw_boundary_edges": raw_boundary,
        "raw_nonmanifold_edges": raw_nonman,
        "welded_boundary_edges": w_boundary,
        "welded_nonmanifold_edges": w_nonman,
        "euler": int(euler),
        "signed_vol": signed_vol,
        "surface_area": total_area,
        "equiv_thickness": equiv_thick,
        "bbox_xyz": [round(float(x), 5) for x in bbox],
        "bbox_diag": round(diag, 5),
    }

    if nrm is not None:
        # Compare stored normals vs geometric face normals
        fn = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
        t_valid = tris[valid_mask]
        vn_avg = (nrm[t_valid[:, 0]] + nrm[t_valid[:, 1]] + nrm[t_valid[:, 2]]) / 3.0
        vn_avg = vn_avg / np.maximum(np.linalg.norm(vn_avg, axis=1, keepdims=True), 1e-12)
        dots = np.clip(np.einsum("ij,ij->i", fn, vn_avg), -1.0, 1.0)
        angles = np.degrees(np.arccos(dots))
        res["normal_vs_geom_deg_p50"] = round(float(np.percentile(angles, 50)), 2)
        res["normal_vs_geom_deg_p95"] = round(float(np.percentile(angles, 95)), 2)

    if uv is not None:
        u_span = float(uv[:, 0].max() - uv[:, 0].min())
        v_span = float(uv[:, 1].max() - uv[:, 1].min())
        # Check correlation between V and Y (vertical monotonicity)
        vy_corr = float(np.corrcoef(uv[:, 1], pos[:, 1])[0, 1]) if len(pos) > 3 and v_span > 1e-6 else 0.0
        # UV seam duplication ratio
        uv_dup_ratio = float(len(pos) / max(1, used_v))
        res["uv_u_range"] = [round(float(uv[:, 0].min()), 3), round(float(uv[:, 0].max()), 3)]
        res["uv_v_range"] = [round(float(uv[:, 1].min()), 3), round(float(uv[:, 1].max()), 3)]
        res["uv_v_vs_y_corr"] = round(vy_corr, 3)
        res["uv_seam_vert_ratio"] = round(uv_dup_ratio, 3)

    return res


def analyze_vrm_ring_profile(pos: np.ndarray, idx: np.ndarray, uv: np.ndarray | None) -> dict:
    """Measure transverse ring vertex count, longitudinal stations, and width/thickness ratio on a single VRoid lock."""
    wpos, inv = weld_vertices(pos, tol=1e-4)
    tris = inv[idx.reshape(-1, 3)]
    valid = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    tris = tris[valid]

    # Vertex degree distribution (a regular closed tube has interior degree=6 for triangulated quads, tips/caps have degree=N_ring)
    adj = defaultdict(set)
    for a, b, c in tris:
        adj[int(a)].update((int(b), int(c)))
        adj[int(b)].update((int(a), int(c)))
        adj[int(c)].update((int(a), int(b)))
    deg_hist = Counter(len(nb) for nb in adj.values())

    # If UV exists, group vertices by unique V stations (rounded) to inspect transverse rings directly!
    ring_info = {"deg_hist": dict(sorted(deg_hist.items()))}
    if uv is not None:
        v_quant = np.round(uv[:, 1], 4)
        uniq_v = np.unique(v_quant)
        ring_sizes = []
        aspect_ratios = []
        for vv in uniq_v:
            sel = np.where(v_quant == vv)[0]
            pts = np.unique(np.round(pos[sel], 4), axis=0)
            ring_sizes.append(len(pts))
            if len(pts) >= 4:
                ctr = pts.mean(0)
                c = pts - ctr
                _, s, _ = np.linalg.svd(c, full_matrices=False)
                # s[0] = width, s[1] = thickness (in ring plane), s[2] ~ 0
                if s[0] > 1e-6:
                    aspect_ratios.append(float(s[1] / s[0]))
        ring_info["v_stations"] = int(len(uniq_v))
        ring_info["ring_vert_counts_sample"] = ring_sizes[:5] + ring_sizes[-3:] if len(ring_sizes) > 8 else ring_sizes
        ring_info["ring_vert_count_mode"] = Counter(ring_sizes).most_common(1)[0][0] if ring_sizes else 0
        if aspect_ratios:
            ring_info["thickness_to_width_p50"] = round(float(np.median(aspect_ratios)), 3)
            ring_info["thickness_to_width_max"] = round(float(np.max(aspect_ratios)), 3)
    return ring_info


def audit_vrms() -> dict:
    vrm_paths = sorted(
        glob.glob(r"D:\Library\3D-Assets\Hair-Datasets\cleanroom-commercial\03_vroid_commercial\vroid-synth-presets\hair-*.vrm")
    )[:3]
    # Also check for any official Pixiv CC0 VRM samples
    official = sorted(
        glob.glob(r"D:\Library\3D-Assets\Hair-Datasets\cleanroom-commercial\03_vroid_commercial\**\*.vrm", recursive=True)
    )
    extra = [p for p in official if "vroid-synth-presets" not in p][:2]
    all_vrms = vrm_paths + extra

    report = {}
    for p in all_vrms:
        gltf, bin_data = load_glb(p)
        ext = gltf.get("extensions", {})
        vrm_ver = "VRM1.0" if "VRMC_vrm" in ext else ("VRM0.x" if "VRM" in ext else "glTF")
        spring_info = {}
        if "VRMC_springBone" in ext:
            sb = ext["VRMC_springBone"]
            springs = sb.get("springs", [])
            spring_info = {
                "spec": "VRMC_springBone-1.0",
                "num_springs": len(springs),
                "joint_counts": [len(s.get("joints", [])) for s in springs[:10]],
                "collider_groups": len(sb.get("colliderGroups", [])),
            }
        elif "VRM" in ext and "secondaryAnimation" in ext["VRM"]:
            sa = ext["VRM"]["secondaryAnimation"]
            bg = sa.get("boneGroups", [])
            spring_info = {
                "spec": "VRM0.x secondaryAnimation",
                "num_bone_groups": len(bg),
                "group_bones_counts": [len(g.get("bones", [])) for g in bg[:10]],
                "group_comments": [g.get("comment", "") for g in bg[:6]],
            }

        hair_meshes = [m for m in gltf.get("meshes", []) if "hair" in m.get("name", "").lower()]
        # Also inspect body/face meshes to check if Base Hair is painted on head scalp texture vs separate mesh
        all_mesh_names = [m.get("name", "") for m in gltf.get("meshes", [])]
        lock_stats = []
        ring_samples = []
        total_hair_tris = 0
        joints_used_set = set()
        for mi, m in enumerate(hair_meshes):
            for prim in m["primitives"]:
                pos = read_accessor(gltf, bin_data, prim["attributes"]["POSITION"])
                idx = read_accessor(gltf, bin_data, prim["indices"])
                nrm = read_accessor(gltf, bin_data, prim["attributes"]["NORMAL"]) if "NORMAL" in prim["attributes"] else None
                uv = read_accessor(gltf, bin_data, prim["attributes"]["TEXCOORD_0"]) if "TEXCOORD_0" in prim["attributes"] else None
                if "JOINTS_0" in prim["attributes"] and "WEIGHTS_0" in prim["attributes"]:
                    j0 = read_accessor(gltf, bin_data, prim["attributes"]["JOINTS_0"])
                    w0 = read_accessor(gltf, bin_data, prim["attributes"]["WEIGHTS_0"])
                    active_j = j0[w0 > 0.01]
                    joints_used_set.update(int(x) for x in np.unique(active_j))
                st = analyze_mesh_topology(pos, idx, nrm, uv)
                total_hair_tris += st["tris"]
                lock_stats.append(st)
                if len(ring_samples) < 5:
                    rp = analyze_vrm_ring_profile(pos, idx, uv)
                    rp["mesh"] = m.get("name", "")
                    rp["equiv_thickness"] = round(st["equiv_thickness"], 5)
                    rp["signed_vol"] = round(st["signed_vol"], 8)
                    rp["euler"] = st["euler"]
                    ring_samples.append(rp)

        n_locks = len(lock_stats)
        closed_manifold = sum(1 for s in lock_stats if s["welded_boundary_edges"] == 0 and s["welded_nonmanifold_edges"] == 0)
        pos_vol = sum(1 for s in lock_stats if abs(s["signed_vol"]) > 1e-9)
        med_thick = float(np.median([s["equiv_thickness"] for s in lock_stats])) if lock_stats else 0.0
        med_tris = int(np.median([s["tris"] for s in lock_stats])) if lock_stats else 0
        med_uv_corr = float(np.median([abs(s.get("uv_v_vs_y_corr", 0.0)) for s in lock_stats])) if lock_stats else 0.0
        med_nrm_deg = float(np.median([s.get("normal_vs_geom_deg_p50", 0.0) for s in lock_stats])) if lock_stats else 0.0
        report[Path(p).name] = {
            "vrm_version": vrm_ver,
            "total_meshes_in_file": len(all_mesh_names),
            "non_hair_meshes": [n for n in all_mesh_names if "hair" not in n.lower()][:8],
            "hair_mesh_count": len(hair_meshes),
            "hair_prim_count": n_locks,
            "total_hair_tris": total_hair_tris,
            "median_tris_per_prim": med_tris,
            "closed_manifold_prims": f"{closed_manifold}/{n_locks}",
            "nonzero_enclosed_volume_prims": f"{pos_vol}/{n_locks}",
            "median_equiv_thickness_m": round(med_thick, 5),
            "median_abs_uv_v_vs_y_corr": round(med_uv_corr, 3),
            "median_normal_vs_geom_deg": round(med_nrm_deg, 2),
            "unique_skin_joints_on_hair": len(joints_used_set),
            "spring_bone": spring_info,
            "sample_lock_rings": ring_samples,
        }
    return report


def audit_tripo_12() -> dict:
    in_dir = Path(
        r"C:\Users\baitouwuya\.gemini\antigravity\brain\57d13a38-f939-491b-9830-6a23a511ad4b\scratch\testset_pastel_ribbon_25\models_p2_35000_tri_retex_hair3v"
    )
    out = {}
    for i in range(1, 13):
        ex = f"ex{i:02d}"
        glb = in_dir / f"{ex}_p2_35000_retex_hair3v.glb"
        gltf, bin_data = load_glb(glb)
        # Find main mesh
        best_prim = None
        best_tris = -1
        for m in gltf.get("meshes", []):
            for prim in m["primitives"]:
                idx = read_accessor(gltf, bin_data, prim["indices"])
                if len(idx) // 3 > best_tris:
                    best_tris = len(idx) // 3
                    best_prim = prim
        pos = read_accessor(gltf, bin_data, best_prim["attributes"]["POSITION"])
        idx = read_accessor(gltf, bin_data, best_prim["indices"])
        nrm = read_accessor(gltf, bin_data, best_prim["attributes"]["NORMAL"]) if "NORMAL" in best_prim["attributes"] else None
        uv = read_accessor(gltf, bin_data, best_prim["attributes"]["TEXCOORD_0"]) if "TEXCOORD_0" in best_prim["attributes"] else None
        out[ex] = analyze_mesh_topology(pos, idx, nrm, uv)
    return out


def main() -> None:
    out_dir = Path(r"D:\Projects\Blender\mesh-to-groom\tmp\m1_route_c")
    out_dir.mkdir(parents=True, exist_ok=True)
    vrm_rep = audit_vrms()
    tripo_rep = audit_tripo_12()
    full = {"vrm_anatomy": vrm_rep, "tripo_12_anatomy": tripo_rep}
    out_json = out_dir / "m1_anatomy_audit.json"
    out_json.write_text(json.dumps(full, indent=2), encoding="utf-8")

    print("=== REAL VROID VRM ANATOMY ===")
    for k, v in vrm_rep.items():
        print(
            f"  {k} ({v['vrm_version']}): hair_prims={v['hair_prim_count']}, tris={v['total_hair_tris']} (med={v['median_tris_per_prim']}), "
            f"closed_manifold={v['closed_manifold_prims']}, vol>0={v['nonzero_enclosed_volume_prims']}, "
            f"med_thick={v['median_equiv_thickness_m']}m, uv_V_corr={v['median_abs_uv_v_vs_y_corr']}, "
            f"nrm_vs_geom={v['median_normal_vs_geom_deg']}deg, joints={v['unique_skin_joints_on_hair']}"
        )
        print(f"    spring_bone={v['spring_bone']}")
        for rs in v["sample_lock_rings"][:2]:
            print(f"    sample={rs}")

    print("\n=== 12 TRIPO INPUT GLB ANATOMY ===")
    for ex, s in tripo_rep.items():
        print(
            f"  {ex}: rawV={s['raw_verts']}->weldV={s['welded_verts']}, tris={s['tris']}, comps={s['components']} (top={s['top5_comp_tris'][:3]}), "
            f"rawBE={s['raw_boundary_edges']}->weldBE={s['welded_boundary_edges']}, weldNM={s['welded_nonmanifold_edges']}, "
            f"vol={s['signed_vol']:.6f}, thick={s['equiv_thickness']:.5f}, uv_dup={s.get('uv_seam_vert_ratio')}"
        )


if __name__ == "__main__":
    main()
