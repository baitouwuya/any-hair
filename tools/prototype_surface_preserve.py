"""Milestone 1 (Route C, B-First): Feature-Constrained Surface-Preserving Hair Retopology Prototype.

Runs inside Blender 5.3+ (importable module or standalone CLI).
Welds Tripo UV-seam vertex duplicates cleanly while preserving loop UVs, prunes floating dust,
protects thin strands / tips / braid lobes / high-curvature ridges via weighted QEM collapse,
and transfers smooth custom loop normals from the full-resolution source sculpt.
"""
from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy
import numpy as np


def _set_smooth_shading(mesh: bpy.types.Mesh) -> None:
    n_polys = len(mesh.polygons)
    if n_polys > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * n_polys)
    mesh.update()


def clean_and_weld_source(src_obj: bpy.types.Object, name: str = "CleanSource") -> tuple[bpy.types.Object, dict]:
    """Weld coincident UV-seam vertices, prune tiny floating dust (<12 tris & <0.05% area), fix normals."""
    dup = src_obj.copy()
    dup.data = src_obj.data.copy()
    dup.name = name
    bpy.context.collection.objects.link(dup)

    bm = bmesh.new()
    bm.from_mesh(dup.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    raw_verts = len(bm.verts)
    raw_tris = sum(max(1, len(f.verts) - 2) for f in bm.faces)

    coords = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    diag = float(np.linalg.norm(coords.max(0) - coords.min(0))) if len(coords) else 1.0
    weld_dist = max(diag * 1e-4, 1e-6)

    # Weld coincident vertices while Blender preserves per-loop UVs automatically
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=weld_dist)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])

    # Remove degenerate zero-area faces
    deg_faces = [f for f in bm.faces if f.calc_area() <= 1e-12]
    if deg_faces:
        bmesh.ops.delete(bm, geom=deg_faces, context="FACES")

    # Prune tiny floating dust islands (<12 tris AND <0.05% total surface area)
    bm.faces.ensure_lookup_table()
    total_area = sum(f.calc_area() for f in bm.faces)
    visited = set()
    dust_faces = []
    comp_count = 0
    kept_comp_tris = []
    for f in bm.faces:
        if f.index in visited:
            continue
        stack = [f]
        comp = []
        visited.add(f.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.edges:
                for nf in e.link_faces:
                    if nf.index not in visited:
                        visited.add(nf.index)
                        stack.append(nf)
        c_area = sum(cf.calc_area() for cf in comp)
        if len(comp) < 12 and c_area < total_area * 0.0005:
            dust_faces.extend(comp)
        else:
            comp_count += 1
            kept_comp_tris.append(len(comp))

    if dust_faces:
        bmesh.ops.delete(bm, geom=dust_faces, context="FACES")
    loose_verts = [v for v in bm.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

    # IMPORTANT: Do NOT run blind recalc_face_normals on open/non-manifold Tripo shells!
    # Tripo source GLBs already carry consistent outward winding; recalc_face_normals inverts open strips.
    bm.normal_update()

    bm.to_mesh(dup.data)
    bm.free()
    _set_smooth_shading(dup.data)

    stats = {
        "raw_verts": raw_verts,
        "raw_tris": raw_tris,
        "welded_verts": len(dup.data.vertices),
        "welded_tris": len(dup.data.polygons),
        "dust_faces_removed": len(dust_faces),
        "kept_components": comp_count,
        "bbox_diag": diag,
    }
    return dup, stats


def compute_feature_protection_weights(mesh_obj: bpy.types.Object) -> np.ndarray:
    """Compute per-vertex [0, 1] feature protection weights (1.0 = protect strongly during decimation).

    Protects:
    - Sharp ridges & deep lock valleys (high dihedral angles: braid lobes, bow folds, bang creases)
    - High Gaussian curvature / pointed lock tips (ex02 side-locks, ex07 split C-curls, ex09 ringlets)
    - Small non-dust geometric components (isolated side-locks, bows, ringlets)
    - True welded boundary edges (open hairline rims / detached cuffs)
    """
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    n_v = len(bm.verts)
    if n_v == 0:
        bm.free()
        return np.zeros(0, dtype=np.float32)

    # 1) Component sizes per vertex (protect small distinct locks/ribbons/bows!)
    comp_id = np.full(n_v, -1, dtype=np.int32)
    comp_sizes = []
    for v in bm.verts:
        if comp_id[v.index] >= 0:
            continue
        cid = len(comp_sizes)
        stack = [v]
        comp_id[v.index] = cid
        cnt = 0
        while stack:
            cur = stack.pop()
            cnt += 1
            for e in cur.link_edges:
                ov = e.other_vert(cur)
                if comp_id[ov.index] < 0:
                    comp_id[ov.index] = cid
                    stack.append(ov)
        comp_sizes.append(cnt)
    max_comp = max(comp_sizes) if comp_sizes else 1

    # 2) Per-vertex dihedral ridge/valley score, Gaussian curvature tip score, local edge density, boundary
    ridge = np.zeros(n_v, dtype=np.float32)
    tip_curv = np.zeros(n_v, dtype=np.float32)
    avg_elen = np.zeros(n_v, dtype=np.float32)
    is_boundary = np.zeros(n_v, dtype=np.float32)

    for v in bm.verts:
        vi = v.index
        max_ang = 0.0
        esum = 0.0
        ecnt = 0
        for e in v.link_edges:
            esum += e.calc_length()
            ecnt += 1
            if e.is_boundary or len(e.link_faces) != 2:
                is_boundary[vi] = 1.0
            else:
                ang = e.calc_face_angle(0.0)
                if ang > max_ang:
                    max_ang = ang
        ridge[vi] = min(1.0, max_ang / (math.pi * 0.42))
        avg_elen[vi] = esum / max(1, ecnt)

        # Discrete angle defect |2*pi - sum(face corner angles)| peaks at pointed tips & braid bumps
        ang_sum = 0.0
        for l in v.link_loops:
            ang_sum += l.calc_angle()
        defect = abs(2.0 * math.pi - ang_sum) if is_boundary[vi] < 0.5 else abs(math.pi - ang_sum)
        tip_curv[vi] = min(1.0, defect / (math.pi * 0.45))

    med_elen = float(np.median(avg_elen)) if n_v else 1.0
    fine_detail = np.clip((med_elen / np.maximum(avg_elen, 1e-7) - 0.85) * 0.65, 0.0, 1.0)

    # Small/medium distinct components (e.g. ex02 side-locks, ex08 braid strands, ex09 ringlets, ex10 bow)
    comp_boost = np.zeros(n_v, dtype=np.float32)
    for i in range(n_v):
        csz = comp_sizes[comp_id[i]]
        rel = csz / max(1, max_comp)
        if rel < 0.25:
            comp_boost[i] = float(np.clip(0.35 + 0.55 * (1.0 - rel / 0.25), 0.0, 0.90))

    # Combine smoothly into [0, 1] protection weight
    w = np.maximum.reduce([
        0.95 * is_boundary,
        0.85 * tip_curv,
        0.75 * ridge,
        0.55 * fine_detail,
        0.65 * comp_boost,
    ])

    # 1-hop max-blend diffusion so vertices right next to tips/creases also keep smooth bevel support
    w_diff = w.copy()
    for v in bm.verts:
        vi = v.index
        nb_max = w[vi]
        for e in v.link_edges:
            ov = e.other_vert(v).index
            if w[ov] > nb_max:
                nb_max = w[ov]
        w_diff[vi] = max(w[vi], 0.60 * nb_max)

    bm.free()
    return np.clip(w_diff, 0.0, 1.0).astype(np.float32)


def preserve_hair_mesh(
    src_obj: bpy.types.Object,
    target_tris: int = 10000,
    protect_factor: float = 0.72,
    transfer_normals: bool = True,
    clean_src_obj: bpy.types.Object | None = None,
) -> tuple[bpy.types.Object, bpy.types.Object, dict]:
    """Generate a feature-constrained, surface-preserving low-poly VRoid-budget hair mesh."""
    if clean_src_obj is None:
        clean_src_obj, clean_stats = clean_and_weld_source(src_obj, name=f"{src_obj.name}_CleanSrc")
    else:
        clean_stats = {
            "welded_verts": len(clean_src_obj.data.vertices),
            "welded_tris": len(clean_src_obj.data.polygons),
        }

    out_obj = clean_src_obj.copy()
    out_obj.data = clean_src_obj.data.copy()
    out_obj.name = f"{src_obj.name}_Preserved_{target_tris}"
    bpy.context.collection.objects.link(out_obj)

    cur_tris = len(out_obj.data.polygons)
    weights = compute_feature_protection_weights(out_obj)

    vg = out_obj.vertex_groups.new(name="ah_protect")
    for idx, val in enumerate(weights):
        vg.add([idx], float(val), "REPLACE")

    if cur_tris > target_tris:
        ratio = max(0.05, min(1.0, float(target_tris) / float(cur_tris)))
        mod = out_obj.modifiers.new("FeatureDecimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        mod.vertex_group = "ah_protect"
        # Empirically verified in Blender 5.3: invert_vertex_group=True PRESERVES weight=1 vertices!
        mod.invert_vertex_group = True
        mod.vertex_group_factor = protect_factor
        mod.use_collapse_triangulate = True

        deps = bpy.context.evaluated_depsgraph_get()
        eval_obj = out_obj.evaluated_get(deps)
        new_mesh = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=deps)
        out_obj.modifiers.clear()
        old_data = out_obj.data
        out_obj.data = new_mesh
        bpy.data.meshes.remove(old_data)

    # Post-cleanup: remove degenerate zero-area faces while PRESERVING consistent source winding
    bm = bmesh.new()
    bm.from_mesh(out_obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    deg = [f for f in bm.faces if f.calc_area() <= 1e-12]
    if deg:
        bmesh.ops.delete(bm, geom=deg, context="FACES")
    bm.normal_update()
    bm.to_mesh(out_obj.data)
    bm.free()
    _set_smooth_shading(out_obj.data)

    # Transfer smooth custom loop normals from the full 35K welded source onto the preserved low-poly mesh,
    # using same-facing nearest-normal projection (POLYINTERP_LNORPROJ) + safe hemisphere clamp so thin
    # double-walled strands never borrow an opposite-side back-face normal (which causes Cycles black patches).
    if transfer_normals:
        geom_normals = np.array([l.normal[:] for l in out_obj.data.loops], dtype=np.float32)
        if len(geom_normals) == 0:
            out_obj.data.update()
        dt = out_obj.modifiers.new("TransferNormals", "DATA_TRANSFER")
        dt.object = clean_src_obj
        dt.use_loop_data = True
        dt.data_types_loops = {"CUSTOM_NORMAL"}
        dt.loop_mapping = "POLYINTERP_LNORPROJ"
        dt.use_max_distance = True
        dt.max_distance = max(clean_stats.get("bbox_diag", 1.0) * 0.02, 1e-4)
        deps = bpy.context.evaluated_depsgraph_get()
        eval_obj = out_obj.evaluated_get(deps)
        baked_mesh = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=deps)
        out_obj.modifiers.clear()
        old_data = out_obj.data
        out_obj.data = baked_mesh
        bpy.data.meshes.remove(old_data)

        # Hemisphere safety guard: if any transferred loop normal opposes its geometric face normal,
        # replace it with the clean smooth vertex normal so zero Cycles shadow-terminator black spots occur.
        me = out_obj.data
        n_loops = len(me.loops)
        if n_loops > 0:
            loop_nrm = np.empty(n_loops * 3, dtype=np.float32)
            me.loops.foreach_get("normal", loop_nrm)
            loop_nrm = loop_nrm.reshape(n_loops, 3)

            poly_nrm = np.empty((len(me.polygons), 3), dtype=np.float32)
            for pi, p in enumerate(me.polygons):
                poly_nrm[pi] = p.normal[:]
            vert_nrm = np.empty((len(me.vertices), 3), dtype=np.float32)
            for vi, v in enumerate(me.vertices):
                vert_nrm[vi] = v.normal[:]

            safe_nrm = loop_nrm.copy()
            for pi, p in enumerate(me.polygons):
                pn = poly_nrm[pi]
                for li in p.loop_indices:
                    ln = safe_nrm[li]
                    if float(np.dot(ln, pn)) < 0.15:
                        vn = vert_nrm[me.loops[li].vertex_index]
                        safe_nrm[li] = vn if float(np.dot(vn, pn)) >= 0.15 else pn
                    norm_len = float(np.linalg.norm(safe_nrm[li]))
                    if norm_len > 1e-6:
                        safe_nrm[li] /= norm_len
                    else:
                        safe_nrm[li] = pn
            me.normals_split_custom_set(safe_nrm.tolist())
            me.update()

    stats = {
        **clean_stats,
        "target_tris": int(target_tris),
        "out_verts": len(out_obj.data.vertices),
        "out_tris": len(out_obj.data.polygons),
        "protect_factor": protect_factor,
        "high_protect_vert_pct": round(float(np.mean(weights >= 0.6) * 100.0), 2) if len(weights) else 0.0,
    }
    return out_obj, clean_src_obj, stats
