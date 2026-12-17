"""Milestone 1 Anti-Goodhart Fidelity Evaluator & Matched-Lighting RTX 4090 OptiX Renderer.

Evaluates Route C (B-First) surface preservation across all 12 unseen Tripo fixtures (ex01..ex12):
- Multi-budget quantitative sweep (8K, 10K, 12K tris):
  * Exact bidirectional point-to-triangle surface error (P50 / P95 / P99 as % of head width)
  * Thin-feature / extremity P95 error (top-15% high-curvature / small-component / tip vertices)
  * Topology health (welded non-manifold delta, degenerate tris, normal flip %, component retention)
  * Multi-view silhouette IoU across 5 views (front, back, left, right, top-3/4)
- Matched-lighting, matched-camera, matched-exposure RTX 4090 OptiX visual review boards:
  * Trio comparison on ex02, ex07, ex08, ex09: Original 35K | WLR M3.5 | M1 Preserved 10K
  * Full 12-model 4x3 boards: Clay Front, Textured Front, Clay Back, Clay Top-3/4
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(r"D:\Projects\Blender\mesh-to-groom")
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "addon"))
sys.dont_write_bytecode = True

import any_hair
from any_hair.core.card_setup import CardConfig, read_card_motion, run_cards_pipeline
from any_hair.core.types import GroomConfig
from prototype_surface_preserve import clean_and_weld_source, compute_feature_protection_weights, preserve_hair_mesh

IN_DIR = Path(
    r"C:\Users\baitouwuya\.gemini\antigravity\brain\57d13a38-f939-491b-9830-6a23a511ad4b\scratch\testset_pastel_ribbon_25\models_p2_35000_tri_retex_hair3v"
)
OUT_DIR = Path(r"D:\Projects\Blender\mesh-to-groom\tmp\m1_route_c")
ART_DIR = Path(r"C:\Users\baitouwuya\.gemini\antigravity\brain\9b4fc559-819c-4f2a-862e-1220b6db126a")
TMP_DIR = OUT_DIR / "_tmp_renders"
GLB_DIR = OUT_DIR / "glbs"
for d in (OUT_DIR, TMP_DIR, GLB_DIR):
    d.mkdir(parents=True, exist_ok=True)

FIXTURES = [f"ex{i:02d}" for i in range(1, 13)]
HERO_TRIO = ["ex02", "ex07", "ex08", "ex09"]
BUDGETS = [8000, 10000, 12000]
VISUAL_BUDGET = 10000


def setup_optix_render(scene: bpy.types.Scene, w: int, h: int, samples: int = 8) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs:
        for b in ("OPTIX", "CUDA"):
            try:
                prefs.preferences.compute_device_type = b
                devs = prefs.preferences.get_devices_for_type(b)
            except Exception:
                continue
            if any(d.type == b for d in devs):
                for d in devs:
                    d.use = (d.type == b)
                scene.cycles.device = "GPU"
                break
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = 0.0
    world = bpy.data.worlds.get("M1World") or bpy.data.worlds.new("M1World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.04, 0.045, 0.055, 1.0)
        bg.inputs[1].default_value = 0.85


def make_matched_clay_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("MatchedClayAO")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.62
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value = 0.08
    ao.inputs["Color"].default_value = (0.76, 0.75, 0.73, 1.0)
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.58
    mix.inputs["A"].default_value = (0.76, 0.75, 0.73, 1.0)
    nt.links.new(ao.outputs["AO"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_mask_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("MaskWhite")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_mat_copy(scene: bpy.types.Scene, obj: bpy.types.Object, mat: bpy.types.Material) -> bpy.types.Object:
    dup = obj.copy()
    dup.data = obj.data.copy()
    scene.collection.objects.link(dup)
    dup.data.materials.clear()
    dup.data.materials.append(mat)
    return dup


def add_ortho_rig(scene: bpy.types.Scene, center: np.ndarray, ortho_scale: float, view_dir: Vector) -> None:
    for o in list(bpy.data.objects):
        if o.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(o, do_unlink=True)
    vd = Vector(view_dir).normalized()
    up = Vector((0, 0, 1))
    if abs(vd.dot(up)) > 0.98:
        up = Vector((0, 1, 0))
    right = up.cross(vd).normalized()
    up2 = vd.cross(right).normalized()
    cd = bpy.data.cameras.new("Cam")
    cd.type = "ORTHO"
    cd.ortho_scale = ortho_scale
    cam = bpy.data.objects.new("Cam", cd)
    scene.collection.objects.link(cam)
    cam.location = Vector(center) + vd * max(ortho_scale * 3.5, 1.0)
    cam.rotation_euler = (-vd).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    for lname, (df, dr, du), eng in [("Key", (2.4, -1.2, 1.4), 16.0), ("Fill", (1.6, 1.8, 0.8), 9.5)]:
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy = eng * (ortho_scale / 0.45) ** 2
        ld.size = ortho_scale * 1.6
        lo = bpy.data.objects.new(lname, ld)
        scene.collection.objects.link(lo)
        lo.location = Vector(center) + (vd * df + right * dr + up2 * du) * (ortho_scale * 0.9)
        lo.rotation_euler = (Vector(center) - lo.location).to_track_quat("-Z", "Y").to_euler()


def load_rgba(p: Path) -> np.ndarray:
    im = bpy.data.images.load(str(p), check_existing=False)
    w, h = im.size
    a = np.array(im.pixels[:], dtype=np.float32).reshape(h, w, 4)
    bpy.data.images.remove(im)
    return a


def save_rgba(p: Path, arr: np.ndarray) -> None:
    h, w, _ = arr.shape
    im = bpy.data.images.new(p.name, width=w, height=h, alpha=True)
    im.pixels.foreach_set(arr.astype(np.float32).ravel())
    im.filepath_raw = str(p)
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)


def eval_geometry_fidelity(
    src_obj: bpy.types.Object,
    cand_obj: bpy.types.Object,
    ref_head_width: float,
    src_protect_weights: np.ndarray,
) -> dict:
    """Compute exact bidirectional surface error, thin-feature P95, and topology health via BVHTree."""
    bm_s = bmesh.new()
    bm_s.from_mesh(src_obj.data)
    bm_s.transform(src_obj.matrix_world)
    bmesh.ops.triangulate(bm_s, faces=bm_s.faces[:])
    bm_s.verts.ensure_lookup_table()
    bm_s.edges.ensure_lookup_table()
    bm_s.faces.ensure_lookup_table()
    bvh_s = BVHTree.FromBMesh(bm_s)

    bm_c = bmesh.new()
    bm_c.from_mesh(cand_obj.data)
    bm_c.transform(cand_obj.matrix_world)
    bmesh.ops.triangulate(bm_c, faces=bm_c.faces[:])
    bm_c.verts.ensure_lookup_table()
    bm_c.edges.ensure_lookup_table()
    bm_c.faces.ensure_lookup_table()
    bvh_c = BVHTree.FromBMesh(bm_c)

    # Source -> Candidate distances (verts + face centers)
    s2c_v = np.empty(len(bm_s.verts), dtype=np.float64)
    for i, v in enumerate(bm_s.verts):
        _, _, _, d = bvh_c.find_nearest(v.co)
        s2c_v[i] = d if d is not None else 0.0

    # Candidate -> Source distances + same-facing normal check (on thin double-walled strands,
    # check against the nearest same-sided source face or report true winding inversion)
    c2s_v = np.empty(len(bm_c.verts), dtype=np.float64)
    flipped = 0
    for i, f in enumerate(bm_c.faces):
        fc = f.calc_center_median()
        _, fn_s, _, _ = bvh_s.find_nearest(fc)
        if fn_s is not None and f.normal.dot(fn_s) < 0.0:
            # Double check via tiny offset along +f.normal to distinguish thin opposite wall from true flip
            _, fn_s2, _, _ = bvh_s.find_nearest(fc + f.normal * (ref_head_width * 0.002))
            if fn_s2 is not None and f.normal.dot(fn_s2) < 0.0:
                flipped += 1
    for i, v in enumerate(bm_c.verts):
        _, _, _, d = bvh_s.find_nearest(v.co)
        c2s_v[i] = d if d is not None else 0.0

    bidir = np.concatenate([s2c_v, c2s_v])
    scale_pct = 100.0 / max(ref_head_width, 1e-6)

    # Thin-feature / extremity P95: top 15% highest feature-protection vertices on source!
    if len(src_protect_weights) == len(s2c_v) and len(s2c_v) > 10:
        thr = float(np.percentile(src_protect_weights, 85))
        thin_d = s2c_v[src_protect_weights >= thr]
    else:
        thin_d = s2c_v

    # Topology health
    src_nm = sum(1 for e in bm_s.edges if not e.is_manifold and not e.is_boundary)
    cand_nm = sum(1 for e in bm_c.edges if not e.is_manifold and not e.is_boundary)
    cand_deg = sum(1 for f in bm_c.faces if f.calc_area() <= 1e-12)
    cand_be = sum(1 for e in bm_c.edges if e.is_boundary)
    src_be = sum(1 for e in bm_s.edges if e.is_boundary)

    # Component count
    def count_comps(bm_x: bmesh.types.BMesh) -> int:
        vis = set()
        n = 0
        for f in bm_x.faces:
            if f.index in vis:
                continue
            n += 1
            st = [f]
            vis.add(f.index)
            while st:
                cur = st.pop()
                for e in cur.edges:
                    for nf in e.link_faces:
                        if nf.index not in vis:
                            vis.add(nf.index)
                            st.append(nf)
        return n

    src_comps = count_comps(bm_s)
    cand_comps = count_comps(bm_c)
    cand_tris = len(bm_c.faces)
    bm_s.free()
    bm_c.free()

    return {
        "tris": int(cand_tris),
        "bidir_p50_pct": round(float(np.percentile(bidir, 50) * scale_pct), 4),
        "bidir_p95_pct": round(float(np.percentile(bidir, 95) * scale_pct), 4),
        "bidir_p99_pct": round(float(np.percentile(bidir, 99) * scale_pct), 4),
        "s2c_p95_pct": round(float(np.percentile(s2c_v, 95) * scale_pct), 4),
        "c2s_p95_pct": round(float(np.percentile(c2s_v, 95) * scale_pct), 4),
        "thin_feature_p95_pct": round(float(np.percentile(thin_d, 95) * scale_pct), 4),
        "thin_feature_p99_pct": round(float(np.percentile(thin_d, 99) * scale_pct), 4),
        "nonmanifold_edges": int(cand_nm),
        "nonmanifold_delta": int(cand_nm - src_nm),
        "boundary_edges": int(cand_be),
        "boundary_delta": int(cand_be - src_be),
        "degenerate_tris": int(cand_deg),
        "normal_flip_pct": round(100.0 * flipped / max(1, cand_tris), 3),
        "components_kept": f"{cand_comps}/{src_comps}",
    }


def render_silhouette_mask(scene: bpy.types.Scene, obj_mask: bpy.types.Object, pool: list[bpy.types.Object], out_p: Path) -> np.ndarray:
    for o in pool:
        o.hide_render = (o != obj_mask)
        o.hide_viewport = (o != obj_mask)
    prev_bg = scene.world.node_tree.nodes["Background"].inputs[0].default_value[:]
    prev_str = scene.world.node_tree.nodes["Background"].inputs[1].default_value
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.resolution_x = 256
    scene.render.resolution_y = 256
    scene.render.filepath = str(out_p)
    bpy.ops.render.render(write_still=True)
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = prev_bg
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = prev_str
    arr = load_rgba(out_p)
    return arr[:, :, 0] > 0.5


def iou_bool(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(inter / max(1, union))


def stitch_4x3(cells: list[np.ndarray], out_p: Path) -> None:
    rows = [np.concatenate(cells[r * 4:(r + 1) * 4], axis=1) for r in range(3)]
    save_rgba(out_p, np.concatenate(rows[::-1], axis=0))


def main() -> None:
    report = {}
    clay_front_cells, tex_front_cells, clay_back_cells, clay_top_cells = [], [], [], []
    trio_rows = []

    for ex in FIXTURES:
        glb = IN_DIR / f"{ex}_p2_35000_retex_hair3v.glb"
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if not hasattr(bpy.types.Scene, "any_hair"):
            any_hair.register()
        bpy.ops.import_scene.gltf(filepath=str(glb))
        hair_obj = max([o for o in bpy.data.objects if o.type == "MESH"], key=lambda o: len(o.data.polygons))
        for o in list(bpy.data.objects):
            if o != hair_obj and o.type == "MESH":
                bpy.data.objects.remove(o, do_unlink=True)

        clean_src, clean_stats = clean_and_weld_source(hair_obj, name=f"{ex}_CleanSrc")
        src_weights = compute_feature_protection_weights(clean_src)

        src_pts = np.array([tuple(clean_src.matrix_world @ v.co) for v in clean_src.data.vertices], dtype=np.float64)
        bmin, bmax = src_pts.min(0), src_pts.max(0)
        ctr = (bmin + bmax) * 0.5
        sc = float((bmax - bmin).max() * 1.24)
        # Reference head width ~ X/Y span of upper crown (top 35% Z of hair)
        z_hi = bmax[2] - 0.35 * (bmax[2] - bmin[2])
        crown_pts = src_pts[src_pts[:, 2] >= z_hi]
        ref_head_width = float(np.median(crown_pts.max(0)[:2] - crown_pts.min(0)[:2])) if len(crown_pts) > 20 else float((bmax - bmin)[:2].mean())

        # Evaluate 8K, 10K, 12K budgets
        budget_metrics = {}
        vis_obj = None
        for b in BUDGETS:
            cand, _, pstats = preserve_hair_mesh(
                hair_obj, target_tris=b, protect_factor=0.72, transfer_normals=True, clean_src_obj=clean_src
            )
            fm = eval_geometry_fidelity(clean_src, cand, ref_head_width, src_weights)
            budget_metrics[str(b)] = {**pstats, **fm}
            if b == VISUAL_BUDGET:
                vis_obj = cand
            else:
                bpy.data.objects.remove(cand, do_unlink=True)

        # Optionally generate WLR M3.5 ONLY on the 4 hero Trio fixtures for matched-lighting comparison!
        wlr_obj = None
        wlr_metrics = None
        if ex in HERO_TRIO:
            os.environ.pop("AH_WLR_SKIP_BASE", None)
            res_wlr = run_cards_pipeline(
                bpy.context, hair_obj, None, GroomConfig(),
                CardConfig(style="ANIME", triangle_budget=16000, profile="ARCH", atlas_resolution=1024),
            )
            wlr_obj = bpy.data.objects[res_wlr.object_name]
            wlr_metrics = eval_geometry_fidelity(clean_src, wlr_obj, ref_head_width, src_weights)

        # Matched-lighting, matched-camera, matched-material OptiX renders + 5-view Silhouette IoU
        scene = bpy.context.scene
        setup_optix_render(scene, 384, 384, samples=8)
        clay_mat = make_matched_clay_mat()
        mask_mat = make_mask_mat()

        fvec = Vector((1, 0, 0))
        rvec = Vector((0, 1, 0))
        up = Vector((0, 0, 1))
        views = {
            "front": (fvec * 0.88 - rvec * 0.45 + up * 0.10).normalized(),
            "back": (-fvec * 0.88 + rvec * 0.42 + up * 0.18).normalized(),
            "left": (-rvec * 0.98 + up * 0.15).normalized(),
            "right": (rvec * 0.98 + up * 0.15).normalized(),
            "top34": (fvec * 0.45 - rvec * 0.25 + up * 0.86).normalized(),
        }

        src_clay = make_mat_copy(scene, clean_src, clay_mat)
        vis_clay = make_mat_copy(scene, vis_obj, clay_mat)
        src_mask = make_mat_copy(scene, clean_src, mask_mat)
        vis_mask = make_mat_copy(scene, vis_obj, mask_mat)
        wlr_clay = make_mat_copy(scene, wlr_obj, clay_mat) if wlr_obj is not None else None
        wlr_mask = make_mat_copy(scene, wlr_obj, mask_mat) if wlr_obj is not None else None

        pool = [o for o in [hair_obj, clean_src, vis_obj, wlr_obj, src_clay, vis_clay, wlr_clay, src_mask, vis_mask, wlr_mask] if o is not None]

        # 5-view Silhouette IoU
        ious_m1 = {}
        ious_wlr = {}
        for vname, vdir in views.items():
            add_ortho_rig(scene, ctr, sc, vdir)
            m_src = render_silhouette_mask(scene, src_mask, pool, TMP_DIR / f"{ex}_ms_{vname}.png")
            m_vis = render_silhouette_mask(scene, vis_mask, pool, TMP_DIR / f"{ex}_mv_{vname}.png")
            ious_m1[vname] = round(iou_bool(m_src, m_vis), 4)
            if wlr_mask is not None:
                m_wlr = render_silhouette_mask(scene, wlr_mask, pool, TMP_DIR / f"{ex}_mw_{vname}.png")
                ious_wlr[vname] = round(iou_bool(m_src, m_wlr), 4)

        # High-quality matched-lighting 384x384 renders
        setup_optix_render(scene, 384, 384, samples=8)

        def render_one(obj: bpy.types.Object, vdir: Vector, tag: str) -> np.ndarray:
            add_ortho_rig(scene, ctr, sc, vdir)
            for o in pool:
                o.hide_render = (o != obj)
                o.hide_viewport = (o != obj)
            p = TMP_DIR / f"{ex}_{tag}.png"
            scene.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)
            return load_rgba(p)

        img_vis_clay_f = render_one(vis_clay, views["front"], "m1_clay_f")
        img_vis_tex_f = render_one(vis_obj, views["front"], "m1_tex_f")
        img_vis_clay_b = render_one(vis_clay, views["back"], "m1_clay_b")
        img_vis_clay_t = render_one(vis_clay, views["top34"], "m1_clay_t")

        clay_front_cells.append(img_vis_clay_f)
        tex_front_cells.append(img_vis_tex_f)
        clay_back_cells.append(img_vis_clay_b)
        clay_top_cells.append(img_vis_clay_t)

        if ex in HERO_TRIO:
            img_src_clay_f = render_one(src_clay, views["front"], "src_clay_f")
            img_wlr_clay_f = render_one(wlr_clay, views["front"], "wlr_clay_f")
            trio_rows.append(np.concatenate([img_src_clay_f, img_wlr_clay_f, img_vis_clay_f], axis=1))

        # Export preserved 10K GLB for downstream M2 reuse (ensure unhidden so selection works!)
        vis_obj.hide_viewport = False
        vis_obj.hide_render = False
        for o in bpy.data.objects:
            o.select_set(o == vis_obj)
        bpy.ops.export_scene.gltf(
            filepath=str(GLB_DIR / f"{ex}_preserved_10k.glb"),
            use_selection=True,
            export_format="GLB",
            export_normals=True,
            export_texcoords=True,
            export_materials="EXPORT",
        )

        report[ex] = {
            "ref_head_width": round(ref_head_width, 5),
            "clean_source": clean_stats,
            "budgets": budget_metrics,
            "m1_10k_silhouette_iou": ious_m1,
            "m1_10k_min_iou": min(ious_m1.values()),
            "wlr_m35_metrics": wlr_metrics,
            "wlr_m35_silhouette_iou": ious_wlr if ious_wlr else None,
        }
        m10 = budget_metrics[str(VISUAL_BUDGET)]
        print(
            f"M1 {ex}: tris={m10['out_tris']} | bidirP95={m10['bidir_p95_pct']}% | thinP95={m10['thin_feature_p95_pct']}% | "
            f"minIoU={min(ious_m1.values()):.4f} | flip={m10['normal_flip_pct']}% | comps={m10['components_kept']}",
            flush=True,
        )
        if wlr_metrics:
            print(
                f"  vs WLR M3.5 {ex}: tris={wlr_metrics['tris']} | bidirP95={wlr_metrics['bidir_p95_pct']}% | "
                f"thinP95={wlr_metrics['thin_feature_p95_pct']}% | minIoU={min(ious_wlr.values()):.4f}",
                flush=True,
            )

    # Save visual boards to BOTH tmp and artifact dir
    boards = {
        "m1_trio_ex02_07_08_09_matched_clay.png": np.concatenate(trio_rows[::-1], axis=0),
        "m1_preserved_12_clay_front_4x3.png": None,
        "m1_preserved_12_tex_front_4x3.png": None,
        "m1_preserved_12_clay_back_4x3.png": None,
        "m1_preserved_12_clay_top34_4x3.png": None,
    }
    save_rgba(OUT_DIR / "m1_trio_ex02_07_08_09_matched_clay.png", boards["m1_trio_ex02_07_08_09_matched_clay.png"])
    save_rgba(ART_DIR / "m1_trio_ex02_07_08_09_matched_clay.png", boards["m1_trio_ex02_07_08_09_matched_clay.png"])

    for fname, cells in [
        ("m1_preserved_12_clay_front_4x3.png", clay_front_cells),
        ("m1_preserved_12_tex_front_4x3.png", tex_front_cells),
        ("m1_preserved_12_clay_back_4x3.png", clay_back_cells),
        ("m1_preserved_12_clay_top34_4x3.png", clay_top_cells),
    ]:
        stitch_4x3(cells, OUT_DIR / fname)
        stitch_4x3(cells, ART_DIR / fname)

    (OUT_DIR / "m1_fidelity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("M1_FIDELITY_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
