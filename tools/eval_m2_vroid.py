"""Milestone 2 (Route C) End-to-End Evaluator & VRoid MToon Visual Benchmark.

Runs across all 12 M1 preserved 10K GLBs (ex01..ex12):
  1. Semantic VRoid region classification (hair_regions.py)
  2. Deterministic vs pure-CC0 AnyHair-Flow R2 longitudinal UV A/B benchmark (hair_flow_uv.py)
  3. Selective closed VRoid tube fitting with strict BVHTree auto-rejection (hair_tube_fit.py)
  4. RTX 4090 OptiX visual review boards:
     - m2_vroid_mtoon_12_front_4x3.png (All 12 models with VRoid MToon shader + R2 Angel-Ring!)
     - m2_vroid_mtoon_12_back_top_4x3.png (Top-3/4 VRoid MToon crown Angel-Ring continuity!)
     - m2_uv_flow_ab_hero_4x2.png (Deterministic vs R2 flow UV stripe + iso-V diagnostic on ex07/08/09/11)
     - m2_regions_12_front_4x3.png (Color-coded semantic region map across all 12 models)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(r"D:\Projects\Blender\mesh-to-groom")
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "addon"))
sys.dont_write_bytecode = True

from hair_flow_uv import (
    compute_deterministic_flow,
    compute_face_geometry,
    compute_r2_neural_flow,
    solve_flow_aligned_uv,
)
from hair_regions import REGION_NAMES, classify_hair_regions, estimate_head_frame
from hair_tube_fit import fit_and_validate_vroid_tube
from prototype_surface_preserve import preserve_hair_mesh

IN_DIR = Path(
    r"C:\Users\baitouwuya\.gemini\antigravity\brain\57d13a38-f939-491b-9830-6a23a511ad4b\scratch\testset_pastel_ribbon_25\models_p2_35000_tri_retex_hair3v"
)
OUT_DIR = Path(r"D:\Projects\Blender\mesh-to-groom\tmp\m2_route_c")
TMP_DIR = OUT_DIR / "_tmp_renders"
M2_GLB_DIR = OUT_DIR / "glbs"
ART_DIR = Path(r"C:\Users\baitouwuya\.gemini\antigravity\brain\9b4fc559-819c-4f2a-862e-1220b6db126a")
for d in (OUT_DIR, TMP_DIR, M2_GLB_DIR):
    d.mkdir(parents=True, exist_ok=True)

FIXTURES = [f"ex{i:02d}" for i in range(1, 13)]
AB_HEROES = ["ex07", "ex08", "ex09", "ex11"]


def setup_optix_render(scene: bpy.types.Scene, w: int = 384, h: int = 384, samples: int = 12) -> None:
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
    world = bpy.data.worlds.get("M2World") or bpy.data.worlds.new("M2World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.045, 0.050, 0.062, 1.0)
        bg.inputs[1].default_value = 0.90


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
    for lname, (df, dr, du), eng in [("Key", (2.4, -1.1, 1.5), 16.0), ("Fill", (1.6, 1.9, 0.7), 10.5)]:
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy = eng * (ortho_scale / 0.45) ** 2
        ld.size = ortho_scale * 1.7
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


def stitch_4x3(cells: list[np.ndarray], out_p: Path) -> None:
    rows = [np.concatenate(cells[r * 4:(r + 1) * 4], axis=1) for r in range(3)]
    save_rgba(out_p, np.concatenate(rows[::-1], axis=0))


def write_uv_layer(mesh: bpy.types.Mesh, name: str, loop_uv: np.ndarray) -> None:
    uv_layer = mesh.uv_layers.get(name) or mesh.uv_layers.new(name=name)
    flat = loop_uv.reshape(-1, 2)
    uv_layer.data.foreach_set("uv", flat.astype(np.float32).ravel())


def find_source_base_image(obj: bpy.types.Object) -> bpy.types.Image | None:
    for mat in obj.data.materials:
        if mat and mat.use_nodes and mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image is not None:
                    return node.image
    return None


def make_vroid_mtoon_mat(name: str, base_img: bpy.types.Image | None, src_uv_name: str, strand_uv_name: str) -> bpy.types.Material:
    """VRoid MToon-inspired anime hair shader:
    - Original Tripo hair color (UV0) + silky matte diffuse (no oily Tripo metallic glare!)
    - Longitudinal hair-strand fiber shading along VRoidStrandUV (UV1)
    - Iconic anime Angel-Ring highlight band driven by V in [0.22, 0.34] + jagged longitudinal U modulation
    - Soft valley AO + subtle Fresnel rim glow
    """
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.78
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.18
    bsdf.inputs["Metallic"].default_value = 0.0

    # UV0: Original color texture
    uv0 = nt.nodes.new("ShaderNodeUVMap")
    uv0.uv_map = src_uv_name
    if base_img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = base_img
        nt.links.new(uv0.outputs["UV"], tex.inputs["Vector"])
        base_col_socket = tex.outputs["Color"]
    else:
        rgb = nt.nodes.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = (0.72, 0.56, 0.48, 1.0)
        base_col_socket = rgb.outputs[0]

    # UV1: Flow-aligned VRoidStrandUV
    uv1 = nt.nodes.new("ShaderNodeUVMap")
    uv1.uv_map = strand_uv_name
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv1.outputs["UV"], sep.inputs["Vector"])

    # Longitudinal hair-strand micro-fibers: stretch U heavily (x28), keep V smooth (x1.5)
    comb_fiber = nt.nodes.new("ShaderNodeCombineXYZ")
    mul_u = nt.nodes.new("ShaderNodeMath")
    mul_u.operation = "MULTIPLY"
    mul_u.inputs[1].default_value = 26.0
    mul_v = nt.nodes.new("ShaderNodeMath")
    mul_v.operation = "MULTIPLY"
    mul_v.inputs[1].default_value = 1.6
    nt.links.new(sep.outputs["X"], mul_u.inputs[0])
    nt.links.new(sep.outputs["Y"], mul_v.inputs[0])
    nt.links.new(mul_u.outputs["Value"], comb_fiber.inputs["X"])
    nt.links.new(mul_v.outputs["Value"], comb_fiber.inputs["Y"])

    noise_fiber = nt.nodes.new("ShaderNodeTexNoise")
    noise_fiber.inputs["Scale"].default_value = 1.8
    noise_fiber.inputs["Detail"].default_value = 4.0
    noise_fiber.inputs["Roughness"].default_value = 0.55
    nt.links.new(comb_fiber.outputs["Vector"], noise_fiber.inputs["Vector"])

    # Subtle fiber luminance modulation [0.86, 1.12]
    fiber_map = nt.nodes.new("ShaderNodeMapRange")
    fiber_map.inputs["From Min"].default_value = 0.25
    fiber_map.inputs["From Max"].default_value = 0.78
    fiber_map.inputs["To Min"].default_value = 0.85
    fiber_map.inputs["To Max"].default_value = 1.13
    nt.links.new(noise_fiber.outputs["Fac"], fiber_map.inputs["Value"])

    # Root-to-tip gentle VRoid shading gradient (slightly richer root -> lighter tips)
    grad_map = nt.nodes.new("ShaderNodeMapRange")
    grad_map.inputs["From Min"].default_value = 0.0
    grad_map.inputs["From Max"].default_value = 1.0
    grad_map.inputs["To Min"].default_value = 0.88
    grad_map.inputs["To Max"].default_value = 1.08
    nt.links.new(sep.outputs["Y"], grad_map.inputs["Value"])

    fiber_x_grad = nt.nodes.new("ShaderNodeMath")
    fiber_x_grad.operation = "MULTIPLY"
    nt.links.new(fiber_map.outputs["Result"], fiber_x_grad.inputs[0])
    nt.links.new(grad_map.outputs["Result"], fiber_x_grad.inputs[1])

    # Valley Ambient Occlusion (crisp anime hair crease depth)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value = 0.075
    ao_pow = nt.nodes.new("ShaderNodeMath")
    ao_pow.operation = "POWER"
    ao_pow.inputs[1].default_value = 1.35
    nt.links.new(ao.outputs["AO"], ao_pow.inputs[0])

    ao_mix_fac = nt.nodes.new("ShaderNodeMapRange")
    ao_mix_fac.inputs["From Min"].default_value = 0.0
    ao_mix_fac.inputs["From Max"].default_value = 1.0
    ao_mix_fac.inputs["To Min"].default_value = 0.55
    ao_mix_fac.inputs["To Max"].default_value = 1.0
    nt.links.new(ao_pow.outputs["Value"], ao_mix_fac.inputs["Value"])

    shade_mul = nt.nodes.new("ShaderNodeMath")
    shade_mul.operation = "MULTIPLY"
    nt.links.new(fiber_x_grad.outputs["Value"], shade_mul.inputs[0])
    nt.links.new(ao_mix_fac.outputs["Result"], shade_mul.inputs[1])

    # Apply fiber + AO modulation to original Tripo base color
    col_mul = nt.nodes.new("ShaderNodeMix")
    col_mul.data_type = "RGBA"
    col_mul.blend_type = "MULTIPLY"
    col_mul.inputs["Factor"].default_value = 1.0
    nt.links.new(base_col_socket, col_mul.inputs["A"])
    nt.links.new(shade_mul.outputs["Value"], col_mul.inputs["B"])

    # Iconic VRoid Anime Angel-Ring Highlight Band around V ~ 0.27 with jagged longitudinal U noise!
    jitter = nt.nodes.new("ShaderNodeMapRange")
    jitter.inputs["From Min"].default_value = 0.2
    jitter.inputs["From Max"].default_value = 0.8
    jitter.inputs["To Min"].default_value = -0.045
    jitter.inputs["To Max"].default_value = 0.045
    nt.links.new(noise_fiber.outputs["Fac"], jitter.inputs["Value"])

    v_jit = nt.nodes.new("ShaderNodeMath")
    v_jit.operation = "ADD"
    nt.links.new(sep.outputs["Y"], v_jit.inputs[0])
    nt.links.new(jitter.outputs["Result"], v_jit.inputs[1])

    v_dist = nt.nodes.new("ShaderNodeMath")
    v_dist.operation = "SUBTRACT"
    v_dist.inputs[1].default_value = 0.27
    nt.links.new(v_jit.outputs["Value"], v_dist.inputs[0])

    v_abs = nt.nodes.new("ShaderNodeMath")
    v_abs.operation = "ABSOLUTE"
    nt.links.new(v_dist.outputs["Value"], v_abs.inputs[0])

    # Crisp soft-stepped anime highlight band
    ring_band = nt.nodes.new("ShaderNodeMapRange")
    ring_band.interpolation_type = "SMOOTHSTEP"
    ring_band.inputs["From Min"].default_value = 0.055
    ring_band.inputs["From Max"].default_value = 0.015
    ring_band.inputs["To Min"].default_value = 0.0
    ring_band.inputs["To Max"].default_value = 1.0
    nt.links.new(v_abs.outputs["Value"], ring_band.inputs["Value"])

    # Modulate Angel-Ring by upward/front facing normal & AO so it gleams on outer hair crown, not deep inner cavities
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    facing_inv = nt.nodes.new("ShaderNodeMath")
    facing_inv.operation = "SUBTRACT"
    facing_inv.inputs[0].default_value = 1.0
    nt.links.new(lw.outputs["Facing"], facing_inv.inputs[1])

    ring_ao = nt.nodes.new("ShaderNodeMath")
    ring_ao.operation = "MULTIPLY"
    nt.links.new(ring_band.outputs["Result"], ring_ao.inputs[0])
    nt.links.new(ao_pow.outputs["Value"], ring_ao.inputs[1])

    ring_strength = nt.nodes.new("ShaderNodeMath")
    ring_strength.operation = "MULTIPLY"
    ring_strength.inputs[1].default_value = 0.32
    nt.links.new(ring_ao.outputs["Value"], ring_strength.inputs[0])

    # Lift hair color cleanly toward pastel specular tint for the Angel-Ring (authentic MToon highlight!)
    ring_tint = nt.nodes.new("ShaderNodeMix")
    ring_tint.data_type = "RGBA"
    ring_tint.blend_type = "MIX"
    ring_tint.inputs["Factor"].default_value = 0.55
    ring_tint.inputs["B"].default_value = (1.0, 0.98, 0.96, 1.0)
    nt.links.new(base_col_socket, ring_tint.inputs["A"])

    col_final = nt.nodes.new("ShaderNodeMix")
    col_final.data_type = "RGBA"
    col_final.blend_type = "MIX"
    nt.links.new(ring_strength.outputs["Value"], col_final.inputs["Factor"])
    nt.links.new(col_mul.outputs["Result"], col_final.inputs["A"])
    nt.links.new(ring_tint.outputs["Result"], col_final.inputs["B"])

    nt.links.new(col_final.outputs["Result"], bsdf.inputs["Base Color"])
    if "Emission Color" in bsdf.inputs and "Emission Strength" in bsdf.inputs:
        nt.links.new(ring_tint.outputs["Result"], bsdf.inputs["Emission Color"])
        em_s = nt.nodes.new("ShaderNodeMath")
        em_s.operation = "MULTIPLY"
        em_s.inputs[1].default_value = 0.16
        nt.links.new(ring_ao.outputs["Value"], em_s.inputs[0])
        nt.links.new(em_s.outputs["Value"], bsdf.inputs["Emission Strength"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_uv_diagnostic_mat(name: str, strand_uv_name: str) -> bpy.types.Material:
    """Diagnostic material showing longitudinal U strand stripes + root-to-tip V color ramp + white Angel-Ring."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.72

    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = strand_uv_name
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])

    # Longitudinal stripes along U (sine wave)
    u_mul = nt.nodes.new("ShaderNodeMath")
    u_mul.operation = "MULTIPLY"
    u_mul.inputs[1].default_value = 37.699  # 6 cycles * 2*pi
    nt.links.new(sep.outputs["X"], u_mul.inputs[0])
    u_sin = nt.nodes.new("ShaderNodeMath")
    u_sin.operation = "SINE"
    nt.links.new(u_mul.outputs["Value"], u_sin.inputs[0])
    u_stripe = nt.nodes.new("ShaderNodeMapRange")
    u_stripe.inputs["From Min"].default_value = -1.0
    u_stripe.inputs["From Max"].default_value = 1.0
    u_stripe.inputs["To Min"].default_value = 0.72
    u_stripe.inputs["To Max"].default_value = 1.08
    nt.links.new(u_sin.outputs["Value"], u_stripe.inputs["Value"])

    # Root (warm gold) -> Mid (teal) -> Tip (deep indigo) color ramp + bright white Angel-Ring band at V=0.27
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    elts = ramp.color_ramp.elements
    elts[0].position = 0.0
    elts[0].color = (0.95, 0.45, 0.25, 1.0)
    elts[1].position = 1.0
    elts[1].color = (0.20, 0.35, 0.88, 1.0)
    e_ring1 = ramp.color_ramp.elements.new(0.24)
    e_ring1.color = (0.98, 0.98, 0.98, 1.0)
    e_ring2 = ramp.color_ramp.elements.new(0.30)
    e_ring2.color = (0.98, 0.98, 0.98, 1.0)
    e_mid = ramp.color_ramp.elements.new(0.55)
    e_mid.color = (0.22, 0.78, 0.65, 1.0)
    nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    nt.links.new(ramp.outputs["Color"], mix.inputs["A"])
    nt.links.new(u_stripe.outputs["Result"], mix.inputs["B"])

    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_region_id_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("RegionColorMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.68
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "region_col"
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value = 0.07
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.45
    nt.links.new(attr.outputs["Color"], mix.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


REGION_PALETTE = {
    0: (0.64, 0.58, 0.82, 1.0),  # CROWN_BASE (lavender)
    1: (0.35, 0.74, 0.94, 1.0),  # BANGS (sky blue)
    2: (0.28, 0.82, 0.54, 1.0),  # HANGING_LOCK (emerald)
    3: (0.96, 0.72, 0.24, 1.0),  # BRAID_OR_BUN (gold)
    4: (0.94, 0.44, 0.56, 1.0),  # TWIN_TAIL_MASS (coral pink)
}


def main() -> None:
    report = {}
    mtoon_front_cells, mtoon_top_cells, region_front_cells = [], [], []
    ab_hero_rows = []

    for ex in FIXTURES:
        glb = IN_DIR / f"{ex}_p2_35000_retex_hair3v.glb"
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(glb))
        raw_obj = max([o for o in bpy.data.objects if o.type == "MESH"], key=lambda o: len(o.data.polygons))
        for o in list(bpy.data.objects):
            if o != raw_obj and o.type == "MESH":
                bpy.data.objects.remove(o, do_unlink=True)
        hair_obj, clean_src, _ = preserve_hair_mesh(raw_obj, target_tris=10000, protect_factor=0.72, transfer_normals=True)
        bpy.data.objects.remove(raw_obj, do_unlink=True)
        bpy.data.objects.remove(clean_src, do_unlink=True)
        hair_obj.hide_viewport = False
        hair_obj.hide_render = False

        # Ensure triangulated & welded in world coordinates for exact graph & ONNX flow
        me = hair_obj.data
        verts = np.array([tuple(hair_obj.matrix_world @ v.co) for v in me.vertices], dtype=np.float64)
        tris = np.array([[p.vertices[0], p.vertices[1], p.vertices[2]] for p in me.polygons], dtype=np.int32)
        _, face_normals, _ = compute_face_geometry(verts, tris)

        head_center, skull_radius = estimate_head_frame(verts)
        bmin, bmax = verts.min(0), verts.max(0)
        ctr = (bmin + bmax) * 0.5
        sc = float((bmax - bmin).max() * 1.24)
        z_hi = bmax[2] - 0.35 * (bmax[2] - bmin[2])
        crown_pts = verts[verts[:, 2] >= z_hi]
        ref_head_width = float(np.median(crown_pts.max(0)[:2] - crown_pts.min(0)[:2])) if len(crown_pts) > 20 else float((bmax - bmin)[:2].mean())

        # 1) Semantic VRoid region classification
        reg = classify_hair_regions(verts, tris, face_normals, head_center, skull_radius, front_axis=1)

        # 2) Deterministic vs AnyHair-Flow R2 flow + longitudinal UV A/B benchmark
        det_flow = compute_deterministic_flow(verts, tris, head_center, skull_radius)
        r2_res = compute_r2_neural_flow(verts, tris, head_center, skull_radius, front_axis=1)

        uv_det = solve_flow_aligned_uv(verts, tris, det_flow, reg["comp_face_lists"], head_center, skull_radius)
        uv_r2 = solve_flow_aligned_uv(verts, tris, r2_res["flow"], reg["comp_face_lists"], head_center, skull_radius)

        # 3) Selective validated closed VRoid tube fitting (strict BVHTree auto-rejection!)
        tube_results = []
        for cid in reg["tube_candidates"]:
            flist = reg["comp_face_lists"][cid]
            tr = fit_and_validate_vroid_tube(
                verts, tris[flist], uv_r2["vert_v"], head_center, ref_head_width, max_bidir_p95_pct=1.20
            )
            tube_results.append({
                "cid": int(cid),
                "accepted": tr["accepted"],
                "bidir_p95_pct": tr.get("bidir_p95_pct"),
                "src_tris": tr.get("src_tris"),
                "tube_tris": tr.get("tube_tris"),
            })
        n_cand = len(tube_results)
        n_acc = sum(1 for t in tube_results if t["accepted"])

        # Attach UV layers + semantic region color attribute onto mesh (zero geometry cut!)
        src_uv_name = me.uv_layers[0].name if len(me.uv_layers) > 0 else "UVMap"
        write_uv_layer(me, "VRoidStrandUV_R2", uv_r2["loop_uv"])
        write_uv_layer(me, "VRoidStrandUV_Det", uv_det["loop_uv"])

        col_attr = me.color_attributes.new(name="region_col", type="BYTE_COLOR", domain="CORNER")
        reg_face = reg["face_region"]
        c_arr = np.empty((len(tris) * 3, 4), dtype=np.float32)
        for fi, rid in enumerate(reg_face):
            c_arr[fi * 3:(fi + 1) * 3] = REGION_PALETTE[int(rid)]
        col_attr.data.foreach_set("color", c_arr.ravel())

        # Export M2 GLB carrying source UV0 + VRoidStrandUV_R2 (UV1) + region attributes
        for o in bpy.data.objects:
            o.select_set(o == hair_obj)
        bpy.ops.export_scene.gltf(
            filepath=str(M2_GLB_DIR / f"{ex}_m2_vroid.glb"),
            use_selection=True,
            export_format="GLB",
            export_normals=True,
            export_texcoords=True,
            export_materials="EXPORT",
        )

        # 4) Render VRoid MToon + Region + R2-vs-Det UV diagnostic boards on RTX 4090 OptiX
        scene = bpy.context.scene
        setup_optix_render(scene, 384, 384, samples=12)
        base_img = find_source_base_image(hair_obj)

        mat_mtoon = make_vroid_mtoon_mat(f"VRoidMToon_{ex}", base_img, src_uv_name, "VRoidStrandUV_R2")
        mat_region = make_region_id_mat()

        fvec = Vector((1, 0, 0))
        rvec = Vector((0, 1, 0))
        up = Vector((0, 0, 1))
        vd_front = (fvec * 0.88 - rvec * 0.45 + up * 0.10).normalized()
        vd_top = (fvec * 0.45 - rvec * 0.25 + up * 0.86).normalized()

        def render_mat(mat: bpy.types.Material, vdir: Vector, tag: str) -> np.ndarray:
            hair_obj.data.materials.clear()
            hair_obj.data.materials.append(mat)
            add_ortho_rig(scene, ctr, sc, vdir)
            p = TMP_DIR / f"{ex}_{tag}.png"
            scene.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)
            return load_rgba(p)

        mtoon_front_cells.append(render_mat(mat_mtoon, vd_front, "mtoon_f"))
        mtoon_top_cells.append(render_mat(mat_mtoon, vd_top, "mtoon_t"))
        region_front_cells.append(render_mat(mat_region, vd_front, "region_f"))

        if ex in AB_HEROES:
            mat_det = make_uv_diagnostic_mat(f"UVDet_{ex}", "VRoidStrandUV_Det")
            mat_r2 = make_uv_diagnostic_mat(f"UVR2_{ex}", "VRoidStrandUV_R2")
            img_det = render_mat(mat_det, vd_front, "uv_det_f")
            img_r2 = render_mat(mat_r2, vd_front, "uv_r2_f")
            ab_hero_rows.append(np.concatenate([img_det, img_r2], axis=1))

        report[ex] = {
            "role_face_counts": reg["role_face_counts"],
            "r2_vs_det_flow_diff_deg_p50": r2_res["det_vs_r2_angle_p50"],
            "r2_vs_det_flow_diff_deg_p90": r2_res["det_vs_r2_angle_p90"],
            "r2_conf_p50": r2_res["r2_conf_p50"],
            "r2_cut_prob_high_frac": round(r2_res["cut_prob_high_frac"], 4),
            "uv_det_metrics": uv_det["metrics"],
            "uv_r2_metrics": uv_r2["metrics"],
            "selective_tubes": {"candidates": n_cand, "accepted": n_acc, "details": tube_results},
        }
        print(
            f"M2 {ex}: det_gradV={uv_det['metrics']['flow_to_gradV_deg_p50']}deg/fold={uv_det['metrics']['uv_foldover_pct']}% | "
            f"R2_gradV={uv_r2['metrics']['flow_to_gradV_deg_p50']}deg/fold={uv_r2['metrics']['uv_foldover_pct']}% | "
            f"diffP50={r2_res['det_vs_r2_angle_p50']}deg | tubes={n_acc}/{n_cand} | roles={reg['role_face_counts']}",
            flush=True,
        )

    # Save visual boards to BOTH tmp and artifact dir
    for fname, cells in [
        ("m2_vroid_mtoon_12_front_4x3.png", mtoon_front_cells),
        ("m2_vroid_mtoon_12_top34_4x3.png", mtoon_top_cells),
        ("m2_regions_12_front_4x3.png", region_front_cells),
    ]:
        stitch_4x3(cells, OUT_DIR / fname)
        stitch_4x3(cells, ART_DIR / fname)

    ab_board = np.concatenate(ab_hero_rows[::-1], axis=0)
    save_rgba(OUT_DIR / "m2_uv_flow_ab_hero_4x2.png", ab_board)
    save_rgba(ART_DIR / "m2_uv_flow_ab_hero_4x2.png", ab_board)

    (OUT_DIR / "m2_vroid_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("M2_VROID_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
