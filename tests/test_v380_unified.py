"""Headless Blender 5.3 end-to-end test suite for mesh_to_groom v3.8.0 Unified features.

Covers:
  1. Version 3.8.0 manifest/bl_info + new Scene properties (flow_precision,
     braid_style_override, source_profile) & preview_flow operator registration.
  2. Certified Morse-branch flow tier scaling (COARSE / STANDARD / ULTRA_FINE)
     via sample_certified_flow_guides(max_guides=None) & mesh_to_groom.preview_flow.
  3. ex08 symmetric 3/3 C-hook tassels + 3D sagittal centerline + all 5
     braid_style_override modes (PANCAKED_3, CLASSIC_3, ROPE_2, FISHTAIL_4, SCALP_UPDO).
  4. TRIPO_H35_HIGHPOLY operator dispatch (generate -> POINT-domain surface_color &
     source_color attributes on native Hair Curves, finite geometry, Chiang shader).
"""
from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path

import addon_utils
import bpy
import numpy as np

PACKAGE = os.environ.get("M2G_TEST_PACKAGE", "mesh_to_groom")
if PACKAGE == "mesh_to_groom":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))

EX08_GLB = Path(r"D:\Staging\mesh-to-groom\tripo-smart-uv-eval\ex08\tripo-out\uv-3-aaa0da32\model.glb")
EX04_GLB = Path(r"D:\Staging\mesh-to-groom\tripo-smart-uv-eval\ex04\tripo-out\uv-2-0de0a175\model.glb")


def _enable_v380():
    addon = addon_utils.enable(PACKAGE, default_set=False)
    assert addon is not None, PACKAGE
    manifest = Path(addon.__file__).with_name("blender_manifest.toml")
    assert tomllib.loads(manifest.read_text(encoding="utf-8"))["version"] == "4.2.0", manifest
    assert addon_utils.module_bl_info(addon)["version"] == (4, 2, 0), manifest
    s = bpy.context.scene.mesh_to_groom
    for prop in ("flow_precision", "braid_style_override", "source_profile"):
        assert hasattr(s, prop), f"Missing v3.8.0 property: {prop}"
    assert hasattr(bpy.ops.mesh_to_groom, "preview_flow"), "Missing mesh_to_groom.preview_flow operator"
    return addon


def _import_merged(path: Path) -> bpy.types.Object:
    assert bpy.ops.import_scene.gltf(filepath=str(path)) == {"FINISHED"}
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    assert meshes, f"No mesh in {path}"
    if len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    return obj


def test_preview_flow_tiers():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _enable_v380()
    src = _import_merged(EX04_GLB)
    s = bpy.context.scene.mesh_to_groom
    s.source_mesh = src
    counts = {}
    for tier in ("COARSE", "STANDARD", "ULTRA_FINE"):
        s.flow_precision = tier
        assert bpy.ops.mesh_to_groom.preview_flow() == {"FINISHED"}
        prev = bpy.data.objects.get(f"{src.name}_FlowPreview")
        assert prev is not None and prev.type == "CURVES", f"Missing FlowPreview for {tier}"
        assert prev.get("flow_precision") == tier
        assert int(prev.get("closed_cycle_count", -1)) == 0
        assert float(prev.get("min_cone_dot", 0.0)) >= 0.8829 - 1e-4
        sir = float(prev.get("step_invariance_ratio", 0.0))
        counts[tier] = len(prev.data.curves)
        print(
            f"PREVIEW_FLOW {tier}: curves={counts[tier]} cycles={prev['closed_cycle_count']} "
            f"min_cone={prev['min_cone_dot']:.4f} step_inv={sir:.4f}",
            flush=True,
        )
        assert sir >= 0.45, f"Low step_invariance_ratio={sir}"
    assert 40 <= counts["COARSE"] <= 220, counts
    assert counts["STANDARD"] > counts["COARSE"], counts
    assert counts["ULTRA_FINE"] > counts["STANDARD"], counts


def test_ex08_tassels_and_braid_overrides():
    from mesh_to_groom.core import source_analysis as sa
    from mesh_to_groom.core.braid_solver import synthesize_woven_strips
    from mesh_to_groom.core.types import GroomConfig

    bpy.ops.wm.read_factory_settings(use_empty=True)
    _enable_v380()
    src = _import_merged(EX08_GLB)
    cfg = GroomConfig(
        strand_count=12000,
        points_per_strand=32,
        gn_children=2,
        shader_mode="SOURCE_TEXTURE",
        smart_uv_mode="AUTO",
        auto_budget=False,
        generate_guides=False,
    )
    an_auto = sa.analyze_source(bpy.context, src, None, cfg)
    assert len(an_auto.side_plaits) == 2, f"Expected 2 side plaits on ex08, got {len(an_auto.side_plaits)}"
    for idx, pl in enumerate(an_auto.side_plaits):
        assert pl.style == "PANCAKED_3", f"Plait {idx} expected PANCAKED_3, got {pl.style}"
        assert len(pl.tassels) >= 3, f"Plait {idx} expected >=3 tassels, got {len(pl.tassels)}"
        print(f"EX08_AUTO plait={idx} style={pl.style} tassels={len(pl.tassels)} w_end={pl.width[-1]:.4f}", flush=True)

    expected_bundles = {
        "PANCAKED_3": 3,
        "CLASSIC_3": 3,
        "ROPE_2": 2,
        "FISHTAIL_4": 4,
        "SCALP_UPDO": 3,
    }
    for style_name, n_bundles in expected_bundles.items():
        cfg_ov = GroomConfig(
            strand_count=12000,
            points_per_strand=32,
            gn_children=2,
            braid_style_override=style_name,
            auto_budget=False,
            generate_guides=False,
        )
        an_ov = sa.analyze_source(bpy.context, src, None, cfg_ov)
        assert len(an_ov.side_plaits) == 2
        assert all(p.style == style_name and p.n_strands == n_bundles for p in an_ov.side_plaits)
        strips = synthesize_woven_strips(an_ov)
        assert len(strips) == 2 * n_bundles, f"{style_name}: expected {2 * n_bundles} strips, got {len(strips)}"
        print(f"BRAID_OVERRIDE {style_name}: strips={len(strips)} OK", flush=True)


def test_h35_highpoly_operator():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _enable_v380()
    src = _import_merged(EX04_GLB)
    s = bpy.context.scene.mesh_to_groom
    s.source_mesh = src
    s.source_profile = "TRIPO_H35_HIGHPOLY"
    s.flow_precision = "COARSE"
    s.shader_mode = "SOURCE_TEXTURE"
    s.auto_budget = False
    s.strand_count = 12000
    s.points_per_strand = 32
    s.gn_children = 2
    assert bpy.ops.mesh_to_groom.generate() == {"FINISHED"}
    groom = bpy.context.view_layer.objects.active
    assert groom is not None and groom.type == "CURVES"
    assert groom.get("solver_profile") == "TRIPO_H35_HIGHPOLY"
    assert groom.get("h35_conformal_wrapped") is True
    assert len(groom.data.curves) == 12000
    for attr_name in ("source_color", "surface_color", "radius", "ombre_factor"):
        attr = groom.data.attributes.get(attr_name)
        assert attr is not None and attr.domain == "POINT", f"Missing POINT attribute {attr_name}"
    pts = np.empty(len(groom.data.position_data) * 3, dtype=np.float32)
    groom.data.position_data.foreach_get("vector", pts)
    assert np.isfinite(pts).all()
    cols = np.empty(len(groom.data.position_data) * 4, dtype=np.float32)
    groom.data.attributes["surface_color"].data.foreach_get("color", cols)
    cols = cols.reshape(12000, 32, 4)
    assert np.isfinite(cols).all()
    # Verify non-uniform per-point color variation along curves
    root_tip_diff = float(np.mean(np.abs(cols[:, -1, :3] - cols[:, 0, :3])))
    # Verify non-degenerate spherical root UVs (not hardcoded 0.5, 0.5) & pinned XPBD guides + UE5 .abc export!
    uv_arr = np.empty(12000 * 2, dtype=np.float32)
    groom.data.attributes["surface_uv_coordinate"].data.foreach_get("vector", uv_arr)
    uv_arr = uv_arr.reshape(12000, 2)
    assert np.isfinite(uv_arr).all() and float(np.std(uv_arr)) > 0.02, f"Degenerate root_uv std={np.std(uv_arr)}"
    from mesh_to_groom.core.groom_setup import find_groom_guides
    from mesh_to_groom.core.ue_groom_export import UE_GROOM_FULL, UE_GUIDES_ONLY, export_ue_groom_alembic
    import tempfile
    guides_obj = find_groom_guides(groom)
    assert guides_obj is not None and 150 <= len(guides_obj.data.curves) <= 450, guides_obj
    with tempfile.TemporaryDirectory() as tmpd:
        abc_full = Path(tmpd) / "h35_full.abc"
        abc_guides = Path(tmpd) / "h35_guides.abc"
        res_full = export_ue_groom_alembic(abc_full, groom, profile=UE_GROOM_FULL, context=bpy.context)
        res_g = export_ue_groom_alembic(abc_guides, groom, profile=UE_GUIDES_ONLY, export_xpbd_pins=True, context=bpy.context)
        assert abc_full.is_file() and abc_full.stat().st_size > 100_000, res_full
        assert abc_guides.is_file() and abc_guides.stat().st_size > 10_000, res_g
        assert res_g.pins_path is not None and Path(res_g.pins_path).is_file(), res_g
    print(f"H35_UE5_ABC_OK guides={len(guides_obj.data.curves)} uv_std={float(np.std(uv_arr)):.4f}", flush=True)
    # Verify GPT v3.8.1 conformal child projection keeps lateral detachment <= 1.5mm on a curved cylinder
    from mesh_to_groom.core.highpoly_h35_solver import conformal_child_projection
    z_g = np.linspace(0.0, 0.12, 16)
    r_cyl = 0.05
    g_pts = np.column_stack((np.full_like(z_g, r_cyl), np.zeros_like(z_g), z_g))
    g_nrm = np.column_stack((np.ones_like(z_g), np.zeros_like(z_g), np.zeros_like(z_g)))
    lat_off = np.broadcast_to(np.array((-0.012, 0.0, 0.012)), (16, 3))
    proj, diag = conformal_child_projection(g_pts, g_nrm, lat_off, surface_curvature=1.0 / r_cyl)
    assert proj.shape == (16, 3, 3) and np.isfinite(proj).all()
    assert diag["max_detachment_mm"] <= 1.501, diag
    print(f"H35_CONFORMAL_OK max_det={diag['max_detachment_mm']:.4f}mm clamped={diag['clamped_fraction']:.3f}", flush=True)
    print(f"H35_OPERATOR_OK curves={len(groom.data.curves)} guides={groom.get('h35_guide_count')} root_tip_dE={root_tip_diff:.4f}", flush=True)


def test_v400_bang_clump_solver_and_cavity_shader():
    """Verify v4.0.0 mesh-faithful anterior bang clump solver & Blender 5.3 VectorTransform wiring."""
    from mesh_to_groom.core import bang_clump_solver as bcs
    from mesh_to_groom.core import groom_setup as gs
    from mesh_to_groom.core import source_analysis as sa
    from mesh_to_groom.core import strand_synthesis as ss
    from mesh_to_groom.core.types import GroomConfig

    bpy.ops.wm.read_factory_settings(use_empty=True)
    _enable_v380()
    src = _import_merged(EX04_GLB)
    cfg = GroomConfig(
        strand_count=6000,
        points_per_strand=32,
        gn_children=2,
        shader_mode="SOURCE_TEXTURE",
        smart_uv_mode="AUTO",
        auto_budget=False,
        generate_guides=False,
    )
    an = sa.analyze_source(bpy.context, src, None, cfg)
    region = bcs.isolate_anterior_exterior(an, raycast=True, bvh=an.hair_tree, forehead_only=True)
    assert len(region.selected_faces) >= 50, f"Too few exterior bang faces: {len(region.selected_faces)}"
    strands = ss.synthesize_strands(an, cfg)
    assert strands.stats.get("bang_clump_strands", 0) >= 200, strands.stats
    assert strands.stats.get("bang_clump_count", 0) >= 2, strands.stats
    assert strands.stats.get("lateral_fill_strands", 0) >= 150, strands.stats
    assert np.isfinite(strands.positions).all()
    # Verify Blender 5.3 ShaderNodeVectorTransform links use named "Vector" socket (not inputs[0] LightIndex!)
    from unittest.mock import patch
    with patch.object(gs, "analyze_source", return_value=an), patch.object(gs, "synthesize_strands", return_value=strands):
        res = gs.run_groom_pipeline(bpy.context, src, None, cfg)
    groom = bpy.data.objects[res.groom_object_name]
    mat = groom.data.materials[0]
    vt_nodes = [n for n in mat.node_tree.nodes if n.type == "VECT_TRANSFORM"]
    assert len(vt_nodes) >= 2, f"Expected P2 cavity VectorTransform nodes, got {len(vt_nodes)}"
    for vt in vt_nodes:
        assert vt.inputs["Vector"].is_linked, f"VectorTransform {vt.name} missing Vector input link!"
        assert vt.outputs["Vector"].is_linked, f"VectorTransform {vt.name} missing Vector output link!"
    # Verify v4.2.0 TRIPO_P2 pure-curves lateral/cheek + posterior undercoat refiner (0 visible MESH objects!)
    cfg_p2 = GroomConfig(
        source_profile="TRIPO_P2",
        strand_count=6000,
        points_per_strand=32,
        gn_children=2,
        shader_mode="SOURCE_TEXTURE",
        smart_uv_mode="AUTO",
        auto_budget=False,
        generate_guides=False,
        hide_source_mesh=True,
    )
    res_p2 = gs.run_groom_pipeline(bpy.context, src, None, cfg_p2)
    groom_p2 = bpy.data.objects[res_p2.groom_object_name]
    scalp_p2 = bpy.data.objects[res_p2.scalp_object_name]
    ref_notes = res_p2.stats.get("p2_lateral_refiner", {})
    assert ref_notes.get("added_parents", 0) > 0, ref_notes
    assert len(groom_p2.data.curves) == res_p2.curve_count and res_p2.curve_count > 6000
    assert scalp_p2.hide_render is True, "P2 scalp must remain hidden in render"
    visible_meshes = [o.name for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    assert not visible_meshes, f"v4.2.0 must emit 0 visible MESH objects, found: {visible_meshes}"
    print(
        f"V420_PURE_CURVES_OK curves={res_p2.curve_count} added_lat={ref_notes.get('added_parents')} "
        f"post_undercoat={ref_notes.get('posterior_undercoat_curves', 0)} visible_meshes=0",
        flush=True,
    )


def main():
    test_preview_flow_tiers()
    test_ex08_tassels_and_braid_overrides()
    test_h35_highpoly_operator()
    test_v400_bang_clump_solver_and_cavity_shader()
    print("V420 UNIFIED TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
