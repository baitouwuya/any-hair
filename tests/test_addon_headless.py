"""Headless end-to-end tests for either Mesh to Groom install in Blender 5.3."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import struct
import sys
import tempfile
import tomllib
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import addon_utils
import bpy
import numpy as np
from mathutils import Matrix
from mathutils.kdtree import KDTree

BUNNY_GLB = Path(r"D:\Projects\Blender\bunny-bob-groom\input\Bunny-Bob-P2.glb")
BLUE_GLB = Path(r"D:\Projects\Blender\mesh-to-groom\tests\fixtures\blue_hair_3d_model.glb")
FLAGSHIP = Path(r"D:\Output\3D\Blue-Hair-Groom")
TEST_WORK = Path(r"D:\Staging\mesh-to-groom\TestSet-12\work")
TEST_SCRATCH = Path(os.environ.get("M2G_TEST_SCRATCH", TEST_WORK.parent.parent))
TWIN_GLB = Path(os.environ.get("M2G_TEST_TWIN_GLB", r"D:\Output\3D\Blonde-Twintails-Groom\Blonde_Twintails_P2.glb"))
BUN_BRAID_GLB = Path(os.environ.get("M2G_TEST_UPDO_GLB", r"D:\Output\3D\Bun-Braid-Groom\Bun_Braid_P2.glb"))
PACKAGE = os.environ.get("M2G_TEST_PACKAGE", "mesh_to_groom")
sys.path.insert(0, str(Path(__file__).resolve().parent))
if PACKAGE == "mesh_to_groom":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))


def _enable_installed_extension() -> None:
    addon = addon_utils.enable(PACKAGE, default_set=False)
    assert addon is not None, PACKAGE
    manifest = Path(addon.__file__).with_name("blender_manifest.toml")
    assert tomllib.loads(manifest.read_text(encoding="utf-8"))["version"] == "4.2.0", manifest
    assert addon_utils.module_bl_info(addon)["version"] == (4, 2, 0), manifest
    print(f"TEST ADDON {manifest.parent}", flush=True)
    assert hasattr(bpy.context.scene, "mesh_to_groom"), "Extension PropertyGroup did not register on Scene"


def _eval_curves_world(groom_obj: bpy.types.Object) -> np.ndarray:
    deps = bpy.context.evaluated_depsgraph_get()
    ev = groom_obj.evaluated_get(deps)
    pts = np.empty(len(ev.data.position_data) * 3, dtype=np.float32)
    ev.data.position_data.foreach_get("vector", pts)
    pts = pts.reshape(len(ev.data.curves), -1, 3)
    mw = np.asarray(ev.matrix_world, dtype=np.float64)
    return pts @ mw[:3, :3].T + mw[:3, 3]


def test_case_a_raw_glb() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _enable_installed_extension()

    assert bpy.ops.mesh_to_groom.import_mesh(filepath=str(BUNNY_GLB)) == {"FINISHED"}
    s = bpy.context.scene.mesh_to_groom
    assert s.source_mesh is not None
    assert bpy.ops.mesh_to_groom.apply_preset(preset="LIGHT") == {"FINISHED"}
    assert s.strand_count == 20000
    s.front_axis = "AUTO"

    assert bpy.ops.mesh_to_groom.generate() == {"FINISHED"}
    assert "POS_X" in s.last_summary, f"Unexpected summary: {s.last_summary}"

    groom = bpy.context.view_layer.objects.active
    assert groom is not None and groom.type == "CURVES"
    assert len(groom.data.curves) == 20000, f"Expected 20000 parent curves, got {len(groom.data.curves)}"
    assert "ombre_factor" in groom.data.attributes, "Missing ombre_factor attribute on groom"
    assert bpy.data.objects.get("Accessories | Headwear & Ears") is None, "Bunny Bob must have 0 separated accessories"
    scalp = bpy.data.objects.get("Scalp | UV Surface")
    assert scalp is not None and not scalp.hide_render and len(scalp.data.materials) >= 1, (
        "Standalone groom must render matte Scalp | UV Surface cap"
    )
    pts_w = _eval_curves_world(groom)
    assert pts_w.shape == (20000 * s.gn_children, 24, 3), f"Unexpected evaluated shape: {pts_w.shape}"
    assert np.isfinite(pts_w).all()

    # Test GN live modifier properties in Blender 5.3
    finish_mod = next(m for m in groom.modifiers if m.type == "NODES" and "Deform" not in m.name)
    socket_names = [
        item.name
        for item in finish_mod.node_group.interface.items_tree
        if getattr(item, "item_type", None) == "SOCKET" and getattr(item, "in_out", None) == "INPUT"
    ]
    assert "Children" in socket_names, f"Missing Children socket in {socket_names}"
    for item in finish_mod.node_group.interface.items_tree:
        if getattr(item, "item_type", None) == "SOCKET" and getattr(item, "in_out", None) == "INPUT":
            if item.socket_type != "NodeSocketGeometry":
                inp_prop = getattr(finish_mod.properties.inputs, item.identifier)
                assert hasattr(inp_prop, "value"), f"Missing .value on {item.identifier}"

    # Test shader modes
    for mode in ("CUSTOM_GRADIENT", "MELANIN", "SAPPHIRE_BLUE", "OMBRE"):
        s.shader_mode = mode
        assert bpy.ops.mesh_to_groom.update_shader() == {"FINISHED"}

    # Test sculpt mode toggle
    assert bpy.ops.mesh_to_groom.toggle_sculpt() == {"FINISHED"}
    assert bpy.context.mode == "SCULPT_CURVES"
    assert bpy.ops.mesh_to_groom.toggle_sculpt() == {"FINISHED"}
    assert bpy.context.mode == "OBJECT"

    # Test Alembic export
    with tempfile.TemporaryDirectory(dir=TEST_SCRATCH) as tmp:
        abc_path = Path(tmp) / "test_export.abc"
        assert bpy.ops.mesh_to_groom.export_alembic(filepath=str(abc_path)) == {"FINISHED"}
        assert abc_path.is_file() and abc_path.stat().st_size > 100_000


def test_case_b_human_scale_neg_y_with_head() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _enable_installed_extension()

    bpy.ops.import_scene.gltf(filepath=str(BUNNY_GLB))
    hair_src = next(o for o in bpy.data.objects if o.type == "MESH")
    hair_src.rotation_mode = "XYZ"
    hair_src.scale = (0.25, 0.25, 0.25)
    hair_src.rotation_euler = (0.0, 0.0, -math.pi / 2.0)  # +X rotated -90 deg -> -Y front
    hair_src.location = (0.10, -0.20, 1.55)

    # Create a head ellipsoid mesh at the transformed head center
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=1.0, location=(0.10, -0.188, 1.574))
    head = bpy.context.active_object
    head.name = "Character_Head"
    head.scale = (0.056, 0.062, 0.074)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    s = bpy.context.scene.mesh_to_groom
    s.auto_budget = False
    s.source_mesh = hair_src
    s.head_mesh = head
    s.front_axis = "AUTO"
    s.strand_count = 12000
    s.points_per_strand = 24

    assert bpy.ops.mesh_to_groom.generate() == {"FINISHED"}
    assert "NEG_Y" in s.last_summary, f"Expected NEG_Y auto front, got: {s.last_summary}"

    assert bpy.ops.mesh_to_groom.bind_to_head() == {"FINISHED"}
    scalp = bpy.data.objects.get("Scalp | UV Surface")
    assert scalp is not None and scalp.hide_render, "Bound head groom must hide Scalp | UV Surface in render"
    assert bpy.ops.mesh_to_groom.create_studio() == {"FINISHED"}
    assert bpy.data.objects.get("Groom Studio | Head Occluder") is None, "Occluder must never spawn"

    operators = importlib.import_module(f"{PACKAGE}.operators")
    setup = importlib.import_module(f"{PACKAGE}.core.groom_setup")
    groom = operators.resolve_active_groom(bpy.context)
    guides = setup.find_groom_guides(groom)
    s.show_guides = True  # Include the otherwise hidden guides in evaluation.
    before = _eval_curves_world(groom)
    before_guides = _eval_curves_world(guides)
    head.location.x += 0.15
    after = _eval_curves_world(groom)
    delta = np.median(after[:, 0] - before[:, 0], axis=0)
    assert np.allclose(delta, [0.15, 0.0, 0.0], atol=1e-4), f"Head rigid follow mismatch: {delta}"
    assert np.allclose(_eval_curves_world(guides) - before_guides, [0.15, 0.0, 0.0], atol=1e-4)


def test_case_c_blue_long_curly_with_accessories() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _enable_installed_extension()

    assert bpy.ops.mesh_to_groom.import_mesh(filepath=str(BLUE_GLB)) == {"FINISHED"}
    s = bpy.context.scene.mesh_to_groom
    s.auto_budget = False
    assert s.shader_mode == "SAPPHIRE_BLUE", f"Expected auto SAPPHIRE_BLUE on blue hair, got {s.shader_mode}"
    s.strand_count = 42000
    s.points_per_strand = 32
    s.gn_children = 3
    assert bpy.ops.mesh_to_groom.generate() == {"FINISHED"}
    assert "NEG_Y" in s.last_summary and "分离配饰 5" in s.last_summary, f"Unexpected summary: {s.last_summary}"

    groom = bpy.context.view_layer.objects.active
    assert groom is not None and groom.type == "CURVES"
    assert len(groom.data.curves) == 42000, f"Expected 42000 parent curves, got {len(groom.data.curves)}"
    assert "ombre_factor" in groom.data.attributes, "Missing ombre_factor attribute on blue hair groom"
    from verify_flagship import attribute

    assert not np.any(attribute(groom.data, "outward_allowance")), "Headwear must retain the isotropic clearance"
    acc = bpy.data.objects.get("Accessories | Headwear & Ears")
    assert acc is not None and acc.type == "MESH" and not acc.hide_render
    scalp = bpy.data.objects.get("Scalp | UV Surface")
    assert scalp is not None and not scalp.hide_render and len(scalp.data.materials) >= 1, (
        "Standalone blue hair groom must render matte Scalp | UV Surface cap"
    )

    pts_w = _eval_curves_world(groom)
    assert pts_w.shape == (42000 * 3, 32, 3) and np.isfinite(pts_w).all(), f"Unexpected shape: {pts_w.shape}"
    assert pts_w[..., 2].max() > 0.96, f"Crown Ahoge missing: z_max={pts_w[..., 2].max()}"
    assert pts_w[..., 2].min() < 0.06, f"Bottom spiral ringlets missing: z_min={pts_w[..., 2].min()}"

    # Verify preview studio has NO fake Head Occluder cutout and rebuilds idempotently
    assert bpy.ops.mesh_to_groom.create_studio() == {"FINISHED"}
    assert bpy.ops.mesh_to_groom.create_studio() == {"FINISHED"}
    assert bpy.data.objects.get("Groom Studio | Head Occluder") is None, "Studio must not punch a transparent Head Occluder hole"


def test_cascade_seed_and_spline_contracts() -> None:
    from types import SimpleNamespace

    synth = importlib.import_module(f"{PACKAGE}.core.strand_synthesis")
    _forward_launch, _root_seeds = synth._forward_launch, synth._root_seeds

    crest_and_temples = np.array([[.1, 0., .31], [.1, .04, .298], [.1, .22, .13], [.1, -.22, .14]])
    ids = _root_seeds(crest_and_temples, np.arange(4), np.array([.021, .015, .004, .005]), True, .012)
    assert ids.tolist() == [0, 1], f"Temple restarted the crown field: {ids}"

    points = np.zeros((2, 32, 3))
    points[:, :, 0] = np.arange(32) * .01
    points[:, :, 2] = .25
    # Increasing knots alone do not certify a cubic: a short span between
    # two long spans can reverse between its endpoints.
    points[1, 2, 0] = .0101
    bed = SimpleNamespace(inset=.022, radius=lambda theta, phi: np.full_like(theta, .25))
    assert _forward_launch(points, 6, bed).tolist() == [True, False]


def test_lock_potential() -> None:
    synth = importlib.import_module(f"{PACKAGE}.core.strand_synthesis")
    # An open, curved strip with two transverse ends and two free sides.
    row, col = np.meshgrid(np.linspace(0., .23, 24), np.linspace(-.035, .035, 8), indexing="ij")
    vertices = np.stack((.36 + .18 * row, col + 1.25 * row**2, .30 - row), axis=-1).reshape(-1, 3)
    grid = np.ones(row.shape, dtype=bool)
    faces = synth._skin_mesh(vertices, grid)
    patch = synth.Patch(0, 0, vertices, faces, .02)
    crest, tip = row.ravel() == 0., row.ravel() == row.max()
    edges, face_edges, *_ = synth._mesh_flow(patch, np.flatnonzero(crest))
    u = synth._lock_potential(patch, edges, face_edges, crest, tip)
    assert (u[crest] == 0.).all() and (u[tip] == 1.).all()
    assert (np.diff(u.reshape(row.shape).mean(1)) > .015).all(), u
    assert np.max(np.ptp(u.reshape(row.shape), axis=1)) < .13, u


def test_cascade_fiber_radius_head_scale() -> None:
    synth = importlib.import_module(f"{PACKAGE}.core.strand_synthesis")
    scale = .36
    height = np.linspace(.4, -2., 25)
    radius_scale = synth._cascade_radius_scale(scale, True, height)
    assert np.allclose(radius_scale[height >= -.45], .00117 * scale)
    assert np.all(np.diff(radius_scale) >= 0.) and radius_scale.max() <= .00158 * scale + 1.e-12
    assert np.isclose(synth._cascade_radius_scale(scale, True), .00117 * scale)
    assert synth._cascade_radius_scale(scale, False, height) == .001


def _check_crease(analysis):
    relief = analysis.crown_relief
    w, scale = relief.half_width, relief.world_scale
    probes = np.array([[0., 0., relief.crest], [0., .011/scale, relief.crest],
                       [0., -.011/scale, relief.crest], [-.9*w, 0., relief.crest], [0., 0., relief.crest-w]])
    offset = scale * relief.vertical_offset(probes)
    assert -.0035 <= offset[0] <= -.0015 and not offset[1:].any(), offset
    volume = np.stack(np.meshgrid(w*np.linspace(-1., 1., 21), w*np.linspace(-1., 1., 21),
                                 relief.crest + w*np.linspace(-.8, .2, 21)), axis=-1)
    assert relief.vertical_offset(volume).max() == 0., "A crease must not inflate the surrounding dome"


def test_bunny_part_and_seed() -> None:
    from benchmark_blue_hair import _metrics
    from verify_parting import lateral_part_metrics

    with BUNNY_GLB.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == "633063d8a19b32a888bebc6ad871e718fe4e04edb2d084c26a67f12284004a35"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _enable_installed_extension()
    assert bpy.ops.mesh_to_groom.import_mesh(filepath=str(BUNNY_GLB)) == {"FINISHED"}
    setup = importlib.import_module(f"{PACKAGE}.core.groom_setup")
    config = setup.GroomConfig(auto_budget=False, strand_count=62000, points_per_strand=32, gn_children=3,
                               shader_mode="SAPPHIRE_BLUE")
    a = setup.analyze_source(bpy.context, bpy.context.scene.mesh_to_groom.source_mesh, None, config)
    assert not a.cascade and a.frame.front_axis == "POS_X" and a.cranial_canopy is None and a.updo is None
    s = setup.synthesize_strands(a, config)
    assert s.ribbon_spread is None and s.ribbon_finish is None
    assert s.outward_allowance is None
    digest = _metrics(a, s)["parent_digest_sha256"]
    assert digest == _metrics(a, setup.synthesize_strands(a, config))["parent_digest_sha256"]
    _check_crease(a)
    assert set(s.foreground_tier) == {0, 1, 2}
    assert np.median(s.flyaway_gain[s.foreground_tier == 2, 8:24]) < .50
    points = s.positions / a.frame.scale_to_canon
    for departure in (7, 8):
        part = lateral_part_metrics(points, departure, a.frame.scale_to_canon)
        assert part["sampled"] > 6000, part
        assert part["cross_parting"] == part["x_hooks"] == 0, part
        assert part["max_hook_mm"] < 1.5, part
    assert np.max(np.linalg.norm(points[:, 0] - a.scalp.roots(s.root_uv), axis=1)) < 1e-6
    print(f"BUNNY BOB PART AND DETERMINISM PASSED {digest}", flush=True)


def _check_roof_coverage(points, analysis, synth, meridian, latitude):
    """Probe section coverage on the measured 3D dome, independent of lighting."""
    surface = analysis.cranial_canopy.surface
    mid = (points[:, :-1] + points[:, 1:]) * .5
    samples = np.concatenate((points.reshape(-1, 3), mid.reshape(-1, 3)))
    theta, phi, radius = synth.spherical(samples)
    skin, support = surface.sample(theta, phi)
    shell = samples[(theta < 1.35) & (support > .76) & (abs(radius - skin) < .036)]
    tree = KDTree(len(shell))
    for i, point in enumerate(shell):
        tree.insert(point, i)
    tree.balance()
    m, b = np.meshgrid(meridian, latitude, indexing="ij")
    direction = synth._crown_directions(m.ravel(), b.ravel())
    t, p, _ = synth.spherical(direction)
    depth, confidence = surface.sample(t, p)
    measured = confidence > .72
    assert measured.mean() > .95, confidence.reshape(m.shape)
    gap = np.array([tree.find(point)[2] for point in depth[measured, None] * direction[measured]])
    assert gap.max() < .038, gap


def test_cascade_roof_and_finish() -> None:
    from verify_crown_finish import outward_spline_clearance
    from verify_flagship import attribute

    bpy.ops.wm.read_factory_settings(use_empty=True)
    _enable_installed_extension()
    assert bpy.ops.mesh_to_groom.import_mesh(filepath=str(FLAGSHIP / "Blue_Hair_No_Headband_P2.glb")) == {"FINISHED"}
    s = bpy.context.scene.mesh_to_groom
    s.auto_budget = False
    s.strand_count, s.points_per_strand, s.gn_children = 62000, 32, 3
    s.front_axis, s.shader_mode = "AUTO", "SAPPHIRE_BLUE"
    config = s.to_config()
    setup = importlib.import_module(f"{PACKAGE}.core.groom_setup")
    synth = importlib.import_module(f"{PACKAGE}.core.strand_synthesis")
    source = setup.analyze_source(bpy.context, s.source_mesh, None, config)
    assert source.frame.front_axis == "POS_X" and source.cranial_canopy is not None and source.updo is None
    assert bpy.ops.mesh_to_groom.generate() == {"FINISHED"}
    groom = bpy.context.view_layer.objects.active
    assert groom.type == "CURVES" and len(groom.data.curves) == config.strand_count
    assert not groom.data.surface.hide_render and not bpy.data.objects.get("Groom Studio | Head Occluder")
    _check_crease(source)

    local = attribute(groom.data, "position", "vector", 3).reshape(-1, 32, 3)
    scale = source.frame.scale_to_canon
    points = local / scale
    uv = attribute(groom.data, "surface_uv_coordinate", "vector", 2)
    assert np.max(np.linalg.norm(points[:, 0] - source.scalp.roots(uv), axis=1)) < 2e-6
    owners = attribute(groom.data, "source_component", dtype=np.int32)
    tiers = attribute(groom.data, "foreground_tier", dtype=np.int32)
    assert set(tiers) == {0, 1, 2}
    cap = owners == synth.CANOPY_COMPONENT
    assert cap.sum() == round(config.strand_count * config.cranial_share)
    low, high = np.asarray(source.stats["source_bbox_world"])[:, 2]
    low, high = (np.array([low, high]) - source.frame.origin_world[2]) / scale
    assert abs(points[..., 2].max() - high) < .025 and (points[..., 2].max(axis=1) > high - .06).sum() > 400
    assert points[..., 2].min() < low + .035 and (points[..., 2].min(axis=1) < -1.55).sum() > 6000
    _check_roof_coverage(points, source, synth, np.linspace(-.54, .66, 11), np.linspace(-.58, .58, 15))
    for side in (-1, 1):
        near = cap & (side * points[:, 0, 1] > 0.) & (abs(points[:, 0, 1]) < .023)
        early = side * points[near, :6, 1]
        outward = (early[:, -1] - early[:, 0] > .012) & (early.min(axis=1) >= 0.)
        assert outward.sum() > 2000, (side, outward.sum())
    assert synth._aperture_clear(points[~cap], source).all()

    nodes = groom.data.materials[0].node_tree.nodes
    bsdf, = (n for n in nodes if n.type == "BSDF_HAIR_PRINCIPLED")
    assert bsdf.model == "CHIANG"
    for name, value in (("Roughness", config.roughness), ("Radial Roughness", config.radial_roughness), ("Coat", config.coat)):
        assert math.isclose(bsdf.inputs[name].default_value, value, abs_tol=1e-6), name
    assert not any(n.type in {"EMISSION", "BSDF_TRANSPARENT"} for n in nodes)
    assert any(n.type == "ATTRIBUTE" and n.attribute_name == "volume_depth" and n.outputs["Fac"].is_linked for n in nodes)

    ev = groom.evaluated_get(bpy.context.evaluated_depsgraph_get())
    assert len(ev.data.curves) == config.strand_count * config.gn_children
    evaluated = attribute(ev.data, "position", "vector", 3).reshape(-1, config.gn_children, 32, 3)
    assert np.isfinite(evaluated).all()
    assert np.max(np.linalg.norm(evaluated[:, :, 0] - local[:, None, 0], axis=-1)) < 1e-6
    spread = attribute(groom.data, "ribbon_spread", "vector", 3).reshape(points.shape)
    finish = attribute(groom.data, "ribbon_finish").reshape(points.shape[:2])
    zone = (np.linalg.norm(spread, axis=-1) > .00045) & (finish > .8)
    assert zone.sum() > 10000
    tangent = synth.unit(np.gradient(local, axis=1))
    lateral = synth.unit(spread[zone])
    normal = synth.unit(np.cross(lateral, tangent[zone]))
    offset = np.moveaxis(evaluated[:, 1:] - evaluated[:, :1], 1, 2)[zone]
    assert np.quantile(abs(np.einsum('nci,ni->nc', offset, lateral)), .75) > .00010
    assert np.quantile(abs(np.einsum('nci,ni->nc', offset, normal)), .75) > .00007
    clearance = outward_spline_clearance(groom, source)
    assert clearance["span_count"] > 0 and clearance["sampled_penetrations"] == 0, clearance
    print("CASCADE ROOF, SOURCE OPENING, VOLUMETRIC FINISH AND SPLINE CLEARANCE PASSED", clearance, flush=True)

def _split_crown_with_insert(analysis):
    """Colorless, scaled and turned source with a split cap and a double-walled face plate."""
    from mathutils import Matrix

    xyz, indices = [], []

    def add(points, faces):
        used, inverse = np.unique(faces, return_inverse=True)
        indices.extend((inverse.reshape(-1, 3) + len(xyz)).tolist())
        xyz.extend(points[used].tolist())

    for patch in analysis.patches:
        if patch.component not in analysis.gathered_crown.components:
            add(patch.vertices, patch.indices)
            continue
        level = patch.triangles.mean(axis=1)[:, 1]
        for side, mask in ((-1., level < 0.), (1., level >= 0.)):
            add(patch.vertices + (0., side * .0018, 0.), patch.indices[mask])

    y, z = np.meshgrid(np.linspace(-.18, .18, 13), np.linspace(-.29, .045, 12), indexing="ij")
    x = .18 - .013 * (y/.18)**2 + .016*z
    plane = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    grid = np.arange(y.size).reshape(y.shape)
    a, b, c, d = (array.ravel() for array in (grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]))
    faces = np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    add(plane, faces)
    add(plane - (.017, 0., 0.), faces[:, ::-1])
    mesh = bpy.data.meshes.new("Split crown with recessed insert")
    mesh.from_pydata(xyz, [], indices)
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.matrix_world = Matrix.Translation((.8, -1.15, 1.62)) @ Matrix.Rotation(-math.pi/2., 4, 'Z') @ Matrix.Scale(.31, 4)
    bpy.context.view_layer.update()
    return obj, 2 * len(faces)


def test_gathered_twintails() -> None:
    from verify_flagship import attribute

    bpy.ops.wm.read_factory_settings(use_empty=True)
    _enable_installed_extension()
    assert bpy.ops.mesh_to_groom.import_mesh(filepath=str(TWIN_GLB)) == {"FINISHED"}
    s = bpy.context.scene.mesh_to_groom
    s.auto_budget = False
    s.strand_count, s.points_per_strand, s.gn_children = 62000, 32, 3
    s.front_axis, s.shader_mode = "AUTO", "GOLDEN_CHAMPAGNE"
    setup = importlib.import_module(f"{PACKAGE}.core.groom_setup")
    a = setup.analyze_source(bpy.context, s.source_mesh, None, s.to_config())
    assert a.updo is None
    assert a.gathered_crown is not None and a.frame.front_axis == "POS_X"
    assert abs(a.frame.origin_world[1]) < .035 and .38 < a.frame.scale_to_canon < .54, a.stats
    assert not a.accessories and a.cavity_folds_excluded > 0
    assert a.stats["excluded_face_insert_triangles"] == 0, a.stats
    ties = a.gathered_crown.attachments
    assert len(ties) == 2 and not set(a.gathered_crown.components) & {q.component for q in ties}
    assert ties[0].contact[1] < -.16 < .16 < ties[1].contact[1]

    dressed, injected = _split_crown_with_insert(a)
    try:
        transformed = setup.analyze_source(bpy.context, dressed, None, s.to_config())
        assert transformed.gathered_crown and len(transformed.gathered_crown.components) == 2, transformed.stats
        assert transformed.frame.front_axis == "NEG_Y", transformed.stats
        assert .29 < transformed.frame.scale_to_canon < .34, transformed.stats
        assert transformed.stats["excluded_face_insert_triangles"] >= .95 * injected, transformed.stats
        front_before = sum(p.area for p in a.patches if np.median(p.vertices[:, 0]) > .15)
        front_after = sum(p.area for p in transformed.patches if np.median(p.vertices[:, 0]) > .15)
        assert .92 < front_after / front_before < 1.08, (front_before, front_after)
    finally:
        mesh = dressed.data
        bpy.data.objects.remove(dressed, do_unlink=True)
        bpy.data.meshes.remove(mesh)

    assert bpy.ops.mesh_to_groom.generate() == {"FINISHED"}
    groom = bpy.context.view_layer.objects.active
    scalp = groom.data.surface
    assert scalp.name == "Scalp | UV Surface" and not scalp.hide_render
    mat = scalp.data.materials[0]
    opaque, = (n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    assert not opaque.inputs["Alpha"].is_linked and opaque.inputs["Alpha"].default_value == 1.
    assert opaque.inputs["Roughness"].default_value > .9 and mat.diffuse_color[0] > mat.diffuse_color[1] > mat.diffuse_color[2]
    nodes = groom.data.materials[0].node_tree.nodes
    assert any(n.type == "ATTRIBUTE" and n.attribute_name == "volume_depth" and n.outputs["Fac"].is_linked for n in nodes)
    assert any(n.type == "HAIR_INFO" and len(n.outputs["Random"].links) > 1 for n in nodes)
    assert not any(n.type in {"EMISSION", "BSDF_TRANSPARENT"} for n in nodes)
    assert len(groom.data.curves) == 62000 and len(groom.data.points) == 62000 * 32
    evaluated = groom.evaluated_get(bpy.context.evaluated_depsgraph_get())
    assert len(evaluated.data.curves) == 186000 and len(evaluated.data.points) == 186000 * 32

    pts = np.empty((62000, 32, 3), np.float32)
    groom.data.position_data.foreach_get("vector", pts.ravel())
    pts = pts / a.frame.scale_to_canon
    roots = attribute(groom.data, "surface_uv_coordinate", field="vector", width=2)
    assert np.isfinite(pts).all() and np.max(np.linalg.norm(pts[:, 0] - a.scalp.roots(roots), axis=1)) < 2e-6
    owners = attribute(groom.data, "attachment_component", dtype=np.int32)
    components = attribute(groom.data, "source_component", dtype=np.int32)
    gain = attribute(groom.data, "flyaway_gain").reshape(pts.shape[:2])
    shot = np.empty((186000, 32, 3), np.float32)
    evaluated.data.position_data.foreach_get("vector", shot.ravel())
    roots_ev = shot[:, 0].reshape(-1, 3, 3) / a.frame.scale_to_canon
    assert np.max(np.linalg.norm(roots_ev - pts[:, :1], axis=-1)) < 5e-6
    spread = np.linalg.norm(shot.reshape(-1, 3, 32, 3)[:, 1, 10:25] - shot.reshape(-1, 3, 32, 3)[:, 0, 10:25], axis=-1)
    assert np.quantile(spread, .50) > .0005, np.quantile(spread, (.5, .9))
    assert (components == -2).sum() > 12000 and pts[components == -2, :, 2].min() < -.31
    peaks = pts[..., 2].max(axis=1) > a.cranial_canopy.crest_height + .12
    assert peaks.sum() > 400 and len(np.unique(components[peaks])) == 1
    cheeks = (owners < 0) & (components >= 0) & (pts[..., 2].min(axis=1) < -.62)
    for side in (-1, 1):
        assert ((side * pts[:, -1, 1] > .10) & cheeks).sum() > 400

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

    _check_crease(a)
    synth = importlib.import_module(f"{PACKAGE}.core.strand_synthesis")
    _check_roof_coverage(pts[components == -2], a, synth, np.linspace(-.50, .62, 10), np.linspace(-.57, .57, 13))

    # Independently test the flow around the temples and the full central
    # curtain. A good tie direction may not steal density from the nape.
    radial = unit(pts)
    chord = unit(np.diff(radial, axis=1))
    center = pts[:, :-1]
    cap = (components == -2)[:, None]
    tangent = unit(np.diff(pts, axis=1))
    for z in (.03, -.09, -.19, -.27):
        rear = cap & (center[..., 0] < -.13) & (abs(center[..., 2] - z) < .025)
        core = rear & (abs(center[..., 1]) < .018)
        flank = rear & (abs(center[..., 1]) > .018) & (abs(center[..., 1]) < .036)
        assert core.sum() >= .55 * flank.sum() and core.sum() > 40, z
    report = []
    for tie in ties:
        hair = pts[owners == tie.component]
        assert 12000 < len(hair) < 20000
        assert np.quantile(np.linalg.norm(hair[:, 0] - tie.contact, axis=1), .98) < .112
        arch_peak = hair[:, :10, 2].max(axis=1)
        assert np.quantile(arch_peak, .05) > tie.contact[2] - .075
        assert np.quantile(arch_peak, .90) > tie.contact[2] + .025
        sign = np.sign(tie.contact[1])
        lateral = sign * center[..., 1]
        region = cap & (lateral > .15) & (center[..., 0] > tie.contact[0] + .045)
        region &= (center[..., 2] > -.10) & (center[..., 2] < tie.contact[2] - .035)
        normal = radial[:, :-1][region]
        target = unit(tie.contact)
        toward = unit(target - (normal @ target)[:, None] * normal)
        aligned = ((toward * chord[region]).sum(axis=1) > .62) & (tangent[region, 0] < -.08) & (tangent[region, 2] > .05)
        assert len(aligned) > 5000 and aligned.mean() > .30, (tie.component, aligned.mean())
        incidence = abs((unit(hair[:, 1] - hair[:, 0]) * unit(hair[:, 0])).sum(axis=1))
        assert np.quantile(incidence, .90) < .63, np.quantile(incidence, (.5, .9))
        assert np.quantile(hair[..., 2].min(axis=1), .025) < -1.47
        for level in (-.35, -.65, -.95):
            section = hair[(abs(hair[..., 2] - level) < .038)]
            spread = np.diff(np.quantile(section[:, :2], (.05, .95), axis=0), axis=0)[0]
            assert min(spread) > .12, (tie.component, level, spread)
        # Check the native Catmull-Rom spans through the attachment, not only
        # the stored knots or the outline from one view.
        path = hair[::37, 3:15]
        prev, p, q, after = path[:, :-3], path[:, 1:-2], path[:, 2:-1], path[:, 3:]
        middle = (-prev + 9*p + 9*q - after) / 16.
        samples = np.concatenate((p.reshape(-1, 3), middle.reshape(-1, 3)))
        distance = np.array([a.hair_tree.find_nearest(p)[3] for p in samples])
        assert distance.max() < .087 and np.quantile(distance, .98) < .041, np.quantile(distance, (.98, 1.))
        report.append((tie.component, len(hair), float(distance.max()), float(aligned.mean()), float(np.median(incidence))))
    along = unit(np.diff(pts, axis=1))
    forehead = ((owners < 0) & (components >= 0) & ~peaks)[:, None]
    forehead = forehead & (center[..., 0] > .22) & (abs(center[..., 1]) < .17)
    forehead &= (center[..., 2] > .095) & (center[..., 2] < .29)
    opposing = np.sign(center[..., 1]) * along[..., 1] < -.24
    assert forehead.sum() > 40000 and opposing[forehead].mean() < .025, opposing[forehead].mean()
    assert np.quantile(gain[:, :-1][forehead], .90) < .25
    assert np.quantile(gain[owners >= 0, -5:], .50) > .90
    assert bpy.ops.mesh_to_groom.create_studio() == {"FINISHED"}
    assert bpy.data.objects.get("Groom Studio | Head Occluder") is None
    print("GATHERED TWIN-TAIL E2E PASSED", a.frame.front_axis, report,
          "opposing fringe fraction", float(opposing[forehead].mean()), flush=True)


def test_source_color_sampling() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    source = importlib.import_module(f"{PACKAGE}.core.source_analysis")
    mesh = bpy.data.meshes.new("color contract")
    mesh.from_pydata([(0., 0., 0.), (1., 0., 0.), (0., 1., 0.)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new("color contract", mesh)
    bpy.context.scene.collection.objects.link(obj)
    uv = mesh.uv_layers.new(name="Paint UV")
    uv.uv.foreach_set("vector", np.float32((0., .5, 1., .5, 0., .5)))
    frame = source.CanonicalFrame(np.zeros(3), 1., "POS_X")
    points = np.array([[[.25, .10, .08], [.50, .10, .08], [.75, .10, .08]]], np.float32)
    material = bpy.data.materials.new("sample only Base Color")
    mesh.materials.append(material)
    tree = material.node_tree
    bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    image = bpy.data.images.new("two source texels", 2, 1, alpha=True)
    image.pixels.foreach_set(np.float32((.25, .40, .62, 1., .68, .42, .31, 1.)))
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = image
    uv_node = tree.nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = uv.name
    tree.links.new(uv_node.outputs["UV"], tex.inputs["Vector"])
    tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bpy.context.view_layer.update()
    colors, slots = source.sample_source_colors(bpy.context, obj, frame, points, (.02, .01, .01))
    srgb = np.array((image.pixels[:3], image.pixels[4:7]))
    linear = ((srgb+.055)/1.055)**2.4
    assert slots == (0,) and np.allclose(colors[0, :, :3], (linear[0], linear.mean(axis=0), linear[1]), atol=2e-5)

    paint = mesh.color_attributes.new(name="Paint", type="FLOAT_COLOR", domain="CORNER")
    paint.data.foreach_set("color", np.float32((.1, .0, .0, 1., .0, .4, .0, 1., .0, .0, .8, 1.)))
    node = tree.nodes.new("ShaderNodeVertexColor")
    node.layer_name = paint.name
    tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    bpy.context.view_layer.update()
    colors, slots = source.sample_source_colors(bpy.context, obj, frame, points, (.02, .01, .01))
    assert slots == (0,) and np.allclose(colors[0, 1], (.04, .20, .08, 1.), atol=2e-5), colors


def _crossing_heights(across, height):
    steps = np.linspace(0., 1., len(across))
    crosses = np.flatnonzero((across[:-1]*across[1:] < 0.) & (steps[:-1] > .07) & (steps[1:] < .72))
    blend = -across[crosses]/np.diff(across)[crosses]
    return height[crosses] + blend*np.diff(height)[crosses]


def _verify_plait_crossings(points, bundles, profile, launch):
    strands = np.stack([np.median(points[bundles == i, launch:], axis=0) for i in range(3)])
    steps = np.linspace(0., 1., strands.shape[1])
    rows = np.linspace(0., 1., len(profile.center))
    side, outward = (np.column_stack([np.interp(steps, rows, a) for a in vectors.T])
                     for vectors in (profile.across, profile.outward))
    crossing_order = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        difference = strands[i] - strands[j]
        across, height = (np.einsum("ij,ij->i", difference, frame) for frame in (side, outward))
        separation = _crossing_heights(across, height)
        assert len(separation) >= 2 and np.quantile(abs(separation), .2) > .009, (i, j, separation)
        crossing_order.append(np.sign(np.median(separation)))
    # Each bundle goes over one neighbor and under the other in a flat plait.
    assert abs(sum(crossing_order)) == 3, crossing_order


def _verify_canopy_dropout(source):
    disk, faces = source._disk_grid(36, 112)
    phi = np.arctan2(disk[:, 1], disk[:, 0])
    vertices = .34*source.polar_vectors(2.86*np.linalg.norm(disk, axis=1), phi)
    theta, phi, _ = source.spherical(vertices[faces].mean(axis=1))
    gap = (abs(phi - math.pi/2) < .27) & (theta > 1.24) & (theta < 2.11)
    coefficients = np.zeros(len(source._POWERS))
    coefficients[0] = .36
    bed = source.CranialBed(coefficients, .02)
    canopy = source._updo_canopy(source._tree(vertices, faces[~gap]), bed)
    theta, phi = np.array((1.65, 1.89)), np.full(2, math.pi/2)
    hem, _ = canopy.limits(phi)
    shell, _ = canopy.surface.sample(theta, phi)
    assert np.all(hem > 1.99) and np.all(abs(shell - .34) < .025), (hem, shell)


def _verify_updo_cap(points, updo, source):
    canopy, bun = updo.canopy, updo.bun
    ends = points[:, -1]
    assert np.quantile(bun.distance(ends), .99) < 1., "Cap tips do not reach the bun volume"
    contact = ((ends - bun.center) @ bun.axes) / bun.radii
    lo, hi = np.quantile(contact, (.05, .95), axis=0)
    assert np.sort(hi - lo)[-2] > .55, "The bun seat collapses to a narrow neck"

    cap = points[::3, 2:]
    mid = (cap[:, :-1] + cap[:, 1:]) * .5
    samples = np.concatenate((cap.reshape(-1, 3), mid.reshape(-1, 3)))
    theta, phi, radius = source.spherical(samples)
    shell, _ = canopy.surface.sample(theta, phi)
    visible = samples[abs(radius - shell) < .036]
    tree = KDTree(len(visible))
    for i, point in enumerate(visible):
        tree.insert(point, i)
    tree.balance()

    fraction, azimuth = np.meshgrid(np.linspace(.12, .94, 7), np.linspace(-math.pi, math.pi, 48, endpoint=False))
    hem, _ = canopy.limits(azimuth)
    # Probe both sides of the plait, not just the strip hidden by the plait itself.
    plait = updo.temple
    along = slice(20, 85, 8)
    offset = 1.45*plait.width[along, None]*plait.across[along]
    t, p, _ = source.spherical(np.concatenate((plait.center[along] + offset, plait.center[along] - offset)))
    h, _ = canopy.limits(p)
    theta = np.r_[(fraction*hem).ravel(), np.minimum(t, h - .10)]
    phi = np.r_[azimuth.ravel(), p]
    shell, _ = canopy.surface.sample(theta, phi)
    probes = shell[:, None]*source.polar_vectors(theta, phi)
    gaps = [tree.find(point)[2] for point in probes[bun.distance(probes) > 1.04]]
    assert max(gaps) < .038, max(gaps)


def _verify_updo_anterior_transition(points, region, owners, analysis, updo, source, synth, bridge):
    """Check the measured temple-to-nape transition, independent of rendering."""
    free = points[region == synth._UPDO_LOCK]
    step = np.diff(free[:, :bridge + 2], axis=1)
    direction = step / np.maximum(np.linalg.norm(step, axis=-1, keepdims=True), 1e-12)
    turn = np.arccos(np.clip(np.sum(direction[:, :-1] * direction[:, 1:], axis=-1), -1., 1.))
    assert np.quantile(turn[:, :bridge - 1], .99) < .25, np.quantile(turn[:, :bridge - 1], (.9, .99))
    assert np.quantile(turn[:, bridge - 2], .99) < .25
    # A cranial-shell fragment must never become an independent lock at the
    # hem; that is the source of the blunt cap-root ledge this contract guards.
    assert not np.any(owners[region == synth._UPDO_LOCK] == 0)

    plait = updo.temple
    along = np.arange(12, min(90, len(plait.center) - 4), 6)
    offset = 1.45 * plait.width[along, None] * plait.across[along]
    probes = np.concatenate((plait.center[along] + offset, plait.center[along] - offset))
    theta, phi, _ = source.spherical(probes)
    hem, _ = updo.canopy.limits(phi)
    theta = np.minimum(theta, hem - .10)
    shell, _ = updo.canopy.surface.sample(theta, phi)
    probes = shell[:, None] * source.polar_vectors(theta, phi)
    nonbraid = points[(region != synth._UPDO_PLAIT) & (region != synth._UPDO_TEMPLE), bridge:]
    cloud = nonbraid.reshape(-1, 3)
    tree = KDTree(len(cloud))
    for i, point in enumerate(cloud):
        tree.insert(point, i)
    tree.balance()
    gaps = [tree.find(point)[2] for point in probes]
    assert np.quantile(gaps, .99) < .045, np.quantile(gaps, (.5, .9, .99, 1.))

    crown = np.concatenate([patch.vertices for patch in analysis.patches if patch.component == 0])
    crown_theta, crown_phi, _ = source.spherical(crown)
    deltas, measured_vals = [], []
    for sample_phi in phi[::2]:
        local = crown_theta[abs(np.arctan2(np.sin(crown_phi - sample_phi),
                                           np.cos(crown_phi - sample_phi))) < .14]
        if len(local) < 20:
            continue
        measured = float(updo.canopy.limits(np.array([sample_phi]))[0][0])
        measured_vals.append(measured)
        deltas.append(measured - float(np.quantile(local, .90)))
        assert measured <= np.quantile(local, .99) + .18
    assert measured_vals and max(measured_vals) >= 2.22, (max(measured_vals), min(deltas))
    assert float(np.median(deltas)) >= -.10 and min(deltas) >= -.35, (float(np.median(deltas)), min(deltas))


def _verify_bun_styles(settings, analysis, synth, source):
    styles = ("TWISTED_CHIGNON", "BRAIDED_BUN", "SMOOTH_COIL", "MESSY_LOOP")
    assert tuple(settings.bl_rna.properties["bun_style"].enum_items.keys()) == styles
    bun = analysis.updo.bun
    baseline = None
    for style in styles:
        settings.bun_style = style
        config = replace(settings.to_config(), strand_count=2000)
        assert config.bun_style == style
        strands = synth.synthesize_strands(analysis, config)
        assert strands.stats["bun_style"] == style and np.isfinite(strands.positions).all()
        coil = strands.updo_region == synth._UPDO_COIL
        start = strands.stats["bridge_points"]
        body = strands.positions[coil, start:] / analysis.frame.scale_to_canon
        local = ((body - bun.center) @ bun.axes) / bun.radii
        if baseline is None:
            baseline = strands
        else:
            assert np.array_equal(strands.root_uv, baseline.root_uv)
            assert np.array_equal(strands.positions[~coil], baseline.positions[~coil])
            assert not np.allclose(strands.positions[coil], baseline.positions[coil])
        if style == "TWISTED_CHIGNON":
            z = source.unit(local)[..., 2]
            assert np.mean((z.min(axis=1) < -.45) & (z.max(axis=1) > .45)) > .75
        elif style == "BRAIDED_BUN":
            assert np.bincount(strands.braid_bundle[coil], minlength=3).min() > 60
            # Sample the three center lanes of one coil, without fiber scatter.
            sample = np.full((3, 13), .45)
            sample[:, 1] = .5
            sample[:, 2] = (.10, .45, .80)
            paths, _, _, _, _ = synth._coil_paths(bun, sample, np.linspace(0., 1., 49)[None], np.full(3, .6), config)
            q = ((paths - bun.center) @ bun.axes) / bun.radii
            z, r = source.unit(q)[..., 2], np.linalg.norm(q, axis=-1)
            order = []
            for i, j in ((0, 1), (1, 2), (2, 0)):
                crossings = _crossing_heights(z[i] - z[j], r[i] - r[j])
                assert len(crossings) >= 2 and np.min(abs(crossings)) > .07, crossings
                order.append(np.sign(np.median(crossings)))
            assert abs(sum(order)) == 3, order
        elif style == "SMOOTH_COIL":
            angle = np.unwrap(np.arctan2(local[..., 1], local[..., 0]), axis=1)
            assert np.quantile(angle[:, -1] - angle[:, 0], .1) > math.pi
        else:
            loose = strands.feather[coil]
            assert loose.any() and not loose.all()
            assert np.quantile(np.linalg.norm(local[loose], axis=-1), .9) > 1.18
    settings.bun_style = styles[0]


def test_asymmetric_updo() -> None:
    from verify_flagship import attribute

    bpy.ops.wm.read_factory_settings(use_empty=True)
    _enable_installed_extension()
    assert bpy.ops.mesh_to_groom.import_mesh(filepath=str(BUN_BRAID_GLB)) == {"FINISHED"}
    scene = bpy.context.scene
    s = scene.mesh_to_groom
    s.auto_budget = False
    s.strand_count, s.points_per_strand, s.gn_children = 62000, 32, 3
    s.front_axis, s.shader_mode = "AUTO", "SOURCE_TEXTURE"
    assert s.bun_style == "TWISTED_CHIGNON"
    setup = importlib.import_module(f"{PACKAGE}.core.groom_setup")
    synth = importlib.import_module(f"{PACKAGE}.core.strand_synthesis")
    source = importlib.import_module(f"{PACKAGE}.core.source_analysis")
    _verify_canopy_dropout(source)
    config = s.to_config()
    mesh = s.source_mesh
    a = setup.analyze_source(bpy.context, mesh, None, config)
    updo = a.updo
    assert updo and updo.hanging is not None and updo.temple is not None, a.stats
    assert a.frame.front_axis == "POS_X" and not a.accessories and a.gathered_crown is None

    # Retest after a nontrivial transform and a neutral name. Test both a
    # missing bun and a non-plaited shaft while keeping the other volumes.
    copy = bpy.data.objects.new("anonymous geometry", mesh.data)
    scene.collection.objects.link(copy)
    copy.matrix_world = (Matrix.Translation((1.15, -.9, .34)) @ Matrix.Rotation(-math.pi/2, 4, "Z") @
                         Matrix.Scale(.47, 4) @ mesh.matrix_world)
    bpy.context.view_layer.update()
    altered = setup.analyze_source(bpy.context, copy, None, config)
    bpy.data.objects.remove(copy, do_unlink=True)
    assert altered.frame.front_axis == "NEG_Y" and altered.updo and altered.updo.hanging and altered.updo.temple
    assert np.linalg.norm(altered.updo.bun.center - updo.bun.center) < .021
    assert np.max(abs(altered.updo.hanging.center - updo.hanging.center)) < .058
    shapes = source._component_shapes(a.patches)
    assert source._compact_bun([row for row in shapes if row[0] != updo.bun.component]) is None
    # A straight shaft with the same section sizes and total area is not a plait.
    shaft = set(updo.hanging.components)
    aligned = [(*row[:3], np.r_[updo.hanging.center[0, :2], row[3][2]], *row[4:])
               for row in shapes if row[0] in shaft]
    assert source._hanging_plait(aligned, updo.bun, updo.canopy) is None
    _verify_bun_styles(s, a, synth, source)

    assert bpy.ops.mesh_to_groom.generate() == {"FINISHED"}
    groom = bpy.context.view_layer.objects.active
    assert groom.type == "CURVES" and len(groom.data.curves) == s.strand_count
    assert groom["bun_style"] == "TWISTED_CHIGNON" and "Twisted Chignon" in s.last_summary
    scale = a.frame.scale_to_canon
    data = groom.data
    p = attribute(data, "position", "vector", 3).reshape(-1, s.points_per_strand, 3) / scale
    region = attribute(data, "updo_region", dtype=np.int32)
    bundles = attribute(data, "braid_bundle", dtype=np.int32)
    owners = attribute(data, "source_component", dtype=np.int32)
    uv = attribute(data, "surface_uv_coordinate", "vector", 2)
    assert np.max(np.linalg.norm(p[:, 0] - a.scalp.roots(uv), axis=1)) < 2e-6
    assert np.isfinite(p).all() and np.bincount(region).min() > 2500
    t, phi, r = source.spherical(a.scalp.vertices/scale)
    shell, _ = updo.canopy.surface.sample(t, phi)
    assert (shell-r).min() > .035, (shell-r).min()

    cap = p[region == synth._UPDO_CAP]
    _verify_updo_cap(cap, updo, source)
    _verify_updo_anterior_transition(p, region, owners, a, updo, source, synth, 5)
    t, phi, _ = source.spherical(cap)
    hem, _ = updo.canopy.limits(phi)
    assert np.quantile(t-hem, .999) < .015, np.quantile(t-hem, (.99, .999, 1.))
    bridge = 5
    for kind, profile in ((synth._UPDO_PLAIT, updo.hanging), (synth._UPDO_TEMPLE, updo.temple)):
        here = region == kind
        assert np.bincount(bundles[here], minlength=3).min() > 650
        _verify_plait_crossings(p[here], bundles[here], profile, bridge)
    far = updo.hanging.center[65:]
    nonbraid = p[(region != synth._UPDO_PLAIT), bridge:][::5].reshape(-1, 3)
    near = KDTree(len(far))
    for i, point in enumerate(far):
        near.insert(point, i)
    near.balance()
    lower = nonbraid[nonbraid[:, 2] < far[0, 2]]
    assert sum(near.find(point)[2] < .049 for point in lower) < .02*max(1, len(lower))

    attr = data.attributes["source_color"]
    assert attr.domain == "POINT" and attr.data_type == "FLOAT_COLOR"
    colors = attribute(data, attr.name, "color", 4).reshape(-1, 32, 4)
    assert np.isfinite(colors).all() and np.all((colors >= 0.) & (colors <= 1.))
    assert np.quantile(np.ptp(colors[::11, :, :3], axis=1), .75) > .021
    evaluated = groom.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    evaluated_color = attribute(evaluated, attr.name, "color", 4)
    assert len(evaluated_color) == s.gn_children * len(attr.data) and evaluated_color[::43, :3].std() > .02
    for mode in ("OMBRE", "SAPPHIRE_BLUE", "GOLDEN_CHAMPAGNE", "CUSTOM_GRADIENT", "MELANIN", "SOURCE_TEXTURE"):
        s.shader_mode = mode
        assert bpy.ops.mesh_to_groom.update_shader() == {"FINISHED"}
    nodes = data.materials[0].node_tree.nodes
    assert any(node.type == "ATTRIBUTE" and node.attribute_name == attr.name for node in nodes)
    hair, = (node for node in nodes if node.type == "BSDF_HAIR_PRINCIPLED")
    assert hair.model == "CHIANG" and hair.inputs["Color"].is_linked
    print("ASYMMETRIC UPDO E2E PASSED", np.bincount(region).tolist(), "UV, cap, bun, both plaits, color", flush=True)


def _assert_guide_contract(analysis, strands, config):
    from mathutils.bvhtree import BVHTree

    g = strands.guides
    n = config.guide_count
    assert g is not None and g.positions.shape == (n, config.points_per_guide, 3)
    assert g.root_uv.shape == (n, 2) and g.width.shape == g.positions.shape[:2]
    assert g.color.shape == g.positions.shape and np.isfinite(g.color).all() and np.min(g.color) >= 0.
    assert g.group_id.dtype == g.guide_id.dtype == g.root_triangle.dtype == np.int32
    assert np.min(g.group_id) >= 0 and np.max(g.group_id) < len(g.group_names)
    assert np.array_equal(g.guide_id, np.arange(n)) and len(np.unique(g.parent_index)) == n
    assert np.array_equal(g.root_uv, strands.root_uv[g.parent_index])
    scalp = analysis.scalp
    assert np.max(g.root_triangle) < len(scalp.faces) and np.min(g.root_triangle) >= 0
    assert np.min(g.root_barycentric) >= 0. and np.max(abs(g.root_barycentric.sum(axis=1) - 1.)) < 1e-6
    tri = scalp.faces[g.root_triangle]
    bary = g.root_barycentric
    assert np.max(abs(np.einsum("ni,nij->nj", bary, scalp.uv[tri]) - g.root_uv)) < 1e-6
    pin = np.einsum("ni,nij->nj", bary, scalp.vertices[tri])
    assert np.max(abs(pin - g.positions[:, 0])) < 1e-6
    assert np.isfinite(g.positions).all() and np.all(g.width > 0.)
    scale = analysis.frame.scale_to_canon
    p = g.positions / scale
    edge = np.diff(p, axis=1)
    length = np.linalg.norm(edge, axis=2)
    assert np.min(length) > 9e-6 and np.max(length.max(axis=1) / length.min(axis=1)) < 1.502
    tangent = edge / length[..., None]
    assert np.min((tangent[:, 1:] * tangent[:, :-1]).sum(axis=2)) > .199
    tree = BVHTree.FromPolygons((scalp.vertices / scale).tolist(), scalp.faces.tolist(), all_triangles=True)
    for x, direction, extent in zip(p[:, :-1].reshape(-1, 3), tangent.reshape(-1, 3), length.ravel()):
        assert tree.ray_cast(x + .000025*direction, direction, extent - .000025)[0] is None


class _OgawaReadback:
    """Independent binary reader for the Alembic static subset under test."""

    def __init__(self, path):
        self.raw = path.read_bytes()
        assert self.raw[:8] == b"Ogawa\xff\x00\x01"
        version, _, top, _, times, table = self.links(struct.unpack_from("<Q", self.raw, 8)[0])
        assert struct.unpack("<i", self.blob(version)) == (0,)
        assert struct.unpack("<IdId", self.blob(times)) == (1, 1., 1, 0.)
        self.meta = [b""]
        entries = self.blob(table)
        while entries:
            size = entries[0]
            self.meta.append(entries[1:1 + size])
            entries = entries[1 + size:]
        self.top = top

    def links(self, addr):
        count = struct.unpack_from("<Q", self.raw, addr)[0]
        return struct.unpack_from(f"<{count}Q", self.raw, addr + 8)

    def blob(self, addr):
        assert addr >> 63 == 1
        addr ^= 1 << 63
        if addr == 0:
            return b""
        size = struct.unpack_from("<Q", self.raw, addr)[0]
        return self.raw[addr + 8:addr + 8 + size]

    def objects(self, pointer):
        props, *children, header = self.links(pointer)
        raw = self.blob(header)[:-32]
        offset = 0
        objects = {}
        for child in children:
            n = struct.unpack_from("<I", raw, offset)[0]
            offset += 4
            name = raw[offset:offset + n].decode()
            offset += n
            offset += 1
            if raw[offset - 1] == 255:
                extent = struct.unpack_from("<I", raw, offset)[0]
                offset += 4 + extent
            objects[name] = self.objects(child)
        assert offset == len(raw)
        return self.properties(props), objects

    def properties(self, addr):
        if addr == 0:
            return {}
        *children, header = self.links(addr)
        raw = self.blob(header)
        offset = 0
        info = {}
        for child in children:
            flags = struct.unpack_from("<I", raw, offset)[0]
            offset += 4
            hint = 1 << ((flags >> 2) & 3)
            kind, pod, extent = flags & 3, (flags >> 4) & 15, (flags >> 12) & 255

            def size():
                nonlocal offset
                n = int.from_bytes(raw[offset:offset + hint], "little")
                offset += hint
                return n

            def text(length):
                nonlocal offset
                s = raw[offset:offset + length]
                offset += length
                return s

            if kind:
                assert size() == 1 and not flags & 0x300  # one sample, default time index
            name = text(size()).decode()
            index = (flags >> 20) & 255
            tags = text(size()) if index == 255 else self.meta[index]
            if kind == 0:
                info[name] = self.properties(child)
            else:
                data, *shape = self.links(child)
                assert len(shape) == int(kind != 1) and all(not self.blob(s) for s in shape)
                assert len(self.blob(data)) >= 16
                info[name] = (kind, pod, extent, dict(t.split("=") for t in tags.decode().split(";") if t),
                              self.blob(data)[16:])
        assert offset == len(raw)
        return info


def _read_float_attr(data, name, field, size=1):
    values = np.empty((len(data.attributes[name].data), size), np.float32)
    data.attributes[name].data.foreach_get(field, values.ravel())
    return values if size > 1 else values[:, 0]


def _read_int_attr(data, name):
    values = np.empty(len(data.attributes[name].data), np.int32)
    data.attributes[name].data.foreach_get("value", values)
    return values


def _assert_curve_sample(geom, obj, expected_xyz_cm, factor, kind, guide_ids=()):
    def check(prop, values, pod, extent, scope=None):
        out_kind, out_pod, out_extent, tags, raw = prop
        assert (out_kind, out_pod, out_extent) == (2, pod, extent)
        if scope is not None:
            assert (tags["geoScope"], tags["isGeomParam"], tags["arrayExtent"]) == (scope, "true", "1")
            assert tags["podExtent"] == str(extent)
        out = np.frombuffer(raw, "<f4" if pod == 10 else "<i4").reshape(values.shape)
        assert np.array_equal(out, values)
        return out

    data = obj.data
    n, cv = len(data.curves), data.curves[0].points_length
    assert geom["curveBasisAndType"] == (1, 1, 4, {}, b"\1\0\0\0")
    check(geom["nVertices"], np.full(n, cv), 6, 1)
    p_kind, p_pod, p_extent, p_tags, xyz_raw = geom["P"]
    assert (p_kind, p_pod, p_extent, p_tags["geoScope"]) == (2, 10, 3, "vtx")
    xyz = np.frombuffer(xyz_raw, "<f4").reshape(n, cv, 3)
    assert np.allclose(xyz, expected_xyz_cm, rtol=2e-7, atol=3e-6)
    arb = geom[".arbGeomParams"]
    assert set(arb) == {"groom_guide", "groom_group_id", "groom_id", "groom_root_uv", "groom_width", "groom_color"}
    check(arb["groom_guide"], np.full(n, kind), 6, 1, "uni")
    groups = check(arb["groom_group_id"], _read_int_attr(data, "groom_group_id"), 6, 1, "uni")
    ids = _read_int_attr(data, "groom_id").copy()
    if kind == 0:
        used = set(guide_ids)
        fresh = max(int(ids.max()), *guide_ids) + 1
        for i, attr in enumerate(ids):
            if attr in used:
                ids[i], fresh = fresh, fresh + 1
            else:
                used.add(attr)
    ids = check(arb["groom_id"], ids, 6, 1, "uni")
    assert len(np.unique(ids)) == n and not np.intersect1d(ids, guide_ids).size
    check(arb["groom_root_uv"], _read_float_attr(data, "surface_uv_coordinate", "vector", 2), 10, 2, "uni")
    width = _read_float_attr(data, "groom_width" if kind else "radius", "value").astype(np.float64)
    width *= factor * (1 if kind else 2)
    assert np.array_equal(np.frombuffer(arb["groom_width"][4], "<f4"), width.astype(np.float32))
    assert arb["groom_width"][:4] == (2, 10, 1, {
        "arrayExtent": "1", "geoScope": "vtx", "isGeomParam": "true", "podExtent": "1", "podName": "float32_t",
    })
    assert geom["width"] == arb["groom_width"]
    color = "groom_color" if "groom_color" in data.attributes else "source_color"
    rgb = _read_float_attr(data, color, "color", 4)[:, :3]
    assert np.any((rgb[:, 1] != rgb[:, 2]) & (rgb[:, 2] > 0.)), "RGB needs a non-symmetric sentinel"
    check(arb["groom_color"], rgb, 10, 3, "vtx")
    assert arb["groom_color"][3]["interpretation"] == "vector"
    return ids, groups, xyz


def _test_v200_wiring(obj):
    _enable_installed_extension()
    setup = importlib.import_module(f"{PACKAGE}.core.groom_setup")
    source = importlib.import_module(f"{PACKAGE}.core.source_analysis")
    operators = importlib.import_module(f"{PACKAGE}.operators")
    ue = importlib.import_module(f"{PACKAGE}.core.ue_groom_export")
    context = bpy.context
    s = context.scene.mesh_to_groom
    assert s.auto_budget is True
    assert (s.generate_guides, s.guide_count, s.guide_points, s.show_guides) == (True, 300, 32, False)
    s.auto_budget = False
    s.source_mesh = obj
    s.strand_count, s.points_per_strand, s.gn_children = 2000, 24, 2
    s.guide_count, s.guide_points = 192, 40
    s.shader_mode = "SOURCE_TEXTURE"
    with patch.object(setup, "sample_source_colors", wraps=source.sample_source_colors) as sample:
        assert bpy.ops.mesh_to_groom.generate() == {"FINISHED"}
    groom = operators.resolve_active_groom(context)
    guides = setup.find_groom_guides(groom)
    scalp = groom.parent
    assert (guides.name, guides.type, guides.parent) == ("Groom | Guides", "CURVES", scalp)
    assert guides.data.surface == groom.data.surface == scalp
    assert guides.data.surface_uv_map == groom.data.surface_uv_map and not guides.modifiers
    assert guides.hide_render and guides.hide_viewport
    assert len(guides.data.curves) == 192 and all(c.points_length == 40 for c in guides.data.curves)
    assert not _read_int_attr(groom.data, "groom_guide").any() and (_read_int_attr(guides.data, "groom_guide") == 1).all()
    parent = _read_int_attr(guides.data, "xpbd_parent_index")
    assert np.array_equal(_read_int_attr(groom.data, "groom_group_id")[parent], _read_int_attr(guides.data, "groom_group_id"))
    uv = _read_float_attr(guides.data, "groom_root_uv", "vector", 2)
    assert np.array_equal(uv, _read_float_attr(guides.data, "surface_uv_coordinate", "vector", 2))

    # Compare the actual Blender attribute to samples of the same geometry, with and without the excluded faces.
    sample.assert_called_once()
    provenance = sample.call_args.kwargs["provenance"]
    # The real layered forelock on this source used to be misclassified as
    # anatomy; the opposing-ray test below is the positive control.
    assert not provenance.anatomy_triangles.size
    _, _, frame, positions, fallback = sample.call_args.args
    sampled = _read_float_attr(groom.data, "source_color", "color", 4).reshape(2000, 24, 4)[::7]
    filtered, _ = source.sample_source_colors(context, obj, frame, positions[::7], fallback, provenance)
    unfiltered, _ = source.sample_source_colors(context, obj, frame, positions[::7], fallback)
    assert np.array_equal(sampled, filtered)
    changed = np.max(abs(filtered - unfiltered), axis=-1) > 1e-4
    assert changed.any(), changed.sum()
    assert scalp.hide_render, "The standalone UV binding cage must not occlude the fringe"
    opacity = _read_float_attr(scalp.data, "groom_matte_opacity", "value")
    scalp_xyz = np.array([v.co[:] for v in scalp.data.vertices])
    t, az, _ = source.spherical(scalp_xyz)
    chart = np.empty((len(scalp.data.loops), 2), np.float32)
    scalp.data.uv_layers[groom.data.surface_uv_map].uv.foreach_get("vector", chart.ravel())
    vertex_index = np.empty(len(chart), np.int32)
    scalp.data.loops.foreach_get("vertex_index", vertex_index)
    chart_radius = np.empty(len(scalp_xyz), np.float32)
    chart_radius[vertex_index] = np.linalg.norm(chart - .5, axis=1) / .48
    face = (np.cos(az) > .96) & (chart_radius > .88)
    assert face.any() and opacity[face].max() == 0.
    assert opacity[(t < .46) | (np.cos(az) < 0.)].min() == 1.
    assert scalp.data.materials[0].node_tree.nodes["groom_matte_opacity"].attribute_name == "groom_matte_opacity"

    s.show_guides = True
    context.view_layer.update()
    assert not guides.hide_viewport and guides.hide_render
    context.view_layer.objects.active = guides
    assert operators.resolve_active_groom(context) == groom
    assert bpy.ops.mesh_to_groom.update_shader() == {"FINISHED"} and not len(guides.data.materials)
    assert bpy.ops.mesh_to_groom.toggle_sculpt() == {"FINISHED"}
    assert context.mode == "SCULPT_CURVES" and context.view_layer.objects.active == groom
    assert bpy.ops.mesh_to_groom.toggle_sculpt() == {"FINISHED"}
    s.show_guides = False
    assert guides.hide_viewport and guides.hide_render

    def inventory():
        return tuple(set(x.as_pointer() for x in items) for items in (
            bpy.data.objects, bpy.data.meshes, bpy.data.hair_curves, bpy.data.materials, bpy.data.node_groups, bpy.data.collections))

    original = inventory()
    with patch.object(setup, "_modifiers", side_effect=RuntimeError("rollback sentinel")):
        try:
            setup.run_groom_pipeline(context, obj, None, s.to_config())
        except RuntimeError as exc:
            assert str(exc) == "rollback sentinel"
        else:
            raise AssertionError("Expected a transactional generation failure")
    assert inventory() == original and operators.resolve_active_groom(context) == groom
    guide_position = _read_float_attr(guides.data, "position", "vector", 3)
    assert bpy.ops.mesh_to_groom.generate() == {"FINISHED"}
    groom = operators.resolve_active_groom(context)
    guides, scalp = setup.find_groom_guides(groom), groom.parent
    assert sum(map(setup.is_guide_groom, context.scene.objects)) == 1 and guides.name == "Groom | Guides"
    assert np.array_equal(guide_position, _read_float_attr(guides.data, "position", "vector", 3))

    # A translated, rotated and scaled binding scalp exercises conversion while guides are hidden.
    context.scene.unit_settings.system = "METRIC"
    context.scene.unit_settings.scale_length = .25
    scalp.location.x += .24
    scalp.rotation_euler.z += .36
    scalp.scale = (1.25,) * 3
    context.view_layer.update()
    linear = np.asarray(scalp.matrix_world, dtype=np.float64)[:3, :3]
    size = 25. * np.linalg.norm(linear, "fro") / math.sqrt(3.)
    guide_world = guide_position.reshape(192, 40, 3) @ linear.T + np.array(scalp.location)
    render_world = _eval_curves_world(groom)

    def to_ue(xyz):
        x, y, z = np.moveaxis(xyz, -1, 0)
        return 25. * np.stack((-y, -x, z), axis=-1)

    with tempfile.TemporaryDirectory(dir=TEST_SCRATCH) as tmp:
        full_path, only_path = Path(tmp) / "full.abc", Path(tmp) / "guides.abc"
        assert bpy.ops.mesh_to_groom.export_alembic(filepath=str(full_path)) == {"FINISHED"}
        s.ue_export_profile, s.export_xpbd_pins = ue.UE_GUIDES_ONLY, True
        assert bpy.ops.mesh_to_groom.export_alembic(filepath=str(only_path)) == {"FINISHED"}
        assert context.view_layer.objects.active == groom
        g_ids = g_groups = None
        for path, render in ((full_path, True), (only_path, False)):
            reader = _OgawaReadback(path)
            _, top = reader.objects(reader.top)
            props, parts = top["Groom"]
            xform = props[".xform"]
            assert struct.unpack("<16d", xform[".vals"][4]) == tuple(float(i % 5 == 0) for i in range(16))
            for name, version in (("groom_version_major", 1), ("groom_version_minor", 5)):
                assert xform[".userProperties"][name] == (1, 4, 1, {}, struct.pack("<h", version))
            assert set(parts) == ({"Guides", "RenderStrands"} if render else {"Guides"})
            g_ids, g_groups, guide_cm = _assert_curve_sample(parts["Guides"][0][".geom"], guides, to_ue(guide_world), size, 1)
            if render:
                evaluated = groom.evaluated_get(context.evaluated_depsgraph_get())
                _, r_groups, strands_cm = _assert_curve_sample(parts["RenderStrands"][0][".geom"], evaluated,
                                                              to_ue(render_world), size, 0, g_ids.tolist())
                assert strands_cm.shape == (4000, 24, 3) and set(r_groups) == set(g_groups)
        pins_path = only_path.with_suffix(".xpbd_pins.json")
        assert not full_path.with_suffix(".xpbd_pins.json").exists()
        pins = json.loads(pins_path.read_text(encoding="utf-8"))
        assert (pins["guide_count"], pins["cv_count"], pins["units"]) == (192, 40, "cm")
        assert pins["abc_sha256"] == hashlib.sha256(only_path.read_bytes()).hexdigest()
        assert np.array_equal(pins["guide_ids"], g_ids) and np.array_equal(pins["group_ids"], g_groups)
        faces = np.array([p.vertices[:] for p in scalp.data.polygons], "<i4")
        index, bary = np.array(pins["root_triangle_indices"]), np.array(pins["root_barycentrics"])
        assert bary.shape == (192, 3) and (bary >= 0.).all() and np.allclose(bary.sum(axis=1), 1., atol=1e-6)
        assert np.array_equal(faces[index], pins["scalp_triangle_vertices"])
        assert pins["scalp_topology_sha256"] == hashlib.sha256(faces).hexdigest()
        local = np.einsum("ij,ijk->ik", bary, np.array([v.co[:] for v in scalp.data.vertices])[faces[index]])
        root_cm = to_ue(local @ np.asarray(scalp.matrix_world)[:3, :3].T + np.array(scalp.location))
        assert np.allclose(root_cm, guide_cm[:, 0], atol=1e-5)
        rest = np.linalg.norm(np.diff(guide_cm.astype(np.float64), axis=1), axis=2)
        assert np.all(rest > 0.) and np.array_equal(rest, pins["rest_lengths"])

        # The direct API must also work without altering a previously exported file after a bad edit.
        original = only_path.read_bytes()
        guides.data.position_data[0].vector.x += .002
        try:
            ue.export_ue_groom_alembic(only_path, groom, profile=ue.UE_GUIDES_ONLY)
        except ValueError as exc:
            assert "pinned rest" in str(exc), exc
        else:
            raise AssertionError("A displaced guide root was exported with outdated pins")
        assert only_path.read_bytes() == original

    s.generate_guides = False
    assert bpy.ops.mesh_to_groom.generate() == {"FINISHED"}
    assert setup.find_groom_guides(operators.resolve_active_groom(context)) is None
    assert not any(map(setup.is_guide_groom, context.scene.objects))
    _test_nested_convex_color(source)
    print(f"V200 WIRING: ex06 forelock retained; {int(changed.sum())} filtered CV color changes; "
          f"{int(face.sum())} clear anterior scalp vertices; Ogawa readback 4000 render + 192 x 40 guides, and 192 guides only",
          flush=True)


def _test_nested_convex_color(source):
    """Positive control: a closed insert behind the exterior cannot dye fibers."""
    import bmesh

    context = bpy.context
    bm = bmesh.new()
    mesh = bpy.data.meshes.new("Nested anatomy provenance test")
    obj = bpy.data.objects.new(mesh.name, mesh)
    materials = []
    try:
        exterior, insert = (.95, .43, .12), (.01, .03, .98)
        for i, (radius, center, color) in enumerate(((.49, (-.06, 0., -.04), exterior),
                                                       (.205, (.145, 0., -.08), insert))):
            sphere = bmesh.ops.create_uvsphere(bm, u_segments=48-i*8, v_segments=32, radius=radius,
                                              matrix=Matrix.Translation(center))
            for v in sphere["verts"]:
                for f in v.link_faces:
                    f.material_index = i
            material = bpy.data.materials.new(f"Provenance fixture {i}")
            materials.append(material)
            material.diffuse_color = (*color, 1.)
            material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (*color, 1.)
            mesh.materials.append(material)
        bm.to_mesh(mesh)
        mesh.update()
        context.scene.collection.objects.link(obj)
        context.view_layer.update()
        evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
        frame = source.CanonicalFrame(np.zeros(3), 1., "POS_X")
        cfg = source.GroomConfig(separate_accessories=False)
        geometry, anatomy = source._cascade_geometry(evaluated, frame, cfg, detect_insert=True)
        source._mesh_snapshot(evaluated)
        provenance = source._face_provenance(evaluated.data, geometry[0], geometry[1], anatomy)
        assert len(provenance.anatomy_triangles) >= 2000 and not np.intersect1d(
            provenance.anatomy_triangles, provenance.exterior_triangles).size
        at = np.array([[[.351, .0, -.08], [.341, .05, -.08], [.341, -.05, -.08]]])
        filtered, _ = source.sample_source_colors(context, obj, frame, at, exterior, provenance)
        raw, _ = source.sample_source_colors(context, obj, frame, at, exterior)
        np.testing.assert_allclose(filtered[0, :, :3], np.tile(exterior, (3, 1)), atol=1e-6)
        np.testing.assert_allclose(raw[0, :, :3], np.tile(insert, (3, 1)), atol=1e-6)
    finally:
        bm.free()
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        for material in materials:
            bpy.data.materials.remove(material)


def _test_connected_section_geometry(synth):
    """A known 3D side lock, with a distinct lock across an empty gap."""
    from types import SimpleNamespace
    from mathutils.bvhtree import BVHTree

    x = (.56, .51)
    y = (-.055, .055)
    z = (-.70, -.12)
    slab = np.array([(a, b, c) for a in x for c in z for b in y])
    adjacent = slab + (0., .135, 0.)
    sides = np.array(((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                      (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)))
    tree = BVHTree.FromPolygons(np.vstack((slab, adjacent)).tolist(), np.vstack((sides, sides + 8)).tolist())
    path = np.column_stack((np.full(32, x[0]), np.zeros(32), np.linspace(-.22, -.61, 32)))
    outside = SimpleNamespace(bed=SimpleNamespace(gap=lambda p: np.ones(p.shape[:-1])),
                              head=None, cranial_canopy=None)
    offset, inward, _, area = synth._connected_section(path, tree, outside)
    sections = path[:, None] + offset
    assert np.max(sections[:, :, 1]) < .056, "The section crossed to a separate lock"
    assert np.allclose(np.ptp(sections[4:-4, :, 1], axis=1), .094, atol=.004)
    assert np.allclose(np.linalg.norm(inward[4:-4], axis=2), .05, atol=.002)
    assert np.min(area[4:-4]) > .003


def test_auto_budget_contract() -> None:
    types = importlib.import_module(f"{PACKAGE}.core.types")
    synth = importlib.import_module(f"{PACKAGE}.core.strand_synthesis")
    assert types.GroomConfig().auto_budget is True
    manual = types.GroomConfig(auto_budget=False, strand_count=2000, points_per_strand=24)
    resolved = synth.resolve_auto_budget(None, manual)
    assert (resolved.auto_budget, resolved.strand_count, resolved.points_per_strand) == (False, 2000, 24)


def test_v200_fast(work, selected=()):
    source = importlib.import_module(f"{PACKAGE}.core.source_analysis")
    synth = importlib.import_module(f"{PACKAGE}.core.strand_synthesis")
    types = importlib.import_module(f"{PACKAGE}.core.types")
    test_auto_budget_contract()
    _test_connected_section_geometry(synth)
    cases = [(f"ex{i:02}", work / f"ex{i:02}" / "model.glb", "POS_X") for i in range(1, 13)]
    cases.extend((("Bunny-Bob", BUNNY_GLB, "POS_X"), ("Blue Hair", BLUE_GLB, "NEG_Y"),
                  ("Blonde_Twintails_P2", TWIN_GLB, "POS_X"), ("Bun_Braid_P2", BUN_BRAID_GLB, "POS_X")))
    assert set(selected).issubset({name for name, _, _ in cases}), selected
    auto_resolved = {}
    for name, path, axis in cases:
        if selected and name not in selected:
            continue
        assert path.is_file(), path
        bpy.ops.wm.read_factory_settings(use_empty=True)
        assert bpy.ops.import_scene.gltf(filepath=str(path)) == {"FINISHED"}
        obj = max((o for o in bpy.context.scene.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
        config = types.GroomConfig(auto_budget=False, strand_count=2000,
                                   shader_mode="SOURCE_TEXTURE" if name == "ex06" else "OMBRE")
        analysis = source.analyze_source(bpy.context, obj, None, config)
        assert analysis.frame.front_axis == axis, (name, analysis.stats["front_scores"])
        scale = analysis.frame.scale_to_canon
        assert np.linalg.norm(analysis.scalp.vertices / scale, axis=1).min() > .08
        if name == "ex03":
            explicit = source.analyze_source(bpy.context, obj, None, replace(config, front_axis=axis))
            assert np.allclose(analysis.scalp.vertices, explicit.scalp.vertices)
            transform = obj.matrix_world.copy()
            obj.matrix_world = (Matrix.Translation((.4, -.3, .7)) @ Matrix.Rotation(-math.pi/2., 4, "Z") @
                                Matrix.Scale(.7, 4) @ transform)
            bpy.context.view_layer.update()
            reoriented = source.analyze_source(bpy.context, obj, None, config)
            assert reoriented.frame.front_axis == "NEG_Y"
            assert np.allclose(analysis.scalp.vertices / scale,
                               reoriented.scalp.vertices / reoriented.frame.scale_to_canon, atol=.003)
            obj.matrix_world = transform
            bpy.context.view_layer.update()
        if name in {"ex02", "ex06"}:
            provenance = analysis.face_provenance
            assert not provenance.anatomy_triangles.size, "A thin forelock must not be culled as a sphere"
            assert not np.intersect1d(provenance.accessory_triangles, provenance.exterior_triangles).size
            hit, _, _, _ = analysis.hair_tree.ray_cast((.8, .0, .14), (-1., 0., 0.), .8)
            assert hit is not None and hit.x > .32, (name, hit)
        if name == "Bunny-Bob":
            assert not analysis.cascade and analysis.updo is None and analysis.cranial_canopy is None
            _check_crease(analysis)
        elif name == "Blue Hair":
            assert analysis.cascade and len(analysis.accessories) == 5
        elif name == "Blonde_Twintails_P2":
            assert analysis.gathered_crown is not None and len(analysis.gathered_crown.attachments) == 2
        elif name == "Bun_Braid_P2":
            assert analysis.updo is not None and analysis.updo.hanging is not None and analysis.updo.temple is not None
        styles = types.BUN_STYLE_VALUES if analysis.updo is not None else (config.bun_style,)
        budgets = (2000, 48000) if name == "ex09" else (2000,)
        for budget in budgets:
            for style in styles:
                cfg = replace(config, strand_count=budget, bun_style=style)
                d = synth.synthesize_strands(analysis, cfg)
                assert d.positions.shape == (budget, cfg.points_per_strand, 3)
                assert np.isfinite(d.positions).all() and not np.any(d.component == -1), name
                p = d.positions / scale
                assert np.max(np.linalg.norm(p[:, 0] - analysis.scalp.roots(d.root_uv), axis=1)) < 2e-6
                _assert_guide_contract(analysis, d, cfg)
                step = np.diff(p, axis=1)
                length = np.linalg.norm(step, axis=2)
                tangents = source.unit(step)
                reversals = np.mean(np.any((tangents[:, 1:] * tangents[:, :-1]).sum(axis=2) < -.5, axis=1))
                if name in {"ex04", "ex05", "ex08"}:
                    assert length.max() < .066 and reversals < .015 and np.any(d.foreground_tier == synth._FRINGE), name
                if name == "ex08":
                    assert len(analysis.side_plaits) == 2 and d.braid_bundle is not None
                    for sign in (-1, 1):
                        bundles = d.braid_bundle[(sign*p[:, -1, 1] > .25) & (d.braid_bundle >= 0)]
                        assert np.bincount(bundles, minlength=3).min() > 12
                    assert {8, 9}.issubset(set(d.guides.group_id))
                if name == "ex06":
                    assert d.stats["source_ribbons"] < 650 and 2*d.stats["flow_clusters"] < d.stats["raw_flow_paths"], d.stats
                if name in {"ex03", "ex07", "ex11"}:
                    mid = .5 * (p[:, 1:] + p[:, :-1])
                    if name == "ex07":
                        near = (mid[..., 0] < -.075) & (abs(mid[..., 1]) < .25) & (mid[..., 2] < -.32)
                        # Both long side masses must survive, or deleting a
                        # tail could falsely pass the phantom curtain test.
                        tips = p[p[:, -1, 2] < -.72, -1, 1]
                        side_counts = (int(np.sum(tips > .26)), int(np.sum(tips < -.26)))
                        assert min(side_counts) > 60, name
                    elif name == "ex03":
                        near = (mid[..., 2] > .16) & (np.linalg.norm(mid, axis=2) > .41)
                        first = length[:, :6].sum(axis=1)
                        assert np.mean(first > .20) < .40 and reversals < .01
                    if name in {"ex03", "ex07"}:
                        largest_gap = float(np.max(synth._clearance_samples(analysis.hair_tree, mid[near]), initial=0.))
                        assert largest_gap < .061, name
                        print("V200", name, "support_max", round(largest_gap, 4),
                              "six_span_over_.20" if name == "ex03" else "deep_side_strands",
                              round(float(np.mean(first > .20)), 4) if name == "ex03" else side_counts, flush=True)
                if name == "ex11":
                    center_back = ((mid[..., 0] < -.05) & (mid[..., 1] >= -.20) &
                                   (mid[..., 1] <= .10) & (mid[..., 2] < -.45))
                    assert int(center_back.sum()) > 64, "ex11 center-back occupancy was dropped"
                    large_cfg = replace(config, strand_count=96000, points_per_strand=56, generate_guides=False)
                    large = synth.synthesize_strands(analysis, large_cfg)
                    assert large.positions.shape == (96000, 56, 3)
                    assert np.isfinite(large.positions).all() and np.isfinite(large.radius).all()
                    print("V230 96k x 56 SMOKE", name, "fallback_rate",
                          round(float(large.stats.get("section_fallback_rate", 0.)), 5), flush=True)
                if name == "ex07":
                    center_curtain = ((mid[..., 0] < -.075) & (abs(mid[..., 1]) < .25) &
                                      (mid[..., 2] < -.32))
                    curtain_gap = synth._clearance_samples(
                        analysis.hair_tree, mid.reshape(-1, 3)).reshape(mid.shape[:-1])
                    assert int((center_curtain & (curtain_gap > .052)).sum()) == 0, (
                        "ex07 unsupported center-back curtain returned")
                if analysis.flow_mode == "CONNECTED":
                    assert d.stats["supported_scalp_cells"] > 190 and d.stats["uncovered_scalp_area_fraction"] < .075, (name, d.stats)
                    if name == "ex07":
                        assert d.stats["section_width_p50"] > .040, d.stats
                    print("VOLUME", name, "width", round(d.stats["section_width_p50"], 4),
                          "depth", round(d.stats["section_depth_p50"], 4), flush=True)
                if name == "Bun_Braid_P2":
                    assert d.stats["bun_style"] == style and {5, 6, 7}.issubset(set(d.guides.group_id)), style
                group, _ = synth._guide_regions(d, analysis)
                assert set(group) == set(d.guides.group_id), (name, style, set(group) - set(d.guides.group_id))
                print("V200", name, budget, style if analysis.updo else analysis.flow_mode,
                      "locks", d.stats["source_ribbons"], "guides", len(d.guides.positions),
                      "cv_max", round(float(length.max()), 4), "reversal_pct", round(100*float(reversals), 2),
                      "uncovered_area", d.stats.get("uncovered_scalp_area_fraction"), flush=True)
        if name == "ex04":
            setup = importlib.import_module(f"{PACKAGE}.core.groom_setup")
            cfg = replace(config, hide_source_mesh=False)
            result = setup.run_groom_pipeline(bpy.context, obj, None, cfg)
            groom = bpy.data.objects[result.groom_object_name]
            assert _eval_curves_world(groom).shape == (cfg.strand_count * cfg.gn_children, cfg.points_per_strand, 3)
        if name == "ex05":
            variant = replace(config, guide_count=180, points_per_guide=40)
            first = synth.synthesize_strands(analysis, variant)
            second = synth.synthesize_strands(analysis, variant)
            _assert_guide_contract(analysis, first, variant)
            assert np.array_equal(first.guides.positions, second.guides.positions)
            assert np.array_equal(first.guides.parent_index, second.guides.parent_index)
        if name == "ex06":
            _test_v200_wiring(obj)
        if name in {"ex07", "Bunny-Bob"}:
            manual = synth.resolve_auto_budget(analysis, replace(config, auto_budget=False, strand_count=2000, points_per_strand=32))
            assert (manual.strand_count, manual.points_per_strand) == (2000, 32)
            auto_resolved[name] = synth.resolve_auto_budget(analysis, replace(config, auto_budget=True))
    if {"ex07", "Bunny-Bob"}.issubset(auto_resolved):
        long_cfg, short_cfg = auto_resolved["ex07"], auto_resolved["Bunny-Bob"]
        assert long_cfg.strand_count > short_cfg.strand_count, (long_cfg, short_cfg)
        assert long_cfg.points_per_strand > short_cfg.points_per_strand, (long_cfg, short_cfg)
        assert long_cfg.guide_count > short_cfg.guide_count, (long_cfg, short_cfg)
        assert long_cfg.cranial_share < short_cfg.cranial_share, (long_cfg, short_cfg)


def _legacy_suite(work=TEST_WORK):
    test_case_a_raw_glb()
    test_case_b_human_scale_neg_y_with_head()
    test_case_c_blue_long_curly_with_accessories()
    test_cascade_seed_and_spline_contracts()
    test_lock_potential()
    test_cascade_fiber_radius_head_scale()
    test_bunny_part_and_seed()
    test_gathered_twintails()
    test_cascade_roof_and_finish()
    test_source_color_sampling()
    test_asymmetric_updo()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    assert bpy.ops.import_scene.gltf(filepath=str(work / "ex06" / "model.glb")) == {"FINISHED"}
    obj = max((o for o in bpy.context.scene.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
    _test_v200_wiring(obj)
    print(f"ALL E2E TESTS PASSED: {PACKAGE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("legacy", "v200-fast"), default="legacy")
    parser.add_argument("--work", type=Path, default=TEST_WORK)
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    if args.suite == "legacy":
        _legacy_suite(args.work)
    else:
        test_v200_fast(args.work, args.case)
        print("V200 FAST TESTS PASSED", flush=True)
