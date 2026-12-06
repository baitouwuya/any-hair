"""Blender headless tests & multi-view visual diagnostic renderer for AnyHair Hair Cards.

Run tests:
    blender -b --factory-startup --python-exit-code 1 -P tests/test_cards_blender.py
Run tests + multi-view diagnostic boards:
    blender -b --factory-startup --python-exit-code 1 -P tests/test_cards_blender.py -- --render-dir <out_dir>
"""
from __future__ import annotations

import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))

import any_hair
from any_hair.core.card_setup import (
    CardConfig,
    export_hair_cards_gltf,
    is_hair_cards,
    run_cards_pipeline,
)
from any_hair.core.types import GroomConfig

def _resolve_fixture(env_var: str, win_default: str, sample_name: str) -> Path:
    configured = os.environ.get(env_var)
    if configured:
        return Path(configured)
    default_path = Path(win_default)
    if default_path.is_file():
        return default_path
    sample_path = ROOT / "web" / "public" / "samples" / sample_name
    return sample_path if sample_path.is_file() else default_path


EX04_GLB = _resolve_fixture("AH_CARDS_EX04_GLB", "D:/Staging/mesh-to-groom/TestSet-12/work/ex04/model.glb", "p2_ex04.glb")
EX07_5M_GLB = _resolve_fixture("AH_CARDS_5M_GLB", "D:/Staging/mesh-to-groom/tripo-h35-eval/signature_5m/ex07/model_5m.glb", "h35_ex07.glb")


def _reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.types.Scene, "any_hair"):
        any_hair.register()


def _import_glb(path: Path) -> bpy.types.Object:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    meshes = [o for o in (set(bpy.data.objects) - before) if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh imported from {path}")
    meshes.sort(key=lambda o: len(o.data.vertices), reverse=True)
    return meshes[0]


def _parse_glb_json(glb_path: Path) -> dict:
    data = glb_path.read_bytes()
    magic, version, _length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"Not a valid glTF 2.0 binary: {glb_path}")
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A:
        raise ValueError("Missing JSON chunk in GLB")
    return json.loads(data[20 : 20 + chunk_len].decode("utf-8"))


class HairCardsBlenderTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_scene()

    def test_operator_registration_and_presets(self) -> None:
        s = bpy.context.scene.any_hair
        self.assertEqual(s.output_mode, "CURVES")
        bpy.ops.any_hair.apply_card_preset(preset="LOW")
        self.assertEqual(s.card_triangle_budget, 5000)
        self.assertEqual(s.card_profile, "VFOLD")
        bpy.ops.any_hair.apply_card_preset(preset="MEDIUM")
        self.assertEqual(s.card_triangle_budget, 15000)
        self.assertEqual(s.card_profile, "ARCH")
        bpy.ops.any_hair.apply_card_preset(preset="HIGH")
        self.assertEqual(s.card_triangle_budget, 35000)

    def test_ex04_generate_cards_and_gltf_roundtrip(self) -> None:
        if not EX04_GLB.is_file():
            self.skipTest(f"Fixture missing: {EX04_GLB}")
        src = _import_glb(EX04_GLB)
        s = bpy.context.scene.any_hair
        s.source_mesh = src
        s.output_mode = "CARDS"
        s.card_triangle_budget = 15000
        s.card_profile = "ARCH"
        s.card_alpha_mode = "MASK"
        s.card_alpha_cutoff = 0.42
        s.card_color_mode = "SOURCE_TINT"

        ret = bpy.ops.any_hair.generate_cards()
        self.assertEqual(ret, {"FINISHED"})

        cards = bpy.context.view_layer.objects.active
        self.assertTrue(is_hair_cards(cards))
        mesh = cards.data
        self.assertGreater(len(mesh.polygons), 10000)
        self.assertLessEqual(len(mesh.polygons), 15000)
        self.assertIn("UVMap", mesh.uv_layers)
        self.assertIn("source_color", mesh.color_attributes)
        self.assertIn("card_layer", mesh.attributes)
        self.assertIn("card_tile", mesh.attributes)
        self.assertEqual(len(mesh.materials), 1)

        # Verify shader update works in-place without losing packed atlas images.
        s.card_roughness = 0.44
        self.assertEqual(bpy.ops.any_hair.update_card_shader(), {"FINISHED"})
        mat = mesh.materials[0]
        tex_nodes = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"]
        self.assertGreaterEqual(len(tex_nodes), 2)
        for n in tex_nodes:
            self.assertIsNotNone(n.image)
            self.assertGreater(n.image.size[0], 0)

        # Export GLB and validate glTF 2.0 JSON contract + Blender re-import round-trip.
        with tempfile.TemporaryDirectory() as tmp:
            glb_path = Path(tmp) / "ex04_cards.glb"
            export_hair_cards_gltf(glb_path, cards, context=bpy.context)
            gltf = _parse_glb_json(glb_path)

            self.assertGreaterEqual(len(gltf.get("meshes", [])), 1)
            prim = gltf["meshes"][0]["primitives"][0]
            attrs = prim["attributes"]
            for req in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "COLOR_0"):
                self.assertIn(req, attrs, f"Missing glTF attribute {req}")

            self.assertGreaterEqual(len(gltf.get("materials", [])), 1)
            gmat = gltf["materials"][0]
            self.assertTrue(gmat.get("doubleSided", False))
            self.assertEqual(gmat.get("alphaMode"), "MASK")
            self.assertAlmostEqual(gmat.get("alphaCutoff", 0.5), 0.42, places=2)
            pbr = gmat.get("pbrMetallicRoughness", {})
            self.assertIn("baseColorTexture", pbr)
            self.assertIn("normalTexture", gmat)

            # Re-import GLB and check world-space bbox & UV bounds parity.
            orig_pts = np.empty((len(mesh.vertices), 3), dtype=np.float32)
            mesh.vertices.foreach_get("co", orig_pts.ravel())
            orig_min, orig_max = orig_pts.min(axis=0), orig_pts.max(axis=0)

            reimp = _import_glb(glb_path)
            rmesh = reimp.data
            self.assertEqual(len(rmesh.polygons), len(mesh.polygons))
            rm = np.asarray(reimp.matrix_world, dtype=np.float64)
            rpts = np.empty((len(rmesh.vertices), 3), dtype=np.float32)
            rmesh.vertices.foreach_get("co", rpts.ravel())
            rpts_w = (rpts @ rm[:3, :3].T + rm[:3, 3]).astype(np.float32)
            self.assertTrue(np.allclose(rpts_w.min(axis=0), orig_min, atol=1e-3))
            self.assertTrue(np.allclose(rpts_w.max(axis=0), orig_max, atol=1e-3))

            ruvs = np.empty((len(rmesh.loops), 2), dtype=np.float32)
            rmesh.uv_layers.active.uv.foreach_get("vector", ruvs.ravel())
            self.assertGreaterEqual(float(ruvs.min()), -1e-4)
            self.assertLessEqual(float(ruvs.max()), 1.0 + 1e-4)

    def test_external_atlas_override(self) -> None:
        if not EX04_GLB.is_file():
            self.skipTest(f"Fixture missing: {EX04_GLB}")
        src = _import_glb(EX04_GLB)
        with tempfile.TemporaryDirectory() as tmp:
            ext_png = Path(tmp) / "ext_atlas.png"
            img = bpy.data.images.new("TempExt", width=64, height=64, alpha=True)
            px = np.ones((64, 64, 4), dtype=np.float32)
            px[:, :, 3] = 0.85
            img.pixels.foreach_set(px.ravel())
            img.filepath_raw = str(ext_png)
            img.file_format = "PNG"
            img.save()
            bpy.data.images.remove(img)

            res = run_cards_pipeline(
                bpy.context,
                src,
                None,
                GroomConfig(),
                CardConfig(triangle_budget=5000, external_atlas_path=str(ext_png)),
            )
            self.assertTrue(res.uses_external_atlas)
            self.assertEqual(res.atlas_size, (64, 64))
            self.assertLessEqual(res.triangle_count, 5000)


def _setup_cycles_cpu(scene: bpy.types.Scene, width: int, height: int, samples: int = 32) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.transparent_max_bounces = 24
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.75
    world = bpy.data.worlds.new("CardQAWorld")
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.14, 0.15, 0.17, 1.0)
        bg.inputs[1].default_value = 0.35
    scene.world = world


def _add_lights(center: Vector, radius: float) -> None:
    specs = [
        ("Key", (1.6, -2.0, 1.4), 55.0, 1.5, (1.0, 0.96, 0.92)),
        ("Fill", (-1.8, -1.4, 0.7), 26.0, 2.0, (0.86, 0.92, 1.0)),
        ("Rim", (0.2, 2.2, 1.6), 48.0, 1.4, (1.0, 0.90, 0.80)),
        ("Top", (0.0, -0.2, 2.4), 22.0, 2.0, (0.98, 0.98, 1.0)),
    ]
    for name, offset, energy, size, col in specs:
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy * (radius / 0.15) ** 2
        ldata.size = size * radius
        ldata.color = col
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.scene.collection.objects.link(lobj)
        lobj.location = center + Vector(offset) * radius
        direction = center - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _make_clay_layer_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("CardLayerClay")
    mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.62
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "card_layer"
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    # Layer 0 base = deep teal, Layer 1 body = warm terracotta clay, Layer 2 breakup = gold, Layer 3 cap = slate blue
    e0 = ramp.color_ramp.elements[0]
    e0.position, e0.color = 0.0, (0.08, 0.36, 0.46, 1.0)
    e1 = ramp.color_ramp.elements[1]
    e1.position, e1.color = 0.25, (0.62, 0.38, 0.26, 1.0)
    e2 = ramp.color_ramp.elements.new(0.55)
    e2.color = (0.78, 0.62, 0.14, 1.0)
    e3 = ramp.color_ramp.elements.new(0.85)
    e3.color = (0.20, 0.24, 0.56, 1.0)
    div = nt.nodes.new("ShaderNodeMath")
    div.operation = "DIVIDE"
    div.inputs[1].default_value = 3.0
    nt.links.new(attr.outputs["Fac"], div.inputs[0])
    nt.links.new(div.outputs["Value"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _save_rgba_png(path: Path, rgba_f32_bottom_up: np.ndarray) -> None:
    h, w, _ = rgba_f32_bottom_up.shape
    img = bpy.data.images.new("_tmp_save", width=w, height=h, alpha=True, float_buffer=False)
    try:
        img.pixels.foreach_set(np.ascontiguousarray(rgba_f32_bottom_up, dtype=np.float32).ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)


def _load_rgba_bottom_up(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        return buf.reshape(h, w, 4)
    finally:
        bpy.data.images.remove(img)


def _render_fixture_board(fixture_path: Path, tag: str, out_dir: Path) -> None:
    _reset_scene()
    src = _import_glb(fixture_path)
    res = run_cards_pipeline(
        bpy.context,
        src,
        None,
        GroomConfig(),
        CardConfig(triangle_budget=15000, profile="ARCH", alpha_mode="MASK", alpha_cutoff=0.42),
    )
    cards = bpy.data.objects[res.object_name]

    # Save atlas color + alpha + normal once for visual inspection.
    if tag == "ex04":
        for img_name, fname in (
            ("AnyHair | Card Atlas Color", "atlas_color_alpha.png"),
            ("AnyHair | Card Atlas Normal", "atlas_normal.png"),
        ):
            img = bpy.data.images.get(img_name)
            if img is not None:
                w, h = img.size
                arr = np.empty(w * h * 4, dtype=np.float32)
                img.pixels.foreach_get(arr)
                arr = arr.reshape(h, w, 4)
                if "Color" in img_name:
                    rgb = np.concatenate([arr[:, :, :3], np.ones((h, w, 1), dtype=np.float32)], axis=2)
                    alp = np.concatenate([np.repeat(arr[:, :, 3:4], 3, axis=2), np.ones((h, w, 1), dtype=np.float32)], axis=2)
                    sheet = np.concatenate([rgb, alp], axis=1)
                    _save_rgba_png(out_dir / fname, sheet)
                else:
                    norm = np.concatenate([arr[:, :, :3], np.ones((h, w, 1), dtype=np.float32)], axis=2)
                    _save_rgba_png(out_dir / fname, norm)

    # Compute world-space bounds from source mesh.
    pts = np.array([src.matrix_world @ Vector(c) for c in src.bound_box], dtype=np.float64)
    center = Vector(pts.mean(axis=0))
    extent = pts.max(axis=0) - pts.min(axis=0)
    radius = max(float(np.linalg.norm(extent) * 0.5), 0.08)

    # Front axis from MtgCanonicalFrame: 1=+X, 2=-X, 3=+Y, 4=-Y (0=auto)
    front_axis = res.stats["metadata"]["frame"]["front_axis"]
    front_vec = {
        1: Vector((1.0, 0.0, 0.0)),
        2: Vector((-1.0, 0.0, 0.0)),
        3: Vector((0.0, 1.0, 0.0)),
        4: Vector((0.0, -1.0, 0.0)),
    }.get(front_axis, Vector((0.0, -1.0, 0.0)))
    up = Vector((0.0, 0.0, 1.0))
    right = front_vec.cross(up).normalized()

    cam_data = bpy.data.cameras.new("QACam")
    cam_data.lens = 65.0
    cam_obj = bpy.data.objects.new("QACam", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    _setup_cycles_cpu(bpy.context.scene, 448, 448, samples=24)
    _add_lights(center, radius)

    dist = radius * 3.1
    views = [
        ("Front", front_vec * dist + up * (radius * 0.08)),
        ("Oblique45", (front_vec * 0.72 + right * 0.69).normalized() * dist + up * (radius * 0.14)),
        ("Side90", right * dist + up * (radius * 0.06)),
        ("Rear", (-front_vec) * dist + up * (radius * 0.10)),
        ("Crown", (up * 0.96 + front_vec * 0.28).normalized() * (dist * 0.95)),
    ]

    orig_mat = cards.data.materials[0]
    clay_mat = _make_clay_layer_material()

    # Rows top-to-bottom: Source, Cards Textured (MASK), Cards Layer Clay (0=Teal 1=Clay 2=Gold)
    rows_arrs = []
    modes = [
        ("Source", True, False, None),
        ("Cards Textured (MASK)", False, True, orig_mat),
        ("Cards Layer Clay", False, True, clay_mat),
    ]
    tmp_png = out_dir / f"_tmp_{tag}.png"

    for _mode_label, show_src, show_cards, mat in modes:
        src.hide_render = not show_src
        src.hide_set(not show_src)
        cards.hide_render = not show_cards
        cards.hide_set(not show_cards)
        if mat is not None:
            cards.data.materials[0] = mat
        tiles = []
        for _vname, offset in views:
            cam_obj.location = center + offset
            cam_obj.rotation_euler = (center - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
            bpy.context.scene.render.filepath = str(tmp_png)
            bpy.ops.render.render(write_still=True)
            tiles.append(_load_rgba_bottom_up(tmp_png))
        rows_arrs.append(np.concatenate(tiles, axis=1))

    # Bottom-up stacking so row 0 (Source) appears at the top of the saved PNG.
    board = np.concatenate(list(reversed(rows_arrs)), axis=0)
    board_path = out_dir / f"board_{tag}_15k.png"
    _save_rgba_png(board_path, board)
    tmp_png.unlink(missing_ok=True)
    print(f"SAVED BOARD: {board_path} ({res.card_count} cards, {res.triangle_count} tris, layers={res.layer_counts})")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    render_dir = None
    filtered = []
    i = 0
    while i < len(argv):
        if argv[i] == "--render-dir" and i + 1 < len(argv):
            render_dir = Path(argv[i + 1])
            i += 2
        else:
            filtered.append(argv[i])
            i += 1

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(HairCardsBlenderTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)

    if render_dir is not None:
        render_dir.mkdir(parents=True, exist_ok=True)
        if EX04_GLB.is_file():
            _render_fixture_board(EX04_GLB, "ex04", render_dir)
        if EX07_5M_GLB.is_file():
            _render_fixture_board(EX07_5M_GLB, "ex07_5m", render_dir)
