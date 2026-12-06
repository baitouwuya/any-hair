"""Blender headless tests & multi-view visual diagnostic renderer for AnyHair Hair Cards.

Run tests:
    blender -b --factory-startup --python-exit-code 1 -P tests/test_cards_blender.py
Run tests + multi-view diagnostic boards:
    blender -b --factory-startup --python-exit-code 1 -P tests/test_cards_blender.py -- --render-dir <out_dir>
"""
from __future__ import annotations

import argparse
from colorsys import hsv_to_rgb
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from time import perf_counter

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))

sys.dont_write_bytecode = True

import any_hair
from any_hair.core.card_mesh_strips import _LeafCourse, _leaf_envelope, _make_leaf
from any_hair.core.card_setup import (
    CardConfig,
    export_hair_cards_gltf,
    is_hair_cards,
    run_cards_pipeline,
)
from any_hair.core.card_v5_fitter import _atlas_padding
from any_hair.core.types import GroomConfig

EX04_GLB = Path("D:/Staging/mesh-to-groom/TestSet-12/work/ex04/model.glb")
EX07_GLB = Path("D:/Staging/mesh-to-groom/TestSet-12/work/ex07/model.glb")
EX08_GLB = Path("D:/Staging/mesh-to-groom/TestSet-12/work/ex08/model.glb")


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


def _assert_quad_strips(test, mesh, budget, atlas_size=None, style="REALISTIC"):
    mesh.calc_loop_triangles()
    test.assertLessEqual(len(mesh.loop_triangles), budget)
    test.assertEqual(len(mesh.loop_triangles), 2 * len(mesh.polygons))
    areas = np.empty(len(mesh.loop_triangles), dtype=np.float32)
    mesh.loop_triangles.foreach_get("area", areas)
    test.assertTrue(np.all(areas > 0), "Every quad should triangulate without collapsed cells")
    loops = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    uv = np.empty((len(loops), 2), dtype=np.float32)
    mesh.uv_layers.active.uv.foreach_get("vector", uv.ravel())
    vertex_uv = np.empty((len(mesh.vertices), 2), dtype=np.float32)
    vertex_uv[loops] = uv
    test.assertTrue(np.array_equal(vertex_uv[loops], uv))
    faces = loops.reshape(-1, 4)
    tiles = np.empty(len(faces), dtype=np.int32)
    mesh.attributes["card_tile"].data.foreach_get("value", tiles)
    dv = np.diff(vertex_uv[:, 1])
    starts = np.r_[0, np.flatnonzero(dv < 0) + 1, len(vertex_uv)]
    xyz = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", xyz.ravel())
    face_cursor = 0
    card_ids = np.empty(len(faces), dtype=np.int32)
    mesh.attributes["card_id"].data.foreach_get("value", card_ids)
    layers = np.empty(len(faces), dtype=np.int32)
    mesh.attributes["card_layer"].data.foreach_get("value", layers)
    for serial, (start, end) in enumerate(zip(starts[:-1], starts[1:])):
        rows = np.r_[0, np.flatnonzero(dv[start:end - 1] > 0) + 1, end - start]
        cols = rows[1]
        test.assertTrue(np.all(np.diff(rows) == cols))
        row_count = len(rows) - 1
        test.assertGreaterEqual(row_count, 8, "Every v11 card must have at least eight longitudinal rows")
        test.assertIn(cols, (2, 3, 4), "v11 cards use two, three, or four transverse rails")
        strip_uv = vertex_uv[start:end].reshape(-1, cols, 2)
        test.assertTrue(np.all(np.diff(strip_uv[:, :, 0], axis=1) > 0))
        test.assertTrue(np.array_equal(strip_uv[:, :, 0], np.broadcast_to(strip_uv[0, :, 0], strip_uv.shape[:2])))
        test.assertTrue(np.all(np.diff(strip_uv[:, 0, 1]) > 0))
        ribbon = xyz[start:end].reshape(-1, cols, 3)
        widths = np.linalg.norm(ribbon[:, -1] - ribbon[:, 0], axis=1)
        length = np.linalg.norm(np.diff(ribbon.mean(axis=1), axis=0), axis=1).sum()
        test.assertGreater(length, 1.5 * np.median(widths), "Cards must be longitudinal ribbons")
        ids = np.arange(start, end).reshape(-1, cols)
        cells = np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), axis=-1).reshape(-1, 4)
        cells_rev = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), axis=-1).reshape(-1, 4)
        actual_cells = faces[face_cursor:face_cursor + len(cells)]
        test.assertTrue(
            np.array_equal(actual_cells, cells) or np.array_equal(actual_cells, cells_rev),
            "Card polygons must form a consistent quad-strip grid",
        )
        tile = int(tiles[face_cursor])
        test.assertIn(tile, range(6))
        test.assertTrue(np.all(tiles[face_cursor:face_cursor + len(cells)] == tile))
        test.assertTrue(np.all(card_ids[face_cursor:face_cursor + len(cells)] == serial),
                        "The face ID must identify one complete ABI card range")
        layer = int(layers[face_cursor])
        test.assertIn(layer, (0, 1, 2))
        test.assertTrue(np.all(layers[face_cursor:face_cursor + len(cells)] == layer))
        if style == "REALISTIC":
            max_w = float(np.max(widths))
            if tile >= 4:
                test.assertLess(widths[-1], 0.10 * max_w, "Single-tip ribbons must taper cleanly")
            elif tile in (2, 3):
                test.assertGreater(widths[-1], 0.35 * max_w, "Multi-tip ribbons keep width for forked tips")
            else:
                test.assertGreater(widths[-1], 0.55 * max_w, "Blunt ribbons keep straight-cut hem width")
        if atlas_size:
            if style == "ANIME":
                tile_lo = tile / 6.0
                tile_hi = (tile + 1) / 6.0
                test.assertGreater(float(strip_uv[0, 0, 0]), tile_lo)
                test.assertLess(float(strip_uv[-1, -1, 0]), tile_hi)
                test.assertGreater(float(strip_uv[-1, -1, 0] - strip_uv[0, 0, 0]), 0.14)
                test.assertGreater(float(strip_uv[0, 0, 1]), 0.0)
                test.assertLess(float(strip_uv[-1, -1, 1]), 1.0)
                test.assertGreater(float(strip_uv[-1, -1, 1] - strip_uv[0, 0, 1]), 0.95)
            else:
                pad_x, pad_y = _atlas_padding(atlas_size, atlas_size)
                u0 = (tile * atlas_size // 6 + pad_x) / atlas_size
                u1 = ((tile + 1) * atlas_size // 6 - pad_x) / atlas_size
                v0 = pad_y / atlas_size
                v1 = 1.0 - v0
                np.testing.assert_allclose(strip_uv[0, 0], (u0, v0), atol=1e-6)
                np.testing.assert_allclose(strip_uv[-1, -1], (u1, v1), atol=1e-6)
        face_cursor += len(cells)
    test.assertEqual(face_cursor, len(faces))
    card_count = len(starts) - 1
    if budget == 15000:
        if style == "ANIME":
            test.assertGreaterEqual(card_count, 80)
            test.assertLessEqual(card_count, 180)
            test.assertGreaterEqual(len(mesh.loop_triangles) / card_count, 60.0)
        else:
            test.assertGreaterEqual(card_count, 140)
            test.assertLessEqual(card_count, 240)
            test.assertGreaterEqual(len(mesh.loop_triangles) / card_count, 40.0)
    if style == "REALISTIC":
        test.assertEqual(set(tiles), set(range(6)))


class HairCardsBlenderTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_scene()

    def test_operator_registration_and_presets(self) -> None:
        s = bpy.context.scene.any_hair
        self.assertEqual(s.output_mode, "CURVES")
        self.assertEqual(s.card_style, "REALISTIC")
        s.card_style = "ANIME"
        self.assertEqual(s.to_card_config().style, "ANIME")
        s.card_style = "REALISTIC"
        self.assertEqual(s.card_atlas_resolution, "2048")
        bpy.ops.any_hair.apply_card_preset(preset="LOW")
        self.assertEqual(s.card_triangle_budget, 5000)
        self.assertEqual(s.card_profile, "VFOLD")
        bpy.ops.any_hair.apply_card_preset(preset="MEDIUM")
        self.assertEqual(s.card_triangle_budget, 15000)
        self.assertEqual(s.card_profile, "ARCH")
        bpy.ops.any_hair.apply_card_preset(preset="HIGH")
        self.assertEqual(s.card_triangle_budget, 35000)

    def test_leaf_profile_and_radial_clearance(self) -> None:
        t = np.linspace(0.0, 1.0, 1001)
        width = _leaf_envelope(t, 0.86)
        self.assertTrue(np.all(np.diff(width[:240]) >= 0))
        self.assertTrue(np.allclose(width[240:590], 1.0))
        self.assertTrue(np.all(np.diff(width[590:]) <= 0))
        self.assertLess(width[-1], 0.02)

        # Coincident input curves are a worst-case clearance check. In the
        # real fitter the two tiers use different courses.
        center = np.column_stack((t * 0, t * 0, -t))
        outward = np.broadcast_to((0.0, 1.0, 0.0), center.shape)
        across = np.broadcast_to((1.0, 0.0, 0.0), center.shape)
        course = _LeafCourse(center, across, outward, np.ones_like(center), 0.155, 1.0, "body")
        for profile, base_rails, hero_rails in (("ARCH", 3, 4), ("VFOLD", 3, 3), ("FLAT", 2, 2)):
            with self.subTest(profile=profile):
                inner = _make_leaf(course, 0, 0, profile, True)
                outer = _make_leaf(course, 1, 0, profile, True)
                self.assertEqual(inner.points.shape[1], base_rails)
                self.assertEqual(outer.points.shape[1], hero_rails)
                self.assertTrue(np.all(outer.points[..., 1].min(axis=1) - inner.points[..., 1].max(axis=1) >= 0.0449))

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
        self.assertEqual(cards.get("any_hair_cards_source"), src)
        self.assertEqual(cards.get("any_hair_geometry_solver"), "v11_clean_silky_leaf_cards")
        self.assertEqual(cards.get("any_hair_source_triangle_count"), 0)
        self.assertEqual(cards.get("any_hair_native_curve_count"), 12000)
        mesh = cards.data
        _assert_quad_strips(self, mesh, 15000, 2048)
        _assert_overlap_reduction(self, mesh, "ex04")
        self.assertGreater(len(mesh.loop_triangles), 10000)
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

        atlas = mat.node_tree.nodes["AtlasColor"].image
        w, h = atlas.size
        self.assertEqual((w, h), (2048, 2048))
        rgba = np.empty((h, w, 4), dtype=np.float32)
        atlas.pixels.foreach_get(rgba.ravel())
        alpha = rgba[..., 3]
        self.assertGreater(float(rgba[..., :3][alpha == 0].min()), 0.0)
        self.assertTrue(np.any((alpha > 0) & (alpha < 0.42)))
        density = [float(alpha[h//4:h//2, i*w//6:(i+1)*w//6].mean()) for i in range(6)]
        self.assertGreater(min(density[:5]), 0.70)
        self.assertGreater(min(density[:5]), density[5])
        hem = [float(alpha[int(0.80 * h):int(0.95 * h), i*w//6:(i+1)*w//6].mean()) for i in range(6)]
        self.assertGreater(min(hem[:2]), max(hem[2:4]), "Blunt tiles (0-1) stay fuller near the hem than multi-tip tiles (2-3)")
        self.assertGreater(min(hem[2:4]), 0.08, "Multi-tip tiles (2-3) retain visible forked tips near the hem")
        pad_x, pad_y = _atlas_padding(w, h)
        for tile in range(6):
            first, last = tile * w // 6 + pad_x, (tile + 1) * w // 6 - pad_x
            coverage = alpha[pad_y:h - pad_y, first:last]
            y0, y1 = pad_y + int(0.45 * len(coverage)), pad_y + int(0.88 * len(coverage))
            x0, x1 = first + int(0.17 * coverage.shape[1]), first + int(0.83 * coverage.shape[1])
            split = alpha[y0:y1, x0:x1]
            if tile in (2, 3):
                # Test internal gaps on almost every row of the brush, well
                # away from the tile gutter and before the final empty tip.
                self.assertGreater(float((split == 0.0).mean(axis=1).min()), 0.025)
                self.assertGreater(float((split >= 0.42).mean()), 0.40)
                visible = split > 0.65
                albedo = rgba[y0:y1, x0:x1, 0][visible]
                self.assertGreater(float(np.diff(np.quantile(albedo, (0.1, 0.9)))[0]), 0.085)
            if tile < 2:
                self.assertGreater(float((split > 0.65).mean()), 0.65)
            self.assertTrue(np.any(coverage == 0.0), f"Tile {tile} requires transparent space")
            self.assertTrue(np.any((coverage > 0.04) & (coverage < 0.75)), f"Tile {tile} requires feathered fibers")
        self.assertEqual(mat.node_tree.nodes["AtlasData"].image.alpha_mode, "CHANNEL_PACKED")
        self.assertIn("Feathered Mask Coverage", mat.node_tree.nodes)
        self.assertIn("Partial Fiber Shadows", mat.node_tree.nodes)
        surface = next(n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"]
        preview_shader = surface.links[0].from_socket
        preview_nodes = set(mat.node_tree.nodes)
        preview_links = {(link.from_socket, link.to_socket) for link in mat.node_tree.links}
        normal_array = np.empty((len(mesh.corner_normals), 3), dtype=np.float32)
        mesh.corner_normals.foreach_get("vector", normal_array.ravel())
        self.assertTrue(np.all(np.isfinite(normal_array)))
        self.assertTrue(np.allclose(np.linalg.norm(normal_array, axis=1), 1.0, atol=1e-4))

        # Export GLB and validate glTF 2.0 JSON contract + Blender re-import round-trip.
        with tempfile.TemporaryDirectory() as tmp:
            glb_path = Path(tmp) / "ex04_cards.glb"
            export_hair_cards_gltf(glb_path, cards, context=bpy.context)
            gltf = _parse_glb_json(glb_path)
            self.assertEqual(surface.links[0].from_socket, preview_shader)
            self.assertEqual(set(mat.node_tree.nodes), preview_nodes)
            self.assertEqual({(link.from_socket, link.to_socket) for link in mat.node_tree.links}, preview_links)
            self.assertEqual(gltf["asset"]["version"], "2.0")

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

            # Check the embedded texture, including fine coverage and transparent RGB.
            texture = gltf["textures"][pbr["baseColorTexture"]["index"]]
            image = gltf["images"][texture["source"]]
            self.assertEqual(image["mimeType"], "image/png")
            view = gltf["bufferViews"][image["bufferView"]]
            glb = glb_path.read_bytes()
            json_length = struct.unpack_from("<I", glb, 12)[0]
            start = 28 + json_length + view.get("byteOffset", 0)
            atlas_png = Path(tmp) / "exported_atlas.png"
            atlas_png.write_bytes(glb[start:start + view["byteLength"]])
            self.assertTrue(np.array_equal(_load_rgba_bottom_up(atlas_png), rgba))

            # Re-import GLB and check world-space bbox & UV bounds parity.
            orig_pts = np.empty((len(mesh.vertices), 3), dtype=np.float32)
            mesh.vertices.foreach_get("co", orig_pts.ravel())
            orig_min, orig_max = orig_pts.min(axis=0), orig_pts.max(axis=0)

            reimp = _import_glb(glb_path)
            rmesh = reimp.data
            rmesh.calc_loop_triangles()
            self.assertEqual(len(rmesh.loop_triangles), len(mesh.loop_triangles))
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

    def test_complex_fixtures_at_default_budget(self) -> None:
        for path in (EX07_GLB, EX08_GLB):
            with self.subTest(fixture=path.parent.name):
                self.assertTrue(path.is_file(), f"Missing fixture: {path}")
                _reset_scene()
                src = _import_glb(path)
                res = run_cards_pipeline(bpy.context, src, None, GroomConfig(), CardConfig())
                self.assertEqual(res.atlas_size, (2048, 2048))
                self.assertEqual(res.stats["metadata"]["native_curve_count"], 12000)
                self.assertEqual(res.stats["metadata"]["source_triangle_count"], 0)
                self.assertTrue(140 <= res.card_count <= 240)
                base, hero, wisps, legacy = res.layer_counts
                self.assertTrue(50 <= base <= 70)
                self.assertTrue(80 <= hero <= 140)
                self.assertTrue(15 <= wisps <= 25)
                self.assertEqual(legacy, 0)
                mesh = bpy.data.objects[res.object_name].data
                _assert_quad_strips(self, mesh, 15000, 2048)
                _assert_overlap_reduction(self, mesh, path.parent.name)

    def test_anime_vrm_mmd_independent_branch(self) -> None:
        from unittest import mock
        from any_hair.core import native_bridge

        for path in (EX04_GLB, EX07_GLB, EX08_GLB):
            with self.subTest(fixture=path.parent.name):
                self.assertTrue(path.is_file(), f"Missing fixture: {path}")
                _reset_scene()
                src = _import_glb(path)
                with mock.patch.object(
                    native_bridge,
                    "solve",
                    side_effect=AssertionError("ANIME branch must stay completely decoupled from Groom"),
                ):
                    res = run_cards_pipeline(
                        bpy.context,
                        src,
                        None,
                        GroomConfig(),
                        CardConfig(style="ANIME", triangle_budget=15000, profile="ARCH"),
                    )
                self.assertEqual(res.atlas_size, (2048, 2048))
                self.assertEqual(res.triangle_count, 15000)
                self.assertTrue(80 <= res.card_count <= 180)
                meta = res.stats["metadata"]
                self.assertEqual(meta["source_triangle_count"], 0)
                self.assertEqual(meta["native_curve_count"], 0)
                archetypes = meta.get("tip_archetype_counts", {})
                self.assertGreater(int(archetypes.get("BLUNT", 0)), 0)
                self.assertGreater(int(archetypes.get("MULTI_TIP", 0)), 0)
                self.assertGreater(int(archetypes.get("SINGLE_TIP", 0)), 0)
                cards = bpy.data.objects[res.object_name]
                self.assertEqual(cards.get("any_hair_card_style"), "ANIME")
                _assert_quad_strips(self, cards.data, 15000, 2048, style="ANIME")
                if path == EX04_GLB:
                    with tempfile.TemporaryDirectory() as tmp:
                        glb_path = Path(tmp) / "anime_cards.glb"
                        export_hair_cards_gltf(glb_path, cards, context=bpy.context)
                        gltf = _parse_glb_json(glb_path)
                        self.assertEqual(gltf["materials"][0]["alphaMode"], "MASK")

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
                CardConfig(triangle_budget=5000, external_atlas_path=str(ext_png), alpha_mode="DITHERED"),
            )
            self.assertTrue(res.uses_external_atlas)
            self.assertEqual(res.atlas_size, (64, 64))
            self.assertLessEqual(res.triangle_count, 5000)
            cards = bpy.data.objects[res.object_name]
            _assert_quad_strips(self, cards.data, 5000)
            material = cards.data.materials[0]
            self.assertEqual(material.node_tree.nodes["Strand Coverage"].inputs[0].links[0].from_socket.name, "Alpha")
            glb_path = Path(tmp) / "external_cards.glb"
            export_hair_cards_gltf(glb_path, cards, context=bpy.context)
            gltf = _parse_glb_json(glb_path)
            self.assertEqual(gltf["materials"][0]["alphaMode"], "BLEND")


def _setup_render(scene, engine):
    scene.render.engine = engine
    if engine == "CYCLES":
        scene.cycles.device = "CPU"
        cycles = bpy.context.preferences.addons.get("cycles")
        if cycles is not None:
            prefs = cycles.preferences
            for backend in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = backend
                    devices = prefs.get_devices_for_type(backend)
                except (RuntimeError, TypeError):
                    continue
                if any(d.type == backend for d in devices):
                    for device in devices:
                        device.use = device.type == backend
                    scene.cycles.device = "GPU"
                    break
        scene.cycles.samples = 32
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 8
        scene.cycles.transparent_max_bounces = 24
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.compression = 55
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -1.70
    world = bpy.data.worlds.new("CardQAWorld")
    bg = world.node_tree.nodes.get("Background")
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
        ldata.energy = (0.62 * energy) * (radius / 0.15) ** 2
        ldata.size = size * radius
        ldata.color = col
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.scene.collection.objects.link(lobj)
        lobj.location = center + Vector(offset) * radius
        direction = center - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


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


def _frame_camera(camera, direction, points, distance, padding):
    center = Vector(0.5 * (points.min(axis=0) + points.max(axis=0)))
    rotation = (-direction).to_track_quat("-Z", "Y")
    right, up = rotation @ Vector((1, 0, 0)), rotation @ Vector((0, 1, 0))
    x, y = points @ np.array(right), points @ np.array(up)
    center += right * float(0.5 * (x.min() + x.max()) - center.dot(right))
    center += up * float(0.5 * (y.min() + y.max()) - center.dot(up))
    camera.location = center + distance * direction
    camera.rotation_euler = rotation.to_euler()
    camera.data.ortho_scale = padding * max(float(np.ptp(x)), float(np.ptp(y)))


def _label_object(scene, camera):
    font = bpy.data.curves.new("QA Panel Label", "FONT")
    font.align_y = "CENTER"
    material = bpy.data.materials.new("QA Panel Text")
    nodes, links = material.node_tree.nodes, material.node_tree.links
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (0.53, 0.60, 0.69, 1)
    links.new(emission.outputs[0], nodes.get("Material Output").inputs["Surface"])
    font.materials.append(material)
    text = bpy.data.objects.new(font.name, font)
    text.parent = camera
    text.visible_shadow = False
    text.visible_diffuse = False
    text.visible_glossy = False
    scene.collection.objects.link(text)
    return text


def _id_preview(canvas, cards):
    """One stable palette entry for each ABI card range, without changing live shaders."""
    copy = cards.copy()
    copy.data = cards.data.copy()
    copy.name = "QA | Hair Card IDs"
    canvas.collection.objects.link(copy)
    copy.hide_set(False)
    mesh = copy.data
    ids = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.attributes["card_id"].data.foreach_get("value", ids)
    turns = (5 ** 0.5 - 1) / 2
    palette = np.array([(*hsv_to_rgb((0.08 + i * turns) % 1.0, 0.76, 0.70 + 0.21 * (i % 5) / 4), 1)
                        for i in range(int(ids.max()) + 1)], dtype=np.float32)
    palette[:, :3] = np.power(palette[:, :3], 2.2)
    colors = np.repeat(palette[ids], 4, axis=0)
    attribute = mesh.color_attributes.new(name="QA Card Palette", type="FLOAT_COLOR", domain="CORNER")
    attribute.data.foreach_set("color", colors.ravel())
    material = bpy.data.materials.new("QA Card IDs")
    if material.node_tree is None:
        material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    shader = tree.nodes.new("ShaderNodeEmission")
    color = tree.nodes.new("ShaderNodeVertexColor")
    color.layer_name = attribute.name
    tree.links.new(color.outputs["Color"], shader.inputs["Color"])
    transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
    mix = tree.nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 1.0
    tree.links.new(transparent.outputs[0], mix.inputs[1])
    tree.links.new(shader.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], output.inputs["Surface"])
    uv = tree.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    atlas = tree.nodes.new("ShaderNodeTexImage")
    atlas.image = cards.data.materials[0].node_tree.nodes["AtlasColor"].image
    tree.links.new(uv.outputs["UV"], atlas.inputs["Vector"])
    coverage = tree.nodes.new("ShaderNodeMapRange")
    coverage.interpolation_type = "SMOOTHERSTEP"
    live_mask = cards.data.materials[0].node_tree.nodes["Feathered Mask Coverage"]
    for entry in ("From Min", "From Max"):
        coverage.inputs[entry].default_value = live_mask.inputs[entry].default_value
    tree.links.new(atlas.outputs["Alpha"], coverage.inputs["Value"])
    mesh.materials.clear()
    mesh.materials.append(material)
    return copy, mix.inputs[0], coverage.outputs[0]


def _card_intersections(mesh):
    """Count inter-card triangle contacts and distinct card pairs on the final mesh."""
    mesh.calc_loop_triangles()
    coordinates = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", coordinates.ravel())
    triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
    faces = np.empty(len(triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", faces)
    card_ids = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.attributes["card_id"].data.foreach_get("value", card_ids)
    card_ids = card_ids[faces]
    tree = BVHTree.FromPolygons(coordinates.tolist(), triangles.tolist(), all_triangles=True)
    contacts = [(i, j) for i, j in tree.overlap(tree) if i < j and card_ids[i] != card_ids[j]]
    pairs = {tuple(sorted((card_ids[i], card_ids[j]))) for i, j in contacts}
    return len(contacts), len(pairs)


def _assert_overlap_reduction(test, mesh, fixture):
    v10_contacts, v10_pairs = {"ex04": (21461, 1213), "ex07": (47132, 2621), "ex08": (14346, 850)}[fixture]
    contacts, pairs = _card_intersections(mesh)
    test.assertLess(contacts, 0.50 * v10_contacts, "Triangle contacts should be at least halved")
    test.assertLess(pairs, 0.68 * v10_pairs, "Fewer cards should penetrate their neighbors")


def _render_fixture_boards(fixture_path, tag, out_dir, engines, closeups_only, render_ids, budget):
    _reset_scene()
    src = _import_glb(fixture_path)
    start = perf_counter()
    res = run_cards_pipeline(
        bpy.context, src, None, GroomConfig(),
        CardConfig(triangle_budget=budget, profile="ARCH", alpha_mode="MASK", alpha_cutoff=0.42),
    )
    cards = bpy.data.objects[res.object_name]
    stats = res.stats["metadata"]
    print(f"{tag} generation {perf_counter() - start:.3f}s | {res.card_count} cards "
          f"{res.layer_counts[:3]} | {res.triangle_count} tris | {res.vertex_count} verts "
          f"| rows {stats['row_count_min']}-{stats['row_count_max']}", flush=True)
    contacts, pairs = _card_intersections(cards.data)
    print(f"{tag} intersections {contacts} triangle contacts, {pairs} card pairs", flush=True)
    pts = np.empty((len(src.data.vertices), 3), dtype=np.float32)
    src.data.vertices.foreach_get("co", pts.ravel())
    matrix = np.asarray(src.matrix_world)
    pts = pts @ matrix[:3, :3].T + matrix[:3, 3]
    radius = max(float(np.linalg.norm(np.ptp(pts, axis=0)) * 0.5), 0.08)
    center = Vector(0.5 * (pts.min(axis=0) + pts.max(axis=0)))
    front = Vector({"POS_X": (1, 0, 0), "NEG_X": (-1, 0, 0), "POS_Y": (0, 1, 0), "NEG_Y": (0, -1, 0)}[
        res.stats["metadata"]["frame"]["front_axis"]
    ])
    up = Vector((0, 0, 1))
    right = front.cross(up).normalized()
    front_depth = pts @ np.array(front)
    bangs = pts[(front_depth >= front_depth.min() + 0.57 * np.ptp(front_depth))
                & (pts[:, 2] > pts[:, 2].max() - 0.47 * np.ptp(pts[:, 2]))]
    cam_obj = bpy.data.objects.new("QACam", bpy.data.cameras.new("QACam"))
    cam_obj.data.type = "ORTHO"
    bpy.context.scene.collection.objects.link(cam_obj)
    scene = bpy.context.scene
    scene.camera = cam_obj
    _add_lights(center, radius)
    cam_obj.data.clip_start = max(0.001, 0.02 * radius)
    label = _label_object(scene, cam_obj)
    views = (("Front", front + 0.03 * up), ("Three-quarter", 0.73 * front + 0.67 * right + 0.10 * up),
             ("Side", right), ("Back", -front + 0.04 * up))
    tmp_png = out_dir / f"_render_{tag}.png"

    def pair(direction, points, size, padding, view, id_pass=None):
        scene.render.resolution_x = scene.render.resolution_y = size
        _frame_camera(cam_obj, direction.normalized(), points, radius * 4, padding)
        scale = cam_obj.data.ortho_scale
        label.location = (-0.475 * scale, 0.468 * scale, -2 * cam_obj.data.clip_start)
        label.data.size = 0.036 * scale
        tiles = []
        if id_pass is None:
            labels = ("Original Source Mesh", "v11 Hair Cards")
        else:
            labels = ("Opaque Geometry", "Alpha Mask")
        for i, title in enumerate(labels):
            label.data.body = f"{view}   /   {title}"
            src.hide_render = id_pass is not None or i != 0
            cards.hide_render = id_pass is not None or i == 0
            if id_pass is not None:
                obj, alpha_socket, coverage = id_pass
                obj.hide_render = False
                tree = alpha_socket.id_data
                for link in list(alpha_socket.links):
                    tree.links.remove(link)
                if i == 1:
                    tree.links.new(coverage, alpha_socket)
            scene.render.filepath = str(tmp_png)
            bpy.ops.render.render(write_still=True)
            tiles.append(_load_rgba_bottom_up(tmp_png))
        return np.concatenate(tiles, axis=1)

    def save_four(path, id_pass=None):
        size = 352
        tiles = [pair(v, pts, size, 1.17, name, id_pass) for name, v in views]
        def row(a, b):
            return np.concatenate((a[:, :size], b[:, :size], a[:, size:], b[:, size:]), axis=1)
        top, bottom = row(*tiles[:2]), row(*tiles[2:])
        _save_rgba_png(path, np.concatenate((bottom, top), axis=0))
        print(f"SAVED {path}", flush=True)

    try:
        for engine in engines:
            start = perf_counter()
            _setup_render(scene, engine)
            suffix = "cycles" if engine == "CYCLES" else "eevee"
            if not closeups_only:
                save_four(out_dir / f"board_{tag}_v11_{suffix}.png")
            bangs_path = out_dir / f"bangs_{tag}_v11_{suffix}.png"
            _save_rgba_png(bangs_path, pair(front + 0.03 * up, bangs, 624, 1.17, "Fringe"))
            print(f"SAVED {bangs_path} ({perf_counter() - start:.2f}s total rendering)", flush=True)
        if render_ids:
            start = perf_counter()
            _setup_render(scene, "CYCLES")
            scene.cycles.samples = 24
            scene.view_settings.view_transform = "Standard"
            scene.view_settings.exposure = 0.0
            id_pass = _id_preview(scene, cards)
            if not closeups_only:
                save_four(out_dir / f"card_id_{tag}_v11.png", id_pass)
            path = out_dir / f"card_id_bangs_{tag}_v11.png"
            _save_rgba_png(path, pair(front + 0.03 * up, bangs, 624, 1.17, "Fringe", id_pass))
            print(f"SAVED {path} ({perf_counter() - start:.2f}s total rendering)", flush=True)
    finally:
        tmp_png.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-dir", type=Path)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--closeups-only", action="store_true")
    parser.add_argument("--ids-only", action="store_true")
    parser.add_argument("--no-ids", action="store_true")
    parser.add_argument("--triangle-budget", type=int, default=15000)
    parser.add_argument("--fixture", choices=("ex04", "ex07", "ex08"), action="append")
    parser.add_argument("--engine", choices=("CYCLES", "BLENDER_EEVEE"), action="append")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not args.render_only:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(HairCardsBlenderTests)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            sys.exit(1)
    if args.render_dir is not None:
        args.render_dir.mkdir(parents=True, exist_ok=True)
        fixtures = {"ex04": EX04_GLB, "ex07": EX07_GLB, "ex08": EX08_GLB}
        engines = () if args.ids_only else args.engine or ("CYCLES", "BLENDER_EEVEE")
        for tag in args.fixture or fixtures:
            _render_fixture_boards(fixtures[tag], tag, args.render_dir, engines, args.closeups_only, not args.no_ids, args.triangle_budget)
