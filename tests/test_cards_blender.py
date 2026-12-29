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
import math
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
from test_cards_contract import EX04_GLB, EX07_5M_GLB, resolve_fixture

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

EX07_GLB = resolve_fixture("AH_CARDS_EX07_GLB", "D:/Staging/mesh-to-groom/TestSet-12/work/ex07/model.glb", "p2_ex07.glb")
EX08_GLB = resolve_fixture("AH_CARDS_EX08_GLB", "D:/Staging/mesh-to-groom/TestSet-12/work/ex08/model.glb", "p2_ex08.glb")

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



def _motion_pose(frame, axis):
    from math import pi, sin
    from mathutils import Euler

    t = frame / 47
    envelope = sin(pi * t) ** 1.2
    yaw = .49 * sin(2 * pi * t) * envelope
    nod = .20 * sin(4 * pi * t) * envelope
    roll = -.15 * sin(3 * pi * t) * envelope
    sign = 1 if axis % 2 else -1
    x, y = (roll, nod) if axis < 3 else (-nod, roll)
    return np.asarray(Euler((sign * x, sign * y, yaw), 'XYZ').to_matrix(), dtype=np.float64)


def _temporal_metrics(displacements, materials):
    from any_hair.core.xpbd_conformal_adapter import _compose_quaternion

    vertex = np.linalg.norm(np.diff(displacements, n=2, axis=0), axis=2)
    q = np.asarray(materials)
    # Compare the relative rotations (angular velocities in a common head-local
    # frame), so a change in axis counts even at constant angular speed.
    inverse = np.array([1., -1., -1., -1.])
    velocity = _compose_quaternion(q[1:], q[:-1] * inverse)
    jump = _compose_quaternion(velocity[1:], velocity[:-1] * inverse)
    angular = 2. * np.arctan2(np.linalg.norm(jump[..., 1:], axis=-1), abs(jump[..., 0]))
    maximum, p99, rotation = vertex.max(axis=1), np.quantile(vertex, .99, axis=1), angular.max(axis=1)
    return dict(max_vertex_jerk=float(maximum.max()), p99_vertex_jerk=float(np.quantile(vertex, .99)),
                max_rot_jerk=float(rotation.max()), max_vertex_jerk_by_frame=maximum.tolist(),
                p99_vertex_jerk_by_frame=p99.tolist(), max_rot_jerk_by_frame=rotation.tolist())



def _sculpted_tip_rows(source, cards, motion):
    from mathutils.kdtree import KDTree

    anchor = cards.data.attributes.get('card_sculpted_apex')
    if anchor is None:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    selected = np.empty(len(cards.data.polygons), dtype=bool)
    ids = np.empty(len(selected), dtype=np.int32)
    anchor.data.foreach_get('value', selected)
    cards.data.attributes['card_id'].data.foreach_get('value', ids)
    rows = motion['rows']
    last_row = np.r_[rows['card_id'][1:] != rows['card_id'][:-1], True]
    tips = rows[last_row & np.isin(rows['card_id'], np.unique(ids[selected]))]
    positions = np.array([motion['rest_vertices'][row['first_vertex']:
                         row['first_vertex'] + row['vertex_count']].mean(axis=0) for row in tips])
    tree = KDTree(len(source.data.vertices))
    for vertex in source.data.vertices:
        tree.insert(source.matrix_world @ vertex.co, vertex.index)
    tree.balance()
    hits = [tree.find(Vector(position)) for position in positions]
    return positions, np.asarray([tuple(hit[0]) for hit in hits]), np.asarray([hit[2] for hit in hits])


def _sample_card_motion(rig, axis, advance=None):
    advance = rig.step if advance is None else advance
    for frame in range(48):
        rotation = _motion_pose(frame, axis)
        vertices = advance(rotation) if frame else rig.vertices()
        local = (vertices - rig.center) @ rotation
        yield vertices, local / rig.radius - rig.rest_vertices, rig.material.copy(), rig.metrics(vertices), local + rig.center


def _crossing_triangles(vertices, triangles, cards):
    """Unique triangles at proper cross-card intersections, in skull radii."""
    tree = BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)
    a, b = np.asarray(tree.overlap(tree), dtype=np.intp).reshape(-1, 2).T
    keep = (a < b) & (cards[a] != cards[b])
    a, b = a[keep], b[keep]
    p, q = vertices[triangles[a]], vertices[triangles[b]]

    def normal(points):
        return np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])

    # The BVH can report tangencies. Intersect each triangle with the
    # other's plane, then require a common interval on the line of contact.
    n, m = normal(p), normal(q)
    dp = np.einsum('ijk,ik->ij', p - q[:, :1], m)
    dq = np.einsum('ijk,ik->ij', q - p[:, :1], n)
    proper = ((dp.min(axis=1) < 0.) & (dp.max(axis=1) > 0.) &
              (dq.min(axis=1) < 0.) & (dq.max(axis=1) > 0.))
    line = np.cross(n[proper], m[proper])
    length = np.linalg.norm(line, axis=1)

    def interval(points, distance):
        height = np.einsum('ijk,ik->ij', points[proper], line)
        d = distance[proper]
        other = np.roll(d, -1, axis=1)
        crosses = (d < 0.) != (other < 0.)
        t = np.divide(d, d - other, where=crosses, out=np.zeros_like(d))
        hit = height + t * (np.roll(height, -1, axis=1) - height)
        return np.where(crosses, hit, np.inf).min(axis=1), np.where(crosses, hit, -np.inf).max(axis=1)

    lo, hi = interval(p, dp)
    start, end = interval(q, dq)
    overlap = np.minimum(hi, end) - np.maximum(lo, start) > 1e-6 * length
    return np.unique(np.r_[a[proper][overlap], b[proper][overlap]])


def _ribbon_tips(rows):
    """Take one center-rail sample per card, independent of its length."""
    last = np.r_[rows['card_id'][1:] != rows['card_id'][:-1], True]
    return rows['first_vertex'][last] + 1


def _ribbon_motion_metrics(rig, deltas):
    """Measure the rendered mesh independently of guide/edge certification."""
    rows, tris = rig.rows, rig.tris
    cards = rows['card_id'][rig.vertex_row[tris[:, 0]]]
    tips = _ribbon_tips(rows)
    crossing, folds, new_folds, tip_rms = [], [], [], []
    for frame, delta in enumerate(deltas):
        vertices = rig.rest_vertices + delta
        hit = _crossing_triangles(vertices, tris, cards)
        crossing.append(100. * len(hit) / len(tris))
        a, b, c = vertices[tris.T]
        normal = np.cross(b - a, c - a)
        folded = np.einsum('ij,ij->i', normal[::2], normal[1::2]) <= 0.
        if frame == 0:
            at_rest = folded
        folds.append(int(folded.sum()))
        new_folds.append(int(np.count_nonzero(folded & ~at_rest)))
        tip_rms.append(float(np.sqrt(np.mean(np.sum(delta[tips] ** 2, axis=1)))))
    return dict(rest_pct=crossing[0], peak_pct=max(crossing[1:]), mean_pct=float(np.mean(crossing[1:])),
                rest_folds=folds[0], peak_folds=max(folds[1:]), new_folds=max(new_folds),
                peak_tip_rms_R=max(tip_rms), tip_rms_R=tip_rms, crossing_pct=crossing, folded_quads=folds)


def _motion_summary(gates):
    summary = {key: max(g[key] for g in gates) for key in gates[0] if key != 'affected_motion_groups'}
    summary['affected_motion_groups'] = sorted({group for g in gates for group in g['affected_motion_groups']})
    return summary


def _audit_card_motion(output, styles, tags, render):
    from test_cards_contract import crown_ray_coverage
    from any_hair.core.card_setup import read_card_motion
    from any_hair.core.xpbd_conformal_adapter import bind_cards_blender

    for style in styles:
        folder = output / ('mh' if style == 'REALISTIC' else 'vroid')
        folder.mkdir(parents=True, exist_ok=True)
        for tag in tags:
            _reset_scene()
            source = _import_glb(dict(ex04=EX04_GLB, ex07=EX07_GLB, ex08=EX08_GLB)[tag])
            result = run_cards_pipeline(bpy.context, source, None, GroomConfig(),
                                        CardConfig(style=style, triangle_budget=32000 if style == 'REALISTIC' else 16000,
                                                   atlas_resolution=512 if style == 'REALISTIC' else 1024))
            cards = bpy.data.objects[result.object_name]
            motion = read_card_motion(cards.data)
            rig = bind_cards_blender(cards)
            vertices, deltas, materials, gates, local = zip(*_sample_card_motion(rig, motion['front_axis']))
            maxima = _motion_summary(gates)
            temporal = _temporal_metrics(deltas, materials)
            peak = max(range(len(gates)), key=lambda i: gates[i]['max_dynamic_displacement'])
            coverage = dict(rest=crown_ray_coverage(local[0], motion['triangles'], rig.center,
                                                   motion['head_radii'], motion['front_axis']),
                            at_peak=crown_ray_coverage(local[peak], motion['triangles'], rig.center,
                                                      motion['head_radii'], motion['front_axis']))
            apex, witnesses, errors = _sculpted_tip_rows(source, cards, motion)
            tolerance = 2e-5 * rig.radius
            tips = dict(anchored=len(apex), within_tolerance=int(np.count_nonzero(errors <= tolerance)),
                        unique_source_vertices=len(np.unique(witnesses, axis=0)),
                        tolerance_world=tolerance, max_error_world=float(errors.max(initial=0.)))
            stats = dict(radius=rig.radius, triangles=result.triangle_count, cards=result.card_count,
                         crown_coverage=coverage, tip_alignment=tips, maxima=maxima, temporal=temporal, frames=gates)
            if style == 'REALISTIC':
                stats['surface'] = _ribbon_motion_metrics(rig, deltas)
            (folder / f'{tag}_metrics.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
            print('MOTION', style, tag, rig.radius, maxima,
                  {k: v for k, v in temporal.items() if not k.endswith('_by_frame')}, flush=True)
            if render:
                _render_motion_sequence(folder, tag, cards, motion['front_axis'], vertices, rig.radius)


def _render_motion_sequence(output, tag, cards, axis, poses, radius):
    import subprocess

    scene = bpy.context.scene
    for obj in scene.objects:
        obj.hide_render = obj != cards
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.render_aa = '8'
    shading = scene.display.shading
    shading.light = 'STUDIO'
    shading.studiolight_rotate_z = .4
    shading.color_type = 'OBJECT'
    shading.show_shadows = False
    shading.show_cavity = False
    shading.background_type = 'WORLD'
    scene.world = bpy.data.worlds.new('Motion review background')
    scene.world.color = (.13, .15, .18)
    cards.color = (.51, .30, .18, 1.) if cards.get('any_hair_card_style') == 'REALISTIC' else (.29, .39, .57, 1.)
    scene.view_settings.view_transform = 'Standard'
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    camera = bpy.data.objects.new('Motion review camera', bpy.data.cameras.new('Motion review camera'))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.type = 'ORTHO'
    camera.data.clip_start = .01 * radius
    front = Vector({1: (1., 0., 0.), 2: (-1., 0., 0.), 3: (0., 1., 0.), 4: (0., -1., 0.)}[int(axis)])
    up = Vector((0., 0., 1.))
    right = front.cross(up)
    direction = ((-.78 if tag == 'ex08' else .76) * front + .64 * right + .09 * up).normalized()
    bounds = np.concatenate(poses, axis=0)
    keys = range(12, 18)

    def write_frame(frame, filepath):
        cards.data.vertices.foreach_set('co', np.ascontiguousarray(poses[frame], dtype=np.float32).ravel())
        cards.data.update()
        scene.render.filepath = str(filepath)
        bpy.ops.render.render(write_still=True)

    with tempfile.TemporaryDirectory(prefix=f'{tag}_review_', dir=output) as directory:
        staging = Path(directory)
        scene.render.resolution_x = scene.render.resolution_y = 640
        _frame_camera(camera, direction, bounds, 10 * radius, 1.10)
        for frame in range(len(poses)):
            write_frame(frame, staging / f'frame_{frame:03d}.png')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '24', '-i',
                        str(staging / 'frame_%03d.png'), '-vf', 'setsar=1', '-c:v', 'libx264',
                        '-threads', '4', '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                        str(output / f'{tag}_48f_24fps.mp4')], check=True)
        # Use a fixed zoom and aim for all six tiles, without reframing the
        # swing. Ex07/ex08 emphasize the tips and the gathered sections.
        camera.data.ortho_scale *= .83
        if tag != 'ex04':
            camera.location.z -= .22 * radius
        scene.render.resolution_x = scene.render.resolution_y = 416
        tiles = []
        for frame in keys:
            filepath = staging / f'zoom_{frame:03d}.png'
            write_frame(frame, filepath)
            tiles.append(_load_rgba_bottom_up(filepath))
        _save_rgba_png(output / f'{tag}_frames_12-17.png',
                       np.concatenate([np.concatenate(tiles[3:], axis=1), np.concatenate(tiles[:3], axis=1)], axis=0))

def _parse_glb_json(glb_path: Path) -> dict:
    data = glb_path.read_bytes()
    magic, version, _length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"Not a valid glTF 2.0 binary: {glb_path}")
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A:
        raise ValueError("Missing JSON chunk in GLB")
    return json.loads(data[20 : 20 + chunk_len].decode("utf-8"))


def _assert_v2_quad_mesh(test, mesh, budget, *, style="REALISTIC", expected_tiles=16):
    mesh.calc_loop_triangles()
    test.assertLessEqual(len(mesh.loop_triangles), budget)
    test.assertGreater(len(mesh.polygons), 0)
    if style == "ANIME":
        sizes = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", sizes)
        test.assertEqual(set(sizes), {3, 4})
        test.assertEqual(len(mesh.loop_triangles), int((sizes - 2).sum()))
    else:
        test.assertEqual(len(mesh.loop_triangles), 2 * len(mesh.polygons))
    areas = np.empty(len(mesh.loop_triangles), dtype=np.float32)
    mesh.loop_triangles.foreach_get("area", areas)
    test.assertTrue(np.all(areas > 0), "Every quad must triangulate without collapsed cells")

    uv = np.empty((len(mesh.loops), 2), dtype=np.float32)
    mesh.uv_layers.active.uv.foreach_get("vector", uv.ravel())
    test.assertTrue(np.all(np.isfinite(uv)))
    test.assertGreaterEqual(float(uv.min()), -1e-4)
    test.assertLessEqual(float(uv.max()), 1.0 + 1e-4)

    face_count = len(mesh.polygons)
    card_ids = np.empty(face_count, dtype=np.int32)
    mesh.attributes["card_id"].data.foreach_get("value", card_ids)
    test.assertGreaterEqual(int(card_ids.min()), 0)
    card_count = int(card_ids.max()) + 1
    test.assertEqual(len(np.unique(card_ids)), card_count)

    tiles = np.empty(face_count, dtype=np.int32)
    mesh.attributes["card_tile"].data.foreach_get("value", tiles)
    test.assertGreaterEqual(int(tiles.min()), 0)
    test.assertLess(int(tiles.max()), expected_tiles)

    layers = np.empty(face_count, dtype=np.int32)
    mesh.attributes["card_layer"].data.foreach_get("value", layers)
    test.assertTrue(set(int(v) for v in np.unique(layers)).issubset({0, 1, 2, 3}))

    closed = np.empty(face_count, dtype=np.int32)
    mesh.attributes["card_is_closed_tube"].data.foreach_get("value", closed)
    if style == "ANIME":
        test.assertTrue(np.all(closed == 1), "VRoid Anime locks must be closed 3D tubes")
    else:
        test.assertTrue(np.all(closed == 0), "MetaHuman Realistic cards must be open strips")

    normal_array = np.empty((len(mesh.corner_normals), 3), dtype=np.float32)
    mesh.corner_normals.foreach_get("vector", normal_array.ravel())
    test.assertTrue(np.all(np.isfinite(normal_array)))
    test.assertTrue(np.allclose(np.linalg.norm(normal_array, axis=1), 1.0, atol=1e-4))
    return card_count


def _assert_volumetric_locks(test, mesh, count):
    """Measure the final open sections, one vote per physical lock."""
    from any_hair.core.card_setup import read_card_motion

    test.assertLessEqual(len(mesh.loop_triangles), 30000)
    motion = read_card_motion(mesh)
    rows = motion["rows"]
    start = np.flatnonzero(np.r_[True, np.diff(rows["card_id"]) != 0])
    test.assertEqual(len(start), count)
    np.testing.assert_array_equal(rows["card_id"][start], np.arange(count))
    test.assertEqual(set(rows["layer_id"][start]), {0, 1, 2, 3})
    curved = rows["vertex_count"][start] == 3
    test.assertGreaterEqual(float(curved.mean()), .80)
    spans = np.split(rows, start[1:])
    width = np.array([np.median(r["rest_width"]) for r in spans])
    bow = [np.median(r["rest_thickness"] / r["rest_width"]) for r, ridge in zip(spans, curved) if ridge]
    test.assertGreater(float(np.median(width)), .125 * float(motion["skull_radius"]))
    test.assertGreater(float(np.median(bow)), .035)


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
        self.assertFalse(hasattr(s, "card_profile"))
        bpy.ops.any_hair.apply_card_preset(preset="MEDIUM")
        self.assertEqual(s.card_triangle_budget, 15000)
        self.assertFalse(hasattr(s, "card_include_undercoat_cap"))
        bpy.ops.any_hair.apply_card_preset(preset="HIGH")
        self.assertEqual(s.card_triangle_budget, 35000)
        bpy.ops.any_hair.apply_card_preset(preset="ULTRA")
        self.assertEqual(s.card_triangle_budget, 75000)

    def test_v1_reuses_strip_guides_without_a_volume_scalp(self):
        from any_hair.core import native_bridge as abi
        from test_cards_contract import groom_fingerprint, solve_options
        from test_hair_card_strands import bangs, swatch

        for name in ('bangs', 'swatch'):
            with self.subTest(chart=name):
                _reset_scene()
                if name == 'bangs':
                    obj, head = bangs()
                else:
                    obj, *_ = swatch()
                    head = None
                graph = bpy.context.evaluated_depsgraph_get()
                source = abi.MeshSnapshot(graph, obj)
                barrier = abi.MeshSnapshot(graph, head) if head is not None else None
                options = solve_options(barrier.data if barrier else None, front=4, strands=960)
                count = groom_fingerprint(source.data, options)[-1]
                for lining in (0, abi.AH_CARD_INCLUDE_UNDERCOAT_CAP):
                    cfg = abi.make_card_config(triangle_budget=5000,
                                               flags=abi.AH_CARD_ARCH | abi.AH_CARD_SKIP_BUILTIN_ATLAS | lining)
                    result = abi.solve_cards(source, options, cfg)
                    ranges = result['card_ranges']
                    self.assertGreater(len(np.unique(ranges['guide_curve_index'])), 1)
                    self.assertLess(int(ranges['guide_curve_index'].max()), count)
                    self.assertNotIn(abi.AH_CARD_LAYER_LINING, ranges['layer'])
                    self.assertTrue(np.isfinite(result['vertices']).all())

    def test_cards_v2_group_binding_and_far_origin(self):
        from any_hair.core.card_setup import read_card_motion
        from any_hair.core import native_bridge
        from test_cli_contract import _write_groom_fixture, load_mesh
        from unittest.mock import patch

        def create(data, name):
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata(data.positions, [], data.indices)
            mesh.update()
            obj = bpy.data.objects.new(name, mesh)
            bpy.context.collection.objects.link(obj)
            obj.location = (65536, -131072, 32768)
            return obj

        with tempfile.TemporaryDirectory() as tmp:
            hair, skull, cap = map(load_mesh, _write_groom_fixture(Path(tmp)))
        src, head = create(hair, "Hair"), create(skull, "Head")
        head.data.uv_layers.new(name="UVMap").uv.foreach_set(
            "vector", np.tile(np.array([0., 0., 1., 0., 0., 1.], np.float32), len(skull.indices)))
        head.vertex_groups.new(name="cap").add(list(range(len(cap.positions))), 1., "REPLACE")
        settings = bpy.context.scene.any_hair
        settings.source_mesh, settings.head_mesh = src, head
        settings.output_mode, settings.card_style, settings.front_axis = "CARDS", "ANIME", "NEG_Y"
        settings.scalp_mode, settings.scalp_vertex_group = "HEAD_VERTEX_GROUP", "cap"
        settings.card_triangle_budget, settings.card_atlas_resolution = 5000, "512"
        settings.hide_source_mesh = False
        bpy.context.view_layer.update()
        with patch.object(native_bridge, "solve_cards_v2_blender", wraps=native_bridge.solve_cards_v2_blender) as solve:
            self.assertEqual(bpy.ops.any_hair.generate_cards(), {"FINISHED"})
            self.assertEqual(solve.call_args.kwargs["scalp_vertex_group"], "cap")
        cards = bpy.context.active_object
        self.assertFalse(head.hide_render or src.hide_render or src.hide_get())
        self.assertTrue(is_hair_cards(cards))
        self.assertLess((cards.location - src.location).length, 1.)
        self.assertTrue(.1 < max(cards.dimensions) < 1.)
        self.assertLess(np.abs(read_card_motion(cards.data)["points"]["position"]).max(), 1.)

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
        from unittest import mock
        from any_hair.core import native_bridge

        if not EX04_GLB.is_file():
            self.skipTest(f"Fixture missing: {EX04_GLB}")
        src = _import_glb(EX04_GLB)
        s = bpy.context.scene.any_hair
        s.source_mesh = src
        s.output_mode = "CARDS"
        s.card_style = "REALISTIC"
        s.card_triangle_budget = 30000
        s.card_alpha_mode = "MASK"
        s.card_alpha_cutoff = 0.42
        s.card_color_mode = "SOURCE_TINT"

        with mock.patch.object(
            native_bridge,
            "solve",
            side_effect=AssertionError("REALISTIC v2 must consume Stage 0-2 directly without Groom child synthesis"),
        ):
            ret = bpy.ops.any_hair.generate_cards()
        self.assertEqual(ret, {"FINISHED"})

        cards = bpy.context.view_layer.objects.active
        self.assertTrue(is_hair_cards(cards))
        self.assertEqual(cards.get("any_hair_cards_source"), src)
        self.assertEqual(cards.get("any_hair_geometry_solver"), "native_stage02_realistic_mh_strip_v2")
        self.assertEqual(cards.get("any_hair_source_triangle_count"), 0)
        self.assertEqual(cards.get("any_hair_native_curve_count"), 0)
        self.assertEqual(cards.get("any_hair_material_mode"), "ALPHA")
        mesh = cards.data
        card_count = _assert_v2_quad_mesh(self, mesh, 30000, style="REALISTIC", expected_tiles=16)
        _assert_volumetric_locks(self, mesh, card_count)
        self.assertGreater(len(mesh.loop_triangles), 24000)
        self.assertIn("UVMap", mesh.uv_layers)
        self.assertIn("source_color", mesh.color_attributes)
        self.assertIn("card_layer", mesh.attributes)
        self.assertIn("card_tile", mesh.attributes)
        self.assertIn("structural_lock_id", mesh.attributes)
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
        self.assertGreater(float(rgba[..., :3][alpha == 0].max()), 0.0)
        self.assertTrue(np.any((alpha > 0) & (alpha < 0.42)))
        # Realistic 16-tile atlas uses a 2-row x 8-column layout (256x1024 locks at 2K).
        rows, cols = 2, 8
        tw, th = w // cols, h // rows
        density = [
            float(
                alpha[
                    (i // cols) * th + th // 6:(i // cols) * th + th * 2 // 3,
                    (i % cols) * tw:(i % cols + 1) * tw,
                ].mean()
            )
            for i in range(16)
        ]
        self.assertGreater(min(density[:4]), 0.70, "Dense base tiles (0-3) must have near-opaque core")
        self.assertGreater(min(density[:4]), max(density[4:9]), "Base tiles > medium body tiles")
        self.assertGreater(min(density[4:9]), max(density[12:16]), "Body tiles > sparse 2-5 fiber flyaway tiles")
        self.assertGreater(min(density[12:16]), 0.01, "Flyaway tiles must contain visible stray fibers")
        self.assertLess(max(density[12:16]), 0.22, "Flyaway tiles must stay truly sparse")
        self.assertEqual(mat.node_tree.nodes["AtlasData"].image.alpha_mode, "CHANNEL_PACKED")
        self.assertIn("Feathered Mask Coverage", mat.node_tree.nodes)
        self.assertIn("Partial Fiber Shadows", mat.node_tree.nodes)
        surface = next(n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"]
        preview_shader = surface.links[0].from_socket
        preview_nodes = set(mat.node_tree.nodes)
        preview_links = {(link.from_socket, link.to_socket) for link in mat.node_tree.links}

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

    def _assert_motion_gates(self, rig, kind, deltas, materials, gates):
        for frame, values in enumerate(gates):
            for key in ('unbound_verts', 'cross_group_binds', 'frame_flips', 'inverted_tris',
                        'violating_edge_count', 'new_folded_quads'):
                self.assertEqual(values[key], 0, (frame, key, values))
            for key, limit in (('max_neighbor_detachment', .06), ('rendered_root_drift', 1e-6),
                               ('pinned_point_drift', 1e-6),
                               ('layer_separation', .025), ('throat_drift', .005),
                               ('braid_cross_section_drift', .05)):
                self.assertLessEqual(values[key], limit * rig.radius, (frame, key, values))
            self.assertLessEqual(values['max_edge_strain'], .20, (frame, values))
            if rig.ribbons:
                self.assertLessEqual(values['layer_order_reversals'], .03 * values['layer_witness_count'])
                self.assertLessEqual(max(values['head_clearance_loss'], values['neck_clearance_loss']), .002)
        self.assertGreaterEqual(max(values['whole_mass_swing'] for values in gates),
                                (.14, .30, .20)[kind] * rig.radius)
        temporal = _temporal_metrics(deltas, materials)
        for key, limit in (('max_vertex_jerk', (.032, .052, .068)[kind]),
                           ('p99_vertex_jerk', (.018, .030, .032)[kind]), ('max_rot_jerk', .006)):
            self.assertLessEqual(temporal[key], limit, (key, temporal[key], limit))

    def test_card_collar_support_and_followers(self):
        from any_hair.core.gathered_throats import card_section_cages, couple_card_guides

        fields = ('first_point', 'point_count', 'emergence_index', 'throat_index', 'group_kind', 'motion_group_id')
        guides = np.array([(0, 6, 1, 2, 1, 7), (6, 6, 1, 3, 1, 7), (12, 6, 1, -1, 0, 8),
                           (18, 6, 1, -1, 1, 9), (24, 6, 1, 1, 2, 10)],
                          dtype=[(key, 'i4') for key in fields])
        # Two native ties below the old height cutoff, a nearby loose
        # follower, an isolated legacy tail, and a separate braid.
        points = np.column_stack((np.repeat([0., .04, .08, 1., 2.], 6), np.zeros(30),
                                  np.tile(np.linspace(-.35, -1.55, 6), 5)))
        tangent = np.tile([0., 0., -1.], (len(points), 1))
        effective, _ = couple_card_guides(points, tangent, guides, 1.)
        throat, cages = card_section_cages(points, effective, 1., np.zeros(3), 1)
        np.testing.assert_array_equal(effective['motion_group_id'], [7, 7, 7, 9, 10])
        np.testing.assert_array_equal(throat, [2, 3, -1, 1, 1])
        np.testing.assert_array_equal(guides['throat_index'], [2, 3, -1, -1, 1])
        self.assertIn([2, 9], cages[1][0].tolist())

    def test_card_crossing_counter(self):
        # One proper cut, a coplanar duplicate and a point touch. A triangle
        # incident on multiple pairs is still counted only once.
        p = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                      [.2, .1, -1.], [.2, .1, 1.], [.2, .8, 0.],
                      [0., 0., 1.], [1., 0., 1.]])
        triangles = np.array([[0, 1, 2], [3, 4, 5], [0, 1, 2], [0, 6, 7]])
        np.testing.assert_array_equal(_crossing_triangles(p, triangles, np.arange(4)), [0, 1, 2])
        self.assertEqual(len(_crossing_triangles(p, triangles, np.zeros(4))), 0)
        self.assertEqual(len(_crossing_triangles(p, triangles[[0, 2, 3]], np.arange(3))), 0)

    def test_card_signed_layer_clearance(self):
        from types import SimpleNamespace
        from any_hair.core.xpbd_conformal_adapter import _RibbonContacts

        # Moving the outer card to the opposite side leaves its unsigned
        # distance unchanged. Only the signed contact must reject that pose.
        rest = np.array([(x, y, z) for x in (1.2, 1.21) for z in (0., -.15) for y in (-.05, 0., .05)])
        faces = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])
        rows = np.array([(role, .004) for role in (3, 3, 1, 1)],
                        dtype=[('layer_id', 'i4'), ('rest_thickness', 'f8')])
        rig = SimpleNamespace(rest_vertices=rest, tris=np.vstack((faces, faces + 6)), rows=rows,
                              vertex_row=np.repeat(np.arange(4), 3), radius=1.,
                              anchored_rows=np.array([True, True, False, False]))
        contact = _RibbonContacts(rig)
        centers = rest.reshape(-1, 3, 3).mean(axis=1)
        offset = rest - centers[rig.vertex_row]
        centers[2:, 0] -= .02
        pose = centers[rig.vertex_row] + offset
        self.assertGreater(len(contact.ids), 0)
        np.testing.assert_allclose(contact.signed_gap(pose)[0], -.01, atol=1e-10)
        contact.project(centers, pose, np.full(4, .025))
        np.testing.assert_allclose(centers[:2, 0], 1.2)
        np.testing.assert_allclose(contact.signed_gap(centers[rig.vertex_row] + offset)[0], .004, atol=1e-10)

    def _assert_ribbon_motion(self, rig, motion, deltas):
        original = motion['guides']
        pinned = original['throat_index'] >= 0
        for field in ('throat_index', 'motion_group_id', 'group_kind'):
            np.testing.assert_array_equal(rig.guides[field][pinned], original[field][pinned])
        addresses = rig.starts[pinned] + original['throat_index'][pinned]
        np.testing.assert_array_equal(rig.inv_mass[addresses], np.zeros(len(addresses)))
        tails = rig.guides[rig.guides['group_kind'] == 1]
        np.testing.assert_array_equal(np.unique(tails['motion_group_id']),
                                      np.unique(tails['motion_group_id'][tails['throat_index'] >= 0]))
        self.assertGreater(len(rig.contacts.ids), 0)
        surface = _ribbon_motion_metrics(rig, deltas)
        print('REALISTIC_RIBBON_MOTION', {k: v for k, v in surface.items() if not isinstance(v, list)}, flush=True)
        self.assertEqual(surface['new_folds'], 0)
        self.assertGreater(surface['peak_tip_rms_R'], .16)
        # Compare with the actual native rest surface. Budgets and tessellation
        # can change the starting rate, independent of the motion solver.
        self.assertLess(surface['peak_pct'] - surface['rest_pct'], 5.)
        self.assertLess(surface['mean_pct'] - surface['rest_pct'], 4.)
        # Gravity alone can produce a large rest-to-tip offset. Subtract the
        # identical settling trajectory, including at the final neutral pose.
        tips = _ribbon_tips(rig.rows)
        rig.reset()
        response = []
        for delta in deltas[1:]:
            idle = (rig.step()[tips] - rig.center) / rig.radius - rig.rest_vertices[tips]
            response.append(float(np.sqrt(np.mean(np.sum((delta[tips] - idle) ** 2, axis=1)))))
        self.assertGreater(max(response), .06, 'Tips must respond to the turn independently of settling')
        self.assertGreater(response[-1], .01, 'Tips should still lag at the end of the reversal')

    def test_realistic_cards_motion_contract(self) -> None:
        from test_cards_contract import crown_ray_coverage
        from any_hair.core.card_setup import read_card_motion
        from any_hair.core.xpbd_conformal_adapter import (
            RealisticCardDynamics, bind_realistic_cards_blender, update_realistic_cards_blender,
        )

        for fixture, kind in ((EX04_GLB, 0), (EX07_GLB, 1), (EX08_GLB, 2)):
            with self.subTest(fixture=fixture.name):
                _reset_scene()
                source = _import_glb(fixture)
                result = run_cards_pipeline(bpy.context, source, None, GroomConfig(),
                                            CardConfig(triangle_budget=32000, atlas_resolution=512))
                cards = bpy.data.objects[result.object_name]
                rig = bind_realistic_cards_blender(cards)
                motion = read_card_motion(cards.data)
                effective = rig.guides['motion_group_id'][rig.rows['guide_id']]
                np.testing.assert_array_equal(rig.rows['motion_group_id'], effective)
                self.assertGreater(len(rig.layer_pairs), 0, 'Expected physical cross-card layer correspondences')
                a, b = rig.layer_pairs.T
                self.assertTrue(np.all(rig.rows['card_id'][a] != rig.rows['card_id'][b]))
                self.assertTrue(np.all(rig.rows['layer_id'][a] != rig.rows['layer_id'][b]))
                np.testing.assert_array_equal(effective[a], effective[b])
                np.testing.assert_allclose(rig.vertices(), motion['rest_vertices'], atol=2e-7)
                if kind:
                    group = rig.guides['motion_group_id'][rig.guides['group_kind'] == kind]
                    self.assertEqual(len(np.unique(group)), 2)
                    self.assertGreater(len(rig.cages[kind].lam), 10)
                bad = motion.copy()
                bad['rows'] = motion['rows'].copy()
                bad['rows']['motion_group_id'][0] ^= 1
                with self.assertRaisesRegex(ValueError, 'cross-group'):
                    RealisticCardDynamics(bad)

                def assert_crown(vertices):
                    coverage = crown_ray_coverage(vertices, motion['triangles'], rig.center,
                                                  motion['head_radii'], motion['front_axis'])
                    # Split-part realistic hairstyles intentionally keep an open parting valley
                    # (contracted in test_realistic_crown_banks_and_whorl), so a few grid rays
                    # aligned with the parting slit may pass through while all non-part crown stays sealed.
                    self.assertGreaterEqual(min(coverage), 0.985, (fixture.name, coverage))

                assert_crown(rig.vertices())
                self.assertEqual(cards.get('any_hair_geometry_solver'), 'native_stage02_realistic_mh_strip_v2')
                self.assertLessEqual(result.triangle_count, 32000)
                starts = motion['rows']['first_vertex']
                ends = starts + motion['rows']['vertex_count'] - 1
                widths = np.linalg.norm(motion['rest_vertices'][ends] - motion['rest_vertices'][starts], axis=1)
                min_displacement = (.14, .30, .20)[kind] * rig.radius
                displacement_key = ('max_dynamic_displacement', 'tail_dynamic_displacement',
                                    'braid_dynamic_displacement')[kind]
                mass_key = ('whole_mass_swing', 'tail_mass_swing', 'braid_mass_swing')[kind]
                advance = lambda rotation: update_realistic_cards_blender(cards, rig, rotation)
                _, deltas, materials, gates, local = zip(*_sample_card_motion(rig, motion['front_axis'], advance))
                summary = _motion_summary(gates)
                print('REALISTIC_V2_MOTION', fixture.name, json.dumps(dict(
                    peak_strain=summary['max_edge_strain'], violating_edges=summary['violating_edge_count'],
                    affected_motion_groups=summary['affected_motion_groups'], layer_pairs=len(rig.layer_pairs),
                    reassigned_guides=int(np.count_nonzero(
                        rig.guides['motion_group_id'] != motion['guides']['motion_group_id'])),
                    peak_layer_separation_R=summary['layer_separation'] / rig.radius,
                    peak_area_weighted_swing_R=summary['area_weighted_swing'] / rig.radius,
                    peak_vertex_rms_R=summary['vertex_rms'] / rig.radius,
                    peak_bundle_rms_R=summary[mass_key] / rig.radius)), flush=True)
                self._assert_motion_gates(rig, kind, deltas, materials, gates)
                self._assert_ribbon_motion(rig, motion, deltas)
                peak_frame = max(range(len(gates)), key=lambda i: gates[i][displacement_key])
                peak, peak_pose = gates[peak_frame][displacement_key], local[peak_frame]
                self.assertGreaterEqual(peak, min_displacement, (fixture.name, displacement_key))
                self.assertGreaterEqual(max(g[mass_key] for g in gates), min_displacement,
                                        (fixture.name, mass_key))
                assert_crown(peak_pose)
                np.testing.assert_allclose(np.linalg.norm(peak_pose[ends] - peak_pose[starts], axis=1),
                                           widths, rtol=2e-5, atol=2e-7)
                print('REALISTIC_V2_SWING', fixture.name, round(peak / rig.radius, 4), flush=True)
                np.testing.assert_allclose(bind_realistic_cards_blender(cards).vertices(),
                                           motion['rest_vertices'], atol=2e-7)

    def test_complex_fixtures_at_default_budget(self) -> None:
        from unittest import mock
        from any_hair.core import native_bridge

        for path in (EX07_GLB, EX08_GLB):
            with self.subTest(fixture=path.parent.name):
                self.assertTrue(path.is_file(), f"Missing fixture: {path}")
                _reset_scene()
                src = _import_glb(path)
                with mock.patch.object(
                    native_bridge,
                    "solve",
                    side_effect=AssertionError("REALISTIC v2 must not invoke Groom child synthesis"),
                ):
                    res = run_cards_pipeline(bpy.context, src, None, GroomConfig(), CardConfig(triangle_budget=32000))
                self.assertEqual(res.atlas_size, (2048, 2048))
                self.assertEqual(res.stats["metadata"]["native_curve_count"], 0)
                self.assertEqual(res.stats["metadata"]["source_triangle_count"], 0)
                self.assertTrue(all(n > 0 for n in res.layer_counts), res.layer_counts)
                breakup = res.layer_counts[2]
                mesh = bpy.data.objects[res.object_name].data
                _assert_v2_quad_mesh(self, mesh, 32000, style="REALISTIC", expected_tiles=16)
                # Count actual open accent strips in the delivered mesh.
                # Extra quads on a few wide cards cannot buy this coverage.
                layers = np.empty(len(mesh.polygons), dtype=np.int32)
                ids = np.empty_like(layers)
                mesh.attributes["card_layer"].data.foreach_get("value", layers)
                mesh.attributes["card_id"].data.foreach_get("value", ids)
                accents = np.unique(ids[layers == native_bridge.AH_CARD_LAYER_BREAKUP])
                self.assertEqual(len(accents), breakup)
                _assert_volumetric_locks(self, mesh, res.card_count)

    def test_anime_vrm_mmd_stage02_blades(self) -> None:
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
                    side_effect=AssertionError("ANIME v2 must stay completely decoupled from Groom child synthesis"),
                ):
                    res = run_cards_pipeline(
                        bpy.context,
                        src,
                        None,
                        GroomConfig(),
                        CardConfig(style="ANIME", triangle_budget=16000, atlas_resolution=1024),
                    )
                self.assertEqual(res.atlas_size, (1024, 1024))
                self.assertLessEqual(res.triangle_count, 16000)
                self.assertGreater(res.triangle_count, 12000)
                self.assertIn(res.card_count, range(120, 211))
                meta = res.stats["metadata"]
                self.assertEqual(meta["source_triangle_count"], 0)
                self.assertEqual(meta["native_curve_count"], 0)
                self.assertEqual(meta["solver"], "native_stage02_anime_vroid_blades_v2")
                cards = bpy.data.objects[res.object_name]
                self.assertEqual(cards.get("any_hair_card_style"), "ANIME")
                self.assertEqual(cards.get("any_hair_material_mode"), "OPAQUE")
                self.assertEqual(cards.get("any_hair_closed_tube_count"), res.card_count)
                _assert_v2_quad_mesh(self, cards.data, 16000, style="ANIME", expected_tiles=1)
                from any_hair.core.card_setup import read_card_motion
                from any_hair.core.xpbd_conformal_adapter import bind_cards_blender

                motion = read_card_motion(cards.data)
                rig = bind_cards_blender(cards)
                np.testing.assert_allclose(rig.vertices(), motion['rest_vertices'], atol=2e-7)
                self.assertLess(len(motion['guides']), res.card_count)
                self.assertEqual(set(motion['rows']['vertex_count']), {1, 4})
                self.assertEqual(np.count_nonzero(motion['rows']['vertex_count'] == 1), res.card_count)
                apex, witnesses, errors = _sculpted_tip_rows(src, cards, motion)
                self.assertGreater(len(apex), 0)
                self.assertEqual(len(np.unique(witnesses, axis=0)), len(apex))
                self.assertLessEqual(float(errors.max()), 2e-5 * rig.radius)
                apex_rows = motion['rows'][motion['rows']['vertex_count'] == 1]
                apex_guides = motion['guides'][apex_rows['guide_id']]
                if path == EX07_GLB:
                    tails = apex_guides[apex_guides['group_kind'] == 1]
                    _, counts = np.unique(tails['motion_group_id'], return_counts=True)
                    self.assertEqual(len(counts), 2)
                    # The coverage planner can allocate more than the former
                    # fixed per-tail quota while respecting the global budget.
                    self.assertTrue(np.all(counts >= 14))
                if path == EX08_GLB:
                    braids = apex_guides[apex_guides['group_kind'] == 2]
                    self.assertEqual(len(np.unique(braids['motion_group_id'])), 2)
                    # Test the emitted cheek slips and decorative curls by geometry.
                    face_cards = np.empty(len(cards.data.polygons), dtype=np.int32)
                    role = np.empty_like(face_cards)
                    cards.data.attributes['card_id'].data.foreach_get('value', face_cards)
                    cards.data.attributes['card_feature_role'].data.foreach_get('value', role)
                    front = np.array({1: (1, 0, 0), 2: (-1, 0, 0), 3: (0, 1, 0), 4: (0, -1, 0)}[int(motion['front_axis'])])
                    across = np.array((-front[1], front[0], 0))
                    cheek_sides = set()
                    for card_id in np.unique(face_cards[np.isin(role, (2, 3))]):
                        blade = motion['rows'][motion['rows']['card_id'] == card_id]
                        verts = motion['rest_vertices']
                        root, tip = verts[blade['first_vertex'][[0, -1]]]
                        relative_tip = (tip - rig.center) / rig.radius
                        if (root[2] - tip[2] > .40 * rig.radius and
                                relative_tip @ front > .14 and relative_tip[2] < -.88):
                            cheek_sides.add(np.sign(relative_tip @ across))
                    self.assertEqual(cheek_sides, {-1, 1})
                lag = 0.
                for step in range(10):
                    angle = .10 * np.sin(.48 * step)
                    c, s = np.cos(angle), np.sin(angle)
                    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
                    translation = np.array([0., rig.radius * .12 * np.sin(.53 * step), 0.])
                    vertices = rig.step(rotation, translation)
                    gates = rig.metrics(vertices)
                    for gate in ('unbound_verts', 'cross_group_binds', 'frame_flips', 'inverted_tris'):
                        self.assertEqual(gates[gate], 0, (gate, step, path.parent.name))
                    self.assertLessEqual(gates['max_neighbor_detachment'], .060001 * rig.radius)
                    self.assertLess(gates['rendered_root_drift'], 1e-6 * rig.radius)
                    self.assertLess(gates['max_edge_strain'], .22)
                    rigid = (motion['rest_vertices'] - rig.center) @ rotation.T + rig.center + translation
                    lag = max(lag, float(np.linalg.norm(vertices - rigid, axis=1).max()))
                self.assertGreater(lag, .01 * rig.radius)
                rig.reset()
                _, deltas, materials, gates, _ = zip(*_sample_card_motion(rig, motion['front_axis']))
                self._assert_motion_gates(rig, (EX04_GLB, EX07_GLB, EX08_GLB).index(path), deltas, materials, gates)
                atlas = cards.data.materials[0].node_tree.nodes["AtlasColor"].image
                aw, ah = atlas.size
                rgba = np.empty((ah, aw, 4), dtype=np.float32)
                atlas.pixels.foreach_get(rgba.ravel())
                self.assertEqual(float(rgba[..., 3].min()), 1.0, "VRoid Anime texture must be 100% opaque")
                if path == EX04_GLB:
                    with tempfile.TemporaryDirectory() as tmp:
                        glb_path = Path(tmp) / "anime_cards.glb"
                        export_hair_cards_gltf(glb_path, cards, context=bpy.context)
                        gltf = _parse_glb_json(glb_path)
                        self.assertEqual(gltf["materials"][0].get("alphaMode", "OPAQUE"), "OPAQUE")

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
            _assert_v2_quad_mesh(self, cards.data, 5000, style="REALISTIC", expected_tiles=16)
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
    live_mask = cards.data.materials[0].node_tree.nodes.get("Feathered Mask Coverage")
    if live_mask is not None:
        for entry in ("From Min", "From Max"):
            coverage.inputs[entry].default_value = live_mask.inputs[entry].default_value
    else:
        coverage.inputs["From Min"].default_value = 0.0
        coverage.inputs["From Max"].default_value = 0.01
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
        CardConfig(triangle_budget=budget, alpha_mode="MASK", alpha_cutoff=0.42),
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
    parser.add_argument("--motion-audit", type=Path)
    parser.add_argument("--motion-style", choices=("REALISTIC", "ANIME"), action="append")
    parser.add_argument("--motion-render", action="store_true")
    parser.add_argument("--render-dir", type=Path)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--closeups-only", action="store_true")
    parser.add_argument("--ids-only", action="store_true")
    parser.add_argument("--no-ids", action="store_true")
    parser.add_argument("--triangle-budget", type=int, default=15000)
    parser.add_argument("--fixture", choices=("ex04", "ex07", "ex08"), action="append")
    parser.add_argument("--engine", choices=("CYCLES", "BLENDER_EEVEE"), action="append")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.motion_audit:
        _audit_card_motion(args.motion_audit, args.motion_style or ("REALISTIC", "ANIME"),
                           args.fixture or ("ex04", "ex07", "ex08"), args.motion_render)
        sys.exit(0)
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
