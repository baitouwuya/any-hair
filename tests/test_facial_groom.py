"""Facial-groom ABI and behavior fixtures. Set MTG_NATIVE_LIB to the freshly built core."""
import ctypes as C
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
from any_hair.core import native_bridge as abi  # noqa: E402


class FacialConfig(C.Structure):
    _pack_ = 8
    _fields_ = [
        *((name, C.c_uint32) for name in (
            "struct_size version preset flags guide_count render_count points_per_curve seed "
            "forward_axis up_axis auto_scale_normalize thread_count"
        ).split()),
        *((name, C.c_float) for name in (
            "length_scale density_scale width_scale launch_angle_deg clump_strength frizz_strength "
            "curl_strength edge_feather mouth_setback manual_scale_mult"
        ).split()),
        ("reserved", C.c_uint32 * 2),
        ("base_mesh", C.POINTER(abi.MtgScalpInputV1)),
        ("collider_mesh", C.POINTER(abi.MtgInputMesh)),
    ]


class LayoutTest(unittest.TestCase):
    def test_x64_additive_descriptor(self):
        offsets = dict(zip((name for name, _ in FacialConfig._fields_), [*range(0, 92, 4), 96, 104]))
        self.assertEqual(C.sizeof(FacialConfig), 112)
        self.assertEqual(C.alignment(FacialConfig), 8)
        self.assertEqual({name: getattr(FacialConfig, name).offset for name in offsets}, offsets)
        self.assertEqual(C.sizeof(abi.MtgOutputGroom), 544)


class GuideContractTest(unittest.TestCase):
    @staticmethod
    def output(facial=False):
        out = abi.MtgOutputGroom(curve_count=3, point_count=12)
        out.stats.guide_curve_count = 2
        out.stats.render_curve_count = out.stats.macro_lock_count = 1
        out.curves.offsets = (abi.I32 * 4)(0, 4, 8, 12)
        out.curves.groom_guide = (abi.I32 * 3)(1, 1, 0)
        out.curves.guide_curve_index = (abi.I32 * 3)(0, 1, 1)
        out.curves.lock_id = (abi.I32 * 3)(0, int(facial), int(facial))
        out.curves.parent_lock_id = (abi.I32 * 3)(*([0 if facial else -1] * 3))
        out.curves.parent_u = (abi.F32 * 3)(-1, -1, -1)
        out.points.parent_point_u = (abi.F32 * 12)(*([-1] * 12))
        out.points.xpbd_bind_u = (abi.F32 * 12)(*([0, .25, .5, 1] * 3))
        return out

    def test_facial_centers_and_shared_head_locks(self):
        for facial in (True, False):
            out = self.output(facial)
            abi._validate_guide_invariants(out, facial=facial)
            out.curves.lock_id[2] = int(not facial)
            with self.assertRaisesRegex(ValueError, 'lock'):
                abi._validate_guide_invariants(out, facial=facial)
        out = self.output(True)
        out.curves.parent_lock_id[2] = 1
        with self.assertRaisesRegex(ValueError, 'macro center'):
            abi._validate_guide_invariants(out, facial=True)
        out.curves.parent_lock_id[2] = 0
        out.points.parent_point_u[9] = .25
        with self.assertRaisesRegex(ValueError, 'scalp-pinned'):
            abi._validate_guide_invariants(out, facial=True)

    def test_reject_invalid_buffers_before_writing_either_partition(self):
        for field, index, value, message in (
                ('guide_curve_count', None, 0, 'partitions'), ('guide_curve_count', None, 3, 'partitions'),
                ('render_curve_count', None, 2, 'partitions'), ('groom_guide', 2, 1, 'prefix'),
                ('guide_curve_index', 1, 0, 'itself'), ('guide_curve_index', 2, -1, 'donor'),
                ('guide_curve_index', 2, 2, 'donor'), ('offsets', 1, 9, 'offsets'),
                ('offsets', 2, 9, 'offsets'), ('offsets', 3, 13, 'offsets'),
                ('xpbd_bind_u', 9, np.nan, 'stations'), ('xpbd_bind_u', 6, np.inf, 'stations'),
                ('xpbd_bind_u', 8, -.1, 'stations'), ('xpbd_bind_u', 11, 1.1, 'stations'),
                ('xpbd_bind_u', 9, .75, 'nonmonotone'), ('xpbd_bind_u', 2, .25, 'nonmonotone')):
            with self.subTest(field=field, index=index, value=value):
                out = self.output()
                if index is None:
                    setattr(out.stats, field, value)
                else:
                    owner = out.points if field == 'xpbd_bind_u' else out.curves
                    getattr(owner, field)[index] = value
                hair = Mock()
                for guides in (True, False):
                    with self.assertRaisesRegex(ValueError, message):
                        abi.write_curves(hair, out, guides=guides, diagnostics={})
                hair.add_curves.assert_not_called()

    def test_binding_uses_one_schema_for_both_objects(self):
        from any_hair.core import xpbd_conformal_adapter as adapter

        class Rows(np.ndarray):
            def foreach_get(self, prop, destination):
                destination[:] = self.ravel()

        def obj(is_guide):
            data = SimpleNamespace(curves=range(1), attributes={},
                                   position_data=np.array([[0, 0, 0], [0, 0, 1]]).view(Rows),
                                   curve_offset_data=np.array([0, 2]).view(Rows))
            for name, values in dict(groom_guide=[int(is_guide)], guide_curve_index=[0], lock_id=[7],
                                     parent_lock_id=[-1], parent_u=[-1], parent_point_u=[-1, -1]).items():
                data.attributes[name] = SimpleNamespace(domain='CURVE' if len(values) == 1 else 'POINT',
                                                        data=np.asarray(values).view(Rows))
            matrix = np.eye(4) if is_guide else SimpleNamespace(inverted=lambda: np.eye(4))
            return SimpleNamespace(data=data, matrix_world=matrix, get=lambda name: mode)

        mode = 'HEAD_HAIR'
        render, guide = obj(False), obj(True)
        self.assertEqual(set(adapter.bind_blender(render, guide).locks), {0})
        mode = 'FACIAL'
        with self.assertRaisesRegex(ValueError, 'Facial lock_id'):
            adapter.bind_blender(render, guide)
        mode = 'HEAD_HAIR'
        for side in (render, guide):
            index = side.data.attributes.pop('guide_curve_index')
            with self.assertRaisesRegex(ValueError, 'both'):
                adapter.bind_blender(render, guide)
            side.data.attributes['guide_curve_index'] = index
        for side in (render, guide):
            del side.data.attributes['guide_curve_index']
        self.assertEqual(set(adapter.bind_blender(render, guide).locks), {7})

    def test_length_tiers_preserve_motion_and_static_finish(self):
        from any_hair.core import xpbd_conformal_adapter as adapter

        class Groom(dict):
            pass

        groom = Groom(groom_head_radius=1., any_hair_cranial_center=(0., 0., 0.), detected_front_axis='POS_X')
        groom.matrix_world = SimpleNamespace(inverted=lambda: np.eye(4))
        guide = SimpleNamespace(matrix_world=np.eye(4))
        for obj in (groom, guide):
            obj.data = SimpleNamespace(attributes=dict(
                xpbd_motion_lock=np.array([42]), xpbd_bind_u=np.linspace(0., 1., 4),
                xpbd_surface_hold=np.zeros(4), scalp_gather_end=np.array([2]),
                updo_region=np.array([-1]), finish_structure=np.array([0])))
        points = np.zeros((4, 3))
        points[:, 2] = np.linspace(0., 1., 4)
        with patch.object(adapter, '_geometry', return_value=(points, np.array([0, 4]))), \
             patch.object(adapter, '_column', side_effect=lambda data, name, *_: data.attributes[name].copy()), \
             patch.object(abi, '_attribute', side_effect=lambda data, name, *args: data.attributes.update({name: args[-1]})):
            adapter._author_sculpted_structures(groom, guide)
        for obj in (groom, guide):
            np.testing.assert_array_equal(obj.data.attributes['xpbd_motion_lock'], [42])
            np.testing.assert_array_equal(obj.data.attributes['xpbd_length_tier'], [4])
            np.testing.assert_array_equal(obj.data.attributes['finish_structure'], [0])

    def test_legacy_finish_snapshots_mask_before_dynamics(self):
        from any_hair.core import xpbd_conformal_adapter as adapter

        names = ('xpbd_tie_group', 'xpbd_structure_id', 'xpbd_coherent_group')
        nodes = [SimpleNamespace(bl_idname='GeometryNodeInputNamedAttribute',
                                 inputs={'Name': SimpleNamespace(default_value=name, is_linked=False)})
                 for name in names]
        tree = SimpleNamespace(get=lambda key: True, name='AnyHair | Finish', nodes=nodes, users=1)
        data = SimpleNamespace(curves=range(2), attributes={names[0]: np.array([0, 2])})
        groom = SimpleNamespace(data=data, modifiers=[SimpleNamespace(node_group=tree)])
        with patch.object(adapter, '_column', side_effect=lambda data, name, *_: data.attributes[name]), \
             patch.object(abi, '_attribute', side_effect=lambda data, name, *args: data.attributes.update({name: args[-1]})):
            adapter._freeze_legacy_finish(groom)
            data.attributes[names[0]][:] = [3, 0]
            adapter._freeze_legacy_finish(groom)
        for node in nodes:
            mask = data.attributes[node.inputs['Name'].default_value]
            np.testing.assert_allclose(.82 - .17 * (mask > 0), [.82, .65])


def open_annulus(segments=72, rings=15):
    """Forward -Y, 145 mm cheeks, elliptical 51 x 19 mm aperture."""
    vertices, triangles = [], []
    for ring in range(rings):
        u = ring / (rings - 1)
        for j in range(segments):
            angle = j * 2 * np.pi / segments
            x = (.0255 + .047 * u) * np.cos(angle)
            z = (.0095 + .056 * u) * np.sin(angle) - .019 * u
            y = -.030 + 4.7 * x * x + .12 * z + .0011 * np.sin(760 * x) * np.sin(72 * z)
            vertices.append((x, y, z))
            if ring == rings - 1:
                continue
            a, b = ring * segments + j, ring * segments + (j + 1) % segments
            triangles.extend(((a, a + segments, b + segments), (a, b + segments, b)))
    return np.array(vertices, np.float32), np.array(triangles, np.int32)


def covered_collar():
    """360-degree wrap, sloping top rim, solid front and a mouth-sized rear cut.

    The lower neck sweeps back far enough that the rear cut is even in the
    front half of the overall bounds. Its winding and surface face backward.
    """
    vertices, triangles = [], []
    segments, rows = 72, 28
    for k in range(rows + 1):
        for j in range(segments):
            angle = 2 * np.pi * j / segments
            top = .060 - .012 * np.sin(angle) + .027 * np.cos(angle)**2
            z = -.080 + (top + .080) * k / rows
            y = .045 * np.sin(angle) + .115 * max(0, -z / .080)**2
            vertices.append((.0725 * np.cos(angle), y, z))
            if k == rows or (17 <= k < 21 and 15 <= j < 21):
                continue
            a, b = k * segments + j, k * segments + (j + 1) % segments
            triangles.extend(((a, b, b + segments), (a, b + segments, a + segments)))
    return np.array(vertices, np.float32), np.array(triangles, np.int32)


def straight_jaw(columns=25, rows=13):
    """A flat, straight lower edge isolates free-tail motion from sculpt relief."""
    vertices = [(x, 0, z) for z in np.linspace(0, .060, rows) for x in np.linspace(-.060, .060, columns)]
    triangles = []
    for row in range(rows - 1):
        for col in range(columns - 1):
            a = row * columns + col
            b = a + columns
            triangles.extend(((a, a + 1, b + 1), (a, b + 1, b)))
    return np.array(vertices, np.float32), np.array(triangles, np.int32)


def closed_loft(segments=56, rings=25):
    """A true closed, elongated beard volume including its posterior wall."""
    vertices, triangles = [(0, 0, .085)], []
    for k in range(1, rings):
        theta = np.pi * k / rings
        for j in range(segments):
            phi = j * 2 * np.pi / segments
            x = .0725 * np.sin(theta) * np.cos(phi)
            y = -.016 * np.sin(theta) + .032 * np.sin(theta) * np.sin(phi)
            z = .085 * np.cos(theta)
            vertices.append((x, y, z))
    bottom = len(vertices)
    vertices.append((0, 0, -.085))
    for j in range(segments):
        next_j = (j + 1) % segments
        triangles.append((0, 1 + j, 1 + next_j))
        for k in range(rings - 2):
            a, b = 1 + k * segments + j, 1 + k * segments + next_j
            triangles.extend(((a, a + segments, b + segments), (a, b + segments, b)))
        triangles.append((bottom, bottom - segments + next_j, bottom - segments + j))
    return np.array(vertices, np.float32), np.array(triangles, np.int32)


def mesh_descriptor(positions, triangles, *, colored=False):
    positions = np.ascontiguousarray(positions, dtype=np.float32)
    triangles = np.ascontiguousarray(triangles, dtype=np.int32)
    mesh = abi.MtgInputMesh(
        struct_size=C.sizeof(abi.MtgInputMesh), abi_version=101,
        vertex_count=len(positions), triangle_count=len(triangles),
        positions_xyz=positions.ctypes.data_as(abi.PF), triangle_indices=triangles.ctypes.data_as(abi.PI),
    )
    if isinstance(colored, np.ndarray):
        color = np.ascontiguousarray(colored, dtype=np.float32)
        if color.shape != (len(positions), 4):
            raise ValueError("Vertex colors must have one RGBA row per source vertex")
    elif colored:
        color = np.tile(np.array([.25, .16, .10, 1], dtype=np.float32), (len(positions), 1))
    else:
        color = None
    if color is not None:
        mesh.color_domain = 1
        mesh.colors_rgba = color.ctypes.data_as(abi.PF)
    return mesh, (positions, triangles, color)


def evaluated_cubic(controls, samples=101):
    """Evaluate the endpoint-clamped uniform cubic NURBS used by Blender."""
    degree = 3
    spans = controls.shape[1] - degree
    knots = np.clip(np.arange(controls.shape[1] + degree + 1) - degree, 0, spans)
    curve = []
    for t in np.linspace(0, spans, samples):
        span = min(int(t) + degree, controls.shape[1] - 1)
        work = controls[:, span - degree:span + 1].copy()
        for r in range(1, degree + 1):
            for j in range(degree, r - 1, -1):
                i = span - degree + j
                a = (t - knots[i]) / (knots[i + degree + 1 - r] - knots[i])
                work[:, j] = (1 - a) * work[:, j - 1] + a * work[:, j]
        curve.append(work[:, degree])
    return np.stack(curve, axis=1)


class FacialGroomTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ.get("MTG_NATIVE_LIB", ROOT / "addon" / "any_hair" / "bin" / abi.library_filename()))
        if not path.is_file():
            raise unittest.SkipTest(f"Build the native DLL or set MTG_NATIVE_LIB ({path})")
        cls.lib = abi.load_library(path)
        # Indexing returns a fresh ctypes function. Keep the cached bridge
        # signature intact for CLI callers that use MtgFacialGroomConfig.
        cls.solve = cls.lib["mtg_solve_facial_groom_v1"]
        cls.solve.argtypes = (C.POINTER(abi.MtgInputMesh), C.POINTER(FacialConfig), C.POINTER(abi.MtgOutputGroom))
        cls.solve.restype = C.c_int32

    def config(self, **kwargs):
        values = dict(struct_size=C.sizeof(FacialConfig), version=1, preset=2,
                      guide_count=40, render_count=420, points_per_curve=9, seed=43,
                      auto_scale_normalize=1, thread_count=1, clump_strength=.57,
                      frizz_strength=.25, curl_strength=.35, edge_feather=.80)
        return FacialConfig(**(values | kwargs))

    def call(self, fixture, config, *, colored=False, base=None, with_fibers=False):
        mesh, borrowed = mesh_descriptor(*fixture, colored=colored)
        base_borrowed = skin = None
        if base is not None:
            base_mesh, base_borrowed = mesh_descriptor(*base)
            skin = abi.MtgScalpInputV1(struct_size=C.sizeof(abi.MtgScalpInputV1), version=1,
                                       mesh=C.pointer(base_mesh))
            config.base_mesh = C.pointer(skin)
        out = abi.MtgOutputGroom(struct_size=C.sizeof(abi.MtgOutputGroom), abi_version=101)
        status = self.solve(C.byref(mesh), C.byref(config), C.byref(out))
        self.assertEqual(status, 0, self.lib.mtg_last_error())
        try:
            scalar = lambda ptr, size: np.ctypeslib.as_array(ptr, shape=(size,)).copy()
            total, points = out.curve_count, out.point_count
            self.assertEqual(points, total * config.points_per_curve)
            self.assertEqual(out.stats.guide_curve_count + out.stats.render_curve_count, total)
            self.assertGreater(out.stats.guide_curve_count, 0)
            self.assertGreater(out.stats.render_curve_count, 0)
            self.assertTrue(out.owner)
            for field, _ in out.curves._fields_:
                self.assertTrue(getattr(out.curves, field), field)
            for field, _ in out.points._fields_:
                self.assertTrue(getattr(out.points, field), field)
            positions = scalar(out.points.positions_xyz, points * 3).reshape(total, config.points_per_curve, 3)
            chart = scalar(out.scalp.positions_xyz, out.scalp.vertex_count * 3).reshape(-1, 3)
            uv = scalar(out.scalp.vertex_uv, out.scalp.vertex_count * 2).reshape(-1, 2)
            tris = scalar(out.scalp.triangle_indices, out.scalp.triangle_count * 3).reshape(-1, 3)
            pins = scalar(out.curves.root_triangle, total)
            weights = scalar(out.curves.root_barycentric, total * 3).reshape(-1, 3)
            self.assertTrue(np.all((pins >= 0) & (pins < len(tris))))
            self.assertTrue(np.all(weights >= 0))
            np.testing.assert_allclose(weights.sum(axis=1), 1, atol=2e-6)
            np.testing.assert_allclose((chart[tris[pins]] * weights[:, :, None]).sum(axis=1), positions[:, 0], atol=2e-7)
            np.testing.assert_allclose((uv[tris[pins]] * weights[:, :, None]).sum(axis=1),
                                       scalar(out.curves.root_uv, total * 2).reshape(-1, 2), atol=2e-6)
            offsets = scalar(out.curves.offsets, total + 1)
            np.testing.assert_array_equal(offsets, np.arange(total + 1) * config.points_per_curve)
            self.assertTrue(np.isfinite(positions).all())
            self.assertTrue(np.all(np.linalg.norm(np.diff(positions, axis=1), axis=2) > 0))
            radii = scalar(out.points.radius, points).reshape(total, -1)
            ao = scalar(out.points.inner_ao, points).reshape(total, -1)
            self.assertTrue(np.all(radii > 0))
            self.assertTrue(np.all((ao >= .18) & (ao <= 1.)))
            gather = scalar(out.curves.scalp_gather_end, total)
            self.assertTrue(np.all((gather >= 2) & (gather < config.points_per_curve - 1)))
            split = out.stats.guide_curve_count
            layer = scalar(out.curves.volume_layer, total)
            self.assertTrue(np.isin(layer[:split], [1, 2]).all(), "Only full-length locks can steer fibers")
            lock = scalar(out.curves.lock_id, total)
            guide = scalar(out.curves.guide_curve_index, total)
            np.testing.assert_array_equal(lock[:split], np.arange(split))
            np.testing.assert_array_equal(lock, guide)
            self.assertTrue(np.all((guide >= 0) & (guide < split)))
            parent = scalar(out.curves.parent_lock_id, total)
            np.testing.assert_array_equal(np.unique(parent[:split]), np.arange(out.stats.macro_lock_count))
            np.testing.assert_array_equal(parent, parent[guide])
            np.testing.assert_array_equal(parent[parent], parent)
            np.testing.assert_array_equal(scalar(out.curves.parent_u, total), -1.)  # Still scalp-pinned.
            np.testing.assert_array_equal(scalar(out.points.parent_point_u, points), -1.)
            np.testing.assert_array_equal(scalar(out.curves.groom_guide, total), np.arange(total) < split)
            station = scalar(out.points.xpbd_bind_u, points).reshape(total, -1)
            self.assertTrue(np.all(np.diff(station, axis=1) >= 0))
            np.testing.assert_array_equal(station[:, 0], 0)
            np.testing.assert_array_equal(station[:, -1], 1)
            if colored is True:
                color = scalar(out.points.source_color_rgba, 4 * points).reshape(-1, 4)
                np.testing.assert_allclose(color, np.broadcast_to([.25, .16, .10, 1], color.shape), atol=2e-6)
            meta = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
            self.assertEqual(meta["solver_mode"], "facial")
            abi._validate_guide_invariants(out, facial=True)
            self.assertGreater(meta["strand_length_mm_p50"], 0)
            if with_fibers:
                colors = scalar(out.points.source_color_rgba, points * 4).reshape(total, -1, 4)
                return meta, positions, chart, SimpleNamespace(guide=guide, parent=parent, layer=layer,
                                                               station=station, radius=radii, ao=ao, color=colors)
            return meta, positions, chart
        finally:
            self.lib.mtg_free_groom(C.byref(out))
            self.assertFalse(out.owner)
            self.lib.mtg_free_groom(C.byref(out))
            if skin is not None:
                config.base_mesh = C.POINTER(abi.MtgScalpInputV1)()
            del borrowed, base_borrowed, skin

    def test_either_pinned_station_domain_distinguishes_grouping_from_attachment(self):
        from any_hair.core.xpbd_conformal_adapter import ConformalBinding
        points = np.array([[0., 0., 0.], [0., 0., 1.]])
        args = ({2: points}, points, [0, 2], [2], [0])
        for root, stations in ((-1., [0., 1.]), (0., [-1., -1.]), (-1., [-1., -1.])):
            binding = ConformalBinding.bind(*args, [root], stations)
            np.testing.assert_array_equal(binding.locks[2].u, [0., 1.])
        for root, stations in ((-1., [-1., 1.]), (0., [0., 1.]), (-2., [-1., -1.])):
            with self.assertRaises(ValueError):
                ConformalBinding.bind(*args, [root], stations)

    def test_bind_blender_facial_macro_groups_follow_individual_guides_on_both_z_axes(self):
        from any_hair.core.xpbd_conformal_adapter import bind_blender, macro_guides

        class Rows(np.ndarray):
            def foreach_get(self, prop, destination):
                destination[:] = self.ravel()

        def curves(rows, is_guide):
            xyz = positions[rows]
            count, width = xyz.shape[:2]
            data = SimpleNamespace(curves=range(count), position_data=xyz.reshape(-1, 3).view(Rows),
                                   curve_offset_data=(np.arange(count + 1) * width).view(Rows), attributes={})
            for key, values in dict(lock_id=fibers.guide[rows], guide_curve_index=fibers.guide[rows],
                                    parent_lock_id=fibers.parent[rows], parent_u=np.full(count, -1.),
                                    groom_guide=np.full(count, int(is_guide)), scalp_gather_end=np.full(count, 2),
                                    parent_point_u=np.full(count * width, -1.), xpbd_bind_u=fibers.station[rows].ravel()).items():
                data.attributes[key] = SimpleNamespace(domain='CURVE' if len(values) == count else 'POINT',
                                                       data=values.view(Rows))
            matrix = np.eye(4) if is_guide else SimpleNamespace(inverted=lambda: np.eye(4))
            return SimpleNamespace(data=data, matrix_world=matrix)

        vertices, faces = open_annulus()
        for sign, front, up in ((1, 5, 3), (-1, 6, 4)):
            with self.subTest(front=front):
                fixture = vertices[:, [0, 2, 1]] * [1, sign, -sign], faces
                cfg = self.config(forward_axis=front, up_axis=up, guide_count=90, render_count=800)
                meta, positions, _, fibers = self.call(fixture, cfg, with_fibers=True)
                self.assertEqual((meta['forward_axis'], meta['up_axis']), (front, up))
                split = cfg.guide_count
                guides, render = curves(slice(0, split), True), curves(slice(split, None), False)
                binding = bind_blender(render, guides)
                rest = macro_guides(guides.data)
                ids = fibers.guide[split:]
                self.assertGreater(np.bincount(ids).max(), 1)
                self.assertGreater(len(binding.locks), len(np.unique(fibers.parent)))
                shifts = np.arange(split)[:, None] * np.array([[.0001, 0., -.0002]])
                posed = binding.deform({k: v + shifts[k] for k, v in rest.items()})
                expected = positions[split:] + shifts[ids, None, :]
                np.testing.assert_allclose(posed, expected.reshape(-1, 3), atol=2e-7)

    def test_open_annulus_and_evaluated_aperture(self):
        meta, curves, chart = self.call(open_annulus(), self.config(), colored=True)
        self.assertEqual(meta["forward_axis"], 4)
        self.assertEqual(meta["topology_kind"], "open_shell")
        self.assertEqual(meta["binding_kind"], "inner_offset")
        self.assertEqual(meta["boundary_loop_count"], 2)
        self.assertTrue(meta["mouth_loop_detected"])
        self.assertGreaterEqual(sum(n > 0 for n in meta["layer_counts"]), 3)
        np.testing.assert_allclose(np.ptp(chart, axis=0)[0], .145, atol=.0001)
        x, _, z = np.moveaxis(evaluated_cubic(curves), 2, 0)
        self.assertTrue(np.all((x/.0255)**2 + (z/.0095)**2 > 1), "A spline crossed the mouth aperture")

    def test_macro_locks_are_local_same_side_and_replayable(self):
        cfg = self.config(preset=3, guide_count=650, render_count=1800, points_per_curve=11)
        fixture = open_annulus()
        meta, curves, _, fibers = self.call(fixture, cfg, with_fibers=True)
        count = meta['guide_count']
        sizes = np.bincount(fibers.parent[:count])
        self.assertEqual(len(sizes), meta['macro_lock_count'])
        self.assertLess(len(sizes), count // 3)
        self.assertGreater(np.count_nonzero(sizes >= 4), 15)
        roots = curves[:, 0]
        centers = roots[fibers.parent]
        self.assertLessEqual(np.linalg.norm(roots[:count] - centers[:count], axis=1).max(), .01751)
        np.testing.assert_array_equal(roots[:, 0] < 0, centers[:, 0] < 0)
        # The attachment chord itself cannot take a shortcut through the lips.
        x, _, z = np.moveaxis(np.linspace(roots, centers, 25), 2, 0)
        self.assertTrue(np.all((x/.0255)**2 + (z/.0095)**2 > 1))
        cfg.thread_count = 4
        _, replay, _, other = self.call(fixture, cfg, with_fibers=True)
        np.testing.assert_array_equal(fibers.parent, other.parent)
        np.testing.assert_array_equal(fibers.ao, other.ao)
        np.testing.assert_array_equal(curves, replay)

    def test_macro_locks_respect_a_sharp_off_center_fold(self):
        vertices, tris = straight_jaw(columns=49, rows=25)
        # A single connected V, with the fold entirely on one side of the face.
        fold = .020
        vertices[:, 1] = 1.2 * np.abs(vertices[:, 0] - fold)
        cfg = self.config(preset=3, guide_count=480, render_count=1600, points_per_curve=11,
                          auto_scale_normalize=0, forward_axis=4, edge_feather=0)
        _, curves, _, fibers = self.call((vertices, tris), cfg, base=(vertices, tris), with_fibers=True)
        side = curves[:, 0, 0] - fold
        self.assertGreater(np.count_nonzero((side > 0) & (side < .005)), 10)
        self.assertGreater(np.count_nonzero((side < 0) & (side > -.005)), 10)
        np.testing.assert_array_equal(side < 0, side[fibers.parent] < 0)

    def test_macro_stagger_opposing_splay_and_wire_reach(self):
        cfg = self.config(preset=3, guide_count=480, render_count=4200, points_per_curve=11,
                          auto_scale_normalize=0, forward_axis=4, edge_feather=0,
                          clump_strength=.70, curl_strength=.45, frizz_strength=.40)
        meta, curves, _, fibers = self.call(straight_jaw(), cfg, with_fibers=True)
        render = np.arange(len(curves)) >= meta['guide_count']
        lower = render & (curves[:, 0, 2] < .024)
        body = lower & (fibers.layer == 1)
        delta = curves[:, -1] - curves[:, 0]
        # Compare lock medians, not individual outliers or a varying root height.
        drop = -delta[:, 2]
        angle = np.arctan2(delta[:, 0], drop)
        groups = [body & (fibers.parent == i) for i in np.unique(fibers.parent[body])]
        groups = [g for g in groups if g.sum() >= 10]
        self.assertGreaterEqual(len(groups), 8)
        falls = [np.median(drop[g]) for g in groups]
        turns = [np.median(angle[g]) for g in groups]
        self.assertGreater(np.percentile(falls, 90) - np.percentile(falls, 10), .004)
        self.assertLess(np.percentile(turns, 10), -.08)
        self.assertGreater(np.percentile(turns, 90), .08)
        halo = fibers.layer == 3
        self.assertTrue(.045 < halo[render].mean() < .10)
        wires = lower & halo
        # The plate faces -Y: measure stand-off beyond each wire's own sub-tuft.
        extra = curves[fibers.guide[wires], -1, 1] - curves[wires, -1, 1]
        self.assertGreater(np.mean(extra > .004), .30)
        self.assertGreater(np.median(fibers.radius[wires, 0]), np.median(fibers.radius[body, 0]))

    def test_corrugated_sculpt_preserves_dark_sparse_furrows(self):
        base, tris = straight_jaw(columns=61, rows=31)
        sculpt = base.copy()
        sculpt[:, 1] = -.004 - .002 * np.cos(2 * np.pi * base[:, 0] / .016)
        cfg = self.config(preset=2, forward_axis=4, guide_count=400, render_count=3600,
                          auto_scale_normalize=0, edge_feather=0)
        meta, curves, _, fibers = self.call((sculpt, tris), cfg, base=(base, tris), with_fibers=True)
        x, _, z = curves[:, 0].T
        interior = ((np.arange(len(x)) >= meta['guide_count']) & (fibers.layer == 1) &
                    (np.abs(x) < .048) & (z > .016) & (z < .048))
        signal = np.cos(2 * np.pi * x / .016)
        ridge, trough = interior & (signal > .75), interior & (signal < -.75)
        self.assertGreater(trough.sum(), 30)
        self.assertLess(trough.sum(), .90 * ridge.sum())
        length = np.linalg.norm(np.diff(curves, axis=1), axis=2).sum(axis=1)
        self.assertLess(np.median(length[trough]), .90 * np.median(length[ridge]))
        mid = fibers.ao[:, cfg.points_per_curve // 2]
        self.assertLess(np.median(mid[trough]), np.median(mid[ridge]) - .035)

    def test_covered_collar_and_philtrum_sweep(self):
        config = self.config(preset=3, points_per_curve=11, forward_axis=4, guide_count=240,
                             render_count=4800, edge_feather=1)
        meta, curves, _ = self.call(covered_collar(), config)
        self.assertEqual(meta["boundary_loop_count"], 3)
        self.assertFalse(meta["mouth_loop_detected"])
        x, y, z = curves[:, 0].T
        front = (y < -.036) & (z > .055) & (np.abs(x) < .022)
        self.assertGreater(np.count_nonzero(front & (z > .067)), 3, "Sparse under-nose rim")
        for sign in (-1, 1):
            wing = curves[front & (sign * x > .005)]
            self.assertGreater(len(wing), 5)
            arc = evaluated_cubic(wing, samples=11)
            outward = sign * (arc[:, 4, 0] - arc[:, 0, 0])
            self.assertGreater(np.median(outward), .002, "Upper lip should fan out before falling")

    def test_free_locks_wave_and_converge_transversely(self):
        for preset, points in ((3, 11), (4, 15)):
            with self.subTest(preset=preset):
                config = self.config(preset=preset, points_per_curve=points, forward_axis=4,
                                     guide_count=300, render_count=2000, edge_feather=0,
                                     curl_strength=.55, frizz_strength=0)
                meta, curves, _, fibers = self.call(straight_jaw(), config, with_fibers=True)
                guide, layer = fibers.guide, fibers.layer
                # Body followers near a compatible guide, hanging clear of the jaw.
                roots = curves[:, 0]
                distance = np.linalg.norm(roots - roots[guide], axis=1)
                tail = ((np.arange(len(curves)) >= meta["guide_count"]) & (layer == 1) &
                        (distance < .004) & (roots[:, 2] < .013) & (curves[:, -1, 2] < -.008))
                self.assertGreater(np.count_nonzero(tail), 40)
                arc = evaluated_cubic(curves[tail], samples=9)
                parent = evaluated_cubic(curves[guide[tail]], samples=9)
                spread = np.linalg.norm(arc[:, :, :2] - parent[:, :, :2], axis=2)
                self.assertLess(np.median(spread[:, -1]), .72 * np.median(spread[:, 4]))
                # Midpoint sag of the distal half, not just a slanted straight tail.
                sag = arc[:, 6, 0] - .5 * (arc[:, 4, 0] + arc[:, 8, 0])
                self.assertGreater(np.median(np.abs(sag)), .00035)

    def test_full_beard_distal_body_convergence(self):
        # Include unreleased shafts, not just the free tips below the jaw. Measure
        # in the guide's local 3-D cross-section so stagger isn't counted as splay.
        def spread(clump):
            config = self.config(preset=3, points_per_curve=11, forward_axis=4, edge_feather=0,
                                 guide_count=300, render_count=2000, clump_strength=clump)
            meta, curves, _, fibers = self.call(straight_jaw(), config, with_fibers=True)
            roots = curves[:, 0]
            distance = np.linalg.norm(roots - roots[fibers.guide], axis=1)
            body = ((np.arange(len(curves)) >= meta['guide_count']) & (fibers.layer == 1) &
                    (roots[:, 2] < .040) & (distance < .0035))
            self.assertGreater(np.count_nonzero(body), 200)
            follower = evaluated_cubic(curves[body], samples=21)
            spine = evaluated_cubic(curves[fibers.guide[body]], samples=21)
            axis = np.gradient(spine, axis=1)
            axis /= np.maximum(np.linalg.norm(axis, axis=2, keepdims=True), 1e-12)
            transverse = np.linalg.norm(np.cross(follower - spine, axis), axis=2)
            return np.median(transverse, axis=0)

        loose = spread(0.)
        locked = spread(.52)
        self.assertLess(locked[-1], .70 * locked[9], 'Body fibers must gather over the distal 55%')
        self.assertLess(locked[-1], .55 * loose[-1], 'Clump strength must affect actual tip spread')
        self.assertGreater(locked[-1], .00004, 'A lock must retain a finite cross-section')

    def test_closed_volume_and_cubic_minimum(self):
        meta, curves, _ = self.call(closed_loft(), self.config(preset=4, points_per_curve=4, forward_axis=4))
        self.assertEqual(meta["topology_kind"], "closed_volume")
        self.assertEqual(meta["binding_kind"], "proximal_patch")
        self.assertFalse(meta["mouth_loop_detected"])
        outward = curves[:, 0, 1] - curves[:, -1, 1]
        self.assertGreater(np.percentile(outward, 85), .008)
        self.assertGreater(np.percentile(outward, 85) - np.percentile(outward, 20), .005)

    def test_calibration_and_thread_replay(self):
        fixture = open_annulus()
        meta, curves, _ = self.call(fixture, self.config())
        bigger = (fixture[0] * 3.5, fixture[1])
        normalized, _, _ = self.call(bigger, self.config())
        self.assertAlmostEqual(meta["scale_factor"] / normalized["scale_factor"], 3.5, places=4)
        self.assertAlmostEqual(meta["strand_length_mm_p50"], normalized["strand_length_mm_p50"], delta=.6)
        manual, _, _ = self.call(bigger, self.config(auto_scale_normalize=0, manual_scale_mult=1.3))
        self.assertAlmostEqual(manual["scale_factor"], 1.3, places=6)
        threaded, replay, _ = self.call(fixture, self.config(thread_count=4))
        np.testing.assert_array_equal(curves, replay)
        self.assertEqual({k: v for k, v in meta.items() if k != "stage_timings_ms"},
                         {k: v for k, v in threaded.items() if k != "stage_timings_ms"})

    def test_winding_and_authored_skin_mask_without_uv(self):
        vertices, triangles = open_annulus()
        reversed_meta, _, _ = self.call((vertices, triangles[:, ::-1]), self.config())
        self.assertEqual(reversed_meta["forward_axis"], 4)
        self.assertTrue(reversed_meta["mouth_loop_detected"])
        base, borrowed = mesh_descriptor(vertices + [0, .005, 0], triangles)
        mask = (C.c_uint8 * len(triangles))(*([1] * (len(triangles) - 1) + [0]))
        skin = abi.MtgScalpInputV1(struct_size=C.sizeof(abi.MtgScalpInputV1), version=1,
                                   mesh=C.pointer(base), face_mask_count=len(mask), face_mask=mask)
        explicit, _, _ = self.call((vertices, triangles), self.config(base_mesh=C.pointer(skin)))
        self.assertEqual(explicit["binding_kind"], "explicit")
        self.assertNotIn(len(triangles) - 1, [row[0] for row in explicit["explicit_scalp_face_map"]])
        self.assertTrue(borrowed[0].size)


    def test_full_beard_local_envelope_and_long_beard_tail_budget(self):
        vertices, triangles = straight_jaw()
        # Authored skin sits 3 mm behind the open sculpt, as on a thin shell
        # fitted over a separate face mesh.
        base = (vertices + np.array([0, .003, 0], np.float32), triangles)
        full_cfg = self.config(preset=3, points_per_curve=11, forward_axis=4,
                               guide_count=40, render_count=650)
        full, curves, _ = self.call((vertices, triangles), full_cfg, base=base)
        overhang = max(0., float(vertices[:, 2].min() - curves[:, -1, 2].min()))
        self.assertLess(overhang, .015, "full-beard tips should follow local shell relief")

        long_cfg = self.config(preset=4, points_per_curve=15, forward_axis=4,
                               guide_count=40, render_count=650)
        long, _, _ = self.call((vertices, triangles), long_cfg, base=base)
        self.assertGreater(long["strand_length_mm_p50"], 1.5 * full["strand_length_mm_p50"])

    def test_proximal_cheek_edge_thins_and_shortens(self):
        vertices, triangles = open_annulus()
        meta, curves, _ = self.call((vertices, triangles),
                                    self.config(edge_feather=.85, render_count=4200))
        roots = curves[meta["guide_count"]:, 0]
        radial = np.sqrt((roots[:, 0] / .0725)**2 + ((roots[:, 2] + .019) / .056)**2)
        cheek = (radial > .95) & (roots[:, 2] > .002) & (np.abs(roots[:, 0]) < .045)
        cheek_inner = (radial > .75) & (radial < .80) & (roots[:, 2] > .002) & \
                      (np.abs(roots[:, 0]) < .045)
        self.assertGreater(np.count_nonzero(cheek), 4)
        self.assertGreater(np.count_nonzero(cheek_inner), 8)
        self.assertLess(np.count_nonzero(cheek), .34 * np.count_nonzero(cheek_inner),
                        "inflow cheek border density should fall below the legacy edge weight")
        lengths = np.linalg.norm(np.diff(curves, axis=1), axis=2).sum(axis=1)[meta["guide_count"]:]
        self.assertLess(np.median(lengths[cheek]), .72 * np.median(lengths[cheek_inner]))

    def test_vertex_color_gradient_is_sampled_along_source_walk(self):
        vertices, triangles = open_annulus()
        ramp = (vertices[:, 2] - vertices[:, 2].min()) / np.ptp(vertices[:, 2])
        colors = np.column_stack((.04 + .72*ramp, .04 + .72*ramp, .04 + .72*ramp,
                                  np.ones(len(vertices)))).astype(np.float32)
        _, _, _, fibers = self.call((vertices, triangles), self.config(), colored=colors, with_fibers=True)
        per_curve_range = np.ptp(fibers.color[..., 0], axis=1)
        self.assertGreater(np.count_nonzero(per_curve_range > .025), 20,
                           "painted source color should vary along sampled surface walks")

    def test_bristle_caliber_and_tip_by_preset(self):
        for preset, points in ((1, 5), (2, 9), (3, 11), (4, 15)):
            with self.subTest(preset=preset):
                cfg = self.config(preset=preset, points_per_curve=points, forward_axis=4,
                                  guide_count=160, render_count=1200)
                _, _, _, fibers = self.call(straight_jaw(), cfg, with_fibers=True)
                ratio = fibers.radius / fibers.radius[:, :1]
                shaft = ratio[(fibers.station > 0) & (fibers.station <= .55)]
                self.assertGreater(shaft.size, 0)
                self.assertTrue(np.all((shaft >= .72) & (shaft <= 1.)))
                self.assertTrue(np.all(np.diff(ratio, axis=1) <= 1e-6))
                tip = ratio[:, -1]
                if preset == 1:
                    self.assertTrue(np.all(tip > .40), 'Shaved stubble must keep blunt tips')
                else:
                    halo = fibers.layer == 3
                    self.assertTrue(halo.any())
                    self.assertTrue(np.all((tip[halo] >= .12) & (tip[halo] <= .16)))
                    self.assertTrue(np.all((tip[~halo] >= .16) & (tip[~halo] <= .22)))

    def test_root_and_interlock_visibility(self):
        cfg = self.config(preset=3, points_per_curve=11, forward_axis=4, edge_feather=0,
                          guide_count=300, render_count=2000)
        meta, curves, _, fibers = self.call(straight_jaw(), cfg, with_fibers=True)
        first = meta['guide_count']
        ao, layers = fibers.ao[first:], fibers.layer[first:]
        self.assertGreater(np.ptp(ao), .35)
        self.assertTrue(np.all(ao[:, 0] < ao[:, -1]))
        under, body, outer = ao[layers == 0], ao[layers == 1], ao[layers >= 2]
        self.assertLess(np.median(under[:, -1]), np.median(body[:, -1]) - .15)
        self.assertLess(np.median(body[:, 0]), np.median(outer[:, -1]) - .45)
        self.assertGreaterEqual(outer[:, -1].min(), .95, 'Exposed white tips must stay luminous')
        # Same layer and station: a depth-only remap cannot pass this check.
        roots = curves[:, 0]
        distance = np.linalg.norm(roots[first:] - roots[fibers.guide[first:]], axis=1)[layers == 1]
        near, far = np.percentile(distance, [25, 75])
        self.assertLess(body[distance <= near, 0].mean(), body[distance >= far, 0].mean() - .01)

    def test_evaluated_splines_respect_collider(self):
        fixture = open_annulus()
        y_wall = -.034
        wall = [(-.25, y_wall, -.25), (.25, y_wall, -.25),
                (.25, y_wall, .25), (-.25, y_wall, .25)]
        collider, borrowed = mesh_descriptor(wall, [(0, 1, 2), (0, 2, 3)])
        wild = dict(guide_count=180, render_count=1000, curl_strength=.65, frizz_strength=.65)
        for preset, points, options in ((2, 9, {}), (3, 11, {}), (4, 15, {}), (3, 11, wild)):
            with self.subTest(preset=preset, options=options):
                config = self.config(preset=preset, points_per_curve=points,
                                     collider_mesh=C.pointer(collider), **options)
                meta, curves, _ = self.call(fixture, config)
                if options:
                    self.assertGreater(meta['layer_counts'][3], 10)
                self.assertTrue(meta["mouth_loop_detected"])
                x, y, z = np.moveaxis(evaluated_cubic(curves), 2, 0)
                depth = y - y_wall
                self.assertFalse(np.any((np.min(depth, axis=1) < -1e-6) & (np.max(depth, axis=1) > 1e-6)))
                self.assertTrue(np.all((x/.0255)**2 + (z/.0095)**2 > 1), "A spline crossed the mouth aperture")
        self.assertTrue(borrowed[0].size)

    def test_long_beard_slides_over_chest(self):
        floor = -.021
        coat, borrowed = mesh_descriptor([(-.2, -.2, floor), (.2, -.2, floor),
                                          (.2, .2, floor), (-.2, .2, floor)], [(0, 1, 2), (0, 2, 3)])
        config = self.config(preset=4, points_per_curve=15, forward_axis=4, edge_feather=0,
                             collider_mesh=C.pointer(coat))
        meta, curves, _ = self.call(straight_jaw(), config)
        self.assertGreater(meta["render_tip_deflections"], 0)
        self.assertGreaterEqual(meta["render_count"], .95 * meta["render_budget"])
        self.assertTrue(np.all(evaluated_cubic(curves)[:, :, 2] > floor))
        self.assertTrue(borrowed[0].size)

    def test_bad_abi_and_configuration_keep_output_empty(self):
        mesh, borrowed = mesh_descriptor(*open_annulus())
        out = abi.MtgOutputGroom(struct_size=C.sizeof(abi.MtgOutputGroom), abi_version=101)
        for options, expected in [(dict(version=2), 2), (dict(struct_size=104), 2),
                                  (dict(points_per_curve=3), 1), (dict(forward_axis=5, up_axis=5), 1),
                                  (dict(flags=3), 1), (dict(reserved=(C.c_uint32 * 2)(0, 1)), 1)]:
            with self.subTest(options=options):
                config = self.config(**options)
                self.assertEqual(self.solve(C.byref(mesh), C.byref(config), C.byref(out)), expected)
                self.assertFalse(out.owner)
        self.assertTrue(borrowed[0].size)


if __name__ == "__main__":
    unittest.main()
