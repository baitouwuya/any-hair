"""Host checks: python tests/test_v010_unified_cpp.py
Full integration: blender -b -noaudio --factory-startup --python-exit-code 1 -P tests/test_v010_unified_cpp.py
Override fixtures with MTG_P2_GLB, MTG_P2_BRAID_GLB, MTG_BLUE_GLB and MTG_H35_GLB.
The twin-braid test needs the external ex08 hairstyle and skips if it is unavailable.
"""
import ctypes as C
import json
import os
import re
import sys
import time
import tomllib
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'addon'))
sys.path.insert(0, str(ROOT / 'tests'))
from test_cards_contract import resolve_fixture
import any_hair as addon
from any_hair.core import native_bridge as abi
from any_hair.core.xpbd_conformal_adapter import (
    ConformalBinding, bind_blender, macro_guides, _column, _geometry,
)

try:
    import bpy
except ImportError:
    bpy = None


def _segment_gaps(a, b, c, d):
    """Finite 3D segments. Compare four endpoint projections and the interior solution."""
    dot = lambda x, y: np.einsum('...i,...i->...', x, y)
    ab, cd = b - a, d - c

    def endpoint(p, origin, axis):
        t = dot(p - origin, axis) / np.maximum(dot(axis, axis), 1.e-24)
        return np.linalg.norm(p - origin - t.clip(0., 1.)[..., None] * axis, axis=-1)

    gap = np.minimum.reduce([endpoint(a, c, cd), endpoint(b, c, cd),
                             endpoint(c, a, ab), endpoint(d, a, ab)])
    n = np.cross(ab, cd)
    denom = dot(n, n)
    u = dot(np.cross(c - a, cd), n)
    v = dot(np.cross(c - a, ab), n)
    interior = (denom > 0) & (u >= 0) & (u <= denom) & (v >= 0) & (v <= denom)
    height = abs(dot(c - a, n)) / np.sqrt(np.where(denom > 0., denom, 1.))
    return np.where(interior, np.minimum(height, gap), gap)


class ContractTests(unittest.TestCase):
    def test_c_header(self):
        header = (ROOT / 'native/include/mesh_to_groom_c_api.h').read_text(encoding='utf-8')
        self.assertEqual(abi.verify_layout(), 101)
        self.assertRegex(header, r'#define MTG_ABI_VERSION 101u\b')
        primitives = {'int32_t': abi.I32, 'uint32_t': abi.U32, 'uint64_t': abi.U64,
                      'float': abi.F32, 'double': abi.F64, 'void*': C.c_void_p}
        # Select the desktop pointer-width branch before reading literal ABI assertions.
        header = re.sub(r'^#if UINTPTR_MAX == UINT64_MAX\n(.*?)^#else\n.*?^#endif$',
                        r'\1', header, flags=re.M | re.S)
        checked = {}
        for name, size, align in re.findall(r'^MTG_LAYOUT\(([^,]+), (\d+), (\d+)\);', header, re.M):
            cls = primitives[name] if name in primitives else getattr(abi, name)
            checked[cls] = (int(size), int(align), {})
        for name, field, off in re.findall(r'^MTG_OFFSET\((\w+), (\w+), (\d+)\);', header, re.M):
            checked[getattr(abi, name)][2][field] = int(off)
        self.assertEqual(checked, abi.ABI_LAYOUT)
        self.assertEqual(tuple(map(C.sizeof, (abi.MtgCurveBuffers, abi.MtgPointBuffers, abi.MtgOutputGroom))),
                         (160, 144, 544))

    def test_finite_stem_contacts_all_angles(self):
        # Acute, orthogonal, obtuse, nearly reversed and exactly collinear.
        angles = np.deg2rad([0., 2., 30., 90., 120., 179.999, 180.])
        d = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])
        x = np.broadcast_to([1., 0., 0.], d.shape)
        for height in (0., 1.49, 1.51):
            z = np.array([0., 0., height])
            np.testing.assert_allclose(_segment_gaps(-x, x, z - d, z + d), height, atol=1.e-10)
        np.testing.assert_allclose(_segment_gaps(-x, x, 3*x, 2*x), 1.)
        np.testing.assert_allclose(_segment_gaps(x, x, -x, -x), 2.)

    def test_calibrated_cubic_stem_witnesses(self):
        # Two cubics launch above a planar scalp. Only the second returns
        # through it before 25 mm. Both distal endpoints are above the scalp.
        cvs = np.array([[0, 0, 0], [10, 0, 4], [20, 0, 4], [30, 0, 4],
                        [0, 0, 0], [10, 0, 4], [20, 0, -9], [30, 0, 4]], float)
        offsets = np.array([0, 4, 8])
        sample = BlenderTests._guide_stems
        stems = sample(cvs * .001, offsets, .001)
        np.testing.assert_allclose(stems, sample(cvs * .0037, offsets, .0037), atol=1.e-10)
        self.assertTrue(np.all(stems[:, 0, 2] > 0))
        self.assertGreater(stems[0, 2:, 2].min(), .025)
        self.assertLess(stems[1, 2:, 2].min(), -1.)

    def test_manifest(self):
        manifest = tomllib.loads((ROOT / 'addon/any_hair/blender_manifest.toml').read_text(encoding='utf-8'))
        self.assertEqual(addon.bl_info['version'], (1, 4, 3))
        self.assertEqual(manifest['version'], '1.4.3')
        self.assertEqual(manifest['blender_version_min'], '5.0.0')
        self.assertEqual(set(manifest['platforms']), {'linux-x64','windows-x64','macos-arm64'})

    def test_conformal_rest_stations(self):
        g = np.array([[0.,0,0],[1,0,0],[2,0,0]])
        # Parallel neighbors have different lock IDs and different posed motions.
        points = np.array([[.5,0,.1],[1.,0,.1],[1.5,0,.1],[.5,0,.2],[1.5,0,.2]])
        u = np.array([.25,.5,.75,.25,.75]); ids = np.array([7,41]); offsets = np.array([0,3,5])
        bind = ConformalBinding.bind({7:g,41:g}, points, offsets, ids, ids, [.25,.25], u)
        np.testing.assert_allclose(bind.deform({7:g,41:g}), points, atol=1e-6)
        bend = np.array([[0.,0,0],[2,0,0],[2,1,0]])
        # Bending in XY preserves the binormal offset and uses rest arc length despite stretching.
        result = bind.deform({7:bend, 41:g+[4,5,6]})
        np.testing.assert_allclose(result[:3], [[1,0,.1],[2,0,.1],[2,.5,.1]], atol=1e-6)
        np.testing.assert_allclose(result[3:], points[3:]+[4,5,6], atol=1e-6)
        np.testing.assert_allclose(bind.deform({7:np.insert(bend, 1, [1,0,0], axis=0),41:g+[4,5,6]},
            rest_stations={7:[0,.25,.5,1]}), result, atol=1e-6)
        with self.assertRaises(ValueError):
            ConformalBinding.bind({7:g,41:g}, points, offsets, ids, ids, [.25,.25], [.25,.7,.6,.25,.75])
        with self.assertRaises(ValueError):
            ConformalBinding.bind({7:g,41:g}, points, offsets, ids, [41,7], [.25,.25], u)


    def test_follicle_skin_preserves_authored_stations_and_uses_physical_hold(self):
        offsets = np.array([0, 5, 10], dtype=np.int32)
        regions = np.full(2, -1, dtype=np.int32)
        points = np.zeros((10, 3), dtype=np.float32)
        points[:, 2] = [0, .002, .012, .016, .050, 0, .010, .032, .042, .090]
        arc = np.tile(np.array([0., .04, .16, .25, 1.], dtype=np.float32), 2)
        station, hold = abi.dynamics_fields(arc, offsets, regions, points, has_mount=False,
                                            emergence_length=.004, scalp_gather_end=[3, 3])
        np.testing.assert_equal(station[[0, 3, 4, 5, 8, 9]], [0., .25, 1., 0., .25, 1.])
        np.testing.assert_equal(hold[[0, 1, 4, 5, 6, 9]], [1., 1., 0., 1., 1., 0.])
        self.assertTrue(np.all((hold[[2, 3, 7, 8]] > 0.0) & (hold[[2, 3, 7, 8]] < 1.0)))
        # A sparse legacy bridge whose second knot is already far from skin.
        _, legacy = abi.dynamics_fields(arc, offsets, regions, points, has_mount=False, emergence_length=.004)
        self.assertEqual(legacy[6], 0.0)

    def test_hollow_crown_hold_is_measured_from_emergence(self):
        from any_hair.core.gathered_throats import Paths
        from any_hair.core.xpbd_conformal_adapter import _apply_emergence_hold

        exterior = np.linspace(0., .16, 33)
        stems = (.005, .13, .13, .13)
        points = np.zeros((4 * (len(exterior) + 2), 3), dtype=np.float32)
        offsets = np.arange(5) * (len(exterior) + 2)
        for i, stem in enumerate(stems):
            points[offsets[i]:offsets[i + 1], 2] = np.r_[-stem, -.5 * stem, exterior]
        paths = Paths(points, offsets)
        hold = np.broadcast_to(np.linspace(1., 0., offsets[1]), (4, offsets[1])).copy()
        hold[3] = 1.
        original = hold.copy()
        _apply_emergence_hold(paths, np.full(4, 2), [0, 0, 1, 0], [False, False, False, True], hold.ravel(), .16)
        np.testing.assert_array_equal(hold[:, :3], 1.)
        np.testing.assert_allclose(hold[0, 2:], hold[1, 2:], atol=1e-6)
        self.assertTrue(np.any((0. < hold[1]) & (hold[1] < 1.)))
        np.testing.assert_array_equal(hold[:2, -12:], 0.)
        np.testing.assert_array_equal(hold[2:, 3:], original[2:, 3:])

    def test_gathered_throat_uses_its_own_crossing_and_nozzle(self):
        from any_hair.core.gathered_throats import Collar, Paths, apply_cinch, label_collars

        normal = np.array([0., 0., -1.])
        collar = Collar(np.array([0., 1., .2]), normal, .26, 1, -.6)
        lengths = np.array([12, 14, 12])
        offsets = np.r_[0, np.cumsum(lengths)]
        z = [np.linspace(.55, -.96, lengths[0]), np.linspace(1., -.96, lengths[1]),
             np.linspace(.5, -.96, lengths[2])]
        points = np.concatenate([np.column_stack((np.zeros(len(d)), np.full(len(d), y), d))
                                 for d, y in zip(z, (1., 1.1, .55), strict=True)])
        paths = Paths(points, offsets)
        labels, indices = label_collars(paths, np.zeros(3), [collar])
        np.testing.assert_array_equal(labels, [1, 1, 0])
        self.assertNotEqual(indices[0], indices[1])
        station = np.concatenate([np.linspace(0., 1., n) for n in lengths])
        hold = np.linspace(1., 0., len(points))
        loose_station, loose_hold = station[offsets[2]:].copy(), hold[offsets[2]:].copy()
        apply_cinch(paths, labels, indices, station, hold)
        for start, stop, index in zip(offsets[:2], offsets[1:3], indices[:2], strict=True):
            pinned = slice(start, start + index + 1)
            np.testing.assert_array_equal(station[pinned], 0.)
            np.testing.assert_array_equal(hold[pinned], 1.)
            self.assertEqual(station[stop - 1], 1.)
            self.assertEqual(hold[stop - 1], 0.)
            self.assertTrue(np.all(np.diff(station[start + index:stop]) > 0.))
            self.assertTrue(0. < hold[start + index + 1] < 1.)
        np.testing.assert_array_equal(station[offsets[2]:], loose_station)
        np.testing.assert_array_equal(hold[offsets[2]:], loose_hold)

    def test_tail_sections_use_physical_depth_for_short_wraps(self):
        from any_hair.core.gathered_throats import Paths
        from any_hair.core.xpbd_conformal_adapter import _tail_section_stations

        points = np.asarray([
            (0, 0, 1), (0, 0, 0), (0, 0, -.4), (1, 0, -.8), (1, 0, -.6),
            (0, 1, 1), (0, 1, 0), (1, 1, -.4), (0, 1, -.5),
        ], np.float32)
        paths = Paths(points, np.asarray([0, 5, 9]))
        station = np.zeros(len(points), np.float32)
        _tail_section_stations(paths, [0, 1], [1, 1], np.asarray([0., 0., -1.]), .8, station)
        np.testing.assert_allclose(station, [0, 0, .5, 1, 1, 0, 0, .5, .625], atol=1e-6)

    def test_tail_follower_bounds_preserve_median_and_tie_order(self):
        from any_hair.core.xpbd_conformal_adapter import _tail_followers

        class Tree:
            def __init__(self, point):
                self.point = np.asarray(point, np.float32)
                self.queries = []

            def find(self, point):
                p = np.asarray(point, np.float32)
                self.queries.append(p)
                return self.point, 0, float(np.linalg.norm(p - self.point))

        class Paths:
            tips = np.arange(6)
            arc = np.ones(6)

            def sample(self, rows, distances):
                return samples[rows]

        left, right = Tree([-.01, 0., 0.]), Tree([.01, 0., 0.])
        samples = np.zeros((6, 5, 3))
        samples[1, :, 0] = .01  # Follows the right tail at all five stations.
        samples[2, :-1, 0] = 1.  # Only the tip touches the left tail.
        samples[2, -1, 0] = -.01
        samples[3, :, 0] = -.01
        samples[3, -1, 0] = .10  # The terminal must also be near the lock.
        samples[4, :, 0] = 2.   # The bounds reject the entire distant row.
        support = {i: (tree, tree.point, 1, 0., (-1., 1.), .08, (tree.point, tree.point))
                   for i, tree in enumerate((left, right), 1)}
        ties = np.array([0, 0, 0, 0, 0, 2], np.int32)
        actual = _tail_followers(Paths(), ties, support, .1, 0, 1, np.zeros(3))
        np.testing.assert_array_equal(actual, [1, 2, 0, 0, 0, 2])
        self.assertTrue(all(abs(point[0]) < .1 for tree in (left, right) for point in tree.queries))

    def test_rooted_arc_binding(self):
        # The guide emerges at 75% of its rest arc, the fiber at 25%.
        guide = np.array([[0,0,0], [3,0,0], [4,0,0]], dtype=float)
        fiber = np.array([[2,0,.1], [2.5,0,.1], [4,0,.1]], dtype=float)
        binding = ConformalBinding.bind({5:guide}, fiber, [0,3], [5], [-1], [-1], [-1]*3,
                                        render_core_counts=[1], guide_core_counts={5:1})
        np.testing.assert_allclose(binding.locks[5].u, [0., .75, 1.])
        np.testing.assert_allclose(binding.deform({5:guide}), fiber, atol=1e-6)
        posed = np.array([[0,0,0], [0,3,0], [-1,3,0]], dtype=float)
        np.testing.assert_allclose(binding.deform({5:posed})[0], fiber[0], atol=1e-6)
        roots = np.array([[2., .2, .5]])
        np.testing.assert_allclose(binding.deform({5:posed}, root_positions=roots)[0], roots[0], atol=1e-6)

    def test_xpbd_solver_grid_keeps_endpoints(self):
        from any_hair.core.ue_groom_export import _Strands, _solver_grid
        xyz = np.array([[0,0,0],[1,0,0],[.12,.5,0], [0,1,0],[1,1,0],[2,1,0],[3,1,0]], np.float32)
        data = _Strands(np.array([3,4]), xyz, np.arange(2), np.arange(2), np.ones(2),
                        np.zeros((2,2)), np.ones(7), np.ones((7,3)))
        out = _solver_grid(data)
        n = out.cv[0]
        self.assertEqual(out.cv.tolist(), [n,n])
        paths = out.xyz.reshape(2,n,3)
        np.testing.assert_array_equal(paths[:,0], xyz[[0,3]])
        np.testing.assert_array_equal(paths[:,-1], xyz[[2,6]])
        segments = np.diff(paths,axis=1)
        self.assertTrue(np.all(np.sum(segments[:,1:] * segments[:,:-1],axis=2) > 0.))


@unittest.skipUnless(bpy, 'Blender background integration')
class BlenderTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        addon.register()
        self.addCleanup(addon.unregister)

    def test_registration(self):
        self.assertEqual(bpy.context.scene.any_hair.to_config().shader_mode, 'SOURCE_TEXTURE')
        self.assertEqual(bpy.context.scene.any_hair.gn_children, 3)
        self.assertTrue(hasattr(bpy.types, 'ANY_HAIR_OT_generate'))

    def test_reflected_mesh_corner_order(self):
        mesh = bpy.data.meshes.new('seam')
        mesh.from_pydata([(0,0,0),(1,0,0),(0,1,0),(1,1,0)], [], [(0,1,2),(2,1,3)])
        mesh.update()
        obj = bpy.data.objects.new('mirrored', mesh)
        bpy.context.collection.objects.link(obj)
        obj.scale = (-2,1,1)
        obj.location = (3,0,0)
        uv = np.arange(12, dtype=np.float32).reshape(2,3,2) / 12
        mesh.uv_layers.new(name='BaseUV').uv.foreach_set('vector', uv.ravel())
        mesh.uv_layers.new(name='NormalUV').uv.foreach_set('vector', (1-uv).ravel())
        colors = np.arange(24, dtype=np.float32).reshape(2,3,4) / 24
        attr = mesh.color_attributes.new('color', 'FLOAT_COLOR', 'CORNER')
        attr.data.foreach_set('color', colors.ravel())
        mat = bpy.data.materials.new('test maps')
        mat.use_nodes = True
        mesh.materials.append(mat)
        tree = mat.node_tree
        bsdf = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
        for name, texcoord in [('Base Color','BaseUV'), ('Normal','NormalUV')]:
            tex = tree.nodes.new('ShaderNodeTexImage')
            tex.image = bpy.data.images.new(name, width=2, height=2, float_buffer=True)
            uvnode = tree.nodes.new('ShaderNodeUVMap')
            uvnode.uv_map = texcoord
            tree.links.new(uvnode.outputs['UV'], tex.inputs['Vector'])
            output = tex.outputs['Color']
            if name == 'Normal':
                normal = tree.nodes.new('ShaderNodeNormalMap')
                tree.links.new(output, normal.inputs['Color'])
                output = normal.outputs['Normal']
            tree.links.new(output, bsdf.inputs[name])
        snapshot = abi.MeshSnapshot(bpy.context.evaluated_depsgraph_get(), obj)
        view = snapshot.data
        np.testing.assert_allclose(abi._view(view.positions_xyz, 4, 3), [[3,0,0],[1,0,0],[3,1,0],[1,1,0]])
        np.testing.assert_array_equal(abi._view(view.triangle_indices, 2, 3), [[2,1,0],[3,1,2]])
        for ptr, values, width in ((view.triangle_uv,uv,2),(view.normal_triangle_uv,1-uv,2),
                                   (view.colors_rgba,colors,4)):
            np.testing.assert_allclose(abi._view(ptr, 6, width), values[:,::-1].reshape(6,width))
        self.assertEqual(view.color_domain, 2)
        self.assertEqual(view.materials[0].base_color.contents.encoding, 0)
        self.assertEqual(view.materials[0].normal_gl.contents.encoding, 2)

    def _mock_output(self, *, snapshot=None, face_map=None, root=None, root_uv=None, bary=None):
        out = abi.MtgOutputGroom(curve_count=2, point_count=8)
        out.scalp_binding = snapshot
        keep = []
        def buffer(owner, field, ptr_type, values):
            array = (ptr_type._type_ * len(values))(*values)
            keep.append(array)
            setattr(owner, field, C.cast(array, ptr_type))
        for field, ty in abi.MtgCurveBuffers._fields_:
            values = dict(offsets=[0,4,8], root_uv=[0,0,-1,-1], root_triangle=[0,-1],
                          root_barycentric=[1,0,0,0,0,0], groom_guide=[1,0],
                          parent_lock_id=[-1,0], parent_u=[-1,.5], scalp_gather_end=[2,2]).get(field, [0,0])
            if snapshot is not None:
                values = dict(root_uv=list(root_uv) * 2, root_triangle=[0, 0],
                              root_barycentric=list(bary) * 2, parent_lock_id=[-1, -1],
                              parent_u=[-1, -1]).get(field, values)
            buffer(out.curves, field, ty, values)
        for field, ty in abi.MtgPointBuffers._fields_:
            width = 4 if field.endswith('rgba') else (3 if field.endswith('xyz') else 1)
            values = dict(positions_xyz=[0,0,0,.5,0,0,1,0,0,2,0,0,1,.1,0,1.25,.1,0,1.5,.1,0,2,.1,0],
                          radius=[.01]*8, surf_normal_xyz=[0,0,1]*8,
                          source_color_rgba=[.8,.6,.4,1]*8, xpbd_bind_u=[0,.25,.5,1]*2,
                          parent_point_u=[-1,-1,-1,-1,.5,.625,.75,1]).get(field, [0.]*(8*width))
            if snapshot is not None and field == 'positions_xyz':
                values = (root + np.arange(4)[:, None] * np.array([.001, -.002, .015])).ravel().tolist() * 2
            buffer(out.points, field, ty, values)
        out.scalp.vertex_count, out.scalp.triangle_count = 3, 1
        buffer(out.scalp, 'positions_xyz', abi.PF, [0,0,0,1,0,0,0,1,0])
        buffer(out.scalp, 'triangle_indices', abi.PI, [0,1,2])
        buffer(out.scalp, 'vertex_uv', abi.PF, [0,0,1,0,0,1])
        stats = dict(cranial_center_world=[0., 0., 0.], skull_radius_world=1.)
        if snapshot is not None:
            stats.update(scalp_mode='explicit_object', explicit_scalp_face_map=face_map)
        stats_json = json.dumps(stats).encode()
        buffer(out, 'stats_json', C.POINTER(C.c_char), stats_json + b'\x00')
        out.stats_json_byte_count = len(stats_json)
        out.stats.guide_curve_count = out.stats.render_curve_count = out.stats.macro_lock_count = 1
        out.frame.front_axis, out.frame.world_units_per_canonical_unit = 1, 1.
        return out, keep

    def test_blender_output_views(self):
        # Exercise the Blender half of the ABI before a platform library exists.
        from contextlib import nullcontext
        from unittest.mock import patch
        from any_hair.core import GroomConfig, generate_volumetric_groom

        out, keep = self._mock_output()
        bpy.ops.mesh.primitive_cube_add()
        with patch.object(abi, 'solve', return_value=nullcontext(out)):
            result = generate_volumetric_groom(bpy.context, bpy.context.object, None, GroomConfig(gn_children=1))
        groom = bpy.data.objects[result.groom_object_name]
        scalp = bpy.data.objects[result.scalp_object_name]
        guide = bpy.data.objects[result.stats['guide_object_name']]
        self.assertTrue(scalp.get('is_groom_scalp') and scalp.data.get('any_hair_owned'))
        self.assertEqual(groom.data.surface, scalp)
        self.assertEqual(guide.data.surface, scalp)
        self.assertEqual(groom.parent, scalp)
        np.testing.assert_equal(_column(groom.data, 'xpbd_bind_u', 'POINT', np.float32), [0., .25, .5, 1.])
        groom.data.attributes.remove(groom.data.attributes['scalp_gather_end'])
        bind = bind_blender(groom)
        target = groom.evaluated_get(bpy.context.evaluated_depsgraph_get())
        np.testing.assert_allclose(abi._read(target.data.position_data, 'vector', 3, np.float32),
                                   bind.deform({0:np.array([[0,0,0],[.5,0,0],[1,0,0],[2,0,0]])}), atol=1e-6)
        self.assertEqual([o for o in bpy.context.scene.objects if o.type == 'MESH' and not o.hide_render],
                         [groom.data.surface])
        tree = groom.data.materials[0].node_tree
        surface = next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL').inputs['Surface']
        shader = surface.links[0].from_node
        self.assertEqual((shader.type, shader.model), ('BSDF_HAIR_PRINCIPLED', 'CHIANG'))
        self.assertEqual(shader.inputs['Random'].links[0].from_node.bl_idname, 'ShaderNodeHairInfo')
        self.assertFalse(any(n.type in {'BSDF_DIFFUSE', 'MIX_SHADER'} for n in tree.nodes))
        finish = groom.modifiers[0]
        children = next(s for s in finish.node_group.interface.items_tree if s.name == 'Children')
        inputs = getattr(getattr(finish, 'properties', None), 'inputs', None)
        if inputs is None:
            finish[children.identifier] = 3
        else:
            getattr(inputs, children.identifier).value = 3
        groom.update_tag()
        bpy.context.view_layer.update()
        evaluated = groom.evaluated_get(bpy.context.evaluated_depsgraph_get())
        self.assertEqual(len(evaluated.data.curves), 3)

    @staticmethod
    def _binding_mesh(name, vertices, faces, *, with_uv=False):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        if with_uv:
            layer = mesh.uv_layers.new(name='Authored Scalp UV')
            side = int(np.ceil(np.sqrt(len(faces))))
            for poly in mesh.polygons:
                tile = np.array([poly.index % side, poly.index // side])
                for loop, corner in zip(poly.loop_indices, ((.05, .05), (.95, .05), (.95, .95), (.05, .95))):
                    layer.uv[loop].vector = (tile + corner) / side
        return obj

    @staticmethod
    def _world_roots(obj):
        points, offsets = _geometry(obj.data)
        matrix = np.asarray(obj.matrix_world, np.float64)
        return points[offsets[:-1]] @ matrix[:3, :3].T + matrix[:3, 3]

    def _check_direct_pins(self, groom, surface, allowed=None):
        mesh = surface.data
        mesh.calc_loop_triangles()
        corners = abi._read(mesh.loop_triangles, 'vertices', 3, np.int32)
        loops = abi._read(mesh.loop_triangles, 'loops', 3, np.int32)
        xyz = abi._read(mesh.vertices, 'co', 3, np.float32)
        uv = abi._read(mesh.uv_layers[groom.data.surface_uv_map].uv, 'vector', 2, np.float32)
        index = _column(groom.data, 'xpbd_root_triangle', 'CURVE', np.int32)
        weight = abi._read(groom.data.attributes['xpbd_root_barycentric'].data, 'vector', 3, np.float32)
        for target in (groom.data.surface, groom.parent):
            self.assertEqual(target.original if target.is_evaluated else target, surface)
        self.assertTrue(np.all((index >= 0) & (index < len(corners))))
        if allowed is not None:
            self.assertTrue(np.all(allowed[corners[index]]))
        self.assertTrue(np.all(weight >= 0.))
        np.testing.assert_allclose(weight.sum(axis=1), 1., atol=1e-6)
        matrix = np.asarray(surface.matrix_world, np.float64)
        root = np.einsum('ij,ijk->ik', weight, xyz[corners[index]]).astype(np.float64)
        np.testing.assert_allclose(self._world_roots(groom), root @ matrix[:3, :3].T + matrix[:3, 3],
                                   atol=3e-7, rtol=0.)
        answer = np.einsum('ij,ijk->ik', weight, uv[loops[index]])
        for name in ('groom_root_uv', 'surface_uv_coordinate'):
            actual = abi._read(groom.data.attributes[name].data, 'vector', 2, np.float32)
            np.testing.assert_allclose(actual, answer, atol=2e-6, rtol=0.)
        return index, weight

    def test_direct_binding_reflected_quad_finish_and_exports(self):
        from contextlib import nullcontext
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from any_hair.core import GroomConfig, generate_volumetric_groom
        from any_hair.core.ue_groom_export import UE_GUIDES_ONLY, export_ue_groom_alembic
        from any_hair.core.xgen_export import export_xgen_groom

        scalp = self._binding_mesh('Caller scalp', [(0,0,0), (.08,0,0), (.08,.08,0), (0,.08,0)],
                                   [(0, 1, 2, 3)], with_uv=True)
        scalp.location = (.13, -.07, .23)
        scalp.rotation_euler.y = .27
        scalp.scale = (-1., .8, 1.2)
        bpy.ops.mesh.primitive_cube_add()
        source = bpy.context.object
        context = bpy.context
        context.view_layer.update()
        snap = abi.MeshSnapshot(context.evaluated_depsgraph_get(), scalp, explicit_scalp=True)
        self.assertTrue(snap.scalp_binding.reflected)
        tri, corners = 1, np.array([2, 0, 1])
        bary = np.array([.18, .27, .55], np.float32)
        xyz = abi._view(snap.data.positions_xyz, snap.data.vertex_count, 3)
        root = bary @ xyz[snap.scalp_binding.eval_tri_verts[tri, corners]]
        uv = bary @ snap.scalp_binding.eval_tri_uv[tri, corners]
        out, keep = self._mock_output(snapshot=snap.scalp_binding, face_map=[[tri, *corners.tolist()]],
                                      root=root, root_uv=uv, bary=bary)
        original_data = scalp.data
        with patch.object(abi, 'solve', return_value=nullcontext(out)) as solve:
            result = generate_volumetric_groom(context, source, None, GroomConfig(gn_children=3), scalp_obj=scalp)
        context.view_layer.update()
        self.assertEqual(solve.call_args.kwargs['scalp_obj'], scalp)
        groom = context.scene.objects[result.groom_object_name]
        guide = context.scene.objects[result.stats['guide_object_name']]
        self.assertEqual(result.scalp_object_name, scalp.name)
        self.assertEqual(scalp.data, original_data)
        self.assertFalse(any(o.get('is_groom_scalp') for o in context.scene.objects))
        self.assertFalse(scalp.add_rest_position_attribute)
        self.assertFalse(len(scalp.modifiers) or len(scalp.data.materials) or scalp.hide_render or scalp.hide_viewport)
        for obj in (groom, guide):
            index, weights = self._check_direct_pins(obj, scalp)
            np.testing.assert_array_equal(index, [tri])
            np.testing.assert_allclose(weights[0, 2 - corners], bary, atol=1e-7)
            np.testing.assert_allclose(self._world_roots(obj)[0], root, atol=3e-7, rtol=0.)
        evaluated = groom.evaluated_get(context.evaluated_depsgraph_get())
        self.assertEqual(len(evaluated.data.curves), 3)
        self._check_direct_pins(evaluated, scalp)

        scalp.location.z += .031
        shift = np.array([0., 0., .031])
        context.view_layer.update()
        evaluated = groom.evaluated_get(context.evaluated_depsgraph_get())
        np.testing.assert_allclose(self._world_roots(evaluated), np.tile(root + shift, (3, 1)), atol=3e-7, rtol=0.)
        scalp.shape_key_add(name='Basis')
        lift = scalp.shape_key_add(name='Deform surface')
        for vertex in lift.data:
            vertex.co.z += .018
        lift.value = 1.
        context.view_layer.update()
        evaluated = groom.evaluated_get(context.evaluated_depsgraph_get())
        shift += np.asarray(scalp.matrix_world, np.float64)[:3, :3] @ [0., 0., .018]
        np.testing.assert_allclose(self._world_roots(evaluated), np.tile(root + shift, (3, 1)), atol=3e-7, rtol=0.)

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            maya = export_xgen_groom(context, groom, folder / 'maya.abc', export_maya_script=False)
            self.assertEqual(maya.scalp_face_count, 1)
            self.assertEqual(maya.scalp_path.name, 'maya_scalp.abc')
            self.assertTrue(maya.scalp_path.is_file())
            export_ue_groom_alembic(folder / 'ue.abc', groom, profile=UE_GUIDES_ONLY, export_xpbd_pins=True, context=context)
            pins = json.loads((folder / 'ue.xpbd_pins.json').read_text())
            self.assertEqual(pins['root_triangle_domain'], 'blender_loop_triangles')
            self.assertEqual(pins['root_triangle_indices'], [tri])
            self.assertEqual(pins['scalp_triangle_count'], 2)
            np.testing.assert_allclose(pins['root_barycentrics'], weights, atol=1e-7)
            self.assertTrue((folder / 'ue.abc').is_file())

        # A topology-changing evaluation must fail before replacing the groom.
        mod = scalp.modifiers.new('Incompatible topology', 'TRIANGULATE')
        context.view_layer.update()
        changed = abi.MeshSnapshot(context.evaluated_depsgraph_get(), scalp, explicit_scalp=True)
        out.scalp_binding = changed.scalp_binding
        with patch.object(abi, 'solve', return_value=nullcontext(out)):
            with self.assertRaisesRegex(ValueError, 'changed binding triangle topology'):
                generate_volumetric_groom(context, source, None, GroomConfig(), scalp_obj=scalp)
        self.assertEqual(context.scene.objects.get(groom.name), groom)
        self.assertEqual(scalp.modifiers[0], mod)

    def _explicit_native_fixture(self, *, hanging=False):
        from any_hair.core import GroomConfig

        # A grooved hair shell with a lining. The open cap and collision head
        # use the same vertices and quads in the growth region.
        sectors, rings = 40, 22
        def patch(radii, center_z, stop, rows, groove=0., hem=None):
            angles = 2 * np.pi * np.arange(sectors) / sectors
            verts, faces = [(0., 0., center_z + radii[2] - groove)], []
            for ring in range(1, rows + 1):
                t = stop * ring / rows
                x, y = radii[0] * np.sin(t) * np.cos(angles), radii[1] * np.sin(t) * np.sin(angles)
                z = center_z + radii[2] * np.cos(t) - groove * np.exp(-((x - .004 - .07*y) / .004)**2)
                verts.extend(zip(x, y, z))
                for k in range(sectors):
                    a = 1 + (ring - 1) * sectors + k
                    b = 1 + (ring - 1) * sectors + (k + 1) % sectors
                    faces.append((0, a, b) if ring == 1 else (a - sectors, a, b, b - sectors))
            if hanging and hem is not None:
                # Continue both sides of the lined shell into a rear curtain.
                # Keep the front hem short and the rear hem above Z = 0.
                rear = np.clip((np.sin(angles) - .30) / .40, 0., 1.)
                for u in np.linspace(0., 1., 25)[1:]:
                    start = len(verts)
                    row_z = z - u * (.008 * (1. - rear) + (z - hem) * rear)
                    verts.extend(zip(x, y * (1. - .10 * u * rear), row_z))
                    for k in range(sectors):
                        a, b = start + k, start + (k + 1) % sectors
                        faces.append((a - sectors, a, b, b - sectors))
            return verts, faces

        def rim_indices(vertex_count):
            rim = list(range(vertex_count - sectors, vertex_count))
            return zip(rim, rim[1:] + rim[:1])

        outer, outer_faces = patch((.116, .101, .132), .15, 1.70, rings, .006, hem=.020)
        inner, inner_faces = patch((.109, .096, .132), .105, 1.70, rings, .006, hem=.019)
        n = len(outer)
        bridge = [(b, a, a + n, b + n) for a, b in rim_indices(n)]
        lining = [tuple(v + n for v in reversed(face)) for face in inner_faces]
        hair, faces = outer + inner, outer_faces + lining + bridge
        if hanging:
            # Disconnected, outward-facing lock overlapping the donor curtain
            # by 32 mm, floating ~40 mm behind the neck. Only it reaches Z < 0.
            xs = np.linspace(-.036, .036, 19)
            for i, z in enumerate(np.linspace(.052, -.065, 31)):
                start = len(hair)
                y = .095 * np.sqrt(1. - (xs / .115)**2) + .05 * (z - .052)
                hair.extend(zip(xs, y, np.full_like(xs, z)))
                if i:
                    for a in range(start, start + len(xs) - 1):
                        faces.append((a - len(xs), a + 1 - len(xs), a + 1, a))
        source = self._binding_mesh('Hair shell', hair, faces)
        nhead, cap_rings = 21, 8
        head_points, head_faces = patch((.097, .086, .106), .15, np.pi * nhead / (nhead + 1), nhead)
        if hanging:
            # Replace the bottom of the head with a continuous neck cylinder.
            head_points = head_points[:1 + 18 * sectors]
            head_faces = head_faces[:18 * sectors]
            for z in np.linspace(.055, -.095, 21):
                start = len(head_points)
                head_points.extend((x, y, z) for x, y, _ in head_points[-sectors:])
                head_faces.extend((a, a + sectors, b + sectors, b) for a, b in rim_indices(start))
        bottom = len(head_points)
        head = self._binding_mesh('Closed Head', head_points + [(0., 0., -.095 if hanging else .044)],
                                  head_faces + [(b, a, bottom) for a, b in rim_indices(bottom)], with_uv=True)
        open_head = self._binding_mesh('Open-neck Head', head_points, head_faces, with_uv=True)
        top_count = 1 + cap_rings * sectors
        scalp = self._binding_mesh('Open Scalp', head_points[:top_count], head_faces[:cap_rings * sectors], with_uv=True)
        group = head.vertex_groups.new(name='Growth area')
        group.add(list(range(top_count)), 1., 'REPLACE')
        head.vertex_groups.new(name='Empty area')
        config = GroomConfig(front_axis='NEG_Y', auto_budget=False, strand_count=750, points_per_strand=16,
                             gn_children=1, hide_source_mesh=False, thread_count=2)
        bpy.context.view_layer.update()
        return source, head, open_head, scalp, group.name, top_count, config

    def test_penetrating_forehead_preserves_shell_coverage_and_pins(self):
        from dataclasses import replace
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
        from test_facial_groom import evaluated_cubic

        source, head, *_, config = self._explicit_native_fixture()
        config = replace(config, strand_count=1500, points_per_strand=24)
        skin = BVHTree.FromObject(head, bpy.context.evaluated_depsgraph_get())
        center, radii = np.array([0., 0., .15]), np.array([.097, .086, .106])
        axis = np.array([0., -.53, .85])
        axis /= np.linalg.norm(axis)

        def directions(points):
            delta = (points - center) / radii
            return delta / np.linalg.norm(delta, axis=1, keepdims=True)

        def inside(point):
            hit, normal, _, _ = skin.find_nearest(point)
            return (Vector(point) - hit).dot(normal) < -1.e-6

        # Dent only the outer half of the closed, lined shell. Leave the
        # inward-facing lining in place even where it already intersects skin.
        mesh = source.data
        vertices = abi._read(mesh.vertices, 'co', 3, np.float32)
        shell = vertices[:len(vertices) // 2]
        direction = directions(shell)
        t = np.clip((direction @ axis - .54) / .24, 0., 1.)[:, None]
        shell += (center + direction * (radii - .012) - shell) * (t * t * (3. - 2. * t))
        self.assertGreater(sum(map(inside, shell)), len(shell) // 3)
        mesh.vertices.foreach_set('co', vertices.ravel())
        mesh.update()
        bpy.context.view_layer.update()
        mesh.calc_loop_triangles()

        with abi.solve(bpy.context, source, head, config) as out:
            n, guides = out.curve_count, out.stats.guide_curve_count
            stats = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
            self.assertEqual(stats['tail_ties'], 0)
            self.assertTrue(stats['explicit_head_closed'])
            self.assertEqual(out.stats.input_triangle_count, len(mesh.loop_triangles))
            self.assertEqual(out.stats.degenerate_triangle_count, 0)
            self.assertEqual(n - guides, config.strand_count)
            self.assertGreater(guides, 0)
            self.assertGreater(stats['surface_trace_count'], 0)
            xyz = abi._view(out.points.positions_xyz, out.point_count, 3)
            offsets = abi._view(out.curves.offsets, n + 1).ravel()
            joins = abi._view(out.curves.scalp_gather_end, n).ravel()
            counts = np.diff(offsets)
            self.assertGreaterEqual(counts.min(), 4)
            self.assertTrue(np.isfinite(xyz).all())
            self.assertTrue(np.all((joins > 0) & (joins < counts)))
            # Budget refill elsewhere can hide a bald patch. Count distinct
            # render fibers emerging in the fully indented cap, not their roots.
            entry = directions(xyz[(offsets[:-1] + joins)[guides:]])
            self.assertGreater(np.mean(entry @ axis > .78), .10)

            scalp = out.scalp
            faces = abi._view(out.curves.root_triangle, n).ravel()
            bary = abi._view(out.curves.root_barycentric, n, 3)
            self.assertTrue(np.all((faces >= 0) & (faces < scalp.triangle_count)))
            self.assertTrue(np.all(bary >= -1.e-6))
            np.testing.assert_allclose(bary.sum(axis=1), 1., atol=1.e-6)
            triangles = abi._view(scalp.triangle_indices, scalp.triangle_count, 3)
            bed = abi._view(scalp.positions_xyz, scalp.vertex_count, 3)
            pins = np.einsum('ij,ijk->ik', bary, bed[triangles[faces]])
            np.testing.assert_allclose(xyz[offsets[:-1]], pins, atol=1.e-6)

            # A single inside sample on the endpoint-clamped cubic counts
            # against the entire curve (guides and fibers alike).
            penetrating = 0
            for count in np.unique(counts):
                starts = offsets[:-1][counts == count]
                controls = xyz[starts[:, None] + np.arange(count)]
                curves = evaluated_cubic(controls, samples=4 * (count - 3) + 1)
                penetrating += sum(any(map(inside, curve)) for curve in curves)
            self.assertLess(penetrating / n, .01)

    def test_direct_binding_native_modes(self):
        from tempfile import TemporaryDirectory
        from any_hair.core import generate_volumetric_groom
        from any_hair.core.ue_groom_export import UE_GUIDES_ONLY, export_ue_groom_alembic
        from any_hair.core.xgen_export import export_xgen_groom

        context = bpy.context
        source, head, open_head, scalp, group, top_count, config = self._explicit_native_fixture()
        for collision, mode in ((head, 'closed'), (open_head, 'open_surface')):
            with self.subTest(head=mode):
                result = generate_volumetric_groom(context, source, collision, config)
                self.assertEqual(result.stats['head_barrier_mode'], mode)
                self.assertEqual(result.stats['scalp_mode'], 'auto')
                proxy = context.scene.objects[result.scalp_object_name]
                self.assertTrue(proxy.get('is_groom_scalp') and proxy.hide_viewport)
                self.assertEqual(proxy['any_hair_fitted_head'], collision)

        def object_state(obj):
            return (obj.name, obj.data, obj.hide_viewport, obj.hide_render, obj.add_rest_position_attribute,
                    tuple(obj.modifiers), tuple(obj.data.materials), tuple(obj.keys()))

        reflected = scalp.copy()
        reflected.name = 'Reflected Scalp'
        reflected.scale.x = -1.
        context.scene.collection.objects.link(reflected)
        context.view_layer.update()
        authored = (head, open_head, scalp, reflected)
        states = [object_state(o) for o in authored]
        for collision, surface, mode in ((None, scalp, 'explicit_object'), (None, reflected, 'explicit_object'),
                                         (head, scalp, 'explicit_object'), (head, head, 'explicit_subset')):
            with self.subTest(head=collision and collision.name, scalp=surface.name):
                kwargs = dict(scalp_vertex_group=group) if mode == 'explicit_subset' else dict(scalp_obj=surface)
                result = generate_volumetric_groom(context, source, collision, config, **kwargs)
                context.view_layer.update()
                self.assertEqual(result.stats['tail_ties'], 0)
                self.assertEqual(result.stats['scalp_mode'], mode)
                self.assertEqual(result.stats['head_barrier_mode'], 'closed' if collision else 'none')
                self.assertGreater(result.stats['explicit_scalp_surviving_pins'], 0)
                if collision:
                    self.assertGreater(result.stats['explicit_scalp_head_contact_launches'], 0)
                self.assertFalse(any(o.get('is_groom_scalp') for o in context.scene.objects))
                allowed = np.arange(len(surface.data.vertices)) < top_count if mode == 'explicit_subset' else None
                groom = context.scene.objects[result.groom_object_name]
                for obj in (groom, context.scene.objects[result.stats['guide_object_name']]):
                    self._check_direct_pins(obj, surface, allowed)
                if collision:
                    self._check_contact_clearance(groom, head, result.stats['groom_mm_world'])
                if mode == 'explicit_subset':
                    points, _ = _geometry(groom.data)
                    growth_floor = min(vertex.co.z for vertex in head.data.vertices[:top_count])
                    self.assertTrue(np.any(points[:, 2] < growth_floor - .003))
                    with TemporaryDirectory() as tmp:
                        folder = Path(tmp)
                        maya = export_xgen_groom(context, groom, folder / 'head.abc', export_maya_script=False)
                        self.assertEqual(maya.scalp_face_count, len(head.data.polygons))
                        self.assertTrue(maya.scalp_path.is_file())
                        export_ue_groom_alembic(folder / 'head_ue.abc', groom, profile=UE_GUIDES_ONLY, context=context)
                    for invalid, message in (('Missing area', 'no vertex group'), ('Empty area', 'selects no')):
                        with self.assertRaisesRegex(ValueError, message):
                            generate_volumetric_groom(context, source, head, config, scalp_vertex_group=invalid)
                        self.assertEqual(context.scene.objects.get(groom.name), groom)
        self.assertEqual(states, [object_state(o) for o in authored])

    def test_explicit_subset_density_refines_exterior_chords(self):
        from dataclasses import replace

        source, head, _, _, group, _, config = self._explicit_native_fixture()
        pitch, surviving = [], []
        for samples in (12, 28):
            options = replace(config, strand_count=1200, points_per_strand=samples, parting_mode='CENTER')
            with abi.solve(bpy.context, source, head, options, scalp_vertex_group=group) as out:
                n, guides = out.curve_count, out.stats.guide_curve_count
                stats = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
                surviving.append(n - guides)
                self.assertEqual(n - guides + stats['rejected_render_curves'], options.strand_count)
                self.assertGreater(n - guides, .99 * options.strand_count)
                offsets = abi._view(out.curves.offsets, n + 1).ravel()
                joins = abi._view(out.curves.scalp_gather_end, n).ravel()
                xyz = abi._view(out.points.positions_xyz, out.point_count, 3)
                self.assertTrue(np.all((joins > 0) & (joins < np.diff(offsets) - 1)))
                # Count only shaft segments, excluding pins, gathers, guides
                # and the artificial edge between consecutive packed curves.
                rows = np.repeat(np.arange(n), np.diff(offsets) - 1)
                left = np.arange(len(rows)) + rows
                shaft = left[(rows >= guides) & (left >= offsets[rows] + joins[rows])]
                lengths = np.linalg.norm(xyz[shaft + 1] - xyz[shaft], axis=1)
                self.assertTrue(np.isfinite(lengths).all())
                pitch.append(np.percentile(lengths, 90))
        self.assertGreaterEqual(surviving[1], surviving[0])
        self.assertLess(pitch[1], .95 * pitch[0], pitch)

    def test_explicit_bust_keeps_hanging_hair_off_the_neck(self):
        from dataclasses import replace
        from mathutils.bvhtree import BVHTree

        source, head, *_, config = self._explicit_native_fixture(hanging=True)
        config = replace(config, strand_count=3500, points_per_strand=24)
        neck_top = .15 + .106 * np.cos(18 * np.pi / 22)
        deps = bpy.context.evaluated_depsgraph_get()
        skin, hair = (BVHTree.FromObject(obj, deps) for obj in (head, source))
        # The full chart is also the collision sheet; no head proxy or mask.
        with abi.solve(bpy.context, source, None, config, scalp_obj=head) as out:
            xyz = abi._view(out.points.positions_xyz, out.point_count, 3)
            offsets = abi._view(out.curves.offsets, out.curve_count + 1).ravel()
            joins = abi._view(out.curves.scalp_gather_end, out.curve_count).ravel()
            roots, tips = xyz[offsets[:-1]], xyz[offsets[1:] - 1]
            self.assertTrue(np.all((joins > 0) & (joins < np.diff(offsets))))
            # Test every guide and follower, not just the visible rendering layer.
            self.assertFalse(np.any(roots[:, 2] < neck_top - 1.e-6), roots[:, 2].min())
            delta = xyz[offsets[:-1] + joins] - roots
            horizontal = np.linalg.norm(delta[:, :2], axis=1)
            suspect = (roots[:, 2] < .125) & (horizontal > .012) & (np.abs(delta[:, 2]) < horizontal)
            for row in np.flatnonzero(suspect):
                start = offsets[row]
                prefix = xyz[start:start + joins[row] + 1]
                for a, b in zip(prefix, prefix[1:]):
                    # Long tangential runs along real skin or hair are valid.
                    for p in np.linspace(a, b, 2 + int(np.linalg.norm(b - a) / .001)):
                        gap = min(tree.find_nearest(tuple(p))[3] for tree in (skin, hair))
                        self.assertLessEqual(gap, .006, (row, roots[row], p, gap))

            render = slice(out.stats.guide_curve_count, None)
            hanging = (tips[render, 2] < -.015) & (tips[render, 1] > .075) & (np.abs(tips[render, 0]) < .040)
            self.assertTrue(hanging.any(), 'Lost the detached lower lock instead of rooting it upstream')

    def _check_contact_clearance(self, groom, head, mm):
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree

        mesh = head.data
        mesh.calc_loop_triangles()
        verts = abi._read(mesh.vertices, 'co', 3, np.float32)
        triangles = abi._read(mesh.loop_triangles, 'vertices', 3, np.int32)
        tree = BVHTree.FromPolygons(verts, triangles, all_triangles=True)
        points, offsets = _geometry(groom.data)
        radius = _column(groom.data, 'radius', 'POINT', np.float32)
        for i in np.linspace(0, len(offsets) - 2, min(20, len(offsets) - 1), dtype=int):
            lo, hi = offsets[i:i+2]
            control = np.column_stack((points[lo:hi], radius[lo:hi])).astype(np.float64)
            n = len(control)
            gauge = control[0, 3] + .055 * mm
            root = Vector(control[0, :3])
            local = {face for _, _, face, _ in tree.find_nearest_range(root, 5. * gauge + .1 * mm)}
            # Sample the endpoint-clamped cubic. Interior controls need not sit
            # on the strand and cannot be used to assert swept clearance.
            knots = np.clip(np.arange(n + 4) - 3, 0, n - 3)
            for t in np.linspace(0., n - 3., 7 * (n - 3) + 1):
                span = min(n - 1, 3 + int(t))
                values = control[span-3:span+1].copy()
                for step in range(1, 4):
                    for j in range(3, step - 1, -1):
                        k = span - 3 + j
                        w = (t - knots[k]) / (knots[k + 4 - step] - knots[k])
                        values[j] = (1. - w) * values[j-1] + w * values[j]
                pos = Vector(values[3, :3])
                extent = values[3, 3] + .055 * mm
                hit, normal, _, _ = tree.find_nearest(pos)
                self.assertGreaterEqual((pos - hit).dot(normal), -.06 * mm)
                for _, _, face, dist in tree.find_nearest_range(pos, extent):
                    if face in local and (pos - root).length <= 4. * gauge:
                        continue
                    self.assertGreaterEqual(dist, extent - .085 * mm)

    def test_visibility_finish_helper_and_xgen_operator(self):
        from contextlib import nullcontext
        from unittest.mock import patch
        import any_hair
        from any_hair.core import (
            GroomConfig,
            generate_volumetric_groom,
            get_finish_modifier_input,
            set_finish_modifier_input,
        )
        from any_hair.core.xgen_export import XGEN_GUIDES, XGEN_INTERACTIVE
        import tempfile

        bpy.ops.wm.read_factory_settings(use_empty=True)
        if not hasattr(bpy.types.Scene, 'any_hair'):
            any_hair.register()
        out, keep = abi.MtgOutputGroom(curve_count=2, point_count=8), []
        out.scalp_binding = None

        def buffer(owner, field, ptr_type, values):
            array = (ptr_type._type_ * len(values))(*values)
            keep.append(array)
            setattr(owner, field, C.cast(array, ptr_type))

        for field, ty in abi.MtgCurveBuffers._fields_:
            values = dict(offsets=[0, 4, 8], root_uv=[0, 0, -1, -1], root_triangle=[0, -1],
                          root_barycentric=[1, 0, 0, 0, 0, 0], groom_guide=[1, 0],
                          parent_lock_id=[-1, 0], parent_u=[-1, .5], scalp_gather_end=[2, 2]).get(field, [0, 0])
            buffer(out.curves, field, ty, values)
        for field, ty in abi.MtgPointBuffers._fields_:
            width = 4 if field.endswith('rgba') else (3 if field.endswith('xyz') else 1)
            values = dict(positions_xyz=[0, 0, 0, .5, 0, 0, 1, 0, 0, 2, 0, 0, 1, .1, 0, 1.25, .1, 0, 1.5, .1, 0, 2, .1, 0],
                          radius=[.01] * 8, surf_normal_xyz=[0, 0, 1] * 8,
                          source_color_rgba=[.8, .6, .4, 1] * 8, xpbd_bind_u=[0, .25, .5, 1] * 2,
                          parent_point_u=[-1, -1, -1, -1, .5, .625, .75, 1]).get(field, [0.] * (8 * width))
            buffer(out.points, field, ty, values)
        out.scalp.vertex_count, out.scalp.triangle_count = 3, 1
        buffer(out.scalp, 'positions_xyz', abi.PF, [0, 0, 0, 1, 0, 0, 0, 1, 0])
        buffer(out.scalp, 'triangle_indices', abi.PI, [0, 1, 2])
        buffer(out.scalp, 'vertex_uv', abi.PF, [0, 0, 1, 0, 0, 1])
        stats_json = b'{"cranial_center_world":[0.0,0.0,0.0],"skull_radius_world":1.0}'
        buffer(out, 'stats_json', C.POINTER(C.c_char), stats_json + b'\x00')
        out.stats_json_byte_count = len(stats_json)
        out.stats.guide_curve_count = out.stats.render_curve_count = out.stats.macro_lock_count = 1
        out.frame.front_axis, out.frame.world_units_per_canonical_unit = 1, 1.

        bpy.ops.mesh.primitive_cube_add(location=(0, 0, 0))
        source = bpy.context.object
        bpy.ops.mesh.primitive_ico_sphere_add(location=(0, 0, 0))
        head = bpy.context.object
        head.hide_render = False
        source.hide_render = False

        with patch.object(abi, 'solve', return_value=nullcontext(out)):
            result = generate_volumetric_groom(
                bpy.context,
                source,
                head,
                GroomConfig(gn_children=2, hide_source_mesh=False),
            )
        groom = bpy.data.objects[result.groom_object_name]
        scalp = bpy.data.objects[result.scalp_object_name]
        # Caller-owned head stays visible; source respects hide_source_mesh=False; matte cap hides behind real head.
        self.assertFalse(head.hide_render)
        self.assertFalse(source.hide_render)
        self.assertTrue(scalp.hide_render)
        self.assertEqual(get_finish_modifier_input(groom, 'Children'), 2)

        # Setting Children=5 through helper updates live evaluation AND persists across save/reopen.
        applied = set_finish_modifier_input(groom, 'Children', 5, context=bpy.context)
        self.assertEqual(applied, 5)
        self.assertEqual(get_finish_modifier_input(groom, 'Children'), 5)
        evaluated = groom.evaluated_get(bpy.context.evaluated_depsgraph_get())
        self.assertEqual(len(evaluated.data.curves), 5)

        with tempfile.TemporaryDirectory() as tmpd:
            blend_path = Path(tmpd) / 'finish_persist.blend'
            bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
            bpy.ops.wm.open_mainfile(filepath=str(blend_path))
            reopened = bpy.data.objects[result.groom_object_name]
            self.assertEqual(get_finish_modifier_input(reopened, 'Children'), 5)
            reopened_eval = reopened.evaluated_get(bpy.context.evaluated_depsgraph_get())
            self.assertEqual(len(reopened_eval.data.curves), 5)

            # Exercise Maya XGen export operator for both profiles.
            bpy.context.view_layer.objects.active = reopened
            guides_abc = Path(tmpd) / 'test_guides.abc'
            self.assertEqual(
                bpy.ops.any_hair.export_xgen(
                    filepath=str(guides_abc),
                    profile=XGEN_GUIDES,
                    export_scalp=True,
                    export_maya_script=True,
                ),
                {'FINISHED'},
            )
            self.assertTrue(guides_abc.is_file())
            self.assertTrue((Path(tmpd) / 'test_guides_scalp.abc').is_file())
            self.assertTrue((Path(tmpd) / 'test_guides_maya_xgen.py').is_file())

            igs_abc = Path(tmpd) / 'test_igs.abc'
            self.assertEqual(
                bpy.ops.any_hair.export_xgen(
                    filepath=str(igs_abc),
                    profile=XGEN_INTERACTIVE,
                    export_scalp=True,
                    export_maya_script=True,
                    evaluate_modifiers=True,
                ),
                {'FINISHED'},
            )
            self.assertTrue(igs_abc.is_file())
            self.assertTrue((Path(tmpd) / 'test_igs_scalp.abc').is_file())
            self.assertTrue((Path(tmpd) / 'test_igs_maya_xgen.py').is_file())

    def _assert_rooted(self, obj, scalp):
        data = obj.data
        self.assertIs(data.surface, scalp)
        xyz, offsets = _geometry(data)
        starts = offsets[:-1]
        edges = offsets[1:-1] - 1
        segments = np.diff(xyz, axis=0)
        length = np.linalg.norm(segments, axis=1)
        consecutive = np.ones(len(segments), dtype=bool)
        consecutive[edges] = False
        self.assertTrue(np.all(length[consecutive] > 0.))
        segments /= np.maximum(length[:, None], 1e-15)
        turn = np.sum(segments[1:] * segments[:-1], axis=1)
        radius = _column(data, 'radius', 'POINT', np.float32)
        visible = radius > 0
        edge = consecutive & visible[:-1] & visible[1:]
        visible_turn = turn[edge[1:] & edge[:-1]]
        too_sharp = visible_turn < np.cos(np.deg2rad(42.1))
        if np.any(too_sharp):
            peak = np.rad2deg(np.arccos(np.clip(visible_turn.min(), -1., 1.)))
            self.fail(f'{obj.name} has {np.count_nonzero(too_sharp)} visible joints above 42.1 degrees (peak {peak:.2f})')
        self.assertTrue(np.all(_column(data, 'parent_lock_id', 'CURVE', np.int32) == -1))
        self.assertTrue(np.all(_column(data, 'parent_point_u', 'POINT', np.float32) == -1))
        face_ids = _column(data, 'xpbd_root_triangle', 'CURVE', np.int32)
        face = abi._read(scalp.data.polygons, 'vertices', 3, np.int32)
        self.assertTrue(np.all((face_ids >= 0) & (face_ids < len(face))))
        points = abi._read(scalp.data.vertices, 'co', 3, np.float32)
        bary = abi._read(data.attributes['xpbd_root_barycentric'].data, 'vector', 3, np.float32)
        np.testing.assert_allclose(bary.sum(axis=1), 1., atol=1e-6)
        self.assertTrue(np.all(bary >= 0.))
        np.testing.assert_allclose(xyz[starts], np.einsum('ij,ijk->ik', bary, points[face[face_ids]]), atol=1e-6)
        uv = abi._read(scalp.data.uv_layers[data.surface_uv_map].uv, 'vector', 2, np.float32).reshape(-1,3,2)
        root_uv = abi._read(data.attributes['groom_root_uv'].data, 'vector', 2, np.float32)
        np.testing.assert_allclose(root_uv, np.einsum('ij,ijk->ik', bary, uv[face_ids]), atol=1e-6)

    def _assert_exterior_sampling(self, xyz, offsets, joins, mm):
        counts = np.diff(offsets)
        curve = np.repeat(np.arange(len(counts)), counts)
        local = np.arange(len(xyz)) - offsets[curve]
        delta = np.diff(xyz, axis=0)
        span = np.linalg.norm(delta, axis=1) / mm
        contiguous = curve[:-1] == curve[1:]
        exterior = contiguous & (local[:-1] >= joins[curve[:-1]])
        # Measure actual chords on the emitted polyline in groom millimeters.
        self.assertTrue(np.any(exterior))
        self.assertGreaterEqual(float(span[exterior].min()), 1.995, 'Stacked micro-bevel controls')
        self.assertLessEqual(float(span[exterior].max()), 26.005, 'Oversized exterior chord')
        tangents = delta / np.maximum(np.linalg.norm(delta, axis=1)[:, None], 1e-20)
        cosine = np.einsum('ij,ij->i', tangents[:-1], tangents[1:])
        turns = np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))
        joint = contiguous[:-1] & contiguous[1:]
        local_joint = local[1:-1]
        start = np.maximum(1, joins[curve[1:-1]] - 1)
        exterior_joint = joint & (local_joint >= start)
        mean_span = .5 * (span[:-1] + span[1:])
        kappa = turns / np.maximum(mean_span, .05)
        distal = local_joint >= .78 * (counts[curve[1:-1]] - 1)
        limit = np.where(distal, 8., 5.2)
        violations = exterior_joint & (kappa > limit) & (turns > 8.)
        # Allow the live gate's small outlier budget over curves, not vertices.
        self.assertLess(len(np.unique(curve[1:-1][violations])) / len(counts), .025,
                        'Curvature spikes at the handoff or on the shaft')

    def _fixture(self, env, default, sample, interval):
        from any_hair.core import GroomConfig, generate_volumetric_groom
        path = resolve_fixture(env, default, sample)
        self.assertTrue(path.is_file(), f'Set {env} to a real GLB fixture; missing {path}')
        bpy.ops.import_scene.gltf(filepath=str(path))
        scene = bpy.context.scene
        meshes = [o for o in scene.objects if o.type == 'MESH']
        self.assertEqual(len(meshes), 1, 'Fixture must contain one hair mesh')
        source = meshes[0]
        start = time.perf_counter()
        result = generate_volumetric_groom(bpy.context, source, None, GroomConfig(gn_children=1))
        wall = time.perf_counter() - start
        tri = result.stats['input_triangle_count']
        self.assertTrue(interval[0] <= tri <= interval[1], tri)
        groom = scene.objects[result.groom_object_name]
        guides = scene.objects[result.stats['guide_object_name']]
        scalp = scene.objects[result.scalp_object_name]
        self.assertEqual([o for o in scene.objects if o.type == 'MESH' and not o.hide_render], [scalp])
        self.assertTrue(scalp.hide_viewport and guides.hide_viewport and guides.hide_render)
        self.assertEqual((groom.type, guides.type), ('CURVES', 'CURVES'))
        self.assertFalse(groom.hide_render)
        self.assertGreater(result.curve_count, 0)
        self.assertGreater(result.stats['surface_trace_count'], 500)
        self.assertGreater(result.stats['coverage_refill_count'], 0)
        self.assertGreater(len(guides.data.curves), 0)
        self.assertEqual(len(groom.data.curves), result.stats['render_curve_count'])
        self.assertEqual(len(guides.data.curves), result.stats['guide_curve_count'])
        self.assertEqual(result.stats['macro_lock_count'], len(np.unique(_column(guides.data, 'lock_id', 'CURVE', np.int32))))
        self.assertLessEqual(result.stats['macro_lock_count'], 768)
        np.testing.assert_array_equal(_column(groom.data,'lock_id','CURVE',np.int32), _column(guides.data,
            'lock_id','CURVE',np.int32)[_column(groom.data,'guide_curve_index','CURVE',np.int32)])
        xyz, offsets = _geometry(groom.data)
        joins = _column(groom.data, 'scalp_gather_end', 'CURVE', np.int32)
        self._assert_exterior_sampling(xyz, offsets, joins, result.stats['groom_mm_world'])
        evaluated = groom.evaluated_get(bpy.context.evaluated_depsgraph_get())
        for data in (groom.data, guides.data, evaluated.data):
            radius = _column(data, 'radius', 'POINT', np.float32)
            self.assertTrue(np.all(np.isfinite(radius) & (radius >= 0)))
            if 'groom_core' in data.attributes:
                np.testing.assert_equal(radius == 0, _column(data, 'groom_core', 'POINT', np.bool_))
            else:
                self.assertTrue(np.all(radius > 0))
        for obj in (groom, guides):
            self._assert_rooted(obj, scalp)
            data = obj.data
            self.assertNotIn('groom_id', data.attributes)
            xyz = abi._read(data.position_data, 'vector', 3, np.float32)
            self.assertTrue(np.isfinite(xyz).all())
            for name in ('surf_normal','cav_eligible','cav_3q','inner_ao','volume_depth','source_color','parent_point_u','xpbd_bind_u'):
                attr = data.attributes[name]
                self.assertEqual(attr.domain, 'POINT')
                kind = attr.data_type
                k, field = {'FLOAT_VECTOR': (3,'vector'), 'FLOAT_COLOR': (4,'color'), 'FLOAT': (1,'value')}[kind]
                values = abi._read(attr.data, field, k, np.float32)
                self.assertTrue(np.isfinite(values).all(), name)
                if name in {'cav_eligible','cav_3q','volume_depth','inner_ao','xpbd_bind_u'}:
                    self.assertTrue((values.min() >= 0) and (values.max() <= 1), name)
                if name == 'xpbd_bind_u':
                    _, off_u = _geometry(data)
                    u1 = values.ravel()
                    joins = _column(data, 'scalp_gather_end', 'CURVE', np.int32)
                    self.assertLessEqual(int(joins.max()), 8)
                    if 'groom_core' in data.attributes:
                        core = _column(data, 'groom_core', 'POINT', np.bool_)
                        sizes = np.diff(off_u)
                        idx = np.arange(len(core)) - np.repeat(off_u[:-1], sizes)
                        self.assertTrue(np.all(idx[core] < np.repeat(joins, sizes)[core]))
                        self.assertTrue(np.all(_column(data, 'xpbd_surface_hold', 'POINT', np.float32)[core] == 1))
                    delta = np.diff(u1)
                    delta[off_u[1:-1] - 1] = 1
                    self.assertTrue(np.all(delta > 0.0))
                    self.assertTrue(np.all(u1[off_u[:-1]] == 0.0))
                    self.assertTrue(np.all(u1[off_u[1:] - 1] == 1.0))
                if name == 'source_color':
                    np.testing.assert_allclose(values[:,3], 1)
            for name in ('parent_lock_id','parent_u','lock_id','groom_guide','density_key'):
                self.assertEqual(data.attributes[name].domain, 'CURVE')
        self.assertLessEqual(max(c.points_length for c in groom.data.curves), 56)
        self.assertLessEqual(len(groom.data.points), 2_400_000)
        self.assertNotIn('xpbd_tie_index', groom.data.attributes)  # Authored when dynamics is attached.
        # Binding validates every detail's lock identity, root station and monotonicity.
        adapter = bind_blender(groom, guides)
        rest = macro_guides(guides.data)
        np.testing.assert_allclose(adapter.deform(rest), abi._read(groom.data.position_data, 'vector', 3, np.float32), atol=2e-5)
        print(json.dumps(dict(fixture=path.name, triangles=tri, curves=result.curve_count,
            native_ms=result.stats['elapsed_ms'], end_to_end_ms=1000*wall, visible_meshes_in_render=1)), flush=True)
        return source, groom['detected_front_axis'], result.stats['skull_radius_world']

    def test_hollow_crown_has_two_scalp_banks(self):
        from mathutils.bvhtree import BVHTree
        from any_hair.core import GroomConfig

        # Wound, connected shell with an inner ceiling 49 mm below an
        # oblique groove. The crown is the same on both sides of the lining.
        rings, sectors = 40, 128
        verts, faces = [], []
        for inner in (False, True):
            offset = len(verts)
            verts.append((0., 0., .282 - (.049 if inner else .0016)))
            for ring in range(1, rings + 1):
                theta = 1.60 * ring / rings
                phi = np.linspace(0, 2*np.pi, sectors, endpoint=False)
                x = .116 * np.sin(theta) * np.cos(phi)
                y = .101 * np.sin(theta) * np.sin(phi)
                z = .15 + .132 * np.cos(theta) - .0065 * np.exp(-((y - .004 - .04*x) / .0034)**2)
                if inner:
                    x, y, z = .92*x, .92*y, z - .049
                verts.extend(zip(x, y, z))
            def v(ring, k):
                return offset + (1 + (ring - 1) * sectors + k % sectors if ring else 0)
            for ring in range(1, rings + 1):
                for k in range(sectors):
                    a, b, c, d = v(ring - 1, k), v(ring, k), v(ring, k + 1), v(ring - 1, k + 1)
                    for face in ((a, b, c), (a, c, d)) if ring > 1 else ((a, b, c),):
                        faces.append(face[::-1] if inner else face)
        count = 1 + rings * sectors
        for k in range(sectors):
            a = count - sectors + k
            b = count - sectors + (k + 1) % sectors
            faces.extend(((b, a, a + count), (b, a + count, b + count)))
        source_mesh = bpy.data.meshes.new('Hollow grooved crown')
        source_mesh.from_pydata(verts, [], faces)
        source = bpy.data.objects.new(source_mesh.name, source_mesh)
        bpy.context.scene.collection.objects.link(source)
        bpy.context.view_layer.update()
        config = GroomConfig(front_axis='POS_X', auto_budget=False, strand_count=6500, points_per_strand=24)
        with abi.solve(bpy.context, source, None, config) as out:
            vertices = abi._view(out.scalp.positions_xyz, out.scalp.vertex_count, 3)
            triangles = abi._view(out.scalp.triangle_indices, out.scalp.triangle_count, 3)
            skin = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
            gaps = []
            for x in np.linspace(-.022, .022, 11):
                above = (x, .004 + .04*x, .4)
                hit = skin.ray_cast(above, (0, 0, -1))[0]
                self.assertIsNotNone(hit, (above, vertices.min(axis=0), vertices.max(axis=0)))
                outer = source.ray_cast(above, (0, 0, -1))[1]
                gaps.append((outer.z - hit.z) * 1000.)
            self.assertTrue(all(8.0 < gap < 14.0 for gap in gaps), gaps)
            info = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
            part = np.asarray(info['crown_parting_world'])
            self.assertLess(np.median(abs(part[:, 1] - (.004 + .04 * part[:, 0]))), .002)
            offsets = abi._view(out.curves.offsets, out.curve_count + 1).ravel()
            positions = abi._view(out.points.positions_xyz, out.point_count, 3)
            starts = offsets[out.stats.guide_curve_count:-1]
            roots = positions[starts]
            distance = roots[:, 1] - np.interp(roots[:, 0], part[:, 0], part[:, 1])
            band = (abs(roots[:, 0]) < .022) & (roots[:, 2] > .255)
            self.assertGreater(np.count_nonzero(band & (distance > .0007) & (distance < .007)), 25)
            self.assertGreater(np.count_nonzero(band & (distance < -.0007) & (distance > -.007)), 25)
            floor = band & (abs(distance) < .0007)
            self.assertGreaterEqual(np.count_nonzero(floor), 2, "A follicle exclusion strip creates a bald trench")
            self.assertGreater(np.ptp(roots[floor, 0]), .010, "Valley roots should span the part, not one patch")

    def _assert_follower_radius_envelope(self, out, config, stats):
        # Check every native shaft control, not GN-scaled radii or just the
        # attenuated roots. The upper draw in synthesize_clumps is .84 + .31.
        first = out.stats.guide_curve_count
        self.assertLess(first, out.curve_count)
        offsets = abi._view(out.curves.offsets, out.curve_count + 1).ravel()[first:]
        layers = abi._view(out.curves.volume_layer, out.curve_count).ravel()[first:]
        radii = abi._view(out.points.radius, out.point_count).ravel()[offsets[0]:offsets[-1]]
        self.assertTrue(np.all(np.isfinite(radii) & (radii > 0)))
        peaks = np.maximum.reduceat(radii, offsets[:-1] - offsets[0]) / stats['groom_mm_world']
        halo_factor = np.where(layers == 3, .86, 1.)  # MTG_LAYER_HALO
        limits = config.root_radius_mm * (.84 + .31) * halo_factor
        worst = int(np.argmax(peaks / limits))
        self.assertLessEqual(peaks[worst], limits[worst] * (1. + 1e-5),
                             f'Follower {first + worst}, layer {layers[worst]} exceeds its unbound gauge (mm)')

    def test_p2_50k(self):
        from any_hair.core import GroomConfig

        source, front_axis, fitted_radius = self._fixture(
            'MTG_P2_GLB', 'D:/Staging/mesh-to-groom/TestSet-12/work/ex07/model.glb', 'p2_ex07.glb', (40000, 70000))
        config = GroomConfig(front_axis=front_axis, auto_budget=False, strand_count=3072, points_per_strand=16)

        def measure(target_radius):
            source.scale = original_scale * (target_radius / fitted_radius)
            bpy.context.view_layer.update()
            with abi.solve(bpy.context, source, None, config) as out:
                info = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
                self._assert_follower_radius_envelope(out, config, info)
                offsets = abi._view(out.curves.offsets, out.curve_count + 1)
                starts = offsets[out.stats.guide_curve_count:-1]
                radii = abi._view(out.points.radius, out.point_count)[starts]
                return info, float(np.median(radii))

        original_scale = source.scale.copy()
        try:
            metric, metric_radius = measure(.095)
            normalized, normalized_radius = measure(.4275)
        finally:
            source.scale = original_scale
        self.assertAlmostEqual(metric['groom_mm_world'], .001, places=7)
        self.assertAlmostEqual(normalized['groom_mm_world'], normalized['skull_radius_world'] / 95, places=7)
        self.assertAlmostEqual(normalized_radius / metric_radius, 4.5, delta=.22)

    def _p2_braid_source(self):
        path = Path(os.environ.get('MTG_P2_BRAID_GLB',
            'D:/Staging/mesh-to-groom/tripo-smart-uv-eval/ex08/tripo-out/uv-3-aaa0da32/model.glb'))
        if 'MTG_P2_BRAID_GLB' not in os.environ and not path.is_file():
            self.skipTest('Set MTG_P2_BRAID_GLB to the external twin-braid fixture; p2_ex08.glb is a different hairstyle')
        self.assertTrue(path.is_file(), f'Set MTG_P2_BRAID_GLB to the ex08 P2 fixture: {path}')
        bpy.ops.import_scene.gltf(filepath=str(path))
        source, = [o for o in bpy.context.scene.objects if o.type == 'MESH']
        return source

    def test_rooted_and_grafted_follower_radius_envelope(self):
        from any_hair.core import GroomConfig

        # Obstructed plait mounts exercise the distal donor fallback. A
        # non-default gauge also catches a hard-coded nominal-radius clamp.
        source = self._p2_braid_source()
        config = GroomConfig(front_axis='POS_X', auto_budget=False, strand_count=17000,
                             points_per_strand=24, root_radius_mm=.071, tip_radius_mm=.018)
        with abi.solve(bpy.context, source, None, config) as out:
            stats = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
            self._assert_follower_radius_envelope(out, config, stats)

    def test_p2_both_braids_survive_rooting(self):
        from any_hair.core import GroomConfig

        source = self._p2_braid_source()
        config = GroomConfig(front_axis='POS_X', auto_budget=False, strand_count=17000, points_per_strand=24)
        with abi.solve(bpy.context, source, None, config) as out:
            rows = slice(out.stats.guide_curve_count, out.curve_count)
            offsets = abi._view(out.curves.offsets, out.curve_count + 1).ravel()
            xyz = abi._view(out.points.positions_xyz, out.point_count, 3)
            tips = xyz[(offsets[1:] - 1)[rows]]
            canonical = (tips - np.asarray(out.frame.origin_world)) / out.frame.world_units_per_canonical_unit
            distal = canonical[:, 2] < -.46
            # The obstruction at one mount used to erase the whole braid even
            # when the total render budget and root assertions looked healthy.
            self.assertGreater(np.count_nonzero(distal & (canonical[:, 1] > .25)), 50)
            self.assertGreater(np.count_nonzero(distal & (canonical[:, 1] < -.25)), 50)
            roots = abi._view(out.curves.root_triangle, out.curve_count).ravel()[rows]
            self.assertTrue(np.all(roots >= 0))

    @staticmethod
    def _gather_metrics(out, stats):
        # Work in skull radii, on native controls before any Blender finish.
        offsets = abi._view(out.curves.offsets, out.curve_count + 1).ravel()
        xyz = abi._view(out.points.positions_xyz, out.point_count, 3)
        joins = abi._view(out.curves.scalp_gather_end, out.curve_count).ravel()
        starts, ends = offsets[:-1], offsets[1:] - 1
        counts = np.diff(offsets)
        local = np.arange(len(xyz)) - np.repeat(starts, counts)
        steps = np.diff(xyz, axis=0, append=xyz[-1:])
        steps[ends] = 0.
        lengths = np.linalg.norm(steps, axis=1)
        tangents = steps / np.maximum(lengths[:, None], 1e-12)
        cosines = np.einsum('ij,ij->i', tangents, np.roll(tangents, -1, axis=0))
        turns = np.degrees(np.arccos(np.clip(cosines, -1., 1.)))
        turns[ends] = turns[ends - 1] = 0.  # No angles between different strands.
        prefix = np.add.reduceat(np.where(local < np.repeat(joins + 2, counts), turns, 0.), starts)
        radius = stats['skull_radius_world']
        reach = np.linalg.norm(xyz - stats['cranial_center_world'], axis=1) / radius
        peak = np.maximum.reduceat(reach, starts)
        arc = np.add.reduceat(lengths, starts) / radius
        chord = np.linalg.norm(xyz[ends] - xyz[starts], axis=1) / radius
        strong = (chord < .45 * arc) & (np.add.reduceat(turns, starts) >= 230.)
        return prefix, peak, reach[ends], arc, strong

    def _assert_head_emission(self, out, stats, lock_budget):
        n, g, p = out.curve_count, out.stats.guide_curve_count, out.point_count
        self.assertIs(stats['head_invariants_valid'], True)
        self.assertTrue(0 < g < n)
        self.assertEqual(out.stats.render_curve_count, n - g)
        outcome = stats['macro_reduction']
        self.assertEqual(outcome['guides_after'], g)
        self.assertIn(outcome['status'], ('skipped', 'fallback', 'reduced'))
        self.assertTrue(outcome['reason'])
        if outcome['status'] == 'reduced':
            self.assertGreater(outcome['guides_before'], g)
            self.assertEqual(outcome['reason'], 'success')
        else:
            self.assertEqual(outcome['guides_before'], g)
            self.assertNotEqual(outcome['reason'], 'success')

        def column(name):
            return abi._view(getattr(out.curves, name), n).ravel()

        offsets = abi._view(out.curves.offsets, n + 1).ravel()
        self.assertEqual((offsets[0], offsets[-1]), (0, p))
        self.assertTrue(np.all(np.diff(offsets) > 0))
        np.testing.assert_array_equal(column('groom_guide'), np.arange(n) < g)
        donor = column('guide_curve_index')
        np.testing.assert_array_equal(donor[:g], np.arange(g))
        self.assertTrue(np.all((donor[g:] >= 0) & (donor[g:] < g)))
        locks = column('lock_id')
        self.assertTrue(0 < out.stats.macro_lock_count <= lock_budget)
        self.assertEqual(stats['macro_lock_count'], out.stats.macro_lock_count)
        np.testing.assert_array_equal(np.unique(locks), np.arange(out.stats.macro_lock_count))
        np.testing.assert_array_equal(locks, locks[donor])
        self.assertTrue(np.isfinite(abi._view(out.points.positions_xyz, p, 3)).all())
        radii = abi._view(out.points.radius, p).ravel()
        self.assertTrue(np.all(np.isfinite(radii) & (radii > 0)))
        u = abi._view(out.points.xpbd_bind_u, p).ravel()
        self.assertTrue(np.isfinite(u).all())
        np.testing.assert_array_equal(u[offsets[:-1]], 0.)
        np.testing.assert_array_equal(u[offsets[1:] - 1], 1.)
        delta = np.diff(u)
        delta[offsets[1:-1] - 1] = 1.
        self.assertTrue(np.all(delta > 0))
        components = column('source_component')
        relaxed = components != components[donor]
        if outcome['status'] == 'reduced':
            self.assertEqual(stats['inherited_domain_mismatches'], 0)
            for name in ('foreground_tier', 'updo_region', 'braid_bundle'):
                values = column(name)
                np.testing.assert_array_equal(values, values[donor])
            self.assertEqual(stats['motion_only_component_fallbacks'], np.count_nonzero(relaxed))
            joins = column('scalp_gather_end')
            gathered = joins > 0
            anchors = u[offsets[:-1] + joins]
            np.testing.assert_array_equal(anchors[gathered], anchors[donor[gathered]])
        if relaxed.any():
            clump = abi._view(out.points.clump_offset_xyz, p, 3)
            np.testing.assert_array_equal(clump[np.repeat(relaxed, np.diff(offsets))], 0.)

    def test_head_emission_with_tight_motion_lock_budget(self):
        from dataclasses import replace

        source, head, *_, config = self._explicit_native_fixture()
        for count, budget in ((8, 1), (750, 2)):
            with self.subTest(render_count=count, max_macro_locks=budget):
                options = replace(config, strand_count=count, max_macro_locks=budget)
                with abi.solve(bpy.context, source, head, options) as out:
                    stats = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
                    self._assert_head_emission(out, stats, budget)
                    self.assertEqual(out.stats.render_curve_count, count)
                    if count == 8:
                        self.assertEqual(stats['macro_reduction']['reason'], 'within_budget')
                    else:
                        self.assertGreater(out.stats.guide_curve_count, budget)

    def test_macro_budget_on_tiny_groom_is_thread_deterministic(self):
        from test_front_auto_bvh4 import MTG_FRONT_POS_X, _make_wig_mesh, _solve_raw

        mesh = _make_wig_mesh()
        lib = abi.load_library()
        options = dict(front_axis=MTG_FRONT_POS_X, strand_count=64, points_per_curve=16)
        serial = _solve_raw(lib, *mesh, thread_count=1, **options)
        parallel = _solve_raw(lib, *mesh, thread_count=4, **options)
        self.assertEqual(serial['render_curve_count'], 64)
        self.assertTrue(0 < serial['guide_curve_count'] < 32)
        self.assertLessEqual(serial['macro_lock_count'], 24)
        for field in ('macro_reduction', 'motion_only_component_fallbacks', 'inherited_domain_mismatches'):
            self.assertEqual(serial['stats'][field], parallel['stats'][field])
        for field in ('points', 'root_triangles', 'offsets'):
            np.testing.assert_array_equal(serial[field], parallel[field], err_msg=field)

    @staticmethod
    def _guide_stems(points, offsets, mm):
        """Gather dense cubic samples by actual calibrated arc, independent of the CV join."""
        from test_facial_groom import evaluated_cubic

        counts = np.diff(offsets)
        stations = np.r_[.05, np.arange(.25, 25.01, .25)]
        stems = np.empty((len(counts), len(stations), 3))
        for count in np.unique(counts):
            rows = np.flatnonzero(counts == count)
            controls = points[offsets[rows, None] + np.arange(count)].astype(float) / mm
            basis = evaluated_cubic(np.eye(count)[None], samples=64*(count-3)+1)[0]
            for row, line in zip(rows, basis @ controls):
                arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
                stems[row] = np.column_stack([np.interp(stations, arc, axis) for axis in line.T])
        return stems

    def _assert_inferred_stems(self, stems, vertices, faces, head, domains):
        from mathutils.bvhtree import BVHTree
        from mathutils.kdtree import KDTree

        # Both the chart and cubic samples are in calibrated mm. No signed
        # extension of the last triangle across the open hairline.
        sheet = BVHTree.FromPolygons(vertices, faces, all_triangles=True)
        for i, path in enumerate(stems):
            for j, p in enumerate(path):
                foot, normal, _, distance = sheet.find_nearest(p)
                if j >= 2:
                    self.assertGreater(distance, .025, (i, j, distance))
                n = np.asarray(normal, dtype=float)
                n *= np.sign(n @ (np.asarray(foot) - head))
                v = p - np.asarray(foot)
                if np.linalg.norm(v - n * (v @ n)) < .001:
                    self.assertGreaterEqual(v @ n, -.001, (i, j))
                if j and np.linalg.norm(p - path[j-1]) > 1.e-7:
                    d = p - path[j-1]
                    hit = sheet.ray_cast(path[j-1], d, np.linalg.norm(d))[2]
                    self.assertIsNone(hit, (i, j, hit))

        a, b = (p.reshape(-1, 3) for p in (stems[:, :-1], stems[:, 1:]))
        mid = .5 * (a + b)
        owner = np.repeat(np.arange(len(stems)), stems.shape[1] - 1)
        tree = KDTree(len(a))
        for i, p in enumerate(mid):
            tree.insert(p, i)
        tree.balance()
        # Half-chords contribute <= .25 mm together. No angle mask within the same interpolation group.
        for start in range(0, len(a), 4096):
            pairs = [(i, j) for i in range(start, min(start + 4096, len(a)))
                     for _, j, _ in tree.find_range(mid[i], 1.35)
                     if j < i and owner[i] != owner[j] and np.array_equal(domains[owner[i]], domains[owner[j]])]
            if pairs:
                i, j = np.asarray(pairs).T
                gaps = _segment_gaps(a[i], b[i], a[j], b[j])
                k = gaps.argmin()
                self.assertGreater(gaps[k], 1.05, (owner[i[k]], owner[j[k]], gaps[k]))

    @staticmethod
    def _macro_contacts(points, offsets):
        """Independent adaptive cubic chord audit, in world mm (not CV proximity)."""
        from mathutils.kdtree import KDTree
        from test_facial_groom import evaluated_cubic

        counts = np.diff(offsets)
        pieces, owners = [], []
        for count in np.unique(counts):
            rows = np.flatnonzero(counts == count)
            controls = points[offsets[rows, None] + np.arange(count)].astype(float) * 1000.
            # Recover exact Bezier pieces using two interior cubic evaluations.
            samples = evaluated_cubic(controls, samples=3 * (count - 3) + 1)
            a, b, c, d = (samples[:, i:i+3*(count-3):3] for i in range(4))
            u, v = (27*b - 8*a - d) / 6, (27*c - a - 8*d) / 6
            pieces.append(np.stack([a, (2*u-v)/3, (2*v-u)/3, d], axis=2).reshape(-1, 4, 3))
            owners.append(np.repeat(rows, count - 3))
        pieces, owners = np.concatenate(pieces), np.concatenate(owners)
        chords, ids = [], []
        while len(pieces):
            a, b, c, d = pieces.transpose(1, 0, 2)
            delta = (d - a) / 3
            split = ((np.linalg.norm(delta, axis=1) > 2.5) |
                     (np.linalg.norm(b - a - delta, axis=1) > .035) |
                     (np.linalg.norm(c - d + delta, axis=1) > .035))
            chords.append(pieces[~split, ::3])
            ids.append(owners[~split])
            a, b, c, d = pieces[split].transpose(1, 0, 2)
            ab, bc, cd = (a+b)/2, (b+c)/2, (c+d)/2
            left, right = (ab+bc)/2, (bc+cd)/2
            mid = (left+right)/2
            pieces = np.concatenate([np.stack([a, ab, left, mid], axis=1), np.stack([mid, right, cd, d], axis=1)])
            owners = np.tile(owners[split], 2)
        a, b = np.concatenate(chords).transpose(1, 0, 2)
        owner = np.concatenate(ids)
        size = np.linalg.norm(b-a, axis=1)
        unit = (b-a) / size[:, None]
        centers = (a+b)/2
        tree = KDTree(len(a))
        for i, p in enumerate(centers):
            tree.insert(p, i)
        tree.balance()
        # Each half-chord is at most 3.75 mm; exact finite-segment closest
        # points below distinguish a true 1.5 mm contact from a box overlap.
        def dot(x, y):
            return np.einsum('ij,ij->i', x, y)

        pairs = set()
        for start in range(0, len(a), 4096):
            near = [(i, j) for i in range(start, min(start + 4096, len(a)))
                    for _, j, _ in tree.find_range(centers[i], 9.001) if j < i and owner[i] != owner[j]]
            if not near:
                continue
            i, j = np.asarray(near).T
            cos = dot(unit[i], unit[j])
            mask = (cos <= 0.) & (cos >= np.cos(np.deg2rad(140.)))
            i, j, cos = i[mask], j[mask], cos[mask]
            delta = a[i] - a[j]
            x, y = dot(delta, unit[i]), dot(delta, unit[j])
            s = np.clip((cos*y - x) / (1 - cos*cos), 0., size[i])
            t = np.clip(y + cos*s, 0., size[j])
            s = np.clip(cos*t - x, 0., size[i])
            gap = np.linalg.norm(delta + s[:, None]*unit[i] - t[:, None]*unit[j], axis=1)
            pairs.update(tuple(sorted((owner[l], owner[r]))) for l, r in zip(i[gap <= 1.5], j[gap <= 1.5]))
        return len(pairs)

    @staticmethod
    def _macro_drive(points, offsets, split, donor):
        """All 64k actual assignments, at 25 equal-arc stations on evaluated splines."""
        from test_facial_groom import evaluated_cubic

        counts = np.diff(offsets)
        tracks = np.empty((len(counts), 25, 3), np.float32)
        for count in np.unique(counts):
            rows = np.flatnonzero(counts == count)
            basis = evaluated_cubic(np.eye(count)[None], samples=4 * (count - 3) + 1)[0]
            for start in range(0, len(rows), 1024):
                ix = rows[start:start+1024]
                p = basis @ points[offsets[ix, None] + np.arange(count)]
                lengths = np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2), axis=1)
                arc = np.column_stack([np.zeros(len(ix)), lengths / lengths[:, -1:]])
                row = np.arange(len(ix))[:, None]
                target = np.linspace(0., 1., 25)
                j = np.searchsorted((arc + 2*row).ravel(), target + 2*row) - row * arc.shape[1] - 1
                j = j.clip(0, arc.shape[1] - 2)
                t = (target - arc[row, j]) / np.maximum(arc[row, j+1] - arc[row, j], 1.e-15)
                tracks[ix] = p[row, j] + (p[row, j+1] - p[row, j]) * t[..., None]
        tangents = np.diff(tracks, axis=1)
        tangents /= np.linalg.norm(tangents, axis=2, keepdims=True)
        master = donor[split:]
        cos = np.einsum('ijk,ijk->ij', tangents[split:], tangents[master])
        degrees = np.rad2deg(np.arccos(cos.clip(-1., 1.))).mean(axis=1)
        gap = np.linalg.norm(tracks[split:] - tracks[master], axis=2).mean(axis=1) * 1000.
        return np.percentile(degrees, [50, 90]), np.percentile(gap, [50, 90])


    def _assert_tail_basins(self, source, stats, points, offsets, split, joins, components):
        """Independent geometric witnesses, in scene mm, on the native render population."""
        from mathutils.bvhtree import BVHTree
        from mathutils.kdtree import KDTree

        head = np.asarray(stats['cranial_center_world'])
        r = stats['skull_radius_world']
        norm = lambda q: np.linalg.norm(q, axis=-1)
        dot = lambda a, b: np.einsum('...i,...i->...', a, b)
        # Weld the fixture's UV seams independently of native face IDs. The
        # largest roof, two hanging islands and the two bands are distinct.
        mesh = source.data
        mesh.calc_loop_triangles()
        xyz, inverse = np.unique(abi._read(mesh.vertices, 'co', 3, np.float32), axis=0, return_inverse=True)
        faces = inverse.ravel()[abi._read(mesh.loop_triangles, 'vertices', 3, np.int32)]
        label = np.arange(len(xyz))
        while True:
            previous = label.copy()
            np.minimum.at(label, faces, label[faces].min(axis=1)[:, None])
            label = label[label]
            if np.array_equal(previous, label):
                break
        local = (xyz - head) / r
        roof = np.argmax(np.bincount(label[(local[:, 2] > .85) & (abs(local[:, 1]) < .55) & (local[:, 0] < 0.)]))
        shell = BVHTree.FromPolygons(xyz, faces[label[faces[:, 0]] == roof], all_triangles=True)
        start = offsets[split:-1] - offsets[split]
        points = points[offsets[split]:]
        counts = np.diff(offsets)[split:]
        row = np.repeat(np.arange(len(start)), counts)
        tip = start + counts - 1
        delta = np.diff(points, axis=0, append=points[-1:])
        delta[tip] = 0.
        length = norm(delta)
        arc = np.add.reduceat(length, start)
        q = (points - head) / r
        exposed = (np.arange(len(q)) >= (start + joins[split:])[row]) & (length > 0.)

        def coverage(witness, eligible):
            # Segment distances, not the nearest CV. The candidate subset
            # makes this a conservative lower bound on actual coverage.
            ids = np.flatnonzero(eligible & (length > 0.))
            tree = KDTree(len(ids))
            for i in ids:
                tree.insert(points[i] + .5 * delta[i], int(i))
            tree.balance()
            candidates = np.array([[j for _, j, _ in tree.find_n(p, 32)] for p in witness])
            v = witness[:, None] - points[candidates]
            d = delta[candidates]
            t = np.clip(dot(v, d) / dot(d, d), 0., 1.)
            return np.mean(norm(v - t[..., None] * d).min(axis=1) <= .002)

        crown = xyz[(label == roof) & (local[:, 2] > .86) & (local[:, 0] < .72)]
        self.assertGreater(len(crown), 100)
        fraction = coverage(crown, exposed & (q[:, 2] > .70))
        print(f'Crown within 2 mm: {fraction:.2%} ({len(crown)} welded vertices)', flush=True)
        self.assertGreaterEqual(fraction, .99)
        rear = exposed & (q[:, 0] < -.64) & (q[:, 2] > -.65) & (q[:, 2] < .55) & (norm(q) < 1.45)
        # Reject detached decorative curls, not low or ascending stations
        # on the main sheet. Never use the reported collar to select a cap.
        main = np.argmax(np.bincount(components[split:][row[rear]]))
        rear &= components[split:][row] == main
        collars = np.asarray(stats['tail_collars_world'])
        self.assertEqual(collars.shape, (2, 7))
        for sign, (cx, cy, cz, ax, ay, az, width) in zip((-1, 1), collars):
            center, axis = np.array([cx, cy, cz]), np.array([ax, ay, az])
            self.assertGreater(sign * (cy - head[1]), .65*r)
            self.assertGreater(np.dot(center-head, axis), 1.15*r)
            # Match the actual annular island, not the arch peak or a point
            # on the underlying dome. Its middle plane determines the axis.
            islands = np.unique(label[norm(xyz - center) < .16*r])
            band = min((xyz[label == i] for i in islands), key=lambda p: norm(p.mean(0)-center))
            self.assertGreater(len(band), 80)
            self.assertLess(norm(band.mean(0)-center), .001)
            self.assertLess(abs(np.median(norm(band-center))-width), .001)
            self.assertGreater(abs(np.linalg.eigh(np.cov(band.T))[1][:, 0] @ axis), .995)
            at = np.flatnonzero(rear & (sign*q[:, 1] > .04))
            self.assertGreater(len(at), 1000)
            radial = q[at] / norm(q[at])[:, None]
            target = center - head - radial * dot(radial, center-head)[:, None]
            alignment = np.mean(dot(delta[at], target) / (length[at] * norm(target)))
            p10 = np.percentile(arc[np.unique(row[at])], 10) * 1000.
            probes = np.concatenate([points[at], points[at] + .5*delta[at]])
            lift = max(shell.find_nearest(p)[3] for p in probes) * 1000.
            self.assertGreaterEqual(alignment, .75)
            self.assertGreaterEqual(p10, 80.)
            self.assertLessEqual(lift, 2.5)
            # Select by *distal* extension, independently of the crossing.
            tail = (np.maximum.reduceat(sign*q[:, 1], start) > 1.32) & (q[tip, 0] < -.25) & (sign*q[tip, 1] > 1.)
            along = (points - center) @ axis
            hit = np.flatnonzero(tail[row] & (along <= 0.) & (np.roll(along, -1) > 0.) & (length > 0.))
            first = hit[np.unique(row[hit], return_index=True)[1]]
            self.assertGreater(len(first), 10000)
            self.assertEqual(len(first), tail.sum())
            cross = points[first] - delta[first] * (along[first] / (delta[first] @ axis))[:, None]
            radial_distance = norm(cross - center)
            p90 = np.percentile(radial_distance, 90)
            self.assertLess(radial_distance.max(), width)
            island = np.argmax(np.bincount(label[(sign*local[:, 1] > 1.4) & (local[:, 2] < -1.)]))
            arch = xyz[(label == island) & ((xyz-center) @ axis > .04*r) & (norm(xyz-center) < .77*r)]
            self.assertGreater(len(arch), 250)
            reach = coverage(arch, tail[row] & (norm(points-center) < r))
            self.assertGreaterEqual(reach, .90)
            print(f'Bank {sign:+}: alignment={alignment:.4f}, rear p10={p10:.2f} mm, max lift={lift:.4f} mm, '
                  f'collar P90={1000*p90:.2f}/{1000*width:.2f} mm, arch within 2 mm={reach:.2%}', flush=True)


    def test_native_guide_families(self):
        """Audit both ABI populations, before GN finish or export guide reduction."""
        from any_hair.core import GroomConfig
        from mathutils.kdtree import KDTree

        def unit(v):
            return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-12)

        def dot(a, b):
            return np.einsum('...i,...i->...', a, b)

        def audit(name, out):
            stats = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
            self._assert_head_emission(out, stats, 768)
            self.assertEqual(stats['macro_reduction']['status'], 'reduced')
            head = np.asarray(stats['cranial_center_world'])
            radius = stats['skull_radius_world']
            split = out.stats.guide_curve_count
            self.assertEqual(out.curve_count - split, 64000)
            offsets = abi._view(out.curves.offsets, out.curve_count + 1).ravel()
            points = abi._view(out.points.positions_xyz, out.point_count, 3)
            starts, ends = offsets[:-1], offsets[1:] - 1
            counts = np.diff(offsets)

            def column(key):
                return abi._view(getattr(out.curves, key), out.curve_count).ravel()

            def short_ascending_returns(lo, hi):
                # A visible defect is a short, unclassified render return that
                # rises out of the scalp seam instead of joining the parietal flow.
                flags = column('updo_region'), column('braid_bundle')
                found = 0
                for row in range(split, out.curve_count):
                    path = points[starts[row]:ends[row] + 1]
                    if not np.any(np.all((path >= lo) & (path <= hi), axis=1)):
                        continue
                    root, tip = path[0], path[-1]
                    if not (np.all(root >= lo) and np.all(root <= hi) and
                            np.all(tip >= lo) and np.all(tip <= hi)):
                        continue
                    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
                    direction = (tip - root) / max(np.linalg.norm(tip - root), 1.e-12)
                    if (length <= .035 and direction[2] > .70 and direction[0] < -.20 and
                            flags[0][row] < 0 and flags[1][row] < 0):
                        found += 1
                return found

            def seam_surface_holes(lo, hi):
                # Use the source mesh vertices as a deterministic fine surface
                # witness. Every witness must be within 10 mm of a solved
                # strand station; this catches a literal open seam hole without
                # depending on a renderer or HairInfo shader.
                mesh_vertices = np.asarray([source.matrix_world @ v.co for v in source.data.vertices],
                                           dtype=np.float32)
                witness = mesh_vertices[np.all((mesh_vertices >= lo) & (mesh_vertices <= hi), axis=1)]
                self.assertGreater(len(witness), 0)
                nearest = np.sqrt(((witness[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
                return np.percentile(nearest * 1000., [90., 100.])

            if name == 'Bun_Braid_P2':
                bun_lo, bun_hi = np.array([.0402, -.2037, .2543]), np.array([.1249, .1902, .3588])
                self.assertEqual(short_ascending_returns(bun_lo, bun_hi), 0)
                hole_p90, hole_max = seam_surface_holes(bun_lo, bun_hi)
                self.assertLessEqual(hole_p90, 7.5, (hole_p90, hole_max))
                self.assertLessEqual(hole_max, 10.0, (hole_p90, hole_max))
            elif name == 'Blonde_Twintails_P2':
                twin_lo, twin_hi = np.array([.10, .07, .28]), np.array([.17, .12, .35])
                self.assertEqual(short_ascending_returns(twin_lo, twin_hi), 0)
                hole_p90, hole_max = seam_surface_holes(twin_lo, twin_hi)
                self.assertLessEqual(hole_p90, 5.0, (hole_p90, hole_max))
                self.assertLessEqual(hole_max, 8.0, (hole_p90, hole_max))

            self.assertEqual(stats['tail_ties'], 2 if name == 'Blonde_Twintails_P2' else 0)
            join = column('scalp_gather_end')
            if name == 'Blonde_Twintails_P2':
                self._assert_tail_basins(source, stats, points, offsets, split, join, column('source_component'))
            self.assertTrue(np.all((join >= 2) & (join <= np.minimum(8, counts - 2))))
            donor = column('guide_curve_index')
            root = points[starts]
            triangles = column('root_triangle')
            self.assertTrue(np.all((triangles >= 0) & (triangles < out.scalp.triangle_count)))
            vertices = abi._view(out.scalp.positions_xyz, out.scalp.vertex_count, 3)
            faces = abi._view(out.scalp.triangle_indices, out.scalp.triangle_count, 3)
            tri = vertices[faces[triangles]]
            weights = abi._view(out.curves.root_barycentric, out.curve_count, 3)
            self.assertTrue(np.isfinite(weights).all())
            self.assertTrue(np.all(weights >= -1.e-6))
            np.testing.assert_allclose(weights.sum(axis=1), 1., rtol=0., atol=1.e-6)
            np.testing.assert_allclose(root, np.einsum('ij,ijk->ik', weights, tri), rtol=0., atol=1.e-6)
            normal = unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
            normal *= np.sign(dot(normal, root - head))[:, None]
            edge = np.diff(points, axis=0, append=points[-1:])
            edge[ends] = 0.
            tangent = unit(edge)
            cosine = dot(tangent, np.roll(tangent, -1, axis=0))
            cosine[ends] = cosine[ends - 1] = 1.
            self.assertGreater(float(cosine.min()), np.cos(np.pi / 4))
            launch = tangent[starts]
            projected = launch - normal * dot(launch, normal)[:, None]
            usable = np.linalg.norm(projected, axis=1) > .25
            projected = unit(projected)
            spike = (dot(launch, normal) > .95) & (dot(points[starts + join] - root, normal) > .15 * radius)
            # Four actual exterior edges, never the next curve's first edge.
            window = np.minimum((starts + join)[:, None] + np.arange(4), ends[:, None])
            reversal = np.min(dot(launch[:, None], tangent[window]), axis=1) < -.2
            arc = np.add.reduceat(np.linalg.norm(edge, axis=1), starts)
            turn = np.add.reduceat(np.arccos(np.clip(cosine, -1., 1.)), starts)
            high = np.minimum.reduceat(points[:, 2], starts) > head[2]
            hairpin = high & (column('updo_region') < 0) & (turn >= np.deg2rad(160.)) & (
                np.linalg.norm(points[ends] - root, axis=1) < .40 * arc)
            uv = abi._view(out.scalp.vertex_uv, out.scalp.vertex_count, 2)
            root_uv = abi._view(out.curves.root_uv, out.curve_count, 2)
            np.testing.assert_allclose(root_uv, np.einsum('ij,ijk->ik', weights, uv[faces[triangles]]), atol=1.e-6)
            clump = abi._view(out.points.clump_offset_xyz, out.point_count, 3)
            allowance = abi._view(out.points.finish_allowance, out.point_count).ravel()
            self.assertTrue(np.all(np.linalg.norm(clump, axis=1) <= .46 * allowance + 1.e-7))
            self.assertTrue(np.any(clump[offsets[split]:] != 0.))
            np.testing.assert_array_equal(clump[starts], 0.)
            # P0: exclude intentional coils and require an actual distal
            # excursion. A tightly rolled end alone is not a closed return.
            reach = np.linalg.norm(points - head, axis=1)
            peak = np.maximum.reduceat(reach, starts)
            extent = np.maximum.reduceat(np.linalg.norm(points - np.repeat(root, counts, axis=0), axis=1), starts)
            span = np.linalg.norm(points[ends] - root, axis=1)
            closed = ((column('updo_region') != 1) & (arc > 1.8 * radius) & (span < .25 * arc) &
                      (turn >= np.pi) & (extent > .35 * arc) & (span < .45 * extent))
            self.assertFalse(np.any(closed & (peak > 2.2 * radius)))
            self.assertTrue(580 <= split <= 610, split)
            self.assertTrue(np.all((counts[:split] >= 14) & (counts[:split] <= 24)))
            self.assertLessEqual(np.median(counts[:split]), 16)
            self.assertEqual(len(np.unique(donor[split:])), split, 'Unoccupied motion master')
            self.assertLessEqual(out.stats.macro_lock_count, 768)
            self.assertEqual(np.unique(root[:split], axis=0).shape[0], split)
            self.assertFalse(spike[:split].any())
            pitch = dot(normal[:split], launch[:split])
            self.assertTrue(np.all((pitch >= np.sin(np.deg2rad(15))) & (pitch <= np.sin(np.deg2rad(50)))))
            chord = np.linalg.norm(points[ends[:split]] - root[:split], axis=1)
            self.assertFalse(np.any((chord < .40 * arc[:split]) & (turn[:split] >= np.deg2rad(160.)) &
                                    (column('updo_region')[:split] != 1)))
            # A soft bend distributed over several stations can still turn
            # the whole guide back on itself. Only the coil may wrap freely.
            self.assertFalse(np.any((chord < .45 * arc[:split]) & (turn[:split] >= np.deg2rad(270.)) &
                                    (column('updo_region')[:split] != 1)))
            prefix = np.empty(split)
            for i in range(split):
                at = starts[i]
                prefix[i] = np.sum(np.arccos(cosine[at:at+join[i]+2].clip(-1., 1.)))
                self.assertLess(prefix[i], np.deg2rad(110.))
                self.assertGreaterEqual((tangent[at:at+join[i]+4] @ launch[i]).min(), -.2)
            contacts = self._macro_contacts(points, offsets[:split+1])
            self.assertEqual(contacts, 0)

            # The benchmark meshes face +X after applying the GLB transform.
            # Infer the cap's lateral axis independently of the native partition.
            part = np.asarray(stats['crown_parting_world'])
            side = unit(np.cross(vertices.astype(float).mean(0) - head, [1., 0., 0.]))

            def bank(p):
                return p @ side >= np.interp(p[..., 0], part[:, 0], part @ side)

            labels = np.column_stack([bank(root), column('updo_region'), column('braid_bundle'), column('foreground_tier')])
            np.testing.assert_array_equal(labels, labels[donor])
            mm = stats['groom_mm_world']
            stems = self._guide_stems(points, offsets[:split+1], mm)
            # Keep the existing four-label audit independent of the tail
            # separation check. A collar is identified in the head frame.
            domains = labels
            if stats['tail_ties']:
                collars = np.asarray(stats['tail_collars_world'])
                exit_gap = np.linalg.norm(points[(starts + join), None] - collars[None, :, :3], axis=2)
                basin = np.argmin(exit_gap, axis=1)
                tied = np.min(exit_gap, axis=1) <= collars[basin, 6]
                domains = np.column_stack([labels, np.where(tied, basin, -1)])
            self._assert_inferred_stems(stems, vertices.astype(float) / mm, faces, head / mm, domains[:split])
            # Independent witnesses of supported scalp area. Distinct occupied
            # triangles each vote once so a crowded rim cannot hide a hole.
            for key in np.unique(domains[:split], axis=0):
                inside = np.all(domains == key, axis=1)
                rows = np.flatnonzero(inside[:split])
                if len(rows) < 12:
                    continue
                ids = np.flatnonzero(inside[split:]) + split
                if not len(ids):
                    continue
                witnesses = root[ids[np.unique(triangles[ids], return_index=True)[1]]]
                dist = np.linalg.norm(witnesses[:, None] - root[rows], axis=2).min(axis=1)
                self.assertLess(np.percentile(dist, 90), .40 * radius, (name, key, len(rows)))
                roots = root[rows].astype(float)
                i, j = np.triu_indices(len(rows), 1)
                gap = np.linalg.norm(roots[i] - roots[j], axis=1) / mm
                self.assertGreaterEqual(gap.min(), 1.999)
                i, j = rows[i[gap < 8.]], rows[j[gap < 8.]]
                if len(i):
                    # Minimal rotation from n_j to n_i on the unit sphere.
                    axis = np.cross(normal[j], normal[i])
                    t = projected[j]
                    transported = t + np.cross(axis, t) + np.cross(axis, np.cross(axis, t)) / (
                        1 + dot(normal[i], normal[j]))[:, None]
                    self.assertGreater(dot(transported, projected[i]).min(), -.151)
                    mid = unit(normal[i] + normal[j])
                    # Transport both launches to mid normal to measure transverse (lateral) non-crossing
                    # without penalizing upstream-to-downstream vertical shingling along the streamline.
                    def to_mid(vec, n_src):
                        ax = np.cross(n_src, mid)
                        return vec + np.cross(ax, vec) + np.cross(ax, np.cross(ax, vec)) / np.maximum(1. + dot(n_src, mid), 1e-6)[:, None]
                    flow_dir = unit(to_mid(projected[i], normal[i]) + to_mid(projected[j], normal[j]))
                    lateral = unit(np.cross(mid, flow_dir))
                    sep_mm = (root[i] - root[j]).astype(float) / mm
                    lat_root = dot(sep_mm, lateral)
                    lat_mask = np.abs(lat_root) >= 1.0
                    if np.any(lat_mask):
                        lat_oriented = lateral[lat_mask] * np.sign(lat_root[lat_mask])[:, None]
                        ii, jj = i[lat_mask], j[lat_mask]
                        for station in (5, 12, 25):
                            delta = stems[ii, 4*station] - stems[jj, 4*station]
                            self.assertGreaterEqual(dot(delta, lat_oriented).min(), -.15, (name, key, station))
            from test_facial_groom import evaluated_cubic
            # Test the evaluated shaft independently of CV spacing, lock IDs
            # and pins. Staggered samples can miss a shared tube on long
            # guides, so measure points against finite segments in both orders.
            samples = 193
            shafts = np.empty((split, samples, 3))
            for count in np.unique(counts[:split]):
                rows = np.flatnonzero(counts[:split] == count)
                controls = points[starts[rows, None] + np.arange(count)].astype(float)
                q = evaluated_cubic(controls, samples=18*(count-3)+1)
                self.assertFalse(np.any((bank(q) != labels[rows, 0, None]) &
                                        (np.linalg.norm(q - head, axis=2) < 1.32 * radius)))
                for row, path in zip(rows, q):
                    ds = np.linalg.norm(np.diff(path, axis=0), axis=1)
                    arc_length = np.r_[0., ds.cumsum()]
                    stations = np.linspace(.25, 1., samples) * arc_length[-1]
                    shafts[row] = np.column_stack([np.interp(stations, arc_length, xyz) for xyz in path.T])
                    # Restrict both tangents to the final quarter and the
                    # comparison window to 30 mm, so a broad coil survives.
                    midpoints = arc_length[1:] - .5 * ds
                    distal = midpoints >= .75 * arc_length[-1]
                    t = unit(np.diff(path, axis=0)[distal])
                    gap = np.abs(np.subtract.outer(midpoints[distal], midpoints[distal]))
                    self.assertFalse(np.any((t @ t.T < -.5) & (gap <= 30 * mm)), (name, row))
            shaft_tree = KDTree(split * samples)
            for i, p in enumerate(shafts.reshape(-1, 3)):
                shaft_tree.insert(p, i // samples)
            shaft_tree.balance()
            steps = np.diff(shafts, axis=1)
            # If a segment is within 2 mm, at least one endpoint is within
            # this radius. Use those hits only to shortlist candidate pairs.
            radius2 = (2 * mm)**2
            search = np.sqrt(radius2 + .25 * (steps**2).sum(axis=2).max())
            for i, path in enumerate(shafts):
                hits = np.zeros(split, dtype=int)
                for p in path:
                    hits[list({j for _, j, _ in shaft_tree.find_range(p, search) if i != j})] += 1
                for j in np.flatnonzero(hits > samples // 2):
                    delta = path[:, None] - shafts[j, :-1]
                    v = steps[j]
                    t = np.clip((delta * v).sum(2) / np.maximum((v*v).sum(1), 1.e-24), 0., 1.)
                    gap = delta - t[:, :, None] * v
                    covered = np.count_nonzero((gap*gap).sum(2).min(1) < radius2)
                    self.assertLessEqual(covered, samples // 2, (name, i, j, covered))
            if name == 'Blue_Hair_No_Headband_P2':
                self.assertEqual(stats['macro_throats'], 0)
                self.assertEqual(stats['forward_gathers'], 0)
            elif name != 'h35_ex08':
                self.assertGreater(stats['forward_gathers'], 0)
            if name in ('Blue_Hair_No_Headband_P2', 'Blonde_Twintails_P2'):
                self.assertFalse(np.any(column('braid_bundle') >= 0))
            else:
                self.assertGreaterEqual(len(np.unique(column('braid_bundle')[:split])), 3)
            if name == 'Bun_Braid_P2':
                self.assertGreaterEqual(np.count_nonzero(column('updo_region')[:split] == 1), 10)
            angle, gap = self._macro_drive(points, offsets, split, donor)
            self.assertTrue(np.all(angle < [14., 34.]), angle)
            self.assertTrue(np.all(gap < [30., 60.]), gap)
            print(f'{name}: {split} guides, 64k drive median/P90: {angle} deg, {gap} mm', flush=True)
            # Compare like-for-like neighbors, not opposite banks or stacked
            # plaits. Use a fixed physical radius and count unordered pairs.
            domain = list(zip(triangles, column('source_component'), column('foreground_tier'),
                              column('updo_region'), column('braid_bundle')))
            # The additional high-poly braid is a negative control for
            # tie detection and the 11 macro gates. Keep the four original
            # dense follower audits on their original populations.
            populations = [(0, split)]
            if name != 'h35_ex08':
                populations.append((split, out.curve_count))
            for lo, hi in populations:
                rows = slice(lo, hi)
                with self.subTest(population='guides' if not lo else 'render'):
                    self.assertLess(np.mean(reversal[rows]), .016)
                    self.assertLess(np.mean(spike[rows]), .022 if lo else .015)
                    self.assertLess(np.mean(hairpin[rows]), .002)
                    _, multiplicity = np.unique(root[rows], axis=0, return_counts=True)
                    self.assertLess(1. - len(multiplicity) / (hi - lo), .002)
                    self.assertLess(int(multiplicity.max()), 12)
                    tree = KDTree(hi - lo)
                    for i in range(lo, hi):
                        tree.insert(root[i], i)
                    tree.balance()
                    if not lo:
                        # A Poisson set has few (often zero) pairs at 2 mm.
                        # Require separation *and* exhaust the wider 6 mm chart
                        # neighborhood across triangles, with zero opposition.
                        close = [(i, j, gap) for i in range(split) for _, j, gap in tree.find_range(root[i], max(.006, 6. * mm)) if i < j]
                        self.assertGreater(min(gap for _, _, gap in close), .015 * radius)
                        same = [(i, j) for i, j, _ in close if np.array_equal(labels[i], labels[j])]
                        self.assertGreater(len(same), 20)
                        opposition = [(i, j) for i, j in same if dot(projected[i], projected[j]) < -.5]
                        gates = dict(
                            joints_ge45=np.count_nonzero(cosine[:offsets[split]] <= np.cos(np.pi / 4)),
                            neighbor_opposition_gt120=sum(np.linalg.norm(root[i]-root[j]) <= .002 for i, j in opposition),
                            root_spikes=np.count_nonzero(spike[:split]),
                            prefix_turn_ge120=np.count_nonzero(prefix >= np.deg2rad(120.)),
                            early_reversals=np.count_nonzero(reversal[:split]),
                            non_coil_hairpins=np.count_nonzero((chord < .40 * arc[:split]) &
                                (turn[:split] >= np.deg2rad(160.)) & (column('updo_region')[:split] != 1)),
                            duplicate_roots=split - len(multiplicity),
                            pitch_outside_15_50=np.count_nonzero((pitch < np.sin(np.deg2rad(15))) |
                                                                (pitch > np.sin(np.deg2rad(50)))),
                            opposition_6mm=len(opposition), cubic_near_crossings_90_140=contacts,
                            closed_distal_returns=np.count_nonzero(closed & (peak > 2.2 * radius)))
                        print(f'{name}: {stats["tail_ties"]} ties, guide gates {json.dumps(gates, default=int)}', flush=True)
                        self.assertFalse(any(gates.values()), gates)
                        if name == 'Blonde_Twintails_P2':
                            cap = vertices[faces].mean(1) - head
                            rear = cap[(cap[:, 0] < 0) & (cap[:, 2] < .35 * radius)]
                            distances = [1000 * tree.find(p + head)[2] for p in rear]
                            self.assertLessEqual(np.percentile(distances, 90), 30.)
                        continue
                    pairs = set()
                    for i in range(lo, hi):
                        if usable[i]:
                            for _, k, gap in tree.find_n(root[i], 11):
                                if .00001 <= gap <= .002 and usable[k] and domain[i] == domain[k]:
                                    pairs.add((min(i, k), max(i, k)))
                    self.assertGreater(len(pairs), 500)
                    opposed = sum(dot(projected[i], projected[k]) < -.5 for i, k in pairs)
                    self.assertLess(opposed / len(pairs), .009)

        for name in ('Bun_Braid_P2', 'Blonde_Twintails_P2', 'p2_ex08', 'Blue_Hair_No_Headband_P2'):
            with self.subTest(sample=name):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                bpy.ops.import_scene.gltf(filepath=str(ROOT / f'web/public/samples/{name}.glb'))
                source, = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
                bpy.context.view_layer.objects.active = source
                source.select_set(True)
                bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
                with abi.solve(bpy.context, source, None, GroomConfig(), rebase=True) as out:
                    audit(name, out)

    def test_twintail_launch_and_distal_direction(self):
        from any_hair.core import GroomConfig

        bpy.ops.import_scene.gltf(filepath=str(ROOT / 'web/public/samples/Blonde_Twintails_P2.glb'))
        source, = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
        config = GroomConfig(auto_budget=False, strand_count=12000, points_per_strand=32)
        with abi.solve(bpy.context, source, None, config) as out:
            stats = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
            prefix, peak, tips, _, strong = self._gather_metrics(out, stats)
            bundles = abi._view(out.curves.braid_bundle, out.curve_count).ravel()
            self.assertTrue(np.all(bundles < 0))
            split = out.stats.guide_curve_count
            self.assertEqual(out.curve_count - split, config.strand_count)
            for rows in (slice(0, split), slice(split, None)):
                self.assertLess(np.mean(prefix[rows] >= 120.), .015)
                # A rolled free end is not a return up the trunk. Require a
                # closed path, a distal excursion and a large loss of reach.
                self.assertFalse(np.any((strong & (peak > 2.2) & (peak - tips > .40))[rows]))
                self.assertGreater(np.mean(tips[rows] > 4.), .20)

            # The off-center tuft must survive as a measured raised lock,
            # not just a few divergent sheet ends below the crest.
            offsets = abi._view(out.curves.offsets, out.curve_count + 1).ravel()
            xyz = abi._view(out.points.positions_xyz, out.point_count, 3)
            z = xyz[:, 2] - stats['cranial_center_world'][2]
            high = np.maximum.reduceat(z, offsets[:-1]) > 1.45 * stats['skull_radius_world']
            rows = np.flatnonzero(high[split:]) + split
            self.assertGreater(len(rows), 40)
            ends = offsets[rows + 1] - 1
            tip = xyz[ends]
            spread = np.linalg.norm(tip - np.median(tip, axis=0), axis=1) / stats['groom_mm_world']
            self.assertLess(np.percentile(spread, 90), 2.5)
            room = abi._view(out.points.finish_allowance, out.point_count).ravel()
            self.assertLess(np.percentile(room[ends - 1], 95), .6 * stats['groom_mm_world'])

    def _assert_gathered_sheet(self, source, stats, xyz, offsets, split, bundles, region):
        """Probe visible shell, not the plait in front of it or a fitted sphere."""
        from mathutils.bvhtree import BVHTree
        from mathutils.kdtree import KDTree

        mm = stats['groom_mm_world']
        head = np.asarray(stats['cranial_center_world'])
        radius = stats['skull_radius_world'] / mm
        mesh = abi.MeshSnapshot(bpy.context.evaluated_depsgraph_get(), source)
        vertices = abi._view(mesh.data.positions_xyz, mesh.data.vertex_count, 3)
        faces = abi._view(mesh.data.triangle_indices, mesh.data.triangle_count, 3)
        shell = BVHTree.FromPolygons(((vertices - head) / mm).tolist(), faces.tolist(), all_triangles=True)

        # Subdivide render segments, including the approach but not jumps
        # across offsets. No motion guide, coil or braid can fill a hole here.
        p = (xyz - head) / mm
        edge = np.diff(p, axis=0, append=p[-1:])
        edge[offsets[1:] - 1] = 0.
        length = np.linalg.norm(edge, axis=1)
        rows = np.repeat(np.arange(len(region)), np.diff(offsets))
        near = (np.abs(p[:, 0]) < radius) & (p[:, 1] > -.6 * radius) & (p[:, 2] > -1.3 * radius)
        ids = np.flatnonzero(near & (rows >= split) & (bundles[rows] < 0) & (region[rows] <= 0) & (length > 0))
        counts = np.ceil(length[ids] / .75).astype(int)
        segments = np.repeat(ids, counts)
        u = (np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts) + .5) / np.repeat(counts, counts)
        tree = KDTree(len(segments))
        for point, k in zip(p[segments] + edge[segments] * u[:, None], segments):
            tree.insert(point, int(k))
        tree.balance()

        # +X is anterior in this fixture. A high density of returning arcs
        # can pass unsigned tangent or proximity checks despite a visible split.
        az, el = np.radians([78., 16.])
        side = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        for patch, xs, ys, minimum in (
            ('temple', (-.50, .16), (-.29, .54), .90),
            ('below plait', (-.69, -.20), (-.93, -.61), .70),
            ('crown', (0., .61), (-.36, .25), .95),
        ):
            with self.subTest(patch=patch):
                top = patch == 'crown'
                eye = np.array([0., 0., 1.]) if top else side
                gaps, directions, agreement = [], {}, []
                for i, x in enumerate(np.linspace(*xs, 27)):
                    for j, y in enumerate(np.linspace(*ys, 25)):
                        target = np.array([x, y, 1.15] if top else [x, 1., y]) * radius
                        hit, normal, _, _ = shell.ray_cast(target + eye * (3 * radius), -eye)
                        if hit is None or np.dot(normal, eye) < .45:
                            continue
                        depth = hit.z / radius if top else hit.y / radius
                        if not (1.04 < depth < 1.20 if top else .76 < depth < 1.17):
                            continue  # Occluding lobe, wisp or background.
                        _, k, gap = tree.find(hit)
                        gaps.append(gap)
                        tangent = directions[i, j] = edge[k] / length[k]
                        for neighbor in ((i - 1, j), (i, j - 1)):
                            if neighbor in directions:
                                agreement.append(tangent @ directions[neighbor])
                self.assertGreater(len(gaps), 400)
                self.assertGreater(np.mean(np.asarray(gaps) < 2.), minimum)
                self.assertGreater(np.mean(agreement), .80)
                self.assertLess(np.mean([v[0] for v in directions.values()]), -.60)

    def test_mounted_plait_keeps_its_own_lobes_and_finish_envelope(self):
        from any_hair.core import GroomConfig

        bpy.ops.import_scene.gltf(filepath=str(ROOT / 'web/public/samples/Bun_Braid_P2.glb'))
        source, = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
        config = GroomConfig(auto_budget=False, strand_count=12000, points_per_strand=32)
        with abi.solve(bpy.context, source, None, config) as out:
            stats = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
            offsets = abi._view(out.curves.offsets, out.curve_count + 1).ravel()
            xyz = abi._view(out.points.positions_xyz, out.point_count, 3)
            bundles = abi._view(out.curves.braid_bundle, out.curve_count).ravel()
            components = abi._view(out.curves.source_component, out.curve_count).ravel()
            room = abi._view(out.points.finish_allowance, out.point_count).ravel()
            tips = xyz[offsets[1:] - 1] - np.asarray(stats['cranial_center_world'])
            reach = np.linalg.norm(tips, axis=1) / stats['skull_radius_world']
            # Identify the mount by extent, never by a face ID, side or orientation.
            rows = np.arange(out.stats.guide_curve_count, out.curve_count)
            groups = [rows[bundles[rows] == b] for b in np.unique(bundles[rows]) if b >= 0]
            self.assertEqual(len(groups), 2)
            mount, tail = sorted(groups, key=lambda group: np.median(reach[group]))
            self.assertLess(np.percentile(reach[mount], 95), 1.65)
            self.assertGreater(np.percentile(reach[tail], 95), 3.)
            self.assertGreater(len(mount), 100)
            self.assertGreaterEqual(len(np.unique(components[mount])), 10)
            # Classification alone is insufficient: loose-sheet children wash
            # across a plait even if their parents carry a braid label.
            spread = np.maximum.reduceat(room, offsets[:-1])[mount] / stats['groom_mm_world']
            self.assertGreater(np.median(spread), 0.)
            self.assertLess(np.percentile(spread, 95), .25)

            # ABI 101: CAP is 0, COIL is 1. Only count paths confined to
            # the scalp dome; turns in a plait or the bun are intentional.
            region = abi._view(out.curves.updo_region, out.curve_count).ravel()
            prefix, peak, _, arc, _ = self._gather_metrics(out, stats)
            cap = (region == 0) & (peak < 1.6)
            split = out.stats.guide_curve_count
            self._assert_gathered_sheet(source, stats, xyz, offsets, split, bundles, region)
            for rows in (slice(0, split), slice(split, None)):
                self.assertGreater(np.mean(cap[rows]), .10)
                self.assertLess(np.mean((cap & (arc > 3.5))[rows]), .006)
                self.assertLess(np.mean(prefix[rows] >= 130.), .018)

    def test_raised_ribbon_keeps_its_cross_section_and_axis(self):
        from any_hair.core import GroomConfig

        path = resolve_fixture('MTG_BLUE_GLB', 'D:/Output/3D/Blue-Hair-Groom/Blue_Hair_No_Headband_P2.glb',
                               'Blue_Hair_No_Headband_P2.glb')
        self.assertTrue(path.is_file(), f'Set MTG_BLUE_GLB to the Blue plume fixture: {path}')
        bpy.ops.import_scene.gltf(filepath=str(path))
        source, = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
        config = GroomConfig(auto_budget=False, strand_count=6200, points_per_strand=32)
        with abi.solve(bpy.context, source, None, config) as out:
            offsets = abi._view(out.curves.offsets, out.curve_count + 1).ravel()
            xyz = abi._view(out.points.positions_xyz, out.point_count, 3)
            width = abi._view(out.points.ribbon_spread_xyz, out.point_count, 3)
            component = abi._view(out.curves.source_component, out.curve_count).ravel()
            joins = abi._view(out.curves.scalp_gather_end, out.curve_count).ravel()
            split = out.stats.guide_curve_count
            apex = np.argmax(np.maximum.reduceat(xyz[:offsets[split], 2], offsets[:split]))
            rail = xyz[offsets[apex] + joins[apex]:offsets[apex + 1]]
            rows = np.flatnonzero(component[split:] == component[apex]) + split
            self.assertGreater(len(rows), 25)
            for row in rows:
                lo, hi = offsets[row:row + 2]
                axes = width[lo:hi]
                active = (np.linalg.norm(axes[:-1], axis=1) > 1e-7) & (np.linalg.norm(axes[1:], axis=1) > 1e-7)
                self.assertGreater(np.count_nonzero(active), 12)
                adjacent = np.sum(axes[1:] * axes[:-1], axis=1)
                self.assertTrue(np.all(adjacent[active] > 0), 'The Finish frame flips on the raised stem')
                self.assertLessEqual(hi - lo, 56)
            # Measure the short side of the silhouette in a plane through
            # the upper stem. A center rail with cosmetic offsets is too narrow.
            station = len(rail) // 4
            axis = rail[station + 1] - rail[station - 1]
            axis /= np.linalg.norm(axis)
            crosses = []
            for row in rows:
                p = xyz[offsets[row] + joins[row]:offsets[row + 1]]
                h = (p - rail[station]) @ axis
                hit = np.flatnonzero((h[:-1] <= 0) & (h[1:] > 0))
                if len(hit):
                    j = hit[0]
                    crosses.append(p[j] + (p[j + 1] - p[j]) * (-h[j] / (h[j + 1] - h[j])))
            self.assertGreater(len(crosses), .9 * len(rows))
            points = np.asarray(crosses)
            _, _, directions = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
            self.assertGreater(np.ptp(points @ directions[0]), .019, 'The parent fibers collapsed onto the center rail')

    def test_h35_5m(self):
        self._fixture('MTG_H35_GLB', 'D:/Staging/mesh-to-groom/tripo-h35-eval/signature_5m/ex07/model_5m.glb',
                      'h35_ex07.glb', (4000000,6000000))


if __name__ == '__main__':
    # Blender uses -- for script arguments. Propagate unittest failures to the Blender CLI.
    argv = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ([] if bpy else sys.argv[1:])
    result = unittest.main(argv=[__file__, *argv], exit=False, verbosity=2)
    if not result.result.wasSuccessful():
        raise RuntimeError('Unified C++ tests failed')
