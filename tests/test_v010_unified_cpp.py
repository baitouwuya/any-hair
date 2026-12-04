"""Host checks: python tests/test_v010_unified_cpp.py
Full integration: blender -b -noaudio --factory-startup --python-exit-code 1 -P tests/test_v010_unified_cpp.py
Override fixtures with MTG_P2_GLB, MTG_P2_BRAID_GLB, MTG_BLUE_GLB and MTG_H35_GLB. Inside Blender missing fixtures/binary fail the suite.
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
import any_hair as addon
from any_hair.core import native_bridge as abi
from any_hair.core.xpbd_conformal_adapter import (
    ConformalBinding, bind_blender, macro_guides, _column, _geometry,
)

try:
    import bpy
except ImportError:
    bpy = None


class ContractTests(unittest.TestCase):
    def test_c_header(self):
        header = (ROOT / 'native/include/mesh_to_groom_c_api.h').read_text(encoding='utf-8')
        self.assertEqual(abi.verify_layout(), 101)
        self.assertRegex(header, r'#define MTG_ABI_VERSION 101u\b')
        primitives = {'int32_t': abi.I32, 'uint32_t': abi.U32, 'uint64_t': abi.U64,
                      'float': abi.F32, 'double': abi.F64, 'void*': C.c_void_p}
        checked = {}
        for name, size, align in re.findall(r'^MTG_LAYOUT\(([^,]+), (\d+), (\d+)\);', header, re.M):
            cls = primitives[name] if name in primitives else getattr(abi, name)
            checked[cls] = (int(size), int(align), {})
        for name, field, off in re.findall(r'^MTG_OFFSET\((\w+), (\w+), (\d+)\);', header, re.M):
            checked[getattr(abi, name)][2][field] = int(off)
        self.assertEqual(checked, abi.ABI_LAYOUT)

    def test_manifest(self):
        manifest = tomllib.loads((ROOT / 'addon/any_hair/blender_manifest.toml').read_text(encoding='utf-8'))
        self.assertEqual(addon.bl_info['version'], (1, 0, 0))
        self.assertEqual(manifest['version'], '1.0.0')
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
        self.assertTrue(hasattr(bpy.types, 'MESH_TO_GROOM_OT_generate'))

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

    def test_blender_output_views(self):
        # Exercise the Blender half of the ABI before a platform library exists.
        from contextlib import nullcontext
        from unittest.mock import patch
        from any_hair.core import GroomConfig, generate_volumetric_groom
        out = abi.MtgOutputGroom(curve_count=2, point_count=8)
        keep = []
        def buffer(owner, field, ptr_type, values):
            array = (ptr_type._type_ * len(values))(*values)
            keep.append(array)
            setattr(owner, field, C.cast(array, ptr_type))
        for field, ty in abi.MtgCurveBuffers._fields_:
            values = dict(offsets=[0,4,8], root_uv=[0,0,-1,-1], root_triangle=[0,-1],
                          root_barycentric=[1,0,0,0,0,0], groom_guide=[1,0],
                          parent_lock_id=[-1,0], parent_u=[-1,.5], scalp_gather_end=[2,2]).get(field, [0,0])
            buffer(out.curves, field, ty, values)
        for field, ty in abi.MtgPointBuffers._fields_:
            width = 4 if field.endswith('rgba') else (3 if field.endswith('xyz') else 1)
            values = dict(positions_xyz=[0,0,0,.5,0,0,1,0,0,2,0,0,1,.1,0,1.25,.1,0,1.5,.1,0,2,.1,0],
                          radius=[.01]*8, surf_normal_xyz=[0,0,1]*8,
                          source_color_rgba=[.8,.6,.4,1]*8, xpbd_bind_u=[0,.25,.5,1]*2,
                          parent_point_u=[-1,-1,-1,-1,.5,.625,.75,1]).get(field, [0.]*(8*width))
            buffer(out.points, field, ty, values)
        out.scalp.vertex_count, out.scalp.triangle_count = 3, 1
        buffer(out.scalp, 'positions_xyz', abi.PF, [0,0,0,1,0,0,0,1,0])
        buffer(out.scalp, 'triangle_indices', abi.PI, [0,1,2])
        buffer(out.scalp, 'vertex_uv', abi.PF, [0,0,1,0,0,1])
        stats_json = b'{"cranial_center_world":[0.0,0.0,0.0],"skull_radius_world":1.0}'
        buffer(out, 'stats_json', C.POINTER(C.c_char), stats_json + b'\x00')
        out.stats_json_byte_count = len(stats_json)
        out.stats.guide_curve_count = out.stats.render_curve_count = out.stats.macro_lock_count = 1
        out.frame.front_axis, out.frame.world_units_per_canonical_unit = 1, 1.
        bpy.ops.mesh.primitive_cube_add()
        with patch.object(abi, 'solve', return_value=nullcontext(out)):
            result = generate_volumetric_groom(bpy.context, bpy.context.object, None, GroomConfig(gn_children=1))
        groom = bpy.data.objects[result.groom_object_name]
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

    def _fixture(self, env, default, interval):
        from any_hair.core import GroomConfig, generate_volumetric_groom
        path = Path(os.environ.get(env, default))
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

    def test_p2_50k(self):
        from any_hair.core import GroomConfig

        source, front_axis, fitted_radius = self._fixture(
            'MTG_P2_GLB', 'D:/Staging/mesh-to-groom/TestSet-12/work/ex07/model.glb', (40000, 70000))
        config = GroomConfig(front_axis=front_axis, auto_budget=False, strand_count=3072, points_per_strand=16)

        def measure(target_radius):
            source.scale = original_scale * (target_radius / fitted_radius)
            bpy.context.view_layer.update()
            with abi.solve(bpy.context, source, None, config) as out:
                info = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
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

    def test_p2_both_braids_survive_rooting(self):
        from any_hair.core import GroomConfig

        path = Path(os.environ.get('MTG_P2_BRAID_GLB',
            'D:/Staging/mesh-to-groom/tripo-smart-uv-eval/ex08/tripo-out/uv-3-aaa0da32/model.glb'))
        self.assertTrue(path.is_file(), f'Set MTG_P2_BRAID_GLB to the ex08 P2 fixture: {path}')
        bpy.ops.import_scene.gltf(filepath=str(path))
        source, = [o for o in bpy.context.scene.objects if o.type == 'MESH']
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

    def test_raised_ribbon_keeps_its_cross_section_and_axis(self):
        from any_hair.core import GroomConfig

        path = Path(os.environ.get('MTG_BLUE_GLB',
            'D:/Output/3D/Blue-Hair-Groom/Blue_Hair_No_Headband_P2.glb'))
        self.assertTrue(path.is_file(), f'Set MTG_BLUE_GLB to the Blue plume fixture: {path}')
        bpy.ops.import_scene.gltf(filepath=str(path))
        source, = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
        config = GroomConfig(source_profile='TRIPO_P2', auto_budget=False, strand_count=6200, points_per_strand=32)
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
                      (4000000,6000000))


if __name__ == '__main__':
    # Blender uses -- for script arguments. Propagate unittest failures to the Blender CLI.
    argv = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ([] if bpy else sys.argv[1:])
    result = unittest.main(argv=[__file__, *argv], exit=False, verbosity=2)
    if not result.result.wasSuccessful():
        raise RuntimeError('Unified C++ tests failed')
