"""Host checks: python tests/test_v010_unified_cpp.py
Full integration: blender -b -noaudio --factory-startup --python-exit-code 1 -P tests/test_v010_unified_cpp.py
Override fixtures with MTG_P2_GLB and MTG_H35_GLB. Inside Blender missing fixtures/binary fail the suite.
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
import mesh_to_groom as addon
from mesh_to_groom.core import native_bridge as abi
from mesh_to_groom.core.xpbd_conformal_adapter import ConformalBinding, bind_blender, macro_guides

try:
    import bpy
except ImportError:
    bpy = None


class ContractTests(unittest.TestCase):
    def test_c_header(self):
        header = (ROOT / 'native/include/mesh_to_groom_c_api.h').read_text(encoding='utf-8')
        self.assertEqual(abi.verify_layout(), 100)
        self.assertRegex(header, r'#define MTG_ABI_VERSION 100u\b')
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
        manifest = tomllib.loads((ROOT / 'addon/mesh_to_groom/blender_manifest.toml').read_text(encoding='utf-8'))
        self.assertEqual(addon.bl_info['version'], (0, 1, 0))
        self.assertEqual(manifest['version'], '0.1.0')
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


@unittest.skipUnless(bpy, 'Blender background integration')
class BlenderTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        addon.register()
        self.addCleanup(addon.unregister)

    def test_registration(self):
        self.assertEqual(bpy.context.scene.mesh_to_groom.to_config().shader_mode, 'SOURCE_TEXTURE')
        self.assertEqual(bpy.context.scene.mesh_to_groom.gn_children, 1)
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
        from mesh_to_groom.core import GroomConfig, generate_volumetric_groom
        out = abi.MtgOutputGroom(curve_count=2, point_count=6)
        keep = []
        def buffer(owner, field, ptr_type, values):
            array = (ptr_type._type_ * len(values))(*values)
            keep.append(array)
            setattr(owner, field, C.cast(array, ptr_type))
        for field, ty in abi.MtgCurveBuffers._fields_:
            values = dict(offsets=[0,3,6], root_uv=[0,0,-1,-1], root_triangle=[0,-1],
                          root_barycentric=[1,0,0,0,0,0], groom_guide=[1,0],
                          parent_lock_id=[-1,0], parent_u=[-1,.5]).get(field, [0,0])
            buffer(out.curves, field, ty, values)
        for field, ty in abi.MtgPointBuffers._fields_:
            width = 4 if field.endswith('rgba') else (3 if field.endswith('xyz') else 1)
            values = dict(positions_xyz=[0,0,0,1,0,0,2,0,0,1,.1,0,1.5,.1,0,2,.1,0],
                          radius=[.01]*6, surf_normal_xyz=[0,0,1]*6,
                          source_color_rgba=[.8,.6,.4,1]*6,
                          parent_point_u=[-1,-1,-1,.5,.75,1]).get(field, [0.]*(6*width))
            buffer(out.points, field, ty, values)
        out.scalp.vertex_count, out.scalp.triangle_count = 3, 1
        buffer(out.scalp, 'positions_xyz', abi.PF, [0,0,0,1,0,0,0,1,0])
        buffer(out.scalp, 'triangle_indices', abi.PI, [0,1,2])
        buffer(out.scalp, 'vertex_uv', abi.PF, [0,0,1,0,0,1])
        buffer(out, 'stats_json', C.POINTER(C.c_char), b'{}\x00')
        out.stats_json_byte_count = 2
        out.stats.guide_curve_count = out.stats.render_curve_count = out.stats.macro_lock_count = 1
        out.frame.front_axis, out.frame.world_units_per_canonical_unit = 1, 1.
        bpy.ops.mesh.primitive_cube_add()
        with patch.object(abi, 'solve', return_value=nullcontext(out)):
            result = generate_volumetric_groom(bpy.context, bpy.context.object, None, GroomConfig())
        groom = bpy.data.objects[result.groom_object_name]
        bind = bind_blender(groom)
        target = groom.evaluated_get(bpy.context.evaluated_depsgraph_get())
        np.testing.assert_allclose(abi._read(target.data.position_data, 'vector', 3, np.float32),
                                   bind.deform({0:np.array([[0,0,0],[1,0,0],[2,0,0]])}), atol=1e-6)
        self.assertFalse(any(o.type == 'MESH' and not o.hide_render for o in bpy.context.scene.objects))
        self.assertIn('ShaderNodeBsdfHairPrincipled', {n.bl_idname for n in groom.data.materials[0].node_tree.nodes})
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

    def _fixture(self, env, default, interval):
        from mesh_to_groom.core import GroomConfig, generate_volumetric_groom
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
        self.assertEqual([o.name for o in scene.objects if o.type == 'MESH' and not o.hide_render], [])
        self.assertTrue(scalp.hide_viewport and guides.hide_viewport and guides.hide_render)
        self.assertEqual((groom.type, guides.type), ('CURVES', 'CURVES'))
        self.assertFalse(groom.hide_render)
        self.assertGreater(result.curve_count, 0)
        self.assertGreater(result.stats['surface_trace_count'], 500)
        self.assertGreater(result.stats['coverage_refill_count'], 0)
        self.assertGreater(len(guides.data.curves), 0)
        self.assertEqual(len(groom.data.curves), result.stats['render_curve_count'])
        self.assertEqual(len(guides.data.curves), result.stats['macro_lock_count'])
        for obj in (groom, guides):
            data = obj.data
            self.assertNotIn('groom_id', data.attributes)
            xyz = abi._read(data.position_data, 'vector', 3, np.float32)
            self.assertTrue(np.isfinite(xyz).all())
            for name in ('surf_normal','cav_eligible','cav_3q','inner_ao','volume_depth','source_color','parent_point_u'):
                attr = data.attributes[name]
                self.assertEqual(attr.domain, 'POINT')
                kind = attr.data_type
                k, field = {'FLOAT_VECTOR': (3,'vector'), 'FLOAT_COLOR': (4,'color'), 'FLOAT': (1,'value')}[kind]
                values = abi._read(attr.data, field, k, np.float32)
                self.assertTrue(np.isfinite(values).all(), name)
                if name in {'cav_eligible','cav_3q','volume_depth','inner_ao'}:
                    self.assertTrue((values.min() >= 0) and (values.max() <= 1), name)
                if name == 'source_color':
                    np.testing.assert_allclose(values[:,3], 1)
            for name in ('parent_lock_id','parent_u','lock_id','groom_guide','density_key'):
                self.assertEqual(data.attributes[name].domain, 'CURVE')
        # Binding validates every detail's lock identity, root station and monotonicity.
        adapter = bind_blender(groom, guides)
        rest = macro_guides(guides.data)
        np.testing.assert_allclose(adapter.deform(rest), abi._read(groom.data.position_data, 'vector', 3, np.float32), atol=2e-5)
        print(json.dumps(dict(fixture=path.name, triangles=tri, curves=result.curve_count,
            native_ms=result.stats['elapsed_ms'], end_to_end_ms=1000*wall, visible_meshes_in_render=0)), flush=True)
        return source, groom['detected_front_axis'], result.stats['skull_radius_world']

    def test_p2_50k(self):
        from mesh_to_groom.core import GroomConfig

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

    def test_h35_5m(self):
        self._fixture('MTG_H35_GLB', 'D:/Staging/mesh-to-groom/tripo-h35-eval/signature_5m/ex07/model_5m.glb',
                      (4000000,6000000))


if __name__ == '__main__':
    # Blender uses -- for script arguments. Propagate unittest failures to the Blender CLI.
    argv = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ([] if bpy else sys.argv[1:])
    result = unittest.main(argv=[__file__, *argv], exit=False, verbosity=2)
    if not result.result.wasSuccessful():
        raise RuntimeError('v0.1.0 tests failed')
