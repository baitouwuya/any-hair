"""Contract tests for the native-only Blender hair strand (Groom) architecture.

Guards:
1. Zero broken/legacy Python solver imports across addon/any_hair/.
2. Exhaustive GroomConfig field ownership (every field maps to native solve,
   Geometry Nodes Finish, material/shader, or scene policy — no silent dead knobs).
3. ABI 101 curve/point attribute producer contract in native_bridge.py.
"""
import ast
import ctypes as C
import dataclasses
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ADDON_DIR = ROOT / "addon" / "any_hair"
sys.path.insert(0, str(ROOT / "addon"))

from any_hair.core import native_bridge as abi  # noqa: E402
from any_hair.core import ue_groom_export as ue  # noqa: E402
from any_hair.core.types import FACIAL_PRESET_ITEMS, GroomConfig  # noqa: E402

REMOVED_LEGACY_MODULES = frozenset({
    "strand_synthesis",
    "source_analysis",
    "bang_clump_solver",
    "tip_reverse_ldf",
    "flow_atlas",
    "highpoly_h35_solver",
    "p2_lateral_and_cheek_refiner",
    "residual_refiner",
    "braid_solver",
})

NATIVE_SOLVE_FIELDS = frozenset({
    "groom_mode", "facial_preset", "facial_forward_axis", "facial_up_axis", "facial_auto_scale",
    "facial_scale_mult", "facial_length_scale", "facial_density_scale", "facial_width_scale",
    "facial_launch_angle_deg", "facial_clump_strength", "facial_frizz_strength", "facial_curl_strength",
    "facial_edge_feather", "facial_mouth_setback_mm", "facial_topology_mode",
    "front_axis",
    "parting_mode",
    "flow_precision",
    "auto_budget",
    "strand_count",
    "points_per_strand",
    "seed",
    "max_macro_locks",
    "thread_count",
    "depth_step_mm",
    "volume_loft",
    "scalp_inset_ratio",
    "head_clearance_mm",
    "root_radius_mm",
    "tip_radius_mm",
})

FINISH_GN_FIELDS = frozenset({
    "hair_style_preset", "hair_tip_taper", "hair_frizz_wave",
    "facial_tip_taper",
    "facial_stray_amount",
    "gn_children",
    "gn_density",
    "gn_radius_scale",
    "gn_clump_factor",
    "gn_flyaway_strength",
})

MATERIAL_FIELDS = frozenset({
    "hair_root_shadow", "hair_color_contrast", "hair_saturation", "hair_lock_variation",
    "facial_crevice_shadow",
    "facial_color_contrast",
    "facial_lock_variation",
    "shader_mode",
    "hair_bsdf_model",
    "under_scalp_root_cap",
    "root_color",
    "mid_color",
    "tip_color",
    "ombre_start",
    "ombre_softness",
    "color_variation",
    "melanin",
    "melanin_redness",
    "roughness",
    "radial_roughness",
    "coat",
})

SCENE_POLICY_FIELDS = frozenset({
    "hide_source_mesh",
    "collection_name",
})


class GroomArchitectureContractTests(unittest.TestCase):
    def test_no_legacy_python_solver_files_or_imports(self):
        for name in REMOVED_LEGACY_MODULES:
            self.assertFalse(
                (ADDON_DIR / "core" / f"{name}.py").exists(),
                f"Legacy Python solver module should stay removed: {name}.py",
            )
        for py_path in sorted(ADDON_DIR.rglob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = set(alias.name.split("."))
                        self.assertTrue(
                            parts.isdisjoint(REMOVED_LEGACY_MODULES),
                            f"{py_path} imports removed legacy module: {alias.name}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod_parts = set((node.module or "").split("."))
                    imported = {alias.name for alias in node.names}
                    self.assertTrue(
                        mod_parts.isdisjoint(REMOVED_LEGACY_MODULES)
                        and imported.isdisjoint(REMOVED_LEGACY_MODULES),
                        f"{py_path} imports removed legacy module from {node.module}: {imported}",
                    )

    def test_groom_config_fields_exhaustively_accounted(self):
        declared = {f.name for f in dataclasses.fields(GroomConfig)}
        accounted = NATIVE_SOLVE_FIELDS | FINISH_GN_FIELDS | MATERIAL_FIELDS | SCENE_POLICY_FIELDS
        self.assertEqual(
            declared,
            accounted,
            f"GroomConfig drift — extra={sorted(declared - accounted)}, missing={sorted(accounted - declared)}",
        )

    def test_facial_abi_and_property_defaults(self):
        cls = abi.MtgFacialGroomConfig
        self.assertEqual((C.sizeof(cls), C.alignment(cls)), (112, 8))
        self.assertEqual([getattr(cls, name).offset for name, _ in cls._fields_],
                         [*range(0, 92, 4), 96, 104])
        self.assertEqual(C.sizeof(abi.MtgOutputGroom), 544)
        self.assertEqual(abi.verify_layout(), 101)
        defaults = GroomConfig()
        self.assertEqual(defaults.groom_mode, 'HEAD_HAIR')
        self.assertEqual(defaults.facial_preset, 'SHORT_BEARD')
        self.assertTrue(defaults.facial_auto_scale)
        self.assertEqual(defaults.facial_up_axis, 'POS_Z')
        props = ast.parse((ADDON_DIR / 'properties.py').read_text(encoding='utf-8'))
        group = next(n for n in props.body if isinstance(n, ast.ClassDef) and n.name == 'AnyHairSettings')
        declarations = {n.target.id: n.annotation for n in group.body if isinstance(n, ast.AnnAssign)}
        for field in dataclasses.fields(defaults):
            if field.name == 'groom_mode' or field.name.startswith('facial_'):
                value = next(k.value for k in declarations[field.name].keywords if k.arg == 'default')
                self.assertEqual(ast.unparse(value), f'GroomConfig.{field.name}')
        for name in ('facial_base_mesh', 'facial_collider_mesh'):
            self.assertEqual(declarations[name].func.id, 'PointerProperty')
        cfg = abi.make_facial_config(defaults, .01)
        self.assertEqual((cfg.struct_size, cfg.version, cfg.preset, cfg.flags), (112, 1, 2, 0))
        self.assertEqual((cfg.forward_axis, cfg.up_axis, cfg.auto_scale_normalize), (0, 5, 1))
        self.assertEqual((cfg.guide_count, cfg.render_count, cfg.points_per_curve), (0, 0, 0))
        self.assertEqual((cfg.manual_scale_mult, *cfg.reserved), (1., 0, 0))
        raw = dataclasses.replace(defaults, facial_auto_scale=False, facial_scale_mult=2., auto_budget=False,
                                  facial_preset='LONG_BEARD', facial_topology_mode='CLOSED_VOLUME')
        cfg = abi.make_facial_config(raw, .01)
        self.assertAlmostEqual(cfg.manual_scale_mult, .02)
        self.assertEqual((cfg.preset, cfg.flags, cfg.render_count, cfg.points_per_curve), (4, 2, 64000, 32))
        with self.assertRaises(ValueError):
            abi.make_facial_config(dataclasses.replace(raw, facial_forward_axis='NEG_Z'), 1.)

    def test_facial_presets_keep_rna_ids_and_v1_payloads(self):
        self.assertEqual([(item[0], item[-1]) for item in FACIAL_PRESET_ITEMS],
                         [('STUBBLE', 0), ('SCRUFFY', 4), ('SHORT_BEARD', 1), ('FULL_BEARD', 2), ('LONG_BEARD', 3)])
        for preset, native in [('STUBBLE', 1), ('SCRUFFY', 2), ('SHORT_BEARD', 2), ('FULL_BEARD', 3), ('LONG_BEARD', 4)]:
            with self.subTest(preset=preset):
                cfg = GroomConfig(groom_mode='FACIAL_HAIR', facial_preset=preset)
                raw = abi.make_facial_config(cfg, 1.)
                self.assertEqual((raw.version, raw.struct_size, raw.preset), (1, 112, native))
                expected = ((.78, .88, 1.14, .74, .35, .35, .90) if preset == 'SCRUFFY' else
                            (1., 1., 1., .52, .28, .32, .80))
                np.testing.assert_array_equal([raw.length_scale, raw.density_scale, raw.width_scale,
                                               raw.clump_strength, raw.frizz_strength, raw.curl_strength,
                                               raw.edge_feather], np.asarray(expected, np.float32))
        cfg = GroomConfig(facial_preset='SCRUFFY', facial_length_scale=2., facial_density_scale=.5,
                          facial_width_scale=2., facial_clump_strength=.52, facial_frizz_strength=0.)
        for _ in range(2):  # Replanning and solving must not compound the multipliers.
            raw = abi.make_facial_config(cfg, 1.)
            np.testing.assert_allclose([raw.length_scale, raw.density_scale, raw.width_scale,
                                        raw.clump_strength, raw.frizz_strength], [1.56, .44, 2.28, .52, 0.])
        with self.assertRaisesRegex(ValueError, 'width'):
            abi.make_facial_config(dataclasses.replace(cfg, facial_width_scale=16.), 1.)

    def test_head_hair_style_presets_and_live_control_defaults(self):
        from any_hair.core.types import HAIR_STYLE_PRESET_DEFAULTS
        cfg = GroomConfig()
        self.assertEqual(cfg.hair_style_preset, "DEFAULT")
        self.assertEqual((cfg.hair_tip_taper, cfg.hair_frizz_wave), (.5, 0.))
        self.assertEqual((cfg.hair_root_shadow, cfg.hair_color_contrast, cfg.hair_saturation,
                          cfg.hair_lock_variation), (.5, .5, 1., .25))
        self.assertEqual(HAIR_STYLE_PRESET_DEFAULTS["REALISTIC_FINE"], {
            "root_radius_mm": .055, "tip_radius_mm": .012, "gn_children": 3, "gn_clump_factor": .28,
            "gn_flyaway_strength": .36, "roughness": .26, "radial_roughness": .28, "coat": .14,
            "hair_tip_taper": .60, "hair_frizz_wave": .12, "hair_root_shadow": .58,
            "hair_color_contrast": .56, "hair_saturation": 1.06, "hair_lock_variation": .35})
        self.assertEqual(HAIR_STYLE_PRESET_DEFAULTS["TOUSLED"]["hair_frizz_wave"], .38)
        source = (ADDON_DIR / "core" / "groom_setup.py").read_text(encoding="utf-8")
        finish = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "_modifiers")
        self.assertIn("finish_allowance", ast.unparse(finish))
        self.assertIn("turn_allowance", ast.unparse(finish))
        self.assertIn("head_hair", ast.unparse(finish))
        self.assertIn("if not facial", source)

    def test_facial_live_controls_are_non_solver_fields(self):
        cfg = GroomConfig(groom_mode='FACIAL_HAIR')
        defaults = dict(facial_tip_taper=.5, facial_stray_amount=1., facial_crevice_shadow=.55,
                        facial_color_contrast=.5, facial_lock_variation=.65)
        source = (ADDON_DIR / 'properties.py').read_text(encoding='utf-8')
        group = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'AnyHairSettings')
        props = {n.target.id: n.annotation for n in group.body if isinstance(n, ast.AnnAssign)}
        to_config = next(n for n in group.body if isinstance(n, ast.FunctionDef) and n.name == 'to_config')
        forwarded = {arg.arg: ast.unparse(arg.value) for arg in to_config.body[0].value.keywords}
        for name, value in defaults.items():
            self.assertEqual(getattr(cfg, name), value)
            kw = {arg.arg: arg.value for arg in props[name].keywords}
            self.assertEqual((ast.literal_eval(kw['min']), ast.literal_eval(kw['max'])), (0., 1.))
            self.assertIn('update', kw)
            self.assertEqual(forwarded[name], 'self.' + name)
        edited = dataclasses.replace(cfg, **dict.fromkeys(defaults, 0.))
        self.assertEqual(bytes(abi.make_facial_config(cfg, 1.)), bytes(abi.make_facial_config(edited, 1.)))
        tree = ast.parse((ADDON_DIR / 'core' / 'groom_setup.py').read_text(encoding='utf-8'))
        funcs = {n.name: ast.unparse(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
        for token in ('Tip Taper', 'Stray Amount', 'volume_layer', 'flyaway_key', 'GeometryNodeSplineParameter'):
            self.assertIn(token, funcs['_facial_finish'])
        self.assertIn('Tip Taper', funcs['_modifiers'])
        self.assertIn('Frizz / Wave', funcs['_modifiers'])
        self.assertIn('if head_hair', funcs['_modifiers'])

    def test_live_facial_updates_are_targeted_and_do_not_solve(self):
        from unittest.mock import Mock

        tree = ast.parse((ADDON_DIR / 'operators.py').read_text(encoding='utf-8'))
        helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'update_facial_look')
        groom = {'mode': 'HEAD_HAIR'}
        mod = SimpleNamespace(node_group=object())
        shader, finish = Mock(), Mock()
        ns = dict(GROOM_MODE_KEY='mode', resolve_active_groom=lambda ctx: groom, find_finish_modifier=lambda obj: mod,
                  apply_hair_shader=shader, set_finish_modifier_input=finish)
        exec(compile(ast.Module(body=[helper], type_ignores=[]), '<live_facial>', 'exec'), ns)
        update = ns['update_facial_look']
        ctx = SimpleNamespace(view_layer=object())
        cfg = GroomConfig(groom_mode='FACIAL_HAIR')
        settings = SimpleNamespace(output_mode='CURVES', groom_mode=cfg.groom_mode, shader_mode='SOURCE_TEXTURE',
                                   to_config=lambda: cfg)
        update(settings, ctx)
        update(settings, ctx, socket='Tip Taper', value=.4)
        shader.assert_not_called()
        finish.assert_not_called()
        groom['mode'] = 'FACIAL'
        update(settings, ctx, socket='Stray Amount', value=.3)
        finish.assert_called_once_with(mod, 'Stray Amount', .3, context=ctx)
        shader.assert_not_called()
        update(settings, ctx)
        settings.shader_mode = 'KEEP'
        update(settings, ctx)
        shader.assert_called_once_with(groom, cfg)

    def test_hidden_facial_proxy_policy(self):
        # Execute only the standalone policy helper without importing bpy.
        source = (ADDON_DIR / 'core' / 'groom_setup.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_scalp_visibility')
        namespace = {}
        exec(compile(ast.Module(body=[helper], type_ignores=[]), '<scalp_policy>', 'exec'), namespace)
        proxy = SimpleNamespace(hide_viewport=False, hide_render=False)
        namespace['_scalp_visibility'](proxy, facial=True)
        self.assertTrue(proxy.hide_viewport and proxy.hide_render)
        cap = SimpleNamespace(hide_viewport=False, hide_render=False)
        namespace['_scalp_visibility'](cap, facial=False)
        self.assertTrue(cap.hide_viewport)
        self.assertFalse(cap.hide_render)

    def test_facial_stations_and_surface_hold(self):
        stations = np.array([0, .1, .7, 1, 0, .2, .5, 1], np.float32)
        offsets = np.array([0, 4, 8], np.int32)
        bind, hold = abi.facial_dynamics_fields(stations, offsets)
        self.assertIs(bind, stations)
        np.testing.assert_array_equal(hold[[0, 1, 3, 4, 7]], [1, 1, 0, 1, 0])
        self.assertTrue(np.all(np.diff(hold.reshape(2, 4), axis=1) <= 0))
        with self.assertRaises(ValueError):
            abi.facial_dynamics_fields(np.array([0, .8, .2, 1], np.float32), offsets[:2])

    def test_facial_source_texture_preserves_reflectance_without_head_change(self):
        source = (ADDON_DIR / 'core' / 'groom_setup.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        build = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name == 'build_or_update_hair_material')
        facial = next(n for n in ast.walk(build) if isinstance(n, ast.If)
                      and isinstance(n.test, ast.Name) and n.test.id == 'facial'
                      and any(isinstance(call, ast.Call) and
                              ast.get_source_segment(source, call.func) == 'g.node' and
                              any(isinstance(arg, ast.Constant) and arg.value == 'ShaderNodeHueSaturation'
                                  for arg in call.args)
                              for stmt in n.body for call in ast.walk(stmt)))
        facial_body = '\n'.join(ast.get_source_segment(source, node) for node in facial.body)
        head_body = '\n'.join(ast.get_source_segment(source, node) for node in facial.orelse)
        self.assertIn('ShaderNodeHueSaturation', facial_body)
        self.assertIn('volume_depth', facial_body)
        self.assertIn('inner_ao', facial_body)
        self.assertIn('strand_random', facial_body)
        self.assertIn('config.color_variation', facial_body)
        self.assertIn('source_color_reference', ast.get_source_segment(source, build))
        for token in ('lock_id', 'ShaderNodeTexWhiteNoise'):
            self.assertIn(token, facial_body)
        for token in ('parent_lock_id', 'config.radial_roughness',
                      'config.coat', 'white_guard', 'macro_tone', 'pivot - width', 'pivot + width',
                      'facial_crevice_shadow', 'facial_color_contrast', 'facial_lock_variation'):
            self.assertIn(token, facial_body)
            self.assertNotIn(token, head_body)
        for token in ('base_abs = .105', 'depth_gain = .140', '_native_cavity_mask'):
            self.assertIn(token, head_body)
            self.assertNotIn(token, facial_body)

        # Read the actual graph operands, ignoring node editor coordinates.
        ops = {n.targets[0].id: n.value.args for stmt in facial.body for n in ast.walk(stmt)
               if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
               and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == 'g.math'}
        self.assertEqual(ast.literal_eval(ops['missing'][0]), 'LESS_THAN')
        self.assertEqual(ast.literal_eval(ops['macro_id'][0]), 'MAXIMUM')
        shares = [ast.literal_eval(ops[key][4]) for key in ('macro_tone', 'lock_tone', 'tone')]
        self.assertAlmostEqual(sum(shares), 1.)
        self.assertGreater(shares[0], shares[1] + shares[2])
        self.assertEqual(ast.unparse(ops['tone'][3]), 'strand_random')
        self.assertEqual(ast.literal_eval(ops['depth'][0]), 'POWER')
        self.assertEqual(ast.literal_eval(ops['depth'][4]), 1.35)

        # Exercise the actual material calibration without bpy or a render.
        scalars = [stmt for stmt in facial.body if isinstance(stmt, ast.Assign)
                   and isinstance(stmt.targets[0], ast.Name)
                   and stmt.targets[0].id in {'luma', 'pivot', 'white_guard', 'contrast', 'variation', 'shadow', 'strength'}]
        policy = compile(ast.Module(body=scalars, type_ignores=[]), '<facial_tone>', 'exec')
        for reference, white in (((.18, .12, .09), False), ((.95, .91, .86), True)):
            ns = dict(np=np, reference=reference, config=GroomConfig(color_variation=.4))
            exec(policy, ns)
            self.assertAlmostEqual(ns['pivot'], np.dot(reference, (.2126, .7152, .0722)))
            self.assertEqual(ns['white_guard'], float(white))
            self.assertEqual(ns['variation'] > 0, not white)
            self.assertEqual(ns['contrast'] > 0, not white)
            self.assertEqual(ns['contrast'], 0. if white else .26)
            self.assertEqual(ns['variation'], 0. if white else .96)
            for name, coefficients in [('depth_light', (.70, .24)), ('ao_light', (.72, .28))]:
                self.assertEqual(ast.literal_eval(ops[name][0]), 'MULTIPLY_ADD')
                actual = tuple(eval(compile(ast.Expression(arg), '<light>', 'eval'), ns) for arg in ops[name][4:])
                self.assertEqual(actual, coefficients)
            for value in (0., 1.):
                ns['config'] = GroomConfig(color_variation=.4, facial_color_contrast=value,
                                           facial_lock_variation=value, facial_crevice_shadow=value)
                exec(policy, ns)
                self.assertEqual(ns['strength'], 1.25 if value else 0.)
                if white or not value:
                    self.assertEqual((ns['contrast'], ns['variation']), (0., 0.))
                else:
                    self.assertGreater(ns['contrast'], .26)
                    self.assertGreater(ns['variation'], .96)

    def test_native_bridge_attribute_contract(self):
        self.assertEqual(abi.MTG_ABI_VERSION, 101)
        self.assertEqual(abi.verify_layout(), 101)
        self.assertEqual(abi._CURVE_FORMAT["root_uv"], ("surface_uv_coordinate", "FLOAT2", 2))
        self.assertEqual(abi._CURVE_FORMAT["root_triangle"], ("xpbd_root_triangle", "INT", 1))
        self.assertEqual(abi._CURVE_FORMAT["root_barycentric"], ("xpbd_root_barycentric", "FLOAT_VECTOR", 3))
        self.assertEqual(abi._CURVE_FORMAT["volume_depth"], ("curve_volume_depth", "FLOAT", 1))
        self.assertEqual(abi._CURVE_FORMAT["feather_tip"], ("feather_tip", "BOOLEAN", 1))
        self.assertEqual(abi._POINT_FORMAT["source_color_rgba"], ("source_color", "FLOAT_COLOR", 4))
        self.assertEqual(abi._POINT_FORMAT["clump_offset_xyz"], ("clump_offset", "FLOAT_VECTOR", 3))
        self.assertEqual(abi._POINT_FORMAT["surf_normal_xyz"], ("surf_normal", "FLOAT_VECTOR", 3))
        self.assertEqual(abi.ATTR_XPBD_BIND_U, "xpbd_bind_u")


class GroomProcessingTests(unittest.TestCase):
    def test_uv_free_facial_skin_snapshot_is_opt_in(self):
        class Rows(list):
            def foreach_get(self, field, target):
                target[:] = np.asarray([getattr(row, field) for row in self]).ravel()

        class Layers(list):
            active = None

        members = [SimpleNamespace(group=0, weight=1.)]
        verts = Rows(SimpleNamespace(co=co, groups=members if i < 3 else []) for i, co in enumerate(
            [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]))
        faces = Rows([SimpleNamespace(vertices=(0, 1, 2), loops=(0, 1, 2), polygon_index=0),
                      SimpleNamespace(vertices=(0, 2, 3), loops=(3, 4, 5), polygon_index=1)])
        data = SimpleNamespace(vertices=verts, loop_triangles=faces, calc_loop_triangles=lambda: None, uv_layers=Layers())
        skin = SimpleNamespace(name='Skin', data=data, matrix_world=np.diag([-1., 1., 1., 1.]),
                               vertex_groups={'beard': SimpleNamespace(index=0)})
        skin.evaluated_get = lambda deps: skin
        with self.assertRaisesRegex(ValueError, 'UV layer'):
            abi.MeshSnapshot(None, skin, explicit_scalp=True)
        snapshot = abi.MeshSnapshot(None, skin, explicit_scalp=True, require_scalp_uv=False, scalp_vertex_group='beard')
        self.assertFalse(snapshot.data.triangle_uv)
        self.assertIsNone(snapshot.scalp_binding.uv_layer_name)
        self.assertTrue(snapshot.scalp_binding.reflected)
        np.testing.assert_array_equal(snapshot.face_mask, [1, 0])
        np.testing.assert_array_equal(snapshot.scalp_binding.eval_tri_verts, [[2, 1, 0], [3, 2, 0]])

    def test_facial_solve_shares_origin_and_releases_on_consumer_failure(self):
        origin = np.array([2.**26, 0., 0.])
        mesh = abi.MtgInputMesh(struct_size=C.sizeof(abi.MtgInputMesh), abi_version=101)
        source = SimpleNamespace(data=mesh, origin=origin)
        binding = object()
        base = SimpleNamespace(data=mesh, scalp_binding=binding, face_mask=None)
        collider = SimpleNamespace(data=mesh)
        memory = C.create_string_buffer(b'{"solver_mode":"facial"}')
        freed = []

        def native(source_ptr, cfg_ptr, out_ptr):
            cfg = C.cast(cfg_ptr, C.POINTER(abi.MtgFacialGroomConfig)).contents
            self.assertTrue(cfg.base_mesh.contents.mesh and cfg.collider_mesh)
            self.assertEqual(cfg.base_mesh.contents.flags, abi.MTG_SCALP_FLAG_FLIP_NORMALS)
            out = C.cast(out_ptr, C.POINTER(abi.MtgOutputGroom)).contents
            out.owner = 1
            out.stats_json = C.cast(memory, C.POINTER(C.c_char))
            out.stats_json_byte_count = len(memory.value)
            return 0

        fake = SimpleNamespace(mtg_solve_facial_groom_v1=native, mtg_free_groom=freed.append)
        context = SimpleNamespace(evaluated_depsgraph_get=lambda: None,
                                  scene=SimpleNamespace(unit_settings=SimpleNamespace(scale_length=1.)))
        objects = [SimpleNamespace(type='MESH', name=name) for name in ('beard', 'base', 'collider')]
        with patch.object(abi, 'load_library', return_value=fake), patch.object(
                abi, 'MeshSnapshot', side_effect=[source, base, collider]) as snapshots:
            with self.assertRaisesRegex(RuntimeError, 'consumer'):
                with abi.solve_facial(context, objects[0], GroomConfig(), base_object=objects[1],
                                      base_flip_normals=True, collider_object=objects[2]) as out:
                    self.assertIs(out.scalp_binding, binding)
                    self.assertIs(out.origin, origin)
                    self.assertFalse(freed)
                    raise RuntimeError('consumer')
            self.assertEqual(len(freed), 1)
            self.assertTrue(snapshots.call_args_list[0].kwargs['center_origin'])
            for call in snapshots.call_args_list[1:]:
                self.assertIs(call.kwargs['origin'], origin)

    def test_snapshot_rebases_before_float32_narrowing(self):
        class MeshCollection(list):
            def foreach_get(self, field, target):
                target[:] = np.asarray([getattr(row, field) for row in self]).ravel()

        def mesh(translation, reflected=False):
            matrix = np.eye(4)
            matrix[:3, 3] = translation
            matrix[0, 0] = -1. if reflected else 1.
            vertices = MeshCollection(SimpleNamespace(co=co) for co in [(0, 0, 0), (.125, 0, 0), (0, .25, 0)])
            triangles = MeshCollection([SimpleNamespace(vertices=(0, 1, 2))])
            obj = SimpleNamespace(name='Fixture', matrix_world=matrix,
                                  data=SimpleNamespace(vertices=vertices, loop_triangles=triangles,
                                                       calc_loop_triangles=lambda: None))
            obj.evaluated_get = lambda deps: obj
            return obj

        far = np.array([2.**28, -2.**28, 2.**28])
        legacy = abi.MeshSnapshot(None, mesh(far), geometry_only=True)
        source = abi.MeshSnapshot(None, mesh(far), geometry_only=True, center_origin=True)
        head = abi.MeshSnapshot(None, mesh(far + [32, 0, 0], reflected=True), geometry_only=True,
                                origin=source.origin)
        xyz = lambda snap: abi._view(snap.data.positions_xyz, 3, 3)
        np.testing.assert_equal(xyz(legacy), np.tile(far, (3, 1)))
        np.testing.assert_equal(source.origin, far)
        np.testing.assert_equal(xyz(source), [[0, 0, 0], [.125, 0, 0], [0, .25, 0]])
        np.testing.assert_equal(xyz(head), [[32, 0, 0], [31.875, 0, 0], [32, .25, 0]])
        np.testing.assert_equal(abi._view(head.data.triangle_indices, 1, 3), [[2, 1, 0]])

    def test_chunked_hold_matches_original_and_borrows_valid_stations(self):
        rng = np.random.default_rng(721)
        lengths = np.array([5, 8, 7, 10, 6])
        offsets = np.r_[0, np.cumsum(lengths)]
        first, tip = offsets[:-1], offsets[1:] - 1
        points = (rng.standard_normal((offsets[-1], 3)) * .0005).astype(np.float32)
        station = np.concatenate([np.linspace(0, 1, n, dtype=np.float32) for n in lengths])
        gather_end = np.array([2, 5, 3, 5, 2])
        regions = np.array([2, 4, 0, 1, 3])
        emergence = .003
        dx = np.diff(points, axis=0)
        edge = np.r_[np.float32(0), np.sqrt(np.einsum('ij,ij->i', dx, dx))]
        edge[first] = 0.
        distance = np.cumsum(edge, dtype=np.float64)
        for boundaries, through in ((None, False), (gather_end, False), (gather_end, True)):
            start = distance[first]
            width = emergence
            if boundaries is not None:
                gather = distance[first + boundaries]
                if through:
                    start = gather
                    width = np.maximum(1e-8, np.minimum(emergence, .4 * (distance[tip] - gather)))
                else:
                    prefix = gather - start
                    start = start + .52 * prefix
                    width = np.maximum(emergence, .68 * prefix)
            t = np.clip((distance - np.repeat(start, lengths)) /
                        (width if boundaries is None else np.repeat(width, lengths)), 0., 1.)
            expected = (1. - t**3 * (10. + t * (-15. + 6. * t))).astype(np.float32)
            expected[np.repeat(np.isin(regions, (0, 1)), lengths)] = 1.
            with patch.object(abi, '_HOLD_BATCH_POINTS', 12):
                bind, actual = abi.dynamics_fields(station, offsets, regions, points, has_mount=True,
                                                   emergence_length=emergence, scalp_gather_end=boundaries,
                                                   hold_through_emergence=through, reuse_station=True)
            self.assertTrue(np.shares_memory(station, bind))
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
            if through:
                np.testing.assert_equal(actual[first + boundaries], np.ones(len(first)))
        malformed = station.copy()
        malformed[first] = -1.
        malformed[tip] = 2.
        bind, _ = abi.dynamics_fields(malformed, offsets, regions, points, has_mount=False,
                                      emergence_length=emergence, reuse_station=True)
        self.assertFalse(np.shares_memory(malformed, bind))
        np.testing.assert_array_equal(bind, station)

    def test_ue_cubic_chord_error_and_gather_attributes(self):
        xyz = np.array([[0, 0, 0], [1, 2, 0], [2, 3, 0], [3, -1, 1], [4, 0, 0]], dtype=float)
        controls = np.column_stack((xyz, [.02, .025, .035, .015, .01], xyz / 5. + .2))
        # Independent Cox-de Boor basis at dense parameters, including the
        # Greville parameter of CV 3 (the penultimate control here).
        knots = [0, 0, 0, 0, 1, 2, 2, 2, 2]
        def basis(i, degree, u):
            if not degree:
                return float(knots[i] <= u < knots[i + 1])
            a, b = knots[i + degree] - knots[i], knots[i + degree + 1] - knots[i + 1]
            return ((u - knots[i]) / a * basis(i, degree - 1, u) if a else 0.) + (
                (knots[i + degree + 1] - u) / b * basis(i + 1, degree - 1, u) if b else 0.)
        def evaluate(u):
            return np.array([basis(i, 3, u) for i in range(len(controls))]) @ controls

        tolerance = .001
        actual = ue._tessellate_cubic(controls, 3, tolerance)
        np.testing.assert_equal(actual[[0, -1]], controls[[0, -1]])
        # CV 3's knots are [1, 2, 2], so this is an interior span split.
        gather = evaluate(5. / 3.)
        nearest = np.linalg.norm(actual[:, :3] - gather[:3], axis=1).argmin()
        np.testing.assert_allclose(actual[nearest], gather, atol=1e-14, rtol=0.)
        target = np.array([evaluate(u)[:3] for u in np.linspace(0., 2., 513, endpoint=False)])
        start = actual[:-1, :3]
        segments = np.diff(actual[:, :3], axis=0)
        delta = target[:, None, :] - start
        t = np.clip((delta * segments).sum(axis=-1) / (segments**2).sum(axis=-1), 0., 1.)
        self.assertLessEqual(np.linalg.norm(delta - t[..., None] * segments, axis=-1).min(axis=1).max(), tolerance)
        straight = np.column_stack((np.arange(8), np.zeros((8, 2)), np.full((8, 4), .15)))
        linear = ue._tessellate_cubic(straight, 2, tolerance)
        self.assertLessEqual(len(linear), len(straight))
        np.testing.assert_equal(linear[[0, -1]], straight[[0, -1]])


try:
    import bpy
except ImportError:
    bpy = None


@unittest.skipUnless(bpy is not None, 'requires Blender')
class BlenderGroomProcessingTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_live_targets_and_shrinkwrap_units(self):
        from any_hair import operators
        from any_hair.core import groom_setup as setup
        context = bpy.context

        def obj(name, registry):
            result = bpy.data.objects.new(name, registry.new(name))
            context.collection.objects.link(result)
            return result

        head = obj('Head', bpy.data.meshes)
        head.scale = (2., 2., 2.)
        cap = obj('Cap', bpy.data.meshes)
        cap['is_groom_scalp'] = True
        groom = obj('Render', bpy.data.hair_curves)
        groom['any_hair_generated'] = True
        groom.parent = cap
        cards = obj('Cards', bpy.data.meshes)
        cards['any_hair_cards'] = True
        context.view_layer.objects.active = head
        context.view_layer.update()
        self.assertIsNone(operators.resolve_active_groom(context))
        self.assertIsNone(operators.resolve_active_cards(context))
        context.view_layer.objects.active = cap
        self.assertEqual(operators.resolve_active_groom(context), groom)
        context.view_layer.objects.active = cards
        self.assertEqual(operators.resolve_active_cards(context), cards)
        self.assertIsNone(operators.resolve_active_groom(context))
        context.scene.unit_settings.scale_length = .01
        setup.attach_scalp_shrinkwrap(cap, head, .5)
        self.assertAlmostEqual(cap.modifiers[0].offset, .025)
        cap['groom_mm_world'] = .004
        setup.attach_scalp_shrinkwrap(cap, head, .5)
        self.assertAlmostEqual(cap.modifiers[0].offset, .001)

    def test_chiang_facial_lock_tone_does_not_leak_to_head(self):
        from any_hair.core import groom_setup as setup

        data = bpy.data.hair_curves.new('Shader probes')
        data.add_curves([4])
        data.attributes.new('lock_id', 'INT', 'CURVE')
        data.attributes.new('inner_ao', 'FLOAT', 'POINT')
        data.attributes.new('volume_depth', 'FLOAT', 'POINT')
        data.attributes.new('source_color', 'FLOAT_COLOR', 'POINT')
        groom = bpy.data.objects.new('Shader probe', data)
        groom['detected_front_axis'] = 'NEG_Y'
        for facial, variation in ((True, .4), (True, 0.), (False, .4)):
            groom[setup.GROOM_MODE_KEY] = 'FACIAL' if facial else 'HEAD_HAIR'
            cfg = GroomConfig(shader_mode='SOURCE_TEXTURE', color_variation=variation,
                              radial_roughness=.40, coat=.25)
            nodes = setup.build_or_update_hair_material(groom, cfg).node_tree.nodes
            hair = next(n for n in nodes if n.bl_idname == 'ShaderNodeBsdfHairPrincipled')
            self.assertAlmostEqual(hair.inputs['Radial Roughness'].default_value, .32 if facial else .40)
            self.assertAlmostEqual(hair.inputs['Coat'].default_value, .325 if facial else .25)
            self.assertAlmostEqual(hair.inputs['Roughness'].default_value, cfg.roughness)
            noise = [n for n in nodes if n.bl_idname == 'ShaderNodeTexWhiteNoise']
            self.assertEqual(len(noise), int(facial and variation > 0))
            if noise:
                self.assertEqual(noise[0].noise_dimensions, '1D')
                self.assertEqual(noise[0].inputs['W'].links[0].from_node.attribute_name, 'lock_id')
                self.assertTrue(noise[0].outputs['Value'].is_linked)
            if facial:
                hsv = next(n for n in nodes if n.bl_idname == 'ShaderNodeHueSaturation')
                self.assertAlmostEqual(hsv.inputs['Saturation'].default_value, 1.16)
                self.assertEqual(hsv.inputs['Color'].links[0].from_node.attribute_name, 'source_color')

        # Modern facial curves have both IDs. Trace the connected nodes to
        # distinguish two useful hashes from unused attribute readers.
        data.attributes.new('parent_lock_id', 'INT', 'CURVE')
        cfg = GroomConfig(shader_mode='SOURCE_TEXTURE', color_variation=.4)
        for facial, reference, hashes in ((True, (.18, .12, .09), 2),
                                          (True, (.94, .91, .90), 0),
                                          (False, (.18, .12, .09), 0)):
            groom[setup.GROOM_MODE_KEY] = 'FACIAL' if facial else 'HEAD_HAIR'
            groom['source_color_reference'] = reference
            nodes = setup.build_or_update_hair_material(groom, cfg).node_tree.nodes
            hair = next(n for n in nodes if n.bl_idname == 'ShaderNodeBsdfHairPrincipled')
            pending = [hair.inputs['Color'].links[0].from_node]
            connected = set()
            while pending:
                node = pending.pop()
                if node in connected:
                    continue
                connected.add(node)
                pending.extend(link.from_node for socket in node.inputs for link in socket.links)
            attrs = {n.attribute_name for n in connected if n.bl_idname == 'ShaderNodeAttribute'}
            self.assertEqual(attrs & {'parent_lock_id', 'lock_id'}, {'parent_lock_id', 'lock_id'} if hashes else set())
            self.assertEqual(sum(n.bl_idname == 'ShaderNodeTexWhiteNoise' for n in connected), hashes)
            if facial:
                ramp = next(n for n in connected if n.bl_idname == 'ShaderNodeMapRange')
                self.assertEqual(ramp.interpolation_type, 'SMOOTHERSTEP')
                source = ramp.inputs['Value'].links[0].from_node
                self.assertEqual(source.operation, 'DOT_PRODUCT' if hashes else 'MULTIPLY_ADD')

    def test_head_hair_shader_controls_are_identity_detented_and_facial_isolated(self):
        from any_hair.core import groom_setup as setup

        data = bpy.data.hair_curves.new("Live source controls")
        data.add_curves([4])
        data.attributes.new("inner_ao", "FLOAT", "POINT")
        data.attributes.new("volume_depth", "FLOAT", "POINT")
        data.attributes.new("source_color", "FLOAT_COLOR", "POINT")
        data.attributes.new("lock_id", "INT", "CURVE")
        groom = bpy.data.objects.new("Live source controls", data)
        groom[setup.GROOM_MODE_KEY] = "HEAD_HAIR"
        groom["detected_front_axis"] = "NEG_Y"
        groom["groom_head_center"] = (0., 0., 0.)
        groom["groom_head_radius"] = .1
        defaults = GroomConfig(shader_mode="SOURCE_TEXTURE")
        baseline = setup.build_or_update_hair_material(groom, defaults).node_tree.nodes
        self.assertFalse(any(n.label in {"Live source hair saturation", "Stable head hair lock ID"} for n in baseline))
        custom = GroomConfig(shader_mode="SOURCE_TEXTURE", hair_saturation=1.1, hair_color_contrast=.7,
                             hair_root_shadow=.7, hair_lock_variation=.6)
        nodes = setup.build_or_update_hair_material(groom, custom).node_tree.nodes
        self.assertTrue(any(n.label == "Live source hair saturation" for n in nodes))
        self.assertTrue(any(n.label == "Stable head hair lock ID" for n in nodes))
        groom[setup.GROOM_MODE_KEY] = "FACIAL"
        facial = setup.build_or_update_hair_material(groom, custom).node_tree.nodes
        self.assertFalse(any(n.label in {"Live source hair saturation", "Stable head hair lock ID"} for n in facial))

    def test_head_hair_finish_identity_and_distal_frizz_root_hold(self):
        from any_hair.core import groom_setup as setup

        data = bpy.data.hair_curves.new("Head finish wave")
        data.add_curves([9])
        data.set_types(type="POLY")
        path = np.zeros((9, 3), np.float32)
        path[:, 0] = np.arange(9) * .004
        data.position_data.foreach_set("vector", path.ravel())
        for name, values in (("surf_normal", np.tile((0., 0., 1.), (9, 1))),
                             ("clump_offset", np.zeros((9, 3), np.float32)),
                             ("finish_allowance", np.full(9, .01, np.float32)),
                             ("radius", np.full(9, .0001, np.float32)),
                             ("flyaway_key", np.full(9, .37, np.float32))):
            values = np.asarray(values, np.float32)
            abi._attribute(data, name, "POINT", "FLOAT_VECTOR" if values.ndim == 2 else "FLOAT", values)
        groom = bpy.data.objects.new("Head finish wave", data)
        bpy.context.collection.objects.link(groom)
        groom[setup.GROOM_MODE_KEY] = "HEAD_HAIR"
        mod = setup._modifiers(groom, GroomConfig(), 1., [], launch_distance=.008)
        self.assertEqual(setup.get_finish_modifier_input(mod, "Tip Taper"), .5)
        self.assertEqual(setup.get_finish_modifier_input(mod, "Frizz / Wave"), 0.)

        def evaluated():
            bpy.context.view_layer.update()
            result = groom.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            return abi._read(result.position_data, "vector", 3, np.float32).reshape(-1, 9, 3)

        identity = evaluated()
        setup.set_finish_modifier_input(mod, "Frizz / Wave", .9)
        waved = evaluated()
        np.testing.assert_array_equal(waved[:, 0], identity[:, 0])
        np.testing.assert_array_equal(waved[0], path)
        self.assertGreater(float(np.max(np.abs(waved[1:, 2:] - identity[1:, 2:]))), 0.)

    def test_rebased_direct_binding_preserves_reflected_scalp_pins(self):
        from any_hair.core import groom_setup as setup

        surface_mesh = bpy.data.meshes.new('Binding mesh')
        surface_mesh.from_pydata([(0, 0, 0), (.125, 0, 0), (0, .25, 0)], [], [(0, 1, 2)])
        surface_mesh.uv_layers.new().uv.foreach_set('vector', np.array([0, 0, 1, 0, 0, 1], np.float32))
        surface = bpy.data.objects.new('Binding surface', surface_mesh)
        bpy.context.collection.objects.link(surface)
        surface.location = (2.**28, -2.**28, 2.**28)
        surface.rotation_euler = (.11, .22, -.3)
        surface.scale = (-1., 1., 1.)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        out = abi.MtgOutputGroom(curve_count=2, point_count=8)
        out.stats.guide_curve_count = 1
        out.scalp.triangle_count = 1
        out.origin = np.array(surface.location, np.float64)
        snapshot = abi.MeshSnapshot(deps, surface, explicit_scalp=True, origin=out.origin)
        out.scalp_binding = snapshot.scalp_binding
        weights = np.array([.5, .375, .125], dtype=np.float32)
        skin = abi._view(snapshot.data.positions_xyz, 3, 3)[snapshot.scalp_binding.eval_tri_verts[0]]
        root = weights @ skin
        path = (root + np.arange(4)[:, None] * [0, 0, .015]).astype(np.float32)
        for field, values, ptr in (
            ('offsets', np.array([0, 4, 8], np.int32), abi.PI),
            ('root_triangle', np.zeros(2, np.int32), abi.PI),
            ('guide_curve_index', np.zeros(2, np.int32), abi.PI),
            ('root_barycentric', np.tile(weights, (2, 1)), abi.PF),
            ('root_uv', np.tile(weights @ snapshot.scalp_binding.eval_tri_uv[0], (2, 1)), abi.PF),
        ):
            setattr(out.curves, field, snapshot.pointer(values, ptr))
        out.points.positions_xyz = snapshot.pointer(np.tile(path, (2, 1)), abi.PF)
        binding = setup._direct_binding(bpy.context, surface, out, {'explicit_scalp_face_map': [[0, 0, 1, 2]]})
        objects = []
        for row in range(2):
            data = bpy.data.hair_curves.new(str(row))
            data.add_curves([4])
            data.position_data.foreach_set('vector', path.ravel())
            abi._attribute(data, 'xpbd_root_triangle', 'CURVE', 'INT', np.zeros(1, np.int32))
            abi._attribute(data, 'xpbd_root_barycentric', 'CURVE', 'FLOAT_VECTOR', weights[None])
            obj = bpy.data.objects.new(str(row), data)
            bpy.context.collection.objects.link(obj)
            setup._write_direct_binding(obj, surface, snapshot.scalp_binding.uv_layer_name, binding, slice(row, row + 1))
            objects.append(obj)
        setup._add_direct_surface_deform(*objects, surface, [])
        for shift in (0., 64.):
            surface.location.x = float(out.origin[0] + shift)
            bpy.context.view_layer.update()
            deps = bpy.context.evaluated_depsgraph_get()
            for obj in objects:
                evaluated = obj.evaluated_get(deps)
                np.testing.assert_allclose(abi._read(evaluated.data.position_data, 'vector', 3, np.float32),
                                           path, atol=2.e-7, rtol=0.)
                np.testing.assert_equal(np.asarray(evaluated.matrix_world)[:3, 3], out.origin + [shift, 0, 0])
                np.testing.assert_equal(abi._read(obj.data.attributes['xpbd_root_barycentric'].data,
                                                  'vector', 3, np.float32), weights[None, ::-1])

    def test_ue_reads_evaluated_blender_nurbs_for_linear_export(self):
        data = bpy.data.hair_curves.new('Cubic guides')
        data.add_curves([4, 4])
        data.set_types(type='NURBS')
        points = np.array([[0, 0, 0], [1, 2, 0], [2, 2, 0], [3, 0, 0],
                           [0, 0, 1], [1, 0, 1], [2, 0, 1], [3, 0, 1]], dtype=np.float32)
        data.position_data.foreach_set('vector', points.ravel())
        for name, values, kind in (
            ('nurbs_order', [4, 4], 'INT8'), ('knots_mode', [1, 1], 'INT8'),
            ('groom_guide', [1, 1], 'INT'), ('lock_id', [0, 1], 'INT'),
            ('scalp_gather_end', [2, 2], 'INT'),
        ):
            abi._attribute(data, name, 'CURVE', kind, np.array(values, np.int32))
        abi._attribute(data, 'groom_root_uv', 'CURVE', 'FLOAT2', np.zeros((2, 2), np.float32))
        abi._attribute(data, 'groom_width', 'POINT', 'FLOAT', np.full(8, .01, np.float32))
        abi._attribute(data, 'source_color', 'POINT', 'FLOAT_COLOR', np.full((8, 4), .4, np.float32))
        guide = bpy.data.objects.new('Guides', data)
        bpy.context.collection.objects.link(guide)
        bpy.context.view_layer.update()
        guide = guide.evaluated_get(bpy.context.evaluated_depsgraph_get())
        strands = ue._read_curves(guide, guide.matrix_world, 1., is_guide=True)
        self.assertGreater(strands.cv[0], 4)
        self.assertEqual(strands.cv[1], 3)  # Two endpoints and the gather station.
        np.testing.assert_equal(strands.xyz[[0, strands.cv[0] - 1, strands.cv[0], -1]],
                                [[0, 0, 0], [0, -3, 0], [0, 0, 1], [0, -3, 1]])
        np.testing.assert_equal(strands.width, np.full(len(strands.xyz), .01, np.float32))
        np.testing.assert_equal(strands.rgb, np.full_like(strands.rgb, .4))

    def test_live_facial_finish_preserves_radii_and_filters_only_halo(self):
        from any_hair.core import groom_setup as setup

        data = bpy.data.hair_curves.new('Facial Finish probe')
        data.add_curves([4] * 6)
        data.set_types(type='POLY')
        points = np.zeros((24, 3), np.float32)
        points[:, 0] = np.tile([0., .3, .7, 1.], 6)
        points[:, 1] = np.repeat(np.arange(6), 4)
        data.position_data.foreach_set('vector', points.ravel())
        radii = np.tile(np.array([.01, .008, .005, .002], np.float32), 6)
        abi._attribute(data, 'radius', 'POINT', 'FLOAT', radii)
        abi._attribute(data, 'volume_layer', 'CURVE', 'INT', np.array([0, 1, 2, 3, 3, 3], np.int32))
        abi._attribute(data, 'flyaway_key', 'CURVE', 'FLOAT', np.array([1., 1., 1., 0., .5, 1.], np.float32))
        groom = bpy.data.objects.new('Facial Finish probe', data)
        bpy.context.collection.objects.link(groom)
        mod = setup._facial_finish(groom, GroomConfig(), [])
        self.assertEqual(setup.get_finish_modifier_input(mod, 'Tip Taper'), .5)
        self.assertEqual(setup.get_finish_modifier_input(mod, 'Stray Amount'), 1.)

        def evaluated():
            bpy.context.view_layer.update()
            curves = groom.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            return abi._read(curves.attributes['radius'].data, 'value', 1, np.float32).reshape(-1, 4)

        np.testing.assert_array_equal(evaluated().ravel(), radii)
        for amount, count in ((.5, 5), (0., 3), (1., 6)):
            setup.set_finish_modifier_input(mod, 'Stray Amount', amount)
            np.testing.assert_array_equal(evaluated().ravel(), radii[:count * 4])
        for taper, multiplier in ((0., 2.2), (1., .35), (.5, 1.)):
            setup.set_finish_modifier_input(mod, 'Tip Taper', taper)
            actual = evaluated()
            np.testing.assert_array_equal(actual[:, :2], radii.reshape(-1, 4)[:, :2])
            np.testing.assert_allclose(actual[:, -1], radii[3::4] * multiplier, rtol=1.e-6)
        np.testing.assert_array_equal(evaluated().ravel(), radii)

    def test_finish_restricts_thick_child_offsets_only_near_roots(self):
        from any_hair.core import groom_setup as setup

        data = bpy.data.hair_curves.new('Straight parent')
        data.add_curves([7])
        data.set_types(type='POLY')
        path = np.zeros((7, 3), np.float32)
        path[:, 0] = np.arange(7) * .004
        data.position_data.foreach_set('vector', path.ravel())
        for name, values in (
            ('surf_normal', np.tile(np.array([0, 0, 1], np.float32), (7, 1))),
            ('clump_offset', np.tile(np.array([0, 0, -.01], np.float32), (7, 1))),
            ('finish_allowance', np.full(7, .0004, np.float32)),
            ('radius', np.full(7, .0004, np.float32)),
        ):
            kind = 'FLOAT_VECTOR' if values.ndim == 2 else 'FLOAT'
            abi._attribute(data, name, 'POINT', kind, values)
        groom = bpy.data.objects.new('Groom', data)
        bpy.context.collection.objects.link(groom)
        setup._modifiers(groom, GroomConfig(gn_children=4, gn_radius_scale=4., gn_clump_factor=1.),
                         1., [], launch_distance=.008)
        bpy.context.view_layer.update()
        obj = groom.evaluated_get(bpy.context.evaluated_depsgraph_get())
        points = abi._read(obj.data.position_data, 'vector', 3, np.float32).reshape(4, 7, 3)
        np.testing.assert_allclose(points[0], path, atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(points[1:, :2, 2], 0., atol=1.e-7, rtol=0.)
        self.assertTrue(np.all(points[1:, 2:, 2] < -1.e-4))

    def test_huang_bsdf_model_feathered_root_cap_and_cycles_bounces(self):
        from any_hair.core import groom_setup as setup

        # 1. Verify HUANG Principled Hair BSDF selection and socket wiring.
        data = bpy.data.hair_curves.new('HuangCurves')
        data.add_curves([4])
        data.set_types(type='POLY')
        pts = np.array([[0, 0, 0], [0, 0, .02], [0, 0, .04], [0, 0, .06]], np.float32)
        data.position_data.foreach_set('vector', pts.ravel())
        groom = bpy.data.objects.new('HuangGroom', data)
        groom[setup._GROOM] = True
        bpy.context.collection.objects.link(groom)

        # Build a tiny open 3x3 proxy scalp grid attached to a fitted head marker.
        verts = [(x * .02, y * .02, 0.0) for y in range(4) for x in range(4)]
        faces = [(y * 4 + x, y * 4 + x + 1, (y + 1) * 4 + x + 1, (y + 1) * 4 + x)
                 for y in range(3) for x in range(3)]
        smesh = bpy.data.meshes.new('ProxyScalp')
        smesh.from_pydata(verts, [], faces)
        smesh.update()
        scalp = bpy.data.objects.new('ProxyScalp', smesh)
        scalp['is_groom_scalp'] = True
        scalp['any_hair_fitted_head'] = groom
        bpy.context.collection.objects.link(scalp)
        data.surface = scalp

        mat = setup.build_or_update_hair_material(
            groom, GroomConfig(shader_mode='MELANIN', hair_bsdf_model='HUANG', under_scalp_root_cap=True)
        )
        bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_HAIR_PRINCIPLED')
        self.assertEqual(bsdf.model, 'HUANG')
        self.assertAlmostEqual(bsdf.inputs['Aspect Ratio'].default_value, 0.85, places=4)
        self.assertFalse(scalp.hide_render)
        self.assertIn('root_cap_edge_fade', scalp.data.attributes)
        fade = abi._read(scalp.data.attributes['root_cap_edge_fade'].data, 'value', 1, np.float32).ravel()
        # Perimeter vertices must be strictly transparent (0.0); interior vertices must be opaque (>0.8).
        self.assertAlmostEqual(float(fade[0]), 0.0, places=5)
        self.assertGreater(float(fade[5]), 0.8)

        # Toggling under_scalp_root_cap off restores hidden fitted-head proxy scalp.
        setup.build_or_update_hair_material(
            groom, GroomConfig(shader_mode='MELANIN', hair_bsdf_model='CHIANG', under_scalp_root_cap=False)
        )
        self.assertTrue(scalp.hide_render)

        # 2. Verify studio preview raises Cycles multi-bounce floor for light hair.
        bpy.context.scene.cycles.max_bounces = 6
        bpy.context.scene.cycles.transmission_bounces = 4
        setup.setup_studio_lighting(bpy.context, groom)
        self.assertGreaterEqual(bpy.context.scene.cycles.max_bounces, 24)
        self.assertGreaterEqual(bpy.context.scene.cycles.transmission_bounces, 24)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ([] if bpy else sys.argv[1:])
    result = unittest.main(argv=[__file__, *argv], exit=False, verbosity=2)
    if not result.result.wasSuccessful():
        raise RuntimeError('Groom contract tests failed')
