"""Contract and end-to-end tests for the AnyHair agent CLI."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np

from anyhair import commands, import_addon_core
from anyhair.export_io import (export_cards_glb, export_cards_obj, export_scalp_obj,
                               export_ue_groom_abc, export_xgen_bundle)
from anyhair.mesh_io import inspect_mesh, load_mesh
from anyhair.model import CardsResult, CliError, ExitCode, GroomResult, find_native_library, solve_groom_mesh

REPO_ROOT = Path(__file__).resolve().parent.parent
BLUE_HAIR_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "blue_hair_3d_model.glb"


def _run_cli(*args: str) -> tuple[int, str, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "anyhair", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, proc.stdout, proc.stderr


def _parse_single_json(stdout: str) -> dict:
    stripped = stdout.strip()
    assert stripped, "Expected non-empty JSON on stdout"
    data = json.loads(stripped)
    assert isinstance(data, dict)
    return data


def _write_minimal_glb(path: Path, positions: np.ndarray, indices: np.ndarray,
                       uvs: np.ndarray | None = None,
                       matrix: list[float] | None = None, *, named_parts=False) -> Path:
    pos_bytes = np.ascontiguousarray(positions, dtype=np.float32).tobytes()
    idx_bytes = np.ascontiguousarray(indices, dtype=np.uint32).tobytes()
    chunks = [pos_bytes, idx_bytes]
    buffer_views = [
        {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962},
        {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(idx_bytes), "target": 34963},
    ]
    accessors = [
        {
            "bufferView": 0,
            "componentType": 5126,
            "count": int(len(positions)),
            "type": "VEC3",
            "min": positions.min(axis=0).astype(float).tolist(),
            "max": positions.max(axis=0).astype(float).tolist(),
        },
        {
            "bufferView": 1,
            "componentType": 5125,
            "count": int(indices.size),
            "type": "SCALAR",
        },
    ]
    attrs = {"POSITION": 0}
    if uvs is not None:
        uv_bytes = np.ascontiguousarray(uvs, dtype=np.float32).tobytes()
        offset = len(pos_bytes) + len(idx_bytes)
        chunks.append(uv_bytes)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(uv_bytes), "target": 34962})
        accessors.append({"bufferView": 2, "componentType": 5126, "count": int(len(uvs)), "type": "VEC2"})
        attrs["TEXCOORD_0"] = 2

    bin_blob = b"".join(chunks)
    if len(bin_blob) % 4:
        bin_blob += b"\x00" * (4 - (len(bin_blob) % 4))

    node: dict = {"mesh": 0}
    if matrix is not None:
        node["matrix"] = matrix

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": 1}]}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    if named_parts:
        # A parent mesh with instanced children tests inherited transforms, name
        # aliases, and selection without duplicating an instance or its faces.
        node.update(name="Beard", children=[1, 2, 3])
        gltf["meshes"][0]["name"] = "Shell"
        gltf["meshes"].append({**gltf["meshes"][0], "name": "Skin"})
        gltf["nodes"].extend({"mesh": 1, "name": name, "translation": [0, y, 0]}
                             for name, y in (("Base", .005), ("Neck", .10), ("Lips", .12)))
    if path.suffix == ".gltf":
        gltf["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(bin_blob).decode()
        path.write_text(json.dumps(gltf), encoding="utf-8")
        return path
    json_blob = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    if len(json_blob) % 4:
        json_blob += b" " * (4 - (len(json_blob) % 4))

    total_len = 12 + 8 + len(json_blob) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    payload = (
        header
        + struct.pack("<II", len(json_blob), 0x4E4F534A)
        + json_blob
        + struct.pack("<II", len(bin_blob), 0x004E4942)
        + bin_blob
    )
    path.write_bytes(payload)
    return path


def _has_live_native_dll() -> bool:
    try:
        find_native_library()
        return True
    except Exception:
        return False


def _write_groom_fixture(directory, offset=(0, 0, 0)):
    """Closed hair shell and head, plus a UV-mapped cap cut from the head."""
    sectors, rings = 24, 14
    angles = 2 * np.pi * np.arange(sectors) / sectors

    def patch(radii, center, stop, rows):
        x, y, z = radii
        vertices, triangles = [(0., 0., center + z)], []
        for ring in range(1, rows + 1):
            theta = stop * ring / rows
            vertices.extend(zip(x * np.sin(theta) * np.cos(angles),
                                y * np.sin(theta) * np.sin(angles), np.full(sectors, center + z * np.cos(theta))))
            for k in range(sectors):
                a = 1 + (ring - 1) * sectors + k
                b = 1 + (ring - 1) * sectors + (k + 1) % sectors
                if ring == 1:
                    triangles.append((0, a, b))
                else:
                    triangles.extend(((a - sectors, a, b), (a - sectors, b, b - sectors)))
        return vertices, triangles

    def rim(size):
        last = list(range(size - sectors, size))
        return zip(last, last[1:] + last[:1])

    def write(name, vertices, faces, with_uv=False):
        path = directory / f"{name}.obj"
        # Binary-grid fixture positions allow exactly representable translation at the test offset.
        xyz = np.rint(np.asarray(vertices) * 2**20) / 2**20
        lines = ["v " + " ".join(format(value, ".17g") for value in point) for point in xyz + offset]
        if with_uv:
            lines.extend(("vt 0 0", "vt 1 0", "vt 0 1"))
        for face in faces:
            rows = [f"{vertex + 1}/{corner + 1}" if with_uv else str(vertex + 1)
                    for corner, vertex in enumerate(face)]
            lines.append("f " + " ".join(rows))
        path.write_text("\n".join(lines) + "\n", encoding="ascii")
        return path

    outer, outer_faces = patch((.116, .101, .132), .15, 1.70, rings)
    inner, inner_faces = patch((.109, .096, .132), .105, 1.70, rings)
    n = len(outer)
    lining = [tuple(v + n for v in reversed(face)) for face in inner_faces]
    bridge = [(b, a, a + n) for a, b in rim(n)] + [(b, a + n, b + n) for a, b in rim(n)]
    head, head_faces = patch((.097, .086, .106), .15, np.pi * rings / (rings + 1), rings)
    cap_rings = 6
    cap = write("scalp", head[:1 + cap_rings * sectors], head_faces[:(2 * cap_rings - 1) * sectors], with_uv=True)
    bottom = len(head)
    head_path = write("head", head + [(0., 0., .044)], head_faces + [(b, a, bottom) for a, b in rim(bottom)])
    hair = write("hair", outer + inner, outer_faces + lining + bridge)
    return hair, head_path, cap


_GROOM_ARGS = ("--front-axis", "NEG_Y", "--strand-count", "750", "--points-per-curve", "12",
               "--params-json", '{"thread_count":1}')


def _xgen_groom(stats):
    # One authored guide and one render strand. Distinct roots expose profile mixups.
    xyz = np.array([[1., 2., 3.], [2., 2., 3.], [1., 4., 3.]])
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    curves = dict(offsets=np.array([0, 2, 4]), groom_guide=np.array([1, 0]), lock_id=np.zeros(2, int),
                  root_uv=uv[:2])
    points = dict(positions_xyz=xyz[[0, 0, 1, 1]].copy(), radius=np.full(4, .003), source_color_rgba=np.ones((4, 4)))
    points["positions_xyz"][1::2, 2] += .5
    scalp = dict(positions_xyz=xyz, triangle_indices=np.array([[0, 1, 2]]), vertex_uv=uv)
    return GroomResult(curves, points, scalp, stats, {}, [], {}, .25, 101)


class TestAnyHairCliContract(unittest.TestCase):
    def test_classic_limits_distinguish_explicit_zero_from_defaults(self):
        xgen = import_addon_core("xgen_export")
        defaults = {k: v["default"] for k, v in commands._CLASSIC_LIMITS.items()}
        self.assertEqual(defaults, {"xgen_max_curves": xgen.DEFAULT_GUIDE_CAP,
                                    "xgen_guide_cv_count": xgen.DEFAULT_GUIDE_CV_COUNT})
        self.assertEqual(commands._xgen_export_options("scene", None, "guides", {}), {})
        values = dict.fromkeys(defaults, 0)
        options = commands._xgen_export_options("scene", None, "guides", values)
        self.assertEqual((options["max_curves"], options["guide_cv_count"]), (0, 0))
        self.assertEqual(values, {})

    def test_classic_limits_are_export_only_and_keep_three_file_bundle(self):
        from anyhair.cli import _dispatch, build_parser

        xgen = import_addon_core("xgen_export")
        groom = _xgen_groom({})
        t = np.linspace(0, 1, 12)
        paths = [np.column_stack((1 + i*.1 + .05*t*t, 2 + .1*t, 3 + t)) for i in range(5)]
        groom.curves.update(offsets=np.arange(6)*12, groom_guide=np.array([1]*4 + [0]),
                            lock_id=np.arange(5), root_uv=np.zeros((5, 2)),
                            updo_region=np.array([0, 1, 0, 1, -1]), root_triangle=np.zeros(5, int))
        groom.points.update(positions_xyz=np.concatenate(paths), radius=np.full(60, .003),
                            source_color_rgba=np.ones((60, 4)))
        with tempfile.TemporaryDirectory() as folder, patch.object(
                xgen, "_write_archive", wraps=xgen._write_archive) as write:
            root = Path(folder)
            files = export_xgen_bundle(groom, root)
            self.assertEqual(set(root.iterdir()), set(files))
            self.assertEqual(len(files), 3)
            full = write.call_args.args[1]
            np.testing.assert_array_equal(full.n_vertices, [12]*4)
            np.testing.assert_array_equal(full.points, xgen.blender_to_maya_cm(np.concatenate(paths[:4]), 25.).astype("<f4"))
            self.assertIn("'bun'", files[-1].read_text(encoding="ascii"))
            hair, _, _ = _write_groom_fixture(root)
            parser = build_parser()
            for command in ("groom", "convert"):
                argv = [command, str(hair), str(root / command), "--format", "xgen", "--strand-count", "750",
                        "--params-json", '{"xgen_max_curves":2,"xgen_guide_cv_count":6}']
                with patch.object(commands, "find_native_library", return_value=root / "unused"), \
                     patch.object(commands, "solve_groom_mesh", return_value=groom) as solve:
                    result = _dispatch(parser.parse_args(argv))
                self.assertFalse(any(k.startswith("xgen") for k in solve.call_args.args[1]))
                self.assertEqual(len(result["artifacts"]), 3)
                reduced = write.call_args.args[1]
                np.testing.assert_array_equal(reduced.n_vertices, [6, 6])
                self.assertEqual(set(reduced.layout.layers), {"base_hair", "bun"})
                np.testing.assert_array_equal(reduced.points[::6], full.points[reduced.groom_id*12])
                script = Path(result["artifacts"][2]["path"]).read_text(encoding="ascii")
                self.assertIn("EXPECTED_CURVES = 2\n", script)
                self.assertIn("'base_hair'", script)
                with self.assertRaisesRegex(CliError, "xgen_guide_cv_count"):
                    _dispatch(parser.parse_args([*argv[:-1], '{"xgen_guide_cv_count":3}', "--dry-run"]))

    def test_xgen_scale_modes_head_and_facial_curve_width_and_scalp(self):
        xgen = import_addon_core("xgen_export")
        with tempfile.TemporaryDirectory() as folder:
            for key, mm in (("groom_mm_world", .002), ("world_units_per_mm", .004)):
                groom = _xgen_groom({key: mm})
                for mode, factor in (("scene", 25.), ("raw-cm", 1.), ("calibrated", .1 / mm), ("custom", 3.5)):
                    with self.subTest(key=key, mode=mode), patch.object(xgen, "_write_archive",
                                                                    wraps=xgen._write_archive) as write:
                        options = {"xgen_scale_mode": mode}
                        if mode == "custom":
                            options["xgen_scale_cm"] = factor
                        abc, obj, _ = export_xgen_bundle(groom, Path(folder), **options)
                        self.assertTrue(abc.is_file())
                        curves = write.call_args.args[1]
                        np.testing.assert_allclose(curves.points, np.array([[1., 3., -2.], [1., 3.5, -2.]]) * factor)
                        np.testing.assert_allclose(curves.width, .006 * factor)
                        vertex = obj.read_text().splitlines()[1].split()[1:]
                        np.testing.assert_allclose(np.array(vertex, float), np.array([1., 3., -2.]) * factor)
                        self.assertEqual(groom.meters_per_unit, .25)
            with self.assertRaisesRegex(CliError, "calibration"):
                export_xgen_bundle(_xgen_groom({}), Path(folder), xgen_scale_mode="calibrated")

    def test_xgen_schema_and_solver_scale_separation(self):
        from anyhair.cli import _dispatch, build_parser
        from anyhair import mcp_tools

        schema = commands.get_schema()["commands"]
        props = mcp_tools.TOOLS["anyhair_solve_groom"]["inputSchema"]["properties"]
        self.assertNotIn("xgen_scale_mode", mcp_tools.TOOLS["anyhair_solve_cards"]["inputSchema"]["properties"])
        for command in ("groom", "convert"):
            opts = {item["name"]: item for item in schema[command]["options"]}
            self.assertEqual(opts["xgen_scale_mode"]["default"], "scene")
            self.assertEqual(opts["xgen_scale_mode"]["choices"], ["scene", "raw-cm", "calibrated", "custom"])
            for name in ("xgen_profile", "xgen_scale_mode"):
                self.assertEqual(opts[name]["choices"], props[name]["enum"])
            self.assertEqual(opts["xgen_scale_cm"]["type"], props["xgen_scale_cm"]["type"])
        args = dict(input_path="hair.obj", out_dir="bundle", formats=["xgen"], scale=.25,
                    xgen_scale_mode="custom", xgen_scale_cm=7., xgen_profile="interactive")
        mcp_tools.validate("anyhair_solve_groom", args)
        with patch.object(commands, "cmd_convert", return_value={"results": {"groom": {}}}) as convert:
            mcp_tools.execute("anyhair_solve_groom", args)
        for key in ("scale", "xgen_scale_mode", "xgen_scale_cm", "xgen_profile"):
            self.assertEqual(convert.call_args.kwargs[key], args[key])
            self.assertNotIn(key, convert.call_args.kwargs["params"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            hair, _, _ = _write_groom_fixture(root)
            parser = build_parser()
            for command in ("groom", "convert"):
                argv = [command, str(hair), str(root / command), "--format", "xgen", "--scale", ".25",
                        "--xgen-profile", "interactive", "--xgen-scale-mode", "custom"]
                for invalid in ([], ["--xgen-scale-cm", "nan"], ["--xgen-scale-cm", "0"]):
                    with self.assertRaisesRegex(CliError, "xgen_scale_cm"):
                        _dispatch(parser.parse_args([*argv, *invalid, "--dry-run"]))
                with patch.object(commands, "find_native_library", return_value=root / "unused"), \
                     patch.object(commands, "solve_groom_mesh", return_value=_xgen_groom({})) as solve:
                    result = _dispatch(parser.parse_args([*argv, "--xgen-scale-cm", "7"]))
                self.assertEqual(solve.call_args.args[0].meters_per_unit, .25)
                self.assertFalse(any(k.startswith("xgen") for k in solve.call_args.args[1]))
                self.assertEqual([a["kind"] for a in result["artifacts"]], ["groom", "scalp", "maya-loader"])
                script = Path(result["artifacts"][2]["path"]).read_text(encoding="ascii")
                self.assertIn("PROFILE = u'XGEN_INTERACTIVE'", script)
                self.assertIn("EXPORT_DIR_HINT = None", script)
                self.assertNotIn("anyhair-convert-", script)
                obj = Path(result["artifacts"][1]["path"]).read_text()
                self.assertIn("v 7 21 -14\n", obj)

    def test_xgen_generated_obj_loader_executes_both_profiles(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scene = root / "project.ma"
            scene.touch()
            for profile in ("XGEN_GUIDES", "XGEN_INTERACTIVE"):
                with self.subTest(profile=profile):
                    abc, obj, loader = export_xgen_bundle(_xgen_groom({}), root, stem="发's Hair", profile=profile)
                    script = loader.read_text(encoding="ascii")
                    self.assertNotIn(folder, script)
                    self.assertNotIn("_bundle_main", script)
                    maya = ModuleType("maya")
                    maya.cmds, maya.mel, maya.api = Mock(), Mock(), ModuleType("maya.api")
                    cmds = maya.cmds
                    maya.api.OpenMaya = om = Mock()
                    faces = om.MItMeshPolygon.return_value
                    faces.isDone.side_effect = [False, True]
                    faces.getArea.return_value = 400.
                    cmds.upAxis.return_value = "y"
                    cmds.currentUnit.return_value = "cm"
                    cmds.workspace.return_value = folder
                    cmds.about.return_value = True
                    cmds.pluginInfo.return_value = []
                    cmds.file.side_effect = lambda *a, **kw: str(scene) if kw.get("sceneName") else ["|obj", "|obj|mesh"]
                    group = "|Groom2"
                    cmds.group.return_value = group
                    cmds.listRelatives.side_effect = lambda node, **kw: [node.rsplit("|", 1)[0]]
                    cmds.exactWorldBoundingBox.return_value = (0, 0, 0, 20, 20, 10)
                    cmds.objExists.return_value = False
                    cmds.pointPosition.return_value = (1, 3, -2)
                    cmds.help.return_value = "-density"
                    desc = "|Hair|Shape"
                    types = {desc: "xgmSplineDescription", "base": "xgmSplineBase", "sculpt": "xgmModifierSculpt"}

                    def ls(node=None, **kw):
                        if isinstance(kw.get("type"), list):
                            return list(types) if cmds.xgmCreateSplineDescription.called else []
                        if kw.get("type") == "mesh":
                            if isinstance(node, list):
                                return ["|obj|mesh", "|obj|mesh"]
                            if node == "artist":
                                return ["|artist|mesh"]
                            return [group + ("|Groom2_Scalp|mesh" if cmds.rename.called else "|obj|mesh")]
                        if kw.get("type") == "nurbsCurve":
                            return [group + "|guide|curve"] if cmds.AbcImport.called else []
                        return [group]

                    cmds.ls.side_effect = ls
                    cmds.nodeType.side_effect = types.__getitem__
                    cmds.connectionInfo.side_effect = lambda plug, **kw: (
                        "sculpt.outSplineData" if plug.startswith(desc) else "base.outSplineData")
                    cmds.attributeQuery.side_effect = lambda *a, **kw: ["enable", "lock"] if kw.get("listChildren") else True
                    cmds.getAttr.side_effect = lambda *a, **kw: [0] if kw.get("multiIndices") else 1
                    cmds.createNode.return_value = "converter"
                    cmds.xgmSplineQuery.return_value = 1
                    xg = Mock()
                    xg.palettes.return_value = []
                    xg.descriptions.side_effect = [[], ["Groom2_Description"]]
                    xg.getActive.side_effect = ["SplinePrimitive", "RendermanRenderer"]
                    xg.descriptionGuides.return_value = ["guide"]
                    scope = {"__file__": str(loader), "__name__": "test_loader"}
                    modules = {"maya": maya, "maya.cmds": cmds, "maya.mel": maya.mel,
                               "maya.api": maya.api, "maya.api.OpenMaya": om, "xgenm": xg}
                    with patch.dict(sys.modules, modules):
                        exec(compile(script, str(loader), "exec"), scope)
                        self.assertIsNone(scope["EXPORT_DIR_HINT"])
                        self.assertEqual(scope["SCALP_FILE"], obj.name)
                        self.assertEqual(scope["SCALP_FORMAT"], "obj")
                        self.assertEqual(scope["_bundle_dir"](None, True), folder)
                        partial = root / profile
                        partial.mkdir()
                        (partial / abc.name).touch()
                        with self.assertRaisesRegex(RuntimeError, "scalp.obj"):
                            scope["main"](directory=str(partial))
                        cmds.file.assert_not_called()
                        if profile == "XGEN_GUIDES":
                            cmds.about.return_value = False
                            cmds.file.side_effect = None
                            cmds.file.return_value = ""
                            cmds.confirmDialog.return_value = "Cancel"
                            self.assertIsNone(scope["main"]())
                            cmds.group.assert_not_called()
                            cmds.loadPlugin.assert_not_called()
                            cmds.about.return_value = True
                            cmds.file.side_effect = [str(scene), ["|obj", "|obj|mesh"]]
                        result = scope["main"]()
                        cmds.file.assert_called_with(obj.as_posix(), i=True, type="OBJ", returnNewNodes=True)
                        cmds.loadPlugin.assert_any_call("objExport", quiet=True)
                        cmds.parent.assert_called_once_with("|obj", group)
                        cmds.rename.assert_called_once_with(group + "|obj", ":Groom2_Scalp")
                        om.MSelectionList.return_value.add.assert_called_once_with(group + "|Groom2_Scalp|mesh")
                        if profile == "XGEN_GUIDES":
                            self.assertEqual(result, "Groom2_Description")
                            cmds.AbcImport.assert_called_once_with(abc.as_posix(), mode="import", reparent=group)
                            xg.createBindDescription.assert_called_once()
                        else:
                            self.assertEqual(result, "|Hair")
                            cmds.AbcImport.assert_not_called()
                            cmds.setAttr.assert_any_call("converter.fileName", abc.as_posix(), type="string")
                            cmds.xgmCreateSplineDescription.assert_called_once_with(density=.03)
                            # Explicit binding bypasses OBJ lookup/import, even without a bundled scalp.
                            with patch.dict(scope, _interactive=Mock(return_value="override")):
                                self.assertEqual(scope["main"](scalp="artist", directory=str(partial)), "override")
                                scope["_interactive"].assert_called_once_with(
                                    "|artist|mesh", (partial / abc.name).as_posix(), scope["GROUP_NAME"])
                            cmds.parent.assert_called_once()

    def test_doctor_reports_stale_desktop_exports(self):
        bridge = import_addon_core("native_bridge")
        stale = Mock(spec=("mtg_abi_version", "mtg_last_error", "mtg_free_groom", "mtg_solve_groom",
                           "mtg_solve_groom_ex", "ah_cards_abi_version", "ah_cards_last_error",
                           "ah_free_cards_v1", "ah_solve_cards_v1"))
        stale.mtg_abi_version.return_value = 101
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, bridge.library_filename())
            path.touch()
            with patch.object(bridge.C, "CDLL", return_value=stale), patch("sys.stderr") as stderr:
                self.assertEqual(bridge.load_library(path).mtg_abi_version(), 101)
                native = commands.cmd_doctor(native_lib=path, blender=Path(tmp, "missing"))["native"]
        self.assertFalse(native["available"])
        self.assertFalse(native["abi"]["groom"]["ok"])
        message = native["abi"]["groom"]["error"]["message"]
        self.assertEqual(set(message.split("desktop exports: ")[1].split(", ")), {
            "mtg_resolve_canonical_frame", "mtg_solve_groom_with_prior", "mtg_solve_facial_groom_v1"})
        stderr.write.assert_any_call(message)

    def test_destination_existing_inode_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, alias = Path(tmp, "source.obj"), Path(tmp, "alias.obj")
            source.touch()
            os.link(source, alias)
            with self.assertRaises(CliError) as caught:
                commands._verify_destinations([], False, False, alias, [source])
            self.assertEqual(caught.exception.code, "output_path_conflict")

    def test_destination_case_aliases_follow_filesystem(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, alias = root / "probe.obj", root / "PROBE.obj"
            source.touch()
            case_sensitive = not alias.exists()
            future = root / "Output" / "Mesh.abc"
            output = commands._Output("groom", "ue-abc", future, "standalone")
            for args in (([], alias, [source]), ([output], root / "output" / "MESH.abc", [])):
                outputs, manifest, inputs = args
                with self.subTest(manifest=manifest):
                    if case_sensitive:
                        commands._verify_destinations(outputs, False, False, manifest, inputs)
                    else:
                        with self.assertRaises(CliError) as caught:
                            commands._verify_destinations(outputs, False, False, manifest, inputs)
                        self.assertEqual(caught.exception.code, "output_path_conflict")
            self.assertFalse(future.parent.exists())

    @unittest.skipUnless(sys.platform == "darwin", "Darwin volume case-sensitivity query")
    def test_unwritten_destinations_on_case_sensitive_macos_volume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(os, "pathconf", return_value=1) as query:
            root = Path(tmp)
            output = commands._Output("groom", "ue-abc", root / "Mesh.abc", "standalone")
            commands._verify_destinations([output], False, False, root / "mesh.abc", ())
            query.assert_called_with(root.resolve(), 11)

    def test_doctor_presets_schema_json_positions(self):
        for argv in (
            ("doctor", "--json"),
            ("--json", "doctor"),
            ("presets", "--json"),
            ("--json", "presets", "groom"),
            ("schema", "--json"),
            ("schema", "groom", "--json"),
        ):
            rc, stdout, _stderr = _run_cli(*argv)
            self.assertEqual(rc, int(ExitCode.OK), f"argv={argv} failed: {stdout}")
            data = _parse_single_json(stdout)
            self.assertTrue(data["ok"])

        rc, stdout, _ = _run_cli("schema", "--json")
        self.assertEqual(rc, int(ExitCode.OK))
        schema = _parse_single_json(stdout)
        self.assertTrue({"doctor", "presets", "schema", "inspect", "groom", "cards", "convert"} <= set(schema["commands"]))
        self.assertIn("exit_codes", schema)
        self.assertIn("formats", schema)
        self.assertIn("params_schema", schema["commands"]["groom"])
        self.assertIn("params_schema_by_abi", schema["commands"]["cards"])
        self.assertEqual(set(schema["commands"]["cards"]["params_schema_by_abi"]), {"1", "2"})

    def test_shared_registry_and_lookdev_scope(self):
        from anyhair import commands, import_addon_core
        registry = import_addon_core("presets")
        self.assertEqual(set(registry.LOOKDEV_SCOPE), set(registry.DEFAULT_PARAMETERS))
        presets = commands.cmd_presets()["presets"]
        self.assertEqual(presets["facial"]["SCRUFFY"]["params"]["facial_clump"], .74)
        self.assertEqual(presets["cards"]["ULTRA"]["abi_versions"], [2])
        for name, patch in registry.GROOM_PRESETS.items():
            self.assertEqual(presets["groom"][name]["params"], patch)
        schema = commands.get_schema("groom")["commands"]["groom"]["params_schema"]["properties"]
        self.assertIn("native_geometry", schema["root_radius_mm"]["lookdev_scope"])
        self.assertIn("blender_gn", schema["gn_children"]["lookdev_scope"])
        self.assertIn("blender_shader", schema["roughness"]["lookdev_scope"])
        self.assertNotIn("cli_export", schema["hair_frizz_wave"]["lookdev_scope"])
        self.assertIn("web_preview", schema["hair_frizz_wave"]["lookdev_scope"])

    @unittest.skipUnless(_has_live_native_dll(), "Native DLL unavailable")
    def test_facial_z_frame_and_bare_export_metadata(self):
        from anyhair.cli import _dispatch, build_parser
        from tests.test_facial_groom import open_annulus

        vertices, faces = open_annulus()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sign, forward, up, code in ((1, "+z", "+y", 5), (-1, "-z", "-y", 6)):
                path = _write_minimal_glb(root / f"{code}.glb", vertices[:, [0, 2, 1]] * [1, sign, -sign], faces)
                out = root / str(code)
                result = _dispatch(build_parser().parse_args([
                    "convert", str(path), str(out), "--format", "ue-abc", "--up-axis", "z", "--groom-mode", "facial",
                    "--facial-forward-axis", forward, "--facial-up-axis", up, "--strand-count", "256",
                    "--points-per-curve", "9", "--facial-tip-taper", ".6"]))
                detail = result["results"]["groom"]
                self.assertEqual(detail["frame"]["front_axis"], code)
                self.assertEqual(detail["frame"]["up_axis"], code - 2)
                self.assertEqual(detail["detected_front_axis"], "POS_Z" if sign > 0 else "NEG_Z")
                manifest = json.loads((out / "manifest.json").read_text("utf-8"))
                self.assertEqual(manifest["results"]["groom"]["frame"]["forward_axis"], code)
                self.assertEqual(detail["export_geometry_mode"], "raw_control_polygon")
                self.assertEqual(detail["unapplied_lookdev_fields"], ["facial_tip_taper"])
                self.assertEqual(manifest["results"]["groom"]["unapplied_lookdev_fields"], ["facial_tip_taper"])

    @unittest.skipUnless(_has_live_native_dll(), "Native DLL unavailable")
    def test_cli_blend_is_a_recognized_bound_groom(self):
        from anyhair.commands import cmd_groom
        from anyhair.model import find_blender_executable
        from tests.test_facial_groom import open_annulus
        blender = find_blender_executable()
        if not blender:
            self.skipTest("Blender unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write_minimal_glb(root / "face.glb", *open_annulus())
            output = root / "groom.blend"
            result = cmd_groom(path, output, up_axis="z", params=dict(
                groom_mode="facial", facial_forward_axis="-y", strand_count=256, max_macro_locks=40, points_per_strand=9))
            self.assertEqual(result["results"]["groom"]["export_geometry_mode"], "evaluated_nurbs")
            check = ("import bpy,os,sys; sys.path.insert(0,os.path.join(os.getcwd(),'addon')); "
                     "from any_hair.core.groom_setup import is_render_groom,find_groom_guides; "
                     "from any_hair.core.xpbd_conformal_adapter import bind_blender; "
                     "g, = [o for o in bpy.context.scene.objects if is_render_groom(o)]; "
                     "assert g['any_hair_groom_mode']=='FACIAL' and g.parent['is_groom_scalp']; "
                     "assert find_groom_guides(g).hide_render and len(bind_blender(g).locks)>1")
            proc = subprocess.run([str(blender), "--background", "--factory-startup", str(output), "--python-exit-code",
                                   "1", "--python-expr", check], cwd=REPO_ROOT, capture_output=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_deterministic_error_exit_codes_and_json_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Invalid usage / unknown flag -> ExitCode.USAGE (2)
            rc, stdout, _ = _run_cli("inspect", "--unknown-flag", "--json")
            self.assertEqual(rc, int(ExitCode.USAGE))
            err = _parse_single_json(stdout)
            self.assertFalse(err["ok"])
            self.assertEqual(err["error"]["exit_code"], int(ExitCode.USAGE))

            # Missing output path -> ExitCode.USAGE (2)
            rc, stdout, _ = _run_cli("groom", str(BLUE_HAIR_FIXTURE), "--json")
            self.assertEqual(rc, int(ExitCode.USAGE))
            err = _parse_single_json(stdout)
            self.assertFalse(err["ok"])
            self.assertEqual(err["error"]["exit_code"], int(ExitCode.USAGE))

            # Duplicate positional + -o -> ExitCode.USAGE (2)
            rc, stdout, _ = _run_cli(
                "groom", str(BLUE_HAIR_FIXTURE), str(tmp_path / "a.abc"),
                "-o", str(tmp_path / "b.abc"), "--json",
            )
            self.assertEqual(rc, int(ExitCode.USAGE))

            # Unknown solver parameter -> ExitCode.USAGE (2)
            rc, stdout, _ = _run_cli(
                "groom", str(BLUE_HAIR_FIXTURE), "-o", str(tmp_path / "out.abc"),
                "--params-json", '{"nonexistent_param": 123}', "--dry-run", "--json",
            )
            self.assertEqual(rc, int(ExitCode.USAGE))
            err = _parse_single_json(stdout)
            self.assertFalse(err["ok"])
            self.assertEqual(err["error"]["exit_code"], int(ExitCode.USAGE))

            # Missing input file -> ExitCode.INPUT (3)
            rc, stdout, _ = _run_cli("inspect", str(tmp_path / "missing.glb"), "--json")
            self.assertEqual(rc, int(ExitCode.INPUT))
            err = _parse_single_json(stdout)
            self.assertFalse(err["ok"])
            self.assertEqual(err["error"]["exit_code"], int(ExitCode.INPUT))

            # Missing explicit native library -> ExitCode.NATIVE_ABI (4)
            rc, stdout, _ = _run_cli(
                "groom", str(BLUE_HAIR_FIXTURE), "-o", str(tmp_path / "out.abc"),
                "--native-lib", str(tmp_path / "does_not_exist.dll"), "--json",
            )
            self.assertEqual(rc, int(ExitCode.NATIVE_ABI))
            err = _parse_single_json(stdout)
            self.assertFalse(err["ok"])
            self.assertEqual(err["error"]["exit_code"], int(ExitCode.NATIVE_ABI))

            # Standalone backend cannot write .blend -> ExitCode.BACKEND_UNAVAILABLE (7) or USAGE
            rc, stdout, _ = _run_cli(
                "groom", str(BLUE_HAIR_FIXTURE), "-o", str(tmp_path / "out.blend"),
                "--backend", "standalone", "--dry-run", "--json",
            )
            self.assertIn(rc, (int(ExitCode.BACKEND_UNAVAILABLE), int(ExitCode.USAGE)))
            err = _parse_single_json(stdout)
            self.assertFalse(err["ok"])

    def test_coordinate_and_uv_contracts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # GLB +Y-up -> Blender +Z-up: (x, y, z) -> (x, -z, y), and V flips: v -> 1 - v
            positions = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
            indices = np.array([[0, 1, 2]], dtype=np.uint32)
            uvs = np.array([[0.25, 0.2], [0.75, 0.8], [0.5, 0.1]], dtype=np.float32)
            glb_path = _write_minimal_glb(tmp_path / "tri.glb", positions, indices, uvs=uvs)

            mesh = load_mesh(glb_path)
            np.testing.assert_allclose(mesh.positions[0], [0.0, -2.0, 1.0], atol=1e-6)
            self.assertEqual(mesh.uv_v_origin, "bottom")
            np.testing.assert_allclose(mesh.corner_uvs[0], [0.25, 0.8], atol=1e-6)
            np.testing.assert_allclose(mesh.corner_uvs[1], [0.75, 0.2], atol=1e-6)

            # Negative-determinant reflection matrix reverses triangle winding AND corner UVs together
            reflect_x = [
                -1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ]
            ref_glb = _write_minimal_glb(tmp_path / "reflected.glb", positions, indices, uvs=uvs, matrix=reflect_x)
            ref_mesh = load_mesh(ref_glb)
            # Reversing [0, 1, 2] -> [2, 1, 0] flips winding and keeps corners & UVs paired
            self.assertEqual(ref_mesh.indices[0].tolist(), [2, 1, 0])
            np.testing.assert_allclose(ref_mesh.corner_uvs[0], [0.5, 0.9], atol=1e-6)
            np.testing.assert_allclose(ref_mesh.corner_uvs[1], [0.75, 0.2], atol=1e-6)
            np.testing.assert_allclose(ref_mesh.corner_uvs[2], [0.25, 0.8], atol=1e-6)

            # The node translation must not erase local float32 accessor detail during baking.
            translation = np.array([2.**28, -2.**28, 2.**28])
            reflect_x[12:15] = translation.tolist()
            path = _write_minimal_glb(tmp_path / "reflected_far.glb", positions, indices, uvs, reflect_x)
            translated = load_mesh(path)
            np.testing.assert_array_equal(translated.positions, ref_mesh.positions + translation[[0, 2, 1]] * [1, -1, 1])
            np.testing.assert_array_equal(translated.indices, ref_mesh.indices)
            np.testing.assert_array_equal(translated.corner_uvs, ref_mesh.corner_uvs)

            # OBJ preserves bottom-left V without glTF V-flip
            obj_path = tmp_path / "tri.obj"
            obj_path.write_text(
                "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                "vt 0.25 0.2\nvt 0.75 0.8\nvt 0.5 0.1\n"
                "f 1/1 2/2 3/3\n",
                encoding="utf-8",
            )
            obj_mesh = load_mesh(obj_path)
            self.assertEqual(obj_mesh.uv_v_origin, "bottom")
            np.testing.assert_allclose(obj_mesh.corner_uvs[0], [0.25, 0.2], atol=1e-6)
            np.testing.assert_allclose(obj_mesh.corner_uvs[1], [0.75, 0.8], atol=1e-6)

            # PLY ASCII triangle mesh
            ply_path = tmp_path / "tri.ply"
            ply_path.write_text(
                "ply\nformat ascii 1.0\n"
                "element vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
                "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
                "0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n",
                encoding="utf-8",
            )
            ply_mesh = load_mesh(ply_path)
            diag = inspect_mesh(ply_mesh)
            self.assertEqual(diag["vertex_count"], 3)
            self.assertEqual(diag["triangle_count"], 1)

    def test_cards_glb_corner_uv_seam_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            verts = np.array([
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ], dtype=np.float32)
            normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
            colors = np.ones((4, 4), dtype=np.float32)
            indices = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.uint32)
            index_uv = np.array([
                [0.0, 0.0], [0.4, 0.0], [0.0, 0.4],
                [0.6, 0.6], [1.0, 0.6], [1.0, 1.0],
            ], dtype=np.float32)
            atlas_rgba = np.full((4, 4, 4), 200, dtype=np.uint8)

            cards = CardsResult(
                vertices=verts,
                normals=normals,
                colors=colors,
                indices=indices,
                card_ranges=np.zeros((0,), dtype=np.uint8),
                atlas_planes={
                    513: {"semantic": 513, "width": 4, "height": 4, "pixels": atlas_rgba},
                },
                stats={"abi_version": 2, "card_count": 1, "vertex_count": 4, "triangle_count": 2},
                frame={},
                warnings=[],
                timings={},
                index_uv=index_uv,
            )
            glb_out = tmp_path / "cards.glb"
            written = export_cards_glb(cards, glb_out)
            self.assertTrue(glb_out.is_file())
            self.assertIn(glb_out, written)
            self.assertGreater(glb_out.stat().st_size, 0)

            reloaded = load_mesh(glb_out)
            self.assertEqual(reloaded.positions.shape[0], 6)
            self.assertEqual(reloaded.indices.shape, (2, 3))
            np.testing.assert_allclose(reloaded.corner_uvs, index_uv, atol=1e-5)

            obj_out = tmp_path / "cards.obj"
            obj_written = export_cards_obj(cards, obj_out, export_atlas_pngs=True)
            self.assertTrue(obj_out.is_file())
            self.assertTrue(any(p.suffix == ".png" for p in obj_written))

    def test_dry_run_writes_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "dry_out"
            rc, stdout, _ = _run_cli(
                "convert", str(BLUE_HAIR_FIXTURE), "-o", str(out_dir),
                "--target", "both", "--groom-format", "ue-abc,xgen", "--card-format", "glb",
                "--dry-run", "--json",
            )
            self.assertEqual(rc, int(ExitCode.OK), stdout)
            data = _parse_single_json(stdout)
            self.assertTrue(data["ok"])
            self.assertTrue(data["dry_run"])
            self.assertFalse(out_dir.exists())

    def test_named_gltf_instances_and_missing_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            for suffix in (".glb", ".gltf"):
                with self.subTest(suffix=suffix):
                    matrix = np.eye(4)
                    matrix[:3, 3] = (10., 20., 30.)
                    path = _write_minimal_glb(Path(tmp) / ("face" + suffix), np.eye(3), np.array([[0, 1, 2]]),
                                              matrix=matrix.T.ravel().tolist(), named_parts=True)
                    self.assertEqual(len(load_mesh(path).indices), 4)
                    self.assertEqual(len(load_mesh(path, part="Beard,Shell").indices), 1)
                    skin = load_mesh(path, part="Skin", up_axis="z")
                    self.assertEqual(len(skin.indices), 3)
                    np.testing.assert_allclose(skin.positions[::3, 1], [20.005, 20.10, 20.12])
                    rc, stdout, _ = _run_cli("inspect", str(path), "--part", "Beard,Missing", "--json")
                    self.assertEqual(rc, ExitCode.INPUT, stdout)
                    error = _parse_single_json(stdout)["error"]
                    self.assertEqual(error["code"], "gltf_part_not_found")
                    for name in ("Missing", "Beard", "Shell", "Base", "Skin", "Neck", "Lips"):
                        self.assertIn(name, error["message"])

    def test_facial_preset_flags_plan_and_native_descriptor(self):
        from anyhair.cli import _dispatch, build_parser
        from anyhair.model import _facial_config

        parser = build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write_minimal_glb(root / "face.glb", np.eye(3), np.array([[0, 1, 2]]))

            def plan(command, preset, *args):
                cmd = [command, str(path), str(root / "out"), "--dry-run", "--groom-mode", "facial",
                       "--facial-preset", preset, *args]
                return _dispatch(parser.parse_args(cmd))["plan"]["config"]["groom"]

            for preset, native in [("stubble", 1), ("scruffy", 2), ("heavy-stubble", 2), ("heavy_stubble", 2),
                                   ("short", 2), ("full", 3), ("long", 4)]:
                with self.subTest(preset=preset):
                    config = plan("groom", preset)
                    scruffy = preset in {"scruffy", "heavy-stubble", "heavy_stubble"}
                    self.assertEqual(config["facial_preset"], "scruffy" if scruffy else preset)
                    raw = _facial_config(config, 1.)
                    self.assertEqual((raw.version, raw.struct_size, raw.preset), (1, 112, native))
                    np.testing.assert_allclose([raw.length_scale, raw.density_scale, raw.width_scale],
                                               [.78, .88, 1.14] if scruffy else [1., 1., 1.])
                    np.testing.assert_allclose([raw.clump_strength, raw.frizz_strength, raw.curl_strength,
                                                raw.edge_feather], [.74, .35, .35, .90] if scruffy else [.52, .28, .32, .80])
            config = plan("convert", "scruffy", "--facial-length-scale", "2", "--facial-density-scale", ".5",
                          "--facial-width-scale", "2", "--params-json", '{"groom":{"facial_clump":0.2,"facial_curl":0.32}}',
                          "--facial-clump", ".52", "--facial-frizz", "0", "--facial-edge-feather", ".8")
            self.assertEqual(config["facial_length_scale"], 2.)
            raw = _facial_config(config, 1.)
            np.testing.assert_allclose([raw.length_scale, raw.density_scale, raw.width_scale, raw.clump_strength,
                                        raw.frizz_strength, raw.curl_strength, raw.edge_feather],
                                       [1.56, .44, 2.28, .52, 0., .32, .80])

    def test_head_hair_style_cli_aliases_and_explicit_overrides(self):
        from anyhair.cli import _dispatch, build_parser
        parser = build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write_minimal_glb(root / "hair.glb", np.eye(3), np.array([[0, 1, 2]]))
            for style, expected in (("default", (.108, .028)), ("realistic-fine", (.055, .012)),
                                    ("realistic", (.055, .012)), ("fine", (.055, .012)),
                                    ("tousled", (.060, .013)), ("weathered", (.060, .013))):
                args = parser.parse_args(["groom", str(path), str(root / "out"), "--dry-run", "--hair-style", style])
                config = _dispatch(args)["plan"]["config"]["groom"]
                self.assertEqual((config["root_radius_mm"], config["tip_radius_mm"]), expected)
            args = parser.parse_args(["groom", str(path), str(root / "out"), "--dry-run", "--hair-style",
                                     "realistic", "--root-radius-mm", ".07"])
            config = _dispatch(args)["plan"]["config"]["groom"]
            self.assertEqual(config["root_radius_mm"], .07)
            self.assertEqual(config["hair_style_preset"], "REALISTIC_FINE")
            plan = _dispatch(parser.parse_args(["groom", str(path), str(root / "out.abc"), "--dry-run",
                                                "--hair-style", "fine", "--roughness", ".4"]))["plan"]
            unused = plan["outputs"][0]["unapplied_lookdev_fields"]
            self.assertTrue({"roughness", "gn_children", "hair_frizz_wave"} <= set(unused))
            self.assertNotIn("root_radius_mm", unused)

    def test_facial_flags_schema_and_json_dry_run(self):
        from anyhair.cli import _dispatch, build_parser
        from anyhair.commands import get_schema
        from anyhair.model import CliError

        schema = get_schema()["commands"]
        props = schema["groom"]["params_schema"]["properties"]
        self.assertEqual(props["groom_mode"]["default"], "head")
        self.assertEqual(props["facial_preset"]["enum"], ["stubble", "scruffy", "short", "full", "long"])
        self.assertTrue(props["facial_auto_scale"]["default"])
        for entry in schema["convert"]["params_schema_by_abi"].values():
            self.assertEqual(entry["properties"]["groom"]["properties"], props)
            self.assertNotIn("groom_mode", entry["properties"]["cards"]["properties"])
        parser = build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write_minimal_glb(root / "face.glb", np.eye(3), np.array([[0, 1, 2]]), named_parts=True)
            out = root / "plan"
            common = [str(path), str(out), "--dry-run", "--part", "Shell", "--base-part", "Base",
                      "--collider-part", "Neck,Lips"]
            overrides = {"facial_scale_mult": .5, "facial_length_scale": 1.3, "facial_density_scale": .25,
                         "facial_width_scale": 1.2, "facial_launch_angle": 28, "facial_clump": .2,
                         "facial_frizz": .6, "facial_curl": .7, "facial_edge_feather": .9, "facial_mouth_setback": 2}
            flags = [arg for k, v in overrides.items() for arg in ("--" + k.replace("_", "-"), str(v))]
            for command in ("groom", "convert"):
                params = {"groom_mode": "beard", "facial_preset": "long", "facial_auto_scale": True, "facial_clump": .1}
                if command == "convert":
                    params = {"groom": params}
                args = [command, *common, "--params-json", json.dumps(params), "--facial-preset", "full",
                        "--facial-forward-axis", "-y", "--facial-up-axis", "+z", "--facial-topology", "open",
                        "--no-facial-auto-scale", *flags]
                result = _dispatch(parser.parse_args(args))
                cfg = result["plan"]["config"]["groom"]
                self.assertEqual(cfg["groom_mode"], "facial")
                self.assertEqual(cfg["facial_preset"], "full")
                self.assertFalse(cfg["facial_auto_scale"])
                self.assertEqual(cfg["facial_forward_axis"], "-y")
                self.assertEqual(cfg["facial_topology"], "open")
                self.assertEqual({k: cfg[k] for k in overrides}, overrides)
                self.assertEqual(result["input"]["triangle_count"], 1)
                self.assertEqual(result["facial_base"]["uv_coverage"], 0)
                self.assertEqual(result["facial_collider"]["triangle_count"], 2)
                self.assertFalse(out.exists())
            result = _dispatch(parser.parse_args(["convert", *common, "--target", "both", "--groom-mode", "beard",
                                                  "--facial-base", str(path), "--facial-collider", str(path)]))
            configs = result["plan"]["config"]
            self.assertEqual(configs["groom"]["facial_preset"], "short")
            self.assertTrue(configs["groom"]["facial_auto_scale"])
            self.assertNotIn("facial_preset", configs["cards_solver"])
            for invalid in (["--facial-forward-axis", "-z"], ["--facial-curl", "2"], ["--points-per-curve", "3"],
                            ["--params-json", '{"facial_auto_scale":1}', "--facial-auto-scale"]):
                with self.subTest(invalid=invalid), self.assertRaises(CliError) as error:
                    _dispatch(parser.parse_args(["groom", *common, "--groom-mode", "facial", *invalid]))
                self.assertEqual(error.exception.exit_code, ExitCode.USAGE)

    @unittest.skipUnless(_has_live_native_dll(), "Native DLL unavailable")
    def test_facial_solve_uv_free_binding_exports_and_manifest(self):
        from tests.test_facial_groom import open_annulus

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _write_minimal_glb(root / "beard.glb", *open_annulus(), named_parts=True)
            out = root / "bundle"
            rc, stdout, stderr = _run_cli(
                "convert", str(source), str(out), "--up-axis", "z", "--groom-mode", "beard", "--part", "Beard",
                "--base-part", "Base", "--collider-part", "Neck,Lips", "--facial-forward-axis", "-y",
                "--facial-preset", "short", "--strand-count", "256", "--points-per-curve", "12",
                "--format", "ue-abc,xgen,scalp-obj", "--json")
            self.assertEqual(rc, ExitCode.OK, stdout + stderr)
            result = _parse_single_json(stdout)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["plan"], result["plan"])
            self.assertEqual(manifest["plan"]["config"]["groom"]["groom_mode"], "facial")
            self.assertEqual(manifest["facial_collider"]["part"], "Neck,Lips")
            info = manifest["results"]["groom"]
            self.assertEqual(info["stats"]["solver_mode"], "facial")
            self.assertEqual(info["stats"]["binding_kind"], "explicit")
            self.assertGreater(info["curve_count"], 0)
            self.assertEqual(info["point_count"], info["curve_count"] * 12)
            paths = {item["format"]: Path(item["path"]) for item in manifest["artifacts"]}
            for fmt in ("ue-abc", "xgen"):
                self.assertEqual(paths[fmt].read_bytes()[:5], b"Ogawa")
            self.assertGreater(len(load_mesh(paths["scalp-obj"]).indices), 0)
            for item in manifest["artifacts"]:
                self.assertEqual(hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest(), item["sha256"])

    @unittest.skipUnless(_has_live_native_dll(), "Native DLL unavailable")
    def test_facial_external_meshes_share_far_world_origin(self):
        from tests.test_facial_groom import open_annulus

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            transform = np.eye(4)
            offset = np.array([2.**24, -2.**24, 2.**25])
            transform[:3, 3] = offset
            matrix = transform.T.ravel().tolist()
            vertices, triangles = open_annulus()
            source = _write_minimal_glb(root / "beard.glb", vertices, triangles, matrix=matrix)
            skin = _write_minimal_glb(root / "face.gltf", vertices, triangles, matrix=matrix, named_parts=True)
            params = root / "facial.json"
            params.write_text(json.dumps({"groom_mode": "facial", "facial_base": str(skin), "base_part": "Base",
                                          "facial_auto_scale": False, "facial_forward_axis": "-y"}), encoding="utf-8")
            obj = root / "binding.obj"
            rc, stdout, stderr = _run_cli("groom", str(source), str(obj), "--up-axis", "z", "--params-file", str(params),
                                          "--facial-auto-scale", "--facial-collider", str(skin), "--collider-part", "Neck",
                                          "--strand-count", "128", "--json")
            self.assertEqual(rc, ExitCode.OK, stdout + stderr)
            result = _parse_single_json(stdout)
            self.assertTrue(result["plan"]["config"]["groom"]["facial_auto_scale"])
            self.assertEqual(result["results"]["groom"]["stats"]["binding_kind"], "explicit")
            bound = load_mesh(obj).positions - offset
            expected = vertices.astype(np.float64) + [0, .005, 0]
            np.testing.assert_allclose(bound.min(axis=0), expected.min(axis=0), atol=1e-7)
            np.testing.assert_allclose(bound.max(axis=0), expected.max(axis=0), atol=1e-7)

    def test_explicit_scalp_flags_and_dry_run_validation(self):
        from anyhair.cli import _dispatch, build_parser, parser_options
        from anyhair.model import CliError

        schema = parser_options()
        for command in ("groom", "cards", "convert"):
            self.assertTrue(any(option["flags"] == ["--scalp"] for option in schema[command]["options"]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hair = root / "hair.obj"
            scalp = root / "scalp.obj"
            missing = root / "missing.obj"
            output = root / "dry"
            vertices = "v 0 0 0\nv 2 0 0\nv 0 2 0\n"
            hair.write_text(vertices + "f 1 2 3\n", encoding="ascii")
            args = (str(hair), str(output), "--dry-run", "--up-axis", "y", "--scale", ".01")
            parser = build_parser()
            with patch("anyhair.commands.solve_groom_mesh") as solve:
                for command in ("groom", "cards", "convert"):
                    scalp.write_text(vertices + "vt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n", encoding="ascii")
                    options = parser.parse_args([command, *args, "--scalp", str(scalp)])
                    self.assertEqual(options.scalp_path, str(scalp))
                    result = _dispatch(options)
                    self.assertTrue(result["dry_run"])
                    self.assertEqual(result["plan"]["inputs"]["scalp"], "standalone")
                    self.assertEqual(result["scalp"]["uv_coverage"], 1.)
                    self.assertEqual(result["scalp"]["source_up_axis"], "y")
                    self.assertEqual(result["scalp"]["meters_per_unit"], .01)
                solve.assert_not_called()
            self.assertFalse(output.exists())
            for face, error_code in (("f 1/1 2/2 3", "scalp_uv_required"),
                                     ("f 1/1 2/1 3/1", "invalid_scalp_uv")):
                with self.subTest(error=error_code):
                    scalp.write_text(vertices + f"vt 0 0\nvt 1 0\n{face}\n", encoding="ascii")
                    rc, stdout, _ = _run_cli("groom", *args, "--scalp", str(scalp), "--json")
                    self.assertEqual(rc, int(ExitCode.INPUT), stdout)
                    self.assertEqual(_parse_single_json(stdout)["error"]["code"], error_code)
            rc, stdout, _ = _run_cli("convert", *args, "--scalp", str(missing), "--json")
            self.assertEqual(rc, int(ExitCode.INPUT), stdout)
            self.assertEqual(_parse_single_json(stdout)["error"]["code"], "input_file_not_found")
            for cli_args, error_code in (
                (("convert", *args, "--target", "cards", "--cards-abi", "1", "--scalp", str(scalp)), "invalid_parameter"),
                (("groom", str(hair), str(scalp), "--scalp", str(scalp), "--dry-run"), "output_path_conflict"),
            ):
                with self.assertRaises(CliError) as error:
                    _dispatch(parser.parse_args(cli_args))
                self.assertEqual(error.exception.exit_code, ExitCode.USAGE)
                self.assertEqual(error.exception.code, error_code)

    def test_cards_blender_vertex_group_mask(self):
        from anyhair.cli import _dispatch, build_parser
        from anyhair.model import find_blender_executable
        blender = find_blender_executable()
        if not blender:
            self.skipTest("Blender unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hair, _, _ = _write_groom_fixture(root)
            head = root / "head.blend"
            # The factory cube has six UV-mapped quads. Exactly one should qualify.
            create = ("import bpy,sys; o=bpy.context.object; "
                      "o.vertex_groups.new(name='Root Mask').add(list(o.data.polygons[0].vertices),.5,'REPLACE'); "
                      "bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])")
            proc = subprocess.run([str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
                                   "--python-expr", create, "--", str(head)], capture_output=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            result = _dispatch(build_parser().parse_args([
                "cards", str(hair), str(root / "out.glb"), "--head", str(head), "--scalp-vertex-group", "Root Mask",
                "--scalp-flip-normals", "--dry-run"]))
            self.assertEqual(result["scalp"]["selected_triangles"], 2)
            self.assertEqual(result["scalp"]["vertex_group"], "Root Mask")
            self.assertTrue(result["scalp"]["flip_normals"])

    @unittest.skipUnless(_has_live_native_dll(), "Native DLL unavailable")
    def test_cards_and_convert_share_origin_mask_and_motion(self):
        from anyhair import import_addon_core
        from anyhair.cli import _dispatch, build_parser
        bridge = import_addon_core("native_bridge")
        offset = np.array([2**20, -2**21, 2**22], dtype=np.float64)
        local = np.array([[0., 0., 0.], [.03, 0., 0.], [0., .01, .005]], dtype=np.float32)
        snapshots = []

        def native(source, solve, cards, **kwargs):
            scalp = cards.scalp.contents
            self.assertEqual(scalp.flags, bridge.MTG_SCALP_FLAG_FLIP_NORMALS)
            self.assertEqual(scalp.face_mask_count, len(mask))
            np.testing.assert_array_equal(bridge._view(scalp.face_mask, len(mask)).ravel(), mask)
            snapshots.append([bridge._view(mesh.positions_xyz, mesh.vertex_count, 3).copy()
                              for mesh in (source, solve.head_mesh.contents, scalp.mesh.contents)])
            points = np.zeros(3, dtype=np.dtype(bridge.AhCardsMotionPoint))
            points["position"] = local
            points["normal"][:, 2] = 1.
            rig = dict(points=points, guides=np.zeros(1), rows=np.zeros(1), group_count=np.array(1),
                       head_center=np.zeros(3), neck_center_xy=np.zeros(2), neck_z=np.array([-.1, 0.]))
            return dict(vertices=local.copy(), colors=np.ones((3, 4)), normals=points["normal"],
                        indices=np.array([[0, 1, 2]], np.uint32), card_ranges=np.zeros(1), atlas_planes={},
                        motion_rig=rig, metadata=dict(frame=dict(origin_world=(0., 0., 0.))))

        with tempfile.TemporaryDirectory() as tmp, patch.object(bridge, "solve_cards_v2", side_effect=native):
            root = Path(tmp)
            results = []
            for command, delta in (("cards", np.zeros(3)), ("convert", offset)):
                folder = root / command
                folder.mkdir()
                hair, head, cap = _write_groom_fixture(folder, delta)
                mask = [1, 0] * (len(load_mesh(cap).indices) // 2)
                mask_path = folder / "mask.json"
                mask_path.write_text(json.dumps(mask), encoding="ascii")
                args = [command, str(hair), str(folder / "out"), "--format", "obj", "--export-motion-rig",
                        "--head", str(head), "--scalp", str(cap), "--scalp-mask", str(mask_path), "--scalp-flip-normals"]
                if command == "convert":
                    args += ["--target", "cards"]
                result = _dispatch(build_parser().parse_args(args))
                paths = [Path(item["path"]) for item in result["artifacts"]]
                mesh = load_mesh(next(p for p in paths if p.suffix == ".obj"))
                rig = json.loads(next(p for p in paths if p.suffix == ".json").read_text("utf-8"))
                frame = result["results"]["cards"]["frame"]
                results.append((mesh.positions, np.array([p["position"] for p in rig["points"]]),
                                np.array(frame["origin_world"]), np.array(rig["head_center"])))
                self.assertEqual(rig["points"][0]["normal"], [0., 0., 1.])
                np.testing.assert_array_equal(results[-1][0], results[-1][1])
            for near, far in zip(*snapshots):
                np.testing.assert_array_equal(far, near)
            for near, far in zip(*results):
                np.testing.assert_array_equal(far, near + offset)

    @unittest.skipUnless(_has_live_native_dll(), "Native DLL unavailable")
    def test_explicit_scalp_groom_at_far_world_origin(self):
        from anyhair.cli import _dispatch, build_parser

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            offset = np.array([2.**26, -2.**25, 2.**24])
            results = []
            for label, translation, command in (("near", np.zeros(3), "groom"), ("far", offset, "convert")):
                inputs = root / label
                inputs.mkdir()
                hair, head, scalp = _write_groom_fixture(inputs, translation)
                out = inputs / "out"
                flags = ("--groom-format",) if command == "convert" else ("--format",)
                args = [command, str(hair), str(out), "--head", str(head), "--scalp", str(scalp),
                        *flags, "scalp-obj", *_GROOM_ARGS]
                # Use real CLI parsing, native solve and export, while retaining the owned curves for precision checks.
                def capture(*args, **kwargs):
                    result = solve_groom_mesh(*args, **kwargs)
                    results.append(result)
                    return result

                with patch("anyhair.commands.solve_groom_mesh", side_effect=capture) as solve:
                    response = _dispatch(build_parser().parse_args(args))
                    self.assertIs(solve.call_args.kwargs["full_fields"], False)
                detail = response["results"]["groom"]
                self.assertEqual(detail["stats"]["scalp_mode"], "explicit_object")
                self.assertEqual(detail["stats"]["head_barrier_mode"], "closed")
                self.assertGreater(detail["curve_count"], 0)
                obj = load_mesh(response["artifacts"][0]["path"])
                np.testing.assert_array_equal(obj.positions, results[-1].scalp["positions_xyz"])
                np.testing.assert_array_equal(obj.corner_uvs,
                                              results[-1].scalp["vertex_uv"][obj.indices].reshape(-1, 2))
            near, far = results
            self.assertEqual(far.points["positions_xyz"].dtype, np.float64)
            np.testing.assert_array_equal(far.curves["offsets"], near.curves["offsets"])
            np.testing.assert_array_equal(far.curves["root_uv"], near.curves["root_uv"])
            np.testing.assert_array_equal(far.points["positions_xyz"], near.points["positions_xyz"] + offset)
            np.testing.assert_array_equal(far.scalp["positions_xyz"], near.scalp["positions_xyz"] + offset)
            for key in ("triangle_indices", "vertex_uv"):
                np.testing.assert_array_equal(far.scalp[key], near.scalp[key])
            np.testing.assert_array_equal(far.frame["origin_world"], near.frame["origin_world"] + offset)
            np.testing.assert_array_equal(far.stats["cranial_center_world"], near.stats["cranial_center_world"] + offset)

    @unittest.skipUnless(_has_live_native_dll(), "Native DLL unavailable")
    def test_lean_groom_extraction_preserves_export_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hair, head, scalp = map(load_mesh, _write_groom_fixture(root))
            config = dict(front_axis="NEG_Y", strand_count=750, points_per_strand=12, thread_count=1)
            bridge = import_addon_core("native_bridge")

            # Count every ABI view, including any arrays that might subsequently be discarded.
            def extract(**kwargs):
                with patch.object(bridge, "_view", wraps=bridge._view) as view:
                    groom = solve_groom_mesh(hair, config, scalp=scalp, head=head, **kwargs)
                return groom, view.call_count

            full, full_views = extract()
            lean, lean_views = extract(full_fields=False)
            omitted = {"ribbon_spread_xyz", "ribbon_finish", "ribbon_normal_xyz", "flyaway_gain", "parent_point_u"}
            self.assertEqual(full.points.keys() - lean.points.keys(), omitted)
            self.assertEqual(full_views - lean_views, len(omitted))
            self.assertEqual(sum(full.points[key].nbytes for key in omitted), 36 * full.point_count)
            for key, values in lean.points.items():
                np.testing.assert_array_equal(values, full.points[key])

            def export_hashes(groom, directory):
                files = [export_ue_groom_abc(groom, directory / "ue.abc"),
                         *export_xgen_bundle(groom, directory),
                         export_scalp_obj(groom, directory / "scalp.obj")]
                return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}

            self.assertEqual(export_hashes(full, root / "full"), export_hashes(lean, root / "lean"))

    @unittest.skipUnless(_has_live_native_dll() and BLUE_HAIR_FIXTURE.is_file(),
                         "Native DLL or fixture unavailable")
    def test_live_end_to_end_groom_cards_and_convert(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Standalone convert --target both using -o
            out_dir = tmp_path / "bundle"
            rc, stdout, _ = _run_cli(
                "convert", str(BLUE_HAIR_FIXTURE), "-o", str(out_dir),
                "--target", "both",
                "--groom-format", "ue-abc,xgen,scalp-obj",
                "--card-format", "glb,obj",
                "--export-atlas-pngs",
                "--export-motion-rig",
                "--json",
            )
            self.assertEqual(rc, int(ExitCode.OK), stdout)
            data = _parse_single_json(stdout)
            self.assertTrue(data["ok"])
            self.assertFalse(data["dry_run"])
            self.assertGreater(data["results"]["groom"]["curve_count"], 0)
            self.assertGreater(data["results"]["cards"]["triangle_count"], 0)

            manifest_path = Path(data["manifest_path"])
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(data["artifacts"]), 8)
            self.assertEqual(manifest["artifacts"], data["artifacts"])

            for art in data["artifacts"]:
                p = Path(art["path"])
                self.assertTrue(p.is_file(), f"Missing artifact {p}")
                raw = p.read_bytes()
                self.assertEqual(len(raw), art["bytes"])
                self.assertEqual(hashlib.sha256(raw).hexdigest(), art["sha256"])

            abc_art = next(a for a in data["artifacts"] if a["format"] == "ue-abc")
            self.assertEqual(Path(abc_art["path"]).read_bytes()[:5], b"Ogawa")

            glb_art = next(a for a in data["artifacts"] if a["format"] == "glb")
            reloaded = load_mesh(Path(glb_art["path"]))
            diag = inspect_mesh(reloaded)
            self.assertEqual(diag["triangle_count"], data["results"]["cards"]["triangle_count"])
            self.assertAlmostEqual(diag["uv_coverage"], 1.0, places=6)
            self.assertEqual(diag["non_finite_vertex_count"], 0)

            # 2. Direct single-file groom & cards with -o and positional
            abc_single = tmp_path / "single.abc"
            rc, stdout, _ = _run_cli("groom", str(BLUE_HAIR_FIXTURE), "-o", str(abc_single), "--preset", "LIGHT", "--json")
            self.assertEqual(rc, 0, stdout)
            self.assertTrue(_parse_single_json(stdout)["ok"])
            self.assertTrue(abc_single.is_file())
            self.assertEqual(abc_single.read_bytes()[:5], b"Ogawa")

            glb_single = tmp_path / "realistic_cards.glb"
            rc, stdout, _ = _run_cli("cards", str(BLUE_HAIR_FIXTURE), str(glb_single), "--style", "REALISTIC", "--json")
            self.assertEqual(rc, 0, stdout)
            self.assertTrue(_parse_single_json(stdout)["ok"])
            self.assertTrue(glb_single.is_file())
            self.assertEqual(glb_single.read_bytes()[:4], b"glTF")


if __name__ == "__main__":
    unittest.main()
