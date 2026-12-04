"""Run with python tests/test_xgen_export.py or Blender 5.3 in background mode.

Blender command (run from the project root):
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/test_xgen_export.py
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import dataclass, replace
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
from any_hair.core import xgen_export as xgen

try:
    import bpy
except ImportError:
    bpy = None


@contextmanager
def _scratch():
    stem = Path(os.environ.get("ANYHAIR_TEST_TMP", r"D:\Staging\mesh-to-groom"))
    with tempfile.TemporaryDirectory(prefix="xgen-test-", dir=stem if stem.is_dir() else None) as directory:
        try:
            yield Path(directory)
        finally:
            if bpy is not None:
                # Release imported Alembic cache handles before Windows unlinks them.
                bpy.ops.wm.read_factory_settings(use_empty=True)


def _metadata(raw: bytes) -> dict[str, str]:
    return dict(part.split("=", 1) for part in raw.decode("ascii").split(";") if part)


@dataclass(frozen=True)
class _Leaf:
    kind: int
    pod: int
    extent: int
    tags: dict[str, str]
    raw: bytes


@dataclass(frozen=True)
class _Compound:
    tags: dict[str, str]
    children: dict[str, _Compound | _Leaf]


@dataclass(frozen=True)
class _Object:
    tags: dict[str, str]
    props: _Compound
    children: dict[str, _Object]


class _OgawaReadback:
    """Read the static subset directly, including object and property headers."""

    def __init__(self, path: Path):
        self.raw = path.read_bytes()
        assert self.raw[:8] == b"Ogawa\xff\0\1"
        version, release, top, info, times, table = self._links(self._at("<Q", self.raw, 8))
        assert self._blob(version) == struct.pack("<i", 0)
        assert self._blob(release) == struct.pack("<i", 10809)
        assert self._blob(times) == struct.pack("<IdId", 1, 1., 1, 0.)
        self.info = _metadata(self._blob(info))
        self.meta = [b""]
        entries = self._blob(table)
        while entries:
            size = entries[0]
            self.meta.append(entries[1:1 + size])
            entries = entries[1 + size:]
        self.root = self._object(top, {})

    @staticmethod
    def _at(fmt: str, raw: bytes, offset: int):
        return struct.unpack_from(fmt, raw, offset)[0]

    def _links(self, address: int) -> tuple[int, ...]:
        assert 16 <= address < len(self.raw) and not address >> 63
        count = self._at("<Q", self.raw, address)
        return struct.unpack_from(f"<{count}Q", self.raw, address + 8)

    def _blob(self, address: int) -> bytes:
        assert address >> 63 == 1
        offset = address & ((1 << 63) - 1)
        if offset == 0:
            return b""
        size = self._at("<Q", self.raw, offset)
        assert 0 < size <= len(self.raw) - offset - 8
        return self.raw[offset + 8:offset + 8 + size]

    def _object(self, address: int, tags: dict[str, str]) -> _Object:
        properties, *children, header = self._links(address)
        raw = self._blob(header)[:-32]
        offset = 0
        objects = {}
        for child in children:
            size = self._at("<I", raw, offset)
            offset += 4
            name = raw[offset:offset + size].decode("ascii")
            offset += size
            meta_index = raw[offset]
            offset += 1
            if meta_index == 255:
                length = self._at("<I", raw, offset)
                offset += 4
                meta = raw[offset:offset + length]
                offset += length
            else:
                meta = self.meta[meta_index]
            assert name not in objects
            objects[name] = self._object(child, _metadata(meta))
        assert offset == len(raw)
        return _Object(tags, self._properties(properties, {}), objects)

    def _properties(self, address: int, tags: dict[str, str]) -> _Compound:
        if not address:
            return _Compound(tags, {})
        *children, header = self._links(address)
        raw = self._blob(header)
        offset = 0
        properties = {}
        for child in children:
            flags = self._at("<I", raw, offset)
            offset += 4
            size_hint = 1 << ((flags >> 2) & 3)
            kind, pod, extent = flags & 3, (flags >> 4) & 15, (flags >> 12) & 255

            def read_size() -> int:
                nonlocal offset
                size = int.from_bytes(raw[offset:offset + size_hint], "little")
                offset += size_hint
                return size

            if kind:
                assert read_size() == 1 and not flags & 0x300
            length = read_size()
            name = raw[offset:offset + length].decode("ascii")
            offset += length
            meta_index = (flags >> 20) & 255
            if meta_index == 255:
                length = read_size()
                meta = raw[offset:offset + length]
                offset += length
            else:
                meta = self.meta[meta_index]
            own_tags = _metadata(meta)
            assert name not in properties
            if kind == 0:
                properties[name] = self._properties(child, own_tags)
            else:
                sample, *dimensions = self._links(child)
                assert kind in (1, 2) and len(dimensions) == kind - 1
                assert all(not self._blob(dimension) for dimension in dimensions)
                blob = self._blob(sample)
                assert len(blob) >= 16
                properties[name] = _Leaf(kind, pod, extent, own_tags, blob[16:])
        assert offset == len(raw)
        return _Compound(tags, properties)


def _tags(scope: str, pod: str, extent: int, **extra: str) -> dict[str, str]:
    return {"geoScope": scope, "podName": pod, "podExtent": str(extent), "arrayExtent": "1",
            "isGeomParam": "true", **extra}


class _GeometryAssertions:
    def geometry(self, path, name, schema):
        archive = _OgawaReadback(path)
        self.assertEqual(archive.info["_ai_Application"], "AnyHair")
        root, = archive.root.children.values()
        self.assertEqual(root.tags, {"schema": "AbcGeom_Xform_v3", "schemaObjTitle": "AbcGeom_Xform_v3:.xform"})
        xform = root.props.children[".xform"].children
        self.assertEqual(xform[".inherits"], _Leaf(1, 0, 1, {}, b"\1"))
        self.assertEqual(xform[".ops"], _Leaf(1, 1, 1, {}, b"\x30"))
        self.assertEqual(xform[".vals"], _Leaf(1, 11, 16, {}, np.eye(4, dtype="<f8").tobytes()))
        shape = root.children[name]
        geometry = shape.props.children[".geom"]
        tags = {"schema": schema, "schemaBaseType": "AbcGeom_GeomBase_v1"}
        self.assertEqual(geometry.tags, tags)
        self.assertEqual(shape.tags, {**tags, "schemaObjTitle": schema + ":.geom"})
        return geometry.children

    def array(self, leaf, expected, pod, dtype, extent=1, tags=None):
        array = np.asarray(expected, dtype=dtype)
        self.assertEqual(leaf, _Leaf(2, pod, extent, tags or {}, array.tobytes()))

    def points(self, geometry, points):
        points = np.asarray(points, dtype="<f4")
        self.array(geometry["P"], points, 10, "<f4", 3, {"geoScope": "vtx", "interpretation": "point"})
        self.assertEqual(geometry[".selfBnds"], _Leaf(1, 11, 6, {"interpretation": "box"},
                         struct.pack("<6d", *points.min(axis=0), *points.max(axis=0))))

    def assert_curves(self, geometry, data, knots=None):
        self.points(geometry, data.points)
        self.array(geometry["nVertices"], data.n_vertices, 6, "<i4")
        self.assertEqual(geometry["curveBasisAndType"], _Leaf(1, 1, 4, {},
                         b"\0\0\2\2" if data.degree == 3 else b"\1\0\0\0"))
        self.assertNotIn(".orders", geometry)
        self.assertNotIn("w", geometry)
        if knots is not None:
            self.array(geometry[".knots"], knots, 10, "<f4")
        else:
            self.assertNotIn(".knots", geometry)
        self.array(geometry["width"], data.width, 10, "<f4", tags=_tags("vtx", "float32_t", 1))
        self.array(geometry["uv"], data.root_uv, 10, "<f4", 2,
                   _tags("uni", "float32_t", 2, interpretation="vector"))
        arbitrary = geometry[".arbGeomParams"].children
        self.assertEqual(arbitrary["groom_root_uv"], geometry["uv"])
        self.assertEqual(arbitrary["groom_width"], geometry["width"])
        self.array(arbitrary["groom_id"], data.groom_id, 6, "<i4", tags=_tags("uni", "int32_t", 1))
        self.array(arbitrary["groom_group_id"], data.groom_group_id, 6, "<i4", tags=_tags("uni", "int32_t", 1))
        if data.groom_color is None:
            self.assertNotIn("groom_color", arbitrary)
        else:
            self.array(arbitrary["groom_color"], data.groom_color, 10, "<f4", 3,
                       _tags("vtx", "float32_t", 3, interpretation="rgb"))


def _curves(counts=(2, 3), degree=1):
    return xgen.XGenCurveData(
        points=np.arange(sum(counts) * 3, dtype=np.float32).reshape(-1, 3),
        n_vertices=np.array(counts, dtype=np.int32),
        width=np.linspace(0.1, 0.2, sum(counts), dtype=np.float32),
        root_uv=np.array([[.15, .3], [.93, .65]], dtype=np.float32),
        groom_id=np.array([4, 17]), groom_group_id=np.array([0, 2]), degree=degree,
    )


class PurePythonTests(_GeometryAssertions, unittest.TestCase):
    def test_right_hand_rotation_and_unit_scale(self):
        self.assertEqual(float(np.linalg.det(xgen.MAYA_BASIS)), 1.)
        np.testing.assert_array_equal(xgen.MAYA_BASIS.T @ xgen.MAYA_BASIS, np.eye(3))
        np.testing.assert_array_equal(np.cross(xgen.MAYA_BASIS[:, 0], xgen.MAYA_BASIS[:, 1]),
                                      xgen.MAYA_BASIS[:, 2])
        points = np.array([[1., 2., 3.], [-.5, .25, .75]])
        expected = np.array([[100., 300., -200.], [-50., 75., -25.]])
        np.testing.assert_array_equal(xgen.blender_to_maya_cm(points), expected)
        np.testing.assert_array_equal(xgen.blender_to_maya_cm(points, 25.), expected / 4)
        for scale in [0., -1., np.nan, np.inf]:
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "scale_cm"):
                xgen.blender_to_maya_cm(points, scale)

    def test_exact_linear_schema(self):
        data = _curves()
        with _scratch() as scratch:
            archive = xgen.write_xgen_alembic(scratch / "poly.abc", data)
            self.assert_curves(self.geometry(archive, "Guides", "AbcGeom_Curve_v2"), data)

    def test_clamped_cubic_knots_preserve_endpoints_in_maya_and_alembic(self):
        data = _curves((4, 6), degree=3)
        knots = [0]*4 + [1]*4 + [0]*4 + [1, 2] + [3]*4
        with _scratch() as scratch:
            archive = xgen.write_xgen_alembic(scratch / "cubic.abc", data, profile=xgen.XGEN_INTERACTIVE)
            geometry = self.geometry(archive, "InteractiveGroom", "AbcGeom_Curve_v2")
            self.assert_curves(geometry, data, knots)
            # AbcImport removes the first and last Alembic knots for Maya's
            # compact knot format. Degree 3 requires three repeats there.
            values = np.frombuffer(geometry[".knots"].raw, dtype="<f4")
            cv = np.frombuffer(geometry["P"].raw, dtype="<f4").reshape(-1, 3)
            for start, count, knot_start in [(0, 4, 0), (4, 6, 8)]:
                sequence = values[knot_start:knot_start + count + 4]
                maya_knots = sequence[1:-1]
                self.assertEqual(len(maya_knots), count + 2)
                np.testing.assert_array_equal(maya_knots[:3], [0]*3)
                np.testing.assert_array_equal(maya_knots[-3:], [count - 3]*3)
                np.testing.assert_array_equal(cv[[start, start + count - 1]],
                                              data.points[[start, start + count - 1]])

    def test_polymesh_exact_indexed_uv_and_normal_winding(self):
        vertices = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [3, 1, 0]])
        faces = [[0, 1, 2, 3], [1, 4, 2]]
        uv = np.array([[0, 0], [.4, .1], [.1, .4], [.72, .2], [.91, .6], [.72, .8]])
        normals = np.array([[0, 0, 1], [0, .6, .8], [.6, 0, .8], [0, 0, 1],
                            [0, 0, 1], [-.6, 0, .8], [0, -.6, .8]])
        assigned = np.array([0, 1, 3, 2, 1, 4, 5])
        data = xgen.XGenScalpData(vertices, faces, uv, normals, assigned, "RootUV")
        with _scratch() as scratch:
            archive = xgen.write_xgen_alembic(scratch / "mesh.abc", scalp=data)
            geometry = self.geometry(archive, "Scalp", "AbcGeom_PolyMesh_v1")
            self.points(geometry, vertices)
            self.array(geometry[".faceCounts"], [4, 3], 6, "<i4")
            self.array(geometry[".faceIndices"], [3, 2, 1, 0, 2, 4, 1], 6, "<i4")
            order = [3, 2, 1, 0, 6, 5, 4]
            uv_geom = geometry["uv"]
            expected = _tags("fvr", "float32_t", 2, interpretation="vector", sourceName="RootUV")
            self.assertEqual(uv_geom.tags, expected)
            self.array(uv_geom.children[".vals"], uv, 10, "<f4", 2, expected)
            self.array(uv_geom.children[".indices"], assigned[order], 5, "<u4")
            self.array(geometry["N"], normals[order], 10, "<f4", 3,
                       _tags("fvr", "float32_t", 3, interpretation="normal"))

    def test_invalid_topology_uv_and_ids_do_not_replace_existing_archive(self):
        data = _curves()
        with _scratch() as scratch:
            archive = xgen.write_xgen_alembic(scratch / "existing.abc", data)
            before = archive.read_bytes()
            cases = [
                (replace(data, n_vertices=np.array([1, 4])), "at least 2"),
                (replace(data, n_vertices=np.array([2.4, 3.])), "int32"),
                (replace(data, degree=2), "endpoint-clamped"),
                (replace(data, width=np.array([-.01]*5)), "nonnegative"),
                (replace(data, groom_id=np.array([4, 4])), "unique"),
                (replace(data, groom_id=np.array([1, 2**32])), "int32"),
                (replace(data, root_uv=np.array([[0, np.nan], [1, .7]])), "finite"),
            ]
            for value, message in cases:
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    xgen.write_xgen_alembic(archive, value)
            self.assertEqual(archive.read_bytes(), before)
            self.assertEqual(list(scratch.iterdir()), [archive])

    def test_failed_main_archive_publish_restores_existing_companions(self):
        with _scratch() as scratch:
            scalp, new_script, archive = [scratch / name for name in ("groom_scalp.abc", "groom.py", "groom.abc")]
            scalp.write_bytes(b"original scalp")
            archive.write_bytes(b"original archive")
            actual_replace = Path.replace

            def locked_archive(pending, destination):
                if destination == archive:
                    raise PermissionError("Main archive is in use")
                return actual_replace(pending, destination)

            paths = (scalp, new_script, archive)
            with patch.object(Path, "replace", locked_archive), self.assertRaisesRegex(PermissionError, "in use"):
                xgen._publish_outputs(tuple((path, lambda stream: stream.write(b"new generation")) for path in paths))
            self.assertEqual(scalp.read_bytes(), b"original scalp")
            self.assertEqual(archive.read_bytes(), b"original archive")
            self.assertFalse(new_script.exists())
            self.assertEqual(set(scratch.iterdir()), {scalp, archive})

    def test_relative_maya_loader_is_syntactically_valid_for_both_profiles(self):
        for profile in (xgen.XGEN_GUIDES, xgen.XGEN_INTERACTIVE):
            with self.subTest(profile=profile):
                directory = Path("nonportable folder")
                path = directory / "Élan's Groom.abc"
                scalp = directory / "Élan's Groom_scalp.abc"
                script = xgen._maya_loader_script(path, profile=profile, scalp_path=scalp, group_name="AnyHair_XGen_Elan")
                ast.parse(script)
                compile(script, "groom_maya_xgen.py", "exec")
                self.assertNotIn(str(directory), script)
                self.assertIn(repr(path.name), script)
                self.assertIn(repr(scalp.name), script)
                self.assertIn("__file__", script)
                self.assertIn("xg.modifyFaceBinding", script)
                self.assertIn('cmds.createNode("xgmCurveToSpline"', script)


@unittest.skipUnless(bpy is not None, "requires Blender 5.3")
class BlenderRoundTripTests(_GeometryAssertions, unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    @staticmethod
    def _attr(data, name, kind, domain, values, field="value"):
        attr = data.attributes.new(name, kind, domain)
        attr.data.foreach_set(field, np.ascontiguousarray(values).ravel())

    def _fixture(self, *, with_guides=True, mirrored=False):
        vertices = np.array([[0, 0, 0], [.14, 0, 0], [.14, .12, 0], [0, .12, 0], [.20, .07, .024]])
        faces = [(0, 1, 2, 3), (1, 4, 2)]
        uv = np.array([[.08, .1], [.51, .12], [.52, .48], [.07, .49],
                       [.63, .16], [.95, .31], [.68, .71]], np.float32)
        mesh = bpy.data.meshes.new("ScalpMesh")
        mesh.from_pydata(vertices.tolist(), [], faces)
        mesh.update()
        mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv.ravel())
        wrong_uv = mesh.uv_layers.new(name="OtherUV")
        mesh.uv_layers.active = wrong_uv
        scalp = bpy.data.objects.new("Groom | Scalp", mesh)
        bpy.context.collection.objects.link(scalp)
        scalp["is_groom_scalp"] = True
        scalp.location = (.17, -.38, .52)
        scalp.rotation_euler = (.31, -.20, .15)
        scalp.scale = (-1.25 if mirrored else 1.25, 1.25, 1.25)
        authored_width = .00075

        def curves(name, counts, pins, first_id, is_guide):
            geometry = bpy.data.hair_curves.new(name)
            geometry.add_curves(counts)
            geometry.set_types(type="NURBS")
            self._attr(geometry, "nurbs_order", "INT8", "CURVE", np.full(len(counts), 4, np.int32))
            self._attr(geometry, "knots_mode", "INT8", "CURVE", np.ones(len(counts), np.int32))
            geometry.surface, geometry.surface_uv_map = scalp, "UVMap"
            uv_map = [uv[:3], uv[-3:]]
            triangles = [vertices[list(faces[0][:3])], vertices[list(faces[1])]]
            roots = np.array([np.array(bary) @ triangles[row] for row, bary in pins])
            root_uv = np.array([np.array(bary) @ uv_map[row] for row, bary in pins], np.float32)
            points = []
            for root, count in zip(roots, counts):
                step = np.linspace(0, 1, count)
                points.extend(root + np.column_stack((.04 * step**2, -.023 * step, .10 * step)))
            geometry.position_data.foreach_set("vector", np.array(points, np.float32).ravel())
            self._attr(geometry, "surface_uv_coordinate", "FLOAT2", "CURVE", root_uv, "vector")
            self._attr(geometry, "groom_id", "INT", "CURVE", first_id + 4 * np.arange(len(counts), dtype=np.int32))
            self._attr(geometry, "lock_id", "INT", "CURVE", np.arange(len(counts), dtype=np.int32) + 7)
            self._attr(geometry, "radius", "FLOAT", "POINT", np.full(len(points), authored_width, np.float32))
            if is_guide:
                self._attr(geometry, "groom_width", "FLOAT", "POINT", np.full(len(points), .001, np.float32))
            rgb = np.tile(np.array([.4, .2, .7, .9], np.float32), (len(points), 1))
            self._attr(geometry, "source_color", "FLOAT_COLOR", "POINT", rgb, "color")
            obj = bpy.data.objects.new(name, geometry)
            bpy.context.collection.objects.link(obj)
            obj.parent = scalp
            return obj

        roots = [(0, [.6, .21, .19]), (1, [.53, .17, .30]), (0, [.16, .21, .63])]
        guide = curves("Groom | Guides", [4, 6], roots[:2], 1, True) if with_guides else None
        groom = curves("Groom", [5, 4, 7], roots, 30, False)
        groom["any_hair_generated"] = True
        if guide is not None:
            guide["any_hair_guides"] = True
            guide.hide_viewport = guide.hide_render = True
            groom["any_hair_guide_object"] = guide

        # Exercise actual Finish evaluation with extra strands and a radius
        # change. The modifier copies each parent's other point/curve fields.
        finish = bpy.data.node_groups.new("AnyHair | Finish", "GeometryNodeTree")
        for direction in ("INPUT", "OUTPUT"):
            finish.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
        source = finish.nodes.new("NodeGroupInput")
        result = finish.nodes.new("NodeGroupOutput")
        duplicate = finish.nodes.new("GeometryNodeDuplicateElements")
        duplicate.domain = "SPLINE"
        duplicate.inputs["Amount"].default_value = 2
        radius = finish.nodes.new("GeometryNodeSetCurveRadius")
        radius.inputs["Radius"].default_value = .0015
        finish.links.new(source.outputs["Geometry"], duplicate.inputs["Geometry"])
        finish.links.new(duplicate.outputs["Geometry"], radius.inputs["Curve"])
        finish.links.new(radius.outputs["Curve"], result.inputs["Geometry"])
        groom.modifiers.new("Finish | Density, Radius, Clump, Flyaways", "NODES").node_group = finish
        bpy.context.view_layer.update()
        scalp.hide_viewport = True
        return scalp, guide, groom, faces, uv

    @staticmethod
    def _import(path, kind):
        before = set(bpy.context.scene.objects)
        result = bpy.ops.wm.alembic_import(filepath=str(path), as_background_job=False)
        assert result == {"FINISHED"}, result
        found, = [obj for obj in bpy.context.scene.objects if obj not in before and obj.type == kind]
        return found

    @staticmethod
    def _world(obj, points):
        from mathutils import Vector
        return np.array([tuple(obj.matrix_world @ Vector(point)) for point in points])

    @staticmethod
    def _maya_expected(world):
        # Independent from the implementation and the MAYA_BASIS test.
        return np.column_stack((world[:, 0], world[:, 2], -world[:, 1])) * 100.

    def _assert_roundtrip(self, profile):
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree

        with _scratch() as scratch:
            scalp, guide, groom, faces, expected_uv = self._fixture()
            result = xgen.export_xgen_groom(bpy.context, groom, scratch / "Wavy Groom.abc", profile=profile)
            self.assertEqual(result.profile, profile)
            self.assertEqual(result.unit_scale_cm, 100.)
            self.assertEqual(result.scalp_face_count, 2)
            self.assertEqual(result.scalp_path.name, "Wavy Groom_scalp.abc")
            self.assertEqual(result.script_path.name, "Wavy Groom_maya_xgen.py")
            self.assertTrue(guide.hide_viewport)
            self.assertTrue(scalp.hide_viewport)
            ast.parse(result.script_path.read_text(encoding="utf-8"))
            self.assertIn(repr(profile), result.script_path.read_text(encoding="utf-8"))

            if profile == xgen.XGEN_GUIDES:
                source = guide
                name = "Guides"
                expected_counts = [4, 6]
                expected_ids = [1, 5]
                expected_groups = [7, 8]
                diameter = float(np.float32(.001))
            else:
                source = groom.evaluated_get(bpy.context.evaluated_depsgraph_get())
                name = "InteractiveGroom"
                expected_counts = [5, 5, 4, 4, 7, 7]
                expected_ids = [30, 39, 34, 40, 38, 41]
                expected_groups = [7, 7, 8, 8, 9, 9]
                diameter = float(np.float32(.0015)) * 2.
            self.assertEqual((result.curve_count, result.point_count), (len(expected_counts), sum(expected_counts)))
            world = self._world(source, [point.vector for point in source.data.position_data])
            root_uv = [tuple(item.vector) for item in source.data.attributes["surface_uv_coordinate"].data]
            geometry = self.geometry(result.abc_path, name, "AbcGeom_Curve_v2")
            # Blender matrices are single precision. Compute the expected raw
            # writer values from individual matrix components in double precision.
            matrix = np.array(source.matrix_world, np.float64)
            local = np.array([item.vector[:] for item in source.data.position_data], np.float64)
            direct = local @ matrix[:3, :3].T + matrix[:3, 3]
            expected_xyz = self._maya_expected(direct).astype("<f4")
            width = np.full(len(local), diameter * np.sqrt(np.mean(np.sum(matrix[:3, :3] ** 2, axis=0))) * 100., dtype="<f4")
            color = np.tile([.4, .2, .7], (len(local), 1))
            knots = [k for c in expected_counts for k in [0]*4 + list(range(1, c - 3)) + [c - 3]*4]
            expected = xgen.XGenCurveData(expected_xyz, np.array(expected_counts), width, np.array(root_uv),
                                          np.array(expected_ids), np.array(expected_groups), color, degree=3)
            self.assert_curves(geometry, expected, knots)

            imported_groom = self._import(result.abc_path, "CURVES")
            self.assertEqual([c.points_length for c in imported_groom.data.curves], expected_counts)
            for prop, value in (("curve_type", 3), ("nurbs_order", 4), ("knots_mode", 1)):
                self.assertEqual([item.value for item in imported_groom.data.attributes[prop].data],
                                 [value] * len(expected_counts))
            points = self._world(imported_groom, [point.vector for point in imported_groom.data.position_data])
            np.testing.assert_allclose(points, world * 100., atol=1e-4, rtol=0.)
            ends = np.cumsum(expected_counts)
            starts = ends - expected_counts
            endpoint_rows = np.r_[starts, ends - 1]
            np.testing.assert_allclose(self._maya_expected(points[endpoint_rows] / 100.),
                                       self._maya_expected(world[endpoint_rows]), atol=1e-4, rtol=0.)
            np.testing.assert_allclose([item.value for item in imported_groom.data.attributes["radius"].data],
                                       width * .5, atol=1e-6, rtol=0.)

            imported_scalp = self._import(result.scalp_path, "MESH")
            mesh = imported_scalp.data
            self.assertEqual((len(mesh.vertices), len(mesh.polygons)), (5, 2))
            scalp_points = self._world(imported_scalp, [vertex.co for vertex in mesh.vertices])
            np.testing.assert_allclose(scalp_points, self._world(scalp, [v.co for v in scalp.data.vertices]) * 100.,
                                       atol=1e-4, rtol=0.)
            self.assertEqual([tuple(face.vertices) for face in mesh.polygons], faces)
            np.testing.assert_array_equal([uv.vector[:] for uv in mesh.uv_layers["UVMap"].uv], expected_uv)
            # Check both geometric winding and split normal directions.
            to_world = scalp.matrix_world.to_3x3().inverted().transposed()
            local_normals = [normal.vector for normal in scalp.data.corner_normals]
            expected_normal = np.array([(to_world @ normal).normalized()[:] for normal in local_normals])
            actual_normal = [normal.vector[:] for normal in mesh.corner_normals]
            np.testing.assert_allclose(actual_normal, expected_normal, atol=2e-4, rtol=0.)
            scalp_geo = self.geometry(result.scalp_path, "Scalp", "AbcGeom_PolyMesh_v1")
            # Polygon order is reversed only on disk. Compare physical normal
            # directions in Maya's basis as a positive winding control.
            self.array(scalp_geo[".faceIndices"], [3, 2, 1, 0, 2, 4, 1], 6, "<i4")
            self.array(scalp_geo[".faceCounts"], [4, 3], 6, "<i4")
            np.testing.assert_allclose(np.frombuffer(scalp_geo["N"].raw, "<f4").reshape(-1, 3),
                                       expected_normal[[3, 2, 1, 0, 6, 5, 4]] @ xgen.MAYA_BASIS.T,
                                       rtol=0., atol=2e-6)
            bvh = BVHTree.FromPolygons(scalp_points.tolist(), faces)
            for index in starts:
                _, _, _, distance = bvh.find_nearest(Vector(points[index]))
                self.assertLessEqual(distance, 1e-3, f"Detached guide at index {index}")

    def test_classic_guides_and_binding_scalp_roundtrip(self):
        self._assert_roundtrip(xgen.XGEN_GUIDES)

    def test_interactive_evaluated_groom_and_scalp_roundtrip(self):
        self._assert_roundtrip(xgen.XGEN_INTERACTIVE)

    def test_missing_guides_fallback_cap_and_optional_sidecars(self):
        with _scratch() as scratch:
            _, guide, groom, _, _ = self._fixture(with_guides=False)
            self.assertIsNone(guide)
            options = dict(export_scalp=False, export_maya_script=False, max_curves=2)
            classic = xgen.export_xgen_groom(bpy.context, groom, scratch / "fallback.abc", **options)
            self.assertEqual((classic.curve_count, classic.point_count, classic.scalp_face_count), (2, 9, 0))
            self.assertIsNone(classic.scalp_path)
            self.assertIsNone(classic.script_path)
            raw = xgen.export_xgen_groom(bpy.context, groom, scratch / "base.abc", profile=xgen.XGEN_INTERACTIVE,
                                         evaluate_modifiers=False, **options)
            self.assertEqual((raw.curve_count, raw.point_count), (2, 9))
            capped = xgen.export_xgen_groom(bpy.context, groom, scratch / "capped.abc", profile=xgen.XGEN_INTERACTIVE,
                                            **options)
            self.assertEqual((capped.curve_count, capped.point_count), (2, 9))
            geom = self.geometry(capped.abc_path, "InteractiveGroom", "AbcGeom_Curve_v2")
            # Sampling stride selects rows 0 and 3 from the six evaluated fibers.
            self.array(geom["nVertices"], [5, 4], 6, "<i4")
            self.assertEqual(len(list(scratch.iterdir())), 3)

    def test_linear_roundtrip_preserves_poly_basis_and_every_cv(self):
        data = _curves()
        with _scratch() as scratch:
            path = xgen.write_xgen_alembic(scratch / "linear.abc", data)
            curves = self._import(path, "CURVES").data
            self.assertEqual([curve.points_length for curve in curves.curves], [2, 3])
            self.assertEqual([item.value for item in curves.attributes["curve_type"].data], [1, 1])
            expected = data.points[:, [0, 2, 1]] * [1., -1., 1.]
            np.testing.assert_array_equal([point.vector[:] for point in curves.position_data], expected)
            np.testing.assert_allclose([item.value for item in curves.attributes["radius"].data],
                                       data.width / 2., atol=1e-7, rtol=0.)

    def test_reflected_scalp_keeps_outward_normals_and_corner_uvs(self):
        with _scratch() as scratch:
            scalp, _, groom, faces, uv = self._fixture(mirrored=True)
            result = xgen.export_xgen_groom(bpy.context, groom, scratch / "mirrored.abc", export_maya_script=False)
            imported = self._import(result.scalp_path, "MESH")
            self.assertEqual([tuple(face.vertices) for face in imported.data.polygons], [face[::-1] for face in faces])
            np.testing.assert_array_equal([item.vector[:] for item in imported.data.uv_layers["UVMap"].uv],
                                          uv[[3, 2, 1, 0, 6, 5, 4]])
            transform = scalp.matrix_world.to_3x3().inverted().transposed()
            expected = np.array([(transform @ face.normal).normalized()[:] for face in scalp.data.polygons])
            np.testing.assert_allclose([face.normal[:] for face in imported.data.polygons], expected, atol=1e-5, rtol=0.)

    def test_missing_binding_uv_and_unsupported_degree_fail_before_export(self):
        with _scratch() as scratch:
            scalp, _, groom, _, _ = self._fixture(with_guides=False)
            path = scratch / "must_not_exist.abc"
            scalp.data.uv_layers.remove(scalp.data.uv_layers["UVMap"])
            with self.assertRaisesRegex(ValueError, "referenced UV map"):
                xgen.export_xgen_groom(bpy.context, groom, path)
            self.assertTrue(scalp.hide_viewport)
            groom.data.set_types(type="CATMULL_ROM")
            with self.assertRaisesRegex(ValueError, "endpoint-clamped cubic"):
                xgen.export_xgen_groom(bpy.context, groom, path, export_scalp=False)
            groom.data.set_types(type="NURBS")
            groom.data.attributes["nurbs_order"].data[0].value = 3
            with self.assertRaisesRegex(ValueError, "endpoint-clamped cubic"):
                xgen.export_xgen_groom(bpy.context, groom, path, export_scalp=False)
            self.assertEqual(list(scratch.iterdir()), [])


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else ([] if bpy else sys.argv[1:])
    result = unittest.main(argv=[__file__, *argv], exit=False, verbosity=2)
    if not result.result.wasSuccessful():
        raise RuntimeError("XGen export tests failed")
