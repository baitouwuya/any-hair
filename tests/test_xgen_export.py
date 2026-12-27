"""Run with python tests/test_xgen_export.py or Blender 5.3 in background mode.

Blender command (run from the project root):
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/test_xgen_export.py
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import dataclass, replace
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
from any_hair.core import xgen_export as xgen
from any_hair.core import xgen_guides as guides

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
    def archive_root(self, path):
        archive = _OgawaReadback(path)
        self.assertEqual(archive.info["_ai_Application"], "AnyHair")
        root, = archive.root.children.values()
        return root

    def assert_identity(self, obj):
        self.assertEqual(obj.tags, {"schema": "AbcGeom_Xform_v3", "schemaObjTitle": "AbcGeom_Xform_v3:.xform"})
        xform = obj.props.children[".xform"].children
        self.assertEqual(xform[".inherits"], _Leaf(1, 0, 1, {}, b"\1"))
        self.assertEqual(xform[".ops"], _Leaf(1, 1, 1, {}, b"\x30"))
        self.assertEqual(xform[".vals"], _Leaf(1, 11, 16, {}, np.eye(4, dtype="<f8").tobytes()))

    def shape_geometry(self, shape, schema):
        geometry = shape.props.children[".geom"]
        tags = {"schema": schema, "schemaBaseType": "AbcGeom_GeomBase_v1"}
        self.assertEqual(geometry.tags, tags)
        self.assertEqual(shape.tags, {**tags, "schemaObjTitle": schema + ":.geom"})
        return geometry.children

    def geometry(self, path, name, schema):
        root = self.archive_root(path)
        self.assert_identity(root)
        self.assertEqual(list(root.children), [name])
        return self.shape_geometry(root.children[name], schema)

    def guide_geometries(self, path, count, layout=None):
        root = self.archive_root(path)
        self.assert_identity(root)
        layers = layout.layers if layout is not None and len(set(layout.layers)) > 1 else ["Guides"] * count
        self.assertEqual(list(root.children), sorted(set(layers)))
        names = [f"guide_{i + 1:04d}" for i in range(count)]
        for layer, group in root.children.items():
            self.assert_identity(group)
            self.assertEqual(list(group.children), [name for name, key in zip(names, layers) if key == layer])
        for name, layer in zip(names, layers):
            transform = root.children[layer].children[name]
            self.assert_identity(transform)
            self.assertEqual(list(transform.children), [name + "Shape"])
            yield self.shape_geometry(transform.children[name + "Shape"], "AbcGeom_Curve_v2")

    def assert_guides(self, path, data):
        start = 0
        for i, geom in enumerate(self.guide_geometries(path, len(data.n_vertices), data.layout)):
            count = int(data.n_vertices[i])
            station, row = slice(start, start + count), slice(i, i + 1)
            self.assert_curves(geom, xgen.XGenCurveData(
                data.points[station], data.n_vertices[row], data.width[station], data.root_uv[row],
                data.groom_id[row], data.groom_group_id[row],
                None if data.groom_color is None else data.groom_color[station], data.degree,
            ), self.knots([count]) if data.degree == 3 else None)
            start += count

    @staticmethod
    def knots(counts):
        return [k for n in counts for k in [0] * 4 + list(range(1, n - 3)) + [n - 3] * 4]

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


def _strip(n):
    vertices = np.array([(i, j, 0.) for i in range(n+1) for j in (0, 1)])
    faces = np.array([[a, a+2, a+3, a+1] for a in range(0, 2*n, 2)])
    return xgen.XGenScalpData(vertices, faces, vertices[:, :2], np.tile([0., 0., 1.], (4*n, 1)), faces.ravel())


def _guides(paths, degree=1, **columns):
    points = np.concatenate(paths).astype("<f4")
    n = len(paths)
    return xgen.XGenCurveData(points, np.array(list(map(len, paths))), np.linspace(.2, .01, len(points)),
                              np.zeros((n, 2)), np.arange(n) + 10, np.arange(n) + 20, points * .125,
                              degree, {k: np.asarray(v) for k, v in columns.items()} or None)


class ClassicPreparationTests(_GeometryAssertions, unittest.TestCase):
    def test_distinct_pins_cannot_drive_one_shaft_twice(self):
        t = np.linspace(0., 1., 20)
        def path(start, lane):
            return np.column_stack((lane + (start-lane)*np.maximum(1.-5*t, 0.), .4+0*t, 14*t))
        data = _guides([path(.3, .5), path(.6, .55), path(1.4, 1.45), path(2.4, 2.4)],
                       degree=3, braid_bundle=[4]*4, updo_region=[2]*4)
        for cap in (3, 320):
            result = xgen._limit_curves(data, xgen.XGEN_GUIDES, cap, 12, _strip(3))
            self.assertEqual(len(result.n_vertices), 3)
            self.assertEqual(len(set(result.groom_id) & {10, 11}), 1)
            self.assertEqual(len(set(result.layout.regions)), 1)
        complete = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 0, _strip(3))
        np.testing.assert_array_equal(complete.points, data.points)

    def test_shifted_longer_witness_and_low_cv_fit_keep_forward_tip(self):
        t = np.linspace(0., 1., 28)
        master = np.column_stack((.6*np.sin(5*t), 0*t, 14*t))
        witness = master + np.column_stack((.45*np.sin(12*t), .4*t, 3.6*t))
        recovered = guides._restore_detail(master, witness)
        np.testing.assert_array_equal(recovered[[-2, -1]], master[[-2, -1]])
        self.assertGreater(np.max(np.abs(recovered - master)), .15)
        for count in (4, 8, 16):
            q, _, _ = guides.fit_cubic(recovered, count)
            self.assertGreater((q[-1]-q[-2]) @ (master[-1]-master[-2]), 0.)
            samples = guides.evaluate(q, np.linspace(.75, 1., 129))
            self.assertGreater(np.diff(samples[:, 2]).min(), 0.)

    def test_distant_crossing_is_not_a_duplicate_or_a_shared_fringe_lock(self):
        t = np.linspace(0., 1., 24)
        bodies = np.array([np.column_stack((x, 8.-12*t, 1.+8*t)) for x in (6*t-4, 4-6*t, 6*t-3)])
        self.assertFalse(guides._coincident(bodies[0], bodies[1:]).any())
        conflicts = guides._fringe_crossings(bodies, np.arange(3))
        self.assertIn(1, conflicts[0])
        self.assertNotIn(2, conflicts[0])
        # A second curtain may project across the first at a different depth.
        bodies[1, :, 2] += 3.
        self.assertNotIn(1, guides._fringe_crossings(bodies, np.arange(3))[0])

    def test_growth_checks_translated_canopy_and_anterior_clearance(self):
        t = np.linspace(0., 1., 24)
        surface = guides.Surface(_strip(4))
        swept = np.array([np.column_stack((.5+2*t, 1.+np.sin(np.pi*t), .5*t))])
        canopy = guides._Crown(surface, swept)
        self.assertFalse(canopy.unsupported(swept)[0])
        self.assertTrue(canopy.unsupported(swept+[0., 1.8, 0.])[0])
        centers = np.array([[-10., 0., 0.], [8., 0., 0.], [0., 11., -9.5], [0., 11., 9.5]])
        paths = np.array([np.column_stack((x+0*t, 10.-18*t, t*0.)) for x in (4., 10., 12., 13., 14., 15.)])
        room = guides._jaw_clearance(centers, paths, np.full(6, 2))
        self.assertLess(room[0], 0.)
        self.assertGreater(room[-1], 3.)
        self.assertIsNone(guides._jaw_clearance(centers, paths, np.zeros(6)))

    def test_forehead_coverage_and_single_crest_mass(self):
        t = np.linspace(0., 1., 12)
        paths = [np.column_stack((x+0*t, .5+0*t, 8*t)) for x in (.5, 1.5, 2.5, 3.5, 4.5)]
        paths[-1][:, 1] += 6*t
        data = _guides(paths, degree=3, foreground_tier=[0, 2, 2, 0, 0])
        groups = np.repeat(data.groom_group_id, [1000, 200, 200, 1000, 100])
        layout = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 0, _strip(5), render_groups=groups).layout
        self.assertTrue(np.all(np.maximum.reduce(list(layout.face_regions.values())) > 0))
        counts = {k: np.asarray(layout.density[k][1])[mask].sum() for k, mask in layout.face_regions.items()}
        population = 32000 * counts['ahoge'] / sum(counts.values())
        self.assertGreater(population, 20)
        self.assertLess(population, 50)

    def test_hanging_plait_keeps_separate_sockets_and_multi_guide_lanes(self):
        t = np.linspace(0., 1., 20)
        paths = [np.column_stack((1.1+.25*i+(2. if i < 3 else -2.)*np.sin(9*t), .5-drop*t, 2*t))
                 for i, drop in enumerate([32.]*6+[7., 8.])]
        data = _guides(paths, degree=3, braid_bundle=[1]*8, updo_region=[2]*8)
        groups = np.repeat(data.groom_group_id, 20)
        layout = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 0, _strip(5), render_groups=groups).layout
        self.assertTrue(all('hanging' in name for name in layout.layers[:6]))
        self.assertTrue(all('hanging' not in name for name in layout.layers[6:]))
        self.assertGreaterEqual(len(set(layout.layers[:6])), 2)
        for name in set(layout.layers[:6]):
            self.assertGreaterEqual(np.count_nonzero(layout.layers == name), 2)

    def test_asymmetric_fringe_and_cheeks_keep_both_sides(self):
        # A side part can place most forehead pins on one side of the skull.
        x = [-8, -7, -6, -5, -4, -3, 6, 8, 0]
        paths = [[(a, 8, 1), (a, 4, 5), (a, -3, 7)] for a in x]
        data = _guides(paths, foreground_tier=[2]*7 + [1, 0], updo_region=[-1]*8 + [1])
        result = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 0)
        self.assertEqual(result.layout.layers.tolist(), ["fringe"]*8 + ["bun"])

    def test_same_stem_and_tip_do_not_merge_opposing_loops_or_returning_wisp(self):
        paths = []
        for x, bend, lift in ((.25, 5, 0), (.75, -5, 0), (1.25, 5, 0), (2.25, 5, 9)):
            paths.append([(x, .5, 0), (x, .5, 5), (x+bend, .5+lift, 10), (x, .5, 15)])
        result = xgen._limit_curves(_guides(paths), xgen.XGEN_GUIDES, 0, 0, _strip(3))
        keys = list(zip(result.layout.layers, result.layout.regions))
        self.assertEqual(keys[0], keys[2])
        self.assertNotEqual(keys[0][0], keys[1][0])  # same face needs two descriptions
        self.assertNotEqual(keys[0], keys[3])
        for name, labels in result.layout.face_regions.items():
            self.assertEqual(set(labels) - {0}, set(result.layout.regions[result.layout.layers == name]))

    def test_pin_on_shared_edge_and_follower_density_budget(self):
        scalp = _strip(4)
        paths = [[(x, .5, 0), (x, .5, 8)] for x in (1., 1.8, 2.6, 3.8)]
        data = _guides(paths, foreground_tier=[2, 0, 0, 0], root_triangle=[0, 2, 4, 6])
        # Even without growth-radius expansion, either adjacent face can be
        # returned by Maya for the x=1 pin. Neither face can lose its label.
        plain = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 0, scalp).layout
        np.testing.assert_array_equal(plain.face_regions["fringe"][:2], [1, 1])
        groups = np.repeat(data.groom_group_id, [18, 3, 4, 5])
        layout = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 0, scalp, render_groups=groups).layout
        np.testing.assert_array_equal(layout.face_regions["fringe"][:2], [1, 1])
        total = sum(np.asarray(layout.density[key][1])[mask].sum()
                    for key, mask in layout.face_regions.items())
        self.assertAlmostEqual(total / 10000., 4., delta=.001)
        # A repeated or ambiguous lock ID is not a one-to-one follower assignment.
        wrong = replace(data, groom_group_id=np.full(4, 20))
        self.assertIsNone(xgen._limit_curves(wrong, xgen.XGEN_GUIDES, 0, 0, scalp, render_groups=groups).layout.density)

    def test_render_sibling_recovers_bends_but_never_moves_the_exit_or_tip(self):
        t = np.linspace(0., 1., 20)
        master = np.column_stack((0.*t, 0.*t, 35.*t))
        witness = master.copy()
        witness[:, 0] = np.sin(6.*np.pi*t)
        restored = guides._restore_detail(master, witness)
        np.testing.assert_array_equal(restored[[0, 1, 2, -1]], master[[0, 1, 2, -1]])
        u = np.linspace(.25, .85, 129)
        target = guides.evaluate(witness, u)
        self.assertLess(np.linalg.norm(guides.evaluate(restored, u) - target),
                        .25 * np.linalg.norm(guides.evaluate(master, u) - target))
        np.testing.assert_array_equal(guides._restore_detail(master, witness + [8., 0., 0.]), master)

    def test_default_preserves_distal_plait_turns_and_explicit_cap(self):
        t = np.linspace(0., 1., 96)
        path = np.column_stack((np.sin(12*np.pi*t), .6*np.cos(12*np.pi*t), 42*t))
        data = _guides([path], degree=3, scalp_gather_end=[12])
        reduced = xgen._limit_curves(data, xgen.XGEN_GUIDES, 320, xgen.DEFAULT_GUIDE_CV_COUNT)
        self.assertEqual(len(reduced.points), 24)
        trace = guides.evaluate(reduced.points, np.linspace(0., 1., 513))[:, 0]
        extrema = trace[1:-1][np.diff(np.sign(np.diff(trace))) != 0]
        self.assertGreaterEqual(np.count_nonzero(abs(extrema) > .45), 11)
        self.assertEqual(len(xgen._limit_curves(data, xgen.XGEN_GUIDES, 320, 10).points), 10)
        np.testing.assert_array_equal(reduced.points[[0, -1]], data.points[[0, -1]])

    def test_socket_density_and_selected_ptex_support_follow_footprint(self):
        # Half the donors occupy just two faces. Counterflow noise on the
        # long strip must not get a protected region for every isolated root.
        roots = list(np.arange(30) + .5) + list(np.linspace(30.1, 31.9, 30))
        paths = [[(x, .5, 0), (x, .5 + (-1 if i % 7 == 3 else 1), .25)]
                 for i, x in enumerate(roots)]
        data = _guides(paths, updo_region=[0]*30 + [1]*30)
        result = xgen._limit_curves(data, xgen.XGEN_GUIDES, 18, 0, _strip(32))
        self.assertEqual(len(result.n_vertices), 18)
        self.assertEqual(np.count_nonzero(result.layout.layers == "bun"), 3)
        for name, face_labels in result.layout.face_regions.items():
            selected = result.layout.regions[result.layout.layers == name]
            labels, counts = np.unique(selected, return_counts=True)
            self.assertTrue(np.all(counts >= 3))
            self.assertEqual(set(face_labels) - {0}, set(labels))
        self.assertTrue(np.all(np.maximum.reduce(list(result.layout.face_regions.values())) > 0))

    def test_long_curved_launch_tracks_evaluated_source_at_physical_stations(self):
        t = np.linspace(0., 1., 70)
        path = np.column_stack((52*t*t, .5*np.sin(5*t), .6*(1-np.exp(-20*t)) + 2*np.sin(4*t)**2))
        data = _guides([path], degree=3)
        reduced = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 10)

        def launch(controls):
            evaluated = guides.evaluate(controls, np.linspace(0., 1., 2001))
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(evaluated, axis=0), axis=1))]
            return np.stack([np.interp(np.linspace(0, 2.5, 101), arc, axis) for axis in evaluated.T], axis=1)

        error = np.linalg.norm(launch(data.points) - launch(reduced.points), axis=1)
        self.assertLess(error.mean(), .08)  # 0.8 mm mean over the first 25 mm.
        self.assertTrue(np.all(np.isfinite(reduced.points)))

    def test_inset_pin_does_not_amplify_vanishing_basis_weights(self):
        points = np.column_stack((np.arange(15), np.full(15, .5), np.linspace(-.1, .9, 15)))
        points[1, 2] = -.08
        data = _guides([points], degree=3)
        fitted = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 10, _strip(15))
        np.testing.assert_array_equal(fitted.points[[0, -1]], data.points[[0, -1]])
        self.assertLess(np.max(np.abs(fitted.points[:, 2])), 2.)

    def test_partial_component_throat_and_shared_layer_root(self):
        paths = [[(x, 0, 0), (x, 0, .4), (1, 0, 1), (1, 0, 2), (x, 0, 3), (x, 0, 4)]
                 for x in (0, 1, 2)]
        paths.append([(3, 0, 0), (3, 0, 1)])
        data = _guides(paths, source_component=[0, 0, 0, 1])
        layout = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 0).layout
        self.assertEqual(layout.layers.tolist(), ["tail_01"]*3 + ["base_hair"])
        untagged = replace(data, semantics=None)
        self.assertIs(xgen._limit_curves(untagged, xgen.XGEN_GUIDES, 0, 0), untagged)
        data = _guides([paths[0], paths[1], paths[0]], updo_region=[0, 0, 1])
        limited = xgen._limit_curves(data, xgen.XGEN_GUIDES, 2, 0, _strip(3))
        np.testing.assert_array_equal(limited.groom_id, [11, 12])
        self.assertEqual(limited.layout.layers.tolist(), ["base_hair", "bun"])

    def test_clamped_basis_tangent_clearance_and_source_stations(self):
        u = np.linspace(0., 1., 4097)
        # Independent Bernstein reference for the one-span case.
        np.testing.assert_allclose(guides._matrix(4, u), np.column_stack(
            ((1-u)**3, 3*u*(1-u)**2, 3*u*u*(1-u), u**3)), atol=1e-14)
        path = np.array([[0, 0, 0], [.01, 0, .1], [.1, 0, .2], [.55, 0, .02], [.85, 0, .01],
                         [1, 0, .01], [1.4, 0, .04], [2, 0, .02], [2.5, 0, .01], [3, 0, .1],
                         [6, 0, 1], [11, 0, 2], [16, 0, 3], [20, 0, 2], [22, 0, 1]])
        data = _guides([path], degree=3)
        self.assertIs(xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 0), data)
        scalp = _strip(4)
        for count in (4, 8, 10):
            with self.subTest(count=count):
                raw = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, count)
                limited = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, count, scalp)
                q = limited.points
                np.testing.assert_array_equal(q[[0, -1]], data.points[[0, -1]])
                np.testing.assert_allclose(q[1] / np.linalg.norm(q[1]), path[1] / np.linalg.norm(path[1]), atol=1e-6)
                self.assertLess(np.linalg.norm(q[1]), 1.21)
                if count > 4:
                    self.assertLess(guides.evaluate(raw.points, u)[:, 2].min(), -.02)
                self.assertGreaterEqual(guides.evaluate(q, u)[:, 2].min(), -1e-5)
                self.assertTrue(np.all(np.diff(limited.width) < 0))
                stations = np.interp(limited.width, data.width[::-1], np.arange(len(path))[::-1])
                for k in range(3):
                    np.testing.assert_allclose(limited.groom_color[:, k],
                                               np.interp(stations, np.arange(len(path)), data.groom_color[:, k]),
                                               atol=1e-6)
                self.assertIs(xgen._limit_curves(data, xgen.XGEN_INTERACTIVE, 0, count, scalp), data)

    def test_geodesic_budget_flow_and_duplicate_roots(self):
        scalp = _strip(6)
        # A second sheet 0.1 mm away is disconnected from the strip.
        vertices = np.vstack((scalp.vertices, scalp.vertices[:4] + [0., 0., .01]))
        faces = np.vstack((scalp.faces, [14, 16, 17, 15]))
        scalp = replace(scalp, vertices=vertices, faces=faces, normals=np.tile([0., 0., 1.], (28, 1)),
                        uv=vertices[:, :2], uv_indices=faces.ravel())
        roots = np.array([[i+.5, .5, 0] for i in range(6)] + [[.5, .5, .01], [.5, .5, 0]])
        paths = [[root, root + [0, .1, .2], root + [0, 2, .3]] for root in roots]
        paths[2][1:] = [roots[2] + [0, -.1, .2], roots[2] + [0, -1000, .3]]
        data = _guides(paths, root_triangle=[0, 2, 4, 6, 8, 10, 12, 0])
        def select(cap):
            return xgen._limit_curves(data, xgen.XGEN_GUIDES, cap, 0, scalp)
        np.testing.assert_array_equal(select(2).groom_id, [10, 16])
        np.testing.assert_array_equal(select(3).groom_id, [10, 15, 16])
        self.assertNotIn(12, select(4).groom_id)
        np.testing.assert_array_equal(select(7).groom_id, np.arange(10, 17))
        np.testing.assert_array_equal(select(1).groom_id, select(1).groom_id)

    def test_layers_parting_throat_and_ogawa_guide_names(self):
        scalp = _strip(10)
        paths = [[(i+.5, .5, 0), (i+.5+sign, .5, .1)] for i, sign in enumerate([-1, -1, 1, 1, 1, 1, 1, 1])]
        paths.extend([[(x, .5, 0), (x, .5, .1), (9, .5, 1), (9, .5, 3)] for x in (8.5, 9.5)])
        data = _guides(paths, updo_region=[0]*4 + [1, 2, 2, -1, -1, -1],
                       braid_bundle=[-1]*5 + [7, 9, -1, -1, -1],
                       foreground_tier=[0]*7 + [2, 0, 0], scalp_gather_end=[0]*8 + [2, 2])
        full = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 0, scalp)
        self.assertIs(full.points, data.points)
        labels = ["base_hair"]*4 + ["bun", "braid_01", "braid_02", "fringe", "tail_01", "tail_01"]
        self.assertEqual(full.layout.layers.tolist(), labels)
        np.testing.assert_array_equal(full.layout.regions[:4], [1, 1, 2, 2])
        np.testing.assert_array_equal(full.layout.face_regions["base_hair"], [1, 1, 2, 2] + [0]*6)
        limited = xgen._limit_curves(data, xgen.XGEN_GUIDES, 6, 0, scalp)
        self.assertEqual(set(limited.layout.layers), set(labels))
        with _scratch() as scratch:
            path = xgen.write_xgen_alembic(scratch / "layers.abc", full, root_name="Hair_curves")
            root = self.archive_root(path)
            self.assertEqual(set(root.children), set(labels))
            for i, layer in enumerate(labels):
                group = root.children[layer]
                self.assert_identity(group)
                name = f"guide_{i+1:04d}"
                geom = self.shape_geometry(group.children[name].children[name+"Shape"], "AbcGeom_Curve_v2")
                self.array(geom[".arbGeomParams"].children["groom_group_id"], [20+i], 6, "<i4",
                           tags=_tags("uni", "int32_t", 1))
            single = replace(data, semantics={"foreground_tier": np.full(10, 2)})
            self.assert_guides(xgen.write_xgen_alembic(scratch / "single.abc", single), single)


class PurePythonTests(_GeometryAssertions, unittest.TestCase):
    def test_xgen_scale_modes_and_invalid_calibration(self):
        resolve = xgen.resolve_xgen_scale_cm
        self.assertEqual(resolve(), 100.)
        self.assertEqual(resolve(meters_per_world_unit=.025), 2.5)
        self.assertEqual(resolve(xgen.XGEN_SCALE_RAW_CM, meters_per_world_unit=.025), 1.)
        self.assertEqual(resolve(xgen.XGEN_SCALE_CUSTOM, custom_scale_cm=4.25), 4.25)
        for value in (None, 0, -1, float("inf"), float("nan"), "unknown"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "calibration"):
                    resolve(xgen.XGEN_SCALE_CALIBRATED, mm_world=value)
                with self.assertRaisesRegex(ValueError, "custom_scale_cm"):
                    resolve(xgen.XGEN_SCALE_CUSTOM, custom_scale_cm=value)
                with self.assertRaises(ValueError):
                    resolve(xgen.XGEN_SCALE_CALIBRATED, mm_world=.001, uniform_scale=value)
        with self.assertRaisesRegex(ValueError, "scale mode"):
            resolve("unsupported")

    def test_calibrated_export_uses_bind_units_and_actual_curve_world_scale(self):
        context = SimpleNamespace(scene=SimpleNamespace(objects=[], unit_settings=SimpleNamespace(scale_length=.25)))
        surface_props = {"groom_mm_world": .008}
        surface = SimpleNamespace(type="MESH", get=surface_props.get)
        data = SimpleNamespace(surface=surface)
        matrix = np.diag([2.5, -2.5, 2.5, 1.])
        matrix[:3, 3] = [1, 2, 3]
        guide_props = {"any_hair_guides": True, "any_hair_groom_mm_world": .002}
        guide = SimpleNamespace(name="Guides", type="CURVES", data=data, get=guide_props.get, matrix_world=matrix)
        props = {"any_hair_guide_object": guide, "any_hair_groom_mm_world": .004}
        groom = SimpleNamespace(name="Render", type="CURVES", data=data, get=props.get, matrix_world=matrix)
        options = dict(export_scalp=False, export_maya_script=False, evaluate_modifiers=False)
        fake_bpy = SimpleNamespace(path=SimpleNamespace(abspath=str))
        with patch.dict(sys.modules, bpy=fake_bpy), patch.object(xgen, "_evaluation"), \
             patch.object(xgen, "_extract_curves", return_value=_curves()) as extract, \
             patch.object(xgen, "_publish_outputs") as publish:
            def export(**kw):
                return xgen.export_xgen_groom(context, groom, "test.abc", **options, **kw)

            self.assertEqual(export().unit_scale_cm, 100.)  # Legacy Python keyword default.
            self.assertEqual(export(scale_cm=None).unit_scale_cm, 25.)
            self.assertEqual(export(scale_cm=12.5).unit_scale_cm, 12.5)
            self.assertEqual(export(scale_mode=xgen.XGEN_SCALE_RAW_CM).unit_scale_cm, 1.)
            self.assertEqual(export(scale_mode=xgen.XGEN_SCALE_CUSTOM, custom_scale_cm=7.).unit_scale_cm, 7.)
            for profile, mm in ((xgen.XGEN_GUIDES, .002), (xgen.XGEN_INTERACTIVE, .004)):
                result = export(scale_mode=xgen.XGEN_SCALE_CALIBRATED, profile=profile)
                self.assertEqual(result.scale_mode, xgen.XGEN_SCALE_CALIBRATED)
                self.assertEqual(result.height_cm, np.ptp(_curves().points[:, 1]))
                self.assertEqual(extract.call_args.args[1], result.unit_scale_cm)
                self.assertAlmostEqual(result.unit_scale_cm, .1 / (mm * 2.5))
                points = xgen._world_points(np.array([[0, 0, 0], [0, 0, 100 * mm]]), matrix, result.unit_scale_cm)
                np.testing.assert_allclose(points[1] - points[0], [0, 10, 0], atol=1e-5)
            del guide_props["any_hair_groom_mm_world"]
            self.assertEqual(export(scale_mode=xgen.XGEN_SCALE_CALIBRATED).unit_scale_cm, 10.)
            del props["any_hair_groom_mm_world"]
            self.assertEqual(export(scale_mode=xgen.XGEN_SCALE_CALIBRATED).unit_scale_cm, 5.)
            surface_props.clear()
            publish.reset_mock()
            with self.assertRaisesRegex(ValueError, "calibration"):
                export(scale_mode=xgen.XGEN_SCALE_CALIBRATED)
            publish.assert_not_called()

    def test_guide_provenance_and_strict_export_before_evaluation(self):
        context = SimpleNamespace(scene=SimpleNamespace(objects=[]))
        links = {}
        groom = SimpleNamespace(type="CURVES", name="Render", data=SimpleNamespace(surface=None),
                                parent=None, get=links.get, evaluated_get=Mock())
        guide = SimpleNamespace(type="CURVES", name="Guides", data=SimpleNamespace(surface=None),
                                parent=None, get={"any_hair_guides": True}.get, evaluated_get=Mock())
        options = dict(export_scalp=False, export_maya_script=False)
        fake_bpy = SimpleNamespace(path=SimpleNamespace(abspath=str))
        with patch.dict(sys.modules, bpy=fake_bpy), patch.object(xgen, "_evaluation") as evaluate, \
             patch.object(xgen, "_extract_curves", return_value=_curves()) as extract, \
             patch.object(xgen, "_publish_outputs") as publish:
            with self.assertRaisesRegex(ValueError, "authored guides"):
                xgen.export_xgen_groom(context, groom, "strict.abc", strict_guides=True, **options)
            evaluate.assert_not_called()
            publish.assert_not_called()

            fallback = xgen.export_xgen_groom(context, groom, "fallback.abc", **options)
            self.assertEqual(fallback.guide_provenance, "render_fallback")
            self.assertIs(extract.call_args.args[0], groom)
            groom.evaluated_get.assert_not_called()

            interactive = xgen.export_xgen_groom(context, groom, "interactive.abc", profile=xgen.XGEN_INTERACTIVE,
                                                  strict_guides=True, **options)
            self.assertIsNone(interactive.guide_provenance)
            self.assertIs(extract.call_args.args[0], groom.evaluated_get.return_value)

            links["any_hair_guide_object"] = guide
            for source in (groom, guide):
                result = xgen.export_xgen_groom(context, source, "authored.abc", strict_guides=True, **options)
                self.assertEqual(result.guide_provenance, "authored_guides")
                self.assertIs(extract.call_args.args[0], guide.evaluated_get.return_value)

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

    def test_facial_binding_archive_is_hidden(self):
        skin = xgen._validate_scalp(xgen.XGenScalpData(
            np.eye(3, dtype='<f4'), [[0, 1, 2]], [[0., 0.], [1., 0.], [0., 1.]], [[0., 0., 1.]] * 3))
        with _scratch() as scratch:
            path = scratch / 'facial_binding.abc'
            with path.open('wb') as stream:
                xgen._write_archive(stream, None, skin, xgen.XGEN_GUIDES, 'Binding', hidden_binding=True)
            root = self.archive_root(path)
            self.assertEqual(root.props.children['visible'], _Leaf(1, 2, 1, {}, b'\0'))
            self.assertIn('Scalp', root.children)

    def test_exact_linear_schema(self):
        data = _curves()
        with _scratch() as scratch:
            archive = xgen.write_xgen_alembic(scratch / "poly.abc", data)
            self.assert_guides(archive, data)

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

    def _web_bundles(self, fixture, cases):
        web = ROOT / "web"
        node = shutil.which("node")
        if not node or not (web / "node_modules" / "typescript").is_dir():
            self.skipTest("Web parity requires Node and the existing web TypeScript dependency")
        js = r"""
const fs = require('node:fs');
const ts = require('typescript');
function load(path, resolve) {
  const {outputText} = ts.transpileModule(fs.readFileSync(path, 'utf8'), {
    compilerOptions: {module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022},
  });
  const module = {exports: {}};
  new Function('module', 'exports', 'require', outputText)(module, module.exports, resolve);
  return module.exports;
}
const ogawa = load('src/alembicExport.ts', require);
const {exportXGenBundleZip} = load('src/xgenExport.ts', path => {
  if (path !== './alembicExport') throw Error(`Unexpected import: ${path}`);
  return ogawa;
});
const {fixture, cases} = JSON.parse(fs.readFileSync(0, 'utf8'));
const groom = {
  scalpVertexCount: fixture.scalpPositions.length / 3, scalpTriangleCount: fixture.scalpIndices.length / 3,
  scalpIndices: Int32Array.from(fixture.scalpIndices),
  scalpPositions: Float32Array.from(fixture.scalpPositions), scalpUv: Float32Array.from(fixture.scalpUv),
};
for (const [key, column] of Object.entries(fixture.columns ?? {})) groom[key] = Int32Array.from(column);
for (const prefix of ['guide', 'render']) {
  groom[prefix + 'Count'] = fixture.offsets.length - 1;
  groom[prefix + 'PointCount'] = fixture.radius.length;
  groom[prefix + 'Offsets'] = Int32Array.from(fixture.offsets);
  groom[prefix + 'LockId'] = Int32Array.from(fixture.lockId);
  for (const [suffix, input] of [['Positions', 'positions'], ['Radius', 'radius'],
       ['Color', 'rgba'], ['RootUv', 'rootUv']]) groom[prefix + suffix] = Float32Array.from(fixture[input]);
}
(async () => {
  for (const [profile, limits] of cases) {
    const bundle = exportXGenBundleZip(groom, 'Wavy Hair', profile, limits);
    console.log(Buffer.from(await bundle.blob.arrayBuffer()).toString('base64'));
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        completed = subprocess.run([node, "-e", js], input=json.dumps(dict(fixture=fixture, cases=cases)),
                                   cwd=web, text=True,
                                   capture_output=True, timeout=15, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return completed.stdout.splitlines()

    def test_web_zip_and_addon_have_equivalent_curve_and_scalp_payloads(self):
        counts = np.array([12, 7, 4, 10, 5], dtype="<i4")
        n = len(counts)
        point_count = int(counts.sum())
        pos = np.concatenate([
            np.column_stack((1 + row * .02 + t * t, 1 + t * .04, .35 + t * (row + 1) / 8))
            for row, c in enumerate(counts) for t in [np.linspace(0, .2, c)]
        ]).astype("<f4")
        radius = np.linspace(.001, .00005, point_count, dtype="<f4")
        rgb = (pos * np.float32(.25)).astype("<f4")
        uv = np.arange(1, n * 2 + 1, dtype="<f4").reshape(-1, 2) * .0625
        groups = np.array([0, 0, 5, 3, 3], dtype="<i4")
        vertices = np.array([[1., 1., .35], [2., 1., .35], [1., 2., .35]], dtype="<f4")
        uvs = np.array([[0., 0.], [1., 0.], [0., 1.]], dtype="<f4")
        fixture = dict(offsets=[0, *np.cumsum(counts).tolist()], positions=pos.ravel().tolist(),
                       radius=radius.tolist(), rgba=np.column_stack((rgb, np.ones(point_count))).ravel().tolist(),
                       rootUv=uv.ravel().tolist(), lockId=groups.tolist(),
                       scalpPositions=vertices.ravel().tolist(), scalpUv=uvs.ravel().tolist(), scalpIndices=[0, 1, 2])
        from base64 import b64decode

        classic, interactive, lossless = self._web_bundles(fixture, [
            (xgen.XGEN_GUIDES, dict(maxCurves=3, guideCvCount=6)), (xgen.XGEN_INTERACTIVE, {}),
            (xgen.XGEN_GUIDES, dict(maxCurves=0, guideCvCount=0))])
        maya_points = xgen.blender_to_maya_cm(pos).astype("<f4")
        data = xgen.XGenCurveData(maya_points, counts, radius * 200, uv, np.arange(n, dtype="<i4"),
                                  groups, rgb, degree=3)
        scalp = xgen.XGenScalpData(xgen.blender_to_maya_cm(vertices).astype("<f4"), [[0, 1, 2]], uvs,
                                   np.tile([0., 1., 0.], (3, 1)), np.arange(3))
        with _scratch() as scratch:
            for encoded, profile, cap, limit in ((classic, xgen.XGEN_GUIDES, 3, 6),
                                                 (interactive, xgen.XGEN_INTERACTIVE, 0, 0),
                                                 (lossless, xgen.XGEN_GUIDES, 0, 0)):
                is_classic = profile == xgen.XGEN_GUIDES
                suffix = "guides" if is_classic else "interactive"
                stem = "Wavy_Hair_xgen_" + suffix
                expected = xgen._limit_curves(data, profile, cap, limit, scalp)
                with ZipFile(BytesIO(b64decode(encoded))) as bundle:
                    self.assertEqual(bundle.namelist(), [stem + ext for ext in (".abc", "_scalp.abc", "_maya_xgen.py")]
                                     + ["README_MAYA.txt"])
                    script = bundle.read(stem + "_maya_xgen.py").decode("utf-8")
                    ast.parse(script)
                    self.assertEqual(script, xgen._maya_loader_script(
                        Path(stem + ".abc"), profile=profile, scalp_path=Path(stem + "_scalp.abc"),
                        group_name="AnyHair_XGen_Wavy_Hair", curve_count=len(expected.n_vertices),
                        export_dir_hint=None, layout=expected.layout))
                    self.assertIn("BINDING_WARNING = None", script)
                    self.assertIn("HIDE_IMPORTED_SCALP = False", script)
                    self.assertIn(f"EXPECTED_CURVES = {len(expected.n_vertices)}\n", script)
                    self.assertRegex(bundle.read("README_MAYA.txt").decode("utf-8"), r"[\u4e00-\u9fff]")
                    path = scratch / (stem + ".abc")
                    path.write_bytes(bundle.read(path.name))
                    if bpy is not None:
                        before = set(bpy.context.scene.objects)
                        self.assertEqual(bpy.ops.wm.alembic_import(filepath=str(path), as_background_job=False),
                                         {"FINISHED"})
                        imported = sorted((obj for obj in bpy.context.scene.objects
                                           if obj not in before and obj.type == "CURVES"), key=lambda obj: obj.name)
                        self.assertEqual(len(imported), len(expected.n_vertices) if is_classic else 1)
                        np.testing.assert_array_equal([curve.points_length for obj in imported for curve in obj.data.curves],
                                                      expected.n_vertices)
                    if is_classic:
                        self.assert_guides(path, expected)
                    else:
                        self.assert_curves(self.geometry(path, "InteractiveGroom", "AbcGeom_Curve_v2"),
                                           expected, self.knots(counts))
                    path = scratch / (stem + "_scalp.abc")
                    path.write_bytes(bundle.read(path.name))
                    geometry = self.geometry(path, "Scalp", "AbcGeom_PolyMesh_v1")
                    self.points(geometry, xgen.blender_to_maya_cm(vertices))
                    self.array(geometry[".faceIndices"], [2, 1, 0], 6, "<i4")
                    self.array(geometry["uv"].children[".indices"], [2, 1, 0], 5, "<u4")
                    np.testing.assert_array_equal(np.frombuffer(geometry["N"].raw, "<f4"), [0, 1, 0] * 3)

    def test_web_classic_layered_fit_topology_and_ptex_match_python(self):
        from base64 import b64decode

        vertices = _strip(10).vertices.astype("<f4")
        faces = np.array([tri for a in range(0, 20, 2) for tri in
                          ((a, a+2, a+3), (a, a+3, a+1))], dtype="<i4")
        scalp = xgen.XGenScalpData(xgen.blender_to_maya_cm(vertices, 1), faces, vertices[:, :2],
                                   np.tile([0., 1., 0.], (faces.size, 1)), faces.ravel())
        paths = [[(i+.5 + sign*t, .25, .1*t) for t in (0, .2, .6, 1)]
                 for i, sign in enumerate([-1, -1, 1, 1, 1, 1, 1, 1])]
        paths[2] = [(2.5+x, .25, z) for x, z in (
            (0, 0), (.01, .1), (.1, .2), (.55, .02), (.85, .01), (1, .01), (1.4, .04),
            (2, .02), (2.5, .01), (3, .1), (6, 1), (11, 2), (16, 3), (20, 2), (22, 1))]
        paths.extend([[(x, .25, 0), (x, .25, .1), (9, .25, 1), (9, .25, 3)] for x in (8.5, 9.5)])
        columns = dict(updo_region=[0]*4 + [1, 2, 2, -1, -1, -1], braid_bundle=[-1]*5 + [7, 9, -1, -1, -1],
                       foreground_tier=[0]*7 + [2, 0, 0], scalp_gather_end=[0]*8 + [2, 2],
                       source_component=[0]*10, root_triangle=list(range(0, 20, 2)))
        raw = _guides(paths, degree=3, **columns)
        data = replace(raw, points=xgen.blender_to_maya_cm(raw.points, 1).astype("<f4"),
                       width=raw.width.astype("<f4"), groom_id=np.arange(10))
        fixture = dict(offsets=[0, *np.cumsum(raw.n_vertices).tolist()], positions=raw.points.ravel().tolist(),
                       radius=(data.width*.5).tolist(), rootUv=data.root_uv.ravel().tolist(),
                       lockId=data.groom_group_id.tolist(), scalpIndices=faces.ravel().tolist(),
                       rgba=np.column_stack((raw.groom_color, np.ones(len(raw.points)))).ravel().tolist(),
                       scalpPositions=vertices.ravel().tolist(), scalpUv=scalp.uv.ravel().tolist(),
                       columns={"guide" + key.title().replace("_", ""): value for key, value in columns.items()})
        caps = [0, 6, 8]
        bundles = self._web_bundles(fixture, [(xgen.XGEN_GUIDES, dict(scaleMode="RAW_CM", maxCurves=cap, guideCvCount=10))
                                              for cap in caps])
        self.assertEqual(len(bundles), len(caps))
        stem = "Wavy_Hair_xgen_guides"
        with _scratch() as scratch:
            for cap, encoded in zip(caps, bundles):
                expected = xgen._limit_curves(data, xgen.XGEN_GUIDES, cap, 10, scalp)
                path = scratch / (stem + ".abc")
                with ZipFile(BytesIO(b64decode(encoded))) as bundle:
                    path.write_bytes(bundle.read(path.name))
                    script = bundle.read(stem + "_maya_xgen.py").decode("utf-8")
                self.assertEqual(script, xgen._maya_loader_script(
                    path, profile=xgen.XGEN_GUIDES, scalp_path=Path(stem + "_scalp.abc"),
                    group_name="AnyHair_XGen_Wavy_Hair", curve_count=len(expected.n_vertices),
                    export_dir_hint=None, layout=expected.layout))
                root = self.archive_root(path)
                self.assertEqual(list(root.children), ["base_hair", "braid_01", "braid_02", "bun", "fringe", "tail_01"])
                reference = xgen.write_xgen_alembic(scratch / "reference.abc", expected)
                self.assertEqual(root.children, self.archive_root(reference).children)
                if cap:
                    continue
                shape = root.children["base_hair"].children["guide_0003"].children["guide_0003Shape"]
                q = np.frombuffer(self.shape_geometry(shape, "AbcGeom_Curve_v2")["P"].raw, "<f4").reshape(-1, 3)
                source = data.points[8:23]
                np.testing.assert_array_equal(q[[0, -1]], source[[0, -1]])
                np.testing.assert_allclose(guides._unit(q[1]-q[0]), guides._unit(source[1]-source[0]), atol=2e-6)
                self.assertGreaterEqual(guides.evaluate(q, np.linspace(0., 1., 4097))[:, 1].min(), -1e-5)
                # Exercise the actual Python shipped in the Web ZIP without importing Maya.
                tree = ast.parse(script)
                body = [node for node in tree.body if isinstance(node, ast.Assign) or
                        (isinstance(node, ast.FunctionDef) and node.name == "_region_ptex")]
                scope = {}
                exec(compile(ast.Module(body=body, type_ignores=[]), "<web-loader>", "exec"), scope)
                topology, layers = scope["CLASSIC_LAYOUT"]
                self.assertEqual(topology, guides._topology(faces))
                name, rows, regions, runs = layers[0]
                # The 22 cm loop cannot interpolate with the 1 cm neighbor,
                # even though their initial directions agree.
                self.assertEqual((name, rows, regions), ("base_hair", [1, 2, 3, 4], [1, 1, 2, 3]))
                labels = [label for count, label in runs for _ in range(count)]
                ptex = scope["_region_ptex"]([3]*len(faces), labels)
                self.assertEqual(ptex[:4], b"Ptex")
                count, ext, info, colors = struct.unpack_from("<4I", ptex, 24)
                self.assertEqual(count, faces.size)
                offset = 64 + ext + info
                pixels = zlib.decompress(ptex[offset:offset+colors])
                self.assertEqual(pixels, b"".join(struct.pack("<I", v*0x9e3779)[:3]*3 for v in labels))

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

    def test_stratification_uses_root_and_tip_and_preserves_original_order(self):
        roots = np.array([[0, 0, 0], [.125, 0, 0], [2, 0, 0], [1, 0, 0], [2, 0, 0]], dtype="<f4")
        tips = roots + [[0, 1, 0], [0, 20, 0], [0, 0, 2], [0, 2, 0], [0, 0, 2]]
        points = np.column_stack((roots, tips)).reshape(-1, 3).astype("<f4")
        counts = np.full(5, 2, dtype="<i4")
        widths = np.arange(10, dtype="<f4") / 32
        uv = np.arange(10, dtype="<f4").reshape(5, 2) / 16
        ids = np.array([3, 12, 20, 48, 66], dtype="<i4")
        groups = np.array([0, 0, 8, 3, 8], dtype="<i4")
        data = xgen.XGenCurveData(points, counts, widths, uv, ids, groups)
        for cap, rows in [(1, [0]), (2, [0, 2]), (3, [0, 2, 3]), (4, [0, 1, 2, 3])]:
            with self.subTest(cap=cap):
                sampled = xgen._limit_curves(data, xgen.XGEN_GUIDES, cap, 0)
                indices = np.column_stack((2 * np.array(rows), 2 * np.array(rows) + 1)).ravel()
                np.testing.assert_array_equal(sampled.groom_id, ids[rows])
                np.testing.assert_array_equal(sampled.root_uv, uv[rows])
                np.testing.assert_array_equal(sampled.groom_group_id, groups[rows])
                np.testing.assert_array_equal(sampled.width, widths[indices])
                np.testing.assert_array_equal(sampled.points, points[indices])
        # Even a very long strand is excluded once its root is represented.
        at_same_root = points.copy()
        at_same_root[2] = at_same_root[0]
        shared_root = replace(data, points=at_same_root, groom_group_id=np.array([0, 2, 8, 3, 8]))
        distinct = xgen._limit_curves(shared_root, xgen.XGEN_GUIDES, 4, 0)
        np.testing.assert_array_equal(distinct.groom_id, ids[[0, 2, 3]])
        self.assertIs(xgen._limit_curves(shared_root, xgen.XGEN_GUIDES, 0, 0), shared_root)
        self.assertIs(xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 0), data)
        self.assertIs(xgen._limit_curves(data, xgen.XGEN_GUIDES, 320, 10), data)
        self.assertIs(xgen._limit_curves(data, xgen.XGEN_INTERACTIVE, 0, 2), data)
        no_locks = replace(data, groom_group_id=np.zeros(5, dtype="<i4"))
        # Row 1 starts closest to the seed but its tip extends farthest in 3D.
        picked = xgen._limit_curves(no_locks, xgen.XGEN_GUIDES, 2, 0)
        np.testing.assert_array_equal(picked.groom_id, ids[[0, 1]])

    def test_arc_length_resampling_copies_endpoints_and_interpolates_point_data(self):
        # Unequal chord lengths and a duplicate CV at the first interior target.
        x = np.array([0, 1, 2, 2, 5, 6, 10, 11, 12], dtype="<f4")
        long = np.column_stack((x, np.zeros((len(x), 2), dtype="<f4")))
        short = np.array([[0, 2, 0], [1, 2, 1], [5, 2, 1], [6, 2, 0]], dtype="<f4")
        pts = np.concatenate((long, short))
        width = np.r_[x * .125, np.ones(4, dtype="<f4")]
        rgb = pts * .0625
        data = replace(_curves((len(x), 4), degree=3), points=pts, width=width, groom_color=rgb)
        limited = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 7)
        expected = np.concatenate((np.column_stack((np.arange(0, 13, 2), np.zeros((7, 2)))), short))
        np.testing.assert_array_equal(limited.n_vertices, [7, 4])
        np.testing.assert_array_equal(limited.points, expected)
        np.testing.assert_array_equal(limited.width, [0, .25, .5, .75, 1, 1.25, 1.5, 1, 1, 1, 1])
        np.testing.assert_array_equal(limited.groom_color, expected * .0625)
        np.testing.assert_array_equal(limited.root_uv, data.root_uv)
        self.assertEqual(limited.degree, 3)
        with self.assertRaisesRegex(ValueError, "at least 4"):
            xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 3)
        with self.assertRaisesRegex(ValueError, "zero-length"):
            xgen._limit_curves(replace(data, points=np.zeros_like(pts)), xgen.XGEN_GUIDES, 0, 7)
        self.assertIs(xgen._limit_curves(data, xgen.XGEN_INTERACTIVE, 0, 7), data)


class MayaLoaderTests(unittest.TestCase):
    @staticmethod
    def _loader(path, profile, scalp, cmds, *, cwd=None, count=64000, layout=None):
        maya = ModuleType("maya")
        maya.cmds = cmds
        maya.mel = Mock()
        script = xgen._maya_loader_script(path, profile=profile, scalp_path=scalp,
                                          group_name="AnyHair_XGen_Elan", curve_count=count, layout=layout)
        scope = {"__name__": "anyhair_test_loader", "__file__": str(path.with_suffix(".py"))}
        with patch.dict(sys.modules, {"maya": maya, "maya.cmds": cmds, "maya.mel": maya.mel}):
            exec(compile(script, "groom_maya_xgen.py", "exec"), scope)
        del scope["__file__"]  # Match a Python Script Editor tab for the tests.
        if cwd is not None:
            scope["os"] = SimpleNamespace(path=os.path, sep=os.sep, getcwd=lambda: str(cwd))
        return scope

    def test_density_texels_are_normalized_and_unsupported_mask_keeps_average(self):
        cmds, xg = Mock(), Mock()
        with _scratch() as scratch:
            scope = self._loader(scratch / "hair.abc", xgen.XGEN_GUIDES, None, cmds)
            xg.expandFilepath.return_value = str(scratch / "maps")
            args = (xg, "Hair", "Fringe", "|Scalp", [3, 4, 4], [1, 2, 0], 50., (15000, [0, 10000, 20000]))
            self.assertEqual(scope["_classic_density"](*args), 100.)
            ptex = (scratch / "maps" / "Scalp.ptx").read_bytes()
            count, ext, info, colors = struct.unpack_from("<4I", ptex, 24)
            self.assertEqual(count, 5)
            start = 64 + ext + info
            texels = np.frombuffer(zlib.decompress(ptex[start:start+colors]), "<f4")
            np.testing.assert_array_equal(texels, [.5, .5, .5, 1., 0.])
            self.assertEqual(xg.setAttr.call_args.args[0], "mask")
            xg.setAttr.return_value = False
            self.assertEqual(scope["_classic_density"](*args), 75.)
            cmds.warning.assert_called_once()

    def test_layered_conversion_selects_faces_and_writes_ptex_before_interpolation(self):
        scalp = _strip(4)
        paths = [[(i+.5, .5, 0), (i+.5+s, .5, .1)] for i, s in enumerate([-1, 1, 1, 1])]
        data = _guides(paths, updo_region=[0, 0, 1, 1])
        layout = xgen._limit_curves(data, xgen.XGEN_GUIDES, 0, 0, scalp).layout
        cmds = Mock()
        cmds.listRelatives.side_effect = lambda node, **kw: [node.rsplit("|", 1)[0]]
        cmds.objExists.return_value = False
        cmds.pointPosition.side_effect = [p[0] for p in paths]
        cmds.about.return_value = True
        sources = [f"|Hair_curves|{name}|guide_{i+1:04d}" for i, name in enumerate(layout.layers)]
        shapes = [s + "|shape" for s in reversed(sources)]
        maya, api, om = ModuleType("maya"), ModuleType("maya.api"), Mock()
        maya.api, api.OpenMaya = api, om
        mesh = om.MFnMesh.return_value
        xg = Mock()
        xg.palettes.return_value = []
        descriptions = []
        xg.descriptions.side_effect = lambda: list(descriptions)
        xg.createBindDescription.side_effect = lambda palette, desc, *a: descriptions.append(desc)
        xg.palette.return_value = "Hair_Collection"
        xg.getActive.return_value = "SplinePrimitive"
        xg.descriptionGuides.return_value = [1, 2]
        conversions = []
        cmds.xgmCurveToGuide.side_effect = lambda **kw: conversions.append(
            (kw["description"], cmds.select.call_args.args[0]))
        with _scratch() as scratch, patch.dict(sys.modules, {
                "maya": maya, "maya.api": api, "maya.api.OpenMaya": om, "xgenm": xg}):
            scope = self._loader(scratch / "hair.abc", xgen.XGEN_GUIDES, None, cmds, count=4, layout=layout)
            scope["_scalp_preflight"] = Mock(return_value=400.)
            xg.expandFilepath.return_value = str(scratch / "maps")
            mesh.getVertices.return_value = ([4]*4, scalp.faces[::-1].ravel())
            with self.assertRaisesRegex(RuntimeError, "topology"):
                scope["_classic"]("|Scalp|Shape", shapes, "Hair", False)
            xg.createBindDescription.assert_not_called()
            mesh.getVertices.return_value = ([4]*4, scalp.faces[:, ::-1].ravel())
            result = scope["_classic"]("|Scalp|Shape", shapes, "Hair", False)
            self.assertEqual(result, ["Hair_base_hair", "Hair_bun"])
            self.assertEqual(conversions, [(result[0], sources[:2]), (result[1], sources[2:])])
            for desc in result:
                xg.createBindDescription.assert_any_call("Hair_Collection", desc, "Spline", "Random",
                                                         "Renderman", "Guides", False)
            cmds.select.assert_any_call(["|Scalp.f[0:0]", "|Scalp.f[1:1]"], replace=True)
            cmds.select.assert_any_call(["|Scalp.f[2:3]"], replace=True)
            events = [(c[0], c.args[0]) for c in xg.mock_calls if c[0] in ("setAttr", "initInterpolation")]
            self.assertLess(events.index(("setAttr", "regionMap")), events.index(("setAttr", "regionMask")))
            self.assertLess(events.index(("setAttr", "regionMask")), events.index(("initInterpolation", "Hair_Collection")))
            xg.setAttr.assert_any_call("regionMask", "1.0", "Hair_Collection", result[0], "SplinePrimitive")
            self.assertEqual(xg.initInterpolation.call_count, 2)
            ptex = (scratch / "maps" / "Scalp.ptx").read_bytes()
            self.assertEqual(ptex[:4], b"Ptex")
            faces, ext, info, colors = struct.unpack_from("<4I", ptex, 24)
            self.assertEqual(faces, 4)
            offset = 64 + ext + info
            pixels = zlib.decompress(ptex[offset:offset + colors])
            self.assertEqual(len(pixels), 12)
            self.assertNotEqual(pixels[:3], pixels[3:6])
            self.assertEqual(pixels[6:], bytes(6))
            mixed = scope["_region_ptex"]([3, 4, 5], [1, 2, 3])
            self.assertEqual(struct.unpack_from("<I", mixed, 24)[0], 9)
            xg.expandFilepath.side_effect = RuntimeError("no XGen data path")
            scope["_region_map"](xg, "Hair_Collection", result[0], "|Scalp", [4, 4], [1, 2])
            self.assertIn("Ptex region isolation unavailable", cmds.warning.call_args.args[0])

    def test_script_editor_paths_share_one_folder_picker(self):
        with _scratch() as scratch:
            path = scratch / "\u00c9lan's Groom.abc"
            scalp = scratch / "\u00c9lan's Groom_scalp.abc"
            path.touch()
            scalp.touch()
            for profile in (xgen.XGEN_GUIDES, xgen.XGEN_INTERACTIVE):
                with self.subTest(profile=profile):
                    outside = str(scratch / "not-the-bundle")
                    cmds = Mock()
                    cmds.workspace.return_value = outside
                    cmds.about.return_value = False
                    cmds.fileDialog2.return_value = [str(scratch)]
                    scope = self._loader(path, profile, scalp, cmds, cwd=outside)
                    self.assertNotIn("__file__", scope)
                    self.assertEqual(scope["_bundle_dir"](None, True), str(scratch))
                    cmds.fileDialog2.assert_not_called()
                    scope["EXPORT_DIR_HINT"] = None
                    self.assertEqual(scope["_bundle_dir"](None, True), str(scratch))
                    cmds.fileDialog2.assert_called_once_with(dialogStyle=2, fileMode=3,
                                                             caption="Locate AnyHair Alembic folder")
                    scope["__file__"] = str(scratch / "groom_maya_xgen.py")
                    self.assertEqual(scope["_bundle_dir"](None, True), str(scratch))
                    self.assertEqual(cmds.fileDialog2.call_count, 1)

    def test_unit_and_axis_checks_precede_lookup_and_scene_changes(self):
        for up, linear, message in (("z", "cm", "Y-up"), ("Y", "m", "centimetres"), ("y", "mm", "cm")):
            with self.subTest(up=up, linear=linear):
                cmds = Mock()
                cmds.upAxis.return_value = up
                cmds.currentUnit.return_value = linear
                cmds.about.return_value = False
                loader = self._loader(Path("test.abc"), xgen.XGEN_INTERACTIVE, None, cmds)
                with self.assertRaisesRegex(RuntimeError, message):
                    loader["main"]()
                cmds.upAxis.assert_called_once_with(query=True, axis=True)
                if up.lower() == "y":
                    cmds.currentUnit.assert_called_once_with(query=True, linear=True)
                cmds.workspace.assert_not_called()
                cmds.loadPlugin.assert_not_called()
                cmds.confirmDialog.assert_called_once()

    def test_classic_unsaved_scene_prompts_before_any_import(self):
        with _scratch() as scratch:
            path = scratch / "groom.abc"
            path.touch()
            cmds = Mock()
            cmds.upAxis.return_value = "y"
            cmds.currentUnit.return_value = "cm"
            cmds.file.return_value = ""
            cmds.workspace.return_value = str(scratch)
            cmds.about.return_value = False
            cmds.ls.return_value = ["|Scalp|ScalpShape"]
            cmds.confirmDialog.return_value = "Cancel"
            loader = self._loader(path, xgen.XGEN_GUIDES, None, cmds)
            self.assertIsNone(loader["main"]())
            self.assertIn("Save Scene", cmds.confirmDialog.call_args.kwargs["button"])
            cmds.AbcImport.assert_not_called()
            cmds.loadPlugin.assert_not_called()
            cmds.confirmDialog.return_value = "Save Scene"
            saved = str(scratch / "artist.mb")
            cmds.fileDialog2.return_value = [saved]
            loader["_ensure_classic_scene"]()
            cmds.file.assert_any_call(rename=saved)
            cmds.file.assert_called_with(save=True, type="mayaBinary")

    def test_classic_conversion_uses_transforms_and_only_hides_sources_after_success(self):
        shapes = ["|Guides|guide_0001|curveShape", "|Guides|guide_0002|curveShape"]
        curves = ["|Guides|guide_0001", "|Guides|guide_0002"]
        for arnold, count, shared in ((True, 2, False), (False, 1, False), (False, 1, True)):
            with self.subTest(arnold=arnold, count=count, shared=shared):
                cmds = Mock()
                cmds.listRelatives.side_effect = lambda shape, **kw: [shape.rsplit("|", 1)[0]]
                cmds.objExists.return_value = False
                cmds.about.return_value = True
                cmds.pointPosition.side_effect = [(0, 0, 0), (0, 0, 0) if shared else (1, 0, 0)]
                cmds.exactWorldBoundingBox.return_value = [0, 0, 0, 20, 20, 10]
                selected = curves[:1] if shared else curves
                xg = Mock()
                xg.palettes.return_value = []
                xg.descriptions.side_effect = [[], ["Groom_Description"]]
                xg.palette.return_value = "Groom_Collection"
                xg.getActive.side_effect = lambda _pal, _desc, kind: {
                    "Primitive": "SplinePrimitive", "Renderer": "RendermanRenderer",
                }[kind]
                xg.boundGeometry.return_value = ["Scalp"]
                xg.descriptionGuides.return_value = ["guide"] * count
                loader = self._loader(Path("groom.abc"), xgen.XGEN_GUIDES, None, cmds, count=2)
                loader["_scalp_area_cm2"] = Mock(return_value=400.)
                with patch.dict(sys.modules, {"xgenm": xg}):
                    if count == len(selected):
                        self.assertEqual(loader["_classic"]("|Scalp|ScalpShape", shapes, "Groom", arnold),
                                         "Groom_Description")
                        xg.initInterpolation.assert_called_once_with("Groom_Collection", "Groom_Description")
                        cmds.hide.assert_called_once_with(curves)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "created 1 guides from 2 selected transforms"):
                            loader["_classic"]("|Scalp|ScalpShape", shapes, "Groom", arnold)
                        cmds.hide.assert_not_called()
                        cmds.select.assert_called_with(curves, replace=True)
                xg.createBindDescription.assert_called_once_with("Groom_Collection", "Groom_Description",
                                                                "Spline", "Random", "Renderman", "Guides", False)
                xg.setAttr.assert_any_call("density", "20.0", "Groom_Collection", "Groom_Description", "RandomGenerator")
                xg.setAttr.assert_any_call("width", "0.015", "Groom_Collection", "Groom_Description", "SplinePrimitive")
                if arnold:
                    xg.setAttr.assert_any_call("renderer", "Arnold Renderer", "Groom_Collection",
                                               "Groom_Description", "RendermanRenderer")
                else:
                    xg.setActive.assert_called_once_with("Groom_Collection", "Groom_Description", "FileRenderer")
                cmds.select.assert_any_call(selected, replace=True)
                if shared:
                    self.assertIn("share an existing guide root", cmds.warning.call_args.args[0])
                cmds.xgmCurveToGuide.assert_called_once_with(description="Groom_Description", deleteCurve=False)

    def test_classic_tiny_area_rejected_before_binding(self):
        cmds, xg = Mock(), Mock()
        cmds.listRelatives.return_value = ["|Guide"]
        cmds.pointPosition.return_value = (0, 0, 0)
        cmds.exactWorldBoundingBox.return_value = [0, 0, 0, .01, .01, .01]
        loader = self._loader(Path("groom.abc"), xgen.XGEN_GUIDES, None, cmds, count=1)
        loader["_scalp_area_cm2"] = Mock(return_value=1e-310)
        with patch.dict(sys.modules, {"xgenm": xg}), self.assertRaisesRegex(RuntimeError, "too small"):
            loader["_classic"]("|Scalp|Shape", ["|Guide|Shape"], "Groom", False)
        xg.createBindDescription.assert_not_called()
        self.assertIn("cm^2", cmds.warning.call_args.args[0])

    def test_interactive_missing_density_refuses_oversize_before_creation(self):
        cmds = Mock()
        cmds.help.return_value = "-n -name -cdh -createDefaultHair"
        cmds.exactWorldBoundingBox.return_value = [0, 0, 0, 1000, 20, 100]
        loader = self._loader(Path("groom.abc"), xgen.XGEN_INTERACTIVE, None, cmds)
        loader["_scalp_area_cm2"] = Mock(return_value=5000.01)
        with self.assertRaisesRegex(RuntimeError, "density.*RAW_CM.*GROOM_CALIBRATED"):
            loader["_interactive"]("|Scalp|Shape", "groom.abc", "Groom")
        cmds.xgmCreateSplineDescription.assert_not_called()
        cmds.delete.assert_not_called()
        self.assertIn("scale mode", cmds.warning.call_args.args[0])

    def test_interactive_connects_cache_below_sculpt_and_rolls_back_failed_imports(self):
        path = Path("groom.abc")
        for error, area, density in ((None, 100., .1), (None, 5e6, 2.4e-6), (None, 5e8, 1e-6),
                                     (None, 5000., None), ("plug", 400., .03), ("count", 400., .03)):
            with self.subTest(error=error, area=area):
                cmds = Mock()
                description = "|Hair|HairShape"
                original_types = {"artistHair": "xgmSplineDescription"}
                new_types = {description: "xgmSplineDescription", "base": "xgmSplineBase",
                             "scale": "xgmModifierScale", "sculpt": "xgmModifierSculpt"}
                nodes = dict(original_types)
                connections = {description + ".inSplineData": "sculpt.outSplineData",
                               "sculpt.inSplineData": "scale.outSplineData",
                               "scale.inSplineData": "base.outSplineData"}
                cmds.nodeType.side_effect = nodes.__getitem__
                cmds.listRelatives.side_effect = lambda shape, **kwargs: [shape.rsplit("|", 1)[0]]
                cmds.help.return_value = "Synopsis: xgmCreateSplineDescription [flags]\n -cdh -createDefaultHair\n -n -name string\n -d -density float"
                if density is None:
                    cmds.help.return_value = "-createDefaultHair -name"
                cmds.exactWorldBoundingBox.return_value = [0, 0, 0, 10, np.sqrt(area), 10]
                cmds.xgmCreateSplineDescription.side_effect = lambda **kwargs: nodes.update(new_types)
                cmds.connectionInfo.side_effect = lambda plug, **kwargs: connections[plug]
                def query_attr(attr, **kwargs):
                    if kwargs.get("listChildren"):
                        return ["enable", "lock", "ownerId", "strength"]
                    return not (error == "plug" and attr == "fileName")

                cmds.attributeQuery.side_effect = query_attr
                cmds.listAttr.return_value = ["useMayaCurve", "useAlembicCurve"]
                cmds.getAttr.side_effect = lambda plug, **kw: [0] if kw.get("multiIndices") else 1
                cmds.isConnected.side_effect = lambda src, dst: connections.get(dst) == src
                cmds.xgmSplineQuery.return_value = 2 if error == "count" else 64000
                cmds.about.side_effect = lambda **kw: "2022" if kw.get("version") else False

                def create_node(kind, name):
                    nodes[name] = kind
                    return name

                cmds.createNode.side_effect = create_node
                loader = self._loader(path, xgen.XGEN_INTERACTIVE, None, cmds)
                loader["_bundle_dir"] = Mock(return_value="D:/bundle")
                loader["_scalp_area_cm2"] = Mock(return_value=area)
                cmds.upAxis.return_value = "y"
                cmds.currentUnit.return_value = "CM"
                cmds.ls.side_effect = lambda **kw: ["|Scalp|ScalpShape"] if kw.get("selection") else sorted(nodes)
                cmds.polyEvaluate.return_value = 3
                cmds.pluginInfo.return_value = ["xgenToolkit"]
                converter = "AnyHair_XGen_Elan_CurveToSpline"
                if error is not None:
                    cause = "lacks fileName" if error == "plug" else "evaluated 2 splines"
                    with self.assertRaisesRegex(RuntimeError, r"(?s)Maya 2022.*{}.*enable Cache".format(cause)):
                        loader["main"]()
                    self.assertCountEqual(cmds.delete.call_args.args[0], ["|Hair", "base", "scale", "sculpt", converter])
                    cmds.select.assert_called_with("|Scalp", replace=True)
                    self.assertIn(cause, cmds.confirmDialog.call_args.kwargs["message"])
                else:
                    self.assertEqual(loader["main"](), "|Hair")
                    cmds.connectAttr.assert_any_call("scale.outSplineData", converter + ".inSplineData")
                    cmds.connectAttr.assert_any_call("base.outMeshData", converter + ".inMeshData")
                    cmds.connectAttr.assert_any_call(converter + ".outSplineData", "sculpt.inSplineData", force=True)
                    cmds.connectAttr.assert_any_call("sculpt.message", description + ".activeSculpt", force=True)
                    cmds.setAttr.assert_any_call(description + ".width", 1.0)
                    cmds.setAttr.assert_any_call(description + ".widthTaper", 0.0)
                    cmds.setAttr.assert_any_call(converter + ".fileName", "D:/bundle/groom.abc", type="string")
                    cmds.setAttr.assert_any_call(converter + ".useAlembicCurve", True)
                    cmds.setAttr.assert_any_call(converter + ".useMayaCurve", False)
                    cmds.setAttr.assert_any_call("sculpt.tweaks[0].enable", True)
                    cmds.setAttr.assert_any_call("sculpt.tweaks[0].lock", False)
                    self.assertFalse(any(call.args[0] == "sculpt.activeTweak" for call in cmds.setAttr.call_args_list))
                    cmds.xgmSplineQuery.assert_called_once_with(splineCount="|Hair")
                    cmds.delete.assert_not_called()
                cmds.help.assert_called_once_with("xgmCreateSplineDescription")
                options = {} if density is None else {"density": density}
                cmds.xgmCreateSplineDescription.assert_called_once_with(
                    name="AnyHair_XGen_Elan_Description", createDefaultHair=True, **options)
                loader["_scalp_area_cm2"].assert_called_once_with("|Scalp|ScalpShape")
                if area == 5e6:
                    self.assertIn("cm^2", cmds.warning.call_args.args[0])
                cmds.AbcImport.assert_not_called()
                self.assertFalse(any(".inputCurves[" in str(call) for call in cmds.connectAttr.call_args_list))

    def test_web_loader_python_matches_addon_and_zip_has_bilingual_instructions(self):
        source = (ROOT / "web" / "src" / "xgenExport.ts").read_text(encoding="utf-8")
        payload = source.split("const MAYA_LOADER_BODY = String.raw`", 1)[1].split("`;", 1)[0]
        self.assertEqual(payload, xgen._MAYA_LOADER.removeprefix("\n"))
        shared_doc = source.split("const MAYA_LOADER_DOC = `", 1)[1].split("`;", 1)[0]
        self.assertEqual(shared_doc, xgen._MAYA_LOADER_DOC)
        self.assertIn("name: 'README_MAYA.txt'", source)
        readme = source.split("const MAYA_README = `", 1)[1].split("`;", 1)[0]
        self.assertRegex(readme, r"[\u4e00-\u9fff]")
        self.assertIn("Ctrl+Enter", readme)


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
    def _import_all(path, kind):
        before = set(bpy.context.scene.objects)
        result = bpy.ops.wm.alembic_import(filepath=str(path), as_background_job=False)
        assert result == {"FINISHED"}, result
        return sorted((obj for obj in bpy.context.scene.objects if obj not in before and obj.type == kind),
                      key=lambda obj: obj.name)

    def _import(self, path, kind):
        found, = self._import_all(path, kind)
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
            self.assertEqual(result.guide_provenance, "authored_guides" if profile == xgen.XGEN_GUIDES else None)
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
                expected_counts = [4, 6]
                expected_ids = [1, 5]
                expected_groups = [7, 8]
                diameter = float(np.float32(.001))
            else:
                source = groom.evaluated_get(bpy.context.evaluated_depsgraph_get())
                expected_counts = [5, 5, 4, 4, 7, 7]
                expected_ids = [30, 39, 34, 40, 38, 41]
                expected_groups = [7, 7, 8, 8, 9, 9]
                diameter = float(np.float32(.0015)) * 2.
            self.assertEqual((result.curve_count, result.point_count), (len(expected_counts), sum(expected_counts)))
            world = self._world(source, [point.vector for point in source.data.position_data])
            root_uv = [tuple(item.vector) for item in source.data.attributes["surface_uv_coordinate"].data]
            # Blender matrices are single precision. Compute the expected raw
            # writer values from individual matrix components in double precision.
            matrix = np.array(source.matrix_world, np.float64)
            local = np.array([item.vector[:] for item in source.data.position_data], np.float64)
            direct = local @ matrix[:3, :3].T + matrix[:3, 3]
            expected_xyz = self._maya_expected(direct).astype("<f4")
            width = np.full(len(local), diameter * np.sqrt(np.mean(np.sum(matrix[:3, :3] ** 2, axis=0))) * 100., dtype="<f4")
            color = np.tile([.4, .2, .7], (len(local), 1))
            expected = xgen.XGenCurveData(expected_xyz, np.array(expected_counts), width, np.array(root_uv),
                                          np.array(expected_ids), np.array(expected_groups), color, degree=3)
            if profile == xgen.XGEN_GUIDES:
                self.assert_guides(result.abc_path, expected)
            else:
                geometry = self.geometry(result.abc_path, "InteractiveGroom", "AbcGeom_Curve_v2")
                self.assert_curves(geometry, expected, self.knots(expected_counts))

            grooms = self._import_all(result.abc_path, "CURVES")
            self.assertEqual(len(grooms), len(expected_counts) if profile == xgen.XGEN_GUIDES else 1)
            self.assertEqual([c.points_length for obj in grooms for c in obj.data.curves], expected_counts)
            for prop, value in (("curve_type", 3), ("nurbs_order", 4), ("knots_mode", 1)):
                self.assertEqual([item.value for obj in grooms for item in obj.data.attributes[prop].data],
                                 [value] * len(expected_counts))
            points = np.vstack([self._world(obj, [point.vector for point in obj.data.position_data]) for obj in grooms])
            np.testing.assert_allclose(points, world * 100., atol=1e-4, rtol=0.)
            ends = np.cumsum(expected_counts)
            starts = ends - expected_counts
            endpoint_rows = np.r_[starts, ends - 1]
            np.testing.assert_allclose(self._maya_expected(points[endpoint_rows] / 100.),
                                       self._maya_expected(world[endpoint_rows]), atol=1e-4, rtol=0.)
            np.testing.assert_allclose([r.value for obj in grooms for r in obj.data.attributes["radius"].data],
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

    def test_calibrated_curve_and_scalp_roundtrip_with_scaled_parent(self):
        with _scratch() as scratch:
            scalp, guide, groom, faces, _ = self._fixture()
            for obj in (guide, groom):
                obj["any_hair_groom_mm_world"] = .002
                obj["any_hair_direct_binding"] = True
                obj["any_hair_binding_subset"] = True
            result = xgen.export_xgen_groom(bpy.context, groom, scratch / "calibrated.abc",
                                            scale_mode=xgen.XGEN_SCALE_CALIBRATED)
            self.assertAlmostEqual(result.unit_scale_cm, 40., places=4)
            self.assertEqual(result.scalp_face_count, len(faces))
            self.assertIn("entire exported mesh", result.binding_warning)
            expected = self._world(guide, [p.vector for p in guide.data.position_data]) * 40.
            self.assertAlmostEqual(result.height_cm, np.ptp(expected[:, 2]), places=4)
            imports = self._import_all(result.abc_path, "CURVES")
            actual = np.vstack([self._world(obj, [p.vector for p in obj.data.position_data]) for obj in imports])
            np.testing.assert_allclose(actual, expected, atol=5e-6)
            np.testing.assert_allclose([r.value for obj in imports for r in obj.data.attributes["radius"].data],
                                       .001 * 1.25 * 40. / 2., atol=1e-7)
            mesh = self._import(result.scalp_path, "MESH")
            np.testing.assert_allclose(self._world(mesh, [v.co for v in mesh.data.vertices]),
                                       self._world(scalp, [v.co for v in scalp.data.vertices]) * 40., atol=5e-6)

    def test_operator_centimeter_scene_roundtrip(self):
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
        from any_hair import properties
        from any_hair.operators import ANY_HAIR_OT_export_xgen

        properties.register()
        try:
            bpy.utils.register_class(ANY_HAIR_OT_export_xgen)
            try:
                with _scratch() as scratch:
                    scalp, guide, groom, faces, _ = self._fixture()
                    bpy.context.scene.unit_settings.scale_length = .01
                    bpy.context.view_layer.objects.active = groom
                    path = scratch / 'cm.abc'
                    self.assertEqual(bpy.ops.any_hair.export_xgen(
                        filepath=str(path), profile=xgen.XGEN_GUIDES, export_scalp=True,
                        export_maya_script=False, guide_count=0, guide_cv_count=32), {'FINISHED'})
                    expected = self._world(guide, [p.vector for p in guide.data.position_data])
                    imports = self._import_all(path, 'CURVES')
                    points = np.vstack([self._world(obj, [p.vector for p in obj.data.position_data])
                                        for obj in imports])
                    np.testing.assert_allclose(points, expected, atol=2e-7, rtol=0.)
                    for a, b in ((0, 4), (4, 10)):
                        self.assertAlmostEqual(np.linalg.norm(np.diff(points[a:b], axis=0), axis=1).sum(),
                                               np.linalg.norm(np.diff(expected[a:b], axis=0), axis=1).sum(), places=6)
                    np.testing.assert_allclose([r.value for obj in imports for r in obj.data.attributes['radius'].data],
                                               .001 * 1.25 / 2., atol=1e-9, rtol=0.)
                    imported_scalp = self._import(scratch / 'cm_scalp.abc', 'MESH')
                    skin = self._world(imported_scalp, [v.co for v in imported_scalp.data.vertices])
                    np.testing.assert_allclose(skin, self._world(scalp, [v.co for v in scalp.data.vertices]),
                                               atol=2e-7, rtol=0.)
                    bvh = BVHTree.FromPolygons(skin.tolist(), faces)
                    for root in points[[0, 4]]:
                        self.assertLess(bvh.find_nearest(Vector(root))[3], 2e-7)
            finally:
                bpy.utils.unregister_class(ANY_HAIR_OT_export_xgen)
        finally:
            properties.unregister()

    def test_interactive_evaluated_groom_and_scalp_roundtrip(self):
        self._assert_roundtrip(xgen.XGEN_INTERACTIVE)

    def test_missing_guides_fallback_cap_and_optional_sidecars(self):
        with _scratch() as scratch:
            _, guide, groom, _, _ = self._fixture(with_guides=False)
            self.assertIsNone(guide)
            options = dict(export_scalp=False, export_maya_script=False, max_curves=2)
            classic = xgen.export_xgen_groom(bpy.context, groom, scratch / "fallback.abc", **options)
            self.assertEqual(classic.guide_provenance, "render_fallback")
            with self.assertRaisesRegex(ValueError, "authored guides"):
                xgen.export_xgen_groom(bpy.context, groom, scratch / "strict.abc", strict_guides=True, **options)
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

    def test_default_guide_budget_and_explicit_lossless_export(self):
        with _scratch() as scratch:
            n = xgen.DEFAULT_GUIDE_CAP + 1
            cv = xgen.DEFAULT_GUIDE_CV_COUNT + 2
            hair = bpy.data.hair_curves.new("Dense solver guides")
            hair.add_curves([cv] * n)
            hair.set_types(type="NURBS")
            self._attr(hair, "nurbs_order", "INT8", "CURVE", np.full(n, 4, np.int32))
            self._attr(hair, "knots_mode", "INT8", "CURVE", np.ones(n, np.int32))
            self._attr(hair, "lock_id", "INT", "CURVE", np.arange(n, dtype=np.int32) % 8)
            self._attr(hair, "radius", "FLOAT", "POINT", np.full(n * cv, .0001, np.float32))
            self._attr(hair, "surface_uv_coordinate", "FLOAT2", "CURVE", np.zeros((n, 2), np.float32), "vector")
            points = np.column_stack((np.repeat(np.arange(n) / n, cv), np.zeros(n * cv),
                                      np.tile(np.linspace(0, .20, cv), n))).astype("<f4")
            hair.position_data.foreach_set("vector", points.ravel())
            obj = bpy.data.objects.new("Guides", hair)
            obj["any_hair_guides"] = True
            bpy.context.collection.objects.link(obj)
            bpy.context.view_layer.update()
            options = dict(export_scalp=False, export_maya_script=False)
            limited = xgen.export_xgen_groom(bpy.context, obj, scratch / "limited.abc", **options)
            self.assertEqual((limited.curve_count, limited.point_count), (320, 320 * xgen.DEFAULT_GUIDE_CV_COUNT))
            for geometry in self.guide_geometries(limited.abc_path, 320):
                self.array(geometry["nVertices"], [xgen.DEFAULT_GUIDE_CV_COUNT], 6, "<i4")
                row, = np.frombuffer(geometry[".arbGeomParams"].children["groom_id"].raw, "<i4")
                xyz = np.frombuffer(geometry["P"].raw, "<f4").reshape(-1, 3)
                np.testing.assert_array_equal(xyz[[0, -1]], self._maya_expected(points[[row * cv, (row + 1) * cv - 1]].astype(np.float64)).astype("<f4"))
            unlimited = xgen.export_xgen_groom(bpy.context, obj, scratch / "lossless.abc", max_curves=0,
                                               guide_cv_count=0, **options)
            self.assertEqual((unlimited.curve_count, unlimited.point_count), (n, n * cv))
            interactive = xgen.export_xgen_groom(bpy.context, obj, scratch / "interactive.abc",
                                                 profile=xgen.XGEN_INTERACTIVE, **options)
            self.assertEqual((interactive.curve_count, interactive.point_count), (n, n * cv))
            geom = self.geometry(interactive.abc_path, "InteractiveGroom", "AbcGeom_Curve_v2")
            self.array(geom["nVertices"], [cv] * n, 6, "<i4")

    def test_linear_roundtrip_preserves_poly_basis_and_every_cv(self):
        data = _curves()
        with _scratch() as scratch:
            path = xgen.write_xgen_alembic(scratch / "linear.abc", data)
            curves = [obj.data for obj in self._import_all(path, "CURVES")]
            self.assertEqual([len(c.curves) for c in curves], [1, 1])
            self.assertEqual([curve.points_length for c in curves for curve in c.curves], [2, 3])
            self.assertEqual([item.value for c in curves for item in c.attributes["curve_type"].data], [1, 1])
            expected = data.points[:, [0, 2, 1]] * [1., -1., 1.]
            np.testing.assert_array_equal([point.vector[:] for c in curves for point in c.position_data], expected)
            np.testing.assert_allclose([item.value for c in curves for item in c.attributes["radius"].data],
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
