"""Phase 2 contract tests; native cases require a rebuilt ABI-101 DLL."""

import ctypes as C
import json
import os
import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "addon")]
from any_hair.core import native_bridge as abi, neural_flow as nf
from ml.geometry import voxel_cluster_downsample


def blue_hair():
    """The checked-in uncompressed, single-primitive GLB, in Blender's Z-up axes."""
    blob = (ROOT / "tests/fixtures/blue_hair_3d_model.glb").read_bytes()
    json_size = struct.unpack_from("<I", blob, 12)[0]
    gltf = json.loads(blob[20:20 + json_size])
    primitive = gltf["meshes"][0]["primitives"][0]

    def read(index, dtype, width):
        acc = gltf["accessors"][index]
        view = gltf["bufferViews"][acc["bufferView"]]
        offset = 28 + json_size + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        return np.frombuffer(blob, dtype, acc["count"] * width, offset).reshape(-1, width)

    v = read(primitive["attributes"]["POSITION"], "<f4", 3)[:, [0, 2, 1]]
    v[:, 1] *= -1
    f = read(primitive["indices"], "<u4", 1).reshape(-1, 3)
    return np.ascontiguousarray(v), np.ascontiguousarray(f, dtype=np.int32)


def frame_for_test(axis=1):
    return abi.MtgCanonicalFrameV1(
        origin_world=(1., -2., 3.), world_units_per_canonical_unit=2.,
        resolved_front_axis=axis, head_center=(0., 0., 0.), skull_radius=.25,
    )


class NeuralPackingTests(unittest.TestCase):
    def test_ctypes_layout_and_cardinal_frames(self):
        self.assertEqual(abi.verify_layout(), 101)
        v = np.array([[3., 4., 7.]], np.float32)
        for axis, expected in enumerate(([1., 3., 2.], [-1., -3., 2.], [3., -1., 2.], [-3., 1., 2.]), 1):
            np.testing.assert_array_equal(nf.canonical_vertices(v, frame_for_test(axis)), [expected])
        with self.assertRaises(ValueError):
            nf.canonical_vertices(v, frame_for_test(0))

    def test_voxel_budget_and_inverse_on_real_hollow_shell(self):
        v, f = blue_hair()
        centers = v[f].mean(axis=1)
        first, inv = voxel_cluster_downsample(centers)
        self.assertGreaterEqual(len(first), .75 * nf.N_POINTS)
        self.assertLessEqual(len(first), nf.N_POINTS)
        self.assertEqual(inv.shape, (len(f),))
        self.assertTrue(np.all((0 <= inv) & (inv < len(first))))
        np.testing.assert_array_equal(inv[first], np.arange(len(first)))

    def test_scipy_free_grid_matches_brute_force_pca(self):
        rng = np.random.default_rng(945)
        points = np.r_[rng.normal(size=(410, 3)), [[10., 2., 3.]]].astype(np.float32)
        d = points[None, :, :] - points[:, None, :]
        nearest = np.argsort(np.linalg.norm(d.astype(np.float64), axis=2), axis=1)[:, :16]
        q = d[np.arange(len(d))[:, None], nearest]
        expected = np.linalg.eigvalsh((q.transpose(0, 2, 1) @ q) / 16)[:, ::-1]
        with patch.object(nf, "cKDTree", None):
            np.testing.assert_allclose(nf.local_pca(points), expected, atol=1e-6, rtol=2e-6)
            np.testing.assert_array_equal(nf.local_pca(points[:1]), np.zeros((1, 3)))

    def test_morton_order_edge_aggregation_and_edge_budget(self):
        pos = np.array([[1., 1., 1.], [0., 0., 0.], [1., 0., 0.]], np.float32)
        normal = np.zeros_like(pos)
        geom = np.zeros((3, 13), np.float32)
        edges = np.array([[2, 1], [1, 2], [2, 1], [0, 2], [0, 0], [1, -1]])
        edge_geom = np.array([[.2, .8, 0], [.7, .4, 1], [-.7, .5, 0], [.3, .7, 0],
                              [1.5, 0, 0], [1.5, 0, 0]], np.float32)
        feeds, node, row = nf._pack(pos, normal, geom, edges, edge_geom, n_points=4, n_edges=1)
        np.testing.assert_array_equal(node, [2, 0, 1])
        np.testing.assert_array_equal(row, [0, 0, 0, -1, -1, -1])
        np.testing.assert_array_equal(feeds["edge_index"][0], [[0, 1]])
        np.testing.assert_array_equal(feeds["edge_geom"][0, 0], edge_geom[1])
        np.testing.assert_array_equal(feeds["point_mask"][0], [1, 1, 1, 0])

    def test_model_scatter_uses_opposite_corner_and_exact_welds(self):
        # Second face has duplicate seam vertices. Third shares those vertices
        # but is degenerate; native topology ignores it when pairing incidences.
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 1],
                      [1, 0, 0], [0, 1, 0]], np.float32)
        f = np.array([[0, 1, 2], [5, 4, 3], [4, 5, 4]])
        frame = frame_for_test(4)
        feeds, node, row, slots = nf.prepare_onnx_inputs(
            nf.canonical_vertices(v, frame), f, frame.head_center, frame.skull_radius)
        np.testing.assert_array_equal(slots, [[0, 5]])
        np.testing.assert_array_equal(row, [0])
        # This welded ridge has orthogonal normals; the native .40 rule would cut it.
        self.assertLess(feeds["edge_geom"][0, 0, 1], .40)
        self.assertEqual(feeds["geom_feats"].shape, (1, nf.N_POINTS, 13))
        flow = np.zeros((1, nf.N_POINTS, 3), np.float32)
        flow[0, :3, 0] = [1., 2., 3.]
        conf = np.full((1, nf.N_POINTS, 1), .8, np.float32)
        logits = np.full((1, nf.N_EDGES, 1), np.nan, np.float32)
        logits[0, 0, 0] = np.log(1. / 3.)

        class Session:
            def run(self, names, actual):
                assert names == ["flow", "confidence", "cut_logits"]
                for name in feeds:
                    np.testing.assert_array_equal(actual[name], feeds[name])
                return flow, conf, logits

        with patch.object(nf, "_session", return_value=Session()):
            prediction = nf.predict("test.onnx", v, f, frame)
            logits[0, 0, 0] = np.nan
            missing = nf.predict("test.onnx", v, f, frame)
        np.testing.assert_array_equal(prediction.face_dir_canonical_xyz, flow[0, node])
        expected = np.full((3, 3), -1., np.float32)
        expected.flat[[0, 5]] = .25
        np.testing.assert_allclose(prediction.halfedge_cut_prob, expected)
        np.testing.assert_array_equal(missing.halfedge_cut_prob, np.full((3, 3), -1.))
        # A third nondegenerate incidence must not create any twin.
        _, _, _, nonmanifold = nf.prepare_onnx_inputs(np.r_[v, [[3., 4., 5.]]], np.r_[f, [[6, 1, 2]]], (0, 0, 0), .25)
        self.assertFalse(nonmanifold.size)


def make_mesh(v, f):
    # The caller retains the NumPy buffers throughout all native borrows.
    return abi.MtgInputMesh(struct_size=C.sizeof(abi.MtgInputMesh), abi_version=101,
                            vertex_count=len(v), triangle_count=len(f),
                            positions_xyz=v.ctypes.data_as(abi.PF), triangle_indices=f.ctypes.data_as(abi.PI))


def make_config(axis=0):
    return abi.MtgSolveConfig(
        struct_size=C.sizeof(abi.MtgSolveConfig), abi_version=101, front_axis=axis,
        seed=519201, strand_count=256, points_per_curve=12, max_macro_locks=24, thread_count=1,
        meters_per_world_unit=1., root_radius_mm=.108, tip_radius_mm=.028, volume_loft=1.,
        scalp_inset_ratio=.022, head_clearance_mm=1.5, depth_step_mm=2.5,
    )


class NativeNeuralPriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ.get("MTG_NATIVE_LIB")
        try:
            cls.lib = abi.load_library(Path(path) if path else None)
        except OSError:
            if path:
                raise
            raise unittest.SkipTest("No native library in the add-on")
        if not hasattr(cls.lib, "mtg_solve_groom_with_prior"):
            if path:
                raise AssertionError("MTG_NATIVE_LIB must point to a Phase 2 build")
            raise unittest.SkipTest("Installed ABI-101 DLL predates Phase 2")

    def resolve(self, mesh, config):
        out = abi.MtgCanonicalFrameV1()
        status = self.lib.mtg_resolve_canonical_frame(C.byref(mesh), C.byref(config), C.byref(out))
        self.assertEqual(status, 0, self.lib.mtg_last_error())
        return out

    def solve(self, mesh, cfg, use_prior, prior=None):
        out = abi.MtgOutputGroom(struct_size=C.sizeof(abi.MtgOutputGroom), abi_version=101)
        try:
            if use_prior:
                status = self.lib.mtg_solve_groom_with_prior(
                    C.byref(mesh), C.byref(cfg), None, C.byref(prior) if prior is not None else None, C.byref(out))
            else:
                status = self.lib.mtg_solve_groom_ex(C.byref(mesh), C.byref(cfg), None, C.byref(out))
            self.assertEqual(status, 0, self.lib.mtg_last_error())
            stats = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
            geometry = [bytes(out.frame), (out.curve_count, out.point_count)]
            for group, base, widths in (
                (out.curves, out.curve_count, {"root_uv": 2, "root_barycentric": 3}),
                (out.points, out.point_count, {"source_color_rgba": 4}),
            ):
                for name, ptr in group._fields_:
                    count = base * widths.get(name, 3 if name.endswith("_xyz") else 1) + (name == "offsets")
                    geometry.append(C.string_at(getattr(group, name), count * C.sizeof(ptr._type_)))
            scalp = out.scalp
            geometry.append((scalp.vertex_count, scalp.triangle_count))
            for ptr, count in ((scalp.positions_xyz, 3 * scalp.vertex_count), (scalp.vertex_uv, 2 * scalp.vertex_count),
                               (scalp.triangle_indices, 3 * scalp.triangle_count)):
                geometry.append(C.string_at(ptr, 4 * count))
            return geometry, {k: v for k, v in stats.items() if not k.endswith("_ms")}
        finally:
            self.lib.mtg_free_groom(C.byref(out))

    def test_auto_blue_hair_uses_minus_y_frame(self):
        v, f = blue_hair()
        mesh = make_mesh(v, f)
        auto = self.resolve(mesh, make_config())
        self.assertEqual(auto.resolved_front_axis, 4)
        self.assertEqual(bytes(auto), bytes(self.resolve(mesh, make_config(4))))

    def test_null_parity_and_confidence_gated_reciprocal_inputs(self):
        try:
            from tests.test_front_auto_bvh4 import _make_wig_mesh, _rotate_z_cardinal
        except ImportError:
            from test_front_auto_bvh4 import _make_wig_mesh, _rotate_z_cardinal

        v, f = _make_wig_mesh(closed_two_wall=False)
        v = _rotate_z_cardinal(v, 4)
        mesh, cfg = make_mesh(v, f), make_config()
        baseline = self.solve(mesh, cfg, False)
        self.assertEqual(baseline, self.solve(mesh, cfg, True))
        self.assertNotIn("neural_flow_active", baseline[1])

        frame = self.resolve(mesh, cfg)
        canonical = nf.canonical_vertices(v, frame)
        tri = canonical[f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        slots, _ = nf._welded_edges(canonical, f, np.linalg.norm(n, axis=1))
        left, right = slots[0]
        dirs = np.ascontiguousarray(tri[:, 1] - tri[:, 0])
        conf = np.zeros(len(f), np.float32)
        cuts = np.full(3 * len(f), np.nan, np.float32)
        prior = abi.MtgNeuralFlowPriorV1(
            struct_size=C.sizeof(abi.MtgNeuralFlowPriorV1), face_count=len(f),
            face_dir_canonical_xyz=dirs.ctypes.data_as(abi.PF), face_confidence=conf.ctypes.data_as(abi.PF),
            halfedge_cut_prob=cuts.ctypes.data_as(abi.PF),
        )
        conf[left // 3] = .34  # Below the default .35 threshold.
        self.assertEqual(self.solve(mesh, cfg, True, prior)[0], baseline[0])
        conf[left // 3] = .36
        cuts[left], cuts[right] = .1, .7
        two_sided = self.solve(mesh, cfg, True, prior)
        self.assertIs(two_sided[1]["neural_flow_active"], True)
        self.assertEqual(two_sided[1]["neural_flow_faces_used"], 1)
        self.assertEqual(two_sided[1]["neural_cut_edges_overridden"], 1)
        cuts[left], cuts[right] = -1., .4
        self.assertEqual(self.solve(mesh, cfg, True, prior), two_sided)

        conf[0] = np.nan
        out = abi.MtgOutputGroom(struct_size=C.sizeof(abi.MtgOutputGroom), abi_version=101)
        status = self.lib.mtg_solve_groom_with_prior(C.byref(mesh), C.byref(cfg), None, C.byref(prior), C.byref(out))
        self.assertEqual(status, 1)  # MTG_INVALID_ARGUMENT, no result published.
        self.assertFalse(out.owner)


if __name__ == "__main__":
    unittest.main()
