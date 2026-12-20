"""Native BVH4 regressions for cardinal frames, open-head clearance and crown sampling.

Covers the BVH4 rotation defect in native/src/spatial_and_manifold.cpp where
resolve_front() rotated vertices, face normals, and binary BVH bounds when
front_axis == MTG_FRONT_AUTO resolved to -X/+Y/-Y, but omitted leaf_tris,
nodes4, and root_bounds (and filtered_tree() copied stale leaf_tris).
"""
import ctypes as C
import json
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))

from any_hair.core import native_bridge as abi  # noqa: E402

MTG_FRONT_AUTO = 0
MTG_FRONT_POS_X = 1
MTG_FRONT_NEG_X = 2
MTG_FRONT_POS_Y = 3
MTG_FRONT_NEG_Y = 4


def _make_wig_mesh(*, closed_two_wall: bool = True, axial_pole: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic Z-up hair wig mesh whose facial opening faces +X."""
    radii = np.array([0.112, 0.104, 0.114], dtype=np.float64)
    segments = 64
    rings = 20
    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    hems: list[int] = []

    shells = (0.010, 0.0) if closed_two_wall else (0.010,)
    for thickness in shells:
        start = len(verts)
        axes = radii + thickness
        # An axial pole puts all adjacent triangles on the same vertical ray;
        # the off-axis fixture isolates front resolution from that shared vertex.
        pole_x, pole_y = (0.0, 0.0) if axial_pole else (0.0013, 0.0007)
        verts.append((pole_x, pole_y, float(axes[2])))
        for ring in range(1, rings + 1):
            for sector in range(segments):
                # azimuth = 0 points along +X (facial opening has a smaller polar angle).
                az = sector * 2.0 * math.pi / segments
                limit = math.radians(66.0 + 72.0 * (1.0 - math.cos(az)) * 0.5)
                polar = limit * ring / rings
                x = axes[0] * math.sin(polar) * math.cos(az)
                y = axes[1] * math.sin(polar) * math.sin(az)
                z = axes[2] * math.cos(polar)
                verts.append((float(x), float(y), float(z)))
        outward = thickness > 0.0
        for sector in range(segments):
            nxt = (sector + 1) % segments
            tri = (start, start + 1 + sector, start + 1 + nxt)
            tris.append(tri if outward else (tri[0], tri[2], tri[1]))
            for ring in range(rings - 1):
                row = start + 1 + ring * segments
                a, b = row + sector, row + segments + sector
                c, d = row + segments + nxt, row + nxt
                if outward:
                    tris.append((a, b, c))
                    tris.append((a, c, d))
                else:
                    tris.append((a, c, b))
                    tris.append((a, d, c))
        hems.append(start + 1 + (rings - 1) * segments)

    if closed_two_wall:
        for sector in range(segments):
            nxt = (sector + 1) % segments
            a, b = hems[0] + nxt, hems[0] + sector
            c, d = hems[1] + sector, hems[1] + nxt
            tris.append((a, b, c))
            tris.append((a, c, d))

    return np.ascontiguousarray(verts, dtype=np.float32), np.ascontiguousarray(tris, dtype=np.int32)


def _rotate_z_cardinal(pos: np.ndarray, target_front: int) -> np.ndarray:
    """Exact cardinal Z-yaw mapping a +X-facing mesh to target_front."""
    out = np.empty_like(pos)
    if target_front == MTG_FRONT_POS_X:
        out[:] = pos
    elif target_front == MTG_FRONT_NEG_X:
        out[:, 0] = -pos[:, 0]
        out[:, 1] = -pos[:, 1]
        out[:, 2] = pos[:, 2]
    elif target_front == MTG_FRONT_POS_Y:
        out[:, 0] = -pos[:, 1]
        out[:, 1] = pos[:, 0]
        out[:, 2] = pos[:, 2]
    elif target_front == MTG_FRONT_NEG_Y:
        out[:, 0] = pos[:, 1]
        out[:, 1] = -pos[:, 0]
        out[:, 2] = pos[:, 2]
    else:
        raise ValueError(f"Unsupported front axis: {target_front}")
    return np.ascontiguousarray(out, dtype=np.float32)


def _input_mesh(pos, tris):
    pos = np.ascontiguousarray(pos, dtype=np.float32)
    tris = np.ascontiguousarray(tris, dtype=np.int32)
    mesh = abi.MtgInputMesh(
        struct_size=C.sizeof(abi.MtgInputMesh),
        abi_version=abi.MTG_ABI_VERSION,
        vertex_count=len(pos),
        triangle_count=len(tris),
        positions_xyz=pos.ctypes.data_as(abi.PF),
        triangle_indices=tris.ctypes.data_as(abi.PI),
    )
    return mesh, pos, tris  # Keep both backing arrays alive through the native solve.


def _solve_raw(lib, pos: np.ndarray, tris: np.ndarray, *, front_axis: int,
               strand_count: int = 2000, points_per_curve: int = 16,
               thread_count: int = 1, head=None) -> dict:
    mesh, pos, tris = _input_mesh(pos, tris)
    if head is not None:
        barrier, head_pos, head_tris = _input_mesh(*head)
    cfg = abi.MtgSolveConfig(
        struct_size=C.sizeof(abi.MtgSolveConfig),
        abi_version=abi.MTG_ABI_VERSION,
        head_mesh=C.pointer(barrier) if head is not None else None,
        front_axis=front_axis,
        parting_mode=0,
        seed=519201,
        strand_count=strand_count,
        points_per_curve=points_per_curve,
        max_macro_locks=24,
        thread_count=thread_count,
        flow_precision=0,
        meters_per_world_unit=1.0,
        root_radius_mm=0.108,
        tip_radius_mm=0.028,
        volume_loft=1.0,
        scalp_inset_ratio=0.022,
        head_clearance_mm=1.5,
        depth_step_mm=2.5,
        fallback_color_linear_rgb=(abi.F32 * 3)(0.08, 0.05, 0.03),
    )
    out = abi.MtgOutputGroom(
        struct_size=C.sizeof(abi.MtgOutputGroom),
        abi_version=abi.MTG_ABI_VERSION,
    )
    try:
        status = lib.mtg_solve_groom(C.byref(mesh), C.byref(cfg), C.byref(out))
        if status != 0:
            err = lib.mtg_last_error().decode("utf-8", "replace")
            raise RuntimeError(f"mtg_solve_groom failed (status={status}): {err}")
        stats_json = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
        points = np.ctypeslib.as_array(
            out.points.positions_xyz, shape=(out.point_count * 3,)
        ).reshape(out.point_count, 3).copy()
        return {
            "front_axis": int(out.frame.front_axis),
            "front_confidence": float(out.frame.front_confidence),
            "curve_count": int(out.curve_count),
            "point_count": int(out.point_count),
            "guide_curve_count": int(out.stats.guide_curve_count),
            "render_curve_count": int(out.stats.render_curve_count),
            "active_triangle_count": int(out.stats.active_triangle_count),
            "cavity_triangle_count": int(out.stats.cavity_triangle_count),
            "macro_lock_count": int(out.stats.macro_lock_count),
            "rejected_render_curves": int(stats_json.get("rejected_render_curves", 0)),
            "stats": stats_json,
            "offsets": np.ctypeslib.as_array(out.curves.offsets, (out.curve_count + 1,)).copy(),
            "radii": np.ctypeslib.as_array(out.points.radius, (out.point_count,)).copy(),
            "points": points,
            "root_triangles": np.ctypeslib.as_array(out.curves.root_triangle, shape=(out.curve_count,)).copy(),
        }
    finally:
        lib.mtg_free_groom(C.byref(out))


def _elevated_crown():
    # A shallow depression seats the fitted bed inside the hair-derived
    # ellipsoid, but well above a spherical head open below the hairline.
    wig, tris = _make_wig_mesh(closed_two_wall=False)
    head = wig * (.088 / np.linalg.norm(wig, axis=1, keepdims=True))
    wig[:, 2] -= .010 * np.exp(-np.sum(wig[:, :2] ** 2, axis=1) / .032**2)
    return wig, tris, head


def _render_roots(result):
    return result["points"][result["offsets"][result["guide_curve_count"]:-1]]


class FrontAutoBvh4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        override = os.environ.get("MTG_NATIVE_LIB")
        cls.lib = abi.load_library(Path(override) if override else None)

    def _assert_all_four_axes_match_explicit(self, *, closed_two_wall: bool):
        base_pos, tris = _make_wig_mesh(closed_two_wall=closed_two_wall)
        requested = 2000
        axes = (
            ("POS_X", MTG_FRONT_POS_X),
            ("NEG_X", MTG_FRONT_NEG_X),
            ("POS_Y", MTG_FRONT_POS_Y),
            ("NEG_Y", MTG_FRONT_NEG_Y),
        )
        for label, axis in axes:
            with self.subTest(mesh="closed" if closed_two_wall else "open", front=label):
                pos = _rotate_z_cardinal(base_pos, axis)
                auto_res = _solve_raw(
                    self.lib, pos, tris, front_axis=MTG_FRONT_AUTO,
                    strand_count=requested, points_per_curve=16, thread_count=1,
                )
                explicit_res = _solve_raw(
                    self.lib, pos, tris, front_axis=axis,
                    strand_count=requested, points_per_curve=16, thread_count=1,
                )
                self.assertEqual(auto_res["front_axis"], axis)
                self.assertEqual(explicit_res["front_axis"], axis)
                self.assertEqual(auto_res["render_curve_count"], requested)
                for key in (
                    "curve_count",
                    "point_count",
                    "guide_curve_count",
                    "render_curve_count",
                    "active_triangle_count",
                    "cavity_triangle_count",
                    "macro_lock_count",
                    "rejected_render_curves",
                ):
                    self.assertEqual(
                        auto_res[key],
                        explicit_res[key],
                        msg=f"{label} AUTO vs explicit mismatch on {key}",
                    )
                for field in ("points", "root_triangles"):
                    np.testing.assert_array_equal(auto_res[field], explicit_res[field], err_msg=f"{label}: {field}")

    def test_elevated_crown_clears_open_head(self):
        wig, tris, head = _elevated_crown()
        control = _solve_raw(self.lib, wig, tris, front_axis=MTG_FRONT_POS_X, thread_count=4)
        result = _solve_raw(self.lib, wig, tris, front_axis=MTG_FRONT_POS_X, thread_count=4, head=(head, tris))
        stats = result["stats"]
        self.assertFalse(stats["explicit_head_closed"])
        self.assertEqual(stats["scalp_mode"], "auto")
        self.assertEqual(stats["head_clearance_rejected_curves"], 0)
        roots = _render_roots(control)
        crown = roots[np.linalg.norm(roots[:, :2], axis=1) < .015]
        self.assertGreater(len(crown), 100)
        gap = np.linalg.norm(crown, axis=1) - .088
        self.assertTrue(np.all((gap > .015) & (gap < .025)))
        kept = np.count_nonzero(np.linalg.norm(_render_roots(result)[:, :2], axis=1) < .015)
        self.assertGreaterEqual(kept, .99 * len(crown))

        # All four control balls of each cubic span must clear a common
        # separating plane outside the sphere containing every head triangle.
        # Positive B-spline weights then certify the entire tube, not just pins.
        counts = np.diff(result["offsets"])
        self.assertGreaterEqual(counts.min(), 4)
        curve = np.repeat(np.arange(len(counts)), counts)
        spans = np.flatnonzero(curve[:-3] == curve[3:])[:, None] + np.arange(4)
        controls = result["points"][spans].astype(np.float64)
        axis = controls.mean(axis=1)
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        bound = np.einsum("ijk,ik->ij", controls, axis) - result["radii"][spans]
        self.assertGreater(bound.min(), np.linalg.norm(head.astype(np.float64), axis=1).max())

    def test_open_crown_requires_outward_skin_under_the_pin(self):
        wig, tris, head = _elevated_crown()
        # A nearby rim, inward-wound sheet or skin above the bed must not
        # authorize the deep central pins that the intact crown supports.
        hole = tris[head[tris, 2].min(axis=1) < .086]
        for case, barrier in (("hole", (head, hole)), ("inward", (head, tris[:, ::-1])),
                              ("buried", (head + [0., 0., .022], tris))):
            with self.subTest(case=case):
                result = _solve_raw(self.lib, wig, tris, front_axis=MTG_FRONT_POS_X, thread_count=4, head=barrier)
                self.assertGreater(result["stats"]["head_clearance_rejected_curves"], 0)
                self.assertGreater(np.linalg.norm(_render_roots(result)[:, :2], axis=1).min(), .009)

    def test_groove_banks_survive_reversed_face_order(self):
        wig, tris = _make_wig_mesh(closed_two_wall=False)
        wig[0, :2] = 0.
        wig[:, 2] -= .008 * np.exp(-(wig[:, 1] / .005)**2)
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                result = _solve_raw(self.lib, wig, tris[::-1] if reverse else tris,
                                    front_axis=MTG_FRONT_POS_X, strand_count=6500, points_per_curve=24, thread_count=4)
                seam = np.asarray(result["stats"]["crown_parting_world"])
                roots = _render_roots(result)
                distance = roots[:, 1] - np.interp(roots[:, 0], seam[:, 0], seam[:, 1])
                band = (abs(roots[:, 0]) < .045) & (abs(distance) < .005) & (roots[:, 2] > .081)
                left = np.count_nonzero(band & (distance > 0))  # +Y in the canonical frame
                right = np.count_nonzero(band & (distance < 0))
                self.assertGreater(min(left, right), 100)
                self.assertLess(max(left, right), 2 * min(left, right))
                starts = result["offsets"][result["guide_curve_count"]:-1][band]
                launch = result["points"][starts + 1] - roots[band]
                launch /= np.linalg.norm(launch, axis=1, keepdims=True)
                self.assertGreater(np.median(launch[:, 2]), .5)
                self.assertGreater(np.median(launch[:, 1] * np.sign(distance[band])), .35)

    def test_closed_two_wall_all_cardinal_axes(self):
        """Exercises resolve_front() + filtered_tree() (exterior_bvh & cavity_barrier_bvh)."""
        self._assert_all_four_axes_match_explicit(closed_two_wall=True)

    def test_single_wall_all_exterior_all_cardinal_axes(self):
        """Exercises resolve_front() moving raw BVH directly into exterior_bvh."""
        self._assert_all_four_axes_match_explicit(closed_two_wall=False)

    def test_axial_pole_bindings_are_thread_count_deterministic(self):
        """Exercise shared-vertex ties and cardinal ray probes through the public solve."""
        pos, tris = _make_wig_mesh(axial_pole=True)
        opts = dict(front_axis=MTG_FRONT_POS_X, strand_count=512, points_per_curve=16)
        serial = _solve_raw(self.lib, pos, tris, thread_count=1, **opts)
        parallel = _solve_raw(self.lib, pos, tris, thread_count=2, **opts)
        self.assertGreater(serial["render_curve_count"], 0)
        for field in ("points", "root_triangles"):
            np.testing.assert_array_equal(serial[field], parallel[field], err_msg=field)


if __name__ == "__main__":
    unittest.main()
