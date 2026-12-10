"""Contract and end-to-end tests for the AnyHair agent CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from anyhair.export_io import export_cards_glb, export_cards_obj
from anyhair.mesh_io import inspect_mesh, load_mesh
from anyhair.model import CardsResult, ExitCode, find_native_library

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
                       matrix: list[float] | None = None) -> Path:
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


class TestAnyHairCliContract(unittest.TestCase):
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
        self.assertEqual(set(schema["commands"]), {"doctor", "presets", "schema", "inspect", "groom", "convert"})
        self.assertNotIn("cards", schema["commands"])
        self.assertEqual(schema["hair_cards"], {"status": "in_development"})
        self.assertIn("exit_codes", schema)
        self.assertIn("formats", schema)
        self.assertIn("params_schema", schema["commands"]["groom"])

        # Hair cards subcommand is not exposed publicly in v1.0.1
        rc, stdout, _ = _run_cli("cards", "--help", "--json")
        self.assertEqual(rc, int(ExitCode.USAGE))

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
                "--target", "groom", "--groom-format", "ue-abc,xgen,scalp-obj",
                "--dry-run", "--json",
            )
            self.assertEqual(rc, int(ExitCode.OK), stdout)
            data = _parse_single_json(stdout)
            self.assertTrue(data["ok"])
            self.assertTrue(data["dry_run"])
            self.assertFalse(out_dir.exists())

    @unittest.skipUnless(_has_live_native_dll() and BLUE_HAIR_FIXTURE.is_file(),
                         "Native DLL or fixture unavailable")
    def test_live_end_to_end_groom_and_convert(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Standalone convert --target groom using -o
            out_dir = tmp_path / "bundle"
            rc, stdout, _ = _run_cli(
                "convert", str(BLUE_HAIR_FIXTURE), "-o", str(out_dir),
                "--target", "groom",
                "--groom-format", "ue-abc,xgen,scalp-obj",
                "--json",
            )
            self.assertEqual(rc, int(ExitCode.OK), stdout)
            data = _parse_single_json(stdout)
            self.assertTrue(data["ok"])
            self.assertFalse(data["dry_run"])
            self.assertGreater(data["results"]["groom"]["curve_count"], 0)

            manifest_path = Path(data["manifest_path"])
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(data["artifacts"]), 4)
            self.assertEqual(manifest["artifacts"], data["artifacts"])

            for art in data["artifacts"]:
                p = Path(art["path"])
                self.assertTrue(p.is_file(), f"Missing artifact {p}")
                raw = p.read_bytes()
                self.assertEqual(len(raw), art["bytes"])
                self.assertEqual(hashlib.sha256(raw).hexdigest(), art["sha256"])

            abc_art = next(a for a in data["artifacts"] if a["format"] == "ue-abc")
            self.assertEqual(Path(abc_art["path"]).read_bytes()[:5], b"Ogawa")

            # 2. Direct single-file groom with -o
            abc_single = tmp_path / "single.abc"
            rc, stdout, _ = _run_cli("groom", str(BLUE_HAIR_FIXTURE), "-o", str(abc_single), "--preset", "LIGHT", "--json")
            self.assertEqual(rc, 0, stdout)
            self.assertTrue(_parse_single_json(stdout)["ok"])
            self.assertTrue(abc_single.is_file())
            self.assertEqual(abc_single.read_bytes()[:5], b"Ogawa")


if __name__ == "__main__":
    unittest.main()
