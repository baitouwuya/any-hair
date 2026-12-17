"""Run a packed AnyHair ONNX model on a real GLB/OBJ/VRM hair mesh."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .geometry import extract_manifold_edges, face_centers, face_normals, geometric_features, signed_dihedral_angles
from .model import prepare_numpy_sample_with_meta
from .paths import gltf_yup_negz_to_native


def _load_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        import trimesh
    except ImportError as exc:
        raise RuntimeError("infer.py requires trimesh") from exc
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        dumped = loaded.dump(concatenate=True)
        if isinstance(dumped, (list, tuple)):
            geometries = [g for g in dumped if hasattr(g, "vertices") and hasattr(g, "faces")]
        else:
            geometries = [dumped] if hasattr(dumped, "vertices") and hasattr(dumped, "faces") else []
        if not geometries:
            raise ValueError(f"No triangle geometry found in {path}")
        vertices, faces, offset = [], [], 0
        for geometry in geometries:
            v = np.asarray(geometry.vertices, np.float32)
            f = np.asarray(geometry.faces, np.int64).reshape(-1, 3)
            vertices.append(v)
            faces.append(f + offset)
            offset += len(v)
        vertices = np.concatenate(vertices, axis=0)
        faces = np.concatenate(faces, axis=0)
    else:
        vertices = np.asarray(loaded.vertices, np.float32)
        faces = np.asarray(loaded.faces, np.int64).reshape(-1, 3)
    if path.suffix.lower() in {".glb", ".gltf", ".vrm"}:
        vertices = gltf_yup_negz_to_native(vertices)
    return vertices.astype(np.float32), faces.astype(np.int64)


def _mesh_sample(path: Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vertices, faces = _load_mesh(path)
    normals, _ = face_normals(vertices, faces)
    centers = face_centers(vertices, faces)
    edges = extract_manifold_edges(vertices, faces)
    angle, facing, convex = signed_dihedral_angles(vertices, faces, edges, normals)
    head_center = vertices.mean(0)
    radius = float(np.median(np.linalg.norm(vertices - head_center, axis=1)))
    geom = geometric_features(vertices, faces, head_center, max(radius, 1e-3))["features"]
    edge_index = np.maximum(edges.edge_faces, 0).astype(np.int64)
    edge_geom = np.stack((angle, facing, convex.astype(np.float32)), axis=1).astype(np.float32)
    sample = {
        "pos": centers.astype(np.float32),
        "normal": normals.astype(np.float32),
        "flow": np.zeros_like(centers, dtype=np.float32),
        "geom_feats": geom.astype(np.float32),
        "edge_index": edge_index,
        "edge_geom": edge_geom,
    }
    return sample, vertices, faces, edge_geom, edges.edge_faces


def infer(
    mesh_path: str | Path,
    model_path: str | Path,
    n_points: int = 8192,
    n_edges: int = 24576,
    provider: str = "auto",
    output: str | Path | None = None,
    scatter_output: str | Path | None = None,
) -> dict:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("infer.py requires onnxruntime") from exc

    mesh_path, model_path = Path(mesh_path), Path(model_path)
    sample, vertices, faces, raw_edge_geom, raw_edge_faces = _mesh_sample(mesh_path)
    packed, meta = prepare_numpy_sample_with_meta(sample, n_points, n_edges)
    available = ort.get_available_providers()
    if provider == "cuda" or (provider == "auto" and "CUDAExecutionProvider" in available):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(model_path), providers=providers)
    feeds = {
        "pos": packed["pos"][None],
        "normal": packed["normal"][None],
        "geom_feats": packed["geom"][None],
        "edge_index": packed["edge_index"][None],
        "edge_geom": packed["edge_geom"][None],
        "point_mask": packed["point_mask"][None],
        "edge_mask": packed["edge_mask"][None],
    }
    t0 = time.perf_counter()
    flow, confidence, cut_logits = session.run(None, feeds)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    flow = np.asarray(flow[0], np.float32)
    confidence = np.asarray(confidence[0, :, 0], np.float32)
    cut_prob = 1.0 / (1.0 + np.exp(-np.asarray(cut_logits[0, :, 0], np.float32)))

    face_to_node = meta["face_to_node"]
    triangle_flow = flow[face_to_node]
    pair_to_packed = {tuple(map(int, pair)): i for i, pair in enumerate(meta["edge_pairs"])}
    scattered_edge_prob = np.full(len(raw_edge_faces), 0.5, np.float32)
    packed_native = np.zeros(n_edges, dtype=bool)
    for i, (fa, fb) in enumerate(raw_edge_faces):
        if fa < 0 or fb < 0 or fa >= len(face_to_node) or fb >= len(face_to_node):
            continue
        na, nb = int(face_to_node[fa]), int(face_to_node[fb])
        if na == nb:
            continue
        key = (na, nb) if na < nb else (nb, na)
        packed_id = pair_to_packed.get(key)
        if packed_id is not None:
            scattered_edge_prob[i] = cut_prob[packed_id]
            packed_native[packed_id] = packed_native[packed_id] | bool(raw_edge_geom[i, 1] < 0.40)

    valid_points = packed["point_mask"] > 0.5
    valid_edges = packed["edge_mask"] > 0.5
    convex = packed["convex"][:, 0] > 0.5
    pred_cut = cut_prob > 0.5
    native_cut = raw_edge_geom[:, 1] < 0.40
    convex_valid = convex & valid_edges
    diagnostics = {
        "mesh": str(mesh_path),
        "model": str(model_path),
        "provider": session.get_providers()[0],
        "latency_ms": float(latency_ms),
        "face_count": int(len(faces)),
        "welded_edge_count": int(len(raw_edge_faces)),
        "packed_point_count": int(valid_points.sum()),
        "packed_edge_count": int(valid_edges.sum()),
        "mean_confidence": float(confidence[valid_points].mean()) if valid_points.any() else 0.0,
        "convex_ridge_protection_rate": float((~pred_cut[convex_valid]).mean()) if convex_valid.any() else 1.0,
        "cut_ratio": float(pred_cut[valid_edges].mean()) if valid_edges.any() else 0.0,
        "native_facing_lt_0.40_cut_ratio": float(native_cut.mean()) if len(native_cut) else 0.0,
        "native_comparison_agreement": float((pred_cut[valid_edges] == packed_native[valid_edges]).mean()) if valid_edges.any() else 0.0,
        "native_comparison_abs_ratio_delta": float(abs(pred_cut[valid_edges].mean() - packed_native[valid_edges].mean())) if valid_edges.any() else 0.0,
    }
    if scatter_output:
        scatter_path = Path(scatter_output)
        scatter_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(scatter_path, triangle_flow=triangle_flow, edge_cut_probability=scattered_edge_prob, face_to_node=face_to_node)
        diagnostics["scatter_output"] = str(scatter_path)
    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return diagnostics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--n-points", type=int, default=8192)
    ap.add_argument("--n-edges", type=int, default=24576)
    ap.add_argument("--provider", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--scatter-output", type=Path)
    args = ap.parse_args()
    print(json.dumps(infer(args.mesh, args.model, args.n_points, args.n_edges, args.provider, args.output, args.scatter_output), indent=2))


if __name__ == "__main__":
    main()
