"""Run anyhair-cardlock-opset18.onnx on GLB/OBJ/VRM geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .geometry import extract_manifold_edges, face_centers, face_normals, geometric_features, signed_dihedral_angles
from .infer import _load_mesh
from .model import prepare_numpy_sample_with_meta
from .paths import canonicalize_points


def _vrm1_native_correction(mesh: Path, vertices: np.ndarray) -> np.ndarray:
    """The shared loader applies the VRM 0.x glTF map; undo that map for VRM 1."""
    if mesh.suffix.casefold() not in {".vrm", ".glb", ".gltf"}:
        return vertices
    try:
        marker = b"VRMC_vrm" in mesh.read_bytes()[:2_000_000]
    except OSError:
        marker = False
    return np.column_stack((-vertices[:, 0], -vertices[:, 1], vertices[:, 2])).astype(np.float32) if marker else vertices


def infer(mesh: Path, model: Path, output: Path, n_points=8192, n_edges=24576, front_axis="POS_X", provider="auto") -> dict:
    import onnxruntime as ort
    vertices, faces = _load_mesh(mesh); vertices = _vrm1_native_correction(mesh, vertices)
    vertices = canonicalize_points(vertices, front_axis=front_axis)
    normals, _ = face_normals(vertices, faces); centers = face_centers(vertices, faces); edges = extract_manifold_edges(vertices, faces)
    angle, facing, convex = signed_dihedral_angles(vertices, faces, edges, normals); head = vertices.mean(0); radius = max(float(np.median(np.linalg.norm(vertices - head, axis=1))), 1e-3)
    sample = {"pos": centers, "normal": normals, "flow": np.zeros_like(centers), "geom_feats": geometric_features(vertices, faces, head, radius)["features"], "edge_index": np.maximum(edges.edge_faces, 0), "edge_geom": np.column_stack((angle, facing, convex)).astype(np.float32)}
    packed, meta = prepare_numpy_sample_with_meta(sample, n_points, n_edges)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if provider in {"auto", "cuda"} and "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(model), providers=providers)
    outputs = sess.run(None, {"pos": packed["pos"][None], "normal": packed["normal"][None], "geom_feats": packed["geom"][None], "edge_index": packed["edge_index"][None], "edge_geom": packed["edge_geom"][None], "point_mask": packed["point_mask"][None], "edge_mask": packed["edge_mask"][None]})
    flow, confidence, cut, seam, uv, role_logits = outputs
    flow, confidence = flow[0], confidence[0, :, 0]
    cut = 1.0 / (1.0 + np.exp(-np.clip(cut[0, :, 0], -60.0, 60.0)))
    seam = 1.0 / (1.0 + np.exp(-np.clip(seam[0, :, 0], -60.0, 60.0)))
    uv = uv[0]
    rl = role_logits[0] - role_logits[0].max(axis=-1, keepdims=True)
    role = np.exp(rl) / np.maximum(np.exp(rl).sum(axis=-1, keepdims=True), 1e-12)
    face_nodes = meta["face_to_node"]; face_flow = flow[face_nodes]; face_conf = confidence[face_nodes]; face_uv = uv[face_nodes]; face_roles = role[face_nodes]; face_role_id = face_roles.argmax(-1).astype(np.int64)
    pair_to_packed = {tuple(map(int, p)): i for i, p in enumerate(meta["edge_pairs"])}; raw_seam = np.zeros(len(edges.edge_faces), np.float32); raw_cut = np.zeros(len(edges.edge_faces), np.float32)
    for i, (fa, fb) in enumerate(edges.edge_faces):
        if fb < 0:
            raw_seam[i] = 1.0; raw_cut[i] = 1.0; continue
        na, nb = int(face_nodes[fa]), int(face_nodes[fb])
        if na == nb:
            continue
        key = (na, nb) if na < nb else (nb, na); j = pair_to_packed.get(key)
        if j is not None: raw_seam[i], raw_cut[i] = seam[j], cut[j]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, vertices=vertices, faces=faces, edge_index=edges.edge_faces, flow=face_flow, confidence=face_conf, cut_prob=raw_cut, lock_seam_prob=raw_seam, abs_u=face_uv[:, 0], v_progress=face_uv[:, 1], lock_role_probs=face_roles, lock_role_id=face_role_id)
    frontal = np.abs(np.rad2deg(np.arctan2((centers[edges.edge_faces].mean(1))[:, 1], (centers[edges.edge_faces].mean(1))[:, 0]))) <= 50
    valid = np.isfinite(raw_seam)
    summary = {"mesh": str(mesh), "model": str(model), "seam_rate": float((raw_seam[valid] > .5).mean()) if valid.any() else 0.0, "frontal_seam_rate": float((raw_seam[frontal & valid] > .5).mean()) if (frontal & valid).any() else 0.0, "v_progress_range": [float(face_uv[:, 1].min()), float(face_uv[:, 1].max())], "role_histogram": np.bincount(face_role_id, minlength=5).tolist(), "output": str(output)}
    print(json.dumps(summary, separators=(",", ":")), flush=True); return summary


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mesh", type=Path); ap.add_argument("model", type=Path); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--n-points", type=int, default=8192); ap.add_argument("--n-edges", type=int, default=24576); ap.add_argument("--front-axis", default="POS_X"); ap.add_argument("--provider", choices=("auto", "cuda", "cpu"), default="auto"); args = ap.parse_args(); infer(args.mesh, args.model, args.output, args.n_points, args.n_edges, args.front_axis, args.provider)


if __name__ == "__main__": main()
