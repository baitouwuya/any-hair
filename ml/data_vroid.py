"""VRoid/GLB synthesis and exact curved UV-derived hair supervision."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import extract_manifold_edges, face_centers, face_normals, geometric_features, signed_dihedral_angles
from .paths import PATHS, gltf_yup_negz_to_native


HAIR_CATEGORIES = ("HairSet", "HairFront", "HairBack", "HairSide", "HairExtra", "HairExtension", "HairAhoge")


def vrm_ctl(args: list[str], binary: Path | None = None, check: bool = True, auto_launch: bool = False, pid: int | None = None) -> Any:
    """Call the verified v0.3 CLI with global flags before the subcommand."""

    prefix = [str(binary or PATHS.vrm_ctl), "--json"]
    if auto_launch:
        prefix.append("--auto-launch")
    if pid is not None:
        prefix.extend(["--pid", str(pid)])
    proc = subprocess.run(prefix + args, capture_output=True, text=True, check=check)
    if not proc.stdout.strip():
        return {"returncode": proc.returncode, "stderr": proc.stderr}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"vrm-ctl did not return JSON: {proc.stdout[-1000:]}") from exc


def list_hair_presets(binary: Path | None = None, limit: int = 100, auto_launch: bool = False, pid: int | None = None) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for category in HAIR_CATEGORIES:
        try:
            payload = vrm_ctl(["presets", "hair", "--category", category, "--limit", str(limit)], binary, auto_launch=auto_launch, pid=pid)
        except (subprocess.CalledProcessError, RuntimeError):
            payload = {}
        result[category] = payload.get("presets", payload.get("items", []))
    return result


def _run_generation(spec: dict[str, Any], binary: Path | None = None, pid: int | None = None) -> dict[str, Any]:
    """Apply one combination to an already-open avatar; preserve separate hair primitives."""

    out = Path(spec["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    for preset_id in spec.get("presets", []):
        vrm_ctl(["apply-preset", preset_id], binary, pid=pid)
    for category, assignments in spec.get("hair", {}).items():
        vrm_ctl(["hair", "--category", category, "--action", "set", *assignments], binary, pid=pid)
    export_args = ["export-vrm", str(out), "--vrm-version", "1", "--title", spec.get("title", out.stem), "--author", "AnyHair-Flow"]
    if spec.get("hair_combination", False):
        export_args.append("--hair-combination")
    vrm_ctl(export_args, binary, pid=pid)
    return {"status": "ok", "out": str(out), "spec": spec}


def generate_batch(manifest_path: str | Path, limit: int = 64, binary: Path | None = None, resume: bool = True, pid: int | None = None) -> list[dict[str, Any]]:
    """Launch/reuse VRoid once, generate a resumable batch, and quit cleanly."""

    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"items": []}
    done = {item.get("id") for item in state["items"] if item.get("status") == "ok"}
    vrm_ctl(["clean-recents", "--pattern", "vroid-synth"], binary, check=False, pid=pid)
    vrm_ctl(["create", "female"], binary, auto_launch=True, pid=pid)
    try:
        presets = list_hair_presets(binary, auto_launch=True, pid=pid)
        combinations = []
        for i in range(limit):
            chosen = []
            for j, category in enumerate(HAIR_CATEGORIES):
                items = presets.get(category, [])
                if items:
                    item = items[(i * 7 + j * 3) % len(items)]
                    chosen.append(item.get("preset_id") or item.get("id") or item.get("key"))
            item_id = f"hair-{i:05d}"
            combinations.append({"id": item_id, "presets": [p for p in chosen if p], "out": str(PATHS.vroid_raw / f"{item_id}.vrm")})
        for spec in combinations:
            if resume and spec["id"] in done:
                continue
            try:
                result = _run_generation(spec, binary, pid=pid)
            except Exception as exc:
                result = {"status": "error", "id": spec["id"], "error": repr(exc), "spec": spec}
            state["items"].append({"id": spec["id"], **result})
            manifest_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    finally:
        vrm_ctl(["quit", "--discard"], binary, check=False, pid=pid)
    return state["items"]


def _read_glb(path: str | Path) -> tuple[dict[str, Any], bytes]:
    raw = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or version != 2 or length > len(raw):
        raise ValueError(f"Not a valid GLB: {path}")
    off, doc, blob = 12, None, b""
    while off < length:
        size, kind = struct.unpack_from("<II", raw, off)
        payload = raw[off + 8 : off + 8 + size]
        if kind == 0x4E4F534A:
            doc = json.loads(payload.decode("utf-8"))
        elif kind == 0x004E4942:
            blob = payload
        off += 8 + size
    if doc is None:
        raise ValueError("GLB has no JSON chunk")
    return doc, blob


def _accessor(doc: dict[str, Any], blob: bytes, index: int) -> np.ndarray:
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    component = {5121: (np.uint8, 1), 5123: (np.uint16, 2), 5125: (np.uint32, 4), 5126: (np.float32, 4)}[acc["componentType"]]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    stride = view.get("byteStride", component[1] * ncomp)
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    arr = np.ndarray((acc["count"], ncomp), dtype=component[0], buffer=blob, offset=start, strides=(stride, component[1])).copy()
    return arr[:, 0] if ncomp == 1 else arr


def _trs(node: dict[str, Any]) -> np.ndarray:
    t = np.asarray(node.get("translation", [0, 0, 0]), np.float32)
    s = np.asarray(node.get("scale", [1, 1, 1]), np.float32)
    x, y, z, w = np.asarray(node.get("rotation", [0, 0, 0, 1]), np.float32)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float32)
    m = np.eye(4, dtype=np.float32)
    m[:3, :3], m[:3, 3] = r * s[None, :], t
    return m


def _world_matrices(nodes: list[dict[str, Any]]) -> list[np.ndarray]:
    world = [np.eye(4, dtype=np.float32) for _ in nodes]
    parent: dict[int, int] = {}
    for i, node in enumerate(nodes):
        for child in node.get("children", []):
            parent[child] = i

    def visit(i: int) -> None:
        world[i] = world[parent[i]] @ _trs(nodes[i]) if i in parent else _trs(nodes[i])
        for child in nodes[i].get("children", []):
            visit(child)

    for i in range(len(nodes)):
        if i not in parent:
            visit(i)
    return world


def _triangle_dp_dv(pos: np.ndarray, uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute affine per-triangle ∂p/∂v from POSITION and TEXCOORD_0."""

    p0, p1, p2 = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
    uv0, uv1, uv2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    dp1, dp2 = p1 - p0, p2 - p0
    du1, dv1 = uv1[:, 0] - uv0[:, 0], uv1[:, 1] - uv0[:, 1]
    du2, dv2 = uv2[:, 0] - uv0[:, 0], uv2[:, 1] - uv0[:, 1]
    det = du1 * dv2 - du2 * dv1
    out = (-du2[:, None] * dp1 + du1[:, None] * dp2) / np.maximum(np.abs(det)[:, None], 1e-12)
    out[det < 0] *= -1.0
    bad = np.abs(det) < 1e-8
    if bad.any():
        out[bad] = (dp1 - dp2)[bad]
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)
    return out.astype(np.float32)


def _connected_face_labels(faces: np.ndarray) -> tuple[np.ndarray, int]:
    """Split a primitive into true vertex-connected lock components."""

    parent = np.arange(len(faces), dtype=np.int64)
    first: dict[int, int] = {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for fi, tri in enumerate(faces):
        for vertex in tri:
            key = int(vertex)
            if key in first:
                union(fi, first[key])
            else:
                first[key] = fi
    roots = np.asarray([find(i) for i in range(len(faces))], np.int64)
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int64), int(labels.max() + 1 if len(labels) else 0)


def _hair_mesh_components(path: str | Path) -> dict[str, Any]:
    """Extract only primitives whose node/mesh/material identifies VRoid hair."""

    doc, blob = _read_glb(path)
    nodes, meshes, materials = doc.get("nodes", []), doc.get("meshes", []), doc.get("materials", [])
    hair_materials = {i for i, m in enumerate(materials) if "hair" in str(m.get("name", "")).lower()}
    world = _world_matrices(nodes)
    all_v, all_f, all_uv, all_flow, all_component, head_points = [], [], [], [], [], []
    vertex_offset, component_id = 0, 0
    for ni, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        mesh = meshes[node["mesh"]]
        node_name = str(node.get("name", "")).lower()
        node_hair = "hair" in node_name or "hair" in str(mesh.get("name", "")).lower()
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos = _accessor(doc, blob, attrs["POSITION"]).astype(np.float32)
            vh = np.concatenate((pos, np.ones((len(pos), 1), np.float32)), 1) @ world[ni].T
            pos = gltf_yup_negz_to_native(vh[:, :3])
            # The audited sample has a Body primitive using a *_HAIR material
            # slot; material-only filtering would leak body geometry. Require
            # the node/mesh identity to be hair, then use material as a check.
            is_hair = node_hair and (prim.get("material") in hair_materials or not hair_materials)
            if not is_hair:
                head_points.append(pos)
                continue
            if "TEXCOORD_0" not in attrs:
                raise ValueError(f"Hair primitive {node.get('name', ni)} has no TEXCOORD_0")
            uv = _accessor(doc, blob, attrs["TEXCOORD_0"]).astype(np.float32)
            indices = _accessor(doc, blob, prim["indices"]).astype(np.int64) if "indices" in prim else np.arange(len(pos), dtype=np.int64)
            indices = indices[: indices.size // 3 * 3].reshape(-1, 3)
            all_v.append(pos)
            all_f.append(indices + vertex_offset)
            all_uv.append(uv)
            all_flow.append(_triangle_dp_dv(pos, uv, indices))
            local_component, count = _connected_face_labels(indices)
            all_component.append(local_component + component_id)
            vertex_offset += len(pos)
            component_id += count
    if not all_v:
        raise ValueError(f"No VRoid hair primitives found in {path}")
    return {
        "vertices": np.concatenate(all_v),
        "faces": np.concatenate(all_f),
        "uv": np.concatenate(all_uv),
        "flow_uv": np.concatenate(all_flow),
        "component": np.concatenate(all_component),
        "head": np.concatenate(head_points) if head_points else None,
        "doc": doc,
    }


def extract_vroid_hair(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Compatibility wrapper returning actual curved hair meshes and lock summaries."""

    data = _hair_mesh_components(path)
    strands = []
    for component in np.unique(data["component"]):
        face_ids = np.flatnonzero(data["component"] == component)
        verts = np.unique(data["faces"][face_ids].reshape(-1))
        if len(verts) >= 2:
            order = verts[np.argsort(data["vertices"][verts, 2])]
            strands.append(data["vertices"][order[[0, -1]]])
    return data["vertices"], data["faces"], strands


def _orient_component_flows(data: dict[str, Any]) -> np.ndarray:
    flow = data["flow_uv"].copy()
    head = data["head"]
    if head is None:
        return flow
    from scipy.spatial import cKDTree

    tree = cKDTree(head)
    for component in np.unique(data["component"]):
        face_ids = np.flatnonzero(data["component"] == component)
        verts = np.unique(data["faces"][face_ids].reshape(-1))
        uv = data["uv"][verts, 1]
        low, high = np.quantile(uv, [0.1, 0.9])
        low_points, high_points = data["vertices"][verts[uv <= low]], data["vertices"][verts[uv >= high]]
        if len(low_points) == 0 or len(high_points) == 0:
            continue
        low_dist = tree.query(low_points, k=1)[0].mean()
        high_dist = tree.query(high_points, k=1)[0].mean()
        if low_dist > high_dist:
            flow[face_ids] *= -1.0
    return flow


def convert_vrm(path: str | Path, output: str | Path, style: str = "ridge", partial_weld: float = 0.0) -> dict[str, Any]:
    """Convert the actual curved VRoid hair mesh to the common face sample format."""

    data = _hair_mesh_components(path)
    vertices, faces = data["vertices"].copy(), data["faces"].copy()
    if partial_weld > 0:
        vertices = np.round(vertices / partial_weld) * partial_weld
    normals, _ = face_normals(vertices, faces)
    centers = face_centers(vertices, faces)
    flow = _orient_component_flows(data)
    flow -= normals * (flow * normals).sum(1, keepdims=True)
    flow /= np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1e-8)
    edges = extract_manifold_edges(vertices, faces)
    angle, facing, convex_signed = signed_dihedral_angles(vertices, faces, edges, normals)
    convex = (np.abs(angle) > np.deg2rad(4.0)) & (facing > 0.0)
    cut = (edges.edge_faces[:, 1] < 0) | edges.nonmanifold
    if len(edges.edge_faces):
        fa, fb = edges.edge_faces[:, 0], edges.edge_faces[:, 1]
        valid = fb >= 0
        same_component = data["component"][fa] == data["component"][fb]
        cut[valid & ~same_component] = True
        concave = (facing < 0.40) | (angle < -0.05)
        cut[valid & same_component] = concave[valid & same_component] & ~convex[valid & same_component]
        cut[valid & convex] = False
    head = data["head"]
    head_center = head.mean(0) if head is not None else vertices.mean(0)
    skull_radius = float(np.median(np.linalg.norm((head if head is not None else vertices) - head_center, axis=1)))
    features = geometric_features(vertices, faces, head_center, max(skull_radius, 1e-3))["features"]
    return {
        "pos": centers.astype(np.float32),
        "normal": normals.astype(np.float32),
        "geom_feats": features.astype(np.float32),
        "flow": flow.astype(np.float32),
        "faces": faces.astype(np.int64),
        "vertices": vertices.astype(np.float32),
        "edge_index": np.maximum(edges.edge_faces, 0).astype(np.int64),
        "edge_geom": np.stack((angle, facing, convex.astype(np.float32)), axis=1).astype(np.float32),
        "cut_edge": cut.astype(np.float32)[:, None],
        "is_convex_ridge": convex.astype(np.float32)[:, None],
        "component": data["component"],
        "source_vrm": np.asarray(str(path)),
        "source_style": np.asarray(style),
        "convex_signed": convex_signed.astype(np.float32),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--manifest", type=Path, default=PATHS.vroid_raw / "manifest.json")
    g.add_argument("--limit", type=int, default=64)
    g.add_argument("--pid", type=int)
    c = sub.add_parser("convert")
    c.add_argument("input", type=Path)
    c.add_argument("output", type=Path)
    c.add_argument("--style", choices=("ridge", "volumetric"), default="ridge")
    c.add_argument("--partial-weld", type=float, default=0.0)
    args = ap.parse_args()
    if args.cmd == "generate":
        generate_batch(args.manifest, args.limit, pid=args.pid)
    else:
        sample = convert_vrm(args.input, args.output, args.style, args.partial_weld)
        np.savez_compressed(args.output, **sample)
        print(json.dumps({"output": str(args.output), "faces": len(sample["pos"]), "edges": len(sample["edge_index"]), "finite_flow": bool(np.isfinite(sample["flow"]).all()), "convex_ridge_count": int(sample["is_convex_ridge"].sum()), "cut_ratio": float(sample["cut_edge"].mean())}))


if __name__ == "__main__":
    main()
