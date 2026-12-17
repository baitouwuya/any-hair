"""UV-free mesh geometry matching the native half-edge and canonical contracts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Reuse the Blender-safe implementation; ONNX Runtime is loaded only for inference.
from addon.any_hair.core.neural_flow import local_pca, voxel_cluster_downsample as voxel_cluster_downsample


def face_normals(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v, f = np.asarray(vertices, np.float32), np.asarray(faces, np.int64)
    twice = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area2 = np.linalg.norm(twice, axis=1)
    return (twice / np.maximum(area2[:, None], 1e-12)).astype(np.float32), area2.astype(np.float32)


def face_centers(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    return np.asarray(vertices)[np.asarray(faces, np.int64)].mean(axis=1).astype(np.float32)


def weld_vertices(vertices: np.ndarray, tolerance: float = 0.0) -> np.ndarray:
    """Return idempotent representative ids; zero tolerance is native exact welding."""

    v = np.asarray(vertices, dtype=np.float64)
    keys = v if tolerance <= 0 else np.round(v / tolerance).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return first[inverse].astype(np.int64)


@dataclass
class ManifoldEdges:
    welded_vertex: np.ndarray
    halfedge_twin: np.ndarray
    edge_faces: np.ndarray
    edge_corners: np.ndarray
    edge_vertices: np.ndarray
    nonmanifold: np.ndarray


def extract_manifold_edges(
    vertices: np.ndarray,
    faces: np.ndarray,
    classifications: np.ndarray | None = None,
    weld_tolerance: float = 0.0,
) -> ManifoldEdges:
    """Pair only reversed, exactly-two incidences like ``topology()`` in C++."""

    f = np.asarray(faces, dtype=np.int64)
    welded = weld_vertices(vertices, weld_tolerance)
    half = np.full((len(f), 3), -1, dtype=np.int64)
    incidence: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for fi, tri in enumerate(f):
        for k in range(3):
            a = int(welded[tri[(k + 1) % 3]])
            b = int(welded[tri[(k + 2) % 3]])
            incidence.setdefault((min(a, b), max(a, b)), []).append((fi, k, 1 if a < b else -1))
    for items in incidence.values():
        if len(items) != 2 or items[0][2] == items[1][2]:
            continue
        (fa, ka, _), (fb, kb, _) = items
        if classifications is not None and (classifications[fa] != 0 or classifications[fb] != 0):
            continue
        half[fa, ka], half[fb, kb] = 3 * fb + kb, 3 * fa + ka
    pairs, corners, verts, nonmanifold = [], [], [], []
    for key, items in incidence.items():
        if len(items) == 2 and half[items[0][0], items[0][1]] >= 0:
            (fa, ka, _), (fb, kb, _) = items
            pairs.append((fa, fb)), corners.append((ka, kb)), verts.append(key), nonmanifold.append(False)
        else:
            for fa, ka, _ in items:
                pairs.append((fa, -1)), corners.append((ka, -1)), verts.append(key), nonmanifold.append(len(items) != 1)
    return ManifoldEdges(
        welded_vertex=welded,
        halfedge_twin=half.reshape(-1),
        edge_faces=np.asarray(pairs, np.int64).reshape(-1, 2),
        edge_corners=np.asarray(corners, np.int64).reshape(-1, 2),
        edge_vertices=np.asarray(verts, np.int64).reshape(-1, 2),
        nonmanifold=np.asarray(nonmanifold, bool),
    )


def signed_dihedral_angles(
    vertices: np.ndarray, faces: np.ndarray, edges: ManifoldEdges, normals: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return signed angle, facing cosine, and convex-ridge diagnostic per edge."""

    n = face_normals(vertices, faces)[0] if normals is None else np.asarray(normals)
    v = np.asarray(vertices)
    angles, facing, convex = [], [], []
    for (fa, fb), (va, vb) in zip(edges.edge_faces, edges.edge_vertices):
        if fb < 0:
            angles.append(0.0), facing.append(-1.0), convex.append(False)
            continue
        axis = v[vb] - v[va]
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        c = float(np.clip(np.dot(n[fa], n[fb]), -1.0, 1.0))
        a = float(np.arctan2(np.dot(axis, np.cross(n[fa], n[fb])), c))
        angles.append(a), facing.append(c), convex.append(a > np.deg2rad(4.0))
    return np.asarray(angles, np.float32), np.asarray(facing, np.float32), np.asarray(convex, bool)


def geometric_features(
    vertices: np.ndarray,
    faces: np.ndarray,
    skull_center: np.ndarray | None = None,
    skull_radius: float = 1.0,
    k: int = 16,
) -> dict[str, np.ndarray]:
    """Build face features with no UV/material dependency."""

    centers = face_centers(vertices, faces)
    normals, area2 = face_normals(vertices, faces)
    pca = local_pca(centers, k)
    center = np.zeros(3, np.float32) if skull_center is None else np.asarray(skull_center, np.float32)
    rel = (centers - center) / max(float(skull_radius), 1e-8)
    feat = np.concatenate((centers, normals, pca, rel, np.log1p(area2[:, None])), axis=1)
    return {"centers": centers, "normals": normals, "area2": area2, "features": feat.astype(np.float32)}


def scatter_back(sampled: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    return np.asarray(sampled)[np.asarray(inverse, dtype=np.int64)]
