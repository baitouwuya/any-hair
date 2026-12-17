"""Shared deterministic card-lock geometry, fusion, and label transfer helpers.

This module intentionally contains no Blender or training policy.  The two data
front-ends use it so Track A and Track B produce byte-compatible geometry and
label semantics after the same degradation variants.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np

from .geometry import extract_manifold_edges, face_normals, geometric_features, signed_dihedral_angles


ROLE_NAMES = ("MainLock", "BluntFringe", "BackBaseCurtain", "Twintail", "BraidBead_Ahoge")


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _head_surface(direction: np.ndarray, radius: float = 0.095) -> np.ndarray:
    d = unit(direction)
    # Slightly asymmetric cranial ellipsoid, canonical +X front / +Z up.
    return d * np.asarray((radius * 1.03, radius * 0.88, radius * 1.08))


def _orthogonal(tangent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axis = np.eye(3)[int(np.argmin(np.abs(tangent)))]
    right = unit(axis - tangent * np.dot(axis, tangent))
    side = unit(np.cross(tangent, right))
    return right, side


@dataclass(frozen=True)
class CardSpec:
    card_id: int
    role: int
    root: np.ndarray
    tip: np.ndarray
    width: float
    bend: float
    phase: float
    segments: int = 8


def _card_centerline(spec: CardSpec, radius: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, spec.segments + 1)
    root, tip = np.asarray(spec.root), np.asarray(spec.tip)
    # A controlled arch makes twintails visibly lateral while keeping all cards
    # deterministic and smooth enough for normal-aware transfer.
    mid = (root + tip) * 0.5
    outward = unit(np.array([mid[1], -mid[0], 0.0]))
    if np.linalg.norm(outward) < 1e-4:
        outward = np.array([0.0, 1.0, 0.0])
    bend = spec.bend * radius * outward
    p = ((1 - t)[:, None] ** 2 * root[None] + 2 * (1 - t)[:, None] * t[:, None] * mid[None]
         + t[:, None] ** 2 * tip[None] + (np.sin(np.pi * t) ** 1.4)[:, None] * bend[None])
    width = spec.width * (0.68 + 0.32 * (1 - t**1.8))
    if spec.role == 1:  # blunt fringe keeps a broad flat lower edge.
        width *= 0.92 + 0.08 * np.cos(np.pi * t)
    elif spec.role == 4:  # plump pods / ahoge are deliberately short and broad.
        width *= 1.16 - 0.16 * t
    return p, width


def make_card_mesh(specs: Iterable[CardSpec], radius: float = 0.095) -> dict[str, np.ndarray]:
    """Create subdivided diamond-cross-section cards with smooth abs_u (0=spine -> 1=edge) and exact root->tip flow."""
    specs = list(specs)
    vertices: list[np.ndarray] = []
    faces: list[list[int]] = []
    card_ids: list[int] = []
    abs_u: list[float] = []
    v_progress: list[float] = []
    flows: list[np.ndarray] = []
    profile = np.array([
        [ 0.0,  1.00, 0.0],  # 0: front spine ridge
        [ 0.5,  0.55, 0.5],  # 1: front-right mid
        [ 1.0,  0.00, 1.0],  # 2: right edge
        [ 0.5, -0.55, 0.5],  # 3: back-right mid
        [ 0.0, -1.00, 0.0],  # 4: back spine ridge
        [-0.5, -0.55, 0.5],  # 5: back-left mid
        [-1.0,  0.00, 1.0],  # 6: left edge
        [-0.5,  0.55, 0.5],  # 7: front-left mid
    ], dtype=np.float64)
    n_ring = len(profile)
    u_ring = profile[:, 2].astype(np.float32)

    for spec in specs:
        center, widths = _card_centerline(spec, radius)
        tang = unit(np.vstack((center[1] - center[0], np.diff(center, axis=0), center[-1] - center[-2])))
        rings = []
        for k, (p, w, t) in enumerate(zip(center, widths, tang)):
            right, side = _orthogonal(t)
            if np.dot(side, p) < 0:
                side = -side
                right = unit(np.cross(side, t))
            ring = (
                p[None, :]
                + profile[:, 0:1] * (right[None, :] * w)
                + profile[:, 1:2] * (side[None, :] * (w * 0.36))
            )
            rings.append(ring)
        base = len(vertices)
        vertices.extend(np.concatenate(rings, axis=0))
        for k in range(len(rings) - 1):
            vp = float((k + 0.5) / (len(rings) - 1))
            seg_dir = unit(center[k + 1] - center[k])
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                a, b = base + n_ring * k + j, base + n_ring * k + jn
                c, d = base + n_ring * (k + 1) + jn, base + n_ring * (k + 1) + j
                u_val = float(0.5 * (u_ring[j] + u_ring[jn]))
                for tri in ((a, b, c), (a, c, d)):
                    faces.append(list(tri))
                    card_ids.append(spec.card_id)
                    abs_u.append(u_val)
                    v_progress.append(vp)
                    flows.append(seg_dir)
        for k, reverse in ((0, True), (len(rings) - 1, False)):
            vp = float(k / (len(rings) - 1))
            cap_dir = unit(center[1] - center[0]) if k == 0 else unit(center[-1] - center[-2])
            for j in range(1, n_ring - 1):
                tri = (base + n_ring * k, base + n_ring * k + j, base + n_ring * k + j + 1)
                if reverse:
                    tri = tri[::-1]
                faces.append(list(tri))
                card_ids.append(spec.card_id)
                abs_u.append(float((u_ring[0] + u_ring[j] + u_ring[j + 1]) / 3.0))
                v_progress.append(vp)
                flows.append(cap_dir)
    v = np.asarray(vertices, np.float32)
    f = np.asarray(faces, np.int64)
    flow = unit(np.asarray(flows, np.float32)).astype(np.float32)
    # Ensure outward triangle winding without ever inverting root->tip flow polarity.
    n, _ = face_normals(v, f)
    if np.mean((n * (v[f].mean(1))).sum(1)) < 0:
        f = f[:, [0, 2, 1]]
    return dict(vertices=v, faces=f, gt_card_id=np.asarray(card_ids, np.int64),
                gt_abs_u=np.clip(np.asarray(abs_u, np.float32), 0, 1),
                gt_v_progress=np.clip(np.asarray(v_progress, np.float32), 0, 1),
                gt_flow=unit(flow).astype(np.float32),
                gt_lock_role=_role_for_faces(np.asarray(card_ids, np.int64), specs))


def _role_for_faces(card_ids: np.ndarray, specs: Iterable[CardSpec]) -> np.ndarray:
    roles = {int(s.card_id): int(s.role) for s in specs}
    return np.asarray([roles[int(i)] for i in card_ids], np.int64)


def card_specs(style: str, seed: int, count: int = 36, radius: float = 0.095) -> list[CardSpec]:
    """Generate realistic style-distinct hairstyles with all five semantic role families."""
    styles = {"straight", "wavy", "c-curl", "spiral-drill", "high-ponytail", "twin-tails",
              "updo-bun", "side-swept-bangs", "twin-braids", "layered-bob", "short-crop"}
    if style not in styles:
        raise ValueError(f"unknown card-lock style: {style}")
    style_seed = int.from_bytes(hashlib.sha256(f"{style}:{seed}".encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(style_seed)

    if count <= 8:
        roles = [0, 1, 2, 3, 4] + [0] * max(0, count - 5)
    else:
        n_fringe = max(2, int(round(count * (0.28 if style in {"layered-bob", "side-swept-bangs", "straight"} else 0.18))))
        n_back = max(2, int(round(count * (0.24 if style in {"layered-bob", "straight", "wavy", "short-crop"} else 0.16))))
        n_tail = max(1, int(round(count * (0.28 if style in {"twin-tails", "high-ponytail"} else 0.06))))
        n_pod = max(1, int(round(count * (0.28 if style == "twin-braids" else 0.06))))
        n_main = max(1, count - (n_fringe + n_back + n_tail + n_pod))
        roles = [1] * n_fringe + [2] * n_back + [3] * n_tail + [4] * n_pod + [0] * n_main
        roles = roles[:count]

    specs: list[CardSpec] = []
    fringe_idx = back_idx = tail_idx = pod_idx = main_idx = 0
    n_fringe_tot = max(roles.count(1), 1)
    n_back_tot = max(roles.count(2), 1)

    for i, role in enumerate(roles):
        if role == 1:
            frac = (fringe_idx + 0.5) / n_fringe_tot
            fringe_idx += 1
            az = np.deg2rad(-46.0 + 92.0 * frac) + rng.normal(0.0, 0.04)
            z_root = rng.uniform(0.55, 0.85)
            xy = np.sqrt(max(1.0 - z_root * z_root, 0.05))
            root = _head_surface(np.array([np.cos(az) * xy, np.sin(az) * xy, z_root]), radius)
            sweep = 0.025 if style == "side-swept-bangs" else 0.0
            tip = root + np.array([0.022 + rng.uniform(0.0, 0.020), sweep + 0.015 * np.sin(az), -0.055 - rng.uniform(0.0, 0.032)])
            width = rng.uniform(0.09, 0.18) * radius
            bend = float(rng.uniform(-0.18, 0.18))
        elif role == 2:
            frac = (back_idx + 0.5) / n_back_tot
            back_idx += 1
            az = np.deg2rad(110.0 + 140.0 * frac) + rng.normal(0.0, 0.04)
            z_root = rng.uniform(0.32, 0.78)
            xy = np.sqrt(max(1.0 - z_root * z_root, 0.05))
            root = _head_surface(np.array([np.cos(az) * xy, np.sin(az) * xy, z_root]), radius)
            drop = 0.12 if style in {"short-crop", "layered-bob"} else rng.uniform(0.14, 0.23)
            tip = root + np.array([-0.022 + rng.uniform(-0.01, 0.01), 0.022 * np.sin(az), -drop])
            width = rng.uniform(0.28, 0.42) * radius
            bend = float(rng.uniform(-0.12, 0.12))
        elif role == 3:
            side = -1 if tail_idx % 2 else 1
            tail_idx += 1
            if style == "high-ponytail":
                root = _head_surface(np.array([-0.45, rng.uniform(-0.22, 0.22), 0.85]), radius)
                tip = root + np.array([-0.11 - rng.uniform(0.0, 0.06), rng.uniform(-0.04, 0.04), -0.18 - rng.uniform(0.0, 0.09)])
            else:
                root = _head_surface(np.array([-0.15 + rng.uniform(-0.1, 0.1), side * 0.88, 0.45 + rng.uniform(-0.12, 0.15)]), radius)
                tip = root + np.array([-0.03 + rng.uniform(-0.02, 0.02), side * (0.12 + rng.uniform(0.04, 0.11)), -0.14 - rng.uniform(0.0, 0.10)])
            width = rng.uniform(0.11, 0.18) * radius
            bend = float(side * rng.uniform(0.25, 0.55))
        elif role == 4:
            if pod_idx == 0 or style != "twin-braids":
                root = _head_surface(np.array([0.08 + rng.uniform(-0.08, 0.08), rng.uniform(-0.25, 0.25), 0.98]), radius)
                tip = root + np.array([rng.uniform(-0.02, 0.03), rng.uniform(-0.03, 0.03), 0.045 + rng.uniform(0.01, 0.045)])
                width = rng.uniform(0.11, 0.18) * radius
                bend = float(rng.uniform(-0.35, 0.35))
            else:
                side = -1 if pod_idx % 2 else 1
                step = (pod_idx - 1) // 2
                base_p = _head_surface(np.array([-0.10, side * 0.90, 0.25]), radius)
                root = base_p + np.array([0.01 * np.sin(step), side * (0.025 + 0.010 * (step % 2)), -0.028 * step])
                tip = root + np.array([0.008 * np.cos(step), side * (0.014 if step % 2 == 0 else -0.010), -0.034 - rng.uniform(0.0, 0.008)])
                width = rng.uniform(0.14, 0.22) * radius
                bend = float(side * rng.uniform(-0.25, 0.25))
            pod_idx += 1
        else:
            frac = (main_idx + 0.5) / max(roles.count(0), 1)
            main_idx += 1
            az = (-np.pi * 0.92 + 1.84 * np.pi * frac) + rng.normal(0.0, 0.05)
            z_root = rng.uniform(0.38, 0.95)
            xy = np.sqrt(max(1.0 - z_root * z_root, 0.05))
            root = _head_surface(np.array([np.cos(az) * xy, np.sin(az) * xy, z_root]), radius) + rng.normal(0.0, 0.0015, 3)
            if style in {"high-ponytail", "updo-bun"}:
                gather = np.array([-0.065, 0.0, 0.115]) if style == "high-ponytail" else np.array([-0.055, 0.0, 0.095])
                tip = gather + rng.normal(0.0, 0.012, 3)
                bend = float(rng.uniform(-0.22, 0.22))
            elif style == "c-curl":
                tip = root + np.array([0.045 * np.cos(az) + 0.015, 0.045 * np.sin(az), -rng.uniform(0.13, 0.19)])
                bend = float(rng.uniform(0.35, 0.65) * (1 if np.sin(az) >= 0 else -1))
            elif style in {"wavy", "spiral-drill"}:
                tip = root + np.array([0.035 * np.cos(az), 0.035 * np.sin(az), -rng.uniform(0.15, 0.22)])
                bend = float(rng.uniform(-0.55, 0.55))
            elif style == "short-crop":
                tip = root + np.array([0.025 * np.cos(az), 0.025 * np.sin(az), -rng.uniform(0.05, 0.09)])
                bend = float(rng.uniform(-0.15, 0.15))
            else:
                tip = root + np.array([0.035 * np.cos(az), 0.035 * np.sin(az), -rng.uniform(0.10, 0.18)])
                bend = float(rng.uniform(-0.28, 0.28))
            width = rng.uniform(0.09, 0.19) * radius
        specs.append(CardSpec(i, role, root.astype(np.float32), tip.astype(np.float32), float(width),
                              bend, float(rng.uniform(0, 2 * np.pi))))
    return specs


def _smooth_mesh(vertices: np.ndarray, faces: np.ndarray, passes: int) -> np.ndarray:
    if passes <= 0:
        return vertices
    neighbors = [set() for _ in range(len(vertices))]
    for a, b, c in faces:
        neighbors[a].update((int(b), int(c))); neighbors[b].update((int(a), int(c))); neighbors[c].update((int(a), int(b)))
    out = vertices.astype(np.float64).copy()
    for _ in range(passes):
        mean = out.copy()
        for i, ns in enumerate(neighbors):
            if ns: mean[i] = np.mean(out[list(ns)], axis=0)
        out += .35 * (mean - out)
        mean2 = out.copy()
        for i, ns in enumerate(neighbors):
            if ns: mean2[i] = np.mean(out[list(ns)], axis=0)
        out -= .34 * (mean2 - out)
    return out.astype(np.float32)


def _capsule_field(source: dict[str, np.ndarray], pitch: float, seed: int, local: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    v, f, ids = source["vertices"], source["faces"], source["gt_card_id"]
    centers = v[f].mean(1)
    rng = np.random.default_rng(seed)
    lo = v.min(0) - .012; hi = v.max(0) + .012
    shape = np.ceil((hi - lo) / pitch).astype(int) + 1
    if np.prod(shape, dtype=np.int64) > 10_000_000:
        pitch *= 1.5; shape = np.ceil((hi - lo) / pitch).astype(int) + 1
    field = np.full(tuple(shape), -1e3, np.float32)
    for face, center in zip(f, centers):
        if local == "back" and center[0] > 0.0: continue
        if local == "front" and center[0] < 0.0: continue
        tri = v[face]; r = max(float(np.linalg.norm(tri[1] - tri[0])), float(np.linalg.norm(tri[2] - tri[0])), pitch * 1.5) * .6
        idx = (center - lo) / pitch; ext = r / pitch + 2
        st = np.maximum(np.floor(idx - ext).astype(int), 0); en = np.minimum(np.ceil(idx + ext).astype(int) + 1, shape)
        gx, gy, gz = np.ogrid[st[0]:en[0], st[1]:en[1], st[2]:en[2]]
        d = r - pitch * np.sqrt((gx - idx[0])**2 + (gy - idx[1])**2 + (gz - idx[2])**2)
        sl = tuple(slice(a, b) for a, b in zip(st, en)); np.maximum(field[sl], d, out=field[sl])
    field = gaussian_filter(field, .35)
    field += rng.normal(0, pitch * .02, field.shape).astype(np.float32)
    if np.max(field) <= 0:  # Partial mode still needs the untouched region.
        return v.copy(), f.copy()
    vv, ff, _, _ = marching_cubes(field, 0.0, spacing=(pitch,) * 3, allow_degenerate=False)
    return (vv + lo).astype(np.float32), ff.astype(np.int64)


def _transfer(source: dict[str, np.ndarray], vertices: np.ndarray, faces: np.ndarray) -> dict[str, np.ndarray]:
    from scipy.spatial import cKDTree
    src_v, src_f = source["vertices"], source["faces"]
    src_c = src_v[src_f].mean(1); src_n, _ = face_normals(src_v, src_f)
    dst_n, _ = face_normals(vertices, faces); dst_c = vertices[faces].mean(1)
    tree = cKDTree(src_c); k = min(16, len(src_c)); _, candidates = tree.query(dst_c, k=k)
    if k == 1: candidates = candidates[:, None]
    labels = {}
    for key in ("gt_card_id", "gt_abs_u", "gt_v_progress", "gt_flow"):
        labels[key] = []
    for i, choices in enumerate(candidates):
        choices = np.atleast_1d(choices)
        dots = src_n[choices] @ dst_n[i]
        good = choices[dots > .25]
        j = int(good[0] if len(good) else choices[0])
        for key in labels: labels[key].append(source[key][j])
    out = {k: np.asarray(v) for k, v in labels.items()}
    out["gt_lock_role"] = _role_for_faces(out["gt_card_id"], source["_specs"])
    flow = out["gt_flow"].astype(np.float32)
    flow = flow - dst_n * (flow * dst_n).sum(1, keepdims=True)
    out["gt_flow"] = unit(flow).astype(np.float32)
    return out


def fuse_variants(source: dict[str, np.ndarray], seed: int, radius: float = .095) -> list[tuple[str, dict[str, np.ndarray]]]:
    """Return Clean/Light, Medium/Heavy, and partial local fusion variants."""
    result = []
    for name, pitch, passes, local in (("variant_a", .006, 0, None), ("variant_b", .013, 4, None), ("variant_c", .010, 2, "back")):
        v, f = _capsule_field(source, pitch, seed + len(name), local)
        if local is not None:
            # Partial fusion is explicitly local: preserve untouched frontal
            # cards as their original surfaces instead of deleting them from
            # the training target.
            f_local = f
            v_local = v
            f = np.vstack((f_local, source["faces"] + len(v_local)))
            v = np.vstack((v_local, source["vertices"]))
        v = _smooth_mesh(v, f, passes)
        labels = _transfer(source, v, f)
        n, _ = face_normals(v, f); center = np.zeros(3, np.float32)
        edges = extract_manifold_edges(v, f); a, b = edges.edge_faces.T; b_safe = np.where(b >= 0, b, a)
        angle, facing, convex = signed_dihedral_angles(v, f, edges, n)
        feats = geometric_features(v, f, center, radius)
        seam = (labels["gt_card_id"][a] != labels["gt_card_id"][b_safe]).astype(np.float32)
        result.append((name, dict(pos=feats["centers"], normal=n, geom_feats=feats["features"], flow=labels["gt_flow"], faces=f, vertices=v,
                                  edge_index=np.column_stack((a, b_safe)), edge_geom=np.column_stack((angle, facing, convex)).astype(np.float32),
                                  cut_edge=((b < 0) | (angle < -.5)).astype(np.float32)[:, None],
                                  is_convex_ridge=convex.astype(np.float32)[:, None], skull_center=center,
                                  skull_radius=np.float32(radius), gt_card_id=labels["gt_card_id"], gt_abs_u=labels["gt_abs_u"],
                                  gt_v_progress=labels["gt_v_progress"], gt_flow=labels["gt_flow"], gt_lock_role=labels["gt_lock_role"],
                                  gt_lock_seam=seam[:, None], _specs=source["_specs"])))
    return result


def finalize_source(mesh: dict[str, np.ndarray], specs: Iterable[CardSpec], radius: float = .095) -> dict[str, np.ndarray]:
    mesh = dict(mesh); mesh["_specs"] = list(specs)
    mesh["gt_lock_role"] = _role_for_faces(mesh["gt_card_id"], mesh["_specs"])
    mesh["gt_flow"] = unit(mesh["gt_flow"]).astype(np.float32)
    return mesh

