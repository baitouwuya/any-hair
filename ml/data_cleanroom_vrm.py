"""Verify and convert VRoid stock exports and multi-artist VRM 0.x/1.0 avatars.

Usage: python -m ml.data_cleanroom_vrm [--source stock|avatars|both] [--limit N]
Stock requires --stock-review <JSON>. Each items row must contain id, sha256,
license_spdx=VRoid-Studio-Art11-Commercial, reviewer, basis, permission_file and
permission_sha256. Archive pixiv authorization covering this pipeline and intended
release next to the review. Unrestricted embedded VRM permissions are also required.
Avatar registry.jsonl rows bind local VRMs via file (relative to source), sha256,
project_id and avatar_id. projects.json supplies collection license/credit and
avatars.json confirms the asset ID and upstream URL (or use nested collection data).
A registry row for an upstream unversioned CC-BY entry needs CC-BY-4.0 plus a
rights-holder license_evidence_file and license_evidence_sha256 (relative to source).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np

from .cleanroom import (SOURCE_NAMES, VROID_LICENSE, credit, evidence, normalize_cc,
                        publish_sample, safe_path)
from .geometry import extract_manifold_edges, face_normals, geometric_features
from .paths import PATHS, gltf_yup_negz_to_native

HAIR = re.compile(r"hair|bang|fringe|ponytail|pigtail|braid|[\u9aea\u9af9\u9ae2\u9aee]|cheveux|cabell|capell", re.I)
NOT_HAIR = re.compile(r"eyebrow|eyelash|beard|moustache|hairpin|headband|earring|hair.?clip|skirt|ribbon|wing|breast|bust|(?:fox|cat|wolf|rabbit)[ ._-]*tail", re.I)
CHANGE = "Extracted hair geometry and root-to-tip tangent and cut labels; generated clean and partially welded variants."


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-15)


def mesh_sample(vertices, faces, flow, locks, center, radius, *, closed=False, **extras):
    """Common training contract; positive signed bends are convex for outward winding."""
    vertices = np.asarray(vertices, np.float32)
    faces = np.asarray(faces, np.int64)
    flow = np.asarray(flow, np.float32)
    locks = np.asarray(locks, np.int64)
    normals, area = face_normals(vertices, faces)
    if (not len(faces) or not np.isfinite(vertices).all() or not np.isfinite(flow).all()
            or np.any(area <= 1e-11) or np.any(locks < 0)
            or not np.allclose(np.linalg.norm(flow, axis=1), 1, atol=2e-6)):
        raise ValueError("Non-finite, degenerate, or unlabelled hair geometry")
    edges = extract_manifold_edges(vertices, faces)
    a, b = edges.edge_faces.T
    joined = b >= 0
    if closed and not np.all(joined):
        raise ValueError("Expected a consistently wound closed two-manifold hair surface")
    b_safe = np.where(joined, b, a)
    facing = np.where(joined, (normals[a] * normals[b_safe]).sum(1), -1.).clip(-1., 1.)
    corner = edges.edge_corners[:, 0]
    tail = faces[a, (corner + 1) % 3]
    tip = faces[a, (corner + 2) % 3]
    axis = unit(vertices[tip] - vertices[tail])
    angle = np.where(joined, np.arctan2((axis * np.cross(normals[a], normals[b_safe])).sum(1), facing), 0.)
    boundary = ~joined | edges.nonmanifold
    inter_lock = joined & (locks[a] != locks[b_safe])
    # Do not turn every nearest-lock Voronoi boundary on a smooth crown into a cut.
    coherence = (flow[a] * flow[b_safe]).sum(1)
    cut = boundary | ((angle < -.50) & (coherence < .70)) | (inter_lock & (angle < -.085))
    # Clear lock transitions at true overlap welds, including nearly orthogonal directions.
    cut |= inter_lock & (coherence < .45)
    ridge = joined & ~cut & (angle > np.deg2rad(4))
    features = geometric_features(vertices, faces, center, radius)
    return dict(pos=features["centers"], normal=normals, geom_feats=features["features"], flow=flow,
                faces=faces, vertices=vertices, edge_index=np.column_stack((a, b_safe)),
                edge_geom=np.column_stack((angle, facing, ridge)).astype(np.float32),
                cut_edge=cut[:, None].astype(np.float32), is_convex_ridge=ridge[:, None].astype(np.float32),
                lock_id=locks, component=locks, skull_center=np.asarray(center, np.float32),
                skull_radius=np.asarray(radius, np.float32), **extras)


def glb(payload: bytes) -> tuple[dict, bytes]:
    magic, version, length = struct.unpack_from("<4sII", payload)
    if magic != b"glTF" or version != 2 or length != len(payload):
        raise ValueError("Expected a self-contained glTF 2.0 VRM")
    off, chunks = 12, {}
    while off < length:
        size, kind = struct.unpack_from("<I4s", payload, off)
        off += 8
        if off + size > length or kind in chunks:
            raise ValueError("Invalid GLB chunk")
        chunks[kind] = payload[off:off + size]
        off += size
    doc = json.loads(chunks[b"JSON"])
    if len(doc.get("buffers", [])) != 1 or "uri" in doc["buffers"][0]:
        raise ValueError("External buffers are not imported")
    return doc, chunks[b"BIN\x00"]


_CTYPES = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def accessor(doc, blob, index):
    a = doc["accessors"][index]
    width, size = _NCOMP[a["type"]], a["count"]
    dtype = np.dtype(_CTYPES[a["componentType"]])

    def view(spec, count, n, dt, stride=True):
        bv = doc["bufferViews"][spec["bufferView"]]
        if bv.get("buffer", 0) != 0 or bv.get("extensions"):
            raise ValueError("Unsupported compressed/external buffer view")
        offset = spec.get("byteOffset", 0)
        start = bv.get("byteOffset", 0)
        step = bv.get("byteStride", n * dt.itemsize) if stride else n * dt.itemsize
        span = max(count - 1, 0) * step + n * dt.itemsize
        if offset < 0 or start < 0 or step < n * dt.itemsize or offset + span > bv["byteLength"] or start + offset + span > len(blob):
            raise ValueError("Accessor outside buffer view")
        return np.ndarray((count, n), dtype=dt, buffer=blob, offset=start + offset, strides=(step, dt.itemsize))

    out = view(a, size, width, dtype) if "bufferView" in a else np.zeros((size, width), dtype)
    if "sparse" in a:
        sp = a["sparse"]
        ix = view(sp["indices"], sp["count"], 1, np.dtype(_CTYPES[sp["indices"]["componentType"]]), False).ravel()
        out = out.copy()
        out[ix] = view(sp["values"], sp["count"], width, dtype, False)
    if a.get("normalized") and dtype.kind in 'ui':
        out = np.maximum(out.astype(np.float64) / np.iinfo(dtype).max, -1.)
    return out


def world_matrices(nodes):
    parent = {}
    for i, node in enumerate(nodes):
        for c in node.get("children", []):
            if c in parent:
                raise ValueError("glTF node has multiple parents")
            parent[c] = i
    world, active = {}, set()

    def matrix(i):
        if i not in world:
            if i in active:
                raise ValueError("glTF node cycle")
            active.add(i)
            node = nodes[i]
            if "matrix" in node:
                m = np.asarray(node["matrix"]).reshape(4, 4).T
            else:
                x, y, z, w = unit(np.asarray(node.get("rotation", (0., 0., 0., 1.))))
                m = np.eye(4)
                m[:3, :3] = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                                      [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                                      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]) * node.get("scale", (1., 1., 1.))
                m[:3, 3] = node.get("translation", (0., 0., 0.))
            world[i] = matrix(parent[i]) @ m if i in parent else m
            active.remove(i)
        return world[i]
    return [matrix(i) for i in range(len(nodes))]


def triangles(indices, mode):
    if mode == 4:
        return indices.reshape(-1, 3)
    if mode in (5, 6) and len(indices) >= 3:
        first = indices[:-2] if mode == 5 else np.full(len(indices) - 2, indices[0])
        faces = np.column_stack((first, indices[1:-1], indices[2:]))
        if mode == 5:
            faces[1::2] = faces[1::2, [1, 0, 2]]
        return faces
    raise ValueError("Primitive is not a triangle surface")


def topology_components(faces):
    """Connected via edges, not a single vertex where two locks happen to touch."""
    parent = list(range(len(faces)))
    edge = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, tri in enumerate(faces):
        for a, b in zip(tri, np.roll(tri, -1)):
            k = (min(a, b), max(a, b))
            if k in edge:
                parent[root(i)] = root(edge[k])
            else:
                edge[k] = i
    return np.unique([root(i) for i in range(len(faces))], return_inverse=True)[1].reshape(-1)


def uv_hair_labels(vertices, faces, corners, head_distance, *, root_hint=None):
    """Exact piecewise-linear ∂P/∂v (no degenerate-UV fallback or global average).

    Score each UV island at both ends against the head, then verify adjacent
    derivatives. Drop unproven islands instead of guessing labels for them.
    """
    vertices, corners = np.asarray(vertices, float), np.asarray(corners, float)
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("Missing or invalid positions")
    q = vertices[faces]
    u = corners[:, 1:] - corners[:, :1]
    e = q[:, 1:] - q[:, :1]
    denominator = u[:, 0, 0] * u[:, 1, 1] - u[:, 1, 0] * u[:, 0, 1]
    deriv = e[:, 1] * u[:, 0, :1] - e[:, 0] * u[:, 1, :1]
    valid = ((np.abs(denominator) > 1e-12) & np.isfinite(corners).all(axis=(1, 2))
             & (np.linalg.norm(deriv, axis=1) > 1e-13)
             & (np.linalg.norm(np.cross(e[:, 0], e[:, 1]), axis=1) > 1e-11))
    f, uv = faces[valid], corners[valid]
    if not len(f):
        raise ValueError("No non-degenerate UV triangles")
    # Exact seam duplicates join only when positions AND corner UVs agree.
    puv = np.column_stack((vertices[f].reshape(-1, 3), uv.reshape(-1, 2)))
    uv_vertex, inv = np.unique(puv, axis=0, return_inverse=True)
    chart_faces = inv.reshape(-1, 3)
    chart = topology_components(chart_faces)
    raw = unit(deriv[valid] * np.sign(denominator[valid, None]))
    distance = head_distance(uv_vertex[:, :3])
    hint_distance = None if root_hint is None else np.linalg.norm(uv_vertex[:, :3] - root_hint, axis=1)
    label = np.full(len(f), -1, np.int64)
    flows = raw.copy()
    grouped = np.argsort(chart, kind="stable")
    for k, ids in enumerate(np.split(grouped, np.flatnonzero(np.diff(chart[grouped])) + 1)):
        points = np.unique(chart_faces[ids])
        v = uv_vertex[points, 4]
        dv = np.ptp(v)
        if dv <= 1e-6:
            continue
        low = points[v <= v.min() + dv * .15]
        high = points[v >= v.max() - dv * .15]
        dl, dh = np.quantile(distance[low], .25), np.quantile(distance[high], .25)
        # A UV island far from the head is not a proven strand root.
        if min(dl, dh) > .06 or abs(dl - dh) < max(.0008, .08 * min(dl, dh)):
            continue
        sign = 1. if dl < dh else -1.
        if hint_distance is not None:
            hl, hh = np.median(hint_distance[low]), np.median(hint_distance[high])
            if min(hl, hh) < .015 and abs(hl - hh) > .012 and (hl < hh) != (sign > 0):
                continue
        chart_corners = np.searchsorted(points, chart_faces[ids])
        adjacency = extract_manifold_edges(uv_vertex[points], chart_corners)
        # The test uses paired real edges and allows curved (even winding) locks.
        a, b = adjacency.edge_faces.T
        complete = b >= 0
        similarity = (raw[ids[a[complete]]] * raw[ids[b[complete]]]).sum(1)
        if (len(similarity) and (np.quantile(similarity, .10) < .25 or similarity.min() < -.25)):
            continue
        label[ids] = k
        flows[ids] *= sign
    ok = label >= 0
    if not ok.any():
        raise ValueError("No UV island has coherent, head-anchored root-to-tip flow")
    return f[ok], flows[ok], label[ok], uv[ok]


def _head_bone(doc):
    ext = doc.get("extensions", {})
    if "VRMC_vrm" in ext:
        return ext["VRMC_vrm"].get("humanoid", {}).get("humanBones", {}).get("head", {}).get("node")
    return next((b["node"] for b in ext.get("VRM", {}).get("humanoid", {}).get("humanBones", []) if b["bone"] == "head"), None)


def _has_hair(name):
    # "Ponytail" and "pigtail" are hair; a standalone "tail" is not.
    return bool(HAIR.search(name) and not NOT_HAIR.search(re.sub(r"(pony|pig)tail", "hair", name, flags=re.I)))


def spring_chains(doc, xyz, head_index):
    nodes = doc["nodes"]
    ext = doc.get("extensions", {})

    def descendants(roots):
        out, todo = set(), list(roots)
        while todo:
            n = todo.pop()
            if n not in out:
                out.add(n)
                todo.extend(nodes[n].get("children", []))
        return out

    roots_under_head = descendants([head_index]) - {head_index}
    old = ext.get("VRM", {}).get("secondaryAnimation", {}).get("boneGroups", [])
    new = ext.get("VRMC_springBone", {}).get("springs", [])
    candidate = [(g.get("comment") or "", r, descendants([r])) for g in old for r in g.get("bones", [])]
    for g in new:
        joints = [j["node"] for j in g.get("joints", [])]
        if joints:
            candidate.append((g.get("name") or "", joints[0], set(joints)))
    accepted = []
    for name, root, chain in candidate:
        name += " " + nodes[root].get("name", "")
        if NOT_HAIR.search(re.sub(r"(pony|pig)tail", "hair", name, flags=re.I)):
            continue
        if _has_hair(name) or (root in roots_under_head and np.linalg.norm(xyz[root] - xyz[head_index]) < .25):
            accepted.append((chain, root))
    return accepted


def _skinned_positions(doc, blob, a, m, ids, weights, matrices, skin):
    if skin is None or ids is None or "inverseBindMatrices" not in skin:
        return a @ m[:3, :3].T + m[:3, 3]
    inv = accessor(doc, blob, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    transforms = np.asarray([matrices[j] for j in skin["joints"]]) @ inv
    transform = transforms[ids]
    w = weights / np.maximum(weights.sum(1, keepdims=True), 1e-12)
    out = ((np.einsum('nkij,nj->nki', transform[:, :, :3, :3], a) + transform[:, :, :3, 3]) * w[..., None]).sum(1)
    zero = w.sum(1) == 0
    out[zero] = a[zero] @ m[:3, :3].T + m[:3, 3]
    return out


def _primitive(doc, blob, node, prim, world, index):
    at = prim["attributes"]
    a = accessor(doc, blob, at["POSITION"])
    skin = doc["skins"][node["skin"]] if "skin" in node else None
    ids, weights = None, None
    if skin is not None and "JOINTS_0" in at and "WEIGHTS_0" in at:
        ids = accessor(doc, blob, at["JOINTS_0"]).astype(np.int64)
        weights = accessor(doc, blob, at["WEIGHTS_0"])
        if "JOINTS_1" in at and "WEIGHTS_1" in at:
            ids = np.concatenate((ids, accessor(doc, blob, at["JOINTS_1"]).astype(np.int64)), axis=1)
            weights = np.concatenate((weights, accessor(doc, blob, at["WEIGHTS_1"])), axis=1)
    positions = _skinned_positions(doc, blob, a, world[index], ids, weights, world, skin)
    joint_ids = np.asarray(skin["joints"])[ids] if ids is not None else None
    return positions, joint_ids, weights


def extract_hair(doc, blob):
    nodes = doc["nodes"]
    world = world_matrices(nodes)
    is_v1 = "VRMC_vrm" in doc.get("extensions", {})

    def transform(p):
        # VRM 1.0 faces +Z; VRM 0.x faces -Z. Both transform to native +X.
        return np.asarray(p[:, [2, 0, 1]], np.float32) if is_v1 else gltf_yup_negz_to_native(p)
    xyz = transform(np.array([m[:3, 3] for m in world]))
    head = _head_bone(doc)
    if head is None:
        head = next((i for i, n in enumerate(nodes) if re.search(r"(?:^|[ _:.])head$", n.get("name", ""), re.I)), None)
    if head is None:
        raise ValueError("No verified head bone")
    chains = spring_chains(doc, xyz, head)
    materials = doc.get("materials", [])
    skin_parts, hair_parts = [], []
    rejected = 0
    for ni, n in enumerate(nodes):
        if "mesh" not in n:
            continue
        mesh = doc["meshes"][n["mesh"]]
        for prim in mesh["primitives"]:
            m = materials[prim["material"]] if "material" in prim else {}
            names = " ".join((n.get("name", ""), mesh.get("name", ""), m.get("name", "")))
            if NOT_HAIR.search(re.sub(r"(pony|pig)tail", "hair", names, flags=re.I)):
                continue
            named = _has_hair(names)
            skin_named = bool(re.search(r"head|face|skin|body", names, re.I))
            try:
                p, joints, weights = _primitive(doc, blob, n, prim, world, ni)
                p = transform(p)
                at = prim["attributes"]
                count = len(p)
                ix = accessor(doc, blob, prim["indices"]).ravel() if "indices" in prim else np.arange(count)
                f = triangles(ix.astype(np.int64), prim.get("mode", 4))
                if np.any(f < 0) or np.any(f >= count):
                    raise ValueError("Index outside positions")
                mask = np.ones(count, bool) if named else np.zeros(count, bool)
                root_hint = None
                if joints is not None:
                    strongest = 0
                    for chain, anchor in chains:
                        skinned = (weights * np.isin(joints, list(chain))).sum(1) >= .45
                        mask |= skinned
                        if skinned.sum() > strongest:
                            strongest = skinned.sum()
                            root_hint = xyz[anchor]
                if skin_named and not named:
                    is_head = np.linalg.norm(p - xyz[head], axis=1) < .24
                    if joints is not None:
                        is_head &= ((weights * (joints == head)).sum(1) > .3)
                    if np.any(is_head & ~mask):
                        skin_parts.append(p[is_head & ~mask])
                if "TEXCOORD_0" in at and np.any(mask):
                    f = f[np.all(mask[f], axis=1)]
                    if len(f):
                        if np.linalg.det(world[ni][:3, :3]) < 0:
                            f = f[:, [0, 2, 1]]
                        hair_parts.append((p, f, accessor(doc, blob, at["TEXCOORD_0"])[f], root_hint))
            except (ValueError, KeyError, IndexError, TypeError):
                rejected += 1
    if not hair_parts:
        raise ValueError("No named or spring-skinned hair with a valid UV mesh")
    from scipy.spatial import cKDTree
    if skin_parts:
        skin = np.vstack(skin_parts)
        center = (np.quantile(skin, .05, axis=0) + np.quantile(skin, .95, axis=0)) / 2
        radius = float(np.clip(np.quantile(np.linalg.norm(skin - center, axis=1), .8), .045, .16))
        tree = cKDTree(skin)

        def distance(p):
            return tree.query(p)[0]
    else:
        # Verified humanoid pivot; use the superior cranial envelope, not the whole avatar.
        center, radius = xyz[head] + np.array([0., 0., .065]), .09

        def distance(p):
            return np.abs(np.linalg.norm(p - center, axis=1) - radius)

    chunks, offset, lock_offset = [], 0, 0
    for p, f, uv, root in hair_parts:
        try:
            f, flow, locks, uv = uv_hair_labels(p, f, uv, distance, root_hint=root)
        except ValueError:
            rejected += 1
            continue
        used, indices = np.unique(f, return_inverse=True)
        chunks.append((p[used], indices.reshape(-1, 3) + offset, flow, locks + lock_offset, uv))
        offset += len(used)
        lock_offset += int(locks.max()) + 1
    if not chunks:
        raise ValueError("No hair component passed UV and head-proximity verification")
    v, f, d, locks, uv = [np.concatenate(col) for col in zip(*chunks)]
    return v - center, f, d, locks, uv, radius, rejected


def partial_weld(vertices, faces, tolerance=.0025):
    """Greedily merge nearby representatives (Euclidean metres, not voxel quantization)."""
    from scipy.spatial import cKDTree
    neighbors = cKDTree(vertices).query_ball_point(vertices, tolerance)
    remap = np.full(len(vertices), -1, np.int64)
    for i, ids in enumerate(neighbors):
        if remap[i] != -1:
            continue
        ids = np.asarray(ids, np.int64)
        remap[ids[remap[ids] == -1]] = i
    mapped = remap[faces]
    _, area = face_normals(vertices, mapped)
    return mapped, area > 1e-11


def vrm_samples(doc, blob):
    v, f, flow, locks, uv, radius, rejected = extract_hair(doc, blob)
    meta = dict(skipped_primitives=np.asarray(rejected))
    yield "clean", mesh_sample(v, f, flow, locks, np.zeros(3), radius, uv_corners=uv, **meta)
    w, keep = partial_weld(v, f)
    if not np.any(keep):
        raise ValueError("Partial welding collapsed all hair triangles")
    # Recompute the exact derivative on welded geometry, retaining the *source UV sign*.
    # A welding-induced reversal is rejected, not flipped to disguise lost polarity.
    u = uv[keep, 1:] - uv[keep, :1]
    den = u[:, 0, 0] * u[:, 1, 1] - u[:, 1, 0] * u[:, 0, 1]

    def derivative(faces):
        e = v[faces[:, 1:]] - v[faces[:, :1]]
        return unit((e[:, 1] * u[:, 0, :1] - e[:, 0] * u[:, 1, :1]) * np.sign(den[:, None]))

    original_sign = np.sign((derivative(f[keep]) * flow[keep]).sum(1))
    d = derivative(w[keep]) * original_sign[:, None]
    stable = (d * flow[keep]).sum(1) >= .70
    candidate = np.flatnonzero(keep)[stable]
    candidate_flow = d[stable]
    verified = np.ones(len(candidate), bool)
    sort = np.argsort(locks[candidate], kind="stable")
    if len(sort):
        bounds = np.flatnonzero(np.diff(locks[candidate[sort]])) + 1
        uv_extent = {}
        for k, tri in zip(locks, uv[:, :, 1]):
            low, high = uv_extent.get(k, (np.inf, -np.inf))
            uv_extent[k] = min(low, tri.min()), max(high, tri.max())
        for ids in np.split(sort, bounds):
            original = uv[candidate[ids], :, 1]
            low, high = uv_extent[locks[candidate[ids[0]]]]
            if original.min() > low + .15*(high-low) or original.max() < high - .15*(high-low):
                verified[ids] = False
    if not verified.any():
        raise ValueError("No stable UV tangents with preserved endpoints after partial welding")
    chosen = candidate[verified]
    yield "welded", mesh_sample(v, w[chosen], candidate_flow[verified], locks[chosen], np.zeros(3), radius,
                                uv_corners=uv[chosen], **meta)


def _entries(doc, key):
    rows = doc.get(key, doc.get("items", doc)) if isinstance(doc, dict) else doc
    if isinstance(rows, dict):
        return [dict(v, id=v.get("id", k)) for k, v in rows.items() if isinstance(v, dict)]
    if not isinstance(rows, list):
        raise ValueError(f"Invalid {key} metadata")
    return rows


def _open_json(p, root):
    return json.loads(safe_path(p, within=root).read_text(encoding="utf-8-sig"))


def _value(row, *names):
    return next((row[name] for name in names if row.get(name)), None)


def _license_value(row):
    value = _value(row, "license_spdx", "license_url", "license")
    if isinstance(value, dict):
        value = _value(value, "spdx", "url", "id", "name")
    return value


def _embedded_license(doc, spdx):
    ext = doc.get("extensions", {})
    if "VRMC_vrm" in ext:
        meta = ext["VRMC_vrm"].get("meta", {})
        if (meta.get("commercialUsage") in {"personalNonProfit", "personalProfit"}
                or meta.get("modification") == "prohibited" or meta.get("allowRedistribution") is False):
            raise PermissionError("VRM 1.0 metadata restricts commercial use, modification, or redistribution")
        if spdx == VROID_LICENSE and (meta.get("commercialUsage") != "corporation"
                or meta.get("modification") != "allowModificationRedistribution"
                or meta.get("allowRedistribution") is not True):
            raise PermissionError("Stock VRM requires an explicitly unrestricted commercial export")
        url = meta.get("otherLicenseUrl")
        if url and normalize_cc(url) != spdx:
            raise PermissionError("VRM 1.0 embedded license disagrees with registry")
    elif "VRM" in ext:
        meta = ext["VRM"].get("meta", {})
        if meta.get("commercialUssageName") == "Disallow" or meta.get("licenseName") in {
            "Redistribution_Prohibited", "CC_BY_NC", "CC_BY_SA", "CC_BY_ND", "CC_BY_NC_SA", "CC_BY_NC_ND",
        }:
            raise PermissionError("VRM 0.x metadata restricts commercial use or redistribution")
        if meta.get("licenseName") in {"CC0", "CC_BY"} and spdx != VROID_LICENSE:
            embedded = "CC0-1.0" if meta["licenseName"] == "CC0" else "CC-BY-4.0"
            if embedded != spdx:
                raise PermissionError("VRM 0.x embedded license disagrees with registry")
        url = meta.get("otherLicenseUrl") or meta.get("otherPermissionUrl")
        if url and normalize_cc(url) != spdx:
            raise PermissionError("VRM 0.x embedded license disagrees with registry")
        if spdx == VROID_LICENSE and meta.get("commercialUssageName") != "Allow":
            raise PermissionError("Stock VRM is missing explicit commercial export permission")
    else:
        raise ValueError("Missing VRM extension")


def stock_queue(root, review):
    root = safe_path(root)
    manifest = safe_path(root / "manifest.json", within=root)
    review = safe_path(review)
    approved = {r["id"]: r for r in _entries(_open_json(review, review.parent), "items")}
    for row in _entries(_open_json(manifest, root), "items"):
        ident, spec = row.get("id"), row.get("spec", {})
        if row.get("status") != "ok" or ident not in approved:
            continue
        audit = approved[ident]
        if (not audit.get("reviewer") or not audit.get("basis") or audit.get("license_spdx") != VROID_LICENSE
                or not re.fullmatch(r"hair-\d+", ident) or not spec.get("presets")
                or not all(re.fullmatch(r"hair/[A-Za-z0-9]+/(?:none|[\da-f]{40}\.transferablegroup)", p)
                           for p in spec["presets"])):
            print(f"SKIP stock {ident}: invalid stock-only rights review or manifest", flush=True)
            continue
        try:
            permission = safe_path(review.parent / audit["permission_file"], within=review.parent)
            if evidence(permission, review.parent)["sha256"] != audit["permission_sha256"]:
                raise PermissionError("pixiv permission document hash mismatch")
        except (OSError, KeyError, TypeError) as exc:
            print(f"SKIP stock {ident}: missing verifiable pixiv permission document: {exc}", flush=True)
            continue
        file = root / (ident + ".vrm")  # never follow the manifest's original output path
        group = hashlib.sha256(json.dumps(sorted(spec["presets"])).encode()).hexdigest()[:24]
        attrs = [credit(ident + " (stock presets)", "pixiv Inc.", "https://vroid.com/en/studio/guidelines",
                        VROID_LICENSE, CHANGE + " Reviewed by " + str(audit["reviewer"]) + ": " + str(audit["basis"]))]
        yield file, audit["sha256"], group, VROID_LICENSE, attrs, [manifest, review, permission]


def avatar_queue(root):
    root = safe_path(root)
    projects, avatars, registry = [safe_path(root / n, within=root) for n in ("projects.json", "avatars.json", "registry.jsonl")]
    by_project = {str(_value(p, "id", "project_id", "slug")): p for p in _entries(_open_json(projects, root), "projects")}
    avatar_entries = _entries(_open_json(avatars, root), "avatars") if avatars.is_file() else []
    by_avatar = {(str(a.get("project_id", "")), str(_value(a, "id", "avatar_id", "token_id"))): a for a in avatar_entries}
    indexes = {}
    with registry.open(encoding="utf-8-sig") as stream:
        for line in stream:
            try:
                r = json.loads(line)
                pid = str(_value(r, "project_id", "collection_id", "project"))
                aid = str(_value(r, "avatar_id", "id", "token_id"))
                project = by_project[pid]
                docs = [projects, registry]
                avatar = by_avatar.get((pid, aid)) or by_avatar.get(("", aid))
                if avatar is None and project.get("avatar_data_file"):
                    index = safe_path(root / project["avatar_data_file"], within=root)
                    if index.is_file():
                        if index not in indexes:
                            indexes[index] = {str(_value(a, "id", "avatar_id", "token_id")): a
                                              for a in _entries(_open_json(index, root), "avatars")}
                        avatar = indexes[index].get(aid)
                        docs.append(index)
                elif avatar is not None:
                    docs.append(avatars)
                if avatar is None:
                    raise PermissionError("Registry record has no matching upstream avatar")
                if (project.get("is_public") is False or avatar.get("is_public") is False
                        or avatar.get("is_draft") is True or str(avatar.get("format", "VRM")).casefold() != "vrm"):
                    raise PermissionError("Registry entry is private, draft, or not a VRM")
                project_label = _license_value(project)
                unversioned = {"cc-by", "cc by"}
                version_evidence = False
                if str(project_label).strip().casefold() in unversioned:
                    claim = normalize_cc(_license_value(r))
                    if claim != "CC-BY-4.0":
                        raise PermissionError("Upstream CC-BY version still unverified")
                    license_doc = safe_path(root / r["license_evidence_file"], within=root)
                    if evidence(license_doc, root)["sha256"] != r["license_evidence_sha256"]:
                        raise PermissionError("Rights-holder license evidence hash mismatch")
                    spdx, version_evidence = claim, True
                    docs.append(license_doc)
                else:
                    spdx = normalize_cc(project_label)
                for metadata in (r, avatar):
                    label = _license_value(metadata)
                    if label is not None and not (version_evidence and str(label).strip().casefold() in unversioned):
                        if normalize_cc(label) != spdx:
                            raise PermissionError("Conflicting artist/collection license")
                title = _value(avatar, "name", "title") or aid
                creator = _value(avatar, "creator", "author", "artist") or _value(project, "creator", "author", "artist", "created_by", "creator_id")
                if isinstance(creator, dict):
                    creator = _value(creator, "name", "display_name", "username")
                url = _value(avatar, "model_file_url", "source_url", "url")
                if not creator or not url or (r.get("source_url") and r["source_url"] != url):
                    raise PermissionError("Missing or conflicting upstream source/artist")
                path = safe_path(root / _value(r, "file", "local_path", "path"), within=root / "vrms")
                attrs = [credit(title, creator, url, spdx, CHANGE)]
                yield path, r["sha256"], f"{pid}:{aid}", spdx, attrs, docs
            except (PermissionError, KeyError, ValueError, TypeError, OSError) as exc:
                print(f"SKIP avatar registry entry: {exc}", flush=True)


def convert_queue(queue, root, out, source, limit=0):
    count = 0
    doc_cache = {}
    for path, digest, group, spdx, attrs, docs in queue:
        if limit and count >= limit:
            break
        try:
            path = safe_path(path, within=root)
            if path.suffix.casefold() != ".vrm":
                raise ValueError("Registry asset is not .vrm")
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise PermissionError("Registry/review SHA-256 does not match VRM")
            doc, blob = glb(payload)
            _embedded_license(doc, spdx)
            rel = path.relative_to(root).as_posix()
            inputs = [dict(path=rel, sha256=digest, role="asset")]
            for p in docs:
                if p not in doc_cache:
                    doc_cache[p] = evidence(p, p.parent, "license")
                inputs.append(doc_cache[p])
            samples = list(vrm_samples(doc, blob))
        except (ValueError, PermissionError, OSError, KeyError, TypeError, IndexError, struct.error) as exc:
            print(f"SKIP {path.name}: {exc}", flush=True)
            continue
        for variant, sample in samples:
            name = f"{source[:2]}-{digest[:20]}-{variant}.npz"
            print(publish_sample(out, name, sample, source=source, group=group, variant=variant,
                                 license_spdx=spdx, inputs=inputs, attribution=attrs), flush=True)
        count += 1
    return count


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=PATHS.cleanroom_root)
    ap.add_argument("--output", type=Path, default=PATHS.cleanroom_processed)
    ap.add_argument("--source", choices=("stock", "avatars", "both"), default="both")
    ap.add_argument("--stock-review", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="Successful avatar conversions per source (0: all)")
    args = ap.parse_args()
    if args.limit < 0:
        ap.error("--limit cannot be negative")
    root, out = safe_path(args.root), safe_path(args.output)
    count = 0
    if args.source in {"both", "stock"}:
        stock = safe_path(root / SOURCE_NAMES[2] / "vroid-synth-presets", within=root)
        if args.stock_review is None:
            print("SKIP stock: --stock-review is required")
        else:
            count += convert_queue(stock_queue(stock, args.stock_review), stock, out, SOURCE_NAMES[2], args.limit)
    if args.source in {"both", "avatars"}:
        avatars = safe_path(root / SOURCE_NAMES[3], within=root)
        if not safe_path(avatars / "registry.jsonl", within=avatars).is_file():
            print("SKIP avatars: registry.jsonl not found")
        else:
            count += convert_queue(avatar_queue(avatars), avatars, out, SOURCE_NAMES[3], args.limit)
    if not count:
        raise SystemExit("No licensed, geometrically valid VRMs converted")


if __name__ == "__main__":
    main()
