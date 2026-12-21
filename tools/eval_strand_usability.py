"""Clean-room HairBench-3D-style strand asset usability evaluator for AnyHair.

Measures geometry-level production usability metrics on generated Blender Hair Curves:
- Head/body penetration ratio (% of non-root strand points strictly inside optional head mesh)
- Root-to-scalp attachment distance (median & p90 mm) and valid-root ratio (%)
- Gather-prefix U-turn rate (>=120 deg / >=130 deg)
- Closed distal hairpin return count and long scalp-cap circle count
- Hair mesh surface coverage (@5 mm / @10 mm) and local neighbor tangent disorder (med / p90 deg)

Usage:
    blender --background --factory-startup --python tools/eval_strand_usability.py -- \
        --hair path/to/hair.glb [--head path/to/head.glb] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
from any_hair.core.groom_setup import run_groom_pipeline  # noqa: E402
from any_hair.core.presets import GroomConfig  # noqa: E402


def _import_joined_mesh(filepath: str, name: str) -> bpy.types.Object:
    before = set(bpy.data.objects)
    ext = pathlib.Path(filepath).suffix.lower()
    if ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=filepath)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=filepath)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=filepath)
    else:
        raise ValueError(f"Unsupported mesh format: {filepath}")
    meshes = [o for o in (set(bpy.data.objects) - before) if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in {filepath}")
    if len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for m in meshes:
            m.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
        obj = meshes[0]
    else:
        obj = meshes[0]
    obj.name = name
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def _head_bvh_and_signed_inside(head_obj: bpy.types.Object, query_pts: np.ndarray, tol: float = 0.0005) -> float:
    """Return % of query_pts strictly inside head_obj beyond tol (meters)."""
    if head_obj is None or len(query_pts) == 0:
        return 0.0
    bm = bmesh.new()
    bm.from_mesh(head_obj.data)
    bm.transform(head_obj.matrix_world)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bvh = BVHTree.FromBMesh(bm)
    bm.free()

    inside = 0
    for p in query_pts:
        v = Vector(p.tolist())
        loc, normal, _, dist = bvh.find_nearest(v)
        if loc is None or dist <= tol:
            continue
        # Signed interior test: vector from nearest surface point to query opposes outward normal
        if (v - loc).dot(normal) < -tol:
            inside += 1
    return 100.0 * inside / max(1, len(query_pts))


def evaluate_groom_usability(
    hair_obj: bpy.types.Object,
    curves_obj: bpy.types.Object,
    head_obj: bpy.types.Object | None = None,
    scalp_obj: bpy.types.Object | None = None,
) -> dict:
    cd = curves_obj.data
    n_pts = len(cd.points)
    n_curves = len(cd.curves)
    pts = np.empty(n_pts * 3, dtype=np.float32)
    cd.points.foreach_get("position", pts)
    pts = pts.reshape(n_pts, 3)

    mw = np.array(curves_obj.matrix_world, dtype=np.float32)
    pts_w = pts @ mw[:3, :3].T + mw[:3, 3]

    updo = np.full(n_curves, -1, dtype=np.int32)
    if "updo_region" in cd.attributes and cd.attributes["updo_region"].domain == "CURVE":
        cd.attributes["updo_region"].data.foreach_get("value", updo)
    gather = np.zeros(n_curves, dtype=np.int32)
    if "scalp_gather_end" in cd.attributes and cd.attributes["scalp_gather_end"].domain == "CURVE":
        cd.attributes["scalp_gather_end"].data.foreach_get("value", gather)
    braid = np.full(n_curves, -1, dtype=np.int32)
    if "braid_bundle" in cd.attributes and cd.attributes["braid_bundle"].domain == "CURVE":
        cd.attributes["braid_bundle"].data.foreach_get("value", braid)

    skull_r = float(curves_obj.get("groom_head_radius", 0.095))
    roots = []
    mids = []
    tans = []
    non_root_samples = []
    prefix_120 = 0
    prefix_130 = 0
    scalp_long_circles = 0
    closed_distal_returns = 0

    for ci, c in enumerate(cd.curves):
        s0, cnt = c.first_point_index, c.points_length
        if cnt < 4:
            continue
        seg = pts_w[s0 : s0 + cnt]
        roots.append(seg[0])
        if ci % max(1, n_curves // 4000) == 0:
            non_root_samples.append(seg[2:])
        d = seg[1:] - seg[:-1]
        lens = np.linalg.norm(d, axis=1)
        arc = float(np.sum(lens))
        if arc < 1e-4:
            continue
        valid = lens > 1e-6
        dirs = d[valid] / lens[valid, None]
        if len(dirs) < 2:
            continue
        angs = np.degrees(np.arccos(np.clip(np.sum(dirs[:-1] * dirs[1:], axis=1), -1.0, 1.0)))
        tot = float(np.sum(angs))
        chord = float(np.linalg.norm(seg[-1] - seg[0]))
        chord_ratio = chord / arc
        ge = int(min(max(gather[ci], 2), len(dirs) - 1))
        pref = float(np.sum(angs[: min(ge + 2, len(angs))]))
        if pref >= 120.0:
            prefix_120 += 1
        if pref >= 130.0:
            prefix_130 += 1
        # Long strong scalp-cap circle (ABI 101: CAP=0, COIL=1, PLAIT=2; exclude real bun COIL=1)
        if updo[ci] == 0 and arc > 3.5 * skull_r and tot >= 220.0 and chord_ratio < 0.45:
            scalp_long_circles += 1
        # Closed distal hairpin return: significant excursion followed by return to near-start
        if updo[ci] != 1 and arc > 1.8 * skull_r and chord_ratio < 0.25 and tot >= 180.0:
            excursion = float(np.max(np.linalg.norm(seg - seg[0], axis=1)))
            if excursion > 0.35 * arc and chord < 0.45 * excursion:
                closed_distal_returns += 1

        im = cnt // 2
        t = seg[min(cnt - 1, im + 1)] - seg[max(0, im - 1)]
        nrm = float(np.linalg.norm(t))
        if nrm > 1e-6:
            mids.append(seg[im])
            tans.append(t / nrm)

    roots_arr = np.asarray(roots, dtype=np.float32)
    mids_arr = np.asarray(mids, dtype=np.float32)
    tans_arr = np.asarray(tans, dtype=np.float32)

    # Neighbor tangent disorder (8 mm radius)
    kd_mid = KDTree(len(mids_arr))
    for i, p in enumerate(mids_arr):
        kd_mid.insert(Vector(p.tolist()), i)
    kd_mid.balance()
    angles = []
    for i in range(0, len(mids_arr), max(1, len(mids_arr) // 1200)):
        p = Vector(mids_arr[i].tolist())
        ti = tans_arr[i]
        for _, j, dist in kd_mid.find_range(p, 0.008):
            if j == i or dist < 1e-5:
                continue
            angles.append(math.degrees(math.acos(float(np.clip(np.dot(ti, tans_arr[j]), -1.0, 1.0)))))
    angles.sort()
    ang_med = angles[len(angles) // 2] if angles else -1.0
    ang_p90 = angles[int(len(angles) * 0.9)] if angles else -1.0

    # Hair surface coverage (@5mm / @10mm)
    sub_pts = pts_w[:: max(1, n_pts // 100000)]
    kd_pts = KDTree(len(sub_pts))
    for i, p in enumerate(sub_pts):
        kd_pts.insert(Vector(p.tolist()), i)
    kd_pts.balance()
    hmw = hair_obj.matrix_world
    polys = hair_obj.data.polygons
    dists_mm = []
    for i in range(0, len(polys), max(1, len(polys) // 3000)):
        _, _, d = kd_pts.find(hmw @ polys[i].center)
        dists_mm.append(d * 1000.0)
    dists_mm.sort()
    cov5 = 100.0 * sum(d <= 5.0 for d in dists_mm) / max(1, len(dists_mm))
    cov10 = 100.0 * sum(d <= 10.0 for d in dists_mm) / max(1, len(dists_mm))

    # Root-to-scalp distance & valid-root ratio (within 2.0 mm of bound scalp/head)
    bind_target = scalp_obj if scalp_obj is not None else head_obj
    root_med_mm, root_p90_mm, valid_root_pct = 0.0, 0.0, 100.0
    if bind_target is not None and len(roots_arr) > 0:
        bm = bmesh.new()
        bm.from_mesh(bind_target.data)
        bm.transform(bind_target.matrix_world)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        sbvh = BVHTree.FromBMesh(bm)
        bm.free()
        rd = []
        for p in roots_arr[:: max(1, len(roots_arr) // 3000)]:
            loc, _, _, d = sbvh.find_nearest(Vector(p.tolist()))
            rd.append(d * 1000.0 if loc is not None else 999.0)
        rd.sort()
        root_med_mm = rd[len(rd) // 2]
        root_p90_mm = rd[int(len(rd) * 0.9)]
        valid_root_pct = 100.0 * sum(x <= 2.0 for x in rd) / max(1, len(rd))

    # Head penetration ratio
    pen_pct = 0.0
    if head_obj is not None and non_root_samples:
        sample_pts = np.concatenate(non_root_samples, axis=0)
        pen_pct = _head_bvh_and_signed_inside(head_obj, sample_pts)

    return {
        "curves": n_curves,
        "braid_curves": int(np.sum(braid >= 0)),
        "cov5_pct": round(cov5, 2),
        "cov10_pct": round(cov10, 2),
        "ang_med_deg": round(ang_med, 2),
        "ang_p90_deg": round(ang_p90, 2),
        "gather_prefix_uturn_120_count": prefix_120,
        "gather_prefix_uturn_120_pct": round(100.0 * prefix_120 / max(1, n_curves), 2),
        "gather_prefix_uturn_130_count": prefix_130,
        "scalp_long_circle_count": scalp_long_circles,
        "closed_distal_return_count": closed_distal_returns,
        "root_to_scalp_med_mm": round(root_med_mm, 3),
        "root_to_scalp_p90_mm": round(root_p90_mm, 3),
        "valid_root_2mm_pct": round(valid_root_pct, 2),
        "head_penetration_pct": round(pen_pct, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hair", required=True)
    ap.add_argument("--head", default=None)
    ap.add_argument("--out", default=None)
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    hair_obj = _import_joined_mesh(args.hair, "SourceHair")
    head_obj = _import_joined_mesh(args.head, "HeadCollider") if args.head else None

    t0 = time.perf_counter()
    res = run_groom_pipeline(bpy.context, hair_obj, head_obj, GroomConfig())
    dt = time.perf_counter() - t0
    groom_obj = bpy.data.objects[res.groom_object_name]
    scalp_obj = bpy.data.objects.get(res.scalp_object_name)

    metrics = evaluate_groom_usability(hair_obj, groom_obj, head_obj=head_obj, scalp_obj=scalp_obj)
    metrics["solve_sec"] = round(dt, 2)
    metrics["hair"] = args.hair
    if args.head:
        metrics["head"] = args.head
    text = json.dumps(metrics, indent=2)
    print(text, flush=True)
    if args.out:
        pathlib.Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
