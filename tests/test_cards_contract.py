"""Cards ABI v1 and native geometry tests.

Run ``python -B tests/test_cards_contract.py``. The real GLB tests use Blender's
headless glTF importer, including Draco for the bundled 5M asset. Set BLENDER_EXE,
AH_CARDS_EX04_GLB or AH_CARDS_5M_GLB to replace the default paths. Optionally
set AH_ABI101_REFERENCE_DLL to a pre-cards build for byte-for-byte regression.
"""
import ctypes as C
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'addon'))
from any_hair.core import native_bridge as abi

BUDGETS = (5000, 15000, 35000)
RAW_COVERAGE_MIN = {5000: .20, 15000: .40, 35000: .50}


def resolve_fixture(env, external, sample):
    if env in os.environ:
        return Path(os.environ[env])
    path = Path(external)
    return path if path.is_file() else ROOT / 'web' / 'public' / 'samples' / sample


EX04_GLB = resolve_fixture('AH_CARDS_EX04_GLB', 'D:/Staging/mesh-to-groom/TestSet-12/work/ex04/model.glb', 'p2_ex04.glb')
EX07_5M_GLB = resolve_fixture('AH_CARDS_5M_GLB', 'D:/Staging/mesh-to-groom/tripo-h35-eval/signature_5m/ex07/model_5m.glb',
                              'h35_ex07.glb')
FIXTURES = {
    'ex04': (EX04_GLB, (40000, 70000)),
    'ex07_5m': (EX07_5M_GLB, (4500000, 5500000)),
}


def mesh_input(points, triangles, colored=False):
    points = np.ascontiguousarray(points, dtype=np.float32)
    triangles = np.ascontiguousarray(triangles, dtype=np.int32)
    mesh = abi.MtgInputMesh(C.sizeof(abi.MtgInputMesh), abi.MTG_ABI_VERSION, len(points), len(triangles),
                           points.ctypes.data_as(abi.PF), triangles.ctypes.data_as(abi.PI))
    mesh._arrays = (points, triangles)
    if colored:
        colors = np.ones((len(points), 4), np.float32)
        colors[:, 0] = .48 + 3 * points[:, 1]
        colors[:, 1] = .23 + 1.6 * points[:, 2]
        colors[:, 2] = .18
        mesh.colors_rgba = colors.ctypes.data_as(abi.PF)
        mesh.color_domain = 1
        mesh._arrays += (colors,)
    return mesh


def dome(radii, center, bottom, *, rings, sides, lining=False, groove=False):
    """Outward-wound dome, optionally sealed by its reversed lower lining."""
    phi = (2 * np.pi / sides) * np.arange(sides)
    theta = np.linspace(0, 1, rings + 1)[1:, None] * np.asarray(bottom)
    x = radii[0] * np.sin(theta) * np.cos(phi) + center[0]
    y = radii[1] * np.sin(theta) * np.sin(phi) + center[1]
    z = np.broadcast_to(radii[2] * np.cos(theta) + center[2], x.shape).copy()
    if groove:
        z -= .005 * np.exp(-((y - .004 - .10*x) / .005)**2)
        z += .002 * np.sin(15*phi)[None, :] * np.sin(theta)**2
    points = [(center[0], center[1], center[2] + radii[2] - (.00264 if groove else 0))]
    points.extend(zip(x.ravel(), y.ravel(), z.ravel()))
    triangles = []
    for k in range(sides):
        triangles.append((0, 1+k, 1+(k+1) % sides))
    for row in range(1, rings):
        for k in range(sides):
            a = 1 + (row-1)*sides + k
            b = a + sides
            d = 1 + (row-1)*sides + (k+1) % sides
            c = d + sides
            triangles.extend(((a, b, c), (a, c, d)))
    if np.asarray(bottom).ndim == 0 and bottom >= np.pi - 1e-6:
        # Replace the final ring's coincident vertices with the single pole.
        last = 1+(rings-1)*sides
        triangles = [tuple(min(i,last) for i in t) for t in triangles]
        triangles = [t for t in triangles if len(set(t)) == 3]
        points = points[:last+1]
    if lining:
        count = len(points)
        # Contract about the same origin, so the sealed lining does not
        # project beyond the analytical undercut used by the clearance test.
        cx, cy, cz = center
        points.extend((cx + .87*(a-cx), cy + .87*(b-cy), cz + .87*(c-cz)) for a,b,c in points[:count])
        triangles.extend((c+count,b+count,a+count) for a,b,c in triangles[:])
        for k in range(sides):
            a, b = count-sides+k, count-sides+(k+1) % sides
            triangles.extend(((b, a, a+count), (b, a+count, b+count)))
    return np.asarray(points), np.asarray(triangles)


def synthetic():
    phi = np.linspace(0, 2*np.pi, 120, endpoint=False)
    # One temple ends high above the ear. The posterior apron is longer.
    bottom = 1.59 - .45 * np.exp(-((phi-1.05)/.28)**2) + .14*np.maximum(-np.cos(phi), 0.)
    center = np.array([0., 0., .151])
    head_radii = np.array([.086, .075, .101])
    outer, outer_ids = dome((.113,.101,.135), center, bottom, rings=28, sides=120, lining=True, groove=True)
    head, head_ids = dome(head_radii, center, np.pi, rings=27, sides=86)
    return mesh_input(outer, outer_ids, True), mesh_input(head, head_ids), center, head_radii


def solve_options(head=None, *, threads=8, strands=3200, front=0):
    return abi.MtgSolveConfig(
        struct_size=C.sizeof(abi.MtgSolveConfig), abi_version=abi.MTG_ABI_VERSION,
        front_axis=front, seed=519201, strand_count=strands, points_per_curve=32, thread_count=threads,
        meters_per_world_unit=1., root_radius_mm=.108, tip_radius_mm=.028, volume_loft=1.,
        scalp_inset_ratio=.022, head_clearance_mm=1.5, depth_step_mm=2.5,
        fallback_color_linear_rgb=(abi.F32*3)(.0033, .0024, .0027), head_mesh=C.pointer(head) if head is not None else None,
    )


def dot(a, b):
    return np.sum(a*b, axis=-1)


def normalized(vec):
    return vec / np.linalg.norm(vec, axis=-1)[..., None]


def angle(a, b):
    return np.degrees(np.arccos(np.clip(dot(a, b), -1, 1)))


def verify_atlas(test, result, width, height):
    planes = result['atlas_planes']
    test.assertEqual(set(planes), {1, 2, 3})
    px, nm, dt = (planes[k]['pixels'] for k in (1, 2, 3))
    for k in (1, 2, 3):
        p = planes[k]
        test.assertEqual((p['width'], p['height'], p['byte_stride'], p['row_order'], p['format']),
                         (width, height, 4*width, 0, 1))
        test.assertEqual((p['pixels'].shape, p['pixels'].dtype), ((height, width, 4), np.dtype('uint8')))
    test.assertTrue((nm[..., 3] == 255).all())
    normal_length = np.linalg.norm(2*nm[..., :3].astype(np.float32)/255 - 1, axis=-1)
    test.assertLess(np.max(np.abs(normal_length - 1)), .009)
    test.assertGreater(np.std(nm[..., 0]), 4)
    test.assertTrue(np.all(np.diff(dt[:, width//2, 1].astype(int)) >= 0))
    test.assertGreater(len(np.unique(dt[..., 0])), 100)
    test.assertGreater(np.std(dt[..., 2]), 12)
    test.assertGreater(np.std(dt[..., 3]), 6)
    alpha = px[...,3]
    gx, gy = max(4, width//128), max(4, height//128)
    test.assertFalse(np.any(alpha[:gy]))
    test.assertFalse(np.any(alpha[-gy:]))
    test.assertGreater(int(px[:gy, :, :3].min()), 0, 'No dark RGB in top/bottom gutters')
    fractions = []
    for i in range(abi.AH_CARD_TILE_COUNT_V1):
        left, right = i*width//6, (i+1)*width//6
        tile = alpha[gy:-gy, left+gx:right-gx]
        test.assertFalse(np.any(alpha[:, left:left+gx]))
        test.assertFalse(np.any(alpha[:, right-gx:right]))
        test.assertGreater(int(px[:, left:left+gx, :3].min()), 0)
        test.assertGreater(np.mean((tile > 0) & (tile < 255)), .05)
        test.assertGreater(np.mean(tile > 128), .09)
        test.assertLess(np.mean(tile > 128), .91)
        test.assertLess(tile[:max(1,len(tile)//64)].mean(), .45 * tile[len(tile)//3:len(tile)//2].mean())
        test.assertLess(tile[-max(1,len(tile)//64):].mean(), .30 * tile[len(tile)//3:len(tile)//2].mean())
        fractions.append(round(float(np.mean(tile > 128))*100, 2))
    test.assertGreater(fractions[0], fractions[-1] + 18.)
    return fractions


def verify_geometry(test, result, budget, columns, width, height):
    pos, normal, tangent, uv, color, ids, ranges = (result[k] for k in
        ('vertices','normals','tangents','uvs','colors','indices','card_ranges'))
    for arr in (pos, normal, tangent, uv, color):
        test.assertTrue(np.isfinite(arr).all())
    test.assertEqual(ids.dtype, np.dtype('uint32'))
    test.assertGreaterEqual(len(ids), int(.85*budget))
    test.assertLessEqual(len(ids), budget)
    test.assertEqual(result['metadata']['flags'], 0)
    test.assertGreater(result['metadata']['groom_mm_world'], 0.)
    test.assertLess(int(np.max(ids)), len(pos))
    for vector in (normal, tangent[:, :3]):
        np.testing.assert_allclose(np.linalg.norm(vector, axis=1), 1., atol=2e-6, rtol=0.)
    test.assertTrue(np.all(np.abs(tangent[:,3]) == 1.))
    test.assertLess(np.max(np.abs(dot(normal, tangent[:,:3]))), 2e-6)
    test.assertTrue(np.all((color >= 0) & (color <= 1)))
    test.assertTrue(np.all(color[:, 3] == 1.))
    field = ranges['layer']
    test.assertIn(set(field), ({0, 1, 2}, {0, 1, 2, 3}))
    test.assertTrue(np.all(ranges['tile_id']//2 == np.where(field == 3, 0, field)))
    test.assertTrue(np.all(ranges['flags'][field == 3] & 1), 'Every lining strip is marked as undercoat')
    tri = pos[ids].astype(np.float64)
    uvt = uv[ids].astype(np.float64)
    a, b = tri[:,1] - tri[:,0], tri[:,2] - tri[:,0]
    geometric_normal = np.cross(a,b)
    area = np.linalg.norm(geometric_normal, axis=1)
    test.assertTrue(np.all(area > 0.))
    face_n = geometric_normal / area[:, None]
    test.assertGreater(np.min(dot(normal[ids], face_n[:,None,:])), 0.)
    test.assertGreater(np.min(dot(face_n[::2], face_n[1::2])), .175, 'No inverted quad diagonals')
    u, v = uvt[:,1] - uvt[:,0], uvt[:,2] - uvt[:,0]
    test.assertGreater(np.min(u[:,0]*v[:,1]-u[:,1]*v[:,0]), 0.)
    along = normalized(b*u[:,0,None] - a*v[:,0,None])
    bitangent = np.cross(normal, tangent[:,:3])*tangent[:,3,None]
    test.assertGreater(np.min(dot(bitangent[ids], along[:,None,:])), 0., 'tangent.w must agree with +V on every face')
    bank_angle, fold = [], []
    next_v = next_i = 0
    gx, gy = max(4, width//128), max(4, height//128)
    for first_v, count_v, first_i, count_i, guide, tile, layer, flags in ranges.tolist():
        test.assertEqual((first_v, first_i), (next_v, next_i))
        test.assertEqual(count_v % columns, 0)
        test.assertEqual(count_i, (count_v//columns-1)*(columns-1)*6)
        by_card = ids[first_i//3:(first_i+count_i)//3]
        test.assertEqual((int(by_card.min()), int(by_card.max())), (first_v, first_v+count_v-1))
        test.assertLess(guide, 2**31)
        sl = slice(first_v, first_v+count_v)
        grid = uv[sl].reshape(-1,columns,2)
        min_u, max_u = (tile*width//6+gx+.5)/width, ((tile+1)*width//6-gx-.5)/width
        min_v, max_v = (gy+.5)/height, (height-gy-.5)/height
        test.assertTrue(np.all(grid[...,0] >= min_u - 2e-7))
        test.assertTrue(np.all(grid[...,0] <= max_u + 2e-7))
        test.assertTrue(np.all(grid[...,1] >= min_v - 2e-7))
        test.assertTrue(np.all(grid[...,1] <= max_v + 2e-7))
        if layer == 3:
            test.assertGreater(grid[0,0,1], min_v + .08)
            test.assertLess(grid[-1,0,1], max_v - .08)
        elif layer == 2 or (flags & 8 and not flags & 16):
            np.testing.assert_allclose(grid[:,0,0], min_u, atol=2e-7, rtol=0.)
            np.testing.assert_allclose(grid[:,-1,0], max_u, atol=2e-7, rtol=0.)
            np.testing.assert_allclose(grid[[0,-1],0,1], [min_v, max_v], atol=2e-7, rtol=0.)
        test.assertTrue(np.all(np.diff(grid[...,0], axis=1) > 0))
        test.assertTrue(np.all(np.diff(grid[...,1], axis=0) > 0))
        test.assertFalse(np.any(np.diff(grid[...,1], axis=1)))
        n = normal[sl].reshape(-1, columns, 3)
        t = tangent[sl,:3].reshape(-1, columns, 3)
        bank_angle.extend((angle(n[:-1], n[1:]).ravel(), angle(t[:-1], t[1:]).ravel()))
        coords = pos[sl].reshape(-1, columns, 3)
        sides = coords[:,-1]-coords[:,0]
        test.assertGreater(np.min(dot(normalized(sides[:-1]), normalized(sides[1:]))), 0.)
        if columns > 2:
            edge_0, edge_1 = normalized(coords[:,1]-coords[:,0]), normalized(coords[:,-1]-coords[:,-2])
            fold.append(angle(edge_0, edge_1))
        next_v += count_v
        next_i += count_i
    test.assertEqual((next_v, next_i), (len(pos), 3*len(ids)))
    angles = np.concatenate(bank_angle)
    test.assertLess(float(angles.max()), 90.)
    med_fold = float(np.median(np.concatenate(fold))) if fold else 0.
    if columns > 2:
        test.assertGreater(med_fold, 12., 'Flat geometry must never masquerade as an arch or V-fold')
    return dict(cards=len(ranges), triangles=len(ids), cards_by_layer=np.bincount(field, minlength=4).tolist(),
                triangles_by_layer=[int(sum(ranges['index_count'][field == i])//3) for i in range(4)],
                frame_p95_deg=round(float(np.percentile(angles,95)),2), frame_max_deg=round(float(angles.max()),2),
                median_fold_deg=round(med_fold,2), min_area_world=round(float(area.min()/2),12),
                undercoat_cards=int(np.count_nonzero(ranges['flags'] & 1)),
                plume_cards=int(np.count_nonzero(ranges['flags'] & 16)))


def samples(result):
    pos = result['vertices']
    tri = pos[result['indices']]
    return np.concatenate((pos, tri.mean(axis=1), ((tri + np.roll(tri, 1, axis=1))*.5).reshape(-1,3)))


def digest_cards(result):
    payload = hashlib.sha256()
    for key in ('vertices', 'normals', 'tangents', 'uvs', 'colors', 'indices', 'card_ranges'):
        payload.update(result[key].tobytes())
    for _, plane in sorted(result['atlas_planes'].items()):
        payload.update(plane['pixels'].tobytes())
    payload.update(repr(result['metadata']).encode())
    return payload.hexdigest()



def groom_fingerprint(source, config, library_path=None):
    lib = abi.load_library(library_path)
    out = abi.MtgOutputGroom(C.sizeof(abi.MtgOutputGroom), abi.MTG_ABI_VERSION)
    digest = hashlib.sha256()
    try:
        code = lib.mtg_solve_groom(C.byref(source), C.byref(config), C.byref(out))
        if code:
            raise RuntimeError(f'ABI 101 solve returned {code}: {lib.mtg_last_error()!r}')
        for group, size, widths in (
            (out.curves, out.curve_count, dict(root_uv=2, root_barycentric=3)),
            (out.points, out.point_count, dict(positions_xyz=3, source_color_rgba=4, clump_offset_xyz=3,
                                              ribbon_spread_xyz=3, ribbon_normal_xyz=3, surf_normal_xyz=3)),
        ):
            for key, type_ in group._fields_:
                ptr = getattr(group, key)
                digest.update(key.encode())
                if ptr:
                    count = (size + (key == 'offsets')) * widths.get(key, 1)
                    digest.update(C.string_at(ptr, count * C.sizeof(type_._type_)))
        xyz = abi._view(out.scalp.positions_xyz, out.scalp.vertex_count, 3).copy()
        ids = abi._view(out.scalp.triangle_indices, out.scalp.triangle_count, 3).copy()
        digest.update(xyz.tobytes())
        digest.update(ids.tobytes())
        digest.update(abi._view(out.scalp.vertex_uv, out.scalp.vertex_count, 2).tobytes())
        digest.update(bytes(out.frame))
        stats = {key: getattr(out.stats,key) for key, _ in out.stats._fields_ if not key.endswith('_ms')}
        digest.update(json.dumps(stats, sort_keys=True).encode())
        extra = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
        digest.update(json.dumps({k:v for k,v in extra.items() if not k.endswith('_ms')}, sort_keys=True).encode())
        return digest.hexdigest(), xyz, ids, out.stats.guide_curve_count
    finally:
        lib.mtg_free_groom(C.byref(out))


def crown_ray_coverage(vertices, triangles, center, radii, front_axis):
    """Count occluded probes on the upper scalp from the three review cameras."""
    from mathutils.bvhtree import BVHTree

    bvh = BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)
    front = np.asarray({1: (1., 0., 0.), 2: (-1., 0., 0.), 3: (0., 1., 0.), 4: (0., -1., 0.)}[int(front_axis)])
    up = np.array([0., 0., 1.])
    grid = np.linspace(-.71, .71, 25)
    probes = np.array([(x, y, np.sqrt(1. - x*x - y*y))
                       for x in grid for y in grid if x*x + y*y <= .71**2])
    height = max(radii) * 3.
    coverage = []
    for direction in (up, up + .88*front, up - .88*front):
        direction = direction / np.linalg.norm(direction)
        visible = probes[(probes / radii) @ direction > 0.]
        targets = center + visible * radii
        hits = sum(bvh.ray_cast(p + height*direction, -direction, height)[0] is not None for p in targets)
        coverage.append(hits / len(targets))
    return coverage


def fixture_geometry_metrics(test, result, scalp, scalp_bvh, surface_samples, budget):
    from mathutils.bvhtree import BVHTree

    xyz, ids = result['vertices'], result['indices']
    card_bvh = BVHTree.FromPolygons(xyz.tolist(), ids.tolist(), all_triangles=True)
    intersections = len(card_bvh.overlap(scalp_bvh))
    test.assertEqual(intersections, 0, 'Independent mesh-triangle check against the ABI 101 scalp')
    measured = samples(result)
    distances = np.array([scalp_bvh.find_nearest(p)[3] for p in measured])
    mm = result['metadata']['groom_mm_world']
    coverage = np.mean([card_bvh.find_nearest(p, 5.*mm)[0] is not None for p in surface_samples])
    test.assertGreater(coverage, RAW_COVERAGE_MIN[budget], 'Raw input area within 5 groom mm of cards')
    # The central crown is solid in both source fixtures. Check a projected
    # grid independent of the solver's scalp chart and its coverage heuristics.
    roof = scalp[scalp[:,2] >= .60 * scalp[:,2].max() + .40 * scalp[:,2].min()]
    low, high = roof.min(axis=0), roof.max(axis=0)
    origin, extent = (low + high) / 2, (high - low) / 2
    disk = np.linspace(-.78, .78, 41)
    down = (0., 0., -1.)
    rays = [(origin[0] + u * extent[0], origin[1] + v * extent[1], high[2] + 140 * mm)
            for u in disk for v in disk if u*u + v*v < .78**2]
    hits = 0
    eligible = 0
    for p in rays:
        scalp_hit = scalp_bvh.ray_cast(p, down)[0]
        if scalp_hit is None or scalp_hit.z < low[2]:
            continue
        eligible += 1
        card_hit = card_bvh.ray_cast(p, down)[0]
        hits += card_hit is not None and card_hit.z > scalp_hit.z
    test.assertGreater(eligible, 500)
    return dict(scalp_intersections=intersections, min_scalp_distance_mm=round(float(distances.min()/mm),3),
                scalp_sample_count=len(measured), raw_surface_within_5mm_pct=round(float(coverage)*100.,2),
                crown_ray_coverage_pct=round(hits/eligible * 100, 2))


def run_fixture(test, name):
    import bpy
    from mathutils.bvhtree import BVHTree

    path, limits = FIXTURES[name]
    test.assertTrue(path.is_file(), f'Missing {name} GLB fixture: {path}')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    test.assertEqual(len(meshes), 1)
    source = abi.MeshSnapshot(bpy.context.evaluated_depsgraph_get(), meshes[0])
    test.assertTrue(limits[0] <= source.data.triangle_count <= limits[1], source.data.triangle_count)
    config = solve_options()
    reference = os.environ.get('AH_ABI101_REFERENCE_DLL')
    digest, scalp, scalp_ids, guide_count = groom_fingerprint(source.data, config)
    if reference:
        saved, *_ = groom_fingerprint(source.data, config, Path(reference).resolve())
        test.assertEqual(digest, saved, f'ABI 101 before/after buffer fingerprint for {name}')
    print('ABI101', name, source.data.triangle_count, digest, f'reference_match={bool(reference)}', flush=True)
    scalp_bvh = BVHTree.FromPolygons(scalp.tolist(), scalp_ids.tolist(), all_triangles=True)
    points = abi._view(source.data.positions_xyz, source.data.vertex_count, 3)
    indices = abi._view(source.data.triangle_indices, source.data.triangle_count, 3)
    # Deterministic area-weighted approximation from a stratified face sample.
    subset = indices[np.linspace(0, len(indices)-1, min(60000,len(indices)), dtype=np.intp)]
    triangles = points[subset]
    areas = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]), axis=1)
    cdf = np.cumsum(areas, dtype=np.float64)
    selected = np.searchsorted(cdf, (np.arange(2400)+.5)*cdf[-1]/2400)
    coverage_points = triangles[selected].mean(axis=1)
    for budget in BUDGETS:
        with test.subTest(fixture=name, budget=budget):
            card_config = abi.make_card_config(triangle_budget=budget, flags=abi.AH_CARD_ARCH | abi.AH_CARD_INCLUDE_UNDERCOAT_CAP)
            start = time.perf_counter()
            result = abi.solve_cards(source, config, card_config)
            elapsed = time.perf_counter() - start
            test.assertLess(int(result['card_ranges']['guide_curve_index'].max()), guide_count)
            stats = verify_geometry(test, result, budget, 4, 1024, 1024)
            stats.update(fixture_geometry_metrics(test, result, scalp, scalp_bvh, coverage_points, budget))
            stats['alpha_gt_half_pct'] = verify_atlas(test, result, 1024, 1024)
            stats['solve_seconds'] = round(elapsed, 3)
            stats['source_color_range'] = [round(float(f),4) for f in (result['colors'][:,:3].min(), result['colors'][:,:3].max())]
            test.assertGreater(np.ptp(result['colors'][:,:3]), .003, 'Source albedo must survive the conversion')
            if budget == 15000:
                four = solve_options(threads=4)
                repeat = abi.solve_cards(source, four, card_config)
                test.assertEqual(digest_cards(result), digest_cards(repeat), '4 vs 8 threads including atlas bytes')
                stats['deterministic_4_vs_8'] = True
                if reference:
                    previous = abi.solve_cards(source, config, card_config, library_path=Path(reference).resolve())
                    test.assertEqual(digest_cards(result), digest_cards(previous), 'Cards v1 before/after buffers and atlas')
                    stats['reference_match'] = True
            print('CARDS', name, budget, json.dumps(stats, sort_keys=True), flush=True)
    if name == 'ex04':
        realistic = abi.solve_cards_v2(source, config, abi.make_card_v2_config(
            style_mode=abi.AH_CARD_STYLE_REALISTIC_MH_STRIP,
            material_mode=abi.AH_CARD_MATERIAL_ALPHA_ATLAS,
            triangle_budget=32000, atlas_width=512, atlas_height=512, tile_count=16,
        ))
        motion = realistic['motion_rig']
        coverage = crown_ray_coverage(realistic['vertices'], realistic['indices'],
                                      motion['head_center'], motion['head_radii'], motion['front_axis'])
        test.assertEqual(coverage, [1., 1., 1.], 'Cards v2 crown must cover all three projected views')
        test.assertLessEqual(len(realistic['indices']), 32000)
        print('CARDS_V2_CROWN', name, coverage, flush=True)


def synthetic_clearance(test, cards, center, head_radii):
    probes = samples(cards)
    lower_bound = (np.linalg.norm((probes-center)/head_radii, axis=1) - 1)*min(head_radii)
    test.assertGreater(float(lower_bound.min()), .0015 - .0001)
    outer = (probes-center)/np.array([.113,.101,.135])
    phi = np.arctan2(outer[:,1], outer[:,0]) % (2*np.pi)
    theta = np.arctan2(np.linalg.norm(outer[:,:2], axis=1), outer[:,2])
    temple = np.abs(phi-1.05) < .16
    test.assertGreater(np.count_nonzero(temple), 10)
    raw_rim = 1.59 - .45*np.exp(-((phi[temple]-1.05)/.28)**2)
    test.assertLessEqual(float((theta[temple]-raw_rim).max()), .10, 'Keep the V048-style temple undercut open')
    ranges = cards['card_ranges']
    layer = np.repeat(ranges['layer'], ranges['vertex_count'])
    shell_gap = (np.linalg.norm((cards['vertices']-center)/np.array([.113,.101,.135]), axis=1) - 1)*101
    medians = [float(np.median(shell_gap[layer == i])) for i in range(3)]
    test.assertGreater(min(np.diff(medians)), .35, 'Layers must occupy distinct depth ranges')
    return dict(analytic_head_clearance_lower_bound_mm=round(1000*float(lower_bound.min()),3),
                head_sample_count=len(probes), median_layer_offsets_mm=[round(v,3) for v in medians])


def assert_structured_anime(test, result):
    ranges, quads, triangles, uv = (result[k] for k in ('card_ranges', 'quads', 'indices', 'quad_index_uv'))
    motion = result['motion_rig']
    test.assertIsNotNone(motion)
    guides, points, rows = (motion[k] for k in ('guides', 'points', 'rows'))
    test.assertTrue(np.all(ranges['structural_lock_id'] < result['metadata']['structural_lock_count']))
    test.assertLess(len(guides), len(ranges), 'Layered blades should reuse authoritative lanes')
    test.assertEqual(result['metadata']['solver'], 'native_stage02_anime_vroid_blades_v2')
    np.testing.assert_array_equal(rows['motion_group_id'], guides[rows['guide_id']]['motion_group_id'])
    np.testing.assert_array_equal(rows['first_vertex'], np.r_[0, np.cumsum(rows['vertex_count'])[:-1]])
    test.assertEqual(int(rows['vertex_count'].sum()), len(result['vertices']))
    for card_id, rec in enumerate(ranges):
        test.assertTrue(rec['flags'] & abi.AH_CARD_V2_RANGE_LOFT_CAPS)
        test.assertEqual(rec['is_closed_tube'], 1)
        rs = rows[rows['card_id'] == card_id]
        sides = int(rs['vertex_count'][0])
        test.assertEqual(sides, 4)
        rings = len(rs) - 1
        test.assertGreaterEqual(rings, 2)
        np.testing.assert_array_equal(rs['vertex_count'], [sides] * rings + [1])
        test.assertTrue(np.all(np.diff(rs['scalp_arc_u']) > 0))
        guide_id = int(rs['guide_id'][0])
        np.testing.assert_array_equal(rs['guide_id'], guide_id)
        guide = guides[guide_id]
        test.assertEqual(guide['structural_lock_id'], rec['structural_lock_id'])
        start = int(guide['first_point'])
        g = points[start:start + int(guide['point_count'])]
        test.assertTrue(np.all(np.diff(g['scalp_arc_u']) > 0))
        np.testing.assert_allclose(np.cross(g['tangent'], g['normal']), g['binormal'], atol=2e-5)
        test.assertEqual(float(g['scalp_arc_u'][0]), 0.)
        test.assertEqual(float(g['scalp_arc_u'][-1]), 1.)
        first = int(rec['first_vertex'])
        ring = result['vertices'][first:first+sides*rings].reshape(-1, 4, 3).astype(np.float64)
        width = np.linalg.norm(ring[:, 0] - ring[:, 2], axis=1)
        thickness = np.linalg.norm(ring[:, 1] - ring[:, 3], axis=1)
        test.assertTrue(np.all((width / thickness >= 4.5) & (width / thickness <= 7.)))
        np.testing.assert_allclose(rs['rest_width'][:-1], width, rtol=1e-4)
        np.testing.assert_allclose(rs['rest_thickness'][:-1], thickness, rtol=1e-4)
        test.assertLess(width[-1], .55 * width.max())
        starts = first + sides * np.arange(rings - 1)[:, None]
        k = np.arange(sides)
        next_k = (k + 1) % sides
        expected = np.stack([starts + k, starts + next_k, starts + sides + next_k,
                             starts + sides + k], axis=-1).reshape(-1, 4)
        q = int(rec['first_quad_index']) // 4
        count = int(rec['quad_index_count']) // 4
        np.testing.assert_array_equal(quads[q:q + count], expected)
        v = uv[4*q:4*(q + count), 1].reshape(rings - 1, sides, 4)
        test.assertTrue(np.all(v[..., 0] == v[..., 1]) and np.all(v[..., 2] == v[..., 3]))
        test.assertTrue(np.all(v[..., 0] < v[..., 2]))
        np.testing.assert_array_equal(v[1:, :, 0], v[:-1, :, 2])
        i = int(rec['first_index']) // 3
        n = int(rec['index_count']) // 3
        body = np.stack([expected[:, [0, 1, 2]], expected[:, [0, 2, 3]]], axis=1).reshape(-1, 3)
        root = [[first, first + j + 1, first + j] for j in range(1, sides - 1)]
        apex = first + rings * sides
        terminal = np.column_stack([apex - sides + k, apex - sides + next_k, np.full(sides, apex)])
        ts = triangles[i:i+n]
        np.testing.assert_array_equal(ts, np.concatenate([body, root, terminal]))
        pos = result['vertices'][ts].astype(np.float64)
        areas = np.linalg.norm(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]), axis=1)
        test.assertTrue(np.all(areas > 0))
        edges = np.concatenate([ts[:, [0, 1]], ts[:, [1, 2]], ts[:, [2, 0]]])
        _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
        test.assertTrue(np.all(counts == 2))
        test.assertTrue(np.all(np.bincount(inverse, np.where(edges[:, 0] < edges[:, 1], 1, -1)) == 0))


def _resolve_c_expr(expr: str) -> int:
    expr = expr.strip()
    m = re.fullmatch(r'\(\s*sizeof\(void\*\)\s*==\s*8\s*\?\s*(\d+)\s*:\s*(\d+)\s*\)', expr)
    if m:
        return int(m.group(1) if C.sizeof(C.c_void_p) == 8 else m.group(2))
    if expr == 'sizeof(void*)':
        return C.sizeof(C.c_void_p)
    return int(expr)


class CardContract(unittest.TestCase):
    def test_layout_and_exports(self):
        header = (ROOT/'native/include/any_hair_cards_c_api.h').read_text(encoding='utf-8')
        self.assertRegex(header, r'#define AH_CARDS_ABI_VERSION 1u\b')
        layout = {getattr(abi, name): (_resolve_c_expr(size), _resolve_c_expr(alignment), {}) for name, size, alignment in
                  re.findall(r'^AH_CARD_LAYOUT\((\w+),\s*(.+?),\s*([^,]+)\);', header, re.M)}
        for name, field, offset in re.findall(r'^AH_CARD_OFFSET\((\w+),\s*(\w+),\s*(.+?)\);', header, re.M):
            layout[getattr(abi, name)][2][field] = _resolve_c_expr(offset)
        self.assertEqual(layout, abi.CARD_ABI_LAYOUT)
        self.assertEqual(sum(len(record[2]) for record in layout.values()), 45)
        self.assertEqual(abi.verify_card_layout(), 1)
        lib = abi.load_cards_library()
        self.assertEqual((lib.ah_cards_abi_version(), lib.mtg_abi_version()), (1, 101))

    def test_invalid_descriptors_are_transactional_and_errors_are_local(self):
        lib = abi.load_cards_library()
        out = abi.AhOutputCardsV1(C.sizeof(abi.AhOutputCardsV1), 1)
        empty = bytes(out)
        for cfg in (abi.make_card_config(triangle_budget=4999), abi.make_card_config(atlas_height=511),
                    abi.make_card_config(triangle_budget=35001), abi.make_card_config(flags=3),
                    abi.make_card_config(flags=0x100)):
            self.assertEqual(lib.ah_solve_cards_v1(None, None, C.byref(cfg), C.byref(out)), 1)
            self.assertEqual(bytes(out), empty)
        cfg = abi.make_card_config()
        cfg.reserved = 1
        self.assertEqual(lib.ah_solve_cards_v1(None, None, C.byref(cfg), C.byref(out)), 1)
        cfg.abi_version = 101
        self.assertEqual(lib.ah_solve_cards_v1(None, None, C.byref(cfg), C.byref(out)), 2)
        bad = abi.AhOutputCardsV1(C.sizeof(abi.AhOutputCardsV1)-1, 1)
        self.assertEqual(lib.ah_solve_cards_v1(None, None, None, C.byref(bad)), 2)
        lib.ah_free_cards_v1(C.byref(bad))
        self.assertEqual(bad.struct_size, C.sizeof(abi.AhOutputCardsV1)-1)
        lib.ah_free_cards_v1(None)
        lib.ah_free_cards_v1(C.byref(out))
        lib.ah_free_cards_v1(C.byref(out))
        self.assertEqual(bytes(out), empty)

        lib.mtg_solve_groom(None, None, None)
        groom_error = lib.mtg_last_error()
        barrier = Barrier(2)

        def on_thread(config):
            local = abi.AhOutputCardsV1(C.sizeof(abi.AhOutputCardsV1), 1)
            lib.ah_solve_cards_v1(None, None, C.byref(config), C.byref(local))
            barrier.wait(timeout=10)
            return lib.ah_cards_last_error()

        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(on_thread, abi.make_card_config(atlas_width=511))
            b = pool.submit(on_thread, abi.make_card_config(triangle_budget=1))
            self.assertIn(b'atlas dimension', a.result())
            self.assertIn(b'triangle budget', b.result())
        self.assertEqual(lib.mtg_last_error(), groom_error)

    def test_default_and_dense_synthetic_budgets(self):
        source, head, center, radii = synthetic()
        options = solve_options(head, front=1)
        for budget in (15000, 35000):
            with self.subTest(budget=budget):
                # Exercise both the null configuration and zero extent defaults.
                cfg = None if budget == 15000 else abi.make_card_config(
                    triangle_budget=budget, atlas_width=0, atlas_height=0, flags=abi.AH_CARD_SKIP_BUILTIN_ATLAS)
                cards = abi.solve_cards(source, options, cfg)
                stats = verify_geometry(self, cards, budget, 4, 1024, 1024)
                self.assertEqual(stats['cards_by_layer'][3], 0, 'Lining must be opt-in')
                stats.update(synthetic_clearance(self, cards, center, radii))
                if cfg is None:
                    stats['alpha_gt_half_pct'] = verify_atlas(self, cards, 1024, 1024)
                else:
                    self.assertEqual(cards['atlas_planes'], {})
                print('CARDS synthetic', budget, json.dumps(stats, sort_keys=True), flush=True)

    def test_owned_result_and_profiles_on_hollow_wig(self):
        source, head, center, radii = synthetic()
        options = solve_options(head, front=1)
        flags = abi.AH_CARD_ARCH | abi.AH_CARD_INCLUDE_UNDERCOAT_CAP
        cfg = abi.make_card_config(triangle_budget=5000, atlas_width=512, atlas_height=256, flags=flags)
        lib = abi.load_cards_library()
        out = abi.AhOutputCardsV1(C.sizeof(abi.AhOutputCardsV1), 1)
        empty = bytes(out)
        try:
            status = lib.ah_solve_cards_v1(C.byref(source), C.byref(options), C.byref(cfg), C.byref(out))
            self.assertEqual(status, 0, lib.ah_cards_last_error())
            self.assertEqual(lib.ah_cards_last_error(), b'')
            self.assertTrue(out.owner and out.vertices and out.atlas_planes)
            live = bytes(out)
            self.assertEqual(lib.ah_solve_cards_v1(C.byref(source), C.byref(options), C.byref(cfg), C.byref(out)), 1)
            self.assertEqual(bytes(out), live)
        finally:
            lib.ah_free_cards_v1(C.byref(out))
            lib.ah_free_cards_v1(C.byref(out))
        self.assertEqual(bytes(out), empty)

        first = abi.solve_cards(source, options, cfg)
        repeat = abi.solve_cards(source, solve_options(head, threads=4, front=1), cfg)
        self.assertEqual(digest_cards(first), digest_cards(repeat))
        self.assertTrue(np.any(np.abs(first['colors'][:,0]-first['colors'][0,0]) > .12))
        self.assertTrue(np.allclose(first['colors'][:,2], .18))
        stats = verify_geometry(self, first, 5000, 4, 512, 256)
        stats['alpha_gt_half_pct'] = verify_atlas(self, first, 512, 256)
        stats.update(synthetic_clearance(self, first, center, radii))
        print('CARDS synthetic 5000', json.dumps(stats, sort_keys=True), flush=True)
        for profile, cols in ((abi.AH_CARD_ARCH,4), (abi.AH_CARD_VFOLD,3), (abi.AH_CARD_FLAT,2)):
            cfg.flags = profile | abi.AH_CARD_SKIP_BUILTIN_ATLAS | abi.AH_CARD_INCLUDE_UNDERCOAT_CAP
            cards = abi.solve_cards(source, options, cfg)
            self.assertEqual(cards['atlas_planes'], {})
            verify_geometry(self, cards, 5000, cols, 512, 256)
            if cols == 4:
                for key in ('vertices','normals','tangents','uvs','colors','indices','card_ranges'):
                    np.testing.assert_array_equal(cards[key], first[key])

    def test_cards_v2_abi_layout_and_stage02_backends(self):
        header = (ROOT/'native/include/any_hair_cards_c_api.h').read_text(encoding='utf-8')
        self.assertRegex(header, r'#define AH_CARDS_ABI_VERSION_2 2u\b')
        layout = {getattr(abi, name): (_resolve_c_expr(size), _resolve_c_expr(alignment), {}) for name, size, alignment in
                  re.findall(r'^AH_CARDS_V2_LAYOUT\((\w+),\s*(.+?),\s*([^,]+)\);', header, re.M)}
        for name, field, offset in re.findall(r'^AH_CARDS_V2_OFFSET\((\w+),\s*(\w+),\s*(.+?)\);', header, re.M):
            layout[getattr(abi, name)][2][field] = _resolve_c_expr(offset)
        self.assertEqual(layout, abi.CARD_V2_ABI_LAYOUT)
        self.assertEqual(abi.verify_card_v2_layout(), 2)
        lib = abi.load_cards_v2_library()
        self.assertEqual(lib.ah_cards_abi_version_v2(), 2)

        source, head, _, _ = synthetic()
        # Deliberately pass a Groom-invalid strand_count to prove Cards v2 bypasses child-strand synthesis.
        options = solve_options(head, front=1)
        options.strand_count = 99999999

        # 1. VRoid Anime ordered ring lofts with welded tips and opaque gradient.
        anime_cfg = abi.make_card_v2_config(
            style_mode=abi.AH_CARD_STYLE_ANIME_VROID_TUBE,
            material_mode=abi.AH_CARD_MATERIAL_OPAQUE_GRADIENT,
            triangle_budget=16000, atlas_width=512, atlas_height=1024, tile_count=1,
        )
        anime = abi.solve_cards_v2(source, options, anime_cfg)
        self.assertGreater(len(anime['card_ranges']), 40)
        self.assertLessEqual(len(anime['indices']), 16000)
        assert_structured_anime(self, anime)
        self.assertIn(abi.AH_CARD_V2_ALBEDO_ALPHA_SRGB, anime['atlas_planes'])
        anime_rgba = anime['atlas_planes'][abi.AH_CARD_V2_ALBEDO_ALPHA_SRGB]['pixels']
        self.assertEqual(anime_rgba.shape, (1024, 512, 4))
        self.assertEqual(int(anime_rgba[..., 3].min()), 255, 'VRoid opaque gradient must be 100% opaque')

        anime_skip = abi.solve_cards_v2(source, options, abi.make_card_v2_config(
            style_mode=abi.AH_CARD_STYLE_ANIME_VROID_TUBE,
            material_mode=abi.AH_CARD_MATERIAL_OPAQUE_GRADIENT,
            triangle_budget=16000, atlas_width=512, atlas_height=1024, tile_count=1,
            flags=abi.AH_CARD_V2_SKIP_ATLAS,
        ))
        self.assertEqual(anime_skip['atlas_planes'], {})
        np.testing.assert_array_equal(anime_skip['vertices'], anime['vertices'])
        np.testing.assert_array_equal(anime_skip['quad_index_uv'], anime['quad_index_uv'])

        # 2. MetaHuman Realistic layered 2-3-col open strips + 16-tile density-gradient atlas.
        mh_cfg = abi.make_card_v2_config(
            style_mode=abi.AH_CARD_STYLE_REALISTIC_MH_STRIP,
            material_mode=abi.AH_CARD_MATERIAL_ALPHA_ATLAS,
            triangle_budget=32000, atlas_width=1024, atlas_height=1024, tile_count=16,
        )
        mh = abi.solve_cards_v2(source, options, mh_cfg)
        self.assertGreaterEqual(len(mh['card_ranges']), 200)
        self.assertLessEqual(len(mh['indices']), 32000)
        self.assertEqual(len(mh['indices']), 2 * len(mh['quads']))
        self.assertTrue(np.all(mh['card_ranges']['is_closed_tube'] == 0))
        self.assertEqual(len(mh['tiles']), 16)
        motion = mh['motion_rig']
        self.assertIsNotNone(motion)
        guides, points, rows = (motion[name] for name in ('guides', 'points', 'rows'))
        starts = guides['first_point']
        ends = starts + guides['point_count']
        np.testing.assert_array_equal(starts, np.r_[0, ends[:-1]])
        self.assertEqual(ends[-1], len(points))
        self.assertTrue(np.all(guides['scalp_triangle'] >= 0))
        np.testing.assert_allclose(guides['scalp_barycentric'].sum(axis=1), 1, atol=2e-5)
        arc = points['scalp_arc_u']
        np.testing.assert_array_equal(arc[starts], 0.)
        np.testing.assert_array_equal(arc[ends - 1], 1.)
        for first, end in zip(starts, ends, strict=True):
            self.assertTrue(np.all(np.diff(arc[first:end]) > 0.))
        t, n, b = (points[name] for name in ('tangent', 'normal', 'binormal'))
        frames = np.stack((t, n, b), axis=1)
        np.testing.assert_allclose(frames @ frames.transpose(0, 2, 1),
                                   np.broadcast_to(np.eye(3), frames.shape), atol=2e-5)
        np.testing.assert_allclose(np.cross(t, n), b, atol=2e-5)
        row_end = rows['first_vertex'] + rows['vertex_count']
        np.testing.assert_array_equal(rows['first_vertex'], np.r_[0, row_end[:-1]])
        self.assertEqual(row_end[-1], len(mh['vertices']))
        bindings = guides[rows['guide_id']]
        ranges = mh['card_ranges'][rows['card_id']]
        for field in ('component_id', 'structural_lock_id', 'feature_role'):
            np.testing.assert_array_equal(bindings[field], ranges[field])
        np.testing.assert_array_equal(rows['motion_group_id'], bindings['motion_group_id'])
        np.testing.assert_array_equal(rows['layer_id'], ranges['layer_role'])
        segment = bindings['first_point'] + rows['segment']
        self.assertTrue(np.all(rows['segment'] >= bindings['emergence_index']))
        self.assertTrue(np.all(rows['segment'] + 1 < bindings['point_count']))
        fraction = rows['fraction']
        self.assertTrue(np.all((fraction >= 0.) & (fraction <= 1.)))
        np.testing.assert_allclose(arc[segment] * (1 - fraction) + arc[segment + 1] * fraction,
                                   rows['scalp_arc_u'], atol=2e-7)
        self.assertTrue(np.all(rows['rest_width'] > 0))
        self.assertTrue(np.all(rows['rest_thickness'] >= 0))
        new_card = np.r_[True, np.diff(rows['card_id']) > 0]
        self.assertTrue(np.all(np.diff(rows['scalp_arc_u'])[~new_card[1:]] > 0.))
        emergence_u = arc[bindings['first_point'] + bindings['emergence_index']]
        np.testing.assert_allclose(rows['scalp_arc_u'][new_card], emergence_u[new_card], atol=2e-7)
        final_card = np.r_[new_card[1:], True]
        np.testing.assert_array_equal(rows['scalp_arc_u'][final_card], 1.)
        mh_rgba = mh['atlas_planes'][abi.AH_CARD_V2_ALBEDO_ALPHA_SRGB]['pixels']
        mh_alpha = mh_rgba[..., 3].astype(np.float32) / 255.0
        ah, aw = mh_alpha.shape
        tile_means = []
        for rect in mh['tiles']:
            x0, x1 = int(round(float(rect['u0']) * aw)), int(round(float(rect['u1']) * aw))
            y0, y1 = int(round(float(rect['v0']) * ah)), int(round(float(rect['v1']) * ah))
            ym0 = y0 + int(round((y1 - y0) * 0.17))
            ym1 = y0 + int(round((y1 - y0) * 0.67))
            tile_means.append(float(mh_alpha[ym0:ym1, x0:x1].mean()))
        self.assertGreater(min(tile_means[:4]), 0.65, 'Dense base tiles must stay near-opaque')
        self.assertGreater(min(tile_means[:4]), max(tile_means[4:9]), 'Dense tiles > medium body tiles')
        self.assertGreater(min(tile_means[4:9]), max(tile_means[12:16]), 'Body tiles > sparse flyaway tiles')
        self.assertGreater(min(tile_means[12:16]), 0.01, 'Flyaway tiles must contain visible 2-5 strands')
        self.assertLess(max(tile_means[12:16]), 0.22, 'Flyaway tiles must remain truly sparse')
        self.assertGreater(int(mh_rgba[..., :3][mh_rgba[..., 3] == 0].max()), 0, 'Transparent pixels must have dilated RGB')


class RealFixtures(unittest.TestCase):
    def run_fixture(self, name):
        candidates = [os.environ.get('BLENDER_EXE')]
        if sys.platform == 'darwin':
            candidates.extend([
                '/Applications/Blender.app/Contents/MacOS/Blender',
                str(Path.home() / 'Applications' / 'Blender.app' / 'Contents' / 'MacOS' / 'Blender'),
            ])
        candidates.append(shutil.which('blender'))
        blender = next((str(Path(c).expanduser().resolve()) for c in candidates if c and Path(c).expanduser().resolve().is_file()), None)
        self.assertTrue(blender, 'Set BLENDER_EXE to a Blender executable with glTF import support')
        command = [blender, '--background', '--factory-startup', '--python-exit-code', '1',
                   '--python', str(Path(__file__).resolve()), '--', '--fixture-worker', name]
        subprocess.run(command, cwd=ROOT, check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))

    def test_ex04(self):
        self.run_fixture('ex04')

    def test_ex07_5m(self):
        self.run_fixture('ex07_5m')


if __name__ == '__main__':
    if '--fixture-worker' in sys.argv:
        # A subprocess entry point, not a standalone unittest discovery target.
        class FixtureWorker(unittest.TestCase):
            def test_fixture(self):
                run_fixture(self, sys.argv[sys.argv.index('--fixture-worker') + 1])

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(FixtureWorker)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise RuntimeError('Cards GLB fixture verification failed')
    else:
        unittest.main(verbosity=2)

