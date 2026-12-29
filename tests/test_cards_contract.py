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

NONROUND_FIXTURES = ('p2_ex11', 'h35_ex11')
PATH_A_FIXTURES = {
    name: ROOT / 'web' / 'public' / 'samples' / f'{name}.glb'
    for name in ('Blonde_Twintails_P2', 'Bun_Braid_P2', 'Blue_Hair_No_Headband_P2', 'p2_ex12', 'h35_ex04', 'p2_ex06', 'p2_ex04',
                 *NONROUND_FIXTURES)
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


def verify_ribbon_geometry(test, result):
    """Fast cards-v2 regression checks for bend, twist and folded quads."""
    pos, normal, ranges = result['vertices'], result['normals'], result['card_ranges']
    bends, normal_dots, side_dots, areas = [], [], [], []
    for first_v, count_v, first_i, count_i, *_ in ranges.tolist():
        if count_i == (count_v // 2 - 1) * 6:
            columns = 2
        elif count_i == (count_v // 3 - 1) * 12:
            columns = 3
        else:
            test.fail(f'Unrecognized ribbon row layout: vertices={count_v}, indices={count_i}')
        coords = pos[first_v:first_v + count_v].reshape(-1, columns, 3)
        norms = normal[first_v:first_v + count_v].reshape(-1, columns, 3)
        if len(coords) > 2:
            centers = coords.mean(axis=1)
            tangents = normalized(np.diff(centers, axis=0))
            bends.extend(angle(tangents[:-1], tangents[1:]))
            row_normals = normalized(norms.mean(axis=1))
            normal_dots.extend(dot(row_normals[:-1], row_normals[1:]))
        sides = normalized(coords[:, -1] - coords[:, 0])
        if len(sides) > 1:
            side_dots.extend(dot(sides[:-1], sides[1:]))
        tri = pos[result['indices'][first_i // 3:(first_i + count_i) // 3]]
        areas.extend(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1))
    test.assertTrue(areas and np.all(np.asarray(areas) > 1e-10), 'No degenerate folded ribbon quads')
    test.assertTrue(not bends or float(np.max(bends)) < 89.0, 'Longitudinal bend must not cusp into a fold')
    test.assertTrue(not normal_dots or float(np.min(normal_dots)) > -0.05, 'Ribbon normals must not flip')
    test.assertTrue(not side_dots or float(np.min(side_dots)) > -0.05, 'Ribbon width axis must not twist 180 degrees')
    return {
        'bend_p95_deg': round(float(np.percentile(bends, 95)), 3) if bends else 0.0,
        'bend_max_deg': round(float(np.max(bends)), 3) if bends else 0.0,
        'normal_min_dot': round(float(np.min(normal_dots)), 5) if normal_dots else 1.0,
        'side_min_dot': round(float(np.min(side_dots)), 5) if side_dots else 1.0,
        'min_triangle_area': float(np.min(areas)) if areas else 0.0,
    }


def verify_developable_ribbons(test, result):
    """Check both diagonals, including the split a glTF exporter may choose."""
    quads = result['quads'].reshape(-1, 4)
    split = [0, 1, 2, 0, 2, 3]
    np.testing.assert_array_equal(result['indices'].reshape(-1, 6), quads[:, split])
    np.testing.assert_array_equal(result['index_uv'].reshape(-1, 6, 2),
                                  result['quad_index_uv'].reshape(-1, 4, 2)[:, split])
    a, b, c, d = result['vertices'][quads].astype(np.float64).transpose(1, 0, 2)
    faces = np.array([np.cross(v-u, w-u) for u, v, w in
                      ((a, b, c), (a, c, d), (a, b, d), (b, c, d))])
    # The bilinear Jacobian is affine over the unit square. If all four
    # corner determinants project positively, so does every interior point.
    area = faces.sum(axis=0)
    test.assertTrue(np.all(dot(faces, area) > 0), 'Self-crossing or degenerate quad')
    faces = normalized(faces)
    hinge = np.maximum(angle(faces[0], faces[1]), angle(faces[2], faces[3]))
    test.assertLess(float(hinge.max()), 75., 'Non-developable ribbon hinge')
    corners = result['normals'][quads[:, split]].reshape(-1, 2, 3, 3)
    facing = dot(corners, faces[:2].transpose(1, 0, 2)[:, :, None])
    test.assertGreater(float(facing.min()), 0., 'An incident face disagrees with its corner normal')
    return dict(max_hinge_deg=float(hinge.max()), min_corner_dot=float(facing.min()))



def verify_settled_ribbons(test, result):
    """Reconstruct the rest contract independently from published triangles and rows."""
    pos, normal, tri = (result[k] for k in ('vertices', 'normals', 'indices'))
    verify_developable_ribbons(test, result)
    rig = result['motion_rig']
    guides, points, rows = (rig[k] for k in ('guides', 'points', 'rows'))
    first = rows['first_vertex'].astype(np.intp)
    counts = rows['vertex_count'].astype(np.intp)
    left = pos[first]
    span = pos[first + counts - 1] - left
    np.testing.assert_array_equal(rows['rest_width'], np.sqrt(dot(span, span)))
    ridge = counts == 3
    thickness = np.zeros(len(rows), dtype=np.float32)
    thickness[ridge] = np.linalg.norm((pos[first[ridge] + 1] - left[ridge]) - .5 * span[ridge], axis=1)
    np.testing.assert_allclose(rows['rest_thickness'], thickness, rtol=2e-6, atol=0.)
    faces = pos[tri].astype(np.float64)
    face_n = normalized(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]))
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1., atol=2e-5)
    test.assertGreater(float(dot(face_n, normalized(normal[tri].mean(axis=1))).min()), 0.,
                       'Final shading normals must agree with the settled triangle winding')
    fan = np.zeros_like(normal, dtype=np.float64)
    np.add.at(fan, tri.ravel(), np.repeat(face_n, 3, axis=0))
    # The outward bevel may soften the triangle fan by at most ~20 degrees.
    test.assertGreater(float(dot(normalized(fan), normal).min()), .93)

    centers = np.add.reduceat(pos.astype(np.float64), first, axis=0) / counts[:, None]
    starts = np.flatnonzero(np.r_[True, rows['card_id'][1:] != rows['card_id'][:-1]])
    test.assertEqual(len(starts), len(guides))
    # The physical knots are sparse. Integrate every visible row, including
    # those between knots, and retain the hidden route in the denominator.
    for begin, end in zip(starts, np.r_[starts[1:], len(rows)], strict=True):
        r = rows[begin:end]
        g = guides[r['guide_id'][0]]
        a, n, emergence = (int(g[k]) for k in ('first_point', 'point_count', 'emergence_index'))
        rod = points[a:a + n]
        visible = centers[begin:end]
        path = np.concatenate((rod['position'][:emergence], visible))
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        arc /= arc[-1]
        np.testing.assert_allclose(r['scalp_arc_u'], arc[emergence:], rtol=0., atol=1e-5)
        np.testing.assert_allclose(rod['scalp_arc_u'][:emergence], arc[:emergence], rtol=0., atol=1e-5)
        knots = np.flatnonzero((r['fraction'] == 0.) | (r['fraction'] == 1.))
        np.testing.assert_allclose(rod['position'][emergence:], visible[knots],
                                   rtol=0., atol=2e-6 * float(rig['skull_radius']))
        np.testing.assert_allclose(rod['scalp_arc_u'][emergence:], arc[emergence + knots],
                                   rtol=0., atol=1e-5)
        segment = r['segment'].astype(np.intp)
        u = rod['scalp_arc_u']
        np.testing.assert_allclose(u[segment] + r['fraction'] * (u[segment + 1] - u[segment]),
                                   r['scalp_arc_u'], rtol=0., atol=2e-7)
        p = rod['position'][emergence:].astype(np.float64)
        chords = np.vstack((p[1] - p[0], p[2:] - p[:-2], p[-1] - p[-2]))
        test.assertGreater(float(dot(normalized(chords), rod['tangent'][emergence:]).min()), .999,
                           'Motion tangents must follow the settled visible rod')


def atlas_albedo_ratio(result):
    """Linear multiplier on the source swatch after straight-alpha texture sampling."""
    rgba = result['atlas_planes'][abi.AH_CARD_V2_ALBEDO_ALPHA_SRGB]['pixels']
    rgb = rgba[..., :3].astype(np.float32) / 255.
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    alpha = rgba[..., 3].astype(np.float32) / 255.
    y = linear @ np.array([.2126, .7152, .0722], dtype=np.float32)
    return {str(c): float(np.average(y, weights=alpha * (alpha >= c))) for c in (0., .42, .50)}


def assert_fiber_contrast(test, result):
    """Measure decoded luminance across each opaque scanline, excluding alpha edges."""
    for mean in atlas_albedo_ratio(result).values():
        test.assertTrue(.76 <= mean <= .80, mean)
    pixels = result['atlas_planes'][abi.AH_CARD_V2_ALBEDO_ALPHA_SRGB]['pixels']
    h, w = pixels.shape[:2]
    for i, tile in enumerate(result['tiles'][:9]):  # foundation and BODY
        x0, x1 = (int(tile[k]*w) for k in ('u0', 'u1'))
        y0, y1 = (int(tile[k]*h) for k in ('v0', 'v1'))
        rgba = pixels[y0:y1, x0:x1].astype(float) / 255.
        rgb = rgba[..., :3]
        y = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4) @ [.2126, .7152, .0722]
        mask = rgba[..., 3] > .82
        valid = mask.sum(axis=1) >= max(8, .15*(x1-x0))
        test.assertGreater(valid.sum(), .25*(y1-y0), i)
        dark, bright = np.nanpercentile(np.where(mask, y, np.nan)[valid], (10, 90), axis=1)
        test.assertGreater(np.median(bright-dark), .37, i)
        test.assertGreater(np.median(bright), .94, i)
        test.assertLess(np.median(bright), 1., i)


def atlas_cutoff_metrics(result, cutoff):
    """Return density-band occupancy by root/mid/tip/side at a shader cutoff."""
    rgba = result['atlas_planes'][abi.AH_CARD_V2_ALBEDO_ALPHA_SRGB]['pixels']
    alpha = rgba[..., 3].astype(np.float32) / 255.
    ah, aw = alpha.shape
    bands = ((0, 4, 'dense'), (4, 9, 'body'), (9, 12, 'hero'), (12, 16, 'stray'))
    values = {}
    for first, last, name in bands:
        tiles = []
        for rect in result['tiles'][first:last]:
            x0, x1 = int(round(rect['u0'] * aw)), int(round(rect['u1'] * aw))
            y0, y1 = int(round(rect['v0'] * ah)), int(round(rect['v1'] * ah))
            tile = alpha[y0:y1, x0:x1]
            cut = tile > cutoff
            h, w = cut.shape
            side = max(1, int(.10 * w))
            tiles.append({
                'root': float(cut[:max(1, int(.20 * h))].mean()),
                'mid': float(cut[int(.20 * h):max(int(.21 * h), int(.70 * h))].mean()),
                'tip': float(cut[int(.70 * h):].mean()),
                'side': float(np.concatenate((cut[:, :side], cut[:, -side:]), axis=1).mean()),
            })
        values[name] = {key: float(np.mean([tile[key] for tile in tiles]))
                        for key in ('root', 'mid', 'tip', 'side')}
    return values


def assert_realistic_open_contract(test, result, budget):
    ranges = result['card_ranges']
    test.assertLessEqual(len(result['indices']), budget)
    test.assertTrue(np.all(ranges['is_closed_tube'] == 0))
    inner = np.isin(ranges['layer_role'], [abi.AH_CARD_LAYER_LINING, abi.AH_CARD_LAYER_BASE])
    test.assertLess(float(ranges['index_count'][inner].sum()), .35 * float(ranges['index_count'].sum()))
    for rec in ranges:
        columns = 2 if rec['index_count'] == (rec['vertex_count'] // 2 - 1) * 6 else 3
        segments = int(rec['vertex_count'] // columns - 1)
        test.assertGreaterEqual(segments, 8)
        test.assertLessEqual(segments, 20)
    guides = result['motion_rig']['guides']
    test.assertEqual(len(guides), len(ranges))
    np.testing.assert_array_equal(ranges['structural_lock_id'], np.arange(len(ranges), dtype=np.uint32))
    test.assertTrue(np.all(np.sort(np.unique(ranges['structural_lock_id'])) == np.arange(len(guides), dtype=np.uint32)))
    verify_ribbon_geometry(test, result)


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


def largest_connected_hole(mask):
    """Four neighbours share an edge. Diagonal pinholes are independent."""
    missing = set(map(tuple, np.argwhere(mask)))
    largest = 0
    while missing:
        stack = [missing.pop()]
        size = 0
        while stack:
            y, x = stack.pop()
            size += 1
            for q in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if q in missing:
                    missing.remove(q)
                    stack.append(q)
        largest = max(largest, size)
    return largest


def crown_alpha_coverage(result, *, source=None, split_corridor=None):
    """Held-out oblique views of the settled +X-front scalp, using the baked RGBA8 plane.

    split_corridor is a known part polyline in head-relative XY / head radii.
    Real fixtures additionally require an actual source crossing along
    each view ray. For hard shoulder sealing require a filled source
    footprint: a silhouette or lifted edge bordering air must not create
    a demand for opaque backing. Still score those edges for total alpha.
    Never infer the support mask from generated cards.
    """
    rig = result['motion_rig']
    center = np.asarray(rig['head_center'], dtype=np.float64)
    radii = np.asarray(rig['head_radii'], dtype=np.float64)
    ids, ranges = result['indices'], result['card_ranges']
    owners = np.repeat(np.arange(len(ranges)), ranges['index_count'].astype(np.int64) // 3)
    xyz = (result['vertices'].astype(np.float64) - center) / max(radii)
    keep = (ranges['layer_role'][owners] != abi.AH_CARD_LAYER_BREAKUP) & (xyz[ids, 2].max(axis=1) > 0.)
    triangles = xyz[ids[keep]]
    owners = owners[keep]
    uv = result['index_uv'].reshape(-1, 3, 2)[keep].astype(np.float64)
    alpha = result['atlas_planes'][abi.AH_CARD_V2_ALBEDO_ALPHA_SRGB]['pixels'][..., 3].astype(np.float64) / 255.
    h, w = alpha.shape

    # Offset Cartesian probes are independent of the solver's spiral quadrature.
    # Retain all original crown probes and extend the same pitch to 30 degrees.
    g = np.arange(-24, 25) * (.70 / 19)
    x, y = np.meshgrid(g + .007, g - .009)
    disk = x*x + y*y <= np.cos(np.radians(30.))**2
    masked = np.zeros_like(disk)
    if split_corridor is not None:
        px, py = np.asarray(split_corridor).T
        masked = (x >= px[0]) & (x <= px[-1]) & (np.abs(y - np.interp(x, px, py)) < .018)
    x, y = x[disk & ~masked], y[disk & ~masked]
    radius = np.hypot(x, y)
    targets = np.column_stack((x, y, np.sqrt(1. - radius**2))) * radii / max(radii)
    views = {}
    if source is not None:
        from mathutils import Vector
        inv = source.matrix_world.inverted()
        local = inv.to_3x3()
        origins = [inv @ Vector(center + max(radii)*p) for p in targets]
    for elevation, azimuth in ((36, 29), (36, 119), (36, 209), (36, 299),
                               (55, 29), (60, 157), (65, 271), (90, 0)):
        el, az = np.radians([elevation, azimuth])
        direction = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
        right = np.array([-np.sin(az), np.cos(az), 0.])
        axes = np.stack((right, np.cross(direction, right), direction), axis=1)
        screen = triangles @ axes
        lo, hi = screen.min(axis=1), screen.max(axis=1)
        a, b, c = screen.transpose(1, 0, 2)
        ab, ac = b - a, c - a
        det = ab[:, 0]*ac[:, 1] - ab[:, 1]*ac[:, 0]
        # Far-side probes behind the head would count the near bank as their
        # backing. Select by the ellipsoid normal, independently of card hits.
        visible = (targets / radii**2) @ direction > 0. if elevation == 36 else radius <= .69
        interior = visible.copy()
        if source is not None:
            ray = local @ Vector(direction)
            reach = 2.4 * rig['skull_radius'] * ray.length
            for i in np.flatnonzero(visible):
                visible[i] = source.ray_cast(origins[i], ray, distance=reach)[0]
            if elevation == 36:
                pitch = max(radii) * (g[1] - g[0])
                offsets = [local @ Vector(axis * sign * pitch) for axis in axes.T[:2] for sign in (-1., 1.)]
                for i in np.flatnonzero(visible & (radius >= np.cos(np.radians(65.)))):
                    interior[i] = all(source.ray_cast(origins[i] + offset, ray, distance=reach)[0]
                                      for offset in offsets)
        screen_targets = targets[visible] @ axes
        opacity = np.zeros(len(screen_targets))
        supported = np.zeros(len(screen_targets), dtype=bool)
        # Cull disjoint projected triangles once per scan block.
        for start in range(0, len(screen_targets), 64):
            p = screen_targets[start:start + 64]
            sx, sy, sz = p[:, None, 0], p[:, None, 1], p[:, None, 2]
            active = np.flatnonzero((hi[:, 0] >= sx.min()) & (lo[:, 0] <= sx.max()) &
                                    (hi[:, 1] >= sy.min()) & (lo[:, 1] <= sy.max()) &
                                    (hi[:, 2] >= sz.min()) & (np.abs(det) > 1e-13))
            left, right = lo[active], hi[active]
            ray, tri = np.nonzero((left[:, 0] <= sx) & (sx <= right[:, 0]) & (left[:, 1] <= sy) &
                                  (sy <= right[:, 1]) & (right[:, 2] >= sz))
            tri = active[tri]
            d = p[ray] - a[tri]
            u = (d[:, 0]*ac[tri, 1] - d[:, 1]*ac[tri, 0]) / det[tri]
            v = (ab[tri, 0]*d[:, 1] - ab[tri, 1]*d[:, 0]) / det[tri]
            distance = u*ab[tri, 2] + v*ac[tri, 2] - d[:, 2]
            valid = (u >= 0.) & (v >= 0.) & (u + v <= 1.) & (distance >= 0.)
            ray, tri, u, v = ray[valid], tri[valid], u[valid], v[valid]
            supported[start + ray] = True
            weights = np.column_stack((1. - u - v, u, v))
            st = np.einsum('ij,ijk->ik', weights, uv[tri]) * [w, h] - .5
            ix, iy = np.floor(st).astype(int).T
            fx, fy = st[:, 0] - ix, st[:, 1] - iy
            a0 = (1. - fx)*alpha[iy, ix] + fx*alpha[iy, ix + 1]
            a1 = (1. - fx)*alpha[iy + 1, ix] + fx*alpha[iy + 1, ix + 1]
            # A diagonal, fold or shared vertex must not multiply the same card's opacity.
            layers = np.zeros((len(p), len(ranges)))
            np.maximum.at(layers, (ray, owners[tri]), (1. - fy)*a0 + fy*a1)
            opacity[start:start + len(p)] = 1. - np.prod(1. - layers, axis=1)
        inner = radius[visible] < .36
        key = str(elevation) if elevation != 36 or azimuth == 29 else f'36@{azimuth}'
        view = dict(covered_pct=100.*float(np.mean(opacity >= .5)),
                    whorl_pct=100.*float(np.mean(opacity[inner] >= .5)),
                    geometric_pct=100.*float(supported.mean()),
                    mean_alpha=float(opacity.mean()),
                    transparent_probes=int(np.count_nonzero(opacity < .1)))
        if elevation == 36:
            belt = radius[visible] >= np.cos(np.radians(65.))
            view['edge_holes'] = int(np.count_nonzero(belt & ~interior[visible] & ~supported))
            belt &= interior[visible]
            view.update(shoulder_probes=int(belt.sum()),
                        shoulder_pct=100.*float(np.mean(opacity[belt] >= .5)),
                        shoulder_holes=int(np.count_nonzero(~supported[belt])),
                        shoulder_clear=int(np.count_nonzero(opacity[belt] < .1)))
        # Restore the original 2D neighbourhood, leaving openings, the part
        # and unsupported silhouettes outside the connected-area calculation.
        holes = np.zeros_like(disk)
        holes[disk & ~masked] = visible & interior
        projected = np.zeros_like(visible)
        projected[visible] = opacity < .42
        holes[disk & ~masked] &= projected
        view['largest_hole'] = largest_connected_hole(holes)
        views[key] = view
    return dict(views=views, probes=int(np.count_nonzero(radius <= .69)), masked=int(np.count_nonzero(disk & masked)))


def assert_crown_alpha(test, report):
    test.assertGreater(report['probes'], 900)
    test.assertIn('36', report['views'])
    for elevation, view in report['views'].items():
        test.assertGreaterEqual(view['covered_pct'], 95., f'Exposed crown at {elevation} degrees')
        test.assertGreaterEqual(view['whorl_pct'], 97., f'Optical hole at the whorl at {elevation} degrees')
        # At this pitch 18 edge-connected empty probes span about .024 R².
        test.assertLess(view['largest_hole'], 18, f'Connected crown opening at {elevation} degrees')
        if elevation.startswith('36'):
            test.assertGreater(view['shoulder_probes'], 700)
            test.assertGreaterEqual(view['shoulder_pct'], 95., f'Exposed crown shoulder at {elevation}')
            test.assertLessEqual(view['shoulder_holes'], .03 * view['shoulder_probes'],
                                 f'Unsupported shoulder area at {elevation}')


def crown_shingle_order(result):
    """Compare the outermost BODY crown and each lateral layer on the same rays.

    Sample in ellipsoid space so neither a tall skull nor a floating root earns
    precedence. Measure actual triangle depth, including disjoint inversions.
    """
    rig, ranges = result['motion_rig'], result['card_ranges']
    pos = (result['vertices'].astype(np.float64) - rig['head_center']) / rig['head_radii']
    body, breakup = abi.AH_CARD_LAYER_BODY, abi.AH_CARD_LAYER_BREAKUP
    # An offset equal-area latitude grid is independent of the solver's rays.
    z = np.linspace(.505, .905, 32)[:, None]
    az = (np.arange(144) + np.arange(len(z))[:, None] * .381966) * (2. * np.pi / 144)
    xy = np.sqrt(1. - z*z)
    rays = np.stack((xy * np.cos(az), xy * np.sin(az), np.broadcast_to(z, az.shape)), axis=-1).reshape(-1, 3)
    depths = {key: np.zeros(len(rays)) for key in ('crown', 'body', 'breakup')}
    owners = {key: np.full(len(rays), -1, dtype=int) for key in depths}
    guides, rows = rig.get('guides'), rig.get('rows')
    for card, rec in enumerate(ranges):
        role, feature = int(rec['layer_role']), int(rec['feature_role'])
        if role not in (body, breakup) or feature in (5, 7, 9):  # braid, raised stem, bun
            continue
        first, count = int(rec['first_vertex']), int(rec['vertex_count'])
        columns = 2 if int(rec['index_count']) == (count // 2 - 1) * 6 else 3
        centers = pos[first:first + count].reshape(-1, columns, 3).mean(axis=1)
        lat = centers[:, 2] / np.maximum(np.linalg.norm(centers, axis=1), 1e-12)
        # The terminal boundary of a continuous cap sheet is buried. A gather
        # can end at the mount without ever passing over the zenith. Keep
        # free-ended walls and low-root loose sheets on the lateral side.
        buried = (rec['tip_archetype'] == 0 if 'tip_archetype' in ranges.dtype.names
                  else lat.max() > .93 and lat[-1] < .80)
        through_cap = role == body and feature == 0 and buried
        if role == body and (lat[0] >= .84 or through_cap):
            group = 'crown'
        elif lat[0] <= .72:
            group = 'body' if role == body else 'breakup'
        else:
            continue
        begin, size = int(rec['first_index']) // 3, int(rec['index_count']) // 3
        ids = result['indices'][begin:begin + size]
        if guides is not None and rows is not None:
            guide = guides[rec['structural_lock_id']]
            throat = int(guide['throat_index'])
            if guide['group_kind'] in (abi.AH_CARD_MOTION_TAIL, abi.AH_CARD_MOTION_BRAID) and throat >= 0:
                # Only the outgoing bundle is exterior. Preserve every scalp
                # span leading to the throat, even on a tail motion guide.
                start = np.searchsorted(rows['first_vertex'], first)
                local = rows[start:start + len(centers)]
                station = local['segment'] + local['fraction']
                proximal = (ids.min(axis=1) - first) // columns
                ids = ids[station[proximal] < throat]
        tri = pos[ids]
        tri = tri[tri[:, :, 2].max(axis=1) > .40]
        if not len(tri):
            continue
        # Bound the query by the angular extent of this card. Intersect the
        # retained rays with each triangle plane, then test barycentric weights.
        a, b, c = tri.transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        dist = np.einsum('ij,ij->i', normal, a)
        direction = normalized(tri.reshape(-1, 3))
        axis = normalized(direction.mean(axis=0))
        cone = float(np.min(direction @ axis))
        use = np.flatnonzero(rays @ axis >= cone - 1e-9) if cone > 0. else np.arange(len(rays))
        det = rays[use] @ normal.T
        depth = np.divide(dist, det, out=np.zeros_like(det), where=np.abs(det) > 1e-12)
        ray, face = np.nonzero((depth >= .95) & (depth <= 1.55))
        points = rays[use[ray]] * depth[ray, face, None]
        inside = np.ones(len(ray), dtype=bool)
        for p, q in ((a, b), (b, c), (c, a)):
            edge = np.cross(q[face] - p[face], points - p[face])
            inside &= np.einsum('ij,ij->i', edge, normal[face]) >= -1e-14
        hit, distance = use[ray[inside]], depth[ray[inside], face[inside]]
        owners[group][hit[distance > depths[group][hit]]] = card
        np.maximum.at(depths[group], hit, distance)

    report = {}
    for key in ('body', 'breakup'):
        overlap = (depths['crown'] > 0.) & (depths[key] > 0.)
        gaps = depths['crown'][overlap] - depths[key][overlap]
        reversed_ids, counts = np.unique(owners[key][overlap][gaps < 0.], return_counts=True)
        worst = [dict(card=int(reversed_ids[i]), feature=int(ranges[reversed_ids[i]]['feature_role']),
                      rays=int(counts[i])) for i in np.argsort(-counts)[:5]]
        report[key] = dict(rays=int(gaps.size), reversed=int(np.count_nonzero(gaps < 0.)),
                           worst_cards=worst, min_gap=float(gaps.min()) if gaps.size else None,
                           outside_pct=100.*float(np.mean(gaps > 0.)) if gaps.size else None,
                           median_gap=float(np.median(gaps)) if gaps.size else None)
    return report


def _roof_intersections(triangles):
    """Two-sided finite ray segments in skull-radius units. Cache the triangle data."""
    if not len(triangles):
        return lambda samples, rays: np.zeros((len(samples), len(rays)), dtype=bool)
    a, b, c = triangles.transpose(1, 0, 2)
    e1, e2 = b - a, c - a
    normal = np.cross(e1, e2)
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)

    def intersect(samples, rays):
        origins = samples[:, None, :] + .006*rays
        ends = origins + .8*rays
        # Cull by the swept launch edge before forming the ray/face pairs.
        lower = np.minimum(origins, ends).min(axis=(0, 1))
        upper = np.maximum(origins, ends).max(axis=(0, 1))
        ids = np.flatnonzero(np.all((hi >= lower) & (lo <= upper), axis=1))
        if not len(ids):
            return np.zeros(origins.shape[:2], dtype=bool)
        h = np.cross(rays[:, None], e2[ids])
        det = np.einsum('rti,ti->rt', h, e1[ids])
        valid = np.abs(det) > 1e-12*np.linalg.norm(normal[ids], axis=1)
        inv = np.divide(1., det, out=np.zeros_like(det), where=valid)
        d = origins[:, :, None] - a[ids]
        u = np.einsum('srti,rti->srt', d, h)*inv
        q = np.cross(d, e1[ids])
        v = np.einsum('srti,ri->srt', q, rays)*inv
        t = np.einsum('srti,ti->srt', q, e2[ids])*inv
        return np.any(valid & (u >= 0.) & (v >= 0.) & (u+v <= 1.) & (t >= 0.) & (t <= .8), axis=2)

    return intersect


def shoulder_root_exposure(result):
    """Trace the actual launch edge, including both wings outside the shingle annulus."""

    rig = result['motion_rig']
    r = float(rig['skull_radius'])
    pos = (result['vertices'].astype(np.float64) - rig['head_center']) / r
    records = result['card_ranges']
    roof, direct, candidates = set(), set(), {}
    roots = {}
    for i, rec in enumerate(records):
        feature = int(rec['feature_role'])
        if rec['layer_role'] != abi.AH_CARD_LAYER_BODY or feature in (5, 7, 9):
            continue
        guide = rig['guides'][rec['structural_lock_id']]
        emergence = int(guide['emergence_index'])
        if (guide['group_kind'] == abi.AH_CARD_MOTION_TAIL and
                0 <= int(guide['throat_index']) <= emergence):
            continue  # The outgoing tail begins at its measured collar.
        start, count = int(rec['first_vertex']), int(rec['vertex_count'])
        cols = 2 if int(rec['index_count']) == (count // 2 - 1)*6 else 3
        rows = pos[start:start+count].reshape(-1, cols, 3)
        root = rows[0].mean(axis=0)
        lat = normalized(rows.mean(axis=1) / rig['head_radii'])[:, 2]
        roots[i] = root
        if (lat[0] >= .84 and feature != 6) or (feature == 0 and rec['tip_archetype'] == 0):
            roof.add(i)
        elif root[2] > .30:
            candidates[i] = rows
            if emergence <= 1 and feature in (0, 1, 2):
                direct.add(i)

    # True part endpoints can dip below the latitude cutoff. Follow the
    # connected seam of directly pinned roots from the high part. A hidden
    # route down the shoulder or an isolated lateral start cannot seed it.
    frontier = list(roof)
    while frontier and direct:
        i = frontier.pop()
        neighbours = {j for j in direct if np.linalg.norm(roots[i] - roots[j]) < .11}
        direct -= neighbours
        roof.update(neighbours)
        frontier.extend(neighbours)
    faces = []
    for i in sorted(roof):
        rec = records[i]
        start, n = int(rec['first_index']) // 3, int(rec['index_count']) // 3
        faces.extend(result['indices'][start:start+n].tolist())
    cover = _roof_intersections(pos[np.asarray(faces, dtype=np.intp).reshape(-1, 3)])
    exposed, checked = [], 0
    for i, rows in candidates.items():
        if i in roof:
            continue
        checked += 1
        root = roots[i]
        edge = rows[0]
        radial = normalized(root)
        side = normalized(np.array([root[0], root[1], 0.]))
        across = np.array([-side[1], side[0], 0.])
        rays = [radial, np.array([0., 0., 1.])]
        for elevation in np.radians([36., 62.]):
            for yaw in np.radians([-60., 0., 60.]):
                ray = np.cos(elevation)*(side*np.cos(yaw) + across*np.sin(yaw))
                ray[2] = np.sin(elevation)
                rays.append(ray)
        samples = np.vstack((edge, .5*(edge[:-1]+edge[1:])))
        gaps = np.count_nonzero(~cover(samples, np.asarray(rays)))
        width = np.linalg.norm(rows[:, -1] - rows[:, 0], axis=1)
        if gaps or width[0] > .30*width.max():
            exposed.append(dict(card=int(i), feature=int(records[i]['feature_role']), misses=int(gaps),
                                z_R=float(root[2]), radius_R=float(np.linalg.norm(root)),
                                width_R=float(width[0]), width_fraction=float(width[0]/width.max())))
    return dict(checked=checked, roof_cards=len(roof), exposed=len(exposed), examples=exposed[:12])


def assert_crown_shingles(test, report):
    # A continuous crown can reach the hem outside the shingle annulus.
    # assert_crown_alpha checks support independently. Every actual overlap
    # counts, including samples too small to tolerate even one inversion.
    for layer, sample in report.items():
        if sample['rays']:
            test.assertGreaterEqual(sample['outside_pct'], 98., f'Side {layer} covers crown BODY: {sample}')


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


def ribbon_redundancy_metrics(result):
    """Compare full-arc samples and keep Batch 1's original duplicate gate for A/B runs."""
    pos, ranges = result['vertices'], result['card_ranges']
    motion = result['motion_rig']
    radius = float(max(motion['head_radii']))
    cell = .18 * radius
    records, stack = [], {}
    for card, rec in enumerate(ranges):
        first, count = int(rec['first_vertex']), int(rec['vertex_count'])
        columns = 2 if int(rec['index_count']) == (count // 2 - 1) * 6 else 3
        rows = pos[first:first + count].reshape(-1, columns, 3)
        centers = rows.mean(axis=1)
        span = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        arc = np.r_[0., np.cumsum(span, dtype=np.float64)]
        stations = np.linspace(0., arc[-1], 9)
        samples = np.column_stack([np.interp(stations, arc, v) for v in centers.T])
        tangent = normalized(centers[-1] - centers[0])
        width = float(np.median(np.linalg.norm(rows[:, -1] - rows[:, 0], axis=1)))
        role = int(rec['layer_role'])
        # The previous stride could omit the entire second half of a 17-row card.
        legacy = centers[::max(1, len(centers) // 9)][:9]
        records.append((samples, tangent, width, role, legacy))
        for xyz in np.floor((samples - motion['head_center']) / cell).astype(int):
            stack.setdefault((tuple(xyz), role), set()).add(card)

    def duplicates(legacy):
        duplicate, by_layer = set(), {}
        for i, (samples, tangent, width, role, old) in enumerate(records):
            for j in range(i):
                other, ot, ow, ol, other_old = records[j]
                # Batch 1 grouped LINING with BREAKUP. Preserve that comparison
                # only for the baseline. The aligned metric has four distinct roles.
                same = min(role, 2) == min(ol, 2) if legacy else role == ol
                if not same or abs(float(np.dot(tangent, ot))) <= .85:
                    continue
                p, q = (old, other_old) if legacy else (samples, other)
                distances = np.linalg.norm(p[:, None, :] - q[None, :, :], axis=2)
                matches = distances <= .50 * max(width, ow)
                # Test either containment direction for unlike-length locks.
                if matches.any(axis=1).sum() >= 6 or (not legacy and matches.any(axis=0).sum() >= 6):
                    duplicate.update((i, j))
                    key = '%d-%d' % tuple(sorted((role, ol)))
                    by_layer[key] = by_layer.get(key, 0) + 1
        return duplicate, by_layer

    duplicate, by_layer = duplicates(False)
    legacy, legacy_by_layer = duplicates(True)
    peak = {}
    if stack:
        (xyz, role), members = max(stack.items(), key=lambda item: len(item[1]))
        peak = dict(layer=role, center_over_R=((np.array(xyz) + .5) * cell / radius).tolist())
        if isinstance(ranges, np.ndarray) and 'feature_role' in ranges.dtype.names:
            features, counts = np.unique([ranges[i]['feature_role'] for i in members], return_counts=True)
            peak['features'] = {str(int(f)): int(n) for f, n in zip(features, counts)}
    return {
        'peak_stack': peak,
        'duplicate_cards_pct': 100. * len(duplicate) / max(1, len(records)),
        'duplicate_cards': len(duplicate),
        'max_stack_depth': max(map(len, stack.values()), default=0),
        'duplicate_pairs_by_layer': by_layer,
        'batch1_duplicate_cards_pct': 100. * len(legacy) / max(1, len(records)),
        'batch1_duplicate_pairs_by_layer': legacy_by_layer,
    }


def source_exterior_coverage_metrics(result, snapshot):
    from mathutils.bvhtree import BVHTree
    points = abi._view(snapshot.data.positions_xyz, snapshot.data.vertex_count, 3).copy()
    triangles = abi._view(snapshot.data.triangle_indices, snapshot.data.triangle_count, 3).copy()
    samples = np.concatenate((points, points[triangles].mean(axis=1)))
    if len(samples) > 6000:
        samples = samples[np.linspace(0, len(samples) - 1, 6000).astype(int)]
    bvh = BVHTree.FromPolygons(result['vertices'].tolist(), result['indices'].tolist(), all_triangles=True)
    distances = np.asarray([bvh.find_nearest(p)[3] for p in samples], dtype=np.float64)
    rig = result['motion_rig']
    R = float(max(rig['head_radii']))
    # Path A uses +X front. Audit the native anterior region separately, with
    # no credit for wisps or scalp lining behind the face opening.
    skull = float(rig['skull_radius'])
    x, y, z = ((samples - rig['head_center']) / skull).T
    # Keep both lobes independent. Averaging the whole mesh can hide a
    # missing ponytail behind a well-covered scalp or the other tail.
    side_support = {}
    for region, band in (('upper', z > -.18), ('lower', z < -.74)):
        for sign, side in ((-1, 'negative_y'), (1, 'positive_y')):
            lateral = sign * y
            sector = band & (lateral > 0.)
            if not np.any(sector):
                continue
            edge = sector & (lateral >= np.percentile(lateral[sector], 90))
            side_support[f'{region}_{side}'] = {
                'samples': int(edge.sum()),
                'within_0.10R_pct': 100. * float(np.mean(distances[edge] <= .10 * R)),
                'median_gap_R': float(np.median(distances[edge]) / R),
            }
    anterior = samples[(x > .32) & (np.abs(y) < .76) & (z > -.58) & (z < .98)]
    dense = [result['indices'][int(c['first_index']) // 3:(int(c['first_index']) + int(c['index_count'])) // 3]
             for c in result['card_ranges'] if c['layer_role'] in (abi.AH_CARD_LAYER_BASE, abi.AH_CARD_LAYER_BODY)]
    bang_coverage = None
    if len(anterior) and dense:
        curtain = BVHTree.FromPolygons(result['vertices'].tolist(), np.concatenate(dense).tolist(), all_triangles=True)
        bang_coverage = 100. * float(np.mean([curtain.find_nearest(p)[3] <= .024 * skull for p in anterior]))
    return {
        'outer_sides': side_support,
        'anterior_samples': len(anterior),
        'anterior_dense_within_0.024_skull_radius_pct': bang_coverage,
        'within_0.06R_pct': 100. * float(np.mean(distances <= .06 * R)),
        'within_0.10R_pct': 100. * float(np.mean(distances <= .10 * R)),
        'uncovered_samples': int(np.count_nonzero(distances > .10 * R)),
    }


def triangle_penetration_depths(a, b):
    """Minimum separating translation for each triangle pair. A coplanar sheet has zero depth."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    a, b = a - a[:, :1], b - a[:, :1]
    ea, eb = np.roll(a, -1, axis=1) - a, np.roll(b, -1, axis=1) - b
    depth = np.full(len(a), np.inf)

    def project(axis):
        scale = np.linalg.norm(axis, axis=1)
        pa = np.einsum('ijk,ik->ij', a, axis)
        pb = np.einsum('ijk,ik->ij', b, axis)
        gap = np.minimum(pa.max(1) - pb.min(1), pb.max(1) - pa.min(1))
        np.minimum(depth, np.divide(gap, scale, out=np.full_like(gap, np.inf), where=scale > 0.), out=depth)

    for edges in (ea, eb):
        project(np.cross(edges[:, 0], edges[:, 1]))
    for i in range(3):
        for j in range(3):
            project(np.cross(ea[:, i], eb[:, j]))
    return np.maximum(0., depth)


def card_interpenetration_metrics(result):
    """Exact cross-card triangle overlap counts using a spatial card hash + BVH narrow phase."""
    from mathutils.bvhtree import BVHTree
    positions, indices, ranges = result['vertices'], result['indices'], result['card_ranges']
    trees, boxes = [], []
    for rec in ranges:
        first_v, vertex_count = int(rec['first_vertex']), int(rec['vertex_count'])
        first_i, index_count = int(rec['first_index']), int(rec['index_count'])
        verts = positions[first_v:first_v + vertex_count]
        local = indices[first_i // 3:(first_i + index_count) // 3].astype(np.int32) - first_v
        trees.append(BVHTree.FromPolygons(verts.tolist(), local.tolist(), all_triangles=True))
        tri = positions[indices[first_i // 3:(first_i + index_count) // 3]]
        boxes.append((tri.reshape(-1, 3).min(axis=0), tri.reshape(-1, 3).max(axis=0)))
    low = np.min([box[0] for box in boxes], axis=0)
    high = np.max([box[1] for box in boxes], axis=0)
    cell = max(float(np.max(high - low) / 40.), 1e-5)
    buckets = {}
    for card, (lo, hi) in enumerate(boxes):
        c0 = np.floor((lo - low) / cell).astype(np.int32)
        c1 = np.floor((hi - low) / cell).astype(np.int32)
        for x in range(int(c0[0]), int(c1[0]) + 1):
            for y in range(int(c0[1]), int(c1[1]) + 1):
                for z in range(int(c0[2]), int(c1[2]) + 1):
                    buckets.setdefault((x, y, z), set()).add(card)
    candidates = set()
    for cards in buckets.values():
        cards = sorted(cards)
        candidates.update((a, b) for i, a in enumerate(cards) for b in cards[i + 1:])
    tri_pairs, tri_hits, cards_hit, card_pairs = 0, set(), set(), set()
    by_layer, hit_indices = {}, []
    body_card_pairs = 0
    for a, b in candidates:
        alo, ahi = boxes[a]
        blo, bhi = boxes[b]
        if np.any(ahi < blo) or np.any(bhi < alo):
            continue
        overlaps = trees[a].overlap(trees[b])
        if not overlaps:
            continue
        card_pairs.add((a, b))
        cards_hit.update((a, b))
        tri_pairs += len(overlaps)
        tri_hits.update((a, int(i)) for i, _ in overlaps)
        tri_hits.update((b, int(j)) for _, j in overlaps)
        layer = tuple(sorted((int(ranges[a]['layer_role']), int(ranges[b]['layer_role']))))
        by_layer['%d-%d' % layer] = by_layer.get('%d-%d' % layer, 0) + len(overlaps)
        body_card_pairs += layer == (abi.AH_CARD_LAYER_BODY, abi.AH_CARD_LAYER_BODY)
        ta, tb = int(ranges[a]['first_index']) // 3, int(ranges[b]['first_index']) // 3
        hit_indices.extend((ta + i, tb + j) for i, j in overlaps)
    radius = float(max(result['motion_rig']['head_radii']))
    # Preserve the same R convention as Path A source coverage.
    body_tri_pairs = by_layer.get('%d-%d' % (abi.AH_CARD_LAYER_BODY, abi.AH_CARD_LAYER_BODY), 0)
    depths = np.empty(tri_pairs, dtype=np.float64)
    for start in range(0, tri_pairs, 16384):
        ia, ib = np.asarray(hit_indices[start:start + 16384]).T
        depths[start:start + len(ia)] = triangle_penetration_depths(
            positions[indices[ia]], positions[indices[ib]]) / radius
    p50, p95, maximum = np.percentile(depths, [50, 95, 100]) if tri_pairs else (0., 0., 0.)
    triangles = len(indices)
    # A BODY-BODY pair can be two curls, two crown lanes or a mix. Count
    # unique incident triangles by height independently of the pair totals.
    rig = result['motion_rig']
    height = (positions[indices, 2].mean(axis=1) - rig['head_center'][2]) / rig['skull_radius']
    touched = np.zeros(triangles, dtype=bool)
    if hit_indices:
        touched[np.asarray(hit_indices).ravel()] = True
    by_height = {}
    for region, band in (('crown', height >= .4), ('shoulder', (height < .4) & (height >= -.18)),
                         ('lower', height < -.18)):
        by_height[region] = dict(triangles=int(band.sum()), intersecting=int(np.count_nonzero(touched & band)))
    # A flared shoulder is far from the axis even above the head centre.
    # Count unique incident triangles, independently of the height bands.
    xy = positions[indices, :2].mean(axis=1) - rig['head_center'][:2]
    rim = np.linalg.norm(xy, axis=1) > 1.6 * radius
    area = float(np.linalg.norm(np.cross(
        positions[indices][:, 1] - positions[indices][:, 0],
        positions[indices][:, 2] - positions[indices][:, 0]), axis=1).sum() / 2.)
    return {
        'by_height': by_height,
        'periphery': dict(triangles=int(rim.sum()), intersecting=int(np.count_nonzero(touched & rim))),
        'intersecting_tri_pairs': tri_pairs,
        'intersecting_tris_pct': 100. * len(tri_hits) / max(1, triangles),
        'cards_with_crossing_pct': 100. * len(cards_hit) / max(1, len(ranges)),
        'crossing_card_pairs': len(card_pairs),
        'total_card_area': area,
        'normalization_radius': radius,
        'total_card_area_over_R2': area / radius**2,
        'body_body_tri_pairs': body_tri_pairs,
        'body_body_tri_pair_share_pct': 100. * body_tri_pairs / max(1, tri_pairs),
        'body_body_card_pairs': body_card_pairs,
        'body_body_card_pair_share_pct': 100. * body_card_pairs / max(1, len(card_pairs)),
        'penetration_depth_R': dict(p50=float(p50), p95=float(p95), maximum=float(maximum),
                                    at_or_below_1e_6=int(np.count_nonzero(depths <= 1e-6))),
        'by_layer': by_layer,
    }

def assert_manifold_order(test, contacts, crown, cards):
    """Count each incident triangle once, independently of contact multiplicity."""
    roof = contacts['by_height']['crown']
    test.assertGreater(roof['triangles'], 0, 'No crown triangles to inspect')
    test.assertLessEqual(contacts['intersecting_tris_pct'], 13., 'Cross-card triangle coverage')
    test.assertLessEqual(100 * roof['intersecting'], 13.5 * roof['triangles'], roof)
    # A high-density net of shallow crossings may pass a triangle-only check.
    test.assertLessEqual(contacts['crossing_card_pairs'], 2 * cards, 'Too many crossing lock pairs')
    test.assertLess(contacts['cards_with_crossing_pct'], 97., 'Nearly every lock intersects a neighbour')
    lining = crown['order']['lining_outside_body']
    test.assertGreater(lining['rays'], 0, 'No overlapping crown LINING/BODY samples')
    test.assertLessEqual(100 * lining['inverted'], 2 * lining['rays'], lining)


def _percentile(values, q=50):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return float(np.percentile(finite, q)) if finite.size else None


def _card_rows(result, rec):
    first, count = int(rec['first_vertex']), int(rec['vertex_count'])
    columns = 2 if int(rec['index_count']) == (count // 2 - 1) * 6 else 3
    return result['vertices'][first:first + count].reshape(-1, columns, 3)


def full_lock_metrics(result):
    """Measure the visible cambered mesh. Hidden guide prefixes earn no length."""
    radius = float(result['motion_rig']['skull_radius'])
    lengths, aspects = [], []
    records = result['card_ranges']
    for rec in records:
        if int(rec['feature_role']) in (5, 7, 9):  # lobes, stems and coils have their own span tests
            continue
        rows = _card_rows(result, rec).astype(np.float64)
        width = np.median(np.linalg.norm(rows[:, -1] - rows[:, 0], axis=1))
        arc = np.linalg.norm(np.diff(rows.mean(axis=1), axis=0), axis=1).sum()
        lengths.append(arc / radius)
        aspects.append(arc / width if width > 0. else 0.)
    # The retained spiral has shorter buried cross-grain courses. Every
    # exposed lock needs its own bend resolution, even if the mean is high.
    segments = records['index_count'][records['feature_role'] != 9] // 12
    return dict(eligible=len(lengths), median_arc_R=float(np.median(lengths)) if lengths else 0.,
                under_resolved=int(np.count_nonzero((segments < 16) | (segments > 20))),
                short=int(np.count_nonzero(np.asarray(lengths) < .70)),
                stamps=int(np.count_nonzero(np.asarray(aspects) < 3.8)),
                cards=len(records), avg_tris_per_card=len(result['indices']) / max(1, len(records)))


def assert_full_locks(test, report, *, bob):
    test.assertGreater(report['eligible'], 0, report)
    test.assertGreaterEqual(report['median_arc_R'], .95 if bob else 1.35, report)
    test.assertLess(report['short'], min(10, .10 * report['eligible']), report)
    test.assertEqual(report['stamps'], 0, report)
    test.assertEqual(report['under_resolved'], 0, report)
    test.assertGreaterEqual(report['avg_tris_per_card'], 65., report)
    test.assertTrue(260 <= report['cards'] <= 430, report)


def lock_proportions(result):
    """One vote per card, independent of longitudinal tessellation."""
    radius = float(result['motion_rig']['skull_radius'])
    ranges = result['card_ranges']
    widths, aspects, cambers = [], [], []
    for rec in ranges:
        rows = _card_rows(result, rec)
        width = np.linalg.norm(rows[:, -1] - rows[:, 0], axis=1)
        length = np.linalg.norm(np.diff(rows.mean(axis=1), axis=0), axis=1).sum()
        median = np.median(width)
        widths.append(median / radius)
        aspects.append(length / median)
        if rows.shape[1] == 3:
            bow = rows[:, 1] - (rows[:, 0] + rows[:, 2]) * .5
            cambers.append(np.median(np.linalg.norm(bow, axis=1) / width))
        else:
            cambers.append(np.nan)
    widths, aspects, cambers = map(np.asarray, (widths, aspects, cambers))

    def summary(mask):
        n = int(mask.sum())
        return dict(cards=n, three_col_pct=100. * float(np.isfinite(cambers[mask]).mean()) if n else None,
                    width_R=_percentile(widths[mask]), width_p10_R=_percentile(widths[mask], 10),
                    width_p90_R=_percentile(widths[mask], 90), aspect=_percentile(aspects[mask]),
                    camber_over_width=_percentile(cambers[mask]))

    return dict(all=summary(np.ones(len(ranges), bool)),
                **{name: summary(ranges['layer_role'] == role)
                   for role, name in enumerate(('base', 'body', 'breakup', 'lining'))})


def _volume_band(depths, walls):
    """All distances are in skull radii. Missing rays never count as successes."""
    tiers = ('lining', 'base', 'body', 'hero')
    order = {}
    for i, j in ((1, 2), (0, 1), (0, 2), (2, 3)):
        delta = depths[:, i] - depths[:, j]
        delta = delta[np.isfinite(delta)]
        n = int(np.count_nonzero(delta > 1e-5))
        order[f'{tiers[i]}_outside_{tiers[j]}'] = dict(
            rays=len(delta), inverted=n, pct=100. * n / len(delta) if len(delta) else None,
            p95_excess_R=_percentile(delta[delta > 1e-5], 95))
    inner, outer = walls.T
    paired = np.isfinite(inner) & np.isfinite(outer) & (outer > inner)
    thickness = outer - inner
    multi = np.isfinite(depths).sum(axis=1) >= 2
    low = np.min(np.where(np.isfinite(depths), depths, np.inf), axis=1)
    high = np.max(np.where(np.isfinite(depths), depths, -np.inf), axis=1)
    matched = paired & multi
    # Bracketing the whole source with two floating cards is not occupancy.
    # Only distinct tiers whose outermost hits lie inside the same connected
    # interval buy depth. Keep zero-occupancy pairs in the denominator.
    overlap = np.maximum(0., np.minimum(high, outer) - np.maximum(low, inner))
    inside = (depths >= inner[:, None]) & (depths <= outer[:, None])
    in_low = np.min(np.where(inside, depths, np.inf), axis=1)
    in_high = np.max(np.where(inside, depths, -np.inf), axis=1)
    occupied = np.maximum(0., in_high - in_low)
    drift = depths - outer[:, None]
    return dict(rays=len(walls), order=order, paired_rays=int(paired.sum()),
                inner_R=_percentile(inner[paired]), outer_R=_percentile(outer[paired]),
                thickness_R=_percentile(thickness[paired]), multi_tier_rays=int(multi.sum()),
                span_R=_percentile((high - low)[multi]), matched_rays=int(matched.sum()),
                overlap_R=_percentile(overlap[matched]), occupied_rays=int((inside.sum(axis=1) >= 2).sum()),
                occupied_R=_percentile(occupied[paired]),
                utilization_pct=_percentile(100. * occupied[paired] / thickness[paired]),
                utilization_p90_pct=_percentile(100. * occupied[paired] / thickness[paired], 90),
                exterior_offset_R={name: dict(rays=int(np.isfinite(d).sum()), median=_percentile(d),
                                               p90=_percentile(d, 90)) for name, d in zip(tiers, drift.T)})


def radial_volume_metrics(result, source):
    """Independent Blender BVHs. Keep the last adjacent entry/exit pair, never bridge air."""
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    rig, ranges = result['motion_rig'], result['card_ranges']
    radius = float(rig['skull_radius'])
    vertices = (result['vertices'] - rig['head_center']) / radius
    triangles = result['indices']
    reach = float(np.linalg.norm(vertices, axis=1).max()) + .1
    # Hero and stray share BREAKUP. Only hero locks participate in occupied depth.
    tiles = len(result['tiles'])
    hero_end = tiles - (tiles + 2) // 4
    hero_start = hero_end - max(1, tiles // 5)
    roles = ranges['layer_role']
    hero = ((roles == abi.AH_CARD_LAYER_BREAKUP) & (tiles >= 4) &
            (ranges['tile_index'] >= hero_start) & (ranges['tile_index'] < hero_end))
    trees = []
    for mask in (roles == abi.AH_CARD_LAYER_LINING, roles == abi.AH_CARD_LAYER_BASE,
                 roles == abi.AH_CARD_LAYER_BODY, hero):
        faces = triangles[np.repeat(mask, ranges['index_count'] // 3)]
        trees.append(BVHTree.FromPolygons(vertices, faces, all_triangles=True) if len(faces) else None)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(source, depsgraph)
    inv = source.evaluated_get(depsgraph).matrix_world.inverted()
    origin = inv @ Vector(rig['head_center'])
    linear = inv.to_3x3()

    def source_walls(direction):
        local = linear @ direction
        unit = radius * local.length
        local.normalize()
        start, entry, inner, outer = origin, None, np.nan, np.nan
        for _ in range(32):
            p, normal, _, _ = tree.ray_cast(start, local)
            if p is None:
                return inner, outer
            depth = (p - origin).dot(local) / unit
            if normal.dot(local) < 0.:
                entry = depth
                inner = outer = np.nan
            else:
                outer = depth
                inner = entry if entry is not None and depth - entry > .001 else np.nan
                entry = None
            start = p + local * (1e-5 * unit)
        return np.nan, np.nan  # Truncated multi-hit ray.

    reports = {}
    for name, lo, hi in (('crown', .5, 1.), ('shoulder', 0., .5), ('lower', -.7, 0.)):
        depths = np.full((20 * 72, len(trees)), np.nan)
        walls = np.full((len(depths), 2), np.nan)
        for i in range(len(depths)):
            z = lo + (hi - lo) * (i // 72 + .5) / 20
            az = (i % 72) * (np.pi / 36)
            xy = np.sqrt(1. - z*z)
            direction = Vector((xy * np.cos(az), xy * np.sin(az), z))
            walls[i] = source_walls(direction)
            for j, card_tree in enumerate(trees):
                if card_tree is not None:
                    p = card_tree.ray_cast(direction * reach, -direction, reach)[0]
                    if p is not None:
                        depths[i, j] = p.dot(direction)
        reports[name] = _volume_band(depths, walls)
    return reports


def _wrap_steps(centers):
    """Angular sweep around the best-fit planar circle, separate from 3D tangent bends."""
    centered = centers.astype(float) - centers.mean(axis=0)
    _, axes, basis = np.linalg.svd(centered, full_matrices=False)
    if axes[1] < .05 * axes[0]:
        return np.empty(0)
    xy = centered @ basis[:2].T
    system = np.column_stack((2. * xy, np.ones(len(xy))))
    center = np.linalg.lstsq(system, dot(xy, xy), rcond=None)[0][:2]
    x, y = (xy - center).T
    return np.degrees(np.diff(np.unwrap(np.arctan2(y, x))))


def bun_wrap_metrics(result):
    """Measure long UPDO turns and look behind both wings for independent optical backing."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    records = result['card_ranges']
    updo = records['feature_role'] == 9
    if not updo.any():
        return None
    radius = float(result['motion_rig']['skull_radius'])
    owners = np.repeat(np.arange(len(records)), records['index_count'] // 3)
    ids = np.flatnonzero(updo[owners])
    triangles = result['indices'][ids]
    vertices = result['vertices']
    tree = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
    uv = result['index_uv'].reshape(-1, 3, 2)[ids]
    alpha = result['atlas_planes'][abi.AH_CARD_V2_ALBEDO_ALPHA_SRGB]['pixels'][..., 3] / 255.
    h, w = alpha.shape

    def backing(point, outward, card):
        # Start slightly above the wing to allow for numerical error. Ignore
        # the entire source card, including a return on its far side.
        direction = -Vector(outward)
        start = Vector(point) - direction * (.001 * radius)
        remaining = .35 * radius
        geometric = False
        for _ in range(24):
            hit, _, face, distance = tree.ray_cast(start, direction, remaining)
            if hit is None:
                break
            if owners[ids[face]] != card:
                geometric = True
                a, b, c = vertices[triangles[face]].astype(float)
                u, v = np.linalg.lstsq(np.stack((b - a, c - a), axis=1), np.asarray(hit) - a, rcond=None)[0]
                x, y = np.array([1. - u - v, u, v]) @ uv[face] * [w, h] - .5
                ix, iy = np.floor([x, y]).astype(int)
                fx, fy = x - ix, y - iy
                value = np.array([1. - fy, fy]) @ alpha[iy:iy+2, ix:ix+2] @ [1. - fx, fx]
                if value >= .42:
                    return True, True
            step = 1e-5 * radius
            remaining -= distance + step
            if remaining <= 0.:
                break
            start = hit + direction * step
        return geometric, False

    turns, steps, sweeps = [], [], []
    probes = geometric = backed = longest = 0
    for card in np.flatnonzero(updo):
        rec = records[card]
        rows = _card_rows(result, rec)
        centers = rows.mean(axis=1)
        angular = _wrap_steps(centers)
        sweep = abs(float(angular.sum()))
        if sweep < 120.:  # Exclude short relief tufts and backtracking paths.
            continue
        tangent = normalized(np.diff(centers, axis=0))
        turns.extend(angle(tangent[:-1], tangent[1:]))
        steps.extend(np.abs(angular))
        sweeps.append(sweep)
        first = int(rec['first_vertex'])
        normals = result['normals'][first:first + int(rec['vertex_count'])].reshape(rows.shape)
        for side in (0, -1):
            run = 0
            for j in range(len(rows) - 1):
                edge = rows[j:j+2, side].mean(axis=0)
                center = centers[j:j+2].mean(axis=0)
                normal = normalized(normals[j:j+2, side].mean(axis=0))
                # Just beyond the edge, even a solid-ID strip cannot back itself.
                geometry, opaque = backing(edge + .08 * (edge - center), normal, card)
                probes += 1
                geometric += int(geometry)
                backed += int(opaque)
                run = 0 if opaque else run + 1
                longest = max(longest, run)
    return dict(updo_cards=int(updo.sum()), wraps=len(sweeps), turn_p50_deg=_percentile(turns),
                turn_p95_deg=_percentile(turns, 95), sweep_p50_deg=_percentile(sweeps),
                step_p50_deg=_percentile(steps), step_p95_deg=_percentile(steps, 95),
                seam_probes=probes, geometric_gaps=probes - geometric, optical_gaps=probes - backed,
                backed_pct=100. * backed / probes if probes else None, longest_open_run=longest)


def volumetric_metrics(result, source):
    return dict(locks=lock_proportions(result), radial=radial_volume_metrics(result, source),
                bun=bun_wrap_metrics(result))


def _spline_weights(count):
    """Endpoint-clamped cubic de Boor evaluation, four samples per span."""
    if count < 4:
        return np.eye(count)
    t = np.arange(4 * (count - 3) + 1) * .25
    i = np.minimum(t.astype(int), count - 4)
    a = np.eye(count)[i[:, None] + np.arange(4)]
    for order in range(1, 4):
        for j in range(3, order - 1, -1):
            lo = np.maximum(i + j - 3, 0)
            hi = np.minimum(i + j + 1 - order, count - 3)
            w = ((t - lo) / (hi - lo))[:, None]
            a[:, j] = (1. - w) * a[:, j-1] + w * a[:, j]
    return a[:, 3]


def _wave_descriptor(path):
    """Fixed physical falling region and fixed sample count, independent of CV density."""
    k = np.flatnonzero((path[:, 2] <= -.5) & (path[:, 2] >= -3.3))
    if len(k) < 3:
        return None
    p = path[k[0]:k[-1]+1]
    # Clip both polylines at the *same* physical planes before measuring
    # chord excess. Dropping the two straddling spans biases sparse cards
    # against dense followers and can discard a full terminal bend.
    for i, j, z in ((k[0], k[0]-1, -.5), (k[-1], k[-1]+1, -3.3)):
        if not 0 <= j < len(path) or (path[i, 2]-z)*(path[j, 2]-z) >= 0.:
            continue
        u = (z-path[i, 2])/(path[j, 2]-path[i, 2])
        contact = path[i] + u*(path[j]-path[i])
        p = np.vstack((contact, p) if j < i else (p, contact))
    if p[0, 2] - p[-1, 2] < 1.45:
        return None
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if arc[-1] < 1.8:
        return None
    q = np.column_stack([np.interp(np.linspace(0., arc[-1], 13), arc, a) for a in p.T])
    delta = np.diff(q, axis=0)
    length = np.linalg.norm(delta, axis=1)
    tangent = delta / np.maximum(length[:, None], 1e-10)
    turn = np.arccos(np.clip(dot(tangent[1:], tangent[:-1]), -1., 1.)).sum()
    radial = normalized(q[:, :2].mean(axis=0))
    residual = q - np.linspace(q[0], q[-1], len(q))
    lateral = residual[:, :2] @ [-radial[1], radial[0]]
    bend = np.diff(lateral, n=2)
    bend = bend[np.abs(bend) > .012]
    values = [length.sum()/np.linalg.norm(q[-1]-q[0])-1., turn, np.ptp(lateral),
              np.count_nonzero(bend[1:] * bend[:-1] < 0.)]
    if radial[0] < -.55:
        region = 'back'
    elif abs(radial[1]) >= .55:
        region = 'side'
    else:
        return None
    return region, path[0, 2] > .45, q, values


def _wave_groups(paths, visible):
    groups = {r + '_' + band: [] for r in ('back', 'side') for band in ('high', 'distal')}
    for path in paths:
        info = _wave_descriptor(path)
        if info is None:
            continue
        region, high, samples, values = info
        if not visible(samples):
            continue
        groups[region + '_distal'].append(values)
        if high:
            groups[region + '_high'].append(values)
    return {k: dict(n=len(a), median=np.median(a, axis=0).tolist() if a else [0.]*4)
            for k, a in groups.items()}


def _exposed_follower_metrics(snapshot, config, center, radius, visible):
    """Matching public Head Hair solve. Never use card motion rods as the reference."""
    cfg = abi.MtgSolveConfig.from_buffer_copy(config)
    cfg.strand_count = 20000
    out = abi.MtgOutputGroom(C.sizeof(abi.MtgOutputGroom), abi.MTG_ABI_VERSION)
    lib = abi.load_library()
    try:
        if lib.mtg_solve_groom(C.byref(snapshot.data), C.byref(cfg), C.byref(out)):
            raise RuntimeError(lib.mtg_last_error())
        points = (abi._view(out.points.positions_xyz, out.point_count, 3) - center) / radius
        offsets = abi._view(out.curves.offsets, out.curve_count+1).ravel()
        gather = abi._view(out.curves.scalp_gather_end, out.curve_count).ravel()
        counts = np.diff(offsets)
        ids = np.arange(out.stats.guide_curve_count, out.curve_count)

        def curves():
            for n in np.unique(counts[ids]):
                rows = ids[counts[ids] == n]
                weights = _spline_weights(n)
                for start in range(0, len(rows), 512):
                    batch = rows[start:start+512]
                    cv = points[offsets[batch, None] + np.arange(n)]
                    for q, control, j in zip(weights @ cv, cv, gather[batch]):
                        first = np.argmin(np.sum((q[:4*(j+2)+1]-control[j])**2, axis=1))
                        yield q[first:]
        return _wave_groups(curves(), visible)
    finally:
        lib.mtg_free_groom(C.byref(out))


def exposed_pigment(result, snapshot, source):
    """Compare registered exterior swatches under uniform white light."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    data = snapshot.data
    # The GLB fixtures carry one triangular, UV-textured primitive.
    if (data.material_count != 1 or not data.materials[0].base_color or
            data.triangle_count != len(source.data.polygons)):
        raise AssertionError('Expected an indexed, triangulated texture reference')
    tex = data.materials[0].base_color.contents
    image = abi._view(tex.pixels_rgba, tex.width * tex.height, 4).reshape(tex.height, tex.width, 4)
    uv = abi._view(data.triangle_uv, data.triangle_count*3, 2).reshape(-1, 3, 2)
    pos = abi._view(data.positions_xyz, data.vertex_count, 3)
    tri = abi._view(data.triangle_indices, data.triangle_count, 3)
    rig = result['motion_rig']
    center, radius = rig['head_center'], rig['skull_radius']
    verts = result['vertices']
    cards = BVHTree.FromPolygons(verts, result['indices'], all_triangles=True)
    inv = source.matrix_world.inverted()
    hits = []
    for direction in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [-.8, .6, 0], [-.8, -.6, 0]):
        side = np.cross(direction, [0, 0, 1])
        ray = Vector(-np.array(direction))
        for z in np.arange(-3., 1.6, .08):
            for u in np.arange(-1.7, 1.7, .08):
                p = Vector(center+radius*(np.array(direction)*5.+side*u+[0., 0., z]))
                ok, h, _, i = source.ray_cast(inv @ p, inv.to_3x3() @ ray)
                if not ok:
                    continue
                q, _, j, _ = cards.ray_cast(p, ray)
                point = source.matrix_world @ h
                # Looking through the opening at a posterior return measures
                # cavity lighting. Check that population independently below.
                if direction[0] > 0 and point.x < center[0] and abs(u) < 1. and z < .4:
                    continue
                if q and (q-point).length < .14*radius:
                    hits.append((point[:], i, q[:], j, direction[0] <= 0 and -.5 <= u <= .5 and -1.8 < z < .28))

    def weights(p, a):
        x, y, z = a.transpose(1, 0, 2).astype(float)
        n = np.cross(y-x, z-x)
        n /= np.maximum(dot(n, n)[:, None], 1e-24)
        u, v = dot(n, np.cross(p-x, z-x)), dot(n, np.cross(y-x, p-x))
        return np.stack([1.-u-v, u, v], axis=1)

    if not hits:
        raise AssertionError('No registered exterior samples for the albedo comparison')
    p, i, q, j, lower = map(np.asarray, zip(*hits))
    st = np.einsum('ij,ijk->ik', weights(p, pos[tri[i]]), uv[i])
    xy = st * [tex.width, tex.height] - .5
    ix, iy = np.floor(xy).astype(int).T
    a, b = (xy % 1.).T
    rgb = np.zeros((len(i), 3))
    for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
        sample = image[(iy+dy) % tex.height, (ix+dx) % tex.width, :3]
        if tex.encoding == 1:
            sample = np.where(sample <= .04045, sample/12.92, ((sample+.055)/1.055)**2.4)
        rgb += sample * ((a if dx else 1.-a)*(b if dy else 1.-b))[:, None]
    indices = result['indices'][j]
    out = np.einsum('ij,ijk->ik', weights(q, verts[indices]), result['colors'][indices, :3])
    y = np.array([.2126, .7152, .0722])
    # Integrate each card's own alpha-weighted linear tile multiplier.
    rgba = result['atlas_planes'][abi.AH_CARD_V2_ALBEDO_ALPHA_SRGB]['pixels']
    h, w = rgba.shape[:2]
    scale = []
    for t in result['tiles']:
        x0, x1 = [int(t[k]*w) for k in ('u0', 'u1')]
        y0, y1 = [int(t[k]*h) for k in ('v0', 'v1')]
        px = rgba[y0:y1+1, x0:x1+1].astype(float) / 255.
        scale.append(np.average(((px[..., 0]+.055)/1.055)**2.4, weights=px[..., 3]))
    ranges = result['card_ranges']
    tile = np.repeat(ranges['tile_index'], ranges['index_count']//3)[j]
    return dict(samples=len(i), linear_ratio=float(np.sum((out@y)*np.asarray(scale)[tile])/np.sum(rgb@y)),
                shell=swatch_error(rgb, out, lower))


def swatch_error(reference, actual, lower):
    """Measure unlit pigment separately from the atlas and from missing geometry."""
    y = np.array([.2126, .7152, .0722])
    ref, fit = reference @ y, actual @ y
    mask = lower & (ref > .045)
    ratio = fit[mask]/ref[mask]
    chroma = lambda a: a/np.maximum(a.sum(axis=1, keepdims=True), 1.e-6)
    return dict(samples=int(len(ratio)), median=float(np.median(ratio)) if len(ratio) else None,
                soot=int(np.sum(ratio < .20)),
                hue_error=float(np.median(np.abs(chroma(reference)-chroma(actual)).sum(axis=1))))


def assert_shell_pigment(test, shell):
    test.assertGreater(shell['samples'], 30, shell)
    test.assertTrue(.72 < shell['median'] < 1.35, shell)
    test.assertLess(shell['soot'], .08*shell['samples'], shell)
    test.assertLess(shell['hue_error'], .09, shell)


def lock_continuity(result, source_xyz):
    """Look for a common termination plane above an occupied side or rear skirt."""
    rig = result['motion_rig']
    center, radius = rig['head_center'], rig['skull_radius']
    xyz = (source_xyz - center) / radius

    def sector(p):
        # +X is the face. Keep the fringe out of the side/rear test.
        return np.floor(np.arctan2(p[..., 1], -p[..., 0]) * 8 / np.pi).astype(int)

    bins = sector(xyz)
    hems = {i: np.percentile(xyz[bins == i, 2], 5) for i in range(-6, 6) if np.any(bins == i)}
    tips, through = [], 0
    fringe = []
    for rec in result['card_ranges']:
        if rec['layer_role'] != abi.AH_CARD_LAYER_BODY or rec['feature_role'] in (5, 7, 9):
            continue
        path = (_card_rows(result, rec).mean(axis=1) - center) / radius
        tip = path[-1]
        if path[0, 2] < .70 or np.hypot(*tip[:2]) < .55:
            continue
        # Only full bank launches qualify. A hanging secondary strand
        # beginning at the brow cannot hide the absence of primary bangs.
        if path[0, 2] > .9 and tip[0] > .8 and abs(tip[1]) < .8 and rec['feature_role'] in (0, 1):
            fringe.append(tip.tolist())
        i = int(sector(tip))
        if hems.get(i, 0.) > -.55:
            continue
        if tip[2] < -.38:
            through += 1
        elif tip[2] < .60 and tip[2] - hems[i] > .55:
            tips.append((tip[2], i))
    # Sliding window, so a band cannot disappear on a bin boundary.
    bands = [[i for z, i in tips if z0 <= z < z0+.14] for z0, _ in tips]
    belt = max((len(b) for b in bands if len(set(b)) >= 4), default=0)
    return dict(through=through, mid_tips=len(tips), band=belt,
                fringe_through=sum(z < .21 for x, y, z in fringe),
                fringe_center=sum(z < .12 and abs(y) < .36 for x, y, z in fringe),
                fringe_cut=sum(.24 <= z < .47 for x, y, z in fringe))


def assert_lock_continuity(test, report):
    test.assertLess(report['band'], max(6, .25 * report['through']), report)


def assert_free_fringe(test, report):
    test.assertGreaterEqual(report['fringe_through'], 3, report)
    test.assertGreaterEqual(report['fringe_center'], 1, report)
    test.assertLess(report['fringe_cut'], report['fringe_through'], report)


def _rim_events(rows):
    """Rows on either side of a sharp bend or a step before the tip taper."""
    path = rows.mean(axis=1)
    delta = np.diff(path, axis=0)
    tangent = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-9)
    width = np.linalg.norm(rows[:, -1] - rows[:, 0], axis=1)
    hi, lo = np.maximum(width[1:-1], width[2:]), np.minimum(width[1:-1], width[2:])
    turn = np.sum(tangent[1:]*tangent[:-1], axis=1) < .80
    event = turn | ((lo < .58*hi) & (hi > .12))
    event[-2:] = False
    return np.r_[False, event] | np.r_[event, False]


def _rim_view(ids, spans, depth, heights, roles, features, steps):
    """Solid first hits, at .02R pitch. Measure how much of a horizontal
    section changes course over .14R, including locks hiding one another."""
    live = (ids >= 0) & (depth > .45) & ~np.isin(features[ids], (5, 7, 9))
    primary = live & (heights[ids] > .70) & np.isin(
        roles[ids], (abi.AH_CARD_LAYER_BODY, abi.AH_CARD_LAYER_BREAKUP))
    handoff = primary[:-7] & live[7:] & (heights[ids[7:]] < .60)
    ledge = handoff & (depth[7:] > depth[:-7] + .07)
    body = live & (roles[ids] == abi.AH_CARD_LAYER_BODY)
    launch = body & (spans == 0) & (heights[ids] < .52)
    abrupt = body & primary & steps[ids, spans]
    width = lambda mask: .02*int(mask.sum(axis=1).max())
    return dict(handoff_R=width(handoff), ledge_R=width(ledge),
                launch_R=width(launch), step_R=width(abrupt))


def frontal_rim_metrics(result):
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    rig, records = result['motion_rig'], result['card_ranges']
    xyz = (result['vertices'].astype(float) - rig['head_center']) / rig['skull_radius']
    tree = BVHTree.FromPolygons(xyz, result['indices'], all_triangles=True)
    owner = np.repeat(np.arange(len(records)), records['index_count']//3)
    # Each interval has four triangles on the three-column cambered ribbon.
    local = (np.arange(len(owner)) - records['first_index'][owner]//3)//4
    heights = np.empty(len(records))
    steps = np.zeros((len(records), 1+int(local.max())), bool)
    for i, rec in enumerate(records):
        a, n = int(rec['first_vertex']), int(rec['vertex_count'])
        rows = xyz[a:a+n].reshape(-1, 3, 3)
        heights[i] = rows[0, :, 2].mean()
        steps[i, :len(rows)-1] = _rim_events(rows)
    report = {}
    for name, angle in (('front', 0.), ('front34', 35.), ('opposite34', -35.)):
        yaw, el = np.radians([angle, 10. if angle else 6.])
        right = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        look = np.array([right[1]*np.cos(el), -right[0]*np.cos(el), np.sin(el)])
        up = np.cross(look, right)
        z, x = np.mgrid[41:-30:-1, -60:61]*.02
        origins = x[..., None]*right + z[..., None]*up + 6.*look
        ids = np.full(x.shape, -1, int)
        spans = np.zeros_like(ids)
        depth = np.full(x.shape, -np.inf)
        ray = Vector(-look)
        for k, point in enumerate(origins.reshape(-1, 3)):
            _, _, face, distance = tree.ray_cast(Vector(point), ray)
            if face is not None:
                ids.flat[k], spans.flat[k], depth.flat[k] = owner[face], local[face], 6.-distance
        report[name] = _rim_view(ids, spans, depth, heights, records['layer_role'],
                                 records['feature_role'], steps)
    return report


def assert_frontal_rim(test, report):
    # The scan spans 2.4R. A few isolated tips are expected, an entire
    # forehead changing layers at one level is a visible wig-cap seam.
    for view, row in report.items():
        test.assertLess(row['handoff_R'], .90, (view, row))
        test.assertLess(row['ledge_R'], .60, (view, row))
        test.assertLess(row['launch_R'], .38, (view, row))
        test.assertLess(row['step_R'], .48, (view, row))


def forehead_backing(tree, roles):
    """Test the interior of the projected face opening on the *solid* mesh.
    The source may have a recessed cavity wall. A source hit there cannot
    excuse a transverse card in front of it. Ignore the remote back wall."""
    from mathutils import Vector
    report = {}
    slope, front_z = np.sin(np.radians(6.)), np.cos(np.radians(6.))
    for view, yaw in (('front', 0.), ('front34', 35.), ('opposite34', -35.)):
        az, el = np.radians([yaw, 10. if yaw else 6.])
        right = np.array([-np.sin(az), np.cos(az), 0.])
        look = np.array([right[1]*np.cos(el), -right[0]*np.cos(el), np.sin(el)])
        up = np.cross(look, right)
        ray = Vector(-look)
        # Score the same 3D corridor in all three views. Project the near
        # wall of the tunnel, then use the actual hit to reject temple hair.
        center = np.array([.88, 0., 0.]) @ right
        mask = np.zeros((81, 109), bool)
        for j, z in enumerate(np.arange(-8, 73)*.01):
            for i, x in enumerate(center + np.arange(-54, 55)*.01):
                hit, _, face, _ = tree.ray_cast(Vector(6.*look+z*up+x*right), ray)
                if hit is None or hit.x <= .32 or abs(hit.y) > .201:
                    continue
                elevation = hit.z*front_z - hit.x*slope
                if .039 <= elevation <= .661:
                    mask[j, i] = roles[face] in (abi.AH_CARD_LAYER_BASE, abi.AH_CARD_LAYER_LINING)
        report[view] = backing_footprint(mask)
    return report


def backing_footprint(mask):
    # Discard isolated grazing pixels. One solid span two rows high still
    # counts even if its two halves belong to different banks or layers.
    filled = mask[:-1] & mask[1:]
    return dict(span_R=.01*int(filled.sum(axis=1).max()),
                patch_R2=.0001*largest_connected_hole(filled))


def assert_forehead_backing(test, footprint):
    test.assertEqual(footprint['span_R'], 0., footprint)
    test.assertEqual(footprint['patch_R2'], 0., footprint)


def backing_visibility(result, vertices, tree, mesh_depth):
    """Solid-ID first hits, independent of atlas opacity and the optical solver."""
    from mathutils import Vector
    ranges = result['card_ranges']
    owners = np.repeat(np.arange(len(ranges)), ranges['index_count']//3)
    inner = np.isin(ranges['layer_role'], (abi.AH_CARD_LAYER_BASE, abi.AH_CARD_LAYER_LINING))
    ends = []
    for i in np.flatnonzero(inner):
        rec = ranges[i]
        a, n = int(rec['first_vertex']), int(rec['vertex_count'])
        rows = vertices[a:a+n].reshape(len(_card_rows(result, rec)), -1, 3)
        if rows[0, :, 2].mean() < .68 or not -.12 < rows[-1, :, 2].mean() < .52:
            continue
        # Just inside the last quad. A ray exactly on a mesh edge is
        # ambiguous. Test both halves so a curved lip cannot hide its ends.
        edge = .96*rows[-1] + .04*rows[-2]
        for left, right in zip(edge, edge[1:]):
            for point in np.linspace(left, right, 19):
                ends.append((i, point))
    report = {}
    for name, yaw in (('front', 0.), ('front34', .78), ('back34', 2.36)):
        right = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        look = np.array([right[1], -right[0], .105])
        look /= np.linalg.norm(look)
        up = np.cross(look, right)
        ray = Vector(-look)
        visible = []
        for i, p in ends:
            hit, _, f, _ = tree.ray_cast(Vector(p+look*5.), ray)
            if hit is not None and owners[f] == i and np.linalg.norm(p-hit) < .003:
                visible.append((round((p@right)*100), p@up))
        # A shelf can show through several neighbouring locks. Do not
        # concatenate unrelated V tips on opposite sides of the head.
        shelf = 0
        for _, z in visible:
            columns = sorted({x for x, y in visible if z <= y < z+.045})
            run = 0
            for i, x in enumerate(columns):
                run = run + 1 if i and x - columns[i-1] <= 6 else 1
                shelf = max(shelf, run)
        bridge = []
        for z in np.arange(.04, 1.41, .025):
            for x in np.arange(-.65, .651, .025):
                p = x*right + z*up
                hit, _, f, _ = tree.ray_cast(Vector(p+look*5.), ray)
                if hit is None or not inner[owners[f]]:
                    continue
                q = np.asarray(hit)
                if not (abs(q[1]) < .28 and (q[2] > .87 or q[0] > .75)):
                    continue
                if q@look > mesh_depth(p, look)+.10:
                    bridge.append((round(x*40), round(z*40)))
        # A single grazing ray next to an exposed fibre is ambiguous.
        # Require a filled footprint for evidence of a bridging sheet.
        pixels = set(bridge)
        patch = sum(all((x+dx, y+dy) in pixels for dx in (-1, 0, 1) for dy in (-1, 0, 1))
                    for x, y in pixels)  # At least .05R in both image axes.
        report[name] = dict(shelf_R=shelf/100., bridge_pixels=len(pixels), bridge_patches=patch)
    return report


def assert_backing_visibility(test, report):
    for view in ('front', 'front34', 'back34'):
        test.assertLess(report[view]['shelf_R'], .18, (view, report))
        test.assertEqual(report[view]['bridge_patches'], 0, (view, report))


def upper_contour(screen, triangles, bins, uv=None, alpha=None, inv_depth=None):
    """Intersect each vertical scanline with projected triangles, in units of R."""
    top = np.full(len(bins), -np.inf)
    for start in range(0, len(triangles), 131072):
        faces = triangles[start:start+131072]
        x = screen[faces, 0]
        lo = np.searchsorted(bins, x.min(axis=1))
        hi = np.searchsorted(bins, x.max(axis=1))
        ids = np.repeat(np.arange(len(x)), hi-lo)
        if not len(ids):
            continue
        # Enumerate only the (triangle, column) pairs that intersect.
        col = np.arange(len(ids)) + (hi - (hi-lo).cumsum())[ids]
        order = x[ids].argsort(axis=1)
        i, j, k = order.T
        u = bins[col]
        left = u < x[ids, j]
        data = screen[faces, 1:2]
        if uv is not None:
            tex = uv[start:start+len(faces)]
            if inv_depth is not None:
                w = inv_depth[faces, None]
                tex = np.concatenate((tex*w, w), axis=2)
            data = np.concatenate((data, tex), axis=2)

        def edge(a, b):
            t = (u-x[ids, a])/(x[ids, b]-x[ids, a])
            return (1.-t[:, None])*data[ids, a] + t[:, None]*data[ids, b]

        a, b = edge(i, k), edge(np.where(left, i, j), np.where(left, j, k))
        if uv is None:
            np.maximum.at(top, col, np.maximum(a[:, 0], b[:, 0]))
            continue
        # Interpolate corner UVs inside each span. Transparent triangles
        # cannot occlude the other locks behind them.
        h, w = alpha.shape
        n = np.maximum(1, np.ceil(abs(a[:, 0]-b[:, 0])/.004).astype(int))
        rows = np.repeat(np.arange(len(n)), n)
        f = (np.arange(len(rows)) + .5 + (n-n.cumsum())[rows]) / n[rows]
        samples = a[rows] + f[:, None]*(b[rows]-a[rows])
        if inv_depth is not None:
            samples[:, 1:3] /= samples[:, 3:4]
        z, x, y = samples[:, :3].T
        x, y = np.clip(x*w-.5, 0, w-1.001), np.clip(y*h-.5, 0, h-1.001)
        i, j = x.astype(int), y.astype(int)
        x, y = x-i, y-j
        opacity = ((1.-y)*((1.-x)*alpha[j, i]+x*alpha[j, i+1]) +
                   y*((1.-x)*alpha[j+1, i]+x*alpha[j+1, i+1]))
        keep = opacity >= .42
        np.maximum.at(top, col[rows[keep]], z[keep])
    return top


CROWN_VIEWS = {'front': (0., 6.), 'front34': (35., 10.), 'crown': (35., 56.)}
CROWN_BINS = np.arange(-85, 86)*.01
ARCH_VIEWS = {'front': CROWN_VIEWS['front'], 'left': (32., 10.), 'right': (-32., 10.)}


def arch_wings(ref, fit):
    """Trace the opaque outline, including any backing seen behind the saddle."""
    y = CROWN_BINS[3:-3]
    a, b = (np.convolve(row, np.ones(7)/7., mode='valid') for row in (ref, fit))
    candidates = []
    for k in np.flatnonzero(abs(y) <= .34):
        left = k-48 + np.argmax(a[k-48:k-9])
        right = k+10 + np.argmax(a[k+10:k+49])
        candidates.append((min(a[left], a[right])-a[k], left, k, right))
    depth, left, k, right = max(candidates)
    floor = b[k-5:k+6].min()
    lips = [float(b[i-5:i+6].max()-floor) for i in (left, right)]
    relief = [float(a[i]-a[k]) for i in (left, right)]
    # At each height below a source crest measure outward reach, separately
    # on each bank. A single high wisp cannot supply the full rolling shoulder.
    reach = []
    for side in (-1, 1):
        span = y*side >= 0.
        levels = a[span].max() - np.arange(.07, .275, .025)
        def wing(h):
            return np.where(h[None, span] >= levels[:, None], abs(y[span]), 0.).max(axis=1).mean()
        reach.append(float(wing(b)/max(wing(a), .01)))
    return dict(source_R=float(depth), cleft_R=min(lips), floor_error_R=float(floor-a[k]),
                source_peaks_R=relief, peaks_R=lips,
                reach=reach)


def assert_winged_arch(test, views):
    for name in ARCH_VIEWS:
        m = views[name]['wings']
        if m['source_R'] >= .025:
            test.assertGreaterEqual(m['cleft_R'], .90*m['source_R'], (name, m))
            test.assertLessEqual(m['floor_error_R'], .018, (name, m))
        test.assertGreaterEqual(min(m['reach']), .90, (name, m))


def contour_metrics(ref, fit):
    if not np.isfinite([ref, fit]).all():
        raise AssertionError('Missing upper silhouette in a supported bin')
    y = CROWN_BINS
    error = ref-fit
    shoulder = (.25 <= abs(y)) & (abs(y) <= .75)

    def band(d):
        return dict(rmse_R=float(np.sqrt(np.mean(d*d))), deficit_p90_R=float(np.percentile(d, 90)))

    # Match *both* crests to the same source valley. Use a finite footprint
    # and allow up to .04R lateral registration error, never a global maximum.
    a, b = (np.convolve(row, np.ones(5)/5., mode='valid') for row in (ref, fit))
    relief = actual = 0.
    for j in np.flatnonzero(abs(y[2:-2]) <= .34):
        left = np.arange(max(0, j-48), j-9)
        right = np.arange(j+10, min(len(a), j+49))
        l, r = left[a[left].argmax()], right[a[right].argmax()]
        depth = min(a[l], a[r])-a[j]
        if depth > relief:
            relief = float(depth)
            peaks = [b[max(0, i-4):i+5].max() for i in (l, r)]
            actual = float(min(peaks)-b[j-4:j+5].min())
    return dict(full=band(error), shoulders=band(error[shoulder]),
                cleft_R=relief, paired_R=actual)


def shoulder_profile(ref, fit):
    """Keep opposite banks separate so excess on one cannot hide loss on the other."""
    if not np.isfinite([ref, fit]).all() or np.min(ref) <= 0.:
        raise AssertionError('Incomplete shoulder contour')
    deficit = np.maximum(ref-fit, 0.)
    return dict(source_R=float(ref.mean()), cards_R=float(fit.mean()),
                deficit_R=float(deficit.mean()), p90_R=float(np.percentile(deficit, 90)),
                excess_p90_R=float(np.percentile(fit-ref, 90)))


def assert_upper_shoulders(test, views):
    for key, camera in zip(('front', 'left', 'right'), ('front', 'front34L', 'front34R')):
        view = views[key]
        for deficit in view['perspective_deficit_R']:
            test.assertLess(deficit, .085, (camera, view))
        for side, bank in zip((-1, 1), view['upper_shoulders']):
            label = camera, side, bank
            test.assertLess(bank['deficit_R'], .025 if key == 'front' else .050, label)
            test.assertLess(bank['p90_R'], .075 if key == 'front' else .13, label)
            test.assertLessEqual(bank['excess_p90_R'], .030, label)
        wings = view['wings']
        if wings['source_R'] >= .025:
            for ref, peak in zip(wings['source_peaks_R'], wings['peaks_R']):
                test.assertGreaterEqual(peak, .65*ref, (camera, wings))


def sky_saddle(bins, ref, solid, opaque, pixel):
    """Register both shoulders and the valley on the source, before inspecting the cards."""
    if not np.isfinite([ref, solid, opaque]).all():
        raise AssertionError('Incomplete perspective skyline')
    pitch = bins[1] - bins[0]
    radius = max(1, round(2*pixel/pitch))
    kernel = np.ones(2*radius+1)/(2*radius+1)
    source, fit = (np.convolve(h, kernel, mode='same') for h in (ref, opaque))
    # The part wanders off centre in the obliques. Search for a paired
    # crest with finite support, never two unrelated global maxima.
    near, far = round(.10/pitch), round(.52/pitch)
    candidates = []
    for j in np.flatnonzero(abs(bins) <= .50):
        l = j-far + source[j-far:j-near+1].argmax()
        r = j+near + source[j+near:j+far+1].argmax()
        candidates.append((min(source[l], source[r])-source[j], l, j, r))
    depth, l, j, r = max(candidates)
    tol = max(1, round(pixel/pitch))
    floor = fit[j-tol:j+tol+1].min()
    peaks = [fit[i-tol:i+tol+1].max() for i in (l, r)]
    corridor = abs(bins-bins[j]) <= .24
    high = abs(bins) <= .72
    return dict(source_R=float(depth), paired_R=float(min(peaks)-floor),
                x_R=bins[[l, j, r]].tolist(), floor_error_R=float(floor-source[j]),
                peak_errors_R=[float(h-source[i]) for i, h in zip((l, r), peaks)],
                dome_R=float(np.max((solid-ref)[corridor])),
                excess_R=float(np.max((solid-ref)[high])),
                rmse_R=float(np.sqrt(np.mean((opaque[high]-ref[high])**2))),
                pixel_R=float(pixel))


def assert_sky_saddles(test, views):
    for key, camera in zip(ARCH_VIEWS, ('front', 'front34L', 'front34R')):
        m = views[key]['sky']
        label = camera, m
        # Even a solid backing panel hidden by alpha must clear the notch.
        test.assertLessEqual(m['dome_R'], .012, label)
        test.assertLessEqual(m['excess_R'], .025, label)
        test.assertLessEqual(m.get('envelope_rmse_R', m['rmse_R']), .035, label)
        if key == 'front' and 'center' in m:
            for surface in ('solid', 'opaque'):
                assert_center_part(test, m['center'][surface])
        # Some obliques superimpose the lips. Do not cut an artificial
        # valley where the reference resolves less than two camera pixels.
        if m['source_R'] >= 2*m['pixel_R'] and not m.get('part_overlap', False):
            test.assertLessEqual(abs(m['floor_error_R']), .025, label)
            test.assertLessEqual(max(map(abs, m['peak_errors_R'])), .030, label)
            test.assertGreaterEqual(m['paired_R'], .85*m['source_R'], label)
            test.assertLessEqual(m['paired_R'], m['source_R'] + .032, label)


def center_part(bins, contour):
    # Register the part on the anatomical midline. Searching for a local
    # minimum anywhere across the head accepts a dip above either temple.
    h = np.convolve(contour, np.ones(5)/5, mode='same')
    mid = abs(bins) <= .045
    j = np.flatnonzero(mid)[h[mid].argmin()]
    peaks, breadth = [], []
    for side in (-1, 1):
        band = (side*bins >= .10) & (side*bins <= .34)
        k = np.flatnonzero(band)[h[band].argmax()]
        peaks.append(float(h[k] - h[j]))
        breadth.append(float(np.sum(band & (h >= h[k]-.03)) * (bins[1]-bins[0])))
    return dict(rises_R=peaks, breadth_R=min(breadth), center_R=float(bins[j]),
                mid_rise_R=float(min(peaks) - (h[abs(bins) < .012].max() - h[j])))


def assert_center_part(test, m):
    test.assertGreaterEqual(min(m['rises_R']), .035, m)
    test.assertGreaterEqual(m['mid_rise_R'], .025, m)
    test.assertGreaterEqual(m['breadth_R'], .065, m)


def projected_shoulders(mesh, faces, cards, triangles, uv, alpha, screen):
    """512 px square, 55 mm lens on a 36 mm sensor, as in the review orbit."""
    center = .5*(mesh.min(axis=0)+mesh.max(axis=0))
    distance = 2.95*.5*np.linalg.norm(np.ptp(mesh, axis=0))
    pixel = 36.*distance/(512*55.)
    look = np.cross(*screen.T)
    y = np.arange(-220, 221)*.005

    def project(p):
        local = p - center
        depth = distance-local @ look
        return local @ screen * (distance/depth)[:, None] + center @ screen, 1./depth

    ref = upper_contour(project(mesh)[0], faces, y)
    projected, inv = project(cards)
    solid = upper_contour(projected, triangles, y)
    fit = upper_contour(projected, triangles, y, uv, alpha, inv)
    # Keep the existing shoulder contract on its original .01 R grid.
    shoulder = upper_contour(projected, triangles, y[::2], uv, alpha)
    deficit = [float(np.maximum(0., ref[::2][m]-shoulder[m]).mean())
               for m in (-y[::2] >= .55, y[::2] >= .55)]
    sky = sky_saddle(y, ref, solid, fit, pixel)
    # Preserve the raw scan and the maximum overshoot checks. A designed
    # recess can lower the roof only inside the physical part corridor.
    # Project its lower bound again in each orbit, including occlusion by
    # either bank. A screen-space exception would hide a missing rear dome.
    lower = mesh.copy()
    lower[:, 2] -= .13*np.maximum(0., 1.-(mesh[:, 1]/.21)**2)**2
    floor = upper_contour(project(lower)[0], faces, y)
    residual = fit - np.clip(fit, floor, ref)
    sky['envelope_rmse_R'] = float(np.sqrt(np.mean(residual[abs(y) <= .72]**2)))
    sky['part_overlap'] = bool(np.interp(sky['x_R'], y, ref-floor).max() > pixel)
    if abs(look[1]) < 1.e-5:
        sky['center'] = dict(solid=center_part(y, solid), opaque=center_part(y, fit))
    return deficit, sky


def crown_silhouettes(snapshot, center, radius, vertices, triangles, uv, alpha):
    data = snapshot.data
    xyz = (abi._view(data.positions_xyz, data.vertex_count, 3)-center)/radius
    source_faces = abi._view(data.triangle_indices, data.triangle_count, 3)
    views = {}
    for name, angles in (CROWN_VIEWS | ARCH_VIEWS).items():
        yaw, elevation = np.radians(angles)
        right = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        up = np.array([-np.cos(yaw)*np.sin(elevation), -np.sin(yaw)*np.sin(elevation), np.cos(elevation)])
        screen = np.column_stack((right, up))
        # The reference is the original mesh, including every raised lobe.
        mesh, cards = xyz @ screen, vertices @ screen
        ref = upper_contour(mesh, source_faces, CROWN_BINS)
        fit = upper_contour(cards, triangles, CROWN_BINS, uv, alpha)
        views[name] = contour_metrics(ref, fit)
        if name in ARCH_VIEWS:
            views[name]['wings'] = arch_wings(ref, fit)
            views[name]['perspective_deficit_R'], views[name]['sky'] = projected_shoulders(
                xyz, source_faces, vertices, triangles, uv, alpha, screen)
            # Exchange axes to measure horizontal distances along the full
            # projected shoulder. The older vertical contour stops at ±.85R.
            levels = np.arange(45, 106)*.01
            hits = mesh[source_faces, 1]
            region = source_faces[(hits.max(1) >= levels[0]) & (hits.min(1) <= levels[-1])]
            views[name]['upper_shoulders'] = [
                shoulder_profile(upper_contour(mesh[:, ::-1]*[1, side], region, levels),
                                 upper_contour(cards[:, ::-1]*[1, side], triangles, levels, uv, alpha))
                for side in (-1, 1)]
    return views


def assert_crown_silhouettes(test, views):
    for name in CROWN_VIEWS:
        result = views[name]
        for region in ('full', 'shoulders'):
            band = result[region]
            # At oblique incidence the same local depth error also moves
            # the outline laterally. Bound both the RMS and the missing
            # height, including a separate check on the narrower shoulders.
            rms_limit = .075 if name == 'crown' else (.050 if region == 'full' else .055)
            deficit_limit = {'front': .090, 'front34': .100, 'crown': .125}[name]
            test.assertLess(band['rmse_R'], rms_limit, (name, region, result))
            test.assertLess(band['deficit_p90_R'], deficit_limit, (name, region, result))
        # A high view sees the back of the head above the part. Check the
        # frontal cleft only where the reference actually resolves both lips.
        if name != 'crown' and result['cleft_R'] >= .03:
            test.assertGreaterEqual(result['paired_R'], .60*result['cleft_R'], (name, result))


def curved_lock_metrics(rows, records, gap, depth):
    """Compare the actual swept rails to the GLB, independent of the guide solver."""
    distances, signed, turns, excursions = [], [], [], []
    tips, spatial, distal = [], [], []
    # Find the orientation of the local ridge in the source alone. Fit a
    # line to the variations of the surface gradient across a .24R patch.
    # Removing the planar component keeps skull curvature from voting for a
    # common flow across several locks.

    def ridge(y, z):
        patch = np.array([[depth(y + a*.03, z + b*.03) for a in range(-4, 5)] for b in range(-4, 5)])
        with np.errstate(invalid='ignore'):
            dy = patch[1:-1, 2:] - patch[1:-1, :-2]
            dz = patch[2:, 1:-1] - patch[:-2, 1:-1]
        mask = np.isfinite(dy) & np.isfinite(dz) & (abs(dy) < .28) & (abs(dz) < .28)
        if mask.sum() < 15:
            return None
        grad = np.stack((dy[mask], dz[mask]))
        centered = grad - grad.mean(axis=1, keepdims=True)
        (a, b), (_, c) = centered @ centered.T
        if np.hypot(a-c, 2*b) < .24*(a + c + .002):
            return None
        angle = .5*np.arctan2(2*b, a-c)
        if abs(angle) > np.radians(66):
            return None
        # Lift the signed image tangent into the measured 3D tangent plane.
        uy, uz = np.sin(angle), -np.cos(angle)
        ux = np.median(grad[0]*uy + grad[1]*uz)/.06
        direction = np.array([ux, uy, uz])
        return angle, direction/np.linalg.norm(direction)

    for strip, rec in zip(rows, records):
        p = strip.mean(axis=1)
        if (rec['feature_role'] != 1 or rec['layer_role'] != abi.AH_CARD_LAYER_BODY or
                p[0, 2] < .85 or p[-1, 0] < .70 or abs(p[-1, 1]) > 1.16):
            continue
        spans = np.linalg.norm(strip[:, 2]-strip[:, 0], axis=1)
        # Interpolate the physical width where the connected lobe is
        # measured. The last few stations bunch up on a turning tip.
        upper = np.flatnonzero(p[:, 2] >= .64*p[-1, 2])
        j = min(int(upper[-1]), len(p)-2)
        f = np.clip((p[j, 2]-.64*p[-1, 2])/max(1.e-6, p[j, 2]-p[j+1, 2]), 0., 1.)
        tips.append([*p[-1], spans[-5], (1.-f)*spans[j]+f*spans[j+1]])
        mask = (p[:, 0] > .78) & (abs(p[:, 1]) < .90) & (p[:, 2] < .88) & (p[:, 2] > -1.15)
        for section in strip[mask]:
            distances.append([gap(point) for point in section])
        if mask.sum() < 4:
            continue
        d = np.gradient(p, axis=0)
        angle = np.arctan2(d[:, 1], -d[:, 2])
        turns.append(np.ptp(np.unwrap(angle[mask])))
        excursions.append(np.ptp(p[mask, 1]))
        for i in np.flatnonzero(mask & (d[:, 2] < -.015)):
            ref = ridge(*p[i, 1:])
            if ref is not None:
                signed.append((ref[0], angle[i]))
                if i >= .60*(len(p)-1):
                    distal.append(signed[-1])
                cosine = np.dot(d[i], ref[1])/np.linalg.norm(d[i])
                spatial.append(np.arccos(np.clip(cosine, -1., 1.)))
    if not distances or not signed:
        raise AssertionError('No measurable frontal lock on the original shell')
    ref, actual = np.degrees(signed).T
    salient = abs(ref) > 12.
    distal_angles = np.degrees(distal) if distal else np.zeros((1, 2))
    return dict(samples=len(signed), rows=len(distances),
                distal_samples=len(distal),
                distal_p90_deg=np.percentile(abs(distal_angles), 90, axis=0).tolist(),
                median_R=float(np.median(distances)),
                within_tolerance=float(np.mean(np.asarray(distances) < .015)),
                outside_count=int(np.count_nonzero(np.asarray(distances) >= .015)),
                tangent_p95_deg=float(np.percentile(np.degrees(spatial), 95)),
                signed_angle_range_deg=np.percentile(actual, [5, 95]).tolist(),
                tangent_3d_deg=float(np.degrees(np.median(spatial))),
                rail_median_R=np.median(distances, axis=0).tolist(),
                p90_R=float(np.percentile(distances, 90)), maximum_R=float(np.max(distances)),
                tangent_mae_deg=float(np.mean(abs(ref-actual))),
                signed_agreement=float(np.mean(ref[salient]*actual[salient] > 0)) if salient.any() else 0.,
                sweep_R=float(np.median(excursions)), turn_deg=float(np.degrees(np.median(turns))),
                sweep_p90_deg=float(np.percentile(abs(actual), 90)),
                source_p90_deg=float(np.percentile(abs(ref), 90)), tips=np.asarray(tips).tolist())


def plume_metrics(src, tips, front_depth=None):
    """Locate the physical central plume in the source before examining the cards."""
    center = src[(src[:, 0] > .72) & (abs(src[:, 1]) < .24)]
    if not len(center):
        raise AssertionError('Missing source plume')
    peak = center[np.argmin(center[:, 2])]
    tips = np.asarray([p for p in tips if abs(p[1]) < .58])
    if not len(tips):
        raise AssertionError('Missing central blade')
    hero = tips[np.argmin(tips[:, 2])]
    sides = []
    for sign in (-1, 1):
        # The height step belongs to the flanks outside the hero plume.
        flank = tips[(tips[:, 1]-hero[1])*sign > .12]
        if not len(flank):
            raise AssertionError('Missing flank next to the central plume')
        sides.append(float(np.median(flank[:, 2]) - hero[2]))
    # Use a connected transverse run above the original tip. A large
    # width ratio against tiny neighbours alone cannot certify the lobe.
    left, right = peak[1]-.12, peak[1]+.12
    if front_depth is not None:
        height = .64*peak[2]
        y = np.arange(-60, 61)*.01
        full = np.array([front_depth(u, height) > .80 for u in y])
        runs = np.split(np.flatnonzero(full), np.flatnonzero(np.diff(np.flatnonzero(full)) > 1)+1)
        runs = [idx for idx in runs if len(idx) and y[idx[0]]-.04 <= peak[1] <= y[idx[-1]]+.04]
        if not runs:
            raise AssertionError('No connected shoulder above the source plume')
        left, right = y[runs[0][[0, -1]]]
    # A crescent can carry its point past the edge of the mid-height
    # section. Include that terminal neighbourhood in the fork count.
    inside = ((tips[:, 1] >= left-.015) & (tips[:, 1] <= right+.025)) | (abs(tips[:, 1]-peak[1]) < .12)
    low = tips[:, 2] < peak[2]+.20
    return dict(source_yz=peak[1:].tolist(), tip_yz=hero[1:3].tolist(),
                source_width_R=float(right-left), blade_width_R=float(hero[-1]),
                lobe_tips=int(np.count_nonzero(inside & low)),
                error_R=float(np.linalg.norm(hero[1:3]-peak[1:])), steps_R=sides,
                spread_R=float(np.ptp(tips[:, 2])),
                width_ratio=float(hero[3]/max(1.e-6, np.median(tips[:, 3]))))


def assert_plume(test, plume):
    test.assertLess(plume['error_R'], min(.10, .09*abs(plume['source_yz'][1])), plume)
    test.assertGreater(min(plume['steps_R']), .08, plume)
    test.assertGreater(plume['spread_R'], .18, plume)
    test.assertGreater(plume['width_ratio'], 1.10, plume)
    test.assertEqual(plume['lobe_tips'], 1, plume)
    test.assertGreaterEqual(plume['blade_width_R'], .90*plume['source_width_R'], plume)
    test.assertLessEqual(plume['blade_width_R'], 1.10*plume['source_width_R'], plume)


def assert_curved_locks(test, flow, *, hooked=False, cupped=False):
    test.assertGreaterEqual(flow['samples'], 36, flow)
    # A continuous cup turns back into the face. The projected tangent
    # can change sign there while remaining close to the lifted 3D field.
    if not cupped:
        test.assertGreaterEqual(flow['signed_agreement'], .82, flow)
    test.assertLess(flow['tangent_mae_deg'], 21., flow)
    test.assertLess(flow['tangent_3d_deg'], 23., flow)
    test.assertGreater(flow['turn_deg'], 12., flow)
    test.assertGreater(flow['sweep_R'], .16, flow)
    test.assertGreater(flow['sweep_p90_deg'], .45*flow['source_p90_deg'], flow)
    if hooked:
        test.assertGreaterEqual(flow['sweep_p90_deg'], .72*flow['source_p90_deg'], flow)
        test.assertGreaterEqual(flow['distal_samples'], 12, flow)
        source, actual = flow['distal_p90_deg']
        test.assertGreaterEqual(actual, .72*source, flow)
    # Keep a wing lifting off the shell from being hidden by close contact
    # on the other two rails. Report the pointwise misses separately.
    test.assertLess(max(flow['rail_median_R']), .015, flow)
    test.assertLess(flow['median_R'], .015, flow)
    test.assertLessEqual(flow['p90_R'], .018, flow)
    test.assertGreater(flow['within_tolerance'], .85, flow)


def transported_frame(p, width):
    t = normalized(np.gradient(p, axis=0))
    side = normalized(width - t * dot(width, t)[:, None])
    # Minimal rotation t[i] -> t[i+1], without the turning of the
    # centreline itself being charged as cross-sectional torsion.
    axis = np.cross(t[:-1], t[1:])
    cross = np.cross(axis, side[:-1])
    carried = side[:-1]+cross+np.cross(axis, cross)/(1.+dot(t[:-1], t[1:]))[:, None]
    return side, angle(normalized(carried), side[1:])


def fringe_section(source, rows, records):
    """Estimate the continuous lower rim from source positions, without card IDs or guide tips."""
    x, y, z = source.T
    grid = np.arange(-.70, .701, .025)
    low = np.array([z[(x > .90) & (abs(y-u) < .035)].min(initial=np.inf) for u in grid])
    # A run must be wide enough for several adjacent locks. Exclude long
    # cheek returns and outliers at the lip of a parted V.
    runs = [(i, j) for i in range(len(grid)) for j in range(i+22, len(grid))
            if low[i:j+1].min() > -1.2 and low[i:j+1].max() < -.30
            and np.ptp(low[i:j+1]) < .105]
    cupped = bool(runs)
    if cupped:
        a, b = max(runs, key=lambda pair: pair[1]-pair[0])
        left, right = grid[a], grid[b]
    else:
        left, right = -.65, .65
    widths, errors, curls, ends = [], [], [], []
    for strip, rec in zip(rows, records):
        if rec['feature_role'] != 1 or rec['layer_role'] != abi.AH_CARD_LAYER_BODY:
            continue
        p = strip.mean(axis=1)
        if p[0, 2] < .85 or p[-1, 0] < .87 or not left-.05 <= p[-1, 1] <= right+.05:
            continue
        w = np.linalg.norm(strip[:, -1]-strip[:, 0], axis=1)
        widths.append(np.interp([.80, .95, 1.], np.linspace(0., 1., len(w)), w)/w.max())
        curls.append(p[len(p)//2:, 0].max()-p[-1, 0])
        ends.append(p[-1, 1])
        if cupped:
            errors.append(p[-1, 2]-np.interp(p[-1, 1], grid[a:b+1], low[a:b+1]))
    shoulder, neck, end = np.median(widths, axis=0) if widths else (0., 0., 0.)
    return dict(cupped=cupped, locks=len(ends), width80=float(shoulder), width95=float(neck),
                terminal=float(end), rim_span_R=float(right-left),
                lock_span_R=float(np.ptp(ends)) if ends else 0.,
                curl_R=float(np.median(curls)) if curls else 0.,
                overrun_R=float(max(0., -min(errors, default=0.))),
                rim_error_R=float(np.median(np.abs(errors))) if errors else 0.)


def pendant_returns(source, rows, features, knots):
    """Find the frontmost cheek tip and the brush below the last braid crossing."""
    ends, widths, bends = [], [], []
    for row, feature in zip(rows, features):
        p = row.mean(axis=1)
        if feature != 5 or p[-1, 2] >= min(knots) - .35:
            continue
        width = np.linalg.norm(row[:, -1] - row[:, 0], axis=1)
        ends.append(p[-1])
        widths.append(width[-1] / max(width.max(), 1.e-6))
        bends.append(abs(p[len(p)//2, 1]) - abs(p[-1, 1]))
    if len(ends) < 3:
        return dict(tufts=len(ends))
    ends = np.array(ends)
    side = np.sign(np.median(ends[:, 1]))
    x, y, z = source.T
    # Reject the longer, recessed temple tendril using the scan's own
    # forehead depth. No guide or output blade defines the target.
    brow = x[(x > .90) & (abs(y) < .70) & (abs(z) < .60)]
    if not len(brow):
        return dict(tufts=len(ends))
    lobe = source[(x > .86*np.percentile(brow, 80)) & (side*y > .20) & (side*y < 1.)]
    if not len(lobe):
        return dict(tufts=len(ends))
    target = lobe[np.argmin(lobe[:, 2])]
    rails = [row.mean(axis=1) for row in rows]
    p = min(rails, key=lambda path: np.linalg.norm(path[-1] - target))
    return dict(tufts=len(ends), cheek_error_R=float(np.linalg.norm(p[-1] - target)),
                cheek_return_R=float(np.max(side*(p[len(p)//2:, 1] - p[-1, 1]))),
                brush_spread_R=float(np.ptp(np.percentile(ends[:, 2], [10, 90]))),
                brush_taper=float(np.median(widths)), brush_return_R=float(np.median(bends)))


def assert_pendant_returns(test, report):
    test.assertGreaterEqual(report['tufts'], 3, report)
    test.assertIn('cheek_error_R', report)
    test.assertLess(report['cheek_error_R'], .13, report)
    test.assertGreater(report['cheek_return_R'], .10, report)
    test.assertGreater(report['brush_spread_R'], .10, report)
    test.assertLess(report['brush_taper'], .08, report)
    test.assertGreater(report['brush_return_R'], .10, report)


def assert_fringe_section(test, section):
    test.assertGreaterEqual(section['locks'], 2, section)
    test.assertGreater(section['width80'], section['terminal'], section)
    if section['cupped']:
        # A blade tapering to a needle is as wrong here as a squared-off
        # plank. Check the shoulder, hem and inward sagittal turn together.
        test.assertGreaterEqual(section['locks'], 3, section)
        test.assertGreater(section['lock_span_R'], .44*section['rim_span_R'], section)
        test.assertGreater(section['width80'], .58, section)
        test.assertGreater(section['width95'], .36, section)
        test.assertTrue(.20 < section['terminal'] < .75, section)
        test.assertLess(section['overrun_R'], .06, section)
        test.assertLess(section['rim_error_R'], .095, section)
        test.assertGreater(section['curl_R'], .045, section)
    else:
        # Judge a pointed or swept edge relative to its own shoulder. A
        # single clipped end row cannot compensate for a rectangular stem.
        test.assertLess(section['width95'], .82*section['width80'], section)
        test.assertLess(section['terminal'], .55*section['width80'], section)


def knot_peaks(z, span):
    """Find distinct broad lobes separated by a waist on both sides."""
    local = []
    for i in range(1, len(z)-1):
        window = abs(z-z[i]) < .10
        if span[i] < span[window].max() or span[i] <= .12:
            continue
        left = span[(z >= z[i]-.28) & (z < z[i])]
        right = span[(z <= z[i]+.28) & (z > z[i])]
        if min(len(left), len(right)) and span[i]-max(left.min(), right.min()) > .014:
            local.append(i)
    peaks = []
    for i in sorted(local, key=lambda j: -span[j]):
        if all(abs(z[i]-z[j]) > .20 for j in peaks):
            peaks.append(i)
    return sorted(float(z[i]) for i in peaks)


def plait_profile(plies):
    """Sample transverse plies across independent height slices, including chunk boundaries."""
    if not plies:
        return []
    lo = min(a[-1, :, 2].mean() for a in plies)
    hi = max(a[0, :, 2].mean() for a in plies)
    z = np.arange(lo, hi, .025)
    widths = []
    for a in plies:
        p = a.mean(axis=1)
        w = np.linalg.norm(a[:, -1]-a[:, 0], axis=1)
        order = p[:, 2].argsort()
        widths.append(np.interp(z, p[order, 2], w[order], left=np.nan, right=np.nan))
    values = np.asarray(widths)
    valid = np.isfinite(values).sum(axis=0) >= 3
    return knot_peaks(z[valid], np.nanmedian(values[:, valid], axis=0)) if valid.any() else []


def depth_courses(rows, records, colors, *, waves):
    """Match each inner spine to a monotone interval of an outer lock in physical space.

    Align heights and their derivatives independently of the radial offset.
    Then measure radial order, transverse stagger and pigment on the same
    interval. A coincident duplicate, a flat wall and a dark stripe all fail.
    """
    outer, inner = [], []
    for i, (strip, rec) in enumerate(zip(rows, records)):
        p = strip.mean(axis=1)
        if not waves and rec['feature_role'] != 1:
            continue
        start = int(rec['first_vertex'])
        rgb = colors[start:start+strip.shape[0]*strip.shape[1], :3].reshape(strip.shape)
        if rec['layer_role'] == abi.AH_CARD_LAYER_BODY:
            outer.append((i, p, rgb))
        elif rec['layer_role'] in (abi.AH_CARD_LAYER_LINING, abi.AH_CARD_LAYER_BASE):
            inner.append((i, p, rgb))
    matched = []
    for i, p, rgb in inner:
        if p[0, 2]-p[-1, 2] < .28:
            continue
        best = None
        for parent, path, dye in outer:
            if min(np.linalg.norm(path-p[0], axis=1)) > .24 or min(np.linalg.norm(path-p[-1], axis=1)) > .24:
                continue
            # Search sub-arcs of the measured outer course, not role order
            # or hardwired station indices from the mesher.
            u = np.linspace(0., len(path)-1, 201)
            h = np.interp(u, np.arange(len(path)), path[:, 2])
            a, b = np.flatnonzero(abs(h-p[0, 2]) < .035), np.flatnonzero(abs(h-p[-1, 2]) < .035)
            if not len(a) or not len(b):
                continue
            lo, hi = np.meshgrid(a, b)
            pairs = hi-lo > 65
            if not pairs.any():
                continue
            s = np.linspace(u[lo[pairs]], u[hi[pairs]], len(p), axis=1)
            dz = np.interp(s, np.arange(len(path)), path[:, 2])-p[:, 2]
            fit = np.mean(dz**2, axis=1)
            j = int(np.argmin(fit))
            if fit[j] > .018**2:
                continue
            idx = s[j]
            q = np.stack([np.interp(idx, np.arange(len(path)), col) for col in path.T], axis=1)
            if waves:
                r = np.linalg.norm(q[:, :2], axis=1)
                depth = r-np.linalg.norm(p[:, :2], axis=1)
                phase = (q[:, 0]*p[:, 1]-q[:, 1]*p[:, 0])/np.maximum(r, .001)
                near, far = .025, .15
            else:
                depth, phase = q[:, 0]-p[:, 0], p[:, 1]-q[:, 1]
                near, far = .016, .043
            if np.mean((depth > near) & (depth < far)) < .80 or abs(np.median(np.sign(phase))) < .5:
                continue
            offset = float(np.median(abs(phase)))
            if not .013 < offset < .17:
                continue
            score = np.sqrt(fit[j]) + np.std(depth) + .25*np.std(phase)
            if best is not None and score >= best[0]:
                continue
            mid = slice(2, -2)
            pigment = np.median(rgb[mid].mean(axis=1), axis=0)
            base = np.median(dye[np.rint(idx[mid]).astype(int)].mean(axis=1), axis=0)
            luma = np.array([.2126, .7152, .0722])
            best = score, dict(card=i, parent=parent, depth_R=float(np.median(depth)),
                               phase_R=offset, span_R=float(np.ptp(p[:, 2])),
                               arch=bool(p[0, 2] > .65 and p[0, 0] > .20 and abs(p[0, 1]) < .70),
                               warm=bool(pigment[0] > pigment[1] > pigment[2]),
                               relative_luma=float((pigment @ luma)/max(.001, base @ luma)))
        if best is not None:
            matched.append(best[1])
    return matched


def assert_depth_courses(test, courses, *, waves):
    if not waves:
        test.assertTrue(any(.021 <= a['depth_R'] <= .037 and .30 < a['relative_luma'] < 1.35
                            for a in courses), courses)
        return
    # The positions establish depth order. Both returns inherit the warm
    # source pigment. A two-sided return must also work as an outer sheet.
    pairs = [(a, b) for a in courses for b in courses if a['parent'] == b['parent']
             and .033 <= a['depth_R'] <= .078 and .087 <= b['depth_R'] <= .145
             and a['warm'] and b['warm'] and min(a['span_R'], b['span_R']) > .65
             and .45 < a['relative_luma'] < 1.55 and .40 < b['relative_luma'] < 1.55]
    test.assertGreaterEqual(len({a['parent'] for a, b in pairs}), 2, courses)
    test.assertTrue(any(a['arch'] and a['warm'] and a['relative_luma'] > .25 for a in courses), courses)


def fringe_frames(rows, records, result=None):
    """Roll after parallel transport, and reversals of lateral curvature."""
    roll, ripple, bends, taper, neck = [], [], [], [], []
    widths, camber, fans, occlusion, tips = [], [], [], [], []
    overlap = 0
    for strip, rec in zip(rows, records):
        p = strip.mean(axis=1)
        brow = (p[:, 0] > .78) & (abs(p[:, 1]) < .63) & (p[:, 2] < .34) & (p[:, 2] > -1.05)
        if np.any(brow) and rec['layer_role'] in (abi.AH_CARD_LAYER_BODY, abi.AH_CARD_LAYER_BREAKUP):
            overlap += 1
        if (rec['feature_role'] != 1 or rec['layer_role'] != abi.AH_CARD_LAYER_BODY or
                p[0, 2] < .85 or p[-1, 0] < .70 or abs(p[-1, 1]) > 1.16):
            continue
        width = strip[:, -1]-strip[:, 0]
        side, angles = transported_frame(p, width)
        roll.extend(angles)
        tangent = normalized(np.diff(p, axis=0))
        lateral = dot(np.diff(tangent, axis=0), side[1:-1])
        ripple.extend(np.where(lateral[1:]*lateral[:-1] < 0,
                               np.minimum(abs(lateral[1:]), abs(lateral[:-1])), 0.))
        bends.extend(angle(tangent[1:], tangent[:-1]))
        w = np.linalg.norm(width, axis=1)
        taper.append(w[-1] / w.max())
        neck.append(w[-2] / w.max())
        if result is not None:
            if strip.shape[1] != 3:
                raise AssertionError('A sculpted blade needs a centre rail')
            widths.append(w.max())
            tips.append(p[-1].tolist())
            height = strip[:, 1] - .5*(strip[:, 0]+strip[:, 2])
            camber.append(np.median(np.linalg.norm(np.cross(height, width), axis=1)/w**2))
            start = int(rec['first_vertex'])
            vertices = slice(start, start+len(strip)*3)
            normals = normalized(result['normals'][vertices].reshape(strip.shape))
            fans.append(np.median(angle(normals[:, 0], normals[:, 2])))
            values = result['colors'][vertices, :3].reshape(strip.shape) @ [.2126, .7152, .0722]
            occlusion.append(np.median((values[:, 0]+values[:, 2])/np.maximum(2*values[:, 1], 1.e-8)))
    report = dict(blades=len(taper), brow_cards=overlap, roll_max_deg=float(max(roll, default=180.)),
                  turn_p95_deg=float(np.percentile(bends, 95)) if bends else 180.,
                  reversal=float(max(ripple, default=1.)), tip_ratio=float(max(taper, default=1.)),
                  neck_ratio=float(max(neck, default=1.)))
    if widths:
        report.update(width_cv=float(np.std(widths)/np.mean(widths)), width_ratio=float(max(widths)/min(widths)),
                      camber=[float(min(camber)), float(max(camber))], fan_min_deg=float(min(fans)),
                      edge_luma_ratio=float(max(occlusion)), tips=tips)
    return report


def fringe_hem(depth, pitch):
    near = depth > .85
    near[1:-1] |= near[2:] & near[:-2]
    run = near[2:] & near[1:-1] & near[:-2]
    return np.where(run.any(axis=0), run.argmax(axis=0), len(depth)-1)*pitch


def fringe_registration(source, optical, pitch, tips, up, origin, full_source=None):
    """Register both signs of the hem relief and the actual 3D blade ends."""
    ref, fit = (fringe_hem(a, pitch) for a in (source, optical))
    band = np.s_[8:-8]

    def prominence(h):
        flank = np.maximum(*(np.minimum.reduce([np.roll(h, sign*k) for k in range(2, 9)])
                             for sign in (-1, 1)))
        return np.clip(h-flank, 0., .32)

    def matched(a, b):
        target = prominence(a)[band]
        local = prominence(b)
        actual = np.maximum.reduce([np.roll(local, k) for k in range(-3, 4)])[band]
        return float(np.minimum(target, actual).sum()/max(1.e-8, target.sum()))

    error = np.minimum.reduce([np.hypot(ref-np.roll(fit, k), pitch*k) for k in range(-4, 5)])
    y = (np.arange(len(ref))-len(ref)//2)*pitch
    # Preserve the optical ROI for relief, but do not clamp a long plume
    # ending below the crop to an artificial horizontal edge.
    contour = origin + ref
    if full_source is not None:
        depth, bottom = full_source
        contour = np.where(ref == 0., bottom + fringe_hem(depth, pitch), contour)
    distance = [np.hypot(y-p[1], contour-np.dot(p, up)).min() for p in tips if abs(p[1]) < .68]
    return dict(valleys=matched(ref, fit), peaks=matched(-ref, -fit), hem_error_R=float(error[band].mean()),
                variation=float(np.std(fit[band])/max(.001, np.std(ref[band]))),
                tip_fraction=float(np.mean(np.array(distance) < .15)) if distance else 0.)


def assert_prismatic_blades(test, frame, hem, *, cupped=False):
    test.assertLessEqual(frame['roll_max_deg'], 2.53, frame)
    test.assertTrue(.12 <= frame['camber'][0] <= frame['camber'][1] <= .17, frame)
    test.assertGreater(frame['fan_min_deg'], 75., frame)
    test.assertAlmostEqual(frame['edge_luma_ratio'], 1., delta=.01, msg=frame)
    # Relative variance is ill-conditioned on a near-level brow.
    # Use the independently sampled 3D rim on those sections instead.
    if not cupped:
        test.assertGreater(frame['width_cv'], .12, frame)
        test.assertGreater(frame['width_ratio'], 1.45, frame)
        test.assertTrue(.60 < hem['variation'] < 2., hem)
    test.assertGreaterEqual(min(hem['peaks'], hem['valleys']), .65, hem)
    test.assertLess(hem['hem_error_R'], .115, hem)
    test.assertGreaterEqual(hem['tip_fraction'], .70, hem)


def crown_sections(rows, records):
    """Use the shoulders of full body locks, excluding tapers and wisps."""
    widths, cambers, banking = [], [], []
    for strip, rec in zip(rows, records):
        if rec['layer_role'] != abi.AH_CARD_LAYER_BODY or rec['feature_role'] == 7:
            continue
        p = strip.mean(axis=1)
        chord = strip[:, -1]-strip[:, 0]
        width = np.linalg.norm(chord, axis=1)
        mask = (p[:, 2] > .94) & (abs(p[:, 1]) < .84) & (width > .065)
        if not mask.any():
            continue
        rise = strip[:, 1] - .5*(strip[:, 0]+strip[:, -1])
        # Measure inclination around the local trajectory. A descending
        # tangent on the flank is not itself evidence of a banked section.
        tangent = normalized(np.gradient(p, axis=0))
        flat = normalized(np.cross(tangent, p))
        radial = np.cross(flat, tangent)
        angle = np.arctan2(abs(dot(chord, radial)), abs(dot(chord, flat)))
        banking.extend(np.degrees(angle[mask]))
        widths.extend(width[mask])
        cambers.extend(np.linalg.norm(np.cross(rise[mask], chord[mask]), axis=1)/width[mask]**2)
    if not widths:
        raise AssertionError('No full upper body sections')
    return dict(count=len(widths), width_R=float(np.median(widths)), width_p90_R=float(np.percentile(widths, 90)),
                camber=float(np.median(cambers)),
                bank_deg=float(np.median(banking)),
                banked_fraction=float(np.mean((np.array(banking) >= 25.) & (np.array(banking) <= 50.))),
                broad_sections=int(np.sum((np.array(widths) >= .125) & (np.array(widths) <= .175))),
                rolled=float(np.mean((np.array(cambers) >= .12) & (np.array(widths) <= .175))))


def assert_crown_sections(test, sections):
    test.assertGreater(sections['count'], 100, sections)
    test.assertTrue(.08 <= sections['width_R'] <= .17, sections)
    test.assertLessEqual(sections['width_p90_R'], .175, sections)
    test.assertTrue(.13 <= sections['camber'] <= .18, sections)
    test.assertGreater(sections['rolled'], .60, sections)
    test.assertGreaterEqual(sections['broad_sections'], 6, sections)
    test.assertGreaterEqual(sections['bank_deg'], 25., sections)
    test.assertLessEqual(sections['bank_deg'], 50., sections)
    test.assertGreater(sections['banked_fraction'], .40, sections)


def fringe_notches(source, optical, pitch):
    """Depth contrast between visible lips, including the negative space at the hem.

    Test actual opaque first hits, so a second opaque ribbon behind a cut in
    the first one fills the notch. A single transparent texel cannot score.
    """
    def section(a):
        # A rear-wall hit and empty space are equivalent below a blade.
        depth = np.maximum(a, .70)
        lips = np.minimum(*(np.maximum.reduce([np.roll(depth, sign*k, axis=1) for k in range(2, 6)])
                            for sign in (-1, 1)))
        relief = np.clip(lips-depth, 0., .22)
        relief[lips < .90] = 0.
        relief[:, :5] = relief[:, -5:] = 0.
        hem = fringe_hem(a, pitch)
        sides = np.maximum(*(np.minimum.reduce([np.roll(hem, sign*k) for k in range(2, 7)])
                             for sign in (-1, 1)))
        return np.minimum(relief[1:], relief[:-1]), np.clip(hem-sides, 0., .30)[6:-6]

    ref, src_v = section(source)
    fit, fit_v = section(optical)
    # Account for sampling across a slanted tip, with at most .05R drift.
    registered = fit
    for axis in (0, 1):
        registered = np.maximum.reduce([np.roll(registered, k, axis=axis) for k in range(-2, 3)])
    interior = np.s_[2:-2, 2:-2]
    matched = np.minimum(ref, registered)[interior].sum()
    return dict(samples=int((ref > .04).sum()), source_V_R=float(src_v.sum()), optical_V_R=float(fit_v.sum()),
                registered=float(matched/max(1.e-9, ref[interior].sum())),
                contrast_ratio=float(fit.sum()/max(1.e-9, ref.sum())))


def assert_sculpted_fringe(test, frame, notches, *, cupped=False):
    test.assertTrue(6 <= frame['blades'] <= 12, frame)
    test.assertLessEqual(frame['brow_cards'], 20, frame)
    test.assertLess(frame['roll_max_deg'], 5., frame)
    test.assertLess(frame['turn_p95_deg'], 26., frame)
    test.assertLess(frame['reversal'], .09, frame)
    test.assertGreater(notches['samples'], 35, notches)
    if not cupped:
        test.assertGreater(notches['registered'], .35, notches)
    test.assertTrue(.42 <= notches['contrast_ratio'] <= 1.8, notches)
    test.assertGreater(notches['optical_V_R'], .55*notches['source_V_R'], notches)


def fountain_metrics(roof, rows, records):
    """Measure adjacent crests on the visible roof AND individual continuous locks."""
    src, fit = roof.transpose(2, 0, 1)
    # A narrow dark seam or a missing triangle cannot supply relief.
    valid = (np.minimum(src, fit) > .66)
    def prominence(h):
        return h[4:-4, 4:-4] - .25*(h[:-8, 4:-4]+h[8:, 4:-4]+h[4:-4, :-8]+h[4:-4, 8:])
    support = valid[4:-4, 4:-4] & valid[:-8, 4:-4] & valid[8:, 4:-4] & valid[4:-4, :-8] & valid[4:-4, 8:]
    src_relief, fit_relief = (np.percentile(abs(prominence(np.where(valid, h, 0.))[support]), 80) if support.any() else 0.
                              for h in (src, fit))
    arches = [[], []]
    for strip, rec in zip(rows, records):
        if rec['layer_role'] not in (abi.AH_CARD_LAYER_BODY, abi.AH_CARD_LAYER_BREAKUP) or rec['feature_role'] == 7:
            continue
        p = strip.mean(axis=1)
        k = int(p[:, 2].argmax())
        if (k < 1 or abs(p[0, 1]) > .32 or p[0, 2] < .69 or p[-1, 2] > -.38 or
                np.ptp(p[:, 1]) < .45 or abs(p[k, 0]) > .96):
            continue
        up = p[k, 2]-p[0, 2]
        slope = (np.diff(p[:k+1, 2])/np.linalg.norm(np.diff(p[:k+1], axis=0), axis=1)).max()
        side = int(np.median(p[k+1:, 1]) > 0.)
        if up > max(.065, .80*src_relief) and slope > .44:
            arches[side].append((float(up), float(slope), float(p[k, 0])))
    return dict(bilateral=[len(a) for a in arches], rise_R=[max((v[0] for v in a), default=0.) for a in arches],
                slope=[max((v[1] for v in a), default=0.) for a in arches],
                stagger_R=[float(np.ptp([v[2] for v in a])) if a else 0. for a in arches],
                source_relief_R=float(src_relief), ridge_ratio=float(fit_relief/max(1e-6, src_relief)),
                support_pct=100.*float(valid.mean()))


def assert_fountain(test, fountain):
    test.assertGreater(fountain['support_pct'], 94., fountain)
    test.assertTrue(.75 <= fountain['ridge_ratio'] <= 1.55, fountain)
    test.assertGreaterEqual(min(fountain['bilateral']), 4, fountain)
    test.assertGreater(min(fountain['rise_R']), max(.11, 1.40*fountain['source_relief_R']), fountain)
    test.assertGreater(min(fountain['slope']), .75, fountain)
    test.assertGreater(min(fountain['stagger_R']), .35, fountain)


def arch_contour(depth_pair):
    """Measure the two banks independently. A max projection hides the part."""
    y = np.linspace(-.58, .58, 59)
    roof = np.array([[depth_pair(np.array([x, u, 0.]), np.array([0., 0., 1.])) for u in y]
                     for x in np.linspace(-.2, .95, 47)])
    arches = []
    for row in roof:
        # Find a source valley with elevated material on BOTH sides. Permit
        # a small transverse registration error in each of the three samples.
        best = None
        for k in np.flatnonzero(abs(y) <= .20):
            left = k-18 + np.argmax(row[k-18:k-3, 0])
            right = k+4 + np.argmax(row[k+4:k+19, 0])
            l, v, r = row[[left, k, right], 0]
            if not np.isfinite([l, v, r]).all():
                continue
            relief = min(l, r) - v
            if v < .74 or min(l, r) < .90 or relief < .045 or (best and relief <= best[0]):
                continue
            peaks = [row[i-3:i+4, 1].max() for i in (left, right)]
            trough = np.min(row[k-2:k+3, 1])
            depth = min(peaks) - trough
            # An empty ray is never evidence of a cleft.
            best = (relief, depth if np.isfinite(depth) and trough > .65 else 0.)
        if best:
            arches.append(best)
    # An oblique front projection isolates the near hairline from the rear wall.
    front = np.array([np.cos(.105), 0., np.sin(.105)])
    up = np.array([-front[2], 0., front[0]])
    z = np.arange(0., 1.12, .02)
    depths = np.array([[depth_pair(p*up + [0., u, 0.], front) for u in np.linspace(-.8, .8, 65)] for p in z])
    lip = np.where(depths > .75, z[:, None, None], 1.12).min(axis=0)
    top = np.median(lip[27:38], axis=0)
    # Use the low point of each temple, symmetric with the high
    # point of the arch. A single stray is not a contour.
    edges = np.maximum(np.percentile(lip[:10], 25, axis=0), np.percentile(lip[-10:], 25, axis=0))
    # A high arch can have the right rise relative to its own launch
    # even if the whole lock floats above the measured widow's peak.
    # Probe the projecting rim head-on, apart from the rear lining.
    seam_error = []
    for side in (-1, 1):
        heights = np.arange(32, 91)/100.
        columns = np.array([[depth_pair(np.array([0., side*u, h]), np.array([1., 0., 0.]))
                             for h in heights] for u in np.arange(.02, .12, .02)])
        roots = np.where(columns >= .87, heights[:, None], np.inf).min(axis=1)
        a, b = np.median(roots, axis=0)
        if np.isfinite(a):
            seam_error.append(float(b-a))
    ref, fit = np.asarray(arches).reshape(-1, 2).T
    return dict(sections=len(ref), relief_R=float(np.median(ref)) if len(ref) else 0.,
                paired_R=float(np.median(fit)) if len(fit) else 0.,
                retained=int(np.sum(fit >= .45*ref)), opening_R=(top-edges).tolist(),
                seam_error_R=seam_error, lip_error_R=float(np.median(abs(lip[:, 0]-lip[:, 1]))))


def curtain_arch(rows, records, center, distance, depth_pair):
    """Trace a continuous low-rooted roll on each bank, then look underneath it."""
    report = {}
    for side in (-1, 1):
        bank = []
        for i, (strip, rec) in enumerate(zip(rows, records)):
            if rec['layer_role'] not in (abi.AH_CARD_LAYER_BODY, abi.AH_CARD_LAYER_BREAKUP):
                continue
            p = strip.mean(axis=1)
            # A root may have an approach from a buried scalp pin. Start
            # measuring at the low front seam, on that same strip.
            seam = np.flatnonzero((p[:, 0] > .70) & (abs(p[:, 1]) < .16) &
                                  (p[:, 2] > .35) & (p[:, 2] < .77))
            if not len(seam):
                continue
            start = int(seam[p[seam, 2].argmin()])
            p = p[start:]
            root = p[0]
            k = int(p[:, 2].argmax())
            if k < 2 or k+3 >= len(p) or side*p[k, 1] < .10:
                continue
            peak = p[k]
            if side*(p[-1, 1]-peak[1]) < .22 or peak[2]-p[-1, 2] < .30:
                continue
            rise, forward = peak[2]-root[2], peak[0]-root[0]
            width = np.linalg.norm(strip[start+k, 0]-strip[start+k, -1])
            bank.append((rise+forward, i, k, float(width), p))
        if not bank:
            continue
        _, i, k, width, p = max(bank, key=lambda q: q[0])
        root, peak = p[0], p[k]
        views = {}
        for name, angles in ARCH_VIEWS.items():
            yaw, el = np.radians(angles)
            right = np.array([-np.sin(yaw), np.cos(yaw), 0.])
            look = np.array([np.cos(yaw)*np.cos(el), np.sin(yaw)*np.cos(el), np.sin(el)])
            up, eye = np.cross(look, right), center+distance*look
            local = p-center
            screen = (local @ np.stack((right, up), axis=1))*(distance/(distance-local @ look))[:, None]
            # Walk along the underside, including the temple-facing return.
            # Each ray sees the whole solid stack, even transparent lining.
            gaps, errors, raw, reference = [], [], [], []
            for q in p[max(1, k-2):k+5]:
                for drop in (.12, .16, .20, .24):
                    # Move down the image on the plane through the lip.
                    # Depth is relative to that plane along the optical axis.
                    target = q-up*(drop*((eye-q) @ look)/distance)
                    direction = normalized(eye-target)
                    src, hit = depth_pair(target, direction)
                    lip, scale = target @ direction, look @ direction
                    # The GLB can have a second ridge in the pocket, in
                    # front of the outer lip in an oblique view. Measure
                    # clearance to that surface on those rays. Retain the
                    # unadjusted pocket and the source for comparison.
                    actual = (lip-hit)*scale
                    source_gap = (lip-src)*scale
                    raw.append(min(.45, actual))
                    reference.append(min(.45, source_gap))
                    gaps.append(min(.45, actual + max(0., .12-source_gap)))
                    errors.append(max(0., (hit-max(src, lip-.32/scale))*scale))
            views[name] = dict(rise_R=float(screen[k, 1]-screen[0, 1]),
                               raw_pocket_R=float(np.median(raw)),
                               source_pocket_R=float(np.median(reference)),
                               pocket_R=float(np.median(gaps)),
                               clear=float(np.mean(np.array(gaps) >= .07)),
                               excess_R=float(np.percentile(errors, 80)))
        report[str(side)] = dict(card=i, root=root.tolist(), peak=peak.tolist(), width_R=width,
                                 forward_R=float(peak[0]-root[0]), rise_R=float(peak[2]-root[2]),
                                 views=views)
    return report


def assert_curtain_arch(test, report):
    test.assertEqual(set(report), {'-1', '1'}, report)
    for side, bank in report.items():
        test.assertGreaterEqual(bank['rise_R'], .20, bank)
        test.assertGreaterEqual(bank['forward_R'], .065, bank)
        test.assertGreaterEqual(bank['width_R'], .065, bank)
        for view in ARCH_VIEWS:
            m = bank['views'][view]
            label = side, view, m
            test.assertGreaterEqual(m['rise_R'], .145, label)
            test.assertGreaterEqual(m['pocket_R'], .075, label)
            test.assertGreaterEqual(m['clear'], .50, label)
            test.assertLessEqual(m['excess_R'], .085, label)


def heart_lobes(center, distance, depth_pair):
    """Compare source and solid first hits through the same 55 mm camera rays."""
    report = {}
    # Parameterize rays at forehead depth. A fixed screen-space crop would
    # move onto the temple in a three-quarter view.
    y = np.arange(-72, 73)/160.
    z = np.arange(24, 161)/160.
    plane = np.stack(np.broadcast_arrays(.92, y, z[:, None]), axis=-1)
    for name, angles in ARCH_VIEWS.items():
        az, el = np.radians(angles)
        eye = center + distance*np.array([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)])
        rays = normalized(eye-plane)
        src, fit = np.array([depth_pair(q, d) for q, d in zip(plane.reshape(-1, 3), rays.reshape(-1, 3))],
                            dtype=float).reshape(*plane.shape[:2], 2).transpose(2, 0, 1)
        origin = dot(plane, rays)
        source_x = plane[..., 0] + rays[..., 0]*(src-origin)
        card_x = plane[..., 0] + rays[..., 0]*(fit-origin)
        # Follow each column to its own first projecting lip. At grazing
        # incidence even the most forward part of the curl may fall short
        # of the brow plane. No erosion, interpolation across columns or
        # global Z cutoff at the widow's peak.
        rim = np.minimum(.90, source_x.max(axis=0)-.02)
        aperture = (source_x >= rim).cumsum(axis=0) == 0
        # The far side of a through-hole is the posterior lining. Only
        # foreground and midground geometry can bridge this opening.
        occupied = aperture & (card_x >= .20)
        delta = np.zeros_like(fit)
        np.subtract(fit, src, where=occupied, out=delta)
        sides = {}
        for side in (-1, 1):
            mask = aperture & (side*y >= 0)
            cut = mask & (delta > .10)
            sides[str(side)] = dict(rays=int(mask.sum()), crossings=int(cut.sum()),
                                    peak_R=float(np.max(delta[mask], initial=0.)),
                                    # Count unsupported fill. A registered
                                    # inner curl is hair in the source too.
                                    # Keep the independent 0.10R crossing
                                    # check on every unmodified opening ray.
                                    raw_filled=float(np.sum(mask & (card_x > .60))/max(1, mask.sum())),
                                    filled=float(np.sum(mask & (card_x > .60) &
                                                        ((source_x <= .60) | (delta > .05))) /
                                                 max(1, mask.sum())))
        report[name] = sides
    return report


def assert_heart_lobes(test, views):
    for key, camera in zip(ARCH_VIEWS, ('front', 'front34L', 'front34R')):
        banks = views[key]
        test.assertGreater(sum(v['rays'] for v in banks.values()), 400, (camera, banks))
        for side in ('-1', '1'):
            m = banks[side]
            label = camera, side, m
            if key == 'front':
                test.assertGreater(m['rays'], 200, label)
            test.assertEqual(m['crossings'], 0, label)
            if m['rays'] > 200:
                test.assertLess(m['filled'], .25, label)


def crest_frames(rows, records, curtains):
    """Measure actual settled wings from launch over the crest and into the side wave."""
    heroes = {v['card'] for v in curtains.values()}
    turns, worst, count = [], (0., -1, -1), 0
    for i, (strip, rec) in enumerate(zip(rows, records)):
        if rec['layer_role'] not in (abi.AH_CARD_LAYER_BODY, abi.AH_CARD_LAYER_BREAKUP) or rec['feature_role'] == 7:
            continue
        p = strip.astype(float).mean(axis=1)
        if i not in heroes and not np.any((p[:, 2] > .98) & (abs(p[:, 1]) < .40)):
            continue
        count += 1
        # Take derivatives on the uncut rail so the last section still
        # uses the outgoing tangent. Include the first descending return.
        end = len(p)-1 if i in heroes else min(len(p)-1, int(np.flatnonzero(p[:, 2] > .35)[-1])+1)
        _, roll = transported_frame(p, strip[:, -1]-strip[:, 0])
        roll = roll[:end]
        if not np.isfinite(roll).all():
            raise AssertionError(f'Degenerate width or tangent on crest {i}')
        j = int(roll.argmax())
        worst = max(worst, (float(roll[j]), i, j))
        along = normalized(np.diff(p[:end+1], axis=0))
        turns.extend(angle(along[:-1], along[1:]))
    return dict(locks=count, roll_max_deg=worst[0], card=worst[1], span=worst[2],
                turn_max_deg=float(max(turns, default=180.)),
                turn_p95_deg=float(np.percentile(turns, 95)) if turns else 180.)


def assert_crest_frames(test, m):
    test.assertGreater(m['locks'], 0, m)
    test.assertLessEqual(m['roll_max_deg'], 3.5, m)
    test.assertLessEqual(m['turn_p95_deg'], 35., m)
    test.assertLessEqual(m['turn_max_deg'], 60., m)


def scroll_silhouette(banks, eye, center, distance):
    """Inspect the projecting front rolls, independently of the rear dome."""
    look = normalized(eye-center)
    right = normalized(np.cross([0., 0., 1.], look))
    up = np.cross(look, right)

    def project(rows):
        q = rows - center
        return q @ np.stack((right, up), axis=1) * (distance / (distance - q @ look))[..., None]

    profiles = []
    for side in (-1, 1):
        strips = banks[side]
        if not strips:
            return {}
        # Trace the entire solid wings. A high centre point on another
        # strip fills the valley even when its own centreline looks right.
        profiles.extend(project(strip) for strip in strips)
    vertices, faces = [], []
    for p in profiles:
        for j in range(len(p)-1):
            for k in range(2):
                i = len(vertices) + 3*j + k
                faces.extend(((i, i+1, i+4), (i, i+4, i+3)))
        vertices.extend(p.reshape(-1, 2))
    seam = np.median([a[0, 1, 0] for a in profiles])
    bins = np.arange(-55, 56)*.01
    top = upper_contour(np.asarray(vertices), np.asarray(faces), bins+seam)
    # Ignore a tiny centre gap, which is not evidence of a saddle.
    ok = np.isfinite(top)
    if ok.sum() < 30:
        return {}
    h = np.interp(bins, bins[ok], top[ok])
    h = np.convolve(h, np.ones(5)/5, mode='same')
    peaks, breadth = [], []
    for side in (-1, 1):
        region = np.flatnonzero(ok & (side*bins > .08) & (side*bins <= .46))
        if not len(region):
            return {}
        j = region[h[region].argmax()]
        peaks.append(j)
        breadth.append(.01*int(np.sum((abs(bins-bins[j]) <= .10) & ok & (h >= h[j]-.03))))
    return dict(saddle_R=float(min(h[peaks])-h[abs(bins) <= .065].min()),
                separation_R=float(np.ptp(bins[peaks])), breadth_R=min(breadth))


def frontal_scrolls(rows, records, colors, center, distance, visible):
    """Measure the exposed rising segment, never the hidden attachment."""
    banks = {-1: [], 1: []}
    locks = {-1: [], 1: []}
    eyes = {}
    for name, (az, el) in ARCH_VIEWS.items():
        a, b = np.radians([az, el])
        eyes[name] = center + distance*np.array([np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)])
    for i, (strip, rec) in enumerate(zip(rows, records)):
        if rec['layer_role'] not in (abi.AH_CARD_LAYER_BODY, abi.AH_CARD_LAYER_BREAKUP) or rec['feature_role'] not in (0, 1):
            continue
        p = strip.mean(axis=1)
        near = np.flatnonzero((p[:, 0] > .70) & (abs(p[:, 1]) < .17) & (p[:, 2] < .84) & (p[:, 2] > .38))
        if not len(near):
            continue
        a = int(near[p[near, 2].argmin()])
        b = a + int(p[a:, 2].argmax())
        side = 1 if p[b, 1] > 0 else -1
        if (b < a+2 or b+3 >= len(p) or p[b, 0] < .68 or p[b, 2] < .76 or abs(p[b, 1]) < .09 or
                side*(p[-1, 1]-p[b, 1]) < .20 or p[b, 2]-p[-1, 2] < .28):
            continue
        section = strip[a:]
        banks[side].append(section)
        chord = section[:, -1]-section[:, 0]
        width = np.linalg.norm(chord, axis=1)
        ridge = section[:, 1]-.5*(section[:, 0]+section[:, -1])
        camber = np.linalg.norm(np.cross(ridge, chord), axis=1)/np.maximum(width**2, 1.e-12)
        start = int(rec['first_vertex'])
        luma = colors[start:start+3*len(p), :3].reshape(strip.shape)[a:] @ [.2126, .7152, .0722]
        edges = (luma[:, 0]+luma[:, 2])/np.maximum(2*luma[:, 1], 1.e-8)
        rise = 0.
        for eye in eyes.values():
            exposed = [j for j in range(a, b+3) if any(
                visible(i, .6*strip[j, 1]+.4*q, eye) for q in strip[j])]
            if len(exposed) >= 3 and exposed[0] < b and exposed[-1] >= b-1:
                rise = max(rise, float(p[exposed, 2].max()-p[exposed[0], 2]))
        locks[side].append(dict(card=i, rise_R=rise, peak=p[b].tolist(), width_R=float(width.max()),
                                camber=float(np.median(camber)), edge_luma_ratio=float(np.median(edges))))
    return dict(locks={str(k): v for k, v in locks.items()},
                views={name: scroll_silhouette(banks, eyes[name], center, distance) for name in ('front', 'left')})


def assert_frontal_scrolls(test, report):
    for side in ('-1', '1'):
        locks = report['locks'][side]
        test.assertGreaterEqual(len(locks), 3, (side, locks))
        exposed = [m for m in locks if m['rise_R'] >= .12]
        test.assertGreaterEqual(len(exposed), 2, (side, locks))
        for m in locks:
            test.assertTrue(.129 <= m['width_R'] <= .171, m)
            test.assertGreaterEqual(m['camber'], .12, m)
            test.assertAlmostEqual(m['edge_luma_ratio'], 1., delta=.01, msg=m)
        # Two coincident strips do not form a groove even when a third
        # lock is well separated and the edge colours are dark.
        peaks = np.array([m['peak'] for m in locks])
        distances = np.linalg.norm(peaks[:, None, :] - peaks[None, :, :], axis=-1)
        test.assertGreaterEqual(distances[np.triu_indices(len(peaks), 1)].min(), .045, locks)
        visible_peaks = np.array([m['peak'] for m in exposed])
        test.assertGreaterEqual(np.linalg.norm(np.ptp(visible_peaks, axis=0)), .055, locks)
    for name in ('front', 'left'):
        view = report['views'][name]
        test.assertTrue(view, name)
        test.assertGreaterEqual(view['saddle_R'], .04, (name, view))
        test.assertGreaterEqual(view['separation_R'], .26, (name, view))
        test.assertGreaterEqual(view['breadth_R'], .08, (name, view))


def nonround_metrics(result, snapshot, source, config):
    """Independent orthographic probes in +X-front skull coordinates. No rendered images."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    rig = result['motion_rig']
    center, radius = rig['head_center'], float(rig['skull_radius'])
    vertices = (result['vertices'].astype(float) - center) / radius
    triangles, ranges = result['indices'], result['card_ranges']
    cards = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
    matrix = source.matrix_world
    inv = matrix.inverted()
    linear = inv.to_3x3()

    def mesh_depth(p, direction):
        start = inv @ Vector(center + radius * (p + direction*6.))
        ok, local, _, _ = source.ray_cast(start, linear @ Vector(-direction))
        return float(((np.array(matrix @ local) - center) / radius) @ direction) if ok else -np.inf

    def visible(q):
        # A buried interior route cannot dictate the exterior wave target.
        d = normalized(np.r_[q[:, :2].mean(axis=0), 0.])
        # Check the full interior of the sampled arc. Three isolated
        # points can miss a complete exposed crest between them.
        return any(abs(mesh_depth(p, d) - p @ d) < .14 for p in q[1:-1])

    followers = _exposed_follower_metrics(snapshot, config, center, radius, visible)
    body = ((_card_rows(result, r).mean(axis=1) - center) / radius
            for r in ranges if r['layer_role'] == abi.AH_CARD_LAYER_BODY)
    actual = _wave_groups(body, visible)
    groups = {}
    for key, ref in followers.items():
        target = np.asarray(ref['median'])
        ratios = np.array(actual[key]['median'])[:3] / np.maximum(target[:3], 1e-8)
        groups[key] = dict(followers=ref, body=actual[key], retention=ratios.tolist())

    owners = np.repeat(ranges['layer_role'], ranges['index_count']//3)
    uv = result['index_uv'].reshape(-1, 3, 2)
    plane = result['atlas_planes'][abi.AH_CARD_V2_ALBEDO_ALPHA_SRGB]['pixels'][..., 3] / 255.
    h, w = plane.shape

    def opacity(hit, index):
        a, b, c = vertices[triangles[index]]
        ab, ac = b-a, c-a
        normal = np.cross(ab, ac)
        scale = max(normal @ normal, 1e-24)
        diff = np.array(hit)-a
        u = np.cross(diff, ac) @ normal / scale
        v = np.cross(ab, diff) @ normal / scale
        x, y = np.array([1.-u-v, u, v]) @ uv[index] * [w, h] - .5
        i, j = int(x), int(y)
        a, b = x-i, y-j
        return np.array([1.-b, b]) @ plane[j:j+2, i:i+2] @ [1.-a, a]

    angle = np.radians(6.)
    front = np.array([np.cos(angle), 0., np.sin(angle)])
    up = np.array([-front[2], 0., front[0]])
    void, false, inner = 0, np.zeros(4, int), 0
    for z in np.arange(4, 55)*.02:
        for y in np.arange(-20, 21)*.02:
            p = z*up + [0., y, 0.]
            if mesh_depth(p, front) >= .70:
                continue
            void += 1
            start, direction = Vector(p + 6.*front), Vector(-front)
            first, backing = True, False
            for _ in range(64):
                hit, _, index, _ = cards.ray_cast(start, direction)
                if hit is None or np.array(hit) @ front <= .85:
                    break
                if opacity(hit, index) >= .42:
                    role = int(owners[index])
                    if first:
                        false[role] += 1
                        first = False
                    backing |= role in (abi.AH_CARD_LAYER_BASE, abi.AH_CARD_LAYER_LINING)
                start = hit + direction*1e-5
            inner += int(backing)

    def depth_pair(p, direction):
        hit = cards.ray_cast(Vector(p + 6.*direction), Vector(-direction))[0]
        return mesh_depth(p, direction), float(np.array(hit) @ direction) if hit else -np.inf

    crown = np.array([[depth_pair(np.array([x, y, 0.]), np.array([0., 0., 1.]))
                       for y in np.linspace(-.52, .52, 41)] for x in np.linspace(-.78, .98, 45)])
    profile = crown.max(axis=1)
    valid = (profile[:, 0] > .45)
    ref, fit = profile[valid].T
    if not len(ref) or not np.isfinite(fit).all():
        raise AssertionError('Missing crown silhouette in a supported section')
    relief = lambda a: np.percentile(np.abs(a[4:] + a[:-4] - 2.*a[2:-2]), 75)
    roof = dict(sections=len(ref), peak_error_R=float(ref.max()-fit.max()),
                error_p95_R=float(np.percentile(abs(ref-fit), 95)),
                arch_retention=float(relief(fit)/max(relief(ref), 1e-8)))
    back = np.array([[depth_pair(np.array([0., y, z]), np.array([-1., 0., 0.]))
                      for y in np.linspace(-.94, .94, 61)] for z in np.linspace(-3.1, -.52, 87)])
    depth = {}
    for step in (5, 10):
        a, b, c = back[:-2*step], back[step:-step], back[2*step:]
        good = (np.minimum(np.minimum(a, b), c) > 0.).all(axis=2)
        src, out = np.median(abs(b[good] - .5*(a[good]+c[good])), axis=0)
        depth[str(step)] = dict(samples=int(good.sum()), source_R=float(src), cards_R=float(out),
                                retention=float(out/max(src, 1e-8)))
    silhouettes = crown_silhouettes(snapshot, center, radius, vertices, triangles, uv, plane)
    surface = np.array([[depth_pair(np.array([x, y, 0.]), np.array([0., 0., 1.]))
                         for y in np.arange(-30, 31)*.02] for x in np.arange(-22, 27)*.03])
    rows = [(_card_rows(result, rec) - center)/radius for rec in ranges]
    xyz = (abi._view(snapshot.data.positions_xyz, snapshot.data.vertex_count, 3)-center)/radius
    orbit = .5*(xyz.min(axis=0)+xyz.max(axis=0))
    distance = 1.475*np.linalg.norm(np.ptp(xyz, axis=0))
    card_ids = np.repeat(np.arange(len(ranges)), ranges['index_count']//3)

    def visible_row(i, point, eye):
        hit, _, index, _ = cards.ray_cast(Vector(eye), Vector(point-eye))
        return index is not None and card_ids[index] == i and (hit-Vector(point)).length < .006

    curtains = curtain_arch(rows, ranges, orbit, distance, depth_pair)
    return dict(waves=groups, crown=roof, silhouettes=silhouettes, arch=arch_contour(depth_pair),
                scrolls=frontal_scrolls(rows, ranges, result['colors'], orbit, distance, visible_row),
                curtains=curtains, heart=heart_lobes(orbit, distance, depth_pair),
                crest_frames=crest_frames(rows, ranges, curtains),
                fountain=fountain_metrics(surface, rows, ranges), sections=crown_sections(rows, ranges),
                void=void, false_by_role=false.tolist(),
                forehead=forehead_backing(cards, owners),
                backing_views=backing_visibility(result, vertices, cards, mesh_depth),
                false_backing=inner, back_relief=depth, albedo=exposed_pigment(result, snapshot, source))


def assert_arch_contour(test, arch):
    test.assertGreaterEqual(arch['sections'], 15, arch)
    test.assertGreaterEqual(arch['retained'], .55*arch['sections'], arch)
    test.assertGreaterEqual(arch['paired_R'], .55*arch['relief_R'], arch)
    test.assertGreaterEqual(arch['opening_R'][1], .55*arch['opening_R'][0], arch)
    test.assertLess(arch['lip_error_R'], .12, arch)
    for delta in arch['seam_error_R']:
        test.assertLessEqual(delta, .12 + 1.e-6, arch)


def assert_nonround(test, report):
    test.assertGreater(report['albedo']['samples'], 1000)
    test.assertTrue(.76 <= report['albedo']['linear_ratio'] <= .85, report['albedo'])
    test.assertGreater(report['void'], 100)
    test.assertEqual(report['false_backing'], 0, report['false_by_role'])
    for key, group in report['waves'].items():
        test.assertGreaterEqual(group['followers']['n'], 5, key)
        test.assertGreaterEqual(group['body']['n'], 3, key)
        test.assertGreaterEqual(min(group['retention']), .75, (key, group))
    assert_crown_silhouettes(test, report['silhouettes'])
    assert_winged_arch(test, report['silhouettes'])
    assert_upper_shoulders(test, report['silhouettes'])
    assert_sky_saddles(test, report['silhouettes'])
    assert_curtain_arch(test, report['curtains'])
    assert_frontal_scrolls(test, report['scrolls'])
    assert_heart_lobes(test, report['heart'])
    assert_crest_frames(test, report['crest_frames'])
    assert_crown_sections(test, report['sections'])
    assert_arch_contour(test, report['arch'])
    assert_fountain(test, report['fountain'])
    for view, footprint in report['forehead'].items():
        with test.subTest(forehead_view=view):
            assert_forehead_backing(test, footprint)
    assert_backing_visibility(test, report['backing_views'])
    crown = report['crown']
    test.assertGreaterEqual(crown['sections'], 25)
    test.assertLessEqual(abs(crown['peak_error_R']), .05, crown)
    test.assertLessEqual(crown['error_p95_R'], .10, crown)
    test.assertGreaterEqual(crown['arch_retention'], .70, crown)
    for depth in report['back_relief'].values():
        test.assertGreater(depth['samples'], 1000)
        test.assertGreaterEqual(depth['retention'], .70, depth)


def _aperture_masks(source, solid, alpha, supported=None):
    """Dilate the reference by .05R to include grazing fringe and cheek edges."""
    near = np.maximum.reduce([np.roll(source, (i, j), axis=(0, 1))
                              for i in range(-2, 3) for j in range(-2, 3) if abs(i)+abs(j) <= 2])
    mouth = near < .50
    mouth[:2] = mouth[-2:] = False
    mouth[:, :2] = mouth[:, -2:] = False

    def false_hits(depth):
        # A finite posterior hit only permits geometry at the observed
        # depth, including the tolerance for the cambered cross section.
        # An open jaw without a source hit stays clear at every depth.
        failed = mouth & (depth > near+.15)
        # On a grazing ray a rear curl may meet an adjacent, closer part
        # of the scan. Demand independent surface evidence for that return.
        if supported is not None:
            for ix in zip(*np.nonzero(failed & np.isfinite(near) & (depth <= -.94))):
                if supported(ix, depth[ix]):
                    failed[ix] = False
        return failed
    return mouth, false_hits(solid), false_hits(alpha)


def _fringe_measure(source, depth, pitch):
    # A coherent slot is at least three columns wide. Measure its longest
    # vertical run independently from a missing tip along the hairline.
    near = source > .85
    # Reject only interior slots. A side edge on an inverted U and an
    # isolated foreground wisp are not a seam through a closed fringe.
    inside = near.copy()
    inside[:, :3] = inside[:, -3:] = False
    for offset in range(1, 4):
        inside &= np.roll(near, offset, 1) & np.roll(near, -offset, 1)
    missing = inside & (depth < .70)
    slots = missing[:, 2:] & missing[:, 1:-1] & missing[:, :-2]
    length = np.zeros(slots.shape[1], int)
    gap = 0
    for row in slots:
        length = (length + 1)*row
        gap = max(gap, int(length.max()))

    def slope(d):
        dy = d[1:-1, 2:] - d[1:-1, :-2]
        dz = d[2:, 1:-1] - d[:-2, 1:-1]
        ok = near[1:-1, 1:-1] & (abs(dy) < .18) & (abs(dz) < .18)
        return float(np.degrees(np.arctan2((dy[ok]*dz[ok]).sum(), (dy[ok]**2).sum()+1e-9)))
    with np.errstate(invalid='ignore'):
        return dict(slot_R=gap*pitch, missing_pct=100*float(missing.sum()/max(1, inside.sum())),
                    closed=bool(near[:5].mean() > .75),
                    source_deg=slope(source), cards_deg=slope(depth))


def _feature_geometry(paths, features, source, groups):
    """Measure complete connected arcs and sections in skull-radius units."""
    report = {}
    roof = np.percentile(source[:, 2], 99)
    peak = source[:, 2].max()
    if peak - roof > .32:
        # All three observations must belong to one raised lock. A straight
        # spike beside a low curl must not pass as a connected hook.
        hooks = [p for p, f in zip(paths, features) if f == 7]
        hook = max(hooks, key=lambda p: p[:, 2].max(), default=None)
        if hook is None:
            report['raised'] = dict(rise=0., return_R=0., span_R=0.)
        else:
            high = float(hook[:, 2].max())
            report['raised'] = dict(rise=float((high-roof)/(peak-roof)),
                                    return_R=float(high-hook[-1, 2]),
                                    span_R=float(np.linalg.norm(np.ptp(hook[:, :2], axis=0))))
    cheeks = [p for p, f in zip(paths, features) if f == 2]
    report['cheek_span_R'] = [max((float(np.ptp(p[:, 2])) for p in cheeks if np.median(p[:, 1])*side > .20),
                                  default=0.) for side in (-1, 1)]
    braid = [p for p, f in zip(paths, features) if f == 5]
    x, y, z = source.T
    knot = y[(x < -.65) & (z > .75)]
    pendant = y[(x < -.65) & (z < -2.5)]
    # The gather and the narrow, pendant branch share one side. Use
    # source geometry so deleting every braid card cannot disable recall.
    gathered = (len(knot) > 0 and len(pendant) > 0 and np.ptp(pendant) < 1.2 and
                abs(np.mean(np.sign(knot))) > .75 and np.median(knot)*np.median(pendant) > 0.)
    if gathered or np.any(features == 9) or np.any(features == 5):
        mounted = [p for p in braid if np.median(p[:, 0]) > -.65 and p[:, 2].max() > -.45]
        hanging = [p for p in braid if p[:, 2].min() < -1.]
        bands = np.linspace(-1., min((p[:, 2].min() for p in hanging), default=-2.), 19)
        spans = [sum(p[:, 2].min() <= z <= p[:, 2].max() for p in hanging) for z in bands]
        report['braid'] = dict(mounted_R=float(np.ptp(np.concatenate(mounted)[:, 0])) if mounted else 0.,
                               mounted=len(mounted), core=int(np.median(spans)), gaps=spans.count(0))
    # Compare transverse neck, arch and returning limb on each side.
    def shoulder(points, side):
        x, y, z = points.T
        return np.array([z[(abs(side*y-u)<.065) & (x<.60)].max(initial=-2.) for u in np.arange(.65, 1.96, .05)])
    lobes = []
    for side in (-1, 1):
        ref = shoulder(source, side)
        lo = 4 + int(np.argmin(ref[4:11]))
        hi = lo + 2 + int(np.argmax(ref[lo+2:19]))
        if ref[lo] > .75 and ref[hi] > ref[lo]+.025 and ref[0] > ref[lo]+.08:
            fit = shoulder(np.concatenate(paths), side)
            lobes.append(float(np.maximum(0., ref[lo:hi+6] - fit[lo:hi+6]).mean()))
    if len(lobes) == 2:
        report['puff_deficit_R'] = lobes
    # A metered outgoing collar owns a path through the upper turn and
    # the distal curl. Straight segments in other motion groups earn no credit.
    tails = [p for p, g in zip(paths, groups) if g == abi.AH_CARD_MOTION_TAIL and
             p[0, 2] > .30 and p[-1, 2] < -2. and abs(p[-1, 1]) > 1.4]
    lower = y[z < .68*z.min()]
    if len(lower) and np.percentile(lower, 10) < -1.8 and np.percentile(lower, 90) > 1.8:
        curves = []
        for side in (-1, 1):
            bends = []
            for p in tails:
                limb = p[p[:, 2]<0]
                if len(limb) < 5 or side*limb[-1, 1] < 1.4:
                    continue
                increments = np.diff(limb[:, :2], axis=0)
                bends.append(float(np.max((abs(increments).sum(axis=0)-abs(increments.sum(axis=0)))*.5)))
            curves.append(max(bends, default=0.))
        report['tail_return_R'] = curves
    return report


def _section_metrics(rows, features, groups, source, report):
    """Measure connected plies, raised arches and cross sections on the settled rails."""
    paths = [a.mean(axis=1) for a in rows]
    x, y, z = source.T
    if 'braid' in report:
        info = report['braid']
        mounted = [p for p, f, g in zip(paths, features, groups)
                   if f == 5 and g != abi.AH_CARD_MOTION_BRAID]
        # A loop or a horizontal strap can have a large bounding box. Count
        # diagonal passages advancing from the temple, then into the gather.
        info['descending'] = sum(int(p[0, 0] - p[-1, 0] > .50 and p[0, 2] - p[-1, 2] > .45)
                                 for p in mounted)
        info['gather'] = sum(int(p[-1, 0] < -.65 and p[-1, 2] > .74 and p[-1, 2]-p[0, 2] > .64)
                             for p in mounted)
        plies = [a for a, f, g in zip(rows, features, groups)
                 if f == 5 and g == abi.AH_CARD_MOTION_BRAID and a[-1, :, 2].mean() > .74*z.min()]
        widths = [np.linalg.norm(a[:, -1]-a[:, 0], axis=1) for a in plies]
        info['width_R'] = float(np.median(np.concatenate(widths))) if widths else 0.
        # Count exchanges of lateral order away from chunk boundaries. A
        # bundle of parallel strips fails even if its lateral extent is large.
        exchanges = 0
        for i, a in enumerate(plies):
            for b in plies[:i]:
                p, q = a.mean(axis=1), b.mean(axis=1)
                lo, hi = max(p[-1, 2], q[-1, 2]), min(p[0, 2], q[0, 2])
                if hi-lo < .55:
                    continue
                zs = np.linspace(lo, hi, 24)
                d = np.interp(zs, *p[::-1, 2:0:-1].T) - np.interp(zs, *q[::-1, 2:0:-1].T)
                exchanges += int(d.min() < -.045 and d.max() > .045)
        info['exchanges'] = exchanges
        info['knot_z_R'] = plait_profile(plies)

    if 'puff_deficit_R' in report:
        report['puffs'] = []
        for side in (-1, 1):
            # Evaluate complete root -> crest -> extremum -> return arcs.
            # Independent peaks on two disconnected strips do not qualify.
            edge = (side*y > 1.05) & (x < .30) & (z > .3)
            tip = np.percentile(side*y[edge], 99)
            high = z[edge].max()
            arcs = []
            for p, f in zip(paths, features):
                if f != 3:
                    continue
                u = side*p[:, 1]
                j = int(np.argmax(u))
                k = np.flatnonzero((u > 1.05) & (p[:, 2] >= high-.13))
                if (len(k) and k[0] < j < len(p)-1 and u[j] >= tip-.16 and
                        u[j]-u[-1] > .20 and p[k[0], 2]-p[-1, 2] > .63):
                    arcs.append(float(u[j]-u[-1]))
            report['puffs'].append(dict(arcs=len(arcs), return_R=max(arcs, default=0.)))

    # Distinguish two elevated ties from loose lengths with the same motion
    # group. Require a source saddle and two separate upper return peaks.
    if 'tail_return_R' in report:
        sections = []
        for side in (-1, 1):
            u = side*y
            neck = z[(u > .75) & (u < .89) & (x < .2)].max(initial=-2.)
            high = z[(u > 1.04) & (u < 1.45) & (x < .2)].max(initial=-2.)
            if high-neck < .09:
                continue
            tails = [a for a, p, g in zip(rows, paths, groups) if g == abi.AH_CARD_MOTION_TAIL
                     and p[0, 2] > .30 and p[-1, 2] < -2. and p[-1, 1]*side > 1.4]
            arches, volume = [], []
            for a in tails:
                p = a.mean(axis=1)
                band = p[(side*p[:, 1] > .93) & (side*p[:, 1] < 1.56)]
                if len(band):
                    arches.append(band[:, 2].max())
            if tails:
                points = np.concatenate(tails).reshape(-1, 3)
                for height in np.linspace(.16*z.min(), .73*z.min(), 9):
                    def span(cloud):
                        limb = cloud[(side*cloud[:, 1] > 1.45) & (abs(cloud[:, 2]-height) < .19)]
                        return np.ptp(limb[:, 1]) if len(limb) else 0.
                    if span(source) > .18:
                        volume.append(min(1., float(span(points)/span(source))))
            sections.append(dict(arcs=len(arches), underside_R=float(np.percentile(arches, 20)-high)
                                 if arches else -1., volume=float(np.median(volume)) if volume else 0.))
        if len(sections) == 2:
            report['ties'] = sections


def _transverse_nape(paths):
    """Inspect the rear return even when its depth passes the face mask."""
    bands = []
    for i, path in enumerate(paths):
        mid = .5*(path[1:]+path[:-1])
        step = np.diff(path, axis=0)
        for angle in (0, 32, -32):
            yaw = np.radians(angle)
            right = np.array([-np.sin(yaw), np.cos(yaw), 0.])
            span = abs(step @ right)
            inside = ((mid[:, 0] < -.4) & (mid[:, 2] > -.65) & (mid[:, 2] < -.20) &
                      (abs(mid @ right) < .60) & (span > 1.5*abs(step[:, 2])))
            run = 0.
            for dx, horizontal in zip(span, inside):
                run = run+dx if horizontal else 0.
                if run > .22:
                    bands.append((i, angle))
                    break
    return bands


def _optical_gaps(uv, plane):
    """Trace connected opaque samples across successive sections of a tapered tile."""
    n = len(uv)
    t = np.linspace(.04, .94, 121)*(n-1)
    j = t.astype(int)
    sections = uv[j]+(uv[j+1]-uv[j])*(t-j)[:, None, None]
    st = sections[:, :1]+(sections[:, -1:]-sections[:, :1])*np.linspace(.16, .84, 33)[None, :, None]
    h, w = plane.shape
    xy = st*[w, h]-.5
    ix, iy = xy.astype(int).transpose(2, 0, 1)
    x, y = (xy % 1.).transpose(2, 0, 1)
    alpha = ((1.-y)*((1.-x)*plane[iy, ix]+x*plane[iy, ix+1]) +
             y*((1.-x)*plane[iy+1, ix]+x*plane[iy+1, ix+1]))
    visible = alpha >= .42
    return int(np.count_nonzero(~(visible[1:] & visible[:-1]).any(axis=1)))


def _supported_collar(path, gap):
    """A descending posterior return needs actual support behind the neck."""
    if (len(path) < 6 or np.max(path[:, 0]) >= -.40 or np.max(abs(path[:, 1])) >= .80 or
            np.max(path[:, 2]) >= -.25 or path[-1, 2] >= -1.20 or
            path[0, 2] - path[-1, 2] < .48 or path[-1, 0] - path[0, 0] < .20):
        return False
    distance = np.array([gap(p) for p in path])
    return bool(np.max(distance) < .27 and np.median(distance) <= .105 and
                np.mean(distance <= .15) >= .60)


def cavity_liners(records, rows):
    """Identify paired returns by depth and registration, independently of RGB."""
    paired = np.zeros(len(records), dtype=bool)
    for i in range(1, len(records)):
        outer, inner = records[i-1:i+1]
        if (outer['layer_role'] != abi.AH_CARD_LAYER_BASE or inner['layer_role'] != abi.AH_CARD_LAYER_LINING
                or outer['feature_role'] != 8 or inner['feature_role'] != 8):
            continue
        a, b = rows[i-1], rows[i]
        if a.shape != b.shape or a.shape[0] < 4 or a.shape[1] != 3 or b[..., 0].max() >= -.28:
            continue
        offset = b[1:-1, 1] - a[1:-1, 1]
        paired[i] = (np.all((offset[:, 0] > .02) & (offset[:, 0] < .05))
                     and np.max(np.linalg.norm(offset[:, 1:], axis=1)) < .015
                     and np.max(np.linalg.norm(a-b, axis=2)) < .15)
    return paired


def assert_cavity_pigment(test, report):
    """A shared or reversed dark surface is not an interior shadow."""
    test.assertGreater(report['pairs'], 0, report)
    test.assertGreater(report['upper_samples'], 0, report)
    test.assertTrue(.015 < report['upper_ratio'] < .16, report)
    if report['lower_samples']:
        test.assertGreater(report['lower_ratio'], 2.*report['upper_ratio'], report)
    test.assertEqual(report['exterior_dark_hits'], 0, report)


def realistic_geometry_metrics(result, snapshot, source, fixture=None):
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    rig = result['motion_rig']
    center, radius = rig['head_center'], rig['skull_radius']
    records, triangles = result['card_ranges'], result['indices']
    xyz = (result['vertices'] - center)/radius
    src = (abi._view(snapshot.data.positions_xyz, snapshot.data.vertex_count, 3)-center)/radius
    cards = BVHTree.FromPolygons(xyz, triangles, all_triangles=True)
    owner = np.repeat(np.arange(len(records)), records['index_count']//3)
    features = records['feature_role']
    rows = [(_card_rows(result, r)-center)/radius for r in records]
    paths = [row.mean(axis=1) for row in rows]
    groups = rig['guides'][records['structural_lock_id']]['group_kind']
    report = _feature_geometry(paths, features, src, groups)
    _section_metrics(rows, features, groups, src, report)
    report['courses'] = depth_courses(rows, records, result['colors'], waves=fixture in NONROUND_FIXTURES)
    report['pigment_luma'] = float(np.median(result['colors'][:, :3] @ [.2126, .7152, .0722]))
    matrix = source.matrix_world
    inv = matrix.inverted()
    linear = inv.to_3x3()
    uv = result['index_uv'].reshape(-1, 3, 2)
    plane = result['atlas_planes'][abi.AH_CARD_V2_ALBEDO_ALPHA_SRGB]['pixels'][..., 3]/255.
    height, width = plane.shape
    def opaque(point, face):
        a, b, c = (Vector(q) for q in xyz[triangles[face]])
        edge, other, delta = b-a, c-a, point-a
        n = edge.cross(other)
        area = max(n.length_squared, 1e-20)
        u, v = delta.cross(other).dot(n)/area, edge.cross(delta).dot(n)/area
        s, t = uv[face].T @ [1-u-v, u, v]
        x, y = s*width-.5, t*height-.5
        i, j = int(x), int(y)
        return np.array([1-y+j, y-j]) @ plane[j:j+2, i:i+2] @ [1-x+i, x-i] >= .42

    # An interior return must have its own backing. Test first opaque
    # hits independently of the face-window measurement below, including
    # the two grazing views where the return is easiest to expose.
    liners = cavity_liners(records, rows)
    luma = result['colors'][:, :3] @ [.2126, .7152, .0722]
    relative = luma/max(report['pigment_luma'], 1e-6)
    inner = np.repeat(liners, records['vertex_count'].astype(int))
    upper = inner & (xyz[:, 2] > -.18)
    lower = inner & (xyz[:, 2] < -1.25)
    leaks = {}
    for yaw in (90, 135, 180, 225, 270):
        a = np.radians(yaw)
        right = np.array([-np.sin(a), np.cos(a), 0.])
        look = normalized(np.array([right[1], -right[0], .1051]))
        up = np.cross(look, right)
        ray = Vector(-look)
        leaks[yaw] = 0
        for z in np.arange(-1.7, .86, .04):
            origin = 6.*look + z*up
            for y in np.arange(-1.6, 1.6, .04):
                p, _, f, _ = cards.ray_cast(Vector(origin+y*right), ray)
                for _ in range(32):
                    if p is None:
                        break
                    if opaque(p, f):
                        if liners[owner[f]] and relative[triangles[f]].mean() < .20:
                            leaks[yaw] += 1
                        break
                    p, _, f, _ = cards.ray_cast(p+ray*1e-5, ray)
    report['cavity'] = dict(ids=np.flatnonzero(liners).tolist(), pairs=int(liners.sum()),
                            upper_samples=int(upper.sum()), lower_samples=int(lower.sum()),
                            upper_ratio=float(np.median(relative[upper])) if upper.any() else None,
                            lower_ratio=float(np.median(relative[lower])) if lower.any() else None,
                            exterior_dark_hits=sum(leaks.values()), by_view=leaks)

    def gap(point):
        ok, h, _, _ = source.closest_point_on_mesh(inv @ Vector(center+radius*point))
        return float((matrix @ h - Vector(center+radius*point)).length / radius) if ok else np.inf

    if fixture is not None and fixture not in NONROUND_FIXTURES:
        direction = linear @ Vector((-1., 0., 0.))

        def front_depth(y, z):
            target = Vector(center+radius*np.array([3.2, y, z]))
            ok, hit, _, _ = source.ray_cast(inv @ target, direction)
            x = ((matrix @ hit).x - center[0])/radius if ok else -np.inf
            return x if x > .65 else -np.inf

        flow = curved_lock_metrics(rows, records, gap, front_depth)
        tips = flow.pop('tips')
        report['lock_flow'] = flow
        report['section'] = fringe_section(src, rows, records)
        if fixture == 'Bun_Braid_P2':
            report['pendant_returns'] = pendant_returns(src, rows, features, report['braid']['knot_z_R'])
        if fixture in ('h35_ex04', 'p2_ex04'):
            report['plume'] = plume_metrics(src, tips, front_depth)

    def visible_root(point, card):
        # Test actual optical cover. A buried cross-course in a knot may
        # be separated from the outer shell by more than the rail width.
        for yaw in np.arange(0., 2*np.pi, np.pi/6):
            ray = Vector((np.cos(yaw), np.sin(yaw), .18)).normalized()
            p = Vector(point)
            for _ in range(48):
                p, _, face, _ = cards.ray_cast(p+ray*1e-5, ray)
                if p is None:
                    return True
                if owner[face] != card and opaque(p, face):
                    break
        return False

    screens = []
    for yaw, elevation in [(0, 6), (-32, 10), (32, 10), (35, 56)]:
        a, b = np.radians([yaw, elevation])
        look = np.array([np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)])
        right = np.array([-np.sin(a), np.cos(a), 0.])
        up = np.cross(look, right)
        screens.append((look, right, up))

    report['jaw_bands'] = _transverse_nape(paths) if 'braid' in report else []
    report['optical_islands'] = []
    report['blunt_turns'] = []
    # Use the source silhouette to require an actual elevated free end.
    # Deleting the entire fan cannot satisfy the optical test.
    for side in (-1, 1):
        axis = screens[-1][1]*[1, side, 1]
        high = src[(src[:, 2] > 0.) & (src[:, 0] < -.8) & (src[:, 1]*side > 1.2)]
        if not len(high) or max(high @ axis) < 2.4:
            continue
        fan = [i for i, p in enumerate(paths) if -.5 < p[0, 2] < .6 and p[0, 1]*side > 1. and
               max(p @ axis) > 2.2 and max((p-p[0]) @ axis) > .35]
        raised = [i for i in fan if paths[i][-1, 2] > -.15 and paths[i][-1] @ axis > 2.35]
        if not raised:
            report['optical_islands'].append(('missing', side))
        for i in fan:
            a = rows[i]
            far = np.argmax(paths[i] @ axis)
            widths = np.linalg.norm(a[:, -1]-a[:, 0], axis=1)
            if widths[-1] > .017 or widths[far] > .055:
                report['blunt_turns'].append(i)
            rec = records[i]
            start = rec['first_index']//3
            faces = slice(start, start+rec['index_count']//3)
            st = np.empty((*a.shape[:2], 2))
            st.reshape(-1, 2)[triangles[faces]-rec['first_vertex']] = uv[faces]
            if _optical_gaps(st, plane):
                report['optical_islands'].append(('alpha', i))
            # Two detached siblings can touch one another throughout their
            # length. Require opaque contact with the underlying mass.
            if i in raised and not any(owner[f] not in raised and opaque(point, f)
                                       for q in a[0] for point, _, f, _ in cards.find_nearest_range(Vector(q), .11)):
                report['optical_islands'].append(('root', i))

    if 'braid' in report:
        # A braid may survive as rig guides while a sheet hides its entire
        # surface. Count first hits separately on each part of the plait.
        visible = {}
        for view, (look, _, _) in zip(('front34L', 'crown'), screens[2:]):
            for pendant, branch in enumerate(('mounted', 'pendant')):
                points = [p for path, f, g in zip(paths, features, groups)
                          if f == 5 and (g == abi.AH_CARD_MOTION_BRAID) == bool(pendant) for p in path]
                hits = [cards.ray_cast(Vector(p + 6.*look), Vector(-look))[2] for p in points]
                exposed = sum(int(f is not None and features[owner[f]] == 5) for f in hits)
                visible[f'{view}_{branch}'] = exposed/max(len(points), 1)
        report['braid']['visible'] = visible
        # A plait seen through the far cheek can be mistaken for the inner
        # wall. Check the pigment along the actual hanging branch separately.
        plait = np.repeat((features == 5) & (groups == abi.AH_CARD_MOTION_BRAID),
                          records['vertex_count'].astype(int))
        plait_z = xyz[plait, 2]
        tone = result['colors'][plait, :3] @ [.2126, .7152, .0722]
        limits = np.linspace(.68*src[:, 2].min(), -.62, 11)
        bands = [tone[(plait_z >= lo) & (plait_z < hi)] for lo, hi in zip(limits, limits[1:])]
        report['braid']['min_luma'] = min(float(np.median(b)) if len(b) else 0. for b in bands)

    def outside(point, screen):
        look, right, up = screen
        ray = linear @ Vector(-look)
        origin = inv @ Vector(center + radius*(point+look*6.))
        return not any(source.ray_cast(origin+linear @ Vector(radius*offset), ray)[0]
                       for offset in (np.zeros(3), .04*right, -.04*right, .04*up, -.04*up))

    orphans, paddles = [], []
    projected = {key: [] for key in ('front', 'front34R', 'front34L', 'crown')}
    for i, (rail, path) in enumerate(zip(rows, paths)):
        # A neighbouring BASE cannot prove an outer ribbon is attached.
        # Check the entire first section, including either engaged wing.
        root = path[0]
        if gap(root) > .12 and gap(path[1]) > .10:
            attached = any(owner[f] != i and records[owner[f]]['layer_role'] != abi.AH_CARD_LAYER_BASE
                           for q in rail[0] for _, _, f, _ in cards.find_nearest_range(Vector(q), .12))
            if not attached and visible_root(root, i):
                orphans.append(i)
        # Compare both projected wings with the local silhouette. A
        # thick blade on a thin source flyaway has a supported centreline.
        for label, (look, right, up) in zip(projected, screens):
            run = 0.
            src_ray = linear @ Vector(-look)
            for j, step in enumerate(np.diff(path, axis=0)):
                lateral, rise = abs(step @ right), abs(step @ up)
                if lateral < 1.35*rise or lateral < 1e-6:
                    run = 0.
                    continue
                count = max(1, int(np.ceil(lateral/.035)))
                for t in (np.arange(count)+.5)/count:
                    section = rail[j]*(1.-t) + rail[j+1]*t
                    mid = section.mean(axis=0)
                    span_up = abs((section[-1] - section[0]) @ up)
                    if abs(mid @ right) < 1.15 or span_up < .10:
                        run = 0.
                        continue
                    def support(offset):
                        start = inv @ Vector(center + radius*(mid + 6.*look + offset*up))
                        return source.ray_cast(start, src_ray)[0]
                    if sum(support(h) for h in np.arange(-4, 5)*.025) <= 4:
                        run += lateral/count
                    else:
                        run = 0.
                    if run >= .20:
                        break
                if run >= .20:
                    projected[label].append(i)
                    break
        # Integrate projected unsupported arclength at sub-row pitch.
        # Crediting a whole long interval to a single bad endpoint gives
        # spurious paddles on tight, nearly edge-on returns.
        length = np.zeros(len(screens))
        for j, step in enumerate(np.diff(path, axis=0), 1):
            count = max(1, int(np.ceil(np.linalg.norm(step)/.05)))
            active = [(k, screen, abs(step @ screen[1]), step @ screen[2])
                      for k, screen in enumerate(screens) if abs(step @ screen[1]) > abs(step @ screen[2])]
            active_views = {item[0] for item in active}
            for k in range(len(screens)):
                if k not in active_views:
                    length[k] = 0.
            if not active:
                continue
            for sample in range(count):
                t = (sample+.5)/count
                section = rail[j-1]*(1-t)+rail[j]*t
                mid = section.mean(axis=0)
                if np.linalg.norm(section[-1]-section[0]) < .12 or gap(mid) < .12:
                    length[:] = 0.
                    continue
                for k, screen, lateral, rise in active:
                    if outside(mid, screen) and any(outside(q, screen) for q in section[::2]):
                        length[k] += np.hypot(lateral, rise)/count
                    else:
                        length[k] = 0.
                if max(length) > .25:
                    break
            if max(length) > .25:
                paddles.append(i)
                break
    # A lit nape return can project onto the dark skull cavity. Classify
    # by the complete 3D path and GLB support, independent of its color.
    # Both aperture masks and every collision check still see that card.
    collar = np.array([fixture in NONROUND_FIXTURES and r['layer_role'] == abi.AH_CARD_LAYER_LINING and
                       r['feature_role'] == 8 and _supported_collar(path, gap)
                       for r, path in zip(records, paths, strict=True)])
    report.update(orphans=orphans, unsupported=paddles, projected=projected, aperture={},
                  collar_cards=np.flatnonzero(collar).tolist())
    for yaw in (0, -32, 32):
        a = np.radians(yaw)
        right = np.array([-np.sin(a), np.cos(a), 0.])
        look = normalized(np.array([right[1], -right[0], .1051]))
        up = np.cross(look, right)
        pitch = .025
        z, y = np.mgrid[-76:38, -29:30]*pitch
        ref, solid, optical = [np.full(y.shape, -np.inf) for _ in range(3)]
        ray = Vector(-look)
        source_ray = linear @ ray
        layers = np.full(y.shape, -1)
        wall = np.full(y.shape, np.nan)
        on_collar = np.zeros(y.shape, dtype=bool)
        on_liner = np.zeros(y.shape, dtype=bool)
        for ix in np.ndindex(y.shape):
            origin = Vector(y[ix]*right+z[ix]*up+look*6.)
            ok, h, _, _ = source.ray_cast(inv @ (Vector(center)+origin*radius), source_ray)
            if ok:
                ref[ix] = (matrix @ h - Vector(center)).dot(-ray)/radius
            p, _, face, distance = cards.ray_cast(origin, ray)
            if p is None:
                continue
            solid[ix] = 6.-distance
            layers[ix] = records[owner[face]]['layer_role']
            for _ in range(32):
                if opaque(p, face):
                    optical[ix] = -p.dot(ray)
                    # A free plait at the far cheek is not a wall sample.
                    # Its pigment is measured along the branch above. It
                    # still participates in both depth masks below.
                    pendant = (groups[owner[face]] == abi.AH_CARD_MOTION_BRAID and
                               abs(p.y) > .50 and optical[ix] <= ref[ix]+.15)
                    # At 32 degrees a visible side curl can have negative
                    # camera depth. Restrict wall colour to the skull cavity
                    # in head coordinates. Both aperture masks still see it.
                    backwall = fixture not in NONROUND_FIXTURES or (p.x < -.26 and abs(p.y) < .58)
                    if ref[ix] < -.15 and optical[ix] < -.15 and not pendant and backwall:
                        wall[ix] = result['colors'][triangles[face], :3].mean(axis=0) @ [.2126, .7152, .0722]
                        on_collar[ix] = collar[owner[face]]
                        on_liner[ix] = liners[owner[face]]
                    break
                p, _, face, _ = cards.ray_cast(p+ray*1e-5, ray)
                if p is None:
                    break
        def on_return(ix, depth):
            return gap(y[ix]*right + z[ix]*up + depth*look) < .27

        mouth, intrusion, opaque_hits = _aperture_masks(ref, solid, optical, on_return)
        core = mouth & (abs(y) < .45) & np.isfinite(wall) & (z > -1.6)
        raw = core
        raw_adjacent = raw[:, 1:] & raw[:, :-1]
        lit = raw & on_collar
        # Measure discontinuities across the entire return, especially
        # the boundary between the liner and a visible shared surface.
        core = raw & ~on_collar
        adjacent = core[:, 1:] & core[:, :-1]
        core = core & ~on_liner
        report['aperture'][str(yaw)] = dict(area=int(mouth.sum()), solid=int(intrusion.sum()),
            raw_wall_samples=int(raw.sum()), liner_samples=int((raw & on_liner).sum()),
            raw_wall_p90=float(np.percentile(wall[raw], 90)) if raw.any() else None,
            raw_wall_luma=float(np.median(wall[raw])) if raw.any() else None,
            raw_stripe_p90=float(np.percentile(abs(np.diff(wall, axis=1))[raw_adjacent], 90))
                           if raw_adjacent.any() else None,
            collar_samples=int(lit.sum()),
            collar_luma=float(np.median(wall[lit])) if lit.any() else None,
            wall_samples=int(core.sum()), wall_p90=float(np.percentile(wall[core], 90)) if core.any() else None,
            stripe_p90=float(np.percentile(abs(np.diff(wall, axis=1))[adjacent], 90)) if adjacent.any() else None,
            alpha=int(opaque_hits.sum()), by_layer=np.bincount(layers[intrusion], minlength=4).tolist(),
            patch_R2=largest_connected_hole(intrusion)*pitch**2)
        if not yaw:
            report['blades'] = fringe_frames(rows, records, result)
            report['notches'] = fringe_notches(ref[36:96], optical[36:96], pitch)
            tips = report['blades'].pop('tips', [])
            report['hem'] = fringe_registration(ref[36:96], optical[36:96], pitch, tips, up, z[36, 0],
                                                full_source=(ref[:96], z[0, 0]))
            brow = (slice(78, None), slice(10, -10))
            report['fringe'] = _fringe_measure(ref[brow], solid[brow], pitch)
            report['optical_fringe'] = _fringe_measure(ref[brow], optical[brow], pitch)
            report['wall_luma'] = float(np.median(wall[core])) if core.any() else None
    return report


def assert_realistic_geometry(test, report):
    """All distances are normalized by skull radius, independently of tessellation."""
    test.assertEqual(report['optical_islands'], [], 'Detached or discontinuous wind tip')
    test.assertEqual(report['blunt_turns'], [], 'Broad end or return on a projected wisp')
    test.assertEqual(report['jaw_bands'], [], 'Horizontal rear band across the jaw')
    test.assertEqual(report['orphans'], [], 'Unseated, optically exposed start')
    test.assertEqual(report['unsupported'], [], 'Broad unsupported silhouette span')
    test.assertEqual(set(report['aperture']), {'0', '-32', '32'})
    for yaw, view in report['aperture'].items():
        test.assertEqual(view['solid'], 0, (yaw, view))
        test.assertEqual(view['alpha'], 0, (yaw, view))
        test.assertEqual(view['patch_R2'], 0., (yaw, view))
        # The same vertices can be the first hit from behind. Compare them
        # to the source outside, and keep checking aperture geometry here.
        if view.get('collar_samples', 0) >= 20:
            test.assertGreater(view['collar_luma'] + .004, .30*report['pigment_luma'], (yaw, view))
            test.assertLess(view['collar_luma'], 1.25*report['pigment_luma'] + .008, (yaw, view))
        if view['wall_samples']:
            test.assertGreater(view['wall_p90'], .24*report['pigment_luma'], (yaw, view))
            if view['stripe_p90'] is not None:
                test.assertLess(view['stripe_p90'], .72*report['pigment_luma']+.004, (yaw, view))
    test.assertEqual(set(report['projected']), {'front', 'front34R', 'front34L', 'crown'})
    for view, cards in report['projected'].items():
        test.assertFalse(cards, (view, cards))
    if report['wall_luma'] is not None:
        test.assertGreater(report['wall_luma'], .20*report['pigment_luma'], report)
    test.assertGreaterEqual(min(report['cheek_span_R']), .70, report)
    fringe = report['fringe']
    if fringe['closed']:
        test.assertLess(fringe['slot_R'], .30, fringe)
        test.assertLess(report['optical_fringe']['slot_R'], .40, report)
        test.assertLessEqual(report['optical_fringe']['missing_pct'], 10., report)
        if abs(fringe['source_deg']) >= 20.:
            test.assertGreater(fringe['cards_deg']/fringe['source_deg'], .20, fringe)
    if 'raised' in report:
        hook = report['raised']
        test.assertGreaterEqual(hook['rise'], .75, hook)
        test.assertGreater(hook['return_R'], .065, hook)
        test.assertGreater(hook['span_R'], .15, hook)
    if 'tail_return_R' in report:
        test.assertGreater(min(report['tail_return_R']), .20, report)
    if 'braid' in report:
        braid = report['braid']
        test.assertGreaterEqual(braid['mounted'], 4, braid)
        test.assertGreater(braid['mounted_R'], 1., braid)
        test.assertGreaterEqual(braid['core'], 3, braid)
        test.assertEqual(braid['gaps'], 0, braid)
        test.assertGreaterEqual(braid['descending'], 3, braid)
        test.assertGreaterEqual(braid['gather'], 2, braid)
        test.assertGreaterEqual(braid['width_R'], .215, braid)
        test.assertGreaterEqual(braid['exchanges'], 5, braid)
        test.assertEqual(len(braid['knot_z_R']), 8, braid)
        test.assertGreater(braid['min_luma'], .40*report['pigment_luma'], braid)
        for key in ('front34L_mounted', 'front34L_pendant', 'crown_mounted', 'crown_pendant'):
            test.assertGreater(braid['visible'][key], .50, braid)
    if 'puff_deficit_R' in report:
        test.assertLess(max(report['puff_deficit_R']), .08, report)
        test.assertEqual(len(report['puffs']), 2)
        for puff in report['puffs']:
            test.assertGreaterEqual(puff['arcs'], 2, puff)
            test.assertGreater(puff['return_R'], .25, puff)
        # A layered J can have a vertical inner face behind a sweeping
        # outer rail. Measure the actual sweep in 3D when available.
        if 'lock_flow' in report:
            sweep = report['lock_flow']
            test.assertGreater(sweep['sweep_p90_deg'], 35., sweep)
            test.assertGreater(sweep['sweep_R'], .40, sweep)
            test.assertGreater(fringe['cards_deg']*fringe['source_deg'], 0., fringe)
        else:
            test.assertGreater(fringe['cards_deg']/fringe['source_deg'], .58, fringe)
        test.assertGreater(report['optical_fringe']['cards_deg']/fringe['source_deg'], .42, fringe)
    for tie in report.get('ties', []):
        test.assertGreaterEqual(tie['arcs'], 6, tie)
        test.assertGreater(tie['underside_R'], -.30, tie)
        test.assertGreater(tie['volume'], .70, tie)


def run_path_a_fixture(test, name):
    import bpy
    path = PATH_A_FIXTURES[name]
    test.assertTrue(path.is_file(), f'Missing Path A fixture: {path}')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    test.assertEqual(len(meshes), 1)
    snapshot = abi.MeshSnapshot(bpy.context.evaluated_depsgraph_get(), meshes[0])
    options = solve_options(front=1)
    options.strand_count = 99999999
    size = 2048 if name == 'p2_ex04' else 1024
    cfg = abi.make_card_v2_config(
        style_mode=abi.AH_CARD_STYLE_REALISTIC_MH_STRIP,
        material_mode=abi.AH_CARD_MATERIAL_ALPHA_ATLAS,
        triangle_budget=30000, atlas_width=size, atlas_height=size, tile_count=16,
    )
    solve_start = time.perf_counter()
    result = abi.solve_cards_v2(snapshot.data, options, cfg)
    solve_seconds = time.perf_counter() - solve_start
    assert_realistic_open_contract(test, result, 30000)
    ribbon_metrics = verify_ribbon_geometry(test, result)
    ribbon_metrics.update(verify_developable_ribbons(test, result))
    redundancy = ribbon_redundancy_metrics(result)
    source_coverage = source_exterior_coverage_metrics(result, snapshot)
    interpenetration = card_interpenetration_metrics(result)
    crown_alpha = crown_alpha_coverage(result, source=meshes[0])
    shingle_order = crown_shingle_order(result)
    shoulder_roots = shoulder_root_exposure(result)
    volume = volumetric_metrics(result, meshes[0])
    atlas_metrics = {str(cutoff): atlas_cutoff_metrics(result, cutoff) for cutoff in (.42, .50)}
    ranges = result['card_ranges']
    guides = result['motion_rig']['guides']
    card_vertices = [result['vertices'][int(r['first_vertex']):int(r['first_vertex'] + r['vertex_count'])] for r in ranges]
    centers = np.array([v.mean(axis=0) for v in card_vertices])
    groups = guides[ranges['structural_lock_id']]['group_kind']
    inner = np.isin(ranges['layer_role'], [abi.AH_CARD_LAYER_LINING, abi.AH_CARD_LAYER_BASE])
    card_tangents = []
    for v, rec in zip(card_vertices, ranges):
        columns = 2 if rec['index_count'] == (rec['vertex_count'] // 2 - 1) * 6 else 3
        rows = v.reshape(-1, columns, 3)
        card_tangents.append(normalized(rows[-1].mean(axis=0) - rows[0].mean(axis=0)))
    card_tangents = np.asarray(card_tangents)
    d2 = np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(d2, np.inf)
    nearest = np.argmin(d2, axis=1)
    crown_ids = np.flatnonzero(groups == abi.AH_CARD_MOTION_LOOSE)
    crown_tangent_coherence = float(np.median(np.abs(np.sum(card_tangents[crown_ids] * card_tangents[nearest[crown_ids]], axis=1)))) if len(crown_ids) else 1.
    feature_coverage = {}
    for group_name, group_id in (('braid', abi.AH_CARD_MOTION_BRAID), ('tail', abi.AH_CARD_MOTION_TAIL), ('loose', abi.AH_CARD_MOTION_LOOSE)):
        ids = np.flatnonzero(groups == group_id)
        if not len(ids):
            continue
        intervals = np.array([(card_vertices[i][:, 2].min(), card_vertices[i][:, 2].max()) for i in ids])
        bins = np.linspace(float(intervals[:, 0].min()), float(intervals[:, 1].max()), 29)
        feature_coverage[group_name] = 100. * float(np.mean([np.any((intervals[:, 0] <= b) & (intervals[:, 1] >= a)) for a, b in zip(bins[:-1], bins[1:])]))
    stems = np.flatnonzero(ranges['feature_role'] == 7)
    roof = np.flatnonzero((ranges['feature_role'] == 0) & (ranges['layer_role'] == abi.AH_CARD_LAYER_BODY))
    rise = None
    if len(stems) and len(roof):
        rise = float((max(card_vertices[i][:, 2].max() for i in stems) -
                      max(card_vertices[i][:, 2].max() for i in roof)) / result['motion_rig']['skull_radius'])
    updo_ids = np.flatnonzero(ranges['feature_role'] == 9)
    if len(updo_ids):
        intervals = np.array([(card_vertices[i][:, 2].min(), card_vertices[i][:, 2].max()) for i in updo_ids])
        bins = np.linspace(float(intervals[:, 0].min()), float(intervals[:, 1].max()), 15)
        feature_coverage['updo_bun'] = 100. * float(np.mean([np.any((intervals[:, 0] <= b) & (intervals[:, 1] >= a)) for a, b in zip(bins[:-1], bins[1:])]))
    # Report IDs and roles so a dark streak can be distinguished from
    # missing geometry or a shader issue in the companion solid-ID render.
    luma = result['colors'][:, :3] @ np.array([.2126, .7152, .0722])
    dark = []
    registration = realistic_geometry_metrics(result, snapshot, meshes[0], name)
    # Test the registered recess separately. A shared two-sided wall,
    # unpaired LINING or any exterior surface still has to carry pigment.
    liners = set(registration['cavity']['ids'])
    for i, rec in enumerate(ranges):
        first, size = int(rec['first_vertex']), int(rec['vertex_count'])
        tone = luma[first:first+size]
        if np.any(tone < 0.) or (i not in liners and np.mean(tone < .018) >= .25):
            dark.append(dict(card=i, layer=int(rec['layer_role']), feature=int(rec['feature_role']),
                             median=float(np.median(tone)), minimum=float(tone.min())))
    shape = nonround_metrics(result, snapshot, meshes[0], options) if name in NONROUND_FIXTURES else None
    pigment = shape['albedo'] if shape else exposed_pigment(result, snapshot, meshes[0])
    registration['shell'] = pigment['shell']
    continuity = lock_continuity(result, abi._view(snapshot.data.positions_xyz, snapshot.data.vertex_count, 3))
    albedo = atlas_albedo_ratio(result)
    rim = frontal_rim_metrics(result)
    full_locks = full_lock_metrics(result)
    print('PATH_A_GEOMETRY', name, json.dumps({
        'registration': registration, 'shape': shape, 'continuity': continuity, 'frontal_rim': rim, 'full_locks': full_locks,
        'cards': int(len(ranges)), 'triangles': int(len(result['indices'])), 'solve_sec': round(solve_seconds, 3),
        'raised_cards': int(len(stems)), 'raised_above_body_R': rise,
        'shoulder_roots': shoulder_roots,
        'volume': volume,
        'pigment': dict(median_luma=float(np.median(luma)), dark_cards=len(dark), examples=dark[:16],
                        atlas_linear_ratio=albedo),
        'avg_tris_per_card': float(len(result['indices']) / max(1, len(ranges))),
        'inner_pct': float(100. * ranges['index_count'][inner].sum() / ranges['index_count'].sum()),
        'closed_tubes': int(np.count_nonzero(ranges['is_closed_tube'])),
        'segments_min': int(min(int(r['vertex_count'] // (2 if r['index_count'] == (r['vertex_count'] // 2 - 1) * 6 else 3) - 1) for r in ranges)),
        'segments_max': int(max(int(r['vertex_count'] // (2 if r['index_count'] == (r['vertex_count'] // 2 - 1) * 6 else 3) - 1) for r in ranges)),
        'ribbon': ribbon_metrics, 'redundancy': redundancy, 'source_coverage': source_coverage,
        'interpenetration': interpenetration, 'crown_alpha': crown_alpha, 'shingle_order': shingle_order,
        'atlas': atlas_metrics, 'motion_1to1': bool(len(guides) == len(ranges)),
        'feature_axial_coverage_pct': feature_coverage, 'crown_neighbor_tangent_median': crown_tangent_coherence
    }, sort_keys=True), flush=True)
    # Log every measured fixture before applying the strict quality gates.
    assert_realistic_geometry(test, registration)
    assert_cavity_pigment(test, registration['cavity'])
    assert_shell_pigment(test, registration['shell'])
    assert_depth_courses(test, registration['courses'], waves=bool(shape))
    test.assertLessEqual(interpenetration['intersecting_tris_pct'], 11.18)
    if name == 'Bun_Braid_P2':
        test.assertLessEqual(interpenetration['intersecting_tris_pct'], 11.10)
    roof = interpenetration['by_height']['crown']
    test.assertLessEqual(100*roof['intersecting'], 13.13*roof['triangles'], roof)
    assert_full_locks(test, full_locks, bob=name in ('p2_ex04', 'h35_ex04'))
    test.assertEqual(len(dark), 0, f'Dark cards on {name}: {dark[:8]}')
    assert_fiber_contrast(test, result)
    assert_lock_continuity(test, continuity)
    assert_frontal_rim(test, rim)
    test.assertEqual(full_locks['short'], 0)
    if name == 'p2_ex12':
        assert_free_fringe(test, continuity)
    locks = volume['locks']
    test.assertEqual(locks['all']['three_col_pct'], 100.)
    test.assertGreaterEqual(locks['all']['camber_over_width'], .035)
    test.assertGreaterEqual(locks['all']['width_R'], .13)
    test.assertLess(locks['all']['aspect'], 30.)
    for tier in ('lining', 'base', 'body', 'breakup'):
        test.assertGreater(locks[tier]['cards'], 0, f'Missing {tier} course')
    test.assertLess(locks['breakup']['aspect'], 80.)
    lower = volume['radial']['lower']['order']['base_outside_body']
    test.assertGreater(lower['rays'], 0, 'No overlapping lower-skirt BASE/BODY samples')
    test.assertEqual(lower['inverted'], 0, lower)
    test.assertLess(ranges['index_count'][inner].sum(), .35*ranges['index_count'].sum())
    if shape:
        assert_nonround(test, shape)
        test.assertGreaterEqual(continuity['through'], 8, continuity)
        if name == 'p2_ex11':
            test.assertTrue(.85 <= shape['waves']['back_high']['retention'][0] <= 1.50, shape['waves']['back_high'])
    else:
        section = registration['section']
        if name == 'Bun_Braid_P2':
            test.assertTrue(section['cupped'], section)
            assert_pendant_returns(test, registration['pendant_returns'])
        assert_fringe_section(test, section)
        cupped = section['cupped']
        assert_sculpted_fringe(test, registration['blades'], registration['notches'], cupped=cupped)
        assert_prismatic_blades(test, registration['blades'], registration['hem'], cupped=cupped)
        assert_curved_locks(test, registration['lock_flow'], hooked=name == 'Blue_Hair_No_Headband_P2',
                            cupped=cupped)
        if name in ('h35_ex04', 'p2_ex04'):
            assert_plume(test, registration['plume'])
    crown = volume['radial']['crown']
    test.assertLess(abs(crown['exterior_offset_R']['body']['median']), .10)
    if name in ('h35_ex04', 'p2_ex04'):
        test.assertGreater(len(result['indices']), 24000)
    if name == 'h35_ex04':
        test.assertGreater(crown['paired_rays'], 1000)
        test.assertGreater(crown['utilization_pct'], 10.)
    if name == 'Bun_Braid_P2':
        coil = volume['bun']
        # The gather is behind the crown in +X-front coordinates. A short
        # isolated arch there cannot be a full sweep or part of the coil.
        rig = result['motion_rig']
        for i, rec in enumerate(ranges):
            if rec['layer_role'] not in (abi.AH_CARD_LAYER_BODY, abi.AH_CARD_LAYER_BREAKUP):
                continue
            if rec['feature_role'] in (5, 9):  # plait or bun
                continue
            q = (_card_rows(result, rec).mean(axis=1) - rig['head_center']) / rig['skull_radius']
            apex = q[q[:, 2].argmax()]
            if apex[0] < 0. and apex[2] > .90 and np.linalg.norm(np.diff(q, axis=0), axis=1).sum() < 1.2:
                test.assertLessEqual(apex[2] - max(q[0, 2], q[-1, 2]), .06, f'Loop above gather on card {i}')
        test.assertGreater(coil['seam_probes'], 1000)
        test.assertLessEqual(coil['step_p95_deg'], 18.)
        test.assertGreaterEqual(coil['backed_pct'], 96.)
    assert_manifold_order(test, interpenetration, crown, len(ranges))
    if name == 'h35_ex04':
        rim = interpenetration['periphery']
        test.assertLess(rim['intersecting'], .30 * rim['triangles'], f'Flared shoulder intersections: {rim}')
    # Two hemispheres of card surface at the largest fitted head radius.
    # Keep absolute area in the log only. Independent source-distance gates
    # below prevent coincident cards from satisfying the volume contract.
    test.assertGreater(interpenetration['total_card_area_over_R2'], 4.*np.pi,
                       'Insufficient scale-normalized ribbon surface')
    test.assertEqual(shoulder_roots['exposed'], 0, f'Exposed BODY launch edge: {shoulder_roots}')
    # The same minimum applies to every style. Sample the original mesh,
    # including the lower skirt, with the independent nearest-triangle BVH.
    test.assertGreaterEqual(source_coverage['within_0.06R_pct'], 86.,
                            'Near-surface coverage fell below the full-volume floor')
    test.assertGreaterEqual(source_coverage['within_0.10R_pct'], 91.,
                            'Exterior silhouette has unsupported source regions')
    test.assertLess(redundancy['duplicate_cards_pct'], 18.,
                    'Too many same-layer duplicates along the full arc')
    test.assertLess(redundancy['batch1_duplicate_cards_pct'], 50.,
                    'Original Batch 1 duplicate ceiling regressed')
    test.assertLessEqual(redundancy['max_stack_depth'], 8, redundancy['peak_stack'])
    assert_crown_alpha(test, crown_alpha)
    assert_crown_shingles(test, shingle_order)
    if name == 'p2_ex06':
        test.assertGreaterEqual(crown_alpha['views']['36']['whorl_pct'], 98.)
        test.assertIsNotNone(rise, 'Missing raised stem or continuous BODY roof')
        test.assertGreater(rise, 0., 'The ahoge must rise above the roof')
    if name in ('p2_ex12', 'Blonde_Twintails_P2', 'Blue_Hair_No_Headband_P2'):
        band = 'upper' if name == 'p2_ex12' else 'lower'
        for side in ('negative_y', 'positive_y'):
            key = f'{band}_{side}'
            test.assertIn(key, source_coverage['outer_sides'])
            support = source_coverage['outer_sides'][key]
            test.assertLessEqual(support['median_gap_R'], .10, f'Unsupported {key} silhouette: {support}')
    if name == 'Bun_Braid_P2':
        # Preserve the absolute braid crossing ceiling alongside the global rate.
        test.assertLessEqual(interpenetration['body_body_tri_pairs'], 19520)
        braid_ids = np.flatnonzero(groups == abi.AH_CARD_MOTION_BRAID)
        test.assertGreater(len(braid_ids), 0, 'Braid motion group must be populated')
        braid_z = np.array([(card_vertices[i][:, 2].min(), card_vertices[i][:, 2].max()) for i in braid_ids])
        z0, z1 = float(braid_z[:, 0].min()), float(braid_z[:, 1].max())
        bins = np.linspace(z0, z1, 29)
        covered = [np.any((braid_z[:, 0] <= b) & (braid_z[:, 1] >= a)) for a, b in zip(bins[:-1], bins[1:])]
        test.assertGreaterEqual(sum(covered) / len(covered), .98, 'Hanging braid has an axial coverage hole')
        updo = ranges['feature_role'] == 9
        test.assertGreater(np.count_nonzero(updo), 0, 'Bun/relief cards must be present')
        updo_z = np.array([(card_vertices[i][:, 2].min(), card_vertices[i][:, 2].max())
                           for i in np.flatnonzero(updo)])
        bins = np.linspace(float(updo_z[:, 0].min()), float(updo_z[:, 1].max()), 15)
        feature_coverage['updo_bun'] = 100. * float(np.mean([np.any((updo_z[:, 0] <= b) & (updo_z[:, 1] >= a))
                                                               for a, b in zip(bins[:-1], bins[1:])]))
    elif name == 'Blonde_Twintails_P2':
        tail = centers[groups == abi.AH_CARD_MOTION_TAIL]
        test.assertGreater(len(tail), 0, 'Tail tie motion group must be populated')
        self_span = np.ptp(tail[:, 2])
        test.assertGreater(self_span, .04, 'Tail collar/arch must have vertical continuity')
    else:
        loose = centers[groups == abi.AH_CARD_MOTION_LOOSE]
        test.assertGreater(len(loose), 0, 'Loose cape/plume motion group must be populated')
        test.assertGreater(np.ptp(loose[:, 2]), .04, 'Loose cape/plume collapsed to a point')


def run_fixture(test, name):
    if name in PATH_A_FIXTURES:
        return run_path_a_fixture(test, name)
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
    def test_ribbon_hinges_reject_second_split_bow_ties_and_inverted_corners(self):
        def grid(points):
            split = [0, 1, 2, 0, 2, 3]
            uv = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
            return dict(vertices=np.array(points, dtype=float), normals=np.tile([0., 0., 1.], (4, 1)),
                        indices=np.array(split).reshape(2, 3), quads=np.arange(4)[None],
                        index_uv=uv[split], quad_index_uv=uv)

        plane = grid([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
        verify_developable_ribbons(self, plane)
        for bad in (grid([(0, 0, 0), (1, 0, 0), (.51, .51, .5), (0, 1, 0)]),
                    grid([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])):
            with self.assertRaises(AssertionError):
                verify_developable_ribbons(self, bad)
        plane['normals'][1] *= -1
        with self.assertRaises(AssertionError):
            verify_developable_ribbons(self, plane)
        plane['normals'][1] *= -1
        plane['index_uv'][1] = [0., 0.]
        with self.assertRaises(AssertionError):
            verify_developable_ribbons(self, plane)


    def test_scrolls_reject_buried_rise_tent_and_merged_curtain(self):
        def measure(*, hidden=False, wide=False, wire=False, flat=False, coincident=False, shallow=False):
            rows, records, colors = [], [], []
            for side in (-1, 1):
                for i in range(3):
                    lane = 0 if coincident and i == 1 else i
                    t = np.linspace(0., np.pi, 17)
                    p = np.column_stack((.84+.16*np.sin(t)-lane*.035,
                                         side*(.04+(.31+.054*lane)*(1.-np.cos(t))),
                                         .63+(.36+.05*lane)*np.sin(t)-.16*(t/np.pi)**3))
                    if shallow:
                        p[:, 2] = .70 + .106*np.sin(t) - .34*(t/np.pi)**4
                    tangent = normalized(np.gradient(p, axis=0))
                    b = normalized(np.cross(tangent, [1., 0., 0.]))
                    n = np.cross(b, tangent)
                    width = .18 if wide and side == 1 and i == 1 else (.09 if wire else .15)
                    strip = np.stack((p-width*(.5*b+.05*n), p+width*.10*n, p+width*(.5*b-.05*n)), axis=1)
                    rows.append(strip)
                    records.append(dict(feature_role=1, layer_role=abi.AH_CARD_LAYER_BODY, first_vertex=len(colors)))
                    colors.extend(np.tile(np.array([1. if not flat else .26, 1., 1.])[:, None], (len(p), 3)))
            return frontal_scrolls(rows, records, np.array(colors), np.zeros(3), 11.,
                                   lambda i, q, eye: not hidden or q[2] > .93)

        good = measure()
        assert_frontal_scrolls(self, good)
        for key in ('hidden', 'wide', 'wire', 'flat', 'coincident', 'shallow'):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                assert_frontal_scrolls(self, measure(**{key: True}))
        # A peaked roof with the correct gross height and diameter has
        # no trough, even if the projecting locks beneath it are sound.
        t = np.linspace(0., 1., 15)
        tent = {}
        for side in (-1, 1):
            p = np.column_stack((.92-.03*t, side*.68*t, 1.18-.58*t))
            tent[side] = [p[:, None, :] + np.array([[0., -.04, 0.], [0., 0., .01], [0., .04, 0.]])]
        for key in ('front', 'left'):
            az, el = np.radians(ARCH_VIEWS[key])
            eye = 11.*np.array([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)])
            report = measure()
            view = scroll_silhouette(tent, eye, np.zeros(3), 11.)
            self.assertLess(view['saddle_R'], .04)
            report['views'][key] = view
            with self.assertRaises(AssertionError):
                assert_frontal_scrolls(self, report)

    def test_shell_pigment_rejects_shared_soot_and_cross_lock_bleed(self):
        outer = np.zeros((6, 3, 3))
        outer[..., 0] = -.95
        inner = outer.copy()
        inner[..., 0] += .032
        records = [dict(layer_role=layer, feature_role=8)
                   for layer in (abi.AH_CARD_LAYER_BASE, abi.AH_CARD_LAYER_LINING)]
        self.assertListEqual(cavity_liners(records, [outer, inner]).tolist(), [False, True])
        for pair in ([inner, outer], [outer, outer], [outer, inner+.18]):
            self.assertFalse(cavity_liners(records, pair).any())
        cavity = dict(pairs=1, upper_samples=16, lower_samples=8,
                      upper_ratio=.052, lower_ratio=.55, exterior_dark_hits=0)
        assert_cavity_pigment(self, cavity)
        for defect in (dict(pairs=0), dict(upper_ratio=.8), dict(upper_ratio=.0),
                       dict(lower_ratio=.07), dict(exterior_dark_hits=1)):
            with self.assertRaises(AssertionError):
                assert_cavity_pigment(self, cavity | defect)

        pink = [.92, .52, .75]
        blue = [.044, .072, .59]
        ice = [.84, .93, 1.]
        ref = np.tile([pink, blue, ice], (80, 1))
        lower = np.arange(len(ref)) % 3 != 1
        assert_shell_pigment(self, swatch_error(ref, ref.copy(), lower))
        stained = ref.copy()
        stained[::3] *= .034
        for bad in (stained, np.roll(ref, 1, axis=0), np.tile(ref.mean(axis=0), (len(ref), 1))):
            with self.assertRaises(AssertionError):
                assert_shell_pigment(self, swatch_error(ref, bad, lower))

    def test_lit_collar_requires_a_descending_source_backed_return(self):
        t = np.linspace(0., 1., 19)
        path = np.column_stack((-1.12 + .45*t, .24-.14*np.sin(np.pi*t), -.56-.98*t))
        self.assertTrue(_supported_collar(path, lambda p: .07))
        self.assertFalse(_supported_collar(path, lambda p: .31 if p[2] < -1.32 else .01))
        self.assertFalse(_supported_collar(path, lambda p: .16))
        self.assertFalse(_supported_collar(path + [.58, 0., 0.], lambda p: .01))
        self.assertFalse(_supported_collar(path[::-1], lambda p: .01))
        self.assertFalse(_supported_collar(path * [1., 1., .20], lambda p: .01))

    def test_subarches_distinguish_source_curls_from_a_floating_sheet(self):
        def measure(offset):
            def ray(q, d):
                x = .98 if q[2] >= .60 else .74
                src = q @ d + (x-q[0])/d[0]
                return src, src + offset
            return heart_lobes(np.zeros(3), 12., ray)

        supported = measure(0.)
        self.assertGreater(supported['front']['1']['raw_filled'], .9)
        assert_heart_lobes(self, supported)
        # A shelf only .08R in front passes the individual .10R peak
        # limit. It must still fail the area test.
        with self.assertRaises(AssertionError):
            assert_heart_lobes(self, measure(.08))

    def test_heart_lobes_reject_chord_at_last_open_ray(self):
        def measure(block):
            def cast(q, d):
                _, y, z = q
                # The only fault is on the last open row of the right
                # lobe, in the left oblique. A single eroded row hides it.
                lip = .45 + .20*(1.-(abs(y)/.225-1.)**2)
                x = .96 if z >= lip else .65
                bridge = block and d[1] > .35 and .11 < y < .34 and 0 < lip-z <= 1./160.
                return q @ d + (x-q[0])/d[0], q @ d + ((.87 if bridge else x-.08)-q[0])/d[0]
            return heart_lobes(np.zeros(3), 12., cast)

        assert_heart_lobes(self, measure(False))
        bad = measure(True)
        self.assertGreater(bad['left']['1']['crossings'], 0)
        with self.assertRaises(AssertionError):
            assert_heart_lobes(self, bad)

    def test_crest_frames_reject_twist_and_fold(self):
        u = np.linspace(0., np.pi, 21)
        p = np.column_stack((.36*np.cos(u), np.zeros_like(u), .84+.36*np.sin(u)))
        b = np.broadcast_to([0., .05, 0.], p.shape).copy()
        rec = dict(layer_role=abi.AH_CARD_LAYER_BODY, feature_role=0)

        def measure(center, wing):
            strip = np.stack((center-wing, center, center+wing), axis=1)
            return crest_frames([strip], [rec], {})

        assert_crest_frames(self, measure(p, b))
        twist, dent = b.copy(), p.copy()
        twist[10, 2] += .01
        dent[10, 2] -= .10
        for bad in (measure(p, twist), measure(dent, b)):
            with self.assertRaises(AssertionError):
                assert_crest_frames(self, bad)

    def test_curtain_arch_rejects_tent_and_plastered_temple(self):
        t = np.linspace(0., 1., 21)
        rec = dict(layer_role=abi.AH_CARD_LAYER_BODY)
        rows = []
        for side in (-1, 1):
            p = np.column_stack((.78+.31*np.sin(t*np.pi), side*(.035+.76*t),
                                 .58+.42*np.sin(t*np.pi)-.27*t))
            rows.append(p[:, None, :] + np.array([[0., -.055, 0.], [0., 0., 0.], [0., .055, 0.]]))

        def sample(strips, wall=False):
            def depths(q, ray):
                floor = q @ ray-.22
                # Solid wall behind just the viewer-right oblique roll.
                filled = wall and ray[1] > .35 and q[1] > 0
                return floor, q @ ray if filled else floor
            return curtain_arch(strips, [rec, rec], np.zeros(3), 12., depths)

        assert_curtain_arch(self, sample(rows))
        with self.assertRaises(AssertionError):
            assert_curtain_arch(self, sample(rows, wall=True))
        for side in (0, 1):
            tent = [p.copy() for p in rows]
            tent[side][:, :, 2] = (1.12-.7*t)[:, None]
            with self.assertRaises(AssertionError):
                assert_curtain_arch(self, sample(tent))

    def test_perspective_sky_rejects_rear_dome_and_one_pixel_cleft(self):
        y = np.arange(-220, 221)*.005
        pixel = 36.*11.8/(512*55.)
        # A 340 px wide crop is reduced to 120 px in the comparison sheet.
        # The entire source saddle must survive, including the lower lip.
        part = .16
        src = 1.27 + np.maximum(.154*np.exp(-((y+.12)/.17)**2),
                                .124*np.exp(-((y-.35)/.12)**2))

        def view(solid, opaque):
            return dict(sky=sky_saddle(y, src, solid, opaque, pixel))

        centered = 1.3 - .095*np.exp(-(y/.10)**2)
        assert_center_part(self, center_part(y, centered))
        for bad in (1.3 - .10*np.exp(-((y-.34)/.12)**2), np.maximum(centered, 1.34-abs(y))):
            with self.assertRaises(AssertionError):
                assert_center_part(self, center_part(y, bad))
        good = dict.fromkeys(ARCH_VIEWS, view(src, src-.004))
        assert_sky_saddles(self, good)
        bridge = np.maximum(src, 1.43-.52*abs(y-part))
        shallow = np.maximum(src, 1.394-pixel*340/120-.11*(y-part)**2)
        one_lip = src-.08*np.exp(-((y-.35)/.15)**2)
        for key in ARCH_VIEWS:
            for solid, opaque in ((bridge, src), (bridge, bridge), (shallow, shallow), (one_lip, one_lip)):
                with self.subTest(view=key), self.assertRaises(AssertionError):
                    assert_sky_saddles(self, {**good, key: view(solid, opaque)})

    def test_upper_shoulders_reject_one_collapsed_bank(self):
        ref = np.linspace(1.25, .68, 61)
        good = shoulder_profile(ref, ref)
        wings = dict(source_R=.1, source_peaks_R=[.12, .1], peaks_R=[.14, .11])
        view = dict(upper_shoulders=[good, good], wings=wings, perspective_deficit_R=[.02, .03])
        views = dict.fromkeys(ARCH_VIEWS, view)
        assert_upper_shoulders(self, views)
        for key in ARCH_VIEWS:
            for change in (dict(upper_shoulders=[good, shoulder_profile(ref, ref-.12)]),
                           dict(upper_shoulders=[shoulder_profile(ref, ref+.031), good]),
                           dict(perspective_deficit_R=[.12, .01]),
                           dict(wings=dict(wings, peaks_R=[.2, .01]))):
                with self.assertRaises(AssertionError):
                    assert_upper_shoulders(self, {**views, key: {**view, **change}})

    def test_curved_locks_reject_vertical_reversed_and_floating_blades(self):
        # A resolved sinusoidal ridge with a known lateral return. The
        # vertical control follows exactly the same surface in depth.
        def profile(z):
            return -.23*np.sin(3.5*z)

        def depth(y, z):
            return 1.15 + .036*np.cos(26.*(y-profile(z)))

        def measure(scale, lift=0.):
            z = np.linspace(1., -.5, 32)
            y = profile(z)*scale
            strip = np.stack([np.column_stack((depth(y+s, z)+lift, y+s, z))
                              for s in (-.022, 0., .022)], axis=1)
            records = [dict(feature_role=1, layer_role=abi.AH_CARD_LAYER_BODY)]*4
            return curved_lock_metrics([strip]*4, records, lambda p: abs(p[0]-depth(*p[1:])), depth)

        good = measure(1.)
        assert_curved_locks(self, good, hooked=True)
        for change in (dict(p90_R=.019), dict(within_tolerance=.85),
                       dict(sweep_p90_deg=.71*good['source_p90_deg']), dict(distal_p90_deg=[45., 27.])):
            with self.assertRaises(AssertionError):
                assert_curved_locks(self, dict(good, **change), hooked=True)
        for scale, lift in ((0., 0.), (-1., 0.), (1., .025)):
            with self.assertRaises(AssertionError):
                assert_curved_locks(self, measure(scale, lift))

    def test_plume_rejects_comb_and_shifted_hero(self):
        src = np.array([[1.2, .1, -.8], [1.2, -.2, -.52]])
        tips = np.array([[1.2, -.25, -.52, .12], [1.2, .1, -.78, .22], [1.2, .35, -.58, .15]])
        assert_plume(self, plume_metrics(src, tips))
        # Keep the tip, width contrast and flanking steps correct, but
        # give the central blade only part of its connected source span.
        for width in (.21, .27):
            with self.assertRaises(AssertionError):
                assert_plume(self, plume_metrics(src, np.column_stack((tips, [.12, width, .15]))))
        with self.assertRaises(AssertionError):
            assert_plume(self, plume_metrics(src, np.vstack((tips, [1.2, .16, -.73, .10]))))
        # The shorter tine still belongs to this displaced tip even
        # where the crown of the crescent has already curved away.
        with self.assertRaises(AssertionError):
            assert_plume(self, plume_metrics(src, np.vstack((tips, [1.2, .20, -.72, .09])),
                                             lambda y, z: 1.2 if -.10 < y < .13 else 0.))
        for col, value in ((1, -.05), (2, -.55), (3, .12)):
            wrong = tips.copy()
            wrong[1, col] = value
            with self.assertRaises(AssertionError):
                assert_plume(self, plume_metrics(src, wrong))

    def test_winged_arch_rejects_a_bridge_and_inward_shoulders(self):
        y = CROWN_BINS
        source = 1.33 - .95*(abs(y)-.30)**2 - .09*np.exp(-(y/.11)**2)
        def views(h):
            return dict.fromkeys(ARCH_VIEWS, dict(wings=arch_wings(source, h)))
        assert_winged_arch(self, views(source))
        for shape in (np.maximum(source, 1.31-.4*y*y), source-2.*np.maximum(y-.32, 0.)):
            with self.assertRaises(AssertionError):
                assert_winged_arch(self, views(shape))

        center = np.column_stack((np.linspace(-.65, .65, 21), np.zeros(21), np.ones(21)))
        def sections(width, camber, roll=35.):
            a = np.radians(roll)
            edge = .5*width*np.array([0., np.cos(a), np.sin(a)])
            rise = camber*width*np.array([0., -np.sin(a), np.cos(a)])
            strip = np.stack((center-edge, center+rise, center+edge), axis=1)
            return crown_sections([strip]*8, [dict(layer_role=abi.AH_CARD_LAYER_BODY, feature_role=0)]*8)
        assert_crown_sections(self, sections(.145, .15))
        for args in ((.25, .15), (.11, .15), (.09, .15), (.145, .04), (.145, .15, 5.), (.145, .15, 60.)):
            with self.assertRaises(AssertionError):
                assert_crown_sections(self, sections(*args))

    def test_pendant_rejects_dropped_cheek_and_square_brush(self):
        t = np.linspace(0., 1., 21)
        src = np.array([[1.8, 0., 0.], [1.7, .38, -1.24], [1.1, .37, -3.]])

        def measure(drop=0., curl=.24, stagger=.18, taper=.03):
            def strip(p):
                wing = (.11*(1.-(1.-taper)*t**3))[:, None]*[0., 1., 0.]
                return np.stack([p-wing, p, p+wing], axis=1)
            cheek = strip(np.column_stack([1.7+0*t, .38+curl*np.sin(np.pi*t), 1.-(2.24+drop)*t]))
            brush = [strip(np.column_stack([-1.+0*t, .85+.20*np.sin(np.pi*t), -2.8-(1.+i*stagger)*t]))
                     for i in range(3)]
            return pendant_returns(src, [cheek, *brush], [2, 5, 5, 5], [-2.8, -2.4])

        assert_pendant_returns(self, measure())
        for bad in (measure(drop=1.), measure(curl=0.), measure(stagger=0.), measure(taper=.35)):
            with self.assertRaises(AssertionError):
                assert_pendant_returns(self, bad)

    def test_fringe_end_follows_source_section(self):
        y = np.linspace(-.55, .55, 120)
        source = np.column_stack((1.2+0*y, y, -.72+.04*y*y))
        t = np.linspace(0., 1., 21)
        records = [dict(feature_role=1, layer_role=abi.AH_CARD_LAYER_BODY)]*4

        def bowl(end=.42, drop=0., curl=.14):
            p = np.column_stack((1.2+curl*np.sin(np.pi*t), 0*t, 1.-(1.72+drop)*t))
            w = .12*np.interp(t, [0., .3, .8, 1.], [.25, 1., 1., end])
            edge = w[:, None]*[0., 1., 0.]
            strip = np.stack((p-edge, p, p+edge), axis=1)
            return fringe_section(source, [strip+[0., u, 0.] for u in (-.40, -.13, .13, .40)], records)

        self.assertTrue(bowl()['cupped'])
        assert_fringe_section(self, bowl())
        for invalid in (bowl(end=.02), bowl(end=1.), bowl(drop=.25), bowl(curl=-.1)):
            with self.assertRaises(AssertionError):
                assert_fringe_section(self, invalid)

    def test_wave_depth_rejects_empty_or_sooted_courses(self):
        t = np.linspace(0., 1., 21)
        rows, records, pigment = [], [], []
        for sign in (-1, 1):
            for index, (d, phase, gain) in enumerate(((0., 0., 1.), (.055, .06, .69), (.115, -.04, .44))):
                a = sign*(.37 + .12*np.sin(2*np.pi*t)+phase)
                p = np.column_stack(((1.2-d)*np.cos(a), (1.2-d)*np.sin(a), .92-1.9*t))
                rows.append(np.stack((p-[0., .07, 0.], p, p+[0., .07, 0.]), axis=1))
                records.append(dict(first_vertex=len(pigment), feature_role=0,
                                    layer_role=abi.AH_CARD_LAYER_LINING if index else abi.AH_CARD_LAYER_BODY))
                pigment.extend([[.82*gain, .43*gain, .15*gain]]*(len(p)*3))
        courses = depth_courses(rows, records, np.asarray(pigment), waves=True)
        assert_depth_courses(self, courses, waves=True)
        for bad in ([], [a for a in courses if a['depth_R'] < .08],
                    [dict(a, relative_luma=.08) for a in courses], [dict(a, warm=False) for a in courses],
                    [dict(a, arch=False) for a in courses], [dict(a, depth_R=.03) for a in courses]):
            with self.assertRaises(AssertionError):
                assert_depth_courses(self, bad, waves=True)

    def test_plait_rejects_missing_knots(self):
        z = np.linspace(-3.2, 0., 129)
        span = .21+.05*np.sin(np.pi*z/.40)**2
        self.assertEqual(len(knot_peaks(z, span)), 8)
        for flat in (np.full_like(z, .24), np.where((z < -1.2) & (z > -1.6), .21, span)):
            self.assertLess(len(knot_peaks(z, flat)), 8)

    def test_prismatic_blades_reject_uniform_teeth_and_flat_rails(self):
        z, y = np.mgrid[:60, :59]
        profile = np.interp(y, [0, 9, 14, 21, 30, 39, 44, 51, 58], [12, 7, 20, 14, 2, 21, 8, 16, 11])
        ref = np.where(z >= profile, 1.2, -np.inf)
        tips = [[1.2, (k-29)*.025, profile[0, k]*.025] for k in (9, 21, 30, 44)]
        def hem(fit):
            return fringe_registration(ref, fit, .025, tips, np.array([0., 0., 1.]), 0.)
        good = dict(roll_max_deg=2., camber=[.14, .16], fan_min_deg=85., edge_luma_ratio=1.,
                    width_cv=.22, width_ratio=2.)
        assert_prismatic_blades(self, good, hem(ref))
        for change in (dict(camber=[.05, .15]), dict(width_cv=.01), dict(fan_min_deg=15.),
                       dict(edge_luma_ratio=.35)):
            with self.assertRaises(AssertionError):
                assert_prismatic_blades(self, good | change, hem(ref))
        comb = np.where(z >= 12+abs(y % 6 - 3), 1.2, -np.inf)
        with self.assertRaises(AssertionError):
            assert_prismatic_blades(self, good, hem(comb))

    def test_sculpted_fringe_rejects_roll_kinks_and_filled_notches(self):
        t = np.linspace(0., 1., 21)
        center = np.column_stack((1.2 + .06*t, np.zeros_like(t), 1.12 - 1.5*t))
        half = (.10 - .096*t**4)[:, None] * [0., 1., 0.]
        straight = np.stack([center-half, center, center+half], axis=1)
        records = [dict(feature_role=1, layer_role=abi.AH_CARD_LAYER_BODY)]*8

        def frames(strip):
            return fringe_frames([strip + [0., y, 0.] for y in np.linspace(-.70, .70, 8)], records)

        z, y = np.mgrid[:60, :59]
        tips = abs((y+4) % 9-4)
        src = np.where(z < 5+3*tips, -np.inf, 1.24-.009*tips**2)
        good = fringe_notches(src, src, .025)
        assert_sculpted_fringe(self, frames(straight), good)
        twist = straight.copy()
        twist[10, [0, -1], 0] += [.04, -.04]
        kink = straight.copy()
        kink[10, :, 1] += .018
        for strip in (twist, kink):
            with self.assertRaises(AssertionError):
                assert_sculpted_fringe(self, frames(strip), good)
        for fit in (np.full_like(src, 1.22), np.maximum(src, 1.19), np.full_like(src, -np.inf)):
            with self.assertRaises(AssertionError):
                assert_sculpted_fringe(self, frames(straight), fringe_notches(src, fit, .025))

    def test_fountain_rejects_flat_cap_or_one_sided_launch(self):
        x, y = np.mgrid[-22:27, -30:31]
        cap = 1.24 - .00014*(x*x+y*y)
        src = cap + .060*np.sin(.73*x+.17*y) + .043*np.cos(.68*y)
        t = np.linspace(0., 1., 21)
        arches = []
        for side in (-1., 1.):
            for station in np.linspace(-.40, .40, 6):
                rail = np.column_stack((station+.1*t, side*(.04+.88*t),
                                        .95+.36*np.sin(5*t)-1.38*t**3))
                arches.append(rail[:, None, :] + np.array([[-.05, 0., 0.], [0., 0., .02], [.05, 0., 0.]]))
        records = [dict(feature_role=0, layer_role=abi.AH_CARD_LAYER_BODY)]*len(arches)
        measure = lambda z, rows: fountain_metrics(np.stack((src, z), axis=2), rows, records)
        assert_fountain(self, measure(src, arches))
        for fit in (measure(cap, arches), measure(src, arches[:6]), measure(src, [])):
            with self.assertRaises(AssertionError):
                assert_fountain(self, fit)

    def test_realistic_aperture_rejects_foreground_but_keeps_the_wall(self):
        source = np.full((60, 65), -.82)
        source[:8] = 1.
        solid = source.copy()
        solid[24:29, 8:58] = 1.07
        mask, hits, optical = _aperture_masks(source, solid, source)
        self.assertEqual(hits.sum(), 250)
        self.assertTrue(mask[hits].all())
        self.assertFalse(optical.any())
        solid[32, 24] = -.18
        solid[33, 24] = -.80
        _, hits, alpha = _aperture_masks(source, solid, solid)
        self.assertTrue(hits[32, 24] and alpha[32, 24])
        self.assertFalse(hits[33, 24])
        source[20:40, 18:38] = -np.inf
        self.assertTrue(_aperture_masks(source, solid, solid)[2][30, 25])
        source[20:40, 18:38] = -2.
        solid[30, 25] = -1.03
        self.assertTrue(_aperture_masks(source, solid, solid)[1][30, 25])
        band = np.array([[-1.2, -.32, -.38], [-1.2, 0., -.42], [-1.2, .24, -.46]])
        self.assertIn((0, 0), _transverse_nape([band]))
        self.assertFalse(_transverse_nape([band[:, [0, 2, 1]]]))
        tile = np.ones((64, 32))
        uv = np.array([[[.1, .1], [.5, .1], [.9, .1]], [[.1, .9], [.5, .9], [.9, .9]]])
        self.assertEqual(_optical_gaps(uv, tile), 0)
        tile[27:33] = 0.
        self.assertGreater(_optical_gaps(uv, tile), 0)

    def test_realistic_fringe_rejects_a_through_slot_and_reports_sweep(self):
        z, y = np.mgrid[:40, :35]
        source = 1.2+.075*np.cos(.28*(y+.6*z))
        fit = source.copy()
        fit[:, 12:17] = -.8
        fringe = _fringe_measure(source, fit, .025)
        self.assertAlmostEqual(fringe['slot_R'], 1.)
        self.assertGreater(fringe['source_deg'], 25.)
        self.assertEqual(_fringe_measure(source, source, .025)['slot_R'], 0.)

    def test_realistic_hook_requires_one_connected_return(self):
        source = np.zeros((200, 3))
        source[-1, 2] = 1.
        spike = np.array([[0., 0., .1], [.1, 0., .6], [.2, 0., 1.]])
        curl = np.array([[0., 0., .1], [.3, 0., .5], [.2, 0., .2]])
        report = _feature_geometry([spike, curl], np.array([7, 7]), source, np.zeros(2))
        self.assertEqual(report['raised']['rise'], 1.)
        self.assertEqual(report['raised']['return_R'], 0.)

    def test_realistic_geometry_rejects_missing_structural_features(self):
        view = dict(area=1000, solid=0, alpha=0, patch_R2=0., wall_samples=500, wall_p90=.31, stripe_p90=.008)
        fringe = dict(closed=True, slot_R=.025, missing_pct=0., source_deg=32., cards_deg=28.)
        report = dict(orphans=[], unsupported=[], optical_islands=[], jaw_bands=[], blunt_turns=[],
                      wall_luma=.26, pigment_luma=.31,
                      projected=dict.fromkeys(('front', 'front34R', 'front34L', 'crown'), []),
                      cheek_span_R=[1., 1.], aperture=dict.fromkeys(('0', '-32', '32'), view),
                      fringe=fringe, optical_fringe=fringe)
        braid = dict(mounted=7, mounted_R=1.4, core=6, gaps=0, descending=4, gather=3, knot_z_R=list(range(8)),
                     width_R=.26, exchanges=8, min_luma=.26, visible=dict(front34L_mounted=.75, front34L_pendant=.73,
                                                          crown_mounted=.68, crown_pendant=.55))
        puff = dict(arcs=3, return_R=.34)
        tie = dict(arcs=9, underside_R=-.17, volume=.88)
        report.update(braid=braid, puffs=[puff, puff], puff_deficit_R=[.02, .01], ties=[tie, tie])
        assert_realistic_geometry(self, report)
        for view_name in report['projected']:
            with self.subTest(paddle=view_name), self.assertRaises(AssertionError):
                assert_realistic_geometry(self, dict(report, projected={**report['projected'], view_name: [1]}))
        for bad in (dict(solid=1), dict(alpha=1), dict(wall_p90=.03), dict(stripe_p90=.29)):
            with self.subTest(jaw=bad), self.assertRaises(AssertionError):
                aperture = {**report['aperture'], '32': dict(view, **bad)}
                assert_realistic_geometry(self, dict(report, aperture=aperture))
        for key, failure in [('optical_islands', [('root', 2)]), ('blunt_turns', [3]), ('jaw_bands', [(4, 32)]),
                             ('orphans', [1]), ('unsupported', [2]), ('cheek_span_R', [1., 0.]),
                             ('wall_luma', .012), ('tail_return_R', [.5, .01]), ('puff_deficit_R', [0., .20]),
                             ('raised', dict(rise=1., return_R=0., span_R=.4)),
                             ('braid', dict(mounted=1, mounted_R=.7, core=6, gaps=0)),
                             ('braid', dict(mounted=6, mounted_R=1.4, core=1, gaps=3)),
                             ('braid', dict(braid, visible=dict(braid['visible'], front34L_mounted=.26))),
                             ('braid', dict(braid, min_luma=.01)),
                             ('braid', dict(braid, width_R=.18)), ('braid', dict(braid, exchanges=0)),
                            ('braid', dict(braid, knot_z_R=[0., -.40])),
                             ('braid', dict(braid, descending=1)), ('braid', dict(braid, gather=0)),
                             ('puffs', [puff, dict(puff, arcs=1)]), ('puffs', [dict(puff, return_R=.1), puff]),
                             ('ties', [tie, dict(tie, underside_R=-.42)]), ('ties', [dict(tie, volume=.5), tie]),
                             ('fringe', dict(fringe, cards_deg=12.)),
                             ('optical_fringe', dict(fringe, cards_deg=8.)),
                             ('fringe', dict(fringe, cards_deg=-6.)),
                             ('aperture', dict(report['aperture'], **{'32': dict(view, patch_R2=.08)}))]:
            with self.subTest(key=key), self.assertRaises(AssertionError):
                assert_realistic_geometry(self, {**report, key: failure})

    def test_manifold_rejects_concentrated_crossings_and_inverted_lining(self):
        contacts = dict(intersecting_tris_pct=12., crossing_card_pairs=480, cards_with_crossing_pct=80.,
                        by_height=dict(crown=dict(triangles=1000, intersecting=135)))
        order = dict(rays=200, inverted=3)
        crown = dict(order=dict(lining_outside_body=order))
        assert_manifold_order(self, contacts, crown, 320)
        for bad in (dict(intersecting_tris_pct=13.1), dict(crossing_card_pairs=650),
                    dict(cards_with_crossing_pct=99.), dict(by_height=dict(crown=dict(triangles=1000, intersecting=136)))):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                assert_manifold_order(self, {**contacts, **bad}, crown, 320)
        for rays, inverted in ((200, 5), (0, 0)):
            with self.subTest(rays=rays, inverted=inverted), self.assertRaises(AssertionError):
                order.update(rays=rays, inverted=inverted)
                assert_manifold_order(self, contacts, crown, 320)

    def test_pinhole_connectivity(self):
        self.assertEqual(largest_connected_hole(np.eye(24, dtype=bool)), 1)
        mask = np.zeros((24, 24), bool)
        mask[3:7, 11:16] = True
        self.assertEqual(largest_connected_hole(mask), 20)

    def test_full_locks_reject_fragmentation(self):
        clean = dict(eligible=300, short=9, stamps=0, cards=320, avg_tris_per_card=65.,
                     median_arc_R=1.5, under_resolved=0)
        assert_full_locks(self, clean, bob=False)
        for change in (dict(short=10), dict(stamps=1), dict(avg_tris_per_card=64.9),
                       dict(under_resolved=1), dict(cards=595), dict(median_arc_R=1.34)):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                assert_full_locks(self, dict(clean, **change), bob=False)

    def test_crown_silhouette_rejects_equal_peak_dome_and_missing_shoulder(self):
        y = CROWN_BINS
        source = 1.30 - .21*y*y - .15*np.exp(-(y/.12)**2)
        good = contour_metrics(source, source)
        views = dict.fromkeys(CROWN_VIEWS, good)
        assert_crown_silhouettes(self, views)
        for view in CROWN_VIEWS:
            for rounded in (np.sqrt(source.max()**2-y*y), source-.18*(y > .45)):
                with self.subTest(view=view):
                    with self.assertRaises(AssertionError):
                        assert_crown_silhouettes(self, {**views, view: contour_metrics(source, rounded)})

    def test_crown_silhouette_checks_both_crests_and_opaque_spans(self):
        y = CROWN_BINS
        ref = 1.25-.26*y*y-.065*np.exp(-(y/.11)**2)
        flat = 1.25-.26*y*y
        metrics = contour_metrics(ref, flat)
        self.assertLess(metrics['full']['rmse_R'], .03)
        with self.assertRaises(AssertionError):
            assert_crown_silhouettes(self, dict.fromkeys(CROWN_VIEWS, metrics))
        # Two superposed triangles. The raised one has UVs that cross
        # the alpha threshold halfway up. Its clear tip buys no height.
        vertices = np.array([[-1., 0.], [1., 0.], [0., 1.],
                             [-1., 0.], [1., 0.], [0., 2.]])
        faces = np.arange(6).reshape(2, 3)
        uv = np.array([[[.25, .25]]*3, [[.25, .25], [.25, .25], [.25, .75]]])
        bins = np.array([-.1, 0., .1])
        alpha = np.array([[.84, .84], [0., 0.]])
        np.testing.assert_allclose(upper_contour(vertices, faces, bins), [1.8, 2., 1.8])
        np.testing.assert_allclose(upper_contour(vertices, faces, bins, uv, alpha), 1., atol=.004)
        with self.assertRaises(AssertionError):
            contour_metrics(ref, np.full_like(ref, -np.inf))

    def test_continuity_rejects_a_belt_above_a_long_skirt(self):
        angles = np.linspace(-1.9, 1.9, 28)
        xy = np.stack((-np.cos(angles), np.sin(angles)), axis=1)
        source = np.column_stack((xy, np.full(len(xy), -1.7)))
        rows = np.zeros((len(xy), 9, 3, 3))
        rows[..., :2] = xy[:, None, None, :]
        rows[..., 2] = np.linspace(1., .1, 9)[None, :, None]
        ranges = [dict(layer_role=abi.AH_CARD_LAYER_BODY, feature_role=0,
                       first_vertex=i*27, vertex_count=27, index_count=96) for i in range(len(xy))]
        result = dict(vertices=rows.reshape(-1, 3), card_ranges=ranges,
                      motion_rig=dict(head_center=np.zeros(3), skull_radius=1.))
        with self.assertRaises(AssertionError):
            assert_lock_continuity(self, lock_continuity(result, source))
        rows[..., 2] = np.linspace(1., -1.7, 9)[None, :, None]
        report = lock_continuity(result, source)
        self.assertEqual(report['through'], len(xy))
        assert_lock_continuity(self, report)

    def test_free_fringe_requires_real_central_continuations(self):
        with self.assertRaises(AssertionError):
            assert_free_fringe(self, dict(fringe_through=6, fringe_center=0, fringe_cut=0))
        with self.assertRaises(AssertionError):
            assert_free_fringe(self, dict(fringe_through=3, fringe_center=2, fringe_cut=8))

    def test_front_view_rejects_rim_and_step(self):
        ids = np.zeros((30, 64), int)
        spans = np.full_like(ids, 8)
        depth = np.ones_like(ids, dtype=float)
        heights = np.array([1., .21])
        roles = np.full(2, abi.AH_CARD_LAYER_BODY)
        steps = np.zeros((2, 16), bool)

        def check():
            row = _rim_view(ids, spans, depth, heights, roles, np.zeros(2), steps)
            assert_frontal_rim(self, dict(front=row))

        check()
        ids[13:] = 1
        with self.assertRaises(AssertionError):
            check()
        depth[13:] += .16
        spans[13:16] = 0
        with self.assertRaises(AssertionError):
            check()
        ids.fill(0)
        spans.fill(8)
        rows = np.zeros((17, 3, 3))
        rows[:, :, 2] = np.linspace(1., -.8, 17)[:, None]
        rows[:, :, 1] = [-.12, 0., .12]
        self.assertFalse(_rim_events(rows).any())
        rows[9:, :, 1] *= .35
        steps[0] = _rim_events(rows)
        with self.assertRaises(AssertionError):
            check()
        rows[9:, :, 1] /= .35
        rows[9:, :, 0] += .20
        steps[0] = _rim_events(rows)
        with self.assertRaises(AssertionError):
            check()

    def test_forehead_rejects_bridge_and_exposed_bank(self):
        mask = np.zeros((63, 41), bool)
        mask[24, 0] = True
        assert_forehead_backing(self, backing_footprint(mask))
        mask[16:20, :] = True
        with self.assertRaises(AssertionError):
            assert_forehead_backing(self, backing_footprint(mask))
        mask[:, :35] = False
        mask[17:34, 35:] = True
        with self.assertRaises(AssertionError):
            assert_forehead_backing(self, backing_footprint(mask))

    def test_backing_shelf_fails_in_any_view(self):
        for view in ('front', 'front34', 'back34'):
            clean = {name: dict(shelf_R=.04, bridge_patches=0) for name in ('front', 'front34', 'back34')}
            assert_backing_visibility(self, clean)
            for key, value in (('shelf_R', .39), ('bridge_patches', 4)):
                with self.assertRaises(AssertionError):
                    assert_backing_visibility(self, {**clean, view: {**clean[view], key: value}})

    def test_fiber_contrast_rejects_flat_and_bleached_tiles(self):
        pixels = np.full((64, 64, 4), 255, dtype=np.uint8)
        result = dict(tiles=[dict(u0=0., u1=1., v0=0., v1=1.)],
                      atlas_planes={abi.AH_CARD_V2_ALBEDO_ALPHA_SRGB: dict(pixels=pixels)})
        for shade in (233, 252):
            pixels[..., :3] = shade
            with self.assertRaises(AssertionError):
                assert_fiber_contrast(self, result)
        pixels[:, 1::3, :3] = 156
        assert_fiber_contrast(self, result)

    def test_arch_contour_rejects_a_dome_and_a_flat_brow(self):
        def section(dome=False, bar=False, missing_side=0, high_seam=False):
            def sample(p, direction):
                y = abs(p[1])
                if direction[2] == 1.:
                    roof = 1.2 - 2.0*(y-.26)**2
                    if missing_side*p[1] > 0.:
                        return roof, 1.-y*y
                    return roof, 1.2-y*y if dome else roof
                height = p[2]/direction[0]
                lip = .66 - .8*y*y
                if high_seam and y < .11:
                    return float(height >= lip), float(height >= lip+.22)
                return float(height >= lip), float(height >= (.36 if bar else lip))
            return arch_contour(sample)

        assert_arch_contour(self, section())
        for bad in (section(dome=True), section(bar=True), section(missing_side=-1), section(missing_side=1),
                    section(high_seam=True)):
            with self.assertRaises(AssertionError):
                assert_arch_contour(self, bad)

    def test_wave_clipping_is_independent_of_boundary_knots(self):
        path = np.array([[-1., 0., .7], [-1., .4, -.85], [-1., 0., -1.4],
                         [-1., -.3, -2.1], [-1., .1, -3.], [-1., -.4, -3.8]])
        dense = np.vstack((path[0], path[0] + (path[1]-path[0])*(1.2/1.55),
                           path[1:-1], path[-2] + .375*(path[-1]-path[-2]), path[-1]))
        np.testing.assert_allclose(_wave_descriptor(path)[3], _wave_descriptor(dense)[3], atol=1e-6)

    def test_nonround_wave_descriptor(self):
        weights = _spline_weights(9)
        np.testing.assert_allclose(weights.sum(axis=1), 1.)
        np.testing.assert_array_equal(weights[[0, -1]], np.eye(9)[[0, -1]])
        t = np.linspace(0., 1., 97)
        path = np.column_stack((-1.2 + .07*np.cos(5*np.pi*t), .19*np.sin(5*np.pi*t), .8 - 4.*t))
        region, high, _, wave = _wave_descriptor(path)
        self.assertEqual((region, high), ('back', True))
        self.assertGreater(wave[0], .04)
        self.assertGreater(wave[1], 1.)
        self.assertGreater(wave[2], .2)
        self.assertGreaterEqual(wave[3], 2)
        reflected = _wave_descriptor(path * [1., -1., 1.])
        np.testing.assert_allclose(reflected[3], wave)
        straight = path.copy()
        straight[:, :2] = [-1.2, 0.]
        np.testing.assert_allclose(_wave_descriptor(straight)[3], 0., atol=1e-7)
        groups = _wave_groups([path], lambda q: False)
        self.assertTrue(all(group['n'] == 0 for group in groups.values()))

    def test_volume_order_and_occupancy(self):
        # Inversion, genuine occupation, unsupported bracket, missing source.
        depths = np.array([[1.2, 1.7, 1.4, np.nan], [1.1, 1.3, 1.6, 1.9],
                           [.8, np.nan, 2.2, np.nan], [np.nan, 1.1, 1.3, np.nan]])
        walls = np.array([[1., 2.], [1., 2.], [1., 2.], [np.nan, 1.2]])
        band = _volume_band(depths, walls)
        self.assertEqual(band['order']['base_outside_body']['rays'], 3)
        self.assertEqual(band['order']['base_outside_body']['inverted'], 1)
        self.assertEqual(band['paired_rays'], 3)
        self.assertEqual(band['occupied_rays'], 2)
        self.assertAlmostEqual(band['utilization_pct'], 50.)
        bracket = _volume_band(depths[2:3], walls[2:3])
        self.assertEqual(bracket['utilization_pct'], 0.)
        self.assertIsNone(bracket['order']['base_outside_body']['pct'])
        self.assertIsNone(_volume_band(depths[3:], walls[3:])['utilization_pct'])

    def test_volume_wrap_steps(self):
        theta = np.radians(np.arange(21) * 17.)
        circle = np.column_stack((np.sin(theta), np.zeros_like(theta), np.cos(theta)))
        np.testing.assert_allclose(np.abs(_wrap_steps(circle)), 17., atol=1e-6)
        self.assertEqual(len(_wrap_steps(circle * [1., 0., 0.])), 0)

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

    def test_v1_cards_bind_to_final_groom_guides(self):
        source, head, _, _ = synthetic()
        lib = abi.load_library()
        flags = abi.AH_CARD_ARCH | abi.AH_CARD_INCLUDE_UNDERCOAT_CAP | abi.AH_CARD_SKIP_BUILTIN_ATLAS
        cfg = abi.make_card_config(triangle_budget=5000, flags=flags)
        for lock_limit in (0, 8):
            with self.subTest(max_macro_locks=lock_limit):
                options = solve_options(head, front=1)
                options.max_macro_locks = lock_limit
                groom = abi.MtgOutputGroom(C.sizeof(abi.MtgOutputGroom), abi.MTG_ABI_VERSION)
                try:
                    code = lib.mtg_solve_groom(C.byref(source), C.byref(options), C.byref(groom))
                    self.assertEqual(code, 0, lib.mtg_last_error())
                    count = groom.stats.guide_curve_count
                    offsets = abi._view(groom.curves.offsets, groom.curve_count + 1).ravel()
                    roots = abi._view(groom.points.positions_xyz, groom.point_count, 3)[offsets[:count]].copy()
                    donors = abi._view(groom.curves.guide_curve_index, groom.curve_count).ravel().copy()
                finally:
                    lib.mtg_free_groom(C.byref(groom))

                cards = abi.solve_cards(source, options, cfg)
                ranges = cards['card_ranges']
                ids = ranges['guide_curve_index']
                self.assertLess(int(ids.max()), count)
                self.assertTrue(np.isin(ids, donors[count:]).all())
                # Lining courses use the nearest scalp pin. Check the actual ABI
                # positions to distinguish valid binding from clamping or lock IDs.
                lining = ranges[ranges['layer'] == abi.AH_CARD_LAYER_LINING]
                self.assertGreater(len(lining), 0)
                first = lining['first_vertex']
                mid = .5 * (cards['vertices'][first] + cards['vertices'][first + 3])
                dist = np.linalg.norm(mid[:, None] - roots[None], axis=2)
                chosen = dist[np.arange(len(first)), lining['guide_curve_index']]
                np.testing.assert_allclose(chosen, dist.min(axis=1), atol=2e-6, rtol=0.)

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

    def test_realistic_footprint_diagnostics(self):
        # Nine stations in one cell still represent just one card.
        p = np.zeros((17, 2, 3), dtype=np.float32)
        p[:, :, 0] = np.linspace(.01, .15, 17)[:, None]
        p[:, 1, 1] = .04
        rec = dict(first_vertex=0, vertex_count=34, index_count=96, layer_role=abi.AH_CARD_LAYER_BODY)
        data = dict(vertices=p.reshape(-1, 3), card_ranges=[rec],
                    motion_rig=dict(head_radii=np.ones(3), head_center=np.zeros(3)))
        self.assertEqual(ribbon_redundancy_metrics(data)['max_stack_depth'], 1)
        data['vertices'] = np.tile(data['vertices'], (2, 1))
        data['card_ranges'].append(dict(rec, first_vertex=34))
        metrics = ribbon_redundancy_metrics(data)
        self.assertEqual(metrics['max_stack_depth'], 2)
        self.assertEqual(metrics['duplicate_pairs_by_layer'], {'1-1': 1})
        # A shared prefix alone does not duplicate the full sweep.
        tail = data['vertices'][34:].reshape(17, 2, 3)[9:]
        tail[:, :, 0] += np.linspace(.12, .96, 8)[:, None]
        tail[:, :, 1] += np.linspace(.06, .48, 8)[:, None]
        metrics = ribbon_redundancy_metrics(data)
        self.assertEqual(metrics['batch1_duplicate_cards_pct'], 100.)
        self.assertEqual(metrics['duplicate_cards'], 0)

        a = np.array([[[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]]])
        b = np.array([[[0., -.5, -.1], [0., .5, -.1], [0., 0., .3]]])
        np.testing.assert_allclose(triangle_penetration_depths(a, b), [.1])
        np.testing.assert_allclose(triangle_penetration_depths(b * 4, a * 4), [.4])
        np.testing.assert_array_equal(triangle_penetration_depths(a, a), [0.])
        np.testing.assert_array_equal(triangle_penetration_depths(a, b + [0., 0., .1]), [0.])

    def test_shingle_order_detects_disjoint_reversal(self):
        # Two parallel ribbons on x+z=constant. Only the outer depth changes.
        dtype = [('first_vertex', 'i4'), ('vertex_count', 'i4'), ('first_index', 'i4'),
                 ('index_count', 'i4'), ('layer_role', 'i4'), ('feature_role', 'i4')]
        body = abi.AH_CARD_LAYER_BODY
        ranges = np.array([(0, 4, 0, 6, body, 0), (4, 4, 6, 6, body, 0)], dtype=dtype)
        triangles = np.array([[0, 1, 3], [0, 3, 2]])

        def strip(start, depth):
            return np.array([[x, y, 1.] for x in (start, 1.6) for y in (-.25, .25)]) * (
                depth / np.repeat([1. + start, 2.6], 2)[:, None])

        result = dict(indices=np.vstack((triangles, triangles + 4)), card_ranges=ranges,
                      motion_rig=dict(head_center=np.zeros(3), head_radii=np.ones(3)))
        for key, role in (('body', body), ('breakup', abi.AH_CARD_LAYER_BREAKUP)):
            ranges['layer_role'][1] = role
            for depth, expected in ((1.48, 100.), (1.64, 0.)):
                result['vertices'] = np.vstack((strip(.4, 1.56), strip(1.1, depth)))
                report = crown_shingle_order(result)
                self.assertGreater(report[key]['rays'], 12)
                self.assertEqual(report[key]['outside_pct'], expected)

        # A low-start cap ending at a gather still owns the roof. Vary only
        # the distal attachment of the competing, free-ended sheet.
        typed = np.empty(2, dtype=dtype + [('tip_archetype', 'i4'), ('structural_lock_id', 'i4')])
        for name in ranges.dtype.names:
            typed[name] = ranges[name]
        typed['layer_role'] = body
        typed['tip_archetype'] = [0, 1]
        typed['structural_lock_id'] = [0, 1]
        result['card_ranges'] = typed
        result['vertices'][:4] = strip(.99, 1.56)
        rig = result['motion_rig']
        rig['guides'] = np.array([(abi.AH_CARD_MOTION_LOOSE, -1), (abi.AH_CARD_MOTION_TAIL, 1)],
                                 dtype=[('group_kind', 'i4'), ('throat_index', 'i4')])
        rig['rows'] = np.array([(0, 0, 0.), (2, 0, 1.), (4, 0, 0.), (6, 0, 1.)],
                               dtype=[('first_vertex', 'i4'), ('segment', 'i4'), ('fraction', 'f4')])
        self.assertEqual(crown_shingle_order(result)['body']['outside_pct'], 0.)
        rig['guides']['throat_index'][1] = 0
        for kind in (abi.AH_CARD_MOTION_TAIL, abi.AH_CARD_MOTION_BRAID):
            rig['guides']['group_kind'][1] = kind
            disjoint = crown_shingle_order(result)
            self.assertEqual(disjoint['body']['rays'], 0)
            assert_crown_shingles(self, disjoint)
        with self.assertRaises(AssertionError):
            assert_crown_shingles(self, {'body': dict(rays=1, outside_pct=0.)})
        rig['guides']['group_kind'][1] = abi.AH_CARD_MOTION_LOOSE
        reversal = crown_shingle_order(result)
        self.assertEqual(reversal['body']['outside_pct'], 0.)
        with self.assertRaises(AssertionError):
            assert_crown_shingles(self, reversal)
        for feature in (5, 7, 9):
            typed['feature_role'][1] = feature
            self.assertEqual(crown_shingle_order(result)['body']['rays'], 0)

    def test_realistic_shoulder_root_exposure(self):
        # The free edge can be outside the radial range used for shingles.
        # Even when the central ray is covered, a single bare wing must fail.
        dtype = [('first_vertex', 'i4'), ('vertex_count', 'i4'), ('first_index', 'i4'),
                 ('index_count', 'i4'), ('layer_role', 'i4'), ('feature_role', 'i4'),
                 ('tip_archetype', 'i4'), ('structural_lock_id', 'i4')]
        body = abi.AH_CARD_LAYER_BODY
        records = np.array([(0, 4, 0, 6, body, 0, 1, 0), (4, 4, 6, 6, body, 6, 1, 1)], dtype=dtype)
        guides = [dict(group_kind=abi.AH_CARD_MOTION_LOOSE, emergence_index=k) for k in (1, 4)]
        v = np.array([[0., -1., 1.], [0., 1., 1.], [2., -1., 1.], [2., 1., 1.],
                      [1.2, -.01, .9], [1.2, .01, .9], [1.3, -.1, .1], [1.3, .1, .1]])
        result = dict(vertices=v, indices=np.array([[0, 1, 3], [0, 3, 2], [4, 5, 7], [4, 7, 6]]),
                      card_ranges=records, motion_rig=dict(head_center=np.zeros(3), head_radii=np.ones(3),
                                                         skull_radius=1., guides=guides))
        self.assertEqual(shoulder_root_exposure(result)['checked'], 1)
        self.assertEqual(shoulder_root_exposure(result)['exposed'], 0)
        # Radial and vertical probes hit, but the 36-degree outward
        # sightline escapes the shortened shoulder. Also reject a distant roof.
        v[2:4, 0] = 1.335
        self.assertGreater(shoulder_root_exposure(result)['examples'][0]['misses'], 0)
        v[2:4, 0] = 2.
        v[:4, 2] = 1.71
        self.assertEqual(shoulder_root_exposure(result)['exposed'], 1)
        v[:4, 2] = 1.
        v[4:6, 2] = [.965, 1.005]
        self.assertEqual(shoulder_root_exposure(result)['exposed'], 1)
        v[4:6, 2] = 1.2
        self.assertEqual(shoulder_root_exposure(result)['exposed'], 1)
        v[4:6, 2] = .9
        v[4:6, 1] *= 10.
        records['feature_role'][1] = 0
        self.assertEqual(shoulder_root_exposure(result)['exposed'], 1)

    def test_crown_alpha_distinguishes_clear_geometry(self):
        # Two triangles form a solid geometric roof. A clear tile or a lone
        # BREAKUP card cannot satisfy the optical coverage requirement.
        pixels = np.zeros((8, 8, 4), dtype=np.uint8)
        ranges = np.array([(6, abi.AH_CARD_LAYER_BODY)], dtype=[('index_count', 'i4'), ('layer_role', 'i4')])
        result = dict(vertices=np.array([[-2, -2, 1.2], [2, -2, 1.2], [2, 2, 1.2], [-2, 2, 1.2]]),
                      indices=np.array([[0, 1, 2], [0, 2, 3]]), index_uv=np.full((6, 2), .5),
                      motion_rig=dict(head_center=np.zeros(3), head_radii=np.ones(3)), card_ranges=ranges,
                      atlas_planes={abi.AH_CARD_V2_ALBEDO_ALPHA_SRGB: dict(pixels=pixels)})
        clear = crown_alpha_coverage(result)
        self.assertEqual(clear['views']['36']['shoulder_pct'], 0.)
        for view in clear['views'].values():
            self.assertEqual(view['geometric_pct'], 100.)
            self.assertEqual(view['covered_pct'], 0.)
        pixels[..., 3] = 255
        assert_crown_alpha(self, crown_alpha_coverage(result))
        # Clip just the camera-facing edge. The old top disk remains opaque,
        # but an oblique ray from the outer shoulder now escapes the roof.
        result['vertices'][[1, 2], 0] = 1.35
        clipped = crown_alpha_coverage(result)
        self.assertEqual(clipped['views']['90']['covered_pct'], 100.)
        self.assertGreater(clipped['views']['36']['shoulder_holes'], 0)
        with self.assertRaises(AssertionError):
            assert_crown_alpha(self, clipped)
        ranges['layer_role'] = abi.AH_CARD_LAYER_BREAKUP
        self.assertEqual(crown_alpha_coverage(result)['views']['60']['covered_pct'], 0.)

    def test_realistic_crown_banks_and_whorl(self):
        # With no sculpted groove the explicit centre profile is exactly y=0.
        # Test the triangle interiors, not just signs at the two root vertices.
        source = mesh_input(*dome((.113, .101, .135), (0., 0., .151), 1.66,
                                  rings=28, sides=120, lining=True))
        cards = abi.make_card_v2_config(
            style_mode=abi.AH_CARD_STYLE_REALISTIC_MH_STRIP,
            material_mode=abi.AH_CARD_MATERIAL_ALPHA_ATLAS,
            triangle_budget=15000, atlas_width=512, atlas_height=512, tile_count=16)
        for mode in (1, 4):  # CENTRE, WHORL
            with self.subTest(mode=mode):
                options = solve_options(front=1)
                options.parting_mode = mode
                result = abi.solve_cards_v2(source, options, cards)
                ranges = result['card_ranges']
                self.assertLessEqual(len(result['indices']), 15000)
                self.assertGreaterEqual(len(result['indices']), 6000)
                corridor = [(-.69, 0.), (.69, 0.)] if mode == 1 else None
                report = crown_alpha_coverage(result, split_corridor=corridor)
                self.assertEqual(report['masked'] > 0, mode == 1)
                assert_crown_alpha(self, report)
                self.assertGreaterEqual(report['views']['90']['geometric_pct'], 99.5,
                                        'Dense strips must support the full dome outside the part')
                inner = np.isin(ranges['layer_role'], [abi.AH_CARD_LAYER_LINING, abi.AH_CARD_LAYER_BASE])
                self.assertLess(ranges['index_count'][inner].sum(), .35 * ranges['index_count'].sum())
                self.assertEqual(len(result['motion_rig']['guides']), len(ranges))
                pos = result['vertices'] - result['motion_rig']['head_center']
                tri = pos[result['indices']]
                roof = tri[tri[:, :, 2].min(axis=1) > .060]
                a, b, c = roof[:, :, :2].transpose(1, 0, 2)
                def cross2(u, v):
                    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
                for y in (-.004, 0., .004):
                    points = np.column_stack((np.linspace(-.036, .036, 25), np.full(25, y)))[:, None, :]
                    sides = np.stack([cross2(q - p, points - p) for p, q in ((a, b), (b, c), (c, a))])
                    covered = np.any((sides.min(axis=0) >= 0) | (sides.max(axis=0) <= 0), axis=1)
                    if mode == 1 and y == 0.:
                        self.assertFalse(covered.any(), 'The lining and both ribbon edges must clear the split')
                    else:
                        self.assertTrue(covered.all(), 'Both banks and the whorl need continuous support')

    def test_realistic_settled_geometry_covariance(self):
        # Dyadic inputs keep the transformed float32 mesh exact. A symmetric
        # Y distribution also preserves the upstream order-statistic frame
        # under the quarter turn from +X to +Y.
        center = (0., 0., .151)
        hair, hair_tri = dome((.113, .101, .135), center, 1.66, rings=24, sides=96, lining=True)
        cap, cap_tri = dome((.086, .075, .101), center, 1.49, rings=16, sides=64)
        hair, cap = (np.rint(v * 2**19) / 2**19 for v in (hair, cap))
        uv = np.ascontiguousarray(cap[cap_tri, :2] * 4. + .5, dtype=np.float32)

        def solve(scale, offset, rotation, front):
            def transform(x):
                return scale * (x @ rotation.T) + offset
            source = mesh_input(transform(hair), hair_tri)
            scalp = mesh_input(transform(cap), cap_tri)
            scalp.triangle_uv = uv.ctypes.data_as(abi.PF)
            explicit = abi.MtgScalpInputV1(struct_size=C.sizeof(abi.MtgScalpInputV1),
                                           version=abi.MTG_SCALP_INPUT_V1_VERSION, mesh=C.pointer(scalp))
            cfg = abi.make_card_v2_config(style_mode=abi.AH_CARD_STYLE_REALISTIC_MH_STRIP,
                                          triangle_budget=5000, flags=abi.AH_CARD_V2_SKIP_ATLAS,
                                          scalp=C.pointer(explicit))
            opts = solve_options(front=front, threads=1)
            opts.meters_per_world_unit = .5 / scale
            result = abi.solve_cards_v2(source, opts, cfg)
            verify_settled_ribbons(self, result)
            rig = result['motion_rig']
            guides, points = rig['guides'], rig['points']
            self.assertGreater(len(guides), 0)
            self.assertTrue(np.all(guides['scalp_triangle'] >= 0))
            # Explicit, outward-wound, unmasked scalp preserves the original
            # triangle and corner order. Reproduce the native double interpolant.
            triangles = transform(cap)[cap_tri[guides['scalp_triangle']]]
            weights = guides['scalp_barycentric'].astype(np.float64)
            pins = (triangles * weights[..., None]).sum(axis=1) / weights.sum(axis=1, keepdims=True)
            np.testing.assert_array_equal(points['position'][guides['first_point']], pins.astype(np.float32))
            return result

        reference = solve(1., np.zeros(3), np.eye(3), 1)
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        scale, offset = 4., np.array([.125, -.25, .0625])
        moved = solve(scale, offset, rotation, 3)
        np.testing.assert_array_equal(moved['indices'], reference['indices'])
        np.testing.assert_array_equal(moved['card_ranges'], reference['card_ranges'])
        np.testing.assert_allclose((moved['vertices'] - offset) @ rotation / scale,
                                   reference['vertices'], rtol=0., atol=1e-7)
        np.testing.assert_allclose(moved['normals'] @ rotation, reference['normals'], rtol=0., atol=2e-3)
        base, actual = reference['motion_rig'], moved['motion_rig']
        np.testing.assert_array_equal(actual['guides'], base['guides'])
        np.testing.assert_allclose((actual['points']['position'] - offset) @ rotation / scale,
                                   base['points']['position'], rtol=0., atol=1e-7)
        for field in ('tangent', 'normal', 'binormal'):
            np.testing.assert_allclose(actual['points'][field] @ rotation, base['points'][field],
                                       rtol=0., atol=2e-3)
        np.testing.assert_allclose(actual['points']['scalp_arc_u'], base['points']['scalp_arc_u'], atol=2e-7)
        for field in ('first_vertex', 'vertex_count', 'guide_id', 'card_id', 'layer_id', 'motion_group_id', 'segment'):
            np.testing.assert_array_equal(actual['rows'][field], base['rows'][field])
        for field in ('fraction', 'scalp_arc_u'):
            np.testing.assert_allclose(actual['rows'][field], base['rows'][field], rtol=0., atol=2e-6)
        for field in ('rest_width', 'rest_thickness'):
            np.testing.assert_allclose(actual['rows'][field] / scale, base['rows'][field], rtol=0., atol=1e-7)

    def test_realistic_open_ribbons_and_atlas_cutoffs(self):
        source, head, _, _ = synthetic()
        options = solve_options(head, front=1)
        options.strand_count = 99999999
        cfg = abi.make_card_v2_config(
            style_mode=abi.AH_CARD_STYLE_REALISTIC_MH_STRIP,
            material_mode=abi.AH_CARD_MATERIAL_ALPHA_ATLAS,
            triangle_budget=32000, atlas_width=1024, atlas_height=1024, tile_count=16,
        )
        result = abi.solve_cards_v2(source, options, cfg)
        assert_realistic_open_contract(self, result, 32000)
        assert_fiber_contrast(self, result)
        for cutoff in (.42, .50):
            metrics = atlas_cutoff_metrics(result, cutoff)
            print('CARDS_V2_ATLAS_CUTOFF', cutoff, json.dumps(metrics, sort_keys=True), flush=True)
            dense, body, hero, stray = (metrics[name] for name in ('dense', 'body', 'hero', 'stray'))
            self.assertGreater(dense['mid'], .65)
            self.assertGreater(dense['mid'], body['mid'])
            self.assertGreater(body['mid'], hero['mid'])
            self.assertGreater(hero['mid'], stray['mid'])
            for band in (dense, body, hero, stray):
                self.assertGreater(band['root'], 0.)
                self.assertGreater(band['tip'], 0.)
                self.assertGreater(band['mid'], band['root'])
                self.assertGreater(band['mid'], band['tip'])
                self.assertLessEqual(band['side'], band['mid'])
            self.assertGreater(stray['mid'], .01)
            self.assertLess(stray['mid'], .22)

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

    def test_realistic_v2_motion_bindings_and_density_atlas(self):
        # Run the Realistic backend independently of the VRoid assertions.
        source, head, _, _ = synthetic()
        options = solve_options(head, front=1)
        options.strand_count = 99999999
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
        ribbon_metrics = verify_ribbon_geometry(self, mh)
        print('CARDS_V2_RIBBON_METRICS', json.dumps(ribbon_metrics, sort_keys=True), flush=True)
        verify_settled_ribbons(self, mh)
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

    def test_path_a_p2_realistic_cards(self):
        for name, path in PATH_A_FIXTURES.items():
            if path.is_file():
                with self.subTest(fixture=name):
                    self.run_fixture(name)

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
