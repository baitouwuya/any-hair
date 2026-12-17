"""Headless emitted-geometry probe for the external Tripo and solid-blob fixtures.

Run with Blender -b --factory-startup --python-exit-code 1 -P <this file> --
--tripo-dir <directory of 12 retextured GLBs> --legacy-dir <TestSet-12/work>.
Pass the resulting stdout/stderr log to verify_ribbon_polish.py.
"""

import argparse
import math
import os
from pathlib import Path
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'addon'))
import any_hair
from any_hair.core.card_setup import CardConfig, read_card_motion, run_cards_pipeline
from any_hair.core.types import GroomConfig


COVERAGE_FIXTURES = {'ex01', 'ex07', 'ex08', 'ex12'}
FRONT_VECTORS = {1: [1, 0, 0], 2: [-1, 0, 0], 3: [0, 1, 0], 4: [0, -1, 0]}


def ray_query(obj):
    inverse = obj.matrix_world.inverted()
    inverse_direction = inverse.to_3x3()
    bvh = BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())

    def cast(origin, direction):
        point = bvh.ray_cast(inverse @ Vector(origin), inverse_direction @ Vector(direction))[0]
        return None if point is None else np.asarray(obj.matrix_world @ point)

    return cast


def crown_coverage(source, cards, head, radii, rings, sectors):
    count = covered = card_hits = 0
    for row in range(rings):
        theta = (row + .5) / rings * (.34 * math.pi)
        for col in range(sectors):
            phi = col / sectors * 2 * math.pi
            direction = np.array([math.sin(theta) * math.cos(phi),
                                  math.sin(theta) * math.sin(phi), math.cos(theta)])
            origin = head + 3.5 * radii * direction
            present = source(origin, -direction) is not None
            hit = cards(origin, -direction) is not None
            count += present
            covered += present and hit
            card_hits += hit
    return count, covered, card_hits


def forehead_coverage(source, cards, head, radius, forward, lateral):
    count = misses = 0
    for height in np.linspace(-.1, 1.55, 48, endpoint=False) + .825 / 48:
        for side in np.linspace(-1.25, 1.25, 64, endpoint=False) + 1.25 / 64:
            origin = head + radius * (4 * forward + side * lateral + np.array([0, 0, height]))
            source_hit = source(origin, -forward)
            if source_hit is None or (source_hit - head) @ forward <= .35 * radius:
                continue
            count += 1
            card_hit = cards(origin, -forward)
            misses += card_hit is None or (card_hit - head) @ forward <= .35 * radius
    return count, misses


def measure_guides(motion, forward, lateral):
    head, radius = motion['head_center'], float(motion['skull_radius'])
    vertices, rows = motion['rest_vertices'], motion['rows']
    base_rows = rows[rows['layer_id'] == 0]
    for index, guide in enumerate(motion['guides']):
        first, count = int(guide['first_point']), int(guide['point_count'])
        emergence = int(guide['emergence_index'])
        points = (motion['points']['position'][first + emergence:first + count] - head) / radius
        points = np.c_[points @ forward, points @ lateral, points[:, 2]]
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        length = float(steps.sum())
        crest = int(np.argmax(points[:, 2]))
        root, tip = points[0], points[-1]
        mean_forward = float(points[:, 0].mean())
        kind = int(guide['group_kind'])
        print('LOCK', index, kind, round(length, 3),
              *(np.round(p, 3).tolist() for p in (root, points[crest], tip)),
              mean_forward, crest, round(float(steps.max()), 4), flush=True)
        ahoge = tip[2] > 1.05 and tip[2] > root[2] + .1 and root[2] > .47
        if mean_forward <= .35 or tip[2] <= -.8 or kind == 2 or ahoge:
            continue
        widths = []
        for row in base_rows[base_rows['guide_id'] == index]:
            first = int(row['first_vertex'])
            width = np.linalg.norm(vertices[first + 2] - vertices[first]) if row['vertex_count'] >= 3 else 0.
            widths.append(float(width) / radius)
        assert len(widths) >= 3, (index, 'missing fringe rows')
        peak = max(widths)
        assert peak > 0, (index, 'degenerate fringe profile')
        print(f'FRINGE_ROW id={index} length={length:.5f} width={peak:.5f} '
              f'pen={widths[-2]/peak:.5f} third={widths[-3]/peak:.5f} '
              f'root_z={root[2]:.5f} tip_z={tip[2]:.5f}', flush=True)


def probe(name, filename, styles):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.types.Scene, 'any_hair'):
        any_hair.register()
    bpy.ops.import_scene.gltf(filepath=str(filename))
    source = max((obj for obj in bpy.data.objects if obj.type == 'MESH'), key=lambda obj: len(obj.data.vertices))
    for style in styles:
        print('INPUT', name, style, flush=True)
        budget = 16000 if style == 'ANIME' else 32000
        config = CardConfig(style=style, triangle_budget=budget, profile='ARCH', atlas_resolution=512)
        result = run_cards_pipeline(bpy.context, source, None, GroomConfig(), config)
        cards = bpy.data.objects[result.object_name]
        motion = read_card_motion(cards.data)
        head, radii = motion['head_center'], motion['head_radii']
        forward = np.array(FRONT_VECTORS[int(motion['front_axis'])])
        lateral = np.cross([0, 0, 1], forward)
        src_ray, card_ray = ray_query(source), ray_query(cards)
        src_hits, covered, card_hits = crown_coverage(src_ray, card_ray, head, radii, 6, 16)
        tips = np.empty(len(cards.data.polygons), np.int32)
        ids = np.empty_like(tips)
        cards.data.attributes['card_tip_archetype'].data.foreach_get('value', tips)
        cards.data.attributes['card_id'].data.foreach_get('value', ids)
        blunt = len(np.unique(ids[tips == 2]))
        guides = motion['guides']
        print(f'RESULT {name} {style} {result.card_count} {len(guides)} crown={card_hits/96:.3f} '
              f'src={src_hits/96:.3f} true_crown={covered/max(src_hits, 1):.3f} blunt={blunt}', flush=True)
        if name in COVERAGE_FIXTURES:
            total, hits, _ = crown_coverage(src_ray, card_ray, head, radii, 20, 48)
            print(f'CROWN_DENSE total={total} holes={total-hits}', flush=True)
        if name.startswith('ex'):
            measure_guides(motion, forward, lateral)
        if name in COVERAGE_FIXTURES - {'ex08'}:
            total, holes = forehead_coverage(src_ray, card_ray, head, float(motion['skull_radius']), forward, lateral)
            print(f'FRONT_DENSE total={total} holes={holes}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tripo-dir', required=True, type=Path)
    parser.add_argument('--legacy-dir', required=True, type=Path)
    parser.add_argument('--fixtures', nargs='+', help='Optional subset of fixture names')
    parser.add_argument('--styles', nargs='+', choices=('ANIME', 'REALISTIC'), default=('ANIME', 'REALISTIC'))
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    os.environ['MTG_RIBBON_DIAGNOSTICS'] = '1'
    fixtures = {f'ex{i:02d}': args.tripo_dir / f'ex{i:02d}_p2_35000_retex_hair3v.glb' for i in range(1, 13)}
    fixtures.update({f'legacy_{ex}': args.legacy_dir / ex / 'model.glb' for ex in ('ex04', 'ex07', 'ex08')})
    fixtures['blue_hair'] = ROOT / 'tests/fixtures/blue_hair_3d_model.glb'
    for name in args.fixtures or fixtures:
        if name not in fixtures or not fixtures[name].is_file():
            parser.error(f'missing fixture {name}: {fixtures.get(name)}')
        probe(name, fixtures[name], args.styles)


if __name__ == '__main__':
    main()
