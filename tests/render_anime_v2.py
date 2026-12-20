"""Blender headless visual and motion diagnostics for Anime Cards v2."""
import argparse
import json
import math
import subprocess
import sys
import tempfile
from colorsys import hsv_to_rgb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cards_blender import (
    bpy, np, Vector, CardConfig, GroomConfig, run_cards_pipeline,
    EX04_GLB, EX07_GLB, EX08_GLB, _import_glb, _reset_scene,
    _frame_camera, _load_rgba_bottom_up, _save_rgba_png, _sculpted_tip_rows, _temporal_metrics,
)
from mathutils import Euler
from bpy_extras.object_utils import world_to_camera_view
from test_cards_contract import crown_ray_coverage
from any_hair.core.card_setup import read_card_motion
from any_hair.core.xpbd_conformal_adapter import bind_cards_blender

FIXTURES = dict(ex04=EX04_GLB, ex07=EX07_GLB, ex08=EX08_GLB)
KEYS = (0, 9, 18, 27, 36, 47)


def pose(frame, axis):
    t = frame / 47
    envelope = math.sin(math.pi * t) ** 1.2
    yaw = .49 * math.sin(2 * math.pi * t) * envelope
    nod = .20 * math.sin(4 * math.pi * t) * envelope
    roll = -.15 * math.sin(3 * math.pi * t) * envelope
    sign = 1 if axis % 2 else -1
    x, y = (roll, nod) if axis < 3 else (-nod, roll)
    return np.asarray(Euler((sign * x, sign * y, yaw), 'XYZ').to_matrix(), dtype=np.float64)


def diagnose(tag, output, size, motion_enabled, render_enabled):
    _reset_scene()
    source = _import_glb(FIXTURES[tag])
    result = run_cards_pipeline(bpy.context, source, None, GroomConfig(),
                                CardConfig(style='ANIME', triangle_budget=16000, atlas_resolution=1024))
    cards = bpy.data.objects[result.object_name]
    motion = read_card_motion(cards.data)
    rig = bind_cards_blender(cards)
    axis = int(motion['front_axis'])
    rows, guides = motion['rows'], motion['guides']
    first = rows[rows['vertex_count'] == 1]
    groups = guides[first['guide_id']]['motion_group_id']
    kind = guides[first['guide_id']]['group_kind']
    ranges = result.stats['metadata']
    crown = crown_ray_coverage(motion['rest_vertices'], motion['triangles'],
                               rig.center, motion['head_radii'], axis)
    face_roles = np.empty(len(cards.data.polygons), np.int32)
    cards.data.attributes['card_feature_role'].data.foreach_get('value', face_roles)
    role_per_card = np.empty(result.card_count, np.int32)
    role_card_ids = np.empty(len(face_roles), np.int32)
    cards.data.attributes['card_id'].data.foreach_get('value', role_card_ids)
    role_per_card[role_card_ids] = face_roles
    stats = dict(blades=result.card_count, triangles=result.triangle_count,
                 structural_locks=ranges['structural_lock_count'], guides=len(guides), crown_coverage=crown,
                 groups=[dict(id=int(g), kind=int(kind[groups == g][0]), blades=int((groups == g).sum()))
                         for g in np.unique(groups)], radius=rig.radius,
                 features=np.bincount(role_per_card).tolist())
    apex, witnesses, errors = _sculpted_tip_rows(source, cards, motion)
    tolerance = 2e-5 * rig.radius
    stats['tip_alignment'] = dict(anchored=len(apex), within_tolerance=int(np.count_nonzero(errors <= tolerance)),
                                  unique_source_vertices=len(np.unique(witnesses, axis=0)),
                                  tolerance_world=tolerance, max_error_world=float(errors.max(initial=0.)))
    poses, metrics, deltas, materials = [], [], [], []
    if motion_enabled:
        for frame in range(48):
            rotation = pose(frame, axis)
            vertices = rig.vertices() if frame == 0 else rig.step(rotation)
            poses.append(vertices.copy())
            deltas.append((vertices - rig.center) @ rotation / rig.radius - rig.rest_vertices)
            materials.append(rig.material.copy())
            metrics.append(rig.metrics(vertices))
        stats['maxima'] = {key: max(frame[key] for frame in metrics) for key in metrics[0]}
        stats['frames'] = metrics
        stats['temporal'] = _temporal_metrics(deltas, materials)
    print('DIAGNOSTICS', tag, json.dumps({k: v for k, v in stats.items() if k not in ('frames', 'temporal')}), flush=True)
    (output / f'{tag}_metrics.json').write_text(json.dumps(stats, indent=2), encoding='utf8')
    if not render_enabled:
        return
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.render_aa = '8'
    sh = scene.display.shading
    sh.light = 'STUDIO'
    sh.studiolight_rotate_z = .3
    sh.show_cavity = False
    sh.show_shadows = False
    sh.show_specular_highlight = True
    sh.background_type = 'WORLD'
    scene.world = bpy.data.worlds.new('Diagnostic background')
    scene.world.color = (.15, .16, .19)
    scene.view_settings.view_transform = 'Standard'
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    cam = bpy.data.objects.new('Diagnostic camera', bpy.data.cameras.new('Diagnostic camera'))
    scene.collection.objects.link(cam)
    cam.data.type = 'ORTHO'
    scene.camera = cam
    front = Vector({1: (1, 0, 0), 2: (-1, 0, 0), 3: (0, 1, 0), 4: (0, -1, 0)}[axis])
    up = Vector((0, 0, 1))
    right = front.cross(up)
    views = (front + .03 * up, .75 * front + .66 * right + .1 * up,
             -front + .04 * up, up + .0001 * front)
    points = [Vector(p) for p in motion['rest_vertices']]
    points.extend(source.matrix_world @ Vector(p) for p in source.bound_box)
    source.color = cards.color = (.53, .48, .45, 1)
    # Assign deterministic colors by structural lock, shared by sibling blades.
    colors = cards.data.color_attributes.new(name='Diagnostic lock IDs', type='FLOAT_COLOR', domain='CORNER')
    cards.data.color_attributes.active_color = colors
    face_cards = np.empty(len(cards.data.polygons), np.int32)
    cards.data.attributes['card_id'].data.foreach_get('value', face_cards)
    lock_ids = guides[first['guide_id']]['structural_lock_id']
    palette = np.asarray([(*hsv_to_rgb((int(lock) * .61803398875) % 1, .43, .79), 1.) for lock in lock_ids])
    poly_sizes = np.empty(len(face_cards), np.int32)
    cards.data.polygons.foreach_get('loop_total', poly_sizes)
    colors.data.foreach_set('color', np.repeat(palette[face_cards], poly_sizes, axis=0).astype(np.float32).ravel())
    wire_obj = cards.copy()
    scene.collection.objects.link(wire_obj)
    wire_obj.color = (.035, .055, .085, 1)
    wire = wire_obj.modifiers.new('Diagnostic quad edges', 'WIREFRAME')
    wire.thickness = .008 * rig.radius
    wire.use_replace = True
    wire.use_even_offset = True

    with tempfile.TemporaryDirectory(dir=output, prefix=f'{tag}_render_') as temporary:
        temporary = Path(temporary)

        def snap(mode, path=temporary / 'tile.png'):
            source.hide_render = mode != 'source'
            cards.hide_render = mode == 'source'
            wire_obj.hide_render = mode != 'wire'
            sh.color_type = 'VERTEX' if mode == 'ids' else 'OBJECT'
            cards.color = (.62, .69, .76, 1) if mode == 'wire' else (.53, .48, .45, 1)
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            return _load_rgba_bottom_up(path)

        def frame(direction, focus, tile_size, padding):
            scene.render.resolution_x = scene.render.resolution_y = tile_size
            _frame_camera(cam, direction.normalized(), np.asarray(focus), 8 * rig.radius, padding)

        modes = ('source', 'shaded', 'ids', 'wire')
        tiles = {}
        for index, direction in enumerate(views):
            frame(direction, points, size, 1.08)
            for mode in modes:
                tiles[index, mode] = snap(mode)
        board = np.concatenate([np.concatenate([tiles[i, mode] for i in range(4)], axis=1)
                                for mode in reversed(modes)], axis=0)
        _save_rgba_png(output / f'{tag}_diagnostic.png', board)
        if len(apex):
            bpy.context.view_layer.update()
            checks = []
            for j, direction in enumerate(views):
                frame(direction, points, size, 1.08)
                bpy.context.view_layer.update()
                pair = []
                for mode, locations in (('source', witnesses), ('shaded', apex)):
                    tile = tiles[j, mode].copy()
                    for position, error in zip(locations, errors):
                        uv = world_to_camera_view(scene, cam, Vector(position))
                        x, y = int(uv.x * size), int(uv.y * size)
                        if 3 <= x < size - 3 and 3 <= y < size - 3:
                            color = (.15, .93, .37) if error <= tolerance else (1., .18, .09)
                            tile[y - 2:y + 3, x, :3] = color
                            tile[y, x - 2:x + 3, :3] = color
                    pair.append(tile)
                checks.append(pair)
            _save_rgba_png(output / f'{tag}_tip_alignment.png', np.concatenate([
                np.concatenate([pair[1] for pair in checks], axis=1),
                np.concatenate([pair[0] for pair in checks], axis=1)], axis=0))
        crown_points = [Vector(rig.center) + Vector((x, y, z)) * rig.radius
                        for x in (-.88, .88) for y in (-.88, .88) for z in (.39, 1.12)]
        top_tiles = []
        for direction in (views[3], .52 * front + .86 * up):
            frame(direction, crown_points, size, 1.02)
            top_tiles.append(np.concatenate([snap(mode) for mode in modes], axis=1))
        _save_rgba_png(output / f'{tag}_crown.png', np.concatenate(top_tiles[::-1], axis=0))
        if poses:
            frame(views[1] if tag != 'ex08' else -views[1] + .25 * up, points, size * 2, 1.21)
            key = {'ex04': 'whole_mass_swing', 'ex07': 'tail_dynamic_displacement',
                   'ex08': 'braid_dynamic_displacement'}[tag]
            peak = max(range(len(metrics)), key=lambda i: metrics[i][key])
            rotation = pose(peak, axis)
            rigid = (motion['rest_vertices'] - rig.center) @ rotation.T + rig.center
            cards.data.vertices.foreach_set('co', np.ascontiguousarray(rigid, dtype=np.float32).ravel())
            cards.data.update()
            rigid_tile = snap('shaded')
            strip = []
            for index, vertices in enumerate(poses):
                cards.data.vertices.foreach_set('co', np.ascontiguousarray(vertices, dtype=np.float32).ravel())
                cards.data.update()
                tile = snap('shaded', temporary / f'frame_{index:03d}.png')
                if index == peak:
                    _save_rgba_png(output / f'{tag}_rigid_dynamic_comparison.png',
                                   np.concatenate((rigid_tile, tile), axis=1))
                if index in KEYS:
                    strip.append(tile)
            _save_rgba_png(output / f'{tag}_xpbd_strip.png',
                           np.concatenate([np.concatenate(strip[3:], axis=1), np.concatenate(strip[:3], axis=1)], axis=0))
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '24', '-i',
                            str(temporary / 'frame_%03d.png'), '-c:v', 'libx264', '-threads', '4', '-crf', '18', '-pix_fmt',
                            'yuv420p', str(output / f'{tag}_xpbd.mp4')], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fixture', choices=FIXTURES, action='append')
    parser.add_argument('--size', type=int, default=320)
    parser.add_argument('--boards-only', action='store_true')
    parser.add_argument('--metrics-only', action='store_true')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    args.output.mkdir(parents=True, exist_ok=True)
    for tag in args.fixture or FIXTURES:
        diagnose(tag, args.output, args.size, not args.boards_only, not args.metrics_only)
