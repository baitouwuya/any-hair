"""Render the native groom in background Blender. Pass SOURCE OUTPUT after --."""

import argparse
import importlib
import json
import sys
from pathlib import Path
from time import perf_counter

import addon_utils
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_blue_hair import VIEWS, _configure_gpu


def _detail_views(scene, groom, output):
    cam = bpy.data.objects.new('Groom Review Camera', bpy.data.cameras.new('Groom Review Camera'))
    scene.collection.objects.link(cam)
    cam.data.type = 'ORTHO'
    scale, world = groom['scale_to_canon'], groom.matrix_world
    scene.camera = cam
    for name, target, direction, width in (
        ('Roof', (.025, 0., .26), (.49, .16, .86), .91),
        ('Temple', (.045, 0., .12), (.53, .84, .13), 1.08),
        ('Occiput', (-.12, 0., .06), (-.96, .25, .16), 1.09),
    ):
        cam.data.ortho_scale = width * scale
        center = world @ (scale * Vector(target))
        cam.location = center + 3. * (world.to_quaternion() @ Vector(direction))
        cam.rotation_euler = (center - cam.location).to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = str(output / f'Detail_{name}.png')
        assert bpy.ops.render.render(write_still=True) == {'FINISHED'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--shader', default='OMBRE')
    parser.add_argument('--prefix', default='')
    parser.add_argument('--installed', action='store_true')
    parser.add_argument('--details', action='store_true')
    parser.add_argument('--source-mesh', type=Path, help='Render this untouched GLB with a saved groom studio')
    parser.add_argument('--size', type=int, default=2048)
    parser.add_argument('--samples', type=int, default=96)
    parser.add_argument('--strands', type=int, default=62000)
    parser.add_argument('--exposure', type=float, default=0.)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    args.output.mkdir(parents=True, exist_ok=True)

    solve = args.source.suffix.lower() != '.blend'
    if solve and args.source_mesh:
        parser.error('--source-mesh requires a saved groom .blend for the cameras')
    if solve:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        package = 'bl_ext.user_default.mesh_to_groom' if args.installed else 'mesh_to_groom'
        if args.installed:
            assert addon_utils.enable(package, default_set=False) is not None
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'addon'))
        setup = importlib.import_module(package + '.core.groom_setup')
        assert bpy.ops.import_scene.gltf(filepath=str(args.source)) == {'FINISHED'}
        source, = (obj for obj in bpy.context.scene.objects if obj.type == 'MESH')
        config = setup.GroomConfig(strand_count=args.strands, points_per_strand=32, gn_children=3,
                                   shader_mode=args.shader)
        start = perf_counter()
        result = setup.run_groom_pipeline(bpy.context, source, None, config)
        groom = bpy.data.objects[result.groom_object_name]
        setup.setup_studio_lighting(bpy.context, groom)
        tiers = np.empty(len(groom.data.curves), np.int32)
        groom.data.attributes['foreground_tier'].data.foreach_get('value', tiers)
        stats = dict(result.stats, solve_seconds=perf_counter()-start, tiers=np.bincount(tiers).tolist())
        print('GROOM SOLVED', json.dumps(stats, default=float), flush=True)
        (args.output / 'solve.json').write_text(json.dumps(stats, indent=2, default=float), encoding='utf-8')
    else:
        bpy.ops.wm.open_mainfile(filepath=str(args.source), load_ui=False)
        groom, = (obj for obj in bpy.context.scene.objects if obj.type == 'CURVES')
        if args.source_mesh:
            for obj in bpy.context.scene.objects:
                if obj.type in {'MESH', 'CURVES'}:
                    obj.hide_render = True
            assert bpy.ops.import_scene.gltf(filepath=str(args.source_mesh)) == {'FINISHED'}

    scene = bpy.context.scene
    scene.view_settings.exposure = args.exposure
    scene.render.engine = 'CYCLES'
    scene.render.use_border = False
    _configure_gpu(scene, args.size, args.samples, denoiser='OPENIMAGEDENOISE')
    if solve:
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(args.output / 'Groom.blend'), compress=True)
    for name, camera in VIEWS.items():
        scene.camera = bpy.data.objects[f'Groom Camera | {camera}']
        scene.render.filepath = str(args.output / f'{args.prefix}Preview_{name}.png')
        assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
    if args.details:
        _detail_views(scene, groom, args.output)


if __name__ == '__main__':
    main()
