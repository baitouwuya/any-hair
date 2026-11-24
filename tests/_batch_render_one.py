"""Single-asset Blender 5.3 headless runner invoked by tests/batch_image_to_groom.py."""

from __future__ import annotations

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


def _render_detail_roof(scene, groom, output: Path) -> None:
    cam = bpy.data.objects.new("Batch Roof Camera", bpy.data.cameras.new("Batch Roof Camera"))
    scene.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    scale, world = float(groom.get("scale_to_canon", 1.0)), groom.matrix_world
    cam.data.ortho_scale = 0.92 * scale
    center = world @ (scale * Vector((0.025, 0.0, 0.26)))
    cam.location = center + 3.0 * (world.to_quaternion() @ Vector((0.49, 0.16, 0.86)))
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    scene.render.filepath = str(output / "Detail_Roof.png")
    assert bpy.ops.render.render(write_still=True) == {"FINISHED"}


def _import_merged_source(glb_path: Path):
    assert bpy.ops.import_scene.gltf(filepath=str(glb_path)) == {"FINISHED"}
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in {glb_path}")
    if len(meshes) == 1:
        return meshes[0]
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    assert bpy.ops.object.join() == {"FINISHED"}
    return bpy.context.view_layer.objects.active


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--colors-json", type=Path, default=None)
    parser.add_argument("--shader", default="CUSTOM_GRADIENT")
    parser.add_argument("--installed", action="store_true")
    parser.add_argument("--size", type=int, default=768)
    parser.add_argument("--samples", type=int, default=36)
    parser.add_argument("--strands", type=int, default=48000)
    parser.add_argument("--auto-budget", action="store_true")
    parser.add_argument("--views", nargs="+", choices=(*VIEWS, "Roof"), default=(*VIEWS, "Roof"))
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    args.output.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    package = "bl_ext.user_default.mesh_to_groom" if args.installed else "mesh_to_groom"
    if args.installed:
        assert addon_utils.enable(package, default_set=False) is not None, package
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))

    setup = importlib.import_module(package + ".core.groom_setup")
    source = _import_merged_source(args.source)

    cfg_kwargs = dict(
        strand_count=args.strands,
        points_per_strand=32,
        auto_budget=args.auto_budget,
        gn_children=3,
        shader_mode=args.shader,
    )
    if args.colors_json and args.colors_json.exists() and args.shader == "CUSTOM_GRADIENT":
        cdata = json.loads(args.colors_json.read_text(encoding="utf-8"))
        cfg_kwargs["root_color"] = tuple(cdata["root_linear"])
        cfg_kwargs["mid_color"] = tuple(cdata["mid_linear"])
        cfg_kwargs["tip_color"] = tuple(cdata["tip_linear"])
        cfg_kwargs["ombre_start"] = 0.45
        cfg_kwargs["ombre_softness"] = 0.45

    config = setup.GroomConfig(**cfg_kwargs)
    start = perf_counter()
    result = setup.run_groom_pipeline(bpy.context, source, None, config)
    solve_sec = perf_counter() - start
    groom = bpy.data.objects[result.groom_object_name]
    setup.setup_studio_lighting(bpy.context, groom)

    tiers = []
    if "foreground_tier" in groom.data.attributes:
        arr = np.empty(len(groom.data.curves), np.int32)
        groom.data.attributes["foreground_tier"].data.foreach_get("value", arr)
        tiers = np.bincount(arr).tolist()

    stats = dict(
        result.stats,
        detected_front_axis=result.detected_front_axis,
        curve_count=result.curve_count,
        source_ribbons=result.source_ribbons,
        accessory_components_separated=result.accessory_components_separated,
        solve_seconds=round(solve_sec, 3),
        tiers=tiers,
        package=package,
        shader_mode=args.shader,
    )
    (args.output / "solve.json").write_text(json.dumps(stats, indent=2, default=float), encoding="utf-8")

    scene = bpy.context.scene
    _configure_gpu(scene)
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 8
    scene.render.resolution_x = scene.render.resolution_y = args.size
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.exposure = 0.0

    for view in args.views:
        if view == "Roof":
            _render_detail_roof(scene, groom, args.output)
        else:
            scene.camera = bpy.data.objects[f"Groom Camera | {VIEWS[view]}"]
            scene.render.filepath = str(args.output / f"Preview_{view}.png")
            assert bpy.ops.render.render(write_still=True) == {"FINISHED"}
    print("BATCH GROOM DONE", args.source.name, json.dumps({"solve_seconds": stats["solve_seconds"], "front": stats["detected_front_axis"]}), flush=True)


if __name__ == "__main__":
    main()
