"""Headless Blender 5.3 Smart UV solve/render runner for the v3.1 review."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from time import perf_counter

import bpy
import numpy as np
from mathutils import Vector


VIEWS = {
    "Front": "Front",
    "ThreeQuarter": "Three Quarter",
    "Back": "Back",
}


def _import_merged_source(path: Path):
    if bpy.ops.import_scene.gltf(filepath=str(path)) != {"FINISHED"}:
        raise RuntimeError(f"Could not import {path}")
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in {path}")
    if len(meshes) == 1:
        return meshes[0]
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if bpy.ops.object.join() != {"FINISHED"}:
        raise RuntimeError(f"Could not merge imported meshes from {path}")
    return bpy.context.view_layer.objects.active


def _roof_camera(scene, groom):
    cam = bpy.data.objects.new("V310 Roof Camera", bpy.data.cameras.new("V310 Roof Camera"))
    scene.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    scale = float(groom.get("scale_to_canon", 1.0))
    world = groom.matrix_world
    center = world @ (scale * Vector((0.025, 0.0, 0.26)))
    cam.location = center + 3.0 * (world.to_quaternion() @ Vector((0.49, 0.16, 0.86)))
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.ortho_scale = 0.92 * scale
    return cam


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smart-uv", default="AUTO", choices=("AUTO", "ON", "OFF"))
    parser.add_argument("--shader", default="SOURCE_TEXTURE")
    parser.add_argument("--strands", type=int, default=24000)
    parser.add_argument("--points", type=int, default=40)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--solve-only", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    args.output.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
    setup = importlib.import_module("mesh_to_groom.core.groom_setup")
    source = _import_merged_source(args.source)
    config = setup.GroomConfig(
        strand_count=args.strands,
        points_per_strand=args.points,
        gn_children=3,
        shader_mode=args.shader,
        smart_uv_mode=args.smart_uv,
        auto_budget=False,
        generate_guides=False,
    )

    began = perf_counter()
    result = setup.run_groom_pipeline(bpy.context, source, None, config)
    solve_seconds = perf_counter() - began
    groom = bpy.data.objects[result.groom_object_name]

    stats = dict(
        result.stats,
        detected_front_axis=result.detected_front_axis,
        curve_count=result.curve_count,
        source_ribbons=result.source_ribbons,
        accessory_components_separated=result.accessory_components_separated,
        solve_seconds=round(solve_seconds, 3),
        effective_strand_count=args.strands,
        effective_points_per_strand=args.points,
        shader_mode=args.shader,
        smart_uv_mode=args.smart_uv,
    )
    (args.output / "solve.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    if args.solve_only:
        print("Smart UV solve", args.smart_uv, stats["solve_seconds"], flush=True)
        return

    setup.setup_studio_lighting(bpy.context, groom)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 8
    scene.render.resolution_x = scene.render.resolution_y = args.size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_persistent_data = True
    scene.view_settings.exposure = 0.0

    for view, camera_name in VIEWS.items():
        scene.camera = bpy.data.objects[f"Groom Camera | {camera_name}"]
        scene.render.filepath = str(args.output / f"Preview_{view}.png")
        if bpy.ops.render.render(write_still=True) != {"FINISHED"}:
            raise RuntimeError(f"Render failed for {view}")
    scene.camera = _roof_camera(scene, groom)
    scene.render.filepath = str(args.output / "Detail_Roof.png")
    if bpy.ops.render.render(write_still=True) != {"FINISHED"}:
        raise RuntimeError("Render failed for Roof")
    print("V310 SMARTUV DONE", args.source.name, json.dumps({"solve_seconds": stats["solve_seconds"], "mode": args.smart_uv}), flush=True)


if __name__ == "__main__":
    main()
