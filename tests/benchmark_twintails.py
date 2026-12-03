"""Generate and review a gathered groom in Blender background mode.

Pass SOURCE.glb OUTPUT_DIR after --. Use --draft for diagnostic views or
--render-only to reopen the solved blend. The default publishes the hero groom.
"""

import argparse
import importlib
import json
import sys
from pathlib import Path
from time import perf_counter

import addon_utils
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


VIEWS = {"Front": "Front", "ThreeQuarter": "Three Quarter", "Side": "Side", "Back": "Back"}


def _configure_cycles(scene, draft):
    backend = "METAL" if sys.platform == "darwin" else "OPTIX"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = backend
    prefs.refresh_devices()
    devices = []
    for device in prefs.devices:
        device.use = device.type == backend
        if device.use:
            devices.append(device.name)
    if not devices:
        raise RuntimeError(f"No {backend} device found for this benchmark")
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 24 if draft else 128
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_prefilter = "ACCURATE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.denoising_use_gpu = True
    scene.render.resolution_x = scene.render.resolution_y = 900 if draft else 2048
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_persistent_data = True
    return devices


def _solve(args, scene):
    if args.installed:
        package = "bl_ext.user_default.any_hair"
        assert addon_utils.enable(package, default_set=False) is not None
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
        package = "any_hair"
    setup = importlib.import_module(package + ".core.groom_setup")
    assert bpy.ops.import_scene.gltf(filepath=str(args.source)) == {"FINISHED"}
    source, = (obj for obj in scene.objects if obj.type == "MESH")
    cfg = setup.GroomConfig(strand_count=args.strands, points_per_strand=32, gn_children=3,
                            shader_mode="GOLDEN_CHAMPAGNE", roughness=.30, radial_roughness=.32,
                            color_variation=.37)
    if args.installed:
        settings = scene.any_hair
        settings.source_mesh = source
        for field in ("strand_count", "points_per_strand", "gn_children", "shader_mode", "roughness",
                      "radial_roughness", "color_variation"):
            setattr(settings, field, getattr(cfg, field))
    start = perf_counter()
    result = setup.run_groom_pipeline(bpy.context, source, None, cfg)
    groom = bpy.data.objects[result.groom_object_name]
    setup.setup_studio_lighting(bpy.context, groom)
    scene.view_settings.exposure = -.29
    stat = {**result.stats, "front": result.detected_front_axis, "solve_seconds": perf_counter() - start,
            "parents": len(groom.data.curves), "knots": cfg.points_per_strand,
            "evaluated": len(groom.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.curves)}
    print(json.dumps(stat, default=float), flush=True)
    return groom, stat


def _top_view(scene, groom):
    front = bpy.data.objects["Groom Camera | Front"]
    cam = front.copy()
    cam.data = front.data.copy()
    cam.data.animation_data_clear()
    cam.name = "Diagnostic | Crown"
    scene.collection.objects.link(cam)
    scale = groom["scale_to_canon"]
    cap = groom.data.surface.matrix_world
    center = cap @ Vector((0., 0., .28 * scale))
    cam.location = cap @ Vector((.30 * scale, 0., 2.4 * scale))
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.ortho_scale = 1.48 * scale
    return cam


def _render_details(scene, groom, output):
    """Render clipped native pixels, using the full-size cameras and sampling density."""
    render = scene.render
    old_x, old_y = render.resolution_x, render.resolution_y
    render.resolution_x = render.resolution_y = 2048
    render.use_border = render.use_crop_to_border = True
    scale = groom["scale_to_canon"]
    world = groom.data.surface.matrix_world
    for name, height, width, rows in (("Back", .17, 1200, 720), ("Front", .15, 1040, 800)):
        scene.camera = bpy.data.objects[f"Groom Camera | {VIEWS[name]}"]
        bpy.context.view_layer.update()
        p = world @ Vector((0., 0., height * scale))
        x, y, _ = world_to_camera_view(scene, scene.camera, p)
        left = min(max(0, round(2048*x - width/2)), 2048-width)
        bottom = min(max(0, round(2048*y - rows/2)), 2048-rows)
        render.border_min_x, render.border_max_x = left / 2048, (left+width) / 2048
        render.border_min_y, render.border_max_y = bottom / 2048, (bottom+rows) / 2048
        render.filepath = str(output / f"Detail_{name}.png")
        assert bpy.ops.render.render(write_still=True) == {"FINISHED"}
    render.use_border = render.use_crop_to_border = False
    render.resolution_x, render.resolution_y = old_x, old_y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--installed", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--details-only", action="store_true")
    parser.add_argument("--strands", type=int, default=62000)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    args.output.mkdir(parents=True, exist_ok=True)
    blend = args.output / "Blonde_Twintails_Groom.blend"
    if args.render_only:
        bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
        scene = bpy.context.scene
        groom, = (obj for obj in scene.objects if obj.type == "CURVES")
        stats = {}
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        groom, stats = _solve(args, scene)
    devices = _configure_cycles(scene, args.draft)
    if args.details or args.details_only:
        _render_details(scene, groom, args.output)
    if args.details_only:
        return
    for name, camera in VIEWS.items():
        scene.camera = bpy.data.objects[f"Groom Camera | {camera}"]
        scene.render.filepath = str(args.output / f"Preview_{name}.png")
        assert bpy.ops.render.render(write_still=True) == {"FINISHED"}
    scene.camera = bpy.data.objects["Groom Camera | Three Quarter"]
    scene.render.filepath = "//Preview_ThreeQuarter.png"
    if not args.render_only:
        if not args.draft:
            assert bpy.ops.wm.alembic_export(filepath=str(blend.with_suffix(".abc")), selected=True,
                                              curves_as_mesh=False, export_hair=True, export_particles=False,
                                              start=1, end=1, evaluation_mode="RENDER", as_background_job=False) == {"FINISHED"}
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    if args.draft:
        scene.camera = _top_view(scene, groom)
        scene.render.filepath = str(args.output / "Diagnostic_Crown.png")
        assert bpy.ops.render.render(write_still=True) == {"FINISHED"}
    stats.update(devices=devices, samples=scene.cycles.samples, size=scene.render.resolution_x,
                 denoiser=scene.cycles.denoiser, prefilter=scene.cycles.denoising_prefilter,
                 input_passes=scene.cycles.denoising_input_passes, views=list(VIEWS))
    (args.output / "solve_diagnostics.json").write_text(json.dumps(stats, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
