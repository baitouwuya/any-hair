"""Time, audit, and render one benchmark asset in Blender 5.3.

blender -b --factory-startup --python-exit-code 1 --python tests/benchmark_blue_hair.py --
    SOURCE.glb OUTPUT_DIR [--measure-only | --render-only] [--installed] [--profile]
"""

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Vector


def write_json(path, data):
    def scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot serialize {type(value).__name__}")

    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=scalar) + "\n", encoding="utf-8")


def _turn_summary(turn, region):
    maxima = np.max(np.where(region & np.isfinite(turn), turn, -1.), axis=1)
    maxima = maxima[maxima >= 0.]
    return dict(curves=len(maxima), kinky_count=int((maxima > .15).sum()),
                reversal_count=int((maxima > 1.).sum()),
                p99_turn=float(np.quantile(maxima, .99)) if len(maxima) else None,
                max_turn=float(maxima.max()) if len(maxima) else None)


def _flow_summary(tangent, mask):
    v = tangent[mask]
    return dict(segments=len(v), curves=int(mask.any(axis=1).sum()),
                mean_abs_tx=float(abs(v[:, 0]).mean()) if len(v) else None,
                mean_abs_ty=float(abs(v[:, 1]).mean()) if len(v) else None,
                mean_tz=float(v[:, 2].mean()) if len(v) else None)


def _crown(points):
    x, y, z = np.moveaxis(points, -1, 0)
    return (x >= -.30) & (x <= .04) & (abs(y) < .14) & (z > .18)


def _metrics(analysis, strands):
    points = strands.positions / analysis.frame.scale_to_canon
    step = np.diff(points, axis=1).astype(np.float64)
    length = np.linalg.norm(step, axis=-1)
    tangent = step / np.maximum(length[..., None], 1e-14)
    turn = 1. - np.clip(np.sum(tangent[:, :-1] * tangent[:, 1:], axis=-1), -1., 1.)
    turn[(length[:, 1:] < 1e-9) | (length[:, :-1] < 1e-9)] = np.nan
    crown = _crown(points[:, 1:-1])
    bridge = strands.stats["bridge_points"]
    x, y, z = np.moveaxis((points[:, 1:] + points[:, :-1]) * .5, -1, 0)
    temple = (x > .04) & (abs(y) > .13) & (abs(y) < .32) & (z < .18) & (z > -.28)
    comp1 = (strands.component[:, None] == 1) & (abs(y) > .13) & (z < .18)
    entry = _crown(points[:, bridge])
    digest = hashlib.sha256()
    for field in ("positions", "root_uv", "radius", "clump_offset", "finish_allowance", "layer",
                  "depth", "feather", "density_key", "flyaway_key", "component", "ombre_factor"):
        digest.update(getattr(strands, field).tobytes())
    return dict(
        parent_digest_sha256=digest.hexdigest(), cheek=_flow_summary(tangent, temple),
        cheek_component_one_legacy_box=_flow_summary(tangent, comp1), back_crown=_turn_summary(turn, crown),
        back_crown_join=_turn_summary(turn[:, :bridge + 2], crown[:, :bridge + 2]),
        crown_bridge_positive_dot_fraction=float(np.mean(np.sum((points[entry, bridge] - points[entry, 0]) *
            (points[entry, bridge + 2] - points[entry, bridge]), axis=1) > 0)) if entry.any() else None,
        root_snap_max_error_world=float(np.linalg.norm(
            (points[:, 0] - analysis.scalp.roots(strands.root_uv)) * analysis.frame.scale_to_canon, axis=1).max()),
    )


def _collision_count(points, tree, bounds):
    """Count curves whose sampled Catmull-Rom spans hit an accessory triangle."""
    if tree is None:
        return 0
    result = 0
    for part in np.array_split(points, max(1, (len(points) + 2047) // 2048)):
        a, step = part[:, :-1], np.diff(part, axis=1)
        zero = np.zeros_like(step[:, :1])
        left = (np.concatenate((zero, step[:, :-1]), axis=1) - step) / 6.
        right = (step - np.concatenate((step[:, 1:], zero), axis=1)) / 6.
        c, d = a + step / 3. + left, part[:, 1:] - step / 3. + right
        low = np.minimum(np.minimum(a, part[:, 1:]), np.minimum(c, d))
        high = np.maximum(np.maximum(a, part[:, 1:]), np.maximum(c, d))
        near = np.zeros(a.shape[:2], bool)
        for lo, hi in bounds:
            near |= ((low <= hi) & (high >= lo)).all(axis=-1)
        rows = np.where(near)[0]
        if not len(rows):
            continue
        u = np.linspace(0., 1., 9)[None, :, None]
        curve = a[near, None] + u * step[near, None]
        curve += 3. * u * (1. - u) * ((1. - u) * left[near, None] + u * right[near, None])
        delta = np.diff(curve, axis=1)
        hit = set()
        for row, starts, directions, lengths in zip(rows, curve[:, :-1].tolist(), delta.tolist(),
                                                      np.linalg.norm(delta, axis=-1).tolist()):
            if row not in hit and any(d > 0 and tree.ray_cast(p, v, d)[0] is not None
                                      for p, v, d in zip(starts, directions, lengths)):
                hit.add(row)
        result += len(hit)
    return result


FLAGSHIP_SIZE = 2048
FLAGSHIP_SAMPLES = 128
FLAGSHIP_DENOISER = "OPENIMAGEDENOISE"


def _configure_gpu(scene, size=1024, samples=48, *, denoiser="OPTIX"):
    backend = "METAL" if sys.platform == "darwin" else "OPTIX"
    if backend == "METAL" and denoiser == "OPTIX":
        denoiser = FLAGSHIP_DENOISER
    cycles = bpy.context.preferences.addons["cycles"].preferences
    cycles.compute_device_type = backend
    cycles.refresh_devices()
    devices = [d.name for d in cycles.devices if d.type == backend]
    if not devices:
        raise RuntimeError(f"No {backend} GPU; benchmark does not fall back to CPU")
    for device in cycles.devices:
        device.use = device.type == backend
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = denoiser
    if denoiser == FLAGSHIP_DENOISER:
        scene.cycles.denoising_prefilter = "ACCURATE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        scene.cycles.denoising_use_gpu = True
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_persistent_data = True
    return devices


VIEWS = {"Front": "Front", "ThreeQuarter": "Three Quarter", "Side": "Side", "Back": "Back"}


def _render(output, *, flagship=False):
    from bpy_extras.object_utils import world_to_camera_view

    scene = bpy.context.scene
    size, samples = (FLAGSHIP_SIZE, FLAGSHIP_SAMPLES) if flagship else (1024, 48)
    denoiser = FLAGSHIP_DENOISER if flagship else "OPTIX"
    devices = _configure_gpu(scene, size, samples, denoiser=denoiser)
    scene.render.use_border = False
    for filename, camera in VIEWS.items():
        scene.camera = bpy.data.objects[f"Groom Camera | {camera}"]
        prefix = "Blue_Preview_" if flagship else ""
        scene.render.filepath = str(output / f"{prefix}{filename}.png")
        if bpy.ops.render.render(write_still=True) != {"FINISHED"}:
            raise RuntimeError(f"Render did not finish: {filename}")

    if flagship:
        if bpy.ops.wm.alembic_export(filepath=str(output / "Blue_Hair_Groom.abc"), selected=True,
                                     curves_as_mesh=False, export_hair=True, export_particles=False,
                                     uvs=True, normals=True, evaluation_mode="RENDER", start=1, end=1,
                                     as_background_job=False) != {"FINISHED"}:
            raise RuntimeError("Flagship Alembic export did not finish")
        scene.camera = bpy.data.objects["Groom Camera | Three Quarter"]
        scene.render.filepath = "//Blue_Preview_ThreeQuarter.png"
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(output / "Blue_Hair_Groom.blend"), compress=True)
        backend = "METAL" if sys.platform == "darwin" else "OPTIX"
        write_json(output / "render.json", dict(devices=devices, samples=samples, size=size, views=list(VIEWS),
                                                compute_device_type=backend, denoiser=scene.cycles.denoiser,
                                                denoising_prefilter=scene.cycles.denoising_prefilter,
                                                denoising_input_passes=scene.cycles.denoising_input_passes))
        return

    # Crop native pixels from an identically framed 2048px camera render.
    scene.render.resolution_x = scene.render.resolution_y = 2048
    scene.render.use_border = scene.render.use_crop_to_border = True
    scalp = bpy.data.objects["Scalp | UV Surface"]
    scale = next(o["scale_to_canon"] for o in bpy.data.objects if o.type == "CURVES")
    crops = {"crop_front_bangs": ("Front", (.16, 0., .14)),
             "crop_3q_temple": ("Three Quarter", (.14, .24, .055)),
             "crop_back_crown": ("Back", (-.16, 0., .24))}
    for filename, (view, xyz) in crops.items():
        scene.camera = bpy.data.objects[f"Groom Camera | {view}"]
        bpy.context.view_layer.update()
        center = world_to_camera_view(scene, scene.camera, scalp.matrix_world @ (scale * Vector(xyz)))
        x, y = np.clip((center.x, center.y), .25, .75)
        x, y = round(x * 2048) / 2048, round(y * 2048) / 2048
        scene.render.border_min_x, scene.render.border_max_x = x - .25, x + .25
        scene.render.border_min_y, scene.render.border_max_y = y - .25, y + .25
        scene.render.filepath = str(output / f"{filename}.png")
        bpy.ops.render.render(write_still=True)
    write_json(output / "render.json", dict(devices=devices, samples=samples, size=size, views=list(VIEWS), crops=list(crops)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--installed", action="store_true")
    parser.add_argument("--measure-only", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--flagship", action="store_true", help="Render and export SOURCE.blend to OUTPUT_DIR")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--strands", type=int, default=62000)
    parser.add_argument("--front-axis", choices=("AUTO", "POS_X", "POS_Y", "NEG_X", "NEG_Y"), default="AUTO")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    args.output.mkdir(parents=True, exist_ok=True)
    if args.flagship:
        bpy.ops.wm.open_mainfile(filepath=str(args.source))
        groom, = (o for o in bpy.context.scene.objects if o.type == "CURVES")
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        groom.select_set(True)
        bpy.context.view_layer.objects.active = groom
        _render(args.output, flagship=True)
        return
    if args.render_only:
        bpy.ops.wm.open_mainfile(filepath=str(args.output / "Groom.blend"))
        _render(args.output)
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if args.installed:
        import addon_utils
        package = "bl_ext.user_default.any_hair"
        assert addon_utils.enable(package, default_set=False) is not None
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
        package = "any_hair"
    setup = importlib.import_module(package + ".core.groom_setup")
    config = setup.GroomConfig(strand_count=args.strands, gn_children=3, shader_mode="SAPPHIRE_BLUE",
                             front_axis=args.front_axis)
    bpy.ops.import_scene.gltf(filepath=str(args.source))
    source, = (o for o in bpy.context.scene.objects if o.type == "MESH")
    source.data.calc_loop_triangles()
    stats = dict(source=str(args.source), source_vertices=len(source.data.vertices),
                 source_triangles=len(source.data.loop_triangles), blender=bpy.app.version_string,
                 requested_front_axis=args.front_axis, strand_count=config.strand_count,
                 points_per_strand=config.points_per_strand, gn_children=config.gn_children, shader_mode=config.shader_mode)
    if args.profile:
        import cProfile
        profiler = cProfile.Profile()
        profiler.enable()
    started = perf_counter()
    analysis = setup.analyze_source(bpy.context, source, None, config)
    after_analysis = perf_counter()
    strands = setup.synthesize_strands(analysis, config)
    after_solve = perf_counter()
    if args.profile:
        profiler.disable()
        profiler.dump_stats(str(args.output / "profile.pstats"))
    stats.update(analysis_sec=after_analysis - started, synthesis_sec=after_solve - after_analysis,
                 solve_sec=after_solve - started, cascade=analysis.cascade, front_axis=analysis.frame.front_axis,
                 hair_patches=len(analysis.patches), accessories_separated=len(analysis.accessories),
                 accessory_triangles=sum(len(p.indices) for p in analysis.accessories),
                 components=[dict(id=p.component, triangles=len(p.indices), area=p.area) for p in analysis.patches],
                 analysis=analysis.stats, synthesis=strands.stats, **_metrics(analysis, strands))
    canonical = strands.positions / analysis.frame.scale_to_canon
    stats["accessory_collision_count_parents"] = _collision_count(canonical, analysis.accessory_tree, analysis.accessory_bounds)
    if not args.measure_only:
        with patch.object(setup, "analyze_source", return_value=analysis), patch.object(setup, "synthesize_strands", return_value=strands):
            result = setup.run_groom_pipeline(bpy.context, source, None, config)
        groom = bpy.data.objects[result.groom_object_name]
        scalp = bpy.data.objects[result.scalp_object_name]
        assert not scalp.hide_render and scalp.data.materials[0].name == "Scalp | Matte Root Cap"
        setup.setup_studio_lighting(bpy.context, groom)
        assert not any("Head Occluder" in o.name for o in bpy.context.scene.objects)
        evaluated = groom.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        assert len(evaluated.curves) == args.strands * config.gn_children
        xyz = np.empty((len(evaluated.position_data), 3), np.float32)
        evaluated.position_data.foreach_get("vector", xyz.ravel())
        stats["accessory_collision_count"] = _collision_count(
            xyz.reshape(-1, config.points_per_strand, 3) / analysis.frame.scale_to_canon,
            analysis.accessory_tree, analysis.accessory_bounds)
        stats["scalp"] = dict(rendered=True, material=scalp.data.materials[0].name, head_occluder=False)
        stats["evaluated_curves"] = len(evaluated.curves)
        stats["gpu"] = _configure_gpu(bpy.context.scene)
        bpy.context.scene.render.filepath = "//ThreeQuarter.png"
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(args.output / "Groom.blend"), compress=True)
    write_json(args.output / "metrics.json", stats)
    print(f"BENCHMARK {args.output.name}: {stats['solve_sec']:.3f}s, {args.strands} parents, "
          f"{stats['hair_patches']} patches, {stats['accessories_separated']} accessories", flush=True)


if __name__ == "__main__":
    main()
