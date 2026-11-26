"""Inspect rear source/atlas/parent coverage in canonical coordinates in Blender."""

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
from render_v310_smartuv import _import_merged_source
from mesh_to_groom.core import flow_atlas, strand_synthesis
from mesh_to_groom.core.source_analysis import analyze_source
from mesh_to_groom.core.types import CANOPY_COMPONENT, GroomConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    args.output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    source = _import_merged_source(args.source)
    config = GroomConfig(strand_count=24000, points_per_strand=40, auto_budget=False, generate_guides=False)
    analysis = analyze_source(bpy.context, source, None, config)
    if analysis.flow_mode != "CONNECTED":
        raise ValueError(f"Expected CONNECTED, got {analysis.flow_mode}")
    # A view-independent cross-section measurement, projected on canonical YZ.
    h = .008
    w = analysis.crown_relief.half_width
    vertices = np.concatenate([p.vertices for p in analysis.patches])
    ys = np.arange(vertices[:, 1].min(), vertices[:, 1].max() + h, h)
    zs = np.arange(vertices[:, 2].min(), w * .37, h)
    start = min(-1.5, vertices[:, 0].min() - .1)
    hits = [analysis.hair_tree.ray_cast((start, y, z), (1., 0., 0.)) for z in zs for y in ys]
    rear = np.array([hit[3] for hit in hits], dtype=float).reshape(len(zs), len(ys)) + start
    normals = np.array([tuple(hit[1]) if hit[1] is not None else (0., 0., 0.) for hit in hits])
    normals = normals.reshape(*rear.shape, 3)
    owners = np.searchsorted(np.cumsum([len(p.indices) for p in analysis.patches]),
                             [hit[2] if hit[2] is not None else -1 for hit in hits], side="right").reshape(rear.shape)
    surface = np.isfinite(rear) & (rear < -.10 * w)
    front_start = float(vertices[:, 0].max() + .1)
    front = front_start - np.array([[analysis.hair_tree.ray_cast((front_start, y, z), (-1., 0., 0.))[3]
                                     for y in ys] for z in zs], dtype=float)
    np.savez_compressed(args.output / "source.npz", axis_y=ys, axis_z=zs, width=w,
                        source=rear, surface=surface, normals=normals, owners=owners)
    if args.geometry_only:
        return
    exclude = {c for plait in analysis.side_plaits for c in plait.components}
    measured, _ = flow_atlas.build(analysis, exclude)
    attached, _ = flow_atlas.attach_strips(measured, analysis)

    def raster(paths, sign=1.):
        grid = np.full(rear.shape, np.inf)
        for path in paths:
            for f in np.linspace(0., 1., 6):
                p = path[:, :-1] + f * np.diff(path, axis=1)
                ix = np.rint((p[..., 1] - ys[0]) / h).astype(int)
                iz = np.rint((p[..., 2] - zs[0]) / h).astype(int)
                inside = (ix >= 0) & (ix < len(ys)) & (iz >= 0) & (iz < len(zs))
                np.minimum.at(grid, (iz[inside], ix[inside]), sign*p[..., 0][inside])
        return sign*grid

    def sample(strips):
        return [flow_atlas.sample(s, np.linspace(0., 1., 61), np.ones(61), np.ones(61), 95) for s in strips]

    parents = strand_synthesis.synthesize_strands(analysis, config)
    positions = parents.positions / analysis.frame.scale_to_canon
    depths = [raster(paths) for paths in (sample(measured), sample(attached),
                                         [positions])]
    front_parents = raster([positions], -1.)
    masks = [surface & (depth <= rear + .045) for depth in depths]
    region = (zs[:, None] < -.65 * w) & (zs[:, None] > -2.15 * w)
    runs = np.lib.stride_tricks.sliding_window_view(surface, 13, axis=1).all(axis=-1)
    broad = np.zeros_like(surface)
    for i in range(13):
        broad[:, i:i + runs.shape[1]] |= runs
    ratios = {label: [round(float((mask & scope).sum() / max(1, (surface & scope).sum())), 3) for mask in masks]
              for label, scope in (("rear_all", surface), ("lower", region), ("lower_broad", broad & region))}
    aperture = (abs(ys[None]) < .73*w) & (-1.75*w < zs[:, None]) & (zs[:, None] < -.25*w)
    protruding = aperture & (front_parents > np.nan_to_num(front, nan=-.33*w)+.034)
    crown = parents.component == CANOPY_COMPONENT
    crown_front = raster([positions[crown]], -1.)
    crown_leading = protruding & (crown_front >= front_parents - 1e-6)
    posterior = (positions[:, 10:30, 0].mean(axis=1) < -.055) & (parents.component >= 0) & (parents.layer <= 1)
    shafts = positions[posterior]
    x, y, z = np.moveaxis(shafts, -1, 0)
    neck = (abs(y) < .76*w) & (z < -.25*w) & (z > -1.75*w) & (x > -.38)
    row, col = np.where(neck)
    field = flow_atlas.measure_rear_exterior(analysis)
    probes = shafts[row, col]
    ahead = probes[:, 0] > field.depth(probes) + .039
    escaped = np.array([analysis.hair_tree.find_nearest(point, .016)[0] is None for point in probes[ahead]], dtype=bool)
    neck_audit = dict(sample_count=int(neck.sum()), curve_count=int(posterior.sum()),
                      unsupported_by_cv=np.bincount(col[ahead][escaped], minlength=positions.shape[1]).tolist())
    data = dict(width=w, axes=[ys.tolist(), zs.tolist()], region_pixels=int((surface & region).sum()),
                broad_pixels=int((broad & region).sum()), coverage_measured_attached_parents=ratios,
                aperture_samples=int(aperture.sum()), aperture_protruding_samples=int(protruding.sum()),
                aperture_crown_protruding_samples=int(crown_leading.sum()),
                neck_audit=neck_audit,
                parent_stats=parents.stats)
    (args.output / "coverage.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    np.savez_compressed(args.output / "coverage.npz", source=rear, surface=surface, broad=broad, front=front,
                        front_parents=front_parents, aperture=aperture, protruding=protruding, crown_leading=crown_leading,
                        measured=depths[0], attached=depths[1], parents=depths[2])
    print("COVERAGE", ratios, flush=True)


if __name__ == "__main__":
    main()
