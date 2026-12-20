"""Orthographic, depth-tested geometry diagnostics. No image library or bpy required."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterator
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .export_io import encode_png, require_blender
from .model import CardsResult, GroomResult, MeshData

_TILE = 400
_VIEWS = ("FRONT", "3/4 FRONT-LEFT", "SIDE", "BACK")
_AXES = ("AUTO", "POS_X", "NEG_X", "POS_Y", "NEG_Y", "POS_Z", "NEG_Z")
# Five-bit rows, seven pixels tall. Only the diagnostic labels need glyphs.
_FONT = {
    "A": (14,17,17,31,17,17,17), "B": (30,17,17,30,17,17,30), "C": (15,16,16,16,16,16,15),
    "D": (30,17,17,17,17,17,30), "E": (31,16,16,30,16,16,31), "F": (31,16,16,30,16,16,16),
    "I": (14,4,4,4,4,4,14), "K": (17,18,20,24,20,18,17), "L": (16,16,16,16,16,16,31),
    "N": (17,25,25,21,19,19,17), "O": (14,17,17,17,17,17,14), "R": (30,17,17,30,20,18,17),
    "S": (15,16,16,14,1,1,30), "T": (31,4,4,4,4,4,4), "3": (30,1,1,14,1,1,30),
    "4": (2,6,10,18,31,2,2), "/": (1,1,2,4,8,16,16), "-": (0,0,0,14,0,0,0), " ": (0,)*7,
}


def _sheet(tiles: list[np.ndarray]) -> bytes:
    for tile, name in zip(tiles, _VIEWS):
        tile[:32] = (23, 32, 46)
        tile[9:23, 12:16] = (90, 214, 203)
        for j, char in enumerate(name):
            mask = (np.array(_FONT[char])[:, None] >> np.arange(4, -1, -1)) & 1
            x = 26 + j * 12
            tile[9:23, x:x+10][mask.repeat(2, 0).repeat(2, 1).astype(bool)] = (227, 236, 245)
    image = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
    image[:, _TILE-1:_TILE+1] = image[_TILE-1:_TILE+1] = (85, 104, 124)
    return encode_png(image)


def _axis(name: str) -> np.ndarray:
    return np.eye(3)["XYZ".index(name[-1])] * (1 if name.startswith("POS") else -1)


def _views(frame: dict, front: str) -> list[np.ndarray]:
    if front == "AUTO":
        front = _AXES[frame.get("front_axis", 0)]
    f = _axis("NEG_Y" if front == "AUTO" else front)
    up = _axis(frame.get("up_axis_name", "POS_Z"))
    if f @ up:
        up = _axis("POS_Y" if f[2] else "POS_Z")
    left = np.cross(up, f)
    return [np.column_stack((np.cross(up, d), -up, d)) for d in (f, (f+left)/np.sqrt(2), left, -f)]


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum('ij,ij->i', a, b)


def _root_distances(roots: np.ndarray, mesh: MeshData) -> np.ndarray:
    """Exact point/surface distances on a deterministic, bounded sample of roots."""
    sample = roots[np.linspace(0, len(roots)-1, min(len(roots), 128), dtype=int)]
    # Coarse boxes over contiguous face blocks keep the broad phase cheap on
    # large sculpts. Bounds must come from referenced vertices, not loose ones.
    block = 64
    faces = mesh.indices
    starts = np.arange(0, len(faces), block)
    lo = np.empty((len(faces), 3))
    hi = np.empty_like(lo)
    for start in range(0, len(faces), 65536):
        block_slice = slice(start, start+65536)
        tri = mesh.positions[faces[block_slice]]
        lo[block_slice], hi[block_slice] = tri.min(1), tri.max(1)
    boxes = np.minimum.reduceat(lo, starts, axis=0), np.maximum.reduceat(hi, starts, axis=0)
    vertices = mesh.positions[faces[::max(1, len(faces)//16384), 0]]
    distances = []
    for point in sample:
        delta = vertices - point
        bound = np.min(_dot(delta, delta))
        gap = np.maximum(0, np.maximum(boxes[0]-point, point-boxes[1]))
        ids = (starts[_dot(gap, gap) <= bound, None] + np.arange(block)).ravel()
        ids = ids[ids < len(faces)]
        gap = np.maximum(0, np.maximum(lo[ids]-point, point-hi[ids]))
        a, b, c = mesh.positions[faces[ids[_dot(gap, gap) <= bound]]].transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        n2 = _dot(normal, normal)
        inside = n2 > 0
        for x, y in ((a, b), (b, c), (c, a)):
            edge, v = y-x, point-x
            inside &= _dot(np.cross(edge, v), normal) >= 0
            t = np.clip(_dot(v, edge) / np.maximum(_dot(edge, edge), 1e-300), 0, 1)
            diff = v - edge*t[:, None]
            bound = min(bound, np.min(_dot(diff, diff), initial=bound))
        if inside.any():
            bound = min(bound, np.min(_dot(point-a, normal)[inside]**2 / n2[inside]))
        distances.append(np.sqrt(bound))
    return np.array(distances) * mesh.meters_per_unit


def _stats(data: np.ndarray) -> dict:
    return dict(count=len(data), mean_m=float(data.mean()), p95_m=float(np.percentile(data, 95)), max_m=float(data.max()))


@dataclass
class _Layer:
    points: np.ndarray
    faces: np.ndarray | None
    color: tuple[int, int, int]
    offsets: np.ndarray | None = None
    ids: np.ndarray | None = None


class _Buffer:
    def __init__(self) -> None:
        self.depth = np.full(_TILE**2, -np.inf)
        self.rgb = np.full((_TILE**2, 3), (35, 46, 61), dtype=np.uint8)

    def write(self, pixels: np.ndarray, depth: np.ndarray, colors: np.ndarray) -> None:
        np.maximum.at(self.depth, pixels, depth)
        winners = depth == self.depth[pixels]
        self.rgb[pixels[winners]] = np.clip(colors[winners], 0, 255)


def _runs(counts: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expand ragged spans without Python loops over individual pixels."""
    ends = counts.cumsum()
    start = 0
    while start < len(ends):
        base = ends[start-1] if start else 0
        stop = max(start+1, int(ends.searchsorted(base+180000, side='right')))
        ids = np.repeat(np.arange(start, stop), counts[start:stop])
        if len(ids):
            yield ids, np.arange(base, ends[stop-1]) - (ends[ids]-counts[ids])
        start = stop


def _triangles(buf: _Buffer, xyz: np.ndarray, layer: _Layer) -> None:
    assert layer.faces is not None
    for start in range(0, len(layer.faces), 65536):
        batch = slice(start, start+65536)
        ids = None if layer.ids is None else layer.ids[batch]
        _rasterize(buf, xyz[layer.faces[batch]], layer.color, ids)


def _rasterize(buf: _Buffer, tri: np.ndarray, base: tuple[int, int, int], card_ids: np.ndarray | None) -> None:
    lo = np.ceil(tri[:, :, :2].min(1)).astype(int).clip(0, _TILE-1)
    hi = np.floor(tri[:, :, :2].max(1)).astype(int).clip(0, _TILE-1)
    w, h = np.maximum(0, hi-lo+1).T
    a, b, c = tri.transpose(1, 0, 2)
    u, v = b-a, c-a
    normal = np.cross(u, v)
    area = normal[:, 2].copy()
    normal *= np.sign(area[:, None]) / np.maximum(1e-12, np.linalg.norm(normal, axis=1, keepdims=True))
    light = .55 + .43 * np.maximum(0, normal @ [-.38, -.55, .74])
    color = np.asarray(base) * light[:, None]
    if card_ids is not None:
        palette = np.array([[68,214,209], [95,179,255], [246,180,99], [160,150,255], [102,223,160]])
        color = palette[card_ids % len(palette)] * light[:, None]
    for ids, k in _runs(np.where(abs(area) > 1e-10, w*h, 0)):
        x, y = lo[ids, 0]+k%w[ids], lo[ids, 1]+k//w[ids]
        dx, dy = x-a[ids, 0], y-a[ids, 1]
        s = (dx*v[ids, 1] - dy*v[ids, 0]) / area[ids]
        t = (dy*u[ids, 0] - dx*u[ids, 1]) / area[ids]
        keep = (s >= -1e-7) & (t >= -1e-7) & (s+t <= 1.0000001)
        z = (a[ids, 2] + s*u[ids, 2] + t*v[ids, 2])[keep]
        buf.write((y*_TILE+x)[keep], z, color[ids[keep]] * (.94+z[:, None]/900))


def _strands(buf: _Buffer, xyz: np.ndarray, offsets: np.ndarray) -> None:
    # Never join one strand's tip to the next root.
    lengths = np.diff(offsets)
    curve = np.repeat(np.arange(len(lengths)), lengths)
    delta = np.diff(xyz, axis=0)
    steps = np.maximum(1, np.ceil(abs(delta[:, :2]).max(1)).astype(int))
    counts = steps + 1
    counts[offsets[1:-1]-1] = 0
    for ids, k in _runs(counts):
        t = k / steps[ids]
        pos = xyz[ids] + delta[ids]*t[:, None]
        x, y = np.rint(pos[:, :2]).astype(int).T
        strand = curve[ids]
        along = (ids-offsets[strand]+t)/(lengths[strand]-1)
        tint = .68 + .32*((strand*0.618034) % 1) + pos[:, 2]/950
        color = ([31, 123, 156] + along[:, None]*[108, 117, 69])*tint[:, None]
        buf.write(y*_TILE+x, pos[:, 2], color)


def _workbench(layers: list[_Layer], transforms: list[np.ndarray], blender: str | None) -> list[np.ndarray]:
    executable = require_blender(blender)
    with tempfile.TemporaryDirectory(prefix="anyhair-workbench-") as temp:
        root = Path(temp)
        for i, layer in enumerate(layers):
            np.savez(root / f"{i}.npz", points=layer.points, color=layer.color,
                     faces=layer.faces if layer.faces is not None else [],
                     offsets=layer.offsets if layer.offsets is not None else [])
        np.save(root / "views.npy", transforms)
        script = Path(__file__).with_name("_workbench.py")
        proc = subprocess.run([str(executable), "-b", "--factory-startup", "--disable-autoexec",
                               "--python-exit-code", "1", "--python", str(script), "--", temp, str(_TILE)],
                              capture_output=True, timeout=180, stdin=subprocess.DEVNULL)
        if proc.returncode or not (root / 'tiles.npy').exists():
            raise RuntimeError("Blender Workbench preview failed; try software. " +
                               (proc.stdout+proc.stderr)[-900:].decode('utf8', 'replace'))
        return list(np.load(root / 'tiles.npy', allow_pickle=False))


def diagnose(source: MeshData, output: GroomResult | CardsResult | MeshData | None = None,
             head: MeshData | None = None, *, backend: str | None = "software", blender: str | None = None,
             front_axis: str = "AUTO") -> tuple[dict, bytes | None]:
    """Return QA and optional PNG. Silhouettes use independent, unoccluded masks."""
    if backend not in (None, "software", "blender"):
        raise ValueError("Preview backend must be software or blender")
    layers = [_Layer(source.positions, source.indices, (163, 179, 199))]
    if head is not None:
        layers.append(_Layer(head.positions, head.indices, (210, 166, 139)))
    qa = dict(warnings=[], silhouette_coverage={}, curve_count=0, card_count=0, preview_backend=backend)
    frame = {}
    if isinstance(output, GroomResult):
        frame = output.frame
        offsets = output.curves['offsets'].astype(np.int64)
        layers.append(_Layer(output.points['positions_xyz'], None, (66, 207, 204), offsets))
        if (len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != output.point_count
                or np.any(np.diff(offsets) < 2)):
            raise ValueError('Invalid strand offsets')
        qa['curve_count'] = output.curve_count
    elif isinstance(output, CardsResult):
        frame = output.frame
        ranges = output.card_ranges
        ids = np.searchsorted(ranges['first_index'], np.arange(len(output.indices))*3, side='right')-1
        layers.append(_Layer(output.vertices, output.indices, (68, 214, 209), ids=ids))
        budget = output.stats.get('triangle_budget')
        qa.update(card_count=len(ranges), triangle_count=len(output.indices),
                  atlas_planes=[dict(semantic=k, width=v['width'], height=v['height'])
                                for k, v in output.atlas_planes.items()])
        if budget:
            qa.update(triangle_budget=budget, within_budget=len(output.indices) <= budget,
                      budget_utilization=len(output.indices)/budget)
            if not qa['within_budget']:
                qa['warnings'].append('Triangle budget exceeded.')
    elif output is not None:
        layers.append(_Layer(output.positions, output.indices, (68, 214, 209)))
        qa.update(triangle_count=len(output.indices))
    if any(not len(layer.points) or not np.isfinite(layer.points).all() for layer in layers):
        raise ValueError('Cannot preview empty or non-finite geometry')
    bounds = np.array([[layer.points.min(0), layer.points.max(0)] for layer in layers])
    lo, hi = bounds[:, 0].min(0), bounds[:, 1].max(0)
    center = (hi+lo)/2
    units = source.meters_per_unit
    qa['source_bounds_m'] = (bounds[0]*units).tolist()
    span = bounds[0, 1]-bounds[0, 0]
    if output is not None:
        box = bounds[-1]
        qa['output_bounds_m'] = (box*units).tolist()
        size = box[1]-box[0]
        overlap = np.maximum(0, np.minimum(box[1], bounds[0, 1])-np.maximum(box[0], bounds[0, 0]))
        qa['bbox_expansion_ratio'] = [float(a/b) if b else None for a, b in zip(size, span)]
        qa['bbox_coverage'] = [float(a/b) if b else None for a, b in zip(overlap, span)]
        if np.any(size > span*1.5 + .05*np.linalg.norm(span)):
            qa['warnings'].append('Output extends substantially beyond source dimensions.')
        if isinstance(output, GroomResult):
            xyz = layers[-1].points
            delta = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
            delta[offsets[1:-1]-1] = 0
            lengths = np.add.reduceat(delta, offsets[:-1])*units
            qa['strand_length'] = _stats(lengths)
            qa['zero_length_strands'] = int((lengths <= 1e-10).sum())
            if qa['zero_length_strands']:
                qa['warnings'].append('Degenerate strands detected.')
            roots = xyz[offsets[:-1]]
        elif isinstance(output, CardsResult):
            roots = output.vertices[output.card_ranges['first_vertex']]
        else:
            roots = None
        if roots is not None and len(roots):
            qa['root_to_source'] = _stats(_root_distances(roots, source))
            if qa['root_to_source']['p95_m'] > .1*np.linalg.norm(span)*units:
                qa['warnings'].append('P95 root distance exceeds 10% of source diagonal; check scalp fit.')
    tiles, transforms = [], []
    for label, view in zip(_VIEWS, _views(frame, front_axis)):
        # Fit the projected world box, not its 3-D diagonal. Preserve a little gutter.
        projected = (hi-lo) @ abs(view[:, :2])
        scale = (_TILE-66) / max(float(projected.max()), float(max(hi-lo))*.5, 1e-12)
        transforms.append(np.vstack((view*scale, center)))
        scene = _Buffer()
        for i, layer in enumerate(layers):
            xyz = (layer.points-center) @ view * scale + [_TILE/2, _TILE/2+16, 0]
            layer_buf = _Buffer()
            if layer.offsets is None:
                _triangles(layer_buf, xyz, layer)
            else:
                _strands(layer_buf, xyz, layer.offsets)
            mask = np.isfinite(layer_buf.depth)
            if i == 0:
                source_mask = mask
                if not mask.any():
                    qa['warnings'].append(f'{label}: no source surface visible at this resolution.')
            if output is not None and i == len(layers)-1:
                # Small depth tolerance for curves laid directly on the clay surface.
                layer_buf.depth += .75
                intersection = int((mask & source_mask).sum())
                source_area = int(source_mask.sum())
                union = int((mask | source_mask).sum())
                qa['silhouette_coverage'][label] = dict(
                    coverage=intersection/source_area if source_area else None,
                    area_ratio=int(mask.sum())/source_area if source_area else None,
                    iou=intersection/union if union else None)
                if source_mask.any() and not intersection:
                    qa['warnings'].append(f'{label}: no projected overlap with source.')
            elif i == 0 and output is None:
                qa['silhouette_coverage'][label] = dict(source_fraction=float(mask.mean()))
            visible = layer_buf.depth > scene.depth
            scene.depth[visible] = layer_buf.depth[visible]
            scene.rgb[visible] = layer_buf.rgb[visible]
        tiles.append(scene.rgb.reshape(_TILE, _TILE, 3))
    if backend == 'blender':
        tiles = _workbench(layers, transforms, blender)
    return qa, _sheet(tiles) if backend else None
