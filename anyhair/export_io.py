"""Standalone asset writers and Blender headless export."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from urllib.parse import quote, unquote
import zlib

import numpy as np

from . import _addon_directory, import_addon_core
from .mesh_io import _gltf_document
from .model import CardsResult, CliError, ExitCode, GroomResult, find_blender_executable

ALPHA_MODES = ("OPAQUE", "MASK", "BLEND")
XGEN_SCALE_MODES = ("scene", "raw-cm", "calibrated", "custom")
XGEN_PROFILES = {"guides": "XGEN_GUIDES", "interactive": "XGEN_INTERACTIVE"}
_Z_UP_TO_Y_UP = np.array(((1., 0., 0.), (0., 0., 1.), (0., -1., 0.)))


@contextmanager
def _exporting(path):
    try:
        yield
    except (OSError, ValueError, TypeError, KeyError, OverflowError, struct.error) as exc:
        raise CliError("export_failed", ExitCode.EXPORT, f"Cannot write {path}: {exc}",
                       hint="Check the output path and the reported geometry or material requirements.",
                       details={"path": str(path)}) from exc


def _output_path(path, *suffixes):
    path = Path(path).expanduser().absolute()
    if path.suffix.lower() not in suffixes:
        raise CliError("invalid_export_suffix", ExitCode.USAGE,
                       f"Expected an output filename ending in {', '.join(suffixes)}: {path}")
    return path


def _publish(payloads):
    """Serialize companions on the destination filesystem and publish the primary file last."""
    payloads[-1][0].parent.mkdir(parents=True, exist_ok=True)
    import_addon_core("xgen_export")._publish_outputs(payloads)


def _bytes(path, data):
    return path, lambda stream: stream.write(data)


def _json_value(value):
    if isinstance(value, np.ndarray):
        if value.dtype.names:
            return [{name: row[name] for name in value.dtype.names} for row in value]
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def json_bytes(value):
    return (json.dumps(value, default=_json_value, ensure_ascii=True, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def write_manifest(path, value):
    path = Path(path).expanduser().absolute()
    with _exporting(path):
        _publish([_bytes(path, json_bytes(value))])
    return path


def build_artifact_entry(path, kind, format):
    path = Path(path).absolute()
    with _exporting(path), path.open("rb") as stream:
        digest = hashlib.sha256()
        size = 0
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    return dict(path=str(path), kind=kind, format=format, bytes=size, sha256=digest.hexdigest())


def _finite(values, columns, label, *, dtype="<f4"):
    with np.errstate(over="ignore", invalid="ignore"):
        data = np.ascontiguousarray(values, dtype=dtype)
    if data.ndim != 2 or data.shape[1] != columns or not len(data) or not np.isfinite(data).all():
        raise ValueError(f"{label} requires a nonempty finite array with {columns} columns")
    return data


def _indices(values, columns, count, label):
    data = np.asarray(values)
    if (data.ndim != 2 or data.shape[1] != columns or not len(data) or data.dtype.kind not in "iu"
            or data.min() < 0 or data.max() >= count):
        raise ValueError(f"{label} requires valid vertex indices in rows of {columns}")
    return data


def _units(meters_per_unit):
    units = float(meters_per_unit)
    if not math.isfinite(units) or units <= 0.:
        raise ValueError("Meters per world unit must be finite and positive")
    return units


def _groom_streams(groom):
    offsets = np.asarray(groom.curves["offsets"], dtype=np.int64)
    points = _finite(groom.points["positions_xyz"], 3, "Groom CVs", dtype=np.float64)
    if (offsets.ndim != 1 or len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != len(points)
            or np.any(np.diff(offsets) < 2) or len(points) > np.iinfo(np.int32).max):
        raise ValueError("Invalid groom curve offsets")
    count = len(offsets) - 1
    guides = np.asarray(groom.curves["groom_guide"]).ravel()
    groups = np.asarray(groom.curves["lock_id"]).ravel()
    uv = _finite(groom.curves["root_uv"], 2, "Groom root UVs")
    radius = np.asarray(groom.points["radius"], dtype=np.float64).ravel()
    rgba = _finite(groom.points["source_color_rgba"], 4, "Groom colors")
    if (len(guides) != count or len(groups) != count or len(uv) != count or len(radius) != len(points)
            or len(rgba) != len(points) or guides.dtype.kind not in "biu" or groups.dtype.kind not in "iu"
            or not np.isin(guides, (0, 1)).all() or np.any(groups < 0) or np.any(groups > np.iinfo(np.int32).max)
            or not np.isfinite(radius).all() or np.any(radius < 0.) or np.any(radius[offsets[:-1]] <= 0.)):
        raise ValueError("Groom attributes do not match the native curve or point domains")
    split = int(np.count_nonzero(guides))
    if not split or not guides[:split].all() or np.any(guides[split:]):
        raise ValueError("Authored groom guides must occupy the leading curve range")
    return offsets, points, guides, groups, uv, radius, rgba, split


def export_ue_groom_abc(groom: GroomResult, output_path: Path, *, profile="UE_GROOM_FULL") -> Path:
    """Write the addon's static UE Groom archive from native world-space curves."""
    path = _output_path(output_path, ".abc")
    ue = import_addon_core("ue_groom_export")
    if profile not in (ue.UE_GROOM_FULL, ue.UE_GUIDES_ONLY):
        raise CliError("invalid_export_profile", ExitCode.USAGE, f"Unknown UE Groom profile {profile!r}.")
    with _exporting(path):
        offsets, points, flags, groups, uv, radius, rgba, split = _groom_streams(groom)
        linear, translation, scale = ue._world_to_ue(np.eye(4), _units(groom.meters_per_unit) * 100.)
        xyz = _finite(points @ linear.T + translation, 3, "UE positions")
        with np.errstate(over="ignore", under="ignore"):
            width = np.asarray(radius * 2. * scale, dtype="<f4")
        if not np.isfinite(width).all() or np.any(width[offsets[:-1]] <= 0.):
            raise ValueError("UE strand diameters exceed the supported range")
        ids = np.arange(len(flags), dtype="<i4")
        counts = np.diff(offsets).astype("<i4")
        groups, flags = groups.astype("<i4"), flags.astype("<i4")
        rgb = np.ascontiguousarray(rgba[:, :3], dtype="<f4")

        def strands(first, last):
            rows = slice(first, last)
            span = slice(offsets[first], offsets[last])
            return ue._Strands(counts[rows], xyz[span], groups[rows], ids[rows], flags[rows], uv[rows], width[span], rgb[span])

        guides = strands(0, split)
        render = None
        if profile == ue.UE_GROOM_FULL and split < len(ids):
            render = strands(split, len(ids))
            missing = np.setdiff1d(render.groups, guides.groups)
            if len(missing):
                raise ValueError(f"Render groups lack matching guides: {missing.tolist()}")
        _publish([(path, lambda stream: ue._write_archive(stream, guides, render))])
    return path


def _scalp(groom):
    xyz = _finite(groom.scalp["positions_xyz"], 3, "Scalp positions", dtype=np.float64)
    faces = _indices(groom.scalp["triangle_indices"], 3, len(xyz), "Scalp triangles")
    uv = _finite(groom.scalp["vertex_uv"], 2, "Scalp UVs")
    if len(uv) != len(xyz):
        raise ValueError("Scalp UVs must have one entry per vertex")
    return xyz, faces, uv


def _obj_rows(stream, prefix, values, *, precision="%.9g"):
    np.savetxt(stream, values, fmt=prefix + " " + " ".join([precision] * values.shape[1]))


def _scalp_obj(stream, xyz, faces, uv):
    text = io.TextIOWrapper(stream, encoding="utf-8", newline="\n")
    try:
        text.write("o AnyHairScalp\n")
        _obj_rows(text, "v", xyz, precision="%.17g")
        _obj_rows(text, "vt", uv)
        for face in faces + 1:
            text.write("f " + " ".join(f"{i}/{i}" for i in face) + "\n")
        text.flush()
    finally:
        text.detach()


def export_scalp_obj(groom: GroomResult, output_path: Path) -> Path:
    path = _output_path(output_path, ".obj")
    with _exporting(path):
        xyz, faces, uv = _scalp(groom)
        _publish([(path, lambda stream: _scalp_obj(stream, xyz, faces, uv))])
    return path


def xgen_paths(output_dir, stem):
    if not stem or stem in {".", ".."} or Path(stem).name != stem:
        raise CliError("invalid_export_stem", ExitCode.USAGE, "XGen stem must be a single filename component.")
    directory = Path(output_dir).expanduser().absolute()
    return directory / f"{stem}.abc", directory / f"{stem}_scalp.obj", directory / f"{stem}_maya_xgen.py"


def validate_xgen_scale(mode, cm):
    if mode not in XGEN_SCALE_MODES:
        raise CliError("invalid_export_scale", ExitCode.USAGE, f"Unknown XGen scale mode {mode!r}.")
    if mode == "custom":
        if type(cm) not in (float, int) or not 0. < cm < math.inf:
            raise CliError("invalid_export_scale", ExitCode.USAGE,
                           "Custom XGen scale requires a positive finite xgen_scale_cm (--xgen-scale-cm).")
    elif cm is not None:
        raise CliError("invalid_export_scale", ExitCode.USAGE, "Use --xgen-scale-mode custom with --xgen-scale-cm.")


def export_xgen_bundle(groom: GroomResult, output_dir: Path, *, stem="groom", profile="XGEN_GUIDES",
                       xgen_scale_mode="scene", xgen_scale_cm=None, max_curves=None, guide_cv_count=None) -> list[Path]:
    """Export the three-file Maya bundle using the add-on's Classic limits unless overridden."""
    abc, obj, loader = xgen_paths(output_dir, stem)
    xgen = import_addon_core("xgen_export")
    if profile not in (xgen.XGEN_GUIDES, xgen.XGEN_INTERACTIVE):
        raise CliError("invalid_export_profile", ExitCode.USAGE, f"Unknown XGen profile {profile!r}.")
    validate_xgen_scale(xgen_scale_mode, xgen_scale_cm)
    with _exporting(abc):
        modes = {"scene": xgen.XGEN_SCALE_SCENE, "raw-cm": xgen.XGEN_SCALE_RAW_CM,
                 "calibrated": xgen.XGEN_SCALE_CALIBRATED, "custom": xgen.XGEN_SCALE_CUSTOM}
        cm = xgen.resolve_xgen_scale_cm(
            modes[xgen_scale_mode], meters_per_world_unit=groom.meters_per_unit,
            mm_world=groom.stats.get("world_units_per_mm", groom.stats.get("groom_mm_world")),
            custom_scale_cm=xgen_scale_cm,
        )
        offsets, points, flags, groups, uv, radius, rgba, split = _groom_streams(groom)
        first, last = (0, split) if profile == xgen.XGEN_GUIDES else (split, len(flags))
        if first == last:
            raise ValueError("The requested XGen profile has no curves")
        counts = np.diff(offsets[first:last + 1])
        span = slice(offsets[first], offsets[last])
        degree = 3 if np.all(counts >= 4) else 1
        xyz, faces, scalp_uv = _scalp(groom)
        xyz = xgen.blender_to_maya_cm(xyz, cm)
        columns = {}
        if profile == xgen.XGEN_GUIDES:
            columns = {key: np.asarray(groom.curves[key])[first:last] for key in xgen.xgen_guides.COLUMNS
                       if key in groom.curves}
        curves = xgen._validate_curves(xgen.XGenCurveData(
            xgen.blender_to_maya_cm(points[span], cm), counts, radius[span] * (2. * cm),
            uv[first:last], np.arange(first, last, dtype="<i4"), groups[first:last],
            rgba[span, :3], degree=degree, semantics=columns))
        if profile == xgen.XGEN_GUIDES:
            tri = xyz[faces]
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
            scalp = xgen.XGenScalpData(xyz, faces, scalp_uv, np.repeat(normals, 3, axis=0), faces.ravel())
            cap = xgen.DEFAULT_GUIDE_CAP if max_curves is None else max_curves
            limit = xgen.DEFAULT_GUIDE_CV_COUNT if guide_cv_count is None else guide_cv_count
            detail = limit and 0 < cap < split and "scalp_gather_end" in columns
            render = xgen._world_points(points[offsets[split]:], np.eye(4), cm) if detail else None
            curves = xgen._limit_curves(curves, profile, cap, limit, scalp, render_groups=groups[split:],
                                        render_points=render, render_offsets=offsets[split:] - offsets[split])
        group = "AnyHair_XGen_" + (re.sub(r"[^A-Za-z0-9_]+", "_", abc.stem).strip("_") or "Groom")
        script = xgen._maya_loader_script(abc, profile=profile, scalp_path=obj, scalp_format="obj",
                                          group_name=group, curve_count=len(curves.n_vertices),
                                          layout=curves.layout, export_dir_hint=None)

        def write_curves(stream):
            xgen._write_archive(stream, curves, None, profile, group + "_curves")

        _publish([(obj, lambda stream: _scalp_obj(stream, xyz, faces, scalp_uv)),
                  _bytes(loader, script.encode("utf-8")), (abc, write_curves)])
    return [abc, obj, loader]


def encode_png(pixels: np.ndarray) -> bytes:
    """Encode top-first uint8 grayscale, RGB or RGBA pixels as PNG."""
    pixels = np.asarray(pixels)
    if pixels.ndim == 2:
        pixels = pixels[..., None]
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] not in (1, 3, 4):
        raise ValueError("PNG encoding needs an 8-bit grayscale, RGB or RGBA image")
    height, width, channels = pixels.shape
    if not 0 < width < 2**31 or not 0 < height < 2**31:
        raise ValueError("PNG dimensions must be in [1, 2^31)")

    def chunk(kind, data):
        crc = zlib.crc32(data, zlib.crc32(kind))
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    compressor = zlib.compressobj()
    blocks = [compressor.compress(b"\0" + row.tobytes()) for row in pixels]
    blocks.append(compressor.flush())
    header = struct.pack(">IIBBBBB", width, height, 8, {1: 0, 3: 2, 4: 6}[channels], 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", b"".join(blocks)) + chunk(b"IEND", b"")


def _atlas_pngs(cards):
    bridge = import_addon_core("native_bridge")
    groups = {
        "albedo": (bridge.AH_CARD_RGBA8_BASE_ALPHA_SRGB, bridge.AH_CARD_V2_ALBEDO_ALPHA_SRGB),
        "normal": (bridge.AH_CARD_RGBA8_TANGENT_NORMAL_LINEAR, bridge.AH_CARD_V2_NORMAL_FLOW_LINEAR),
        "data": (bridge.AH_CARD_RGBA8_DATA_ID_ROOT_DEPTH_AO_LINEAR, bridge.AH_CARD_V2_ATTR_ID_DEPTH_LINEAR),
    }
    out = {}
    for name, semantics in groups.items():
        present = [cards.atlas_planes[key] for key in semantics if key in cards.atlas_planes]
        if len(present) > 1:
            raise ValueError(f"Duplicate atlas semantics for {name}")
        if not present:
            continue
        plane = present[0]
        pixels = np.asarray(plane["pixels"])
        row_order = plane.get("row_order", 0)
        if (row_order not in (0, 1) or pixels.ndim != 3 or pixels.shape[-1] != 4
                or pixels.shape[:2] != (plane.get("height", pixels.shape[0]), plane.get("width", pixels.shape[1]))):
            raise ValueError(f"Invalid RGBA atlas plane {name}")
        out[name] = encode_png(pixels[::-1] if row_order == 0 else pixels)
    return out


def atlas_path(path, plane):
    return path.with_name(f"{path.stem}_atlas_{plane}.png")


def motion_path(path):
    return path.with_name(f"{path.stem}_motion_rig.json")


def _motion_summary(rig):
    result = {f"{table[:-1]}_count": len(rig[table]) for table in ("guides", "points", "rows")}
    result["group_count"] = int(rig["group_count"])
    return result


def _motion_payload(cards, path):
    if cards.motion_rig is None:
        raise CliError("motion_rig_unavailable", ExitCode.EXPORT, "The cards solve returned no motion rig.",
                       hint="Use a cards v2 solve that provides motion data or omit --export-motion-rig.")
    return _bytes(motion_path(path), json_bytes({"schema": "anyhair.cards_motion.v1", **cards.motion_rig}))


def validate_alpha(alpha_mode, alpha_cutoff):
    if not isinstance(alpha_mode, str) or alpha_mode.upper() not in ALPHA_MODES:
        raise CliError("invalid_alpha_mode", ExitCode.USAGE, "Alpha mode must be OPAQUE, MASK or BLEND.")
    if (isinstance(alpha_cutoff, bool) or not isinstance(alpha_cutoff, (float, int))
            or not 0. <= alpha_cutoff <= 1.):
        raise CliError("invalid_alpha_cutoff", ExitCode.USAGE, "Alpha cutoff must be a number in [0, 1].")
    return alpha_mode.upper(), float(alpha_cutoff)


def _card_arrays(cards):
    xyz = _finite(cards.vertices, 3, "Card vertices", dtype=np.float64)
    normals = _finite(cards.normals, 3, "Card normals")
    rgba = _finite(cards.colors, 4, "Card colors")
    triangles = _indices(cards.indices, 3, len(xyz), "Card triangles")
    lengths = np.linalg.norm(normals.astype(np.float64), axis=1)
    if len(normals) != len(xyz) or len(rgba) != len(xyz) or np.any(lengths <= 0.):
        raise ValueError("Every card vertex needs a nonzero normal and a color")
    return xyz, (normals / lengths[:, None]).astype("<f4"), rgba, triangles


def _corner_uvs(cards, faces, corner_values):
    if corner_values is not None:
        uv = _finite(corner_values, 2, "Face-corner UVs")
        if len(uv) != faces.size:
            raise ValueError("The face-corner UV domain must match the index stream")
        return uv
    if cards.uvs is not None:
        uv = _finite(cards.uvs, 2, "Vertex UVs")
        if len(uv) != len(cards.vertices):
            raise ValueError("The vertex UV domain must match the vertex table")
        return uv[faces.ravel()]
    return None


def _split_uv_seams(triangles, uv):
    # Key the canonical atlas UVs on a 1e-7 grid and keep one authored UV per key.
    snapped = np.rint(uv.astype(np.float64) * 1e7)
    if np.any(np.abs(snapped) >= float(2**63)):
        raise ValueError("Card UVs exceed the supported quantization range")
    flat = triangles.ravel()
    key = np.column_stack((flat.astype(np.int64), snapped.astype(np.int64)))
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return flat[first], uv[first], inverse.ravel()


class _GltfBuffer:
    def __init__(self, document):
        self.doc = document
        self.blob = bytearray()

    def view(self, data, *, target=None):
        self.blob.extend(b"\0" * (-len(self.blob) % 4))
        view = dict(buffer=0, byteOffset=len(self.blob), byteLength=len(data))
        if target is not None:
            view["target"] = target
        self.blob.extend(data)
        self.doc["bufferViews"].append(view)
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, data, *, component=5126, position=False):
        width = data.shape[1] if data.ndim == 2 else 1
        target = 34963 if width == 1 else 34962
        accessor = dict(bufferView=self.view(data.tobytes(), target=target), componentType=component,
                        count=len(data), type="SCALAR" if width == 1 else f"VEC{width}")
        if position:
            accessor.update(min=data.min(axis=0).tolist(), max=data.max(axis=0).tolist())
        self.doc["accessors"].append(accessor)
        return len(self.doc["accessors"]) - 1


def _card_extras(cards):
    names = ("abi_version", "solver", "style_mode", "material_mode", "card_count", "vertex_count", "triangle_count",
             "source_triangle_count", "triangle_budget", "tile_count", "meters_per_world_unit")
    stats = {name: cards.stats[name] for name in names if name in cards.stats}
    result = dict(stats=stats, card_count=len(cards.card_ranges), triangle_count=len(cards.indices))
    if cards.motion_rig is not None:
        result["motion_rig"] = _motion_summary(cards.motion_rig)
    return result


def _image_entries(doc, buffer, path, images, embedded):
    payloads, slots = [], {}
    if images:
        doc.update(textures=[], images=[], samplers=[dict(wrapS=33071, wrapT=33071, magFilter=9729, minFilter=9987)])
    for name, png in images.items():
        dest = atlas_path(path, name)
        image = {"name": f"AnyHairAtlas_{name}"}
        if embedded:
            image.update(mimeType="image/png", bufferView=buffer.view(png))
        else:
            image["uri"] = quote(dest.name)
            payloads.append(_bytes(dest, png))
        slots[name] = len(doc["textures"])
        doc["textures"].append(dict(source=len(doc["images"]), sampler=0))
        doc["images"].append(image)
    return payloads, slots


def _glb_payload(path, doc, blob):
    data = json_bytes(doc).rstrip(b"\n")
    data += b" " * (-len(data) % 4)
    padding = b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(data) + 8 + len(blob) + len(padding)
    if total >= 2**32:
        raise ValueError("GLB exceeds the 32-bit file length limit")

    def write(stream):
        stream.write(struct.pack("<4sII", b"glTF", 2, total))
        stream.write(struct.pack("<I4s", len(data), b"JSON"))
        stream.write(data)
        stream.write(struct.pack("<I4s", len(blob) + len(padding), b"BIN\0"))
        stream.write(blob)
        stream.write(padding)

    return path, write


def export_cards_glb(cards: CardsResult, output_path: Path, *, alpha_mode="MASK", alpha_cutoff=0.5,
                     export_atlas_pngs=False, export_motion_rig=False) -> list[Path]:
    """Write glTF in meters with a Y-up mesh and top-origin texture coordinates."""
    path = _output_path(output_path, ".glb", ".gltf")
    mode, cutoff = validate_alpha(alpha_mode, alpha_cutoff)
    embedded = path.suffix.lower() == ".glb"
    with _exporting(path):
        xyz, normals, rgba, triangles = _card_arrays(cards)
        vertex_ids, flat = np.arange(len(xyz)), triangles.ravel()
        uv = _corner_uvs(cards, triangles, cards.index_uv)
        if cards.index_uv is not None:
            vertex_ids, uv, flat = _split_uv_seams(triangles, uv)
        elif uv is not None:
            uv = np.asarray(cards.uvs, dtype="<f4")
        units = _units(cards.stats.get("meters_per_world_unit", 1.))
        # glTF accessors are float32. Carry a distant origin on the node so
        # individual vertices and UV seams survive the conversion.
        anchor = xyz.min(axis=0) * .5 + xyz.max(axis=0) * .5
        if np.max(np.abs(anchor)) <= 16.:
            anchor[:] = 0.
        pos = _finite(((xyz[vertex_ids] - anchor) @ _Z_UP_TO_Y_UP.T) * units, 3, "glTF positions")
        norm = np.ascontiguousarray(normals[vertex_ids] @ _Z_UP_TO_Y_UP.T, dtype="<f4")
        color = np.clip(rgba[vertex_ids], 0., 1.).astype("<f4")
        doc = dict(asset=dict(version="2.0", generator="AnyHair", extras={"anyhair": _card_extras(cards)}),
                   scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0, name="AnyHair Cards")],
                   meshes=[], bufferViews=[], accessors=[])
        if anchor.any():
            doc["nodes"][0]["translation"] = ((anchor @ _Z_UP_TO_Y_UP.T) * units).tolist()
        buffer = _GltfBuffer(doc)
        attrs = dict(POSITION=buffer.accessor(pos, position=True), NORMAL=buffer.accessor(norm),
                     COLOR_0=buffer.accessor(color))
        if uv is not None:
            top_uv = uv.copy()
            top_uv[:, 1] = 1. - top_uv[:, 1]
            attrs["TEXCOORD_0"] = buffer.accessor(top_uv)
        # glTF reserves each integer component type's largest index.
        index_dtype = "<u2" if int(flat.max()) < 65535 else "<u4"
        indices = buffer.accessor(flat.astype(index_dtype), component=5123 if index_dtype == "<u2" else 5125)
        pngs = _atlas_pngs(cards)
        if uv is None and ("albedo" in pngs or "normal" in pngs):
            raise ValueError("Textured cards require UVs")
        linked = {key: pngs[key] for key in ("albedo", "normal") if key in pngs}
        payloads, slots = _image_entries(doc, buffer, path, linked, embedded)
        if export_atlas_pngs:
            payloads.extend(_bytes(atlas_path(path, key), data) for key, data in pngs.items()
                            if embedded or key not in linked)
        pbr = dict(metallicFactor=0., roughnessFactor=.42)
        material = dict(name="AnyHair Cards", doubleSided=True, pbrMetallicRoughness=pbr, alphaMode=mode)
        if mode == "MASK":
            material["alphaCutoff"] = cutoff
        if "albedo" in slots:
            pbr["baseColorTexture"] = dict(index=slots["albedo"])
        if "normal" in slots:
            material["normalTexture"] = dict(index=slots["normal"])
        doc["materials"] = [material]
        doc["meshes"] = [dict(primitives=[dict(attributes=attrs, indices=indices, material=0, mode=4)])]
        doc["buffers"] = [dict(byteLength=len(buffer.blob))]
        if export_motion_rig:
            payloads.append(_motion_payload(cards, path))
        if embedded:
            payloads.append(_glb_payload(path, doc, buffer.blob))
        else:
            binary = path.with_suffix(".bin")
            doc["buffers"][0]["uri"] = quote(binary.name)
            payloads.extend((_bytes(binary, buffer.blob), _bytes(path, json_bytes(doc))))
        _publish(payloads)
    return [path] + [dest for dest, _ in payloads[:-1]]


def _obj_faces(cards, triangles):
    tri_uv = _corner_uvs(cards, triangles, cards.index_uv)
    if cards.quads is None or not len(cards.quads):
        yield triangles, tri_uv
        return
    quads = _indices(cards.quads, 4, len(cards.vertices), "Card quads")
    quad_uv = _corner_uvs(cards, quads, cards.quad_index_uv)
    if len(triangles) == 2 * len(quads):
        yield quads, quad_uv
        return
    # The quad bodies come first within each card's triangulated range.
    names = ("first_quad_index", "quad_index_count", "first_index", "index_count")
    if not set(names).issubset(cards.card_ranges.dtype.names or ()):
        raise ValueError("Mixed quad and triangle cards require native face ranges")
    q_end = t_end = 0
    for card in cards.card_ranges:
        q, qn, t, tn = (int(card[key]) for key in names)
        body = 6 * (qn // 4)
        if (q != q_end or t != t_end or qn < 0 or tn < 0 or qn % 4 or tn % 3 or body > tn
                or q + qn > quads.size or t + tn > triangles.size):
            raise ValueError("Invalid mixed card face ranges")
        q_end, t_end = q + qn, t + tn
        if qn:
            yield quads[q // 4:q_end // 4], None if quad_uv is None else quad_uv[q:q_end]
        tail = t + body
        if tail != t_end:
            yield triangles[tail // 3:t_end // 3], None if tri_uv is None else tri_uv[tail:t_end]
    if q_end != quads.size or t_end != triangles.size:
        raise ValueError("Card ranges do not cover both face streams")


def _obj_ref(path):
    if any(char in path.name for char in ('\r', '\n', '"', '#')):
        raise ValueError(f"Invalid OBJ companion filename {path.name!r}")
    return f'"{path.name}"' if any(c.isspace() for c in path.name) else path.name


def export_cards_obj(cards: CardsResult, output_path: Path, *, export_atlas_pngs=True,
                     export_motion_rig=False) -> list[Path]:
    """Write canonical world-space cards with quad loops and bottom-origin UVs."""
    path = _output_path(output_path, ".obj")
    with _exporting(path):
        xyz, normals, rgba, triangles = _card_arrays(cards)
        groups = list(_obj_faces(cards, triangles))
        material = path.with_suffix(".mtl")
        color = np.clip(rgba[:, :3], 0., 1.)
        srgb = np.where(color <= .0031308, 12.92 * color, 1.055 * color ** (1. / 2.4) - .055)
        rows = np.column_stack((xyz, srgb))
        images = _atlas_pngs(cards) if export_atlas_pngs else {}
        if ("albedo" in images or "normal" in images) and any(uv is None for _, uv in groups):
            raise ValueError("Textured OBJ cards require UVs on every exported face")
        payloads = [_bytes(atlas_path(path, key), data) for key, data in images.items()]
        mtl = "newmtl AnyHairCards\nKd 1 1 1\nd 1\nillum 2\n"
        if "albedo" in images:
            name = _obj_ref(atlas_path(path, "albedo"))
            mtl += f"map_Kd {name}\nmap_d {name}\n"
        if "normal" in images:
            mtl += f"map_Bump {_obj_ref(atlas_path(path, 'normal'))}\n"
        payloads.append(_bytes(material, mtl.encode("utf-8")))
        if export_motion_rig:
            payloads.append(_motion_payload(cards, path))

        def write_obj(stream):
            text = io.TextIOWrapper(stream, encoding="utf-8", newline="\n")
            try:
                text.write(f"mtllib {_obj_ref(material)}\no AnyHairCards\nusemtl AnyHairCards\ns 1\n")
                _obj_rows(text, "v", rows, precision="%.17g")
                _obj_rows(text, "vn", normals)
                vt = 1
                for faces, uv in groups:
                    if uv is not None:
                        _obj_rows(text, "vt", uv)
                    for face in faces + 1:
                        if uv is None:
                            corners = (f"{v}//{v}" for v in face)
                        else:
                            corners = (f"{v}/{vt + i}/{v}" for i, v in enumerate(face))
                        text.write("f " + " ".join(corners) + "\n")
                        if uv is not None:
                            vt += len(face)
                text.flush()
            finally:
                text.detach()

        payloads.append((path, write_obj))
        _publish(payloads)
    return [path] + [dest for dest, _ in payloads[:-1]]


def require_blender(blender=None):
    executable = find_blender_executable(blender)
    if executable is None:
        raise CliError("blender_not_found", ExitCode.BACKEND_UNAVAILABLE, "Cannot find Blender for export.",
                       hint="Install Blender or set --blender or ANYHAIR_BLENDER to the executable path.")
    return executable


_BLEND_CURVE_FIELDS = ("guide_curve_index", "parent_lock_id", "parent_u", "root_triangle", "root_barycentric",
                       "scalp_gather_end", "volume_layer", "updo_region", "braid_bundle", "flyaway_key")
_BLEND_POINT_FIELDS = ("xpbd_bind_u", "parent_point_u", "volume_depth", "inner_ao", "ombre_factor")


def _blender_groom(payload):
    import bpy

    bridge = import_addon_core("native_bridge")
    with np.load(payload, allow_pickle=False) as data:
        facial = bool(data["facial"].item())
        mesh = bpy.data.meshes.new("AnyHair Scalp")
        mesh["any_hair_owned"] = True
        mesh.from_pydata(data["scalp_xyz"], [], data["scalp_faces"])
        mesh.update()
        verts = bridge._read(mesh.loops, "vertex_index", 1, np.int32).ravel()
        mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", data["scalp_uv"][verts].ravel())
        surface = bpy.data.objects.new(mesh.name, mesh)
        bpy.context.collection.objects.link(surface)
        surface["is_groom_scalp"] = True
        surface["groom_mm_world"] = float(data["mm_world"].item())
        surface.location = data["origin"].tolist()
        surface.add_rest_position_attribute = True
        surface.hide_render = surface.hide_viewport = True
        offsets = data["offsets"]
        split = int(data["split"].item())
        bpy.context.scene.unit_settings.scale_length = float(data["meters_per_unit"].item())
        for first, last, is_guide in ((0, split, True), (split, len(offsets) - 1, False)):
            if first == last:
                continue
            name = "AnyHair Guides" if is_guide else "AnyHair Groom"
            hair = bpy.data.hair_curves.new(name)
            obj = bpy.data.objects.new(name, hair)
            bpy.context.collection.objects.link(obj)
            obj.parent = surface
            obj["any_hair_groom_mm_world"] = surface["groom_mm_world"]
            hair["any_hair_owned"] = True
            if facial:
                obj["any_hair_groom_mode"] = "FACIAL"
                obj["detected_up_axis"] = str(data["up"].item())
            hair.surface, hair.surface_uv_map = surface, "UVMap"
            rows = slice(first, last)
            counts = np.diff(offsets[first:last + 1])
            hair.add_curves(counts.tolist())
            if np.any(counts < 4):
                raise ValueError("A cubic Blender groom requires at least four controls per curve")
            hair.set_types(type="NURBS")
            bridge._attribute(hair, "nurbs_order", "CURVE", "INT8", np.full(len(counts), 4, np.int32))
            bridge._attribute(hair, "knots_mode", "CURVE", "INT8", np.ones(len(counts), np.int32))
            span = slice(offsets[first], offsets[last])
            hair.position_data.foreach_set("vector", data["positions"][span].astype(np.float32).ravel())
            bridge._attribute(hair, "radius", "POINT", "FLOAT", data["radius"][span])
            bridge._attribute(hair, "source_color", "POINT", "FLOAT_COLOR", data["rgba"][span])
            bridge._attribute(hair, "lock_id", "CURVE", "INT", data["groups"][rows])
            bridge._attribute(hair, "groom_id", "CURVE", "INT", np.arange(first, last, dtype=np.int32))
            bridge._attribute(hair, "groom_guide", "CURVE", "INT", data["guide_flags"][rows])
            for field in _BLEND_CURVE_FIELDS:
                values = data[field][rows]
                kind = "FLOAT" if values.dtype.kind == "f" else "INT"
                attr, kind, _ = bridge._CURVE_FORMAT.get(field, (field, kind, 1))
                bridge._attribute(hair, attr, "CURVE", kind, values)
            for field in _BLEND_POINT_FIELDS:
                bridge._attribute(hair, field, "POINT", "FLOAT", data[field][span])
            for attr in ("surface_uv_coordinate", "groom_root_uv"):
                bridge._attribute(hair, attr, "CURVE", "FLOAT2", data["uv"][rows])
            if is_guide:
                bridge._attribute(hair, "groom_width", "POINT", "FLOAT", data["radius"][span] * 2.)
                obj["any_hair_guides"] = True
                obj.hide_render = obj.hide_viewport = True
                guide = obj
            else:
                obj["any_hair_generated"] = True
                obj["any_hair_guide_object"] = guide
                obj["detected_front_axis"] = str(data["front"].item())
                obj["export_geometry_mode"] = "evaluated_nurbs"
                colors = data["rgba"][span, :3]
                obj["source_color_reference"] = np.median(colors[::max(1, len(colors) // 4096)], axis=0).tolist()
                obj["scale_to_canon"] = float(data["scale"].item())
                obj["groom_head_center"] = data["head_center"].tolist()
                if not facial:
                    obj["groom_head_radius"] = float(data["radius_world"].item())
                    obj["any_hair_cranial_center"] = data["cranial_center"].tolist()
                    if "updo_mount" in data:
                        obj["any_hair_updo_mount"] = data["updo_mount"].tolist()
                bpy.context.view_layer.objects.active = obj
                obj.select_set(True)


def _write_blender_scene(payload: Path, destination: Path, kind: str):
    """Run in Blender with a NumPy groom interchange or glTF cards interchange."""
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if kind == "cards":
        if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=str(payload)):
            raise ValueError("Blender could not import the card interchange")
        if destination.suffix.lower() == ".blend":
            for obj in bpy.context.scene.objects:
                if obj.type == "MESH":
                    obj["any_hair_cards"] = True
                    obj["any_hair_owned"] = obj.data["any_hair_owned"] = True
    else:
        _blender_groom(payload)
    if destination.suffix.lower() == ".blend":
        bpy.ops.file.pack_all()
        status = bpy.ops.wm.save_as_mainfile(filepath=str(destination))
    else:
        status = bpy.ops.export_scene.gltf(filepath=str(destination), export_yup=True,
                                           export_format="GLTF_SEPARATE" if destination.suffix.lower() == ".gltf" else "GLB",
                                           export_texcoords=True, export_normals=True, export_tangents=True,
                                           export_vertex_color="ACTIVE")
    if "FINISHED" not in status:
        raise ValueError(f"Blender failed to export {destination.name}")


def _copy_output(src, dst):
    def write(stream):
        with src.open("rb") as source:
            shutil.copyfileobj(source, stream)
    return dst, write


def _blender_gltf_payloads(output, path, cards, mode, cutoff):
    """Restore CLI metadata and give Blender sidecars the planned file names."""
    doc, blob = _gltf_document(output)
    doc["asset"].setdefault("extras", {})["anyhair"] = _card_extras(cards)
    material, = doc["materials"]
    material["alphaMode"] = mode
    if mode == "MASK":
        material["alphaCutoff"] = cutoff
    else:
        material.pop("alphaCutoff", None)
    material["doubleSided"] = True
    if path.suffix.lower() == ".glb":
        return [_glb_payload(path, doc, blob)]

    def resource(spec, destination):
        name = unquote(spec["uri"])
        if not name or Path(name).name != name:
            raise ValueError("Expected a local Blender glTF companion filename")
        source = output.with_name(name)
        spec["uri"] = quote(destination.name)
        return _copy_output(source, destination)

    buffer, = doc["buffers"]
    payloads = [resource(buffer, path.with_suffix(".bin"))]
    textures = doc.get("textures", ())
    images = doc.get("images", ())
    base = material["pbrMetallicRoughness"].get("baseColorTexture")
    normal = material.get("normalTexture")
    source_names = {textures[info["index"]]["source"]: name
                    for name, info in (("albedo", base), ("normal", normal)) if info is not None}
    for index, image in enumerate(images):
        if not image["uri"].lower().endswith(".png") or index not in source_names:
            raise ValueError("Expected PNG card atlas textures in Blender's glTF output")
        payloads.append(resource(image, atlas_path(path, source_names[index])))
    return payloads + [_bytes(path, json_bytes(doc))]


def _export_via_blender(result, path, blender, timeout, *, alpha_mode="MASK", alpha_cutoff=0.5,
                        export_atlas_pngs=False, export_motion_rig=False):
    executable = require_blender(blender)
    addon = _addon_directory()
    expression = ("import sys; from pathlib import Path; i, o, kind, package = sys.argv[sys.argv.index('--') + 1:]; "
                  "sys.path.insert(0, package); from anyhair.export_io import _write_blender_scene; "
                  "_write_blender_scene(Path(i), Path(o), kind)")
    with _exporting(path), tempfile.TemporaryDirectory(prefix="anyhair-blender-export-") as temp:
        scratch = Path(temp)
        sidecars = []
        if isinstance(result, CardsResult):
            kind, payload = "cards", scratch / "cards.glb"
            files = export_cards_glb(result, payload, alpha_mode=alpha_mode, alpha_cutoff=alpha_cutoff,
                                     export_atlas_pngs=export_atlas_pngs, export_motion_rig=export_motion_rig)
            sidecars = [_copy_output(file, path.with_name(path.stem + file.name[len(payload.stem):])) for file in files[1:]]
        else:
            kind, payload = "groom", scratch / "groom.npz"
            offsets, points, flags, groups, uv, radius, rgba, split = _groom_streams(result)
            xyz, faces, scalp_uv = _scalp(result)
            bridge = import_addon_core("native_bridge")
            facial = result.stats.get("solver_mode") == "facial"
            origin = np.asarray(result.frame["origin_world"], dtype=np.float32).astype(np.float64)
            binding = {key: result.curves[key] for key in _BLEND_CURVE_FIELDS}
            binding.update({key: result.points[key] for key in _BLEND_POINT_FIELDS})
            if not facial:
                binding.update(radius_world=result.stats["skull_radius_world"],
                               cranial_center=result.stats["cranial_center_world"] - origin)
                if "updo_mount_world" in result.stats:
                    binding["updo_mount"] = result.stats["updo_mount_world"] - origin
            np.savez(payload, **binding, facial=facial, origin=origin,
                     scale=result.frame["world_units_per_canonical_unit"], head_center=result.frame["origin_world"] - origin,
                     front=bridge.FACIAL_AXES[result.frame["front_axis"]], up=result.frame.get("up_axis_name", "POS_Z"),
                     mm_world=result.stats["world_units_per_mm" if facial else "groom_mm_world"],
                     positions=points - origin, offsets=offsets, guide_flags=flags.astype(np.int32),
                     groups=groups.astype(np.int32), uv=uv, radius=radius.astype(np.float32), rgba=rgba, split=split,
                     scalp_xyz=xyz - origin, scalp_faces=faces, scalp_uv=scalp_uv, meters_per_unit=_units(result.meters_per_unit))
        output = scratch / "output"
        output.mkdir()
        dest = output / path.name
        command = [str(executable), "--background", "--factory-startup", "--disable-autoexec",
                   "--python-exit-code", "1", "--python-expr", expression, "--", str(payload), str(dest), kind,
                   str(Path(__file__).resolve().parents[1])]
        try:
            process = subprocess.run(command, capture_output=True, check=False, timeout=timeout,
                                     env={**os.environ, "ANYHAIR_ADDON_DIR": str(addon), "PYTHONDONTWRITEBYTECODE": "1"})
        except OSError as exc:
            raise CliError("blender_launch_failed", ExitCode.BACKEND_UNAVAILABLE, f"Cannot start Blender: {exc}",
                           hint="Check the Blender executable and its permissions.") from exc
        except subprocess.TimeoutExpired as exc:
            raise CliError("blender_export_timeout", ExitCode.EXPORT, f"Blender exceeded the {timeout}s export timeout.") from exc
        if process.returncode or not dest.is_file():
            logs = (process.stdout + b"\n" + process.stderr).decode("utf-8", "replace")
            raise CliError("blender_export_failed", ExitCode.EXPORT, f"Blender could not write {path.name}.",
                           details={"returncode": process.returncode, "blender_output": logs[-4000:]})
        if path.suffix.lower() == ".blend":
            primary = [_copy_output(dest, path)]
        else:
            mode, cutoff = validate_alpha(alpha_mode, alpha_cutoff)
            primary = _blender_gltf_payloads(dest, path, result, mode, cutoff)
        planned = {file for file, _ in primary}
        payloads = [item for item in sidecars if item[0] not in planned] + primary
        _publish(payloads)
    return [path] + [file for file, _ in payloads[:-1]]


def export_blend_via_blender(result: GroomResult | CardsResult, output_path: Path, *, blender=None, timeout=120,
                             **options) -> list[Path]:
    return _export_via_blender(result, _output_path(output_path, ".blend"), blender, timeout, **options)


def export_cards_gltf_via_blender(cards: CardsResult, output_path: Path, *, blender=None, timeout=120,
                                  **options) -> list[Path]:
    return _export_via_blender(cards, _output_path(output_path, ".glb", ".gltf"), blender, timeout, **options)
