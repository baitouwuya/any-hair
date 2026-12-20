"""Standalone mesh readers, Blender interchange, and geometry diagnostics."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile
from urllib.parse import unquote, unquote_to_bytes, urlsplit
import zlib

import numpy as np

from . import _addon_directory, import_addon_core
from .model import CliError, ExitCode, MaterialData, MeshData, TextureData, _srgb_to_linear, find_blender_executable


_STANDALONE = {"glb", "gltf", "obj", "ply"}
_BLENDER_ONLY = {"blend", "fbx"}
_Y_UP_TO_Z_UP = np.array(((1., 0., 0.), (0., 0., -1.), (0., 1., 0.)))
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_COMPRESSED_GLTF = {"KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression"}


def _input_error(code: str, message: str, *, hint=None, details=None) -> CliError:
    return CliError(code, ExitCode.INPUT, message, hint=hint, details=details)


def _needs_blender(code: str, message: str, *, details=None) -> CliError:
    return CliError(code, ExitCode.BACKEND_UNAVAILABLE, message,
                    hint="Use --backend blender with Blender installed, or supply an uncompressed mesh.", details=details)


def _source_axis(kind: str, up_axis: str) -> str:
    if up_axis == "auto":
        return "y" if kind in {"glb", "gltf"} else "z"
    if up_axis not in {"y", "z"}:
        raise CliError("invalid_up_axis", ExitCode.USAGE, "up_axis must be auto, y or z.",
                       hint="Use --up-axis y for a source whose vertical axis is +Y.")
    return up_axis


def _scale(value, default=1.0) -> float:
    try:
        scale = float(default if value is None else value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise CliError("invalid_unit_scale", ExitCode.USAGE, "Meters per mesh unit must be positive and finite.") from exc
    if not math.isfinite(scale) or scale <= 0:
        raise CliError("invalid_unit_scale", ExitCode.USAGE, "Meters per mesh unit must be positive and finite.")
    return scale


def _transform(positions: np.ndarray, triangles: np.ndarray, world: np.ndarray):
    """Bake one affine transform and keep triangle corner attributes in the same order."""
    if not np.isfinite(world).all():
        raise ValueError("Mesh node transform must be finite")
    basis = world[:3, :3]
    parity, _ = np.linalg.slogdet(basis)
    if parity == 0:
        raise ValueError("Mesh node transform must be nonsingular")
    return _transform_positions(positions, world), triangles[:, ::-1] if parity < 0 else triangles


def _transform_positions(positions: np.ndarray, world: np.ndarray) -> np.ndarray:
    # Keep authored world offsets and transformed local detail until native marshalling.
    xyz = np.empty((len(positions), 3), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, len(positions), 131072):
            block = slice(start, start + 131072)
            xyz[block] = positions[block] @ world[:3, :3].T + world[:3, 3]
    if not np.isfinite(xyz).all():
        raise ValueError("Transformed positions must be finite")
    return xyz


@dataclass
class _Part:
    positions: np.ndarray
    indices: np.ndarray
    slots: np.ndarray | None = None
    uvs: np.ndarray | None = None
    normal_uvs: np.ndarray | None = None
    colors: np.ndarray | None = None


def _combine(parts: list[_Part], *, materials, textures, warnings, kind, axis, units, path) -> MeshData:
    if not parts:
        raise _input_error("no_mesh", f"No triangle mesh was found in {path.name!r}.",
                           hint="Select or export a scene containing a polygon mesh.")
    counts = [len(part.positions) for part in parts]
    corner_counts = [part.indices.size for part in parts]
    if max(sum(counts), sum(corner_counts)) > np.iinfo(np.int32).max:
        raise _input_error("mesh_limit_exceeded", "Scene exceeds the native signed index domain.")

    def corners(attribute, width):
        values = [getattr(part, attribute) for part in parts]
        if all(value is None for value in values):
            return None, None
        valid = None
        if any(value is None for value in values):
            valid = np.concatenate([np.full(count, value is not None, dtype=np.bool_)
                                    for count, value in zip(corner_counts, values)])
        return np.concatenate([value if value is not None else np.zeros((count, width), dtype=np.float32)
                               for count, value in zip(corner_counts, values)]), valid

    uvs, uv_valid = corners("uvs", 2)
    normal_uvs, normal_valid = corners("normal_uvs", 2)
    colors, color_valid = corners("colors", 3)
    offsets = np.cumsum([0, *counts[:-1]], dtype=np.int64)
    triangles = np.concatenate([part.indices.astype(np.uint32, copy=False) + np.uint32(offset)
                                for part, offset in zip(parts, offsets)])
    slots = None
    if materials:
        slots = np.concatenate([part.slots if part.slots is not None else np.full(len(part.indices), -1, np.int32)
                                for part in parts])
    return MeshData(np.concatenate([part.positions for part in parts]), triangles, uvs, colors, slots,
                    materials, textures, kind, axis, units, warnings=warnings, source_path=str(path),
                    normal_corner_uvs=normal_uvs, corner_uv_valid=uv_valid,
                    normal_corner_uv_valid=normal_valid, corner_color_valid=color_valid)


def _resource(uri: str, directory: Path) -> bytes:
    if uri.startswith("data:"):
        header, delimiter, payload = uri.partition(",")
        if not delimiter:
            raise ValueError("Malformed data URI")
        data = unquote_to_bytes(payload)
        return base64.b64decode(data, validate=True) if header.endswith(";base64") else data
    reference = urlsplit(uri)
    if reference.scheme or reference.netloc or reference.query or reference.fragment:
        raise ValueError(f"Expected a local relative URI, got {uri!r}")
    relative = Path(unquote(reference.path))
    if relative.anchor:
        raise ValueError(f"Expected a local relative URI, got {uri!r}")
    return (directory / relative).read_bytes()


def _paeth(left: int, up: int, diagonal: int) -> int:
    estimate = left + up - diagonal
    a, b, c = abs(estimate - left), abs(estimate - up), abs(estimate - diagonal)
    return left if a <= b and a <= c else up if b <= c else diagonal


def _decode_png(data: bytes) -> np.ndarray:
    """Decode non-interlaced 8-bit grayscale, grayscale-alpha, RGB and RGBA PNG."""
    if not data.startswith(_PNG_SIGNATURE):
        raise ValueError("Image is not PNG")
    position = len(_PNG_SIGNATURE)
    chunks = []
    header = transparency = None
    ended = False
    while position + 12 <= len(data):
        length, tag = struct.unpack_from(">I4s", data, position)
        end = position + 8 + length
        if end + 4 > len(data):
            raise ValueError("Truncated PNG chunk")
        payload = memoryview(data)[position + 8:end]
        checksum = zlib.crc32(payload, zlib.crc32(tag))
        if checksum != struct.unpack_from(">I", data, end)[0]:
            raise ValueError("PNG checksum mismatch")
        if header is None and tag != b"IHDR":
            raise ValueError("Missing PNG header")
        if tag == b"IHDR":
            if header is not None or length != 13:
                raise ValueError("Invalid PNG header")
            header = struct.unpack(">2I5B", payload)
        elif tag == b"IDAT":
            chunks.append(payload)
        elif tag == b"tRNS":
            transparency = payload
        elif tag == b"IEND":
            ended = length == 0
            break
        elif 65 <= tag[0] <= 90 and tag != b"PLTE":
            raise ValueError(f"Unsupported critical PNG chunk {tag!r}")
        position = end + 4
    if header is None or not ended or not chunks:
        raise ValueError("Incomplete PNG image")
    width, height, depth, color, compression, filtering, interlace = header
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color)
    if depth != 8 or channels is None or compression or filtering or interlace or not width or not height:
        raise ValueError("The built-in decoder needs a non-interlaced 8-bit grayscale, RGB or RGBA PNG")
    if width * height > 64 * 1024 * 1024:
        raise ValueError("PNG exceeds the built-in decoder's 64-megapixel limit")
    stride = width * channels
    expected = height * (stride + 1)
    decoder = zlib.decompressobj()
    scanlines = decoder.decompress(b"".join(chunks), expected + 1)
    if len(scanlines) != expected or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid PNG scanline stream")
    scanlines = np.frombuffer(scanlines, dtype=np.uint8).reshape(height, stride + 1)
    pixels = np.empty((height, stride), dtype=np.uint8)
    previous = np.zeros(stride, dtype=np.uint8)
    for index, row in enumerate(scanlines):
        method, filtered = int(row[0]), row[1:]
        if method == 0:
            pixels[index] = filtered
        elif method == 1:
            pixels[index] = np.cumsum(filtered.reshape(width, channels), axis=0, dtype=np.uint8).ravel()
        elif method == 2:
            pixels[index] = filtered + previous
        elif method in (3, 4):
            output = bytearray(stride)
            last = previous.tobytes()
            predict = _paeth if method == 4 else None
            for i, value in enumerate(filtered.tobytes()):
                left, diagonal = (output[i - channels], last[i - channels]) if i >= channels else (0, 0)
                delta = predict(left, last[i], diagonal) if predict else (left + last[i]) // 2
                output[i] = (value + delta) & 255
            pixels[index] = np.frombuffer(output, dtype=np.uint8)
        else:
            raise ValueError("Unknown PNG scanline filter")
        previous = pixels[index]
    pixels = pixels.reshape(height, width, channels)
    if color == 6:
        return pixels
    rgba = np.full((height, width, 4), 255, dtype=np.uint8)
    rgba[..., :3] = pixels[..., :1] if color in (0, 4) else pixels
    if color == 4:
        rgba[..., 3] = pixels[..., 1]
    elif transparency is not None:
        key = struct.unpack(">H" if color == 0 else ">3H", transparency)
        rgba[..., 3][(pixels == key).all(axis=-1)] = 0
    return rgba


def _image(data: bytes) -> np.ndarray:
    try:
        from PIL import Image
    except ImportError:
        if data.startswith(_PNG_SIGNATURE):
            return _decode_png(data)
        raise ValueError("Install the textures extra to decode JPEG or use Blender for this image") from None
    with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as image:
        return np.array(image.convert("RGBA"), dtype=np.uint8, copy=True)


def _texture_warning(warnings: list[str], name: str, error: Exception):
    warnings.append(f"texture_decode_failed: {name}: {error}. Install anyhair[textures] or try --backend blender.")


_COMPONENTS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_ACCESSOR_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
_GLTF_WRAPS = {10497: "repeat", 33071: "clamp", 33648: "mirror"}


def _integer(value, name: str, *, minimum=0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _item(values, index, name: str):
    index = _integer(index, name)
    if index >= len(values):
        raise ValueError(f"{name} index {index} is out of range")
    return values[index]


def _gltf_document(path: Path):
    if path.suffix.lower() == ".gltf":
        return json.loads(path.read_text(encoding="utf-8-sig")), None
    with path.open("rb") as stream:
        magic, version, length = struct.unpack("<4sII", stream.read(12))
        if magic != b"glTF" or version != 2 or length != path.stat().st_size:
            raise ValueError("Invalid GLB 2.0 magic, version or declared length")
        document = binary = None
        while stream.tell() < length:
            size, kind = struct.unpack("<I4s", stream.read(8))
            if size % 4 or size > length - stream.tell():
                raise ValueError("Invalid GLB chunk size")
            if document is None:
                if kind != b"JSON":
                    raise ValueError("The first GLB chunk must be JSON")
                document = json.loads(stream.read(size))
            elif kind == b"BIN\0" and binary is None:
                binary = stream.read(size)
            elif kind in {b"JSON", b"BIN\0"}:
                raise ValueError("Duplicate GLB chunk")
            else:
                stream.seek(size, io.SEEK_CUR)
    if document is None:
        raise ValueError("Missing GLB JSON chunk")
    return document, binary


def _compressed(extensions):
    names = sorted(_COMPRESSED_GLTF.intersection(extensions))
    if names:
        raise _needs_blender("compressed_gltf", f"Compressed glTF geometry uses {', '.join(names)}.",
                             details={"extensions": names, "warnings": ["compressed_geometry_requires_blender"]})


def _select_parts(entries, part):
    """Match node or mesh names once per instance, before reading primitives."""
    if part is None:
        for _, _, instance in entries:
            yield instance
        return
    requested = {name.strip() for name in part.split(",")}
    if "" in requested:
        raise CliError("invalid_part", ExitCode.USAGE, "Provide comma-separated, non-empty glTF part names.")
    available = set()
    selected = []
    for node_name, mesh_name, instance in entries:
        names = {name for name in (node_name, mesh_name) if name}
        available.update(names)
        if names & requested:
            selected.append(instance)
    missing = sorted(requested - available)
    if missing:
        raise _input_error("gltf_part_not_found", f"Missing glTF part(s): {', '.join(missing)}. "
                           f"Available node/mesh names: {', '.join(sorted(available)) or '(none)'}.",
                           details={"missing": missing, "available": sorted(available)})
    yield from selected


class _Gltf:
    def __init__(self, path: Path):
        doc, binary = _gltf_document(path)
        self.doc = doc
        self.path = path
        self.textures: list[TextureData] = []
        self.materials: list[MaterialData] = []
        self.warnings: list[str] = []
        self._texture_cache: dict[tuple, int | None] = {}
        self._material_cache: dict[int | None, tuple] = {}
        self._accessor_cache: dict[int, np.ndarray] = {}
        self.part_names: set[str] = set()
        if doc["asset"]["version"] != "2.0":
            raise ValueError("Expected glTF 2.0")
        required = doc.get("extensionsRequired", [])
        _compressed(required)
        unsupported = set(required) - {"KHR_mesh_quantization", "KHR_texture_transform", "KHR_materials_unlit"}
        if unsupported:
            raise _input_error("unsupported_gltf_extension", f"Unsupported required glTF extensions: {sorted(unsupported)}.",
                               hint="Re-export a standard glTF mesh, or request --backend blender.")
        self.buffers = []
        for index, buffer in enumerate(doc.get("buffers", [])):
            size = _integer(buffer["byteLength"], "buffer.byteLength", minimum=1)
            if "uri" in buffer:
                data = _resource(buffer["uri"], path.parent)
                if len(data) < size:
                    raise ValueError("Truncated glTF buffer")
            elif index == 0 and binary is not None and size <= len(binary) <= size + 3:
                data = binary
            else:
                _compressed(doc.get("extensionsUsed", []))
                raise ValueError("Missing or truncated binary glTF buffer")
            self.buffers.append(memoryview(data)[:size])

    def view(self, index):
        view = _item(self.doc.get("bufferViews", []), index, "bufferView")
        _compressed(view.get("extensions", {}))
        buffer = _item(self.buffers, view["buffer"], "buffer")
        start = _integer(view.get("byteOffset", 0), "bufferView.byteOffset")
        length = _integer(view["byteLength"], "bufferView.byteLength", minimum=1)
        if start + length > len(buffer):
            raise ValueError("glTF bufferView exceeds the buffer bounds")
        return view, buffer[start:start + length]

    def elements(self, view_id, offset, count, width, dtype, *, strided=True):
        view, data = self.view(view_id)
        size = width * dtype.itemsize
        stride = _integer(view.get("byteStride", size), "bufferView.byteStride", minimum=size)
        start = _integer(offset, "accessor.byteOffset")
        absolute = start + view.get("byteOffset", 0)
        if ((not strided and "byteStride" in view) or stride % dtype.itemsize or absolute % dtype.itemsize
                or start + stride * (count - 1) + size > len(data)):
            raise ValueError("glTF accessor is misaligned or exceeds its bufferView bounds")
        return np.ndarray((count, width), dtype=dtype, buffer=data, offset=start, strides=(stride, dtype.itemsize))

    def accessor(self, index):
        if index in self._accessor_cache:
            return self._accessor_cache[index]
        spec = _item(self.doc.get("accessors", []), index, "accessor")
        dtype = np.dtype(_COMPONENTS[spec["componentType"]])
        width = _ACCESSOR_WIDTH[spec["type"]]
        count = _integer(spec["count"], "accessor.count", minimum=1)
        if count > np.iinfo(np.int32).max:
            raise ValueError("glTF accessor count exceeds the native index domain")
        if "bufferView" in spec:
            result = self.elements(spec["bufferView"], spec.get("byteOffset", 0), count, width, dtype)
        else:
            result = np.zeros((count, width), dtype=dtype)
        if "sparse" in spec:
            sparse = spec["sparse"]
            updates = _integer(sparse["count"], "sparse.count", minimum=1)
            ids = sparse["indices"]
            index_dtype = np.dtype(_COMPONENTS[ids["componentType"]])
            if index_dtype.kind != "u" or updates > count:
                raise ValueError("Invalid sparse glTF accessor indices or count")
            indices = self.elements(ids["bufferView"], ids.get("byteOffset", 0), updates, 1,
                                    index_dtype, strided=False).ravel()
            if indices[-1] >= count or np.any(indices[1:] <= indices[:-1]):
                raise ValueError("Sparse accessor indices must be strictly increasing and in range")
            values = sparse["values"]
            result = result.copy() if "bufferView" in spec else result
            result[indices] = self.elements(values["bufferView"], values.get("byteOffset", 0), updates,
                                            width, dtype, strided=False)
        if spec.get("normalized", False):
            if dtype.kind not in "iu":
                raise ValueError("Only integer glTF accessors can be normalized")
            result = (result.astype(np.float64) / np.iinfo(dtype).max).astype(np.float32)
            if dtype.kind == "i":
                np.maximum(result, -1., out=result)
        self._accessor_cache[index] = result
        return result

    def texture(self, info, *, normal=False):
        if info is None:
            return None
        index = info["index"]
        key = index, normal
        if key not in self._texture_cache:
            texture = _item(self.doc.get("textures", []), index, "texture")
            name = texture.get("name", f"texture {index}")
            try:
                image = _item(self.doc.get("images", []), texture["source"], "texture.source")
                name = image.get("name", name)
                if "uri" in image:
                    data = _resource(image["uri"], self.path.parent)
                else:
                    _, data = self.view(image["bufferView"])
                    data = bytes(data)
                rgba = _image(data)
            except (KeyError, OSError, ValueError, zlib.error, struct.error) as exc:
                _texture_warning(self.warnings, name, exc)
                self._texture_cache[key] = None
            else:
                sampler = (_item(self.doc.get("samplers", []), texture["sampler"], "texture.sampler")
                           if "sampler" in texture else {})
                # Match Blender's glTF importer and Studio's native bridge:
                # convert the UV origin independently of the authored NormalGL pixels.
                height, width = rgba.shape[:2]
                self._texture_cache[key] = len(self.textures)
                self.textures.append(TextureData(width, height, rgba, "normal_gl" if normal else "srgb", name,
                                                 wrap_u=_GLTF_WRAPS[sampler.get("wrapS", 10497)],
                                                 wrap_v=_GLTF_WRAPS[sampler.get("wrapT", 10497)]))
        return self._texture_cache[key]

    def material(self, index):
        if index not in self._material_cache:
            spec = _item(self.doc.get("materials", []), index, "material") if index is not None else {}
            pbr = spec.get("pbrMetallicRoughness", {})
            color = _vector(pbr.get("baseColorFactor", (1, 1, 1, 1)), 4, "baseColorFactor")
            if np.any((color < 0) | (color > 1)):
                raise ValueError("baseColorFactor must lie in [0, 1]")
            base, normal = pbr.get("baseColorTexture"), spec.get("normalTexture")
            slot = len(self.materials)
            material = MaterialData(spec.get("name", ""), tuple(color[:3]), self.texture(base),
                                    self.texture(normal, normal=True), float(color[3]),
                                    float(normal.get("scale", 1.)) if normal is not None else 1.)
            self.materials.append(material)
            self._material_cache[index] = (slot, base, normal)
        return self._material_cache[index]

    def uvs(self, attributes, info, count, triangle):
        transform = {} if info is None else info.get("extensions", {}).get("KHR_texture_transform", {})
        texcoord = 0 if info is None else info.get("texCoord", 0)
        set_index = _integer(transform.get("texCoord", texcoord), "texture texCoord")
        key = f"TEXCOORD_{set_index}"
        if key not in attributes:
            if info is not None:
                raise ValueError(f"Material requests missing {key}")
            return None
        values = self.accessor(attributes[key])
        if values.shape != (count, 2):
            raise ValueError(f"{key} must provide one UV pair per vertex")
        uv = values[triangle].reshape(-1, 2).astype(np.float32, copy=True)
        if transform:
            scale = _vector(transform.get("scale", (1, 1)), 2, "texture scale")
            offset = _vector(transform.get("offset", (0, 0)), 2, "texture offset")
            angle = float(transform.get("rotation", 0.))
            rotation = np.array(((math.cos(angle), -math.sin(angle)), (math.sin(angle), math.cos(angle))))
            uv[:] = (uv * scale) @ rotation.T + offset
        uv[:, 1] = 1.0 - uv[:, 1]
        if not np.isfinite(uv).all():
            raise ValueError("glTF UV values must be finite")
        return uv

    def instances(self, axis: str):
        nodes = self.doc.get("nodes", [])
        scenes = self.doc.get("scenes", [])
        if scenes:
            roots = _item(scenes, self.doc.get("scene", 0), "default scene").get("nodes", [])
        else:
            child_ids = {index for node in nodes for index in node.get("children", [])}
            roots = [index for index in range(len(nodes)) if index not in child_ids]
        conversion = np.eye(4)
        if axis == "y":
            conversion[:3, :3] = _Y_UP_TO_Z_UP
        stack = [(index, conversion) for index in reversed(roots)]
        visited = set()
        while stack:
            index, parent = stack.pop()
            node = _item(nodes, index, "scene node")
            if index in visited:
                raise ValueError("glTF scene has a repeated node or a hierarchy cycle")
            visited.add(index)
            world = parent @ _node_matrix(node)
            for child in reversed(node.get("children", [])):
                stack.append((child, world))
            if "mesh" not in node:
                continue
            mesh = _item(self.doc.get("meshes", []), node["mesh"], "node.mesh")
            yield node.get("name"), mesh.get("name"), (node, mesh, world)

    def parts(self, axis: str, part=None):
        for node, mesh, world in _select_parts(self.instances(axis), part):
            self.part_names.update(item["name"] for item in (node, mesh) if item.get("name"))
            if "skin" in node or "EXT_mesh_gpu_instancing" in node.get("extensions", {}):
                raise _needs_blender("evaluated_gltf_required", "Skinning or GPU instancing requires evaluated mesh data.")
            if any(node.get("weights", mesh.get("weights", []))):
                raise _needs_blender("evaluated_gltf_required", "Active glTF morph targets require evaluated mesh data.")
            for primitive in mesh["primitives"]:
                _compressed(primitive.get("extensions", {}))
                if primitive.get("mode", 4) != 4:
                    raise _input_error("unsupported_primitive_mode", "Standalone glTF requires TRIANGLES primitives.",
                                       hint="Triangulate the scene before export or use --backend blender.")
                attributes = primitive["attributes"]
                positions = self.accessor(attributes["POSITION"])
                if positions.shape[1] != 3:
                    raise ValueError("POSITION must be a VEC3 accessor")
                count = len(positions)
                if "indices" in primitive:
                    indices = self.accessor(primitive["indices"])
                    if indices.shape[1] != 1 or indices.dtype.kind != "u":
                        raise ValueError("Index accessors must be unsigned, unnormalized scalars")
                    indices = indices.ravel()
                    if indices.max() == np.iinfo(indices.dtype).max:
                        raise ValueError('glTF indices contain a reserved primitive restart value')
                else:
                    indices = np.arange(count, dtype=np.uint32)
                if not len(indices) or len(indices) % 3 or indices.max() >= count:
                    raise ValueError("Invalid TRIANGLES index count or vertex index")
                positions, triangles = _transform(positions, indices.reshape(-1, 3), world)
                slot, base, normal = self.material(primitive.get("material"))
                uvs = self.uvs(attributes, base, count, triangles)
                normal_uvs = self.uvs(attributes, normal, count, triangles) if normal is not None else None
                colors = None
                if "COLOR_0" in attributes:
                    vertex_colors = self.accessor(attributes["COLOR_0"])
                    if len(vertex_colors) != count or vertex_colors.shape[1] not in (3, 4):
                        raise ValueError("COLOR_0 must be RGB or RGBA with one value per vertex")
                    colors = vertex_colors[triangles, :3].reshape(-1, 3)
                    if not np.isfinite(colors).all() or np.any((colors < 0) | (colors > 1)):
                        raise ValueError("glTF COLOR_0 must lie in [0, 1]")
                    if self.materials[slot].base_color_texture_idx is not None:
                        warning = "texture_color_precedence: native base-color sampling does not multiply the texture by COLOR_0."
                        if warning not in self.warnings:
                            self.warnings.append(warning)
                yield _Part(positions, triangles, np.full(len(triangles), slot, np.int32), uvs, normal_uvs, colors)


def _vector(values, length, name):
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"{name} needs {length} finite components")
    return result


def _node_matrix(node):
    if "matrix" in node:
        if any(name in node for name in ("translation", "rotation", "scale")):
            raise ValueError("A glTF node cannot define both matrix and TRS")
        world = _vector(node["matrix"], 16, "node matrix").reshape(4, 4, order="F")
        if not np.array_equal(world[3], (0., 0., 0., 1.)):
            raise ValueError("glTF node matrix must be affine")
        return world
    world = np.eye(4)
    x, y, z, w = _vector(node.get("rotation", (0, 0, 0, 1)), 4, "node rotation")
    length = math.hypot(x, y, z, w)
    if abs(length - 1.) > 1e-4:
        raise ValueError("glTF node rotation must be a unit quaternion")
    x, y, z, w = (component / length for component in (x, y, z, w))
    rotation = np.array((
        (1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)),
        (2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)),
        (2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)),
    ))
    world[:3, :3] = rotation * _vector(node.get("scale", (1, 1, 1)), 3, "node scale")
    world[:3, 3] = _vector(node.get("translation", (0, 0, 0)), 3, "node translation")
    return world


def _load_gltf(path, axis, units, part=None):
    gltf = _Gltf(path)
    result = _combine(list(gltf.parts(axis, part)), materials=gltf.materials, textures=gltf.textures, warnings=gltf.warnings,
                      kind=path.suffix.lower()[1:], axis=axis, units=units, path=path)
    result.part_names = sorted(gltf.part_names)
    return result


def _polygon_fan(face, positions):
    if len(face) > 3:
        values = np.asarray([positions[index] for index in face], dtype=np.float64)
        values -= values[0].copy()
        following = np.roll(values, -1, axis=0)
        area = np.cross(values, following).sum(axis=0)
        if not np.any(area):
            # A self-crossing loop can have zero signed area despite noncollinear vertices.
            local_cross = np.cross(following - values, np.roll(values, 1, axis=0) - values)
            area = local_cross[np.argmax(np.max(np.abs(local_cross), axis=1))]
        axis = int(np.argmax(np.abs(area)))
        plane = np.delete(values, axis, axis=1)
        edges = np.roll(plane, -1, axis=0) - plane
        next_edge = np.roll(edges, -1, axis=0)
        turn = edges[:, 0] * next_edge[:, 1] - edges[:, 1] * next_edge[:, 0]
        tolerance = np.finfo(float).eps * float(np.max(np.abs(plane))) ** 2 * 32
        negative, positive = turn < -tolerance, turn > tolerance
        mixed_turns = negative.any() and positive.any()
        if mixed_turns:
            if len(face) == 4 and (negative.sum() == 1 or positive.sum() == 1):
                # A simple concave quad has one reflex corner. Its interior
                # diagonal connects that corner to the opposite one.
                minority = negative if negative.sum() == 1 else positive
                start = (int(np.flatnonzero(minority)[0]) + 1) % 4
                a, b, c, d = [(start + i) % 4 for i in range(4)]
                return [(a, b, c), (a, c, d)]
            raise _input_error("concave_face", "The face is concave or self-intersecting.",
                               hint="Triangulate the face before export or use --backend blender.")
        if negative.any() or positive.any():
            # A star polygon can turn in one direction at every corner. A
            # simple convex boundary makes just one full turn.
            forward = np.einsum("ij,ij->i", edges, next_edge)
            if abs(np.arctan2(turn, forward).sum()) > 3 * math.pi:
                raise _input_error("self_intersecting_face", "The face winds around its interior more than once.",
                                   hint="Fix intersecting polygon edges or triangulate before export.")
    return [(0, i, i + 1) for i in range(1, len(face) - 1)]


def _tokens(value: str):
    lexer = shlex.shlex(value, posix=True)
    lexer.whitespace_split = True
    lexer.escape = ""
    return list(lexer)


def _mtl_map(value: str):
    tokens = _tokens(value)
    wrap, strength = "repeat", 1.0
    while tokens and tokens[0].startswith("-"):
        flag = tokens.pop(0)
        if flag == "-clamp" and tokens[0] in {"on", "off"}:
            wrap = "clamp" if tokens.pop(0) == "on" else "repeat"
        elif flag == "-bm":
            strength = float(tokens.pop(0))
        else:
            raise ValueError(f"Unsupported MTL texture option {flag!r}")
    if not tokens:
        raise ValueError("Missing filename in MTL texture map")
    return " ".join(tokens), wrap, strength


def _read_mtl(path, names, textures, warnings, cache):
    current = None
    with path.open(encoding="utf-8-sig") as stream:
        for raw in stream:
            fields = raw.strip().split(maxsplit=1)
            if not fields or fields[0].startswith("#"):
                continue
            key, value = fields[0].lower(), fields[1] if len(fields) == 2 else ""
            if key == "newmtl":
                current = names.setdefault(value.split("#", 1)[0].strip(), MaterialData(value.split("#", 1)[0].strip()))
            elif current is not None and key == "kd":
                current.base_color = tuple(_vector(value.split("#", 1)[0].split(), 3, "MTL Kd"))
                current.__post_init__()
            elif current is not None and key in {"map_kd", "map_bump", "bump"}:
                normal = key != "map_kd"
                try:
                    filename, wrap, strength = _mtl_map(value)
                    if not math.isfinite(strength):
                        raise ValueError("Non-finite bump multiplier")
                    image_path = (path.parent / filename).resolve()
                    cache_key = (image_path, normal, wrap)
                    if cache_key not in cache:
                        rgba = _image(image_path.read_bytes())
                        if normal and np.array_equal(rgba[..., 0], rgba[..., 1]) and np.array_equal(rgba[..., 1], rgba[..., 2]):
                            raise ValueError("MTL bump image is a height map. Bake it to a tangent-space normal map")
                        height, width = rgba.shape[:2]
                        cache[cache_key] = len(textures)
                        textures.append(TextureData(width, height, rgba, "normal_gl" if normal else "srgb",
                                                    image_path.name, wrap_u=wrap, wrap_v=wrap))
                    if normal:
                        current.normal_texture_idx = cache[cache_key]
                        current.normal_scale = strength
                    else:
                        current.base_color_texture_idx = cache[cache_key]
                except (OSError, ValueError, IndexError, zlib.error, struct.error) as exc:
                    _texture_warning(warnings, f"{path.name} {key}", exc)


def _obj_index(value: str, count: int) -> int:
    index = int(value)
    zero_based = index - 1 if index > 0 else count + index
    if index == 0 or not 0 <= zero_based < count:
        raise ValueError(f"OBJ index {index} is out of range")
    return zero_based


def _load_obj(path, axis, units):
    names_seen = set()
    positions, texcoords, colors = [], [], []
    triangles, uv_triangles, material_faces, libraries = [], [], [], []
    current = None
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, raw in enumerate(stream, 1):
            fields = raw.split("#", 1)[0].split()
            if not fields:
                continue
            tag, args = fields[0], fields[1:]
            try:
                if tag in {"o", "g"} and args:
                    names_seen.add(" ".join(args))
                elif tag == "v":
                    if len(args) not in (3, 4, 6, 7):
                        raise ValueError("OBJ v needs XYZ, optional W, or XYZ with RGB/RGBA")
                    xyz = [float(x) for x in args[:3]]
                    if len(args) == 4:
                        weight = float(args[3])
                        if not math.isfinite(weight) or weight == 0.:
                            raise ValueError("Invalid homogeneous OBJ vertex weight")
                        xyz = [x / weight for x in xyz]
                    positions.append(xyz)
                    colors.append(tuple(float(c) for c in args[3:6]) if len(args) >= 6 else None)
                elif tag == "vt":
                    if not 1 <= len(args) <= 3:
                        raise ValueError("OBJ vt needs one to three components")
                    texcoords.append((float(args[0]), float(args[1]) if len(args) > 1 else 0.))
                elif tag == "f":
                    if len(args) < 3:
                        raise ValueError("OBJ face needs at least three corners")
                    vertices, texels = [], []
                    for corner in args:
                        parts = corner.split("/")
                        if not 1 <= len(parts) <= 3:
                            raise ValueError(f"Invalid OBJ corner {corner!r}")
                        vertices.append(_obj_index(parts[0], len(positions)))
                        texels.append(_obj_index(parts[1], len(texcoords)) if len(parts) > 1 and parts[1] else -1)
                    for fan in _polygon_fan(vertices, positions):
                        triangles.append(tuple(vertices[i] for i in fan))
                        uv_triangles.append(tuple(texels[i] for i in fan))
                        material_faces.append(current)
                elif tag == "mtllib":
                    libraries.extend(_tokens(raw.strip().split(maxsplit=1)[1]))
                elif tag == "usemtl":
                    current = " ".join(args)
            except (ValueError, IndexError) as exc:
                raise ValueError(f"OBJ line {line_number}: {exc}") from exc
    if not triangles:
        raise _input_error("no_mesh", "The OBJ contains no mesh faces.")
    xyz = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if axis == "y":
        xyz = xyz[:, (0, 2, 1)].copy()
        xyz[:, 1] *= -1  # (x, -z, y), a proper rotation
    indices = np.asarray(triangles, dtype=np.uint32)
    uv_indices = np.asarray(uv_triangles, dtype=np.intp).ravel()
    uv_valid = uv_indices >= 0
    uv = None
    if uv_valid.any():
        uv = np.zeros((indices.size, 2), dtype=np.float32)
        uv[uv_valid] = np.asarray(texcoords, dtype=np.float32)[uv_indices[uv_valid]]
    vertex_rgb = valid_color = None
    if any(c is not None for c in colors):
        valid_color = np.array([c is not None for c in colors], dtype=np.bool_)[indices].ravel()
        raw_colors = np.array([c if c is not None else (0, 0, 0) for c in colors], dtype=np.float32)
        if not np.isfinite(raw_colors).all() or np.any((raw_colors < 0) | (raw_colors > 1)):
            raise ValueError("OBJ vertex RGB extension values must be in [0, 1]")
        vertex_rgb = _srgb_to_linear(raw_colors)[indices].reshape(-1, 3)

    names, textures, warnings, cache = {}, [], [], {}
    for library in libraries:
        try:
            _read_mtl(path.parent / library, names, textures, warnings, cache)
        except OSError as exc:
            warnings.append(f"mtl_read_failed: {library}: {exc}")
    slots = None
    if names:
        table = {name: index for index, name in enumerate(names)}
        slots = np.fromiter((table.get(name, -1) for name in material_faces), dtype=np.int32, count=len(indices))
    unknown = sorted({name for name in material_faces if name is not None and name not in names})
    if unknown:
        warnings.append(f"obj_unknown_material: {', '.join(unknown)}")
    return MeshData(xyz, indices, uv, vertex_rgb, slots, list(names.values()), textures, "obj", axis, units,
                    part_names=sorted(names_seen), warnings=warnings, source_path=str(path),
                    corner_uv_valid=uv_valid if uv is not None and not uv_valid.all() else None,
                    corner_color_valid=valid_color if valid_color is not None and not valid_color.all() else None)


_PLY_DTYPES = {
    "char": "i1", "uchar": "u1", "short": "<i2", "ushort": "<u2", "int": "<i4", "uint": "<u4",
    "float": "<f4", "double": "<f8", "int8": "i1", "uint8": "u1", "int16": "<i2", "uint16": "<u2",
    "int32": "<i4", "uint32": "<u4", "float32": "<f4", "float64": "<f8",
}


def _ply_header(stream):
    if stream.readline().strip() != b"ply":
        raise ValueError("Invalid PLY magic")
    encoding = None
    elements = []
    names = set()
    while True:
        raw = stream.readline()
        if not raw:
            raise ValueError("PLY header has no end_header")
        fields = raw.decode("ascii").split()
        if not fields or fields[0] in {"comment", "obj_info"}:
            continue
        key, *args = fields
        if key == "end_header" and not args:
            break
        if key == "format" and len(args) == 2 and args[1] == "1.0" and encoding is None:
            encoding = args[0]
        elif key == "element" and len(args) == 2 and args[0] not in names:
            count = _integer(int(args[1]), "element count")
            if count > np.iinfo(np.int32).max:
                raise ValueError("PLY element count exceeds the native index domain")
            elements.append((args[0], count, {}))
            names.add(args[0])
        elif key == "property" and elements:
            properties = elements[-1][2]
            if len(args) == 2:
                dtype, name = args
                spec = (None, np.dtype(_PLY_DTYPES[dtype]))
            elif len(args) == 4 and args[0] == "list":
                _, count_type, item_type, name = args
                spec = np.dtype(_PLY_DTYPES[count_type]), np.dtype(_PLY_DTYPES[item_type])
                if spec[0].kind not in "iu":
                    raise ValueError("PLY list count must be an integer")
            else:
                raise ValueError("Invalid PLY property")
            if name in properties:
                raise ValueError(f"Duplicate PLY property {name!r}")
            properties[name] = spec
        else:
            raise ValueError(f"Invalid PLY header statement {key!r}")
    if encoding not in {"ascii", "binary_little_endian"}:
        raise _input_error("unsupported_ply_encoding", "PLY needs ASCII or binary little-endian encoding.",
                           hint="Re-export as little-endian PLY or use --backend blender.")
    return encoding, elements


def _ply_integer(value, dtype):
    number = int(value)
    info = np.iinfo(dtype)
    if not info.min <= number <= info.max:
        raise ValueError("PLY integer exceeds its declared type")
    return number


def _ply_row(stream, properties, ascii_file, file_size):
    if ascii_file:
        tokens = stream.readline().split()
        cursor = 0

        def grab(count, dtype):
            nonlocal cursor
            end = cursor + count
            if end > len(tokens):
                raise ValueError("Truncated PLY ASCII row")
            values = tokens[cursor:end]
            cursor = end
            if dtype.kind in "iu":
                return [_ply_integer(value, dtype) for value in values]
            return [float(value) for value in values]
    else:
        def grab(count, dtype):
            length = count * dtype.itemsize
            if length > file_size - stream.tell():
                raise ValueError('Truncated PLY binary row')
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("Truncated PLY binary row")
            return np.frombuffer(data, dtype=dtype)

    row = {}
    for name, (count_type, dtype) in properties.items():
        if count_type is None:
            row[name] = grab(1, dtype)[0]
        else:
            number = int(grab(1, count_type)[0])
            if not 0 <= number <= np.iinfo(np.int32).max:
                raise ValueError("Invalid PLY list length")
            row[name] = grab(number, dtype)
    if ascii_file and cursor != len(tokens):
        raise ValueError("Unexpected values at the end of a PLY row")
    return row


def _load_ply(path, axis, units):
    positions = vertex_uv = raw_colors = color_types = None
    triangles = []
    with path.open("rb") as stream:
        file_size = os.fstat(stream.fileno()).st_size
        encoding, elements = _ply_header(stream)
        ascii_file = encoding == "ascii"
        for name, count, props in elements:
            scalar = all(count_type is None for count_type, _ in props.values())
            if name == "vertex" and not scalar:
                raise ValueError("PLY vertex properties must be scalar")
            if not ascii_file and scalar:
                if not props and count:
                    raise ValueError(f"PLY element {name!r} has no properties")
                dtype = np.dtype([(key, spec[1]) for key, spec in props.items()])
                if count * dtype.itemsize > file_size - stream.tell():
                    raise ValueError('Truncated PLY binary element')
                data = np.fromfile(stream, dtype=dtype, count=count) if count else np.empty(0, dtype=dtype)
                if len(data) != count:
                    raise ValueError("Truncated PLY binary element")
            elif name == "vertex":
                data = np.empty(count, dtype=[(key, spec[1]) for key, spec in props.items()])
                for row in range(count):
                    data[row] = tuple(_ply_row(stream, props, ascii_file, file_size).values())
            else:
                data = None
            if name == "vertex":
                if not {"x", "y", "z"} <= props.keys():
                    raise ValueError("PLY vertices need x, y and z properties")
                positions = np.column_stack([data[key] for key in ("x", "y", "z")]).astype(np.float64, copy=False)
                for pair in (("u", "v"), ("s", "t"), ("texture_u", "texture_v"), ("texture_s", "texture_t")):
                    if set(pair) <= props.keys():
                        vertex_uv = np.column_stack([data[key] for key in pair]).astype(np.float32)
                        break
                for names in (("red", "green", "blue"), ("r", "g", "b"), ("diffuse_red", "diffuse_green", "diffuse_blue")):
                    if set(names) <= props.keys():
                        raw_colors = np.column_stack([data[key] for key in names]).astype(np.float32)
                        color_types = [props[key][1] for key in names]
                        break
            elif name == "face" and count:
                face_key = next((key for key in ("vertex_indices", "vertex_index") if key in props), None)
                if face_key is None or props[face_key][0] is None or props[face_key][1].kind not in "iu":
                    raise ValueError("PLY faces need an integer vertex_indices list")
                for _ in range(count):
                    indices = _ply_row(stream, props, ascii_file, file_size)[face_key]
                    if len(indices) not in (3, 4):
                        raise _input_error("unsupported_ply_face", "PLY supports triangle and quad faces.",
                                           hint="Triangulate n-gons before exporting PLY.")
                    triangles.append([int(index) for index in indices])
            elif data is None:
                for _ in range(count):
                    _ply_row(stream, props, ascii_file, file_size)
    if positions is None or not triangles:
        raise _input_error("no_mesh", "The PLY contains no triangle or quad mesh.")
    if any(index < 0 or index >= len(positions) for face in triangles for index in face):
        raise ValueError("PLY face index is outside the vertex array")
    indices = np.array([tuple(face[i] for i in fan) for face in triangles for fan in _polygon_fan(face, positions)],
                       dtype=np.uint32)
    if axis == "y":
        positions = positions[:, (0, 2, 1)].copy()
        positions[:, 1] *= -1
    colors = None
    if raw_colors is not None:
        for channel, dtype in enumerate(color_types):
            if dtype.kind in "iu":
                raw_colors[:, channel] /= np.iinfo(dtype).max
        if not np.isfinite(raw_colors).all() or np.any((raw_colors < 0) | (raw_colors > 1)):
            raise ValueError("PLY colors must encode values in [0, 1]")
        colors = _srgb_to_linear(raw_colors)[indices].reshape(-1, 3)
    uv = vertex_uv[indices].reshape(-1, 2) if vertex_uv is not None else None
    return MeshData(positions, indices, uv, colors, source_format="ply", source_up_axis=axis, meters_per_unit=units,
                    source_path=str(path))


def _prepare_blender_gltf_materials(materials, bridge):
    """Expose imported image inputs to MeshSnapshot and retain their linear factors."""
    factors, strengths = {}, {}
    direct_sources = {"TEX_IMAGE", "VERTEX_COLOR", "ATTRIBUTE"}
    for material in materials:
        tree = material.node_tree
        output = tree.get_output_node("CYCLES") if tree else None
        shader = bridge._link(output.inputs["Surface"]) if output else None
        if shader is None or shader.type != "BSDF_PRINCIPLED":
            continue
        base = shader.inputs["Base Color"]
        node = bridge._link(base)
        if node is not None and node.type == "MIX" and node.data_type == "RGBA" and node.blend_type == "MULTIPLY":
            inputs = {socket.identifier: socket for socket in node.inputs}
            weight, left, right = (inputs[name] for name in ("Factor_Float", "A_Color", "B_Color"))
            if right.is_linked:
                left, right = right, left
            source = bridge._linked_output(left)
            if (not weight.is_linked and weight.default_value == 1 and not node.clamp_result
                    and source is not None and source.node.type in direct_sources and not right.is_linked):
                factors[material.name] = tuple(right.default_value)
                tree.links.new(source, base)
        elif node is not None and node.type in direct_sources:
            factors[material.name] = (1., 1., 1., 1.)
        normal = bridge._link(shader.inputs["Normal"])
        if normal is not None and normal.type == "NORMAL_MAP":
            strengths[material.name] = float(normal.inputs["Strength"].default_value)
    return factors, strengths


def _write_blender_payload(path: Path, kind: str, axis: str, output: Path, part=None, scalp_vertex_group=None):
    """Run inside Blender's Python. Reuse the evaluated mesh and material snapshot."""
    import bpy
    import ctypes as C

    bridge = import_addon_core("native_bridge")
    if kind != "blend":
        bpy.ops.wm.read_factory_settings(use_empty=True)
    if kind == "blend":
        status = bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    elif kind == "fbx":
        status = bpy.ops.import_scene.fbx(filepath=str(path))
    elif kind in {"glb", "gltf"}:
        status = bpy.ops.import_scene.gltf(filepath=str(path))
    elif kind == "obj":
        status = bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    else:
        status = bpy.ops.wm.ply_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    if "FINISHED" not in status:
        raise ValueError(f"Blender could not import {path.name!r}: {status}")
    factors, strengths = {}, {}
    if kind in {"glb", "gltf"}:
        factors, strengths = _prepare_blender_gltf_materials(bpy.data.materials, bridge)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    materials, textures, parts = [], [], []
    conversion = None
    if kind in {"glb", "gltf"} and axis == "z":
        conversion = _Y_UP_TO_Z_UP.T  # Undo Blender's glTF importer rotation for explicitly Z-up source data.
    elif kind in {"obj", "ply"} and axis == "y":
        conversion = _Y_UP_TO_Z_UP

    objects = ((obj.name, obj.data.name, obj) for obj in bpy.context.scene.objects if obj.type == "MESH")
    try:
        selected = list(_select_parts(objects, part))
    except CliError as exc:
        (output / "selection_error.json").write_text(json.dumps(exc.to_dict()), encoding="utf-8")
        return
    if scalp_vertex_group is not None:
        selected = [obj for obj in selected if obj.evaluated_get(depsgraph).vertex_groups.get(scalp_vertex_group)]
        if len(selected) != 1:
            raise ValueError(f"Expected one scalp mesh with group {scalp_vertex_group!r}, found {len(selected)}")
    for obj in selected:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.data
        if not len(mesh.polygons):
            continue
        snapshot = bridge.MeshSnapshot(depsgraph, obj, explicit_scalp=scalp_vertex_group is not None,
                                       scalp_vertex_group=scalp_vertex_group, require_scalp_uv=False)
        data = snapshot.data
        # MeshSnapshot supplies the parity-corrected corner streams. Bake its
        # evaluated local vertices separately to avoid rounding world XYZ to float32.
        positions = bridge._read(mesh.vertices, "co", 3, np.float32)
        world = np.asarray(evaluated.matrix_world, dtype=np.float64)
        if conversion is not None:
            world = conversion @ world[:3, :]
        xyz = _transform_positions(positions, world)
        triangles = bridge._view(data.triangle_indices, data.triangle_count, 3).copy()
        corner_count = 3 * data.triangle_count
        uvs = bridge._view(data.triangle_uv, corner_count, 2).copy() if data.triangle_uv else None
        normal_uvs = bridge._view(data.normal_triangle_uv, corner_count, 2).copy() if data.normal_triangle_uv else None
        if uvs is None:
            layer = next((layer for layer in mesh.uv_layers if layer.active_render), mesh.uv_layers.active)
            if layer is not None:
                loops = bridge._read(mesh.loop_triangles, "loops", 3, np.int32)
                if np.linalg.det(np.asarray(evaluated.matrix_world)[:3, :3]) < 0:
                    loops = loops[:, ::-1]
                uvs = bridge._read(layer.uv, "vector", 2, np.float32)[loops].reshape(-1, 2)
        colors = None
        if data.color_domain == 1:
            colors = bridge._view(data.colors_rgba, data.vertex_count, 4)[triangles, :3].reshape(-1, 3)
        elif data.color_domain == 2:
            colors = bridge._view(data.colors_rgba, corner_count, 4)[:, :3].copy()
        texture_ids = {}

        def save_texture(pointer):
            if not pointer:
                return None
            texture = pointer.contents
            identity = C.addressof(texture)
            if identity not in texture_ids:
                stride = texture.row_stride_bytes // C.sizeof(bridge.F32) or texture.width * 4
                # MeshSnapshot captures densely packed float pixels with Blender's native row order.
                rows = bridge._view(texture.pixels_rgba, texture.height, stride)
                rgba = rows[:, :texture.width * 4].reshape(texture.height, texture.width, 4).copy()
                texture_ids[identity] = len(textures)
                textures.append(TextureData(
                    texture.width, texture.height, rgba, ("linear", "srgb", "normal_gl")[texture.encoding],
                    row_order=("bottom", "top")[texture.row_order],
                    wrap_u=("repeat", "clamp", "mirror", "clip")[texture.wrap_u],
                    wrap_v=("repeat", "clamp", "mirror", "clip")[texture.wrap_v],
                ))
            return texture_ids[identity]

        slots = None
        if data.material_count:
            slots = (bridge._view(data.triangle_material_slot, data.triangle_count).ravel().copy()
                     if data.triangle_material_slot else np.zeros(data.triangle_count, dtype=np.int32))
            slots[slots >= 0] += len(materials)
            for index in range(data.material_count):
                material = data.materials[index]
                name = evaluated.material_slots[index].name
                factor = factors.get(name)
                rgb = tuple(material.base_color_linear_rgb) if factor is None else factor[:3]
                materials.append(MaterialData(
                    name, rgb, save_texture(material.base_color), save_texture(material.normal_gl),
                    base_color_alpha=factor[3] if factor is not None else 1., normal_scale=strengths.get(name, 1.),
                ))
        parts.append(_Part(xyz, triangles, slots, uvs, normal_uvs, colors))

    result = _combine(parts, materials=materials, textures=textures, warnings=[], kind="blender", axis=axis,
                      units=bpy.context.scene.unit_settings.scale_length, path=path)
    arrays = {name: item for name, item in vars(result).items() if isinstance(item, np.ndarray)}
    if scalp_vertex_group is not None:
        arrays["scalp_mask"] = snapshot.face_mask
    textures_meta = []
    for index, texture in enumerate(textures):
        item = vars(texture).copy()
        arrays[f"texture_{index}"] = item.pop("rgba")
        textures_meta.append(item)
    np.savez(output / "mesh.npz", **arrays)
    meta = dict(materials=[vars(material) for material in materials], textures=textures_meta,
                parts=sorted({name for obj in selected for name in (obj.name, obj.data.name)}),
                meters_per_unit=result.meters_per_unit)
    (output / "mesh.json").write_text(json.dumps(meta, allow_nan=False), encoding="utf-8")


def _checked_path(path) -> Path:
    path = Path(path).expanduser()
    if not path.is_file():
        raise _input_error("input_file_not_found", f"Input mesh file not found: {path}",
                           hint="Pass a readable mesh file path.", details={"path": str(path)})
    return path.resolve()


def load_mesh_via_blender(path, *, blender=None, up_axis="auto", meters_per_unit=None, timeout=120, part=None) -> MeshData:
    """Extract a canonical world-space mesh in an isolated Blender background process."""
    mesh, _ = _blender_input(path, blender, up_axis, meters_per_unit, timeout, part, None)
    return mesh


def load_scalp_group(path, group, *, blender=None, up_axis="auto", meters_per_unit=None, timeout=120, part=None):
    """Return evaluated mesh and its aligned triangle mask using the addon's weight rule."""
    if not isinstance(group, str) or not group.strip():
        raise CliError("invalid_parameter", ExitCode.USAGE, "Expected a non-empty scalp vertex group name.")
    return _blender_input(path, blender, up_axis, meters_per_unit, timeout, part, group)


def _blender_input(path, blender, up_axis, meters_per_unit, timeout, part, scalp_vertex_group):
    path = _checked_path(path)
    kind = path.suffix.lower()[1:]
    if kind not in _STANDALONE | _BLENDER_ONLY:
        raise _input_error("unsupported_input_format", f"The Blender backend does not handle {path.suffix!r}.",
                           hint="Supply a GLB, glTF, OBJ, PLY, FBX or BLEND mesh.")
    axis = _source_axis(kind, up_axis)
    if kind in _BLENDER_ONLY and up_axis != "auto":
        raise CliError("unsupported_up_axis_override", ExitCode.USAGE,
                       "Blender resolves FBX and BLEND coordinate conventions on import.",
                       hint="Use --up-axis auto with FBX and BLEND files.")
    if meters_per_unit is not None:
        meters_per_unit = _scale(meters_per_unit)
    executable = find_blender_executable(blender)
    if executable is None:
        raise CliError("blender_not_found", ExitCode.BACKEND_UNAVAILABLE, "Cannot find the Blender executable.",
                       hint="Install Blender or set --blender or ANYHAIR_BLENDER to its executable path.")
    try:
        addon = _addon_directory()
    except CliError as exc:
        raise CliError("blender_addon_not_found", ExitCode.BACKEND_UNAVAILABLE, exc.message, hint=exc.hint,
                       details=exc.details) from exc
    expression = ("import sys, json; from pathlib import Path; p, kind, axis, out, package, selection = "
                  "sys.argv[sys.argv.index('--') + 1:]; sys.path.insert(0, package); "
                  "from anyhair.mesh_io import _write_blender_payload; "
                  "_write_blender_payload(Path(p), kind, axis, Path(out), *json.loads(selection))")
    try:
        with tempfile.TemporaryDirectory(prefix="anyhair-import-") as temp:
            scratch = Path(temp)
            command = [str(executable), "--background", "--factory-startup", "--disable-autoexec",
                       "--python-exit-code", "1", "--python-expr", expression, "--", str(path), kind, axis,
                       str(scratch), str(Path(__file__).resolve().parents[1]), json.dumps([part, scalp_vertex_group])]
            try:
                process = subprocess.run(command, capture_output=True, timeout=timeout, check=False,
                                         env={**os.environ, "ANYHAIR_ADDON_DIR": str(addon), "PYTHONDONTWRITEBYTECODE": "1"})
            except OSError as exc:
                raise CliError("blender_launch_failed", ExitCode.BACKEND_UNAVAILABLE, f"Cannot start Blender: {exc}",
                               hint="Check the Blender executable and its permissions.") from exc
            except subprocess.TimeoutExpired as exc:
                raise _input_error("blender_import_timeout", f"Blender exceeded the {timeout}s import timeout.",
                                   hint="Allow more import time or use a smaller mesh.") from exc
            if process.returncode:
                output = (process.stdout + b"\n" + process.stderr).decode("utf-8", "replace")
                raise _input_error("blender_import_failed", f"Blender failed to import {path.name!r}.",
                                   hint="Check the mesh in Blender and inspect the captured import diagnostics.",
                                   details={"returncode": process.returncode, "blender_output": output[-4000:]})
            error = scratch / "selection_error.json"
            if error.exists():
                info = json.loads(error.read_text(encoding="utf-8"))
                raise CliError(info["code"], ExitCode(info["exit_code"]), info["message"], details=info["details"])
            meta = json.loads((scratch / "mesh.json").read_text(encoding="utf-8"))
            with np.load(scratch / "mesh.npz", allow_pickle=False) as archive:
                names = ("positions", "indices", "corner_uvs", "corner_colors", "tri_material_indices",
                         "normal_corner_uvs", "corner_uv_valid", "normal_corner_uv_valid", "corner_color_valid")
                arrays = {name: archive[name] for name in names if name in archive}
                textures = [TextureData(**item, rgba=archive[f"texture_{i}"]) for i, item in enumerate(meta["textures"])]
                mask = archive["scalp_mask"] if scalp_vertex_group is not None else None
            mesh = MeshData(**arrays, materials=[MaterialData(**item) for item in meta["materials"]],
                            part_names=meta["parts"],
                            textures=textures, source_path=str(path), source_format=kind, source_up_axis=axis,
                            meters_per_unit=_scale(meters_per_unit, meta["meters_per_unit"]))
            return mesh, mask
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise _input_error("blender_interchange_failed", f"Could not read Blender's mesh interchange: {exc}",
                           hint="Check the Blender import and the temporary directory.") from exc


def load_mesh(path, *, up_axis="auto", backend="standalone", blender=None, meters_per_unit=None,
              timeout=120, part=None) -> MeshData:
    """Read a mesh into Z-up space. Blender runs only when explicitly requested."""
    if backend not in {"standalone", "blender", "auto"}:
        raise CliError("invalid_backend", ExitCode.USAGE, "backend must be standalone, auto or blender.")
    path = _checked_path(path)
    kind = path.suffix.lower()[1:]
    if part is not None and kind not in {"glb", "gltf"}:
        raise CliError("invalid_part", ExitCode.USAGE, "Named mesh parts require a GLB or glTF input.")
    if backend == "blender":
        return load_mesh_via_blender(path, blender=blender, up_axis=up_axis, meters_per_unit=meters_per_unit,
                                     timeout=timeout, part=part)
    if kind in _BLENDER_ONLY:
        raise _needs_blender("blender_backend_required", f"{path.suffix} input requires Blender.")
    axis = _source_axis(kind, up_axis)
    units = _scale(meters_per_unit)
    if kind not in _STANDALONE:
        raise _input_error("unsupported_input_format", f"Unsupported mesh input format {path.suffix!r}.",
                           hint="Supply GLB, glTF, OBJ or PLY, or use the Blender backend for FBX or BLEND.")
    try:
        if kind in {"glb", "gltf"}:
            return _load_gltf(path, axis, units, part)
        return {"obj": _load_obj, "ply": _load_ply}[kind](path, axis, units)
    except (OSError, ValueError, IndexError, KeyError, TypeError, AttributeError, OverflowError, struct.error) as exc:
        raise _input_error("invalid_mesh_file", f"Cannot read {path.name!r}: {exc}",
                           hint="Check the file and its local sidecar resources, or re-export the mesh.",
                           details={"path": str(path), "format": kind}) from exc


def _edge_summary(triangles: np.ndarray, vertex_count: int) -> dict:
    if not len(triangles):
        return dict(edge_count=0, boundary_edge_count=0, non_manifold_edge_count=0,
                    inconsistent_winding_edge_count=0, connected_component_count=0)
    # Count undirected edges while retaining their traversal direction. Edges
    # and components use the authored topology, keeping geometric welds opt-in.
    a = triangles.ravel().astype(np.uint64)
    b = triangles[:, (1, 2, 0)].ravel().astype(np.uint64)
    forward = a < b
    keys = (np.minimum(a, b) << np.uint64(32)) | np.maximum(a, b)
    order = np.argsort(keys)
    ordered = keys[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    counts = np.diff(starts, append=len(ordered))
    directions = np.add.reduceat(forward[order], starts, dtype=np.int32)
    unique = ordered[starts]
    del keys, ordered, order, a, b, forward

    # Repeatedly hook larger component roots to smaller roots, compressing all
    # paths each round. This avoids Python edge-by-edge traversal on dense hair.
    start = (unique >> np.uint64(32)).astype(np.int32)
    stop = unique.astype(np.uint32).astype(np.int32)
    parent = np.arange(vertex_count, dtype=np.int32)
    while True:
        left, right = parent[start], parent[stop]
        different = left != right
        if not different.any():
            break
        left, right = left[different], right[different]
        np.minimum.at(parent, np.maximum(left, right), np.minimum(left, right))
        while True:
            flat = parent[parent]
            if np.array_equal(parent, flat):
                break
            parent = flat
    return dict(edge_count=len(counts), boundary_edge_count=int(np.count_nonzero(counts == 1)),
                non_manifold_edge_count=int(np.count_nonzero(counts > 2)),
                inconsistent_winding_edge_count=int(np.count_nonzero((counts == 2) & (directions != 1))),
                connected_component_count=len(np.unique(parent[start])))


def inspect_mesh(mesh: MeshData) -> dict:
    """Report finite geometry, UV coverage, and topology without changing the mesh."""
    valid_xyz = np.isfinite(mesh.positions).all(axis=1)
    finite_tri = valid_xyz[mesh.indices].all(axis=1)
    finite_count = int(np.count_nonzero(finite_tri))
    nonfinite_count = len(mesh.indices) - finite_count
    # Compute cross products in float64 to distinguish true zero-area triangles
    # from precision-dependent small but finite triangles in unscaled source data.
    degenerate = np.zeros(len(mesh.indices), dtype=np.bool_)
    for start in range(0, len(mesh.indices), 131072):
        stop = min(start + 131072, len(mesh.indices))
        indices = mesh.indices[start:stop]
        tri = mesh.positions[indices]
        with np.errstate(invalid="ignore"):
            area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        degenerate[start:stop] = finite_tri[start:stop] & (area == 0).all(axis=1)
    topology = _edge_summary(mesh.indices[finite_tri & ~degenerate], len(mesh.positions))
    bounds, height_m = None, None
    if valid_xyz.any():
        points = mesh.positions if valid_xyz.all() else mesh.positions[valid_xyz]
        minimum, maximum = points.min(axis=0), points.max(axis=0)
        with np.errstate(over="ignore"):
            bounds_array = np.array([minimum, maximum, maximum - minimum]) * mesh.meters_per_unit
        if np.isfinite(bounds_array).all():
            bounds = dict(zip(("min", "max", "extents"), bounds_array.tolist()))
            height_m = bounds["extents"][2]
    if mesh.corner_uvs is None:
        uv_count = 0
    else:
        uv_present = np.isfinite(mesh.corner_uvs).all(axis=1)
        if mesh.corner_uv_valid is not None:
            uv_present &= mesh.corner_uv_valid
        uv_count = int(np.count_nonzero(uv_present.reshape(-1, 3).all(axis=1)))
    has_colors = mesh.corner_colors is not None and (mesh.corner_color_valid is None or bool(mesh.corner_color_valid.any()))
    warnings = list(mesh.warnings)
    if nonfinite_count:
        warnings.append("nonfinite_geometry: the native solver rejects non-finite vertex coordinates.")
    elif not valid_xyz.all():
        warnings.append("nonfinite_vertices: the native solver rejects non-finite unused vertices as well.")
    if degenerate.any():
        warnings.append("degenerate_triangles: zero-area triangles were excluded from topology diagnostics.")
    if not topology["connected_component_count"]:
        warnings.append("no_finite_surface: there are no non-degenerate triangles to solve.")
    if topology["inconsistent_winding_edge_count"]:
        warnings.append("inconsistent_winding: adjacent faces traverse some shared edges in the same direction.")
    if topology["non_manifold_edge_count"]:
        warnings.append("non_manifold_edges: some edges belong to more than two faces.")
    boundary_ratio = topology["boundary_edge_count"] / max(1, topology["edge_count"])
    thin_shell_hint = boundary_ratio > .25
    if thin_shell_hint:
        warnings.append("open_or_thin_shell: many boundary edges can indicate hair sheets or disconnected UV seams.")
    if valid_xyz.any() and bounds is None:
        warnings.append("bounds_unit_overflow: bounds exceed the representable range in meters.")
    return dict(source_path=mesh.source_path, source_format=mesh.source_format, source_up_axis=mesh.source_up_axis,
                parts=mesh.part_names, has_uvs=bool(uv_count),
                meters_per_unit=mesh.meters_per_unit, uv_v_origin=mesh.uv_v_origin,
                vertex_count=len(mesh.positions), triangle_count=len(mesh.indices), material_count=len(mesh.materials),
                texture_count=len(mesh.textures), non_finite_vertex_count=int(np.count_nonzero(~valid_xyz)),
                non_finite_triangle_count=nonfinite_count, degenerate_triangle_count=int(degenerate.sum()),
                bounds_m=bounds, estimated_height_m=height_m, uv_triangle_count=uv_count,
                uv_coverage=uv_count / len(mesh.indices), has_vertex_colors=bool(has_colors),
                boundary_ratio=boundary_ratio, thin_shell_hint=thin_shell_hint, warnings=warnings, **topology)
