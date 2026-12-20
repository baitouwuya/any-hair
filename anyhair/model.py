"""Canonical mesh data and the boundary to the addon's native bindings."""

from __future__ import annotations

from collections.abc import Mapping
import ctypes as C
from dataclasses import dataclass, field, replace, fields
from enum import IntEnum
import json
import math
import operator
import os
from pathlib import Path
import re
import shutil
import sys

import numpy as np

from . import _addon_directory, _PACKAGE_DIR, _REPO_ADDON, import_addon_core


class ExitCode(IntEnum):
    OK = 0
    USAGE = 2
    INPUT = 3
    NATIVE_ABI = 4
    SOLVE = 5
    EXPORT = 6
    BACKEND_UNAVAILABLE = 7


class CliError(Exception):
    """A stable error code and a machine-readable explanation for CLI callers."""

    def __init__(self, code: str, exit_code: ExitCode, message: str, *, hint: str | None = None,
                 details: Mapping | None = None, native_status: int | None = None,
                 native_error: str | None = None):
        super().__init__(message)
        self.code = code
        self.exit_code = ExitCode(exit_code)
        self.message = message
        self.hint = hint
        self.details = dict(details) if details is not None else {}
        self.native_status = native_status
        self.native_error = native_error

    def to_dict(self) -> dict:
        result = dict(code=self.code, exit_code=int(self.exit_code), message=self.message,
                      hint=self.hint, details=self.details)
        if self.native_status is not None:
            result.update(native_status=self.native_status, native_error=self.native_error)
        return result


# Values of MtgTextureEncoding, MtgTextureRowOrder and MtgTextureWrap in the C header.
_TEXTURE_ENCODINGS = {"linear": 0, "srgb": 1, "normal_gl": 2}
_ROW_ORDERS = {"bottom": 0, "top": 1}
_WRAPS = {"repeat": 0, "clamp": 1, "mirror": 2, "clip": 3}
_MAX_INDEX = int(np.iinfo(np.int32).max)


def _mesh_error(message: str, code: str = "invalid_mesh") -> CliError:
    return CliError(code, ExitCode.INPUT, message, hint="Check the mesh and its attributes before solving.")


def _parameter_error(message: str) -> CliError:
    return CliError("invalid_parameter", ExitCode.USAGE, message, hint="Check the parameter name, type and range.")


def _dense(values, dtype) -> np.ndarray:
    return np.require(values, dtype=dtype, requirements=("C", "A"))


def _srgb_to_linear(rgb):
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def _domain(values, shape, dtype, name):
    if values is None:
        return None
    result = _dense(values, dtype)
    if result.shape != shape:
        raise _mesh_error(f"{name} needs shape {shape}, got {result.shape}.")
    return result


@dataclass
class TextureData:
    width: int
    height: int
    rgba: np.ndarray
    encoding: str = "srgb"
    name: str = ""
    row_order: str = "top"
    wrap_u: str = "repeat"
    wrap_v: str = "repeat"

    def __post_init__(self):
        try:
            self.width, self.height = operator.index(self.width), operator.index(self.height)
        except TypeError as exc:
            raise _mesh_error('Texture dimensions must be integers.', 'invalid_texture') from exc
        pixels = np.asarray(self.rgba)
        if (not 0 < self.width <= 0xFFFFFFFF or not 0 < self.height <= 0xFFFFFFFF
                or pixels.shape != (self.height, self.width, 4)
                or pixels.dtype.kind != "f" and pixels.dtype != np.uint8):
            raise _mesh_error(f"{self.name or 'Texture'} needs positive dimensions and RGBA8 or RGBA32F pixels.",
                              "invalid_texture")
        if (self.encoding not in _TEXTURE_ENCODINGS or self.row_order not in _ROW_ORDERS
                or self.wrap_u not in _WRAPS or self.wrap_v not in _WRAPS):
            raise _mesh_error(f"Invalid encoding, row order or wrap mode for {self.name or 'texture'}.",
                              "invalid_texture")
        self.rgba = _dense(pixels, np.uint8 if pixels.dtype == np.uint8 else np.float32)
        if self.rgba.dtype == np.float32 and (
            not np.isfinite(self.rgba).all()
            or self.encoding != "linear" and (self.rgba.min() < 0 or self.rgba.max() > 1)
        ):
            raise _mesh_error(f"Invalid pixel values in {self.name or 'texture'}.", "invalid_texture")


@dataclass
class MaterialData:
    name: str = ""
    base_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    base_color_texture_idx: int | None = None
    normal_texture_idx: int | None = None
    base_color_alpha: float = 1.0
    normal_scale: float = 1.0

    def __post_init__(self):
        self.base_color = tuple(float(value) for value in self.base_color)
        if (len(self.base_color) != 3 or not all(math.isfinite(x) and x >= 0 for x in self.base_color)
                or not 0 <= self.base_color_alpha <= 1 or not math.isfinite(self.normal_scale)):
            raise _mesh_error(f"Invalid color or normal scale for material {self.name!r}.", "invalid_material")


@dataclass
class MeshData:
    """Aligned arrays in right-handed, +Z-up world space. Corner UVs use +V up.

    A validity mask is needed only when an attribute is absent on some corners.
    Source axis records the mesh's pre-conversion basis. Unit scale does not change XYZ.
    Positions retain float64 precision until native marshalling.
    """

    positions: np.ndarray
    indices: np.ndarray
    corner_uvs: np.ndarray | None = None
    corner_colors: np.ndarray | None = None
    tri_material_indices: np.ndarray | None = None
    materials: list[MaterialData] = field(default_factory=list)
    textures: list[TextureData] = field(default_factory=list)
    source_format: str = "array"
    source_up_axis: str = "z"
    meters_per_unit: float = 1.0
    uv_v_origin: str = "bottom"
    warnings: list[str] = field(default_factory=list)
    source_path: str = ""
    normal_corner_uvs: np.ndarray | None = None
    corner_uv_valid: np.ndarray | None = None
    normal_corner_uv_valid: np.ndarray | None = None
    corner_color_valid: np.ndarray | None = None
    part_names: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.positions = _dense(self.positions, np.float64)
        indices = np.asarray(self.indices)
        if self.positions.ndim != 2 or self.positions.shape[1] != 3 or len(self.positions) < 3:
            raise _mesh_error("Positions need shape (N, 3) with at least three vertices.")
        if indices.ndim != 2 or indices.shape[1] != 3 or not len(indices) or indices.dtype.kind not in "iu":
            raise _mesh_error("Indices need shape (T, 3) with at least one integer triangle.")
        corner_count = indices.size
        if max(len(self.positions), corner_count, len(self.materials)) > _MAX_INDEX:
            raise _mesh_error("Mesh exceeds the native signed index limit.", "mesh_limit_exceeded")
        if indices.min() < 0 or indices.max() >= len(self.positions):
            raise _mesh_error("Triangle index is outside the vertex array.")
        self.indices = _dense(indices, np.uint32)
        try:
            self.meters_per_unit = float(self.meters_per_unit)
        except (ValueError, TypeError, OverflowError) as exc:
            raise _parameter_error("meters_per_unit must be positive and finite.") from exc
        if not math.isfinite(self.meters_per_unit) or self.meters_per_unit <= 0:
            raise _parameter_error("meters_per_unit must be positive and finite.")
        if self.uv_v_origin != "bottom" or self.source_up_axis not in {"y", "z"}:
            raise _mesh_error("Canonical mesh UVs need a bottom origin and source_up_axis must be y or z.")
        for attr, mask, width in (
            ("corner_uvs", "corner_uv_valid", 2),
            ("normal_corner_uvs", "normal_corner_uv_valid", 2),
            ("corner_colors", "corner_color_valid", 3),
        ):
            values = _domain(getattr(self, attr), (corner_count, width), np.float32, attr)
            valid = _domain(getattr(self, mask), (corner_count,), np.bool_, mask)
            if values is None and valid is not None:
                raise _mesh_error(f"{mask} requires {attr}.")
            setattr(self, attr, values)
            setattr(self, mask, valid)
        if self.tri_material_indices is not None:
            slots = np.asarray(self.tri_material_indices)
            if (slots.shape != (len(indices),) or slots.dtype.kind not in "iu" or not self.materials
                    or slots.min() < -1 or slots.max() >= len(self.materials)):
                raise _mesh_error("Material slots must be one valid material index or -1 per triangle.")
            self.tri_material_indices = _dense(slots, np.int32)
        elif len(self.materials) > 1:
            raise _mesh_error("Multiple materials require one material slot per triangle.")
        for material in self.materials:
            for slot, is_normal in ((material.base_color_texture_idx, False), (material.normal_texture_idx, True)):
                if slot is None:
                    continue
                if not 0 <= operator.index(slot) < len(self.textures):
                    raise _mesh_error(f"Material {material.name!r} references an invalid texture index.")
                if (self.textures[slot].encoding == "normal_gl") != is_normal:
                    raise _mesh_error(f"Texture encoding does not match its use in {material.name!r}.")


@dataclass
class ScalpMeshData:
    """An explicit root surface. A collision-only head uses MeshData directly."""

    mesh: MeshData
    tri_mask: np.ndarray | None = None
    flip_normals: bool = False
    require_uv: bool = True

    def __post_init__(self):
        selected = slice(None)
        if self.tri_mask is not None:
            mask = np.asarray(self.tri_mask)
            if (mask.shape != (len(self.mesh.indices),) or mask.dtype.kind not in "biu"
                    or np.any((mask != 0) & (mask != 1)) or not mask.any()):
                raise _mesh_error("The scalp mask must have one 0 or 1 per triangle and select at least one face.",
                                  "invalid_scalp_mask")
            self.tri_mask = _dense(mask, np.uint8)
            selected = self.tri_mask.astype(bool)
        if not self.require_uv:
            return  # Facial binding can generate its own chart.
        uv = self.mesh.corner_uvs
        valid = self.mesh.corner_uv_valid
        if uv is None or valid is not None and not valid.reshape(-1, 3)[selected].all():
            raise _mesh_error("Each selected scalp triangle needs three UV corners.", "scalp_uv_required")
        uv = uv.reshape(-1, 3, 2)[selected].astype(np.float64)
        ab, ac = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        if not np.isfinite(uv).all() or np.any(ab[:, 0] * ac[:, 1] == ab[:, 1] * ac[:, 0]):
            raise _mesh_error("Selected scalp triangles need finite, nonzero-area UVs.", "invalid_scalp_uv")


@dataclass
class GroomResult:
    """Owned arrays indexed by ABI field name, with world positions in float64."""

    curves: dict[str, np.ndarray]
    points: dict[str, np.ndarray]
    scalp: dict[str, np.ndarray]
    stats: dict
    frame: dict
    warnings: list[str]
    timings: dict[str, float]
    meters_per_unit: float
    abi_version: int

    @property
    def curve_count(self) -> int:
        return len(self.curves["offsets"]) - 1

    @property
    def point_count(self) -> int:
        return len(self.points["positions_xyz"])


@dataclass
class CardsResult:
    """Owned mesh, face-corner streams, atlas planes and optional motion rig."""

    vertices: np.ndarray
    normals: np.ndarray
    colors: np.ndarray
    indices: np.ndarray
    card_ranges: np.ndarray
    atlas_planes: dict[int, dict]
    stats: dict
    frame: dict
    warnings: list[str]
    timings: dict[str, float]
    tangents: np.ndarray | None = None
    uvs: np.ndarray | None = None
    quads: np.ndarray | None = None
    index_uv: np.ndarray | None = None
    quad_index_uv: np.ndarray | None = None
    tiles: np.ndarray | None = None
    motion_rig: dict | None = None


def find_native_library(explicit_path=None) -> Path:
    """Resolve an explicit override, checkout binary, or packaged binary in that order."""
    requested = explicit_path if explicit_path is not None else os.environ.get("ANYHAIR_NATIVE_LIB")
    if requested is not None:
        candidates = [Path(requested).expanduser()]
    else:
        native_name = {"win32": "any_hair_core.dll", "darwin": "libany_hair_core.dylib",
                       "linux": "libany_hair_core.so"}.get(sys.platform)
        if native_name is None:
            raise CliError("unsupported_native_platform", ExitCode.NATIVE_ABI,
                           f"No native library naming convention for {sys.platform}.",
                           hint="Pass an absolute shared library path with --native-lib.")
        # The bridge remains usable with an externally installed copy of the addon.
        try:
            addon = _addon_directory()
        except CliError:
            if os.environ.get("ANYHAIR_ADDON_DIR"):
                raise
            addon = _REPO_ADDON
        candidates = list(dict.fromkeys((addon / "bin" / native_name, _REPO_ADDON / "bin" / native_name,
                                         _PACKAGE_DIR / "bin" / native_name, _PACKAGE_DIR / native_name)))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise CliError("native_library_not_found", ExitCode.NATIVE_ABI, "Cannot find the AnyHair native library.",
                   hint="Set --native-lib or ANYHAIR_NATIVE_LIB, or run python build.py --native-only from the repository.",
                   details={"searched": [str(path) for path in candidates]})


def find_blender_executable(explicit_path=None) -> Path | None:
    """Explicit overrides are authoritative. Return None for a missing executable."""
    requested = explicit_path if explicit_path is not None else os.environ.get("ANYHAIR_BLENDER")
    if requested is not None:
        path = Path(requested).expanduser()
        return path.resolve() if path.is_file() and os.access(path, os.X_OK) else None
    on_windows = sys.platform == "win32"
    found = shutil.which("blender.exe" if on_windows else "blender")
    if found:
        return Path(found).resolve()
    if on_windows:
        programs = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        roots = (programs / "Blender Foundation", Path(r"C:\Programs\Blender"))
        candidates = [root / "blender.exe" for root in roots]
        for root in roots:
            candidates.extend(sorted(root.glob("[Bb]lender*/blender.exe"), reverse=True))
    elif sys.platform == "darwin":
        candidates = [parent / "Blender.app/Contents/MacOS/Blender"
                      for parent in (Path("/Applications"), Path.home() / "Applications")]
    else:
        candidates = [Path(path) for path in ("/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender",
                                             "/opt/blender/blender")]
    return next((path.resolve() for path in candidates if path.is_file() and os.access(path, os.X_OK)), None)


def _load_native(native_lib, cards_version=None):
    path = find_native_library(native_lib)
    try:
        bridge = import_addon_core("native_bridge")
        bridge.verify_layout()
        if cards_version == 2:
            bridge.verify_card_layout()
            bridge.verify_card_v2_layout()
            lib = bridge.load_cards_v2_library(path)
        elif cards_version == 1:
            bridge.verify_card_layout()
            lib = bridge.load_cards_library(path)
        else:
            lib = bridge.load_library(path)
    except (OSError, ImportError, AttributeError, RuntimeError) as exc:
        raise CliError("native_library_incompatible", ExitCode.NATIVE_ABI,
                       f"Cannot load the AnyHair native library: {exc}",
                       hint="Use the native library built for this addon and platform, with its runtime libraries beside it.",
                       details={"path": str(path)}) from exc
    return bridge, lib, path


def _float_pixels(texture: TextureData) -> np.ndarray:
    if texture.rgba.dtype == np.uint8:
        return texture.rgba.astype(np.float32) / np.float32(255)
    return texture.rgba


def _scaled_texture(texture, factor, normal_scale):
    pixels = _float_pixels(texture)
    encoding = texture.encoding
    if factor != (1., 1., 1.):
        # The C ABI treats texture samples as absolute color. Apply the linear
        # material factor here so it is neither discarded nor applied to sRGB bytes.
        pixels = pixels.copy()
        rgb = pixels[..., :3]
        if encoding == "srgb":
            rgb[:] = _srgb_to_linear(rgb)
        rgb *= factor
        encoding = "linear"
    if normal_scale != 1.:
        pixels = pixels.copy()
        normals = pixels[..., :3].astype(np.float64) * 2 - 1
        normals[..., :2] *= normal_scale
        length = np.linalg.norm(normals, axis=-1, keepdims=True)
        np.divide(normals, length, out=normals, where=length > 0)
        pixels[..., :3] = normals * .5 + .5
    return pixels, _TEXTURE_ENCODINGS[encoding]


def _marshal_mesh(mesh: MeshData, bridge, *, role="source", fallback_color=None, origin=None):
    """Pin the complete input allocation graph on the descriptor for one synchronous call."""
    with np.errstate(over="ignore", invalid="ignore"):
        if origin is None:
            xyz = _dense(mesh.positions, np.float32)
        else:
            # Subtract in float64 and write directly into the ABI buffer.
            xyz = np.empty(mesh.positions.shape, dtype=np.float32)
            np.subtract(mesh.positions, origin, out=xyz, dtype=np.float64)
    if not np.isfinite(xyz).all():
        raise _mesh_error(f"The {role} mesh has non-finite vertex coordinates in native space.")
    desc = bridge.MtgInputMesh(struct_size=C.sizeof(bridge.MtgInputMesh), abi_version=bridge.MTG_ABI_VERSION,
                               vertex_count=len(mesh.positions), triangle_count=len(mesh.indices))
    owners = desc._buffers = []

    def pointer(array, kind):
        owners.append(array)
        return array.ctypes.data_as(kind)

    desc.positions_xyz = pointer(xyz, bridge.PF)
    desc.triangle_indices = pointer(mesh.indices.view(np.int32), bridge.PI)
    if role == "head":
        return desc
    if mesh.corner_uvs is not None:
        desc.triangle_uv = pointer(mesh.corner_uvs, bridge.PF)
    if role == "scalp":
        # The native explicit scalp validator examines UVs only on selected faces.
        return desc
    if mesh.normal_corner_uvs is not None:
        desc.normal_triangle_uv = pointer(mesh.normal_corner_uvs, bridge.PF)
    for uv in (mesh.corner_uvs, mesh.normal_corner_uvs):
        if uv is not None and not np.isfinite(uv).all():
            raise _mesh_error("Texture UVs must be finite before solving.")

    apply_factor = mesh.source_format in {"glb", "gltf"}
    slots = mesh.tri_material_indices
    materials = list(mesh.materials)
    normal_valid = mesh.normal_corner_uv_valid if mesh.normal_corner_uvs is not None else mesh.corner_uv_valid
    if materials and (mesh.corner_uv_valid is not None or normal_valid is not None):
        # UVs are globally present or absent in the ABI. Strip the texture from
        # material variants assigned to faces without a complete UV triplet.
        slots = slots.copy() if slots is not None else np.zeros(len(mesh.indices), dtype=np.int32)
        original = slots.copy()
        for index, material in enumerate(mesh.materials):
            faces = np.flatnonzero(original == index)
            missing_base = np.zeros(len(faces), dtype=np.bool_)
            missing_normal = missing_base.copy()
            if material.base_color_texture_idx is not None and mesh.corner_uv_valid is not None:
                missing_base = ~mesh.corner_uv_valid.reshape(-1, 3)[faces].all(axis=1)
            if material.normal_texture_idx is not None and normal_valid is not None:
                missing_normal = ~normal_valid.reshape(-1, 3)[faces].all(axis=1)
            for mask, base, normal in ((missing_base & ~missing_normal, None, material.normal_texture_idx),
                                       (missing_normal & ~missing_base, material.base_color_texture_idx, None),
                                       (missing_base & missing_normal, None, None)):
                if mask.any():
                    slots[faces[mask]] = len(materials)
                    materials.append(replace(material, base_color_texture_idx=base, normal_texture_idx=normal))

    if mesh.corner_colors is not None:
        rgba = np.ones((mesh.indices.size, 4), dtype=np.float32)
        rgb = rgba.reshape(-1, 3, 4)[..., :3]
        rgb[:] = mesh.corner_colors.reshape(-1, 3, 3)
        valid = mesh.corner_color_valid
        if valid is not None:
            valid = valid.reshape(-1, 3)
            rgb[~valid] = fallback_color
        if materials:
            # COLOR_0 has a linear RGB domain. In glTF it modulates the factor
            # when the color comes from the color attribute instead of a texture.
            for index, material in enumerate(materials):
                rows = slice(None) if slots is None else slots == index
                if valid is not None:
                    colors = rgb[rows]
                    colors[~valid[rows]] = 1.
                    rgb[rows] = colors
                if apply_factor:
                    rgb[rows] *= material.base_color
                elif valid is not None:
                    colors = rgb[rows]
                    colors[~valid[rows]] = material.base_color
                    rgb[rows] = colors
        if not np.isfinite(rgba).all():
            raise _mesh_error("Vertex colors must be finite before solving.")
        desc.color_domain = 2  # MTG_COLOR_CORNER
        desc.colors_rgba = pointer(rgba, bridge.PF)

    if materials:
        views = {}

        def texture_view(index, *, factor=(1., 1., 1.), normal_scale=1.):
            if index is None:
                return None
            key = (index, factor, normal_scale)
            if key not in views:
                texture = mesh.textures[index]
                pixels, encoding = _scaled_texture(texture, factor, normal_scale)
                view = bridge.MtgTextureView(
                    C.sizeof(bridge.MtgTextureView), texture.width, texture.height, _ROW_ORDERS[texture.row_order],
                    pixels.strides[0], pixels.nbytes, pointer(pixels, bridge.PF), encoding,
                    _WRAPS[texture.wrap_u], _WRAPS[texture.wrap_v], 0,
                )
                owners.append(view)
                views[key] = C.pointer(view)
            return views[key]

        array = (bridge.MtgMaterialView * len(materials))()
        owners.append(array)
        for view, material in zip(array, materials):
            view.base_color_linear_rgb[:] = material.base_color
            if material.base_color_texture_idx is not None:
                factor = material.base_color if apply_factor else (1., 1., 1.)
                view.base_color = texture_view(material.base_color_texture_idx, factor=factor)
            if material.normal_texture_idx is not None:
                view.normal_gl = texture_view(material.normal_texture_idx, normal_scale=material.normal_scale)
        desc.material_count = len(materials)
        desc.materials = array
        if slots is not None:
            desc.triangle_material_slot = pointer(slots, bridge.PI)
    return desc


def _u32(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise _parameter_error(f"{name} must be an integer.")
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise _parameter_error(f"{name} must be an integer.") from exc
    if not 0 <= value <= 0xFFFFFFFF:
        raise _parameter_error(f"{name} must fit uint32.")
    return value


def _positive_units(source: MeshData, auxiliary: MeshData, role: str) -> None:
    if source.meters_per_unit != auxiliary.meters_per_unit:
        raise CliError("auxiliary_unit_mismatch", ExitCode.INPUT,
                       f"The source and {role} use different meters_per_unit values.",
                       hint="Normalize source and auxiliary coordinates to the same world space and units.")


def _solve_config(mesh, config, head, bridge, *, cards_v2=False, origin=None):
    types = import_addon_core("types")
    if isinstance(config, bridge.MtgSolveConfig):
        if config.struct_size != C.sizeof(type(config)) or config.abi_version != bridge.MTG_ABI_VERSION:
            raise CliError("native_config_layout_mismatch", ExitCode.NATIVE_ABI, "Invalid MtgSolveConfig header.")
        if config.head_mesh:
            raise _parameter_error("Pass an owned head mesh using head= rather than a ctypes pointer.")
        native = bridge.MtgSolveConfig.from_buffer_copy(config)
        if native.meters_per_world_unit != mesh.meters_per_unit:
            raise _parameter_error("Native config meters_per_world_unit must match mesh.meters_per_unit.")
    else:
        options = types.GroomConfig() if config is None else config
        enums = {"front_axis": bridge.FRONTS, "parting_mode": types.PARTING_MODE_VALUES,
                 "flow_precision": ("AUTO", *types.FLOW_PRECISION_VALUES)}
        integers = ("seed", "strand_count", "max_macro_locks", "thread_count")
        reals = ("root_radius_mm", "tip_radius_mm", "volume_loft", "scalp_inset_ratio",
                 "head_clearance_mm", "depth_step_mm")
        if isinstance(options, Mapping):
            overrides = dict(options)
            if "points_per_curve" in overrides:
                if "points_per_strand" in overrides:
                    raise _parameter_error("Use one of points_per_curve and points_per_strand.")
                overrides["points_per_strand"] = overrides.pop("points_per_curve")
            # Look-dev values travel with CLI plans but never enter the fixed native ABI.
            dataclass_keys = {item.name for item in fields(types.GroomConfig)}
            if overrides.keys() - dataclass_keys:
                raise _parameter_error(f"Unknown standalone groom options: {sorted(overrides.keys() - dataclass_keys)}.")
            if "hair_style_preset" in overrides and overrides["hair_style_preset"] not in import_addon_core("presets").HEAD_PRESETS:
                raise _parameter_error("Invalid hair_style_preset.")
            if "strand_count" in overrides:
                overrides.setdefault("auto_budget", False)
            options = types.GroomConfig(**overrides)
        if not isinstance(options, types.GroomConfig):
            raise _parameter_error("Expected GroomConfig or a mapping of standalone groom options.")
        try:
            values = {key: choices.index(getattr(options, key)) for key, choices in enums.items()}
            values.update({key: _u32(getattr(options, key), key) for key in integers})
            values.update({key: float(getattr(options, key)) for key in reals})
            root_color = tuple(float(value) for value in options.root_color)
        except (TypeError, ValueError, OverflowError) as exc:
            raise _parameter_error("Invalid groom enum, color or physical parameter.") from exc
        if (len(root_color) != 3 or not all(0 <= x <= 1 for x in root_color)
                or not all(math.isfinite(values[key]) and abs(values[key]) <= np.finfo(np.float32).max for key in reals)
                or not values["root_radius_mm"] >= values["tip_radius_mm"] > 0
                or not .3 <= values["volume_loft"] <= 2 or not 0 <= values["scalp_inset_ratio"] < 1
                or values["head_clearance_mm"] < 0 or values["depth_step_mm"] <= 0
                or not isinstance(options.auto_budget, bool)):
            raise _parameter_error("Groom color, physical parameters or auto_budget are out of range.")
        values["points_per_curve"] = _u32(options.points_per_strand, "points_per_strand")
        if options.auto_budget:
            values["strand_count"] = 0
        if cards_v2:
            values.update(strand_count=0, points_per_curve=0, max_macro_locks=0)
        elif values["points_per_curve"] in (1, 2):
            raise _parameter_error("points_per_strand must be zero or at least three.")
        native = bridge.MtgSolveConfig(C.sizeof(bridge.MtgSolveConfig), bridge.MTG_ABI_VERSION, **values,
                                       meters_per_world_unit=mesh.meters_per_unit, fallback_color_linear_rgb=root_color)
    if head is not None:
        _positive_units(mesh, head, "head")
        native._head = _marshal_mesh(head, bridge, role="head", origin=origin)
        native.head_mesh = C.pointer(native._head)
    return native


def _scalp_input(mesh, scalp, bridge, *, origin=None, facial=False):
    if scalp is None:
        return None
    if isinstance(scalp, MeshData) and not facial:
        scalp = ScalpMeshData(scalp)
    if isinstance(scalp, ScalpMeshData):
        if not facial and not scalp.require_uv:
            raise _parameter_error("Only facial binding supports a UV-optional scalp.")
        surface, mask, flip = scalp.mesh, scalp.tri_mask, scalp.flip_normals
    elif facial and isinstance(scalp, MeshData):
        # Facial binding generates a chart when authored UVs are absent.
        surface, mask, flip = scalp, None, False
    else:
        raise _parameter_error("Expected ScalpMeshData or a mesh with authored scalp UVs.")
    _positive_units(mesh, surface, "scalp")
    desc = _marshal_mesh(surface, bridge, role="scalp", origin=origin)
    native = bridge.MtgScalpInputV1(
        C.sizeof(bridge.MtgScalpInputV1), bridge.MTG_SCALP_INPUT_V1_VERSION, C.pointer(desc),
        0 if mask is None else mask.size,
        bridge.MTG_SCALP_FLAG_FLIP_NORMALS if flip else 0,
        None if mask is None else mask.ctypes.data_as(C.POINTER(C.c_uint8)),
    )
    native._buffers = (desc, mask)
    return native


# Public CLI spellings map to the addon's GroomConfig, never to ABI numbers.
FACIAL_AXES = {f"{sign}{axis}": f"{prefix}_{axis.upper()}"
               for axis in "xyz" for sign, prefix in (("+", "POS"), ("-", "NEG"))}
FACIAL_ENUMS = {
    "facial_preset": {"stubble": "STUBBLE", "scruffy": "SCRUFFY", "short": "SHORT_BEARD",
                      "full": "FULL_BEARD", "long": "LONG_BEARD"},
    "facial_forward_axis": {"auto": "AUTO", **FACIAL_AXES},
    "facial_up_axis": FACIAL_AXES,
    "facial_topology": {"auto": "AUTO", "open": "OPEN_SHELL", "closed": "CLOSED_VOLUME"},
}
FACIAL_FIELDS = {
    "facial_topology": "facial_topology_mode", "facial_launch_angle": "facial_launch_angle_deg",
    "facial_mouth_setback": "facial_mouth_setback_mm",
    **{f"facial_{name}": f"facial_{name}_strength" for name in ("clump", "frizz", "curl")},
}


def _facial_config(config, meters_per_unit, *, base=None, collider=None):
    """Use the same addon validation and descriptor for planning and solving."""
    types = import_addon_core("types")
    bridge = import_addon_core("native_bridge")
    try:
        if isinstance(config, Mapping):
            values = {FACIAL_FIELDS.get(k, k): FACIAL_ENUMS[k][v] if k in FACIAL_ENUMS else v
                      for k, v in config.items() if k != "groom_mode"}
            if "strand_count" in values:
                values.setdefault("auto_budget", False)
            config = types.GroomConfig(groom_mode="FACIAL_HAIR", **values)
        return bridge.make_facial_config(config, meters_per_unit, base=base, collider=collider)
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise _parameter_error(f"Invalid facial groom settings: {exc}") from exc


def _solve_failure(status: int, native_error: str) -> CliError:
    hints = {
        3: "Reduce the mesh, strand, or atlas budget and retry.",
        4: "Set an explicit front axis in canonical +Z-up space.",
        5: "Inspect mesh orientation, winding, and scalp coverage.",
        6: "Reduce the strand, point, or atlas budget, or free memory and retry.",
    }
    return CliError("native_solve_failed", ExitCode.SOLVE, native_error or f"Native solve returned status {status}.",
                    hint=hints.get(status, "Check the input mesh and solve parameters."),
                    native_status=status, native_error=native_error)


def _frame_dict(frame):
    fields = {name: getattr(frame, name) for name, _ in type(frame)._fields_}
    fields['origin_world'] = tuple(fields['origin_world'])
    return fields


# Skip unused streams for bare geometry exports. A Blender scene also needs parent_point_u.
_LEAN_OMIT_POINT_FIELDS = frozenset({"ribbon_spread_xyz", "ribbon_normal_xyz", "ribbon_finish",
                                    "flyaway_gain", "parent_point_u"})


def _solve_origin(mesh):
    """Use one float64 anchor for hair, collision and binding geometry."""
    if not np.isfinite(mesh.positions).all():
        raise _mesh_error("The source mesh has non-finite vertex coordinates.")
    return mesh.positions.min(axis=0) * .5 + mesh.positions.max(axis=0) * .5


def solve_groom_mesh(mesh: MeshData, config=None, scalp: ScalpMeshData | MeshData | None = None,
                     native_lib=None, *, head: MeshData | None = None, full_fields: bool = True) -> GroomResult:
    """Solve to owned world-space arrays. Pass full_fields=False for bare (non-Blender) exports."""
    bridge, lib, _ = _load_native(native_lib)
    origin = _solve_origin(mesh)
    mode = config.get("groom_mode", "head") if isinstance(config, Mapping) else getattr(config, "groom_mode", "HEAD_HAIR")
    facial = mode in ("facial", "beard", "FACIAL_HAIR")
    scalp_arg = _scalp_input(mesh, scalp, bridge, origin=origin, facial=facial)
    if facial:
        solve_facial = getattr(lib, "mtg_solve_facial_groom_v1", None)
        if solve_facial is None:
            raise CliError("native_facial_export_missing", ExitCode.NATIVE_ABI,
                           "The native library lacks mtg_solve_facial_groom_v1.")
        collider = None
        if head is not None:
            _positive_units(mesh, head, "collider")
            collider = _marshal_mesh(head, bridge, role="head", origin=origin)
        cfg = _facial_config(config, mesh.meters_per_unit, base=scalp_arg, collider=collider)
        fallback = import_addon_core("types").GroomConfig.root_color
    else:
        if isinstance(config, Mapping) and mode == "head" and "groom_mode" in config:
            config = dict(config)
            del config["groom_mode"]
        cfg = _solve_config(mesh, config, head, bridge, origin=origin)
        fallback = cfg.fallback_color_linear_rgb
    source = _marshal_mesh(mesh, bridge, fallback_color=fallback, origin=origin)
    out = bridge.MtgOutputGroom(C.sizeof(bridge.MtgOutputGroom), bridge.MTG_ABI_VERSION)
    try:
        if facial:
            status = solve_facial(C.byref(source), C.byref(cfg), C.byref(out))
        elif scalp_arg is None:
            status = lib.mtg_solve_groom(C.byref(source), C.byref(cfg), C.byref(out))
        else:
            try:
                solve_ex = lib.mtg_solve_groom_ex
            except AttributeError as exc:
                raise CliError("native_scalp_export_missing", ExitCode.NATIVE_ABI,
                               "The native library lacks mtg_solve_groom_ex.",
                               hint="Install the current AnyHair library to use explicit scalp binding.") from exc
            status = solve_ex(C.byref(source), C.byref(cfg), C.byref(scalp_arg), C.byref(out))
        if status:
            raise _solve_failure(status, lib.mtg_last_error().decode("utf-8", "replace"))

        if not out.owner or not out.stats_json:
            raise CliError("invalid_native_result", ExitCode.NATIVE_ABI,
                           "Groom ABI success returned an incomplete owned result.")

        def world_positions(view):
            return np.add(view, origin, dtype=np.float64)

        def copy_fields(structure, count, formats, omit=()):
            arrays = {}
            for name, _ in type(structure)._fields_:
                if name in omit:
                    continue
                width = formats[name][2] if name in formats else 1
                size = count + 1 if name == "offsets" else count
                shape = (size,) if width == 1 else (size, width)
                view = bridge._view(getattr(structure, name), size, width).reshape(shape)
                arrays[name] = world_positions(view) if name == "positions_xyz" else view.copy()
            return arrays

        try:
            curves = copy_fields(out.curves, out.curve_count, bridge._CURVE_FORMAT)
            # Blender handles positions separately from its point attribute table.
            point_formats = {**bridge._POINT_FORMAT, "positions_xyz": ("position", "FLOAT_VECTOR", 3)}
            omit = () if full_fields else _LEAN_OMIT_POINT_FIELDS
            points = copy_fields(out.points, out.point_count, point_formats, omit)
            surface = out.scalp
            scalp_data = {
                "positions_xyz": world_positions(bridge._view(surface.positions_xyz, surface.vertex_count, 3)),
                "triangle_indices": bridge._view(surface.triangle_indices, surface.triangle_count, 3).copy(),
                "vertex_uv": bridge._view(surface.vertex_uv, surface.vertex_count, 2).copy(),
            }
            stats = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
            if facial and stats.get("solver_mode") != "facial":
                raise ValueError("Missing facial solver diagnostics")
            stats.update({key: getattr(out.stats, key) for key, _ in bridge.MtgSolveStats._fields_})
            # These diagnostics are positions. World lengths and directions stay unchanged.
            for key in ("cranial_center_world", "crown_parting_world", "updo_mount_world"):
                if key in stats and len(stats[key]):
                    stats[key] = world_positions(stats[key]).tolist()
            frame = _frame_dict(out.frame)
            if facial:
                # ABI 101's legacy frame substitutes +X for either Z direction.
                forward, up = stats.get("forward_axis"), stats.get("up_axis")
                if (any(type(axis) is not int or not 1 <= axis < len(bridge.FACIAL_AXES) for axis in (forward, up))
                        or (forward - 1) // 2 == (up - 1) // 2):
                    raise ValueError("Invalid facial orientation diagnostics")
                frame.update(front_axis=forward, forward_axis=forward, up_axis=up,
                             forward_axis_name=bridge.FACIAL_AXES[forward], up_axis_name=bridge.FACIAL_AXES[up])
            frame["origin_world"] = tuple(world_positions(frame["origin_world"]).tolist())
        except (ValueError, TypeError) as exc:
            raise CliError("invalid_native_result", ExitCode.NATIVE_ABI,
                           f"Groom solver returned an invalid result: {exc}") from exc
        return GroomResult(curves, points, scalp_data, stats, frame, list(mesh.warnings),
                           {key: value for key, value in stats.items() if key.endswith("_ms")},
                           mesh.meters_per_unit, out.abi_version)
    finally:
        lib.mtg_free_groom(C.byref(out))


def solve_cards_mesh(mesh: MeshData, config=None, scalp: ScalpMeshData | MeshData | None = None,
                     native_lib=None, abi_version=2, *, solve_config=None, head: MeshData | None = None) -> CardsResult:
    """Solve cards with a card options mapping or native card config, plus optional groom options."""
    if abi_version not in (1, 2):
        raise _parameter_error("Cards ABI version must be 1 or 2.")
    if abi_version == 1 and scalp is not None:
        raise _parameter_error("Explicit scalp binding requires Cards ABI v2.")
    bridge, _, path = _load_native(native_lib, abi_version)
    v2 = abi_version == 2
    structure = bridge.AhCardsV2Config if v2 else bridge.AhCardConfigV1
    make_config = bridge.make_card_v2_config if v2 else bridge.make_card_config
    if isinstance(config, structure):
        if config.struct_size != C.sizeof(structure) or config.abi_version != abi_version:
            raise CliError("native_config_layout_mismatch", ExitCode.NATIVE_ABI, "Invalid native cards config header.")
        if v2 and config.scalp:
            raise _parameter_error("Pass an owned scalp mesh using scalp= rather than a ctypes pointer.")
        card_config = structure.from_buffer_copy(config)
    elif config is None or isinstance(config, Mapping):
        options = {} if config is None else dict(config)
        ignored = {"struct_size", "abi_version", "reserved", "scalp"}
        fields = {key for key, _ in structure._fields_} - ignored
        if options.keys() - fields:
            raise _parameter_error(f"Unknown card options: {sorted(options.keys() - fields)}.")
        card_config = make_config(**{key: _u32(value, key) for key, value in options.items()})
    else:
        raise _parameter_error("Expected a native card config or a mapping of card options.")
    origin = _solve_origin(mesh) if v2 else None
    scalp_arg = _scalp_input(mesh, scalp, bridge, origin=origin)
    if scalp_arg is not None:
        card_config.scalp = C.pointer(scalp_arg)
    cfg = _solve_config(mesh, solve_config, head, bridge, cards_v2=v2, origin=origin)
    source = _marshal_mesh(mesh, bridge, fallback_color=cfg.fallback_color_linear_rgb, origin=origin)
    solve = bridge.solve_cards_v2 if v2 else bridge.solve_cards
    try:
        # The shared bridge copies vertices, faces, atlas and motion before its own finally/free.
        result = solve(source, cfg, card_config, library_path=path)
        if v2:
            bridge.restore_cards_world(result, origin)
    except (RuntimeError, ValueError) as exc:
        # Current ctypes card adapters expose nonzero C status through this documented message shape.
        failure = re.fullmatch(rf"ah_solve_cards_v{abi_version} returned (\d+): (.*)", str(exc), re.DOTALL)
        if failure:
            raise _solve_failure(int(failure[1]), failure[2]) from exc
        raise CliError("invalid_native_result", ExitCode.NATIVE_ABI, str(exc)) from exc
    stats = result.pop("metadata")
    frame = stats.pop("frame")
    stats.update(vertex_count=len(result["vertices"]), triangle_count=len(result["indices"]),
                 card_count=len(result["card_ranges"]), source_triangle_count=len(mesh.indices))
    return CardsResult(**result, stats=stats, frame=frame, warnings=list(mesh.warnings),
                       timings={key: value for key, value in stats.items() if key.endswith("_ms")})
