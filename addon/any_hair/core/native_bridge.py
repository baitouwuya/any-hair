"""ctypes contracts for the native groom and cards solvers. Importable without Blender."""
from __future__ import annotations

import ctypes as C
import json
import os
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import numpy as np

MTG_ABI_VERSION = 101
DESKTOP_EXPORTS = (
    'mtg_abi_version', 'mtg_last_error', 'mtg_free_groom', 'mtg_solve_groom', 'mtg_solve_groom_ex',
    'mtg_solve_groom_with_prior', 'mtg_resolve_canonical_frame', 'mtg_solve_facial_groom_v1',
    'ah_cards_abi_version', 'ah_cards_last_error', 'ah_solve_cards_v1', 'ah_free_cards_v1',
)
MTG_SCALP_INPUT_V1_VERSION = 1
MTG_SCALP_FLAG_FLIP_NORMALS = 1 << 0
MTG_FACIAL_GROOM_V1_VERSION = 1
MTG_FACIAL_PRESET_AUTO = 0
MTG_FACIAL_PRESET_STUBBLE = 1
MTG_FACIAL_PRESET_SHORT_BEARD = 2
MTG_FACIAL_PRESET_FULL_BEARD = 3
MTG_FACIAL_PRESET_LONG_BEARD = 4
MTG_FACIAL_AXIS_AUTO = 0
MTG_FACIAL_AXIS_POS_X = 1
MTG_FACIAL_AXIS_NEG_X = 2
MTG_FACIAL_AXIS_POS_Y = 3
MTG_FACIAL_AXIS_NEG_Y = 4
MTG_FACIAL_AXIS_POS_Z = 5
MTG_FACIAL_AXIS_NEG_Z = 6
MTG_FACIAL_FLAG_FORCE_OPEN_SHELL = 1 << 0
MTG_FACIAL_FLAG_FORCE_CLOSED_VOLUME = 1 << 1
MTG_FACIAL_FLAG_REQUIRE_EXPLICIT_FRONT = 1 << 2
ATTR_XPBD_BIND_U = 'xpbd_bind_u'
ATTR_FINISH_STRUCTURE = 'finish_structure'
U32, I32, U64, F32, F64 = C.c_uint32, C.c_int32, C.c_uint64, C.c_float, C.c_double
PF, PI = C.POINTER(F32), C.POINTER(I32)


class MtgTextureView(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("struct_size", U32),
        ("width", U32),
        ("height", U32),
        ("row_order", U32),
        ("row_stride_bytes", U64),
        ("byte_count", U64),
        ("pixels_rgba", PF),
        ("encoding", U32),
        ("wrap_u", U32),
        ("wrap_v", U32),
        ("reserved", U32),
    ]


class MtgMaterialView(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("base_color", C.POINTER(MtgTextureView)),
        ("normal_gl", C.POINTER(MtgTextureView)),
        ("base_color_linear_rgb", F32 * 3),
        ("reserved", U32),
    ]


class MtgInputMesh(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("struct_size", U32),
        ("abi_version", U32),
        ("vertex_count", U32),
        ("triangle_count", U32),
        ("positions_xyz", PF),
        ("triangle_indices", PI),
        ("triangle_uv", PF),
        ("normal_triangle_uv", PF),
        ("colors_rgba", PF),
        ("materials", C.POINTER(MtgMaterialView)),
        ("triangle_material_slot", PI),
        ("material_count", U32),
        ("color_domain", U32),
    ]


class MtgScalpInputV1(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("struct_size", U32),
        ("version", U32),
        ("mesh", C.POINTER(MtgInputMesh)),
        ("face_mask_count", U32),
        ("flags", U32),
        ("face_mask", C.POINTER(C.c_uint8)),
    ]


class MtgFacialGroomConfig(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("struct_size", U32), ("version", U32), ("preset", U32), ("flags", U32),
        ("guide_count", U32), ("render_count", U32), ("points_per_curve", U32), ("seed", U32),
        ("forward_axis", U32), ("up_axis", U32), ("auto_scale_normalize", U32), ("thread_count", U32),
        ("length_scale", F32), ("density_scale", F32), ("width_scale", F32), ("launch_angle_deg", F32),
        ("clump_strength", F32), ("frizz_strength", F32), ("curl_strength", F32), ("edge_feather", F32),
        ("mouth_setback", F32), ("manual_scale_mult", F32), ("reserved", U32 * 2),
        ("base_mesh", C.POINTER(MtgScalpInputV1)), ("collider_mesh", C.POINTER(MtgInputMesh)),
    ]


class MtgCanonicalFrameV1(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("origin_world", F64 * 3),
        ("world_units_per_canonical_unit", F64),
        ("resolved_front_axis", U32),
        ("head_center", F32 * 3),
        ("skull_radius", F32),
        ("crown_center", F32 * 3),
    ]


class MtgNeuralFlowPriorV1(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("struct_size", U32),
        ("flags", U32),
        ("face_count", U32),
        ("flow_min_confidence", F32),
        ("cut_threshold", F32),
        ("flow_blend_weight", F32),
        ("face_dir_canonical_xyz", PF),
        ("face_confidence", PF),
        ("halfedge_cut_prob", PF),
    ]


class MtgSolveConfig(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("struct_size", U32),
        ("abi_version", U32),
        ("front_axis", U32),
        ("parting_mode", U32),
        ("seed", U32),
        ("strand_count", U32),
        ("points_per_curve", U32),
        ("max_macro_locks", U32),
        ("thread_count", U32),
        ("flow_precision", U32),
        ("meters_per_world_unit", F64),
        ("root_radius_mm", F32),
        ("tip_radius_mm", F32),
        ("volume_loft", F32),
        ("scalp_inset_ratio", F32),
        ("head_clearance_mm", F32),
        ("depth_step_mm", F32),
        ("fallback_color_linear_rgb", F32 * 3),
        ("reserved", U32),
        ("head_mesh", C.POINTER(MtgInputMesh)),
    ]


class MtgCanonicalFrame(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("origin_world", F64 * 3),
        ("world_units_per_canonical_unit", F64),
        ("front_axis", U32),
        ("front_confidence", F32),
    ]


class MtgSolveStats(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("input_vertex_count", U32),
        ("input_triangle_count", U32),
        ("active_triangle_count", U32),
        ("degenerate_triangle_count", U32),
        ("cavity_triangle_count", U32),
        ("mannequin_triangle_count", U32),
        ("neck_plug_triangle_count", U32),
        ("accessory_triangle_count", U32),
        ("feature_count", U32),
        ("macro_lock_count", U32),
        ("guide_curve_count", U32),
        ("render_curve_count", U32),
        ("attached_curve_count", U32),
        ("posterior_undercoat_curve_count", U32),
        ("opened_ahoge_count", U32),
        ("crown_bridge_curve_count", U32),
        ("elapsed_ms", F64),
        ("analysis_ms", F64),
        ("flow_ms", F64),
        ("trace_emit_ms", F64),
        ("postpass_ms", F64),
        ("bake_pack_ms", F64),
        ("surface_support_p50_mm", F64),
        ("surface_support_p90_mm", F64),
    ]


class MtgScalpBuffers(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("vertex_count", U32),
        ("triangle_count", U32),
        ("positions_xyz", PF),
        ("triangle_indices", PI),
        ("vertex_uv", PF),
    ]


class MtgCurveBuffers(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("offsets", PI),
        ("root_uv", PF),
        ("root_triangle", PI),
        ("root_barycentric", PF),
        ("groom_guide", PI),
        ("lock_id", PI),
        ("parent_lock_id", PI),
        ("parent_u", PF),
        ("guide_curve_index", PI),
        ("volume_layer", PI),
        ("volume_depth", PF),
        ("feather_tip", C.POINTER(C.c_uint8)),
        ("density_key", PF),
        ("flyaway_key", PF),
        ("source_component", PI),
        ("attachment_component", PI),
        ("foreground_tier", PI),
        ("updo_region", PI),
        ("braid_bundle", PI),
        ("scalp_gather_end", PI),
    ]


class MtgPointBuffers(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("positions_xyz", PF),
        ("radius", PF),
        ("source_color_rgba", PF),
        ("clump_offset_xyz", PF),
        ("finish_allowance", PF),
        ("ombre_factor", PF),
        ("ribbon_spread_xyz", PF),
        ("ribbon_finish", PF),
        ("ribbon_normal_xyz", PF),
        ("outward_allowance", PF),
        ("flyaway_gain", PF),
        ("volume_depth", PF),
        ("inner_ao", PF),
        ("surf_normal_xyz", PF),
        ("cav_eligible", PF),
        ("cav_3q", PF),
        ("parent_point_u", PF),
        ("xpbd_bind_u", PF),
    ]


class MtgOutputGroom(C.Structure):
    _pack_ = 8
    _fields_ = [
        ("struct_size", U32),
        ("abi_version", U32),
        ("curve_count", U32),
        ("point_count", U32),
        ("owner", C.c_void_p),
        ("curves", MtgCurveBuffers),
        ("points", MtgPointBuffers),
        ("scalp", MtgScalpBuffers),
        ("frame", MtgCanonicalFrame),
        ("stats", MtgSolveStats),
        ("stats_json", C.POINTER(C.c_char)),
        ("stats_json_byte_count", U32),
        ("reserved", U32),
    ]


# Pinned independently of ctypes. The source-tree test also checks these against the C header.
ABI_LAYOUT = {
    MtgFacialGroomConfig: (112, 8, {
        "struct_size": 0, "version": 4, "preset": 8, "flags": 12, "guide_count": 16,
        "render_count": 20, "points_per_curve": 24, "seed": 28, "forward_axis": 32,
        "up_axis": 36, "auto_scale_normalize": 40, "thread_count": 44, "length_scale": 48,
        "density_scale": 52, "width_scale": 56, "launch_angle_deg": 60, "clump_strength": 64,
        "frizz_strength": 68, "curl_strength": 72, "edge_feather": 76, "mouth_setback": 80,
        "manual_scale_mult": 84, "reserved": 88, "base_mesh": 96, "collider_mesh": 104,
    }),
    I32: (4, 4, {
    }),
    U32: (4, 4, {
    }),
    U64: (8, 8, {
    }),
    F32: (4, 4, {
    }),
    F64: (8, 8, {
    }),
    C.c_void_p: (8, 8, {
    }),
    MtgTextureView: (56, 8, {
        "struct_size": 0,
        "width": 4,
        "height": 8,
        "row_order": 12,
        "row_stride_bytes": 16,
        "byte_count": 24,
        "pixels_rgba": 32,
        "encoding": 40,
        "wrap_u": 44,
        "wrap_v": 48,
        "reserved": 52,
    }),
    MtgMaterialView: (32, 8, {
        "base_color": 0,
        "normal_gl": 8,
        "base_color_linear_rgb": 16,
        "reserved": 28,
    }),
    MtgInputMesh: (80, 8, {
        "struct_size": 0,
        "abi_version": 4,
        "vertex_count": 8,
        "triangle_count": 12,
        "positions_xyz": 16,
        "triangle_indices": 24,
        "triangle_uv": 32,
        "normal_triangle_uv": 40,
        "colors_rgba": 48,
        "materials": 56,
        "triangle_material_slot": 64,
        "material_count": 72,
        "color_domain": 76,
    }),
    MtgScalpInputV1: (32, 8, {
        "struct_size": 0,
        "version": 4,
        "mesh": 8,
        "face_mask_count": 16,
        "flags": 20,
        "face_mask": 24,
    }),
    MtgCanonicalFrameV1: (64, 8, {
        "origin_world": 0,
        "world_units_per_canonical_unit": 24,
        "resolved_front_axis": 32,
        "head_center": 36,
        "skull_radius": 48,
        "crown_center": 52,
    }),
    MtgNeuralFlowPriorV1: (48, 8, {
        "struct_size": 0,
        "flags": 4,
        "face_count": 8,
        "flow_min_confidence": 12,
        "cut_threshold": 16,
        "flow_blend_weight": 20,
        "face_dir_canonical_xyz": 24,
        "face_confidence": 32,
        "halfedge_cut_prob": 40,
    }),
    MtgSolveConfig: (96, 8, {
        "struct_size": 0,
        "abi_version": 4,
        "front_axis": 8,
        "parting_mode": 12,
        "seed": 16,
        "strand_count": 20,
        "points_per_curve": 24,
        "max_macro_locks": 28,
        "thread_count": 32,
        "flow_precision": 36,
        "meters_per_world_unit": 40,
        "root_radius_mm": 48,
        "tip_radius_mm": 52,
        "volume_loft": 56,
        "scalp_inset_ratio": 60,
        "head_clearance_mm": 64,
        "depth_step_mm": 68,
        "fallback_color_linear_rgb": 72,
        "reserved": 84,
        "head_mesh": 88,
    }),
    MtgCanonicalFrame: (40, 8, {
        "origin_world": 0,
        "world_units_per_canonical_unit": 24,
        "front_axis": 32,
        "front_confidence": 36,
    }),
    MtgSolveStats: (128, 8, {
        "input_vertex_count": 0,
        "input_triangle_count": 4,
        "active_triangle_count": 8,
        "degenerate_triangle_count": 12,
        "cavity_triangle_count": 16,
        "mannequin_triangle_count": 20,
        "neck_plug_triangle_count": 24,
        "accessory_triangle_count": 28,
        "feature_count": 32,
        "macro_lock_count": 36,
        "guide_curve_count": 40,
        "render_curve_count": 44,
        "attached_curve_count": 48,
        "posterior_undercoat_curve_count": 52,
        "opened_ahoge_count": 56,
        "crown_bridge_curve_count": 60,
        "elapsed_ms": 64,
        "analysis_ms": 72,
        "flow_ms": 80,
        "trace_emit_ms": 88,
        "postpass_ms": 96,
        "bake_pack_ms": 104,
        "surface_support_p50_mm": 112,
        "surface_support_p90_mm": 120,
    }),
    MtgScalpBuffers: (32, 8, {
        "vertex_count": 0,
        "triangle_count": 4,
        "positions_xyz": 8,
        "triangle_indices": 16,
        "vertex_uv": 24,
    }),
    MtgCurveBuffers: (160, 8, {
        "offsets": 0,
        "root_uv": 8,
        "root_triangle": 16,
        "root_barycentric": 24,
        "groom_guide": 32,
        "lock_id": 40,
        "parent_lock_id": 48,
        "parent_u": 56,
        "guide_curve_index": 64,
        "volume_layer": 72,
        "volume_depth": 80,
        "feather_tip": 88,
        "density_key": 96,
        "flyaway_key": 104,
        "source_component": 112,
        "attachment_component": 120,
        "foreground_tier": 128,
        "updo_region": 136,
        "braid_bundle": 144,
        "scalp_gather_end": 152,
    }),
    MtgPointBuffers: (144, 8, {
        "positions_xyz": 0,
        "radius": 8,
        "source_color_rgba": 16,
        "clump_offset_xyz": 24,
        "finish_allowance": 32,
        "ombre_factor": 40,
        "ribbon_spread_xyz": 48,
        "ribbon_finish": 56,
        "ribbon_normal_xyz": 64,
        "outward_allowance": 72,
        "flyaway_gain": 80,
        "volume_depth": 88,
        "inner_ao": 96,
        "surf_normal_xyz": 104,
        "cav_eligible": 112,
        "cav_3q": 120,
        "parent_point_u": 128,
        "xpbd_bind_u": 136,
    }),
    MtgOutputGroom: (544, 8, {
        "struct_size": 0,
        "abi_version": 4,
        "curve_count": 8,
        "point_count": 12,
        "owner": 16,
        "curves": 24,
        "points": 184,
        "scalp": 328,
        "frame": 360,
        "stats": 400,
        "stats_json": 528,
        "stats_json_byte_count": 536,
        "reserved": 540,
    }),
}


def verify_layout():
    if sys.byteorder != 'little':
        raise RuntimeError('ABI 101 requires a little-endian host')
    for cls, (size, alignment, offsets) in ABI_LAYOUT.items():
        actual = {key: getattr(cls, key).offset for key, _ in getattr(cls, '_fields_', ())}
        if (C.sizeof(cls), C.alignment(cls), actual) != (size, alignment, offsets):
            raise RuntimeError(f'ABI 101 layout mismatch: {cls.__name__}')
    return MTG_ABI_VERSION


verify_layout()


def library_filename():
    return {'win32': 'any_hair_core.dll', 'linux': 'libany_hair_core.so',
            'darwin': 'libany_hair_core.dylib'}[sys.platform]


@lru_cache(maxsize=None)
def load_library(path=None, *, require_desktop_exports=False):
    filename = path or Path(__file__).resolve().parents[1] / 'bin' / library_filename()
    lib = C.CDLL(str(filename))
    if require_desktop_exports:
        missing = [name for name in DESKTOP_EXPORTS if not hasattr(lib, name)]
        if missing:
            raise RuntimeError(f'{filename} is missing v1.2.0 desktop exports: {", ".join(missing)}')
    for name, result, args in (
        ('mtg_abi_version', U32, []), ('mtg_last_error', C.c_char_p, []),
        ('mtg_free_groom', None, [C.POINTER(MtgOutputGroom)]),
        ('mtg_solve_groom', I32, [C.POINTER(MtgInputMesh), C.POINTER(MtgSolveConfig), C.POINTER(MtgOutputGroom)]),
    ):
        func = getattr(lib, name)
        func.argtypes, func.restype = args, result
    version = lib.mtg_abi_version()
    if version != MTG_ABI_VERSION:
        raise RuntimeError(f'{filename} exports ABI {version}, expected {MTG_ABI_VERSION}')
    mesh_args = [C.POINTER(MtgInputMesh), C.POINTER(MtgSolveConfig)]
    scalp_arg, output_arg = C.POINTER(MtgScalpInputV1), C.POINTER(MtgOutputGroom)
    for name, args in (
        ('mtg_solve_groom_ex', [scalp_arg, output_arg]),
        ('mtg_resolve_canonical_frame', [C.POINTER(MtgCanonicalFrameV1)]),
        ('mtg_solve_groom_with_prior', [scalp_arg, C.POINTER(MtgNeuralFlowPriorV1), output_arg]),
    ):
        func = getattr(lib, name, None)
        if func is not None:
            func.argtypes, func.restype = mesh_args + args, I32
    facial = getattr(lib, 'mtg_solve_facial_groom_v1', None)
    if facial is not None:
        facial.argtypes = [C.POINTER(MtgInputMesh), C.POINTER(MtgFacialGroomConfig), output_arg]
        facial.restype = I32
    return lib


AH_CARDS_ABI_VERSION = 1
AH_CARD_TILE_COUNT_V1 = 6
AH_CARD_DEFAULT_TRIANGLE_BUDGET = 15000
AH_CARD_DEFAULT_ATLAS_SIZE = 1024
AH_CARD_ARCH = 1 << 0
AH_CARD_VFOLD = 1 << 1
AH_CARD_FLAT = 1 << 2
AH_CARD_SKIP_BUILTIN_ATLAS = 1 << 3
AH_CARD_INCLUDE_UNDERCOAT_CAP = 1 << 4
AH_CARD_LAYER_BASE, AH_CARD_LAYER_BODY, AH_CARD_LAYER_BREAKUP, AH_CARD_LAYER_LINING = range(4)
AH_CARD_RANGE_UNDERCOAT = 1 << 0
AH_CARD_RANGE_FRINGE = 1 << 1
AH_CARD_RANGE_CHEEK = 1 << 2
AH_CARD_RANGE_STRUCTURAL = 1 << 3
AH_CARD_RANGE_PLUME_SECTION = 1 << 4
AH_CARD_RANGE_DEPTH_UNOBSERVED = 1 << 5
AH_CARD_RANGE_SUPPORT_TRIMMED = 1 << 6
AH_CARDS_OUTPUT_PARTIAL_LAYERS = 1 << 0
AH_CARDS_OUTPUT_REDUCED_DENSITY = 1 << 1
AH_CARD_FORMAT_RGBA8 = 1
AH_CARD_RGBA8_BASE_ALPHA_SRGB = 1
AH_CARD_RGBA8_TANGENT_NORMAL_LINEAR = 2
AH_CARD_RGBA8_DATA_ID_ROOT_DEPTH_AO_LINEAR = 3


class AhCardConfigV1(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('struct_size', U32), ('abi_version', U32), ('seed', U32), ('triangle_budget', U32),
        ('atlas_width', U32), ('atlas_height', U32), ('flags', U32), ('reserved', U32),
    ]


class AhCardVertexV1(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('position', F32 * 3), ('normal', F32 * 3), ('tangent', F32 * 4),
        ('uv', F32 * 2), ('linear_rgba', F32 * 4),
    ]


class AhCardRangeV1(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('first_vertex', U32), ('vertex_count', U32), ('first_index', U32), ('index_count', U32),
        ('guide_curve_index', U32), ('tile_id', U32), ('layer', U32), ('flags', U32),
    ]


class AhCardAtlasPlaneV1(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('semantic', U32), ('format', U32), ('width', U32), ('height', U32),
        ('byte_stride', U32), ('row_order', U32), ('byte_count', U64), ('pixels', C.POINTER(C.c_uint8)),
    ]


class AhOutputCardsV1(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('struct_size', U32), ('abi_version', U32), ('vertex_count', U32), ('index_count', U32),
        ('card_count', U32), ('atlas_plane_count', U32), ('tile_count', U32), ('flags', U32),
        ('owner', C.c_void_p), ('vertices', C.POINTER(AhCardVertexV1)), ('indices', C.POINTER(U32)),
        ('cards', C.POINTER(AhCardRangeV1)), ('atlas_planes', C.POINTER(AhCardAtlasPlaneV1)),
        ('frame', MtgCanonicalFrame), ('meters_per_world_unit', F64), ('groom_mm_world', F64),
    ]


CARD_ABI_LAYOUT = {
    AhCardConfigV1: (32, 4, dict(struct_size=0, abi_version=4, seed=8, triangle_budget=12,
                                atlas_width=16, atlas_height=20, flags=24, reserved=28)),
    AhCardVertexV1: (64, 4, dict(position=0, normal=12, tangent=24, uv=40, linear_rgba=48)),
    AhCardRangeV1: (32, 4, dict(first_vertex=0, vertex_count=4, first_index=8, index_count=12,
                               guide_curve_index=16, tile_id=20, layer=24, flags=28)),
    AhCardAtlasPlaneV1: (40, 8, dict(semantic=0, format=4, width=8, height=12, byte_stride=16,
                                    row_order=20, byte_count=24, pixels=32)),
    AhOutputCardsV1: (128, 8, dict(struct_size=0, abi_version=4, vertex_count=8, index_count=12,
                                  card_count=16, atlas_plane_count=20, tile_count=24, flags=28,
                                  owner=32, vertices=40, indices=48, cards=56, atlas_planes=64,
                                  frame=72, meters_per_world_unit=112, groom_mm_world=120)),
}


def verify_card_layout():
    for cls, (size, alignment, offsets) in CARD_ABI_LAYOUT.items():
        actual = {key: getattr(cls, key).offset for key, _ in cls._fields_}
        if (C.sizeof(cls), C.alignment(cls), actual) != (size, alignment, offsets):
            raise RuntimeError(f'Cards ABI v1 layout mismatch: {cls.__name__}')
    return AH_CARDS_ABI_VERSION


verify_card_layout()


@lru_cache(maxsize=None)
def load_cards_library(path=None):
    lib = load_library(path)
    for name, result, args in (
        ('ah_cards_abi_version', U32, []), ('ah_cards_last_error', C.c_char_p, []),
        ('ah_free_cards_v1', None, [C.POINTER(AhOutputCardsV1)]),
        ('ah_solve_cards_v1', I32, [C.POINTER(MtgInputMesh), C.POINTER(MtgSolveConfig),
                                   C.POINTER(AhCardConfigV1), C.POINTER(AhOutputCardsV1)]),
    ):
        try:
            func = getattr(lib, name)
        except AttributeError as exc:
            raise RuntimeError(f'{lib._name} is missing the cards ABI v1 export {name}') from exc
        func.argtypes, func.restype = args, result
    version = lib.ah_cards_abi_version()
    if version != AH_CARDS_ABI_VERSION:
        raise RuntimeError(f'{lib._name} exports cards ABI {version}, expected {AH_CARDS_ABI_VERSION}')
    return lib


def make_card_config(*, seed=519201, triangle_budget=AH_CARD_DEFAULT_TRIANGLE_BUDGET,
                     atlas_width=AH_CARD_DEFAULT_ATLAS_SIZE, atlas_height=AH_CARD_DEFAULT_ATLAS_SIZE,
                     flags=AH_CARD_ARCH):
    values = (seed, triangle_budget, atlas_width, atlas_height, flags)
    if any(not 0 <= value <= 0xffffffff for value in values):
        raise ValueError('Cards config values must fit uint32')
    return AhCardConfigV1(C.sizeof(AhCardConfigV1), AH_CARDS_ABI_VERSION, *values, 0)


def solve_cards(source, solve_config=None, card_config=None, *, library_path=None):
    """Solve from a MeshSnapshot or MtgInputMesh and return independent NumPy arrays.

    UV V increases from root to tip. RGBA8 planes use row 0 at V=0.
    The indexed triangles and the range table refer to the returned vertex arrays.
    Callers using a raw MtgInputMesh must keep input buffers alive until return.
    """
    import numpy as np

    lib = load_cards_library(library_path)
    mesh = source.data if isinstance(source, MeshSnapshot) else source
    out = AhOutputCardsV1(C.sizeof(AhOutputCardsV1), AH_CARDS_ABI_VERSION)
    try:
        status = lib.ah_solve_cards_v1(C.byref(mesh), C.byref(solve_config) if solve_config is not None else None,
                                      C.byref(card_config) if card_config is not None else None, C.byref(out))
        if status:
            error = (lib.ah_cards_last_error() or b'').decode('utf-8', 'replace')
            raise RuntimeError(f'ah_solve_cards_v1 returned {status}: {error}')
        if not (out.owner and out.vertices and out.indices and out.cards and out.card_count and out.vertex_count and
                out.index_count and out.index_count % 3 == 0 and out.tile_count == AH_CARD_TILE_COUNT_V1 and
                out.atlas_plane_count in (0, 3) and bool(out.atlas_planes) == bool(out.atlas_plane_count)):
            raise RuntimeError('Cards ABI success returned incomplete buffers')
        packed = _view(C.cast(out.vertices, PF), out.vertex_count, 16)
        names = [name for name, _ in AhCardRangeV1._fields_]
        ranges = np.frombuffer(C.string_at(out.cards, out.card_count * C.sizeof(AhCardRangeV1)),
                               dtype=np.dtype([(name, np.uint32) for name in names])).copy()
        planes = {}
        for i in range(out.atlas_plane_count):
            plane = out.atlas_planes[i]
            if (plane.semantic not in (1, 2, 3) or plane.semantic in planes or plane.format != 1 or plane.row_order != 0 or
                    not plane.pixels or not plane.width or not plane.height or plane.byte_stride < plane.width * 4 or
                    plane.byte_count != plane.byte_stride * plane.height):
                raise RuntimeError('Cards ABI returned an invalid RGBA8 plane')
            rows = _view(plane.pixels, plane.height, plane.byte_stride)
            planes[plane.semantic] = dict(width=plane.width, height=plane.height, byte_stride=plane.byte_stride,
                                          row_order=plane.row_order, format=plane.format,
                                          pixels=rows[:, :plane.width * 4].reshape(plane.height, plane.width, 4).copy())
        requested_width = card_config.atlas_width if card_config is not None else 0
        requested_height = card_config.atlas_height if card_config is not None else 0
        meta = dict(abi_version=out.abi_version, flags=out.flags, tile_count=out.tile_count,
                    atlas_width=requested_width or AH_CARD_DEFAULT_ATLAS_SIZE,
                    atlas_height=requested_height or AH_CARD_DEFAULT_ATLAS_SIZE,
                    frame=dict(origin_world=tuple(out.frame.origin_world), front_axis=out.frame.front_axis,
                               front_confidence=out.frame.front_confidence,
                               world_units_per_canonical_unit=out.frame.world_units_per_canonical_unit),
                    meters_per_world_unit=out.meters_per_world_unit, groom_mm_world=out.groom_mm_world)
        return dict(vertices=packed[:, :3].copy(), normals=packed[:, 3:6].copy(), tangents=packed[:, 6:10].copy(),
                    uvs=packed[:, 10:12].copy(), colors=packed[:, 12:16].copy(),
                    indices=_view(out.indices, out.index_count // 3, 3).copy(), card_ranges=ranges,
                    atlas_planes=planes, metadata=meta)
    finally:
        lib.ah_free_cards_v1(C.byref(out))


AH_CARDS_ABI_VERSION_2 = 2
AH_CARD_STYLE_ANIME_VROID_TUBE = 1
AH_CARD_STYLE_REALISTIC_MH_STRIP = 2
AH_CARD_MATERIAL_OPAQUE_GRADIENT = 1
AH_CARD_MATERIAL_ALPHA_ATLAS = 2
AH_CARD_V2_SKIP_ATLAS = AH_CARD_SKIP_BUILTIN_ATLAS
AH_CARD_V2_BAKE_ALBEDO_ALPHA = 1 << 0
AH_CARD_V2_BAKE_NORMAL_FLOW = 1 << 1
AH_CARD_V2_BAKE_ATTR_ID_DEPTH = 1 << 2
AH_CARD_V2_BAKE_ALL = (1 << 3) - 1
AH_CARD_V2_ALBEDO_ALPHA_SRGB = 0x201
AH_CARD_V2_NORMAL_FLOW_LINEAR = 0x202
AH_CARD_V2_ATTR_ID_DEPTH_LINEAR = 0x203
AH_CARDS_V2_MIN_TRIANGLES = 5000
AH_CARDS_V2_MAX_TRIANGLES = 80000
AH_CARDS_V2_ANIME_TRIANGLES = 16000
AH_CARDS_V2_REALISTIC_TRIANGLES = 32000
AH_CARDS_V2_MAX_TILES = 32
AH_CARD_V2_RANGE_LOFT_CAPS = 1 << 3
AH_CARD_V2_RANGE_SCULPTED_APEX = 1 << 4


class AhCardsV2Config(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('struct_size', U32), ('abi_version', U32), ('style_mode', U32), ('material_mode', U32),
        ('seed', U32), ('triangle_budget', U32), ('atlas_width', U32), ('atlas_height', U32),
        ('tile_count', U32), ('atlas_plane_mask', U32), ('flags', U32), ('reserved', U32),
        ('scalp', C.POINTER(MtgScalpInputV1)),
    ]


class AhCardsV2TileRect(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('u0', F32), ('v0', F32), ('u1', F32), ('v1', F32),
        ('density_class', U32), ('role_flags', U32),
    ]


class AhCardsV2Vertex(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('position', F32 * 3), ('normal', F32 * 3), ('linear_rgba', F32 * 4),
    ]


class AhCardsV2CardRange(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('first_vertex', U32), ('vertex_count', U32), ('first_index', U32), ('index_count', U32),
        ('first_quad_index', U32), ('quad_index_count', U32), ('structural_lock_id', U32),
        ('component_id', I32), ('feature_role', U32), ('layer_role', U32),
        ('tip_archetype', U32), ('tile_index', U32), ('is_closed_tube', U32), ('flags', U32),
    ]


class AhCardsV2AtlasPlane(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('semantic', U32), ('format', U32), ('width', U32), ('height', U32),
        ('byte_stride', U32), ('row_order', U32), ('byte_count', U64), ('pixels', C.POINTER(C.c_uint8)),
    ]


class AhCardsV2Output(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('struct_size', U32), ('abi_version', U32), ('vertex_count', U32), ('index_count', U32),
        ('quad_index_count', U32), ('card_count', U32), ('tile_count', U32), ('atlas_plane_count', U32),
        ('structural_lock_count', U32), ('triangle_budget', U32), ('style_mode', U32), ('material_mode', U32),
        ('flags', U32), ('reserved', U32), ('owner', C.c_void_p),
        ('vertices', C.POINTER(AhCardsV2Vertex)), ('indices', C.POINTER(U32)),
        ('quad_indices', C.POINTER(U32)), ('index_uv', PF), ('quad_index_uv', PF),
        ('cards', C.POINTER(AhCardsV2CardRange)), ('tiles', C.POINTER(AhCardsV2TileRect)),
        ('atlas_planes', C.POINTER(AhCardsV2AtlasPlane)), ('frame', MtgCanonicalFrame),
        ('meters_per_world_unit', F64), ('groom_mm_world', F64),
        ('stage02_ms', F64), ('backend_ms', F64), ('atlas_ms', F64),
    ]


AH_CARDS_MOTION_VERSION = 1
AH_CARD_MOTION_LOOSE, AH_CARD_MOTION_TAIL, AH_CARD_MOTION_BRAID = range(3)


class AhCardsMotionGuide(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('first_point', U32), ('point_count', U32), ('structural_lock_id', U32), ('motion_group_id', U32),
        ('component_id', I32), ('attachment_component_id', I32), ('scalp_triangle', I32),
        ('throat_index', I32),
        ('feature_role', U32), ('group_kind', U32), ('emergence_index', U32),
        ('scalp_barycentric', F32 * 3),
    ]


class AhCardsMotionPoint(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('position', F32 * 3), ('tangent', F32 * 3), ('normal', F32 * 3), ('binormal', F32 * 3),
        ('scalp_arc_u', F32),
        ('braid_section', I32),
    ]


class AhCardsMotionRow(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('first_vertex', U32), ('vertex_count', U32), ('card_id', U32), ('guide_id', U32),
        ('motion_group_id', U32), ('layer_id', U32), ('segment', U32),
        ('fraction', F32), ('scalp_arc_u', F32), ('rest_width', F32), ('rest_thickness', F32),
    ]


class AhCardsMotionRig(C.Structure):
    _pack_ = 8
    _fields_ = [
        ('struct_size', U32), ('version', U32), ('guide_count', U32), ('point_count', U32),
        ('row_count', U32), ('group_count', U32),
        ('guides', C.POINTER(AhCardsMotionGuide)),
        ('points', C.POINTER(AhCardsMotionPoint)),
        ('rows', C.POINTER(AhCardsMotionRow)),
        ('head_center', F32 * 3), ('head_radii', F32 * 3),
        ('neck_center_xy', F32 * 2), ('neck_top_radii_xy', F32 * 2), ('neck_bottom_radii_xy', F32 * 2),
        ('neck_z_bottom', F32), ('neck_z_top', F32), ('skull_radius', F32),
        ('reserved', U32),
    ]


CARD_V2_ABI_LAYOUT = {
    AhCardsMotionRig: (112, 8, dict(struct_size=0, version=4, guide_count=8, point_count=12, row_count=16,
                                    group_count=20, guides=24, points=32, rows=40, head_center=48,
                                    head_radii=60, neck_center_xy=72, neck_top_radii_xy=80,
                                    neck_bottom_radii_xy=88, neck_z_bottom=96, neck_z_top=100,
                                    skull_radius=104, reserved=108)),
    AhCardsMotionRow: (44, 4, dict(first_vertex=0, vertex_count=4, card_id=8, guide_id=12,
                                    motion_group_id=16, layer_id=20, segment=24, fraction=28,
                                    scalp_arc_u=32, rest_width=36, rest_thickness=40)),
    AhCardsMotionPoint: (56, 4, dict(position=0, tangent=12, normal=24, binormal=36, scalp_arc_u=48,
                                      braid_section=52)),
    AhCardsMotionGuide: (56, 4, dict(first_point=0, point_count=4, structural_lock_id=8, motion_group_id=12,
                                      component_id=16, attachment_component_id=20, scalp_triangle=24,
                                      throat_index=28, feature_role=32, group_kind=36, emergence_index=40,
                                      scalp_barycentric=44)),
    AhCardsV2Config: (56, 8, dict(struct_size=0, abi_version=4, style_mode=8, material_mode=12,
                                  seed=16, triangle_budget=20, atlas_width=24, atlas_height=28,
                                  tile_count=32, atlas_plane_mask=36, flags=40, reserved=44, scalp=48)),
    AhCardsV2TileRect: (24, 4, dict(u0=0, v0=4, u1=8, v1=12, density_class=16, role_flags=20)),
    AhCardsV2Vertex: (40, 4, dict(position=0, normal=12, linear_rgba=24)),
    AhCardsV2CardRange: (56, 4, dict(first_vertex=0, vertex_count=4, first_index=8, index_count=12,
                                     first_quad_index=16, quad_index_count=20, structural_lock_id=24,
                                     component_id=28, feature_role=32, layer_role=36, tip_archetype=40,
                                     tile_index=44, is_closed_tube=48, flags=52)),
    AhCardsV2AtlasPlane: (40, 8, dict(semantic=0, format=4, width=8, height=12, byte_stride=16,
                                      row_order=20, byte_count=24, pixels=32)),
    AhCardsV2Output: (208, 8, dict(struct_size=0, abi_version=4, vertex_count=8, index_count=12,
                                   quad_index_count=16, card_count=20, tile_count=24, atlas_plane_count=28,
                                   structural_lock_count=32, triangle_budget=36, style_mode=40,
                                   material_mode=44, flags=48, reserved=52, owner=56, vertices=64,
                                   indices=72, quad_indices=80, index_uv=88, quad_index_uv=96,
                                   cards=104, tiles=112, atlas_planes=120, frame=128,
                                   meters_per_world_unit=168, groom_mm_world=176,
                                   stage02_ms=184, backend_ms=192, atlas_ms=200)),
}


def verify_card_v2_layout():
    for cls, (size, alignment, offsets) in CARD_V2_ABI_LAYOUT.items():
        actual = {key: getattr(cls, key).offset for key, _ in cls._fields_}
        if (C.sizeof(cls), C.alignment(cls), actual) != (size, alignment, offsets):
            raise RuntimeError(f'Cards ABI v2 layout mismatch: {cls.__name__}')
    return AH_CARDS_ABI_VERSION_2


verify_card_v2_layout()


@lru_cache(maxsize=None)
def load_cards_v2_library(path=None):
    lib = load_cards_library(path)
    for name, result, args in (
        ('ah_cards_abi_version_v2', U32, []),
        ('ah_free_cards_v2', None, [C.POINTER(AhCardsV2Output)]),
        ('ah_solve_cards_v2', I32, [C.POINTER(MtgInputMesh), C.POINTER(MtgSolveConfig),
                                    C.POINTER(AhCardsV2Config), C.POINTER(AhCardsV2Output)]),
    ):
        try:
            func = getattr(lib, name)
        except AttributeError as exc:
            raise RuntimeError(f'{lib._name} is missing the cards ABI v2 export {name}') from exc
        func.argtypes, func.restype = args, result
    version = lib.ah_cards_abi_version_v2()
    if version != AH_CARDS_ABI_VERSION_2:
        raise RuntimeError(f'{lib._name} exports cards ABI v2={version}, expected {AH_CARDS_ABI_VERSION_2}')
    motion_query = getattr(lib, 'ah_cards_motion_rig_v2', None)
    if motion_query is not None:
        motion_query.restype = I32
        motion_query.argtypes = [C.POINTER(AhCardsV2Output), C.POINTER(AhCardsMotionRig)]
    return lib


def make_card_v2_config(*, style_mode=AH_CARD_STYLE_ANIME_VROID_TUBE, material_mode=0, seed=519201,
                        triangle_budget=0, atlas_width=0, atlas_height=0, tile_count=0,
                        atlas_plane_mask=0, flags=0, scalp=None):
    values = (style_mode, material_mode, seed, triangle_budget, atlas_width, atlas_height,
              tile_count, atlas_plane_mask, flags)
    if any(not 0 <= int(value) <= 0xffffffff for value in values):
        raise ValueError('Cards v2 config values must fit uint32')
    return AhCardsV2Config(C.sizeof(AhCardsV2Config), AH_CARDS_ABI_VERSION_2,
                           *(int(v) for v in values), 0, scalp)


def _copy_card_motion(lib, out):
    """Copy the optional desktop sidecar before the owning result is freed."""
    import numpy as np

    query = getattr(lib, 'ah_cards_motion_rig_v2', None)
    if query is None:
        return None  # Original v2 DLLs still support static cards.
    rig = AhCardsMotionRig(C.sizeof(AhCardsMotionRig), AH_CARDS_MOTION_VERSION)
    if query(C.byref(out), C.byref(rig)) != 0:
        raise RuntimeError('Cards v2 motion sidecar query failed')
    if out.style_mode == AH_CARD_STYLE_ANIME_VROID_TUBE and not rig.guide_count:
        return None
    if not (rig.guide_count and rig.point_count and rig.row_count and rig.group_count and
            rig.guides and rig.points and rig.rows):
        raise RuntimeError('Cards v2 returned an incomplete motion rig')

    def copy(ptr, count, record):
        dtype = np.dtype(record)
        return np.frombuffer(C.string_at(ptr, count * C.sizeof(record)), dtype=dtype).copy()

    return dict(
        guides=copy(rig.guides, rig.guide_count, AhCardsMotionGuide),
        points=copy(rig.points, rig.point_count, AhCardsMotionPoint),
        rows=copy(rig.rows, rig.row_count, AhCardsMotionRow),
        head_center=np.array(rig.head_center), head_radii=np.array(rig.head_radii),
        neck_center_xy=np.array(rig.neck_center_xy), neck_top_radii_xy=np.array(rig.neck_top_radii_xy),
        neck_bottom_radii_xy=np.array(rig.neck_bottom_radii_xy),
        neck_z=np.array([rig.neck_z_bottom, rig.neck_z_top]), skull_radius=np.array(rig.skull_radius),
        group_count=np.array(rig.group_count), front_axis=np.array(out.frame.front_axis),
        meters_per_world_unit=np.array(out.meters_per_world_unit),
    )


def solve_cards_v2(source, solve_config=None, card_config=None, *, library_path=None):
    """Solve cards with Stage 0–1 sculpted sections or Stage 0–2 Realistic rails."""
    import numpy as np

    lib = load_cards_v2_library(library_path)
    mesh = source.data if isinstance(source, MeshSnapshot) else source
    out = AhCardsV2Output(C.sizeof(AhCardsV2Output), AH_CARDS_ABI_VERSION_2)
    try:
        status = lib.ah_solve_cards_v2(
            C.byref(mesh),
            C.byref(solve_config) if solve_config is not None else None,
            C.byref(card_config) if card_config is not None else None,
            C.byref(out),
        )
        if status:
            error = (lib.ah_cards_last_error() or b'').decode('utf-8', 'replace')
            raise RuntimeError(f'ah_solve_cards_v2 returned {status}: {error}')
        if not (out.owner and out.vertices and out.indices and out.cards and out.tiles and
                out.card_count and out.vertex_count and out.index_count and out.index_count % 3 == 0 and
                out.tile_count and out.index_uv):
            raise RuntimeError('Cards ABI v2 success returned incomplete buffers')
        packed = _view(C.cast(out.vertices, PF), out.vertex_count, 10)
        range_dtype = np.dtype([
            ('first_vertex', np.uint32), ('vertex_count', np.uint32),
            ('first_index', np.uint32), ('index_count', np.uint32),
            ('first_quad_index', np.uint32), ('quad_index_count', np.uint32),
            ('structural_lock_id', np.uint32), ('component_id', np.int32),
            ('feature_role', np.uint32), ('layer_role', np.uint32),
            ('tip_archetype', np.uint32), ('tile_index', np.uint32),
            ('is_closed_tube', np.uint32), ('flags', np.uint32),
        ])
        ranges = np.frombuffer(
            C.string_at(out.cards, out.card_count * C.sizeof(AhCardsV2CardRange)),
            dtype=range_dtype,
        ).copy()
        tile_dtype = np.dtype([
            ('u0', np.float32), ('v0', np.float32), ('u1', np.float32), ('v1', np.float32),
            ('density_class', np.uint32), ('role_flags', np.uint32),
        ])
        tiles = np.frombuffer(
            C.string_at(out.tiles, out.tile_count * C.sizeof(AhCardsV2TileRect)),
            dtype=tile_dtype,
        ).copy()
        planes = {}
        for i in range(out.atlas_plane_count):
            plane = out.atlas_planes[i]
            if (plane.semantic not in (AH_CARD_V2_ALBEDO_ALPHA_SRGB, AH_CARD_V2_NORMAL_FLOW_LINEAR,
                                       AH_CARD_V2_ATTR_ID_DEPTH_LINEAR) or
                    plane.semantic in planes or plane.format != 1 or plane.row_order != 0 or
                    not plane.pixels or not plane.width or not plane.height or
                    plane.byte_stride < plane.width * 4 or plane.byte_count != plane.byte_stride * plane.height):
                raise RuntimeError('Cards ABI v2 returned an invalid RGBA8 plane')
            rows = _view(plane.pixels, plane.height, plane.byte_stride)
            planes[plane.semantic] = dict(
                width=plane.width, height=plane.height, byte_stride=plane.byte_stride,
                row_order=plane.row_order, format=plane.format,
                pixels=rows[:, :plane.width * 4].reshape(plane.height, plane.width, 4).copy(),
            )
        quads = (_view(out.quad_indices, out.quad_index_count // 4, 4).copy()
                 if out.quad_index_count and out.quad_indices else np.zeros((0, 4), dtype=np.uint32))
        quad_uv = (_view(out.quad_index_uv, out.quad_index_count, 2).copy()
                   if out.quad_index_count and out.quad_index_uv else np.zeros((0, 2), dtype=np.float32))
        tri_uv = _view(out.index_uv, out.index_count, 2).copy()
        solver_name = 'native_stage02_realistic_mh_strip_v2'
        if out.style_mode == AH_CARD_STYLE_ANIME_VROID_TUBE:
            solver_name = ('native_stage02_anime_vroid_blades_v2'
                           if np.all(ranges['flags'] & AH_CARD_V2_RANGE_LOFT_CAPS)
                           else 'native_stage02_anime_vroid_tube_v2')
        meta = dict(
            abi_version=out.abi_version,
            solver=solver_name,
            style_mode=out.style_mode,
            material_mode=out.material_mode,
            flags=out.flags,
            tile_count=out.tile_count,
            structural_lock_count=out.structural_lock_count,
            triangle_budget=out.triangle_budget,
            source_triangle_count=0,
            native_curve_count=0,
            stage02_ms=float(out.stage02_ms),
            backend_ms=float(out.backend_ms),
            atlas_ms=float(out.atlas_ms),
            frame=dict(
                origin_world=tuple(out.frame.origin_world),
                front_axis=out.frame.front_axis,
                front_confidence=out.frame.front_confidence,
                world_units_per_canonical_unit=out.frame.world_units_per_canonical_unit,
            ),
            meters_per_world_unit=out.meters_per_world_unit,
            groom_mm_world=out.groom_mm_world,
        )
        return dict(
            vertices=packed[:, :3].copy(),
            normals=packed[:, 3:6].copy(),
            colors=packed[:, 6:10].copy(),
            indices=_view(out.indices, out.index_count // 3, 3).copy(),
            quads=quads,
            index_uv=tri_uv,
            quad_index_uv=quad_uv,
            motion_rig=_copy_card_motion(lib, out),
            card_ranges=ranges,
            tiles=tiles,
            atlas_planes=planes,
            metadata=meta,
        )
    finally:
        lib.ah_free_cards_v2(C.byref(out))


def restore_cards_world(result, origin):
    """Translate owned v2 positions, not directions, dimensions or barycentrics."""
    import numpy as np

    origin = np.asarray(origin, dtype=np.float64)
    result['vertices'] = result['vertices'] + origin
    frame = result['metadata']['frame']
    frame['origin_world'] = tuple((frame['origin_world'] + origin).tolist())
    motion = result['motion_rig']
    if motion is not None:
        # Promote the position field before adding a far-world translation.
        # The original packed ctypes layout remains unchanged on the ABI side.
        points = motion['points']
        dtype = np.dtype([(key, (np.float64, 3) if key == 'position' else points.dtype[key])
                          for key in points.dtype.names])
        points = motion['points'] = points.astype(dtype)
        points['position'] += origin
        motion['head_center'] = motion['head_center'] + origin
        motion['neck_center_xy'] = motion['neck_center_xy'] + origin[:2]
        motion['neck_z'] = motion['neck_z'] + origin[2]
    return result


def solve_cards_v2_blender(context, source_object, head_object, options, *,
                           style_mode=AH_CARD_STYLE_ANIME_VROID_TUBE, material_mode=0,
                           seed=519201, triangle_budget=0, atlas_width=0, atlas_height=0,
                           tile_count=0, atlas_plane_mask=0, flags=0,
                           scalp_obj=None, scalp_vertex_group=None, scalp_flip_normals=False,
                           local_space=False, library_path=None):
    """Return world-space v2 streams, or local streams plus origin for Blender objects."""
    if source_object == head_object:
        raise ValueError('Choose a separate head mesh for Cards v2')
    depsgraph = context.evaluated_depsgraph_get()
    source = MeshSnapshot(depsgraph, source_object, center_origin=True)
    scalp = None
    scalp_input = None
    if scalp_vertex_group is not None:
        if scalp_obj is not None or head_object is None or not scalp_vertex_group:
            raise ValueError('Select a scalp object or a non-empty scalp vertex group on the head mesh')
        scalp_obj = head_object
    if scalp_obj is None and scalp_flip_normals:
        raise ValueError('Flipping scalp normals requires an explicit scalp')
    if scalp_obj is not None:
        if scalp_obj == source_object or scalp_obj.type != 'MESH':
            raise ValueError('Choose a scalp mesh separate from the source hair mesh')
        scalp = MeshSnapshot(depsgraph, scalp_obj, explicit_scalp=True,
                             scalp_vertex_group=scalp_vertex_group, origin=source.origin)
        mask = scalp.face_mask
        scalp_input = MtgScalpInputV1(
            struct_size=C.sizeof(MtgScalpInputV1), version=MTG_SCALP_INPUT_V1_VERSION,
            mesh=C.pointer(scalp.data), face_mask_count=mask.size if mask is not None else 0,
            flags=MTG_SCALP_FLAG_FLIP_NORMALS if scalp_flip_normals else 0,
            face_mask=scalp.pointer(mask, C.POINTER(C.c_uint8)) if mask is not None else None)
    head = None
    head_mesh = None
    if head_object is not None:
        if scalp is not None and scalp_obj == head_object:
            head_mesh = MtgInputMesh.from_buffer_copy(scalp.data)
            head_mesh.triangle_uv = None
        else:
            head = MeshSnapshot(depsgraph, head_object, geometry_only=True, origin=source.origin)
            head_mesh = head.data
    solve_cfg = MtgSolveConfig(
        struct_size=C.sizeof(MtgSolveConfig), abi_version=MTG_ABI_VERSION,
        front_axis=FRONTS.index(options.front_axis),
        parting_mode=('AUTO', 'CENTER', 'LEFT_SIDE', 'RIGHT_SIDE', 'WHORL').index(options.parting_mode),
        seed=options.seed, strand_count=0, points_per_curve=0, max_macro_locks=0,
        thread_count=options.thread_count,
        flow_precision=('AUTO', 'COARSE', 'STANDARD', 'ULTRA_FINE').index(options.flow_precision),
        meters_per_world_unit=context.scene.unit_settings.scale_length,
        root_radius_mm=options.root_radius_mm, tip_radius_mm=options.tip_radius_mm,
        volume_loft=options.volume_loft, scalp_inset_ratio=options.scalp_inset_ratio,
        head_clearance_mm=options.head_clearance_mm, depth_step_mm=options.depth_step_mm,
        fallback_color_linear_rgb=(F32 * 3)(*options.root_color),
        head_mesh=C.pointer(head_mesh) if head_mesh is not None else None,
    )
    card_cfg = make_card_v2_config(
        style_mode=style_mode, material_mode=material_mode, seed=seed,
        triangle_budget=triangle_budget, atlas_width=atlas_width, atlas_height=atlas_height,
        tile_count=tile_count, atlas_plane_mask=atlas_plane_mask, flags=flags,
        scalp=C.pointer(scalp_input) if scalp_input is not None else None,
    )
    result = solve_cards_v2(source, solve_cfg, card_cfg, library_path=library_path)
    if local_space:
        # Blender mesh positions are float32. Keep both mesh and motion local
        # and apply the translation once on the owning object instead.
        result['origin'] = source.origin
        return result
    return restore_cards_world(result, source.origin)


def _read(collection, field, width, dtype):
    import numpy as np
    result = np.empty((len(collection), width), dtype=dtype)
    collection.foreach_get(field, result.reshape(-1))
    return result


def _linked_output(socket):
    if socket is None or not socket.is_linked:
        return None
    link = socket.links[0]
    while link.from_node.type == 'REROUTE':
        if not link.from_node.inputs[0].is_linked:
            return None
        link = link.from_node.inputs[0].links[0]
    return link.from_socket


def _link(socket):
    output = _linked_output(socket)
    return output.node if output else None


def _texture_uv(node, default_name):
    """Return UV layer and optional static POINT mapping from a texture's Vector input."""
    output = _linked_output(node.inputs['Vector'])
    source = output.node if output else None
    mapping = None
    if source and source.type == 'MAPPING':
        if source.vector_type != 'POINT' or any(source.inputs[k].is_linked for k in ('Location', 'Rotation', 'Scale')):
            raise ValueError(f'{node.name}: bake animated/linked texture coordinates before solving')
        from mathutils import Matrix, Euler, Vector
        sockets = source.inputs
        mapping = Matrix.LocRotScale(Vector(sockets['Location'].default_value),
                                     Euler(sockets['Rotation'].default_value).to_quaternion(),
                                     Vector(sockets['Scale'].default_value))
        output = _linked_output(sockets['Vector'])
        source = output.node if output else None
    if source is None:
        return default_name, mapping
    if source.type == 'UVMAP':
        return source.uv_map or default_name, mapping
    if source.type == 'TEX_COORD' and output.name == 'UV':
        return default_name, mapping
    raise ValueError(f'{node.name}: the native image sampler requires UV coordinates')


class _MaterialSampler:
    """Evaluate the camera-visible, UV-image subset of a Blender surface graph.

    ABI 101 has one base UV domain. Never substitute an unrelated image's
    alpha, or apply a mask in the wrong UV space. RGB math is scene-linear.
    """
    def __init__(self, snapshot, material, default_uv):
        self.snapshot = snapshot
        self.material = material
        self.default_uv = default_uv
        self.domain = None
        self.encoding = 0
        self.normal = None
        self.shape = None

    def unsupported(self, node):
        raise ValueError(f'{self.material.name}: bake {node.name} to a common UV image for native sampling')

    def image(self, node):
        import numpy as np
        if node.image is None or node.projection != 'FLAT':
            self.unsupported(node)
        uv, mapping = _texture_uv(node, self.default_uv)
        domain = (uv, mapping, node.extension)
        if self.domain is not None and domain != self.domain:
            self.unsupported(node)
        self.domain = domain
        pixels = self.snapshot.image_pixels(node.image)
        h, w = pixels.shape[:2]
        if self.shape is None:
            self.shape = h, w
        if self.shape != (h, w):
            # The mask can have a different resolution from the diffuse map.
            y, x = self.shape
            pixels = pixels[((np.arange(y) + .5) * h / y).astype(int)[:, None],
                            ((np.arange(x) + .5) * w / x).astype(int)]
        return pixels

    def srgb(self, node):
        image = node.image
        if image.is_float or image.colorspace_settings.is_data:
            return False
        space = image.colorspace_settings.name.casefold()
        if space != 'srgb' and 'linear' not in space:
            self.unsupported(node)
        return space == 'srgb'

    def albedo(self, socket):
        # Preserve direct byte-image encoding: the native sampler already
        # decodes sRGB per texel. Only graph math needs a linear RGB buffer.
        out = _linked_output(socket)
        if out and out.node.type == 'TEX_IMAGE' and out.name == 'Color':
            rgb = self.image(out.node)[..., :3]
            self.encoding = int(self.srgb(out.node))
            return rgb
        return self.value(socket, color=True)

    def value(self, socket, *, color=False):
        import numpy as np
        out = _linked_output(socket)
        if not out:
            value = socket.default_value
            return np.asarray(value[:3], np.float32) if color else float(value)
        node = out.node
        inputs = node.inputs
        if node.type == 'VALUE':
            return out.default_value
        if node.type == 'LIGHT_PATH':
            return float(out.name == 'Is Camera Ray')
        if node.type == 'TEX_IMAGE':
            pixels = self.image(node)
            if out.name == 'Alpha':
                return pixels[..., 3:4]
            rgb = pixels[..., :3]
            if self.srgb(node):
                rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        elif node.type == 'RGB':
            rgb = np.asarray(out.default_value[:3], np.float32)
        elif node.type == 'INVERT':
            fac = self.value(inputs[0])
            rgb = self.value(inputs[1], color=True) * (1 - 2 * fac) + fac
        elif node.type == 'MATH':
            op = node.operation
            operations = {'ADD': np.add, 'SUBTRACT': np.subtract, 'MULTIPLY': np.multiply,
                          'LESS_THAN': np.less, 'GREATER_THAN': np.greater, 'MINIMUM': np.minimum,
                          'MAXIMUM': np.maximum, 'POWER': np.power}
            a = self.value(inputs[0])
            if op == 'ABSOLUTE':
                result = np.abs(a)
            elif op in operations:
                result = operations[op](a, self.value(inputs[1]))
            elif op == 'DIVIDE':
                b = self.value(inputs[1])
                result = np.divide(a, b, out=np.zeros(np.broadcast_shapes(np.shape(a), np.shape(b)), np.float32),
                                   where=np.not_equal(b, 0))
            elif op == 'MULTIPLY_ADD':
                result = a * self.value(inputs[1]) + self.value(inputs[2])
            else:
                self.unsupported(node)
            return np.clip(result, 0, 1) if node.use_clamp else result
        elif node.type in {'MIX_RGB', 'MIX'} and node.blend_type in {'MIX', 'MULTIPLY'}:
            fac, left, right = (s for s in inputs if s.enabled)
            f = self.value(fac)
            if getattr(node, 'clamp_factor', True):
                f = np.clip(f, 0., 1.)
            a, b = self.value(left, color=True), self.value(right, color=True)
            rgb = a * (1 - f) + (a * b if node.blend_type == 'MULTIPLY' else b) * f
            if getattr(node, 'clamp_result', False) or getattr(node, 'use_clamp', False):
                rgb = np.clip(rgb, 0, 1)
        elif node.type == 'SEPARATE_COLOR' and node.mode == 'RGB':
            i = list(node.outputs).index(out)
            return self.value(inputs[0], color=True)[..., i:i+1]
        else:
            self.unsupported(node)
        return rgb if color else np.sum(rgb * np.array([.2126, .7152, .0722], np.float32), axis=-1, keepdims=True)

    def surface(self, node):
        import numpy as np
        fallback = self.material.diffuse_color[:3]
        if not node:
            return fallback, 1.
        if node.type == 'MIX_SHADER':
            left, right = (_link(node.inputs[i]) for i in (1, 2))
            first = left and left.type == 'BSDF_TRANSPARENT'
            if first or (right and right.type == 'BSDF_TRANSPARENT'):
                rgb, opacity = self.surface(right if first else left)
                fac = np.clip(self.value(node.inputs[0]), 0., 1.)
                return rgb, opacity * (fac if first else 1. - fac)
        if node.type == 'BSDF_TRANSPARENT':
            return fallback, 0.
        if node.type == 'EMISSION':
            return self.albedo(node.inputs['Color']), 1.
        if node.type == 'BSDF_PRINCIPLED':
            normal = _link(node.inputs['Normal'])
            if normal and normal.type == 'NORMAL_MAP' and normal.space == 'TANGENT':
                self.normal = _link(normal.inputs['Color'])
            base = node.inputs['Base Color']
            src = _link(base)
            rgb = (base.default_value[:3] if src and src.type in {'VERTEX_COLOR', 'ATTRIBUTE'}
                   else self.albedo(base))
            # Unlinked Alpha is a scalar, not a request to read PNG alpha.
            alpha = node.inputs['Alpha']
            used = alpha.is_linked or getattr(self.material, 'blend_method', None) != 'OPAQUE'
            return rgb, self.value(alpha) if used else 1.
        if node.type == 'GROUP' and node.node_tree and 'mtoon' in node.node_tree.name.casefold():
            base = node.inputs.get('Base Color Texture')
            tint = node.inputs.get('Base Color Factor')
            alpha = node.inputs.get('Base Color Texture Alpha') or node.inputs.get('Alpha')
            rgb = self.value(tint, color=True) if tint else np.asarray(fallback)
            if base and base.is_linked:
                rgb = rgb * self.value(base, color=True)
            return rgb, self.value(alpha) if alpha else 1.
        return fallback, 1.

    def capture(self, material, specs, index):
        import numpy as np
        tree = self.material.node_tree
        output = tree.get_output_node('CYCLES') if tree else None
        rgb, opacity = self.surface(_link(output.inputs['Surface']) if output else None)
        if self.domain is None and np.min(opacity) < .95 and self.default_uv:
            self.domain, self.shape = (self.default_uv, None, 'EXTEND'), (1, 1)
        if self.domain and self.domain[0]:
            uv, mapping, extension = self.domain
            pixels = np.empty((*self.shape, 4), np.float32)
            pixels[..., :3] = rgb
            pixels[..., 3:4] = np.clip(opacity, 0., 1.)
            material.base_color = self.snapshot.texture(pixels, extension, self.encoding)
            specs[0][index] = (uv, mapping)
        material.base_color_linear_rgb[:] = rgb if np.ndim(rgb) == 1 else self.material.diffuse_color[:3]
        if self.normal:
            if self.normal.type != 'TEX_IMAGE' or not self.normal.image or self.normal.projection != 'FLAT':
                self.unsupported(self.normal)
            uv, mapping = _texture_uv(self.normal, self.default_uv)
            if uv:
                pixels = self.snapshot.image_pixels(self.normal.image)
                material.normal_gl = self.snapshot.texture(pixels, self.normal.extension, 2)
                specs[1][index] = (uv, mapping)


class ScalpBindingSnapshot(NamedTuple):
    """Evaluated binding data, independent of native output and Blender's depsgraph lifetime.

    Triangle rows follow Blender's evaluated loop-triangle order. The three
    corners of each row use the marshaled order, including reflection correction.
    """
    uv_layer_name: str | None
    reflected: bool
    eval_vertex_count: int
    eval_tri_verts: 'np.ndarray'
    eval_tri_loops: 'np.ndarray'
    eval_tri_polygons: 'np.ndarray'
    eval_tri_uv: 'np.ndarray | None'


class MeshSnapshot:
    """Own every pointed-to allocation through synchronous solve, including per-slot images."""
    def __init__(self, depsgraph, obj, *, geometry_only=False, explicit_scalp=False,
                 scalp_vertex_group=None, origin=None, center_origin=False, require_scalp_uv=True):
        import numpy as np
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.data
        mesh.calc_loop_triangles()
        tri = mesh.loop_triangles
        if explicit_scalp:
            if len(mesh.vertices) < 3 or not len(tri):
                raise ValueError(f'{obj.name}: evaluated scalp mesh has no triangles')
            if len(mesh.vertices) > 0x7fffffff or len(tri) > 0x7fffffff // 3:
                raise ValueError(f'{obj.name}: evaluated scalp exceeds native signed index limits')
        self.data = MtgInputMesh(struct_size=C.sizeof(MtgInputMesh), abi_version=MTG_ABI_VERSION,
                                 vertex_count=len(mesh.vertices), triangle_count=len(tri))
        self._owners = []
        self._images = {}
        self._views = {}
        xyz = _read(mesh.vertices, 'co', 3, np.float32)
        matrix = np.asarray(evaluated.matrix_world, dtype=np.float64)
        det = np.linalg.det(matrix[:3, :3])
        if not np.isfinite(matrix).all() or det == 0:
            raise ValueError(f'{obj.name}: invalid world transform')
        if center_origin:
            if origin is not None:
                raise ValueError('Choose either a shared mesh origin or a centered origin')
            center = ((xyz.min(axis=0).astype(np.float64) + xyz.max(axis=0)) * .5
                      if len(xyz) else np.zeros(3))
            anchor = matrix[:3, :3] @ center + matrix[:3, 3]
            # Keep near-origin scenes in direct world space; rebase only when
            # far enough from the origin that float32 would lose precision.
            origin = anchor.astype(np.float32) if np.max(np.abs(anchor)) > 16.0 else np.zeros(3, dtype=np.float32)
        self.origin = np.asarray(origin, dtype=np.float64) if origin is not None else np.zeros(3)
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError(f'{obj.name}: invalid mesh origin')
        # Subtract translations before adding local geometry, even in float64.
        shift = matrix[:3, 3] - self.origin
        for start in range(0, len(xyz), 131072):
            block = xyz[start:start + 131072]
            block[:] = block @ matrix[:3, :3].T + shift
        self.data.positions_xyz = self.pointer(xyz, PF)
        ids = _read(tri, 'vertices', 3, np.int32)
        if det < 0:
            ids = np.ascontiguousarray(ids[:, ::-1])
        self.data.triangle_indices = self.pointer(ids, PI)
        if explicit_scalp:
            self._capture_scalp(evaluated, ids, bool(det < 0), scalp_vertex_group, require_scalp_uv)
            return
        if geometry_only:
            return
        loops = _read(tri, 'loops', 3, np.int32)
        if det < 0:
            loops = loops[:, ::-1]
        slots = _read(tri, 'material_index', 1, np.int32).ravel()
        materials = (MtgMaterialView * len(evaluated.material_slots))()
        self._owners.append(materials)
        uv_specs = [{}, {}]
        uv_default = next((layer.name for layer in mesh.uv_layers if layer.active_render), None)
        if uv_default is None and mesh.uv_layers.active:
            uv_default = mesh.uv_layers.active.name
        for i, slot in enumerate(evaluated.material_slots):
            mat = slot.material
            if mat is None:
                slots[slots == i] = -1
                continue
            key = mat.as_pointer()
            if key not in self._views:
                _MaterialSampler(self, mat, uv_default).capture(materials[i], uv_specs, i)
                self._views[key] = i
            else:
                previous = self._views[key]
                materials[i] = materials[previous]
                for specs in uv_specs:
                    if previous in specs:
                        specs[i] = specs[previous]
        if len(materials):
            self.data.material_count = len(materials)
            self.data.materials = materials
            self.data.triangle_material_slot = self.pointer(slots, PI)
        # A strip's longitudinal chart exists even on an untextured material.
        if uv_default:
            for i in range(max(1, len(materials))):
                uv_specs[0].setdefault(i, (uv_default, None))
        # The same triangle-loop gather is used for UVs and corner colors.
        uv_cache, layer_cache = {}, {}
        for field, specs in zip(('triangle_uv', 'normal_triangle_uv'), uv_specs):
            if not specs:
                continue
            signature = tuple((i, name, tuple(map(tuple, m)) if m else None) for i, (name, m) in specs.items())
            if signature not in uv_cache:
                uv = np.zeros((len(tri), 3, 2), np.float32)
                for i, (name, mapping) in specs.items():
                    layer = mesh.uv_layers.get(name)
                    if layer is None:
                        raise ValueError(f'{obj.name}: missing UV layer {name!r}')
                    rows = slice(None) if len(materials) <= 1 else slots == i
                    if name not in layer_cache:
                        layer_cache[name] = _read(layer.uv, 'vector', 2, np.float32)
                    coords = layer_cache[name][loops[rows]]
                    if mapping is not None:
                        m = np.asarray(mapping)
                        coords = coords @ m[:2, :2].T + m[:2, 3]
                    uv[rows] = coords
                uv_cache[signature] = self.pointer(uv, PF)
            setattr(self.data, field, uv_cache[signature])
        color = mesh.color_attributes.active_color
        if color and color.domain in {'POINT', 'CORNER'}:
            rgba = _read(color.data, 'color', 4, np.float32)
            if color.domain == 'CORNER':
                rgba = rgba[loops]
            self.data.color_domain = 1 if color.domain == 'POINT' else 2
            self.data.colors_rgba = self.pointer(rgba, PF)

    def _capture_scalp(self, evaluated, ids, reflected, group_name, require_uv):
        import numpy as np

        mesh = evaluated.data
        tri = mesh.loop_triangles
        layer = next((layer for layer in mesh.uv_layers if layer.active_render), mesh.uv_layers.active)
        if layer is None and require_uv:
            raise ValueError(f'{evaluated.name}: evaluated scalp needs an active render or active UV layer')
        loops = _read(tri, 'loops', 3, np.int32)
        if reflected:
            loops = np.ascontiguousarray(loops[:, ::-1])
        uv = _read(layer.uv, 'vector', 2, np.float32)[loops] if layer is not None else None

        self.face_mask = None
        if group_name is not None:
            group = evaluated.vertex_groups.get(group_name)
            if group is None:
                raise ValueError(f'{evaluated.name}: evaluated scalp has no vertex group {group_name!r}')
            group_index = group.index
            selected = np.fromiter(
                (any(member.group == group_index and member.weight >= 0.5 for member in vertex.groups)
                 for vertex in mesh.vertices), dtype=np.bool_, count=len(mesh.vertices))
            self.face_mask = selected[ids].all(axis=1).astype(np.uint8)
            if not self.face_mask.any():
                raise ValueError(f'{evaluated.name}: group {group_name!r} selects no evaluated triangles '
                                 '(all three vertices must have weight >= 0.5)')
        if uv is not None:
            eligible_uv = uv if self.face_mask is None else uv[self.face_mask != 0]
            corners = eligible_uv.astype(np.float64)
            ab = corners[:, 1] - corners[:, 0]
            ac = corners[:, 2] - corners[:, 0]
            finite = np.isfinite(corners).all()
            if not finite or np.any(ab[:, 0] * ac[:, 1] == ab[:, 1] * ac[:, 0]):
                if require_uv:
                    issue = 'zero-area UVs' if finite else 'non-finite UVs'
                    raise ValueError(f'{evaluated.name}: UV layer {layer.name!r} has {issue} on selected triangles')
                layer = uv = None
            else:
                self.data.triangle_uv = self.pointer(uv, PF)
        polygons = _read(tri, 'polygon_index', 1, np.int32).ravel()
        self.scalp_binding = ScalpBindingSnapshot(layer.name if layer is not None else None, reflected,
                                                  len(mesh.vertices), ids, loops, polygons, uv)

    def pointer(self, array, kind):
        self._owners.append(array)
        return array.ctypes.data_as(kind)

    def image_pixels(self, image):
        import numpy as np
        key = image.as_pointer()
        if key not in self._images:
            w, h = image.size
            if not w or not h or len(image.pixels) != w * h * 4:
                raise ValueError(f'{image.name}: expected a loaded RGBA image')
            pixels = np.empty(w * h * 4, np.float32)
            image.pixels.foreach_get(pixels)
            self._images[key] = pixels.reshape(h, w, 4)
        return self._images[key]

    def texture(self, pixels, extension, encoding):
        wrap = {'REPEAT': 0, 'EXTEND': 1, 'MIRROR': 2, 'CLIP': 3}[extension]
        h, w = pixels.shape[:2]
        view = MtgTextureView(C.sizeof(MtgTextureView), w, h, 0, w * 16, pixels.nbytes,
                              self.pointer(pixels, PF), encoding, wrap, wrap, 0)
        self._owners.append(view)
        return C.pointer(view)


FRONTS = ('AUTO', 'POS_X', 'NEG_X', 'POS_Y', 'NEG_Y')
FACIAL_AXES = FRONTS + ('POS_Z', 'NEG_Z')
_FACIAL_TOPOLOGY_FLAGS = {'AUTO': 0, 'OPEN_SHELL': MTG_FACIAL_FLAG_FORCE_OPEN_SHELL,
                          'CLOSED_VOLUME': MTG_FACIAL_FLAG_FORCE_CLOSED_VOLUME}


@contextmanager
def solve(context, source_object, head_object, options, *, scalp_obj=None, scalp_vertex_group=None,
          scalp_flip_normals=False, neural_flow_model: str | Path | None = None, rebase=False):
    """Yield borrowed output with optional Python-owned ``out.scalp_binding`` provenance.

    With rebase=True, positions and diagnostic coordinates are relative to
    ``out.origin``. Publish that translation on the output objects.

    Head Vertex Group mode supplies a group on ``head_object`` with ``scalp_obj=None``.
    Consumers must finish reading native buffers inside this scope.
    Neural flow is opt-in via a model path or ANY_HAIR_NEURAL_FLOW_ONNX.
    """
    if scalp_vertex_group is not None:
        if scalp_obj is not None or head_object is None or not scalp_vertex_group:
            raise ValueError('Select a scalp object or a non-empty scalp vertex group on the head mesh')
        scalp_obj = head_object
    if scalp_obj is not None:
        if scalp_obj == source_object or scalp_obj.type != 'MESH':
            raise ValueError('Choose a scalp mesh separate from the source hair mesh')
    elif scalp_flip_normals:
        raise ValueError('Flipping scalp normals requires an explicit scalp')

    lib = load_library()
    model_path = neural_flow_model if neural_flow_model is not None else os.environ.get('ANY_HAIR_NEURAL_FLOW_ONNX')
    if model_path:
        solve_native = getattr(lib, 'mtg_solve_groom_with_prior', None)
        resolve_frame = getattr(lib, 'mtg_resolve_canonical_frame', None)
        if solve_native is None or resolve_frame is None:
            raise RuntimeError('The installed native library lacks neural flow support. '
                               'Rebuild and install the AnyHair native DLL before enabling the ONNX prior.')
    elif scalp_obj is None:
        solve_native = lib.mtg_solve_groom
    else:
        solve_native = getattr(lib, 'mtg_solve_groom_ex', None)
        if solve_native is None:
            raise RuntimeError('The installed native library lacks explicit scalp support (mtg_solve_groom_ex). '
                               'Rebuild and install the AnyHair native DLL before using explicit scalp mode.')

    depsgraph = context.evaluated_depsgraph_get()
    source = MeshSnapshot(depsgraph, source_object, center_origin=rebase)
    scalp = None
    scalp_input = None
    if scalp_obj is not None:
        scalp = MeshSnapshot(depsgraph, scalp_obj, explicit_scalp=True,
                             scalp_vertex_group=scalp_vertex_group, origin=source.origin)
        mask = scalp.face_mask
        scalp_input = MtgScalpInputV1(
            struct_size=C.sizeof(MtgScalpInputV1), version=MTG_SCALP_INPUT_V1_VERSION,
            mesh=C.pointer(scalp.data), face_mask_count=mask.size if mask is not None else 0,
            flags=MTG_SCALP_FLAG_FLIP_NORMALS if scalp_flip_normals else 0,
            face_mask=scalp.pointer(mask, C.POINTER(C.c_uint8)) if mask is not None else None)
    head = None
    head_mesh = None
    if head_object is not None:
        if scalp is not None and scalp_obj == head_object:
            # Share evaluated geometry. Collision validation reads the whole mesh,
            # whereas explicit scalp validation checks UVs only on eligible faces.
            head_mesh = MtgInputMesh.from_buffer_copy(scalp.data)
            head_mesh.triangle_uv = None
        else:
            head = MeshSnapshot(depsgraph, head_object, geometry_only=True, origin=source.origin)
            head_mesh = head.data
    cfg = MtgSolveConfig(struct_size=C.sizeof(MtgSolveConfig), abi_version=MTG_ABI_VERSION,
        front_axis=FRONTS.index(options.front_axis),
        parting_mode=('AUTO', 'CENTER', 'LEFT_SIDE', 'RIGHT_SIDE', 'WHORL').index(options.parting_mode),
        seed=options.seed, strand_count=0 if options.auto_budget else options.strand_count,
        points_per_curve=options.points_per_strand, max_macro_locks=options.max_macro_locks,
        thread_count=options.thread_count, flow_precision=('AUTO','COARSE','STANDARD','ULTRA_FINE').index(options.flow_precision),
        meters_per_world_unit=context.scene.unit_settings.scale_length, root_radius_mm=options.root_radius_mm,
        tip_radius_mm=options.tip_radius_mm, volume_loft=options.volume_loft, scalp_inset_ratio=options.scalp_inset_ratio,
        head_clearance_mm=options.head_clearance_mm, depth_step_mm=options.depth_step_mm,
        fallback_color_linear_rgb=(F32 * 3)(*options.root_color),
        head_mesh=C.pointer(head_mesh) if head_mesh is not None else None)
    out = MtgOutputGroom(struct_size=C.sizeof(MtgOutputGroom), abi_version=MTG_ABI_VERSION)
    try:
        if model_path:
            from .neural_flow import predict

            frame = MtgCanonicalFrameV1()
            status = resolve_frame(C.byref(source.data), C.byref(cfg), C.byref(frame))
            if status:
                error = (lib.mtg_last_error() or b'').decode('utf-8', 'replace')
                raise RuntimeError(f'mtg_resolve_canonical_frame returned {status}: {error}')
            v = _view(source.data.positions_xyz, source.data.vertex_count, 3)
            f = _view(source.data.triangle_indices, source.data.triangle_count, 3)
            prediction = predict(model_path, v, f, frame)
            prior = MtgNeuralFlowPriorV1(
                struct_size=C.sizeof(MtgNeuralFlowPriorV1), face_count=source.data.triangle_count,
                face_dir_canonical_xyz=prediction.face_dir_canonical_xyz.ctypes.data_as(PF),
                face_confidence=prediction.face_confidence.ctypes.data_as(PF),
                halfedge_cut_prob=prediction.halfedge_cut_prob.ctypes.data_as(PF),
            )
            status = solve_native(C.byref(source.data), C.byref(cfg),
                                  C.byref(scalp_input) if scalp_input is not None else None,
                                  C.byref(prior), C.byref(out))
            del prior, prediction, v, f
        elif scalp_input is None:
            status = solve_native(C.byref(source.data), C.byref(cfg), C.byref(out))
        else:
            status = solve_native(C.byref(source.data), C.byref(cfg), C.byref(scalp_input), C.byref(out))
        if status:
            error = (lib.mtg_last_error() or b'').decode('utf-8', 'replace')
            raise RuntimeError(f'{solve_native.__name__} returned {status}: {error}')
        if not out.stats_json or not out.owner:
            raise RuntimeError('ABI 101 success returned an incomplete owned groom')
        out.scalp_binding = scalp.scalp_binding if scalp is not None else None
        out.origin = source.origin
        out.diagnostics = _read_diagnostics(out)
        # Native input borrows have ended. Only the Python binding provenance is retained.
        del source, head, head_mesh, cfg, scalp, scalp_input
        yield out
    finally:
        lib.mtg_free_groom(C.byref(out))


def make_facial_config(options, meters_per_unit, *, base=None, collider=None):
    if not 0 < meters_per_unit < float('inf'):
        raise ValueError('Scene scale must be finite and positive')
    from .presets import FACIAL_PRESETS

    preset = FACIAL_PRESETS[options.facial_preset]
    forward = FACIAL_AXES.index(options.facial_forward_axis)
    up = FACIAL_AXES.index(options.facial_up_axis)
    if forward and up and (forward - 1) // 2 == (up - 1) // 2:
        raise ValueError('Facial forward and up must use different axes')
    # Automatic calibration already measures the sculpt in world units.
    scale = options.facial_scale_mult * (1.0 if options.facial_auto_scale else meters_per_unit)
    if not 0 < scale <= 1000:
        raise ValueError('Facial scale multiplier is outside the native range (0, 1000]')
    # Artist scales stay relative in the UI and CLI plan. Apply the baseline once, here.
    length, density, width = preset['scales']
    length *= options.facial_length_scale
    density *= options.facial_density_scale
    width *= options.facial_width_scale
    if width > 16.:
        raise ValueError('Facial width exceeds the facial v1 limit of 16 after preset scaling')
    return MtgFacialGroomConfig(
        struct_size=C.sizeof(MtgFacialGroomConfig), version=MTG_FACIAL_GROOM_V1_VERSION,
        preset=preset['native'], flags=_FACIAL_TOPOLOGY_FLAGS[options.facial_topology_mode],
        guide_count=options.max_macro_locks, render_count=0 if options.auto_budget else options.strand_count,
        points_per_curve=0 if options.auto_budget else options.points_per_strand,
        seed=options.seed, forward_axis=forward, up_axis=up,
        auto_scale_normalize=options.facial_auto_scale, thread_count=min(options.thread_count, 256),
        length_scale=length, density_scale=density, width_scale=width, launch_angle_deg=options.facial_launch_angle_deg,
        clump_strength=options.facial_clump_strength, frizz_strength=options.facial_frizz_strength,
        curl_strength=options.facial_curl_strength, edge_feather=options.facial_edge_feather,
        mouth_setback=options.facial_mouth_setback_mm, manual_scale_mult=scale,
        base_mesh=C.pointer(base) if base is not None else None,
        collider_mesh=C.pointer(collider) if collider is not None else None,
    )


@contextmanager
def solve_facial(context, source_object, options, *, base_object=None, base_vertex_group=None,
                 base_flip_normals=False, collider_object=None):
    """Yield ABI 101 output in the source's shared rebased frame."""
    for role, obj in (('binding skin', base_object), ('collider', collider_object)):
        if obj is not None and (obj == source_object or obj.type != 'MESH'):
            raise ValueError(f'Choose a {role} mesh separate from the source sculpt')
    if base_object is None and (base_vertex_group is not None or base_flip_normals):
        raise ValueError('A facial skin mesh is required for a vertex group or normal flip')
    lib = load_library()
    solve_native = getattr(lib, 'mtg_solve_facial_groom_v1', None)
    if solve_native is None:
        raise RuntimeError('This native library lacks Facial Hair support. Update the AnyHair native library.')
    depsgraph = context.evaluated_depsgraph_get()
    source = MeshSnapshot(depsgraph, source_object, center_origin=True)
    base = base_input = collider = None
    if base_object is not None:
        base = MeshSnapshot(depsgraph, base_object, explicit_scalp=True, require_scalp_uv=False,
                            scalp_vertex_group=base_vertex_group, origin=source.origin)
        mask = base.face_mask
        base_input = MtgScalpInputV1(
            struct_size=C.sizeof(MtgScalpInputV1), version=MTG_SCALP_INPUT_V1_VERSION,
            mesh=C.pointer(base.data), face_mask_count=mask.size if mask is not None else 0,
            flags=MTG_SCALP_FLAG_FLIP_NORMALS if base_flip_normals else 0,
            face_mask=base.pointer(mask, C.POINTER(C.c_uint8)) if mask is not None else None,
        )
    if collider_object is not None:
        collider = MeshSnapshot(depsgraph, collider_object, geometry_only=True, origin=source.origin)
    cfg = make_facial_config(options, context.scene.unit_settings.scale_length, base=base_input,
                             collider=collider.data if collider is not None else None)
    out = MtgOutputGroom(struct_size=C.sizeof(MtgOutputGroom), abi_version=MTG_ABI_VERSION)
    try:
        status = solve_native(C.byref(source.data), C.byref(cfg), C.byref(out))
        if status:
            error = (lib.mtg_last_error() or b'').decode('utf-8', 'replace')
            raise RuntimeError(f'mtg_solve_facial_groom_v1 returned {status}: {error}')
        if not out.stats_json or not out.owner:
            raise RuntimeError('ABI 101 success returned an incomplete owned facial groom')
        out.scalp_binding = base.scalp_binding if base is not None else None
        out.origin = source.origin
        out.diagnostics = _read_diagnostics(out)
        if out.diagnostics.get('solver_mode') != 'facial':
            raise RuntimeError('Native facial solve returned invalid mode diagnostics')
        del source, base, base_input, collider, cfg
        yield out
    finally:
        lib.mtg_free_groom(C.byref(out))


def _view(ptr, count, width=1):
    """A zero-copy NumPy view, valid only inside solve()."""
    import numpy as np
    if not ptr:
        raise ValueError('Native groom has a null required buffer')
    return np.ctypeslib.as_array(ptr, shape=(count * width,)).reshape(count, width)


def write_scalp(mesh, scalp):
    import numpy as np
    n, f = scalp.vertex_count, scalp.triangle_count
    xyz = _view(scalp.positions_xyz, n, 3)
    triangles = _view(scalp.triangle_indices, f, 3)
    uv = _view(scalp.vertex_uv, n, 2)
    mesh.vertices.add(n)
    mesh.vertices.foreach_set('co', xyz.ravel())
    mesh.loops.add(3 * f)
    mesh.loops.foreach_set('vertex_index', triangles.ravel())
    mesh.polygons.add(f)
    mesh.polygons.foreach_set('loop_start', np.arange(0, 3 * f, 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.uv_layers.new(name='UVMap').uv.foreach_set('vector', uv[triangles].ravel())


# ABI field -> Blender name/type/width. Scalar fields retain their ABI spelling.
_CURVE_FORMAT = {
    'root_uv': ('surface_uv_coordinate', 'FLOAT2', 2),
    'root_triangle': ('xpbd_root_triangle', 'INT', 1),
    'root_barycentric': ('xpbd_root_barycentric', 'FLOAT_VECTOR', 3),
    'volume_depth': ('curve_volume_depth', 'FLOAT', 1),
    'feather_tip': ('feather_tip', 'BOOLEAN', 1),
}
_POINT_FORMAT = {
    'source_color_rgba': ('source_color', 'FLOAT_COLOR', 4),
    'clump_offset_xyz': ('clump_offset', 'FLOAT_VECTOR', 3),
    'ribbon_spread_xyz': ('ribbon_spread', 'FLOAT_VECTOR', 3),
    'ribbon_normal_xyz': ('ribbon_normal', 'FLOAT_VECTOR', 3),
    'surf_normal_xyz': ('surf_normal', 'FLOAT_VECTOR', 3),
}


def _attribute(hair, name, domain, kind, values):
    attr = hair.attributes.get(name) or hair.attributes.new(name, kind, domain)
    if attr.domain != domain or attr.data_type != kind:
        raise ValueError(f'{name}: unexpected Blender attribute format')
    prop = {'FLOAT2': 'vector', 'FLOAT_VECTOR': 'vector', 'FLOAT_COLOR': 'color'}.get(kind, 'value')
    attr.data.foreach_set(prop, values.reshape(-1))


_HOLD_BATCH_POINTS = 65_536


def dynamics_fields(arc, offsets, regions, points, *, has_mount, emergence_length, scalp_gather_end=None,
                    hold_through_emergence=False, reuse_station=False):
    """Build the physical hold envelope. A reused station buffer is borrowed read-only."""
    import numpy as np

    first, tip = offsets[:-1], offsets[1:] - 1
    end = None
    if scalp_gather_end is not None:
        end = np.asarray(scalp_gather_end, dtype=np.int64)
        if end.shape != first.shape or np.any(end < 2) or np.any(end >= tip - first):
            raise ValueError('Invalid scalp gather boundaries')
        _validate_bind_stations(arc, offsets)
        station = arc.astype(np.float32, copy=not reuse_station)
    else:
        # Legacy grooms supply an ombre factor instead of authored bind knots.
        station = arc if reuse_station and arc.dtype == np.float32 else None
        if station is not None:
            if np.any(arc[first].view(np.uint32) != 0) or np.any(arc[tip] != 1.):
                station = None
            else:
                for i in range(0, len(arc), _HOLD_BATCH_POINTS):
                    block = arc[i:i + _HOLD_BATCH_POINTS]
                    if not ((block >= 0.) & (block <= 1.)).all():
                        station = None
                        break
        if station is None:
            station = np.empty(len(arc), dtype=np.float32)
            np.clip(arc, 0., 1., out=station)
            station[first], station[tip] = 0., 1.

    hold = np.empty(len(points), dtype=np.float32)
    carry = 0.
    a = 0
    while a < len(first):
        lo = int(offsets[a])
        b = max(a + 1, int(np.searchsorted(offsets, lo + _HOLD_BATCH_POINTS, side='right')) - 1)
        hi = int(offsets[b])
        roots, tips = first[a:b] - lo, tip[a:b] - lo
        lengths = tips - roots + 1
        delta = np.diff(points[lo:hi], axis=0)
        edge = np.empty(hi - lo, dtype=np.float32)
        np.sqrt(np.einsum('ij,ij->i', delta, delta), out=edge[1:])
        edge[roots] = 0.
        del delta
        # Seed the same ordered float64 sum used by the full-buffer version.
        distance = np.empty(hi - lo, dtype=np.float64)
        distance[0] = carry
        distance[1:] = edge[1:]
        np.cumsum(distance, out=distance)
        carry = distance[-1]
        start = distance[roots]
        width = emergence_length
        if end is not None:
            gather = distance[roots + end[a:b]]
            if hold_through_emergence:
                start = gather
                width = np.maximum(1e-8, np.minimum(emergence_length, .4 * (distance[tips] - gather)))
            else:
                prefix = gather - start
                start = start + .52 * prefix
                width = np.maximum(emergence_length, .68 * prefix)
        distance -= np.repeat(start, lengths)
        distance /= np.repeat(width, lengths) if end is not None else width
        t = np.clip(distance, 0., 1., out=distance)
        result = hold[lo:hi]
        result[:] = 1. - t**3 * (10. + t * (-15. + 6. * t))
        if has_mount:
            result[np.repeat(np.isin(regions[a:b], (0, 1)), lengths)] = 1.
        a = b
    return station, hold


def _validate_bind_stations(station, offsets):
    """Authored knots must be usable for interpolation on every open curve."""
    import numpy as np

    if (not np.isfinite(station).all() or np.any(station[offsets[:-1]] != 0.)
            or np.any(station[offsets[1:] - 1] != 1.)):
        raise ValueError('Native groom requires finite bind stations from 0 to 1')
    unordered = station[1:] <= station[:-1]
    unordered[offsets[1:-1] - 1] = False
    if np.any(unordered):
        raise ValueError('Native groom has nonmonotone bind stations')


def facial_dynamics_fields(station, offsets, gather_end=None):
    """Keep the native guide stations and hold the first part of every bristle."""
    import numpy as np

    roots, tips = offsets[:-1], offsets[1:] - 1
    if gather_end is not None and (gather_end.shape != roots.shape or np.any(gather_end < 2)
                                   or np.any(gather_end >= tips - roots)):
        raise ValueError('Native facial groom has invalid gather boundaries')
    _validate_bind_stations(station, offsets)
    t = np.clip((station - .14) / .51, 0., 1.)
    hold = 1. - t * t * (3. - 2. * t)
    return station, hold


# Reserved compatibility buffers remain in the ABI. The current Finish
# graph uses surf_normal and finish_allowance for its cross-section.
_LEGACY_FINISH_FIELDS = frozenset(('ribbon_spread_xyz', 'ribbon_normal_xyz', 'ribbon_finish', 'flyaway_gain'))
_GUIDE_RENDER_FIELDS = frozenset(('clump_offset_xyz', 'finish_allowance', 'outward_allowance'))


def _read_diagnostics(out):
    if not out.stats_json or not out.stats_json_byte_count:
        raise ValueError('Missing native groom diagnostics')
    info = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count))
    if not isinstance(info, dict):
        raise ValueError('Native groom diagnostics must be a JSON object')
    return info


def _validate_guide_invariants(out, *, facial):
    """Check both halves of the native output before mutating either Curves datablock."""
    import numpy as np

    split, total = out.stats.guide_curve_count, out.curve_count
    if not 0 < split < total or total - split != out.stats.render_curve_count:
        raise ValueError('Invalid guide/render partitions in native groom')
    off = _view(out.curves.offsets, total + 1).ravel()
    if off[0] != 0 or off[-1] != out.point_count or np.any(np.diff(off.astype(np.int64)) < 4):
        raise ValueError('Invalid native curve offsets (cubic curves require at least four controls)')

    def column(name):
        return _view(getattr(out.curves, name), total).ravel()

    flags = column('groom_guide')
    if np.any(flags[:split] != 1) or np.any(flags[split:] != 0):
        raise ValueError('Native groom_guide flags disagree with the guide prefix')
    donor = column('guide_curve_index')
    if not np.array_equal(donor[:split], np.arange(split)):
        raise ValueError('Each native guide must reference itself')
    if np.any((donor[split:] < 0) | (donor[split:] >= split)):
        raise ValueError('Native render donor is outside the guide prefix')

    locks = column('lock_id')
    count = out.stats.macro_lock_count
    if facial:
        # Facial parents name macro centers, never attachments or motion donors.
        centers = column('parent_lock_id')
        if not np.array_equal(locks, donor):
            raise ValueError('Facial lock_id must equal guide_curve_index')
        if (not 0 < count <= split or np.any((centers < 0) | (centers >= count))
                or not np.array_equal(centers[:count], np.arange(count))
                or not np.array_equal(centers, centers[donor])):
            raise ValueError('Invalid facial macro center in parent_lock_id')
        if np.any(column('parent_u') != -1) or np.any(_view(out.points.parent_point_u, out.point_count) != -1):
            raise ValueError('Facial macro groups require scalp-pinned parent stations')
    elif (not 0 < count <= split or np.any((locks < 0) | (locks >= count))
          or not np.array_equal(locks[split:], locks[donor[split:]])):
        raise ValueError('Invalid head-hair motion lock or donor mismatch')

    station = _view(out.points.xpbd_bind_u, out.point_count).ravel()
    _validate_bind_stations(station, off)
    return off, station


def write_curves(hair, out, *, guides, diagnostics=None):
    import numpy as np
    info = diagnostics if diagnostics is not None else getattr(out, 'diagnostics', None)
    if info is None:
        # Direct callers may construct an output without using solve().
        out.diagnostics = info = _read_diagnostics(out)
    facial = info.get('solver_mode') == 'facial'
    off, stations = _validate_guide_invariants(out, facial=facial)
    split, total = out.stats.guide_curve_count, out.curve_count
    a, b = (0, split) if guides else (split, total)
    lengths = np.diff(off[a:b + 1])
    start, stop = int(off[a]), int(off[b])
    hair.add_curves(lengths.tolist())
    # An endpoint-clamped cubic B-spline gives every emitted render fiber
    # and master guide C2 continuity and passes through its UV-pinned root.
    hair.set_types(type='NURBS')
    _attribute(hair, 'nurbs_order', 'CURVE', 'INT8', np.full(len(lengths), 4, dtype=np.int32))
    _attribute(hair, 'knots_mode', 'CURVE', 'INT8', np.ones(len(lengths), dtype=np.int32))
    for field, dtype in MtgCurveBuffers._fields_:
        if field == 'offsets':
            continue
        name, kind, width = _CURVE_FORMAT.get(field, (field, 'INT' if dtype is PI else 'FLOAT', 1))
        values = _view(getattr(out.curves, field), total, width)[a:b]
        if kind == 'BOOLEAN':
            values = values.view(np.bool_)
        _attribute(hair, name, 'CURVE', kind, values)
        if field == 'root_uv':
            _attribute(hair, 'groom_root_uv', 'CURVE', kind, values)
    reference = None
    local = off[a:b + 1] - start
    xyz_local = _view(out.points.positions_xyz, out.point_count, 3)[start:stop]
    hair.position_data.foreach_set('vector', xyz_local.ravel())
    for field, _ in MtgPointBuffers._fields_:
        if field in ('positions_xyz', 'xpbd_bind_u') or field in _LEGACY_FINISH_FIELDS:
            continue
        if guides and field in _GUIDE_RENDER_FIELDS:
            continue
        name, kind, width = _POINT_FORMAT.get(field, (field, 'FLOAT', 1))
        values = _view(getattr(out.points, field), out.point_count, width)[start:stop]
        _attribute(hair, name, 'POINT', kind, values)
        if field == 'source_color_rgba':
            reference = np.median(values[::max(1, len(values) // 4096), :3], axis=0).tolist()
        if field == 'radius' and guides:
            _attribute(hair, 'groom_width', 'POINT', 'FLOAT', values * 2)
    regions = _view(out.curves.updo_region, total)[a:b, 0]
    gather_end = _view(out.curves.scalp_gather_end, total)[a:b, 0]
    station = stations[start:stop]
    if facial:
        bind_u, hold = facial_dynamics_fields(station, local, gather_end)
    else:
        bind_u, hold = dynamics_fields(
            station, local, regions, xyz_local, has_mount='updo_mount_world' in info,
            emergence_length=info['skull_radius_world'] * .05, scalp_gather_end=gather_end,
            hold_through_emergence=True, reuse_station=True,
        )
    _attribute(hair, 'xpbd_surface_hold', 'POINT', 'FLOAT', hold)
    _attribute(hair, ATTR_XPBD_BIND_U, 'POINT', 'FLOAT', bind_u)
    return reference
