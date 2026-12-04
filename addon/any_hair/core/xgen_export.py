"""Export static AnyHair grooms to Maya's Y-up world space in centimetres.

The curve archive stands alone for Maya's Curve to Spline cache input. A
separate PolyMesh archive allows importing the original UV binding surface
without also importing NURBS curves. Both files bake the same world basis,
(x, y, z) -> (x, z, -y). Import into a Y-up Maya scene at identity transforms.

AnyHair's endpoint-clamped NURBS are written as open cubic B-splines with
explicit endpoint knots. Authored polylines keep degree one. Alembic declares
one curve type per schema, so unsupported or mixed spline bases are rejected.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
import operator
import os
from pathlib import Path
import re
import shutil
from struct import pack
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, BinaryIO, Callable, Iterator, Sequence

import numpy as np

# Share the existing dependency-free Ogawa primitive encoding. The XGen
# profile owns its schema, keys, and archive metadata independently of UE.
from .ue_groom_export import _Ogawa, _BOOL, _DATA, _F32, _F64, _INT32, _UINT8

if TYPE_CHECKING:
    import bpy


XGEN_GUIDES = "XGEN_GUIDES"
XGEN_INTERACTIVE = "XGEN_INTERACTIVE"
MAYA_BASIS = np.array(((1., 0., 0.), (0., 0., 1.), (0., -1., 0.)))
MAYA_BASIS.flags.writeable = False

_UINT32 = 5  # Alembic Util::kUint32POD, required for indexed geom params.
_CURVES = "AbcGeom_Curve_v2"
_MESH = "AbcGeom_PolyMesh_v1"
_XFORM = "AbcGeom_Xform_v3"
# OCurvesSchema::calcBasisAndType stores type, wrap, basis, basis.
_LINEAR = bytes((1, 0, 0, 0))
_CUBIC_BSPLINE = bytes((0, 0, 2, 2))


@dataclass(frozen=True)
class XGenExportResult:
    abc_path: Path
    scalp_path: Path | None
    script_path: Path | None
    profile: str
    curve_count: int
    point_count: int
    scalp_face_count: int
    unit_scale_cm: float


@dataclass(frozen=True)
class XGenCurveData:
    """Concatenated Maya-space CVs and per-CV diameters, in centimetres.

    Each curve has one count, root UV, ID and group ID. RGB is optional and
    per CV. Degree 3 means an open, uniform, endpoint-clamped B-spline.
    """

    points: np.ndarray
    n_vertices: np.ndarray
    width: np.ndarray
    root_uv: np.ndarray
    groom_id: np.ndarray
    groom_group_id: np.ndarray
    groom_color: np.ndarray | None = None
    degree: int = 1


@dataclass(frozen=True)
class XGenScalpData:
    """Maya-space vertices and unit normals, with right-handed face loops.

    Normals are per corner. UVs are per corner unless supplied as an indexed
    table, in which case uv_indices has one index per corner. Face sequences
    may contain different polygon sizes. Corner data follows face order.
    """

    vertices: np.ndarray
    faces: Sequence[Sequence[int]] | np.ndarray
    uv: np.ndarray
    normals: np.ndarray
    uv_indices: np.ndarray | None = None
    uv_name: str = "UVMap"


class _XGenOgawa(_Ogawa):
    def finish(self, top: int) -> None:
        archive = self.group((self.data(pack("<i", 0)), self.data(pack("<i", 10809)), top,
                              self.data(b"_ai_Application=AnyHair;_ai_Description=Maya XGen (Y-up cm)"),
                              self.data(pack("<IdId", 1, 1., 1, 0.)), _DATA))
        self.file.seek(5)
        self.file.write(b"\xff\0\1" + pack("<Q", archive))


def _scale_cm(value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.:
        raise ValueError("scale_cm must be finite and greater than zero")
    return value


def blender_to_maya_cm(points: np.ndarray | Sequence[Sequence[float]], scale_cm: float = 100.) -> np.ndarray:
    """Rotate Blender world points to Maya Y-up and scale by cm per Blender unit."""
    values = np.asarray(points, dtype=np.float64)
    if values.ndim == 0 or values.shape[-1] != 3 or not np.isfinite(values).all():
        raise ValueError("Points must contain finite XYZ values")
    with np.errstate(over="ignore", invalid="ignore"):
        converted = (values @ MAYA_BASIS.T) * _scale_cm(scale_cm)
    if not np.isfinite(converted).all():
        raise ValueError("Points exceed the Maya centimetre coordinate range")
    return np.ascontiguousarray(converted)


def _floats(values: np.ndarray, label: str, columns: int = 0) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(values, dtype="<f4")
    shape_matches = (array.ndim == 2 and array.shape[1] == columns) if columns else array.ndim == 1
    if not shape_matches or not np.isfinite(array).all():
        shape = f"(N, {columns})" if columns else "(N,)"
        raise ValueError(f"{label} must be a finite float32 array of shape {shape}")
    return np.ascontiguousarray(array)


def _indices(values: np.ndarray, label: str, dtype: str = "<i4") -> np.ndarray:
    array = np.asarray(values)
    if (array.ndim != 1 or array.dtype.kind not in "iu"
            or np.any(array < 0) or np.any(array > np.iinfo(dtype).max)):
        raise ValueError(f"{label} must be a one-dimensional array of nonnegative {np.dtype(dtype).name} values")
    return np.ascontiguousarray(array, dtype=dtype)


def _validate_curves(curves: XGenCurveData) -> XGenCurveData:
    if curves.degree not in (1, 3):
        raise ValueError("XGen supports linear or endpoint-clamped cubic curves")
    points = _floats(curves.points, "Curve points", 3)
    counts = _indices(curves.n_vertices, "Curve counts")
    width = _floats(curves.width, "Curve widths")
    uv = _floats(curves.root_uv, "Curve root UVs", 2)
    ids = _indices(curves.groom_id, "Curve IDs")
    groups = _indices(curves.groom_group_id, "Curve group IDs")
    color = None if curves.groom_color is None else _floats(curves.groom_color, "Curve RGB", 3)
    if not len(counts) or np.any(counts <= curves.degree) or counts.sum(dtype=np.int64) != len(points):
        raise ValueError(f"Curve counts must total the CV count and have at least {curves.degree + 1} points per curve")
    if len(width) != len(points) or np.any(width < 0.):
        raise ValueError("Curve widths need one nonnegative diameter per CV")
    if any(len(values) != len(counts) for values in (uv, ids, groups)):
        raise ValueError("Curve root UVs, IDs and group IDs need one value per curve")
    if color is not None and len(color) != len(points):
        raise ValueError("Curve RGB needs one value per CV")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Curve IDs must be unique")
    return XGenCurveData(points, counts, width, uv, ids, groups, color, curves.degree)


def _uv_name(name: str) -> str:
    # The shared writer uses the one-byte Ogawa size hint and ASCII metadata.
    if not name or len(name) > 120 or any(not 32 <= ord(c) < 127 or c in ";=" for c in name):
        raise ValueError("The scalp UV name must be nonempty ASCII without ';' or '=' and at most 120 characters")
    return name


def _validate_scalp(scalp: XGenScalpData) -> XGenScalpData:
    vertices = _floats(scalp.vertices, "Scalp vertices", 3)
    faces = tuple(_indices(face, "Scalp face indices") for face in scalp.faces)
    uv = _floats(scalp.uv, "Scalp UVs", 2)
    normals = _floats(scalp.normals, "Scalp corner normals", 3)
    if not len(vertices) or not faces or any(len(face) < 3 for face in faces):
        raise ValueError("The binding scalp needs vertices and polygon faces of at least three corners")
    if any(np.any(face >= len(vertices)) for face in faces):
        raise ValueError("Scalp face index is outside the vertex array")
    loops = sum(map(len, faces))
    if len(normals) != loops or not np.allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-4, rtol=0.):
        raise ValueError("The binding scalp needs one unit normal per face corner")
    if scalp.uv_indices is None:
        if len(uv) != loops:
            raise ValueError("The binding scalp needs a UV for every face corner")
        uv_indices = np.arange(loops, dtype="<u4")
    else:
        uv_indices = _indices(scalp.uv_indices, "Scalp UV indices", "<u4")
        if len(uv_indices) != loops or np.any(uv_indices >= len(uv)):
            raise ValueError("Scalp UV indices do not cover the face corners or are out of range")
    return XGenScalpData(vertices, faces, uv, normals, uv_indices, _uv_name(scalp.uv_name))


def _geom_meta(scope: str, pod: str, extent: int, *, interpretation: str = "", source: str = "") -> str:
    tags = f"arrayExtent=1;geoScope={scope};"
    if interpretation:
        tags += f"interpretation={interpretation};"
    tags += f"isGeomParam=true;podExtent={extent};podName={pod}"
    return tags + (f";sourceName={source}" if source else "")


def _clamped_knots(counts: np.ndarray) -> np.ndarray:
    # AbcExport/MayaNurbsCurveWriter.cpp pads Maya's shortened knot array
    # by one entry at each end. AbcImport/NurbsCurveHelper.cpp trims them.
    # n CVs -> n + 4 knots in Alembic, with multiplicity 4 at each end.
    knots = np.empty(int(counts.sum(dtype=np.int64)) + 4 * len(counts), dtype="<f4")
    by_count: dict[int, np.ndarray] = {}
    offset = 0
    for count in counts:
        n = int(count)
        sequence = by_count.get(n)
        if sequence is None:
            sequence = np.empty(n + 4, dtype="<f4")
            sequence[:4] = 0.
            sequence[4:-4] = np.arange(1, n - 3, dtype="<f4")
            sequence[-4:] = n - 3
            by_count[n] = sequence
        knots[offset:offset + n + 4] = sequence
        offset += n + 4
    return knots


def _geom_object(writer: _XGenOgawa, name: str, schema: str, points: np.ndarray, fields: tuple):
    geometry_meta = f"schema={schema};schemaBaseType=AbcGeom_GeomBase_v1"
    geom = writer.compound(".geom", (
        writer.leaf(".selfBnds", _F64, 6, pack("<6d", *points.min(axis=0), *points.max(axis=0)),
                    meta="interpretation=box"),
        writer.leaf("P", _F32, 3, points, array=True, meta="geoScope=vtx;interpretation=point"),
        *fields,
    ), geometry_meta)
    return writer.object(name, geometry_meta + f";schemaObjTitle={schema}:.geom", writer.compound("", (geom,)))


def _curve_object(writer: _XGenOgawa, name: str, data: XGenCurveData):
    def param(name: str, values: np.ndarray, scope: str, extent: int = 1, *, integer: bool = False,
              interpretation: str = ""):
        pod, pod_name = (_INT32, "int32_t") if integer else (_F32, "float32_t")
        return writer.leaf(name, pod, extent, values, array=True,
                           meta=_geom_meta(scope, pod_name, extent, interpretation=interpretation))

    width = param("width", data.width, "vtx")
    uv = param("uv", data.root_uv, "uni", 2, interpretation="vector")
    arbitrary = [replace(uv, name="groom_root_uv"), replace(width, name="groom_width"),
                 param("groom_id", data.groom_id, "uni", integer=True),
                 param("groom_group_id", data.groom_group_id, "uni", integer=True)]
    if data.groom_color is not None:
        arbitrary.append(param("groom_color", data.groom_color, "vtx", 3, interpretation="rgb"))
    fields = (
        writer.leaf("nVertices", _INT32, 1, data.n_vertices, array=True),
        writer.leaf("curveBasisAndType", _UINT8, 4, _CUBIC_BSPLINE if data.degree == 3 else _LINEAR),
        width, uv, writer.compound(".arbGeomParams", tuple(arbitrary)),
    )
    if data.degree == 3:
        fields += (writer.leaf(".knots", _F32, 1, _clamped_knots(data.n_vertices), array=True),)
    return _geom_object(writer, name, _CURVES, data.points, fields)


def _reversed_corners(counts: np.ndarray) -> np.ndarray:
    if np.all(counts == counts[0]):
        return np.arange(counts.sum(dtype=np.int64)).reshape(-1, int(counts[0]))[:, ::-1].ravel()
    ends = np.cumsum(counts, dtype=np.int64)
    starts = ends - counts
    return np.repeat(starts + ends - 1, counts) - np.arange(ends[-1])


def _polymesh_object(writer: _XGenOgawa, scalp: XGenScalpData):
    counts = np.array([len(face) for face in scalp.faces], dtype="<i4")
    # Both Maya and Blender reverse the on-disk PolyMesh corner order when
    # importing. Apply the same permutation to indices, UVs, and normals.
    permutation = _reversed_corners(counts)
    indices = np.concatenate(scalp.faces)[permutation]
    uv_meta = _geom_meta("fvr", "float32_t", 2, interpretation="vector", source=scalp.uv_name)
    uv = writer.compound("uv", (
        writer.leaf(".vals", _F32, 2, scalp.uv, array=True, meta=uv_meta),
        writer.leaf(".indices", _UINT32, 1, scalp.uv_indices[permutation], array=True),
    ), uv_meta)
    return _geom_object(writer, "Scalp", _MESH, scalp.vertices, (
        writer.leaf(".faceIndices", _INT32, 1, indices, array=True),
        writer.leaf(".faceCounts", _INT32, 1, counts, array=True),
        uv,
        writer.leaf("N", _F32, 3, scalp.normals[permutation], array=True,
                    meta=_geom_meta("fvr", "float32_t", 3, interpretation="normal")),
    ))


def _write_archive(stream: BinaryIO, curves: XGenCurveData | None, scalp: XGenScalpData | None,
                   profile: str, root_name: str) -> None:
    writer = _XGenOgawa(stream)
    children = []
    if curves is not None:
        children.append(_curve_object(writer, "Guides" if profile == XGEN_GUIDES else "InteractiveGroom", curves))
    if scalp is not None:
        children.append(_polymesh_object(writer, scalp))
    xform_meta = f"schema={_XFORM}"
    xform = writer.compound(".xform", (
        writer.leaf(".inherits", _BOOL, 1, b"\1"),
        writer.leaf(".ops", _UINT8, 1, b"\x30"),  # Matrix operation.
        writer.leaf(".vals", _F64, 16, pack("<16d", *(float(i % 5 == 0) for i in range(16)))),
    ), xform_meta)
    root = writer.object(root_name, xform_meta + f";schemaObjTitle={_XFORM}:.xform",
                         writer.compound("", (xform,)), tuple(children))
    _, top, _ = writer.object("", "", writer.compound("", ()), (root,))
    writer.finish(top)


def _abc_path(filename: str | Path, profile: str) -> Path:
    if profile not in (XGEN_GUIDES, XGEN_INTERACTIVE):
        raise ValueError(f"Unsupported XGen export profile: {profile!r}")
    path = Path(filename).expanduser().absolute()
    if path.suffix.lower() != ".abc":
        raise ValueError("XGen export requires an .abc filename")
    if not path.parent.is_dir():
        raise ValueError(f"XGen export directory does not exist: {path.parent}")
    return path


def _publish_outputs(outputs: Sequence[tuple[Path, Callable[[BinaryIO], None]]]) -> None:
    for destination, _ in outputs:
        if destination.exists() and not destination.is_file():
            raise ValueError(f"XGen output path is not a file: {destination}")
    # Serialize the entire set on the destination filesystem. Save existing
    # companions in the staging directory so a failed replace can be rolled back.
    with TemporaryDirectory(dir=outputs[-1][0].parent, prefix=".anyhair-xgen-") as directory:
        staged: list[tuple[Path, Path, Path | None]] = []
        for index, (destination, write) in enumerate(outputs):
            pending = Path(directory) / f"{index}.pending"
            with pending.open("wb") as stream:
                write(stream)
            backup = None
            if len(outputs) > 1 and index != len(outputs) - 1 and destination.is_file():
                backup = Path(directory) / f"{index}.prior"
                try:
                    os.link(destination, backup)
                except OSError:
                    shutil.copyfile(destination, backup)
            staged.append((pending, destination, backup))
        published: list[tuple[Path, Path | None]] = []
        try:
            for pending, destination, backup in staged:
                pending.replace(destination)
                published.append((destination, backup))
        except OSError:
            for destination, backup in reversed(published):
                if backup is None:
                    destination.unlink(missing_ok=True)
                else:
                    backup.replace(destination)
            raise


def write_xgen_alembic(
    filepath: str | Path,
    curves: XGenCurveData | None = None,
    scalp: XGenScalpData | None = None,
    *,
    profile: str = XGEN_GUIDES,
    root_name: str = "AnyHair_XGen",
) -> Path:
    """Write a static Ogawa archive from pure Maya-space centimetre data."""
    path = _abc_path(filepath, profile)
    if curves is None and scalp is None:
        raise ValueError("An XGen archive needs curves, a scalp mesh, or both")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", root_name):
        raise ValueError("root_name must be an ASCII Maya DAG name")
    curves = None if curves is None else _validate_curves(curves)
    scalp = None if scalp is None else _validate_scalp(scalp)
    _publish_outputs(((path, lambda stream: _write_archive(stream, curves, scalp, profile, root_name)),))
    return path


def _collection_values(collection, field: str, dtype: np.dtype | type, extent: int = 0) -> np.ndarray:
    shape = (len(collection), extent) if extent else (len(collection),)
    values = np.empty(shape, dtype=dtype)
    collection.foreach_get(field, values.ravel())
    return values


def _attribute(data: bpy.types.Curves, name: str, domain: str, kind: str, field: str = "value",
               extent: int = 0) -> np.ndarray | None:
    attr = data.attributes.get(name)
    if attr is None:
        return None
    count = len(data.curves) if domain == "CURVE" else len(data.position_data)
    if (attr.domain, attr.data_type, len(attr.data)) != (domain, kind, count):
        raise ValueError(f"{data.name!r} has an invalid {name!r} attribute. Expected {domain}/{kind}.")
    dtype = {"INT": np.int32, "INT8": np.int32, "BOOLEAN": np.bool_}.get(kind, np.float32)
    return _collection_values(attr.data, field, dtype, extent)


def _curve_degree(data: bpy.types.Curves) -> int:
    cyclic = _attribute(data, "cyclic", "CURVE", "BOOLEAN")
    if cyclic is not None and cyclic.any():
        raise ValueError(f"{data.name!r} contains closed curves. XGen requires open strands.")
    types = _attribute(data, "curve_type", "CURVE", "INT8")
    # Blender DNA Curves: POLY=1, NURBS=3. The absent type defaults to
    # Catmull-Rom. Maya AbcImport interprets every cubic as a NURBS, so
    # labelling a Catmull-Rom curve as cubic would change its shape.
    if types is not None and np.all(types == 1):
        return 1
    if types is not None and np.all(types == 3):
        order = _attribute(data, "nurbs_order", "CURVE", "INT8")
        mode = _attribute(data, "knots_mode", "CURVE", "INT8")
        weights = _attribute(data, "nurbs_weight", "POINT", "FLOAT")
        # The only NURBS convention used by AnyHair's native solver is order
        # 4, NURBS_KNOT_MODE_ENDPOINT (1), with equal weights on each curve.
        if (order is not None and np.all(order == 4) and mode is not None and np.all(mode == 1)
                and (weights is None or np.all(weights == 1.))):
            return 3
    raise ValueError(f"{data.name!r} must contain only polylines or only non-rational endpoint-clamped cubic NURBS")


def _world_matrix(obj: bpy.types.Object) -> np.ndarray:
    matrix = np.asarray(obj.matrix_world, np.float64)
    if not np.isfinite(matrix).all() or np.linalg.det(matrix[:3, :3]) == 0.:
        raise ValueError(f"{obj.name!r} has a nonfinite or singular world transform")
    return matrix


def _world_points(local: np.ndarray, matrix: np.ndarray, scale_cm: float) -> np.ndarray:
    linear = (MAYA_BASIS @ matrix[:3, :3]) * scale_cm
    offset = (MAYA_BASIS @ matrix[:3, 3]) * scale_cm
    points = local.astype("<f4", copy=True)
    # Keep conversion temporaries bounded for millions of render CVs.
    for first in range(0, len(points), 262144):
        block = points[first:first + 262144]
        with np.errstate(over="ignore", invalid="ignore"):
            block[:] = block @ linear.T + offset
    return points


def _unique_ids(ids: np.ndarray) -> np.ndarray:
    # Finish duplicates the parent ID onto all children. Keep each first
    # occurrence and allocate unique ascending IDs to its later duplicates.
    _, first = np.unique(ids, return_index=True)
    if len(first) == len(ids):
        return ids
    duplicates = np.ones(len(ids), dtype=bool)
    duplicates[first] = False
    start = int(ids.max()) + 1
    end = start + len(ids) - len(first)
    if end > 1 << 31:
        raise ValueError("Finish child IDs would exceed Alembic's int32 range")
    ids[duplicates] = np.arange(start, end, dtype="<i4")
    return ids


def _extract_curves(obj: bpy.types.Object, scale_cm: float, max_curves: int, *, guides: bool) -> XGenCurveData:
    data = obj.data
    n, m = len(data.curves), len(data.position_data)
    if n == 0:
        raise ValueError(f"{obj.name!r} has no curves. Check the Finish density and input geometry.")
    if n >= 1 << 31 or m >= 1 << 31:
        raise ValueError(f"{obj.name!r} exceeds the supported int32 curve topology range")
    degree = _curve_degree(data)
    offsets = _collection_values(data.curve_offset_data, "value", np.int32)
    if len(offsets) == n:
        offsets = np.append(offsets, np.int32(m))
    counts = np.diff(offsets)
    if len(counts) != n or offsets[0] != 0 or offsets[-1] != m or np.any(counts <= degree):
        raise ValueError(f"{obj.name!r} has invalid CV counts for degree {degree}")

    matrix = _world_matrix(obj)
    linear = matrix[:3, :3]
    gram = linear.T @ linear
    uniform_scale = np.sqrt(np.trace(gram) / 3.)
    if not np.allclose(gram / uniform_scale**2, np.eye(3), atol=1e-5, rtol=0.):
        raise ValueError(f"{obj.name!r} requires uniform world scale to preserve strand diameters")
    points = _collection_values(data.position_data, "vector", np.float32, 3)

    uv = _attribute(data, "surface_uv_coordinate", "CURVE", "FLOAT2", "vector", 2)
    exported_uv = _attribute(data, "groom_root_uv", "CURVE", "FLOAT2", "vector", 2)
    if uv is None:
        uv = exported_uv
    if uv is None:
        raise ValueError(f"{obj.name!r} is missing CURVE surface_uv_coordinate or groom_root_uv")
    if exported_uv is not None and not np.array_equal(uv, exported_uv):
        raise ValueError(f"{obj.name!r} has different surface_uv_coordinate and groom_root_uv values")

    ids = _attribute(data, "groom_id", "CURVE", "INT")
    groups = _attribute(data, "lock_id", "CURVE", "INT")
    if groups is None:
        groups = _attribute(data, "groom_group_id", "CURVE", "INT")
    ids = np.arange(n, dtype="<i4") if ids is None else ids
    groups = np.zeros(n, dtype="<i4") if groups is None else groups
    if np.any(ids < 0):
        raise ValueError(f"{obj.name!r} contains a negative groom_id")
    width = _attribute(data, "groom_width", "POINT", "FLOAT") if guides else None
    factor = 1.
    if width is None:
        width = _attribute(data, "radius", "POINT", "FLOAT")
        factor = 2.
    if width is None:
        raise ValueError(f"{obj.name!r} is missing the POINT radius or guide groom_width attribute")

    color = _attribute(data, "groom_color", "POINT", "FLOAT_COLOR", "color", 4)
    if color is None:
        color = _attribute(data, "source_color", "POINT", "FLOAT_COLOR", "color", 4)
    if max_curves and max_curves < n:
        # Keep stable scene order while sampling the entire authored groom.
        rows = np.arange(max_curves, dtype=np.int64) * n // max_curves
        counts = counts[rows]
        point_end = np.cumsum(counts, dtype=np.int64)
        points_to_keep = np.repeat(offsets[rows] - (point_end - counts), counts) + np.arange(point_end[-1])
        points, width = points[points_to_keep], width[points_to_keep]
        uv, groups, ids = uv[rows], groups[rows], ids[rows]
        if color is not None:
            color = color[points_to_keep]
    return _validate_curves(XGenCurveData(
        _world_points(points, matrix, scale_cm), counts, width.astype(np.float64) * (factor * uniform_scale * scale_cm),
        uv, _unique_ids(ids), groups, None if color is None else color[:, :3], degree,
    ))


def _scalp_and_guides(context: bpy.types.Context, groom: bpy.types.Object,
                      profile: str) -> tuple[bpy.types.Object | None, bpy.types.Object | None]:
    surface = groom.data.surface
    if surface is None and groom.parent is not None and groom.parent.get("is_groom_scalp"):
        surface = groom.parent
    if surface is not None and surface.type != "MESH":
        raise ValueError(f"The binding surface of {groom.name!r} must be a mesh")
    if profile == XGEN_INTERACTIVE or groom.get("any_hair_guides"):
        return surface, None

    guide = groom.get("any_hair_guide_object")
    if isinstance(guide, str):
        guide = context.scene.objects.get(guide)
    if guide is not None:
        if getattr(guide, "type", None) != "CURVES" or guide.data.surface != surface or guide == groom:
            raise ValueError(f"{groom.name!r} links to incompatible guides. Check their binding scalp.")
        return surface, guide
    if surface is not None:
        companions = [obj for obj in context.scene.objects
                      if obj.type == "CURVES" and obj != groom and obj.data.surface == surface
                      and (obj.get("any_hair_guides") or re.fullmatch(r"Groom \| Guides(?:\.\d+)?", obj.name))]
        if len(companions) > 1:
            raise ValueError(f"Multiple guides share the binding scalp of {groom.name!r}. Link the matching guides.")
        if companions:
            return surface, companions[0]
    return surface, None


@contextmanager
def _evaluation(context: bpy.types.Context, *objects: bpy.types.Object | None) -> Iterator[bpy.types.Depsgraph]:
    # AnyHair disables the generated scalp and guide objects in the viewport.
    # Their modifiers can otherwise be absent from Blender's evaluated data.
    with ExitStack() as restore:
        restore.callback(context.view_layer.update)
        for obj in objects:
            if obj is None:
                continue
            if obj.name not in context.view_layer.objects:
                raise ValueError(f"{obj.name!r} is excluded from the active view layer")
            if obj.hide_viewport:
                restore.callback(setattr, obj, "hide_viewport", True)
                obj.hide_viewport = False
            if obj.hide_get(view_layer=context.view_layer):
                restore.callback(obj.hide_set, True, view_layer=context.view_layer)
                obj.hide_set(False, view_layer=context.view_layer)
        context.view_layer.update()
        yield context.evaluated_depsgraph_get()


def _extract_scalp(obj: bpy.types.Object, scale_cm: float, uv_name: str) -> XGenScalpData:
    mesh = obj.data
    if not uv_name:
        raise ValueError(f"The groom has no surface UV map set for binding scalp {obj.name!r}")
    layer = mesh.uv_layers.get(uv_name)
    if layer is None:
        raise ValueError(f"Binding scalp {obj.name!r} is missing its referenced UV map {uv_name!r}")
    counts = _collection_values(mesh.polygons, "loop_total", np.int32)
    corners = _collection_values(mesh.loops, "vertex_index", np.int32)
    if not len(counts) or counts.sum(dtype=np.int64) != len(corners) or np.any(counts < 3):
        raise ValueError(f"{obj.name!r} has invalid scalp face topology")
    offsets = np.cumsum(counts, dtype=np.int64)
    starts = _collection_values(mesh.polygons, "loop_start", np.int32)
    if not np.array_equal(starts, offsets - counts):
        raise ValueError(f"{obj.name!r} has noncontiguous scalp face loops")
    uv = _collection_values(layer.uv, "vector", np.float32, 2)
    local = _collection_values(mesh.vertices, "co", np.float32, 3)
    normals = _collection_values(mesh.corner_normals, "vector", np.float32, 3)
    if len(normals) != len(corners) or len(uv) != len(corners):
        raise ValueError(f"{obj.name!r} has incomplete face-varying UVs or normals")
    matrix = _world_matrix(obj)
    linear = MAYA_BASIS @ matrix[:3, :3]
    normals = normals @ np.linalg.inv(linear)
    length = np.linalg.norm(normals, axis=1)
    if np.any(length <= 0.):
        raise ValueError(f"{obj.name!r} contains degenerate scalp normals")
    normals /= length[:, None]
    if np.linalg.det(linear) < 0.:
        # Compensate an authored negative object scale, independently of
        # Alembic's storage convention. Move all corner data together.
        order = _reversed_corners(counts)
        corners, uv, normals = corners[order], uv[order], normals[order]
    return _validate_scalp(XGenScalpData(
        _world_points(local, matrix, scale_cm), np.split(corners, offsets[:-1]), uv, normals, uv_name=uv_name,
    ))


# The loader uses the documented Classic XGen Python API and Maya's real DAG
# interfaces. xgmCurveToSpline is a modifier node, not a maya.cmds command.
# See Autodesk Maya Help, "XGen Python API" (GUID-33ECC43B) and
# "Create interactive groom hairs, guides, and wires from existing curves"
# (GUID-E57BB3A6). The latter also describes the direct Alembic cache workflow.
_MAYA_LOADER = r'''

import os
import re

import maya.cmds as cmds


def _path(filename):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)


def _load_plugin(plugin):
    try:
        loaded = cmds.pluginInfo(plugin, query=True, loaded=True)
    except RuntimeError:
        loaded = False
    if not loaded:
        cmds.loadPlugin(plugin, quiet=True)


def _shapes(group, kind):
    return cmds.ls(group, dag=True, type=kind, noIntermediate=True, long=True) or []


def _import(filename, group, kind):
    path = _path(filename)
    if not os.path.isfile(path):
        raise RuntimeError("Missing Alembic file: " + path)
    before = set(_shapes(group, kind))
    cmds.AbcImport(path, mode="import", reparent=group)
    shapes = [shape for shape in _shapes(group, kind) if shape not in before]
    if not shapes:
        raise RuntimeError("Alembic import created no {0} shapes: {1}".format(kind, path))
    return shapes


def _classic(scalp, curves, name):
    import xgenm as xg

    palette = name + "_Collection"
    cmds.select(scalp + ".f[*]", replace=True)
    # createDescription creates the named palette when needed. Face binding
    # uses Maya's selection and creates the scalp patch if it is missing.
    description = xg.createDescription(palette, name + "_Description",
                                       "SplinePrimitive", "RandomGenerator", "RendermanRenderer", "Guides")
    if not description:
        raise RuntimeError("XGen could not create the Classic description on " + scalp)
    if not xg.boundGeometry(palette, description):
        cmds.select(scalp + ".f[*]", replace=True)
        xg.modifyFaceBinding(palette, description, "Append")
    if not xg.boundGeometry(palette, description):
        raise RuntimeError("XGen could not bind the Classic description to " + scalp)
    cmds.select(curves, replace=True)
    try:
        # Autodesk treats plugin commands as version-specific. Discover their
        # flags from the installed build before using Curves to Guides.
        syntax = cmds.help("xgmCurveToGuide", syntaxOnly=True) or ""
        flags = set(re.findall(r"-([A-Za-z][A-Za-z0-9]*)", syntax))
        if "description" not in flags:
            raise RuntimeError("xgmCurveToGuide has no description flag in this Maya build")
        options = {"description": description}
        if "palette" in flags:
            options["palette"] = palette
        cmds.xgmCurveToGuide(**options)
        if len(xg.descriptionGuides(description) or []) != len(curves):
            raise RuntimeError("the imported curve and generated guide counts differ")
        xg.initInterpolation(palette, description)
    except (AttributeError, RuntimeError, TypeError) as exc:
        cmds.warning("AnyHair: {0}. In the XGen Editor choose {1} > Utilities > Curves to Guides, "
                     "use Base Proximity, then click Add Guides for the selected curves. "
                     "Check existing guides before retrying.".format(exc, description))
    return description


def _interactive(scalp, curves, group, name):
    cmds.select(scalp, replace=True)
    created = cmds.xgmCreateSplineDescription(createDefaultHair=True, name=name + "_Description")
    shapes = _shapes(created, "xgmSplineDescription")
    if len(shapes) != 1:
        raise RuntimeError("Expected one XGen Interactive Groom description")
    description = shapes[0]
    history = cmds.listHistory(description) or []
    bases = [node for node in history if cmds.nodeType(node) == "xgmSplineBase"]
    if len(bases) != 1:
        raise RuntimeError("Expected one XGen Interactive Groom base bound to the scalp")
    base = bases[0]
    source = base + ".outSplineData"
    outlets = cmds.listConnections(source, source=False, destination=True, plugs=True) or []
    if len(outlets) != 1:
        raise RuntimeError("Expected one output connection on the new XGen base")
    converter = None
    try:
        converter = cmds.createNode("xgmCurveToSpline", name=name + "_CurveToSpline")
        cmds.connectAttr(source, converter + ".inSplineData")
        cmds.connectAttr(base + ".outMeshData", converter + ".inMeshData")
        for index, curve in enumerate(curves):
            cmds.connectAttr(curve + ".worldSpace[0]", "{0}.inputCurves[{1}]".format(converter, index))
        # Insert the converter before the default sculpt modifier so the
        # imported groom can immediately be edited in the interactive editor.
        cmds.connectAttr(converter + ".outSplineData", outlets[0], force=True)
    except (AttributeError, RuntimeError, TypeError) as exc:
        if converter:
            cmds.delete(converter)
        cmds.warning("AnyHair: {0}. Add a Curve to Spline modifier in the Interactive Groom Editor. "
                     "Set Input From to Cache and choose {1}".format(exc, _path(CURVE_FILE)))
    transform = cmds.listRelatives(description, parent=True, fullPath=True)[0]
    return cmds.parent(transform, group)[0]


def main(scalp=None):
    """Import this groom. If the scalp sidecar was omitted, select a matching mesh first."""
    if cmds.upAxis(query=True, axis=True).lower() != "y":
        raise RuntimeError("Import this groom into a Y-up Maya scene")
    if not SCALP_FILE:
        selection = _shapes(scalp, "mesh") if scalp else (
            cmds.ls(selection=True, dag=True, type="mesh", noIntermediate=True, long=True) or [])
        if len(selection) != 1:
            raise RuntimeError("Select the matching binding scalp mesh before running the loader")
        scalp = selection[0]
    _load_plugin("AbcImport")
    _load_plugin("xgenToolkit")
    group = cmds.ls(cmds.group(empty=True, world=True, name=GROUP_NAME), long=True)[0]
    name = group.rsplit("|", 1)[-1]
    if SCALP_FILE:
        scalp, = _import(SCALP_FILE, group, "mesh")
    curves = _import(CURVE_FILE, group, "nurbsCurve")
    if PROFILE == "XGEN_GUIDES":
        return _classic(scalp, curves, name)
    return _interactive(scalp, curves, group, name)


if __name__ == "__main__":
    main()
'''


def _maya_loader_script(path: Path, *, profile: str, scalp_path: Path | None, group_name: str) -> str:
    return (
        '"""Import an AnyHair groom in Maya with runpy.run_path(path, run_name="__main__").\n\n'
        "Keep this script beside the Alembic archives. For direct Interactive Groom cache\n"
        "input, use the curve archive in a Curve to Spline modifier on the bound scalp.\n"
        '"""\n\n'
        f"PROFILE = {profile!r}\nCURVE_FILE = {path.name!r}\n"
        f"SCALP_FILE = {None if scalp_path is None else scalp_path.name!r}\nGROUP_NAME = {group_name!r}\n"
        + _MAYA_LOADER
    )


def export_xgen_groom(
    context: bpy.types.Context | None,
    groom_obj: bpy.types.Object,
    filepath: str | Path,
    *,
    profile: str = XGEN_GUIDES,
    export_scalp: bool = True,
    export_maya_script: bool = True,
    scale_cm: float = 100.0,
    evaluate_modifiers: bool = True,
    max_curves: int = 0,
) -> XGenExportResult:
    """Export curves and optional companions. Scale is cm per Blender world unit.

    Guides uses the companion groom when available, or the authored base of
    the render groom as a fallback. Interactive uses the evaluated viewport
    strands, including Finish, when evaluate_modifiers is enabled. A positive
    max_curves caps either profile with deterministic coverage of the curves.
    """
    import bpy

    try:
        cap = operator.index(max_curves)
    except TypeError as exc:
        raise ValueError("max_curves must be zero or a positive integer") from exc
    if cap < 0:
        raise ValueError("max_curves must be zero or a positive integer")
    if groom_obj is None or groom_obj.type != "CURVES":
        raise ValueError("XGen export requires a Blender hair Curves groom")
    scale_cm = _scale_cm(scale_cm)
    path = _abc_path(bpy.path.abspath(str(filepath)), profile)
    context = context or bpy.context
    surface, guide = _scalp_and_guides(context, groom_obj, profile)
    if export_scalp and surface is None:
        raise ValueError(f"{groom_obj.name!r} has no binding scalp mesh")
    source = guide if guide is not None else groom_obj
    guide_fallback = profile == XGEN_GUIDES and guide is None and not source.get("any_hair_guides")
    surface = surface if export_scalp else None
    with _evaluation(context, source, surface) as depsgraph:
        use_evaluated = evaluate_modifiers and not guide_fallback
        evaluated = source.evaluated_get(depsgraph) if use_evaluated else source
        curves = _extract_curves(evaluated, scale_cm, cap, guides=profile == XGEN_GUIDES)
        if surface is not None:
            evaluated_scalp = surface.evaluated_get(depsgraph) if use_evaluated else surface
            scalp = _extract_scalp(evaluated_scalp, scale_cm, source.data.surface_uv_map)
        else:
            scalp = None

    stem = re.sub(r"[^A-Za-z0-9_]+", "_", path.stem).strip("_") or "Groom"
    group_name = f"AnyHair_XGen_{stem}"
    scalp_path = path.with_name(f"{path.stem}_scalp.abc") if scalp is not None else None
    script_path = path.with_name(f"{path.stem}_maya_xgen.py") if export_maya_script else None
    outputs: list[tuple[Path, Callable[[BinaryIO], None]]] = []
    if scalp_path is not None:
        outputs.append((scalp_path, lambda stream: _write_archive(stream, None, scalp, profile, group_name + "_scalp")))
    if script_path is not None:
        script = _maya_loader_script(path, profile=profile, scalp_path=scalp_path, group_name=group_name).encode("utf-8")

        def write_script(stream: BinaryIO) -> None:
            stream.write(script)

        outputs.append((script_path, write_script))
    outputs.append((path, lambda stream: _write_archive(stream, curves, None, profile, group_name + "_curves")))
    _publish_outputs(outputs)
    return XGenExportResult(path, scalp_path, script_path, profile, len(curves.n_vertices), len(curves.points),
                            0 if scalp is None else len(scalp.faces), scale_cm)


__all__ = [
    "MAYA_BASIS", "XGEN_GUIDES", "XGEN_INTERACTIVE", "XGenCurveData", "XGenExportResult", "XGenScalpData",
    "blender_to_maya_cm", "export_xgen_groom", "write_xgen_alembic",
]
