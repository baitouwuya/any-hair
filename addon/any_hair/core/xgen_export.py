"""Export static AnyHair grooms to Maya's Y-up world space in centimetres.

Classic guides are individual, editable Maya NURBS transforms. Interactive
strands share a single Alembic curves schema for Maya's Curve to Spline cache
input. The separate scalp archive preserves the binding UVs. Both files bake
(x, y, z) -> (x, z, -y) in centimetres for a Y-up scene.

AnyHair's endpoint-clamped NURBS are written as open cubic B-splines with
explicit endpoint knots. Authored polylines keep degree one.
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

from . import xgen_guides

# Share the existing dependency-free Ogawa primitive encoding. The XGen
# profile owns its schema, keys, and archive metadata independently of UE.
from .types import FACIAL_BIND_CHART_KEY, FACIAL_BIND_VERTEX, GROOM_MODE_KEY
from .ue_groom_export import _Ogawa, _BOOL, _DATA, _F32, _F64, _INT32, _UINT8

if TYPE_CHECKING:
    import bpy


XGEN_GUIDES = "XGEN_GUIDES"
XGEN_INTERACTIVE = "XGEN_INTERACTIVE"
XGEN_SCALE_SCENE = "SCENE_METERS_TO_CM"
XGEN_SCALE_RAW_CM = "RAW_CM"
XGEN_SCALE_CALIBRATED = "GROOM_CALIBRATED"
XGEN_SCALE_CUSTOM = "CUSTOM"
DEFAULT_GUIDE_CAP = 320
DEFAULT_GUIDE_CV_COUNT = 24
MAYA_BASIS = np.array(((1., 0., 0.), (0., 0., 1.), (0., -1., 0.)))
MAYA_BASIS.flags.writeable = False

_INT8 = 2  # AbcGeom::ObjectVisibility uses a signed char.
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
    guide_provenance: str | None = None  # Classic only: authored_guides or render_fallback
    scale_mode: str = XGEN_SCALE_SCENE
    height_cm: float = 0.0  # Y extent of the exported curve CVs in Maya.
    binding_warning: str | None = None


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
    semantics: dict[str, np.ndarray] | None = None
    layout: xgen_guides.Layout | None = None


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


def _positive(value: float | None, label: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} must be finite and greater than zero") from None
    if not np.isfinite(value) or value <= 0.:
        raise ValueError(f"{label} must be finite and greater than zero")
    return value


def _scale_cm(value: float) -> float:
    return _positive(value, "scale_cm")


def resolve_xgen_scale_cm(scale_mode: str = XGEN_SCALE_SCENE, *, meters_per_world_unit: float = 1.,
                          mm_world: float | None = None, uniform_scale: float = 1.,
                          custom_scale_cm: float | None = None) -> float:
    """Return cm per world unit. Solver calibration is in bind-pose units per mm."""
    if scale_mode == XGEN_SCALE_SCENE:
        return _scale_cm(_positive(meters_per_world_unit, "meters_per_world_unit") * 100.)
    if scale_mode == XGEN_SCALE_RAW_CM:
        return 1.
    if scale_mode == XGEN_SCALE_CALIBRATED:
        try:
            mm = _positive(mm_world, "mm_world")
        except ValueError as exc:
            raise ValueError("GROOM_CALIBRATED requires a valid groom calibration. "
                             "Regenerate the groom or choose another scale mode.") from exc
        # World points and diameters already include the post-bind object scale.
        world_mm = _positive(mm * _positive(uniform_scale, "uniform_scale"), "Scaled mm_world")
        return _scale_cm(.1 / world_mm)
    if scale_mode == XGEN_SCALE_CUSTOM:
        return _positive(custom_scale_cm, "custom_scale_cm")
    raise ValueError(f"Unknown XGen scale mode: {scale_mode!r}")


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
    # Each strand must contain at least one nonzero segment. Ignore the
    # discontinuity across strands rather than comparing just root and tip.
    offsets = np.cumsum(counts, dtype=np.int64)
    coincident = np.all(points[:-1] == points[1:], axis=1)
    coincident[offsets[:-1] - 1] = True
    if np.logical_and.reduceat(coincident, offsets - counts).any():
        raise ValueError("XGen curves cannot have zero length")
    if len(width) != len(points) or np.any(width < 0.):
        raise ValueError("Curve widths need one nonnegative diameter per CV")
    if any(len(values) != len(counts) for values in (uv, ids, groups)):
        raise ValueError("Curve root UVs, IDs and group IDs need one value per curve")
    if color is not None and len(color) != len(points):
        raise ValueError("Curve RGB needs one value per CV")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Curve IDs must be unique")
    columns = {}
    for key, values in (curves.semantics or {}).items():
        values = np.asarray(values)
        if values.shape != counts.shape or values.dtype.kind not in "iu":
            raise ValueError(f"{key} requires one integer per guide")
        columns[key] = values.astype(np.int64)
    return XGenCurveData(points, counts, width, uv, ids, groups, color, curves.degree,
                         columns or None, curves.layout)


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
                   profile: str, root_name: str, *, hidden_binding=False) -> None:
    writer = _XGenOgawa(stream)
    xform_meta = f"schema={_XFORM}"
    xform = writer.compound(".xform", (
        writer.leaf(".inherits", _BOOL, 1, b"\1"),
        writer.leaf(".ops", _UINT8, 1, b"\x30"),  # Matrix operation.
        writer.leaf(".vals", _F64, 16, pack("<16d", *(float(i % 5 == 0) for i in range(16)))),
    ), xform_meta)
    if hidden_binding and (curves is not None or scalp is None):
        raise ValueError("Only a separate binding mesh archive may be hidden")
    visibility = (writer.leaf("visible", _INT8, 1, b"\0"),) if hidden_binding else ()
    xform_props = writer.compound("", (xform, *visibility))

    def transform(name, children):
        return writer.object(name, xform_meta + f";schemaObjTitle={_XFORM}:.xform", xform_props, children)

    children = []
    if curves is not None and profile == XGEN_GUIDES:
        # AbcImport puts multiple curves from one schema under a common
        # transform, and attaches a single curve directly to its ABC parent.
        layers = curves.layout.layers if curves.layout is not None else ["Guides"] * len(curves.n_vertices)
        guides = {name: [] for name in sorted(set(layers))}
        offset = 0
        for row, count in enumerate(curves.n_vertices):
            guide_name = f"guide_{row + 1:04d}"
            station = slice(offset, offset + int(count))
            strand = slice(row, row + 1)
            guide = XGenCurveData(
                curves.points[station], curves.n_vertices[strand], curves.width[station],
                curves.root_uv[strand], curves.groom_id[strand], curves.groom_group_id[strand],
                None if curves.groom_color is None else curves.groom_color[station], curves.degree,
            )
            guides[layers[row]].append(transform(guide_name, (_curve_object(writer, guide_name + "Shape", guide),)))
            offset = station.stop
        for name, group in guides.items():
            children.append(transform(name if len(guides) > 1 else "Guides", group))
    elif curves is not None:
        children.append(_curve_object(writer, "InteractiveGroom", curves))
    if scalp is not None:
        children.append(_polymesh_object(writer, scalp))
    root = transform(root_name, children)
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
    """Write prepared Maya-space data to Ogawa without reducing the supplied curves."""
    path = _abc_path(filepath, profile)
    if curves is None and scalp is None:
        raise ValueError("An XGen archive needs curves, a scalp mesh, or both")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", root_name):
        raise ValueError("root_name must be an ASCII Maya DAG name")
    curves = None if curves is None else _validate_curves(curves)
    scalp = None if scalp is None else _validate_scalp(scalp)
    if curves is not None and curves.semantics and curves.layout is None and profile == XGEN_GUIDES:
        curves = _limit_curves(curves, profile, 0, 0, scalp)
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


def _uniform_scale(matrix: np.ndarray, name: str) -> float:
    linear = matrix[:3, :3]
    gram = linear.T @ linear
    scale = np.sqrt(np.trace(gram) / 3.)
    if not np.allclose(gram / scale**2, np.eye(3), atol=1e-5, rtol=0.):
        raise ValueError(f"{name!r} requires uniform world scale to preserve strand diameters")
    return float(scale)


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


def _guide_rows(points: np.ndarray, offsets: np.ndarray, groups: np.ndarray, cap: int) -> np.ndarray:
    """Cover locks using farthest root and tip positions, with one guide per root."""
    roots = points[offsets[:-1]]
    _, root_ids = np.unique(roots, axis=0, return_inverse=True)
    _, locks = np.unique(groups, return_inverse=True)
    features = np.concatenate((roots, points[offsets[1:] - 1]), axis=1).astype(np.float64)
    covered_locks = np.zeros(int(locks.max()) + 1, dtype=bool)
    nearest = np.full(len(groups), np.inf)
    selected = np.empty(min(cap, int(root_ids.max()) + 1), dtype=np.int64)
    for i in range(len(selected)):
        candidates = np.where(covered_locks[locks], -np.inf, nearest)
        row = int(np.argmax(candidates))  # Ties, including the seed, use source row order.
        if candidates[row] == -np.inf:
            row = int(np.argmax(nearest))
        selected[i] = row
        covered_locks[locks[row]] = True
        delta = features - features[row]
        # Match the Web sum of root and tip squared distances in float64.
        d2 = delta[:, 0] * delta[:, 0]
        for axis in range(1, 6):
            d2 += delta[:, axis] * delta[:, axis]
        np.minimum(nearest, d2, out=nearest)
        nearest[root_ids == root_ids[row]] = -np.inf
    return np.sort(selected)  # Archive order and groom IDs follow the source.


def _arc_stations(points: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Map equally spaced lengths on the CV control polygon to source segments."""
    dx, dy, dz = np.diff(points.astype(np.float64), axis=0).T
    arc = np.r_[0., np.cumsum(np.sqrt(dx * dx + dy * dy + dz * dz))]
    if arc[-1] == 0.:
        raise ValueError("Cannot resample a zero-length XGen guide")
    targets = arc[-1] * (np.arange(1, count - 1, dtype=np.float64) / (count - 1))
    lo = np.searchsorted(arc, targets, side="right") - 1
    weights = (targets - arc[lo]) / (arc[lo + 1] - arc[lo])
    return lo, weights


def _limit_curves(data: XGenCurveData, profile: str, cap: int, guide_cv_count: int,
                  scalp: XGenScalpData | None = None, *, render_groups=None, render_points=None,
                  render_offsets=None) -> XGenCurveData:
    n = len(data.n_vertices)
    if min(operator.index(cap), operator.index(guide_cv_count)) < 0:
        raise ValueError("XGen curve and CV limits must be nonnegative")
    cv_limit = guide_cv_count if profile == XGEN_GUIDES else 0
    if 0 < cv_limit <= data.degree:
        raise ValueError(f"guide_cv_count must be at least {data.degree + 1} for degree {data.degree} curves")
    reduce_count = 0 < cap < n
    offsets = np.r_[0, np.cumsum(data.n_vertices, dtype=np.int64)]
    prep = None
    # A positive Classic limit is a ceiling. Even a small groom can contain
    # coincident shafts with different root IDs. Zero keeps the authored set.
    screen = profile == XGEN_GUIDES and scalp is not None and data.degree == 3 and cap > 0 and n > 1
    if profile == XGEN_GUIDES and (data.semantics or scalp is not None):
        detail = screen and cv_limit
        prep = xgen_guides.Preparation(data, offsets, scalp, render_groups,
                                       render_points if detail else None, render_offsets)
    if not reduce_count and not screen and (not cv_limit or np.all(data.n_vertices <= cv_limit)):
        return data if prep is None else replace(data, layout=prep.layout(np.arange(n)))
    if not reduce_count and not screen:
        rows = np.arange(n)
    elif profile == XGEN_GUIDES:
        rows = (prep.select(cap) if scalp is not None else
                _guide_rows(data.points, offsets, data.groom_group_id, cap))
    else:
        # Preserve the explicit Interactive cap's existing uniform row sampling.
        rows = np.arange(cap, dtype=np.int64) * n // cap
    fits = {}
    if prep is not None and scalp is not None and data.degree == 3 and cv_limit:
        if np.any(data.n_vertices[rows] > cv_limit):
            prep.comb(rows)
        if screen or reduce_count:
            rows, fits = prep.fit_selection(data, offsets, rows, cv_limit)
            rows = prep.fitted_rows(rows, fits)
    counts = data.n_vertices[rows]
    if cv_limit:
        counts = np.minimum(counts, cv_limit)
    point_count = int(counts.sum(dtype=np.int64))
    points = np.empty((point_count, 3), dtype="<f4")
    widths = np.empty(point_count, dtype="<f4")
    colors = None if data.groom_color is None else np.empty_like(points)
    buffers = [(data.points, points), (data.width, widths)]
    if colors is not None:
        buffers.append((data.groom_color, colors))
    gather = (data.semantics or {}).get("scalp_gather_end")
    layout = None if prep is None else prep.layout(rows)
    out = 0
    for row, count in zip(rows, counts):
        first, stop = offsets[row:row + 2]
        end = out + int(count)
        if count == stop - first:
            for source, dest in buffers:
                dest[out:end] = source[first:stop]
            if fits.get(row) is not None:
                points[out:end] = fits[row][0]
        else:
            source_points = data.points[first:stop]
            fitted = fits.get(row)
            if data.degree == 3 and row not in fits:
                fitted = xgen_guides.fit_cubic(source_points, int(count), 0 if gather is None else gather[row],
                                               None if prep is None else prep.surface,
                                               None if prep is None else prep.combs.get(row))
            if fitted is None:
                lo, weights = _arc_stations(source_points, int(count))
            else:
                points[out:end], stations, _ = fitted
                lo = np.minimum(stations[1:-1].astype(np.int64), len(source_points) - 2)
                weights = stations[1:-1] - lo
            lo += first
            for source, dest in (buffers if fitted is None else buffers[1:]):
                left = source[lo].astype(np.float64)
                right = source[lo + 1].astype(np.float64)
                t = weights[:, None] if source.ndim == 2 else weights
                dest[out + 1:end - 1] = left + (right - left) * t
                dest[out], dest[end - 1] = source[first], source[stop - 1]
            if np.all(points[out:end] == points[out]):
                raise ValueError("The XGen guide collapsed during resampling. Increase guide_cv_count.")
        out = end
    columns = {key: values[rows] for key, values in (data.semantics or {}).items()}
    return XGenCurveData(points, counts, widths, data.root_uv[rows], data.groom_id[rows],
                         data.groom_group_id[rows], colors, data.degree, columns or None,
                         layout)


def _extract_curves(obj: bpy.types.Object, scale_cm: float, *, guides: bool) -> XGenCurveData:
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
    uniform_scale = _uniform_scale(matrix, obj.name)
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
    columns = {}
    if guides:
        for key in xgen_guides.COLUMNS:
            name = "xpbd_root_triangle" if key == "root_triangle" and data.attributes.get("xpbd_root_triangle") else key
            values = _attribute(data, name, "CURVE", "INT")
            if values is not None:
                columns[key] = values
    return _validate_curves(XGenCurveData(
        _world_points(points, matrix, scale_cm), counts, width.astype(np.float64) * (factor * uniform_scale * scale_cm),
        uv, _unique_ids(ids), groups, None if color is None else color[:, :3], degree, columns or None,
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


def _extract_scalp(obj: bpy.types.Object, scale_cm: float, uv_name: str, *, skin=None,
                   geometry_only=False) -> XGenScalpData:
    mesh = obj.data
    if not geometry_only and not uv_name:
        raise ValueError(f"The groom has no surface UV map set for binding scalp {obj.name!r}")
    layer = None if geometry_only else mesh.uv_layers.get(uv_name)
    if not geometry_only and layer is None:
        raise ValueError(f"Binding scalp {obj.name!r} is missing its referenced UV map {uv_name!r}")
    counts = _collection_values(mesh.polygons, "loop_total", np.int32)
    corners = _collection_values(mesh.loops, "vertex_index", np.int32)
    if not len(counts) or counts.sum(dtype=np.int64) != len(corners) or np.any(counts < 3):
        raise ValueError(f"{obj.name!r} has invalid scalp face topology")
    offsets = np.cumsum(counts, dtype=np.int64)
    starts = _collection_values(mesh.polygons, "loop_start", np.int32)
    if not np.array_equal(starts, offsets - counts):
        raise ValueError(f"{obj.name!r} has noncontiguous scalp face loops")
    if geometry_only:
        uv_name, uv = "UVMap", np.zeros((len(corners), 2), np.float32)
    else:
        uv = _collection_values(layer.uv, "vector", np.float32, 2)
    if skin is not None:
        attr = mesh.attributes.get(FACIAL_BIND_VERTEX)
        if attr is None or (attr.domain, attr.data_type) != ('POINT', 'INT'):
            raise ValueError("Missing facial binding chart vertex correspondence")
        indices = _collection_values(attr.data, "value", np.int32)
        skin_points = _collection_values(skin.data.vertices, "co", np.float32, 3)
        if len(indices) != len(mesh.vertices) or np.any((indices < 0) | (indices >= len(skin_points))):
            raise ValueError("Facial binding chart no longer matches the skin vertices")
        if np.any(counts != 3):
            raise ValueError("The facial binding chart must contain triangles")
        points = _world_points(skin_points[indices], _world_matrix(skin), scale_cm)
        tri = points[corners].reshape(-1, 3, 3)
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        length = np.linalg.norm(normals, axis=1)
        if np.any(length <= 0.):
            raise ValueError("An evaluated facial binding triangle collapsed")
        return _validate_scalp(XGenScalpData(points, np.split(corners, offsets[:-1]), uv,
                                             np.repeat(normals / length[:, None], 3, axis=0), uv_name=uv_name))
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


# Keep the loader and its instructions in sync with web/src/xgenExport.ts.
_MAYA_LOADER_DOC = """Import an AnyHair XGen groom in Maya 2020-2025.

1. Keep the script, curve .abc and any scalp .abc or .obj together in an ASCII folder without spaces.
2. Use a Y-up scene in centimetres (cm). For Classic, set the Maya project and save the scene first.
   If there is no scalp archive, select the matching UV-mapped scalp.
3. Load this file in a Python Script Editor tab, select all, and press Ctrl+Enter.
   You can also use runpy.run_path(path, run_name="__main__") or drop the file into
   the viewport.

Classic guides can be shaped with the Sculpt Guides Tool or by editing their CVs.
Refresh the preview in the XGen Editor. Keep the project's XGen data with the scene.
For Interactive Groom, click Edit on the Sculpt layer above Curve to Spline in
Generate > Interactive Grooming Editor and use the brushes. Keep the curve Alembic
at its cache path. The Alembic fixes the strand count and CV topology. Choose
those at export time, before adding sculpt strokes. Save the Maya scene after editing.
"""

_MAYA_LOADER = r'''

import os
import re

import maya.cmds as cmds
import maya.mel as mel


class _Cancelled(Exception):
    pass


def _path(directory, filename):
    return os.path.join(directory, filename).replace(os.sep, "/")


def _bundle_dir(directory, include_scalp):
    files = [CURVE_FILE]
    if include_scalp:
        files.append(SCALP_FILE)

    def has_bundle(folder):
        return folder and all(os.path.isfile(_path(folder, filename)) for filename in files)

    if directory is None:
        script = globals().get("__file__")
        cwd = getattr(os, "getcwdu", os.getcwd)()  # Maya 2020 uses Python 2 by default.
        candidates = (os.path.dirname(os.path.abspath(script)) if script else None,
                      EXPORT_DIR_HINT, cmds.workspace(query=True, rootDirectory=True), cwd)
        for folder in candidates:
            if has_bundle(folder):
                return os.path.abspath(folder)
        if not cmds.about(batch=True):
            picked = cmds.fileDialog2(dialogStyle=2, fileMode=3, caption="Locate AnyHair Alembic folder")
            if not picked:
                raise _Cancelled()
            directory = picked[0]
    if not has_bundle(directory):
        raise RuntimeError(u"Keep {} together in one folder. In batch, call main(directory=...)."
                           .format(u" and ".join(files)))
    return os.path.abspath(directory)


def _warn_paths(*paths):
    for path in paths:
        if path and re.search(r"[^\x21-\x7e]", path):
            cmds.warning(u"AnyHair: XGen is most reliable with ASCII paths without spaces: " + path)


def _ensure_classic_scene():
    project = cmds.workspace(query=True, rootDirectory=True)
    if not project or not os.path.isdir(project):
        raise RuntimeError("Use File > Set Project before creating Classic XGen guides.")
    scene = cmds.file(query=True, sceneName=True)
    if not scene or not os.path.isfile(scene) or os.path.splitext(scene)[1].lower() not in (".ma", ".mb"):
        message = "Save a .ma or .mb scene in your Maya project so Classic XGen can store its collection and maps."
        if cmds.about(batch=True):
            raise RuntimeError(message)
        choice = cmds.confirmDialog(title="AnyHair Classic XGen", message=message,
                                    button=["Save Scene", "Cancel"], defaultButton="Save Scene",
                                    cancelButton="Cancel", dismissString="Cancel")
        if choice != "Save Scene":
            raise _Cancelled()
        picked = cmds.fileDialog2(dialogStyle=2, fileMode=0, caption="Save Maya scene",
                                  startingDirectory=project,
                                  fileFilter="Maya ASCII (*.ma);;Maya Binary (*.mb)")
        if not picked:
            raise _Cancelled()
        destination = picked[0]
        ext = os.path.splitext(destination)[1].lower()
        if ext not in (".ma", ".mb"):
            raise RuntimeError("Choose a .ma or .mb filename and run the loader again.")
        cmds.file(rename=destination)
        try:
            cmds.file(save=True, type="mayaAscii" if ext == ".ma" else "mayaBinary")
        except RuntimeError:
            cmds.file(rename=scene or "untitled")
            raise
        scene = destination
    _warn_paths(project, scene)


def _loaded_plugins():
    return cmds.pluginInfo(query=True, listPlugins=True) or []


def _load_plugin(plugin):
    if plugin not in _loaded_plugins():
        cmds.loadPlugin(plugin, quiet=True)


def _load_classic_renderer():
    loaded = _loaded_plugins()
    if "xgenToolkit" in loaded and "mtoa" not in loaded:
        cmds.warning("AnyHair: XGen is already loaded. To use Arnold, load MtoA before XGen in a fresh Maya session. "
                     "This description will use FileRenderer with viewport preview.")
        return False
    try:
        _load_plugin("mtoa")
    except RuntimeError as exc:
        cmds.warning("AnyHair: MtoA is unavailable. This description will use FileRenderer with viewport preview. {}"
                     .format(exc))
        return False
    return True


def _shapes(group, kind):
    return cmds.ls(group, dag=True, type=kind, noIntermediate=True, long=True) or []


def _parent(shape):
    parents = cmds.listRelatives(shape, parent=True, fullPath=True) or []
    if len(parents) != 1:
        raise RuntimeError("Expected one parent transform for " + shape)
    return parents[0]


def _import(path, group, kind):
    before = set(_shapes(group, kind))
    cmds.AbcImport(path, mode="import", reparent=group)
    shapes = [shape for shape in _shapes(group, kind) if shape not in before]
    if not shapes:
        raise RuntimeError(u"Alembic import did not create any {} shapes in {}".format(kind, path))
    return shapes


def _import_scalp(directory, group):
    path = _path(directory, SCALP_FILE)
    if SCALP_FORMAT == "abc":
        meshes = _import(path, group, "mesh")
    else:
        _load_plugin("objExport")
        nodes = cmds.file(path, i=True, type="OBJ", returnNewNodes=True)
        meshes = set(_shapes(nodes, "mesh")) if nodes else set()
        if len(meshes) == 1:
            cmds.parent(_parent(next(iter(meshes))), group)
            meshes = _shapes(group, "mesh")
    if len(meshes) != 1:
        raise RuntimeError(u"Expected one binding scalp mesh from " + path)
    scalp, = meshes
    return scalp


def _command_flags(command):
    # Full quick help includes the short and long flags on separate lines.
    return set(re.findall(r"-([A-Za-z][A-Za-z0-9]*)", cmds.help(command) or ""))


def _scalp_area_cm2(scalp):
    import maya.api.OpenMaya as om

    mesh = om.MSelectionList()
    mesh.add(scalp)
    faces = om.MItMeshPolygon(mesh.getDagPath(0))
    area = 0.0
    while not faces.isDone():
        area += faces.getArea(om.MSpace.kWorld)
        faces.next()
    if not 0.0 < area < float("inf"):
        raise RuntimeError("The binding scalp needs a finite positive surface area in cm^2.")
    return area


def _scalp_preflight(scalp):
    area = _scalp_area_cm2(scalp)
    bounds = cmds.exactWorldBoundingBox(scalp)
    extent = max(bounds[i + 3] - bounds[i] for i in range(3))
    if extent < 5.0 or extent > 80.0:
        cmds.warning(u"AnyHair: binding mesh {} spans {:.4g} cm (area {:.4g} cm^2). "
                     u"XGen density is per cm^2. Check the export scale mode and binding region."
                     .format(scalp, extent, area))
    return area


def _classic_preview(description):
    if cmds.about(batch=True):
        return
    cmds.select(description, replace=True)
    try:
        import xgenm.xgGlobal as xgg

        mel.eval("XgCreateDescriptionEditor;")
        if xgg.DescriptionEditor is None:
            raise RuntimeError("The XGen Description Editor did not open.")
        xgg.DescriptionEditor.refresh("Full")
    except (ImportError, AttributeError, RuntimeError, TypeError) as exc:
        cmds.warning("AnyHair: Open Generate > XGen Editor and choose {} to edit the new guides. {}"
                     .format(description, exc))
    try:
        cmds.xgmPreview(selected=True, progress=False)
    except (AttributeError, RuntimeError, TypeError) as exc:
        cmds.warning("AnyHair: Guides are ready. Click Preview in the XGen Editor to see the hairs. {}".format(exc))


def _binding_topology(scalp, expected):
    import maya.api.OpenMaya as om
    import struct
    import zlib

    selection = om.MSelectionList()
    selection.add(scalp)
    counts, vertices = om.MFnMesh(selection.getDagPath(0)).getVertices()
    offset = checksum = 0
    for size in counts:
        face = sorted(vertices[offset:offset+size])
        checksum = zlib.crc32(struct.pack("<i" + "i"*size, size, *face), checksum)
        offset += size
    if (len(counts), checksum & 0xffffffff) != expected:
        raise RuntimeError("AnyHair: scalp topology or face order changed. Import the original binding mesh "
                           "before applying face selections and Ptex regions.")
    return list(counts)


def _region_ptex(counts, labels, mask=None):
    # Ptex v1, one constant RGB8 texel per Catmull-Clark face. A non-quad
    # has one subface per corner. Clamp each edge to avoid color bleeding.
    import struct
    import zlib

    info, colors = [], []
    for corners, region in zip(counts, labels):
        repeats = 1 if corners == 4 else corners
        flags = 5 if corners == 4 else 13  # constant, constant neighborhood, optional subface
        info.append(struct.pack("<4B4i", 0, 0, 0, flags, -1, -1, -1, -1) * repeats)
        if mask is None:
            rgb = region * 0x9e3779
            pixel = struct.pack("<3B", rgb & 255, (rgb >> 8) & 255, (rgb >> 16) & 255)
        else:
            pixel = struct.pack("<f", mask[region])
        colors.append(pixel * repeats)
    pixels = b"".join(colors)
    n = len(pixels) // (3 if mask is None else 4)
    faces = zlib.compress(b"".join(info))
    data = zlib.compress(pixels)
    level = zlib.compress(b"\0" * (4 * n))
    dtype, channels = (0, 3) if mask is None else (3, 1)
    header = struct.pack("<4sIIIiHH6IQII", b"Ptex", 1, 1, dtype, -1, channels, 1, n, 40,
                         len(faces), len(data), 16, 4, len(level), 0, 0)
    return (header + b"\0"*40 + faces + data + struct.pack("<QII", len(level), len(level), n)
            + level + b"\0"*8)


def _write_ptex(xg, description, scalp_transform, relative, data):
    directory = xg.expandFilepath(relative, description)
    if not directory or not os.path.isabs(directory) or "$" in directory:
        raise ValueError("Cannot resolve the XGen description data path")
    if not os.path.isdir(directory):
        os.makedirs(directory)
    patch = scalp_transform.rsplit("|", 1)[-1].rsplit(":", 1)[-1]
    with open(os.path.join(directory, patch + ".ptx"), "wb") as stream:
        stream.write(data)


def _region_map(xg, palette, description, scalp_transform, counts, labels):
    if len(set(labels) - {0}) < 2:
        return
    try:
        relative = "${DESC}/paintmaps/anyhairRegions"
        _write_ptex(xg, description, scalp_transform, relative, _region_ptex(counts, labels))
        if not xg.setAttr("regionMap", relative, palette, description, "SplinePrimitive"):
            raise RuntimeError("XGen refused regionMap")
        if not xg.setAttr("regionMask", "1.0", palette, description, "SplinePrimitive"):
            raise RuntimeError("XGen refused regionMask")
    except (ImportError, AttributeError, IOError, OSError, TypeError, RuntimeError, ValueError) as exc:
        cmds.warning("AnyHair: Ptex region isolation unavailable for {}. Check the description data path "
                     "and set Region Map and Region Mask manually. {}".format(description, exc))


def _classic_density(xg, palette, description, scalp, counts, labels, density, rates):
    if not rates:
        return density
    average, values = rates
    if labels and len(values) > 2:
        # The Random generator samples the mask as a multiplier in [0,1].
        peak = float(max(values))
        try:
            relative = "${DESC}/paintmaps/anyhairDensity"
            mask = [v / peak for v in values]
            _write_ptex(xg, description, scalp, relative, _region_ptex(counts, labels, mask))
            if not xg.setAttr("mask", "map('" + relative + "')", palette, description, "RandomGenerator"):
                raise RuntimeError("XGen refused the density mask")
            return density * (peak / 10000.0)
        except (AttributeError, IOError, OSError, TypeError, RuntimeError, ValueError) as exc:
            cmds.warning("AnyHair: using average lock density for {}. {}".format(description, exc))
    return density * (average / 10000.0)


def _classic(scalp, shapes, name, arnold):
    import xgenm as xg

    shapes = sorted(shapes)
    sources = [_parent(shape) for shape in shapes]
    if len(sources) != EXPECTED_CURVES or len(set(sources)) != len(sources):
        raise RuntimeError("Expected {} independent guide transforms. Re-export the Classic XGen bundle."
                           .format(EXPECTED_CURVES))
    topology, layers = CLASSIC_LAYOUT or (None, [(None, [], [], [])])
    counts = _binding_topology(scalp, topology) if topology else []
    multiple = len(layers) > 1
    indexed = {}
    if multiple:
        for shape, source in zip(shapes, sources):
            leaf = source.rsplit("|", 1)[-1].rsplit(":", 1)[-1]
            indexed[leaf] = (shape, source)
        if len(indexed) != len(sources):
            raise RuntimeError("Duplicate Classic guide names in Alembic.")
    area = _scalp_preflight(scalp)
    # Refuse implausible densities before creating a collection or binding patches.
    population = 32000.0 if CLASSIC_DENSITY else 8000.0
    peak = max([1.] + [max(v) / 10000.0 for _, v in (CLASSIC_DENSITY or {}).values()])
    if area < population * peak / 1000000.0:
        raise RuntimeError("Binding area is too small for Classic XGen (over 1,000,000 hairs/cm^2). "
                           "Check the export scale mode before binding.")
    density = population / area
    scalp_transform = _parent(scalp)
    namespace = scalp_transform.rsplit("|", 1)[-1].rpartition(":")[0]
    prefix = namespace + ":" if namespace else ""
    previous_descriptions = set(xg.descriptions() or [])
    used_names = set(xg.palettes() or []) | previous_descriptions
    index = 1
    while True:
        stem = name if index == 1 else name + "_" + str(index)
        palette = prefix + stem + "_Collection"
        requests = [prefix + stem + ("_" + layer[0] if multiple else "_Description") for layer in layers]
        if not any(node in used_names or cmds.objExists(node) for node in [palette] + requests):
            break
        index += 1
    descriptions = []
    for requested, (layer, rows, regions, runs) in zip(requests, layers):
        pairs = list(zip(shapes, sources))
        if multiple:
            pairs = []
            for row in rows:
                key = "guide_{:04d}".format(row)
                pair = indexed.pop(key, None)
                if pair is None or pair[1].split("|")[-2].rsplit(":", 1)[-1] != layer:
                    raise RuntimeError("Classic layer mismatch for {} in {}".format(key, layer))
                pairs.append(pair)
        # Guide Check rejects duplicate roots within a description. Separate
        # structures may legitimately share a root on the same binding mesh.
        roots = set()
        curves = []
        for shape, source in pairs:
            root = tuple(cmds.pointPosition(shape + ".cv[0]", world=True))
            if root not in roots:
                roots.add(root)
                curves.append(source)
        if len(curves) != len(pairs):
            cmds.warning("AnyHair: {} source curves share an existing guide root and will be kept as NURBS only."
                         .format(len(pairs) - len(curves)))
        faces = scalp_transform + ".f[*]"
        labels = []
        if runs:
            faces = []
            for size, label in runs:
                start = len(labels)
                if label:
                    faces.append("{}.f[{}:{}]".format(scalp_transform, start, start + size - 1))
                labels.extend([label] * size)
            if not faces or len(labels) != len(counts) or set(labels) - {0} != set(regions):
                raise RuntimeError("Invalid Classic region assignment for " + requested)
        description = _bind_classic(xg, scalp_transform, palette, requested, previous_descriptions,
                                    faces, curves, density, arnold, counts, labels,
                                    (CLASSIC_DENSITY or {}).get(layer))
        previous_descriptions.add(description)
        descriptions.append(description)
    cmds.hide(sources)
    for description in descriptions:
        _classic_preview(description)
    return descriptions if multiple else descriptions[0]


def _bind_classic(xg, scalp_transform, palette, requested, previous_descriptions,
                  faces, curves, density, arnold, counts, labels, rates=None):
    description = requested
    try:
        cmds.select(faces, replace=True)
        # Maya's create-and-bind wrapper takes the same short tokens as the
        # Create XGen Description UI. setActive takes a full renderer subtype.
        xg.createBindDescription(palette, requested, "Spline", "Random", "Renderman", "Guides", False)
        created = set(xg.descriptions() or []) - previous_descriptions
        if len(created) != 1:
            raise RuntimeError("XGen did not create one new Classic description on " + scalp_transform)
        description, = created
        bound_palette = xg.palette(description)
        if CLASSIC_LAYOUT and bound_palette != palette:
            raise RuntimeError("XGen did not reuse the requested collection " + palette)
        palette = bound_palette
        if not palette or not xg.boundGeometry(palette, description):
            raise RuntimeError("XGen did not create a collection and scalp patch for " + description)
        if xg.getActive(palette, description, "Primitive") != "SplinePrimitive":
            raise RuntimeError("XGen did not create a Spline description.")
        if arnold:
            # Arnold is a renderer setting within the RendermanRenderer output.
            renderer = "RendermanRenderer"
            try:
                arnold = (xg.getActive(palette, description, "Renderer") == renderer
                          or xg.setActive(palette, description, renderer))
                arnold = arnold and xg.setAttr("renderer", "Arnold Renderer", palette, description, renderer)
            except RuntimeError as exc:
                cmds.warning("AnyHair: Could not configure the Arnold renderer. {}".format(exc))
                arnold = False
            if not arnold:
                cmds.warning("AnyHair: Using FileRenderer. Load MtoA before XGen to enable Arnold in Preview/Output.")
        if not arnold and not xg.setActive(palette, description, "FileRenderer"):
            raise RuntimeError("XGen refused its FileRenderer output mode.")
        density = _classic_density(xg, palette, description, scalp_transform, counts, labels, density, rates)
        if not xg.setAttr("density", str(density), palette, description, "RandomGenerator"):
            raise RuntimeError("XGen could not set the initial density.")
        if not xg.setAttr("width", "0.015", palette, description, "SplinePrimitive"):
            raise RuntimeError("XGen could not set the initial width.")
        # Keep enough primitive samples for curled guides. Do not create an
        # uninitialized ClumpingFXModule: it requires project-specific maps.
        try:
            if xg.attrExists("fxCVCount", palette, description, "SplinePrimitive"):
                xg.setAttr("fxCVCount", "32", palette, description, "SplinePrimitive")
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            cmds.warning("AnyHair: check Modifier CV Count on {}. {}".format(description, exc))
        cmds.select(curves, replace=True)
        # xgmCurveToGuide uses the selected transforms and a description name.
        cmds.xgmCurveToGuide(description=description, deleteCurve=False)
        count = len(xg.descriptionGuides(description) or [])
        if count != len(curves):
            raise RuntimeError("XGen created {} guides from {} selected transforms.".format(count, len(curves)))
        _region_map(xg, palette, description, scalp_transform, counts, labels)
        if not xg.initInterpolation(palette, description):
            raise RuntimeError("XGen could not initialize guide interpolation.")
    except (AttributeError, RuntimeError, TypeError) as exc:
        cmds.select(curves, replace=True)
        raise RuntimeError("Classic XGen setup for {} failed. {}\n\n"
                           "The NURBS guides remain selected. In the XGen Editor, use a bound "
                           "Splines description controlled by Guides, then Utilities > Curves To Guides "
                           "> Base Proximity > Add Guides. Use Guide Check to inspect overlapping roots "
                           "or existing guides before retrying."
                           .format(description, exc))

    return description


def _plugs(node, *attributes):
    missing = [attr for attr in attributes if not cmds.attributeQuery(attr, node=node, exists=True)]
    if missing:
        available = cmds.listAttr(node) or []
        raise RuntimeError("{} lacks {}. Installed attributes: {}"
                           .format(node, ", ".join(missing), ", ".join(available)))
    return tuple(node + "." + attr for attr in attributes)


def _spline_stack(description):
    # Walk actual connected spline data plugs. listHistory can also contain
    # nodes from mesh deformation, messages and unrelated description inputs.
    downstream, = _plugs(description, "inSplineData")
    stack = []
    while True:
        source = cmds.connectionInfo(downstream, sourceFromDestination=True)
        node, separator, _ = (source or "").partition(".")
        if not separator or node in stack:
            raise RuntimeError("Invalid XGen spline data connection into " + downstream)
        out, = _plugs(node, "outSplineData")
        if not cmds.isConnected(out, downstream):
            raise RuntimeError("Expected spline data from {} into {}".format(out, downstream))
        if cmds.nodeType(node) == "xgmSplineBase":
            return node, stack
        stack.append(node)
        downstream, = _plugs(node, "inSplineData")


def _ig_nodes():
    return set(cmds.ls(type=["xgmSplineDescription", "xgmSplineBase", "xgmModifierScale",
                            "xgmModifierSculpt", "xgmCurveToSpline"], long=True) or [])


def _interactive(scalp, path, name):
    area = _scalp_preflight(scalp)
    init_density = min(0.1, max(1e-6, 12.0 / area))
    flags = _command_flags("xgmCreateSplineDescription")
    if "density" not in flags and area > 5000.0:
        raise RuntimeError("Binding area is {:.4g} cm^2 and Maya lacks the -density flag. "
                           "Creating default hair could exhaust memory. Re-export with RAW_CM, "
                           "GROOM_CALIBRATED or a smaller scale.".format(area))
    scalp_transform = _parent(scalp)
    before = _ig_nodes()
    try:
        cmds.select(scalp_transform, replace=True)
        # Ask the installed native creator for its defaults, including the
        # initialized Sculpt layer. Maya versions register different flags.
        options = {key: value for key, value in (("name", name + "_Description"),
                   ("createDefaultHair", True), ("density", init_density)) if key in flags}
        cmds.xgmCreateSplineDescription(**options)
        shapes = [node for node in _ig_nodes() - before if cmds.nodeType(node) == "xgmSplineDescription"]
        if len(shapes) != 1:
            raise RuntimeError("Expected one newly created Interactive Groom description.")
        description = shapes[0]
        transform = _parent(description)
        base, stack = _spline_stack(description)
        sculpts = [node for node in stack if cmds.nodeType(node) == "xgmModifierSculpt"]
        if len(sculpts) != 1:
            raise RuntimeError("The native description did not create its editable Sculpt modifier.")
        sculpt = sculpts[0]
        sculpt_in, mute, frozen, tweaks, active_tweak = _plugs(
            sculpt, "inSplineData", "mute", "frozen", "tweaks", "activeTweak")
        # Keep the layer and activeTweak that Maya initializes. An array's
        # logical index need not be the ID used by the artist-facing editor.
        layers = cmds.getAttr(tweaks, multiIndices=True) or []
        if len(layers) != 1 or not cmds.getAttr(active_tweak):
            raise RuntimeError("The native Sculpt modifier did not initialize one active layer.")
        layer = "{}[{}]".format(tweaks, layers[0])
        children = cmds.attributeQuery("tweaks", node=sculpt, listChildren=True) or []
        if not {"enable", "lock"}.issubset(children):
            raise RuntimeError("Cannot enable the sculpt layer. Installed tweak attributes: {}".format(children))

        converter = cmds.createNode("xgmCurveToSpline", name=name + "_CurveToSpline")
        # Validate the installed xgenToolkit plugs before wiring the documented
        # Curve to Spline cache mode. In this mode there are no curve DAG inputs.
        file_plug, cache_plug, curves_plug, spline_in, spline_out, mesh_in = _plugs(
            converter, "fileName", "useAlembicCurve", "useMayaCurve", "inSplineData", "outSplineData", "inMeshData")
        mesh_out, = _plugs(base, "outMeshData")
        source = cmds.connectionInfo(sculpt_in, sourceFromDestination=True)
        cmds.connectAttr(mesh_out, mesh_in)
        cmds.connectAttr(source, spline_in)
        cmds.setAttr(curves_plug, False)
        cmds.setAttr(cache_plug, True)
        # The archive has one static sample. It needs no scene time connection.
        cmds.setAttr(file_plug, path, type="string")
        cmds.connectAttr(spline_out, sculpt_in, force=True)

        active, width, taper = _plugs(description, "activeSculpt", "width", "widthTaper")
        # The Alembic carries final diameters. Keep the description's width
        # multiplier neutral and leave width sculpting in the normal DG stack.
        cmds.setAttr(width, 1.0)
        cmds.setAttr(taper, 0.0)
        cmds.setAttr(mute, False)
        cmds.setAttr(frozen, False)
        cmds.setAttr(layer + ".enable", True)
        cmds.setAttr(layer + ".lock", False)
        sculpt_message = sculpt + ".message"
        if not cmds.isConnected(sculpt_message, active):
            cmds.connectAttr(sculpt_message, active, force=True)
        count = cmds.xgmSplineQuery(splineCount=transform)
        if count != EXPECTED_CURVES:
            raise RuntimeError("Maya evaluated {} splines from a cache of {}."
                               .format(count, EXPECTED_CURVES))
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        # Discard only this attempt's description and modifiers. Keep the scalp
        # selected for Maya's documented UI workflow and never show default hair.
        new_nodes = _ig_nodes() - before
        cleanup = [_parent(node) if cmds.nodeType(node) == "xgmSplineDescription" else node for node in new_nodes]
        if cleanup:
            try:
                cmds.delete(cleanup)
            except RuntimeError as cleanup_error:
                cmds.warning("AnyHair: remove these incomplete XGen nodes before retrying: {}. {}"
                             .format(", ".join(cleanup), cleanup_error))
        cmds.select(scalp_transform, replace=True)
        raise RuntimeError(u"Interactive setup failed in Maya {}. {}\n\n"
                           u"With the scalp selected, use Generate > Create Interactive Groom Splines. "
                           u"In the Interactive Groom Editor add Curve to Spline below Sculpt. "
                           u"In its Attribute Editor disable Curves, enable Cache, then browse to {}. "
                           u"Set the description's Width Scale to 1 and Taper to 0 for baked widths. "
                           u"Click Edit on the Sculpt layer to use the grooming brushes."
                           .format(cmds.about(version=True), exc, path))
    cmds.select(transform, replace=True)
    return transform


def main(scalp=None, directory=None):
    """Import the bundle or bind to a user-supplied matching mesh."""
    try:
        if cmds.upAxis(query=True, axis=True).lower() != "y":
            raise RuntimeError("Use a Y-up Maya scene. AnyHair Alembic positions are in centimetres.")
        if cmds.currentUnit(query=True, linear=True).lower() != "cm":
            raise RuntimeError("Set Maya Preferences > Settings > Working Units > Linear to "
                               "centimetres (cm) before importing this Y-up bundle.")
        include_scalp = bool(SCALP_FILE and scalp is None)
        directory = _bundle_dir(directory, include_scalp)
        curve_path = _path(directory, CURVE_FILE)
        _warn_paths(curve_path)
        if not include_scalp:
            meshes = _shapes(scalp, "mesh") if scalp else (
                cmds.ls(selection=True, dag=True, type="mesh", noIntermediate=True, long=True) or [])
            if len(meshes) != 1:
                raise RuntimeError("Select the matching binding scalp mesh before running the loader.")
            scalp = meshes[0]

        classic = PROFILE == "XGEN_GUIDES"
        arnold = False
        if classic:
            _ensure_classic_scene()
            arnold = _load_classic_renderer()
        _load_plugin("xgenToolkit")
        if include_scalp or classic:
            if classic or SCALP_FORMAT == "abc":
                _load_plugin("AbcImport")
            group = cmds.ls(cmds.group(empty=True, world=True, name=":" + GROUP_NAME), long=True)[0]
            name = group.rsplit("|", 1)[-1]
            if include_scalp:
                scalp = _import_scalp(directory, group)
                # Classic patches are named after the bound geometry. Give
                # this imported scalp a unique name for repeat imports.
                if classic or SCALP_FORMAT == "obj":
                    cmds.rename(_parent(scalp), ":" + name + "_Scalp")
                    scalp, = _shapes(group, "mesh")
                if BINDING_WARNING:
                    cmds.warning(BINDING_WARNING)
        else:
            name = GROUP_NAME
        if not cmds.polyEvaluate(scalp, uvcoord=True):
            raise RuntimeError("Make the matching, populated UV set current on the binding scalp.")
        if classic:
            result = _classic(scalp, _import(curve_path, group, "nurbsCurve"), name, arnold)
        else:
            result = _interactive(scalp, curve_path, name)
        if include_scalp and HIDE_IMPORTED_SCALP:
            cmds.setAttr(scalp + ".visibility", False)
        return result
    except _Cancelled:
        cmds.warning("AnyHair: Import canceled.")
        return None
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        if not cmds.about(batch=True):
            cmds.confirmDialog(title="AnyHair XGen import", message=u"{}".format(exc), button=["OK"])
        raise


def onMayaDroppedPythonFile(*args, **kwargs):
    main()


if not globals().get("__file__") or globals().get("__name__") == "__main__":
    main()
'''


_USE_SCRIPT_DIR = object()


def _maya_loader_script(path: Path, *, profile: str, scalp_path: Path | None, group_name: str,
                        curve_count: int, hide_imported_scalp: bool = False, scalp_format: str = "abc",
                        export_dir_hint=_USE_SCRIPT_DIR, binding_warning: str | None = None,
                        layout: xgen_guides.Layout | None = None) -> str:
    if scalp_format not in ("abc", "obj"):
        raise ValueError(f"Unsupported XGen scalp format: {scalp_format!r}")
    if export_dir_hint is _USE_SCRIPT_DIR:
        export_dir_hint = path.parent.as_posix()

    def py_literal(value: str | None) -> str:
        # Unicode literals also work in Maya 2020's Python 2.7 Script Editor.
        return "None" if value is None else "u" + ascii(value)

    return (
        f'"""{_MAYA_LOADER_DOC}"""\n\n'
        f"PROFILE = {py_literal(profile)}\nCURVE_FILE = {py_literal(path.name)}\n"
        f"SCALP_FILE = {py_literal(None if scalp_path is None else scalp_path.name)}\n"
        f"SCALP_FORMAT = {py_literal(scalp_format)}\n"
        f"GROUP_NAME = {py_literal(group_name)}\nEXPORT_DIR_HINT = {py_literal(export_dir_hint)}\n"
        f"BINDING_WARNING = {py_literal(binding_warning)}\n"
        f"EXPECTED_CURVES = {curve_count}\n"
        f"CLASSIC_LAYOUT = {layout.payload() if layout is not None else None!r}\n"
        f"CLASSIC_DENSITY = {layout.density if layout is not None else None!r}\n"
        f"HIDE_IMPORTED_SCALP = {hide_imported_scalp!r}\n"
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
    scale_cm: float | None = 100.0,
    scale_mode: str = XGEN_SCALE_SCENE,
    custom_scale_cm: float | None = None,
    evaluate_modifiers: bool = True,
    max_curves: int | None = None,
    guide_cv_count: int = DEFAULT_GUIDE_CV_COUNT,
    strict_guides: bool = False,
) -> XGenExportResult:
    """Export curves and optional companions. Scale is cm per Blender world unit.

    Scene mode preserves the Python API's scale_cm default of 100 cm/unit.
    Pass scale_cm=None to read Blender's unit settings, as the operator does.
    Calibrated mode requires a saved solver calibration and uniform world scale.

    Guides uses the companion groom when available, or the authored base of
    the render groom as a fallback. Set strict_guides=True to reject this
    fallback. The result records "authored_guides" or "render_fallback" for
    Classic and None for Interactive. Interactive uses the evaluated viewport
    strands, including Finish, when evaluate_modifiers is enabled. The default
    Classic budget is 320 guides with at most 24 CVs each. A positive guide_cv_count
    must exceed the curve degree and only applies to Classic. Set max_curves=0 to keep
    every strand and guide_cv_count=0 to keep every original CV on exported guides.
    Count reduction selects at most one guide per exact root. Curved cubic guides
    are fitted to the evaluated spline with pinned endpoints and launch direction.
    Lines and polylines retain the control-polygon arc-length convention.
    Interactive keeps all strands by default and accepts an explicit max_curves.
    """
    import bpy

    if max_curves is None:
        max_curves = DEFAULT_GUIDE_CAP if profile == XGEN_GUIDES else 0
    try:
        cap = operator.index(max_curves)
        cv_limit = operator.index(guide_cv_count)
    except TypeError as exc:
        raise ValueError("max_curves and guide_cv_count must be integers") from exc
    if cap < 0:
        raise ValueError("max_curves must be zero or a positive integer")
    if cv_limit < 0 or cv_limit == 1:
        raise ValueError("guide_cv_count must be zero or at least two")
    if groom_obj is None or groom_obj.type != "CURVES":
        raise ValueError("XGen export requires a Blender hair Curves groom")
    path = _abc_path(bpy.path.abspath(str(filepath)), profile)
    context = context or bpy.context
    surface, guide = _scalp_and_guides(context, groom_obj, profile)
    if export_scalp and surface is None:
        raise ValueError(f"{groom_obj.name!r} has no binding scalp mesh")
    source = guide if guide is not None else groom_obj
    guide_provenance = None
    if profile == XGEN_GUIDES:
        if guide is not None or source.get("any_hair_guides"):
            guide_provenance = "authored_guides"
        elif strict_guides:
            raise ValueError(f"{groom_obj.name!r} requires authored guides for strict Classic XGen export")
        else:
            guide_provenance = "render_fallback"
    mm_world = None
    if scale_mode == XGEN_SCALE_CALIBRATED:
        mm_world = source.get("any_hair_groom_mm_world")
        if mm_world is None:
            mm_world = groom_obj.get("any_hair_groom_mm_world")
        if mm_world is None and surface is not None:
            mm_world = surface.get("groom_mm_world")
    if not export_scalp and profile != XGEN_GUIDES:
        surface = None
    chart = source.get(FACIAL_BIND_CHART_KEY) if surface is not None else None
    binding_only = bool(export_scalp and surface is not None and groom_obj.get(GROOM_MODE_KEY) == 'FACIAL' and
                        (chart is not None or surface.get('is_groom_scalp')))
    binding_warning = None
    if (export_scalp and surface is not None and chart is None and source.get("any_hair_direct_binding")
            and source.get("any_hair_binding_subset", True)):
        # Older grooms store only sampled pins, which cannot reconstruct the growth mask.
        binding_warning = ("AnyHair: XGen binds the entire exported mesh. A Blender face mask does not "
                           "limit growth in Maya. Use a density mask or a matching scalp patch.")
    with _evaluation(context, source, surface) as depsgraph:
        use_evaluated = evaluate_modifiers and guide_provenance != "render_fallback"
        evaluated = source.evaluated_get(depsgraph) if use_evaluated else source
        if scale_mode == XGEN_SCALE_SCENE and scale_cm is not None:
            scale_cm = _scale_cm(scale_cm)
        else:
            units = getattr(context.scene, "unit_settings", None)
            scale_cm = resolve_xgen_scale_cm(
                scale_mode, meters_per_world_unit=getattr(units, "scale_length", 1.),
                mm_world=mm_world, custom_scale_cm=custom_scale_cm,
                uniform_scale=(_uniform_scale(_world_matrix(evaluated), evaluated.name)
                               if scale_mode == XGEN_SCALE_CALIBRATED else 1.),
            )
        authored = _extract_curves(evaluated, scale_cm, guides=profile == XGEN_GUIDES)
        need_surface = (export_scalp or export_maya_script or 0 < cap < len(authored.n_vertices)
                        or (cv_limit and np.any(authored.n_vertices > cv_limit)))
        if surface is not None and need_surface:
            evaluated_scalp = surface.evaluated_get(depsgraph) if use_evaluated else surface
            scalp = (_extract_scalp(chart, scale_cm, 'UVMap', skin=evaluated_scalp, geometry_only=not export_scalp)
                     if chart is not None else _extract_scalp(evaluated_scalp, scale_cm, source.data.surface_uv_map,
                                                              geometry_only=not export_scalp))
        else:
            scalp = None
        render_groups = render_points = render_offsets = None
        if profile == XGEN_GUIDES and source != groom_obj and scalp is not None:
            hair = groom_obj.data
            render_groups = _attribute(hair, "lock_id", "CURVE", "INT")
            if (render_groups is not None and cv_limit and 0 < cap < len(authored.n_vertices)
                    and "scalp_gather_end" in (authored.semantics or {})):
                render_offsets = _collection_values(hair.curve_offset_data, "value", np.int32)
                local = _collection_values(hair.position_data, "vector", np.float32, 3)
                if len(render_offsets) == len(render_groups):
                    render_offsets = np.append(render_offsets, np.int32(len(local)))
                render_points = _world_points(local, _world_matrix(groom_obj), scale_cm)
        curves = _limit_curves(authored, profile, cap, cv_limit, scalp, render_groups=render_groups,
                               render_points=render_points, render_offsets=render_offsets)
        if not export_scalp:
            scalp = None

    stem = re.sub(r"[^A-Za-z0-9_]+", "_", path.stem).strip("_") or "Groom"
    group_name = f"AnyHair_XGen_{stem}"
    scalp_path = path.with_name(f"{path.stem}_scalp.abc") if scalp is not None else None
    script_path = path.with_name(f"{path.stem}_maya_xgen.py") if export_maya_script else None
    outputs: list[tuple[Path, Callable[[BinaryIO], None]]] = []
    if scalp_path is not None:
        outputs.append((scalp_path, lambda stream: _write_archive(
            stream, None, scalp, profile, group_name + "_scalp", hidden_binding=binding_only)))
    if script_path is not None:
        script = _maya_loader_script(path, profile=profile, scalp_path=scalp_path, group_name=group_name,
                                     curve_count=len(curves.n_vertices), hide_imported_scalp=binding_only,
                                     binding_warning=binding_warning, layout=curves.layout).encode("utf-8")

        def write_script(stream: BinaryIO) -> None:
            stream.write(script)

        outputs.append((script_path, write_script))
    outputs.append((path, lambda stream: _write_archive(stream, curves, None, profile, group_name + "_curves")))
    _publish_outputs(outputs)
    y = curves.points[:, 1]
    return XGenExportResult(path, scalp_path, script_path, profile, len(curves.n_vertices), len(curves.points),
                            0 if scalp is None else len(scalp.faces), scale_cm, guide_provenance, scale_mode,
                            float(y.max()) - float(y.min()), binding_warning)


__all__ = [
    "DEFAULT_GUIDE_CAP", "DEFAULT_GUIDE_CV_COUNT", "MAYA_BASIS", "XGEN_GUIDES", "XGEN_INTERACTIVE",
    "XGEN_SCALE_SCENE", "XGEN_SCALE_RAW_CM", "XGEN_SCALE_CALIBRATED", "XGEN_SCALE_CUSTOM", "resolve_xgen_scale_cm",
    "XGenCurveData", "XGenExportResult", "XGenScalpData",
    "blender_to_maya_cm", "export_xgen_groom", "write_xgen_alembic",
]
