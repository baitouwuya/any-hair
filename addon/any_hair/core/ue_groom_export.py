"""Write static Unreal Grooms (Alembic/Ogawa) without an Alembic Python SDK.

Coordinates are Blender world space converted to UE centimeters: Blender
(-Y forward, +Z up) to UE (+X forward, +Z up), i.e. (-y, -x, z). Use identity
rotation and scale in the UE Groom importer, and the same basis for the head.
Root UVs are on the generated binding scalp; RGB and UVs are never transformed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from struct import pack
from tempfile import NamedTemporaryFile

import numpy as np


UE_GROOM_FULL = "UE_GROOM_FULL"
UE_GUIDES_ONLY = "UE_GUIDES_ONLY"

_UE_BASIS = np.array(((0., -1., 0.), (-1., 0., 0.), (0., 0., 1.)))
_DATA = 1 << 63
_SCALAR, _ARRAY = 1, 2
_BOOL, _UINT8, _INT16, _INT32, _F32, _F64 = 0, 1, 4, 6, 10, 11
_CURVE_SCHEMA = "schema=AbcGeom_Curve_v2;schemaBaseType=AbcGeom_GeomBase_v1"
_XFORM_SCHEMA = "schema=AbcGeom_Xform_v3"


@dataclass(frozen=True)
class ExportResult:
    abc_path: Path
    pins_path: Path | None
    guide_count: int
    render_curve_count: int
    guide_cv_count: int  # Zero for a variable station count.


@dataclass(frozen=True)
class _Strands:
    cv: np.ndarray
    xyz: np.ndarray
    groups: np.ndarray
    ids: np.ndarray
    guide_flags: np.ndarray
    uv: np.ndarray
    width: np.ndarray
    rgb: np.ndarray


@dataclass(frozen=True)
class _Property:
    name: str
    flags: int
    meta: str
    pointer: int
    key: bytes

    def header(self):
        name, meta = self.name.encode("ascii"), self.meta.encode("ascii")
        flags = self.flags | ((0xff << 20) if meta else 0)
        # All names/metadata in this static subset fit the 8-bit size hint.
        sample_count = b"\1" if self.flags else b""
        return pack("<I", flags) + sample_count + bytes((len(name),)) + name + (
            bytes((len(meta),)) + meta if meta else b"")


def _key(*blocks):
    # The on-disk 128-bit digests are content/cache keys, not reader checksums.
    digest = hashlib.blake2b(digest_size=16)
    for block in blocks:
        digest.update(block)
    return digest.digest()


class _Ogawa:
    """Little-endian Ogawa v1, one time sample, scalar and rank-one array props."""

    def __init__(self, stream):
        self.file = stream
        stream.write(b"Ogawa\0\0\1" + bytes(8))

    def data(self, *blocks):
        parts = [memoryview(block).cast("B") for block in blocks]
        size = sum(map(len, parts))
        if not size:
            return _DATA  # empty Ogawa data node (e.g. implicit dimensions)
        addr = self.file.tell()
        self.file.write(pack("<Q", size))
        for part in parts:
            self.file.write(part)
        return addr | _DATA

    def group(self, entries):
        entries = tuple(entries)
        if not entries:
            return 0
        addr = self.file.tell()
        self.file.write(pack("<Q", len(entries)))
        self.file.write(pack(f"<{len(entries)}Q", *entries))
        return addr

    def leaf(self, name, pod, extent, raw, *, array=False, meta=""):
        key = _key(raw)
        sample = self.data(key, raw)
        entries = (sample, _DATA) if array else (sample,)
        # Static, homogeneous, default time sampling; rank-one numeric array
        # dimensions are implicit in the stored data length and POD extent.
        flags = (extent << 12) | (pod << 4) | 0x0c00 | (_ARRAY if array else _SCALAR)
        return _Property(name, flags, meta, self.group(entries), key)

    def compound(self, name, children, meta=""):
        headers = b"".join(prop.header() for prop in children)
        entries = [p.pointer for p in children]
        if entries:
            entries.append(self.data(headers))
        return _Property(name, 0, meta, self.group(entries), _key(headers, *(p.key for p in children)))

    def object(self, name, meta, props, children=()):
        child_headers = b"".join(header for header, _, _ in children)
        child_key = _key(child_headers, *(key for _, _, key in children))
        headers = self.data(child_headers, props.key, child_key)
        pointer = self.group((props.pointer, *(ptr for _, ptr, _ in children), headers))
        name, meta = name.encode("ascii"), meta.encode("ascii")
        header = pack("<I", len(name)) + name + (b"\xff" + pack("<I", len(meta)) + meta if meta else b"\0")
        return header, pointer, _key(props.key, child_key)

    def finish(self, top):
        archive = self.group((self.data(pack("<i", 0)), self.data(pack("<i", 10809)), top,
                              self.data(b"_ai_Application=AnyHair;_ai_Description=Static UE Groom (cm)"),
                              self.data(pack("<IdId", 1, 1., 1, 0.)), _DATA))
        self.file.seek(5)
        self.file.write(b"\xff\0\1" + pack("<Q", archive))


def _geom_meta(scope, pod, extent=1):
    name = "int32_t" if pod == _INT32 else "float32_t"
    # Epic reads FLOAT2/FLOAT3 as IV2f/IV3fGeomParam (strict matching).
    interpretation = "interpretation=vector;" if extent > 1 else ""
    return (f"arrayExtent=1;geoScope={scope};{interpretation}isGeomParam=true;"
            f"podExtent={extent};podName={name}")


def _curve_object(writer, name, data):
    def geom(name, values, scope, pod=_F32, extent=1):
        return writer.leaf(name, pod, extent, values, array=True, meta=_geom_meta(scope, pod, extent))

    width = geom("groom_width", data.width, "vtx")
    arb = writer.compound(".arbGeomParams", (
        geom("groom_guide", data.guide_flags, "uni", _INT32),
        geom("groom_group_id", data.groups, "uni", _INT32),
        geom("groom_id", data.ids, "uni", _INT32),
        geom("groom_root_uv", data.uv, "uni", extent=2),
        width,
        geom("groom_color", data.rgb, "vtx", extent=3),
    ))
    xyz = data.xyz
    bounds = pack("<6d", *xyz.min(axis=0), *xyz.max(axis=0))
    schema = writer.compound(".geom", (
        writer.leaf(".selfBnds", _F64, 6, bounds, meta="interpretation=box"),
        writer.leaf("P", _F32, 3, xyz, array=True, meta="geoScope=vtx;interpretation=point"),
        writer.leaf("nVertices", _INT32, 1, data.cv, array=True),
        writer.leaf("curveBasisAndType", _UINT8, 4, b"\1\0\0\0"),  # linear, nonperiodic, no basis
        replace(width, name="width"),  # schema width also serves generic Alembic readers
        arb,
    ), _CURVE_SCHEMA)
    return writer.object(name, _CURVE_SCHEMA + ";schemaObjTitle=AbcGeom_Curve_v2:.geom",
                         writer.compound("", (schema,)))


def _write_archive(stream, guides, render):
    writer = _Ogawa(stream)
    children = [_curve_object(writer, "Guides", guides)]
    if render is not None:
        children.append(_curve_object(writer, "RenderStrands", render))
    version = writer.compound(".userProperties", (
        writer.leaf("groom_version_major", _INT16, 1, pack("<h", 1)),
        writer.leaf("groom_version_minor", _INT16, 1, pack("<h", 5)),
    ))
    xform = writer.compound(".xform", (
        writer.leaf(".inherits", _BOOL, 1, b"\1"),
        writer.leaf(".ops", _UINT8, 1, b"\x30"),  # matrix op
        writer.leaf(".vals", _F64, 16, pack("<16d", *(float(i % 5 == 0) for i in range(16)))),
        version,
    ), _XFORM_SCHEMA)
    groom = writer.object("Groom", _XFORM_SCHEMA + ";schemaObjTitle=AbcGeom_Xform_v3:.xform",
                          writer.compound("", (xform,)), children)
    _, top, _ = writer.object("", "", writer.compound("", ()), (groom,))
    writer.finish(top)


def _attribute(data, name, domain, kind, field, count, extent=1):
    attr = data.attributes.get(name)
    if attr is None or (attr.domain, attr.data_type, len(attr.data)) != (domain, kind, count):
        raise ValueError(f"Missing or invalid {name} on {data.name}; regenerate the v2 groom")
    shape = (count,) if extent == 1 else (count, extent)
    values = np.empty(shape, {"INT": "<i4", "BOOLEAN": bool}.get(kind, "<f4"))
    attr.data.foreach_get(field, values.ravel())
    if kind != "INT" and not np.isfinite(values).all():
        raise ValueError(f"Nonfinite {name} on {data.name}")
    return values


def _world_to_ue(matrix, cm_per_unit):
    matrix = np.asarray(matrix, np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("The groom has a nonfinite transform")
    linear = _UE_BASIS @ matrix[:3, :3] * cm_per_unit
    gram = linear.T @ linear
    scale2 = np.trace(gram) / 3.
    if scale2 <= 0. or not np.allclose(gram / scale2, np.eye(3), atol=1e-5, rtol=0.):
        raise ValueError("Groom export requires a uniform, nonsingular scale for fiber diameters")
    return linear, _UE_BASIS @ matrix[:3, 3] * cm_per_unit, np.sqrt(scale2)


def _read_curves(obj, matrix, cm_per_unit, *, is_guide):
    data = obj.data
    n, m = len(data.curves), len(data.position_data)
    if n == 0:
        raise ValueError(f"{obj.name} has no evaluated curves")
    offsets = np.empty(len(data.curve_offset_data), "<i4")
    data.curve_offset_data.foreach_get("value", offsets)
    if len(offsets) == n:
        offsets = np.append(offsets, np.int32(m))
    cv = np.diff(offsets)
    if len(cv) != n or int(offsets[0]) != 0 or int(offsets[-1]) != m or cv.min() < 2:
        raise ValueError(f"Invalid curve topology on {obj.name}")
    cyclic = data.attributes.get("cyclic")
    if cyclic is not None:
        values = np.empty(n, bool)
        cyclic.data.foreach_get("value", values)
        if values.any():
            raise ValueError(f"{obj.name} contains closed curves; Groom curves must be open")

    def integers(name):
        values = _attribute(data, name, "CURVE", "INT", "value", n)
        if np.any(values < 0):
            raise ValueError(f"Negative {name} on {obj.name}")
        return values

    flag = integers("groom_guide")
    groups = integers("lock_id" if data.attributes.get("lock_id") else "groom_group_id")
    # Assign export-only identifiers without partitioning live XPBD locks by strand.
    ids = integers("groom_id") if data.attributes.get("groom_id") else np.arange(n, dtype="<i4")
    if not np.all(flag == int(is_guide)):
        raise ValueError(f"Incorrect groom_guide flags on {obj.name}")
    uv = _attribute(data, "groom_root_uv", "CURVE", "FLOAT2", "vector", n, 2)
    width = _attribute(data, "groom_width" if is_guide else "radius", "POINT", "FLOAT", "value", m)
    color = "groom_color" if "groom_color" in data.attributes else "source_color"
    rgb = np.ascontiguousarray(_attribute(data, color, "POINT", "FLOAT_COLOR", "color", m, 4)[:, :3])
    linear, offset, scale = _world_to_ue(matrix, cm_per_unit)
    xyz = np.empty((m, 3), "<f4")
    data.position_data.foreach_get("vector", xyz.ravel())
    for block in range(0, m, 262144):
        p = xyz[block:block + 262144]
        p[:] = p @ linear.T + offset
    if not is_guide and 'groom_core' in data.attributes:
        core = _attribute(data, 'groom_core', 'POINT', 'BOOLEAN', 'value', m)
        # Blender hides these controls with zero evaluated radius. The export
        # retains a positive sub-filament diameter and the scalp-to-tip path.
        core_width = width[offsets[1:] - 1] * .001
        hidden = core & (width == 0.)
        width[hidden] = np.repeat(core_width, cv)[hidden]
    np.multiply(width, scale * (1. if is_guide else 2.), out=width, dtype=np.float64)
    if (not np.isfinite(xyz).all() or not np.isfinite(width).all() or np.any(width < 0.) or
            np.any(width[offsets[:-1]] <= 0.)):
        raise ValueError(f"Invalid converted points or diameters on {obj.name}")
    return _Strands(cv, xyz, groups, ids, flag, uv, width, rgb)


def _round_solver_guide(controls):
    """Bevel sharp solver corners within a quarter of the shorter adjacent segment."""
    directions = np.diff(controls[:, :3], axis=0)
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths <= 1e-7):
        raise ValueError('Guide export has zero-length rest spans (check scene scale and origin)')
    direction = directions / lengths[:, None]
    sharp = np.flatnonzero(np.sum(direction[:-1] * direction[1:], axis=1) < .13) + 1
    if not len(sharp):
        return controls
    if np.any(np.sum(direction[sharp - 1] * direction[sharp], axis=1) < -.91):
        raise ValueError('Guide export has a near reversal. Regenerate the guides.')
    samples = []
    previous = 0
    t = np.array([0., .25, .42, .5, .58, .75, 1.])[:, None]
    for i in sharp:
        vertex = controls[i]
        reach = .22 * min(lengths[i - 1], lengths[i])
        a = vertex + (controls[i - 1] - vertex) * (reach / lengths[i - 1])
        b = vertex + (controls[i + 1] - vertex) * (reach / lengths[i])
        samples.extend((controls[previous:i], a * (1. - t)**2 + vertex * (2. * t * (1. - t)) + b * t**2))
        previous = i + 1
    samples.append(controls[previous:])
    return np.concatenate(samples)


def _solver_grid(guides):
    # The sidecar consumer uses a rectangular array. Subdivide existing spans
    # instead of replacing the guide by uniformly spaced chords across loops.
    from heapq import heapify, heappop, heappush

    authored = np.column_stack((guides.xyz, guides.width, guides.rgb)).astype(np.float64)
    offsets = np.r_[0, np.cumsum(guides.cv, dtype=np.int64)]
    paths = [_round_solver_guide(authored[i:j]) for i, j in zip(offsets[:-1], offsets[1:])]
    count = max(map(len, paths))
    samples = np.empty((len(paths) * count, authored.shape[1]), dtype='<f4')
    for row, path in enumerate(paths):
        lengths = np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1)
        steps = np.ones(len(lengths), dtype=np.int32)
        queue = [(-v, i) for i, v in enumerate(lengths)]
        heapify(queue)
        for _ in range(count - len(path)):
            _, i = heappop(queue)
            steps[i] += 1
            heappush(queue, (-lengths[i] / steps[i], i))
        end = np.cumsum(steps)
        start = end - steps
        indexes = np.repeat(np.arange(len(steps)), steps)
        t = ((np.arange(count - 1) - start[indexes]) / steps[indexes])[:, None]
        out = samples[row * count:(row + 1) * count]
        out[:-1] = path[indexes] + (path[indexes + 1] - path[indexes]) * t
        out[-1] = path[-1]
    return replace(guides, cv=np.full(len(paths), count, '<i4'), xyz=np.ascontiguousarray(samples[:, :3]),
                   width=np.ascontiguousarray(samples[:, 3]), rgb=np.ascontiguousarray(samples[:, 4:]))


def _pin_payload(guides, abc, scalp, cm_per_unit, scalp_matrix, *, sidecar=True, evaluated_mesh=None):
    n, cv = len(abc.cv), int(abc.cv[0])
    if len(np.unique(abc.ids)) != n:
        raise ValueError("Guide IDs must be unique")
    curve_starts = np.r_[0, np.cumsum(abc.cv[:-1], dtype=np.int64)]
    if sidecar:
        if cv < 2 or not np.all(abc.cv == cv):
            raise ValueError("The XPBD sidecar requires equal guide knot counts")
        steps = np.diff(abc.xyz.reshape(n, cv, 3).astype(np.float64), axis=1)
        rest = np.linalg.norm(steps, axis=-1)
        if np.any(rest <= 1e-7):
            raise ValueError("Guide export has zero-length rest spans (check scene scale and origin)")
        direction = steps / rest[..., None]
        if np.any(np.sum(direction[:, 1:] * direction[:, :-1], axis=-1) <= 0.):
            raise ValueError("Guide export has a 90-degree kink or reversal. Regenerate the guides.")

    mesh = scalp.data
    if evaluated_mesh is not None:
        from .groom_setup import _loop_triangle_table

        faces, corner, polygons = _loop_triangle_table(mesh)
        evaluated_table = _loop_triangle_table(evaluated_mesh)
        if len(mesh.vertices) != len(evaluated_mesh.vertices) or not all(
            np.array_equal(a, b) for a, b in zip((faces, corner, polygons), evaluated_table)
        ):
            raise ValueError("Evaluated scalp topology differs from the binding triangles. Regenerate the groom.")
    else:
        # Legacy proxy IDs are triangle polygon IDs.
        starts = np.empty(len(mesh.polygons), "<i4")
        sizes = np.empty_like(starts)
        mesh.polygons.foreach_get("loop_start", starts)
        mesh.polygons.foreach_get("loop_total", sizes)
        if np.any(sizes != 3):
            raise ValueError("Guide pins no longer match the triangular proxy scalp. Regenerate the groom.")
        corner = starts[:, None] + np.arange(3)
        verts = np.empty(len(mesh.loops), "<i4")
        mesh.loops.foreach_get("vertex_index", verts)
        faces = np.ascontiguousarray(verts[corner])
    index = _attribute(guides.data, "xpbd_root_triangle", "CURVE", "INT", "value", n)
    bary = _attribute(guides.data, "xpbd_root_barycentric", "CURVE", "FLOAT_VECTOR", "vector", n, 3)
    if (np.any(index < 0) or np.any(index >= len(faces)) or np.any(bary < 0.) or
            not np.allclose(bary.sum(axis=1), 1., atol=1e-6, rtol=0.)):
        raise ValueError("Guide pins no longer match the binding triangles. Regenerate the groom.")
    if evaluated_mesh is not None:
        bind_vertices = np.column_stack([
            _attribute(guides.data, f"any_hair_bind_vertex_{k}", "CURVE", "INT", "value", n) for k in range(3)
        ])
        if not np.array_equal(faces[index], bind_vertices):
            raise ValueError("Binding triangle vertex order changed. Regenerate the groom.")
    position_mesh = evaluated_mesh if evaluated_mesh is not None else mesh
    xyz = np.empty((len(position_mesh.vertices), 3), "<f4")
    position_mesh.vertices.foreach_get("co", xyz.ravel())
    layer = mesh.uv_layers.get(guides.data.surface_uv_map)
    if layer is None:
        raise ValueError("The XPBD binding scalp is missing its UV map")
    uv = np.empty((len(mesh.loops), 2), "<f4")
    layer.uv.foreach_get("vector", uv.ravel())
    pinned_uv = uv[corner[index]]
    if evaluated_mesh is not None:
        evaluated_layer = evaluated_mesh.uv_layers.get(guides.data.surface_uv_map)
        if evaluated_layer is None:
            raise ValueError("The evaluated XPBD binding scalp is missing its UV map")
        evaluated_uv = np.empty((len(evaluated_mesh.loops), 2), "<f4")
        evaluated_layer.uv.foreach_get("vector", evaluated_uv.ravel())
        if not np.array_equal(pinned_uv, evaluated_uv[corner[index]]):
            raise ValueError("Evaluated scalp UVs differ from the pinned UVs. Regenerate the groom.")
    # Scalp transforms affect points only. Fiber widths use the curve object's scale.
    local = np.einsum("ij,ijk->ik", bary, xyz[faces[index]].astype(np.float64))
    if evaluated_mesh is not None:
        matrix = np.asarray(scalp_matrix, np.float64)
        root = ((local @ matrix[:3, :3].T + matrix[:3, 3]) @ _UE_BASIS.T) * cm_per_unit
    else:
        linear, offset, _ = _world_to_ue(scalp_matrix, cm_per_unit)
        root = local @ linear.T + offset
    root_uv = np.einsum("ij,ijk->ik", bary, pinned_uv)
    if not (np.allclose(abc.xyz[curve_starts], root, atol=2e-5, rtol=2e-7) and
            np.allclose(abc.uv, root_uv, atol=2e-6, rtol=0.)):
        raise ValueError("Guide roots or UVs moved off their pinned rest triangles; regenerate the groom")
    if not sidecar:
        return None
    return {
        "schema": "any_hair.xpbd_pins.v1", "units": "cm", "space": "UE world (X forward, Z up)",
        "guide_count": n, "cv_count": cv, "guide_ids": abc.ids.tolist(), "group_ids": abc.groups.tolist(),
        "group_names": list(guides.get("groom_group_names", ())),
        "root_triangle_indices": index.tolist(), "root_barycentrics": bary.tolist(),
        "rest_lengths": rest.tolist(), "scalp_vertex_count": len(xyz), "scalp_triangle_count": len(faces),
        "scalp_triangle_vertices": faces[index].tolist(),
        "scalp_topology_sha256": hashlib.sha256(faces.astype("<i4", copy=False)).hexdigest(),
        **({"root_triangle_domain": "blender_loop_triangles"} if evaluated_mesh is not None else {}),
    }


def export_ue_groom_alembic(filepath, groom_obj, *, profile=UE_GROOM_FULL, export_xpbd_pins=False, context=None):
    """Export the current static groom, returning the paths and curve counts.

    Full mode exports editable CVs after the viewport modifiers (including
    Finish). Proxy grooms use the original guide polylines. Direct-bound guides
    use the evaluated binding pose. Their XPBD pins use Blender's original
    loop-triangle rows and corner order, including for n-gons and reflections.
    """
    import bpy
    from .groom_setup import _DIRECT_BINDING, find_groom_guides

    if profile not in (UE_GROOM_FULL, UE_GUIDES_ONLY):
        raise ValueError(f"Unsupported UE groom profile: {profile}")
    if export_xpbd_pins and profile != UE_GUIDES_ONLY:
        raise ValueError("The XPBD pin sidecar is available for the guides-only profile")
    guide = find_groom_guides(groom_obj)
    if guide is None:
        raise ValueError("Generate or regenerate the groom with physics guides enabled before exporting")
    if guide.constraints or any(
        mod.type != 'NODES' or mod.node_group is None or not mod.node_group.get('any_hair_surface_deform')
        for mod in guide.modifiers
    ):
        raise ValueError("Only the authored UV surface deformation is supported on exported guides")
    path = Path(bpy.path.abspath(str(filepath)))
    if path.suffix.lower() != ".abc":
        raise ValueError("UE Groom export requires an .abc filename")
    context = context or bpy.context
    deps = context.evaluated_depsgraph_get()
    cm = float(context.scene.unit_settings.scale_length) * 100.
    scalp = guide.data.surface
    if scalp is None or guide.parent != scalp:
        raise ValueError("The guide object is not attached to its binding scalp")
    if guide.get(_DIRECT_BINDING):
        from .xgen_export import _evaluation

        with _evaluation(context, guide) as guide_deps:
            evaluated_guide = guide.evaluated_get(guide_deps)
            evaluated_scalp = scalp.evaluated_get(guide_deps)
            guides = _read_curves(evaluated_guide, evaluated_guide.matrix_world, cm, is_guide=True)
            if export_xpbd_pins:
                guides = _solver_grid(guides)
            pins = _pin_payload(evaluated_guide, guides, scalp, cm, evaluated_scalp.matrix_world,
                                sidecar=export_xpbd_pins, evaluated_mesh=evaluated_scalp.data)
        deps = context.evaluated_depsgraph_get()
    else:
        scalp_matrix = scalp.evaluated_get(deps).matrix_world
        guide_matrix = scalp_matrix @ guide.matrix_parent_inverse @ guide.matrix_basis
        guides = _read_curves(guide, guide_matrix, cm, is_guide=True)
        if export_xpbd_pins:
            guides = _solver_grid(guides)
        pins = _pin_payload(guide, guides, scalp, cm, scalp_matrix, sidecar=export_xpbd_pins)
    render = None
    if profile == UE_GROOM_FULL:
        evaluated = groom_obj.evaluated_get(deps)
        render = _read_curves(evaluated, evaluated.matrix_world, cm, is_guide=False)
        missing = np.setdiff1d(render.groups, guides.groups)
        if len(missing):
            raise ValueError(f"Render groups {missing.tolist()} lack guides; regenerate with more guide CVs")
        # Finish duplicates the parent's strand ID. Preserve the first instance
        # and allocate fresh IDs to its satellites and any colliding render IDs.
        _, first = np.unique(render.ids, return_index=True)
        duplicate = np.ones(len(render.ids), bool)
        duplicate[first] = False
        duplicate |= np.isin(render.ids, guides.ids)
        start = int(max(render.ids.max(), guides.ids.max())) + 1
        end = start + int(duplicate.sum())
        if end > (1 << 31):
            raise ValueError("There are too many curve IDs for the Alembic int32 field")
        render.ids[duplicate] = np.arange(start, end, dtype="<i4")

    pins_path = path.with_suffix(".xpbd_pins.json") if export_xpbd_pins else None
    abc_tmp = pins_tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            abc_tmp = Path(stream.name)
            _write_archive(stream, guides, render)
        if pins_path is not None:
            with abc_tmp.open("rb") as stream:
                pins["abc_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                pins_tmp = Path(stream.name)
                json.dump(pins, stream, allow_nan=False, separators=(",", ":"))
                stream.write("\n")
        abc_tmp.replace(path)
        if pins_tmp is not None:
            pins_tmp.replace(pins_path)
    finally:
        for temp in (abc_tmp, pins_tmp):
            if temp is not None:
                temp.unlink(missing_ok=True)
    cv_count = int(guides.cv[0]) if np.all(guides.cv == guides.cv[0]) else 0
    return ExportResult(path, pins_path, len(guides.cv), len(render.cv) if render is not None else 0, cv_count)
