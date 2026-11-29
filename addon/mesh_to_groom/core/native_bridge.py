"""ctypes mirror of mesh_to_groom_c_api.h. Importable without Blender or a loaded DLL."""
import ctypes as C
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

MTG_ABI_VERSION = 100
ATTR_XPBD_BIND_U = 'xpbd_bind_u'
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
    MtgCurveBuffers: (152, 8, {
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
    }),
    MtgPointBuffers: (136, 8, {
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
    }),
    MtgOutputGroom: (528, 8, {
        "struct_size": 0,
        "abi_version": 4,
        "curve_count": 8,
        "point_count": 12,
        "owner": 16,
        "curves": 24,
        "points": 176,
        "scalp": 312,
        "frame": 344,
        "stats": 384,
        "stats_json": 512,
        "stats_json_byte_count": 520,
        "reserved": 524,
    }),
}


def verify_layout():
    if sys.byteorder != 'little':
        raise RuntimeError('ABI 100 requires a little-endian host')
    for cls, (size, alignment, offsets) in ABI_LAYOUT.items():
        actual = {key: getattr(cls, key).offset for key, _ in getattr(cls, '_fields_', ())}
        if (C.sizeof(cls), C.alignment(cls), actual) != (size, alignment, offsets):
            raise RuntimeError(f'ABI 100 layout mismatch: {cls.__name__}')
    return MTG_ABI_VERSION


verify_layout()


def library_filename():
    return {'win32': 'mesh_to_groom_core.dll', 'linux': 'libmesh_to_groom_core.so',
            'darwin': 'libmesh_to_groom_core.dylib'}[sys.platform]


@lru_cache(maxsize=None)
def load_library(path=None):
    filename = path or Path(__file__).resolve().parents[1] / 'bin' / library_filename()
    lib = C.CDLL(str(filename))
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
    return lib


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


class MeshSnapshot:
    """Own every pointed-to allocation through synchronous solve, including per-slot images."""
    def __init__(self, depsgraph, obj, *, geometry_only=False):
        import numpy as np
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.data
        mesh.calc_loop_triangles()
        tri = mesh.loop_triangles
        self.data = MtgInputMesh(struct_size=C.sizeof(MtgInputMesh), abi_version=100,
                                 vertex_count=len(mesh.vertices), triangle_count=len(tri))
        self._owners = []
        self._images = {}
        self._views = {}
        xyz = _read(mesh.vertices, 'co', 3, np.float32)
        matrix = np.asarray(evaluated.matrix_world, dtype=np.float64)
        det = np.linalg.det(matrix[:3, :3])
        if not np.isfinite(matrix).all() or det == 0:
            raise ValueError(f'{obj.name}: invalid world transform')
        # Limit the size of the intermediate double array on dense scans.
        for start in range(0, len(xyz), 131072):
            block = xyz[start:start + 131072]
            block[:] = block @ matrix[:3, :3].T + matrix[:3, 3]
        self.data.positions_xyz = self.pointer(xyz, PF)
        ids = _read(tri, 'vertices', 3, np.int32)
        if det < 0:
            ids = np.ascontiguousarray(ids[:, ::-1])
        self.data.triangle_indices = self.pointer(ids, PI)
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
            rgb = mat.diffuse_color[:3]
            tree = mat.node_tree
            output = tree.get_output_node('CYCLES') if tree else None
            bsdf = _link(output.inputs['Surface']) if output else None
            if bsdf and bsdf.type == 'BSDF_PRINCIPLED':
                rgb = bsdf.inputs['Base Color'].default_value[:3]
                base = _link(bsdf.inputs['Base Color'])
                normal_map = _link(bsdf.inputs['Normal'])
                normal = (_link(normal_map.inputs['Color']) if normal_map and
                          normal_map.type == 'NORMAL_MAP' and normal_map.space == 'TANGENT' else None)
                for channel, node in enumerate((base, normal)):
                    if node is None or node.type in {'VERTEX_COLOR', 'ATTRIBUTE'}:
                        continue
                    if node.type != 'TEX_IMAGE' or node.image is None or node.projection != 'FLAT':
                        raise ValueError(f'{mat.name}: bake {node.name} to a UV image for native sampling')
                    uv, mapping = _texture_uv(node, uv_default)
                    if uv is None:  # Texture has no source UV domain.
                        continue
                    tex = self.texture(node, channel)
                    setattr(materials[i], ('base_color', 'normal_gl')[channel], C.pointer(tex))
                    uv_specs[channel][i] = (uv, mapping)
            materials[i].base_color_linear_rgb[:] = rgb
        if len(materials):
            self.data.material_count = len(materials)
            self.data.materials = materials
            self.data.triangle_material_slot = self.pointer(slots, PI)
        # The same triangle-loop gather is used for UVs and corner colors.
        uv_cache = {}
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
                    rows = slice(None) if len(materials) == 1 else slots == i
                    coords = _read(layer.uv, 'vector', 2, np.float32)[loops[rows]]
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

    def pointer(self, array, kind):
        self._owners.append(array)
        return array.ctypes.data_as(kind)

    def texture(self, node, channel):
        import numpy as np
        image = node.image
        image_key = image.as_pointer()
        key = image_key, node.extension, channel
        if key in self._views:
            return self._views[key]
        if image_key not in self._images:
            w, h = image.size
            if not w or not h or len(image.pixels) != w * h * 4:
                raise ValueError(f'{image.name}: expected a loaded RGBA image')
            pixels = np.empty(w * h * 4, np.float32)
            image.pixels.foreach_get(pixels)
            self._images[image_key] = pixels
        pixels = self._images[image_key]
        # RNA returns normalized stored bytes for byte images and float buffer values
        # for float images. Only byte sRGB base color needs decoding in the DLL.
        encoding = 2 if channel else 0
        if not channel and not image.is_float and not image.colorspace_settings.is_data:
            space = image.colorspace_settings.name.casefold()
            if space == 'srgb':
                encoding = 1
            elif 'linear' not in space:
                raise ValueError(f'{image.name}: convert {space} to sRGB or scene-linear first')
        wrap = {'REPEAT': 0, 'EXTEND': 1, 'MIRROR': 2, 'CLIP': 3}[node.extension]
        w, h = image.size
        view = MtgTextureView(C.sizeof(MtgTextureView), w, h, 0, w * 16, pixels.nbytes,
                              pixels.ctypes.data_as(PF), encoding, wrap, wrap, 0)
        self._views[key] = view
        return view


FRONTS = ('AUTO', 'POS_X', 'NEG_X', 'POS_Y', 'NEG_Y')


@contextmanager
def solve(context, source_object, head_object, options):
    """Yield borrowed output. Consumers must finish every foreach_set inside this scope."""
    lib = load_library()
    depsgraph = context.evaluated_depsgraph_get()
    source = MeshSnapshot(depsgraph, source_object)
    head = MeshSnapshot(depsgraph, head_object, geometry_only=True) if head_object else None
    cfg = MtgSolveConfig(struct_size=C.sizeof(MtgSolveConfig), abi_version=MTG_ABI_VERSION,
        front_axis=FRONTS.index(options.front_axis),
        parting_mode=('AUTO', 'CENTER', 'LEFT_SIDE', 'RIGHT_SIDE', 'WHORL').index(options.parting_mode),
        seed=options.seed, strand_count=0 if options.auto_budget else options.strand_count,
        points_per_curve=options.points_per_strand, max_macro_locks=options.max_macro_locks,
        thread_count=options.thread_count, flow_precision=('AUTO','COARSE','STANDARD','ULTRA_FINE').index(options.flow_precision),
        meters_per_world_unit=context.scene.unit_settings.scale_length, root_radius_mm=options.root_radius_mm,
        tip_radius_mm=options.tip_radius_mm, volume_loft=options.volume_loft, scalp_inset_ratio=options.scalp_inset_ratio,
        head_clearance_mm=options.head_clearance_mm, depth_step_mm=options.depth_step_mm,
        fallback_color_linear_rgb=(F32 * 3)(*options.root_color), head_mesh=C.pointer(head.data) if head else None)
    out = MtgOutputGroom(struct_size=C.sizeof(MtgOutputGroom), abi_version=MTG_ABI_VERSION)
    try:
        status = lib.mtg_solve_groom(C.byref(source.data), C.byref(cfg), C.byref(out))
        if status:
            error = (lib.mtg_last_error() or b'').decode('utf-8', 'replace')
            raise RuntimeError(f'mtg_solve_groom returned {status}: {error}')
        # After solve returns, all C views are independent of the input snapshot.
        del source, head, cfg
        if not out.stats_json or not out.owner:
            raise RuntimeError('ABI 100 success returned an incomplete owned groom')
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


def dynamics_fields(arc, offsets, regions, points, *, has_mount, emergence_length):
    """Separate the guide station from the physical footprint of the surface attachment."""
    import numpy as np

    first, tip = offsets[:-1], offsets[1:] - 1
    station = np.clip(arc, 0.0, 1.0).astype(np.float32, copy=True)
    station[first], station[tip] = 0.0, 1.0
    # A crown bridge can reach several centimeters by its second knot. The
    # mesh already describes that route, so only its first millimeters are held.
    edge = np.empty(len(points), dtype=np.float32)
    edge[0] = 0.0
    edge[1:] = np.linalg.norm(np.diff(points, axis=0), axis=1)
    edge[first] = 0.0
    distance = np.cumsum(edge, dtype=np.float64)
    distance -= np.repeat(distance[first], np.diff(offsets))
    t = np.minimum(distance / emergence_length, 1.0)
    hold = (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)
    if has_mount:
        # MTG_UPDO_CAP and MTG_UPDO_COIL describe the gathered surface and knot.
        mounted = np.isin(regions, (0, 1))
        hold[np.repeat(mounted, np.diff(offsets))] = 1.0
    return station, hold


def write_curves(hair, out, *, guides):
    import numpy as np
    split, total = out.stats.guide_curve_count, out.curve_count
    if not 0 < split < total or total - split != out.stats.render_curve_count:
        raise ValueError('Invalid guide/render partitions in native groom')
    a, b = (0, split) if guides else (split, total)
    off = _view(out.curves.offsets, total + 1).ravel()
    lengths = np.diff(off[a:b + 1])
    if off[0] != 0 or off[-1] != out.point_count or lengths.min() < 2:
        raise ValueError('Invalid native curve offsets')
    start, stop = int(off[a]), int(off[b])
    hair.add_curves(lengths.tolist())
    hair.set_types(type='POLY' if guides else 'CATMULL_ROM')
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
    ombre_vals = None
    core_mask = None
    xyz_local = None
    local = off[a:b + 1] - start
    for field, _ in MtgPointBuffers._fields_:
        if field == 'positions_xyz':
            xyz_local = _view(out.points.positions_xyz, out.point_count, 3)[start:stop]
            hair.position_data.foreach_set('vector', xyz_local.ravel())
            continue
        name, kind, width = _POINT_FORMAT.get(field, (field, 'FLOAT', 1))
        values = _view(getattr(out.points, field), out.point_count, width)[start:stop]
        _attribute(hair, name, 'POINT', kind, values)
        if field == 'ombre_factor':
            ombre_vals = values.reshape(-1)
        if field == 'source_color_rgba':
            _attribute(hair, 'groom_color', 'POINT', kind, values)
            reference = np.median(values[::max(1, len(values)//4096), :3], axis=0).tolist()
        if field == 'radius':
            if guides:
                _attribute(hair, 'groom_width', 'POINT', 'FLOAT', values * 2)
            # ABI 100 v0.2 uses a positive sub-filament radius for the core.
            # Older ABI 100 buffers have no such prefix.
            threshold = values[local[1:] - 1, 0] * .01
            if np.any(values[local[:-1], 0] < threshold):
                core_mask = values[:, 0] < np.repeat(threshold, lengths)
                _attribute(hair, 'groom_core', 'POINT', 'BOOLEAN', core_mask)
    if xyz_local is not None:
        roots_i, tips_i = local[:-1], local[1:] - 1
        if ombre_vals is not None and np.any(ombre_vals[tips_i] > 0.0):
            bind_u = np.clip(ombre_vals.astype(np.float32, copy=True), 0.0, 1.0)
            bind_u[roots_i] = 0.0
            if core_mask is not None:
                bind_u[core_mask] = 0.0
            has_span = bind_u[tips_i] > 0.0
            bind_u[tips_i[has_span]] = 1.0
        else:
            edge = np.zeros(len(xyz_local), dtype=np.float32)
            if len(xyz_local) > 1:
                edge[1:] = np.linalg.norm(np.diff(xyz_local, axis=0), axis=1)
            edge[roots_i] = 0.0
            if core_mask is not None:
                edge[core_mask] = 0.0
                trans = np.flatnonzero((~core_mask[1:]) & core_mask[:-1]) + 1
                trans = trans[~np.isin(trans, roots_i)]
                edge[trans] = 0.0
            bind_u = np.empty(len(xyz_local), dtype=np.float32)
            if np.all(lengths == lengths[0]):
                m_len = int(lengths[0])
                cum = np.cumsum(edge.reshape(-1, m_len), axis=1, dtype=np.float64)
                tot = cum[:, -1:]
                idx = np.broadcast_to(np.linspace(0.0, 1.0, m_len, dtype=np.float64), cum.shape)
                bind_u[:] = np.divide(cum, tot, out=idx.copy(), where=tot > 0.0).ravel().astype(np.float32)
            else:
                for r_i, t_i in zip(roots_i, tips_i):
                    c_seg = np.cumsum(edge[r_i:t_i + 1], dtype=np.float64)
                    tot_s = float(c_seg[-1])
                    bind_u[r_i:t_i + 1] = (c_seg / tot_s if tot_s > 0.0 else np.linspace(0.0, 1.0, t_i - r_i + 1)).astype(np.float32)
            bind_u[roots_i] = 0.0
            bind_u[tips_i[lengths > 1]] = 1.0
        if core_mask is None:
            import json
            info = json.loads(C.string_at(out.stats_json, out.stats_json_byte_count)) if out.stats_json_byte_count else {}
            regions = _view(out.curves.updo_region, total)[a:b, 0]
            bind_u, hold = dynamics_fields(
                bind_u, local, regions, xyz_local, has_mount='updo_mount_world' in info,
                emergence_length=max(1e-6, info.get('skull_radius_world', .095) * .05),
            )
            _attribute(hair, 'xpbd_surface_hold', 'POINT', 'FLOAT', hold)
        _attribute(hair, ATTR_XPBD_BIND_U, 'POINT', 'FLOAT', bind_u)
    return reference
