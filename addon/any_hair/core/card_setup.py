from __future__ import annotations

import ctypes as C
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import bpy
import numpy as np

from . import native_bridge
from .groom_setup import _collection, _remove_owned
from .types import GroomConfig

_OWNED = "any_hair_owned"
_CARDS = "any_hair_cards"
_CARDS_SOURCE = "any_hair_cards_source"
_CARDS_NAME = "AnyHair_Cards"
_MATERIAL_NAME = "AnyHair | Hair Cards (Beta) | Stage02 v2"
_MATERIAL_NAME_ANIME = "AnyHair | Anime 3D Locks (Beta) | VRoid Opaque"
_UV_NAME = "UVMap"
_COLOR_ATTR = "source_color"

CARD_PROFILE_FLAGS = {
    "ARCH": native_bridge.AH_CARD_ARCH,
    "VFOLD": native_bridge.AH_CARD_VFOLD,
    "FLAT": native_bridge.AH_CARD_FLAT,
}


@dataclass
class CardConfig:
    style: str = "REALISTIC"  # ANIME | REALISTIC
    triangle_budget: int = native_bridge.AH_CARD_DEFAULT_TRIANGLE_BUDGET
    profile: str = "ARCH"
    include_undercoat_cap: bool = True  # Legacy UI setting for denser base ribbons.
    atlas_resolution: int = 2048
    external_atlas_path: str = ""
    alpha_mode: str = "MASK"  # MASK | DITHERED
    alpha_cutoff: float = 0.42
    color_mode: str = "SOURCE_TINT"  # SOURCE_TINT | ATLAS_ONLY | CUSTOM_COLOR
    custom_color: tuple[float, float, float] = (0.18, 0.12, 0.09)
    roughness: float = 0.42
    normal_strength: float = 0.46
    seed: int = 519201
    collection_name: str = "AnyHair · 发片头发"


@dataclass
class CardResult:
    object_name: str
    collection_name: str
    card_count: int
    vertex_count: int
    triangle_count: int
    layer_counts: tuple[int, int, int, int]
    atlas_size: tuple[int, int]
    uses_external_atlas: bool
    stats: dict[str, Any] = field(default_factory=dict)


def is_hair_cards(obj: bpy.types.Object | None) -> bool:
    return obj is not None and obj.type == "MESH" and bool(obj.get(_CARDS, False))


def _remove_generated_cards(objects: list[bpy.types.Object]) -> None:
    meshes, materials, images = {}, {}, {}
    for obj in objects:
        data = obj.data
        if isinstance(data, bpy.types.Mesh):
            meshes[data] = bpy.data.meshes
            for mat in data.materials:
                if mat is not None:
                    materials[mat] = bpy.data.materials
                    if mat.use_nodes and mat.node_tree is not None:
                        for node in mat.node_tree.nodes:
                            if node.type == "TEX_IMAGE" and node.image is not None:
                                images[node.image] = bpy.data.images
        bpy.data.objects.remove(obj, do_unlink=True)
    _remove_owned(
        (registry, block)
        for block, registry in (*meshes.items(), *materials.items(), *images.items())
    )


def _build_solve_config(
    context: bpy.types.Context,
    groom_config: GroomConfig,
    head_snapshot: native_bridge.MeshSnapshot | None,
) -> native_bridge.MtgSolveConfig:
    return native_bridge.MtgSolveConfig(
        struct_size=C.sizeof(native_bridge.MtgSolveConfig),
        abi_version=native_bridge.MTG_ABI_VERSION,
        front_axis=native_bridge.FRONTS.index(groom_config.front_axis),
        parting_mode=("AUTO", "CENTER", "LEFT_SIDE", "RIGHT_SIDE", "WHORL").index(
            groom_config.parting_mode
        ),
        seed=groom_config.seed,
        strand_count=0 if groom_config.auto_budget else groom_config.strand_count,
        points_per_curve=groom_config.points_per_strand,
        max_macro_locks=groom_config.max_macro_locks,
        thread_count=groom_config.thread_count,
        flow_precision=("AUTO", "COARSE", "STANDARD", "ULTRA_FINE").index(
            groom_config.flow_precision
        ),
        meters_per_world_unit=context.scene.unit_settings.scale_length,
        root_radius_mm=groom_config.root_radius_mm,
        tip_radius_mm=groom_config.tip_radius_mm,
        volume_loft=groom_config.volume_loft,
        scalp_inset_ratio=groom_config.scalp_inset_ratio,
        head_clearance_mm=groom_config.head_clearance_mm,
        depth_step_mm=groom_config.depth_step_mm,
        fallback_color_linear_rgb=(native_bridge.F32 * 3)(*groom_config.root_color),
        head_mesh=C.pointer(head_snapshot.data) if head_snapshot is not None else None,
    )


def _image_from_rgba8(
    name: str,
    rgba8: np.ndarray,
    *,
    colorspace: str,
    created: list[tuple[Any, Any]],
) -> bpy.types.Image:
    height, width, channels = rgba8.shape
    if channels != 4:
        raise ValueError(f"{name}: expected RGBA8 image, got shape {rgba8.shape}")
    img = bpy.data.images.new(name=name, width=width, height=height, alpha=True, float_buffer=False)
    img[_OWNED] = True
    created.append((bpy.data.images, img))
    img.colorspace_settings.name = colorspace
    img.alpha_mode = "STRAIGHT" if colorspace == "sRGB" else "CHANNEL_PACKED"
    # Native planes store row 0 at V=0, matching Blender Image.pixels bottom-to-top layout.
    pixels_f32 = (rgba8.astype(np.float32) * (1.0 / 255.0)).ravel()
    img.pixels.foreach_set(pixels_f32)
    img.pack()
    return img


def _load_external_atlas(path_str: str, created: list[tuple[Any, Any]]) -> bpy.types.Image:
    path = Path(bpy.path.abspath(path_str)).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"外部发片贴图不存在: {path}")
    img = bpy.data.images.load(str(path), check_existing=False)
    img[_OWNED] = True
    created.append((bpy.data.images, img))
    img.colorspace_settings.name = "sRGB"
    try:
        img.pack()
    except RuntimeError:
        pass
    return img


_CARD_MOTION = "any_hair_card_motion_v1"


def _store_card_motion(mesh, motion, vertices, triangles):
    from base64 import b85encode
    from io import BytesIO

    # Persist rest geometry and motion addresses on the same mesh datablock.
    # A .blend reload or a prior evaluation must never rebind deformed vertices.
    buffer = BytesIO()
    np.savez_compressed(buffer, **motion, rest_vertices=vertices, triangles=triangles)
    mesh[_CARD_MOTION] = b85encode(buffer.getvalue()).decode("ascii")


def read_card_motion(mesh):
    from base64 import b85decode
    from io import BytesIO

    if _CARD_MOTION not in mesh:
        raise ValueError("Generate Cards v2 with a motion-enabled native library first")
    with np.load(BytesIO(b85decode(mesh[_CARD_MOTION])), allow_pickle=False) as data:
        return dict(data)


def _build_cards_mesh(
    name: str,
    solved: dict[str, Any],
    created: list[tuple[Any, Any]],
) -> bpy.types.Mesh:
    vertices = np.ascontiguousarray(solved["vertices"], dtype=np.float32)
    normals = np.ascontiguousarray(solved["normals"], dtype=np.float32)
    colors = np.ascontiguousarray(solved["colors"], dtype=np.float32)
    card_ranges = solved["card_ranges"]

    use_quads = "quads" in solved and len(solved["quads"]) > 0
    mixed = np.any(card_ranges["flags"] & native_bridge.AH_CARD_V2_RANGE_LOFT_CAPS)
    face_spans = []
    if mixed:
        # The native triangle stream carries a triangulated copy of each
        # quad body followed by the root cap and the welded tip fan.
        index_parts, uv_parts, loop_sizes = [], [], []
        face = 0
        for rec in card_ranges:
            q = int(rec["first_quad_index"])
            q_count = int(rec["quad_index_count"])
            t = int(rec["first_index"]) + q_count // 4 * 6
            t_end = int(rec["first_index"] + rec["index_count"])
            index_parts.extend((solved["quads"][q // 4:(q + q_count) // 4].ravel(),
                                solved["indices"][t // 3:t_end // 3].ravel()))
            uv_parts.extend((solved["quad_index_uv"][q:q + q_count], solved["index_uv"][t:t_end]))
            n_quads, n_tris = q_count // 4, (t_end - t) // 3
            loop_sizes.extend((np.full(n_quads, 4, np.int32), np.full(n_tris, 3, np.int32)))
            face_spans.append((face, face + n_quads + n_tris))
            face += n_quads + n_tris
        loop_sizes = np.concatenate(loop_sizes)
        loop_vids = np.concatenate(index_parts, dtype=np.int32)
        loop_uv = np.concatenate(uv_parts, dtype=np.float32)
        loop_starts = np.r_[0, np.cumsum(loop_sizes[:-1], dtype=np.int32)].astype(np.int32)
    else:
        corners = 4 if use_quads else 3
        face_key, uv_key, prefix = ("quads", "quad_index_uv", "quad_") if use_quads else ("indices", "index_uv", "")
        loop_vids = np.ascontiguousarray(solved[face_key], dtype=np.int32).ravel()
        loop_uv = np.ascontiguousarray(solved[uv_key], dtype=np.float32)
        loop_starts = np.arange(0, len(loop_vids), corners, dtype=np.int32)
        for rec in card_ranges:
            first = int(rec[f"first_{prefix}index"]) // corners
            face_spans.append((first, first + int(rec[f"{prefix}index_count"]) // corners))

    v_count = len(vertices)
    face_count = len(loop_starts)

    mesh = bpy.data.meshes.new(name)
    mesh[_OWNED] = True
    created.append((bpy.data.meshes, mesh))

    mesh.vertices.add(v_count)
    mesh.vertices.foreach_set("co", vertices.ravel())

    mesh.loops.add(len(loop_vids))
    mesh.loops.foreach_set("vertex_index", loop_vids)

    mesh.polygons.add(face_count)
    mesh.polygons.foreach_set("loop_start", loop_starts)
    mesh.polygons.foreach_set("use_smooth", np.ones(face_count, dtype=bool))
    mesh.update(calc_edges=True)

    # Split sharp near-antiparallel crease edges (e.g., thin diamond bevels) so
    # Blender's custom-normal tangent fan never cancels opposite faces to zero.
    import bmesh
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        bm.normal_update()
        split_any = False
        for edge in bm.edges:
            if len(edge.link_faces) == 2:
                if edge.link_faces[0].normal.dot(edge.link_faces[1].normal) < -0.35:
                    edge.smooth = False
                    split_any = True
        for face in bm.faces:
            if face.calc_area() < 1e-9:
                for edge in face.edges:
                    if edge.smooth:
                        edge.smooth = False
                        split_any = True
        for vert in bm.verts:
            if vert.normal.length < 0.05:
                for edge in vert.link_edges:
                    if edge.smooth:
                        edge.smooth = False
                        split_any = True
        if split_any:
            bm.to_mesh(mesh)
            mesh.update()
    finally:
        bm.free()

    uv_layer = mesh.uv_layers.new(name=_UV_NAME)
    uv_layer.active = True
    uv_layer.active_render = True
    uv_layer.uv.foreach_set("vector", loop_uv.ravel())

    # Import the fitted outward normals along each tube or ribbon.
    norms_len = np.linalg.norm(normals, axis=1, keepdims=True)
    safe_normals = np.where(
        norms_len > 1e-6,
        normals / np.maximum(norms_len, 1e-6),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )
    if mixed:
        # Preserve the foil profile at the knife edges. An area-weighted
        # vertex normal across the backing and front converts these into
        # rounded highlights even on a four-sided cross-section.
        default_loop_normals = np.empty((len(mesh.loops), 3), dtype=np.float32)
        mesh.corner_normals.foreach_get("vector", default_loop_normals.ravel())
        polygon_normals = np.empty((face_count, 3), dtype=np.float32)
        mesh.polygons.foreach_get("normal", polygon_normals.ravel())
        per_loop_faces = np.repeat(polygon_normals, loop_sizes, axis=0)
        is_body = np.repeat(loop_sizes == 4, loop_sizes)
        # Ring edges 0 and 2 are already split by the antiparallel test.
        # Blend the longitudinally smooth normals toward the face, retaining
        # a readable ridge without facet lines at every cross-section.
        blade_normals = default_loop_normals.copy()
        blade_normals[is_body] = (.70 * blade_normals[is_body] + .06 * per_loop_faces[is_body] +
                                  .24 * safe_normals[loop_vids[is_body]])
        magnitudes = np.linalg.norm(blade_normals, axis=1, keepdims=True)
        blade_normals = np.where(magnitudes > 1e-6,
                                 blade_normals / np.maximum(magnitudes, 1e-6),
                                 safe_normals[loop_vids])
        mesh.normals_split_custom_set(blade_normals)
    else:
        mesh.normals_split_custom_set_from_vertices(safe_normals)
    corner_check = np.empty((len(mesh.corner_normals), 3), dtype=np.float32)
    mesh.corner_normals.foreach_get("vector", corner_check.ravel())
    zero_corners = np.abs(np.linalg.norm(corner_check, axis=1) - 1.0) > 1e-4
    if np.any(zero_corners):
        poly_normals = np.empty((face_count, 3), dtype=np.float32)
        mesh.polygons.foreach_get("normal", poly_normals.ravel())
        pnorm_len = np.linalg.norm(poly_normals, axis=1, keepdims=True)
        poly_normals = np.where(
            pnorm_len > 1e-6,
            poly_normals / np.maximum(pnorm_len, 1e-6),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        )
        loop_normals = corner_check.copy()
        bad_idx = np.flatnonzero(zero_corners)
        loop_normals[bad_idx] = poly_normals[np.searchsorted(loop_starts, bad_idx, side="right") - 1]
        mesh.normals_split_custom_set(loop_normals)

    # Point-domain linear color attribute (glTF COLOR_0 compatible).
    color_attr = mesh.color_attributes.new(name=_COLOR_ATTR, type="FLOAT_COLOR", domain="POINT")
    color_attr.data.foreach_set("color", colors.ravel())
    mesh.color_attributes.active_color = color_attr
    mesh.color_attributes.render_color_index = mesh.color_attributes.find(_COLOR_ATTR)

    # Face-domain diagnostic metadata (layer, tile, card, structural lock, tip, tube flag).
    face_layer = np.zeros(face_count, dtype=np.int32)
    face_tile = np.zeros(face_count, dtype=np.int32)
    face_card = np.full(face_count, -1, dtype=np.int32)
    face_lock = np.zeros(face_count, dtype=np.int32)
    face_tip = np.zeros(face_count, dtype=np.int32)
    face_tube = np.zeros(face_count, dtype=np.int32)
    for card_index, rec in enumerate(card_ranges):
        first, last = face_spans[card_index]
        if 0 <= first < last <= face_count:
            face_layer[first:last] = int(rec["layer_role"])
            face_tile[first:last] = int(rec["tile_index"])
            face_card[first:last] = card_index
            face_lock[first:last] = int(rec["structural_lock_id"])
            face_tip[first:last] = int(rec["tip_archetype"])
            face_tube[first:last] = int(rec["is_closed_tube"])

    layer_attr = mesh.attributes.new(name="card_layer", type="INT", domain="FACE")
    layer_attr.data.foreach_set("value", face_layer)
    tile_attr = mesh.attributes.new(name="card_tile", type="INT", domain="FACE")
    tile_attr.data.foreach_set("value", face_tile)
    lock_attr = mesh.attributes.new(name="structural_lock_id", type="INT", domain="FACE")
    lock_attr.data.foreach_set("value", face_lock)
    tip_attr = mesh.attributes.new(name="card_tip_archetype", type="INT", domain="FACE")
    tip_attr.data.foreach_set("value", face_tip)
    tube_attr = mesh.attributes.new(name="card_is_closed_tube", type="INT", domain="FACE")
    tube_attr.data.foreach_set("value", face_tube)
    if mixed:
        # A sculpted detail can share a parent guide with a different feature.
        # Keep authored blade roles on the actual faces for inspection.
        feature_attr = mesh.attributes.new(name="card_feature_role", type="INT", domain="FACE")
        feature_attr.data.foreach_set("value", card_ranges["feature_role"][face_card].astype(np.int32))

    if np.any(face_card < 0):
        raise ValueError("Card ranges do not cover all card faces")
    id_attr = mesh.attributes.new(name="card_id", type="INT", domain="FACE")
    id_attr.data.foreach_set("value", face_card)
    if np.any(card_ranges['flags'] & native_bridge.AH_CARD_V2_RANGE_SCULPTED_APEX):
        anchor_attr = mesh.attributes.new(name="card_sculpted_apex", type="BOOLEAN", domain="FACE")
        anchor_attr.data.foreach_set("value", (card_ranges['flags'][face_card] &
                                               native_bridge.AH_CARD_V2_RANGE_SCULPTED_APEX) != 0)

    if (motion := solved.get("motion_rig")) is not None:
        _store_card_motion(mesh, motion, vertices, solved["indices"])

    return mesh


def build_or_update_card_material(
    cards_obj: bpy.types.Object,
    card_config: CardConfig,
    *,
    color_image: bpy.types.Image | None = None,
    normal_image: bpy.types.Image | None = None,
    data_image: bpy.types.Image | None = None,
    created: list[tuple[Any, Any]] | None = None,
) -> bpy.types.Material:
    """Build the silky fiber material, reusing the packed atlas on shader updates."""
    is_opaque_anime = (
        str(cards_obj.get("any_hair_material_mode", "")).upper() == "OPAQUE"
        or (str(card_config.style or "").upper() == "ANIME" and not bool(card_config.external_atlas_path.strip()))
    )
    existing = cards_obj.data.materials[0] if cards_obj.data.materials else None
    reuse = existing is not None and bool(existing.get(_OWNED, False))
    if reuse:
        mat = existing
        if mat.use_nodes and mat.node_tree is not None:
            for node in mat.node_tree.nodes:
                if node.type != "TEX_IMAGE" or node.image is None:
                    continue
                if node.name == "AtlasColor" and color_image is None:
                    color_image = node.image
                elif node.name == "AtlasNormal" and normal_image is None:
                    normal_image = node.image
                elif node.name == "AtlasData" and data_image is None:
                    data_image = node.image
    else:
        mat = bpy.data.materials.new(name=_MATERIAL_NAME_ANIME if is_opaque_anime else _MATERIAL_NAME)
        mat[_OWNED] = True
        if created is not None:
            created.append((bpy.data.materials, mat))
        if cards_obj.data.materials:
            cards_obj.data.materials[0] = mat
        else:
            cards_obj.data.materials.append(mat)

    mat.use_nodes = True
    mat.use_backface_culling = False
    if hasattr(mat, "use_backface_culling_shadow"):
        mat.use_backface_culling_shadow = False
    if hasattr(mat, "use_transparent_shadow"):
        mat.use_transparent_shadow = not is_opaque_anime
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    else:
        mat.blend_method = "OPAQUE" if is_opaque_anime else "HASHED"
    if hasattr(mat, "alpha_threshold"):
        mat.alpha_threshold = float(card_config.alpha_cutoff)

    nt = mat.node_tree
    nt.nodes.clear()
    nodes = nt.nodes
    links = nt.links

    def node(node_type: str, name: str, x: float, y: float) -> bpy.types.Node:
        result = nodes.new(node_type)
        result.name = name
        result.label = name
        result.location = (x, y)
        return result

    def math_node(operation: str, name: str, x: float, y: float) -> bpy.types.Node:
        result = node("ShaderNodeMath", name, x, y)
        result.operation = operation
        return result

    if is_opaque_anime:
        out = node("ShaderNodeOutputMaterial", "Anime 3D Locks Output", 820, 220)
        bsdf = node("ShaderNodeBsdfPrincipled", "VRoid Stylized Hair BSDF", 360, 260)
        roughness = float(card_config.roughness)
        bsdf.inputs["Roughness"].default_value = min(max(roughness, 0.22), 0.72)
        bsdf.inputs["IOR"].default_value = 1.46
        bsdf.inputs["Specular IOR Level"].default_value = 0.22
        bsdf.inputs["Anisotropic"].default_value = 0.55
        bsdf.inputs["Anisotropic Rotation"].default_value = 0.25

        uv = node("ShaderNodeUVMap", "UVMap", -980, 160)
        uv.uv_map = _UV_NAME

        def atlas_anime(name: str, image: bpy.types.Image | None, y: float) -> bpy.types.Node:
            tex = node("ShaderNodeTexImage", name, -740, y)
            tex.image = image
            tex.extension = "EXTEND"
            links.new(uv.outputs["UV"], tex.inputs["Vector"])
            return tex

        tex_color = atlas_anime("AtlasColor", color_image, 420)
        base_color = tex_color.outputs["Color"]
        if card_config.color_mode in {"SOURCE_TINT", "CUSTOM_COLOR"}:
            mix = node("ShaderNodeMix", "Gradient × Source Tint", -300, 420)
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            links.new(base_color, mix.inputs["A"])
            if card_config.color_mode == "SOURCE_TINT":
                tint = node("ShaderNodeVertexColor", "COLOR_0 | Source Tint", -740, 680)
                tint.layer_name = _COLOR_ATTR
                links.new(tint.outputs["Color"], mix.inputs["B"])
            else:
                mix.inputs["B"].default_value = (*card_config.custom_color, 1.0)
            base_color = mix.outputs["Result"]
        links.new(base_color, bsdf.inputs["Base Color"])

        tangent = node("ShaderNodeTangent", "Lock Axis | UVMap", -40, 40)
        tangent.direction_type = "UV_MAP"
        tangent.uv_map = _UV_NAME
        links.new(tangent.outputs[0], bsdf.inputs["Tangent"])

        if normal_image is not None:
            tex_norm = atlas_anime("AtlasNormal", normal_image, 120)
            if card_config.normal_strength > 0.0:
                normal = node("ShaderNodeNormalMap", "Lock Ridge Normal", -320, 100)
                normal.space = "TANGENT"
                normal.uv_map = _UV_NAME
                normal.inputs["Strength"].default_value = min(float(card_config.normal_strength), 0.55)
                links.new(tex_norm.outputs["Color"], normal.inputs["Color"])
                links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])

        if data_image is not None:
            tex_data = atlas_anime("AtlasData", data_image, -180)
            tex_data.image.alpha_mode = "CHANNEL_PACKED"

        links.new(bsdf.outputs[0], out.inputs["Surface"])

        for image in (color_image, normal_image, data_image):
            if image is not None and image.packed_file is None:
                try:
                    image.pack()
                except RuntimeError:
                    pass

        mat["any_hair_shader_version"] = "v2 VRoid Opaque 3D Locks"
        mat["any_hair_atlas_planes"] = "AtlasColor|AtlasNormal|AtlasData"
        cards_obj["any_hair_material_mode"] = "OPAQUE"
        cards_obj["any_hair_alpha_mode"] = "OPAQUE"
        cards_obj["any_hair_alpha_cutoff"] = 0.0
        return mat

    out = node("ShaderNodeOutputMaterial", "Hair Cards (Beta) Output", 1350, 200)
    bsdf = node("ShaderNodeBsdfPrincipled", "Dry-Silk | Primary Reflection", 400, 440)
    roughness = float(card_config.roughness)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = 1.46
    bsdf.inputs["Specular IOR Level"].default_value = 0.11
    bsdf.inputs["Anisotropic"].default_value = 0.74
    bsdf.inputs["Anisotropic Rotation"].default_value = 0.25

    uv = node("ShaderNodeUVMap", "UVMap", -1250, 160)
    uv.uv_map = _UV_NAME

    def atlas(name: str, image: bpy.types.Image | None, y: float) -> bpy.types.Node:
        tex = node("ShaderNodeTexImage", name, -1050, y)
        tex.image = image
        tex.extension = "CLIP"
        links.new(uv.outputs["UV"], tex.inputs["Vector"])
        return tex

    tex_color = atlas("AtlasColor", color_image, 460)
    base_color = tex_color.outputs["Color"]
    if card_config.color_mode in {"SOURCE_TINT", "CUSTOM_COLOR"}:
        mix = node("ShaderNodeMix", "Atlas × Linear Tint", -560, 460)
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        links.new(base_color, mix.inputs["A"])
        if card_config.color_mode == "SOURCE_TINT":
            tint = node("ShaderNodeVertexColor", "COLOR_0 | Source Tint", -1050, 740)
            tint.layer_name = _COLOR_ATTR
            links.new(tint.outputs["Color"], mix.inputs["B"])
        else:
            mix.inputs["B"].default_value = (*card_config.custom_color, 1.0)
        base_color = mix.outputs["Result"]
    links.new(base_color, bsdf.inputs["Base Color"])

    glint = node("ShaderNodeBsdfAnisotropic", "Dry-Silk | Secondary Reflection", 390, -80)
    glint.inputs["Roughness"].default_value = max(roughness - 0.07, 0.24)
    glint.inputs["Anisotropy"].default_value = 0.78
    glint.inputs["Rotation"].default_value = 0.28
    warm = node("ShaderNodeMixRGB", "Warm Fiber Scatter", -100, 330)
    warm.blend_type = "MULTIPLY"
    warm.inputs[0].default_value = 1.0
    warm.inputs[2].default_value = (1.0, 0.961, 0.912, 1.0)
    links.new(base_color, warm.inputs[1])
    links.new(warm.outputs[0], glint.inputs["Color"])
    scatter = node("ShaderNodeBsdfTranslucent", "Thin Fiber Transmission", 400, -410)
    links.new(warm.outputs[0], scatter.inputs["Color"])

    def blend(name: str, factor: float, a: bpy.types.Node, b: bpy.types.Node,
              x: float, y: float) -> bpy.types.Node:
        mix = node("ShaderNodeMixShader", name, x, y)
        mix.inputs[0].default_value = factor
        links.new(a.outputs[0], mix.inputs[1])
        links.new(b.outputs[0], mix.inputs[2])
        return mix

    reflections = blend("Dry-Silk Reflection Lobes", 0.045, bsdf, glint, 690, 390)
    fiber = blend("Warm Backscatter", 0.115, reflections, scatter, 910, 310)
    if data_image is not None:
        # Keep the inside of the hairstyle in shade, even with the weaker
        # self-shadows used to light the exterior fibers.
        face = node("ShaderNodeNewGeometry", "Surface Facing", 400, -670)
        shade = node("ShaderNodeMixRGB", "Darker Fiber Underside", -110, 560)
        shade.blend_type = "MULTIPLY"
        shade.inputs[2].default_value = (0.72, 0.73, 0.76, 1.0)
        links.new(face.outputs["Backfacing"], shade.inputs[0])
        links.new(base_color, shade.inputs[1])
        links.new(shade.outputs[0], bsdf.inputs["Base Color"])
        links.new(shade.outputs[0], warm.inputs[1])
        lift = node("ShaderNodeEmission", "Fiber Shadow Lift", 670, -95)
        lift.inputs["Strength"].default_value = 0.16
        links.new(shade.outputs[0], lift.inputs["Color"])
        lifted = node("ShaderNodeAddShader", "Dry-Silk + Shadow Lift", 1030, 320)
        links.new(fiber.outputs[0], lifted.inputs[0])
        links.new(lift.outputs[0], lifted.inputs[1])
        fiber = lifted

    tangent = node("ShaderNodeTangent", "Fiber Axis | UVMap", -100, 50)
    tangent.direction_type = "UV_MAP"
    tangent.uv_map = _UV_NAME
    links.new(tangent.outputs[0], bsdf.inputs["Tangent"])
    links.new(tangent.outputs[0], glint.inputs["Tangent"])

    if normal_image is not None:
        tex_norm = atlas("AtlasNormal", normal_image, 150)
        if card_config.normal_strength > 0.0:
            normal = node("ShaderNodeNormalMap", "Fiber Cross-Section + Signed Flow", -590, 100)
            normal.space = "TANGENT"
            normal.uv_map = _UV_NAME
            normal.inputs["Strength"].default_value = float(card_config.normal_strength)
            links.new(tex_norm.outputs["Color"], normal.inputs["Color"])
            links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
            links.new(normal.outputs["Normal"], glint.inputs["Normal"])

    if data_image is not None:
        tex_data = atlas("AtlasData", data_image, -160)
        tex_data.image.alpha_mode = "CHANNEL_PACKED"
        data_sep = node("ShaderNodeSeparateColor", "AtlasData | ID / V / Depth", -790, -170)
        links.new(tex_data.outputs["Color"], data_sep.inputs["Color"])

        def remap(input_socket: bpy.types.NodeSocket, name: str, scale: float, offset: float,
                  y: float) -> bpy.types.NodeSocket:
            n = math_node("MULTIPLY_ADD", name, -380, y)
            n.inputs[1].default_value = scale
            n.inputs[2].default_value = offset
            links.new(input_socket, n.inputs[0])
            return n.outputs[0]

        links.new(remap(data_sep.outputs["Red"], "Individual Fiber Rotation", 0.105, 0.1975, -180),
                  bsdf.inputs["Anisotropic Rotation"])
        links.new(remap(data_sep.outputs["Red"], "Secondary Fiber Rotation", 0.13, 0.215, -355),
                  glint.inputs["Rotation"])
        links.new(remap(data_sep.outputs["Blue"], "Depth-Dependent Roughness", -0.13, roughness + 0.09, -530),
                  bsdf.inputs["Roughness"])
        links.new(remap(tex_data.outputs["Alpha"], "Micro-Occlusion of Specular", 0.092, 0.026, -705),
                  bsdf.inputs["Specular IOR Level"])
        links.new(remap(data_sep.outputs["Blue"], "Secondary Reflection by Depth", 0.031, 0.012, -880),
                  reflections.inputs[0])

    coverage = tex_color.outputs["Alpha"]
    cutoff = float(card_config.alpha_cutoff)
    if card_config.alpha_mode == "MASK":
        if data_image is None:
            # Existing external cutout atlases can rely on an exact threshold.
            cut = math_node("GREATER_THAN", "External Atlas Cutoff", 660, -230)
            cut.inputs[1].default_value = cutoff
            links.new(coverage, cut.inputs[0])
            coverage = cut.outputs[0]
        else:
            # Center a soft coverage transition on the MASK threshold in Blender.
            # The export path below writes the standard hard glTF cutoff and raw RGBA.
            feather = node("ShaderNodeMapRange", "Feathered Mask Coverage", 650, -225)
            feather.interpolation_type = "SMOOTHERSTEP"
            feather.clamp = True
            feather.inputs["From Min"].default_value = max(0.0, cutoff - 0.29)
            feather.inputs["From Max"].default_value = min(1.0, cutoff + 0.19)
            links.new(coverage, feather.inputs["Value"])
            coverage = feather.outputs["Result"]
    transparent = node("ShaderNodeBsdfTransparent", "Between Fibers", 915, 15)
    silhouette = blend("Strand Coverage", 1.0, transparent, fiber, 1120, 230)
    links.new(coverage, silhouette.inputs[0])
    surface = silhouette.outputs[0]
    if data_image is not None:
        # Keep camera coverage intact while attenuating self-shadowing in both
        # render engines. External atlases keep their existing shadow behavior.
        light_path = node("ShaderNodeLightPath", "Card Shadow Rays", 905, -310)
        soften = math_node("MULTIPLY", "Fiber Shadow Transmission", 1110, -240)
        soften.inputs[1].default_value = 0.60
        links.new(light_path.outputs["Is Shadow Ray"], soften.inputs[0])
        shadows = blend("Partial Fiber Shadows", 0.0, silhouette, transparent, 1320, 230)
        links.new(soften.outputs[0], shadows.inputs[0])
        surface = shadows.outputs[0]
        out.location.x = 1530
    links.new(surface, out.inputs["Surface"])

    for image in (color_image, normal_image, data_image):
        if image is not None and image.packed_file is None:
            try:
                image.pack()
            except RuntimeError:
                pass

    mat["any_hair_shader_version"] = "v2 MetaHuman Layered Cards"
    mat["any_hair_atlas_planes"] = "AtlasColor|AtlasNormal|AtlasData"
    cards_obj["any_hair_material_mode"] = "ALPHA"
    cards_obj["any_hair_alpha_mode"] = card_config.alpha_mode
    cards_obj["any_hair_alpha_cutoff"] = float(card_config.alpha_cutoff)
    return mat


def run_cards_pipeline(
    context: bpy.types.Context,
    source_obj: bpy.types.Object,
    head_obj: bpy.types.Object | None,
    groom_config: GroomConfig,
    card_config: CardConfig,
    progress_cb: Callable[[float], None] | None = None,
) -> CardResult:
    if progress_cb:
        progress_cb(5)

    use_external = bool(card_config.external_atlas_path.strip())
    atlas_size = int(card_config.atlas_resolution)
    style = str(card_config.style or "REALISTIC").upper()
    is_anime = style == "ANIME"

    budget = max(
        native_bridge.AH_CARDS_V2_MIN_TRIANGLES,
        min(native_bridge.AH_CARDS_V2_MAX_TRIANGLES, int(card_config.triangle_budget)),
    )
    if is_anime:
        style_mode = native_bridge.AH_CARD_STYLE_ANIME_VROID_TUBE
        material_mode = (
            native_bridge.AH_CARD_MATERIAL_ALPHA_ATLAS
            if use_external
            else native_bridge.AH_CARD_MATERIAL_OPAQUE_GRADIENT
        )
        atlas_w = min(atlas_size, 1024) if not use_external else atlas_size
        atlas_h = min(max(atlas_size, 1024), 2048) if not use_external else atlas_size
        if atlas_size <= 512 and not use_external:
            atlas_w, atlas_h = 512, 1024
        tile_count = 1
    else:
        style_mode = native_bridge.AH_CARD_STYLE_REALISTIC_MH_STRIP
        material_mode = native_bridge.AH_CARD_MATERIAL_ALPHA_ATLAS
        atlas_w = atlas_size
        atlas_h = atlas_size
        tile_count = 20 if atlas_size >= 4096 else 16

    if progress_cb:
        progress_cb(20)

    solved = native_bridge.solve_cards_v2_blender(
        context,
        source_obj,
        head_obj,
        groom_config,
        style_mode=style_mode,
        material_mode=material_mode,
        seed=int(card_config.seed),
        triangle_budget=budget,
        atlas_width=atlas_w,
        atlas_height=atlas_h,
        tile_count=tile_count,
        flags=native_bridge.AH_CARD_V2_SKIP_ATLAS if use_external else 0,
    )

    if progress_cb:
        progress_cb(75)

    previous = [
        o
        for o in context.scene.objects
        if o.get(_CARDS_SOURCE) == source_obj and o.get(_CARDS) and o.get(_OWNED)
    ]

    created: list[tuple[Any, Any]] = []
    cards_obj: bpy.types.Object | None = None
    try:
        collection = _collection(context.scene, card_config.collection_name, created)
        mesh = _build_cards_mesh(_CARDS_NAME, solved, created)
        cards_obj = bpy.data.objects.new(_CARDS_NAME, mesh)
        cards_obj[_OWNED] = True
        cards_obj[_CARDS] = True
        cards_obj[_CARDS_SOURCE] = source_obj

        ranges = solved["card_ranges"]
        layer_counts = tuple(int(np.sum(ranges["layer_role"] == i)) for i in range(4))
        cards_obj["any_hair_card_count"] = int(len(ranges))
        cards_obj["any_hair_triangle_count"] = int(len(solved["indices"]))
        cards_obj["any_hair_layer_counts"] = list(layer_counts)
        cards_obj["any_hair_card_style"] = style
        cards_obj["any_hair_card_profile"] = card_config.profile
        cards_obj["any_hair_material_mode"] = (
            "OPAQUE" if material_mode == native_bridge.AH_CARD_MATERIAL_OPAQUE_GRADIENT else "ALPHA"
        )
        cards_obj["any_hair_geometry_solver"] = str(solved["metadata"].get("solver", ""))
        cards_obj["any_hair_source_triangle_count"] = int(solved["metadata"]["source_triangle_count"])
        cards_obj["any_hair_native_curve_count"] = int(solved["metadata"]["native_curve_count"])
        cards_obj["any_hair_structural_lock_count"] = int(solved["metadata"]["structural_lock_count"])
        cards_obj["any_hair_closed_tube_count"] = int(np.sum(ranges["is_closed_tube"] != 0))
        cards_obj["any_hair_stage02_ms"] = float(solved["metadata"]["stage02_ms"])
        cards_obj["any_hair_backend_ms"] = float(solved["metadata"]["backend_ms"])
        cards_obj["any_hair_atlas_ms"] = float(solved["metadata"]["atlas_ms"])

        color_img: bpy.types.Image | None = None
        normal_img: bpy.types.Image | None = None
        data_img: bpy.types.Image | None = None
        if use_external:
            color_img = _load_external_atlas(card_config.external_atlas_path, created)
            out_atlas_size = (int(color_img.size[0]), int(color_img.size[1]))
        else:
            planes = solved["atlas_planes"]
            p_color = planes[native_bridge.AH_CARD_V2_ALBEDO_ALPHA_SRGB]
            p_norm = planes[native_bridge.AH_CARD_V2_NORMAL_FLOW_LINEAR]
            p_data = planes[native_bridge.AH_CARD_V2_ATTR_ID_DEPTH_LINEAR]
            color_img = _image_from_rgba8(
                "AnyHair | Card Atlas Color", p_color["pixels"], colorspace="sRGB", created=created
            )
            normal_img = _image_from_rgba8(
                "AnyHair | Card Atlas Normal", p_norm["pixels"], colorspace="Non-Color", created=created
            )
            data_img = _image_from_rgba8(
                "AnyHair | Card Atlas Data", p_data["pixels"], colorspace="Non-Color", created=created
            )
            out_atlas_size = (int(p_color["width"]), int(p_color["height"]))

        build_or_update_card_material(
            cards_obj,
            card_config,
            color_image=color_img,
            normal_image=normal_img,
            data_image=data_img,
            created=created,
        )
        collection.objects.link(cards_obj)
    except BaseException:
        if cards_obj is not None:
            bpy.data.objects.remove(cards_obj, do_unlink=True)
        for registry, block in reversed(created):
            if registry == bpy.data.collections:
                bpy.data.collections.remove(block)
            elif block.users == 0:
                registry.remove(block)
        raise

    if progress_cb:
        progress_cb(95)
    _remove_generated_cards(previous)
    cards_obj.name = _CARDS_NAME

    if head_obj is not None:
        head_obj.hide_render = True
    source_obj.hide_render = True
    source_obj.hide_set(True)

    for obj in bpy.data.objects:
        obj.select_set(False)
    cards_obj.select_set(True)
    context.view_layer.objects.active = cards_obj

    if progress_cb:
        progress_cb(100)

    stats = {
        "card_count": int(len(ranges)),
        "vertex_count": int(len(solved["vertices"])),
        "triangle_count": int(len(solved["indices"])),
        "layer_counts": layer_counts,
        "metadata": solved["metadata"],
    }
    return CardResult(
        object_name=cards_obj.name,
        collection_name=collection.name,
        card_count=stats["card_count"],
        vertex_count=stats["vertex_count"],
        triangle_count=stats["triangle_count"],
        layer_counts=layer_counts,
        atlas_size=out_atlas_size,
        uses_external_atlas=use_external,
        stats=stats,
    )


def export_hair_cards_gltf(
    filepath: str | Path,
    cards_obj: bpy.types.Object,
    *,
    context: bpy.types.Context | None = None,
) -> Path:
    if not is_hair_cards(cards_obj):
        raise ValueError("Selected object is not an AnyHair Cards mesh")
    ctx = context or bpy.context
    out_path = Path(bpy.path.abspath(str(filepath))).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_format = "GLTF_SEPARATE" if out_path.suffix.lower() == ".gltf" else "GLB"

    prev_active = ctx.view_layer.objects.active
    prev_selected = [o for o in ctx.selected_objects]
    prev_hidden = cards_obj.hide_get()
    material = cards_obj.data.materials[0] if cards_obj.data.materials else None
    node_tree = material.node_tree if material is not None and material.use_nodes else None
    bsdf = next((node for node in node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None) if node_tree else None
    output = node_tree.get_output_node("ALL") if node_tree is not None else None
    restore_links: list[tuple[bpy.types.NodeSocket, list[bpy.types.NodeSocket]]] = []
    temporary_nodes: list[bpy.types.Node] = []

    def replace_input(socket: bpy.types.NodeSocket, source: bpy.types.NodeSocket | None = None) -> None:
        restore_links.append((socket, [link.from_socket for link in socket.links]))
        for link in list(socket.links):
            node_tree.links.remove(link)
        if source is not None:
            node_tree.links.new(source, socket)

    try:
        if bsdf is not None and output is not None:
            # The runtime transmission and second lobe cannot be represented by glTF's
            # metallic/roughness model. Export a single Principled node with the same tint,
            # normal and UVs, then restore the live graph even if export raises.
            replace_input(output.inputs["Surface"], bsdf.outputs[0])
            preview_shade = node_tree.nodes.get("Darker Fiber Underside")
            if preview_shade is not None and preview_shade.inputs[1].is_linked:
                replace_input(bsdf.inputs["Base Color"], preview_shade.inputs[1].links[0].from_socket)
            for name in ("Roughness", "Specular IOR Level", "Anisotropic Rotation", "Sheen Tint"):
                replace_input(bsdf.inputs[name])
            if str(cards_obj.get("any_hair_material_mode", "")).upper() != "OPAQUE":
                # With one Base Color texture input, the exporter copies its full packed
                # RGBA image. A texture-free alpha expression selects MASK/BLEND without
                # asking the exporter to gather a second sampler for that same image.
                texcoord = node_tree.nodes.new("ShaderNodeTexCoord")
                temporary_nodes.append(texcoord)
                separate = node_tree.nodes.new("ShaderNodeSeparateXYZ")
                temporary_nodes.append(separate)
                node_tree.links.new(texcoord.outputs["Generated"], separate.inputs["Vector"])
                alpha = separate.outputs["X"]
                if cards_obj.get("any_hair_alpha_mode", "MASK") == "MASK":
                    clip = node_tree.nodes.new("ShaderNodeMath")
                    temporary_nodes.append(clip)
                    clip.operation = "GREATER_THAN"
                    clip.inputs[1].default_value = float(cards_obj.get("any_hair_alpha_cutoff", 0.5))
                    node_tree.links.new(alpha, clip.inputs[0])
                    alpha = clip.outputs[0]
                replace_input(bsdf.inputs["Alpha"], alpha)

        cards_obj.hide_set(False)
        for obj in ctx.view_layer.objects:
            obj.select_set(False)
        cards_obj.select_set(True)
        ctx.view_layer.objects.active = cards_obj
        bpy.ops.export_scene.gltf(
            filepath=str(out_path),
            export_format=export_format,
            use_selection=True,
            export_texcoords=True,
            export_normals=True,
            export_tangents=True,
            export_materials="EXPORT",
            export_vertex_color="MATERIAL",
            export_yup=True,
        )
    finally:
        for socket, sources in reversed(restore_links):
            for link in list(socket.links):
                node_tree.links.remove(link)
            for source in sources:
                node_tree.links.new(source, socket)
        for node in reversed(temporary_nodes):
            node_tree.nodes.remove(node)
        cards_obj.hide_set(prev_hidden)
        for obj in ctx.view_layer.objects:
            obj.select_set(False)
        for obj in prev_selected:
            if obj.name in ctx.view_layer.objects:
                obj.select_set(True)
        if prev_active is None or prev_active.name in ctx.view_layer.objects:
            ctx.view_layer.objects.active = prev_active

    if not out_path.is_file():
        raise RuntimeError(f"glTF export did not produce {out_path}")
    return out_path
