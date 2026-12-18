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
_MATERIAL_NAME = "AnyHair | Hair Cards"
_UV_NAME = "UVMap"
_COLOR_ATTR = "source_color"

CARD_PROFILE_FLAGS = {
    "ARCH": native_bridge.AH_CARD_ARCH,
    "VFOLD": native_bridge.AH_CARD_VFOLD,
    "FLAT": native_bridge.AH_CARD_FLAT,
}


@dataclass
class CardConfig:
    style: str = "REALISTIC"
    triangle_budget: int = native_bridge.AH_CARD_DEFAULT_TRIANGLE_BUDGET
    profile: str = "ARCH"
    include_undercoat_cap: bool = True
    atlas_resolution: int = native_bridge.AH_CARD_DEFAULT_ATLAS_SIZE
    external_atlas_path: str = ""
    alpha_mode: str = "MASK"  # MASK | DITHERED
    alpha_cutoff: float = 0.42
    color_mode: str = "SOURCE_TINT"  # SOURCE_TINT | ATLAS_ONLY | CUSTOM_COLOR
    custom_color: tuple[float, float, float] = (0.18, 0.12, 0.09)
    roughness: float = 0.38
    normal_strength: float = 0.65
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


def _build_cards_mesh(
    name: str,
    solved: dict[str, Any],
    created: list[tuple[Any, Any]],
) -> bpy.types.Mesh:
    vertices = np.ascontiguousarray(solved["vertices"], dtype=np.float32)
    normals = np.ascontiguousarray(solved["normals"], dtype=np.float32)
    uvs = np.ascontiguousarray(solved["uvs"], dtype=np.float32)
    colors = np.ascontiguousarray(solved["colors"], dtype=np.float32)
    indices = np.ascontiguousarray(solved["indices"], dtype=np.int32)
    card_ranges = solved["card_ranges"]

    v_count = len(vertices)
    tri_count = len(indices)

    mesh = bpy.data.meshes.new(name)
    mesh[_OWNED] = True
    created.append((bpy.data.meshes, mesh))

    mesh.vertices.add(v_count)
    mesh.vertices.foreach_set("co", vertices.ravel())

    loop_vids = indices.ravel()
    mesh.loops.add(3 * tri_count)
    mesh.loops.foreach_set("vertex_index", loop_vids)

    mesh.polygons.add(tri_count)
    mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * tri_count, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(tri_count, dtype=bool))
    mesh.update(calc_edges=True)

    uv_layer = mesh.uv_layers.new(name=_UV_NAME)
    uv_layer.active = True
    uv_layer.active_render = True
    uv_layer.uv.foreach_set("vector", uvs[loop_vids].ravel())

    # Apply unit custom split normals from the native solver so card seams shade smoothly.
    norms_len = np.linalg.norm(normals, axis=1, keepdims=True)
    safe_normals = np.where(norms_len > 1e-6, normals / np.maximum(norms_len, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    mesh.normals_split_custom_set_from_vertices(safe_normals)

    # Point-domain linear color attribute (glTF COLOR_0 compatible).
    color_attr = mesh.color_attributes.new(name=_COLOR_ATTR, type="FLOAT_COLOR", domain="POINT")
    color_attr.data.foreach_set("color", colors.ravel())
    mesh.color_attributes.active_color = color_attr
    mesh.color_attributes.render_color_index = mesh.color_attributes.find(_COLOR_ATTR)

    # Face-domain diagnostic metadata (layer & atlas tile index).
    face_layer = np.zeros(tri_count, dtype=np.int32)
    face_tile = np.zeros(tri_count, dtype=np.int32)
    for rec in card_ranges:
        t0 = int(rec["first_index"]) // 3
        t1 = t0 + int(rec["index_count"]) // 3
        if 0 <= t0 < t1 <= tri_count:
            face_layer[t0:t1] = int(rec["layer"])
            face_tile[t0:t1] = int(rec["tile_id"])
    layer_attr = mesh.attributes.new(name="card_layer", type="INT", domain="FACE")
    layer_attr.data.foreach_set("value", face_layer)
    tile_attr = mesh.attributes.new(name="card_tile", type="INT", domain="FACE")
    tile_attr.data.foreach_set("value", face_tile)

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
    existing = cards_obj.data.materials[0] if cards_obj.data.materials else None
    reuse = existing is not None and bool(existing.get(_OWNED, False))
    if reuse:
        mat = existing
        # Recover previously bound atlas images if updating shader parameters in-place.
        if mat.use_nodes and mat.node_tree is not None:
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image is not None:
                    if node.name == "AtlasColor" and color_image is None:
                        color_image = node.image
                    elif node.name == "AtlasNormal" and normal_image is None:
                        normal_image = node.image
                    elif node.name == "AtlasData" and data_image is None:
                        data_image = node.image
    else:
        mat = bpy.data.materials.new(name=_MATERIAL_NAME)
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
        mat.use_transparent_shadow = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = "CLIP" if card_config.alpha_mode == "MASK" else "HASHED"
        except (TypeError, ValueError):
            pass
    if hasattr(mat, "alpha_threshold"):
        mat.alpha_threshold = float(card_config.alpha_cutoff)

    nt = mat.node_tree
    nt.nodes.clear()
    nodes = nt.nodes
    links = nt.links

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (760, 120)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (440, 120)
    bsdf.inputs["Roughness"].default_value = float(card_config.roughness)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.45
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.14
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.28
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    uv_node = nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = _UV_NAME
    uv_node.location = (-780, 120)

    tex_color = nodes.new("ShaderNodeTexImage")
    tex_color.name = "AtlasColor"
    tex_color.label = "Card Atlas Color + Alpha"
    tex_color.extension = "CLIP"
    tex_color.location = (-460, 260)
    if color_image is not None:
        tex_color.image = color_image
    links.new(uv_node.outputs["UV"], tex_color.inputs["Vector"])

    # Base color wiring (glTF 2.0 compatible: TexImage * COLOR_0 via Mix MULTIPLY).
    if card_config.color_mode == "SOURCE_TINT":
        vcol = nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = _COLOR_ATTR
        vcol.location = (-460, 480)
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.clamp_result = True
        mix.inputs["Factor"].default_value = 1.0
        mix.location = (-100, 320)
        links.new(tex_color.outputs["Color"], mix.inputs["A"])
        links.new(vcol.outputs["Color"], mix.inputs["B"])
        base_out = mix.outputs["Result"]
    elif card_config.color_mode == "CUSTOM_COLOR":
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.clamp_result = True
        mix.inputs["Factor"].default_value = 1.0
        mix.inputs["B"].default_value = (*card_config.custom_color, 1.0)
        mix.location = (-100, 320)
        links.new(tex_color.outputs["Color"], mix.inputs["A"])
        base_out = mix.outputs["Result"]
    else:
        base_out = tex_color.outputs["Color"]

    # Optional subtle AO modulation from built-in data atlas (channel A = AO).
    if data_image is not None:
        tex_data = nodes.new("ShaderNodeTexImage")
        tex_data.name = "AtlasData"
        tex_data.label = "Card Atlas Data (ID/Root/Depth/AO)"
        tex_data.extension = "CLIP"
        tex_data.location = (-460, -280)
        tex_data.image = data_image
        links.new(uv_node.outputs["UV"], tex_data.inputs["Vector"])
        ao_mix = nodes.new("ShaderNodeMix")
        ao_mix.data_type = "RGBA"
        ao_mix.blend_type = "MULTIPLY"
        ao_mix.clamp_result = True
        ao_mix.inputs["Factor"].default_value = 0.25
        ao_mix.location = (160, 280)
        links.new(base_out, ao_mix.inputs["A"])
        links.new(tex_data.outputs["Alpha"], ao_mix.inputs["B"])
        links.new(ao_mix.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        links.new(base_out, bsdf.inputs["Base Color"])

    # Alpha handling: Math(GREATER_THAN) gives deterministic MASK cutout in Cycles, EEVEE & glTF 2.0.
    if card_config.alpha_mode == "MASK":
        cut = nodes.new("ShaderNodeMath")
        cut.operation = "GREATER_THAN"
        cut.location = (120, 40)
        cut.inputs[1].default_value = float(card_config.alpha_cutoff)
        links.new(tex_color.outputs["Alpha"], cut.inputs[0])
        links.new(cut.outputs["Value"], bsdf.inputs["Alpha"])
    else:
        links.new(tex_color.outputs["Alpha"], bsdf.inputs["Alpha"])

    # Tangent-space normal map when available.
    if normal_image is not None and card_config.normal_strength > 0.0:
        tex_norm = nodes.new("ShaderNodeTexImage")
        tex_norm.name = "AtlasNormal"
        tex_norm.label = "Card Atlas Tangent Normal"
        tex_norm.extension = "CLIP"
        tex_norm.location = (-460, -20)
        tex_norm.image = normal_image
        links.new(uv_node.outputs["UV"], tex_norm.inputs["Vector"])

        nmap = nodes.new("ShaderNodeNormalMap")
        nmap.space = "TANGENT"
        nmap.uv_map = _UV_NAME
        nmap.inputs["Strength"].default_value = float(card_config.normal_strength)
        nmap.location = (120, -140)
        links.new(tex_norm.outputs["Color"], nmap.inputs["Color"])
        links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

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
    depsgraph = context.evaluated_depsgraph_get()
    source_snap = native_bridge.MeshSnapshot(depsgraph, source_obj)
    head_snap = (
        native_bridge.MeshSnapshot(depsgraph, head_obj, geometry_only=True)
        if head_obj is not None
        else None
    )
    solve_cfg = _build_solve_config(context, groom_config, head_snap)

    use_external = bool(card_config.external_atlas_path.strip())
    flags = CARD_PROFILE_FLAGS.get(card_config.profile, native_bridge.AH_CARD_ARCH)
    if use_external:
        flags |= native_bridge.AH_CARD_SKIP_BUILTIN_ATLAS
    if card_config.include_undercoat_cap:
        flags |= native_bridge.AH_CARD_INCLUDE_UNDERCOAT_CAP

    atlas_size = int(card_config.atlas_resolution)
    c_card_cfg = native_bridge.make_card_config(
        seed=int(card_config.seed),
        triangle_budget=int(card_config.triangle_budget),
        atlas_width=atlas_size,
        atlas_height=atlas_size,
        flags=flags,
    )

    if progress_cb:
        progress_cb(20)
    solved = native_bridge.solve_cards(source_snap, solve_cfg, c_card_cfg)
    del source_snap, head_snap, solve_cfg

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
        layer_counts = tuple(int(np.sum(ranges["layer"] == i)) for i in range(4))
        cards_obj["any_hair_card_count"] = int(len(ranges))
        cards_obj["any_hair_triangle_count"] = int(len(solved["indices"]))
        cards_obj["any_hair_layer_counts"] = list(layer_counts)
        cards_obj["any_hair_card_profile"] = card_config.profile

        color_img: bpy.types.Image | None = None
        normal_img: bpy.types.Image | None = None
        data_img: bpy.types.Image | None = None
        if use_external:
            color_img = _load_external_atlas(card_config.external_atlas_path, created)
            out_atlas_size = (int(color_img.size[0]), int(color_img.size[1]))
        else:
            planes = solved["atlas_planes"]
            p_color = planes[native_bridge.AH_CARD_RGBA8_BASE_ALPHA_SRGB]
            p_norm = planes[native_bridge.AH_CARD_RGBA8_TANGENT_NORMAL_LINEAR]
            p_data = planes[native_bridge.AH_CARD_RGBA8_DATA_ID_ROOT_DEPTH_AO_LINEAR]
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
    try:
        cards_obj.hide_set(False)
        for obj in ctx.scene.objects:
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
        cards_obj.hide_set(prev_hidden)
        for obj in ctx.scene.objects:
            obj.select_set(False)
        for obj in prev_selected:
            if obj.name in bpy.data.objects:
                obj.select_set(True)
        if prev_active is not None and prev_active.name in bpy.data.objects:
            ctx.view_layer.objects.active = prev_active

    if not out_path.is_file():
        raise RuntimeError(f"glTF export did not produce {out_path}")
    return out_path
