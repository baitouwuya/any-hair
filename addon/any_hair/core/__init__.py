from __future__ import annotations

from typing import Callable

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import bpy

from .types import GroomConfig, GroomResult


def generate_volumetric_groom(
    context: bpy.types.Context,
    source_obj: bpy.types.Object,
    head_obj: bpy.types.Object | None,
    config: GroomConfig,
    progress_cb: Callable[[float], None] | None = None,
    *,
    scalp_obj: bpy.types.Object | None = None,
    scalp_vertex_group: str | None = None,
    scalp_flip_normals: bool = False,
    facial_base_obj: bpy.types.Object | None = None,
    facial_collider_obj: bpy.types.Object | None = None,
) -> GroomResult:
    from .groom_setup import run_groom_pipeline

    return run_groom_pipeline(
        context=context,
        source_obj=source_obj,
        head_obj=head_obj,
        config=config,
        progress_cb=progress_cb,
        scalp_obj=scalp_obj,
        scalp_vertex_group=scalp_vertex_group,
        scalp_flip_normals=scalp_flip_normals,
        facial_base_obj=facial_base_obj,
        facial_collider_obj=facial_collider_obj,
    )


def apply_hair_shader(groom_obj: bpy.types.Object, config: GroomConfig) -> bpy.types.Material | None:
    from .groom_setup import build_or_update_hair_material

    return build_or_update_hair_material(groom_obj, config)


def bind_scalp_to_head(scalp_obj: bpy.types.Object, head_obj: bpy.types.Object, offset_mm: float = 0.5) -> None:
    from .groom_setup import attach_scalp_shrinkwrap

    attach_scalp_shrinkwrap(scalp_obj, head_obj, offset_mm=offset_mm)


def create_preview_studio(context: bpy.types.Context, target_obj: bpy.types.Object) -> str:
    from .groom_setup import setup_studio_lighting

    return setup_studio_lighting(context, target_obj)


def setup_xpbd_hair_dynamics(groom_obj: bpy.types.Object, **kwargs):
    from .xpbd_conformal_adapter import attach_xpbd_hair_dynamics

    return attach_xpbd_hair_dynamics(groom_obj, **kwargs)


def find_finish_modifier(groom_obj: bpy.types.Object | None):
    from .groom_setup import find_finish_modifier as _find

    return _find(groom_obj)


def get_finish_modifier_input(groom_or_mod, name: str):
    from .groom_setup import get_finish_modifier_input as _get

    return _get(groom_or_mod, name)


def set_finish_modifier_input(groom_or_mod, name: str, value, *, context=None):
    from .groom_setup import set_finish_modifier_input as _set

    return _set(groom_or_mod, name, value, context=context)


def export_xgen_groom(context, groom_obj, filepath, **kwargs):
    from .xgen_export import export_xgen_groom as _export

    return _export(context, groom_obj, filepath, **kwargs)


def generate_hair_cards(
    context: bpy.types.Context,
    source_obj: bpy.types.Object,
    head_obj: bpy.types.Object | None,
    groom_config: GroomConfig,
    card_config,
    progress_cb: Callable[[float], None] | None = None,
    *,
    scalp_obj: bpy.types.Object | None = None,
    scalp_vertex_group: str | None = None,
    scalp_flip_normals: bool = False,
):
    from .card_setup import run_cards_pipeline

    return run_cards_pipeline(
        context=context,
        source_obj=source_obj,
        head_obj=head_obj,
        groom_config=groom_config,
        card_config=card_config,
        scalp_obj=scalp_obj,
        scalp_vertex_group=scalp_vertex_group,
        scalp_flip_normals=scalp_flip_normals,
        progress_cb=progress_cb,
    )


def apply_card_shader(cards_obj: bpy.types.Object, card_config):
    from .card_setup import build_or_update_card_material

    return build_or_update_card_material(cards_obj, card_config)


def export_cards_gltf(filepath, cards_obj: bpy.types.Object, context: bpy.types.Context | None = None):
    from .card_setup import export_hair_cards_gltf

    return export_hair_cards_gltf(filepath, cards_obj, context=context)


def fit_prefab_scalp_to_hair(hair_obj, head_obj=None, preset="AUTO", **kwargs):
    from .prefab_scalp import fit_prefab_scalp_to_hair as fit

    return fit(hair_obj, head_obj, preset, **kwargs)


__all__ = [
    "GroomConfig",
    "GroomResult",
    "generate_volumetric_groom",
    "fit_prefab_scalp_to_hair",
    "generate_hair_cards",
    "apply_hair_shader",
    "apply_card_shader",
    "export_cards_gltf",
    "export_xgen_groom",
    "bind_scalp_to_head",
    "create_preview_studio",
    "setup_xpbd_hair_dynamics",
    "find_finish_modifier",
    "get_finish_modifier_input",
    "set_finish_modifier_input",
]
