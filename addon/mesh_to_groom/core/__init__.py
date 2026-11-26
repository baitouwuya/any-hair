from __future__ import annotations

from typing import Callable

import bpy

from .types import GroomConfig, GroomResult


def generate_volumetric_groom(
    context: bpy.types.Context,
    source_obj: bpy.types.Object,
    head_obj: bpy.types.Object | None,
    config: GroomConfig,
    progress_cb: Callable[[float], None] | None = None,
) -> GroomResult:
    from .groom_setup import run_groom_pipeline

    return run_groom_pipeline(
        context=context,
        source_obj=source_obj,
        head_obj=head_obj,
        config=config,
        progress_cb=progress_cb,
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


def preview_hair_flow(
    context: bpy.types.Context,
    source_obj: bpy.types.Object,
    config: GroomConfig,
):
    from .groom_setup import preview_certified_hair_flow

    return preview_certified_hair_flow(context=context, source_obj=source_obj, config=config)


__all__ = [
    "GroomConfig",
    "GroomResult",
    "generate_volumetric_groom",
    "apply_hair_shader",
    "bind_scalp_to_head",
    "create_preview_studio",
    "preview_hair_flow",
]
