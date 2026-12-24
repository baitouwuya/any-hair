from __future__ import annotations

import bpy

from . import mcp_bridge
from .operators import (
    facial_binding_kwargs, groom_scalp_kwargs, resolve_active_cards, resolve_active_groom, resolve_source_mesh,
)
from .core.groom_setup import find_finish_modifier, find_groom_guides
from .core.types import GROOM_MODE_KEY
from .core.presets import CARD_PRESETS, GROOM_PRESET_ITEMS
from .core.ue_groom_export import UE_GUIDES_ONLY
from .core.xgen_export import XGEN_GUIDES, XGEN_INTERACTIVE, XGEN_SCALE_CUSTOM


def _iter_gn_input_sockets(mod: bpy.types.NodesModifier):
    ng = getattr(mod, "node_group", None)
    if ng is None or not hasattr(ng, "interface"):
        return
    for item in ng.interface.items_tree:
        if getattr(item, "item_type", None) == "SOCKET" and getattr(item, "in_out", None) == "INPUT":
            if getattr(item, "socket_type", "") != "NodeSocketGeometry":
                yield item


class VIEW3D_PT_any_hair_main(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AnyHair"
    bl_label = "AnyHair 网格转毛发"
    bl_idname = "VIEW3D_PT_any_hair_main"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        s = context.scene.any_hair
        src = resolve_source_mesh(context)

        row = layout.row(align=True)
        port = mcp_bridge.port()
        if not port:
            row.prop(s, "mcp_bridge_port")
        row.operator("any_hair.toggle_mcp_bridge", text=f"Stop MCP Bridge (:{port})" if port else "Start MCP Bridge")

        box = layout.box()
        row = box.row(align=True)
        row.label(text="输入模型与朝向", icon="OUTLINER_OB_MESH")
        row.operator("any_hair.import_mesh", text="导入模型", icon="IMPORT")

        facial = s.output_mode == "CURVES" and s.groom_mode == "FACIAL_HAIR"
        if s.output_mode == "CURVES":
            box.prop(s, "groom_mode")
        box.prop(s, "source_mesh", text="Beard Sculpt" if facial else "源发块")
        if s.source_mesh is None and src is not None:
            sub = box.row()
            sub.enabled = False
            sub.label(text=f"当前活动网格: {src.name} ({len(src.data.vertices):,} 顶点)", icon="CHECKMARK")
        elif src is None:
            sub = box.row()
            sub.alert = True
            sub.label(text="请选中或导入一个发片网格物体", icon="INFO")

        if facial:
            box.prop(s, "facial_preset")
            if s.facial_preset == "SCRUFFY":
                box.label(text="重胡茬 / 短杂须 · 0.78× 长度 · 0.88× 密度 · 1.14× 粗细")
            box.prop(s, "facial_base_mesh")
            if s.facial_base_mesh is None:
                box.prop(s, "head_mesh", text="Head Mesh (Skin Fallback)")
                if s.head_mesh is not None:
                    box.prop_search(s, "scalp_vertex_group", s.head_mesh, "vertex_groups", text="Skin Vertex Group")
            if s.facial_base_mesh is not None or s.head_mesh is not None:
                box.prop(s, "scalp_flip_normals", text="Flip Skin Normals")
            box.prop(s, "facial_collider_mesh")
            row = box.row(align=True)
            row.prop(s, "facial_forward_axis")
            row.prop(s, "facial_up_axis")
            box.prop(s, "facial_topology_mode")
            try:
                facial_binding_kwargs(s, src)
            except ValueError as exc:
                row = box.row()
                row.alert = True
                row.label(text=str(exc), icon="ERROR")
        else:
            if s.output_mode == "CURVES":
                box.prop(s, "hair_style_preset")
            box.prop(s, "head_mesh")
            box.prop(s, "scalp_mode")
            row = box.row(align=True)
            row.prop(s, "prefab_scalp_preset", text="")
            row.operator("any_hair.fit_prefab_scalp", icon="MOD_SHRINKWRAP")
            if s.scalp_mode == "SCALP_OBJECT":
                box.prop(s, "scalp_mesh")
                box.prop(s, "scalp_flip_normals")
            elif s.scalp_mode == "HEAD_VERTEX_GROUP" and s.head_mesh is not None:
                box.prop_search(s, "scalp_vertex_group", s.head_mesh, "vertex_groups", text="头皮顶点组")
                box.prop(s, "scalp_flip_normals")
            try:
                groom_scalp_kwargs(s, src)
            except ValueError as exc:
                sub = box.row()
                sub.alert = True
                sub.label(text=str(exc), icon="ERROR")
        box.prop(s, "hide_source_mesh")
        if not facial:
            box.prop(s, "front_axis")
            box.prop(s, "parting_mode")
            box.prop(s, "flow_precision")

        mode_box = layout.box()
        mode_box.label(text="输出模式", icon="MOD_BUILD")
        row = mode_box.row(align=True)
        row.prop(s, "output_mode", expand=True)

        col = layout.column(align=True)
        col.scale_y = 1.45
        if s.output_mode == "CARDS":
            col.operator("any_hair.generate_cards", icon="MESH_GRID")
        elif facial:
            col.operator("any_hair.generate", text="Generate Beard Groom", icon="CURVES")
        else:
            col.operator("any_hair.generate", icon="CURVES")

        if s.last_summary:
            info = layout.box()
            info.label(text=s.last_summary, icon="SOLO_ON")


class VIEW3D_PT_any_hair_cards(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AnyHair"
    bl_label = "发片参数、图集与 glTF 导出 (Beta)"
    bl_parent_id = "VIEW3D_PT_any_hair_main"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        s = context.scene.any_hair
        cards = resolve_active_cards(context)

        if s.output_mode == "CARDS":
            beta = layout.row()
            beta.label(text="Beta 测试功能：发片模式正在持续优化，支持 glTF 导出", icon="INFO")

        row = layout.row(align=True)
        row.label(text="面数预设:")
        for code, budget in CARD_PRESETS.items():
            op = row.operator("any_hair.apply_card_preset", text=f"{budget // 1000}k")
            op.preset = code

        col = layout.column(align=True)
        col.prop(s, "card_style")
        col.prop(s, "card_triangle_budget")
        col.prop(s, "seed")

        layout.separator()
        col = layout.column(align=True)
        col.prop(s, "card_external_atlas")
        sub = col.column(align=True)
        sub.enabled = not bool(s.card_external_atlas.strip())
        sub.prop(s, "card_atlas_resolution")

        layout.separator()
        col = layout.column(align=True)
        col.prop(s, "card_alpha_mode")
        if s.card_alpha_mode == "MASK":
            col.prop(s, "card_alpha_cutoff")
        col.prop(s, "card_color_mode")
        if s.card_color_mode == "CUSTOM_COLOR":
            col.prop(s, "card_custom_color", text="颜色")
        col.prop(s, "card_roughness")
        col.prop(s, "card_normal_strength")
        col.operator("any_hair.update_card_shader", icon="MATERIAL")

        layout.separator()
        if cards is not None:
            info = layout.box()
            info.label(
                text=f"当前发片: {cards.name} ({int(cards.get('any_hair_card_count', 0))} 片 / {len(cards.data.polygons):,} 面)",
                icon="MESH_DATA",
            )
        row = layout.row(align=True)
        row.enabled = cards is not None
        row.operator("any_hair.export_cards_gltf", text="导出发片 glTF (.glb)", icon="EXPORT")


class VIEW3D_PT_any_hair_volume(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AnyHair"
    bl_label = "四层三维体积与发丝参数"
    bl_parent_id = "VIEW3D_PT_any_hair_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        s = context.scene.any_hair

        if s.output_mode == "CURVES" and s.groom_mode == "FACIAL_HAIR":
            col = layout.column(align=True)
            col.prop(s, "facial_auto_scale")
            col.prop(s, "facial_scale_mult")
            col.separator()
            for name in ("length_scale", "density_scale", "width_scale", "launch_angle_deg", "clump_strength",
                         "frizz_strength", "curl_strength", "edge_feather", "mouth_setback_mm"):
                col.prop(s, f"facial_{name}")
            col.separator()
            col.prop(s, "auto_budget", text="Use Preset Budgets")
            if not s.auto_budget:
                col.prop(s, "strand_count", text="Render Strands")
                col.prop(s, "points_per_strand", text="Control Points per Strand")
            col.prop(s, "seed", text="Seed")
            return

        if s.output_mode == "CARDS":
            col = layout.column(align=True)
            for key in ("volume_loft", "thread_count", "depth_step_mm", "scalp_inset_ratio", "head_clearance_mm"):
                col.prop(s, key)
            return

        layout.prop(s, "auto_budget", toggle=True)
        row = layout.row(align=True)
        row.enabled = not s.auto_budget
        row.label(text="密度预设:")
        for code, title, _ in GROOM_PRESET_ITEMS:
            op = row.operator("any_hair.apply_preset", text=title)
            op.preset = code

        col = layout.column(align=True)
        sub = col.column(align=True)
        sub.enabled = not s.auto_budget
        sub.prop(s, "strand_count", text="发丝总数 (自动)" if s.auto_budget else "发丝总数")
        sub.prop(s, "points_per_strand", text="每根控制点数 (自动)" if s.auto_budget else "每根控制点数")
        col.prop(s, "seed")

        layout.separator()
        col = layout.column(align=True)
        col.prop(s, "volume_loft")
        col.prop(s, "max_macro_locks")
        col.prop(s, "thread_count")
        col.prop(s, "depth_step_mm")
        col.prop(s, "gn_children")
        col.prop(s, "scalp_inset_ratio")
        col.prop(s, "head_clearance_mm")

        layout.separator()
        col = layout.column(align=True)
        row = col.row(align=True)
        row.prop(s, "root_radius_mm")
        row.prop(s, "tip_radius_mm")


class VIEW3D_PT_any_hair_shader(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AnyHair"
    bl_label = "物理毛发着色与挑染渐变"
    bl_parent_id = "VIEW3D_PT_any_hair_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        s = context.scene.any_hair

        layout.prop(s, "shader_mode", text="模式")
        if s.shader_mode in {"OMBRE", "SAPPHIRE_BLUE", "GOLDEN_CHAMPAGNE", "CUSTOM_GRADIENT"}:
            col = layout.column(align=True)
            if s.shader_mode == "CUSTOM_GRADIENT":
                row = col.row(align=True)
                row.prop(s, "root_color", text="发根")
                row.prop(s, "mid_color", text="中段")
                row.prop(s, "tip_color", text="发梢")
            col.prop(s, "ombre_start")
            col.prop(s, "ombre_softness")
            col.prop(s, "color_variation")
        elif s.shader_mode == "MELANIN":
            col = layout.column(align=True)
            col.prop(s, "melanin")
            col.prop(s, "melanin_redness")
            col.prop(s, "color_variation")

        if s.shader_mode != "KEEP":
            col = layout.column(align=True)
            col.prop(s, "hair_bsdf_model")
            col.prop(s, "roughness")
            col.prop(s, "radial_roughness")
            col.prop(s, "coat")
            if s.groom_mode == "HEAD_HAIR":
                col.prop(s, "under_scalp_root_cap")
            layout.operator("any_hair.update_shader", icon="MATERIAL")


_GN_LABELS = {
    "Children": "子发倍增 (Children)",
    "Density": "显示密度 (Density)",
    "Radius Scale": "粗细缩放 (Radius Scale)",
    "Clump": "聚拢成束 (Clump)",
    "Flyaways": "表层碎发 (Flyaways)",
}


class VIEW3D_PT_any_hair_live(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AnyHair"
    bl_label = "实时造型控制、雕刻与导出"
    bl_parent_id = "VIEW3D_PT_any_hair_main"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        groom = resolve_active_groom(context)
        s = context.scene.any_hair
        facial = s.output_mode == "CURVES" and s.groom_mode == "FACIAL_HAIR"
        finish_mod = find_finish_modifier(groom)
        head_hair = s.output_mode == "CURVES" and s.groom_mode == "HEAD_HAIR"
        if head_hair:
            box = layout.box()
            box.label(text="实时头发微调 / Head Hair Look-Dev (Live)", icon="CURVES_DATA")
            if groom is not None and groom.get(GROOM_MODE_KEY) == "FACIAL":
                box.label(text="Select a head-hair groom for live updates", icon="INFO")
            elif groom is not None and not any(item.name == "Tip Taper" for item in _iter_gn_input_sockets(finish_mod)):
                box.label(text="Regenerate to add live head-hair Finish inputs", icon="INFO")
            col = box.column(align=True)
            col.prop(s, "hair_tip_taper", slider=True)
            col.prop(s, "hair_frizz_wave", slider=True)
            if s.shader_mode == "SOURCE_TEXTURE":
                col.separator()
                col.prop(s, "hair_root_shadow", slider=True)
                col.prop(s, "hair_color_contrast", slider=True)
                col.prop(s, "hair_saturation", slider=True)
                col.prop(s, "hair_lock_variation", slider=True)

        if facial:
            box = layout.box()
            box.label(text="实时胡须微调 / Facial Look-Dev (Live)", icon="CURVES_DATA")
            if groom is not None and groom.get(GROOM_MODE_KEY) != 'FACIAL':
                box.label(text="Select a facial groom for live updates", icon="INFO")
            elif groom is not None and not any(item.name == "Tip Taper" for item in _iter_gn_input_sockets(finish_mod)):
                box.label(text="Regenerate to add live facial Finish inputs", icon="INFO")
            col = box.column(align=True)
            col.prop(s, "facial_tip_taper", slider=True)
            col.prop(s, "facial_stray_amount", slider=True)
            if s.shader_mode == "SOURCE_TEXTURE":
                col.separator()
                col.prop(s, "facial_crevice_shadow", slider=True)
                col.prop(s, "facial_color_contrast", slider=True)
                col.prop(s, "facial_lock_variation", slider=True)

        if groom is not None:
            box = layout.box()
            box.label(text=f"当前毛发: {groom.name} ({len(groom.data.curves):,} 根)", icon="CURVES_DATA")
            if finish_mod is not None:
                col = box.column(align=True)
                inputs_rna = getattr(getattr(finish_mod, "properties", None), "inputs", None)
                for item in _iter_gn_input_sockets(finish_mod):
                    if (facial and item.name in {"Tip Taper", "Stray Amount"}) or (head_hair and item.name in {"Tip Taper", "Frizz / Wave"}):
                        continue
                    label = _GN_LABELS.get(item.name, item.name)
                    if inputs_rna is not None:
                        inp_prop = getattr(inputs_rna, item.identifier, None)
                        if inp_prop is not None and hasattr(inp_prop, "value"):
                            col.prop(inp_prop, "value", text=label)

            row = layout.row(align=True)
            sculpt_label = "退出曲线雕刻" if context.mode == "SCULPT_CURVES" else "进入曲线雕刻梳发"
            row.operator("any_hair.toggle_sculpt", text=sculpt_label, icon="SCULPTMODE_HLT")
            row.operator("any_hair.bind_to_head", text="贴合头模", icon="MOD_SHRINKWRAP")
        else:
            sub = layout.row()
            sub.enabled = False
            sub.label(text="生成或选中 Groom 曲线后可在此实时调节与雕刻", icon="INFO")

        row = layout.row(align=True)
        row.operator("any_hair.create_studio", text="布置摄影棚灯光", icon="LIGHT_AREA")


class VIEW3D_PT_any_hair_guides(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AnyHair"
    bl_label = "模拟导向、UE 与 Maya XGen 导出"
    bl_parent_id = "VIEW3D_PT_any_hair_main"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.any_hair
        groom = resolve_active_groom(context)
        guide = find_groom_guides(groom)
        row = layout.row()
        if guide is not None and len(guide.data.curves):
            row.label(text=f"{len(guide.data.curves)} × {guide.data.curves[0].points_length}", icon="CURVES_DATA")

        xpbd_row = layout.row(align=True)
        xpbd_row.enabled = hasattr(bpy.types.Object, "gpuxpbd") and groom is not None
        xpbd_row.operator("any_hair.attach_xpbd", text="一键挂载 GPU XPBD 毛发物理", icon="PHYSICS")

        ue_box = layout.box()
        ue_box.label(text="Unreal Engine Groom (.abc)", icon="EXPORT")
        ue_box.prop(settings, "ue_export_profile", expand=True)
        if settings.ue_export_profile == UE_GUIDES_ONLY:
            ue_box.prop(settings, "export_xpbd_pins")
        row = ue_box.row()
        row.enabled = guide is not None
        op = row.operator("any_hair.export_alembic", text="导出 UE Groom .abc", icon="EXPORT")
        op.profile = settings.ue_export_profile
        op.export_xpbd_pins = settings.export_xpbd_pins

        xgen_box = layout.box()
        xgen_box.label(text="Maya XGen (.abc + Scalp + Script)", icon="CURVES")
        xgen_box.prop(settings, "xgen_export_profile", expand=True)
        xgen_box.prop(settings, "xgen_scale_mode")
        if settings.xgen_scale_mode == XGEN_SCALE_CUSTOM:
            xgen_box.prop(settings, "xgen_custom_scale_cm")
        xgen_box.prop(settings, "xgen_export_scalp")
        xgen_box.prop(settings, "xgen_export_maya_script")
        if settings.xgen_export_profile == XGEN_GUIDES:
            grow = xgen_box.row(align=True)
            grow.prop(settings, "xgen_guide_count")
            grow.prop(settings, "xgen_guide_cv_count")
        elif settings.xgen_export_profile == XGEN_INTERACTIVE:
            xgen_box.prop(settings, "xgen_evaluate_modifiers")
        xrow = xgen_box.row()
        xrow.enabled = groom is not None
        xop = xrow.operator("any_hair.export_xgen", text="导出 Maya XGen .abc", icon="EXPORT")
        xop.profile = settings.xgen_export_profile
        xop.xgen_scale_mode = settings.xgen_scale_mode
        xop.xgen_custom_scale_cm = settings.xgen_custom_scale_cm
        xop.export_scalp = settings.xgen_export_scalp
        xop.export_maya_script = settings.xgen_export_maya_script
        xop.evaluate_modifiers = settings.xgen_evaluate_modifiers
        xop.guide_count = settings.xgen_guide_count
        xop.guide_cv_count = settings.xgen_guide_cv_count


CLASSES = (
    VIEW3D_PT_any_hair_main,
    VIEW3D_PT_any_hair_cards,
    VIEW3D_PT_any_hair_volume,
    VIEW3D_PT_any_hair_shader,
    VIEW3D_PT_any_hair_live,
    VIEW3D_PT_any_hair_guides,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
