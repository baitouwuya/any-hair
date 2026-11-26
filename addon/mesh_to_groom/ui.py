from __future__ import annotations

import bpy

from .operators import resolve_active_groom, resolve_source_mesh
from .core.groom_setup import find_groom_guides
from .core.ue_groom_export import UE_GUIDES_ONLY


def _iter_gn_input_sockets(mod: bpy.types.NodesModifier):
    ng = getattr(mod, "node_group", None)
    if ng is None or not hasattr(ng, "interface"):
        return
    for item in ng.interface.items_tree:
        if getattr(item, "item_type", None) == "SOCKET" and getattr(item, "in_out", None) == "INPUT":
            if getattr(item, "socket_type", "") != "NodeSocketGeometry":
                yield item


class VIEW3D_PT_mesh_to_groom_main(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "毛发 Groom"
    bl_label = "网格转体积 Groom 毛发"
    bl_idname = "VIEW3D_PT_mesh_to_groom_main"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        s = context.scene.mesh_to_groom
        src = resolve_source_mesh(context)

        box = layout.box()
        row = box.row(align=True)
        row.label(text="输入模型与朝向", icon="OUTLINER_OB_MESH")
        row.operator("mesh_to_groom.import_mesh", text="导入模型", icon="IMPORT")

        box.prop(s, "source_mesh", text="源发块")
        if s.source_mesh is None and src is not None:
            sub = box.row()
            sub.enabled = False
            sub.label(text=f"当前活动网格: {src.name} ({len(src.data.vertices):,} 顶点)", icon="CHECKMARK")
        elif src is None:
            sub = box.row()
            sub.alert = True
            sub.label(text="请选中或导入一个发片网格物体", icon="INFO")

        box.prop(s, "head_mesh", text="角色头模")
        box.prop(s, "front_axis")
        box.prop(s, "source_profile")
        box.prop(s, "parting_mode")
        box.prop(s, "smart_uv_mode")
        box.prop(s, "flow_precision")
        box.prop(s, "braid_style_override")
        row = box.row(align=True)
        row.prop(s, "exclude_cavity_lining", toggle=True)
        row.prop(s, "separate_accessories", toggle=True)
        box.prop(s, "hide_source_mesh", toggle=True)

        col = layout.column(align=True)
        col.scale_y = 1.45
        col.operator("mesh_to_groom.generate", icon="CURVES")
        row = layout.row(align=True)
        row.operator("mesh_to_groom.preview_flow", text="预览流场曲线 (Preview Hair Flow)", icon="FORCE_WIND")

        if s.last_summary:
            info = layout.box()
            info.label(text=s.last_summary, icon="SOLO_ON")


class VIEW3D_PT_mesh_to_groom_volume(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "毛发 Groom"
    bl_label = "四层三维体积与发丝参数"
    bl_parent_id = "VIEW3D_PT_mesh_to_groom_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        s = context.scene.mesh_to_groom

        layout.prop(s, "auto_budget", toggle=True)
        row = layout.row(align=True)
        row.enabled = not s.auto_budget
        row.label(text="密度预设:")
        for code, title in (("LIGHT", "轻量 20k"), ("STANDARD", "标准 42k"), ("HERO", "影视 62k")):
            op = row.operator("mesh_to_groom.apply_preset", text=title)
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
        csub = col.column(align=True)
        csub.enabled = not s.auto_budget
        csub.prop(s, "cranial_share", text="长发颅区铺发比例 (自动)" if s.auto_budget else "长发颅区铺发比例")
        col.prop(s, "bun_style")
        col.prop(s, "tip_feather_fraction")
        col.prop(s, "halo_layer_fraction")
        col.prop(s, "wander_strength")
        col.prop(s, "scalp_inset_ratio")
        col.prop(s, "head_clearance_mm")

        layout.separator()
        col = layout.column(align=True)
        col.prop(s, "auto_scale_radius")
        row = col.row(align=True)
        row.prop(s, "root_radius_mm")
        row.prop(s, "tip_radius_mm")


class VIEW3D_PT_mesh_to_groom_shader(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "毛发 Groom"
    bl_label = "物理毛发着色与挑染渐变"
    bl_parent_id = "VIEW3D_PT_mesh_to_groom_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        s = context.scene.mesh_to_groom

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
            col.prop(s, "roughness")
            col.prop(s, "radial_roughness")
            col.prop(s, "coat")
            layout.operator("mesh_to_groom.update_shader", icon="MATERIAL")


_GN_LABELS = {
    "Children": "子发倍增 (Children)",
    "Density": "显示密度 (Density)",
    "Radius Scale": "粗细缩放 (Radius Scale)",
    "Clump": "聚拢成束 (Clump)",
    "Flyaways": "表层碎发 (Flyaways)",
}


class VIEW3D_PT_mesh_to_groom_live(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "毛发 Groom"
    bl_label = "实时造型控制、雕刻与导出"
    bl_parent_id = "VIEW3D_PT_mesh_to_groom_main"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        groom = resolve_active_groom(context)

        if groom is not None:
            box = layout.box()
            box.label(text=f"当前毛发: {groom.name} ({len(groom.data.curves):,} 根)", icon="CURVES_DATA")
            finish_mod = next(
                (m for m in groom.modifiers if m.type == "NODES" and "Deform" not in m.name),
                None,
            )
            if finish_mod is not None:
                col = box.column(align=True)
                inputs_rna = getattr(getattr(finish_mod, "properties", None), "inputs", None)
                for item in _iter_gn_input_sockets(finish_mod):
                    label = _GN_LABELS.get(item.name, item.name)
                    if inputs_rna is not None:
                        inp_prop = getattr(inputs_rna, item.identifier, None)
                        if inp_prop is not None and hasattr(inp_prop, "value"):
                            col.prop(inp_prop, "value", text=label)

            row = layout.row(align=True)
            sculpt_label = "退出曲线雕刻" if context.mode == "SCULPT_CURVES" else "进入曲线雕刻梳发"
            row.operator("mesh_to_groom.toggle_sculpt", text=sculpt_label, icon="SCULPTMODE_HLT")
            row.operator("mesh_to_groom.bind_to_head", text="贴合头模", icon="MOD_SHRINKWRAP")
        else:
            sub = layout.row()
            sub.enabled = False
            sub.label(text="生成或选中 Groom 曲线后可在此实时调节与雕刻", icon="INFO")

        row = layout.row(align=True)
        row.operator("mesh_to_groom.create_studio", text="布置摄影棚灯光", icon="LIGHT_AREA")


class VIEW3D_PT_mesh_to_groom_guides(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "毛发 Groom"
    bl_label = "模拟导向与 UE 导出"
    bl_parent_id = "VIEW3D_PT_mesh_to_groom_main"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.mesh_to_groom
        guide = find_groom_guides(resolve_active_groom(context))
        layout.prop(settings, "generate_guides")
        col = layout.column(align=True)
        col.enabled = settings.generate_guides and not settings.auto_budget
        col.prop(settings, "guide_count", text="导向曲线数量 (自动)" if settings.auto_budget else "导向曲线数量")
        col.prop(settings, "guide_points", text="每根导向控制点数 (自动)" if settings.auto_budget else "每根导向控制点数")

        row = layout.row()
        row.enabled = guide is not None
        row.prop(settings, "show_guides")
        if guide is not None and len(guide.data.curves):
            row.label(text=f"{len(guide.data.curves)} × {guide.data.curves[0].points_length}", icon="CURVES_DATA")

        layout.separator()
        layout.prop(settings, "ue_export_profile", expand=True)
        if settings.ue_export_profile == UE_GUIDES_ONLY:
            layout.prop(settings, "export_xpbd_pins")
        row = layout.row()
        row.enabled = guide is not None
        op = row.operator("mesh_to_groom.export_alembic", text="导出 UE Groom .abc", icon="EXPORT")
        op.profile = settings.ue_export_profile
        op.export_xpbd_pins = settings.export_xpbd_pins


CLASSES = (
    VIEW3D_PT_mesh_to_groom_main,
    VIEW3D_PT_mesh_to_groom_volume,
    VIEW3D_PT_mesh_to_groom_shader,
    VIEW3D_PT_mesh_to_groom_live,
    VIEW3D_PT_mesh_to_groom_guides,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
