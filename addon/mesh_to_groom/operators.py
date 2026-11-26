from __future__ import annotations

import time
from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper

from .core import (
    apply_hair_shader,
    bind_scalp_to_head,
    create_preview_studio,
    generate_volumetric_groom,
    preview_hair_flow,
)
from .core.groom_setup import find_groom_guides, is_guide_groom, is_render_groom
from .core.ue_groom_export import UE_GROOM_FULL, UE_GUIDES_ONLY, export_ue_groom_alembic
from .properties import UE_EXPORT_PROFILES


def resolve_source_mesh(context: bpy.types.Context) -> bpy.types.Object | None:
    settings = context.scene.mesh_to_groom
    if settings.source_mesh is not None and settings.source_mesh.type == "MESH":
        return settings.source_mesh
    active = context.view_layer.objects.active
    if active is not None and active.type == "MESH" and not active.get("is_groom_scalp"):
        return active
    return None


def resolve_active_groom(context: bpy.types.Context) -> bpy.types.Object | None:
    active = context.view_layer.objects.active
    if is_render_groom(active):
        return active
    if is_guide_groom(active):
        return next((obj for obj in context.view_layer.objects if find_groom_guides(obj) == active), None)
    if active is not None and active.get("is_groom_scalp"):
        return next((obj for obj in context.view_layer.objects if is_render_groom(obj) and obj.parent == active), None)
    return next((obj for obj in context.view_layer.objects if is_render_groom(obj)), None)


class MESH_TO_GROOM_OT_import_mesh(bpy.types.Operator, ImportHelper):
    bl_idname = "mesh_to_groom.import_mesh"
    bl_label = "导入发块模型 (.glb/.fbx/.obj)"
    bl_description = "导入外部雕刻或 AI 生成的发片网格并自动设为源发片网格"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".glb"
    filter_glob: StringProperty(default="*.glb;*.gltf;*.fbx;*.obj", options={"HIDDEN"})

    def execute(self, context: bpy.types.Context):
        path = Path(self.filepath)
        if not path.is_file():
            self.report({"ERROR"}, f"文件不存在: {path}")
            return {"CANCELLED"}

        before = set(bpy.data.objects)
        ext = path.suffix.lower()
        if ext in {".glb", ".gltf"}:
            bpy.ops.import_scene.gltf(filepath=str(path))
        elif ext == ".fbx":
            bpy.ops.import_scene.fbx(filepath=str(path))
        elif ext == ".obj":
            bpy.ops.wm.obj_import(filepath=str(path))
        else:
            self.report({"ERROR"}, f"不支持的模型格式: {ext}")
            return {"CANCELLED"}

        imported_meshes = [o for o in (set(bpy.data.objects) - before) if o.type == "MESH"]
        if not imported_meshes:
            self.report({"WARNING"}, "未在导入文件中找到网格物体")
            return {"CANCELLED"}

        imported_meshes.sort(key=lambda o: len(o.data.vertices), reverse=True)
        chosen = imported_meshes[0]
        settings = context.scene.mesh_to_groom
        settings.source_mesh = chosen
        low_name = path.stem.lower()
        if "blue" in low_name or "蓝" in low_name or "cyan" in low_name:
            settings.shader_mode = "SAPPHIRE_BLUE"
        for obj in bpy.data.objects:
            obj.select_set(False)
        chosen.select_set(True)
        context.view_layer.objects.active = chosen
        self.report({"INFO"}, f"已导入并选中源发片网格: {chosen.name} ({len(chosen.data.vertices)} 顶点)")
        return {"FINISHED"}


class MESH_TO_GROOM_OT_apply_preset(bpy.types.Operator):
    bl_idname = "mesh_to_groom.apply_preset"
    bl_label = "应用密度预设"
    bl_description = "快速切换实时视口轻量预览、标准制作或影视高密预设"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(
        items=[
            ("LIGHT", "轻量 20k", "适合快速预览与交互调参"),
            ("STANDARD", "标准 42k", "兼顾丰盈层次与流畅雕刻"),
            ("HERO", "影视 62k", "完整四层丰盈体积与细腻空气碎发"),
        ],
        default="HERO",
    )

    def execute(self, context: bpy.types.Context):
        s = context.scene.mesh_to_groom
        s.auto_budget = False
        if self.preset == "LIGHT":
            s.strand_count = 20000
            s.points_per_strand = 24
            s.root_radius_mm = 0.52
        elif self.preset == "STANDARD":
            s.strand_count = 42000
            s.points_per_strand = 28
            s.root_radius_mm = 0.43
        else:
            s.strand_count = 62000
            s.points_per_strand = 32
            s.root_radius_mm = 0.38
        return {"FINISHED"}


class MESH_TO_GROOM_OT_generate(bpy.types.Operator):
    bl_idname = "mesh_to_groom.generate"
    bl_label = "一键生成体积 Groom 毛发"
    bl_description = "将源发片网格转换为原生 Hair Curves；长发自动连续铺覆颅区，保留原始卷束和可编辑 UV 发根"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return resolve_source_mesh(context) is not None

    def execute(self, context: bpy.types.Context):
        src = resolve_source_mesh(context)
        if src is None:
            self.report({"ERROR"}, "请先指定或选中一个源发片网格物体")
            return {"CANCELLED"}

        settings = context.scene.mesh_to_groom
        head = settings.head_mesh if (settings.head_mesh and settings.head_mesh != src) else None
        config = settings.to_config()

        if context.mode != "OBJECT":
            try:
                bpy.ops.object.mode_set(mode="OBJECT")
            except Exception:
                pass

        wm = context.window_manager
        wm.progress_begin(0, 100)
        t0 = time.perf_counter()
        try:
            result = generate_volumetric_groom(
                context=context,
                source_obj=src,
                head_obj=head,
                config=config,
                progress_cb=lambda p: wm.progress_update(int(max(0, min(100, p)))),
            )
        except Exception as exc:
            wm.progress_end()
            self.report({"ERROR"}, f"Groom 生成失败: {exc}")
            return {"CANCELLED"}
        wm.progress_end()

        dt = time.perf_counter() - t0
        acc_note = f" | 分离配饰 {result.accessory_components_separated}" if result.accessory_components_separated else ""
        cranial = result.stats.get("cranial_parents", 0)
        canopy_note = f" | 颅区铺发 {cranial:,}" if cranial else ""
        if not cranial and config.cranial_share and result.stats.get("cranial_surface") is False:
            canopy_note = " | 未检测到连续颅区"
        style_labels = {
            "TWISTED_CHIGNON": "Twisted Chignon",
            "BRAIDED_BUN": "Braided Bun",
            "SMOOTH_COIL": "Smooth Coil",
            "MESSY_LOOP": "Messy Loop",
        }
        bun_note = ""
        if bun_style := result.stats.get("bun_style"):
            bun_note = f" | Bun {style_labels.get(bun_style, bun_style)}"
        parting = result.stats.get("parting_detected_mode")
        parting_note = f" | Part {parting}" if parting else ""
        guide_count = result.stats.get("guide_count", 0)
        guide_pts = result.stats.get("effective_guide_points", config.points_per_guide)
        guide_note = f" | 导向曲线 {guide_count} × {guide_pts}" if guide_count else ""
        summary = (
            f"{result.curve_count:,} 根 × {result.points_per_curve} 点 | "
            f"发束带 {result.source_ribbons}{canopy_note}{bun_note}{parting_note} | 剔除内壁 {result.cavity_folds_excluded}{acc_note} | "
            f"朝向 {result.detected_front_axis}{guide_note} | {dt:.1f}s"
        )
        settings.last_summary = summary
        if fraction := result.stats.get("unrouted_shell_area_fraction"):
            shells = ", ".join(map(str, result.stats["unresolved_components"]))
            self.report({"WARNING"}, f"无连续发丝路径的细小发片：{fraction:.2%}（{shells}）")
        self.report({"INFO"}, f"体积 Groom 生成完成：{summary}")
        return {"FINISHED"}


class MESH_TO_GROOM_OT_update_shader(bpy.types.Operator):
    bl_idname = "mesh_to_groom.update_shader"
    bl_label = "刷新毛发材质参数"
    bl_description = "将当前面板的颜色渐变与光泽参数即时应用到选中的 Groom 毛发曲线上"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return resolve_active_groom(context) is not None

    def execute(self, context: bpy.types.Context):
        groom = resolve_active_groom(context)
        if groom is None:
            return {"CANCELLED"}
        cfg = context.scene.mesh_to_groom.to_config()
        apply_hair_shader(groom, cfg)
        self.report({"INFO"}, f"已更新毛发材质: {groom.name}")
        return {"FINISHED"}


class MESH_TO_GROOM_OT_toggle_sculpt(bpy.types.Operator):
    bl_idname = "mesh_to_groom.toggle_sculpt"
    bl_label = "进入 / 退出曲线雕刻梳发"
    bl_description = "选中 Groom 毛发对象并一键切换 Blender 原生曲线雕刻模式 (SCULPT_CURVES)"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return resolve_active_groom(context) is not None

    def execute(self, context: bpy.types.Context):
        groom = resolve_active_groom(context)
        if groom is None:
            return {"CANCELLED"}
        for obj in bpy.data.objects:
            obj.select_set(False)
        groom.hide_set(False)
        groom.select_set(True)
        context.view_layer.objects.active = groom
        target_mode = "OBJECT" if context.mode == "SCULPT_CURVES" else "SCULPT_CURVES"
        bpy.ops.object.mode_set(mode=target_mode)
        return {"FINISHED"}


class MESH_TO_GROOM_OT_bind_to_head(bpy.types.Operator):
    bl_idname = "mesh_to_groom.bind_to_head"
    bl_label = "贴合代理头皮到角色头模"
    bl_description = "为代理 UV 头皮添加非破坏 Shrinkwrap 缩裹修改器贴合到指定角色头模，整套毛发通过 UV 自动跟随"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        head = context.scene.mesh_to_groom.head_mesh
        return head is not None and resolve_active_groom(context) is not None

    def execute(self, context: bpy.types.Context):
        groom = resolve_active_groom(context)
        head = context.scene.mesh_to_groom.head_mesh
        if groom is None or head is None:
            return {"CANCELLED"}
        scalp = groom.data.surface or groom.parent
        if scalp is None or scalp.type != "MESH":
            self.report({"ERROR"}, "未找到当前 Groom 关联的代理 UV 头皮网格")
            return {"CANCELLED"}
        bind_scalp_to_head(scalp, head, offset_mm=context.scene.mesh_to_groom.head_clearance_mm * 0.35)
        self.report({"INFO"}, f"已将 {scalp.name} 缩裹绑定至 {head.name}")
        return {"FINISHED"}


class MESH_TO_GROOM_OT_create_studio(bpy.types.Operator):
    bl_idname = "mesh_to_groom.create_studio"
    bl_label = "一键布置四点柔光摄影棚"
    bl_description = "围绕当前 Groom 创建主柔光、补光、琥珀轮廓背光、顶光与正/侧/45°预览相机（开启 Cycles AgX）"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return resolve_active_groom(context) is not None or resolve_source_mesh(context) is not None

    def execute(self, context: bpy.types.Context):
        target = resolve_active_groom(context) or resolve_source_mesh(context)
        if target is None:
            return {"CANCELLED"}
        col_name = create_preview_studio(context, target)
        self.report({"INFO"}, f"已创建摄影棚灯光与相机集合: {col_name}")
        return {"FINISHED"}


class MESH_TO_GROOM_OT_export_alembic(bpy.types.Operator, ExportHelper):
    bl_idname = "mesh_to_groom.export_alembic"
    bl_label = "导出 UE Groom (.abc)"
    bl_description = "导出静态 UE Groom 曲线（UE 世界坐标，厘米），可单独导出 XPBD 导向曲线"
    bl_options = {"REGISTER"}

    filename_ext = ".abc"
    filter_glob: StringProperty(default="*.abc", options={"HIDDEN"})
    profile: EnumProperty(name="UE 导出内容", items=UE_EXPORT_PROFILES, default=UE_GROOM_FULL)
    export_xpbd_pins: BoolProperty(name="附带 XPBD 根部绑定", default=False)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return resolve_active_groom(context) is not None

    def invoke(self, context, event):
        settings = context.scene.mesh_to_groom
        if not self.properties.is_property_set("profile"):
            self.profile = settings.ue_export_profile
        if not self.properties.is_property_set("export_xpbd_pins"):
            self.export_xpbd_pins = settings.export_xpbd_pins
        return ExportHelper.invoke(self, context, event)

    def draw(self, _context):
        self.layout.prop(self, "profile", expand=True)
        if self.profile == UE_GUIDES_ONLY:
            self.layout.prop(self, "export_xpbd_pins")

    def execute(self, context: bpy.types.Context):
        groom = resolve_active_groom(context)
        if groom is None:
            return {"CANCELLED"}
        settings = context.scene.mesh_to_groom
        profile = self.profile if self.properties.is_property_set("profile") else settings.ue_export_profile
        pins = self.export_xpbd_pins if self.properties.is_property_set("export_xpbd_pins") else settings.export_xpbd_pins
        try:
            result = export_ue_groom_alembic(self.filepath, groom, profile=profile,
                                            export_xpbd_pins=pins and profile == UE_GUIDES_ONLY, context=context)
        except (ValueError, OSError, RuntimeError) as exc:
            self.report({"ERROR"}, f"UE Groom 导出失败: {exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"导出 {result.guide_count} 根导向曲线、{result.render_curve_count:,} 根渲染曲线: {result.abc_path}")
        return {"FINISHED"}


class MESH_TO_GROOM_OT_preview_flow(bpy.types.Operator):
    bl_idname = "mesh_to_groom.preview_flow"
    bl_label = "Preview Hair Flow Curves"
    bl_description = "生成认证无旋离散 Morse 流场预览曲线 (<Source>_FlowPreview)，可随流场精度档位调节密度"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return resolve_source_mesh(context) is not None

    def execute(self, context: bpy.types.Context):
        src = resolve_source_mesh(context)
        if src is None:
            self.report({"ERROR"}, "请先指定或选中一个源发片网格物体")
            return {"CANCELLED"}
        settings = context.scene.mesh_to_groom
        config = settings.to_config()
        try:
            obj, diag = preview_hair_flow(context=context, source_obj=src, config=config)
        except Exception as exc:
            self.report({"ERROR"}, f"流场预览生成失败: {exc}")
            return {"CANCELLED"}
        cycles = diag.get("closed_cycle_count", 0)
        count = diag.get("guide_count", len(obj.data.curves))
        self.report(
            {"INFO"},
            f"已生成流场预览 {obj.name}: {count} 条曲线 ({config.flow_precision}, closed_cycles={cycles})",
        )
        return {"FINISHED"}


CLASSES = (
    MESH_TO_GROOM_OT_import_mesh,
    MESH_TO_GROOM_OT_apply_preset,
    MESH_TO_GROOM_OT_generate,
    MESH_TO_GROOM_OT_preview_flow,
    MESH_TO_GROOM_OT_update_shader,
    MESH_TO_GROOM_OT_toggle_sculpt,
    MESH_TO_GROOM_OT_bind_to_head,
    MESH_TO_GROOM_OT_create_studio,
    MESH_TO_GROOM_OT_export_alembic,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
