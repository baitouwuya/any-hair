from __future__ import annotations

import time
from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper

from .core import (
    apply_card_shader,
    apply_hair_shader,
    bind_scalp_to_head,
    create_preview_studio,
    export_cards_gltf,
    fit_prefab_scalp_to_hair,
    generate_hair_cards,
    generate_volumetric_groom,
    setup_xpbd_hair_dynamics,
)
from .core.card_setup import is_hair_cards
from .core.groom_setup import (
    find_finish_modifier, find_groom_guides, is_guide_groom, is_render_groom, set_finish_modifier_input,
)
from .core.presets import CARD_PRESETS, GROOM_PRESET_ITEMS, GROOM_PRESETS
from .core.types import GROOM_MODE_KEY
from .core.ue_groom_export import UE_GROOM_FULL, UE_GUIDES_ONLY, export_ue_groom_alembic
from .core.xgen_export import (
    DEFAULT_GUIDE_CAP,
    DEFAULT_GUIDE_CV_COUNT,
    XGEN_GUIDES,
    XGEN_INTERACTIVE,
    XGEN_SCALE_CUSTOM,
    XGEN_SCALE_SCENE,
    export_xgen_groom,
)
from .properties import UE_EXPORT_PROFILES, XGEN_EXPORT_PROFILES, XGEN_SCALE_MODES


def resolve_source_mesh(context: bpy.types.Context) -> bpy.types.Object | None:
    settings = context.scene.any_hair
    if settings.source_mesh is not None and settings.source_mesh.type == "MESH":
        return settings.source_mesh
    active = context.view_layer.objects.active
    if (
        active is not None
        and active.type == "MESH"
        and not active.get("is_groom_scalp")
        and not is_hair_cards(active)
    ):
        return active
    return None


def resolve_active_cards(context: bpy.types.Context) -> bpy.types.Object | None:
    active = context.view_layer.objects.active
    return active if is_hair_cards(active) else None


def resolve_active_groom(context: bpy.types.Context) -> bpy.types.Object | None:
    active = context.view_layer.objects.active
    if is_render_groom(active):
        return active
    if is_guide_groom(active):
        matches = [obj for obj in context.view_layer.objects if find_groom_guides(obj) == active]
    elif active is not None and active.get("is_groom_scalp"):
        matches = [obj for obj in context.view_layer.objects if is_render_groom(obj) and obj.parent == active]
    else:
        return None
    # A shared surface/guide is not an unambiguous edit target.
    return matches[0] if len(matches) == 1 else None


def update_facial_look(settings, context, *, socket=None, value=None):
    """Edit only the active facial output, never the solver or a head-hair fallback."""
    if (settings.output_mode != "CURVES" or settings.groom_mode != "FACIAL_HAIR"
            or getattr(context, "view_layer", None) is None):
        return
    groom = resolve_active_groom(context)
    if groom is None or groom.get(GROOM_MODE_KEY) != 'FACIAL':
        return
    if socket is None:
        if settings.shader_mode == "SOURCE_TEXTURE":
            apply_hair_shader(groom, settings.to_config())
        return
    mod = find_finish_modifier(groom)
    if mod is not None and mod.node_group is not None:
        try:
            set_finish_modifier_input(mod, socket, value, context=context)
        except KeyError:
            # Older .blend files have only Density and Radius Scale.
            return


def update_head_hair_look(settings, context, *, socket=None, value=None):
    """Update only the active head-hair output; never invoke the solver."""
    if (settings.output_mode != "CURVES" or settings.groom_mode != "HEAD_HAIR"
            or getattr(context, "view_layer", None) is None):
        return
    groom = resolve_active_groom(context)
    if groom is None or groom.get(GROOM_MODE_KEY) == "FACIAL":
        return
    if socket is None:
        if settings.shader_mode == "SOURCE_TEXTURE":
            apply_hair_shader(groom, settings.to_config())
        return
    mod = find_finish_modifier(groom)
    if mod is not None and mod.node_group is not None:
        try:
            set_finish_modifier_input(mod, socket, value, context=context)
        except KeyError:
            return


class MESH_TO_GROOM_OT_import_mesh(bpy.types.Operator, ImportHelper):
    bl_idname = "any_hair.import_mesh"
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
        settings = context.scene.any_hair
        settings.source_mesh = chosen
        for obj in bpy.data.objects:
            obj.select_set(False)
        chosen.select_set(True)
        context.view_layer.objects.active = chosen
        self.report({"INFO"}, f"已导入并选中源发片网格: {chosen.name} ({len(chosen.data.vertices)} 顶点)")
        return {"FINISHED"}


class MESH_TO_GROOM_OT_apply_preset(bpy.types.Operator):
    bl_idname = "any_hair.apply_preset"
    bl_label = "应用密度预设"
    bl_description = "快速切换实时视口轻量预览、标准制作或影视高密预设"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(
        items=GROOM_PRESET_ITEMS,
        default="HERO",
    )

    def execute(self, context: bpy.types.Context):
        s = context.scene.any_hair
        for field, value in GROOM_PRESETS[self.preset].items():
            setattr(s, field, value)
        return {"FINISHED"}


def groom_scalp_kwargs(settings, source):
    """Validate authored selections before the evaluated-mesh checks in the native bridge."""
    head = settings.head_mesh
    if head is not None:
        if head == source:
            raise ValueError("头部碰撞网格不能是源发块")
        if head.type != "MESH":
            raise ValueError("请选择有效的头部碰撞网格")
    if settings.scalp_mode == "AUTO":
        return {}

    group = None
    if settings.scalp_mode == "SCALP_OBJECT":
        scalp = settings.scalp_mesh
        if scalp is not None and scalp == source:
            raise ValueError("头皮网格不能是源发块")
        if scalp is None or scalp.type != "MESH" or not len(scalp.data.polygons):
            raise ValueError("请选择有面的头皮网格")
        binding_mesh = scalp
    elif settings.scalp_mode == "HEAD_VERTEX_GROUP":
        if head is None:
            raise ValueError("请先指定头部碰撞网格")
        group = settings.scalp_vertex_group
        if not group or head.vertex_groups.get(group) is None:
            raise ValueError("请选择头部碰撞网格上已有的头皮顶点组")
        if not len(head.data.polygons):
            raise ValueError("头部碰撞网格没有面")
        scalp = None
        binding_mesh = head
    else:
        raise ValueError(f"未知头皮模式：{settings.scalp_mode}")
    if not len(binding_mesh.data.uv_layers):
        raise ValueError(f"{binding_mesh.name} 缺少头皮绑定所需的 UV 图层")
    return dict(scalp_obj=scalp, scalp_vertex_group=group, scalp_flip_normals=settings.scalp_flip_normals)


def facial_binding_kwargs(settings, source):
    head = settings.head_mesh
    base = settings.facial_base_mesh
    collider = settings.facial_collider_mesh
    group = None
    if base is None and head is not None:
        group = settings.scalp_vertex_group.strip() or None
    binding = base if base is not None else head
    for name, obj in (("Binding Skin", binding), ("Face / Lip Collider", collider)):
        if obj is not None and (obj == source or obj.type != "MESH" or not len(obj.data.polygons)):
            raise ValueError(f"{name} must be a separate mesh with faces")
    if group is not None and head.vertex_groups.get(group) is None:
        raise ValueError(f"{head.name} has no vertex group {group!r}")
    return dict(facial_base_obj=base, facial_collider_obj=collider, scalp_vertex_group=group,
                scalp_flip_normals=binding is not None and settings.scalp_flip_normals)


class ANY_HAIR_OT_fit_prefab_scalp(bpy.types.Operator):
    bl_idname = "any_hair.fit_prefab_scalp"
    bl_label = "Fit Prefab Scalp"
    bl_description = "Fit an editable quad scalp to the hair cavity or to the optional head surface"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        settings = context.scene.any_hair
        return (context.mode == "OBJECT" and settings.output_mode == "CURVES"
                and settings.groom_mode == "HEAD_HAIR" and resolve_source_mesh(context) is not None)

    def execute(self, context):
        settings = context.scene.any_hair
        source = resolve_source_mesh(context)
        try:
            prefab = fit_prefab_scalp_to_hair(source, settings.head_mesh, settings.prefab_scalp_preset,
                                             front_axis=settings.front_axis, context=context)
        except (ValueError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        settings.source_mesh = source
        settings.scalp_mode = "SCALP_OBJECT"
        settings.scalp_mesh = prefab
        settings.scalp_flip_normals = False
        self.report({"INFO"}, f"Fitted {prefab.name}")
        return {"FINISHED"}


class MESH_TO_GROOM_OT_generate(bpy.types.Operator):
    bl_idname = "any_hair.generate"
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

        settings = context.scene.any_hair
        try:
            scalp_kwargs = (facial_binding_kwargs(settings, src) if settings.groom_mode == "FACIAL_HAIR"
                            else groom_scalp_kwargs(settings, src))
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        head = settings.head_mesh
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
                **scalp_kwargs,
            )
        except Exception as exc:
            wm.progress_end()
            self.report({"ERROR"}, f"Groom 生成失败: {exc}")
            return {"CANCELLED"}
        wm.progress_end()

        dt = time.perf_counter() - t0
        requested = result.stats.get("requested_strand_count", result.curve_count)
        stats = result.stats
        backend_tag = ""
        if stats.get("gpu_active") and int(stats.get("gpu_dispatches", 0) or 0) > 0:
            adapter = str(stats.get("gpu_adapter") or "").strip()
            backend = str(stats.get("gpu_backend") or "gpu").upper()
            gpu_ms = float(stats.get("gpu_dispatch_ms", 0.0) or 0.0)
            gpu_n = int(stats.get("gpu_dispatches", 0) or 0)
            label = f"{backend} ({adapter})" if adapter else backend
            backend_tag = f" | {label} {gpu_ms:.0f}ms/{gpu_n}x"
        elif "gpu_backend" in stats:
            reason = str(stats.get("gpu_fallback_reason") or "").strip()
            backend_tag = f" | CPU ({reason})" if reason else " | CPU"
        summary = (f"{result.curve_count:,}/{requested:,} fibers | {stats['macro_lock_count']:,} locks | "
                   f"{stats['elapsed_ms']:.0f} ms native | {dt:.2f} s total{backend_tag}")
        if stats.get("solver_mode") == "facial":
            summary += f" | {stats['topology_kind']} | median {stats['strand_length_mm_p50']:.1f} mm"
        if stats.get("scalp_mode") in {"explicit_object", "explicit_subset"} and "explicit_scalp_surviving_pins" in stats:
            summary += f" | 头皮根部绑定 {stats['explicit_scalp_surviving_pins']:,}"
        warnings = []
        if stats.get("shortfall_warning"):
            warnings.append(f"发丝产出偏低：{stats['shortfall_warning']}")
        if stats.get("head_barrier_mode") == "open_surface":
            warnings.append("头部碰撞网格以开放表面处理，无法作为封闭体积测试内外侧")
        invalid_pins = stats.get("explicit_scalp_invalid_pins", 0)
        if invalid_pins:
            warnings.append(f"已排除 {invalid_pins:,} 个无效的头皮根部绑定")
        if warnings:
            settings.last_summary = f"警告: {summary}"
            self.report({"WARNING"}, f"{'；'.join(warnings)}（{summary}）")
        else:
            settings.last_summary = summary
            self.report({"INFO"}, f"体积 Groom 生成完成：{summary}")
        return {"FINISHED"}


class MESH_TO_GROOM_OT_update_shader(bpy.types.Operator):
    bl_idname = "any_hair.update_shader"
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
        cfg = context.scene.any_hair.to_config()
        apply_hair_shader(groom, cfg)
        self.report({"INFO"}, f"已更新毛发材质: {groom.name}")
        return {"FINISHED"}


class MESH_TO_GROOM_OT_toggle_sculpt(bpy.types.Operator):
    bl_idname = "any_hair.toggle_sculpt"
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
    bl_idname = "any_hair.bind_to_head"
    bl_label = "贴合代理头皮到角色头模"
    bl_description = "为代理 UV 头皮添加非破坏 Shrinkwrap 缩裹修改器贴合到指定角色头模，整套毛发通过 UV 自动跟随"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        groom = resolve_active_groom(context)
        return groom is not None and groom.get(GROOM_MODE_KEY) != 'FACIAL' and (
            context.scene.any_hair.head_mesh is not None or groom.data.surface is not None
        )

    def execute(self, context: bpy.types.Context):
        groom = resolve_active_groom(context)
        head = context.scene.any_hair.head_mesh
        if groom is None:
            return {"CANCELLED"}
        scalp = groom.data.surface or groom.parent
        if scalp is None or scalp.type != "MESH":
            self.report({"ERROR"}, "未找到当前 Groom 关联的 UV 头皮网格")
            return {"CANCELLED"}
        if not (scalp.get("is_groom_scalp") and scalp.data.get("any_hair_owned")):
            self.report({"INFO"}, f"Groom 已直接绑定到 {scalp.name}。仅支持对生成的代理头皮应用缩裹")
            return {"CANCELLED"}
        if head is None:
            self.report({"ERROR"}, "请先指定头部碰撞网格")
            return {"CANCELLED"}
        if scalp == head:
            self.report({"ERROR"}, "代理头皮与头部碰撞网格必须是不同物体")
            return {"CANCELLED"}
        bind_scalp_to_head(scalp, head, offset_mm=context.scene.any_hair.head_clearance_mm * 0.35)
        self.report({"INFO"}, f"已将 {scalp.name} 缩裹绑定至 {head.name}")
        return {"FINISHED"}


class MESH_TO_GROOM_OT_create_studio(bpy.types.Operator):
    bl_idname = "any_hair.create_studio"
    bl_label = "一键布置四点柔光摄影棚"
    bl_description = "围绕当前 Groom 创建主柔光、补光、琥珀轮廓背光、顶光与正/侧/45°预览相机（开启 Cycles AgX）"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return (
            resolve_active_groom(context) is not None
            or resolve_active_cards(context) is not None
            or resolve_source_mesh(context) is not None
        )

    def execute(self, context: bpy.types.Context):
        target = resolve_active_groom(context) or resolve_active_cards(context) or resolve_source_mesh(context)
        if target is None:
            return {"CANCELLED"}
        col_name = create_preview_studio(context, target)
        self.report({"INFO"}, f"已创建摄影棚灯光与相机集合: {col_name}")
        return {"FINISHED"}


class MESH_TO_GROOM_OT_export_alembic(bpy.types.Operator, ExportHelper):
    bl_idname = "any_hair.export_alembic"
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
        settings = context.scene.any_hair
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
        settings = context.scene.any_hair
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


class ANY_HAIR_OT_export_xgen(bpy.types.Operator, ExportHelper):
    bl_idname = "any_hair.export_xgen"
    bl_label = "导出 Maya XGen (.abc)"
    bl_description = "导出 Maya Y-up 厘米 Alembic（支持 Classic XGen 导向曲线与 XGen Interactive Groom），可选附带绑定头皮与 Maya 一键导入脚本"
    bl_options = {"REGISTER"}

    filename_ext = ".abc"
    filter_glob: StringProperty(default="*.abc", options={"HIDDEN"})
    profile: EnumProperty(name="Maya XGen 模式", items=XGEN_EXPORT_PROFILES, default=XGEN_GUIDES)
    xgen_scale_mode: EnumProperty(name="XGen 导出比例", items=XGEN_SCALE_MODES, default=XGEN_SCALE_SCENE)
    xgen_custom_scale_cm: FloatProperty(name="厘米 / 世界单位", default=100.0, min=1e-4, max=10000.0, precision=4)
    export_scalp: BoolProperty(name="导出绑定头皮 (_scalp.abc)", default=True)
    export_maya_script: BoolProperty(name="生成 Maya 导入脚本 (.py)", default=True)
    evaluate_modifiers: BoolProperty(name="包含 Finish 修改器展开", default=True)
    guide_count: IntProperty(name="Classic 导发数量 (0=全部)", default=DEFAULT_GUIDE_CAP, min=0, max=2000)
    guide_cv_count: IntProperty(name="导发控制点数 (CV)", default=DEFAULT_GUIDE_CV_COUNT, min=4, max=32)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return resolve_active_groom(context) is not None

    def invoke(self, context, event):
        settings = context.scene.any_hair
        if not self.properties.is_property_set("profile"):
            self.profile = settings.xgen_export_profile
        if not self.properties.is_property_set("xgen_scale_mode"):
            self.xgen_scale_mode = settings.xgen_scale_mode
        if not self.properties.is_property_set("xgen_custom_scale_cm"):
            self.xgen_custom_scale_cm = settings.xgen_custom_scale_cm
        if not self.properties.is_property_set("export_scalp"):
            self.export_scalp = settings.xgen_export_scalp
        if not self.properties.is_property_set("export_maya_script"):
            self.export_maya_script = settings.xgen_export_maya_script
        if not self.properties.is_property_set("evaluate_modifiers"):
            self.evaluate_modifiers = settings.xgen_evaluate_modifiers
        if not self.properties.is_property_set("guide_count"):
            self.guide_count = settings.xgen_guide_count
        if not self.properties.is_property_set("guide_cv_count"):
            self.guide_cv_count = settings.xgen_guide_cv_count
        return ExportHelper.invoke(self, context, event)

    def draw(self, _context):
        self.layout.prop(self, "profile", expand=True)
        self.layout.prop(self, "xgen_scale_mode")
        if self.xgen_scale_mode == XGEN_SCALE_CUSTOM:
            self.layout.prop(self, "xgen_custom_scale_cm")
        self.layout.prop(self, "export_scalp")
        self.layout.prop(self, "export_maya_script")
        if self.profile == XGEN_GUIDES:
            self.layout.prop(self, "guide_count")
            self.layout.prop(self, "guide_cv_count")
        elif self.profile == XGEN_INTERACTIVE:
            self.layout.prop(self, "evaluate_modifiers")

    def execute(self, context: bpy.types.Context):
        groom = resolve_active_groom(context)
        if groom is None:
            return {"CANCELLED"}
        settings = context.scene.any_hair
        profile = self.profile if self.properties.is_property_set("profile") else settings.xgen_export_profile
        export_scalp = self.export_scalp if self.properties.is_property_set("export_scalp") else settings.xgen_export_scalp
        export_script = (
            self.export_maya_script
            if self.properties.is_property_set("export_maya_script")
            else settings.xgen_export_maya_script
        )
        eval_mods = (
            self.evaluate_modifiers
            if self.properties.is_property_set("evaluate_modifiers")
            else settings.xgen_evaluate_modifiers
        )
        guide_count = (
            self.guide_count if self.properties.is_property_set("guide_count") else settings.xgen_guide_count
        )
        guide_cv_count = (
            self.guide_cv_count if self.properties.is_property_set("guide_cv_count") else settings.xgen_guide_cv_count
        )
        try:
            result = export_xgen_groom(
                context,
                groom,
                self.filepath,
                profile=profile,
                export_scalp=export_scalp,
                export_maya_script=export_script,
                evaluate_modifiers=eval_mods,
                max_curves=guide_count if profile == XGEN_GUIDES else 0,
                guide_cv_count=guide_cv_count,
                scale_cm=None,  # Resolve scene units from this context.
                scale_mode=(self.xgen_scale_mode if self.properties.is_property_set("xgen_scale_mode")
                            else settings.xgen_scale_mode),
                custom_scale_cm=(self.xgen_custom_scale_cm if self.properties.is_property_set("xgen_custom_scale_cm")
                                 else settings.xgen_custom_scale_cm),
            )
        except (ValueError, OSError, RuntimeError) as exc:
            self.report({"ERROR"}, f"Maya XGen 导出失败: {exc}")
            return {"CANCELLED"}
        extras = []
        if result.scalp_path is not None:
            extras.append(f"头皮 {result.scalp_face_count:,} 面")
        if result.script_path is not None:
            extras.append("Maya 脚本")
        extra_str = f"（含 {' / '.join(extras)}）" if extras else ""
        if result.binding_warning:
            self.report({"WARNING"}, result.binding_warning)
        self.report(
            {"INFO"},
            f"导出 Maya XGen ({result.profile}) {result.curve_count:,} 根曲线{extra_str}，"
            f"比例 {result.unit_scale_cm:.6g} cm/单位，曲线高度 {result.height_cm:.6g} cm，{result.abc_path}",
        )
        return {"FINISHED"}


class MESH_TO_GROOM_OT_attach_xpbd(bpy.types.Operator):
    bl_idname = "any_hair.attach_xpbd"
    bl_label = "一键绑定 GPU XPBD 毛发解算"
    bl_description = "基于通用 xpbd_bind_u 弧长参数、外部导向曲线与脊线平滑，为当前 Groom 挂载 GPU Hair Dynamics"
    bl_options = {"REGISTER", "UNDO"}
    side_braids: BoolProperty(
        name="双侧编发",
        description="为真实双侧编发分别使用共享的动态导向曲线",
        default=False,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return hasattr(bpy.types.Object, "gpuxpbd") and resolve_active_groom(context) is not None

    def execute(self, context: bpy.types.Context):
        groom = resolve_active_groom(context)
        if groom is None:
            return {"CANCELLED"}
        try:
            setup_xpbd_hair_dynamics(groom, side_braids=self.side_braids)
        except Exception as exc:
            self.report({"ERROR"}, f"GPU XPBD 绑定失败: {exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"已为 {groom.name} 挂载 GPU Hair Dynamics (xpbd_bind_u + 外部导向脊线平滑)")
        return {"FINISHED"}


class ANY_HAIR_OT_apply_card_preset(bpy.types.Operator):
    bl_idname = "any_hair.apply_card_preset"
    bl_label = "应用发片面数预设"
    bl_description = "快速切换发片三角面预算"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(
        items=[(key, f"{budget // 1000}k", f"{budget:,} 三角面") for key, budget in CARD_PRESETS.items()],
        default="MEDIUM",
    )

    def execute(self, context: bpy.types.Context):
        context.scene.any_hair.card_triangle_budget = CARD_PRESETS[self.preset]
        return {"FINISHED"}


class ANY_HAIR_OT_generate_cards(bpy.types.Operator):
    bl_idname = "any_hair.generate_cards"
    bl_label = "一键生成发片头发 (Beta)"
    bl_description = "将源发块网格转换为动漫发束或写实发片网格、UV 与内置/外部发片贴图集"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return resolve_source_mesh(context) is not None

    def execute(self, context: bpy.types.Context):
        src = resolve_source_mesh(context)
        if src is None:
            self.report({"ERROR"}, "请先指定或选中一个源发块网格物体")
            return {"CANCELLED"}

        settings = context.scene.any_hair
        try:
            scalp_kwargs = groom_scalp_kwargs(settings, src)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        head = settings.head_mesh
        groom_cfg = settings.to_config()
        card_cfg = settings.to_card_config()

        if context.mode != "OBJECT":
            try:
                bpy.ops.object.mode_set(mode="OBJECT")
            except Exception:
                pass

        wm = context.window_manager
        wm.progress_begin(0, 100)
        t0 = time.perf_counter()
        try:
            result = generate_hair_cards(
                context=context,
                source_obj=src,
                head_obj=head,
                groom_config=groom_cfg,
                card_config=card_cfg,
                **scalp_kwargs,
                progress_cb=lambda p: wm.progress_update(int(max(0, min(100, p)))),
            )
        except Exception as exc:
            wm.progress_end()
            self.report({"ERROR"}, f"发片生成失败: {exc}")
            return {"CANCELLED"}
        wm.progress_end()

        dt = time.perf_counter() - t0
        l0, l1, l2, _ = result.layer_counts
        summary = (
            f"Hair Cards (Beta) | {result.card_count:,} cards ({l0}/{l1}/{l2}) | "
            f"{result.triangle_count:,} tris | {result.atlas_size[0]}px | {dt:.2f} s"
        )
        settings.last_summary = summary
        self.report({"INFO"}, f"发片头发生成完成：{summary}")
        return {"FINISHED"}


class ANY_HAIR_OT_update_card_shader(bpy.types.Operator):
    bl_idname = "any_hair.update_card_shader"
    bl_label = "刷新发片材质参数"
    bl_description = "将当前发片透明模式、裁剪阈值、发色与法向强度即时应用到发片网格材质"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return resolve_active_cards(context) is not None

    def execute(self, context: bpy.types.Context):
        cards = resolve_active_cards(context)
        if cards is None:
            return {"CANCELLED"}
        cfg = context.scene.any_hair.to_card_config()
        apply_card_shader(cards, cfg)
        self.report({"INFO"}, f"已更新发片材质: {cards.name}")
        return {"FINISHED"}


class ANY_HAIR_OT_export_cards_gltf(bpy.types.Operator, ExportHelper):
    bl_idname = "any_hair.export_cards_gltf"
    bl_label = "导出发片 glTF (.glb/.gltf)"
    bl_description = "将当前发片网格连同 UV、拆分法向、切线、顶点色与 MASK 贴图材质导出为 glTF 2.0"
    bl_options = {"REGISTER"}

    filename_ext = ".glb"
    filter_glob: StringProperty(default="*.glb;*.gltf", options={"HIDDEN"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return resolve_active_cards(context) is not None

    def execute(self, context: bpy.types.Context):
        cards = resolve_active_cards(context)
        if cards is None:
            return {"CANCELLED"}
        try:
            out_path = export_cards_gltf(self.filepath, cards, context=context)
        except Exception as exc:
            self.report({"ERROR"}, f"发片 glTF 导出失败: {exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"已导出发片 glTF: {out_path}")
        return {"FINISHED"}


class ANYHAIR_OT_toggle_mcp_bridge(bpy.types.Operator):
    bl_idname = "any_hair.toggle_mcp_bridge"
    bl_label = "Toggle MCP Bridge"
    bl_description = "Allow trusted local programs to control AnyHair on 127.0.0.1, or stop the bridge"

    def execute(self, context):
        from . import mcp_bridge
        try:
            if mcp_bridge.port():
                mcp_bridge.stop()
            else:
                mcp_bridge.start(context.scene.any_hair.mcp_bridge_port)
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


CLASSES = (
    ANYHAIR_OT_toggle_mcp_bridge,
    MESH_TO_GROOM_OT_import_mesh,
    MESH_TO_GROOM_OT_apply_preset,
    ANY_HAIR_OT_fit_prefab_scalp,
    MESH_TO_GROOM_OT_generate,
    MESH_TO_GROOM_OT_update_shader,
    MESH_TO_GROOM_OT_toggle_sculpt,
    MESH_TO_GROOM_OT_bind_to_head,
    MESH_TO_GROOM_OT_create_studio,
    MESH_TO_GROOM_OT_export_alembic,
    ANY_HAIR_OT_export_xgen,
    MESH_TO_GROOM_OT_attach_xpbd,
    ANY_HAIR_OT_apply_card_preset,
    ANY_HAIR_OT_generate_cards,
    ANY_HAIR_OT_update_card_shader,
    ANY_HAIR_OT_export_cards_gltf,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
