from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .core.types import (
    AUTO_BUDGET_DEFAULT,
    GroomConfig,
    FLOW_PRECISION_DEFAULT,
    FLOW_PRECISION_ITEMS,
    GroomConfig,
    PARTING_MODE_ITEMS,
    PARTING_MODE_DEFAULT,
)
from .core.ue_groom_export import UE_GROOM_FULL, UE_GUIDES_ONLY


UE_EXPORT_PROFILES = (
    (UE_GROOM_FULL, "全套 Groom", "导出完成修改器后的渲染发丝与模拟导向曲线"),
    (UE_GUIDES_ONLY, "仅导向曲线", "仅导出原生模拟导向曲线，可附带 XPBD 根部绑定数据"),
)


def _poll_mesh_object(_self, obj: bpy.types.Object) -> bool:
    return obj is not None and obj.type == "MESH"


class MeshToGroomSettings(bpy.types.PropertyGroup):
    source_mesh: PointerProperty(
        name="源发片网格",
        description="待转换为原生 Hair Curves 的雕刻/AI 发块网格（留空则使用当前选中的网格物体）",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )
    head_mesh: PointerProperty(
        name="角色头模（可选）",
        description="可选的角色头部/身体碰撞网格；指定后头皮与内腔避让将精确贴合该头模表面",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )
    front_axis: EnumProperty(
        name="正脸朝向",
        description="源发片网格的面部开口朝向（自动识别可根据发壳前额开口自动推断）",
        items=[
            ("AUTO", "自动识别 (Auto)", "根据下部开口与边界缺口自动识别正脸方向"),
            ("NEG_Y", "-Y (Blender 标准)", "Blender 标准角色正脸朝向 -Y"),
            ("POS_Y", "+Y", "正脸朝向 +Y"),
            ("POS_X", "+X (Tripo 默认)", "正脸朝向 +X（如 Tripo 导出发壳）"),
            ("NEG_X", "-X", "正脸朝向 -X"),
        ],
        default="AUTO",
    )
    parting_mode: EnumProperty(
        name="头顶分缝模式",
        description="从发壳屋顶几何测量真实分缝；AUTO 会在中分、偏分和旋涡之间自动选择",
        items=PARTING_MODE_ITEMS,
        default=PARTING_MODE_DEFAULT,
    )
    flow_precision: EnumProperty(
        name="流场采样精度",
        description="控制原生解算器流场采样密度",
        items=FLOW_PRECISION_ITEMS,
        default=FLOW_PRECISION_DEFAULT,
    )

    auto_budget: BoolProperty(
        name="使用默认发丝数量",
        description="使用求解器的默认可编辑发丝预算，不包含导向曲线",
        default=AUTO_BUDGET_DEFAULT,
    )
    strand_count: IntProperty(
        name="发丝总数",
        description="生成的原生可雕刻毛发曲线总根数",
        default=GroomConfig.strand_count,
        min=2000,
        max=180000,
        soft_min=12000,
        soft_max=100000,
        step=2000,
    )
    points_per_strand: IntProperty(
        name="每根控制点数",
        description="每根毛发曲线的目标控制点数，包含发根与头皮连接段。急弯会自适应分配控制点，上限 36。",
        default=32,
        min=12,
        max=36,
    )
    ue_export_profile: EnumProperty(
        name="UE 导出内容",
        items=UE_EXPORT_PROFILES,
        default=UE_GROOM_FULL,
    )
    export_xpbd_pins: BoolProperty(
        name="附带 XPBD 根部绑定",
        description="仅导向曲线：写入 .xpbd_pins.json，记录原始头皮三角面、重心权重与静止段长",
        default=False,
    )
    seed: IntProperty(
        name="随机种子",
        description="确定性随机种子，相同参数与种子保证 100% 一致结果",
        default=519201,
        min=0,
        max=9999999,
    )

    volume_loft: FloatProperty(
        name="三维体积蓬松度",
        description="头皮至外轮廓之间的四层径向/局部厚度缩放倍率",
        default=1.0,
        min=0.30,
        max=2.0,
        subtype="FACTOR",
    )
    scalp_inset_ratio: FloatProperty(
        name="头皮内缩比例",
        description="代理 UV 头皮相对内层发壳的内缩比例",
        default=0.022,
        min=0.002,
        max=0.080,
        precision=3,
    )
    head_clearance_mm: FloatProperty(
        name="头颈避让净空 (mm)",
        description="发丝相对头模或解剖头颈排斥场的最小安全净空（物理毫米）",
        default=1.5,
        min=0.2,
        max=12.0,
    )


    root_radius_mm: FloatProperty(
        name="发根半径 (mm)",
        description="发根基准半径（毫米）",
        default=GroomConfig.root_radius_mm,
        min=0.03,
        max=2.50,
        precision=3,
    )
    tip_radius_mm: FloatProperty(
        name="发梢半径 (mm)",
        description="发梢收细半径（毫米）",
        default=GroomConfig.tip_radius_mm,
        min=0.005,
        max=1.00,
        precision=3,
    )

    gn_children: IntProperty(
        name="初始子发倍增 (Children)",
        description="几何节点非破坏子发插值倍率（1=仅原发，2~4=渲染时倍增丝滑浓密发量且不增加雕刻负担）",
        default=GroomConfig.gn_children,
        min=1,
        max=5,
    )
    gn_density: FloatProperty(
        name="初始显示密度",
        default=1.0,
        min=0.05,
        max=1.0,
        subtype="FACTOR",
    )
    gn_radius_scale: FloatProperty(
        name="初始半径缩放",
        default=1.0,
        min=0.1,
        max=4.0,
    )
    gn_clump_factor: FloatProperty(
        name="初始聚拢强度",
        default=0.35,
        min=0.0,
        max=1.5,
        subtype="FACTOR",
    )
    gn_flyaway_strength: FloatProperty(
        name="初始碎发强度",
        default=0.25,
        min=0.0,
        max=2.0,
    )

    shader_mode: EnumProperty(
        name="毛发材质模式",
        description="Chiang 物理毛发着色器模式",
        items=[
            ("OMBRE", "意式深棕琥珀挑染 (Espresso Honey)", "深棕发根至暖栗中段与琥珀蜜金发梢的层次渐变"),
            ("SOURCE_TEXTURE", "源纹理发色 (Source Texture)", "从源发模 Base Color 纹理或顶点颜色采样并保留到每根曲线"),
            ("SAPPHIRE_BLUE", "冰晶蓝挑染渐变 (Sapphire Blue)", "深海夜蓝发根至皇家钴蓝中段与冰晶青蓝发梢的二次元写实渐变"),
            ("CUSTOM_GRADIENT", "自定义三段渐变 (Custom)", "使用下方自定义发根色、中段色与发梢挑染色"),
            ("MELANIN", "物理黑色素自然发色 (Melanin)", "使用 Chiang 物理黑色素浓度与红棕度控制自然发色"),
            ("KEEP", "保留现有材质 / 不创建", "不覆盖当前材质"),
            ("GOLDEN_CHAMPAGNE", "香槟金 (Golden Champagne)", "柔金色发丝，按纤维变化，并为内层束保留暖蜜色阴影"),
        ],
        default="SOURCE_TEXTURE",
    )
    root_color: FloatVectorProperty(
        name="发根颜色",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.0033, 0.0024, 0.0027),
    )
    mid_color: FloatVectorProperty(
        name="中段主色",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.0145, 0.0068, 0.0068),
    )
    tip_color: FloatVectorProperty(
        name="发尾挑染色",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.680, 0.295, 0.038),
    )
    ombre_start: FloatProperty(
        name="挑染起始位置",
        default=0.56,
        min=0.05,
        max=0.95,
        subtype="FACTOR",
    )
    ombre_softness: FloatProperty(
        name="渐变过渡柔和度",
        default=0.36,
        min=0.05,
        max=0.90,
        subtype="FACTOR",
    )
    color_variation: FloatProperty(
        name="单丝色差丰富度",
        default=GroomConfig.color_variation,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    melanin: FloatProperty(
        name="黑色素浓度",
        default=0.78,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    melanin_redness: FloatProperty(
        name="红棕色调",
        default=0.32,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    roughness: FloatProperty(
        name="纵向粗糙度",
        default=GroomConfig.roughness,
        min=0.02,
        max=0.80,
        subtype="FACTOR",
    )
    radial_roughness: FloatProperty(
        name="径向粗糙度",
        default=GroomConfig.radial_roughness,
        min=0.02,
        max=0.90,
        subtype="FACTOR",
    )
    coat: FloatProperty(
        name="表皮健康光泽 (Coat)",
        default=GroomConfig.coat,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )

    collection_name: StringProperty(
        name="输出集合名称",
        default="Groom · 体积毛发",
    )
    last_summary: StringProperty(
        name="最近生成摘要",
        default="",
    )

    max_macro_locks: IntProperty(name="Macro-lock limit (0 = adaptive)", default=0, min=0, max=32768)
    thread_count: IntProperty(name="Solver threads (0 = automatic)", default=0, min=0, max=1024)
    depth_step_mm: FloatProperty(name="Curl depth step (mm)", default=2.5, min=0.01)

    def to_config(self) -> GroomConfig:
        return GroomConfig(
            front_axis=self.front_axis,
            max_macro_locks=self.max_macro_locks,
            thread_count=self.thread_count,
            depth_step_mm=self.depth_step_mm,
            parting_mode=self.parting_mode,
            flow_precision=self.flow_precision,
            auto_budget=bool(self.auto_budget),
            strand_count=int(self.strand_count),
            points_per_strand=int(self.points_per_strand),
            seed=int(self.seed),
            volume_loft=float(self.volume_loft),
            scalp_inset_ratio=float(self.scalp_inset_ratio),
            head_clearance_mm=float(self.head_clearance_mm),
            root_radius_mm=float(self.root_radius_mm),
            tip_radius_mm=float(self.tip_radius_mm),
            gn_children=int(self.gn_children),
            gn_density=float(self.gn_density),
            gn_radius_scale=float(self.gn_radius_scale),
            gn_clump_factor=float(self.gn_clump_factor),
            gn_flyaway_strength=float(self.gn_flyaway_strength),
            shader_mode=self.shader_mode,
            root_color=tuple(float(c) for c in self.root_color),
            mid_color=tuple(float(c) for c in self.mid_color),
            tip_color=tuple(float(c) for c in self.tip_color),
            ombre_start=float(self.ombre_start),
            ombre_softness=float(self.ombre_softness),
            color_variation=float(self.color_variation),
            melanin=float(self.melanin),
            melanin_redness=float(self.melanin_redness),
            roughness=float(self.roughness),
            radial_roughness=float(self.radial_roughness),
            coat=float(self.coat),
            collection_name=self.collection_name.strip() or "Groom · 体积毛发",
        )


CLASSES = (MeshToGroomSettings,)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mesh_to_groom = PointerProperty(type=MeshToGroomSettings)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "mesh_to_groom"):
        del bpy.types.Scene.mesh_to_groom
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
