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

from .core.presets import (
    CardConfig,
    AUTO_BUDGET_DEFAULT,
    FACIAL_FORWARD_ITEMS,
    FACIAL_PRESET_ITEMS,
    HAIR_STYLE_PRESET_ITEMS,
    HAIR_STYLE_PRESET_DEFAULTS,
    FACIAL_TOPOLOGY_ITEMS,
    FACIAL_UP_ITEMS,
    GROOM_MODE_ITEMS,
    FLOW_PRECISION_DEFAULT,
    FLOW_PRECISION_ITEMS,
    GroomConfig,
    PARTING_MODE_ITEMS,
    PARTING_MODE_DEFAULT,
    SCRUFFY_DEFAULTS,
)
from .core.ue_groom_export import UE_GROOM_FULL, UE_GUIDES_ONLY
from .core.xgen_export import (
    DEFAULT_GUIDE_CAP,
    DEFAULT_GUIDE_CV_COUNT,
    XGEN_GUIDES,
    XGEN_INTERACTIVE,
    XGEN_SCALE_SCENE,
    XGEN_SCALE_RAW_CM,
    XGEN_SCALE_CALIBRATED,
    XGEN_SCALE_CUSTOM,
)


UE_EXPORT_PROFILES = (
    (UE_GROOM_FULL, "全套 Groom", "导出完成修改器后的渲染发丝与模拟导向曲线"),
    (UE_GUIDES_ONLY, "仅导向曲线", "仅导出原生模拟导向曲线，可附带 XPBD 根部绑定数据"),
)

XGEN_EXPORT_PROFILES = (
    (XGEN_GUIDES, "Classic XGen 导向", "导出 Maya Y-up 厘米导向曲线 .abc、绑定头皮与可选 Maya 导入脚本"),
    (XGEN_INTERACTIVE, "Interactive Groom", "导出完整发丝 .abc（Maya XGen Interactive Groom Splines 缓存）与头皮网格"),
)

XGEN_SCALE_MODES = (
    (XGEN_SCALE_SCENE, "场景单位", "根据场景的单位比例将米转换为 Maya 厘米"),
    (XGEN_SCALE_RAW_CM, "原始厘米 (1:1)", "每个世界单位直接作为 1 厘米，适合 Maya 厘米往返"),
    (XGEN_SCALE_CALIBRATED, "Groom 物理校准", "按生成毛发时保存的头部或面部毫米尺度导出"),
    (XGEN_SCALE_CUSTOM, "自定义", "指定每个世界单位对应的厘米数"),
)


def _poll_mesh_object(_self, obj: bpy.types.Object) -> bool:
    return obj is not None and obj.type == "MESH"


def _update_facial_preset(self, _context):
    # Keep the artist's previous non-Scruffy settings across a preset audition.
    backup = "_before_scruffy"
    if self.facial_preset == "SCRUFFY":
        if backup not in self:
            self[backup] = {key: getattr(self, key) for key in SCRUFFY_DEFAULTS}
            for key, value in SCRUFFY_DEFAULTS.items():
                setattr(self, key, value)
    elif backup in self:
        for key in SCRUFFY_DEFAULTS:
            setattr(self, key, self[backup][key])
        del self[backup]


def _update_hair_style_preset(self, _context):
    keys = set().union(*(values.keys() for values in HAIR_STYLE_PRESET_DEFAULTS.values()))
    backup = "_before_hair_style_preset"
    if self.hair_style_preset == "DEFAULT":
        if backup in self:
            for key, value in self[backup].items():
                setattr(self, key, value)
            del self[backup]
        return
    if backup not in self:
        self[backup] = {key: getattr(self, key) for key in keys}
    for key, value in HAIR_STYLE_PRESET_DEFAULTS[self.hair_style_preset].items():
        setattr(self, key, value)


def _live_head_finish(field, socket):
    def update(self, context):
        from .operators import update_head_hair_look
        update_head_hair_look(self, context, socket=socket, value=getattr(self, field))
    return update


def _live_head_shader(self, context):
    from .operators import update_head_hair_look
    update_head_hair_look(self, context)


def _live_finish(field, socket):
    def update(self, context):
        from .operators import update_facial_look
        update_facial_look(self, context, socket=socket, value=getattr(self, field))
    return update


def _live_facial_shader(self, context):
    from .operators import update_facial_look
    update_facial_look(self, context)


class AnyHairSettings(bpy.types.PropertyGroup):
    mcp_bridge_port: IntProperty(name="MCP Port", min=1, max=65535, default=9876)
    groom_mode: EnumProperty(name="Groom Type", items=GROOM_MODE_ITEMS, default=GroomConfig.groom_mode)
    hair_style_preset: EnumProperty(name="头发风格 / Hair Style", items=HAIR_STYLE_PRESET_ITEMS,
        default=GroomConfig.hair_style_preset, update=_update_hair_style_preset)
    hair_tip_taper: FloatProperty(name="Tip Taper", default=GroomConfig.hair_tip_taper, min=0., max=1., update=_live_head_finish("hair_tip_taper", "Tip Taper"))
    hair_frizz_wave: FloatProperty(name="Frizz / Wave", default=GroomConfig.hair_frizz_wave, min=0., max=1., update=_live_head_finish("hair_frizz_wave", "Frizz / Wave"))
    hair_root_shadow: FloatProperty(name="Root Shadow", default=GroomConfig.hair_root_shadow, min=0., max=1., update=_live_head_shader)
    hair_color_contrast: FloatProperty(name="Color Contrast", default=GroomConfig.hair_color_contrast, min=0., max=1., update=_live_head_shader)
    hair_saturation: FloatProperty(name="Saturation", default=GroomConfig.hair_saturation, min=.5, max=1.5, update=_live_head_shader)
    hair_lock_variation: FloatProperty(name="Lock Variation", default=GroomConfig.hair_lock_variation, min=0., max=1., update=_live_head_shader)
    facial_preset: EnumProperty(name="Beard Preset", items=FACIAL_PRESET_ITEMS, default=GroomConfig.facial_preset,
        update=_update_facial_preset)
    facial_base_mesh: PointerProperty(name="Binding Skin", type=bpy.types.Object, poll=_poll_mesh_object,
        description="Optional facial skin. If empty, use the Head Mesh when set, or fit a hidden binding surface")
    facial_collider_mesh: PointerProperty(name="Face / Lip Collider", type=bpy.types.Object, poll=_poll_mesh_object,
        description="Optional face, neck, and lip collision mesh in the same scene")
    facial_forward_axis: EnumProperty(name="Facial Forward", items=FACIAL_FORWARD_ITEMS,
        default=GroomConfig.facial_forward_axis)
    facial_up_axis: EnumProperty(name="Facial Up", items=FACIAL_UP_ITEMS, default=GroomConfig.facial_up_axis)
    facial_auto_scale: BoolProperty(name="Normalize Facial Scale", default=GroomConfig.facial_auto_scale,
        description="Calibrate strand lengths and widths against a 145 mm facial width")
    facial_scale_mult: FloatProperty(name="Physical Scale Multiplier", default=GroomConfig.facial_scale_mult,
        min=.001, max=1000., soft_min=.25, soft_max=4.,
        description="Multiply the effective meters per Blender unit")
    facial_length_scale: FloatProperty(name="Strand Length", default=GroomConfig.facial_length_scale,
        min=.05, max=16., soft_min=.2, soft_max=3.)
    facial_density_scale: FloatProperty(name="Strand Density", default=GroomConfig.facial_density_scale,
        min=.01, max=16., soft_min=.1, soft_max=3.)
    facial_width_scale: FloatProperty(name="Strand Width", default=GroomConfig.facial_width_scale,
        min=.05, max=16., soft_min=.25, soft_max=3.)
    facial_launch_angle_deg: FloatProperty(name="Follicle Exit Angle (°)", default=GroomConfig.facial_launch_angle_deg,
        min=0., max=85., description="Angle above the skin tangent, with zero using the selected preset")
    facial_clump_strength: FloatProperty(name="Clumping", default=GroomConfig.facial_clump_strength,
        min=0., max=1., subtype="FACTOR")
    facial_frizz_strength: FloatProperty(name="Frizz", default=GroomConfig.facial_frizz_strength,
        min=0., max=1., subtype="FACTOR")
    facial_curl_strength: FloatProperty(name="Curl", default=GroomConfig.facial_curl_strength,
        min=0., max=1., subtype="FACTOR")
    facial_edge_feather: FloatProperty(name="Cheek / Neck Feathering", default=GroomConfig.facial_edge_feather,
        min=0., max=1., subtype="FACTOR")
    facial_mouth_setback_mm: FloatProperty(name="Lip Clearance (mm)", default=GroomConfig.facial_mouth_setback_mm,
        min=0., max=25., soft_max=6., description="Keep fibers away from the mouth aperture. Zero uses the preset")
    facial_topology_mode: EnumProperty(name="Beard Sculpt Topology", items=FACIAL_TOPOLOGY_ITEMS,
        default=GroomConfig.facial_topology_mode)
    facial_tip_taper: FloatProperty(name="Tip Taper", default=GroomConfig.facial_tip_taper,
        min=0., max=1., subtype="FACTOR", update=_live_finish("facial_tip_taper", "Tip Taper"),
        description="Blunt to sharp bristles; 0.5 preserves the native tips")
    facial_stray_amount: FloatProperty(name="Stray Amount", default=GroomConfig.facial_stray_amount,
        min=0., max=1., subtype="FACTOR", update=_live_finish("facial_stray_amount", "Stray Amount"),
        description="Fraction of the outer HALO fibers to retain")
    facial_crevice_shadow: FloatProperty(name="Crevice Shadow", default=GroomConfig.facial_crevice_shadow,
        min=0., max=1., subtype="FACTOR", update=_live_facial_shader,
        description="Darken roots and gaps between locks")
    facial_color_contrast: FloatProperty(name="Color Contrast", default=GroomConfig.facial_color_contrast,
        min=0., max=1., subtype="FACTOR", update=_live_facial_shader,
        description="Expand source luminance around the measured beard color")
    facial_lock_variation: FloatProperty(name="Lock Variation", default=GroomConfig.facial_lock_variation,
        min=0., max=1., subtype="FACTOR", update=_live_facial_shader,
        description="Salt-and-pepper separation between locks and individual fibers")

    output_mode: EnumProperty(
        name="输出类型",
        description="选择将源发块转换为原生 Hair Curves 发丝曲线，或游戏/实时可用的 Hair Cards 发片网格",
        items=[
            ("CURVES", "发丝曲线 (Curves)", "生成原生可雕刻 Blender Hair Curves 与 UE Groom 导向曲线"),
            ("CARDS", "发片头发 (Cards · Beta)", "Beta 功能：生成多层立体拱形/V折发片网格、UV、程序化/外部贴图集与 glTF 导出"),
        ],
        default="CURVES",
    )
    source_mesh: PointerProperty(
        name="源发片网格",
        description="待转换为原生 Hair Curves 的雕刻/AI 发块网格（留空则使用当前选中的网格物体）",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )
    head_mesh: PointerProperty(
        name="头部碰撞网格（可选）",
        description="用于发丝避让的角色头部或身体网格。使用头模顶点组模式时必填",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )
    scalp_mode: EnumProperty(
        name="头皮模式",
        items=[
            ("AUTO", "Auto", "从源发块自动推断头皮"),
            ("SCALP_OBJECT", "Scalp Object", "使用指定头皮网格限制发根并绑定曲线"),
            ("HEAD_VERTEX_GROUP", "Head Vertex Group", "将发根限制在头部碰撞网格的指定顶点组内"),
        ],
        default="AUTO",
    )
    scalp_mesh: PointerProperty(
        name="头皮网格",
        description="用于发根和曲线绑定的独立网格，需要 UV 图层",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )
    prefab_scalp_preset: EnumProperty(
        name="Prefab Scalp",
        description="Prefab scalp proportions used when fitting the editable binding surface",
        items=[
            ("AUTO", "Auto", "Blend anatomical proportions from the detected cranium"),
            ("REALISTIC", "Realistic", "Natural skull proportions and hairline"),
            ("ANIME", "Anime", "Rounder cranium and higher forehead arch"),
        ],
        default="AUTO",
    )
    scalp_vertex_group: StringProperty(
        name="头皮顶点组",
        description="三角面的三个顶点权重均至少为 0.5 时，该三角面可用于发根",
        default="",
    )
    scalp_flip_normals: BoolProperty(
        name="翻转头皮法线",
        description="反转解算器确定的头皮朝外方向",
        default=False,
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
        default=GroomConfig.front_axis,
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
        default=GroomConfig.points_per_strand,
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
    xgen_export_profile: EnumProperty(
        name="Maya XGen 模式",
        items=XGEN_EXPORT_PROFILES,
        default=XGEN_GUIDES,
    )
    xgen_scale_mode: EnumProperty(name="XGen 导出比例", items=XGEN_SCALE_MODES, default=XGEN_SCALE_SCENE)
    xgen_custom_scale_cm: FloatProperty(name="厘米 / 世界单位", default=100.0, min=1e-4, max=10000.0, precision=4)
    xgen_export_scalp: BoolProperty(
        name="导出绑定头皮 (_scalp.abc)",
        description="在同目录导出匹配 UV 与 Maya 坐标系的绑定头皮 PolyMesh Alembic",
        default=True,
    )
    xgen_export_maya_script: BoolProperty(
        name="生成 Maya 一键导入脚本 (.py)",
        description="在同目录生成相对路径 Maya Python 脚本，自动加载 AbcImport 与 XGen",
        default=True,
    )
    xgen_evaluate_modifiers: BoolProperty(
        name="包含 Finish 修改器展开",
        description="Interactive Groom 模式下导出 Finish 修改器求值后的完整子发",
        default=True,
    )
    xgen_guide_count: IntProperty(
        name="Classic 导发数量",
        description="Classic XGen 空间分层抽稀后的导向曲线数量（建议 150-500 根；设为 0 则导出全部导发）",
        default=DEFAULT_GUIDE_CAP,
        min=0,
        max=2000,
    )
    xgen_guide_cv_count: IntProperty(
        name="导发控制点数 (CV)",
        description="Classic XGen 每根导向曲线的弧长重采样控制点数（建议 8-12 点便于 Maya 手调；大于原点数时保持原样）",
        default=DEFAULT_GUIDE_CV_COUNT,
        min=4,
        max=32,
    )
    seed: IntProperty(
        name="随机种子",
        description="确定性随机种子，相同参数与种子保证 100% 一致结果",
        default=GroomConfig.seed,
        min=0,
        max=9999999,
    )

    volume_loft: FloatProperty(
        name="三维体积蓬松度",
        description="头皮至外轮廓之间的四层径向/局部厚度缩放倍率",
        default=GroomConfig.volume_loft,
        min=0.30,
        max=2.0,
        subtype="FACTOR",
    )
    scalp_inset_ratio: FloatProperty(
        name="头皮内缩比例",
        description="代理 UV 头皮相对内层发壳的内缩比例",
        default=GroomConfig.scalp_inset_ratio,
        min=0.002,
        max=0.080,
        precision=3,
    )
    head_clearance_mm: FloatProperty(
        name="头颈避让净空 (mm)",
        description="发丝相对头模或解剖头颈排斥场的最小安全净空（物理毫米）",
        default=GroomConfig.head_clearance_mm,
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
        default=GroomConfig.gn_density,
        min=0.05,
        max=1.0,
        subtype="FACTOR",
    )
    gn_radius_scale: FloatProperty(
        name="初始半径缩放",
        default=GroomConfig.gn_radius_scale,
        min=0.1,
        max=4.0,
    )
    gn_clump_factor: FloatProperty(
        name="初始聚拢强度",
        default=GroomConfig.gn_clump_factor,
        min=0.0,
        max=1.5,
        subtype="FACTOR",
    )
    gn_flyaway_strength: FloatProperty(
        name="初始碎发强度",
        default=GroomConfig.gn_flyaway_strength,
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
        default=GroomConfig.shader_mode,
    )
    hair_bsdf_model: EnumProperty(
        name="Cycles 毛发光学模型",
        description="选择 Cycles Principled Hair BSDF 光学散射模型（HUANG 可显著减弱深发与胡须的冷白塑料高光）",
        items=[
            ("CHIANG", "Chiang (默认通用)", "经典圆柱毛发散射模型，兼容全场景与柔和光照"),
            ("HUANG", "Huang (写实椭圆截面)", "椭圆截面物理散射模型，深发与胡须高光更自然、减少冷白塑料感"),
        ],
        default=GroomConfig.hair_bsdf_model,
    )
    under_scalp_root_cap: BoolProperty(
        name="羽化哑光发根底盖",
        description="绑定真实头模时，在发际线内侧渲染边缘平滑渐隐 (alpha→0) 的哑光发根底盖，消除分缝与稀疏发际线透出亮头皮",
        default=GroomConfig.under_scalp_root_cap,
    )
    root_color: FloatVectorProperty(
        name="发根颜色",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=GroomConfig.root_color,
    )
    mid_color: FloatVectorProperty(
        name="中段主色",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=GroomConfig.mid_color,
    )
    tip_color: FloatVectorProperty(
        name="发尾挑染色",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=GroomConfig.tip_color,
    )
    ombre_start: FloatProperty(
        name="挑染起始位置",
        default=GroomConfig.ombre_start,
        min=0.05,
        max=0.95,
        subtype="FACTOR",
    )
    ombre_softness: FloatProperty(
        name="渐变过渡柔和度",
        default=GroomConfig.ombre_softness,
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
        default=GroomConfig.melanin,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    melanin_redness: FloatProperty(
        name="红棕色调",
        default=GroomConfig.melanin_redness,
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
        default="AnyHair · 体积毛发",
    )
    card_collection_name: StringProperty(
        name="发片输出集合名称",
        default=CardConfig.collection_name,
    )
    card_style: EnumProperty(
        name="发片风格分支 (Beta)",
        description="Beta 发片流程：支持写实 Groom-to-Cards 多层发片（基于发丝流场自动聚类成片 + 梯度图集）或 VRoid 动漫闭合 3D 发束管",
        items=[
            ("ANIME", "动漫发束 (VRoid / VRM · Beta)", "Beta 动漫后端：生成闭合 4 面菱形 3D 发束管 + 全不透明渐变贴图，零 Alpha 排序穿帮，适配 VRM MToon / SpringBone"),
            ("REALISTIC", "写实发片 (Groom-to-Cards · Beta)", "Beta 写实后端：基于完整 Groom 发丝结果自动分层聚类为 2-3 列自适应多层发片，附带 16-20 格密度梯度图集与运动引导发"),
        ],
        default=CardConfig.style,
    )
    card_triangle_budget: IntProperty(
        name="发片三角面预算",
        description="目标发片/发束网格三角面总数（范围 5k–80k；推荐动漫 16k / 写实 25k–40k）",
        default=CardConfig.triangle_budget,
        min=5000,
        max=80000,
        soft_min=5000,
        soft_max=40000,
        step=1000,
    )
    card_atlas_resolution: EnumProperty(
        name="内置图集分辨率",
        description="内置程序化贴图集（BaseColor+Alpha / Normal / Data）的分辨率",
        items=[
            ("512", "512 (轻量 / VRoid 512×1024)", "快速预览与轻量导出"),
            ("1024", "1024 × 1024", "标准清晰度"),
            ("2048", "2048 × 2048", "高精近景贴图（推荐）"),
            ("4096", "4096 × 4096", "MetaHuman 级 4K 20 格梯度图集"),
        ],
        default=str(CardConfig.atlas_resolution),
    )
    card_external_atlas: StringProperty(
        name="外部发片图集（可选）",
        description="留空则自动生成内置 6 族发片贴图集；指定 RGBA 图片路径则改用外部图集",
        subtype="FILE_PATH",
        default=CardConfig.external_atlas_path,
    )
    card_alpha_mode: EnumProperty(
        name="透明裁剪模式",
        description="发片透明通道渲染与导出方式",
        items=[
            ("MASK", "镂空裁剪 (MASK)", "Blender 中使用柔化的内置发丝边缘，glTF 2.0 使用确定性的 Alpha Cutoff"),
            ("DITHERED", "柔边抖动 (Dithered)", "直接使用软 Alpha（EEVEE Dithered / Cycles 柔和边缘）"),
        ],
        default=CardConfig.alpha_mode,
    )
    card_alpha_cutoff: FloatProperty(
        name="Alpha 裁剪阈值",
        description="MASK 模式下判定不透明像素的 Alpha 阈值",
        default=CardConfig.alpha_cutoff,
        min=0.05,
        max=0.95,
        subtype="FACTOR",
    )
    card_color_mode: EnumProperty(
        name="发片着色模式",
        description="控制发片颜色来源（与 glTF COLOR_0 兼容）",
        items=[
            ("SOURCE_TINT", "源模型发色染色", "将发片图集明暗纹理与源网格采样的顶点色相乘"),
            ("ATLAS_ONLY", "仅图集原色", "直接使用图集 RGB（适合自带完整发色的外部贴图）"),
            ("CUSTOM_COLOR", "自定义发色染色", "使用下方自定义颜色与图集明暗纹理相乘"),
        ],
        default=CardConfig.color_mode,
    )
    card_custom_color: FloatVectorProperty(
        name="自定义发片颜色",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=CardConfig.custom_color,
    )
    card_roughness: FloatProperty(
        name="发片粗糙度",
        default=CardConfig.roughness,
        min=0.05,
        max=0.95,
        subtype="FACTOR",
    )
    card_normal_strength: FloatProperty(
        name="法向贴图强度",
        default=CardConfig.normal_strength,
        min=0.0,
        max=2.0,
    )
    hide_source_mesh: BoolProperty(name="生成后隐藏源发块", default=GroomConfig.hide_source_mesh)
    last_summary: StringProperty(
        name="最近生成摘要",
        default="",
    )

    max_macro_locks: IntProperty(name="Macro-lock limit (0 = adaptive)", default=GroomConfig.max_macro_locks, min=0, max=32768)
    thread_count: IntProperty(name="Solver threads (0 = automatic)", default=GroomConfig.thread_count, min=0, max=1024)
    depth_step_mm: FloatProperty(name="Curl depth step (mm)", default=GroomConfig.depth_step_mm, min=0.01)

    def to_card_config(self):
        return CardConfig(
            style=self.card_style,
            triangle_budget=int(self.card_triangle_budget),
            atlas_resolution=int(self.card_atlas_resolution),
            external_atlas_path=self.card_external_atlas.strip(),
            alpha_mode=self.card_alpha_mode,
            alpha_cutoff=float(self.card_alpha_cutoff),
            color_mode=self.card_color_mode,
            custom_color=tuple(float(c) for c in self.card_custom_color),
            roughness=float(self.card_roughness),
            normal_strength=float(self.card_normal_strength),
            seed=int(self.seed),
            collection_name=self.card_collection_name.strip() or CardConfig.collection_name,
        )

    def to_config(self) -> GroomConfig:
        return GroomConfig(
            groom_mode=self.groom_mode,
            hide_source_mesh=self.hide_source_mesh,
            hair_style_preset=self.hair_style_preset,
            hair_tip_taper=self.hair_tip_taper,
            hair_frizz_wave=self.hair_frizz_wave,
            hair_root_shadow=self.hair_root_shadow,
            hair_color_contrast=self.hair_color_contrast,
            hair_saturation=self.hair_saturation,
            hair_lock_variation=self.hair_lock_variation,
            facial_preset=self.facial_preset,
            facial_forward_axis=self.facial_forward_axis,
            facial_up_axis=self.facial_up_axis,
            facial_auto_scale=self.facial_auto_scale,
            facial_scale_mult=self.facial_scale_mult,
            facial_length_scale=self.facial_length_scale,
            facial_density_scale=self.facial_density_scale,
            facial_width_scale=self.facial_width_scale,
            facial_launch_angle_deg=self.facial_launch_angle_deg,
            facial_clump_strength=self.facial_clump_strength,
            facial_frizz_strength=self.facial_frizz_strength,
            facial_curl_strength=self.facial_curl_strength,
            facial_edge_feather=self.facial_edge_feather,
            facial_mouth_setback_mm=self.facial_mouth_setback_mm,
            facial_topology_mode=self.facial_topology_mode,
            facial_tip_taper=self.facial_tip_taper,
            facial_stray_amount=self.facial_stray_amount,
            facial_crevice_shadow=self.facial_crevice_shadow,
            facial_color_contrast=self.facial_color_contrast,
            facial_lock_variation=self.facial_lock_variation,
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
            hair_bsdf_model=self.hair_bsdf_model,
            under_scalp_root_cap=bool(self.under_scalp_root_cap),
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
            collection_name=self.collection_name.strip() or GroomConfig.collection_name,
        )


CLASSES = (AnyHairSettings,)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.any_hair = PointerProperty(type=AnyHairSettings)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "any_hair"):
        del bpy.types.Scene.any_hair
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
