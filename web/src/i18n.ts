export type Lang = 'zh' | 'en' | 'ja' | 'ko';

export const SUPPORTED_LANGS: readonly Lang[] = ['zh', 'en', 'ja', 'ko'] as const;

export function isLang(value: unknown): value is Lang {
  return value === 'zh' || value === 'en' || value === 'ja' || value === 'ko';
}

const LANG_TRIGGER_LABELS: Record<Lang, string> = {
  zh: '中文',
  en: 'EN',
  ja: '日本語',
  ko: '한국어',
};

const HTML_LANG_CODES: Record<Lang, string> = {
  zh: 'zh-CN',
  en: 'en',
  ja: 'ja',
  ko: 'ko',
};

const STORAGE_KEY = 'anyhair_lang';

const STRINGS = {
  zh: {
    'facial.trigger': '胡须解算',
    'facial.mode': '梳理模式',
    'hair.style': '头发风格预设',
    'hair.default': '默认 / 风格化',
    'hair.realisticFine': '写实细丝',
    'hair.tousled': '沧桑凌乱',
    'hair.lookdev': '实时头发微调',
    'hair.tipTaper': '发梢收尖',
    'hair.frizzWave': '自然微卷/凌乱',
    'hair.rootShadow': '发根内层暗影',
    'hair.colorContrast': '明暗反差',
    'hair.saturation': '饱和度',
    'hair.lockVariation': '发束色差层次',
    'facial.head': '头发',
    'facial.beard': '胡须 / 面部毛发',
    'mode.tabHead': '头发',
    'mode.tabFacial': '胡须',
    'mode.tabCards': '发片',
    'mode.expandTitle': '展开或收起求解参数',
    'facial.source': '毛发来源部件',
    'facial.all': '全部可见部件',
    'facial.base': '生长皮肤（可选）',
    'facial.none': '从来源推断',
    'facial.external': '已导入的头模',
    'facial.colliders': '碰撞部件（可多选）',
    'facial.pick': '选择单个来源部件后，可将其他部件用于碰撞。',
    'facial.preset': '胡须预设',
    'facial.stubble': '胡茬',
    'facial.scruffy': '重胡茬 / 短杂须',
    'facial.short': '短胡须',
    'facial.full': '浓密胡须',
    'facial.long': '长胡须',
    'facial.autoScale': '自动归一化比例',
    'facial.scale': '比例倍数',
    'facial.forward': '正面轴',
    'facial.up': '上方轴',
    'facial.topology': '拓扑模式',
    'facial.open': '开放薄壳',
    'facial.closed': '闭合体积',
    'facial.length': '长度倍数',
    'facial.density': '密度倍数',
    'facial.width': '粗细倍数',
    'facial.launch': '出射角 (°)',
    'facial.clump': '聚束',
    'facial.frizz': '毛躁',
    'facial.curl': '卷曲',
    'facial.feather': '边缘羽化',
    'facial.lookdev': '实时胡须微调',
    'facial.tipTaper': '发梢收尖',
    'facial.strayAmount': '轮廓翘须',
    'facial.creviceShadow': '根部缝隙暗影',
    'facial.colorContrast': '花白反差',
    'facial.lockVariation': '毛簇色块对比',
    'facial.mouth': '嘴部退距 (mm)',
    'facial.guides': '引导线',
    'facial.count': '渲染毛发',
    'facial.points': '每根控制点',
    'facial.solving': '正在解算面部毛发',
    'facial.missing': '当前 WASM 不支持面部毛发。请用 python build_wasm.py 重新构建并强制刷新。',
    'facial.preview': '原生曲线 · 无子发或晃动',
    // Document & Start Screen
    'landing.aria': '开始界面',
    'landing.hubTitle': '点击导入本地模型，或拖动/点击任意参考案例开始',
    'landing.hubAria': '导入或投放参考案例',
    'landing.githubTitle': '访问 GitHub 仓库',
    'landing.tripoTitle': '使用 Tripo 生成 AI 3D 发块模型（创作者邀请）',
    'lang.aria': '语言切换',
    'drop.hint': '松开以加载发块模型 (.glb / .gltf / .obj)',

    // Drawer header
    'drawer.title': '便当盒参数抽屉',
    'drawer.toRadial': '放射',
    'drawer.toRadialTitle': '切回 3D 放射环绕',
    'drawer.closeTitle': '收起抽屉',

    // Left 00: Home
    'home.kicker': 'HOME · 主页',
    'home.title': '返回主页',
    'home.tooltip': '聚合所有控件并散发返回开始主页',

    // Left 01: Samples
    'samples.kicker': 'SAMPLES · 案例',
    'samples.title': '切换案例',
    'samples.filterAria': '案例筛选',
    'samples.all': '全部',

    // Left 02: Status
    'status.kicker': 'STATUS · 状态',
    'status.title': '实时状态',
    'status.ready': 'WebGPU 就绪',
    'status.stateLabel': '状态',
    'status.engineLabel': '引擎',
    'status.fpsLabel': '实时帧率',
    'status.trisLabel': '源网格三角面',
    'status.vertsLabel': '顶点数',
    'status.solveStateLabel': '解算状态',
    'status.pendingSolve': '待解算',
    'status.renderedLabel': '渲染发丝',
    'status.guidesLabel': '导发数量',
    'status.timeLabel': '求解耗时',
    'status.frontFpsLabel': '正脸 / 帧率',

    // Left 03: Import
    'import.kicker': 'IMPORT · 导入',
    'import.title': '导入模型',
    'import.localLabel': '导入本地三维发块模型',
    'import.chooseFile': '选择 .glb / .gltf / .obj',
    'import.waiting': '待选择源网格',
    'import.waitingShort': '待选择模型',
    'import.headLabel': '可选：角色头模避让',
    'import.headBtn': '导入避让头模',
    'import.headClearTitle': '清除头模',
    'import.rotateUpTitle': '旋转模型 90°（OBJ 默认 Z 轴朝上，Y 轴朝上时点击一次）',
    'meshWarn.hairCards': '检测到发片或透明裁切薄片。头发模式会自动尝试 Hair-Card-to-Strands 条带寻根并生成发丝。（点击关闭）',
    'meshWarn.openSheets': '检测到大量开放薄片边界（非闭合实体）：发丝追踪在薄片断口处容易中断破碎。\n建议使用闭合实体发块模型，或先在 Blender 中实体化 / Voxel Remesh 后再导入。（点击关闭）',
    'meshWarn.lowPoly': '检测到低面数网格（< 2.5k 面）：表面流场与发束细节可能较粗糙。\n建议使用 1 万面以上的实体雕刻发块模型以获得丝滑效果。（点击关闭）',
    'meshWarn.fullBody': '检测到模型纵向比例较高，可能包含完整身体或头部。请尽量仅导出独立发块网格（可选单独上传头模用于避让），以防发丝错位。（点击关闭）',

    // Right 01: Finish
    'finish.kicker': '01 · FINISH',
    'finish.title': '实时造型',
    'finish.children': '子发倍率',
    'finish.density': '密度',
    'finish.shaping': '发丝微调',
    'finish.radius': '粗细倍率 Radius',
    'finish.clump': '聚束 Clump',
    'finish.flyaways': '碎发 Flyaways',

    // Right 02: Shader
    'shader.kicker': '02 · SHADER',
    'shader.title': '发丝着色',
    'shader.presetLabel': '材质着色预设',
    'shader.opt0': '源模型采样色 (Source Color)',
    'shader.opt4': '宝石蓝渐变 (Sapphire Blue)',
    'shader.opt1': '意式深棕琥珀 (Italian Dark Brown)',
    'shader.opt2': '香槟金 (Golden Champagne)',
    'shader.opt3': '自定义三段渐变 (Custom Ombre)',
    'shader.short0': '源采样色',
    'shader.short1': '意式深棕',
    'shader.short2': '香槟金',
    'shader.short3': '三段渐变',
    'shader.short4': '宝石蓝',
    'shader.root': '根部',
    'shader.mid': '中段',
    'shader.tip': '发梢',
    'shader.light': '主光',
    'shader.roughness': '粗糙',
    'shader.shadow': '体积自阴影 Shadow',
    'shader.selfAo': '发丝自遮蔽 Self-AO',
    'shader.cavity': 'Cavity 压暗',
    'shader.layers': '显示图层',
    'shader.showHair': '渲染发丝',
    'shader.showScalp': '哑光头皮',
    'shader.showSource': '原模线框',
    'shader.showGuides': '宏观导发',

    // Right 03: Physics
    'physics.kicker': '03 · PHYSICS',
    'physics.title': '物理晃动',
    'physics.sway': '旋转惯性晃动',
    'physics.shake': '甩头测试',
    'physics.reset': '重置姿态',
    'physics.inertia': '惯性',
    'physics.stiffness': '刚度',
    'physics.damping': '阻尼',
    'physics.wind': '微风',
    'physics.off': 'XPBD 已关闭',

    // Right 04: Export
    'export.kicker': '04 · EXPORT',
    'export.title': '导出资产',
    'export.label': 'UE / Blender Alembic 毛发与头皮',
    'export.fullAbc': '完整毛发 .abc',
    'export.guidesAbc': '仅导发 .abc',
    'export.scalpObj': '导出绑定头皮 .obj',
    'export.xgenLabel': 'Maya XGen (.abc + 头皮 + 一键导入脚本)',
    'export.xgenScale': 'Maya 导出比例',
    'export.xgenScene': '场景单位（米转厘米）',
    'export.xgenRaw': '原始厘米（1:1）',
    'export.xgenCalibrated': '按毛发校准',
    'export.xgenCustom': '自定义',
    'export.xgenUnit': '厘米/单位',
    'export.xgenPreview': '{scale} 厘米/单位 · 预计总高 {height} 厘米',
    'export.xgenWarning': '高度异常，请检查比例，试试原始厘米或按毛发校准。',
    'export.xgenInvalidCustom': '请输入大于零的有效数值，单位为厘米。',
    'export.xgenMissingCalibration': '缺少有效的校准数据，请重新解算毛发或选择其他比例。',
    'export.xgenGuides': 'XGen 导发 .zip',
    'export.xgenInteractive': 'XGen 交互毛发 .zip',
    'export.pending': '待解算生成',

    // Bottom Solver
    'solver.spec': 'WASM C++20 规格',
    'solver.presetLight': '轻量 20k',
    'solver.presetStd': '标准 42k',
    'solver.presetHero': '影视 64k',
    'solver.strands': '发丝',
    'solver.points': '点数',
    'solver.front': '正脸朝向',
    'solver.auto': 'Auto 自动',
    'solver.parting': '发缝模式',
    'solver.partCenter': '中分',
    'solver.partLeft': '左偏分',
    'solver.partRight': '右偏分',
    'solver.partWhorl': '发旋',
    'solver.flow': '流场精度',
    'solver.threads': 'CPU 多线程',
    'solver.threadAuto': '自动最优',
    'solver.threadMax': '满核极限',
    'solver.threadHalf': '均衡半核',
    'solver.threadSingle': '单线程 (1T)',
    'solver.loft': '体积蓬松 Loft',
    'cards.mode': '发片 (Beta)',
    'cards.trigger': '发片解算',
    'cards.finishTitle': '发片材质',
    'cards.shaderTitle': '发片着色',
    'cards.a2c': '柔边 A2C',
    'cards.tubes': '实体管',
    'cards.opaque': '不透明材质',
    'cards.opaqueHint': '使用几何轮廓，在着色面板调整颜色与粗糙度。',
    'cards.beta': 'Beta · 发片与贴图支持 GLB / PNG 导出',
    'cards.style': '发片风格',
    'cards.realistic': '写实分层发片',
    'cards.anime': '二次元实体管',
    'cards.atlasSize': '贴图集分辨率',
    'cards.budget': '三角面预算',
    'cards.alpha': '透明模式',
    'cards.mask': 'Mask 裁切',
    'cards.blend': 'Blend 混合',
    'cards.cutoff': '裁切阈值 Cutoff',
    'cards.normal': '法线强度 Normal',
    'cards.show': '渲染发片',
    'cards.export': '发片与贴图集',
    'cards.glb': '导出发片 .glb',
    'cards.png': '导出贴图 .png',
    'cards.plane': '贴图通道',
    'cards.albedo': '颜色与透明度',
    'cards.normalFlow': '法线与流向',
    'cards.attributes': '发丝属性与深度',
    'cards.generate': '生成发片',
    'cards.regen': '重新生成发片',
    'cards.solving': '正在求解发片…',
    'cards.upload': '正在上传发片预览…',
    'cards.count': '发片',
    'cards.triangles': '输出三角面',
    'cards.noAtlas': '未烘焙',
    'cards.reduced': '低于目标密度',
    'cards.rejected': '已跳过退化发片',
    'cards.strips': '发片条带',
    'cards.alphaStrips': '透明裁切条带',
    'solver.confirm': '确认生成毛发',
    'solver.regen': '重新生成毛发',
    'solver.trigger': '发丝解算',
    'solver.doneBadge': '完成',
    'solver.solving': '求解中...',
    'solver.stage1': '网格拓扑与颅骨拟合',
    'solver.stage2': '表面流场与发簇特征提取',
    'solver.stage3': '测地路径与立体发丝追踪',
    'solver.stage4': '精度后处理与发束轮廓贴合',
    'solver.stage5': '体积发丝烘培与曲线组装',

    // Top GitHub & Tripo
    'github.title': '访问 GitHub 仓库',
    'tripo.title': '使用 Tripo 生成 AI 3D 发块模型（创作者邀请）',
  },
  en: {
    'facial.trigger': 'Solve Beard',
    'facial.mode': 'Groom Mode',
    'hair.style': 'Head Hair Style',
    'hair.default': 'Stylized / Default',
    'hair.realisticFine': 'Realistic Fine',
    'hair.tousled': 'Tousled / Weathered',
    'hair.lookdev': 'Head Hair Look-Dev (Live)',
    'hair.tipTaper': 'Tip Taper',
    'hair.frizzWave': 'Frizz / Wave',
    'hair.rootShadow': 'Root Shadow',
    'hair.colorContrast': 'Color Contrast',
    'hair.saturation': 'Saturation',
    'hair.lockVariation': 'Lock Variation',
    'facial.head': 'Head Hair',
    'facial.beard': 'Beard / Facial Hair',
    'mode.tabHead': 'Head Hair',
    'mode.tabFacial': 'Facial',
    'mode.tabCards': 'Cards',
    'mode.expandTitle': 'Toggle solver parameters',
    'facial.source': 'Source part',
    'facial.all': 'All visible parts',
    'facial.base': 'Root skin (optional)',
    'facial.none': 'Infer from source',
    'facial.external': 'Imported head mesh',
    'facial.colliders': 'Collision parts (optional)',
    'facial.pick': 'Choose one source to use other parts for collision.',
    'facial.preset': 'Facial Preset',
    'facial.stubble': 'Stubble',
    'facial.scruffy': 'Heavy Stubble / Scruffy',
    'facial.short': 'Short Beard',
    'facial.full': 'Full Beard',
    'facial.long': 'Long Beard',
    'facial.autoScale': 'Auto Scale',
    'facial.scale': 'Scale Multiplier',
    'facial.forward': 'Forward Axis',
    'facial.up': 'Up Axis',
    'facial.topology': 'Topology Mode',
    'facial.open': 'Open Shell',
    'facial.closed': 'Closed Volume',
    'facial.length': 'Length ×',
    'facial.density': 'Density ×',
    'facial.width': 'Width ×',
    'facial.launch': 'Launch Angle (°)',
    'facial.clump': 'Clump',
    'facial.frizz': 'Frizz',
    'facial.curl': 'Curl',
    'facial.feather': 'Edge Feather',
    'facial.lookdev': 'Facial Look-Dev (Live)',
    'facial.tipTaper': 'Tip Taper',
    'facial.strayAmount': 'Stray Amount',
    'facial.creviceShadow': 'Crevice Shadow',
    'facial.colorContrast': 'Color Contrast',
    'facial.lockVariation': 'Lock Variation',
    'facial.mouth': 'Mouth Setback (mm)',
    'facial.guides': 'Guides',
    'facial.count': 'Render Strands',
    'facial.points': 'CVs per Strand',
    'facial.solving': 'Solving facial hair',
    'facial.missing': 'This WASM bundle lacks facial hair support. Rebuild with python build_wasm.py and hard-refresh.',
    'facial.preview': 'Native curves · No children or sway',
    // Document & Start Screen
    'landing.aria': 'Start Screen',
    'landing.hubTitle': 'Click to import a local mesh, or drag/click any sample to start',
    'landing.hubAria': 'Import local mesh or drop a sample',
    'landing.githubTitle': 'Open GitHub Repository',
    'landing.tripoTitle': 'Generate AI 3D Hair Meshes with Tripo (Creator Invite)',
    'lang.aria': 'Language Switcher',
    'drop.hint': 'Drop to load hair mesh (.glb / .gltf / .obj)',

    // Drawer header
    'drawer.title': 'Bento Inspector',
    'drawer.toRadial': 'Radial',
    'drawer.toRadialTitle': 'Switch back to 3D Radial Layout',
    'drawer.closeTitle': 'Close Drawer',

    // Left 00: Home
    'home.kicker': 'HOME',
    'home.title': 'Back Home',
    'home.tooltip': 'Return to the Start Screen gallery',

    // Left 01: Samples
    'samples.kicker': 'SAMPLES',
    'samples.title': 'Sample Gallery',
    'samples.filterAria': 'Filter Samples',
    'samples.all': 'All',

    // Left 02: Status
    'status.kicker': 'STATUS',
    'status.title': 'Live Telemetry',
    'status.ready': 'WebGPU Ready',
    'status.stateLabel': 'State',
    'status.engineLabel': 'Engine',
    'status.fpsLabel': 'Frame Rate',
    'status.trisLabel': 'Source Triangles',
    'status.vertsLabel': 'Vertices',
    'status.solveStateLabel': 'Solver',
    'status.pendingSolve': 'Ready',
    'status.renderedLabel': 'Rendered',
    'status.guidesLabel': 'Guides',
    'status.timeLabel': 'Solve Time',
    'status.frontFpsLabel': 'Front / FPS',

    // Left 03: Import
    'import.kicker': 'IMPORT',
    'import.title': 'Import Mesh',
    'import.localLabel': 'Import Local 3D Hair Mesh',
    'import.chooseFile': 'Choose .glb / .gltf / .obj',
    'import.waiting': 'No mesh loaded yet',
    'import.waitingShort': 'No mesh',
    'import.headLabel': 'Optional: Head Collision Mesh',
    'import.headBtn': 'Import Head Mesh',
    'import.headClearTitle': 'Clear head mesh',
    'import.rotateUpTitle': 'Rotate mesh 90° (OBJ defaults to Z-up; click once for Y-up OBJ)',
    'meshWarn.hairCards': 'Hair-card or alpha-cutout sheets detected. Head Hair automatically tries Hair-Card-to-Strands strip rooting on these meshes. (Click to dismiss)',
    'meshWarn.openSheets': 'High open-boundary thin-sheet mesh detected: strand tracing breaks across disconnected sheet edges.\nUse a solid closed hair mesh, or solidify / Voxel Remesh in Blender first. (Click to dismiss)',
    'meshWarn.lowPoly': 'Very low-poly mesh (< 2.5k tris) detected: surface flow and lock detail may look coarse.\nA 10k+ sculpted solid hair mesh is recommended for smooth results. (Click to dismiss)',
    'meshWarn.fullBody': 'Tall full-body aspect ratio detected: please upload an isolated hair mesh (and optionally load the head mesh separately for collision avoidance). (Click to dismiss)',

    // Right 01: Finish
    'finish.kicker': '01 · FINISH',
    'finish.title': 'Hair Grooming',
    'finish.children': 'Children',
    'finish.density': 'Density',
    'finish.shaping': 'Strand Shaping',
    'finish.radius': 'Radius Scale',
    'finish.clump': 'Clump',
    'finish.flyaways': 'Flyaways',

    // Right 02: Shader
    'shader.kicker': '02 · SHADER',
    'shader.title': 'Hair Shading',
    'shader.presetLabel': 'Shading Preset',
    'shader.opt0': 'Source Color',
    'shader.opt4': 'Sapphire Blue',
    'shader.opt1': 'Italian Dark Brown',
    'shader.opt2': 'Golden Champagne',
    'shader.opt3': 'Custom Ombre',
    'shader.short0': 'Source',
    'shader.short1': 'Dark Brown',
    'shader.short2': 'Champagne',
    'shader.short3': 'Ombre',
    'shader.short4': 'Sapphire',
    'shader.root': 'Root',
    'shader.mid': 'Mid',
    'shader.tip': 'Tip',
    'shader.light': 'Key Light',
    'shader.roughness': 'Roughness',
    'shader.shadow': 'Self-Shadow',
    'shader.selfAo': 'Self-AO',
    'shader.cavity': 'Cavity Darken',
    'shader.layers': 'Display Layers',
    'shader.showHair': 'Hair Strands',
    'shader.showScalp': 'Matte Scalp',
    'shader.showSource': 'Wireframe',
    'shader.showGuides': 'Macro Guides',

    // Right 03: Physics
    'physics.kicker': '03 · PHYSICS',
    'physics.title': 'Hair Physics',
    'physics.sway': 'Inertial Sway',
    'physics.shake': 'Head Shake',
    'physics.reset': 'Reset Pose',
    'physics.inertia': 'Inertia',
    'physics.stiffness': 'Stiffness',
    'physics.damping': 'Damping',
    'physics.wind': 'Wind',
    'physics.off': 'XPBD Off',

    // Right 04: Export
    'export.kicker': '04 · EXPORT',
    'export.title': 'Export Assets',
    'export.label': 'UE / Blender Alembic & Scalp',
    'export.fullAbc': 'Full Groom .abc',
    'export.guidesAbc': 'Guides Only .abc',
    'export.scalpObj': 'Export Scalp .obj',
    'export.xgenLabel': 'Maya XGen (.abc + Scalp + Loader .py)',
    'export.xgenScale': 'Maya export scale',
    'export.xgenScene': 'Scene units (m to cm)',
    'export.xgenRaw': 'Raw cm (1:1)',
    'export.xgenCalibrated': 'Groom calibration',
    'export.xgenCustom': 'Custom',
    'export.xgenUnit': 'cm/unit',
    'export.xgenPreview': '{scale} cm/unit · Est. height {height} cm',
    'export.xgenWarning': 'Unusual height. Check the scale or try Raw cm or Groom calibration.',
    'export.xgenInvalidCustom': 'Enter a valid number greater than zero in cm per unit.',
    'export.xgenMissingCalibration': 'No valid calibration. Solve the groom again or choose another scale.',
    'export.xgenGuides': 'XGen Guides .zip',
    'export.xgenInteractive': 'XGen Interactive .zip',
    'export.pending': 'Ready to solve',

    // Bottom Solver
    'solver.spec': 'WASM C++20 Solver',
    'solver.presetLight': 'Light 20k',
    'solver.presetStd': 'Standard 42k',
    'solver.presetHero': 'Hero 64k',
    'solver.strands': 'Strands',
    'solver.points': 'Points',
    'solver.front': 'Front Axis',
    'solver.auto': 'Auto',
    'solver.parting': 'Parting',
    'solver.partCenter': 'Center',
    'solver.partLeft': 'Left',
    'solver.partRight': 'Right',
    'solver.partWhorl': 'Whorl',
    'solver.flow': 'Flow Grid',
    'solver.threads': 'CPU Threads',
    'solver.threadAuto': 'Auto',
    'solver.threadMax': 'Max Cores',
    'solver.threadHalf': 'Balanced',
    'solver.threadSingle': 'Single (1T)',
    'solver.loft': 'Volume Loft',
    'cards.mode': 'Hair Cards (Beta)',
    'cards.trigger': 'Hair Cards',
    'cards.finishTitle': 'Card Finish',
    'cards.shaderTitle': 'Card Shading',
    'cards.a2c': 'Soft edges · A2C',
    'cards.tubes': 'Tubes',
    'cards.opaque': 'Solid surface',
    'cards.opaqueHint': 'Geometry defines the edges. Adjust color and roughness in Shader.',
    'cards.beta': 'Beta · Cards and atlases · GLB / PNG',
    'cards.style': 'Card Style',
    'cards.realistic': 'Realistic Cards',
    'cards.anime': 'Anime Tubes',
    'cards.atlasSize': 'Atlas Resolution',
    'cards.budget': 'Triangle Budget',
    'cards.alpha': 'Alpha Mode',
    'cards.mask': 'Mask',
    'cards.blend': 'Blend',
    'cards.cutoff': 'Alpha Cutoff',
    'cards.normal': 'Normal Strength',
    'cards.show': 'Hair Cards',
    'cards.export': 'Hair Cards & Atlas',
    'cards.glb': 'Export Cards .glb',
    'cards.png': 'Export Atlas .png',
    'cards.plane': 'Atlas Plane',
    'cards.albedo': 'Albedo & Alpha',
    'cards.normalFlow': 'Normal & Flow',
    'cards.attributes': 'Fiber Attributes & Depth',
    'cards.generate': 'Generate Cards',
    'cards.regen': 'Re-generate Cards',
    'cards.solving': 'Solving hair cards…',
    'cards.upload': 'Uploading cards preview…',
    'cards.count': 'Cards',
    'cards.triangles': 'Output Triangles',
    'cards.noAtlas': 'Not baked',
    'cards.reduced': 'Reduced density',
    'cards.rejected': 'Degenerate rails omitted',
    'cards.strips': 'Hair-card strips',
    'cards.alphaStrips': 'Alpha-cutout strips',
    'solver.confirm': 'Generate Groom',
    'solver.regen': 'Re-generate Groom',
    'solver.trigger': 'Solve Hair',
    'solver.doneBadge': 'Done',
    'solver.solving': 'Solving...',
    'solver.stage1': 'Mesh Topology & Skull Fit',
    'solver.stage2': 'Surface Flow & Clump Features',
    'solver.stage3': 'Geodesic Path & Strand Tracing',
    'solver.stage4': 'Precision Post-Pass & Contour Fit',
    'solver.stage5': 'Strand Baking & GPU Assembly',

    // Top GitHub & Tripo
    'github.title': 'Open GitHub Repository',
    'tripo.title': 'Generate AI 3D Hair Meshes with Tripo (Creator Invite)',
  },
  ja: {
    'facial.trigger': 'ヒゲ生成',
    'facial.mode': 'グルームモード',
    'hair.style': 'ヘアスタイルプリセット',
    'hair.default': 'デフォルト / スタイライズド',
    'hair.realisticFine': 'リアル細毛',
    'hair.tousled': '無造作 / ウェザード',
    'hair.lookdev': 'リアルタイム調整',
    'hair.tipTaper': '毛先テーパー',
    'hair.frizzWave': 'うねり / 乱れ',
    'hair.rootShadow': '根元シャドウ',
    'hair.colorContrast': '明暗コントラスト',
    'hair.saturation': '彩度',
    'hair.lockVariation': '毛束の色差',
    'facial.head': '頭髪',
    'facial.beard': 'ヒゲ / フェイシャル',
    'mode.tabHead': '頭髪',
    'mode.tabFacial': 'ヒゲ',
    'mode.tabCards': 'ヘアカード',
    'mode.expandTitle': 'パラメータパネルを開閉',
    'facial.source': 'ソースパーツ',
    'facial.all': '表示中の全パーツ',
    'facial.base': '生え際スキン（任意）',
    'facial.none': 'ソースから推定',
    'facial.external': '読込済み頭部メッシュ',
    'facial.colliders': '衝突パーツ（複数選択可）',
    'facial.pick': '単一のソースを選択すると、他のパーツを衝突判定に使用できます。',
    'facial.preset': 'ヒゲプリセット',
    'facial.stubble': '無精ヒゲ',
    'facial.scruffy': '濃い無精ヒゲ / 短雑ヒゲ',
    'facial.short': 'ショートビアード',
    'facial.full': 'フルビアード',
    'facial.long': 'ロングビアード',
    'facial.autoScale': '自動スケール正規化',
    'facial.scale': 'スケール倍率',
    'facial.forward': '正面軸',
    'facial.up': '上方向軸',
    'facial.topology': 'トポロジモード',
    'facial.open': 'オープンシェル',
    'facial.closed': 'クローズドボリューム',
    'facial.length': '長さ倍率',
    'facial.density': '密度倍率',
    'facial.width': '太さ倍率',
    'facial.launch': '生え角度 (°)',
    'facial.clump': '束感',
    'facial.frizz': 'チリつき',
    'facial.curl': 'カール',
    'facial.feather': '境界フェザー',
    'facial.lookdev': 'リアルタイムヒゲ調整',
    'facial.tipTaper': '毛先テーパー',
    'facial.strayAmount': '飛び出し毛',
    'facial.creviceShadow': '根元すき間陰影',
    'facial.colorContrast': '白髪コントラスト',
    'facial.lockVariation': '毛束の色ムラ',
    'facial.mouth': '口元オフセット (mm)',
    'facial.guides': 'ガイド数',
    'facial.count': 'レンダリング毛数',
    'facial.points': '制御点数 / 本',
    'facial.solving': 'フェイシャルグルームを計算中',
    'facial.missing': '現在の WASM はフェイシャル非対応です。python build_wasm.py で再ビルドして再読み込みしてください。',
    'facial.preview': 'ネイティブ曲線 · 子毛/物理なし',
    // Document & Start Screen
    'landing.aria': 'スタート画面',
    'landing.hubTitle': 'クリックしてローカルモデルを読み込むか、サンプルをドラッグ/クリックして開始',
    'landing.hubAria': 'モデルを読み込むかサンプルをドロップ',
    'landing.githubTitle': 'GitHub リポジトリを開く',
    'landing.tripoTitle': 'Tripo で AI 3D ヘアモデルを生成（クリエイター招待）',
    'lang.aria': '言語切替',
    'drop.hint': 'ドロップしてヘアモデルを読み込む (.glb / .gltf / .obj)',

    // Drawer header
    'drawer.title': 'Bento インスペクタ',
    'drawer.toRadial': '放射配置',
    'drawer.toRadialTitle': '3D 放射レイアウトに戻す',
    'drawer.closeTitle': 'ドロワーを閉じる',

    // Left 00: Home
    'home.kicker': 'HOME · ホーム',
    'home.title': 'ホームへ戻る',
    'home.tooltip': 'スタート画面のギャラリーへ戻る',

    // Left 01: Samples
    'samples.kicker': 'SAMPLES · 作例',
    'samples.title': 'サンプル切替',
    'samples.filterAria': 'サンプル絞り込み',
    'samples.all': 'すべて',

    // Left 02: Status
    'status.kicker': 'STATUS · 状態',
    'status.title': 'リアルタイム状態',
    'status.ready': 'WebGPU 準備完了',
    'status.stateLabel': '状態',
    'status.engineLabel': 'エンジン',
    'status.fpsLabel': 'フレームレート',
    'status.trisLabel': 'ソース三角形数',
    'status.vertsLabel': '頂点数',
    'status.solveStateLabel': '計算状態',
    'status.pendingSolve': '計算待機中',
    'status.renderedLabel': '表示本数',
    'status.guidesLabel': 'ガイド本数',
    'status.timeLabel': '計算時間',
    'status.frontFpsLabel': '正面 / FPS',

    // Left 03: Import
    'import.kicker': 'IMPORT · 読込',
    'import.title': 'モデル読込',
    'import.localLabel': 'ローカル 3D ヘアモデルを読込',
    'import.chooseFile': '.glb / .gltf / .obj を選択',
    'import.waiting': 'モデル未選択',
    'import.waitingShort': '未選択',
    'import.headLabel': '任意：頭部コリジョンメッシュ',
    'import.headBtn': '頭部モデルを読込',
    'import.headClearTitle': '頭部モデルを解除',
    'import.rotateUpTitle': 'モデルを 90° 回転（OBJ は既定で Z-up、Y-up の場合は 1 回クリック）',
    'meshWarn.hairCards': 'ヘアカードまたは透過抜きシートを検出しました。頭髪モードでは Hair-Card-to-Strands 条帯ルート生成を自動で試行します。（クリックで閉じる）',
    'meshWarn.openSheets': '多数のオープン境界（非閉ソリッド）を検出しました。薄片の切れ目で毛流れ追跡が途切れる場合があります。\n閉じたソリッドモデルを使用するか、Blender でソリッド化 / Voxel Remesh してから読み込んでください。（クリックで閉じる）',
    'meshWarn.lowPoly': '低ポリゴンメッシュ（2.5k 面未満）を検出しました。毛流れや毛束のディテールが粗くなる場合があります。\n滑らかな結果には 1 万面以上のソリッドヘアモデルを推奨します。（クリックで閉じる）',
    'meshWarn.fullBody': '縦長の全身比率を検出しました。髪以外のボディや頭部が混在している可能性があります。髪のみのメッシュを書き出して読み込んでください。（クリックで閉じる）',

    // Right 01: Finish
    'finish.kicker': '01 · FINISH',
    'finish.title': 'リアルタイム造形',
    'finish.children': '子毛倍率',
    'finish.density': '密度',
    'finish.shaping': '毛束微調整',
    'finish.radius': '太さ倍率 Radius',
    'finish.clump': '束感 Clump',
    'finish.flyaways': 'アホ毛 Flyaways',

    // Right 02: Shader
    'shader.kicker': '02 · SHADER',
    'shader.title': 'ヘアシェーディング',
    'shader.presetLabel': 'シェーダー設定',
    'shader.opt0': '元モデルの色 (Source Color)',
    'shader.opt4': 'サファイアブルー (Sapphire Blue)',
    'shader.opt1': 'イタリアンダークブラウン (Dark Brown)',
    'shader.opt2': 'シャンパンゴールド (Golden Champagne)',
    'shader.opt3': 'カスタム 3 色グラデーション (Ombre)',
    'shader.short0': '元モデル色',
    'shader.short1': 'ダークブラウン',
    'shader.short2': 'シャンパン金',
    'shader.short3': 'グラデーション',
    'shader.short4': 'サファイア青',
    'shader.root': '根元',
    'shader.mid': '中間',
    'shader.tip': '毛先',
    'shader.light': '主光源',
    'shader.roughness': '粗さ',
    'shader.shadow': 'セルフシャドウ',
    'shader.selfAo': '自己遮蔽 Self-AO',
    'shader.cavity': 'Cavity 陰影',
    'shader.layers': '表示レイヤー',
    'shader.showHair': 'ヘア表示',
    'shader.showScalp': 'マット頭皮',
    'shader.showSource': 'ワイヤーフレーム',
    'shader.showGuides': 'マクロガイド',

    // Right 03: Physics
    'physics.kicker': '03 · PHYSICS',
    'physics.title': '物理揺れ',
    'physics.sway': '回転慣性スウェイ',
    'physics.shake': '首振りテスト',
    'physics.reset': '姿勢リセット',
    'physics.inertia': '慣性',
    'physics.stiffness': '剛性',
    'physics.damping': '減衰',
    'physics.wind': '風力',
    'physics.off': 'XPBD オフ',

    // Right 04: Export
    'export.kicker': '04 · EXPORT',
    'export.title': 'アセット出力',
    'export.label': 'UE / Blender Alembic & 頭皮',
    'export.fullAbc': 'フルグルーム .abc',
    'export.guidesAbc': 'ガイドのみ .abc',
    'export.scalpObj': 'バインド頭皮 .obj',
    'export.xgenLabel': 'Maya XGen (.abc + 頭皮 + 自動読込 .py)',
    'export.xgenScale': 'Maya 書き出し倍率',
    'export.xgenScene': 'シーン単位（m → cm）',
    'export.xgenRaw': 'cm のまま（1:1）',
    'export.xgenCalibrated': 'グルームの実寸に合わせる',
    'export.xgenCustom': 'カスタム',
    'export.xgenUnit': 'cm / 単位',
    'export.xgenPreview': '{scale} cm / 単位 · 推定全高 {height} cm',
    'export.xgenWarning': '全高が通常の範囲外です。「cm のまま」または「グルームの実寸に合わせる」をお試しください。',
    'export.xgenInvalidCustom': '1 単位あたりの cm を 0 より大きい数値で入力してください。',
    'export.xgenMissingCalibration': '有効な補正データがありません。グルームを再計算するか、別の倍率を選んでください。',
    'export.xgenGuides': 'XGen ガイド .zip',
    'export.xgenInteractive': 'XGen インタラクティブ .zip',
    'export.pending': '計算待ち',

    // Bottom Solver
    'solver.spec': 'WASM C++20 プリセット',
    'solver.presetLight': '軽量 20k',
    'solver.presetStd': '標準 42k',
    'solver.presetHero': 'シネマ 64k',
    'solver.strands': '本数',
    'solver.points': '制御点',
    'solver.front': '正面軸',
    'solver.auto': 'Auto 自動',
    'solver.parting': '分け目',
    'solver.partCenter': 'センター',
    'solver.partLeft': '左分け',
    'solver.partRight': '右分け',
    'solver.partWhorl': 'つむじ',
    'solver.flow': 'フロー精度',
    'solver.threads': 'CPU スレッド',
    'solver.threadAuto': '自動最適',
    'solver.threadMax': '最大コア',
    'solver.threadHalf': 'バランス',
    'solver.threadSingle': 'シングル (1T)',
    'solver.loft': 'ボリューム Loft',
    'cards.mode': 'ヘアカード (Beta)',
    'cards.trigger': 'ヘアカード',
    'cards.finishTitle': 'カード質感',
    'cards.shaderTitle': 'カード着色',
    'cards.a2c': 'ソフトエッジ · A2C',
    'cards.tubes': 'チューブ',
    'cards.opaque': '不透明サーフェス',
    'cards.opaqueHint': 'ジオメトリで輪郭を構成します。色と粗さはシェーダーで調整できます。',
    'cards.beta': 'Beta · ヘアカード & アトラス · GLB / PNG',
    'cards.style': 'カードスタイル',
    'cards.realistic': 'リアル多層カード',
    'cards.anime': 'アニメ立体チューブ',
    'cards.atlasSize': 'アトラス解像度',
    'cards.budget': '三角形予算',
    'cards.alpha': '透過モード',
    'cards.mask': 'Mask 抜き',
    'cards.blend': 'Blend 合成',
    'cards.cutoff': 'カットオフ Cutoff',
    'cards.normal': '法線強度 Normal',
    'cards.show': 'ヘアカード表示',
    'cards.export': 'ヘアカード & アトラス',
    'cards.glb': 'カード出力 .glb',
    'cards.png': 'アトラス出力 .png',
    'cards.plane': 'マップチャンネル',
    'cards.albedo': 'カラー & アルファ',
    'cards.normalFlow': '法線 & フロー',
    'cards.attributes': '繊維属性 & 深度',
    'cards.generate': 'ヘアカード生成',
    'cards.regen': 'ヘアカード再生成',
    'cards.solving': 'ヘアカードを計算中…',
    'cards.upload': 'プレビューをアップロード中…',
    'cards.count': '枚',
    'cards.triangles': '出力三角形数',
    'cards.noAtlas': '未ベイク',
    'cards.reduced': '目標密度未満',
    'cards.rejected': '退化カード除外',
    'cards.strips': 'カード帯検出',
    'cards.alphaStrips': '透過抜き帯',
    'solver.confirm': 'ヘアを生成',
    'solver.regen': 'ヘアを再生成',
    'solver.trigger': 'ヘア計算',
    'solver.doneBadge': '完了',
    'solver.solving': '計算中...',
    'solver.stage1': 'メッシュ解析と頭蓋フィット',
    'solver.stage2': '表面フローと毛束特徴抽出',
    'solver.stage3': '測地パスと立体ストランド追跡',
    'solver.stage4': '精密ポストパスと輪郭フィット',
    'solver.stage5': 'ストランドベイクと GPU 構築',

    // Top GitHub & Tripo
    'github.title': 'GitHub リポジトリを開く',
    'tripo.title': 'Tripo で AI 3D ヘアモデルを生成（クリエイター招待）',
  },
  ko: {
    'facial.trigger': '수염 생성',
    'facial.mode': '그룸 모드',
    'hair.style': '헤어 스타일 프리셋',
    'hair.default': '기본 / 스타일라이즈드',
    'hair.realisticFine': '실사 세밀모',
    'hair.tousled': '거친 내추럴 / 헝클어짐',
    'hair.lookdev': '실시간 헤어 미세조정',
    'hair.tipTaper': '모발 끝 가늘기',
    'hair.frizzWave': '자연 웨이브 / 잔머리',
    'hair.rootShadow': '모근 안쪽 그림자',
    'hair.colorContrast': '명암 대비',
    'hair.saturation': '채도',
    'hair.lockVariation': '모발 다발 색차',
    'facial.head': '머리털',
    'facial.beard': '수염 / 안면 모발',
    'mode.tabHead': '헤어',
    'mode.tabFacial': '수염',
    'mode.tabCards': '카드',
    'mode.expandTitle': '파라미터 패널 열기/닫기',
    'facial.source': '소스 파츠',
    'facial.all': '표시된 모든 파츠',
    'facial.base': '모근 피부 (선택)',
    'facial.none': '소스에서 자동 추정',
    'facial.external': '가져온 두상 메시',
    'facial.colliders': '충돌 파츠 (다중 선택)',
    'facial.pick': '단일 소스를 선택하면 나머지 파츠를 충돌체로 사용할 수 있습니다.',
    'facial.preset': '수염 프리셋',
    'facial.stubble': '짧은 수염 자국',
    'facial.scruffy': '짙은 잔수염 / 거친 단수염',
    'facial.short': '짧은 턱수염',
    'facial.full': '풍성한 턱수염',
    'facial.long': '긴 턱수염',
    'facial.autoScale': '자동 스케일 정규화',
    'facial.scale': '스케일 배율',
    'facial.forward': '정면 축',
    'facial.up': '상단 축',
    'facial.topology': '토폴로지 모드',
    'facial.open': '오픈 셸',
    'facial.closed': '닫힌 볼륨',
    'facial.length': '길이 배율',
    'facial.density': '밀도 배율',
    'facial.width': '굵기 배율',
    'facial.launch': '모근 출사각 (°)',
    'facial.clump': '뭉침',
    'facial.frizz': '곱슬/부스스함',
    'facial.curl': '컬',
    'facial.feather': '가장자리 페더링',
    'facial.lookdev': '실시간 수염 미세조정',
    'facial.tipTaper': '끝 가늘기',
    'facial.strayAmount': '외곽 잔수염',
    'facial.creviceShadow': '모근 틈새 음영',
    'facial.colorContrast': '명암 대비',
    'facial.lockVariation': '다발 색상 대비',
    'facial.mouth': '입 주변 간격 (mm)',
    'facial.guides': '가이드 수',
    'facial.count': '렌더 모발 수',
    'facial.points': '가닥당 제어점',
    'facial.solving': '안면 모발 계산 중',
    'facial.missing': '현재 WASM은 안면 모발을 지원하지 않습니다. python build_wasm.py로 다시 빌드 후 새로고침하세요.',
    'facial.preview': '네이티브 커브 · 자식모/물리 없음',
    // Document & Start Screen
    'landing.aria': '시작 화면',
    'landing.hubTitle': '클릭하여 로컬 모델 불러오기 또는 샘플 드래그/클릭으로 시작',
    'landing.hubAria': '로컬 모델 가져오기 또는 샘플 드롭',
    'landing.githubTitle': 'GitHub 저장소 열기',
    'landing.tripoTitle': 'Tripo로 AI 3D 헤어 모델 생성 (크리에이터 초대)',
    'lang.aria': '언어 전환',
    'drop.hint': '여기에 놓아 헤어 모델 불러오기 (.glb / .gltf / .obj)',

    // Drawer header
    'drawer.title': 'Bento 파라미터 서랍',
    'drawer.toRadial': '방사형',
    'drawer.toRadialTitle': '3D 방사형 레이아웃으로 전환',
    'drawer.closeTitle': '서랍 닫기',

    // Left 00: Home
    'home.kicker': 'HOME · 홈',
    'home.title': '홈으로',
    'home.tooltip': '시작 화면 갤러리로 돌아가기',

    // Left 01: Samples
    'samples.kicker': 'SAMPLES · 샘플',
    'samples.title': '샘플 전환',
    'samples.filterAria': '샘플 필터',
    'samples.all': '전체',

    // Left 02: Status
    'status.kicker': 'STATUS · 상태',
    'status.title': '실시간 상태',
    'status.ready': 'WebGPU 준비됨',
    'status.stateLabel': '상태',
    'status.engineLabel': '엔진',
    'status.fpsLabel': '프레임률',
    'status.trisLabel': '원본 삼각형',
    'status.vertsLabel': '정점 수',
    'status.solveStateLabel': '계산 상태',
    'status.pendingSolve': '대기 중',
    'status.renderedLabel': '렌더 모발',
    'status.guidesLabel': '가이드 수',
    'status.timeLabel': '계산 시간',
    'status.frontFpsLabel': '정면 / FPS',

    // Left 03: Import
    'import.kicker': 'IMPORT · 가져오기',
    'import.title': '모델 가져오기',
    'import.localLabel': '로컬 3D 헤어 메시 불러오기',
    'import.chooseFile': '.glb / .gltf / .obj 선택',
    'import.waiting': '선택된 메시 없음',
    'import.waitingShort': '모델 없음',
    'import.headLabel': '선택: 두상 충돌 메시',
    'import.headBtn': '두상 메시 불러오기',
    'import.headClearTitle': '두상 메시 제거',
    'import.rotateUpTitle': '모델 90° 회전 (OBJ 기본 Z-up, Y-up인 경우 한 번 클릭)',
    'meshWarn.hairCards': '헤어 카드 또는 알파 컷아웃 시트가 감지되었습니다. 헤어 모드에서 Hair-Card-to-Strands 스트립 루팅을 자동으로 시도합니다. (클릭하여 닫기)',
    'meshWarn.openSheets': '열린 경계가 많은 얇은 시트 메시가 감지되었습니다. 끊어진 가장자리에서 모발 추적이 끊길 수 있습니다.\n닫힌 솔리드 헤어 메시를 사용하거나 Blender에서 Solidify / Voxel Remesh 후 가져오세요. (클릭하여 닫기)',
    'meshWarn.lowPoly': '저폴리곤 메시(< 2.5k 삼각형)가 감지되었습니다. 표면 흐름과 다발 디테일이 거칠 수 있습니다.\n매끄러운 결과를 위해 1만 면 이상의 솔리드 헤어 모델을 권장합니다. (클릭하여 닫기)',
    'meshWarn.fullBody': '세로 비율이 긴 전신 모델로 감지되었습니다. 몸체나 두상이 함께 포함되지 않은 독립 헤어 메시만 업로드해 주세요. (클릭하여 닫기)',

    // Right 01: Finish
    'finish.kicker': '01 · FINISH',
    'finish.title': '실시간 스타일링',
    'finish.children': '자식모 배율',
    'finish.density': '밀도',
    'finish.shaping': '모발 미세조정',
    'finish.radius': '굵기 배율 Radius',
    'finish.clump': '뭉침 Clump',
    'finish.flyaways': '잔머리 Flyaways',

    // Right 02: Shader
    'shader.kicker': '02 · SHADER',
    'shader.title': '헤어 셰이딩',
    'shader.presetLabel': '셰이더 프리셋',
    'shader.opt0': '원본 모델 색상 (Source Color)',
    'shader.opt4': '사파이어 블루 (Sapphire Blue)',
    'shader.opt1': '이탈리안 다크 브라운 (Dark Brown)',
    'shader.opt2': '골든 샴페인 (Golden Champagne)',
    'shader.opt3': '커스텀 3단 옴브레 (Custom Ombre)',
    'shader.short0': '원본 색상',
    'shader.short1': '다크 브라운',
    'shader.short2': '샴페인 골드',
    'shader.short3': '커스텀 옴브레',
    'shader.short4': '사파이어 블루',
    'shader.root': '모근',
    'shader.mid': '중간',
    'shader.tip': '모발 끝',
    'shader.light': '주광원',
    'shader.roughness': '거칠기',
    'shader.shadow': '셀프 섀도우',
    'shader.selfAo': '자체 차폐 Self-AO',
    'shader.cavity': 'Cavity 음영',
    'shader.layers': '표시 레이어',
    'shader.showHair': '헤어 표시',
    'shader.showScalp': '무광 두피',
    'shader.showSource': '와이어프레임',
    'shader.showGuides': '매크로 가이드',

    // Right 03: Physics
    'physics.kicker': '03 · PHYSICS',
    'physics.title': '물리 흔들림',
    'physics.sway': '회전 관성 스웨이',
    'physics.shake': '고개 흔들기 테스트',
    'physics.reset': '포즈 초기화',
    'physics.inertia': '관성',
    'physics.stiffness': '강성',
    'physics.damping': '감쇠',
    'physics.wind': '바람',
    'physics.off': 'XPBD 꺼짐',

    // Right 04: Export
    'export.kicker': '04 · EXPORT',
    'export.title': '에셋 내보내기',
    'export.label': 'UE / Blender Alembic 및 두피',
    'export.fullAbc': '전체 그룸 .abc',
    'export.guidesAbc': '가이드만 .abc',
    'export.scalpObj': '바인딩 두피 .obj',
    'export.xgenLabel': 'Maya XGen (.abc + 두피 + 원클릭 .py)',
    'export.xgenScale': 'Maya 내보내기 배율',
    'export.xgenScene': '장면 단위 (m → cm)',
    'export.xgenRaw': 'cm 그대로 (1:1)',
    'export.xgenCalibrated': '그룸 실측 크기',
    'export.xgenCustom': '사용자 지정',
    'export.xgenUnit': '단위당 cm',
    'export.xgenPreview': '단위당 {scale} cm · 예상 높이 {height} cm',
    'export.xgenWarning': '높이가 일반적인 범위를 벗어났습니다. ‘cm 그대로’ 또는 ‘그룸 실측 크기’를 사용해 보세요.',
    'export.xgenInvalidCustom': '단위당 cm 값으로 0보다 큰 숫자를 입력하세요.',
    'export.xgenMissingCalibration': '유효한 보정 데이터가 없습니다. 그룸을 다시 계산하거나 다른 배율을 선택하세요.',
    'export.xgenGuides': 'XGen 가이드 .zip',
    'export.xgenInteractive': 'XGen 인터랙티브 .zip',
    'export.pending': '계산 대기 중',

    // Bottom Solver
    'solver.spec': 'WASM C++20 사양',
    'solver.presetLight': '경량 20k',
    'solver.presetStd': '표준 42k',
    'solver.presetHero': '시네마 64k',
    'solver.strands': '가닥 수',
    'solver.points': '제어점',
    'solver.front': '정면 방향',
    'solver.auto': 'Auto 자동',
    'solver.parting': '가르마',
    'solver.partCenter': '가운데',
    'solver.partLeft': '왼쪽',
    'solver.partRight': '오른쪽',
    'solver.partWhorl': '가마',
    'solver.flow': '흐름 정밀도',
    'solver.threads': 'CPU 스레드',
    'solver.threadAuto': '자동 최적',
    'solver.threadMax': '최대 코어',
    'solver.threadHalf': '균형',
    'solver.threadSingle': '싱글 (1T)',
    'solver.loft': '볼륨감 Loft',
    'cards.mode': '헤어 카드 (Beta)',
    'cards.trigger': '헤어 카드',
    'cards.finishTitle': '카드 재질',
    'cards.shaderTitle': '카드 셰이딩',
    'cards.a2c': '부드러운 외곽 · A2C',
    'cards.tubes': '튜브',
    'cards.opaque': '불투명 재질',
    'cards.opaqueHint': '지오메트리로 윤곽을 구성합니다. 셰이딩 패널에서 색상과 거칠기를 조절하세요.',
    'cards.beta': 'Beta · 헤어 카드 & 아틀라스 · GLB / PNG',
    'cards.style': '카드 스타일',
    'cards.realistic': '실사 다층 카드',
    'cards.anime': '애니 입체 튜브',
    'cards.atlasSize': '아틀라스 해상도',
    'cards.budget': '삼각형 예산',
    'cards.alpha': '투명 모드',
    'cards.mask': 'Mask 컷아웃',
    'cards.blend': 'Blend 블렌드',
    'cards.cutoff': '컷오프 임계값',
    'cards.normal': '노멀 강도',
    'cards.show': '헤어 카드 표시',
    'cards.export': '헤어 카드 & 아틀라스',
    'cards.glb': '카드 내보내기 .glb',
    'cards.png': '아틀라스 내보내기 .png',
    'cards.plane': '맵 채널',
    'cards.albedo': '컬러 & 알파',
    'cards.normalFlow': '노멀 & 플로우',
    'cards.attributes': '모발 속성 & 깊이',
    'cards.generate': '헤어 카드 생성',
    'cards.regen': '헤어 카드 재생성',
    'cards.solving': '헤어 카드 계산 중…',
    'cards.upload': '카드 프리뷰 업로드 중…',
    'cards.count': '장',
    'cards.triangles': '출력 삼각형',
    'cards.noAtlas': '미베이크',
    'cards.reduced': '목표 밀도 미만',
    'cards.rejected': '퇴화 카드 제외됨',
    'cards.strips': '카드 스트립',
    'cards.alphaStrips': '알파 컷아웃 스트립',
    'solver.confirm': '그룸 생성',
    'solver.regen': '그룸 재생성',
    'solver.trigger': '헤어 계산',
    'solver.doneBadge': '완료',
    'solver.solving': '계산 중...',
    'solver.stage1': '메시 토폴로지 및 두개골 피팅',
    'solver.stage2': '표면 흐름 및 모발 다발 추출',
    'solver.stage3': '측지 경로 및 입체 모발 추적',
    'solver.stage4': '정밀 후처리 및 윤곽 피팅',
    'solver.stage5': '모발 베이크 및 GPU 조립',

    // Top GitHub & Tripo
    'github.title': 'GitHub 저장소 열기',
    'tripo.title': 'Tripo로 AI 3D 헤어 모델 생성 (크리에이터 초대)',
  },
} as const;

export type I18nKey = keyof typeof STRINGS.zh;

function detectInitialLang(): Lang {
  try {
    const param = new URLSearchParams(window.location.search).get('lang')?.toLowerCase();
    if (isLang(param)) return param;
    const saved = localStorage.getItem(STORAGE_KEY)?.toLowerCase();
    if (isLang(saved)) return saved;
  } catch {
    // ignore storage errors
  }
  const nav = (typeof navigator !== 'undefined' ? navigator.language : 'zh').toLowerCase();
  if (nav.startsWith('zh')) return 'zh';
  if (nav.startsWith('ja')) return 'ja';
  if (nav.startsWith('ko')) return 'ko';
  return 'en';
}

let currentLang: Lang = detectInitialLang();
const listeners = new Set<(lang: Lang) => void>();

export function getLang(): Lang {
  return currentLang;
}

export function pickLang<T>(table: Record<Lang, T>): T {
  return table[currentLang];
}

export function t(key: I18nKey): string {
  return STRINGS[currentLang][key];
}

export function onLangChange(fn: (lang: Lang) => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function applyDomTranslations(): void {
  if (typeof document === 'undefined') return;
  document.documentElement.lang = HTML_LANG_CODES[currentLang];
  document.querySelectorAll<HTMLElement>('[data-i18n]').forEach((el) => {
    const key = el.dataset.i18n as I18nKey | undefined;
    if (key && key in STRINGS[currentLang]) {
      el.textContent = STRINGS[currentLang][key];
    }
  });
  document.querySelectorAll<HTMLElement>('[data-i18n-title]').forEach((el) => {
    const key = el.dataset.i18nTitle as I18nKey | undefined;
    if (key && key in STRINGS[currentLang]) {
      el.title = STRINGS[currentLang][key];
    }
  });
  document.querySelectorAll<HTMLElement>('[data-i18n-aria]').forEach((el) => {
    const key = el.dataset.i18nAria as I18nKey | undefined;
    if (key && key in STRINGS[currentLang]) {
      el.setAttribute('aria-label', STRINGS[currentLang][key]);
    }
  });
  const currentLabel = document.getElementById('lang-current-label');
  if (currentLabel) {
    currentLabel.textContent = LANG_TRIGGER_LABELS[currentLang];
  }
  document.querySelectorAll<HTMLButtonElement>('[data-lang-btn]').forEach((btn) => {
    const active = btn.dataset.langBtn === currentLang;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-checked', active ? 'true' : 'false');
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
}

export function setLang(lang: Lang): void {
  if (!isLang(lang) || lang === currentLang) return;
  currentLang = lang;
  try {
    localStorage.setItem(STORAGE_KEY, lang);
  } catch {
    // ignore
  }
  applyDomTranslations();
  listeners.forEach((fn) => fn(lang));
}

export function formatTriCount(count: number, decimals: 0 | 1 = 1): string {
  const unit = pickLang({ zh: '面', en: 'tris', ja: '面', ko: '면' });
  if (count >= 1_000_000) {
    const v = (count / 1_000_000).toFixed(2);
    return `${v}M ${unit}`;
  }
  const v = (count / 1000).toFixed(decimals);
  return `${v}k ${unit}`;
}

export type AppErrorKind = 'solve' | 'load' | 'head' | 'gpu' | 'export';

export interface AppErrorOptions {
  cards?: boolean;
  hasHeadMesh?: boolean;
  filename?: string;
  frontAxis?: number;
}

function errorToText(rawError: unknown): string {
  if (rawError instanceof Error) return rawError.message || rawError.name;
  return String(rawError ?? '').trim();
}

export function formatAppError(kind: AppErrorKind, rawError: unknown, opts: AppErrorOptions = {}): string {
  const msg = errorToText(rawError);
  const dismiss = pickLang({
    zh: '（点击关闭）',
    en: ' (Click to dismiss)',
    ja: '（クリックで閉じる）',
    ko: ' (클릭하여 닫기)',
  });

  if (msg.includes('Facial solver unavailable')) return t('facial.missing') + dismiss;

  if (kind === 'solve' && /facial/i.test(msg) && !/facial aperture/i.test(msg)) {
    if (/forward|axis/i.test(msg)) {
      return pickLang({
        zh: '请选择与上方轴垂直的正面轴。开放薄壳可能需要手动指定正面方向。',
        en: 'Choose a Forward Axis perpendicular to the Up Axis. Open shells may require an explicit direction.',
        ja: '上方向軸に垂直な正面軸を選択してください。オープンシェルでは手動指定が必要な場合があります。',
        ko: '상단 축과 수직인 정면 축을 선택하세요. 오픈 셸 메시에는 수동 정면 지정이 필요할 수 있습니다.',
      }) + dismiss;
    }
    if (/render density|point budget/i.test(msg)) {
      return pickLang({
        zh: '请降低胡须密度、数量或每根控制点数。上限为 50 万根渲染毛发和 500 万个控制点（含引导线）。',
        en: 'Reduce facial density, strand count or CVs. Limit: 500,000 render strands and 5 million points including guides.',
        ja: 'ヒゲ密度・本数・制御点数を下げてください。上限はレンダリング 50 万本、総制御点 500 万点（ガイド含む）です。',
        ko: '수염 밀도, 가닥 수 또는 제어점 수를 줄여 주세요. 상한은 렌더 50만 가닥, 총 제어점 500만 개(가이드 포함)입니다.',
      }) + dismiss;
    }
    return pickLang({
      zh: `面部毛发解算失败：${msg}`,
      en: `Facial solve failed: ${msg}`,
      ja: `フェイシャル計算に失敗しました：${msg}`,
      ko: `안면 모발 계산 실패: ${msg}`,
    }) + dismiss;
  }

  if (opts.cards && /out of memory|insufficient .*memory|not enough memory|allocation failed|rangeerror|exceeds.*limit|\bOOM\b/i.test(msg)) {
    return pickLang({
      zh: `发片生成或导出时内存不足。请降低贴图集分辨率或三角面预算后重试。${dismiss}`,
      en: `Not enough memory for Hair Cards. Lower the atlas resolution or triangle budget and retry.${dismiss}`,
      ja: `ヘアカードの生成または出力中にメモリが不足しました。アトラス解像度や三角形予算を下げて再試行してください。${dismiss}`,
      ko: `헤어 카드 생성 또는 내보내기 중 메모리가 부족합니다. 아틀라스 해상도나 삼각형 예산을 낮춰 다시 시도하세요.${dismiss}`,
    });
  }

  if (kind === 'gpu') {
    if (/WebGPU is not supported|不支持 WebGPU/i.test(msg)) {
      return pickLang({
        zh: '当前浏览器不支持 WebGPU。\n请使用最新版 Chrome / Edge 并开启硬件加速，或直接使用原生 Blender 插件。',
        en: 'WebGPU is not supported in this browser.\nPlease use the latest Chrome or Edge with hardware acceleration enabled, or use the native Blender add-on.',
        ja: 'このブラウザは WebGPU に対応していません。\nハードウェアアクセラレーションを有効にした最新の Chrome / Edge、またはネイティブ Blender アドオンをご利用ください。',
        ko: '이 브라우저는 WebGPU를 지원하지 않습니다.\n하드웨어 가속이 활성화된 최신 Chrome / Edge 또는 네이티브 Blender 애드온을 사용해 주세요.',
      });
    }
    if (/dxil\.dll|EnsureDXCLibraries|PlatformFunctionsD3D12|错误 87|error 87/i.test(msg)) {
      return pickLang({
        zh: 'WebGPU 显卡驱动初始化失败（Windows D3D12 加载 dxil.dll 错误 87）。\n请更新 Chrome/Edge 与显卡驱动，或在 chrome://flags 中切换 ANGLE / Vulkan 后端后重启浏览器。',
        en: 'WebGPU D3D12 initialization failed (dxil.dll error 87).\nUpdate Chrome/Edge & GPU drivers, or open chrome://flags → switch ANGLE / Vulkan backend and relaunch.',
        ja: 'WebGPU D3D12 の初期化に失敗しました（dxil.dll エラー 87）。\nChrome/Edge と GPU ドライバを更新するか、chrome://flags で ANGLE / Vulkan バックエンドに切り替えて再起動してください。',
        ko: 'WebGPU D3D12 초기화에 실패했습니다(dxil.dll 오류 87).\nChrome/Edge와 GPU 드라이버를 업데이트하거나 chrome://flags에서 ANGLE / Vulkan 백엔드로 전환 후 재시작하세요.',
      });
    }
    if (/GPUAdapter|no.*adapter|Failed to obtain|无法获取 GPU/i.test(msg)) {
      return pickLang({
        zh: '无法获取可用的 WebGPU 显卡适配器。\n请检查显卡驱动是否正常、浏览器设置中是否已开启硬件加速，然后刷新页面重试。',
        en: 'Unable to acquire a WebGPU graphics adapter.\nCheck GPU drivers, ensure hardware acceleration is enabled in browser settings, and reload.',
        ja: '利用可能な WebGPU アダプタを取得できませんでした。\nGPU ドライバとブラウザのハードウェアアクセラレーション設定を確認して再読み込みしてください。',
        ko: '사용 가능한 WebGPU 그래픽 어댑터를 가져올 수 없습니다.\nGPU 드라이버와 브라우저 하드웨어 가속 설정을 확인한 뒤 새로고침하세요.',
      });
    }
    if (/device lost|WebGPU device lost/i.test(msg)) {
      return pickLang({
        zh: `WebGPU 显卡设备已断开（显存不足或显卡驱动重置）。\n请刷新页面并适当降低发丝数量/子发数，或改用原生 Blender 插件。${dismiss}`,
        en: `WebGPU graphics device was lost (VRAM exhaustion or driver reset).\nRefresh the page, lower Strand Count / Children, or use the native Blender add-on.${dismiss}`,
        ja: `WebGPU デバイスが切断されました（VRAM 不足またはドライバリセット）。\nページを再読み込みして本数や子毛倍率を下げるか、ネイティブ Blender アドオンをご利用ください。${dismiss}`,
        ko: `WebGPU 그래픽 장치가 연결 해제되었습니다(VRAM 부족 또는 드라이버 재설정).\n새로고침 후 가닥 수/자식모 배율을 낮추거나 네이티브 Blender 애드온을 사용해 주세요.${dismiss}`,
      });
    }
    if (/out of memory|OOM|maxBufferSize|maxStorageBufferBindingSize|allocation|exceeds.*limit|buffer.*size/i.test(msg)) {
      return pickLang({
        zh: `超出当前显卡的显存或单缓冲区上限。\n请降低「发丝数量」「单根点数」或「子发数」后重试，或改用原生 Blender 插件。${dismiss}`,
        en: `GPU memory or buffer limit exceeded on this device.\nLower Strand Count, Points per Curve, or Children, or use the native Blender add-on.${dismiss}`,
        ja: `このデバイスの GPU メモリまたはバッファ上限を超えました。\n本数・制御点数・子毛倍率を下げて再試行するか、ネイティブ Blender アドオンをご利用ください。${dismiss}`,
        ko: `현재 장치의 GPU 메모리 또는 버퍼 상한을 초과했습니다.\n가닥 수, 제어점 수 또는 자식모 배율을 낮춰 다시 시도하거나 네이티브 Blender 애드온을 사용해 주세요.${dismiss}`,
      });
    }
    return pickLang({
      zh: `WebGPU 渲染异常：${msg || '未知显卡错误'}。\n建议刷新页面或适当降低发丝密度后重试。${dismiss}`,
      en: `WebGPU rendering error: ${msg || 'Unknown GPU error'}.\nTry refreshing the page or lowering hair density.${dismiss}`,
      ja: `WebGPU レンダリングエラー：${msg || '不明な GPU エラー'}。\nページを再読み込みするか、ヘア密度を下げて再試行してください。${dismiss}`,
      ko: `WebGPU 렌더링 오류: ${msg || '알 수 없는 GPU 오류'}.\n새로고침하거나 모발 밀도를 낮춰 다시 시도해 주세요.${dismiss}`,
    });
  }

  if (kind === 'load' || kind === 'head') {
    const label = pickLang(
      kind === 'head'
        ? { zh: '头模', en: 'Head mesh', ja: '頭部メッシュ', ko: '두상 메시' }
        : { zh: '发模', en: 'Hair mesh', ja: 'ヘアメッシュ', ko: '헤어 메시' },
    );
    const extMatch = msg.match(/^UNSUPPORTED_FORMAT:(.+)$/i);
    if (extMatch) {
      const ext = extMatch[1];
      return pickLang({
        zh: `暂不支持 ${ext} 格式，目前仅支持 .glb / .gltf / .obj 网格文件。\n请先在 Blender 中导出为 .glb 或 .obj 后再上传。${dismiss}`,
        en: `Unsupported file format (${ext}). Only .glb, .gltf, and .obj meshes are supported.\nPlease export your model as .glb or .obj from Blender first.${dismiss}`,
        ja: `未対応の形式 (${ext}) です。.glb / .gltf / .obj のみ対応しています。\nBlender などから .glb または .obj で書き出してから読み込んでください。${dismiss}`,
        ko: `지원하지 않는 파일 형식(${ext})입니다. .glb / .gltf / .obj 메시만 지원합니다.\nBlender 등에서 .glb 또는 .obj로 내보낸 뒤 업로드하세요.${dismiss}`,
      });
    }
    if (/^EMPTY_FILE$/i.test(msg)) {
      return pickLang({
        zh: `${label}文件为空（0 字节），请检查文件是否完整后重新上传。${dismiss}`,
        en: `${label} file is empty (0 bytes). Please check the file and try again.${dismiss}`,
        ja: `${label}ファイルが空（0 バイト）です。ファイルを確認して再試行してください。${dismiss}`,
        ko: `${label} 파일이 비어 있습니다(0바이트). 파일을 확인한 뒤 다시 시도하세요.${dismiss}`,
      });
    }
    if (/No valid triangle mesh|未找到有效三角网格/i.test(msg)) {
      return pickLang({
        zh: `${label}中未找到有效三角网格（可能仅包含曲线、点云或空对象）。\n请确认导出时已勾选包含头发网格对象。${dismiss}`,
        en: `No valid triangle mesh found in the ${label.toLowerCase()} (it may contain only curves, point clouds, or empty nodes).\nVerify the export includes polygon mesh geometry.${dismiss}`,
        ja: `${label}内に有効な三角形メッシュが見つかりません（カーブ・点群・空ノードのみの可能性があります）。\nポリゴンメッシュが含まれているか確認して書き出してください。${dismiss}`,
        ko: `${label}에서 유효한 삼각형 메시를 찾을 수 없습니다(커브, 포인트 클라우드 또는 빈 노드만 포함되었을 수 있습니다).\n폴리곤 메시가 포함되었는지 확인 후 다시 내보내세요.${dismiss}`,
      });
    }
    if (/Failed to download mesh|下载模型失败|Failed to fetch|NetworkError|Load failed/i.test(msg)) {
      const isGltf = Boolean(opts.filename && /\.gltf$/i.test(opts.filename));
      if (isGltf) {
        return pickLang({
          zh: `无法读取该 .gltf 引用的外部 .bin 或贴图文件（浏览器单文件上传不支持外部依赖）。\n建议在 Blender 中导出为单文件自包含的 .glb 格式再上传。${dismiss}`,
          en: `Failed to load external resources referenced by this .gltf file (.bin / textures cannot be read from a single local upload).\nPlease export as a self-contained single .glb file instead.${dismiss}`,
          ja: `この .gltf が参照する外部 .bin / テクスチャを読み込めません（単一ファイル選択では外部依存を読み込めません）。\n単一ファイルの .glb 形式で書き出してから読み込んでください。${dismiss}`,
          ko: `이 .gltf가 참조하는 외부 .bin 또는 텍스처를 읽을 수 없습니다(단일 파일 업로드에서는 외부 리소스 지원 불가).\n단일 파일 .glb 형식으로 내보낸 뒤 업로드해 주세요.${dismiss}`,
        });
      }
      return pickLang({
        zh: `${label}文件下载失败，请检查网络连接后重试。${dismiss}`,
        en: `Failed to download ${label.toLowerCase()} file. Please check your network connection and retry.${dismiss}`,
        ja: `${label}ファイルのダウンロードに失敗しました。ネットワーク接続を確認して再試行してください。${dismiss}`,
        ko: `${label} 파일 다운로드에 실패했습니다. 네트워크 연결을 확인 후 다시 시도하세요.${dismiss}`,
      });
    }
    if (/DRACO|Meshopt|KTX2|Unknown extension|unsupported.*extension/i.test(msg)) {
      return pickLang({
        zh: `模型使用了浏览器暂不支持的压缩或扩展格式。\n建议在 Blender 中重新导出为标准未压缩 .glb 或 .obj 后重试。${dismiss}`,
        en: `This file uses an unsupported compression or glTF extension.\nRe-export as a standard uncompressed .glb or .obj from Blender and retry.${dismiss}`,
        ja: `ブラウザ未対応の圧縮または glTF 拡張が使用されています。\n標準の非圧縮 .glb または .obj で再書き出しして試してください。${dismiss}`,
        ko: `브라우저에서 지원하지 않는 압축 또는 glTF 확장이 사용되었습니다.\n표준 비압축 .glb 또는 .obj로 다시 내보낸 뒤 시도하세요.${dismiss}`,
      });
    }
    if (/out of memory|Array buffer allocation failed|RangeError/i.test(msg)) {
      return pickLang({
        zh: `${label}文件过大导致浏览器内存不足。\n建议先在 Blender 适当减面再上传，或直接使用原生 Blender 插件解算。${dismiss}`,
        en: `${label} is too large for browser memory.\nDecimate the mesh in Blender first, or solve locally with the native Blender add-on.${dismiss}`,
        ja: `${label}が大きすぎてブラウザのメモリが不足しました。\nBlender でポリゴン削減してから読み込むか、ネイティブ Blender アドオンをご利用ください。${dismiss}`,
        ko: `${label} 크기가 너무 커서 브라우저 메모리가 부족합니다.\nBlender에서 폴리곤을 줄여 업로드하거나 네이티브 Blender 애드온을 사용해 주세요.${dismiss}`,
      });
    }
    if (/Invalid glTF|Unexpected token|JSON|Malformed|Invalid typed array|byteLength/i.test(msg)) {
      return pickLang({
        zh: `${label}解析失败（文件可能损坏、格式不规范，或 .gltf 缺少外部 .bin）。\n建议重新导出标准 .glb 或 .obj 后上传。${dismiss}`,
        en: `Failed to parse ${label.toLowerCase()} (file may be corrupted, non-standard, or missing external .bin).\nPlease re-export as a clean .glb or .obj file.${dismiss}`,
        ja: `${label}の解析に失敗しました（ファイル破損・非標準形式・外部 .bin 欠落の可能性があります）。\n標準の .glb または .obj で再書き出ししてください。${dismiss}`,
        ko: `${label} 파싱에 실패했습니다(파일 손상, 비표준 형식 또는 외부 .bin 누락 가능).\n표준 .glb 또는 .obj로 다시 내보낸 뒤 업로드하세요.${dismiss}`,
      });
    }
    return pickLang({
      zh: `${label}加载失败：${msg || '未知错误'}。${dismiss}`,
      en: `${label} load failed: ${msg || 'Unknown error'}.${dismiss}`,
      ja: `${label}の読み込みに失敗しました：${msg || '不明なエラー'}。${dismiss}`,
      ko: `${label} 불러오기 실패: ${msg || '알 수 없는 오류'}.${dismiss}`,
    });
  }

  if (kind === 'export') {
    if (/out of memory|allocation failed|RangeError|Invalid array length/i.test(msg)) {
      return pickLang({
        zh: `导出打包时浏览器内存不足。\n建议先尝试「仅导发 .abc」、适当降低发丝数量，或改用原生 Blender 插件导出。${dismiss}`,
        en: `Browser ran out of memory while packaging the export file.\nTry exporting "Guides .abc" instead, lower Strand Count, or export via the native Blender add-on.${dismiss}`,
        ja: `エクスポートのパッケージ作成中にメモリが不足しました。\n「ガイドのみ .abc」を試すか、本数を減らすか、ネイティブ Blender アドオンから出力してください。${dismiss}`,
        ko: `내보내기 패키징 중 브라우저 메모리가 부족했습니다.\n"가이드만 .abc"를 시도하거나 가닥 수를 낮추거나 네이티브 Blender 애드온으로 내보내세요.${dismiss}`,
      });
    }
    return pickLang({
      zh: `导出失败：${msg || '未知错误'}，请重试。${dismiss}`,
      en: `Export failed: ${msg || 'Unknown error'}. Please try again.${dismiss}`,
      ja: `エクスポートに失敗しました：${msg || '不明なエラー'}。再試行してください。${dismiss}`,
      ko: `내보내기 실패: ${msg || '알 수 없는 오류'}. 다시 시도해 주세요.${dismiss}`,
    });
  }

  // kind === 'solve'
  const hasExplicitFront = Boolean(opts.frontAxis && opts.frontAxis !== 0);
  const frontHint = pickLang(
    hasExplicitFront
      ? {
          zh: '在底部「发丝解算」→「正脸朝向」切换其他方向（+X / -X / +Y / -Y 或 Auto）',
          en: 'try another Front Axis (+X / -X / +Y / -Y or Auto) in bottom "Solve Hair"',
          ja: '下部の「ヘア計算」→「正面軸」で別の方向（+X / -X / +Y / -Y または Auto）を試してください',
          ko: '하단 "헤어 계산" → "정면 방향"에서 다른 축(+X / -X / +Y / -Y 또는 Auto)을 시도하세요',
        }
      : {
          zh: '在底部「发丝解算」→「正脸朝向」手动尝试 +X / -X / +Y / -Y（不要仅依赖 Auto）',
          en: 'manually try Front Axis (+X / -X / +Y / -Y) in bottom "Solve Hair" instead of Auto',
          ja: '下部の「ヘア計算」→「正面軸」で Auto ではなく手動で +X / -X / +Y / -Y を試してください',
          ko: '하단 "헤어 계산" → "정면 방향"에서 Auto 대신 +X / -X / +Y / -Y를 수동 지정해 보세요',
        },
  );

  if (/No complete scalp-to-tip streams with cavity clearance/i.test(msg)) {
    const headHint = opts.hasHeadMesh
      ? pickLang({
          zh: '；④ 若已导入可选头模，请先清除头模重试',
          en: ' 4) Clear the optional Head Mesh if it overlaps the hair.',
          ja: ' 4) 任意の頭部メッシュが重なっている場合は一度解除して再試行してください。',
          ko: ' 4) 선택한 두상 메시가 겹치는 경우 제거 후 다시 시도하세요.',
        })
      : '';
    return pickLang({
      zh: `未能生成有效发丝路径（候选发丝穿过颅骨空腔或破面边界）。\n请检查：① 模型是否直立（躺倒请点导入区的 ↻90°）；② ${frontHint}；③ 是否为封闭实体发块（发片/薄片或含身体模型请先在 Blender 分离头发并做 Voxel Remesh）${headHint}。${dismiss}`,
      en: `No valid scalp-to-tip hair paths found (strands crossed the skull cavity or open boundaries).\nCheck: 1) Upright pose (click ↻90° in Import if sideways); 2) ${frontHint}; 3) Solid closed hair block (split hair & Voxel Remesh in Blender if hair cards/thin sheets/full body).${headHint}${dismiss}`,
      ja: `有効な毛根〜毛先パスを生成できませんでした（頭蓋空洞またはオープン境界を貫通）。\n確認事項：1) モデルが直立しているか（横向きなら ↻90°）；2) ${frontHint}；3) 閉じたソリッド髪モデルか（薄片や全身込みの場合は Blender で分離し Voxel Remesh）。${headHint}${dismiss}`,
      ko: `유효한 모근-모발 끝 경로를 찾지 못했습니다(두개골 공동 또는 열린 경계 관통).\n확인: 1) 모델이 똑바로 서 있는지(누워 있으면 가져오기에서 ↻90° 클릭); 2) ${frontHint}; 3) 닫힌 솔리드 헤어 블록인지(시트/전신 포함 시 Blender에서 분리 후 Voxel Remesh).${headHint}${dismiss}`,
    });
  }

  if (/Head barrier leaves no complete pinned groom/i.test(msg)) {
    return pickLang({
      zh: `碰撞头模与发块重叠过大，所有发丝均被头模阻挡。\n请检查头模尺寸与位置是否对齐，或清除「可选头模」后单独解算。${dismiss}`,
      en: `Head collision mesh overlaps the hair volume too heavily, blocking all strands.\nAlign the head mesh with the hair, or clear the optional Head Mesh and retry.${dismiss}`,
      ja: `頭部コリジョンが髪ボリュームと大きく重なり、すべての毛が遮断されました。\n頭部の位置・サイズを合わせるか、頭部メッシュを解除して再試行してください。${dismiss}`,
      ko: `두상 충돌 메시가 헤어 볼륨과 지나치게 겹쳐 모든 모발이 차단되었습니다.\n두상 위치/크기를 맞추거나 두상 메시를 제거한 뒤 다시 시도하세요.${dismiss}`,
    });
  }

  if (/Explicit scalp/i.test(msg)) {
    return pickLang({
      zh: `头皮区域未能生成足够的有效发根。\n请检查模型直立姿态，并${frontHint}，或改用原生 Blender 插件手动指定头皮区域。${dismiss}`,
      en: `The scalp region could not support valid hair roots (${msg}).\nTry checking pose / ${frontHint}, or use the native Blender add-on.${dismiss}`,
      ja: `頭皮領域に十分な有効ルートを生成できませんでした（${msg}）。\n姿勢を確認し ${frontHint}、またはネイティブ Blender アドオンをご利用ください。${dismiss}`,
      ko: `두피 영역에서 유효한 모근을 충분히 생성하지 못했습니다(${msg}).\n자세를 확인하고 ${frontHint}, 또는 네이티브 Blender 애드온을 사용해 주세요.${dismiss}`,
    });
  }

  if (/No supported lanes on the hair exterior|No exterior source triangles|no exterior hair triangles/i.test(msg)) {
    return pickLang({
      zh: `未能识别有效的外表面发丝流场。\n请确认上传的是封闭实体发块（非发片/薄片/破面），并${frontHint}。${dismiss}`,
      en: `No valid exterior hair surface or flow lanes detected.\nVerify the mesh is a solid closed hair block (not hair cards/open sheets), and ${frontHint}.${dismiss}`,
      ja: `有効な外表面の毛流れを検出できませんでした。\n閉じたソリッド髪モデルであることを確認し、${frontHint}。${dismiss}`,
      ko: `유효한 외표면 모발 흐름을 감지하지 못했습니다.\n닫힌 솔리드 헤어 모델인지 확인하고 ${frontHint}.${dismiss}`,
    });
  }

  if (/Facial aperture is ambiguous|select the world front axis/i.test(msg)) {
    return pickLang({
      zh: `无法自动判断正脸朝向。\n请在底部「发丝解算」中手动选择正脸方向（+X / -X / +Y / -Y），或先点击 ↻90° 扶正模型后重试。${dismiss}`,
      en: `Could not auto-detect the facial front axis.\nSelect Front (+X / -X / +Y / -Y) manually in Solve Hair, or click ↻90° if the mesh is sideways.${dismiss}`,
      ja: `正面軸を自動判定できませんでした。\n下部の「ヘア計算」で正面軸（+X / -X / +Y / -Y）を手動選択するか、横向きなら ↻90° で補正して再試行してください。${dismiss}`,
      ko: `정면 방향을 자동으로 판별할 수 없습니다.\n하단 "헤어 계산"에서 정면 방향(+X / -X / +Y / -Y)을 직접 선택하거나, 모델이 누워 있으면 ↻90°로 바로 세운 뒤 다시 시도하세요.${dismiss}`,
    });
  }

  if (/proximal crown has zero width|No nondegenerate source triangles|source mesh has no triangles/i.test(msg)) {
    return pickLang({
      zh: `模型几何退化或缺少有效三角面，无法拟合发顶与头皮。\n请检查网格完整性后重新导出上传。${dismiss}`,
      en: `Source mesh is degenerate or has no valid triangles to fit the scalp.\nCheck the mesh geometry and re-export.${dismiss}`,
      ja: `メッシュが退化しているか有効な三角形がなく、頭皮フィットを実行できません。\nジオメトリを確認して再書き出ししてください。${dismiss}`,
      ko: `메시가 퇴화되었거나 유효한 삼각형이 없어 두피 피팅을 수행할 수 없습니다.\n지오메트리를 확인한 뒤 다시 내보내세요.${dismiss}`,
    });
  }

  if (/Explicit head has no usable collision triangles/i.test(msg)) {
    return pickLang({
      zh: `导入的「可选头模」缺少有效碰撞三角面，请更换头模或清除后重试。${dismiss}`,
      en: `The optional Head Mesh has no usable collision triangles. Replace or clear it and retry.${dismiss}`,
      ja: `読み込んだ頭部メッシュに有効な衝突三角形がありません。差し替えるか解除して再試行してください。${dismiss}`,
      ko: `가져온 두상 메시에 사용할 수 있는 충돌 삼각형이 없습니다. 교체하거나 제거 후 다시 시도하세요.${dismiss}`,
    });
  }

  if (/SharedArrayBuffer|crossOriginIsolated|隔离环境/i.test(msg)) {
    return pickLang({
      zh: `浏览器尚未启用多线程安全隔离环境（SharedArrayBuffer）。\n请刷新页面重试（首次访问需等待隔离生效），或关闭拦截响应头的浏览器扩展并换用最新版 Chrome / Edge。${dismiss}`,
      en: `Browser multi-threaded isolation (SharedArrayBuffer) is not active.\nRefresh the page once (first load enables COOP/COEP), disable header-blocking extensions, or use latest Chrome / Edge.${dismiss}`,
      ja: `ブラウザのマルチスレッド分離（SharedArrayBuffer）が有効になっていません。\nページを一度再読み込みするか、ヘッダーを遮断する拡張機能を無効にして最新の Chrome / Edge をお使いください。${dismiss}`,
      ko: `브라우저 멀티스레드 격리(SharedArrayBuffer)가 활성화되지 않았습니다.\n페이지를 한 번 새로고침하거나 헤더 차단 확장 프로그램을 끄고 최신 Chrome / Edge를 사용해 주세요.${dismiss}`,
    });
  }

  if (/初始化超时|timed out|unresponsive|无响应/i.test(msg)) {
    return pickLang({
      zh: `WASM 多线程求解器初始化超时或无响应。\n请关闭多余同源标签页后按 Ctrl+Shift+R 强制刷新，或调低线程数重试。${dismiss}`,
      en: `WASM solver worker timed out or stopped responding.\nClose extra tabs on this site, hard-refresh (Ctrl+Shift+R), or switch to a lower thread count.${dismiss}`,
      ja: `WASM ソルバーワーカーがタイムアウトまたは無応答になりました。\n同サイトの余分なタブを閉じて Ctrl+Shift+R で強制再読み込みするか、スレッド数を下げて再試行してください。${dismiss}`,
      ko: `WASM 솔버 워커 초기화 시간이 초과되었거나 응답이 없습니다.\n같은 사이트의 여분 탭을 닫고 Ctrl+Shift+R로 강력 새로고침하거나 스레드 수를 낮춰 다시 시도하세요.${dismiss}`,
    });
  }

  if (msg.startsWith('WASM ABI version mismatch')) {
    return pickLang({
      zh: `WASM ABI 版本不匹配，请用 python build_wasm.py 重新构建并强制刷新。\n${msg}${dismiss}`,
      en: `${msg}${dismiss}`,
      ja: `WASM ABI バージョンが一致しません。python build_wasm.py で再ビルドし強制再読み込みしてください。\n${msg}${dismiss}`,
      ko: `WASM ABI 버전이 일치하지 않습니다. python build_wasm.py로 다시 빌드 후 강력 새로고침하세요.\n${msg}${dismiss}`,
    });
  }

  if (/packing mismatch|ABI|version mismatch/i.test(msg)) {
    return pickLang({
      zh: `检测到浏览器缓存了旧版求解脚本，请按 Ctrl+Shift+R 强制刷新页面后重试。${dismiss}`,
      en: `Stale cached solver script detected. Please hard-refresh the page (Ctrl+Shift+R) and try again.${dismiss}`,
      ja: `古いキャッシュ済みソルバースクリプトを検出しました。Ctrl+Shift+R で強制再読み込みしてから再試行してください。${dismiss}`,
      ko: `오래된 캐시 솔버 스크립트가 감지되었습니다. Ctrl+Shift+R로 강력 새로고침한 뒤 다시 시도하세요.${dismiss}`,
    });
  }

  if (/Worker script error|message transfer|deserialization|CompileError|LinkError|WebAssembly|Failed to fetch|Failed to load/i.test(msg)) {
    return pickLang({
      zh: `WASM 求解引擎加载或通信失败（可能受网络波动或浏览器扩展拦截影响）。\n请刷新页面或关闭拦截脚本的扩展后重试，也可改用原生 Blender 插件。${dismiss}`,
      en: `Failed to initialize the WASM solver engine (network or browser restriction).\nRefresh the page, disable ad/script blockers, or use the native Blender add-on.${dismiss}`,
      ja: `WASM ソルバーエンジンの読み込みまたは通信に失敗しました（ネットワークや拡張機能の影響の可能性があります）。\n再読み込みするか広告/スクリプトブロッカーを無効にして再試行してください。${dismiss}`,
      ko: `WASM 솔버 엔진 로드 또는 통신에 실패했습니다(네트워크 또는 브라우저 확장 프로그램 영향 가능).\n새로고침하거나 스크립트 차단기를 끄고 다시 시도해 주세요.${dismiss}`,
    });
  }

  if (/out of memory|OOM|memory access out of bounds|RangeError|abort\(|allocation failed/i.test(msg)) {
    return pickLang({
      zh: `浏览器内存不足导致解算中断。\n建议降低「发丝数量」或线程数，或改用原生 Blender 插件完成本地解算。${dismiss}`,
      en: `Browser ran out of memory during solving.\nLower Strand Count / thread count, or use the native Blender add-on for unrestricted local solving.${dismiss}`,
      ja: `計算中にブラウザのメモリが不足しました。\n本数やスレッド数を下げるか、ネイティブ Blender アドオンでローカル計算してください。${dismiss}`,
      ko: `계산 중 브라우저 메모리가 부족하여 중단되었습니다.\n가닥 수나 스레드 수를 낮추거나 네이티브 Blender 애드온에서 로컬 계산해 주세요.${dismiss}`,
    });
  }

  if (/exceeds Blender's point domain|Trace sample limit exceeded/i.test(msg)) {
    return pickLang({
      zh: `发丝总点数超出单次解算上限，请适当降低「发丝数量」或「单根点数」后重试。${dismiss}`,
      en: `Strand point count exceeded the solver limit. Lower Strand Count or Points per Curve and retry.${dismiss}`,
      ja: `総制御点数が上限を超えました。本数または制御点数を下げて再試行してください。${dismiss}`,
      ko: `총 제어점 수가 상한을 초과했습니다. 가닥 수 또는 가닥당 제어점 수를 낮춰 다시 시도하세요.${dismiss}`,
    });
  }

  return pickLang({
    zh: `求解失败：${msg || '未知错误'}。\n请检查模型姿态（躺倒可点 ↻90°）、${frontHint}，或改用原生 Blender 插件。${dismiss}`,
    en: `Solve failed: ${msg || 'Unknown error'}.\nCheck upright pose (click ↻90° if sideways), ${frontHint}, or try the native Blender add-on.${dismiss}`,
    ja: `計算に失敗しました：${msg || '不明なエラー'}。\nモデルの直立姿勢を確認し（横向きなら ↻90°）、${frontHint}。${dismiss}`,
    ko: `계산 실패: ${msg || '알 수 없는 오류'}.\n모델 자세를 확인하고(누워 있으면 ↻90°), ${frontHint}.${dismiss}`,
  });
}

export function localizeSolverError(rawMsg: string, opts: AppErrorOptions = {}): string {
  return formatAppError('solve', rawMsg, opts);
}
