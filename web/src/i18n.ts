export type Lang = 'zh' | 'en';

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
} as const;

export type I18nKey = keyof typeof STRINGS.zh;

function detectInitialLang(): Lang {
  try {
    const param = new URLSearchParams(window.location.search).get('lang');
    if (param === 'en' || param === 'zh') return param;
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === 'en' || saved === 'zh') return saved;
  } catch {
    // ignore storage errors
  }
  const nav = (typeof navigator !== 'undefined' ? navigator.language : 'zh').toLowerCase();
  return nav.startsWith('zh') ? 'zh' : 'en';
}

let currentLang: Lang = detectInitialLang();
const listeners = new Set<(lang: Lang) => void>();

export function getLang(): Lang {
  return currentLang;
}

export function t(key: I18nKey): string {
  return STRINGS[currentLang][key];
}

export function onLangChange(fn: (lang: Lang) => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function applyDomTranslations(): void {
  document.documentElement.lang = currentLang === 'zh' ? 'zh-CN' : 'en';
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
  document.querySelectorAll<HTMLButtonElement>('[data-lang-btn]').forEach((btn) => {
    const active = btn.dataset.langBtn === currentLang;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
}

export function setLang(lang: Lang): void {
  if (lang === currentLang) return;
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
  if (count >= 1_000_000) {
    const v = (count / 1_000_000).toFixed(2);
    return currentLang === 'zh' ? `${v}M 面` : `${v}M tris`;
  }
  const v = (count / 1000).toFixed(decimals);
  return currentLang === 'zh' ? `${v}k 面` : `${v}k tris`;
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
  const isEn = currentLang === 'en';
  const dismiss = isEn ? ' (Click to dismiss)' : '（点击关闭）';

  if (msg.includes('Facial solver unavailable')) return t('facial.missing') + dismiss;

  if (kind === 'solve' && /facial/i.test(msg) && !/facial aperture/i.test(msg)) {
    if (/forward|axis/i.test(msg)) return (isEn
      ? 'Choose a Forward Axis perpendicular to the Up Axis. Open shells may require an explicit direction.'
      : '请选择与上方轴垂直的正面轴。开放薄壳可能需要手动指定正面方向。') + dismiss;
    if (/render density|point budget/i.test(msg)) return (isEn
      ? 'Reduce facial density, strand count or CVs. Limit: 500,000 render strands and 5 million points including guides.'
      : '请降低胡须密度、数量或每根控制点数。上限为 50 万根渲染毛发和 500 万个控制点（含引导线）。') + dismiss;
    return (isEn ? `Facial solve failed: ${msg}` : `面部毛发解算失败：${msg}`) + dismiss;
  }

  if (opts.cards && /out of memory|insufficient .*memory|not enough memory|allocation failed|rangeerror|exceeds.*limit|\bOOM\b/i.test(msg)) {
    return isEn
      ? `Not enough memory for Hair Cards. Lower the atlas resolution or triangle budget and retry.${dismiss}`
      : `发片生成或导出时内存不足。请降低贴图集分辨率或三角面预算后重试。${dismiss}`;
  }

  if (kind === 'gpu') {
    if (/WebGPU is not supported|不支持 WebGPU/i.test(msg)) {
      return isEn
        ? 'WebGPU is not supported in this browser.\nPlease use the latest Chrome or Edge with hardware acceleration enabled, or use the native Blender add-on.'
        : '当前浏览器不支持 WebGPU。\n请使用最新版 Chrome / Edge 并开启硬件加速，或直接使用原生 Blender 插件。';
    }
    if (/dxil\.dll|EnsureDXCLibraries|PlatformFunctionsD3D12|错误 87|error 87/i.test(msg)) {
      return isEn
        ? 'WebGPU D3D12 initialization failed (dxil.dll error 87).\nUpdate Chrome/Edge & GPU drivers, or open chrome://flags → switch ANGLE / Vulkan backend and relaunch.'
        : 'WebGPU 显卡驱动初始化失败（Windows D3D12 加载 dxil.dll 错误 87）。\n请更新 Chrome/Edge 与显卡驱动，或在 chrome://flags 中切换 ANGLE / Vulkan 后端后重启浏览器。';
    }
    if (/GPUAdapter|no.*adapter|Failed to obtain|无法获取 GPU/i.test(msg)) {
      return isEn
        ? 'Unable to acquire a WebGPU graphics adapter.\nCheck GPU drivers, ensure hardware acceleration is enabled in browser settings, and reload.'
        : '无法获取可用的 WebGPU 显卡适配器。\n请检查显卡驱动是否正常、浏览器设置中是否已开启硬件加速，然后刷新页面重试。';
    }
    if (/device lost|WebGPU device lost/i.test(msg)) {
      return isEn
        ? `WebGPU graphics device was lost (VRAM exhaustion or driver reset).\nRefresh the page, lower Strand Count / Children, or use the native Blender add-on.${dismiss}`
        : `WebGPU 显卡设备已断开（显存不足或显卡驱动重置）。\n请刷新页面并适当降低发丝数量/子发数，或改用原生 Blender 插件。${dismiss}`;
    }
    if (/out of memory|OOM|maxBufferSize|maxStorageBufferBindingSize|allocation|exceeds.*limit|buffer.*size/i.test(msg)) {
      return isEn
        ? `GPU memory or buffer limit exceeded on this device.\nLower Strand Count, Points per Curve, or Children, or use the native Blender add-on.${dismiss}`
        : `超出当前显卡的显存或单缓冲区上限。\n请降低「发丝数量」「单根点数」或「子发数」后重试，或改用原生 Blender 插件。${dismiss}`;
    }
    return isEn
      ? `WebGPU rendering error: ${msg || 'Unknown GPU error'}.\nTry refreshing the page or lowering hair density.${dismiss}`
      : `WebGPU 渲染异常：${msg || '未知显卡错误'}。\n建议刷新页面或适当降低发丝密度后重试。${dismiss}`;
  }

  if (kind === 'load' || kind === 'head') {
    const labelZh = kind === 'head' ? '头模' : '发模';
    const labelEn = kind === 'head' ? 'Head mesh' : 'Hair mesh';
    const extMatch = msg.match(/^UNSUPPORTED_FORMAT:(.+)$/i);
    if (extMatch) {
      const ext = extMatch[1];
      return isEn
        ? `Unsupported file format (${ext}). Only .glb, .gltf, and .obj meshes are supported.\nPlease export your model as .glb or .obj from Blender first.${dismiss}`
        : `暂不支持 ${ext} 格式，目前仅支持 .glb / .gltf / .obj 网格文件。\n请先在 Blender 中导出为 .glb 或 .obj 后再上传。${dismiss}`;
    }
    if (/^EMPTY_FILE$/i.test(msg)) {
      return isEn
        ? `${labelEn} file is empty (0 bytes). Please check the file and try again.${dismiss}`
        : `${labelZh}文件为空（0 字节），请检查文件是否完整后重新上传。${dismiss}`;
    }
    if (/No valid triangle mesh|未找到有效三角网格/i.test(msg)) {
      return isEn
        ? `No valid triangle mesh found in the ${labelEn.toLowerCase()} (it may contain only curves, point clouds, or empty nodes).\nVerify the export includes polygon mesh geometry.${dismiss}`
        : `${labelZh}中未找到有效三角网格（可能仅包含曲线、点云或空对象）。\n请确认导出时已勾选包含头发网格对象。${dismiss}`;
    }
    if (/Failed to download mesh|下载模型失败|Failed to fetch|NetworkError|Load failed/i.test(msg)) {
      const isGltf = Boolean(opts.filename && /\.gltf$/i.test(opts.filename));
      if (isGltf) {
        return isEn
          ? `Failed to load external resources referenced by this .gltf file (.bin / textures cannot be read from a single local upload).\nPlease export as a self-contained single .glb file instead.${dismiss}`
          : `无法读取该 .gltf 引用的外部 .bin 或贴图文件（浏览器单文件上传不支持外部依赖）。\n建议在 Blender 中导出为单文件自包含的 .glb 格式再上传。${dismiss}`;
      }
      return isEn
        ? `Failed to download ${labelEn.toLowerCase()} file. Please check your network connection and retry.${dismiss}`
        : `${labelZh}文件下载失败，请检查网络连接后重试。${dismiss}`;
    }
    if (/DRACO|Meshopt|KTX2|Unknown extension|unsupported.*extension/i.test(msg)) {
      return isEn
        ? `This file uses an unsupported compression or glTF extension.\nRe-export as a standard uncompressed .glb or .obj from Blender and retry.${dismiss}`
        : `模型使用了浏览器暂不支持的压缩或扩展格式。\n建议在 Blender 中重新导出为标准未压缩 .glb 或 .obj 后重试。${dismiss}`;
    }
    if (/out of memory|Array buffer allocation failed|RangeError/i.test(msg)) {
      return isEn
        ? `${labelEn} is too large for browser memory.\nDecimate the mesh in Blender first, or solve locally with the native Blender add-on.${dismiss}`
        : `${labelZh}文件过大导致浏览器内存不足。\n建议先在 Blender 适当减面再上传，或直接使用原生 Blender 插件解算。${dismiss}`;
    }
    if (/Invalid glTF|Unexpected token|JSON|Malformed|Invalid typed array|byteLength/i.test(msg)) {
      return isEn
        ? `Failed to parse ${labelEn.toLowerCase()} (file may be corrupted, non-standard, or missing external .bin).\nPlease re-export as a clean .glb or .obj file.${dismiss}`
        : `${labelZh}解析失败（文件可能损坏、格式不规范，或 .gltf 缺少外部 .bin）。\n建议重新导出标准 .glb 或 .obj 后上传。${dismiss}`;
    }
    return isEn
      ? `${labelEn} load failed: ${msg || 'Unknown error'}.${dismiss}`
      : `${labelZh}加载失败：${msg || '未知错误'}。${dismiss}`;
  }

  if (kind === 'export') {
    if (/out of memory|allocation failed|RangeError|Invalid array length/i.test(msg)) {
      return isEn
        ? `Browser ran out of memory while packaging the export file.\nTry exporting "Guides .abc" instead, lower Strand Count, or export via the native Blender add-on.${dismiss}`
        : `导出打包时浏览器内存不足。\n建议先尝试「仅导发 .abc」、适当降低发丝数量，或改用原生 Blender 插件导出。${dismiss}`;
    }
    return isEn
      ? `Export failed: ${msg || 'Unknown error'}. Please try again.${dismiss}`
      : `导出失败：${msg || '未知错误'}，请重试。${dismiss}`;
  }

  // kind === 'solve'
  const frontHintEn =
    opts.frontAxis && opts.frontAxis !== 0
      ? 'try another Front Axis (+X / -X / +Y / -Y or Auto) in bottom "Solve Hair"'
      : 'manually try Front Axis (+X / -X / +Y / -Y) in bottom "Solve Hair" instead of Auto';
  const frontHintZh =
    opts.frontAxis && opts.frontAxis !== 0
      ? '在底部「发丝解算」→「正脸朝向」切换其他方向（+X / -X / +Y / -Y 或 Auto）'
      : '在底部「发丝解算」→「正脸朝向」手动尝试 +X / -X / +Y / -Y（不要仅依赖 Auto）';

  if (/No complete scalp-to-tip streams with cavity clearance/i.test(msg)) {
    if (isEn) {
      const headHint = opts.hasHeadMesh
        ? ' 4) Clear the optional Head Mesh if it overlaps the hair.'
        : '';
      return (
        'No valid scalp-to-tip hair paths found (strands crossed the skull cavity or open boundaries).\n' +
        `Check: 1) Upright pose (click ↻90° in Import if sideways); 2) ${frontHintEn}; ` +
        '3) Solid closed hair block (split hair & Voxel Remesh in Blender if hair cards/thin sheets/full body).' +
        headHint +
        dismiss
      );
    }
    const headHint = opts.hasHeadMesh
      ? '；④ 若已导入可选头模，请先清除头模重试'
      : '';
    return (
      '未能生成有效发丝路径（候选发丝穿过颅骨空腔或破面边界）。\n' +
      `请检查：① 模型是否直立（躺倒请点导入区的 ↻90°）；② ${frontHintZh}；` +
      '③ 是否为封闭实体发块（发片/薄片或含身体模型请先在 Blender 分离头发并做 Voxel Remesh）' +
      headHint +
      '。' +
      dismiss
    );
  }

  if (/Head barrier leaves no complete pinned groom/i.test(msg)) {
    return isEn
      ? `Head collision mesh overlaps the hair volume too heavily, blocking all strands.\nAlign the head mesh with the hair, or clear the optional Head Mesh and retry.${dismiss}`
      : `碰撞头模与发块重叠过大，所有发丝均被头模阻挡。\n请检查头模尺寸与位置是否对齐，或清除「可选头模」后单独解算。${dismiss}`;
  }

  if (/Explicit scalp/i.test(msg)) {
    return isEn
      ? `The scalp region could not support valid hair roots (${msg}).\nTry checking pose / ${frontHintEn}, or use the native Blender add-on.${dismiss}`
      : `头皮区域未能生成足够的有效发根。\n请检查模型直立姿态，并${frontHintZh}，或改用原生 Blender 插件手动指定头皮区域。${dismiss}`;
  }

  if (/No supported lanes on the hair exterior|No exterior source triangles|no exterior hair triangles/i.test(msg)) {
    return isEn
      ? `No valid exterior hair surface or flow lanes detected.\nVerify the mesh is a solid closed hair block (not hair cards/open sheets), and ${frontHintEn}.${dismiss}`
      : `未能识别有效的外表面发丝流场。\n请确认上传的是封闭实体发块（非发片/薄片/破面），并${frontHintZh}。${dismiss}`;
  }

  if (/Facial aperture is ambiguous|select the world front axis/i.test(msg)) {
    return isEn
      ? `Could not auto-detect the facial front axis.\nSelect Front (+X / -X / +Y / -Y) manually in Solve Hair, or click ↻90° if the mesh is sideways.${dismiss}`
      : `无法自动判断正脸朝向。\n请在底部「发丝解算」中手动选择正脸方向（+X / -X / +Y / -Y），或先点击 ↻90° 扶正模型后重试。${dismiss}`;
  }

  if (/proximal crown has zero width|No nondegenerate source triangles|source mesh has no triangles/i.test(msg)) {
    return isEn
      ? `Source mesh is degenerate or has no valid triangles to fit the scalp.\nCheck the mesh geometry and re-export.${dismiss}`
      : `模型几何退化或缺少有效三角面，无法拟合发顶与头皮。\n请检查网格完整性后重新导出上传。${dismiss}`;
  }

  if (/Explicit head has no usable collision triangles/i.test(msg)) {
    return isEn
      ? `The optional Head Mesh has no usable collision triangles. Replace or clear it and retry.${dismiss}`
      : `导入的「可选头模」缺少有效碰撞三角面，请更换头模或清除后重试。${dismiss}`;
  }

  if (/SharedArrayBuffer|crossOriginIsolated|隔离环境/i.test(msg)) {
    return isEn
      ? `Browser multi-threaded isolation (SharedArrayBuffer) is not active.\nRefresh the page once (first load enables COOP/COEP), disable header-blocking extensions, or use latest Chrome / Edge.${dismiss}`
      : `浏览器尚未启用多线程安全隔离环境（SharedArrayBuffer）。\n请刷新页面重试（首次访问需等待隔离生效），或关闭拦截响应头的浏览器扩展并换用最新版 Chrome / Edge。${dismiss}`;
  }

  if (/初始化超时|timed out|unresponsive|无响应/i.test(msg)) {
    return isEn
      ? `WASM solver worker timed out or stopped responding.\nClose extra tabs on this site, hard-refresh (Ctrl+Shift+R), or switch to a lower thread count.${dismiss}`
      : `WASM 多线程求解器初始化超时或无响应。\n请关闭多余同源标签页后按 Ctrl+Shift+R 强制刷新，或调低线程数重试。${dismiss}`;
  }

  if (msg.startsWith('WASM ABI version mismatch')) {
    return isEn ? msg + dismiss : `WASM ABI 版本不匹配，请用 python build_wasm.py 重新构建并强制刷新。\n${msg}${dismiss}`;
  }

  if (/packing mismatch|ABI|version mismatch/i.test(msg)) {
    return isEn
      ? `Stale cached solver script detected. Please hard-refresh the page (Ctrl+Shift+R) and try again.${dismiss}`
      : `检测到浏览器缓存了旧版求解脚本，请按 Ctrl+Shift+R 强制刷新页面后重试。${dismiss}`;
  }

  if (/Worker script error|message transfer|deserialization|CompileError|LinkError|WebAssembly|Failed to fetch|Failed to load/i.test(msg)) {
    return isEn
      ? `Failed to initialize the WASM solver engine (network or browser restriction).\nRefresh the page, disable ad/script blockers, or use the native Blender add-on.${dismiss}`
      : `WASM 求解引擎加载或通信失败（可能受网络波动或浏览器扩展拦截影响）。\n请刷新页面或关闭拦截脚本的扩展后重试，也可改用原生 Blender 插件。${dismiss}`;
  }

  if (/out of memory|OOM|memory access out of bounds|RangeError|abort\(|allocation failed/i.test(msg)) {
    return isEn
      ? `Browser ran out of memory during solving.\nLower Strand Count / thread count, or use the native Blender add-on for unrestricted local solving.${dismiss}`
      : `浏览器内存不足导致解算中断。\n建议降低「发丝数量」或线程数，或改用原生 Blender 插件完成本地解算。${dismiss}`;
  }

  if (/exceeds Blender's point domain|Trace sample limit exceeded/i.test(msg)) {
    return isEn
      ? `Strand point count exceeded the solver limit. Lower Strand Count or Points per Curve and retry.${dismiss}`
      : `发丝总点数超出单次解算上限，请适当降低「发丝数量」或「单根点数」后重试。${dismiss}`;
  }

  return isEn
    ? `Solve failed: ${msg || 'Unknown error'}.\nCheck upright pose, ${frontHintEn}, or try the native Blender add-on.${dismiss}`
    : `求解失败：${msg || '未知错误'}。\n请检查模型直立与封闭性、${frontHintZh}，或改用原生 Blender 插件解算。${dismiss}`;
}

export function formatSolveError(rawError: string, hasHeadMesh: boolean): string {
  return formatAppError('solve', rawError, { hasHeadMesh });
}
