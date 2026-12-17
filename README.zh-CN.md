# AnyHair (`any-hair` / `any_hair`)

[English](README.md) | **简体中文** | **[在线体验 WebGPU 版 →](https://baitouwuya.github.io/any-hair/)** | **[下载正式版 (`v1.0.0`)](https://github.com/baitouwuya/any-hair/releases/tag/v1.0.0)**

面向 **Blender 5.3+** 与 **WebGPU** 的**零门槛活动头发工具套件**：将 AI 生成或雕刻的多边形发块网格（[Tripo](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607) / ZBrush / Blender Sculpt `.glb` / `.fbx` / `.obj`）一键转换为可直接梳发、贴合角色并接入物理动效的原生 **Blender Hair Curves（`CURVES`）** 与 **发片头发（Hair Cards，持续迭代中）**。

> **浏览器直接体验（AnyHair WebGPU Studio）：** https://baitouwuya.github.io/any-hair/
> **使用 Tripo 生成 AI 3D 发块模型：** [立即体验 Tripo Studio（创作者邀请）](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607)

[![AnyHair WebGPU Studio 主页渲染图](docs/media/webgpu_studio_home.png)](https://baitouwuya.github.io/any-hair/)

## 效果展示

点击下方动态预览即可直接观看完整压缩版高清 MP4 视频（单个均 `< 5 MB`）：

| 写实角色发丝与动态展示 | 四风格立体毛发转台与物理展示 |
| :---: | :---: |
| [![写实角色发丝展示](docs/media/showcase_character_groom_preview.webp)](docs/media/showcase_character_groom.mp4) | [![四风格立体毛发展示](docs/media/showcase_4style_quad_preview.webp)](docs/media/showcase_4style_quad.mp4) |
| [观看完整高清 MP4（4.2 MB，含音频）](docs/media/showcase_character_groom.mp4) | [观看完整高清 MP4（3.1 MB）](docs/media/showcase_4style_quad.mp4) |

## 核心能力（`v1.0.0`）

- **一键网格转体积毛发（Mesh to Groom）**：将最高 500 万面的多边形发块转换为四层三维体积填充、零内腔断茬、带 UV 代理头皮与非破坏修改器栈的 Blender 原生可雕刻毛发曲线。
- **BVH4 原生与 WASM SIMD128 加速**：基于统一 C++20 求解内核（**ABI 101**），引入 4 路 BVH4 SSE2 / SIMD128 加速（原生提速约 2.2×），Web 端支持 `wasm64` (16 GB) / `wasm32` 双引擎。
- **显式头皮绑定与预设头皮自动拟合**：支持自动拟合代理头皮或直接绑定角色头模/头皮网格（`Character Head`），实现零裁剪平滑避让、一键 Shrinkwrap 缩裹跟随，并内置 Auto C-curl 与头顶呆毛精修。
- **内腔闭合衬壁自动剔除与连续铺发**：自动排除闭合发壳内部朝内/被遮挡的内衬壁面，采用局部球面经线圆弧发根起拱与连续颅区铺发，杜绝横跨颅腔的斜拉乱丝；支持自然中分/偏分/旋涡、刘海与脸侧独立分层、立体编发与双侧高扎发收束。
- **侧边栏实时造型、着色与多引擎导出**：在 `3D 视图 > N 面板 > AnyHair` 内直接调节 `Children`、`Density`、`Radius Scale`、`Clump`、`Flyaways`，支持源纹理发色、意式深棕琥珀挑染、冰晶蓝、香槟金、自定义三段渐变与 Chiang 物理黑色素模式，一键进出 `SCULPT_CURVES` 梳发，并支持导出 **Unreal / Blender Groom `.abc`** 与 **Maya XGen 完整导入包**（`.abc` 曲线 + 绑定头皮 + 一键 `.py` 加载脚本）。
- **AnyHair WebGPU Studio (`web/`)**：内置浏览器端 WebGPU + WASM 实时解算预览工作台，提供 27 套内置样例、实时 **3D 体积发丝自遮蔽（Self-AO）**、XPBD 甩头物理预览、中/英文双语切换、上传模型自动修复（微缝焊接/绕序/Alpha 黑边与薄发片诊断）以及 Alembic / Maya XGen 导出 —— **[在线打开体验](https://baitouwuya.github.io/any-hair/)**。
- **发片头发生成（Hair Cards · Beta 迭代中）**：支持多层立体拱形/V 折发片网格、UV 排布与发片贴图材质生成，并可直接导出 glTF 2.0（`.glb/.gltf`）。

## 下载与安装（`v1.0.0`）

### 方式一：直接下载预编译插件（推荐）

前往 **[GitHub Releases (`v1.0.0`)](https://github.com/baitouwuya/any-hair/releases/tag/v1.0.0)** 下载对应平台压缩包，在 **Blender 5.3+** 中打开：

`编辑 > 偏好设置 > 获取扩展（Get Extensions）> 从磁盘安装（Install from Disk）`

### 方式二：从源码本地编译打包

在项目根目录运行（推荐 Python 3.11+，macOS 自带 Python 3.9 亦可直接运行）：

```bash
python3 build.py
```

各平台扩展安装包输出至 `dist/` 目录：

- Windows（`x64`）：`dist/any_hair-1.0.0-windows-x64.zip`
- macOS（`arm64` / Apple Silicon，需安装 Xcode Command Line Tools）：`dist/any_hair-1.0.0-macos-arm64.zip`
- Linux（`x64`）：`dist/any_hair-1.0.0-linux-x64.zip`

### WebGPU Studio 本地启动

```bash
cd web
pnpm install
pnpm dev
```

## 原生内核与 GPU XPBD 物理联动

`v1.0.0` 使用统一 C++20 原生求解内核（ABI 101）。先在 `Groom | Scalp` 到发梢之间建立完整导发，再沿平行传输的导发截面采样每根发丝的三维偏移。发丝的 `xpbd_bind_u` 保留同一条导发的弧长坐标，独立的 `xpbd_surface_hold` 按实际长度平滑退出贴头皮区域，默认渲染带根色的哑光 UV 头皮。

扎发的三维收束位置使用曲线域的 `xpbd_tie_group` 和 `xpbd_tie_index`，分别记录束组和最后一个贴头控制点；`xpbd_tail_u` 按束的共同纵向截面对齐不同长度的发丝；`xpbd_structure_id` 将雕塑发绺、辫股及发尾外层绑定到各自的单条宏观导发；`xpbd_structure_mount` 记录额外的局部附着点。烘焙时保留 `xpbd_surface_hold` 完全固定的前缀，释放段以实际弧长过渡到随导发动摆的局部造型。

原生动力学烘焙配合 **[GPU XPBD World](https://github.com/baitouwuya/blender-gpu-xpbd) 1.0.6**（即将开源，`HAIR_GUIDE_BAKE_ABI = 4`）使用：启用两个扩展后，在 `AnyHair` 面板一键挂载 GPU Hair Dynamics（默认 1,536 根导发、16 个采样点、2 个硬固定点及 0.85 内禀曲率保持系数，配合 `XPBD_HAIR_FLAG_REST_CHORDS` 与 `HairBundleStabilizer`）。修改器按 `Finish → UV Deform → GPU Hair Dynamics` 顺序排列，设好帧段与碰撞体后即可在 GPU XPBD World 中运行 `Bake GPU Cache`。

## 开源协议

本项目基于 [Apache License 2.0](LICENSE) 协议开源。
