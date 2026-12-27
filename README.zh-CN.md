<p align="right">
  <a href="./README.md">English</a> · <strong>简体中文</strong> · <a href="https://baitouwuya.github.io/any-hair/">在线体验 WebGPU 版 →</a> · <a href="https://github.com/baitouwuya/any-hair/releases/tag/v1.4.3">下载正式版 (v1.4.3)</a> · <a href="./docs/cli.md">CLI 文档</a> · <a href="./docs/mcp_setup.md">MCP 配置</a>
</p>

<p align="center">
  <a href="https://baitouwuya.github.io/any-hair/">
    <img src="./assets/readme/zh/hero.webp" width="100%" alt="AnyHair v1.4.3：一键将任意多边形发块与胡须网格转化为可梳理、可贴头、可驱动物理的 3D 体积毛发与 Beta 版发片，覆盖 Blender 5.3+、独立 CLI/MCP 与浏览器 WebGPU，右侧为多边形网格到实机三维毛发的真实前后对比。">
  </a>
</p>

<p align="center">
  <a href="https://github.com/baitouwuya/any-hair/releases/tag/v1.4.3"><img src="https://img.shields.io/badge/release-v1.4.3-2563eb?style=flat-square" alt="Release v1.4.3"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-16a34a?style=flat-square" alt="Apache-2.0 License"></a>
  <a href="https://baitouwuya.github.io/any-hair/"><img src="https://img.shields.io/badge/WebGPU-%E5%9C%A8%E7%BA%BF%E4%BD%93%E9%AA%8C-0284c7?style=flat-square" alt="WebGPU 在线体验"></a>
  <img src="https://img.shields.io/badge/Blender-5.3+-ea580c?style=flat-square" alt="Blender 5.3+">
  <img src="https://img.shields.io/badge/pipeline-UE5_%C2%B7_Maya_%C2%B7_CLI_%C2%B7_MCP-334155?style=flat-square" alt="UE5, Maya, CLI, MCP">
</p>

面向 **Blender 5.3+**、**独立 CLI / MCP** 与 **WebGPU** 的**实时三维毛发与发丝转换工具套件**：将 AI 生成或手工雕刻的多边形头发与胡须网格（[Tripo Studio](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607) / ZBrush / Blender Sculpt `.glb` · `.fbx` · `.obj`）**约 2 秒、100% 本地**一键转换为可直接用于生产的 3D 发丝曲线（`CURVES` / `.abc` / Maya XGen）与 **Beta 版发片（`.glb` + 自动烘焙图集）**。

> **浏览器零安装直接体验：** [打开 AnyHair WebGPU Studio →](https://baitouwuya.github.io/any-hair/)
> **使用 Tripo 生成 AI 3D 发块模型：** [立即体验 Tripo Studio（创作者邀请）→](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607)

### 为什么选择 AnyHair？

| | |
| :--- | :--- |
| **约 2 秒极速 · 100% 本地低配能跑** | 无需云端排队，也不挑高端大显存显卡；C++20 原生内核 + BVH4 SIMD，并支持 Windows D3D11 GPU 加速。 |
| **复杂发型与原生胡须通吃** | 兼顾二次元双马尾、丸子头、双麻花辫、分层刘海与呆毛，以及写实人物头发与多档胡须预设（`stubble` → `long`）。 |
| **打通主流三维制作管线** | 导出原生 Blender `CURVES`、Unreal Engine / MetaHuman `.abc`、可编辑 Maya XGen、Beta 版发片（`.glb` + PNG 图集），并自带 `anyhair` CLI 与 `anyhair-mcp`。 |
| **可梳理、可直接接物理** | 支持一键 `SCULPT_CURVES` 交互梳发，并可联动开源扩展 [GPU XPBD World](https://github.com/baitouwuya/blender-gpu-xpbd) 实现实时 GPU 物理晃动。 |

---

<p align="center">
  <img src="./assets/readme/zh/section-proof.svg" width="100%" alt="01 实机成果与视频演示：先看真实渲染效果，再了解技术细节。">
</p>

<p align="center">
  <img src="./assets/readme/zh/proof-board.webp" width="100%" alt="AnyHair v1.4.3 实机渲染画廊：UE 5.9 银发交互物理、最新 V8 表情贴皮实机、雕刻胡须网格对半对比原生蓬松体积胡须，以及二次元双马尾、呆毛卷发与头顶自然发缝实机效果。">
</p>

*上方所有画面均为 Unreal Engine 5.9 与 Blender Cycles 实机渲染成果（零概念假图），完整三维体积头发、原生面部毛发 / 胡须管线以及 Beta 版发片流程均已在 `v1.4.3` 发布。*

### 视频实录演示

点击下方动态预览即可观看完整压缩版高清 MP4 视频（单个均 `< 5 MB`）：

| UE 5.9 四通道面捕毛发实录 | 写实角色发丝与动态展示 | 四风格立体毛发转台与物理 |
| :---: | :---: | :---: |
| [![UE 5.9 四通道面捕毛发预览](./docs/media/showcase_oldman_ue59_mocap_preview.webp)](./docs/media/showcase_oldman_ue59_mocap.mp4) | [![写实角色发丝展示](./docs/media/showcase_character_groom_preview.webp)](./docs/media/showcase_character_groom.mp4) | [![四风格立体毛发展示](./docs/media/showcase_4style_quad_preview.webp)](./docs/media/showcase_4style_quad.mp4) |
| [观看高清 MP4（1.58 MB）](./docs/media/showcase_oldman_ue59_mocap.mp4) | [观看高清 MP4（4.2 MB，含音频）](./docs/media/showcase_character_groom.mp4) | [观看高清 MP4（3.1 MB）](./docs/media/showcase_4style_quad.mp4) |

### 浏览器端工作台（WebGPU + WASM64）

内置 **27 套发型样例**并支持拖拽上传自定义 `.glb` / `.obj` 模型，提供 **4 语言界面（`中文 / EN / 日本語 / 한국어`）**、3D 体积 Self-AO 着色、**Beta 版发片模式（WebGPU 实时着色 + XPBD 动效 + `.glb` 导出）**、甩头物理预览，以及 `.abc` / Maya XGen 一键导出：

<p align="center">
  <a href="https://baitouwuya.github.io/any-hair/">
    <img src="./docs/media/webgpu_studio_home.png" width="100%" alt="AnyHair WebGPU Studio 浏览器端工作台实拍，内置 27 套样例、实时毛发解算预览与一键导出。">
  </a>
</p>

---

<p align="center">
  <img src="./assets/readme/zh/section-pipeline.svg" width="100%" alt="02 工作流与架构：输入多边形发块，输出多引擎可用毛发。">
</p>

<p align="center">
  <img src="./assets/readme/zh/workflow.svg" width="100%" alt="AnyHair 四阶段生产管线：多边形发块网格经由 C++20、D3D11 与 WASM64 原生内核、实时梳发与物理联动输出至 UE、Blender、Maya XGen 与 CLI。">
</p>

---

<p align="center">
  <img src="./assets/readme/zh/section-start.svg" width="100%" alt="03 快速开始：浏览器零安装体验、Blender 插件或独立 CLI。">
</p>

### 1 · 浏览器直接体验（零安装）

使用支持 WebGPU 的 Chrome / Edge 打开 **[AnyHair WebGPU Studio](https://baitouwuya.github.io/any-hair/)**，选择 **27 套内置样例**或上传自己的发块网格即可实时解算并导出。

### 2 · Blender 5.3+ 插件安装（`v1.4.3`）

1. 前往 **[GitHub Releases (`v1.4.3`)](https://github.com/baitouwuya/any-hair/releases/tag/v1.4.3)** 下载对应平台的插件包（`windows-x64` / `macos-arm64` / `linux-x64`）。
2. 在 Blender 中打开 `编辑 > 偏好设置 > 获取扩展（Get Extensions）> 从磁盘安装（Install from Disk）` 安装压缩包。
3. 选中发块或胡须网格，打开 `3D 视图 > N 面板 > AnyHair`，选择 **发丝曲线**（头发 / 面部毛发）或 **发片头发（Beta）** 一键转换。

### 3 · 独立命令行工具（`anyhair`，无需安装 Blender）

从 **[Releases (`v1.4.3`)](https://github.com/baitouwuya/any-hair/releases/tag/v1.4.3)** 下载内嵌原生 C++20 库的独立 Wheel 包（支持 **Windows x64** 与 **macOS Apple Silicon**），或解压便携压缩包：

```bash
# 安装独立 Wheel 包（也可使用：uv tool install <wheel>）
pip install anyhair-1.4.3-py3-none-win_amd64.whl

# 1. 检查原生求解器环境（ABI 101 + Cards v1/v2）
anyhair doctor --json

# 2. 导出 Unreal/Blender Groom (.abc) + Maya XGen + 头皮 OBJ
anyhair groom path/to/hair.glb -o out_groom/ --format ue-abc,xgen,scalp-obj --preset STANDARD --json

# 3. 生成 Beta 版发片网格（.glb + 自动烘焙 PNG 图集）
anyhair cards path/to/hair.glb -o cards.glb --style REALISTIC --export-atlas-pngs --json
```

完整命令行参数（头发、胡须、Beta 发片、多部件 `.glb` 与 `anyhair convert`）请参阅 **[docs/cli.md](./docs/cli.md)**。

### 4 · AI Agent 自动化（`anyhair-mcp`）

内置 MCP 服务（`anyhair-mcp`），支持无头预览渲染与 Blender 实时桥接，便于 AI Agent 自动完成网格检查、转换与参数迭代。配置步骤见 **[docs/mcp_setup.md](./docs/mcp_setup.md)**。

<details>
<summary><strong>从源码本地编译打包（Windows / macOS / Linux）与本地启动 WebGPU Studio</strong></summary>

推荐 Python 3.11+（macOS 自带 Python 3.9 亦可运行）及 C++20 编译器：

```bash
# 仅编译打包 Blender 插件 -> dist/any_hair-1.4.3-{platform}.zip
python3 build.py

# 同时编译打包 Blender 插件 + 独立 CLI 编译包（zip 与 wheel）
python3 build.py --with-cli
```

本地启动 WebGPU Studio：

```bash
cd web
pnpm install
pnpm dev
```

</details>

---

<p align="center">
  <img src="./assets/readme/zh/section-capabilities.svg" width="100%" alt="04 核心能力与物理联动：面向真实角色生产管线打造。">
</p>

### 核心能力

| 模块 | 亮点说明 |
| :--- | :--- |
| **立体头发曲线** | 支持最高 500 万面头发网格（含发片源网格），基于 **Macro Master Guides 稀疏主引导线**构建 4 层立体发丝，稳妥处理自然分缝、发旋、分层刘海、双麻花辫、收敛呆毛以及双马尾/马尾束口收束。 |
| **原生面部毛发 / 胡须** | 独立面部毛发求解器（`stubble / scruffy / short / full / long`），支持角色头模显式绑定与表情驱动下自然贴合。 |
| **本地极速与低配友好** | 统一 C++20 内核（`ABI 101` + Cards `v1`/`v2`），配备 4 路 BVH4 SIMD（原生提速约 2.2×）、Windows **D3D11 GPU 加速**（带精确 CPU 回退）、远原点重基准与显存预算化 `wasm64`/`wasm32` WebGPU 打包。 |
| **发片头发（Beta）** | 跨 **Blender、CLI 与 WebGPU Studio** 持续开发：提供写实（`REALISTIC`）与二次元（`ANIME`）模式、`LOW/MEDIUM/HIGH/ULTRA` 多档面数预算、多通道图集烘焙（Albedo+Alpha / Normal+Flow / Data）及 `.glb` + 独立 PNG 图集导出。 |
| **实时 Look-dev 与梳发** | Blender 与 CLI 共享预设（`Default / Realistic Fine / Tousled`），支持 **Principled Hair BSDF `CHIANG` / `HUANG` 切换**、可选羽化哑光头皮底盖、实时参数微调与一键进出 `SCULPT_CURVES`。 |
| **多引擎导出与 MCP** | 导出 5 µm 精确三次 Bézier `.abc`（UE5/MetaHuman 与 Blender）、可编辑 Maya XGen 工程包、Beta 发片 `.glb`、头皮 `.obj`，并内置 `anyhair-mcp` 与 Blender 实时桥接。 |

### 输出与平台兼容矩阵

| 目标平台 | 输出格式 | 说明 |
| :--- | :--- | :--- |
| **Blender 5.3+** | 原生 `CURVES` + 头皮 | 完整面板、`SCULPT_CURVES`、Principled Hair BSDF（`CHIANG` / `HUANG`）、一键挂载 GPU XPBD 物理 |
| **Unreal Engine / MetaHuman** | Alembic `.abc`（5 µm 三次 Bézier） | 直接对接 UE Groom 导入、物理绑定与 MetaHuman 角色流程 |
| **Maya XGen** | 可编辑 XGen 工程包 | 完整保留导发结构与头皮绑定，便于二次梳理与渲染 |
| **游戏引擎（Beta）** | `.glb` + 自动烘焙 PNG 图集 | `REALISTIC` / `ANIME` 发片流程（Beta），支持 `LOW`–`ULTRA` 预算与骨骼动效导出 |
| **WebGPU 浏览器工作台** | `.abc` · Maya XGen · `.glb` | 零安装 Chrome/Edge 在线体验，27 套样例、4 语言 UI 与实时甩头物理 |
| **CLI 与 MCP 自动化** | `ue-abc`、`xgen`、`scalp-obj`、`glb`、`gltf`、`obj`、`blend` | 纯无头批处理、确定性 JSON 输出、SHA-256 `manifest.json`、Blender 实时桥接 |

<details>
<summary><strong><code>v1.4.3</code> 主要更新内容</strong></summary>

- **Realistic Cards v2 升级（Beta）：** 升级大波浪中/内层立体波浪层次、恢复斜向冠顶编发与多节垂辫绳结、优化贴合内扣刘海并压低发片穿插，同步升级 WebGPU 宏引导线 XPBD 物理重拟合（仍处于 Beta 阶段）。
- **复杂发型与发根修复：** 新增多马尾扎口收束通道、侧颊薄壁螺旋侧发保护与高颅顶前刘海径向放行、开放/闭合头骨 BVH 防穿模、贴头麻花辫接缝与颞部暗坑修复（~580–605 根 C² 主引导线与 64k 精确绑定）。
- **WebGPU Studio 4 语言界面：** 新增 `中文 / EN / 日本語 / 한국어` 磨砂语言切换器、顶部水平模式标签栏，并接入 `@baitouwuya/webgpu-xpbd` 实时物理预览。
- **Look-dev 与统一预设：** 新增 Principled Hair BSDF `CHIANG` / `HUANG` 切换、可选羽化哑光头皮底盖、Cycles 24 弹射预览棚与 Addon/CLI 统一预设注册表。

</details>

### GPU 头发物理联动

配合开源物理扩展 **[GPU XPBD World](https://github.com/baitouwuya/blender-gpu-xpbd)**（[v1.0.6 正式版](https://github.com/baitouwuya/blender-gpu-xpbd/releases/tag/v1.0.6)，Apache-2.0），即可在 Blender 内一键完成高速 GPU 头发物理模拟与缓存烘焙：

1. 同时启用 **AnyHair** 与 **GPU XPBD World**，生成毛发后在 `AnyHair` 面板一键挂载 **GPU Hair Dynamics**。
2. 修改器栈自动按 `Finish → UV Deform → GPU Hair Dynamics` 顺序排列（默认 1,536 根导发、16 个采样点、2 个硬固定点及 0.85 内禀曲率保持）。
3. 设好帧段与碰撞体后，在 GPU XPBD World 中执行 **Bake GPU Cache** 即可获得流畅可渲染动画缓存。

<details>
<summary><strong>原生求解内核与 GPU XPBD World 技术细节（ABI 101 / HAIR_GUIDE_BAKE_ABI 4）</strong></summary>

`v1.4.3` 先在 `Groom | Scalp` 到发梢之间建立完整导发，再沿平行传输的导发截面采样每根发丝的三维偏移，并预留向后兼容的神经网络流场先验接口（`mtg_solve_groom_with_prior`）：

- `xpbd_bind_u` 保留每根发丝对应导发的弧长坐标，独立的 `xpbd_surface_hold` 按实际物理长度平滑退出贴头皮区域，默认渲染带根色的哑光 UV 代理头皮。
- 针对扎发结构，曲线域的 `xpbd_tie_group` 与 `xpbd_tie_index` 记录收束束组及最后一个贴头控制点；`xpbd_tail_u` 按束的共同纵向截面对齐不同长度发丝。
- `xpbd_structure_id` 将雕塑发绺、辫股及发尾外层绑定到各自的单条宏观导发，`xpbd_structure_mount` 记录额外的局部附着点。
- 动力学烘焙对接 `HAIR_GUIDE_BAKE_ABI = 4`，配合 `XPBD_HAIR_FLAG_REST_CHORDS` 与向量化 `HairBundleStabilizer`，保留 `xpbd_surface_hold` 完全固定的发根前缀并平滑过渡到随导发动摆的局部造型。

</details>

---

## 参与贡献与开源协议

项目持续维护并积极高频迭代更新，欢迎通过 [GitHub Issues](https://github.com/baitouwuya/any-hair/issues) 提交问题反馈、样例网格或 Pull Request。如果 AnyHair 对你的工作流有帮助，欢迎点个 **Star** 支持！

本项目基于 **[Apache License 2.0](./LICENSE)** 协议开源。
