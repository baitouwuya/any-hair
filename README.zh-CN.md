<p align="right">
  <a href="./README.md">English</a> · <strong>简体中文</strong> · <a href="https://baitouwuya.github.io/any-hair/">在线体验 WebGPU 版 →</a> · <a href="https://github.com/baitouwuya/any-hair/releases/tag/v1.4.0">下载正式版 (v1.4.0)</a> · <a href="./docs/cli.md">CLI 文档</a> · <a href="./docs/mcp_setup.md">MCP 配置</a>
</p>

<p align="center">
  <a href="https://baitouwuya.github.io/any-hair/">
    <img src="./assets/readme/zh/hero.webp" width="100%" alt="AnyHair v1.4.0：一键将任意多边形发块与胡须网格转化为可梳理、可贴头、可驱动物理的 3D 体积毛发与 Beta 版发片，覆盖 Blender 5.3+、独立 CLI/MCP 与浏览器 WebGPU，右侧为多边形网格到实机三维毛发的真实前后对比。">
  </a>
</p>

面向 **Blender 5.3+**、**独立 CLI / MCP** 与 **WebGPU** 的**零门槛活动毛发工具套件**：将 AI 生成或雕刻的多边形头发与胡须网格（[Tripo Studio](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607) / ZBrush / Blender Sculpt `.glb` · `.fbx` · `.obj`）一键转换为可直接梳发、贴合角色并接入物理动效的原生 **Blender Hair Curves（`CURVES`）**、**Beta 版发片头发（`.glb` + 自动烘焙图集）**、**Unreal Engine `.abc` 毛发**与**可编辑 Maya XGen 工程包**。

> **浏览器零安装直接体验：** [打开 AnyHair WebGPU Studio →](https://baitouwuya.github.io/any-hair/)
> **使用 Tripo 生成 AI 3D 发块模型：** [立即体验 Tripo Studio（创作者邀请）→](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607)

---

<p align="center">
  <img src="./assets/readme/zh/section-proof.svg" width="100%" alt="01 实机成果与视频演示：先看真实渲染效果，再了解技术细节。">
</p>

<p align="center">
  <img src="./assets/readme/zh/proof-board.webp" width="100%" alt="AnyHair v1.2.0 实机渲染画廊：UE 5.9 银发交互物理、最新 V8 表情贴皮实机、雕刻胡须网格对半对比原生蓬松体积胡须，以及二次元双马尾、呆毛卷发与头顶自然发缝实机效果。">
</p>

*上方所有画面均为 Unreal Engine 5.9 与 Blender Cycles 实机渲染成果（零概念假图），完整三维体积头发、原生面部毛发 / 胡须管线以及 Beta 版发片流程均已在 `v1.4.0` 发布。*

### 视频实录演示

点击下方动态预览即可观看完整压缩版高清 MP4 视频（单个均 `< 5 MB`）：

| UE 5.9 四通道面捕毛发实录 | 写实角色发丝与动态展示 | 四风格立体毛发转台与物理 |
| :---: | :---: | :---: |
| [![UE 5.9 四通道面捕毛发预览](./docs/media/showcase_oldman_ue59_mocap_preview.webp)](./docs/media/showcase_oldman_ue59_mocap.mp4) | [![写实角色发丝展示](./docs/media/showcase_character_groom_preview.webp)](./docs/media/showcase_character_groom.mp4) | [![四风格立体毛发展示](./docs/media/showcase_4style_quad_preview.webp)](./docs/media/showcase_4style_quad.mp4) |
| [观看高清 MP4（1.58 MB）](./docs/media/showcase_oldman_ue59_mocap.mp4) | [观看高清 MP4（4.2 MB，含音频）](./docs/media/showcase_character_groom.mp4) | [观看高清 MP4（3.1 MB）](./docs/media/showcase_4style_quad.mp4) |

### 浏览器端工作台（WebGPU + WASM64）

内置 27 套发型样例并支持拖拽上传自定义 `.glb` / `.obj` 模型，直接在浏览器中体验 3D 体积 Self-AO 着色、**Beta 版发片模式（WebGPU 实时着色 + XPBD 动效 + `.glb` 导出）**、甩头物理预览，以及 `.abc` / Maya XGen 导出：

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

使用支持 WebGPU 的 Chrome / Edge 打开 **[AnyHair WebGPU Studio](https://baitouwuya.github.io/any-hair/)**，选择 27 套内置样例或上传自己的发块网格即可实时解算并导出。

### 2 · Blender 5.3+ 插件安装（`v1.4.0`）

1. 前往 **[GitHub Releases (`v1.4.0`)](https://github.com/baitouwuya/any-hair/releases/tag/v1.4.0)** 下载 `any_hair-1.4.0-windows-x64.zip`。
2. 在 Blender 中打开 `编辑 > 偏好设置 > 获取扩展（Get Extensions）> 从磁盘安装（Install from Disk）` 安装压缩包。
3. 选中发块或胡须网格，打开 `3D 视图 > N 面板 > AnyHair`，选择 **发丝曲线**（头发 / 面部毛发）或 **发片头发（Beta）** 一键转换，即刻获得原生 `CURVES` 毛发或游戏可用发片网格。

### 3 · 独立命令行工具与 MCP 服务（`anyhair` / `anyhair-mcp`，无需安装 Blender）

从 **[Releases (`v1.4.0`)](https://github.com/baitouwuya/any-hair/releases/tag/v1.4.0)** 下载内嵌原生 C++20 DLL 的独立 Wheel 包，或解压便携压缩包 `anyhair-cli-1.4.0-windows-x64.zip`：

```bash
# 安装独立 Wheel 包（也可使用：uv tool install anyhair-1.4.0-py3-none-win_amd64.whl）
pip install anyhair-1.4.0-py3-none-win_amd64.whl

# 检查原生求解器环境（ABI 101 + Cards v1/v2），随后即可执行网格体检与批量导出
anyhair doctor --json

# 生成 Beta 版发片网格（.glb + 自动烘焙 PNG 图集）
anyhair cards path/to/hair.glb -o cards.glb --style REALISTIC --export-atlas-pngs --json
```

完整命令行参数（头发、胡须、Beta 发片与多部件 `.glb`）请参阅 **[docs/cli.md](./docs/cli.md)**；如需接入 AI Agent 的 MCP 自动化工作流，请参阅 **[docs/mcp_setup.md](./docs/mcp_setup.md)**。

<details>
<summary><strong>从源码本地编译打包（Windows / macOS / Linux）与本地启动 WebGPU Studio</strong></summary>

推荐 Python 3.11+（macOS 自带 Python 3.9 亦可运行）及 C++20 编译器：

```bash
# 仅编译打包 Blender 插件 -> dist/any_hair-1.4.0-{platform}.zip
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

| 模块 | `v1.4.0` 实际产出能力 |
| :--- | :--- |
| **发片头发流程（Hair Cards · Beta）** | 跨 **Blender、CLI 与 WebGPU Studio** 提供原生 C++20/WASM **Beta 版发片流程**：`v1.4.0` 大幅重构 **Realistic Cards v2** 管线并接入 Macro Master Guides，新增额前刘海专场补全与致密底层托底、按需冠顶微封补与发辫末端流苏 XPBD 摆尾驱动，同时支持二次元（`ANIME`）风格、`LOW/MEDIUM/HIGH/ULTRA` 多档面数预算、多通道图集烘焙与一键导出 `.glb` / 独立 PNG 图集。 |
| **立体头发与原生面部毛发** | 支持最高 500 万面头发与胡须网格，配备 **工作流级稀疏主引导线（Macro Master Guides，~580–605 根 C² 导发）**、**多马尾扎口收束通道**、侧颊薄壁螺旋侧发保护与高颅顶前刘海径向放行，配合开放/闭合头骨 BVH 防穿模、贴头麻花辫接缝与颞部暗坑修复，以及原生 **面部毛发 / 胡须求解器**（`stubble / scruffy / short / full / long`）。 |
| **显式头皮绑定与复杂发型** | 直接绑定角色头模（`Character Head`）或自动拟合代理头皮（CLI 与 Web 均支持多部件 `.glb` 部件筛选）；消除头皮环形回环与束口 U 形折返，支持自然分缝、发旋、分层刘海、收敛呆毛、双马花辫/贴头浮雕麻花辫与双马尾/马尾束口收束。 |
| **统一预设与实时 Look-dev** | Blender 与 CLI 共享预设注册表，同步提供头发预设（`Default / Realistic Fine / Tousled`）与面部预设；新增 **Principled Hair BSDF `CHIANG` / `HUANG` 切换**、可选**羽化哑光头皮底盖**与 Cycles 24 弹射预览，支持实时参数微调与一键进出 `SCULPT_CURVES` 梳发。 |
| **原生性能（C++20 + GPU）** | 统一 C++20 求解内核（`ABI 101` + Cards `v1`/`v2`），配备 4 路 BVH4 SIMD（原生提速约 2.2×）、Windows **D3D11 GPU 表面查询与曲线松弛加速**（带精确 CPU 回退）、大场景远原点自动重基准与显存预算化 `wasm64`/`wasm32` 打包。 |
| **多引擎导出与 MCP 服务** | 导出 **5 µm 精确三次 Bézier 细分的 Unreal / Blender Groom `.abc`**、**可编辑 Maya XGen 工程包**、**Beta 发片 `.glb`** 与头皮 `.obj`，并内置 **MCP Server（`anyhair-mcp`）**、无头渲染预览与 Blender 实时桥接 —— 详见 [docs/mcp_setup.md](./docs/mcp_setup.md)。 |

### GPU 头发物理联动

配合开源物理扩展 **[GPU XPBD World](https://github.com/baitouwuya/blender-gpu-xpbd)**（[v1.0.6 正式版](https://github.com/baitouwuya/blender-gpu-xpbd/releases/tag/v1.0.6)，Apache-2.0），即可在 Blender 内一键完成高速 GPU 头发物理模拟与缓存烘焙：

1. 同时启用 **AnyHair** 与 **GPU XPBD World**，生成毛发后在 `AnyHair` 面板一键挂载 **GPU Hair Dynamics**。
2. 修改器栈自动按 `Finish → UV Deform → GPU Hair Dynamics` 顺序排列（默认 1,536 根导发、16 个采样点、2 个硬固定点及 0.85 内禀曲率保持）。
3. 设好帧段与碰撞体后，在 GPU XPBD World 中执行 **Bake GPU Cache** 即可获得流畅可渲染动画缓存。

<details>
<summary><strong>原生求解内核与 GPU XPBD World 技术细节（ABI 101 / HAIR_GUIDE_BAKE_ABI 4）</strong></summary>

`v1.4.0` 先在 `Groom | Scalp` 到发梢之间建立完整导发，再沿平行传输的导发截面采样每根发丝的三维偏移，并预留向后兼容的神经网络流场先验接口（`mtg_solve_groom_with_prior`）：

- `xpbd_bind_u` 保留每根发丝对应导发的弧长坐标，独立的 `xpbd_surface_hold` 按实际物理长度平滑退出贴头皮区域，默认渲染带根色的哑光 UV 代理头皮。
- 针对扎发结构，曲线域的 `xpbd_tie_group` 与 `xpbd_tie_index` 记录收束束组及最后一个贴头控制点；`xpbd_tail_u` 按束的共同纵向截面对齐不同长度发丝。
- `xpbd_structure_id` 将雕塑发绺、辫股及发尾外层绑定到各自的单条宏观导发，`xpbd_structure_mount` 记录额外的局部附着点。
- 动力学烘焙对接 `HAIR_GUIDE_BAKE_ABI = 4`，配合 `XPBD_HAIR_FLAG_REST_CHORDS` 与向量化 `HairBundleStabilizer`，保留 `xpbd_surface_hold` 完全固定的发根前缀并平滑过渡到随导发动摆的局部造型。

</details>

---

## 开源协议

本项目基于 **[Apache License 2.0](./LICENSE)** 协议开源。
