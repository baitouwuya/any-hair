<p align="right">
  <strong>English</strong> · <a href="./README.zh-CN.md">简体中文</a> · <a href="https://baitouwuya.github.io/any-hair/">Live WebGPU Demo →</a> · <a href="https://github.com/baitouwuya/any-hair/releases/tag/v1.4.3">Releases (v1.4.3)</a> · <a href="./docs/cli.md">CLI Docs</a> · <a href="./docs/mcp_setup.md">MCP Setup</a>
</p>

<p align="center">
  <a href="https://baitouwuya.github.io/any-hair/">
    <img src="./assets/readme/en/hero.webp" width="100%" alt="AnyHair v1.4.3: turn any polygon hair or beard mesh into live, sculptable, physics-ready 3D hair grooms and Beta hair cards in Blender 5.3+, CLI/MCP, and WebGPU — real before-and-after capture from polygon mesh to live 3D groom.">
  </a>
</p>

<p align="center">
  <a href="https://github.com/baitouwuya/any-hair/releases/tag/v1.4.3"><img src="https://img.shields.io/badge/release-v1.4.3-2563eb?style=flat-square" alt="Release v1.4.3"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-16a34a?style=flat-square" alt="Apache-2.0 License"></a>
  <a href="https://baitouwuya.github.io/any-hair/"><img src="https://img.shields.io/badge/WebGPU-Live_Demo-0284c7?style=flat-square" alt="Live WebGPU Demo"></a>
  <img src="https://img.shields.io/badge/Blender-5.3+-ea580c?style=flat-square" alt="Blender 5.3+">
  <img src="https://img.shields.io/badge/pipeline-UE5_%C2%B7_Maya_%C2%B7_CLI_%C2%B7_MCP-334155?style=flat-square" alt="UE5, Maya, CLI, MCP">
</p>

Turn AI-generated or sculpted polygon hair and beard meshes ([Tripo Studio](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607) / ZBrush / Blender Sculpt `.glb` · `.fbx` · `.obj`) into production-ready 3D hair curves (`CURVES` / `.abc` / Maya XGen) and **Beta Hair Cards (`.glb` + baked atlases)** in **~2 seconds, 100% locally**.

> **Zero-install browser preview:** [Launch AnyHair WebGPU Studio →](https://baitouwuya.github.io/any-hair/)
> **Need AI 3D hair meshes?** [Generate with Tripo Studio (Creator Invite) →](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607)

### Why AnyHair?

| | |
| :--- | :--- |
| **~2s Local C++20 Speed · Low-Spec Friendly** | Runs 100% locally with no cloud queue or 24 GB VRAM wall. Native C++20 + BVH4 SIMD with optional Windows D3D11 GPU acceleration. |
| **Complex Hair & Native Facial Hair** | Handles stylized twintails, braids, buns, bangs, and ahoge curls alongside realistic scalp hair and multi-preset beards (`stubble` → `long`). |
| **Works Across Your Whole Pipeline** | Exports native Blender `CURVES`, Unreal Engine / MetaHuman `.abc`, editable Maya XGen, Beta Hair Cards (`.glb` + PNG atlases), plus `anyhair` CLI & `anyhair-mcp`. |
| **Sculpt & Physics Ready** | One-click `SCULPT_CURVES` grooming and companion real-time GPU hair dynamics via [GPU XPBD World](https://github.com/baitouwuya/blender-gpu-xpbd). |

---

<p align="center">
  <img src="./assets/readme/en/section-proof.svg" width="100%" alt="01 Real outputs and video showcase: see real grooms before reading the docs.">
</p>

<p align="center">
  <img src="./assets/readme/en/proof-board.webp" width="100%" alt="Real engine captures from AnyHair v1.4.3: Unreal Engine 5.9 silver-hair physics, Blender Cycles V8 facial mocap, 50/50 split beard mesh to volumetric facial hair, and stylized anime twintails, ahoge curls, and clean natural parting.">
</p>

*Every frame above is a real engine render (Unreal Engine 5.9 & Blender Cycles) — no synthetic concept illustrations. Volumetric scalp hair, native facial hair / beard pipelines, and Beta Hair Cards all ship in `v1.4.3`.*

### Video Showcase

Click any animated preview below to watch the full compressed HD MP4 (`< 5 MB` each):

| UE 5.9 4-Pass Face Mocap Reel | Realistic Character Groom & Motion | 4-Style Volumetric Turntable |
| :---: | :---: | :---: |
| [![UE 5.9 4-Pass Face Mocap Preview](./docs/media/showcase_oldman_ue59_mocap_preview.webp)](./docs/media/showcase_oldman_ue59_mocap.mp4) | [![Realistic Character Groom Showcase](./docs/media/showcase_character_groom_preview.webp)](./docs/media/showcase_character_groom.mp4) | [![4-Style Volumetric Hair Quad Showcase](./docs/media/showcase_4style_quad_preview.webp)](./docs/media/showcase_4style_quad.mp4) |
| [Watch HD MP4 (1.58 MB)](./docs/media/showcase_oldman_ue59_mocap.mp4) | [Watch HD MP4 (4.2 MB, audio)](./docs/media/showcase_character_groom.mp4) | [Watch HD MP4 (3.1 MB)](./docs/media/showcase_4style_quad.mp4) |

### Browser Studio (WebGPU + WASM64)

Test with **27 built-in hair samples** or drop your own `.glb` / `.obj` directly in the browser — featuring a **4-language UI (`EN / 中文 / 日本語 / 한국어`)**, volumetric Self-AO shading, **Beta Hair Cards mode** (real-time WebGPU shading + XPBD motion + `.glb` export), live head-shake physics preview, and instant `.abc` / Maya XGen export:

<p align="center">
  <a href="https://baitouwuya.github.io/any-hair/">
    <img src="./docs/media/webgpu_studio_home.png" width="100%" alt="AnyHair WebGPU Studio live browser workspace with 27 built-in samples, volumetric hair preview, and instant export.">
  </a>
</p>

---

<p align="center">
  <img src="./assets/readme/en/section-pipeline.svg" width="100%" alt="02 How it works: one hair mesh in, engine-ready strands out.">
</p>

<p align="center">
  <img src="./assets/readme/en/workflow.svg" width="100%" alt="AnyHair 4-stage pipeline: Input Hair Shell to C++20/D3D11/WASM64 Native Solver, Live Groom and Physics, and Multi-Engine Export.">
</p>

---

<p align="center">
  <img src="./assets/readme/en/section-start.svg" width="100%" alt="03 Quick start: try in browser, Blender 5.3+, or standalone CLI.">
</p>

### 1 · Browser (Zero Install)

Open **[AnyHair WebGPU Studio](https://baitouwuya.github.io/any-hair/)** in Chrome or Edge (`WebGPU` enabled), pick one of the **27 built-in samples** or drop your own hair mesh, and export directly.

### 2 · Blender 5.3+ Add-on (`v1.4.3`)

1. Download the package for your platform (`windows-x64`, `macos-arm64`, or `linux-x64`) from **[GitHub Releases (`v1.4.3`)](https://github.com/baitouwuya/any-hair/releases/tag/v1.4.3)**.
2. In Blender, go to `Edit > Preferences > Get Extensions > Install from Disk` and select the zip.
3. Select any hair or beard mesh, open `3D Viewport > N-Panel > AnyHair`, choose **Curves** (Head Hair / Facial Hair) or **Hair Cards (Beta)**, and click **Convert**.

### 3 · Standalone CLI (`anyhair`) — No Blender Required

Install the self-contained wheel (available for **Windows x64** and **macOS Apple Silicon**) or extract the portable bundle from **[Releases (`v1.4.3`)](https://github.com/baitouwuya/any-hair/releases/tag/v1.4.3)**:

```bash
# Install self-contained wheel (or use: uv tool install <wheel>)
pip install anyhair-1.4.3-py3-none-win_amd64.whl

# 1. Verify native core (ABI 101 + Cards v1/v2) and runtime environment
anyhair doctor --json

# 2. Convert a hair mesh into Unreal/Blender Groom (.abc) + Maya XGen + Scalp OBJ
anyhair groom path/to/hair.glb -o out_groom/ --format ue-abc,xgen,scalp-obj --preset STANDARD --json

# 3. Generate Beta Hair Cards (.glb + baked PNG atlases)
anyhair cards path/to/hair.glb -o cards.glb --style REALISTIC --export-atlas-pngs --json
```

See **[docs/cli.md](./docs/cli.md)** for full flags (head hair, facial hair, Beta hair cards, multi-part `.glb`, and `anyhair convert`).

### 4 · AI Agent Automation (`anyhair-mcp`)

AnyHair ships a built-in MCP server (`anyhair-mcp`) with headless preview rendering and a live Blender loopback bridge so AI coding and 3D agents can inspect, convert, and iterate automatically. See **[docs/mcp_setup.md](./docs/mcp_setup.md)** for configuration instructions.

<details>
<summary><strong>Build from source (Windows / macOS / Linux) & run WebGPU Studio locally</strong></summary>

Requires Python 3.11+ (macOS system Python 3.9+ is also supported) and a C++20 compiler:

```bash
# Build Blender extension package -> dist/any_hair-1.4.3-{platform}.zip
python3 build.py

# Build Blender extension + standalone CLI packages (zip & wheel)
python3 build.py --with-cli
```

Run the WebGPU Studio locally:

```bash
cd web
pnpm install
pnpm dev
```

</details>

---

<p align="center">
  <img src="./assets/readme/en/section-capabilities.svg" width="100%" alt="04 Capabilities and dynamics: built for real character production.">
</p>

### Core Capabilities

| Area | Highlights |
| :--- | :--- |
| **Volumetric Head Hair** | Converts polygon hair shells (up to 5M triangles) — including hair-card source meshes — into 4-layer volumetric strands guided by **Macro Master Guides** with clean rooting, parting, whorls, layered bangs, braids, ahoge curls, and gathered ponytails/twintails. |
| **Facial Hair / Beard** | Dedicated native beard solver (`stubble`, `scruffy`, `short`, `full`, `long`) with direct head/scalp binding and seamless transitions under facial animation. |
| **Local Speed & Low-Spec Hardware** | Unified C++20 core (`ABI 101` + Cards `v1`/`v2`) with 4-wide BVH4 SIMD (~2.2× native speedup), Windows **D3D11 GPU acceleration** (exact CPU fallback), far-origin float32 rebasing, and memory-budgeted `wasm64`/`wasm32` WebGPU builds. |
| **Hair Cards (Beta)** | Actively developed across **Blender, CLI, and WebGPU Studio**: `REALISTIC` and stylized `ANIME` modes, `LOW/MEDIUM/HIGH/ULTRA` triangle budgets, procedural multi-plane atlas baking (Albedo+Alpha / Normal+Flow / Data), and deterministic `.glb` + PNG atlas export. |
| **Lookdev & Live Sculpting** | Shared Addon/CLI style presets (`Default`, `Realistic Fine`, `Tousled`), **Principled Hair BSDF `CHIANG` / `HUANG`**, optional feathered matte root cap, live `Children`/`Density`/`Tip Taper`/`Frizz Wave`/`Root Shadow` controls, and one-click `SCULPT_CURVES`. |
| **Multi-Engine Export & MCP** | Exact 5 µm cubic Bézier `.abc` for UE5/MetaHuman & Blender, editable Maya XGen bundles, Hair Cards `.glb` (Beta), scalp `.obj`, plus built-in `anyhair-mcp` server with live Blender bridge. |

### Output & Compatibility Matrix

| Target Platform | Output Format | Notes |
| :--- | :--- | :--- |
| **Blender 5.3+** | Native `CURVES` + Scalp | Full add-on UI, `SCULPT_CURVES`, Principled Hair BSDF (`CHIANG` / `HUANG`), optional GPU XPBD dynamics |
| **Unreal Engine / MetaHuman** | Alembic `.abc` (5 µm cubic Bézier) | Ready for Unreal Groom import, physics binding, and MetaHuman workflows |
| **Maya XGen** | Editable XGen bundle | Transfers guide structure and scalp binding cleanly for lookdev & grooming |
| **Game Engines (Beta)** | `.glb` + baked PNG atlases | `REALISTIC` / `ANIME` Hair Cards (Beta) with `LOW`–`ULTRA` triangle budgets & motion rig export |
| **Browser WebGPU Studio** | `.abc` · Maya XGen · `.glb` | Zero-install Chrome/Edge workspace, 27 built-in samples, 4-language UI, live head-shake physics |
| **CLI & MCP Automation** | `ue-abc`, `xgen`, `scalp-obj`, `glb`, `gltf`, `obj`, `blend` | Standalone headless execution, deterministic JSON output, SHA-256 `manifest.json`, live Blender bridge |

<details>
<summary><strong>What's New in <code>v1.4.3</code></strong></summary>

- **Realistic Cards v2 upgrade (Beta):** Volumetric mid/inner wavy layering, restored diagonal crown braids & segmented hanging braid knots, curved bangs with low interpenetration, and WebGPU macro-guide XPBD motion refit (remains in Beta).
- **Complex strand & rooting fixes:** Multi-ponytail gather collars, cheek `thin_lock` cavity guard & elevated forehead bangs rooting, signed BVH head-penetration pre-clearance, and braid-wall seam / temple pocket fixes (~580–605 C² Macro Master Guides with exact 64k bindings).
- **4-language WebGPU Studio UI:** Added `EN / 中文 / 日本語 / 한국어` localization with a frosted-glass language switcher, plus top horizontal groom-mode tabs and `@baitouwuya/webgpu-xpbd` live physics.
- **Lookdev & shared presets:** Added Principled Hair BSDF `CHIANG` / `HUANG` selector, optional feathered under-scalp matte root cap, 24-bounce Cycles preview studio, and unified Addon/CLI preset registry.

</details>

### GPU Hair Dynamics — Companion Integration

Pair AnyHair with **[GPU XPBD World](https://github.com/baitouwuya/blender-gpu-xpbd)** ([v1.0.6 Release](https://github.com/baitouwuya/blender-gpu-xpbd/releases/tag/v1.0.6), Apache-2.0) for real-time GPU hair simulation and offline cache baking in Blender:

1. Enable both **AnyHair** and **GPU XPBD World**, generate your groom, and click **Attach GPU Hair Dynamics** in the `AnyHair` panel.
2. AnyHair orders the modifier stack as `Finish → UV Deform → GPU Hair Dynamics` (1,536 guides, 16 points/guide, 2 pinned roots, 0.85 intrinsic curvature retention).
3. Configure your frame range and colliders, then run **Bake GPU Cache** in GPU XPBD World.

<details>
<summary><strong>Native Core & GPU XPBD World Technical Details (ABI 101 / HAIR_GUIDE_BAKE_ABI 4)</strong></summary>

`v1.4.3` builds complete scalp-converged guides from `Groom | Scalp` to tips before sampling per-fiber 3D offsets along parallel-transported guide frames, and exposes additive neural flow prior hooks (`mtg_solve_groom_with_prior`):

- `xpbd_bind_u` preserves each strand's arc-length guide coordinate while `xpbd_surface_hold` releases smoothly from the matte root-tinted UV proxy scalp by physical length.
- For tied hairstyles, curve-domain `xpbd_tie_group` and `xpbd_tie_index` encode each gathered bundle and its last scalp-bound control point; `xpbd_tail_u` aligns varying strand lengths across shared longitudinal tail sections.
- `xpbd_structure_id` binds sculpted locks, braid strands, and outer tail shells to macro guides, while `xpbd_structure_mount` records extra local attachment points.
- Companion baking uses `HAIR_GUIDE_BAKE_ABI = 4` with `XPBD_HAIR_FLAG_REST_CHORDS` and vectorized `HairBundleStabilizer`, preserving the pinned `xpbd_surface_hold` prefix while transitioning smoothly into guide-driven pendulum motion.

</details>

---

## Contributing & License

Actively maintained and continuously shipping updates. Bug reports, sample meshes, and pull requests are welcome via [GitHub Issues](https://github.com/baitouwuya/any-hair/issues). If AnyHair helps your workflow, please consider giving the repository a **Star**.

Released under the **[Apache License 2.0](./LICENSE)**.
