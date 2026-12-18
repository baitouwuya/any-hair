<p align="right">
  <strong>English</strong> · <a href="./README.zh-CN.md">简体中文</a> · <a href="https://baitouwuya.github.io/any-hair/">Live WebGPU Demo →</a> · <a href="https://github.com/baitouwuya/any-hair/releases/tag/v1.2.0">Releases (v1.2.0)</a> · <a href="./docs/cli.md">CLI Docs</a>
</p>

<p align="center">
  <a href="https://baitouwuya.github.io/any-hair/">
    <img src="./assets/readme/en/hero.webp" width="100%" alt="AnyHair v1.2.0: turn any polygon hair or beard mesh into live, sculptable, physics-ready 3D hair grooms in Blender 5.3+, CLI, and WebGPU — real before-and-after capture from polygon mesh to live 3D groom.">
  </a>
</p>

Convert AI-generated or sculpted polygon hair and facial hair meshes ([Tripo Studio](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607) / ZBrush / Blender Sculpt `.glb` · `.fbx` · `.obj`) in one click into native, sculptable, physics-ready **Blender Hair Curves (`CURVES`)**, **Unreal Engine `.abc` Grooms**, and **editable Maya XGen** bundles. *(Hair Cards: In Development)*

> **Try zero-install in your browser:** [Launch AnyHair WebGPU Studio →](https://baitouwuya.github.io/any-hair/)
> **Need AI 3D hair meshes?** [Generate with Tripo Studio (Creator Invite) →](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607)

---

<p align="center">
  <img src="./assets/readme/en/section-proof.svg" width="100%" alt="01 Real outputs and video showcase: see real grooms before reading the docs.">
</p>

<p align="center">
  <img src="./assets/readme/en/proof-board.webp" width="100%" alt="Real engine captures from AnyHair v1.2.0: Unreal Engine 5.9 silver-hair physics, Blender Cycles V8 facial mocap, 50/50 split beard mesh to volumetric facial hair, and stylized anime twintails, ahoge curls, and clean natural parting.">
</p>

*Every frame above is a real engine render (Unreal Engine 5.9 & Blender Cycles) — no synthetic concept illustrations. Both volumetric scalp hair and native facial hair / beard pipelines ship in `v1.2.0`.*

### Video Showcase

Click any animated preview below to watch the full compressed HD MP4 (`< 5 MB` each):

| UE 5.9 4-Pass Face Mocap Reel | Realistic Character Groom & Motion | 4-Style Volumetric Turntable |
| :---: | :---: | :---: |
| [![UE 5.9 4-Pass Face Mocap Preview](./docs/media/showcase_oldman_ue59_mocap_preview.webp)](./docs/media/showcase_oldman_ue59_mocap.mp4) | [![Realistic Character Groom Showcase](./docs/media/showcase_character_groom_preview.webp)](./docs/media/showcase_character_groom.mp4) | [![4-Style Volumetric Hair Quad Showcase](./docs/media/showcase_4style_quad_preview.webp)](./docs/media/showcase_4style_quad.mp4) |
| [Watch HD MP4 (1.58 MB)](./docs/media/showcase_oldman_ue59_mocap.mp4) | [Watch HD MP4 (4.2 MB, audio)](./docs/media/showcase_character_groom.mp4) | [Watch HD MP4 (3.1 MB)](./docs/media/showcase_4style_quad.mp4) |

### Browser Studio (WebGPU + WASM64)

Test with 27 built-in hair samples or drop your own `.glb` / `.obj` directly in the browser — complete with volumetric Self-AO shading, live XPBD head-shake physics preview, and `.abc` / Maya XGen export:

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

Open **[AnyHair WebGPU Studio](https://baitouwuya.github.io/any-hair/)** in Chrome or Edge (`WebGPU` enabled), pick one of the 27 samples or upload a hair mesh, and export directly.

### 2 · Blender 5.3+ Add-on (`v1.2.0`)

1. Download `any_hair-1.2.0-windows-x64.zip` from **[GitHub Releases (`v1.2.0`)](https://github.com/baitouwuya/any-hair/releases/tag/v1.2.0)**.
2. In Blender, go to `Edit > Preferences > Get Extensions > Install from Disk` and select the zip.
3. Select any hair or beard mesh, open `3D Viewport > N-Panel > AnyHair`, pick **Head Hair** or **Facial Hair**, and click **Convert** to generate a live `CURVES` groom with a non-destructive modifier stack.

### 3 · Standalone CLI (`anyhair`) — No Blender Required

Install the self-contained Windows `x64` wheel (bundles the compiled C++20 native core) from **[Releases (`v1.2.0`)](https://github.com/baitouwuya/any-hair/releases/tag/v1.2.0)**, or extract the portable bundle `anyhair-cli-1.2.0-windows-x64.zip`:

```bash
# Install self-contained wheel (or use: uv tool install anyhair-1.2.0-py3-none-win_amd64.whl)
pip install anyhair-1.2.0-py3-none-win_amd64.whl

# Verify native core and inspect or batch-convert meshes (head hair, facial hair, multi-part GLB)
anyhair doctor --json
```

See **[docs/cli.md](./docs/cli.md)** for full command reference, UE `.abc` / Maya XGen batch flags, and JSON schemas.

<details>
<summary><strong>Build from source (Windows / macOS / Linux) & run WebGPU Studio locally</strong></summary>

Requires Python 3.11+ (macOS system Python 3.9+ is also supported) and a C++20 compiler:

```bash
# Build Blender extension package -> dist/any_hair-1.2.0-{platform}.zip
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

| Area | What You Get in `v1.2.0` |
| :--- | :--- |
| **Volumetric Hair & Facial Hair** | Converts polygon hair and beard meshes (up to 5M triangles) into 4-layer volumetric strands with inner-cavity culling, continuous cranial coverage, 8 mm Finish root clearance, and a dedicated native **Facial Hair / Beard** solver (`stubble`, `scruffy`, `short`, `full`, `long`) with macro-lock ruggedness, relief valley carving, and patchy cheek feathering. |
| **Explicit Scalp & Complex Styles** | Binds directly to a user `Character Head` or fitted proxy scalp (or multi-part `.glb` selection in CLI & Web) with upgraded explicit-scalp rooting, structural evidence analysis, lower crown-bed sampling, zero-trimming collision avoidance, natural parting, whorls, layered bangs, dual-clearance crown ahoge, braids, and gathered ponytail / twintail throats. |
| **Style Presets & Real-Time Lookdev** | Switch head-hair style presets (`Default`, `Realistic Fine`, `Tousled`) and facial presets (`Scruffy` heavy stubble & beard presets) across **Blender, CLI, and WebGPU**; tune `Children`, `Density`, `Tip Taper`, `Frizz Wave`, `Root Shadow`, `Contrast`, `Saturation`, `Lock Variation`, and physical Chiang Melanin shaders live; enter `SCULPT_CURVES` in one click. |
| **Native Speed (C++20 + GPU)** | Unified C++20 core (`ABI 101`) with 4-wide BVH4 SIMD (~2.2× native speedup), Windows **D3D11 GPU surface-query & curve-relaxation acceleration** (exact CPU fallback), far-origin float32 rebasing, and budgeted `wasm64`/`wasm32` WebGPU packing. |
| **Multi-Engine Export** | **Exact 5 µm cubic Bézier `.abc`** for Unreal Engine & Blender Groom, **editable Maya XGen** bundles (individual NURBS guide curves, configurable guide/CV counts, binding scalp, and one-click `.py` loader), plus scalp `.obj` export via UI, Web, or CLI. |
| **Hair Cards** | *In Development (Coming Soon).* |

### GPU Hair Dynamics — Companion Integration

Pair AnyHair with **[GPU XPBD World](https://github.com/baitouwuya/blender-gpu-xpbd)** ([v1.0.6 Release](https://github.com/baitouwuya/blender-gpu-xpbd/releases/tag/v1.0.6), Apache-2.0) for real-time GPU hair simulation and offline cache baking in Blender:

1. Enable both **AnyHair** and **GPU XPBD World**, generate your groom, and click **Attach GPU Hair Dynamics** in the `AnyHair` panel.
2. AnyHair orders the modifier stack as `Finish → UV Deform → GPU Hair Dynamics` (1,536 guides, 16 points/guide, 2 pinned roots, 0.85 intrinsic curvature retention).
3. Configure your frame range and colliders, then run **Bake GPU Cache** in GPU XPBD World.

<details>
<summary><strong>Native Core & GPU XPBD World Technical Details (ABI 101 / HAIR_GUIDE_BAKE_ABI 4)</strong></summary>

`v1.2.0` builds complete scalp-converged guides from `Groom | Scalp` to tips before sampling per-fiber 3D offsets along parallel-transported guide frames, and exposes additive neural flow prior hooks (`mtg_solve_groom_with_prior`):

- `xpbd_bind_u` preserves each strand's arc-length guide coordinate while `xpbd_surface_hold` releases smoothly from the matte root-tinted UV proxy scalp by physical length.
- For tied hairstyles, curve-domain `xpbd_tie_group` and `xpbd_tie_index` encode each gathered bundle and its last scalp-bound control point; `xpbd_tail_u` aligns varying strand lengths across shared longitudinal tail sections.
- `xpbd_structure_id` binds sculpted locks, braid strands, and outer tail shells to macro guides, while `xpbd_structure_mount` records extra local attachment points.
- Companion baking uses `HAIR_GUIDE_BAKE_ABI = 4` with `XPBD_HAIR_FLAG_REST_CHORDS` and vectorized `HairBundleStabilizer`, preserving the pinned `xpbd_surface_hold` prefix while transitioning smoothly into guide-driven pendulum motion.

</details>

---

## License

Released under the **[Apache License 2.0](./LICENSE)**.
