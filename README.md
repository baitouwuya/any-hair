# AnyHair (`any-hair` / `any_hair`)

**English** | [简体中文](README.zh-CN.md) | **[Live WebGPU Demo →](https://baitouwuya.github.io/any-hair/)** | **[Releases (`v1.0.1`)](https://github.com/baitouwuya/any-hair/releases/tag/v1.0.1)** | **[CLI Docs](docs/cli.md)**

A **zero-barrier live hair toolkit** for **Blender 5.3+**, **CLI**, and **WebGPU**: convert AI-generated or sculpted polygon hair meshes ([Tripo](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607) / ZBrush / Blender Sculpt `.glb` / `.fbx` / `.obj`) in one click into native, sculptable, physics-ready **Blender Hair Curves (`CURVES`)**. *(Hair Cards: In Development)*

> **Try it in your browser (WebGPU Studio):** https://baitouwuya.github.io/any-hair/
> **Generate AI 3D hair meshes with Tripo Studio:** [Try Tripo 3D (Creator Invite)](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607)

[![AnyHair WebGPU Studio Homepage](docs/media/webgpu_studio_home.png)](https://baitouwuya.github.io/any-hair/)

## Showcase

Click either animated preview below to watch the full compressed HD MP4 video (`< 5 MB` each):

| Realistic Character Groom & Motion | 4-Style Volumetric Hair Turntable |
| :---: | :---: |
| [![Realistic Character Groom Showcase](docs/media/showcase_character_groom_preview.webp)](docs/media/showcase_character_groom.mp4) | [![4-Style Volumetric Hair Quad Showcase](docs/media/showcase_4style_quad_preview.webp)](docs/media/showcase_4style_quad.mp4) |
| [Watch Full HD MP4 (4.2 MB, with audio)](docs/media/showcase_character_groom.mp4) | [Watch Full HD MP4 (3.1 MB)](docs/media/showcase_4style_quad.mp4) |

## Key Features (`v1.0.1`)

- **One-Click Mesh to Volumetric Groom (`CURVES`)**: Converts polygon hair meshes (up to 5M triangles) into 4-layer volumetric Blender Hair Curves with zero inner-cavity seam artifacts, an auto-generated UV proxy scalp, and a non-destructive modifier stack.
- **BVH4 Native & WASM SIMD128 Acceleration**: Powered by a unified C++20 solver (**ABI 101**) with 4-wide BVH4 SSE2/NEON/SIMD128 traversal (~2.2× native speedup), bit-identical `Auto` front-axis BVH4 rebuild, and dual `wasm64` (16 GB) / `wasm32` browser builds.
- **Explicit Scalp Binding & Prefab Auto-Fit**: Automatically fits a proxy scalp or binds directly to a user-provided scalp/head mesh (`Character Head`), with lower crown-bed sampling under overhangs, zero-trimming collision avoidance, one-click Shrinkwrap binding, Auto C-curl preservation, and dual-clearance crown ahoge support.
- **Inner Cavity Culling & Continuous Cranial Coverage**: Excludes occluded interior shell walls, arches roots smoothly from the scalp to eliminate cross-cranium stray strands, and supports natural center/side parting, whorls, layered bangs & cheek locks, braids, and gathered twin-tail / ponytail throats.
- **Real-Time Sidebar Controls & Multi-Engine Export**: Adjust `Children`, `Density`, `Radius Scale`, `Clump`, and `Flyaways` live in `3D Viewport > N-Panel > AnyHair`. Includes Source Texture sampling, Espresso Honey Ombre, Sapphire Blue, Golden Champagne, Custom 3-Stop Gradient, and physical Chiang Melanin shaders, one-click `SCULPT_CURVES` grooming, **Unreal / Blender Groom `.abc`**, and **editable Maya XGen** export bundles (individual NURBS guide curves + configurable guide/CV counts + binding scalp + one-click `.py` loader).
- **Standalone AnyHair CLI (`anyhair`)**: Zero-Blender standalone CLI with deterministic `--json` output for inspecting meshes and batch-converting to UE `.abc`, Maya XGen, and scalp `.obj` — see **[docs/cli.md](docs/cli.md)**.
- **AnyHair WebGPU Studio (`web/`)**: Browser-based WebGPU + WebAssembly studio with 27 built-in samples, real-time **3D volumetric Self-AO**, XPBD head-shake physics preview, ZH/EN bilingual UI, automatic upload repair, and Alembic / Maya XGen export — **[Launch Online Demo](https://baitouwuya.github.io/any-hair/)**.
- **Hair Cards**: *In Development (Coming Soon).*

## Download & Installation (`v1.0.1`)

### Option 1: Install Prebuilt Packages (Recommended)

Download prebuilt binaries from **[GitHub Releases (`v1.0.1`)](https://github.com/baitouwuya/any-hair/releases/tag/v1.0.1)**:

- **Blender 5.3+ Add-on**: Download `any_hair-1.0.1-windows-x64.zip` (or build for macOS/Linux below), then install via `Edit > Preferences > Get Extensions > Install from Disk`.
- **Standalone CLI (Windows `x64`)**:
  - **Self-contained Wheel**: `pip install anyhair-1.0.1-py3-none-win_amd64.whl` (or `uv tool install anyhair-1.0.1-py3-none-win_amd64.whl`)
  - **Portable Bundle**: Extract `anyhair-cli-1.0.1-windows-x64.zip` and run `anyhair.cmd doctor --json`

### Option 2: Build from Source

Run from the repository root (Python 3.11+ recommended; macOS system Python 3.9+ is also supported):

```bash
# Build Blender extension package
python3 build.py

# Build Blender extension + compiled standalone CLI packages (zip & wheel)
python3 build.py --with-cli
```

Platform-specific packages are written to `dist/`:

- Blender Extension: `dist/any_hair-1.0.1-{windows-x64|macos-arm64|linux-x64}.zip`
- CLI Compiled Packages (with `--with-cli`): `dist/anyhair-cli-1.0.1-{platform}.zip` & `dist/anyhair-1.0.1-py3-none-{wheel_tag}.whl`

### Running WebGPU Studio Locally

```bash
cd web
pnpm install
pnpm dev
```

## Native Core & GPU XPBD Hair Dynamics

`v1.0.1` runs on a unified C++20 native solver (**ABI 101**). Complete scalp-converged guides are first constructed from `Groom | Scalp` to the tips, and individual fiber 3D offsets are sampled along parallel-transported guide frames. Each strand preserves its arc-length guide coordinate in `xpbd_bind_u` and smoothly releases from the scalp via physical-length `xpbd_surface_hold`, rendered over a matte root-tinted UV proxy scalp.

For tied hairstyles, curve-domain `xpbd_tie_group` and `xpbd_tie_index` encode each gathered bundle and its last scalp-bound control point; `xpbd_tail_u` aligns varying strand lengths across shared longitudinal tail sections; `xpbd_structure_id` binds sculpted locks, braid strands, and outer tail shells to macro guides; and `xpbd_structure_mount` records additional local attachment points. During baking, the fully pinned `xpbd_surface_hold` prefix is preserved while the released segment transitions smoothly into guide-driven pendulum motion.

Native GPU baking pairs with **[GPU XPBD World](https://github.com/baitouwuya/blender-gpu-xpbd) 1.0.6** *(open-sourcing soon)* (`HAIR_GUIDE_BAKE_ABI = 4`): enable both extensions, generate a groom, and attach **GPU Hair Dynamics** from the `AnyHair` panel (defaults: 1,536 guides, 16 points per guide, 2 hard-pinned root points, and 0.85 intrinsic curvature retention with `XPBD_HAIR_FLAG_REST_CHORDS` and vectorized `HairBundleStabilizer`). The modifier stack is ordered `Finish → UV Deform → GPU Hair Dynamics`. Set your frame range and colliders, then run **Bake GPU Cache** in GPU XPBD World.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
