# AnyHair (`any-hair` / `any_hair`)

**English** | [简体中文](README.zh-CN.md) | **[Live WebGPU Demo →](https://baitouwuya.github.io/any-hair/)**

A **zero-barrier live hair toolkit** for **Blender 5.3+** and **WebGPU**: convert AI-generated or sculpted polygon hair meshes ([Tripo](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607) / ZBrush / Blender Sculpt `.glb` / `.fbx` / `.obj`) in one click into native, sculptable, physics-ready **Blender Hair Curves (`CURVES`)** and **Hair Cards** *(in active iteration)*.

> **Try it in your browser (WebGPU Studio):** https://baitouwuya.github.io/any-hair/
> **Generate AI 3D hair meshes with Tripo Studio:** [Try Tripo 3D (Creator Invite)](https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607)

## Key Features

- **One-Click Mesh to Volumetric Groom (`CURVES`)**: Converts polygon hair meshes into 4-layer volumetric Blender Hair Curves with zero inner-cavity seam artifacts, an auto-generated UV proxy scalp, and a non-destructive modifier stack.
- **Hair Cards Generation *(WIP / Iterating)***: Generates multi-layer arched / V-fold hair card meshes with UVs and hair-card atlas materials, plus direct glTF 2.0 (`.glb` / `.gltf`) export.
- **Automatic Scale, Position & Orientation Adaptation**: Automatically detects front-facing orientation (`Auto` / `-Y` / `+Y` / `+X` / `-X`), supporting both normalized `1.0 m` AI hair assets and `0.24 m` real-world standing character hair meshes.
- **Inner Cavity Culling & Continuous Cranial Coverage**: Excludes occluded interior shell walls, arches roots smoothly from the proxy scalp to eliminate cross-cranium stray strands, and supports natural center/side parting, whorls, layered bangs & cheek locks, and gathered twin-tail / ponytail throats.
- **Character Head Clearance & Shrinkwrap Binding**: Optionally specify a `Character Head` mesh for smooth zero-trimming collision avoidance and one-click non-destructive Shrinkwrap scalp binding.
- **Real-Time Sidebar Controls, Shading & Export**: Adjust `Children`, `Density`, `Radius Scale`, `Clump`, and `Flyaways` live in `3D Viewport > N-Panel > AnyHair`. Includes Source Texture sampling, Espresso Honey Ombre, Sapphire Blue, Golden Champagne, Custom 3-Stop Gradient, and physical Chiang Melanin shaders, one-click `SCULPT_CURVES` grooming, and UE Groom `.abc` export.
- **AnyHair WebGPU Studio (`web/`)**: Built-in browser-based WebGPU + WebAssembly studio for instant interactive mesh-to-hair previewing and Alembic / binding-scalp export — **[Launch Online Demo](https://baitouwuya.github.io/any-hair/)**.

## Build & Installation (`v1.0.0`)

Run from the repository root (Python 3.11+ recommended; macOS system Python 3.9+ is also supported):

```bash
python3 build.py
```

Platform-specific Blender extension packages are written to `dist/`:

- Windows (`x64`): `dist/any_hair-1.0.0-windows-x64.zip`
- macOS (`arm64` / Apple Silicon, requires Xcode Command Line Tools): `dist/any_hair-1.0.0-macos-arm64.zip`
- Linux (`x64`): `dist/any_hair-1.0.0-linux-x64.zip`

Install the matching archive in Blender 5.3 via `Preferences > Get Extensions > Install from Disk`.

### Running WebGPU Studio Locally

```bash
cd web
pnpm install
pnpm dev
```

## Native Core & GPU XPBD Hair Dynamics

`v1.0.0` runs on a unified C++20 native solver (**ABI 101**). Complete scalp-converged guides are first constructed from `Groom | Scalp` to the tips, and individual fiber 3D offsets are sampled along parallel-transported guide frames. Each strand preserves its arc-length guide coordinate in `xpbd_bind_u` and smoothly releases from the scalp via physical-length `xpbd_surface_hold`, rendered over a matte root-tinted UV proxy scalp.

For tied hairstyles, curve-domain `xpbd_tie_group` and `xpbd_tie_index` encode each gathered bundle and its last scalp-bound control point; `xpbd_tail_u` aligns varying strand lengths across shared longitudinal tail sections; `xpbd_structure_id` binds sculpted locks, braid strands, and outer tail shells to macro guides; and `xpbd_structure_mount` records additional local attachment points. During baking, the fully pinned `xpbd_surface_hold` prefix is preserved while the released segment transitions smoothly into guide-driven pendulum motion.

Native GPU baking pairs with **[GPU XPBD Cloth](https://github.com/baitouwuya/gpu-xpbd-cloth) 1.0.4** *(open-sourcing soon)* (`HAIR_GUIDE_BAKE_ABI = 4`): enable both extensions, generate a groom, and attach **GPU Hair Dynamics** from the `AnyHair` panel (defaults: 1,536 guides, 16 points per guide, 2 hard-pinned root points, and 0.85 intrinsic curvature retention with `XPBD_HAIR_FLAG_REST_CHORDS` and vectorized `HairBundleStabilizer`). The modifier stack is ordered `Finish → UV Deform → GPU Hair Dynamics`. Set your frame range and colliders, then run **Bake GPU Cache** in GPU XPBD.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

