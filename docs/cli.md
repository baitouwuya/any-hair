# AnyHair CLI (`anyhair`)

Agent-first command-line interface for inspecting polygon hair meshes and converting them into native volumetric **Hair Curves / Groom** (`.abc`, Maya XGen, scalp `.obj`, `.blend`) and **Hair Cards (Beta)** (`.glb`, `.gltf`, `.obj` + PNG atlases + motion rig, `.blend`).

Runs **100% standalone** (zero Blender required) against the AnyHair C++20 native solver (`ABI 101`, Cards `v1` & `v2`) for `.glb` / `.gltf` / `.obj` / `.ply` inputs, with an optional headless Blender backend (`--backend blender` or automatic for `.fbx` / `.blend` / Draco-compressed `.glb`).

## Installation

Download the v1.4.3 wheel for your platform from GitHub Releases and install it with Python 3.10+.

```bash
# macOS 13+ on Apple Silicon
python3 -m pip install ./anyhair-1.4.3-py3-none-macosx_13_0_arm64.whl

# Windows x64
py -m pip install ./anyhair-1.4.3-py3-none-win_amd64.whl
```

On Macs where `/usr/bin/python3` is Python 3.9, use Python 3.10+ for the CLI. Blender 5.3 also bundles Python with NumPy at `/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13`.

For an editable install, run the following from the repository root. The first command builds the native library for your host and installs it under `addon/any_hair/bin/`.

```bash
python3 build.py
python3 -m pip install --editable .
anyhair doctor --json
```

## Agent Quick-Start Protocol

Pass `--json` (accepted before **or** after the subcommand) to guarantee:
- **Exactly one JSON object on `stdout`** (`{"ok": true, ...}` on success, `{"ok": false, "error": {...}}` on failure).
- **All progress/logs/warnings strictly on `stderr`**.
- **Deterministic exit codes**: `0` OK, `2` usage/schema error, `3` input/format error, `4` native library/ABI error, `5` native solver error (includes `native_status`), `6` export error, `7` required backend unavailable.

```bash
# 1. Verify runtime, native library exports, and optional Blender availability
anyhair doctor --json

# 2. Discover presets and full machine-readable parameter schemas
anyhair presets --json
anyhair schema --json

# 3. Inspect a polygon hair mesh before solving
anyhair inspect path/to/hair.glb --json

# 4. Preview exact execution plan without solving or writing files
anyhair convert path/to/hair.glb -o out_dir --target both --dry-run --json

# 5. Generate Unreal/Blender Groom (.abc) + Maya XGen + Scalp OBJ
anyhair groom path/to/hair.glb -o out_groom/ --format ue-abc,xgen,scalp-obj --preset STANDARD --json

# 6. Generate Hair Cards (Beta — .glb with embedded PNG atlases, ANIME or REALISTIC)
anyhair cards path/to/hair.glb -o cards.glb --style REALISTIC --export-atlas-pngs --export-motion-rig --json

# 7. One-shot conversion (Groom + Hair Cards + SHA-256 manifest.json)
anyhair convert path/to/hair.glb -o out_dir \
  --target both \
  --groom-format ue-abc,xgen,scalp-obj \
  --card-format glb,obj \
  --export-atlas-pngs \
  --export-motion-rig \
  --json
```

## Subcommands

| Command | Purpose |
| :--- | :--- |
| `anyhair doctor` | Check Python/NumPy/Pillow, native shared library ABIs (`101` / Cards `v1` & `v2`), layout parity, required desktop exports, Blender executable, and format matrix. |
| `anyhair presets [all\|groom\|cards]` | List addon-synced Groom (`LIGHT`, `STANDARD`, `HERO`) and Hair Cards (`LOW`, `MEDIUM`, `HIGH`, `ULTRA`) presets. |
| `anyhair schema [command]` | Output machine-readable JSON Schema of CLI flags, solver parameter types/enums/ranges, formats, and exit codes. |
| `anyhair inspect INPUT` | Report vertex/triangle/material/texture counts, bounds, UV coverage, degenerate faces, non-manifold/winding diagnostics. |
| `anyhair groom INPUT [OUTPUT \| -o OUTPUT]` | Solve volumetric hair curves (`ABI 101`) and export `ue-abc`, `xgen`, `scalp-obj`, and/or `blend`. |
| `anyhair cards INPUT [OUTPUT \| -o OUTPUT]` | Solve hair cards (Beta; `ABI v2` or `--cards-abi 1`) and export standalone `glb`, `gltf`, `obj` (+ PNG atlases & motion rig) and/or `blend`. |
| `anyhair convert INPUT [OUTPUT_DIR \| -o OUTPUT_DIR]` | Unified pipeline (`--target groom\|cards\|both`) writing deliverables and `manifest.json` with byte sizes and SHA-256 digests. |

## Head hair style presets

`groom` and `convert` accept `--hair-style default|realistic-fine|tousled` (aliases:
`realistic` and `fine` for `realistic-fine`; `weathered` for `tousled`). `default`
keeps the existing settings. A selected style fills its head-hair radius, Finish,
roughness, coat, taper, wave, and source-texture look-dev values; explicit parameter
values take precedence. `--root-radius-mm` and `--tip-radius-mm` are direct CLI overrides.
The same settings can be supplied in `--params-json` with `hair_style_preset` and
underscore field names.

## Maya XGen scale and profile

Use `--format xgen` with `groom` or `--groom-format xgen` with `convert`. The bundle includes curve Alembic, a UV-mapped scalp OBJ and a Python loader for a Y-up Maya scene in centimetres.

- `--xgen-profile guides` (default) exports Classic guides. Use `interactive` for Interactive Groom render strands.
- Classic exports keep up to 320 guides and 24 CVs per guide. Shorter guides keep their authored counts. Override either ceiling with `--params-json '{"xgen_max_curves":320,"xgen_guide_cv_count":18}'`. Set a ceiling to `0` to disable it. Set both to `0` to keep every original guide and CV.
- The Maya loader uses separate descriptions and Ptex regions for locks that diverge after the root. When each native guide has identifiable render followers, the loader also distributes a target of 32,000 hairs by lock population. Check Maya warnings if the project data path is unavailable or a density map is rejected.
- `--xgen-scale-mode scene` (default) converts metres per input unit to centimetres by multiplying by 100. Use `raw-cm` for a 1:1 Maya round trip or `calibrated` for the solver’s physical head or facial scale.
- `--xgen-scale-mode custom` requires `--xgen-scale-cm` with a positive finite number of centimetres per world unit.

These options affect only XGen output. The separate `--scale` flag sets metres per input unit for the solver.

```powershell
anyhair groom hair.glb -o out/ --format xgen --xgen-profile interactive --xgen-scale-mode custom --xgen-scale-cm 2.5
```

## Facial hair and named glTF parts

`groom` and `convert` default to `--groom-mode head`. Use `--groom-mode facial`
(`beard` is an alias) with `--facial-preset stubble|scruffy|short|full|long` (default `short`).

`scruffy` (Heavy Stubble / Scruffy, 重胡茬 / 短杂须) also accepts `heavy_stubble` and
`heavy-stubble` on the command line. It uses facial v1's short beard (2), multiplying
the requested length, density, and width scales by 0.78, 0.88, and 1.14 respectively.
The plan shows the **relative** scales; the bridge applies these factors once at solve time.
The scaled width must not exceed 16, so use `--facial-width-scale` at or below 16 / 1.14.
Scruffy defaults to `--facial-clump 0.74 --facial-frizz 0.35 --facial-curl 0.35 --facial-edge-feather 0.90`.
Override any of these independently with flags or JSON, including explicit zeroes.

For example, export a beard and its binding surface from a multi-part GLB:

```powershell
anyhair convert "old man 3d model.glb" -o beard --groom-mode facial `
  --part tripo_part_1 --collider-part tripo_part_2,tripo_part_4,tripo_part_6 `
  --format ue-abc,xgen,scalp-obj --json
```

- `--part` selects exact, case-sensitive node **or** mesh names in the active glTF scene. Separate names with commas. An instance matching both names is included once. `inspect` and `cards` also accept `--part`.
- `--facial-base PATH` supplies binding skin (UVs optional); `--facial-collider PATH` supplies collision geometry. `--base-part` and `--collider-part` filter their respective files, or the original input when that path is omitted. Head mode uses `--scalp` (UVs required) and `--head` instead.
- Directions refer to the imported Z-up space. `--facial-forward-axis` defaults to `auto`; `--facial-up-axis` defaults to `+z`. Use perpendicular signed axes, e.g. `--facial-forward-axis -y --facial-up-axis +z`. `--facial-topology` accepts `auto`, `open`, or `closed`.
- Scale normalization is on by default. `--no-facial-auto-scale` uses scene units and `--facial-scale-mult`. Launch angle is in degrees and mouth setback is in millimeters. Run `anyhair schema groom --json` for all controls and ranges.

JSON keys use underscores, e.g. `{"groom_mode":"facial","facial_preset":"full","facial_auto_scale":false,"facial_curl":0.4}`. For `convert --target both`, put these settings under `groom`. Explicit CLI flags override JSON. Add `--dry-run --json` to check the selected geometry and `plan.config.groom` without writing outputs.

## Environment Variables

- `ANYHAIR_NATIVE_LIB`: Explicit path to `any_hair_core.dll` / `libany_hair_core.so` / `libany_hair_core.dylib`.
- `ANYHAIR_BLENDER`: Explicit path to the Blender executable (used only for `.fbx`, `.blend`, Draco glTF, or `--backend blender`).
- `ANYHAIR_ADDON_DIR`: Override path to `addon/` when running outside the repository checkout.
