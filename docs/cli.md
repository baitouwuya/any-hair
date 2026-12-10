# AnyHair CLI (`anyhair`)

Agent-first command-line interface for inspecting polygon hair meshes and converting them into native volumetric **Hair Curves / Groom** (`.abc`, editable Maya XGen, scalp `.obj`, `.blend`). *(Hair Cards generation is currently in development.)*

Runs **100% standalone** (zero Blender required) against the AnyHair C++20 native solver (`ABI 101`) for `.glb` / `.gltf` / `.obj` / `.ply` inputs, with an optional headless Blender backend (`--backend blender` or automatic for `.fbx` / `.blend` / Draco-compressed `.glb`).

## Installation

### Option 1: Prebuilt Compiled Package (`v1.0.1`, Windows x64)

Download from **[GitHub Releases (`v1.0.1`)](https://github.com/baitouwuya/any-hair/releases/tag/v1.0.1)**:

- **Self-contained Python Wheel** (bundles compiled `any_hair_core.dll` & `tbb12.dll`):
  ```bash
  pip install anyhair-1.0.1-py3-none-win_amd64.whl
  # or: uv tool install anyhair-1.0.1-py3-none-win_amd64.whl
  anyhair doctor --json
  ```
- **Portable Zip** (`anyhair-cli-1.0.1-windows-x64.zip`): unzip and run `anyhair.cmd doctor --json` (requires Python 3.10+ with `numpy`).

### Option 2: From Source

```bash
# Build native library + Blender extension + compiled CLI packages
python3 build.py --with-cli

# Or editable install from checkout
uv tool install --editable .
```

## Agent Quick-Start Protocol

Pass `--json` (accepted before **or** after the subcommand) to guarantee:
- **Exactly one JSON object on `stdout`** (`{"ok": true, ...}` on success, `{"ok": false, "error": {...}}` on failure).
- **All progress/logs/warnings strictly on `stderr`**.
- **Deterministic exit codes**: `0` OK, `2` usage/schema error, `3` input/format error, `4` native library/ABI error, `5` native solver error (includes `native_status`), `6` export error, `7` required backend unavailable.

```bash
# 1. Verify runtime, native DLL ABI, and optional Blender availability
anyhair doctor --json

# 2. Discover presets and full machine-readable parameter schemas
anyhair presets --json
anyhair schema --json

# 3. Inspect a polygon hair mesh before solving
anyhair inspect path/to/hair.glb --json

# 4. Preview exact execution plan without solving or writing files
anyhair convert path/to/hair.glb -o out_dir --groom-format ue-abc,xgen,scalp-obj --dry-run --json

# 5. Generate Unreal/Blender Groom (.abc) + Maya XGen + Scalp OBJ
anyhair groom path/to/hair.glb -o out_groom/ --format ue-abc,xgen,scalp-obj --preset STANDARD --json

# 6. One-shot conversion with SHA-256 manifest.json
anyhair convert path/to/hair.glb -o out_dir \
  --groom-format ue-abc,xgen,scalp-obj \
  --json
```

## Subcommands

| Command | Purpose |
| :--- | :--- |
| `anyhair doctor` | Check Python/NumPy/Pillow, native shared library (`ABI 101`), Blender executable, and format matrix. |
| `anyhair presets [all\|groom]` | List addon-synced Groom (`LIGHT`, `STANDARD`, `HERO`) presets. |
| `anyhair schema [command]` | Output machine-readable JSON Schema of CLI flags, solver parameter types/enums/ranges, formats, and exit codes. |
| `anyhair inspect INPUT` | Report vertex/triangle/material/texture counts, bounds, UV coverage, degenerate faces, non-manifold/winding diagnostics. |
| `anyhair groom INPUT [OUTPUT \| -o OUTPUT]` | Solve volumetric hair curves (`ABI 101`) and export `ue-abc`, `xgen`, `scalp-obj`, and/or `blend`. |
| `anyhair convert INPUT [OUTPUT_DIR \| -o OUTPUT_DIR]` | Unified Groom pipeline writing deliverables and `manifest.json` with byte sizes and SHA-256 digests. |

## Environment Variables

- `ANYHAIR_NATIVE_LIB`: Explicit path to `any_hair_core.dll` / `libany_hair_core.so` / `libany_hair_core.dylib`.
- `ANYHAIR_BLENDER`: Explicit path to the Blender executable (used only for `.fbx`, `.blend`, Draco glTF, or `--backend blender`).
- `ANYHAIR_ADDON_DIR`: Override path to `addon/` when running outside the repository checkout or prebuilt wheel.
