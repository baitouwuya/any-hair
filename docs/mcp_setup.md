# AnyHair MCP setup

## Choose how to run

- **Headless (default):** the client launches `python -B -m anyhair mcp` as a child process. No network listener, Blender GUI, MCP SDK, Pillow or pytest is required. Use Python 3.10+ with NumPy 1.24+ and the AnyHair checkout. The solver tools need the platform's existing AnyHair native library. Inspection, discovery and software previews work without it.
- **Live Blender (optional):** the same process can also call the opt-in AnyHair add-on bridge in an open scene. It does not start Blender or enable the bridge for you. Blender 5.0+ is supported; 5.3 is recommended.

From the repository root, check `python -B -m anyhair doctor --json` first. The server commands `python -B -m anyhair mcp` and `python -B -m anyhair.mcp_server` are equivalent. `anyhair-mcp` is the console script after installation. An idle server waits silently for requests on stdin; use the doctor command rather than typing prose into the terminal.

Use the absolute Python executable that has NumPy installed. Set `PYTHONPATH` to the checkout if the client starts elsewhere. For an installed CLI without a checkout, point `ANYHAIR_ADDON_DIR` at the matching `addon/any_hair` directory. Optional overrides: `ANYHAIR_NATIVE_LIB` (full shared-library path) and `ANYHAIR_BLENDER` (full executable path). Keep these settings in the client environment, not tool arguments. Use only trusted inputs and grant the client access only to intended project and output directories. Solves publish artifacts and `manifest.json`; use a different `out_dir` per run to avoid replacing earlier outputs.

## Client configurations

Replace example paths below. Forward slashes in Windows JSON avoid escaping backslashes. Merge the `anyhair` entry into an existing server map instead of replacing other servers.

- **Antigravity:** open the MCP manager, choose the global or trusted workspace `mcp_config.json`, and add the JSON below. For long solves you can add `"timeoutSeconds": 600` inside `anyhair`.
- **Claude Desktop:** Settings → Developer → Edit Config, then update `claude_desktop_config.json` with the same JSON and restart the app.
- **Cursor:** use the project `.cursor/mcp.json` or user `~/.cursor/mcp.json` with the same JSON and enable the server in MCP settings.

```json
{
  "mcpServers": {
    "anyhair": {
      "command": "D:/Environments/Python/hair/Scripts/python.exe",
      "args": ["-B", "-m", "anyhair", "mcp"],
      "env": {"PYTHONPATH": "D:/Projects/Blender/mesh-to-groom"}
    }
  }
}
```

**Codex CLI:** use `codex mcp add anyhair --env PYTHONPATH=D:/Projects/Blender/mesh-to-groom -- D:/Environments/Python/hair/Scripts/python.exe -B -m anyhair mcp` and verify with `codex mcp list`. Alternatively, add this table to `~/.codex/config.toml`:

```toml
[mcp_servers.anyhair]
command = "D:/Environments/Python/hair/Scripts/python.exe"
args = ["-B", "-m", "anyhair", "mcp"]
cwd = "D:/Projects/Blender/mesh-to-groom"
tool_timeout_sec = 600
```

On macOS Apple Silicon (if you do not have a separate Python 3.10+ environment with NumPy), you can use Blender's bundled Python directly (or `anyhair-mcp` after installing the macOS `arm64` wheel):

```json
{
  "mcpServers": {
    "anyhair": {
      "command": "/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13",
      "args": ["-B", "-m", "anyhair", "mcp"],
      "env": {"PYTHONPATH": "/path/to/any-hair"}
    }
  }
}
```

## Inspect, solve, check

Start with `anyhair_doctor` and `anyhair_list_presets` (no arguments). The `groom` preset group controls density, `head` selects style, `facial` selects beard presets and `cards` sets triangle budgets. `lookdev_scope` distinguishes native geometry from Blender GN, shader and web effects. `anyhair_get_schema` accepts `{"command":"groom"}`, `cards` or `convert`; use the relevant `params_schema` or `params_schema_by_abi["2"]` for extra fields under `params`. Explicit top-level controls override matching parameters.

1. `anyhair_inspect_mesh`: `{"input_path":"D:/Library/3D-Assets/hair.glb"}`. Review `input.parts`, counts, UVs, colors and bounds. `recommended_front_axis` is a bounding-box heuristic, not a detected face. Use `part` for comma-separated glTF node/mesh names. `up_axis` is `auto`, `y` or `z`; `scale` is meters per unit. GLB/glTF, OBJ and PLY have standalone readers. FBX, BLEND, evaluated assets and scalp vertex groups require background Blender. No image library is needed for the diagnostic PNG; imported textures may have their own codec requirements.
2. Call `anyhair_solve_groom` with, for example:

```json
{
  "input_path": "D:/Library/3D-Assets/hair.glb",
  "out_dir": "D:/Output/3D/HairGroom",
  "target_mode": "head", "preset": "LIGHT", "hair_style_preset": "REALISTIC_FINE",
  "strand_count": 2400, "front_axis": "NEG_Y", "formats": ["ue-abc", "xgen"],
  "render_preview": true, "preview_backend": "software"
}
```

For facial hair use `"target_mode":"facial", "facial_preset":"short"` instead of the head preset and style. `beard` also selects facial mode. Use `scalp` for the binding surface, `head_mesh` for a collider, or set `params.base_part` and `params.collider_part` on a multi-part glTF. Review `export_geometry_mode`, any per-format overrides and `unapplied_lookdev_fields`: the preview shows raw geometry, not a finished shader or evaluated GN children.

For `"formats":["xgen"]`, set `xgen_profile` (`guides` by default or `interactive`) and `xgen_scale_mode` (`scene` by default, `raw-cm`, `calibrated` or `custom`) at the top level of `anyhair_solve_groom`. Only `custom` takes `xgen_scale_cm`, a required positive number of centimetres per world unit. The separate `scale` field controls solver input units. See [Maya XGen scale and profile](cli.md#maya-xgen-scale-and-profile).

3. Alternatively call `anyhair_solve_cards` (Beta; v2, `anime` or `realistic`):

```json
{
  "input_path": "D:/Library/3D-Assets/hair.glb",
  "scalp": "D:/Library/3D-Assets/cap.obj", "scalp_flip_normals": false,
  "out_dir": "D:/Output/3D/HairCards", "style": "realistic",
  "budget": 15000, "atlas_size": 1024, "formats": ["glb"],
  "export_atlas_pngs": true, "render_preview": true
}
```

`scalp` is optional. For authored binding, supply a `scalp_mask` file or `scalp_vertex_group` (Blender), not both. See the [CLI contracts](cli.md) for supported mask formats and output combinations.

4. `anyhair_render_preview` works independently: `{"input_path":"D:/Library/3D-Assets/hair.glb","out_dir":"D:/Output/3D/HairCheck","backend":"software"}`. Optionally add `head_mesh` and an exported `output_mesh` for comparison. `output_path` selects a PNG instead of `out_dir`. `input_backend` selects the mesh loader. Use `render_preview:true` during a solve to inspect actual strand roots and card IDs without re-importing an export. `preview_backend:"blender"` requests background Workbench, not the live bridge. If unavailable, retry with `software`.

The first text block contains JSON with `qa`, artifact paths and, when requested, `preview_path`. The PNG is also returned inline as an MCP `image` block. The 800×800 sheet shows front, front-left, side and back views. Blue-gray is the source, warm clay the head, teal strands run dark to light from root to tip, and different colors distinguish cards. Workbench uses object colors instead. Both backends compute the same software QA, even when a solve omits PNG output.

- `bbox_expansion_ratio` is output extent divided by source extent per axis; `bbox_coverage` is intersection extent divided by source extent. Zero source extents give `null`.
- `silhouette_coverage` compares **independent** source/output masks before head occlusion. `coverage` is overlap/source, `area_ratio` is output/source and `iou` is overlap/union. Source-only sheets report the occupied tile fraction. Thin strands need not cover a solid mesh fully.
- `strand_length` uses full control polygons in meters. `root_to_source` samples up to 128 roots (first vertex per card as a proxy) and measures distance to source triangles, not to the authored scalp. Read warnings alongside the images; a deliberately inset scalp can increase root distances. Card reports include atlas dimensions and triangle budget utilization.

## Live bridge

In Blender, enable the matching add-on, open the 3D Viewport → **N** → **AnyHair**, choose a port and click **Start MCP Bridge**. Alternatively launch Blender with `ANYHAIR_AUTOSTART_MCP_BRIDGE=1`. `ANYHAIR_BLENDER_BRIDGE_PORT` overrides the sidebar port (default `9876`); set the same value for the MCP process or pass `port` to its Blender tools. `anyhair_blender_status` returns `connected:false` and instructions if offline.

The socket binds only to `127.0.0.1`. It has **no authentication**: other local processes can change the scene and export files while it is running. Use it on a trusted machine, do not forward the port, and click **Stop MCP Bridge** when finished. Unregistering the add-on also stops the listener. Only named actions are available; no arbitrary Python or operator dispatch. Socket threads queue plain data; a Blender main-thread timer runs the actions. A 120-second timeout cancels queued edits, not operators that already started. Inspect the scene before retrying an in-progress action.

`anyhair_blender_action` takes `{"action":"select_source","params":{"name":"Hair"}}`. Use the following actions in order as needed:

| Action | `params` |
| --- | --- |
| `ping`, `get_status`, `list_objects` | `{}` |
| `select_source` | `{"name":"Hair"}` (visible mesh, Object Mode) |
| `apply_preset` | `{"preset":"LIGHT"}` or another registry key |
| `set_params` | `{"front_axis":"NEG_Y","head_mesh":"Head","auto_budget":false,"strand_count":2400}` (add-on RNA names, mesh pointers by name) |
| `generate_groom`, `generate_cards` | `{}` after setting the source and parameters |
| `export_ue`, `export_xgen` | `{"filepath":"D:/Output/3D/live.abc"}` with an active groom |
| `capture_viewport_preview` | `{"filepath":"D:/Output/3D/live.png"}` with an open 3D viewport |

## Transport and tests

The server negotiates `2025-06-18`, `2025-03-26` or `2024-11-05`. Send `initialize`, then `notifications/initialized`. Stdio is UTF-8 JSON-RPC 2.0, one message per line. `Content-Length` is accepted on input only. Notifications have no reply. Logs go to stderr. June results also include `structuredContent`; earlier clients can parse the JSON text. Resources: `anyhair://doctor`, `anyhair://presets`, `anyhair://schema/groom`, `anyhair://schema/cards`.

Run `python -B -m unittest tests.test_mcp_server tests.test_cli_contract`. The MCP suite exercises protocol errors, noisy helpers, numeric QA, PNG decoding and live bridge scheduling with no native binary. Native integration cases run when the library is present.
