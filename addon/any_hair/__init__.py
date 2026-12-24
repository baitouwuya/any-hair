from __future__ import annotations

import os

bl_info = {
    "name": "AnyHair",
    "author": "baitouwuya",
    "version": (1, 4, 1),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar (N) > AnyHair",
    "description": "Convert sculpted or AI-generated hair meshes into volumetric native Blender Hair Curves or Hair Cards",
    "category": "Mesh",
}


def register() -> None:
    from . import operators, properties, ui
    properties.register()
    operators.register()
    ui.register()
    if os.environ.get("ANYHAIR_AUTOSTART_MCP_BRIDGE") == "1":
        from . import mcp_bridge
        try:
            mcp_bridge.start()
        except (OSError, ValueError) as exc:
            print(f"AnyHair MCP bridge not started: {exc}")


def unregister() -> None:
    from . import mcp_bridge, operators, properties, ui
    mcp_bridge.stop()
    ui.unregister()
    operators.unregister()
    properties.unregister()
