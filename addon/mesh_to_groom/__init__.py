from __future__ import annotations

bl_info = {
    "name": "Volumetric Mesh Groom",
    "author": "DSH Studio",
    "version": (0, 3, 1),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar (N) > 毛发 Groom",
    "description": "Convert sculpted or AI-generated hair meshes into volumetric native Blender Hair Curves",
    "category": "Mesh",
}



def register() -> None:
    from . import operators, properties, ui
    properties.register()
    operators.register()
    ui.register()


def unregister() -> None:
    from . import operators, properties, ui
    ui.unregister()
    operators.unregister()
    properties.unregister()
