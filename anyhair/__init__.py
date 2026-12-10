"""AnyHair's standalone Python package."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType

__version__ = "1.0.1"
__all__ = ["CliError", "ExitCode", "__version__", "import_addon_core"]

_PACKAGE_DIR = Path(__file__).resolve().parent
_BUNDLED_ADDON = _PACKAGE_DIR / "_addon" / "any_hair"
_REPO_ADDON = _PACKAGE_DIR.parent / "addon" / "any_hair"


def _addon_directory() -> Path:
    """Locate the existing addon package without importing Blender modules."""
    configured = os.environ.get("ANYHAIR_ADDON_DIR")
    if configured:
        directory = Path(configured).expanduser()
        candidates = (directory, directory / "any_hair")
    else:
        spec = importlib.util.find_spec("any_hair")
        installed = (Path(spec.origin).parent,) if spec and spec.origin else ()
        candidates = (_REPO_ADDON, _BUNDLED_ADDON, *installed)
    for directory in candidates:
        if (directory / "__init__.py").is_file() and (directory / "core" / "native_bridge.py").is_file():
            return directory.resolve()

    from .model import CliError, ExitCode

    raise CliError(
        "addon_not_found", ExitCode.NATIVE_ABI, "Cannot locate the AnyHair addon's Python core.",
        hint="Set ANYHAIR_ADDON_DIR to the addon's any_hair directory or its parent addon/ directory.",
        details={"searched": [str(path) for path in candidates]},
    )


def import_addon_core(module: str) -> ModuleType:
    """Import a module of the existing any_hair.core package from the selected addon."""
    if not module.isidentifier():
        raise ValueError("Expected one any_hair.core module name")
    directory = _addon_directory()
    loaded = sys.modules.get("any_hair")
    if loaded is None:
        parent = str(directory.parent)
        if sys.path[:1] != [parent]:
            sys.path.insert(0, parent)
        loaded = importlib.import_module("any_hair")
    if Path(loaded.__file__).resolve().parent != directory:
        from .model import CliError, ExitCode

        raise CliError(
            "addon_conflict", ExitCode.NATIVE_ABI, "A different any_hair package is already loaded.",
            hint="Use a fresh Python process with ANYHAIR_ADDON_DIR set to the desired addon.",
            details={"loaded": str(loaded.__file__), "requested": str(directory)},
        )
    return importlib.import_module(f"any_hair.core.{module}")


def __getattr__(name: str):
    if name in {"CliError", "ExitCode"}:
        from . import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
