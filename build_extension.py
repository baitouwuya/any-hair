#!/usr/bin/env python3
"""Validate and build the Extension and legacy packages for Blender 5.3."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None

ROOT = Path(__file__).resolve().parent
ADDON_DIR = ROOT / "addon" / "any_hair"
DIST_DIR = ROOT / "dist"
DELIVERABLES_DIR = Path(os.environ.get("MTG_DELIVERABLES_DIR", r"D:\Output\Deliverables"))


def find_blender() -> Path:
    candidates: list[Path] = []
    env_blender = os.environ.get("BLENDER_EXE")
    if env_blender:
        candidates.append(Path(env_blender))
    if sys.platform == "darwin":
        candidates.extend(
            [
                Path("/Applications/Blender.app/Contents/MacOS/Blender"),
                Path.home() / "Applications" / "Blender.app" / "Contents" / "MacOS" / "Blender",
            ]
        )
    elif sys.platform == "win32":
        candidates.append(Path(r"C:\Programs\Blender\blender-5.3.0-windows-x64\blender.exe"))
    which_blender = shutil.which("blender")
    if which_blender:
        candidates.append(Path(which_blender))
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved.is_file():
            return resolved
    raise FileNotFoundError("Blender executable not found. Install Blender 5.0+ or set BLENDER_EXE.")


def _parse_manifest(text: str) -> dict[str, str]:
    if tomllib is not None:
        return tomllib.loads(text)
    pkg_id = re.search(r'^id\s*=\s*"([^"]+)"', text, flags=re.M)
    version = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.M)
    if not pkg_id or not version:
        raise ValueError("Unable to parse id/version from blender_manifest.toml")
    return {"id": pkg_id.group(1), "version": version.group(1)}


def main() -> int:
    blender_exe = find_blender()
    manifest = _parse_manifest((ADDON_DIR / "blender_manifest.toml").read_text(encoding="utf-8"))
    pkg_id = manifest["id"]
    version = manifest["version"]
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    out_zip = DIST_DIR / f"{pkg_id}-{version}.zip"

    subprocess.run(
        [str(blender_exe), "--command", "extension", "validate", str(ADDON_DIR)],
        check=True,
    )
    subprocess.run(
        [
            str(blender_exe),
            "--command",
            "extension",
            "build",
            "--source-dir",
            str(ADDON_DIR),
            "--output-filepath",
            str(out_zip),
        ],
        check=True,
    )
    print(f"Built extension package: {out_zip} ({out_zip.stat().st_size:,} bytes)")

    legacy_zip = DIST_DIR / f"{pkg_id}-{version}-legacy.zip"
    # Reuse Blender's filtered package contents; only the install layout differs.
    with ZipFile(out_zip) as extension, ZipFile(legacy_zip, "w", ZIP_DEFLATED) as legacy:
        for entry in extension.infolist():
            if not entry.is_dir():
                legacy.writestr(f"{pkg_id}/{entry.filename}", extension.read(entry))
    print(f"Built legacy package: {legacy_zip} ({legacy_zip.stat().st_size:,} bytes)")

    if "--sync-deliverables" in sys.argv and DELIVERABLES_DIR.is_dir():
        for package in (out_zip, legacy_zip):
            dest = DELIVERABLES_DIR / package.name
            shutil.copy2(package, dest)
            print(f"Synced deliverable: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
