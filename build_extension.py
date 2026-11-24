#!/usr/bin/env python3
"""Validate and build the Extension and legacy packages for Blender 5.3."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
ADDON_DIR = ROOT / "addon" / "mesh_to_groom"
DIST_DIR = ROOT / "dist"
BLENDER_EXE = Path(r"C:\Programs\Blender\blender-5.3.0-windows-x64\blender.exe")
DELIVERABLES_DIR = Path(r"D:\Output\Deliverables")


def main() -> int:
    manifest = tomllib.loads((ADDON_DIR / "blender_manifest.toml").read_text(encoding="utf-8"))
    pkg_id = manifest["id"]
    version = manifest["version"]
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    out_zip = DIST_DIR / f"{pkg_id}-{version}.zip"

    subprocess.run(
        [str(BLENDER_EXE), "--command", "extension", "validate", str(ADDON_DIR)],
        check=True,
    )
    subprocess.run(
        [
            str(BLENDER_EXE),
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
