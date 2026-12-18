#!/usr/bin/env python3
"""Validate and build the Extension and legacy packages for Blender 5.3."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from build import ADDON as ADDON_DIR
from build import LIBRARY_FILENAMES, ROOT, host_platform, package, parse_manifest, verify_desktop_binary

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


def main() -> int:
    tag = host_platform()
    binary = ADDON_DIR / "bin" / LIBRARY_FILENAMES[tag]
    rebuild = f'Rebuild the native library with "{sys.executable}" "{ROOT / "build.py"}" --native-only.'
    if not binary.is_file():
        raise SystemExit(f"Missing native library: {binary}. {rebuild}")
    try:
        verify_desktop_binary(binary)
    except subprocess.CalledProcessError:
        raise SystemExit(f"Native library verification failed: {binary}. {rebuild}") from None

    blender_exe = find_blender()
    manifest = parse_manifest((ADDON_DIR / "blender_manifest.toml").read_text(encoding="utf-8"))
    pkg_id = manifest["id"]
    stem = f'{pkg_id}-{manifest["version"]}-{tag}'
    runtime = binary.with_name("tbb12.dll")
    runtime_files = (runtime, runtime.with_name("oneTBB-LICENSE.txt")) if tag == "windows-x64" and runtime.is_file() else ()
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST_DIR) as scratch:
        work = Path(scratch)
        extension = work / f"{stem}.zip"
        legacy = work / f"{stem}-legacy.zip"
        package(binary, tag, extension, runtime_files)
        subprocess.run([str(blender_exe), "--command", "extension", "validate", str(extension)], check=True)
        # Reuse the verified host-specific package contents; only the install layout differs.
        with ZipFile(extension) as source, ZipFile(legacy, "w", ZIP_DEFLATED) as archive:
            for entry in source.infolist():
                if not entry.is_dir():
                    archive.writestr(f"{pkg_id}/{entry.filename}", source.read(entry))
        out_zip = extension.replace(DIST_DIR / extension.name)
        legacy_zip = legacy.replace(DIST_DIR / legacy.name)
    print(f"Built extension package: {out_zip} ({out_zip.stat().st_size:,} bytes)")
    print(f"Built legacy package: {legacy_zip} ({legacy_zip.stat().st_size:,} bytes)")

    if "--sync-deliverables" in sys.argv and DELIVERABLES_DIR.is_dir():
        for artifact in (out_zip, legacy_zip):
            dest = DELIVERABLES_DIR / artifact.name
            shutil.copy2(artifact, dest)
            print(f"Synced deliverable: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
