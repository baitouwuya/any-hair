"""Compile native C++20 Mesh-to-Groom solver to WebAssembly (Emscripten)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "web" / "public" / "wasm"
SOURCES = (
    "spatial_and_manifold",
    "flow_and_features",
    "geodesic_and_clumps",
    "strand_root_fitting",
    "strand_rooting",
    "precision_edits",
    "precision_curve_refiner",
    "precision_postpass",
    "macro_guides",
    "facial_hair",
    "structural_evidence",
    "card_geometry",
    "card_v2_common",
    "card_ribbon_locks",
    "card_anime_v2",
    "card_vroid_v3",
    "card_realistic_v2",
    "card_groom_v2",
    "card_wlr_field",
    "card_wlr_fit",
    "card_wlr_bed",
    "c_api",
    "wasm_api",
)


def find_emsdk() -> Path | None:
    env_script = "emsdk_env.bat" if os.name == "nt" else "emsdk_env.sh"
    candidates = [os.environ.get("EMSDK")]
    if os.name == "nt":
        candidates.extend([r"D:\Environments\SDK\emsdk", r"C:\emsdk", r"D:\emsdk"])
    else:
        candidates.extend(["/opt/homebrew/opt/emscripten", "/usr/local/emsdk"])
    candidates.append(str(Path.home() / "emsdk"))
    for c in candidates:
        if not c:
            continue
        root = Path(c)
        if (root / env_script).is_file() or (root / "upstream" / "emscripten" / "em++").is_file() or (root / "bin" / "em++").is_file():
            return root
    return None


def build_variant(empp_exe: str, env: dict | None, *, memory64: bool) -> None:
    suffix = "_64" if memory64 else ""
    out_js = OUT_DIR / f"mesh_to_groom{suffix}.js"
    include = str(ROOT / "native" / "include")
    sources = [str(ROOT / "native" / "src" / f"{name}.cpp") for name in SOURCES]

    pool_expr = "Math.min(32,Math.max(1,((typeof navigator!=='undefined'&&navigator.hardwareConcurrency)||4)-1))"
    flags = [
        "-std=c++20",
        "-O3",
        "-flto",
        "-fno-rtti",
        "-DNDEBUG",
        "-DMTG_BUILD_CARDS_V2",
        "-DMTG_WLR_SEPARATE_TU",
        "-msimd128",
        "-msse2",
        "-pthread",
        "-fwasm-exceptions",
        *(["-sMEMORY64=1"] if memory64 else []),
        "-I" + include,
        *sources,
        "-sMODULARIZE=1",
        "-sEXPORT_ES6=1",
        "-sEXPORT_NAME=createMtgModule",
        "-sENVIRONMENT=web,worker,node",
        f"-sPTHREAD_POOL_SIZE={pool_expr}",
        "-sPTHREAD_POOL_SIZE_STRICT=2",
        "-sALLOW_MEMORY_GROWTH=1",
        "-sABORTING_MALLOC=0",
        "-sINITIAL_MEMORY=268435456",
        f"-sMAXIMUM_MEMORY={'16GB' if memory64 else '4GB'}",
        "-sSTACK_SIZE=2097152",
        "-sDEFAULT_PTHREAD_STACK_SIZE=2097152",
        "-sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32,HEAPU32,HEAPF32,UTF8ToString",
        "-o",
        str(out_js),
    ]
    subprocess.run([empp_exe, *flags], cwd=ROOT, env=env, check=True)
    wasm_path = OUT_DIR / f"mesh_to_groom{suffix}.wasm"
    label = "WASM64 (16GB)" if memory64 else "WASM32 (4GB)"
    print(f"Built {label} successfully:")
    print(f"  JS  : {out_js} ({out_js.stat().st_size / 1024:.1f} KB)")
    print(f"  WASM: {wasm_path} ({wasm_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    empp = shutil.which("em++")
    env = None
    if empp:
        empp_exe = empp
    else:
        emsdk = find_emsdk()
        if not emsdk:
            raise FileNotFoundError("Emscripten (em++) not found in PATH or standard EMSDK locations.")
        if os.name == "nt":
            env_bat = emsdk / "emsdk_env.bat"
            data = subprocess.check_output(
                f'cmd.exe /d /u /v:off /c call "{env_bat}" >nul 2>&1 && set',
                env=dict(os.environ),
            )
            env = {
                k.upper(): v
                for k, v in (
                    line.split("=", 1)
                    for line in data.decode("utf-16le").splitlines()
                    if "=" in line and not line.startswith("=")
                )
            }
            tool_dir = emsdk / "upstream" / "emscripten"
            fallback = tool_dir / ("em++.exe" if (tool_dir / "em++.exe").is_file() else "em++.bat")
            empp_exe = shutil.which("em++", path=env.get("PATH", "")) or str(fallback)
        else:
            env = dict(os.environ)
            env_sh = emsdk / "emsdk_env.sh"
            if env_sh.is_file():
                raw = subprocess.check_output(
                    ["/bin/bash", "-c", 'source "$1" >/dev/null 2>&1 && env -0', "_", str(env_sh)],
                    env=env,
                )
                env = {
                    k: v
                    for entry in raw.decode("utf-8", "surrogateescape").split("\0")
                    if "=" in entry
                    for k, v in (entry.split("=", 1),)
                }
            empp_exe = (
                shutil.which("em++", path=env.get("PATH", ""))
                or (str(emsdk / "bin" / "em++") if (emsdk / "bin" / "em++").is_file() else str(emsdk / "upstream" / "emscripten" / "em++"))
            )

    build_variant(empp_exe, env, memory64=False)
    build_variant(empp_exe, env, memory64=True)


if __name__ == "__main__":
    main()
