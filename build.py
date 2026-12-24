"""Build, verify and package the host Blender extension. Requires Python 3.9 or newer."""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None

VERSION = '1.4.1'
ROOT = Path(__file__).resolve().parent
ADDON = ROOT / 'addon' / 'any_hair'
CLI_PKG = ROOT / 'anyhair'
WHEEL_TAGS = {
    'windows-x64': 'win_amd64',
    'linux-x64': 'manylinux_2_17_x86_64',
}
SOURCES = (
    'spatial_and_manifold',
    'flow_and_features',
    'geodesic_and_clumps',
    'strand_root_fitting',
    'strand_rooting',
    'precision_edits',
    'precision_curve_refiner',
    'precision_postpass',
    'macro_guides',
    'gpu_surface_accel_d3d11',
    'structural_evidence',
    'card_geometry',
    'card_v2_common',
    'card_ribbon_locks',
    'card_anime_v2',
    'card_vroid_v3',
    'card_realistic_v2',
    'card_groom_v2',
    'facial_hair',
    'c_api',
)
LIBRARY_FILENAMES = {
    'windows-x64': 'any_hair_core.dll',
    'linux-x64': 'libany_hair_core.so',
    'macos-arm64': 'libany_hair_core.dylib',
}
# Desktop entry points in native/include's groom ABI 101 and Cards ABI v1/v2 headers.
GROOM_ABI = ('mtg_abi_version', 101, (
    'mtg_last_error', 'mtg_free_groom', 'mtg_solve_groom', 'mtg_solve_groom_ex',
    'mtg_solve_groom_with_prior', 'mtg_resolve_canonical_frame', 'mtg_solve_facial_groom_v1',
))
CARDS_ABI = ('ah_cards_abi_version', 1, (
    'ah_cards_last_error', 'ah_solve_cards_v1', 'ah_free_cards_v1',
))
CARDS_V2_ABI = ('ah_cards_abi_version_v2', 2, (
    'ah_solve_cards_v2', 'ah_cards_motion_rig_v2', 'ah_free_cards_v2',
))


def verify_library(binary: Path, *, cards: bool) -> None:
    # Use only stdlib here: the runtime bridge itself requires Python 3.10+.
    library = ctypes.CDLL(str(binary.resolve()))
    contracts = (GROOM_ABI, CARDS_ABI, CARDS_V2_ABI) if cards else (GROOM_ABI,)
    for version_export, expected, exports in contracts:
        missing = [name for name in (version_export, *exports) if not hasattr(library, name)]
        if missing:
            raise RuntimeError(f'missing native exports: {", ".join(missing)}')
        version = getattr(library, version_export)
        version.argtypes = []
        version.restype = ctypes.c_uint32
        actual = version()
        if actual != expected:
            raise RuntimeError(f'{version_export} returned {actual}, expected {expected}')


def verify_desktop_binary(binary: Path) -> None:
    # Isolate the DLL mapping so the verified file can be moved on Windows.
    subprocess.run([sys.executable, __file__, '--verify-cards', binary], check=True)


def host_platform():
    machine = platform.machine().lower()
    if sys.platform == 'darwin' and machine in {'arm64', 'aarch64'}:
        return 'macos-arm64'
    if machine in {'amd64', 'x86_64'} and sys.platform in {'win32', 'linux'}:
        return 'windows-x64' if sys.platform == 'win32' else 'linux-x64'
    raise RuntimeError(f'Unsupported extension platform: {sys.platform} {machine}')


def find_vcvars():
    candidates = [os.environ.get('MTG_VCVARS64'),
                  r'C:\Programs\Microsoft Visual Studio\BuildTools\VC\Auxiliary\Build\vcvars64.bat']
    where = Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    if where.is_file():
        install = subprocess.check_output([where, '-latest', '-products', '*', '-requires',
            'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath'], text=True).strip()
        if install:
            candidates.append(Path(install) / 'VC/Auxiliary/Build/vcvars64.bat')
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise FileNotFoundError('Set MTG_VCVARS64 to vcvars64.bat')


def windows_tbb():
    configured = os.environ.get('MTG_TBB_ROOT')
    root = Path(configured) if configured else Path('D:/Environments/Cpp/oneTBB-2022.3.0')
    include = root / 'include'
    library = root / 'lib/intel64/vc14/tbb12.lib'
    runtime = root / 'redist/intel64/vc14/tbb12.dll'
    if (include / 'oneapi/tbb/parallel_for.h').is_file() and library.is_file() and runtime.is_file():
        return include, library, runtime, root / 'LICENSE.txt'
    if configured:
        raise FileNotFoundError(f'MTG_TBB_ROOT has no complete x64 oneTBB SDK: {root}')
    return None


def build(work, binary, tbb=None):
    sources = [str(ROOT / 'native/src' / (name + '.cpp')) for name in SOURCES]
    include = str(ROOT / 'native/include')
    if os.name == 'nt':
        # Import the toolchain environment once, then invoke cl with an argv list.
        env = dict(os.environ, MTG_VCVARS64_PATH=str(find_vcvars()))
        data = subprocess.check_output('cmd.exe /d /u /v:off /c call "%MTG_VCVARS64_PATH%" >nul && set', env=env)
        env = {key.upper(): value for key, value in (line.split('=', 1) for line in
               data.decode('utf-16le').splitlines() if '=' in line and not line.startswith('='))}
        tbb_flags = ['/DMTG_USE_TBB', '/I' + str(tbb[0]), str(tbb[1])] if tbb else []
        subprocess.run([shutil.which('cl.exe', path=env['PATH']) or 'cl.exe',
                        '/nologo', '/std:c++20', '/O2', '/EHsc', '/MD', '/LD', '/DMTG_BUILD_DLL', '/DMTG_BUILD_CARDS_V2',
                        '/DNDEBUG', '/I' + include, *tbb_flags, *sources, '/link', '/OUT:' + str(binary)],
                       cwd=work, env=env, check=True)
    else:
        cxx = os.environ.get('CXX') or shutil.which('clang++') or shutil.which('g++')
        if not cxx:
            raise FileNotFoundError('Install clang++ or g++, or set CXX')
        platform_flags = ['-shared']
        if sys.platform == 'darwin':
            min_macos = os.environ.get('MACOSX_DEPLOYMENT_TARGET', '13.0')
            platform_flags = [
                '-dynamiclib', '-arch', 'arm64',
                f'-mmacosx-version-min={min_macos}',
                f'-Wl,-install_name,@loader_path/{binary.name}',
            ]
        subprocess.run([cxx, '-std=c++20', '-O2', '-DNDEBUG', '-DMTG_BUILD_DLL', '-DMTG_BUILD_CARDS_V2', '-fPIC', '-pthread',
                        '-fvisibility=hidden', *platform_flags, '-I' + include, *sources, '-o', binary],
                       cwd=work, check=True)
        if sys.platform == 'darwin':
            codesign = shutil.which('codesign')
            if codesign:
                subprocess.run([codesign, '--force', '--sign', '-', str(binary)], check=True)


def parse_manifest(manifest):
    if tomllib is not None:
        return tomllib.loads(manifest)
    pkg_id = re.search(r'^id\s*=\s*"([^"]+)"', manifest, flags=re.M)
    version = re.search(r'^version\s*=\s*"([^"]+)"', manifest, flags=re.M)
    platforms = re.search(r'^platforms\s*=\s*\[([^\]]*)\]', manifest, flags=re.M)
    if not pkg_id or not version or not platforms:
        raise ValueError('Unable to parse id/version/platforms from blender_manifest.toml')
    return {
        'id': pkg_id.group(1),
        'version': version.group(1),
        'platforms': re.findall(r'"([^"]+)"', platforms.group(1)),
    }


def package(binary, tag, dest, runtime_files=()):
    manifest = (ADDON / 'blender_manifest.toml').read_text(encoding='utf-8')
    parsed = parse_manifest(manifest)
    if parsed['version'] != VERSION or tag not in parsed['platforms']:
        raise ValueError('Manifest disagrees with build version/platform')
    host_manifest, replacements = re.subn(r'^platforms[ \t]*=[ \t]*\[[^\]]*\]', f'platforms = ["{tag}"]', manifest, flags=re.M)
    if replacements != 1:
        raise ValueError('Unable to scope blender_manifest.toml to the build platform')
    with ZipFile(dest, 'w', ZIP_DEFLATED) as archive:
        for path in sorted(ADDON.rglob('*')):
            rel = path.relative_to(ADDON)
            if not path.is_file() or any(p.startswith('.') or p == '__pycache__' for p in rel.parts):
                continue
            if path.suffix.lower() in {'.pyc', '.pdb', '.exp', '.lib', '.obj'} or rel.parts[0] == 'bin':
                continue
            if rel.name == 'blender_manifest.toml':
                archive.writestr(rel.as_posix(), host_manifest)
            else:
                archive.write(path, rel.as_posix())
        archive.write(binary, 'bin/' + binary.name)
        for runtime in runtime_files:
            archive.write(runtime, 'bin/' + runtime.name)


def _iter_package_files(base):
    for path in sorted(base.rglob('*')):
        rel = path.relative_to(base)
        if not path.is_file() or any(p.startswith('.') or p == '__pycache__' for p in rel.parts):
            continue
        if path.suffix.lower() in {'.pyc', '.pdb', '.exp', '.lib', '.obj'}:
            continue
        yield path, rel


def package_cli_zip(binary, tag, dest, tbb=None):
    with ZipFile(dest, 'w', ZIP_DEFLATED) as archive:
        for path, rel in _iter_package_files(CLI_PKG):
            archive.write(path, 'anyhair/' + rel.as_posix())
        for path, rel in _iter_package_files(ADDON):
            if rel.parts[0] == 'bin':
                continue
            archive.write(path, 'addon/any_hair/' + rel.as_posix())
        archive.write(binary, 'addon/any_hair/bin/' + binary.name)
        if tbb:
            archive.write(tbb[2], 'addon/any_hair/bin/tbb12.dll')
            archive.write(tbb[3], 'addon/any_hair/bin/oneTBB-LICENSE.txt')
        for extra in ('LICENSE', 'pyproject.toml', 'docs/cli.md', 'docs/mcp_setup.md'):
            extra_path = ROOT / extra
            if extra_path.is_file():
                archive.write(extra_path, extra)
        if tag == 'windows-x64':
            archive.writestr(
                'anyhair.cmd',
                '@echo off\r\nsetlocal\r\nset "PYTHONPATH=%~dp0;%PYTHONPATH%"\r\npython -B -m anyhair %*\r\n',
            )
        else:
            launcher = ZipInfo('anyhair.sh')
            launcher.create_system = 3  # Unix permissions, even when generating on another host.
            launcher.external_attr = 0o100755 << 16
            archive.writestr(launcher, POSIX_CLI_LAUNCHER)


POSIX_CLI_LAUNCHER = """\
#!/usr/bin/env sh
set -eu
DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export PYTHONPATH="$DIR${PYTHONPATH:+:$PYTHONPATH}"
python_supported() {
    "$1" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))' >/dev/null 2>&1
}
if [ -n "${ANYHAIR_PYTHON:-}" ]; then
    if python_supported "$ANYHAIR_PYTHON"; then
        exec "$ANYHAIR_PYTHON" -B -m anyhair "$@"
    fi
    printf '%s\\n' 'ANYHAIR_PYTHON must point to a working Python 3.10 or newer.' >&2
    exit 1
fi
for python in python3.13 python3.12 python3.11 python3.10; do
    if python_supported "$python"; then
        exec "$python" -B -m anyhair "$@"
    fi
done
if [ "$(uname -s)" = Darwin ]; then
    for app in /Applications/Blender.app "$HOME/Applications/Blender.app"; do
        for python in "$app"/Contents/Resources/*/python/bin/python3.[0-9]*; do
            if [ -x "$python" ] && python_supported "$python"; then
                exec "$python" -B -m anyhair "$@"
            fi
        done
    done
fi
if python_supported python3; then
    exec python3 -B -m anyhair "$@"
fi
printf '%s\\n' 'AnyHair requires Python 3.10 or newer. Set ANYHAIR_PYTHON to its executable.' >&2
exit 1
"""


def wheel_platform(binary: Path, tag: str) -> str:
    if tag != 'macos-arm64':
        return WHEEL_TAGS[tag]
    # Derive from the linked Mach-O, including any compiler normalization of
    # MACOSX_DEPLOYMENT_TARGET. Wheel platform tags cannot express patch levels.
    metadata = subprocess.check_output(['xcrun', 'vtool', '-arch', 'arm64', '-show-build', binary], text=True)
    match = re.search(r'^\s*minos\s+(\d+)(?:\.(\d+))?(?:\.(\d+))?\s*$', metadata, re.M)
    if match is None or int(match[3] or 0) != 0:
        raise RuntimeError('macOS wheel requires a Mach-O minimum OS expressible as major.minor')
    return f'macosx_{int(match[1])}_{int(match[2] or 0)}_arm64'


def package_cli_wheel(binary, tag, dest_dir, tbb=None):
    wheel_plat = wheel_platform(binary, tag)
    wheel_path = dest_dir / f'anyhair-{VERSION}-py3-none-{wheel_plat}.whl'
    dist_info = f'anyhair-{VERSION}.dist-info'
    records = []

    def add_bytes(archive, arcname, data):
        archive.writestr(arcname, data)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode('ascii')
        records.append(f'{arcname},sha256={digest},{len(data)}')

    def add_file(archive, src, arcname):
        add_bytes(archive, arcname, Path(src).read_bytes())

    with ZipFile(wheel_path, 'w', ZIP_DEFLATED) as archive:
        for path, rel in _iter_package_files(CLI_PKG):
            add_file(archive, path, 'anyhair/' + rel.as_posix())
        for path, rel in _iter_package_files(ADDON):
            if rel.parts[0] == 'bin':
                continue
            add_file(archive, path, 'anyhair/_addon/any_hair/' + rel.as_posix())
        add_file(archive, binary, 'anyhair/_addon/any_hair/bin/' + binary.name)
        if tbb:
            add_file(archive, tbb[2], 'anyhair/_addon/any_hair/bin/tbb12.dll')
            add_file(archive, tbb[3], 'anyhair/_addon/any_hair/bin/oneTBB-LICENSE.txt')
        metadata = (
            'Metadata-Version: 2.1\n'
            'Name: anyhair\n'
            f'Version: {VERSION}\n'
            'Summary: Command-line tools and MCP server for AnyHair mesh-to-groom and hair-card conversion\n'
            'License: Apache-2.0\n'
            'Requires-Python: >=3.10\n'
            'Requires-Dist: numpy>=1.24\n'
            'Provides-Extra: textures\n'
            'Requires-Dist: Pillow>=10.0; extra == "textures"\n'
        ).encode('utf-8')
        wheel_meta = (
            'Wheel-Version: 1.0\n'
            'Generator: anyhair-build\n'
            'Root-Is-Purelib: false\n'
            f'Tag: py3-none-{wheel_plat}\n'
        ).encode('utf-8')
        entry_points = b'[console_scripts]\nanyhair = anyhair.cli:main\nanyhair-mcp = anyhair.mcp_server:main\n'
        add_bytes(archive, f'{dist_info}/METADATA', metadata)
        add_bytes(archive, f'{dist_info}/WHEEL', wheel_meta)
        add_bytes(archive, f'{dist_info}/entry_points.txt', entry_points)
        if (ROOT / 'LICENSE').is_file():
            add_file(archive, ROOT / 'LICENSE', f'{dist_info}/LICENSE')
        record_name = f'{dist_info}/RECORD'
        records.append(f'{record_name},,')
        archive.writestr(record_name, ('\n'.join(records) + '\n').encode('utf-8'))
    return wheel_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    verify = parser.add_mutually_exclusive_group()
    verify.add_argument('--verify', metavar='LIBRARY', type=Path, help='verify the v1.4.1 desktop groom exports and ABI')
    verify.add_argument('--verify-cards', metavar='LIBRARY', type=Path, help='verify the v1.4.1 desktop groom and cards exports and ABIs')
    parser.add_argument('--native-only', action='store_true', help='build and install the native library without packaging')
    parser.add_argument('--with-cli', action='store_true', help='also build compiled standalone CLI zip and wheel packages')
    args = parser.parse_args()
    binary = args.verify or args.verify_cards
    if binary is not None:
        try:
            verify_library(binary, cards=args.verify_cards is not None)
        except (OSError, RuntimeError) as exc:
            raise SystemExit(f'{binary}: {exc}') from None
        return
    tag = host_platform()
    dist = ROOT / 'dist'
    dist.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get('MTG_BUILD_SCRATCH', dist)) as scratch:
        work = Path(scratch)
        binary = work / LIBRARY_FILENAMES[tag]
        tbb = windows_tbb() if os.name == 'nt' else None
        build(work, binary, tbb)
        runtime_files = ()
        if tbb:
            runtime_files = (work / tbb[2].name, work / 'oneTBB-LICENSE.txt')
            shutil.copy2(tbb[2], runtime_files[0])
            shutil.copy2(tbb[3], runtime_files[1])
        verify_desktop_binary(binary)
        archive = work / f'any_hair-{VERSION}-{tag}.zip'
        cli_zip = None
        cli_wheel = None
        if not args.native_only:
            package(binary, tag, archive, runtime_files)
            if args.with_cli and CLI_PKG.is_dir():
                cli_zip = work / f'anyhair-cli-{VERSION}-{tag}.zip'
                package_cli_zip(binary, tag, cli_zip, tbb)
                cli_wheel = package_cli_wheel(binary, tag, work, tbb)
        (ADDON / 'bin').mkdir(exist_ok=True)
        for runtime in runtime_files:
            runtime.replace(ADDON / 'bin' / runtime.name)
        installed = binary.replace(ADDON / 'bin' / binary.name)
        if args.native_only:
            print(installed)
        else:
            print(archive.replace(dist / archive.name))
            if cli_zip is not None:
                print(cli_zip.replace(dist / cli_zip.name))
            if cli_wheel is not None:
                print(cli_wheel.replace(dist / cli_wheel.name))


if __name__ == '__main__':
    main()
