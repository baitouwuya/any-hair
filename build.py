"""Build, verify and package the host Blender extension. Run with Python 3.11+."""
import argparse
import base64
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None

VERSION = '1.2.0'
ROOT = Path(__file__).resolve().parent
ADDON = ROOT / 'addon' / 'any_hair'
CLI_PKG = ROOT / 'anyhair'
WHEEL_TAGS = {
    'windows-x64': 'win_amd64',
    'macos-arm64': 'macosx_13_0_arm64',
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
    'gpu_surface_accel_d3d11',
    'structural_evidence',
    'card_geometry',
    'facial_hair',
    'c_api',
)
sys.path.insert(0, str(ADDON.parent))
from any_hair.core.native_bridge import library_filename, load_cards_library, load_library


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
                        '/nologo', '/std:c++20', '/O2', '/EHsc', '/MD', '/LD', '/DMTG_BUILD_DLL',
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
                '-dynamiclib',
                f'-mmacosx-version-min={min_macos}',
                f'-Wl,-install_name,@loader_path/{binary.name}',
            ]
        subprocess.run([cxx, '-std=c++20', '-O2', '-DNDEBUG', '-DMTG_BUILD_DLL', '-fPIC', '-pthread',
                        '-fvisibility=hidden', *platform_flags, '-I' + include, *sources, '-o', binary],
                       cwd=work, check=True)
        if sys.platform == 'darwin':
            codesign = shutil.which('codesign')
            if codesign:
                subprocess.run([codesign, '--force', '--sign', '-', str(binary)], check=True)


def _parse_manifest(manifest):
    if tomllib is not None:
        return tomllib.loads(manifest)
    version = re.search(r'^version\s*=\s*"([^"]+)"', manifest, flags=re.M)
    platforms = re.search(r'^platforms\s*=\s*\[([^\]]*)\]', manifest, flags=re.M)
    if not version or not platforms:
        raise ValueError('Unable to parse version/platforms from blender_manifest.toml')
    return {
        'version': version.group(1),
        'platforms': re.findall(r'"([^"]+)"', platforms.group(1)),
    }


def package(binary, tag, dest, tbb=None):
    manifest = (ADDON / 'blender_manifest.toml').read_text(encoding='utf-8')
    parsed = _parse_manifest(manifest)
    if parsed['version'] != VERSION or tag not in parsed['platforms']:
        raise ValueError('Manifest disagrees with build version/platform')
    with ZipFile(dest, 'w', ZIP_DEFLATED) as archive:
        for path in sorted(ADDON.rglob('*')):
            rel = path.relative_to(ADDON)
            if not path.is_file() or any(p.startswith('.') or p == '__pycache__' for p in rel.parts):
                continue
            if path.suffix.lower() in {'.pyc', '.pdb', '.exp', '.lib', '.obj'} or rel.parts[0] == 'bin':
                continue
            if rel.name == 'blender_manifest.toml':
                archive.writestr(rel.as_posix(), re.sub(r'^platforms = .*$', f'platforms = ["{tag}"]', manifest, flags=re.M))
            else:
                archive.write(path, rel.as_posix())
        archive.write(binary, 'bin/' + binary.name)
        if tbb:
            archive.write(tbb[2], 'bin/tbb12.dll')
            archive.write(tbb[3], 'bin/oneTBB-LICENSE.txt')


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
        for extra in ('LICENSE', 'pyproject.toml', 'docs/cli.md'):
            extra_path = ROOT / extra
            if extra_path.is_file():
                archive.write(extra_path, extra)
        if tag == 'windows-x64':
            archive.writestr(
                'anyhair.cmd',
                '@echo off\r\nsetlocal\r\nset "PYTHONPATH=%~dp0;%PYTHONPATH%"\r\npython -B -m anyhair %*\r\n',
            )
        else:
            archive.writestr(
                'anyhair.sh',
                '#!/usr/bin/env sh\nDIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"\n'
                'PYTHONPATH="$DIR${PYTHONPATH:+:$PYTHONPATH}" exec python3 -B -m anyhair "$@"\n',
            )


def package_cli_wheel(binary, tag, dest_dir, tbb=None):
    wheel_plat = WHEEL_TAGS[tag]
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
            'Summary: Command-line tools for AnyHair mesh-to-groom conversion\n'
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
        entry_points = b'[console_scripts]\nanyhair = anyhair.cli:main\n'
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
    verify.add_argument('--verify', metavar='LIBRARY', type=Path, help='verify the ABI 101 exports')
    verify.add_argument('--verify-cards', metavar='LIBRARY', type=Path, help='verify both native ABIs')
    parser.add_argument('--native-only', action='store_true', help='build and install the DLL without packaging')
    parser.add_argument('--with-cli', action='store_true', help='also build compiled standalone CLI zip and wheel packages')
    args = parser.parse_args()
    if args.verify:
        load_library(args.verify.resolve())
        return
    if args.verify_cards:
        load_cards_library(args.verify_cards.resolve())
        return
    tag = host_platform()
    dist = ROOT / 'dist'
    dist.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get('MTG_BUILD_SCRATCH', dist)) as scratch:
        work = Path(scratch)
        binary = work / library_filename()
        tbb = windows_tbb() if os.name == 'nt' else None
        build(work, binary, tbb)
        if tbb:
            shutil.copy2(tbb[2], work / tbb[2].name)
        # The verifier releases its DLL mapping on process exit (required on Windows).
        subprocess.run([sys.executable, __file__, '--verify-cards', binary], check=True)
        archive = work / f'any_hair-{VERSION}-{tag}.zip'
        cli_zip = None
        cli_wheel = None
        if not args.native_only:
            package(binary, tag, archive, tbb)
            if args.with_cli and CLI_PKG.is_dir():
                cli_zip = work / f'anyhair-cli-{VERSION}-{tag}.zip'
                package_cli_zip(binary, tag, cli_zip, tbb)
                cli_wheel = package_cli_wheel(binary, tag, work, tbb)
        (ADDON / 'bin').mkdir(exist_ok=True)
        if tbb:
            (work / tbb[2].name).replace(ADDON / 'bin' / tbb[2].name)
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
