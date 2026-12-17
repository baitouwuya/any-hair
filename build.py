"""Build, verify and package the host Blender extension. Run with Python 3.11+."""
import argparse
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

VERSION = '1.0.0'
ROOT = Path(__file__).resolve().parent
ADDON = ROOT / 'addon' / 'any_hair'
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
    'card_v2_common',
    'card_ribbon_locks',
    'card_anime_v2',
    'card_vroid_v3',
    'card_realistic_v2',
    'facial_hair',
    'c_api',
)
sys.path.insert(0, str(ADDON.parent))
from any_hair.core.native_bridge import library_filename, load_cards_library, load_cards_v2_library, load_library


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
                '-dynamiclib',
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    verify = parser.add_mutually_exclusive_group()
    verify.add_argument('--verify', metavar='LIBRARY', type=Path, help='verify the ABI 101 exports')
    verify.add_argument('--verify-cards', metavar='LIBRARY', type=Path, help='verify both native ABIs')
    parser.add_argument('--native-only', action='store_true', help='build and install the DLL without packaging')
    args = parser.parse_args()
    if args.verify:
        load_library(args.verify.resolve())
        return
    if args.verify_cards:
        load_cards_library(args.verify_cards.resolve())
        load_cards_v2_library(args.verify_cards.resolve())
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
        if not args.native_only:
            package(binary, tag, archive, tbb)
        (ADDON / 'bin').mkdir(exist_ok=True)
        if tbb:
            (work / tbb[2].name).replace(ADDON / 'bin' / tbb[2].name)
        installed = binary.replace(ADDON / 'bin' / binary.name)
        print(installed if args.native_only else archive.replace(dist / archive.name))


if __name__ == '__main__':
    main()
