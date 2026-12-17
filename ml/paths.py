"""Drive-compliant paths and the native C++ canonical coordinate contract."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def is_wsl() -> bool:
    return os.name != "nt" and "microsoft" in platform.release().lower()


def _path(windows: str, wsl: str) -> Path:
    return Path(wsl if is_wsl() else windows)


@dataclass(frozen=True)
class DatasetPaths:
    """All persistent data locations; none are inside this git repository."""

    usc_raw: Path = _path(
        r"D:\Library\3D-Assets\Hair-Datasets\usc-hairsalon",
        "/mnt/d/Library/3D-Assets/Hair-Datasets/usc-hairsalon",
    )
    vroid_raw: Path = _path(
        r"D:\Library\3D-Assets\Hair-Datasets\vroid-synth",
        "/mnt/d/Library/3D-Assets/Hair-Datasets/vroid-synth",
    )
    processed: Path = _path(
        r"D:\Library\3D-Assets\Hair-Datasets\processed-flow-v1",
        "/mnt/d/Library/3D-Assets/Hair-Datasets/processed-flow-v1",
    )
    output: Path = _path(r"D:\Output\AI\AnyHair-Flow", "/mnt/d/Output/AI/AnyHair-Flow")
    onnx: Path = _path(
        r"D:\Library\AI-Models\AnyHair-Flow",
        "/mnt/d/Library/AI-Models/AnyHair-Flow",
    )
    vrm_ctl: Path = _path(
        r"D:\Projects\AI-Skills\vroid-ctl\target\release\vrm-ctl.exe",
        "/mnt/d/Projects/AI-Skills/vroid-ctl/target/release/vrm-ctl.exe",
    )
    training_python: str = "/home/baitouwuya/venvs/anyhair-flow/bin/python"

    cleanroom_root: Path = _path(
        r"D:\Library\3D-Assets\Hair-Datasets\cleanroom-commercial",
        "/mnt/d/Library/3D-Assets/Hair-Datasets/cleanroom-commercial",
    )
    quarantine_nc: Path = cleanroom_root.parent / "_quarantine_nc"
    cleanroom_output: Path = output / "cleanroom-commercial"
    cleanroom_onnx: Path = onnx / "cleanroom-commercial"
    cleanroom_checkpoints: Path = Path.home() / "work" / "anyhair-flow" / "cleanroom"
    blender_executable: Path = _path(
        r"C:\Programs\Blender\blender-5.3.0-windows-x64\blender.exe",
        "/mnt/c/Programs/Blender/blender-5.3.0-windows-x64/blender.exe",
    )

    @property
    def cleanroom_processed(self) -> Path:
        return self.cleanroom_root / "processed-flow-cleanroom"

    @property
    def cleanroom_ledger(self) -> Path:
        return self.cleanroom_processed / "LICENSE_LEDGER.jsonl"

    def ensure(self) -> "DatasetPaths":
        for path in (self.usc_raw, self.vroid_raw, self.processed, self.output, self.onnx):
            path.mkdir(parents=True, exist_ok=True)
        return self


FRONT_AXES = {"POS_X", "POS_Y", "NEG_X", "NEG_Y", "+X", "+Y", "-X", "-Y"}


def canonical_direction(v: np.ndarray, front_axis: str = "POS_X") -> np.ndarray:
    """Apply CanonicalFrame::canonical_direction from native/src/groom_internal.hpp."""

    axis = str(front_axis).upper().replace(" ", "")
    if axis not in FRONT_AXES:
        raise ValueError(f"front_axis must be one of {sorted(FRONT_AXES)}, got {front_axis!r}")
    a = np.asarray(v)
    if axis in ("POS_Y", "+Y"):
        return np.stack((a[..., 1], -a[..., 0], a[..., 2]), axis=-1)
    if axis in ("NEG_X", "-X"):
        return np.stack((-a[..., 0], -a[..., 1], a[..., 2]), axis=-1)
    if axis in ("NEG_Y", "-Y"):
        return np.stack((-a[..., 1], a[..., 0], a[..., 2]), axis=-1)
    return a.copy()


def canonicalize_points(
    points: np.ndarray,
    origin_world: np.ndarray | None = None,
    world_units_per_canonical_unit: float = 1.0,
    front_axis: str = "POS_X",
) -> np.ndarray:
    """Canonicalize positions exactly as C++ (subtract origin, divide scale, rotate)."""

    p = np.asarray(points, dtype=np.float32)
    origin = np.zeros(3, dtype=np.float32) if origin_world is None else np.asarray(origin_world)
    if world_units_per_canonical_unit <= 0:
        raise ValueError("world_units_per_canonical_unit must be positive")
    return canonical_direction((p - origin) / float(world_units_per_canonical_unit), front_axis)


def canonicalize_directions(directions: np.ndarray, front_axis: str = "POS_X") -> np.ndarray:
    return canonical_direction(np.asarray(directions, dtype=np.float32), front_axis)


def gltf_yup_negz_to_native(points: np.ndarray) -> np.ndarray:
    """Convert glTF/VRM Y-up, -Z-forward into right-handed +X-forward, +Z-up."""

    p = np.asarray(points)
    # x_native=-z_gltf, y_native=-x_gltf, z_native=y_gltf; determinant +1.
    return np.stack((-p[..., 2], -p[..., 0], p[..., 1]), axis=-1).astype(np.float32)


def usc_yup_posz_to_native(points: np.ndarray) -> np.ndarray:
    """Convert USC-HairSalon Y-up, +Z-forward, +X-left into right-handed +X-forward, +Z-up."""

    p = np.asarray(points)
    # Verified on official USC-HairSalon head_model.obj (nose at +Z, crown at +Y):
    # x_native=+z_usc, y_native=+x_usc, z_native=+y_usc; determinant +1.
    return np.stack((p[..., 2], p[..., 0], p[..., 1]), axis=-1).astype(np.float32)


def cranial_normalize(
    points: np.ndarray,
    skull_center: np.ndarray,
    skull_radius: float,
    target_radius_m: float = 0.095,
    current_meters_per_canonical_unit: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Return points and groom scale using native's 95 mm fallback rule.

    Native keeps scene canonical coordinates, then changes only the groom meter
    scale when ``radius * meters_per_unit > .110``.
    """

    if skull_radius <= 0 or current_meters_per_canonical_unit <= 0:
        raise ValueError("skull_radius and current_meters_per_canonical_unit must be positive")
    effective = float(current_meters_per_canonical_unit)
    if skull_radius * effective > 0.110:
        effective = float(target_radius_m) / float(skull_radius)
    return np.asarray(points, dtype=np.float32), effective


def resolve_path(value: str | os.PathLike[str]) -> Path:
    return Path(value).expanduser()


PATHS = DatasetPaths()
