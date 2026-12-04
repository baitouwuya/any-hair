from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

CANOPY_COMPONENT = -2
AUTO_BUDGET_DEFAULT = True

PARTING_MODE_ITEMS = (
    ("AUTO", "Auto", "Measure the roof valley and choose a center, side, or whorl part"),
    ("CENTER", "Center", "Use a centered sagittal part"),
    ("LEFT_SIDE", "Left Side", "Use a part offset toward positive canonical Y"),
    ("RIGHT_SIDE", "Right Side", "Use a part offset toward negative canonical Y"),
    ("WHORL", "Whorl", "Use a radial crown whorl when no stable groove is measured"),
)
PARTING_MODE_VALUES = tuple(item[0] for item in PARTING_MODE_ITEMS)
PARTING_MODE_DEFAULT = PARTING_MODE_VALUES[0]

SMART_UV_MODE_ITEMS = (
    ("AUTO", "Auto", "Use clean source UV islands when available; fall back to geometric semantic blocks for confetti UVs"),
    ("ON", "On", "Prefer 3D region-adjacency coalescing when the source UV is usable"),
    ("OFF", "Off", "Skip source UV coalescing and use the geometric multi-branch fallback"),
)
SMART_UV_MODE_VALUES = tuple(item[0] for item in SMART_UV_MODE_ITEMS)
SMART_UV_MODE_DEFAULT = SMART_UV_MODE_VALUES[0]

# Keep the style contract in the core so Blender properties, headless tests, and
# strand synthesis cannot silently drift apart.
BUN_STYLE_ITEMS = (
    ("TWISTED_CHIGNON", "Twisted Chignon", "Broad folded ribbons interlock across the bun crown"),
    ("BRAIDED_BUN", "Braided Bun", "A volumetric three-bundle braid wraps the bun"),
    ("SMOOTH_COIL", "Smooth Coil", "A sleek bridged coil avoids a central pole vortex"),
    ("MESSY_LOOP", "Messy Loop", "Loose folded loops with separated halo tendrils"),
)
BUN_STYLE_VALUES = tuple(item[0] for item in BUN_STYLE_ITEMS)
BUN_STYLE_DEFAULT = BUN_STYLE_VALUES[0]

FLOW_PRECISION_ITEMS = (
    ("COARSE", "Coarse (24mm)", "Macro hair flow skeleton (~220 guides, 24mm spacing)"),
    ("STANDARD", "Standard (10mm)", "Balanced production flow guides (~750 guides, 10mm spacing)"),
    ("ULTRA_FINE", "Ultra-Fine (4.5mm)", "High-detail micro-wisp & cusp guides (~2,400 guides, 4.5mm spacing)"),
)
FLOW_PRECISION_VALUES = tuple(item[0] for item in FLOW_PRECISION_ITEMS)
FLOW_PRECISION_DEFAULT = "STANDARD"

BRAID_STYLE_OVERRIDE_ITEMS = (
    ("AUTO", "Auto", "Automatically classify braid style and strand count from 3D lobe geometry"),
    ("PANCAKED_3", "Pancaked 3-Strand", "Full-volume pancaked/tapered 3-strand braid"),
    ("CLASSIC_3", "Classic 3-Strand", "Standard balanced 3-strand braid"),
    ("ROPE_2", "2-Strand Rope", "Twisted 2-strand helical rope braid"),
    ("FISHTAIL_4", "4-Strand Fishtail", "Wide 4-strand chevron fishtail braid"),
    ("SCALP_UPDO", "Scalp / Updo Braid", "Compact scalp-hugging / updo braid"),
)
BRAID_STYLE_OVERRIDE_VALUES = tuple(item[0] for item in BRAID_STYLE_OVERRIDE_ITEMS)
BRAID_STYLE_OVERRIDE_DEFAULT = "AUTO"

# Legacy compatibility enum: ABI 101 runs the unified native C++ solver for all meshes
# regardless of triangle count; `GroomConfig.source_profile` is retained as a no-op field.
SOURCE_PROFILE_ITEMS = (
    ("AUTO", "Unified Native Solver (Default)", "Legacy compatibility field; ABI 101 runs the unified native C++ solver"),
    ("TRIPO_P2", "Legacy: Tripo P2", "Legacy no-op alias for the unified native C++ solver"),
    ("TRIPO_H35_HIGHPOLY", "Legacy: Tripo H3.5 High-Poly", "Legacy no-op alias for the unified native C++ solver"),
)
SOURCE_PROFILE_VALUES = tuple(item[0] for item in SOURCE_PROFILE_ITEMS)
SOURCE_PROFILE_DEFAULT = "AUTO"


@dataclass
class GroomConfig:
    """Configuration passed from Blender UI/operator properties to the procedural Groom core."""

    # Source & orientation
    front_axis: str = "AUTO"  # 'AUTO', 'POS_X', 'NEG_X', 'POS_Y', 'NEG_Y'
    parting_mode: str = PARTING_MODE_DEFAULT
    smart_uv_mode: str = SMART_UV_MODE_DEFAULT
    source_profile: str = SOURCE_PROFILE_DEFAULT
    flow_precision: str = FLOW_PRECISION_DEFAULT
    braid_style_override: str = BRAID_STYLE_OVERRIDE_DEFAULT
    hide_source_mesh: bool = True
    exclude_cavity_lining: bool = True
    separate_accessories: bool = True

    # Strand budget & geometry
    auto_budget: bool = AUTO_BUDGET_DEFAULT
    strand_count: int = 64000
    points_per_strand: int = 32
    seed: int = 519201

    max_macro_locks: int = 0
    thread_count: int = 0
    depth_step_mm: float = 2.5

    # Volumetric depth & shaping
    volume_loft: float = 1.0          # Multiplier on radial/local thickness band (0.3 .. 2.0)
    scalp_inset_ratio: float = 0.022  # Fraction of canonical head scale inset inside inner canopy
    head_clearance_mm: float = 1.5    # Extra clearance outside head_obj or fitted cranial/neck solid (in canonical-scaled mm)
    tip_feather_fraction: float = 0.245
    halo_layer_fraction: float = 0.10
    wander_strength: float = 1.0
    cranial_share: float = .21  # Parent quota reserved for the recessed cascade undercoat.
    bun_style: str = BUN_STYLE_DEFAULT  # Geometry-driven updo style; ignored when no bun is detected.

    # Fiber radius (auto-scaled to mesh head size when auto_scale_radius=True)
    auto_scale_radius: bool = True
    root_radius_mm: float = 0.108
    tip_radius_mm: float = 0.028

    # Initial Geometry Nodes finish modifier defaults
    gn_children: int = 3
    gn_density: float = 1.0
    gn_radius_scale: float = 1.0
    gn_clump_factor: float = 0.35
    gn_flyaway_strength: float = 0.25

    # Shader / Material parameters (linear RGB)
    shader_mode: str = "SOURCE_TEXTURE"  # Also SOURCE_TEXTURE, SAPPHIRE_BLUE, GOLDEN_CHAMPAGNE, CUSTOM_GRADIENT, MELANIN, KEEP.
    root_color: tuple[float, float, float] = (0.0033, 0.0024, 0.0027)
    mid_color: tuple[float, float, float] = (0.0145, 0.0068, 0.0068)
    tip_color: tuple[float, float, float] = (0.680, 0.295, 0.038)
    ombre_start: float = 0.56
    ombre_softness: float = 0.36
    color_variation: float = 0.38
    melanin: float = 0.78
    melanin_redness: float = 0.32
    roughness: float = 0.28
    radial_roughness: float = 0.34
    coat: float = 0.10

    # Naming & Collection
    collection_name: str = "Groom · 体积毛发"

    # Independent of the render strand budget and interpolation resolution.
    guide_count: int = 300
    points_per_guide: int = 32
    generate_guides: bool = True
    show_guides: bool = False


@dataclass(frozen=True)
class GuideData:
    """Static open polylines. Positions/diameters use the scalp's local units.

    ``root_triangle`` indexes UVScalp.faces; barycentrics use that face's
    vertex order. ``color`` is scene-linear RGB, not an XYZ vector channel.
    ``parent_index`` identifies the render strand that supplied the guide.
    """

    positions: np.ndarray       # (guides, knots, 3), root first
    root_uv: np.ndarray         # (guides, 2)
    group_id: np.ndarray        # (guides,), nonnegative int32, indexes group_names
    guide_id: np.ndarray        # (guides,), unique int32
    width: np.ndarray           # (guides, knots), diameter
    color: np.ndarray           # (guides, knots, 3)
    root_triangle: np.ndarray   # (guides,), int32
    root_barycentric: np.ndarray  # (guides, 3)
    parent_index: np.ndarray    # (guides,), int32
    group_names: tuple[str, ...]


@dataclass
class GroomResult:
    """Objects and diagnostic telemetry returned by generate_volumetric_groom."""

    groom_object_name: str
    scalp_object_name: str
    collection_name: str
    detected_front_axis: str
    curve_count: int
    points_per_curve: int
    source_ribbons: int
    cavity_folds_excluded: int
    accessory_components_separated: int = 0
    accessory_object_name: str = ""
    face_trimmed_strands: int = 0
    stats: dict[str, Any] = field(default_factory=dict)
