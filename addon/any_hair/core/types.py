from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

AUTO_BUDGET_DEFAULT = True

GROOM_MODE_ITEMS = (
    ("HEAD_HAIR", "Head Hair", "Convert sculpted hair around the head"),
    ("FACIAL_HAIR", "Beard / Facial Hair", "Convert a sculpted beard, mustache, or sideburns"),
)
# Keep the RNA numbers stored in existing .blend files, independent of display order.
HAIR_STYLE_PRESET_ITEMS = (
    ("DEFAULT", "默认 / 风格化 · Stylized / Default", "Leave current settings unchanged"),
    ("REALISTIC_FINE", "写实细丝 · Realistic Fine", "Fine, realistic head hair"),
    ("TOUSLED", "沧桑凌乱 · Tousled / Weathered", "Tousled, weathered head hair"),
)
HAIR_STYLE_PRESET_DEFAULTS = {
    "REALISTIC_FINE": dict(root_radius_mm=.055, tip_radius_mm=.012, gn_children=3,
        gn_clump_factor=.28, gn_flyaway_strength=.36, roughness=.26, radial_roughness=.28,
        coat=.14, hair_tip_taper=.60, hair_frizz_wave=.12, hair_root_shadow=.58,
        hair_color_contrast=.56, hair_saturation=1.06, hair_lock_variation=.35),
    "TOUSLED": dict(root_radius_mm=.060, tip_radius_mm=.013, gn_children=3,
        gn_clump_factor=.24, gn_flyaway_strength=.48, roughness=.26, radial_roughness=.30,
        coat=.12, hair_tip_taper=.68, hair_frizz_wave=.38, hair_root_shadow=.68,
        hair_color_contrast=.68, hair_saturation=1.12, hair_lock_variation=.55),
}
FACIAL_PRESET_ITEMS = (
    ("STUBBLE", "Stubble", "Short, upright bristles", 0),
    ("SCRUFFY", "Heavy Stubble / Scruffy", "重胡茬 / 短杂须 · Coarse, irregular short beard", 4),
    ("SHORT_BEARD", "Short Beard", "Dense, short fibers following the facial sculpt", 1),
    ("FULL_BEARD", "Full Beard", "Longer layered fibers with a fuller silhouette", 2),
    ("LONG_BEARD", "Long Beard", "Long, layered beard locks", 3),
)
SCRUFFY_DEFAULTS = {
    "facial_clump_strength": .74, "facial_frizz_strength": .35,
    "facial_curl_strength": .35, "facial_edge_feather": .90,
}
FACIAL_UP_ITEMS = tuple((key, label, f"Use {label} as the facial up direction") for key, label in (
    ("POS_X", "+X"), ("NEG_X", "-X"), ("POS_Y", "+Y"), ("NEG_Y", "-Y"), ("POS_Z", "+Z"), ("NEG_Z", "-Z"),
))
FACIAL_FORWARD_ITEMS = (("AUTO", "Auto", "Estimate the outward direction from the facial sculpt"),) + tuple(
    (key, label, f"The face points toward {label}") for key, label, _ in FACIAL_UP_ITEMS
)
FACIAL_TOPOLOGY_ITEMS = (
    ("AUTO", "Auto", "Detect whether the sculpt is an open shell or a closed volume"),
    ("OPEN_SHELL", "Open Shell", "Fit an inset binding patch to a single-sided sculpt"),
    ("CLOSED_VOLUME", "Closed Volume", "Infer a rear attachment patch for a thick beard"),
)
GROOM_MODE_KEY = "any_hair_groom_mode"
FACIAL_BIND_CHART_KEY = "any_hair_facial_binding_chart"
FACIAL_BIND_VERTEX = "any_hair_facial_skin_vertex"
FACIAL_BIND_UV_PREFIX = "any_hair_facial_pin_uv_"


PARTING_MODE_ITEMS = (
    ("AUTO", "Auto", "Measure the roof valley and choose a center, side, or whorl part"),
    ("CENTER", "Center", "Use a centered sagittal part"),
    ("LEFT_SIDE", "Left Side", "Use a part offset toward positive canonical Y"),
    ("RIGHT_SIDE", "Right Side", "Use a part offset toward negative canonical Y"),
    ("WHORL", "Whorl", "Use a radial crown whorl when no stable groove is measured"),
)
PARTING_MODE_VALUES = tuple(item[0] for item in PARTING_MODE_ITEMS)
PARTING_MODE_DEFAULT = PARTING_MODE_VALUES[0]

FLOW_PRECISION_ITEMS = (
    ("COARSE", "Coarse (24mm)", "Macro hair flow skeleton (~220 guides, 24mm spacing)"),
    ("STANDARD", "Standard (10mm)", "Balanced production flow guides (~750 guides, 10mm spacing)"),
    ("ULTRA_FINE", "Ultra-Fine (4.5mm)", "High-detail micro-wisp & cusp guides (~2,400 guides, 4.5mm spacing)"),
)
FLOW_PRECISION_VALUES = tuple(item[0] for item in FLOW_PRECISION_ITEMS)
FLOW_PRECISION_DEFAULT = "STANDARD"


class _PresetDefault(float):
    """Numeric RNA default, distinguishable from an explicit override of the same value."""


@dataclass
class GroomConfig:
    """Configuration passed from Blender UI/operators to the native ABI-101 Groom pipeline."""

    # --- Forwarded to Native C++ Solver (MtgSolveConfig) ---
    front_axis: str = "AUTO"  # 'AUTO', 'POS_X', 'NEG_X', 'POS_Y', 'NEG_Y'
    parting_mode: str = PARTING_MODE_DEFAULT
    flow_precision: str = FLOW_PRECISION_DEFAULT

    auto_budget: bool = AUTO_BUDGET_DEFAULT
    strand_count: int = 64000
    points_per_strand: int = 32
    seed: int = 519201

    max_macro_locks: int = 0
    thread_count: int = 0
    depth_step_mm: float = 2.5

    volume_loft: float = 1.0          # Multiplier on radial/local thickness band (0.3 .. 2.0)
    scalp_inset_ratio: float = 0.022  # Fraction of canonical head scale inset inside inner canopy
    head_clearance_mm: float = 1.5    # Extra clearance outside head_obj or fitted cranial/neck solid (mm)
    root_radius_mm: float = 0.108
    tip_radius_mm: float = 0.028

    # --- Initial Geometry Nodes Finish Modifier Defaults ---
    gn_children: int = 3
    gn_density: float = 1.0
    gn_radius_scale: float = 1.0
    gn_clump_factor: float = 0.35
    gn_flyaway_strength: float = 0.25

    hair_style_preset: str = "DEFAULT"
    hair_tip_taper: float = .50
    hair_frizz_wave: float = 0.0
    hair_root_shadow: float = .50
    hair_color_contrast: float = .50
    hair_saturation: float = 1.0
    hair_lock_variation: float = .25

    # --- Hair Shader / Material Parameters (linear RGB; root_color also feeds native fallback) ---
    shader_mode: str = "SOURCE_TEXTURE"  # SOURCE_TEXTURE, SAPPHIRE_BLUE, GOLDEN_CHAMPAGNE, CUSTOM_GRADIENT, MELANIN, KEEP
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

    # --- Scene Organization Policy ---
    hide_source_mesh: bool = True
    collection_name: str = "Groom · 体积毛发"

    groom_mode: str = "HEAD_HAIR"
    facial_preset: str = "SHORT_BEARD"
    facial_forward_axis: str = "AUTO"
    facial_up_axis: str = "POS_Z"
    facial_auto_scale: bool = True
    facial_scale_mult: float = 1.0
    facial_length_scale: float = 1.0
    facial_density_scale: float = 1.0
    facial_width_scale: float = 1.0
    facial_launch_angle_deg: float = 0.0
    facial_clump_strength: float = _PresetDefault(0.52)
    facial_frizz_strength: float = _PresetDefault(0.28)
    facial_curl_strength: float = _PresetDefault(0.32)
    facial_edge_feather: float = _PresetDefault(0.80)
    facial_mouth_setback_mm: float = 0.0
    facial_topology_mode: str = "AUTO"
    facial_tip_taper: float = 0.50
    facial_stray_amount: float = 1.0
    facial_crevice_shadow: float = 0.55
    facial_color_contrast: float = 0.50
    facial_lock_variation: float = 0.65

    def __post_init__(self):
        if self.facial_preset == "SCRUFFY":
            for name, value in SCRUFFY_DEFAULTS.items():
                if isinstance(getattr(self, name), _PresetDefault):
                    setattr(self, name, value)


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
