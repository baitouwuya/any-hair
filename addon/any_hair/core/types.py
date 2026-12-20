from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Preserve the public types API while keeping preset discovery independent of Blender.
from .presets import (
    AUTO_BUDGET_DEFAULT,
    GROOM_MODE_ITEMS,
    HAIR_STYLE_PRESET_ITEMS,
    HAIR_STYLE_PRESET_DEFAULTS,
    FACIAL_PRESET_ITEMS,
    SCRUFFY_DEFAULTS,
    FACIAL_UP_ITEMS,
    FACIAL_FORWARD_ITEMS,
    FACIAL_TOPOLOGY_ITEMS,
    PARTING_MODE_ITEMS,
    PARTING_MODE_VALUES,
    PARTING_MODE_DEFAULT,
    FLOW_PRECISION_ITEMS,
    FLOW_PRECISION_VALUES,
    FLOW_PRECISION_DEFAULT,
    GroomConfig,
)

GROOM_MODE_KEY = "any_hair_groom_mode"
FACIAL_BIND_CHART_KEY = "any_hair_facial_binding_chart"
FACIAL_BIND_VERTEX = "any_hair_facial_skin_vertex"
FACIAL_BIND_UV_PREFIX = "any_hair_facial_pin_uv_"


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
