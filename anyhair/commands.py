"""Command contracts, preset and schema discovery, and pipeline orchestration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

import numpy as np

from . import __version__, import_addon_core
from . import export_io as export
from .mesh_io import inspect_mesh, load_mesh, load_scalp_group
from .model import (FACIAL_ENUMS, FACIAL_FIELDS, CardsResult, CliError, ExitCode, GroomResult, MeshData, ScalpMeshData,
                    _facial_config, find_blender_executable, find_native_library, solve_cards_mesh, solve_groom_mesh)

Diagnostics = Callable[[MeshData, MeshData | None, dict[str, GroomResult | CardsResult]], tuple[dict, bytes | None]]

GROOM_FORMATS = {"ue-abc": ".abc", "xgen": ".abc", "scalp-obj": ".obj", "blend": ".blend"}
CARD_FORMATS = {"glb": ".glb", "gltf": ".gltf", "obj": ".obj", "blend": ".blend"}
COMMANDS = ("doctor", "presets", "schema", "inspect", "groom", "cards", "convert")
BACKENDS = ("auto", "standalone", "blender")
TARGETS = ("groom", "cards", "both")
CARD_STYLES = {1: ("ARCH", "VFOLD", "FLAT"), 2: ("ANIME", "REALISTIC")}
_PNG_PLANES = ("albedo", "normal", "data")
_BLENDER_INPUT_CODES = {"blender_backend_required", "compressed_gltf", "evaluated_gltf_required"}
_MAX_I32 = (1 << 31) - 1
_MAX_U32 = (1 << 32) - 1
_FLOAT32_MAX = float(np.finfo(np.float32).max)
_V1_TRIANGLES = (5000, 35000)  # ABI v1 limits in any_hair_cards_c_api.h.
_MAX_MACRO_LOCKS = 32768  # MTG_MAX_MACRO_LOCKS in mesh_to_groom_c_api.h.
_GROOM_ALIASES = {"points_per_curve": "points_per_strand"}
_SAMPLING_KEYS = {"strand_count", "points_per_strand", "auto_budget", "max_macro_locks"}
GROOM_MODES = ("head", "facial", "beard")
HAIR_STYLE_ALIASES = {"default": "DEFAULT", "realistic-fine": "REALISTIC_FINE", "realistic_fine": "REALISTIC_FINE",
                      "realistic": "REALISTIC_FINE", "fine": "REALISTIC_FINE", "tousled": "TOUSLED", "weathered": "TOUSLED"}
FACIAL_RANGES = {
    "facial_scale_mult": (.001, 1000), "facial_length_scale": (.05, 16),
    "facial_density_scale": (.01, 16), "facial_width_scale": (.05, 16),
    "facial_launch_angle": (0, 85), "facial_clump": (0, 1), "facial_frizz": (0, 1),
    "facial_tip_taper": (0, 1), "facial_stray_amount": (0, 1), "facial_crevice_shadow": (0, 1),
    "facial_color_contrast": (0, 1), "facial_lock_variation": (0, 1),
    "facial_curl": (0, 1), "facial_edge_feather": (0, 1), "facial_mouth_setback": (0, 25),
}
_GROOM_INPUT_KEYS = ("part", "base_part", "collider_part", "facial_base", "facial_collider")
GROOM_MODE_FLAGS = ("root_radius_mm", "tip_radius_mm", "gn_children", "gn_clump_factor", "gn_flyaway_strength",
                    "roughness", "radial_roughness", "coat", "hair_style_preset", "hair_tip_taper",
                    "hair_frizz_wave", "hair_root_shadow", "hair_color_contrast", "hair_saturation",
                    "hair_lock_variation", "groom_mode", "facial_auto_scale", *FACIAL_ENUMS, *FACIAL_RANGES, *_GROOM_INPUT_KEYS)
_GROOM_ONLY = {*_SAMPLING_KEYS, *GROOM_MODE_FLAGS}


def _usage(code, message, *, hint=None, details=None):
    return CliError(code, ExitCode.USAGE, message, hint=hint, details=details)


def _param_error(name, reason):
    return _usage("invalid_parameter", f"{name}: {reason}.", hint="Run anyhair schema <command> --json for parameter types and limits.",
                  details={"parameter": name})


def formats_by_backend():
    standalone = dict(input=["glb", "gltf", "obj", "ply"],
                      groom_output=[name for name in GROOM_FORMATS if name != "blend"],
                      cards_output=[name for name in CARD_FORMATS if name != "blend"])
    blender = dict(input=standalone["input"] + ["fbx", "blend"], groom_output=list(GROOM_FORMATS),
                   cards_output=list(CARD_FORMATS),
                   blender_writers={"groom": ["blend"], "cards": ["glb", "gltf", "blend"]},
                   compressed_gltf="Draco; other compression support depends on the installed importer")
    return {"standalone": standalone, "blender": blender,
            "auto": dict(blender, selection="Standalone by default; known Blender-only inputs and BLEND output select Blender.")}


def _name(value, choices, label):
    if not isinstance(value, str) or value not in choices:
        raise _param_error(label, f"expected one of {', '.join(map(str, choices))}")
    return value


def _registries():
    registry = import_addon_core("presets")
    groom = {name: dict(params=dict(values), addon_geometry_nodes_children=values["gn_children"])
             for name, values in registry.GROOM_PRESETS.items()}
    cards = {name: dict(params={"triangle_budget": budget}, listed_in_addon=True,
                        abi_versions=[1, 2] if name in registry.CARD_V1_PROFILES else [2])
             for name, budget in registry.CARD_PRESETS.items()}
    for name, profile in registry.CARD_V1_PROFILES.items():
        cards[name]["v1_profile"] = profile
    return groom, cards


def __getattr__(name):
    if name in {"GROOM_PRESETS", "CARD_PRESETS"}:
        return _registries()[int(name == "CARD_PRESETS")]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def cmd_presets(target="all"):
    target = _name(target, ("all", "groom", "cards", "head", "facial"), "target")
    groom, cards = _registries()
    registry = import_addon_core("presets")
    aliases = {field: cli for cli, field in FACIAL_FIELDS.items()}
    presets = {
        "groom": groom, "cards": cards,
        "head": {name: dict(params={"hair_style_preset": name, **values})
                 for name, values in registry.HEAD_PRESETS.items()},
        "facial": {name: dict(params={"groom_mode": "facial", "facial_preset": spec["cli"],
                                      **{aliases.get(k, k): v for k, v in spec["defaults"].items()}},
                             native_preset=spec["native"], scale_multipliers=spec["scales"])
                   for name, spec in registry.FACIAL_PRESETS.items()},
    }
    return {"target": target, "presets": presets if target == "all" else {target: presets[target]},
            "lookdev_scope": registry.LOOKDEV_SCOPE}


def _groom_properties(*, sampling=True):
    types = import_addon_core("presets")
    bridge = import_addon_core("native_bridge")
    defaults = types.DEFAULT_PARAMETERS
    props = {
        "front_axis": dict(type="string", enum=list(bridge.FRONTS)),
        "parting_mode": dict(type="string", enum=list(types.PARTING_MODE_VALUES)),
        "flow_precision": dict(type="string", enum=["AUTO", *types.FLOW_PRECISION_VALUES]),
        "seed": dict(type="integer", minimum=0, maximum=_MAX_U32),
        "thread_count": dict(type="integer", minimum=0, maximum=_MAX_U32),
        "volume_loft": dict(type="number", minimum=.3, maximum=2.),
        "scalp_inset_ratio": dict(type="number", minimum=0., exclusiveMaximum=1.),
        "root_color": dict(type="array", minItems=3, maxItems=3, items=dict(type="number", minimum=0., maximum=1.)),
        "hair_style_preset": dict(type="string", enum=list(types.HEAD_PRESETS)),
        "hair_tip_taper": dict(type="number", minimum=0., maximum=1.),
        "hair_frizz_wave": dict(type="number", minimum=0., maximum=1.),
        "hair_root_shadow": dict(type="number", minimum=0., maximum=1.),
        "hair_color_contrast": dict(type="number", minimum=0., maximum=1.),
        "hair_saturation": dict(type="number", minimum=.5, maximum=1.5),
        "hair_lock_variation": dict(type="number", minimum=0., maximum=1.),
        "gn_children": dict(type="integer", minimum=1, maximum=5),
        "gn_clump_factor": dict(type="number", minimum=0., maximum=1.5),
        "gn_flyaway_strength": dict(type="number", minimum=0., maximum=2.),
        "roughness": dict(type="number", minimum=.02, maximum=.80),
        "radial_roughness": dict(type="number", minimum=.02, maximum=.90),
        "coat": dict(type="number", minimum=0., maximum=1.),
    }
    for key in ("root_radius_mm", "tip_radius_mm", "depth_step_mm", "head_clearance_mm"):
        low = {"minimum" if key == "head_clearance_mm" else "exclusiveMinimum": 0.}
        props[key] = dict(type="number", maximum=_FLOAT32_MAX, **low)
    if sampling:
        props.update(auto_budget=dict(type="boolean"),
                     strand_count=dict(type="integer", minimum=0, maximum=_MAX_I32, description="Zero selects the native automatic budget."),
                     points_per_strand=dict(type="integer", minimum=0, maximum=_MAX_I32,
                                            not_values=[1, 2], description="Zero uses the native default, otherwise at least 3."),
                     max_macro_locks=dict(type="integer", minimum=0, maximum=_MAX_MACRO_LOCKS))
    for key, rule in props.items():
        rule["default"] = defaults[key]
        if key == "root_color":
            rule["default"] = list(rule["default"])
    return props


def _mode_properties(*, facial_preset=None):
    registry = import_addon_core("presets")
    # Resolve only defaults here. Explicit JSON/flag values win, even at the baseline.
    preset = registry.GroomConfig.facial_preset
    if facial_preset is not None:
        options = FACIAL_ENUMS["facial_preset"]
        preset = options[_name(facial_preset, options, "facial_preset")]
    defaults = registry.GroomConfig(facial_preset=preset)
    props = {"groom_mode": dict(type="string", enum=list(GROOM_MODES), default="head"),
             "facial_auto_scale": dict(type="boolean", default=defaults.facial_auto_scale)}
    for name, choices in FACIAL_ENUMS.items():
        value = getattr(defaults, FACIAL_FIELDS.get(name, name))
        props[name] = dict(type="string", enum=list(choices), default=next(k for k, v in choices.items() if v == value))
    for name, (low, high) in FACIAL_RANGES.items():
        props[name] = dict(type="number", minimum=low, maximum=high,
                           default=float(getattr(defaults, FACIAL_FIELDS.get(name, name))))
    for key in _GROOM_INPUT_KEYS:
        props[key] = dict(type="string", minLength=1)
    return props


def _facial_properties(*, facial_preset=None):
    shared = _groom_properties()
    rules = {key: rule for key, rule in shared.items() if key in _SAMPLING_KEYS or key in ("seed", "thread_count")}
    rules.update(_mode_properties(facial_preset=facial_preset))
    rules["strand_count"].update(maximum=500000, default=0)
    rules["thread_count"]["maximum"] = 256
    rules["points_per_strand"] = dict(type="integer", minimum=4, maximum=64, default=0, zero_is_default=True,
                                      description="Zero selects the preset, otherwise 4 to 64.")
    return rules


def _card_properties(abi):
    bridge = import_addon_core("native_bridge")
    factory = bridge.make_card_v2_config if abi == 2 else bridge.make_card_config
    props = {name: dict(type="integer", minimum=0, maximum=_MAX_U32, default=arg.default)
             for name, arg in inspect.signature(factory).parameters.items() if name != "scalp"}
    lo, hi = (bridge.AH_CARDS_V2_MIN_TRIANGLES, bridge.AH_CARDS_V2_MAX_TRIANGLES) if abi == 2 else _V1_TRIANGLES
    props["triangle_budget"].update(minimum=lo, maximum=hi, zero_is_default=True)
    for key in ("atlas_width", "atlas_height"):
        props[key].update(enum=[0, 256, 512, 1024, 2048, 4096])
    if abi == 2:
        props["style_mode"].update(enum=[0, bridge.AH_CARD_STYLE_ANIME_VROID_TUBE, bridge.AH_CARD_STYLE_REALISTIC_MH_STRIP])
        props["material_mode"].update(enum=[0, bridge.AH_CARD_MATERIAL_OPAQUE_GRADIENT, bridge.AH_CARD_MATERIAL_ALPHA_ATLAS])
        props["flags"].update(enum=[0, bridge.AH_CARD_V2_SKIP_ATLAS])
        props["atlas_plane_mask"].update(maximum=bridge.AH_CARD_V2_BAKE_ALL)
        props["tile_count"].update(maximum=bridge.AH_CARDS_V2_MAX_TILES)
    else:
        profiles = (0, bridge.AH_CARD_ARCH, bridge.AH_CARD_VFOLD, bridge.AH_CARD_FLAT)
        skip, cap = bridge.AH_CARD_SKIP_BUILTIN_ATLAS, bridge.AH_CARD_INCLUDE_UNDERCOAT_CAP
        props["flags"].update(enum=sorted(profile | a | b for profile in profiles for a in (0, skip) for b in (0, cap)))
    return props


def _as_parameters(params, *, allow_none=True):
    if params is None and allow_none:
        return {}
    if not isinstance(params, Mapping) or not all(isinstance(key, str) for key in params):
        raise _param_error("params", "expected a JSON object with string keys")
    return dict(params)


def _canonical_keys(params, aliases):
    normalized = {}
    for name, value in params.items():
        key = aliases.get(name, name)
        if key in normalized:
            raise _param_error(key, "supplied both a parameter and its alias")
        normalized[key] = value
    return normalized


def _check_value(key, value, rule):
    kind = rule["type"]
    if kind == "array":
        if not isinstance(value, (list, tuple)) or len(value) != rule["minItems"]:
            raise _param_error(key, f"expected an array of {rule['minItems']} values")
        return [_check_value(f"{key}[{i}]", v, rule["items"]) for i, v in enumerate(value)]
    if (kind == "boolean" and type(value) is not bool or kind == "string" and type(value) is not str
            or kind == "integer" and type(value) is not int or kind == "number" and type(value) not in (int, float)):
        raise _param_error(key, f"expected {kind}")
    if kind == "number":
        try:
            value = float(value)
            if not math.isfinite(value):
                raise ValueError
        except (ValueError, OverflowError) as exc:
            raise _param_error(key, "expected a finite number") from exc
    if "enum" in rule and value not in rule["enum"]:
        raise _param_error(key, f"expected one of {rule['enum']}")
    if kind == "string" and rule.get("minLength") and not value.strip():
        raise _param_error(key, "expected a non-empty string")
    if value in rule.get("not_values", ()):
        raise _param_error(key, rule["description"].rstrip("."))
    if value == 0 and rule.get("zero_is_default"):
        return value
    for op, violates in (("minimum", lambda a, b: a < b), ("maximum", lambda a, b: a > b),
                         ("exclusiveMinimum", lambda a, b: a <= b), ("exclusiveMaximum", lambda a, b: a >= b)):
        if op in rule and violates(value, rule[op]):
            raise _param_error(key, f"{op} is {rule[op]}")
    return value


def _validated(params, properties, *, apply_defaults=True):
    unknown = params.keys() - properties.keys()
    if unknown:
        raise _usage("unknown_parameters", f"Unknown parameter(s): {', '.join(sorted(unknown))}.",
                     hint="Run anyhair schema <command> --json for accepted parameter keys.", details={"keys": sorted(unknown)})
    keys = properties if apply_defaults else params
    return {key: _check_value(key, params.get(key, properties[key].get("default")), properties[key])
            for key in keys if key in params or "default" in properties[key]}


_CLASSIC_LIMITS = {
    "xgen_max_curves": dict(type="integer", minimum=0, default=320,
                            description="Classic guide budget. Zero keeps all guides."),
    "xgen_guide_cv_count": dict(type="integer", minimum=0, default=24, not_values=(1, 2, 3),
                                description="Classic cubic CV limit must be zero (lossless) or at least four."),
}


def _parameter_patch(target, params, edits, cards_abi):
    """Check supplied JSON values before CLI flags replace them, then merge the flags."""
    params = _canonical_keys(_as_parameters(params, allow_none=False), _GROOM_ALIASES)
    if edits and params:
        if target == "cards":
            properties = {**_groom_properties(sampling=cards_abi == 1), **_card_properties(cards_abi)}
        elif edits.get("groom_mode", params.get("groom_mode")) in ("facial", "beard"):
            properties = _facial_properties()
        else:
            properties = {**_groom_properties(), **_mode_properties()}
        if target == "groom":
            properties.update(_CLASSIC_LIMITS)
        _validated(params, properties, apply_defaults=False)
    return {**params, **edits}


def _preset(table, name, label):
    if not isinstance(name, str) or name.upper() not in table:
        raise _usage("unknown_preset", f"Unknown {label} preset {name!r}.",
                     hint=f"Run anyhair presets {label} --json.", details={"valid_presets": list(table)})
    return table[name.upper()]


def _groom_config(params, preset=None, *, sampling=True):
    properties = _groom_properties(sampling=sampling)
    values = _canonical_keys(_as_parameters(params), _GROOM_ALIASES)
    if "strand_count" in values:
        values.setdefault("auto_budget", False)
    if preset is not None:
        values = {**_preset(_registries()[0], preset, "groom")["params"], **values}
    config = _validated(values, properties)
    if config["tip_radius_mm"] > config["root_radius_mm"]:
        raise _param_error("tip_radius_mm", "must not exceed root_radius_mm")
    for key in ("tip_radius_mm", "root_radius_mm", "depth_step_mm"):
        if np.float32(config[key]) <= 0:
            raise _param_error(key, "must remain positive as a native float32")
    if np.float32(config["scalp_inset_ratio"]) >= 1:
        raise _param_error("scalp_inset_ratio", "must remain less than 1 as a native float32")
    if sampling:
        points = config["points_per_strand"] or properties["points_per_strand"]["default"]
        count = 0 if config["auto_budget"] else config["strand_count"]
        if (max(count, 1) + 1) * points > _MAX_I32:
            raise _param_error("strand_count", "the curve and CV budgets exceed the signed point domain")
    return config


def _groom_target_config(params, preset):
    values = _canonical_keys(_as_parameters(params), _GROOM_ALIASES)
    mode = _name(values.pop("groom_mode", "head"), GROOM_MODES, "groom_mode")
    if mode == "head":
        if any(k.startswith("facial_") for k in values):
            raise _param_error("groom_mode", "facial options require --groom-mode facial or beard")
        style = values.get("hair_style_preset", "DEFAULT")
        style_key = HAIR_STYLE_ALIASES.get(str(style).lower())
        if style_key is None:
            raise _param_error("hair_style_preset", f"unknown head-hair style {style!r}")
        values["hair_style_preset"] = style_key
        if style_key != "DEFAULT":
            values = {**import_addon_core("presets").HEAD_PRESETS[style_key], **values}
        inputs = {key: values.pop(key) for key in _GROOM_INPUT_KEYS if key in values}
        if inputs:
            inputs = _validated(inputs, _mode_properties(), apply_defaults=False)
        return {"groom_mode": mode, **_groom_config(values, preset), **inputs}
    if preset is not None:
        raise _param_error("preset", "use --facial-preset instead of a head hair preset")
    if "strand_count" in values or "points_per_strand" in values:
        values.setdefault("auto_budget", False)
    rules = _facial_properties(facial_preset=values.get("facial_preset"))
    return _validated({**values, "groom_mode": "facial"}, rules)


def _cards_config(params, style, preset, abi):
    if type(abi) is not int or abi not in CARD_STYLES:
        raise _param_error("cards_abi", "expected integer 1 or 2")
    bridge = import_addon_core("native_bridge")
    properties = _card_properties(abi)
    values = _canonical_keys(_as_parameters(params), _GROOM_ALIASES)
    shared_keys = _groom_properties(sampling=abi == 1).keys() - properties.keys()
    shared = {key: values.pop(key) for key in values.keys() & shared_keys}
    selected = _preset(_registries()[1], preset, "cards") if preset is not None else None
    if selected is not None and abi not in selected["abi_versions"]:
        raise _param_error("preset", f"{preset!r} requires cards ABI v2")
    defaults = {} if selected is None else dict(selected["params"])
    if style is not None:
        style = _name(style.upper() if isinstance(style, str) else style, CARD_STYLES[abi], "style")
    if abi == 1:
        profile = style or (selected["v1_profile"] if selected is not None else None)
        if profile is not None:
            mask = bridge.AH_CARD_ARCH | bridge.AH_CARD_VFOLD | bridge.AH_CARD_FLAT
            flags = _check_value("flags", values.get("flags", properties["flags"]["default"]), properties["flags"])
            profile_bit = getattr(bridge, f"AH_CARD_{profile}")
            if style is not None and flags & mask not in (0, profile_bit) and "flags" in values:
                raise _param_error("flags", "profile flags conflict with --style")
            if style is not None or "flags" not in values:
                values["flags"] = (flags & ~mask) | profile_bit
    elif style is not None:
        mode = bridge.AH_CARD_STYLE_ANIME_VROID_TUBE if style == "ANIME" else bridge.AH_CARD_STYLE_REALISTIC_MH_STRIP
        if "style_mode" in values and values["style_mode"] != mode:
            raise _param_error("style_mode", "conflicts with --style")
        values.setdefault("style_mode", mode)
    return _validated({**defaults, **values}, properties), _groom_config(shared, sampling=abi == 1)


def _config_schema(properties):
    result = {}
    scopes = import_addon_core("presets").LOOKDEV_SCOPE
    for key, spec in properties.items():
        rule = dict(spec)
        field = FACIAL_FIELDS.get(key, _GROOM_ALIASES.get(key, key))
        if field in scopes:
            rule["lookdev_scope"] = list(scopes[field])
        excluded = rule.pop("not_values", None)
        if excluded:
            rule["not"] = {"enum": excluded}
        if rule.pop("zero_is_default", False):
            bounds = {name: rule.pop(name) for name in ("minimum", "maximum")}
            rule["anyOf"] = [{"const": 0}, bounds]
        result[key] = rule
    return {"type": "object", "additionalProperties": False, "properties": result}


def get_schema(command="all"):
    command = _name(command, ("all", *COMMANDS), "command")
    # Inspect the parser that will actually process these flags.
    from .cli import parser_options

    names = COMMANDS if command == "all" else (command,)
    tables = parser_options()
    selected = {name: tables[name] for name in names}
    if {"groom", "convert"} & selected.keys():
        mode_rules = _mode_properties()
        rules = {**_groom_properties(), **mode_rules, **_CLASSIC_LIMITS}
        rules["points_per_curve"] = {**rules["points_per_strand"], "description": "Alias of points_per_strand."}
        groom = _config_schema(rules)
        facial = {**_facial_properties(), **_CLASSIC_LIMITS}
        facial["points_per_curve"] = facial["points_per_strand"]
        facial["groom_mode"] = {"type": "string", "enum": ["facial", "beard"]}
        groom["allOf"] = [
            {"not": {"required": ["points_per_curve", "points_per_strand"]}},
            {"if": {"required": ["groom_mode"], "properties": {"groom_mode": facial["groom_mode"]}},
             "then": _config_schema(facial), "else": {"properties": {k: False for k in rules if k.startswith("facial_")}}},
        ]
        for name in ("groom", "convert"):
            if name in selected:
                for option in selected[name]["options"]:
                    rule = mode_rules.get(option["name"], {})
                    if "default" in rule:
                        option["default"] = rule["default"]
        groom["x-invariants"] = ["tip_radius_mm <= root_radius_mm", "The curve/CV budget must fit int32.",
                                 "Facial forward and up must use different axes."]
        if "groom" in selected:
            selected["groom"]["params_schema"] = groom
    if {"cards", "convert"} & selected.keys():
        card_schemas = {}
        for abi in CARD_STYLES:
            rules = {**_groom_properties(sampling=abi == 1), **_card_properties(abi)}
            if abi == 1:
                rules["points_per_curve"] = {**rules["points_per_strand"], "description": "Alias of points_per_strand."}
            card_schemas[str(abi)] = _config_schema(rules)
            if abi == 1:
                card_schemas[str(abi)]["allOf"] = [{"not": {"required": ["points_per_curve", "points_per_strand"]}}]
        if "cards" in selected:
            selected["cards"].update(params_schema_by_abi=card_schemas, styles_by_abi=CARD_STYLES)
    if "convert" in selected:
        selected["convert"].update(params_schema_by_abi={abi: {
            "type": "object", "additionalProperties": False, "properties": {"groom": groom, "cards": schema}}
            for abi, schema in card_schemas.items()}, styles_by_abi=CARD_STYLES,
            params_note="Use groom/cards namespaces with --target both. A single target also accepts flat keys.")
    return dict(schema_version="anyhair.cli.v1", version=__version__, scope=command, commands=selected,
                lookdev_scope=import_addon_core("presets").LOOKDEV_SCOPE,
                formats=formats_by_backend(), exit_codes={code.name: int(code) for code in ExitCode})


def cmd_schema(command="all"):
    return get_schema(command)


def _probe_error(exc):
    if isinstance(exc, CliError):
        return exc.to_dict()
    return dict(type=type(exc).__name__, message=str(exc), errno=getattr(exc, "errno", None),
                winerror=getattr(exc, "winerror", None))


def cmd_doctor(native_lib=None, blender=None):
    native = dict(path=None, available=False, layout={}, abi={})
    bridge = None
    path = None
    try:
        path = find_native_library(native_lib)
        native["path"] = str(path)
    except (CliError, OSError) as exc:
        native["error"] = _probe_error(exc)
    try:
        bridge = import_addon_core("native_bridge")
    except (CliError, OSError, ImportError, RuntimeError) as exc:
        native["layout_error"] = _probe_error(exc)
    if bridge is not None:
        checks = (
            ("groom", bridge.verify_layout, lambda p: bridge.load_library(p, require_desktop_exports=True), "mtg_abi_version"),
            ("cards_v1", bridge.verify_card_layout, bridge.load_cards_library, "ah_cards_abi_version"),
            ("cards_v2", bridge.verify_card_v2_layout, bridge.load_cards_v2_library, "ah_cards_abi_version_v2"),
        )
        for name, verify, load, abi_function in checks:
            try:
                native["layout"][name] = {"ok": True, "version": verify()}
            except (OSError, ValueError, RuntimeError) as exc:
                native["layout"][name] = {"ok": False, "error": _probe_error(exc)}
            abi = {"ok": False}
            if path is not None and native["layout"][name]["ok"]:
                try:
                    lib = load(path)
                    abi = {"ok": True, "version": getattr(lib, abi_function)()}
                    if name == "groom":
                        native["available"] = True
                except (OSError, ValueError, RuntimeError, AttributeError) as exc:
                    abi["error"] = _probe_error(exc)
                    print(exc, file=sys.stderr)
            native["abi"][name] = abi
    blender_status = dict(path=None, available=False, version=None)
    try:
        executable = find_blender_executable(blender)
        if executable is not None:
            blender_status["path"] = str(executable)
            probe = subprocess.run([str(executable), "--version"], capture_output=True, check=False, timeout=10)
            blender_status["available"] = probe.returncode == 0
            if probe.returncode == 0:
                line = next((line for line in probe.stdout.decode("utf-8", "replace").splitlines() if line), None)
                blender_status["version"] = line.removeprefix("Blender ") if line else None
            else:
                blender_status["error"] = {"returncode": probe.returncode, "message": probe.stderr.decode("utf-8", "replace")[-2000:]}
        else:
            blender_status["error"] = {"code": "blender_not_found"}
    except (OSError, subprocess.TimeoutExpired) as exc:
        blender_status["error"] = _probe_error(exc)
    try:
        pillow = importlib.metadata.version("Pillow")
    except importlib.metadata.PackageNotFoundError:
        pillow = None
    return dict(anyhair=__version__, python=sys.version.split()[0], numpy=np.__version__, pillow=pillow,
                native=native, blender=blender_status, formats=formats_by_backend())


def _load_one(path, up_axis, scale, backend, blender, part=None):
    options = dict(up_axis=up_axis, meters_per_unit=scale, part=part)
    if backend != "auto":
        return load_mesh(path, **options, backend=backend, blender=blender), backend
    try:
        return load_mesh(path, **options, backend="standalone"), "standalone"
    except CliError as exc:
        if exc.code not in _BLENDER_INPUT_CODES:
            raise
        mesh = load_mesh(path, **options, backend="blender", blender=blender)
        mesh.warnings.append(f"blender_input: {exc.message}")
        return mesh, "blender"


def _load_inputs(input_path, head_path, up_axis, scale, backend, blender, part=None, collider_part=None,
                 collision_role="head"):
    _name(backend, BACKENDS, "backend")
    mesh, used = _load_one(input_path, up_axis, scale, backend, blender, part)
    report = {"input": inspect_mesh(mesh), "input_backend": used}
    if part is not None:
        report["input"]["part"] = part
    head = None
    if head_path is not None:
        head, head_backend = _load_one(head_path, up_axis, scale, backend, blender, collider_part)
        report[collision_role] = inspect_mesh(head)
        report[collision_role + "_backend"] = head_backend
        if collider_part is not None:
            report[collision_role]["part"] = collider_part
    return mesh, head, report


def cmd_inspect(input_path, head_path=None, up_axis="auto", scale=1.0, backend="auto", blender=None, part=None):
    _, _, report = _load_inputs(input_path, head_path, up_axis, scale, backend, blender, part)
    return report


@dataclass(frozen=True)
class _Output:
    target: str
    format: str
    path: Path
    backend: str

    def paths(self, atlas_pngs, motion_rig):
        if self.format == "xgen":
            return export.xgen_paths(self.path.parent, self.path.stem)
        paths = [self.path]
        if self.target == "cards":
            if self.format == "gltf":
                paths.append(self.path.with_suffix(".bin"))
            if self.format == "obj":
                paths.append(self.path.with_suffix(".mtl"))
            if self.format in {"obj", "gltf"} or atlas_pngs:
                planes = _PNG_PLANES if self.format == "obj" or atlas_pngs else _PNG_PLANES[:2]
                paths.extend(export.atlas_path(self.path, plane) for plane in planes)
            if motion_rig:
                paths.append(export.motion_path(self.path))
        return tuple(paths)

    def to_dict(self, atlas_pngs, motion_rig):
        paths = self.paths(atlas_pngs, motion_rig)
        return dict(target=self.target, format=self.format, path=str(self.path), backend=self.backend,
                    companions=[str(path) for path in paths[1:] if path.suffix != ".png"],
                    atlas_paths_when_available=[str(path) for path in paths[1:] if path.suffix == ".png"])


def _formats(values, allowed):
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    try:
        result = [part.strip().lower() for value in values for part in value.split(",")]
    except (TypeError, AttributeError) as exc:
        raise _param_error("format", "expected one or more format names") from exc
    if not result or len(set(result)) != len(result) or any(name not in allowed for name in result):
        raise _param_error("format", f"choose distinct formats from {', '.join(allowed)}")
    return result


def _output_plan(target, input_path, output_path, formats, backend, *, directory=False):
    _name(backend, BACKENDS, "backend")
    allowed = GROOM_FORMATS if target == "groom" else CARD_FORMATS
    suffixes = {suffix: name for name, suffix in allowed.items() if name != "xgen"}
    output = Path(output_path).expanduser().absolute()
    picked = _formats(formats, allowed)
    if picked is None:
        if not directory and not output.is_dir() and output.suffix:
            inferred = suffixes.get(output.suffix.lower())
            if inferred is None:
                raise _param_error("output", f"could not infer a format for {output.suffix!r}")
            picked = [inferred]
        else:
            picked = ["ue-abc" if target == "groom" else "glb"]
    directory = directory or len(picked) > 1 or "xgen" in picked or output.is_dir() or not output.suffix
    if directory and (output.is_file() or (not output.is_dir() and output.suffix.lower() in suffixes)):
        raise _param_error("output", "expected a directory for this format selection")
    stem = Path(input_path).stem
    labels = {"ue-abc": "groom", "scalp-obj": "scalp", "xgen": "xgen", "blend": target}
    outputs = []
    for name in picked:
        ext = allowed[name]
        if not directory and output.suffix.lower() != ext:
            raise _param_error("output", f"{name} requires a {ext} output filename")
        label = labels.get(name, "cards")
        if target == "cards" and len(picked) > 1 and name != "blend":
            label += "_" + name
        path = (output / f"{stem}_{label}{ext}") if directory else output
        use_blender = name == "blend" or (backend == "blender" and name in {"glb", "gltf"})
        if use_blender and backend == "standalone":
            raise CliError("blender_backend_required", ExitCode.BACKEND_UNAVAILABLE, f"{name} export requires Blender.",
                           hint="Use --backend auto or --backend blender.")
        outputs.append(_Output(target, name, path, "blender" if use_blender else "standalone"))
    return outputs


def _key(path):
    """Identify an existing inode, or an unwritten path relative to its nearest existing ancestor."""
    ancestor = Path(path).resolve()
    suffix = []
    while True:
        try:
            info = ancestor.stat()
            break
        except (FileNotFoundError, NotADirectoryError):
            if ancestor == ancestor.parent:
                raise
            suffix.append(ancestor.name)
            ancestor = ancestor.parent
    if suffix and sys.platform == "darwin":
        # Darwin <sys/unistd.h>: _PC_CASE_SENSITIVE = 11 (unnamed in Python's pathconf_names).
        if os.pathconf(ancestor, 11) == 0:
            suffix = [unicodedata.normalize("NFD", part.casefold()) for part in suffix]
    else:
        suffix = [os.path.normcase(part) for part in suffix]
    return info.st_dev, info.st_ino, tuple(reversed(suffix))


def _verify_destinations(outputs, atlas_pngs, motion_rig, manifest, inputs):
    paths = [path for output in outputs for path in output.paths(atlas_pngs, motion_rig)]
    if manifest is not None:
        paths.append(manifest)
    source_keys = {_key(path) for path in inputs if path is not None}
    seen = set()
    for path in paths:
        key = _key(path)
        if key in source_keys or key in seen:
            raise _usage("output_path_conflict", f"Output path overlaps an input or another artifact: {path}",
                         hint="Choose a distinct output or manifest path.")
        seen.add(key)
        if path.is_dir() or any(parent.is_file() for parent in path.parents):
            raise CliError("invalid_output_path", ExitCode.EXPORT, f"Output path is blocked by an existing filesystem entry: {path}",
                           hint="Choose a writable folder and file name.")


def _unapplied_fields(config, requested, preset):
    registry = import_addon_core("presets")
    fields = set(requested or ())
    if preset:
        fields.update(registry.GROOM_PRESETS[preset.upper()])
    if "hair_style_preset" in config:
        fields.update(registry.HEAD_PRESETS[config["hair_style_preset"]])
    return sorted(key for key in fields if key in config and key in registry.LOOKDEV_SCOPE
                  and "cli_export" not in registry.LOOKDEV_SCOPE[key])


def _asset_metrics(result, target):
    detail = dict(stats=result.stats, frame=result.frame, warnings=list(result.warnings), timings=result.timings)
    if target == "groom":
        if result.stats.get("solver_mode") == "facial":
            detail.update(detected_front_axis=result.frame["forward_axis_name"],
                          detected_up_axis=result.frame["up_axis_name"])
        return dict(detail, curve_count=result.curve_count, point_count=result.point_count,
                    scalp_vertex_count=len(result.scalp["positions_xyz"]),
                    scalp_triangle_count=len(result.scalp["triangle_indices"]))
    return dict(detail, vertex_count=len(result.vertices), triangle_count=len(result.indices),
                card_count=len(result.card_ranges), quad_count=0 if result.quads is None else len(result.quads),
                atlas_planes=[dict(semantic=key, width=plane["width"], height=plane["height"])
                              for key, plane in sorted(result.atlas_planes.items())])


def _write_output(output, result, blender, card_options, xgen_options):
    name, path = output.format, output.path
    if name == "blend":
        options = card_options if output.target == "cards" else {}
        return export.export_blend_via_blender(result, path, blender=blender, **options)
    if output.target == "groom":
        if name == "xgen":
            return export.export_xgen_bundle(result, path.parent, stem=path.stem, **(xgen_options or {}))
        function = export.export_ue_groom_abc if name == "ue-abc" else export.export_scalp_obj
        return [function(result, path)]
    if name == "obj":
        return export.export_cards_obj(result, path, export_atlas_pngs=True,
                                       export_motion_rig=card_options["export_motion_rig"])
    if output.backend == "blender":
        return export.export_cards_gltf_via_blender(result, path, blender=blender, **card_options)
    return export.export_cards_glb(result, path, **card_options)


def _artifacts(output, files):
    for i, (source, path) in enumerate(files):
        ext = path.suffix.lower()[1:]
        if i == 0:
            kind = "scalp" if output.format == "scalp-obj" else output.target
            format = output.format
        else:
            kind = {"png": "atlas", "py": "maya-loader", "obj": "scalp", "mtl": "material",
                    "bin": "buffer", "json": "motion-rig"}[ext]
            format = ext
        yield {**export.build_artifact_entry(source, kind, format), "path": str(path)}


def _pipeline(input_path, head_path, *, outputs, parameters, cards_abi, backend, up_axis, scale, native_lib, blender,
              dry_run, manifest_path, card_options, requested, groom_preset=None, scalp_path=None,
              scalp_mask=None, scalp_vertex_group=None, scalp_flip_normals=False, part=None,
              diagnostics: Diagnostics | None = None, xgen_options=None):
    if xgen_options and not any(output.format == "xgen" for output in outputs):
        raise _param_error("xgen", "XGen export options require the xgen output format")
    groom = parameters.get("groom", {})
    facial = groom.get("groom_mode") == "facial"
    part = groom.get("part", part)
    base_part, collider_part = groom.get("base_part"), groom.get("collider_part")
    if type(scalp_flip_normals) is not bool:
        raise _param_error("scalp_flip_normals", "expected a boolean")
    if scalp_vertex_group is not None:
        if backend == "standalone" or scalp_mask is not None:
            raise _param_error("scalp_vertex_group", "requires Blender and cannot be combined with --scalp-mask")
        if scalp_path is None:
            if head_path is None:
                raise _param_error("scalp_vertex_group", "supply --scalp or --head")
            scalp_path = head_path
    cards_scalp = "cards" in parameters and scalp_path is not None
    if cards_scalp and cards_abi != 2:
        raise _param_error("scalp", "explicit scalp binding requires Cards ABI v2")
    if (scalp_mask is not None or scalp_flip_normals) and scalp_path is None:
        raise _param_error("scalp", "--scalp-mask and --scalp-flip-normals require --scalp")
    if scalp_path is not None and "facial_base" in groom:
        raise _param_error("facial_base", "choose either --scalp or --facial-base")
    if head_path is not None and "facial_collider" in groom:
        raise _param_error("facial_collider", "choose either --head or --facial-collider")
    scalp_path = groom.get("facial_base", scalp_path) or (input_path if base_part else None)
    head_path = groom.get("facial_collider", head_path) or (input_path if collider_part else None)
    solve_options = {k: v for k, v in groom.items() if k not in _GROOM_INPUT_KEYS}
    manifest = Path(manifest_path).expanduser().absolute() if manifest_path is not None else None
    atlas_pngs, motion_rig = card_options["export_atlas_pngs"], card_options["export_motion_rig"]
    if scalp_mask is not None:
        scalp_mask = Path(scalp_mask).expanduser().absolute()
    _verify_destinations(outputs, atlas_pngs, motion_rig, manifest, (input_path, head_path, scalp_path, scalp_mask))
    if scalp_vertex_group is not None or any(output.backend == "blender" for output in outputs):
        blender = export.require_blender(blender)
    collision_role = "facial_collider" if facial else "head"
    mesh, head, report = _load_inputs(input_path, head_path, up_axis, scale, backend, blender,
                                      part, collider_part, collision_role)
    if facial:
        if dry_run:
            _facial_config(solve_options, mesh.meters_per_unit)
        collider = report.get(collision_role)
        if collider and (collider["non_finite_vertex_count"] or not collider["connected_component_count"]):
            raise CliError("invalid_facial_collider", ExitCode.INPUT, "The collider needs a finite, non-degenerate surface.")
    if head is not None and head.meters_per_unit != mesh.meters_per_unit:
        raise CliError("auxiliary_unit_mismatch", ExitCode.INPUT, "Hair and head meshes use different meters per unit.",
                       hint="Normalize both meshes to the same units or set --scale explicitly.")
    if report["input"]["connected_component_count"] < 1 or report["input"]["non_finite_vertex_count"]:
        raise CliError("invalid_solve_surface", ExitCode.INPUT, "The source mesh needs a finite non-degenerate surface.",
                       hint="Run anyhair inspect to review the geometry diagnostics.")
    scalp = None
    inputs = {"hair": report["input_backend"], collision_role: report.get(collision_role + "_backend")}
    if scalp_path is not None:
        if scalp_vertex_group is None:
            scalp_mesh, scalp_backend = _load_one(scalp_path, up_axis, scale, backend, blender, base_part)
            mask = None
        else:
            scalp_mesh, mask = load_scalp_group(scalp_path, scalp_vertex_group, blender=blender,
                                               up_axis=up_axis, meters_per_unit=scale, part=base_part)
            scalp_backend = "blender"
        if scalp_mesh.meters_per_unit != mesh.meters_per_unit:
            raise CliError("auxiliary_unit_mismatch", ExitCode.INPUT, "Hair and scalp meshes use different meters per unit.",
                           hint="Normalize both meshes to the same units or set --scale explicitly.")
        if scalp_mask is not None:
            try:
                mask = json.loads(scalp_mask.read_text(encoding="utf-8-sig"))
                if not isinstance(mask, list) or any(type(x) not in (int, bool) for x in mask):
                    raise ValueError("expected an array of 0/1 triangle flags")
            except (OSError, ValueError, RecursionError) as exc:
                raise CliError("invalid_scalp_mask", ExitCode.INPUT, f"Cannot read scalp mask: {exc}") from exc
        scalp = ScalpMeshData(scalp_mesh, mask, scalp_flip_normals, require_uv=not facial or cards_scalp)
        scalp_report = inspect_mesh(scalp_mesh)
        scalp_report["flip_normals"] = scalp_flip_normals
        if mask is not None:
            scalp_report["selected_triangles"] = int(scalp.tri_mask.sum())
            if scalp_vertex_group is not None:
                scalp_report["vertex_group"] = scalp_vertex_group
            else:
                scalp_report["mask_path"] = str(scalp_mask)
        if base_part is not None:
            scalp_report["part"] = base_part
        if scalp_report["non_finite_vertex_count"] or scalp_report["degenerate_triangle_count"]:
            raise CliError("invalid_scalp_surface", ExitCode.INPUT,
                           "The explicit scalp needs finite vertices and non-degenerate triangles.")
        role = "facial_base" if facial else "scalp"
        report[role], report[role + "_backend"] = scalp_report, scalp_backend
        inputs[role] = scalp_backend
    plan = dict(backend=backend, inputs=inputs,
                outputs=[output.to_dict(atlas_pngs, motion_rig) for output in outputs], native_library=None,
                blender=str(blender) if blender is not None else None,
                manifest=str(manifest) if manifest is not None else None, config=parameters)
    try:
        native_lib = find_native_library(native_lib)
        plan["native_library"] = str(native_lib)
    except CliError as exc:
        if not dry_run or native_lib is not None or os.environ.get("ANYHAIR_NATIVE_LIB"):
            raise
        plan["native_library_error"] = exc.to_dict()
    if "cards" in parameters:
        plan.update(cards_abi=cards_abi, card_export=card_options)
    if xgen_options:
        plan["xgen_export"] = xgen_options
    for output in plan["outputs"]:
        target = output["target"]
        config = groom if target == "groom" else parameters["cards_solver"]
        output["unapplied_lookdev_fields"] = _unapplied_fields(
            config, requested.get(target), groom_preset if target == "groom" else None)
        if target == "groom" and output["format"] != "scalp-obj":
            output["export_geometry_mode"] = ("evaluated_nurbs" if output["format"] == "blend"
                                              else "raw_control_polygon")
    summary = dict(report, dry_run=bool(dry_run), plan=plan, artifacts=[])
    if dry_run:
        return summary
    results = {}
    if "groom" in parameters:
        blend = any(o.target == "groom" and o.format == "blend" for o in outputs)
        results["groom"] = solve_groom_mesh(mesh, solve_options, scalp=scalp, native_lib=native_lib,
                                            head=head, full_fields=blend)
    if "cards" in parameters:
        results["cards"] = solve_cards_mesh(mesh, parameters["cards"], native_lib=native_lib, abi_version=cards_abi,
                                             solve_config=parameters["cards_solver"], head=head,
                                             scalp=scalp if cards_scalp else None)
    summary["results"] = {target: _asset_metrics(value, target) for target, value in results.items()}
    for target, detail in summary["results"].items():
        planned = [o for o in plan["outputs"] if o["target"] == target]
        detail["unapplied_lookdev_fields"] = planned[0]["unapplied_lookdev_fields"]
        modes = {o["format"]: o["export_geometry_mode"] for o in planned if "export_geometry_mode" in o}
        if modes:
            if len(set(modes.values())) > 1:
                detail["export_geometry_mode_by_format"] = modes
            detail["export_geometry_mode"] = ("raw_control_polygon" if "raw_control_polygon" in modes.values()
                                              else "evaluated_nurbs")
    # Finish every exporter before replacing any deliverables. All artifact
    # paths in a plan share a parent folder, so they can publish as one set.
    with export._exporting(outputs[0].path), tempfile.TemporaryDirectory(prefix="anyhair-convert-") as temporary:
        staging = Path(temporary)
        publication = []
        for i, output in enumerate(outputs):
            staged = _Output(output.target, output.format, staging / str(i) / output.path.name, output.backend)
            files = _write_output(staged, results[output.target], blender, card_options, xgen_options)
            destinations = [(file, output.path.with_name(file.name)) for file in files]
            publication.extend(export._copy_output(file, destination) for file, destination in destinations)
            summary["artifacts"].extend(_artifacts(output, destinations))
        if diagnostics is not None:
            # Inspect the exact in-memory solve, not a resampled or lossy export.
            metrics, preview = diagnostics(mesh, head, results)
            summary["qa"] = metrics
            if preview is not None:
                path = outputs[0].path.parent / f"{Path(input_path).stem}.{outputs[0].target}.preview.png"
                _verify_destinations(outputs, atlas_pngs, motion_rig, path,
                                     (input_path, head_path, scalp_path, scalp_mask, manifest))
                staged_png = staging / path.name
                staged_png.write_bytes(preview)
                publication.append(export._copy_output(staged_png, path))
                summary["preview_path"] = str(path)
                summary["artifacts"].append(dict(export.build_artifact_entry(staged_png, "preview", "png"), path=str(path)))
        manifest_data = None
        if manifest is not None:
            summary["manifest_path"] = str(manifest)
            manifest_data = {"schema": "anyhair.manifest.v1", "anyhair": __version__, **summary}
            if _key(manifest.parent) == _key(outputs[0].path.parent):
                publication.append(export._bytes(manifest, export.json_bytes(manifest_data)))
                manifest_data = None
        export._publish(publication)
        if manifest_data is not None:
            export.write_manifest(manifest, manifest_data)
    return summary


def _xgen_export_options(mode, cm, profile, params):
    export.validate_xgen_scale(mode, cm)
    _name(profile, export.XGEN_PROFILES, "xgen_profile")
    limits = {}
    for key, rule in _CLASSIC_LIMITS.items():
        if key not in params:
            continue
        value = _check_value(key, params.pop(key), rule)
        if profile == "guides":
            limits[key.removeprefix("xgen_")] = value
        elif value:
            raise _param_error(key, "requires Classic XGen guides")
    if mode == "scene" and profile == "guides" and not limits:
        return {}  # Keep the default plan and manifest unchanged.
    return dict(profile=export.XGEN_PROFILES[profile], xgen_scale_mode=mode, xgen_scale_cm=cm, **limits)


def _card_export_options(mode="MASK", cutoff=0.5, atlas=False, motion=False, abi=2):
    if type(abi) is not int or abi not in CARD_STYLES:
        raise _param_error("cards_abi", "expected integer 1 or 2")
    mode, cutoff = export.validate_alpha(mode, cutoff)
    if type(atlas) is not bool or type(motion) is not bool:
        raise _param_error("export", "atlas and motion options must be booleans")
    if motion and abi != 2:
        raise _param_error("export_motion_rig", "requires cards ABI v2")
    return dict(alpha_mode=mode, alpha_cutoff=cutoff, export_atlas_pngs=atlas, export_motion_rig=motion)


def cmd_groom(input_path, output_path, *, formats=None, preset=None, params=None, head_path=None, up_axis="auto",
              scale=1.0, backend="auto", native_lib=None, blender=None, dry_run=False, manifest_path=None,
              scalp_path=None, scalp_mask=None, scalp_vertex_group=None, scalp_flip_normals=False,
              xgen_scale_mode="scene", xgen_scale_cm=None, xgen_profile="guides"):
    params = dict(_as_parameters(params))
    xgen_options = _xgen_export_options(xgen_scale_mode, xgen_scale_cm, xgen_profile, params)
    parameters = {"groom": _groom_target_config(params, preset)}
    outputs = _output_plan("groom", input_path, output_path, formats, backend)
    return _pipeline(input_path, head_path, outputs=outputs, parameters=parameters, cards_abi=None, backend=backend,
                     up_axis=up_axis, scale=scale, native_lib=native_lib, blender=blender, dry_run=dry_run,
                     manifest_path=manifest_path, card_options=_card_export_options(), scalp_path=scalp_path,
                     requested={"groom": params}, groom_preset=preset, scalp_mask=scalp_mask,
                     xgen_options=xgen_options,
                     scalp_vertex_group=scalp_vertex_group, scalp_flip_normals=scalp_flip_normals)


def cmd_cards(input_path, output_path, *, formats=None, style=None, preset=None, params=None, cards_abi=2,
              head_path=None, up_axis="auto", scale=1.0, backend="auto", native_lib=None, blender=None,
              alpha_mode="MASK", alpha_cutoff=0.5, export_atlas_pngs=False, export_motion_rig=False,
              dry_run=False, manifest_path=None, part=None, scalp_path=None, scalp_mask=None, scalp_vertex_group=None,
              scalp_flip_normals=False):
    cards, solve = _cards_config(params, style, preset, cards_abi)
    outputs = _output_plan("cards", input_path, output_path, formats, backend)
    options = _card_export_options(alpha_mode, alpha_cutoff, export_atlas_pngs, export_motion_rig, cards_abi)
    return _pipeline(input_path, head_path, outputs=outputs, parameters={"cards": cards, "cards_solver": solve},
                     cards_abi=cards_abi, backend=backend, up_axis=up_axis, scale=scale, native_lib=native_lib,
                     blender=blender, dry_run=dry_run, manifest_path=manifest_path, card_options=options, part=part,
                     requested={"cards": params}, scalp_path=scalp_path, scalp_mask=scalp_mask,
                     scalp_vertex_group=scalp_vertex_group, scalp_flip_normals=scalp_flip_normals)


def cmd_convert(input_path, output_dir, *, target="groom", groom_formats=None, card_formats=None, preset=None,
                groom_preset=None, card_preset=None, style=None, params=None, cards_abi=2, head_path=None,
                up_axis="auto", scale=1.0, backend="auto", native_lib=None, blender=None,
                alpha_mode="MASK", alpha_cutoff=0.5, export_atlas_pngs=False, export_motion_rig=False,
                dry_run=False, manifest_path=None, scalp_path=None, part=None, scalp_mask=None, scalp_vertex_group=None,
                scalp_flip_normals=False, diagnostics: Diagnostics | None = None,
                xgen_scale_mode="scene", xgen_scale_cm=None, xgen_profile="guides"):
    target = _name(target, TARGETS, "target")
    values = _as_parameters(params)
    active = ("groom", "cards") if target == "both" else (target,)
    if preset is not None:
        if target == "both" or (groom_preset if target == "groom" else card_preset) is not None:
            raise _param_error("preset", "use distinct --groom-preset and --card-preset flags")
        if target == "groom":
            groom_preset = preset
        else:
            card_preset = preset
    if target == "both" or values.keys() & {"groom", "cards"}:
        unknown = values.keys() - set(active)
        if unknown:
            raise _param_error("params", f"unexpected namespaces or keys {sorted(unknown)}")
        by_target = {name: _as_parameters(values.get(name, {}), allow_none=False) for name in active}
    else:
        by_target = {target: values}
    output_dir = Path(output_dir).expanduser().absolute()
    outputs, parameters = [], {}
    groom_values = dict(by_target.get("groom", {}))
    xgen_options = _xgen_export_options(xgen_scale_mode, xgen_scale_cm, xgen_profile, groom_values)
    if "groom" in active:
        by_target["groom"] = groom_values
        parameters["groom"] = _groom_target_config(by_target["groom"], groom_preset)
        outputs.extend(_output_plan("groom", input_path, output_dir, groom_formats, backend, directory=True))
    elif groom_formats is not None or groom_preset is not None:
        raise _param_error("groom", "groom options require --target groom or both")
    if "cards" in active:
        parameters["cards"], parameters["cards_solver"] = _cards_config(by_target["cards"], style, card_preset, cards_abi)
        outputs.extend(_output_plan("cards", input_path, output_dir, card_formats, backend, directory=True))
    elif any(item is not None for item in (style, card_preset, card_formats)) or export_atlas_pngs or export_motion_rig:
        raise _param_error("cards", "card options require --target cards or both")
    options = _card_export_options(alpha_mode, alpha_cutoff, export_atlas_pngs, export_motion_rig, cards_abi)
    return _pipeline(input_path, head_path, outputs=outputs, parameters=parameters, cards_abi=cards_abi,
                     backend=backend, up_axis=up_axis, scale=scale, native_lib=native_lib, blender=blender,
                     dry_run=dry_run, manifest_path=output_dir / "manifest.json" if manifest_path is None else manifest_path,
                     card_options=options, scalp_path=scalp_path, part=part, requested=by_target, diagnostics=diagnostics,
                     xgen_options=xgen_options,
                     groom_preset=groom_preset, scalp_mask=scalp_mask,
                     scalp_vertex_group=scalp_vertex_group, scalp_flip_normals=scalp_flip_normals)
