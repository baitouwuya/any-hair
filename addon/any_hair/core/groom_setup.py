"""Own Blender datablocks, modifiers, shaders, and the pipeline's public entry points."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import native_bridge
UV_NAME = 'UVMap'
from .types import (
    FACIAL_BIND_CHART_KEY, FACIAL_BIND_UV_PREFIX, FACIAL_BIND_VERTEX, GROOM_MODE_KEY, GroomConfig, GroomResult,
)


_OWNED = "any_hair_owned"
_GROOM = "any_hair_generated"
_GUIDES = "any_hair_guides"
_GUIDES_LINK = "any_hair_guide_object"
_SCALP = "is_groom_scalp"
_DIRECT_BINDING = "any_hair_direct_binding"
_CASCADE_RIM = "any_hair_cascade_rim"
_BIND = "Head Fit | Shrinkwrap"
_HEAD_FOLLOW = "Head Fit | Rigid Follow"
_GROOM_NAME = "Groom | Volumetric Hair"
_GUIDES_NAME = "Groom | Guides"
_SCALP_NAME = "Groom | Scalp"
_SCALP_MATERIAL = "Scalp | Matte Root Cap"
_MATTE_MASK = "groom_matte_opacity"
_ACCESSORY = "any_hair_accessories"
_ACCESSORY_NAME = "Accessories | Headwear & Ears"
FINISH_DENSITY_EXPONENT = -.305


class _Graph:
    def __init__(self, tree):
        self.tree = tree

    def node(self, kind, x, y, label=""):
        node = self.tree.nodes.new(kind)
        node.location = (x, y)
        node.label = label
        return node

    def set(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, op, x, y, *values):
        node = self.node("ShaderNodeMath", x, y)
        node.operation = op
        for i, value in enumerate(values):
            self.set(node.inputs[i], value)
        return node.outputs[0]

    def vector(self, op, x, y, a, b=None):
        node = self.node("ShaderNodeVectorMath", x, y)
        node.operation = op
        self.set(node.inputs[0], a)
        if b is not None:
            self.set(node.inputs["Scale"] if op == "SCALE" else node.inputs[1], b)
        return node.outputs["Value" if op in {"LENGTH", "DOT_PRODUCT"} else "Vector"]

    def attribute(self, name, kind, x, y):
        node = self.node("GeometryNodeInputNamedAttribute", x, y, name)
        node.data_type = kind
        node.inputs["Name"].default_value = name
        return node.outputs["Attribute"]


def _geometry_group(name, created):
    group = bpy.data.node_groups.new(name, "GeometryNodeTree")
    created.append((bpy.data.node_groups, group))
    group[_OWNED] = True
    group.is_modifier = True
    for direction in ("INPUT", "OUTPUT"):
        group.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    return group


def _capture_turn_allowance(g, geometry):
    """Bound displacement so Finish preserves sharp joints and cannot create new ones."""
    index = g.node("GeometryNodeInputIndex", -3590, -450).outputs["Index"]
    position = g.node("GeometryNodeInputPosition", -3590, -650).outputs["Position"]

    def neighbor(node, field, kind, x, y):
        sample = g.node("GeometryNodeFieldAtIndex", x, y)
        sample.data_type, sample.domain = kind, "POINT"
        g.set(sample.inputs["Index"], node.outputs["Point Index"])
        g.set(sample.inputs["Value"], field)
        return sample.outputs["Value"]

    def adjacent(step, y):
        point = g.node("GeometryNodeOffsetPointInCurve", -3360, y)
        g.set(point.inputs["Point Index"], index)
        point.inputs["Offset"].default_value = step
        return point, neighbor(point, position, "FLOAT_VECTOR", -3130, y)

    def use_neighbor(point, value, endpoint_value, x, y):
        switch = g.node("GeometryNodeSwitch", x, y)
        switch.input_type = "FLOAT"
        g.set(switch.inputs["Switch"], point.outputs["Is Valid Offset"])
        g.set(switch.inputs["True"], value)
        g.set(switch.inputs["False"], endpoint_value)
        return switch.outputs["Output"]

    prev, before = adjacent(-1, -440)
    nxt, after = adjacent(1, -690)
    incoming = g.vector("SUBTRACT", -2900, -450, position, before)
    outgoing = g.vector("SUBTRACT", -2900, -700, after, position)
    alignment = g.vector("DOT_PRODUCT", -2460, -620,
                         g.vector("NORMALIZE", -2680, -440, incoming),
                         g.vector("NORMALIZE", -2680, -680, outgoing))
    limit = float(np.deg2rad(44.))
    min_alignment = float(np.cos(limit))
    full_slack = 1.0 - min_alignment
    slack = g.math("MAXIMUM", -1810, -520, 0., g.math("SUBTRACT", -2030, -480, alignment, min_alignment))
    slack = use_neighbor(prev, slack, full_slack, -1800, -770)
    slack = use_neighbor(nxt, slack, full_slack, -1570, -780)
    # Every edge gets less than half the joint's turn slack, with the smaller
    # margin of its two touching joints. Both ends may move, so split the edge
    # budget in half again. A sharp joint has zero margin on both edges.
    prev_slack = use_neighbor(prev, neighbor(prev, slack, "FLOAT", -1370, -610), full_slack, -1150, -610)
    next_slack = use_neighbor(nxt, neighbor(nxt, slack, "FLOAT", -1370, -860), full_slack, -1150, -860)
    length0 = g.vector("LENGTH", -2660, -980, incoming)
    length1 = g.vector("LENGTH", -2660, -1240, outgoing)
    length0 = use_neighbor(prev, length0, length1, -2440, -980)
    length1 = use_neighbor(nxt, length1, length0, -2220, -1240)
    length = g.math("MINIMUM", -2000, -1110, length0, length1)
    slack = g.math("MINIMUM", -930, -700, slack, g.math("MINIMUM", -1150, -1110, prev_slack, next_slack))
    # For theta <= limit, cos(theta) - cos(limit) is at most
    # 2*sin(limit)*sin((limit-theta)/2). Use this conservative bound on
    # displacement and avoid point-wise trigonometry in the viewport.
    fraction = g.math("MULTIPLY", -490, -800, slack, .24 / float(np.sin(limit)))
    allowance = g.math("MULTIPLY", -260, -690, fraction, length)
    capture = g.node("GeometryNodeCaptureAttribute", -3150, 180, "Safe child displacement by parent joint")
    capture.domain = "POINT"
    capture.capture_items.new("FLOAT", "Turn Allowance")
    g.set(capture.inputs["Geometry"], geometry)
    g.set(capture.inputs["Turn Allowance"], allowance)
    return capture.outputs["Geometry"], capture.outputs["Turn Allowance"]


def _facial_finish(groom, config, created):
    # Facial fibers have already been shaped and clearance-checked as cubic
    # splines. Scaling radius and filtering whole curves preserves their path.
    group = _geometry_group("AnyHair | Facial Finish", created)
    for name, value, low, high in (("Density", config.gn_density, .05, 1.),
                                   ("Radius Scale", config.gn_radius_scale, .1, 4.),
                                   ("Tip Taper", config.facial_tip_taper, 0., 1.),
                                   ("Stray Amount", config.facial_stray_amount, 0., 1.)):
        socket = group.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketFloat")
        socket.min_value, socket.max_value, socket.default_value = low, high, value
    g = _Graph(group)
    inp = g.node("NodeGroupInput", -1470, 180).outputs
    delete = g.node("GeometryNodeDeleteGeometry", -410, 180, "Stable density and HALO selection")
    delete.domain = "CURVE"
    g.set(delete.inputs["Geometry"], inp["Geometry"])
    key = g.attribute("density_key", "FLOAT", -1050, 540)
    sparse = g.math("GREATER_THAN", -830, 540, key, inp["Density"])
    layer = g.attribute("volume_layer", "INT", -1260, 370)
    halo = g.math("COMPARE", -1050, 330, layer, 3., .1)
    flyaway = g.attribute("flyaway_key", "FLOAT", -1470, -60)
    amount = inp["Stray Amount"]
    above = g.math("GREATER_THAN", -1260, 100, flyaway, amount)
    # Even a native key of exactly zero must disappear at the off endpoint.
    off = g.math("COMPARE", -1260, -100, amount, 0., 0.)
    reject = g.math("MAXIMUM", -1050, 100, above, off)
    stray = g.math("MULTIPLY", -830, 300, halo, reject)
    g.set(delete.inputs["Selection"], g.math("MAXIMUM", -620, 420, sparse, stray))

    # Two slopes meet at an exact zero offset. Only the distal 55% changes.
    station = g.node("GeometryNodeSplineParameter", -1060, -300).outputs["Factor"]
    distal = _smooth_factor(g, station, .45, 1., -830, -300)
    offset = g.math("SUBTRACT", -1260, -580, .5, inp["Tip Taper"])
    blunt = g.math("MULTIPLY", -1050, -580, offset, 2.4)
    sharp = g.math("MULTIPLY", -1050, -780, offset, 1.3)
    delta = g.math("MAXIMUM", -830, -650, blunt, sharp)
    taper = g.math("MULTIPLY_ADD", -590, -300, distal, delta, 1.)
    radius = g.node("GeometryNodeSetCurveRadius", 220, 180)
    g.set(radius.inputs["Curve"], delete.outputs["Geometry"])
    stored = g.node("GeometryNodeInputRadius", -410, -50).outputs["Radius"]
    scaled = g.math("MULTIPLY", -210, -50, stored, inp["Radius Scale"])
    g.set(radius.inputs["Radius"], g.math("MULTIPLY", 0, -50, scaled, taper))
    g.set(g.node("NodeGroupOutput", 450, 180).inputs["Geometry"], radius.outputs["Curve"])
    mod = groom.modifiers.new("Finish | Facial Density, Radius", "NODES")
    mod.node_group = group
    mod.show_in_editmode = True
    return mod


def _modifiers(groom, config, created, *legacy_created, launch_distance):
    if legacy_created:
        # Older scripts passed (scale, created) after config.
        created, = legacy_created
    group = _geometry_group("AnyHair | Finish", created)
    children = group.interface.new_socket(name="Children", in_out="INPUT", socket_type="NodeSocketInt")
    children.min_value, children.max_value, children.default_value = 1, 5, config.gn_children
    children.description = "Total fibers per parent, including the original centerline."
    controls = (
        ("Density", config.gn_density, .05, 1., "Keep a stable fraction of the editable strands."),
        ("Radius Scale", config.gn_radius_scale, .1, 4., "Multiply the finished fiber radii."),
        ("Clump", config.gn_clump_factor, 0., 1.5, "Draw fibers toward their measured clump lanes."),
        ("Flyaways", config.gn_flyaway_strength, 0., 2., "Add seeded, clearance-limited loose fibers."),
    )
    head_hair = groom.get(GROOM_MODE_KEY) != "FACIAL"
    if head_hair:
        controls += (("Tip Taper", config.hair_tip_taper, 0., 1., "Live distal radius shaping; 0.5 preserves the solved radius."),
                     ("Frizz / Wave", config.hair_frizz_wave, 0., 1., "Seeded distal wave, clamped to native clearance budgets."))
    for name, value, lo, hi, description in controls:
        socket = group.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketFloat")
        socket.min_value, socket.max_value, socket.default_value = lo, hi, value
        socket.description = description

    g = _Graph(group)
    inp = g.node("NodeGroupInput", -1440, 720).outputs
    delete = g.node("GeometryNodeDeleteGeometry", -970, 720, "Stable strand density")
    delete.domain = "CURVE"
    g.set(delete.inputs["Geometry"], inp["Geometry"])
    key = g.attribute("density_key", "FLOAT", -1440, 420)
    g.set(delete.inputs["Selection"], g.math("GREATER_THAN", -1190, 460, key, inp["Density"]))
    duplicate = g.node("GeometryNodeDuplicateElements", -750, 720, "Parent and children")
    duplicate.domain = "SPLINE"
    safe_geometry, turn_allowance = _capture_turn_allowance(g, delete.outputs["Geometry"])
    g.set(duplicate.inputs["Geometry"], safe_geometry)
    g.set(duplicate.inputs["Amount"], inp["Children"])

    idx = duplicate.outputs["Duplicate Index"]
    child = g.math("GREATER_THAN", -520, 470, idx, 0.)
    arc = g.node("GeometryNodeSplineParameter", -1440, 40, "Geometric station").outputs["Factor"]
    seed = g.attribute("flyaway_key", "FLOAT", -1440, -310)
    # Even angular spacing keeps adjacent siblings clear of each other as well
    # as the center fiber. Rotate each family independently to avoid comb marks.
    satellites = g.math("MAXIMUM", -1200, -690, g.math("SUBTRACT", -1440, -680, inp["Children"], 1.), 1.)
    step = g.math("DIVIDE", -980, -680, 2. * np.pi, satellites)
    phase = g.math("MULTIPLY_ADD", -980, -310, idx, step,
                   g.math("MULTIPLY", -1200, -310, seed, 2. * np.pi))
    cos = g.math("COSINE", -760, -300, phase)
    sin = g.math("SINE", -760, -490, phase)
    fiber_seed = g.math("FRACT", -310, -3030, g.math("MULTIPLY_ADD", -535, -3020, idx, .61803399, seed))

    # All fibers, including index zero, have the same diameter distribution.
    # Native radii already taper from the follicle and through the last stations.
    rad = g.node("GeometryNodeInputRadius", 1340, 460).outputs["Radius"]
    density_radius = g.math("POWER", 1340, 220, inp["Children"], FINISH_DENSITY_EXPONENT)
    width = g.math("MULTIPLY", 1790, 460, rad, g.math("MULTIPLY", 1570, 220, density_radius, inp["Radius Scale"]))
    tip = _smooth_factor(g, arc, .74, 1., 1340, -40)
    taper = g.math("MULTIPLY_ADD", 1790, 205, tip, -.28, 1.)
    if head_hair:
        taper_control = inp["Tip Taper"]
        wide = g.math("MULTIPLY_ADD", 1790, 5, taper_control, -1.6, 1.8)
        fine = g.math("MULTIPLY_ADD", 1790, -180, taper_control, -1.4, 1.7)
        taper_gain = g.node("GeometryNodeSwitch", 2010, 5, "Identity-centered tip taper")
        taper_gain.input_type = "FLOAT"
        g.set(taper_gain.inputs["Switch"], g.math("GREATER_THAN", 1570, -170, taper_control, .5))
        g.set(taper_gain.inputs["False"], wide)
        g.set(taper_gain.inputs["True"], fine)
        tip_profile = _smooth_factor(g, arc, .45, 1., 1570, -40)
        tip_scale = g.math("MULTIPLY_ADD", 2240, 205, tip_profile,
                           g.math("SUBTRACT", 2010, -180, taper_gain.outputs[0], 1.), 1.)
        taper = g.math("MULTIPLY", 2360, 205, taper, tip_scale)
    variation = g.math("MULTIPLY_ADD", 1790, -40, fiber_seed, .12, .94)
    tapered = g.math("MULTIPLY", 2010, 460, width, taper)
    fiber_radius = g.math("MULTIPLY", 2240, 450, tapered, variation)
    radius = g.node("GeometryNodeSetCurveRadius", 2980, 720, "Shared caliber and feathered ends")
    g.set(radius.inputs["Curve"], duplicate.outputs["Geometry"])
    g.set(radius.inputs["Radius"], fiber_radius)

    tangent = g.node("GeometryNodeInputTangent", -1450, -1550).outputs["Tangent"]
    outward = g.vector("NORMALIZE", -1210, -1790, g.attribute("surf_normal", "FLOAT_VECTOR", -1460, -1790))
    transverse = g.vector("CROSS_PRODUCT", -980, -1540, tangent, outward)
    basis = g.node("GeometryNodeSwitch", -520, -1540, "Frame at near-normal exits")
    basis.input_type = "VECTOR"
    g.set(basis.inputs["Switch"], g.math("GREATER_THAN", -740, -1820,
          g.vector("LENGTH", -960, -1820, transverse), .05))
    g.set(basis.inputs["True"], g.vector("NORMALIZE", -740, -1540, transverse))
    g.set(basis.inputs["False"], g.node("GeometryNodeInputNormal", -740, -2090).outputs["Normal"])
    across = basis.outputs["Output"]
    normal = g.vector("CROSS_PRODUCT", -280, -1540, across, tangent)

    # An elliptical section fits the local ribbon, with a minor radius greater
    # than two fiber radii whenever the native clearance and turn budget permit.
    gap = g.attribute("finish_allowance", "FLOAT", 1350, -380)
    # A missing static mask reads as zero, preserving the original .82 spread.
    mask = g.attribute(native_bridge.ATTR_FINISH_STRUCTURE, "INT", -980, -1280)
    structure = g.math("GREATER_THAN", -760, -1280, mask, 0.)
    fraction = g.math("MULTIPLY_ADD", -520, -1100, structure, -.17, .82)
    span = g.math("MAXIMUM", -70, -1200, g.math("MULTIPLY", -285, -1090, gap, fraction),
                  g.math("MULTIPLY", -285, -1280, tapered, 3.1))
    frame_x = g.vector("SCALE", 155, -1340, across, cos)
    frame_y = g.vector("SCALE", 155, -1570, normal, g.math("MULTIPLY", -85, -1800, sin, .74))
    annulus = g.vector("ADD", 380, -1350, frame_x, frame_y)
    spread = g.vector("SCALE", 605, -1350, annulus, span)
    lanes = g.attribute("clump_offset", "FLOAT_VECTOR", -520, -930)
    clump = g.vector("SCALE", -280, -920, lanes, inp["Clump"])
    spread = g.vector("ADD", 905, -1240, spread, clump)

    # Fair the displacement along each curve, then enforce its local envelope.
    smooth = g.node("GeometryNodeBlurAttribute", 1360, -1190, "Fair child offsets along the spline")
    smooth.data_type = "FLOAT_VECTOR"
    g.set(smooth.inputs["Value"], spread)
    smooth.inputs["Iterations"].default_value = 2
    desired = smooth.outputs["Value"]
    if head_hair:
        # Seeded low-frequency world-space wave is zero at launch and bounded
        # by finish_allowance before it reaches the turn and root-clearance clamps.
        station = g.node("GeometryNodeSplineParameter", 1360, -1600, "Distal wave station").outputs["Factor"]
        phase = g.math("MULTIPLY", 1580, -1660, seed, 2.39996323)
        wave_x = g.math("SINE", 1800, -1630, g.math("MULTIPLY_ADD", 1580, -1470, station, 8.0, phase))
        wave_y = g.math("SINE", 1800, -1830, g.math("MULTIPLY_ADD", 1580, -1840, station, 6.3, g.math("ADD", 1580, -2020, phase, 1.7)))
        distal = _smooth_factor(g, station, .22, 1., 1580, -2220)
        amp = g.math("MULTIPLY", 2020, -2140, gap, g.math("MULTIPLY", 1800, -2180, inp["Frizz / Wave"], distal))
        wave = g.vector("ADD", 2240, -1750,
                        g.vector("SCALE", 2020, -1630, (1., 0., 0.), wave_x),
                        g.vector("SCALE", 2020, -1850, (0., 1., 0.), wave_y))
        desired = g.vector("ADD", 2460, -1310, desired, g.vector("SCALE", 2240, -2140, wave, amp))
    length = g.vector("LENGTH", 1810, -1280, desired)
    offset = g.vector("SCALE", 2720, -930, desired, g.math("MINIMUM", 2490, -930, 1.,
                      g.math("DIVIDE", 2260, -920, gap, length)))
    if "outward_allowance" in groom.data.attributes:
        # This separate exterior margin is authored only on the Halo layer.
        room = g.attribute("outward_allowance", "FLOAT", 1350, -640)
        chance = g.math("MULTIPLY", 1360, -2820, inp["Flyaways"], .12)
        loose = g.math("LESS_THAN", 1570, -2880, fiber_seed, chance)
        loft = g.math("MULTIPLY_ADD", 1800, -2880, loose, .55, .22)
        loft = g.math("MULTIPLY", 2020, -2880, loft, inp["Flyaways"])
        lift = g.math("MULTIPLY", 2260, -2220, room, g.math("MINIMUM", 2050, -2210, 1., loft))
        offset = g.vector("ADD", 2980, -930, offset, g.vector("SCALE", 2490, -2120, outward, lift))
    requested = g.vector("LENGTH", 3210, -990, offset)
    allowance = g.math("MINIMUM", 3440, -1000, 1., g.math("DIVIDE", 3230, -1250, turn_allowance, requested))
    offset = g.vector("SCALE", 3670, -930, offset, allowance)

    # Reserve room for the finished child radius in the inward direction.
    # Relax both restrictions smoothly over the first eight physical mm.
    from_root = g.node("GeometryNodeSplineParameter", 3450, -1570).outputs["Length"]
    release = _smooth_factor(g, from_root, 0., launch_distance, 3680, -1570)
    launch = g.math("SUBTRACT", 3900, -1570, 1., release)
    reserve = g.math("MULTIPLY", 4120, -1570, fiber_radius, launch)
    clearance = g.math("MAXIMUM", 4560, -1570, 0., g.math("SUBTRACT", 4340, -1570, gap, reserve))
    inward = g.vector("DOT_PRODUCT", 3900, -1180, offset, outward)
    # Only remove excess inward motion. The tangential component and the
    # outward-only loft keep their existing budgets.
    floor = g.math("MULTIPLY", 4780, -1570, clearance, -1.)
    correction = g.math("MAXIMUM", 4780, -1160, 0., g.math("SUBTRACT", 4550, -1160, floor, inward))
    offset = g.vector("ADD", 5220, -930, offset, g.vector("SCALE", 5000, -1120, outward, correction))

    final_curves = radius.outputs["Curve"]
    if "groom_core" in groom.data.attributes:
        core = g.attribute("groom_core", "BOOLEAN", 2980, 1010)
        hide = g.node("GeometryNodeSetCurveRadius", 3220, 720, "Hide internal root controls")
        g.set(hide.inputs["Curve"], final_curves)
        g.set(hide.inputs["Selection"], core)
        hide.inputs["Radius"].default_value = 0.
        final_curves = hide.outputs["Curve"]
    position = g.node("GeometryNodeSetPosition", 3480, 720, "Offset children only")
    g.set(position.inputs["Geometry"], final_curves)
    if groom.get(_DIRECT_BINDING):
        endpoint = g.node("GeometryNodeCurveEndpointSelection", 3070, 490, "Keep every child root seated")
        endpoint.inputs["Start Size"].default_value = 1
        endpoint.inputs["End Size"].default_value = 0
        body = g.node("FunctionNodeBooleanMath", 3260, 490)
        body.operation = "NOT"
        g.set(body.inputs[0], endpoint.outputs["Selection"])
        selected = g.node("FunctionNodeBooleanMath", 3440, 490)
        selected.operation = "AND"
        g.set(selected.inputs[0], body.outputs[0])
        g.set(selected.inputs[1], child)
        child = selected.outputs[0]
    g.set(position.inputs["Selection"], child)
    g.set(position.inputs["Offset"], offset)
    g.set(g.node("NodeGroupOutput", 3730, 720).inputs["Geometry"], position.outputs["Geometry"])
    finish = groom.modifiers.new("Finish | Density, Radius, Clump, Flyaways", "NODES")
    finish.node_group = group
    finish.show_in_editmode = True
    return finish


def find_finish_modifier(groom_obj: bpy.types.Object | None):
    """Return the AnyHair Finish Geometry Nodes modifier on a groom object, or None."""
    if groom_obj is None or not hasattr(groom_obj, "modifiers"):
        return None
    for mod in groom_obj.modifiers:
        if mod.type != "NODES":
            continue
        ng = getattr(mod, "node_group", None)
        if ng is not None and ng.get("any_hair_surface_deform"):
            continue
        if "Deform" in mod.name:
            continue
        return mod
    return None


def _resolve_finish_socket(mod, name: str):
    ng = getattr(mod, "node_group", None)
    if ng is None or not hasattr(ng, "interface"):
        raise ValueError(f"Modifier '{getattr(mod, 'name', mod)}' has no Geometry Nodes interface")
    for item in ng.interface.items_tree:
        if getattr(item, "item_type", None) != "SOCKET" or getattr(item, "in_out", None) != "INPUT":
            continue
        if item.name == name or item.identifier == name:
            if getattr(item, "socket_type", "") == "NodeSocketGeometry":
                raise TypeError(f"Socket '{name}' is a geometry socket and does not accept scalar values")
            return item
    raise KeyError(f"Finish modifier '{mod.name}' has no input socket named '{name}'")


def _resolve_mod_and_owner(groom_or_mod):
    if isinstance(groom_or_mod, bpy.types.Modifier):
        return groom_or_mod, getattr(groom_or_mod, "id_data", None)
    mod = find_finish_modifier(groom_or_mod)
    if mod is None:
        raise ValueError("No AnyHair Finish modifier found on groom object")
    return mod, groom_or_mod


def get_finish_modifier_input(groom_or_mod, name: str):
    """Read a live scalar input on the AnyHair Finish modifier (Blender 5.2/5.3 compatible)."""
    mod, _ = _resolve_mod_and_owner(groom_or_mod)
    socket = _resolve_finish_socket(mod, name)
    inputs_rna = getattr(getattr(mod, "properties", None), "inputs", None)
    if inputs_rna is not None:
        prop = getattr(inputs_rna, socket.identifier, None)
        if prop is not None and hasattr(prop, "value"):
            return prop.value
    try:
        return mod[socket.identifier]
    except (KeyError, TypeError):
        return getattr(socket, "default_value", None)


def set_finish_modifier_input(groom_or_mod, name: str, value, *, context=None):
    """Set a live scalar input on the AnyHair Finish modifier and tag depsgraph update."""
    mod, owner = _resolve_mod_and_owner(groom_or_mod)
    socket = _resolve_finish_socket(mod, name)
    st = getattr(socket, "socket_type", "")
    if st == "NodeSocketInt":
        coerced = int(round(value))
    elif st == "NodeSocketBool":
        coerced = bool(value)
    elif st == "NodeSocketFloat":
        coerced = float(value)
    else:
        coerced = value
    lo = getattr(socket, "min_value", None)
    hi = getattr(socket, "max_value", None)
    if isinstance(coerced, (int, float)) and not isinstance(coerced, bool):
        if lo is not None and coerced < lo:
            coerced = type(coerced)(lo)
        if hi is not None and coerced > hi:
            coerced = type(coerced)(hi)
    inputs_rna = getattr(getattr(mod, "properties", None), "inputs", None)
    if inputs_rna is not None:
        prop = getattr(inputs_rna, socket.identifier, None)
        if prop is None or not hasattr(prop, "value"):
            raise AttributeError(f"Finish modifier input '{socket.identifier}' is unavailable on properties.inputs")
        prop.value = coerced
    else:
        mod[socket.identifier] = coerced
    if owner is not None and hasattr(owner, "update_tag"):
        owner.update_tag()
    if context is not None and getattr(context, "view_layer", None) is not None:
        context.view_layer.update()
    return coerced


def _add_surface_deform(obj, created):
    group = bpy.data.node_groups.new("Deform Curves on Surface | UVMap", "GeometryNodeTree")
    group[_OWNED] = True
    group["any_hair_surface_deform"] = True
    created.append((bpy.data.node_groups, group))
    group.is_modifier = True
    for direction in ("INPUT", "OUTPUT"):
        group.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    inputs = group.nodes.new("NodeGroupInput")
    deform = group.nodes.new("GeometryNodeDeformCurvesOnSurface")
    outputs = group.nodes.new("NodeGroupOutput")
    group.links.new(inputs.outputs[0], deform.inputs[0])
    group.links.new(deform.outputs[0], outputs.inputs[0])
    mod = obj.modifiers.new("Deform Curves on Surface | UVMap", "NODES")
    mod.node_group = group
    return group


def _smooth_factor(g, fac, lo, hi, x, y):
    node = g.node("ShaderNodeMapRange", x, y)
    node.interpolation_type = "SMOOTHERSTEP"
    node.clamp = True
    g.set(node.inputs["Value"], fac)
    node.inputs["From Min"].default_value = lo
    node.inputs["From Max"].default_value = hi
    return node.outputs["Result"]


def _mix_color(g, factor, a, b, x, y, label):
    node = g.node("ShaderNodeMixRGB", x, y, label)
    for socket, value in zip(node.inputs, (factor, a, b)):
        g.set(socket, value)
    return node.outputs["Color"]


def _native_cavity_mask(g, obj):
    front = {'POS_X': (1, 0, 0), 'NEG_X': (-1, 0, 0), 'POS_Y': (0, 1, 0), 'NEG_Y': (0, -1, 0)}[obj['detected_front_axis']]
    lateral = (-front[1], front[0], 0)
    center = tuple(obj.get('groom_head_center', (0, 0, 0)))
    radius = float(obj.get('groom_head_radius', .095))
    geometry = g.node('ShaderNodeNewGeometry', -1220, -830)

    def local_geometry(socket, vector_type, y):
        node = g.node('ShaderNodeVectorTransform', -1010, y)
        node.vector_type, node.convert_from, node.convert_to = vector_type, 'WORLD', 'OBJECT'
        g.set(node.inputs['Vector'], geometry.outputs[socket])
        return node.outputs['Vector']

    view = g.vector('NORMALIZE', -820, -830, local_geometry('Incoming', 'VECTOR', -830))
    relative = g.vector('SUBTRACT', -810, -1200, local_geometry('Position', 'POINT', -1200), center)
    front_view = g.vector('DOT_PRODUCT', -620, -830, view, front)
    side_view = g.vector('DOT_PRODUCT', -620, -990, view, lateral)
    abs_side = g.math('ABSOLUTE', -440, -990, side_view)

    def mask(name, y):
        node = g.node('ShaderNodeAttribute', -840, y, name)
        node.attribute_name = name
        return node.outputs['Fac']

    rear = mask('cav_eligible', -1410)
    cheek = mask('cav_3q', -1600)
    front_gate = _smooth_factor(g, front_view, .80, .92, -430, -800)
    front_shadow = g.math('MULTIPLY', 0, -800, front_gate, rear)

    # Project onto the horizontal camera axis, mirrored for either side.
    depth = g.vector('DOT_PRODUCT', -620, -1200, relative, front)
    width = g.vector('DOT_PRODUCT', -620, -1380, relative, lateral)
    signed_width = g.math('MULTIPLY', -260, -1320, width, g.math('SIGN', -440, -1150, side_view))
    screen = g.math('SUBTRACT', -20, -1190, g.math('MULTIPLY', -260, -1180, abs_side, depth),
                    g.math('MULTIPLY', -20, -1390, front_view, signed_width))
    screen_gate = _smooth_factor(g, screen, -.55 * radius, -.15 * radius, 155, -1190)
    oblique_gate = g.math('MULTIPLY', 0, -980,
                         _smooth_factor(g, front_view, .49, .69, -220, -920),
                         _smooth_factor(g, abs_side, .28, .57, -220, -1090))
    union = g.math('MAXIMUM', 150, -1420, rear, cheek)
    oblique_shadow = g.math('MULTIPLY', 350, -1000, oblique_gate,
                           g.math('MULTIPLY', 330, -1180, screen_gate, union))
    shadow = g.math('MAXIMUM', 540, -820, front_shadow, oblique_shadow)
    height = g.vector('DOT_PRODUCT', -420, -1570, relative, (0, 0, 1))
    crown = _smooth_factor(g, height, .09 * radius, .62 * radius, -195, -1570)
    exposed = g.math('SUBTRACT', 340, -1450, 1., crown)
    shadow = g.math('MULTIPLY', 560, -1010, shadow, exposed)
    return shadow, height, radius, crown


def _srgb(hex_rgb):
    rgb = [int(hex_rgb[i:i+2], 16) / 255. for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= .04045 else ((c + .055) / 1.055)**2.4 for c in rgb) + (1.,)


def build_or_update_hair_material(groom_obj, config: GroomConfig) -> bpy.types.Material | None:
    slots = groom_obj.data.materials
    previous = slots[0] if len(slots) else None
    mode = config.shader_mode
    if mode not in {"OMBRE", "SOURCE_TEXTURE", "SAPPHIRE_BLUE", "GOLDEN_CHAMPAGNE", "CUSTOM_GRADIENT", "MELANIN", "KEEP"}:
        raise ValueError(f"Unknown hair shader mode: {mode}")
    if mode == "KEEP":
        return previous
    reuse = previous is not None and previous.get(_OWNED) and previous.users == 1
    material = previous if reuse else bpy.data.materials.new("AnyHair | Chiang Hair")
    if not reuse:
        material[_OWNED] = True
        if len(slots):
            slots[0] = material
        else:
            slots.append(material)

    tree = material.node_tree
    tree.nodes.clear()
    g = _Graph(tree)
    facial = groom_obj.get(GROOM_MODE_KEY) == 'FACIAL'
    def cavity_tint(color, shadow):
        if facial:
            return color
        cavity, _, _, _ = _native_cavity_mask(g, groom_obj)
        return _mix_color(g, cavity, color, shadow, 360, 40, "Hollow cranial shadow")
    info = g.node("ShaderNodeHairInfo", -950, 170, "Fiber intercept and random")
    dye = g.node("ShaderNodeAttribute", -950, 425, "Spatial and lock-tip dye coordinate")
    dye.attribute_name = "ombre_factor"
    factor = dye.outputs["Fac"] if "ombre_factor" in groom_obj.data.attributes else info.outputs["Intercept"]
    bsdf_model = getattr(config, "hair_bsdf_model", "CHIANG")
    if bsdf_model not in {"CHIANG", "HUANG"}:
        raise ValueError(f"Unknown hair BSDF model: {bsdf_model}")
    bsdf = g.node("ShaderNodeBsdfHairPrincipled", 435, 180, bsdf_model.title())
    try:
        bsdf.model = bsdf_model
    except (AttributeError, TypeError, ValueError):
        bsdf.model = "CHIANG"
    bsdf.parametrization = "MELANIN" if mode == "MELANIN" else "COLOR"
    strand_random = info.outputs["Random"]
    for name, value in (("Roughness", config.roughness), ("Radial Roughness", config.radial_roughness),
                        ("Coat", config.coat), ("IOR", 1.55),
                        ("Random Roughness", min(.14, .28 * config.color_variation))):
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = value
    if getattr(bsdf, "model", "CHIANG") == "HUANG":
        if "Aspect Ratio" in bsdf.inputs:
            bsdf.inputs["Aspect Ratio"].default_value = 0.85
        if "Reflection" in bsdf.inputs:
            bsdf.inputs["Reflection"].default_value = max(0.35, min(1.0, 0.72 + 0.28 * config.coat))
    g.set(bsdf.inputs["Random"], strand_random)

    if mode == "MELANIN":
        bsdf.inputs["Melanin"].default_value = config.melanin
        bsdf.inputs["Melanin Redness"].default_value = config.melanin_redness
        bsdf.inputs["Random Color"].default_value = config.color_variation
        material.diffuse_color = (.10, .055, .036, 1.)
    elif mode == "SOURCE_TEXTURE":
        fallback = (*config.root_color, 1.)
        color_attr_name = (
            "source_color"
            if "source_color" in groom_obj.data.attributes
            else ("surface_color" if "surface_color" in groom_obj.data.attributes else None)
        )
        if color_attr_name is not None:
            sampled = g.node("ShaderNodeAttribute", -695, 380, "Source surface Base Color (linear)")
            sampled.attribute_name = color_attr_name
            shade = sampled.outputs["Color"]
        else:
            shade = fallback
        reference = groom_obj.get("source_color_reference", fallback[:3])
        if facial:
            # Narrow the cross-fiber highlight; keep both coat slider endpoints.
            bsdf.inputs["Radial Roughness"].default_value = .80 * config.radial_roughness
            bsdf.inputs["Coat"].default_value = config.coat + .40 * config.coat * (1. - config.coat)
            hsv_f = g.node("ShaderNodeHueSaturation", -460, 380, "Facial source chroma preserve")
            hsv_f.inputs["Hue"].default_value = 0.5
            hsv_f.inputs["Saturation"].default_value = 1.16
            # Fade out the V8 chroma calibration too at the raw-albedo endpoint.
            hsv_f.inputs["Fac"].default_value = min(1., 2. * config.facial_color_contrast)
            hsv_f.inputs["Value"].default_value = 1.0
            g.set(hsv_f.inputs["Color"], shade)
            calibrated = hsv_f.outputs["Color"]

            # Use the measured linear median as the pivot. Expand luminance
            # with a bounded S-curve, never a replacement palette. Require all
            # channels to be bright before protecting a near-white beard.
            luma = (.2126, .7152, .0722)
            pivot = float(np.dot(reference[:3], luma))
            white_guard = float(np.clip((min(reference[:3]) - .42) / .28, 0., 1.))
            contrast = .52 * config.facial_color_contrast * (1. - white_guard)
            if color_attr_name is not None and contrast > 0:
                width = max(.045, .80 * pivot)
                luminance = g.vector("DOT_PRODUCT", -470, 730, shade, luma)
                shoulder = _smooth_factor(g, luminance, pivot - width, pivot + width, -260, 730)
                expansion = g.math("MULTIPLY_ADD", -50, 730, shoulder, 2. * contrast, 1. - contrast)
                calibrated = g.vector("SCALE", 160, 430, calibrated, expansion)

            # Hash curve IDs rather than positions so pigment follows deformation.
            # A missing parent attribute or a legacy -1 row uses the sub-lock.
            # Round away RNA float32 noise so the V8 detents give exactly unit gain.
            variation = (min(1.12, 2.4 * config.color_variation)
                         * (round(config.facial_lock_variation, 7) / .65) * (1. - white_guard))
            tone = strand_random
            attrs = groom_obj.data.attributes
            if variation > 0 and ("lock_id" in attrs or "parent_lock_id" in attrs):
                def lock_noise(value, x, y, label):
                    noise = g.node("ShaderNodeTexWhiteNoise", x, y, label)
                    noise.noise_dimensions = '1D'
                    g.set(noise.inputs["W"], value)
                    return noise.outputs["Value"]

                lock = g.node("ShaderNodeAttribute", -2070, -75, "Facial sub-lock ID")
                lock.attribute_name = "lock_id" if "lock_id" in attrs else "parent_lock_id"
                sub = lock_noise(lock.outputs["Fac"], -1260, -75, "Stable sub-lock tone")
                macro = sub
                if "parent_lock_id" in attrs and "lock_id" in attrs:
                    parent = g.node("ShaderNodeAttribute", -2070, -365, "Facial macro-lock ID")
                    parent.attribute_name = "parent_lock_id"
                    parent_id = parent.outputs["Fac"]
                    missing = g.math("LESS_THAN", -1870, -365, parent_id, 0.)
                    legacy = g.math("MULTIPLY", -1670, -365, missing, lock.outputs["Fac"])
                    macro_id = g.math("MAXIMUM", -1470, -365, parent_id, legacy)
                    macro = lock_noise(macro_id, -1260, -365, "Stable macro-lock tone")
                macro_tone = g.math("MULTIPLY", -1040, -320, macro, .64)
                lock_tone = g.math("MULTIPLY_ADD", -735, -175, sub, .20, macro_tone)
                tone = g.math("MULTIPLY_ADD", -490, -75, strand_random, .16, lock_tone)
            brightness = g.math("MULTIPLY_ADD", -230, -75, tone, variation, 1. - .5 * variation)
            depth = 1.
            if "volume_depth" in groom_obj.data.attributes:
                channel = g.node("ShaderNodeAttribute", -960, -550, "Facial fiber depth")
                channel.attribute_name = "volume_depth"
                depth = g.math("POWER", -750, -550, channel.outputs["Fac"], 1.35)
            # Scale occlusion (1 - light), not albedo. Limit the deepest shadow
            # to 1.25x so even a zero-depth root retains a positive light floor.
            shadow = round(config.facial_crevice_shadow, 7)
            strength = shadow / .55 if shadow <= .55 else 1. + .25 * (shadow - .55) / .45
            depth_light = g.math("MULTIPLY_ADD", -540, -550, depth, .70 * strength, 1. - .76 * strength)
            ao_light = 1.
            if "inner_ao" in groom_obj.data.attributes:
                ao = g.node("ShaderNodeAttribute", -960, -845, "Facial root occlusion")
                ao.attribute_name = "inner_ao"
                ao_light = g.math("MULTIPLY_ADD", -540, -845, ao.outputs["Fac"], .72 * strength, 1. - .72 * strength)
            visibility = g.math("MULTIPLY", -310, -455, depth_light, ao_light)
            if white_guard > 0:
                # Preserve luminous white shafts above the coat without washing
                # out the packed root or the deeply occluded inter-lock notches.
                exposed = _smooth_factor(g, ao_light, .45, .94, -315, -845)
                recover = g.math("MULTIPLY", -100, -845, exposed, .94 * white_guard)
                lost = g.math("SUBTRACT", -100, -520, 1., visibility)
                visibility = g.math("MULTIPLY_ADD", 110, -520, lost, recover, visibility)
            gain = g.math("MULTIPLY", 5, -220, brightness, visibility)
            g.set(bsdf.inputs["Color"], g.vector("SCALE", 210, 70, calibrated, gain))
            material.diffuse_color = (*reference, 1.)
        else:
            variation = min(.44, config.color_variation)
            tone = strand_random
            if not facial:
                lock_amount = float(np.clip(config.hair_lock_variation, 0., 1.))
                if lock_amount < .25:
                    variation *= lock_amount / .25
                if lock_amount > .25 and "lock_id" in groom_obj.data.attributes:
                    lock = g.node("ShaderNodeAttribute", -860, -105, "Stable head hair lock ID")
                    lock.attribute_name = "lock_id"
                    noise = g.node("ShaderNodeTexWhiteNoise", -650, -110, "Lock-level tone")
                    noise.noise_dimensions = "1D"
                    g.set(noise.inputs["W"], lock.outputs["Fac"])
                    lock_mix = g.math("MULTIPLY_ADD", -430, -110, noise.outputs["Value"], .55,
                                      g.math("MULTIPLY", -650, -280, strand_random, .45))
                    blend = (lock_amount - .25) / .75
                    variation = min(.58, variation * (1. + .65 * blend))
                    tone = g.math("MULTIPLY_ADD", -210, -110, lock_mix, blend * .5,
                                  g.math("MULTIPLY", -430, -280, strand_random, 1. - blend * .5))
            brightness = g.math("MULTIPLY_ADD", -460, 70, tone, variation, 1. - .5 * variation)
            # Mesh albedo and Chiang's fiber reflectance are different quantities.
            # Modulate absorption without replacing the measured RGB or its gradients.
            ref_r, ref_g, ref_b = (float(reference[0]), float(reference[1]), float(reference[2]))
            ref_lum = 0.2126 * ref_r + 0.7152 * ref_g + 0.0722 * ref_b
            warm_blonde = (ref_r > 1.06 * ref_b) and (ref_g > 0.94 * ref_b) and (ref_lum > 0.12)
            pastel_pink_cool = (ref_r > 0.55) and (ref_b > 0.35) and (ref_lum > 0.25)
            # Clamp isolated dark UV-crease texels on bright ivory/blonde P2 hair (e.g. ex07 mid-shaft creases)
            # while leaving two-tone pink/indigo gradients (ex04/ex09) 100% untouched.
            if warm_blonde and ref_lum > 0.28 and min(ref_r, ref_g, ref_b) > 0.14:
                floor_node = g.node("ShaderNodeVectorMath", -440, 380, "Clamp dark UV crease texels")
                floor_node.operation = "MAXIMUM"
                g.set(floor_node.inputs[0], shade)
                floor_node.inputs[1].default_value = (0.28 * ref_r, 0.28 * ref_g, 0.28 * ref_b)
                shade = floor_node.outputs["Vector"]
            elif pastel_pink_cool:
                if min(ref_r, ref_g, ref_b) > 0.22:
                    floor_node = g.node("ShaderNodeVectorMath", -565, 380, "Clamp dark UV crease texels (pastel)")
                    floor_node.operation = "MAXIMUM"
                    g.set(floor_node.inputs[0], shade)
                    floor_node.inputs[1].default_value = (0.28 * ref_r, 0.22 * ref_g, 0.25 * ref_b)
                    shade = floor_node.outputs["Vector"]
                # Preserve vivid sakura-pink & galaxy-indigo saturation under Chiang multi-scatter
                hsv_p2 = g.node("ShaderNodeHueSaturation", -440, 380, "P2 Pastel Hue-Preserving Saturation")
                hsv_p2.inputs["Hue"].default_value = 0.5
                hsv_p2.inputs["Saturation"].default_value = 1.24
                hsv_p2.inputs["Value"].default_value = 1.0
                g.set(hsv_p2.inputs["Color"], shade)
                shade = hsv_p2.outputs["Color"]
            # Calibrate bright source albedos while keeping shadowed fibers absorptive.
            bright_lift = float(np.clip((ref_lum - .08) / .36, 0., 1.))
            base_abs = .105 + .107 * bright_lift
            depth_gain = .140 + .224 * bright_lift
            if not facial:
                root_shadow_gain = 1. + (config.hair_root_shadow - .50) * .9
                depth_gain *= root_shadow_gain
            cav_mask, height, head_radius, crown = ((0., 0., 1., 0.) if facial else
                                                   _native_cavity_mask(g, groom_obj))
            depth = 1.
            if "volume_depth" in groom_obj.data.attributes:
                channel = g.node("ShaderNodeAttribute", -865, -535, "Fiber depth")
                channel.attribute_name = "volume_depth"
                raw_depth = channel.outputs["Fac"]
                outer_canopy = _smooth_factor(g, raw_depth, .52, .88, -660, -910)
                cav_mask = g.math("MULTIPLY", 680, -1010, cav_mask, g.math("SUBTRACT", -435, -910, 1., outer_canopy))
                depth = raw_depth
                unexposed = g.math("SUBTRACT", -660, -530, 1., depth)
                depth_fill = g.math("MULTIPLY_ADD", -660, -720, crown, .18, .08)
                depth = g.math("MULTIPLY_ADD", -430, -470, unexposed, depth_fill, depth)
            depth = g.math("POWER", -205, -720, depth, 1.45)
            absorption = g.math("MULTIPLY_ADD", -220, -450, depth, depth_gain, base_abs)
            if "inner_ao" in groom_obj.data.attributes:
                ao = g.node("ShaderNodeAttribute", -865, -295, "Interior occlusion")
                ao.attribute_name = "inner_ao"
                occlusion = g.math("SUBTRACT", -660, -310, 1., ao.outputs["Fac"])
                recovery = g.math("MULTIPLY_ADD", -435, -700, crown, .58, -.70)
                visibility = g.math("MULTIPLY_ADD", -220, -245, occlusion, recovery, 1.)
                absorption = g.math("MULTIPLY", 0, -195, absorption, visibility)
            vault = _smooth_factor(g, height, -1.45 * head_radius, -.45 * head_radius, 15, -1500)
            shadow = g.math("MULTIPLY_ADD", 210, -1530, vault, -.08, -.90)
            shade_cavity = g.math("MULTIPLY_ADD", 425, -1450, cav_mask, shadow, 1.)
            reflectance = g.math("MULTIPLY", 190, 35, brightness, absorption)
            tint = g.vector("SCALE", 635, 225, shade, g.math("MULTIPLY", 425, 35, reflectance, shade_cavity))
            if not facial and config.hair_saturation != 1.0:
                sat = g.node("ShaderNodeHueSaturation", 420, 460, "Live source hair saturation")
                sat.inputs["Hue"].default_value = .5
                sat.inputs["Saturation"].default_value = config.hair_saturation
                sat.inputs["Value"].default_value = 1.
                g.set(sat.inputs["Color"], tint)
                tint = sat.outputs["Color"]
            if not facial and config.hair_color_contrast != .50 and color_attr_name is not None:
                pivot = float(np.dot(reference[:3], (.2126, .7152, .0722)))
                guard = (ref_lum > .28 and warm_blonde) or pastel_pink_cool
                if not guard:
                    luma = g.vector("DOT_PRODUCT", 430, 700, shade, (.2126, .7152, .0722))
                    gain = g.math("MAXIMUM", 755, 700,
                                  g.math("MULTIPLY_ADD", 650, 700, luma, (config.hair_color_contrast - .5) * 1.6,
                                         1. - pivot * (config.hair_color_contrast - .5) * 1.6),
                                  .25)
                    tint = g.vector("SCALE", 860, 440, tint, gain)
            g.set(bsdf.inputs["Color"], tint)
            material.diffuse_color = (*reference, 1.)
    elif mode == "OMBRE":
        def _ramp(stops, fac, x, y, label):
            rnode = g.node("ShaderNodeValToRGB", x, y, label)
            rnode.color_ramp.interpolation = "EASE"
            els = rnode.color_ramp.elements
            els[0].position, els[0].color = stops[0][0], _srgb(stops[0][1])
            els[1].position, els[1].color = stops[-1][0], _srgb(stops[-1][1])
            for pos_s, code_s in stops[1:-1]:
                els.new(pos_s).color = _srgb(code_s)
            g.set(rnode.inputs[0], fac)
            return rnode.outputs["Color"]

        shift = g.math("MULTIPLY_ADD", -740, -125, info.outputs["Random"], .14 * config.color_variation,
                       -.07 * config.color_variation)
        progress = g.math("ADD", -525, 170, factor, shift)
        progress.node.use_clamp = True
        s0 = max(.15, min(.80, config.ombre_start))
        s1 = min(.98, s0 + config.ombre_softness)
        dark_stops = ((0., "0B0809"), (.38, "120C0E"), (s0, "1D1213"), (.5 * (s0 + s1), "361815"), (1., "58241D"))
        honey_stops = ((0., "0B0809"), (.38, "120C0E"), (s0, "1D1213"), (s0 + .28 * (s1 - s0), "6A2D18"),
                       (s0 + .62 * (s1 - s0), "CC661A"), (s1, "F29D2B"), (1., "FFCA58"))
        ramp_dark = _ramp(dark_stops, progress, -250, 290, "Upper espresso")
        ramp_honey = _ramp(honey_stops, progress, -250, -30, "Honey ombre")
        honey_fac = _smooth_factor(g, factor, .68, .91, -250, -300)
        shade = _mix_color(g, honey_fac, ramp_dark, ramp_honey, 90, 180, "Espresso to honey blend")
        bright = g.math("MULTIPLY_ADD", 90, -110, info.outputs["Random"], .36 * config.color_variation,
                        1. - .18 * config.color_variation)
        shaded = g.vector("SCALE", 265, 180, shade, bright)
        g.set(bsdf.inputs["Color"], cavity_tint(shaded, _srgb("090607")))
        material.diffuse_color = (.24, .145, .109, 1.)
    elif mode == "GOLDEN_CHAMPAGNE":
        random = info.outputs["Random"]
        fleck = g.math("MULTIPLY_ADD", -755, -150, random, .42 * config.color_variation,
                       -.21 * config.color_variation)
        progress = g.math("ADD", -545, 220, factor, fleck)
        end = min(1., config.ombre_start + config.ombre_softness)
        transition = _smooth_factor(g, progress, config.ombre_start, end, -350, 240)
        root = _mix_color(g, random, _srgb("B27B49"), _srgb("CA9A66"), -535, -120, "Honey root grain")
        shade = _mix_color(g, transition, root, _srgb("E0B47F"), -120, 270, "Champagne lengths")
        glint = g.math("MULTIPLY_ADD", -300, -115, random, 1.5 * config.color_variation,
                       1. - .75 * config.color_variation)
        shade = g.vector("SCALE", 60, 260, shade, glint)
        if "volume_depth" in groom_obj.data.attributes:
            depth = g.node("ShaderNodeAttribute", -760, -360, "Fiber depth in the ribbon")
            depth.attribute_name = "volume_depth"
            light = _smooth_factor(g, depth.outputs["Fac"], .12, .88, -500, -350)
            honey = g.vector("MULTIPLY", -90, -285, shade, (.62, .48, .33))
            shade = _mix_color(g, light, honey, shade, 245, -140, "Honey inner absorption")
        g.set(bsdf.inputs["Color"], cavity_tint(shade, _srgb("836140")))
        material.diffuse_color = _srgb("D7AF7B")
    elif mode == "SAPPHIRE_BLUE":
        cascade = "volume_depth" in groom_obj.data.attributes
        palette = ("15275F", "2B4DA2", "87C5F6") if cascade else ("233D88", "385FB3", "8ECBF8")
        root, cobalt, cyan = map(_srgb, palette)
        random = info.outputs["Random"]
        sheen = g.math("MULTIPLY", -760, -375, random, config.color_variation)
        middle = _mix_color(g, sheen, cobalt, _srgb("426CD2" if cascade else "538FE0"),
                            -285, -330, "Sapphire mid-lengths")
        shift = g.math("MULTIPLY_ADD", -760, -90, random, .16 * config.color_variation, -.08 * config.color_variation)
        progress = g.math("ADD", -545, 150, factor, shift)
        start = config.ombre_start
        mid_f = _smooth_factor(g, progress, 0., start, -330, 260)
        end = min(1., start + config.ombre_softness)
        end_f = _smooth_factor(g, progress, start + .40 * (end-start), end, -330, 0)
        flash = _smooth_factor(g, progress, min(.98, end), 1., -545, -560)
        ice = g.math("MULTIPLY", -330, -560, flash, sheen)
        tip = _mix_color(g, ice, cyan, _srgb("C1E9FF"), -100, -465, "Ice on the very ends")
        mid = _mix_color(g, mid_f, root, middle, -100, 270, "Midnight to cobalt")
        shade = _mix_color(g, end_f, mid, tip, 115, 190, "Sapphire to cerulean")
        if cascade:
            # The deeper fibers absorb more light without extinguishing the
            # surface cuticle highlights. Keep lumen variation independent of hue.
            depth = g.node("ShaderNodeAttribute", -760, -1280, "Radial fiber depth")
            depth.attribute_name = "volume_depth"
            depth_mix = g.node("ShaderNodeMapRange", -530, -1320, "Midnight lining to exposed sapphire")
            g.set(depth_mix.inputs["Value"], depth.outputs["Fac"])
            for name, value in (("From Min", .15), ("From Max", .88), ("To Min", .65), ("To Max", 1.04)):
                depth_mix.inputs[name].default_value = value
            depth_mix.clamp = True
            value_key = g.math("FRACT", -320, -1150, g.math("MULTIPLY_ADD", -520, -1150, random, 11.718, .39))
            variation = min(.36, .94 * config.color_variation)
            bright = g.math("MULTIPLY_ADD", -130, -1150, value_key, variation, 1. - .5 * variation)
            absorb = g.math("MULTIPLY", 75, -1150, bright, depth_mix.outputs["Result"])
            shade = g.vector("SCALE", 310, -160, shade, absorb)
        lining_shadow = _srgb("0A1436" if cascade else "0D1942")
        g.set(bsdf.inputs["Color"], cavity_tint(shade, lining_shadow))
        material.diffuse_color = cobalt
    else:
        root, middle, tip = ((*color, 1.) for color in (config.root_color, config.mid_color, config.tip_color))
        start = config.ombre_start
        end = min(1., start + config.ombre_softness)
        shift = g.math("MULTIPLY_ADD", -740, -125, info.outputs["Random"], .20 * config.color_variation,
                       -.10 * config.color_variation)
        progress = g.math("ADD", -525, 170, factor, shift)
        mid_f = _smooth_factor(g, progress, 0., start, -305, 230)
        tip_f = _smooth_factor(g, progress, start, end, -305, -145)
        mid = _mix_color(g, mid_f, root, middle, -80, 240, "Root to mid")
        shade = _mix_color(g, tip_f, mid, tip, 160, 170, "Mid to tip")
        dark = (*(0.10 * c for c in config.root_color), 1.)
        g.set(bsdf.inputs["Color"], cavity_tint(shade, dark))
        material.diffuse_color = middle

    g.set(g.node("ShaderNodeOutputMaterial", 795, 180).inputs["Surface"],
          bsdf.outputs[0])
    groom_obj.color = material.diffuse_color
    if not facial and groom_obj.get(_GROOM):
        ensure_matte_scalp(groom_obj, feathered_root_cap=bool(getattr(config, "under_scalp_root_cap", False)))
    return material


def _collection(scene, name, created=None):
    for collection in scene.collection.children_recursive:
        if collection.name == name or collection.get("any_hair_collection") == name:
            return collection
    collection = bpy.data.collections.new(name)
    collection["any_hair_collection"] = name
    if created is not None:
        collection[_OWNED] = True
        created.append((bpy.data.collections, collection))
    scene.collection.children.link(collection)
    return collection


def _remove_owned(ids):
    # Object and geometry users go away before their node groups and materials.
    for registry, block in ids:
        if block.users == 0 and block.get(_OWNED):
            registry.remove(block)


def _remove_generated(objects):
    geometries, dependencies = {}, {}
    for obj in objects:
        data = obj.data
        registry = bpy.data.hair_curves if obj.type == "CURVES" else bpy.data.meshes
        geometries[data] = registry
        for material in data.materials:
            if material is not None:
                dependencies[material] = bpy.data.materials
        for mod in obj.modifiers:
            if mod.type == "NODES" and mod.node_group is not None:
                dependencies[mod.node_group] = bpy.data.node_groups
        bpy.data.objects.remove(obj, do_unlink=True)
    _remove_owned((registry, block) for block, registry in (*geometries.items(), *dependencies.items()))


def is_render_groom(obj):
    return obj is not None and obj.type == "CURVES" and obj.get(_GROOM, False) and not is_guide_groom(obj)


def is_guide_groom(obj):
    return obj is not None and obj.type == "CURVES" and obj.get(_GUIDES, False)


def find_groom_guides(groom):
    guide = groom.get(_GUIDES_LINK) if is_render_groom(groom) else None
    if is_guide_groom(guide) and guide.parent == groom.parent and guide.data.surface == groom.data.surface:
        return guide
    return None


def attach_scalp_shrinkwrap(scalp_obj, head_obj, offset_mm=.5) -> None:
    # Nearest-surface Shrinkwrap measures offset in the target's local frame.
    linear = np.array(head_obj.matrix_world.to_3x3(), dtype=np.float64)
    scale = float(np.linalg.svd(linear, compute_uv=False)[0])
    if abs(np.linalg.det(linear)) <= 1e-20:
        raise ValueError("Shrinkwrap requires a nonsingular head transform")

    # A fitted groom's millimetre already includes the native scale calibration.
    # Legacy/unfitted caps only have the scene's physical unit conversion.
    mm_world = scalp_obj.get("groom_mm_world")
    if mm_world is None:
        units = bpy.context.scene.unit_settings.scale_length
        if not np.isfinite(units) or units <= 0:
            raise ValueError("Scene scale must be finite and positive")
        mm_world = .001 / units
    if not np.isfinite(mm_world) or mm_world <= 0:
        raise ValueError("Invalid fitted groom millimetre scale")

    # OUTSIDE alone only pushes outward; a scale-free constraint carries the groom with rigid head motion.
    follow = scalp_obj.constraints.get(_HEAD_FOLLOW)
    if follow is None:
        follow = scalp_obj.constraints.new("CHILD_OF")
        follow.name = _HEAD_FOLLOW
        follow.use_scale_x = follow.use_scale_y = follow.use_scale_z = False
    if follow.target != head_obj:
        follow.target = head_obj
        follow.set_inverse_pending = True

    mod = scalp_obj.modifiers.get(_BIND)
    if mod is None:
        mod = scalp_obj.modifiers.new(_BIND, "SHRINKWRAP")
    mod.target = head_obj
    mod.wrap_method = "NEAREST_SURFACEPOINT"
    # Do not pull an already collision-fitted cap inward and invalidate its rest clearance.
    mod.wrap_mode = "OUTSIDE" if scalp_obj.get("any_hair_fitted_head") == head_obj else "OUTSIDE_SURFACE"
    mod.offset = offset_mm * mm_world / scale


def _compute_root_cap_edge_fade(mesh) -> np.ndarray:
    """Compute smoothstep alpha fade (0 at open hairline perimeter, 1 inside crown)."""
    import heapq
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return np.zeros(0, dtype=np.float32)
    coords = np.empty((n_verts, 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", coords.ravel())
    edge_counts: dict[tuple[int, int], int] = {}
    for poly in mesh.polygons:
        verts = poly.vertices
        m = len(verts)
        for i in range(m):
            a, b = int(verts[i]), int(verts[(i + 1) % m])
            key = (a, b) if a < b else (b, a)
            edge_counts[key] = edge_counts.get(key, 0) + 1
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_verts)]
    boundary: set[int] = set()
    for (a, b), count in edge_counts.items():
        length = float(np.linalg.norm(coords[a] - coords[b]))
        adj[a].append((b, length))
        adj[b].append((a, length))
        if count == 1:
            boundary.add(a)
            boundary.add(b)
    if not boundary:
        return np.ones(n_verts, dtype=np.float32)
    dist = np.full(n_verts, np.inf, dtype=np.float64)
    heap: list[tuple[float, int]] = []
    for v in boundary:
        dist[v] = 0.0
        heapq.heappush(heap, (0.0, v))
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    finite = dist[np.isfinite(dist)]
    span = float(np.linalg.norm(coords.max(axis=0) - coords.min(axis=0)))
    feather_width = max(1e-4, min(0.28 * span, float(finite.max()) * 0.55 if finite.size else 1e-4))
    t = np.clip(np.where(np.isfinite(dist), dist, feather_width) / feather_width, 0.0, 1.0)
    # Standard Hermite smoothstep: strictly 0 on the hairline boundary, 1 inside the crown.
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def ensure_matte_scalp(groom, created=None, *, render_visible: bool | None = None,
                       feathered_root_cap: bool | None = None):
    """Render the same surface mesh that owns the UV attachment."""
    scalp = groom.data.surface
    if scalp is None or scalp.type != 'MESH' or not scalp.get(_SCALP):
        return
    if groom.get(GROOM_MODE_KEY) == 'FACIAL':
        scalp.hide_viewport = scalp.hide_render = True
        return
    fitted_head = scalp.get("any_hair_fitted_head") is not None
    use_feathered = bool(feathered_root_cap) and fitted_head
    needs_material = not scalp.data.materials
    prev_feathered = bool(scalp.get("any_hair_feathered_root_cap", False))
    if needs_material or (feathered_root_cap is not None and prev_feathered != use_feathered):
        if needs_material:
            material = bpy.data.materials.new(_SCALP_MATERIAL)
            if created is not None:
                created.append((bpy.data.materials, material))
            scalp.data.materials.append(material)
        else:
            material = scalp.data.materials[0]
        hair_mat = next((mat for mat in groom.data.materials if mat is not None), None)
        rgb = hair_mat.diffuse_color[:3] if hair_mat else (0.10, 0.055, 0.036)
        # The displayed swatch can be a saturated UI placeholder on a textured
        # groom. Keep the cap in the root-shadow range and retain a little hue.
        luminance = sum(channel * weight for channel, weight in zip(rgb, (.2126, .7152, .0722)))
        value = max(.008, min(.026, luminance * .11))
        peak = max(max(rgb), 1.e-6)
        color = (*(value * (.72 + .28 * channel / peak) for channel in rgb), 1.0)
        material.diffuse_color = color
        material.use_nodes = True
        tree = material.node_tree
        tree.nodes.clear()
        g = _Graph(tree)
        shader = g.node("ShaderNodeBsdfPrincipled", 120, 0, "Matte Scalp")
        shader.inputs['Base Color'].default_value = color
        shader.inputs['Roughness'].default_value = .92
        shader.inputs['Specular IOR Level'].default_value = .08
        if use_feathered:
            fade = _compute_root_cap_edge_fade(scalp.data)
            native_bridge._attribute(scalp.data, "root_cap_edge_fade", "POINT", "FLOAT", fade)
            attr = g.node("ShaderNodeAttribute", -360, -140, "Hairline edge fade")
            attr.attribute_name = "root_cap_edge_fade"
            alpha = g.math("MULTIPLY", -120, -140, attr.outputs["Fac"], .88)
            g.set(shader.inputs['Alpha'], alpha)
        elif not fitted_head:
            # Keep the helper scalp render-enabled for legacy scene contracts,
            # but make an auto proxy with no fitted head fully transparent. It
            # has no trustworthy hairline and must never become a black visor.
            shader.inputs['Alpha'].default_value = 0.0
            try:
                material.surface_render_method = 'DITHERED'
            except (AttributeError, TypeError, ValueError):
                pass
        g.set(g.node("ShaderNodeOutputMaterial", 420, 0).inputs["Surface"], shader.outputs["BSDF"])
        scalp.data.polygons.foreach_set('use_smooth', [True] * len(scalp.data.polygons))
        scalp["any_hair_feathered_root_cap"] = use_feathered
    if render_visible is None:
        render_visible = (not fitted_head) or bool(scalp.get("any_hair_feathered_root_cap", False))
    scalp.hide_render = not bool(render_visible)


_STUDIO_BACKGROUND = _srgb("787B7F")


def setup_studio_lighting(context, target_obj) -> str:
    scene = context.scene
    collection = _collection(scene, "AnyHair | Preview Studio")
    for obj in list(collection.objects):
        if obj.get(_OWNED):
            data = obj.data
            registry = {"CAMERA": bpy.data.cameras, "LIGHT": bpy.data.lights, "MESH": bpy.data.meshes}[obj.type]
            materials = [(bpy.data.materials, m) for m in data.materials if m is not None] if obj.type == "MESH" else []
            bpy.data.objects.remove(obj, do_unlink=True)
            _remove_owned([(registry, data), *materials])

    depsgraph = context.evaluated_depsgraph_get()
    target = target_obj.evaluated_get(depsgraph)
    world = target.matrix_world.copy()
    subjects = [target]
    groom = target_obj.get(_GROOM)
    updo = "updo_bun_center" in target_obj
    scalp = target_obj.data.surface if groom else None
    if groom:
        ensure_matte_scalp(target_obj)
    if groom:
        subjects.extend(o.evaluated_get(depsgraph) for o in scalp.children if o.get(_ACCESSORY))
    frame = world.to_quaternion() if groom else Matrix.Identity(3).to_quaternion()
    views = (("Front", (1., 0., 0.)), ("Three Quarter", (1., 1., .14)),
             ("Side", (0., 1., 0.)), ("Back", (-1., 0., 0.)))
    rotations = [(-(frame @ Vector(v))).to_track_quat("-Z", "Y") for _, v in views]
    projection = np.column_stack((np.eye(3), *(np.asarray(q.to_matrix()) for q in rotations)))
    lo, hi = np.full(projection.shape[1], np.inf), np.full(projection.shape[1], -np.inf)
    for obj in subjects:
        data = obj.data.position_data if obj.type == "CURVES" else obj.data.vertices
        xyz = np.empty((len(data), 3), np.float32)
        data.foreach_get("vector" if obj.type == "CURVES" else "co", xyz.ravel())
        transform = np.asarray(obj.matrix_world, dtype=np.float64)
        basis = transform[:3, :3].T @ projection
        offset = transform[:3, 3] @ projection
        for batch in np.array_split(xyz, max(1, (len(xyz) + 65535) // 65536)):
            points = batch @ basis + offset
            lo, hi = np.minimum(lo, points.min(axis=0)), np.maximum(hi, points.max(axis=0))
    center = Vector((lo[:3] + hi[:3]) * .5)
    size = float((hi[:3] - lo[:3]).max())
    if not size > 0.:
        raise ValueError("A preview studio needs a target with nonzero bounds")

    def place(data, position):
        data[_OWNED] = True
        obj = bpy.data.objects.new(data.name, data)
        obj[_OWNED] = True
        collection.objects.link(obj)
        obj.location = center + frame @ (size * Vector(position))
        obj.rotation_euler = (center - obj.location).to_track_quat("-Z", "Y").to_euler()
        return obj

    for i, ((name, position), orientation) in enumerate(zip(views, rotations)):
        camera = bpy.data.cameras.new(f"Groom Camera | {name}")
        camera.type = "ORTHO"
        camera.clip_start, camera.clip_end = max(1e-5, .007 * size), max(30., 30. * size)
        obj = place(camera, 3. * Vector(position).normalized())
        sl = slice(3*i + 3, 3*i + 6)
        cx, cy, cz = (lo[sl] + hi[sl]) * .5
        span_x, span_y, _ = hi[sl] - lo[sl]
        obj.rotation_euler = orientation.to_euler()
        obj.location = orientation @ Vector((cx, cy, cz + 3.*size))
        vertical = span_y >= span_x
        camera.sensor_fit = "VERTICAL" if vertical else "HORIZONTAL"
        # The fitted axis has full ortho_scale; the other axis changes with render aspect.
        fixed, other = (span_y, span_x) if vertical else (span_x, span_y)
        camera.ortho_scale = 1.12 * fixed
        aspect = "h*py/(w*px)" if vertical else "w*px/(h*py)"
        driver = camera.driver_add("ortho_scale").driver
        for name, prop in (("w", "resolution_x"), ("h", "resolution_y"),
                           ("px", "pixel_aspect_x"), ("py", "pixel_aspect_y")):
            var = driver.variables.new()
            var.name = name
            var.targets[0].id_type = "SCENE"
            var.targets[0].id = scene
            var.targets[0].data_path = "render." + prop
        driver.expression = f"1.12*max({fixed:.12g},{other:.12g}*{aspect})"
        if name == "Three Quarter":
            scene.camera = obj
    lights = (
        ("Key", (1.70, -1.40, 2.25), 175., 1.65, (1., .98, .96)),
        ("Fill", (1.30, 1.85, .25), 95., 1.60, (.93, .96, 1.)),
        ("Back", (-1.90, 1.52, 1.28), 145., 1.45, (.98, .99, 1.)),
        ("Rim", (-.95, -1.52, 1.68), 115., 1.15, (.98, .99, 1.)),
    )
    if updo:
        lights = (
            ("Key", (1.70, -1.40, 2.25), 148., 1.72, (1., .925, .87)),
            ("Fill", (1.30, 1.85, .25), 88., 1.88, (.96, .97, 1.)),
            ("Back", (-1.90, 1.52, 1.28), 120., 1.70, (1., .965, .948)),
            ("Rim", (-.95, -1.52, 1.68), 91., 1.30, (1., .98, .975)),
            ("Bounce", (1.56, .21, -.92), 33., 2.1, (1., .94, .90)),
        )
    for name, position, energy, width, color in lights:
        light = bpy.data.lights.new(f"Groom Light | {name}", "AREA")
        light.energy, light.size, light.color = energy * size**2, width * size, color
        light_obj = place(light, position)
        light_obj.visible_camera = False
    if scene.world is None or not scene.world.get(_OWNED) or scene.world.users > 1:
        scene.world = bpy.data.worlds.new("Groom Studio World")
        scene.world[_OWNED] = True
    scene.world.use_nodes = True
    wtree = scene.world.node_tree
    wtree.nodes.clear()
    wg = _Graph(wtree)
    lpath = wg.node("ShaderNodeLightPath", -480, 220)
    amb = wg.node("ShaderNodeBackground", -460, 20, "Low ambient")
    amb.inputs[0].default_value = _srgb("989EA5")
    amb.inputs[1].default_value = .16 if updo else .08
    cam_bg = wg.node("ShaderNodeBackground", -460, -160, "Neutral backdrop")
    cam_bg.inputs[0].default_value = _STUDIO_BACKGROUND
    cam_bg.inputs[1].default_value = 1.0
    wmix = wg.node("ShaderNodeMixShader", -120, 120)
    wg.set(wmix.inputs[0], lpath.outputs["Is Camera Ray"])
    wg.set(wmix.inputs[1], amb.outputs[0])
    wg.set(wmix.inputs[2], cam_bg.outputs[0])
    wg.set(wg.node("ShaderNodeOutputWorld", 140, 120).inputs["Surface"], wmix.outputs[0])
    scene.render.engine = "CYCLES"
    scene.render.film_transparent = False
    if hasattr(scene, "cycles"):
        # Use Cycles GPU rendering automatically when the user has a GPU compute
        # backend enabled in Blender's Cycles preferences.
        try:
            cycles_addon = context.preferences.addons.get("cycles") if context and hasattr(context, "preferences") else None
            cprefs = getattr(cycles_addon, "preferences", None)
            if cprefs is not None and getattr(cprefs, "compute_device_type", "NONE") not in {"NONE", ""}:
                if any(getattr(dev, "use", False) and getattr(dev, "type", "CPU") != "CPU"
                       for dev in getattr(cprefs, "devices", ())):
                    scene.cycles.device = "GPU"
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError) as exc:
            logging.getLogger(__name__).warning("Could not select the Cycles GPU device. Keeping the current device (%s)", exc)
        # Multi-scatter hair (especially blonde/pastel) needs sufficient bounce depth
        # so Cycles Chiang/Huang TT/TRT lobes do not starve into chalky grey.
        scene.cycles.max_bounces = max(int(scene.cycles.max_bounces), 24)
        scene.cycles.transmission_bounces = max(int(scene.cycles.transmission_bounces), 24)
        scene.cycles.transparent_max_bounces = max(int(scene.cycles.transparent_max_bounces), 24)
    if hasattr(scene, "cycles_curves"):
        scene.cycles_curves.shape = "THICK"
    scene.view_settings.view_transform = "AgX"
    return collection.name


def _loop_triangle_table(mesh):
    mesh.calc_loop_triangles()
    read = native_bridge._read
    triangles = mesh.loop_triangles
    return (read(triangles, 'vertices', 3, np.int32), read(triangles, 'loops', 3, np.int32),
            read(triangles, 'polygon_index', 1, np.int32).ravel())


def _direct_binding(context, surface, out, stats):
    """Resolve emitted chart faces/corners to the original Blender loop triangles."""
    snapshot = out.scalp_binding
    mapping = np.asarray(stats['explicit_scalp_face_map'], dtype=np.int64)
    face_count = len(snapshot.eval_tri_verts)
    if (mapping.shape != (out.scalp.triangle_count, 4) or not len(mapping) or
            np.any((mapping[:, 0] < 0) | (mapping[:, 0] >= face_count)) or
            np.any(np.sort(mapping[:, 1:], axis=1) != (0, 1, 2))):
        raise RuntimeError('Native explicit scalp returned an invalid triangle/corner map')
    selected = mapping[:, 0]
    authored = surface.data
    mesh_layer = authored.uv_layers.get(snapshot.uv_layer_name) if snapshot.uv_layer_name is not None else None
    if snapshot.uv_layer_name is not None and mesh_layer is None:
        raise ValueError(f'{surface.name}: the binding UV layer {snapshot.uv_layer_name!r} must exist on the original mesh')
    vertex_ids, loops, polygons = _loop_triangle_table(authored)
    expected_vertices, expected_loops = snapshot.eval_tri_verts, snapshot.eval_tri_loops
    if snapshot.reflected:
        expected_vertices, expected_loops = expected_vertices[:, ::-1], expected_loops[:, ::-1]
    if (len(authored.vertices) != snapshot.eval_vertex_count or
            not np.array_equal(vertex_ids, expected_vertices) or not np.array_equal(loops, expected_loops) or
            not np.array_equal(polygons, snapshot.eval_tri_polygons)):
        raise ValueError(f'{surface.name}: modifiers changed binding triangle topology or corner order. '
                         'Apply topology changes before grooming.')
    authored_uv = None
    if mesh_layer is not None:
        authored_uv = native_bridge._read(mesh_layer.uv, 'vector', 2, np.float32)
        expected_uv = snapshot.eval_tri_uv[selected]
        if snapshot.reflected:
            expected_uv = expected_uv[:, ::-1]
        if not np.array_equal(authored_uv[loops[selected]], expected_uv):
            raise ValueError(f'{surface.name}: modifiers changed the selected binding UVs. Apply the UV changes first.')

    evaluated = surface.evaluated_get(context.evaluated_depsgraph_get())
    world = np.array(evaluated.matrix_world, dtype=np.float64)
    # Curves and their pin rest data share the solver's translated frame.
    world[:3, 3] -= np.asarray(getattr(out, 'origin', (0.0, 0.0, 0.0)), dtype=np.float64)
    xyz = native_bridge._read(evaluated.data.vertices, 'co', 3, np.float32)
    pins = native_bridge._view(out.curves.root_triangle, out.curve_count).ravel()
    weights = native_bridge._view(out.curves.root_barycentric, out.curve_count, 3)
    pinned = pins != -1
    guide_count = out.stats.guide_curve_count
    if (not np.all(pinned[:guide_count]) or np.any(pins[pinned] < 0) or np.any(pins[pinned] >= len(mapping)) or
            np.any(weights[pinned] < 0.) or not np.allclose(weights[pinned].sum(axis=1), 1., atol=1e-6, rtol=0.)):
        raise RuntimeError('Native explicit scalp returned invalid root pins')
    input_tri = np.full(out.curve_count, -1, np.int32)
    input_tri[pinned] = selected[pins[pinned]]
    corner_order = mapping[pins[pinned], 1:]
    if snapshot.reflected:
        corner_order = 2 - corner_order
    bary = np.zeros_like(weights)
    bary[np.flatnonzero(pinned)[:, None], corner_order] = weights[pinned]
    offsets = native_bridge._view(out.curves.offsets, out.curve_count + 1).ravel()
    positions = native_bridge._view(out.points.positions_xyz, out.point_count, 3)
    solved_roots = positions[offsets[:-1][pinned]]
    uv = native_bridge._view(out.curves.root_uv, out.curve_count, 2)
    # Check the bind pose against the exact solved output before publishing it.
    skin = xyz[vertex_ids[input_tri[pinned]]] @ world[:3, :3].T + world[:3, 3]
    seated = np.einsum('ij,ijk->ik', bary[pinned], skin)
    pin_uv = None
    if authored_uv is not None:
        expected_root_uv = np.einsum('ij,ijk->ik', bary[pinned], authored_uv[loops[input_tri[pinned]]])
    else:
        chart_tri = native_bridge._view(out.scalp.triangle_indices, out.scalp.triangle_count, 3)
        chart_uv = native_bridge._view(out.scalp.vertex_uv, out.scalp.vertex_count, 2)
        native_corners = chart_uv[chart_tri[pins[pinned]]]
        pin_uv = np.zeros((out.curve_count, 3, 2), np.float32)
        pin_uv[np.flatnonzero(pinned)[:, None], corner_order] = native_corners
        expected_root_uv = np.einsum('ij,ijk->ik', bary[pinned], pin_uv[pinned])
    if (not np.allclose(seated, solved_roots, atol=2e-7, rtol=3e-7) or
            not np.allclose(expected_root_uv, uv[pinned], atol=2e-6, rtol=2e-7)):
        raise ValueError(f'{surface.name}: binding mesh or UVs no longer match the solved scalp pins')

    # Attached details keep their no-pin sentinel. Transport them using their
    # guide's triangle and weights so the attachment survives head motion.
    driver = np.arange(out.curve_count)
    driver[~pinned] = native_bridge._view(out.curves.guide_curve_index, out.curve_count).ravel()[~pinned]
    if np.any((driver[~pinned] < 0) | (driver[~pinned] >= guide_count)):
        raise RuntimeError('Native attached detail has no valid driving guide')
    transport = bary[driver]
    vertices = vertex_ids[input_tri[driver]]
    skin = xyz[vertices] @ world[:3, :3].T + world[:3, 3]
    root = np.einsum('ij,ijk->ik', transport, skin)
    edge = skin[:, 1] - skin[:, 0]
    normal = np.cross(edge, skin[:, 2] - skin[:, 0])
    edge_length = np.linalg.norm(edge, axis=1)
    area = np.linalg.norm(normal, axis=1)
    if np.any(edge_length <= 0.) or np.any(area <= 0.):
        raise ValueError(f'{surface.name}: a binding triangle collapsed in the evaluated pose')
    edge /= edge_length[:, None]
    normal /= area[:, None]
    # Compute inv(surface_world) @ Translation(origin) without subtracting
    # large translations in Blender's float32 matrix arithmetic.
    parent_inverse = Matrix(np.linalg.inv(world).tolist())
    return parent_inverse, input_tri, bary, vertices, transport, root, edge, normal, pin_uv


def _write_direct_binding(obj, surface, uv_layer, binding, selection):
    parent_inverse, triangles, bary, vertices, transport, root, edge, normal, pin_uv = binding
    # Keep rebased coordinates, radii and direction fields in bind-world axes.
    # Parenting contributes exactly the delta from the binding object's pose.
    obj.parent = surface
    obj.matrix_parent_inverse = parent_inverse
    obj.data.surface, obj.data.surface_uv_map = surface, uv_layer or ""
    obj[_DIRECT_BINDING] = True
    attributes = obj.data.attributes
    attributes['xpbd_root_triangle'].data.foreach_set('value', triangles[selection].ravel())
    attributes['xpbd_root_barycentric'].data.foreach_set('vector', bary[selection].ravel())
    for index in range(3):
        native_bridge._attribute(obj.data, f'any_hair_bind_vertex_{index}', 'CURVE', 'INT', vertices[selection, index])
        if pin_uv is not None:
            native_bridge._attribute(obj.data, f'{FACIAL_BIND_UV_PREFIX}{index}', 'CURVE', 'FLOAT2',
                                     pin_uv[selection, index])
    for name, values in (('weights', transport), ('root', root), ('edge', edge), ('normal', normal)):
        native_bridge._attribute(obj.data, f'any_hair_bind_{name}', 'CURVE', 'FLOAT_VECTOR',
                                 values[selection].astype(np.float32))


def _add_direct_surface_deform(groom, guide, surface, created):
    # Read the evaluated triangles in surface-local space. The shared parent
    # already applies object motion, so the inverse of the bind parent-inverse
    # maps those triangle points into the groom's rest axes without combining
    # large world translations in Object Info's float32 relative transform.
    name = 'Deform Curves on Surface | Pinned Triangles'
    group = _geometry_group(name, created)
    group['any_hair_surface_deform'] = True
    graph = _Graph(group)
    inputs = graph.node('NodeGroupInput', 0, 560).outputs
    info = graph.node('GeometryNodeObjectInfo', 0, 270)
    info.transform_space = 'ORIGINAL'
    info.inputs['Object'].default_value = surface
    info.inputs['As Instance'].default_value = False
    surface_to_groom = groom.matrix_parent_inverse.inverted()
    matrix = graph.node('FunctionNodeCombineMatrix', 240, 660, 'Surface local to bind frame')
    for col in range(4):
        for row in range(4):
            matrix.inputs[f'Column {col + 1} Row {row + 1}'].default_value = surface_to_groom[row][col]
    position = graph.node('GeometryNodeInputPosition', 0, -60).outputs['Position']
    corners = []
    for corner in range(3):
        y = 270 - 250 * corner
        sample = graph.node('GeometryNodeSampleIndex', 500, y, f'Pin corner {corner + 1}')
        sample.data_type, sample.domain = 'FLOAT_VECTOR', 'POINT'
        graph.set(sample.inputs['Geometry'], info.outputs['Geometry'])
        graph.set(sample.inputs['Value'], position)
        graph.set(sample.inputs['Index'], graph.attribute(f'any_hair_bind_vertex_{corner}', 'INT', 240, y))
        transform = graph.node('FunctionNodeTransformPoint', 680, y)
        graph.set(transform.inputs['Vector'], sample.outputs['Value'])
        graph.set(transform.inputs['Transform'], matrix.outputs['Matrix'])
        corners.append(transform.outputs['Vector'])
    weights = graph.node('ShaderNodeSeparateXYZ', 740, 0)
    graph.set(weights.inputs['Vector'], graph.attribute('any_hair_bind_weights', 'FLOAT_VECTOR', 500, 0))
    weighted = [graph.vector('SCALE', 980, -190 * k, corner, weights.outputs[axis])
                for k, (corner, axis) in enumerate(zip(corners, 'XYZ'))]
    anchor = graph.vector('ADD', 1430, -220, graph.vector('ADD', 1210, -150, *weighted[:2]), weighted[2])
    edge = graph.vector('SUBTRACT', 740, 270, corners[1], corners[0])
    across = graph.vector('SUBTRACT', 740, 460, corners[2], corners[0])
    normal = graph.vector('NORMALIZE', 1210, 460, graph.vector('CROSS_PRODUCT', 980, 460, edge, across))
    edge = graph.vector('NORMALIZE', 1210, 270, edge)
    transverse = graph.vector('CROSS_PRODUCT', 1430, 460, normal, edge)
    rest_root = graph.attribute('any_hair_bind_root', 'FLOAT_VECTOR', 740, -620)
    rest_edge = graph.attribute('any_hair_bind_edge', 'FLOAT_VECTOR', 740, -820)
    rest_normal = graph.attribute('any_hair_bind_normal', 'FLOAT_VECTOR', 740, -1020)
    rest_transverse = graph.vector('CROSS_PRODUCT', 980, -900, rest_normal, rest_edge)
    delta = graph.vector('SUBTRACT', 1210, -620, position, rest_root)
    rotated = []
    for k, (rest_axis, current_axis) in enumerate(zip((rest_edge, rest_transverse, rest_normal),
                                                     (edge, transverse, normal))):
        y = -470 - 210 * k
        component = graph.vector('DOT_PRODUCT', 1430, y, delta, rest_axis)
        rotated.append(graph.vector('SCALE', 1650, y, current_axis, component))
    displacement = graph.vector('ADD', 2090, -550, graph.vector('ADD', 1870, -490, *rotated[:2]), rotated[2])
    set_position = graph.node('GeometryNodeSetPosition', 2540, 560)
    graph.set(set_position.inputs['Geometry'], inputs['Geometry'])
    graph.set(set_position.inputs['Position'], graph.vector('ADD', 2320, 0, anchor, displacement))
    graph.set(graph.node('NodeGroupOutput', 2760, 560).inputs['Geometry'], set_position.outputs['Geometry'])
    for obj in (groom, guide):
        obj.modifiers.new(name, 'NODES').node_group = group


def _write_facial_export_chart(obj, out, stats):
    """Keep generated UVs and their original skin vertex correspondence for export."""
    native_bridge.write_scalp(obj.data, out.scalp)
    chart_tri = native_bridge._view(out.scalp.triangle_indices, out.scalp.triangle_count, 3)
    mapping = np.asarray(stats['explicit_scalp_face_map'], dtype=np.int64)
    originals = np.take_along_axis(out.scalp_binding.eval_tri_verts[mapping[:, 0]], mapping[:, 1:], axis=1)
    vertices = np.full(out.scalp.vertex_count, -1, dtype=np.int32)
    vertices[chart_tri] = originals
    if np.any(vertices < 0) or not np.array_equal(vertices[chart_tri], originals):
        raise RuntimeError('Facial export chart has inconsistent skin vertex correspondence')
    native_bridge._attribute(obj.data, FACIAL_BIND_VERTEX, 'POINT', 'INT', vertices)


def _scalp_visibility(scalp, *, facial):
    scalp.hide_viewport = True
    if facial:
        scalp.hide_render = True


def run_groom_pipeline(context, source_obj, head_obj, config, progress_cb=None, *, scalp_obj=None,
                       scalp_vertex_group=None, scalp_flip_normals=False, facial_base_obj=None,
                       facial_collider_obj=None):
    if source_obj is None or source_obj.type != 'MESH' or head_obj == source_obj:
        raise ValueError('Choose a source hair mesh and an optional separate head mesh')
    facial = getattr(config, 'groom_mode', 'HEAD_HAIR') == 'FACIAL_HAIR'
    if facial:
        base_object = facial_base_obj if facial_base_obj is not None else scalp_obj
        if scalp_vertex_group is not None and base_object is not None:
            raise ValueError('Choose a separate facial skin or a head vertex group')
        binding_obj = base_object if base_object is not None else head_obj
    else:
        binding_obj = head_obj if scalp_vertex_group is not None else scalp_obj
    if binding_obj is not None and binding_obj.get(_SCALP) and binding_obj.data.get(_OWNED):
        raise ValueError('Choose an authored binding mesh. Generated proxy caps belong to their original groom.')
    if progress_cb:
        progress_cb(0)
    created, objects = [], []
    def create_object(registry, name):
        data = registry.new(name)
        data[_OWNED] = True
        created.append((registry, data))
        obj = bpy.data.objects.new(name, data)
        objects.append(obj)
        obj['any_hair_source'] = source_obj
        return obj

    protected = (head_obj, scalp_obj, facial_base_obj, facial_collider_obj)
    previous = [o for o in context.scene.objects if o not in protected and o.get('any_hair_source') == source_obj
                and (is_render_groom(o) or is_guide_groom(o) or o.get(_SCALP))]
    if facial:
        solution = native_bridge.solve_facial(context, source_obj, config, base_object=binding_obj,
                                              base_vertex_group=scalp_vertex_group, base_flip_normals=scalp_flip_normals,
                                              collider_object=facial_collider_obj)
    else:
        solution = native_bridge.solve(context, source_obj, head_obj, config, scalp_obj=scalp_obj,
                                       scalp_vertex_group=scalp_vertex_group, scalp_flip_normals=scalp_flip_normals,
                                       rebase=True)
    export_chart = None
    try:
        with solution as out:
            if progress_cb:
                progress_cb(70)
            diagnostics = getattr(out, 'diagnostics', None)
            if diagnostics is None:
                diagnostics = native_bridge._read_diagnostics(out)
            origin = np.asarray(getattr(out, 'origin', (0.0, 0.0, 0.0)), dtype=np.float64)
            stats = diagnostics.copy()
            for key in ('cranial_center_world', 'updo_mount_world', 'crown_parting_world'):
                if key in stats:
                    points = np.asarray(stats[key], dtype=np.float64).reshape(-1, 3) + origin
                    stats[key] = points.tolist() if key == 'crown_parting_world' else points[0].tolist()
            stats.update({key: getattr(out.stats, key) for key, _ in out.stats._fields_})
            axis = (native_bridge.FACIAL_AXES[stats['forward_axis']] if facial
                    else native_bridge.FRONTS[out.frame.front_axis])
            scale = out.frame.world_units_per_canonical_unit
            snapshot = out.scalp_binding
            if snapshot is not None:
                binding = _direct_binding(context, binding_obj, out, stats)
            collection = _collection(context.scene, config.collection_name, created)
            calibration = stats.get('world_units_per_mm' if facial else 'groom_mm_world')
            if snapshot is None:
                scalp = create_object(bpy.data.meshes, _SCALP_NAME)
                native_bridge.write_scalp(scalp.data, out.scalp)
                scalp.location = origin.tolist()
                scalp[_SCALP] = True
                if calibration is not None:
                    scalp['groom_mm_world'] = float(calibration)
                scalp.add_rest_position_attribute = True
                if head_obj:
                    scalp['any_hair_fitted_head'] = head_obj
            else:
                scalp = binding_obj
                if facial and snapshot.uv_layer_name is None:
                    export_chart = create_object(bpy.data.meshes, 'Groom | Facial Export Binding')
                    _write_facial_export_chart(export_chart, out, stats)
                    export_chart[_SCALP] = True
                    export_chart.parent = scalp
                    export_chart.matrix_parent_inverse = binding[0]
            if progress_cb:
                progress_cb(78)
            for guides, name in ((True, _GUIDES_NAME), (False, _GROOM_NAME)):
                obj = create_object(bpy.data.hair_curves, name)
                if calibration is not None:
                    obj['any_hair_groom_mm_world'] = float(calibration)
                reference = native_bridge.write_curves(obj.data, out, guides=guides, diagnostics=diagnostics)
                if snapshot is None:
                    obj.parent = scalp  # Proxy and curves share the same translated frame.
                    obj.data.surface, obj.data.surface_uv_map = scalp, UV_NAME
                else:
                    split = out.stats.guide_curve_count
                    selection = slice(None, split) if guides else slice(split, None)
                    _write_direct_binding(obj, scalp, snapshot.uv_layer_name, binding, selection)
                    obj['any_hair_binding_subset'] = len(stats['explicit_scalp_face_map']) < len(snapshot.eval_tri_verts)
                if facial:
                    obj[GROOM_MODE_KEY] = 'FACIAL'
                    if export_chart is not None:
                        obj[FACIAL_BIND_CHART_KEY] = export_chart
                if guides:
                    guide = obj
                    guide[_GUIDES] = True
                else:
                    groom = obj
                    groom[_GROOM], groom[_GUIDES_LINK] = True, guide
                    groom['source_color_reference'] = reference
                    groom['export_geometry_mode'] = 'evaluated_nurbs'
                    groom['detected_front_axis'], groom['scale_to_canon'] = axis, scale
                    groom['groom_head_center'] = tuple(out.frame.origin_world)
                    if not facial:
                        groom['groom_head_radius'] = stats.get('skull_radius_world', .095)
                        # The material and XPBD adapter consume groom-local coordinates.
                        groom['any_hair_cranial_center'] = diagnostics['cranial_center_world']
                        if 'updo_mount_world' in diagnostics:
                            groom['any_hair_updo_mount'] = diagnostics['updo_mount_world']
        if progress_cb:
            progress_cb(88)
        if stats.get("render_curve_count", 0) <= 0:
            raise RuntimeError("Native groom solver emitted 0 render curves; keeping previous groom intact")
        # Finish uses its own static structure mask. XPBD authors collars on demand.
        material = build_or_update_hair_material(groom, config)
        if material is not None and material.get(_OWNED):
            created.append((bpy.data.materials, material))
        if facial:
            _facial_finish(groom, config, created)
        else:
            if snapshot is None:
                feathered = bool(getattr(config, "under_scalp_root_cap", False))
                ensure_matte_scalp(groom, created, render_visible=(head_obj is None or feathered),
                                   feathered_root_cap=feathered)
            mm_world = stats.get('groom_mm_world', stats.get('skull_radius_world', .095) / 95.)
            _modifiers(groom, config, created, launch_distance=8. * mm_world)
        if snapshot is None:
            deform = _add_surface_deform(groom, created)
            guide.modifiers.new("Deform Curves on Surface | UVMap", "NODES").node_group = deform
        else:
            _add_direct_surface_deform(groom, guide, scalp, created)
        # Publish only complete objects to the view layer. Bulk point writes do
        # not need to notify the viewport about a partially authored groom.
        for obj in objects:
            collection.objects.link(obj)
        # Flush parented/translated matrix_world on groom, guide, and proxy scalp
        # before hiding viewport-excluded helper objects.
        context.view_layer.update()
        if snapshot is None:
            _scalp_visibility(scalp, facial=facial)
        if export_chart is not None:
            _scalp_visibility(export_chart, facial=True)
        guide.hide_render = guide.hide_viewport = True
    except BaseException:
        for obj in reversed(objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        # Release data before its material and modifier dependencies.
        for registry, data in created:
            if registry == bpy.data.collections:
                bpy.data.collections.remove(data)
            elif data.users == 0:
                registry.remove(data)
        raise
    if progress_cb:
        progress_cb(95)
    _remove_generated(previous)
    if snapshot is None:
        scalp.name = _SCALP_NAME
    guide.name, groom.name = _GUIDES_NAME, _GROOM_NAME
    if config.hide_source_mesh:
        source_obj.hide_render = True
        source_obj.hide_set(True)
    context.view_layer.objects.active = groom
    groom.select_set(True)
    requested = (int(stats['render_budget']) if facial else
                 int(GroomConfig.strand_count if config.auto_budget else config.strand_count))
    emitted = int(stats["render_curve_count"])
    shortfall_warning = ""
    if requested >= 1000 and emitted < max(100, int(requested * 0.25)):
        shortfall_warning = (
            f"Requested {requested:,} render fibers but solver emitted only {emitted:,} "
            f"({100.0 * emitted / max(requested, 1):.1f}%)"
        )
    library_path = Path(native_bridge.load_library()._name)
    stats.update(
        guide_object_name=guide.name,
        guide_count=stats['guide_curve_count'],
        requested_strand_count=requested,
        shortfall_warning=shortfall_warning,
        addon_file=str(Path(__file__).resolve()),
        native_dll_sha256=hashlib.sha256(library_path.read_bytes()).hexdigest()[:16],
    )
    if progress_cb:
        progress_cb(100)
    return GroomResult(groom.name, scalp.name, collection.name, axis, stats['render_curve_count'],
                       groom.data.curves[0].points_length, stats['macro_lock_count'], stats['cavity_triangle_count'],
                       stats=stats)
