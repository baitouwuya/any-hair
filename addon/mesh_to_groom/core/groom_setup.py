"""Own Blender datablocks, modifiers, shaders, and the pipeline's public entry points."""

from __future__ import annotations

from dataclasses import replace

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .p2_lateral_and_cheek_refiner import refine_p2_lateral_and_cheek
from .source_analysis import UV_NAME, analyze_source, polar_limit, quintic, sample_source_colors, spherical
from .strand_synthesis import _guide_regions, resolve_auto_budget, synthesize_strands
from .types import GroomConfig, GroomResult


_OWNED = "mesh_to_groom_owned"
_GROOM = "mesh_to_groom_generated"
_GUIDES = "mesh_to_groom_guides"
_GUIDES_LINK = "mesh_to_groom_guide_object"
_SCALP = "is_groom_scalp"
_CASCADE_RIM = "mesh_to_groom_cascade_rim"
_BIND = "Head Fit | Shrinkwrap"
_HEAD_FOLLOW = "Head Fit | Rigid Follow"
_GROOM_NAME = "Groom | Volumetric Hair"
_GUIDES_NAME = "Groom | Guides"
_SCALP_NAME = "Scalp | UV Surface"
_SCALP_MATERIAL = "Scalp | Matte Root Cap"
_MATTE_MASK = "groom_matte_opacity"
_ACCESSORY = "mesh_to_groom_accessories"
_ACCESSORY_NAME = "Accessories | Headwear & Ears"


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


def _outward_finish(g, total, offset, outward, arc, seed, child, child_idx, flyaways, scale, *, airy=False):
    # Keep the entire collision-limited offset. Any additional displacement
    # is purely radial and bounded by the certified exterior allowance.
    room = g.attribute("outward_allowance", "FLOAT", 1290, -3550)
    current = g.vector("DOT_PRODUCT", 1710, -3540, offset, outward)
    target = g.vector("DOT_PRODUCT", 1700, -3780, total, outward)
    key = g.math("FRACT", 1380, -2840, g.math("MULTIPLY_ADD", 1170, -2840, child_idx, .61803399, seed))
    chance = g.math("MULTIPLY", 1190, -3030, flyaways, .055)
    loose = g.math("LESS_THAN", 1550, -2930, key, chance)
    profile = _smooth_factor(g, arc, .05, .23, 1170, -3240)
    down = _smooth_factor(g, arc, .38, .79, 1170, -3440)
    profile = g.math("MULTIPLY", 1550, -3190, profile, g.math("SUBTRACT", 1380, -3380, 1., down))
    tuft = g.math("MULTIPLY_ADD", 1750, -2840, loose, (.018 if airy else .020) * scale,
                  (.0020 if airy else .0032) * scale)
    lift = g.math("MULTIPLY", 1920, -2930, tuft, profile)
    lift = g.math("MULTIPLY", 2090, -3050, lift, g.math("MULTIPLY", 1720, -3190, flyaways, 4.))
    wanted = g.math("MULTIPLY_ADD", 2260, -3310, lift, child, target)
    excess = g.math("MAXIMUM", 2425, -3450, 0., g.math("SUBTRACT", 2250, -3500, wanted, current))
    excess = g.math("MINIMUM", 2595, -3400, room, excess)
    return g.vector("ADD", 1930, -170, offset, g.vector("SCALE", 2800, -3400, outward, excess))


def _modifiers(groom, config, scale, created):
    group = _geometry_group("Mesh to Groom | Finish", created)
    children = group.interface.new_socket(name="Children", in_out="INPUT", socket_type="NodeSocketInt")
    children.min_value, children.max_value, children.default_value = 1, 5, config.gn_children
    children.description = "Total fibers per parent, including the unchanged parent path."
    controls = (
        ("Density", config.gn_density, .05, 1., "Keep a stable fraction of the editable strands."),
        ("Radius Scale", config.gn_radius_scale, .1, 4., "Multiply the existing tapered radii."),
        ("Clump", config.gn_clump_factor, 0., 1.5, "Pull fibers toward their own ribbon lanes."),
        ("Flyaways", config.gn_flyaway_strength, 0., 2., "Add seeded surface lift and stray hairs."),
    )
    for name, value, lo, hi, description in controls:
        socket = group.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketFloat")
        socket.min_value, socket.max_value, socket.default_value = lo, hi, value
        socket.description = description

    g = _Graph(group)
    inp = g.node("NodeGroupInput", -1100, 620).outputs
    delete = g.node("GeometryNodeDeleteGeometry", -620, 620, "Stable strand density")
    delete.domain = "CURVE"
    g.set(delete.inputs["Geometry"], inp["Geometry"])
    key = g.attribute("density_key", "FLOAT", -1100, 330)
    g.set(delete.inputs["Selection"], g.math("GREATER_THAN", -850, 350, key, inp["Density"]))
    duplicate = g.node("GeometryNodeDuplicateElements", -420, 620, "Parent and children")
    duplicate.domain = "SPLINE"
    g.set(duplicate.inputs["Geometry"], delete.outputs["Geometry"])
    g.set(duplicate.inputs["Amount"], inp["Children"])
    radius = g.node("GeometryNodeSetCurveRadius", -200, 620, "Keep the individual tapers")
    g.set(radius.inputs["Curve"], duplicate.outputs["Geometry"])
    rad = g.node("GeometryNodeInputRadius", -620, 310).outputs["Radius"]
    density_radius = g.math("POWER", -730, 125, inp["Children"], -.22)

    lanes = g.attribute("clump_offset", "FLOAT_VECTOR", -1100, 35)
    clump = g.vector("SCALE", -820, 40, lanes, inp["Clump"])
    t = g.node("GeometryNodeSplineParameter", -1100, -200).outputs["Factor"]
    seed = g.attribute("flyaway_key", "FLOAT", -1100, -435)
    phase = g.math("MULTIPLY_ADD", -610, -425, t, 7.4, g.math("MULTIPLY", -830, -420, seed, 6.283185307))
    chance = g.math("MULTIPLY", -1080, -680, inp["Flyaways"], .043)
    loose = g.math("LESS_THAN", -850, -680, seed, chance)
    amplitude = g.math("MULTIPLY_ADD", -610, -680, loose, .012 * scale, .0017 * scale)
    lift = g.math("MULTIPLY", -390, -680, amplitude, inp["Flyaways"])
    lift = g.math("MULTIPLY", -170, -680, lift, g.math("POWER", -835, -220, t, 1.5))
    if "flyaway_gain" in groom.data.attributes:
        gain = g.attribute("flyaway_gain", "FLOAT", -720, -870)
        lift = g.math("MULTIPLY", 35, -680, lift, gain)
    pos = g.node("GeometryNodeInputPosition", -610, -80).outputs["Position"]
    outward = g.vector("NORMALIZE", -380, -60, pos)
    azimuth = g.vector("NORMALIZE", 60, -340, g.vector("CROSS_PRODUCT", -170, -350, (0., 0., 1.), outward))
    radial = g.vector("SCALE", 275, -55, outward, g.math("SINE", -375, -430, phase))
    sides = g.vector("SCALE", 275, -300, azimuth, g.math("COSINE", -165, -435, phase))
    wave = g.vector("ADD", 505, -185, radial, sides)
    drift = g.vector("SCALE", 725, -185, wave, lift)
    center_shift = g.vector("ADD", 940, -170, clump, drift)
    child_idx = duplicate.outputs["Duplicate Index"]
    child = g.math("GREATER_THAN", -420, -1050, child_idx, 0.)
    tangent = g.node("GeometryNodeInputTangent", -830, -1000).outputs["Tangent"]
    lateral = g.vector("NORMALIZE", -240, -1000, g.vector("CROSS_PRODUCT", -615, -1000, tangent, outward))
    normal = g.vector("CROSS_PRODUCT", -40, -1000, lateral, tangent)
    angle = g.math("MULTIPLY_ADD", -195, -1240, child_idx, 2.39996323, seed)
    lobe = g.vector("SCALE", 365, -1000, lateral, g.math("COSINE", 150, -1220, angle))
    loft = g.vector("SCALE", 365, -1310, normal, g.math("MULTIPLY", 150, -1470,
        g.math("SINE", -30, -1430, angle), .22))
    shape = g.math("MULTIPLY", 610, -1150, g.math("POWER", 400, -1340, t, 1.8),
                   g.math("MULTIPLY_ADD", 400, -1560, g.math("POWER", 170, -1560, t, 2.), -.78, 1.))
    amp = g.math("MULTIPLY", 805, -1150, shape, .014 * scale)
    halo = g.vector("SCALE", 1000, -950, g.vector("ADD", 610, -1400, lobe, loft), amp)
    total = g.vector("ADD", 1200, -170, center_shift, g.vector("SCALE", 1200, -950, halo, child))
    enabled = g.math("MAXIMUM", 1010, -675, child, g.math("LESS_THAN", 800, -820, inp["Children"], 2.))
    total = g.vector("SCALE", 1400, -170, total, enabled)
    if "ribbon_spread" in groom.data.attributes:
        sheet = g.attribute("ribbon_finish", "FLOAT", -1030, -1590)
        spread = g.attribute("ribbon_spread", "FLOAT_VECTOR", -1030, -1840)
        # A seeded, gently rotating elliptical cross-section in the strand's
        # tangent frame. The axis length is already limited by local clearance.
        phase_key = g.math("MULTIPLY", -810, -2090, seed, 6.283185307)
        rotation = g.math("MULTIPLY_ADD", -600, -2100, child_idx, 2.39996323, phase_key)
        has_vol_normal = "ribbon_normal" in groom.data.attributes
        if not has_vol_normal:
            twist = g.math("MULTIPLY_ADD", -600, -2340, t, 8., phase_key)
            rotation = g.math("MULTIPLY_ADD", -380, -2200, g.math("SINE", -375, -2410, twist), .28, rotation)
        key = g.math("FRACT", -595, -2590, g.math("MULTIPLY_ADD", -810, -2580, child_idx, .61803399, seed))
        sample = g.math("MULTIPLY_ADD", -365, -2600, g.math("SQRT", -490, -2750, key), .55, .35)
        cross_radius = g.math("MULTIPLY", -140, -2560, sample, child)
        lateral_gain = g.math("MULTIPLY", 50, -2030, g.math("COSINE", -155, -2090, rotation), cross_radius)
        transverse = g.vector("SCALE", 290, -1800, spread, lateral_gain)
        if has_vol_normal:
            r_norm = g.attribute("ribbon_normal", "FLOAT_VECTOR", 65, -2320)
            # Strictly one-sided [0.0, +1.0] 3D cross-sectional packing along
            # ribbon_normal (oriented inward inside the GT lock slab) so zero
            # children ever protrude outside the measured source silhouette.
            normal_wave = g.math("MULTIPLY_ADD", 500, -2600, g.math("SINE", 65, -2800, rotation), .50, .50)
            loft = g.vector("SCALE", 690, -2360, r_norm, g.math("MULTIPLY", 520, -2780, normal_wave, cross_radius))
        else:
            normal = g.vector("NORMALIZE", 290, -2330, g.vector("CROSS_PRODUCT", 65, -2320, spread, tangent))
            depth = g.math("MULTIPLY", 295, -2590, g.vector("LENGTH", 65, -2570, spread), .68)
            normal_gain = g.math("MULTIPLY", 500, -2600, depth, g.math("SINE", 65, -2800, rotation))
            loft = g.vector("SCALE", 690, -2360, normal, g.math("MULTIPLY", 520, -2780, normal_gain, cross_radius))
        volume = g.vector("ADD", 875, -2320, transverse, loft)
        # Keep clump and flyaways on sheets too. Only the halo's cross-section
        # changes, and it blends into the old finish before the spiral tips.
        drifted = g.vector("ADD", 860, -1640, volume, g.vector("SCALE", 640, -1640, center_shift, enabled))
        delta = g.vector("SUBTRACT", 1060, -1450, drifted, total)
        total = g.vector("ADD", 1320, -1630, total, g.vector("SCALE", 1170, -1450, delta, sheet))
        # Keep the parent radius where the satellites are still coincident.
        separation = g.vector("LENGTH", 1070, -2320, volume)
        resolved = g.math("MINIMUM", 665, -1930, 1., g.math("DIVIDE", 470, -1980, separation,
                          g.math("MULTIPLY_ADD", 260, -2230, rad, 2.2, 1e-9)))
        fine_radius = g.math("POWER", 650, -2150, inp["Children"], -.30 if has_vol_normal else -.32)
        # Coincident roots remain valid positive-width curves for Alembic.
        root_floor = g.math("MULTIPLY_ADD", 830, -2280, resolved, .92, .08)
        child_radius = g.math("MULTIPLY", 880, -1970, fine_radius, root_floor)
        sheet_radius = g.math("MULTIPLY_ADD", 1090, -2010, child,
                             g.math("SUBTRACT", 905, -2210, child_radius, 1.), 1.)
        density_radius = g.math("MULTIPLY_ADD", -750, -200, sheet,
                               g.math("SUBTRACT", -925, -205, sheet_radius, density_radius), density_radius)
    radius_scale = g.math("MULTIPLY", -550, 125, density_radius, inp["Radius Scale"])
    g.set(radius.inputs["Radius"], g.math("MULTIPLY", -400, 320, rad, radius_scale))
    gap = g.attribute("finish_allowance", "FLOAT", 935, -620)
    magnitude = g.math("MINIMUM", 1360, -415, gap, g.vector("LENGTH", 1155, -415, total))
    offset = g.vector("SCALE", 1575, -170, g.vector("NORMALIZE", 1155, -160, total), magnitude)
    if "outward_allowance" in groom.data.attributes:
        offset = _outward_finish(g, total, offset, outward, t, seed, child, child_idx, inp["Flyaways"], scale,
                                 airy="ribbon_normal" in groom.data.attributes)
    position = g.node("GeometryNodeSetPosition", 1575, 620, "Preserve roots and clearance")
    g.set(position.inputs["Geometry"], radius.outputs["Curve"])
    g.set(position.inputs["Offset"], offset)
    g.set(g.node("NodeGroupOutput", 1810, 620).inputs["Geometry"], position.outputs["Geometry"])
    finish = groom.modifiers.new("Finish | Density, Radius, Clump, Flyaways", "NODES")
    finish.node_group = group
    finish.show_in_editmode = True

    group = _geometry_group("Mesh to Groom | UV Deform", created)
    g = _Graph(group)
    src = g.node("NodeGroupInput", -255, 0).outputs["Geometry"]
    deform = g.node("GeometryNodeDeformCurvesOnSurface", 0, 0, "Native UV scalp attachment")
    g.set(deform.inputs["Curves"], src)
    g.set(g.node("NodeGroupOutput", 255, 0).inputs["Geometry"], deform.outputs["Curves"])
    mod = groom.modifiers.new(f"Deform Curves on Surface | {UV_NAME}", "NODES")
    mod.node_group = group
    mod.show_in_editmode = True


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


def _cavity_shadow(g, exterior, dark_shadow, scale, *, extend_nape=False):
    """Darken the concave rear cranial cap when viewed through an empty anterior face opening."""
    geom = g.node("ShaderNodeNewGeometry", -940, -680)
    p_tr = g.node("ShaderNodeVectorTransform", -730, -640)
    p_tr.vector_type, p_tr.convert_from, p_tr.convert_to = "POINT", "WORLD", "OBJECT"
    g.set(p_tr.inputs["Vector"], geom.outputs["Position"])
    v_tr = g.node("ShaderNodeVectorTransform", -730, -820)
    v_tr.vector_type, v_tr.convert_from, v_tr.convert_to = "VECTOR", "WORLD", "OBJECT"
    g.set(v_tr.inputs["Vector"], geom.outputs["Incoming"])
    sep = g.node("ShaderNodeSeparateXYZ", -520, -620)
    g.set(sep.inputs["Vector"], p_tr.outputs["Vector"])
    outward = g.vector("NORMALIZE", -520, -820, p_tr.outputs["Vector"])
    dot_node = g.node("ShaderNodeVectorMath", -310, -820)
    dot_node.operation = "DOT_PRODUCT"
    g.set(dot_node.inputs[0], outward)
    g.set(dot_node.inputs[1], v_tr.outputs["Vector"])
    through = _smooth_factor(g, g.math("MULTIPLY", -120, -820, dot_node.outputs["Value"], -1.), .24, .68, 70, -820)
    rear = _smooth_factor(g, g.math("MULTIPLY", -310, -560, sep.outputs["X"], -1.), .02 * scale, .16 * scale, -110, -560)
    z = sep.outputs["Z"]
    upper = _smooth_factor(g, z, -.52 * scale, -.14 * scale, -110, -700)
    if extend_nape:
        lateral = g.math("ABSOLUTE", -530, -1080, sep.outputs["Y"])
        edge = _smooth_factor(g, lateral, .10 * scale, .20 * scale, -320, -1080)
        lower = _smooth_factor(g, z, -.62 * scale, -.16 * scale, -320, -1290)
        upper = _mix_color(g, edge, lower, upper, -85, -1080, "Blend central nape shadow")
    mask = g.math("MULTIPLY", 250, -680, g.math("MULTIPLY", 90, -620, rear, upper), through)
    return _mix_color(g, mask, exterior, dark_shadow, 360, 40, "Hollow cranial shadow")


def _p2_cavity_mask(g, scale):
    """Full-width cranial hollow mask strictly behind the open face aperture.

    Uses camera-aligned Incoming.X [0.65, 0.88] so Front view gets uniform
    full-height interior shadowing (down to z=-0.46*scale) across 100% of the
    face opening width behind both cheek locks (zero vertical fog-strip edges),
    while 90deg Side, Back, Roof, foreground bangs (X>0), and outer twin-tails
    (|Y|>0.36*scale) stay strictly 0.000.
    """
    geom = g.node("ShaderNodeNewGeometry", -940, -680)
    p_tr = g.node("ShaderNodeVectorTransform", -730, -640)
    p_tr.vector_type, p_tr.convert_from, p_tr.convert_to = "POINT", "WORLD", "OBJECT"
    g.set(p_tr.inputs["Vector"], geom.outputs["Position"])
    v_tr = g.node("ShaderNodeVectorTransform", -730, -820)
    v_tr.vector_type, v_tr.convert_from, v_tr.convert_to = "VECTOR", "WORLD", "OBJECT"
    g.set(v_tr.inputs["Vector"], geom.outputs["Incoming"])
    sep_p = g.node("ShaderNodeSeparateXYZ", -520, -620)
    g.set(sep_p.inputs["Vector"], p_tr.outputs["Vector"])
    sep_v = g.node("ShaderNodeSeparateXYZ", -520, -820)
    g.set(sep_v.inputs["Vector"], v_tr.outputs["Vector"])
    # Strictly Front/near-Front primary camera rays only (0.0 on bounce rays and in 90deg Side, Back, Roof!)
    lpath = g.node("ShaderNodeLightPath", -520, -1040, "Primary camera ray only")
    through = g.math("MULTIPLY", -110, -860,
                     _smooth_factor(g, sep_v.outputs["X"], .66, .88, -260, -820),
                     lpath.outputs["Is Camera Ray"])
    # Strictly deep posterior interior wall (X < -0.075*scale; never touches foreground bangs or curved cheek locks!)
    rear = _smooth_factor(g, g.math("MULTIPLY", -310, -560, sep_p.outputs["X"], -1.), .075 * scale, .155 * scale, -110, -560)
    # Full face-opening height: flat 1.0 across [-0.46*scale, +0.11*scale] (covers tall center-part arches like ex11)
    z = sep_p.outputs["Z"]
    z_lo = _smooth_factor(g, z, -.58 * scale, -.44 * scale, -110, -700)
    z_hi = g.math("SUBTRACT", 90, -760, 1.0, _smooth_factor(g, z, .11 * scale, .22 * scale, -110, -760))
    z_band = g.math("MULTIPLY", 240, -730, z_lo, z_hi)
    # Full face-opening width behind cheek locks (|Y| <= 0.25*scale -> 1.0, fades out by 0.34*scale before twin-tails)
    abs_y = g.math("ABSOLUTE", -310, -960, sep_p.outputs["Y"])
    y_keep = g.math("SUBTRACT", 90, -960, 1.0, _smooth_factor(g, abs_y, .25 * scale, .34 * scale, -110, -960))
    xy = g.math("MULTIPLY", 240, -620, rear, y_keep)
    return g.math("MULTIPLY", 380, -700, g.math("MULTIPLY", 310, -670, xy, z_band), through)


def _srgb(hex_rgb):
    rgb = [int(hex_rgb[i:i+2], 16) / 255. for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= .04045 else ((c + .055) / 1.055)**2.4 for c in rgb) + (1.,)


def _matte_mask(analysis):
    """Limit the opaque fallback to the upper skull, not the binding rim behind the fringe."""
    points = analysis.scalp.vertices / analysis.frame.scale_to_canon
    theta, phi, radius = spherical(points)
    front = quintic((np.cos(phi) - .35) / .42)
    rim = polar_limit(phi) - .34 * front
    opacity = 1. - front * quintic((theta - rim + .15) / .15)
    survey = np.flatnonzero((front > .01) & (theta > .53) & (opacity > 0.))
    for i in survey:
        outward = points[i] / radius[i]
        distance = analysis.hair_tree.ray_cast(points[i], outward, .18)[3]
        support = 0. if distance is None else quintic((.18 - distance) / .10)
        opacity[i] *= 1. - front[i] * quintic((theta[i] - .53) / .21) * (1. - support)
    return np.asarray(opacity, np.float32)


def _mask_scalp_output(tree):
    if tree.nodes.get(_MATTE_MASK) is not None:
        return
    output = next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    if output is None or not output.inputs["Surface"].links:
        return
    material_surface = output.inputs["Surface"].links[0].from_socket
    x, y = output.location
    g = _Graph(tree)
    mask = g.node("ShaderNodeAttribute", x - 210, y + 210, "Open the synthetic forehead")
    mask.name = mask.attribute_name = _MATTE_MASK
    clear = g.node("ShaderNodeBsdfTransparent", x - 210, y - 160)
    mix = g.node("ShaderNodeMixShader", x, y)
    output.location.x += 210
    g.set(mix.inputs[0], mask.outputs["Fac"])
    g.set(mix.inputs[1], clear.outputs["BSDF"])
    g.set(mix.inputs[2], material_surface)
    g.set(output.inputs["Surface"], mix.outputs["Shader"])


def _apply_scalp_material(scalp_obj, config):
    slots = scalp_obj.data.materials
    previous = slots[0] if len(slots) else None
    mode = config.shader_mode
    if mode == "KEEP" and previous is not None:
        if (_MATTE_MASK in scalp_obj.data.attributes and previous.node_tree is not None and
                previous.node_tree.nodes.get(_MATTE_MASK) is None):
            material = previous.copy()
            material[_OWNED] = True
            slots[0] = material
            _mask_scalp_output(material.node_tree)
        return
    if mode == "SAPPHIRE_BLUE":
        base, viewport = _srgb("0D1940"), _srgb("10204E")
    elif mode == "GOLDEN_CHAMPAGNE":
        base, viewport = _srgb("9A6D42"), _srgb("B78A5F")
    elif mode == "MELANIN":
        v = max(.012, .20 * (1. - config.melanin)**1.8)
        base = viewport = (v, .78*v, .68*v, 1.)
    elif mode == "SOURCE_TEXTURE":
        source = scalp_obj.get("source_color_reference", config.root_color)
        base = viewport = (*(0.36 * c for c in source), 1.)
    elif mode == "CUSTOM_GRADIENT":
        base = viewport = (*(0.45 * c for c in config.root_color), 1.)
    else:
        base, viewport = _srgb("120C0C"), (.10, .075, .067, 1.)

    if previous is not None and previous.get(_OWNED) and previous.users == 1:
        material = previous
    else:
        material = bpy.data.materials.new(_SCALP_MATERIAL)
        material[_OWNED] = True
        if len(slots):
            slots[0] = material
        else:
            slots.append(material)
    material.diffuse_color = scalp_obj.color = viewport

    tree = material.node_tree
    tree.nodes.clear()
    g = _Graph(tree)
    back = g.node("ShaderNodeNewGeometry", -580, 120).outputs["Backfacing"]
    lining = (*(.50 * c for c in base[:3]), 1.)
    color = _mix_color(g, back, base, lining, -330, 120, "Darken the inner cap")
    specular = g.math("MULTIPLY_ADD", -330, -130, back, -.03, .03)
    bsdf = g.node("ShaderNodeBsdfPrincipled", -70, 120)
    g.set(bsdf.inputs["Base Color"], color)
    g.set(bsdf.inputs["Roughness"], .94)
    g.set(bsdf.inputs["Specular IOR Level"], specular)
    g.set(bsdf.inputs["Alpha"], 1.)
    if scalp_obj.get(_CASCADE_RIM, False):
        camera_ray = g.node("ShaderNodeLightPath", -580, -310).outputs["Is Camera Ray"]
        g.set(bsdf.inputs["Emission Color"], base)
        g.set(bsdf.inputs["Emission Strength"], g.math("MULTIPLY", -90, -330, .50,
                                                      g.math("MULTIPLY", -330, -320, back, camera_ray)))
    g.set(g.node("ShaderNodeOutputMaterial", 220, 120).inputs["Surface"], bsdf.outputs["BSDF"])
    if _MATTE_MASK in scalp_obj.data.attributes:
        _mask_scalp_output(tree)


def build_or_update_hair_material(groom_obj, config: GroomConfig) -> bpy.types.Material | None:
    slots = groom_obj.data.materials
    previous = slots[0] if len(slots) else None
    mode = config.shader_mode
    if mode not in {"OMBRE", "SOURCE_TEXTURE", "SAPPHIRE_BLUE", "GOLDEN_CHAMPAGNE", "CUSTOM_GRADIENT", "MELANIN", "KEEP"}:
        raise ValueError(f"Unknown hair shader mode: {mode}")
    parent = groom_obj.parent
    if parent is not None and parent.get(_SCALP):
        _apply_scalp_material(parent, config)
    if mode == "KEEP":
        return previous
    reuse = previous is not None and previous.get(_OWNED) and previous.users == 1
    material = previous if reuse else bpy.data.materials.new("Mesh to Groom | Chiang Hair")
    if not reuse:
        material[_OWNED] = True
        if len(slots):
            slots[0] = material
        else:
            slots.append(material)

    tree = material.node_tree
    tree.nodes.clear()
    g = _Graph(tree)
    scale = float(groom_obj.get("scale_to_canon", 1.0))
    info = g.node("ShaderNodeHairInfo", -950, 170, "Fiber intercept and random")
    dye = g.node("ShaderNodeAttribute", -950, 425, "Spatial and lock-tip dye coordinate")
    dye.attribute_name = "ombre_factor"
    factor = dye.outputs["Fac"] if "ombre_factor" in groom_obj.data.attributes else info.outputs["Intercept"]
    bsdf = g.node("ShaderNodeBsdfHairPrincipled", 435, 180, "Chiang")
    bsdf.model = "CHIANG"
    bsdf.parametrization = "MELANIN" if mode == "MELANIN" else "COLOR"
    for name, value in (("Roughness", config.roughness), ("Radial Roughness", config.radial_roughness),
                        ("Coat", config.coat), ("Random Roughness", .20 * config.color_variation)):
        bsdf.inputs[name].default_value = value
    g.set(bsdf.inputs["Random"], info.outputs["Random"])

    p2_surface_out = None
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
        variation = .44 * config.color_variation
        brightness = g.math("MULTIPLY_ADD", -460, 70, info.outputs["Random"], variation, 1. - .5*variation)
        depth = g.node("ShaderNodeAttribute", -680, -80, "Fiber depth")
        depth.attribute_name = "volume_depth"
        # Mesh albedo and Chiang's fiber reflectance are different quantities.
        # Modulate absorption without replacing the measured RGB or its gradients.
        is_h35 = groom_obj.get("solver_profile") == "TRIPO_H35_HIGHPOLY"
        if is_h35:
            bsdf.inputs["Roughness"].default_value = 0.24
            bsdf.inputs["Radial Roughness"].default_value = 0.28
            bsdf.inputs["Coat"].default_value = 0.02
            bsdf.inputs["IOR"].default_value = 1.55
            # Compensate Chiang multiple-scattering highlight desaturation under 4-light studio
            # without world-box cavity darkening (which smudges exterior +/-Y lateral sides in 3/4 & Side views).
            hsv = g.node("ShaderNodeHueSaturation", -440, 380, "H35 Hue-Preserving Saturation")
            hsv.inputs["Hue"].default_value = 0.5
            hsv.inputs["Saturation"].default_value = 1.32
            hsv.inputs["Value"].default_value = 0.96
            g.set(hsv.inputs["Color"], shade)
            absorption = g.math("MULTIPLY_ADD", -430, -155, depth.outputs["Fac"], .40, .50)
            tint = g.vector("SCALE", 160, 225, hsv.outputs["Color"], g.math("MULTIPLY", -100, 25, brightness, absorption))
            g.set(bsdf.inputs["Color"], tint)
        else:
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
                # Preserve vivid sakura-pink & galaxy-indigo saturation under Chiang multi-scatter
                hsv_p2 = g.node("ShaderNodeHueSaturation", -440, 380, "P2 Pastel Hue-Preserving Saturation")
                hsv_p2.inputs["Hue"].default_value = 0.5
                hsv_p2.inputs["Saturation"].default_value = 1.24
                hsv_p2.inputs["Value"].default_value = 1.0
                g.set(hsv_p2.inputs["Color"], shade)
                shade = hsv_p2.outputs["Color"]
            # Compensate Chiang nonlinear multi-scatter darkening (R_sheet ~ C_fiber^0.58) on bright/pastel P2
            # albedos (ex04 pearl-pink, ex10 platinum, ex07 ivory, ex08 blonde, ex09 pink-indigo, ex11 honey)
            # while keeping rich undercoat-to-canopy depth contrast and dark-hair fidelity.
            bright_lift = float(np.clip((ref_lum - 0.08) / 0.36, 0.0, 1.0))
            base_abs = 0.140 + 0.300 * bright_lift
            depth_gain = 0.150 + 0.290 * bright_lift
            absorption = g.math("MULTIPLY_ADD", -430, -155, depth.outputs["Fac"], depth_gain, base_abs)
            tint = g.vector("SCALE", 160, 225, shade, g.math("MULTIPLY", -100, 25, brightness, absorption))
            # Apply full-width cranial-hollow shadow strictly behind the open face aperture
            # (Incoming.X in [0.66, 0.88], X < 0, |Y| <= 0.27..0.36, Z in [-0.46, +0.05])
            # mixing both Color and specular/diffuse output so bright studio key-light
            # cannot wash out or glare off the concave back wall through the face opening.
            cav_mask = _p2_cavity_mask(g, scale)
            cavity_dark = (0.012 * ref_r, 0.012 * ref_g, 0.012 * ref_b, 1.0)
            g.set(bsdf.inputs["Color"], _mix_color(g, cav_mask, tint, cavity_dark, 360, 40, "Hollow cranial shadow"))
            cav_matte = g.node("ShaderNodeBsdfDiffuse", 540, -160, "Matte cranial hollow shadow")
            cav_matte.inputs["Color"].default_value = (0.012 * ref_r, 0.012 * ref_g, 0.012 * ref_b, 1.0)
            cav_matte.inputs["Roughness"].default_value = 0.98
            cav_mix = g.node("ShaderNodeMixShader", 680, 120, "Blend matte cranial hollow")
            g.set(cav_mix.inputs[0], g.math("MULTIPLY", 520, -40, cav_mask, 0.96))
            g.set(cav_mix.inputs[1], bsdf.outputs[0])
            g.set(cav_mix.inputs[2], cav_matte.outputs["BSDF"])
            p2_surface_out = cav_mix.outputs["Shader"]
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
        g.set(bsdf.inputs["Color"], _cavity_shadow(g, shaded, _srgb("090607"), scale))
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
        g.set(bsdf.inputs["Color"], _cavity_shadow(g, shade, _srgb("836140"), scale, extend_nape=True))
        material.diffuse_color = _srgb("D7AF7B")
    elif mode == "SAPPHIRE_BLUE":
        cascade = parent is not None and parent.get(_CASCADE_RIM, False)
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
        g.set(bsdf.inputs["Color"], _cavity_shadow(g, shade, lining_shadow, scale,
                                                 extend_nape=cascade and not parent.hide_render))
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
        g.set(bsdf.inputs["Color"], _cavity_shadow(g, shade, dark, scale))
        material.diffuse_color = middle

    g.set(g.node("ShaderNodeOutputMaterial", 795, 180).inputs["Surface"],
          p2_surface_out if p2_surface_out is not None else bsdf.outputs[0])
    groom_obj.color = material.diffuse_color
    return material


def _collection(scene, name, created=None):
    for collection in scene.collection.children_recursive:
        if collection.name == name or collection.get("mesh_to_groom_collection") == name:
            return collection
    collection = bpy.data.collections.new(name)
    collection["mesh_to_groom_collection"] = name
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


def _write_groom_tags(hair, is_guide, group, ids, uv):
    for name, values in (("groom_guide", np.full(len(ids), int(is_guide), np.int32)),
                         ("groom_group_id", group), ("groom_id", ids)):
        hair.attributes.new(name, "INT", "CURVE").data.foreach_set("value", values)
    hair.attributes.new("groom_root_uv", "FLOAT2", "CURVE").data.foreach_set("vector", uv.ravel())


def _write_groom_color(hair, rgb):
    rgba = np.ones((len(hair.position_data), 4), np.float32)
    rgba[:, :3] = rgb.reshape(-1, 3)
    hair.attributes.new("groom_color", "FLOAT_COLOR", "POINT").data.foreach_set("color", rgba.ravel())


def _create_guides(guides, scalp, collection, objects, created, show):
    hair = bpy.data.hair_curves.new("Mesh to Groom | XPBD Guides")
    created.append((bpy.data.hair_curves, hair))
    hair[_OWNED] = True
    count, cv, _ = guides.positions.shape
    hair.add_curves([cv] * count)
    hair.set_types(type="POLY")
    hair.position_data.foreach_set("vector", guides.positions.ravel())
    _write_groom_tags(hair, True, guides.group_id, guides.guide_id, guides.root_uv)
    _write_groom_color(hair, guides.color)
    for name, values, dtype, domain, field in (
        ("surface_uv_coordinate", guides.root_uv, "FLOAT2", "CURVE", "vector"),
        ("radius", .5 * guides.width, "FLOAT", "POINT", "value"),
        ("groom_width", guides.width, "FLOAT", "POINT", "value"),
        ("xpbd_root_triangle", guides.root_triangle, "INT", "CURVE", "value"),
        ("xpbd_root_barycentric", guides.root_barycentric, "FLOAT_VECTOR", "CURVE", "vector"),
        ("xpbd_parent_index", guides.parent_index, "INT", "CURVE", "value"),
    ):
        hair.attributes.new(name, dtype, domain).data.foreach_set(field, values.ravel())
    hair.surface, hair.surface_uv_map = scalp, UV_NAME
    obj = bpy.data.objects.new(_GUIDES_NAME, hair)
    objects.append(obj)
    collection.objects.link(obj)
    obj.parent = scalp
    obj[_GUIDES] = True
    obj["groom_group_names"] = list(guides.group_names)
    obj.hide_render = True
    obj.hide_viewport = not show
    obj.display_type = "WIRE"
    return obj


def _write_curves(hair, strands, config, source_colors=None):
    hair.add_curves([config.points_per_strand] * config.strand_count)
    hair.set_types(type="CATMULL_ROM")
    hair.position_data.foreach_set("vector", strands.positions.ravel())
    for name, values, dtype, domain, field in (
        ("radius", strands.radius, "FLOAT", "POINT", "value"),
        ("surface_uv_coordinate", strands.root_uv, "FLOAT2", "CURVE", "vector"),
        ("clump_offset", strands.clump_offset, "FLOAT_VECTOR", "POINT", "vector"),
        ("finish_allowance", strands.finish_allowance, "FLOAT", "POINT", "value"),
        ("volume_layer", strands.layer, "INT", "CURVE", "value"),
        ("volume_depth", strands.depth, "FLOAT", "CURVE", "value"),
        ("feather_tip", strands.feather, "BOOLEAN", "CURVE", "value"),
        ("density_key", strands.density_key, "FLOAT", "CURVE", "value"),
        ("flyaway_key", strands.flyaway_key, "FLOAT", "CURVE", "value"),
        ("source_component", strands.component, "INT", "CURVE", "value"),
        ("ombre_factor", strands.ombre_factor, "FLOAT", "POINT", "value"),
    ):
        hair.attributes.new(name, dtype, domain).data.foreach_set(field, values.ravel())
    if source_colors is not None:
        hair.attributes.new("source_color", "FLOAT_COLOR", "POINT").data.foreach_set("color", source_colors.ravel())
    if strands.ribbon_spread is not None:
        hair.attributes.new("ribbon_spread", "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", strands.ribbon_spread.ravel())
        hair.attributes.new("ribbon_finish", "FLOAT", "POINT").data.foreach_set(
            "value", strands.ribbon_finish.ravel())
    if strands.ribbon_normal is not None:
        hair.attributes.new("ribbon_normal", "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", strands.ribbon_normal.ravel())
    if strands.outward_allowance is not None:
        hair.attributes.new("outward_allowance", "FLOAT", "POINT").data.foreach_set(
            "value", strands.outward_allowance.ravel())
    if strands.attachment_component is not None:
        hair.attributes.new("attachment_component", "INT", "CURVE").data.foreach_set(
            "value", strands.attachment_component)
    if strands.flyaway_gain is not None:
        hair.attributes.new("flyaway_gain", "FLOAT", "POINT").data.foreach_set("value", strands.flyaway_gain.ravel())
    if strands.foreground_tier is not None:
        hair.attributes.new("foreground_tier", "INT", "CURVE").data.foreach_set("value", strands.foreground_tier)
    for name, values in (("updo_region", strands.updo_region), ("braid_bundle", strands.braid_bundle)):
        if values is not None:
            hair.attributes.new(name, "INT", "CURVE").data.foreach_set("value", values)


def _create_accessories(patches, scale, scalp, collection, objects, created, config):
    points, faces, kinds, ventral, offset = [], [], [], [], 0
    for patch in patches:
        points.append(patch.vertices * scale)
        faces.append(patch.indices + offset)
        kinds.extend([patch.accessory_kind] * len(patch.indices))
        z = patch.vertices[:, 2]
        height = (z - z.min()) / np.ptp(z)
        ventral.extend(1. - quintic((height - .23) / .12) if patch.accessory_kind == 1 else np.zeros(len(z)))
        offset += len(patch.vertices)
    mesh = bpy.data.meshes.new(_ACCESSORY_NAME)
    created.append((bpy.data.meshes, mesh))
    mesh[_OWNED] = True
    mesh.from_pydata(np.concatenate(points).tolist(), [], np.concatenate(faces).tolist(), shade_flat=False)
    kind = np.asarray(kinds, np.int32)
    mesh.attributes.new("accessory_kind", "INT", "FACE").data.foreach_set("value", kind)
    mesh.attributes.new("ear_ventral", "FLOAT", "POINT").data.foreach_set("value", np.asarray(ventral, np.float32))
    white = _srgb("F4F6FB")
    if config.shader_mode == "SAPPHIRE_BLUE":
        dorsal, accent = _srgb("274078"), _srgb("4EA8E6")
    elif config.shader_mode == "OMBRE":
        dorsal, accent = _srgb("51332D"), _srgb("D58A43")
    else:
        dorsal, accent = (*config.mid_color, 1.), (*config.tip_color, 1.)
    for i, (label, color, roughness) in enumerate((("Pearl Satin", white, .38), ("Two-tone Ears", dorsal, .65),
                                                   ("Accent Ribbon", accent, .46))):
        material = bpy.data.materials.new("Accessories | " + label)
        created.append((bpy.data.materials, material))
        material[_OWNED] = True
        material.diffuse_color = color
        tree = material.node_tree
        tree.nodes.clear()
        g = _Graph(tree)
        bsdf = g.node("ShaderNodeBsdfPrincipled", 0, 0)
        base = color
        if i == 1:
            attr = g.node("ShaderNodeAttribute", -460, 0)
            attr.attribute_name = "ear_ventral"
            base = _mix_color(g, attr.outputs["Fac"], color, _srgb("EEF3FA"), -230, 0, "Snow rim")
        g.set(bsdf.inputs["Base Color"], base)
        bsdf.inputs["Roughness"].default_value = roughness
        g.set(g.node("ShaderNodeOutputMaterial", 300, 0).inputs["Surface"], bsdf.outputs["BSDF"])
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", kind)
    accessory = bpy.data.objects.new(_ACCESSORY_NAME, mesh)
    objects.append(accessory)
    collection.objects.link(accessory)
    accessory.parent = scalp
    accessory.matrix_parent_inverse = Matrix.Identity(4)
    accessory[_OWNED] = accessory[_ACCESSORY] = True
    accessory.color = white
    return accessory


_H35_AUTO_TRI_THRESHOLD = 500_000
_H35_FRONT_MAP = {"POS_X": "+X", "NEG_X": "-X", "POS_Y": "+Y", "NEG_Y": "-Y"}
_H35_AXIS_ANGLE = {"POS_X": 0.0, "POS_Y": 0.5 * np.pi, "NEG_X": np.pi, "NEG_Y": -0.5 * np.pi}


def _extract_source_mesh_and_basecolor(context, source_obj):
    depsgraph = context.evaluated_depsgraph_get()
    evaluated = source_obj.evaluated_get(depsgraph)
    mesh = evaluated.data
    mesh.calc_loop_triangles()
    if not mesh.loop_triangles:
        raise ValueError(f"{source_obj.name}: evaluated mesh has no triangles")
    n_verts = len(mesh.vertices)
    n_tris = len(mesh.loop_triangles)
    verts = np.empty((n_verts, 3), dtype=np.float32)
    tris = np.empty((n_tris, 3), dtype=np.int32)
    mesh.vertices.foreach_get("co", verts.ravel())
    mesh.loop_triangles.foreach_get("vertices", tris.ravel())
    mw = np.asarray(evaluated.matrix_world, dtype=np.float64)
    verts_w = verts.astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
    if np.linalg.det(mw[:3, :3]) < 0.0:
        tris = tris[:, ::-1].copy()

    uv_faces = None
    basecolor = None
    uv_layer = mesh.uv_layers.active
    if uv_layer is not None and len(uv_layer.data):
        loop_ids = np.empty((n_tris, 3), dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", loop_ids.ravel())
        uv_all = np.empty((len(uv_layer.data), 2), dtype=np.float32)
        uv_layer.data.foreach_get("uv", uv_all.ravel())
        uv_faces = uv_all[loop_ids]

    if uv_faces is not None:
        img = None
        for mat in mesh.materials:
            if mat is None or not mat.use_nodes or mat.node_tree is None:
                continue
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    bc = node.inputs.get("Base Color")
                    if bc is not None and bc.is_linked:
                        src_n = bc.links[0].from_node
                        if src_n.type == "TEX_IMAGE" and src_n.image is not None:
                            img = src_n.image
                            break
            if img is None:
                for node in mat.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image is not None:
                        img = node.image
                        break
            if img is not None:
                break
        if img is not None and img.size[0] > 0 and img.size[1] > 0:
            w, h = int(img.size[0]), int(img.size[1])
            buf = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(buf)
            rgba = buf.reshape(h, w, 4)
            cs = getattr(getattr(img, "colorspace_settings", None), "name", "sRGB")
            if cs == "sRGB":
                c = np.clip(rgba[..., :3], 0.0, 1.0)
                rgba[..., :3] = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
            basecolor = rgba
        else:
            uv_faces = None
    return verts_w, tris, uv_faces, basecolor


def _front_vector_to_axis_name(front_vec: np.ndarray) -> str:
    candidates = (("POS_X", (1.0, 0.0, 0.0)), ("NEG_X", (-1.0, 0.0, 0.0)),
                  ("POS_Y", (0.0, 1.0, 0.0)), ("NEG_Y", (0.0, -1.0, 0.0)))
    return max(candidates, key=lambda item: float(np.dot(front_vec, item[1])))[0]


def _resample_polyline(pts: np.ndarray, m: int, col: np.ndarray | None = None):
    if len(pts) == 1:
        p_out = np.repeat(pts, m, axis=0)
        c_out = None if col is None else np.repeat(col, m, axis=0)
        return p_out, c_out
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(seg)]
    total = float(arc[-1])
    if total <= 1e-10:
        u = np.linspace(0.0, 1.0, len(pts))
    else:
        u = arc / total
    t = np.linspace(0.0, 1.0, m)
    p_out = np.column_stack([np.interp(t, u, pts[:, k]) for k in range(3)])
    if col is None:
        return p_out, None
    c_out = np.column_stack([np.interp(t, u, col[:, k]) for k in range(col.shape[1])])
    return p_out, c_out


def _run_highpoly_h35_pipeline(
    context: bpy.types.Context,
    source_obj: bpy.types.Object,
    head_obj: bpy.types.Object | None,
    config: GroomConfig,
    progress_cb=None,
) -> GroomResult:
    from .highpoly_h35_solver import solve_highpoly_h35_groom

    if progress_cb is not None:
        progress_cb(5.0)
    verts_w, tris, uv_faces, basecolor = _extract_source_mesh_and_basecolor(context, source_obj)
    lo, hi = verts_w.min(axis=0), verts_w.max(axis=0)
    extent = hi - lo
    scale = max(float(np.max(extent)) * 0.55, 1e-4)
    center = 0.5 * (lo + hi)
    center[2] = hi[2] - min(0.28 * float(extent[2]), 0.45 * scale)

    front_arg = _H35_FRONT_MAP.get(config.front_axis)
    guide_budget_map = {"COARSE": 360, "STANDARD": 1150, "ULTRA_FINE": 2000}
    max_guides = guide_budget_map.get(config.flow_precision, 1150)
    step_m = max(0.003 * (scale / 0.25), 1e-4)
    cov_m = max(0.008 * (scale / 0.25), 2.5 * step_m)

    if progress_cb is not None:
        progress_cb(25.0)
    res = solve_highpoly_h35_groom(
        verts_w,
        tris,
        front_axis=front_arg,
        uv_faces=uv_faces,
        basecolor=basecolor,
        image_origin="BOTTOM_LEFT",
        step_size=step_m,
        max_guides=max_guides,
        coverage_radius=cov_m,
        seed=int(config.seed),
    )
    if not res.guides:
        raise ValueError(f"{source_obj.name}: High-Poly H3.5 solver produced 0 valid guides")

    if progress_cb is not None:
        progress_cb(60.0)
    from mathutils.kdtree import KDTree as _KDTree
    from .flow_atlas import transport as _transport
    from .highpoly_h35_solver import sample_point_basecolor as _sample_bc

    front_name = _front_vector_to_axis_name(res.front_axis)
    angle = _H35_AXIS_ANGLE[front_name]
    c_ang, s_ang = np.cos(angle), np.sin(angle)
    axes = np.array(((c_ang, -s_ang, 0.0), (s_ang, c_ang, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)

    n_pts = int(config.points_per_strand)
    n_guides = len(res.guides)
    g_pts = np.empty((n_guides, n_pts, 3), dtype=np.float64)
    g_nrm = np.empty((n_guides, n_pts, 3), dtype=np.float64)
    g_cols = np.ones((n_guides, n_pts, 4), dtype=np.float32)
    fallback_rgb = np.asarray(config.mid_color, dtype=np.float32)
    has_gnrm = res.guide_normals is not None and len(res.guide_normals) == n_guides
    for gi, poly in enumerate(res.guides):
        src_col = None if res.source_color is None else res.source_color[gi]
        rp, rc = _resample_polyline(poly, n_pts, src_col)
        loc_p = (rp - center) @ axes
        g_pts[gi] = loc_p
        if has_gnrm:
            rn, _ = _resample_polyline(res.guide_normals[gi], n_pts)
            rn = rn @ axes
            rn /= np.maximum(np.linalg.norm(rn, axis=-1, keepdims=True), 1e-12)
            for _ in range(4):
                rn[1:-1] = 0.5 * rn[1:-1] + 0.25 * (rn[:-2] + rn[2:])
                rn /= np.maximum(np.linalg.norm(rn, axis=-1, keepdims=True), 1e-12)
            g_nrm[gi] = rn
        else:
            tn, _ = _transport(loc_p)
            g_nrm[gi] = tn
        if rc is not None:
            g_cols[gi, :, :rc.shape[1]] = np.clip(rc, 0.0, 1.0)
        else:
            g_cols[gi, :, :3] = fallback_rgb

    # Build smooth surface-tangent orthonormal frames (Tang, Binorm, Normal) with ZERO axis-flip kinks
    g_tang = np.gradient(g_pts, axis=1)
    g_tang /= np.maximum(np.linalg.norm(g_tang, axis=-1, keepdims=True), 1e-12)
    g_binorm = np.cross(g_tang, g_nrm)
    bn_len = np.linalg.norm(g_binorm, axis=-1, keepdims=True)
    # Fallback via parallel transport if a normal is nearly collinear with tangent
    bad_bn = bn_len[..., 0] < 1e-4
    if np.any(bad_bn):
        for gi in np.flatnonzero(bad_bn.any(axis=1)):
            tn, tb = _transport(g_pts[gi])
            g_nrm[gi] = tn
            g_binorm[gi] = tb
        bn_len = np.linalg.norm(g_binorm, axis=-1, keepdims=True)
    g_binorm /= np.maximum(bn_len, 1e-12)
    g_nrm = np.cross(g_binorm, g_tang)
    g_nrm /= np.maximum(np.linalg.norm(g_nrm, axis=-1, keepdims=True), 1e-12)

    # Precompute co-directional neighbor guide table for continuous inter-guide interpolation (zero bald gaps!)
    g_lens = np.sum(np.linalg.norm(np.diff(g_pts, axis=1), axis=2), axis=1)
    g_mids = g_pts[:, n_pts // 2, :]
    g_mid_t = g_tang[:, n_pts // 2, :]
    g_tree = _KDTree(n_guides)
    for gi in range(n_guides):
        g_tree.insert(g_mids[gi], gi)
    g_tree.balance()
    max_nb_dist = 0.26 * scale
    nb_idx = np.arange(n_guides, dtype=np.int32)
    nb_ok = np.zeros(n_guides, dtype=bool)
    for gi in range(n_guides):
        t0 = g_mid_t[gi]
        l0 = max(float(g_lens[gi]), 1e-6)
        for _, cand_i, dist in g_tree.find_n(g_mids[gi], 10):
            if cand_i == gi or dist > max_nb_dist:
                continue
            if float(np.dot(t0, g_mid_t[cand_i])) < 0.45:
                continue
            lr = float(g_lens[cand_i]) / l0
            if 0.55 <= lr <= 1.80:
                nb_idx[gi] = int(cand_i)
                nb_ok[gi] = True
                break

    # Allocate parent curves proportional to sqrt(guide_length) for uniform, gap-free silky sheets
    n_strands = int(config.strand_count)
    rng = np.random.default_rng(int(config.seed))
    g_weights = np.sqrt(np.maximum(g_lens, 0.02 * scale))
    g_weights /= max(float(g_weights.sum()), 1e-12)
    parents = rng.choice(n_guides, size=n_strands, replace=True, p=g_weights).astype(np.int32)
    partners = nb_idx[parents]
    has_partner = nb_ok[parents]
    blend_alpha = np.where(has_partner, rng.uniform(0.0, 0.72, size=n_strands), 0.0).astype(np.float64)

    s_t = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    # Continuous ribbon envelope: full width at crown roots & mid-shaft (overlapping neighboring guides -> 0 bald gaps),
    # tapering cleanly to wispy points at distal tips, AND softly feathering proximal roots on lower disconnected sub-locks
    # (guide[0, 2] < -0.10 * scale) so lower curls never show blunt square-cut top edges!
    root_env_crown = np.clip(1.36 - 0.36 * (s_t / 0.16), 1.0, 1.36)
    root_env_sub = 0.22 + 0.78 * np.clip(s_t / 0.14, 0.0, 1.0)
    distal_env = np.clip(1.0 - np.power(s_t, 2.8), 0.0, 1.0) ** 0.72
    lat_env_crown = (root_env_crown * distal_env)[None, :]
    lat_env_sub = (root_env_sub * distal_env)[None, :]
    is_lower_sub = g_pts[parents, 0, 2] < (-0.10 * scale)
    dep_env = (1.0 - 0.65 * (s_t ** 2))[None, :]

    u_lat = np.clip(rng.normal(0.0, 0.50, size=n_strands), -1.25, 1.25).astype(np.float64)
    u_dep = (0.04 + 0.86 * rng.random(n_strands)).astype(np.float64)
    # Coherent 3-sub-clump micro-clumping prevents grazing-angle cotton haze on +/-Y lateral silhouettes.
    sub_clump_lat = rng.choice((-0.48, 0.0, 0.48), size=n_strands)
    sub_clump_dep = rng.uniform(0.12, 0.65, size=n_strands)
    clump_pull = (0.24 + 0.36 * (s_t ** 1.3))[None, :]
    loft_s = float(config.volume_loft)
    base_hw = 0.024 * scale * loft_s
    skin_depth = 0.0065 * scale * loft_s

    # Build local-space exterior surface BVH once for conformal cylindrical wrapping (zero flat tangent fins on +/-Y sides!).
    ext_f_ids = np.flatnonzero(res.exterior_faces) if res.exterior_faces.any() else np.arange(len(tris), dtype=np.int32)
    ext_tris_loc = ((verts_w[tris[ext_f_ids]] - center) @ axes).astype(np.float64)
    from mathutils.bvhtree import BVHTree as _BVHTree
    ext_bvh = _BVHTree.FromPolygons(
        ext_tris_loc.reshape(-1, 3).tolist(),
        np.arange(ext_tris_loc.shape[0] * 3, dtype=np.int32).reshape(-1, 3).tolist(),
        all_triangles=True,
    )
    conformal_tol = 0.0015 * (scale / 0.25)
    conformal_snap_max = 0.0055 * (scale / 0.25)
    conformal_clamped = 0
    conformal_total = 0
    conformal_max_det_m = 0.0

    g_phase = rng.uniform(0.0, 2.0 * np.pi, size=n_guides)
    g_freq = rng.uniform(0.6, 1.1, size=n_guides)
    phase = g_phase[parents] + rng.normal(0.0, 0.22, size=n_strands)
    freq = g_freq[parents]
    amp_lat = rng.uniform(0.00018, 0.00065, size=n_strands) * scale
    amp_dep = rng.uniform(0.00008, 0.00035, size=n_strands) * scale
    wave_env = np.sin(np.pi * s_t)[None, :]

    positions = np.empty((n_strands, n_pts, 3), dtype=np.float32)
    surface_positions_loc = np.empty((n_strands, n_pts, 3), dtype=np.float32)
    clump_offset = np.empty((n_strands, n_pts, 3), dtype=np.float32)
    wrap_knots = np.unique(np.r_[np.arange(0, n_pts, 4), n_pts - 1])
    chunk_sz = 8192
    for st_i in range(0, n_strands, chunk_sz):
        ed_i = min(st_i + chunk_sz, n_strands)
        p0 = parents[st_i:ed_i]
        p1 = partners[st_i:ed_i]
        al = blend_alpha[st_i:ed_i, None, None]
        gp = (1.0 - al) * g_pts[p0] + al * g_pts[p1]
        gn = (1.0 - al) * g_nrm[p0] + al * g_nrm[p1]
        gn /= np.maximum(np.linalg.norm(gn, axis=-1, keepdims=True), 1e-12)
        gt = np.gradient(gp, axis=1)
        gt /= np.maximum(np.linalg.norm(gt, axis=-1, keepdims=True), 1e-12)
        gb = np.cross(gt, gn)
        gb /= np.maximum(np.linalg.norm(gb, axis=-1, keepdims=True), 1e-12)
        gn = np.cross(gb, gt)
        gn /= np.maximum(np.linalg.norm(gn, axis=-1, keepdims=True), 1e-12)

        w_arg = freq[st_i:ed_i, None] * np.pi * s_t[None, :] + phase[st_i:ed_i, None]
        lat_env_c = np.where(is_lower_sub[st_i:ed_i, None], lat_env_sub, lat_env_crown)
        u_lat_c = (1.0 - clump_pull) * u_lat[st_i:ed_i, None] + clump_pull * sub_clump_lat[st_i:ed_i, None]
        u_dep_c = (1.0 - 0.65 * clump_pull) * u_dep[st_i:ed_i, None] + (0.65 * clump_pull) * sub_clump_dep[st_i:ed_i, None]
        lat_off = (u_lat_c * base_hw) * lat_env_c + amp_lat[st_i:ed_i, None] * np.sin(w_arg) * wave_env
        dep_off = np.clip(
            (u_dep_c * skin_depth) * dep_env + amp_dep[st_i:ed_i, None] * np.cos(w_arg) * wave_env,
            0.0002 * scale,
            skin_depth,
        )
        surf_p = gp + lat_off[..., None] * gb
        # Conformal lateral wrapping onto same-sheet exterior mesh (n_hit . gn > 0.55) with <=1.5mm detachment clamp.
        b_len = ed_i - st_i
        delta_k = np.zeros((b_len, len(wrap_knots), 3), dtype=np.float64)
        for wi, ki in enumerate(wrap_knots):
            sp_k = surf_p[:, ki, :]
            gp_k = gp[:, ki, :]
            gn_k = gn[:, ki, :]
            for bi in range(b_len):
                hit, hit_n, _, dist = ext_bvh.find_nearest(tuple(sp_k[bi]), conformal_snap_max)
                conformal_total += 1
                if hit is not None and dist is not None:
                    ndot = hit_n[0] * gn_k[bi, 0] + hit_n[1] * gn_k[bi, 1] + hit_n[2] * gn_k[bi, 2]
                    if ndot > 0.55:
                        if dist <= conformal_tol:
                            delta_k[bi, wi, 0] = 0.78 * (hit[0] - sp_k[bi, 0])
                            delta_k[bi, wi, 1] = 0.78 * (hit[1] - sp_k[bi, 1])
                            delta_k[bi, wi, 2] = 0.78 * (hit[2] - sp_k[bi, 2])
                            if dist > conformal_max_det_m:
                                conformal_max_det_m = float(dist)
                        else:
                            # Pull tangent overshoot back toward guide curve + snapped surface
                            pull = min(0.85, (dist - conformal_tol) / max(dist, 1e-9))
                            tgt_x = (1.0 - pull) * hit[0] + pull * gp_k[bi, 0]
                            tgt_y = (1.0 - pull) * hit[1] + pull * gp_k[bi, 1]
                            tgt_z = (1.0 - pull) * hit[2] + pull * gp_k[bi, 2]
                            delta_k[bi, wi, 0] = tgt_x - sp_k[bi, 0]
                            delta_k[bi, wi, 1] = tgt_y - sp_k[bi, 1]
                            delta_k[bi, wi, 2] = tgt_z - sp_k[bi, 2]
                            conformal_clamped += 1
                    else:
                        # Crossed a sheet crease: pull laterally back toward parent guide
                        delta_k[bi, wi] = 0.75 * (gp_k[bi] - sp_k[bi])
                        conformal_clamped += 1
                else:
                    delta_k[bi, wi] = 0.75 * (gp_k[bi] - sp_k[bi])
                    conformal_clamped += 1
        all_k_idx = np.arange(n_pts, dtype=np.float64)
        right_w = np.clip(np.searchsorted(wrap_knots, all_k_idx), 1, len(wrap_knots) - 1)
        left_w = right_w - 1
        t_w = (all_k_idx - wrap_knots[left_w]) / np.maximum(wrap_knots[right_w] - wrap_knots[left_w], 1.0)
        delta_full = (1.0 - t_w[None, :, None]) * delta_k[:, left_w, :] + t_w[None, :, None] * delta_k[:, right_w, :]
        surf_p = surf_p + delta_full
        pos_c = surf_p - dep_off[..., None] * gn
        surface_positions_loc[st_i:ed_i] = surf_p.astype(np.float32)
        positions[st_i:ed_i] = pos_c.astype(np.float32)
        clump_offset[st_i:ed_i] = (-(lat_off[..., None] * gb) * 0.30).astype(np.float32)

    # Volume-preserving Taubin (lambda=+0.45, mu=-0.47) curve fairing for silky smooth strands
    for _ in range(4):
        positions[:, 1:-1] = positions[:, 1:-1] + 0.45 * (0.5 * (positions[:, :-2] + positions[:, 2:]) - positions[:, 1:-1])
        positions[:, 1:-1] = positions[:, 1:-1] - 0.47 * (0.5 * (positions[:, :-2] + positions[:, 2:]) - positions[:, 1:-1])

    # Sample true POINT-domain exterior BaseColor at EVERY strand's actual displaced exterior surface position
    # (sample strided knots + linear interpolate to all n_pts for 2x faster high-poly solve!)
    if basecolor is not None and uv_faces is not None and res.exterior_faces.any():
        ext_f_ids = np.flatnonzero(res.exterior_faces)
        ext_centers = verts_w[tris[ext_f_ids]].mean(axis=1)
        f_tree = _KDTree(len(ext_f_ids))
        for fi_local, fc in enumerate(ext_centers):
            f_tree.insert(fc, fi_local)
        f_tree.balance()
        axes_t = axes.T
        knot_idx = np.unique(np.r_[np.arange(0, n_pts, 2), n_pts - 1])
        sub_surf_w = surface_positions_loc[:, knot_idx, :].reshape(-1, 3).astype(np.float64) @ axes_t + center
        nearest_f = np.empty(len(sub_surf_w), dtype=np.int32)
        for pi_idx, pt_w in enumerate(sub_surf_w):
            _, fi_local, _ = f_tree.find(pt_w)
            nearest_f[pi_idx] = ext_f_ids[fi_local]
        bary_mid = np.full((len(sub_surf_w), 3), 1.0 / 3.0, dtype=np.float64)
        sampled_sub = _sample_bc(basecolor, uv_faces, nearest_f, bary_mid, origin="BOTTOM_LEFT", wrap="REPEAT")
        sampled_sub = np.clip(sampled_sub.reshape(n_strands, len(knot_idx), -1), 0.0, 1.0)
        source_colors = np.ones((n_strands, n_pts, 4), dtype=np.float32)
        ch = sampled_sub.shape[2]
        if len(knot_idx) == n_pts:
            source_colors[..., :ch] = sampled_sub
        else:
            all_k = np.arange(n_pts, dtype=np.float32)
            right = np.clip(np.searchsorted(knot_idx, all_k), 1, len(knot_idx) - 1)
            left = right - 1
            t_k = (all_k - knot_idx[left]) / np.maximum(knot_idx[right] - knot_idx[left], 1.0)
            source_colors[..., :ch] = (
                (1.0 - t_k[None, :, None]) * sampled_sub[:, left, :] + t_k[None, :, None] * sampled_sub[:, right, :]
            )
        source_colors[:, 1:-1, :3] = (
            0.70 * source_colors[:, 1:-1, :3] + 0.15 * (source_colors[:, :-2, :3] + source_colors[:, 2:, :3])
        )
    else:
        source_colors = ((1.0 - blend_alpha[:, None, None]) * g_cols[parents] + blend_alpha[:, None, None] * g_cols[partners]).astype(np.float32)

    # Calibrated silky fiber radii (matching verified H35 plushness; never chunky 3mm worms!)
    r_scale = (scale / 0.25) if config.auto_scale_radius else 1.0
    r_prof = np.interp(s_t, [0.0, 0.08, 0.72, 0.92, 1.0], [0.00056, 0.00060, 0.00048, 0.00024, 0.00009]) * r_scale
    r_var = rng.uniform(0.85, 1.15, size=(n_strands, 1))
    radii = (r_var * r_prof[None, :]).astype(np.float32)
    ombre = np.broadcast_to(s_t[None, :].astype(np.float32), (n_strands, n_pts)).copy()
    depth = np.clip(1.0 - u_dep, 0.0, 1.0).astype(np.float32)
    density_key = rng.random(n_strands).astype(np.float32)
    flyaway_key = rng.random(n_strands).astype(np.float32)
    finish_allowance = np.full((n_strands, n_pts), 0.0032 * scale, dtype=np.float32)
    # Compute true spherical scalp root UVs from each curve's root position for DeformCurvesOnSurface binding.
    roots_loc = positions[:, 0, :].astype(np.float64)
    r_len = np.maximum(np.linalg.norm(roots_loc, axis=1), 1e-8)
    th_r = np.arccos(np.clip(roots_loc[:, 2] / r_len, -1.0, 1.0))
    ph_r = np.arctan2(roots_loc[:, 1], roots_loc[:, 0])
    uv_rad = np.clip(0.45 * (th_r / 1.65), 0.0, 0.48)
    root_uv = np.column_stack((0.5 + uv_rad * np.cos(ph_r), 0.5 + uv_rad * np.sin(ph_r))).astype(np.float32)

    if progress_cb is not None:
        progress_cb(82.0)

    new_objects, created = [], []
    collection = _collection(context.scene, config.collection_name, created)
    previous = [obj for obj in collection.objects if obj.get(_GROOM) or obj.get(_SCALP) or obj.get(_ACCESSORY)
                or is_guide_groom(obj)]
    previous.extend(g for g in map(find_groom_guides, tuple(previous)) if g is not None and g not in previous)
    reference_color = np.median(source_colors[::max(1, n_strands // 1024), :, :3], axis=(0, 1)).tolist()

    try:
        # Lightweight spherical UV scalp centered on head frame
        phi_g = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        th_g = np.linspace(0.08, 1.65, 12)
        s_verts, s_uv, s_faces = [], [], []
        r_cap = 0.24 * scale
        for ti, th in enumerate(th_g):
            for pi, ph in enumerate(phi_g):
                s_verts.append((r_cap * np.sin(th) * np.cos(ph), r_cap * np.sin(th) * np.sin(ph), r_cap * np.cos(th)))
                s_uv.append((0.5 + 0.45 * (th / 1.65) * np.cos(ph), 0.5 + 0.45 * (th / 1.65) * np.sin(ph)))
        for ti in range(len(th_g) - 1):
            for pi in range(len(phi_g)):
                p_next = (pi + 1) % len(phi_g)
                a = ti * len(phi_g) + pi
                b = ti * len(phi_g) + p_next
                c = (ti + 1) * len(phi_g) + p_next
                d = (ti + 1) * len(phi_g) + pi
                s_faces.append((a, b, c))
                s_faces.append((a, c, d))
        s_uv_arr = np.asarray(s_uv, dtype=np.float32)
        s_faces_arr = np.asarray(s_faces, dtype=np.int32)
        smesh = bpy.data.meshes.new("Mesh to Groom | UV Scalp")
        created.append((bpy.data.meshes, smesh))
        smesh[_OWNED] = True
        smesh.from_pydata(s_verts, [], s_faces, shade_flat=False)
        smesh.update()
        uv = smesh.uv_layers.new(name=UV_NAME)
        uv.uv.foreach_set("vector", np.ascontiguousarray(s_uv_arr[s_faces_arr]).ravel())
        scalp = bpy.data.objects.new(_SCALP_NAME, smesh)
        new_objects.append(scalp)
        collection.objects.link(scalp)
        scalp[_SCALP] = True
        scalp["source_color_reference"] = reference_color
        scalp.location = center.tolist()
        scalp.rotation_euler.z = angle
        scalp.add_rest_position_attribute = True
        scalp.hide_render = True
        scalp.hide_viewport = False
        scalp.hide_select = True

        hair = bpy.data.hair_curves.new("Mesh to Groom | Native Fibers (H3.5)")
        created.append((bpy.data.hair_curves, hair))
        hair[_OWNED] = True
        hair.add_curves([n_pts] * n_strands)
        hair.set_types(type="CATMULL_ROM")
        hair.position_data.foreach_set("vector", positions.ravel())
        for name, values, dtype, domain, field in (
            ("radius", radii, "FLOAT", "POINT", "value"),
            ("surface_uv_coordinate", root_uv, "FLOAT2", "CURVE", "vector"),
            ("clump_offset", clump_offset, "FLOAT_VECTOR", "POINT", "vector"),
            ("finish_allowance", finish_allowance, "FLOAT", "POINT", "value"),
            ("volume_depth", depth, "FLOAT", "CURVE", "value"),
            ("density_key", density_key, "FLOAT", "CURVE", "value"),
            ("flyaway_key", flyaway_key, "FLOAT", "CURVE", "value"),
            ("ombre_factor", ombre, "FLOAT", "POINT", "value"),
            ("source_color", source_colors, "FLOAT_COLOR", "POINT", "color"),
            ("surface_color", source_colors, "FLOAT_COLOR", "POINT", "color"),
        ):
            hair.attributes.new(name, dtype, domain).data.foreach_set(field, values.ravel())

        # Build scalp-pinned XPBD guides (150..450) & groom tags so UE5 Groom Alembic export works natively on H3.5!
        guide = None
        n_xpbd_guides = 0
        group_names = ("Hair",)
        if config.generate_guides:
            from .types import GuideData as _GuideData
            s_verts_arr = np.asarray(s_verts, dtype=np.float64)
            s_bvh = _BVHTree.FromPolygons(s_verts_arr.tolist(), s_faces_arr.tolist(), all_triangles=True)
            target_g = max(150, min(450, int(config.guide_count)))
            g_cv = max(16, min(96, int(config.points_per_guide)))
            # Pick evenly-spaced smooth candidate strands from positions
            cand_order = np.linspace(0, n_strands - 1, min(n_strands, target_g * 3), dtype=np.int32)
            sel_pts, sel_uv, sel_col, sel_w, sel_tri, sel_bary, sel_par = [], [], [], [], [], [], []
            for si_g in cand_order.tolist():
                raw_c = positions[si_g].astype(np.float64)
                col_c = source_colors[si_g, :, :3].astype(np.float64)
                if len(raw_c) != g_cv:
                    raw_c, col_c = _resample_polyline(raw_c, g_cv, col_c)
                hit, _, fi_s, _ = s_bvh.find_nearest(tuple(raw_c[0]))
                if hit is None or fi_s is None:
                    continue
                tri_v = s_verts_arr[s_faces_arr[fi_s]]
                p_hit = np.array((hit[0], hit[1], hit[2]), dtype=np.float64)
                # Compute exact clamped barycentric coordinates on triangle (v0, v1, v2)
                e0 = tri_v[1] - tri_v[0]
                e1 = tri_v[2] - tri_v[0]
                ep = p_hit - tri_v[0]
                d00, d01, d11 = float(e0 @ e0), float(e0 @ e1), float(e1 @ e1)
                d20, d21 = float(ep @ e0), float(ep @ e1)
                denom = d00 * d11 - d01 * d01
                if abs(denom) < 1e-12:
                    bary = np.array((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), dtype=np.float64)
                else:
                    bv = (d11 * d20 - d01 * d21) / denom
                    bw = (d00 * d21 - d01 * d20) / denom
                    bu = 1.0 - bv - bw
                    bary = np.clip(np.array((bu, bv, bw), dtype=np.float64), 0.0, 1.0)
                    bary /= max(float(bary.sum()), 1e-12)
                p_pin = bary[0] * tri_v[0] + bary[1] * tri_v[1] + bary[2] * tri_v[2]
                uv_pin = (bary[0] * s_uv_arr[s_faces_arr[fi_s, 0]] +
                          bary[1] * s_uv_arr[s_faces_arr[fi_s, 1]] +
                          bary[2] * s_uv_arr[s_faces_arr[fi_s, 2]])
                # Smoothly anchor root onto p_pin without sharp <90deg reversals
                g_curve = raw_c.copy()
                shift_r = p_pin - g_curve[0]
                blend_r = np.power(np.linspace(1.0, 0.0, g_cv), 2.5)[:, None]
                g_curve = g_curve + blend_r * shift_r[None, :]
                g_curve[0] = p_pin
                # Light fairing on interior knots to guarantee strictly smooth <90deg turns for XPBD
                for _ in range(3):
                    g_curve[1:-1] = 0.50 * g_curve[1:-1] + 0.25 * (g_curve[:-2] + g_curve[2:])
                g_curve[0] = p_pin
                steps_g = np.diff(g_curve, axis=0)
                rest_g = np.linalg.norm(steps_g, axis=1)
                if float(rest_g.min()) <= 1e-6:
                    continue
                dirs_g = steps_g / rest_g[:, None]
                if float(np.sum(dirs_g[1:] * dirs_g[:-1], axis=1).min()) <= 0.15:
                    continue
                w_prof = 2.0 * np.interp(np.linspace(0.0, 1.0, g_cv), s_t, radii[si_g]).astype(np.float32)
                sel_pts.append(g_curve.astype(np.float32))
                sel_uv.append(uv_pin.astype(np.float32))
                sel_col.append(np.clip(col_c, 0.0, 1.0).astype(np.float32))
                sel_w.append(np.maximum(w_prof, 1e-5))
                sel_tri.append(int(fi_s))
                sel_bary.append(bary.astype(np.float32))
                sel_par.append(int(si_g))
                if len(sel_pts) >= target_g:
                    break
            if len(sel_pts) >= 150:
                n_xpbd_guides = len(sel_pts)
                guide_data = _GuideData(
                    positions=np.stack(sel_pts, axis=0),
                    root_uv=np.stack(sel_uv, axis=0),
                    group_id=np.zeros(n_xpbd_guides, dtype=np.int32),
                    guide_id=np.arange(n_xpbd_guides, dtype=np.int32),
                    width=np.stack(sel_w, axis=0),
                    color=np.stack(sel_col, axis=0),
                    root_triangle=np.asarray(sel_tri, dtype=np.int32),
                    root_barycentric=np.stack(sel_bary, axis=0),
                    parent_index=np.asarray(sel_par, dtype=np.int32),
                    group_names=group_names,
                )
                guide = _create_guides(guide_data, scalp, collection, new_objects, created, config.show_guides)

        _write_groom_tags(
            hair,
            False,
            np.zeros(n_strands, dtype=np.int32),
            np.arange(n_xpbd_guides, n_xpbd_guides + n_strands, dtype=np.int32),
            root_uv,
        )
        _write_groom_color(hair, source_colors[..., :3])
        hair.surface, hair.surface_uv_map = scalp, UV_NAME
        groom = bpy.data.objects.new(_GROOM_NAME, hair)
        new_objects.append(groom)
        collection.objects.link(groom)
        groom.parent = scalp
        groom.matrix_parent_inverse = Matrix.Identity(4)
        groom[_GROOM] = True
        if guide is not None:
            groom[_GUIDES_LINK] = guide
        groom["groom_group_names"] = list(group_names)
        groom["source_color_reference"] = reference_color
        groom["detected_front_axis"] = front_name
        groom["scale_to_canon"] = scale
        groom["solver_profile"] = "TRIPO_H35_HIGHPOLY"
        groom["h35_guide_count"] = n_guides
        groom["h35_conformal_wrapped"] = True
        build_or_update_hair_material(groom, config)
        _modifiers(groom, config, scale, created)
    except Exception:
        owned_ids = {block for _, block in created}
        materials = [(bpy.data.materials, m) for o in new_objects for m in o.data.materials
                     if m is not None and m not in owned_ids]
        for obj in reversed(new_objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        if created and created[0][1] == collection:
            context.scene.collection.children.unlink(collection)
        _remove_owned((*created, *materials))
        raise

    _remove_generated(previous)
    scalp.name, groom.name = _SCALP_NAME, _GROOM_NAME
    for obj in bpy.data.objects:
        obj.select_set(False)
    if config.hide_source_mesh:
        source_obj.hide_set(True)
        source_obj.hide_render = True
    groom.select_set(True)
    context.view_layer.objects.active = groom
    if progress_cb is not None:
        progress_cb(100.0)
    stats = {
        **res.diagnostics,
        "solver_profile": "TRIPO_H35_HIGHPOLY",
        "input_triangles": int(len(tris)),
        "source_ribbons": n_guides,
        "guide_count": n_guides,
        "point_domain_color": bool(res.source_color is not None),
        "conformal_child_wrapped": True,
        "conformal_child_clamped_fraction": round(conformal_clamped / max(conformal_total, 1), 4),
        "conformal_child_max_detachment_mm": round(1000.0 * conformal_max_det_m, 4),
        "scale_to_canon": scale,
    }
    return GroomResult(
        groom_object_name=groom.name,
        scalp_object_name=scalp.name,
        collection_name=collection.name,
        detected_front_axis=front_name,
        curve_count=n_strands,
        points_per_curve=n_pts,
        source_ribbons=n_guides,
        cavity_folds_excluded=int(res.diagnostics.get("cavity_faces", 0) + res.diagnostics.get("face_plug_faces", 0)),
        stats=stats,
    )


def preview_certified_hair_flow(
    context: bpy.types.Context,
    source_obj: bpy.types.Object,
    config: GroomConfig,
):
    """Build native Blender Curves '<Source>_FlowPreview' from certified Morse-branch flow."""
    from .tip_reverse_ldf import build_intrinsic_hair_flow, sample_certified_flow_guides

    analysis = analyze_source(context, source_obj, None, config)
    flow = build_intrinsic_hair_flow(analysis)
    guides, sample_diag = sample_certified_flow_guides(
        flow,
        precision=config.flow_precision,
        max_guides=None,
        seed=int(config.seed),
    )
    frame = analysis.frame
    axes_t = frame.axes.T
    origin = frame.origin_world
    scale = float(frame.scale_to_canon)

    preview_name = f"{source_obj.name}_FlowPreview"
    collection = _collection(context.scene, config.collection_name)
    existing = bpy.data.objects.get(preview_name)
    if existing is not None:
        old_data = existing.data
        bpy.data.objects.remove(existing, do_unlink=True)
        if old_data is not None and old_data.users == 0:
            bpy.data.hair_curves.remove(old_data)

    hair = bpy.data.hair_curves.new(preview_name)
    hair[_OWNED] = True
    if guides:
        lengths = [len(poly) for poly in guides]
        hair.add_curves(lengths)
        hair.set_types(type="POLY")
        pts_w = np.concatenate([(np.asarray(poly, dtype=np.float64) * scale) @ axes_t + origin for poly in guides], axis=0)
        hair.position_data.foreach_set("vector", pts_w.astype(np.float32).ravel())
        radii = np.full(len(pts_w), 0.0014 * scale, dtype=np.float32)
        hair.attributes.new("radius", "FLOAT", "POINT").data.foreach_set("value", radii)

    mat_name = "Mesh to Groom | Flow Preview"
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(mat_name)
        mat[_OWNED] = True
        mat.use_nodes = True
        tree = mat.node_tree
        tree.nodes.clear()
        g = _Graph(tree)
        emit = g.node("ShaderNodeEmission", 0, 0)
        emit.inputs["Color"].default_value = (0.12, 0.90, 0.85, 1.0)
        emit.inputs["Strength"].default_value = 1.6
        g.set(g.node("ShaderNodeOutputMaterial", 260, 0).inputs["Surface"], emit.outputs["Emission"])
        mat.diffuse_color = (0.12, 0.90, 0.85, 1.0)
    hair.materials.append(mat)

    obj = bpy.data.objects.new(preview_name, hair)
    collection.objects.link(obj)
    obj[_OWNED] = True
    obj["mesh_to_groom_flow_preview"] = True
    obj["flow_precision"] = config.flow_precision
    fdiag = dict(getattr(flow, "flow_diagnostics", {}))
    combined = {**fdiag, **sample_diag, "flow_precision": config.flow_precision}
    for k in ("closed_cycle_count", "min_cone_dot", "branch_count", "saddle_count",
              "guide_count", "max_uncovered_radius_mm", "step_invariance_ratio"):
        if k in combined and combined[k] is not None:
            obj[k] = combined[k]
    obj.color = (0.12, 0.90, 0.85, 1.0)
    return obj, combined


def run_groom_pipeline(
    context: bpy.types.Context,
    source_obj: bpy.types.Object,
    head_obj: bpy.types.Object | None,
    config: GroomConfig,
    progress_cb=None,
) -> GroomResult:
    if config.source_profile == "TRIPO_H35_HIGHPOLY":
        return _run_highpoly_h35_pipeline(context, source_obj, head_obj, config, progress_cb=progress_cb)
    if config.source_profile == "AUTO":
        eval_mesh = source_obj.evaluated_get(context.evaluated_depsgraph_get()).data
        eval_mesh.calc_loop_triangles()
        if len(eval_mesh.loop_triangles) >= _H35_AUTO_TRI_THRESHOLD:
            return _run_highpoly_h35_pipeline(context, source_obj, head_obj, config, progress_cb=progress_cb)
    if progress_cb is not None:
        progress_cb(0.)
    analysis = analyze_source(context, source_obj, head_obj, config)
    effective = resolve_auto_budget(analysis, config)
    if progress_cb is not None:
        progress_cb(26.)
    strands = synthesize_strands(analysis, effective)
    # v4.2.0: 100% pure Hair Curves lateral/cheek + central-posterior undercoat refiner
    # (strictly zero visible MESH lining objects; scalp remains hide_render=True).
    strands, _ = refine_p2_lateral_and_cheek(analysis, strands, effective)
    effective = replace(effective, strand_count=len(strands.positions))
    stats = {**analysis.stats, **strands.stats}
    source_colors, sampled_slots = sample_source_colors(context, source_obj, analysis.frame, strands.positions,
                                                        effective.root_color, provenance=analysis.face_provenance)
    stats["source_color_sampled_slots"] = list(sampled_slots)
    reference_color = np.median(source_colors[::max(1, effective.strand_count // 2048), :, :3], axis=(0, 1)).tolist()
    if progress_cb is not None:
        progress_cb(80.)

    new_objects, created = [], []
    collection = _collection(context.scene, config.collection_name, created)
    previous = [obj for obj in collection.objects if obj.get(_GROOM) or obj.get(_SCALP) or obj.get(_ACCESSORY)
                or is_guide_groom(obj)]
    previous.extend(g for g in map(find_groom_guides, tuple(previous)) if g is not None and g not in previous)
    keep = next((tuple(obj.data.materials) for obj in previous if obj.get(_GROOM)), ()) if config.shader_mode == "KEEP" else ()
    keep_cap = next((obj for obj in previous if obj.get(_SCALP)), None) if config.shader_mode == "KEEP" else None
    frame = analysis.frame
    proxy = analysis.scalp
    accessory = guide = None
    try:
        mesh = bpy.data.meshes.new("Mesh to Groom | UV Scalp")
        created.append((bpy.data.meshes, mesh))
        mesh[_OWNED] = True
        mesh.from_pydata(proxy.vertices.tolist(), [], proxy.faces.tolist(), shade_flat=False)
        mesh.update()
        uv = mesh.uv_layers.new(name=UV_NAME)
        uv.uv.foreach_set("vector", np.ascontiguousarray(proxy.uv[proxy.faces]).ravel())
        if head_obj is None and analysis.updo is None:
            mesh.attributes.new(_MATTE_MASK, "FLOAT", "POINT").data.foreach_set("value", _matte_mask(analysis))
        scalp = bpy.data.objects.new(_SCALP_NAME, mesh)
        new_objects.append(scalp)
        collection.objects.link(scalp)
        scalp[_SCALP] = True
        scalp["source_color_reference"] = reference_color
        if analysis.cascade:
            scalp[_CASCADE_RIM] = True
        if head_obj is not None:
            scalp["mesh_to_groom_fitted_head"] = head_obj
        scalp.location = frame.origin_world.tolist()
        scalp.rotation_euler.z = frame.angle
        scalp.add_rest_position_attribute = True
        # These grooms have a real fiber undercoat. The fitted UV cage is a
        # binding surface, not a substitute head visible through the fringe.
        scalp.hide_render = head_obj is not None or analysis.updo is not None or analysis.flow_mode == "CONNECTED"
        scalp.hide_viewport = False
        scalp.hide_select = True
        if analysis.accessories:
            accessory = _create_accessories(analysis.accessories, frame.scale_to_canon, scalp, collection,
                                            new_objects, created, config)

        hair = bpy.data.hair_curves.new("Mesh to Groom | Native Fibers")
        created.append((bpy.data.hair_curves, hair))
        hair[_OWNED] = True
        _write_curves(hair, strands, effective, source_colors)
        groups, group_names = _guide_regions(strands, analysis)
        n_guides = 0 if strands.guides is None else len(strands.guides.positions)
        _write_groom_tags(hair, False, groups, np.arange(n_guides, n_guides + len(groups), dtype=np.int32),
                          strands.root_uv)
        if config.shader_mode == "SOURCE_TEXTURE":
            _write_groom_color(hair, source_colors[..., :3])
        else:
            palette = (config.root_color, config.mid_color, config.tip_color)
            stops = (0., config.ombre_start, 1.)
            _write_groom_color(hair, np.stack([np.interp(strands.ombre_factor, stops, rgb)
                                              for rgb in zip(*palette)], axis=-1))
        if strands.guides is not None:
            guide = _create_guides(strands.guides, scalp, collection, new_objects, created, config.show_guides)
        del strands
        del source_colors
        hair.surface = scalp
        hair.surface_uv_map = UV_NAME
        hair.use_sculpt_collision = True
        hair.surface_collision_distance = config.head_clearance_mm * .001 * frame.scale_to_canon
        hair.use_mirror_x = hair.use_mirror_y = hair.use_mirror_z = False
        groom = bpy.data.objects.new(_GROOM_NAME, hair)
        new_objects.append(groom)
        collection.objects.link(groom)
        groom.parent = scalp
        groom.matrix_parent_inverse = Matrix.Identity(4)
        groom[_GROOM] = True
        if guide is not None:
            groom[_GUIDES_LINK] = guide
        groom["groom_group_names"] = list(group_names)
        stats["guide_count"] = n_guides
        groom["source_color_reference"] = reference_color
        groom["detected_front_axis"] = frame.front_axis
        groom["scale_to_canon"] = frame.scale_to_canon
        groom["parting_mode"] = analysis.parting_profile.mode
        groom["parting_detected_mode"] = analysis.parting_profile.detected_mode
        groom["parting_confidence"] = analysis.parting_profile.confidence
        groom["cranial_roof_fill"] = bool(analysis.roof_fill)
        groom["source_ribbons"] = stats["source_ribbons"]
        if stats.get("cranial_parents", 0):
            groom["cranial_parents"] = stats["cranial_parents"]
        if analysis.gathered_crown is not None:
            groom["gathered_crown_components"] = analysis.stats["gathered_crown_components"]
            groom["gathered_attachments"] = analysis.stats["gathered_attachments"]
            groom["gathered_parents"] = stats["gathered_parents"]
            groom["unrouted_shell_area_fraction"] = stats["unrouted_shell_area_fraction"]
        if analysis.updo is not None:
            groom["bun_style"] = stats.get("bun_style", config.bun_style)
            groom["updo_bun_center"] = stats["updo_bun_center"]
            groom["updo_bun_radii"] = stats["updo_bun_radii"]
            groom["updo_bun_axis"] = stats["updo_bun_axis"]
            braid = analysis.updo.hanging
            if braid is not None:
                groom["updo_braid_center"] = braid.center[2*len(braid.center)//3].tolist()
                groom["updo_braid_outward"] = braid.outward[len(braid.outward)//2].tolist()
        groom["cavity_folds_excluded"] = analysis.cavity_folds_excluded
        groom["accessory_components_separated"] = len(analysis.accessories)
        groom["face_trimmed_strands"] = stats["face_trimmed_strands"]
        groom["volume_layer_counts"] = stats["layer_counts"]
        for material in keep:
            hair.materials.append(material)
        if keep_cap is not None:
            for material in keep_cap.data.materials:
                mesh.materials.append(material)
            scalp.color = keep_cap.color
        build_or_update_hair_material(groom, config)
        _modifiers(groom, config, frame.scale_to_canon, created)
    except Exception:
        owned_ids = {block for _, block in created}
        materials = [(bpy.data.materials, m) for o in new_objects for m in o.data.materials
                     if m is not None and m not in owned_ids]
        for obj in reversed(new_objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        if created and created[0][1] == collection:
            context.scene.collection.children.unlink(collection)
        _remove_owned((*created, *materials))
        raise

    _remove_generated(previous)
    scalp.name, groom.name = _SCALP_NAME, _GROOM_NAME
    if guide is not None:
        guide.name = _GUIDES_NAME
        stats["guide_object_name"] = guide.name
    if config.shader_mode != "KEEP" and bpy.data.materials.get(_SCALP_MATERIAL) is None:
        scalp.data.materials[0].name = _SCALP_MATERIAL
    if accessory is not None:
        accessory.name = _ACCESSORY_NAME
    for obj in bpy.data.objects:
        obj.select_set(False)
    if config.hide_source_mesh:
        source_obj.hide_set(True)
        source_obj.hide_render = True
    groom.select_set(True)
    context.view_layer.objects.active = groom
    if progress_cb is not None:
        progress_cb(100.)
    return GroomResult(
        groom_object_name=groom.name, scalp_object_name=scalp.name, collection_name=collection.name,
        detected_front_axis=frame.front_axis, curve_count=effective.strand_count, points_per_curve=effective.points_per_strand,
        source_ribbons=stats["source_ribbons"], cavity_folds_excluded=analysis.cavity_folds_excluded,
        accessory_components_separated=len(analysis.accessories), accessory_object_name=accessory.name if accessory else "",
        face_trimmed_strands=stats["face_trimmed_strands"], stats=stats,
    )


def attach_scalp_shrinkwrap(scalp_obj, head_obj, offset_mm=.5) -> None:
    # Nearest-surface Shrinkwrap measures offset in the target's local frame.
    linear = np.array(head_obj.matrix_world.to_3x3(), dtype=np.float64)
    scale = float(np.linalg.svd(linear, compute_uv=False)[0])
    if abs(np.linalg.det(linear)) <= 1e-20:
        raise ValueError("Shrinkwrap requires a nonsingular head transform")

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
    mod.wrap_mode = "OUTSIDE" if scalp_obj.get("mesh_to_groom_fitted_head") == head_obj else "OUTSIDE_SURFACE"
    mod.offset = offset_mm * .001 / scale
    scalp_obj.hide_render = True


_STUDIO_BACKGROUND = _srgb("787B7F")


def setup_studio_lighting(context, target_obj) -> str:
    scene = context.scene
    collection = _collection(scene, "Mesh to Groom | Preview Studio")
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
    if hasattr(scene, "cycles_curves"):
        scene.cycles_curves.shape = "THICK"
    scene.view_settings.view_transform = "AgX"
    return collection.name
