"""Own Blender datablocks, modifiers, shaders, and the pipeline's public entry points."""

from __future__ import annotations

import ctypes
import json

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import native_bridge
UV_NAME = 'UVMap'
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
_SCALP_NAME = "Groom | Scalp"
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
    rooted = "groom_core" in groom.data.attributes
    t = (g.attribute("ombre_factor", "FLOAT", -1100, -200) if rooted else
         g.node("GeometryNodeSplineParameter", -1100, -200).outputs["Factor"])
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
    outward = g.vector("NORMALIZE", -380, -60, g.attribute("surf_normal", "FLOAT_VECTOR", -610, -80))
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
    total = g.vector("SCALE", 1400, -170, total, child)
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
        drifted = g.vector("ADD", 860, -1640, volume, g.vector("SCALE", 640, -1640, center_shift, child))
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
    authored_radius = g.math("MULTIPLY", -400, 320, rad, radius_scale)
    if rooted:
        core = g.attribute("groom_core", "BOOLEAN", -825, 485)
        hide_core = g.node("GeometryNodeSetCurveRadius", 10, 620, "Hide internal root controls")
        g.set(hide_core.inputs["Curve"], radius.outputs["Curve"])
        g.set(hide_core.inputs["Selection"], core)
        hide_core.inputs["Radius"].default_value = 0.
    g.set(radius.inputs["Radius"], authored_radius)
    gap = g.attribute("finish_allowance", "FLOAT", 935, -620)
    magnitude = g.math("MINIMUM", 1360, -415, gap, g.vector("LENGTH", 1155, -415, total))
    offset = g.vector("SCALE", 1575, -170, g.vector("NORMALIZE", 1155, -160, total), magnitude)
    if "outward_allowance" in groom.data.attributes:
        offset = _outward_finish(g, total, offset, outward, t, seed, child, child_idx, inp["Flyaways"], scale,
                                 airy="ribbon_normal" in groom.data.attributes)
    position = g.node("GeometryNodeSetPosition", 1575, 620, "Preserve roots and clearance")
    g.set(position.inputs["Geometry"], (hide_core if rooted else radius).outputs["Curve"])
    g.set(position.inputs["Offset"], offset)
    g.set(g.node("NodeGroupOutput", 1810, 620).inputs["Geometry"], position.outputs["Geometry"])
    finish = groom.modifiers.new("Finish | Density, Radius, Clump, Flyaways", "NODES")
    finish.node_group = group
    finish.show_in_editmode = True

def _add_surface_deform(obj, created):
    group = bpy.data.node_groups.new("Deform Curves on Surface | UVMap", "GeometryNodeTree")
    group[_OWNED] = True
    group["mesh_to_groom_surface_deform"] = True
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
    return shadow, relative, radius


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
    def cavity_tint(color, shadow):
        cavity, _, _ = _native_cavity_mask(g, groom_obj)
        return _mix_color(g, cavity, color, shadow, 360, 40, "Hollow cranial shadow")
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
        ao = g.node("ShaderNodeAttribute", -620, -260, "Interior occlusion")
        ao.attribute_name = "inner_ao"
        tint = g.vector("SCALE", 160, 225, shade, g.math("MULTIPLY", -100, 25, brightness,
                       g.math("MULTIPLY", -250, -80, absorption, ao.outputs["Fac"])))
        # Apply full-width cranial-hollow shadow strictly behind the open face aperture
        # (Incoming.X in [0.66, 0.88], X < 0, |Y| <= 0.27..0.36, Z in [-0.46, +0.05])
        # mixing both Color and specular/diffuse output so bright studio key-light
        # cannot wash out or glare off the concave back wall through the face opening.
        cav_mask, relative, head_radius = _native_cavity_mask(g, groom_obj)
        height = g.vector('DOT_PRODUCT', -170, -1500, relative, (0, 0, 1))
        vault = _smooth_factor(g, height, -1.45 * head_radius, -.45 * head_radius, 15, -1500)
        shadow_gain = g.math('MULTIPLY_ADD', 210, -1530, vault, -.043, .065)
        cavity_dark = g.vector('SCALE', 390, -1450, shade, shadow_gain)
        g.set(bsdf.inputs["Color"], tint)
        cav_matte = g.node("ShaderNodeBsdfDiffuse", 540, -160, "Matte cranial hollow shadow")
        g.set(cav_matte.inputs["Color"], cavity_dark)
        cav_matte.inputs["Roughness"].default_value = 0.98
        cav_mix = g.node("ShaderNodeMixShader", 680, 120, "Blend matte cranial hollow")
        g.set(cav_mix.inputs[0], cav_mask)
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


def ensure_matte_scalp(groom, created=None):
    """Render the same surface mesh that owns the UV attachment."""
    scalp = groom.data.surface
    if scalp is None or scalp.type != 'MESH' or not scalp.get(_SCALP):
        return
    if not scalp.data.materials:
        material = bpy.data.materials.new(_SCALP_MATERIAL)
        if created is not None:
            created.append((bpy.data.materials, material))
        hair_mat = next((mat for mat in groom.data.materials if mat is not None), None)
        rgb = hair_mat.diffuse_color[:3] if hair_mat else (0.10, 0.055, 0.036)
        # Recessed backing should read as the shadow tone at the roots.
        color = (*(max(.018, .38 * channel) for channel in rgb), 1.0)
        material.diffuse_color = color
        material.use_nodes = True
        shader = next(node for node in material.node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
        shader.inputs['Base Color'].default_value = color
        shader.inputs['Roughness'].default_value = .92
        shader.inputs['Specular IOR Level'].default_value = .18
        scalp.data.materials.append(material)
        scalp.data.polygons.foreach_set('use_smooth', [True] * len(scalp.data.polygons))
    scalp.hide_render = False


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
    if hasattr(scene, "cycles_curves"):
        scene.cycles_curves.shape = "THICK"
    scene.view_settings.view_transform = "AgX"
    return collection.name


def run_groom_pipeline(context, source_obj, head_obj, config, progress_cb=None):
    if source_obj is None or source_obj.type != 'MESH' or head_obj == source_obj:
        raise ValueError('Choose a source hair mesh and an optional separate head mesh')
    if progress_cb:
        progress_cb(0)
    created, objects = [], []
    def create_object(registry, name, collection):
        data = registry.new(name)
        data[_OWNED] = True
        created.append((registry, data))
        obj = bpy.data.objects.new(name, data)
        objects.append(obj)
        collection.objects.link(obj)
        obj['mesh_to_groom_source'] = source_obj
        return obj

    previous = [o for o in context.scene.objects if o.get('mesh_to_groom_source') == source_obj
                and (is_render_groom(o) or is_guide_groom(o) or o.get(_SCALP))]
    try:
        with native_bridge.solve(context, source_obj, head_obj, config) as out:
            if progress_cb:
                progress_cb(70)
            stats = json.loads(ctypes.string_at(out.stats_json, out.stats_json_byte_count))
            stats.update({key: getattr(out.stats, key) for key, _ in out.stats._fields_})
            axis = native_bridge.FRONTS[out.frame.front_axis]
            scale = out.frame.world_units_per_canonical_unit
            collection = _collection(context.scene, config.collection_name, created)
            scalp = create_object(bpy.data.meshes, _SCALP_NAME, collection)
            native_bridge.write_scalp(scalp.data, out.scalp)
            scalp[_SCALP] = True
            scalp.add_rest_position_attribute = True
            scalp.hide_viewport = True
            if head_obj:
                scalp['mesh_to_groom_fitted_head'] = head_obj
            for guides, name in ((True, _GUIDES_NAME), (False, _GROOM_NAME)):
                obj = create_object(bpy.data.hair_curves, name, collection)
                reference = native_bridge.write_curves(obj.data, out, guides=guides)
                obj.parent = scalp  # Both contain world-space rest coordinates. Scalp transform is identity.
                obj.data.surface, obj.data.surface_uv_map = scalp, UV_NAME
                if guides:
                    guide = obj
                    guide[_GUIDES] = True
                    guide.hide_render = guide.hide_viewport = True
                else:
                    groom = obj
                    groom[_GROOM], groom[_GUIDES_LINK] = True, guide
                    groom['source_color_reference'] = reference
                    groom['detected_front_axis'], groom['scale_to_canon'] = axis, scale
                    groom['groom_head_center'] = tuple(out.frame.origin_world)
                    groom['groom_head_radius'] = stats.get('skull_radius_world', .095)
                    groom['mesh_to_groom_cranial_center'] = stats['cranial_center_world']
                    if 'updo_mount_world' in stats:
                        groom['mesh_to_groom_updo_mount'] = stats['updo_mount_world']
        from .xpbd_conformal_adapter import author_gathered_throats
        author_gathered_throats(groom, guide)
        material = build_or_update_hair_material(groom, config)
        if material is not None and material.get(_OWNED):
            created.append((bpy.data.materials, material))
        ensure_matte_scalp(groom, created)
        _modifiers(groom, config, scale, created)
        deform = _add_surface_deform(groom, created)
        guide.modifiers.new("Deform Curves on Surface | UVMap", "NODES").node_group = deform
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
    _remove_generated(previous)
    scalp.name, guide.name, groom.name = _SCALP_NAME, _GUIDES_NAME, _GROOM_NAME
    if head_obj is not None:
        head_obj.hide_render = True  # The optional input head is a solve barrier.
    source_obj.hide_render = True
    source_obj.hide_set(True)
    context.view_layer.objects.active = groom
    groom.select_set(True)
    stats.update(guide_object_name=guide.name, guide_count=stats['guide_curve_count'])
    if progress_cb:
        progress_cb(100)
    return GroomResult(groom.name, scalp.name, collection.name, axis, stats['render_curve_count'],
                       groom.data.curves[0].points_length, stats['macro_lock_count'], stats['cavity_triangle_count'],
                       stats=stats)
