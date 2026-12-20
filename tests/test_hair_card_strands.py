"""Headless Blender regressions for strand input charts, not Cards output."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

try:
    import bpy
except ImportError:
    bpy = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'addon'))
from any_hair.core import native_bridge as abi
from any_hair.core.presets import GroomConfig


def mesh(name, vertices, faces, uv=None):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    if uv is not None:
        layer = data.uv_layers.new()
        layer.uv.foreach_set('vector', np.asarray([uv[l.vertex_index] for l in data.loops], 'f').ravel())
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def sphere(theta, phi, radius):
    return (radius * math.sin(theta) * math.cos(phi), radius * math.sin(theta) * math.sin(phi),
            radius * math.cos(theta))


def bangs():
    # Two overlapping, open skins, with the outer one 2 mm above the inner.
    vertices, faces = [], []
    for radius in (.088, .090):
        for i, theta in enumerate(np.linspace(.02, 2.05, 36)):
            start = len(vertices)
            for j in range(80):
                vertices.append(sphere(theta, math.tau * j / 80, radius))
                if i:
                    a, b = start + j, start + (j + 1) % 80
                    faces.append((a - 80, a, b, b - 80))
    head = mesh('Open head', vertices, faces)
    vertices, faces, uv = [], [], []
    for j in range(16):
        for i, t in enumerate(np.linspace(0, 1, 21)):
            index = len(vertices)
            for u in (0., 1.):
                phi = j * math.tau / 16 + (u - .5) * .18
                radius = .090 - (.003 + j % 4 * .001) + .018 * t
                vertices.append(sphere(.32 + 1.42 * t, phi, radius))
                uv.append((u, 1 - t if j % 2 else t))  # mirrored charts must not reverse roots
            if i:
                faces.append((index - 2, index, index + 1, index - 1))
    return mesh('Bangs', vertices, faces, uv), head


def swatch():
    # Two physically separated cards sharing the same UV rectangle.
    verts, faces, uv = [], [], []
    for y in (-.025, .025):
        k = len(verts)
        for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
            verts.append(((u - .5) * .060, y, v * .18))
            uv.append((u, v))
        faces.append((k, k+1, k+2, k+3))
    obj = mesh('Painted cards', verts, faces, uv)
    mat = bpy.data.materials.new('Paint')
    if not mat.node_tree:
        mat.use_nodes = True
    obj.data.materials.append(mat)
    tree = mat.node_tree
    image = bpy.data.images.new('Wisps', 96, 128, alpha=True, float_buffer=True)
    image.alpha_mode = 'CHANNEL_PACKED'
    v, u = np.mgrid[:128, :96]
    u, v = (u + .5) / 96, (v + .5) / 128
    rgba = np.empty((128, 96, 4), 'f')
    rgba[..., :3] = (.24, .12, .04)
    rgba[..., 3] = (abs(u - .5) < .055 + .24 * v) & (abs(u - .5) > .021) & (v < .96)
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.image = image
    tex.extension = 'EXTEND'
    bsdf = tree.nodes.get('Principled BSDF')
    tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    return obj, tree, tex, bsdf, rgba


def capture(obj):
    snap = abi.MeshSnapshot(bpy.context.evaluated_depsgraph_get(), obj)
    tex = snap.data.materials[0].base_color.contents
    return abi._view(tex.pixels_rgba, tex.height * tex.width, 4).reshape(tex.height, tex.width, 4).copy()


@unittest.skipUnless(bpy, 'requires headless Blender')
class HairCardTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def solve(self, obj, head=None):
        cfg = GroomConfig(auto_budget=False, strand_count=960, points_per_strand=24, thread_count=4,
                          front_axis='NEG_Y', shader_mode='SOURCE_TEXTURE')
        with abi.solve(bpy.context, obj, head, cfg) as out:
            c, n, g = out.curves, out.curve_count, out.stats.guide_curve_count
            offsets = abi._view(c.offsets, n + 1).ravel()
            xyz = abi._view(out.points.positions_xyz, out.point_count, 3)
            pins = abi._view(c.root_triangle, n).ravel()
            bary = abi._view(c.root_barycentric, n, 3)
            tri = abi._view(out.scalp.triangle_indices, out.scalp.triangle_count, 3)
            verts = abi._view(out.scalp.positions_xyz, out.scalp.vertex_count, 3)
            self.assertTrue(np.all((pins >= 0) & (pins < len(tri))))
            np.testing.assert_allclose((verts[tri[pins]] * bary[..., None]).sum(axis=1), xyz[offsets[:-1]], atol=1e-6)
            gather = abi._view(c.scalp_gather_end, n).ravel()
            self.assertTrue(np.all((gather >= 2) & (gather < np.diff(offsets) - 1)))
            guides = abi._view(c.guide_curve_index, n).ravel()
            np.testing.assert_array_equal(guides[:g], np.arange(g))
            self.assertTrue(np.all((guides >= 0) & (guides < g)))
            return xyz[offsets[g]:].copy(), (offsets[g:] - offsets[g]).copy(), out.diagnostics

    def test_embedded_bangs_emerge_on_outer_sheet(self):
        obj, head = bangs()
        xyz, offsets, stats = self.solve(obj, head)
        self.assertFalse(stats['explicit_head_closed'])
        self.assertGreater(len(offsets) - 1, 910)
        roots, tips = xyz[offsets[:-1]], xyz[offsets[1:] - 1]
        self.assertGreater(np.linalg.norm(xyz, axis=1).min(), .0897)
        self.assertGreater(roots[:, 2].min(), .080)
        self.assertLess(np.quantile(tips[:, 2], .95), 0.)
        phi = np.arctan2(tips[:, 1], tips[:, 0])
        sectors = np.rint(phi * 16 / math.tau).astype(int) % 16
        self.assertGreater(np.bincount(sectors, minlength=16).min(), 35)
        print('Embedded:', len(tips), 'fibers, min radius mm', 1000 * np.linalg.norm(xyz, axis=1).min())

    def test_untextured_curved_strips_without_uv(self):
        obj, head = bangs()
        obj.data.uv_layers.remove(obj.data.uv_layers.active)
        xyz, offsets, stats = self.solve(obj, head)
        self.assertEqual(stats['hair_card_strips'], 16)
        self.assertGreater(xyz[offsets[:-1], 2].min(), .080)
        self.assertLess(xyz[offsets[1:] - 1, 2].max(), .0)

    def test_painted_wisps_and_unused_png_alpha(self):
        obj, tree, tex, bsdf, pixels = swatch()
        np.testing.assert_array_equal(capture(obj)[..., 3], 1.)
        opaque, _, stats = self.solve(obj)
        self.assertEqual(stats['alpha_card_strips'], 0)
        self.assertGreater(np.mean(abs(opaque[:, 0]) > .021), .25)
        tree.links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha'])
        np.testing.assert_allclose(capture(obj), pixels, atol=1e-6)
        xyz, offsets, stats = self.solve(obj)
        self.assertEqual(stats['alpha_card_strips'], 2)
        self.assertGreater(len(offsets) - 1, 900)
        u, v = xyz[:, 0] / .060 + .5, xyz[:, 2] / .18
        painted = pixels[np.clip((v * 128).astype(int), 0, 127), np.clip((u * 96).astype(int), 0, 95), 3]
        self.assertGreater(painted.mean(), .98)
        self.assertGreater(painted[offsets[:-1]].mean(), .95)
        self.assertLess(abs(u - .5).max(), .30)
        self.assertLess(v.max(), .97)
        self.assertLess(abs(u[v < .15] - .5).max(), .10)
        self.assertGreater(np.mean(v[offsets[1:] - 1] > .20), .4)
        print('Cutout:', len(offsets) - 1, 'fibers, painted fraction', painted.mean())

    def test_v1_first_padding_and_repeat(self):
        # Match the WASM V1-first convention and use a non-tight stride.
        # The visible mask must stay the same, including its vertical taper.
        from unittest.mock import patch
        obj, tree, tex, bsdf, _ = swatch()
        tree.links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha'])
        tex.extension = 'REPEAT'
        ref, off, _ = self.solve(obj)
        for loop in obj.data.uv_layers.active.uv:
            loop.vector.x += 1
        original = abi.MeshSnapshot.texture

        def flipped(snapshot, pixels, extension, encoding):
            h, w, _ = pixels.shape
            padded = np.zeros((h, w + 3, 4), 'f')
            padded[:, :w] = pixels[::-1]
            view = original(snapshot, padded, extension, encoding)
            view.contents.width = w
            view.contents.row_order = 1
            return view

        with patch.object(abi.MeshSnapshot, 'texture', flipped):
            xyz, other, _ = self.solve(obj)
        np.testing.assert_array_equal(off, other)
        np.testing.assert_allclose(ref, xyz, atol=1e-6)

    def test_sparse_alpha_noise_is_not_a_cutout(self):
        obj, tree, tex, bsdf, pixels = swatch()
        pixels[..., 3] = 1.
        pixels[0, 0, 3] = 0.
        tex.image.pixels.foreach_set(pixels.ravel())
        tex.image.update()
        tree.links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha'])
        _, _, stats = self.solve(obj)
        self.assertEqual(stats['alpha_card_strips'], 0)

    def test_mtoon_group_texture_and_factor(self):
        obj, tree, tex, _, pixels = swatch()
        group = tree.nodes.new('ShaderNodeGroup')
        group.node_tree = bpy.data.node_groups.new('MToon Surface', 'ShaderNodeTree')
        interface = group.node_tree.interface
        for name in ('Base Color Factor', 'Base Color Texture'):
            interface.new_socket(name=name, in_out='INPUT', socket_type='NodeSocketColor')
        interface.new_socket(name='Base Color Texture Alpha', in_out='INPUT', socket_type='NodeSocketFloat')
        interface.new_socket(name='Shader', in_out='OUTPUT', socket_type='NodeSocketShader')
        group.inputs['Base Color Factor'].default_value = (.5, 1., .25, 1.)
        tree.links.new(tex.outputs['Color'], group.inputs['Base Color Texture'])
        tree.links.new(tex.outputs['Alpha'], group.inputs['Base Color Texture Alpha'])
        tree.links.new(group.outputs[0], tree.get_output_node('CYCLES').inputs['Surface'])
        np.testing.assert_allclose(capture(obj), pixels * [.5, 1., .25, 1.], atol=1e-6)

    def test_unlit_camera_tint_and_both_transparent_orders(self):
        obj, tree, tex, _, pixels = swatch()
        new, link = tree.nodes.new, tree.links.new
        emission = new('ShaderNodeEmission')
        tint = new('ShaderNodeMixRGB')
        tint.blend_type = 'MULTIPLY'
        tint.inputs[0].default_value = 1.
        tint.inputs[2].default_value = (.5, .75, 1, 1)
        link(tex.outputs['Color'], tint.inputs[1])
        link(tint.outputs[0], emission.inputs['Color'])
        transparent = new('ShaderNodeBsdfTransparent')
        camera = new('ShaderNodeMixShader')
        link(new('ShaderNodeLightPath').outputs['Is Camera Ray'], camera.inputs[0])
        link(transparent.outputs[0], camera.inputs[1])
        link(emission.outputs[0], camera.inputs[2])
        test = new('ShaderNodeMath')
        test.operation = 'LESS_THAN'
        link(tex.outputs['Alpha'], test.inputs[0])
        test.inputs[1].default_value = .5
        invert = new('ShaderNodeMath')
        invert.operation = 'SUBTRACT'
        invert.inputs[0].default_value = 1.
        link(test.outputs[0], invert.inputs[1])
        mix = new('ShaderNodeMixShader')
        link(invert.outputs[0], mix.inputs[0])
        link(mix.outputs[0], tree.get_output_node('CYCLES').inputs['Surface'])
        for first in (True, False):
            link(transparent.outputs[0], mix.inputs[1 if first else 2])
            link(camera.outputs[0], mix.inputs[2 if first else 1])
            rgba = capture(obj)
            np.testing.assert_allclose(rgba[..., :3], pixels[..., :3] * [.5, .75, 1], atol=1e-6)
            np.testing.assert_array_equal(rgba[..., 3], pixels[..., 3] if first else 1 - pixels[..., 3])

    def test_invert_and_scalar_alpha(self):
        obj, tree, tex, bsdf, pixels = swatch()
        bsdf.inputs['Alpha'].default_value = .625
        np.testing.assert_allclose(capture(obj)[..., 3], .625)
        inv = tree.nodes.new('ShaderNodeInvert')
        tree.links.new(tex.outputs['Alpha'], inv.inputs['Color'])
        tree.links.new(inv.outputs[0], bsdf.inputs['Alpha'])
        np.testing.assert_allclose(capture(obj)[..., 3], 1 - pixels[..., 3], atol=1e-6)


if __name__ == '__main__':
    unittest.main(argv=[__file__], verbosity=2)
