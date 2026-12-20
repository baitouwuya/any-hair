"""Private Blender background script for preview_render._workbench."""
from pathlib import Path
import sys

import bpy
import numpy as np


def main(root: Path, size: int) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.dither_intensity = 0.
    scene.render.image_settings.file_format = 'PNG'
    scene.render.filepath = str(root / 'view.png')
    scene.view_settings.view_transform = 'Standard'
    scene.display.shading.color_type = 'OBJECT'
    scene.display.shading.light = 'STUDIO'
    camera = bpy.data.cameras.new('Diagnostics')
    camera.type = 'ORTHO'
    camera.ortho_scale = size
    camera.clip_end = 2000
    scene.camera = bpy.data.objects.new('View', camera)
    scene.collection.objects.link(scene.camera)
    scene.camera.location = (0, 0, 800)
    transforms = np.load(root / 'views.npy')
    layers = []
    for path in sorted(root.glob('*.npz')):
        with np.load(path) as data:
            points = data['points'] - transforms[0, 3]
            faces, offsets = data['faces'], data['offsets']
            if len(offsets):
                # Orthographic, camera-facing ribbons one pixel wide.
                starts = np.delete(np.arange(len(points)-1), offsets[1:-1]-1)*2
                faces = starts[:, None] + [0, 1, 3, 2]
            mesh = bpy.data.meshes.new(path.stem)
            mesh.from_pydata(np.zeros((len(points)*(2 if len(offsets) else 1), 3)).tolist(), [], faces.tolist())
            obj = bpy.data.objects.new(path.stem, mesh)
            scene.collection.objects.link(obj)
            obj.color = (*((data['color']/255)**2.2), 1.)
            layers.append((mesh, points, offsets))
    tiles = []
    for transform in transforms:
        for mesh, points, offsets in layers:
            xyz = points @ transform[:3] * [1, -1, 1] - [0, 16, 0]
            if len(offsets):
                tangent = np.gradient(xyz, axis=0)
                tangent[offsets[:-1]] = xyz[offsets[:-1]+1]-xyz[offsets[:-1]]
                tangent[offsets[1:]-1] = xyz[offsets[1:]-1]-xyz[offsets[1:]-2]
                side = np.cross(tangent, [0., 0., 1.])
                side *= .65 / np.maximum(1e-8, np.linalg.norm(side, axis=1, keepdims=True))
                xyz = np.stack((xyz-side, xyz+side), axis=1) + [0, 0, .75]
            mesh.vertices.foreach_set('co', xyz.astype(np.float32).ravel())
            mesh.update()
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath, check_existing=False)
        rgba = np.empty(size*size*4, np.float32)
        image.pixels.foreach_get(rgba)
        rgb = rgba.reshape(size, size, 4)[::-1, :, :3]
        tiles.append((rgb.clip(0, 1)**(1/2.2)*255).astype(np.uint8))
        bpy.data.images.remove(image)
    np.save(root / 'tiles.npy', tiles)


if __name__ == '__main__':
    main(Path(sys.argv[-2]), int(sys.argv[-1]))
