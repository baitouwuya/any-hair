"""Run with Blender --background --factory-startup --python-exit-code 1 --python tests/test_prefab_scalp.py.

Optional asset verification: pass -- --asset PATH --front POS_X|NEG_Y|POS_Y|NEG_X.
For a .blend with multiple meshes, also pass --hair-name NAME [--head-name NAME].
Pass --crown-z-range MIN MAX to check the hair-only crown in world units.
Pass --solve to also verify the 4,000-strand native groom using the installed DLL.
"""
import argparse
import sys
from math import cos, pi, sin
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))

import any_hair
from any_hair.core.native_bridge import MeshSnapshot
from any_hair.core.prefab_scalp import build_prefab_scalp_mesh, fit_prefab_scalp_to_hair


LINING = (0.107, 0.124, 0.111)
AXES = {"POS_X": (1, 0, 0), "NEG_X": (-1, 0, 0), "POS_Y": (0, 1, 0), "NEG_Y": (0, -1, 0)}


def _geometry(name, vertices, faces, collection):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def _wig_fixture(name, yaw, *, tails=True, crossing_locks=False):
    """Independent two-wall ellipsoid with a face cut and off-centre extensions."""
    collection = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(collection)
    segments, rings = 96, 28
    vertices, faces, hems = [], [], []
    for thickness in (0.008, 0.0):
        start = len(vertices)
        axes = np.asarray(LINING) + thickness
        vertices.append((0, 0, axes[2]))
        for ring in range(1, rings + 1):
            for sector in range(segments):
                azimuth = -sector * 2 * pi / segments
                # A broad lower opening faces +Y in the fixture's local frame.
                limit = (74 + 65 * (1 - cos(azimuth)) * 0.5) * pi / 180
                polar = limit * ring / rings
                vertices.append(tuple(axes * (sin(polar) * sin(azimuth),
                                              sin(polar) * cos(azimuth), cos(polar))))
        wind = 1 if thickness else -1
        for sector in range(segments):
            nxt = (sector + 1) % segments
            faces.append((start, start + 1 + sector, start + 1 + nxt)[::wind])
            for ring in range(rings - 1):
                row = start + 1 + ring * segments
                faces.append((row + sector, row + segments + sector,
                              row + segments + nxt, row + nxt)[::wind])
        hems.append(start + 1 + (rings - 1) * segments)
    for sector in range(segments):
        nxt = (sector + 1) % segments
        faces.append((hems[0] + nxt, hems[0] + sector, hems[1] + sector, hems[1] + nxt))

    if tails:
        # The longer extension dominates both the full mesh height and width.
        for sign, length in ((-1, 0.67), (1, 0.39)):
            start = len(vertices)
            sides = 16
            for ring in range(16):
                t = ring / 15
                for edge in range(sides):
                    angle = edge * 2 * pi / sides
                    radius = 0.025 * (1 - 0.77 * t)
                    vertices.append((sign * (0.105 + t * length * 0.56) + radius * cos(angle),
                                     -0.030 - t * length * 0.36 + radius * sin(angle), 0.022 - length * t))
                    if ring < 15:
                        row = start + ring * sides
                        nxt = (edge + 1) % sides
                        faces.append((row + edge, row + nxt, row + sides + nxt, row + sides + edge))

    if crossing_locks:
        # Five staggered curls cross the underside view of the crown. They
        # overlap in XY, with vertical separation to leave the dome open.
        sides, sections = 16, 17
        for lock in range(-2, 3):
            start = len(vertices)
            for row, t in enumerate(np.linspace(-1, 1, sections)):
                for side in range(sides):
                    angle = 2 * pi * side / sides
                    vertices.append((0.17 * t,
                                     0.053 * lock + 0.01 * t + 0.033 * cos(angle),
                                     -0.13 - 0.045 * (lock % 2) - 0.028 * (1 - t * t)
                                     + 0.014 * sin(angle)))
                    if row < sections - 1:
                        a = start + row * sides + side
                        b = start + row * sides + (side + 1) % sides
                        faces.append((a, b, b + sides, a + sides))

    obj = _geometry(name, vertices, faces, collection)
    obj.matrix_world = Matrix.Translation((0.32, -0.17, 0.91)) @ Matrix.Rotation(yaw, 4, "Z")
    return obj


def _validate_topology(mesh):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        assert all(len(face.verts) == 4 for face in bm.faces), "The cap must be all quads"
        assert all(edge.is_boundary or edge.is_contiguous for edge in bm.edges), "Non-manifold or reversed edge"
        assert all(vert.is_manifold for vert in bm.verts), "Non-manifold vertex"
        assert len(bm.verts) - len(bm.edges) + len(bm.faces) == 1, "Expected disk Euler characteristic"
        rim = {vert for vert in bm.verts if vert.is_boundary}
        assert rim and all(sum(edge.is_boundary for edge in vert.link_edges) == 2 for vert in rim)
        for boundary_only, members in ((False, set(bm.verts)), (True, rim)):
            pending = [members.pop()]
            while pending:
                for edge in pending.pop().link_edges:
                    if boundary_only and not edge.is_boundary:
                        continue
                    other = next((vert for vert in edge.verts if vert in members), None)
                    if other is not None:
                        members.remove(other)
                        pending.append(other)
            assert not members, "Disconnected vertices or boundary loops"
    finally:
        bm.free()

    mesh.calc_loop_triangles()
    active_uv = mesh.uv_layers.active
    assert active_uv is not None and active_uv.name == "UVMap" and active_uv.active_render
    coords = np.array([loop.vector[:] for loop in active_uv.uv])
    assert np.isfinite(coords).all() and coords.min() >= 0 and coords.max() <= 1
    assert np.all(np.ptp(coords, axis=0) > 0.95), "UVs should use the texture square"
    vertex_uv = {}
    for loop, uv in zip(mesh.loops, coords):
        assert np.array_equal(vertex_uv.setdefault(loop.vertex_index, uv), uv), "Unexpected UV seam"
    for tri in mesh.loop_triangles:
        a, b, c = (mesh.vertices[index].co for index in tri.vertices)
        assert (b - a).cross(c - a).dot(a + b + c) > 0, "An outward triangle collapsed or flipped"
        ua, ub, uc = coords[list(tri.loops)]
        ab, ac = ub - ua, uc - ua
        assert ab[0] * ac[1] - ab[1] * ac[0] > 0, "Inverted or degenerate UV triangle"


def _validate_binding(cap):
    _validate_topology(cap.data)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    # This is the explicit-scalp extraction path used by native_bridge.solve.
    snapshot = MeshSnapshot(depsgraph, cap, explicit_scalp=True)
    assert snapshot.data.vertex_count == len(cap.data.vertices)
    assert snapshot.data.triangle_count == 2 * len(cap.data.polygons)
    assert snapshot.face_mask is None and snapshot.scalp_binding.uv_layer_name == "UVMap"
    np.testing.assert_allclose(snapshot.scalp_binding.eval_tri_uv[0],
                               [cap.data.uv_layers.active.uv[i].vector[:] for i in cap.data.loop_triangles[0].loops])


def _validate_hair_clearance(cap, hair):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(hair, depsgraph)
    to_hair = hair.evaluated_get(depsgraph).matrix_world.inverted() @ cap.matrix_world
    coords = [to_hair @ vertex.co for vertex in cap.data.vertices]
    triangles = [tuple(tri.vertices) for tri in cap.data.loop_triangles]
    scalp_tree = BVHTree.FromPolygons(coords, triangles, all_triangles=True)
    assert not scalp_tree.overlap(tree), "The cap intersects the evaluated hair shell"
    return tree, coords, to_hair.translation


def _validate_cavity(cap, hair):
    tree, coords, origin = _validate_hair_clearance(cap, hair)
    clearances = []
    for vertex in coords:
        ray = vertex - origin
        distance = ray.length
        hit, _, _, limit = tree.ray_cast(origin, ray)
        if hit is not None:
            assert limit > distance + 1e-6, "A scalp vertex passed through the first cavity wall"
            clearances.append(limit - distance)
    assert len(clearances) >= 0.8 * len(coords), "The cap has drifted into the wig opening"
    return min(clearances)


def _validate_skin(cap, head):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(head, depsgraph)
    head_world = head.evaluated_get(depsgraph).matrix_world
    inverse = head_world.inverted()
    error = []
    for vertex in cap.data.vertices:
        world = cap.matrix_world @ vertex.co
        point, _, _, _ = tree.find_nearest(inverse @ world)
        assert point is not None
        error.append((world - head_world @ point).length)
    assert max(error) < 1e-6, f"Cap did not land on evaluated skin, max error {max(error):.8g}"
    return max(error)


def _test_templates():
    for preset in ("REALISTIC", "ANIME", "AUTO"):
        mesh = build_prefab_scalp_mesh(preset)
        try:
            _validate_topology(mesh)
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                rim = np.array([vert.co[:] for vert in bm.verts if vert.is_boundary])
            finally:
                bm.free()
            azimuth = np.degrees(np.arctan2(rim[:, 0], rim[:, 1]))
            def height(angle):
                return rim[np.argmin(np.abs(np.abs(azimuth) - angle)), 2]
            assert height(0) > height(24), "The forehead should arch up in the centre"
            assert height(48) > height(70), "The temple should recede above its lower tab"
            assert height(103) > height(85) and height(103) > height(122), "Expected an ear cutout"
            assert height(180) < height(142), "The hairline should taper to the nape"
        finally:
            bpy.data.meshes.remove(mesh)
    print("PASS templates, manifold disk, normals and UVMap")


def _test_axis_and_cavity():
    for name, yaw in (("NegativeY", pi), ("PositiveX", -pi / 2), ("Rotated", 0.62)):
        hair = _wig_fixture(name, yaw)
        bpy.context.view_layer.update()
        world = hair.matrix_world.copy()
        cap = fit_prefab_scalp_to_hair(hair)
        expected = world.to_3x3() @ Vector((0, 1, 0))
        actual = Vector(cap["any_hair_prefab_forward"])
        assert actual.dot(expected) > 0.98, f"{name}: detected {tuple(actual)}, expected {tuple(expected)}"
        _validate_binding(cap)
        _validate_cavity(cap, hair)
        to_hair = world.inverted() @ cap.matrix_world
        radii = np.array([(to_hair @ vertex.co)[:] for vertex in cap.data.vertices]) / LINING
        assert np.max(np.linalg.norm(radii, axis=1)) < 1.0, "Fitted cap escaped the analytic lining"
        assert min(cap.dimensions) > 0.06 and max(cap.dimensions) < 0.27, "Cap fit the full tail bounds"
        assert hair.matrix_world == world, "The fit modified the source hair transform"
    print("PASS -Y, +X and rotated facing, tail isolation, cavity clearance and explicit-scalp extraction")


def _test_occluded_crown():
    hair = _wig_fixture("OccludedCrown", pi, crossing_locks=True)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(hair, depsgraph)
    first, _, _, _ = tree.ray_cast(Vector((0, 0, -0.8)), Vector((0, 0, 1)))
    assert first is not None and first.z < -0.12, "The fixture must block the underside ray"

    cap = fit_prefab_scalp_to_hair(hair)
    _validate_binding(cap)
    _validate_cavity(cap, hair)
    to_hair = hair.matrix_world.inverted() @ cap.matrix_world
    coords = np.array([to_hair @ vertex.co for vertex in cap.data.vertices])
    crown = coords[:, 2].max()
    assert 0.88 * LINING[2] < crown < LINING[2], f"Crown fit fell to the occluding locks: {crown:.6f}"
    assert np.max(np.linalg.norm(coords / LINING, axis=1)) < 1.0, "Cap escaped the cranial lining"
    assert Vector(cap["any_hair_prefab_forward"]).dot(Vector(AXES["NEG_Y"])) > 0.98
    print("PASS cranial crown above crossing underside locks")


def _test_head():
    hair = _wig_fixture("SkinFixture", -pi / 2, tails=False)
    bpy.context.view_layer.update()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=64, radius=1)
    head = bpy.context.object
    head.matrix_world = hair.matrix_world @ Matrix.Diagonal((0.093, 0.108, 0.095, 1.0))
    subdivision = head.modifiers.new("Evaluate skin", "SUBSURF")
    subdivision.levels = 1
    old_head = head.data
    old_hair = hair.data
    cap = fit_prefab_scalp_to_hair(hair, head)
    _validate_binding(cap)
    error = _validate_skin(cap, head)
    _validate_hair_clearance(cap, hair)
    zero_positions = [cap.matrix_world @ vertex.co for vertex in cap.data.vertices]
    cap = fit_prefab_scalp_to_hair(hair, head, skin_offset=0.0004)
    for vertex, zero in zip(cap.data.vertices, zero_positions):
        delta = cap.matrix_world @ vertex.co - zero
        assert abs(delta.length - 0.0004) < 1e-6
        assert delta.dot(zero - cap.matrix_world.translation) > 0
    assert hair.data == old_hair and head.data == old_head and len(head.modifiers) == 1
    print(f"PASS evaluated head projection and outward skin offset (max zero-offset error {error:.2g} world units)")


def _test_operator():
    hair = _wig_fixture("PrefabOperator", pi)
    any_hair.register()
    try:
        settings = bpy.context.scene.any_hair
        settings.scalp_mode = "HEAD_VERTEX_GROUP"
        settings.scalp_flip_normals = True
        settings.prefab_scalp_preset = "ANIME"
        bpy.context.view_layer.objects.active = hair
        assert bpy.ops.any_hair.fit_prefab_scalp() == {"FINISHED"}
        cap = settings.scalp_mesh
        assert cap.name == hair.name + "_PrefabScalp"
        assert settings.source_mesh == hair and settings.scalp_mode == "SCALP_OBJECT"
        assert not settings.scalp_flip_normals and cap.users_collection == hair.users_collection
        _validate_binding(cap)
        before = cap.data.as_pointer()
        settings.prefab_scalp_preset = "REALISTIC"
        assert bpy.ops.any_hair.fit_prefab_scalp() == {"FINISHED"}
        assert settings.scalp_mesh == cap and cap.data.as_pointer() != before, "Refitting must reuse the binding object"
        _validate_binding(cap)
    finally:
        any_hair.unregister()
    print("PASS Strands operator, scalp settings, source collection and in-place refit")


def _verify_native_groom(hair, head, cap, front):
    from any_hair.core import generate_volumetric_groom
    from any_hair.core.types import GroomConfig

    options = GroomConfig(front_axis=front, strand_count=4000, auto_budget=False, hide_source_mesh=False)
    result = generate_volumetric_groom(bpy.context, hair, head, options, scalp_obj=cap)
    invalid_pins = result.stats["explicit_scalp_invalid_pins"]
    assert invalid_pins == 0, f"Native groom rejected {invalid_pins} explicit scalp pins"
    assert result.curve_count >= 0.85 * options.strand_count, f"Only {result.curve_count} render curves survived"
    mode = "head-assisted" if head is not None else "hair-only"
    print(f"PASS native groom ({mode}), {result.curve_count}/{options.strand_count} curves, invalid pins {invalid_pins}")


def _verify_asset(args):
    if args.asset.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(args.asset), load_ui=False, use_scripts=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(args.asset))
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not args.hair_name and len(meshes) != 1:
        raise ValueError("Pass --hair-name when the asset does not contain exactly one mesh")
    hair = bpy.data.objects[args.hair_name] if args.hair_name else meshes[0]
    cap = fit_prefab_scalp_to_hair(hair)
    actual = Vector(cap["any_hair_prefab_forward"])
    assert actual.dot(Vector(AXES[args.front])) > 0.97, f"Unexpected facing {tuple(actual)}"
    _validate_binding(cap)
    clearance = _validate_cavity(cap, hair)
    crown = max((cap.matrix_world @ vertex.co).z for vertex in cap.data.vertices)
    if args.crown_z_range:
        low, high = args.crown_z_range
        assert low <= crown <= high, f"Crown Z {crown:.6f} outside [{low}, {high}]"
    print(f"PASS {args.asset.parent.name}/{args.asset.name} cavity, zero BVH intersections, "
          f"crown Z {crown:.6f}, yaw {tuple(round(x, 4) for x in actual)}, "
          f"minimum clearance {clearance:.5g} source-local units", flush=True)
    if args.solve:
        _verify_native_groom(hair, None, cap, args.front)
    if args.head_name:
        head = bpy.data.objects[args.head_name]
        cap = fit_prefab_scalp_to_hair(hair, head, front_axis=args.front)
        _validate_binding(cap)
        _validate_hair_clearance(cap, hair)
        error = _validate_skin(cap, head)
        print(f"PASS {args.asset.name} head projection, zero BVH intersections, "
              f"max skin error {error:.2g} world units", flush=True)
        if args.solve:
            _verify_native_groom(hair, head, cap, args.front)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path)
    parser.add_argument("--hair-name")
    parser.add_argument("--head-name")
    parser.add_argument("--front", choices=AXES)
    parser.add_argument("--crown-z-range", type=float, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument("--solve", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not args.asset and (args.solve or args.crown_z_range):
        parser.error("--solve and --crown-z-range require --asset")
    if args.asset:
        if not args.front:
            parser.error("the real-asset test requires --front")
        _verify_asset(args)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        _test_templates()
        _test_axis_and_cavity()
        _test_occluded_crown()
        _test_head()
        _test_operator()
    print("Prefab scalp tests passed")


if __name__ == "__main__":
    main()
