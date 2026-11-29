"""Rest-arc binding for the native macro guides. Arrays use one common rest/pose space.

Build once from the split Blender objects before GN Finish. On each XPBD update
supply the posed macro polylines by lock_id. For resampled solver particles also
supply their original normalized rest stations. A root normal can carry twist
from the scalp or rig. With positions alone, the root uses minimum swing.
For native v0.2 grooms, map the internal and exterior arc lengths separately so
their common emergence stays together on a posed lock.
"""
from dataclasses import dataclass

import numpy as np


def _unit(v):
    lengths = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(lengths < 1e-12):
        raise ValueError('Degenerate guide tangent or root reference')
    return v / lengths


def _arc(p):
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError('Expected a finite Nx3 guide polyline')
    length = np.linalg.norm(np.diff(p, axis=0), axis=1)
    if np.any(length < 1e-12):
        raise ValueError('Guide contains coincident controls')
    arc = np.r_[0., np.cumsum(length)]
    return arc / arc[-1]


def _transport(n, a, b):
    """Shortest tangent rotation. At a reversal, rotate about the incoming normal."""
    axis = np.cross(a, b)
    cosine = np.sum(a * b, axis=-1, keepdims=True)
    cross = np.cross(axis, n)
    v = np.where(cosine < -1 + 1e-9, n, n + cross + np.cross(axis, cross) / np.maximum(1 + cosine, 1e-9))
    return _unit(v - np.sum(v*b, axis=-1, keepdims=True)*b)


def _frames(p, normal=None, rest_root=None):
    edge = _unit(np.diff(p, axis=0))
    interior = edge[:-1] + edge[1:]
    interior = np.where(np.linalg.norm(interior, axis=1)[:, None] < 1e-9, edge[1:], interior)
    t = np.vstack((edge[0], _unit(interior), edge[-1]))
    n = np.empty_like(t)
    if normal is None and rest_root is not None:
        n[0] = _transport(rest_root[1], rest_root[0], t[0])
    else:
        v = np.eye(3)[np.argmin(abs(t[0]))] if normal is None else np.asarray(normal, dtype=float)
        n[0] = _unit(v - np.dot(v, t[0]) * t[0])
    for i in range(1, len(p)):
        n[i] = _transport(n[i-1], t[i-1], t[i])
    return t, n


def _stations(points, knots, frames, u):
    i = np.clip(np.searchsorted(knots, u, side='right') - 1, 0, len(knots) - 2)
    f = ((u - knots[i]) / (knots[i+1] - knots[i]))[:, None]
    t, n = frames
    tangent = (1-f)*t[i] + f*t[i+1]
    tangent = _unit(np.where(np.linalg.norm(tangent, axis=1)[:, None] < 1e-9, t[i], tangent))
    normal = _transport(n[i], t[i], tangent)
    return points[i] + f*(points[i+1]-points[i]), np.stack((tangent, normal, np.cross(tangent, normal)), axis=1)


@dataclass
class _RootBinding:
    curve_rows: np.ndarray
    points: np.ndarray
    local_rows: np.ndarray
    influence: np.ndarray


@dataclass
class _Lock:
    guide: np.ndarray
    knots: np.ndarray
    root_frame: tuple
    rows: np.ndarray
    u: np.ndarray
    offsets_local: np.ndarray
    roots: _RootBinding | None = None


@dataclass
class ConformalBinding:
    locks: dict
    point_count: int
    rooted_curve_count: int = 0

    @classmethod
    def bind(cls, guides, points, offsets, lock_id, parent_lock_id, parent_u, parent_point_u, *,
             root_normals=None, render_core_counts=None, guide_core_counts=None):
        """Bind render rows. guides maps each authored lock ID to its root-first guide."""
        points = np.asarray(points, dtype=np.float64)
        offsets, ids, parents = map(np.asarray, (offsets, lock_id, parent_lock_id))
        roots, stations = map(np.asarray, (parent_u, parent_point_u))
        if (points.shape != (len(stations), 3) or not np.isfinite(points).all() or
                offsets.dtype.kind not in 'iu' or offsets.shape != (len(ids)+1,) or offsets[0] != 0 or
                offsets[-1] != len(points) or (np.diff(offsets.astype(np.int64)) < 2).any() or
                ids.dtype.kind not in 'iu' or parents.dtype.kind not in 'iu' or
                parents.shape != ids.shape or roots.shape != ids.shape or ids.ndim != 1 or
                stations.ndim != 1 or not np.isfinite(stations).all() or not np.isfinite(roots).all()):
            raise ValueError('Invalid rest geometry or attachment domains')
        attached = parents >= 0
        if (np.any(parents[attached] != ids[attached]) or np.any(parents[~attached] != -1) or
                np.any(roots[~attached] != -1) or np.any(ids < 0)):
            raise ValueError('Invalid parent lock or root station')
        counts = np.diff(offsets)
        point_attached = np.repeat(attached, counts)
        same_curve = np.ones(len(points) - 1, dtype=bool)
        same_curve[offsets[1:-1]-1] = False
        if (np.any(stations[~point_attached] != -1) or np.any(stations[point_attached] < 0) or
                np.any(stations[point_attached] > 1) or np.any(np.diff(stations)[same_curve & point_attached[1:]] < 0) or
                not np.allclose(roots[attached], stations[offsets[:-1][attached]], atol=1e-6, rtol=0)):
            raise ValueError('Invalid or nonmonotone parent rest stations')
        u = stations.astype(np.float64, copy=True)
        guide_knots = {}
        if (render_core_counts is None) != (guide_core_counts is None):
            raise ValueError('Supply both guide and render core counts')
        if render_core_counts is not None:
            render_core_counts = np.asarray(render_core_counts)
            if render_core_counts.shape != ids.shape or np.any(attached):
                raise ValueError('Core prefixes require scalp-pinned strands')
            for key, guide in guides.items():
                k = guide_core_counts[key]
                if not 0 < k < len(guide) - 1:
                    raise ValueError(f'Lock {key} lacks the core/exterior transition')
                guide_knots[key] = _arc(np.asarray(guide, dtype=np.float64))
        for c in np.flatnonzero(~attached):
            sl = slice(offsets[c], offsets[c+1])
            arc = _arc(points[sl])
            if render_core_counts is not None:
                k = render_core_counts[c]
                if not 0 < k < len(arc) - 1:
                    raise ValueError(f'Render curve {c} lacks the core/exterior transition')
                key = int(ids[c])
                if key not in guide_knots:
                    raise ValueError(f'Missing authored macro guide for lock {key}')
                split = guide_knots[key][guide_core_counts[key]]
                arc = np.interp(arc, [0., arc[k], 1.], [0., split, 1.])
            u[sl] = arc
        point_ids = np.repeat(ids, counts)
        order = np.argsort(point_ids, kind='stable')
        keys, starts = np.unique(point_ids[order], return_index=True)
        locks = {}
        for key, rows in zip(keys, np.split(order, starts[1:])):
            if key not in guides:
                raise ValueError(f'Missing authored macro guide for lock {key}')
            guide = np.array(guides[key], dtype=np.float64, copy=True)
            knots = guide_knots.get(int(key))
            if knots is None:
                knots = _arc(guide)
            frame = _frames(guide, (root_normals or {}).get(key))
            ref, axes = _stations(guide, knots, frame, u[rows])
            rest = np.einsum('nij,nj->ni', axes, points[rows] - ref)
            roots_binding = None
            if render_core_counts is not None:
                local_roots = np.flatnonzero(u[rows] == 0.)
                global_roots = rows[local_roots]
                root_curves = np.searchsorted(offsets[:-1], global_roots)
                split = knots[guide_core_counts[key]]
                falloff = np.clip(u[rows] / (.25 * split), 0., 1.)
                weights = 1. - falloff**2 * (3. - 2. * falloff)
                roots_binding = _RootBinding(root_curves, points[global_roots].copy(), local_roots, weights)
            locks[int(key)] = _Lock(guide, knots, (frame[0][0], frame[1][0]), rows, u[rows], rest, roots_binding)
        return cls(locks, len(points), len(ids) if render_core_counts is not None else 0)

    def deform(self, posed_guides, *, rest_stations=None, root_normals=None, root_positions=None):
        """Pass exact render roots in curve order for a deforming scalp.

        With a static scalp, roots keep their rest positions plus the guide's
        root translation. The correction fades out inside the control prefix.
        """
        if root_positions is not None:
            root_positions = np.asarray(root_positions)
            if (not self.rooted_curve_count or root_positions.shape != (self.rooted_curve_count, 3) or
                    not np.isfinite(root_positions).all()):
                raise ValueError('Expected one posed scalp position per rooted render curve')
        result = np.empty((self.point_count, 3), np.float32)
        for key, lock in self.locks.items():
            p = np.asarray(posed_guides[key], dtype=np.float64)
            _arc(p)  # Validate segments without using posed lengths for parameterization.
            knots = np.asarray((rest_stations or {}).get(key, lock.knots))
            if (knots.shape != (len(p),) or not np.isfinite(knots).all() or knots[0] != 0 or
                    knots[-1] != 1 or np.any(np.diff(knots) <= 0)):
                raise ValueError(f'Lock {key}: provide ordered rest stations for each posed guide control')
            frame = _frames(p, (root_normals or {}).get(key), lock.root_frame)
            center, axes = _stations(p, knots, frame, lock.u)
            positions = center + np.einsum('nij,ni->nj', axes, lock.offsets_local)
            if roots := lock.roots:
                anchor = (roots.points + (p[0] - lock.guide[0]) if root_positions is None else
                          root_positions[roots.curve_rows])
                correction = anchor - positions[roots.local_rows]
                root_for_point = np.searchsorted(roots.local_rows, np.arange(len(positions)), side='right') - 1
                positions += correction[root_for_point] * roots.influence[:, None]
                positions[roots.local_rows] = anchor
            result[lock.rows] = positions
        return result


def _column(data, name, domain, dtype):
    attr = data.attributes[name]
    if attr.domain != domain:
        raise ValueError(f'{name} must be on {domain}')
    out = np.empty(len(attr.data), dtype=dtype)
    attr.data.foreach_get('value', out)
    return out


def _geometry(data):
    xyz = np.empty((len(data.position_data), 3), np.float32)
    data.position_data.foreach_get('vector', xyz.ravel())
    offsets = np.empty(len(data.curve_offset_data), np.int32)
    data.curve_offset_data.foreach_get('value', offsets)
    if len(offsets) == len(data.curves):
        offsets = np.append(offsets, np.int32(len(xyz)))
    return xyz, offsets


def macro_guides(data):
    """Extract authored guide rows, including multiple rows per v0.3 motion lock."""
    xyz, off = _geometry(data)
    name = 'guide_curve_index' if 'guide_curve_index' in data.attributes else 'lock_id'
    ids = _column(data, name, 'CURVE', np.int32)
    flags = _column(data, 'groom_guide', 'CURVE', np.int32)
    guides = {}
    for i in np.flatnonzero(flags == 1):
        key = int(ids[i])
        if key in guides:
            raise ValueError(f'Duplicate authored guide identifier {key}')
        guides[key] = xyz[off[i]:off[i+1]]
    return guides


def _core_counts(data, offsets):
    core = _column(data, 'groom_core', 'POINT', bool)
    starts = offsets[:-1]
    if not np.all(core[starts]) or np.any(core[offsets[1:] - 1]):
        raise ValueError('Expected a contiguous internal prefix on each strand')
    changes = np.flatnonzero(core[1:] != core[:-1]) + 1
    transitions = changes[~core[changes]]
    if len(transitions) != len(starts) or np.any(transitions >= offsets[1:]):
        raise ValueError('Found an internal control after the exterior emergence')
    return transitions - starts


def bind_blender(render_obj, guides_obj=None):
    """Use unevaluated data in the groom's local space. Pass posed guides in that same space."""
    if guides_obj is None:
        guides_obj = render_obj['mesh_to_groom_guide_object']
    transform = np.asarray(render_obj.matrix_world.inverted() @ guides_obj.matrix_world)
    guides = {k: p @ transform[:3,:3].T + transform[:3,3] for k,p in macro_guides(guides_obj.data).items()}
    data = render_obj.data
    points, offsets = _geometry(data)
    core = None
    guide_core = None
    indexed = 'guide_curve_index' in data.attributes and 'guide_curve_index' in guides_obj.data.attributes
    guide_key = 'guide_curve_index' if indexed else 'lock_id'
    if 'groom_core' in data.attributes and 'groom_core' in guides_obj.data.attributes:
        core = _core_counts(data, offsets)
        _, goff = _geometry(guides_obj.data)
        gids = _column(guides_obj.data, guide_key, 'CURVE', np.int32)
        guide_core = dict(zip(gids, _core_counts(guides_obj.data, goff), strict=True))
    return ConformalBinding.bind(guides, points, offsets, _column(data, guide_key, 'CURVE', np.int32),
        _column(data, 'parent_lock_id', 'CURVE', np.int32), _column(data, 'parent_u', 'CURVE', np.float32),
        _column(data, 'parent_point_u', 'POINT', np.float32),
        render_core_counts=core, guide_core_counts=guide_core)


ATTR_XPBD_BIND_U = 'xpbd_bind_u'


ATTR_COHERENT_GROUP = 'xpbd_coherent_group'


def _braid_partition(points, offsets, regions, center, radius, front, updo, side_braids):
    """Select the hanging portion of an authored updo or twin-braid style."""
    axis, sign = {'POS_X': (0, 1), 'NEG_X': (0, -1), 'POS_Y': (1, 1), 'NEG_Y': (1, -1)}[front]
    tip = (points[offsets[1:] - 1] - center) / radius
    groups = np.zeros(len(tip), dtype=np.int32)
    if updo:
        # The native lobe classification is local. Require the hanging rear
        # segment and leave temple curls and every gathered mount independent.
        plait = (regions == 2) & (tip[:, axis] * sign < -.25) & (tip[:, 2] < -.95)
        groups[plait] = 1
    if side_braids:
        tail = (tip[:, 2] < -1.35) & (tip[:, axis] * sign < .40) & ~np.isin(regions, (0, 1))
        lateral = tip[:, 1 - axis]
        groups[tail & (lateral < -.69)] = 2
        groups[tail & (lateral > .69)] = 3
    return groups


def _axial_stations(points, offsets, arc, groups, bounds):
    """Both sides of an interlaced cross section address the same donor station."""
    phase = arc.copy()
    for group, (top, bottom) in bounds.items():
        for row in np.flatnonzero(groups == group):
            a, b = offsets[row:row + 2]
            depth = np.maximum.accumulate(top - points[a:b, 2])
            axial = np.clip(depth / (top - bottom), 0.0, 1.0)
            phase[a:b] = axial
            phase[a] = 0.0
    return phase


def _configure_motion_fields(groom, guide, side_braids):
    from .native_bridge import _attribute, dynamics_fields

    if guide is not None and guide.data == groom.data:
        raise ValueError('The guide and the groom must have separate Curves data')
    objects = (groom, guide) if guide is not None else (groom,)
    required = {'updo_region', 'lock_id', 'ombre_factor'}
    if any(not required.issubset(obj.data.attributes.keys()) or 'groom_core' in obj.data.attributes
           for obj in objects):
        return
    center = groom.get('mesh_to_groom_cranial_center')
    if center is None:
        scalp = groom.data.surface
        if scalp is None or scalp.type != 'MESH' or not scalp.data.vertices:
            raise ValueError('The groom requires its generated scalp to bind braided mounts')
        center = np.mean([vertex.co[:] for vertex in scalp.data.vertices], axis=0)
    center = np.asarray(center, dtype=np.float32)
    radius = max(float(groom.get('groom_head_radius', .095)), 1e-6)
    front = groom.get('detected_front_axis', 'POS_X')
    records = []
    for obj in objects:
        points, offsets = _geometry(obj.data)
        regions = _column(obj.data, 'updo_region', 'CURVE', np.int32)
        arc = _column(obj.data, 'ombre_factor', 'POINT', np.float32)
        records.append((obj.data, points, offsets, regions, arc))
    updo = groom.get('mesh_to_groom_updo_mount') is not None or np.any(records[-1][3] == 1)
    groups = [_braid_partition(p, off, regions, center, radius, front, updo, side_braids)
              for _, p, off, regions, _ in records]
    # Make the partition on whole native locks. Splitting a lock on fiber
    # tips alone can move every matching donor into a different group.
    locks = [_column(data, 'lock_id', 'CURVE', np.int32) for data, *_ in records]
    donor_locks = locks[-1]
    key, inverse = np.unique(locks[0], return_inverse=True)
    votes = np.zeros((len(key), 4), dtype=np.int64)
    np.add.at(votes, (inverse, groups[0]), 1)
    assignment = np.argmax(votes, axis=1).astype(np.int32)
    groups[0] = assignment[inverse]
    if len(records) == 2:
        donor_key = np.searchsorted(key, donor_locks).clip(0, len(key) - 1)
        groups[1] = np.where(key[donor_key] == donor_locks, assignment[donor_key], 0)
    bounds = {}
    _, donor, offsets, _, _ = records[-1]
    for group in np.unique(groups[0][groups[0] > 0]):
        rows = np.flatnonzero(groups[-1] == group)
        if not rows.size:
            for labels in groups:
                labels[labels == group] = 0
            continue
        top = float(np.quantile(donor[offsets[rows], 2], .90)) + .02 * radius
        bottom = float(np.quantile(donor[offsets[rows + 1] - 1, 2], .35))
        if top - bottom < .40 * radius:
            for labels in groups:
                labels[labels == group] = 0
            continue
        bounds[group] = top, bottom
    for (data, points, offsets, regions, arc), labels in zip(records, groups, strict=True):
        station, hold = dynamics_fields(
            arc, offsets, regions, points, has_mount=updo, emergence_length=.05 * radius,
        )
        station = _axial_stations(points, offsets, station, labels, bounds)
        _attribute(data, ATTR_XPBD_BIND_U, 'POINT', 'FLOAT', station)
        _attribute(data, 'xpbd_surface_hold', 'POINT', 'FLOAT', hold)
        _attribute(data, ATTR_COHERENT_GROUP, 'CURVE', 'INT', labels)


def attach_xpbd_hair_dynamics(
    groom_obj,
    *,
    use_external_guides: bool = True,
    max_guide_curves: int = 1536,
    guide_points: int = 16,
    root_pin_points: int = 2,
    spine_smoothing: float = 0.18,
    shape_retention: float = 0.12,
    preset: str = 'WAVY_LOCKS',
    collider_collection=None,
    deform_on_surface: bool = False,
    self_collision: bool = False,
    constraint_damping: float = 0.02,
    linear_damping: float = 1.25,
    side_braids: bool = False,
):
    """Configure generic gpu_xpbd_cloth (Schema 11+) Hair Dynamics on a generated groom.

    Communicates exclusively via producer-agnostic contracts (`xpbd_bind_u`, `lock_id`,
    `guide_curves_object`, and `hair_guide_spine_smoothing`).
    """
    if groom_obj is None or getattr(groom_obj, 'type', None) != 'CURVES':
        raise ValueError('Expected a Blender CURVES groom object')
    if not hasattr(groom_obj, 'gpuxpbd'):
        raise RuntimeError('gpu_xpbd_cloth extension is not registered in Blender')

    import importlib
    import bpy

    registered = [name for name in bpy.context.preferences.addons.keys()
                  if name.rsplit('.', 1)[-1] == 'gpu_xpbd_cloth']
    package = importlib.import_module(registered[0] if registered else 'gpu_xpbd_cloth')
    if getattr(package, 'HAIR_GUIDE_BAKE_ABI', 0) < 2:
        raise RuntimeError('Install the GPU XPBD Cloth 1.0.3 companion for native guide-proxy baking')
    xpbd_gn = importlib.import_module(package.__name__ + '.geonodes')

    if not 64 <= max_guide_curves <= 32768 or not 4 <= guide_points <= 64:
        raise ValueError('XPBD supports 64–32768 guides and 4–64 points per guide')
    if not 1 <= root_pin_points < guide_points:
        raise ValueError('Pinned root points must leave at least one free guide point')
    if not 0 <= shape_retention <= 1 or not 0 <= spine_smoothing <= 1:
        raise ValueError('Shape retention and guide smoothing must be in [0, 1]')
    if not 0 <= constraint_damping <= 10:
        raise ValueError('Constraint damping must be in [0, 10]')
    if not 0 <= linear_damping <= 20:
        raise ValueError('Linear damping must be in [0, 20]')

    guides_obj = groom_obj.get('mesh_to_groom_guide_object') if use_external_guides else None
    if use_external_guides and guides_obj is None:
        raise ValueError('This groom has no authored guide object')
    stage = xpbd_gn.find_hair_stage(groom_obj, include_disabled=True)
    if stage is not None and xpbd_gn.is_hair_cache_bridge_tree(stage.cloth_group):
        xpbd_gn.remove_curves_cache_modifier(groom_obj)
        stage = xpbd_gn.find_hair_stage(groom_obj, include_disabled=True)
    if stage is None:
        mod = groom_obj.modifiers.new(xpbd_gn.NG_HAIR_DYNAMICS, 'NODES')
        mod.node_group = xpbd_gn.ensure_gpu_hair_dynamics_group()
        stage = xpbd_gn.find_hair_stage(groom_obj, include_disabled=True)
    if stage is None or not stage.is_top_level_modifier:
        raise RuntimeError('Hair Dynamics requires a top-level GPU XPBD modifier')
    xpbd_gn.ensure_gpu_hair_dynamics_group(stage.cloth_group)
    if stage.has_baked_pc2_modifier():
        xpbd_gn.retire_hair_cache(stage, delete_file=False)
    _configure_motion_fields(groom_obj, guides_obj, side_braids)
    from .groom_setup import ensure_matte_scalp
    ensure_matte_scalp(groom_obj)
    # The cache must see the exact render topology after density and UV deform.
    stack = groom_obj.modifiers
    stack.move(list(stack).index(stage.modifier), len(stack) - 1)
    stage.modifier.show_viewport = stage.modifier.show_render = True
    surface_deform = bool(deform_on_surface) and not xpbd_gn.has_upstream_surface_deform(groom_obj, stage.modifier)

    cfg = groom_obj.gpuxpbd
    cfg.role = 'HAIR'
    cfg.hair_guide_stage = 'POST'
    cfg.hair_preset = preset
    cfg.hair_use_guide_proxy = True
    cfg.hair_max_guide_curves = int(max_guide_curves)
    cfg.hair_guide_points = int(guide_points)
    cfg.hair_root_pin_points = int(root_pin_points)
    cfg.hair_guide_spine_smoothing = float(spine_smoothing)
    cfg.hair_root_stiffness = 0.85
    cfg.hair_shape_retention = float(shape_retention)
    cfg.hair_tip_taper = 0.58
    cfg.enable_self_collision = bool(self_collision)
    cfg.damping = float(linear_damping)
    cfg.constraint_damping = float(constraint_damping)
    cfg.hair_deform_on_surface = surface_deform
    cfg.guide_curves_object = guides_obj
    if collider_collection is not None:
        cfg.collider_collection = collider_collection
        stage.set_value('Effectors Collection', collider_collection)

    for socket, value in (
        ('Guide Proxy', True),
        ('Max Guide Curves', int(max_guide_curves)),
        ('Points per Guide', int(guide_points)),
        ('Pinned Root Points', int(root_pin_points)),
        ('Substeps', 12),
        ('Constraint Steps', 4),
        ('Root Stiffness', cfg.hair_root_stiffness),
        ('Shape Retention', cfg.hair_shape_retention),
        ('Tip Taper', cfg.hair_tip_taper),
        ('Self Collision', bool(self_collision)),
        ('Linear Damping', float(linear_damping)),
        ('Constraint Damping', float(constraint_damping)),
        (xpbd_gn.HAIR_SPINE_SMOOTHING, float(spine_smoothing)),
        ('Deform on Surface', surface_deform),
        (xpbd_gn.HAIR_SOURCE, guides_obj),
    ):
        stage.set_value(socket, value)
        actual = stage.get_value(socket)
        if actual is None and value is None:
            continue
        if isinstance(value, float) and actual is not None and abs(actual - value) < 1e-6:
            continue
        if actual != value:
            raise RuntimeError(f'GPU Hair Dynamics could not set the {socket!r} input')
    pin_source = guides_obj if guides_obj is not None else groom_obj
    if 'xpbd_surface_hold' in pin_source.data.attributes:
        stage.set_attribute_binding('Pin Group', 'xpbd_surface_hold')
        if stage.get_attribute_binding('Pin Group') != 'xpbd_surface_hold':
            raise RuntimeError('GPU Hair Dynamics could not bind the mount field')
    stage.ensure_cache_active(False)
    groom_obj.update_tag()
    return stage
