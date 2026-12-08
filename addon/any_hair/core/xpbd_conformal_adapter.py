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
    # Build the minimal rotations in bulk. Only the prefix product is serial.
    axis = np.cross(t[:-1], t[1:])
    cosine = np.einsum('ij,ij->i', t[:-1], t[1:])
    skew = np.zeros((len(axis), 3, 3), dtype=t.dtype)
    skew[:, (0, 1, 2), (1, 2, 0)] = -axis[:, (2, 0, 1)]
    skew[:, (1, 2, 0), (0, 1, 2)] = axis[:, (2, 0, 1)]
    identity = np.eye(3, dtype=t.dtype)
    rotation = identity + skew + (skew @ skew) / np.maximum(1 + cosine[:, None, None], 1e-9)
    reversal = cosine < -1 + 1e-9
    rotation[reversal] = identity
    for i, matrix in enumerate(rotation, 1):
        n[i] = matrix @ n[i-1]
        if reversal[i-1]:
            n[i] = _unit(n[i] - np.dot(n[i], t[i]) * t[i])
    return t, _unit(n - np.einsum('ij,ij->i', n, t)[:, None] * t)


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
             root_normals=None, render_core_counts=None, guide_core_counts=None,
             render_stations=None, guide_stations=None):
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
        if render_stations is not None or guide_stations is not None:
            render_stations = np.asarray(render_stations, dtype=np.float64)
            if (render_stations.shape != u.shape or not np.isfinite(render_stations).all() or
                    np.any(render_stations[offsets[:-1]] != 0.) or
                    np.any(render_stations[offsets[1:] - 1] != 1.) or
                    np.any(np.diff(render_stations)[same_curve] <= 0.) or np.any(attached) or
                    render_core_counts is not None or guide_stations is None):
                raise ValueError('Invalid authored scalp-to-tip stations')
            for key, guide in guides.items():
                knots = np.asarray(guide_stations[key], dtype=np.float64)
                if (knots.shape != (len(guide),) or not np.isfinite(knots).all() or
                        knots[0] != 0. or knots[-1] != 1. or np.any(np.diff(knots) <= 0.)):
                    raise ValueError(f'Lock {key}: invalid authored scalp-to-tip stations')
                guide_knots[key] = knots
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
            arc = _arc(points[sl]) if render_stations is None else render_stations[sl]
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
        guides_obj = render_obj['any_hair_guide_object']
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
    stations = knots = None
    if 'scalp_gather_end' in data.attributes:
        _, goff = _geometry(guides_obj.data)
        gids = _column(guides_obj.data, guide_key, 'CURVE', np.int32)
        values = _column(guides_obj.data, ATTR_XPBD_BIND_U, 'POINT', np.float32)
        knots = dict(zip(gids, np.split(values, goff[1:-1]), strict=True))
        stations = _column(data, ATTR_XPBD_BIND_U, 'POINT', np.float32)
    return ConformalBinding.bind(guides, points, offsets, _column(data, guide_key, 'CURVE', np.int32),
        _column(data, 'parent_lock_id', 'CURVE', np.int32), _column(data, 'parent_u', 'CURVE', np.float32),
        _column(data, 'parent_point_u', 'POINT', np.float32),
        render_core_counts=core, guide_core_counts=guide_core,
        render_stations=stations, guide_stations=knots)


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


def author_gathered_throats(groom, guide):
    """Populate the shared collar contract on native render and guide Curves."""
    from .gathered_throats import (
        ATTR_MOTION_LOCK, ATTR_TAIL_BIND_U, ATTR_TIE_GROUP, ATTR_TIE_INDEX,
        Paths, apply_cinch, find_collars, label_collars, motion_locks,
    )
    from .native_bridge import _attribute

    objects = (groom, guide) if guide is not None else (groom,)
    if any('scalp_gather_end' not in obj.data.attributes for obj in objects):
        return
    existing = [(ATTR_TIE_GROUP in obj.data.attributes, ATTR_TIE_INDEX in obj.data.attributes) for obj in objects]
    if all(group and index for group, index in existing):
        return
    if any(group or index for group, index in existing):
        raise ValueError('Incomplete gathered-throat fields on the render and guide grooms')
    center = np.asarray(groom['any_hair_cranial_center'], dtype=np.float32)
    radius = float(groom['groom_head_radius'])
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('Invalid skull radius for gathered-throat detection')
    axis, sign = {'POS_X': (0, 1), 'NEG_X': (0, -1), 'POS_Y': (1, 1), 'NEG_Y': (1, -1)}[groom['detected_front_axis']]

    def cranial(points):
        local = (np.asarray(points, dtype=np.float32) - center) / radius
        return local[..., [axis, 1 - axis, 2]] * np.array([sign, sign if axis == 0 else -sign, 1], np.float32)

    def geometry(obj):
        data = obj.data
        points, offsets = _geometry(data)
        if obj != groom:
            relative = np.asarray(groom.matrix_world.inverted() @ obj.matrix_world, dtype=np.float32)
            points = points @ relative[:3, :3].T + relative[:3, 3]
        return Paths(cranial(points), offsets), _column(data, 'updo_region', 'CURVE', np.int32)

    master, regions = geometry(objects[-1])
    mount = groom.get('any_hair_updo_mount')
    collars = find_collars(master, regions, None if mount is None else cranial(mount))
    guide_labels, guide_indices = label_collars(master, regions, collars)
    # Only sections represented by donors are bindable. Qualify the same
    # sections on the render fibers using their actual rest geometry.
    if collars:
        counts = np.bincount(guide_labels, minlength=len(collars) + 1)
        collars = [collar for i, collar in enumerate(collars, 1) if counts[i] >= 2]
        guide_labels, guide_indices = label_collars(master, regions, collars)
    render_paths = render_labels = render_indices = render_locks = donor_locks = None
    if guide is not None and collars:
        render_paths, render_regions = geometry(groom)
        render_labels, render_indices = label_collars(render_paths, render_regions, collars)
        donor_locks = _column(guide.data, 'lock_id', 'CURVE', np.int32)
        render_locks = motion_locks(
            render_paths, master, render_labels, guide_labels,
            _column(groom.data, 'lock_id', 'CURVE', np.int32), donor_locks,
            _column(groom.data, 'foreground_tier', 'CURVE', np.int32),
            _column(guide.data, 'foreground_tier', 'CURVE', np.int32),
        )
    for obj in reversed(objects):
        if obj == objects[-1]:
            paths, labels, index = master, guide_labels, guide_indices
        elif render_paths is not None:
            paths, labels, index = render_paths, render_labels, render_indices
        else:
            labels = np.zeros(len(obj.data.curves), dtype=np.int32)
            index = np.full_like(labels, -1)
        if np.any(labels):
            station = _column(obj.data, ATTR_XPBD_BIND_U, 'POINT', np.float32)
            hold = _column(obj.data, 'xpbd_surface_hold', 'POINT', np.float32)
            apply_cinch(paths, labels, index, station, hold)
            _attribute(obj.data, ATTR_TAIL_BIND_U, 'POINT', 'FLOAT', station)
            _attribute(obj.data, 'xpbd_surface_hold', 'POINT', 'FLOAT', hold)
        _attribute(obj.data, ATTR_TIE_GROUP, 'CURVE', 'INT', labels)
        _attribute(obj.data, ATTR_TIE_INDEX, 'CURVE', 'INT', index)
        if render_locks is not None:
            _attribute(obj.data, ATTR_MOTION_LOCK, 'CURVE', 'INT', render_locks if obj == groom else donor_locks)


def _configure_motion_fields(groom, guide, side_braids):
    from .native_bridge import _attribute, dynamics_fields

    if guide is not None and guide.data == groom.data:
        raise ValueError('The guide and the groom must have separate Curves data')
    objects = (groom, guide) if guide is not None else (groom,)
    required = {'updo_region', 'lock_id', 'ombre_factor'}
    if any(not required.issubset(obj.data.attributes.keys()) or 'groom_core' in obj.data.attributes
           for obj in objects):
        return
    center = groom.get('any_hair_cranial_center')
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
    updo = groom.get('any_hair_updo_mount') is not None or np.any(records[-1][3] == 1)
    groups = [_braid_partition(p, off, regions, center, radius, front, updo, side_braids)
              for data, p, off, regions, _ in records]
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
    for (data, points, offsets, regions, arc), labels in zip(records, groups, strict=True):
        if 'scalp_gather_end' not in data.attributes:
            station, hold = dynamics_fields(arc, offsets, regions, points, has_mount=updo, emergence_length=.05 * radius)
            _attribute(data, ATTR_XPBD_BIND_U, 'POINT', 'FLOAT', station)
            _attribute(data, 'xpbd_surface_hold', 'POINT', 'FLOAT', hold)
        _attribute(data, ATTR_COHERENT_GROUP, 'CURVE', 'INT', labels)


def _fit_tail_sections(paths, rows, collars):
    """Find a shared longitudinal coordinate through registered collar exits."""
    start = paths.roots[rows] + collars[rows]
    # Long fibers determine the axis. Short wrap ends and the return of a J
    # hook are skin detail and cannot define what a downstream section means.
    free_length = paths.arc[paths.tips[rows]] - paths.arc[start]
    long = free_length >= np.quantile(free_length, .60)
    origin = np.median(paths.points[start], axis=0)
    step = paths.sample(rows[long], paths.arc[start[long], None] + free_length[long, None] * .65)[:, 0]
    direction = _unit(np.median(step, axis=0) - origin)
    if not np.any(direction):
        raise ValueError('A gathered structure needs a nondegenerate free-tail axis')
    depth = paths.points @ direction
    reach = np.asarray([depth[a:b + 1].max() - depth[a] for a, b in zip(start, paths.tips[rows])])
    extent = float(np.quantile(reach, .85))
    if extent <= 1e-6:
        raise ValueError('A gathered structure needs a positive longitudinal span')
    return direction, extent


def _tail_section_stations(paths, rows, collars, direction, extent, stations):
    """Assign the same frame to fibers occupying the same section of a tail."""
    depth = paths.points @ direction
    for row in rows:
        start = paths.roots[row] + collars[row]
        end = paths.tips[row] + 1
        # A folded-back detail stays at the section it has already reached.
        # Keep the collar as the last zero even for a backward-facing exit.
        projected = (depth[start + 1:end] - depth[start]) / extent
        stations[start + 1:end] = np.clip(np.maximum.accumulate(projected), 1e-7, 1.)


def _tail_support(paths, ties, collars, radius, forward_axis, lateral_axis, head_center):
    """Sample the rest envelope of the free fibers that actually cross a collar."""
    from mathutils.kdtree import KDTree

    support = {}
    for tie in np.unique(ties[ties > 0]):
        rows = np.flatnonzero(ties == tie)
        start = paths.arc[paths.roots[rows] + collars[rows]]
        length = paths.arc[paths.tips[rows]] - start
        steps = max(16, int(np.quantile(length, .85) / (.12 * radius)))
        samples = paths.sample(rows, start[:, None] + length[:, None] * np.linspace(0., 1., steps))
        points = samples.reshape(-1, 3)
        tree_points = np.asarray(points, dtype=np.float32)
        tree = KDTree(len(points))
        for first in range(0, len(tree_points), 8192):
            for i, point in enumerate(tree_points[first:first + 8192].tolist(), first):
                tree.insert(point, i)
        tree.balance()
        collar = np.median(paths.points[paths.roots[rows] + collars[rows]], axis=0)
        side = np.sign(collar[lateral_axis] - head_center[lateral_axis])
        lateral = side * (points[:, lateral_axis] - head_center[lateral_axis])
        forward = points[:, forward_axis]
        extent = collar[2] - float(np.quantile(points[:, 2], .10))
        bounds = tree_points.min(axis=0), tree_points.max(axis=0)
        support[int(tie)] = (tree, collar, side, np.quantile(lateral, .03),
                             np.quantile(forward, [.01, .99]), extent, bounds)
    return support


def _tail_followers(paths, ties, support, radius, forward_axis, lateral_axis, head_center):
    """Attach loose layers that trace the same distal volume over several sections."""
    domains = ties.copy()
    if not support:
        return domains
    rows = np.flatnonzero(ties == 0)
    if not len(rows):
        return domains
    lengths = paths.arc[paths.tips[rows]]
    samples = paths.sample(rows, lengths[:, None] * np.array([.54, .66, .78, .90, 1.]))
    limit = .24 * radius
    best = np.full(len(rows), limit)
    branch = np.zeros_like(domains)
    sides = {entry[2] for entry in support.values()}
    queries = samples.astype(np.float32)
    for tie, (tree, collar, side, lateral_min, forward_range, extent, bounds) in support.items():
        if sides == {-1, 1}:
            # A hollow lock can have separated layers that are absent from
            # the collar samples. Below the bifurcation, include layers that
            # stay on the same side and run down the same branch corridor.
            lateral = side * (samples[..., lateral_axis] - head_center[lateral_axis])
            depth = collar[2] - samples[..., 2]
            forward = samples[..., forward_axis]
            inside = ((lateral > max(.55 * radius, lateral_min - .15 * radius)) &
                      (depth > max(.55 * radius, .27 * extent)) &
                      (forward > forward_range[0] - .32 * radius) &
                      (forward < forward_range[1] + .32 * radius))
            if extent > 2.65 * radius:
                # Far below a high collar, opposing tails define disjoint
                # lateral branches even when an outer turn misses the sampled
                # core in the fore/aft direction.
                distal = ((depth > max(1.35 * radius, .30 * extent)) &
                          (lateral > max(.65 * radius, .56 * abs(collar[lateral_axis] - head_center[lateral_axis]))))
                inside |= distal
            covered = inside[:, -1] & (inside.sum(axis=1) >= 3)
            branch[rows[covered]] = tie
        # A tip near another lock is insufficient. The distal path must run
        # through that lock's envelope, and the tip must end there as well.
        lo, hi = bounds
        box_delta = np.maximum(np.maximum(lo - queries, queries - hi), 0.)
        lower = np.linalg.norm(box_delta.astype(np.float64), axis=-1)
        # Bounds use the same float32 coordinates as mathutils. Allow for
        # rounding of the distance returned by the tree at a tie boundary.
        lower *= 1. - 8. * np.finfo(np.float32).eps
        median_lower = np.partition(lower, 2, axis=1)[:, 2]
        active = np.flatnonzero(median_lower + .60 * lower[:, -1] < best)
        find = tree.find
        terminal = np.fromiter((find(p)[2] for p in queries[active, -1].tolist()),
                               dtype=np.float64, count=len(active))
        remaining = np.nextafter(best[active] - .60 * terminal, np.inf)
        viable = median_lower[active] < remaining
        active, terminal, remaining = active[viable], terminal[viable], remaining[viable]
        distances = np.full((len(active), 5), np.inf)
        distances[:, -1] = terminal
        # A probe beyond the winning radius cannot affect a winning median.
        probe_rows, probes = np.nonzero(lower[active, :4] < remaining[:, None])
        distances[probe_rows, probes] = np.fromiter(
            (find(p)[2] for p in queries[active[probe_rows], probes].tolist()),
            dtype=np.float64, count=len(probes),
        )
        score = np.partition(distances, 2, axis=1)[:, 2] + .60 * terminal
        wins = score < best[active]
        best[active[wins]] = score[wins]
        domains[rows[active[wins]]] = tie
    return np.where(domains > 0, domains, branch)


def _free_curve_lengths(paths, stations, domains, mounts):
    roots, tips = paths.roots, paths.tips
    lo, hi = roots.copy(), tips.copy()
    while np.any(lo < hi):
        mid = lo + (hi - lo + 1) // 2
        zero = stations[mid] == 0.0
        lo, hi = np.where(zero, mid, lo), np.where(zero, hi, mid - 1)
    emerg = np.where(stations[tips] > 0.0, lo, roots)
    tied = (domains > 0) & (mounts >= 0)
    emerg = np.where(tied, np.minimum(roots + np.maximum(mounts, 0), tips), emerg)
    return np.maximum(paths.arc[tips] - paths.arc[emerg], 0.0)


def _stratify_locks_by_length(
    target_paths,
    donor_paths,
    target_stations,
    donor_stations,
    target_dom,
    donor_dom,
    target_plaits,
    donor_plaits,
    target_locks,
    donor_locks,
    target_mounts,
    donor_mounts,
    radius: float,
):
    t_len = _free_curve_lengths(target_paths, target_stations, target_dom, target_mounts)
    d_len = _free_curve_lengths(donor_paths, donor_stations, donor_dom, donor_mounts)

    def _tiers(lengths, dom, plaits):
        structured = (dom > 0) | (plaits > 0)
        step = np.where(structured, 0.32 * radius, 0.24 * radius)
        cap = np.where(structured, 5, 9)
        return np.minimum((lengths / np.maximum(step, 1e-4)).astype(np.int32), cap)

    t_tier = _tiers(t_len, target_dom, target_plaits)
    d_tier = _tiers(d_len, donor_dom, donor_plaits)

    usable = (donor_stations[donor_paths.tips] >= 1.0 - 1e-6) & (d_len > 1e-6)
    usable_rows = np.flatnonzero(usable)
    if usable_rows.size == 0:
        return t_tier.astype(np.int32), d_tier.astype(np.int32)

    # Stratify purely by (domain, plait, physical_length_tier) rather than trapping child fibers
    # inside sparse legacy lock_id buckets up to 8-13cm away from their nearest donor guide!
    part_tiers: dict[tuple[int, int], list[int]] = {}
    for r in usable_rows:
        pk = (int(donor_dom[r]), int(donor_plaits[r]))
        part_tiers.setdefault(pk, []).append(int(d_tier[r]))
    part_tier_arr = {k: np.unique(np.asarray(v, dtype=np.int32)) for k, v in part_tiers.items()}

    out_t_tier = t_tier.copy()
    for pk in np.unique(np.column_stack((target_dom, target_plaits)), axis=0):
        pk_t = (int(pk[0]), int(pk[1]))
        avail = part_tier_arr.get(pk_t)
        if avail is None or avail.size == 0:
            avail = part_tier_arr.get((0, 0))
        if avail is not None and avail.size > 0:
            mask = (target_dom == pk_t[0]) & (target_plaits == pk_t[1])
            vals = t_tier[mask]
            idx = np.abs(vals[:, None] - avail[None, :]).argmin(axis=1)
            out_t_tier[mask] = avail[idx]

    return out_t_tier.astype(np.int32), d_tier.astype(np.int32)


def _apply_emergence_hold(paths, gather, domain, mounted, hold, radius):
    """Keep the internal stem rigid, then release along the visible arc."""
    for row, (root, tip) in enumerate(zip(paths.roots, paths.tips, strict=True)):
        emergence = root + gather[row]
        # Tied tails already have a collar-based release. Keep it intact
        # downstream of the stem, along with the fully held bun regions.
        if domain[row] > 0 or mounted[row]:
            hold[root:emergence + 1] = 1.0
            continue
        arc = paths.arc[root:tip + 1] - paths.arc[emergence]
        exterior_length = arc[-1]
        start = min(.16 * exterior_length, .14 * radius)
        width = max(1e-8, min(.18 * exterior_length, .30 * radius))
        t = np.clip((arc - start) / width, 0.0, 1.0)
        hold[root:tip + 1] = 1.0 - t**3 * (10.0 + t * (-15.0 + 6.0 * t))


def _author_sculpted_structures(groom, guide):
    from .gathered_throats import (
        ATTR_MOTION_LOCK, ATTR_TAIL_BIND_U, ATTR_TIE_GROUP, ATTR_TIE_INDEX, Paths, apply_cinch, motion_locks,
    )
    from .native_bridge import _attribute

    objects = (groom,) if guide is None else (groom, guide)
    if 'groom_head_radius' not in groom or 'any_hair_cranial_center' not in groom:
        return
    records = []
    for obj in objects:
        data = obj.data
        points, offsets = _geometry(data)
        if obj != groom:
            transform = np.asarray(groom.matrix_world.inverted() @ obj.matrix_world, dtype=np.float32)
            points = points @ transform[:3, :3].T + transform[:3, 3]
        n_c = len(offsets) - 1
        ties = _column(data, ATTR_TIE_GROUP, 'CURVE', np.int32) if ATTR_TIE_GROUP in data.attributes else np.zeros(n_c, dtype=np.int32)
        collars = _column(data, ATTR_TIE_INDEX, 'CURVE', np.int32) if ATTR_TIE_INDEX in data.attributes else np.full(n_c, -1, dtype=np.int32)
        lock_name = ATTR_MOTION_LOCK if ATTR_MOTION_LOCK in data.attributes else 'lock_id'
        locks = _column(data, lock_name, 'CURVE', np.int32)
        plaits = (_column(data, ATTR_COHERENT_GROUP, 'CURVE', np.int32)
                  if ATTR_COHERENT_GROUP in data.attributes else np.zeros(n_c, dtype=np.int32))
        records.append((data, Paths(points, offsets), ties, collars, locks, plaits))

    _, paths, ties, collars, donor_locks, _ = records[-1]
    radius = float(groom['groom_head_radius'])
    forward_axis = 0 if groom['detected_front_axis'].endswith('X') else 1
    head_center = np.asarray(groom['any_hair_cranial_center'], dtype=np.float32)
    coordinates = (radius, forward_axis, 1 - forward_axis, head_center)
    support = _tail_support(paths, ties, collars, *coordinates) if np.any(ties > 0) else {}
    domains = [_tail_followers(path, labels, support, *coordinates) if support else labels.copy()
               for _, path, labels, *_ in records]
    mounts_list = []
    for (_, path, t_labels, t_collars, _, _), dom in zip(records, domains, strict=True):
        mnt = t_collars.copy()
        for row in np.flatnonzero((t_labels == 0) & (dom > 0)):
            first_knot, tip = path.roots[row], path.tips[row]
            z_root = (path.points[first_knot, 2] - head_center[2]) / max(radius, 1e-6)
            end = np.searchsorted(path.arc[first_knot:tip + 1], path.arc[tip] * .52, side='right')
            end = min(end, tip - first_knot)
            collar = support[dom[row]][1]
            relative = path.points[first_knot:first_knot + end] - collar
            max_r = (.22 * radius) if z_root > 0.58 else (.32 * radius)
            if len(relative):
                distance2 = np.einsum('ij,ij->i', relative, relative)
                closest = int(np.argmin(distance2))
                if closest >= 2 and closest < (tip - first_knot - 2) and distance2[closest] < max_r**2:
                    mnt[row] = closest
                else:
                    dom[row] = 0
            else:
                dom[row] = 0
        mounts_list.append(mnt)

    if len(records) == 2 and support and 'foreground_tier' in records[0][0].attributes and 'foreground_tier' in records[1][0].attributes:
        data, target, _, _, locks, _ = records[0]
        locks = motion_locks(
            target, paths, domains[0], domains[1], locks, donor_locks,
            _column(data, 'foreground_tier', 'CURVE', np.int32),
            _column(records[1][0], 'foreground_tier', 'CURVE', np.int32),
        )
        records[0] = (*records[0][:4], locks, records[0][-1])

    final_stations = []
    for (data, p_obj, _, _, _, _), domain, mounts in zip(records, domains, mounts_list, strict=True):
        # Keep multi-guide resolution for both braids and tied tails (no single-spine noodle collapse).
        _attribute(data, 'xpbd_structure_id', 'CURVE', 'INT', np.zeros(len(domain), dtype=np.int32))
        _attribute(data, 'xpbd_structure_mount', 'CURVE', 'INT', mounts)
        hold = _column(data, 'xpbd_surface_hold', 'POINT', np.float32)
        stations = _column(data, ATTR_XPBD_BIND_U, 'POINT', np.float32)
        if np.any(domain > 0):
            _attribute(data, ATTR_TIE_GROUP, 'CURVE', 'INT', domain)
            _attribute(data, ATTR_TIE_INDEX, 'CURVE', 'INT', mounts)
            apply_cinch(p_obj, domain, mounts, stations, hold)
            _attribute(data, ATTR_TAIL_BIND_U, 'POINT', 'FLOAT', stations)
        gather = _column(data, 'scalp_gather_end', 'CURVE', np.int32)
        if np.any(gather < 0) or np.any(gather >= p_obj.tips - p_obj.roots):
            raise ValueError('Invalid scalp gather boundaries')
        regions = _column(data, 'updo_region', 'CURVE', np.int32)
        mounted = ('any_hair_updo_mount' in groom) & np.isin(regions, (0, 1))
        _apply_emergence_hold(p_obj, gather, domain, mounted, hold, radius)
        _attribute(data, 'xpbd_surface_hold', 'POINT', 'FLOAT', hold)
        final_stations.append(stations)

    if len(records) == 2:
        t_locks, d_locks = _stratify_locks_by_length(
            records[0][1],
            records[1][1],
            final_stations[0],
            final_stations[1],
            domains[0],
            domains[1],
            records[0][5],
            records[1][5],
            records[0][4],
            records[1][4],
            mounts_list[0],
            mounts_list[1],
            radius,
        )
        _attribute(records[0][0], ATTR_MOTION_LOCK, 'CURVE', 'INT', t_locks)
        _attribute(records[1][0], ATTR_MOTION_LOCK, 'CURVE', 'INT', d_locks)


def attach_xpbd_hair_dynamics(
    groom_obj,
    *,
    use_external_guides: bool = True,
    max_guide_curves: int = 1800,
    guide_points: int = 16,
    root_pin_points: int = 2,
    spine_smoothing: float = 0.18,
    shape_retention: float = 0.85,
    preset: str = 'WAVY_LOCKS',
    collider_collection=None,
    deform_on_surface: bool = False,
    self_collision: bool = False,
    constraint_damping: float = 0.58,
    linear_damping: float = 0.28,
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
    bake_abi = getattr(package, 'HAIR_GUIDE_BAKE_ABI', 0)
    if bake_abi < 2:
        raise RuntimeError('Install the GPU XPBD Cloth 1.0.3 companion for native guide-proxy baking')
    sculpted = 'scalp_gather_end' in groom_obj.data.attributes
    if sculpted and bake_abi < 4:
        raise RuntimeError('Install the GPU XPBD Cloth companion with sculpted structure support')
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

    guides_obj = groom_obj.get('any_hair_guide_object') if use_external_guides else None
    if use_external_guides and guides_obj is None:
        raise ValueError('This groom has no authored guide object')
    if side_braids:
        for ob in (groom_obj, guides_obj):
            if ob is None:
                continue
            for aname in ('xpbd_tie_group', 'xpbd_tie_index', 'xpbd_tail_u'):
                if aname in ob.data.attributes:
                    ob.data.attributes.remove(ob.data.attributes[aname])
    else:
        author_gathered_throats(groom_obj, groom_obj.get('any_hair_guide_object'))
    tie_attr = groom_obj.data.attributes.get('xpbd_tie_group')
    if tie_attr is not None and bake_abi < 3:
        if np.any(_column(groom_obj.data, tie_attr.name, 'CURVE', np.int32) > 0):
            raise RuntimeError('Install the GPU XPBD Cloth companion with gathered-tail support')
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
    motion_guide = groom_obj.get('any_hair_guide_object')
    _configure_motion_fields(groom_obj, motion_guide, side_braids)
    _author_sculpted_structures(groom_obj, motion_guide)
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


def _rotate_quaternion(q, v):
    axis = q[..., 1:]
    cross = 2. * np.cross(axis, v)
    return v + q[..., :1] * cross + np.cross(axis, cross)


def _compose_quaternion(a, b):
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return np.concatenate((aw * bw - np.sum(av * bv, axis=-1, keepdims=True),
                           aw * bv + bw * av + np.cross(av, bv)), axis=-1)


def _slerp_quaternion(a, b, t):
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0., -b, b)
    angle = np.arccos(np.minimum(1., abs(dot))) / np.pi
    return _unit((1.-t)*np.sinc((1.-t)*angle)*a + t*np.sinc(t*angle)*b)


def _temporal_swing(previous, tangent, normal, rotation):
    """Carry a material rotation forward by the minimal tangent swing."""
    old = _rotate_quaternion(rotation, previous)
    cosine = np.clip(np.sum(old * tangent, axis=-1, keepdims=True), -1., 1.)
    axis = np.cross(old, tangent)
    # At the antipode the shortest axis is undefined. Use the carried material
    # normal, without selecting a world-axis-dependent branch or sign.
    reversal = (1. + cosine[:, 0]) < 1e-10
    axis[reversal] = _rotate_quaternion(rotation[reversal], normal[reversal])
    cosine[reversal] = -1.
    swing = _unit(np.concatenate((1. + cosine, axis), axis=1))
    updated = _unit(_compose_quaternion(swing, rotation))
    sign = np.sum(updated * rotation, axis=1) < 0.
    updated[sign] *= -1.
    return updated


class _SectionDistance:
    """XPBD bilateral distance between two interpolated guide particles."""
    def __init__(self, rest, indices, fractions, compliance):
        self.indices = np.stack((indices, indices + (fractions > 0.)), axis=-1)
        self.coeff = np.stack((1. - fractions, fractions), axis=-1)
        self.coeff[:, 1] *= -1.
        self.rest = np.linalg.norm(self.delta(rest), axis=1)
        self.compliance = compliance
        self.lam = np.zeros(len(indices))
        self.active = np.abs(self.coeff) > 0.
        degree = np.bincount(self.indices[self.active], minlength=len(rest))
        self.relaxation = np.minimum(1., 1.4 / np.maximum(1, np.max(degree[self.indices], axis=(1, 2))))

    def delta(self, x):
        return np.sum(self.coeff[..., None] * x[self.indices], axis=(1, 2))

    def solve(self, x, inv_mass, h):
        if not len(self.lam):
            return
        direction = self.delta(x)
        distance = np.linalg.norm(direction, axis=1)
        weights = inv_mass[self.indices]
        alpha = self.compliance / h**2
        denominator = np.sum(weights * self.coeff**2, axis=(1, 2)) + alpha
        dl = -(distance - self.rest + alpha * self.lam) / denominator * self.relaxation
        self.lam += dl
        normal = direction / np.maximum(distance[:, None], 1e-12)
        correction = (weights * self.coeff * dl[:, None, None])[..., None] * normal[:, None, None, :]
        np.add.at(x, self.indices[self.active], correction[self.active])


class _CardBundleChain:
    """XPBD backbone shared by the cards of one gathered bundle."""

    def __init__(self, root, tip):
        self.rest = np.linspace(root, tip, 7)
        self.constraints = [(i, j, np.linalg.norm(self.rest[j] - self.rest[i]), compliance)
                            for stride, compliance in ((1, 1e-8), (2, 6e-7))
                            for i in range(len(self.rest) - stride) for j in (i + stride,)]
        self.reset()

    def reset(self):
        self.points = self.rest.copy()
        self.velocity = np.zeros_like(self.rest)

    def advance(self, rotation, translation, gravity, h):
        target = self.rest @ rotation.T + translation
        prior = self.points
        x = prior + h * (self.velocity * np.exp(-6.8 * h) + h * gravity)
        x[:2] = target[:2]
        lagrange = np.zeros(len(self.constraints))
        for _ in range(5):
            for k, (i, j, rest, compliance) in enumerate(self.constraints):
                a, b = int(i >= 2), int(j >= 2)
                if not (a or b):
                    continue
                delta = x[j] - x[i]
                length = np.linalg.norm(delta)
                alpha = compliance / h**2
                dl = -(length - rest + alpha * lagrange[k]) / (a + b + alpha)
                lagrange[k] += dl
                offset = (dl / max(length, 1e-9)) * delta
                x[i] -= a * offset
                x[j] += b * offset
        self.points = x
        self.velocity = (x - prior) / h
        return ((x[-2:] - target[-2:]) @ rotation).mean(axis=0)


class RealisticCardDynamics:
    """Fixed-substep guide XPBD and row-rigid material transport for Cards v2.

    The input head pose is a rigid transform of the original card mesh space.
    Station addresses and skinning weights are immutable for the rig lifetime.
    Flutter is absent. All dynamic state lives on the guide particles.
    """
    # Measured as excess separation over rest, in skull radii.
    neighbor_detachment_limit = .06
    bundle_displacement_fraction = .38

    def __init__(self, motion, *, fps=24., substeps=6, iterations=5):
        from .gathered_throats import card_section_cages, couple_card_guides

        self.fps, self.substeps, self.iterations = float(fps), int(substeps), int(iterations)
        if not np.isfinite(self.fps) or self.fps <= 0 or min(self.substeps, self.iterations) < 1:
            raise ValueError('Expected positive FPS, substeps and iterations')
        self.radius = float(motion['skull_radius'])
        self.center = np.asarray(motion['head_center'], dtype=np.float64)
        if not np.isfinite(self.radius) or self.radius <= 0.:
            raise ValueError('Invalid Cards v2 skull radius')
        self.guides, points, self.rows = (motion[k] for k in ('guides', 'points', 'rows'))
        r, g = self.rows, self.guides
        self.rest = (points['position'].astype(np.float64) - self.center) / self.radius
        self.rest_vertices = (motion['rest_vertices'].astype(np.float64) - self.center) / self.radius
        self.tris = np.asarray(motion['triangles'], dtype=np.intp)
        self.starts = g['first_point'].astype(np.intp)
        self.ends = self.starts + g['point_count']
        expected = np.r_[0, self.ends[:-1]]
        if (not len(g) or self.ends[-1] != len(points) or np.any(g['point_count'] < 2) or
                not np.array_equal(self.starts, expected)):
            raise ValueError('Invalid guide point partition')
        row_ends = r['first_vertex'].astype(np.intp) + r['vertex_count']
        final_row = np.r_[r['card_id'][1:] != r['card_id'][:-1], True]
        # A welded tip ends its blade, which may cover only part of a guide.
        apex = (r['vertex_count'] == 1) & final_row if len(r) else False
        if (not len(r) or row_ends[-1] != len(self.rest_vertices) or np.any((r['vertex_count'] < 2) & ~apex) or
                not np.array_equal(r['first_vertex'], np.r_[0, row_ends[:-1]])):
            raise ValueError('Invalid Cards v2 vertex row partition')
        guide = g[r['guide_id']]
        self.cross_group_binds = int(np.count_nonzero(r['motion_group_id'] != guide['motion_group_id']))
        if (self.cross_group_binds or np.any(r['segment'] < guide['emergence_index']) or
                np.any(r['segment'] >= guide['point_count'] - 1) or
                not np.all((r['fraction'] >= 0.) & (r['fraction'] <= 1.))):
            raise ValueError('Invalid or cross-group Cards v2 station address')
        self.vertex_row = np.repeat(np.arange(len(r)), r['vertex_count'])
        point_rows = np.repeat(np.arange(len(g)), g['point_count'])
        index = np.arange(len(points))
        first = r['first_vertex'].astype(np.intp)
        self.row_center = np.add.reduceat(self.rest_vertices, first, axis=0) / r['vertex_count'][:, None]
        self.offset = self.rest_vertices - self.row_center[self.vertex_row]
        emergence = self.starts + g['emergence_index']
        knots = points['scalp_arc_u'].astype(np.float64)
        self.inv_mass = (index > emergence[point_rows]).astype(np.float64)
        g, self.path_neighbors = couple_card_guides(self.rest, points['tangent'], g, 1.)
        self.guides = g
        throat, cages = card_section_cages(self.rest, g, 1., np.zeros(3), motion['front_axis'])
        self.cages = {kind: _SectionDistance(self.rest, ids, fraction, (3e-8 if kind == 1 else 7e-9))
                      for kind, (ids, fraction) in cages.items()}
        # The measured tie and incoming strands stay kinematic. Collar
        # section links hold the flare immediately downstream of the tie.
        ties = (g['group_kind'] == 1) & (throat >= 0)
        self.collar_points = self.starts[ties] + throat[ties]
        throat_prefix = np.full(len(g), -1, dtype=np.intp)
        throat_prefix[ties] = self.collar_points
        self.inv_mass[index <= throat_prefix[point_rows]] = 0.
        release = np.maximum(emergence, throat_prefix)
        # Position recovery is local to the mount. Free lengths only see the
        # rod constraints, collisions, aerodynamic drag and inertial forces.
        release_u = knots[release][point_rows]
        free_u = np.clip((knots - release_u) / np.maximum(1. - release_u, 1e-6), 0., 1.)
        self.mount = np.flatnonzero((self.inv_mass > 0.) & (free_u < .14))
        self.mount_compliance = 1.5e-4 / np.maximum(1. - free_u[self.mount] / .14, .05)**2
        # Render rails and raw source guides may use different sampling and
        # curvature. Transfer bend through a coarser material rod: a set of
        # finite cross-section rotations with an integrated, inextensible axis.
        self._bind_material_rods(points, knots, release, free_u, throat)
        self.head_radii = np.array(motion['head_radii']) / self.radius
        self.neck_center = (motion['neck_center_xy'] - self.center[:2]) / self.radius
        self.neck_top = motion['neck_top_radii_xy'] / self.radius
        self.neck_bottom = motion['neck_bottom_radii_xy'] / self.radius
        self.neck_z = (motion['neck_z'] - self.center[2]) / self.radius
        self.head_floor = np.minimum(np.linalg.norm(self.rest / self.head_radii, axis=1), 1.)
        self.neck_floor = self._neck_distance(self.rest)[0].clip(max=1.)
        self.gravity = np.array([0., 0., -9.81 / (self.radius * float(motion['meters_per_world_unit']))])
        self.constraints = []
        for stride, compliance in ((1, 2e-9), (2, 2e-8)):
            valid = index[index + stride < self.ends[point_rows]]
            for phase in range(2 * stride):
                start = valid[(valid - self.starts[point_rows[valid]]) % (2 * stride) == phase]
                self.constraints.append((start, start + stride,
                                         np.linalg.norm(self.rest[start + stride] - self.rest[start], axis=1),
                                         compliance, np.zeros(len(start))))
        self.edge_pairs = np.unique(np.sort(self.tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
        self.edge_length = np.linalg.norm(np.diff(self.rest_vertices[self.edge_pairs], axis=1)[:, 0], axis=1)
        tri = self.rest_vertices[self.tris]
        edge = tri[:, 1] - tri[:, 0]
        opposite = tri[:, 2] - tri[:, 0]
        self.rest_tri_n = np.cross(edge, opposite)
        self.layer_pairs = self._layer_pairs()
        self.neighbor_pairs = self._neighbor_pairs()
        a, b = self.neighbor_pairs.T
        self.neighbor_rest_length = np.linalg.norm(self.row_center[a] - self.row_center[b], axis=1)
        self.rod_domain = np.arange(len(g))
        for members in self.bundles:
            self.rod_domain[members] = members[0]
        vertex_guide = self.rod_guide[self.vertex_row]
        self.edge_domain = self.rod_domain[vertex_guide[self.edge_pairs[:, 0]]]
        self.tri_domain = self.rod_domain[vertex_guide[self.tris[:, 0]]]
        self.edge_strain_limit = np.where(g['group_kind'][self.edge_domain] > 0, .208, .17)
        self.vertex_kind = g['group_kind'][vertex_guide]
        self.rest_area_squared = np.sum(self.rest_tri_n**2, axis=1)
        self._fit_bundle_profiles()
        self.reset()

    def _bind_material_rods(self, points, knots, release, free_u, throat):
        guides, rows = self.guides, self.rows
        group = guides['motion_group_id']
        structured = guides['group_kind'] > 0
        self.bundles = [np.flatnonzero(group == key) for key in np.unique(group[structured])]
        mount = self.rest[release].copy()
        axis = self.rest[self.ends - 1] - mount
        fallback = np.linalg.norm(axis, axis=1) < .07
        axis[fallback] = points['tangent'][release[fallback]] * .07
        axis = _unit(axis)
        row_guide = rows['guide_id']
        # Infer the release plane from upstream attachment evidence. Distal
        # guide starts are followers of that plane, never independent pivots.
        self.bundle_rows = [np.flatnonzero(np.isin(row_guide, members)) for members in self.bundles]
        self.bundle_drivers = []
        self.macro_chains = []
        for members, bundle_rows in zip(self.bundles, self.bundle_rows, strict=True):
            tail = guides['group_kind'][members[0]] == 1
            collar = members[throat[members] >= 0] if tail else np.empty(0, dtype=np.intp)
            if len(collar):
                pivot = np.median(mount[collar], axis=0)
            else:
                # Fit the shoulder from Stage 2 braid stations. The distal
                # emergence of a fragment is insufficient mount evidence.
                z = self.row_center[bundle_rows, 2]
                neck = .20 if tail else -.45
                if not tail:
                    indices = np.concatenate([np.arange(self.starts[i], self.ends[i]) for i in members])
                    observed = self.rest[indices[points['braid_section'][indices] >= 0], 2]
                    if len(observed):
                        neck = float(np.quantile(observed, .86))
                nearest = bundle_rows[np.argsort(np.abs(z - neck))[:max(3, len(bundle_rows) // 16)]]
                pivot = np.median(self.row_center[nearest], axis=0)
                pivot[2] = neck
            mount[members] = pivot
            axis[members] = (0., 0., -1.)
            tip = self.ends[members] - 1
            driver = tip[self.rest[tip, 2] < pivot[2] - .60]
            driver = driver if len(driver) else tip
            self.bundle_drivers.append(driver)
            self.macro_chains.append(_CardBundleChain(pivot, np.median(self.rest[driver], axis=0)))
        reach = np.maximum(.12, np.einsum('ij,ij->i', self.rest[self.ends-1] - mount, axis))
        for members in self.bundles:
            reach[members] = np.quantile(reach[members], .80)
        depth = np.einsum('ij,ij->i', self.row_center - mount[row_guide], axis[row_guide])
        offset = self.row_center - mount[row_guide] - depth[:, None] * axis[row_guide]
        transverse = np.zeros(len(guides))
        np.maximum.at(transverse, row_guide, np.linalg.norm(offset, axis=1) + rows['rest_width'] / (2*self.radius))
        # Average nearby loose tracks, including those with separate native
        # group IDs. The rest-path match keeps opposing layers independent.
        self.loose = np.flatnonzero(~structured)
        self.loose_neighbors = np.repeat(self.loose[:, None], 9, axis=1)
        self.loose_weights = np.zeros((len(self.loose), 9))
        self.loose_weights[:, 0] = 1.
        for index, guide in enumerate(self.loose):
            matches = sorted((gap, j) for j, gap in self.path_neighbors[guide].items() if not structured[j])[:8]
            for k, (gap, j) in enumerate(matches, 1):
                self.loose_neighbors[index, k] = j
                self.loose_weights[index, k] = np.exp(-(gap / .16)**2)
        self.rod_start = mount
        self.rod_axis = axis
        self.rod_step = np.maximum(reach, 2.0 * transverse) / 10
        self.rod_coord = np.clip(depth, 0., None) / self.rod_step[row_guide]
        self.rod_guide = row_guide
        self.rod_row_offset = self.row_center - mount[row_guide] - np.maximum(depth, 0.)[:, None] * axis[row_guide]
        # The card rows inherit the kinematic prefix of their own guide.
        # The shared rod pivot alone cannot pin the incoming side of a tie.
        release_station = knots[release[row_guide]]
        after_release = rows['scalp_arc_u'] - release_station
        follows_collar = structured[row_guide] & (depth > .06) & (
            (throat[row_guide] < 0) | (guides['group_kind'][row_guide] == 2))
        self.anchored_rows = (after_release <= 1e-7) & ~follows_collar
        blend = np.clip(after_release / np.maximum(.16 * (1. - release_station), 1e-6), 0., 1.)
        self.row_release_blend = blend * blend * (3. - 2. * blend)
        self.bundle_profile = []
        for members, bundle_rows in zip(self.bundles, self.bundle_rows, strict=True):
            rows_depth = depth[bundle_rows]
            fixed = self.anchored_rows[bundle_rows]
            start = max(0., rows_depth[fixed].max(initial=0.))
            extent = max(.48, .85 * reach[members[0]] - start)
            u = np.clip((rows_depth - start) / extent, 0., 1.)
            weight = u * u * (3. - 2. * u)
            self.bundle_profile.append((weight, extent))
            self.row_release_blend[bundle_rows] = weight
        # Loose silhouettes can share a low-frequency bend while retaining
        # their separate articulated guides and independent tip detail.
        self.loose_carrier = None
        if not self.bundles:
            z = self.row_center[:, 2]
            hanging = z < -.83
            if np.count_nonzero(hanging) >= .12 * len(z):
                tip = np.median(self.row_center[hanging], axis=0)
                shoulder = np.median(self.row_center[z > np.quantile(z, .72)], axis=0)
                extent = max(.65, .76 * (shoulder[2] - tip[2]))
                u = np.clip((.22 - z) / extent, 0., 1.)
                weight = u * u * (3. - 2. * u)
                weight[self.anchored_rows] = 0.
                self.loose_carrier = (np.arange(len(rows)), weight, extent, _CardBundleChain(shoulder, tip))
        # Sample broad finite chords rather than individual simulation edges.
        # This keeps short folds and point density irregularities out of the
        # material frame, while the rod still follows changes in bend over arc.
        fractions = np.linspace(0., 1., 11)
        self.drive_a = np.empty((len(guides), len(fractions)), dtype=np.intp)
        self.drive_b = self.drive_a.copy()
        for i, end in enumerate(self.ends):
            u = free_u[release[i]:end]
            self.drive_a[i] = np.searchsorted(u, np.maximum(0., fractions - .30)) + release[i]
            self.drive_b[i] = np.searchsorted(u, np.minimum(1., fractions + .30)) + release[i]
        self.drive_b = np.minimum(np.maximum(self.drive_a + 1, self.drive_b), self.ends[:, None] - 1)
        self.drive_a = np.minimum(self.drive_a, self.drive_b - 1)
        self.drive_rest = _unit(self.rest[self.drive_b] - self.rest[self.drive_a])
        normal = np.eye(3)[np.argmin(abs(self.drive_rest), axis=-1)]
        self.drive_normal = _unit(normal - np.sum(normal * self.drive_rest, axis=-1, keepdims=True) * self.drive_rest)
        coord = np.minimum(self.rod_coord, 10.)
        self.rod_row_seg = np.minimum(coord.astype(np.intp), 9)
        self.rod_row_t = (coord - self.rod_row_seg)[:, None]
        self.rod_row_overhang = np.maximum(self.rod_coord - 10, 0)[:, None] * self.rod_step[row_guide, None]
        self.rod_transition = np.linspace(0., 1., 11)[None, :, None]

    def _fit_bundle_profiles(self):
        """Keep the common release field continuous across actual card edges."""
        from heapq import heapify, heappop, heappush

        edge_rows = self.vertex_row[self.edge_pairs]
        tri_rows = self.vertex_row[self.tris]
        tri = self.rest_vertices[self.tris]
        # Because each row translates rigidly, the triangle altitude bounds
        # the signed area change between its two rows, even at a folded tip.
        same = tri_rows == np.roll(tri_rows, -1, axis=1)
        base = np.linalg.norm(np.roll(tri, -1, axis=1) - tri, axis=2)
        height = np.sqrt(self.rest_area_squared) / np.maximum(np.max(np.where(same, base, 0.), axis=1), 1e-12)
        pairs = np.concatenate((edge_rows, tri_rows[:, [0, 1]], tri_rows[:, [1, 2]],
                                tri_rows[:, [2, 0]], self.layer_pairs, self.neighbor_pairs))
        limits = np.concatenate((.184 * self.edge_length, np.tile(.58 * height, 3),
                                 np.full(len(self.layer_pairs), .018), np.full(len(self.neighbor_pairs), .044)))
        adjacency = [[] for _ in self.rows]
        for (a, b), limit in zip(pairs, limits, strict=True):
            if a != b:
                adjacency[a].append((b, limit))
                adjacency[b].append((a, limit))
        profiles = [(rows, weight, extent) for rows, (weight, extent) in
                    zip(self.bundle_rows, self.bundle_profile, strict=True)]
        if self.loose_carrier is not None:
            profiles.append(self.loose_carrier[:3])
        for rows, weight, extent in profiles:
            # The envelope limits differences in influence, not the simulated
            # translation. The free end still follows the bundle driver.
            amplitude = self.bundle_displacement_fraction * extent
            values = np.zeros(len(self.rows))
            values[rows] = weight * amplitude
            active = np.zeros(len(self.rows), dtype=bool)
            active[rows] = True
            for a in rows:
                values[a] = min(values[a], min((c for b, c in adjacency[a] if not active[b]), default=np.inf))
            queue = [(values[a], a) for a in rows]
            heapify(queue)
            while queue:
                value, a = heappop(queue)
                if value != values[a]:
                    continue
                for b, limit in adjacency[a]:
                    candidate = value + limit
                    if candidate < values[b]:
                        values[b] = candidate
                        heappush(queue, (candidate, b))
            weight[:] = values[rows] / amplitude

    def _neighbor_pairs(self):
        guide_rows = [np.flatnonzero(self.rod_guide == i) for i in range(len(self.guides))]
        pairs = set()
        for guide, matches in enumerate(self.path_neighbors):
            a = guide_rows[guide]
            for other in sorted(matches, key=matches.get)[:8]:
                b = guide_rows[other]
                distance = np.linalg.norm(self.row_center[a, None] - self.row_center[b], axis=2)
                nearest = distance.argmin(axis=1)
                for i, j in enumerate(nearest):
                    if distance[i, j] <= .17:
                        pairs.add(tuple(sorted((a[i], b[j]))))
        return np.asarray(sorted(pairs), dtype=np.intp).reshape(-1, 2)

    def _neighbor_detachment(self, centers):
        a, b = self.neighbor_pairs.T
        return np.linalg.norm(centers[a] - centers[b], axis=1) - self.neighbor_rest_length

    def _layer_pairs(self):
        pairs = []
        r = self.rows
        for guide_id in np.unique(r['guide_id']):
            members = np.flatnonzero((r['guide_id'] == guide_id) & ~self.anchored_rows)
            for layer in np.unique(r['layer_id'][members]):
                a = members[r['layer_id'][members] == layer]
                b = members[r['layer_id'][members] > layer]
                if len(b):
                    distance = abs(r['scalp_arc_u'][a, None] - r['scalp_arc_u'][None, b])
                    near = distance.argmin(axis=1)
                    keep = distance[np.arange(len(a)), near] <= .04
                    pairs.extend(zip(a[keep], b[near[keep]]))
        return np.asarray(pairs, dtype=np.intp).reshape(-1, 2)

    def reset(self):
        self.x = self.rest.copy()
        self.velocity = np.zeros_like(self.x)
        self.rotation = np.eye(3)
        self.translation = np.zeros(3)
        self.skin_centers = self.row_center.copy()
        self.material = np.zeros((len(self.rows), 4))
        self.material[:, 0] = 1.
        self.station_material = np.zeros(self.drive_rest.shape[:-1] + (4,))
        self.station_material[..., 0] = 1.
        for chain in self.macro_chains:
            chain.reset()
        if self.loose_carrier is not None:
            self.loose_carrier[3].reset()
        self.frame_flips = 0

    def _neck_distance(self, local):
        z0, z1 = self.neck_z
        if z1 <= z0:
            return np.full(len(local), np.inf), np.ones((len(local), 2))
        t = np.clip((local[:, 2] - z0) / (z1 - z0), 0., 1.)[:, None]
        radius = self.neck_bottom + t * (self.neck_top - self.neck_bottom)
        distance = np.linalg.norm((local[:, :2] - self.neck_center) / radius, axis=1)
        distance[(local[:, 2] < z0) | (local[:, 2] > z1)] = np.inf
        return distance, radius

    def _collide(self, x, rotation, translation):
        # Project in the moving collider's rest space. A scanned guide already
        # under the fitted analytic surface may keep its authored rest depth.
        local = (x - translation) @ rotation
        radial = local / self.head_radii
        distance = np.linalg.norm(radial, axis=1)
        hit = (distance < self.head_floor) & (self.inv_mass > 0.) & (distance > 1e-10)
        local[hit] *= (self.head_floor[hit] / distance[hit])[:, None]
        neck, _ = self._neck_distance(local)
        in_neck = (neck < self.neck_floor) & (self.inv_mass > 0.) & (neck > 1e-10)
        local[in_neck, :2] = self.neck_center + (local[in_neck, :2] - self.neck_center) * (
            self.neck_floor[in_neck] / neck[in_neck])[:, None]
        hit |= in_neck
        x[hit] = local[hit] @ rotation.T + translation

    def _substep(self, rotation, translation, h):
        target = self.rest @ rotation.T + translation
        fixed = self.inv_mass == 0.
        x0 = self.x
        x = x0 + h * (self.velocity * np.exp(-5.8 * h) + h * self.gravity)
        x[fixed] = target[fixed]
        mount = self.mount
        mount_lam = np.zeros((len(mount), 3))
        alpha = self.mount_compliance[:, None] / h**2
        w = self.inv_mass
        mount_weight = w[mount, None]
        for _, _, _, _, lam in self.constraints:
            lam.fill(0.)
        for cage in self.cages.values():
            cage.lam.fill(0.)
        for _ in range(self.iterations):
            dl = -(x[mount] - target[mount] + alpha * mount_lam) / (mount_weight + alpha)
            mount_lam += dl
            x[mount] += mount_weight * dl
            for a, b, rest, compliance, lam in self.constraints:
                delta = x[b] - x[a]
                length = np.linalg.norm(delta, axis=1)
                alpha_distance = compliance / h**2
                dl = -(length - rest + alpha_distance * lam) / (w[a] + w[b] + alpha_distance)
                lam += dl
                change = delta * (dl / np.maximum(length, 1e-12))[:, None]
                x[a] -= w[a, None] * change
                x[b] += w[b, None] * change
            for kind, cage in self.cages.items():
                for _ in range(24 if kind == 2 else 3):
                    cage.solve(x, w, h)
            self._collide(x, rotation, translation)
        self.velocity = (x - x0) / h
        self.x = x
        local = (x - translation) @ rotation
        backbone = [chain.advance(rotation, translation, self.gravity, h) for chain in self.macro_chains]
        if self.loose_carrier is not None:
            backbone.append(self.loose_carrier[3].advance(rotation, translation, self.gravity, h))
        self._transport_material(local, backbone)

    def _transport_material(self, local, backbone):
        # Follow the finite swing of each guide chord through time, carrying
        # its previous material normal through ambiguous tangent directions.
        tangent = _unit(local[self.drive_b] - local[self.drive_a])
        flat = self.station_material.reshape(-1, 4)
        updated = _temporal_swing(self.drive_rest.reshape(-1, 3), tangent.reshape(-1, 3),
                                  self.drive_normal.reshape(-1, 3), flat)
        self.frame_flips += int(np.count_nonzero(np.sum(updated * flat, axis=1) < .12))
        self.station_material = updated.reshape(self.station_material.shape)
        rotations = self.station_material.copy()
        # A transverse section of a plait or tail carries one material frame.
        for members in self.bundles:
            q = rotations[members]
            q = np.where(np.sum(q * q[:1], axis=-1, keepdims=True) < 0., -q, q)
            rotations[members] = _unit(q.mean(axis=0))
        if len(self.loose):
            q = rotations[self.loose_neighbors]
            q = np.where(np.sum(q * q[:, :1], axis=-1, keepdims=True) < 0., -q, q)
            rotations[self.loose] = _unit(np.sum(q * self.loose_weights[:, :, None, None], axis=1))
        identity = np.zeros_like(rotations)
        identity[..., 0] = 1.
        # Transfer the inertial displacement of the distal XPBD particles
        # through one spatial field per bundle. Distal cross-sections
        # translate together while preserving their material orientation.
        self.bundle_carriers = []
        for members, rows, drivers, profile, carrier in zip(
                self.bundles, self.bundle_rows, self.bundle_drivers, self.bundle_profile, backbone[:len(self.bundles)], strict=True):
            weight, extent = profile
            strand = np.median(local[drivers] - self.rest[drivers], axis=0)
            displacement = .86 * carrier + .14 * strand
            displacement[2] = 0.
            limit = self.bundle_displacement_fraction * extent
            displacement *= limit / np.hypot(limit, .78 * np.linalg.norm(displacement))
            self.bundle_carriers.append((rows, weight, displacement))
            # Local joint swing is secondary to the shared field.
            q = rotations[members]
            q = np.where(q[..., :1] < 0., -q, q)
            angle = 2. * np.arccos(np.clip(q[..., :1], 0., 1.))
            rotations[members] = _slerp_quaternion(identity[members], q, np.minimum(.10, .035 / np.maximum(angle, 1e-10)))
        if self.loose_carrier is not None:
            rows, weight, extent, _ = self.loose_carrier
            displacement = backbone[-1].copy()
            displacement[2] = 0.
            limit = self.bundle_displacement_fraction * extent
            displacement *= limit / np.hypot(limit, .78 * np.linalg.norm(displacement))
            self.bundle_carriers.append((rows, weight, displacement))
        rotations = np.where(rotations[..., :1] < 0, -rotations, rotations)
        # Limit the loose-layer joint angle so isolated narrow accents do not
        # spin away from the rest of the lock when a raw guide reverses.
        if len(self.loose):
            q = rotations[self.loose]
            angle = 2. * np.arccos(np.clip(q[..., :1], 0., 1.))
            gain = np.minimum(1., np.radians(44.) / np.maximum(angle, 1e-10))
            rotations[self.loose] = _slerp_quaternion(identity[self.loose], q, gain)
        # Bend increases over the first several sections of the mount.
        transition = np.minimum(1., self.rod_transition * 1.50)
        transition = transition**2 * (3 - 2*transition)
        rotations = _slerp_quaternion(identity, rotations, transition)
        # Smooth differing local bend and accumulated twist over neighboring
        # cross-sections. The magnitude of a common finite swing is preserved.
        for _ in range(3):
            blended = _slerp_quaternion(rotations[:, :-2], rotations[:, 2:], .5)
            rotations[:, 1:-1] = _slerp_quaternion(rotations[:, 1:-1], blended, .5)
        self.rod_rotations, self.rod_identity = rotations, identity

    def _skin_rods(self, rotations):
        mid = _slerp_quaternion(rotations[:, :-1], rotations[:, 1:], .5)
        displacement = _rotate_quaternion(mid, self.rod_axis[:, None, :]) * self.rod_step[:, None, None]
        path = np.concatenate((self.rod_start[:, None], self.rod_start[:, None] + np.cumsum(displacement, axis=1)), axis=1)
        g, k, t = self.rod_guide, self.rod_row_seg, self.rod_row_t
        self.material = _slerp_quaternion(rotations[g, k], rotations[g, k + 1], t)
        center = path[g, k] + t * displacement[g, k]
        center += _rotate_quaternion(rotations[g, -1], self.rod_axis[g]) * self.rod_row_overhang
        self.skin_centers = center + _rotate_quaternion(self.material, self.rod_row_offset)
        blend = self.row_release_blend[:, None]
        self.skin_centers = self.row_center + blend * (self.skin_centers - self.row_center)
        self.material = _slerp_quaternion(self.rod_identity[0, 0], self.material, blend)
        for rows, weight, displacement in self.bundle_carriers:
            self.skin_centers[rows] += weight[:, None] * displacement

    def _project_material(self):
        # Project joint swing against the actual card mesh. A tessellated rail
        # can contain very short longitudinal edges near a curl or a hem.
        # Feasible joint rotation is tested against those edges and faces;
        # each gathered bundle uses the same constraint domain throughout.
        previous_material, previous_centers = self.material, self.skin_centers
        rotations = self.rod_rotations
        lo = np.zeros(len(self.guides))
        hi = np.ones(len(self.guides))
        amount = hi.copy()
        for iteration in range(9):
            self._skin_rods(_slerp_quaternion(self.rod_identity, rotations, amount[self.rod_domain, None, None]))
            x = self.skin_centers[self.vertex_row] + _rotate_quaternion(self.material[self.vertex_row], self.offset)
            strain, orientation = self._shape_errors(x)
            failed = np.zeros(len(self.guides), dtype=bool)
            failed[self.edge_domain[strain > self.edge_strain_limit]] = True
            failed[self.tri_domain[orientation < .12]] = True
            a, _ = self.layer_pairs.T
            failed[self.rod_domain[self.rod_guide[a[self._layer_error(self.skin_centers) > .023]]]] = True
            if iteration == 0:
                active = failed.copy()
                if not np.any(active):
                    lo[:] = 1.
                    break
            lo = np.where(failed, lo, amount)
            hi = np.where(failed, amount, hi)
            amount = np.where(active, (lo + hi) * .5, 1.)
        # Reduce only articulated residuals when rest neighbors separate.
        # The shared bundle translation is independent of this gain.
        gains = np.ones(len(self.guides))
        pair_domains = self.rod_domain[self.rod_guide[self.neighbor_pairs]]
        for attempt in range(20):
            if attempt == 19:
                # Reuse the last feasible head-local pose if a dense neighbor
                # graph needs more iterations. All anchors still follow the head.
                self.material = previous_material
                self.skin_centers = previous_centers
                break
            self._skin_rods(_slerp_quaternion(self.rod_identity, rotations,
                                             (gains * lo)[self.rod_domain, None, None]))
            x = self.skin_centers[self.vertex_row] + _rotate_quaternion(self.material[self.vertex_row], self.offset)
            strain, orientation = self._shape_errors(x)
            failed = np.zeros(len(self.guides), dtype=bool)
            failed[self.edge_domain[strain > self.edge_strain_limit]] = True
            failed[self.tri_domain[orientation < .12]] = True
            apart = self._neighbor_detachment(self.skin_centers) > self.neighbor_detachment_limit
            failed[pair_domains[apart]] = True
            a, _ = self.layer_pairs.T
            failed[self.rod_domain[self.rod_guide[a[self._layer_error(self.skin_centers) > .024]]]] = True
            if not np.any(failed):
                break
            gains[failed] *= .67

    def _shape_errors(self, x):
        delta = np.diff(x[self.edge_pairs], axis=1)[:, 0]
        strain = np.abs(np.linalg.norm(delta, axis=1) / self.edge_length - 1.)
        tri = x[self.tris]
        face = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        q = self.material[self.vertex_row[self.tris]]
        q = np.where(np.sum(q * q[:, :1], axis=2, keepdims=True) < 0., -q, q)
        expected = _rotate_quaternion(_unit(q.sum(axis=1)), self.rest_tri_n)
        orientation = np.sum(face * expected, axis=1) / self.rest_area_squared
        return strain, orientation

    def step(self, rotation=None, translation=None):
        """Advance one frame in mesh space. Rotate about the fitted skull center.

        Translation uses mesh units. Use reset() before replaying a frame range.
        """
        from mathutils import Matrix

        rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
        translation = np.zeros(3) if translation is None else np.asarray(translation, dtype=np.float64)
        if (rotation.shape != (3, 3) or translation.shape != (3,) or not np.isfinite(translation).all() or
                not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < 0.):
            raise ValueError('Expected a proper rigid head pose')
        qa = Matrix(self.rotation.tolist()).to_quaternion()
        qb = Matrix(rotation.tolist()).to_quaternion()
        target = translation / self.radius
        self.frame_flips = 0
        h = 1. / (self.fps * self.substeps)
        for i in range(1, self.substeps + 1):
            t = i / self.substeps
            self._substep(np.asarray(qa.slerp(qb, t).to_matrix()),
                          (1. - t) * self.translation + t * target, h)
        previous_material = self.material
        self._project_material()
        self.frame_flips += int(np.count_nonzero(np.abs(np.sum(self.material * previous_material, axis=1)) < .12))
        self.rotation, self.translation = rotation, target
        return self.vertices()

    def vertices(self):
        q = self.material[self.vertex_row]
        center = self.skin_centers[self.vertex_row]
        local = _rotate_quaternion(q, self.offset)
        return ((center + local) @ self.rotation.T + self.translation) * self.radius + self.center

    def _layer_error(self, centers):
        a, b = self.layer_pairs.T
        return np.abs(np.linalg.norm(centers[a] - centers[b], axis=1) -
                      np.linalg.norm(self.row_center[a] - self.row_center[b], axis=1))

    def metrics(self, vertices):
        x = (vertices - self.center) / self.radius
        local = (x - self.translation) @ self.rotation
        strain, orientation = self._shape_errors(local)
        inverted = np.count_nonzero(orientation <= 0.)
        first = self.rows['first_vertex'].astype(np.intp)
        centers = np.add.reduceat(x, first, axis=0) / self.rows['vertex_count'][:, None]
        separation = self._layer_error(centers).max(initial=0.)
        braid = self.cages[2]
        collar_target = self.rest[self.collar_points] @ self.rotation.T + self.translation
        displacement = np.linalg.norm(local - self.rest_vertices, axis=1) * self.radius
        def mass_swing(kind):
            moved = displacement[self.vertex_kind == kind]
            return float(np.sqrt(np.mean(moved**2))) if len(moved) else 0.

        return dict(unbound_verts=len(x) - len(self.vertex_row), cross_group_binds=self.cross_group_binds,
                    max_dynamic_displacement=float(displacement.max()),
                    tail_dynamic_displacement=float(displacement[self.vertex_kind == 1].max(initial=0.)),
                    braid_dynamic_displacement=float(displacement[self.vertex_kind == 2].max(initial=0.)),
                    frame_flips=self.frame_flips, inverted_tris=int(inverted), max_edge_strain=float(strain.max()),
                    layer_separation=float(separation * self.radius),
                    max_neighbor_detachment=float(self._neighbor_detachment(centers).max(initial=0.) * self.radius),
                    whole_mass_swing=float(np.sqrt(np.mean(displacement**2))),
                    tail_mass_swing=mass_swing(1), braid_mass_swing=mass_swing(2),
                    rendered_root_drift=float(displacement[self.anchored_rows[self.vertex_row]].max(initial=0.)),
                    throat_drift=float(np.linalg.norm(self.x[self.collar_points] - collar_target, axis=1).max(initial=0.) * self.radius),
                    braid_cross_section_drift=float(np.abs(np.linalg.norm(braid.delta(self.x), axis=1) - braid.rest).max(initial=0.) * self.radius))


def bind_cards_blender(cards, **solver_options):
    """Open a persistent Cards v2 rig, including Anime lofts with welded tips."""
    from .card_setup import read_card_motion

    if cards.type != 'MESH' or cards.get('any_hair_card_style') not in {'REALISTIC', 'ANIME'}:
        raise ValueError('Expected a Cards v2 mesh')
    motion = read_card_motion(cards.data)
    if len(motion['rest_vertices']) != len(cards.data.vertices):
        raise ValueError('Cards mesh topology changed after the native solve')
    return RealisticCardDynamics(motion, **solver_options)


def bind_realistic_cards_blender(cards, **solver_options):
    """Open the persistent native rig on an undeformed or previously stepped mesh."""
    if cards.type != 'MESH' or cards.get('any_hair_card_style') != 'REALISTIC':
        raise ValueError('Expected a Realistic Cards v2 mesh')
    return bind_cards_blender(cards, **solver_options)


def update_realistic_cards_blender(cards, rig, rotation=None, translation=None):
    vertices = rig.step(rotation, translation)
    cards.data.vertices.foreach_set('co', np.ascontiguousarray(vertices, dtype=np.float32).ravel())
    cards.data.update()
    return vertices
