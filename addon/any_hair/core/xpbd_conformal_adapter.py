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
        self.relaxation = 1. / np.maximum(1, np.max(degree[self.indices], axis=(1, 2)))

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


class RealisticCardDynamics:
    """Fixed-substep guide XPBD and row-rigid material transport for Cards v2.

    The input head pose is a rigid transform of the original card mesh space.
    Station addresses and skinning weights are immutable for the rig lifetime.
    Flutter is absent. All dynamic state lives on the guide particles.
    """
    def __init__(self, motion, *, fps=24., substeps=6, iterations=5):
        from .gathered_throats import card_section_cages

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
        apex = ((r['vertex_count'] == 1) & final_row & (r['fraction'] == 1.) & (r['scalp_arc_u'] == 1.)) if len(r) else False
        if (not len(r) or row_ends[-1] != len(self.rest_vertices) or np.any((r['vertex_count'] < 2) & ~apex) or
                not np.array_equal(r['first_vertex'], np.r_[0, row_ends[:-1]])):
            raise ValueError('Invalid Cards v2 vertex row partition')
        guide = g[r['guide_id']]
        self.cross_group_binds = int(np.count_nonzero(r['motion_group_id'] != guide['motion_group_id']))
        if (self.cross_group_binds or np.any(r['segment'] < guide['emergence_index']) or
                np.any(r['segment'] >= guide['point_count'] - 1) or
                not np.all((r['fraction'] >= 0.) & (r['fraction'] <= 1.))):
            raise ValueError('Invalid or cross-group Cards v2 station address')
        self.seg = guide['first_point'].astype(np.intp) + r['segment']
        self.weight = r['fraction'].astype(np.float64)[:, None]
        self.vertex_row = np.repeat(np.arange(len(r)), r['vertex_count'])
        point_rows = np.repeat(np.arange(len(g)), g['point_count'])
        index = np.arange(len(points))
        first = r['first_vertex'].astype(np.intp)
        self.row_center = np.add.reduceat(self.rest_vertices, first, axis=0) / r['vertex_count'][:, None]
        self.offset = self.rest_vertices - self.row_center[self.vertex_row]
        emergence = self.starts + g['emergence_index']
        knots = points['scalp_arc_u'].astype(np.float64)
        self.inv_mass = (index > emergence[point_rows]).astype(np.float64)
        throat, cages = card_section_cages(self.rest, g, 1., np.zeros(3), motion['front_axis'])
        self.cages = {kind: _SectionDistance(self.rest, ids, fraction, (3e-8 if kind == 1 else 6e-8))
                      for kind, (ids, fraction) in cages.items()}
        # Vector XPBD attachment at the measured tie retains the exact rest
        # flare of the collar while the incoming strands stay with the scalp.
        ties = (g['group_kind'] == 1) & (throat >= 0)
        self.collar_points = self.starts[ties] + throat[ties]
        throat_prefix = np.full(len(g), -1, dtype=np.intp)
        throat_prefix[ties] = self.collar_points
        self.inv_mass[index < throat_prefix[point_rows]] = 0.
        release = np.maximum(emergence, throat_prefix)
        release_u = knots[release][point_rows]
        free_u = np.clip((knots - release_u) / np.maximum(1. - release_u, 1e-6), 0., 1.)
        self.pose_compliance = (9e-6 + 7.0e-4 * free_u**1.8)
        # Fit the low-frequency bend to solved displacements in a physical
        # guide coordinate. The affine station coordinate stays well behaved
        # even across a U-turn or near-coincident longitudinal card edges.
        self.point_rows = point_rows
        row_guide = r['guide_id'].astype(np.intp)
        mount = self.rest[release]
        axis = self.rest[self.ends - 1] - mount
        axis_length = np.linalg.norm(axis, axis=1)
        use_fallback = axis_length < .10
        axis[use_fallback] = points['tangent'][release[use_fallback]] * .10
        axis_length = np.maximum(np.linalg.norm(axis, axis=1), .10)
        axis = _unit(axis)
        # Plait lobes and tail sections share a longitudinal axis. The rest
        # per-guide depth from its own mount is still used for pinning.
        group_id = g['motion_group_id']
        structured = g['group_kind'] > 0
        self.bundles = [np.flatnonzero(group_id == key) for key in np.unique(group_id[structured])]
        for bundle in self.bundles:
            direction = axis[bundle].sum(axis=0)
            if np.linalg.norm(direction) > .2:
                axis[bundle] = _unit(direction)
        self.row_axis = axis[row_guide]
        normal = points['normal'][self.seg].astype(np.float64)
        normal -= self.row_axis * np.sum(normal * self.row_axis, axis=1, keepdims=True)
        fallback = np.eye(3)[np.abs(self.row_axis).argmin(axis=1)]
        fallback -= self.row_axis * np.sum(fallback * self.row_axis, axis=1, keepdims=True)
        self.row_normal = _unit(np.where(np.linalg.norm(normal, axis=1, keepdims=True) < 1e-5, fallback, normal))
        p_axis = axis[point_rows]
        s_coord = np.clip(np.sum((self.rest - mount[point_rows]) * p_axis, axis=1) / axis_length[point_rows], 0., 1.)
        s_coord[index <= release[point_rows]] = 0.
        # Evaluate the same guide's field at the row's actual rest location.
        # The second term is a fixed cross-section offset from the bound station.
        station_center = self._sample(self.rest)
        row_s = np.sum((station_center - mount[row_guide]) * self.row_axis, axis=1)
        axial_offset = np.sum((self.row_center - station_center) * self.row_axis, axis=1)
        # Use the true bound station near the mount. A smooth extension over
        # the local row offset prevents a wide hem from inheriting the steep
        # angular gradient of one short guide chord.
        offset_band = .025
        row_s += axial_offset - offset_band * np.tanh(axial_offset / offset_band)
        # Keep the bend smoothly extensible at the tip (avoid a derivative
        # jump for the overhanging ends of a shaped hem).
        row_s = np.maximum(0., row_s / axis_length[row_guide])
        clamped = np.minimum(row_s, 1.)
        self.row_flex = clamped[:, None]**np.array([2., 3.])
        self.row_flex += np.maximum(row_s - 1., 0.)[:, None] * np.array([2., 3.])
        self.row_derivative = clamped[:, None]**np.array([1., 2.]) * np.array([2., 3.]) / axis_length[row_guide, None]
        self.fit_basis = s_coord[:, None]**np.array([2., 3.])
        self.flex_fit = np.empty_like(self.fit_basis)
        for start, end in zip(self.starts, self.ends, strict=True):
            basis = self.fit_basis[start:end]
            self.flex_fit[start:end] = (np.linalg.solve(basis.T @ basis + .025 * np.eye(2), basis.T)).T
        self.row_guide = row_guide
        self.pose_compliance[self.collar_points] = 8e-9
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
        length = np.linalg.norm(edge, axis=1)
        self.tri_along = np.einsum('ij,ij->i', edge, opposite) / length**2
        self.tri_altitude = np.linalg.norm(self.rest_tri_n, axis=1) / length
        self.tri_guide = self.row_guide[self.vertex_row[self.tris[:, 0]]]
        self.edge_guide = self.row_guide[self.vertex_row[self.edge_pairs[:, 0]]]
        self.layer_pairs = self._layer_pairs()
        self.reset()

    def _sample(self, values):
        return (1. - self.weight) * values[self.seg] + self.weight * values[self.seg + 1]

    def _layer_pairs(self):
        pairs = []
        r = self.rows
        for guide_id in np.unique(r['guide_id']):
            members = np.flatnonzero(r['guide_id'] == guide_id)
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
        x = x0 + h * (self.velocity * np.exp(-11. * h) + h * self.gravity)
        x[fixed] = target[fixed]
        pose_lam = np.zeros_like(x)
        alpha = self.pose_compliance[:, None] / h**2
        w = self.inv_mass
        for _, _, _, _, lam in self.constraints:
            lam.fill(0.)
        for cage in self.cages.values():
            cage.lam.fill(0.)
        for _ in range(self.iterations):
            dl = -(x - target + alpha * pose_lam) / (w[:, None] + alpha)
            pose_lam += dl
            x += w[:, None] * dl
            for a, b, rest, compliance, lam in self.constraints:
                delta = x[b] - x[a]
                length = np.linalg.norm(delta, axis=1)
                alpha_distance = compliance / h**2
                dl = -(length - rest + alpha_distance * lam) / (w[a] + w[b] + alpha_distance)
                lam += dl
                change = delta * (dl / np.maximum(length, 1e-12))[:, None]
                x[a] -= w[a, None] * change
                x[b] += w[b, None] * change
            for cage in self.cages.values():
                for _ in range(3):
                    cage.solve(x, w, h)
            self._collide(x, rotation, translation)
        self.velocity = (x - x0) / h
        self.x = x
        local = (x - translation) @ rotation
        self._transport_material(local - self.rest)

    def _transport_material(self, displacement):
        coefficients = np.add.reduceat(self.flex_fit[:, :, None] * displacement[:, None, :], self.starts, axis=0)
        for bundle in self.bundles:
            coefficients[bundle] = .26 * coefficients[bundle] + .74 * np.median(coefficients[bundle], axis=0)
        coeff = coefficients[self.row_guide]
        center_delta = np.einsum('ij,ijk->ik', self.row_flex, coeff)
        row_gradient = np.einsum('ij,ijk->ik', self.row_derivative, coeff)
        # The first variation of row-rigid skinning estimates the deformation
        # gradient. Limit it in the rest triangle's tangent plane so even a
        # thin hem or an acute crease has a bounded local strain. Each guide
        # gets one smooth scale shared by all of its cards and layers.
        spin = np.cross(self.row_axis, row_gradient)
        d = center_delta[self.vertex_row] + np.cross(spin[self.vertex_row], self.offset)
        edges = d[self.edge_pairs]
        edge_gradient = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1) / self.edge_length
        triangles = d[self.tris]
        transverse = triangles[:, 2] - triangles[:, 0] - self.tri_along[:, None] * (triangles[:, 1] - triangles[:, 0])
        transverse_gradient = np.linalg.norm(transverse, axis=1) / self.tri_altitude
        max_gradient = np.zeros(len(self.guides))
        np.maximum.at(max_gradient, self.row_guide, np.linalg.norm(row_gradient, axis=1))
        np.maximum.at(max_gradient, self.edge_guide, edge_gradient)
        np.maximum.at(max_gradient, self.tri_guide, transverse_gradient)
        scale = (1. / np.hypot(1., max_gradient / .18))[self.row_guide, None]
        self.skin_centers = self.row_center + scale * center_delta
        tangent = _unit(self.row_axis + scale * row_gradient)
        updated = _temporal_swing(self.row_axis, tangent, self.row_normal, self.material)
        self.frame_flips += int(np.count_nonzero(np.abs(np.sum(updated * self.material, axis=1)) < .12))
        self.material = updated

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
        self.rotation, self.translation = rotation, target
        return self.vertices()

    def vertices(self):
        q = self.material[self.vertex_row]
        center = self.skin_centers[self.vertex_row]
        local = _rotate_quaternion(q, self.offset)
        return ((center + local) @ self.rotation.T + self.translation) * self.radius + self.center

    def metrics(self, vertices):
        x = (vertices - self.center) / self.radius
        delta = np.diff(x[self.edge_pairs], axis=1)[:, 0]
        strain = np.abs(np.linalg.norm(delta, axis=1) / self.edge_length - 1.)
        tri = x[self.tris]
        face = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        q = self.material[self.vertex_row[self.tris]]
        q = np.where(np.sum(q * q[:, :1], axis=2, keepdims=True) < 0., -q, q)
        expected = _rotate_quaternion(_unit(q.sum(axis=1)), self.rest_tri_n) @ self.rotation.T
        inverted = np.count_nonzero(np.sum(face * expected, axis=1) <= 0.)
        a, b = self.layer_pairs.T
        if len(a):
            first = self.rows['first_vertex'].astype(np.intp)
            count = self.rows['vertex_count']
            centers = np.add.reduceat(x, first, axis=0) / count[:, None]
            rest_centers = np.add.reduceat(self.rest_vertices, first, axis=0) / count[:, None]
            separation = np.max(np.abs(np.linalg.norm(centers[a] - centers[b], axis=1) -
                                       np.linalg.norm(rest_centers[a] - rest_centers[b], axis=1)))
        else:
            separation = 0.
        braid = self.cages[2]
        collar_target = self.rest[self.collar_points] @ self.rotation.T + self.translation
        return dict(unbound_verts=len(x) - len(self.vertex_row), cross_group_binds=self.cross_group_binds,
                    frame_flips=self.frame_flips, inverted_tris=int(inverted), max_edge_strain=float(strain.max()),
                    layer_separation=float(separation * self.radius),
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
