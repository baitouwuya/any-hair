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

from .types import GROOM_MODE_KEY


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
    if facial or side_braids:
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
    """Configure generic gpu_xpbd_world (Schema 11+) Hair Dynamics on a generated groom.

    Communicates exclusively via producer-agnostic contracts (`xpbd_bind_u`, `lock_id`,
    `guide_curves_object`, and `hair_guide_spine_smoothing`).
    """
    if groom_obj is None or getattr(groom_obj, 'type', None) != 'CURVES':
        raise ValueError('Expected a Blender CURVES groom object')
    if not hasattr(groom_obj, 'gpuxpbd'):
        raise RuntimeError('gpu_xpbd_world extension is not registered in Blender')

    import importlib
    import bpy

    addons = list(bpy.context.preferences.addons.keys())
    package = None
    for pkg_id in ('gpu_xpbd_world', 'gpu_xpbd_cloth'):
        registered = [name for name in addons if name.rsplit('.', 1)[-1] == pkg_id]
        if registered:
            package = importlib.import_module(registered[0])
            break
    if package is None:
        for pkg_id in ('gpu_xpbd_world', 'gpu_xpbd_cloth'):
            try:
                package = importlib.import_module(pkg_id)
                break
            except ModuleNotFoundError as exc:
                if exc.name != pkg_id:
                    raise
    if package is None:
        raise RuntimeError('gpu_xpbd_world extension is not registered in Blender')
    bake_abi = getattr(package, 'HAIR_GUIDE_BAKE_ABI', 0)
    if bake_abi < 2:
        raise RuntimeError('Install the GPU XPBD World companion for native guide-proxy baking')
    facial = groom_obj.get(GROOM_MODE_KEY) == 'FACIAL'
    sculpted = not facial and 'scalp_gather_end' in groom_obj.data.attributes
    if sculpted and bake_abi < 4:
        raise RuntimeError('Install the GPU XPBD World companion with sculpted structure support')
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
    if facial or side_braids:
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
            raise RuntimeError('Install the GPU XPBD World companion with gathered-tail support')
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
    if not facial:
        _configure_motion_fields(groom_obj, motion_guide, side_braids)
        _author_sculpted_structures(groom_obj, motion_guide)
        from .groom_setup import ensure_matte_scalp
        ensure_matte_scalp(groom_obj)
    else:
        root_pin_points = min(guide_points - 1, max(root_pin_points, 3))
        spine_smoothing = 0.
        shape_retention = max(shape_retention, .97)
        linear_damping = max(linear_damping, .65)
        constraint_damping = max(constraint_damping, .75)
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
    cfg.hair_root_stiffness = .99 if facial else .85
    cfg.hair_shape_retention = float(shape_retention)
    cfg.hair_tip_taper = .85 if facial else .58
    cfg.enable_self_collision = bool(self_collision)
    cfg.damping = float(linear_damping)
    cfg.constraint_damping = float(constraint_damping)
    cfg.hair_deform_on_surface = surface_deform
    cfg.guide_curves_object = guides_obj
    if collider_collection is not None:
        cfg.collider_collection = collider_collection
        stage.set_value('Effectors Collection', collider_collection)

    facial_sockets = (('Gravity', False),) if facial else ()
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
    ) + facial_sockets:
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
