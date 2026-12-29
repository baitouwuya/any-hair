"""Rest-arc binding for the native macro guides. Arrays use one common rest/pose space.

Build once from the split Blender objects before GN Finish. On each XPBD update
supply posed polylines by guide_curve_index (legacy pairs use lock_id).
For resampled solver particles also supply their original normalized rest
stations. A root normal can carry twist from the scalp or rig. With positions
alone, the root uses minimum swing.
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
        """Bind render rows. The legacy lock_id argument carries the same keys as guides."""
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
        # A facial macro parent groups guides, not an attachment. Either
        # station domain can mark a pinned row; never mix sentinels and real
        # point stations on the same curve. ABI 101 emits -1 in both domains.
        starts = offsets[:-1]
        point_pinned = stations[starts] == -1
        attached = (roots != -1) & ~point_pinned
        if (np.any(parents < -1) or np.any(ids < 0) or np.any(parents[attached] != ids[attached]) or
                np.any((parents == -1) & ((roots != -1) | ~point_pinned)) or
                np.any((roots != -1) & ((roots < 0) | (roots > 1)))):
            raise ValueError('Invalid parent lock or root station')
        counts = np.diff(offsets)
        same_curve = np.ones(len(points) - 1, dtype=bool)
        same_curve[offsets[1:-1]-1] = False
        if (np.any((stations == -1) != np.repeat(point_pinned, counts)) or
                np.any((stations != -1) & ((stations < 0) | (stations > 1))) or
                np.any(np.diff(stations)[same_curve] < 0) or
                not np.allclose(roots[attached], stations[starts[attached]], atol=1e-6, rtol=0)):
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


def _guide_key(data):
    return 'guide_curve_index' if 'guide_curve_index' in data.attributes else 'lock_id'


def _binding_key(render, guide):
    """A head lock can contain multiple guides. Never reinterpret a row as a lock."""
    key = _guide_key(guide.data)
    if key != _guide_key(render.data):
        raise ValueError('Render and guide Curves must both provide guide_curve_index or both use legacy lock_id')
    modes = [obj.get(GROOM_MODE_KEY) if hasattr(obj, 'get') else None for obj in (render, guide)]
    if 'FACIAL' in modes:
        if any(mode != 'FACIAL' for mode in modes):
            raise ValueError('Cannot pair facial and head-hair Curves')
        # Facial lock_id is the individual guide. parent_lock_id groups macro
        # centers and must never be substituted for the donor.
        for obj in (render, guide):
            if key != 'lock_id' and not np.array_equal(_column(obj.data, key, 'CURVE', np.int32),
                                                       _column(obj.data, 'lock_id', 'CURVE', np.int32)):
                raise ValueError('Facial lock_id must equal guide_curve_index')
    return key


def macro_guides(data):
    """Extract authored guide rows, including multiple rows per head motion lock."""
    xyz, off = _geometry(data)
    ids = _column(data, _guide_key(data), 'CURVE', np.int32)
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
    guide_key = _binding_key(render_obj, guides_obj)
    transform = np.asarray(render_obj.matrix_world.inverted() @ guides_obj.matrix_world)
    guides = {k: p @ transform[:3,:3].T + transform[:3,3] for k,p in macro_guides(guides_obj.data).items()}
    data = render_obj.data
    points, offsets = _geometry(data)
    core = None
    guide_core = None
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
ATTR_LENGTH_TIER = 'xpbd_length_tier'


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

    # Match length tiers within a domain and plait independently of motion locks.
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
    has_motion = [ATTR_MOTION_LOCK in obj.data.attributes for obj in objects]
    if any(has_motion) and not all(has_motion):
        raise ValueError('Incomplete xpbd_motion_lock fields on the render and guide grooms')
    lock_name = ATTR_MOTION_LOCK if all(has_motion) else 'lock_id'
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
    for (data, p_obj, _, _, locks, _), domain, mounts in zip(records, domains, mounts_list, strict=True):
        if len(records) == 2:
            _attribute(data, ATTR_MOTION_LOCK, 'CURVE', 'INT', locks)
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
        target_tiers, donor_tiers = _stratify_locks_by_length(
            records[0][1],
            records[1][1],
            final_stations[0],
            final_stations[1],
            domains[0],
            domains[1],
            records[0][5],
            records[1][5],
            mounts_list[0],
            mounts_list[1],
            radius,
        )
        _attribute(records[0][0], ATTR_LENGTH_TIER, 'CURVE', 'INT', target_tiers)
        _attribute(records[1][0], ATTR_LENGTH_TIER, 'CURVE', 'INT', donor_tiers)


def _freeze_legacy_finish(groom):
    """Snapshot the old Finish mask before attachment changes its dynamics inputs."""
    from .native_bridge import ATTR_FINISH_STRUCTURE, _attribute

    legacy = {'xpbd_tie_group', 'xpbd_structure_id', ATTR_COHERENT_GROUP}
    for mod in groom.modifiers:
        tree = getattr(mod, 'node_group', None)
        if tree is None or not tree.get('any_hair_owned') or not tree.name.startswith('AnyHair | Finish'):
            continue
        nodes = [node for node in tree.nodes if node.bl_idname == 'GeometryNodeInputNamedAttribute'
                 and not node.inputs['Name'].is_linked and node.inputs['Name'].default_value in legacy]
        if not nodes:
            continue
        if ATTR_FINISH_STRUCTURE not in groom.data.attributes:
            mask = np.zeros(len(groom.data.curves), dtype=np.int32)
            for node in nodes:
                name = node.inputs['Name'].default_value
                if name in groom.data.attributes:
                    np.maximum(mask, _column(groom.data, name, 'CURVE', np.int32), out=mask)
            _attribute(groom.data, ATTR_FINISH_STRUCTURE, 'CURVE', 'INT', mask)
        if tree.users > 1:
            tree = tree.copy()
            mod.node_group = tree
            nodes = [tree.nodes[node.name] for node in nodes]
        for node in nodes:
            node.inputs['Name'].default_value = ATTR_FINISH_STRUCTURE
            node.label = ATTR_FINISH_STRUCTURE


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

    motion_guide = groom_obj.get('any_hair_guide_object') if use_external_guides or not facial else None
    guides_obj = motion_guide if use_external_guides else None
    if use_external_guides and guides_obj is None:
        raise ValueError('This groom has no authored guide object')
    if motion_guide is not None:
        _binding_key(groom_obj, motion_guide)
    if not facial:
        _freeze_legacy_finish(groom_obj)
    if facial or side_braids:
        for ob in (groom_obj, motion_guide):
            if ob is None:
                continue
            for aname in ('xpbd_tie_group', 'xpbd_tie_index', 'xpbd_tail_u'):
                if aname in ob.data.attributes:
                    ob.data.attributes.remove(ob.data.attributes[aname])
    else:
        author_gathered_throats(groom_obj, motion_guide)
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


def _rotate_quaternion(q, v):
    axis = q[..., 1:]
    cross = 2. * np.cross(axis, v)
    return v + q[..., :1] * cross + np.cross(axis, cross)


def _compose_quaternion(a, b):
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return np.concatenate((aw * bw - np.sum(av * bv, axis=-1, keepdims=True),
                           aw * bv + bw * av + np.cross(av, bv)), axis=-1)


def _smoothstep(t):
    t = np.clip(t, 0., 1.)
    return t**3 * (10. + t * (-15. + 6. * t))


def _soft_bound(vector, limit):
    return vector * (limit / np.sqrt(limit**2 + np.sum(vector**2, axis=-1, keepdims=True)))


def _pose_segment(start, end, start_velocity, end_velocity, t):
    # Quintic Hermite with zero second derivative at each knot. In the
    # quaternion lift, normalization preserves matching endpoint derivatives.
    h = _smoothstep(t)
    return ((1. - h) * start + h * end + t * (1. - t)**3 * (1. + 3. * t) * start_velocity
            + t**3 * (1. - t) * (3. * t - 4.) * end_velocity)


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
        self.scatter = self.indices[self.active]
        self.link = np.nonzero(self.active)[0]

    def delta(self, x):
        return np.einsum('ijk,ijkl->il', self.coeff, np.take(x, self.indices, axis=0))

    def solve(self, x, inv_mass, h, iterations):
        """Relax a section until its residual fits the interpolated cage."""
        weights = inv_mass[self.indices]
        alpha = self.compliance / h**2
        denominator = np.sum(weights * self.coeff**2, axis=(1, 2)) + alpha
        scale = -self.relaxation / denominator
        mobility = (weights * self.coeff)[self.active]
        for _ in range(iterations):
            direction = self.delta(x)
            distance = np.sqrt(np.einsum('ij,ij->i', direction, direction))
            error = distance - self.rest
            dl = (error + alpha * self.lam) * scale
            self.lam += dl
            impulse = direction * (dl / np.maximum(distance, 1e-12))[:, None]
            # Gather only nonzero interpolation weights. Scatter by particle
            # with one segmented sum per axis, including shared lobe joints.
            for dst, src in zip(x.T, impulse.T, strict=True):
                dst += np.bincount(self.scatter, mobility * src[self.link], minlength=len(x))
            # Work in skull radii. Keep headroom for the subsequent collision
            # step, but do not spend 24 sweeps on an already settled section.
            if np.max(np.abs(error)) < .020:
                break


class _CardBundleChain:
    """XPBD backbone shared by the cards of one gathered bundle."""

    def __init__(self, root, tip, *, hinged=False):
        self.rest = np.linspace(root, tip, 7)
        self.pinned = 1 if hinged else 2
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
        x[:self.pinned] = target[:self.pinned]
        lagrange = np.zeros(len(self.constraints))
        for _ in range(5):
            for k, (i, j, rest, compliance) in enumerate(self.constraints):
                a, b = int(i >= self.pinned), int(j >= self.pinned)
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


def _shortest_arc_q(a, b):
    dot = np.sum(a * b, axis=-1, keepdims=True)
    c = np.cross(a, b)
    return _unit(np.concatenate((1. + np.clip(dot, -.999999, 1.), c), axis=-1))


def _clamp_cone(d, axis, cos_lim):
    cos_a = np.sum(d * axis, axis=-1, keepdims=True)
    bad = cos_a < cos_lim
    if not np.any(bad):
        return d
    perp = d - cos_a * axis
    pn = np.linalg.norm(perp, axis=-1, keepdims=True)
    sin_m = np.sqrt(np.maximum(0., 1. - cos_lim * cos_lim))
    clamped = cos_lim * axis + sin_m * (perp / np.maximum(pn, 1e-12))
    clamped = np.where(pn > 1e-9, clamped, axis)
    return np.where(bad, clamped, d)


class _DiscreteLockSpringBone:
    """Vectorized 6-joint VRM 1.0 SpringBone solver for discrete kind==0 hair locks.

    Gives bangs, cheek-locks, layered anime locks, and ahoge lively per-lock 3D
    rotational inertia, outward flare, vertical bounce, and head-ellipsoid collision
    with exact Follow-The-Leader bone-length projection and parallel-transported skinning.
    """

    N_JOINTS = 6

    def __init__(self, rig, *, stiffness=.21, inertia=.085, rel_damping=.90, max_bend_rad=.18, cohesion=.45):
        self.rig = rig
        self.stiffness = float(stiffness)
        self.inertia = float(inertia)
        self.rel_damping = float(rel_damping)
        self.cohesion = float(cohesion)
        self.cos_max_bend = float(np.cos(float(max_bend_rad)))
        g, r = rig.guides, rig.rows
        self.k0_guides = np.flatnonzero(g['group_kind'] == 0)
        self.k0_rows = np.flatnonzero(g['group_kind'][r['guide_id']] == 0)
        n = len(self.k0_guides)
        J = self.N_JOINTS
        g2idx = np.full(len(g), -1, dtype=np.intp)
        g2idx[self.k0_guides] = np.arange(n)

        self.rest_j = np.zeros((n, J, 3), dtype=np.float64)
        self.pin_mask = np.zeros((n, J), dtype=bool)
        self.is_ahoge = np.zeros(n, dtype=bool)
        self.head_floor_j = np.ones((n, J), dtype=np.float64)
        pt_u = np.zeros(len(rig.rest), dtype=np.float64)
        for i, gi in enumerate(self.k0_guides):
            s0, s1 = int(rig.starts[gi]), int(rig.ends[gi])
            pts = rig.rest[s0:s1]
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            arc = np.r_[0., np.cumsum(seg)]
            total = max(float(arc[-1]), 1e-6)
            u_src = arc / total
            pt_u[s0:s1] = u_src
            u_dst = np.linspace(0., 1., J)
            for c in range(3):
                self.rest_j[i, :, c] = np.interp(u_dst, u_src, pts[:, c])
            self.head_floor_j[i] = np.interp(u_dst, u_src, rig.head_floor[s0:s1])
            ahoge = bool(pts[-1, 2] > pts[0, 2] + .10 and pts[-1, 2] > 1.05)
            self.is_ahoge[i] = ahoge
            self.pin_mask[i, 0] = True
        # Smooth height-continuous dome mobility mask (0 on upper skull cap z >= 0.75 ->
        # 1 below temples z <= 0.05; ahoge always free on joints 1..J-1). Eliminates binary
        # pin cliffs that could part adjacent locks into a visible dark slit during turns.
        self.dome_free = _smoothstep(np.clip((.75 - self.rest_j[:, :, 2]) / .70, 0., 1.))
        self.dome_free[self.is_ahoge, :] = 1.
        self.dome_free[:, 0] = 0.

        seg_j = self.rest_j[:, 1:, :] - self.rest_j[:, :-1, :]
        self.lens = np.linalg.norm(seg_j, axis=-1)
        self.dirs_local = seg_j / np.maximum(self.lens[:, :, None], 1e-12)
        u_bone = np.linspace(.10, .90, J - 1)[None, :]
        # Soft, smooth low-frequency stiffness profile (paired with strong head-relative
        # critical damping): hair glides fluidly into turns and settles softly with zero twang.
        scale = np.where(self.is_ahoge[:, None], 1.10, 1.)
        self.k_bone = self.stiffness * scale * (.55 + .80 * (1. - u_bone) ** 1.4)
        # Compare corresponding arc stations, including the roots and tips.
        # Two crossing locks can have nearby midpoints but diverge at a part.
        stations = self.rest_j[:, [0, J // 2, J - 1], :]
        distances = np.linalg.norm(stations[:, None] - stations[None, :], axis=-1)
        sigma = np.array([.46, .65, .80])
        W = np.exp(-.5 * np.mean((distances / sigma) ** 2, axis=-1))
        agreement = np.einsum('ikc,jkc->ijk', self.dirs_local, self.dirs_local)
        W *= _smoothstep(np.clip((agreement.mean(axis=-1) - .30) / .55, 0., 1.))
        W *= _smoothstep(np.clip((agreement[:, :, 0] - .10) / .65, 0., 1.))
        W *= self.is_ahoge[:, None] == self.is_ahoge[None, :]
        self.cohesion_W = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)

        gids = r['guide_id'][self.k0_rows]
        self.row_cidx = g2idx[gids]
        # The native station address is common to every rendered layer. Use
        # its arc interpolation instead of projecting offset layer centers
        # independently onto a curved guide (which can jump across a bend).
        segment = rig.starts[gids] + r['segment'][self.k0_rows].astype(np.intp)
        fraction = r['fraction'][self.k0_rows].astype(np.float64)
        u_row = np.clip((1. - fraction) * pt_u[segment] + fraction * pt_u[segment + 1], 0., 1.)
        s = u_row * (J - 1)
        self.row_j0 = np.clip(np.floor(s).astype(np.intp), 0, J - 2)
        self.row_t = (s - self.row_j0)[:, None]
        p_spline_rest = self._eval_spline(self.rest_j)
        self.row_off = rig.row_center[self.k0_rows] - p_spline_rest
        self.row_anch = rig.anchored_rows[self.k0_rows]
        self.row_blend = rig.row_release_blend[self.k0_rows][:, None]
        self.rest_centers = rig.row_center[self.k0_rows].copy()
        # Any joint at or upstream of an anchored card row on its guide stays pinned
        # so cards starting mid-guide never experience a root-to-first-row tear.
        u_joints = np.linspace(0., 1., J)
        anch_u = np.zeros(n, dtype=np.float64)
        np.maximum.at(anch_u, self.row_cidx[self.row_anch], u_row[self.row_anch])
        self.pin_mask |= u_joints[None, :] <= (anch_u[:, None] + 1e-4)
        # Geometric curvature-radius cone limit per bone: account for BOTH card half-width
        # and spline center offset so even short curved/layered cards never invert triangles.
        eff_rad = np.zeros(n, dtype=np.float64)
        row_rad = (.5 * r['rest_width'][self.k0_rows].astype(np.float64) / rig.radius
                   + np.linalg.norm(self.row_off, axis=1))
        np.maximum.at(eff_rad, self.row_cidx, row_rad)
        # Also detect tight rest-spline curvature or short-span locks where inner edges pinch.
        min_len = np.minimum(self.lens, np.roll(self.lens, 1, axis=1))
        max_bend = np.minimum(float(max_bend_rad), .22 * min_len / np.maximum(eff_rad[:, None], 1e-4))
        # Short stubby locks (total length < 1.0R) stay gentle so their wide bases never fold.
        total_len = self.lens.sum(axis=1, keepdims=True)
        max_bend *= np.clip((total_len - .45) / .55, .15, 1.)
        max_bend = np.clip(max_bend, .008, float(max_bend_rad))
        self.cos_max_bend = np.cos(max_bend)
        # Also build one unbreakable 6-joint center-rope SpringBone per discrete braid bundle
        # (kind == 2) so all stacked plait lobes & hair-ties bend and rotate together as one
        # cohesive braided rope with zero inter-lobe shearing ("散架").
        self.braid_ropes = []
        for members, brows in zip(rig.bundles, rig.bundle_rows, strict=True):
            if g['group_kind'][members[0]] != 2 or len(brows) < 6:
                continue
            rc = rig.row_center[brows]
            z = rc[:, 2]
            z_top = float(np.quantile(z, .97))
            z_bot = float(z.min())
            if z_top - z_bot < .5:
                continue
            z_knots = np.linspace(z_top, z_bot, J)
            band = max(.25, .65 * (z_top - z_bot) / (J - 1))
            j_rest = np.empty((J, 3), dtype=np.float64)
            for k, zk in enumerate(z_knots):
                near = np.abs(z - zk) <= band
                if np.count_nonzero(near) < 3:
                    idx_near = np.argsort(np.abs(z - zk))[:max(3, min(12, len(brows)))]
                    j_rest[k] = np.median(rc[idx_near], axis=0)
                else:
                    j_rest[k] = np.median(rc[near], axis=0)
                j_rest[k, 2] = zk
            # Smooth XY centerline gently so the rest rope is clean & kink-free
            for _ in range(2):
                j_rest[1:-1, :2] = .25 * j_rest[:-2, :2] + .50 * j_rest[1:-1, :2] + .25 * j_rest[2:, :2]
            seg_b = j_rest[1:] - j_rest[:-1]
            len_b = np.linalg.norm(seg_b, axis=1)
            dir_b = seg_b / np.maximum(len_b[:, None], 1e-12)
            cum_b = np.r_[0., np.cumsum(len_b)]
            tot_b = max(float(cum_b[-1]), 1e-6)
            # Project every braid row center onto the 6-joint rest rope
            diff_b = rc[:, None, :] - j_rest[:-1][None, :, :]
            ab2 = np.sum(seg_b * seg_b, axis=1)
            t_seg = np.clip(np.sum(diff_b * seg_b[None, :, :], axis=2) / np.maximum(ab2[None, :], 1e-12), 0., 1.)
            proj = j_rest[:-1][None, :, :] + t_seg[:, :, None] * seg_b[None, :, :]
            best = np.argmin(np.sum((rc[:, None, :] - proj) ** 2, axis=2), axis=1)
            ri = np.arange(len(rc))
            u_b = np.clip((cum_b[best] + t_seg[ri, best] * len_b[best]) / tot_b, 0., 1.)
            s_b = u_b * (J - 1)
            j0_b = np.clip(np.floor(s_b).astype(np.intp), 0, J - 2)
            t_b = (s_b - j0_b)[:, None]
            p_rest_b = self._eval_single_spline(j_rest, j0_b, t_b)
            off_b = rc - p_rest_b
            blend_b = _smoothstep(np.clip(u_b / .14, 0., 1.))[:, None]
            blend_b[rig.anchored_rows[brows]] = 0.
            self.braid_ropes.append(dict(
                rows=brows, rest_j=j_rest, lens=len_b, dirs=dir_b,
                j0=j0_b, t=t_b, off=off_b, blend=blend_b, rest_centers=rc.copy(),
                cur=j_rest.copy(), prev=j_rest.copy(), prev_target=j_rest.copy(),
                # Soft natural pendulum feel for heavy hanging braids (zero ringing!)
                k_bone=.095 * (.50 + .85 * (1. - np.linspace(.10, .90, J - 1)) ** 1.4),
                cos_lim=float(np.cos(.22)),
            ))
        self.reset()

    @staticmethod
    def _eval_single_spline(joints, j0, t):
        m = np.empty_like(joints)
        m[0] = joints[1] - joints[0]
        m[-1] = joints[-1] - joints[-2]
        m[1:-1] = .5 * (joints[2:] - joints[:-2])
        p0, p1 = joints[j0], joints[j0 + 1]
        m0, m1 = m[j0], m[j0 + 1]
        t2 = t * t
        t3 = t2 * t
        return ((2. * t3 - 3. * t2 + 1.) * p0 + (t3 - 2. * t2 + t) * m0
                + (-2. * t3 + 3. * t2) * p1 + (t3 - t2) * m1)

    def _eval_spline(self, joints):
        m = np.empty_like(joints)
        m[:, 0] = joints[:, 1] - joints[:, 0]
        m[:, -1] = joints[:, -1] - joints[:, -2]
        m[:, 1:-1] = .5 * (joints[:, 2:] - joints[:, :-2])
        ci, j0, t = self.row_cidx, self.row_j0, self.row_t
        p0, p1 = joints[ci, j0], joints[ci, j0 + 1]
        m0, m1 = m[ci, j0], m[ci, j0 + 1]
        t2 = t * t
        t3 = t2 * t
        return ((2. * t3 - 3. * t2 + 1.) * p0 + (t3 - 2. * t2 + t) * m0
                + (-2. * t3 + 3. * t2) * p1 + (t3 - t2) * m1)

    def reset(self):
        self.cur = self.rest_j.copy()
        self.prev = self.rest_j.copy()
        self.prev_target = self.rest_j.copy()
        for rope in self.braid_ropes:
            rope['cur'] = rope['rest_j'].copy()
            rope['prev'] = rope['rest_j'].copy()
            rope['prev_target'] = rope['rest_j'].copy()

    def substep(self, rotation, translation, q_head, substeps):
        rig = self.rig
        n, J = len(self.k0_guides), self.N_JOINTS
        target = self.rest_j @ rotation.T + translation
        head_step = target - self.prev_target
        self.prev_target = target.copy()
        # Split world-space inertia from critically-damped head-relative damping:
        # kills 100% of metal-spring ringing/jitter while letting hair glide and sway smoothly!
        rel_keep = (1. - self.rel_damping) ** (1. / substeps)
        stiff_step = 1. - (1. - np.clip(self.k_bone, 0., .95)) ** (1. / substeps)
        hr = rig.head_radii

        cur = self.cur
        v_rel = (cur - self.prev) - head_step
        v_rel *= rel_keep
        if self.cohesion > 0. and n > 1:
            coh_step = 1. - (1. - self.cohesion) ** (1. / substeps)
            v_mean = np.einsum('ij,jkc->ikc', self.cohesion_W, v_rel)
            v_rel = (1. - coh_step) * v_rel + coh_step * v_mean
        vel = head_step * (1. - self.inertia * self.dome_free[:, :, None]) + v_rel * self.dome_free[:, :, None]
        self.prev = cur.copy()
        nxt = cur.copy()
        nxt[:, 0] = target[:, 0]
        q_parent = np.broadcast_to(q_head, (n, 4)).copy()
        for j in range(1, J):
            pinned = self.pin_mask[:, j]
            f_j = self.dome_free[:, j:j + 1]
            desired_dir = _rotate_quaternion(q_parent, self.dirs_local[:, j - 1])
            desired_pos = nxt[:, j - 1] + desired_dir * self.lens[:, j - 1:j]
            stiff_j = 1. - (1. - stiff_step[:, j - 1:j]) * f_j
            cand = cur[:, j] + vel[:, j] + stiff_j * (desired_pos - cur[:, j])
            d = cand - nxt[:, j - 1]
            dn = np.linalg.norm(d, axis=-1, keepdims=True)
            d_dir = np.where(dn > 1e-12, d / np.maximum(dn, 1e-12), desired_dir)
            cos_lim = self.cos_max_bend[:, j - 1:j]
            d_dir = _clamp_cone(d_dir, desired_dir, cos_lim)
            pos = nxt[:, j - 1] + d_dir * self.lens[:, j - 1:j]
            loc = (pos - translation) @ rotation
            dh = np.sqrt(np.sum((loc / hr) ** 2, axis=-1, keepdims=True) + 1e-12)
            floor = self.head_floor_j[:, j:j + 1] - .004
            hit = dh < floor
            if np.any(hit):
                loc = np.where(hit, loc * (floor / dh), loc)
                pos_c = loc @ rotation.T + translation
                d2 = pos_c - nxt[:, j - 1]
                dn2 = np.linalg.norm(d2, axis=-1, keepdims=True)
                d_dir = np.where(hit & (dn2 > 1e-12), d2 / np.maximum(dn2, 1e-12), d_dir)
                d_dir = _clamp_cone(d_dir, desired_dir, cos_lim)
                pos = nxt[:, j - 1] + d_dir * self.lens[:, j - 1:j]
            nxt[:, j] = np.where(pinned[:, None], target[:, j], pos)
            actual_dir = _unit(nxt[:, j] - nxt[:, j - 1])
            dq = _shortest_arc_q(desired_dir, actual_dir)
            q_parent = np.where(pinned[:, None], q_head, _unit(_compose_quaternion(dq, q_parent)))
        self.cur = nxt
        # Step each discrete braid center-rope as one cohesive 6-joint VRM SpringBone!
        b_rel_keep = (1. - .82) ** (1. / substeps)
        b_inertia = .24
        for rope in self.braid_ropes:
            j_rest = rope['rest_j']
            tgt = j_rest @ rotation.T + translation
            h_step = tgt - rope['prev_target']
            rope['prev_target'] = tgt.copy()
            c_b = rope['cur']
            v_b = h_step * (1. - b_inertia) + ((c_b - rope['prev']) - h_step) * b_rel_keep
            rope['prev'] = c_b.copy()
            nx = c_b.copy()
            nx[0] = tgt[0]
            stiff_b = 1. - (1. - np.clip(rope['k_bone'], 0., .95)) ** (1. / substeps)
            qp = q_head.copy()
            for j in range(1, J):
                ddir = _rotate_quaternion(qp, rope['dirs'][j - 1])
                dpos = nx[j - 1] + ddir * rope['lens'][j - 1]
                cand = c_b[j] + v_b[j] + stiff_b[j - 1] * (dpos - c_b[j])
                dv = cand - nx[j - 1]
                dn = float(np.linalg.norm(dv))
                ud = dv / dn if dn > 1e-12 else ddir
                ud = _clamp_cone(ud[None, :], ddir[None, :], rope['cos_lim'])[0]
                pos = nx[j - 1] + ud * rope['lens'][j - 1]
                # Keep braid rope outside head ellipsoid
                loc = (pos - translation) @ rotation
                dh = float(np.sqrt(np.sum((loc / hr) ** 2) + 1e-12))
                if dh < 1.02:
                    loc = loc * (1.02 / dh)
                    pos_c = loc @ rotation.T + translation
                    dv2 = pos_c - nx[j - 1]
                    dn2 = float(np.linalg.norm(dv2))
                    if dn2 > 1e-12:
                        ud = _clamp_cone((dv2 / dn2)[None, :], ddir[None, :], rope['cos_lim'])[0]
                        pos = nx[j - 1] + ud * rope['lens'][j - 1]
                nx[j] = pos
                act = _unit(nx[j] - nx[j - 1])
                qp = _unit(_compose_quaternion(_shortest_arc_q(ddir, act), qp))
            rope['cur'] = nx

    def apply_skin(self, rotation, translation):
        rig = self.rig
        n, J = len(self.k0_guides), self.N_JOINTS
        local_j = (self.cur - translation) @ rotation
        q_j = np.zeros((n, J, 4), dtype=np.float64)
        q_j[:, 0, 0] = 1.
        cur_dirs = _unit(local_j[:, 1:, :] - local_j[:, :-1, :])
        q_acc = np.zeros((n, 4), dtype=np.float64)
        q_acc[:, 0] = 1.
        for j in range(1, J):
            t_rot = _rotate_quaternion(q_acc, self.dirs_local[:, j - 1])
            dq = _shortest_arc_q(t_rot, cur_dirs[:, j - 1])
            q_acc = _unit(_compose_quaternion(dq, q_acc))
            q_j[:, j] = q_acc

        p_spline = self._eval_spline(local_j)
        ci, j0, t = self.row_cidx, self.row_j0, self.row_t
        qa, qb = q_j[ci, j0], q_j[ci, j0 + 1]
        qb = np.where(np.sum(qa * qb, axis=-1, keepdims=True) < 0., -qb, qb)
        q_row = _unit((1. - t) * qa + t * qb)
        # Smooth root-to-free blend so anchored row 0 -> row 1 never creates a strain jump.
        q_id = np.array([1., 0., 0., 0.])
        q_row = np.where(q_row[:, :1] < 0., -q_row, q_row)
        # Apply release once to the full rigid transform. Double blending the
        # lateral offset causes secondary layers to shear at the release band.
        centers = p_spline + _rotate_quaternion(q_row, self.row_off)
        centers = (1. - self.row_blend) * self.rest_centers + self.row_blend * centers
        q_row = _unit((1. - self.row_blend) * q_id + self.row_blend * q_row)
        rig.skin_centers[self.k0_rows] = centers
        rig.material[self.k0_rows] = q_row
        # Skin all plait lobes of each discrete braid bundle onto its single 6-joint rope!
        for rope in self.braid_ropes:
            loc_j = (rope['cur'] - translation) @ rotation
            q_j = np.zeros((J, 4), dtype=np.float64)
            q_j[0, 0] = 1.
            cd = _unit(loc_j[1:] - loc_j[:-1])
            qa_acc = np.array([1., 0., 0., 0.], dtype=np.float64)
            for j in range(1, J):
                tr = _rotate_quaternion(qa_acc, rope['dirs'][j - 1])
                qa_acc = _unit(_compose_quaternion(_shortest_arc_q(tr, cd[j - 1]), qa_acc))
                q_j[j] = qa_acc
            ps = self._eval_single_spline(loc_j, rope['j0'], rope['t'])
            qa_b, qb_b = q_j[rope['j0']], q_j[rope['j0'] + 1]
            qb_b = np.where(np.sum(qa_b * qb_b, axis=-1, keepdims=True) < 0., -qb_b, qb_b)
            qr = _unit((1. - rope['t']) * qa_b + rope['t'] * qb_b)
            qr = np.where(qr[:, :1] < 0., -qr, qr)
            cb = ps + _rotate_quaternion(qr, rope['off'])
            cb = (1. - rope['blend']) * rope['rest_centers'] + rope['blend'] * cb
            qr = _unit((1. - rope['blend']) * q_id + rope['blend'] * qr)
            rig.skin_centers[rope['rows']] = cb
            rig.material[rope['rows']] = qr


class _RibbonContacts:
    """Rest-space vertex/triangle witnesses between the lining and outer shingles."""

    def __init__(self, rig):
        from mathutils.bvhtree import BVHTree

        v, triangles, rows = rig.rest_vertices, rig.tris, rig.rows
        # The layer numbers are roles, not a depth sort. BASE and LINING
        # support BODY, HERO and BREAKUP. A braid can return over itself, so
        # retain the measured side of each face, including on a turned lobe.
        inner = np.isin(rows['layer_id'][rig.vertex_row], (0, 3))
        hits = []
        for side in (True, False):
            faces = triangles[inner[triangles[:, 0]] == side]
            if not len(faces):
                continue
            tree = BVHTree.FromPolygons(v.tolist(), faces.tolist(), all_triangles=True)
            for vertex in np.flatnonzero(inner != side):
                _, _, face, _ = tree.find_nearest(v[vertex], .10)
                if face is not None:
                    hits.append((vertex, *faces[face]))
        ids = np.asarray(hits, dtype=np.intp).reshape(-1, 4)
        p, a, b, c = v[ids.T]
        ab, ac, ap = b - a, c - a, p - a
        n = np.cross(ab, ac)
        area = np.linalg.norm(n, axis=1)
        normal = n / area[:, None]
        gap = np.einsum('ij,ij->i', normal, ap)
        u = np.einsum('ij,ij->i', normal, np.cross(ap, ac)) / area
        w = np.einsum('ij,ij->i', normal, np.cross(ab, ap)) / area
        weights = np.column_stack((1. - u - w, u, w))
        # A witness must lie on the finite shingle. Ignore existing contacts
        # and edge-on continuations instead of repelling two infinite planes.
        valid = (weights.min(axis=1) >= -1e-5) & (np.abs(gap) > 1e-5)
        self.ids = ids[valid]
        self.rows = rig.vertex_row[self.ids]
        self.weights = np.column_stack((np.ones(len(self.ids)), -weights[valid]))
        self.side = np.sign(gap[valid])
        thickness = rows['rest_thickness'].astype(float) / rig.radius
        coating = .5 * (thickness[self.rows[:, 0]] +
                         np.sum(weights[valid] * thickness[self.rows[:, 1:]], axis=1))
        self.floor = np.minimum(np.abs(gap[valid]) * .85, np.maximum(coating, .001))
        self.mobile = ~rig.anchored_rows

    def couple(self, profiles, limits, plaits):
        """Condense the overlap springs to the translating XPBD backbones."""
        count = len(profiles)
        owner = np.full(len(self.mobile), -1, dtype=np.intp)
        travel = np.zeros(len(owner))
        for i, (rows, weight, _) in enumerate(profiles):
            if i not in plaits:
                owner[rows] = i
                travel[rows] = limits[i, 0] * weight
        a, b = self.rows[:, :2].T
        i, j = owner[a], owner[b]
        linked = (i != j) & (i >= 0) & (j >= 0)
        # Short contacts at a parting shouldn't synchronize distant tips.
        # A sustained shingle in the free length has a much larger moment.
        lever = np.minimum(travel[a], -np.sum(self.weights[:, 1:] * travel[self.rows[:, 1:]], axis=1))
        stiffness = np.zeros((count, count))
        np.add.at(stiffness, (i[linked], j[linked]), lever[linked]**2)
        stiffness += stiffness.T
        # A long free tail has more rotational inertia than a short fringe.
        inertia = 1. + .02 * np.bincount(owner[owner >= 0], travel[owner >= 0]**2, minlength=count)
        # Implicit symmetric coupling preserves a common swing exactly. Solve
        # once for unit responses so there is no matrix solve at frame time.
        return np.linalg.solve(np.diag(inertia + stiffness.sum(axis=1)) - stiffness, np.diag(inertia))

    def signed_gap(self, vertices):
        p, a, b, c = vertices[self.ids.T]
        n = np.cross(b - a, c - a)
        n *= (self.side / np.maximum(np.linalg.norm(n, axis=1), 1e-15))[:, None]
        return np.einsum('ij,ij->i', p - a, n), n

    def project(self, centers, vertices, budget):
        """Jacobi contact impulse on whole sections, never individual wings."""
        gap, normal = self.signed_gap(vertices)
        active = np.flatnonzero(gap < self.floor)
        if not len(active):
            return
        rows = self.rows[active]
        w = self.weights[active] * self.mobile[rows]
        impulse = (self.floor[active] - gap[active]) / np.maximum(np.sum(w * w, axis=1), .25)
        force = (impulse[:, None] * normal[active])[:, None, :] * w[:, :, None]
        update = np.zeros_like(centers)
        np.add.at(update, rows, force)
        degree = np.bincount(rows.ravel(), np.abs(w).ravel(), minlength=len(centers))
        update /= np.maximum(degree, 1.)[:, None]
        centers += update * np.minimum(1., budget / np.maximum(np.linalg.norm(update, axis=1), 1e-12))[:, None]


class RealisticCardDynamics:
    """Fixed-substep guide XPBD and row-rigid material transport for Cards v2.

    The input head pose is a rigid transform of the original card mesh space.
    Station addresses and skinning weights are immutable for the rig lifetime.
    Flutter is absent. All dynamic state lives on the guide particles.
    """
    # Measured as excess separation over rest, in skull radii.
    bundle_displacement_fraction = .55
    detail_angle = .0035
    detail_displacement = .002

    def __init__(self, motion, *, fps=24., substeps=6, iterations=5, discrete_locks=None):
        from .gathered_throats import card_guide_field, card_section_cages, couple_card_guides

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
        if (np.any(g['emergence_index'] >= g['point_count']) or
                np.any(g['throat_index'] < -1) or np.any(g['throat_index'] >= g['point_count'])):
            raise ValueError('Invalid Cards v2 emergence or throat address')
        row_ends = r['first_vertex'].astype(np.intp) + r['vertex_count']
        final_row = np.r_[r['card_id'][1:] != r['card_id'][:-1], True]
        # A welded tip ends its blade, which may cover only part of a guide.
        apex = (r['vertex_count'] == 1) & final_row if len(r) else False
        if (not len(r) or row_ends[-1] != len(self.rest_vertices) or np.any((r['vertex_count'] < 2) & ~apex) or
                not np.array_equal(r['first_vertex'], np.r_[0, row_ends[:-1]])):
            raise ValueError('Invalid Cards v2 vertex row partition')
        if np.any(r['guide_id'] >= len(g)):
            raise ValueError('Invalid Cards v2 guide index')
        guide = g[r['guide_id']]
        if (np.any(r['motion_group_id'] != guide['motion_group_id']) or
                np.any(r['segment'] < guide['emergence_index']) or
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
        self.head_radii = np.array(motion['head_radii']) / self.radius
        layer0_cards = len(np.unique(r['card_id'][r['layer_id'] == 0]))
        use_discrete = (len(g) <= 256 and len(g) == layer0_cards) if discrete_locks is None else bool(discrete_locks)
        self.ribbons = not use_discrete and np.all(r['vertex_count'] == 3)
        g, self.path_neighbors = couple_card_guides(self.rest, points['tangent'], g, 1.,
                                                    hanging_only=not use_discrete)
        self.guides = g
        # Preserve the native rig for replay. Rebind each complete card from
        # its owning guide, then validate every actual row and station endpoint.
        self.rows = r = r.copy()
        _, owner, card = np.unique(r['card_id'], return_index=True, return_inverse=True)
        owner_guide = r['guide_id'][owner][card]
        domain = g['motion_group_id'].astype(np.int64)
        _, first_owner, group_index = np.unique(domain, return_index=True, return_inverse=True)
        if np.any(g['group_kind'] != g['group_kind'][first_owner][group_index]):
            raise ValueError('Mixed motion kinds in one effective Cards v2 group')
        r['motion_group_id'] = domain[owner_guide]
        segment = self.starts[r['guide_id']] + r['segment']
        point_domain = domain[point_rows]
        self.cross_group_binds = int(np.count_nonzero(
            (r['motion_group_id'] != point_domain[segment]) |
            (r['motion_group_id'] != point_domain[segment + 1])))
        if self.cross_group_binds or np.any(owner_guide != r['guide_id']):
            raise ValueError('Invalid cross-group effective card binding')
        throat, cages = card_section_cages(self.rest, g, 1., np.zeros(3), motion['front_axis'])
        g['throat_index'] = throat
        for ids, fraction in cages.values():
            owners = point_domain[ids]
            if np.any(owners[:, 0] != owners[:, 1]) or np.any(owners != point_domain[ids + (fraction > 0.)]):
                raise ValueError('Invalid cross-group section constraint')
        self.cages = {kind: _SectionDistance(self.rest, ids, fraction, (3e-8 if kind == 1 else 7e-9))
                      for kind, (ids, fraction) in cages.items()}
        # The measured tie and incoming strands stay kinematic. Collar
        # section links hold the flare immediately downstream of the tie.
        ties = (g['group_kind'] == 1) & (throat >= 0)
        self.collar_points = self.starts[ties] + throat[ties]
        release = np.maximum(emergence, self.starts + throat)
        if self.ribbons:
            # A shingle can first become visible far down a hidden approach.
            # Release that approach at the scalp, retaining its actual root
            # and every authored collar. Otherwise a second, floating mount
            # holds the outside of the lock while the underlying length swings.
            floating = ((g['group_kind'] == 0) & (throat < 0) &
                        (self.rest[emergence, 2] < -.20) & (emergence > self.starts + 1))
            approach = (index <= emergence[point_rows]) & (np.linalg.norm(self.rest / self.head_radii, axis=1) <= 1.12)
            scalp = np.maximum.reduceat(np.where(approach, index, 0), self.starts)
            release[floating] = np.maximum(self.starts, scalp)[floating]
        self.inv_mass = (index > release[point_rows]).astype(np.float64)
        self.pinned_points = np.flatnonzero(self.inv_mass == 0.)
        # Position recovery is local to the mount. Free lengths only see the
        # rod constraints, collisions, aerodynamic drag and inertial forces.
        release_u = knots[release][point_rows]
        free_u = np.clip((knots - release_u) / np.maximum(1. - release_u, 1e-6), 0., 1.)
        self.mount = np.flatnonzero((self.inv_mass > 0.) & (free_u < .14))
        self.mount_compliance = 1.5e-4 / np.maximum(1. - free_u[self.mount] / .14, .05)**2
        # Render rails and raw source guides may use different sampling and
        # curvature. Transfer bend through a coarser material rod: a set of
        # finite cross-section rotations with an integrated, inextensible axis.
        self._bind_material_rods(points, knots, release, free_u, throat, use_discrete)
        self.neck_center = (motion['neck_center_xy'] - self.center[:2]) / self.radius
        self.neck_top = motion['neck_top_radii_xy'] / self.radius
        self.neck_bottom = motion['neck_bottom_radii_xy'] / self.radius
        self.neck_z = (motion['neck_z'] - self.center[2]) / self.radius
        self.head_floor = np.minimum(np.linalg.norm(self.rest / self.head_radii, axis=1), 1.)
        neck_rest, _ = self._neck_distance(self.rest)
        self.neck_floor = neck_rest.clip(max=1.)
        self.neck_enabled = self.neck_z[1] > self.neck_z[0]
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
        self.edge_rows = self.vertex_row[self.edge_pairs]
        self.tri_rows = self.vertex_row[self.tris]
        self.edge_groups = r['motion_group_id'][self.edge_rows[:, 0]]
        if np.any(self.edge_groups != r['motion_group_id'][self.edge_rows[:, 1]]):
            raise ValueError('Invalid cross-group rendered edge')
        tri = self.rest_vertices[self.tris]
        edge = tri[:, 1] - tri[:, 0]
        opposite = tri[:, 2] - tri[:, 0]
        self.rest_tri_n = np.cross(edge, opposite)
        self.neighbor_pairs = self._neighbor_pairs()
        self.layer_pairs = self._layer_pairs()
        a, b = self.neighbor_pairs.T
        self.neighbor_rest_length = np.linalg.norm(self.row_center[a] - self.row_center[b], axis=1)
        self.vertex_kind = g['group_kind'][r['guide_id'][self.vertex_row]]
        # Sites are broad guide chords, sampled along the free length. The
        # same fixed rest-space kernel drives both the solver and the skin.
        self.field_sites = np.unique(np.c_[self.drive_a.ravel(), self.drive_b.ravel()], axis=0)
        site_a, site_b = self.field_sites.T
        site_points = .5 * (self.rest[site_a] + self.rest[site_b])
        self.field_tangent = _unit(self.rest[site_b] - self.rest[site_a])
        site_domain = domain[point_rows[site_a]]
        self.skin_field = card_guide_field(site_points, site_domain, self.row_center, r['motion_group_id'], .34)
        self.guide_field = card_guide_field(site_points, site_domain, self.rest, domain[point_rows], .19)
        for (query, site, _), owner_domain in ((self.skin_field, r['motion_group_id']),
                                                (self.guide_field, point_domain)):
            self.cross_group_binds += int(np.count_nonzero(owner_domain[query] != site_domain[site]))
        if self.cross_group_binds:
            raise ValueError('Invalid cross-group motion field')
        self.guide_field_total = np.bincount(self.guide_field[0], self.guide_field[2], minlength=len(self.rest))[:, None]
        self.rest_area_squared = np.sum(self.rest_tri_n**2, axis=1)
        if np.any(self.edge_length <= 0.) or np.any(self.rest_area_squared <= 0.):
            raise ValueError('Degenerate Cards v2 rest triangle')
        self.vertex_area = np.bincount(self.tris.ravel(), np.repeat(np.sqrt(self.rest_area_squared) / 6., 3),
                                       minlength=len(self.rest_vertices))
        self.quad_faces = np.empty((0, 2), dtype=np.intp)
        if self.ribbons:
            # Native strips publish the two triangles of each quad together.
            # A welded apex or a loft does not obey this layout.
            self.quad_faces = np.arange(len(self.tris)).reshape(-1, 2)
            self.rail_head_floor = np.minimum(1., np.linalg.norm(self.rest_vertices / self.head_radii, axis=1))
            self.rail_neck_floor = self._neck_distance(self.rest_vertices)[0].clip(max=1.)
        self.rest_folds = self._folds(self.rest_tri_n)
        self.contacts = _RibbonContacts(self) if self.ribbons else None
        self._fit_bundle_profiles(use_discrete)
        self.springbone = _DiscreteLockSpringBone(self) if use_discrete else None
        if self.springbone is not None:
            # A guide owns every one of its layers. A gathered bundle shares
            # one limit across all of its guides, keeping the braid coherent.
            domain = r['guide_id'].astype(np.intp).copy()
            for members, bundle_rows in zip(self.bundles, self.bundle_rows, strict=True):
                domain[bundle_rows] = members[0]
            self.strain_domain = domain
            self.strain_edge_domain = domain[self.vertex_row[self.edge_pairs[:, 0]]]
            self.strain_loose_edges = self.vertex_kind[self.edge_pairs[:, 0]] == 0
            # Longer free blades amplify small angular accelerations into
            # large tip accelerations. Apply a fixed rest-length response
            # factor so the temporal filter remains linear at low load.
            self.strain_response = np.ones(len(self.guides))
            spring = self.springbone
            lengths = spring.lens.sum(axis=1)
            self.strain_response[spring.k0_guides] = .59 + .30 * np.exp(-lengths / .8)
        self.reset()

    def _bind_material_rods(self, points, knots, release, free_u, throat, discrete):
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
        self.macro_chains = []
        for members, bundle_rows in zip(self.bundles, self.bundle_rows, strict=True):
            tail = guides['group_kind'][members[0]] == 1
            collar = members[throat[members] >= 0] if tail else np.empty(0, dtype=np.intp)
            if len(collar):
                pivot = np.median(mount[collar], axis=0)
            else:
                # Fit the shoulder from Stage 2 braid stations. The distal
                # emergence of a fragment is insufficient mount evidence.
                neck = .20 if tail else -.45
                cloud = self.row_center[bundle_rows]
                if not tail:
                    indices = np.concatenate([np.arange(self.starts[i], self.ends[i]) for i in members])
                    observed = indices[points['braid_section'][indices] >= 0]
                    if discrete and len(observed):
                        neck = float(np.quantile(self.rest[observed, 2], .86))
                    elif not discrete:
                        # Each measured section votes once. Copies of a low
                        # lobe or a short tassel cannot lower the suspension.
                        ids = points['braid_section'][observed]
                        levels = [np.median(self.rest[observed[ids == k], 2]) for k in np.unique(ids)]
                        neck = float(np.clip(np.quantile(levels, .95) if levels else -.15, -.20, .35))
                        if len(observed):
                            cloud = self.rest[observed]
                nearest = np.argsort(np.abs(cloud[:, 2] - neck))[:max(3, len(cloud) // 16)]
                pivot = np.median(cloud[nearest], axis=0)
                pivot[2] = neck
            mount[members] = pivot
            axis[members] = (0., 0., -1.)
            tip = self.ends[members] - 1
            if not tail:
                # Segmented braid lobes terminate all along the plait; drive the
                # pendulum from the distal tassel tips rather than mid-plait shingles.
                tip_z = self.rest[tip, 2]
                tassel_cut = min(pivot[2] - .60, float(np.quantile(tip_z, .20)))
                driver = tip[tip_z <= tassel_cut]
            else:
                driver = tip[self.rest[tip, 2] < pivot[2] - .60]
            driver = driver if len(driver) else tip
            tip_center = np.median(self.rest[driver], axis=0)
            # A hanging rope pivots at the mount. Pinning its first chord
            # as well would prescribe the direction of the entire shoulder.
            self.macro_chains.append(_CardBundleChain(pivot, tip_center, hinged=not tail and not discrete))
        reach = np.maximum(.12, np.einsum('ij,ij->i', self.rest[self.ends-1] - mount, axis))
        for members in self.bundles:
            q = .95 if guides['group_kind'][members[0]] == 2 else .80
            reach[members] = np.quantile(reach[members], q)
        depth = np.einsum('ij,ij->i', self.row_center - mount[row_guide], axis[row_guide])
        offset = self.row_center - mount[row_guide] - depth[:, None] * axis[row_guide]
        transverse = np.zeros(len(guides))
        np.maximum.at(transverse, row_guide, np.linalg.norm(offset, axis=1) + rows['rest_width'] / (2*self.radius))
        # The card rows inherit the kinematic prefix of their own guide.
        # The shared rod pivot alone cannot pin the incoming side of a tie.
        release_station = knots[release[row_guide]]
        after_release = rows['scalp_arc_u'] - release_station
        follows_collar = structured[row_guide] & (depth > .06) & (
            (throat[row_guide] < 0) | (guides['group_kind'][row_guide] == 2))
        self.anchored_rows = (after_release <= 1e-7) & ~follows_collar
        blend = np.clip(after_release / np.maximum(.16 * (1. - release_station), 1e-6), 0., 1.)
        self.row_release_blend = _smoothstep(blend)
        self.row_release_blend[self.anchored_rows] = 0.
        self.bundle_profile = []
        self.bend_pivots = []
        for members, bundle_rows in zip(self.bundles, self.bundle_rows, strict=True):
            rows_depth = depth[bundle_rows]
            fixed = self.anchored_rows[bundle_rows]
            start = max(0., rows_depth[fixed].max(initial=0.))
            self.bend_pivots.append(mount[members[0]] + start * axis[members[0]])
            extent = max(.48, (.85 if guides['group_kind'][members[0]] == 1 else .69) * reach[members[0]] - start)
            u = np.clip((rows_depth - start) / extent, 0., 1.)
            weight = u * u * (3. - 2. * u)
            if not discrete and guides['group_kind'][members[0]] == 2:
                # A short compliant shoulder releases into a common rotation.
                # The lever itself supplies the downstream increase in travel.
                weight = np.clip((rows_depth - start) / .50, 0., 1.)
            self.bundle_profile.append((weight, extent))
            self.row_release_blend[bundle_rows] = np.where(fixed, 0., _smoothstep(u))
        # Loose silhouettes — and the unbundled bangs, cheek-locks, and ahoge on
        # twin-tail / braid hairstyles — share a smooth low-frequency carrier while
        # retaining their separate articulated guides and Dijkstra strain bounds.
        self.loose_carrier = None
        free_arc_all = np.clip(after_release / np.maximum(1. - release_station, 1e-6), 0., 1.)
        if not self.bundles:
            z = self.row_center[:, 2]
            hanging = z < -.83
            if np.count_nonzero(hanging) >= .12 * len(z):
                tip = np.median(self.row_center[hanging], axis=0)
                shoulder = np.median(self.row_center[z > np.quantile(z, .72)], axis=0)
                extent = max(.65, .76 * (shoulder[2] - tip[2]))
                # A full-depth ribbon starts to flex at the shoulder. Keep
                # the pinned prefix fixed and distribute travel over free arc.
                shoulder_z = .33 if discrete else .49
                u = np.clip((shoulder_z - z) / extent, 0., 1.)
                tip_w = (.42 if discrete else .60) * _smoothstep(np.clip((free_arc_all - .35) / .65, 0., 1.))
                weight = np.maximum(u * u * (3. - 2. * u), tip_w)
                weight[self.anchored_rows] = 0.
                self.loose_carrier = (np.arange(len(rows)), weight, extent, _CardBundleChain(shoulder, tip))
        else:
            loose_rows = np.flatnonzero(~structured[row_guide])
            if len(loose_rows) >= 8:
                z = self.row_center[loose_rows, 2]
                hanging = z < -.35
                if np.count_nonzero(hanging) >= max(4, int(.06 * len(z))):
                    tip = np.median(self.row_center[loose_rows[hanging]], axis=0)
                    shoulder = np.median(self.row_center[loose_rows[z > np.quantile(z, .75)]], axis=0)
                    if shoulder[2] - tip[2] >= .35:
                        extent = float(np.clip(.58 * (shoulder[2] - tip[2]), .52, 1.05))
                        u = np.clip((.45 - z) / extent, 0., 1.)
                        tip_w = .55 * _smoothstep(np.clip((free_arc_all[loose_rows] - .32) / .68, 0., 1.))
                        weight = np.maximum(u * u * (3. - 2. * u), tip_w)
                        weight[self.anchored_rows[loose_rows]] = 0.
                        self.loose_carrier = (loose_rows, weight, extent, _CardBundleChain(shoulder, tip))
        # Sample broad finite chords rather than individual simulation edges.
        # This keeps short folds and point density irregularities out of the
        # material frame, while the rod still follows changes in bend over arc.
        fractions = np.linspace(0., 1., 5)
        self.drive_a = np.empty((len(guides), len(fractions)), dtype=np.intp)
        self.drive_b = self.drive_a.copy()
        for i, end in enumerate(self.ends):
            u = free_u[release[i]:end]
            self.drive_a[i] = np.searchsorted(u, np.maximum(0., fractions - .30)) + release[i]
            self.drive_b[i] = np.searchsorted(u, np.minimum(1., fractions + .30)) + release[i]
        self.drive_b = np.minimum(np.maximum(self.drive_a + 1, self.drive_b), self.ends[:, None] - 1)
        self.drive_a = np.minimum(self.drive_a, self.drive_b - 1)

    def _fit_bundle_profiles(self, discrete):
        """Keep the common release field continuous across actual card edges."""
        from heapq import heapify, heappop, heappush

        edge_rows = self.edge_rows
        tri_rows = self.tri_rows
        tri = self.rest_vertices[self.tris]
        # Because each row translates rigidly, the triangle altitude bounds
        # the signed area change between its two rows, even at a folded tip.
        same = tri_rows == np.roll(tri_rows, -1, axis=1)
        base = np.linalg.norm(np.roll(tri, -1, axis=1) - tri, axis=2)
        height = np.sqrt(self.rest_area_squared) / np.maximum(np.max(np.where(same, base, 0.), axis=1), 1e-12)
        turn_room = .52 * height
        if self.ribbons:
            # A rigid translation of one section by d turns either incident
            # triangle through at most asin(|d| / altitude). Split the remaining
            # dihedral angle between both triangles, including short diagonals.
            normal = self.rest_tri_n / np.sqrt(self.rest_area_squared[:, None])
            a, b = self.quad_faces.T
            cosine = np.einsum('ij,ij->i', normal[a], normal[b]).clip(0., 1.)
            reserve = np.sin(.5 * np.arcsin(cosine))
            turn_room = np.minimum(turn_room, height * np.repeat(.88 * reserve, 2))
        pairs = np.concatenate((edge_rows, tri_rows[:, [0, 1]], tri_rows[:, [1, 2]],
                                tri_rows[:, [2, 0]], self.layer_pairs, self.neighbor_pairs))
        limits = np.concatenate((.193 * self.edge_length, np.tile(turn_room, 3),
                                 np.full(len(self.layer_pairs), .018), np.full(len(self.neighbor_pairs), .047)))
        # Reserve a small rest-space budget for the local guide detail. A
        # narrow or folded rail has less clearance than the average card.
        # Its budget is constant for every pose, including the rest frame.
        budget = np.full(len(self.rows), np.inf)
        np.minimum.at(budget, edge_rows.ravel(), np.repeat(.011 * self.edge_length, 2))
        np.minimum.at(budget, tri_rows.ravel(), np.repeat(.085 * height, 3))
        if self.ribbons:
            np.minimum.at(budget, tri_rows.ravel(), np.repeat(.04 * turn_room, 3))
        offset = np.maximum.reduceat(np.linalg.norm(self.offset, axis=1), self.rows['first_vertex'])
        capacity = self.detail_displacement + 2. * self.detail_angle * offset
        budget = np.minimum(budget, capacity * 100.)
        self.detail_weight = self.row_release_blend * budget / np.hypot(budget, capacity)
        if self.ribbons:
            # Share the available translation/turn budget with contact repair.
            self.contact_budget = np.minimum(.65 * budget, .0009)
            self.detail_weight *= .35
        adjacency = [[] for _ in self.rows]
        # Tail links bound translations. For a plait, undo the common
        # rotation of either row. The remaining change is bounded by the
        # relative angle times the shorter lever, even on a folded diagonal.
        kind = self.guides['group_kind'][self.rows['guide_id']]
        link_limits = limits.copy()
        self.plait_bends = {}
        self.swing_scale = None
        if not discrete:
            pair_kind = kind[pairs[:, 0]]
            if not self.bundles or self.ribbons:
                # Hanging hair swings farther across the fall than along it.
                # Bound the squared length change of each edge in the same
                # ellipsoid used for skinning, including the quadratic term.
                self.swing_scale = np.array([1., 1., 0. if self.ribbons else .55])
                a, b = self.edge_pairs.T
                chord = self.rest_vertices[a] - self.rest_vertices[b]
                lever = np.linalg.norm(chord * self.swing_scale, axis=1)
                room = (1.193**2 - 1.) * self.edge_length**2
                stretch = room / np.maximum(lever + np.sqrt(lever**2 + room), 1e-12)
                # Compression can be more restrictive for nearly axial links.
                room = (1. - .807**2) * self.edge_length**2
                compress = room / np.maximum(2. * lever, 1e-12)
                horizontal = np.maximum(.193 * self.edge_length, np.minimum(stretch, compress))
                translating = pair_kind[:len(chord)] != 2
                link_limits[:len(chord)] = np.where(translating, horizontal, link_limits[:len(chord)])
            # A loose sheet translates as a common carrier, without the
            # angular lever of a bundle. Reserve 0.002R for independent
            # detail at the two ends of each cross-card link.
            links = len(self.layer_pairs) + len(self.neighbor_pairs)
            if links:
                loose = pair_kind[-links:] == 0
                slack = np.r_[np.full(len(self.layer_pairs), .023), np.full(len(self.neighbor_pairs), .057)]
                link_limits[-links:] = np.where(loose, slack, link_limits[-links:])
            link_limits[pair_kind == 1] *= .96 if self.ribbons else .87
            relative = np.zeros_like(self.row_center)
            for i, (rows, pivot) in enumerate(zip(self.bundle_rows, self.bend_pivots, strict=True)):
                if kind[rows[0]] == 2:
                    relative[rows] = self.row_center[rows] - pivot
                    self.plait_bends[i] = relative[rows]
            braid = pair_kind == 2
            arm = np.linalg.norm(relative, axis=1) + offset
            lever = arm[pairs[braid]].min(axis=1)
            if links and self.plait_bends:
                # Shared rotation cancels from the distance between two
                # plait rows. Reserve .003R / .005R for the remaining local
                # detail on layer and neighbor links before converting the
                # available displacement into a relative angle.
                slack = np.r_[np.full(len(self.layer_pairs), .022), np.full(len(self.neighbor_pairs), .055)]
                link_limits[-links:] = np.where(braid[-links:], slack, link_limits[-links:])
            link_limits[braid] *= .99 / np.maximum(lever, 1e-8)
            if self.plait_bends:
                # A nearly axial edge can rotate much farther than the
                # displacement bound suggests. For a relative rotation t,
                # |change in squared length| <= 2|p x q| t + |p||q| t².
                # Keep the independent signed-area constraints above.
                for start, links, positions in (
                        (0, self.edge_pairs, relative[self.vertex_row] + self.offset),
                        (len(edge_rows) + 3 * len(tri_rows), pairs[len(edge_rows) + 3 * len(tri_rows):], relative)):
                    idx = np.flatnonzero(braid[start:start + len(links)])
                    a, b = links[idx].T
                    p, q = positions[a], positions[b]
                    length = np.linalg.norm(p - q, axis=1)
                    change = np.minimum(length, .98 * limits[start + idx])
                    room = change * (2. * length - change)
                    cross = np.linalg.norm(np.cross(p, q), axis=1)
                    product = np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1)
                    safe = room / np.maximum(cross + np.sqrt(cross**2 + product * room), 1e-12)
                    link_limits[start + idx] = np.maximum(link_limits[start + idx], safe)
                self.detail_weight[kind == 2] *= .5
        for (a, b), limit in zip(pairs, link_limits, strict=True):
            if a != b:
                adjacency[a].append((b, limit))
                adjacency[b].append((a, limit))
        if self.ribbons:
            # Neighboring loose clumps share the same XPBD carrier even if
            # they have different guide domains. Bound their differential
            # travel at overlapping surfaces, not just along individual rods.
            domain = self.rows['motion_group_id']
            contact = self.contacts
            a = contact.rows[:, 0]
            b = contact.rows[np.arange(len(a)), np.argmin(contact.weights, axis=1)]
            coherent = ((kind[a] == 0) & (kind[b] == 0)) | ((kind[a] == 1) & (domain[a] == domain[b]))
            a, b = a[coherent], b[coherent]
            delta = self.row_center[a] - self.row_center[b]
            slack = .22 * np.abs(delta[:, 2]) + .06 * np.linalg.norm(delta[:, :2], axis=1)
            for i, j, limit in zip(a, b, slack, strict=True):
                adjacency[i].append((j, limit))
                adjacency[j].append((i, limit))
        profiles = [(rows, weight, extent) for rows, (weight, extent) in
                    zip(self.bundle_rows, self.bundle_profile, strict=True)]
        kinds = [self.guides['group_kind'][members[0]] for members in self.bundles]
        if self.loose_carrier is not None:
            profiles.append(self.loose_carrier[:3])
            kinds.append(0)
        self.carrier_profiles = profiles
        self.carrier_limit = self.bundle_displacement_fraction * np.array([extent for _, _, extent in profiles])[:, None]
        kinds = np.asarray(kinds, dtype=np.intp)
        if not discrete:
            # Loose rows have no common hinge. Match the travel envelope to
            # the distributed edge budget before fitting the release field.
            self.carrier_limit[kinds == 0] *= .82
            # Long ribbons distribute the bend from the tied throat to the tip.
            self.carrier_limit[kinds == 1] *= 1.12
        gains = (3.35, 1.1, 2.62) if discrete else (5.8, 1.65 if self.ribbons else 1.32, 5.3)
        self.carrier_gain = np.array(gains)[kinds, None]
        response = 10. if self.ribbons else (13. if discrete else 14.)
        # Multiple lofts can share a loose guide. The long lever to a welded
        # tip amplifies reversals at the shoulder. Give that carrier the
        # damped response of a hanging bundle, keeping its travel and gain.
        if not discrete and np.all(np.isin(self.rows['vertex_count'], (1, 4))):
            response = 8.
        self.carrier_response = np.array([response, 8., 11.])[kinds, None]
        if not discrete:
            # The critically damped step acceleration scales as travel * omega².
            # Blend the local response into an acceleration-limited pendulum
            # response at long free reaches. Travel is in skull radii, so a
            # uniform scene scale or a denser set of rods cannot change the pole.
            travel = self.carrier_limit
            self.carrier_response *= (1. + (travel / 1.90) ** 4) ** (-.125)
        # The discrete solver retains its scalar depth carrier. Continuous
        # plaits share a hinge and couple only through physical links.
        for members, rows in zip(self.bundles, self.bundle_rows, strict=True):
            if discrete and self.guides['group_kind'][members[0]] == 2:
                order = rows[np.argsort(-self.row_center[rows, 2], kind='stable')]
                for a, b in zip(order[:-1], order[1:], strict=True):
                    limit = .55 * (self.row_center[a, 2] - self.row_center[b, 2])
                    adjacency[a].append((b, limit))
                    adjacency[b].append((a, limit))
        self.plait_angle_limit = .57 if self.ribbons else .54
        if self.ribbons:
            # Evaluate the swing in physical shell space. A shared depth has
            # the same lever even on overlapping cards with different lengths
            # and hidden routes. The edge graph below propagates exceptions at
            # mounts, narrow turns and the inner collision surface.
            clearance = self._ribbon_clearance()
            for i, (rows, weight, _) in enumerate(profiles):
                if kinds[i] == 2:
                    continue
                depth = np.maximum(-self.row_center[rows, 2] - .14, 0.)
                travel = .255 * depth + .010 * _smoothstep(clearance[rows] / .42)
                travel = np.minimum(travel, clearance[rows])
                weight[:] = np.minimum(1., travel / self.carrier_limit[i, 0])
                weight[self.anchored_rows[rows]] = 0.
        for i, (rows, weight, _) in enumerate(profiles):
            amplitude = self.plait_angle_limit if i in self.plait_bends else self.carrier_limit[i, 0]
            values = np.zeros(len(self.rows))
            values[rows] = weight * amplitude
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

        if self.ribbons:
            self.coupling = self.contacts.couple(profiles, self.carrier_limit, self.plait_bends)
            if self.loose_carrier is not None:
                self._bind_ribbon_turn(turn_room, offset)
        self.bends = []
        if not discrete:
            for i, pivot in enumerate(self.bend_pivots):
                rows, weight, _ = profiles[i]
                if i not in self.plait_bends:
                    self.bends.append((i, self._bend_profile(rows, pivot, weight * self.carrier_limit[i, 0],
                                                             pairs, limits, offset)))

    def _bind_ribbon_turn(self, turn_room, offset):
        """Fit the free transverse rotation left after transporting the strip."""
        rows, weight, _ = self.carrier_profiles[-1]
        travel = np.zeros(len(self.rows))
        travel[rows] = weight * self.carrier_limit[-1, 0]
        # The worst horizontal swing aligns with an edge's horizontal
        # projection. Split the residual length budget between its two ends.
        a, b = self.edge_pairs.T
        d = self.rest_vertices[a] - self.rest_vertices[b]
        change = np.abs(np.diff(travel[self.edge_rows], axis=1)[:, 0])
        longest = np.hypot(np.linalg.norm(d[:, :2], axis=1) + change, d[:, 2])
        reserve = .5 * np.maximum(1.17 * self.edge_length - longest, 0.)
        room = np.full(len(self.rows), np.inf)
        np.minimum.at(room, self.edge_rows.ravel(), np.repeat(reserve, 2))
        np.minimum.at(room, self.tri_rows.ravel(), np.repeat(.08 * turn_room, 3))
        # Transport the width direction through the same depth gradient as
        # the center. Rotate all three columns together to retain their camber.
        rails = self.rest_vertices.reshape(-1, 3, 3)
        span = rails[rows, 2] - rails[rows, 0]
        side = span / np.maximum(np.linalg.norm(span, axis=1, keepdims=True), 1e-12)
        slope = np.minimum(.255, travel[rows] / np.maximum(.1, -.14 - self.row_center[rows, 2]))
        # Limit the response at bind time. Clipping the angle each frame
        # introduces a kink in angular velocity at a change of direction.
        limit = np.minimum(.028, .5 * room[rows] / np.maximum(offset[rows], 1e-12))
        self.wing_gradient = side * np.clip(-.5 * slope * side[:, 2], -limit, limit)[:, None]

    def _bend_profile(self, rows, pivot, travel, pairs, limits, offset):
        """One continuous rest-depth rotation field for all lobes of a rope."""
        depth = np.maximum(0., pivot[2] - self.row_center[rows, 2])
        order = np.argsort(depth, kind='stable')
        rows, depth, travel = rows[order], depth[order], travel[order]
        index = np.full(len(self.rows), -1, dtype=np.intp)
        index[rows] = np.arange(len(rows))
        links = index[pairs]
        use = (links.min(axis=1) >= 0) & (links[:, 0] != links[:, 1])
        a, b = np.sort(links[use], axis=1).T
        relative = self.row_center[rows] - pivot
        relative[:, 2] += depth
        arm = np.linalg.norm(relative, axis=1) + offset[rows]
        # In either endpoint's rotating frame the integrated axis changes
        # by at most dz * delta_angle. The opposite wing costs its lever
        # arm times that same angle. Constrain only the intervals it spans.
        dz = depth[b] - depth[a]
        room = np.maximum(0., limits[use] - abs(travel[b] - travel[a]))
        slope = room / np.maximum(dz * (dz + np.minimum(arm[a], arm[b])), 1e-14)
        curvature = np.full(len(rows), .32)
        for lo, hi, rate in zip(a, b, slope, strict=True):
            if rate < .32:
                interval = curvature[lo + 1:hi + 1]
                np.minimum(interval, rate, out=interval)
        step = np.diff(depth, prepend=0.)
        angle = np.minimum(np.cumsum(curvature * step), .25)
        return rows, relative, step, angle

    def _bend_sections(self):
        # Integrate the rotated down-axis. A distal fragment inherits the
        # position and orientation of its physical section, irrespective of
        # where that fragment's own visible rows begin.
        for i, (rows, relative, step, angle) in self.bends:
            drive = self.bend_drive[i]
            magnitude = np.linalg.norm(drive)
            if magnitude < 1e-12:
                continue
            direction = drive / magnitude
            axis = np.array([direction[1], -direction[0], 0.])
            theta = magnitude * angle
            half = .5 * theta
            q = np.column_stack((np.cos(half), np.sin(half)[:, None] * axis))
            mid = half + np.r_[0., half[:-1]]
            shift = np.sin(mid)[:, None] * direction
            shift[:, 2] = 1. - np.cos(mid)
            self.skin_centers[rows] += np.cumsum(step[:, None] * shift, axis=0) + _rotate_quaternion(q, relative) - relative
            self.material[rows] = _compose_quaternion(q, self.material[rows])

        for i, relative in self.plait_bends.items():
            rows, weight, _ = self.carrier_profiles[i]
            drive = self.plait_angle[i]
            angle = np.linalg.norm(drive)
            if angle < 1e-12:
                continue
            axis = np.array([drive[1], -drive[0], 0.]) / angle
            half = .5 * weight * angle
            q = np.column_stack((np.cos(half), np.sin(half)[:, None] * axis))
            # Rotate the settled section and its small local deformation
            # together, so a fully released rope moves isometrically.
            arm = relative + self.skin_centers[rows] - self.row_center[rows]
            self.skin_centers[rows] += _rotate_quaternion(q, arm) - arm
            self.material[rows] = _compose_quaternion(q, self.material[rows])

    def _neighbor_pairs(self):
        guide_rows = [np.flatnonzero(self.rows['guide_id'] == i) for i in range(len(self.guides))]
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
        # Realistic cards have separate rods. Compare the actual swept rows
        # on sustained neighboring tracks, even if their hidden routes differ.
        r = self.rows
        pairs = set()
        a, b = self.neighbor_pairs.T
        different = ((r['card_id'][a] != r['card_id'][b]) & (r['layer_id'][a] != r['layer_id'][b]) &
                     (r['motion_group_id'][a] == r['motion_group_id'][b]) &
                     ~self.anchored_rows[a] & ~self.anchored_rows[b])
        a, b = a[different], b[different]
        # Use the transverse span and longitudinal tangent of each ribbon.
        # A crossing or an end-to-end continuation isn't a stacked layer.
        first = r['first_vertex'].astype(np.intp)
        span = self.rest_vertices[first + r['vertex_count'] - 1] - self.rest_vertices[first]
        width = np.linalg.norm(span, axis=1)
        side = span / np.maximum(width[:, None], 1e-12)
        i = np.arange(len(r))
        nxt = i + np.r_[r['card_id'][1:] == r['card_id'][:-1], False]
        prev = i - np.r_[False, r['card_id'][1:] == r['card_id'][:-1]]
        tangent = self.row_center[nxt] - self.row_center[prev]
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        d = self.row_center[a] - self.row_center[b]
        def dot(x, y):
            return np.einsum('ij,ij->i', x, y)

        keep = ((dot(tangent[a], tangent[b]) > .75) & (abs(dot(side[a], side[b])) > .65) &
                (abs(dot(d, side[a])) < .45 * (width[a] + width[b])) &
                (abs(dot(d, tangent[a])) < .07) & (dot(d, d) < .11**2))
        pairs.update(zip(a[keep], b[keep]))
        # Multi-layer imports can also share a guide and station coordinates.
        for guide_id in np.unique(r['guide_id']):
            members = np.flatnonzero((r['guide_id'] == guide_id) & ~self.anchored_rows)
            for layer in np.unique(r['layer_id'][members]):
                a = members[r['layer_id'][members] == layer]
                b = members[r['layer_id'][members] > layer]
                if len(b):
                    distance = abs(r['scalp_arc_u'][a, None] - r['scalp_arc_u'][None, b])
                    near = distance.argmin(axis=1)
                    keep = distance[np.arange(len(a)), near] <= .04
                    pairs.update(zip(a[keep], b[near[keep]]))
        return np.asarray(sorted(pairs), dtype=np.intp).reshape(-1, 2)

    def reset(self):
        self.x = self.rest.copy()
        self.velocity = np.zeros_like(self.x)
        self.rotation = np.eye(3)
        self.translation = np.zeros(3)
        self.skin_centers = self.row_center.copy()
        self.material = np.zeros((len(self.rows), 4))
        self.material[:, 0] = 1.
        self.head_quaternion = np.array([1., 0., 0., 0.])
        self.head_angular_tangent = np.zeros(4)
        self.head_translation_tangent = np.zeros(3)
        self.elapsed = 0.
        chain_count = len(self.carrier_profiles)
        self.backbone_response = np.zeros((chain_count, 3))
        self.backbone = np.zeros_like(self.backbone_response)
        self.bend_drive = np.zeros((len(self.bend_pivots), 3))
        self.bend_response = np.zeros_like(self.bend_drive)
        self.plait_drive = np.zeros_like(self.bend_drive)
        self.plait_angle = np.zeros_like(self.bend_drive)
        self.plait_velocity = np.zeros_like(self.bend_drive)
        for chain in self.macro_chains:
            chain.reset()
        if self.loose_carrier is not None:
            self.loose_carrier[3].reset()
        if getattr(self, 'springbone', None) is not None:
            self.springbone.reset()
            self.skin_center_filter = np.repeat(self.row_center[None], 4, axis=0)
            self.skin_rotation_filter = np.repeat(self.material[None], 4, axis=0)
            self.domain_scale_filter = np.ones((2, len(self.guides)))
        self.group_safety_scale = {}
        self.frame_flips = 0

    def _neck_distance(self, local):
        z0, z1 = self.neck_z
        if z1 <= z0:
            return np.full(len(local), np.inf), np.ones((len(local), 2))
        t = _smoothstep((local[:, 2] - z0) / (z1 - z0))[:, None]
        radius = self.neck_bottom + t * (self.neck_top - self.neck_bottom)
        radial = (local[:, :2] - self.neck_center) / radius
        return np.sqrt(np.sum(radial**2, axis=1) + 1e-12), radius

    def _ribbon_clearance(self):
        """Conservative lateral travel to the two proxies, on all three rails."""
        v = self.rest_vertices
        gap = (np.linalg.norm(v / self.head_radii, axis=1) - 1.) * self.head_radii.min()
        if self.neck_enabled:
            distance, radii = self._neck_distance(v)
            side = (distance - 1.) * radii.min(axis=1)
            cap = np.maximum(self.neck_z[0] - v[:, 2], v[:, 2] - self.neck_z[1])
            gap = np.minimum(gap, np.maximum(side, cap))
        return np.maximum(0., np.minimum.reduceat(gap, self.rows['first_vertex']) - .004)

    def _project_colliders(self, wings):
        """Lift a whole cross section by its most constrained rendered rail."""
        vertices = self.skin_centers[self.vertex_row] + wings
        distance = np.linalg.norm(vertices / self.head_radii, axis=1)
        push = self.rail_head_floor - distance
        correction = vertices * (np.maximum(push, 0.) / np.maximum(distance, 1e-12))[:, None]
        if self.neck_enabled:
            neck, _ = self._neck_distance(vertices)
            inside = (vertices[:, 2] >= self.neck_z[0]) & (vertices[:, 2] <= self.neck_z[1])
            amount = np.where(inside, np.maximum(self.rail_neck_floor - neck, 0.), 0.)
            correction[:, :2] += (vertices[:, :2] - self.neck_center) * (amount / neck)[:, None]
        magnitude = np.einsum('ij,ij->i', correction, correction).reshape(-1, 3)
        active = np.flatnonzero((magnitude.max(axis=1) > 0.) & ~self.anchored_rows)
        rail = self.rows['first_vertex'][active] + magnitude[active].argmax(axis=1)
        self.skin_centers[active] += correction[rail]

    def _folds(self, normal):
        a, b = self.quad_faces.T
        return np.einsum('ij,ij->i', normal[a], normal[b]) <= 0.

    def _collide(self, x, rotation, translation):
        # A smooth penalty in collider space retains authored clearance. The
        # neck fades out axially instead of switching contact at either rim.
        local = (x - translation) @ rotation
        distance = np.sqrt(np.sum((local / self.head_radii)**2, axis=1) + 1e-12)
        softness = .003
        push = softness * np.logaddexp(0., (self.head_floor - .012 - distance) / softness)
        correction = local * (push / np.sqrt(distance**2 + .02**2))[:, None]
        if self.neck_enabled:
            z0, z1 = self.neck_z
            neck, _ = self._neck_distance(local)
            axial = _smoothstep((local[:, 2] - z0) / .15) * _smoothstep((z1 - local[:, 2]) / .15)
            push = softness * np.logaddexp(0., (self.neck_floor - .012 - neck) / softness)
            correction[:, :2] += (local[:, :2] - self.neck_center) * (
                axial * push / np.sqrt(neck**2 + .02**2))[:, None]
        x += (.40 * self.inv_mass[:, None] * correction) @ rotation.T

    def _field_average(self, field, values, count):
        row, site, weight = field
        return np.column_stack([np.bincount(row, weight * v[site], minlength=count) for v in values.T])

    def _substep(self, rotation, translation, h):
        target = self.rest @ rotation.T + translation
        fixed = self.inv_mass == 0.
        x0 = self.x
        self.elapsed += h
        gravity = self.gravity * _smoothstep(self.elapsed / .32)
        drift = x0 - target
        a, b = self.field_sites.T
        mean = self._field_average(self.guide_field, .5 * (drift[a] + drift[b]), len(drift))
        # Rest-space Laplacian of the co-moving displacement. Use the actual
        # row sum so a common displacement has exactly zero coupling force.
        force = 58. * (mean - self.guide_field_total * drift)
        x = x0 + h * (self.velocity * np.exp(-7.2 * h) + h * (gravity + force))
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
                if len(cage.lam):
                    cage.solve(x, w, h, 24 if kind == 2 else 3)
            self._collide(x, rotation, translation)
        self.velocity = (x - x0) / h
        self.x = x
        carriers = [chain.advance(rotation, translation, gravity, h) for chain in self.macro_chains]
        if self.loose_carrier is not None:
            carriers.append(self.loose_carrier[3].advance(rotation, translation, gravity, h))
        if carriers:
            drive = np.asarray(carriers)
            drive[:, 2] = 0.
            # Convert the backbone's lateral lag to a pendulum angle before
            # filtering. The same head motion then excites long and short
            # ropes comparably, with linear travel proportional to reach.
            for i in self.plait_bends:
                angle, velocity = self.plait_drive[i], self.plait_velocity[i]
                reach = max(.5, np.linalg.norm(self.macro_chains[i].rest[-1] - self.macro_chains[i].rest[0]))
                target_angle = _soft_bound(self.carrier_gain[i] * drive[i] / reach, self.plait_angle_limit)
                # Limit angular acceleration in rad/s², independently of
                # tessellation and frame rate. Brake on approach to the goal.
                # A short hanging section has less rotational inertia than
                # a full-length rope. Scale its response with inverse sqrt
                # length, while bounding tip speed and angular acceleration.
                rate = float(np.clip(np.sqrt(4. / reach), .9, 1.35))
                desired = (5.15 * rate) * (target_angle - angle)
                desired /= max(1., np.linalg.norm(desired) / 1.08)
                change = desired - velocity
                velocity += change / max(1., np.linalg.norm(change) / (2.65 * h))
                angle += h * velocity
                # The driving pendulum can travel past a mechanical stop.
                # Use a soft knee on the rendered angle so radial velocity
                # is continuous both entering and leaving the restraint.
                magnitude = np.linalg.norm(angle)
                knee = .84 * self.plait_angle_limit
                bend = angle
                if magnitude > knee:
                    span = self.plait_angle_limit - knee
                    bend = angle * ((knee + span*np.tanh((magnitude-knee)/span)) / magnitude)
                # Carry the wider lobes on the shared hinge. Low-pass the
                # visible angle after the stop so a reversal does not snap
                # the material frames or amplify individual lobe stretch.
                self.plait_angle[i] += -np.expm1(-6.4 * h) * (bend - self.plait_angle[i])
            # The rest-space limit bounds strain, not time derivatives. Apply
            # it before integrating the compliant response, so the response
            # itself stays inside the bound by convex integration.
            drive = _soft_bound(self.carrier_gain * drive, self.carrier_limit)
            if self.ribbons:
                drive = self.carrier_limit * (self.coupling @ (drive / self.carrier_limit))
            decay = np.exp(-self.carrier_response * h)
            old_response = self.backbone_response
            self.backbone = (drive + decay * (self.backbone - drive
                             + self.carrier_response * h * (old_response - drive)))
            self.backbone_response = drive + decay * (old_response - drive)
            if self.bends:
                # A second damped response keeps the angular acceleration of
                # the shared material frame smooth through a change of swing.
                n = len(self.bend_pivots)
                angular = self.backbone[:n] / self.carrier_limit[:n]
                blend = -np.expm1(-5.5 * h)
                self.bend_response += blend * (angular - self.bend_response)
                self.bend_drive += blend * (self.bend_response - self.bend_drive)

    def _skin_material(self, rotation, translation):
        local = (self.x - translation) @ rotation
        start, end = self.field_sites.T
        delta = local - self.rest
        displacement = .5 * (delta[start] + delta[end])
        tangent = local[end] - local[start]
        tangent /= np.sqrt(np.sum(tangent**2, axis=1, keepdims=True) + 1e-12)
        # Regularized finite chord swing with a bounded quaternion lift. This
        # avoids the undefined shortest rotation at antiparallel tangents.
        swing = self.detail_angle * np.cross(self.field_tangent, tangent)
        site_q = _unit(np.column_stack((np.ones(len(swing)), swing)))
        blend = self.detail_weight[:, None]
        row_q = self._field_average(self.skin_field, site_q - [1., 0., 0., 0.], len(self.rows))
        self.material = _unit([1., 0., 0., 0.] + blend * row_q)
        detail = _soft_bound(displacement, .4) * (self.detail_displacement / .4)
        self.skin_centers = self.row_center + blend * self._field_average(self.skin_field, detail, len(self.rows))
        for i, (rows, weight, _) in enumerate(self.carrier_profiles):
            if i not in self.plait_bends:
                offset = self.backbone[i]
                if self.swing_scale is not None:
                    offset = offset * self.swing_scale
                self.skin_centers[rows] += weight[:, None] * offset
        if self.ribbons and self.loose_carrier is not None:
            rows = self.loose_carrier[0]
            direction = self.backbone[-1] / self.carrier_limit[-1]
            axis = np.cross(self.wing_gradient, direction)
            turn = _unit(np.column_stack((np.ones(len(axis)), axis)))
            self.material[rows] = _compose_quaternion(turn, self.material[rows])
        self._bend_sections()

    def _limit_discrete_skin(self):
        """Limit the relative material motion of each coherent rendered domain.

        The bound uses actual triangulation, including the short diagonals
        and off-axis layered rows. Every row in a domain keeps the same
        response scale, avoiding local kinks or layer separation.
        """
        # Critically damp the rendered response in head-local space. Cone
        # contacts and individual edge maxima can otherwise create high-
        # frequency changes even when the underlying spring is overdamped.
        alpha = -np.expm1(-18. / self.fps)
        centers = self.skin_centers
        material = np.where(self.material[:, :1] < 0., -self.material, self.material)
        for stage in range(len(self.skin_center_filter)):
            self.skin_center_filter[stage] += alpha * (centers - self.skin_center_filter[stage])
            self.skin_rotation_filter[stage] += alpha * (material - self.skin_rotation_filter[stage])
            centers = self.skin_center_filter[stage]
            material = self.skin_rotation_filter[stage]
        material = _unit(material)
        q_id = np.array([1., 0., 0., 0.])
        scale = self.strain_response.copy()
        domain = self.strain_domain
        edge_domain = self.strain_edge_domain
        a, b = self.edge_pairs.T
        weight = scale[domain, None]
        self.skin_centers = self.row_center + weight * (centers - self.row_center)
        self.material = _unit(q_id + weight * (material - q_id))
        local = self.skin_centers[self.vertex_row] + _rotate_quaternion(self.material[self.vertex_row], self.offset)
        delta = local - self.rest_vertices
        demand = np.linalg.norm(delta[b] - delta[a], axis=1) / self.edge_length
        gathered = ~self.strain_loose_edges
        demand[gathered] = np.abs(np.linalg.norm(local[b[gathered]] - local[a[gathered]], axis=1)
                                    / self.edge_length[gathered] - 1.)
        peak = np.zeros(len(self.guides))
        np.maximum.at(peak, edge_domain, demand)
        raw_factor = (1. + (peak / .26) ** 6) ** (-1. / 6.)
        for stage in range(len(self.domain_scale_filter)):
            self.domain_scale_filter[stage] += alpha * (raw_factor - self.domain_scale_filter[stage])
            raw_factor = self.domain_scale_filter[stage]
        scale *= raw_factor
        weight = scale[domain, None]
        self.skin_centers = self.row_center + weight * (centers - self.row_center)
        self.material = _unit(q_id + weight * (material - q_id))

    def _project_rendered_skin(self):
        """Constrain final triangle edges, moving whole rows to preserve their widths."""
        fixed = self.anchored_rows
        self.skin_centers[fixed] = self.row_center[fixed]
        self.material[fixed] = (1., 0., 0., 0.)
        wings = _rotate_quaternion(self.material[self.vertex_row], self.offset)
        if self.contacts is not None:
            self.contacts.project(self.skin_centers, self.skin_centers[self.vertex_row] + wings,
                                  self.contact_budget)
            self._project_colliders(wings)
        a, b = self.edge_pairs.T
        layer_rest = (np.linalg.norm(self.row_center[self.layer_pairs[:, 0]] -
                                     self.row_center[self.layer_pairs[:, 1]], axis=1)
                      if len(self.layer_pairs) else np.empty(0))
        # A short diagonal or paired layer/neighbor constraint can reach its
        # limit locally; relax those local row pairs smoothly before any
        # group-wide safety fallback so an entire braid never snaps by 0.8x.
        for _ in range(10):
            changed = False
            if len(self.layer_pairs):
                li, lj = self.layer_pairs.T
                diff = self.skin_centers[li] - self.skin_centers[lj]
                dist = np.linalg.norm(diff, axis=1)
                bad_l = np.flatnonzero(np.abs(dist - layer_rest) > .0215)
                if len(bad_l):
                    changed = True
                    ii, jj = li[bad_l], lj[bad_l]
                    mov = (~fixed[ii]).astype(float) + (~fixed[jj])
                    cur, rst = dist[bad_l], layer_rest[bad_l]
                    goal = np.clip(cur, np.maximum(0., rst - .0215), rst + .0215)
                    corr = diff[bad_l] * ((cur - goal) / np.maximum(cur * mov, 1e-14))[:, None]
                    delta = np.zeros_like(self.skin_centers)
                    np.add.at(delta, ii, -corr)
                    np.add.at(delta, jj, corr)
                    deg = np.bincount(np.r_[ii, jj], minlength=len(delta))
                    upd = (deg > 0) & ~fixed
                    self.skin_centers[upd] += delta[upd] / deg[upd, None]
            if len(self.neighbor_pairs):
                ni, nj = self.neighbor_pairs.T
                diff = self.skin_centers[ni] - self.skin_centers[nj]
                dist = np.linalg.norm(diff, axis=1)
                bad_n = np.flatnonzero(dist - self.neighbor_rest_length > .054)
                if len(bad_n):
                    changed = True
                    ii, jj = ni[bad_n], nj[bad_n]
                    mov = (~fixed[ii]).astype(float) + (~fixed[jj])
                    cur = dist[bad_n]
                    goal = self.neighbor_rest_length[bad_n] + .054
                    corr = diff[bad_n] * ((cur - goal) / np.maximum(cur * mov, 1e-14))[:, None]
                    delta = np.zeros_like(self.skin_centers)
                    np.add.at(delta, ii, -corr)
                    np.add.at(delta, jj, corr)
                    deg = np.bincount(np.r_[ii, jj], minlength=len(delta))
                    upd = (deg > 0) & ~fixed
                    self.skin_centers[upd] += delta[upd] / deg[upd, None]
            local = self.skin_centers[self.vertex_row] + wings
            length = np.linalg.norm(local[b] - local[a], axis=1)
            bad = np.flatnonzero(abs(length - self.edge_length) > .192 * self.edge_length)
            if len(bad):
                changed = True
                i, j = self.edge_rows[bad].T
                movable = (~fixed[i]).astype(float) + (~fixed[j])
                current, rest = length[bad], self.edge_length[bad]
                goal = np.clip(current, .809 * rest, 1.191 * rest)
                correction = (local[b[bad]] - local[a[bad]]) * (
                    (current - goal) / np.maximum(current * movable, 1e-14))[:, None]
                delta = np.zeros_like(self.skin_centers)
                np.add.at(delta, i, correction)
                np.add.at(delta, j, -correction)
                degree = np.bincount(np.r_[i, j], minlength=len(delta))
                update = (degree > 0) & ~fixed
                self.skin_centers[update] += delta[update] / degree[update, None]
            if not changed:
                break

        # Certify both the mesh-space result and Blender's float32 storage.
        # Keep quaternion rotations on their 4-pole filtered C3 trajectory during
        # gentle center-only recovery so rotational jerk stays near zero.
        groups = self.rows['motion_group_id']
        if self.group_safety_scale:
            for gid in list(self.group_safety_scale):
                s = min(1., self.group_safety_scale[gid] + .022)
                if s >= .9999:
                    del self.group_safety_scale[gid]
                else:
                    self.group_safety_scale[gid] = s
                    g_rows = (groups == gid) & ~fixed
                    self.skin_centers[g_rows] = self.row_center[g_rows] + s * (self.skin_centers[g_rows] - self.row_center[g_rows])
        applied_scale = dict(self.group_safety_scale)
        for attempt in range(28):
            local = self.skin_centers[self.vertex_row] + wings
            mesh = (local @ self.rotation.T + self.translation) * self.radius + self.center
            stored = ((mesh.astype(np.float32) - self.center) / self.radius - self.translation) @ self.rotation
            if not np.isfinite(stored).all():
                raise ValueError('Non-finite Cards v2 rendered pose')
            reference = self._material_normals()
            strain, sign, folds = self._shape_errors(local, reference)
            stored_strain, stored_sign, stored_folds = self._shape_errors(stored, reference)
            new_folds = (folds | stored_folds) & ~self.rest_folds
            failing = np.unique(np.concatenate((
                groups[self.vertex_row[self.tris[self.quad_faces[new_folds, 0], 0]]],
                self.edge_groups[np.maximum(strain, stored_strain) > .1999],
                groups[self.vertex_row[self.tris[np.minimum(sign, stored_sign) <= 0., 0]]],
                groups[self.layer_pairs[self._layer_error(self.skin_centers) > .0249, 0]],
                groups[self.neighbor_pairs[self._neighbor_detachment(self.skin_centers) > .0599, 0]],
            )))
            if not len(failing):
                self.group_safety_scale = applied_scale
                return mesh
            rows = np.isin(groups, failing) & ~fixed
            scale = .97 if attempt < 18 else (.92 if attempt < 25 else 0.)
            for gid in failing:
                applied_scale[int(gid)] = applied_scale.get(int(gid), 1.) * scale
            self.skin_centers[rows] = self.row_center[rows] + scale * (self.skin_centers[rows] - self.row_center[rows])
            if attempt >= 18:
                q = self.material[rows]
                q = np.where(q[:, :1] < 0., -q, q)
                self.material[rows] = _unit(scale * q + (1. - scale) * np.array([1., 0., 0., 0.]))
                wings = _rotate_quaternion(self.material[self.vertex_row], self.offset)
            for _ in range(2):
                loc = self.skin_centers[self.vertex_row] + wings
                ln = np.linalg.norm(loc[b] - loc[a], axis=1)
                bd = np.flatnonzero(abs(ln - self.edge_length) > .194 * self.edge_length)
                if not len(bd):
                    break
                ii, jj = self.edge_rows[bd].T
                mv = (~fixed[ii]).astype(float) + (~fixed[jj])
                cur, rst = ln[bd], self.edge_length[bd]
                gl = np.clip(cur, .808 * rst, 1.192 * rst)
                cr = (loc[b[bd]] - loc[a[bd]]) * ((cur - gl) / np.maximum(cur * mv, 1e-14))[:, None]
                dl = np.zeros_like(self.skin_centers)
                np.add.at(dl, ii, cr)
                np.add.at(dl, jj, -cr)
                dg = np.bincount(np.r_[ii, jj], minlength=len(dl))
                up = (dg > 0) & ~fixed
                self.skin_centers[up] += dl[up] / dg[up, None]
        raise ValueError('Cannot represent a valid Cards v2 pose at mesh precision')

    def _material_normals(self):
        # The strip has repeated row triples on adjacent columns. Gather the
        # three lifts directly without allocating a per-corner quaternion field.
        a, b, c = np.take(self.material, self.tri_rows.T, axis=0)
        b[np.einsum('ij,ij->i', a, b) < 0.] *= -1.
        c[np.einsum('ij,ij->i', a, c) < 0.] *= -1.
        return _rotate_quaternion(_unit(a + b + c), self.rest_tri_n)

    def _shape_errors(self, x, reference):
        a, b = self.edge_pairs.T
        delta = np.take(x, b, axis=0) - np.take(x, a, axis=0)
        strain = np.abs(np.sqrt(np.einsum('ij,ij->i', delta, delta)) / self.edge_length - 1.)
        a, b, c = np.take(x, self.tris.T, axis=0)
        face = np.cross(b - a, c - a)
        orientation = np.einsum('ij,ij->i', face, reference) / self.rest_area_squared
        return strain, orientation, self._folds(face)

    def step(self, rotation=None, translation=None):
        """Advance one frame in mesh space. Rotate about the fitted skull center.

        Translation uses mesh units. Use reset() before replaying a frame range.
        """
        from mathutils import Matrix, Quaternion

        rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
        translation = np.zeros(3) if translation is None else np.asarray(translation, dtype=np.float64)
        if (rotation.shape != (3, 3) or translation.shape != (3,) or not np.isfinite(translation).all() or
                not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < 0.):
            raise ValueError('Expected a proper rigid head pose')
        qa = self.head_quaternion
        qb = np.asarray(Matrix(rotation.tolist()).to_quaternion(), dtype=np.float64)
        qb = qb if np.dot(qa, qb) >= 0. else -qb
        angular_tangent = qb * np.dot(qa, qb) - qa
        target = translation / self.radius
        linear_tangent = target - self.translation
        self.frame_flips = 0
        h = 1. / (self.fps * self.substeps)
        for i in range(1, self.substeps + 1):
            t = i / self.substeps
            q = _unit(_pose_segment(qa, qb, self.head_angular_tangent, angular_tangent, t))
            position = _pose_segment(self.translation, target, self.head_translation_tangent, linear_tangent, t)
            sub_rot = np.asarray(Quaternion(q).to_matrix())
            self._substep(sub_rot, position, h)
            if self.springbone is not None:
                self.springbone.substep(sub_rot, position, q, self.substeps)
        previous_material = self.material
        self._skin_material(rotation, target)
        if self.springbone is not None:
            self.springbone.apply_skin(rotation, target)
            self._limit_discrete_skin()
        self.rotation, self.translation = rotation, target
        mesh = self._project_rendered_skin()
        self.frame_flips = int(np.count_nonzero(np.abs(np.sum(self.material * previous_material, axis=1)) < .12))
        self.head_quaternion = qb
        self.head_angular_tangent = angular_tangent
        self.head_translation_tangent = linear_tangent
        return mesh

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
        strain, orientation, folds = self._shape_errors(local, self._material_normals())
        inverted = np.count_nonzero(orientation <= 0.)
        first = self.rows['first_vertex'].astype(np.intp)
        centers = np.add.reduceat(x, first, axis=0) / self.rows['vertex_count'][:, None]
        separation = self._layer_error(centers).max(initial=0.)
        braid = self.cages[2]
        collar_target = self.rest[self.collar_points] @ self.rotation.T + self.translation
        displacement = np.linalg.norm(local - self.rest_vertices, axis=1) * self.radius
        violating = strain > .20
        vertex_rms = float(np.sqrt(np.mean(displacement**2)))
        area_swing = float(np.sqrt(np.average(displacement**2, weights=self.vertex_area)))

        def mass_swing(kind):
            moved = displacement[self.vertex_kind == kind]
            return float(np.sqrt(np.mean(moved**2))) if len(moved) else 0.

        target = self.rest[self.pinned_points] @ self.rotation.T + self.translation
        drift = np.linalg.norm(self.x[self.pinned_points] - target, axis=1)
        gap = self.contacts.signed_gap(local)[0] if self.contacts is not None else np.empty(0)
        head = neck = 0.
        if self.ribbons:
            head = (self.rail_head_floor - np.linalg.norm(local / self.head_radii, axis=1)).max(initial=0.)
            if self.neck_enabled:
                inside = (local[:, 2] >= self.neck_z[0]) & (local[:, 2] <= self.neck_z[1])
                neck = (self.rail_neck_floor[inside] - self._neck_distance(local[inside])[0]).max(initial=0.)
        return dict(folded_quads=int(folds.sum()), new_folded_quads=int(np.count_nonzero(folds & ~self.rest_folds)),
                    layer_witness_count=len(gap), layer_order_reversals=int(np.count_nonzero(gap < 0.)),
                    pinned_point_drift=float(drift.max(initial=0.) * self.radius),
                    head_clearance_loss=float(head), neck_clearance_loss=float(neck),
                    unbound_verts=len(x) - len(self.vertex_row), cross_group_binds=self.cross_group_binds,
                    max_dynamic_displacement=float(displacement.max()),
                    tail_dynamic_displacement=float(displacement[self.vertex_kind == 1].max(initial=0.)),
                    braid_dynamic_displacement=float(displacement[self.vertex_kind == 2].max(initial=0.)),
                    frame_flips=self.frame_flips, inverted_tris=int(inverted), max_edge_strain=float(strain.max()),
                    violating_edge_count=int(np.count_nonzero(violating)),
                    affected_motion_groups=np.unique(self.edge_groups[violating]).tolist(),
                    layer_pair_count=len(self.layer_pairs),
                    layer_separation=float(separation * self.radius),
                    max_neighbor_detachment=float(self._neighbor_detachment(centers).max(initial=0.) * self.radius),
                    whole_mass_swing=vertex_rms, vertex_rms=vertex_rms, area_weighted_swing=area_swing,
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
