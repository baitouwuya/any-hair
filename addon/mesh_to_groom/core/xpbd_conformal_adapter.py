"""Rest-arc binding for the native macro guides. Arrays use one common rest/pose space.

Build once from the split Blender objects before GN Finish. On each XPBD update
supply the posed macro polylines by lock_id. For resampled solver particles also
supply their original normalized rest stations. A root normal can carry twist
from the scalp or rig. With positions alone, the root uses minimum swing.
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
class _Lock:
    guide: np.ndarray
    knots: np.ndarray
    root_frame: tuple
    rows: np.ndarray
    u: np.ndarray
    offsets_local: np.ndarray


@dataclass
class ConformalBinding:
    locks: dict
    point_count: int

    @classmethod
    def bind(cls, guides, points, offsets, lock_id, parent_lock_id, parent_u, parent_point_u, *, root_normals=None):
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
        # Scalp-pinned render fibers cover their parent from root to tip. Restart
        # their own length table at each root. Attached details keep native u.
        for c in np.flatnonzero(~attached):
            sl = slice(offsets[c], offsets[c+1])
            u[sl] = _arc(points[sl])
        point_ids = np.repeat(ids, counts)
        order = np.argsort(point_ids, kind='stable')
        keys, starts = np.unique(point_ids[order], return_index=True)
        locks = {}
        for key, rows in zip(keys, np.split(order, starts[1:])):
            if key not in guides:
                raise ValueError(f'Missing authored macro guide for lock {key}')
            guide = np.array(guides[key], dtype=np.float64, copy=True)
            knots = _arc(guide)
            frame = _frames(guide, (root_normals or {}).get(key))
            ref, axes = _stations(guide, knots, frame, u[rows])
            rest = np.einsum('nij,nj->ni', axes, points[rows] - ref)
            locks[int(key)] = _Lock(guide, knots, (frame[0][0], frame[1][0]), rows, u[rows], rest)
        return cls(locks, len(points))

    def deform(self, posed_guides, *, rest_stations=None, root_normals=None):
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
            result[lock.rows] = center + np.einsum('nij,ni->nj', axes, lock.offsets_local)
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
    """Extract only authored guides. A lock must have exactly one donor."""
    xyz, off = _geometry(data)
    ids = _column(data, 'lock_id', 'CURVE', np.int32)
    flags = _column(data, 'groom_guide', 'CURVE', np.int32)
    guides = {}
    for i in np.flatnonzero(flags == 1):
        key = int(ids[i])
        if key in guides:
            raise ValueError(f'Duplicate guide for lock {key}')
        guides[key] = xyz[off[i]:off[i+1]]
    return guides


def bind_blender(render_obj, guides_obj=None):
    """Use unevaluated data in the groom's local space. Pass posed guides in that same space."""
    if guides_obj is None:
        guides_obj = render_obj['mesh_to_groom_guide_object']
    transform = np.asarray(render_obj.matrix_world.inverted() @ guides_obj.matrix_world)
    guides = {k: p @ transform[:3,:3].T + transform[:3,3] for k,p in macro_guides(guides_obj.data).items()}
    data = render_obj.data
    points, offsets = _geometry(data)
    return ConformalBinding.bind(guides, points, offsets, _column(data, 'lock_id', 'CURVE', np.int32),
        _column(data, 'parent_lock_id', 'CURVE', np.int32), _column(data, 'parent_u', 'CURVE', np.float32),
        _column(data, 'parent_point_u', 'POINT', np.float32))
