"""Geometry contracts for the Smart UV rear backing and aperture guards."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
from mesh_to_groom.core import flow_atlas


def rear_grid(depth, owner):
    step = .008
    return flow_atlas.RearExterior(
        (np.arange(depth.shape[1]) - depth.shape[1]//2)*step,
        .024 - np.arange(depth.shape[0])*step, depth, owner, step, np.eye(3))


def test_connected_sheet_and_separate_locks():
    x = np.full((38, 42), -.28)
    owners = np.zeros(x.shape, dtype=int)
    x[:, 20:22], owners[:, 20:22] = np.nan, -1
    rear = rear_grid(x, owners)
    tracks, broad = flow_atlas._sheet_tracks(rear, .22)
    assert len(tracks) == 2 and broad > .95
    assert all(all(b <= 20 or a >= 22 for _, a, b in t) for t in tracks)
    assert np.isnan(rear.depth(np.array([0., -.006, -.128])))
    assert np.isclose(rear.depth(np.array([0., -.043, -.128])), -.28)

    # Overlapping silhouettes are not a continuous sheet at a depth jump.
    thin = np.tile(-.26 - .09*(np.arange(42)//5 % 2), (38, 1))
    rear = rear_grid(thin, np.zeros(x.shape, dtype=int))
    tracks, broad = flow_atlas._sheet_tracks(rear, .22)
    assert not tracks and broad == 0.
    assert np.isnan(rear.depth(np.array([0., -.010, -.128])))


def test_opening_guards():
    rear = rear_grid(np.full((51, 48), -.28), np.zeros((51, 48), int))
    front = np.full_like(rear.x, -.24)
    tree = BVHTree.FromPolygons([(-.24, -.2, -.42), (-.24, .2, -.42),
                                 (-.24, .2, .16), (-.24, -.2, .16)], [(0, 1, 2, 3)])
    analysis = SimpleNamespace(crown_relief=SimpleNamespace(half_width=.22), hair_tree=tree, cavity_tree=None)
    path = np.zeros((2, 40, 3))
    path[..., 2] = np.linspace(.14, -.29, 40)
    path[..., 0] = np.array((-.235, .065))[:, None]
    pins = path[:, 0].copy()
    assert flow_atlas.opening_span_clear(path, analysis, rear, front).tolist() == [True, False]
    trimmed = flow_atlas.trim_opening_ends(path, analysis, rear, front)
    assert trimmed.tolist() == [False, True]
    assert np.array_equal(path[:, 0], pins)
    assert np.isclose(path[0, -1, 2], -.29) and path[1, -1, 2] > -.09
    assert flow_atlas.opening_span_clear(path, analysis, rear, front).all()

    lead = np.column_stack((np.full(40, -.13), np.zeros(40), np.linspace(.12, -.29, 40)))[None]
    root = lead[:, 0].copy()
    assert not flow_atlas.rear_opening_clear(lead, rear, analysis, True).any()
    assert flow_atlas.wrap_rear_opening(lead, rear, analysis).all()
    assert flow_atlas.rear_opening_clear(lead, rear, analysis, True).all()
    assert np.array_equal(lead[:, 0], root)
    assert lead[0, -1, 0] < -.24


if __name__ == "__main__":
    test_connected_sheet_and_separate_locks()
    test_opening_guards()
    print("Smart UV backing and aperture contracts passed")
