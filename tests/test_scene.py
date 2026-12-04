from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from roadworld import physics
from roadworld.engines import _prepare_physics
from roadworld.scene import RoadSurface


def test_contact_height_matches_mesh_diagonal_and_closed_outer_edge(tmp_path):
    np.savez(tmp_path / 'coverage.npz', x_m=[0., 2.], y_m=[0., 1.],
             vertex_z_m=[[0., 1.], [2., 4.]], valid_cells=[[True]])
    road = RoadSurface(tmp_path / 'coverage.npz')
    heights, normals = road.heights([[1.5, .25], [.5, .75], [2., 1.]])
    np.testing.assert_allclose(heights, [2., 1.5, 4.])
    first = np.array([-1., -2., 1.])
    second = np.array([-1.5, -1., 1.])
    np.testing.assert_allclose(normals[:2], [first / np.linalg.norm(first), second / np.linalg.norm(second)])


def test_contact_reports_unknown_outside_supported_triangles(tmp_path: Path):
    np.savez(tmp_path / 'coverage.npz', x_m=[0., 1., 2.], y_m=[0., 1.],
             vertex_z_m=[[0., 0.], [0., 0.], [np.nan, np.nan]], valid_cells=[[True], [False]])
    road = RoadSurface(tmp_path / 'coverage.npz')
    heights, normals = road.heights([[-.01, .5], [.5, -.01], [1.5, .5],
                                     [2.01, .5], [.5, 1.01], [np.nan, .5]])
    assert np.isnan(heights).all()
    assert np.isnan(normals).all()
    heights, normals = road.heights([[1., .5], [1.0001, .5]])
    assert heights[0] == 0 and np.isnan(heights[1])
    np.testing.assert_allclose(normals[0], [0, 0, 1])


def test_physics_uses_the_manifest_coverage_file(tmp_path, monkeypatch):
    np.savez(tmp_path / 'mesh.npz', vertices=[[0, 0, 1], [20, 0, 1], [0, 1, 1]],
             triangles=[[0, 1, 2]])
    for filename, z in [('road_grid.npz', 1.), ('coverage.npz', 9.)]:
        np.savez(tmp_path / filename, x_m=[0., 20.], y_m=[0., 1.],
                 vertex_z_m=[[z, z], [z, z]], valid_cells=[[True]])
    state = {'obstacles': [None], 'wheels': [None] * 4}
    probe = SimpleNamespace(state=lambda: state)
    monkeypatch.setattr(physics, 'PhysXVehicle', lambda *args, **kwargs: nullcontext(probe))
    manifest = {'contact': {'mesh': 'mesh.npz', 'coverage': 'road_grid.npz'},
                'spawn': {'x_m': 2., 'y_m': .5, 'yaw_rad': 0.}}

    _, height_at, _, _, _ = _prepare_physics(tmp_path, manifest)

    assert height_at(2., .5) == 1.
