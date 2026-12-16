from pathlib import Path
from types import SimpleNamespace

import numpy as np

from roadworld import physx_adapter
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


def test_scalar_height_matches_batch_at_vertices_diagonals_and_hole_boundaries(tmp_path):
    rng = np.random.default_rng(20261214)
    x, y = np.array([-8.25, -1.3, 1., 2.5]), np.array([4., 4.25, 5., 7.2, 11.])
    valid = np.array([[True, True, False, True], [True, False, False, False], [False, False, True, True]])

    def samples(axis):
        return np.concatenate((axis, np.nextafter(axis, -np.inf), np.nextafter(axis, np.inf),
                               (axis[1:] + axis[:-1]) / 2))

    xx, yy = np.meshgrid(samples(x), samples(y))
    points = np.vstack((np.column_stack((xx.ravel(), yy.ravel())),
                        rng.uniform([-8.25, 4.], [2.5, 11.], size=(500, 2))))
    for dtype in (np.float32, np.float64):
        z = rng.normal(size=(len(x), len(y))).astype(dtype)
        np.savez(tmp_path / 'grid.npz', x_m=x, y_m=y, vertex_z_m=z, valid_cells=valid)
        grid = RoadSurface(tmp_path / 'grid.npz')
        expected = grid.heights(points)[0]
        actual = np.array([grid.height_at(*p) for p in points], dtype=np.float64)
        assert np.array_equal(expected, actual, equal_nan=True)
        assert grid.height_at(np.nan, y[0]) is grid.height_at(x[-1], np.inf) is None


def test_physics_uses_the_manifest_coverage_file(tmp_path, monkeypatch):
    np.savez(tmp_path / 'mesh.npz', vertices=[[0, 0, 1], [20, 0, 1], [0, 1, 1]],
             triangles=[[0, 1, 2]])
    for filename, z in [('road_grid.npz', 1.), ('coverage.npz', 9.)]:
        np.savez(tmp_path / filename, x_m=[0., 20.], y_m=[0., 1.],
                 vertex_z_m=[[z, z], [z, z]], valid_cells=[[True]])
    state = SimpleNamespace(validate=lambda: None)
    probe = SimpleNamespace(state=lambda: state, close=lambda: None)
    monkeypatch.setattr(physx_adapter, 'PhysXSimulator', lambda *args, **kwargs: probe)
    manifest = {'contact': {'mesh': 'mesh.npz', 'coverage': 'road_grid.npz'},
                'spawn': {'x_m': 2., 'y_m': .5, 'yaw_rad': 0.}}

    _, height_at, _, _, _ = _prepare_physics(tmp_path, manifest)

    assert height_at(2., .5) == 1.
