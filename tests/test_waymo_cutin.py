"""Registration and coordinate contracts without any recorded assets or GPU."""

import math
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from roadworld.esmini_runtime import EsminiRuntime
from roadworld.scene import RoadSurface
from tools.verify_waymo_cutin import EDGES, export_road, fit_edges, intersect


def plane(tmp_path):
    path = tmp_path / "coverage.npz"
    np.savez(path, x_m=[0., 100.], y_m=[-4., 8.], vertex_z_m=np.zeros((2, 2)), valid_cells=[[True]])
    return RoadSurface(path)


def test_front_ray_requires_supported_intersection(tmp_path):
    surface = plane(tmp_path)
    # Optical +Z is forward, +Y points down. A mark 20 px below the
    # principal point with f=100 and a 2 m camera hits the road 10 m ahead.
    camera = dict(K=[[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]],
                  distortion_k1_k2_p1_p2_k3=[0.] * 5,
                  world_from_camera=[[[0., 0., 1., 0.], [-1., 0., 0., 0.],
                                      [0., -1., 0., 2.], [0., 0., 0., 1.]]])
    np.testing.assert_allclose(intersect(surface, camera, 0, [40, 70]), [10., 1., 0.], atol=1e-9)
    assert intersect(surface, camera, 0, [40, 51]) is None
    surface.valid[:] = False
    assert intersect(surface, camera, 0, [40, 70]) is None


def test_fit_and_export_exclude_check_marks_and_unknowns(tmp_path):
    rows = [dict(group="fit", edge=e, xyz_m=[x, y + .01 * x, 0.])
            for e, y in zip(EDGES, [5., 2., -1.5]) for x in [12., 72.]]
    rows.extend([dict(group="check", edge="divider", xyz_m=[20., 99., 0.]),
                 dict(group="fit", edge="right", xyz_m=None)])
    heading, edges = fit_edges(rows)
    assert math.tan(heading) == pytest.approx(.01)
    assert edges["divider"] == pytest.approx(2.)
    path = tmp_path / "road.xodr"
    export_road(dict(heading_rad=heading, intercepts_m=edges), plane(tmp_path), path)
    lanes = ET.parse(path).findall(".//right/lane")
    assert [lane.get("id") for lane in lanes] == ["-1", "-2"]
    np.testing.assert_allclose([float(lane.find("width").get("a")) for lane in lanes],
                               np.array([3., 3.5]) * math.cos(heading))
    with pytest.raises(ValueError):
        fit_edges(rows[:4])


def test_attitude_override_is_opt_in_and_external_only():
    calls = []
    runtime = object.__new__(EsminiRuntime)
    runtime.state = lambda _: SimpleNamespace(controller=1)
    runtime.library = SimpleNamespace(
        SE_ReportObjectPosXYH=lambda *args: calls.append(args) or 0,
        SE_ReportObjectPosMode=lambda *args: calls.append(args) or 0,
        SE_ReportObjectSpeed=lambda *args: calls.append(args) or 0)
    runtime.report_external_ego(2, 3., 4., .5, 6.)
    runtime.report_external_ego(2, 3., 4., .5, 6., pitch_roll=(.1, .2))
    assert calls == [(2, 3., 4., .5), (2, 6.), (2, 3., 4., 0., .5, .1, .2, 0x3337), (2, 6.)]
    runtime.state = lambda _: SimpleNamespace(controller=0)
    with pytest.raises(ValueError):
        runtime.report_external_ego(3, 3., 4., .5, 6., pitch_roll=(.1, .2))
    assert len(calls) == 4
