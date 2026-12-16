"""Station-based scenarios must not fall back to heading or silently extend the route."""

from dataclasses import replace
import math

import pytest

from roadworld.engines import open_engines
from roadworld.maneuver import DEFAULTS, maneuver_document
from roadworld.protocol import RequestError
from roadworld.replay import compare, ComparisonStopped
from roadworld.route import ReferenceRoute
from roadworld.worlds import World
from tools.build_point_world import build
from tools.build_sample_world import curve


def test_project_and_offset_use_arc_length_in_the_horizontal_plane():
    path = ReferenceRoute([[0, 0, 1], [0, 10, 11], [0, 15, 19]], [0, 3])
    assert path.end == 12
    assert path.at(9, 2) == pytest.approx((-2, 12, math.pi / 2))
    foot = path.project((1.2, 14, -100))
    assert foot.station == 11 and foot.offset == pytest.approx(-1.2)
    assert path.at(12.1) is None and path.project([0, 15.1]) is None
    assert path.document()["vertices"][0] == pytest.approx([-3, 0, 0, math.pi / 2])
    assert maneuver_document({"path": "heading"}) == DEFAULTS
    with pytest.raises(RequestError):
        maneuver_document({"path": "lane"})


@pytest.mark.parametrize(
    "xyz",
    [
        [[0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [1, 1, 0], [0, 0, 0]],
        [[0, 0, 0], [2, 2, 0], [2, 0, 0], [0, 2, 0]],
        [[0, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0], [1, 0, 0]],
    ],
)
def test_duplicate_crossed_and_reversed_references_are_not_lane_maps(xyz):
    with pytest.raises(ValueError):
        ReferenceRoute(xyz, [0, 0])


def test_sparse_segments_do_not_allocate_the_area_of_their_bounding_boxes():
    diagonal = ReferenceRoute([[0, 0, 0], [100000.0, 100000.0, 0]], [0, 0])
    assert diagonal.end == pytest.approx(math.hypot(100000.0, 100000.0))
    with pytest.raises(ValueError, match="self-intersecting"):
        ReferenceRoute([[0, 0, 0], [100000.0, 100000.0, 0], [0, 100000.0, 0], [100000.0, 0, 0]], [0, 0])
    with pytest.raises(ValueError, match="origin"):
        ReferenceRoute([[0, 0, 0], [2, 1, 0]], [math.nan, 0])


def test_circular_world_has_a_distinct_route_reference_and_no_extrapolation(tmp_path):
    package = tmp_path / "curve"
    build(package, "curve", "Curve", *curve(), None, dict(dataset="test", synthetic=True), follow_route=True)
    engines, status = open_engines(package, None, None, 320, 12)
    world = World("curve", status, engines)
    assert status["ready"] and world.proposed()["path"] == "route"
    doc = world.proposed()
    report = compare(world, {"maneuver": doc})
    assert report["gap_basis"] == "route_centers"
    a, b = report["runs"].values()
    trigger = next(e for e in a["events"] if e["type"] == "cutin_trigger")
    assert trigger["route_center_gap_m"] < 16
    assert not any(e["type"] == "cutin_trigger" for e in b["events"])
    for run in (a, b):
        for frame in run["frames"]:
            assert frame["gap"] == pytest.approx(frame["npc_station_m"] - frame["ego_station_m"])
    assert a["frames"][-1]["npc_station_m"] == pytest.approx(76, abs=0.01)
    assert abs(a["frames"][-1]["npc_offset_m"]) < 0.01
    assert b["frames"][-1]["npc_offset_m"] == pytest.approx(doc["offset_m"], abs=0.01)
    assert max(abs(f["ego_offset_m"]) for f in a["frames"]) < 1.0
    with pytest.raises(ComparisonStopped) as off_course:
        compare(world, {"maneuver": {**doc, "path": "heading"}})
    assert off_course.value.report["termination"] == "lead_outside_contact_domain"
    with pytest.raises(ComparisonStopped) as beyond:
        compare(world, {"maneuver": {**doc, "duration_s": 28.0}})
    end = beyond.value.report["runs"]["approach"]["events"][-1]
    assert end["type"] == "reference_exhausted" and end["station_m"] > end["end_m"]
    assert end["station_m"] - end["end_m"] < 0.041
    without = World("curve", status, replace(engines, route=None))
    with pytest.raises(RequestError, match="参考轨迹"):
        compare(without, {"maneuver": doc})
