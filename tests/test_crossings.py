"""Analytic right/left crossings, unsupported spans, and same-input controls."""

from copy import deepcopy
import json
import math
from types import SimpleNamespace
import numpy as np
import pytest

from roadworld.alignment import assess
from roadworld.crossings import crossing_report
from roadworld.protocol import RequestError


class Surface:
    def heights(self, xy):
        return 2.5, None


def trial(y=(3, 1, -1, 1, 3), angle=0.0, slope=0, check=(1.0, 3.0), bounds=(0.0, 4.0)):
    w = SimpleNamespace(version="v1", key="first", surface=Surface())
    c, s = math.cos(angle), math.sin(angle)

    def point(u, v):
        return [u * c - v * s, u * s + v * c, 2.5]

    marks = []
    for group, stations in (("fit", bounds), ("check", check)):
        for j, x in enumerate(stations):
            at = slope * x + (0 if group == "fit" else 0.2 * math.hypot(1, slope))
            marks.append(dict(group=group, frame=group + str(j), edge="e", xyz_m=point(x, at)))
    doc = assess(marks, dict(x_m=0.0, y_m=0.0, yaw_rad=angle), shift_m=0.5)
    doc.update(world=w.key, version=w.version)
    rows = [
        dict(t=i * 0.01, ego=point(i, 4 + slope * i), npc=point(i, v + slope * i)) for i, v in enumerate(y)
    ]
    other = [dict(f, npc=f["ego"]) for f in rows]
    report = dict(
        world=w.key,
        version=w.version,
        kind="local",
        schema="roadworld.comparison.v1",
        dt=0.01,
        inputs=dict(duration_s=rows[-1]["t"]),
        runs={
            k: dict(frames=v, termination="scenario_complete")
            for k, v in (("approach", rows), ("early_brake", other))
        },
    )
    return w, report, doc


def read(w, report, alignment):
    return crossing_report(w, report, alignment)["lines"]["e"]["cases"]


@pytest.mark.parametrize("angle,slope", [(0.0, 0.0), (0.57, 0.2), (math.pi / 2, -0.23)])
def test_signed_residuals_use_interpolated_holdout_and_do_not_modify_trial(angle, slope):
    args = trial(angle=angle, slope=slope)
    original = deepcopy(args[1:])
    result = read(*args)
    controls = result["approach"]["npc"]
    assert all(not r["crossings"] for r in result["early_brake"]["npc"].values())
    assert args[1:] == original
    for label, delta in (("original", 0), ("left", 0.5), ("right", -0.5)):
        first, last = controls[label]["crossings"]
        assert first["direction"] == "towards_right" and last["direction"] == "towards_left"
        assert first["time_s"] == pytest.approx((1.5 - 0.5 * delta * math.hypot(1, slope)) * 0.01)
        assert first["indices"] == [1, 2]
        assert last["reference"]["indices"] == [2, 3]
        assert last["reference"]["span_m"] == pytest.approx(2)
        assert last["reference"]["normal_residual_m"] == pytest.approx(delta - 0.2)
    assert not result["approach"]["ego"]["original"]["crossings"]


def test_boundary_touch_and_plateau_are_not_two_switches():
    data = read(*trial((1, 0, 0, -1, -2)))["approach"]["npc"]["original"]
    assert data["exact_on_line"] == [[1, 2]] and not data["crossings"]


@pytest.mark.parametrize(
    "check,reason",
    [((), "no_checks"), ((0.0, 0.5), "outside_check_span"), ((1.0, 1.0, 3.0), "ambiguous_checks")],
)
def test_missing_witness_is_reported_instead_of_extrapolating(check, reason):
    report = read(*trial(check=check))
    hit = report["approach"]["npc"]["original"]["crossings"][0]
    assert hit["reference"] == dict(status=reason)


def test_unknown_pavement_and_unsupported_endpoints():
    w, report, lines = trial(bounds=(1.8, 4))
    row = read(w, report, lines)["approach"]["npc"]["original"]
    assert row["fit_ranges"] == [[2, 4]]
    assert row["excluded"] == [dict(indices=[1, 2], reason="outside_fit_span")]
    w.surface.heights = lambda p: (np.nan, None)
    row = read(w, report, lines)["approach"]["npc"]["original"]
    assert row["excluded"][-1]["reason"] == "no_surface" and not row["crossings"]


def test_shift_also_moves_the_end_of_a_sloped_fit():
    w, report, lines = trial(slope=1, bounds=(0.9, 2.1), check=(1, 2))
    tests = read(w, report, lines)["approach"]["npc"]
    assert tests["original"]["fit_samples"] == 2
    assert tests["left"]["fit_samples"] == tests["right"]["fit_samples"] == 1


def test_changed_xy_even_on_nonintersecting_car_or_different_version_are_detected():
    w, report, lines = trial()
    baseline = crossing_report(w, report, lines)
    # Numeric values written by JSON.stringify may move between double and int.
    exported = json.loads(json.dumps(lines), parse_int=float)
    assert crossing_report(w, report, exported) == baseline
    report["runs"]["early_brake"]["frames"][-1]["ego"][1] += 0.01
    changed = crossing_report(w, report, lines)
    assert changed["trajectory_xy_sha256"] != baseline["trajectory_xy_sha256"]
    assert changed["lines"] == baseline["lines"]
    with pytest.raises(RequestError):
        crossing_report(w, report, dict(lines, version="original"))
    with pytest.raises(RequestError):
        crossing_report(w, report, None)
    report["runs"]["approach"]["frames"].pop(1)
    with pytest.raises(RequestError):
        crossing_report(w, report, lines)
