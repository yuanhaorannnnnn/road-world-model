"""Opt-in travel and IDM. No private assets, camera or GPU."""

from copy import deepcopy
import json
from math import cos, hypot, pi
from types import SimpleNamespace

import numpy as np
import pytest

from roadworld.bench_audit import audit, decision_limit, validate_motion
from roadworld.bench_plan import SCHEMA, normalize, reference, relocate, schedule
from roadworld.bench_store import Store
from roadworld.benchmark import Experiment
from roadworld.engines import open_dynamics
from roadworld.future_export import restore
from roadworld.future_inputs import digest
from roadworld.futures import Futures
from roadworld.protocol import RequestError
from roadworld.route import ReferenceRoute
from roadworld.scene_text import describe, interpret
from roadworld.traffic import Traffic, _following, default_plan, document, entry, placement
from roadworld.traffic_api import handle
from roadworld.traffic_motion import TravelPath, align, follow, idm_acceleration
from roadworld.worlds import World, read_package
from tools.build_point_world import build
from tools.build_sample_world import curve, sample


def pose(x=0, y=0, yaw=0):
    return dict(x_m=x, y_m=y, yaw_rad=yaw)


def driver(**params):
    raw = dict(id=1, behavior="idm", pose=pose(), speed_mps=20.0, initial_mps=10.0)
    raw.update(params)
    return entry(raw, 2.0)


def boxes(gap=16.0):
    return {1: (0.0, 0.0, 0.0, 4.3, 1.76), 2: (gap + 4.3, 0.0, 0.0, 4.3, 1.76)}


def bend(sign=1):
    theta = np.arange(-40, 121) / 100.0
    radius = 25.0
    xyz = np.column_stack((radius * np.sin(theta), sign * radius * (1 - np.cos(theta)), np.zeros(theta.size)))
    return ReferenceRoute(xyz, (0.0, 0.0))


def test_same_gap_different_closure_and_same_speed_different_gaps():
    a, b = driver(), boxes()
    old = _following(driver(behavior="yield"), b[1], b, 10.0, 0.01)
    assert old[0] == pytest.approx(10.0)
    stopped = follow(a, b, {1: 10.0, 2: 0.0}, 0.01)
    matched = follow(a, b, {1: 10.0, 2: 10.0}, 0.01)
    distant = follow(a, boxes(32), {1: 10.0, 2: 10.0}, 0.01)
    assert stopped[1:3] == matched[1:3] == (2, 16.0)
    assert stopped[0] == pytest.approx(10.0 - 0.045)
    assert matched[0] == pytest.approx(10.0 - 0.001375)
    assert stopped[0] < matched[0] < distant[0]
    assert distant[2] == pytest.approx(32.0)


@pytest.mark.parametrize("sign", [1, -1])
def test_same_curve_leader_is_not_an_adjacent_or_opposite_car(sign):
    a = driver(path="route")
    path = TravelPath(a, bend(sign))
    r = path.route
    b = boxes()
    b[2] = (*r.at(r.s[100]), 4.3, 1.76)
    # Nearest by station, but laterally separate. A third car is oncoming.
    b[3] = (*r.at(6, 3.5 * sign), 4.3, 1.76)
    x, y, yaw = r.at(8.0)
    b[4] = (x, y, yaw + pi, 4.3, 1.76)
    speeds = {1: 10.0, 2: 4.0, 3: 0.0, 4: 8.0}
    assert _following(driver(behavior="yield"), b[1], {1: b[1], 2: b[2]}, 10.0, 0.01)[1] is None
    assert follow(a, b, speeds, 0.01)[1] is None
    result = follow(a, b, speeds, 0.01, path)
    assert result[1] == 2
    assert result[2] == pytest.approx(r.s[100] - 4.3)
    assert follow(a, dict(reversed(list(b.items()))), speeds, 0.01, path) == result
    del b[2]
    assert follow(a, b, speeds, 0.01, path)[1] is None


def test_half_step_stop_and_clipping_do_not_reverse_or_coast():
    a = driver()
    v, _, gap, dx = follow(a, boxes(0.5), {1: 0.01, 2: 0.0}, 0.01)
    assert v == 0 and gap == pytest.approx(0.5)
    assert dx == pytest.approx(0.01**2 / (2 * 4.5))
    assert follow(a, boxes(0.5), {1: 0.0, 2: 0.0}, 0.01)[3] == 0.0
    assert follow(a, boxes(0), {1: 0.0, 2: 0.0}, 0.01)[0] == 0.0
    assert idm_acceleration(a, 10.0, -1.0, 0.0) == -4.5
    assert idm_acceleration(a, 0.0, None, None) == 2.2
    assert idm_acceleration(driver(speed_mps=1e-300), 20.0, None, None) == -4.5
    tiny = driver(speed_mps=0.001)
    vehicle = {1: boxes()[1]}
    bounded = follow(tiny, vehicle, {1: 0.0}, 0.01)
    assert bounded[0] == 0.001 and bounded[3] == pytest.approx(0.001 * 0.01 - 0.001**2 / 4.4)
    assert follow(tiny, vehicle, {1: 10.0}, 0.01)[0] == pytest.approx(9.955)
    assert idm_acceleration(a, 1.0, 1e-300, 2.0) == -4.5
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            idm_acceleration(a, 10.0, value, 3.0)
        with pytest.raises(RequestError):
            driver(initial_mps=value)


def test_leader_tie_break_is_stable_and_lower_id_wins():
    b = boxes()
    b[8] = b[2]
    assert follow(driver(), dict(reversed(list(b.items()))), {1: 10.0, 2: 8.0, 8: 1.0}, 0.01)[1] == 2


@pytest.mark.parametrize(
    "bad",
    [
        dict(speed_mps=0),
        dict(path="auto"),
        dict(path=None),
        dict(path="route", behavior="yield"),
        dict(path="route", behavior="parked"),
        dict(keys=[{}]),
        dict(initial_mps=True),
        dict(headway_s=0),
    ],
)
def test_invalid_policy_or_combination(bad):
    with pytest.raises(RequestError):
        driver(**bad)


def test_start_alignment_keeps_world_centre_and_travel_uses_offset_length():
    route = bend()
    x, y, yaw = route.at(6.519, 3.0)
    a = driver(path="route", pose=pose(x, y))
    t = dict(actors=[a])
    with pytest.raises(RequestError, match="方向"):
        TravelPath(a, route)
    changed = align(t, 1, route)
    # A smooth heading need not be normal to the nearest polyline segment.
    # Alignment must use the actual projected XY, not the source station.
    foot = route.project((x, y))
    assert foot.heading != yaw
    assert changed["after"]["yaw_rad"] == foot.heading
    assert changed["before"] == pose(x, y)
    p = TravelPath(a, route)
    assert p.position(0.0)[:2] == (x, y)
    points = [p.position(i / 100.0)[:2] for i in range(501)]
    # Chording a 0.01 rad bend can only shorten a sample; the sagitta for
    # the 25 m reference radius bounds the offset approximation in this arc.
    measured = sum(hypot(v[0] - u[0], v[1] - u[1]) for u, v in zip(points, points[1:]))
    assert 5 * cos(0.005) <= measured <= 5.0
    assert p.station(5.0) - p.station(0.0) > 5.0
    assert abs(route.project(points[-1]).offset - foot.offset) <= 25 * (1 - cos(0.005))


def test_missing_reference_turnaround_ambiguous_and_endpoint_rejected():
    t = dict(actors=[driver(path="route", pose=pose(2, 1))])
    with pytest.raises(RequestError, match="没有"):
        align(t, 1, None)
    hairpin = ReferenceRoute([(0, 0, 0), (6, 0, 0), (6, 2, 0), (0, 2, 0)], (0, 0))
    with pytest.raises(RequestError, match="唯一"):
        align(t, 1, hairpin)
    t["actors"][0]["pose"] = pose(-1.0, 0.0)
    with pytest.raises(RequestError, match="超出"):
        align(t, 1, hairpin)
    with pytest.raises(RequestError):
        align(t, True, hairpin)


def test_route_rejection_has_no_partial_targets_or_program_state():
    route = ReferenceRoute([(0, 0, 0), (20, 0, 0)], (0, 0))
    sequence = dict(
        id=1,
        behavior="sequence",
        path="route",
        pose=pose(9.0),
        speed_mps=3.0,
        events=[
            dict(
                when=[[dict(metric="clock", value=0)]],
                action=dict(kind="speed", speed_mps=0.0, duration_s=0.1),
            )
        ],
    )
    last = dict(id=3, behavior="cruise", path="route", pose=pose(19.99), speed_mps=2.0)
    doc = document(dict(schema="roadworld.traffic.v1", duration_s=2, ego=pose(), actors=[sequence, last]))
    _, actors = placement(doc, lambda *args: 0.0, 0.5, route=route)
    model = Traffic(doc, actors, route=route)
    s = SimpleNamespace(
        elapsed_ms=0,
        vehicle=dict(position=(0.0, 0.0), yaw=0.0, bus=dict(longitudinal_speed_mps=0.0)),
        actors={a.id: dict(position=a.position, yaw=0.0) for a in actors},
        engines=SimpleNamespace(height_at=lambda *args: 0.0),
        journal={"events": []},
    )
    model.step(s, 0.01)
    assert s.terminal == "traffic_outside_route"
    assert len(s.journal["events"]) == 1 and s.journal["events"][0]["actor_id"] == 3
    assert model.travel == {1: 0.0, 3: 0.0} and model.programs[1].state()["active"] is None
    brief = dict(stop=s.terminal, events=s.journal["events"])
    assert decision_limit(dict(brief=brief), 0) == 1
    brief["events"][0]["query_time_s"] = 0.02
    with pytest.raises(ValueError):
        decision_limit(dict(brief=brief), 0)
    sequence["events"][0]["action"] = dict(kind="shift", left_m=0.2, duration_s=1.0)
    with pytest.raises(RequestError, match="横移"):
        entry(sequence, 2.0)


@pytest.fixture(scope="module")
def roads(tmp_path_factory):
    root = tmp_path_factory.mktemp("motion")
    bundles = []
    for name, maker in (("slope", sample), ("curve", curve)):
        path = root / name
        build(path, name, name, *maker(), None, dict(dataset="analytic", synthetic=True), follow_route=True)
        bundles.append((read_package(path, None), open_dynamics(path)))
    return bundles


def test_direction_preview_validates_and_does_not_edit_input(roads):
    world, engine = roads[1]
    active = World(world.key, engine.status, engine)
    app = SimpleNamespace(load_dynamics=None, traffic_dir=None)
    scene = default_plan(engine)
    scene["actors"][0]["path"] = "route"
    before = deepcopy(scene)
    req = SimpleNamespace(
        headers=SimpleNamespace(get_content_type=lambda: "application/json"),
        _body=lambda **kwargs: dict(traffic=scene, id=1),
        _json=lambda data: data,
        server=SimpleNamespace(app=app),
    )
    params = dict(world=[world.key], version=[world.version])
    assert handle(req, "GET", [], params, active)["route_available"]
    result = handle(req, "POST", ["align"], params, active)
    assert scene == before and result["route_available"]
    assert result["sha256"] == digest(result["traffic"]) and abs(result["alignment"]["delta_yaw_rad"]) > 0.1
    assert result["alignment"]["before"] == scene["actors"][0]["pose"]
    assert result["alignment"]["after"] == result["traffic"]["actors"][0]["pose"]
    assert "沿参考轨迹" in describe(result["traffic"]["actors"][0], scene["ego"])
    sketch = result["geometry"]
    before_pose = result["alignment"]["before"]
    assert sketch["path_xy_m"][0] == [before_pose["x_m"], before_pose["y_m"]]
    assert 0 < sketch["span_m"] <= 32
    assert 1 < len(sketch["path_xy_m"]) == len(sketch["reference_xy_m"]) <= 65
    # Distances refer to the offset curve, never elapsed time on a speed profile.
    track = TravelPath(result["traffic"]["actors"][0], engine.route)
    d = sketch["span_m"]
    assert sketch["path_xy_m"][-1] == pytest.approx(track.position(d)[:2])
    assert sketch["reference_xy_m"][-1] == pytest.approx(engine.route.at(track.station(d))[:2])


def test_reactive_branch_and_repeat_select_ego_using_same_previous_step(roads):
    world, engine = roads[0]
    scene = default_plan(engine, duration=3)
    rear = scene["actors"][1]
    rear.update(behavior="idm", path="route", initial_mps=1.0)
    scene["actors"] = [rear]
    scene = document(scene)
    align(scene, 3, engine.route)
    trial = Futures.start(world, engine, dict(scene=dict(scenario="traffic", traffic=scene)))
    base = trial.nodes["base"].result
    assert base.frames[1]["actors"]["3"]["leader"] == 2
    assert base.events[0]["type"] == "idm_leader"
    validate_motion(scene, base.frames, base.brief())
    corrupt = deepcopy(base.brief())
    corrupt["events"][0]["gap_m"] += 0.1
    with pytest.raises(ValueError, match="IDM receipts"):
        validate_motion(scene, base.frames, corrupt)
    old = trial.fork(dict(parent="base", action=dict(at_ms=1600, policy="repeat")))
    assert old.proof["same_run"] and old.result.frames == base.frames
    child = trial.fork(dict(parent="base", action=dict(at_ms=1600, policy="brake")))
    change = child.proof["participants"]["3"]["first_pose_difference_ms"]
    assert change > child.proof["first_motion_difference_ms"] > child.proof["effective_ms"]
    assert restore(world, engine, json.loads(json.dumps(trial.plan()))).plan() == trial.plan()
    assert interpret(scene, "#3 时距 1.8 秒")["traffic"]["actors"][0]["headway_s"] == 1.8
    assert interpret(default_plan(engine), "#3 改成 IDM 跟驰")["traffic"]["actors"][1]["behavior"] == "idm"
    given = default_plan(engine)
    given["actors"][1]["initial_mps"] = 1.25
    changed = interpret(given, "#3 改成 IDM 跟驰")["traffic"]
    assert changed["actors"][1]["initial_mps"] == 1.25
    assert interpret(changed, "#3 改成跟驰")["traffic"]["actors"][1]["initial_mps"] == 1.25
    with pytest.raises(RequestError, match="固定方向"):
        interpret(scene, "#3 改为直行")


def test_transfer_and_mirror_revalidate_orientation_and_archive(roads, tmp_path):
    world, engine = roads[0]
    turn, _ = roads[1]
    cat = {world.key: world, turn.key: turn}
    t = default_plan(engine, duration=0.4)
    a = t["actors"][0]
    a.update(path="route", behavior="idm")
    t["actors"] = [a]
    align(t, 1, engine.route)
    plan = normalize(
        dict(
            schema=SCHEMA,
            origin=reference(world),
            traffic=t,
            worlds=[reference(world), reference(turn)],
            mirror=True,
            scan=False,
            repeats=1,
        ),
        cat,
    )
    assert relocate(plan, plan["origin"], True)["actors"][0]["path"] == "route"
    ex = Experiment(plan, cat)
    records = [ex.execute(job) for job in schedule(plan)]
    assert [r["status"] for r in records] == ["completed", "completed", "unsupported", "unsupported"]
    assert all("方向" in r["reason"] for r in records[2:])
    store = Store(tmp_path / "store", plan, cat)
    store.run()
    path = tmp_path / "motion.zip"
    store.archive(path)
    report = audit(path, cat)
    assert report["replayed"] and not report["mismatches"] and report["trials"] == 4


def test_idm_and_program_use_one_completed_sample_regardless_of_actor_order():
    a = driver(initial_mps=10.0)
    lead = dict(
        id=3,
        behavior="sequence",
        pose=pose(20.3),
        speed_mps=10.0,
        events=[
            dict(
                when=[[dict(metric="clock", value=0)]],
                action=dict(kind="speed", speed_mps=0.0, duration_s=0.01),
            )
        ],
    )
    doc = document(dict(schema="roadworld.traffic.v1", duration_s=2, ego=pose(-10.0), actors=[a, lead]))
    _, actors = placement(doc, lambda *args: 0.0, 0.5)
    for ordered in (doc["actors"], list(reversed(doc["actors"]))):
        model = Traffic(dict(doc, actors=ordered), actors)
        goals = {}

        def commit(key, position, yaw):
            goals[key] = position

        s = SimpleNamespace(
            elapsed_ms=0,
            vehicle=dict(position=(-10.0, 0.0), yaw=0.0, bus=dict(longitudinal_speed_mps=0.0)),
            actors={a.id: dict(position=a.position, yaw=0.0) for a in actors},
            front_actor=None,
            engines=SimpleNamespace(height_at=lambda *args: 0.0),
            journal={"events": []},
            physics=SimpleNamespace(set_actor_target=commit),
        )
        model.step(s, 0.01)
        assert model.velocity[1] == pytest.approx(9.998625)
        assert model.velocity[3] == 0.0 and model.leaders[1] == 3
        assert set(goals) == {1, 3}


def test_ambiguous_leader_prevents_motion_even_with_contact():
    r = ReferenceRoute([(0, 0, 0), (30, 0, 0), (30, 6, 0), (0, 6, 0)], (0, 0))
    # The other vehicle projects equally to both sections of this hairpin.
    doc = document(
        dict(schema="roadworld.traffic.v1", duration_s=2, ego=pose(12, 3), actors=[driver(path="route")])
    )
    _, actors = placement(doc, lambda *args: 0.0, 0.5, route=r)
    model = Traffic(doc, actors, route=r)
    s = SimpleNamespace(
        elapsed_ms=0,
        vehicle=dict(position=(12.0, 3.0), yaw=0.0, bus=dict(longitudinal_speed_mps=0.0)),
        actors={a.id: dict(position=a.position, yaw=0.0) for a in actors},
        engines=SimpleNamespace(height_at=lambda *args: 0.0),
        journal={"events": []},
    )
    model.step(s, 0.01)
    assert s.terminal == "traffic_route_ambiguous" and s.journal["events"][0]["reference_id"] == 2
    assert model.travel == {1: 0.0} and model.velocity[1] == 10.0
