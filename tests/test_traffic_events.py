"""Reaction sequences must remain causal, bounded, reproducible and inspectable."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from roadworld.bench_audit import audit, validate_data
from roadworld.bench_plan import SCHEMA, normalize, reference, relocate, schedule
from roadworld.bench_store import Store
from roadworld.engines import open_dynamics
from roadworld.future_export import restore
from roadworld.future_inputs import digest
from roadworld.futures import Futures
from roadworld.protocol import RequestError
from roadworld.scene_text import interpret, describe
from roadworld.traffic import document, default_plan, placement, Traffic
from roadworld.traffic_events import Sequence, read_condition
from roadworld.traffic_review import review
from roadworld.worlds import read_package
from tools.build_point_world import build
from tools.build_sample_world import sample


def rule(metric="clock", value=0.0, who=2, op="gte"):
    if metric in ("clock", "elapsed"):
        return dict(metric=metric, value=value)
    return dict(metric=metric, value=value, op=op, reference=who)


def cue(*terms, duration=0.1, hold=0, shift=None, speed=1.0):
    action = (
        dict(kind="speed", speed_mps=speed, duration_s=duration)
        if shift is None
        else dict(kind="shift", left_m=shift, duration_s=duration)
    )
    return dict(when=[list(terms) or [rule()]], hold_s=hold, action=action)


@pytest.fixture(scope="module")
def road(tmp_path_factory):
    root = tmp_path_factory.mktemp("events") / "road"
    build(root, "road", "Slope", *sample(), None, dict(dataset="analytic", synthetic=True))
    return read_package(root, None), open_dynamics(root)


@pytest.fixture
def plan(road):
    t = default_plan(road[1], duration=3)
    a = t["actors"][0]
    a.update(
        behavior="sequence",
        events=[
            cue(rule("clock", 0.1), rule("speed", 1.2), hold=0.1, duration=0.5),
            cue(rule("elapsed", 0.2), duration=0.5, shift=0.6),
        ],
    )
    t["actors"] = [a]
    return t


def fork(road, t):
    return Futures.start(*road, dict(scene=dict(scenario="traffic", traffic=t)))


def test_early_brake_changes_event_not_rule(road, plan):
    t = document(plan)
    trial = fork(road, t)
    base = trial.nodes["base"].result
    child = trial.fork(dict(parent="base", action=dict(at_ms=100, policy="brake")))
    assert child.proof["effective_ms"] == 130 and child.proof["first_motion_difference_ms"] == 140
    assert base.stop == child.result.stop == "scenario_complete"
    speed, shift = base.brief()["actions"]
    assert speed["status"] == shift["status"] == "completed"
    assert speed["to_mps"] == 1 and speed["groups"][0]["longest_s"] == 0.1
    assert shift["left_m"] == pytest.approx(0.6, abs=1e-4)
    assert shift["started_s"] == pytest.approx(speed["observed_until_s"] + 0.2)
    assert [r["status"] for r in child.result.actions] == ["untriggered", "blocked"]
    assert child.result.actions[0]["groups"][0]["maximum"][1] < 1.2
    assert child.proof["participants"]["1"]["first_pose_difference_ms"] > int(speed["started_s"] * 1000)
    assert trial.scene["traffic"] == t
    # A fork during a hold and during an action must preserve both clocks.
    for index, instant in enumerate(
        (round(speed["started_s"] * 1000) - 50, round(shift["started_s"] * 1000) + 100)
    ):
        parent = trial.fork(dict(parent="base", action=dict(policy="repeat", at_ms=instant)))
        assert parent.proof["same_run"]
    bundle = json.loads(json.dumps(trial.plan()))
    assert restore(*road, bundle).plan() == trial.plan()
    bundle["branches"][0]["expected"]["events"][0]["values"][0] += 0.01
    del bundle["sha256"]
    bundle["sha256"] = digest(bundle)
    with pytest.raises(RequestError):
        restore(*road, bundle)


def test_group_holds_restart_independently_and_ties_use_first_group(plan):
    a = plan["actors"][0]
    events = [cue(rule("speed", 1), hold=0.02)]
    events[0]["when"].append([rule("speed", 1, who=3)])
    a["events"] = events
    p = Sequence(a, 0)
    evidence = []
    for i, (v, w) in enumerate([(2, 0), (2, 0), (0, 2), (2, 2), (2, 2), (2, 2)]):
        p, _ = p.propose(10 * i, 10 * (i + 1), {1: (0, 0)}, {1: 2, 2: v, 3: w}, evidence)
    assert len(evidence) == 1
    assert evidence[0] == dict(
        type="action_trigger",
        actor_id=1,
        event=1,
        action="speed",
        time_s=0.04,
        held_from_s=0.02,
        values=[2],
        group=2,
    )
    p = Sequence(a, 0)
    for i in range(3):
        p, _ = p.propose(i * 10, i * 10 + 10, {1: (0, 0)}, {1: 0, 2: 2, 3: 2}, evidence)
    assert evidence[-1]["group"] == 1


def test_eligibility_releases_immediately_but_no_trigger_on_final_sample(road, plan):
    a = plan["actors"][0]
    a["events"] = [cue(duration=0.01), cue(duration=0.09, speed=2), cue(duration=0.1)]
    plan["duration_s"] = 0.1
    b = fork(road, plan).nodes["base"].result
    assert [e["time_s"] for e in b.events] == [0, 0.01, 0.01, 0.1]
    assert [r["status"] for r in b.actions] == ["completed", "completed", "unobserved"]
    a["events"] = [cue(rule("clock", 0.09), duration=0.1), cue()]
    b = fork(road, plan).nodes["base"].result
    assert b.actions[0]["observed_until_s"] == 0.1
    assert [r["status"] for r in b.actions] == ["interrupted", "blocked"]


def test_reference_and_reversed_iteration_share_pre_step_inputs(road, plan):
    a = plan["actors"][0]
    b = default_plan(road[1])["actors"][1]
    b.update(behavior="sequence", speed_mps=1, events=[cue(rule("speed", 1.01, who=1, op="lte"), speed=2)])
    a["events"] = [cue(duration=0.2)]
    plan["actors"].append(b)
    t = document(plan)
    A = fork(road, plan).nodes["base"].result
    assert A.actions[1]["started_s"] == 0.2
    plan["actors"].reverse()
    B = fork(road, plan).nodes["base"].result
    assert A.brief() == B.brief()
    assert "连续事件" in describe(a, plan["ego"])
    with pytest.raises(RequestError, match="引用"):
        interpret(t, "移除 #1。前方12米放一辆轿车。")
    changed = interpret(t, "#1 匀速直行，速度 3 米每秒。")["traffic"]["actors"][0]
    assert changed["behavior"] == "cruise" and "events" not in changed


def test_dropping_one_target_does_not_partially_fire(road, plan):
    plan["actors"][0]["events"] = [cue()]
    plan["actors"].append(default_plan(road[1])["actors"][1])
    doc = document(plan)
    _, actors = placement(doc, road[1].height_at, 0.55)
    model = Traffic(doc, actors)
    heights = iter([3.0, None])
    s = SimpleNamespace(
        vehicle=dict(position=(0, 0), yaw=0, bus=dict(longitudinal_speed_mps=0)),
        actors={a.id: dict(position=a.position, yaw=0) for a in actors},
        engines=SimpleNamespace(height_at=lambda *args: next(heights)),
        elapsed_ms=0,
        journal={"events": []},
    )
    before = model.programs[1].state()
    model.step(s, 0.01)
    assert s.terminal == "traffic_outside_contact_domain"
    assert [e["type"] for e in s.journal["events"]] == [s.terminal]
    assert model.programs[1].state() == before


@pytest.mark.parametrize(
    "fault",
    [
        lambda e: e.update(hold_s=0.001),
        lambda e: e.update(when=[]),
        lambda e: e.update(when=[[]]),
        lambda e: e.update(when=[[rule()] * 5]),
        lambda e: e.update(when=[[rule()]] * 5),
        lambda e: e.update(when=[[rule("speed", 2, who=True)]]),
        lambda e: e.update(when=[[rule("speed", 2, who=65535)]]),
        lambda e: e.update(when=[[rule("range", 2, who=1)]]),
        lambda e: e.update(when=[[rule("speed", 2, op="lt")]]),
        lambda e: e.update(when=[[rule("clock", 0.005)]]),
        lambda e: e.update(when=[[rule("range", -1)]]),
        lambda e: e.update(when=[[rule("elapsed", float("nan"))]]),
        lambda e: e.update(when=[[{"metric": "script", "value": "test"}]]),
        lambda e: e["action"].update(duration_s=0),
        lambda e: e["action"].update(speed_mps=float("inf")),
        lambda e: e.update(action=cue(shift=12, duration=0.01)["action"]),
        lambda e: e.update(action=cue(shift=0)["action"]),
        lambda e: e.update(action=dict(kind="spawn")),
        lambda e: e.update(until=1),
    ],
)
def test_bad_programs(plan, fault):
    fault(plan["actors"][0]["events"][0])
    with pytest.raises(RequestError):
        document(plan)


def test_shifting_from_rest_and_conflicting_behaviors(plan):
    actor = plan["actors"][0]
    for k, v in (
        ("behavior", "cruise"),
        ("trigger_m", 1),
        ("keys", [{}]),
        ("initial_mps", 1),
        ("events", []),
        ("events", [cue()] * 9),
    ):
        trial = deepcopy(plan)
        trial["actors"][0][k] = v
        with pytest.raises(RequestError):
            document(trial)
    actor["events"][0]["action"]["speed_mps"] = 0
    with pytest.raises(RequestError, match="横移"):
        document(plan)


def test_distances_use_physical_centres_and_fixed_ego_axis():
    def read(t):
        return read_condition(t, 1, 1350, 570, {1: (1, 4), 3: (4, 8)}, {3: 4}, (0, 1))

    assert read(rule("range", 1, 3)) == 5
    assert read(rule("longitudinal", 1, 3)) == -4
    assert read(rule("elapsed", 0)) == 0.78


def test_mirror_export_and_negative_controls(road, plan, tmp_path):
    world, en = road
    plan["duration_s"] = 1.5
    plan["actors"][0]["events"] = [
        cue(rule("longitudinal", 3), rule("range", 50, op="lte"), shift=0.3, duration=0.4)
    ]
    plan.update(variants=[dict(name="对照", action=dict(at_ms=100, policy="brake"))])
    item = normalize(
        dict(
            schema=SCHEMA,
            traffic=plan,
            origin=reference(world),
            worlds=[reference(world)],
            mirror=True,
            scan=False,
            repeats=2,
        ),
        {world.key: world},
    )
    assert relocate(item, item["origin"], True)["actors"][0]["events"][0]["action"]["left_m"] == -0.3
    assert plan["actors"][0]["events"][0]["action"]["left_m"] == 0.3
    store = Store(tmp_path / "series", item, {world.key: world})
    store.run()
    dump = tmp_path / "event.zip"
    store.archive(dump)
    report = audit(dump, {world.key: world})
    assert report["replayed"] and report["trials"] == 8 and not report["mismatches"]
    raw = store.data(0)
    assert raw["brief"]["actions"][0]["left_m"] == pytest.approx(0.3, abs=1e-4)
    assert store.records[0]["actions"][0]["status"] == "completed" and store.records[0]["triggers"] == []
    job = next(iter(schedule(item)))
    bad = deepcopy(raw)
    bad["brief"]["events"][0]["time_s"] = 0.01
    with pytest.raises(ValueError, match="receipts"):
        validate_data(item, job, bad)
    bad = deepcopy(raw)
    bad["brief"]["actions"][0]["left_m"] = -0.3
    with pytest.raises(ValueError, match="action evidence"):
        validate_data(item, job, bad)
    events = deepcopy(raw["brief"]["events"])
    events[0]["values"][0] += 0.1
    with pytest.raises(ValueError, match="receipts"):
        review(item["traffic"], raw["frames"], events)
