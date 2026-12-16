"""Counterfactuals must replay into the same state, even inside a control interval."""

from copy import deepcopy
from dataclasses import replace
from io import BytesIO
import json
from zipfile import ZipFile

import pytest

from roadworld.engines import open_engines
from roadworld.future_export import archive, restore
from roadworld.future_inputs import digest, intervention
from roadworld.futures import Futures
from roadworld.protocol import RequestError
from roadworld.replay import compare
from roadworld.runtime import Session
from roadworld.worlds import World
from tools.build_point_world import build
from tools.build_sample_world import sample


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("futures") / "north"
    build(root, "north", "North", *sample(), None, dict(dataset="sample", synthetic=True))
    engines, status = open_engines(root, None, None, 192, 12)
    assert engines, status.get("error")
    return World("north", status, engines)


@pytest.fixture(scope="module")
def history(world):
    m = world.proposed()
    report = compare(world, dict(maneuver=m))
    lab = Futures.from_replay(world, world.engines, report)
    brake = lab.fork(dict(parent="base", action=dict(at_ms=2500, policy="brake")))
    late = lab.fork(dict(parent="base", action=dict(at_ms=2510, policy="brake")))
    return report, lab, brake, late


def test_intervention_timing(history):
    report, lab, brake, late = history
    assert lab.nodes["base"].result.trajectory == report["runs"]["approach"]["trajectory_sha256"]
    assert brake.result.trajectory == report["runs"]["early_brake"]["trajectory_sha256"]
    assert brake.proof["sample_count"] == 251 and late.proof["sample_count"] == 252
    assert (
        brake.proof["command_ms"],
        brake.proof["effective_ms"],
        brake.proof["first_motion_difference_ms"],
    ) == (2500, 2530, 2540)
    assert (
        late.proof["command_ms"],
        late.proof["effective_ms"],
        late.proof["first_motion_difference_ms"],
    ) == (2550, 2580, 2590)
    assert brake.result.frames[:254] == lab.nodes["base"].result.frames[:254]
    assert not any(v["type"] == "cutin_trigger" for v in brake.result.events)


def test_replay_is_unchanged_and_auditable(history, world):
    _, lab, brake, _ = history
    copy = restore(world, world.engines, json.loads(json.dumps(lab.plan())))
    repeated = copy.fork(dict(parent=brake.key, action=dict(at_ms=2610, policy="repeat")))
    assert repeated.proof["same_run"] and repeated.proof["first_motion_difference_ms"] is None
    nested = copy.fork(dict(parent=repeated.key, action=dict(at_ms=3050, policy="left")))
    assert nested.proof["effective_ms"] == 3080
    assert nested.result.proof(3050) == brake.result.proof(3050)
    assert copy.nodes[brake.key].result.brief() == brake.result.brief()
    with ZipFile(BytesIO(archive(copy))) as z:
        assert json.loads(z.read("plan.json")) == json.loads(json.dumps(copy.plan()))
        assert json.loads(z.read(nested.key + "/trajectory.json"))[-1]["t"] == nested.result.end_ms / 1000
    with pytest.raises(RequestError):
        copy.fork(dict(parent=nested.key, action=dict(at_ms=2550, policy="right")))
    with pytest.raises(RequestError):
        copy.camera(brake.key, brake.result.end_ms + 10, "cockpit")
    with pytest.raises(RequestError):
        copy.fork(dict(parent="base", action=dict(at_ms=13990, policy="brake")))


@pytest.mark.parametrize(
    "key,value",
    [("policy", "custom:import"), ("level", 2), ("at_ms", 1), ("at_ms", True), ("hold_ms", 23), ("foo", 0)],
)
def test_invalid_interventions(key, value):
    with pytest.raises(RequestError):
        intervention({"policy": "brake", key: value})


def test_tampered_inputs_and_results(history, world):
    _, lab, brake, _ = history
    packet = deepcopy(lab.plan())
    packet["scene"]["duration_ms"] = 9000
    with pytest.raises(RequestError, match="摘要"):
        restore(world, world.engines, packet)
    packet = deepcopy(lab.plan())
    packet.pop("sha256")
    packet["branches"][0]["expected"]["trajectory_sha256"] = "f" * 64
    packet["sha256"] = digest(packet)
    with pytest.raises(RequestError, match="复跑"):
        restore(world, world.engines, packet)
    original = brake.result.hashes[250]
    try:
        brake.result.hashes[250] = b"tampered"
        with pytest.raises(RequestError, match="分叉"):
            lab.fork(dict(parent=brake.key, action=dict(at_ms=2520, policy="brake")))
    finally:
        brake.result.hashes[250] = original


@pytest.mark.parametrize("sync", [False, True])
def test_paused_live_history_and_delayed_scan(world, sync):
    s = Session(world.engines, "straight", view="chase", synchronous_mode=sync)
    try:
        for i in range(3):
            s.advance(dict(control=dict(throttle=0.38)))
        s.advance(dict(control=dict(brake=0.55), available_time_s=s.elapsed_ms / 1000 + 0.28))
        moment = s.elapsed_ms
        opts = dict(run_id=s.run_id, tick=s.tick, future_ms=1800)
        with pytest.raises(RequestError):
            Futures.from_session(world, s, dict(opts, run_id="stale"))
        before = digest(s.trace())
        lab = Futures.from_session(world, s, opts)
        node = lab.nodes["base"]
        # A held input must not advance the previous command's availability.
        assert (
            node.result.inputs[3]["effective_time_s"] == node.result.inputs[3]["scheduled_effective_time_s"]
        )
        assert len(node.result.inputs) == 4
        assert node.result.verification["until_ms"] == moment
        scan = lab.fork(dict(parent="base", action=dict(at_ms=moment, policy="scan")))
        assert scan.proof["inherited"] and scan.result.scans[0]["compared_to_live"]
        assert all(r["sample_end_ms"] + 30 == r["delivery_ms"] <= r["decision_ms"] for r in scan.result.scans)
        plan = json.loads(json.dumps(lab.plan()))
        assert restore(world, s.engines, plan).plan()["sha256"] == plan["sha256"]
        assert digest(s.trace()) == before
        s.journal["commands"].dropped = 1
        with pytest.raises(RequestError, match="截断"):
            Futures.from_session(world, s, opts)
    finally:
        s.close()


def test_external_controller_not_restarted(world):
    calls = []

    def make():
        calls.append(1)
        return lambda obs: dict(throttle=0.36)

    s = Session(replace(world.engines, controller="closed", controller_factory=make), "solo", "cockpit")
    try:
        s.advance(dict(steps=5))
        lab = Futures.from_session(world, s, dict(run_id=s.run_id, tick=s.tick, future_ms=500))
        assert lab.nodes["base"].result.verification
        assert len(calls) == 1
        assert lab.get("base").result.frames[-1]["npc"] is None
        img, info = lab.camera("base", 330, "chase")
        assert img.startswith(b"\xff\xd8") and info["time_ms"] == 330
    finally:
        s.close()
