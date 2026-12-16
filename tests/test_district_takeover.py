"""Local deterministic dynamics stub, real Session queue and decision timing."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from roadworld.path_driver import PathDriver
from roadworld.protocol import RequestError, WorldState
from roadworld.route import ReferenceRoute
from roadworld.runtime import Engines, Session
from roadworld.takeover import Takeover, action, reproduce, same_record
from roadworld.traversal import checkpoints, decision, initialise, sample


class FlatRoad:
    def __init__(self, actors, *, ego_pose):
        assert not actors
        self.x = ego_pose[0][0]
        self.tick = 0
        self.closed = False
        self.missing = None

    def state(self):
        tire = dict(position=[self.x, .85, .3], orientation=[0., 0., 0., 1.],
                    query_hit=self.tick != self.missing, contact=True)
        bus = dict(speed_mps=0., longitudinal_speed_mps=0., yaw_rate_rad_s=0.,
                   front_steer_rad=0., gear="forward", throttle=0.)
        car = dict(position=[self.x, 0., .64], orientation=[0., 0., 0., 1.],
                   wheels=[deepcopy(tire) for _ in range(4)], bus=bus, chassis_contacts=[])
        return WorldState(car, {})

    def step(self, control, dt):
        assert not self.closed
        self.tick += 1
        self.x += (control.throttle - control.brake*.4)*dt
        return self.state()

    def close(self):
        self.closed = True


def recording():
    created = []

    def create(*args, **kwargs):
        car = FlatRoad(*args, **kwargs)
        created.append(car)
        return car

    route = ReferenceRoute([[0., 0., 0.], [35., 0., 0.], [58., 0., 0.]], (0., 0.))
    test = Engines(create, lambda x, y: 0., None, None,
                   dict(ready=True, road=dict(id="lane", manifest_sha256="f"*64)),
                   (0., 0., .64), None, route=route)
    engine = initialise(test, 0., 50.)
    driver = PathDriver(route, end_m=50., cruise_mps=9.)
    state, wheels, decisions, poses = [], [], [], []

    def on_step(s):
        values, hubs = sample(s)
        state.append(values)
        wheels.append(hubs)

    run = Session(engine, "solo", sensors=False, on_physics_sample=on_step)
    try:
        for tick in range(10):
            status = driver.measure(run.vehicle["position"])
            control = driver.drive(run.vehicle, status)
            decisions.append(decision(run.elapsed_ms, status, control))
            poses.append([run.elapsed_ms/1000., status.metres, state[-1][1], state[-1][2],
                          wheels[-1][1][0], state[-1][12], state[-1][13]])
            if tick < 9:
                run.advance({"control":control})
    finally:
        run.close()
    args = [np.asarray(array) for array in (state, decisions, wheels)]
    records = checkpoints(*args)
    replay = np.asarray(poses, dtype="<f4")
    store = {"checks":records, "poses":replay.tobytes()}
    table = dict(key="checks", rows=10, sha256=sha256(records).hexdigest())
    view = dict(key="poses", columns="seconds station x y w1x throttle brake".split())
    trial = dict(start_m=0., target_m=50., requested_cruise_mps=9.)
    doc = dict(experiment=dict(traverse=trial, boundaries=table), tracks=dict(traverse=view))
    catalogue = SimpleNamespace(doc=doc, read=lambda item: store[item["key"]])
    return SimpleNamespace(world=SimpleNamespace(key="lane", version="f"*64, district=catalogue),
                           engines=test, created=created, values=args, store=store)


def test_checkpoint_boundary_right_before_decision():
    r = recording()
    before = r.store["checks"]
    state, ctrl, hubs = [x.copy() for x in r.values]
    ctrl[3, 6] += .1
    changed = checkpoints(state, ctrl, hubs)
    assert changed[:128] == before[:128]
    assert changed[128:160] != before[128:160]
    hubs[15, 0, 2] += 1.e-10
    changed = checkpoints(state, ctrl, hubs)
    assert changed[:96] == before[:96] and changed[96:128] != before[96:128]
    for a in (state, ctrl):
        b = a[1, 0]
        a[1, 0] += 1.
        with pytest.raises(ValueError):
            checkpoints(state, ctrl, hubs)
        a[1, 0] = b


def test_takeover_replays_exact_prefix_then_intervenes():
    r = recording()
    live = Takeover(r.world, r.engines, 3)
    try:
        assert not live.snapshot()["ready"]
        with pytest.raises(RequestError):
            live.export()
        with pytest.raises(RequestError):
            live.request(dict(tick=0, action={"mode":"reference"}))
        assert live.request(dict(tick=0))["tick"] == 3
        with pytest.raises(RequestError):
            live.request(dict(tick=1, action={"mode":"reference"}))
        assert live.request(dict(tick=3, action={"mode":"reference"}))["reference_match"]
        state = live.request(dict(tick=4, action={"mode":"brake"}, steps=2))
        assert not state["reference_match"]
        assert state["first_change"]["command_ms"] == 200
        assert state["first_change"]["effective_ms"] == 230
        live.request(dict(tick=6, action={"mode":"brake"}, steps=1))
        exported = live.export()
        assert exported["commands"][-1]["steps"] == 3
        result = reproduce(r.world, r.engines, exported)
        assert result["state_sha256"] == exported["result"]["state_sha256"]
        assert r.created[-1].closed and not r.created[-2].closed
        exported["commands"][1]["action"]["mode"] = "reference"
        exported["result"]["first_change"]["command_ms"] = 1
        assert live.export()["commands"][-1]["action"]["mode"] == "brake"
        assert live.export()["result"]["first_change"]["command_ms"] == 200
        with pytest.raises(ValueError):
            reproduce(r.world, r.engines, exported)
        assert r.created[-1].closed
    finally:
        live.close()
    assert all(car.closed for car in r.created)
    with pytest.raises(RequestError):
        live.snapshot()


def test_terminal_and_missing_road_are_distinct():
    r = recording()
    live = Takeover(r.world, r.engines, 9)
    try:
        end = live.request({"tick":0})
        assert end["ready"] and end["terminal"] == "end_of_comparison"
        with pytest.raises(RequestError):
            live.request(dict(tick=9, action={"mode":"brake"}))
    finally:
        live.close()
    live = Takeover(r.world, r.engines, 0)
    try:
        r.created[-1].missing = 4
        end = live.request(dict(tick=0, action={"mode":"brake"}, steps=3))
        assert end["terminal"] == "wheel_query_miss" and end["first_unsupported_ms"] == 40
        assert end["tick"] == 1
    finally:
        live.close()


@pytest.mark.parametrize("file", ["checks", "poses"])
def test_display_and_high_precision_trace_checked_independently(file):
    r = recording()
    s = bytearray(r.store[file])
    s[0] ^= 1
    r.store[file] = bytes(s)
    with pytest.raises(RequestError):
        Takeover(r.world, r.engines, 1)
    assert r.created[-1].closed


def test_cannot_resume_with_wrong_world_or_tick():
    r = recording()
    with pytest.raises(RequestError):
        Takeover(r.world, replace(r.engines, status={"road":{}}), 0)
    for tick in (-1, True, 2.3, 10, 1e100, None):
        with pytest.raises(RequestError):
            Takeover(r.world, r.engines, tick)
    assert len(r.created) == 1


def test_only_external_control_has_pedals_and_numbers_are_not_flags():
    assert same_record({"items":[0., 1.]}, {"items":[0, 1]})
    assert not same_record({"items":[False, True]}, {"items":[0, 1]})
    assert not same_record({"v":1}, {"v":1.00000000001})
    for bad in ({"mode":"manual"}, {"mode":"manual", "control":{"brake":1.}},
                {"mode":"reference", "control":{}}, {"mode":"brake", "extra":1}):
        with pytest.raises(RequestError):
            action(bad)



def test_dashboard_uses_the_exposure_wheels_or_no_redraw():
    run = Session.__new__(Session)
    run.run_id = "test-run"
    stamp = dict(run_id=run.run_id, view="chase", pose_time_s=.11, sequence=2, exposure_model="midpoint_global")
    run.delivered = {"camera": [(stamp, b"raw")]}
    run.engines = SimpleNamespace(status={"camera": {"asset_format": "district"}})

    def at(ms):
        return ms, {"wheels": [dict(position=[ms, i, .3], orientation=[0, 0, 0, 1]) for i in range(4)]}

    run.wheel_stamps = [at(100), at(110), at(150)]
    before = deepcopy(run.delivered)
    info = run._display_frame()["display_frame"]
    assert info["pose_time_s"] == .11 and info["sequence"] == 2
    assert np.array_equal(np.array(info["world_from_wheels"])[:, :2, 3], [[110, i] for i in range(4)])
    assert run.delivered == before
    original = stamp.copy()
    for change in (dict(run_id="old"), dict(view="cockpit"), dict(pose_time_s=.1101),
                   dict(pose_time_s=.09), dict(pose_time_s=None), dict(exposure_model="rolling")):
        stamp.update(original | change)
        assert run._display_frame() == {}
    stamp.update(original)
    run.engines.status["camera"] = {"asset_format": "gsplat"}
    assert run._display_frame() == {}
    run.engines.status["camera"] = {"asset_format": "district"}
    run.wheel_stamps.pop(1)
    assert run._display_frame() == {}
