"""Offline B2-2 counterexamples, measured trajectories and runtime boundary."""

import json
import math
import pickle
from time import perf_counter

import numpy as np
import pytest

from roadworld import traffic
from roadworld.lane_graph import ConflictZone, Lane, LaneGraph
from roadworld.physx_adapter import PhysXSimulator
from roadworld.protocol import RequestError
from roadworld.route import ReferenceRoute
from roadworld.runtime import Engines, Session
from roadworld.signals import SignalController, SignalGroup
from roadworld.traffic_reactive import (
    SCHEMA, AgentState, IDMParams, MOBILParams, ReactiveTrafficSim, clamp_transition, validate_maneuver,
)

DT = .05


def straight(name="a", length=300., y=0., z=0., **kwargs):
    return Lane(name, [[0., y, z], [length, y, z]], 3.5, **kwargs)


def test_25m_bend_finds_slow_lead_and_avoids_contact():
    t = np.arange(2501) / 1000
    xyz = np.column_stack((25 * np.sin(t), 25 * (1 - np.cos(t)), np.zeros_like(t)))
    assert xyz[600, 1] == pytest.approx(4.367, abs=.001)
    assert xyz[600, 1] > 2.820
    graph = LaneGraph([Lane("a", xyz, 3.5)])
    sim = ReactiveTrafficSim(graph, [AgentState(1, "a", 0, 9), AgentState(2, "a", 15, 2, idm=IDMParams(2))])
    first = sim.step(DT)[1]
    assert first.leader_id == 2 and first.gap_m == pytest.approx(10.5) and first.accel_mps2 < 0
    for _ in range(180):
        row = sim.step(DT)
        a, b = row[1], row[2]
        assert b.s_m - a.s_m > 4.5
        assert not traffic.overlaps((a.x_m, a.y_m, a.yaw_rad, *a.size_m[:2]),
                                    (b.x_m, b.y_m, b.yaw_rad, *b.size_m[:2]))
        assert abs(a.curvature) <= .25 and abs(a.lat_accel_mps2) <= 4.5
    assert sim.diagnostics["clamps_count"] and 0 < sim.diagnostics["min_ttc_s"] < 2


def test_overpass_and_dynamic_ego_height():
    graph = LaneGraph([straight(), straight("upper", z=5.5)])
    sim = ReactiveTrafficSim(graph, [AgentState(1, "a", 0., 10., idm=IDMParams(10.)),
                                     AgentState(2, "upper", 12., 0., idm=IDMParams(0))])
    for _ in range(24):
        a = sim.step(DT, ego_state={"position": (12, 0, 5.5), "speed_mps": 0})[1]
        assert a.speed_mps == 10 and a.leader_id is None and sim.states[2].s_m == 12
    a = sim.step(DT, ego_state={"position": (24, 0, .5), "bus": {"longitudinal_speed_mps": 2}})[1]
    assert a.leader_id == "ego" and a.speed_mps < 10
    assert sim.step(DT, ego_state={"position": (24, 6, 0)})[1].accel_mps2 > 0


def test_successor_station_and_exit():
    graph = LaneGraph([straight(length=15, successors=("b",)), Lane("b", [[15, 0, 0], [40, 0, 0]], 3.5)])
    sim = ReactiveTrafficSim(graph, [AgentState(1, "a", 14.9, 5.), AgentState(2, "b", 10, 2.)])
    a = sim.step(DT)[1]
    assert a.leader_id == 2 and a.gap_m == pytest.approx(5.6)
    assert a.lane_id == "b" and 0 < a.s_m < 1
    for _ in range(200):
        sim.step(DT)
    assert not sim.states and sim.diagnostics["despawned"] == 2


@pytest.mark.parametrize("kind,v", [("vehicle", 10.), ("pedestrian", 1.4), ("cyclist", 5.)])
def test_red_stop_then_green_release(kind, v):
    line = 5 * v
    graph = LaneGraph([straight(stop_line_s_m=line, signal_group_id="g")])
    signals = SignalController([SignalGroup("g", [("red", 15), ("green", 10)])])
    sim = ReactiveTrafficSim(graph, [AgentState(1, "a", 0., v, kind)], signals=signals)
    for i in range(300):
        a = sim.step(DT, time_s=i * DT)[1]
        assert a.s_m + a.length_m / 2 < line and a.speed_mps >= 0
        assert -3.5 <= a.accel_mps2 <= 2.
    assert a.speed_mps < .01 and a.gap_m == pytest.approx(2., abs=.02)
    for i in range(300, 400):
        a = sim.step(DT, time_s=i * DT)[1]
        assert a.accel_mps2 >= -1e-8
    assert a.s_m > line and a.speed_mps > 1.


@pytest.mark.parametrize("phase,s,brake", [("red", 48, False), ("yellow", 40, False),
                                            ("off", 20, False), ("yellow", 20, True)])
def test_committed_yellow_and_past_line(phase, s, brake):
    graph = LaneGraph([straight(stop_line_s_m=50, signal_group_id="g")])
    sim = ReactiveTrafficSim(graph, [AgentState(1, "a", s, 10.)],
                             signals=SignalController([SignalGroup("g", [(phase, 10)])]))
    assert (sim.step(DT)[1].accel_mps2 < 0) == brake


def two_lanes(side="left", follower=None, mobil=MOBILParams()):
    graph = LaneGraph.from_reference_route(ReferenceRoute([[0, 0, 0], [300, 0, 0]], [0, 0]),
                                           left_lanes=int(side == "left"), right_lanes=int(side == "right"))
    agents = [AgentState(1, "0", 10., 10.), AgentState(2, "0", 32., 3., idm=IDMParams(3))]
    return ReactiveTrafficSim(graph, agents + ([follower] if follower else []), mobil=mobil)


@pytest.mark.parametrize("side,target", [("left", "1"), ("right", "-1")])
def test_mobil_continuity_and_cooldown(side, target):
    sim = ReactiveTrafficSim(two_lanes(side).graph, [AgentState(1, "0", 10., 10.)])
    path = [sim.states[1]]
    for i in range(120):
        a = sim.step(DT, ego_state=AgentState(9, "0", 32. + i * DT * 3., 3.))[1]
        path.append(a)
        assert abs(a.yaw_rate_rad_s) <= 1 and abs(a.curvature) <= .25
        assert -8 <= a.accel_mps2 <= 2
        if a.lane_id == target:
            break
    assert path[1].target_lane_id == target and a.lane_id == target
    assert 0 < abs(path[1].y_m) < .01 and a.y_m == pytest.approx(3.5 * int(target))
    assert np.max(np.abs(np.diff([b.y_m for b in path], n=2))) / DT**2 <= 4.5
    assert 0 < sim.diagnostics["max_lat_accel_mps2"] <= 4.5
    # Move the external blocker to the new lane. The original lane is
    # now free but return is inhibited for 3 s from completion.
    for i in range(60):
        a = sim.step(DT, ego_state=AgentState(9, target, a.s_m + 17, 3.))[1]
        assert a.target_lane_id is None
    for _ in range(5):
        a = sim.step(DT, ego_state=AgentState(9, target, a.s_m + 17, 3.))[1]
    assert a.target_lane_id == "0"


def test_mobil_follower_safety_and_incentive():
    # Bumpers are disjoint but the faster new follower would have to brake hard.
    sim = two_lanes(follower=AgentState(3, "1", 4., 12.), mobil=MOBILParams(politeness=0))
    assert sim.step(DT)[1].target_lane_id is None
    assert two_lanes(mobil=MOBILParams(a_thr_mps2=50)).step(DT)[1].target_lane_id is None
    assert two_lanes(mobil=None).step(DT)[1].target_lane_id is None


@pytest.mark.parametrize("kind,limit", [("vehicle", 4.5), ("cyclist", 2.5), ("pedestrian", 2.)])
def test_guardrail_rejects_sub_tick_peak(kind, limit):
    assert math.pi**2 / (2 * DT**2) == pytest.approx(1974, abs=1)
    assert not validate_maneuver(5., DT, 1., kind=kind)
    shift = clamp_transition(5., DT, -1., kind=kind)
    assert shift.clamped and -1 < shift.lateral_shift_m < 0
    assert shift.peak_lat_accel_mps2 <= limit and shift.curvature <= .25 and shift.yaw_rate_rad_s <= 1.
    assert clamp_transition(5., DT, accel_mps2=-100).accel_mps2 == -8.
    assert clamp_transition(5., DT, accel_mps2=100).accel_mps2 == 2.
    assert validate_maneuver(5., 3., 1., kind=kind)
    assert clamp_transition(0., DT, 1.).lateral_shift_m == 0.


def crossing(kind, car_s, vru_s):
    graph = LaneGraph([straight(), Lane("walk", [[40, -25, 0], [40, 75, 0]], 2., lane_type="crosswalk")],
                      [ConflictZone("z", "walk", 25, "a", 40, 1.5)])
    v = 1.4 if kind == "pedestrian" else 5.
    return ReactiveTrafficSim(graph, [AgentState(1, "a", car_s, 10.), AgentState(2, "walk", vru_s, v, kind)])


@pytest.mark.parametrize("kind,start,size", [("pedestrian", 22., (.6, .6, 1.7)), ("cyclist", 19., (1.8, .7, 1.6))])
def test_crossing_priority_and_release(kind, start, size):
    sim = crossing(kind, 15., start)
    assert sim.states[2].size_m == size and sim.states[2].idm.v0_mps == sim.states[2].speed_mps
    for i in range(160):
        row = sim.step(DT)
        car, vru = row[1], row[2]
        if not i:
            assert car.accel_mps2 < 0 and car.leader_id == 2 and vru.leader_id is None
        assert not (abs(car.s_m - 40) < 1.5 + car.length_m / 2 and abs(vru.s_m - 25) < 1.5 + vru.length_m / 2)
    assert car.s_m > 40 and vru.s_m > 25


@pytest.mark.parametrize("kind,start", [("pedestrian", 20.), ("cyclist", 16.)])
def test_vru_defers_to_committed_car(kind, start):
    sim = crossing(kind, 29, start)
    for i in range(100):
        row = sim.step(DT)
        car, vru = row[1], row[2]
        if not i:
            assert vru.accel_mps2 < 0 and vru.leader_id == 1 and car.leader_id is None
        if car.s_m < 43.75:
            assert vru.s_m + vru.length_m / 2 < 23.5
    assert vru.s_m > 25


def test_64_agents_and_schema_round_trip():
    graph = LaneGraph([straight(length=1900)])
    agents = [AgentState(i, "a", i * 25., 8.) for i in range(64)]
    sim = ReactiveTrafficSim(graph, agents)
    doc = json.loads(json.dumps(sim.to_document(), allow_nan=False))
    assert doc["schema"] == SCHEMA and traffic.SCHEMA == "roadworld.traffic.v1" and traffic.LIMIT == 12
    assert len(sim.states) == 64 and sim.step(DT) == ReactiveTrafficSim.from_document(doc).step(DT)
    with pytest.raises(RequestError):
        ReactiveTrafficSim(graph, agents + [AgentState(65, "a", 1800.)])


def test_60s_20_agent_determinism():
    graph = LaneGraph([straight(length=700.)])
    agents = [AgentState(i, "a", 32. * i, 8. + i % 4) for i in range(20)]

    def run():
        sim = ReactiveTrafficSim(graph, agents, respawn=True)
        start = perf_counter()
        frames = [sim.step(DT, time_s=i * DT) for i in range(1200)]
        elapsed = perf_counter() - start
        assert all(len(row) == 20 for row in frames)
        assert sim.diagnostics["despawned"] == sim.diagnostics["respawned"] > 0
        for row in frames:
            assert min(np.diff(sorted(a.s_m for a in row.values()))) > 4.5
        return pickle.dumps((frames, sim.diagnostics), protocol=5), elapsed

    first, t1 = run()
    second, t2 = run()
    assert first == second
    print(f"20 agents x 1200 steps, identical: {t1:.4f}s and {t2:.4f}s")


def test_session_real_physx_reset_and_default_trace():
    spawn = (15, 0, .65)

    def factory(actors):
        return PhysXSimulator([[-10, -10, 0], [80, -10, 0], [80, 10, 0], [-10, 10, 0]],
                              [[0, 1, 2], [0, 2, 3]], spawn, 0., actors=actors)

    engines = Engines(factory, lambda x, y: 0., None, None, {}, spawn, None)
    plan = ReactiveTrafficSim(LaneGraph([straight()]), [AgentState(1, "a", 2, 7)])
    session = Session(engines, "solo", sensors=False, reactive_traffic=plan)
    try:
        session.advance({"steps": 2})
        assert session.terminal is None and session.actors[1]["leader"] == "ego"
        assert 2 < session.actors[1]["position"][0] < 2.7 and session.actors[1]["speed_mps"] < 7
        assert session.trace()["create"]["reactive_traffic"] == plan.to_document()
        session.reset({})
        assert session.actors[1]["s_m"] == plan.states[1].s_m == 2
    finally:
        session.close()
    session = Session(engines, "solo", sensors=False)
    try:
        assert not {"reactive_traffic", "traffic"}.intersection(session.trace()["create"])
    finally:
        session.close()


def test_short_yellow_commitment_survives_phase_flip():
    graph = LaneGraph([straight(stop_line_s_m=30., signal_group_id="g")])
    signals = SignalController([SignalGroup("g", [("yellow", .1), ("red", 10)])])
    sim = ReactiveTrafficSim(graph, [AgentState(1, "a", 20., 9.)], signals=signals)
    for i in range(25):
        a = sim.step(DT, time_s=i * DT)[1]
        assert a.leader_id is None and a.accel_mps2 >= 0.
    assert a.s_m > 30.


def test_stop_line_just_beyond_successor_seam():
    graph = LaneGraph([straight(length=30, successors=("b",)),
                       Lane("b", [[30, 0, 0], [80, 0, 0]], 3.5, stop_line_s_m=2., signal_group_id="g")])
    signals = SignalController([SignalGroup("g", [("red", 10)])])
    sim = ReactiveTrafficSim(graph, [AgentState(1, "a", 8., 8.)], signals=signals)
    a = sim.step(DT)[1]
    assert a.leader_id == "signal:g" and a.gap_m == pytest.approx(21.75) and a.accel_mps2 < 0


def test_signal_at_crosswalk_without_explicit_line():
    graph = LaneGraph([straight(), Lane("walk", [[40, -25, 0], [40, 75, 0]], 2., signal_group_id="p")],
                      [ConflictZone("z", "walk", 25, "a", 40, 1.5)])
    signals = SignalController([SignalGroup("p", [("red", 10.), ("green", 10.)])])
    sim = ReactiveTrafficSim(graph, [AgentState("p", "walk", 19., 1.4, "pedestrian")], signals=signals)
    for i in range(200):
        a = sim.step(DT, time_s=i * DT)["p"]
        assert a.leader_id == "signal:p" and a.s_m < 23.2
    assert a.speed_mps < .01
    assert sim.step(DT, time_s=10.)["p"].speed_mps > .05


def test_ego_conflict_and_vru_already_in_zone():
    sim = crossing("pedestrian", 15., 25.)
    assert sim.step(DT)[1].accel_mps2 < 0.
    sim = ReactiveTrafficSim(sim.graph, [AgentState("p", "walk", 20., 1.4, "pedestrian")])
    p = sim.step(DT, ego_state=dict(x_m=30, y_m=0, speed_mps=8))["p"]
    assert p.leader_id == "ego" and p.accel_mps2 < 0


def test_entry_queues_until_ego_clears():
    sim = ReactiveTrafficSim(LaneGraph([straight(length=50)]), [AgentState(5, "a", 49.9, 6)], respawn=True)
    assert not sim.step(DT, ego_state=dict(x_m=3, y_m=0, speed_mps=0))
    assert not sim.step(DT, ego_state=dict(x_m=4, y_m=0, speed_mps=1))
    a = sim.step(DT, ego_state=dict(x_m=10, y_m=0, speed_mps=2))[5]
    assert a.s_m == 0 and a.speed_mps == 2


def test_guardrail_limits_can_independently_bind():
    assert clamp_transition(5., 1., 1., max_curvature=.02).curvature == pytest.approx(.02)
    assert clamp_transition(5., 1., 1., max_yaw_rate_rad_s=.1).yaw_rate_rad_s == pytest.approx(.1)
    assert clamp_transition(5., 1., 1., max_lat_accel_mps2=.5).peak_lat_accel_mps2 == pytest.approx(.5)
    with pytest.raises(RequestError):
        clamp_transition(5., 0., 1.)
