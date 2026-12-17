"""Offline contracts for directed traffic, policy inputs and long simulation clocks."""

from io import BytesIO
import json
import math
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
import pytest

from roadworld import eval_matrix, synthesize, traffic
from roadworld.lane_graph import ConflictZone, Lane, LaneGraph
from roadworld.maneuver import maneuver_document
from roadworld.openx import export_lane_graph_xodr, import_xodr_lane_graph
from roadworld.policy_check import digest, encode, supply
from roadworld.protocol import NAV_COMMANDS, RequestError, WorldState, normalize_navigation
from roadworld.route import ReferenceRoute
from roadworld.runtime import Engines, Session
from roadworld.signals import SignalController, SignalGroup
from tools.adapters.openpilot_policy import OpenPilotPolicy, desire_vector


@pytest.mark.parametrize("split", [False, True])
def test_arc_gap_beats_chord_and_survives_split(split):
    angles = np.arange(1572) / 1000
    xyz = np.column_stack((25 * np.sin(angles), 25 * (1 - np.cos(angles)), np.zeros_like(angles)))
    if split:
        graph = LaneGraph([Lane("a", xyz[:301], 3, successors=("b",)),
                           Lane("b", xyz[300:], 3, predecessors=("a",), successors=("a",))])
    else:
        graph = LaneGraph([Lane("a", xyz, 3)])
    ego = graph.project(xyz[0])
    candidates = {7: xyz[600], 2: graph.project(xyz[50]), 3: xyz[0], 4: xyz[900]}
    near, far = graph.ahead_of(ego, candidates, max_distance_m=16)
    assert (near.actor_id, far.actor_id) == (2, 7)
    assert far.s_gap_m == pytest.approx(15, abs=1e-5)
    assert far.s_gap_m > 50 * math.sin(15 / 50)
    assert far.lane_path == (("a", "b") if split else ("a",))


def test_shorter_path_after_merge_and_no_cycle_duplicates():
    def lane(key, length, *refs):
        return Lane(key, [[0, 0, 0], [length, 0, 0]], 3, successors=refs)

    graph = LaneGraph([lane("a", 10, "b", "c"), lane("b", 90, "d"), lane("c", 10, "e"),
                       lane("e", 5, "d"), lane("d", 20, "a")])
    ego = graph.project([5, 0], lane_ids=["a"])
    target = graph.project([4, 0], lane_ids=["d"])
    match, = graph.ahead_of(ego, {0: target})
    assert match.s_gap_m == 24 and match.lane_path == ("a", "c", "e", "d")


def test_overpass_and_segment_level_filter():
    low = Lane("low", [[-10, 0, 0], [10, 0, 0]], 3.5, left_neighbor="high", successors=("high",))
    high = Lane("high", [[0, -5, 5.5], [0, 7, 5.5]], 3.5)
    graph = LaneGraph([low, high])
    ego = graph.project([-8, 0, 0])
    assert graph.project([0, 0, .5]).lane_id == "low"
    upper = graph.project([0, 0, 5.5])
    assert upper.lane_id == "high" and graph.project([0, 0, 2.75]) is None
    for same in (True, False):
        matches = graph.ahead_of(ego, {1: upper, 2: [0, 0, 5.5], 3: [0, 0, 0]}, same_lane_only=same)
        assert [m.actor_id for m in matches] == [3]
    loop = LaneGraph([Lane("loop", [*low.centerline_xyz_m, *high.centerline_xyz_m], 3)])
    assert loop.project([0, 0, 5.5]).s_m > 20


def test_reference_parallel_lanes_height_and_signed_projection():
    route = ReferenceRoute([[0, 0, 100], [0, 10, 100], [0, 20, 100]], [0, 3])
    graph = LaneGraph.from_reference_route(route, left_lanes=1, right_lanes=1, z_m=1,
                                           height_at=lambda x, y: y / 2 if y > 1e-6 else None)
    assert len(graph.lanes) == 3
    ego = graph.project([0, 2, 1])
    left, right = graph.neighbor_lanes(ego.lane_id).values()
    assert graph.point_at(left, 0) == pytest.approx((-3.5, 0, 1, math.pi / 2))
    assert graph.point_at(right, 10) == pytest.approx((3.5, 10, 5, math.pi / 2))
    assert graph.neighbor_lanes(left) == {"left": None, "right": ego.lane_id}
    assert graph.neighbor_lanes(right) == {"left": ego.lane_id, "right": None}
    assert graph.point_at(left, 21) is None
    p = graph.project([-.8, 5, 3])
    assert (p.lateral_m, p.s_m, p.z_m, p.distance_m) == pytest.approx((.8, 5, 3, .8))
    assert graph.point_at(p.lane_id, p.s_m, p.lateral_m)[:3] == pytest.approx((-.8, 5, 3))
    assert graph.project([-.8, 5], max_lateral_m=.7) is None
    targets = {1: [-3.5, 6, 3.4], 2: [3.5, 8, 4.2], 3: [0, 19, 9.5]}
    assert [m.actor_id for m in graph.ahead_of(ego, targets)] == [3]
    assert [m.s_gap_m for m in graph.ahead_of(ego, targets, same_lane_only=False)] == [4, 6, 17]


@pytest.mark.parametrize("change", [
    dict(width_m=0), dict(speed_limit_mps=math.inf), dict(predecessors=["missing"]),
    dict(successors=["missing"]), dict(right_neighbor="missing"), dict(stop_line_s_m=11),
    dict(centerline_xyz_m=[[0, 0, 0], [0, 0, 0]]), dict(centerline_xyz_m=[[0, 0, 0], [1, 1, math.nan]]),
    dict(centerline_xyz_m=[[0, 0]]), dict(unrecognized=1),
])
def test_graph_rejects_invalid_documents(change):
    doc = LaneGraph([Lane("a", [[0, 0, 0], [10, 0, 0]], 3)]).to_document()
    doc["lanes"][0].update(change)
    with pytest.raises(RequestError):
        LaneGraph.from_document(doc)


def test_schema_duplicates_and_conflict_validation():
    a = Lane("a", [[0, 0, 0], [10, 0, 0]], 3)
    with pytest.raises(RequestError):
        LaneGraph([a, a])
    with pytest.raises(RequestError):
        LaneGraph([a], [ConflictZone("z", "a", 5, "absent", 0, 2)])
    with pytest.raises(RequestError):
        LaneGraph.from_document(dict(LaneGraph([a]).to_document(), schema="v0"))


def test_group_offsets_boundaries_and_shared_stop_lines():
    controller = SignalController([
        SignalGroup("a", [("green", 3), {"state": "yellow", "duration_s": 1}, ("red", 2)], offset_s=1),
        SignalGroup("b", [("off", 3), ("green", 3)]),
        SignalGroup("c", [("yellow", 2), ("red", 4)]),
        SignalGroup("d", [("green", .1), ("yellow", .2), ("red", .1)]),
    ], {"main": ["a", "b"], "cross": ["a", "c"], "other": ["b"]})
    assert controller.snapshot(0)["a"] == {"state": "green", "remaining_s": 2.}
    assert controller.snapshot(2)["a"] == {"state": "yellow", "remaining_s": 1.}
    assert controller.snapshot(5) == controller.snapshot(17)
    assert controller.state_at("d", .3) == "red"
    assert controller.state_at("d", .4) == "green"
    assert [controller.stop_line_state(k, 0) for k in ("main", "cross", "other", "unknown")] == [
        "green", "yellow", "off", "off"]
    assert controller.stop_line_state("cross", 2) == "red"
    assert controller.stop_line_state("main", 3) == "red"
    doc = controller.to_document()
    assert SignalController.from_document(json.loads(json.dumps(doc))).snapshot(3) == controller.snapshot(3)
    for invalid in (dict(schema="v0"), dict(stop_lines={"a": ["unknown"]}), dict(groups=[{}, {}])):
        with pytest.raises(RequestError):
            SignalController.from_document(dict(doc, **invalid))
    with pytest.raises(RequestError):
        controller.state_at("a", -1)


@pytest.mark.parametrize("phases", [[], [("bad", 1)], [("off", 0)], [("red", math.inf)], [("red", True)]])
def test_bad_phases(phases):
    with pytest.raises(RequestError):
        SignalGroup("x", phases)


def test_opendrive_lossless_graph():
    graph = LaneGraph([
        Lane("in", [[-.3, 1, .7], [5., 2, 1.1], [9, 2.5, 3]], 3.6, 11.1, successors=("out", "fork"),
             left_neighbor="side", stop_line_s_m=7.1, signal_group_id="light"),
        Lane("side", [[0, 4, .7], [10, 4, 3]], 3, right_neighbor="in"),
        Lane("out", [[9, 2.5, 3], [18, 8, 9]], 4, predecessors=("in",)),
        Lane("fork", [[9, 2.5, 3], [9, -7, 2]], 4, predecessors=("in",)),
    ], [ConflictZone("X", "out", 1, "fork", 1, 2)])
    xml = export_lane_graph_xodr(graph)
    assert xml == export_lane_graph_xodr(graph)
    root = ET.fromstring(xml)
    assert root.find("header").get("revMinor") == "7" and len(root.findall("road")) == 4
    assert root.find("road/link/successor").get("elementId") == "out"
    assert import_xodr_lane_graph(xml).to_document() == graph.to_document()
    assert LaneGraph.from_document(json.loads(json.dumps(graph.to_document()))).to_document() == graph.to_document()


ARC = """<OpenDRIVE><road id="bend" length="10">
<planView><geometry s="0" x="0" y="0" hdg="0" length="10"><arc curvature="0.1"/></geometry></planView>
<elevationProfile><elevation s="0" a="1" b=".2" c=".01" d=".001"/></elevationProfile>
<lanes><laneSection s="0"><right><lane id="-1" type="driving"><width a="4"/></lane></right>
</laneSection></lanes></road></OpenDRIVE>"""


def test_external_arc_width_and_polynomial_elevation():
    lane = import_xodr_lane_graph(ARC, arc_step_m=.5).lanes["bend"]
    assert lane.centerline_xyz_m.shape == (21, 3)
    assert lane.centerline_xyz_m[0] == pytest.approx([0, -2, 1])
    assert lane.centerline_xyz_m[-1] == pytest.approx([12 * math.sin(1), 10 - 12 * math.cos(1), 5])
    with pytest.raises(RequestError, match="spiral"):
        import_xodr_lane_graph(ARC.replace("arc ", "spiral "))
    for xml in ("<!DOCTYPE OpenDRIVE>" + ARC, "", None, "wrong", ARC.replace("0.1", "nan")):
        with pytest.raises(RequestError):
            import_xodr_lane_graph(xml)
    with pytest.raises(RequestError):
        import_xodr_lane_graph(ARC, max_bytes=80)
    with pytest.raises(RequestError):
        import_xodr_lane_graph(ARC, arc_step_m=1e-12)


class FakePhysics:
    def __init__(self, yaw=.7):
        self.calls = []
        self.closed = False
        self.vehicle = dict(
            position=[2, 3, .5], orientation=[0, 0, math.sin(yaw / 2), math.cos(yaw / 2)],
            wheels=[], chassis_contacts=[],
            bus=dict(speed_mps=0., longitudinal_speed_mps=0., yaw_rate_rad_s=0., front_steer_rad=0., gear="forward"),
        )

    def state(self):
        return WorldState(self.vehicle, {})

    def step(self, control, dt):
        return self.state()

    def set_state(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        self.vehicle["bus"]["speed_mps"] = math.hypot(*args[2])

    def close(self):
        self.closed = True


def engines(factory=FakePhysics, controller=None):
    stream = BytesIO()
    Image.new("RGB", (12, 8)).save(stream, "JPEG")
    return Engines(physics_factory=lambda actors, **kwargs: factory(), height_at=lambda x, y: 0.,
                   render_camera=lambda *args: (stream.getvalue(), {}), render_lidar=lambda *args: {},
                   status={}, spawn=(2, 3, .5), front_spawn=None, yaw=.7, controller="external",
                   controller_factory=(lambda: controller) if controller else None)


@pytest.mark.parametrize("speed", [0., 12., 40.])
def test_initial_velocity_and_reset(speed):
    session = Session(engines(), "solo", initial_speed_mps=speed)
    first = session.physics
    session.reset({})
    session.close()
    assert first is not session.physics
    for simulator in (first, session.physics):
        assert simulator.closed
        if speed == 0:
            assert simulator.calls == []
            continue
        (args, kwargs), = simulator.calls
        assert args[0] == simulator.vehicle["position"] and args[1] == simulator.vehicle["orientation"]
        assert args[2] == pytest.approx((speed * math.cos(.7), speed * math.sin(.7), 0))
        assert args[3] == (0, 0, 0) and args[4] == (speed / .343,) * 4
        assert kwargs == {"steer": 0., "tick": 0}


def test_unsupported_speed_cleanup_and_reset_is_atomic():
    for attribute in (dict(set_state=None), dict(has_set_state=lambda: False)):
        unsupported = FakePhysics()
        vars(unsupported).update(attribute)
        with pytest.raises(RequestError, match="active simulator does not support initial_speed_mps"):
            Session(engines(lambda: unsupported), "solo", initial_speed_mps=10)
        assert unsupported.closed
    for value in (-1, 41, math.inf, math.nan, True):
        with pytest.raises(RequestError):
            Session(engines(), "solo", initial_speed_mps=value)
    session = Session(engines(), "solo", initial_speed_mps=20)
    original = session.physics
    replacement = FakePhysics()
    replacement.set_state = None
    session.engines = engines(lambda: replacement)
    with pytest.raises(RequestError):
        session.reset({})
    assert replacement.closed and session.physics is original and not original.closed
    session.close()


def test_optional_observations_and_nested_allowlist():
    observed = []

    def controller(packet):
        observed.append(packet)
        return {}

    def capture(**kwargs):
        session = Session(engines(controller=controller), "solo", "cockpit", **kwargs)
        session.advance({"steps": 2})
        session.close()
        assert session.terminal is None
        return observed.pop()

    absent = capture()
    filtered = supply(absent, "reference", b"", signals_only=True)
    assert set(filtered) == {"protocol_version", "time_s", "tick", "vehicle", "camera", "lidar"}
    assert not {"navigation", "signals"}.intersection(absent)
    assert filtered == supply(capture(navigation=lambda s: None), "reference", b"", signals_only=True)
    signals = SignalController([SignalGroup("g", [("red", 1)])])
    source = capture(navigation=lambda s: dict(command=" left ", target_point_m=[s.tick, 3]), signals=signals)
    assert source["signals"] == signals.snapshot(.05)
    source["signals"]["g"]["actor"] = 123
    source["signals"]["world_pose"] = [3, 4, 5]
    source["navigation"]["actor_label"] = "private"
    source["camera"]["stamp"]["world_from_camera"] = [1]
    packet = supply(source, "reference", b"", signals_only=True)
    assert packet["navigation"] == {"command": "LEFT", "target_point_m": [1., 3.]}
    assert packet["signals"] == {"g": {"state": "red", "remaining_s": .95}}
    assert set(packet["vehicle"]) == {"bus"} and "world_from_camera" not in packet["camera"]["stamp"]
    assert "signals" not in capture(navigation={"command": "RIGHT"})
    assert "navigation" not in capture(signals=signals)


@pytest.mark.parametrize("bad", [{}, {"command": "stop"}, {"command": "LEFT", "target_point_m": [1]},
                                 {"command": "LEFT", "target_point_m": [1, math.nan]},
                                 {"command": "LEFT", "target_point_m": [1, {"actor": 1}]}])
def test_invalid_navigation(bad):
    with pytest.raises(RequestError):
        normalize_navigation(bad)


def test_adapter_inputs():
    from tools.adapters.tfv5_policy import command_onehot, target_point_carla

    for i, (command, desire) in enumerate(zip(NAV_COMMANDS, (1, 2, None, None, 3, 4), strict=True)):
        nav = dict(command=command, target_point_m=[12, 3.25])
        vector = desire_vector(nav)
        assert vector.dtype == np.float32 and vector.shape == (8,)
        assert vector.tolist() == [float(j == desire) for j in range(8)]
        assert command_onehot(nav) == np.eye(6)[i].tolist()
        assert target_point_carla(nav, 25) == [12., -3.25]
    assert not desire_vector(None).any()
    assert command_onehot(None) == [0, 0, 0, 1, 0, 0]
    assert target_point_carla(None, 25) == [25., 0.]


@pytest.mark.parametrize("key", ["desire", "desire_pulse"])
def test_openpilot_actual_model_inputs_without_checkpoints(key):
    captured = {}
    policy = OpenPilotPolicy.__new__(OpenPilotPolicy)
    policy.queues = {}
    policy.desire = key
    policy.vs = {"hidden_state": slice(0, 2)}
    policy.vision = SimpleNamespace(run=lambda *_: [np.zeros((1, 2))])
    policy.features_buffer = np.zeros((1, 25, 2))
    policy.policy = SimpleNamespace(run=lambda _, data: captured.update(data) or [np.zeros((1, 1))])
    frame = np.zeros(1, dtype=np.uint8)
    nav = {"command": "RIGHT"}
    policy._supercombo(frame, {}, nav)
    np.testing.assert_array_equal(captured["desire"], desire_vector(nav))
    policy._paired(frame, {}, 0, nav)
    tensor = captured[key]
    assert tensor.shape == (1, 25, 8) and tensor.dtype == np.float16
    assert tensor[0, -1, 2] == 1 and tensor.sum() == (1 if key == "desire_pulse" else 25)
    policy._paired(frame, {}, 0)
    assert not captured[key].any()


def matrix(duration, **kwargs):
    return dict(schema=eval_matrix.SCHEMA, worlds=[dict(id="w", version="a" * 64)],
                models=[dict(id="m", sha256="b" * 64)],
                scenarios=[dict(id="s", scenario="solo", duration_s=duration, **kwargs)])


@pytest.mark.parametrize("duration", [120, 300, 301])
def test_duration_and_keyframes(duration):
    pose = dict(x_m=0, y_m=0, yaw_rad=0)
    actor = dict(id=1, pose=pose, behavior="keys", keys=[dict(pose, time_s=t) for t in (0, duration)])
    doc = dict(schema=traffic.SCHEMA, duration_s=duration, ego=pose, actors=[actor])
    for validate, payload in [(traffic.document, doc), (maneuver_document, dict(duration_s=duration)),
                              (eval_matrix.grid, matrix(duration))]:
        if duration == 301:
            with pytest.raises(RequestError):
                validate(payload)
        else:
            assert validate(payload)


def test_synthesis_duration_and_sample_budgets():
    recipe = dict(schema=synthesize.RECIPE, world_id="a", world_version="b" * 64, split="train",
                  frames_per_variant=6000, max_samples=10000, dimensions=dict(fps=[20]), initial_speed_mps=10)
    assert len(synthesize.variants(recipe)) == 1
    for change in (dict(frames_per_variant=6001), dict(max_samples=10001), dict(initial_speed_mps=41),
                   dict(dimensions=dict(fps=[20], exposure_ev=[0, 1]))):
        with pytest.raises(RequestError):
            synthesize.variants(dict(recipe, **change))


def test_full_rate_actuation_retention():
    session = Session(engines(), "solo", sensors=False, trace_window_s=120)
    for _ in range(2400):
        session.advance(dict(control={"throttle": .2}))
    commands = session.journal["actuation"]
    assert session.elapsed_ms == 120000 and commands.dropped == 0
    assert len(commands) == 2400 and commands[0]["generated_time_s"] == 0.
    session.close()


def test_300_second_trial_and_receipt_alignment():
    nav = dict(command="RIGHT", target_point_m=[20., -1.])
    row, = eval_matrix.grid(matrix(300., initial_speed_mps=10., navigation=nav))
    result = eval_matrix.trial(engines(controller=lambda p: {}), row[1], lambda: False)
    assert len(result["commands"]) == len(result["inputs"]) == 3000
    assert result["inputs"][0]["navigation"] == nav
    assert result["inputs"][0]["bus"]["speed_mps"] == pytest.approx(10.)
    assert result["samples"][-1]["time_s"] == 300.
    replay = eval_matrix.trial(engines(controller=lambda p: {}), row[1], lambda: False)
    record = dict(first=result, repeat_sha256=digest(encode(replay)))
    assert eval_matrix.summarize(0, row, record)["status"] == "completed"
    rounded = (row[0], dict(row[1], duration_s=300 - 1e-11), row[2])
    assert eval_matrix.summarize(0, rounded, record)["status"] == "completed"
    for invalid in (dict(navigation={"command": "STOP"}), dict(initial_speed_mps=-1)):
        with pytest.raises(RequestError):
            eval_matrix.grid(matrix(120., **invalid))


def test_external_lane_sections_and_reverse_direction_links():
    section = """<laneSection s="{}">
    <right><lane id="-1" type="driving"><width a="4"/></lane>
    <lane id="-2" type="driving"><width a="3"/></lane></right>
    <left><lane id="1" type="driving"><width a="4"/></lane></left></laneSection>"""
    xml = f"""<OpenDRIVE><road id="r" length="12">
    <planView><geometry s="0" x="0" y="0" hdg="0" length="12"><line/></geometry></planView>
    <lanes>{section.format(0)}{section.format(5)}</lanes></road></OpenDRIVE>"""
    graph = import_xodr_lane_graph(xml)
    assert len(graph.lanes) == 6
    forward = graph.project([1, -2])
    oncoming = graph.project([11, 2])
    assert graph.ahead_of(forward, {1: [9, -2]})[0].s_gap_m == 8
    assert graph.ahead_of(oncoming, {2: [1, 2]})[0].s_gap_m == 10
    assert graph.neighbor_lanes(forward.lane_id)["right"] == graph.project([1, -5.5]).lane_id


def test_long_synthesis_keeps_first_physics_sample():
    recipe = dict(schema=synthesize.RECIPE, world_id="w", world_version="a" * 64, split="train",
                  scenario="solo", frames_per_variant=121, max_samples=121, dimensions=dict(fps=[1]),
                  initial_speed_mps=8)
    active = engines()
    active.route = ReferenceRoute([[0, 0, 0], [20, 0, 0]], [0, 0])
    variant, = synthesize.variants(recipe)
    session = synthesize._session(active, recipe, variant)
    try:
        assert session.vehicle["bus"]["speed_mps"] == pytest.approx(8)
        for _ in range(60):
            session.advance({"steps": 40})
        session.advance({"steps": 2})
        samples = session.journal["physics_samples"]
        assert samples[0]["time_s"] == 0 and samples[-1]["time_s"] == 120.1
        assert len(samples) == 12011 and not samples.dropped
    finally:
        session.close()
