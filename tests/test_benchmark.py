"""The portable experiment and the interactive matrix use identical units and timing."""

from copy import deepcopy
import json
from math import pi
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from roadworld.bench_audit import audit, validate_commands
from roadworld.bench_jobs import Benchmarks, preflight
from roadworld.bench_plan import SCHEMA, normalize, reference, relocate, schedule
from roadworld.bench_store import Store, encode, trial_name
from roadworld.benchmark import Experiment
from roadworld.engines import open_dynamics
from roadworld.future_api import BranchLibrary
from roadworld.future_inputs import digest
from roadworld.protocol import RequestError, VehicleControl
from roadworld.scene_text import interpret
from roadworld.traffic import default_plan, relative
from roadworld.worlds import read_package
from tools.build_point_world import build
from tools.build_sample_world import sample


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("benchmark") / "range"
    build(root, "range", "Range", *sample(), None, dict(dataset="rotated", synthetic=True))
    return read_package(root, None)


def scene(source, *, duration=0.4, extra="", scan=True, repeats=2):
    original = default_plan(open_dynamics(source.package))
    text = (
        f"清空交通。时长{duration}秒。前方9米放一辆白色轿车，速度 2 米每秒。对照0.11秒自车制动40%。" + extra
    )
    doc = interpret(original, text)["traffic"]
    return dict(
        schema=SCHEMA,
        origin=reference(source),
        traffic=doc,
        worlds=[reference(source)],
        mirror=False,
        scan=scan,
        repeats=repeats,
    )


def test_transfer_in_package_axes_including_ego_and_keyframes(source):
    item = scene(source, duration=2, extra="前车在0.5秒开始制动，用1秒停下。")
    item["traffic"]["ego"]["x_m"] += 0.4
    plan = normalize(item, {source.key: source})
    target = dict(id="other", version="1" * 64, spawn=dict(x_m=23.0, y_m=50.0, yaw_rad=-pi * 0.875))
    record = plan["traffic"]["actors"][0]
    record["appearance"] = "a" * 64
    record["source"] = dict(sha256="c" * 64, track="A", edited=False)
    record["keys"][-1]["yaw_rad"] = -2.98
    for flip in (True, False):
        result = relocate(plan, target, flip)
        actor = result["actors"][0]
        assert actor["source"]["edited"] and "appearance" not in actor
        assert relative(target["spawn"], result["ego"]) == pytest.approx((0, 0.4 if flip else -0.4))
        assert all(-pi <= f["yaw_rad"] <= pi for f in actor["keys"])
        assert actor["keys"][0]["x_m"] == actor["pose"]["x_m"]
        assert relative(target["spawn"], actor["keys"][-1]) == pytest.approx((11.0, 0.0))
    assert record["appearance"] and not record["source"]["edited"]


def test_reject_paths_drift_unknowns_and_repeated_worlds(source):
    original = scene(source)
    catalog = {source.key: source}
    for mutate in [
        lambda p: p.update(module="package:factory"),
        lambda p: p["worlds"].append(p["origin"]),
        lambda p: p["origin"].update(version="1" * 64),
        lambda p: p["worlds"][0].update(id="../../other"),
        lambda p: p.update(scan="true"),
        lambda p: p.update(repeats=True),
        lambda p: p["origin"].update(spawn=dict(x_m=12, y_m=0, yaw_rad=1.0)),
        lambda p: p["traffic"]["variants"][0]["action"].update(policy="file:load"),
    ]:
        bad = deepcopy(original)
        mutate(bad)
        with pytest.raises(RequestError):
            normalize(bad, catalog)
    norm = normalize(original, catalog)
    # Version checks accept ordinary JSON clients converting 17.0 to 17.
    norm["worlds"][0]["spawn"]["x_m"] = int(norm["worlds"][0]["spawn"]["x_m"])
    assert normalize(norm, catalog) == normalize(original, catalog)
    assert preflight(norm)["total"] == 8


@pytest.fixture(scope="module")
def evaluated(source, tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    catalog = {source.key: source}
    original = scene(source)
    store = Store(root / "trial", original, catalog)
    store.run(pause=lambda: len(store.records) == 2)
    assert len(store.records) == 2
    with pytest.raises(ValueError, match="Finish"):
        store.archive(root / "incomplete.zip")
    store = Store(root / "trial", original, catalog, resume=True)
    store.run()
    store.archive(root / "evidence.zip")
    return store, root / "evidence.zip"


def test_roundtrip_and_fresh_native_replay(source, evaluated):
    store, path = evaluated
    proof = audit(path, {source.key: source})
    assert proof["trials"] == 8 and proof["replayed"] and not proof["mismatches"] and proof["repeated"] == 4
    assert store.records[1]["command_ms"] == 150
    assert store.records[1]["effective_ms"] == 180
    assert store.records[1]["first_difference_ms"] == 190
    assert store.records[3]["range_pair"]["geometry_matched"]
    a, b = store.data(2), store.data(3)
    assert a["packets"][0] == b["packets"][0]
    scan = a["scans"][0]
    assert scan["sample_end_ms"] == 100 and scan["delivery_ms"] == 130 and scan["decision_ms"] == 150
    assert a["scans"][0]["input_sha256"] == digest(a["packets"][0])
    assert b["scans"][0]["input_sha256"] == digest(None)
    with pytest.raises(ValueError, match="runtime"):
        audit(path, {source.key: source}, factory=watch)


@pytest.mark.parametrize("kind", ["metric", "ray", "missing", "extra", "clock", "label", "plan", "pose"])
def test_audit_rejects_tampered_archives(evaluated, tmp_path, kind):
    _, path = evaluated
    with ZipFile(path) as z:
        records = {i: json.loads(z.read(i)) for i in z.namelist()}
    raw = records[trial_name(2)]
    if kind == "metric":
        records["results.json"]["cells"][0]["end_ms"] -= 10
    if kind == "ray":
        raw["packets"][0]["ranges_m"][0] = 123.456
    if kind == "missing":
        records.pop(trial_name(0))
    if kind == "extra":
        records["../outside"] = dict(bad=True)
    if kind == "clock":
        raw["scans"][0]["delivery_ms"] += 10
    if kind == "label":
        records["results.json"]["spec"]["conditions"][0]["name"] = "wrong"
    if kind == "plan":
        records["plan.json"]["traffic"]["name"] = "not-original"
    if kind == "pose":
        raw["frames"][-1]["ego"][1] += 0.1
    changed = tmp_path / "bad.zip"
    with ZipFile(changed, "x") as z:
        for k, v in records.items():
            z.writestr(k, encode(v))
    with pytest.raises(ValueError):
        audit(changed)
    assert not (tmp_path / "outside").exists()


def watch():
    def step(obs):
        assert set(obs) == {"lidar"}
        seen = obs["lidar"]
        if seen is not None:
            assert set(seen) == {"ranges_m", "azimuth_rad", "elevation_rad", "status"}
            seen.clear()
        return VehicleControl(brake=0.2) if seen is not None else VehicleControl(throttle=0.3)

    return step


def test_trusted_controller_private_input_and_dropout(source):
    plan = normalize(scene(source, repeats=1), {source.key: source})
    run = Experiment(plan, {source.key: source}, watch)
    a, b, c, d = [run.execute(j) for j in schedule(plan)]
    assert c["packets"][0] and c["packets"][0] == d["packets"][0]
    assert c["scans"][0]["command"]["brake"] == 0.2
    assert d["scans"][0]["command"]["brake"] == 0
    assert c["frames"][:19] == d["frames"][:19] and c["frames"][19] != d["frames"][19]


def test_rejected_step_queues_last_command_only_at_verified_boundary():
    packet = dict(
        source="external",
        request_tick=0,
        generated_time_s=0,
        available_time_s=0,
        scheduled_effective_time_s=0.03,
        effective_time_s=None,
        sequence=1,
        result="queued",
        value=VehicleControl().as_dict(),
    )
    stop = "traffic_outside_contact_domain"
    event = dict(type=stop, time_s=0, query_time_s=0.01)
    data = dict(
        brief=dict(stop=stop, events=[event]), commands=[packet], action=dict(policy="brake", command_ms=0)
    )
    assert validate_commands(data, 0)[0] == packet
    event["query_time_s"] = 0.02
    with pytest.raises(ValueError):
        validate_commands(data, 0)
    data["brief"]["stop"] = "scenario_complete"
    with pytest.raises(ValueError):
        validate_commands(data, 0)


def test_unsupported_is_not_repeat_success(source, tmp_path):
    raw = scene(source, scan=False)
    raw["traffic"]["actors"][0]["pose"]["y_m"] += 500
    store = Store(tmp_path / "case", raw, {source.key: source})
    store.run()
    data = store.index()
    assert data["counts"]["unsupported"] == 2 and not data["repeated"] and not data["mismatches"]
    assert all(r["repeat_match"] is None for r in data["cells"])
    row = store.data(0)
    row["reason"] = "modified"
    import gzip

    (store.root / "00000.json.gz").write_bytes(gzip.compress(encode(row)))
    with pytest.raises(ValueError, match="checkpoint"):
        Store(store.root, raw, store.catalog, resume=True)


def test_interactive_row_reopens_identical_pair(source):
    jobs = Benchmarks()
    try:
        job = jobs.start(source, scene(source, repeats=1), {source.key: source})
        job.task.join(45)
        assert job.checked and job.state == "complete"
        assert jobs.recent(source)[0]["finished"] == 4
        app = SimpleNamespace(futures=BranchLibrary(), select=lambda *_: source)
        request = dict(row=0, column=2, pass_index=0)
        found = job.open(app, request)
        lab = app.futures.find(found["lab"], source)
        assert lab.nodes[found["node"]].action["policy"] == "scan"
        assert lab.nodes[found["ref"]].action["policy"] == "withheld"
        with pytest.raises(RequestError):
            job.open(app, dict(request, pass_index=1))
        jobs.discard(job)
        assert not jobs.recent(source)
    finally:
        jobs.close()
