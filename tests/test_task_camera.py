"""Exercise device isolation, real task delivery, and offline receipts with generated data."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import gc
import json
from threading import get_ident

import numpy as np
from PIL import Image
import pytest

from roadworld.engines import open_dynamics, open_engines
from roadworld.gpu import driver
from roadworld.gpu.stream import Staging
from roadworld.protocol import VehicleControl
from roadworld.runtime import Session, pose_matrix
from roadworld.scheduling import sensor_batches
from tools.benchmark_camera import measure, check
from tools.build_point_world import build
from tools.build_sample_world import sample


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    root = tmp_path_factory.mktemp("sensor") / "road"
    build(root, "urban", "Sensor fixture", *sample(), None, dict(dataset="generated", synthetic=True))
    return root


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("CUDA_VISIBLE_DEVICES", ""),
        ("CUDA_VISIBLE_DEVICES", "-1"),
        ("NVIDIA_VISIBLE_DEVICES", "void"),
        ("ROADWORLD_PORTABLE_SPLATS", "1"),
    ],
)
def test_disabled_device_never_switches_to_software(package, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    engines, status = open_engines(package, None, None, 192, 8)
    assert engines is None and not status["camera"]["ready"]
    assert "GPU" in status["error"] or "CPU" in status["error"]
    # Geometry-only jobs must remain available, with no camera.
    dynamics = open_dynamics(package)
    assert dynamics.height_at(*dynamics.spawn[:2]) is not None
    with pytest.raises(RuntimeError):
        dynamics.render_camera()


def test_bounded_decode_claims_only_requested_files():
    def load(row, limit):
        if row["key"] == "broken":
            raise ValueError("changed asset")
        return row["key"] if limit is None or row["size"] <= limit else None

    staging = Staging(load, capacity=2, bytes_per_tile=40)
    rows = [dict(key=k, size=n) for k, n in [("known", 1), ("broken", 1), ("big", 50), ("visible", 4)]]
    staging.predict(rows, {"known": 1})
    assert set(staging.jobs) == {"broken", "big"}
    # No error until the asset is actually requested.
    assert staging.take(rows[2]) == "big"
    with pytest.raises(ValueError, match="changed"):
        staging.take(rows[1])
    staging.predict([rows[-1]], {})
    assert staging.take(rows[-1]) == "visible"
    assert not staging.jobs


def test_owner_only_heap_policy_restored_even_on_error():
    initial = gc.get_threshold()
    enabled = gc.isenabled()
    with pytest.raises(ValueError):
        with sensor_batches(480) as active:
            assert gc.isenabled() == enabled and gc.get_threshold() == active
            assert active[1:] == initial[1:] and (active[0] >= 4096 or initial[0] == 0)
            raise ValueError("exit")
    assert gc.get_threshold() == initial and gc.isenabled() == enabled


def _no_software(*args, **kwargs):
    raise AssertionError("task entered legacy software renderer")


def test_two_lenses_one_gpu_no_stale_actor_or_context(package, monkeypatch):
    monkeypatch.setattr("roadworld.point_camera.PointCamera.draw", _no_software)
    monkeypatch.setattr("roadworld.composite.render_vehicles", _no_software)
    engines = [open_engines(package, None, None, w, 8)[0] for w in (192, 312)]

    def draw(i):
        e = engines[i % 2]
        camera = e.status["camera"]
        heading = [0.0, 0.0, np.sin(e.yaw / 2), np.cos(e.yaw / 2)]
        ego = pose_matrix(e.spawn, heading)
        actor = pose_matrix(e.front_spawn, heading) if i < 2 else None
        raw, stamp = e.render_camera(0.0, ego, actor, None, None)
        assert camera["runtime"] == "gpu" and camera["source_sha256"] == driver.source_key()
        assert camera["binary_sha256"] == sha256(driver.BINARY.read_bytes()).hexdigest()
        assert camera["codec"] == "nvJPEG" and camera["backend"] == "roadworld.gpu.oriented-discs.v1"
        with Image.open(BytesIO(raw)) as image:
            assert image.size == (camera["width"], camera["height"])
            image.load()
        assert bool(sum(stamp["actor_visible_pixels"].values())) == (actor is not None)
        return sha256(raw).hexdigest(), stamp

    expected = list(map(draw, range(4)))
    assert len(set(row[0] for row in expected)) == 4
    with ThreadPoolExecutor(5) as pool:
        ids = [0, 3, 1, 2, 3, 2, 0, 1] * 2
        assert list(pool.map(draw, ids)) == [expected[i] for i in ids]
        owners = list(pool.map(lambda _: driver.on_device(get_ident)(), ids))
        assert len(set(owners)) == 1 and get_ident() not in owners
    # A rejected pose does not leave the next client bound to a stale camera.
    with pytest.raises(ValueError):
        engines[0].inspect_camera(np.zeros((4, 4)))
    assert draw(0) == expected[0]


def test_wall_clock_never_enters_delivered_packets_or_trace(package):
    engine, _ = open_engines(package, None, None, 192, 8)
    captured = []

    def observe(packet):
        captured.append(packet)
        return VehicleControl(brake=1.0)

    sim = Session(
        replace(engine, controller="probe", controller_factory=lambda: observe), "solo", "cockpit"
    )
    try:
        assert "camera_metrics" not in sim.snapshot()
        for i in range(32):
            state = sim.advance({"steps": 2})
            stamp = state["observations"]["camera"]
            cost = state["camera_metrics"]
            assert cost["run_id"] == stamp["run_id"] == state["run_id"]
            assert cost["sequence"] == stamp["sequence"] == i + 1
            assert len(cost["render_ms"]) == min(i + 1, 30) and min(cost["render_ms"]) > 0
            assert cost["bytes"] == len(captured[-1]["camera"]["jpeg"])
            assert (
                "camera_metrics" not in captured[-1] and "render_ms" not in captured[-1]["camera"]["stamp"]
            )
            assert stamp["delivery_time_s"] <= captured[-1]["time_s"]
        # Plugin mutations must never alter the queue or the next HTTP response.
        scan = sim.observation("lidar")
        original = scan["origins_world_m"][0][0]
        captured[-1]["lidar"]["origins_world_m"][0][0] += 20.0
        scan["origins_world_m"][0][0] += 10.0
        assert sim.observation("lidar")["origins_world_m"][0][0] == original
        assert "render_ms" not in json.dumps(sim.trace())
        restart = sim.reset({"run_id": sim.run_id})
        assert "camera_metrics" not in restart
    finally:
        sim.close()


@pytest.mark.parametrize("moving", [False, True])
def test_benchmark_checks_both_delivery_and_image_receipts(package, tmp_path, moving, monkeypatch):
    folder = tmp_path / "frames"
    report = measure(package, folder, width=960, warm=3, count=8, hz=0, moving=moving, azimuth_steps=8)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    audit = check(folder)
    assert audit["received"] == 8 and audit["within_target_period"] is None
    assert (audit["displacement_m"] > 0) == moving
    altered = dict(report)
    altered["callback"] = {"p95_ms": 0.01}
    (folder / "summary.json").write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="summary differs"):
        check(folder)
    (folder / "summary.json").write_text(json.dumps(report))
    (folder / "first.jpg").write_bytes((folder / "last.jpg").read_bytes() + b"!")
    with pytest.raises(ValueError, match="sample changed"):
        check(folder)
