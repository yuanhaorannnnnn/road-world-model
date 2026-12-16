"""Controlled CPU-only checks for district look-ahead and verified mesh staging."""

from concurrent.futures import Future
from functools import partial
from io import BytesIO
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from roadworld.district.geometry import verified
from roadworld.gpu import district, stream
from tools.corridor.mesh import Mesh


def test_pending_reservations_survive_jump_and_do_not_displace_ready_tiles(monkeypatch):
    def submit(*_):
        job = Future()
        job.set_running_or_notify_cancel()
        return job

    monkeypatch.setattr(stream, "_workers", SimpleNamespace(submit=submit))
    stage = stream.Staging(None, capacity=4, bytes_per_tile=10, budget=24)
    rows = [{"key": key} for key in "abcd"]
    stage.predict(rows, {})
    assert list(stage.jobs) == ["a", "b"]
    a, b = stage.jobs.values()
    a.set_result(SimpleNamespace(nbytes=5))
    stage.pump()
    # 5 packed + 10 reserved leaves only 9 bytes for the next job.
    assert list(stage.jobs) == ["a", "b"]
    stage.predict(rows[2:], {})
    assert list(stage.jobs) == ["a", "b"] and b.running()
    b.set_result(SimpleNamespace(nbytes=5))
    stage.pump()
    assert list(stage.jobs) == ["a", "b", "c"]
    stage.jobs["c"].set_result(SimpleNamespace(nbytes=2))
    stage.pump()
    assert list(stage.jobs) == ["a", "b", "c", "d"]
    assert sum(stage._cost(job) for job in stage.jobs.values()) == 22
    assert stage.take(rows[0]).nbytes == 5


def test_intermittent_prediction_reuses_completed_work_and_evicts_oldest():
    stage = stream.Staging(lambda row, _: row["key"], capacity=2)
    a, b, c = (dict(key=k) for k in "abc")
    stage.predict([a, a, b], {})
    for job in stage.jobs.values():
        job.result(timeout=5)
    stage.predict([], {})
    stage.predict([b, c], {})
    assert list(stage.jobs) == ["b", "c"]
    assert stage.take(b) == "b"
    assert stage.submitted == 3 and stage.ready == 1


def _photo(tmp_path):
    mesh = Mesh()
    photo = BytesIO()
    Image.new("RGB", (64, 64), "#334455").save(photo, format="JPEG")
    mat = mesh.material("Capture", texture=mesh.jpeg(photo.getvalue(), "still"))
    mesh.primitive(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        [[0, 1, 2]],
        mat,
        uv=[[0, 0], [1, 0], [0, 1]],
    )
    row = mesh.write(tmp_path, "cells/surface.glb", "surface")
    catalogue = SimpleNamespace(read=partial(verified, tmp_path))
    return row, partial(district._prepare, catalogue, {})


def test_packed_bytes_match_and_oversize_is_deferred_before_image_expansion(tmp_path, monkeypatch):
    row, load = _photo(tmp_path)
    original = load(row, None)
    cost = 3 * 14 * 4 + 3 * 4 + 64 * 64 * 4
    assert original.nbytes == cost
    packed = load(row, cost)
    assert packed.nbytes == cost
    for i in (1, 2, 4):
        assert np.array_equal(original[0][i], packed[0][i])
    assert original[0][0] == packed[0][0] and original[0][3] == packed[0][3]
    monkeypatch.setattr(district, "_decode", lambda _: pytest.fail("oversize texture expanded"))
    assert load(row, cost - 1) is None
    assert load(row, row["bytes"] - 1) is None


def test_corrupt_future_file_only_fails_when_consumed(tmp_path):
    row, load = _photo(tmp_path)
    path = tmp_path / row["key"]
    path.write_bytes(b"x" * row["bytes"])
    stage = stream.Staging(load)
    stage.predict([row], {})
    assert isinstance(stage.jobs[row["key"]].exception(timeout=5), ValueError)
    stage.predict([], {})
    with pytest.raises(ValueError, match="Changed contents"):
        stage.take(row)


def scene():
    d = district.District.__new__(district.District)
    d._reset_forecast()
    d.cache = {}
    d.doc = {"trees": {"oak": [{}, {}, {"key": "oak"}]}, "layers": {}}
    d.source = SimpleNamespace(
        canopy=np.array([[200., 90., 0.]]), instances=[{"family": "oak"}], transforms=[np.eye(4)]
    )
    return d


def test_prediction_includes_both_corner_crossings_and_shadow_tree():
    d = scene()
    d._blockers = lambda xy: [{"key": tuple(xy)}]
    rows = d._future_shadows(np.array([32., 32.]), np.array([96., 96.]))
    assert [r["key"] for r in rows] == [(96., 32.), "oak", (32., 96.), (96., 96.)]
    assert d._future_shadows(np.array([32., 32.]), np.array([32., 32.])) == ()


def test_motion_prediction_is_advisory_for_reverse_rests_rotation_and_teleports():
    d = scene()
    observations = []
    plans = []

    def potential(pose, *, margin=0.):
        observations.append((pose.copy(), margin))
        return [(0., {"key": len(observations)}, None, True)]

    d.source._potential = potential
    d.staging = SimpleNamespace(predict=lambda rows, cache: plans.append(rows), pump=lambda: None)
    pose = np.eye(4)
    pose[:3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]

    def predict(x):
        pose[0, 3] = x
        actual = pose.copy()
        d._predict(pose, district._centre(pose))
        assert np.array_equal(pose, actual)
        return observations[-1][0][0, 3]

    assert predict(0) > 0
    predict(0)
    assert len(plans) == 1
    assert predict(-3) < -3
    assert predict(-6) < -6
    assert {1, 2, 3} <= {r["key"] for r in plans[-1]}
    assert predict(1000) > 1000
    assert {r["key"] for r in plans[-1]}.isdisjoint({1, 2, 3})
    pose[:3, (0, 2)] *= -1
    assert predict(1000) < 1000
    assert all(margin > 0 for _, margin in observations)
    d._tile = lambda *_: SimpleNamespace(parts=[])
    d._visible(None, pose)
    assert observations[-1][1] == 0 and np.array_equal(observations[-1][0], pose)
