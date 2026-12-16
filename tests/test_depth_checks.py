"""Disjoint evidence, optical-Z semantics, and support sensitivity controls."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from roadworld.depth_checks import context_sensitivity, depth_stats
from roadworld import pose_checks
from roadworld.scene import file_sha256
from tools.verify_context import paired_pixels, scan_points


def test_reference_pixels_choose_nearest_forward_z_and_never_copy_an_absent_measurement():
    # Two positive points at the same pixel. A bystander behind the camera,
    # another on sky and another in an invalid mask cannot influence Z.
    points = np.array(
        [[2.5, 0.5, 2.0], [5.0, 1.0, 4.0], [-2.5, -0.5, -2.0], [4.5, 0.0, 2.0], [6.5, 0.0, 2.0]]
    )
    layers = np.array([[1, 1, 2, 0, 1]], np.uint8)
    before = np.array([[3.0, np.nan, np.nan, np.nan, np.nan]])
    after = np.array([[3.0, 2.5, 4.0, 5.0, 1.0]])
    result, count, matched = paired_pixels(points, np.eye(4), np.eye(3), layers, before, after, 3)
    np.testing.assert_array_equal(result, [[3, 1, 0, 2, 2.5, 3, 1]])
    assert count == 4 and matched == 1
    samples = np.column_stack((result, np.array([3])))
    split = depth_stats(samples)
    assert split["measured"]["p95"] == 0.25 and split["nearest"]["median"] == 0.5
    assert split["other"] == {"count": 0} and split["sensitive"]["count"] == 1
    empty = paired_pixels(points, np.eye(4), np.eye(3), layers, np.full_like(before, np.nan), after, 3)
    assert empty[0].shape == (0, 7) and empty[2] == 1
    with pytest.raises(ValueError, match="previously finite"):
        paired_pixels(points, np.eye(4), np.eye(3), layers, before, after + 1, 3)


def test_support_check_does_not_mutate_camera_or_original_depth():
    class Sensor:
        def __init__(self):
            self.radii = np.array([0.42, 0.25])

        def draw(self, pose, t, *, world_from_camera):
            assert pose is None
            np.testing.assert_array_equal(world_from_camera, np.eye(4))
            np.testing.assert_allclose(self.radii, [0.21, 0.125])
            return SimpleNamespace(depth_z_m=np.array([[np.nan, 8.0, 2.1, 2.5, np.nan, 4.0, 7.0]]))

    frame = SimpleNamespace(
        world_from_camera=np.eye(4),
        ray_source=np.array([[0, 2, 6, 6, 7, 7, 8]]),
        depth_z_m=np.array([[np.nan, 4.0, 2.0, 2.0, 3.0, 4.0, np.nan]]),
    )
    old = frame.depth_z_m.copy()
    sensor = Sensor()
    np.testing.assert_array_equal(context_sensitivity(sensor, frame), [[0, 0, 1, 3, 2, 1, 0]])
    np.testing.assert_array_equal(sensor.radii, [0.42, 0.25])
    np.testing.assert_array_equal(frame.depth_z_m, old)
    assert context_sensitivity(None, frame) is None


def test_depth_check_refuses_fit_data_before_reading_scan(tmp_path):
    meta = dict(
        dataset="Body-frame PLY sequence",
        check_indices=[8],
        inputs_sha256={"lidar/background/000002.ply": "fit"},
    )
    with pytest.raises(ValueError, match="fitted"):
        scan_points(tmp_path, meta, "2")


def test_pose_shift_same_support_and_tamper_detection(tmp_path):
    z = np.array([[5.0, 4.0, 3.0, 8.0, 0.0]])
    ref = np.full((1, 5, 3), 120, np.uint8)
    a = SimpleNamespace(rgb=ref - 1, depth_z_m=np.array([[5.0, 4.0, np.nan, 8.0, 3.0]]))
    b = SimpleNamespace(rgb=ref + 6, depth_z_m=np.array([[6.0, np.nan, 3.0, 4.0, 3.0]]))
    data, shared, total = pose_checks.pair(ref, z, np.ones(z.shape, bool), a, b)
    assert shared.tolist() == [[True, False, False, True, False]] and total == 4
    assert data[:, 0].tolist() == [0, 3]
    stats = pose_checks.summarize(data)
    assert stats["original"]["rgb_mae"] == 1 and stats["displaced"]["rgb_mae"] == 6
    assert stats["original"]["absrel"] == 0 and stats["displaced"]["absrel"] == pytest.approx(0.35)
    assert pose_checks.summarize(data[:0])["original"]["p95"] is None
    path = tmp_path / "test.appearance-check.json"
    archive = path.with_suffix(".pose.npz")
    np.savez_compressed(archive, view_0=data)
    row = dict(
        camera_group="unseen",
        visible_pair=2,
        static=4,
        reference_pixels=4,
        pixels=5,
        pose_errors=stats,
        registered_rgb=1.0,
        shifted_rgb=6.0,
    )
    doc = dict(
        rows=[row],
        camera_shift=dict(
            left_m=1.0,
            samples_sha256=file_sha256(archive),
            columns=pose_checks.COLUMNS,
            stats=pose_checks.summary([row], [data]),
        ),
    )
    assert pose_checks.validate_pose(path, doc) == doc
    bad = deepcopy(doc)
    bad["camera_shift"]["stats"]["pooled"]["original"]["p95"] = 0.8
    with pytest.raises(ValueError, match="pooled"):
        pose_checks.validate_pose(path, bad)
    archive.write_bytes(b"stale")
    with pytest.raises(ValueError, match="changed"):
        pose_checks.validate_pose(path, doc)
