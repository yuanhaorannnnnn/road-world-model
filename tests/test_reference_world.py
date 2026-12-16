"""End-to-end architecture checks independent of a recorded dataset."""

import json
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from roadworld.api import Application
from roadworld.appearance import ProjectiveCamera
from roadworld.depth_checks import context_sensitivity
from roadworld.engines import open_engines
from roadworld.extended_color import extended_frame
from roadworld.evidence import read_evidence
from roadworld.runtime import chase_camera, pose_matrix
from roadworld.view import capture, capture_pose, preview_frame, validate_additional
from tools.verify_measurement import read_observation
from tools.verify_extended_color import verify as evaluate_additional
from tools.build_reference_world import KEY, generate


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("reference")
    version = generate(root)
    folder = root / "worlds" / KEY
    engines, status = open_engines(folder, None, None, 640, 12, appearance_dir=root / "appearance")
    assert status["ready"], status.get("error")
    app = Application(
        engines, status, library=root / "worlds", evidence=root / "evidence", appearance=root / "appearance"
    )
    assert not app.library_errors
    return SimpleNamespace(root=root, version=version, engines=engines, app=app)


def test_launch_pose_reuses_the_live_camera_extrinsic_exactly_once(fixture):
    f = fixture
    world = f.app.primary
    assert world.version == f.version and world.describe()["synthetic"]
    inspect = f.engines.inspect_camera
    origin = inspect()
    start = pose_matrix(f.engines.spawn, [0, 0, 0, 1])
    reference = None
    for name, pose in [
        ("origin", origin),
        ("chase", chase_camera(start)),
        ("oblique", capture_pose(origin, 0, {"yaw_deg": 17, "left_m": 1.42})),
        ("reverse", capture_pose(origin, 0, {"yaw_deg": 180})),
    ]:
        # A direct optical renderer with an identity rig must reproduce the
        # same image as the non-identity vehicle rig at that optical pose.
        actual, k, risk = inspect(pose)
        if reference is None:
            config = dict(width=640, height=400, K=k, ego_from_camera=np.eye(4))
            reference = ProjectiveCamera(world.package, world.manifest, config, world.appearance)
        reference.parallel = False
        expected = reference.draw(pose, 0)
        reference.parallel = True
        parallel = reference.draw(pose, 0)
        assert parallel.reprojection == expected.reprojection == actual.reprojection
        for key in ("depth_z_m", "rgb", "ray_source", "contributors"):
            np.testing.assert_array_equal(
                getattr(actual, key), getattr(expected, key), err_msg=name + " " + key
            )
            np.testing.assert_array_equal(getattr(parallel, key), getattr(expected, key))
        np.testing.assert_array_equal(risk, context_sensitivity(reference.context, expected))
        if name == "origin":
            assert (risk > 0).any()
            assert actual.jpeg(94) == world.cover()


def test_navigation_frame_is_exactly_the_inspectable_observation(fixture):
    world = fixture.app.primary
    move = dict(forward_m=8.25, up_m=2, pitch_deg=-11, left_m=-1.2, yaw_deg=5)
    image, data = preview_frame(world, move)
    with ZipFile(BytesIO(capture(world, {"world_from_camera": data["world_from_camera"]}))) as archive:
        measurement = json.loads(archive.read("view.json"))
        assert "sensitivity.u8" in archive.namelist()
        assert data["jpeg_sha256"] == measurement["sha256"]["color.jpg"]
        assert image == archive.read("color.jpg")
        for prop in ("reprojection", "counts", "world_from_camera", "renderer", "K"):
            assert measurement[prop] == data[prop]


def test_explicit_extra_colour_preserves_all_previous_donors_and_both_depth_planes(fixture):
    f = fixture
    world = f.app.primary
    pose = f.engines.inspect_camera()
    before, k, risk = f.engines.inspect_camera(pose)
    after, _, risk2 = f.engines.inspect_camera(pose, extended=True)
    again, _, _ = f.engines.inspect_camera(pose)
    use = after.extra_ids != 0
    assert use.any()
    assert not np.any(before.contributors[use])
    assert np.array_equal(after.ray_source, before.ray_source + use)
    assert np.array_equal(after.rgb[~use], before.rgb[~use])
    assert np.array_equal(again.rgb, before.rgb)
    assert np.array_equal(after.contributors, before.contributors)
    assert before.depth_z_m.tobytes() == after.depth_z_m.tobytes()
    assert before.actor_depth().tobytes() == after.actor_depth().tobytes()
    assert np.array_equal(risk, risk2)
    meta, arrays = read_observation(BytesIO(capture(world, {"extended": True})))
    assert np.array_equal(arrays["additional.u16"], after.extra_ids)
    assert meta["additional_views"] == list(after.extra_names)
    assert meta["sha256"]["color.jpg"] == preview_frame(world, {"extended": True})[1]["jpeg_sha256"]
    invalid = after.extra_ids.copy()
    invalid[use] = len(after.extra_names) + 1
    with pytest.raises(ValueError, match="table"):
        validate_additional(meta, invalid)
    config = dict(width=before.rgb.shape[1], height=before.rgb.shape[0], K=k, ego_from_camera=np.eye(4))
    cam = ProjectiveCamera(f.root / "worlds" / KEY, world.manifest, config, f.root / "appearance" / f.version)
    assert np.array_equal(extended_frame(cam, before).extra_ids, after.extra_ids)


def test_additional_donor_control_is_evaluated_on_the_common_subset(fixture):
    f = fixture
    source = f.root / "inputs" / KEY
    report = evaluate_additional(
        f.root / "worlds" / KEY,
        f.root / "appearance",
        source,
        ["axis-37", "offset-37"],
        rig_path=source / "checks.json",
    )
    s = report["summary"]
    assert 0 < s["shift_vs_unshifted"]["pixels"] <= s["additional"]["pixels"]
    assert sum(s[k]["pixels"] for k in ("mesh", "surface", "context")) == s["additional"]["pixels"]
    for row in report["frames"].values():
        assert row["added"] == row["added_sky"] + row["added_invalid"] + row["metrics"]["additional"][0]


def test_sample_reports_are_bound_to_independent_poses_and_original_samples(fixture):
    f = fixture
    doc = f.app.appearance_checks[KEY]
    assert doc["pose_scope"] == "synthetic cameras only"
    assert len(doc["rows"]) == 8
    groups = doc["camera_shift"]["stats"]["groups"]
    assert len(groups) == 2
    for stats in groups.values():
        assert stats["count"] > 0
        for metric in ("rgb_mae", "absrel"):
            assert stats["original"][metric] < stats["displaced"][metric]
    depth = f.app.depth_checks[KEY]
    assert depth["stats"]["measured"]["count"] > 0
    assert (
        depth["stats"]["sensitive"]["count"] + depth["stats"]["other"]["count"]
        == depth["stats"]["measured"]["count"]
    )
    assert depth["geometry_holdout"] == "unknown"
    with pytest.raises(FileExistsError):
        generate(f.root)


def test_aggregate_depth_errors_are_recomputed_from_samples(fixture, tmp_path):
    p = fixture.root / "evidence" / (fixture.version + ".context-check.json")
    report = json.loads(p.read_text())
    report["stats"]["measured"]["p95"] = 999
    invalid = tmp_path / "check.json"
    invalid.write_text(json.dumps(report))
    invalid.with_suffix(".npz").write_bytes(p.with_suffix(".npz").read_bytes())
    with pytest.raises(ValueError, match="disagree"):
        read_evidence(invalid, fixture.app.primary, "context-check")
    invalid.with_suffix(".npz").write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        read_evidence(invalid, fixture.app.primary, "context-check")
