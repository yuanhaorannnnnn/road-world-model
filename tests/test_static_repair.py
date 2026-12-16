import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from roadworld.scene import file_sha256
from roadworld.static_repair import check_native, probe_mask, repair_static, source_context
from tools.repair_view import read_mask, run, summarize


def camera_fixture():
    k = np.array([[8.0, 0, 3.0], [0, 8.0, 3.0], [0, 0, 1.0]])
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[:, 0, 3] = 0.0625
    shape = (2, 6, 6)
    return SimpleNamespace(
        height=6,
        width=6,
        K=k,
        poses=poses,
        groups=["front", "front"],
        source_optical=k @ poses[:, :3, :3].transpose(0, 2, 1),
        pixels=np.broadcast_to(40 * np.arange(6, dtype=np.uint8)[None, None, :, None], (*shape, 3)).copy(),
        layers=np.ones(shape, np.uint8),
        depths=np.full(shape, 2, np.float32),
        views=[
            dict(frame=str(i), height=6, capture_id=str(i), source_sha256={"image": str(i) * 64})
            for i in range(2)
        ],
    )


def predict(cam, *, target="7", digest="f" * 64, z=2.0, shift=0):
    mask = np.zeros((6, 6), bool)
    mask[2, 2] = True
    return repair_static(
        cam,
        np.eye(4),
        np.full((6, 6), z, np.float32),
        mask,
        capture_id=target,
        image_sha256=digest,
        shift_left_m=shift,
    )


def test_known_subpixel_translation_and_provenance():
    cam = camera_fixture()
    before = [a.copy() for a in (cam.pixels, cam.poses, cam.depths, cam.layers)]
    repaired = predict(cam)
    assert repaired.supported.tolist() == [True]
    assert repaired.flat.tolist() == [14]
    assert repaired.rgb.tolist() == [[70] * 3]
    assert repaired.projected.tolist() == repaired.nearest.tolist() == [[80] * 3]
    assert repaired.contributors.tolist() == repaired.interpolated.tolist() == [3]
    assert repaired.uv.tolist() == [[[2.25, 2.5], [2.25, 2.5]]]
    assert repaired.risk.tolist() == [0]
    assert 0 < repaired.confidence[0] < 1
    for old, new in zip(before, (cam.pixels, cam.poses, cam.depths, cam.layers)):
        np.testing.assert_array_equal(old, new)


@pytest.mark.parametrize("defect", ["sky", "dynamic", "missing_depth", "foreground", "padded_row"])
def test_never_interpolate_across_a_bad_texel(defect):
    cam = camera_fixture()
    cam.pixels[:, 2, 1] = 255
    if defect in ("sky", "dynamic"):
        cam.layers[:, 2, 1] = 2 if defect == "sky" else 0
    elif defect == "padded_row":
        for view in cam.views:
            view["height"] = 3
    else:
        cam.depths[:, 2, 1] = np.nan if defect == "missing_depth" else 0.1
    result = predict(cam)
    assert result.rgb.tolist() == result.projected.tolist() == [[80] * 3]
    assert result.interpolated.tolist() == [0]
    assert result.risk.tolist() == [4]


def test_no_geometry_no_sample_no_score():
    cam = camera_fixture()
    for z in (np.nan, np.inf, -1.0, 0.0):
        result = predict(cam, z=z)
        assert result.reason.tolist() == [1]
        assert not result.rgb.any() and not result.confidence.any()
    cam.layers[:, 2, 2] = 0
    result = predict(cam)
    assert result.reason.tolist() == [2]
    assert np.isnan(result.uv).all() and not result.weights.any()
    summary = summarize(
        np.zeros((1, 3), np.uint8), np.ones(1, np.uint8), result, result, np.zeros(1, np.uint8)
    )
    assert summary["scores"]["repair"] == {"mae": None, "pixels": 0, "absolute_error": 0}
    assert summary["counts"]["static_missing"] == 1


def test_alternate_only_if_no_primary_and_risk_flags():
    cam = camera_fixture()
    cam.groups[1] = "side"
    cam.pixels[1] = 250
    result = predict(cam)
    assert result.contributors.tolist() == [1]
    assert result.risk.tolist() == [1]
    cam.layers[0] = 0
    result = predict(cam)
    assert result.rgb.tolist() == [[250] * 3]
    assert result.risk.tolist() == [1 | 8]
    cam.groups[1] = "front"
    cam.layers[0] = 1
    assert predict(cam).risk.tolist() == [2]


def test_reject_target_reuse_even_from_other_sensor_and_duplicate_source():
    cam = camera_fixture()
    cam.groups[1] = "unrelated"
    for target, digest in (("01", "f" * 64), ("2", "1" * 64)):
        with pytest.raises(ValueError, match="reused"):
            predict(cam, target=target, digest=digest)
    cam.views[1]["source_sha256"]["image"] = "0" * 64
    with pytest.raises(ValueError, match="duplicate"):
        predict(cam)


def test_negative_control_and_native_tamper_detection():
    cam = camera_fixture()
    with pytest.raises(ValueError, match="vertical"):
        predict(cam, shift=1.0)
    result = predict(cam)
    frame = SimpleNamespace(
        ray_source=np.zeros((6, 6), np.uint8),
        contributors=np.zeros((6, 6), np.uint8),
        rgb=np.zeros((6, 6, 3), np.uint8),
    )
    frame.ray_source[2, 2] = 2
    frame.contributors[2, 2] = 3
    frame.rgb[2, 2] = 80
    check_native(result, frame)
    for field in ("contributors", "ray_source", "rgb"):
        data = getattr(frame, field)
        data[2, 2] += 1
        with pytest.raises(ValueError, match="disagree"):
            check_native(result, frame)
        data[2, 2] -= 1


def test_mask_shape_and_binary_input(tmp_path):
    assert probe_mask(640, 960).sum() == 48000
    path = tmp_path / "input.png"
    for image in (np.zeros((8, 8), np.uint8), np.ones((8, 8), np.uint8), np.zeros((8, 8, 3), np.uint8)):
        Image.fromarray(image).save(path)
        with pytest.raises(ValueError, match="mask"):
            read_mask(path, (8, 8))


def _fixture(tmp_path: Path, synthetic=True):
    world = tmp_path / "world"
    world.mkdir()
    np.savez(world / "points.npz", points=[[10.0, 0, 0]], normals=[[-1.0, 0, 0]], radius_m=[0.1])
    np.savez(
        world / "mesh.npz",
        vertices=[[5.0, -6, -6], [5.0, 6, -6], [5.0, 6, 6], [5.0, -6, 6]],
        triangles=[[0, 1, 2], [0, 2, 3]],
    )
    np.savez(world / "grid.npz", valid_cells=[[True]])
    (world / "cal.json").write_text("{}")
    manifest = dict(
        id="private-road",
        schema_version=1,
        source=dict(synthetic=synthetic),
        rgb=dict(renderer="points"),
        spawn=dict(x_m=0, y_m=0, yaw_rad=0),
        calibration="cal.json",
        lidar=dict(surface="points.npz"),
        contact=dict(mesh="mesh.npz", coverage="grid.npz"),
        derived_sha256={p.name: file_sha256(p) for p in world.iterdir()},
    )
    (world / "manifest.json").write_text(json.dumps(manifest))
    version = file_sha256(world / "manifest.json")
    folder = tmp_path / "appearance" / version
    folder.mkdir(parents=True)
    shape = (2, 96, 96)
    np.save(
        folder / "pixels.npy",
        np.broadcast_to(np.arange(96, dtype=np.uint8)[None, None, :, None], (*shape, 3)),
    )
    np.save(folder / "layers.npy", np.ones(shape, np.uint8))
    np.save(folder / "depths.npy", np.full(shape, 5.0, np.float32))
    pose = np.array([[0.0, 0, 1, 0], [-1.0, 0, 0, 0], [0.0, -1, 0, 0], [0.0, 0, 0, 1]])
    k = [[64.0, 0, 48.0], [0, 64.0, 48.0], [0, 0, 1.0]]
    views = []
    for i in range(2):
        p = pose.copy()
        p[1, 3] = (2 * i - 1) * 0.05
        views.append(
            dict(
                frame=f"s{i}",
                capture_id=f"s{i}",
                camera_id="front",
                world_from_camera=p.tolist(),
                K=k,
                height=96,
                source_sha256=dict(image=str(i) * 64),
            )
        )
    index = dict(
        schema="roadworld.appearance.v1",
        world=manifest["id"],
        version=version,
        width=96,
        views=views,
        sha256={p.name: file_sha256(p) for p in folder.iterdir()},
    )
    (folder / "index.json").write_text(json.dumps(index))
    source = tmp_path / "inputs"
    source.mkdir()
    Image.fromarray(np.zeros((96, 96), np.uint8)).save(source / "zero.png")
    frames = {}
    for name, value in (("secret-a", 150), ("secret-b", 20)):
        Image.fromarray(np.full((96, 96, 3), value, np.uint8)).save(source / (name + ".png"))
        frames[name] = dict(
            image=name + ".png",
            sky_mask="zero.png",
            dynamic_mask="zero.png",
            world_from_camera=pose.tolist(),
            K=k,
            size=[96, 96],
            distortion_k1_k2_p1_p2_k3=[0] * 5,
            camera_id="front",
            capture_id=name,
        )
    rig = source / "rig.json"
    rig.write_text(
        json.dumps(dict(schema="roadworld.rig.v1", world=manifest["id"], version=version, frames=frames))
    )
    return world, folder.parent, rig


def test_offline_study_does_not_predict_from_reference(tmp_path):
    world, appearance, rig = _fixture(tmp_path)
    out = tmp_path / "result"
    mask = tmp_path / "mask.png"
    Image.fromarray(probe_mask(96, 96).astype(np.uint8) * 255).save(mask)
    report = run(world, appearance, ["secret-a", "secret-b"], out, rig_path=rig, mask_path=mask)
    assert report["rows"][0]["scores"]["repair"]["mae"] != report["rows"][1]["scores"]["repair"]["mae"]
    assert report["summary_sha256"] == file_sha256(out / "summary.json")
    assert not any(
        word in (out / "summary.json").read_text() for word in ("secret", "private", "sha256", "pose")
    )
    for row in report["rows"]:
        folder = out / row["directory"]
        for name, digest in row["artifacts_sha256"].items():
            assert file_sha256(folder / name) == digest
        with np.load(folder / "evidence.npz", allow_pickle=False) as data:
            assert (data["risk"] & 16).all()
            assert (data["native_source"] == 5).all()
            assert np.any(data["rgb"] != data["shifted_rgb"])
        observed = np.asarray(Image.open(folder / "input.png"))
        restored = np.asarray(Image.open(folder / "repaired.png"))
        hidden = np.asarray(Image.open(folder / "mask.png")) > 0
        assert not observed[hidden].any() and restored[hidden].any()
        np.testing.assert_array_equal(restored[~hidden], observed[~hidden])
    assert file_sha256(out / "000/evidence.npz") == file_sha256(out / "001/evidence.npz")
    with pytest.raises(FileExistsError):
        run(world, appearance, ["secret-a"], out, rig_path=rig)


def test_real_unknown_split_leaves_no_output(tmp_path):
    world, appearance, rig = _fixture(tmp_path, synthetic=False)
    out = tmp_path / "result"
    with pytest.raises(ValueError, match="geometry split"):
        run(world, appearance, ["secret-a"], out, rig_path=rig)
    assert not out.exists()


def test_context_in_only_one_interpolated_corner_is_marked():
    cam = camera_fixture()
    result = predict(cam)
    cam.context = object()
    cache = {0: np.ones((6, 6), bool), 1: np.ones((6, 6), bool)}
    cache[1][2, 1] = False
    flags = source_context(cam, result, cache)
    assert flags.tolist() == [2]
    summary = summarize(result.rgb, np.ones(1, np.uint8), result, result, flags)
    assert summary["counts"]["source_context_static"] == 1
    assert summary["scores"]["primary_sources"]["mae"] is None
    assert summary["scores"]["context_sources"]["mae"] == 0.0
    cam.layers[1, 2, 1] = 0
    assert source_context(cam, predict(cam), cache).tolist() == [0]


def test_target_layers_only_affect_scores_and_never_grant_support():
    result = predict(camera_fixture())
    for layer, key in ((0, "excluded_support"), (2, "sky_support")):
        summary = summarize(result.rgb, np.full(1, layer, np.uint8), result, result, np.zeros(1, np.uint8))
        assert summary["counts"]["unscored_support"] == summary["counts"][key] == 1
        assert summary["scores"]["repair"]["mae"] is None


def test_source_digest_or_mask_failure_does_not_publish_a_partial_study(tmp_path):
    world, appearance, rig = _fixture(tmp_path)
    out = tmp_path / "output"
    wrong = tmp_path / "wrong.png"
    Image.fromarray(np.full((10, 10), 255, np.uint8)).save(wrong)
    with pytest.raises(ValueError, match="mask"):
        run(world, appearance, ["secret-a"], out, rig_path=rig, mask_path=wrong)
    assert not out.exists()
    pixels = next(appearance.glob("*/pixels.npy"))
    with pixels.open("ab") as f:
        f.write(b"altered")
    with pytest.raises(ValueError, match="appearance file changed"):
        run(world, appearance, ["secret-a"], out, rig_path=rig)
    assert not out.exists()
    assert not list(tmp_path.glob(".repair-*"))


def test_recorded_geometry_holdout_is_checked_before_any_output(tmp_path):
    world, appearance, rig = _fixture(tmp_path, synthetic=False)
    manifest = json.loads((world / "manifest.json").read_text())
    manifest["source"].update(check_indices=[8])
    (world / "manifest.json").write_text(json.dumps(manifest))
    folder = next(appearance.iterdir())
    version = file_sha256(world / "manifest.json")
    folder.rename(appearance / version)
    data = json.loads(rig.read_text())
    data["version"] = version
    data["frames"]["secret-a"]["capture_id"] = "4"
    rig.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="not reserved"):
        run(world, appearance, ["secret-a"], tmp_path / "result", rig_path=rig)
    assert not (tmp_path / "result").exists()
