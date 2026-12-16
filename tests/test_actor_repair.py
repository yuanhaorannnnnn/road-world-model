"""Reject unsupported edits and make every accepted atlas RGB replayable."""

from dataclasses import replace
import json
import sys

import numpy as np
from PIL import Image
import pytest

from roadworld.actor_fit import View, train
from roadworld.actor_library import ObjectLibrary
from roadworld.actor_projection import Colours
from roadworld.actor_repair import DEFECTS, audit_repair, propose, repair
from roadworld.actor_splats import ObjectModel
from roadworld.scene import file_sha256
from tools.generate_actor_capture import create
from tools.repair_actor import main


def _fixture(values=(220, 30, 31, 32)):
    n = len(values)
    matrix = np.eye(4)
    matrix[2, 3] = 5
    K = np.array([[12.0, 0, 4], [0, 12, 4], [0, 0, 1]])
    crops = np.zeros((n, 8, 8, 4), np.uint8)
    crops[:, :, :, :3] = np.array(values)[:, None, None, None]
    crops[:, :, :, 3] = 255
    views = [
        View(
            str(i),
            "cam",
            float(i),
            "fit",
            K,
            matrix,
            np.dstack((image.astype(np.float32) / 255, np.ones((8, 8), np.float32))),
        )
        for i, image in enumerate(crops)
    ]
    atlas = Colours(
        np.repeat(matrix[None], n, 0),
        np.repeat(K[None], n, 0),
        np.full((n, 2), 8, np.int32),
        crops.reshape(-1, 4),
        np.tile(np.array([5, 0.01], np.float32), (n * 64, 1)),
    ).validate()
    model = ObjectModel(
        np.ones(3, np.float32),
        np.zeros((1, 3), np.float32),
        np.eye(3, dtype=np.float32)[None] * 0.01,
        np.ones((1, 4), np.float32),
        atlas,
    ).validate()
    return model, views


def _box(stamp="0", box=(0, 0, 8, 8)):
    return {"schema": DEFECTS, "regions": [dict(capture_id=stamp, camera_id="cam", box=list(box))]}


def test_measured_donors_only_on_visible_requested_pixels():
    original, views = _fixture((230, 30, 32, 180))
    original.guide.colours[9, 3] = 0
    before = original.guide.colours.copy()
    marked = _box(box=(1, 1, 3, 3))
    marked["regions"] *= 2
    candidate, proof = propose(original, views, marked, estimator="single")
    np.testing.assert_array_equal(proof["target"], [9, 10, 17, 18])
    np.testing.assert_array_equal(proof["status"], [1, 0, 0, 0])
    np.testing.assert_array_equal(proof["support"], [0, 2, 2, 2])
    chosen = proof["selected"][1:]
    assert np.all(chosen // 64 == 2)
    np.testing.assert_array_equal(proof["after"][1:], before[chosen, :3])
    np.testing.assert_array_equal(original.guide.colours, before)
    changed = np.flatnonzero(np.any(candidate.guide.colours != before, axis=1))
    np.testing.assert_array_equal(changed, [10, 17, 18])
    np.testing.assert_array_equal(candidate.guide.colours[:, 3], before[:, 3])
    assert candidate.rgba is original.rgba and candidate.xyz is original.xyz


@pytest.mark.parametrize("reason", ["capture", "time", "image", "masked", "behind", "depth", "conflict"])
def test_single_group_occlusion_and_disagreement_refuse(reason):
    model, views = _fixture((230, 30, 32))
    if reason == "capture":
        views[2] = replace(views[2], stamp=views[1].stamp, sensor="other")
    if reason == "time":
        views[2] = replace(views[2], time_s=views[1].time_s)
    if reason == "image":
        views[2] = replace(views[2], target=views[1].target)
    if reason == "masked":
        model.guide.colours[128:, 3] = 127
    if reason == "behind":
        model.guide.matrices[2, 2, 3] = -5
    if reason == "depth":
        model.guide.moments[128:, 0] = 8
    if reason == "conflict":
        model.guide.colours[128:, :3] = 178
    candidate, proof = propose(model, views, _box(), estimator="single")
    assert np.all(proof["selected"] == -1)
    assert np.all(proof["status"] == (3 if reason == "conflict" else 2))
    np.testing.assert_array_equal(candidate.guide.colours, model.guide.colours)


def test_marked_defects_never_donate_to_each_other():
    model, views = _fixture((220, 221, 32))
    marked = _box()
    marked["regions"] += _box("1")["regions"]
    candidate, proof = propose(model, views, marked, estimator="single")
    assert np.all(proof["status"] == 2)
    assert np.all(proof["donors"][proof["donors"] >= 0] // 64 == 2)
    np.testing.assert_array_equal(candidate.guide.colours, model.guide.colours)


def test_diagnostic_needs_spatial_agreement_and_ignores_unchanged_colours():
    model, views = _fixture((29, 30, 31, 32))
    model.guide.colours[3 * 8 + 2, :3] = 230
    candidate, proof = propose(model, views, None)
    assert proof["status"][3 * 8 + 2] == 5
    np.testing.assert_array_equal(candidate.guide.colours, model.guide.colours)
    model.guide.colours[:64, :3] = 230
    result, proof = propose(model, views, None)
    assert proof["status"][3 * 8 + 2] == 0
    assert result.guide.colours[3 * 8 + 2, 0] == 31
    assert np.all(proof["status"][64:] != 0)


def test_reject_check_exposures_and_bad_boxes():
    model, views = _fixture()
    for region in (_box("missing"), _box(box=(-1, 0, 4, 5)), _box(box=(False, 0, 1, 1)), {}):
        with pytest.raises(ValueError):
            propose(model, views, region)
    views[1] = replace(views[1], split="check")
    with pytest.raises(ValueError, match="fit"):
        propose(model, views, _box(), estimator="single")


def test_run_library_replay_and_tamper_detection(tmp_path, monkeypatch, capsys):
    source, run, out = tmp_path / "source", tmp_path / "run", tmp_path / "result"
    spec = create(source, width=96)
    parent = train(source, run, steps=2, budget=300)
    frame = spec["frames"][0]
    boxes = dict(
        schema=DEFECTS,
        regions=[dict(capture_id=frame["capture_id"], camera_id=frame["camera_id"], box=[12, 8, 84, 56])],
    )
    path = tmp_path / "boxes.json"
    path.write_text(json.dumps(boxes))
    args = ["repair_actor.py", "--capture", str(source), "--run", str(run)]
    monkeypatch.setattr(sys, "argv", args + ["--regions", str(path), "--out", str(out)])
    main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["parent_sha256"] == file_sha256(run / "object.npz") == parent["sha256"]
    assert receipt["changed"] > 0
    assert receipt["before"]["silhouette_iou"] == receipt["after"]["silhouette_iou"]
    report = audit_repair(source, run, out)
    monkeypatch.setattr(sys, "argv", args + ["--audit", str(out)])
    main()
    assert json.loads(capsys.readouterr().out) == receipt
    library = ObjectLibrary(tmp_path)
    assert not library.errors and library.get(report["sha256"]).card["checks"] == 8
    with pytest.raises(FileExistsError):
        repair(source, run, out, regions=boxes)
    with pytest.raises(ValueError, match="original"):
        repair(source, out, tmp_path / "again", regions=boxes)
    with pytest.raises(ValueError, match="fit exposure"):
        check = next(f for f in spec["frames"] if f["split"] == "check")
        boxes["regions"][0].update(capture_id=check["capture_id"], camera_id=check["camera_id"])
        repair(source, run, tmp_path / "leaked", regions=boxes)
    proof = out / "provenance.npz"
    raw = proof.read_bytes()
    proof.write_bytes(raw + b"changed")
    with pytest.raises(ValueError, match="provenance"):
        audit_repair(source, run, out)
    proof.write_bytes(raw)
    checked = source / check["rgb"]
    im = np.array(Image.open(checked))
    im[0, 0] ^= 255
    Image.fromarray(im).save(checked)
    with pytest.raises(ValueError, match="capture differs"):
        audit_repair(source, run, out)


def test_default_equal_weights_are_estimates_with_explicit_weak_support():
    model, views = _fixture((220, 28, 29, 180))
    model.guide.colours[128 + 1, 3] = 0
    model.guide.colours[192 + 1, 3] = 0
    model.guide.colours[192 + 2, 3] = 0
    model.guide.colours[64 + 3 :: 64, 3] = 0
    result, p = propose(model, views, _box())
    np.testing.assert_allclose(p["weights"][0, :3], 1 / 3)
    assert p["weights"][1, 0] == 1 and not p["consensus"][1]
    assert p["consensus"][0] and p["consensus"][2]
    assert not p["weights"][3].any() and p["status"][3] == 2
    assert np.all(p["selected"] == -1)
    np.testing.assert_array_equal(result.guide.colours[:4, 0], [79, 28, 28, 220])
    np.testing.assert_array_equal(result.guide.colours[64:], model.guide.colours[64:])
    with pytest.raises(ValueError, match="detection"):
        propose(model, views, None, estimator="mean")


def test_diagnostics_replay_without_entering_object_library(tmp_path, monkeypatch, capsys):
    source, run, out = tmp_path / "source", tmp_path / "run", tmp_path / "diagnosis"
    create(source, width=96)
    parent = train(source, run, steps=2, budget=300)
    args = ["repair_actor.py", "--capture", str(source), "--run", str(run)]
    monkeypatch.setattr(sys, "argv", args + ["--detect", "--out", str(out)])
    main()
    streams = capsys.readouterr()
    receipt = json.loads(streams.out)
    assert receipt["sha256"] is None and receipt["warning"] in streams.err
    assert not (out / "report.json").exists() and not (out / "object.npz").exists()
    report = audit_repair(source, run, out)
    assert report["schema"] == "roadworld.actor-diagnostic.v1"
    assert list(ObjectLibrary(tmp_path).assets) == [parent["sha256"]]
    (out / "check-000.png").write_bytes(b"altered")
    with pytest.raises(ValueError, match="preview"):
        audit_repair(source, run, out)
