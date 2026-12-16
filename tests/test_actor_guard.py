"""Temporal repair must remain diagnostic and distinct from the original --detect."""

from dataclasses import replace
import json
import sys
import numpy as np
import pytest

from roadworld.actor_fit import View, train
from roadworld.actor_guard import diagnose_guarded
from roadworld.actor_projection import Colours
from roadworld.actor_repair import audit_repair, repair
from roadworld.actor_splats import ObjectModel
from roadworld.scene import file_sha256
from tools.generate_actor_capture import create
from tools.repair_actor import main


def _sequence(color=(158, 23, 70)):
    n, side = 7, 15
    crops = np.empty((n, side, side, 4), np.uint8)
    crops[:, :, :, :3] = np.arange(38, 45, dtype=np.uint8)[:, None, None, None]
    crops[:, :, :, 3] = 255
    crops[3, 5:10, 5:10, :3] = color
    pose = np.eye(4)
    pose[2, 3] = 5
    K = np.array([[16.0, 0, 7.5], [0, 16.0, 7.5], [0, 0, 1.0]])
    views = [
        View(
            str(i),
            "front",
            float(i),
            "fit",
            K,
            pose,
            np.dstack((a.astype(np.float32) / 255, np.ones((side, side), np.float32))),
        )
        for i, a in enumerate(crops)
    ]
    atlas = Colours(
        np.repeat(pose[None], n, 0),
        np.repeat(K[None], n, 0),
        np.full((n, 2), side, np.int32),
        crops.reshape(-1, 4),
        np.tile(np.array([5.0, 0.01], np.float32), (n * side * side, 1)),
    ).validate()
    model = ObjectModel(
        np.ones(3, np.float32),
        np.zeros((1, 3), np.float32),
        np.eye(3, dtype=np.float32)[None] * 0.01,
        np.ones((1, 4), np.float32),
        atlas,
    ).validate()
    return model, views


CENTRE = 3 * 225 + 7 * 15 + 7


def test_distinct_witnesses_never_supply_the_preview_color():
    model, views = _sequence()
    backup = model.guide.colours.copy()
    preview, p, e = diagnose_guarded(model, views)
    i = CENTRE
    assert e["review_only"] and e["guarded"] > 0 and p["status"][i] == 0
    donors = p["donors"][i]
    contributing = p["weights"][i] > 0
    assert list(donors[contributing] // 225) == [2, 4]
    assert p["weights"][i].sum() == 1
    assert set(donors[(donors >= 0) & ~contributing] // 225) == {0, 1, 5, 6}
    assert p["witness_before"][i] - p["witness_after"][i] >= 24
    np.testing.assert_array_equal(preview.guide.colours[i], [41, 41, 41, 255])
    np.testing.assert_array_equal(preview.guide.colours[:, 3], backup[:, 3])
    np.testing.assert_array_equal(model.guide.colours, backup)
    assert preview.xyz is model.xyz and preview.rgba is model.rgba


@pytest.mark.parametrize(
    "cause,flag",
    [
        ("boundary", 1),
        ("no_witness", 8),
        ("disagreement", 2),
        ("refuted", 16),
        ("glint", 256),
        ("near_text", 128),
        ("thin", 512),
    ],
)
def test_explain_refusals(cause, flag):
    model, views = _sequence((230, 233, 231) if cause == "glint" else (158, 23, 70))
    crops = model.guide.colours.reshape(7, 15, 15, 4)
    if cause == "boundary":
        views[3] = replace(views[3], time_s=-1.0)
    if cause == "no_witness":
        crops[[0, 1, 5, 6], :, :, 3] = 0
    if cause == "disagreement":
        crops[2, :, :, :3] = 170
    if cause == "refuted":
        crops[[0, 1, 5, 6], :, :, :3] = [158, 23, 70]
    if cause == "near_text":
        crops[2, 7, 8, :3] = [158, 23, 70]
    if cause == "thin":
        crops[3, :, :, :3] = 41
        crops[3, 7, 7, :3] = [158, 23, 70]
    preview, p, _ = diagnose_guarded(model, views)
    i = int(np.flatnonzero(p["target"] == CENTRE)[0])
    assert p["flags"][i] & flag
    np.testing.assert_array_equal(preview.guide.colours[CENTRE], model.guide.colours[CENTRE])
    assert not p["weights"][i].any()


def test_persistent_defect_is_not_identifiable():
    model, views = _sequence()
    model.guide.colours.reshape(7, 15, 15, 4)[:, 5:10, 5:10, :3] = [160, 23, 70]
    preview, _, summary = diagnose_guarded(model, views)
    assert summary["guarded"] == 0
    np.testing.assert_array_equal(preview.guide.colours, model.guide.colours)


def test_reject_check_group_and_duplicate_timestamp_vote():
    model, views = _sequence()
    with pytest.raises(ValueError, match="fit"):
        diagnose_guarded(model, [replace(views[0], split="check"), *views[1:]])
    views[1] = replace(views[1], time_s=2.0)
    views[5] = replace(views[5], stamp=views[4].stamp, sensor="right")
    _, proof, _ = diagnose_guarded(model, views)
    donors = proof["donors"][CENTRE]
    ids = donors[donors >= 0] // 225
    assert len(set(views[i].stamp for i in ids)) == len(ids)
    assert len(set(views[i].time_s for i in ids)) == len(ids)


def test_conservative_opt_in_and_legacy_compatibility(tmp_path, monkeypatch, capsys):
    capture, fit = tmp_path / "capture", tmp_path / "fit"
    create(capture, width=96)
    model = train(capture, fit, steps=2, budget=300)

    def command(*extra):
        monkeypatch.setattr(
            sys, "argv", ["repair_actor.py", "--capture", str(capture), "--run", str(fit), *map(str, extra)]
        )
        main()
        return json.loads(capsys.readouterr().out)

    for mode in ("plain", "guard"):
        out = tmp_path / mode
        options = ["--conservative"] if mode == "guard" else []
        result = command("--detect", "--out", out, *options)
        assert not (out / "object.npz").exists() and not (out / "report.json").exists()
        assert result["estimator"] == ("guarded" if mode == "guard" else "single")
        assert command("--audit", out) == result
        report = audit_repair(capture, fit, out)
        assert report["schema"] == (
            "roadworld.actor-guard-diagnostic.v1" if mode == "guard" else "roadworld.actor-diagnostic.v1"
        )
        if mode == "guard":
            assert "持续" in result["warning"] and "误改" in result["warning"]
            proof = out / "provenance.npz"
            proof.write_bytes(proof.read_bytes() + b"changed")
            with pytest.raises(ValueError, match="provenance"):
                audit_repair(capture, fit, out)
    assert file_sha256(fit / "object.npz") == model["sha256"]
    with pytest.raises(SystemExit):
        command("--regions", "unknown.json", "--conservative", "--out", tmp_path / "forbidden")
    with pytest.raises(ValueError, match="diagnostic"):
        repair(capture, fit, tmp_path / "invalid", regions={}, estimator="guarded")
