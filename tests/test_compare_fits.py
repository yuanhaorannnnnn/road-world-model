"""Pixel provenance, calibration, exposure order and support at a glance."""

from hashlib import sha256
import json

import numpy as np
import pytest

from roadworld.appearance import STATIC
from roadworld.image_evaluation import compare, pool
from roadworld.scene import file_sha256
from tools.compare_fits import compare_fits


def series(folder, *, frames=(2, 5), change=None, missing=0, delta=0):
    folder.mkdir()
    rows = []
    for i, v in enumerate(frames):
        A = np.full((1, 4, 3), v, np.uint8)
        z = np.full((1, 4), 0.9)
        data = dict(
            reference=A,
            mask=np.full(z.shape, STATIC, np.uint8),
            K=np.eye(3),
            pose=np.eye(4),
            shifted_pose=np.eye(4),
            texture_source=np.ones_like(z, np.uint8),
        )
        for name in ("points", "texture", "gaussian", "shifted"):
            data[name] = A.copy()
            data[name + "_z"] = z.copy()
        data["gaussian"][:, :missing] = v + delta
        data["gaussian_z"][:, :missing] = np.nan
        if change:
            change(data)
        p = folder / f"{i:04d}.npz"
        np.savez_compressed(p, **data)
        rows.append(
            dict(
                frame=f"{v}@0",
                capture=str(v),
                camera="0",
                group="0",
                size=[4, 1],
                archive_sha256=file_sha256(p),
                source_sha256={"image": sha256(A.tobytes()).hexdigest()},
                **compare(data),
            )
        )
    doc = dict(
        schema="roadworld.reconstruction-check.v1",
        world="quay",
        version="a" * 64,
        appearance="b" * 64,
        checkpoint_sha256="c" * 64,
        fit_sha256="d" * 64,
        calibration_sha256={"rig": "e" * 64},
        geometry_split="outside_fit_scans",
        shift_left_m=1.0,
        views=rows,
        total=pool(rows),
    )
    (folder / "report.json").write_text(json.dumps(doc))
    return folder


def test_pair_on_exact_shared_static_pixels_not_individual_means(tmp_path):
    a = series(tmp_path / "first", missing=1, delta=10)
    b = series(tmp_path / "second", frames=(5, 2), missing=2, delta=64)
    result = compare_fits({"before": a, "after": b})
    assert result["mae"] == dict(before=0, after=0)
    assert result["domains"]["common"]["pixels"] == 4
    assert result["domains"]["static"]["mae"] == dict(before=2.5, after=32)
    assert result["domains"]["other"]["mae"] == dict(before=5, after=64)
    assert result["views"][0]["capture"] == "2"
    assert result["views"][0]["gaussian_visible"] == dict(before=3, after=2)
    assert result["cameras"]["0"]["domains"] == result["domains"]
    data = json.loads((b / "report.json").read_bytes())
    assert result["views"][0]["common_sha256"] == data["views"][1]["common_sha256"]


def test_none_for_unobserved_domain(tmp_path):
    a = series(tmp_path / "a")
    b = series(tmp_path / "b", missing=4, delta=50)
    result = compare_fits({"a": a, "b": b})
    assert result["mae"] == dict(a=None, b=None)
    assert result["domains"]["static"]["mae"]["b"] == 50


@pytest.mark.parametrize(
    "field", ["K", "pose", "shifted_pose", "texture_source", "points_z", "texture", "mask"]
)
def test_reject_new_observations_even_when_recomputed(tmp_path, field):
    def change(data):
        data[field].flat[0] = 0 if field == "mask" else 7

    a = series(tmp_path / "a")
    b = series(tmp_path / "b", change=change)
    with pytest.raises(ValueError, match=field):
        compare_fits({"a": a, "b": b})


@pytest.mark.parametrize("frames", [(2,), (2, 2), (2, 4)])
def test_reject_omission_duplicate_and_swap(tmp_path, frames):
    a = series(tmp_path / "a")
    b = series(tmp_path / "b", frames=frames)
    with pytest.raises(ValueError, match="exposure"):
        compare_fits({"a": a, "b": b})


def test_reject_forged_score_and_calibration(tmp_path):
    a = series(tmp_path / "a")
    b = series(tmp_path / "b")
    report = b / "report.json"
    doc = json.loads(report.read_bytes())
    doc["calibration_sha256"] = {"rig": "f" * 64}
    report.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="calibration"):
        compare_fits({"a": a, "b": b})
    doc["views"][0]["common"] = 0
    report.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="scores"):
        compare_fits({"a": a, "b": b})
