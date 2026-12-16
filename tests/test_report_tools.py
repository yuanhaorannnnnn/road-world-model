"""Independent offline checks of measurements and experiment manifests."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest

from tools.verify_measurement import verify
from tools.verify_transfer import plan


def records():
    depth = np.array([[5, 4, np.nan]], dtype="<f4")
    files = {
        "color.jpg": b"opaque JPEG bytes",
        "depth.f32": depth.tobytes(),
        "support.u8": bytes([2, 7, 8]),
        "contributors.u8": bytes([2, 3, 1]),
        "sensitivity.u8": bytes([0, 2, 0]),
    }
    shared = dict(
        world="example",
        version="f" * 64,
        renderer=dict(provider="projective"),
        width=3,
        height=1,
        K=[[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]],
        world_from_camera=[[0, 0, 1, 3], [-1, 0, 0, 1], [0, -1, 0, 2], [0, 0, 0, 1]],
        sha256={k: sha256(v).hexdigest() for k, v in files.items()},
    )
    meta = dict(
        schema="roadworld.view.v1",
        **shared,
        counts=[0, 0, 1, 0, 0, 0, 0, 1, 1],
        reprojection={"views": ["x", "y"]},
    )
    receipt = dict(
        schema="roadworld.measurement.v1",
        **shared,
        pixel_centres="u+0.5, v+0.5",
        delta_m=[-1, -4, 0],
        distance_m=17**0.5,
        points=[
            dict(
                pixel=[0, 0],
                xyz_m=[8, 1, 2],
                range_m=5,
                source=2,
                optical_z_m=5,
                ground_z_m=None,
                donors=["y"],
                sensitivity=0,
            ),
            dict(
                pixel=[1, 0],
                xyz_m=[7, -3, 2],
                range_m=32**0.5,
                source=7,
                optical_z_m=4,
                ground_z_m=None,
                donors=["x", "y"],
                sensitivity=2,
            ),
        ],
    )
    return receipt, {**files, "view.json": json.dumps(meta)}


def package(files):
    out = BytesIO()
    with ZipFile(out, "w") as archive:
        for k, v in files.items():
            archive.writestr(k, v)
    return out


def test_offline_receipt_checks_pixels_in_vehicle_axes_and_skips_missing_ground():
    receipt, files = records()
    result = verify(receipt, package(files))
    assert result["observation_checked"] and not result["contact_checked"]
    assert result["distance_m"] == pytest.approx(17**0.5)
    single = {**receipt, "points": receipt["points"][:1], "delta_m": None, "distance_m": None}
    assert verify(single, package(files))["distance_m"] is None
    with pytest.raises(ValueError, match="bytes changed"):
        verify(receipt, package({**files, "color.jpg": b"different"}))
    with pytest.raises(ValueError, match="identity"):
        verify({**receipt, "world": "another"}, package(files))
    with pytest.raises(ValueError, match="distance_m"):
        verify({**receipt, "distance_m": 3}, package(files))


@pytest.mark.parametrize(
    ("k", "v"),
    [
        ("xyz_m", [8, 2, 2]),
        ("pixel", [2, 0]),
        ("pixel", [-1, 0]),
        ("pixel", [0.5, 0]),
        ("source", 4),
        ("sensitivity", 1),
        ("optical_z_m", np.nan),
        ("donors", ["x"]),
        ("range_m", 4),
    ],
)
def test_offline_receipt_rejects_unsupported_or_modified_sample(k, v):
    receipt, files = records()
    receipt["points"][0][k] = v
    with pytest.raises(ValueError):
        verify(receipt, package(files))


def test_cli_plan_does_not_resolve_unselected_versions_or_substitute_different_inputs():
    entries = [dict(id=i, title=i, available=True, version=i * 64) for i in "ab"]
    catalog = dict(worlds=entries)
    spec, rows = plan(catalog, None, {"offset_m": -3.5, "path": "heading"})
    assert len(rows) == 2 and spec["maneuver"]["offset_m"] == -3.5
    valid = {**spec, "worlds": rows}
    rows[1].update(checked=False, version="expired")
    rows[0]["result"] = dict(
        schema="roadworld.transfer-row.v1",
        name=spec["name"],
        inputs=spec["maneuver"],
        world="a",
        version="a" * 64,
    )
    assert plan(catalog, valid, None) == (spec, rows[:1])
    for bad in (
        dict(version="expired"),
        dict(checked="false"),
        dict(result={}),
        dict(result={**rows[0]["result"], "inputs": {}}),
    ):
        changed = deepcopy(valid)
        changed["worlds"][0].update(bad)
        with pytest.raises(ValueError):
            plan(catalog, changed, None)
