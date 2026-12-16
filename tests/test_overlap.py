"""Two-view invariants independent of a renderer or stored road assets."""

from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from roadworld.protocol import CAMERA_AXES
from tools.verify_overlap import View, compare, consistent, read, verify_bundle


def plane(dx=0.0):
    k = np.asarray([[4, 0, 2.5], [0, 4, 1.5], [0, 0, 1.0]])
    pose = np.eye(4)
    pose[0, 3] = dx
    z = np.full((3, 5), 4, dtype="<f4")
    rgb = np.broadcast_to(np.arange(5, dtype=np.uint8)[None, :, None] * 30, (3, 5, 3)).copy()
    info = dict(
        schema="roadworld.view.v1",
        world="plane",
        version="x",
        renderer="probe",
        width=5,
        height=3,
        camera_axes=CAMERA_AXES,
        sample_time_s=0,
        K=k.tolist(),
        world_from_camera=pose.tolist(),
    )
    return View(info, "memory", k, pose, z, rgb)


def encode(view):
    image = BytesIO()
    Image.fromarray(view.rgb).save(image, "JPEG")
    data = {"depth.f32": view.z.tobytes(), "support.u8": bytes([2] * 15), "color.jpg": image.getvalue()}
    meta = dict(
        view.info,
        counts=[0, 0, 15, 0, 0, 0, 0, 0, 0],
        sha256={k: sha256(v).hexdigest() for k, v in data.items()},
    )
    buffer = BytesIO()
    with ZipFile(buffer, "w") as z:
        z.writestr("view.json", json.dumps(meta))
        for key, value in data.items():
            z.writestr(key, value)
    return buffer.getvalue()


def test_translation_parallel_to_uniform_depth_does_not_change_depth():
    report = compare(plane(), plane())
    for side in ("ab", "ba"):
        q = report[side]
        assert q["source_finite"] == q["reported"]["paired"] == 15
        assert q["shared"] == q["displaced"]["paired"] == 12
        assert q["displaced"]["outside"] == 3
        assert q["reported"]["common"]["rgb_mae"] == 0
        assert q["displaced"]["common"]["rgb_mae"] == 30
        for p in ("reported", "displaced"):
            assert q[p]["common"]["p95_abs_m"] == 0
    # Browsers serialize float zeros as 0. Pixel counts remain exact integers.
    browser = json.loads(json.dumps(report), parse_float=lambda s: int(float(s)))
    assert consistent(report, browser)
    assert consistent(0.0, 0)
    assert not consistent(0, False)
    assert not consistent(12, 12.0)


def test_holes_and_disjoint_surfaces_stay_distinct():
    a, b = plane(), plane()
    b.z[:, 1] = np.nan
    b.z[:, 3] = 2
    q = compare(a, b)["ab"]
    assert q["reported"]["missing"] == q["displaced"]["missing"] == 3
    assert q["shared"] == 6
    assert q["reported"]["common"]["positive"] == 3
    assert q["reported"]["common"]["median_abs_m"] == 0
    assert q["reported"]["common"]["p95_abs_m"] == 2
    b.pose[2, 3] = 5
    q = compare(a, b)["ab"]
    assert q["reported"]["behind"] == 15
    assert q["reported"]["all_paired"] is q["displaced"]["common"] is None
    a.z[:] = np.nan
    report = compare(a, b)
    assert report["ab"]["source_finite"] == 0
    assert report["ba"]["reported"]["paired"] == 0


@pytest.mark.parametrize("key", ("world", "version", "sample_time_s", "renderer", "reprojection"))
def test_refuse_incompatible_views(key):
    a, b = plane(), plane()
    b.info[key] = {"additional_policy": "more"} if key == "reprojection" else "different"
    with pytest.raises(ValueError, match="different appearance|views differ"):
        compare(a, b)


def test_receipt_checks_input_order_digest_and_metrics(tmp_path):
    a, b = encode(plane()), encode(plane(1))
    result = compare(read(BytesIO(a)), read(BytesIO(b)))
    path = tmp_path / "pair.zip"

    def assemble(left=a, right=b):
        with ZipFile(path, "w") as z:
            z.writestr("a.zip", left)
            z.writestr("b.zip", right)
            z.writestr("overlap.json", json.dumps(result))

    assemble()
    assert verify_bundle(path) == result
    assemble(b, a)
    with pytest.raises(ValueError, match="comparison differs"):
        verify_bundle(path)
    result["ab"]["reported"]["common"]["rgb_mae"] += 1
    assemble()
    with pytest.raises(ValueError, match="comparison differs"):
        verify_bundle(path)
    result["ab"]["reported"]["common"]["rgb_mae"] -= 1
    result["ba"]["support_sha256"] = "0" * 64
    assemble()
    with pytest.raises(ValueError, match="comparison differs"):
        verify_bundle(path)


def test_invalid_camera_rejected():
    v = plane()
    v.info["world_from_camera"][1][1] = -1
    with pytest.raises(ValueError):
        read(BytesIO(encode(v)))
    v = plane()
    v.info["K"][2][0] = 0.1
    with pytest.raises(ValueError, match="pinhole"):
        read(BytesIO(encode(v)))
