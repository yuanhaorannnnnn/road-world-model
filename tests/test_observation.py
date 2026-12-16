from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import pytest

from roadworld.protocol import CAMERA_AXES
from tools.verify_observation import verify, VERTEX


def pair(tmp_path):
    jpg = BytesIO()
    Image.new("RGB", (3, 1), (130, 140, 150)).save(jpg, "JPEG")
    data = {
        "depth.f32": np.array([2, np.nan, 4], dtype="<f4").tobytes(),
        "color.jpg": jpg.getvalue(),
        "support.u8": bytes((2, 3, 7)),
        "sensitivity.u8": bytes((0, 0, 2)),
        "contributors.u8": bytes((2, 1, 3)),
    }
    info = dict(
        schema="roadworld.view.v1",
        world="test",
        version="x",
        width=3,
        height=1,
        camera_axes=CAMERA_AXES,
        K=[[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]],
        world_from_camera=[[0, 0, 1, 2], [-1, 0, 0, 3], [0, -1, 0, 1], [0, 0, 0, 1]],
        counts=[0, 0, 1, 1, 0, 0, 0, 1, 0],
        sha256={k: sha256(v).hexdigest() for k, v in data.items()},
    )
    raw = json.dumps(info).encode()
    view = tmp_path / "camera.zip"
    with ZipFile(view, "w") as z:
        z.writestr("view.json", raw)
        for key, blob in data.items():
            z.writestr(key, blob)
    xyz = np.zeros(2, dtype=VERTEX)
    xyz["x"] = [4, 6]
    xyz["y"] = [3, -1]
    xyz["z"] = 1
    for channel, value in zip(("red", "green", "blue"), Image.open(jpg).getpixel((0, 0))):
        xyz[channel] = value
    xyz["u"] = [0, 2]
    xyz["support"] = [2, 7]
    xyz["optical_z_m"] = [2, 4]
    xyz["sensitivity"] = [0, 2]
    xyz["contributors"] = [2, 3]

    def save(rows):
        path = tmp_path / "points.ply"
        PlyData(
            [PlyElement.describe(rows, "vertex")],
            byte_order="<",
            comments=("roadworld.observation-points.v1", "view_json_sha256 " + sha256(raw).hexdigest()),
        ).write(str(path))
        return path

    return view, xyz, save


def test_recompute_entire_raster_from_header_and_zip(tmp_path):
    view, xyz, save = pair(tmp_path)
    result = verify(view, save(xyz))
    assert result["points"] == 2 and result["omitted"] == 1
    assert result["max_roundtrip_px"] == 0 and result["max_roundtrip_m"] == 0
    assert result["decoded_rgb_differences"] == 0
    xyz["red"][0] += 1
    result = verify(view, save(xyz))
    assert result["decoded_rgb_differences"] == 1 and result["decoded_rgb_max"] == 1


@pytest.mark.parametrize(
    "field", ["x", "z", "u", "v", "optical_z_m", "support", "sensitivity", "contributors", "additional"]
)
def test_reject_point_corruption(tmp_path, field):
    view, xyz, save = pair(tmp_path)
    xyz[field][1] += 1
    with pytest.raises(ValueError):
        verify(view, save(xyz))
