"""Metric, origin, winding and topology checks without installed road assets."""

from hashlib import sha256
from io import BytesIO
import json
import struct
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from roadworld.protocol import CAMERA_AXES
from roadworld.visible_surface import faces
from tools.verify_observation import read_view
from tools.verify_surface import export, geometry, verify


K = np.array([[80.0, 0, 51.3], [0, 70.0, 29.1], [0, 0, 1.0]])


def capture(path, z, *, translation=0.0):
    h, w = z.shape
    image = BytesIO()
    Image.new("RGB", (w, h), (80, 160, 200)).save(image, format="JPEG")
    support = np.where(np.isfinite(z), 2, 0).astype(np.uint8)
    payload = {
        "support.u8": support.tobytes(),
        "depth.f32": z.astype("<f4").tobytes(),
        "color.jpg": image.getvalue(),
    }
    m = dict(
        schema="roadworld.view.v1",
        world="plane",
        version="a" * 64,
        K=K.tolist(),
        world_from_camera=[[0, 0, 1, translation], [-1, 0, 0, 300], [0, -1, 0, 17], [0, 0, 0, 1]],
        camera_axes=CAMERA_AXES,
        width=w,
        height=h,
        counts=np.bincount(support.ravel(), minlength=9).tolist(),
        sha256={key: sha256(value).hexdigest() for key, value in payload.items()},
    )
    with ZipFile(path, "w") as archive:
        archive.writestr("view.json", json.dumps(m))
        for key, value in payload.items():
            archive.writestr(key, value)
    return path


@pytest.mark.parametrize("shape", [(60, 100), (2, 100), (60, 2), (2, 2)])
def test_single_side_planar_including_grazing_angles_and_corners(shape):
    h, w = shape
    z = 1 / (np.arange(w)[None, :] * 0.07 + 0.03) + np.zeros(shape)
    support = np.full(shape, 2)
    if w == 2:
        # Two columns alone cannot distinguish this slope from a depth step.
        assert not len(faces(z, support, K))
        z = z.T.copy() if h == 2 else 1 / (np.arange(h)[:, None] * 0.07 + 0.03) + np.zeros(shape)
        if h == 2:
            assert not len(faces(z, support, K))
            z[:] = 4
    indices = faces(z, support, K)
    assert len(indices) == 2 * (w - 1) * (h - 1)
    row, col = np.divmod(indices.astype(int), w)
    d = (row[:, 2] - row[:, 0]) * (col[:, 1] - col[:, 0]) - (row[:, 1] - row[:, 0]) * (col[:, 2] - col[:, 0])
    assert (d == -1).all()


def test_holes_steps_and_context_keep_separate_edges():
    z = np.full((60, 100), 18.0)
    s = np.full_like(z, 2, np.uint8)
    z[:, 50:] = 6.0
    triangles = faces(z, s, K)
    assert len(triangles) == 2 * 98 * 59
    assert np.all(np.ptp(z.ravel()[triangles], axis=1) == 0)
    s[:, :24] = 6
    z[4:7, 6:10] = np.nan
    triangles = faces(z, s, K)
    assert np.isfinite(z.ravel()[triangles]).all()
    assert np.all(np.ptp(s.ravel()[triangles], axis=1) == 0)
    # One of four pixels is missing: retain exactly the other three vertices.
    z = np.full((2, 2), 4.0)
    for i in range(4):
        a = z.copy()
        a.flat[i] = np.nan
        assert sorted(faces(a, s[:2, :2], K).ravel()) == [j for j in range(4) if j != i]


def test_world_origin_does_not_consume_local_float_precision(tmp_path):
    z = np.full((4, 6), 12.0)
    camera = capture(tmp_path / "origin.zip", z)
    translated = capture(tmp_path / "distant.zip", z, translation=1e8)
    xyz, uv, labels, indices = geometry(read_view(camera))
    other = geometry(read_view(translated))
    assert all(np.array_equal(a, b) for a, b in zip((xyz, uv, labels, indices), other))
    assert np.all(xyz[:, 2] == 12) and np.all(labels == 2)
    assert (uv > 0).all() and (uv < 1).all()
    assert np.allclose(xyz[0], [12 * (51.3 - 0.5) / 80, 12 * (29.1 - 0.5) / 70, 12])
    glb = tmp_path / "model.glb"
    export(translated, glb)
    result = verify(translated, glb)
    assert result["vertices"] == 24 and result["triangles"] == 30 and result["texture_checked"]
    with pytest.raises(ValueError, match="digest"):
        verify(camera, glb)
    with pytest.raises(FileExistsError):
        export(camera, glb)


def test_reject_every_changed_buffer_and_external_image(tmp_path):
    source = capture(tmp_path / "sample.zip", np.full((4, 6), 4.0))
    path = tmp_path / "valid.glb"
    export(source, path)
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + n])
    corrupt = tmp_path / "changed.glb"
    for unit in doc["bufferViews"]:
        patch = bytearray(raw)
        patch[28 + n + unit["byteOffset"] + 3] ^= 32
        corrupt.write_bytes(patch)
        with pytest.raises(ValueError):
            verify(source, corrupt)
    doc["images"] = [{"uri": "test.jpg"}]
    altered = json.dumps(doc).encode()
    altered += b" " * (-len(altered) % 4)
    rewritten = struct.pack("<4sIII4s", b"glTF", 2, len(raw) - n + len(altered), len(altered), b"JSON")
    corrupt.write_bytes(rewritten + altered + raw[20 + n :])
    with pytest.raises(ValueError, match="layout"):
        verify(source, corrupt)


def test_refuse_isolated_points(tmp_path):
    z = np.full((5, 7), np.nan)
    z[1, 1] = 3
    view = capture(tmp_path / "sparse.zip", z)
    with pytest.raises(ValueError, match="point cloud"):
        export(view, tmp_path / "empty.glb")
