from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest

from roadworld.engines import open_engines
from roadworld.future_api import BranchLibrary
from roadworld.futures import Futures
from roadworld.novel_view import classify, complete
from roadworld.protocol import RequestError
from roadworld.sweep import encode, take
from roadworld.traffic import default_plan
from roadworld.worlds import World
from tools.audit_sweep import check_frame, group, FORMAT
from tools.build_point_world import build
from tools.build_sample_world import sample


def test_no_paint_for_empty_cameras_or_outside_point_cloud():
    source = np.zeros((90, 120), np.uint8)
    rgb = np.zeros((*source.shape, 3), np.uint8)
    k = np.array([[80, 0, 60], [0, 80, 45], [0, 0, 1.0]])
    pose = np.eye(4)
    raw, codes, marked = complete(rgb, source, k, pose)
    assert np.array_equal(raw, rgb) and not np.any(codes) and not np.any(marked)
    source[12:80, 15:98] = 1
    source[:, 40] = 1
    source[53, 66] = 0
    rgb[source == 1] = 143
    painted, _, flags = complete(rgb, source, k, pose)
    assert not flags[3, 39] and flags.sum() == 1
    assert painted[53, 66].min() > 0
    assert np.array_equal(painted[flags == 0], rgb[flags == 0])
    _, _, neural = complete(rgb, source, k, pose, neural=True)
    assert not neural.any()


def test_separate_colour_and_geometry_domains():
    s = np.array([[0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0]], np.uint8)
    a = np.zeros_like(s)
    a[0, 1:3] = 124
    b = np.zeros_like(s)
    b[0, 2] = 131
    ids = np.zeros_like(s)
    ids[0, -1] = 3
    assert classify(s, learned=a, interpolated=b, actors=ids).tolist() == [
        [0, 6, 7, 1, 2, 3, 1, 2, 4, 4, 5, 8]
    ]
    b[0, 2] = 132
    with pytest.raises(ValueError):
        classify(s, learned=a, interpolated=b)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    path = tmp_path_factory.mktemp("sweep") / "rotated"
    build(path, "rotated", "Road", *sample(), None, dict(dataset="example", synthetic=True))
    en, status = open_engines(path, None, None, 210, 20)
    return World("rotated", status, en)


def test_per_frame_camera_moves_without_advancing_simulation(world):
    library = BranchLibrary()
    plan = default_plan(world.engines, duration=1.5)
    lab = library.remember(
        Futures.start(world, world.engines, dict(scene=dict(scenario="traffic", traffic=plan)))
    )
    before = lab.plan()
    original, metadata = lab.camera("base", 770, "chase")
    sweep = []
    for offset in (0.0, 1.75):
        request = dict(lab=lab.token, node="base", time_ms=770, view="chase", left_m=offset)
        files, info = take(world, request, library)
        branch = info["branch"]
        assert branch["state_sha256"] == metadata["state_sha256"]
        assert info["stats"]["vehicle"] > 0
        initial, other = map(np.array, (info["source_pose"], info["world_from_camera"]))
        assert np.linalg.norm(other[:3, 3] - initial[:3, 3]) == pytest.approx(offset)
        if offset == 0:
            assert sha256(original).hexdigest() == branch["jpeg_sha256"]
        packet = encode(files, info)
        assert check_frame(packet)["stats"] == info["stats"]
        sweep.append((packet, info))
    index = dict(schema=FORMAT, world=world.key, version=world.version, frames=[])
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        for i, (raw, f) in enumerate(sweep):
            name = f"position-{i}.zip"
            index["frames"].append(
                dict(file=name, sha256=sha256(raw).hexdigest(), left_m=f["left_m"], stats=f["stats"])
            )
            z.writestr(name, raw)
        z.writestr("sweep.json", json.dumps(index))
    assert len(group(stream.getvalue())) == 2
    assert lab.plan() == before
    with pytest.raises(RequestError):
        take(world, dict(request, pose={}), library)
    with pytest.raises(RequestError):
        take(world, dict(request, time_ms=7700), library)


def test_corrupt_support_and_wrong_pose(world):
    files, meta = take(world, dict(left_m=2.5))
    check_frame(encode(files, meta))
    with pytest.raises(ValueError, match="digest"):
        check_frame(encode(dict(files, **{"sources.u8": b"broken"}), meta))
    with pytest.raises(ValueError, match="camera pose"):
        check_frame(encode(files, dict(meta, left_m=3)))
    with pytest.raises(RequestError):
        take(world, dict(left_m=True))
