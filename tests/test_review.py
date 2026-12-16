"""Standalone comparison records must be useful before executing the HTML."""

from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from roadworld.engines import open_engines
from roadworld.mark_rays import reproduce
from roadworld.paired_view import paired_view
from roadworld.protocol import RequestError
from roadworld.replay import compare
from roadworld.review import archive, render, review
from roadworld.worlds import World, geometry_ply, read_package
from tools.build_point_world import build
from tools.build_sample_world import sample
from tools.verify_review import contact_triangles, image_checks, unpack, verify

WEB = Path(__file__).resolve().parents[1] / "web"


@pytest.fixture(scope="module")
def trial(tmp_path_factory):
    root = tmp_path_factory.mktemp("review")
    folder = root / "road"
    build(folder, "road", "三维对照", *sample(), None, dict(dataset="generated", synthetic=True))
    engines, status = open_engines(folder, None, None, 256, 12)
    assert engines is not None, status["error"]
    world = World("road", status, engines)
    doc = compare(world, {"maneuver": {"offset_m": -3.5}, "name": "星河 </script> · 复跑"})
    report = json.loads(json.dumps(doc))
    pair = paired_view(world, report, {"frame": ["530"]})
    return world, report, pair


def test_review_has_no_executable_input_and_matches_stored_data(trial, tmp_path):
    w, report, pair = trial
    raw = archive(w, report, pair, None, False)
    html = render(WEB, raw, False)
    assert report["name"].encode() not in html and str(w.package).encode() not in html
    assert html.count(b"</script>") == 2
    confirmed, index, files = unpack(html)
    assert confirmed == raw and index["title"] == "三维对照"
    assert json.loads(files["comparison.json"]) == report
    assert set(files) == {"comparison.json", "pair.zip"} and files["pair.zip"] == pair
    page = tmp_path / "page.html"
    page.write_bytes(html)
    copy = tmp_path / "archive.zip"
    result = verify(page, w.package, current=True, save=copy)
    assert result["samples"] == 1401 and result["pair"]["recomposed"]
    assert result["world_checked"] and not result["geometry_checked"]
    assert verify(copy)["pair"] == result["pair"]
    with pytest.raises(FileExistsError):
        verify(page, save=copy)
    with pytest.raises(ValueError, match="digest"):
        unpack(html.replace(result["archive_sha256"].encode(), b"0" * 64, 1))
    page.write_bytes(html.replace(b"<title>", b"<title>altered"))
    with pytest.raises(ValueError, match="HTML"):
        verify(page, current=True)


def test_mesh_export_and_independent_repeat_on_cpu_without_browser(trial, tmp_path):
    w, report, pair = trial
    path = tmp_path / "package.zip"
    path.write_bytes(archive(w, report, pair, None, True))
    with ZipFile(path) as z:
        xyz, faces = contact_triangles(z.read("mesh.ply"))
        assert len(xyz) > 0 and len(faces) == w.manifest["contact"]["triangles"]
    result = verify(path, w.package, repeat=True)
    assert result["geometry_checked"] and result["simulation_repeated"]
    passive = read_package(w.package, None)
    assert not passive.describe()["available"] and passive.load is None
    with pytest.raises(ValueError, match="requires"):
        verify(path, repeat=True)


@pytest.mark.parametrize(
    ("which", "message"),
    [
        ("sample", "physical gap"),
        ("event", "event disagrees"),
        ("pose", "poses"),
        ("prefix", "prefix"),
        ("min", "minimum"),
    ],
)
def test_repacked_inconsistencies_are_detected_even_with_new_hashes(trial, tmp_path, which, message):
    w, report, pair = trial
    bad = deepcopy(report)
    approach = bad["runs"]["approach"]
    if which == "sample":
        approach["frames"][70]["gap"] += 0.05
    if which == "event":
        e = next(e for e in approach["events"] if e["type"] == "cutin_trigger")
        e["time_s"] += 0.01
    if which == "pose":
        approach["frames"][530]["npc"][2] += 0.25
    if which == "prefix":
        bad["matched_prefix_samples"] -= 1
    if which == "min":
        approach["min_gap"] += 1
    target = tmp_path / "altered.zip"
    target.write_bytes(archive(w, bad, pair, None, False))
    with pytest.raises(ValueError, match=message):
        verify(target, w.package)


def test_rejects_unknown_files_and_invalid_export_options(trial, tmp_path):
    w, r, pair = trial
    with pytest.raises(RequestError, match="spatial"):
        review(WEB, w, r, {"frame": ["0"], "spatial": ["2"]}, None)
    with pytest.raises(RequestError, match="三维"):
        review(tmp_path, w, r, {"frame": ["0"], "spatial": ["1"]}, None)
    record = BytesIO(archive(w, r, pair, None, False))
    with ZipFile(record, "a") as z:
        z.writestr("extra", b"no sidecar")
    with pytest.raises(ValueError, match="extra"):
        unpack(record.getvalue())


def test_lane_ray_arithmetic_and_unsupported_pixels_survive_ply_roundtrip():
    vertices = np.array([[0, -5, 0], [20, -5, 0], [0, 5, 0], [20, 5, 0]], dtype="<f4")
    faces = np.array([[0, 1, 3], [0, 3, 2]], dtype="<i4")
    stream = BytesIO()
    np.savez(stream, vertices=vertices, triangles=faces)
    stream.seek(0)
    data = geometry_ply(stream, mesh=True)
    mesh = contact_triangles(data)
    cam = dict(
        size=[100, 100],
        K=[[100, 0, 50], [0, 100, 50], [0, 0, 1]],
        distortion_k1_k2_p1_p2_k3=[0] * 5,
        world_from_camera=[[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 2], [0, 0, 0, 1]],
    )
    frames = {"3": cam}
    marks = [dict(frame=3, uv=[40, 70], xyz_m=[10, 1, 0]), dict(frame=3, uv=[40, 45], xyz_m=None)]
    result = reproduce(*mesh, frames, marks)
    assert result["supported"] == result["unsupported"] == 1
    with pytest.raises(ValueError, match="repeated"):
        reproduce(*mesh, frames, marks * 2)
    with pytest.raises(ValueError, match="size"):
        contact_triangles(data[:-1])
    with pytest.raises(ValueError, match="triangles"):
        contact_triangles(data[:-4] + bytes([255]) * 4)
    with pytest.raises(ValueError, match="exposure"):
        image_checks([], {"3": {**cam, "image_sha256": "0" * 64}})
