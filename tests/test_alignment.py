import copy
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from roadworld.alignment import assess, intersect
from roadworld.evidence import read_evidence
from roadworld.marking import CAMERA, preview, example
from roadworld.protocol import RequestError
from roadworld.scene import file_sha256
from roadworld.worlds import discover, World, read_package
from tools.measure_lanes import check_camera_marks
from tools.prepare_marks import prepare
from tools.verify_mark_preview import verify as verify_saved


def camera():
    return dict(
        size=[100, 100],
        K=[[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]],
        distortion_k1_k2_p1_p2_k3=[0.0] * 5,
        world_from_camera=[
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )


def test_intersect_nearest_supported_triangle_only():
    base = [[0, -5, 0], [20, -5, 0], [0, 5, 0], [20, 5, 0]]
    # A second contact patch 1 m above the first must win at a 5 m optical depth.
    points = np.vstack([base, np.array(base) + [0, 0, 1]])
    faces = [[0, 1, 3], [0, 3, 2], [4, 5, 7], [4, 7, 6]]
    np.testing.assert_allclose(intersect(points, faces, camera(), [40, 70]), [5, 0.5, 1])
    np.testing.assert_allclose(intersect(points, faces[:2], camera(), [40, 70]), [10, 1, 0])
    assert intersect(points, faces, camera(), [40, 51]) is None
    assert intersect(points, faces, camera(), [40, 45]) is None
    with pytest.raises(ValueError, match="outside"):
        intersect(points, faces, camera(), [100, 40])
    with pytest.raises(ValueError, match="calibration"):
        intersect(points, faces, {**camera(), "K": np.eye(2)}, [10, 10])


def test_local_fit_shifts_only_one_side_and_keeps_exclusions():
    spawn = {"x_m": 11, "y_m": -1, "yaw_rad": np.pi / 2}

    def observation(group, frame, edge, u, v):
        return dict(group=group, frame=frame, edge=edge, xyz_m=[11 - v, u - 1, 0])

    samples = [
        observation("fit", i, edge, u, y + 0.1 * u)
        for edge, y in [("inside", 1.5), ("outside", -2)]
        for i, u in enumerate([0, 10, 20])
    ]
    samples += [
        observation("check", 4, "inside", 12, 2.72),
        observation("check", 5, "outside", 10, -1.02),
        observation("check", 6, "inside", 30, 90),
        observation("check", 7, "unknown", 10, 10),
        dict(group="check", frame=8, edge="inside", xyz_m=None),
    ]
    result = assess(samples, spawn)
    assert result["reference"]["n"] == 2
    assert result["reference"]["abs_p95_m"] == pytest.approx(0.02 / np.hypot(1, 0.1))
    assert result["relative_control"] == "both_increased"
    assert result["left"]["median_m"] == pytest.approx(-1)
    assert result["right"]["median_m"] == pytest.approx(1)
    assert result["unsupported_points"] == result["outside_fit_span"] == result["insufficient_fit"] == 1
    assert result["boundaries"]["unknown"]["status"] == "insufficient_fit"
    assert result["heading_rad"] == pytest.approx(np.pi / 2 + np.arctan(0.1))
    # Common offsets cannot be observed by a relative residual.
    common = copy.deepcopy(samples)
    for row in common:
        if row["xyz_m"]:
            row["xyz_m"][0] += 8
    moved = assess(common, spawn)
    assert moved["reference"]["abs_p95_m"] == pytest.approx(result["reference"]["abs_p95_m"])
    assert "status" not in samples[0]


def test_failures_and_insufficient_evidence_are_not_a_pass():
    origin = {"x_m": 0, "y_m": 0, "yaw_rad": 0}

    def mark(frame, u, v, group="fit"):
        return dict(group=group, frame=frame, edge="dash", xyz_m=[u, v, 0])

    assert assess([], origin)["relative_control"] == "insufficient_evidence"
    a, b = mark(0, 1, 2), mark(1, 10, 2)
    assert assess([a, b, mark(2, 11, 2, "check")], origin)["reference"] == {"n": 0}
    failed = assess([a, b, mark(2, 4, 3, "check")], origin)
    assert failed["relative_control"] == "not_separated"
    assert failed["left"]["abs_p95_m"] == pytest.approx(0, abs=1e-9)
    assert failed["boundaries"]["dash"]["intercept_m"] == pytest.approx(2)
    with pytest.raises(ValueError, match="reused"):
        assess([a, b, mark(1, 4, 3, "check")], origin)


@pytest.fixture
def marked_road(tmp_path):
    root = tmp_path / "roads"
    pkg = root / "local"
    pkg.mkdir(parents=True)
    np.savez(
        pkg / "mesh.npz",
        vertices=[[0, -5, 0], [20, -5, 0], [0, 5, 0], [20, 5, 0]],
        triangles=[[0, 1, 3], [0, 3, 2]],
    )
    np.savez(
        pkg / "grid.npz",
        x_m=[0.0, 20.0],
        y_m=[-5.0, 5.0],
        vertex_z_m=np.zeros((2, 2)),
        valid_cells=[[True]],
    )
    np.savez(pkg / "points.npz", points=np.zeros((2, 3)))
    (pkg / "rig.json").write_text("{}")
    manifest = dict(
        schema_version=1,
        id="local",
        source={"dataset": "generated", "synthetic": True},
        calibration="rig.json",
        rgb={"renderer": "points"},
        contact={"mesh": "mesh.npz", "coverage": "grid.npz"},
        lidar={"surface": "points.npz"},
        spawn={"x_m": 0, "y_m": 0, "yaw_rad": 0},
        derived_sha256={f.name: file_sha256(f) for f in pkg.iterdir()},
    )
    (pkg / "manifest.json").write_text(json.dumps(manifest))
    worlds, errors = discover(root, World("default", {}), lambda _: None)
    assert not errors
    w = worlds["local"]
    images = {}
    for i in range(3):
        filename = tmp_path / f"{i}.png"
        Image.new("RGB", (100, 100), (i, 0, 0)).save(filename)
        images[str(i)] = file_sha256(filename)
    identity = {"world": w.key, "version": w.version}
    rig = tmp_path / "camera.json"
    rig.write_text(
        json.dumps(
            dict(
                schema="roadworld.rig.v1",
                **identity,
                frames={s: {**camera(), "image": s + ".png"} for s in images},
            )
        )
    )
    marks = tmp_path / "marks.json"
    payload = dict(
        schema="roadworld.marks.v1",
        **identity,
        rig_sha256=file_sha256(rig),
        frames_sha256=images,
        fit={"0": {"stripe": [[30, 90]]}, "1": {"stripe": [[42, 66]]}},
        check={"2": {"stripe": [[40, 70]]}},
    )
    marks.write_text(json.dumps(payload))
    return w, rig, marks, payload, images


def test_external_rig_links_each_pixel_to_an_image_and_version(tmp_path, marked_road):
    w, rig, marks, payload, images = marked_road
    pkg = w.package
    result = check_camera_marks(pkg, marks, rig_path=rig)
    assert result["reference"]["abs_p95_m"] < 1e-6
    report = tmp_path / "report.json"
    report.write_text(json.dumps(result))
    assert read_evidence(report, w, "alignment")["left"]["abs_p95_m"] == pytest.approx(1.0)
    # Stored points, fit, image digest and all aggregate statistics can be
    # unchanged even after an erroneous edit to the actual annotation.
    for column, value, error in ((0, 46, "pixel ray"), (1, 45, "pixel support")):
        wrong = copy.deepcopy(result)
        wrong["samples"][-1]["uv"][column] = value
        report.write_text(json.dumps(wrong), encoding="utf-8")
        with pytest.raises(ValueError, match=error):
            read_evidence(report, w, "alignment")
    result["reference"]["n"] += 1
    report.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="reproduce"):
        read_evidence(report, w, "alignment")
    (tmp_path / "2.png").write_bytes((tmp_path / "0.png").read_bytes())
    with pytest.raises(ValueError, match="changed image"):
        check_camera_marks(pkg, marks, rig_path=rig)
    images["2"] = images["0"]
    marks.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="reused"):
        check_camera_marks(pkg, marks, rig_path=rig)


def prepared(marked_road):
    w, rig, _, marks, _ = marked_road
    blob = prepare(w.package, ["0", "1"], ["2"], rig_path=rig)
    with ZipFile(BytesIO(blob)) as z:
        assert z.namelist() == ["index.json", "photos.bin"]
        doc = json.loads(z.read("index.json"))
        images = z.read("photos.bin")
    for k, item in doc["frames"].items():
        start = item["start"]
        assert images[start : start + item["length"]] == (rig.parent / (k + ".png")).read_bytes()
    frames = {n: {key: c[key] for key in CAMERA} for n, c in doc["frames"].items()}
    marks["camera_sha256"] = doc["camera_sha256"]
    return blob, dict(frames=frames, marks=marks)


def test_original_pixel_kit_reopens_with_relative_paths_and_no_simulator(tmp_path, monkeypatch, marked_road):
    w, rig, _, marks, _ = marked_road
    raw, body = prepared(marked_road)
    path = tmp_path / "kit.zip"
    path.write_bytes(raw)
    assert example(path, {w.key: w}) == (w.key, raw)
    assert prepare(w.package, ["0", "1"], ["2"], rig_path=rig) == raw
    monkeypatch.chdir(tmp_path)
    road = read_package(Path("roads/local"), None)
    assert road.package == w.package and road.engines is None
    result = preview(road, body)
    assert result["alignment"]["reference"]["abs_p95_m"] < 1e-6
    assert result["source_verified"] is False
    assert set(result["curves"]["stripe"]) == {"original", "left", "right"}
    assert "trial" not in result
    assert "photos" not in json.dumps(result)
    assert all("image" not in f for f in body["frames"].values())
    saved = Path("mark-preview.json")
    saved.write_text(json.dumps(dict(result, marks=marks)))
    assert verify_saved(saved, road.package, rig_path=rig)["images_matched"]
    with pytest.raises(ValueError, match="missing embedded trial"):
        verify_saved(saved, road.package, rig_path=rig, repeat=True)
    result["curves"]["stripe"]["original"][0][0] += 1
    saved.write_text(json.dumps(dict(result, marks=marks)))
    with pytest.raises(ValueError, match="world lines"):
        verify_saved(saved, road.package, rig_path=rig)


def test_link_existing_run_checks_both_directions_without_mutation(tmp_path, marked_road):
    w, rig, _, marks, _ = marked_road
    _, body = prepared(marked_road)
    key = "b" * 32
    rows = [dict(t=0.0, ego=[7, -1], npc=[7, 0]), dict(t=0.01, ego=[7, -1], npc=[7, 2])]
    trial = dict(
        id=key,
        world=w.key,
        version=w.version,
        name="crossing",
        schema="roadworld.comparison.v1",
        kind="local",
        inputs=dict(duration_s=0.01),
        dt=0.01,
        runs={n: dict(frames=rows, termination="scenario_complete") for n in ["approach", "early_brake"]},
    )
    before = copy.deepcopy(trial)
    body["run"] = key
    result = preview(w, body, lambda world, item: trial if item == key and w is world else None)
    assert trial == before and result["trial"] == before
    hits = result["crossings"]["lines"]["stripe"]["cases"]["approach"]["npc"]
    assert hits["original"]["crossings"][0]["time_s"] == pytest.approx(0.005)
    saved = tmp_path / "preview.json"
    saved.write_text(json.dumps(dict(result, marks=marks)))
    assert verify_saved(saved, w.package, rig_path=rig)["crossings_checked"]
    hits["original"]["crossings"].clear()
    saved.write_text(json.dumps(dict(result, marks=marks)))
    with pytest.raises(ValueError, match="crossings"):
        verify_saved(saved, w.package, rig_path=rig)


@pytest.mark.parametrize(
    "wrong",
    [
        "reuse",
        "offset",
        "group",
        "coordinate",
        "digest",
        "size",
        "identity",
        "server_path",
        "malformed",
        "duplicate",
        "excess",
        "run",
    ],
)
def test_reject_forged_mark_preview_inputs(marked_road, wrong):
    w = marked_road[0]
    _, body = prepared(marked_road)
    marks = body["marks"]
    f = body["frames"]["2"]
    if wrong == "reuse":
        f["image_sha256"] = body["frames"]["0"]["image_sha256"]
    if wrong == "offset":
        f["world_from_camera"][0][3] += 1
    if wrong == "group":
        f["group"] = "fit"
    if wrong == "coordinate":
        marks["check"]["2"]["stripe"] = [[100, 99]]
    if wrong == "digest":
        marks["frames_sha256"]["2"] = "a" * 64
    if wrong == "size":
        f["size"] = [10**8, 10**8]
    if wrong == "identity":
        marks["version"] = "old"
    if wrong == "server_path":
        f["image"] = "/tmp/other"
    if wrong == "malformed":
        body["frames"] = None
    if wrong == "duplicate":
        marks["check"]["2"]["other"] = [[40, 70]]
    if wrong == "excess":
        marks["check"]["2"]["other"] = [[j / 5, 25] for j in range(193)]
    if wrong == "run":
        body["run"] = "registered"
    with pytest.raises(RequestError):
        preview(w, body)


def test_no_surface_and_unknown_are_reported_separately(marked_road):
    w = marked_road[0]
    _, body = prepared(marked_road)
    body["marks"]["check"]["2"] = {"stripe": [[50, 3], [20, 95]], "other": [[50, 75]]}
    r = preview(w, body)["alignment"]
    assert r["unsupported_points"] == r["outside_fit_span"] == r["insufficient_fit"] == 1
    assert r["reference"] == {"n": 0} and r["relative_control"] == "insufficient_evidence"
    assert r["boundaries"]["other"]["status"] == "insufficient_fit"


def test_original_inputs_locked_in_kit_and_final_readback(tmp_path, marked_road):
    w, rig, _, marks, _ = marked_road
    with pytest.raises(ValueError, match="repeated exposure"):
        prepare(w.package, ["0", "1"], ["0"], rig_path=rig)
    _, body = prepared(marked_road)
    res = preview(w, body)
    saved = tmp_path / "preview.json"
    saved.write_text(json.dumps(dict(res, marks=marks)))
    im = tmp_path / "2.png"
    im.write_bytes((tmp_path / "0.png").read_bytes())
    with pytest.raises(ValueError, match="changed image"):
        verify_saved(saved, w.package, rig_path=rig)
    with pytest.raises(ValueError, match="重复使用"):
        prepared(marked_road)
