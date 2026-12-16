"""Decode both local ZIP formats and exercise mismatch/forgery cases."""

from hashlib import sha256
from io import BytesIO
import json
import re
import shutil
from struct import unpack_from
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from PIL import Image
import pytest

from roadworld.actor_fit import train
from roadworld.actor_repair import DEFECTS, repair
from roadworld.repair_archive import SCHEMA, export_repair
from tools.generate_actor_capture import create
from tools.repair_view import run
from test_static_repair import _fixture


@pytest.fixture(scope="module")
def static(tmp_path_factory):
    folder = tmp_path_factory.mktemp("source-static")
    world, appearance, rig = _fixture(folder)
    run(world, appearance, ["secret-a", "secret-b"], folder / "static", rig_path=rig)
    return folder / "static"


@pytest.fixture(scope="module")
def actor(tmp_path_factory):
    root = tmp_path_factory.mktemp("source-actor")
    source = root / "capture"
    create(source, width=96)
    train(source, root / "parent", budget=300, steps=2)
    regions = dict(schema=DEFECTS, regions=[dict(capture_id="1", camera_id="0", box=[12, 8, 84, 56])])
    repair(source, root / "parent", root / "new", regions=regions)
    repair(source, root / "parent", root / "single", regions=regions, estimator="single")
    repair(source, root / "parent", root / "diagnosis", regions=None)
    return root


def _read(path):
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist()))
        assert all(
            i.compress_type == ZIP_STORED and re.fullmatch("[a-z0-9.-]+", i.filename) for i in z.infolist()
        )
        data = {k: z.read(k) for k in z.namelist()}
    manifest = json.loads(data.pop("manifest.json"))
    assert manifest["schema"] == SCHEMA
    assert manifest["files"] == {k: dict(bytes=len(v), sha256=sha256(v).hexdigest()) for k, v in data.items()}
    assert str(path.parent).encode() not in path.read_bytes()
    for view in manifest["views"]:
        w, h = view["width"], view["height"]
        plane = np.frombuffer(data[view["plane"]], np.uint8).reshape(h, w, 4)
        image = np.asarray(Image.open(BytesIO(data[view["image"]])))
        assert image.shape == (h, len(manifest["columns"]) * w, 3)
        columns = dict(zip(manifest["columns"], np.split(image, len(manifest["columns"]), axis=1)))
        scored = plane[:, :, 0] == 2 if manifest["kind"] == "static" else plane[:, :, 1].astype(bool)
        assert view["counts"]["scored"] == int(scored.sum())
        delta = np.abs(columns["repair"].astype(np.int16) - columns["reference"])
        assert int(delta[scored].sum()) == view["scores"]["repair"]["absolute_error"]
    return manifest, data


def test_static_sparse_layout_and_deterministic_export(static, tmp_path):
    first, second = tmp_path / "one.zip", tmp_path / "two.zip"
    returned = export_repair(static, first, views=[1, 0])
    export_repair(static, second, views=[1, 0])
    assert first.read_bytes() == second.read_bytes()
    m, data = _read(first)
    assert m == returned and m["kind"] == "static" and [v["index"] for v in m["views"]] == [1, 0]
    assert m["columns"] == ["input", "repair", "reference", "projected", "shifted"]
    assert not any(b"world_from_camera" in raw for raw in data.values())
    for v in m["views"]:
        binary = data[v["details"]]
        n = v["counts"]["requested"]
        offset = 32 * n
        with np.load(static / f"{v['index']:03d}" / "evidence.npz", allow_pickle=False) as z:
            arrays = dict(z)
        for i in range(n):
            flat, reason, smooth, links, layer, wrong_reason, wrong_smooth, wrong_links, context = (
                unpack_from("<I8B", binary, i * 32)
            )
            assert flat == arrays["flat"][i] and reason == arrays["reason"][i]
            assert layer == arrays["target_layer"][i] and context == arrays["shifted_source_context"][i]
            assert smooth == arrays["interpolated"][i] and wrong_smooth == arrays["shifted_interpolated"][i]
            assert wrong_reason == arrays["shifted_reason"][i]
            assert unpack_from("<I", binary, 32 * i + 28) == (offset,)
            for prefix, bits in (("", links), ("shifted_", wrong_links)):
                weights = arrays[prefix + "weights"][i]
                for j in range(len(v["donors"])):
                    if not bits & (1 << j):
                        continue
                    u, y, weight, dz = unpack_from("<4f", binary, offset)
                    offset += 16
                    assert (u, y) == pytest.approx(arrays[prefix + "uv"][i, j])
                    assert weight == pytest.approx(weights[j] / weights.sum())
                    assert dz == arrays[prefix + "dz_m"][i, j]
        assert offset == len(binary)
    with pytest.raises(FileExistsError):
        export_repair(static, first)


@pytest.mark.parametrize("views", [[], [0, 0], [-1], [2], [False]])
def test_selection_bounds(static, tmp_path, views):
    with pytest.raises(ValueError, match="selection"):
        export_repair(static, tmp_path / "bad.zip", views=views)


@pytest.mark.parametrize(
    "change", ["unchecked", "linked", "area", "camera", "label", "digest", "size", "duplicate"]
)
def test_static_tampering_even_outside_selected_views(static, tmp_path, change):
    source = tmp_path / "copy"
    shutil.copytree(static, source)
    path = source / "report.json"
    r = json.loads(path.read_text())
    row = r["rows"][1]
    if change in ("linked", "unchecked"):
        image = source / "001/input.png"
        if change == "linked":
            image.unlink()
            image.symlink_to(static / "001/input.png")
        else:
            image.write_bytes(b"x")
    elif change == "area":
        row["scores"]["repair"]["mae"] = 100
    elif change == "camera":
        row["world_from_camera"][0][3] += 1
    elif change == "label":
        row["frame"] = "../private"
    elif change == "digest":
        row["artifacts_sha256"]["mask.png"] = None
    elif change == "size":
        row["size"] = [2049, 96]
    else:
        key = str(row["donor_indices"][0])
        r["donors"][key]["capture_id"] = row["capture_id"]
    path.write_text(json.dumps(r))
    out = tmp_path / "refused.zip"
    with pytest.raises(ValueError):
        export_repair(source, out, views=[0])
    assert not out.exists()


@pytest.mark.parametrize("variant", ["new", "single", "diagnosis"])
def test_no_model_or_full_training_photos_in_vehicle_zip(actor, tmp_path, variant):
    out = tmp_path / "actor.zip"
    export_repair(actor / variant, out, parent=actor / "parent", views=[0, 2])
    m, data = _read(out)
    assert m["kind"] == "actor" and m["diagnostic"] == (variant == "diagnosis")
    assert m["columns"] == ["before", "repair", "reference", "shifted"]
    assert set(data) == {"v000.png", "v002.png", "v000.u8", "v002.u8", "atlas.bin"}
    atlas = m["atlas"]
    assert len(data["atlas.bin"]) == atlas["changed"] * 76
    if variant == "new":
        assert atlas["changed"] > 0
    with np.load(actor / variant / "provenance.npz", allow_pickle=False) as proof:
        rows = np.flatnonzero(np.any(proof["before"] != proof["after"], axis=1))
        for slot, i in enumerate(rows[:10]):
            start = slot * 76
            assert unpack_from("<I", data["atlas.bin"], start) == (proof["target"][i],)
            assert list(data["atlas.bin"][start + 4 : start + 7]) == list(proof["before"][i])
            assert list(data["atlas.bin"][start + 7 : start + 10]) == list(proof["after"][i])
            for j in range(8):
                donor, weight = unpack_from("<if", data["atlas.bin"], start + 12 + 8 * j)
                assert donor == proof["donors"][i, j] and weight == proof["weights"][i, j]
    assert str(actor).encode() not in out.read_bytes()


@pytest.mark.parametrize("change", ["parent", "samples", "weights", "counts", "source"])
def test_actor_refuses_swaps_and_resigned_edits(actor, tmp_path, change):
    source = tmp_path / "copy"
    shutil.copytree(actor / "new", source)
    report = source / "report.json"
    r = json.loads(report.read_text())
    parent = actor / "parent"
    if change == "parent":
        parent = actor / "single"
    elif change == "samples":
        r["checks"][0]["samples"] = "../check-000.npz"
    elif change == "weights":
        p = source / "provenance.npz"
        with np.load(p, allow_pickle=False) as proof:
            values = dict(proof)
        values["weights"][0, 0] += 1
        np.savez_compressed(p, **values)
        r["repair"]["provenance_sha256"] = sha256(p.read_bytes()).hexdigest()
    elif change == "counts":
        r["repair"]["changed"] += 1
    else:
        r["source"]["model"] = "other"
    report.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        export_repair(source, tmp_path / "bad.zip", parent=parent)
    assert not (tmp_path / "bad.zip").exists()
