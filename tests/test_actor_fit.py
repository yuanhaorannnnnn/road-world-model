"""Measure the learned layer separately from all physical geometry."""

from dataclasses import replace
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest

from roadworld.actor_fit import check_run, load_capture, train
from roadworld.actor_library import ObjectLibrary, capture_archive, unpack
from roadworld.actor_splats import ObjectModel, project, skin
from roadworld.composite import VehicleInstance
from roadworld.protocol import RequestError
from tools.generate_actor_capture import create


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    path = tmp_path_factory.mktemp("actor") / "shell"
    create(path, width=108)
    return path


@pytest.fixture(scope="module")
def object_views(capture):
    return load_capture(capture, budget=1200)


def test_differentiable_alpha_in_depth_order(object_views):
    model, views, _ = object_views
    item = views[0]
    stencil = item.footprint(model)
    value, gradient = stencil.loss(model.rgba, item.target)
    assert value > 0 and np.isfinite(gradient).all()
    for channel in (0, 1, 2, 3):
        a = np.argmax(abs(gradient[:, channel]))
        delta = np.zeros_like(gradient)
        delta[a, channel] = 0.002
        numeric = (
            stencil.loss(model.rgba + delta, item.target)[0]
            - stencil.loss(model.rgba - delta, item.target)[0]
        ) / 0.004
        assert gradient[a, channel] == pytest.approx(numeric, rel=0.005)
    behind = np.eye(4)
    behind[2, 3] = -10
    image = project(model, behind, item.K, item.target.shape[:2]).draw(model.rgba)
    assert not image.any()
    with pytest.raises(ValueError, match="budget"):
        project(model, item.camera_from_object, item.K, item.target.shape[:2], max_samples=100)


def test_sealed_time_split_and_numeric_audit(capture, tmp_path):
    result = tmp_path / "run"
    report = train(capture, result, steps=8, budget=1200)
    assert report["training"]["training_views"] == 16 and len(report["checks"]) == 8
    assert report["summary"]["fit"]["foreground_mae"] < report["summary"]["before"]["foreground_mae"]
    assert report["summary"]["shifted"]["foreground_mae"] > report["summary"]["fit"]["foreground_mae"]
    assert check_run(result) == report
    library = ObjectLibrary(tmp_path)
    assert len(library.list()["objects"]) == 1 and not library.errors
    fitted = library.get(report["sha256"])
    assert fitted.image(0).startswith(b"\x89PNG")
    with ZipFile(BytesIO(fitted.bundle())) as z:
        restored = ObjectModel.read(BytesIO(z.read("object.npz")))
        np.testing.assert_array_equal(restored.rgba, fitted.model.rgba)
    with pytest.raises(RequestError):
        library.get("missing")
    (result / "check-000.npz").write_bytes(b"")
    with pytest.raises(ValueError, match="samples"):
        check_run(result)


def test_optics_cannot_add_depth_coverage_or_pixels(object_views):
    model, views, _ = object_views
    item = views[0]
    vehicle = VehicleInstance(item.camera_from_object, tuple(model.size * 0.5), 4)
    ids = np.zeros(item.target.shape[:2], dtype=np.int32)
    ids[:, 4:50] = 4
    ids[:, :22] = 2
    image = np.zeros((*ids.shape, 3), np.uint8)
    before = ids.copy()
    meta = skin(image, ids, np.eye(4), item.K, vehicle, model)
    assert meta["status"] == "layered" and 0 < meta["appearance_weight"] < 1
    np.testing.assert_array_equal(ids, before)
    assert not image[ids != 4].any() and image[ids == 4].any()
    ids.fill(0)
    assert skin(image, ids, np.eye(4), item.K, vehicle, model)["status"] == "occluded"


def test_untrusted_arrays_and_leakage(capture, tmp_path, object_views):
    model, _, _ = object_views
    cov = model.covariance.copy()
    cov[0, 0, 0] = -5
    with pytest.raises(ValueError, match="scales"):
        replace(model, covariance=cov).validate()
    xyz = model.xyz.copy()
    xyz[3, 0] = np.inf
    with pytest.raises(ValueError):
        replace(model, xyz=xyz).validate()
    raw = capture_archive(capture)
    spec = unpack(raw, tmp_path)
    spec["frames"][0]["split"] = "check"
    (tmp_path / "actor.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="both fit and check"):
        load_capture(tmp_path)
    malicious = BytesIO()
    with ZipFile(malicious, "w") as z:
        z.writestr("actor.json", b"{}")
        z.writestr("../intruder", b"abcd")
    with pytest.raises(RequestError):
        unpack(malicious.getvalue(), tmp_path)
    assert not (tmp_path.parent / "intruder").exists()
    with pytest.raises(RequestError):
        ObjectLibrary().fit(raw)
    local = ObjectLibrary(allow_fit=True)
    try:
        with pytest.raises(RequestError):
            local.fit(b"invalid zip")
    finally:
        local.close()
