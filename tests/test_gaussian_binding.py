"""Explicit scene registration, independent of a Waymo conversion or CUDA."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from roadworld.camera import open_streetcrafter
from roadworld.gaussian import background_state
from roadworld.protocol import RequestError
from roadworld.scene import file_sha256
from roadworld.worlds import World
from tools.bind_gaussian import bind, validate_binding
from tools.build_point_world import build
from tools.build_preview import export_scene
from tools.build_sample_world import sample
from tools.verify_gaussian_binding import fixtures, REBASED, SKY


def binding():
    return dict(
        schema="roadworld.gaussian-binding.v1",
        world="kit",
        version="a" * 64,
        checkpoint_sha256="b" * 64,
        checkpoint_format="street_crafter",
        basis="Synthetic coordinate system",
        world_from_gaussian=REBASED.tolist(),
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("world", "other"),
        ("version", "b" * 64),
        ("checkpoint_sha256", "c" * 64),
        ("basis", ""),
        ("provider", "module:code"),
        ("checkpoint_format", "cpu"),
        ("world_from_gaussian", np.diag([1, -1, 1, 1]).tolist()),
        ("world_from_gaussian", np.diag([2, 2, 2, 1]).tolist()),
        ("world_from_gaussian", np.diag([1, 1, np.nan, 1]).tolist()),
    ],
)
def test_reject_ambiguous_identity_and_nonrigid_registration(field, value):
    with pytest.raises(ValueError):
        validate_binding({**binding(), field: value}, "kit", "a" * 64, "b" * 64)


def test_manifest_encoding_and_camera_geometry_must_match_the_preview(tmp_path, monkeypatch):
    from roadworld import camera

    class FakeCamera:
        renderer_name = "fake"
        rasterize_mode = "classic"

        def __init__(self, path, config):
            self.checkpoint_format = config["checkpoint_format"]

    monkeypatch.setattr(camera, "GaussianCamera", FakeCamera)
    p = tmp_path / "package"
    p.mkdir()
    asset = p / "asset.pth"
    asset.write_bytes(b"synthetic checkpoint")
    k = file_sha256(asset)
    cal = p / "rig.json"
    cal.write_text(json.dumps(dict(world_from_gaussian=REBASED.tolist())), encoding="utf-8")
    manifest = dict(
        calibration=cal.name,
        contact={"mesh": "mesh.npz"},
        rgb=dict(checkpoint=asset.name, checkpoint_sha256=k, checkpoint_format="street_crafter"),
    )
    path = p / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    version = file_sha256(path)
    engine, status = open_streetcrafter(p, manifest, {"model_from_world": np.linalg.inv(REBASED)})
    assert engine.checkpoint_format == "street_crafter"
    road = dict(
        ready=True,
        path=str(p),
        manifest_sha256=version,
        contact=manifest["contact"],
        asset_sha256={"mesh.npz": "0" * 64, cal.name: file_sha256(cal)},
    )
    world = World("kit", dict(road=road, camera=status))
    folder = tmp_path / "preview/data" / version
    folder.mkdir(parents=True)
    index = dict(
        id="kit",
        manifest_sha256=version,
        checkpoint_sha256=k,
        mesh_sha256="0" * 64,
        checkpoint_format="street_crafter",
        world_from_gaussian=REBASED.tolist(),
        assets={},
    )

    def probe(changes):
        (folder / "index.json").write_text(json.dumps({**index, **changes}), encoding="utf-8")
        return world.preview(tmp_path)

    assert probe({}) == index
    for field, value in (
        ("checkpoint_format", "street_gaussians"),
        ("id", "other"),
        ("world_from_gaussian", np.eye(4).tolist()),
        ("mesh_sha256", "x"),
    ):
        with pytest.raises(RequestError):
            probe({field: value})
    status["world_from_gaussian"] = np.eye(4).tolist()
    with pytest.raises(RequestError):
        probe({})
    asset.write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        open_streetcrafter(p, manifest, {"model_from_world": np.eye(4)})


def test_untrained_torch_fixture_and_web_export_have_identical_sky(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch", reason="Gaussian fixture generation requires CPU PyTorch")
    monkeypatch.chdir(tmp_path)
    package = Path("north")
    build(package, "north", "Northbound", *sample(), None, dict(dataset="fixture", synthetic=True))
    old = file_sha256(package / "manifest.json")
    output = Path("proof")
    packages = fixtures(package, output)
    assert file_sha256(package / "manifest.json") == old
    parent = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    for name, path in packages.items():
        doc = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        assert doc["id"] != "north" and doc["gaussian_binding"]["parent_version"] == old
        assert doc["contact"] == parent["contact"] and doc["lidar"] == parent["lidar"]
        for field, digest in doc["derived_sha256"].items():
            assert file_sha256(path / field) == digest
            if field != doc["calibration"]:
                assert digest == parent["derived_sha256"][field]
        if name == "shifted":
            assert path.parent.name == "controls"
            continue
        rgb = doc["rgb"]
        asset = Path(rgb["checkpoint"])
        assert asset.is_file() and asset.parent == output.resolve() and not list(path.glob("*.pth"))
        cam = json.loads((path / doc["calibration"]).read_text(encoding="utf-8"))
        pose = np.array(cam["world_from_gaussian"])
        if name == "rebased":
            np.testing.assert_allclose(pose, REBASED)
        target = tmp_path / ("export-" + name)
        target.mkdir()
        with np.load(path / doc["contact"]["mesh"]) as mesh:
            count = export_scene(asset, pose, mesh["vertices"], target, rgb["checkpoint_format"])
        assert count == doc["lidar"]["surfels"]
        np.testing.assert_array_equal(
            np.array(Image.open(target / "sky0.png"))[0, 0], np.rint(np.array(SKY) * 255)
        )
        with pytest.raises(FileExistsError):
            bind(package, asset, output / (name + ".json"), path, doc["id"])
    state = background_state(asset, rgb["checkpoint_format"])
    for key in ("rotation", "opacity"):
        copy = deepcopy(state)
        copy["background"][key][0] = 0 if key == "rotation" else float("nan")
        corrupt = tmp_path / (key + ".pth")
        torch.save(copy, corrupt)
        with pytest.raises(ValueError):
            background_state(corrupt, rgb["checkpoint_format"])
