"""Static road backgrounds can be inspected without installing an accelerator."""

from copy import deepcopy
import json

import numpy as np
import pytest
from PIL import Image

from roadworld.cpu_gaussian import Cloud, PortableCamera, names, load_vertices, load_model, load_sky, SKY
from roadworld.layered_camera import visual_runtime
from roadworld.visual_layers import parent_key, attach_layers
from roadworld.worlds import read_package
from roadworld.scene import file_sha256
from tools.build_sample_world import sample
from tools.build_point_world import build


def points(degree=0):
    data = np.zeros((2, len(names(degree))), dtype="<f4")
    data[:, 2] = [5, 12]
    data[:, 6:9] = [[1, -1, -1], [-1, -1, 1]]
    data[:, -8] = 2
    data[:, -7:-4] = np.log([0.3, 0.08, 0.1])
    data[:, -4] = 1
    return data


def write(path, data, degree=0):
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(data)}",
        *["property float " + s for s in names(degree)],
        "end_header",
        "",
    ]
    path.write_bytes("\n".join(header).encode() + data.tobytes())
    return {"background.ply": path}


def calibration():
    return dict(K=[[84, 0, 32.5], [0, 84, 18.5], [0, 0, 1]], width=65, height=37, ego_from_camera=np.eye(4))


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_portable_ellipses_project_front_to_back(tmp_path, degree):
    path = tmp_path / "splat-background.ply"
    data = points(degree)

    def image(points, pose=None):
        cloud = Cloud.read(write(path, points, degree), len(points))
        cam = PortableCamera(cloud, calibration())
        return cam.draw(np.eye(4), 0.0, world_from_camera=pose)

    img = image(data)
    assert img.rgb[18, 32, 0] > img.rgb[18, 32, 2]
    assert 5 < img.depth_z_m[18, 32] < 6
    reverse = image(data[::-1])
    assert np.array_equal(img.rgb, reverse.rgb)
    assert img.alpha[18, 37] > img.alpha[23, 32]
    pose = np.eye(4)
    pose[0, 3] = 0.6
    moved = image(data, pose)
    assert not np.array_equal(moved.rgb, img.rgb)
    data[:, -4:] = np.array([0.5**0.5, 0, 0, 0.5**0.5])
    rot = image(data)
    assert rot.alpha[18, 37] < rot.alpha[23, 32]
    if degree:
        data[0, 10] = 1
        assert np.any(image(data).rgb != rot.rgb)


def test_blind_rays_receive_sky_but_no_metric_depth(tmp_path):
    data = points()
    data[:, 2] = -5
    layers = write(tmp_path / "bg.ply", data)
    for i, side in enumerate(SKY):
        p = tmp_path / side
        Image.new("RGB", (4, 4), (40 * i, 50, 80)).save(p)
        layers[side] = p
    c = Cloud.read(layers, len(data))
    im = PortableCamera(c, calibration()).draw(np.eye(4), 0)
    assert im.rgb[18, 32].tolist() == [160, 50, 80] and not im.alpha.any() and np.isnan(im.depth_z_m).all()
    layers.pop(SKY[3])
    with pytest.raises(ValueError, match="incomplete"):
        load_sky(layers)


def test_reject_damaged_ply_count_rotation_and_identity(tmp_path):
    path = tmp_path / "splat-background.ply"
    data = points()
    write(path, data)
    manifest = dict(
        gaussian_binding=dict(background_count=2),
        splat_preview=dict(splats=2, assets={"background.ply": path.name}),
        derived_sha256={path.name: file_sha256(path)},
    )
    assert len(load_model(tmp_path, manifest).data) == 2
    with pytest.raises(ValueError):
        load_vertices(path, 3)
    path.write_bytes(path.read_bytes()[:-3])
    with pytest.raises(ValueError, match="byte count"):
        load_vertices(path, 2)
    with pytest.raises(ValueError, match="changed"):
        load_model(tmp_path, manifest)
    data[:, -4:] = 0
    write(path, data)
    with pytest.raises(ValueError):
        load_vertices(path, 2)
    data = points()
    data[0, 2] = np.nan
    write(path, data)
    with pytest.raises(ValueError):
        load_vertices(path, 2)
    for value in [False, 0, 1.0, -2, 10**7]:
        with pytest.raises(ValueError):
            load_vertices(path, value)
    manifest["splat_preview"]["assets"]["background.ply"] = "../bg.ply"
    with pytest.raises(ValueError):
        load_model(tmp_path, manifest)


def test_pinhole_and_transform_validation(tmp_path):
    model = Cloud.read(write(tmp_path / "p.ply", points()), 2)
    bad = calibration()
    bad["K"][0][1] = 12.0
    with pytest.raises(ValueError):
        PortableCamera(model, bad)
    cam = PortableCamera(model, calibration())
    pose = np.diag([1.0, -1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        cam.draw(pose, 0)
    with pytest.raises(ValueError):
        cam.draw(np.eye(4), float("inf"))


def test_explicit_runtime_selection(monkeypatch):
    manifest = dict(rgb=dict(renderer="layered"))
    monkeypatch.delenv("ROADWORLD_PORTABLE_SPLATS", raising=False)
    assert visual_runtime(manifest) == "streetcrafter"
    monkeypatch.setenv("ROADWORLD_PORTABLE_SPLATS", "1")
    assert visual_runtime(manifest) == "streetcrafter"
    manifest["splat_preview"] = {"assets": {}}
    assert visual_runtime(manifest) == "portable"
    monkeypatch.delenv("ROADWORLD_PORTABLE_SPLATS")
    manifest["rgb"]["runtime"] = "portable"
    assert visual_runtime(manifest) == "portable"
    monkeypatch.setenv("ROADWORLD_PORTABLE_SPLATS", "cuda")
    assert visual_runtime(manifest) == "gsplat"


def test_coalescing_requires_same_version_pose_route_and_geometry(tmp_path):
    from shutil import copytree

    path = tmp_path / "base"
    build(path, "first", "First", *sample(), None, dict(dataset="test", synthetic=True))
    base = read_package(path, None)
    root = tmp_path / "visuals"
    child = root / "second"
    copytree(path, child)
    manifest = deepcopy(base.manifest)
    manifest.update(
        id="second",
        gaussian_binding=dict(
            parent="first",
            basis="test",
            binding_sha256="c" * 64,
            parent_version=base.version,
            background_count=4,
        ),
    )

    def revised(doc):
        (child / "manifest.json").write_text(json.dumps(doc))
        return read_package(child, None)

    catalog = {"first": base}
    assert parent_key(revised(manifest), catalog) == "first"
    problems = []
    attach_layers(catalog, root, None, problems)
    assert not problems and "second" in catalog
    shifted = deepcopy(manifest)
    shifted["spawn"]["x_m"] += 1
    assert not parent_key(revised(shifted), catalog)
    rig = child / manifest["calibration"]
    data = json.loads(rig.read_bytes())
    data["route_xyz_m"][1][0] += 0.1
    rig.write_text(json.dumps(data))
    manifest["derived_sha256"][rig.name] = file_sha256(rig)
    assert not parent_key(revised(manifest), catalog)


def test_portable_scanline_schedule_does_not_change_rgb_or_depth(tmp_path):
    data = np.repeat(points(), 20, axis=0)
    data[:, 0] = np.linspace(-0.8, 1.4, len(data))
    data[:, 1] = np.linspace(0.8, -0.5, len(data))
    cam = PortableCamera(Cloud.read(write(tmp_path / "c.ply", data), len(data)), calibration())
    cam.parallel = False
    scalar = cam.draw(np.eye(4), 0.2)
    cam.parallel = True
    parallel = cam.draw(np.eye(4), 0.2)
    for key in ("rgb", "alpha", "depth_z_m"):
        assert getattr(parallel, key).tobytes() == getattr(scalar, key).tobytes()


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_direct_camera_uses_the_same_ellipses_and_background(tmp_path, degree):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("direct gsplat inference requires a CUDA device")
    pytest.importorskip("gsplat")
    from roadworld.gsplat_camera import DirectCamera

    data = points(degree)
    files = write(tmp_path / "c.ply", data, degree)
    for i, side in enumerate(SKY):
        p = tmp_path / side
        Image.new("RGB", (4, 4), (40 * i, 50, 80)).save(p)
        files[side] = p
    model = Cloud.read(files, len(data))
    expected = PortableCamera(model, calibration()).draw(np.eye(4), 0)
    frame = DirectCamera(model, calibration()).draw(np.eye(4), 0)
    assert frame.rgb[0, 0].tolist() == [160, 50, 80] and np.isnan(frame.depth_z_m[0, 0])
    np.testing.assert_array_equal(frame.world_from_camera, expected.world_from_camera)
    np.testing.assert_allclose(frame.rgb, expected.rgb, atol=1)
    np.testing.assert_allclose(frame.alpha, expected.alpha, atol=1e-5)
    np.testing.assert_allclose(frame.depth_z_m, expected.depth_z_m, atol=1e-4)
