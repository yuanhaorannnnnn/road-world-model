import json
import math
from copy import deepcopy
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from roadworld.appearance import ProjectiveCamera, STATIC, SKY, _project, contact_depth, select_views
from roadworld.point_camera import PointCamera
from roadworld.appearance import extend_depth, ProjectedFrame
from roadworld.scene import file_sha256
from roadworld.evidence import read_evidence
from roadworld.photo_checks import check_image
from roadworld.worlds import World
from tools.build_appearance import build
from tools.verify_appearance import held_out_frames, verify


def test_exclude_appearance_and_geometry_source_frames():
    inputs = {"views": [{"frame": "2"}]}
    source = {"check_indices": [8, 18]}
    assert held_out_frames(["8", "18"], inputs, source) == "reserved_scans"
    assert held_out_frames(["18"], inputs, {}) == "unknown"
    with pytest.raises(ValueError, match="unique"):
        held_out_frames(["8", "8"], inputs, source)
    with pytest.raises(ValueError, match="appearance"):
        held_out_frames(["2"], inputs, source)
    with pytest.raises(ValueError, match="appearance"):
        held_out_frames(["2@1"], inputs, source)
    with pytest.raises(ValueError, match="geometry"):
        held_out_frames(["1"], inputs, source)


def test_multicamera_visible_direction_keeps_primary_and_fills_rejected_rays_only():
    d2 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    cosines = np.array([0.99] * 5 + [0.8] * 3 + [0.61] * 2 + [-0.9])
    ids, primary = select_views(d2, cosines, ["centre"] * 5 + ["right"] * 3 + ["left"] * 2 + ["rear"])
    assert list(ids) == [0, 1, 2, 3, 5, 8, 6, 9] and primary == 4
    color = np.zeros((1, 2, 3), dtype=np.uint8)
    depth = np.full((1, 2), 2.0, dtype=np.float32)
    images = np.full((11, 1, 2, 3), 11, dtype=np.uint8)
    images[5:] = 52
    mask = np.ones((11, 1, 2), np.uint8)
    mask[:5, 0, 1] = 0
    donors = np.zeros((1, 2), np.uint8)
    _project(
        color,
        depth,
        np.tile(np.eye(4)[:3], (8, 1, 1)),
        np.ones(8),
        ids,
        images,
        mask,
        np.tile(depth, (11, 1, 1)),
        np.ones_like(donors),
        donors,
        primary,
    )
    assert list(color[0, :, 0]) == [11, 52]
    assert donors.tolist() == [[15, 240]]


def test_oriented_disc_exact_oblique_depth_and_finite_support(tmp_path):
    k = [[32.0, 0, 15.5], [0, 32.0, 15.5], [0.0, 0.0, 1.0]]
    config = dict(width=31, height=31, ego_from_camera=np.eye(4), K=k)
    path = tmp_path / "a.npz"
    np.savez(path, points=[[0.0, 0.0, 5.0]], normals=[[-0.4, 0.2, 1.0]], radius_m=[1.22])
    cam = PointCamera(path, config)
    frame = cam.draw(np.eye(4), 0)
    y, x = (np.mgrid[:31, :31] - 15.0) / 32.0
    z = 5 / (1 - 0.4 * x + 0.2 * y)
    ok = (x * z) ** 2 + (y * z) ** 2 + (z - 5) ** 2 <= 1.22**2
    np.testing.assert_array_equal(np.isfinite(frame.depth_z_m), ok)
    np.testing.assert_allclose(frame.depth_z_m[ok], z[ok], rtol=1e-6)
    np.testing.assert_array_equal(frame.alpha > 0, ok)


def test_nearer_disc_wins_regardless_of_order(tmp_path):
    path = tmp_path / "p.npz"
    cfg = dict(
        width=12,
        height=12,
        K=[[9, 0, 6], [0, 9, 6], [0, 0, 1]],
        ego_from_camera=np.eye(4),
    )
    for sign in (1, -1):
        np.savez(
            path,
            points=[[0.0, 0.0, 8.0], [0.0, 0.0, 3.0]][::sign],
            normals=[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]][::sign],
            rgb=np.array([[0, 0, 250], [100, 31, 8]], np.uint8)[::sign],
            radius_m=[1.0, 1.0],
        )
        result = PointCamera(path, cfg).draw(np.eye(4), 0)
        assert result.depth_z_m[6, 6] == 3
        np.testing.assert_array_equal(result.rgb[6, 6], [100, 31, 8])
        assert math.isnan(result.depth_z_m[0, 0])


def test_projective_occlusion_mask_sky_and_hole_control():
    rgb = np.zeros((1, 6, 3), np.uint8)
    depth = np.array([[3.0, 3.0, np.nan, np.nan, 4.0, 2.0]], np.float32)
    pixels = np.full((1, 1, 6, 3), 125, np.uint8)
    mask = np.array([[[STATIC, 0, SKY, STATIC, STATIC, SKY]]], dtype=np.uint8)
    source_z = np.array([[[3.0, 3.0, np.nan, 2.0, 2.0, np.nan]]], dtype=np.float32)
    count = _project(
        rgb,
        depth,
        np.eye(4)[None, :3],
        np.array([1.0]),
        np.array([0]),
        pixels,
        mask,
        source_z,
    )
    assert count == (1, 1)
    # A marked dynamic pixel, a missing ray and a foreground occluder reject the color.
    np.testing.assert_array_equal(rgb[0, :, 0], [125, 0, 125, 0, 0, 0])
    assert np.isnan(depth[0, 2:4]).all()
    assert depth[0, 4] == 4


def test_sky_is_rotated_but_not_translated():
    pixels = np.zeros((1, 1, 3, 3), np.uint8)
    pixels[:, :, 0] = 91
    pixels[:, :, 1] = 37
    mask = np.array([[[SKY, STATIC, STATIC]]], np.uint8)
    source = np.full((1, 1, 3), 2, np.float32)
    transform = np.eye(4)[None, :3]
    transform[0, 0, 3] = 2
    for d, color in ((np.nan, 91), (2.0, 37)):
        image = np.zeros((1, 1, 3), np.uint8)
        _project(
            image,
            np.array([[d]], np.float32),
            transform,
            np.array([1.0]),
            np.array([0]),
            pixels,
            mask,
            source,
        )
        assert image[0, 0, 0] == color


def test_context_never_replaces_or_occludes_primary_geometry():
    class Fixture:
        def __init__(self):
            self.rgb = np.zeros((1, 4, 3), np.uint8)
            self.depth_z_m = np.array([[2.0, 3.0, 4.0, np.nan]], np.float32)
            self.world_from_camera = np.eye(4)

        def draw(self, pose, t, *, world_from_camera):
            assert pose is None
            np.testing.assert_array_equal(world_from_camera, self.world_from_camera)
            self.rgb[:] = 202
            return self

    image, extra = Fixture(), Fixture()
    depth = np.array([[9.0, np.nan, 2.0, np.nan]], np.float32)
    before = depth.copy()
    added = extend_depth(image, depth, extra)
    assert added.tolist() == [[False, True, False, False]]
    assert image.rgb[0, :, 0].tolist() == [0, 202, 0, 0]
    assert depth[0, 1] == 3.0
    f = ProjectedFrame(
        image.rgb,
        depth,
        np.isfinite(depth),
        image.world_from_camera,
        0.0,
        reprojection={"context_fraction": 0.25},
        ray_source=np.array([[2, 7, 1, 0]], np.uint8),
    )
    np.testing.assert_array_equal(f.actor_depth(), before)


def test_rectified_pack_only_adds_supported_mesh_and_sky(tmp_path):
    base = tmp_path / "package"
    base.mkdir()
    pose = np.eye(4)
    k = np.array([[70.0, 0.0, 50.5], [0.0, 70.0, 50.5], [0.0, 0.0, 1.0]])
    camera = dict(
        world_from_camera=pose.tolist(),
        distortion_k1_k2_p1_p2_k3=[0] * 5,
        K=k.tolist(),
        image="im.png",
        dynamic_mask="mask.png",
        sky_mask="sky.png",
        size=[100, 100],
    )
    config = dict(width=100, height=100, ego_from_camera=pose.tolist(), K=k)
    vertices = np.array([[-1, -1, 4], [1, -1, 4], [1, 1, 4], [-1, 1, 4]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    mesh_depth = contact_depth((vertices, faces), pose, k, 100, 100)
    assert mesh_depth[50, 50] == 4 and not np.isfinite(mesh_depth[10, 10])
    np.savez(
        base / "p.npz",
        points=[[0.0, 0.0, 7.0]],
        normals=[[0.0, 0.0, 1.0]],
        radius_m=[0.1],
    )
    np.savez(base / "mesh.npz", vertices=vertices, triangles=faces)
    np.savez(
        base / "grid.npz", valid_cells=[[True]], x_m=[-1, 1], y_m=[-1, 1], vertex_z_m=np.full((2, 2), 4.0)
    )
    (base / "cal.json").write_text("{}")
    m = dict(
        id="any",
        rgb=dict(renderer="points"),
        calibration="cal.json",
        lidar={"surface": "p.npz"},
        contact={"mesh": "mesh.npz", "coverage": "grid.npz"},
        derived_sha256={p.name: file_sha256(p) for p in base.iterdir()},
    )
    (base / "manifest.json").write_text(json.dumps(m))
    rig = tmp_path / "rig.json"
    rig.write_text(
        json.dumps(
            dict(
                schema="roadworld.rig.v1",
                version=file_sha256(base / "manifest.json"),
                world="any",
                frames={"frame": camera, "renamed": camera, "second": {**camera, "image": "test.png"}},
            )
        )
    )
    pixels = np.full((100, 100, 3), [114, 33, 55], np.uint8)
    mask = np.zeros((100, 100), np.uint8)
    mask[47:53, 47:53] = 255
    sky = np.zeros_like(mask)
    sky[:20] = 255
    for name, arr in (("im", pixels), ("mask", mask), ("sky", sky)):
        Image.fromarray(arr).save(tmp_path / (name + ".png"))
    folder = build(base, tmp_path / "packs", tmp_path, ["frame"], 100, rig_path=rig)
    cam = ProjectiveCamera(base, m, config, folder)
    result = cam.draw(pose, 0)
    assert (
        result.ray_source[10, 10] == 3 and result.ray_source[50, 50] == 4 and result.ray_source[60, 60] == 5
    )
    assert (
        result.contributors[10, 10] == 1
        and result.contributors[50, 50] == 0
        and result.contributors[60, 60] == 1
    )
    assert result.depth_z_m[50, 50] == 4
    np.testing.assert_allclose(result.depth_z_m[np.isfinite(mesh_depth)], 4)
    np.testing.assert_array_equal(np.isfinite(result.depth_z_m), np.isfinite(mesh_depth))
    np.testing.assert_array_equal(result.rgb[50, 50], [90, 102, 115])
    np.testing.assert_array_equal(result.rgb[60, 60], [114, 33, 55])
    np.testing.assert_array_equal(result.rgb[10, 10], [114, 33, 55])
    assert np.isnan(result.depth_z_m[10, 10]) and result.alpha[10, 10] == 0
    assert result.reprojection["views"] == ["frame"]
    reverse = np.diag([-1.0, 1.0, -1.0, 1.0])
    back = cam.draw(reverse, 0)
    assert np.isnan(back.depth_z_m).all() and back.reprojection["views"] == []
    check = pixels.copy()
    check[:, :, 1] += 1
    Image.fromarray(check).save(tmp_path / "test.png")
    with pytest.raises(ValueError, match="duplicated"):
        verify(base, tmp_path / "packs", tmp_path, ["renamed"], rig_path=rig)
    version = file_sha256(base / "manifest.json")
    world = World("any", dict(road=dict(ready=True, path=str(base), manifest_sha256=version)))
    world.bind_appearance(tmp_path / "packs")
    receipt = tmp_path / (version + ".appearance-check.json")
    output = verify(
        base, tmp_path / "packs", tmp_path, ["second"], rig_path=rig, view_dir=receipt.with_suffix(".views")
    )
    assert output["geometry_holdout"] == "unknown"
    assert output["rows"][0]["new_depth_from_mesh"] > 0
    assert output["totals"]["ground_before"]["pixels"] == 0
    assert output["totals"]["ground_after"]["mae"] is None

    def validate(doc):
        receipt.write_text(json.dumps(doc))
        return read_evidence(receipt, world, "appearance-check")

    assert validate(output) == output
    image = check_image(tmp_path, output, 0)
    sheet = np.array(Image.open(BytesIO(image)))
    assert sheet.shape == (200, 200, 3)
    np.testing.assert_array_equal(sheet[50, 50], [0, 0, 0])
    assert sheet[150, 150, 2] == 0
    assert sheet[160, 160, 1] == 5
    with pytest.raises(FileNotFoundError):
        check_image(tmp_path, output, -1)
    bad = deepcopy(output)
    bad["totals"]["static_after"]["absolute_error"] += 1
    with pytest.raises(ValueError, match="pooled"):
        validate(bad)
    bad = deepcopy(output)
    bad["rows"][0]["source_sha256"]["image"] = file_sha256(tmp_path / "im.png")
    with pytest.raises(ValueError, match="duplicate"):
        validate(bad)
    bad = deepcopy(output)
    bad["rows"][0]["capture_id"] = "frame"
    with pytest.raises(ValueError, match="appearance"):
        validate(bad)
    with pytest.raises(ValueError, match="renderer"):
        validate({**output, "appearance_sha256": "0" * 64})
    with pytest.raises(ValueError, match="digest"):
        bad = deepcopy(output)
        bad["rows"][0]["atlas"]["sha256"] = "../example"
        validate(bad)
    next(receipt.with_suffix(".views").glob("*.png")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        check_image(tmp_path, output, 0)
    (folder / "layers.npy").write_bytes(b"altered")
    with pytest.raises(ValueError, match="file changed"):
        ProjectiveCamera(base, m, config, folder)
