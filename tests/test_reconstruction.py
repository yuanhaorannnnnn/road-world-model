"""Small data-only fixtures exercise the same import and audit paths as Studio."""

from hashlib import sha256
from io import BytesIO
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from roadworld.capture_bundle import unpack, SCHEMA
from roadworld.photographs import exposure, Recipe, seeds, inspect_source
from roadworld.protocol import RequestError
from roadworld.point_import import point_archive
from roadworld.image_evaluation import compare, pool, check_files
from roadworld.layered_camera import blend_rgb, LayeredCamera
from roadworld.appearance import ProjectedFrame
from roadworld.scene import file_sha256
from roadworld.splat_fit import _order
from tools.reconstruct import build
from tools.build_sample_world import sample


def png(data):
    stream = BytesIO()
    Image.fromarray(data).save(stream, format="PNG")
    return stream.getvalue()


def bundle(root, modify=None, *, full=False):
    if full:
        cloud, route, rgb = sample()
    else:
        cloud = route = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
        rgb = np.zeros((2, 3), np.uint8)
    frames = {}
    assets = {
        "empty.png": png(np.zeros((96, 144), np.uint8)),
        "road.npz": point_archive(dict(points=cloud, route=route, rgb=rgb)),
    }
    for i in range(3):
        name = "lens-" + str(i)
        frame = name + ".png"
        data = np.empty((96, 144, 3), np.uint8)
        data[:] = [20, 60, 80 + i]
        data[:20] = [10, 100, 180]
        assets[frame] = png(data)
        frames[name] = dict(
            image=frame,
            dynamic_mask="empty.png",
            sky_mask="empty.png",
            camera_id="cam-A",
            capture_id=str(i),
            split="fit" if i < 2 else "check",
            size=[144, 96],
            K=[[128.0, 0.0, 72.0], [0.0, 128.0, 48.0], [0.0, 0.0, 1.0]],
            distortion_k1_k2_p1_p2_k3=[0.0] * 5,
            world_from_camera=[[1, 0, 0, 17], [0, 0, 1, -26.0 + i], [0, -1, 0, 2], [0, 0, 0, 1]],
        )
    if modify:
        modify(frames, assets)
    doc = dict(schema=SCHEMA, unit="m", camera_axes="right-down-forward", synthetic=True, frames=frames)
    path = root / "camera.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("capture.json", json.dumps(doc))
        for k, v in assets.items():
            archive.writestr(k, v)
    return path


def test_capture_import_to_new_world(tmp_path):
    path = bundle(tmp_path, full=True)
    dst = tmp_path / "build"
    r = build(path, dst, dict(id="north", width=144, spawn_m=10))
    assert r["checks"] == 1 and r["comparison"]["common"] > 0
    assert r["input_sha256"] == file_sha256(path)
    assert r["source"]["views"] == 2 and r["source"]["captures"] == 2
    assert r["source"]["cameras"] == {"cam-A": 2}
    folder = dst / "appearance" / r["version"]
    cam, info = inspect_source(dst / "worlds" / "north", folder)
    assert info == r["source"]
    assert not {"lens-2"} & {v["frame"] for v in cam.views}
    points = seeds(cam, Recipe(primitives=1024))
    assert len(points["xyz"]) == 1024
    np.testing.assert_allclose(np.linalg.norm(points["rotation"], axis=1), 1, atol=1.0e-6)
    assert np.min(points["scale"]) > 0
    with (folder / "pixels.npy").open("ab") as out:
        out.write(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        inspect_source(dst / "worlds" / "north", folder)


@pytest.mark.parametrize(
    "modify",
    [
        lambda views, files: views["lens-2"].update(capture_id="1", camera_id="right"),
        lambda views, files: files.update({"lens-2.png": files["lens-0.png"]}),
        lambda views, files: views["lens-0"].update(size=[144, 98]),
        lambda views, files: views["lens-0"].update(sky_mask="absent.png"),
        lambda views, files: views["lens-0"].update(K=[[1, 0, 0], [0, 0, 0], [0, 0, 1]]),
        lambda views, files: views["lens-0"].update(world_from_camera=np.diag([-1, 1, 1, 1]).tolist()),
        lambda views, files: files.update({"../outside": b"blocked"}),
        lambda views, files: files.update({"other": b"undeclared"}),
        lambda views, files: views["lens-1"].update(world_from_camera=views["lens-0"]["world_from_camera"]),
        lambda views, files: views["lens-1"].update(split="unknown"),
    ],
)
def test_malformed_inputs(tmp_path, modify):
    with pytest.raises(RequestError):
        unpack(bundle(tmp_path, modify), tmp_path / "work")
    assert not (tmp_path / "outside").exists()


def test_exposure_reduction_and_weak_priors():
    layers = np.ones((1, 4, 4), np.uint8)
    layers[0, 0, 0] = 0
    camera = SimpleNamespace(
        views=[dict(height=4)],
        pixels=np.zeros((1, 4, 4, 3), np.uint8),
        layers=layers,
        source_k=np.eye(3)[None],
        depths=np.ones_like(layers, dtype=np.float32),
        parallax=None,
    )
    camera.pixels[0, 0, 0] = 255
    _, small, _, k = exposure(camera, 0, 2)
    assert small.tolist() == [[0, 1], [1, 1]] and k[0, 0] == 0.5
    assert len(np.unique(_order(4, 17, 6)[:4])) == 4
    np.testing.assert_array_equal(_order(4, 17, 6), _order(4, 17, 6))
    for key, value in [("steps", True), ("degree", 3), ("width", 0), ("primitives", 1)]:
        with pytest.raises(ValueError):
            Recipe(**{key: value})


def test_model_colour_never_claims_depth():
    shape = (42, 72)
    rgb = np.full((*shape, 3), 77, np.uint8)
    source = np.full(shape, 2, np.uint8)
    source[8:12, 4:10] = 0
    source[:, 34:55] = 7
    z = np.full(shape, 3.0, np.float32)
    z[source == 0] = np.nan
    cam = SimpleNamespace(width=72, height=42, K=np.eye(3), ego_from_camera=np.eye(4))
    frame = ProjectedFrame(
        rgb,
        z,
        np.isfinite(z).astype(np.float32),
        np.eye(4),
        0.1,
        reprojection={"context_fraction": 0.3},
        ray_source=source,
    )
    cam.draw = lambda *a, **kw: frame
    gs = SimpleNamespace(**vars(cam))
    gs.draw = lambda *a, **kw: SimpleNamespace(rgb=np.full_like(rgb, 220), alpha=np.full(shape, 0.5))
    result = LayeredCamera(cam, gs).draw(np.eye(4), 0.1)
    assert np.any(result.rgb != rgb) and np.all(result.fill[source == 0] > 0)
    assert not result.fill[source != 0].any()
    np.testing.assert_equal(frame.depth_z_m, result.depth_z_m)
    np.testing.assert_equal(frame.actor_depth(), result.actor_depth())
    assert np.isnan(result.actor_depth()[:, 35]).all()


def test_complete_domain_and_recompute(tmp_path):
    image = np.zeros((3, 5, 3), np.uint8)
    samples = dict(
        mask=np.ones((3, 5), np.uint8),
        reference=image,
        reference_z=np.ones((3, 5)),
        alpha=np.ones((3, 5)),
        texture_source=np.ones((3, 5), np.uint8),
    )
    for name in ("points", "texture", "gaussian", "shifted"):
        samples[name] = image.copy()
        samples[name + "_z"] = np.ones((3, 5))
    samples["gaussian"][0, 0] = 255
    samples["gaussian_z"][0, 0] = np.nan
    samples["layered"], samples["blend"], samples["fill"] = blend_rgb(
        samples["texture"], samples["texture_source"], samples["gaussian"], samples["alpha"]
    )
    samples["layered_z"] = samples["texture_z"]
    row = compare(samples)
    stats = row["scores"]["gaussian"]
    assert stats["common"]["mae"] == 0 and stats["static"]["mae"] == 17
    assert stats["common"]["perfect"] and stats["missing"] == 1
    assert stats["common_depth"]["p95_m"] == 0
    path = tmp_path / "0000.npz"
    np.savez(path, **samples)
    row["archive_sha256"] = file_sha256(path)
    report = dict(schema="roadworld.reconstruction-check.v1", views=[row], total=pool([row]))
    assert check_files(tmp_path, report)
    row["common"] += 1
    with pytest.raises(ValueError, match="scores"):
        check_files(tmp_path, report)
    row["archive_sha256"] = sha256(b"").hexdigest()
    with pytest.raises(ValueError, match="changed"):
        check_files(tmp_path, report)


def test_different_static_support_can_reverse_the_ranking():
    from roadworld.reconstruction import paired_summary

    rows = [
        dict(
            common=3,
            static=4,
            scores={"texture": 1.0, "layered": 2.0},
            rgb_abs_sum={"texture": {"common": 9, "static": 36}, "layered": {"common": 18, "static": 18}},
        ),
        dict(
            common=1,
            static=1,
            scores={"texture": 3.0, "layered": 3.0},
            rgb_abs_sum={"texture": {"common": 9, "static": 9}, "layered": {"common": 9, "static": 9}},
        ),
    ]
    summary = paired_summary(rows)
    assert summary["mae"] == {"texture": 1.5, "layered": 2.25}
    assert summary["domains"]["static"] == dict(pixels=5, mae={"texture": 3.0, "layered": 1.8})
    assert summary["domains"]["other"] == dict(pixels=1, mae={"texture": 9.0, "layered": 0.0})
    assert paired_summary(rows[1:])["domains"]["other"]["mae"]["texture"] is None
    assert paired_summary([])["domains"]["common"] == dict(pixels=0, mae={})
    rows[0]["rgb_abs_sum"]["texture"]["common"] = 66
    with pytest.raises(ValueError):
        paired_summary(rows)


def test_fused_mix_respects_recorded_byte_weights_and_grid():
    rng = np.random.default_rng(130)
    g, m = rng.integers(0, 256, (2, 42, 50, 3), dtype=np.uint8)
    source = rng.integers(1, 9, (42, 50), dtype=np.uint8)
    alpha = rng.uniform(-0.01, 1.01, source.shape).astype(np.float32)
    rgb, blend, fill = blend_rgb(g, source, m, alpha)
    a = alpha.clip(0, 1)
    w = 0.88 * a
    w[np.isin(source, [2, 5, 7])] *= 0.22
    w[source == 3] = 0.16 * (1 - a[source == 3])
    w[source == 8] = 0.32 * a[source == 8]
    expected = np.rint(255 * w).astype(np.uint8)
    fraction = expected[:, :, None].astype(np.float32) / 255
    assert blend.tobytes() == expected.tobytes()
    assert np.array_equal(rgb, np.rint(g + (m.astype(np.float32) - g) * fraction))
    assert not fill.any()
    with pytest.raises(ValueError):
        blend_rgb(g[:-1], source, m, alpha)


def test_standalone_fit_uses_only_matching_components(monkeypatch):
    from roadworld import reconstruction_jobs as jobs

    monkeypatch.setattr(
        jobs.importlib.util, "find_spec", lambda key: True if key in ("torch", "gsplat") else None
    )
    monkeypatch.setattr(jobs.Path, "exists", lambda path: str(path) == "/dev/nvidiactl")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("ROADWORLD_PORTABLE_SPLATS", raising=False)
    assert not jobs._gpu_runtime()
    monkeypatch.setenv("ROADWORLD_PORTABLE_SPLATS", "cuda")
    assert jobs._gpu_runtime()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert not jobs._gpu_runtime()


def test_direct_sky_color_and_gradient_are_face_local():
    torch = pytest.importorskip("torch")
    from roadworld.gsplat_camera import cube_faces, sample_sky

    faces = torch.arange(6, dtype=torch.float32).reshape(6, 1, 1, 1).expand(6, 3, 3, 3).contiguous()
    faces.requires_grad_()
    rays = torch.tensor(
        [[[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0], [0.0, 0, 1.0], [0.0, 0, -1.0]]]
    )
    image = sample_sky(cube_faces(faces), rays)
    torch.testing.assert_close(image[0, :, 0], torch.arange(6, dtype=torch.float32))
    image[0, 4].sum().backward()
    assert faces.grad[4].sum().item() == pytest.approx(3)
    assert not torch.count_nonzero(faces.grad[[0, 1, 2, 3, 5]])
