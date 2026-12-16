"""Projection, optical depth hypotheses and their independent verification."""

from hashlib import sha256
from io import BytesIO
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import pytest

from roadworld.protocol import CAMERA_AXES, RequestError
from roadworld.returns import FitPoints, compose, header, VERTEX, nearest
from roadworld.scene import file_sha256
from tools.prepare_returns import build
from tools.build_point_world import read_sequence
from tools.verify_returns import verify


def zipped(parts):
    target = BytesIO()
    with ZipFile(target, "w") as z:
        for key, raw in parts.items():
            z.writestr(key, raw)
    return target.getvalue()


def world_at(root, source):
    package = root / "world"
    package.mkdir()
    # Only asset integrity is needed for this projection fixture.
    (package / "item").write_bytes(b"mesh")
    manifest = dict(
        id="unit",
        source=source,
        calibration="item",
        contact=dict(mesh="item", coverage="item"),
        lidar=dict(surface="item"),
        derived_sha256={"item": file_sha256(package / "item")},
    )
    (package / "manifest.json").write_text(json.dumps(manifest))
    return package


@pytest.fixture
def fixture(tmp_path):
    points = np.array(
        [
            [0, 0, 21],
            [0.25, 0, 21],
            [0.5, 0, 22],
            [0.25, 0, 21],
            [2.04, 0, 24.125],
            [4.5, 0, 26],
            [4, 0, 24],
            [1.25, 0, 19],
            [0, 0, 20],
        ]
    )
    src = tmp_path / "source.npz"
    np.savez(src, points=points, route=[[0.0, 0.0, 0.0], [12, 0, 0]], check_points=[[5.0, 0.0, 24.0]])
    package = world_at(tmp_path, dict(sha256=file_sha256(src)))
    index = tmp_path / "index"
    summary = build(package, src, index)
    world = SimpleNamespace(version=summary["version"], key="unit")
    fit = FitPoints(index, world)
    camera = np.eye(4)
    camera[2, 3] = 20
    jpg = BytesIO()
    Image.new("RGB", (6, 1), (130, 140, 150)).save(jpg, "JPEG")
    parts = {
        "color.jpg": jpg.getvalue(),
        "depth.f32": np.array([2, 3, 4, 9, np.nan, 8], "<f4").tobytes(),
        "support.u8": bytes([1, 6, 7, 7, 3, 6]),
    }
    meta = dict(
        schema="roadworld.view.v1",
        world="unit",
        version=summary["version"],
        camera_axes=CAMERA_AXES,
        width=6,
        height=1,
        world_from_camera=camera.tolist(),
        K=[[4, 0, 0.5], [0, 4, 0.5], [0, 0, 1]],
        counts=[0, 1, 0, 1, 0, 0, 2, 2, 0],
        renderer={"provider": "projective"},
        sha256={k: sha256(v).hexdigest() for k, v in parts.items()},
    )
    parts["view.json"] = json.dumps(meta).encode()
    view = tmp_path / "view.zip"
    view.write_bytes(zipped(parts))
    digest = sha256(parts["view.json"]).hexdigest()
    archive = compose(view.read_bytes(), fit, digest)
    with ZipFile(BytesIO(archive)) as z:
        files = {k: z.read(k) for k in z.namelist()}
    return SimpleNamespace(
        fit=fit,
        index=index,
        world=world,
        source=src,
        package=package,
        original=view,
        data=archive,
        files=files,
        digest=digest,
    )


def test_evidence_uses_nearest_fit_only_without_mutating_view(fixture):
    f = fixture
    assert f.files["view.zip"] == f.original.read_bytes()
    assert len(f.fit.load()) == 9
    with pytest.raises(FileExistsError):
        build(f.package, f.source, f.index)
    rows = PlyData.read(BytesIO(f.files["returns.ply"]))["vertex"].data
    assert rows["fit_index"].tolist() == [1, 4, 5]
    assert rows["substitute"].tolist() == [1, 0, 1]
    np.testing.assert_equal(np.frombuffer(f.files["alternative.f32"], "<f4"), [2, 1, 4, 6, np.nan, 8])
    res = verify(BytesIO(f.data), world=f.package, source=f.source, original=f.original)
    assert res["matched"] == 3 and res["extended"] == 4 and res["unmatched"] == 1 and res["changed"] == 2
    assert res["nearest_checked"] and res["original_view_checked"]
    assert not verify(BytesIO(f.data))["nearest_checked"]


def test_reject_mismatched_identity_and_changed_input(fixture):
    f = fixture
    with pytest.raises(RequestError) as conflict:
        compose(f.original.read_bytes(), f.fit, "d" * 64)
    assert conflict.value.status == 409
    with pytest.raises(ValueError, match="version"):
        FitPoints(f.index, SimpleNamespace(key="other", version=f.world.version))
    f.fit.path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        f.fit.load()
    f.source.write_bytes(b"bad")
    with pytest.raises(ValueError, match="original NPZ"):
        verify(BytesIO(f.data), world=f.package, source=f.source)


def modified(files):
    summary = json.loads(files["comparison.json"])
    summary["sha256"] = {name: sha256(files[name]).hexdigest() for name in summary["sha256"]}
    return BytesIO(zipped({**files, "comparison.json": json.dumps(summary).encode()}))


@pytest.mark.parametrize(
    "field", ["x", "optical_z_m", "u", "v", "substitute", "estimated_z_m", "alternative", "frame"]
)
def test_resealed_projection_must_still_fit(fixture, field):
    f = fixture
    files = f.files
    if field == "alternative":
        a = np.frombuffer(files["alternative.f32"], "<f4").copy()
        a[0] += 1
        files["alternative.f32"] = a.tobytes()
    elif field == "frame":
        doc = json.loads(files["source.json"])
        doc["frames"][0]["count"] += 1
        files["source.json"] = json.dumps(doc).encode()
    else:
        prefix = header(3, f.digest)
        v = np.frombuffer(files["returns.ply"], dtype=VERTEX, offset=len(prefix)).copy()
        v[field][0] += 1
        files["returns.ply"] = prefix + v.tobytes()
    with pytest.raises(ValueError):
        verify(modified(files))


def test_internal_consistency_is_weaker_than_original_source(fixture):
    f = fixture
    prefix = header(3, f.digest)
    v = np.frombuffer(f.files["returns.ply"], dtype=VERTEX, offset=len(prefix)).copy()
    # An equal-depth duplicate is still the wrong source row.
    v["fit_index"][0] = 3
    f.files["returns.ply"] = prefix + v.tobytes()
    assert not verify(modified(f.files))["nearest_checked"]
    with pytest.raises(ValueError, match="nearest"):
        verify(modified(f.files), world=f.package, source=f.source)


def test_projection_holes_crop_and_missing_points():
    keep = np.ones((1, 3), bool)
    points = np.array([[0.0, 0.0, -0.1], [0, 0, 0.1], [0, 0, 1], [0.5, 0, 1], [1.0, 0, 1], [2.0, 0, 1]])
    box = np.array([[-1.0, -1, -1], [2, 1, 2]])
    z, ids = nearest(points, box, np.eye(4), np.eye(3), keep)
    assert ids.tolist() == [[2, 4, -1]]
    assert np.isinf(z[0, 2])
    _, empty = nearest(points, box, np.eye(4), np.eye(3), ~keep)
    assert (empty == -1).all()


def test_ply_order_mask_and_reserved_frame_exclusion(tmp_path):
    source = tmp_path / "sequence"
    poses = source / "ego_pose"
    scans = source / "lidar/background"
    poses.mkdir(parents=True)
    scans.mkdir(parents=True)
    vertex = np.zeros(
        2, dtype=[(k, "f4") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue", "mask")]
    )
    vertex["mask"] = [0, 1]
    for idx in range(6):
        pose = np.eye(4)
        pose[0, 3] = 21000 + idx
        np.savetxt(poses / f"{idx:06d}.txt", pose)
        PlyData([PlyElement.describe(vertex, "vertex")]).write(str(scans / f"{idx:06d}.ply"))
    desc = read_sequence(source, 6, 1)[-1]
    package = world_at(tmp_path, desc)
    result = build(package, source, tmp_path / "private")
    fit = FitPoints(tmp_path / "private", SimpleNamespace(key="unit", version=result["version"]))
    assert [f["capture"] for f in fit.doc["frames"]] == [0, 1, 2, 3, 5]
    assert fit.load()[:, 0].tolist() == [0, 1, 2, 3, 5]
    altered = np.asarray(desc["world_from_source"])
    altered[0, 3] += 1
    with pytest.raises(ValueError, match="first pose"):
        read_sequence(source, 6, 1, recorded_transform=altered)


@pytest.mark.parametrize("invalid", ["manifest", "shape", "inf", "zero", "wrong_dtype"])
def test_invalid_view_reference(fixture, tmp_path, invalid):
    from tools.evaluate_returns import from_bundle

    f = fixture
    z = np.full((1, 6), np.nan)
    if invalid == "shape":
        z = z.T
    if invalid == "inf":
        z[0, 0] = np.inf
    if invalid == "zero":
        z[0, 0] = 0
    if invalid == "wrong_dtype":
        z = np.ones((1, 6), dtype="i4")
    r = tmp_path / "external.npz"
    archive = tmp_path / "projection.zip"
    archive.write_bytes(f.data)
    np.savez(r, view_json_sha256="0" * 64 if invalid == "manifest" else f.digest, depth_z_m=z)
    with pytest.raises(ValueError, match="different observation|reference optical"):
        from_bundle(f.package, f.source, archive, r)


def test_independent_check_retains_unsupported_and_worse_pixels(fixture, tmp_path):
    from tools.evaluate_returns import from_bundle, write

    f = fixture
    ref = tmp_path / "reference.npz"
    # Pixel 0 is primary. Pixel 2 has no reference. The independently
    # observed return in pixel 5 must not participate in the reconstruction.
    np.savez(ref, view_json_sha256=f.digest, depth_z_m=np.array([[2.0, 1.0, np.nan, 9.0, np.nan, 4.0]]))
    path = tmp_path / "projection.zip"
    path.write_bytes(f.data)
    samples, meta = from_bundle(f.package, f.source, path, ref)
    doc = write(tmp_path / "result", samples, meta)
    assert samples[:, 1].tolist() == [1, 3, 5] and samples[:, 6].tolist() == [1, 1, 0]
    result = doc["stats"]["all"]
    assert result["improved"] == result["worsened"] == result["unchanged"] == 1
    assert doc["stats"]["substituted"]["count"] == 2 and doc["frames"][0]["reference_missing"] == 1
    with pytest.raises(FileExistsError):
        write(tmp_path / "result", samples, meta)
    with pytest.raises(ValueError, match="bridge"):
        from_bundle(f.package, f.source, path, None)


def test_no_reference_is_not_zero_error(fixture, tmp_path):
    from tools.evaluate_returns import from_bundle, summary

    f = fixture
    ref = tmp_path / "reference.npz"
    np.savez(ref, view_json_sha256=f.digest, depth_z_m=np.full((1, 6), np.nan))
    path = tmp_path / "projection.zip"
    path.write_bytes(f.data)
    samples, _ = from_bundle(f.package, f.source, path, ref)
    assert samples.shape == (0, 8)
    assert summary(samples)["all"] == {"count": 0}
