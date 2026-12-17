"""Pose-only district visibility, sample ownership and shadow submission (no GL)."""

from types import SimpleNamespace

import numpy as np
import pytest

from roadworld.district.camera import Camera, _BAYER, _cut, _pass, _wire_limits, WHITE, raster
from roadworld.district.lod import DISTRICT, MODEL_CULL, PHOTO_CULL, SURVEY, tree_tiers
from roadworld.gpu import district, surfaces
from roadworld.gpu.driver import NATIVE


def ordered(weight, b):
    return sum(1 << i for i in range(4) if 4 * ((b + 4 * i) & 15) + ((b + i) & 3) + 0.5 < 64 * weight)


def test_all_bayer_thresholds_and_centre_ray():
    for step in range(65):
        masks = [ordered(step / 64, b) for b in _BAYER.ravel()]
        assert sum(int(mask).bit_count() for mask in masks) == step
        for mask in masks:
            inverse = (~mask) & 15
            assert not (mask & inverse) and mask | inverse == 15
            assert (mask & 1) + (inverse & 1) == 1
            # A2C cannot enable a sample assigned to the other tier.
            for alpha in range(16):
                assert (mask & alpha) | (inverse & alpha) == alpha
    assert all(ordered(0.5, b).bit_count() == 2 for b in range(16))
    assert sum(ordered(0.5, b) & 1 for b in range(16)) == 8


def test_coverage_union_across_mismatched_depth_and_partial_silhouettes():
    # Two triangles with different underlying depths. Capture must use
    # retained bits wherever geometry exists and its own cut elsewhere.
    for a in range(16):
        for b in range(16):
            for local in range(16):
                bits = (a << 4) | (a & 5)
                bits |= (b << 4) | (b & 10)
                keep = (bits & 15) | (local & ~(bits >> 4))
                photo = (~keep) & 15
                assert photo & (a | b) == (a | b) & ~((a & 5) | (b & 10))
                assert (photo ^ ~local) & ~(a | b) & 15 == 0


def test_tree_ring_monotone_and_same_threshold():
    assert tree_tiers(35) == tree_tiers(55) == ((1, 1.0),)
    assert tree_tiers(80) == tree_tiers(185) == ((2, 1.0),)
    assert tree_tiers(67.5) == ((1, 0.5), (2, -0.5))
    previous = 1.0
    for d in np.linspace(55.0, 80.0, 251)[1:-1]:
        (one, near), (two, inverse) = tree_tiers(d)
        assert (one, two) == (1, 2) and near == -inverse
        assert 0 < near < previous and previous - near < 0.007
        previous = near


def test_reference_tree_sample_partition():
    xyz = np.array([[-4, -4, 1, 0, 0], [12, -4, 1, 0, 0], [-4, 12, 1, 0, 0]], np.float32)

    def tree(fade, red):
        return SimpleNamespace(
            faces=np.array([[0, 1, 2]], np.int32),
            image=WHITE,
            shade=np.full((3, 3), red, np.float32),
            mode=raster.FLAT,
            fade=fade,
        )

    objects = [(xyz, tree(0.5, 10)), (xyz, tree(-0.5, 30))]
    for order in [objects, objects[::-1]]:
        z, rgb, _ = _pass(order, 4, 4, np.eye(4), np.eye(3))
        assert np.all(z == 1)
        np.testing.assert_array_equal(rgb[:, :, 0], np.where(_BAYER < 8, 10, 30))


@pytest.mark.parametrize(
    "d,r,count", [(160, 160, 16), (210, 201, 8), (210, 225, 8), (235, 227, 0), (240, 240, 0)]
)
def test_reference_no_sky_or_mixed_depth(d, r, count):
    pose = np.eye(4)
    pose[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    k = np.diag([1.0e8, 1.0e8, 1.0])
    z = np.full((4, 4), 1 / d)
    photo = np.full_like(z, 1 / r)
    _cut(z, photo, np.zeros_like(z), pose, k)
    assert np.count_nonzero(z) == count
    assert np.all((z > 0) ^ (photo > 0))
    assert set(np.maximum(z, photo).ravel()) <= {1 / d, 1 / r}


def test_filament_visibility_matches_the_district_cut():
    pose = np.eye(4)
    pose[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    k = np.diag([1.0e8, 1.0e8, 1.0])
    scratch = np.zeros((4, 4), np.float32)
    _wire_limits(scratch, pose, k)
    for r in (180, 195, 210, 225, 240):
        z = np.full_like(scratch, 1 / r)
        _cut(z, np.zeros_like(z), np.zeros_like(z), pose, k)
        np.testing.assert_array_equal(z > 0, 1 / r > scratch)


def test_stable_quadtree_guard_bands_and_submission():
    def row(key, x):
        return dict(key=key, bounds=[[x, -1, -1], [x + 1, 1, 1]])

    def node(levels, *children):
        return dict(levels=levels, children=children)

    nodes = dict(
        root=node([row("parent", 200)], "a", "b"),
        a=node([row("a", 200), row("hi", 200)]),
        b=node([row("b", 400)]),
    )
    doc = dict(
        layers=dict(buildings=[row("edge", 250), row("out", 270)]),
        instances=[dict(base_m=[68, 0, 0], family="oak", angle_rad=0, scale_m=[5, 5, 10])],
        trees=dict(oak=[row(i, 0) for i in range(3)]),
        survey=dict(nodes=nodes, roots=["root"]),
        light=dict(azimuth_from_east_deg=0, altitude_deg=45),
    )
    src = Camera(
        SimpleNamespace(doc=doc),
        dict(width=8, height=8, K=[[5, 0, 4], [0, 5, 4], [0, 0, 1]], ego_from_camera=np.eye(4)),
        task=True,
    )
    pose = np.eye(4)
    pose[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    assert MODEL_CULL > DISTRICT[1] and PHOTO_CULL > SURVEY[1]
    assert [r["key"] for _, r, _, _ in src._potential(pose)] == [1, 2, "a", "edge", "b"]
    for x in [-100, 0, 100, -300, 0]:
        pose[0, 3] = x
        assert [r["key"] for _, r, _, _ in src._potential(pose) if r in src.photos] == ["a", "b"]
    scene = district.District.__new__(district.District)
    scene.source, scene.lake = src, None

    def tile(device, row):
        labels = ["Capture", "Backdrop"] if row in src.photos else ["Bark"]
        return SimpleNamespace(parts=[(label, (1, 0, 0, 0, 0)) for label in labels])

    scene._tile = tile
    keys, transforms, fades = scene._visible(None, pose)
    assert keys.shape == (7, 5) and transforms.shape == (7, 4, 4)
    assert fades[:, 1].tolist() == [1, 1, 3, 1, 3, 2, 2]
    assert fades[0, 0] == -fades[1, 0] and 0 < fades[0, 0] < 1
    assert np.array_equal(transforms[0], transforms[1])


@pytest.mark.parametrize("span,stride,end", [(district.NEAR, 4, 48), (district.FAR, 32, 180)])
def test_chart_snap_projection_and_pcf_margin(span, stride, end):
    texel = span / district.MAP_SIZE
    pose = np.eye(4)
    previous = None
    for x in np.arange(-65.0, 65.0, 0.05):
        pose[:3, 3] = (x, -x, 3)
        centre = district._centre(pose, span)
        assert np.all(centre / texel % stride == 0)
        assert np.max(np.abs(centre - pose[:2, 3])) + end + 2 * texel < span / 2
        if previous is not None:
            assert np.max(np.abs(centre - previous)) <= texel * stride
        previous = centre
        pose[:3, :3] = np.roll(pose[:3, :3], 1, axis=1)
        pose[2, 3] = 150.0
        assert np.array_equal(centre, district._centre(pose, span))
    # A high caster outside the raw XY square projects into the near chart.
    boxes = [[[90, 0, 0], [95, 1, 50]], [[90, 0, 0], [95, 1, 5]]]
    projected = district._project(boxes, np.array([1.0, 0.0, 1.0]), 0.0)
    assert district._inside(projected, (0.0, 0.0), district.NEAR).tolist() == [0]


def test_independent_cache_replay_and_landscape(monkeypatch):
    monkeypatch.setattr(surfaces, "_active_light", [None, None])
    calls = []
    device = SimpleNamespace(environment=lambda *args: calls.append(args))
    city = surfaces.Lighting([1, 0, 1], 1, 2, None, city=True)
    scene = surfaces.Lighting([0, 0, 1], 1, 2, None, city=False)
    pose = np.eye(4)

    def build():
        return np.zeros((1, 5), np.int32), pose[None].copy()

    def draw(x):
        calls.clear()
        pose[0, 3] = x
        city.draw(
            device,
            pose,
            district._centre(pose, district.NEAR),
            district.NEAR,
            build,
            lambda: (*build(), np.array([[1.0, 1.0]])),
            far=(district._centre(pose), district.FAR, build),
        )
        return [c[5] if len(c) > 5 else 0 for c in calls if c[4]]

    assert draw(0) == [0, 1]
    initial = calls[-1]
    assert draw(0) == []
    assert draw(0.3) == [0]
    assert draw(200) == [0, 1]
    assert draw(0) == [0, 1]
    for a, b in zip(initial, calls[-1]):
        np.testing.assert_array_equal(a, b)
    scene.draw(device, pose, (0.0, 0.0), 256.0, build, build)
    assert len(calls[-1]) == 5 and calls[-1][0].shape == (8,)
    assert draw(0) == [0]


def test_shader_contract():
    shader = NATIVE / "glsl"
    surface = (shader / "surface.frag.glsl").read_text()
    assert "gl_SampleMask[0] = mask" in surface
    assert "imageAtomicOr(ownership" in surface and "imageLoad(ownership" in surface
    assert "gl_NumSamples == 4" in surface and "ordered(data.a" in surface
    assert "centre.w" in (shader / "resolve.frag.glsl").read_text()
    assert "mode == 13" in (shader / "light.frag.glsl").read_text()
    assert f"int size = {district.MAP_SIZE};" in (NATIVE / "context.h").read_text()


def test_overlapping_foliage_does_not_share_screen_locked_holes():
    shader = (NATIVE / "glsl/surface.frag.glsl").read_text()
    assert "uint(gl_PrimitiveID) >> 2" in shader
    assert "b ^= int((card * 0x9e3779b9u) >> 28)" in shader

    def alpha(b, card, weight):
        b ^= 9
        phase = ((card * 0x9E3779B9) & 0xFFFFFFFF) >> 28
        return ordered(weight, ((b >> 2) | ((b & 3) << 2)) ^ phase)

    # Same coverage budget for any folded card, including both extremes.
    for card in range(32):
        for step in range(65):
            assert sum(alpha(b, card, step / 64).bit_count() for b in range(16)) == step
    # Previously every layer exposed exactly the same two samples at 50%.
    for b in range(16):
        masks = [alpha(b, card, 0.5) for card in range(8)]
        assert all(mask.bit_count() == 2 for mask in masks)
        assert np.bitwise_or.reduce(masks) == 15
