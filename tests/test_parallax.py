"""Calibrated transport may colour a missing ray but cannot create geometry."""

import numpy as np

from roadworld.parallax import INV_Z, plane_samples, reduced_image, transport, witnesses


def test_disparity_selects_correct_plane_and_excludes_masks_and_finite_depth():
    h, w = 80, 96
    rng = np.random.default_rng(28)
    rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    layers = np.ones((h, w), np.uint8)
    depth = np.full((h, w), np.nan, dtype=np.float32)
    depth[50:65, 50:65] = 5
    layers[24:35, 22:30] = 0
    layers[56:63, 10:22] = 2
    k = np.array([[80.0, 0, w / 2], [0, 80.0, h / 2], [0, 0, 1.0]])
    anchor = np.eye(4)
    other = anchor.copy()
    # Set the baseline so exactly one of the hypotheses moves by 8 pixels.
    other[0, 3] = 8 / (k[0, 0] * INV_Z[30])
    img2 = np.roll(rgb, -8, axis=1)
    support = np.ones((h, w), np.uint8)
    support[:, 44:50] = 0
    left = (*reduced_image(rgb, layers, k), anchor)
    right = (*reduced_image(img2, support, k), other)
    out = plane_samples(rgb, layers, depth, left, [right])
    expected = np.where(np.isfinite(depth[12:65, 64:80]), 0, 31)
    np.testing.assert_array_equal(out[12:65, 64:80, 3], expected)
    assert (out[(layers != 1) | np.isfinite(depth)] == 0).all()
    assert np.all(out[:, 52:58, 3] == 0)
    assert np.array_equal(out[20, 72, :3], rgb[20, 72])
    behind = anchor.copy()
    behind[2, 3] = 200
    assert not plane_samples(rgb, layers, depth, left, [(*right[:2], behind)]).any()
    assert not plane_samples(rgb, layers, depth, left, []).any()


def test_projection_changes_with_translation_but_preserves_old_support_and_sky():
    h, w = 12, 12
    k = np.array([[10.0, 0.0, 6.0], [0.0, 10.0, 6.0], [0.0, 0.0, 1.0]])
    fields = np.zeros((1, h, w, 4), np.uint8)
    fields[0, 6, 6] = [50, 120, 181, 64]
    fields[0, 6, 5] = [32, 99, 211, 64]
    fields[0, 6, 4] = [36, 64, 241, 64]
    pose = np.eye(4)
    pose[0, 3] = 1.0
    for rotate, expected in ((True, 6), (False, 4)):
        image = np.zeros((h, w, 3), np.uint8)
        source = np.zeros((h, w), np.uint8)
        source[6, 3] = 1
        source[6, 2] = 3
        donors = np.zeros_like(source)
        count = transport(
            image,
            source,
            donors,
            fields,
            np.eye(4)[None],
            k[None],
            np.array([0]),
            np.ones(1),
            k,
            pose,
            rotation_only=rotate,
        )
        assert count == (3 if rotate else 1)
        assert source[6, 2:4].tolist() == [3, 1] and not donors[6, 2:4].any()
        assert source[6, expected] == 8 and donors[6, expected] == 1
        np.testing.assert_array_equal(image[6, expected], [50, 120, 181])


def test_witnesses_must_be_distinct_and_face_the_same_way():
    positions = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.5, 1.0, 0.0], [3.0, 1.0, 0.0]]
    )
    axes = np.array([[0, 0, 1], [0, 0, 1], [0, 0, -1], [0, 0, 1], [0, 0, 1]])
    assert witnesses(positions, axes, ["a", "a", "a", "b", "a"], 0) == [4]
