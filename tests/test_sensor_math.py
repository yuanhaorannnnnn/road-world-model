"""Fixed arithmetic order for recorded sensor data, independently of BLAS."""

import math

import numpy as np

from roadworld.composite import _transform
from roadworld.runtime import pose_matrix


def test_three_term_transforms_match_separately_rounded_products():
    rng = np.random.default_rng(11)
    for dtype in (np.float32, np.float64):
        rows = rng.standard_normal((721, 3, 3)).astype(dtype)
        rotation = rng.standard_normal((3, 3)).astype(dtype)
        expected = sum(rows[..., n, None] * rotation[n] for n in range(3))
        for data, matrix in ((rows, rotation), (rows[:, ::-1, ::-1], rotation[::-1, ::-1])):
            result = _transform(data, matrix)
            check = sum(data[..., n, None] * matrix[n] for n in range(3))
            assert np.array_equal(result, check)
        assert np.array_equal(_transform(rows.reshape(-1, 3), rotation).reshape(rows.shape), expected)
        assert _transform(rows[0, 0], rotation[:, 1]) == expected[0, 0, 1]


def test_orientation_normalization_uses_four_fixed_terms():
    rng = np.random.default_rng(17)
    for q in rng.uniform(-1, 1, (50, 4)):
        a, b, c, d = map(float, q)
        norm = math.sqrt(a * a + b * b + c * c + d * d)
        x, y, z, w = a / norm, b / norm, c / norm, d / norm
        pose = pose_matrix([1, 2, 3], q)
        np.testing.assert_array_equal(
            pose[:3, 0], [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)]
        )
