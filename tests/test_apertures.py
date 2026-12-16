"""Synthetic observations with known aperture positions and missing pixels."""

import numpy as np
import pytest

from tools.corridor.apertures import visible


def windows(step):
    x = np.arange(step / 2, 13.6, step)
    z = np.arange(step / 2, 12.5, step)[::-1]
    wall = np.full((len(z), len(x), 3), (216, 200, 183), np.uint8)
    reference = []
    for x0 in [2.6, 5.2, 8.4, 11.7]:
        for z0 in [2.2, 5.6, 8.85]:
            wall[np.ix_(abs(z - z0) < 0.88, abs(x - x0) < 0.595)] = [50, 61, 82]
            reference.append([x0, z0])
    wall[:, x > 7] //= 2
    ok = np.ones(wall.shape[:2], bool)
    return wall, ok, np.asarray(reference)


@pytest.mark.parametrize("step", [0.075, 0.11])
def test_repeated_bays_in_sun_and_shadow(step):
    pixels, ok, centres = windows(step)
    bays = visible(pixels, ok, ok, step, 0.0)
    assert len(bays) == len(centres)
    found = np.asarray([(q.x, q.z) for q in bays])
    d = np.linalg.norm(found[:, None, :] - centres, axis=2)
    assert np.max(d.min(axis=0)) < 1.55 * step
    # No row is fabricated behind an occlusion or below the ground.
    mask = ok.copy()
    mask[:, : round(4.1 / step)] = False
    part = visible(pixels, ok, mask, step, 4.1)
    assert len(part) == 6 and all(q.x > 5 and q.z > 5 for q in part)
    assert part == visible(pixels, mask, ok, step, 4.1)
    # A cut through the second column must not be completed by symmetry.
    mask[:, : round(5.2 / step)] = False
    edge = visible(pixels, ok, mask, step, 4.1)
    assert len(edge) == 4 and all(q.x > 8 for q in edge)


def test_axial_bands_and_unobserved_surfaces_are_not_repeated_openings():
    image, ok, _ = windows(0.11)
    assert not visible(image, ~ok, ok, 0.11, 0.0)
    assert not visible(image, ok, ok, 0.11, np.nan)
    image[:] = 138
    image[:, ::6] = 12
    assert not visible(image, ok, ok, 0.11, 0.0)
    with pytest.raises(ValueError):
        visible(image, ok, ok, 0.0, 0.0)
    with pytest.raises(ValueError):
        visible(image, ok, ok[:-1], 0.11, 0.0)
