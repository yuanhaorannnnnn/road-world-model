"""Metric oracles with no city imagery, GIS files, or held surfaces."""

import numpy as np
import pytest

pytest.importorskip("shapely", minversion="2.1")
import shapely

from tools.corridor.apertures import Bay
from tools.corridor.construction import Builder
from tools.corridor.wall_skin import cut, surface_quality, finish, returns


def wall(reverse=False):
    offset = np.array([6.0, 13.0, 407.0])
    basis = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    outline = shapely.box(-5.0, -2.0, 5.0, 2.0).difference(shapely.box(-2.0, -0.2, -1.0, 0.7))
    uv = np.array([[-5.0, -2.0], [5.0, -2.0], [-5.0, 2.0]])
    xyz = offset + uv @ basis
    axes = basis.copy()
    if reverse:
        axes[0] *= -1
    raw = np.ones((40, 100, 3), dtype=np.uint8) * 120
    observed = np.ones((40, 100), dtype=bool)
    photo = raw, uv, observed, offset - [5.0 * axes[0, 0], 0.0, 2.0], axes, 0.1
    return (offset, basis, np.cross(*basis), outline, xyz), photo


def bay(x, z=2.0, w=1.2):
    return Bay(x, z, w, 1.3, 0.96, 2, 2)


@pytest.mark.parametrize("reverse", [True, False])
def test_exact_perimeter_and_municipal_holes(reverse):
    geom, photo = wall(reverse)
    old = 6.5 if reverse else 3.5
    clean = 2.0 if reverse else 8.0
    result = cut(geom, photo, [bay(old), bay(clean), bay(9.59)])
    assert result.recessed.tolist() == [False, True, False]
    assert result.solid_area == pytest.approx(40.0 - 0.9 - 1.2 * 1.3)
    uv = result.uv.copy()
    uv[:, 1] = 1.0 - uv[:, 1]
    assert np.allclose(photo[3] + (uv * [10.0, 4.0]) @ photo[4], result.vertices)
    t = result.vertices.reshape(-1, 3, 3)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    assert (n @ np.cross(*photo[4]) > 0).all()


def test_overlaps_and_warped_planes_do_not_swallow_external_panes():
    g, p = wall()
    assert cut(g, p, [bay(6.11), bay(7.28), bay(1.0)]).recessed.tolist() == [False, False, True]
    g[-1][0, 1] += 0.1
    result = cut(g, p, [bay(1.0)])
    assert result.vertices is g[-1] and not result.recessed.any()


def test_missing_pixels_and_crossing_foreground_are_not_smeared():
    _, p = wall()
    pixels, mask = p[0], p[2]
    z = np.zeros(mask.shape, dtype=np.float32)
    z[:, :21] = 1.61
    z[:, 30:48] = np.linspace(-0.61, 0.69, 18)
    mask[:, 70:] = False
    immutable = [a.copy() for a in (pixels, mask, z)]
    w = surface_quality(z, mask, 0.1)
    assert np.all(w[:, 70:] == 0.0) and w[10, 7] < w[10, 41] < w[10, 60]
    result, n = finish(pixels, mask, z, 0.1, "b7ae98")
    assert n > 0 and np.array_equal(result[5, -1], [183, 174, 152])
    assert all(np.array_equal(a, b) for a, b in zip(immutable, (pixels, mask, z)))
    none = z * np.nan
    alt, count = finish(pixels, mask, none, 0.1, "b7ae98")
    assert count == 0 and np.all(alt == [183, 174, 152])


def test_jamb_normals_face_the_recess_and_only_cut_panes_have_returns():
    g, p = wall()
    b = Builder()
    centers = g[0][None, :] + np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    dims = np.array([[1.0], [1.0]])
    returns(b, centers, p[4], dims, dims, np.array([[0.2], [0.0]]), np.ones((2, 3)))
    assert len(b.items["Wall"]) == 4
    for xyz, tri, _, normal in b.items["Wall"]:
        assert len(tri) == 2
        assert xyz[:, 1].min() == pytest.approx(13.0) and xyz[:, 1].max() == pytest.approx(13.2)
        assert np.all(np.sum((centers[0] - xyz) * normal, axis=1) > 0)


@pytest.mark.parametrize("reverse", [True, False])
def test_continuation_reuses_paint_and_retains_the_same_cuts(reverse):
    from types import SimpleNamespace
    from tools.corridor.wall_skin import continue_finish

    geom, photo = wall(reverse)
    candidates = [bay(6.5 if reverse else 3.5), bay(2.0 if reverse else 8.0)]
    sheet = cut(geom, photo, candidates)
    assert sheet.recessed.tolist() == [False, True]
    b = Builder()
    paint = SimpleNamespace(finish="flat", paint="ebd5d2", trim="a09795")
    assert continue_finish(b, paint, geom, photo, None, sheet, candidates)
    assert not b.items["Stone"]  # unsupported upper storey
    assert not b.items["Glass"]  # no new panes
    xyz, tri, _, n = b.items["Wall"][0]
    assert (n @ np.cross(*photo[4]) > 0.99).all()
    p, q, r = xyz[tri].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(q - p, r - p), axis=1).sum() * 0.5
    assert area == pytest.approx(sheet.solid_area, abs=0.0002)
    # A storey that does meet the ground can share a plinth.
    assert continue_finish(b, paint, geom, photo, 0.0, None, ())
    assert len(b.items["Stone"]) == 1
    assert not continue_finish(b, None, geom, photo, None, None, ())
    geom[-1][0, 1] += 0.004
    assert not continue_finish(b, paint, geom, photo, 0.0, None, ())
