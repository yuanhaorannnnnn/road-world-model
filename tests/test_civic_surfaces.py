"""Geometry checks on an artificial pavement and shore of known height."""

import json

import numpy as np
import pytest

shapely = pytest.importorskip("shapely", minversion="2")

from tools.corridor.basins import Basins
from tools.corridor.construction import Builder
from tools.corridor.joinery import Frame
from tools.corridor.quay_wall import fit
from tools.corridor.sidewalk import GroundSkin, seat_placement
from tools.corridor.streetside import roll_container, WHEELS
from tools.corridor.portico import steps


def _point_cloud():
    rng = np.random.default_rng(91432)
    base = np.column_stack(
        [rng.uniform(-0.94, 0.94, 64), rng.uniform(1.28, 1.955, 64), rng.normal(5.0, 0.009, 64)]
    )
    seat = np.column_stack(
        [rng.uniform(-0.89, 0.89, 84), rng.uniform(-0.26, 0.37, 84), rng.normal(5.44, 0.011, 84)]
    )
    return base, seat


def test_backless_crest_requires_a_distinct_level_above_the_path():
    base, seat = _point_cloud()
    at = np.zeros(2)
    u = np.array([1.0, 0.0])
    assert fit(at, u, base) is None and fit(at, u, seat) is None
    assert fit(at, u, np.vstack([base, seat + np.array([0.0, 0.0, 3.0])])) is None
    assert fit(at, u, np.vstack([base, np.tile([0.018, 0.02, 5.44], (35, 1))])) is None
    observed = fit(at, u, np.vstack([base, seat]))
    assert observed.top == pytest.approx(5.44, abs=0.01)
    assert observed.count == 84
    assert observed.land == pytest.approx(5.0, abs=0.01)
    assert abs(observed.xy[1]) < 0.135


def _area(tmp_path, key, geometries):
    b = Builder()
    for x, label, z in geometries:
        b.panel(label, [[(x, 0, z), (x + 2, 0, z), (x + 2, 2, z + 1), (x, 2, z + 1)]])
    p = b.materialize().write(tmp_path, key + "/1.glb", key)
    (tmp_path / (key + ".json")).write_text(json.dumps({"1": p}))


def test_fitting_uses_actual_surface_and_does_not_invent_land(tmp_path):
    _area(tmp_path, "ground", [(0, "Paving", 3.0), (0, "Paint", 4.2), (3, "Water", 1.0)])
    _area(tmp_path, "shore", [(3, "Stone", 3.25), (6, "Stone", 11.0)])
    skin = GroundSkin(tmp_path)
    pts = np.array([[1.0, 1.0], [4.0, 1.0], [6.5, 0.5], [4.0, -2.0]])
    np.testing.assert_allclose(skin.height(pts), [3.5, np.nan, np.nan, np.nan])
    assert np.isnan(skin.height([4.0, 1.0]))
    level, caps = skin.fittings(pts, 3.6)
    np.testing.assert_allclose(level, [3.5, 3.75, np.nan, np.nan])
    assert caps.tolist() == [False, True, False, False]
    # A Stone surface many metres above the initial level is no substitute.
    with pytest.raises(ValueError):
        skin.height([[float("nan"), 1.0]])
    (tmp_path / "ground/1.glb").write_bytes(b"not the same GLB")
    with pytest.raises(ValueError):
        GroundSkin(tmp_path).height(pts)


def test_fitting_adjustment_keeps_centre_and_rejects_invalid_positions():
    class LampWalk:
        def fittings(self, xy, fallback):
            z = np.where(np.abs(xy[..., 1]) < 0.138, 5.0, np.nan)
            return z, np.zeros_like(z, dtype=bool)

    xy = np.array([234.0, 0.0])
    task = (None, dict(category="seats"), xy, np.array([1.0, 0.0]), WHEELS + xy, "ohne Rückenlehne", {})
    entries = [task]
    levels = np.full(4, np.nan)
    caps = np.zeros(4, dtype=bool)
    seat_placement(LampWalk(), entries, [4.0], levels, caps, lambda p: False)
    assert np.isnan(levels).all()
    seat_placement(LampWalk(), entries, [4.0], levels, caps, lambda p: True)
    np.testing.assert_allclose(levels, 5.0)
    np.testing.assert_allclose(entries[0][4].mean(0), xy)
    assert entries[0][1]["seat_base_fraction"] < 1.0


def test_container_treads_and_grounded_stair():
    b = Builder()
    t = Frame(b, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    h = np.array([-0.012, 0.003, 0.006, -0.044])
    roll_container(t, h)
    xyz = np.vstack([r[0] for r in b.items["Rubber"]])
    for p, z in zip(WHEELS, h):
        take = xyz[np.linalg.norm(xyz[:, :2] - p, axis=1) < 0.117]
        assert take[:, 2].min() == pytest.approx(z, abs=1.0e-6)
    with pytest.raises(ValueError):
        roll_container(t, [1.0, 2.0, 3.0])
    steps(t, 0.0, 1.0, 2.0, 3.0, 4, 0.89, 0.145, "ebe2cc")
    body = np.vstack([r[0] for r in b.items["Stone"]])
    assert body[:, 2].min() <= 0
    assert body[:, 2].max() == pytest.approx(0.89)
    with pytest.raises(ValueError):
        steps(t, 0.0, 1.0, 2.0, 3.0, 4, 0.18, 0.145, "ebe2cc")


def test_water_features_fail_closed_when_the_footprint_changes():
    origin = np.array([2683500.0, 1246000.0, 400.0])
    assert Basins(shapely.Point(0.0, 0.0).buffer(1.0), origin).basins == {}
    with pytest.raises(ValueError, match="Recheck documented basin"):
        Basins(shapely.Point(-9.51, 980.676).buffer(1.0), origin)
    # A complete round rim produces rings, central stem and horizontal water.
    basin = shapely.Point(-774.5, -264.01).buffer(4.215, quad_segs=72)
    p = Basins(basin, origin)
    assert p.contains(533, [-774.4, -264.1])
    assert not p.contains(150, [-774.4, -264.1])
    b = Builder()
    p.draw(b, shapely.box(-800, -300, -700, -200))
    assert b.materialize().faces > 1000
    # First water group is the pool. The jets are separate.
    plane = b.items["Water"][0][0]
    assert np.ptp(plane[:, 2]) < 1.0e-6
    other = Builder()
    p.draw(other, shapely.box(-700, -300, -600, -200))
    assert not other.items
