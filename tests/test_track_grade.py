"""Construction-only tests. No dependency on proprietary city inputs."""

from types import SimpleNamespace as Obj

import numpy as np
import pytest

g = pytest.importorskip("shapely", minversion="2.1")
from tools.corridor.track_grade import grade, RailGrade, Route
from tools.corridor.track_source import alignments, post_exclusion
from tools.corridor.tram_grid import station_heights, local_height
from tools.corridor.railway import bridge_dips, Sweep, in_blocks, REVEAL, HEAD
from tools.corridor.sidewalk import MeshHeights
from tools.corridor.elevation import Elevation


def record(key="v", operator="VBZ", kind=None, coordinate=0.0):
    return dict(
        id=key,
        properties=dict(art=32, name=operator, linienart_txt=kind),
        geometry=g.geometry.mapping(
            g.LineString([(0.0, coordinate), (10.0, coordinate)])
        ),
    )


def identity(x):
    return x


def test_operator_is_from_the_survey_not_the_nearby_parcel():
    v, s, hidden = list(
        alignments(
            [
                record(),
                record("s", "SBB", coordinate=7),
                record("h", "VBZ", "verdeckte_Linie", 14),
            ],
            identity,
        )
    )
    assert v.tram and not s.tram and hidden.hidden
    zone = post_exclusion([v, s, hidden])
    assert zone.contains(g.Point(1, 1.63)) and not zone.contains(g.Point(1, 1.8))
    assert zone.contains(g.Point(1, 8.8)) and not zone.contains(g.Point(1, 14))
    assert not list(alignments([dict(properties=dict(art=11))], identity))
    for bad in (record(operator="unknown"), record(kind="broken")):
        with pytest.raises(ValueError, match="classification"):
            list(alignments([bad], identity))
    with pytest.raises(ValueError, match="Invalid survey"):
        list(alignments([record(), record()], identity))


def zeros(points):
    return np.zeros(points.shape[:-1])


def test_portal_exclusion_does_not_remove_another_operators_bridge():
    tunnel = g.box(3.0, -2.0, 7.0, 2.0)
    align = list(
        alignments(
            [
                record(),
                record("covered", "SBB", "verdeckte_Linie", 1.0),
                record("s", "SBB", coordinate=0.5),
            ],
            identity,
        )
    )
    ext = dict(
        properties=dict(art_txt="Tunnel_Test"), geometry=g.geometry.mapping(tunnel)
    )
    street = Obj(
        alignments=align,
        local=identity,
        region=g.box(-2, -2, 12, 2),
        site=Obj(features=lambda _: [ext]),
        layers={"Ballast": g.Polygon()},
        height=Obj(land=zeros, finish=zeros),
        rail_height=zeros,
    )
    profile = RailGrade(street)
    assert [(r["source"], r["reason"], r["length_m"]) for r in profile.omitted] == [
        ("covered", "hidden", 10.0),
        ("s", "portal", 4.0),
    ]
    lines = [
        list(profile.outside_tunnels(a, street.region)) for a in (align[0], align[2])
    ]
    assert [[l.length for l in row] for row in lines] == [[10.0], [3.0, 3.0]]
    assert len(profile.routes) == 3 and profile.cuts().contains(g.Point(5, 0))
    xy = np.array([[5.0, 0.0], [5.0, 0.15], [5.0, 4.0]])
    np.testing.assert_array_equal(
        profile.lower(xy, np.array([0.1, 1.0, 0.2])), [0, 1.0, 0.2]
    )


def test_raised_surface_condition_and_grade_breaks_are_local():
    s = np.arange(81) * 0.5
    far = (s < 6) | (s > 32)
    u = (s > 15) & (s < 19)
    deck = (s > 21) & (s < 27)
    zero = np.zeros_like(u)
    z = grade(
        s,
        np.where(u, -6.0, np.where(deck, 3.0, 1.0)),
        deck,
        u,
        zero,
        ~far,
        np.full(len(s), 1.12),
    )
    np.testing.assert_allclose(z[far], 1.12 + REVEAL)
    assert z[u].min() > 1.2
    assert z[deck].max() > 2.0
    with pytest.raises(ValueError, match="reference"):
        grade(s, s * np.nan, zero, u, zero, ~far, z)
    q = np.array([0.0, 0.2, 0.85, 1.1, 1.2, 1.9])
    h = np.array(
        [[0.1, 0.1], [-1.0, 0.0], [0.3, 0.0], [18.0, 18.0], [0.0, 0.0], [0.0, 0.0]]
    )
    fixed = np.array([False, False, False, True, False, False])
    eased = bridge_dips(q, h, fixed)
    # Independent direct maximum envelope for the first continuous group.
    for i in range(3):
        want = (h[:3] - abs(q[:3, None] - q[i]) / 12).max(0)
        np.testing.assert_allclose(eased[i], want, atol=1e-15)
    np.testing.assert_array_equal(eased[3:], h[3:])
    with pytest.raises(ValueError):
        bridge_dips(q[::-1], h, fixed)


def test_refine_preserves_visible_rail_but_skips_raised_spans():
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    m = np.array([False, False, True])
    route = Route("axis", "VBZ", xy, np.array([0.0, 0.0, 4.0]), m, m, m, m)
    sweep = Sweep.create(route)
    assert sweep.half * 2 - HEAD == pytest.approx(1.0)
    skin = Obj(height=lambda q: np.sin(q[..., 0] * np.pi) ** 2 * 0.04)
    heights, n = sweep.refine(route, np.zeros((3, 4)), skin)
    assert n == 7 and len(heights) == 10 and route.grade_mask.sum() == 1
    s, top, *_ = sweep.profile(Obj(height=Obj(land=zeros)), heights, route)
    assert top[-1, 0] == 4
    assert top[4, 0] == pytest.approx(0.04 + REVEAL)
    assert np.all(np.diff(s) > 0)
    assert (top[:-1] >= heights[:-1, :2] + REVEAL).all()
    cuts = list(in_blocks(sweep.xy, 0.5))
    assert cuts[0][1] == 0 and cuts[-1][2] == 9
    assert all(first[2] == second[1] for first, second in zip(cuts, cuts[1:]))


def test_surface_intersections_exclude_paint_and_never_guess_missing_height():
    v = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 2.0], [1.0, 0.0, 1.0]], np.float32)
    f = np.array([[0, 1, 2]], np.int32)
    b = Obj(
        items={
            "Ballast": [(v, f, None, None)],
            "Paint": [(v + [0, 0, 5], f, None, None)],
        }
    )
    skin = MeshHeights.during_build([(g.box(0, 0, 1, 1), b)])
    b.items["Ballast"].append((v + [0, 0, 10], f, None, None))
    result = skin.height([[0.3, 0.4], [0.8, 0.8], [0.1, 1.1]])
    np.testing.assert_allclose(result, [1.4, np.nan, np.nan])


def test_height_blends_only_a_nearby_inferred_rim():
    z = Elevation.__new__(Elevation)
    z.start = np.zeros(2)
    z.step = 0.5
    z.dtm = np.zeros((41, 41), np.float32)
    z.pavement = np.full_like(z.dtm, np.nan)
    z.pavement[5:36, 5:36] = 0.2
    z.pavement[5, 12:15] = 3.2
    h = z.finish(np.array([[0, 0], [2.5, 2.5], [3.5, 3.5], [10, 10], [6, 2.5]]))
    np.testing.assert_allclose(h[[0, 1, 3, 4]], [0, 0, 0.2, 3.2])
    assert 0 < h[2] < 0.2


def test_heights_follow_the_uncut_wire_station():
    p = g.LineString([(0, 0), (0, 4), (3, 4)])
    xy = np.array([[0.0, 3.5], [0.0, 4.0], [3.0, 4.0]])
    z = station_heights(xy, p, 6.0, 7.0, 0.1)
    assert z[0] == pytest.approx(6.4) and z[-1] == 7.0
    assert local_height(0, 404.0) is None and local_height(None, 404.0) is None
    assert local_height(408, 404.0) == 4
    with pytest.raises(ValueError):
        local_height(np.inf, 404.0)
