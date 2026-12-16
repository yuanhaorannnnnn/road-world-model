"""Synthetic shape and order checks. No Zurich installation needed."""

import numpy as np
import pytest

pytest.importorskip("shapely", minversion="2.1")

from tools.corridor.clinker import facing
from tools.corridor.silk_mill import _studio, X0, X1, Y0, Y1, TOP, LINTEL
from tools.corridor.mill_roof import trays
from tools.corridor.construction import Builder
from tools.corridor.joinery import Frame


def _check(builder):
    for label, group in builder.items.items():
        for v, tri, _, n in group:
            assert np.isfinite(v).all() and np.isfinite(n).all()
            a, b, c = v[tri].transpose(1, 0, 2)
            assert (np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-7).all(), label


def test_relief_has_two_real_depths_and_openings_without_backing_in_front():
    b = Builder()
    f = Frame.bearing(b, [0, 0, 0], 30.0)
    record = facing(f, 9.4, 5.7, [(3.2, 2.77, 2.21, 1.35)])
    _check(b)
    assert record["outside_m2"] == pytest.approx(9.4 * 5.7 - 2.21 * 1.35)
    assert 0 < record["proud"] < record["clinker_units"]
    assert record["lights"] == 1 and not record["assumed_inscription"]
    lows = f.local(b.items["Tile"][1][0])
    high = f.local(b.items["Tile"][2][0])
    assert lows[:, 1].min() - high[:, 1].min() == pytest.approx(0.02, abs=1e-6)
    brick = np.concatenate([lows, high])
    assert not ((abs(brick[:, 0] - 3.2) < 1.09) & (abs(brick[:, 2] - 2.77) < 0.67)).any()
    glass = f.local(b.items["Glass"][0][0])
    assert glass[:, 1].min() > 0.2
    for overlaps in ([(0.1, 2, 1.5, 1.2)], [(2, 2, 2, 1.4), (2.4, 2, 2, 1.4)]):
        with pytest.raises(ValueError):
            facing(f, 8, 4, overlaps)


def test_studio_roof_follows_current_edge_with_a_clear_service_aisle():
    b = Builder()
    t = Frame.bearing(b, [0, 0, 0], 0)
    notes = _studio(t)
    assert [row["details"]["lights"] for row in notes] == [0, 8, 8, 2]
    assert [row["details"]["assumed_inscription"] for row in notes] == [True, False, False, False]
    assert [row["width_m"] for row in notes] == pytest.approx([X1 - X0, Y1 - Y0, Y1 - Y0, X1 - X0])
    shell = np.concatenate([q[0] for batch in b.items.values() for q in batch])
    assert shell[:, 2].min() < LINTEL
    assert shell[:, 2].max() == pytest.approx(TOP + 0.089 + 0.019 / 2)
    assert shell[:, 0].min() > X0 - 0.16 and shell[:, 0].max() < X1 + 0.16
    _check(b)
    capture = Builder()
    modules = trays(Frame.bearing(capture, [0, 0, 0], 0), 7.646, TOP - 0.2065)
    assert modules == 584
    _check(capture)
    roof = np.concatenate([q[0] for q in capture.items["Glass"]])
    assert not ((roof[:, 0] < X0) | (roof[:, 1] < 0) | (roof[:, 1] > Y1)).any()
    assert np.count_nonzero(roof[:, 2] > TOP) > 0
