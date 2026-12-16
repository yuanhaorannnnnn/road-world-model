"""Replay traveller and operator comparisons without a GIS environment."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from roadworld.district import track_sections as section
from tools.corridor import rail_checks as checks
from tools.corridor import track_sheets as sheets


def vertical(x, a=-2.0, b=2.0):
    return dict(xy=[[x, a], [x, b]])


def cut(*records, axes=False):
    values, count = checks.crossings(
        np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]]), records, axes=axes
    )
    return values[0], count[0]


def test_intersections_are_local_and_do_not_depend_on_digitisation():
    v, n = cut(
        vertical(-0.75, -270, 265),
        vertical(0.25, -2, 0),
        vertical(0.25, 0, 5),
        vertical(0.25, 5, 0),
        vertical(0.25, 0, 0),
        vertical(1.001),
        vertical(0.42, 2, 4),
    )
    np.testing.assert_array_equal(n, [1, 1])
    np.testing.assert_allclose(v, [0.75, 0.25])
    for records in ([], [vertical(400)], [vertical(0.2, 1, 1)]):
        v, n = cut(*records)
        assert not n.any() and np.isnan(v).all()
    v, n = cut(vertical(-1), vertical(1))
    assert v.tolist() == [1.0, 1.0] and n.tolist() == [1, 1]
    with pytest.raises(ValueError, match="operator"):
        cut(dict(xy=[[0.0, np.nan], [0.0, 0.0]]))


def test_centre_and_collinear_intersections_do_not_count_as_one_rail():
    centre = vertical(0)
    v, n = cut(centre)
    assert np.isnan(v).all() and n.tolist() == [2, 2]
    assert cut(centre, axes=True) == (0, 1)
    overlap = dict(xy=[[0, 0], [0.27, 0]])
    v, n = cut(overlap, vertical(-0.5))
    assert n.tolist() == [1, 2] and np.isnan(v[1]) and v[0] == 0.5
    for lines in ([overlap], [centre, vertical(0.4)]):
        v, n = cut(*lines, axes=True)
        assert n > 1 and np.isnan(v)


def band():
    xyz = np.array([[[x, t, 1.0] for x in (-0.565, -0.5, 0.5, 0.565)] for t in (0, 1)])
    tri = np.array([[0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3]])
    return xyz, tri


def test_inside_width_is_not_distance_between_head_centres():
    v, tri = band()
    raw = checks._head(SimpleNamespace(xyz=v.reshape(-1, 3)))
    cols = checks._strip(raw, tri)
    np.testing.assert_array_equal(cols[:, 5], [1, 1])
    np.testing.assert_array_equal(cols[:, 3:5], [[1, 0], [1, 0]])
    with pytest.raises(ValueError, match="Disconnected"):
        checks._strip(v, tri[::-1])
    with pytest.raises(ValueError, match="Reversed"):
        checks._strip(v[:, [1, 0, 2, 3]], tri)
    v[:, 2] = v[:, 1]
    with pytest.raises(ValueError, match="Collapsed"):
        checks._strip(v, tri)
    with pytest.raises(ValueError, match="primitive"):
        checks._head(SimpleNamespace(xyz=v.reshape(-1, 3)[1:]))
    v[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="Nonfinite"):
        checks._head(SimpleNamespace(xyz=v.reshape(-1, 3)))


def rows():
    table = np.zeros((5, len(section.COLUMNS)))
    table[:, 5] = 1.0
    table[:, 7:11] = [0.9, 0.1, 1, 1]
    # Same width with a displaced centre, two axes, sole axis outside
    # the two rail heads, no axis, and no crossing on one side.
    table[:, 14:] = [[1, -0.4], [2, np.nan], [1, 0.6], [0, np.nan], [1, 0.0]]
    table[1, 7:9] = [0.16, 0.5]
    table[4, 7] = np.nan
    table[4, 9] = 0
    return table


def test_switch_with_one_hit_each_side_is_not_a_confirmed_pair():
    features = [dict(source="a", length_m=4.0, missing=0)]
    report = checks._summary(rows(), features, "VBZ", True)
    assert (
        report["ambiguous"] == 2
        and report["unobserved"] == 2
        and report["matched"] == 1
    )
    assert report["one_each_side"] == 4 and report["one_each_unconfirmed"] == 3
    assert report["first_reading"]["max_abs_m"] == pytest.approx(0.34)
    r = report["reference"]
    assert r["inner_span"]["max_abs_m"] == 0
    assert r["lateral_midpoint"]["max_abs_m"] == 0.4
    assert r["opposite_span"]["mean_signed_m"] == pytest.approx(0.435)
    back = checks._summary(rows(), features, "SBB", False)
    assert back["no_reference"] == 5 and "reference" not in back


def test_readout_cannot_lose_sections_or_geometry_data():
    data = rows()
    group = checks._summary(
        data, [dict(source="a", length_m=4.0, missing=0)], "VBZ", True
    )
    summary = dict(
        schema=section.SCHEMA,
        rows=5,
        systems={"VBZ": group},
        columns=section.COLUMNS,
        half_cut_m=section.HALF_CUT,
        gauges=section.GAUGES,
        index=dict(bytes=42),
        table=dict(bytes=data.nbytes),
    )
    raw = data.astype(section.DTYPE).tobytes()
    np.testing.assert_array_equal(section.unpack(summary, raw), data)
    with pytest.raises(ValueError, match="Truncated"):
        section.unpack(summary, raw[:-1])
    for k in ("rows", "matched", "expected_m"):
        other = deepcopy(summary)
        other["systems"]["VBZ"][k] += 1
        with pytest.raises(ValueError):
            section.unpack(other, raw)


def test_orthoimage_missing_tiles_are_explicit_including_west_of_the_origin():
    p = np.array([[0.0, 0.0], [25.0, 20.0]])
    assert sheets.cells(p) == [(-1, -1), (-1, 0), (0, -1), (0, 0)]
    sources = {"a.tif": dict(sha256="1" * 64)}
    sample = dict(
        step_m=50,
        size_px=500,
        apron_m=19,
        missing=[[-1, -1], [0, -1], [0, 0]],
        inputs={"a.tif": "1" * 64},
        tiles=[dict(cell=[-1, 0], source="a.tif", key="air/e-1n0.jpg")],
    )
    sheets.check(sample, p, sources)
    with pytest.raises(ValueError, match="coverage"):
        sheets.check(dict(sample, missing=[]), p, sources)
    with pytest.raises(ValueError, match="source"):
        sheets.check(sample, p, {"a.tif": dict(sha256="e" * 64)})
    sample["tiles"][0]["key"] = "air/e0n0.jpg"
    with pytest.raises(ValueError, match="cell"):
        sheets.check(sample, p, sources)


def test_both_operator_layers_need_a_bound_source():
    source = {
        "line-a.meta.json": dict(sha256="12"),
        "tramrunning-b.meta.json": dict(sha256="34"),
    }
    index = dict(
        schema=section.INDEX,
        ledger=dict(schema="roadworld.rail-sections.v1"),
        digests={k: v["sha256"] for k, v in source.items()},
        operator_lines=[vertical(0.2)],
        operator_axes=[vertical(0)],
        network=None,
    )
    with pytest.raises(ValueError, match="Axis comparison"):
        checks._binding(index, source)
    source["tramtrack-a.meta.json"] = dict(sha256="56")
    index["digests"]["tramtrack-a.meta.json"] = "56"
    checks._binding(index, source)
    with pytest.raises(ValueError, match="source"):
        checks._binding(dict(index, operator_lines=[]), source)
