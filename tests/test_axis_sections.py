"""An endpoint can have a deck, an aerial return and no physical contact."""

import json

import numpy as np
import pytest
from roadworld.district.axis import counts, unpack
from tools.corridor.axis_sections import write, attach, audit
from tools.corridor.diagnostics import intersection_stats
from tools.corridor.mesh import Mesh


def example(tmp_path):
    nan = np.nan
    vals = np.array(
        [
            [0, 0, 0, 0.0, nan, nan, 11, 1.0],
            [0.5, 0.5, 0, nan, 2.0, 3.0, 3.0, nan],
            [0.6, 0.5, 0.1, nan, nan, nan, nan, nan],
        ],
        dtype="<f8",
    )
    rows = [dict(name="Ramp", begin=0, count=3, length=0.6, **counts(vals))]
    header = write(vals, rows, tmp_path)
    return header, rows, vals


def test_supplement_is_neither_a_contact_nor_two_deliveries(tmp_path):
    h, rows, a = example(tmp_path)
    got = unpack(h, rows, (tmp_path / h["key"]).read_bytes())
    assert np.array_equal(got, a, equal_nan=True)
    assert counts(a) == dict(mesh_hits=1, supplement_hits=1, photographic_hits=2, support_hits=1)
    # A second visible surface over the base ground cannot increase coverage.
    a[0, 4] = 0.2
    assert counts(a)["supplement_hits"] == 1
    with pytest.raises(ValueError):
        attach(tmp_path, tmp_path, dict(proof=dict(branches=rows)))


@pytest.mark.parametrize(
    "fault", ["order", "count", "contact", "position", "interval", "infinite", "short", "fill"]
)
def test_mismatched_sections(tmp_path, fault):
    h, r, a = example(tmp_path)
    if fault == "order":
        r[0]["begin"] = 1
    if fault == "count":
        r[0]["count"] = 2
    if fault == "contact":
        r[0]["support_hits"] = True
    if fault == "position":
        a[-1, 1] = 0.9
    if fault == "interval":
        a[-1, 0] = 0.79
    if fault == "infinite":
        a[-1, 5] = np.inf
    if fault == "fill":
        a[-1, 7] = 0.0
    raw = a.tobytes()
    with pytest.raises(ValueError):
        unpack(h, r, raw[:-2] if fault == "short" else raw)


def test_visual_delta_without_a_contact_has_no_range():
    with np.errstate(all="raise"):
        values = intersection_stats(
            np.array([0.0, 0.5, 1.0]), np.array([11.0, 13.0, np.nan]), np.array([np.nan, np.nan, 0.5])
        )
    assert values == dict(samples=2, paired_samples=0, height_m_range=None, spans_m=[[0.0, 0.5]])
    json.dumps(values, allow_nan=False)
    values = intersection_stats(np.array([0.0, 0.5]), np.array([11.0, 13.0]), np.array([np.nan, 12.0]))
    assert values["paired_samples"] == 1 and values["height_m_range"] == [1.0, 1.0]


def test_resample_both_physical_grid_and_actual_glbs(tmp_path):
    def tile(kind, name, level, x):
        m = Mesh()
        m.primitive(
            [[x - 0.13, -0.05, level], [x + 0.13, -0.05, level], [x, 0.07, level]],
            [[0, 1, 2]],
            m.material(kind),
        )
        return m.write(tmp_path, "road/" + name + ".glb", "street")

    def read(row):
        return (tmp_path / row["key"]).read_bytes()

    layers = dict(
        ground=[tile("Stone", "zero", 0.0, 0.0)],
        fringe=[tile("Asphalt", "edge", 2.0, 0.5)],
        buildings=[tile("Asphalt", "deck", 3.0, 0.5), tile("Stone", "roof", 8.0, 0.5)],
    )
    h, rows, a = example(tmp_path)
    doc = dict(layers=layers, proof=dict(branches=rows, axis_sections=h))
    contact = tmp_path / "grid.npz"
    np.savez(
        contact,
        x_m=[-0.1, 0.1],
        y_m=[-0.1, 0.1],
        vertex_z_m=np.ones((2, 2)),
        valid_cells=np.ones((1, 1), bool),
    )
    got = audit(doc, read, contact)
    assert got["supplemental_xy"] == 1 and not got["aerial_resampled"]
    save = read(h)
    a[1, 5] = 2.0
    (tmp_path / h["key"]).write_bytes(a.tobytes())
    with pytest.raises(ValueError, match="Rendered layer"):
        audit(doc, read, contact)
    (tmp_path / h["key"]).write_bytes(save)
    np.savez(
        contact,
        x_m=[-0.1, 0.1],
        y_m=[-0.1, 0.1],
        vertex_z_m=np.zeros((2, 2)),
        valid_cells=np.ones((1, 1), bool),
    )
    with pytest.raises(ValueError, match="Contact"):
        audit(doc, read, contact)
