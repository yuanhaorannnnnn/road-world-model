"""A nice illustration alone does not establish the wall identity."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from roadworld.district.drawings import pixels_in_box, validate
from tools.corridor.opening_plan import Drawings, Opening, Study, geometry, registration
from tools.corridor.frontage import sampling_grid
from tools.corridor.visit_views import photo_obstructions


def _review():
    grid = sampling_grid([10.0, 12.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 32, 24, 0.125, [-2.3, 1.65])
    rgb = np.full((24, 32, 3), 115, dtype=np.uint8)
    mask = np.ones((24, 32), bool)
    mask[6:8, 10:12] = False
    patch, digest = registration(grid, rgb, mask)
    row = dict(
        grid=grid,
        pixel_sha256=patch,
        grade_in_grid_m=0.5,
        profile="drawing",
        details=dict(
            wall=2,
            plan="roadworld.reveals.v1",
            grid_sha256=digest,
            gross_m2=12.0,
            down_m=2.5,
            solid_m2=11.0,
            cuts=[[1.5, 1.0, 1.0, 1.0, "pair", 60, 64]],
        ),
    )
    return row, mask, rgb


def test_same_grid_and_mask_count_only_known_pixel_centres():
    row, mask, rgb = _review()
    assert validate(row, mask) == 1
    assert pixels_in_box(1.5, 1.0, 1.0, 1.0, 0.125) == (8, 4, 16, 12)
    assert pixels_in_box(1.0, 1.0, 1.0, 1.0, 1.0) == (0, 0, 1, 1)
    rgb[~mask] = 255
    assert registration(row["grid"], rgb, mask)[0] == row["pixel_sha256"]
    rgb[1, 0] = 0
    assert registration(row["grid"], rgb, mask)[0] != row["pixel_sha256"]


@pytest.mark.parametrize(
    "fault", ["shift", "overlap", "coverage", "sum", "where", "size", "kind", "edge", "mask"]
)
def test_reject_stale_layout_or_false_scope(fault):
    row, mask, _ = _review()
    info = row["details"]
    box = info["cuts"][0]
    if fault == "shift":
        row["grid"]["corner_m"][1] += 1.0
    elif fault == "overlap":
        info["cuts"].append(list(box))
    elif fault == "coverage":
        box[5] = 63
    elif fault == "mask":
        mask[4, 9] = False
    elif fault == "where":
        row["profile"] = "opera"
    elif fault == "sum":
        info["solid_m2"] += 0.1
    elif fault == "kind":
        box[4] = "unspecified"
    elif fault == "size":
        box[3] = float("nan")
    elif fault == "edge":
        box[0] = 0.1
    with pytest.raises(ValueError):
        validate(row, mask)


def test_registration_ledger_is_consistent_and_indexed_by_solid_not_address():
    path = Path(__file__).resolve().parents[1] / "examples/zurich"
    d = Drawings(path)
    for key, note in d.planes.items():
        assert key == (note.gid, note.wall)
    assert len(d.inventory) > 1
    assert sum(len(q.openings) for q in d.planes.values()) > 0
    plan = next(iter(d.planes.values()))
    op = Opening(2.0, 2.0, 1.4, 1.7, "sash")
    with pytest.raises(ValueError, match="Overlapping"):
        replace(plan, openings=(op, replace(op, x=3.31)))


def test_perforation_stays_inside_measured_face_including_its_existing_holes():
    sh = pytest.importorskip("shapely")
    face = sh.box(0, 0, 8.0, 6.0).difference(sh.box(1.0, 1.0, 4.0, 5.0))
    op = Opening(5.4, 2.3, 1.88, 2.6, "display")
    demo = Study("wall", 42, 0, "name", "f" * 64, "brick", "c6bbbb", "938774", "425558", 5.9, (op,))
    out = geometry(demo, face)
    assert out.area == pytest.approx(face.area - 1.88 * 2.6)
    assert not out.contains(sh.Point(5.4, 2.3))
    with pytest.raises(ValueError, match="Cut crosses"):
        geometry(replace(demo, openings=(replace(op, x=4.68),)), face)


def test_each_full_glass_diamond_is_a_shared_crest_of_four_faces():
    pytest.importorskip("shapely")
    pytest.importorskip("cv2")
    from tools.corridor.campus import prism_grid

    v, f = prism_grid(12.0, 4, [0.0, 3.0, 6.0, 9.0], rise=0.3)
    assert len(f) == 48
    tri = v[f]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert np.all(normals[:, 1] < 0.0)
    assert -normals[:, 1].sum() * 0.5 == pytest.approx(12.0 * 9.0)
    p = v[(v[:, 0] == 3.0) & (v[:, 2] == 3.0)][0]
    assert p[1] == pytest.approx(-0.387)
    assert np.sum((tri == p).all(axis=2)) == 4
    assert np.ptp(tri[:, :, 1], axis=1).max() == pytest.approx(0.3)


def test_obstructions_choose_leaf_tiles_only():
    catalogue = dict(
        roots=["parent"],
        nodes={
            "parent": dict(box=[[0, 0], [100, 100]], levels=[dict(level=10)], children=["a", "b"]),
            "a": dict(
                box=[[0, 0], [10, 10]], levels=[dict(level=11), dict(level=14, key="fine")], children=[]
            ),
            "b": dict(box=[[10, 10], [20, 20]], levels=[dict(level=11, key="other")], children=[]),
        },
    )
    assert [q["key"] for q in photo_obstructions(catalogue)] == ["fine", "other"]


def test_upper_wall_may_begin_above_ground_with_explicit_offset():
    from tools.corridor.visit_views import _frame

    row, mask, _ = _review()
    row.update(grade_in_grid_m=-1.5, width_m=3.76)
    row["details"].update(down_m=4.5, ground_below_image_m=1.5)
    assert validate(row, mask) == 1
    assert _frame(row)[0][2] == pytest.approx(0.0)
    del row["details"]["ground_below_image_m"]
    with pytest.raises(ValueError, match="stale opening"):
        validate(row, mask)


@pytest.mark.parametrize("fault", ["hidden", "bad_depth", "loose", "mislabeled", "repeated"])
def test_measured_bay_attaches_only_to_a_complete_oriel(fault):
    row, mask, _ = _review()
    row["details"]["cuts"][0][4] = "oriel"
    volume = dict(part="survey_2", cuts=[0], extent_m=[0.5, 0.125, 2.5, 2.56], projection_m=0.971)
    row["details"]["measured_bays"] = [volume]
    assert validate(row, mask) == 1
    if fault == "hidden":
        volume["extent_m"][2] = 1.9999
    elif fault == "bad_depth":
        volume["projection_m"] = -0.97
    elif fault == "loose":
        volume["cuts"] = [1]
    elif fault == "mislabeled":
        row["details"]["cuts"][0][4] = "slot"
    else:
        volume["cuts"] = [0, 0]
    with pytest.raises(ValueError):
        validate(row, mask)


def test_bind_only_secondary_parts_of_right_building_in_correct_frame():
    pytest.importorskip("shapely", minversion="2")
    from tools.corridor.oriels import Attachments, projected
    from tools.corridor.joinery import Frame
    from itertools import product
    from types import SimpleNamespace

    frame = Frame.bearing(None, [687.0, -493.0, 29.43], -57.0)
    xyz = frame.at(*np.array(list(product([1.05, 4.95], [-0.986, 0.0], [-2.0, -7.21]))).T)
    part = SimpleNamespace(key="house_1", category="EO03", walls=[[xyz]], egid=240)
    study = SimpleNamespace(egid=240, openings=[Opening(2.9, 3.93, 3.314, 2.3, "oriel")])
    result = Attachments([part]).resolve(study, frame)
    assert result[0].depth == pytest.approx(0.986)
    part.egid = 245
    assert not Attachments([part]).resolve(study, frame)
    assert projected(frame, "ramp", xyz[:-1]) is None
    assert projected(frame, "free", xyz - 0.75 * frame.v) is None
    assert projected(frame, "below", xyz + frame.v) is None
