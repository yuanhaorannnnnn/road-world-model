"""Contact on the visible surface is checked independently of the driving road."""

from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools.corridor.cycle_checks import _rows, counts, _match, _ground
from tools.build_district import Plan, SCHEMA


def receipt():
    bike = dict(
        model="step",
        side=1,
        basis=np.eye(3).tolist(),
        pose_m=[0, 0.22, 1.0],
        wheels_m=[[-0.528, 0.22, 1.0], [0.528, 0.22, 1.0]],
        kickstand_m=[-0.22, 0.069, 1.0],
    )
    slot = dict(
        n=0,
        xy=[0, 0],
        direction=[1, 0],
        hardware="millennium",
        route_margin_m=6.0,
        illustrative=[bike],
        post_feet_m=[[-0.052, 0, 1], [0.052, 0, 1]],
    )
    return dict(
        sites=[
            dict(
                id=38,
                location_m=[10, 30],
                capacity=2,
                site="walk",
                lines=[dict(points=[[0, -0.5], [0, 0.5]], count=1)],
                slots=[slot],
            )
        ]
    )


def test_pins_derive_from_unmoved_bay_and_rigid_bike():
    r = receipt()
    wheels, reference, collar, toe = _rows(r, [10.0, 30.0, 90.0])
    assert len(toe) == 1 and len(reference) == 2
    assert np.allclose(collar - reference, [-0.024, 0, -0.011])
    assert np.allclose(wheels[:, 0], [-0.528, 0.528])
    assert counts(r["sites"])["illustrative"] == 1


@pytest.mark.parametrize(
    "field", ["wheel", "basis", "missing", "anchor", "duplicate", "capacity", "hardware"]
)
def test_mismatched_ground_reference_is_refused(field):
    r = receipt()
    site = r["sites"][0]
    slot = site["slots"][0]
    bike = slot["illustrative"][0]
    if field == "wheel":
        bike["wheels_m"][0][2] += 0.25
    if field == "basis":
        bike["basis"][1][1] = -1.0
    if field == "missing":
        bike["excluded"] = "no support"
    if field == "anchor":
        site["location_m"][0] += 1.0
    if field == "duplicate":
        slot["illustrative"].append(bike)
    if field == "capacity":
        site["capacity"] = 1
    if field == "hardware":
        slot["hardware"] = "classic"
    with pytest.raises(ValueError):
        _rows(r, [10.0, 30.0, 90.0])


def test_assembly_cannot_match_another_material_or_a_floating_wheel(monkeypatch):
    import tools.corridor.cycle_checks as check

    pts = np.array([[1000.1, 300.0, 6.9]])
    row = {"bounds": [[998.0, 290.0, 4.0], [1010.0, 305.0, 9.0]]}
    doc = dict(layers=dict(details=[row], ground=[row]))
    part = SimpleNamespace(xyz=pts.astype(np.float32), label="Rubber")
    monkeypatch.setattr(check, "primitives", lambda b: [part])
    assert np.allclose(_match(pts, np.array(["Rubber"]), doc, lambda *_: None), pts)
    with pytest.raises(ValueError, match="missing"):
        _match(pts, np.array(["Metal"]), doc, lambda *_: None)
    part.xyz[0, 2] += 0.01
    with pytest.raises(ValueError, match="missing"):
        _match(pts, np.array(["Rubber"]), doc, lambda *_: None)
    part.label = "Sidewalk"
    part.xyz = np.array([[999, 299, 6], [1003, 299, 6], [1000, 303, 6]], np.float32)
    part.indices = np.array([[0, 1, 2]])
    assert _ground(pts, doc, lambda *_: None)[0] == 6
    part.label = "Paint"
    assert np.isnan(_ground(pts, doc, lambda *_: None)[0])


def test_plan_with_and_without_baked_designs(tmp_path):
    file = tmp_path / "recipe.json"
    models = tmp_path / "bikes.npz"
    models.write_bytes(b"bikes")
    doc = dict(id="quay", schema=SCHEMA, adapter="zurich-lake", title="Street", credit="city", inputs={})

    def plan():
        file.write_text(json.dumps(doc))
        return Plan(file)

    assert plan().cycles(geometry=tmp_path) is None
    doc["inputs"]["cycle_models"] = models.name
    with pytest.raises(ValueError, match="Expected both"):
        plan().cycles()
    doc["cycle_models_sha256"] = sha256(b"bikes").hexdigest()
    with pytest.raises(ValueError, match="disagree"):
        plan().cycles(geometry=tmp_path)
    ledger = tmp_path / "cycle-parking.json"
    ledger.write_text(json.dumps(dict(templates_sha256=doc["cycle_models_sha256"])))
    assert plan().cycles(geometry=tmp_path) == models
    models.write_bytes(b"other")
    with pytest.raises(ValueError, match="Changed parking"):
        plan().cycles()
    doc["cycle_models_sha256"] = sha256(b"other").hexdigest()
    with pytest.raises(ValueError, match="Different templates"):
        plan().cycles(geometry=tmp_path)


def test_unmodified_wheelbase_and_local_terrain():
    pytest.importorskip("shapely")
    from tools.corridor.cycle_hardware import on_grade

    def slope(p):
        return p[..., 0] * 0.092 + p[..., 1] * 0.017

    u = np.array([0.8, 0.6])
    t, reason = on_grade(slope, np.array([-15.0, 12.0]), u, 0.08)
    assert not reason
    centre, rot = t
    assert np.linalg.det(rot) == pytest.approx(1)
    wheels = centre + np.outer([-0.528, 0.528], rot[0])
    assert np.linalg.norm(wheels[1] - wheels[0]) == pytest.approx(1.056)
    assert np.allclose(wheels[:, 2], slope(wheels[:, :2]), atol=1e-6)
    for fn in (
        lambda p: np.full(p.shape[:-1], np.nan),
        lambda p: p[..., 0] * 0.8,
        lambda p: 0.06 * (p[..., 0] > 0.47),
    ):
        pose, problem = on_grade(fn, np.zeros(2), u, 0.08)
        assert pose is None and problem


def test_survey_point_id_and_capacity(tmp_path):
    pytest.importorskip("shapely")
    from tools.corridor.cycle_parking import _records

    header = (
        "parking_id,east_m,north_m,first_e_m,first_n_m,last_e_m,last_n_m,stands,reference,site,skew_deg\n"
    )
    row = "234,20,41,1,2,2,2,2,both,walk,0\n"
    path = tmp_path / "layout.csv"
    prop = dict(id=234, art="Velo", anzahl_pp=4)
    geo = dict(type="Point", coordinates=[20.0, 41.0])
    src = [dict(properties=prop, geometry=geo)]
    path.write_text(header + row)
    assert len(list(_records(path, src))) == 1
    path.write_text(header + row + row)
    with pytest.raises(ValueError, match="Unusable"):
        list(_records(path, src))
    geo["coordinates"][0] += 0.01
    with pytest.raises(ValueError, match="Changed"):
        list(_records(path, src))
    prop["id"] = 123
    with pytest.raises(ValueError, match="Missing"):
        list(_records(path, src))
