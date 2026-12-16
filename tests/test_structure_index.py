"""Building selection can survive material batching without nearest-address guesses."""

from collections import Counter
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from roadworld.district.structures import ownership, audit
from roadworld.district.geometry import primitives
from tools.corridor.ownership import Owners
from tools.corridor.mesh import Mesh
from tools.corridor.registry import read


def test_face_ranges_survive_shared_materials_unlabelled_gaps_and_multiple_pages():
    subjects = [
        SimpleNamespace(key=key, category=category)
        for key, category in (("block_a", "BB01"), ("pier", "EO03"), ("block_b", "BB00"))
    ]
    walls = []
    ar = np.ones((3, 3))
    base = SimpleNamespace(items={"Stone": []})
    spans = Owners()
    for b in spans.watch(subjects, base, walls, []):
        base.items["Stone"].append((ar, [(0, 1, 2)]))
        if b.key != "pier":
            walls.extend([(ar,)] * (3 if b.key == "block_a" else 1))
    model = Mesh()
    p = [[0, 0, 0], [1, 0, 0], [0, 0, 1]]
    for name, length in [("Stone", 3), ("Facade", 2), ("Facade", 2)]:
        model.primitive(p, [[0, 1, 2]] * length, model.material(name))
    spans.attach(model)
    blocks = primitives(model.encode("architecture"))
    assert blocks[0].tags["building_spans"] == [[0, 1, "block_a"], [2, 3, "block_b"]]
    assert blocks[2].tags["building_spans"] == [[0, 1, "block_a"], [1, 2, "block_b"]]
    records = {"block_a": {"block": "x"}, "block_b": {"block": "x"}}
    assert ownership("x", blocks, records) == Counter(block_a=4, block_b=2)
    with pytest.raises(ValueError, match="different street"):
        ownership("y", blocks, records)
    blocks[2].tags["building_spans"][0][1] += 1
    with pytest.raises(ValueError, match="overlap"):
        ownership("x", blocks, records)


def test_register_receipt_includes_demolition_and_omits_unrelated_fields(tmp_path):
    text = (
        "EGID,GKODE,GKODN,GKLAS,GKLASLang,GBAUJ,GABBJ,GSTAT,GASTW,EXTRA\n"
        "22,2680000,1240000,1220,Bürogebäude,1911,2024,1007,7,test\n"
        "34,2680000,1240000,1220,Bürogebäude,1988,,1004,5,other\n"
    )
    p = tmp_path / "b.csv"
    p.write_text(text, encoding="utf-8-sig")

    def digest():
        return sha256(p.read_bytes()).hexdigest()

    got = read(p, [22, 23], digest())
    assert set(got) == {22}
    assert got[22]["status"] == 1007 and got[22]["removed"] == 2024
    assert got[22]["storeys"] == 7 and "test" not in json.dumps(got)
    old = digest()
    p.write_text(text + text.splitlines()[1], encoding="utf-8")
    with pytest.raises(ValueError, match="Changed"):
        read(p, [22], old)
    with pytest.raises(ValueError, match="Ambiguous"):
        read(p, [22], digest())


def test_misplaced_openings_and_changed_totals_are_rejected():
    source = dict(
        wall_index=3,
        observation_sha256="a" * 64,
        step_m=0.1,
        origin_m=[4, 5, 6],
        axes=[[1, 0, 0], [0, 0, 1]],
        shape=[50, 120],
        xzwh_m=[[6.0, 2.0, 1.2, 1.6]],
    )
    data = dict(schema="roadworld.opening-proposals.v1", items={"house": [source]})
    item = dict(id="house", block="b", triangles=4, framing={"visible": 12}, opening_candidates=1)

    def run(count=4):
        raw = json.dumps(data).encode()
        table = dict(items=[item], openings={"sha256": sha256(raw).hexdigest()})
        return audit(table, Counter(house=count), raw)

    assert run()["openings"] == 1
    source["setback_mask"] = [True]
    with pytest.raises(ValueError, match="Unregistered"):
        run()
    item["inferred_recesses"] = 0
    with pytest.raises(ValueError, match="totals"):
        run()
    item["inferred_recesses"] = 1
    assert run()["inferred_recesses"] == 1
    for bad in ([], [1], [True, False], None):
        source["setback_mask"] = bad
        with pytest.raises(ValueError, match="Incomplete"):
            run()
    source["setback_mask"] = [True]
    with pytest.raises(ValueError, match="face count"):
        run(5)
    source["xzwh_m"][0][0] = 11.8
    with pytest.raises(ValueError, match="outside"):
        run()
    source["axes"][0] = [0, 0, 1]
    with pytest.raises(ValueError, match="orthogonal"):
        run()


def test_uint16_is_local_to_glb_primitive_not_entire_bvh():
    from tools.corridor.visit_views import global_triangles

    faces = np.array([[0, 5434, 5435], [9707, 1, 2]], dtype="<u2")
    moved = global_triangles(faces, 60101)
    assert moved.dtype == np.int32
    assert moved.tolist() == [[60101, 65535, 65536], [69808, 60102, 60103]]
    assert faces[0, 2] == 5435
    assert np.array_equal(global_triangles(faces.astype("<u4"), 60101), moved)
    with pytest.raises(ValueError):
        global_triangles(faces, 2**31 - 1)


def test_material_has_one_source_on_the_same_solid_and_never_adds_a_study():
    from roadworld.district.structures import check_cladding

    check_cladding(dict(rectified=0))
    check_cladding(dict(rectified=3, continued_finish=[[1, 2], [3, 2]]), {2})
    check_cladding(dict(rectified=3, continued_finish=[]), {2})
    for bad in (
        [[1, 1]], [[2, 2]], [[1, 9]], [[3, 2], [3, 2]], [[True, 2]],
        [[1, 2], [3, 2], [5, 2]], [[1]], None,
    ):
        with pytest.raises(ValueError):
            check_cladding(dict(rectified=3, continued_finish=bad), {2})
