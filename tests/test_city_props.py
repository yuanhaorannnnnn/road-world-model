"""Offline template checks and a complete NPZ -> district -> GLB round trip."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from roadworld.district.geometry import primitives
from roadworld.worlds import read_package
from tools.build_city_district import build, validate_plan
from tools.generate_city_props import FAMILIES, normalize
from tools.verify_district import verify

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "tree_broadleaf",
    "tree_palm",
    "tree_banyan_street",
    "streetlight_hk",
    "streetlight_nyc",
    "streetlight_sf",
    "traffic_signal_mast",
    "tram_pole_hk",
    "tram_pole_sf",
    "bollard",
    "bench",
    "bus_shelter",
    "fire_hydrant_nyc",
}


def example_plan():
    doc = (ROOT / "docs/city-props.md").read_text(encoding="utf8")
    catalog = json.loads(doc.split("```json\n")[1].split("```")[0])["asset_catalog"]
    return dict(
        schema="roadworld.city-plan.v1",
        id="props-test",
        title="Props",
        credit="Test",
        license="Test",
        chapters=["Street"],
        crs="local",
        traffic_convention="RHT",
        handedness="right",
        origin_xy_m=[0, 0],
        inputs=dict(centerline_json="route.json", frame="local"),
        spacing_m=1,
        asset_catalog=catalog,
        placements=[
            dict(asset=name, start_m=10 + i * 15, left_m=5, spacing_m=201) for i, name in enumerate(catalog)
        ],
    )


def test_documented_catalog():
    catalog = validate_plan(example_plan())["asset_catalog"]
    assert set(catalog) == set(FAMILIES) == EXPECTED
    for name, spec in catalog.items():
        assert spec["lods"] == [f"props/{name}-lod{i}.npz" for i in range(3)]
        scale = np.array(spec["scale_m"])
        assert scale.shape == (3,) and np.isfinite(scale).all() and (scale > 0).all()


def test_normalization_preserves_hard_edges():
    # Shared position, two normals, anisotropic envelope and duplicate material slots.
    a = np.array([[0.0, 0, 0], [2.0, 0, 0], [0, 1.0, 1.0], [0.0, 0, 0]])
    n = np.array([[0.0, -1, 1]] * 3 + [[0.0, 1, -1]]) / np.sqrt(2)
    t = np.array([[0, 1, 2], [3, 2, 1]])
    scale = np.array([4.0, 2.0, 3.0])
    data = normalize(
        dict(vertices=a, normals=n, triangles=t, material_ids=[0, 1], pbr=[[0.5] * 5] * 2), scale
    )
    idx = data["triangles"]
    np.testing.assert_allclose(data["vertices"][idx] * scale, a[t])
    restored = data["normals"][idx] / scale
    restored /= np.linalg.norm(restored, axis=2, keepdims=True)
    np.testing.assert_allclose(restored, n[t])
    assert len(data["pbr"]) == 1 and not data["material_ids"].any()


def blender_python():
    if path := os.environ.get("BLENDER_PYTHON"):
        return Path(path)
    if importlib.util.find_spec("bpy"):
        return Path(sys.executable)
    for base in (ROOT, ROOT.parent.parent):
        candidate = base / ".artifacts/horizon-20261215/blender/bin/python"
        if candidate.is_file():
            return candidate
    pytest.skip("set BLENDER_PYTHON or CITY_PROPS_DIR to run the Blender library checks")


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    if source := os.environ.get("CITY_PROPS_DIR"):
        folder = Path(source).resolve()
    else:
        folder = tmp_path_factory.mktemp("city-props")
        subprocess.run(
            [blender_python(), ROOT / "tools/generate_city_props.py", "--out", folder],
            check=True,
            cwd=ROOT,
            timeout=180,
        )
    catalog = json.loads((folder / "manifest.json").read_bytes())["asset_catalog"]
    assert set(catalog) == EXPECTED
    return folder, catalog


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_lods(library, name):
    folder, catalog = library
    spec = catalog[name]
    assert len(spec["lods"]) == len(spec["bounds"]) == 3
    example = example_plan()["asset_catalog"][name]
    assert ["props/" + src for src in spec["lods"]] == example["lods"]
    assert spec["scale_m"] == example["scale_m"]
    counts = []
    for i, src in enumerate(spec["lods"]):
        with np.load(folder / src, allow_pickle=False) as data:
            v, n, t = data["vertices"], data["normals"], data["triangles"]
            ids, pbr = data["material_ids"], data["pbr"]
        assert v.shape == n.shape == (len(v), 3)
        assert np.isfinite(v).all() and np.isfinite(n).all()
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
        assert np.abs(v[:, :2]).max() <= 0.500001
        assert abs(v[:, 2].min()) < 1e-6 and 0.9 < v[:, 2].max() <= 1.000001
        np.testing.assert_allclose([v.min(0), v.max(0)], spec["bounds"][i])
        assert t.shape == (len(t), 3) and t.dtype.kind in "iu"
        assert 0 <= t.min() <= t.max() < len(v)
        a, b, c = v[t.T]
        face = np.cross(b - a, c - a)
        assert (np.sum(face * n[t].mean(1), axis=1) > 0).all()
        assert ids.shape == (len(t),) and ids.dtype.kind in "iu"
        np.testing.assert_array_equal(np.unique(ids), np.arange(len(pbr)))
        assert pbr.shape == (len(pbr), 5) and len(pbr) >= 2
        assert np.isfinite(pbr).all() and 0 <= pbr.min() <= pbr.max() <= 1
        counts.append(len(t))
    assert counts == spec["triangles"]
    assert counts[0] > counts[1] > counts[2] > 0


def test_district_round_trip(library, tmp_path):
    folder, catalog = library
    (tmp_path / "props").symlink_to(folder, target_is_directory=True)
    (tmp_path / "route.json").write_text(json.dumps([[0, 0, 2], [200, 0, 2]]))
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(example_plan()))
    out = tmp_path / "district"
    build(path, out)
    assert verify(out)["verified"]
    district = read_package(out, None).district
    assert set(district.doc["trees"]) == EXPECTED
    instances = district.doc["instances"]
    assert len(instances) == len(EXPECTED)
    assert {item["family"] for item in instances} == EXPECTED
    for item in instances:
        name = item["family"]
        spec = catalog[name]
        assert item["scale_m"] == spec["scale_m"]
        assert item["base_m"][2] == pytest.approx(2)
        levels = district.doc["trees"][name]
        assert len(levels) == 3
        for i, row in enumerate(levels):
            assert row["faces"] == spec["triangles"][i]
            np.testing.assert_allclose(row["bounds"], spec["bounds"][i])
            parts = primitives(district.read(row))
            with np.load(folder / spec["lods"][i], allow_pickle=False) as data:
                pbr = data["pbr"]
                assert len(parts) == len(pbr)
                for k, part in enumerate(parts):
                    assert part.label == name and part.normal is not None
                    factors = part.material["pbrMetallicRoughness"]
                    np.testing.assert_allclose(
                        [
                            *factors["baseColorFactor"][:3],
                            factors["roughnessFactor"],
                            factors["metallicFactor"],
                        ],
                        pbr[k],
                    )
                    idx = data["triangles"][data["material_ids"] == k]
                    np.testing.assert_allclose(part.xyz[part.indices], data["vertices"][idx])
                    np.testing.assert_allclose(part.normal[part.indices], data["normals"][idx])
