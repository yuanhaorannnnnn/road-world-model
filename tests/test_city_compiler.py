"""Offline city build, real district readers and host download planning."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image
import pytest

from roadworld.district import lod, package
from roadworld.district.geometry import primitives
from roadworld.lidar import VisibleGeometry
from roadworld.worlds import read_package
from tools import fetch_city_data as fetch
from tools.build_city_district import build, validate_plan
from tools.verify_district import verify

ROOT = Path(__file__).resolve().parents[1]
BASE = [835500, 815900]


def save(path, value):
    path.write_text(json.dumps(value))
    return path


def fixture(folder):
    save(
        folder / "route.json",
        dict(points=[[835400, 815900, 2], [835600, 815900, 2]], width_m=12, frame="projected"),
    )
    Image.new("RGB", (8, 8), (150, 60, 30)).save(folder / "brick.jpg")
    with zipfile.ZipFile(folder / "tile.zip", "w") as z:
        z.writestr(
            "tile/config.json",
            json.dumps(
                dict(model_transform=[[1, 0, 0, 835501], [0, 1, 0, 815902], [0, 0, 1, 0], [0, 0, 0, 1]])
            ),
        )
        z.writestr(
            "tile/one.obj",
            """mtllib one.mtl
v -0.987655 -2.02532 1.02
v 12.0 0 0
v 4.0 10.0 6.0
vt 0 0
vt 0.5 1
vt 1 0
usemtl Brick
f 1/1 2/2 3/3
""",
        )
        z.writestr("tile/one.mtl", "newmtl Brick\nKd 1 1 1\nmap_Kd brick.jpg\n")
        z.write(folder / "brick.jpg", "tile/brick.jpg")
    return dict(
        schema="roadworld.city-plan.v1",
        id="test-hk",
        title="Test",
        credit="test fixture",
        license="test",
        origin_xy_m=BASE,
        traffic_convention="LHT",
        handedness="right",
        crs="EPSG:2326",
        chapters=["A", "B"],
        spacing_m=0.5,
        inputs=dict(centerline_json="route.json", obj_tiles=["tile.zip"]),
    )


def test_textured_district(tmp_path):
    path = save(tmp_path / "p.json", fixture(tmp_path))
    out = tmp_path / "out"
    subprocess.run(
        [sys.executable, ROOT / "tools/build_city_district.py", "--plan", path, "--out", out],
        cwd=tmp_path,
        check=True,
    )
    world = read_package(out, None)
    m = world.manifest
    package.validate(m)
    assert verify(out)["verified"]

    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    assert {p.name: digest(p) for p in out.iterdir() if p.is_file() and p.name != "manifest.json"} == m[
        "derived_sha256"
    ]
    cat = world.district
    assert {str(p.relative_to(out / "city")): digest(p) for p in (out / "city").rglob("*") if p.is_file()} == {
        k: r["sha256"] for k, r in cat.by_name.items()
    }
    assert cat.doc["bindings"] == package.linked_inputs(m)
    assert json.loads((out / "provenance.json").read_bytes())["lidar"] == "mesh-sampled"
    assert world.surface.height_at(0, 0) == 2 and world.surface.height_at(0, 20) is None
    route = np.array(json.loads((out / "calibration.json").read_bytes())["route_xyz_m"])
    assert route.shape == (201, 3) and np.isfinite(route).all()
    assert np.allclose(route[:, :2].mean(0), 0)
    for file, field in [("contact_mesh", "vertices"), ("coverage", "x_m"), ("visible_surface", "points")]:
        with np.load(out / (file + ".npz"), allow_pickle=False) as a:
            assert abs(a[field]).max() < 110
            for k in a:
                if a[k].dtype.kind != "U":
                    assert np.isfinite(a[k]).all()
    VisibleGeometry.from_npz(out / "visible_surface.npz")
    survey = cat.doc["survey"]
    assert next(lod.select(survey, [[1000, 0]]))["level"] == 10
    assert next(lod.select(survey, [[500, 0]]))["level"] == 11
    row = next(lod.driving_cut(survey))
    assert row["level"] == 12
    assert cat.doc["layers"]["buildings"][0]["materials"] == ["Photogrammetry"]
    (part,) = primitives(cat.read(row))
    assert bytes(part.photo) == (tmp_path / "brick.jpg").read_bytes()
    assert np.allclose(part.uv[0], [0, 1])
    assert np.max(np.abs(part.xyz[0] - [0.012345, -0.02532, 1.02])) < 1.0e-4
    with pytest.raises(ValueError, match="new or empty"):
        build(path, out)
    build(path, tmp_path / "copy")
    assert (out / "manifest.json").read_bytes() == (tmp_path / "copy/manifest.json").read_bytes()


def feature(kind, coords, **props):
    return dict(type="Feature", geometry=dict(type=kind, coordinates=coords), properties=props)


def strip(name, x1, x2, y1, y2):
    return feature(
        "Polygon", [[[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]], kind_label=name, **{"class": name}
    )


def test_full_scale_classified_corridor(tmp_path):
    p = fixture(tmp_path)
    p.update(profile="full", spacing_m=1, chunk_m=250, corridor=dict(bbox=[0, 0, 1, 1]))
    p["inputs"].update(
        planimetrics_geojson="roads.json",
        lidar_npz_or_las="flight.npz",
        obj_tiles=[],
        footprints_geojson="b.json",
        tramways_geojson="rails.json",
        ortho=dict(path="a.jpg", bounds_xy_m=[[-3100, -60], [3100, 60]], frame="local"),
    )
    save(tmp_path / "route.json", dict(points=[[-3000, 0, 1], [3000, 0, 1]], frame="local"))
    save(
        tmp_path / "roads.json",
        dict(
            features=[
                strip("roadbed", -3010, 3010, -6, 6),
                strip("sidewalk", -100, 100, 6, 10),
                strip("curb", -100, 100, 6, 7),
                strip("crosswalk", -5, 5, -6, 6),
                strip("median", 25, 27, -5, -3),
                strip("plaza", 20, 70, 10, 25),
            ]
        ),
    )
    save(tmp_path / "rails.json", feature("LineString", [[-10, -3], [15, -3]], gauge_m=1.1))
    save(tmp_path / "b.json", strip("building", -4, 4, 20, 30))
    pts = np.array([[x, y, 2.0] for x in range(-3010, 3011, 2) for y in (-4, 0, 4, 8, 22)])
    roof = [[1, 23, 20], [2, 24, 20], [0, 25, 20]]
    np.savez(
        tmp_path / "flight.npz",
        points=np.vstack([pts, roof]),
        classification=np.array([2] * len(pts) + [6] * 3),
    )
    Image.new("RGB", (512, 32), (123, 111, 95)).save(tmp_path / "a.jpg")
    np.savez(
        tmp_path / "light.npz",
        vertices=[[0, 0, 0], [1, 0, 0], [0, 0, 4]],
        triangles=[[0, 1, 2]],
        pbr=[[0.22, 0.33, 0.44, 0.3, 0.8]],
    )
    p["asset_catalog"] = {"light": dict(lods=["light.npz"] * 3)}
    save(tmp_path / "poi.json", feature("Point", [1.0, 5.0, 2.0]))
    p["placements"] = [
        dict(asset="light", points_geojson="poi.json"),
        dict(asset="light", spacing_m=50, left_m=5),
    ]
    out = tmp_path / "full"
    build(save(tmp_path / "p.json", p), out)
    assert verify(out)["verified"]
    w = read_package(out, None)
    assert w.manifest["route_length_m"] == 6000
    assert all(w.manifest["contact"]["cells_by_class"].values())
    assert w.surface.height_at(0, 0) == 2
    assert w.surface.height_at(15, 8) > 2.1
    assert w.surface.height_at(0, 30) is None
    cat = w.district
    assert len(cat.doc["instances"]) == 121
    assert len(cat.doc["layers"]["ground"]) > 10
    assert cat.doc["layers"]["details"]
    assert max(r["bounds"][1][2] for r in cat.doc["layers"]["buildings"]) == 20
    assert json.loads((out / "provenance.json").read_bytes())["lidar"] == "classified-airborne"
    with np.load(out / "visible_surface.npz") as a:
        assert set(a["survey_class"]) == {2, 6}
        assert np.allclose(np.linalg.norm(a["normals"], axis=1), 1.0)
        assert a["input_support_count"].sum() == len(pts) + 3
    VisibleGeometry.from_npz(out / "visible_surface.npz")


def test_citygml_vertical_and_us_feet(tmp_path):
    p = fixture(tmp_path)
    p.update(origin_xy_m=[300000, 60000], crs="EPSG:2263", traffic_convention="RHT")
    p["inputs"].update(obj_tiles=[], citygml=["building.gml"], citygml_frame="us-ft")
    save(tmp_path / "route.json", dict(points=[[-100, 0, 1], [100, 0, 1]], frame="local"))
    points = (
        (np.array([[0, 10, 2], [10, 10, 2], [10, 10, 9], [0, 10, 9], [0, 10, 2]]) + [300000, 60000, 0])
        * 3937
        / 1200
    )
    (tmp_path / "building.gml").write_text(
        '<g:Polygon xmlns:g="http://www.opengis.net/gml"><g:exterior>'
        "<g:LinearRing><g:posList>"
        + " ".join(map(str, points.ravel()))
        + "</g:posList></g:LinearRing></g:exterior></g:Polygon>"
    )
    build(save(tmp_path / "p.json", p), tmp_path / "out")
    cat = read_package(tmp_path / "out", None).district
    wall = next(lod.driving_cut(cat.doc["survey"]))
    assert wall["faces"] == 2 and np.allclose(wall["bounds"], [[0, 10, 2], [10, 10, 9]])


@pytest.mark.parametrize("city", [fetch.HK, fetch.NYC, fetch.SF])
@pytest.mark.parametrize("mode", ["--pilot", "--full"])
def test_download_plan_offline(tmp_path, city, mode):
    plan = validate_plan(json.loads((ROOT / f"examples/cities/{city}.plan.json").read_bytes()))
    assert plan["profile"] == "full" and plan["traffic_convention"] == ("LHT" if city == fetch.HK else "RHT")
    # Fail even if a future dependency accidentally tries DNS, HTTP or sockets.
    script = """import sys,runpy
def deny(event,args):
    if event.startswith('socket.'):
        raise AssertionError(event)
sys.addaudithook(deny)
runpy.run_path(sys.argv.pop(1),run_name='__main__')
"""
    subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            ROOT / "tools/fetch_city_data.py",
            "--city",
            city,
            mode,
            "--out",
            tmp_path,
            "--no-proxy",
            "--dry-run",
        ],
        check=True,
    )
    meta = json.loads((tmp_path / "sources.meta.json").read_bytes())
    assert meta["dry_run"] and not meta["errors"] and meta["sources"]
    assert all(
        r["timestamp"] and r["url"].startswith("https://") and r["license"] and r["sha256"] is None
        for r in meta["sources"]
    )
    if city == fetch.HK:
        assert len([r for r in meta["sources"] if "tile_lookup" in r]) == (66 if mode == "--full" else 1)


def test_full_rejects_unclassified_and_partial_inputs(tmp_path):
    p = fixture(tmp_path)
    p["profile"] = "full"
    with pytest.raises(ValueError, match="lidar"):
        validate_plan(p)
    p["inputs"].update(
        lidar_npz_or_las="survey.npz", ortho=dict(path="a.tif"), planimetrics_geojson="roads.json"
    )
    p["corridor"] = dict(bbox=[1, 2, 3, 4])
    with pytest.raises(ValueError, match="5000"):
        build(save(tmp_path / "p.json", p), tmp_path / "out")
    p["profile"] = "fixture"
    del p["inputs"]["ortho"]
    np.savez(tmp_path / "survey.npz", points=np.ones((3, 3)))
    with pytest.raises(ValueError, match="classification"):
        build(save(tmp_path / "p.json", p), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_cached_grid_and_bounded_download(tmp_path):
    from io import BytesIO

    index = tmp_path / "GridIdx_OBJ.csv"
    url = "https://pdmap.pland.gov.hk/tile_24_27_OBJ.zip"
    index.write_text(
        f"GRID_NAME\tMIN_X\tMIN_Y\tMAX_X\tMAX_Y\tFILE_URL\ntile_24_27\t835250\t815750\t835500\t816000\t{url}\n",
        encoding="utf-16",
    )
    row = dict(file=index.name, bbox=fetch.PILOTS[fetch.HK])
    fetch.transfer(row, tmp_path, None, False)
    assert row["sha256"] == sha256(index.read_bytes()).hexdigest()
    assert list(fetch.grid(index, row["bbox"])) == [("tile_24_27_OBJ.zip", url, 835375, 815875)]

    class Response(BytesIO):
        headers = {"Content-Length": "2"}

    class Provider:
        def open(self, request, timeout):
            return Response(b"{}")

    row = dict(file="catalog.json", url="https://data.sfgov.org/test.json", expected_sha256="a" * 64)
    with pytest.raises(ValueError, match="digest"):
        fetch.transfer(row, tmp_path, Provider(), False)
    assert not (tmp_path / row["file"]).exists()
    row["expected_sha256"] = sha256(b"{}").hexdigest()
    fetch.transfer(row, tmp_path, Provider(), False)
    assert row["sha256"] == row["expected_sha256"] and row["status"] == "downloaded"


def test_raw_projected_obj_and_gis_hole(tmp_path):
    p = fixture(tmp_path)
    p["inputs"].update(obj_tiles=["projected.obj"], planimetrics_geojson="p.geojson")
    (tmp_path / "projected.obj").write_text(
        "v 835500.012345 815900.022222 0\n"
        "v 835502 815900 1\nv 835502 815902 1\nv 835500 815902 0\nf -4 -3 -2 -1\n"
    )
    polygon = strip("plaza", -10, 10, 10, 40)
    polygon["geometry"]["coordinates"].append([[-2, 16], [2, 16], [2, 24], [-2, 24], [-2, 16]])
    save(tmp_path / "p.geojson", polygon)
    build(save(tmp_path / "plan.json", p), tmp_path / "district")
    w = read_package(tmp_path / "district", None)
    cat = w.district
    r = next(lod.driving_cut(cat.doc["survey"]))
    assert r["faces"] == 2
    assert np.max(np.abs(primitives(cat.read(r))[0].xyz[0] - [0.012345, 0.022222, 0])) < 1.0e-4
    assert w.surface.height_at(5, 20) > 2 and w.surface.height_at(0, 20) is None
