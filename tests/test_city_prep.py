"""Local catalog contracts and synthetic GIS integration, with no live HTTP."""

import json
import struct
import subprocess
import sys
import zipfile

import pytest

from tools import fetch_city_data as fetch

CITIES = (fetch.HK, fetch.NYC, fetch.SF)


def load(path):
    return json.loads(path.read_bytes())


def plan(city):
    return load(fetch.PLANS / f"{city}.plan.json")


@pytest.mark.parametrize("city", CITIES)
def test_pinned_selection_and_cli(city, tmp_path):
    path = fetch.PLANS / "selections" / f"{city}.selection.json"
    doc = load(path)
    assert doc["corridor"] == plan(city)["corridor"]
    assert all(len(v) == 64 for v in doc["catalog_sha256"].values())
    rows = list(fetch.pinned(path, plan(city), True))
    assert rows and len(rows) == len({r["file"] for r in rows})
    guard = """import sys,runpy
def offline(event,args):
    if event.startswith("socket."): raise AssertionError(event)
sys.addaudithook(offline)
runpy.run_path(sys.argv.pop(1),run_name="__main__")
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            guard,
            fetch.__file__,
            "--city",
            city,
            "--full",
            "--resources",
            path,
            "--out",
            tmp_path,
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    meta = load(tmp_path / "sources.meta.json")
    assert not meta["errors"] and meta["dry_run"]
    assert len({r["file"] for r in meta["sources"]}) == len(meta["sources"])
    assert all(r["license"] and r["url"].startswith("https://") for r in meta["sources"])
    if city == fetch.NYC:
        indexed = [r for r in rows if "socrata_id" in r]
        assert {r["socrata_id"] for r in indexed} == set(
            "i36f-5ih7 5xvt-8cbk 52n9-sdep ees7-4ufv k5k6-6jex 5zhs-2jue xc4v-ntf4 uh2s-ftgh".split()
        )
        for row in indexed:
            assert row["geometry"] == ("wkt_geometry" if row["socrata_id"] == "uh2s-ftgh" else "the_geom")
            assert "50000" in row["url"]
        boxes = sorted(r["bbox"] for r in indexed if r["socrata_id"] == "5zhs-2jue")
        assert len(boxes) > 1 and all(a[3] > b[1] for a, b in zip(boxes, boxes[1:]))
        assert len([r for r in rows if r["file"].endswith(".laz")]) == 12
    elif city == fetch.HK:
        assert doc["pland"]["tiles"] == len(plan(city)["inputs"]["obj_tiles"]) == 66
    else:
        assert doc["lidar"]["NOAAID"] == "14673"


@pytest.fixture
def prep():
    for module in ["networkx", "pyproj", "shapely", "scipy", "numpy", "PIL"]:
        pytest.importorskip(module)
    from tools import prepare_city_inputs

    return prepare_city_inputs


@pytest.mark.parametrize(
    "city,lonlat,expected",
    [
        (fetch.HK, (114.17, 22.28), (59.54195, -218.93097)),
        (fetch.NYC, (-74.016, 40.704), (-352.16470, -1331.29893)),
        (fetch.SF, (-122.39, 37.79), (1547.45604, 1846.34059)),
    ],
)
def test_frames(prep, city, lonlat, expected):
    f = prep.gis.Frame(plan(city))
    assert f.xy(*lonlat, 4326) == pytest.approx(expected, abs=0.02)
    assert prep.gis.projector(4326, f.local_crs()).transform(*lonlat) == pytest.approx(expected, abs=0.02)
    a = f.xyz([[*(f.origin / f.scale), 100]], f.crs)
    assert a.dtype.name == "float64" and a[0] == pytest.approx([0, 0, 100 * f.scale], abs=1e-7)


def collection(*features):
    return dict(type="FeatureCollection", features=features)


def layer(prep, raw, name, *features):
    prep.dump(raw / name, collection(*features))
    return {name: dict(crs="local")}


@pytest.mark.parametrize("city", CITIES)
def test_pipeline_and_compiler(prep, tmp_path, city):
    from tools.city_compiler.inputs import Context
    from tools.city_compiler.surfaces import _shapes
    from shapely.geometry import box, LineString, Point

    raw = tmp_path / "raw"
    raw.mkdir()
    out = tmp_path / "prepared"
    files = {}
    f = prep.feature
    files.update(
        layer(
            prep,
            raw,
            "centerline.geojson",
            f(LineString([(0, 6000), (0, 3000)]), dict(id=3, trafdir="A")),
            f(LineString([(0, 0), (0, 1500)]), dict(id=1, trafdir="W")),
            f(LineString([(0, 1500), (0, 3000)]), dict(id=2, trafdir="W")),
        )
    )
    for i in range(2):
        files.update(
            layer(prep, raw, f"roadbed-{i}.geojson", f(box(-6, -5, 6, 6005), dict(source_id="shared")))
        )
    files.update(
        layer(
            prep,
            raw,
            "planimetrics.geojson",
            *[
                f(box(8, 30 * i, 11, 30 * i + 5), dict(source_id="shared", kind=k))
                for i, k in enumerate(("kerb", "footpath", "pedestrian_crossing", "median", "public plaza"))
            ],
        )
    )
    files.update(layer(prep, raw, "signals.geojson", f(Point(4, 30), dict(id=101))))
    (raw / "streetlight.csv").write_text("id,x,y\na,7,33\n")
    files["streetlight.csv"] = dict(crs="local")
    if city != fetch.NYC:
        files.update(layer(prep, raw, "tram.geojson", f(LineString([(5, 5), (5, 80)]), dict(route="F"))))
    prep.dump(raw / "prep.json", dict(files=files))
    check = prep.prepare(city, raw, out, validate_only=True)
    assert not out.exists() and check["duplicates"] == 1
    report = prep.prepare(city, raw, out)
    assert report["counts"]["planimetrics"] == 6 and not report["missing_kinds"]
    assert load(out / "centerline.json")["traffic_convention"] == ("LHT" if city == fetch.HK else "RHT")
    p = plan(city)
    p["inputs"].pop("sources_meta")  # Synthetic input does not claim a fetch receipt.
    ctx = Context(p, tmp_path)
    assert ctx.length == pytest.approx(6000)
    assert list(ctx.xyz[0]) == [0, 0, 0] and list(ctx.xyz[-1]) == [0, 6000, 0]
    assert {k for k, *_ in _shapes(ctx)} == set(prep.SURFACES)
    assert (out / "traffic_signal.geojson").read_bytes() == (out / "signal.geojson").read_bytes()
    assert list(ctx.features("prepared/streetlight.geojson"))[0][1] == [7, 33]
    if city != fetch.NYC:
        track = list(ctx.features(p["inputs"]["tramways_geojson"]))[0]
        assert track[2]["gauge_m"] == (1.067 if city == fetch.HK else 1.435)
        assert (out / "tramways.geojson").is_file()
    with pytest.raises(ValueError, match="new or empty"):
        prep.prepare(city, raw, out)


@pytest.mark.parametrize("city", [fetch.HK, fetch.SF])
def test_derived_offsets(prep, city, tmp_path):
    from shapely.geometry import shape

    report = prep.smoke(city, tmp_path)
    assert report["length_m"] == 6000
    rows = load(tmp_path / "prepared/planimetrics.geojson")["features"]
    parts = {r["properties"]["kind"]: shape(r["geometry"]) for r in rows}
    assert set(parts) == {"roadbed", "sidewalk", "curb"}
    assert all(r["properties"]["provenance"]["derived"] for r in rows)
    assert parts["curb"].intersection(parts["roadbed"]).area == 0
    assert parts["sidewalk"].intersection(parts["curb"]).area == 0


@pytest.mark.parametrize("end", [4999, 7001])
def test_length(prep, end):
    with pytest.raises(ValueError, match="5000..7000"):
        prep.centerline([(prep.LineString([(0, 0), (0, end)]), {})], plan(fetch.NYC), {})


def test_network_direction_and_gap(prep):
    a = [
        (prep.LineString([(0, 0), (0, 3000)]), dict(direction="W")),
        (prep.LineString([(0, 3000.1), (0, 6000)]), dict(direction="W")),
        (prep.LineString([(0, 3000), (50, 3000)]), {}),
    ]
    opts = dict(waypoints_crs="local", waypoints=[[0, 0], [0, 6000]])
    assert prep.centerline(a, plan(fetch.SF), opts)["length_m"] == 6000
    with pytest.raises(ValueError, match="disconnected"):
        prep.centerline(a, plan(fetch.SF), dict(opts, snap_m=0.01))
    a[1][1]["direction"] = "A"
    with pytest.raises(ValueError, match="wrong-way"):
        prep.centerline(a, plan(fetch.SF), opts)


def test_catalog_drift(prep, tmp_path):
    (tmp_path / "cnn.json").write_text("{}")
    with pytest.raises(ValueError, match="snapshot changed"):
        prep.prepare(fetch.SF, tmp_path, tmp_path / "prepared", True)


def test_shp_dbf(prep, tmp_path):
    path = tmp_path / "signals.shp"
    path.write_bytes(bytes(100) + struct.pack(">ii", 1, 10) + struct.pack("<idd", 1, 835501, 815902))
    header = bytearray(32)
    struct.pack_into("<IHH", header, 4, 1, 65, 5)
    field = bytearray(32)
    field[:2] = b"ID"
    field[11] = ord("C")
    field[16] = 4
    path.with_suffix(".dbf").write_bytes(header + field + b"\r abc1")
    g, p, crs, _ = next(prep.gis.vectors(path, dict(crs=2326)))
    assert p["ID"] == "abc1"
    assert prep.gis.Frame(plan(fetch.HK)).geometry(g, crs).coords[0] == (1, 2)


@pytest.mark.parametrize("extension", ["las", "laz"])
def test_lidar(prep, extension, tmp_path):
    laspy = pytest.importorskip("laspy")
    if extension == "laz":
        pytest.importorskip("lazrs")
    from shapely.geometry import box
    import numpy as np

    frame = prep.gis.Frame(plan(fetch.NYC))
    las = laspy.create(point_format=3, file_version="1.2")
    las.header.add_crs(frame.crs)
    las.xyz = np.array(
        [[*(frame.origin / frame.scale), 100], [*(frame.origin / frame.scale), 200], [0, 0, 0]]
    )
    las.classification = np.array([2, 6, 6], dtype="u1")
    las.withheld = np.array([0, 1, 0])
    path = tmp_path / f"sample.{extension}"
    las.write(path)
    assert prep.gis.lidar(path, {}, frame, box(-10, -10, 10, 10), tmp_path / "lidar") == 1
    with np.load(next((tmp_path / "lidar").glob("*.npz"))) as data:
        assert data["classification"].tolist() == [2]
        assert data["points"][0] == pytest.approx([0, 0, 100 * frame.scale], abs=0.01)


@pytest.mark.parametrize("city", CITIES)
def test_geotiff(prep, tmp_path, city):
    rasterio = pytest.importorskip("rasterio")
    import numpy as np

    frame = prep.gis.Frame(plan(city))
    x, y = frame.origin / frame.scale
    source = tmp_path / "image.tif"
    transform = rasterio.transform.from_origin(x - 16, y + 16, 1, 1)
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        count=3,
        width=32,
        height=32,
        dtype="uint8",
        transform=transform,
        crs=frame.crs,
    ) as ds:
        ds.write(np.full((3, 32, 32), 132, "uint8"))
    out = tmp_path / "ortho.tif"
    prep.gis.ortho([source], frame, [-50, -50, 50, 50], out)
    with rasterio.open(out) as ds:
        assert ds.count == 3 and ds.res[0] == pytest.approx(frame.scale, abs=0.001)
        assert ds.bounds.left == pytest.approx(-16 * frame.scale, abs=0.01)
        assert ds.read()[:, 16, 16].tolist() == [132] * 3


def test_gml_zip_roundtrip(prep, tmp_path):
    from tools.city_compiler.inputs import Context
    from tools.city_compiler.models import _buildings
    from shapely.geometry import box

    xml = """<CityModel xmlns:gml="http://www.opengis.net/gml">
    <gml:Envelope srsName="EPSG:2326"/>
    <gml:Polygon><gml:exterior><gml:LinearRing>
    <gml:posList>835501 815901 12 835505 815901 12 835501 815904 12 835501 815901 12</gml:posList>
    </gml:LinearRing></gml:exterior></gml:Polygon></CityModel>"""
    with zipfile.ZipFile(tmp_path / "city.zip", "w") as z:
        z.writestr("a/test.gml", xml)
    p = plan(fetch.HK)
    p["inputs"] = dict(frame="local", centerline_json="centerline.json", citygml=["lod2/*.gml"])
    p["profile"] = "fixture"
    prep.dump(tmp_path / "centerline.json", [[0, 0, 0], [20, 0, 0]])
    stats = prep.extra_sources(tmp_path, {}, prep.gis.Frame(p), box(-10, -10, 10, 10), tmp_path)
    assert stats["polygons"] == 1
    xyz, faces = next(_buildings(Context(p, tmp_path), None))
    assert xyz[0].tolist() == [1, 1, 12] and len(faces) == 1


def test_ckan_discovery_is_not_automatic_selection(prep, tmp_path):
    pkg = dict(
        title="fixture", organization=dict(title="test"), resources=[dict(name="fixture", url="offline")]
    )
    prep.dump(tmp_path / "ib1000.json", dict(result=dict(results=[pkg])))
    _, selection, audit = prep.audit_catalogs(fetch.HK, tmp_path)
    assert audit["candidates"]["ib1000.json"][0]["url"] == "offline"
    assert all(row.get("kind") == "reference" for row in selection["resources"])


def test_socrata_cap_and_id_conflicts(prep, tmp_path):
    from shapely.geometry import box

    p = plan(fetch.NYC)
    selection = load(fetch.PLANS / "selections" / f"{fetch.NYC}.selection.json")
    for i in range(2):
        layer(
            prep,
            tmp_path,
            f"roadbed-{i}.geojson",
            prep.feature(box(0, 0, 5, i + 1), dict(source_id="collision")),
        )
    with pytest.raises(ValueError, match="conflicting geometries"):
        prep.read_layers(tmp_path, {}, prep.gis.Frame(p), selection)
    prep.dump(tmp_path / "roadbed-0.geojson", collection(*([{}] * 50000)))
    with pytest.raises(ValueError, match="50000"):
        prep.read_layers(tmp_path, {}, prep.gis.Frame(p), selection)


def test_mixed_codes_and_f_market(prep, tmp_path):
    from shapely.geometry import box, LineString

    raw = tmp_path / "raw"
    raw.mkdir()
    files = layer(prep, raw, "cnn.geojson", prep.feature(LineString([(0, 0), (0, 6000)]), dict(width_m=16)))
    files.update(layer(prep, raw, "mixed.geojson", prep.feature(box(12, 0, 14, 10), dict(code="A"))))
    files["mixed.geojson"].update(kind_field="code", kinds={"A": "plaza"})
    files.update(
        layer(
            prep,
            raw,
            "muni.geojson",
            *[
                prep.feature(LineString([(x, 5), (x, 100)]), dict(route_short_name=route))
                for x, route in [(1, "F"), (2, "J")]
            ],
        )
    )
    prep.dump(raw / "prep.json", dict(files=files))
    out = tmp_path / "prepared"
    report = prep.prepare(fetch.SF, raw, out)
    assert report["counts"]["tramways"] == 1 and "plaza" not in report["missing_kinds"]
    parts = load(out / "planimetrics.geojson")["features"]
    road = next(r for r in parts if r["properties"]["kind"] == "roadbed")
    assert prep.shapely.geometry.shape(road["geometry"]).bounds[0] == -8


def test_cli_wgs84(prep, tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    layer(
        prep, raw, "lion.geojson", prep.feature(prep.LineString([(-74.014, 40.704), (-74.014, 40.757)]), {})
    )
    out = tmp_path / "prepared"
    cmd = [sys.executable, prep.__file__, "--city", fetch.NYC, "--raw-dir", raw, "--out-dir", out]
    subprocess.run([*cmd, "--validate-only"], check=True)
    assert not out.exists()
    subprocess.run(cmd, check=True)
    doc = load(out / "centerline.json")
    assert 5800 < doc["length_m"] < 6000 and doc["points"][0][1] < doc["points"][1][1]


def test_six_km_synthetic_build(prep, tmp_path):
    """Exercise real full length/terrain/contact gates without pretending to have host receipts or props."""
    laspy = pytest.importorskip("laspy")
    rasterio = pytest.importorskip("rasterio")
    import numpy as np
    from tools.build_city_district import build
    from shapely.geometry import box, LineString

    raw = tmp_path / "raw"
    raw.mkdir()
    p = plan(fetch.SF)
    frame = prep.gis.Frame(p)
    p.update(asset_catalog={}, placements=[], spacing_m=1, chunk_m=256)
    p["inputs"].pop("sources_meta")
    prep.dump(tmp_path / "test.plan.json", p)
    f = prep.feature
    files = layer(prep, raw, "cnn.geojson", f(LineString([(0, 0), (0, 6000)]), {"width_m": 14}))
    files.update(
        layer(
            prep,
            raw,
            "surfaces.geojson",
            f(box(10, 50, 14, 60), dict(kind="plaza")),
            f(box(-7, 70, 7, 75), dict(kind="crosswalk")),
            f(box(4, 90, 6, 105), dict(kind="median")),
        )
    )
    files.update(layer(prep, raw, "footprints.geojson", f(box(16, 50, 20, 55), dict(height_m=14))))
    files.update(layer(prep, raw, "tramways.geojson", f(LineString([(4, 10), (4, 30)]), dict(route="F"))))
    prep.dump(raw / "prep.json", dict(synthetic=True, files=files))
    las = laspy.create(point_format=3, file_version="1.2")
    las.header.add_crs(frame.crs)
    y = np.arange(0, 6001, 5)
    metre = np.vstack((np.column_stack((np.zeros_like(y), y, np.zeros_like(y))), [18, 52, 14]))
    las.xyz = (metre + [*frame.origin, 0]) / frame.scale
    las.classification = np.r_[np.full(len(y), 2), 6].astype("u1")
    las.write(raw / "points.las")
    x, y = frame.origin / frame.scale
    t = rasterio.transform.from_origin(
        x - 100 / frame.scale, y + 6100 / frame.scale, 2 / frame.scale, 2 / frame.scale
    )
    with rasterio.open(
        raw / "aerial.tif",
        "w",
        driver="GTiff",
        count=3,
        width=100,
        height=3100,
        dtype="uint8",
        transform=t,
        crs=frame.crs,
    ) as ds:
        ds.write(np.full((3, 3100, 100), 128, "u1"))
    report = prep.prepare(fetch.SF, raw, tmp_path / "prepared")
    assert not report["missing_kinds"] and not report["missing_prepared"]
    meta = build(tmp_path / "test.plan.json", tmp_path / "district", tmp_path)
    assert meta["survey_length_m"] == 6000
