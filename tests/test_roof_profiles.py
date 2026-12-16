"""Small independent vertical profiles. No captured data or accelerator."""

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from roadworld.district import roofline
from tools.corridor.roof_sections import merge_lidar, sample_model, check_sources
from tools.corridor.roof_observations import group_hits, intersections


def sample():
    field = np.array(
        [
            [0.00, 0.00, 0.5, 7, 7, 7.1, 0.12, -0.07, 7.25],
            [0.25, 0.25, 0.5, 7, 31, 6.9, -0.01, 0.12, 7.25],
            [0.50, 0.50, 0.5, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            [0.75, 0.75, 0.5, 7, 7, np.nan, np.nan, np.nan, 7.0],
            [1.00, 1.00, 0.5, 7, 7, 7.0, 0, 0, 7.0],
        ],
        dtype="<f8",
    )
    record = dict(
        id="house",
        bounds_m=[[0, 0, 2], [1, 1, 7]],
        footprint_m=[[[[0, 0], [1, 0], [1, 1], [0, 1]]]],
        block="block",
    )
    header = dict(
        schema=roofline.SCHEMA,
        columns=roofline.COLUMNS,
        coverage=roofline.COVERAGE,
        key=roofline.NAME,
        encoding="float64-le",
        step_m=roofline.STEP,
        radius_m=roofline.RADIUS,
        mesh_level=14,
        classification=6,
        rows=len(field),
        bytes=field.nbytes,
        sha256=sha256(field.tobytes()).hexdigest(),
        sources={
            k: "b" * 64
            for k in ("roof-west.meta.json", "mesh", "swisssurface3d_2024_0001-0001_2056_5728.copc.laz")
        },
        lines=[
            dict(
                id="house",
                tag="span",
                a=[0, 0.5],
                b=[1, 0.5],
                start=0,
                count=5,
                hits=[4, 4, 3, 4, 4, 3],
                multiple=1,
                peak=[1, -23.75],
            )
        ],
        size=roofline.SIZE,
        plates=[
            dict(
                id="house",
                key="buildings/sky-house.jpg",
                region=[-18.7, -18.7, 38.4],
                valid=21,
                sha256="b" * 64,
                bytes=100,
            )
        ],
    )
    rays = (
        np.array([0, 1, 4, 4, 5, 6], dtype="<u4").tobytes()
        + np.array([7, 31, 30.1, 7, 7, 7], dtype="<f8").tobytes()
    )
    header["crossings"] = dict(
        key="buildings/roof-crossings.bin",
        encoding="uint32-prefix-float64-le",
        entries=6,
        bytes=len(rays),
        merge_m=roofline.ACCURACY,
        sha256=sha256(rays).hexdigest(),
    )
    return field, header, [record], rays


def test_unchanged_top_and_preservation_of_all_hits_and_gaps():
    a, header, buildings, rays = sample()
    roofline.validate_views(header, buildings, lambda *_: None)
    rows = roofline.unpack(header, buildings, a.tobytes())
    freq, z = roofline.stack(header, rows, rays)
    assert freq.tolist() == [1, 3, 0, 1, 1]
    assert list(z[1:4]) == [31, 30.1, 7]
    assert np.isnan(rows[2, 4])
    assert roofline.report(header, rows)["model_minus_aerial"]["max_abs_m"] == 23.75
    wrong = bytearray(rays)
    np.frombuffer(wrong, "<f8", offset=24)[2] = 31.0
    header["crossings"]["sha256"] = sha256(wrong).hexdigest()
    with pytest.raises(ValueError, match="Non-descending"):
        roofline.stack(header, rows, wrong)
    np.frombuffer(wrong, "<f8", offset=24)[1] = 33.0
    header["crossings"]["sha256"] = sha256(wrong).hexdigest()
    with pytest.raises(ValueError, match="Top crossing"):
        roofline.stack(header, rows, wrong)


@pytest.mark.parametrize("kind", ["other", "step", "easting", "swap", "missing", "far", "promo", "hash"])
def test_metadata_cannot_relabel_a_profile_or_undercount_missing_data(kind):
    a, header, buildings, _ = sample()
    line = header["lines"][0]
    if kind == "other":
        line["id"] = "adjacent"
    if kind == "step":
        line["count"] = 6
    if kind == "easting":
        a[1, 1] -= 0.01
    if kind == "swap":
        a[:] = a[::-1]
    if kind == "missing":
        a[1, 6] = np.nan
    if kind == "far":
        a[1, 6] = 0.39
    if kind == "promo":
        line["peak"] = [3, 0.0]
    header["sha256"] = sha256(a.tobytes()).hexdigest() if kind != "hash" else "b" * 64
    with pytest.raises(ValueError):
        roofline.unpack(header, buildings, a.tobytes())


def test_reject_moved_or_relabelled_views_and_foreign_provenance():
    _, header, b, _ = sample()
    sources = {k: dict(sha256=v) for k, v in header["sources"].items()}
    check_sources(header["sources"], sources)
    sources["mesh"]["sha256"] = "9" * 64
    with pytest.raises(ValueError, match="provenance"):
        check_sources(header["sources"], sources)
    header["plates"][0]["region"][1] += 2
    with pytest.raises(ValueError, match="scale"):
        roofline.validate_views(header, b, lambda *_: None)
    header["plates"][0]["id"] = "shop"
    with pytest.raises(ValueError):
        roofline.validate_views(header, b, lambda *_: None)


def test_upper_deck_cannot_hide_behind_the_lower_face_or_a_neighbours_triangle():
    xy = np.array([[0.2, 0.2], [0.45, 0.5], [0.97, 1.0]])
    points = np.array([[0.0, 0.0, 7.0], [1.0, 0.0, 7.0], [0.0, 1.0, 7.0]])
    block = SimpleNamespace(
        xyz=np.vstack([points, points + [0.0, 0.0, 19.0]]),
        indices=np.array([[0, 1, 2], [3, 4, 5], [4, 5, 3]]),
        tags={"building_spans": [[0, 1, "house"], [1, 3, "shop"]]},
    )
    ids, values = intersections(xy, block.xyz, block.indices)
    freq, z = group_hits(ids, values, len(xy))
    assert freq.tolist() == [2, 2, 0]
    assert z.tolist() == [26.0, 7.0, 26.0, 7.0]
    rows = [dict(block="street", id=k) for k in ("house", "shop")]
    lines = [dict(id=row["id"], start=i * 3, count=3) for i, row in enumerate(rows)]
    model = sample_model(rows, lines, np.vstack([xy, xy]), lambda _: [block])
    np.testing.assert_equal(model, [7.0, 7.0, np.nan, 26.0, 26.0, np.nan])
    block.xyz[:3, 2] += 1
    shifted = sample_model(rows, lines, np.vstack([xy, xy]), lambda _: [block])
    np.testing.assert_equal(shifted, [8.0, 8.0, np.nan, 26.0, 26.0, np.nan])


def test_return_selection_does_not_depend_on_nearness_to_roof_height():
    points = np.array(
        [
            (0.0, 0.0, 7.0, 2),
            (0.32, 0.0, 7.0, 6),
            (0.26, 0.0, 32.0, 6),
            (0.411, 0.0, 12.0, 6),
            (3.0, 0.0, 0.0, 17),
        ],
        dtype=[("x", "f8"), ("y", "f8"), ("z", "f8"), ("class", "u1")],
    )
    xy = np.array([[0.0, 0.0], [3.0, 0.0]])
    samples = np.full((len(xy), 3), np.nan)
    merge_lidar(xy, samples, points[:2])
    merge_lidar(xy, samples, points[2:])
    np.testing.assert_equal(samples[0], [32.0, 0.26, 0.0])
    assert np.isnan(samples[1]).all()


def test_long_section_retains_the_court_and_uses_a_stable_axis():
    shapely = pytest.importorskip("shapely", minversion="2.1")
    from tools.corridor.roof_sections import long_section

    house = shapely.box(0, 0, 10, 4).difference(shapely.box(4, 1, 7, 3))
    line = long_section(house)
    np.testing.assert_allclose(line, [[0.0, 2.0], [10.0, 2.0]])
    np.testing.assert_allclose(long_section(shapely.reverse(house)), line)


def test_profile_paths_compatible_with_district_asset_delivery():
    from roadworld.district.package import Catalogue

    _, link, buildings, _ = sample()
    catalogue = Catalogue.__new__(Catalogue)
    catalogue.by_name = {}
    catalogue.by_digest = {}
    roofline.validate_views(link, buildings, catalogue._add)
    catalogue._add(link, ".bin")
    assert len(catalogue.by_name) == 3
