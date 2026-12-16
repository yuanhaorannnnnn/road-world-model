"""Local construction stages for the Zürich adapter.

Kept separate from the simulator. Every path supplied here is a reviewed
input under a local plan. The only output is the freshly staged directory.
"""

from __future__ import annotations

from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import shapely


ROOT = Path(__file__).resolve().parents[2] / "examples" / "zurich"


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, obj, *, indent=None):
    # Parcel camera fingerprints include the exact bytes of geometry tables.
    separators = (",", ":") if indent is None else None
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=indent, separators=separators)
    )


def _line(site):
    from .trajectory import DrivingLine

    return DrivingLine.read(site.axis, ROOT / "guide.csv", blur=3.3)


def cells(geometry, size=100):
    lo, hi = np.array(geometry.bounds).reshape(2, 2)
    for i, j in product(*[range(int(np.floor(x / size)), int(np.ceil(y / size))) for x, y in zip(lo, hi)]):
        box = shapely.box(i * size, j * size, (i + 1) * size, (j + 1) * size)
        if geometry.intersects(box):
            yield f"e{i}n{j}", box


def street(plan, folder, progress):
    from .arbor import planted, compile_trees
    from .atlas import cartography
    from .civil import Civil
    from .edges import close_edges
    from .elevation import Elevation
    from .furniture import Fixtures
    from .harbour import flotillas
    from .pavement import Street
    from .sidewalk import GroundSkin

    site, origin = plan.site()
    road = _line(site)
    terrain = Elevation(plan("terrain"))
    render = Street(site, origin, terrain, ROOT, plan("markings"), road)
    from .railway import build_tracks

    size = 100
    blocks = {}
    for i, (key, box) in enumerate(cells(render.region, size)):
        blocks[key] = box, render.build(box)
        if i % 20 == 0:
            progress(("ground", i))
    ledger = build_tracks(render, blocks, size)
    _write(folder / "rail-sections.json", ledger)
    progress(("rail sections", len(ledger["chunks"]), len(ledger["hidden"])))
    ground = {}
    for key in list(blocks):
        mesh = blocks.pop(key)[1].materialize()
        if mesh.faces:
            ground[key] = mesh.write(folder, "ground/" + key + ".glb", "street")
    _write(folder / "ground.json", ground)
    # Build caps ahead of the grounded fittings. Both use the same cut.
    shore = Civil(render).provide(progress=progress).emit(folder, "shore")
    bank = Fixtures(render, ROOT, skin=GroundSkin(folder), points=plan("points"))
    bank.provide(progress=progress)
    if bank.transit is not None:
        energy = bank.transit.report(bank, folder)
        progress(("registered supports", len(energy["masts"]), energy["counts"]))
    models = plan.cycles()
    trees = planted(site, origin, terrain, render)
    if models is not None:
        from .cycle_parking import provide as park_bikes

        park_bikes(bank, trees["records"], road, models, folder, progress)
    fittings = bank.emit(folder, "details")
    boats = flotillas(folder, _read(plan("moorings", folder=False)), terrain.sea)
    _write(folder / "avenues.json", trees)
    close_edges(folder, site, origin, terrain, plan("neighbours", folder=False), road, plan("limits"))
    avenue = _read(folder / "avenues.json")["records"]
    families = {row["family"] for row in avenue}
    trees = compile_trees(plan("planting"), folder, planted_families=families)
    if set(trees) != families:
        raise ValueError("Vegetation inventory refers to an unknown family")
    _write(folder / "trees.json", trees, indent=1)
    cartography(site, origin, folder)
    return dict(
        ground=len(ground), shore=len(shore), fittings=len(fittings), boats=len(boats), trees=len(avenue)
    )


def buildings(plan, folder, progress):
    from .architecture import accents, emit
    from .elevation import Elevation
    from .tiles import Tiles

    site, origin = plan.site()
    table = emit(
        folder, site, origin, Tiles(site, origin), terrain=Elevation(plan("terrain")), progress=progress
    )
    places = accents(folder)
    return dict(blocks=len(table), landmarks=len(places), triangles=sum(v["faces"] for v in table.values()))


def survey(plan, folder, progress):
    from .backdrop import Partition, photograph
    from .elevation import Elevation
    from .hills import regional_model
    from .skyline import aerial, append_skyline
    from .tiles import Tiles

    site, origin = plan.site()
    sea = Elevation(plan("terrain")).sea
    partition = Partition(site, origin, water=sea, neighbours_cache=plan("neighbours", folder=False))
    partition.lake(folder)
    book = photograph(Tiles(site, origin), partition, folder, progress=progress)
    context = aerial(site.root / "terrace")
    model = regional_model(
        site, origin, plan("regional", folder=False), plan("cover", folder=False), sea=sea, imagery=context
    )
    windows = [q["box"] for q in book["nodes"].values() if q["levels"][0]["level"] == 12]
    files = sorted(plan("masses").glob("*.npz"))
    if not files or not windows:
        raise ValueError("Expected city massing and occlusion bounds")
    summary = append_skyline(model, files, site, origin, context, windows)
    summary.update(
        bounds=np.array([context[1], context[2]]).tolist(),
        overviews=len(context[3]),
        overview_index_sha256=sha256((site.root / "terrace/index.json").read_bytes()).hexdigest(),
    )
    _write(folder / "context-source.json", summary, indent=1)
    _write(folder / "relief.json", dict(regio=model.write(folder, "basin/regio.glb", "relief")), indent=1)
    return dict(capture=book["totals"], region=summary["shapes"])


def _axis_coverage(site, origin, geometry, contact, dest):
    from roadworld.district.geometry import verified
    from roadworld.district.axis import counts, STEP
    from .axis_sections import geometry as heights
    from .diagnostics import photogrammetry_sample
    from .tiles import Tiles
    from .zurich import STREETS

    tiles = Tiles(site, origin)
    branches = [("main-axis-" + name, part) for name, part in zip(STREETS, site.parts, strict=True)]
    for key in (STREETS[0], STREETS[1], "Bellevueplatz", STREETS[3]):
        branches.extend((f"{key}-{i}", part) for i, part in enumerate(site.axes[key].geoms))
    records = []
    rows = []
    distances = []
    for name, line in branches:
        station = np.r_[np.arange(0.0, line.length, STEP), line.length]
        distances.append(station)
        xy = shapely.get_coordinates(shapely.line_interpolate_point(line, station)) - origin[:2]
        records.append(dict(name=name, length=line.length, count=len(xy), begin=len(rows)))
        rows.extend(xy)
    points = np.asarray(rows)
    photo = photogrammetry_sample(tiles, points, 14)
    layers = {
        key: list(_read(geometry / (key + ".json")).values()) for key in ("ground", "fringe", "buildings")
    }
    surfaces = heights(points, layers, lambda row: verified(geometry, row))
    support, _ = contact.heights(points)
    values = np.column_stack((np.concatenate(distances), points, surfaces, photo, support))
    for row in records:
        i = row["begin"]
        row.update(counts(values[i : i + row["count"]]))
    _write(dest / "branches.json", records)
    np.save(dest / "axis-sections.npy", values, allow_pickle=False)
    np.savez_compressed(
        dest / "branches.npz", xy=points, source=photo, street=surfaces[:, 0], contact=support
    )
    return records


def _clearance(plan, folder, dest):
    from roadworld.route import ReferenceRoute
    from .clearance import inspect, HALF, CENTRE

    doc = _read(plan("trial") / "manifest.json")
    calibration = _read(plan("trial") / "calibration.json")
    ref = ReferenceRoute(calibration["route_xyz_m"], (doc["spawn"]["x_m"], doc["spawn"]["y_m"]))
    with np.load(plan("traverse") / "trace.npz") as trace:
        p, dec = trace["physics"], trace["decisions"]
    where = np.interp(np.interp(p[:, 0], dec[:, 0], dec[:, 1]), ref.s, calibration["survey_station_m"])
    affected = {}
    for tag, half, local in (
        ("chassis", HALF, CENTRE),
        ("silhouette", (2.31, 0.975, 0.566), (0.0, 0.0, 0.155)),
    ):
        result = inspect(folder, p[:, 0] * 0.001, p[:, 1:8], where, half=half, local=local)
        _write(dest / (tag + ".json"), result)
        affected[tag] = result["affected_samples"]
    return affected


def diagnostics(plan, dest, progress):
    from roadworld.scene import RoadSurface
    from .diagnostics import drape_audit

    dest.mkdir()
    site, origin = plan.site()
    route = _line(site)
    ground = plan("trial") / "coverage.npz"
    folder = plan("geometry")
    support = RoadSurface(ground)
    u = np.r_[np.arange(0, route.axis.length, 0.25), route.axis.length]
    for side in (0, -0.795, 0.795):
        pos = route.axis.project(u, side) - origin[:2]
        report, data = drape_audit(folder, pos, route.survey(u), ground)
        progress(("road versus contact", side, report["road_minus_contact_m"]))
        _write(dest / f"delta-{side}.json", report)
        np.savez_compressed(dest / f"delta-{side}.npz", **data)
    if plan.data.get("roof_profiles", False):
        from .roof_sections import collect

        collect(site, origin, plan("points"), dest, progress)
    branches = _axis_coverage(site, origin, folder, support, dest)
    for row in branches:
        progress(
            (
                "survey axes",
                row["name"],
                row["mesh_hits"],
                row["photographic_hits"],
                row["support_hits"],
                row["count"],
            )
        )
    affected = _clearance(plan, folder, dest)
    return dict(step="diagnostics", branches=len(branches), affected_samples=affected)
