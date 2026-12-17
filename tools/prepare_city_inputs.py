"""Prepare district inputs offline. See docs/city-preparation.md for source mappings."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import zipfile

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import LineString, mapping

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.city_compiler import gis
from tools.city_compiler.inputs import validate_plan
from tools.city_compiler.surfaces import SURFACES
from tools.fetch_city_data import HK, NYC, SF, PLANS, pinned

ALIASES = {
    "roadbed": ("road", "carriageway", "road_surface"),
    "sidewalk": ("footpath", "pavement"),
    "curb": ("kerb", "kerb_line"),
    "crosswalk": ("zebra_crossing", "pedestrian_crossing"),
    "median": ("traffic_island", "central_reservation"),
    "plaza": ("public_plaza", "pedestrian_plaza"),
    "centerline": (
        "lion",
        "cnn",
        "street_centerline",
        "streets",
        "road_centerline",
        "carriageway_centreline",
    ),
    "traffic_signal": ("signal", "traffic_light"),
    "streetlight": ("light", "lamp_post", "street_light", "lamppost"),
    "tramways": ("tram", "tramway", "tram_track", "f_market", "muni"),
    "footprints": ("building", "footprint", "building_footprint"),
    "tree": (),
    "bench": ("benches",),
    "tram-pole": ("tram_pole",),
}

# Approximate routing hints, never emitted as surveyed vertices. Override on review.
HINTS = {
    HK: [(114.142, 22.286), (114.161, 22.281), (114.173, 22.277), (114.189, 22.281)],
    NYC: [(-74.015, 40.704), (-74.012, 40.722), (-74.009, 40.739), (-74.005, 40.756)],
    SF: [(-122.39, 37.771), (-122.389, 37.786), (-122.394, 37.795), (-122.41, 37.807), (-122.42, 37.807)],
}


def role(value):
    name = re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")
    name = re.sub(r"^ib1000_|_(?:tile_?)?\d+(_\d+)?$", "", name)
    for key, aliases in ALIASES.items():
        if any(name in (a, a + "s") for a in (key, *aliases)):
            return key
    return None


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def segments(g):
    if g.geom_type.startswith("Multi") or g.geom_type == "GeometryCollection":
        for part in g.geoms:
            yield from segments(part)
    elif not g.is_empty:
        yield g


def read_layers(raw, config, frame, selection):
    """Deduplicate within dataset + layer only, before any Multi geometry is exploded."""
    index = {r["file"]: r for r in selection["resources"]}
    specs = config.get("files", {})
    layers = defaultdict(list)
    seen = {}
    duplicates = 0
    for path in sorted(raw.iterdir()):
        name = path.name
        if name == "GridIdx_OBJ.csv" or name == "prep.json" or name in selection["catalog_sha256"]:
            continue
        if path.suffix.lower() not in (".csv", ".json", ".geojson", ".shp", ".gdb"):
            continue
        settings = specs.get(name, {})
        for spec in settings if isinstance(settings, list) else [settings]:
            spec = {**index.get(name, {}), **spec}
            if spec.get("ignore"):
                continue
            default = role(spec.get("role", spec.get("layer", path.stem)))
            if path.stem.startswith("raised_crosswalk_points"):
                default = "raised_crosswalk_points"
            for g, attrs, crs, fid in gis.vectors(path, spec):
                p = {k.lower(): v for k, v in attrs.items()}
                if any(
                    str(p.get(k.lower())) not in list(map(str, vals))
                    for k, vals in spec.get("where", {}).items()
                ):
                    continue
                code = str(p.get(spec.get("kind_field", "kind").lower(), ""))
                k = (
                    role(spec.get("kinds", {}).get(code, code))
                    or default
                    or role(p.get("class"))
                    or role(p.get("type"))
                )
                if not k:
                    raise ValueError(f"{name}: map the layer or kind in prep.json")
                if k == "tramways" and selection["city"] == SF:
                    route = p.get("route_short_name") or p.get("route_id") or p.get("route")
                    if route and not re.match(r"^F(?:\b|_)", str(route), re.I):
                        continue
                if k == "centerline" and str(p.get("trafdir", "")).upper() == "P":
                    continue
                dataset = spec.get("dataset") or spec.get("socrata_id") or k
                if "id_field" in spec:
                    field = spec["id_field"]
                    fid = p[field.lower()] if field else None
                elif fid is None:
                    fid = next(
                        (
                            p[a]
                            for a in (":id", "objectid", "id", "segmentid", "source_id", "globalid")
                            if p.get(a) not in ("", None)
                        ),
                        None,
                    )
                digest = hashlib.sha256(g.normalize().wkb).digest()
                if fid is None:
                    fid = digest.hex()
                key = dataset, k, str(fid)
                if key in seen:
                    if seen[key] != digest:
                        raise ValueError(
                            f"{name}: conflicting geometries for {key}, select a unique id_field"
                        )
                    duplicates += 1
                    continue
                seen[key] = digest
                if not crs:
                    raise ValueError(f"{name}: missing CRS")
                geometry = frame.geometry(g, crs, spec.get("z_unit"))
                if not geometry.is_valid:
                    geometry = shapely.make_valid(geometry)
                if geometry.is_empty:
                    continue
                props = dict(
                    id=str(fid),
                    provenance=dict(source=name, dataset=dataset, source_id=str(fid), derived=False),
                )
                for a in ("width_m", "height_m", "angle_deg"):
                    if p.get(a) not in ("", None):
                        props[a] = float(p[a])
                for a in ("width", "height"):
                    if a + "_field" in spec:
                        value = p.get(spec[a + "_field"].lower())
                        if value not in ("", None):
                            props[a + "_m"] = float(value) * spec.get(a + "_scale", 1)
                if k == "centerline":
                    props["direction"] = (
                        str(
                            p.get(
                                spec.get("direction_field", "trafdir").lower(),
                                p.get("oneway", p.get("direction", "")),
                            )
                        )
                        .strip()
                        .upper()
                    )
                    if p.get("streetwid") and "width_m" not in props:
                        props["width_m"] = float(p["streetwid"]) * gis.US_FT
                if k == "tramways":
                    props["gauge_m"] = {HK: 1.067, SF: 1.435}.get(selection["city"], 1.435)
                layers[k].append((geometry, props))
    return layers, duplicates


def centerline(features, plan, config):
    """Join actual endpoints only. No bridging disconnected roads or synthetic length padding."""
    edges = [(g, p) for geom, p in features for g in segments(geom) if g.length > 0]
    if not edges or any(g.geom_type != "LineString" for g, p in edges):
        raise ValueError("supply centerline LineStrings (LION, CNN or iB1000)")
    ends = np.array([g.coords[i][:2] for g, p in edges for i in (0, -1)])
    tree = cKDTree(ends)
    tolerance = float(config.get("snap_m", 0.4))
    if not 0 <= tolerance <= 2:
        raise ValueError("snap_m must be in [0,2]")
    nodes = [min(group) for group in tree.query_ball_point(ends, tolerance)]
    graph = nx.DiGraph()
    for i, (g, p) in enumerate(edges):
        u, v = nodes[2 * i : 2 * i + 2]
        if u == v:
            continue
        direction = p.get("direction", "")
        if direction in ("W", "FT", "1", "YES", "TRUE", "FORWARD"):
            directions = [True]
        elif direction in ("A", "TF", "-1", "REVERSE", "BACKWARD"):
            directions = [False]
        elif direction in ("", "T", "B", "BOTH", "0", "NO", "FALSE", "2", "TW"):
            directions = [True, False]
        else:
            raise ValueError(f"unrecognized travel direction {direction}")
        for forward in directions:
            a, b = (u, v) if forward else (v, u)
            if not graph.has_edge(a, b) or graph[a][b]["weight"] > g.length:
                graph.add_edge(a, b, weight=g.length, index=i, forward=forward)
    if not graph:
        raise ValueError("no routable centerlines")
    simple = graph.to_undirected()
    terminals = [i for i, d in simple.degree if d == 1]
    waypoints = config.get("waypoints")
    if not waypoints and nx.is_tree(simple) and len(terminals) == 2:
        axis = 0 if plan["id"] == HK else 1
        if abs(ends[terminals[0], axis] - ends[terminals[1], axis]) < 1:
            axis = 1 - axis
        stops = sorted(terminals, key=lambda i: ends[i, axis])
        if not nx.has_path(graph, *stops):
            stops.reverse()
    else:
        crs = config.get("waypoints_crs", "EPSG:4326") if waypoints else "EPSG:4326"
        targets = np.asarray(waypoints or HINTS[plan["id"]], float)
        coords = np.column_stack(gis.Frame(plan).xy(*targets.T, crs))
        ids = list(graph)
        d, idx = cKDTree(ends[ids]).query(coords)
        if d.max() > config.get("waypoint_radius_m", 250):
            raise ValueError("route waypoint outside network: select corridor segments or set waypoints")
        stops = [ids[i] for i in idx]
    path = [stops[0]]
    for a, b in zip(stops, stops[1:]):
        try:
            path.extend(nx.shortest_path(graph, a, b, weight="weight")[1:])
        except nx.NetworkXNoPath as exc:
            raise ValueError("disconnected or wrong-way centerlines") from exc
    if len(path) != len(set(path)) or len(path) < 2:
        raise ValueError("repeated or collapsed route, check waypoints")
    points, widths, sources, boundaries = [], [], [], [0]
    zero_z = False
    for u, v in zip(path, path[1:]):
        edge = graph[u][v]
        g, p = edges[edge["index"]]
        coords = np.array(g.coords)[:: 1 if edge["forward"] else -1].copy()
        if coords.shape[1] == 2:
            zero_z = True
            coords = np.column_stack((coords, np.zeros(len(coords))))
        coords[0, :2], coords[-1, :2] = ends[u], ends[v]
        points.extend(coords[1:] if points else coords)
        boundaries.append(len(points) - 1)
        widths.append(p.get("width_m") or config.get("road_width_m", 12))
        sources.append(p.get("provenance", {}))
    xyz = np.asarray(points)
    if np.abs(xyz[:, :2]).max() > 50000:
        raise ValueError("route outside district, check source CRS and origin")
    delta = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)
    keep = np.r_[True, delta > 0]
    boundaries = (keep.cumsum()[boundaries] - 1).tolist()
    length = float(delta.sum())
    if not 5000 <= length <= 7000 or not np.isfinite(xyz).all():
        raise ValueError(f"expected continuous 5000..7000 m route, got {length:.2f} m")
    if not all(1 <= w <= 150 for w in widths):
        raise ValueError("invalid road widths")
    return dict(
        frame="local",
        points=xyz[keep].tolist(),
        length_m=length,
        traffic_convention=plan["traffic_convention"],
        width_m=float(np.median(widths)),
        provenance=dict(
            segments=sources,
            segment_widths_m=widths,
            boundaries=boundaries,
            snap_m=tolerance,
            zero_z_fallback=zero_z,
        ),
    )


def feature(g, p):
    return dict(type="Feature", geometry=mapping(shapely.force_2d(g)), properties=p)


def normalize(layers, plan, route, config):
    """Clip contact geometry tightly enough for the compiler's sparse-grid budget."""
    line = LineString(route["points"])
    clip = shapely.force_2d(line).buffer(config.get("contact_radius_m", 25))
    support = shapely.force_2d(line).buffer(plan["lidar_radius_m"])
    shapely.prepare(support)
    records = defaultdict(list)
    beds = []
    kinds = set()
    for k, rows in layers.items():
        for g, p in rows:
            g = shapely.force_2d(g)
            if not support.intersects(g):
                continue
            if k in SURFACES:
                for part in segments(g.intersection(clip)):
                    if part.geom_type not in ("LineString", "Polygon"):
                        if g.geom_type in ("Point", "MultiPoint"):
                            raise ValueError(f"{k} points cannot substitute for surveyed lines or polygons")
                        continue
                    if part.geom_type == "LineString" and k == "roadbed":
                        part = part.buffer(p.get("width_m", route["width_m"]) / 2)
                        p = {
                            **p,
                            "provenance": {**p["provenance"], "derived": True, "method": "road width buffer"},
                        }
                    if k == "roadbed":
                        beds.append(part)
                    records["planimetrics"].append(feature(part, dict(p, kind=k)))
                    kinds.add(k)
            elif k != "centerline":
                expected = {"footprints": "Polygon", "tramways": "LineString"}.get(k, "Point")
                for part in segments(g):
                    if part.geom_type != expected:
                        raise ValueError(f"{k} requires {expected}")
                    if support.intersects(part):
                        records[k].append(feature(part, p))
    if plan["id"] in (HK, SF):

        def derived(k, g, method, **params):
            p = dict(kind=k, provenance=dict(derived=True, method=method, **params))
            records["planimetrics"].append(feature(g, p))
            kinds.add(k)

        if not beds:
            profile = route["provenance"]
            indices = profile["boundaries"]
            for a, b, width in zip(indices, indices[1:], profile["segment_widths_m"]):
                if a < b:
                    beds.append(LineString(np.asarray(route["points"][a : b + 1])[:, :2]).buffer(width / 2))
            derived(
                "roadbed",
                shapely.union_all(beds),
                "centerline segment width buffers",
                source="centerline.json",
            )
        if not {"curb", "sidewalk"} <= kinds:
            road = shapely.union_all(beds)
            offset = road.buffer(0.3)
            if "curb" not in kinds:
                derived("curb", offset.difference(road), "roadbed offset", width_m=0.3)
            if "sidewalk" not in kinds:
                derived(
                    "sidewalk", road.buffer(2.3).difference(offset), "roadbed offset", width_m=2, offset_m=0.3
                )
    return records, kinds, support


def extra_sources(raw, config, frame, support, out):
    photos = []
    counts = dict(returns=0, polygons=0)
    lod = out / "lod2"

    def add_gml(stream, spec, name):
        lod.mkdir(exist_ok=True)
        counts["polygons"] += gis.citygml(stream, spec, frame, support, lod / name)

    for path in sorted(raw.iterdir()):
        spec = config.get("files", {}).get(path.name, {})
        if isinstance(spec, list) or spec.get("ignore"):
            continue
        suffix = path.suffix.lower()
        if suffix in (".las", ".laz"):
            counts["returns"] += gis.lidar(path, spec, frame, support, out / "lidar")
        elif suffix in (".tif", ".tiff"):
            photos.append(path)
        elif suffix == ".gml":
            with path.open("rb") as stream:
                add_gml(stream, spec, path.name + ".gml")
        elif suffix == ".zip" and not path.name.endswith("_OBJ.zip"):
            with zipfile.ZipFile(path) as archive:
                for i, member in enumerate(archive.infolist()):
                    if member.filename.lower().endswith(".gml"):
                        with archive.open(member) as stream:
                            add_gml(stream, spec, f"{path.stem}-{i}.gml")
    if photos:
        gis.ortho(photos, frame, support.buffer(150).bounds, out / "ortho.tif")
    counts["ortho_tiles"] = len(photos)
    return counts


def audit_catalogs(city, raw):
    """Recheck pins and list newly staged discovery results without trusting them as selections."""
    plan = validate_plan(json.loads((PLANS / f"{city}.plan.json").read_bytes()))
    selection_path = PLANS / "selections" / f"{city}.selection.json"
    selection = json.loads(selection_path.read_bytes())
    list(pinned(selection_path, plan, True))
    if selection["corridor"] != plan["corridor"]:
        raise ValueError("selection and plan corridor differ")
    status = dict(city=city, matched=[], missing=[], changed=[], candidates={})
    for name, digest in selection["catalog_sha256"].items():
        path = raw / name
        if not path.is_file():
            status["missing"].append(name)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            status["changed"].append(name)
        else:
            status["matched"].append(name)
    for entry in selection.get("manual", {}).values():
        if not isinstance(entry, dict) or "catalog" not in entry:
            continue
        name = entry["catalog"]
        path = raw / name
        if not path.is_file():
            if name not in status["missing"]:
                status["missing"].append(name)
            continue
        doc = json.loads(path.read_bytes())
        candidates = []
        if city == HK:
            for pkg in doc.get("result", {}).get("results", []):
                for item in pkg.get("resources", []):
                    candidates.append(
                        dict(
                            package=pkg.get("title"),
                            agency=(pkg.get("organization") or {}).get("title"),
                            license=pkg.get("license_title"),
                            updated=item.get("last_modified"),
                            name=item.get("name"),
                            url=item.get("url"),
                        )
                    )
        elif city == SF:
            for result in doc.get("results", []):
                r = result["resource"]
                if r.get("provenance") == "official" and r.get("type") == "dataset":
                    fields = dict(zip(r.get("columns_field_name", []), r.get("columns_datatype", [])))
                    candidates.append(
                        dict(
                            title=r["name"],
                            id=r["id"],
                            domain=result["metadata"].get("domain"),
                            updated=r.get("data_updated_at"),
                            geometry={
                                k: v
                                for k, v in fields.items()
                                if v
                                in (
                                    "Point",
                                    "MultiPoint",
                                    "Line",
                                    "MultiLine",
                                    "Polygon",
                                    "MultiPolygon",
                                    "Location",
                                )
                            },
                        )
                    )
        status["candidates"][name] = candidates
    return plan, selection, status


def prepare(city, raw, destination, validate_only=False):
    plan, selection, audit = audit_catalogs(city, raw)
    if audit["changed"]:
        raise ValueError(f"{audit['changed']}: catalog snapshot changed, review selection before processing")
    if plan["inputs"]["frame"] != "local" or plan["inputs"]["ortho"]["frame"] != "local":
        raise ValueError("expected local input plan")
    config_file = raw / "prep.json"
    config = json.loads(config_file.read_bytes()) if config_file.exists() else {}
    frame = gis.Frame(plan)
    layers, duplicates = read_layers(raw, config, frame, selection)
    route = centerline(layers["centerline"], plan, config)
    records, kinds, support = normalize(layers, plan, route, config)
    report = dict(
        city=city,
        crs=plan["crs"],
        origin_xy_m=plan["origin_xy_m"],
        frame="local",
        synthetic=bool(config.get("synthetic")),
        selection_snapshot=selection["snapshot_utc"],
        matched_catalogs=audit["matched"],
        missing_catalogs=audit["missing"],
        duplicates=duplicates,
        length_m=route["length_m"],
        counts={k: len(v) for k, v in records.items()},
        missing_kinds=sorted(set(SURFACES) - kinds),
        missing_placements=[
            r["asset"]
            for r in plan["placements"]
            if not records.get("traffic_signal" if r["asset"] == "signal" else r["asset"])
        ],
    )
    if validate_only:
        report["validation"] = "catalog pins, vectors and route only"
        return report
    if destination.exists() and (
        destination.is_symlink() or not destination.is_dir() or any(destination.iterdir())
    ):
        raise ValueError("prepared output must be new or empty")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".preparing-") as temp:
        out = Path(temp)
        dump(out / "centerline.json", route)
        records["signal"] = records["traffic_signal"]
        if city == SF:
            records["f-market"] = records["tramways"]
        for name in {"planimetrics", "streetlight", "traffic_signal", "tramways", *records}:
            dump(
                out / f"{name}.geojson", dict(type="FeatureCollection", frame="local", features=records[name])
            )
        report.update(extra_sources(raw, config, frame, support, out))
        report["missing_prepared"] = [
            name
            for name, missing in (
                ("lidar", not report["returns"]),
                ("ortho.tif", not report["ortho_tiles"]),
                ("lod2", city == NYC and not report["polygons"]),
                ("footprints.geojson", city == SF and not records.get("footprints")),
                ("tramways.geojson", city != NYC and not records.get("tramways")),
            )
            if missing
        ]
        dump(out / "preparation.json", report)
        out.rename(destination)
    return report


def smoke(city, root):
    raw = root / "raw"
    raw.mkdir()
    points = [[0, 0], [3000, 0], [6000, 0]] if city == HK else [[0, 0], [0, 3000], [0, 6000]]
    dump(raw / "prep.json", dict(synthetic=True, files={"centerline.geojson": dict(crs="local")}))
    dump(
        raw / "centerline.geojson",
        dict(
            type="FeatureCollection",
            features=[
                feature(LineString(points[1:][::-1]), dict(id=2)),
                feature(LineString(points[:2]), dict(id=1)),
            ],
        ),
    )
    return prepare(city, raw, root / "prepared")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", required=True, choices=[HK, NYC, SF])
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, help="prepared directory (default: sibling of raw)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--catalog-only", action="store_true", help="report pin drift and any new discovery candidates"
    )
    mode.add_argument(
        "--validate-only", action="store_true", help="check catalog pins, vectors and route without writing"
    )
    mode.add_argument("--synthetic-smoke", action="store_true", help="use disposable synthetic data only")
    args = parser.parse_args()
    try:
        if args.synthetic_smoke:
            with tempfile.TemporaryDirectory() as temp:
                result = smoke(args.city, Path(temp))
        else:
            if not args.raw_dir:
                parser.error("--raw-dir required")
            if not args.raw_dir.is_dir():
                parser.error("raw directory not found")
            if args.catalog_only:
                result = audit_catalogs(args.city, args.raw_dir)[2]
            else:
                result = prepare(
                    args.city,
                    args.raw_dir,
                    args.out_dir or args.raw_dir.parent / "prepared",
                    args.validate_only,
                )
        print(json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
