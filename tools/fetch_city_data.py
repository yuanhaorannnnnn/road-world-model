"""Plan or stage official source data. Does not transform GIS data or accept licences."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
from urllib.parse import urlencode, urlsplit
import urllib.request
import zipfile

PLANS = Path(__file__).resolve().parents[1] / "examples/cities"
HK, NYC, SF = "hk-island-north", "nyc-manhattan-west", "sf-embarcadero"
PLAND = "https://pdmap.pland.gov.hk/"
ARCHIVE = PLAND + "PLANDWEB/public/3d_photo_realistic_models/OBJ/"
PILOTS = {
    HK: [835250, 815750, 835500, 816000],
    NYC: [-74.018, 40.707, -74.011, 40.716],
    SF: [-122.397, 37.792, -122.389, 37.8],
}


def now():
    return datetime.now(timezone.utc).isoformat()


def query(base, **kwargs):
    return base + "?" + urlencode(kwargs)


def grid(path, bbox):
    """Only currently indexed tiles, including partial cells at bbox edges."""
    west, south, east, north = bbox
    with path.open(encoding="utf-16", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            x, y, u, v = [float(r[k]) for k in ("MIN_X", "MIN_Y", "MAX_X", "MAX_Y")]
            if x < east and u > west and y < north and v > south:
                yield r["GRID_NAME"] + "_OBJ.zip", r["FILE_URL"], (x + u) / 2, (y + v) / 2


def sources(plan, full, out):
    city = plan["id"]
    bbox = plan["corridor"]["bbox"] if full else PILOTS[city]

    def row(file, url, description, license=None, **extra):
        return dict(
            file=file,
            url=url,
            description=description,
            license=license or plan["license"],
            bbox=bbox,
            bbox_crs=plan["corridor"]["bbox_crs"],
            **extra,
        )

    if city == HK:
        yield row("GridIdx_OBJ.csv", ARCHIVE + "GridIdx_OBJ.csv", "PlanD Open3Dhk UTF-16 TSV grid")
        index = out / "raw/GridIdx_OBJ.csv"
        # A pinned manifest allows a complete dry run even on a clean host.
        names = [Path(n).name for n in plan["inputs"]["obj_tiles"]] if full else ["tile_24_27_OBJ.zip"]
        cells = {}
        if index.exists():
            cells = {k: (url, e, n) for k, url, e, n in grid(index, bbox)}
        for file in names:
            i, j = map(int, file.split("_")[1:3])
            url, e, n = cells.get(file, (ARCHIVE + file, 835375 + (i - 24) * 250, 815875 + (j - 27) * 250))
            if urlsplit(url).hostname != "pdmap.pland.gov.hk" or urlsplit(url).scheme != "https":
                raise ValueError("unexpected PlanD grid URL")
            api = query(PLAND + "plandapi/Tiles", e=int(e), n=int(n), fileType="OBJ")
            if not full or file not in cells:
                yield row(file.replace("_OBJ.zip", "_lookup.json"), api, "PlanD point lookup", kind="metadata")
            yield row(
                file, url, "PlanD textured OBJ + model_transform", tile_lookup=api, grid_verified=file in cells
            )
        for key, term in [("ib1000", "iB1000"), ("dop5000", "DOP5000"), ("cedd", "LiDAR")]:
            yield row(
                key + ".json",
                query("https://data.gov.hk/en-data/api/3/action/package_search", q=term),
                "CKAN resources: " + term + " (select LandsD or CEDD 2020 tiles for bbox)",
                kind="metadata",
            )
        return
    west, south, east, north = bbox
    domain = "data.cityofnewyork.us" if city == NYC else "data.sfgov.org"
    terms = (
        dict(
            planimetrics="Planimetric Database",
            roadbeds="Roadbed",
            sidewalks="Sidewalk",
            curbs="Curb",
            crosswalks="Crosswalk",
            medians="Median",
            plazas="Pedestrian Plaza",
            lion="LION",
            citygml="3-D Building Model",
            lidar="LiDAR",
            ortho="Orthophoto",
            signals="Traffic Signals",
            lights="Street Lights",
        )
        if city == NYC
        else dict(
            cnn="Street Centerlines",
            footprints="Building Footprints",
            signals="Traffic Signals",
            tram="Muni Routes",
            ortho="Orthophoto",
        )
    )
    for key, term in terms.items():
        yield row(
            key + ".json",
            query("https://api.us.socrata.com/api/catalog/v1", domains=domain, q=term, limit=20),
            "Select official " + term + " release and geometry column for bbox export",
            kind="metadata",
            domain=domain,
        )
    if city == NYC:
        yield row(
            "3dep.json",
            query(
                "https://tnmaccess.nationalmap.gov/api/v1/products",
                datasets="Lidar Point Cloud (LPC)",
                bbox=",".join(map(str, bbox)),
                outputFormat="JSON",
                max=200,
            ),
            "USGS 3DEP LAS/LAZ tile downloadURL inventory",
            kind="metadata",
        )
        yield row(
            "oti.html",
            "https://www.nyc.gov/site/oti/technology/nyc-base-map.page",
            "OTI base map and imagery releases",
            kind="reference",
        )
    else:
        yield row(
            "bay-delta.json",
            query(
                "https://portal.opentopography.org/API/otCatalog",
                minx=west,
                miny=south,
                maxx=east,
                maxy=north,
                productFormat="PointCloud",
                outputFormat="JSON",
                include_federated="true",
            ),
            "Select NOAA 2025 Bay-Delta QL1 point cloud only",
            license="CC0 (2025 Bay-Delta QL1)",
            kind="metadata",
        )
        yield row(
            "noaa.html",
            "https://coast.noaa.gov/dataviewer/",
            "Select 2025 Bay-Delta QL1, draw bbox and export classified LAZ",
            kind="reference",
        )


def pinned(path, plan, full):
    """Host-approved tile selections after inspecting the provider metadata."""
    if not path:
        return
    data = json.loads(path.read_bytes())
    if data["city"] != plan["id"] or data["mode"] != ("full" if full else "pilot"):
        raise ValueError("selection does not match city/mode")
    for r in data["resources"]:
        if "socrata_id" in r:
            domain = {NYC: "data.cityofnewyork.us", SF: "data.sfgov.org"}[plan["id"]]
            field = r["geometry"]
            if not re.fullmatch("[a-z0-9]{4}-[a-z0-9]{4}", r["socrata_id"]) or not re.fullmatch(
                "[a-z_][a-z_0-9]*", field
            ):
                raise ValueError("invalid dataset or geometry field")
            w, s, e, n = r.get("bbox", plan["corridor"]["bbox"] if full else PILOTS[plan["id"]])
            if not (w < e and s < n):
                raise ValueError("invalid subset bbox")
            r["url"] = f"https://{domain}/resource/{r['socrata_id']}.geojson?" + urlencode(
                {"$where": f"within_box({field},{n},{w},{s},{e})", "$limit": 50000}
            )
        host = urlsplit(r["url"])
        if host.scheme != "https" or not any(
            host.hostname == h or host.hostname.endswith("." + h)
            for h in (
                "gov.hk",
                "nyc.gov",
                "cityofnewyork.us",
                "sfgov.org",
                "sf.gov",
                "noaa.gov",
                "usgs.gov",
                "opentopography.org",
                "sfgov.net",
                "sfmta.com",
            )
        ):
            raise ValueError("expected official HTTPS data provider")
        if not r.get("license"):
            raise ValueError("record per-resource license")
        yield r


def _transfer(row, root, opener, dry, part):
    name = row["file"]
    if not re.fullmatch(r"[a-zA-Z0-9_+-][a-zA-Z0-9_.+-]*", name):
        raise ValueError("invalid local name")
    path = root / name
    row.update(timestamp=now(), sha256=None, status="planned")
    if dry or row.get("kind") == "reference":
        return
    temp = part / name
    existing = path.exists()
    if not existing:
        request = urllib.request.Request(row["url"], headers={"User-Agent": "Roadworld-city/1.0"})
        with opener.open(request, timeout=120) as src, temp.open("xb") as dst:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                dst.write(chunk)
            length = src.headers.get("Content-Length")
            if length and int(length) != dst.tell():
                raise ValueError("short HTTP body")
    data = path if existing else temp
    if data.is_symlink() or not data.stat().st_size:
        raise ValueError("unexpected source file")
    if name.endswith(".zip"):
        with zipfile.ZipFile(data) as archive:
            if name.endswith("_OBJ.zip") and not any(p.lower().endswith(".obj") for p in archive.namelist()):
                raise ValueError("tile has no OBJ")
    if name.endswith((".json", ".geojson")):
        result = json.loads(data.read_bytes())
        if isinstance(result, dict) and (result.get("error") or result.get("success") is False):
            raise ValueError("provider returned an error")
        if "socrata_id" in row and len(result["features"]) >= 50000:
            raise ValueError("Socrata export may be truncated, subdivide the selection")
    if name == "GridIdx_OBJ.csv" and not list(grid(data, row["bbox"])):
        raise ValueError("empty PlanD grid selection")
    digest = sha256()
    with data.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(b)
    if row.get("expected_sha256", digest.hexdigest()) != digest.hexdigest():
        raise ValueError("resource digest mismatch")
    if not existing:
        temp.rename(path)
    row.update(
        status="cached" if existing else "downloaded", sha256=digest.hexdigest(), bytes=path.stat().st_size
    )


def transfer(row, root, opener, dry):
    with tempfile.TemporaryDirectory(dir=root) as work:
        _transfer(row, root, opener, dry, Path(work))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--city", required=True, choices=(HK, NYC, SF))
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full", action="store_true")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--resources", type=Path)
    cli.add_argument("--no-proxy", action="store_true")
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()
    out = args.out or Path(".artifacts/cities") / args.city
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((PLANS / f"{args.city}.plan.json").read_bytes())
    meta = dict(
        city=args.city,
        mode="full" if args.full else "pilot",
        timestamp=now(),
        dry_run=args.dry_run,
        sources=[],
        errors=[],
    )

    def save():
        path = out / "sources.meta.json"
        # Never replace evidence of a completed fetch with a hypothetical dry run.
        if args.dry_run and path.exists() and not json.loads(path.read_bytes()).get("dry_run"):
            path = out / "sources.dry-run.meta.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        tmp.replace(path)

    opener = None
    if not args.dry_run:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}) if args.no_proxy else urllib.request.ProxyHandler()
        )
    prior = out / "sources.meta.json"
    previous = {}
    if prior.exists():
        previous = {r["file"]: r for r in json.loads(prior.read_bytes())["sources"] if r.get("sha256")}
    seen = set()
    try:
        for group in (sources(plan, args.full, out), pinned(args.resources, plan, args.full)):
            for row in group:
                if row["file"] in seen:
                    raise ValueError("duplicate source filename")
                seen.add(row["file"])
                meta["sources"].append(row)
                try:
                    old = previous.get(row["file"])
                    if old and (raw / row["file"]).exists() and not args.dry_run:
                        if old["url"] != row["url"]:
                            raise ValueError("cached filename bound to another URL, use a new --out")
                        row.setdefault("expected_sha256", old["sha256"])
                    transfer(row, raw, opener, args.dry_run)
                except (OSError, ValueError, zipfile.BadZipFile) as exc:
                    row["status"] = "error"
                    meta["errors"].append(f"{row['file']}: {exc}")
                if not args.dry_run:
                    save()
    except (KeyError, ValueError, OSError) as exc:
        meta["errors"].append(str(exc))
    finally:
        save()
    print(json.dumps(dict(city=args.city, mode=meta["mode"], sources=len(seen), errors=meta["errors"])))
    if meta["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
