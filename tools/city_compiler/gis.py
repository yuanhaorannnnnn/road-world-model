"""Offline GIS readers. All emitted XY are east/north metres relative to the plan origin."""

from __future__ import annotations

from contextlib import ExitStack
import csv
from functools import lru_cache
import json
import struct
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import CRS, Transformer
import shapely
from shapely.geometry import Point, shape
from shapely.ops import transform

US_FT = 1200 / 3937


@lru_cache(maxsize=64)
def projector(crs, target):
    return Transformer.from_crs(crs, target, always_xy=True)


class Frame:
    def __init__(self, plan):
        self.crs = CRS(plan["crs"])
        self.scale = self.crs.axis_info[0].unit_conversion_factor
        self.origin = np.asarray(plan["origin_xy_m"], dtype=np.float64)
        self.z0 = float(plan.get("origin_z_m", 0))

    def xy(self, x, y, crs):
        if crs == "local":
            return np.asarray(x, float), np.asarray(y, float)
        if isinstance(x, np.ndarray) and x.size == 1:
            x, y = x.tolist(), y.tolist()
        u, v = projector(crs, self.crs).transform(x, y, errcheck=True)
        return (
            np.asarray(u, float) * self.scale - self.origin[0],
            np.asarray(v, float) * self.scale - self.origin[1],
        )

    def xyz(self, points, crs, z_unit=None):
        x, y, z = np.asarray(points, np.float64).T
        if z_unit:
            scale = {"m": 1, "us-ft": US_FT, "ft": 0.3048}[z_unit]
        elif crs == "local":
            scale = 1
        else:
            axes = CRS(crs).axis_info
            scale = (
                axes[2].unit_conversion_factor
                if len(axes) > 2
                else (axes[0].unit_conversion_factor if CRS(crs).is_projected else 1)
            )
        xy = self.xy(x, y, crs)
        result = np.column_stack((*xy, z * scale - (0 if crs == "local" else self.z0)))
        if not np.isfinite(result).all():
            raise ValueError("non-finite XYZ")
        return result

    def geometry(self, g, crs, z_unit=None):
        if g.has_z:

            def project(x, y, z):
                return self.xyz(np.column_stack((x, y, z)), crs, z_unit).T
        else:

            def project(x, y):
                return self.xy(x, y, crs)

        return transform(project, g)

    def local_crs(self):
        # A translated affine labelled EPSG:2263/2227 would still advertise feet.
        # Keep the datum/projection and change false offsets and axis units together.
        doc = self.crs.to_json_dict()
        doc.pop("id")
        doc["name"] += " local metres"
        for axis in doc["coordinate_system"]["axis"]:
            axis["unit"] = "metre"
        for param in doc["conversion"]["parameters"]:
            code = param["id"]["code"]
            if code in (8806, 8807, 8826, 8827):
                param["value"] = param["value"] * self.scale - self.origin[code % 2]
                param["unit"] = "metre"
        return CRS.from_json_dict(doc)


def shapefile(path, spec):
    """Read ordinary SHP/DBF pairs without requiring a second GDAL distribution."""
    prj = path.with_suffix(".prj")
    crs = spec.get("crs") or CRS.from_wkt(prj.read_text())
    encoding = spec.get("encoding", "utf-8")
    with path.open("rb") as shp, path.with_suffix(".dbf").open("rb") as dbf:
        count, start, stride = struct.unpack_from("<IHH", dbf.read(32), 4)
        fields = []
        for _ in range((start - 33) // 32):
            desc = dbf.read(32)
            fields.append((desc[:11].split(b"\0")[0].decode(encoding), desc[16]))
        dbf.seek(start)
        shp.seek(100)
        for _ in range(count):
            row = dbf.read(stride)
            _, words = struct.unpack(">II", shp.read(8))
            data = shp.read(words * 2)
            (kind,) = struct.unpack_from("<i", data)
            if not kind or row.startswith(b"*"):
                continue
            props = {}
            pos = 1
            for name, size in fields:
                props[name] = row[pos : pos + size].decode(encoding).strip()
                pos += size
            if kind % 10 == 1:
                g = Point(struct.unpack_from("<ddd" if kind == 11 else "<dd", data, 4))
            elif kind % 10 in (3, 5):
                n, m = struct.unpack_from("<ii", data, 36)
                parts = np.frombuffer(data, "<i4", n, 44)
                xy = np.frombuffer(data, "<f8", 2 * m, 44 + 4 * n).reshape(-1, 2)
                if kind in (13, 15):
                    z = np.frombuffer(data, "<f8", m, 44 + 4 * n + 16 * m + 16)
                    xy = np.column_stack((xy, z))
                lines = shapely.MultiLineString(np.split(xy, parts[1:]))
                g = shapely.build_area(lines) if kind % 10 == 5 else lines
            elif kind % 10 == 8:
                (n,) = struct.unpack_from("<i", data, 36)
                g = shapely.MultiPoint(np.frombuffer(data, "<f8", 2 * n, 40).reshape(-1, 2))
            else:
                raise ValueError(f"unsupported SHP shape type {kind}")
            yield g, props, crs, None


def vectors(path, spec):
    suffix = path.suffix.lower()
    crs = spec.get("crs")
    if suffix == ".shp":
        yield from shapefile(path, spec)
    elif suffix == ".gdb":
        try:
            from pyogrio.raw import read
        except ImportError as exc:
            raise ValueError("FGDB requires pyogrio with OpenFileGDB or export to SHP/GeoJSON first") from exc
        meta, _, geometries, arrays = read(path, layer=spec["layer"])
        for i, data in enumerate(geometries):
            if data:
                attrs = {k: v[i] for k, v in zip(meta["fields"], arrays)}
                yield shapely.from_wkb(data), attrs, crs or meta["crs"], None
    elif suffix == ".csv":
        with path.open(encoding=spec.get("encoding", "utf-8-sig"), newline="") as stream:
            for row in csv.DictReader(stream):
                p = {k.lower(): v for k, v in row.items()}
                if p.get("wkt") or p.get("the_geom"):
                    g = shapely.from_wkt(p.get("wkt") or p["the_geom"])
                elif "longitude" in p or "lon" in p:
                    g = Point(float(p.get("longitude", p.get("lon"))), float(p.get("latitude", p.get("lat"))))
                else:
                    if not crs:
                        raise ValueError(f"{path}: specify crs for x,y CSV")
                    g = Point(float(p["x"]), float(p["y"]))
                yield g, p, crs or "EPSG:4326", None
    else:
        doc = json.loads(path.read_bytes())
        if not isinstance(doc, dict) or doc.get("type") not in ("Feature", "FeatureCollection"):
            return  # Query response or other metadata.
        crs = crs or (doc.get("crs") or {}).get("properties", {}).get("name") or "EPSG:4326"
        rows = doc.get("features", [doc])
        if spec.get("socrata_id") and len(rows) >= 50000:
            raise ValueError(f"{path}: subdivide the 50000-row export")
        for f in rows:
            if f.get("geometry"):
                yield shape(f["geometry"]), f.get("properties") or {}, crs, f.get("id")


def lidar(path, spec, frame, corridor, out):
    import laspy

    out.mkdir(exist_ok=True)
    count = 0
    with laspy.open(path) as stream:
        crs = spec.get("crs") or stream.header.parse_crs()
        if not crs:
            raise ValueError(f"{path}: missing LAS CRS")
        for i, a in enumerate(stream.chunk_iterator(500000)):
            xyz = frame.xyz(np.column_stack((a.x, a.y, a.z)), crs, spec.get("z_unit"))
            keep = shapely.intersects_xy(corridor, *xyz[:, :2].T)
            keep &= ~(np.asarray(a.withheld, bool) | np.asarray(a.synthetic, bool))
            if not keep.any():
                continue
            data = dict(points=xyz[keep], classification=np.asarray(a.classification)[keep])
            if hasattr(a, "red"):
                data["rgb"] = np.column_stack((a.red, a.green, a.blue))[keep]
            np.savez_compressed(out / f"{path.name}-{i}.npz", **data)
            count += int(keep.sum())
    return count


def ortho(paths, frame, bounds, out):
    """Windowed mosaic in the same local CRS as the vector layers."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.merge import merge
    from rasterio.vrt import WarpedVRT

    with ExitStack() as stack:
        layers = []
        target = frame.local_crs().to_wkt()
        for path in paths:
            src = stack.enter_context(rasterio.open(path))
            if src.count < 3 or src.dtypes[:3] != ("uint8",) * 3 or not src.crs:
                raise ValueError(f"{path}: expected georeferenced 8-bit RGB")
            layers.append(
                stack.enter_context(
                    WarpedVRT(src, crs=target, resampling=Resampling.bilinear, add_alpha=src.count == 3)
                )
            )
        left, bottom, right, top = bounds
        limits = (
            max(left, min(s.bounds.left for s in layers)),
            max(bottom, min(s.bounds.bottom for s in layers)),
            min(right, max(s.bounds.right for s in layers)),
            min(top, max(s.bounds.top for s in layers)),
        )
        if limits[0] >= limits[2] or limits[1] >= limits[3]:
            raise ValueError("no orthophoto overlap")
        merge(
            layers,
            indexes=[1, 2, 3],
            bounds=limits,
            dst_path=out,
            mem_limit=64,
            dst_kwds=dict(
                driver="GTiff",
                tiled=True,
                blockxsize=256,
                blockysize=256,
                compress="deflate",
                BIGTIFF="IF_SAFER",
            ),
        )


def citygml(stream, spec, frame, corridor, out):
    """Stream expanded polygon rings, retaining vertical walls and interior rings."""
    default = None
    stack = []
    count = 0
    with out.open("wb") as dest:
        dest.write(b'<CityModel xmlns:gml="http://www.opengis.net/gml">\n')
        for event, elem in ET.iterparse(stream, events=("start", "end")):
            tag = elem.tag.split("}")[-1]
            if event == "start":
                if tag == "Envelope":
                    default = elem.get("srsName", default)
                if tag in ("surfaceMember", "polygonMember") and elem.get(
                    "{http://www.w3.org/1999/xlink}href"
                ):
                    raise ValueError("expand CityGML surface references first")
                stack.append(elem.get("srsName") or (stack[-1] if stack else None))
                continue
            inherited = stack.pop()
            crs = spec.get("crs") or inherited or default
            if tag == "Polygon":
                if not crs:
                    raise ValueError("CityGML needs srsName or explicit crs")
                rings = []
                for ring in elem.findall(".//{*}LinearRing"):
                    nodes = ring.findall("{*}posList") or ring.findall("{*}pos")
                    if not nodes or any(n.get("srsDimension", "3") != "3" for n in nodes):
                        raise ValueError("expected expanded 3D CityGML rings")
                    a = np.asarray(" ".join(n.text for n in nodes).split(), float).reshape(-1, 3)
                    rings.append(frame.xyz(a, crs, spec.get("z_unit")))
                if not rings:
                    raise ValueError("empty or unexpanded CityGML polygon")
                xy = rings[0][:, :2]
                if corridor.intersects(shapely.box(*xy.min(0), *xy.max(0))):
                    polygon = ET.Element("gml:Polygon")
                    for j, a in enumerate(rings):
                        side = ET.SubElement(polygon, "gml:interior" if j else "gml:exterior")
                        ring = ET.SubElement(side, "gml:LinearRing")
                        ET.SubElement(ring, "gml:posList").text = " ".join(map(str, a.ravel().tolist()))
                    dest.write(ET.tostring(polygon) + b"\n")
                    count += 1
                elem.clear()
            elif tag == "cityObjectMember":
                elem.clear()
        dest.write(b"</CityModel>\n")
    if not count:
        out.unlink()
    return count
