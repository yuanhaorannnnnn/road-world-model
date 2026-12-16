"""Compare exported rail heads with the construction brief and operator lines.

The first comparison checks the model's own definition of gauge. The second
uses a different layer, whose accuracy and upstream independence are unknown.
A crossing, switch, missing line or overlapping interval is not a zero error.
No geometry engine, training code or raw city data is needed for replay.
"""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from roadworld.district import track_sections as section
from roadworld.district.geometry import primitives

from .diagnostics import residual


def _segments(records):
    """Subdivide long spans for the spatial index without moving any line."""
    if not records:
        return np.empty((0, 2, 2))
    strips = []
    for record in records:
        a = np.asarray(record["xy"], float)
        if a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or not np.isfinite(a).all():
            raise ValueError("Invalid operator reference")
        strips.append(np.stack([a[:-1], a[1:]], axis=1))
    edges = np.concatenate(strips)
    d = edges[:, 1] - edges[:, 0]
    counts = np.ceil(np.linalg.norm(d, axis=1) / 2).astype(int)
    if counts.sum() > 1_000_000 or np.any(counts < 0):
        raise ValueError("Unsupported reference extent")
    i = np.repeat(np.arange(len(counts)), counts)
    k = np.arange(len(i)) - np.repeat(np.cumsum(counts) - counts, counts)
    scale = np.stack((k, k + 1), axis=1) / counts[i, None]
    return edges[i, :1] + scale[:, :, None] * d[i, None]


def crossings(centre, normal, survey, *, axes=False):
    """Intersect ±1 m sections with all candidate lines, independent of gauge.

    Return the distance only for a unique intersection on a side. Count
    distinct crossings at the millimetre resolution of the original XY files.
    Collinear overlap is represented by two hits, never by a point in its middle.
    """
    n = len(centre)
    values = np.full((n, 2), np.nan)
    count = np.zeros((n, 2), int)
    if axes:
        values, count = values[:, 0], count[:, 0]
    spans = _segments(survey)
    if not len(spans) or not n:
        return values, count
    radius = section.HALF_CUT
    groups = cKDTree(spans.mean(axis=1)).query_ball_point(centre, radius + 1.000001)
    lengths = np.fromiter(map(len, groups), int)
    if not lengths.any():
        return values, count
    i = np.repeat(np.arange(n), lengths)
    a, b = (
        spans[np.concatenate([g for g in groups if g])].transpose(1, 0, 2) - centre[i]
    )
    d = normal[i]
    tangent = d[:, ::-1] * [-1, 1]
    x, y = (np.einsum("ij,ij->i", q, tangent) for q in (a, b))
    left, right = (np.einsum("ij,ij->i", q, d) for q in (a, b))
    overlap = (np.abs(x) < 1.0e-10) & (np.abs(y) < 1.0e-10)
    valid = ((x <= 0) & (y >= 0) | (x >= 0) & (y <= 0)) & ~overlap
    t = np.divide(x, x - y, where=valid, out=np.zeros_like(x))
    v = left + t * (right - left)
    valid &= np.abs(v) <= radius
    # A line through the centre is an ambiguous match on both sides.
    lateral = np.rint(1000 * v).astype(int)
    if axes:
        hits = np.flatnonzero(valid)
        keys = np.stack([i[hits], lateral[hits]], axis=1)
        ids = hits[np.unique(keys, axis=0, return_index=True)[1]]
        count = np.bincount(i[ids], minlength=n)
        values[i[ids]] = v[ids]
        aligned = (
            overlap
            & (np.maximum(left, right) > -radius)
            & (np.minimum(left, right) < radius)
        )
        count[i[aligned]] = np.maximum(2, count[i[aligned]])
        values[count != 1] = np.nan
        return values, count
    for side, sign in enumerate((-1, 1)):
        pick = valid & (lateral * sign > 0)
        if np.any(pick):
            match = np.stack([i[pick], lateral[pick]], axis=1)
            ids = np.flatnonzero(pick)[np.unique(match, axis=0, return_index=True)[1]]
            count[:, side] = np.bincount(i[ids], minlength=n)
            values[i[ids], side] = np.abs(v[ids])
        conflict = (
            overlap
            & (np.maximum(left * sign, right * sign) > 0)
            & (np.minimum(left * sign, right * sign) < radius)
        )
        row = i[conflict | (valid & (lateral == 0))]
        count[row, side] = np.maximum(2, count[row, side])
    values[count != 1] = np.nan
    return values, count


def _elements(blocks, read, label):
    """Discover every primitive so an omitted tile cannot silently disappear."""
    for tile in blocks:
        if "materials" in tile and label not in tile["materials"]:
            continue
        items = [p for p in primitives(read(tile)) if p.label == label]
        if not items:
            if "materials" in tile:
                raise ValueError(f"Missing {label} in inventory")
            continue
        if len(items) > 1:
            raise ValueError(f"Duplicate {label} in tile")
        yield Path(tile["key"]).stem, items[0]


def _head(piece):
    if not len(piece.xyz) or len(piece.xyz) % 4:
        raise ValueError("Invalid rail head primitive")
    v = piece.xyz.astype(float).reshape(-1, 4, 3)
    # Detect two disconnected bands. Only sequential pairs of stations in a
    # single slice of a survey feature may be joined by triangles.
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite rail head")
    return v


def _strip(band, faces):
    i = np.arange(len(band) - 1) * 4
    expected = i[:, None, None] + np.array([[0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3]])
    if not np.array_equal(faces, expected.reshape(-1, 3)):
        raise ValueError("Disconnected running bands")
    a, b = band[:, 1], band[:, 2]
    c = (a + b) * 0.5
    width = np.linalg.norm((b - a)[:, :2], axis=1)
    if np.any(width <= 0):
        raise ValueError("Collapsed rail gauge")
    n = (b - a)[:, :2] / width[:, None]
    if np.any(np.einsum("ij,ij->i", a[:, :2] - band[:, 0, :2], n) <= 0) or np.any(
        np.einsum("ij,ij->i", band[:, 3, :2] - b[:, :2], n) <= 0
    ):
        raise ValueError("Reversed rail head profile")
    return np.column_stack([c, n, width, b[:, 2] - a[:, 2]])


def _field(model, index, read):
    features = {r["key"]: i for i, r in enumerate(index["sources"])}
    if len(features) != len(index["sources"]):
        raise ValueError("Duplicate railway source id")
    chunks = index["ledger"]["chunks"]
    gauge = section.GAUGES
    owners = []
    sequence = defaultdict(list)
    for j, r in enumerate(chunks):
        if (
            r["operator"] not in gauge
            or r["source"] not in features
            or type(r["start"]) is not int
            or type(r["rows"]) is not int
            or r["rows"] < 2
        ):
            raise ValueError("Unknown railway geometry source")
        asset = index["sources"][features[r["source"]]]
        if r["operator"] != asset["operator"] or asset["hidden"]:
            raise ValueError("Track operator or visibility differs from source")
        sequence[r["key"]].append((j, r))
        owners.append(r["operator"])
    for r in index["ledger"]["hidden"]:
        if r["source"] not in features:
            raise ValueError("Unknown covered reference")
        ref = index["sources"][features[r["source"]]]
        if (
            r["operator"] != ref["operator"]
            or r["reason"] not in ("hidden", "portal")
            or ref["hidden"] != (r["reason"] == "hidden")
        ):
            raise ValueError("Invalid omission reason")
    rows = {}
    for key, part in _elements(model["layers"]["ground"], read, "Railhead"):
        band = _head(part)
        offset = face = 0
        for j, r in sequence.pop(key, []):
            if r["start"] != offset:
                raise ValueError("Rail inventory gap")
            end = offset + r["rows"]
            stop = face + (r["rows"] - 1) * 4
            if end > len(band):
                raise ValueError("Incomplete rail inventory")
            values = _strip(
                band[offset:end], part.indices[face:stop].astype(int) - 4 * offset
            )
            rows[j] = np.column_stack(
                [
                    values,
                    np.full((len(values), 2), np.nan),
                    np.zeros((len(values), 2)),
                    np.full(len(values), features[r["source"]]),
                    np.full(len(values), j),
                    np.arange(len(values)),
                    np.zeros(len(values)),
                    np.full(len(values), np.nan),
                ]
            )
            offset, face = end, stop
        if offset != len(band) or face != len(part.indices):
            raise ValueError("Unaccounted rail geometry")
    if sequence or not chunks:
        raise ValueError("Missing rail tiles")
    field = np.concatenate([rows[j] for j in range(len(chunks))])
    return field, np.array(owners)[field[:, 12].astype(int)]


def _summary(sample, records, key, has_reference):
    expected = section.GAUGES[key]
    signed = sample[:, 5] - expected
    result = dict(
        expected_m=expected,
        rows=len(sample),
        features=len(set(r["source"] for r in records)),
        length_m=sum(r["length_m"] for r in records),
        design=residual(signed),
        ambiguous=0,
        unobserved=0,
        matched=0,
        no_reference=0,
        missing_ground=sum(r["missing"] for r in records),
    )
    if not has_reference:
        result["no_reference"] = len(sample)
        return result
    n = sample[:, 9:11]
    candidate = (n == 1).all(axis=1)
    axis = sample[:, 15]
    single = sample[:, 14] == 1
    bracketed = (axis > -sample[:, 7]) & (axis < sample[:, 8])
    # At a switch, each half-cut may contain one rail but they can belong
    # to different tracks. An operator centre line must corroborate the pair.
    observed = candidate & single & bracketed
    multi = (
        (n > 1).any(axis=1) | (sample[:, 14] > 1) | (candidate & single & ~bracketed)
    )
    result["one_each_side"] = int(candidate.sum())
    result["one_each_unconfirmed"] = int((candidate & ~observed).sum())
    result["first_reading"] = residual(
        sample[candidate, 5] - sample[candidate, 7:9].sum(axis=1)
    )
    result["ambiguous"] = int(multi.sum())
    result["matched"] = int(observed.sum())
    result["unobserved"] = len(n) - result["matched"] - result["ambiguous"]
    side = sample[observed, 7:9]
    actual = sample[observed, 5]
    other = next(g for name, g in section.GAUGES.items() if name != key)
    result["reference"] = dict(
        inner_span=residual(actual - side.sum(axis=1)),
        axis_offset=residual(-axis[observed]),
        reference_consistency=residual(
            (side[:, 1] - side[:, 0]) * 0.5 - axis[observed]
        ),
        opposite_span=residual(other - side.sum(axis=1)),
        other_gauge_m=other,
        lateral_midpoint=residual((side[:, 0] - side[:, 1]) * 0.5),
        sides=residual((actual[:, None] * 0.5 - side).ravel()),
        opposite_sides=residual((other * 0.5 - side).ravel()),
    )
    return result


def _binding(index, provenance):
    meta = {
        k: v["sha256"]
        for k, v in provenance.items()
        if k.startswith(("tram", "line-", "ext-")) and k.endswith(".meta.json")
    }
    if (
        not any(k.startswith("line-") for k in meta)
        or index["digests"] != meta
        or index["schema"] != section.INDEX
        or index["ledger"]["schema"] != "roadworld.rail-sections.v1"
    ):
        raise ValueError("Rail source binding has changed")
    if bool(index["operator_lines"]) != any(k.startswith("tramrunning-") for k in meta):
        raise ValueError("Rail comparison lost its source")
    if bool(index["operator_axes"]) != any(k.startswith("tramtrack-") for k in meta):
        raise ValueError("Axis comparison lost its source")
    if bool(index["operator_axes"]) != bool(index["operator_lines"]):
        raise ValueError("Missing second source of track identity")
    if (index["network"] is not None) != any(k.startswith("trampylon-") for k in meta):
        raise ValueError("Missing support network")


def analyse(model, index, read, provenance):
    _binding(index, provenance)
    cells, systems = _field(model, index, read)
    reference = index["operator_lines"]
    tram = systems == "VBZ"
    if reference:
        z, hits = crossings(cells[tram, :2], cells[tram, 3:5], reference)
        cells[tram, 7:9], cells[tram, 9:11] = z, hits
        axis, count = crossings(
            cells[tram, :2], cells[tram, 3:5], index["operator_axes"], axes=True
        )
        cells[tram, 14], cells[tram, 15] = count, axis
    summaries = {}
    for operator in sorted(set(systems.tolist())):
        parts = [r for r in index["ledger"]["chunks"] if r["operator"] == operator]
        summaries[operator] = _summary(
            cells[systems == operator],
            parts,
            operator,
            operator == "VBZ" and bool(reference),
        )
    excluded = index["ledger"]["hidden"]
    summary = dict(
        schema=section.SCHEMA,
        columns=section.COLUMNS,
        half_cut_m=section.HALF_CUT,
        rows=len(cells),
        systems=summaries,
        gauges=section.GAUGES,
        omitted={
            k: sum(r["length_m"] for r in excluded if r["reason"] == k)
            for k in ("hidden", "portal")
        },
    )
    if index["network"] is not None:
        summary["overhead"] = _network(model, index["network"], read)
    return summary, cells.astype(section.DTYPE)


def _sha(data):
    return sha256(data).hexdigest()


def _network(model, network, read):
    if network["schema"] != "roadworld.tram-support.v1":
        raise ValueError("Unknown support evidence")
    masts = defaultdict(list)
    for m in network["masts"]:
        masts[m["block"]].append(m)
    locations = []
    heights = []
    floors = []
    for key, part in _elements(model["layers"]["details"], read, "LinePost"):
        values = masts.pop(key, [])
        if not values or len(part.xyz) != len(values) * 24:
            raise ValueError("Incomplete VBZ pole set")
        # Ring vertices alternate between bottom and top of the tapered body.
        poles = part.xyz.astype(float).reshape(-1, 12, 2, 3).mean(axis=1)
        for (base, top), row in zip(poles, values, strict=True):
            limits = [row["base"], row["base"][:2] + [row["top"]]]
            bound = np.spacing(np.maximum(1.0, np.abs(limits)).astype(np.float32))
            if (
                not np.isfinite([base, top]).all()
                or (np.abs(np.array([base, top]) - limits) > 2 * bound).any()
            ):
                raise ValueError("Geometry no longer represents this survey position")
            locations.append(np.linalg.norm(base[:2] - row["base"][:2]))
            if row["nominal_high"] is not None:
                heights.append(top[2] - row["nominal_high"])
            if row["nominal_low"] is not None and row["ground"] is not None:
                floors.append(row["ground"] - row["nominal_low"])
    if masts:
        raise ValueError("Missing support geometry")
    result = dict(
        placed=len(locations),
        linked=sum(bool(m["reuse"]) for m in network["masts"]),
        local_layout=residual(locations),
        registered_top=residual(heights),
        ground_minus_registered_base=residual(floors),
        counts=network["counts"],
    )
    for label, tag in (("Conductor", "copper"), ("Span", "span")):
        entries = defaultdict(list)
        for r in network["lines"]:
            if r.get("component") == label:
                entries[r["block"]].append(r)
        total = 0
        length = []
        for key, prim in _elements(model["layers"]["details"], read, label):
            if len(prim.xyz) % 10:
                raise ValueError("Missing wire vertex")
            edges = prim.xyz.astype(float).reshape(-1, 5, 2, 3).mean(axis=1)
            offset = 0
            for item in entries.pop(key, []):
                qty = item["segments"]
                chain = edges[offset : offset + qty]
                if (
                    type(qty) is not int
                    or qty <= 0
                    or len(chain) != qty
                    or not np.isfinite(chain).all()
                ):
                    raise ValueError("Invalid contact wire")
                if len(chain) > 1:
                    delta = np.abs(chain[1:, 0] - chain[:-1, 1])
                    bound = np.spacing(
                        np.maximum(1.0, np.abs(chain[1:, 0])).astype(np.float32)
                    )
                    if (delta > 2 * bound).any():
                        raise ValueError("Disconnected wire")
                length.append(
                    np.linalg.norm(chain[:, 1, :2] - chain[:, 0, :2], axis=1).sum()
                )
                offset += qty
            if offset != len(edges):
                raise ValueError("Unaccounted wire segment")
            total += offset
        if (
            entries
            or total != network["counts"][tag + "_segments"]
            or len(length) != network["counts"][tag + "_pieces"]
        ):
            raise ValueError("Missing registered overhead lines")
        result[tag + "_length_m"] = round(float(sum(length)), 4)
    return result


def reference(site, origin, folder, provenance):
    from shapely.geometry import shape
    from shapely.affinity import translate
    import shapely
    from .construction import parts
    from .track_source import alignments

    def local(g):
        return translate(shapely.force_2d(g), -origin[0], -origin[1])

    folder = Path(folder)
    ledger = json.loads((folder / "rail-sections.json").read_bytes())
    sources = [
        dict(key=a.key, operator=a.operator, hidden=a.hidden)
        for a in alignments(site.features("line"), local)
    ]
    network = None
    reference = []
    centres = []
    path = folder / "tram-support.json"
    if path.is_file():
        network = json.loads(path.read_bytes())
        region = local(site.streetscape(56.0)).buffer(1.02)
        shapely.prepare(region)
        for category, group in (("tramrunning", reference), ("tramtrack", centres)):
            for r in site.features(category):
                for geom in parts(local(shape(r["geometry"]))):
                    if not region.intersects(geom):
                        continue
                    if geom.geom_type != "LineString":
                        raise ValueError("Unexpected VBZ line")
                    for piece in parts(geom.intersection(region)):
                        if piece.geom_type == "LineString" and piece.length > 0.001:
                            group.append(
                                dict(
                                    key=r["id"],
                                    xy=np.round(np.asarray(piece.coords), 5).tolist(),
                                )
                            )
        check_inputs(network, site, local, origin)
    digests = {
        k: v["sha256"]
        for k, v in provenance.items()
        if k.startswith(("tram", "line-", "ext-")) and k.endswith(".meta.json")
    }
    return dict(
        schema=section.INDEX,
        sources=sources,
        digests=digests,
        ledger=ledger,
        operator_lines=reference,
        operator_axes=centres,
        network=network,
    )


def check_inputs(network, site, local, origin):
    """At packaging time check source object identities and mast XY directly."""
    from shapely.geometry import shape
    from .tram_grid import SUPPORTS, local_height

    sets = {key: {r["id"]: r for r in site.features("tram" + key)} for key in SUPPORTS}
    seen = set()
    for row in network["masts"]:
        r = sets["pylon"].get(row["source"])
        if r is None or r["id"] in seen:
            raise ValueError("Unknown or repeated pole")
        seen.add(r["id"])
        pts = local(shape(r["geometry"]))
        pos = (
            list(pts.geoms[0].coords)[0]
            if pts.geom_type == "MultiPoint"
            else pts.coords[0]
        )
        h = r["properties"]
        if (
            row["base"][:2] != list(pos)
            or row["nominal_low"] != local_height(h["hoehemastuk"], origin[2])
            or row["nominal_high"] != local_height(h["hoehemastok"], origin[2])
        ):
            raise ValueError("Changed VBZ support source")
    for row in network["lines"]:
        kind = row.get("component")
        if kind is None and row.get("reason") == "missing ground":
            if row["source"] not in sets["pylon"]:
                raise ValueError("Unknown omitted pole")
            continue
        if kind not in ("Span", "Conductor"):
            raise ValueError("Invalid wire component")
        key = "span" if kind == "Span" else "copper"
        sources = sets["hook"] if kind == "Conductor" else sets["span"]
        if (
            row["source"] not in sets[key]
            or len(row["height_source"]) != 2
            or any(
                tag is not None and tag not in sources for tag in row["height_source"]
            )
        ):
            raise ValueError("Unexpected wire height source")


def attach(city, folder, doc, site, origin, provenance, read):
    location = Path(folder) / "rail-sections.json"
    if not location.is_file():
        if any("Railhead" in r.get("materials", []) for r in doc["layers"]["ground"]):
            raise ValueError("Missing track reference")
        return []
    ref = reference(site, origin, folder, provenance)
    if not ref["ledger"]["chunks"]:
        return []
    summary, field = analyse(doc, ref, read, provenance)
    data = json.dumps(
        ref, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    files = []
    for name, suffix, raw in (
        ("index", "json", data),
        ("table", "bin", field.tobytes()),
    ):
        key = "survey/track-sections." + suffix
        p = Path(city) / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
        summary[name] = dict(key=key, bytes=len(raw), sha256=_sha(raw))
        files.append(summary[name])
    from .track_sheets import render

    summary["aerial"] = render(city, site, origin, field[:, :2], provenance)
    files.extend(summary["aerial"]["tiles"])
    section.validate(summary)
    doc["proof"]["railway"] = summary
    return files


def audit(doc, read, provenance):
    summary = doc["proof"]["railway"]
    ref = json.loads(read(summary["index"]))
    loaded = section.unpack(summary, read(summary["table"]))
    expected, field = analyse(doc, ref, read, provenance)
    from .track_sheets import check

    check(summary["aerial"], field[:, :2], provenance)
    expected.update(
        index=summary["index"], table=summary["table"], aerial=summary["aerial"]
    )
    if expected != summary or not np.array_equal(loaded, field, equal_nan=True):
        raise ValueError("Track record differs from the delivered geometry")
    return summary
