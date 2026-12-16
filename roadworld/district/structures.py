"""Surveyed building identities in a material-batched street.

Identity comes from the solid that emitted a triangle range. Never guess the
address from a screen coordinate, the nearest ground point or a parcel hull.
"""

from collections import Counter
from hashlib import sha256
import json
import math
import re


SCHEMA = "roadworld.building-index.v1"
KEY = re.compile("[A-Za-z0-9_-]{1,96}")
DIGEST = re.compile("[a-f0-9]{64}")


def point(value, count=3):
    return (
        isinstance(value, list)
        and len(value) == count
        and all(type(x) in (int, float) and math.isfinite(x) and abs(x) < 1.0e8 for x in value)
    )


def check_cladding(row, measured=None):
    """Never count a colour shared by a solid as another studied elevation."""
    pairs = row.get("continued_finish", [])
    if not isinstance(pairs, list) or len(pairs) > row["rectified"]:
        raise ValueError("Invalid cladding coverage")
    used, source = set(), set()
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2 or not all(
            type(k) is int and k >= 0 for k in pair
        ):
            raise ValueError("Invalid cladding link")
        target, original = pair
        if target in used:
            raise ValueError("Duplicated cladding assignment")
        used.add(target)
        source.add(original)
    if not source:
        return
    if measured is None:
        measured = source
    if used & measured or not source <= measured or len(used | measured) > row["rectified"]:
        raise ValueError("Inferred finish must come from a different wall of the same building")


def validate(doc, add):
    table = doc["structures"]
    if table["schema"] != SCHEMA or not all(
        DIGEST.fullmatch(table[a]) for a in ("geometry_sha256", "views_sha256")
    ):
        raise ValueError("Invalid structure register")
    source = table.get("source")
    if source is not None:
        if not DIGEST.fullmatch(source["sha256"]) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}", source["edition"]
        ):
            raise ValueError("Invalid building dataset")
    items = table["items"]
    if not isinstance(items, list) or not items:
        raise ValueError("Empty building list")
    blocks = {r["key"]: r for layer in ("buildings", "places") for r in doc["layers"].get(layer, [])}
    seen = set()
    totals = Counter()
    studied = {}
    if "elevations" in doc:
        for plane in doc["elevations"]["items"]:
            if plane["profile"] == "drawing":
                studied.setdefault(plane["gid"], set()).add(plane["details"]["wall"])
    for row in items:
        gid = row["id"]
        key = row["block"]
        b = blocks[key]
        if (
            not KEY.fullmatch(gid)
            or gid in seen
            or row["model_sha256"] != b["sha256"]
            or type(row["egid"]) is not int
            or row["egid"] < 0
            or not 0 <= row["survey_m"] <= doc["meta"]["survey_length_m"] + 0.001
            or not point(row["anchor_m"], 2)
            or not point(row["approach_m"], 2)
            or len(row["bounds_m"]) != 2
            or not all(point(v) for v in row["bounds_m"])
            or not isinstance(row["addresses"], list)
            or not all(isinstance(s, str) and s for s in row["addresses"])
        ):
            raise ValueError("Invalid building identity or asset link")
        outline = row["footprint_m"]
        if not isinstance(outline, list) or not outline:
            raise ValueError("Missing building footprint")
        square = 0.0
        for polygon in outline:
            if not isinstance(polygon, list) or not polygon:
                raise ValueError("Empty footprint")
            for idx, ring in enumerate(polygon):
                if not isinstance(ring, list) or len(ring) < 3 or not all(point(q, 2) for q in ring):
                    raise ValueError("Invalid footprint coordinates")
                twice = sum(p[0] * q[1] - p[1] * q[0] for p, q in zip(ring, ring[1:] + ring[:1]))
                square += (-0.5 if idx else 0.5) * abs(twice)
        if not square > 0 or not math.isclose(square, row["area_m2"], rel_tol=0.00013, abs_tol=0.027):
            raise ValueError("Footprint area differs from the building index")
        seen.add(gid)
        counts = (
            "triangles",
            "planes",
            "rectified",
            "opening_candidates",
            "pixels",
            "observed",
            "checked_planes",
        )
        if (
            any(type(row[k]) is not int or row[k] < 0 for k in counts)
            or not row["triangles"]
            or row["observed"] > row["pixels"]
            or row["checked_planes"] > row["rectified"]
            or row["rectified"] > row["planes"]
            or type(row.get("inferred_recesses", 0)) is not int
            or not 0 <= row.get("inferred_recesses", 0) <= row["opening_candidates"]
        ):
            raise ValueError("Invalid building coverage")
        check_cladding(row, studied.get(gid, set()) if "elevations" in doc else None)
        totals[key] += row["triangles"]
        if totals[key] > b["faces"]:
            raise ValueError("Excess building geometry")
        view = row["framing"]
        camera = view["pose"]
        if (
            not point(camera["eye"])
            or not point(camera["target"])
            or not 0.1 < math.dist(camera["eye"], camera["target"]) < 500.0
            or not 5 <= camera["lens"] <= 256.0
            or not 0 <= view["upright"] <= view["visible"] <= view["samples"]
            or not 0 <= view["first"] <= view["samples"]
        ):
            raise ValueError("Invalid building framing")
        registry = row.get("registry")
        if registry is not None and (
            source is None
            or not point(registry["xy_lv95"], 2)
            or not isinstance(registry["kind"], str)
            or any(
                registry[t] is not None and type(registry[t]) is not int
                for t in ("use", "built", "removed", "storeys", "status")
            )
            or not 0 <= row["registry_offset_m"] < 1.0e6
        ):
            raise ValueError("Invalid register match")
        if row.get("whole") and (not key.startswith("landmarks/") or row["triangles"] != b["faces"]):
            raise ValueError("Whole landmark is not an individual building")
    add(table["openings"], ".json")
    if "profiles" in table:
        from .roofline import validate as check_profiles, validate_views

        check_profiles(table["profiles"], items)
        add(table["profiles"], ".bin")
        validate_views(table["profiles"], items, add)


def spans(part):
    last = 0
    rows = part.tags.get("building_spans", [])
    if not isinstance(rows, list):
        raise ValueError("Invalid building spans")
    for span in rows:
        if not isinstance(span, list) or len(span) != 3:
            raise ValueError("Invalid building interval")
        start, end, gid = span
        if (
            type(start) is not int
            or type(end) is not int
            or not last <= start < end <= len(part.indices)
            or not isinstance(gid, str)
            or not KEY.fullmatch(gid)
        ):
            raise ValueError("Building faces overlap or fall outside the primitive")
        last = end
        yield start, end, gid


def ownership(key, parts, records):
    counts = Counter()
    for p in parts:
        for start, stop, gid in spans(p):
            if gid not in records or records[gid]["block"] != key:
                raise ValueError("Building linked to a different street block")
            counts[gid] += stop - start
    return counts


def audit(table, counts, raw):
    """Audit the visible face ownership and local, estimated window boxes."""
    if sha256(raw).hexdigest() != table["openings"]["sha256"]:
        raise ValueError("Changed opening coordinates")
    boxes = json.loads(raw)
    if boxes["schema"] != "roadworld.opening-proposals.v1":
        raise ValueError("Unexpected opening catalogue")
    sheets = boxes["items"]
    if set(sheets) != {q["id"] for q in table["items"] if q["opening_candidates"]}:
        raise ValueError("Opening proposals not linked to the correct solids")
    summary = Counter()
    for row in table["items"]:
        gid = row["id"]
        actual = row["triangles"] if row.get("whole") else counts[gid]
        if actual != row["triangles"]:
            raise ValueError(f"Building {gid} face count disagrees with its solid")
        summary.update(buildings=1, triangles=actual)
        if row.get("registry"):
            summary["registered"] += 1
            if row["registry"]["status"] == 1007:
                summary["removed"] += 1
        if not row["framing"]["visible"]:
            summary["zero_samples"] += 1
        found = 0
        recessed = 0
        walls = set()
        for sheet in sheets.get(gid, []):
            key = sheet["wall_index"]
            if (
                type(key) is not int
                or key < 0
                or key in walls
                or not point(sheet["origin_m"])
                or not DIGEST.fullmatch(sheet["observation_sha256"])
                or not 0 < sheet["step_m"] <= 3.0
                or not point(sheet["shape"], 2)
                or min(sheet["shape"]) < 1
                or len(sheet["axes"]) != 2
                or not all(point(v) for v in sheet["axes"])
            ):
                raise ValueError("Unlocated opening grid")
            walls.add(key)
            u, v = sheet["axes"]
            if (
                max(abs(math.hypot(*u) - 1), abs(math.hypot(*v) - 1), abs(sum(a * b for a, b in zip(u, v))))
                > 1.0e-5
            ):
                raise ValueError("Nonorthogonal opening grid")
            height, width = [z * sheet["step_m"] for z in sheet["shape"]]
            if "inferred_recesses" in row or "setback_mask" in sheet:
                mask = sheet.get("setback_mask")
                if (
                    not isinstance(mask, list)
                    or len(mask) != len(sheet["xzwh_m"])
                    or any(type(v) is not bool for v in mask)
                ):
                    raise ValueError("Incomplete opening setback mask")
                if "inferred_recesses" not in row:
                    raise ValueError("Unregistered opening setbacks")
                recessed += sum(mask)
            for box in sheet["xzwh_m"]:
                if not point(box, 4) or min(box) <= 0:
                    raise ValueError("Invalid opening extent")
                x, z, w, h = box
                if not (w / 2 <= x <= width - w / 2 and h / 2 <= z <= height - h / 2):
                    raise ValueError("Opening outside photograph")
                found += 1
        if "inferred_recesses" in row:
            if type(row["inferred_recesses"]) is not int or recessed != row["inferred_recesses"]:
                raise ValueError("Opening setback totals disagree")
            summary["inferred_recesses"] += recessed
        if found != row["opening_candidates"]:
            raise ValueError("Opening inventory does not match the structure")
        summary.update(openings=found, walls=len(walls), with_candidates=int(found > 0))
    return dict(summary)
