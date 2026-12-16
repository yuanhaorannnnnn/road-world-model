"""Reproject a registered elevation and retain its actual support mask.

Source and model share an orthographic rectangle. The city mesh contributed
to the model. This comparison explains the construction, not an independent
validation of facade position or of windows hidden in the photographs.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .frontage import masked_pixels, sampling_grid


def _read(f):
    return json.loads(Path(f).read_bytes())


def _write(f, obj):
    f.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def _subjects(building):
    for record in building.get("facades", []):
        yield record
    if "opera" in building:
        item = building["opera"]
        right = np.array(item["axis"])
        corner = np.asarray(item["local_origin_m"]) - 21.2 * right - [0.0, 0.0, 1.8]
        grid = sampling_grid(corner, right, [0.0, 0.0, 1.0], 1060, 640, 0.04, [-11.0, 14.0])
        yield dict(
            address="Opernhaus Zürich",
            profile="opera",
            origin_m=item["local_origin_m"],
            authored=True,
            width_m=item["plan_span_m"][0],
            grid=grid,
            details=dict(
                frontal_bays=item["frontal_bays"],
                portals=item["portals"],
                roof_sections=item["roof_sections"],
                sculpt_sha256=item["sculpt_sha256"],
            ),
        )
    if "glasshouse" in building:
        item = building["glasshouse"]
        yield dict(
            address="Mythenquai 50",
            profile="ripple",
            origin_m=(*item["grid"]["corner_m"][:2], item["grade_m"]),
            authored=True,
            width_m=item["width_m"],
            grid=item["grid"],
            details={k: item[k] for k in ("pitch_m", "spans", "amplitude_estimate_m")},
        )


def _visit(rec, mid, corner, right, up, anchor, width, height):
    """A separate perspective view. Keep the guide marker at its true station."""
    outward = np.cross(right, up)
    if rec["profile"] == "opera":
        zero = mid - 11 * up
        return dict(
            eye=(zero - 13 * right + 42 * outward + 1.7 * up).tolist(),
            target=(zero + 0.5 * right + 7.3 * up).tolist(),
            lens=26.0,
        )
    guide = np.r_[anchor, mid[2]] - mid
    into = float(guide @ outward)
    along = float(guide @ right)
    # In a side street look into the courtyard from just beyond the corner.
    distance = np.clip(max(width * 0.83, height * 1.04), 11.0, 32.0)
    if into < distance * 0.33 and abs(along) > height * 0.4:
        eye = mid + np.sign(along) * right * (0.5 * width + 10.0) + outward * np.clip(into, 2.4, 9.5)
    else:
        eye = (
            mid
            + outward * np.clip(into, 0.6 * distance, 1.06 * distance)
            + right * np.clip(along, -distance * 0.55, distance * 0.55)
        )
    eye[2] = float(rec.get("origin_m", corner)[2]) + min(5.7, max(2.56, height * 0.18))
    return dict(eye=np.round(eye, 6).tolist(), target=np.round(mid, 6).tolist(), lens=24.0)


def project(site, origin, geometry, output, progress=lambda x: None):
    """Write evidence for the current building blocks. All inputs are local."""
    from shapely.geometry import Point
    from .reproject import OrthoProjector
    from .tiles import Tiles

    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    scene = _read(geometry / "architecture.json")
    blocks = _read(geometry / "buildings.json")
    projector = OrthoProjector(Tiles(site, origin))
    sheets = []
    for building in scene:
        for index, rec in enumerate(_subjects(building)):
            group = blocks[building["block"]]
            grid = rec["grid"]
            corner, right, up = [np.array(grid[k], float) for k in ("corner_m", "right", "up")]
            w, h = grid["size"]
            step = grid["spacing_m"]
            rgb, z = projector.project(corner, right, up, (w, h), step, depth=tuple(grid["depth_m"]))
            mask = np.isfinite(z)
            pixels = masked_pixels(rgb, mask)
            raw = sha256(pixels.tobytes()).hexdigest()
            if raw != rec.get("patch_sha256", raw) or not mask.any():
                raise ValueError(f"Elevation changed for {rec['address']}")
            mid = corner + 0.5 * step * (w * right + h * up)
            coord = site.spine.project(Point(mid[:2] + origin[:2]))
            anchor = site.axis.at(coord) - origin[:2]
            identifier = f"b{building['egid']}-{building['id']}-{index + 1}"
            target = output / (identifier + ".png")
            Image.fromarray(pixels).save(target)
            record = dict(
                id=identifier,
                gid=building["id"],
                egid=int(building["egid"]),
                address=rec["address"],
                profile=rec["profile"],
                modelled=True,
                station_m=round(float(coord), 3),
                grid=grid,
                grade_in_grid_m=round(rec["origin_m"][2] - float(corner[2]), 6),
                width_m=rec["width_m"],
                block_key=group["key"],
                block_sha256=group["sha256"],
                occupied=int(mask.sum()),
                samples=int(mask.size),
                pixel_sha256=raw,
                source_sha256=sha256(target.read_bytes()).hexdigest(),
                details=rec["details"],
            )
            if "book_sha256" in rec:
                record.update(book_sha256=rec["book_sha256"], pattern=rec["pattern"])
            record["visit"] = _visit(rec, mid, corner, right, up, anchor, w * step, h * step)
            sheets.append(record)
            progress((identifier, rec["address"], int(mask.sum()), int(mask.size)))
    sheets.sort(key=lambda r: r["station_m"])
    result = dict(
        schema="roadworld.elevation-projection.v1",
        shared_source=True,
        method="municipal-mesh",
        origin=list(origin),
        items=sheets,
    )
    _write(output / "register.json", result)
    return result


def write_comparison(source, models, city, doc, origin):
    """Join only corresponding, freshly fingerprinted blocks and pixel planes."""
    from roadworld.district.geometry import verified

    by_key = {b["key"]: b["sha256"] for b in doc["layers"]["buildings"]}
    inputs = {}
    for name, root in (("register", source), ("models", models)):
        f = root / (name + ".json")
        if f.is_symlink() or not f.is_file():
            raise ValueError("Missing elevation register")
        inputs[name] = f.read_bytes()
    pages = json.loads(inputs["register"])
    figures = json.loads(inputs["models"])
    if (
        not pages["items"]
        or pages["shared_source"] is not True
        or pages["origin"] != list(origin)
        or pages["method"] != "municipal-mesh"
        or pages["schema"] != "roadworld.elevation-projection.v1"
        or sha256(inputs["register"]).hexdigest() != figures["register_sha256"]
    ):
        raise ValueError("Mismatched elevation set")
    rows = pages["items"]
    seen = set()
    extra = []
    destination = city / "elevations"
    destination.mkdir()
    for record in rows:
        key = record["id"]
        if key in seen or not (key.isascii() and key.replace("-", "").isalnum()):
            raise ValueError("Invalid elevation key")
        seen.add(key)
        model = figures["models"][key]
        if (
            by_key.get(record["block_key"]) != record["block_sha256"]
            or model["block_sha256"] != record["block_sha256"]
            or model["grid"] != record["grid"]
            or len(model["corner_error_px"]) != 4
            or not all(0.0 <= n <= 0.01 for n in model["corner_error_px"])
        ):
            raise ValueError("Stale elevation or incompatible framing")
        record["corner_error_px"] = model["corner_error_px"]
        record["sun_deg"] = model["sun_deg"]
        for group, root, digest in (
            ("projection", source, record.pop("source_sha256")),
            ("illustration", models, model["sha256"]),
        ):
            path = root / (key + ".png")
            if path.is_symlink() or not path.is_file():
                raise ValueError("Missing elevation")
            asset = dict(key=key + ".png", sha256=digest, bytes=path.stat().st_size)
            raw = verified(root, asset)
            filename = key + "-" + group + ".png"
            asset["key"] = "elevations/" + filename
            (destination / filename).write_bytes(raw)
            record[group] = asset
            extra.append(asset)
    if set(figures["models"]) != seen:
        raise ValueError("Unexpected additional elevation")
    pages["render"] = figures["render"]
    for name, data in inputs.items():
        filename = name + ".json"
        asset = dict(key="elevations/" + filename, sha256=sha256(data).hexdigest(), bytes=len(data))
        (destination / filename).write_bytes(data)
        pages[name] = asset
        extra.append(asset)
    return pages, extra
