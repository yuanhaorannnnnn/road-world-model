"""Cross-check the source register, Blender receipts and decoded pixels.

This checks reproducibility of the comparison, not how well an observer
can see an actual window. A finite projection can also contain a tree.
"""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json

import numpy as np
from PIL import Image

from roadworld.district.elevations import SCHEMA
from roadworld.district.drawings import validate as check_drawing


def _decode(raw, size):
    if raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[24:26] != b"\x08\x06":
        raise ValueError("Expected 8-bit RGBA elevation PNG")
    with Image.open(BytesIO(raw), formats=("PNG",)) as im:
        if list(im.size) != size or im.mode != "RGBA" or im.n_frames != 1:
            raise ValueError("Wrong elevation dimensions or image mode")
        return np.array(im)


def audit(book, read):
    """Read is a verifying byte loader. All geometry remains in local metres."""
    inputs = json.loads(read(book["register"]))
    outputs = json.loads(read(book["models"]))
    rows = book["items"]
    if (
        book["schema"] != SCHEMA
        or book["shared_source"] is not True
        or any(inputs[k] != book[k] for k in ("schema", "origin", "shared_source", "method"))
        or len(inputs["items"]) != len(rows)
        or outputs["register_sha256"] != book["register"]["sha256"]
        or outputs["render"] != book["render"]
        or set(outputs["models"]) != {r["id"] for r in rows}
    ):
        raise ValueError("Unmatched source or rendering register")
    scale = book["render"]["scale"]
    occupied = samples = cuts = 0
    for row, source in zip(rows, inputs["items"]):
        entry = outputs["models"][row["id"]]
        expected = {
            k: v
            for k, v in row.items()
            if k not in ("projection", "illustration", "corner_error_px", "sun_deg")
        }
        expected["source_sha256"] = row["projection"]["sha256"]
        if (
            expected != source
            or entry["sha256"] != row["illustration"]["sha256"]
            or any(entry[k] != row[k] for k in ("grid", "block_sha256", "corner_error_px", "sun_deg"))
        ):
            raise ValueError("Elevations have different geometry or framing")
        size = source["grid"]["size"]
        measured = _decode(read(row["projection"]), size)
        mask = measured[:, :, 3]
        known = mask == 255
        cuts += check_drawing(row, known)
        if (
            int(known.sum()) != row["occupied"]
            or mask.size != row["samples"]
            or np.any(measured[~known])
            or sha256(measured.tobytes()).hexdigest() != row["pixel_sha256"]
        ):
            raise ValueError("Unsupported or altered survey pixels")
        rendered = _decode(read(row["illustration"]), [n * scale for n in size])
        if not rendered[:, :, 3].any():
            raise ValueError("Blank elevation render")
        occupied += int(known.sum())
        samples += int(known.size)
    return dict(
        buildings=len({r["gid"] for r in rows}),
        elevations=len(rows),
        authored_cuts=cuts,
        supported_pixels=occupied,
        grid_pixels=samples,
        shared_source=True,
        max_camera_corner_error_px=max(max(r["corner_error_px"]) for r in rows),
        classification="construction evidence, not independent validation",
    )
