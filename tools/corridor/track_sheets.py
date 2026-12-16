"""North-up windows in a common map frame for the track inspector.

Each JPEG is a direct window on a registered national orthoimage. Do not
expand missing imagery with a neighbouring crop or the rendered ground.
"""

from __future__ import annotations

from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from roadworld.scene import file_sha256 as file_digest

STEP = 50
PIXELS = 500
APRON = 19


def cells(xy):
    cells = set()
    for dx, dy in product((-APRON, APRON), repeat=2):
        indices = np.floor((xy + [dx, dy]) / STEP).astype(int)
        cells.update(map(tuple, np.unique(indices, axis=0).tolist()))
    return sorted(cells)


def render(root, site, origin, positions, sources):
    from rasterio.windows import Window
    from PIL import Image

    target = Path(root) / "air"
    target.mkdir(exist_ok=True)
    complete = []
    missing = []
    checked = {}
    with site.photos() as group:
        for i, j in cells(positions):
            x, y = origin[:2] + [i * STEP, (j + 1) * STEP]
            owners = [
                d
                for d in group.files
                if d.bounds.left <= x
                and x + STEP <= d.bounds.right
                and d.bounds.bottom <= y - STEP
                and y <= d.bounds.top
            ]
            if not owners:
                missing.append([i, j])
                continue
            if len(owners) != 1:
                raise ValueError("Overlapping aerial sources")
            dataset = owners[0]
            path = Path(dataset.name)
            if path.name not in checked:
                digest = file_digest(path)
                if sources[path.name]["sha256"] != digest:
                    raise ValueError("Aerial source has changed")
                checked[path.name] = digest
            col, row = ~dataset.transform * (x, y)
            if (
                abs(col - round(col)) > 1.0e-6
                or abs(row - round(row)) > 1.0e-6
                or dataset.res != (STEP / PIXELS, STEP / PIXELS)
                or dataset.transform.b
                or dataset.transform.d
            ):
                raise ValueError("Unexpected aerial pixel frame")
            window = Window(round(col), round(row), PIXELS, PIXELS)
            if not dataset.dataset_mask(window=window).all():
                missing.append([i, j])
                continue
            pixels = dataset.read((1, 2, 3), window=window)
            if pixels.shape != (3, PIXELS, PIXELS):
                raise ValueError("Truncated orthoimage")
            key = f"air/e{i}n{j}.jpg"
            dest = Path(root) / key
            Image.fromarray(pixels.transpose(1, 2, 0)).save(
                dest, quality=93, subsampling=0
            )
            payload = dest.read_bytes()
            complete.append(
                dict(
                    cell=[i, j],
                    source=path.name,
                    key=key,
                    bytes=len(payload),
                    sha256=sha256(payload).hexdigest(),
                )
            )
    return dict(
        step_m=STEP,
        size_px=PIXELS,
        apron_m=APRON,
        tiles=complete,
        missing=missing,
        inputs=checked,
        credit="©swisstopo · SWISSIMAGE",
    )


def check(record, positions, sources):
    """Validate source bindings and coverage, not the accuracy of the imagery."""
    if (
        record["step_m"] != STEP
        or record["size_px"] != PIXELS
        or record["apron_m"] != APRON
    ):
        raise ValueError("Unexpected map scale")
    expected = cells(positions)
    found = list(record["missing"])
    owners = {}
    for tile in record["tiles"]:
        x, y = tile["cell"]
        if tile["key"] != f"air/e{x}n{y}.jpg":
            raise ValueError("Mismatched image cell")
        found.append(tile["cell"])
        owners[tile["source"]] = sources[tile["source"]]["sha256"]
    if sorted(map(tuple, found)) != expected or any(
        record["inputs"].get(k) != v for k, v in owners.items()
    ):
        raise ValueError("Aerial coverage or source mismatch")
