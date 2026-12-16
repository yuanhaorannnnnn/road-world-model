"""Attach reviewed elevations to measured vertical planes.

An address is only a label. Registration requires the original building
identifier, registry ID, orientation and planar extent. Repeat windows and
the depth of details are explicitly marked as interpreted in the receipt.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Survey:
    gid: str
    egid: int
    label: str
    azimuth: float
    width: float
    height: float
    grade: float
    profile: str
    pattern: str

    @classmethod
    def read(cls, row):
        nums = [float(row[name]) for name in ("axis_deg", "width_m", "height_m", "grade_from_bottom_m")]
        if (
            not np.isfinite(nums).all()
            or not -180 <= nums[0] <= 180
            or nums[1] <= 0
            or not 0 <= nums[3] < nums[2]
        ):
            raise ValueError(f"Invalid frontage survey {row['gid']}")
        return cls(row["gid"], int(row["egid"]), row["address"], *nums, row["profile"], row["pattern"])


def sampling_grid(origin, right, up, width, height, spacing, clip):
    return dict(
        corner_m=np.asarray(origin).tolist(),
        right=np.asarray(right).tolist(),
        up=np.asarray(up).tolist(),
        size=[int(width), int(height)],
        spacing_m=float(spacing),
        depth_m=list(clip),
    )


def masked_pixels(pixels, visible):
    # Nearest-on-plane plaster infill used in the display mesh is deliberately
    # excluded here. The alpha channel records the measured support.
    result = np.zeros((*visible.shape, 4), np.uint8)
    result[:, :, :3] = np.where(visible[:, :, None], pixels, 0)
    result[:, :, 3] = visible.astype(np.uint8) * 255
    return result


class Book:
    def __init__(self, path: Path, profiles, *, extras=(), drawings=None):
        self.drawings = drawings
        self.rows = defaultdict(list)
        self.extras = tuple(extras)
        self.profiles = profiles
        self.digest = sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                note = Survey.read(row)
                if note.profile not in profiles:
                    raise ValueError(f"Unknown elevation {note.profile}")
                self.rows[note.gid, note.egid].append(note)

    def decorate(self, builder, building, axes, xyz, pixels, observed, proof, *, corner, spacing, clip):
        entries = self.rows.get((building.key, building.egid))
        if not entries or abs(axes[0, 2]) > 1e-5 or axes[1, 2] < 0.99999:
            return False
        angle = math.degrees(math.atan2(axes[0, 1], axes[0, 0]))
        uv = (xyz - xyz[0]) @ axes.T
        width, height = np.ptp(uv, 0)
        # Tolerances describe rounding of the recorded plane dimensions.
        # They are not alignment acceptance bounds for the simulator.
        options = [
            e
            for e in entries
            if abs((angle - e.azimuth + 180.0) % 360.0 - 180.0) < 0.02
            and max(abs(e.width - width), abs(e.height - height)) < 0.02
        ]
        if not options:
            return False
        if len(options) != 1:
            raise ValueError(f"Ambiguous elevation {building.key}")
        (note,) = options
        bottom = xyz[0] + uv.min(0) @ axes
        from .joinery import Frame

        t = Frame(builder, bottom + [0, 0, note.grade], axes[0])
        summary = self.profiles[note.profile](t, float(width), float(height - note.grade), note.pattern)
        proof.setdefault("facades", []).append(
            dict(
                address=note.label,
                profile=note.profile,
                pattern=note.pattern,
                grid=sampling_grid(corner, *axes, pixels.shape[1], pixels.shape[0], spacing, clip),
                authored=True,
                origin_m=t.o.round(6).tolist(),
                axis_deg=round(angle, 5),
                width_m=round(float(width), 4),
                height_m=round(float(height), 4),
                grade_from_bottom_m=note.grade,
                projected_pixels=int(observed.sum()),
                pixels=int(observed.size),
                patch_sha256=sha256(masked_pixels(pixels, observed).tobytes()).hexdigest(),
                book_sha256=self.digest,
                details=summary,
            )
        )
        return True
