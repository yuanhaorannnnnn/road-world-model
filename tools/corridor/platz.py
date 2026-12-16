"""The Sechseläutenplatz paving as a metric, deterministic construction.

The municipal parcel and tree positions constrain the site. Stone dimensions
and joints come from the city's construction note and the events handbook.
Course order, end cuts, gravel islands and individual tints are interpreted.
"""

from __future__ import annotations

from functools import cached_property
import numpy as np
import shapely

from .construction import colour, coord, tessellate
from .joinery import Frame


# Frame of the middle bay of the historic building, measured on plane 194.
# +x follows the paving courses, +y points into the building.
CENTRE = (196.690089896, 630.80608931, 8.0)
FRONT = (-0.892173186051, -0.451693486882, 0.0)
JOINT = 0.005
# Approximate unpaved margins from SWISSIMAGE and the tree inventory.
GROVES = (
    (-4.0, -151.0, 11.73, 10.13, -23.0),
    (31.9, -142.2, 8.24, 12.83, -32.0),
    (-19.0, -130.7, 4.65, 6.87, -24.0),
    (-26.8, -82.5, 9.73, 13.77, -24.0),
    (39.8, -66.9, 10.07, 12.7, -20.0),
)


def courses():
    """Emit slightly offset runs in the two documented cross sections."""
    rng = np.random.default_rng(202409)
    end = -174.0
    while end < 0.0:
        width = rng.choice([0.1, 0.13])
        edge = np.cumsum(rng.integers(50, 131, 192) * 0.01 + JOINT) + rng.uniform(-72.0, -70.0)
        left = edge[:-1]
        right = edge[1:] - JOINT
        low = np.full(len(left), end)
        high = low + width
        yield np.stack(
            [np.stack([x, y], axis=1) for x, y in ((left, low), (right, low), (right, high), (left, high))],
            axis=1,
        )
        end += width + JOINT


class Parvis:
    def __init__(self, parcel, field):
        self.frame = Frame(None, CENTRE, FRONT)
        self.parcel = parcel
        self.field = field
        patches = []
        phase = np.linspace(0.0, 2.0 * np.pi, 69)
        for x, y, w, h, ang in GROVES:
            f = self.frame.move(x, y, 0.0, ang)
            points = f.at(w * np.cos(phase), h * np.sin(phase), 0.0)[:, :2]
            patches.append(shapely.Polygon(points))
        self.gravel = shapely.intersection(shapely.union_all(patches), parcel, grid_size=0.001)
        self.hardscape = shapely.difference(parcel, self.gravel, grid_size=0.001)
        shapely.prepare(self.hardscape)

    def apron_grade(self, xy, land):
        # The DTM interpolates across steps. Draw its interpolated slope
        # below the stair model, matching the smooth square at its foot.
        # This is a pedestrian surface. No tire-contact data is changed.
        local = (xy - self.frame.o[:2]) @ self.frame.axes[:2, :2].T
        x, y = local[..., 0], local[..., 1]
        fade = np.minimum(np.minimum(25.81 - abs(x), y + 17.0), 3.36 - y)
        blend = np.clip(fade * 0.73, 0.0, 1.0)
        result = land + blend * (np.minimum(land, self.frame.o[2] - 0.021 - 0.0074 * x) - land)
        # Survey returns above the cafe roof must not produce an earth
        # mound in the shopfronts below. Interpolate from the open square.
        apron = np.minimum(np.minimum(x - 22.7, 45.0 - x), np.minimum(y + 10.0, 4.0 - y))
        return result + np.clip(apron * 0.57, 0.0, 1.0) * (
            np.minimum(result, self.frame.o[2] - 0.387) - result
        )

    @cached_property
    def stones(self):
        row = np.concatenate(list(courses()), axis=0)
        corners = row @ self.frame.axes[:2, :2] + self.frame.o[:2]
        keep = shapely.intersects_xy(self.hardscape, corners[:, :, 0], corners[:, :, 1]).all(axis=1)
        corners = corners[keep]
        centre = corners.mean(axis=1)
        z = self.apron_grade(corners, self.field.land(corners)) + 0.093
        if not np.isfinite(z).all():
            raise ValueError("Missing plaza grade")
        xyz = np.concatenate([corners, z[:, :, None]], axis=2)
        rng = np.random.default_rng(144)
        rgb = np.array(
            [colour(c) for c in ("989894", "a39f96", "969794", "a59f9b", "8d8f8e", "9ba0a0", "878788")]
        )
        tint = rgb[rng.integers(0, len(rgb), len(xyz))]
        grain = np.clip(rng.normal(1, 0.092, (len(xyz), 1)), 0.761, 1.29)
        return centre, xyz, tint * grain

    def paving(self, builder, box):
        if not self.parcel.intersects(box):
            return
        # Select by centre, not fragment. Crossing a streaming boundary
        # does not split a slab or change the pseudo-random bond.
        p, xyz, tint = self.stones
        x, y, u, v = box.bounds
        mask = (x <= p[:, 0]) & (p[:, 0] < u) & (y <= p[:, 1]) & (p[:, 1] < v)
        builder.panel("Paving", xyz[mask], tint[mask])
        for area, rise, dye, material in (
            (self.gravel, 0.063, "b2aa91", "Gravel"),
            (self.hardscape, 0.079, "747775", "Paving"),
        ):
            clip = shapely.intersection(box, area, grid_size=0.001)
            if clip.is_empty:
                continue
            xy = tessellate(clip, cell=1.4).reshape(-1, 2)
            if not len(xy):
                continue
            builder.triangles(
                material, coord(xy, self.apron_grade(xy, self.field.land(xy)) + rise), dye, smooth=True
            )
