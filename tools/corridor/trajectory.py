"""Turn interpreted plan-view measurements into a smooth reference.

The survey station stays distinct from the travelled distance along a lane.
In complex junctions the reference axes can turn in place. Use manually
identified East/North points for those portions instead of offsetting a cusp.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.ndimage import gaussian_filter1d

from .survey import Axis


class DrivingLine:
    def __init__(self, survey_axis, anchors, *, step=0.25, blur=3.0):
        observations = np.asarray(anchors, dtype=np.float64)
        if observations.ndim != 2 or observations.shape[1] != 4:
            raise ValueError("Expected station, offset, east and north columns")
        station, offset, east, north = observations.T
        if (len(station) < 2 or not np.isfinite(station).all() or station[0] != 0
                or abs(station[-1] - survey_axis.length) > .01 or np.any(np.diff(station) <= 0)):
            raise ValueError("Measurements must cover the complete directed axis in order")
        local = np.isfinite(offset)
        if (np.any(local & (np.isfinite(east) | np.isfinite(north)))
                or np.any(~local & ~(np.isfinite(east) & np.isfinite(north)))
                or not local[0] or not local[-1]):
            raise ValueError("Use either an offset or an absolute point at each station")
        interp = PchipInterpolator(station[local], offset[local])
        # Outside manually traced turns, observe the underlying municipal curve,
        # even if a constant lane offset is specified for hundreds of metres.
        st = np.linspace(0, station[-1], int(np.ceil(station[-1] / step)) + 1)
        seg = np.clip(np.searchsorted(station, st, side="right") - 1, 0, len(station) - 2)
        auto = local[seg] & local[seg+1]
        st = np.union1d(st[auto], station)
        xy = survey_axis.project(st, interp(st), reach=3.5)
        xy[np.searchsorted(st, station[~local])] = np.column_stack([east[~local], north[~local]])
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        use = np.r_[True, np.diff(s) > 1e-5]
        grid = np.linspace(0, s[-1], int(np.ceil(s[-1] / step)) + 1)
        resampled = CubicSpline(s[use], xy[use], bc_type="natural")(grid)
        if blur:
            # Extend the end tangents to avoid losing length near the boundary.
            pad = int(np.ceil(4 * blur / step))
            padded = np.pad(resampled, ((pad,pad), (0,0)), mode="reflect", reflect_type="odd")
            resampled = gaussian_filter1d(padded, blur/step, axis=0)[pad:-pad]
        self.axis = Axis(resampled)
        self.survey_station = np.interp(grid, s[use], st[use])
        if len(self.axis.s) != len(grid):
            raise ValueError("Reference is not strictly progressing")

    def at_survey(self, station):
        return self.axis.at(self.distance(station))

    def distance(self, station):
        return np.interp(station, self.survey_station, self.axis.s)

    def survey(self, distance):
        return np.interp(distance, self.axis.s, self.survey_station)

    def curvature(self):
        direction = np.gradient(self.axis.xy, self.axis.s, axis=0)
        return np.gradient(np.unwrap(np.arctan2(direction[:, 1], direction[:, 0])), self.axis.s)

    @classmethod
    def read(cls, survey_axis, path, **kwargs):
        with Path(path).open("r", encoding="utf8") as f:
            rows = csv.DictReader(f)
            values = [[float(row[k]) if row[k] else np.nan for k in
                       ("station_m", "left_m", "east_m", "north_m")] for row in rows]
        return cls(survey_axis, values, **kwargs)
