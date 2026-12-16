"""Reproducible state-feedback reference for long, directed urban routes.

This is an experiment controller, not a traffic-rules model. It consumes
vehicle state and a pre-authored metric line, never RGB, future poses or
laser checks. Repeat comparisons keep the physical delay in Session.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .protocol import STEERING_LIMIT_RAD
from .route import ReferenceRoute


@dataclass(frozen=True)
class Progress:
    metres: float
    lateral_m: float
    reference_yaw_rad: float
    target_mps: float


class PathDriver:
    def __init__(self, route: ReferenceRoute, *, end_m=None, cruise_mps=10.0):
        from scipy.ndimage import gaussian_filter1d

        if not 0.5 <= cruise_mps <= 25.0:
            raise ValueError("Invalid experiment speed")
        end = float(route.end if end_m is None else end_m)
        if not route.s[0] < end <= route.end:
            raise ValueError("Experiment end is not on the route")
        self.end = end
        self.route = route
        self.cruise_mps = float(cruise_mps)
        self.s = np.linspace(route.s[0], route.end, max(3, math.ceil(route.end-route.s[0])*2+1))
        step = self.s[1] - self.s[0]
        yaw = np.interp(self.s, route.s, route.heading)
        self.curvature = gaussian_filter1d(np.gradient(yaw, step), 1.3 / step, mode="nearest")
        speed = np.minimum(cruise_mps, np.sqrt(1.65 / np.maximum(abs(self.curvature), 1.e-6)))
        # Preserve a continuous deceleration envelope approaching corners.
        for i in range(len(speed)-2, -1, -1):
            speed[i] = min(speed[i], math.sqrt(speed[i+1]**2 + 2 * 1.6 * step))
        self.speed = speed

    def measure(self, position):
        foot = self.route.project(position)
        if foot is None:
            # Keep the signed overshoot visible when decelerating beyond the
            # last station. Do not map a distant, ambiguous point to the end.
            for i, side in ((-1, 1), (0, -1)):
                dx, dy = np.asarray(position[:2]) - self.route.xy[i]
                heading = float(self.route.heading[i])
                c, s = math.cos(heading), math.sin(heading)
                along, left = dx*c + dy*s, -dx*s + dy*c
                if side * along >= -1.e-4 and abs(left) < 6 and abs(along) < 12:
                    station = float(self.route.s[i] + along)
                    break
            else:
                raise ValueError("No unique projection on the reference")
        else:
            station, left, heading = foot.station, foot.offset, foot.heading
        target = min(
            float(np.interp(station, self.s, self.speed)),
            math.sqrt(2 * 1.45 * max(0., self.end - station)),
        )
        return Progress(float(station), float(left), float(heading), float(target))

    def drive(self, vehicle, progress=None):
        p = progress or self.measure(vehicle["position"])
        x, y, z, w = vehicle["orientation"]
        yaw = math.atan2(2*(x*y + z*w), w*w+x*x-y*y-z*z)
        speed = vehicle["bus"]["longitudinal_speed_mps"]
        rate = vehicle["bus"]["yaw_rate_rad_s"]
        # The controlled point is the chassis origin. The rear axle is 1.59 m
        # behind it, and the reference Vehicle2 wheelbase is 2.86 m.
        k = float(np.interp(p.metres + max(0., speed)*.12, self.s, self.curvature))
        heading = math.remainder(p.reference_yaw_rad - math.atan(1.59*k) - yaw, math.tau)
        steer = (math.atan(2.86*k) + .98*heading - .176*p.lateral_m
                 + .053 * (k*speed-rate))
        limit = min(.42, STEERING_LIMIT_RAD)
        delta = p.target_mps - speed
        throttle = min(.62, max(0., delta * .33))
        brake = min(.59, max(0., -delta * .18))
        if p.metres >= self.end:
            throttle = 0.
            brake = max(.4, brake)
        return dict(steering_rad=float(max(-limit, min(limit, steer))),
                    throttle=float(throttle), brake=float(brake))
