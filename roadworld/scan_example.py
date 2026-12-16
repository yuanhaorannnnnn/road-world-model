"""A deterministic stimulus for simulator feedback tests, not a driving system.

The eight-ring preview has a virtual origin 1.95 m above the simulated body.
This deliberately minimal example reads *only* delivered range geometry, with
no use of object IDs, recorded positions or simulation time in its decision.
"""

import math

from .protocol import VehicleControl

THROTTLE = 0.46
BRAKE = 0.75
LIMIT_M = 5.75


def nearest_hit(scan):
    if scan is None:
        return None
    candidates = []
    for i, (state, r, a, e) in enumerate(
        zip(scan["status"], scan["ranges_m"], scan["azimuth_rad"], scan["elevation_rad"], strict=True)
    ):
        if state != "hit" or r is None:
            continue
        horizontal = r * math.cos(e)
        x, y, z = horizontal * math.cos(a), horizontal * math.sin(a), 1.95 + r * math.sin(e)
        if x >= 1.5 and abs(y) <= 0.75 and -0.15 <= z <= 1.25:
            candidates.append((x, i))
    return min(candidates, default=None)


def nearest_return(scan):
    hit = nearest_hit(scan)
    return hit[0] if hit is not None else None


def controller():
    braking = False

    def step(observation):
        nonlocal braking
        distance = nearest_return(observation["lidar"])
        if distance is not None and distance <= LIMIT_M:
            braking = True
        return VehicleControl(brake=BRAKE) if braking else VehicleControl(throttle=THROTTLE)

    return step
