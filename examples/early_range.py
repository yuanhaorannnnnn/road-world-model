"""Trusted alternative for simulator integration tests only.

Use --range-controller examples.early_range:controller with tools.benchmark.
The fixed distance here is an experimental stimulus, not a safe following rule.
"""
from roadworld.scan_example import nearest_return, BRAKE, THROTTLE
from roadworld.protocol import VehicleControl


def controller():
    stopped = False

    def step(observation):
        nonlocal stopped
        nearest = nearest_return(observation["lidar"])
        if nearest is not None and nearest <= 10:
            stopped = True
        return VehicleControl(brake=BRAKE) if stopped else VehicleControl(throttle=THROTTLE)

    return step
