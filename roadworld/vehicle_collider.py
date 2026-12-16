"""Actor-local collision boxes, in metres. The mesh remains the instance oracle."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .composite import VehicleInstance, driving_vehicles, wheel_layout
from .composite_mesh import roof_height


class Part(NamedTuple):
    center: tuple[float, float, float]
    half_extents: tuple[float, float, float]


def vehicle_parts(instance, *, ego=False):
    """Slice the authored roof at mid-layer heights, above three belt sections."""
    from .physics import CHASSIS_CENTER, CHASSIS_HALF_EXTENTS

    length, width, height = instance.half_extents
    axles, radius, tire, wheel_z, track = wheel_layout(instance)
    offset = CHASSIS_CENTER[2] if ego else 0.
    ground = offset + wheel_z - radius
    span = offset + height - ground
    floor = ground + .113 * span
    if ego:
        floor = max(floor, offset - CHASSIS_HALF_EXTENTS[2])
    parts = []

    def section(left, right, breadth, bottom, top):
        upper = ground + top * span
        parts.append(Part((length * (left + right) / 2, 0., (bottom + upper) / 2),
                          (length * (right - left) / 2, width * breadth, (upper - bottom) / 2)))

    # Side sections follow the outline and rocker of composite_mesh.body_geometry.
    # Tail lamp panel projects .016 past the -.003 bumper overhang.
    section(-1.019, -.895, .90, floor, .671)
    section(-.895, .79, .977, floor, .627)
    section(.79, 1., .888, floor, .537)
    xs = np.linspace(-1., 1., 401)
    crown = roof_height(xs, instance.model)
    for low, high, breadth in ((.627, .744, .797), (.744, .879, .735), (.879, .983, .651)):
        support = xs[crown >= (low + high) / 2]
        section(float(support[0]), float(support[-1]), breadth, ground + low * span, high)
    if not ego:  # Vehicle2 alone owns the ego wheel contact patches.
        for x in axles:
            for side in (-1, 1):
                parts.append(Part((x, side * track / 2, wheel_z), (.82 * radius, tire, .96 * radius)))
    return tuple(parts)


@lru_cache(maxsize=1)
def ego_parts():
    instance, = driving_vehicles(np.eye(4), None, None, include_ego=True)
    return vehicle_parts(instance, ego=True)


def traffic_parts(half_extents, model="saloon"):
    if len(half_extents) != 3 or not all(np.isfinite(x) and x > 0 for x in half_extents):
        raise ValueError("expected three finite positive half extents")
    return vehicle_parts(VehicleInstance(np.eye(4), tuple(half_extents), 0, model=model))
