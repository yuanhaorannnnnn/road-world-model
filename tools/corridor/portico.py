"""Inferred joinery and planted edges for the lakeside hotel entrances.

The surveyed street and surrounding buildings stay in their own frames.
Footings intentionally extend into the paving. Keep suspended lights, the
canopy and the opening separate from the wall that carries the survey image.
"""

import numpy as np

from .arbor import topiary
from .construction import colour
from .joinery import between, v3
from .planting import hedge


def steps(t, x, start, end, width, count, landing, tread, shade):
    """Stone nosings with open joints over a closed, stepped core."""
    if count < 1 or width <= 0 or end <= start or landing <= 0 or landing <= count * tread:
        raise ValueError("Invalid entry stair")
    depth = (end - start) / count
    joints = np.linspace(-width * 0.5, width * 0.5, 1 + int(np.ceil(width / 1.1)))
    for i in range(count):
        top = landing - (count - i - 1) * tread
        y = start + (i + 0.5) * depth
        t.rect("Stone", x, y, top * 0.5 - 0.026, width - 0.049, depth + 0.002, top - 0.046, shade)
        t.rect("Trim", x, y - depth * 0.5 + 0.003, top - 0.059, width, 0.008, 0.015, "97897a")
        tone = colour(shade) * (0.971 + 0.107 * ((np.arange(len(joints) - 1) + 3 * i) % 5)[:, None] / 4.0)
        t.rect(
            "Stone",
            x + between(joints),
            y - 0.012,
            top - 0.024,
            np.diff(joints) - 0.004,
            depth + 0.024,
            0.048,
            tone,
        )
        t.rect("Trim", x, y - depth * 0.5 + 0.047, top + 0.001, width - 0.053, 0.019, 0.003, "a3907d")


def _planter(t, x):
    """Wheel-thrown stone urn on a plinth with a fluted waist and clipped privet."""
    y = 11.713
    t.rect("Stone", x, y, 0.458, 0.704, 0.708, 0.48, "978977")
    t.rect("Stone", x, y, 0.674, 0.747, 0.747, 0.057, "c8b598")
    t.turning(
        "Stone",
        x,
        y,
        0.69,
        [
            (0, 0.311),
            (0.058, 0.313),
            (0.071, 0.278),
            (0.115, 0.268),
            (0.164, 0.226),
            (0.236, 0.181),
            (0.302, 0.179),
            (0.359, 0.214),
            (0.374, 0.244),
            (0.401, 0.244),
            (0.458, 0.307),
            (0.516, 0.334),
            (0.732, 0.412),
            (0.822, 0.427),
            (0.846, 0.448),
            (0.893, 0.448),
            (0.921, 0.424),
            (0.912, 0.379),
            (0.84, 0.353),
        ],
        "b5a28a",
        n=36,
    )
    angle = np.arange(24) * (np.pi / 12.0)
    t.stroke(
        "Stone",
        (x + 0.331 * np.cos(angle), y + 0.331 * np.sin(angle), 1.215),
        (x + 0.416 * np.cos(angle), y + 0.416 * np.sin(angle), 1.48),
        0.012,
        "cebaa0",
        5,
        top=0.019,
    )
    t.turning("Mulch", x, y, 1.542, [(0, 0.392), (0.011, 0.01)], "312821", n=28)
    t.stroke("Bark", (x, y, 1.54), (x, y, 1.936), 0.064, "624b31", 9, top=0.042)
    rng = np.random.default_rng(1493 if x > 0 else 1494)
    t.turning(
        "Leaves",
        x,
        y,
        1.713,
        [
            (0, 0.137),
            (0.084, 0.263),
            (0.227, 0.339),
            (0.423, 0.318),
            (0.564, 0.236),
            (0.642, 0.097),
            (0.667, 0.017),
        ],
        "20351b",
        n=24,
    )
    topiary(t.b, t.at(x, y, 2.036), np.array([0.493, 0.489, 0.468]), rng, count=1284)


def _border(t, x):
    width, y = 14.312, 11.143
    t.rect("Stone", x, y, 0.401, width - 0.05, 0.786, 0.576, "776d5a")
    t.rect("Stone", x, y, 0.493, width, 0.884, 0.335, "8f826e")
    length = width / 9.0
    centres = x + np.arange(-4, 5) * length
    tint = colour("b3a590") * np.linspace(0.9, 1.06, 9)[[3, 7, 2, 5, 0, 6, 4, 8, 1], None]
    t.rect("Stone", centres, y - 0.462, 0.51, length - 0.011, 0.059, 0.303, tint)
    t.rect("Trim", centres, y, 0.665, length - 0.006, 0.993, 0.061, "cdbca2")
    t.rect("Mulch", x, y, 0.695, width - 0.11, 0.774, 0.061, "443b2a")
    hedge(
        t, x, y, 0.714, width - 0.118, 0.771, 0.471, 33483 if x > 0 else 33494, tint="2d421d", density=135.0
    )
    for q in (0.2, 0.8):
        t.rect("Iron", centres + (q - 0.5) * length, y - 0.494, 0.428, 0.083, 0.016, 0.024, "584e43")


def landing(t):
    # Preserve room for the seasonal, city-inventoried container. Step
    # placement and widths are estimates. There is no stair survey.
    steps(t, 0.0, 10.76, 11.89, 5.53, 4, 0.833, 0.127, "d5c8b5")
    t.rect("Stone", 0.0, 12.107, 0.404, 5.51, 0.448, 0.85, "baa993")
    t.rect("Rubber", 0.0, 11.819, 0.834, 2.395, 0.831, 0.012, "372e28")
    t.rect("Metal", 0.0, 11.411, 0.842, 2.417, 0.024, 0.018, "bc9b61")
    # Brass handrails, returned ends, mounts, columns and cut joints.
    for sign in (-1, 1):
        x = sign * 2.035
        for y, z in ((10.899, 0.452), (11.732, 0.834)):
            t.stroke("Metal", (x, y, z), (x, y, z + 0.881), 0.0245, "a9976f", 10, cap=True)
            t.turning("Metal", x, y, z, [(0.0, 0.072), (0.022, 0.072), (0.052, 0.032)], "baa274", n=16)
        t.curve(
            "Bright",
            v3(
                x,
                [10.801, 10.801, 10.818, 10.849, 10.89, 11.74, 11.808, 11.83, 11.83],
                [1.222, 1.273, 1.3, 1.319, 1.331, 1.713, 1.711, 1.683, 1.61],
            ),
            0.032,
            "c5a369",
            10,
        )
        _planter(t, sign * 3.19)
        _border(t, sign * 11.168)
        t.turning(
            "Stone",
            sign * 2.36,
            11.849,
            0.822,
            [(0.0, 0.356), (0.163, 0.356), (0.187, 0.33), (0.213, 0.308)],
            "cdbcaa",
            n=24,
        )
        for z in np.linspace(1.522, 3.989, 6):
            r = np.interp(z, [1.52, 4.22], [0.243, 0.191])
            t.turning("Stone", sign * 2.36, 11.849, z, [(0.0, r), (0.016, r + 0.002)], "948473", n=24)
        # Keep the glazing readable from an oblique angle.
        x = sign * 1.422
        t.stroke("Bright", (x, 11.753, 1.421), (x, 11.753, 2.284), 0.022, "d4af69", 8, cap=True)
        for z in (1.482, 2.223):
            t.stroke("Metal", (x, 11.754, z), (x, 11.911, z), 0.025, "967249", 8, cap=True)
        for u in (1.691, 2.937):
            t.rect("Iron", sign * u, 10.524, 4.895, 0.281, 0.271, 0.083, "232723")
            t.turning(
                "Lamp", sign * u, 10.524, 4.83, [(0.0, 0.008), (0.009, 0.069), (0.041, 0.075)], "fff0d9"
            )
    # Soffit with recessed lights above the main steps.
    t.rect("Trim", 0.0, 10.763, 4.998, 7.528, 3.91, 0.068, "333834")
    t.rect("Trim", np.linspace(-3.446, 3.446, 15), 10.82, 4.931, 0.398, 3.746, 0.079, "83796a")
    t.rect("Bright", 0.0, 8.813, 4.931, 7.611, 0.034, 0.025, "b29a69")
