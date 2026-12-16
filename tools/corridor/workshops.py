"""Side walls where paint and railway-side hoardings are still legible.

The aerial projection remains on the lower wall. Only its joinery, masonry
and overhang receive geometry. No made-up street art fills the occlusions.
"""

from __future__ import annotations
import numpy as np

from .construction import colour
from .fitout import drain
from .joinery import between, spread
from .orders import archlight


def depot(t, w, h, pattern):
    """The upper dark repeats at 355a are not a row of glass windows."""
    if pattern != "rail" or abs(w - 70.26) > 0.02:
        raise ValueError("The depot frontage no longer fits this wall")
    # Registered image landmarks, with small variations in the rib spacing.
    x = np.array(
        [
            0.46,
            2.43,
            4.64,
            6.51,
            8.82,
            11.24,
            13.44,
            16.02,
            18.44,
            20.81,
            23.01,
            25.48,
            26.80,
            28.40,
            29.83,
            32.03,
            34.38,
            36.87,
            39.18,
            41.71,
            44.02,
            46.49,
            48.97,
            51.33,
            53.64,
            56.17,
            58.48,
            60.79,
            63.21,
            65.63,
            67.85,
            70.022,
        ]
    )
    # The small upward slope follows the municipal eave-to-ridge section.
    t.rect("Stone", w / 2, -0.01, 0.019, w, 0.137, 0.416, "777069")
    cap = h - 2.448
    heights = h - cap - 0.137
    v = spread(0, w, 0.178)
    panels = between(v)
    i = np.arange(len(panels))
    tint = np.array([colour(c) for c in ("997854", "ac865c", "b08e62", "a0774b", "a8865d", "b59366")])
    t.rect(
        "Timber",
        panels,
        -0.043,
        cap + heights * 0.5,
        np.diff(v) - 0.007,
        0.103,
        heights,
        tint[(i * i + 3 * i + i // 19) % len(tint)],
    )
    t.rect("Metal", w / 2, -0.113, cap - 0.038, w, 0.117, 0.089, "86745c")
    # Paired joist, brace and bolted wall plate. Keep the offsets visible
    # even when the model is viewed from the side of the railway.
    t.rect("Timber", x, -0.148, h - 1.359, 0.139, 0.139, 2.016, "6c523b")
    t.rect("Timber", x, -0.388, h - 0.382, 0.152, 1.131, 0.231, "755035")
    t.stroke("Timber", (x, -0.17, h - 1.973), (x, -0.83, h - 0.448), 0.104, "705440", 4, cap=True)
    for delta in (0.766, 1.82, 2.193):
        t.stroke("Iron", (x, -0.231, h - delta), (x, -0.212, h - delta), 0.034, "443f35", 6, cap=True)
    t.panel(
        "Metal",
        (0, -0.981, h - 0.097),
        (w, -0.981, h - 0.097),
        (w, 0.298, h + 0.105),
        (0, 0.298, h + 0.105),
        "98948c",
    )
    t.rect("Timber", w / 2, -0.883, h - 0.218, w + 0.123, 0.192, 0.213, "756145")
    t.stroke(
        "Metal", (-0.13, -1.037, h - 0.182), (w + 0.133, -1.037, h - 0.182), 0.098, "767970", 12, cap=True
    )
    # Three downpipes on the measured panel divisions.
    for pole in (15.14, 35.11, 55.07):
        drain(t, pole, -0.229, h - 0.051)
        t.stroke("Metal", (pole, -0.364, h - 0.312), (pole, -1.038, h - 0.186), 0.063, "655e54", 9)
    # Only use the one clearly readable word. No assumed corporate mark.
    t.rect("Timber", 13.576, -0.254, h - 1.111, 10.073, 0.081, 1.023, "28435c")
    t.rect("Metal", 18.064, -0.281, h - 1.112, 4.751, 0.078, 1.009, "3e4645")
    t.letters("DECKEN", 18.064, -0.339, h - 1.111, 0.664, tracking=1.034, color="c1c4ae", weight=0.054)
    return dict(
        type="rail depot",
        interpreted_joists=len(x),
        projected_wall=True,
        upper_band_m=round(heights, 3),
        signage="partial",
    )


def painted(t, w, h, pattern):
    """Brick mill returns, stopping the new work clear of the painted areas."""
    n, style = pattern.split("/")
    n = int(n)
    wall = "a2462e"
    grey = "786454"
    t.rect("Stone", w / 2, -0.042, 0.062, w, 0.189, 0.399, "71665a")
    u = np.linspace(0.113, w - 0.113, n + 1)
    x, inner = between(u), np.diff(u) - 0.244
    t.rect("Tile", w / 2, -0.069, h - 0.186, w, 0.242, 0.334, wall)
    t.rect("Metal", w / 2, -0.112, h - 0.019, w + 0.095, 0.352, 0.089, grey)
    t.rect("Tile", u, -0.083, h / 2, 0.228, 0.182, h - 0.231, "8f3c30")
    t.rect("Tile", u, -0.096, h - 0.589, 0.526, 0.208, 0.503, "aa4b32")
    t.rect("Metal", u, -0.127, 0.516, 0.322, 0.217, 0.683, "7e655b")
    if style == "lantern":
        t.rect("Tile", w / 2, -0.031, h - 1.197, w, 0.104, 1.936, wall)
        t.rect("Tile", w / 2, -0.128, h - 2.316, w, 0.296, 0.173, "81301f")
        t.rect("Stone", w / 2, -0.159, h - 2.163, w, 0.337, 0.167, "99765a")
        for j, v in enumerate(x):
            width = inner[j] - 0.272
            t.bay(
                v,
                -0.063,
                h - 1.243,
                width,
                1.621,
                mullions=max(1, round(width / 0.674) - 1),
                glass="374550" if j % 2 else "4f5b5d",
                trim="492f2b",
                rail=0.502,
                sill=False,
            )
            t.rect("Trim", v, -0.194, h - 1.25, 0.109, 0.133, 1.707, "a9947c")
    elif style == "arch":
        for j, v in enumerate(x):
            archlight(
                t,
                v,
                -0.065,
                0.5 if j else 0.17,
                h - 1.146,
                min(inner[j] - 0.559, 2.062),
                tint="433536",
                stone="98442d",
                bars=2,
            )
        t.rect("Tile", w / 2, -0.116, h - 0.942, w, 0.274, 0.257, wall)
    elif style == "entrance":
        for j, v in enumerate(x):
            if j == 0 or j == n - 1:
                continue
            t.bay(
                v,
                -0.082,
                1.77,
                inner[j] * 0.81,
                3.504,
                mullions=2,
                rail=0.687,
                glass="383536",
                trim="563428",
                sill=False,
            )
            t.rect("Metal", v, -0.393, 3.585, inner[j] + 0.397, 0.811, 0.139, "725246")
    else:
        raise ValueError("Unexpected courtyard style")
    drain(t, w - 0.093, -0.317, h)
    return dict(type="painted lower wall", style=style, fields=n, projected_wall=True)
