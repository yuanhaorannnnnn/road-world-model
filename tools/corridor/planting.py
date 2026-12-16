"""Low vegetation. All dimensions in final world metres.

Shade in the centre of a dense hedge is modelled with a stepped solid.
Small cutout sprays break up the outline. They share the same batch as
the planted canopies, and carry no building identity or collision data.
"""

from __future__ import annotations
import numpy as np
from .construction import colour, unit, UP
from .joinery import between


def sprays(builder, centres, out, lengths, widths, normal, tint, rng):
    count = len(centres)
    if not count:
        return
    delta = unit(np.cross(out, normal))
    tag = rng.integers(0, 4, count)
    shape = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    quad = np.stack(
        [centres + out * lengths * (0.5 - v) + delta * widths * (u - 0.5) for u, v in shape], axis=1
    )
    uv = (0.004 + 0.992 * shape[None] + np.stack([tag % 2, tag // 2], 1)[:, None]) * 0.5
    rgba = np.column_stack([np.clip(np.rint(tint * 255.0), 0, 255), np.full(count, 255)])
    builder.sprays.append(
        (quad.reshape(-1, 3), uv.reshape(-1, 2), np.repeat(rgba, 4, axis=0), np.repeat(normal, 4, axis=0))
    )


def hedge(t, x, y, z, length, depth, rise, seed, *, tint="3c5526", density=30.0):
    """Root at centre in plan and on the substrate in Z, approximate trimmed box."""
    if min(length, depth, rise, density) <= 0.0:
        raise ValueError("Positive planting dimensions required")
    rng = np.random.default_rng(seed)
    sides = max(2, int(np.ceil(length / 0.381)))
    edges = np.linspace(-length / 2, length / 2, sides + 1)
    breaks = rng.normal(0.0, 0.053, sides)
    xs = x + between(edges)
    height = rise * (0.936 + breaks)
    spread = depth * rng.uniform(0.798, 0.94, sides)
    shade = colour(tint) * rng.uniform(0.81, 1.18, (sides, 1))
    t.rect("Leaves", xs, y, z + 0.491 * height, length / sides + 0.015, spread, height, shade)
    n = int(round(length * (2 * rise + depth) * density))
    a, b, c = rng.uniform(0.0, 1.0, (3, n))
    u = length * (a - 0.5)
    v = b * 2 - 1
    k = np.minimum(sides - 1, (a * sides).astype(np.int32))
    crown = c < (depth / (2 * rise + depth))
    face = np.sign(v)
    pos = t.at(
        x + u,
        y + spread[k] * np.where(crown, v * 0.48, face * 0.486),
        z + height[k] * np.where(crown, 1.0, 0.094 + 0.916 * abs(v)),
    )
    scale = min(0.57, max(0.23, rise * 0.38), depth * 0.94)
    leaf_out = unit(
        (~crown)[:, None] * face[:, None] * t.v
        + (crown[:, None] * 0.77 + 0.48) * UP
        + rng.normal(0.0, 0.45, (n, 3))
    )
    normal = unit(0.7 * UP + face[:, None] * t.v + rng.normal(0.0, 0.36, (n, 3)))
    length = scale * rng.uniform(0.74, 1.31, (n, 1))
    tint = (
        np.array([0.95, 0.941, 0.733]) * rng.uniform(0.574, 1.126, (n, 1)) * (0.87 + crown[:, None] * 0.14)
    )
    sprays(t.b, pos, leaf_out, length, length * 0.789, normal, tint, rng)
