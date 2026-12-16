"""Measured-frame architectural details. Profiles are artistic reconstructions."""

from __future__ import annotations

import numpy as np

from .joinery import spread, v3

MARBLE = "dedbd0"
ASHLAR = "a8a590"
HONEY = "c7c2af"
MOULDING = "ece8d9"
OXIDE = "61716a"
SOOT = "3f4745"
BRASS = "9c835a"


def extrude(t, shape, y, depth, material="Stone", tint=MARBLE):
    """Front and return of a convex relief in the local x-z plane."""
    p = np.array(shape)
    a = t.at(p[:, 0], y, p[:, 1])
    b = t.at(p[:, 0], y + depth, p[:, 1])
    n = len(shape)
    tris = np.column_stack([np.zeros(n - 2, int), np.arange(1, n - 1), np.arange(2, n)])
    t.b.triangles(material, a[tris], tint)
    t.b.triangles(material, b[tris[:, ::-1]], tint)
    t.b.panel(material, np.stack([a, b, np.roll(b, -1, axis=0), np.roll(a, -1, axis=0)], axis=1), tint)


def archlight(t, x, y, bottom, top, width, *, tint="324346", stone=MARBLE, bars=3):
    r = width / 2
    spring = top - r
    h = spring - bottom
    t.rect("Glass", x, y - 0.031, bottom + h / 2, width, 0.074, h, tint)
    # Arched transom over a dark metal casement.
    theta = np.linspace(0, np.pi, 17)
    a, b = r * np.cos(theta), r * np.sin(theta)
    extrude(t, np.stack((x + a, spring + b), axis=1), y - 0.072, 0.077, "Glass", tint)
    t.arch(x, y - 0.249, spring, r, trim=0.126, color=stone, segments=18)
    t.curve("Iron", v3(x + a, y - 0.113, spring + b), 0.036, "655d4c", 5)
    for side in (-1, 1):
        edge = x + side * r
        t.rect("Stone", edge + side * 0.068, y - 0.125, bottom + h / 2, 0.139, 0.248, h + 0.17, stone)
        t.rect("Iron", edge, y - 0.109, bottom + h / 2, 0.063, 0.092, h, SOOT)
        t.rect("Trim", edge + side * 0.044, y - 0.176, spring, 0.263, 0.322, 0.11, MOULDING)
    t.rect("Metal", x, y - 0.121, [spring, spring - h * 0.21], width, 0.089, 0.051, "5b5851")
    axes = np.linspace(-r, r, bars + 2)[1:-1]
    upper = np.sqrt(r * r - axes**2)
    t.rect("Metal", x + axes, y - 0.119, bottom + (h + upper) / 2, 0.047, 0.053, h + upper, "726959")
    t.rect("Stone", x, y - 0.196, bottom - 0.057, width + 0.52, 0.438, 0.155, stone)
    t.rect("Stone", x, y - 0.118, bottom - 0.188, width + 0.27, 0.352, 0.107, HONEY)


def cornice(t, x, y, z, width, *, deep=1.0, teeth=True):
    # Projecting corona, shadow line and a return beneath the coping.
    for dz, d, r, dye, extra in (
        (-0.246, 0.18, 0.167, HONEY, 0.02),
        (-0.135, 0.21, 0.065, MOULDING, 0.034),
        (-0.059, 0.177, 0.068, "aa9e89", 0.039),
        (0.039, 0.319, 0.138, MARBLE, 0.204),
        (0.143, 0.398, 0.065, MOULDING, 0.298),
        (0.202, 0.438, 0.053, "aba694", 0.349),
    ):
        t.rect("Stone", x, y - 0.42 * d * deep, z + dz * deep, width + extra * deep, d * deep, r * deep, dye)
    if teeth:
        u = spread(x - width / 2 + 0.12, x + width / 2 - 0.12, 0.227 * deep)
        t.rect(
            "Trim", u, y - 0.218 * deep, z - 0.073 * deep, 0.117 * deep, 0.153 * deep, 0.111 * deep, MOULDING
        )


def gable(t, x, y, z, span, rise):
    left = x - span * 0.5
    right = x + span * 0.5
    extrude(t, [(left, z), (right, z), (x, z + rise)], y - 0.141, 0.354, tint="c3bda8")
    for side in (-1, 1):
        end = x + side * span * 0.5
        for dy, dz, d, h, col in [
            (-0.309, 0.074, 0.396, 0.126, MARBLE),
            (-0.357, 0.166, 0.45, 0.078, MOULDING),
            (-0.164, 0.217, 0.413, 0.061, OXIDE),
        ]:
            a = t.at(x, y + dy, z + rise + dz)
            b = t.at(end, y + dy, z + dz)
            t.b.boxes("Trim", (a + b) / 2, b - a, t.v * d, t.z * h, col)
    t.rect("Trim", x, y - 0.233, z, span + 0.098, 0.467, 0.105, MOULDING)
    t.rect("Stone", x, y - 0.056, z - 0.174, span + 0.036, 0.424, 0.259, MARBLE)


def corinthian(t, centres, y, base, top, r):
    """Entasis, tapered fluting, two courses of leaves and corner volutes."""
    for x in centres:
        L = top - base
        t.rect("Stone", x, y, base + 0.14, 2.81 * r, 2.81 * r, 0.28, MARBLE)
        t.turning(
            "Stone",
            x,
            y,
            base,
            [
                (0.263, 1.35 * r),
                (0.36, 1.35 * r),
                (0.433, 1.17 * r),
                (0.506, 1.14 * r),
                (0.55, 1.27 * r),
                (0.635, 1.26 * r),
                (0.69, 1.09 * r),
                (0.74, r),
            ],
            MOULDING,
            24,
        )
        angle = np.arange(72) * np.pi / 36.0
        xyz = []
        for dz, scale in ((0.71, 1.0), (L * 0.32, 1.008), (L * 0.64, 0.937), (L - 1.11, 0.88)):
            radius = r * scale * (0.972 + 0.028 * np.cos(18.0 * angle))
            xyz.append(t.at(x + radius * np.cos(angle), y + radius * np.sin(angle), base + dz))
        rings = np.stack(xyz)
        t.b.panel(
            "Stone",
            np.stack([rings[:-1], np.roll(rings[:-1], -1, 1), np.roll(rings[1:], -1, 1), rings[1:]], axis=2),
            MARBLE,
        )
        t.turning(
            "Stone",
            x,
            y,
            top,
            [
                (-1.145, 0.875 * r),
                (-1.077, r),
                (-1.021, r),
                (-0.955, 0.883 * r),
                (-0.58, 1.052 * r),
                (-0.31, 1.353 * r),
                (-0.192, 1.39 * r),
            ],
            HONEY,
            24,
        )
        for section in (0, 1):
            a = np.arange(12) * np.pi / 6.0 + section * np.pi / 12.0
            for i in range(3):
                b = a + (i - 1) * 0.104
                z = top - 1.027 + section * 0.266
                inner = (x + 0.83 * r * np.cos(b), y + 0.83 * r * np.sin(b), z)
                furthest = (
                    x + 1.39 * r * np.cos(b),
                    y + 1.39 * r * np.sin(b),
                    z + 0.449 - 0.054 * abs(i - 1),
                )
                t.stroke("Trim", inner, furthest, 0.051 * (1.05 - 0.2 * abs(i - 1)), MOULDING, 5, top=0.032)
        for side in (-1, 1):
            u = np.linspace(0, 2.37 * np.pi, 22)
            v = 0.151 - 0.015 * u
            t.curve(
                "Trim",
                v3(x + side * (r + v * np.sin(u)), y - 1.03 * r, top - 0.341 + v * np.cos(u)),
                0.043,
                MOULDING,
                5,
            )
        t.rect("Stone", x, y, top - 0.118, r * 3.13, r * 3.13, 0.212, MARBLE)


def rail(t, x, y, z, width, h=0.972, step=0.296):
    t.rect("Stone", x, y, z + 0.064, width, 0.36, 0.128, MARBLE)
    t.rect("Stone", x, y, z + h - 0.063, width, 0.351, 0.126, MOULDING)
    u = spread(x - width * 0.5 + 0.11, x + width * 0.5 - 0.11, step)
    profile = np.array(
        [
            (0.119, 0.099),
            (0.223, 0.069),
            (0.371, 0.105),
            (0.53, 0.065),
            (0.678, 0.05),
            (0.793, 0.084),
            (0.883, 0.092),
        ]
    )
    profile[:, 0] *= h
    t.turning("Stone", u, y, z, profile, "d7d2be", n=6)
    posts = spread(x - width / 2 + 0.19, x + width / 2 - 0.19, 3.117)
    t.rect("Stone", posts, y, z + h / 2, 0.324, 0.382, h, MARBLE)
    t.rect("Stone", posts, y, z + h - 0.048, 0.426, 0.452, 0.161, MOULDING)


def oculus(t, x, y, z, rx=0.527, rz=0.673):
    a = np.linspace(0, 2 * np.pi, 29)[:-1]
    ring = np.column_stack([x + rx * np.cos(a), z + rz * np.sin(a)])
    extrude(t, ring, y - 0.08, 0.102, "Glass", "425057")
    for delta, r, c in ((0.02, 0.092, "d9cfc2"), (0.174, 0.056, MOULDING)):
        t.curve(
            "Stone",
            v3(x + (rx + delta) * np.cos(np.r_[a, 0.0]), y - 0.17, z + (rz + delta) * np.sin(np.r_[a, 0.0])),
            r,
            c,
            7,
        )
    t.rect("Metal", x, y - 0.118, z, 0.039, 0.034, rz * 2.0, BRASS)
    t.rect("Metal", x, y - 0.117, z, rx * 2.0, 0.033, 0.046, BRASS)
