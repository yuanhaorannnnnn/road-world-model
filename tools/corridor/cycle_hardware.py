"""Read evaluated bike parts, fit wheel contact patches and draw parking hardware.

All dimensions are local metres. Wheelbase is rigid on grade, not stretched to
the horizontal projection. The road engine never consumes these decorations.
"""

from collections import defaultdict
import math
import re

import numpy as np

from .construction import PALETTE, UP, unit, vertical
from .cycle_shapes import FRONT, KINDS
from .joinery import Frame

METAL = "aab1b1"
DARK = "687479"
STEEL = "d1d4d6"


def templates(file):
    """Consume the compact output of cycle_blender, never load native Blender scenes."""
    with np.load(file, allow_pickle=False) as kit:
        meshes = defaultdict(list)
        tags, counts = kit["tags"], kit["shapes"]
        v, t, n = kit["vertices"], kit["faces"], kit["normals"]
    if not (
        counts.ndim == 2
        and counts.shape[1] == 2
        and tags.shape == (len(counts), 3)
        and counts.dtype.kind in "iu"
        and t.dtype.kind in "iu"
        and np.all(counts > 0)
        and v.shape == n.shape == (int(counts[:, 0].sum()), 3)
        and t.shape == (int(counts[:, 1].sum()), 3)
        and v.dtype.kind == n.dtype.kind == "f"
        and np.isfinite(v).all()
        and np.isfinite(n).all()
        and np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=0.0001)
        and np.all(np.abs(v) <= [0.935, 0.36, 1.31])
    ):
        raise ValueError("Invalid bicycle assembly")
    a = b = 0
    for (kind, material, tint), (j, k) in zip(tags, counts, strict=True):
        tri = t[b : b + k]
        if (
            kind not in KINDS
            or material not in PALETTE
            or tint != "enamel"
            and not re.fullmatch("[0-9a-f]{6}", tint)
            or tri.min() < 0
            or tri.max() >= j
        ):
            raise ValueError("Invalid bicycle part")
        meshes[str(kind)].append((str(material), str(tint), v[a : a + j], tri, n[a : a + j]))
        a += int(j)
        b += int(k)
    if set(meshes) != set(KINDS):
        raise ValueError("Incomplete bicycle kit")
    for shapes in meshes.values():
        all_xyz = np.concatenate([p for _, _, p, _, _ in shapes])
        low = all_xyz[np.abs(all_xyz[:, 2]) < 1e-5]
        if (
            np.min(all_xyz[:, 2]) < -1e-5
            or len(low) != 2
            or not np.allclose(np.sort(low[:, 0]), [-FRONT, FRONT])
            or not np.allclose(low[:, 1:], 0, atol=1e-5)
        ):
            raise ValueError("Missing tyre contact")
    return dict(meshes)


def on_grade(height, centre, heading, lean):
    """Solve for two rigid wheel contacts on a piecewise linear displayed surface.

    If either tyre falls on a void, a steep step, or a slope discontinuity,
    return an omission. We never move an object sideways to find contact.
    """
    u = unit(heading)
    xy = np.asarray(centre, float)
    distance = FRONT
    for _ in range(5):
        points = xy + np.outer([-distance, distance], u)
        levels = np.asarray(height(points))
        if not np.isfinite(levels).all():
            return None, "missing wheel support"
        dz = float(np.diff(levels)[0]) * 0.5
        if abs(dz) > 0.15 * FRONT:
            return None, "wheel step"
        next_d = math.sqrt(FRONT**2 - dz**2)
        if abs(next_d - distance) < 1.0e-7:
            break
        distance = next_d
    else:
        return None, "uneven wheel support"
    # Reject a kerb hidden in the footprint of a tyre.
    probes = points[:, None, :] + np.outer([-0.08, 0.08], u)
    z = height(probes)
    residual = z - levels[:, None] - np.array([-0.08, 0.08]) * dz / distance
    if not np.isfinite(residual).all() or np.any(abs(residual) > 0.019):
        return None, "wheel edge"
    x = unit(np.r_[distance * u, dz])
    right = unit(np.cross(UP, x))
    up = np.cross(x, right)
    y = math.cos(lean) * right + math.sin(lean) * up
    return (np.r_[xy, levels.mean()], np.stack([x, y, np.cross(x, y)])), ""


def bicycle(builder, parts, pose, paint):
    centre, rotation = pose
    for name, tint, xyz, tri, n in parts:
        builder.add(
            name, xyz @ rotation + centre, tri, paint if tint == "enamel" else tint, normal=n @ rotation
        )


def hoop(t, feet):
    """City Classic, 86 cm outside length, 80 cm high including the bend."""
    u = 0.40
    r = 0.131
    for k, x in enumerate((-u, u)):
        base = feet[k]
        t.turning("Metal", x, 0, base - 0.016, [(0, 0.039), (0.017, 0.039), (0.021, 0.032)], DARK, 12)
        t.stroke("Metal", (x, 0, base - 0.012), (x, 0, 0.77 - r), 0.03, METAL, 12)
    # Smooth tangent frames avoid daylight between consecutive segments.
    pts = [(u - r + r * np.cos(a), 0, 0.77 - r + r * np.sin(a)) for a in np.linspace(0, np.pi * 0.5, 8)]
    pts += [(-x, 0, z) for x, _, z in pts[::-1]]
    tubes = np.array(pts)
    along = unit(np.gradient(tubes, axis=0))
    along[0] = UP
    along[-1] = -UP
    along[7:9] = [-1, 0, 0]
    side = np.array([0.0, 1.0, 0.0])
    z = np.cross(along, side)
    theta = np.arange(13) * np.pi / 6
    n = np.cos(theta)[:, None] * side + np.sin(theta)[None, :, None] * z[:, None, :]
    xyz = tubes[:, None, :] + 0.03 * n
    a = np.arange(13 * (len(tubes) - 1)).reshape(-1, 13)[:, :12].reshape(-1)
    tri = np.vstack([np.stack([a, a + 1, a + 13], 1), np.stack([a + 1, a + 14, a + 13], 1)])
    t.b.add("Metal", xyz.reshape(-1, 3) @ t.axes + t.o, tri, METAL, normal=n.reshape(-1, 3) @ t.axes)


def twin(t, feet):
    """City Millennium, twin zinc stems, flat crosspiece and spherical ends."""
    profile = [(0.025 * math.sin(a), 0.025 * math.cos(a)) for a in np.linspace(-1.21, 1.55, 9)]
    for j, x in enumerate((-0.052, 0.052)):
        z = feet[j]
        t.stroke("Metal", (x, 0, z - 0.011), (x, 0, 0.97), 0.024, METAL, 12)
        t.turning("Metal", x, 0, z - 0.006, [(0, 0.036), (0.011, 0.036), (0.015, 0.027)], DARK, 12)
        t.turning("Bright", x, 0, 0.975, profile, STEEL, 12)
        t.stroke("Iron", (x, 0, 0.955), (x, 0, 0.965), 0.025, DARK, 12)
    t.rect("Metal", 0, 0, 0.70, 0.108, 0.011, 0.041, METAL)


def hardware(builder, kind, xy, direction, levels):
    t = Frame(builder, np.r_[xy, float(levels.mean())], vertical(direction))
    (hoop if kind == "classic" else twin)(t, levels - levels.mean())
    return t


def lock(t, kind, pose, heading, side):
    """A hanging cable through a measured-size rack and the near frame tube."""
    base, axes = pose
    tube = t.local(np.array([-0.175, 0.0, 0.567]) @ axes + base)
    # Loop behind the post (or round the corner of the longer hoop).
    x = -heading * (0.40 if kind == "classic" else 0.052)
    loop = [
        (x, side * -0.044, 0.573),
        (x + 0.05 * heading, 0, 0.566),
        (tube[0] + 0.078 * heading, tube[1], tube[2] - 0.044),
        (tube[0] + 0.037 * heading, tube[1] + side * 0.049, tube[2] - 0.028),
        (tube[0] - 0.037 * heading, tube[1] + side * 0.054, tube[2] + 0.01),
        (x - 0.048 * heading, tube[1] + 0.026 * side, 0.565),
        (x - 0.052 * heading, 0, 0.579),
        (x, side * -0.044, 0.573),
    ]
    t.curve("Rubber", loop, 0.009, "272a2e", 7)
    a, b = loop[3:5]
    t.stroke("Iron", a, b, 0.018, "444b4f", 8, cap=True)
    t.stroke("Trim", a, 0.7 * np.array(a) + 0.3 * np.array(b), 0.019, "b16431", 8, cap=True)
