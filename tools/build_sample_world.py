"""Build a deterministic, shareable test range. No external content or camera weights."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_point_world import build


def sample():
    # A deliberately rotated range, with crossfall, a crest and a gap in the shoulder.
    # These are constructed test inputs. No physical calibration is implied.
    def world(s, t, height=0.0):
        z = 0.012 * t + 0.43 * np.sin(s / 16) + height
        return np.column_stack(np.broadcast_arrays(17 - t, s - 34, z))

    s, t = np.mgrid[0:114:0.085, -6:6:0.085].reshape(2, -1)
    observed = ~((s > 45) & (s < 55) & (t > 3))
    s, t = s[observed], t[observed]
    asphalt = np.tile([75, 87, 99], (len(s), 1))
    asphalt[(abs(abs(t) - 5.2) < 0.09) | ((abs(t - 1.8) < 0.09) & ((s % 6) < 3))] = [220, 226, 230]
    clouds, colors = [world(s, t)], [asphalt]
    for side in [-1, 1]:
        along, h = np.mgrid[0:114:0.10, 0.1:1.25:0.08].reshape(2, -1)
        clouds.append(world(along, side * 6.6, h))
        colors.append(np.where((along % 4 < 1.9)[:, None], [182, 197, 214], [77, 111, 153]))
        along, width, h = np.mgrid[7:108:10, -0.16:0.17:0.06, 1.2:5.5:0.08].reshape(3, -1)
        clouds.append(world(along + width, side * 6.6, h))
        colors.append(np.tile([72, 97, 117], (len(along), 1)))
    return np.vstack(clouds), world(np.arange(1, 114), 0.0), np.vstack(colors).astype(np.uint8)


def curve():
    """A constant-radius climbing bend with a banked deck and open outer rail."""
    radius = 62.0

    def world(s, t, height=0.0):
        phase = -0.65 + s / radius
        return np.column_stack(
            np.broadcast_arrays(
                -18 + (radius - t) * np.sin(phase),
                41 - (radius - t) * np.cos(phase),
                0.025 * s - 0.035 * t + height,
            )
        )

    xyz, colors = [], []

    def add(s, t, h, rgb):
        points = world(s, t, h)
        xyz.append(points)
        colors.append(np.broadcast_to(rgb, points.shape))

    s, t = np.mgrid[0:130.02:0.075, -6.5:6.52:0.075].reshape(2, -1)
    road = np.tile([76, 89, 104], (len(s), 1))
    road[(abs(t) > 5.6)] = [98, 129, 153]
    road[(abs(abs(t) - 5.35) < 0.12) | ((abs(abs(t) - 1.75) < 0.12) & (s % 6 < 3.5))] = [229, 237, 249]
    road[(abs(t) > 6.2) & (s % 4.2 < 2.1)] = [39, 154, 197]
    add(s, t, 0.0, road)
    for side in (-1, 1):
        # Supports and rails live outside the contact corridor.
        s, z = np.mgrid[0:130:0.085, 0.18:1.15:0.065].reshape(2, -1)
        rail = np.tile([50, 89, 117], (len(s), 1))
        rail[(z > 0.91) | (s % 5.0 < 0.23)] = [168, 202, 218]
        rail[(z > 0.5) & (z < 0.83)] = [74, 170, 200]
        add(s, side * 7.35, z, rail)
        s, t, h = np.mgrid[4:129:8, -0.22:0.23:0.07, 1.0:6.4:0.075].reshape(3, -1)
        add(s + t, side * 7.42, h, np.where((h > 5.55)[:, None], [95, 235, 223], [123, 152, 175]))
    s, t, z = np.mgrid[13:130:16, -7.5:7.55:0.09, 6.45:6.88:0.07].reshape(3, -1)
    add(s, t, z, np.where((abs(t) < 5)[:, None], [110, 161, 186], [88, 144, 201]))
    s, z = np.mgrid[0:130:0.1, 0.2:10.3:0.092].reshape(2, -1)
    # Geometric ridges beyond the cut, independent of the contact surface.
    h = 2.8 + 3.1 * np.sin(s / 12) ** 2 + 2.1 * np.cos(s / 5) ** 2
    shown = z < h
    add(
        s[shown],
        11.0 + z[shown] * 0.62,
        z[shown],
        np.where((z[shown] > h[shown] - 1.5)[:, None], [110, 169, 167], [56, 104, 120]),
    )
    return np.vstack(xyz), world(np.linspace(0, 130, 651), 0.0), np.vstack(colors).astype(np.uint8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curve", action="store_true", help="build the second, curved test world")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    key = "blue-curve" if args.curve else "test-range"
    result = build(
        args.out or Path("assets/generated/worlds") / key,
        key,
        "弧形高架" if args.curve else "坡道试验场",
        *(curve() if args.curve else sample()),
        None,
        {
            "dataset": "Procedural test range",
            "synthetic": True,
            "source_id": "curve-v2" if args.curve else "range-v2",
        },
        follow_route=args.curve,
    )
    print(result["id"], result["contact"]["triangles"], "triangles")
