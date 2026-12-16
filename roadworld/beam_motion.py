"""Sample retained simulation poses at the emission time of every LiDAR beam."""

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class BeamMotion:
    """A scalar sensor callback plus an exact batched path for fixed-step history.

    The simulation is paused while a sensor samples. Only request the two
    retained states bracketing a beam. Never read past the current state.
    """

    scalar: Callable
    retained: Callable
    elapsed_ms: int
    step_ms: int
    count: int

    def __call__(self, time_s: float):
        return self.scalar(time_s)

    def sample(self, times):
        ms = times * 1000
        grid = np.floor((ms + 1e-6) / self.step_ms).astype(np.int64) * self.step_ms
        index = (grid - self.elapsed_ms) // self.step_ms - 1
        missing = (index < -self.count) | (ms > self.elapsed_ms + 1e-6)
        if missing.any():
            time_s = times[missing.argmax()]
            raise RuntimeError(f"missing pose for sample timestamp {time_s:.6f}s")

        between = (index < -1) & (np.abs(grid - ms) > 1e-6)
        first, last = int(index.min()), int((index + between).max())
        stamps = [self.retained(i) for i in range(first, last + 1)]
        positions = np.asarray([v["position"] for v in stamps])
        angles = np.asarray([v["orientation"] for v in stamps])
        if positions.dtype != np.float64 or angles.dtype != np.float64:
            # Preserve the exact scalar evaluation for third-party simulators
            # with e.g. float32 state vectors.
            return np.stack([self.scalar(float(t)) for t in times])

        offset = index - first
        xyz = positions[offset]
        q = angles[offset]
        if between.any():
            i = offset[between]
            u = ((ms[between] - grid[between]) / self.step_ms)[:, None]
            xyz[between] = positions[i] * (1 - u) + positions[i + 1] * u
            q[between] = _rotation(angles, i, u)
        return _matrices(xyz, q)


def _rotation(angles, i, u):
    """Same shortest-arc interpolation and operation order as interpolate_pose."""
    dot = np.sum(angles[:-1] * angles[1:], axis=1)
    arcs = np.array([math.acos(min(abs(float(value)), 1.0)) for value in dot])
    a = angles[i]
    b = angles[i + 1]
    b[dot[i] < 0] *= -1
    spherical = arcs[i] >= 1e-4
    q = a * (1 - u) + b * u
    if spherical.any():
        t = u[spherical, 0]
        omega = arcs[i[spherical]]
        # The vector sine ufunc can differ from libm by a bit. That would
        # move some ray hits and change the observation hash on replay.
        wa = np.fromiter(map(math.sin, (1 - t) * omega), float, len(t))
        wb = np.fromiter(map(math.sin, t * omega), float, len(t))
        den = np.array([math.sin(x) for x in arcs])[i[spherical]]
        q[spherical] = (a[spherical] * wa[:, None] + b[spherical] * wb[:, None]) / den[:, None]
    return q


def _matrices(xyz, q):
    norm = np.sqrt(np.sum(q * q, axis=1))
    x, y, z, w = (q / norm[:, None]).T
    poses = np.empty((len(q), 4, 4))
    poses[:, 0, :3] = np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), axis=1)
    poses[:, 1, :3] = np.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), axis=1)
    poses[:, 2, :3] = np.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), axis=1)
    poses[:, :3, 3] = xyz
    poses[:, 3] = (0, 0, 0, 1)
    return poses
