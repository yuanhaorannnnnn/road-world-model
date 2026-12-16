"""Indexed, metric scenery. No triangle here enters the driving surface."""

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

PLAIN, DECK, SEA, MOUNTAIN, NEEDLES, WINDOW, STRIPE, CEMENT, ROCK = range(9)
MAX_TRIANGLES = 850_000


def paint(color, kind=PLAIN, rough=0.64, metal=0.0):
    return np.array([*bytes.fromhex(color), round(255 * rough), round(255 * metal), kind], np.uint8)


@lru_cache(maxsize=1)
def prototypes():
    with np.load(Path(__file__).with_name("props.npz"), allow_pickle=False) as f:
        return dict(f)


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray  # XYZ, texture coordinates
    faces: np.ndarray
    material: np.ndarray  # sRGB, roughness, metalness, surface group

    def validate(self):
        v, f, m = self.vertices, self.faces, self.material
        if (
            v.dtype != np.float32
            or f.dtype != np.int32
            or m.dtype != np.uint8
            or not (0 < len(f) <= MAX_TRIANGLES)
            or not (0 < len(v) <= 3 * MAX_TRIANGLES)
            or v.shape != (len(v), 5)
            or f.shape != (len(f), 3)
            or m.shape != (len(f), 6)
            or not np.isfinite(v).all()
            or np.abs(v).max() > 50_000
            or f.min() < 0
            or f.max() >= len(v)
            or m[:, 5].max() > ROCK
        ):
            raise ValueError("invalid local scenery mesh")
        return self


class Assembly:
    def __init__(self, rng):
        self.rng = rng
        self.vertices = []
        self.faces = []
        self.material = []
        self.count = 0

    def add(self, xyz, faces, colors, uv=None):
        xyz = np.asarray(xyz).reshape(-1, 3)
        faces = np.asarray(faces, np.int32).reshape(-1, 3)
        xy = xyz[:, :2] if uv is None else np.asarray(uv).reshape(-1, 2)
        vertices = np.column_stack((xyz, xy)).astype(np.float32)
        self.vertices.append(vertices)
        self.faces.append(faces + self.count)
        self.material.append(np.broadcast_to(colors, (len(faces), 6)))
        self.count += len(xyz)

    def grid(self, xyz, colors, uv=None):
        nv, nu, _ = xyz.shape
        corners = np.arange(nv * nu, dtype=np.int32).reshape(nv, nu)
        a, b = corners[:-1, :-1].ravel(), corners[1:, :-1].ravel()
        faces = np.stack((a, b, b + 1, a, b + 1, a + 1), axis=1)
        self.add(xyz, faces, colors, uv)

    def quad(self, a, b, c, d, color, uv=None):
        self.add([a, b, c, d], [(0, 1, 2), (0, 2, 3)], color, uv)

    def posts(self, a, b, radius, color, *, end=None, sides=6):
        """Batch round, tapered tubes between arbitrary points."""
        a, b = [np.asarray(v, float).reshape(-1, 3) for v in (a, b)]
        n = b - a
        n /= np.linalg.norm(n, axis=1)[:, None]
        u = np.cross(n, [0, 0, 1])
        steep = np.abs(n[:, 2]) > 0.97
        u[steep] = np.cross(n[steep], [0, 1, 0])
        u /= np.linalg.norm(u, axis=1)[:, None]
        angles = np.arange(sides) * math.tau / sides
        ring = (
            u[:, None] * np.cos(angles)[None, :, None]
            + np.cross(n, u)[:, None] * np.sin(angles)[None, :, None]
        )
        vertices = np.concatenate(
            (a[:, None] + radius * ring, b[:, None] + (radius if end is None else end) * ring), axis=1
        )
        i = np.arange(sides)
        j = (i + 1) % sides
        pattern = np.stack([i, j, j + sides, i, j + sides, i + sides], axis=1)
        f = pattern[None] + np.arange(len(a))[:, None, None] * (sides * 2)
        self.add(vertices, f, color)

    def prop(self, key, origin, yaw=0.0, scale=1.0, tint=1.0, kind=PLAIN):
        raw = prototypes()
        xyz = raw[key + "_v"]
        c, s = math.cos(yaw), math.sin(yaw)
        transform = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        rgb = raw[key + "_mat"]
        m = np.empty((len(rgb), 6), np.uint8)
        m[:, :5] = rgb
        m[:, :3] = np.clip(rgb[:, :3] * tint, 0, 255)
        m[:, 5] = kind
        self.add((xyz * scale) @ transform + origin, raw[key + "_f"], m)

    def mesh(self):
        return Mesh(
            np.concatenate(self.vertices), np.concatenate(self.faces), np.concatenate(self.material)
        ).validate()


class Alignment:
    """Same signed circular arc, crown and grade as the input survey generator.

    Ends continue on their tangents for appearance only. No extrapolation of
    the contact mesh, route or signal data occurs here.
    """

    def __init__(self, parameters):
        self.length = parameters["length_m"]
        self.half = parameters["width_m"] * 0.5
        self.grade = parameters["grade_pct"] * 0.01
        self.turn = math.radians(parameters["turn_deg"])
        self.k = self.turn / self.length

    def point(self, s, t=0.0, height=0.0):
        s, t, h = np.broadcast_arrays(s, t, height)
        station = np.clip(s, 0, self.length)
        a = self.k * station
        x = station * np.sinc(a / np.pi) + (s - station) * np.cos(a) - t * np.sin(a)
        y = station * np.sinc(a / (2 * np.pi)) * np.sin(a * 0.5) + (s - station) * np.sin(a) + t * np.cos(a)
        return np.stack([x, y, self.grade * s - 0.012 * np.abs(t) + h], axis=-1)

    def nearest(self, x, y):
        # On a bounded arc the closest point may be either endpoint.
        # Imported survey vertices are often float32. Compute inverse stations
        # at the precision used to generate the original arc before rounding.
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if abs(self.k) < 1e-9:
            s = x
        else:
            s = np.arctan2(x * self.k, 1 - y * self.k) / self.k
            delta = self.point(self.length)[:2]
            last = (x - delta[0]) * math.cos(self.turn) + (y - delta[1]) * math.sin(self.turn)
            s = np.where(x < 0, x, np.where(last > 0, self.length + last, s))
        s = np.clip(s, -50, self.length + 70)
        p = self.point(s)
        distance = np.hypot(p[..., 0] - x, p[..., 1] - y)
        return s, distance
