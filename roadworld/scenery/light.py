"""Landscape appearance in the road's world coordinates.

Distant sky is angular. Wind ripples, aggregate, paint, window frames and
shadows are anchored to the 3-D world, not to the screen.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

from numba import njit
import numpy as np

from .geometry import CEMENT, DECK, MOUNTAIN, NEEDLES, ROCK, SEA, WINDOW, Alignment, Mesh


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-8)


@lru_cache(maxsize=1)
def grain():
    """Periodic texture channels for clouds, aggregate and erosion."""
    import cv2

    rng = np.random.default_rng(113)
    size = 512

    def octave(n):
        # Extend before cubic filtering so both periodic seams have neighbours.
        a = rng.standard_normal((n, n)).astype(np.float32)
        extra = 2 * size // n
        padded = cv2.copyMakeBorder(a, 2, 2, 2, 2, cv2.BORDER_WRAP)
        b = cv2.resize(padded, (size + 2 * extra, size + 2 * extra), interpolation=cv2.INTER_CUBIC)
        return b[extra:-extra, extra:-extra]

    haze = sum(octave(8 << j) * 0.58**j for j in range(7))
    rough = octave(512) + 0.5 * octave(128)
    rift = sum(np.abs(octave(8 << j)) * 0.6**j for j in range(6))
    channels = [(a - a.mean()) / a.std() for a in (haze, rough, rift)]
    return (np.stack(channels, axis=-1) * 43 + 127.5).clip(0, 255).astype(np.uint8)


@lru_cache(maxsize=4)
def daylight(style):
    # Sun in the same coordinates as the physical road, +Z up.
    return unit(
        np.array(
            {"sound": [0.46, -0.83, 0.62], "alpine": [0.22, 0.81, 0.46], "harbor": [0.79, -0.28, 0.25]}[style]
        )
    )


@lru_cache(maxsize=4)
def sky_dome(style):
    """A hemispheric lookup table for a hazy sky with two cloud layers."""
    import cv2

    width, height = 2048, 512
    top, rim, white = {
        "sound": ([40, 104, 168], [221, 237, 243], [255, 248, 235]),
        "alpine": ([39, 93, 158], [220, 235, 247], [255, 250, 239]),
        "harbor": ([50, 79, 134], [249, 211, 191], [255, 233, 202]),
    }[style]
    sun = daylight(style)
    noise = grain()[:, :, 0]
    u = (np.arange(width, dtype=np.float32) + 0.5) * (math.tau / width) - math.pi
    v = (np.arange(height, dtype=np.float32) + 0.5)[:, None] * (math.pi * 0.5 / height)
    z = np.sin(v)
    x, y = np.cos(u) * np.cos(v), np.sin(u) * np.cos(v)
    alignment = np.maximum(0, sun[0] * x + sun[1] * y + sun[2] * z)

    def field(h, scale, offset):
        return (
            cv2.remap(
                noise,
                (x * scale / (z + h) + offset).astype(np.float32),
                (y * scale / (z + h) + 0.54 * offset).astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_WRAP,
            )
            / 255.0
        )

    mass = field(0.054, 85, 337)
    clouds = mass * 0.64 + field(0.06, 254, 15) * 0.27 + field(0.054, 875, 173) * 0.09
    coverage = np.clip((clouds - 0.487) * 5.8, 0, 1) * np.clip(z * 11, 0, 1)
    haze = np.clip((field(0.1, 150, 8) - 0.49) * 1.4, 0, 0.28)
    light = np.clip(1.25 - (mass - 0.45) * 1.13, 0, 1)
    air = np.exp(-np.power(z, 0.79) * 2.8)
    colors = []
    for j in range(3):
        background = top[j] + (rim[j] - top[j]) * air
        cirrus = background * (1 - haze) + haze * white[j]
        vapor = white[j] - (1 - light) * (152 - j * 21)
        sky = cirrus * (1 - 0.89 * coverage) + 0.89 * coverage * vapor
        glare = (
            alignment**12 * (41 - 9 * j) + alignment**120 * (61 - 11 * j) + alignment**2500 * (126 - 15 * j)
        )
        colors.append(sky + glare)
    return np.clip(np.stack(colors, axis=2), 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class Landscape:
    mesh: Mesh
    normals: np.ndarray
    half_width: float
    sun: np.ndarray
    sky: np.ndarray
    noise: np.ndarray
    chart: np.ndarray
    depths: np.ndarray
    sea_level: float | None
    sea_faces: tuple[int, int]

    @classmethod
    def prepare(cls, mesh, parameters, style, *, gpu=False):
        from .raster import shadow_map

        road = Alignment(parameters)
        sun = daylight(style)
        if gpu:
            # The task camera casts from the same mesh on the device. Only
            # a centre and extent are needed to define the shadow footprint.
            centre = road.point(road.length / 2)
            chart = np.array([centre[0], centre[1], road.length + 74.])
            depths = np.empty((0, 0), np.float32)
        else:
            chart, depths = shadow_map(mesh, sun, road.point(road.length / 2), road.length)
        a, b, c = mesh.vertices[mesh.faces, :3].transpose(1, 0, 2)
        n = unit(np.cross(b - a, c - a)).astype(np.float32)
        water = np.flatnonzero(mesh.material[:, 5] == SEA)
        sea = float(a[water[0], 2]) if len(water) else None
        bounds = (int(water.min()), int(water.max())) if len(water) else (-1, -1)
        return cls(mesh, n, road.half, sun, sky_dome(style), grain(), chart, depths, sea, bounds)


@njit(cache=True, inline="always")
def _tex(noise, u, v, k):
    x = u * 512
    y = v * 512
    ix, iy = math.floor(x), math.floor(y)
    u, v = x - ix, y - iy
    a, b = ix % 512, (ix + 1) % 512
    c, d = iy % 512, (iy + 1) % 512
    p = noise[c, a, k] * (1 - u) + u * noise[c, b, k]
    q = noise[d, a, k] * (1 - u) + u * noise[d, b, k]
    return ((1 - v) * p + v * q) / 255.0


@njit(cache=True, inline="always")
def _light(shadow, chart, x, y, z):
    tx = (x + chart[0] * z) * chart[2] + chart[3] - 0.5
    ty = (y + chart[1] * z) * chart[2] + chart[4] - 0.5
    if tx < 0 or ty < 0 or tx >= shadow.shape[1] - 1 or ty >= shadow.shape[0] - 1:
        return 1.0
    i, j = int(tx), int(ty)
    u, v = tx - i, ty - j
    top = z + 0.081
    a = int(shadow[j, i] <= top) * (1 - u) + u * int(shadow[j, i + 1] <= top)
    b = int(shadow[j + 1, i] <= top) * (1 - u) + u * int(shadow[j + 1, i + 1] <= top)
    return (1 - v) * a + v * b


@njit(cache=True, inline="always")
def _clamp(x):
    return min(1.0, max(0.0, x))


@njit(cache=True, inline="always")
def _asphalt(s, t, half, grain, blur):
    a = _tex(grain, s * 0.29, t * 0.29, 1)
    b = _tex(grain, s * 0.094, t * 0.25, 0)
    c = _tex(grain, s * 0.022, t * 0.29, 2)
    wear = abs(abs((t + 1.78) % 3.56 - 1.78) - 0.87)
    brightness = (
        1 + 0.42 * (a - 0.5) + 0.19 * (b - 0.5) + 0.12 * (c - 0.5) - 0.07 * math.exp(-wear * wear / 0.082)
    )
    stripe = _clamp((0.086 - abs(abs(t) - 1.78)) / blur + 0.5) * _clamp(
        (1.58 - abs(s % 7 - 1.575)) / blur + 0.5
    )
    edge = _clamp((0.092 - abs(abs(t) - half + 0.33)) / blur + 0.5)
    mark = max(stripe, edge) * _clamp(1.62 - 0.78 * b - 0.74 * c)
    value = (96 * brightness) * (1 - mark) + (196 + 39 * a + 13 * c) * mark
    rim = half - abs(t)
    value *= 0.74 + 0.26 * _clamp(rim * 4.0)
    if s % 18 < 0.045:
        value *= 0.78
    return value * 0.956, value, value * 1.042


@njit(cache=True, inline="always")
def _water(x, y, rz, spec, noise):
    wave = _tex(noise, x * 0.028 + y * 0.015, y * 0.19, 2)
    ripple = _tex(noise, x * 0.073, y * 0.28, 0)
    glint = (wave - 0.5) * 0.13 + (ripple - 0.5) * 0.22
    fresnel = (1.0 - _clamp(-rz + glint)) ** 4.0
    sparkle = (0.47 + 0.53 * ripple) * _clamp(spec + glint) ** 45
    return (
        22.0 + 121 * fresnel + 18 * wave + 140 * sparkle,
        110.0 + 71 * fresnel + 39 * glint + 119 * sparkle,
        137.0 + 64 * fresnel + 47 * glint + 93 * sparkle,
    )


@njit(cache=True, nogil=True)
def radiance(
    ids,
    reciprocal,
    uv,
    materials,
    normals,
    sun,
    half,
    chart,
    shadow,
    sky,
    noise,
    eye,
    rays,
    mirror,
    rgb,
    row,
    stride,
):
    height, width = ids.shape
    for j in range(row, height, stride):
        for i in range(width):
            x = rays[0, 0] * (i + 0.5) + rays[0, 1] * (j + 0.5) + rays[0, 2]
            y = rays[1, 0] * (i + 0.5) + rays[1, 1] * (j + 0.5) + rays[1, 2]
            z = rays[2, 0] * (i + 0.5) + rays[2, 1] * (j + 0.5) + rays[2, 2]
            length = math.sqrt(x * x + y * y + z * z)
            rx, ry, rz = x / length, y / length, z / length
            face = ids[j, i]
            if face < 0:
                sy = int(_clamp(math.asin(max(-1.0, min(1.0, rz))) * 2 / math.pi) * (sky.shape[0] - 1))
                sx = int((0.5 + math.atan2(ry, rx) / math.tau) * sky.shape[1]) % sky.shape[1]
                for ch in range(3):
                    rgb[j, i, ch] = sky[sy, sx, ch]
                continue
            d = 1.0 / reciprocal[j, i]
            x, y, z = eye[0] + d * x, eye[1] + d * y, eye[2] + d * z
            distance = d * length
            u, v = uv[j, i, 0], uv[j, i, 1]
            m = materials[face]
            kind = m[5]
            r, g, b = float(m[0]), float(m[1]), float(m[2])
            nx, ny, nz = normals[face]
            front = nx * rx + ny * ry + nz * rz
            if front > 0:
                nx, ny, nz = -nx, -ny, -nz
            diffuse = max(0.0, sun[0] * nx + sun[1] * ny + sun[2] * nz)
            view_sun = rx * sun[0] + ry * sun[1] + rz * sun[2]
            reflection = 2.0 * abs(front) * diffuse + view_sun
            shade = _light(shadow, chart, x, y, z)
            albedo = 1.0
            if kind == DECK:
                r, g, b = _asphalt(u, v, half, noise, max(0.015, d / width))
            elif kind == CEMENT:
                seam = abs((u + 2.0) % 4.0 - 2.0)
                albedo = 0.89 + 0.16 * _tex(noise, x * 0.14 + y * 0.03, z * 0.17 + y * 0.21, 0)
                if seam < 0.029:
                    albedo *= 0.68
            elif kind == MOUNTAIN:
                fleck = _tex(noise, x * 0.006, y * 0.006, 0)
                diffuse = diffuse * 0.32 + 0.34
                albedo = 0.69 + 0.5 * fleck + 0.18 * _tex(noise, x * 0.053 + z * 0.04, y * 0.052, 2)
                snow = _clamp((u + 0.065 * (fleck - 0.5) + 0.046 * nz - 0.267) * 38.0)
                r += snow * 139
                g += snow * 123
                b += snow * 134
            elif kind == ROCK:
                albedo = 0.85 + 0.37 * _tex(noise, x * 0.029 + z * 0.03, y * 0.027 + z * 0.07, 2)
                g += 27 * _clamp((nz - 0.4) * 2)
            elif kind == NEEDLES:
                albedo = 0.84 + 0.43 * _tex(noise, x * 0.08, y * 0.1 + z * 0.1, 0)
                diffuse = 0.21 + 0.68 * diffuse
            elif kind == WINDOW:
                column, floor = u / 1.67, v / 3.8
                pane = math.sin(math.floor(column) * 31.1 + math.floor(floor) * 218.37) * 1231.31
                # A rough glass surface reflects angular sky above the
                # horizon. Window bands share a facade but have different blinds.
                hx, hy, hz = rx + 2 * abs(front) * nx, ry + 2 * abs(front) * ny, rz + 2 * abs(front) * nz
                sy = int(_clamp(math.asin(min(0.9999, max(0.0, hz))) * 2 / math.pi) * (sky.shape[0] - 1))
                sx = int((0.5 + math.atan2(hy, hx) / math.tau) * sky.shape[1]) % sky.shape[1]
                mix = 0.44 * _clamp(7 * hz)
                r = r * (1 - mix) + sky[sy, sx, 0] * mix
                g = g * (1 - mix) + sky[sy, sx, 1] * mix
                b = b * (1 - mix) + sky[sy, sx, 2] * mix
                albedo = (0.76 + 0.31 * (pane % 1.0) + 0.19 * abs(front)) * (1 - 0.24 * _clamp(-hz * 6))
                if column % 1.0 < 0.061 or floor % 1.0 < 0.093:
                    albedo *= 0.54
                elif floor % 1.0 > 0.83:
                    albedo *= 1.26
                elif pane % 1.0 > 0.948:
                    r, g, b = 378.0, 272.0, 164.0
            amb = 0.6 + 0.077 * nz
            direct = diffuse * shade
            gloss = max(0.05, 1 - m[3] / 255.0)
            shine = (39 + 106 * gloss) * _clamp(reflection) ** (18 + 145 * gloss) * shade
            r = r * albedo * (amb - 0.087 + 0.64 * direct) + shine
            g = g * albedo * (amb - 0.026 + 0.591 * direct) + shine
            b = b * albedo * (amb + 0.068 + 0.505 * direct) + shine
            if kind == SEA:
                r, g, b = _water(x, y, rz, view_sun - 2.0 * rz * sun[2], noise)
                if len(mirror):
                    ripple = _tex(noise, x * 0.139, y * 0.225, 0) - 0.5
                    wave = _tex(noise, x * 0.09, y * 1.37, 1) - 0.5
                    dy = (wave * 0.035 + ripple * 0.051) * height
                    dx = (ripple * 0.022 - wave * 0.013) * width
                    tx = int(min(mirror.shape[1] - 1, max(0, (i + dx) * 0.5)))
                    ty = int(min(mirror.shape[0] - 1, max(0, (j + dy) * 0.5)))
                    amount = 0.31 + 0.45 * (1.0 - _clamp(-rz)) ** 2
                    r = r * (1 - amount) + mirror[ty, tx, 0] * amount * 0.76
                    g = g * (1 - amount) + mirror[ty, tx, 1] * amount * 0.89
                    b = b * (1 - amount) + mirror[ty, tx, 2] * amount * 0.97
                r *= 0.63 + shade * 0.37
                g *= 0.68 + shade * 0.32
                b *= 0.74 + shade * 0.26
            haze = 1.0 - math.exp(-distance * 0.00185)
            bright = _clamp(view_sun) ** 7
            for ch, q in enumerate((r, g, b)):
                air = (179.0, 207.0, 225.0)[ch] + (36.0 - ch * 12.0) * bright
                rgb[j, i, ch] = min(255.0, max(0.0, q * (1 - haze) + air * haze + 0.5))
