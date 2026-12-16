"""Analytic calibration fixture. This module is never used by the simulator.

Metric geometry is traced at arbitrary camera poses. The photometry (sky,
materials, air and water) is art-directed. It does not model a real sensor.
"""

import math

from numba import njit
import numpy as np

WIDTH, HEIGHT = 640, 400
FOCAL = 480.0
PITCH = 8.4
RADIUS = 6.95
OUTER = 7.48
RIB_WIDTH = 0.86
BARRIER_Y = 6.12
FAR = 10000.0


def pose(x, y=0.0, z=2.0):
    # Camera has local right, down, forward axes. Road forward is X.
    return np.array([[0.0, 0.0, 1.0, x], [-1.0, 0.0, 0.0, y], [0.0, -1.0, 0.0, z], [0.0, 0.0, 0.0, 1.0]])


@njit(cache=True)
def _noise(x, y):
    # Continuous, world-locked value noise.
    ix, iy = math.floor(x), math.floor(y)
    u, v = x - ix, y - iy
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    s = 0.0
    for j in range(2):
        for i in range(2):
            n = ((ix + i) * 1597334677 + (iy + j) * 3812015801) & 0xFFFFFFFF
            n = ((n ^ (n >> 16)) * 2246822519) & 0xFFFFFFFF
            n = ((n ^ (n >> 13)) * 3266489917) & 0xFFFFFFFF
            s += (((n ^ (n >> 16)) & 0xFFFF) / 65535.0 - 0.5) * (u if i else 1.0 - u) * (v if j else 1.0 - v)
    return s


@njit(cache=True)
def _arch(x, y, z, a, b, c):
    """Intersect an annular cylinder and periodic skew slabs.

    Camera and shadow rays start inside the bore. The first slab entry
    inside the annulus is the visible rib. No volumetric stepping.
    """
    h = z - 0.36
    d = b * b + c * c
    if d < 1e-12:
        return FAR, 0.0
    q = y * b + h * c
    rs = y * y + h * h
    if rs >= RADIUS * RADIUS:
        return FAR, 0.0
    near = (math.sqrt(q * q + d * (RADIUS * RADIUS - rs)) - q) / d
    far = (math.sqrt(q * q + d * (OUTER * OUTER - rs)) - q) / d
    ds = a - 0.8 * c + 0.66 * b
    phase = (x - 0.8 * z + 0.66 * y + near * ds - 2.0) % PITCH
    if phase < RIB_WIDTH:
        return near, phase / RIB_WIDTH
    if abs(ds) < 1e-10:
        return FAR, 0.0
    entry = near + ((PITCH - phase) if ds > 0 else -phase) / ds
    if entry <= far:
        return entry, -1.0
    return FAR, 0.0


@njit(cache=True)
def _shade(x, y, z):
    # Parallel light from the left. The same arch casts the shadow.
    t, _ = _arch(x, y, z, -0.77, 1.0, 0.68)
    if t < 1000.0:
        return 0.53
    cross = z + (BARRIER_Y - y) * 0.68
    if cross < 0.73 or 1.0 < cross < 1.095:
        return 0.57
    return 1.0


@njit(cache=True)
def _asphalt(x, y, d):
    track = abs((y + 1.8) % 3.6 - 1.8)
    r = abs(y)
    side = max(0.0, min(1.0, (r - 5.26) * 1.6))
    grain = 35 * _noise(x * 31, y * 31) + 12 * _noise(x * 8, y * 9)
    polish = (
        9 * _noise(x * 0.25, y * 8) + 5 * _noise(x * 0.23, y * 2) + 6 * math.exp(-(((track - 0.8) * 3) ** 2))
    )
    gloss = 27 * math.exp(-((0.17 * y) ** 2)) * min(1.0, d / 30.0)
    v = 76 + grain + polish + gloss - 18 * side
    red, green, blue = v * 0.87, v, v * 1.14
    # Three actual lanes. Edge strips, transverse expansion joints and
    # reflectors have physical dimensions, independent of image resolution.
    if (abs(r - 1.80) < 0.078 and (x + 0.45) % 7.2 < 3.6) or abs(r - 5.29) < 0.093:
        red, green, blue = 219 + grain, 228 + grain, 233 + grain
    elif 5.50 < r < 5.67:
        red, green, blue = 80 + grain, 192 + grain, 192 + grain
    if abs(r - 1.8) < 0.053 and (x + 1.7) % 7.2 < 0.16:
        red, green, blue = 209.0, 242.0, 248.0
    factor = _shade(x, y, 0.02) * (1.0 - 0.41 * math.exp(-5 * max(0.0, BARRIER_Y - r)))
    if (x + 6.2) % 25.2 < 0.067:
        factor *= 0.42
    return red * factor, green * (0.07 + 0.93 * factor), blue * (0.16 + 0.84 * factor)


@njit(cache=True)
def _concrete(x, y, z, phase):
    coarse = _noise(x * 4, y * 4 + z * 4)
    v = 205.0 + coarse * 21 + 14 * _noise(x * 24 + z, y * 25)
    if phase < 0:
        # Curved, sunlit edge and recessed reveal.
        r = math.sqrt(y * y + (z - 0.36) ** 2) - RADIUS
        light = 0.99 if 0.04 < r < 0.48 else 0.78
        if 0.29 < r < 0.305:
            light = 0.56
        if z < 1.1:
            light *= 0.76
        return v * light, v * light + 7, v * light + 12
    if 0.66 < phase < 0.73:
        return 122.0, 224.0, 227.0
    t = 0.67 - 0.10 * y / RADIUS + 0.04 * math.sin(phase * math.pi * 2)
    if phase < 0.05 or phase > 0.97:
        t = 0.94
    if 0.21 < phase < 0.26 or 0.75 < phase < 0.82:
        t *= 0.49
    return v * t * 0.87, v * t, v * t * 1.14


@njit(cache=True)
def _sky(rx, ry, rz):
    # The only infinite layer. No buildings, road or water included.
    h = min(1.0, max(0.0, rz * 1.4))
    u = rx / max(0.05, rz)
    v = ry / max(0.05, rz)
    cloud = 0.8 * _noise(u * 0.5, v * 0.7) + 0.35 * _noise(u * 1.6, v * 2.0) + 0.2 * _noise(u * 5.0, v * 5.0)
    cloud = min(0.83, max(0.0, (cloud - 0.07) * 2.35)) * min(1.0, h * 4.0)
    fall = h**0.6
    return 229 - 168 * fall + cloud * 133, 243 - 95 * fall + cloud * 80, 251 - 43 * fall + cloud * 30


@njit(cache=True)
def _buildings(x, y, z, a, b, c, t):
    # Separate boxes and setbacks across the water. The front and side of
    # each office tower use the same floor datum and different illumination.
    if b >= -1.0e-6 or (y + 32.0) / (-b) >= t:
        return t, 0.0, 0.0, 0.0
    start = max(-1, int(math.floor((x - (y + 32.0) * a / b) / 10.0)))
    for j in range(start, 16):
        lo = j * 10.0 + 0.65
        hi = lo + 6.4 + 1.5 * math.cos(5.27 * j)
        front = -36.0 - 3.8 * math.sin(2.27 * j)
        tx = (lo - x) / a
        ty = (front - y) / b
        d = max(tx, ty)
        if d >= t:
            break
        if d > min((hi - x) / a, (front - 9.0 - y) / b):
            continue
        h = z + d * c
        floors = int(6.3 + 2.8 * math.cos(j * 2.3) + 2.4 * math.sin(j * 5.4))
        roof = floors * 3.0
        if h > roof:
            continue
        wall = x + d * a - lo if ty >= tx else front - y - d * b
        light = 1.0 if ty >= tx else 0.63
        value = 110.0 + 27.0 * math.cos(j * 8.4) + h * 3.2 + _noise(wall * 0.25, h * 0.17) * 35
        if wall < 0.22 or (roof - h) < 0.55 or h % 3.0 < 0.28 or wall % 1.55 < 0.075:
            return d, 186 * light, 205 * light, 218 * light
        if h % 3.0 < 0.55 or (roof - h) < 0.94:
            return d, 45 * light, 71 * light, 97 * light
        if j % 3 == 0 and 1.0 < wall % 3.1 < 1.65:
            return d, 155 * light, 174 * light, 188 * light
        if _noise(8 * math.floor(wall / 1.55), 9.0 * math.floor(h / 3.0) + j) > 0.36:
            value *= 0.67
        return d, light * value * 0.72, light * (value + 17), light * (value + 35)
    return t, 0.0, 0.0, 0.0


@njit(cache=True)
def _coast(x, y, z, a, b, c, t):
    # Receding, independently occluding ridgelines.
    for layer in range(3):
        tf = (143.0 + 8 * layer - x) / a
        tl = (30.0 + 10 * layer - y) / b if b > 1.0e-6 else FAR
        hit = min(tf, tl)
        if hit >= t:
            continue
        u = y + b * hit if tf < tl else x + a * hit
        h = z + c * hit
        if tf <= tl and layer == 0 and abs(u) < 7.3 and h < 7.65:
            # Visible limit of the fixture, beyond the contact test lane.
            if h < 4.3 or u * u + (h - 3.65) ** 2 < 6.55**2:
                lit = abs(abs(u) - 4.0) < 0.24 and 5.1 < h < 5.65
                if lit:
                    return hit, 174.0, 226.0, 237.0
                return hit, 17.0, 34.0, 46.0
            return hit, 144.0, 165.0, 180.0
        w = u + 16 * layer
        slope = math.sin(w * 0.084 + 1.2 * layer)
        level = -3.0 + layer * 3.6 + (1.0 + layer * 0.29) * (2.2 + 3.9 * slope)
        level += (
            5.0 * _noise(w * 0.145, layer + 2.0) + 1.4 * _noise(w * 0.66, 1.1) + 0.36 * _noise(w * 3.0, 0.7)
        )
        if h > level:
            continue
        branches = _noise(u * 2.0, h * 2.0) + _noise(u * 7, h * 6.0)
        value = (
            56
            + 19 * layer
            + 12 * math.cos(w * 0.084 + 1.2 * layer)
            + 36 * _noise(u * 0.25, h * 0.28)
            + 32 * branches
        )
        return hit, value * 0.72 + 18 * layer, value * 1.10 + 19 + 15 * layer, value * 1.06 + 17 + 21 * layer
    return t, 0.0, 0.0, 0.0


@njit(cache=True)
def _ray(x, y, z, a, b, c):
    """Return first visible optical Z and shaded RGB for a forward ray."""
    t = FAR
    feature = 1
    if c < 0:
        water = (-3.8 - z) / c
        if water < t:
            t = water
            feature = 2
        surface = -z / c
        if surface < t and abs(y + surface * b) <= BARRIER_Y:
            t = surface
            feature = 3
    if abs(b) > 1e-9:
        edge = ((BARRIER_Y if b > 0 else -BARRIER_Y) - y) / b
        zz = z + edge * c
        xp = x + edge * a
        if 0 < edge < t and (-0.5 < zz < 0.73 or 1.0 < zz < 1.095 or (0.73 <= zz <= 1 and xp % 2.1 < 0.11)):
            feature = 4
            t = edge
    t_rib, phase = _arch(x, y, z, a, b, c)
    if 0 < t_rib < t and z + t_rib * c > -0.65:
        t = t_rib
        feature = 5
    if t > (143.0 - x) / a or feature <= 2:
        city, r, g, bl = _buildings(x, y, z, a, b, c, t)
        if city < t:
            feature = 6
            t = city
        hill, r2, g2, b2 = _coast(x, y, z, a, b, c, t)
        if hill < t:
            feature = 6
            t = hill
            r, g, bl = r2, g2, b2
    X, Y, Z = x + a * t, y + b * t, z + c * t
    if feature == 6:
        red, green, blue = r, g, bl
    elif feature == 3:
        red, green, blue = _asphalt(X, Y, t)
    elif feature == 4:
        factor = (0.67 if b > 0 else 1.0) * _shade(X, Y, Z)
        noise = _noise(X * 7, Z * 9) * 12
        v = 150 + 22 * Z + noise
        if Z > 1.05 or 0.66 < Z < 0.73:
            v = 216.0
        elif Z > 0.73 or 0.45 < Z < 0.55 or Z < 0.08 or X % 4.2 < 0.026:
            v = 70.0
        if X % 4.2 < 0.25 and 0.43 < Z < 0.6:
            red, green, blue = 190.0, 243.0, 246.0
        else:
            red, green, blue = v * factor * 0.95, v * factor, v * factor + 12
    elif feature == 5:
        red, green, blue = _concrete(X, Y, Z, phase)
    elif feature == 2:
        wave = 34 * _noise(X * 3.5, Y * 0.92) + 24 * _noise(X * 5.8, Y * 1.7)
        red, green, blue = 32 + wave, 142 + wave, 172 + wave
    else:
        inv = 1.0 / math.sqrt(a * a + b * b + c * c)
        red, green, blue = _sky(a * inv, b * inv, c * inv)
        return 0.0, red, green, blue
    haze = 1.0 - math.exp(-t * (0.0065 if feature in (1, 2, 6) else 0.0028))
    return t, red + (210.0 - red) * haze, green + (228.0 - green) * haze, blue + (243.0 - blue) * haze


@njit(cache=True)
def trace(transform, offset=0.0):
    """Synthetic raw (integer) or canonical simulator (+0.5) pixel centres."""
    pixels = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    depth = np.zeros((HEIGHT, WIDTH), np.float32)
    for j in range(HEIGHT):
        for i in range(WIDTH):
            u = (i + offset - WIDTH * 0.5) / FOCAL
            v = (j + offset - HEIGHT * 0.5) / FOCAL
            a = transform[0, 0] * u + transform[0, 1] * v + transform[0, 2]
            b = transform[1, 0] * u + transform[1, 1] * v + transform[1, 2]
            c = transform[2, 0] * u + transform[2, 1] * v + transform[2, 2]
            t, r, g, b = _ray(transform[0, 3], transform[1, 3], transform[2, 3], a, b, c)
            pixels[j, i, 0] = min(255, max(0, round(r)))
            pixels[j, i, 1] = min(255, max(0, round(g)))
            pixels[j, i, 2] = min(255, max(0, round(b)))
            depth[j, i] = t
    return pixels, depth


@njit(cache=True)
def deck(points):
    rgb = np.empty(points.shape, dtype=np.uint8)
    for i in range(len(points)):
        r, g, b = _asphalt(points[i, 0], points[i, 1], 10.0)
        rgb[i, 0] = max(0, min(255, round(r)))
        rgb[i, 1] = max(0, min(255, round(g)))
        rgb[i, 2] = max(0, min(255, round(b)))
    return rgb
