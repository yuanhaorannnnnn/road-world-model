"""Uncalibrated single-return proxy. Material IDs are independent of map and actor IDs."""

from enum import IntEnum

import numpy as np


class Material(IntEnum):
    generic_surface = 0
    asphalt = 1
    lane_marking = 2
    vehicle_paint = 3
    vehicle_glass = 4
    vehicle_tire = 5
    vehicle_metal = 6
    vehicle_trim = 7
    vehicle_lamp = 8
    building = 9
    foliage = 10


# Relative diffuse reflectance, normal-incidence detection ceiling, retro gain.
_RESPONSE = np.array([
    (.32, .97, 1.),   # generic
    (.19, .95, 1.),   # asphalt
    (.65, .99, 1.5),  # marking
    (.51, .99, 1.),   # paint
    (.07, .48, 1.),   # glass
    (.09, .65, 1.),   # rubber
    (.47, .92, 1.),   # metal
    (.15, .82, 1.),   # trim
    (.68, .99, 1.6),  # lamp
    (.39, .97, 1.),   # building
    (.28, .83, 1.),   # foliage
])
_VEHICLE = np.array([
    Material.vehicle_paint, Material.vehicle_glass, Material.vehicle_trim,
    Material.vehicle_lamp, Material.vehicle_lamp, Material.vehicle_trim,
    Material.vehicle_metal, Material.vehicle_tire,
], dtype=np.uint8)


def vehicle_materials(kinds, count):
    if kinds is None:
        return np.zeros(count, np.uint8)
    kinds = np.asarray(kinds)
    if (kinds.shape != (count,) or kinds.dtype.kind not in "iu"
            or np.any(kinds < 0) or np.any(kinds >= len(_VEHICLE))):
        raise ValueError("expected one mesh material index 0..7 per triangle")
    return _VEHICLE[kinds]


def surface_materials(normals, material_class=None, survey_class=None, rgb=None):
    """Prefer explicit per-primitive IDs/names. Treat LAS survey classes as proxies."""
    count = len(normals)
    ids = np.zeros(count, dtype=np.uint8)
    if material_class is not None:
        values = np.broadcast_to(np.asarray(material_class), (count,))
        if values.dtype.kind in "US":
            names = values.astype(str)
            for kind in Material:
                ids[names == kind.name] = kind
        elif values.dtype.kind in "iu":
            known = (values >= 0) & (values < len(Material))
            ids[known] = values[known]
        else:
            raise ValueError("expected material names or integer IDs")
        return ids
    # Bound scratch space for ordered corridors. RGB is sRGB bytes or [0,1] floats.
    if rgb is not None and np.shape(rgb) == (count, 3):
        rgb = np.asarray(rgb)
        scale = 255 if rgb.dtype.kind == "f" and rgb.max(initial=0) <= 1 else 1
        for start in range(0, count, 131072):
            sl = slice(start, start + 131072)
            n = np.asarray(normals[sl], float)
            upright = abs(n[:, 2]) >= .88 * np.linalg.norm(n, axis=1)
            r, g, b = np.asarray(rgb[sl], np.float32).T * scale
            target = ids[sl]
            target[upright] = Material.asphalt
            target[upright & (r > 185) & (g > 160)] = Material.lane_marking
            target[~upright] = Material.building
            target[(g > r * 1.17) & (g > b * 1.12)] = Material.foliage
    if survey_class is not None:
        survey = np.broadcast_to(np.asarray(survey_class), (count,))
        ids[(survey == 2) & (ids != Material.lane_marking)] = Material.asphalt
        ids[(survey >= 3) & (survey <= 5)] = Material.foliage
        ids[survey == 6] = Material.building
    return ids


def physical_response(material, cosine, ranges_m, max_range_m):
    """Return compressed amplitude and Bernoulli probability before sampling."""
    rho, ceiling, retro = np.moveaxis(_RESPONSE[material], -1, 0)
    cosine = np.clip(cosine, 0., 1.)
    signal = rho * retro * cosine ** .8 / (1. + (ranges_m / 45.) ** 2)
    intensity = signal / (signal + .28)
    # Soft detection threshold plus receiver roll-off near the range gate.
    probability = ceiling * signal / (signal + .025) * (1. - .85 * (ranges_m / max_range_m) ** 6)
    return intensity, probability


def _mix(x):
    # SplitMix64 finalizer, wrapping array arithmetic, no mutable generator.
    x = (x ^ (x >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    x = (x ^ (x >> 27)) * np.uint64(0x94d049bb133111eb)
    return x ^ (x >> 31)


def beam_uniform(seed, start_s, beams):
    millis = round(start_s * 1000) % (1 << 64)
    key = _mix(_mix(np.array([seed], np.uint64)) ^ np.uint64(millis))
    bits = _mix(key + (beams.astype(np.uint64) + 1) * np.uint64(0x9e3779b97f4a7c15))
    return (bits >> 11).astype(float) * (2. ** -53)
