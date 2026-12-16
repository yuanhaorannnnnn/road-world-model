"""Material and draw lists shared by calibrated mesh cameras."""

from itertools import count

import numpy as np

from .driver import retain

# Accessed under driver.transaction(). A single depth map is shared across
# worlds, never across two different lighting or asset identities.
_serial = count(1)
_active_light = None
IDENTITY = np.eye(4, dtype=np.float32)
EMPTY = np.empty(0, dtype=np.int32)


def texture(device, owner, pixels, tiled=False):
    if pixels.shape[-1] == 3:
        rgba = np.full((*pixels.shape[:2], 4), 255, np.uint8)
        rgba[:, :, :3] = pixels
        pixels = rgba
    return retain(owner, device.texture(pixels, tiled))


class Lighting:
    def __init__(self, sun, sky, noise, water, *, city, road=0.0):
        self.key = next(_serial)
        self.sun = sun
        self.sky = sky
        self.noise = noise
        self.water = water
        self.city = city
        self.road = road

    def draw(self, device, pose, centre, span, shadows, visible):
        global _active_light
        key = (self.key, *centre, span)
        height = self.water if self.water is not None else -1e6
        mirror = self.water is not None and pose[2, 3] > height + 0.02
        setup = np.array([*self.sun, *centre, span, self.road, height], np.float32)
        bindings = np.array([self.sky, self.noise, int(self.city), int(mirror)], np.int32)
        if key != _active_light:
            _active_light = None
            device.environment(setup, bindings, *shadows(), True)
            _active_light = key
        device.environment(setup, bindings, *visible(), False)
