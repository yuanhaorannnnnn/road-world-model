"""A fitted vehicle's radiance is restricted to visible pixels of its shell."""

from collections import OrderedDict
import weakref

import numpy as np

from ..actor_projection import bearing
from . import driver


class ObjectCache:
    def __init__(self):
        self.cache = OrderedDict()
        self.bytes = 0

    def get(self, model):
        key = id(model)
        if key in self.cache:
            ref, asset, cost = self.cache.pop(key)
            if ref() is model:
                self.cache[key] = (ref, asset, cost)
                return asset
            self.bytes -= cost
        table = np.column_stack((model.xyz, model.covariance.reshape(-1, 9), model.rgba))
        guide = model.guide
        colors = guide.colours if guide else np.empty((0, 4), np.uint8)
        prior = guide.moments if guide else np.empty((0, 2), np.float32)
        cost = table.nbytes + colors.nbytes + prior.nbytes
        while self.cache and self.bytes + cost > 256 * 1024**2:
            _, (_, _, retired) = self.cache.popitem(last=False)
            self.bytes -= retired
        asset = driver.load().Object(table, colors, prior)
        self.cache[key] = (weakref.ref(model), asset, cost)
        self.bytes += cost
        return asset


# The process-wide camera transaction serializes this bounded cache.
_cache = ObjectCache()


def views(model, camera):
    guide = model.guide
    if guide is None:
        return 1.0, np.empty((0, 13), float), np.empty((0, 3), np.int32)
    eye = bearing(camera)
    direction = np.stack([bearing(m) for m in guide.matrices])
    weight = np.clip(direction @ eye, 0.0, 1.0)
    gain = float(weight.max()) ** 4
    if gain <= 1e-6:
        return 0.0, np.empty((0, 13), float), np.empty((0, 3), np.int32)
    ids = np.argsort(-weight, kind="stable")[:3]
    inverse = np.linalg.inv(camera)
    transforms = guide.intrinsics[ids] @ (guide.matrices[ids] @ inverse)[:, :3]
    table = np.column_stack((transforms.reshape(-1, 12), weight[ids] ** 8))
    start = np.r_[0, np.cumsum(guide.shapes.prod(axis=1))[:-1]]
    return gain, table, np.column_stack([guide.shapes[ids], start[ids]]).astype(np.int32)


def paint(device, items, pose, appearances):
    result = {}
    view = np.linalg.inv(pose)
    for slot, obj in enumerate(items):
        model = appearances.get(obj.actor_id)
        if model is None:
            continue
        field = _cache.get(model)
        transform = view @ obj.pose
        transform[:3, :3] *= np.asarray(obj.half_extents)[None, :] * 2 / model.size[None, :]
        gain, table, images = views(model, transform)
        count, skip, weight, peak = device.skin(
            slot, obj.actor_id, field, transform[:3], gain, table, images
        )
        entry = dict(visible_pixels=count, appearance_weight=weight, status="occluded")
        if count:
            if skip:
                entry.update(status="shell_only_budget")
            else:
                entry.update(status="layered" if weight else "shell_only")
                if model.guide:
                    entry.update(bearing_weight=gain, projection_weight=peak)
        result[str(obj.actor_id)] = entry
    return result
