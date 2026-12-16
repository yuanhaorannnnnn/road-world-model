"""Only transport colour along registered rays. Cache a bounded working set of donors."""

from collections import OrderedDict

import numpy as np

from ..appearance import select_views
from ..parallax import INV_Z
from . import driver


def cloud(camera):
    return driver.load().Cloud(camera.points, camera.normals, camera.radii, camera.colors)


class Projection:
    def __init__(self, device, photo):
        self.camera = photo
        self.base = cloud(photo.base)
        self.context = cloud(photo.context) if photo.context is not None else None
        vertices, tri = photo.mesh
        self.contact = driver.load().Contact(vertices, tri)
        self.cache = OrderedDict()
        n, self.h, self.w = photo.layers.shape
        self.inverse = np.linalg.inv(photo.K)
        self.source_inverse = np.linalg.inv(photo.source_k)
        self.capacity = max(8, min(14, 104857600 // (self.w * self.h * 12)))

    def _load(self, index):
        bank = self.cache
        if index in bank:
            bank.move_to_end(index)
            return bank[index]
        while len(bank) >= self.capacity:
            bank.popitem(last=False)
        photo = self.camera
        extra = photo.parallax[index] if photo.parallax is not None else np.empty(0, np.uint8)
        bank[index] = driver.load().Donor(
            photo.pixels[index], photo.layers[index], photo.depths[index], extra
        )
        return bank[index]

    def draw(self, device, pose):
        photo = self.camera
        device.points(self.base, False)
        device.contact(self.contact)
        if self.context is not None:
            device.points(self.context, True)
        offset = pose[:3, 3] - photo.poses[:, :3, 3]
        d2 = np.sum(offset**2, axis=1)
        ids, primary = select_views(d2, photo.poses[:, :3, 2] @ pose[:3, 2], photo.groups)
        table = np.empty((len(ids), 26), dtype=np.float64)
        forward = table[:, :12].reshape(-1, 3, 4)
        forward[:, :, :3] = photo.source_optical[ids] @ pose[:3, :3] @ self.inverse
        forward[:, :, 3] = np.einsum("nij,nj->ni", photo.source_optical[ids], offset[ids])
        target = photo.K @ pose[:3, :3].T
        back = table[:, 12:24].reshape(-1, 3, 4)
        back[:, :, :3] = target @ photo.poses[ids, :3, :3] @ self.source_inverse[ids]
        back[:, :, 3] = -offset[ids] @ target.T
        table[:, 24] = 1.0 / (1.0 + d2[ids])
        table[:, 25] = photo.K[0, 0] / photo.source_k[ids, 0, 0]
        donors = [self._load(i) for i in ids]
        device.reproject(self.w, self.h, primary, donors, table, INV_Z, photo.parallax is not None)
        return [photo.views[i]["frame"] for i in ids]

    def metrics(self, views, totals, *, learned=False):
        _, projected, sky, contact, context, parallax, filled, missing, weight = totals
        n = self.camera.width * self.camera.height
        result = dict(
            views=views,
            supported_rgb_fraction=projected / n,
            angular_sky_fraction=sky / n,
            contact_projection_fraction=contact / n,
        )
        if self.context is not None:
            result.update(context_fraction=context / n)
        if self.camera.parallax is not None:
            result.update(parallax_fraction=parallax / n)
        if learned:
            result.update(
                learned_weight_mean=weight / (255 * n),
                interpolated_fraction=filled / n,
                model_over_missing_depth_fraction=missing / n,
                geometry="calibrated_guide_only",
            )
        return result

    @staticmethod
    def totals(depth, tags):
        t = tags[:, :, 0]
        missing = ~np.isfinite(depth)
        return tuple(
            map(
                int,
                (
                    depth.size - missing.sum(),
                    np.isin(t, (2, 5, 7)).sum(),
                    (t == 3).sum(),
                    ((t == 4) | (t == 5)).sum(),
                    ((t == 6) | (t == 7)).sum(),
                    (t == 8).sum(),
                    (tags[:, :, 3] > 0).sum(),
                    ((tags[:, :, 2] > 0) & missing).sum(),
                    tags[:, :, 2].sum(),
                ),
            )
        )
