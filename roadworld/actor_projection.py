"""Project masked fitting colours using the object layer only.

Optical moments below are internal to the appearance estimator. They are never
written into the camera's depth, contact, or scanning result.
"""

from dataclasses import dataclass
from numba import njit
import numpy as np


@njit(cache=True)
def _range(ids, pixels, kernel, opacity, depth, variance, n):
    moments = np.zeros((n, 3), np.float32)
    for j in range(len(ids)):
        i = ids[j]
        p = pixels[j]
        w = (1.0 - moments[p, 2]) * kernel[j] * opacity[i]
        moments[p, 0] += w * depth[i]
        moments[p, 1] += w * (depth[i] * depth[i] + variance[i])
        moments[p, 2] += w
    for i in range(n):
        if moments[i, 2] > 1.0e-6:
            moments[i, 0] /= moments[i, 2]
            moments[i, 1] = max(0.0, moments[i, 1] / moments[i, 2] - moments[i, 0] * moments[i, 0])
    return moments


def ranges(stencil, model, matrix):
    direction = matrix[2, :3]
    z = model.xyz @ direction + matrix[2, 3]
    var = np.einsum("j,ijk,k->i", direction, model.covariance, direction)
    return _range(
        stencil.indices,
        stencil.pixels,
        stencil.kernel,
        model.rgba[:, 3],
        z,
        var,
        stencil.height * stencil.width,
    )


def bearing(matrix):
    centre = np.linalg.inv(matrix)[:3, 3]
    return centre / max(np.linalg.norm(centre), 1.0e-6)


@dataclass(frozen=True)
class Colours:
    matrices: np.ndarray
    intrinsics: np.ndarray
    shapes: np.ndarray
    colours: np.ndarray
    moments: np.ndarray

    def validate(self):
        n = len(self.shapes)
        if not 1 <= n <= 240 or self.shapes.shape != (n, 2) or self.shapes.dtype != np.int32:
            raise ValueError("invalid camera table")
        if (self.shapes < 1).any() or (self.shapes > 1920).any():
            raise ValueError("invalid crop")
        count = int(self.shapes.prod(axis=1).sum())
        if count > 32_000_000:
            raise ValueError("colour atlas exceeds budget")
        for a, shape, dtype in (
            (self.matrices, (n, 4, 4), np.float64),
            (self.intrinsics, (n, 3, 3), np.float64),
            (self.colours, (count, 4), np.uint8),
            (self.moments, (count, 2), np.float32),
        ):
            if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
                raise ValueError("invalid colour atlas")
        if np.any(abs(np.linalg.det(self.matrices[:, :3, :3]) - 1) > 1e-5):
            raise ValueError("invalid object poses")
        return self

    @classmethod
    def build(cls, views, model):
        train = [v for v in views if v.split == "fit"]
        photos = []
        depths = []
        for view in train:
            data = ranges(view.footprint(model), model, view.camera_from_object)
            target = view.target.reshape(-1, 5)
            rgba = target[:, :4].copy()
            rgba[:, :3] /= np.maximum(rgba[:, 3:4], 1e-6)
            rgba[:, 3] *= data[:, 2] * target[:, 4]
            rgba[rgba[:, 3] <= 0, :3] = 0.0
            photos.append(np.rint(rgba.clip(0, 1) * 255).astype(np.uint8))
            depths.append(data[:, :2])
        return cls(
            np.stack([v.camera_from_object for v in train]),
            np.stack([v.K for v in train]),
            np.array([v.target.shape[:2] for v in train], np.int32),
            np.concatenate(photos),
            np.concatenate(depths),
        ).validate()

    def apply(self, model, stencil, camera, k, raw):
        import cv2

        eye = bearing(camera)
        directions = np.stack([bearing(m) for m in self.matrices])
        direction_weight = np.clip(directions @ eye, 0.0, 1.0)
        angle = float(direction_weight.max())
        gain = angle**4
        if gain <= 1e-6:
            return raw, dict(bearing_weight=0.0, projection_weight=0.0)
        active = np.flatnonzero(raw[:, :, 3].ravel() > 0.005)
        if not len(active):
            return raw, dict(bearing_weight=gain, projection_weight=0.0)
        depth = ranges(stencil, model, camera)[active]
        xy = np.column_stack(
            (active % stencil.width + 0.5, active // stencil.width + 0.5, np.ones(len(active)))
        )
        position = (xy @ np.linalg.inv(k).T) * depth[:, 0:1]
        inverse = np.linalg.inv(camera)
        accumulated = np.zeros((len(active), 3))
        mass = np.zeros(len(active))
        peak = np.zeros_like(mass)
        offsets = np.cumsum(self.shapes.prod(axis=1))
        for i in np.argsort(-direction_weight, kind="stable")[:3]:
            relative = self.matrices[i] @ inverse
            xyz = position @ relative[:3, :3].T + relative[:3, 3]
            uv = xyz @ self.intrinsics[i].T
            grid = (uv[:, :2] / np.maximum(uv[:, 2:], 0.05) - 0.5).astype(np.float32)
            h, w = self.shapes[i]
            # OpenCV limits each dimension to 32766; use a tiled grid for
            # close-ups instead of making a very tall destination image.
            begin, end = int(offsets[i] - h * w), int(offsets[i])

            def fetch(data):
                m = data[begin:end].reshape(h, w, -1)
                chunks = [
                    cv2.remap(m, g[:, None, :], None, cv2.INTER_LINEAR)[:, 0]
                    for g in np.array_split(grid, 1 + len(grid) // 30000)
                ]
                return np.concatenate(chunks).astype(np.float64)

            color = fetch(self.colours) / 255.0
            prior = fetch(self.moments)
            difference = xyz[:, 2] - prior[:, 0]
            variance = np.maximum(prior[:, 1] + depth[:, 1], 1.0e-5)
            reliability = (
                (xyz[:, 2] > 0.05)
                * color[:, 3]
                * np.exp(-0.5 * difference**2 / variance)
                * direction_weight[i] ** 8
            )
            mass += reliability
            peak = np.maximum(peak, reliability)
            accumulated += reliability[:, None] * color[:, :3]
        out = raw.copy().reshape(-1, 4)
        color = accumulated / np.maximum(mass[:, None], 1e-8)
        out[active, :3] += (color * out[active, 3:] - out[active, :3]) * peak[:, None]
        return out.reshape(raw.shape), dict(bearing_weight=gain, projection_weight=float(peak.mean()))
