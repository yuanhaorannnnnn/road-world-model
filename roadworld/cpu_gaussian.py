"""CPU display of the static visual field exported by Roadworld.

A binary PLY carries the anisotropic Gaussians and channel-major real SH.
The optional six LDR cube faces are the same assets served to WebGL. No
checkpoint import, Torch, StreetCrafter or GPU initialization on this path.
Accumulated depth is a diagnostic of the visual model only.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import re

import numpy as np
from numba import njit
from PIL import Image

from .camera import _rigid_transform
from .protocol import CameraFrame
from .render_worker import allow_parallel, helper
from .scene import file_sha256

BACKEND = "roadworld.cpu-gaussian.v1"
MAX_SPLATS = 2_000_000
SKY = tuple(f"sky{i}.png" for i in range(6))


def names(degree):
    return [
        "x",
        "y",
        "z",
        "nx",
        "ny",
        "nz",
        *(f"f_dc_{j}" for j in range(3)),
        *(f"f_rest_{j}" for j in range(3 * ((degree + 1) ** 2 - 1))),
        "opacity",
        *(f"scale_{j}" for j in range(3)),
        *(f"rot_{j}" for j in range(4)),
    ]


def load_vertices(path, count):
    # Only read the fixed binary schema emitted by build_preview.export_scene.
    if type(count) is not int or not 1 <= count <= MAX_SPLATS:
        raise ValueError("invalid static Gaussian count")
    with Path(path).open("rb") as f:
        head = f.read(8192)
        idx = head.find(b"end_header\n")
        if idx < 0:
            raise ValueError("invalid PLY header")
        fields = head[:idx].decode("ascii").splitlines()
        expected = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
        if fields[:3] != expected:
            raise ValueError("unexpected PLY encoding or count")
        degree = next((d for d in (0, 1, 2) if fields[3:] == ["property float " + k for k in names(d)]), None)
        if degree is None:
            raise ValueError("expected full static SH coefficients in Roadworld order")
        n = len(fields) - 3
        start = idx + len(b"end_header\n")
        if f.seek(0, 2) != start + n * count * 4:
            raise ValueError("inconsistent PLY byte count")
        f.seek(start)
        records = np.fromfile(f, dtype="<f4", count=n * count).reshape(count, n)
    scale = records[:, -7:-4]
    if (
        not np.isfinite(records).all()
        or np.max(np.abs(records)) > 1.0e7
        or np.max(scale) > 8
        or np.min(scale) < -30
        or np.any(np.linalg.norm(records[:, -4:], axis=1) < 1.0e-8)
    ):
        raise ValueError("invalid Gaussian parameters")
    return records


def load_sky(files):
    if not any(key in files for key in SKY):
        return np.zeros((6, 1, 1, 3), np.uint8)
    if not all(key in files for key in SKY):
        raise ValueError("incomplete cube map")
    sides = []
    for label in SKY:
        with Image.open(files[label]) as frame:
            if (
                frame.format != "PNG"
                or frame.mode != "RGB"
                or frame.width != frame.height
                or not 1 <= frame.width <= 512
            ):
                raise ValueError("expected square RGB sky faces")
            sides.append(np.asarray(frame))
    return np.stack(sides)


@njit(cache=True, nogil=True)
def _covariance(data):
    # C = R diag(exp(2s)) R^T. Store its six entries in world space.
    out = np.empty((len(data), 7), np.float32)
    for i in range(len(data)):
        q = data[i]
        w, x, y, z = q[-4], q[-3], q[-2], q[-1]
        k = 2.0 / (w * w + x * x + y * y + z * z)
        a, b, c = 1 - k * (y * y + z * z), k * (x * y - z * w), k * (x * z + y * w)
        d, e, f = k * (x * y + z * w), 1 - k * (x * x + z * z), k * (y * z - x * w)
        g, h, j = k * (x * z - y * w), k * (y * z + x * w), 1 - k * (x * x + y * y)
        u, v, t = math.exp(2.0 * q[-7]), math.exp(2.0 * q[-6]), math.exp(2.0 * q[-5])
        out[i, 0] = a * a * u + b * b * v + c * c * t
        out[i, 1] = a * d * u + b * e * v + c * f * t
        out[i, 2] = a * g * u + b * h * v + c * j * t
        out[i, 3] = d * d * u + e * e * v + f * f * t
        out[i, 4] = d * g * u + e * h * v + f * j * t
        out[i, 5] = g * g * u + h * h * v + j * j * t
        out[i, 6] = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, q[-8]))))
    return out


@njit(cache=True, inline="always")
def _sh(row, channel, x, y, z):
    # The fit interface accepts real spherical harmonics through degree two.
    n = (len(row) - 17) // 3
    result = 0.5 + 0.28209479177387814 * row[6 + channel]
    if n:
        i = 9 + n * channel
        result += 0.4886025119029199 * (-y * row[i] + z * row[i + 1] - x * row[i + 2])
        if n == 8:
            result += 1.0925484305920792 * (x * y * row[i + 3] - y * z * row[i + 4] - x * z * row[i + 6])
            result += (
                0.31539156525252005 * (3 * z * z - 1) * row[i + 5]
                + 0.5462742152960396 * (x * x - y * y) * row[i + 7]
            )
    return max(0.0, result)


@njit(cache=True, nogil=True)
def _project(data, cov, pose, K, w, h):
    # Project the full covariance using the pinhole Jacobian, including the
    # classic 0.3 px² low-pass footprint. Sort only non-empty footprints.
    records = np.empty((len(data), 13), np.float32)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    m = 0
    for i in range(len(data)):
        q = data[i]
        x, y, z = q[0] - pose[0, 3], q[1] - pose[1, 3], q[2] - pose[2, 3]
        Z = x * pose[0, 2] + y * pose[1, 2] + z * pose[2, 2]
        if Z <= 0.1 or Z >= 1000 or cov[i, 6] < 1.0 / 255:
            continue
        nx = (x * pose[0, 0] + y * pose[1, 0] + z * pose[2, 0]) / Z
        ny = (x * pose[0, 1] + y * pose[1, 1] + z * pose[2, 1]) / Z
        u, v = fx * nx + cx, fy * ny + cy
        nx = max((-cx - 0.15 * w) / fx, min((1.15 * w - cx) / fx, nx))
        ny = max((-cy - 0.15 * h) / fy, min((1.15 * h - cy) / fy, ny))
        a = (pose[0, 0] - nx * pose[0, 2]) * fx / Z
        b = (pose[1, 0] - nx * pose[1, 2]) * fx / Z
        c = (pose[2, 0] - nx * pose[2, 2]) * fx / Z
        d = (pose[0, 1] - ny * pose[0, 2]) * fy / Z
        e = (pose[1, 1] - ny * pose[1, 2]) * fy / Z
        f = (pose[2, 1] - ny * pose[2, 2]) * fy / Z
        S = cov[i]
        p = S[0] * a + S[1] * b + S[2] * c
        r = S[1] * a + S[3] * b + S[4] * c
        t = S[2] * a + S[4] * b + S[5] * c
        xx = a * p + b * r + c * t + 0.3
        xy = d * p + e * r + f * t
        yy = (
            S[0] * d * d
            + S[3] * e * e
            + S[5] * f * f
            + 2 * (S[1] * d * e + S[2] * d * f + S[4] * e * f)
            + 0.3
        )
        det = xx * yy - xy * xy
        if det <= 0 or xx <= 0 or yy <= 0:
            continue
        mean = (xx + yy) * 0.5
        radius = math.ceil(3.0 * math.sqrt(mean + math.sqrt(max(0.01, mean * mean - det))))
        if u + radius <= 0 or v + radius <= 0 or u - radius >= w or v - radius >= h:
            continue
        norm = 1.0 / math.sqrt(x * x + y * y + z * z)
        rec = records[m]
        rec[0] = Z
        rec[1] = u
        rec[2] = v
        rec[3] = yy / det
        rec[4] = -xy / det
        rec[5] = xx / det
        rec[6] = radius
        rec[7] = S[6]
        rec[8] = 2.0 * math.log(255.0 * S[6])
        rec[9] = 1.0 / yy
        for k in range(3):
            rec[10 + k] = _sh(q, k, x * norm, y * norm, z * norm)
        m += 1
    return records[:m]


@njit(cache=True, nogil=True)
def _over(layers, order, image, closed, row, stride):
    h, w = image.shape[:2]
    # For each scanline, bound x by the actual ellipse at the alpha cutoff.
    # Keep 16px tile edges for compatibility with the measured reference.
    for n in order:
        q = layers[n]
        depth, u, v, A, B, C, radius, opacity, clip, inv_y = (
            q[0],
            q[1],
            q[2],
            q[3],
            q[4],
            q[5],
            q[6],
            q[7],
            q[8],
            q[9],
        )
        x0 = max(0, 16 * math.floor((u - radius) / 16.0))
        x1 = min(w, 16 * math.ceil((u + radius) / 16.0))
        dy_limit = math.sqrt(clip / inv_y)
        y0 = max(0, 16 * math.floor((v - radius) / 16.0), math.ceil(v - dy_limit - 0.501))
        y1 = min(h, 16 * math.ceil((v + radius) / 16.0), math.floor(v + dy_limit + 0.501))
        for iy in range(y0 + (row - y0) % stride, y1, stride):
            dy = iy + 0.5 - v
            sq = clip - dy * dy * inv_y
            if sq < 0:
                continue
            span = math.sqrt(sq / A)
            mid = u - B * dy / A
            lo = max(x0, math.ceil(mid - span - 0.501))
            hi = min(x1, math.floor(mid + span + 0.501))
            for ix in range(lo, hi):
                if closed[iy, ix]:
                    continue
                dx = ix + 0.5 - u
                power = 0.5 * (dx * (A * dx + 2 * B * dy) + C * dy * dy)
                if power < 0:
                    continue
                alpha = min(0.999, opacity * math.exp(-power))
                if alpha < 1.0 / 255:
                    continue
                dst = image[iy, ix]
                weight = (1.0 - dst[3]) * alpha
                if dst[3] + weight >= 0.9999:
                    closed[iy, ix] = 1
                    continue
                dst[0] += weight * q[10]
                dst[1] += weight * q[11]
                dst[2] += weight * q[12]
                dst[3] += weight
                dst[4] += weight * depth


@njit(cache=True, inline="always")
def _cube(x, y, z):
    a, b, c = abs(x), abs(y), abs(z)
    if a >= b and a >= c:
        return (0, -z / a, -y / a) if x >= 0 else (1, z / a, -y / a)
    if b >= c:
        return (2, x / b, z / b) if y >= 0 else (3, x / b, -z / b)
    return (4, x / c, -y / c) if z >= 0 else (5, -x / c, -y / c)


@njit(cache=True, nogil=True)
def _compose(image, cube, rays, rgb, row, stride):
    h, w = image.shape[:2]
    side = cube.shape[1]
    for y in range(row, h, stride):
        for x in range(w):
            sample = image[y, x]
            alpha = sample[3]
            sample[4] = sample[4] / alpha if alpha >= 0.1 else np.nan
            rem = 1.0 - alpha
            if rem > 0.0 and side:
                u, v = x + 0.5, y + 0.5
                face, a, b = _cube(
                    rays[0, 0] * u + rays[0, 1] * v + rays[0, 2],
                    rays[1, 0] * u + rays[1, 1] * v + rays[1, 2],
                    rays[2, 0] * u + rays[2, 1] * v + rays[2, 2],
                )
                a = min(side - 1.0, max(0.0, (a + 1.0) * 0.5 * side - 0.5))
                b = min(side - 1.0, max(0.0, (b + 1.0) * 0.5 * side - 0.5))
                x0, y0 = int(a), int(b)
                x1, y1 = min(side - 1, x0 + 1), min(side - 1, y0 + 1)
                a -= x0
                b -= y0
                for k in range(3):
                    sky = (1.0 - b) * ((1.0 - a) * cube[face, y0, x0, k] + a * cube[face, y0, x1, k]) + b * (
                        (1.0 - a) * cube[face, y1, x0, k] + a * cube[face, y1, x1, k]
                    )
                    rgb[y, x, k] = min(255.0, sample[k] * 255.0 + sky * rem + 0.5)
            else:
                for k in range(3):
                    rgb[y, x, k] = min(255.0, sample[k] * 255.0 + 0.5)


def _draw_rows(layers, order, buf, closed, sky, rays, rgb, row, stride):
    _over(layers, order, buf, closed, row, stride)
    _compose(buf, sky, rays, rgb, row, stride)


@dataclass(frozen=True)
class Cloud:
    data: np.ndarray
    cov: np.ndarray
    sky: np.ndarray

    @classmethod
    def read(cls, files, count):
        records = load_vertices(files["background.ply"], count)
        return cls(records, _covariance(records), load_sky(files))


class PortableCamera:
    def __init__(self, cloud, calibration, *, max_pixels=8_500_000):
        self.cloud = cloud
        self.background_count = len(cloud.data)
        self.width = calibration["width"]
        self.height = calibration["height"]
        self.ego_from_camera = _rigid_transform(calibration["ego_from_camera"], "ego_from_camera")
        self.K = np.asarray(calibration["K"], dtype=np.float64)
        if (
            type(self.width) is not int
            or type(self.height) is not int
            or min(self.width, self.height) <= 0
            or self.width * self.height > max_pixels
            or self.K.shape != (3, 3)
            or not np.isfinite(self.K).all()
            or min(self.K[0, 0], self.K[1, 1]) < 1.0e-4
            or np.max(np.abs(self.K)) > 1.0e6
            or self.K[0, 1]
            or self.K[1, 0]
            or not np.allclose(self.K[2], [0.0, 0.0, 1.0])
        ):
            raise ValueError("invalid portable camera pinhole")
        self.inverse = np.linalg.inv(self.K)
        self.parallel = allow_parallel()

    def camera_pose(self, world_from_ego, sample_time_s, world_from_camera):
        if not math.isfinite(sample_time_s):
            raise ValueError("nonfinite timestamp")
        pose = (
            _rigid_transform(world_from_ego, "ego") @ self.ego_from_camera
            if world_from_camera is None
            else _rigid_transform(world_from_camera, "camera")
        )
        if np.max(np.abs(pose[:3, 3])) > 1.0e7:
            raise ValueError("out-of-range world coordinates")
        return pose

    def draw(self, world_from_ego, sample_time_s, *, world_from_camera=None):
        pose = self.camera_pose(world_from_ego, sample_time_s, world_from_camera)
        cloud = self.cloud
        layers = _project(cloud.data, cloud.cov, np.ascontiguousarray(pose), self.K, self.width, self.height)
        order = np.argsort(layers[:, 0], kind="stable")
        buf = np.zeros((self.height, self.width, 5), np.float32)
        closed = np.zeros((self.height, self.width), np.uint8)
        rgb = np.empty((self.height, self.width, 3), np.uint8)
        args = layers, order, buf, closed, cloud.sky, pose[:3, :3] @ self.inverse, rgb
        if self.parallel:
            # Both row sets see exactly the same stable front-to-back order.
            odd = helper.submit(_draw_rows, *args, 1, 2)
            _draw_rows(*args, 0, 2)
            odd.result()
        else:
            _draw_rows(*args, 0, 1)
        return CameraFrame(rgb, buf[:, :, 4].copy(), buf[:, :, 3].copy(), pose, sample_time_s)


def load_model(package, manifest):
    info = manifest["splat_preview"]
    n = manifest["gaussian_binding"]["background_count"]
    if info["splats"] != n:
        raise ValueError("Gaussian count differs from road binding")
    files = {}
    for key, name in info["assets"].items():
        if key not in ("background.ply", "centres.ply", *SKY) or name != "splat-" + key:
            raise ValueError("unexpected splat asset")
        path = (package / name).resolve(strict=True)
        if not path.is_relative_to(package.resolve()) or file_sha256(path) != manifest["derived_sha256"].get(
            name
        ):
            raise ValueError("changed static Gaussian asset")
        files[key] = path
    if "background.ply" not in files:
        raise ValueError("a full background PLY is required")
    return Cloud.read(files, n)


def metadata(manifest, backend, mode):
    rgb = manifest["rgb"]
    if not re.fullmatch(r"[a-f0-9]{64}", str(rgb["checkpoint_sha256"])):
        raise ValueError("expected upstream training digest")
    return dict(
        backend=backend,
        checkpoint_sha256=rgb["checkpoint_sha256"],
        asset_sha256=manifest["derived_sha256"]["splat-background.ply"],
        checkpoint_format=rgb["checkpoint_format"],
        rasterize_mode=mode,
        world_from_gaussian=np.eye(4).tolist(),
    )


def open_camera(package, manifest, config):
    model = load_model(package, manifest)
    return PortableCamera(model, config), metadata(manifest, BACKEND, "cpu_classic")
