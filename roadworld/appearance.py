"""Project masked calibrated images onto supported optical depths.

This optional CPU adapter provides view-dependent colour only. Physics and
LiDAR still use the immutable road package. No capture timeline is replayed.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

from numba import njit
import numpy as np

from .camera import _rigid_transform
from .composite import _clip_near, _NEAR
from .point_camera import PointCamera
from .protocol import CameraFrame
from .render_worker import allow_parallel, helper
from .scene import file_sha256

STATIC = 1
SKY = 2
FILES = ("pixels.npy", "layers.npy", "depths.npy")
CONTEXT = "context.npz"
PARALLAX = "parallax.npy"


@njit(cache=True, nogil=True)
def _mesh_depth(faces, k, height, width):
    depth = np.full((height, width), np.inf, np.float32)
    for face in faces:
        a, b, c = face
        ax, ay = a[0] * k[0, 0] / a[2] + k[0, 2], a[1] * k[1, 1] / a[2] + k[1, 2]
        bx, by = b[0] * k[0, 0] / b[2] + k[0, 2], b[1] * k[1, 1] / b[2] + k[1, 2]
        cx, cy = c[0] * k[0, 0] / c[2] + k[0, 2], c[1] * k[1, 1] / c[2] + k[1, 2]
        left, right = (
            max(0, math.floor(min(ax, bx, cx))),
            min(width, math.ceil(max(ax, bx, cx))),
        )
        top, bottom = (
            max(0, math.floor(min(ay, by, cy))),
            min(height, math.ceil(max(ay, by, cy))),
        )
        area = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if right <= left or bottom <= top or abs(area) < 1e-9:
            continue
        for y in range(top, bottom):
            for x in range(left, right):
                u, v = x + 0.5 - cx, y + 0.5 - cy
                wa = ((by - cy) * u + (cx - bx) * v) / area
                wb = ((cy - ay) * u + (ax - cx) * v) / area
                wc = 1.0 - wa - wb
                if min(wa, wb, wc) < -1e-8:
                    continue
                inverse_z = wa / a[2] + wb / b[2] + wc / c[2]
                if inverse_z > 0:
                    depth[y, x] = min(depth[y, x], 1.0 / inverse_z)
    return depth


def contact_depth(mesh, pose, k, height, width):
    vertices, triangles = mesh
    optical = (vertices - pose[:3, 3]) @ pose[:3, :3]
    valid = optical[:, 2] >= _NEAR
    # Discard whole behind-camera triangles. Clip only ones crossing the near plane.
    states = valid[triangles]
    faces = optical[triangles[states.all(1)]]
    clipped = [face for tri in triangles[states.any(1) & ~states.all(1)] for face in _clip_near(optical[tri])]
    if clipped:
        faces = np.concatenate([faces, clipped])
    return _mesh_depth(faces, k, height, width)


def with_contact(raw, mesh, k):
    ground = contact_depth(mesh, raw.world_from_camera, k, *raw.depth_z_m.shape)
    # Points with measured surface support take precedence at near-equal depths.
    # Only the real mesh may add coverage. Imagery never supplies a depth.
    covered = np.isfinite(ground) & (~np.isfinite(raw.depth_z_m) | (ground + 0.24 < raw.depth_z_m))
    depth = np.where(covered, ground, raw.depth_z_m)
    return depth, covered


def extend_depth(raw, depth, context, *, precomputed=None):
    """A visual estimate at missing rays only. Never feed it to actor occlusion."""
    if context is None:
        return None
    # The primary layer has already applied the rig extrinsic or the
    # viewer override. Reuse that optical pose, never treat it as ego.
    auxiliary = (
        precomputed
        if precomputed is not None
        else context.draw(None, 0.0, world_from_camera=raw.world_from_camera)
    )
    added = ~np.isfinite(depth) & np.isfinite(auxiliary.depth_z_m)
    depth[added] = auxiliary.depth_z_m[added]
    raw.rgb[added] = auxiliary.rgb[added]
    return added


@njit(cache=True, nogil=True)
def _project(
    rgb,
    depth,
    transforms,
    weights,
    indices,
    pixels,
    layers,
    depths,
    source=None,
    contributors=None,
    primary_count=4,
    start=0,
    step=1,
):
    height, width = depth.shape
    rows, cols = layers.shape[1:]
    textured = 0
    sky = 0
    for y in range(start, height, step):
        for x in range(width):
            distance = depth[y, x]
            known = np.isfinite(distance)
            red = green = blue = total = 0.0
            for i in range(len(indices)):
                if i == primary_count and total > 0:
                    break
                f = indices[i]
                m = transforms[i]
                # Translation divided by optical Z for geometry. At infinity
                # (sky) the source and target rays share direction only.
                scale = 1.0 / distance if known else 0.0
                d = m[2, 0] * (x + 0.5) + m[2, 1] * (y + 0.5) + m[2, 2] + scale * m[2, 3]
                if d < 1e-6:
                    continue
                u = (m[0, 0] * (x + 0.5) + m[0, 1] * (y + 0.5) + m[0, 2] + scale * m[0, 3]) / d
                v = (m[1, 0] * (x + 0.5) + m[1, 1] * (y + 0.5) + m[1, 2] + scale * m[1, 3]) / d
                if u < 0 or v < 0 or u >= cols or v >= rows:
                    continue
                a, b = int(v), int(u)
                layer = layers[f, a, b]
                if known:
                    if layer != STATIC:
                        continue
                    source_z = depths[f, a, b]
                    delta = abs(source_z - distance * d)
                    # The support radius is capped at .24 m. Reject occlusions
                    # further apart than that plus a two-pixel footprint.
                    tolerance = 0.24 + source_z * (2.0 / cols)
                    if not np.isfinite(source_z) or delta > tolerance:
                        continue
                    w = weights[i] / (1.0 + 4.0 * (delta / tolerance) ** 2)
                else:
                    if layer != SKY:
                        continue
                    w = weights[i]
                if contributors is not None:
                    contributors[y, x] |= 1 << i
                red += w * pixels[f, a, b, 0]
                green += w * pixels[f, a, b, 1]
                blue += w * pixels[f, a, b, 2]
                total += w
            if total > 0:
                rgb[y, x, 0] = round(red / total)
                rgb[y, x, 1] = round(green / total)
                rgb[y, x, 2] = round(blue / total)
                if known:
                    textured += 1
                    if source is not None:
                        source[y, x] = 5 if source[y, x] == 4 else 7 if source[y, x] == 6 else 2
                else:
                    sky += 1
                    if source is not None:
                        source[y, x] = 3
    return textured, sky


@dataclass(frozen=True)
class ProjectedFrame(CameraFrame):
    reprojection: dict | None = None
    ray_source: np.ndarray | None = None
    contributors: np.ndarray | None = None

    def actor_depth(self):
        if self.ray_source is None or not (self.reprojection or {}).get("context_fraction"):
            return self.depth_z_m
        return np.where(self.ray_source >= 6, np.nan, self.depth_z_m)


def load_mesh(package, manifest):
    with np.load(package / manifest["contact"]["mesh"], allow_pickle=False) as mesh:
        return mesh["vertices"], mesh["triangles"]


def select_views(d2, cosines, groups):
    """Choose base direction by the nearest exposure of each visible sensor.

    Use at most four base exposures and four alternates. Preserve the base
    colour whenever possible. Eight slots fit the per-pixel provenance mask.
    """
    by_sensor = {}
    for i in np.argsort(d2, kind="stable"):
        if cosines[i] > 0:
            by_sensor.setdefault(groups[i], []).append(i)
    if not by_sensor:
        return np.empty(0, dtype=np.int64), 0
    main, *other = sorted(by_sensor.values(), key=lambda ids: -cosines[ids[0]])
    alternate = [ids[j] for j in range(4) for ids in other if len(ids) > j]
    return np.asarray(main[:4] + alternate[:4], dtype=np.int64), min(4, len(main))


class ProjectiveCamera:
    def __init__(self, package, manifest, config, directory, *, origin=None):
        self.parallel = allow_parallel()
        self.base = PointCamera(package / manifest["lidar"]["surface"], config)
        self.mesh = load_mesh(package, manifest)
        self.width, self.height, self.K = self.base.width, self.base.height, self.base.K
        self.ego_from_camera = self.base.ego_from_camera
        self.directory = Path(directory).resolve()
        index = (self.directory / "index.json").read_bytes()
        self.appearance_sha256 = sha256(index).hexdigest()
        doc = json.loads(index)
        world, version = origin or (manifest["id"], file_sha256(package / "manifest.json"))
        if (
            doc.get("schema") != "roadworld.appearance.v1"
            or doc["world"] != world
            or doc["version"] != version
        ):
            raise ValueError("appearance and road versions differ")
        self.views = doc["views"]
        self.groups = [str(view.get("camera_id", "0")) for view in self.views]
        if not self.views:
            raise ValueError("no calibrated views")
        self.context = None
        has_context = CONTEXT in doc["sha256"]
        for name in (*FILES, *(n for n in (CONTEXT, PARALLAX) if n in doc["sha256"])):
            file = (self.directory / name).resolve()
            if not file.is_relative_to(self.directory) or file_sha256(file) != doc["sha256"][name]:
                raise ValueError("appearance file changed: " + name)
        if has_context:
            self.context = PointCamera(self.directory / CONTEXT, config)
        self.pixels, self.layers, self.depths = [
            np.load(self.directory / name, allow_pickle=False, mmap_mode="r") for name in FILES
        ]
        if (
            self.pixels.shape != (*self.layers.shape, 3)
            or self.pixels.dtype != np.uint8
            or self.layers.dtype != np.uint8
            or self.depths.shape != self.layers.shape
            or self.depths.dtype != np.float32
            or self.layers.ndim != 3
            or self.layers.shape[0] != len(self.views)
        ):
            raise ValueError("invalid appearance arrays")
        self.parallax = None
        if PARALLAX in doc["sha256"]:
            self.parallax = np.load(self.directory / PARALLAX, allow_pickle=False, mmap_mode="r")
            if (
                self.parallax.dtype != np.uint8
                or self.parallax.shape != (*self.layers.shape, 4)
                or doc.get("parallax", {}).get("schema") != "roadworld.parallax.v1"
            ):
                raise ValueError("invalid parallax samples")
        self.poses = np.array(
            [_rigid_transform(view["world_from_camera"], "source pose") for view in self.views]
        )
        self.source_k = np.array([view["K"] for view in self.views], float)
        if (
            self.source_k.shape != (len(self.views), 3, 3)
            or not np.isfinite(self.source_k).all()
            or np.any(self.source_k[:, 0, 0] <= 0)
            or np.any(self.source_k[:, 1, 1] <= 0)
            or np.any(self.source_k[:, 0, 1] != 0)
            or np.any(self.source_k[:, 1, 0] != 0)
            or not np.allclose(self.source_k[:, 2, :], [0, 0, 1])
        ):
            raise ValueError("invalid source intrinsics")
        self.source_optical = self.source_k @ self.poses[:, :3, :3].transpose(0, 2, 1)

    def draw(self, ego_pose, sample_time_s, *, world_from_camera=None, color_only="calibrated"):
        pose = ego_pose @ self.ego_from_camera if world_from_camera is None else world_from_camera
        auxiliary = None
        if self.parallel and self.context is not None:
            auxiliary = helper.submit(self.context.draw, None, 0.0, world_from_camera=pose)
        raw = self.base.draw(None, sample_time_s, world_from_camera=pose)
        depth, mesh_only = with_contact(raw, self.mesh, self.K)
        raw.rgb[mesh_only] = [90, 102, 115]
        extended = extend_depth(
            raw, depth, self.context, precomputed=auxiliary.result() if auxiliary else None
        )
        # Rank by spatial proximity, not by playback index. Only cameras which
        # face the target hemisphere can contribute observations.
        offset = pose[:3, 3] - self.poses[:, :3, 3]
        d2 = np.sum(offset**2, axis=1)
        ids, primary_count = select_views(d2, self.poses[:, :3, 2] @ pose[:3, 2], self.groups)
        transforms = np.empty((len(ids), 3, 4), dtype=np.float64)
        transforms[:, :, :3] = self.source_optical[ids] @ pose[:3, :3] @ np.linalg.inv(self.K)
        transforms[:, :, 3] = np.einsum("nij,nj->ni", self.source_optical[ids], offset[ids])
        weights = 1.0 / (1.0 + d2[ids])
        source = np.isfinite(depth).astype(np.uint8)
        source[mesh_only] = 4
        if extended is not None:
            source[extended] = 6
        contributors = np.zeros_like(source)
        args = (
            raw.rgb,
            depth,
            transforms,
            weights,
            ids,
            self.pixels,
            self.layers,
            self.depths,
            source,
            contributors,
            primary_count,
        )
        if self.parallel:
            # Independent alternating rows keep the exact donor order and
            # distribute both sky and road work to both CPU threads.
            odd = helper.submit(_project, *args, 1, 2)
            textured, sky = _project(*args, 0, 2)
            other_rgb, other_sky = odd.result()
            textured += other_rgb
            sky += other_sky
        else:
            textured, sky = _project(*args, 0, 1)
        stats = dict(
            views=[self.views[i]["frame"] for i in ids],
            supported_rgb_fraction=textured / depth.size,
            angular_sky_fraction=sky / depth.size,
            contact_projection_fraction=float(mesh_only.mean()),
        )
        if extended is not None:
            stats["context_fraction"] = float(extended.mean())
        if self.parallax is not None and color_only != "off":
            from .parallax import transport

            if color_only not in ("calibrated", "rotation"):
                raise ValueError("invalid parallax mode")
            added = transport(
                raw.rgb,
                source,
                contributors,
                self.parallax,
                self.poses,
                self.source_k,
                ids,
                weights,
                self.K,
                pose,
                rotation_only=color_only == "rotation",
            )
            stats["parallax_fraction"] = added / depth.size
        return ProjectedFrame(
            raw.rgb,
            depth,
            np.isfinite(depth).astype(np.float32),
            pose,
            sample_time_s,
            reprojection=stats,
            ray_source=source,
            contributors=contributors,
        )


def open_camera(package, manifest, config, *, checkpoint=None, directory):
    if checkpoint is not None:
        raise ValueError("projective camera does not consume trained weights")
    cam = ProjectiveCamera(package, manifest, config, directory)
    return cam, dict(
        backend="Depth-tested multi-view reprojection",
        coverage=(
            "geometry and sky, plus colour-only multi-view estimates without depth"
            if cam.parallax is not None
            else "observed geometry and directional sky only"
        ),
        asset_format="calibrated_rgbd",
        appearance_sha256=cam.appearance_sha256,
        source_view_count=len(cam.views),
        context_surfels=len(cam.context.points) if cam.context else 0,
        parallax=cam.parallax is not None,
    )
