"""Create a fully local, redistributable rigid-object reconstruction exercise.

Both the surface samples and the images originate from the same authored
shell. Held-out cameras test appearance transfer, not independent geometry.
"""

import argparse
from pathlib import Path
import json
from math import sin, cos, pi
import numpy as np
from PIL import Image

from roadworld.composite import VehicleInstance, render_vehicles, _surfaces
from roadworld.traffic import STYLES


def samples(body, count, seed):
    triangles, normals, _ = _surfaces(body)
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(cross.astype(np.float64), axis=1)
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(triangles), count, p=area / area.sum())
    weights = rng.dirichlet([1.0, 1.0, 1.0], size=count)
    points = np.einsum("ni,nij->nj", weights, triangles[ids])
    measured = np.einsum("ni,nij->nj", weights, normals[ids])
    valid = np.linalg.norm(measured, axis=1) > 1.0e-6
    return points[valid].astype(np.float32), measured[valid].astype(np.float32)


def transform(t):
    a = 0.13 * t
    return np.array(
        [
            [cos(a), -sin(a), 0.0, 8 * sin(a)],
            [sin(a), cos(a), 0.0, 8 * (1.0 - cos(a))],
            [0.0, 0.0, 1.0, 0.9],
            [0, 0, 0, 1],
        ]
    )


def look(azimuth, elevation, distance):
    eye = distance * np.array([cos(azimuth) * cos(elevation), sin(azimuth) * cos(elevation), sin(elevation)])
    forward = -eye / np.linalg.norm(eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    matrix[:3, 3] = eye
    return matrix


def create(out, style="estate", width=240):
    if not 96 <= width <= 640:
        raise ValueError("choose width 96 to 640")
    height = round(width * 2 / 3)
    dims = STYLES[style]
    color = {
        "estate": (36, 110, 174),
        "compact": (184, 71, 54),
        "saloon": (55, 109, 91),
        "van": (189, 196, 205),
    }[style]
    body = VehicleInstance(np.eye(4), tuple(v / 2 for v in dims), 1, color=color, model=style)
    xyz, normals = samples(body, 16000, 17)
    K = np.array([[width * 1.1, 0, width * 0.5], [0, width * 1.1, height * 0.5], [0, 0, 1.0]])
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "points.npz", xyz=xyz, normals=normals)
    frames = []
    for index in range(12):
        t = index * 0.4
        pose = transform(t)
        body.pose = pose
        for sensor, elevation in enumerate((0.12, 0.45)):
            azimuth = index * pi / 6 + sensor * pi / 24
            camera = pose @ look(azimuth, elevation, 8.0)
            rgb = np.full((height, width, 3), [119, 138, 161], dtype=np.uint8)
            rgb[height // 2 :] = [78, 89, 109]
            depth = np.full((height, width), np.nan, dtype=np.float32)
            rgb, _, ids = render_vehicles(rgb, depth, camera, K, [body])
            name = f"{index:03d}-{sensor}"
            Image.fromarray(rgb).save(out / (name + ".png"))
            Image.fromarray((ids == 1).astype(np.uint8) * 255).save(out / (name + "-mask.png"))
            frames.append(
                dict(
                    capture_id=str(index),
                    camera_id=str(sensor),
                    time_s=t,
                    split="check" if index % 3 == 2 else "fit",
                    rgb=name + ".png",
                    mask=name + "-mask.png",
                    world_from_object=pose.tolist(),
                    world_from_camera=camera.tolist(),
                    K=K.tolist(),
                )
            )
    manifest = dict(
        schema="roadworld.actor-capture.v1",
        name="海蓝旅行车" if style == "estate" else "合成车 · " + style,
        geometry="authored_surface",
        silhouette="rendered_instance",
        points="points.npz",
        size_m=dims,
        model=style,
        frames=frames,
    )
    (out / "actor.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--style", choices=STYLES, default="estate")
    p.add_argument("--width", type=int, default=240)
    args = p.parse_args()
    create(args.out, args.style, args.width)


if __name__ == "__main__":
    main()
