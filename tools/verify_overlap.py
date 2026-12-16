"""Symmetric two-camera consistency on paired finite-depth pixels.

No renderer is called. Reconstruct A in world coordinates and project to B,
and vice versa. Compare reported poses with an analysis-only 1 m displacement
of B along its optical left. Image boundaries and occluded surfaces can also
cause disagreement. A small residual does not certify the road or calibration.
"""

from hashlib import sha256
from io import BytesIO
import argparse
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile, BadZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.verify_observation import View as View, read_view as read


def _stats(dz, rgb_sum):
    if not len(dz):
        return None
    # Round signed differences for ties in arithmetic, not a tolerance on the road.
    dz = np.floor(dz * 1e8 + 0.5) / 1e8
    absolute = np.abs(dz)
    median, p95 = np.quantile(absolute, [0.5, 0.95], method="inverted_cdf")
    return dict(
        median_abs_m=float(median),
        p95_abs_m=float(p95),
        mean_abs_m=float(absolute.mean()),
        signed_mean_m=float(dz.mean()),
        positive=int(np.count_nonzero(dz > 0)),
        negative=int(np.count_nonzero(dz < 0)),
        rgb_mae=float(rgb_sum) / (3 * len(dz)),
    )


def direction(source, target, pose_pair, control_pair):
    ia = np.linalg.inv(source.k)
    rows = np.flatnonzero(np.isfinite(source.z.ravel()))
    observations = np.full((2, len(rows)), np.nan)
    differences = np.zeros((2, len(rows)), dtype=np.uint16)
    seen = np.zeros(source.z.size, dtype=np.uint8)
    states = [dict(behind=0, outside=0, missing=0, paired=0) for _ in range(2)]
    height, width = target.z.shape
    transforms = [(p[0], np.linalg.inv(p[1])) for p in (pose_pair, control_pair)]
    for start in range(0, len(rows), 65536):
        subset = slice(start, start + 65536)
        ids = rows[subset]
        v, u = np.divmod(ids, source.z.shape[1])
        rays = np.column_stack((u + 0.5, v + 0.5, np.ones(len(u)))) @ ia.T
        points = rays * source.z[v, u, None]
        for i, (pose, inverse) in enumerate(transforms):
            world = points @ pose[:3, :3].T + pose[:3, 3]
            q = world @ inverse[:3, :3].T + inverse[:3, 3]
            projected = q @ target.k.T
            forward = projected[:, 2] > 0
            selected = np.flatnonzero(forward)
            xy = projected[selected, :2] / projected[selected, 2:3]
            xy = np.floor(xy * 1e8 + 0.5) / 1e8
            inside = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
            x, y = xy[inside].astype(np.int64).T
            z = target.z[y, x]
            measured = np.isfinite(z)
            jj = selected[inside][measured]
            observations[i, subset][jj] = q[jj, 2] - z[measured]
            actual = target.rgb[y[measured], x[measured]]
            differences[i, subset][jj] = np.abs(actual.astype(np.int16) - source.rgb[v[jj], u[jj]]).sum(
                axis=1
            )
            seen[ids[jj]] |= 1 << i
            state = states[i]
            state["behind"] += len(ids) - len(selected)
            state["outside"] += len(selected) - len(z)
            state["missing"] += len(z) - len(jj)
            state["paired"] += len(jj)
    common = np.all(np.isfinite(observations), axis=0)
    sides = {}
    for i, key in enumerate(("reported", "displaced")):
        used = np.isfinite(observations[i])
        sides[key] = dict(
            **states[i],
            all_paired=_stats(observations[i, used], differences[i, used].sum()),
            common=_stats(observations[i, common], differences[i, common].sum()),
        )
    return dict(
        source_finite=len(rows), shared=int(common.sum()), support_sha256=sha256(seen).hexdigest(), **sides
    )


def compare(a, b):
    for key in ("world", "version", "renderer", "sample_time_s"):
        if a.info[key] != b.info[key]:
            raise ValueError("views differ in " + key)

    def extended(v):
        return (v.info.get("reprojection") or {}).get("additional_policy")

    if extended(a) != extended(b):
        raise ValueError("different appearance options")
    moved = b.pose.copy()
    moved[:3, 3] -= b.pose[:3, 0]
    return dict(
        schema="roadworld.view-overlap.v1",
        world=a.info["world"],
        version=a.info["version"],
        a_sha256=a.manifest,
        b_sha256=b.manifest,
        separation_m=math.dist(a.pose[:3, 3], b.pose[:3, 3]),
        change="translate_only_camera_b_by_minus_one_local_x_metre",
        ab=direction(a, b, (a.pose, b.pose), (a.pose, moved)),
        ba=direction(b, a, (b.pose, a.pose), (moved, a.pose)),
    )


def consistent(expected, value):
    if isinstance(expected, dict):
        return (
            isinstance(value, dict)
            and expected.keys() == value.keys()
            and all(consistent(v, value[k]) for k, v in expected.items())
        )
    if isinstance(expected, float):
        return type(value) in (int, float) and math.isclose(expected, value, rel_tol=1e-10, abs_tol=1e-7)
    return type(expected) is type(value) and expected == value


def verify_bundle(path):
    with ZipFile(path) as z:
        files = {"a.zip", "b.zip", "overlap.json"}
        if (
            set(z.namelist()) != files
            or len(z.namelist()) != 3
            or sum(i.file_size for i in z.infolist()) > 512 * 1024**2
            or z.getinfo("overlap.json").file_size > 1024**2
        ):
            raise ValueError("expected exactly two views and one comparison")
        result = compare(read(BytesIO(z.read("a.zip"))), read(BytesIO(z.read("b.zip"))))
        reported = json.loads(z.read("overlap.json"))
    if not consistent(result, reported):
        raise ValueError("comparison differs from these observations; also check JPEG decoding")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--views", nargs=2, type=Path, metavar=("SOURCE", "TARGET"))
    source.add_argument("--bundle", type=Path, help="two-view ZIP from the browser")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        result = verify_bundle(args.bundle) if args.bundle else compare(*map(read, args.views))
        if args.out:
            with args.out.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, allow_nan=False, indent=2)
                stream.write("\n")
        print(json.dumps(result, allow_nan=False))
    except (
        KeyError,
        ValueError,
        OSError,
        TypeError,
        IndexError,
        BadZipFile,
        RuntimeError,
        AttributeError,
    ) as e:
        parser.exit(1, f"Cannot verify view overlap: {e}\n")


if __name__ == "__main__":
    main()
