"""Index trusted local NPZ or PLY fit points, excluding the held-out scans.

Store these private points outside the web root. Read them only for an
explicit, world-version-matched inspection. Never train or alter a world.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.engines import _check_road_files
from roadworld.returns import index_bytes, check_index
from roadworld.scene import file_sha256
from tools.build_point_world import read_sequence, xyz


def fitted(world, source):
    data = (world / "manifest.json").read_bytes()
    m = json.loads(data)
    _check_road_files(world, m)
    src = m["source"]
    frames = []
    if source.is_dir():
        if src.get("dataset") != "Body-frame PLY sequence":
            raise ValueError("this road needs the original NPZ file")
        points, route, _, checks, description = read_sequence(
            source,
            src["frames"],
            src["stride"],
            fit_frames=frames,
            recorded_transform=src["world_from_source"],
        )
        if any(src.get(k) != description[k] for k in ("inputs_sha256", "world_from_source", "check_indices")):
            raise ValueError("source scans, pose transform or held-out split changed")
        del checks
    else:
        if not src.get("sha256") or file_sha256(source) != src["sha256"]:
            raise ValueError("use the original NPZ matching this road")
        with np.load(source, allow_pickle=False) as arrays:
            points = xyz(arrays["points"], "points")
            route = xyz(arrays["route"], "route")
        frames.append({"capture": None, "count": len(points)})
    if not np.isfinite(points).all() or not np.isfinite(route).all() or not 0 < len(points) < 2**31:
        raise ValueError("invalid fit points or route")
    # Keep the original row numbering. Apply the visual extension bounds on projection.
    box = np.stack((route.min(0) - 60.0, route.max(0) + 60.0))
    return m["id"], sha256(data).hexdigest(), np.ascontiguousarray(points), box.tolist(), frames


def build(world, source, out):
    key, ver, points, box, frames = fitted(world, source)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / ver
    if dest.exists():
        raise FileExistsError("point set already exists: " + str(dest))
    with TemporaryDirectory(dir=out, prefix=".fit-") as temp:
        data = Path(temp) / "pack"
        data.mkdir()
        np.save(data / "points.npy", points, allow_pickle=False)
        raw = index_bytes(key, ver, file_sha256(data / "points.npy"), len(points), box, frames)
        check_index(json.loads(raw), key, ver)
        (data / "index.json").write_bytes(raw)
        data.rename(dest)
    return dict(
        world=key, version=ver, points=len(points), captures=len(frames), sha256=sha256(raw).hexdigest()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="private root, creates a new folder keyed by road version"
    )
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.world, args.source, args.out)))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as e:
        raise SystemExit(str(e)) from e


if __name__ == "__main__":
    main()
