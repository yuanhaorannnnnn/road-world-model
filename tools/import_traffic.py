"""Build an editable, version-bound traffic layer from measured boxes."""

from argparse import ArgumentParser
from pathlib import Path
from math import cos, sin, atan2
import json
import numpy as np

from roadworld.camera import _rigid_transform
from roadworld.engines import open_dynamics
from roadworld.scene import file_sha256
from roadworld.tracks import TRACKS, compile_tracks

COLUMNS = "frame_id track_id object_class alpha box_height box_width box_length box_center_x box_center_y box_center_z box_heading speed"


def converted_boxes(root, labels, manifest, version):
    """Adapt labelled vehicle boxes in recording-body coordinates, never camera coordinates."""
    original = manifest["source"]
    origin = _rigid_transform(original["world_from_source"], "world_from_source")
    inputs = original["inputs_sha256"]
    hashes = {"labels": file_sha256(labels), "timestamps.json": file_sha256(root / "timestamps.json")}
    transforms = {}

    def pose(index):
        if index not in transforms:
            name = f"ego_pose/{index:06d}.txt"
            sha = file_sha256(root / name)
            if name in inputs and sha != inputs[name]:
                raise ValueError("pose differs from road source: " + name)
            hashes[name] = sha
            transforms[index] = origin @ _rigid_transform(np.loadtxt(root / name), name)
        return transforms[index]

    if not "ego_pose/000000.txt" in inputs or not np.allclose(pose(0)[:3, 3], 0.0, atol=1.0e-5):
        raise ValueError("unverified source anchor")
    stop = max(int(Path(p).stem) for p in inputs if p.startswith("ego_pose/") and Path(p).stem.isdigit())
    timestamps = json.loads((root / "timestamps.json").read_text())["FRAME"]
    records = []
    with labels.open(encoding="utf-8") as stream:
        if stream.readline().split() != COLUMNS.split():
            raise ValueError("expected converted track_info text columns")
        for line in stream:
            if not line.strip():
                continue
            i, track, kind, _, h, w, l, x, y, z, a, _speed = line.split()
            i = int(i)
            if kind != "vehicle" or i > stop:
                continue
            if i < 0:
                raise ValueError("negative source frame")
            p = pose(i)
            centre = p @ np.array([float(x), float(y), float(z), 1.0])
            direction = p[:3, :3] @ np.array([cos(float(a)), sin(float(a)), 0.0])
            records.append(
                dict(
                    frame=i,
                    track=track,
                    time_s=timestamps[f"{i:06d}"],
                    pose=dict(
                        x_m=float(centre[0]), y_m=float(centre[1]), yaw_rad=atan2(direction[1], direction[0])
                    ),
                    centre_z_m=float(centre[2]),
                    size_m=list(map(float, (l, w, h))),
                )
            )
    evidence = dict(
        adapter="body-frame-boxes",
        inputs_sha256=hashes,
        last_frame=stop,
        manifest_verified_poses=sum(name in inputs for name in hashes if name.startswith("ego_pose/")),
        pose_count=len(transforms),
    )
    return dict(schema=TRACKS, world=manifest["id"], version=version, samples=records), evidence


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--road", required=True, type=Path, help="installed road package")
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--tracks", type=Path, help="world-coordinate roadworld.tracks.v1 JSON")
    source.add_argument("--converted", type=Path, help="root containing ego_pose, timestamps.json and track")
    cli.add_argument("--labels", type=Path, help="optional track_info.txt override for --converted")
    cli.add_argument("--frame", type=int, default=0, help="first contiguous annotation frame")
    cli.add_argument("--duration", type=float, default=4, help="seconds, on the 10 ms physics clock")
    cli.add_argument(
        "--out", type=Path, required=True, help="new local directory, may contain restricted observations"
    )
    args = cli.parse_args()
    if args.tracks and args.labels:
        cli.error("--labels requires --converted")
    en = open_dynamics(args.road)
    entry = en.status["road"]
    v = entry["manifest_sha256"]
    if args.tracks:
        data = json.loads(args.tracks.read_text(encoding="utf-8"))
        info = dict(adapter="world", inputs_sha256={"tracks": file_sha256(args.tracks)})
    else:
        manifest = json.loads((args.road / "manifest.json").read_text())
        data, info = converted_boxes(
            args.converted, args.labels or args.converted / "track/track_info.txt", manifest, v
        )
    ego = dict(x_m=float(en.spawn[0]), y_m=float(en.spawn[1]), yaw_rad=float(en.yaw))
    packet, review = compile_tracks(
        data, entry["id"], v, en.height_at, ego, frame=args.frame, duration_s=args.duration, source=info
    )
    args.out.mkdir(parents=True, exist_ok=False)
    for name, doc in [("scene", packet), ("review", review), ("tracks", data)]:
        (args.out / (name + ".json")).write_text(
            json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
    print(
        json.dumps(
            dict(world=entry["id"], tracks=review["count"], decisions=review["decisions"]), ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
