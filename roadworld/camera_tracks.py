"""Convert legacy Waymo track slots for SC's optional recorded-motion diagnostic."""

from dataclasses import dataclass
import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch


@dataclass(frozen=True)
class _Track:
    times: np.ndarray
    positions: np.ndarray
    rotations: Slerp


class CaptureTimeline:
    """Supply sampled world poses to SC's ActorPose; SC places and shades the Gaussians."""

    def __init__(self, source, actor_keys, correction):
        raw = json.loads((source / "timestamps.json").read_text())
        frame_names = sorted(raw["FRAME"])
        time_offset = min(raw["FRAME"][frame_names[0]], raw["FRONT"][frame_names[0]])
        self.times = np.array([raw["FRAME"][name] - time_offset for name in frame_names])
        self.frames = np.arange(len(self.times))
        ego = np.stack([np.loadtxt(source / "ego_pose" / f"{name}.txt") for name in frame_names])
        ego[:, :3, 3] -= ego[:, :3, 3].mean(axis=0)
        visible = json.loads((source / "track" / "track_camera_vis.json").read_text())

        # The source checkpoint's refinements use the per-frame visible-track row.
        known = {int(name[4:]) for name in actor_keys}
        rows = [[] for _ in frame_names]
        descriptions = {}
        with (source / "track" / "track_info.txt").open() as f:
            next(f)
            for row in f:
                fields = row.split()
                frame, actor = map(int, fields[:2])
                if actor in known and 0 in visible[str(actor)][str(frame)]:
                    rows[frame].append((actor, np.array(fields[7:11], float)))
                    descriptions[actor] = (fields[2], *map(float, fields[4:7]))

        offsets = correction["opt_trans"].numpy()
        half_angles = correction["opt_rots"].numpy()[..., 0]
        if offsets.shape[:2] != (len(rows), max(map(len, rows))):
            raise ValueError("Captured tracks do not match the checkpoint refinement layout")
        samples = {actor: [] for actor in sorted(known)}
        for frame, entries in enumerate(rows):
            for slot, (actor, box) in enumerate(entries):
                center = ego[frame, :3, :3] @ (box[:3] + offsets[frame, slot]) + ego[frame, :3, 3]
                yaw = box[3] + 2 * half_angles[frame, slot]
                rotation = ego[frame, :3, :3] @ Rotation.from_euler("z", yaw).as_matrix()
                samples[actor].append((frame, center, rotation))

        self.tracks = {}
        info = {}
        labels = {"vehicle": 0, "pedestrian": 1, "cyclist": 2, "sign": 3, "misc": -1}
        for stable_slot, (actor, entries) in enumerate(samples.items()):
            if len(entries) < 2:
                raise ValueError(f"Trained actor {actor} requires two captured poses")
            frames = [frame for frame, _, _ in entries]
            times = self.times[frames]
            positions = np.stack([center for _, center, _ in entries])
            rotations = Rotation.from_matrix(np.stack([rotation for _, _, rotation in entries]))
            self.tracks[actor] = _Track(times, positions, Slerp(times, rotations))
            kind, height, width, length = descriptions[actor]
            info[actor] = {
                "id": stable_slot, "object_id": actor, "class": kind,
                "class_label": labels[kind], "deformable": kind == "pedestrian",
                "height": height, "width": width, "length": length,
                "start_frame": frames[0], "end_frame": frames[-1],
            }

        # Only this diagnostic's current sample is held in SC's native tracklet layout.
        self.metadata = {"camera_tracklets": np.zeros((1, 1, len(info), 8), np.float32),
                         "camera_timestamps": {}, "obj_meta": info}

    def sample(self, camera_meta, actor_pose):
        t = camera_meta["timestamp"]
        camera_meta["frame"] = float(np.interp(t, self.times, self.frames))
        active, excluded = [], []
        for slot, (actor, track) in enumerate(self.tracks.items()):
            if t < track.times[0] or t > track.times[-1]:
                excluded.append(f"obj_{actor:03d}")
                continue
            right = min(np.searchsorted(track.times, t, side="right"), len(track.times) - 1)
            left = right - 1
            fraction = (t - track.times[left]) / (track.times[right] - track.times[left])
            position = (1 - fraction) * track.positions[left] + fraction * track.positions[right]
            quat = np.roll(track.rotations(t).as_quat(), 1)  # scipy xyzw -> SC wxyz
            actor_pose.input_trans[0, 0, slot] = torch.as_tensor(position, device=actor_pose.input_trans.device)
            actor_pose.input_rots[0, 0, slot] = torch.as_tensor(quat, device=actor_pose.input_rots.device)
            actor_pose.valid_mask[0, 0, slot] = 1
            active.append(actor)
        return tuple(active), excluded
