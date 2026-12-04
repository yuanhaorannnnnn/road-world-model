"""Read Waymo 002 captured motion for an isolated camera diagnostic."""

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
    frame_numbers: np.ndarray
    model: tuple


class CapturedActors:
    def __init__(self, source, models, correction):
        raw = json.loads((source / "timestamps.json").read_text())
        frame_names = sorted(raw["FRAME"])
        time_offset = min(raw["FRAME"][frame_names[0]], raw["FRONT"][frame_names[0]])
        times = np.array([raw["FRAME"][frame] - time_offset for frame in frame_names])
        ego = np.stack([np.loadtxt(source / "ego_pose" / f"{frame}.txt") for frame in frame_names])
        ego[:, :3, 3] -= ego[:, :3, 3].mean(axis=0)
        visible = json.loads((source / "track" / "track_camera_vis.json").read_text())

        # The checkpoint stores refinements in per-frame visible-track row order.
        rows = [[] for _ in frame_names]
        track_info = (source / "track" / "track_info.txt").read_text().splitlines()[1:]
        for row in track_info:
            fields = row.split()
            frame, actor = map(int, fields[:2])
            if actor in models and 0 in visible[str(actor)][str(frame)]:
                center_and_heading = np.array(fields[7:11], dtype=float)
                rows[frame].append((actor, center_and_heading))

        offsets = correction["opt_trans"].numpy()
        half_angles = correction["opt_rots"].numpy()[..., 0]
        if offsets.shape[:2] != (len(rows), max(map(len, rows))):
            raise ValueError("capture tracks do not match trained actor refinement layout")
        tracks = {actor: [] for actor in models}
        for frame, entries in enumerate(rows):
            for slot, (actor, box) in enumerate(entries):
                center = ego[frame, :3, :3] @ (box[:3] + offsets[frame, slot])
                center += ego[frame, :3, 3]
                heading = box[3] + 2 * half_angles[frame, slot]
                orientation = ego[frame, :3, :3] @ Rotation.from_euler("z", heading).as_matrix()
                tracks[actor].append((frame, center, orientation))

        self.tracks = {}
        for actor, entries in tracks.items():
            if len(entries) < 2:
                raise ValueError(f"trained actor {actor} requires two captured poses")
            frame_numbers = np.array([frame for frame, _, _ in entries])
            track_times = times[frame_numbers]
            centers = np.stack([center for _, center, _ in entries])
            orientations = Rotation.from_matrix(np.stack([rot for _, _, rot in entries]))
            self.tracks[actor] = _Track(
                track_times, centers, Slerp(track_times, orientations), frame_numbers, models[actor]
            )

    def at(self, capture_time):
        parts = {}
        for actor, track in self.tracks.items():
            if not track.times[0] <= capture_time <= track.times[-1]:
                continue
            xyz, quats, scales, opacities, dc, rest = track.model
            left = max(0, np.searchsorted(track.times, capture_time) - 1)
            right = left + 1
            blend = (capture_time - track.times[left]) / (track.times[right] - track.times[left])
            center = (1 - blend) * track.positions[left] + blend * track.positions[right]
            frame_number = (1 - blend) * track.frame_numbers[left] + blend * track.frame_numbers[right]
            rotation = track.rotations(capture_time)
            matrix = xyz.new_tensor(rotation.as_matrix())
            center = xyz.new_tensor(center)
            xyzw = rotation.as_quat()
            w, x, y, z = xyz.new_tensor(xyzw[[3, 0, 1, 2]])
            r, a, b, c = quats.unbind(-1)
            placed_quats = torch.stack((
                w * r - x * a - y * b - z * c,
                w * a + x * r + y * c - z * b,
                w * b - x * c + y * r + z * a,
                w * c + x * b - y * a + z * r,
            ), dim=-1)
            fraction = (frame_number - track.frame_numbers[0]) / np.ptp(track.frame_numbers)
            band = torch.arange(dc.shape[1], device=dc.device, dtype=dc.dtype)
            phase = np.pi * fraction
            basis = torch.where(band % 2 == 0, (band * phase).cos(), ((band + 1) * phase).sin())
            harmonics = torch.cat(((dc * basis[None, :, None]).sum(dim=1, keepdim=True), rest), dim=1)
            parts[actor] = (xyz @ matrix.T + center, placed_quats, scales, opacities, harmonics)
        return parts
