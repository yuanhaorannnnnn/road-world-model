"""Convert measured world-space vehicle boxes to a reviewed, independent traffic layer.

Input poses are time-stamped box centres. Neither rendering nor simulation
consult the recordings once a traffic document is constructed. The original
z of the box and the supported road z are recorded separately.
"""

from collections import Counter, defaultdict
from math import dist
from statistics import median

from .future_inputs import digest
from .protocol import fields, number, RequestError
from .traffic import LIMIT, STYLES, SCHEMA, EGO_ID, _label, document, placement, pose, sample

TRACKS = "roadworld.tracks.v1"
SCENE = "roadworld.traffic-scene.v1"
SWATCHES = ("#3f87ac", "#699982", "#8774b0", "#b16b3c", "#4b7993", "#89a8ab")


def normalise(data, world, version, height_at):
    fields(data, ("schema", "world", "version", "samples"))
    if data.get("schema") != TRACKS or data.get("world") != world or data.get("version") != version:
        raise RequestError("轨迹坐标与当前世界版本不符。", 409)
    rows = data.get("samples")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100000:
        raise RequestError("请选择有 1 到 100000 个车辆标注的文件。")
    tracks = defaultdict(dict)
    clocks = {}
    for row in rows:
        fields(row, ("track", "frame", "time_s", "pose", "centre_z_m", "size_m"))
        key = _label(row.get("track"))
        frame = row.get("frame")
        if type(frame) != int or frame < 0 or frame in tracks[key]:
            raise RequestError(f"轨迹 {key} 的帧号重复或无效。")
        stamp = number(row.get("time_s"), "time_s", -1.0e10, 1.0e10)
        if clocks.setdefault(frame, stamp) != stamp:
            raise RequestError("同一帧的时间不一致。")
        p = pose(row.get("pose"))
        z = number(row.get("centre_z_m"), "centre_z_m", -1e4, 1e4)
        dims = row.get("size_m")
        if not isinstance(dims, list) or len(dims) != 3:
            raise RequestError("轨迹尺寸应为长宽高。")
        dims = [number(x, "size_m", 0.001, 100) for x in dims]
        h = height_at(p["x_m"], p["y_m"])
        tracks[key][frame] = dict(
            track=key,
            frame=frame,
            pose=p,
            time_s=stamp,
            centre_z_m=z,
            size_m=dims,
            road_z_m=h,
            bottom_minus_road_m=None if h is None else z - dims[2] / 2 - h,
        )
    order = sorted(clocks)
    if any(clocks[j] <= clocks[i] for i, j in zip(order, order[1:])):
        raise RequestError("逐帧时间必须严格递增。")
    return {key: [items[k] for k in sorted(items)] for key, items in tracks.items()}


def spans(samples):
    result = []
    for row in samples:
        if row["road_z_m"] is None:
            continue
        if not result or result[-1]["end"] + 1 != row["frame"]:
            result.append(dict(start=row["frame"], first_s=row["time_s"]))
        result[-1].update(
            end=row["frame"], last_s=row["time_s"], duration_s=row["time_s"] - result[-1]["first_s"]
        )
    return result


def choose(samples, frame, duration):
    first = next((i for i, x in enumerate(samples) if x["frame"] == frame), None)
    if first is None:
        return [], "absent_at_start"
    records = []
    for i, s in enumerate(samples[first:]):
        if s["frame"] != i + frame:
            return records, "missing_frame"
        if s["road_z_m"] is None:
            return records, "missing_contact"
        records.append(s)
        if s["time_s"] - records[0]["time_s"] >= duration - 1.0e-7:
            return records, None
    return records, "ended_before_horizon"


def convert(rows, key, uid, source_sha256):
    t0 = rows[0]["time_s"]
    dims = [median(r["size_m"][i] for r in rows) for i in range(3)]
    model = min(STYLES, key=lambda m: dist(STYLES[m], dims))
    return dict(
        id=uid,
        name=f"标注车 {uid}",
        behavior="keys",
        pose=rows[0]["pose"],
        model=model,
        size_m=dims,
        keys=[dict(time_s=row["time_s"] - t0, **row["pose"]) for row in rows],
        speed_mps=0.0,
        paint=SWATCHES[(uid - 1) % len(SWATCHES)],
        source=dict(track=key, sha256=source_sha256, edited=False),
    )


def compile_tracks(
    data, world, version, height_at, ego, *, frame=0, duration_s=4.0, limit=LIMIT, source=None
):
    if type(frame) != int or frame < 0 or type(limit) != int or not 1 <= limit <= LIMIT:
        raise RequestError("请给出有效的起始帧和车辆数上限。")
    plan = document(dict(schema=SCHEMA, name="标注交通", duration_s=duration_s, ego=ego, actors=[]))
    tracks = normalise(data, world, version, height_at)
    raw_hash = digest(data)
    source_hash = digest(dict(tracks=raw_hash, source=source)) if source else raw_hash
    checks = []
    reasons = Counter()
    uid = 1
    for key, samples in tracks.items():
        valid = spans(samples)
        rows, why = choose(samples, frame, duration_s)
        stats = dict(
            track=key,
            spans=valid,
            num_samples=len(samples),
            unsupported=sum(s["road_z_m"] is None for s in samples),
            window_samples=len(rows),
        )
        checks.append(stats)
        if why is None:
            spec = convert(rows, key, uid, source_hash)
            stats.update(size_m=spec["size_m"], input_frames=[s["frame"] for s in rows])
            try:
                candidate = (
                    document(dict(plan, actors=[*plan["actors"], spec]))
                    if len(plan["actors"]) < limit
                    else None
                )
                if not candidate:
                    why = "capacity"
                else:
                    placement(candidate, height_at, 0.0)
                    for step in range(round(duration_s * 100) + 1):
                        x, y, *_ = sample(spec["keys"], step / 100)
                        if height_at(x, y) is None:
                            why = "unsupported_between_frames"
                            stats["first_unsupported_s"] = step / 100
                            break
            except RequestError as e:
                why = "invalid_placement" if e.status == 422 else "invalid_trajectory"
                stats.update(detail=str(e))
            if not why:
                residual = [s["bottom_minus_road_m"] for s in rows]
                positions = [[s["pose"]["x_m"], s["pose"]["y_m"]] for s in rows]
                stats.update(
                    id=uid,
                    bottom_minus_road_m=residual,
                    median_bottom_minus_road_m=median(residual),
                    max_abs_bottom_minus_road_m=max(map(abs, residual)),
                    endpoint_displacement_m=dist(positions[0], positions[-1]),
                )
                plan = candidate
                uid += 1
                if uid == EGO_ID:
                    uid += 1
        stats["decision"] = why or "selected"
        reasons[stats["decision"]] += 1
    audit = dict(
        schema="roadworld.track-review.v1",
        world=world,
        version=version,
        source=source,
        track_sha256=raw_hash,
        source_sha256=source_hash,
        traffic_sha256=digest(plan),
        start_frame=frame,
        duration_s=duration_s,
        count=len(tracks),
        samples=len(data["samples"]),
        decisions=dict(reasons),
        tracks=checks,
        assumptions=[
            "box_centres_in_world",
            "kinematic_xy_yaw",
            "z_from_contact",
            "not_independent_ground_truth",
            "does_not_remove_baked_traffic",
            "nearest_template_not_observed_shape",
        ],
    )
    return dict(schema=SCENE, world=world, version=version, traffic=plan), audit
