"""Portable branch instructions. Replay all inputs, report mismatches, never load stored code."""

from io import BytesIO
import json
import re
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

from .future_inputs import digest, integer, intervention, scene_spec, MAX_MS
from .futures import Futures, MAX_BRANCHES
from .protocol import RequestError, fields, number, control_request
from .runtime import ACTUATOR_DELAY_MS, CONTROL_MS, PHYSICS_MS, SENSOR_TIMING_MS, SYNC_TICK_MS


def _live(record, period, duration, action):
    fields(
        record,
        (
            "until_ms",
            "captured_tick",
            "commands",
            "controller_requests",
            "clock",
            "state",
            "state_sha256",
            "commands_sha256",
            "physics_sha256",
            "sensors",
            "sensors_sha256",
            "sensor_clock",
            "delivery_scope",
            "skipped",
            "actuator_delay_ms",
        ),
    )
    tick = integer(record["captured_tick"], 0, MAX_MS // period)
    if (
        record["until_ms"] != tick * period
        or tick * period >= duration
        or action["at_ms"] != tick * period
        or action["policy"] != "hold"
        or record["actuator_delay_ms"] != ACTUATOR_DELAY_MS
        or record["clock"] not in ("async", "sync", "step")
        or (record["clock"] == "sync") != (period == SYNC_TICK_MS)
        or digest(record["sensor_clock"]) != digest(SENSOR_TIMING_MS)
    ):
        raise RequestError("时钟、输入范围或快照版本不匹配。", 409)
    if not isinstance(record["state"], dict):
        raise RequestError("缺少快照。")
    for key in ("commands", "controller_requests"):
        items = record[key]
        if not isinstance(items, list) or len(items) > MAX_MS // period:
            raise RequestError("历史输入超出保留范围。")
        last = 0
        for item in items:
            if key == "commands":
                fields(item, ("tick", "input"))
                fields(item["input"], ("view", "control", "actor", "generated_time_s", "available_time_s"))
                last = integer(item["tick"], last, tick)
            else:
                last = integer(item["request_tick"], last, tick)
                generated = number(item["generated_time_s"], "generated_time_s", 0, last * period / 1000)
                if generated != last * period / 1000 or item["available_time_s"] != generated:
                    raise RequestError("无法核对控制器发令时钟。")
                control_request(item["value"])
    rows = record["sensors"]
    if not isinstance(rows, list) or len(rows) > 20:
        raise RequestError("观测摘要无效。")
    for row in rows:
        fields(
            row,
            (
                "sensor",
                "sequence",
                "sample_start_s",
                "sample_end_s",
                "delivery_time_s",
                "pose_time_s",
                "view",
                "sensor_id",
                "sha256",
                "status",
            ),
        )
        if row["sensor"] not in SENSOR_TIMING_MS or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"]):
            raise RequestError("观测摘要无效。")
        interval, exposure, lag = SENSOR_TIMING_MS[row["sensor"]]
        start = round(number(row["sample_start_s"], "start", 0, tick * period / 1000) * 1000)
        end = start + exposure
        if (
            start % interval
            or end > tick * period
            or row["sample_start_s"] != start / 1000
            or row["sample_end_s"] != end / 1000
            or row["delivery_time_s"] != (end + lag) / 1000
            or row["status"] != ("delivered" if end + lag <= tick * period else "pending")
        ):
            raise RequestError("传感器的采集与交付时刻不匹配。", 409)
    return record


def _restore(world, engine, packet):
    fields(packet, ("schema", "world", "version", "scene", "physics_ms", "actuator_ms", "branches", "sha256"))
    doc = dict(packet)
    supplied = doc.pop("sha256")
    if (
        supplied != digest(doc)
        or doc["schema"] != "roadworld.future-plan.v1"
        or doc["world"] != world.key
        or doc["version"] != world.version
        or doc["physics_ms"] != PHYSICS_MS
        or doc["actuator_ms"] != ACTUATOR_DELAY_MS
    ):
        raise RequestError("复跑清单摘要、世界或离散时钟不匹配。", 409)
    branches = doc["branches"]
    if not isinstance(branches, list) or not 1 <= len(branches) <= MAX_BRANCHES:
        raise RequestError("分支清单长度不符合限制。")
    root = branches[0]
    scene = doc["scene"]
    fields(
        scene,
        (
            "scenario",
            "view",
            "period",
            "manual_clock",
            "duration_ms",
            "maneuver",
            "editor",
            "traffic",
            "from_capture",
            "history",
        ),
    )
    period = integer(scene["period"], CONTROL_MS, SYNC_TICK_MS, CONTROL_MS)
    duration = integer(scene["duration_ms"], period, MAX_MS, period)
    checked, _ = scene_spec(
        {
            key: scene[key]
            for key in ("scenario", "view", "duration_ms", "maneuver", "editor", "traffic")
            if key in scene
        }
    )
    first = intervention(root["action"], period, root=True)
    if (
        root["parent"] is not None
        or type(scene["from_capture"]) is not bool
        or type(scene["manual_clock"]) is not bool
    ):
        raise RequestError("根分支输入无效。")
    if scene["from_capture"]:
        checked.update(
            period=period,
            manual_clock=scene["manual_clock"],
            from_capture=True,
            history=_live(scene["history"], period, duration, first),
        )
    if digest(checked) != digest(scene):
        raise RequestError("重放场景与标准化输入不一致。")
    lab = Futures(world, engine, checked, first, root["name"])
    lab.restored = True
    for i, item in enumerate(branches):
        fields(item, ("name", "action", "parent", "expected"))
        branch = lab.nodes["base"] if i == 0 else lab.fork({k: item[k] for k in ("name", "action", "parent")})
        if digest(branch.export()) != digest(item):
            raise RequestError(f"第 {i + 1} 条轨迹复跑结果与清单不同，已停止载入。", 409)
    return lab


def restore(world, engine, packet):
    try:
        return _restore(world, engine, packet)
    except RequestError:
        raise
    except (KeyError, ValueError, AttributeError, TypeError, OverflowError, RecursionError, IndexError) as e:
        raise RequestError("请使用完整的分支复跑 JSON。") from e


def archive(lab):
    with lab.lock:
        output = BytesIO()
        with ZipFile(output, "w") as z:

            def add(name, value):
                item = ZipInfo(name)
                z.writestr(
                    item,
                    json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                    compress_type=ZIP_DEFLATED,
                    compresslevel=3,
                )

            add("plan.json", lab.plan())
            add("summary.json", lab.describe())
            for key, node in lab.nodes.items():
                r = node.result
                add(key + "/trajectory.json", r.frames)
                add(key + "/commands.json", r.inputs)
                add(key + "/scan-feedback.json", r.scans)
                add(key + "/state-hashes.json", [v.hex() for v in r.hashes])
                item = ZipInfo(key + "/wheels.f64")
                z.writestr(
                    item, r.wheels.astype("<f8").tobytes(), compress_type=ZIP_DEFLATED, compresslevel=3
                )
                add(
                    key + "/format.json",
                    dict(
                        shape=r.wheels.shape,
                        axes=["sample", "wheel", "xyz_qxyzw"],
                        dtype="little endian float64",
                        period_ms=PHYSICS_MS,
                    ),
                )
        return output.getvalue()
