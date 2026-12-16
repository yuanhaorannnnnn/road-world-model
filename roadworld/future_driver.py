"""Deterministic policies used after an intervention, with causal scan delivery."""

from copy import deepcopy
from .future_inputs import digest, RANGE_POLICIES
from .protocol import RequestError, control_request
from .replay import _policy
from .runtime import SENSOR_TIMING_MS
from .scan_example import controller, nearest_return


def replay_inputs(session, commands, decisions):
    """Replay admitted events at this exact clock, then tick separately.

    Original batch boundaries affect sensor delivery, never the vehicle step.
    Commands at the same boundary retain their original order.
    """
    for packet in commands:
        session.queue_replay(packet)
    for entry in decisions:
        session._enqueue(
            control_request(entry["value"]),
            entry["generated_time_s"],
            entry["available_time_s"],
            "controller",
            input_sequences=entry.get("input_sequences"),
        )


class Driver:
    def __init__(self, scene, action, session, evidence, *, range_factory=None, packets=None):
        self.action = action
        self.agent = (range_factory or controller)() if action["policy"] in RANGE_POLICIES else None
        self.withheld = action["policy"] == "withheld"
        self.packets = packets
        self.last = None
        self.evidence = evidence
        self.sensor_history = scene.get("history")
        self.capture = self.sensor_history and self.sensor_history["until_ms"] <= session.elapsed_ms

    def _scan(self, session):
        now = session.elapsed_ms
        period, width, lag = SENSOR_TIMING_MS["lidar"]
        end = (now - lag) // period * period
        recorded = None
        if self.capture and end <= self.sensor_history["until_ms"]:
            # The source may have asked for the latest sample of a batch.
            # Never substitute a skipped scan for a retained observation.
            records = [
                r
                for r in self.sensor_history["sensors"]
                if r["sensor"] == "lidar" and round(r["delivery_time_s"] * 1000) <= now
            ]
            if records:
                recorded = max(records, key=lambda r: r["sequence"])
                end = round(recorded["sample_end_s"] * 1000)
            else:
                end = 0
        if end < width:
            return self.agent({"lidar": None}).as_dict()
        if self.last and self.last[0] == end:
            return self.last[1]
        if end + lag > now:
            raise RequestError("扫描尚未送达，不能用于此决策。", 409)
        scan, _ = session._run_lidar(end - width, end)
        key = digest(scan)
        if recorded is not None and recorded["sha256"] != key:
            raise RequestError("重算的已交付扫描与驾驶记录不同，无法核对分支。", 409)
        # Restrict the controller boundary to range geometry. Do not pass
        # object IDs, clock values, scenario labels or positions.
        packet = {k: scan[k] for k in ("ranges_m", "status", "azimuth_rad", "elevation_rad")}
        # Keep the actual geometry even for a negative control. A controller
        # only receives a private copy, never the evidence object.
        if self.packets is not None:
            self.packets.append(packet)
        observed = None if self.withheld else packet
        output = self.agent({"lidar": deepcopy(observed)}).as_dict()
        self.evidence.append(
            dict(
                sample_start_ms=end - width,
                sample_end_ms=end,
                delivery_ms=end + lag,
                decision_ms=now,
                scan_sha256=key,
                input_sha256=digest(observed),
                **(dict(withheld=True, geometry_sha256=digest(packet)) if self.withheld else {}),
                compared_to_live=recorded is not None,
                nearest_m=nearest_return(observed),
                command=output,
            )
        )
        self.last = end, output
        return output

    def issue(self, session):
        setting = self.action
        policy = setting["policy"]
        duration = setting.get("hold_ms", 0)
        if duration and session.elapsed_ms >= setting["command_ms"] + duration:
            policy = "follow"
        if policy in RANGE_POLICIES:
            return self._scan(session)
        if policy == "hold":
            # Reissuing the last request now would move a delayed action forward.
            return None
        if policy == "manual":
            return setting["control"]
        command = _policy(session, False)
        if policy == "brake":
            command.update(throttle=0.0, brake=setting["level"])
        elif policy == "accelerate":
            command.update(throttle=setting["level"], brake=0.0)
        elif policy == "coast":
            command.update(brake=0.0, throttle=0.0)
        elif policy in ("left", "right"):
            command.update(steering_rad=setting["level"] * (1 if policy == "left" else -1))
        elif policy != "follow":
            raise RequestError("无法识别驾驶策略。", 422)
        return command
