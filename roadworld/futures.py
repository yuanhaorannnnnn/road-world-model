"""An immutable tree of observed trajectories rooted in one calibrated road version."""

from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
from uuid import uuid4

import numpy as np

from .future_inputs import capture_live, digest, integer, intervention, scene_spec, RANGE_POLICIES
from .future_run import Outcome, simulate
from .protocol import RequestError, choice, fields
from .runtime import ACTUATOR_DELAY_MS, PHYSICS_MS, VIEWS, view_camera, pose_matrix


MAX_BRANCHES = 12


def _name(value):
    if not isinstance(value, str) or not value.isprintable() or not 1 <= len(value.strip()) <= 52:
        raise RequestError("请将分支名称控制在 1 至 52 个字符。")
    return value.strip()


def public_action(action):
    return {k: v for k, v in action.items() if k != "command_ms"}


@dataclass(frozen=True)
class Branch:
    key: str
    name: str
    parent: str | None
    action: dict
    schedule: tuple
    result: Outcome
    proof: dict | None

    def describe(self):
        return dict(
            id=self.key,
            name=self.name,
            parent=self.parent,
            action=self.action,
            proof=self.proof,
            **self.result.brief(),
        )

    def export(self):
        return dict(
            name=self.name,
            parent=self.parent,
            action=public_action(self.action),
            expected=self.result.brief(),
        )


class Futures:
    def __init__(self, world, engine, scene, action, name, *, expected=None):
        self.token = uuid4().hex
        self.lock = RLock()
        self.world = world
        self.engine = engine
        self.scene = scene
        from .actor_library import resolve

        self.appearances = resolve(world, scene.get("traffic"))
        self.created_from_report = expected is not None
        if engine is None or not world.version or not world.status["road"]["ready"]:
            raise RequestError("未载入可复核的道路与物理组件。", 422)
        if (
            engine.status["road"].get("id") != world.key
            or engine.status["road"].get("manifest_sha256") != world.version
        ):
            raise RequestError("动力学与当前世界版本不同。", 409)
        self.version = world.version
        self.restored = False
        self.context = digest(dict(world=world.key, version=world.version, scene=scene))
        name = _name(name)
        initial = self._compute((action,), action["command_ms"])
        if expected is not None and initial.trajectory != expected:
            raise RequestError("输入重放未复现原始轨迹，不能将其设为共同起点。", 409)
        self.nodes = {"base": Branch("base", name, None, action, (action,), initial, None)}

    @classmethod
    def start(cls, world, engine, body):
        fields(body, ("scene", "name"))
        scene, driver = scene_spec(body.get("scene", {}))
        return cls(world, engine, scene, driver, body.get("name", "基准驾驶"))

    @classmethod
    def from_replay(cls, world, engine, report):
        if (
            report.get("world") != world.key
            or report.get("version") != world.version
            or report.get("policy") != "state_feedback"
            or report.get("scenario") != "cutin"
        ):
            raise RequestError("仅支持当前世界的状态反馈切入实验。", 409)
        doc, driver = scene_spec(dict(scenario="cutin", maneuver=report["inputs"]))
        expected = report["runs"]["approach"]["trajectory_sha256"]
        return cls(world, engine, doc, driver, "正常接近", expected=expected)

    @classmethod
    def from_session(cls, world, session, body):
        scene, driver = capture_live(session, body)
        return cls(world, session.engines, scene, driver, "不新增驾驶指令")

    def _compute(self, schedule, focus):
        engine = self.engine
        if any(a["policy"] in RANGE_POLICIES for a in schedule):
            if not engine.status.get("lidar", {}).get("ready"):
                engine = self.world.prepare().engines
            if not engine or not engine.status.get("lidar", {}).get("ready"):
                raise RequestError("扫描反馈需要可用的几何扫描组件。", 422)
        if (
            self.world.version != self.version
            or not engine
            or engine.status["road"].get("manifest_sha256") != self.version
        ):
            raise RequestError("世界版本已经变化，请重新开始。", 409)
        return simulate(engine, self.scene, schedule, focus_ms=focus)

    def get(self, key):
        if not isinstance(key, str) or key not in self.nodes:
            raise RequestError("找不到这条分支。", 404)
        return self.nodes[key]

    def fork(self, doc):
        fields(doc, ("parent", "name", "action"))
        with self.lock:
            parent = self.get(doc.get("parent"))
            if len(self.nodes) >= MAX_BRANCHES:
                raise RequestError("一棵树最多容纳 12 条轨迹，请先导出这次实验。", 409)
            action = intervention(doc.get("action"), self.scene["period"])
            at = action["at_ms"]
            start = action["command_ms"]
            if at < parent.action["at_ms"] or start >= parent.result.end_ms:
                raise RequestError("请选择该分支起点之后、仍有下一个控制周期的时刻。", 409)
            name = _name(doc.get("name", "分支 " + str(len(self.nodes))))
            if action["policy"] == "repeat":
                schedule = parent.schedule
            else:
                schedule = tuple(item for item in parent.schedule if item["command_ms"] < start) + (action,)
            result = self._compute(schedule, start)
            proof = result.audit(parent.result, action)
            key = f"b{len(self.nodes)}"
            branch = Branch(key, name, parent.key, action, schedule, result, proof)
            self.nodes[key] = branch
            return branch

    def describe(self):
        with self.lock:
            history = self.scene.get("history")
            live = (
                None
                if history is None
                else {
                    k: history[k]
                    for k in (
                        "clock",
                        "until_ms",
                        "state_sha256",
                        "physics_sha256",
                        "commands_sha256",
                        "sensors",
                        "sensors_sha256",
                        "skipped",
                    )
                }
            )
            if live:
                live["pending"] = history["state"]["pending"]
            return dict(
                schema="roadworld.futures.v1",
                id=self.token,
                world=self.world.key,
                version=self.version,
                scene={k: v for k, v in self.scene.items() if k != "history"},
                live=live,
                context_sha256=self.context,
                from_replay=self.created_from_report,
                restored=self.restored,
                physics_ms=PHYSICS_MS,
                actuator_ms=ACTUATOR_DELAY_MS,
                nodes=[n.describe() for n in self.nodes.values()],
            )

    def plan(self):
        with self.lock:
            body = dict(
                schema="roadworld.future-plan.v1",
                world=self.world.key,
                version=self.version,
                scene=self.scene,
                physics_ms=PHYSICS_MS,
                actuator_ms=ACTUATOR_DELAY_MS,
                branches=[n.export() for n in self.nodes.values()],
            )
            return {**body, "sha256": digest(body)}

    def camera(self, key, ms, view, *, readout=None):
        choice(view, "view", VIEWS)
        trial = self.get(key).result
        index = integer(ms, 0, trial.end_ms, PHYSICS_MS) // PHYSICS_MS
        frame = trial.frames[index]
        if not self.world.prepare().engines or self.world.version != self.version:
            raise RequestError("这个世界当前没有可用的重绘相机。", 422)
        engine = self.world.engines

        def pose(p):
            return pose_matrix(p[:3], p[3:]) if p is not None else None

        ego = pose(frame["ego"])
        override = view_camera(ego, view)
        wheel_poses = (
            np.array([pose(w) for w in trial.wheels[index]]).reshape(-1, 4, 4) if override is not None else None
        )
        extra = {}
        if readout is not None:
            extra["readout"] = readout
        if self.scene.get("traffic"):
            if self.appearances:
                extra["appearances"] = self.appearances
            extra["participants"] = [
                (a, pose(frame["actors"][str(a["id"])]["pose"])) for a in self.scene["traffic"]["actors"]
            ]
        with self.lock:
            image, metadata = engine.render_camera(
                engine.recorded_time_origin_s + ms / 1000.0,
                ego,
                pose(frame["npc"]),
                override,
                wheel_poses,
                **extra,
            )
        info = dict(
            world=self.world.key,
            version=self.version,
            node=key,
            time_ms=ms,
            view=view,
            kind="pose_render",
            state_sha256=trial.hashes[index].hex(),
            jpeg_sha256=sha256(image).hexdigest(),
            coverage=metadata.get("coverage", {}),
            **({"appearance": metadata["appearance"]} if metadata.get("appearance") else {}),
            world_from_camera=metadata.get("world_from_camera"),
        )
        return image, info
