"""Reproducible traffic experiments with one native session at a time.

The source and target packages are rechecked before a run. No world renderer
is activated, no implicit ingress of controller code or paths is permitted.
"""

from dataclasses import dataclass
from hashlib import sha256
import inspect
import logging
from pathlib import Path
import sys

from .bench_plan import STEPS, relocate, conditions
from .bench_metrics import RAN
from .engines import open_dynamics
from .future_inputs import RANGE_POLICIES, digest, scene_spec
from .future_run import simulate
from .protocol import RequestError
from .runtime import CONTROL_MS, PHYSICS_MS, ACTUATOR_DELAY_MS, SENSOR_TIMING_MS
from .scan_example import controller
from .scene import file_sha256
from .traffic import placement

LOG = logging.getLogger(__name__)


def identity(factory=controller):
    from .physics import library_path
    import numpy

    file = inspect.getsourcefile(factory)
    if not file or not Path(file).is_file():
        raise ValueError("Range controller requires an identifiable Python source file")
    code = Path(__file__).resolve().parent
    files = sorted(code.glob("*.py"))
    return dict(
        schema="roadworld.evaluation-runtime.v1",
        mode="physx_geometry_only",
        python=sys.version,
        numpy=numpy.__version__,
        library_sha256=file_sha256(library_path()),
        sources={f.name: file_sha256(f) for f in files},
        physics_ms=PHYSICS_MS,
        control_ms=CONTROL_MS,
        delay_ms=ACTUATOR_DELAY_MS,
        scan_clock_ms=list(SENSOR_TIMING_MS["lidar"]),
        scan_steps=STEPS,
        range_controller=dict(
            name=factory.__module__ + ":" + factory.__qualname__, source_sha256=file_sha256(Path(file))
        ),
    )


@dataclass
class Road:
    catalog: dict
    current: str | None = None
    engine: object = None
    scan_error: str | None = None

    def open(self, target, ranges):
        if self.current == target["version"]:
            return self.engine
        self.engine, self.current, self.scan_error = None, None, None
        world = self.catalog[target["id"]]
        if world.version != target["version"]:
            raise RequestError("道路版本已变化。", 409)
        opts = dict(expected_version=world.version)
        if ranges:
            try:
                self.engine = open_dynamics(world.package, **opts, scan_steps=STEPS)
            except (ValueError, RuntimeError, OSError, IndexError, KeyError):
                LOG.exception("Scan preparation failed")
                self.scan_error = "几何扫描组件不可用，无法验证该策略。"
        if self.engine is None:
            self.engine = open_dynamics(world.package, **opts)
        if self.engine.status["road"]["id"] != world.key:
            raise RequestError("道路包标识已变化。", 409)
        self.current = world.version
        return self.engine


def request(plan, row):
    multiplier = 2 if plan["mirror"] else 1
    target = plan["worlds"][row // multiplier]
    scene, action = scene_spec(
        dict(scenario="traffic", traffic=relocate(plan, target, row % multiplier == 1))
    )
    return target, scene, action


def checked_origin(plan, catalog):
    """Check the original manifest before trusting the axes, even when excluded."""
    origin = plan["origin"]
    path = catalog[origin["id"]].package / "manifest.json"
    if sha256(path.read_bytes()).hexdigest() != origin["version"]:
        raise RequestError("场景来源道路已变化，不能沿用原坐标系。", 409)


class Experiment:
    def __init__(self, plan, catalog, range_factory=controller):
        checked_origin(plan, catalog)
        self.plan = plan
        self.road = Road(catalog)
        self.range_factory = range_factory
        self.context = None
        self.ranges = any(m["action"]["policy"] in RANGE_POLICIES for m in conditions(plan))

    def _begin(self, job):
        self.root = self.base = None
        self.context = (job["pass_index"], job["row"])
        self.problem = None
        self.scene = None
        self.engine = None
        try:
            target, self.scene, self.follow = request(self.plan, job["row"])
        except RequestError as exc:
            self.problem = ("unsupported", str(exc))
            return
        try:
            self.engine = self.road.open(target, self.ranges)
            if self.plan["scan"] and self.road.scan_error:
                LOG.warning("Range comparisons unavailable for %s", job["road"])
        except (ValueError, RuntimeError, KeyError, IndexError, OSError):
            LOG.exception("Cannot prepare road %s", job["road"])
            self.problem = ("failed", "道路版本、包文件或物理组件不可用。")
            return
        try:
            placement(
                self.scene["traffic"], self.engine.height_at, 0, route=getattr(self.engine, "route", None)
            )
        except RequestError as exc:
            self.problem = ("unsupported", str(exc))

    def execute(self, job):
        if (job["pass_index"], job["row"]) != self.context:
            self._begin(job)
        col = job["column"]
        action = job["action"]
        meta = dict(
            action=action,
            scene_sha256=digest(self.scene),
            road=job["road"],
            version=job["version"],
            reflected=job["reflected"],
        )
        if self.problem:
            status, reason = self.problem
            return dict(**meta, status=status, reason=reason)
        if col and self.root is None:
            return dict(**meta, status="failed", reason="基准运行失败，缺少共同起点。")
        if col and self.root.end_ms <= action["command_ms"]:
            return dict(**meta, status="unreached", reason="基准在发令前结束。")
        if action["policy"] in RANGE_POLICIES and self.road.scan_error:
            return dict(**meta, status="failed", reason=self.road.scan_error)
        if action["policy"] == "repeat":
            controls = (self.follow,)
        elif action["command_ms"] == 0:
            controls = (action,)
        else:
            controls = (self.follow, action)
        packets = []
        try:
            run = simulate(
                self.engine,
                self.scene,
                controls,
                focus_ms=action["command_ms"],
                range_factory=self.range_factory,
                packets=packets,
            )
            proof = run.audit(self.root, action) if col else None
            data = dict(
                **meta,
                status="completed" if run.stop == "scenario_complete" else "interrupted",
                brief=run.brief(),
                proof=proof,
                frames=run.frames,
                commands=run.inputs,
                scans=run.scans,
                packets=packets,
                states=[key.hex() for key in run.hashes],
            )
            if not col:
                self.root, self.base = run, data
            return data
        except Exception as exc:
            LOG.exception("Trial did not complete")
            reason = str(exc) if isinstance(exc, RequestError) else "运行失败。请查阅本机评测日志。"
            return dict(**meta, status="failed", reason=reason)

    def reference(self, job):
        return self.base if job["column"] and self.base and self.base["status"] in RAN else None
