"""One serial CPU worker and session-scoped evidence, independent of live driving."""

from collections import OrderedDict
import logging
from pathlib import Path
from shutil import disk_usage, rmtree
from tempfile import TemporaryDirectory
from threading import Thread, Event, RLock
from uuid import uuid4

from .bench_audit import audit
from .bench_plan import normalize, describe, reference, STEPS
from .bench_metrics import RAN, mask_columns
from .bench_store import Store
from .benchmark import request
from .engines import open_dynamics
from .future_inputs import digest, integer, RANGE_POLICIES
from .futures import Futures, public_action
from .protocol import RequestError, fields

LOG = logging.getLogger(__name__)
ACTIVE = ("running", "pausing", "auditing")
LIMIT = 512


def preflight(plan):
    spec = describe(plan)
    if spec["total"] > LIMIT:
        raise RequestError("浏览器一次可评测 512 次。请减少组合，或用命令行运行完整计划。", 413)
    # Bound temporary storage by a conservative uncompressed per-frame
    # estimate, with headroom for the ZIP and checked sensor evidence.
    target = int(spec["duration_s"] * 100) * (1400 + 400 * spec["participants"])
    estimated = (
        spec["repeats"]
        * len(spec["scenarios"])
        * sum(
            target + int(spec["duration_s"] * 10) * 45000 * (item["action"]["policy"] in RANGE_POLICIES)
            for item in spec["conditions"]
        )
    )
    return dict(**spec, working_bytes=2 * estimated)


class Job:
    def __init__(self, workspace, world, plan, catalog):
        self.token = uuid4().hex
        self.world = world
        self.lock = RLock()
        self.halt = Event()
        self.error = None
        self.current = None
        self.checked = False
        self.task = None
        self.state = "paused"
        self.store = Store(workspace / self.token, plan, catalog)
        self.zip = self.store.root / "evidence.zip"
        self.progress = self.store.snapshot()

    def _perform(self):
        def begin(job):
            with self.lock:
                self.current = job

        def progress(_row):
            with self.lock:
                self.progress = self.store.snapshot()
                self.current = None

        try:
            self.store.run(pause=self.halt.is_set, on_start=begin, on_result=progress)
            with self.lock:
                if self.progress["finished"] != self.store.spec["total"]:
                    self.state = "paused"
                    return
                self.state = "auditing"
            self.store.archive(self.zip)
            audit(self.zip)
            with self.lock:
                self.state = "complete"
                self.checked = True
        except Exception:
            LOG.exception("Benchmark failed")
            with self.lock:
                self.state = "failed"
                self.error = "无法继续评测或完成证据核对。已保留完成的记录，请检查版本和本机日志。"

    def launch(self):
        with self.lock:
            if self.state != "paused":
                raise RequestError("只能接续暂停中的实验。", 409)
            self.halt.clear()
            self.state = "running"
            self.task = Thread(target=self._perform, name="roadworld-evaluation", daemon=True)
            self.task.start()

    def pause(self):
        with self.lock:
            if self.state == "running":
                self.halt.set()
                self.state = "pausing"
            elif self.state not in ("pausing", "paused"):
                raise RequestError("当前状态无法暂停。", 409)

    def describe(self, brief=False):
        with self.lock:
            status = dict(
                id=self.token, state=self.state, checked=self.checked, current=self.current, error=self.error
            )
            if brief:
                return dict(
                    **status,
                    name=self.store.spec["name"],
                    finished=self.progress["finished"],
                    total=self.store.spec["total"],
                    plan_sha256=self.store.spec["plan_sha256"],
                )
            return dict(
                **status,
                **self.progress,
                has_merge=any(a["behavior"] == "merge" for a in self.store.plan["traffic"]["actors"]),
            )

    def index(self, row, col, repeat=0):
        s = self.store.spec
        integer(row, 0, len(s["scenarios"]) - 1)
        integer(col, 0, len(s["conditions"]) - 1)
        integer(repeat, 0, s["repeats"] - 1)
        number = (repeat * len(s["scenarios"]) + row) * len(s["conditions"]) + col
        with self.lock:
            if number >= self.progress["finished"]:
                raise RequestError("这次运行还没有结果。", 409)
        return number

    def read(self, index):
        record = self.store.records[index]
        data = self.store.data(index)
        if digest(data) != record["evidence_sha256"]:
            raise RequestError("记录已变化，拒绝展示。", 409)
        return data

    def series(self, row, col, rep):
        index = self.index(row, col, rep)
        record = self.store.records[index]
        data = self.read(index)
        return dict(
            summary=record,
            events=data.get("brief", {}).get("events", []),
            proof=data.get("proof"),
            points=[
                [f["speed"], f["brake"], f["throttle"], f["ego"][0], f["ego"][1]]
                for f in data.get("frames", [])
            ],
            nearest=[[s["decision_ms"], s["nearest_m"]] for s in data.get("scans", [])],
        )

    def open(self, app, body):
        """Only publish a native 3D comparison after matching the retained records."""
        fields(body, ("row", "column", "pass_index"))
        row, col, rep = (body.get(k) for k in ("row", "column", "pass_index"))
        self.index(row, col, rep)
        plan = self.store.plan
        target, scene, follow = request(plan, row)
        world = app.select({"world": [target["id"]], "version": [target["version"]]})
        columns = [0]
        if col:
            columns.append(col)
        pair = mask_columns(plan, self.store.spec)
        if pair and col in pair:
            other = next(v for v in pair if v != col)
            probe = (rep * len(self.store.spec["scenarios"]) + row) * len(
                self.store.spec["conditions"]
            ) + other
            if probe < self.progress["finished"] and self.store.records[probe]["status"] in RAN:
                columns.insert(1, other)
        modes = self.store.spec["conditions"]
        steps = STEPS if any(modes[k]["action"]["policy"] in RANGE_POLICIES for k in columns) else None
        engine = open_dynamics(world.package, expected_version=world.version, scan_steps=steps)
        lab = None
        ids = []
        for k in columns:
            data = self.read(self.index(row, k, rep))
            if data["status"] not in RAN:
                raise RequestError("没有可复跑的轨迹。", 409)
            name = modes[k]["name"]
            if k == 0:
                lab = Futures(world, engine, scene, follow, name)
                node = lab.nodes["base"]
            else:
                node = lab.fork(dict(name=name, parent="base", action=public_action(modes[k]["action"])))
            if digest(node.result.brief()) != digest(data["brief"]) or digest(node.result.frames) != digest(
                data["frames"]
            ):
                raise RequestError("现场复跑与评测证据不一致，未载入三维分支。", 409)
            ids.append(node.key)
        app.futures.remember(lab)
        return dict(
            lab=lab.token,
            node=ids[-1],
            ref=ids[-2] if len(ids) > 1 else "base",
            world=world.key,
            version=world.version,
        )


class Benchmarks:
    def __init__(self):
        self.temporary = None
        self.lock = RLock()
        self.jobs = OrderedDict()
        self.closed = False

    def get(self, token, world):
        with self.lock:
            job = self.jobs.get(token)
            if not job or job.world is not world:
                raise RequestError("这份评测不在当前服务或来源世界中。", 404)
            return job

    def recent(self, world):
        with self.lock:
            return [j.describe(True) for j in reversed(self.jobs.values()) if j.world is world]

    def idle(self):
        if self.closed or any(job.state in ACTIVE for job in self.jobs.values()):
            raise RequestError("已有评测正在运行，请先暂停或等待完成。", 409)

    def start(self, world, body, catalog):
        plan = normalize(body, catalog)
        if not reference(world).items() <= plan["origin"].items():
            raise RequestError("请从场景的原始道路启动评测。", 409)
        spec = preflight(plan)
        with self.lock:
            self.idle()
            if len(self.jobs) >= 8:
                raise RequestError("本机已保留 8 份评测。请先导出并清理所需的记录。", 409)
            if self.temporary is None:
                self.temporary = TemporaryDirectory(prefix="roadworld-bench-")
            workspace = Path(self.temporary.name)
            if disk_usage(workspace).free < spec["working_bytes"]:
                raise RequestError("本机临时目录可用空间不足，请减少本次评测组合。", 507)
            job = Job(workspace, world, plan, catalog)
            self.jobs[job.token] = job
            job.launch()
            return job

    def resume(self, job):
        with self.lock:
            self.idle()
            if job.token not in self.jobs:
                raise RequestError("实验已清理。", 404)
            job.launch()

    def discard(self, job):
        with self.lock, job.lock:
            if job.state in ACTIVE:
                raise RequestError("请先暂停，待当前运行结束后再清理。", 409)
            if self.jobs.pop(job.token, None):
                rmtree(job.store.root)

    def close(self):
        with self.lock:
            self.closed = True
            for job in self.jobs.values():
                job.halt.set()
                if job.task:
                    job.task.join()
            self.jobs.clear()
            if self.temporary:
                self.temporary.cleanup()
