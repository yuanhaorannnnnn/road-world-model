"""Incremental, portable trials. Only generated names are used in the work directory."""

import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .bench_plan import describe, normalize, schedule
from .bench_metrics import summarize, results, paired
from .benchmark import Experiment, identity
from .future_inputs import digest
from .scan_example import controller

RECORD_LIMIT = 64 * 1024 * 1024
INDEX_LIMIT = 32 * 1024 * 1024
HEADER_LIMIT = 4 * 1024 * 1024


def encode(data):
    return json.dumps(
        data, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).encode()


def write(file, raw):
    with NamedTemporaryFile(dir=file.parent, delete=False) as tmp:
        tmp.write(raw)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, file)


def put(file, data):
    write(file, encode(data))


def read(file, limit=HEADER_LIMIT):
    if file.is_symlink() or not file.is_file() or file.stat().st_size > limit:
        raise ValueError("invalid local file")
    return json.loads(file.read_bytes())


def trial_name(i):
    return f"records/{i:05d}.json"


def entry_name(i):
    return f"{i:05d}.json.gz"


class Store:
    def __init__(self, root, plan, catalog, *, factory=controller, resume=False):
        self.root = Path(root)
        self.factory = factory
        self.plan = normalize(plan, catalog)
        self.spec = describe(self.plan)
        self.runtime = identity(factory)
        self.catalog = catalog
        self.records = []
        self.jobs = list(schedule(self.plan))
        self.chain = sha256(encode([self.plan, self.runtime]))
        if resume:
            if digest(read(self.root / "runtime.json")) != digest(self.runtime) or digest(
                read(self.root / "plan.json")
            ) != digest(self.plan):
                raise ValueError("Plan or runtime changed. Start a new run.")
            saved = read(self.root / "progress.json", INDEX_LIMIT)
            if type(saved["finished"]) is not int or not 0 <= saved["finished"] <= len(self.jobs):
                raise ValueError("invalid checkpoint")
            for i in range(saved["finished"]):
                data = self.data(i)
                job = self.jobs[i]
                if job["column"] == 0:
                    base = data
                checked = self.summary(job, data, base if job["column"] else None)
                self.chain.update(encode(checked))
                self.records.append(checked)
            if self.chain.hexdigest() != saved["chain"]:
                raise ValueError("inconsistent checkpoint or changed evidence")
        else:
            self.root.mkdir(parents=True, exist_ok=False)
            put(self.root / "plan.json", self.plan)
            put(self.root / "runtime.json", self.runtime)
            self.checkpoint()

    def checkpoint(self):
        put(self.root / "progress.json", dict(finished=len(self.records), chain=self.chain.hexdigest()))

    def index(self):
        return dict(
            schema="roadworld.benchmark-results.v1",
            spec=self.spec,
            records=list(self.records),
            runtime_sha256=digest(self.runtime),
            **results(self.spec, self.records),
        )

    def snapshot(self):
        return dict(spec=self.spec, **results(self.spec, self.records))

    def raw(self, i):
        file = self.root / entry_name(i)
        if not file.is_file() or file.is_symlink():
            raise ValueError("missing trial")
        with gzip.open(file, "rb") as stream:
            data = stream.read(RECORD_LIMIT + 1)
            if len(data) > RECORD_LIMIT:
                raise ValueError("trial exceeds size limit")
            return data

    def data(self, i):
        return json.loads(self.raw(i))

    def summary(self, job, data, base):
        item = summarize(job, data, base)
        origin = len(self.records) - job["column"]
        proof = paired(self.plan, self.spec, job, data, lambda col: self.data(origin + col))
        if proof is not None:
            item["range_pair"] = proof
        return item

    def run(self, *, pause=lambda: False, on_start=lambda job: None, on_result=lambda row: None):
        if digest(identity(self.factory)) != digest(self.runtime):
            raise ValueError("The runtime has changed. Use a new run directory.")
        experiment = Experiment(self.plan, self.catalog, self.factory)
        start = len(self.records)
        if start >= len(self.jobs):
            put(self.root / "results.json", self.index())
            return
        # Resume after any condition. Rebuild the baseline's hidden state on
        # an interrupted row and demand bit-for-bit equality before extending.
        offset = start - self.jobs[start]["column"]
        if offset < start:
            check = experiment.execute(self.jobs[offset])
            if digest(check) != self.records[offset]["evidence_sha256"]:
                raise ValueError("Baseline replay changed across pause")
        for i in range(start, len(self.jobs)):
            if pause():
                put(self.root / "results.json", self.index())
                return
            job = self.jobs[i]
            on_start(job)
            data = experiment.execute(job)
            summary = self.summary(job, data, experiment.reference(job))
            raw = encode(data)
            if len(raw) > RECORD_LIMIT:
                raise ValueError("Trial exceeds archive size limit")
            write(self.root / entry_name(i), gzip.compress(raw, compresslevel=2, mtime=0))
            self.records.append(summary)
            self.chain.update(encode(summary))
            self.checkpoint()
            on_result(summary)
        if digest(identity(self.factory)) != digest(self.runtime):
            raise ValueError("Runtime changed during run. Repeat with a stable runtime.")
        put(self.root / "results.json", self.index())

    def archive(self, path):
        if len(self.jobs) != len(self.records):
            raise ValueError("Finish all trials before exporting")
        with ZipFile(path, "x", allowZip64=True) as out:

            def add(name, raw):
                out.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED, compresslevel=3)

            add("plan.json", encode(self.plan))
            add("runtime.json", encode(self.runtime))
            add("results.json", encode(self.index()))
            for i, item in enumerate(self.records):
                data = self.raw(i)
                if digest(json.loads(data)) != item["evidence_sha256"]:
                    raise ValueError("Raw evidence has changed")
                add(trial_name(i), data)
