"""Bounded CPU decoding in advance of a district camera.

Only byte verification, decompression and vertex packing run on the workers.
GPU uploads, eviction and the authoritative visibility cut stay on the render
thread. A prediction never changes which geometry is drawn.
"""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from weakref import finalize

# Across clients, not per session or map. Do not occupy a core per active world.
_workers = ThreadPoolExecutor(2, thread_name_prefix="roadworld-mesh")


def _cancel(entries):
    for job in entries.values():
        job.cancel()


class Staging:
    """One camera's speculative jobs, owned by its serialized render thread.

    Reserve the decoder's full output limit *before* submitting work. Only a
    finished result can release unused bytes. Never detach a running decode
    on a change of direction; it still owns its reservation.
    """

    def __init__(self, unpack, *, capacity=64, bytes_per_tile=40 << 20, budget=256 << 20):
        if min(capacity, bytes_per_tile, budget) <= 0:
            raise ValueError("Expected a positive district staging capacity and byte limits")
        self.unpack = unpack
        self.capacity = capacity
        self.limit = min(bytes_per_tile, budget)
        self.budget = budget
        self.jobs = OrderedDict()
        self.waiting = {}
        self.priority = {}
        self.submitted = self.used = self.ready = 0
        finalize(self, _cancel, self.jobs)

    def predict(self, rows, resident):
        # Most recently predicted keys go last, nearest first for submission.
        # An omitted key may be needed again a few metres later (LOD, turn,
        # oscillation about a cell boundary). Keep it until space is needed.
        self.waiting = {}
        self.priority = {}
        for row in rows:
            key = row["key"]
            if key in resident or key in self.priority:
                continue
            self.priority[key] = len(self.priority)
            if key in self.jobs:
                self.jobs.move_to_end(key)
            else:
                self.waiting[key] = row
            if len(self.priority) >= self.capacity:
                break
        self.pump()

    def _cost(self, job):
        if not job.done() or job.exception() is not None:
            return self.limit
        # Generic decoders without a byte count retain their full reservation.
        return getattr(job.result(), "nbytes", self.limit)

    def pump(self):
        """Refill pending work without blocking or stacking unbounded futures."""
        if not self.waiting:
            return
        used = sum(self._cost(job) for job in self.jobs.values())
        for key in list(self.waiting):
            # Temporary worker reservations are not lasting pressure. Wait
            # for a completion instead of throwing out already packed tiles.
            if used + self.limit > self.budget and any(not job.done() for job in self.jobs.values()):
                return
            while len(self.jobs) >= self.capacity or used + self.limit > self.budget:
                victim = max(
                    (k for k, job in self.jobs.items() if job.done()),
                    key=lambda k: self.priority.get(k, self.capacity),
                    default=None,
                )
                if victim is None or self.priority.get(victim, self.capacity) <= self.priority[key]:
                    return
                used -= self._cost(self.jobs.pop(victim))
            row = self.waiting.pop(key)
            self.jobs[key] = _workers.submit(self.unpack, row, self.limit)
            self.submitted += 1
            used += self.limit

    def take(self, row):
        key = row["key"]
        self.waiting.pop(key, None)
        job = self.jobs.pop(key, None)
        if job is not None:
            ready = job.done()
            # A corrupt asset fails at its first actual use, even if the
            # exception originated on the worker during an earlier exposure.
            value = job.result()
            self.pump()
            if value is not None:
                self.used += 1
                self.ready += int(ready)
                return value
        return self.unpack(row, None)
