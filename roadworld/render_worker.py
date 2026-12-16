"""One optional CPU helper shared by all calibrated and static cameras.

The camera owner keeps its render lock. Only independent regions or the
context image ever run on the helper. No nested jobs or simulator callbacks.
"""

from concurrent.futures import ThreadPoolExecutor
import os

helper = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-cpu")


def allow_parallel():
    limit = os.getenv("ROADWORLD_CPU_THREADS", os.getenv("OMP_NUM_THREADS", "1"))
    return (
        limit.isdecimal()
        and int(limit) >= 2
        and (not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) >= 2)
    )
