"""Allocation budget for standalone sensor processes, never set on import."""

from contextlib import contextmanager
import gc


@contextmanager
def sensor_batches(beams):
    """Let a packet and its predecessor fit into the young generation.

    The JSON contract contains up to three XYZ lists per beam. Collecting a
    half-built packet promotes short-lived data. Allow two packets plus room
    for the fixed-size pose, wheel and control records, rounded to a Ki-list.
    Keep cyclic collection and the thresholds of older generations untouched.
    Only the process owner (the server or benchmark CLI) should set this.
    """
    previous = gc.get_threshold()
    wanted = ((6 * beams + 1024 + 1023) // 1024) * 1024
    changed = 0 < previous[0] < wanted
    if changed:
        gc.set_threshold(wanted, *previous[1:])
    try:
        yield gc.get_threshold()
    finally:
        if changed and gc.get_threshold() == (wanted, *previous[1:]):
            gc.set_threshold(*previous)
