"""Preserve the trace and individual pulse times when sampling fixed histories."""

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from roadworld.lidar import _beam_poses
from roadworld.runtime import PHYSICS_MS, POSE_WINDOW_STEPS, Session


def _record():
    rng = np.random.default_rng(2749)
    q = np.array([0.0, 0.0, 0.0, 1.0])
    records = deque()
    for i in range(90):
        if i % 4 == 1:
            q = rng.uniform(-1, 1, 4)
        elif i % 4 == 2:
            q = -q
        elif i % 4 == 3:
            q = q + rng.normal(size=4) * 1e-6
        q = q / np.sqrt(np.sum(q * q))
        sample = dict(orientation=q.tolist(), position=rng.uniform(-180, 180, 3).tolist())
        records.append({"vehicle": sample, "actor": sample, "actors": {5: sample}})
    session = SimpleNamespace(elapsed_ms=31860, journal={"physics_samples": records})
    session._pose_at = lambda *a, **kw: Session._pose_at(session, *a, **kw)
    return session


@pytest.mark.parametrize("selector", [{}, {"actor": True}, {"participant": 5}])
def test_every_pulse_is_bit_identical_across_intervals(selector):
    session = _record()
    motion = Session._beam_motion(session, **selector)
    start = session.elapsed_ms / 1000
    t = np.linspace(start - 0.21, start, 653)
    t = np.concatenate((t[::-1], t[:300], [start - 0.05 + 5e-10, start - 0.05 - 5e-10]))
    ref = _beam_poses(lambda x: session._pose_at(x, **selector), t)
    result = _beam_poses(motion, t)
    assert result.tobytes() == ref.tobytes()
    assert np.array_equal(result[-1], motion(t[-1]))
    assert np.array_equal(motion.sample(t), result)


def test_cannot_read_expired_or_future_states():
    session = _record()
    motion = Session._beam_motion(session)
    last = session.elapsed_ms / 1000
    assert motion.sample(np.array([last])).shape == (1, 4, 4)
    for bad in (last + 0.0001, last - POSE_WINDOW_STEPS * PHYSICS_MS / 1000):
        with pytest.raises(RuntimeError, match="missing pose"):
            motion.sample(np.array([bad]))


def test_non_double_precision_state_keeps_the_scalar_result():
    session = _record()
    for stamp in session.journal["physics_samples"]:
        for field in ("position", "orientation"):
            stamp["vehicle"][field] = np.asarray(stamp["vehicle"][field], np.float32)
    motion = Session._beam_motion(session)
    times = np.linspace(31.8, 31.86, 30)
    assert motion.sample(times).tobytes() == np.stack([session._pose_at(float(t)) for t in times]).tobytes()
