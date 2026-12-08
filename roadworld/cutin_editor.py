"""Input validation and isolated replay execution for the cut-in editor."""

import json
from pathlib import Path
import subprocess
import sys
from threading import Lock

from .protocol import RequestError, choice, fields, number


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CUTIN = {
    "ego_lane": -3, "npc_lane": -2, "ego_s_m": 50.0, "npc_s_m": 70.0,
    "npc_speed_mps": 4.0, "threshold_m": 16.0, "early_brake_s": 2.5, "duration_s": 14.0,
}
_RUN_LOCK = Lock()


def cutin_document(payload):
    fields(payload, DEFAULT_CUTIN)
    doc = {**DEFAULT_CUTIN, **payload}
    for key in ("ego_lane", "npc_lane"):
        if type(doc[key]) is not int:
            raise RequestError(f"{key} must be a lane number")
        doc[key] = choice(doc[key], key, (-3, -2))
    if doc["ego_lane"] == doc["npc_lane"]:
        raise RequestError("两车必须从相邻车道起步")
    for key, low, high in (
        ("ego_s_m", 20, 75), ("npc_s_m", 25, 105), ("npc_speed_mps", 1, 6),
        ("threshold_m", 5, 30), ("early_brake_s", 0, 12), ("duration_s", 4, 14),
    ):
        doc[key] = number(doc[key], key, low, high)
    if doc["npc_s_m"] - doc["ego_s_m"] <= doc["threshold_m"]:
        raise RequestError("旁车须从自车前方起步，且初始纵向距离须大于触发距离")
    if doc["early_brake_s"] >= doc["duration_s"]:
        raise RequestError("提前制动时刻须小于运行时长")
    return doc


def run_cutin(payload):
    document = cutin_document(payload)
    if not _RUN_LOCK.acquire(blocking=False):
        raise RequestError("另一组切入场景正在运行，请稍后重试", 409)
    try:
        completed = subprocess.run(
            [sys.executable, str(ROOT / "tools/verify_esmini_cutin.py"), "--editor"],
            cwd=ROOT, input=json.dumps(document), text=True, capture_output=True, timeout=20, check=True,
        )
        return json.loads(completed.stdout)
    except subprocess.TimeoutExpired as error:
        raise RequestError("仿真运行超时", 504) from error
    except (subprocess.CalledProcessError, OSError, ValueError) as error:
        raise RequestError("切入场景执行失败，请检查本机 esmini 和 PhysX 运行环境", 503) from error
    finally:
        _RUN_LOCK.release()
