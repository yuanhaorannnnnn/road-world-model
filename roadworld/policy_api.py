"""Fixed local probes for Studio. A report never selects executable code."""

from dataclasses import replace

from . import image_probe, scan_example
from .policy_check import archive, collect, identity, render
from .protocol import RequestError, choice, fields
from .replay import _COMPARE

BUILT_INS = {"image": image_probe.controller, "scan": scan_example.controller}


def check_inputs(world, payload, web):
    fields(payload, ("probe",))
    probe = choice(payload.get("probe"), "probe", tuple(BUILT_INS))
    if not _COMPARE.acquire(blocking=False):
        raise RequestError("另一组实验正在运行，请稍后重试。", 409)
    try:
        active = world.prepare().engines
        if active is None or active.front_spawn is None:
            raise RequestError("传感器未就绪或静止前车起点缺少可用路面。", 422)
        factory = BUILT_INS[probe]
        provider = f"{factory.__module__}:{factory.__name__}"
        engines = replace(active, controller=provider, controller_factory=factory)
        config = {"control_source": {"provider": provider}}
        try:
            stamp = identity(engines, config)
            raw = archive(*collect(engines, stamp, signals_only=True))
        except ValueError as error:
            raise RequestError(str(error), 422) from error
        return render(web, raw)
    finally:
        _COMPARE.release()
