"""One isolated Studio job. The parent creates the job file and all local paths."""

import json
import os
from pathlib import Path
import signal
import sys
from threading import Event
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.photographs import Recipe
from roadworld.protocol import RequestError
from roadworld.reconstruction import assemble_fit, bake_capture, survey_comparison
from roadworld.splat_fit import FitPaused, save_json, train


def run(folder, settings):
    def progress(phase, current, total):
        save_json(folder / "progress.json", dict(phase=phase, current=current, total=total))

    if settings["kind"] == "capture":
        result = bake_capture(folder, settings["options"], progress)
        if not result["checks"]:
            result["preview"] = survey_comparison(
                folder / "worlds" / result["world"], folder / "appearance", folder
            )
    elif settings["kind"] == "train":
        source = Path(settings["source"])
        appearance = Path(settings["appearance"])
        checks = Path(settings["capture"]) if settings.get("capture") else None
        recipe = Recipe(**settings["recipe"])
        fit = folder / "fit"
        paused = Event()
        signal.signal(signal.SIGTERM, lambda *_: paused.set())
        signal.signal(signal.SIGINT, lambda *_: paused.set())
        r = train(
            source,
            appearance / settings["version"],
            fit,
            recipe,
            notify=progress,
            resume=(fit / "resume.pt").exists(),
            paused=paused.is_set,
            duty=0.22,
            memory_fraction=0.22,
            direct=settings.get("direct", False),
        )
        if r["source"]["appearance"] != settings["index"] or r["source"]["version"] != settings["version"]:
            raise ValueError("source changed")
        result = assemble_fit(
            source,
            appearance,
            fit,
            settings["id"],
            settings["title"],
            capture=checks,
            notify=progress,
            attach_review=settings.get("attach_review", False),
        )
    else:
        raise ValueError("unknown job type")
    save_json(folder / "result.json", result)


def main():
    if hasattr(os, "nice"):
        os.nice(12)
    folder = Path(sys.argv[1])
    try:
        run(folder, json.loads((folder / "job.json").read_bytes()))
        return 0
    except FitPaused:
        return 75
    except Exception as exc:
        traceback.print_exc()
        phase = folder / "progress.json"
        state = json.loads(phase.read_bytes())["phase"] if phase.exists() else "inspect"
        failures = dict(
            road="路面构建失败，请检查起点、单位和地面采样。",
            photos="照片与路面投影不一致，请核对相机朝向、畸变、掩码和深度支持。",
            check="留出检查失败，请核对分组、标定及影像是否重复。",
            fit="训练中断，请检查本地 CUDA 环境、显存和训练日志。",
            bind="新模型与原始世界版本不匹配。",
        )
        message = (
            str(exc)
            if isinstance(exc, RequestError)
            else failures.get(state, "创建中断，请检查输入和本地服务日志。")
        )
        save_json(folder / "error.json", dict(message=message[:400], stage=state))
        return 1


if __name__ == "__main__":
    sys.exit(main())
