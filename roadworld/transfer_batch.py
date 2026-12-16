"""Two repeat passes over the same versioned worlds, shared by CLI and Studio.

Only the caller supplies an inventory and a calculator. Inputs never select
paths, libraries or Python components. The numerical report stays canonical.
"""

from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from .scene import file_sha256

ROOT = Path(__file__).resolve().parents[1]


def runtime_identity():
    from .physics import library_path

    files = [ROOT / "tools/verify_transfer.py", *sorted((ROOT / "roadworld").glob("*.py"))]
    return dict(
        mode="dynamics_only",
        physx_library_sha256=file_sha256(library_path()),
        python=sys.version,
        code_sha256={str(p.relative_to(ROOT)): file_sha256(p) for p in files},
    )


def direct(world, version, body):
    from .engines import open_dynamics
    from .transfer import measure
    from .worlds import World

    engine = open_dynamics(world.package, expected_version=version)
    if engine.status["road"]["id"] != world.key:
        raise ValueError("world identity changed")
    return measure(World(world.key, engine.status, engine), body, retain_report=True)


def prior_match(entry, result):
    # The browser can compare the numerical digest alone without uploading
    # imported summaries or arbitrary fields from its local scene file.
    if "saved_report_sha256" in entry:
        prior = entry["saved_report_sha256"]
        if entry.get("result") or not isinstance(prior, str) or not re.fullmatch(r"[a-f0-9]{64}", prior):
            raise ValueError("invalid or ambiguous prior record")
        return prior == result["report_sha256"]
    return entry["result"] == result if entry.get("result") else None


def collect(config, entries, calculate, emit, *, runtime=None):
    """Store the input before work and each available record as it finishes."""

    def write(name, doc):
        raw = (json.dumps(doc, indent=2, allow_nan=False, ensure_ascii=False) + "\n").encode()
        emit(name, raw)
        return sha256(raw).hexdigest()

    write("input.json", dict(**config, worlds=entries))
    if runtime is not None:
        write("runtime.json", runtime)
    trials = []
    hashes = []
    for repeat in (1, 2):
        rows = []
        for number, entry in enumerate(entries, start=1):
            result, report = calculate(entry, dict(name=config["name"], maneuver=config["maneuver"]))
            if (
                result["world"] != entry["id"]
                or result["version"] != entry["version"]
                or result["inputs"] != config["maneuver"]
                or result["name"] != config["name"]
            ):
                raise ValueError("server used different inputs")
            if report is not None:
                data = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
                if sha256(data).hexdigest() != result["report_sha256"]:
                    raise ValueError("raw trajectory differs from the measured report")
                emit(f"reports/{repeat}-{number:04d}.json", data)
            rows.append(
                dict(
                    id=entry["id"],
                    title=entry["title"],
                    version=entry["version"],
                    checked=True,
                    result=result,
                )
            )
        hashes.append(write(f"run-{repeat}.json", dict(**config, worlds=rows)))
        trials.append(rows)

    checks = []
    for entry, a, b in zip(entries, *trials):
        result = a["result"]
        checks.append(
            dict(
                world=result["world"],
                outcome=result["outcome"],
                repeat_match=a == b,
                saved_match=prior_match(entry, result),
                report_sha256=result["report_sha256"],
                trigger_s={k: v["trigger_s"] for k, v in result["runs"].items()},
                termination=result.get("termination"),
                stop_time_s=result.get("time_s"),
            )
        )
    identical = hashes[0] == hashes[1] and all(r["saved_match"] is not False for r in checks)
    report = dict(
        **config,
        identical=identical,
        all_completed=all(r["outcome"] == "completed" for r in checks),
        sha256=hashes,
        checks=checks,
    )
    write("summary.json", report)
    return report
