"""Bundle direct verify_transfer runs into a standalone 3D comparison.

All columns use the same set of world versions. Keep both passes, including
incomplete rows, differing results and the exact submitted inputs. A reader
can validate the ZIP without a browser and repeat it against a local library.
"""

import argparse
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys
import zlib
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roadworld.protocol import RequestError
from roadworld.replay import gap_basis
from roadworld.review import MAX_ARCHIVE, encode
from roadworld import study
from roadworld.study import SCHEMA, MAX_RAW, MAX_ENTRIES, metadata, shapes, digest, StudyArchive
from roadworld.transfer_batch import prior_match, runtime_identity
from roadworld.scenarios import FRONT_HALF_EXTENTS
from roadworld.transfer import summarize_trial
from tools.verify_paired_view import check
from tools.verify_review import embedded_zip, read_json, same, trace_checks, validate_local
from tools.verify_transfer import inventory, plan, standalone as direct

WEB = ROOT / "web"
DIGEST = re.compile(r"[0-9a-f]{64}")
METADATA = ("input", "runtime", "run-1", "run-2", "summary")


def validate_trial(row, data, road, world):
    key = road["id"]
    fields = ("name", "inputs", "version", "world", "gap_basis")
    check(
        row["schema"] == "roadworld.transfer-row.v1"
        and all(row[k] == data[k] for k in fields)
        and data["world"] == key
        and data["version"] == road["version"]
        and data["gap_basis"] == gap_basis(data["inputs"]),
        f"{key}: record and plan disagree",
    )
    runs = data["runs"]
    check(row["runs"] == {k: summarize_trial(v) for k, v in runs.items()}, f"{key}: altered run summary")
    for k in (
        "physics_step_s",
        "control_step_s",
        "actuator_delay_s",
        "simulator",
        "policy",
        "error",
        "failed_case",
        "matched_prefix_samples",
        "time_s",
        "termination",
    ):
        check(row.get(k) == data.get(k), f"{key}: mismatched {k}")
    if not runs:
        check(
            row["outcome"] == "unsupported" and data["error"] and data["status"] >= 400,
            "missing start reason",
        )
        return
    check(data["scenario"] == "cutin" and data["policy"] == "state_feedback", "expected state feedback")
    if data["schema"] == "roadworld.comparison.v1":
        check(
            row["outcome"] == "completed" and tuple(data["actor_half_extents"]) == FRONT_HALF_EXTENTS,
            "wrong outcome or vehicle dimensions",
        )
        trace_checks(data, dict(**road, world=key, kind="local"), world)
        return
    arm = data["failed_case"]
    check(
        data["schema"] == "roadworld.failed_comparison.v1"
        and row["outcome"] == "interrupted"
        and arm in ("approach", "early_brake")
        and set(runs) == {"approach", arm}
        and data["termination"] == runs[arm]["termination"]
        and data["termination"] != "scenario_complete"
        and data["time_s"] == runs[arm]["frames"][-1]["t"]
        and data["error"],
        "invalid stop record",
    )
    for run in runs.values():
        for i, point in enumerate(run["frames"]):
            check(
                same(point["t"], i * data["physics_step_s"]) and len(point["ego"]) == len(point["npc"]) == 7,
                "bad pose or clock before stop",
            )
        # A failed route projection may end with a sample lacking a gap.
        supported = [p for p in run["frames"] if p["gap"] is not None]
        if supported:
            validate_local({**run, "frames": supported}, data["inputs"])


def validate_column(files, number, roads, catalog, calculate):
    prefix = f"c{number}-"
    source, runtime, first, second, summary = (read_json(files[prefix + x + ".json"]) for x in METADATA)
    check(
        runtime["mode"] == "dynamics_only"
        and DIGEST.fullmatch(runtime["physx_library_sha256"])
        and runtime["code_sha256"]
        and all(DIGEST.fullmatch(x) for x in runtime["code_sha256"].values()),
        "missing direct runtime identity",
    )
    config, entries = plan({"worlds": [dict(w, available=True) for w in roads.values()]}, source, {})
    check(
        set(roads) == {item["id"] for item in entries} and len(entries) == len(source["worlds"]),
        "different world selection across columns",
    )
    for trial in first, second:
        check(
            {k: v for k, v in trial.items() if k != "worlds"} == config
            and len(trial["worlds"]) == len(entries),
            "different inputs or incomplete pass",
        )
    checks = []
    for entry, a, b in zip(entries, first["worlds"], second["worlds"]):
        key = entry["id"]
        road = roads[key]
        cache = set()
        for trial in (a, b):
            r = trial["result"]
            check(
                trial == dict(id=key, version=road["version"], title=entry["title"], checked=True, result=r)
                and r["name"] == config["name"]
                and r["inputs"] == config["maneuver"],
                "changed world, order or maneuver",
            )
            code = r["report_sha256"]
            check(DIGEST.fullmatch(code), "bad numerical digest")
            raw = files["r-" + code + ".json"]
            check(digest(raw) == code, f"{key}: numerical digest mismatch")
            if code not in cache:
                validate_trial(r, read_json(raw), road, catalog.get(key))
                cache.add(code)
            else:
                check(a == b, "different summaries of the same record")
        result = a["result"]
        if calculate:
            fresh, _ = calculate(entry, {"name": config["name"], "maneuver": config["maneuver"]})
            check(fresh == result == b["result"], f"{key}: local repeat differs from a recorded pass")
        checks.append(
            dict(
                world=key,
                outcome=result["outcome"],
                repeat_match=a == b,
                saved_match=prior_match(entry, result),
                report_sha256=result["report_sha256"],
                trigger_s={k: v["trigger_s"] for k, v in result["runs"].items()},
                termination=result.get("termination"),
                stop_time_s=result.get("time_s"),
            )
        )
    hashes = [digest(files[prefix + f"run-{n}.json"]) for n in (1, 2)]
    identical = hashes[0] == hashes[1] and all(c["saved_match"] is not False for c in checks)
    check(
        summary
        == dict(
            **config,
            identical=identical,
            all_completed=all(c["outcome"] == "completed" for c in checks),
            sha256=hashes,
            checks=checks,
        ),
        "inaccurate transfer summary",
    )
    return study.column(config, identical, runtime)


def model(files, worlds, count, catalog, calculate=None):
    roads = {x["id"]: x for x in worlds}
    check(
        len(worlds) == len(roads) and 0 < len(roads) <= MAX_ENTRIES and 0 < count <= MAX_ENTRIES,
        "empty or invalid study",
    )
    required = {"ego.ply", "npc.ply"}
    for i, road in enumerate(worlds):
        check(
            isinstance(road["id"], str)
            and DIGEST.fullmatch(road["version"])
            and isinstance(road["title"], str)
            and all(math.isfinite(road["spawn"][k]) for k in ("x_m", "y_m", "road_z_m", "yaw_rad")),
            "invalid world metadata",
        )
        required.update((f"w{i}-mesh.ply", f"w{i}-points.ply"))
    columns = []
    for i in range(count):
        columns.append(validate_column(files, i, roads, catalog, calculate))
        required.update(f"c{i}-{key}.json" for key in METADATA)
        for n in (1, 2):
            for w in read_json(files[f"c{i}-run-{n}.json"])["worlds"]:
                required.add("r-" + w["result"]["report_sha256"] + ".json")
    check(len({c["name"] for c in columns}) == 1, "use a common experiment name")
    check(set(files) == required, "extra or missing study files")
    return study.index(files, worlds, columns)


def repeat_identity(files, count):
    """Report engine and code identity separately from numerical agreement."""
    fields = runtime_identity()
    fields.pop("mode")
    code = fields["code_sha256"]
    physx = fields["physx_library_sha256"]
    different = []
    for i in range(count):
        runtime = read_json(files[f"c{i}-runtime.json"])
        different.append([key for key, value in fields.items() if runtime.get(key) != value])
    return dict(
        physx_sha256=physx,
        code_sha256=digest(encode(code)),
        python=sys.version,
        matches=not any(different),
        differing_fields_by_column=different,
    )


def archive(directories, library, road=None):
    catalog = inventory(library, road)
    package = StudyArchive()
    files, add = package.files, package.add

    def read(path):
        check(
            path.is_file() and path.stat().st_size <= MAX_ARCHIVE,
            "expected a direct run with complete reports",
        )
        return path.read_bytes()

    for i, root in enumerate(directories):
        for name in METADATA:
            add(f"c{i}-{name}.json", read(root / (name + ".json")))
        for n in (1, 2):
            for j, entry in enumerate(read_json(files[f"c{i}-run-{n}.json"])["worlds"], 1):
                raw = read(root / "reports" / f"{n}-{j:04d}.json")
                code = digest(raw)
                check(
                    code == entry["result"]["report_sha256"], f"altered report in {root}, pass {n}, row {j}"
                )
                add(f"r-{code}.json", raw)
    worlds = [metadata(catalog[w["id"]]) for w in read_json(files["c0-run-1.json"])["worlds"]]
    for name, raw in shapes(worlds, catalog):
        add(name, raw)
    return package.complete(model(files, worlds, len(directories), catalog))


def render(raw):
    return study.render(WEB, raw)


def verify(page, *, library=None, road=None, current=False, repeat=False):
    check(road is None or library is not None, "--road requires --library")
    raw = embedded_zip(page)
    check(not current or page == render(raw), "HTML differs from the installed viewer")
    check(not repeat or library is not None, "local repeat needs a world library")
    with ZipFile(BytesIO(raw)) as z:
        members = z.infolist()
        check(
            len(members) == len(set(z.namelist())) <= MAX_ENTRIES
            and all(m.compress_type in (ZIP_STORED, ZIP_DEFLATED) and not m.flag_bits for m in members)
            and sum(m.file_size for m in members) <= MAX_RAW,
            "ambiguous or oversized study",
        )
        files = {m.filename: z.read(m) for m in members}
    info = read_json(files.pop("study.json"))
    check(info["schema"] == SCHEMA, "unexpected archive format")
    catalog = inventory(library, road) if library else {}
    if library:
        for name, shape in shapes(info["worlds"], catalog):
            check(shape == files[name], f"{name} does not match the local library")
    calculate = direct(library, road)[1] if repeat else None
    expected = model(files, info["worlds"], len(info["columns"]), catalog, calculate)
    check(read_json(encode(expected)) == info, "inconsistent study index")
    summaries = [read_json(files[f"c{i}-summary.json"]) for i in range(len(info["columns"]))]
    results = [x for s in summaries for x in s["checks"]]
    return dict(
        schema=SCHEMA,
        archive_sha256=digest(raw),
        worlds=len(info["worlds"]),
        columns=len(summaries),
        first_pass={
            k: sum(r["outcome"] == k for r in results) for k in ("completed", "interrupted", "unsupported")
        },
        differing_repeats=sum(not r["repeat_match"] for r in results),
        differing_saved=sum(r["saved_match"] is False for r in results),
        identical=all(s["identical"] for s in summaries),
        viewer_checked=current,
        geometry_checked=library is not None,
        simulation_repeated=repeat,
        repeat_identity=repeat_identity(files, len(summaries)) if repeat else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--runs", type=Path, nargs="+", help="direct verify_transfer output directories, in column order"
    )
    group.add_argument("--check", type=Path, help="read HTML or ZIP as data")
    parser.add_argument("--road", type=Path, help="additional primary package alongside --library")
    parser.add_argument("--library", type=Path, help="local parent of trusted world packages")
    parser.add_argument(
        "--repeat", action="store_true", help="recompute all numeric reports with built-in PhysX"
    )
    parser.add_argument(
        "--require-current-viewer", action="store_true", help="check complete HTML against local scripts"
    )
    parser.add_argument("--out", type=Path, help="new standalone HTML file")
    args = parser.parse_args()
    if args.runs and (not args.out or not args.library):
        parser.error("--runs requires --library and --out")
    if args.check and args.out:
        parser.error("--check does not write files")
    try:
        if args.check:
            check(args.check.stat().st_size <= 2 * MAX_ARCHIVE, "study file too large")
            page = args.check.read_bytes()
        else:
            page = render(archive(args.runs, args.library, args.road))
        report = verify(
            page,
            library=args.library,
            road=args.road,
            current=args.require_current_viewer or bool(args.runs),
            repeat=args.repeat,
        )
        if args.runs:
            with args.out.open("xb") as dest:
                dest.write(page)
        print(json.dumps(report))
        return 0 if report["identical"] else 1
    except (
        OSError,
        EOFError,
        BadZipFile,
        zlib.error,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
        RequestError,
        RuntimeError,
    ) as exc:
        parser.exit(1, f"Cannot read or build study: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
