"""Repeat a pinned, same-input experiment on a local studio's worlds.

A UI manifest can be used directly. When no manifest is supplied every world
in the local studio participates. Exit 0 for complete identical results, 2
for identical results including interruptions/unsupported starts, 1 on drift.
The command does not add reports to the interactive replay history. Use
--library for a direct, built-in PhysX run without a server or renderer.
It saves a complete canonical record of each attempt, including failures.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roadworld.maneuver import maneuver_document
from roadworld.scene import file_sha256
from roadworld.transfer_batch import collect, direct, runtime_identity


def request(url, body=None):
    data = None if body is None else json.dumps(body, allow_nan=False).encode()
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        return json.load(response)


def plan(catalog, previous, params):
    worlds = {w["id"]: w for w in catalog["worlds"]}
    if previous is None:
        entries = [
            dict(id=w["id"], version=w.get("version"), title=w["title"], checked=True)
            for w in worlds.values()
        ]
        name = "旁车切入"
    else:
        if (
            not isinstance(previous, dict)
            or previous.get("schema") != "roadworld.transfer.v1"
            or not isinstance(previous.get("worlds"), list)
        ):
            raise ValueError("expected a roadworld.transfer.v1 manifest")
        if not all(
            isinstance(w, dict)
            and type(w.get("checked")) is bool
            and isinstance(w.get("id"), str)
            and isinstance(w.get("title"), str)
            and (isinstance(w.get("version"), str) or (not w["checked"] and w.get("version") is None))
            for w in previous["worlds"]
        ):
            raise ValueError("expected a world ID, title, version and boolean selection")
        entries = [w for w in previous["worlds"] if w["checked"]]
        params = previous["maneuver"]
        name = previous["name"]
        if (
            not isinstance(name, str)
            or not name.isprintable()
            or not 1 <= len(name) <= 80
            or name.strip() != name
        ):
            raise ValueError("invalid experiment name")
    inputs = maneuver_document(params)
    if not entries or len({w["id"] for w in entries}) != len(entries):
        raise ValueError("expected at least one unique world")
    for w in entries:
        actual = worlds.get(w["id"])
        if not actual or not actual["available"] or actual["version"] != w["version"]:
            raise ValueError(f"missing, unavailable or changed world: {w['id']}")
        old = w.get("result")
        if old is not None and (
            not isinstance(old, dict)
            or old.get("schema") != "roadworld.transfer-row.v1"
            or old.get("inputs") != inputs
            or old.get("world") != w["id"]
            or old.get("version") != w["version"]
            or old.get("name") != name
        ):
            raise ValueError("a saved row differs from the pinned inputs")
    return dict(schema="roadworld.transfer.v1", name=name, maneuver=inputs), entries


def service(origin):
    url = urlsplit(origin)
    if (
        url.scheme != "http"
        or url.hostname != "127.0.0.1"
        or url.path not in ("", "/")
        or url.query
        or url.fragment
    ):
        raise ValueError("provide a local studio origin")
    endpoint = origin.rstrip("/") + "/api/"

    def calculate(entry, body):
        selection = urlencode({"world": entry["id"], "version": entry["version"]})
        return request(endpoint + "experiments/transfer?" + selection, body), None

    return request(endpoint + "worlds"), calculate


def inventory(library, road=None):
    from roadworld.worlds import World, discover, read_package

    primary = read_package(road, None) if road is not None else World("", {})
    packages, errors = discover(library, primary, None)
    packages.pop("", None)
    if errors:
        raise ValueError("invalid package(s) in local library: " + json.dumps(errors, ensure_ascii=False))
    return packages


def standalone(library, road=None):
    packages = inventory(library, road)
    entries = [
        dict(id=w.key, version=w.version, title=w.manifest.get("title") or w.key, available=True)
        for w in packages.values()
    ]

    def calculate(entry, body):
        # Resolve the name through verified inventory. Never turn manifest
        # values from an imported plan into paths, modules or a custom driver.
        return direct(packages[entry["id"]], entry["version"], body)

    return dict(worlds=entries), calculate


def run(origin, out, params, previous, *, library=None, road=None):
    if road is not None and library is None:
        raise ValueError("--road requires --library")
    catalog, calculate = standalone(library, road) if library is not None else service(origin)
    config, entries = plan(catalog, previous, params)
    out.mkdir(parents=True, exist_ok=False)

    def emit(name, data):
        path = out / name
        with path.open("xb") as stream:
            stream.write(data)
        if file_sha256(path) != sha256(data).hexdigest():
            raise ValueError("saved trial data changed")

    if library is not None:
        (out / "reports").mkdir()
    summary = collect(
        config, entries, calculate, emit, runtime=runtime_identity() if library is not None else None
    )
    results = {r["world"]: r["outcome"] for r in summary["checks"]}
    print(json.dumps(dict(identical=summary["identical"], results=results)))
    return 1 if not summary["identical"] else 0 if summary["all_completed"] else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--url", default="http://127.0.0.1:8930")
    source.add_argument("--library", type=Path, help="trusted parent of local world packages, no HTTP")
    parser.add_argument("--road", type=Path, help="additional primary package alongside --library")
    parser.add_argument("--out", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan", type=Path, help="exported cross-world JSON")
    group.add_argument("--params", type=json.loads, help="one set of maneuver overrides as JSON")
    opt = parser.parse_args()
    try:
        code = run(
            opt.url,
            opt.out,
            opt.params if opt.params is not None else {},
            json.loads(opt.plan.read_text(encoding="utf-8")) if opt.plan else None,
            library=opt.library,
            road=opt.road,
        )
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, URLError) as exc:
        parser.exit(1, f"Cannot verify transfer: {exc}\n")
    sys.exit(code)
