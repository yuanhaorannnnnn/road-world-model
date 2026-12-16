"""Generate an offline cross-world study from the local catalog only.

Opening it must not install engines, create driving sessions, or evict any
recent interactive comparisons. Use the same isolated Vehicle2 run as the CLI.
"""

import logging
import re
from select import select
from socket import MSG_PEEK
from threading import Lock

from . import study
from .maneuver import maneuver_document
from .protocol import RequestError, choice, fields
from .transfer_batch import collect, direct, runtime_identity

_LOG = logging.getLogger(__name__)
_BUILD = Lock()


def requested(app, payload):
    fields(payload, ("worlds", "name", "maneuver", "variants"))
    mode = choice(payload.get("variants"), "variants", ("current", "both_paths_and_sides"))
    name = payload.get("name")
    if (
        not isinstance(name, str)
        or not name.isprintable()
        or not 1 <= len(name) <= 80
        or name.strip() != name
    ):
        raise RequestError("请输入有效的实验名称。")
    requested_worlds = payload.get("worlds")
    if not isinstance(requested_worlds, list) or not requested_worlds:
        raise RequestError("至少选一个已安装的世界。")
    doc = maneuver_document(payload.get("maneuver"))
    catalog, saved = {}, {}
    for item in requested_worlds:
        fields(item, ("id", "version", "saved_report_sha256"))
        key = item.get("id")
        if not isinstance(key, str) or not key or key in catalog or not isinstance(item.get("version"), str):
            raise RequestError("世界标识或版本缺失，或重复选择了同一世界。")
        catalog[key] = app.select({"world": [key], "version": [item["version"]]})
        if "saved_report_sha256" in item:
            previous = item["saved_report_sha256"]
            if not isinstance(previous, str) or not re.fullmatch(r"[0-9a-f]{64}", previous):
                raise RequestError("原清单里的记录摘要无效。")
            saved[key] = previous
    variants = [doc]
    if mode == "both_paths_and_sides":
        path = doc.get("path", "heading")
        offset = doc["offset_m"]
        variants = [
            maneuver_document({**doc, "path": direction, "offset_m": side})
            for direction in (path, "route" if path == "heading" else "heading")
            for side in (offset, -offset)
        ]
    return catalog, saved, name, variants


def build(app, payload, checkpoint=lambda: None, *, ticket=None):
    catalog, saved, name, variants = requested(app, payload)
    if not (app.web / "preview/offline.bundle.js").is_file():
        raise RequestError("尚未构建离线三维查看器。", 503)
    if not _BUILD.acquire(blocking=False):
        raise RequestError("另一份复盘正在生成，请稍后再试。", 409)
    try:
        checkpoint()
        roads = [study.metadata(w) for w in catalog.values()]
        package = study.StudyArchive()
        runtime = runtime_identity()
        columns = []
        total = len(roads) * len(variants) * 2
        completed = 0

        def progress(stage, key=None):
            if ticket:
                with app.lock:
                    app.study_progress = (
                        ticket,
                        dict(stage=stage, total=total, completed=completed, world=key),
                    )

        def calculate(entry, body):
            nonlocal completed
            checkpoint()
            progress("trial", entry["id"])
            result = direct(catalog[entry["id"]], entry["version"], body)
            completed += 1
            return result

        for i, inputs in enumerate(variants):
            config = dict(schema="roadworld.transfer.v1", name=name, maneuver=inputs)
            entries = []
            for road in roads:
                key = road["id"]
                entry = dict(id=key, version=road["version"], title=road["title"], checked=True)
                # No previous run for a new combination of inputs.
                if i == 0 and key in saved:
                    entry["saved_report_sha256"] = saved[key]
                entries.append(entry)

            def emit(filename, raw, number=i):
                target = (
                    "r-" + study.digest(raw) + ".json"
                    if filename.startswith("reports/")
                    else f"c{number}-" + filename
                )
                package.add(target, raw)

            summary = collect(config, entries, calculate, emit, runtime=runtime)
            columns.append(study.column(config, summary["identical"], runtime))
        progress("geometry")
        for key, raw in study.shapes(roads, catalog):
            checkpoint()
            package.add(key, raw)
        progress("archive")
        archive = package.complete(study.index(package.files, roads, columns), checkpoint)
        checkpoint()
        return study.render(app.web, archive), all(c["identical"] for c in columns)
    except (RequestError, ConnectionError):
        raise
    except (KeyError, ValueError, RuntimeError, OSError) as exc:
        _LOG.exception("Cannot export the selected study")
        raise RequestError("未能生成复盘。请检查世界版本、几何和本地 PhysX 运行库。", 409) from exc
    finally:
        if ticket:
            with app.lock:
                app.study_progress = None
        _BUILD.release()


def handle(handler):
    app = handler.server.app
    ticket = handler.headers.get("X-Roadworld-Progress")
    if ticket is not None and not re.fullmatch(r"[a-f0-9]{32}", ticket):
        raise RequestError("invalid progress key")
    if handler.command == "GET":
        with app.lock:
            progress = app.study_progress
        state = progress[1] if progress and progress[0] == ticket else dict(stage="idle")
        return handler._json(state)

    def connected():
        # fetch.abort() closes this single HTTP request. Yield between trials
        # and between large assets rather than interrupting a physics step.
        sock = handler.connection
        if select([sock], [], [], 0)[0] and not sock.recv(1, MSG_PEEK):
            raise ConnectionAbortedError()

    if handler.headers.get_content_type() != "application/json":
        raise RequestError("expected a JSON study request", 415)
    try:
        page, identical = build(app, handler._body(), connected, ticket=ticket)
    except ConnectionAbortedError:
        return
    return handler._write(
        200,
        page,
        "text/html; charset=utf-8",
        (
            ("Content-Disposition", 'attachment; filename="roadworld-study.html"'),
            ("X-Roadworld-Consistent", "yes" if identical else "no"),
        ),
    )
