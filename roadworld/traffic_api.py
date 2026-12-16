"""Inspect and validate metric traffic documents for a pinned road package."""

import json
import re

from .future_inputs import digest
from .protocol import RequestError, fields
from .traffic import EGO_ID, EGO_SIZE, LIMIT, STYLES, default_plan, document, placement
from .tracks import SCENE, compile_tracks
from .traffic_motion import TravelPath, align


def recorded(root, world, engine):
    if not root or not re.fullmatch("[0-9a-f]{64}", world.version or ""):
        return None
    path = (root / world.version).resolve()
    if not path.is_relative_to(root) or not path.is_dir():
        return None

    def read(name):
        file = (path / name).resolve()
        if not file.is_relative_to(path) or file.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("invalid file")
        data = json.loads(file.read_text(encoding="utf-8"))
        if data["world"] != world.key or data["version"] != world.version:
            raise ValueError("different road")
        return data

    try:
        pack = read("scene.json")
        review = read("review.json")
        plan = document(pack["traffic"])
        if (
            pack["schema"] != SCENE
            or review["schema"] != "roadworld.track-review.v1"
            or review["traffic_sha256"] != digest(plan)
        ):
            raise ValueError("mismatched review")
        result = inspect(world, engine, plan)
        result["review"] = review
        return result
    except (OSError, KeyError, ValueError, TypeError, IndexError, RecursionError):
        return {"error": "标注轨迹与审查记录不一致，未载入。"}


def inspect(world, engine, doc):
    from .actor_library import resolve

    resolve(world, doc)
    if engine is None or world.version != engine.status["road"].get("manifest_sha256"):
        raise RequestError("请先载入当前道路版本的接触路面。", 422)
    z = engine.height_at(*engine.spawn[:2])
    if z is None:
        raise RequestError("该道路的默认起点没有接触面。", 422)
    route = getattr(engine, "route", None)
    start, actors = placement(doc, engine.height_at, engine.spawn[2] - z, route=route)
    return dict(
        world=world.key,
        version=world.version,
        traffic=doc,
        route_available=route is not None,
        sha256=digest(doc),
        centres_m={str(EGO_ID): start[0], **{str(a.id): a.position for a in actors}},
        initial_mps={str(a.id): a.speed_mps for a in actors},
        # This check only covers the initial centres and box overlap.
        scope="initial_planar_boxes_and_centre_support",
    )


def handle(handler, method, path, params, world):
    if set(params) != {"world", "version"} or any(len(v) != 1 for v in params.values()):
        raise RequestError("请绑定唯一的世界和路面版本。", 409)
    app = handler.server.app
    engine = world.for_dynamics(app.load_dynamics).engines
    if engine is None:
        raise RequestError("物理路面不可用。", 422)
    if not path and method == "GET":
        return handler._json(
            dict(
                **inspect(world, engine, default_plan(engine)),
                styles=STYLES,
                ego=dict(id=EGO_ID, size_m=EGO_SIZE),
                limit=LIMIT,
                recorded=recorded(app.traffic_dir, world, engine),
            )
        )
    if method == "POST":
        if handler.headers.get_content_type() != "application/json":
            raise RequestError("请使用 JSON 提交交通计划。", 415)
        if path == ["align"]:
            body = handler._body(limit=2 * 1024 * 1024)
            fields(body, ("traffic", "id"))
            doc = document(body.get("traffic"))
            alignment = align(doc, body.get("id"), getattr(engine, "route", None))
            inspected = inspect(world, engine, doc)
            actor = next(a for a in doc["actors"] if a["id"] == alignment["id"])
            geometry = TravelPath(actor, engine.route).preview()
            return handler._json(dict(**inspected, alignment=alignment, geometry=geometry))
        if path == ["validate"]:
            doc = document(handler._body(limit=2 * 1024 * 1024))
            return handler._json(inspect(world, engine, doc))
        if path == ["compose"]:
            from .scene_text import interpret

            body = handler._body(limit=2 * 1024 * 1024)
            fields(body, ("traffic", "text"))
            proposal = interpret(body.get("traffic"), body.get("text"))
            checked = inspect(world, engine, proposal.pop("traffic"))
            return handler._json(dict(**checked, proposal=proposal))
        if path == ["tracks"]:
            body = handler._body(limit=16 * 1024 * 1024)
            fields(body, ("tracks", "frame", "duration_s"))
            doc, review = compile_tracks(
                body.get("tracks"),
                world.key,
                world.version,
                engine.height_at,
                default_plan(engine)["ego"],
                frame=body.get("frame", 0),
                duration_s=body.get("duration_s", 4.0),
            )
            return handler._json(dict(traffic=doc["traffic"], review=review))
    raise RequestError("没有这个交通操作。", 404)
