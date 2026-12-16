"""Pure definitions for a multi-road traffic experiment. No package or code paths."""

from copy import deepcopy
from math import atan2, cos, sin
import re

from .future_inputs import digest, integer, intervention
from .protocol import RequestError, fields
from .traffic import POSE, document, pose, relative

SCHEMA = "roadworld.benchmark.v1"
STEPS = 60


def reference(world):
    return dict(id=world.key, version=world.version)


def _anchor(ref, catalog):
    fields(ref, ("id", "version", "spawn"))
    key = ref.get("id")
    if not isinstance(key, str) or not key or not re.fullmatch(r"[a-f0-9]{64}", str(ref.get("version", ""))):
        raise RequestError("需要有版本的道路。")
    if catalog is not None:
        world = catalog.get(key)
        if world is None or ref.get("version") != world.version:
            raise RequestError("所选道路不存在或已更新。请重新选择。", 409)
        start = world.manifest["spawn"]
        anchor = pose({k: start[k] for k in POSE})
        if "spawn" in ref and anchor != pose(ref["spawn"]):
            raise RequestError("清单中的道路起点已变化。", 409)
    else:
        anchor = pose(ref.get("spawn"))
    return dict(id=key, version=ref["version"], spawn=anchor)


def normalize(body, catalog=None):
    """Pin source axes even if the source itself is not an evaluation target."""
    fields(body, ("schema", "origin", "traffic", "worlds", "mirror", "scan", "repeats"))
    if body.get("schema") != SCHEMA:
        raise RequestError("请选择当前版本的跨世界评测计划。")
    if not isinstance(body.get("worlds"), list) or not 1 <= len(body["worlds"]) <= 256:
        raise RequestError("单份计划请选择 1 至 256 条道路。")
    targets = [_anchor(w, catalog) for w in body["worlds"]]
    if len({r["id"] for r in targets}) != len(targets):
        raise RequestError("请勿重复添加同一路段。")
    origin = _anchor(body.get("origin"), catalog)
    if any(t["id"] == origin["id"] and t != origin for t in targets):
        raise RequestError("同一道路的版本和起点必须一致。")
    if any(type(body.get(k)) is not bool for k in ("scan", "mirror")):
        raise RequestError("请指定是否镜像布局、是否运行扫描反馈。")
    return dict(
        schema=SCHEMA,
        origin=origin,
        traffic=document(body.get("traffic")),
        worlds=targets,
        mirror=body["mirror"],
        scan=body["scan"],
        repeats=integer(body.get("repeats"), 1, 5),
    )


def relocate(plan, road, flip=False):
    """Transfer relative to *package* spawn. Include a hand-moved ego.

    Reflect vehicle positions, keyframes and headings, never the surveyed contact
    surface or driver's steering intervention. Camera-only skins are irrelevant
    to geometry. Transplanted tracks are simulated actors, not measurements.
    """
    source = plan["origin"]["spawn"]
    target = road["spawn"]
    sign = -1 if flip else 1
    c, s = cos(target["yaw_rad"]), sin(target["yaw_rad"])
    identical = source == target and not flip

    def place(p):
        if identical:
            return
        u, v = relative(source, p)
        v *= sign
        yaw = target["yaw_rad"] + sign * (p["yaw_rad"] - source["yaw_rad"])
        p.update(
            x_m=target["x_m"] + c * u - s * v,
            y_m=target["y_m"] + s * u + c * v,
            yaw_rad=atan2(sin(yaw), cos(yaw)),
        )

    scene = deepcopy(plan["traffic"])
    place(scene["ego"])
    for item in scene["actors"]:
        item.pop("appearance", None)
        if "source" in item and (flip or road != plan["origin"]):
            item["source"]["edited"] = True
        place(item["pose"])
        if flip:
            for event in item.get("events", ()):
                action = event["action"]
                if action["kind"] == "shift":
                    action["left_m"] *= -1
        for point in item["keys"]:
            place(point)
    return document(scene)


def conditions(plan):
    items = [dict(name="状态反馈", action=dict(policy="follow", at_ms=0))]
    items.extend(plan["traffic"].get("variants", []))
    if plan["scan"]:
        for name, policy in (("扫描反馈", "scan"), ("屏蔽扫描", "withheld")):
            if not any(item["action"] == dict(policy=policy, at_ms=0) for item in items):
                items.append(dict(name=name, action=dict(policy=policy, at_ms=0)))
    return [dict(name=item["name"], action=intervention(item["action"])) for item in items]


def scenarios(plan):
    return [
        dict(road=t["id"], version=t["version"], reflected=bool(i))
        for t in plan["worlds"]
        for i in range(1 + int(plan["mirror"]))
    ]


def describe(plan):
    modes = conditions(plan)
    rows = scenarios(plan)
    return dict(
        name=plan["traffic"]["name"],
        plan_sha256=digest(plan),
        origin=plan["origin"]["id"],
        duration_s=plan["traffic"]["duration_s"],
        participants=len(plan["traffic"]["actors"]) + 1,
        repeats=plan["repeats"],
        conditions=modes,
        scenarios=rows,
        total=len(rows) * len(modes) * plan["repeats"],
        scan_steps=STEPS,
    )


def schedule(plan):
    columns = conditions(plan)
    for repeat in range(plan["repeats"]):
        for row, case in enumerate(scenarios(plan)):
            for col, mode in enumerate(columns):
                yield dict(pass_index=repeat, row=row, column=col, **case, **mode)
