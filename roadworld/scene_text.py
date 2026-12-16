"""A local, fail-closed Chinese scene editor. Parse whole clauses into data.

The browser shows the proposal and all defaults before applying it. A text
request never starts a session, reaches the network or selects executable code.
"""

from copy import deepcopy
import math
import re
import unicodedata

from .future_inputs import digest
from .protocol import RequestError
from .traffic import EGO_ID, STYLES, document, relative
from .traffic_events import references

SCHEMA = "roadworld.scenario-proposal.v1"
COLORS = {
    "蓝": "#2671bb",
    "深蓝": "#264570",
    "红": "#b34645",
    "银": "#b2bfce",
    "白": "#e2e8ed",
    "黑": "#233042",
    "灰": "#718196",
    "绿": "#428978",
    "橙": "#e88d3f",
    "紫": "#826ac3",
    "黄": "#f2bc4e",
}
MODELS = {
    "两厢车": "compact",
    "轿车": "saloon",
    "旅行车": "estate",
    "厢式车": "van",
    "厢式货车": "van",
    "面包车": "van",
    "小汽车": "saloon",
    "小轿车": "saloon",
    "汽车": "saloon",
    "车": "saloon",
}
N = r"(?:[0-9]{1,4}(?:\.[0-9]{1,6})?|[零〇一二两三四五六七八九十百]{1,7}(?:点[零〇一二三四五六七八九]{1,4})?)"
CLOCK = rf"(?:在)?(?:第)?({N})(?:秒|s)(?:时|后)?"
METRE = rf"({N})(?:米|m)"
COLOR = "(" + "|".join(sorted(COLORS, key=len, reverse=True)) + ")色?"
MODEL = "(" + "|".join(sorted(MODELS, key=len, reverse=True)) + ")"
LABEL = r"(?:#\d{1,5}|车辆\d{1,5}|标注车\d{1,5}|左前车|右前车|左后车|右后车|前车|后车|邻车|切入车|自车)"
SPEED = rf"(?:速度(?:为)?|限速|以|车速(?:为)?|巡航上限(?:为)?)?({N})(米每秒|米/秒|m/s|km/h|公里/小时|千米/小时)(?:的速度)?(?:匀速)?(?:直行|行驶)?"
CUT = rf"(?:当)?(?:与自车的?|和自车的?)?(?:中心)?(?:纵距|距离|纵向距离)(?:小于|低于|降到|降至|<){METRE}(?:时)?(?:在|用|耗时|花)?({N})(?:秒|s)(?:内)?(?:完成)?(?:切入|并入)(?:自车道|自车车道|自车所在车道)?"
DIRECTION = r"((?:左|右)?(?:前|后))(?:方|面|侧)?"
SIDE = rf"(?:向|往|靠)?(左|右)(?:侧|边)?(?:偏移|偏|横移|移)?{METRE}"
PLACE = rf"(?:在)?(?:自车|我车)?(?:的|正)?{DIRECTION}{METRE}(?:处)?(?:{SIDE})?(?:位置)?(?:再)?(?:放置|放|添加|增加|加|布置|安排|设|有)(?:一辆|1辆|辆)?(?:{COLOR})?{MODEL}"
DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}


def value(s):
    if s[0].isascii():
        return float(s)
    integer, _, fraction = s.partition("点")
    match = re.fullmatch(
        r"(?:(?P<h>[一二两三四五六七八九])百)?(?:(?P<t>[一二两三四五六七八九]?)十)?[零〇]?(?P<u>[一二两三四五六七八九]?)",
        integer,
    )
    if not match:
        raise RequestError("中文数字无法唯一解释，请用阿拉伯数字。")
    if match["h"] and match["u"] and match["t"] is None and "零" not in integer:
        raise RequestError("请写完整数值，例如 120。")
    return (
        DIGITS.get(match["h"], 0) * 100
        + (DIGITS.get(match["t"], 1) * 10 if match["t"] is not None else 0)
        + DIGITS.get(match["u"], 0)
        + (float("0." + "".join(str(DIGITS[x]) for x in fraction)) if fraction else 0.0)
    )


def ms(s):
    v = value(s) * 1000
    if abs(v - round(v)) > 1e-6 or round(v) % 10:
        raise RequestError("时间需要落在 10 ms 物理时刻。")
    return round(v)


def location(origin, x, y):
    yaw = origin["yaw_rad"]
    c, s = math.cos(yaw), math.sin(yaw)
    return dict(x_m=origin["x_m"] + x * c - y * s, y_m=origin["y_m"] + x * s + y * c, yaw_rad=yaw)


def reference(scene, name):
    if name == "自车":
        raise RequestError("自车由物理引擎控制。可指定驾驶分支，或在三维工作台移动起点。")
    matches = [
        a
        for a in scene["actors"]
        if (
            "#" + str(a["id"]) == name
            if name.startswith("#")
            else re.sub(r"\s", "", unicodedata.normalize("NFKC", a["name"])).lower() == name
        )
    ]
    if len(matches) != 1:
        raise RequestError("未找到唯一的" + name + "，请按时间轴中的 #编号 指定车辆。")
    return matches[0]


def _behavior(a, name):
    if a["behavior"] == name:
        return
    for field in ("change_s", "trigger_m", "events"):
        a.pop(field, None)
    if name not in ("yield", "idm"):
        a.pop("initial_mps", None)
    a["keys"] = []
    a["behavior"] = name


def _advance(a, next_pose):
    p = a["pose"]
    dx, dy = next_pose["x_m"] - p["x_m"], next_pose["y_m"] - p["y_m"]
    for frame in a["keys"]:
        frame["x_m"] += dx
        frame["y_m"] += dy
    p.update(x_m=next_pose["x_m"], y_m=next_pose["y_m"])


def brake(scene, a, begin, time):
    if a["behavior"] != "cruise" or not a["speed_mps"]:
        raise RequestError("定时制动需要一辆正在匀速直行的车。")
    horizon = round(scene["duration_s"] * 1000)
    if time < 100 or begin + time > horizon:
        raise RequestError("请留出足够制动时间。")
    _behavior(a, "keys")
    for t in sorted({0, begin, begin + time, horizon, *range(begin, begin + time, 100)}):
        u = min(time, max(0, t - begin))
        distance = a["speed_mps"] * (min(t, begin) + u - 0.5 * u * u / time) / 1000
        a["keys"].append(dict(time_s=t / 1000, **location(a["pose"], distance, 0)))


def _set(a, color, model):
    if color:
        a["paint"] = COLORS[color]
    if model:
        a["model"] = MODELS[model]
        a["size_m"] = STYLES[a["model"]].copy()
        a.pop("appearance", None)


def describe(a, ego):
    x, y = relative(ego, a["pose"])
    model = {"saloon": "轿车", "compact": "两厢车", "estate": "旅行车", "van": "厢式车"}[a["model"]]
    color = next((k + "色" for k, code in COLORS.items() if a["paint"] == code), "")
    label = f"#{a['id']} {a['name']} · {color}{model} · " + ("前" if x >= 0 else "后") + f" {abs(x):g} m"
    if abs(y) > 0.0001:
        label += (" · 左" if y > 0 else " · 右") + f" {abs(y):g} m"
    if a["behavior"] == "merge":
        label += f" · 纵距 < {a['trigger_m']:g} m 后用 {a['change_s']:g} s 切入"
    elif a["behavior"] == "sequence":
        label += f" · {len(a['events'])} 个连续事件"
    elif a["behavior"] == "keys":
        label += f" · {len(a['keys'])} 个关键帧"
    else:
        label += (
            " · "
            + {
                "yield": "跟驰",
                "idm": "IDM 跟驰",
                "parked": "静止",
                "cruise": "匀速" if a.get("path") else "直行",
            }[a["behavior"]]
        )
    if a.get("path") == "route":
        label += " · 沿参考轨迹"
    if a["behavior"] not in ("parked", "keys"):
        label += f" · {a['speed_mps']:.2f} m/s"
    if a["behavior"] in ("yield", "idm"):
        label += f" · 时距 {a.get('headway_s', 1.4):g} s · 静止间距 {a.get('gap_m', 2):g} m"
    return label


def actor_clause(scene, clause, defaults):
    place = re.match(PLACE, clause)
    if place:
        where, distance, side, across, color, model = place.groups()
        if len(where) > 1 and side and side != where[0]:
            raise RequestError("两个横向方向不一致。")
        x = value(distance) * (1 if where[-1] == "前" else -1)
        side = side or (where[0] if len(where) > 1 else None)
        if side and not across:
            defaults.append("未给出横向距离，按 " + side + "偏 3.5 m 布置，不推断真实车道宽度。")
        delta = (value(across) if across else 3.5) * (1 if side == "左" else -1) if side else 0.0
        number = 1
        while number == EGO_ID or any(a["id"] == number for a in scene["actors"]):
            number += 1
        title = (side or "") + where[-1] + "车"
        if any(a["name"] == title for a in scene["actors"]):
            title = "车辆 " + str(number)
        a = dict(
            id=number,
            name=title,
            pose=location(scene["ego"], x, delta),
            keys=[],
            behavior="parked",
            speed_mps=0.0,
        )
        _set(a, color or "蓝", model)
        if not color:
            defaults.append(f"#{number} 使用蓝色车漆。")
        if model in ("汽车", "车", "小汽车"):
            defaults.append(f"#{number} 使用轿车模板。")
        scene["actors"].append(a)
        rest = clause[place.end() :]
    else:
        target = re.match(rf"(?:把|让|将)?({LABEL})(?:的)?", clause)
        if not target:
            raise RequestError("请给出车辆位置、已存在的车名或 #编号。")
        a = reference(scene, target[1])
        rest = clause[target.end() :]
        if not rest:
            raise RequestError("请说明要对车辆做什么。")
        if a.get("source"):
            a["source"]["edited"] = True
    seen = set()
    if place and color:
        seen.add("颜色")
    if place:
        seen.add("车型")

    def once(key):
        if key in seen:
            raise RequestError("同一句中重复给出" + key + "，请拆开说明。")
        seen.add(key)

    while rest:
        if m := re.match(rf"(?:换成|改成|替换为|涂成|改为)(?:一辆)?(?:{COLOR})?{MODEL}", rest):
            once("车型")
            if m[1]:
                once("颜色")
            _set(a, *m.groups())
        elif m := re.match(rf"(?:涂成|换成|改成|设为|改为|颜色为){COLOR}", rest):
            once("颜色")
            a["paint"] = COLORS[m[1]]
        elif m := re.match(rf"(?:向|往)(左|右|前|后)(?:平移|移动|横移|移|挪){METRE}", rest):
            once("纵移" if m[1] in "前后" else "横移")
            amount = value(m[2])
            sx, sy = {"前": (1, 0), "后": (-1, 0), "左": (0, 1), "右": (0, -1)}[m[1]]
            x, y = relative(scene["ego"], a["pose"])
            _advance(a, location(scene["ego"], x + sx * amount, y + sy * amount))
        elif m := re.match(CUT, rest):
            once("行为")
            _behavior(a, "merge")
            a.update(trigger_m=value(m[1]), change_s=value(m[2]))
            a["pose"]["yaw_rad"] = scene["ego"]["yaw_rad"]
        elif m := re.match(
            rf"{CLOCK}(?:开始)?(?:刹车|制动)(?:用|在)({N})(?:秒|s)(?:内|后)?(?:停下|停稳|刹停)", rest
        ):
            once("行为")
            brake(scene, a, ms(m[1]), ms(m[2]))
            defaults.append("制动以匀减速计算，每 0.1 s 写入一帧。")
        elif m := re.match(rf"(?:把)?(?:跟车)?时距(?:为|设为)?({N})(?:秒|s)", rest):
            once("时距")
            a["headway_s"] = value(m[1])
        elif m := re.match(rf"(?:静止|停车)间距(?:为|设为)?{METRE}", rest):
            once("间距")
            a["gap_m"] = value(m[1])
        elif m := re.match(r"(?:改成|改为|保持|开始|设为)?idm(?:跟驰|跟车)(?:行驶)?", rest):
            once("行为")
            _behavior(a, "idm")
            defaults.append(
                "IDM 使用上一物理步的净距和闭合速度。"
                + ("沿用指定起步速度。" if "initial_mps" in a else "未指定初速时按期望速度起步。")
            )
        elif m := re.match(r"(?:改成|改为|保持|开始|设为)?(?:跟驰|跟车|跟随自车)(?:行驶)?", rest):
            once("行为")
            _behavior(a, "yield")
            defaults.append(
                "按上一物理步最近的同向前车调速。"
                + ("沿用指定起步速度。" if "initial_mps" in a else "起步速度按可用间距确定。")
            )
        elif m := re.match(r"(?:改成|改为|保持|设为)?(?:静止|停在原地|停车)", rest):
            once("行为")
            _behavior(a, "parked")
        elif m := re.match(r"(?:改成|改为|保持|开始)?(?:匀速直行|匀速行驶|巡航|直行)", rest):
            once("行为")
            _behavior(a, "cruise")
        elif m := re.match(SPEED, rest):
            once("速度")
            if "行为" not in seen and a["behavior"] == "parked":
                _behavior(a, "cruise")
            if a["behavior"] == "keys":
                raise RequestError("关键帧车辆需要直接编辑轨迹，不能直接改变速度。")
            a["speed_mps"] = value(m[1]) / (1 if m[2] in ("米每秒", "米/秒", "m/s") else 3.6)
        elif m := re.match(rf"时速({N})(?:公里|千米)(?:匀速)?(?:行驶|直行)?", rest):
            once("速度")
            if "行为" not in seen and a["behavior"] == "parked":
                _behavior(a, "cruise")
            if a["behavior"] == "keys":
                raise RequestError("请直接编辑关键帧轨迹。")
            a["speed_mps"] = value(m[1]) / 3.6
        else:
            raise RequestError("无法确认“" + rest[:40] + "”。请注明距离、时间或速度单位。")
        if a.get("path") and "直行" in m[0]:
            raise RequestError("请先关闭沿参考轨迹行驶，再改为固定方向直行。")
        rest = rest[m.end() :]
    if "行为" in seen and a["behavior"] == "parked":
        if "速度" in seen and a["speed_mps"]:
            raise RequestError("静止车辆不能同时给出非零速度。")
        a["speed_mps"] = 0.0
    if a["behavior"] == "parked" and place:
        defaults.append(f"#{a['id']} 将固定在起点。")
    if a["behavior"] not in ("yield", "idm") and {"时距", "间距"} & seen:
        raise RequestError("只有跟驰车可以指定时距或间距。")
    if not a["speed_mps"] and a["behavior"] in ("yield", "cruise", "merge") and "速度" not in seen:
        raise RequestError("请指定车辆速度，例如 4 米每秒。")
    return a


def variant(clause, defaults):
    if not ("自车" in clause or clause.startswith(("对照", "比较", "新增对照", "增加对照"))):
        return
    clause = re.sub(rf"百分之({N})", r"\1%", clause)
    prefix = rf"(?:对照|比较|新增对照|增加对照)?(?:自车)?{CLOCK}(?:让)?(?:自车)?"
    m = re.fullmatch(
        rf"{prefix}(?:(?:向)?(左|右)(?:转向|转)({N})(?:度|°)|(刹车|制动|加速|油门)(?:力度)?(?:({N})%)?|(滑行|松开油门))(?:持续({N})(?:秒|s))?",
        clause,
    )
    if not m:
        return
    stamp, turn, degrees, pedal, amt, coast, hold = m.groups()
    at = ms(stamp)
    if turn:
        policy = "left" if turn == "左" else "right"
        level = math.radians(value(degrees))
        name = f"{turn}转 {value(degrees):g}°"
        if not hold:
            defaults.append("未指定持续时间，转向保持 1 s。")
    elif pedal:
        policy = "brake" if pedal in ("刹车", "制动") else "accelerate"
        level = value(amt) / 100 if amt else (0.72 if policy == "brake" else 0.65)
        name = ("制动" if policy == "brake" else "油门") + f" {level * 100:g}%"
        if not amt:
            defaults.append("未给定踏板幅度，按" + name + " 计算。")
    else:
        policy = "coast"
        level = None
        name = "滑行"
    hold_ms = ms(hold) if hold else (1000 if turn else 0)
    if hold and not hold_ms:
        raise RequestError("持续时间必须大于零。")
    action = dict(policy=policy, at_ms=at, hold_ms=hold_ms)
    if level is not None:
        action.update(level=level)
    suffix = f" · {hold_ms / 1000:g} s" if hold_ms else " · 至结束"
    return dict(name=f"{at / 1000:g} s " + name + suffix, action=action)


def interpret(original, text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1200:
        raise RequestError("请写 1 到 1200 个字符的场景描述。")
    before = document(original)
    scene = deepcopy(before)
    raw = unicodedata.normalize("NFKC", text).lower()
    if re.search(r"(?<=[\d.])[\s,、]+(?=[\d.])", raw):
        raise RequestError("数字中不能有空格或逗号，请用小数点明确数值。")
    clauses = [v.strip() for v in re.split(r"[。；;\n]|(?<!\d)\.(?!\d)", raw) if v.strip()]
    if not 1 <= len(clauses) <= 36:
        raise RequestError("一次可预览 1 至 36 句操作。")
    results = []
    cleared = False
    for index, sentence in enumerate(clauses):
        clause = re.sub(r"[\s,，、]", "", sentence)
        defaults = []
        who = None
        try:
            if clause in ("清空交通", "清空车辆", "移除所有交通车", "只保留自车"):
                scene["actors"] = []
                scene.pop("variants", None)
                cleared = True
                result = "保留自车，清空其他车辆与驾驶对照"
            elif clause in ("清空对照", "移除对照"):
                scene.pop("variants", None)
                result = "清空预设驾驶对照"
            elif m := re.fullmatch(
                rf"(?:场景|实验)?(?:时长|持续|总时长)(?:为|设为|改为)?({N})(?:秒|s)", clause
            ):
                scene["duration_s"] = value(m[1])
                result = f"场景时长 {scene['duration_s']:g} s"
            elif m := re.fullmatch(rf"(?:删除|移除|去掉)({LABEL})", clause):
                a = reference(scene, m[1])
                scene["actors"].remove(a)
                references(scene["actors"], EGO_ID)
                result = f"移除 #{a['id']} {a['name']}"
            elif v := variant(clause, defaults):
                scene.setdefault("variants", []).append(v)
                result = "独立驾驶对照 · " + v["name"]
                defaults.append("与基准驾驶从同一状态分叉，不会改变基准轨迹。")
            else:
                a = actor_clause(scene, clause, defaults)
                who = a["id"]
                result = describe(a, scene["ego"])
        except RequestError as e:
            raise RequestError(f"第 {index + 1} 句，{e}", e.status) from e
        results.append(dict(clause=sentence, description=result, actor=who, defaults=defaults))
    if cleared:
        policies = {a["behavior"] for a in scene["actors"]}
        scene["name"] = next(
            (
                title
                for kind, title in [
                    ("sequence", "连续事件"),
                    ("merge", "旁车切入"),
                    ("idm", "IDM 跟驰"),
                    ("yield", "多车跟驰"),
                    ("keys", "关键帧行驶"),
                    ("cruise", "匀速行驶"),
                    ("parked", "静止车辆"),
                ]
                if kind in policies
            ),
            "自由驾驶",
        )
    plan = document(scene)
    return dict(schema=SCHEMA, before=digest(before), after=digest(plan), steps=results, traffic=plan)
