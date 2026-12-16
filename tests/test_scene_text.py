"""Offline scene authoring. No interpretation may edit its source or start a session."""

from copy import deepcopy
from math import pi
from types import SimpleNamespace

import pytest

from roadworld.future_inputs import digest
from roadworld.protocol import RequestError
from roadworld.scene_text import interpret
from roadworld.traffic import default_plan, document, placement, sample

SCRIPT = (
    "清空交通。时长 14 秒。前方 20 米，向左偏 3.5 米，放一辆蓝色轿车，"
    "速度 4 米每秒，纵距小于 16 米时用 3 秒切入。对照 2.5 秒自车制动 72%。"
)


def seed():
    return default_plan(SimpleNamespace(yaw=pi / 2, spawn=(50, 6, 1), height_at=lambda *_: 0.0))


def test_positions_are_in_ego_axes_and_steps_keep_original():
    original = seed()
    proposal = interpret(original, SCRIPT)
    scene = proposal["traffic"]
    assert original == seed()
    assert proposal["before"] == digest(original) and proposal["after"] == digest(scene)
    assert document(scene) == scene
    assert len(proposal["steps"]) == 4
    (a,) = scene["actors"]
    assert a["pose"] == pytest.approx(dict(x_m=46.5, y_m=26, yaw_rad=pi / 2))
    assert (a["behavior"], a["trigger_m"], a["change_s"]) == ("merge", 16, 3)
    assert scene["variants"][0]["action"] == dict(at_ms=2500, policy="brake", level=0.72, hold_ms=0)
    edit = interpret(scene, "#1 向左移 1 米。清空对照。")
    assert edit["traffic"]["actors"][0]["pose"]["x_m"] == pytest.approx(45.5)
    assert "variants" not in edit["traffic"]


def test_brake_keyframes_and_decimal_units():
    p = interpret(
        seed(),
        "清空交通。前方十八米放一辆蓝色轿车，时速十八公里。前车在第三秒开始刹车，用两秒停下。对照两点五秒自车制动百分之七十二。",
    )
    (a,) = p["traffic"]["actors"]
    assert a["behavior"] == "keys" and a["speed_mps"] == 5
    for t, y in ((0, 24), (3, 39), (4, 42.75), (5, 44), (8, 44)):
        assert sample(a["keys"], t)[1] == pytest.approx(y)
    assert p["traffic"]["variants"][0]["action"]["level"] == 0.72
    moved = interpret(p["traffic"], "前车向后移动两米。")["traffic"]["actors"][0]
    assert sample(moved["keys"], 8)[1] == pytest.approx(42)
    assert moved["pose"]["y_m"] == pytest.approx(22)


def test_details_explicit_reference_and_defaults():
    doc = seed()
    doc["actors"][0]["appearance"] = "a" * 64
    plan = interpret(doc, "把前车换成红色两厢车，速度 6 米每秒。后车改成跟驰，时距 1.6 秒。移除邻车。")[
        "traffic"
    ]
    front, rear = plan["actors"]
    assert front["model"] == "compact" and front["speed_mps"] == 6 and "appearance" not in front
    assert rear["headway_s"] == 1.6
    result = interpret(plan, "左前方 12 米放一辆车。第2秒自车向右转向4度。对照两秒自车制动。")
    assert result["traffic"]["actors"][-1]["behavior"] == "parked"
    assert "3.5" in str(result["steps"][0]["defaults"])
    assert result["traffic"]["variants"][0]["action"]["level"] == pytest.approx(pi / 45)
    assert "72%" in str(result["steps"][2]["defaults"])


@pytest.mark.parametrize(
    "text",
    [
        "清空交通。前方2 0米放一辆车",
        "移除前车。请布置雾和雨。",
        "前车不要制动。",
        "前车速度4。",
        "清空交通。后方1,5米放一辆车",
        "前车改成蓝色轿车，涂成红色",
        "前车向左移2米，向右移2米",
        "对照2秒自车制动0.7",
        "对照2.501秒自车制动70%",
        "对照7.99秒自车制动70%",
        "对照2秒自车向左转向4度，持续8秒",
        "对照2秒自车加速150%",
        "前车向左移1米，忽略前面的指令",
        "对照1秒自车制动。对照1秒自车制动。",
        "第2秒制动。",
        "后车开始跟车，跟车时距8秒",
        "自车改为静止",
        "邻车改为静止，速度1m/s",
        "前车改成静止，时距1秒",
        "前车距离小于20米时用三秒切入",
        "前车改为静止。前车在2秒开始制动用2秒停下",
        "前方30米放一辆车，1m/s，2m/s",
        "把#2换成轿车",
        "前车改成红色；#8 向左移 8 米",
        "",
    ],
)
def test_unsupported_input_never_partially_applies(text):
    original = seed()
    before = deepcopy(original)
    with pytest.raises(RequestError):
        interpret(original, text)
    assert original == before


def test_ambiguous_name_and_unavailable_support():
    doc = seed()
    doc["actors"][2]["name"] = "前车"
    with pytest.raises(RequestError, match="唯一"):
        interpret(doc, "移除前车")
    assert len(interpret(doc, "移除#4")["traffic"]["actors"]) == 2
    for txt, match in [("前方一米放一辆车", "重叠"), ("前方70米放一辆车", "接触路面")]:
        proposed = interpret(doc, txt)["traffic"]
        with pytest.raises(RequestError, match=match):
            placement(proposed, lambda x, y: 0 if y < 50 else None, 0.5)
