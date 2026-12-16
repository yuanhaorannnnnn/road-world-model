"""OpenSCENARIO 1.0 and a minimal OpenDRIVE companion map for the editor."""

from math import cos, isclose, sin
from threading import Lock
from xml.etree import ElementTree as ET

from .protocol import RequestError
from .scenario_editor import covered_height, editor_document


_XML_LOCK = Lock()


def _vehicle(xosc, name):
    bounds = xosc.BoundingBox(1.76, 4.30, 1.34, 0, 0, 0.67)
    front = xosc.Axle(0.55, 0.686, 1.59, 1.43, 0.343)
    rear = xosc.Axle(0, 0.686, 1.59, -1.43, 0.343)
    return xosc.Vehicle(name, xosc.VehicleCategory.car, bounds, front, rear, 25, 6, 12)


def _trigger(xosc, name, time_s, point="start"):
    return xosc.ValueTrigger(name, 0, xosc.ConditionEdge.none,
                             xosc.SimulationTimeCondition(time_s, xosc.Rule.greaterThan), point)


def export_xosc(document, road_id, height_at):
    from scenariogeneration import xosc

    entities = xosc.Entities()
    init = xosc.Init()
    for role in ("ego", "lead"):
        actor = document[role]
        entities.add_scenario_object(role, _vehicle(xosc, "reference-car"))
        ground = covered_height(height_at, actor)
        position = xosc.WorldPosition(actor["x_m"], actor["y_m"], ground, actor["yaw_rad"], 0, 0)
        init.add_init_action(role, xosc.TeleportAction(position))
        init.add_init_action(role, xosc.AbsoluteSpeedAction(
            actor.get("speed_mps", 0), xosc.TransitionDynamics(xosc.DynamicsShapes.step, xosc.DynamicsDimension.time, 0)))
    brake = document["brake"]
    dynamics = xosc.TransitionDynamics(xosc.DynamicsShapes.linear, xosc.DynamicsDimension.rate,
                                      brake["deceleration_mps2"])
    event = xosc.Event("LeadBrake", xosc.Priority.overwrite)
    event.add_trigger(_trigger(xosc, "BrakeTime", brake["time_s"]))
    event.add_action("BrakeToStandstill", xosc.AbsoluteSpeedAction(0, dynamics))
    maneuver = xosc.Maneuver("Brake").add_event(event)
    group = xosc.ManeuverGroup("Lead").add_actor("lead").add_maneuver(maneuver)
    act = xosc.Act("FollowLead", starttrigger=xosc.Trigger())
    act.add_maneuver_group(group)
    storyboard = xosc.StoryBoard(init, _trigger(xosc, "ScenarioDuration", document["duration_s"], "stop"))
    storyboard.add_story(xosc.Story("FollowLead").add_act(act))
    with _XML_LOCK:
        root = xosc.Scenario(document["name"], "Road World Model", xosc.ParameterDeclarations(), entities,
                             storyboard, xosc.RoadNetwork(f"{road_id}.xodr"), xosc.Catalog(),
                             osc_minor_version=0).get_element()
    ET.indent(root)
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def export_reference_xodr(road_id, surface, reference_y, *, origin=None, yaw=0.):
    from scenariogeneration import xodr

    start, end = float(surface.x[0]), float(surface.x[-1])
    if origin is None:
        origin = (start, reference_y)
    # Project the coverage rectangle onto the spawn heading, including northbound roads.
    c, s = cos(yaw), sin(yaw)
    distances = [(x-origin[0])*c + (y-origin[1])*s for x in (start, end) for y in (surface.y[0], surface.y[-1])]
    offset = float(min(distances))
    view = xodr.PlanView()
    view.add_fixed_geometry(xodr.Line(float(max(distances)-offset)),
                            origin[0]+offset*c, origin[1]+offset*s, yaw)
    lanes = xodr.LaneSection(0, xodr.Lane(xodr.LaneType.none))
    lanes.add_right_lane(xodr.Lane(a=3.5))
    lanes.add_left_lane(xodr.Lane(a=3.5))
    road = xodr.Road(1, view, xodr.Lanes().add_lanesection(lanes), name="Reference corridor (schematic)")
    network = xodr.OpenDrive(road_id, revMinor="7").add_road(road)
    network.adjust_roads_and_lanes()
    root = network.get_element()
    ET.indent(root)
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def _one(node, path):
    matches = node.findall(path)
    if len(matches) != 1:
        raise ValueError(f"expected one {path}")
    return matches[0]


def _children(node, tags):
    if sorted(child.tag for child in node) != sorted(tags.split()):
        raise ValueError(f"unsupported {node.tag} structure")


def _time(trigger):
    _children(trigger, "ConditionGroup")
    group = _one(trigger, "ConditionGroup")
    _children(group, "Condition")
    condition = _one(group, "Condition")
    if float(condition.get("delay", 0)) != 0 or condition.get("conditionEdge") != "none":
        raise ValueError("only immediate level-triggered conditions are supported")
    _children(condition, "ByValueCondition")
    value = _one(condition, "ByValueCondition")
    _children(value, "SimulationTimeCondition")
    rule = _one(value, "SimulationTimeCondition")
    if rule.get("rule") != "greaterThan":
        raise ValueError("only greaterThan simulation time is supported")
    return float(rule.attrib["value"])


def _speed(node, shape, dimension):
    _children(node, "LongitudinalAction")
    action = _one(node, "LongitudinalAction")
    _children(action, "SpeedAction")
    speed = _one(action, "SpeedAction")
    _children(speed, "SpeedActionDynamics SpeedActionTarget")
    dynamics = _one(speed, "SpeedActionDynamics")
    if (dynamics.get("dynamicsShape"), dynamics.get("dynamicsDimension")) != (shape, dimension):
        raise ValueError(f"only {shape} {dimension} speed control is supported here")
    target = _one(speed, "SpeedActionTarget")
    _children(target, "AbsoluteTargetSpeed")
    return float(_one(target, "AbsoluteTargetSpeed").attrib["value"]), float(dynamics.attrib["value"])


def import_xosc(xml, road_id, height_at):
    if not isinstance(xml, str) or not xml or len(xml) > 60000:
        raise RequestError("provide one .xosc file of up to 60 KB")
    if "<!" in xml:
        raise RequestError("XML declarations for entities and DTDs are unsupported")
    try:
        root = ET.fromstring(xml)
        if root.tag != "OpenSCENARIO":
            raise ValueError("expected OpenSCENARIO document")
        _children(root, "FileHeader CatalogLocations RoadNetwork Entities Storyboard" +
                  (" ParameterDeclarations" if root.find("ParameterDeclarations") is not None else ""))
        header = _one(root, "FileHeader")
        if (header.get("revMajor"), header.get("revMinor")) != ("1", "0"):
            raise ValueError("only OpenSCENARIO XML 1.0 is supported")
        for parameters in root.findall("ParameterDeclarations"):
            _children(parameters, "")
        _children(_one(root, "CatalogLocations"), "")
        network = _one(root, "RoadNetwork")
        _children(network, "LogicFile")
        if _one(network, "LogicFile").get("filepath") != f"{road_id}.xodr":
            raise ValueError("scenario references a different road")
        entities = _one(root, "Entities")
        _children(entities, "ScenarioObject ScenarioObject")
        for entity in entities:
            _children(entity, "Vehicle")
            if _one(entity, "Vehicle").get("name") != "reference-car":
                raise ValueError("only the built-in reference-car asset is supported")
        references = [node.get("name") for node in entities]
        if sorted(references) != ["ego", "lead"]:
            raise ValueError("expected the ego and lead vehicles")
        board = _one(root, "Storyboard")
        _children(board, "Init Story StopTrigger")
        init = _one(board, "Init")
        _children(init, "Actions")
        actions = _one(init, "Actions")
        _children(actions, "Private Private")
        actors = {}
        for private in actions:
            role = private.attrib["entityRef"]
            if role not in references or role in actors:
                raise ValueError("unknown or duplicate initial vehicle")
            _children(private, "PrivateAction PrivateAction")
            teleport = _one(private, "PrivateAction/TeleportAction")
            _children(teleport, "Position")
            _children(_one(teleport, "Position"), "WorldPosition")
            position = _one(teleport, "Position/WorldPosition").attrib
            actor = {key: float(position[attr]) for key, attr in
                     (("x_m", "x"), ("y_m", "y"), ("yaw_rad", "h"))}
            ground = covered_height(height_at, actor)
            if (not isclose(float(position["z"]), ground, abs_tol=0.01)
                    or any(float(position.get(axis, 0)) != 0 for axis in ("p", "r"))):
                raise ValueError("vehicle pose must be on the current road surface without pitch or roll")
            speed_action = next(child for child in private if child.find("LongitudinalAction") is not None)
            speed, step = _speed(speed_action, "step", "time")
            if step != 0 or (role == "ego" and speed != 0):
                raise ValueError("ego must start stationary and initial speeds must be immediate")
            actors[role] = actor if role == "ego" else {**actor, "speed_mps": speed}
        story = _one(board, "Story")
        if [node.tag for node in story if node.tag != "ParameterDeclarations"] != ["Act"]:
            raise ValueError("exactly one act is supported")
        for parameters in story.findall("ParameterDeclarations"):
            _children(parameters, "")
        act = _one(story, "Act")
        _children(act, "ManeuverGroup StartTrigger StopTrigger")
        for trigger in ("StartTrigger", "StopTrigger"):
            _children(_one(act, trigger), "")
        group = _one(act, "ManeuverGroup")
        _children(group, "Actors Maneuver")
        actor_list = _one(group, "Actors")
        _children(actor_list, "EntityRef")
        if (_one(actor_list, "EntityRef").get("entityRef") != "lead" or
                actor_list.get("selectTriggeringEntities") != "false" or group.get("maximumExecutionCount") != "1"):
            raise ValueError("only one execution for the lead vehicle is supported")
        maneuver = _one(group, "Maneuver")
        _children(maneuver, "Event" + (" ParameterDeclarations" if maneuver.find("ParameterDeclarations") is not None else ""))
        for parameters in maneuver.findall("ParameterDeclarations"):
            _children(parameters, "")
        event = _one(maneuver, "Event")
        _children(event, "Action StartTrigger")
        if event.get("priority") != "overwrite" or event.get("maximumExecutionCount") != "1":
            raise ValueError("only one overwrite braking event is supported")
        action = _one(event, "Action")
        _children(action, "PrivateAction")
        target, deceleration = _speed(_one(action, "PrivateAction"), "linear", "rate")
        if target != 0:
            raise ValueError("only braking to standstill is supported")
        return editor_document({"name": header.attrib["description"], **actors,
                                "brake": {"time_s": _time(_one(event, "StartTrigger")),
                                          "deceleration_mps2": deceleration},
                                "duration_s": _time(_one(board, "StopTrigger"))})
    except (ET.ParseError, KeyError, ValueError, TypeError, StopIteration) as error:
        if isinstance(error, RequestError):
            raise
        raise RequestError(f"unsupported OpenSCENARIO: {error}") from error
