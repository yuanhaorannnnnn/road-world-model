"""OpenSCENARIO 1.0 and a minimal OpenDRIVE companion map for the editor."""

import json
import math
from math import cos, isclose, sin
from threading import Lock
from xml.etree import ElementTree as ET

from .lane_graph import LaneGraph, SCHEMA as LANE_GRAPH_SCHEMA
from .protocol import RequestError, fields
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


def _user_data(parent, code, value):
    ET.SubElement(parent, "userData", code=code, value=json.dumps(value, allow_nan=False, separators=(",", ":")))


def export_lane_graph_xodr(graph, *, name="roadworld-map"):
    """One road per directed lane. Offset the right driving lane onto the reference."""
    root = ET.Element("OpenDRIVE")
    ET.SubElement(root, "header", revMajor="1", revMinor="7", name=name)
    for lane in graph.lanes.values():
        road = ET.SubElement(root, "road", name=lane.id, id=lane.id, length=str(lane.length_m), junction="-1")
        link = ET.SubElement(road, "link")
        view = ET.SubElement(road, "planView")
        profile = ET.SubElement(road, "elevationProfile")
        xyz = lane.centerline_xyz_m
        for i, (a, b) in enumerate(zip(xyz, xyz[1:])):
            s = str(lane.s[i])
            dx, dy, dz = b - a
            length = math.hypot(dx, dy)
            geometry = ET.SubElement(view, "geometry", s=s, x=str(a[0]), y=str(a[1]),
                                     hdg=str(math.atan2(dy, dx)), length=str(length))
            ET.SubElement(geometry, "line")
            ET.SubElement(profile, "elevation", s=s, a=str(a[2]), b=str(dz / length), c="0", d="0")
        lanes = ET.SubElement(road, "lanes")
        ET.SubElement(lanes, "laneOffset", s="0", a=str(lane.width_m / 2), b="0", c="0", d="0")
        section = ET.SubElement(lanes, "laneSection", s="0")
        ET.SubElement(ET.SubElement(section, "center"), "lane", id="0", type="none", level="false")
        driving = ET.SubElement(ET.SubElement(section, "right"), "lane", id="-1", type="driving", level="false")
        lane_link = ET.SubElement(driving, "link")
        for tag, refs, contact in (("predecessor", lane.predecessors, "end"),
                                   ("successor", lane.successors, "start")):
            if refs:
                ET.SubElement(link, tag, elementType="road", elementId=refs[0], contactPoint=contact)
                ET.SubElement(lane_link, tag, id="-1")
        ET.SubElement(driving, "width", sOffset="0", a=str(lane.width_m), b="0", c="0", d="0")
        ET.SubElement(driving, "speed", sOffset="0", max=str(lane.speed_limit_mps), unit="m/s")
        # OpenDRIVE has one road link per end. Preserve branches and the exact
        # last vertex (reconstruction from atan2 and length loses low bits).
        extras = dict(lane_type=lane.lane_type, left_neighbor=lane.left_neighbor,
                      right_neighbor=lane.right_neighbor, stop_line_s_m=lane.stop_line_s_m,
                      signal_group_id=lane.signal_group_id)
        for key in ("predecessors", "successors"):
            if len(getattr(lane, key)) > 1:
                extras[key] = getattr(lane, key)
        _user_data(road, "roadworld.lane", dict(end_xyz_m=xyz[-1].tolist(), fields=extras))
    if graph.conflict_zones:
        _user_data(root, "roadworld.conflict_zones", [vars(z) for z in graph.conflict_zones])
    ET.indent(root)
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def _attr(node, key, default=None):
    n = float(node.get(key, default))
    if not math.isfinite(n):
        raise ValueError(f"nonfinite {node.tag} {key}")
    return n


def _constant(node):
    if any(_attr(node, k, 0) for k in "bcd"):
        raise ValueError(f"only constant {node.tag} supported")
    return _attr(node, "a")


def _road_samples(road, sections, step, budget):
    """Sample the road reference once, including every elevation and section break."""
    geometry = []
    stations = set(sections)
    end = 0.0
    for g in _one(road, "planView"):
        if g.tag != "geometry" or len(g) != 1 or g[0].tag not in ("arc", "line"):
            raise ValueError(f"unsupported planView geometry: {', '.join(c.tag for c in g) or g.tag}")
        start = _attr(g, "s", end)
        length = _attr(g, "length")
        if length <= 0 or not isclose(start, end, abs_tol=1e-6):
            raise ValueError("invalid geometry stations")
        curvature = _attr(g[0], "curvature") if g[0].tag == "arc" else 0.
        end = start + length
        geometry.append((start, _attr(g, "x"), _attr(g, "y"), _attr(g, "hdg", 0), curvature))
        stations.add(start)
    if not geometry or not sections or sections[0] != 0 or sections[-1] >= end:
        raise ValueError("invalid road or laneSection range")
    stations.add(end)
    elevations = [(_attr(e, "s", 0), *(_attr(e, k, 0) for k in "abcd"))
                  for e in road.findall("elevationProfile/elevation")]
    if not elevations or elevations[0][0] > 0:
        elevations.insert(0, (0., 0., 0., 0., 0.))
    stations.update(e[0] for e in elevations)
    if min(stations) < 0 or max(stations) > end or elevations != sorted(elevations):
        raise ValueError("invalid elevation stations")
    points = []
    breaks = sorted(stations)
    gi = ei = 0
    for index, start in enumerate(breaks):
        while gi + 1 < len(geometry) and geometry[gi + 1][0] <= start:
            gi += 1
        while ei + 1 < len(elevations) and elevations[ei + 1][0] <= start:
            ei += 1
        s0, x, y, angle, curvature = geometry[gi]
        se, a, b, c, d = elevations[ei]
        span = breaks[index + 1] - start if start < end else 0
        count = max(1, math.ceil(span / step)) if curvature or c or d else 1
        if len(points) + count > budget:
            raise ValueError("OpenDRIVE sample limit exceeded")
        for j in range(count):
            s = start + j * span / count
            ds = s - s0
            half = curvature * ds / 2
            chord = ds * sin(half) / half if half else ds
            h = s - se
            z = a + h * (b + h * (c + h * d))
            points.append((s, x + chord * cos(angle + half), y + chord * sin(angle + half), z, angle + 2 * half))
    return points


def _driving_lanes(section, offset):
    for side, sign in (("right", -1), ("left", 1)):
        edge = offset
        for lane in sorted(section.findall(side + "/lane"), key=lambda n: abs(int(n.attrib["id"]))):
            key = int(lane.attrib["id"])
            if key * sign <= 0:
                raise ValueError("invalid lane side")
            width = _constant(_one(lane, "width"))
            if width <= 0:
                raise ValueError("invalid lane width")
            if lane.get("type") == "driving":
                yield key, lane, width, edge + sign * width / 2
            edge += sign * width


def _read_roads(root, step):
    rows, ids, last = [], {}, {}
    # Bound expanded geometry independently of XML size and user-specified arc step.
    remaining = 500_000
    for road in root.findall("road"):
        key = road.attrib["id"]
        if key in last:
            raise ValueError("duplicate road id")
        sections = road.findall("lanes/laneSection")
        starts = [_attr(section, "s", 0) for section in sections]
        samples = _road_samples(road, starts, step, remaining)
        if starts != sorted(set(starts)):
            raise ValueError("invalid lane sections")
        last[key] = len(starts) - 1
        remaining -= len(samples)
        indexes = {p[0]: i for i, p in enumerate(samples)}
        lanes = _one(road, "lanes")
        offsets = lanes.findall("laneOffset")
        offset = _constant(_one(lanes, "laneOffset")) if offsets else 0.
        meta = road.find("userData[@code='roadworld.lane']")
        extra = {} if meta is None else json.loads(meta.attrib["value"])
        fields(extra, ("end_xyz_m", "fields"))
        fields(extra.get("fields", {}), ("lane_type", "left_neighbor", "right_neighbor", "predecessors",
                                        "successors", "stop_line_s_m", "signal_group_id"))
        if extra and (len(sections) != 1 or len(lanes.findall("laneSection/right/lane")) != 1):
            raise ValueError("expected a single Roadworld driving lane")
        for i, section in enumerate(sections):
            lo = indexes[starts[i]]
            hi = indexes[starts[i + 1]] + 1 if i < last[key] else len(samples)
            driving = list(_driving_lanes(section, offset))
            for number, lane, width, lateral in driving:
                remaining -= hi - lo
                if remaining < 0:
                    raise ValueError("OpenDRIVE sample limit exceeded")
                address = (key, i, number)
                if address in ids:
                    raise ValueError("duplicate lane id")
                ids[address] = key if not last[key] and len(driving) == 1 else f"{key}:{i}:{number}"
                xyz = [[x - lateral * sin(h), y + lateral * cos(h), z] for _, x, y, z, h in samples[lo:hi]]
                if "end_xyz_m" in extra:
                    xyz[-1] = extra["end_xyz_m"]
                if number > 0:  # Left lanes run against increasing road s (right-hand traffic).
                    xyz.reverse()
                data = dict(id=ids[address], width_m=width, centerline_xyz_m=xyz)
                speed = lane.find("speed")
                if speed is not None:
                    factor = {"m/s": 1, "km/h": 1 / 3.6, "mph": .44704}[speed.get("unit", "m/s")]
                    data["speed_limit_mps"] = _attr(speed, "max") * factor
                rows.append((address, road, lane, data, extra.get("fields", {})))

    for (key, index, number), road, lane, data, extras in rows:
        for tag, delta in (("predecessor", -1), ("successor", 1)):
            target, section = key, index + delta
            if not 0 <= section <= last[key]:
                link = road.find("link/" + tag)
                if link is None or link.get("elementType", "road") != "road":
                    continue
                target = link.attrib["elementId"]
                section = last[target] if link.get("contactPoint", "end" if delta < 0 else "start") == "end" else 0
            lane_link = lane.find("link/" + tag)
            target_id = int(lane_link.attrib["id"]) if lane_link is not None else number
            ref = ids.get((target, section, target_id))
            if ref is not None:
                forward = delta > 0 if number < 0 else delta < 0
                data["successors" if forward else "predecessors"] = [ref]
        for side, delta in (("left", 1), ("right", -1)):
            other = number + delta * (1 if number < 0 else -1)
            data[side + "_neighbor"] = ids.get((key, index, other))
        data.update(extras)
    return [row[3] for row in rows]


def import_xodr_lane_graph(xml, *, max_bytes=2_000_000, arc_step_m=1.0):
    """Import the line/arc, constant-width driving subset of OpenDRIVE."""
    if not isinstance(xml, str) or not xml or type(max_bytes) is not int or len(xml) > max_bytes:
        raise RequestError("expected a nonempty .xodr within max_bytes")
    if "<!" in xml:
        raise RequestError("XML declarations for entities and DTDs are unsupported")
    try:
        if len(xml.encode()) > max_bytes:
            raise ValueError("file exceeds max_bytes")
        if type(arc_step_m) not in (float, int) or not math.isfinite(arc_step_m) or arc_step_m <= 0:
            raise ValueError("expected positive arc_step_m")
        root = ET.fromstring(xml)
        if root.tag != "OpenDRIVE":
            raise ValueError("expected OpenDRIVE")
        zones = root.find("userData[@code='roadworld.conflict_zones']")
        return LaneGraph.from_document(dict(schema=LANE_GRAPH_SCHEMA, lanes=_read_roads(root, arc_step_m),
                                            conflict_zones=[] if zones is None else json.loads(zones.attrib["value"])))
    except (ET.ParseError, KeyError, TypeError, ValueError, OverflowError, RecursionError) as error:
        raise RequestError(f"unsupported OpenDRIVE: {error}") from error
