#!/usr/bin/env python3
"""Reproduce a distance-triggered cut-in with an esmini NPC and a PhysX ego."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roadworld.cutin_editor import DEFAULT_CUTIN, cutin_document
from roadworld.esmini_runtime import ESMINI_RELEASE, EsminiRuntime
from roadworld.physics import FIXED_DT, NOMINAL_SPAWN_CLEARANCE
from roadworld.physx_adapter import PhysXSimulator
from roadworld.protocol import VehicleControl
from roadworld.scenarios import ScenarioActor
from roadworld.scene import file_sha256


PACKAGE = ROOT / ".deps/esmini-3.12.1/esmini-demo"
TRIGGER = "CutInStartCondition"
THRESHOLD_M = DEFAULT_CUTIN["threshold_m"]
BRAKE_TIME_S = DEFAULT_CUTIN["early_brake_s"]
DURATION_S = DEFAULT_CUTIN["duration_s"]
REAR_AXLE_X = -1.59  # native/physics/vehicle.cpp, reference PhysX vehicle


def derivative(source, destination, config=DEFAULT_CUTIN, *, road=None):
    """Adapt only the trusted upstream fixture. The editor doesn't consume this XML."""
    root = ET.parse(source)
    for entry, attribute in [("CatalogLocations/VehicleCatalog/Directory", "path"),
                             ("RoadNetwork/LogicFile", "filepath")]:
        node = root.find(entry)
        node.set(attribute, str((source.parent / node.get(attribute)).resolve()))
    network = root.find("RoadNetwork")
    network.remove(network.find("SceneGraphFile"))
    if road is not None:
        network.find("LogicFile").set("filepath", str(road.resolve(strict=True)))
    root.find("./FileHeader").set("description", "Distance-triggered cut-in with external ego")

    ego = root.find(".//ScenarioObject[@name='Ego']")
    node = ET.SubElement(ET.SubElement(ego, "ObjectController"), "Controller", name="ExternalEgo")
    properties = ET.SubElement(node, "Properties")
    ET.SubElement(properties, "Property", name="esminiController", value="ExternalController")
    ET.SubElement(properties, "Property", name="mode", value="override")
    ET.SubElement(properties, "Property", name="useGhost", value="false")
    ego_init = root.find(".//Init/Actions/Private[@entityRef='Ego']")
    ego_init.find(".//AbsoluteTargetSpeed").set("value", "0")
    ET.SubElement(ET.SubElement(ego_init, "PrivateAction"), "ActivateControllerAction",
                  longitudinal="true", lateral="true")
    for actor, role in (("Ego", "ego"), ("OverTaker", "npc")):
        position = root.find(f".//Init/Actions/Private[@entityRef='{actor}']//LanePosition")
        position.set("s", str(config[f"{role}_s_m"]))
        position.set("laneId", str(config[f"{role}_lane"]))

    maneuver = root.find(".//Maneuver[@name='CutInManeuver']")
    speed_target = maneuver.find(".//Event[@name='OverTakerStartSpeedEvent']//SpeedActionTarget")
    speed_target.remove(speed_target.find("RelativeTargetSpeed"))
    ET.SubElement(speed_target, "AbsoluteTargetSpeed", value=str(config["npc_speed_mps"]))
    maneuver.remove(maneuver.find("./Event[@name='OvertakerBrakeEvent']"))
    condition = maneuver.find(".//Condition[@name='CutInStartCondition']//EntityCondition")
    condition.remove(condition.find("TimeHeadwayCondition"))
    ET.SubElement(condition, "RelativeDistanceCondition", entityRef="$owner", value=str(config["threshold_m"]),
                  freespace="false", coordinateSystem="road", relativeDistanceType="longitudinal", rule="lessThan")
    stop = root.find("./Storyboard/StopTrigger/ConditionGroup/Condition")
    stop.set("delay", "0")
    stop.set("conditionEdge", "none")
    value = stop.find("ByValueCondition")
    value.remove(value.find("StoryboardElementStateCondition"))
    ET.SubElement(value, "SimulationTimeCondition", value=str(config["duration_s"] + FIXED_DT), rule="greaterThan")
    ET.indent(root)
    root.write(destination, encoding="utf-8", xml_declaration=True)


def fixture_mesh(runtime, ego_id):
    """Build the test contact strip from lane elevation and crossfall in the official XODR."""
    vertices, triangles = [], []
    for index, distance in enumerate(range(-12, 133, 2)):
        point = runtime.lane_ahead(ego_id, distance)
        for lateral in (-8, 8):
            vertices.append((point.x - lateral * math.sin(point.heading),
                             point.y + lateral * math.cos(point.heading),
                             point.z + lateral * math.sin(point.roll)))
        if index:
            left = 2 * index
            triangles.extend(((left - 2, left, left - 1), (left - 1, left, left + 1)))
    return vertices, triangles


def obstacle_center(actor):
    """The OpenSCENARIO origin is the rear axle on the ground, PhysX consumes box centre."""
    return (actor.x + actor.center_x * math.cos(actor.yaw) - actor.center_y * math.sin(actor.yaw),
            actor.y + actor.center_x * math.sin(actor.yaw) + actor.center_y * math.cos(actor.yaw),
            actor.z + actor.center_z)


def rear_xy(vehicle):
    return tuple((a + b) / 2 for a, b in zip(vehicle["wheels"][2]["position"][:2],
                                             vehicle["wheels"][3]["position"][:2]))


def host_control(runtime, ego_id, vehicle, elapsed, early_brake, triggered, config):
    if early_brake and elapsed + 1e-9 >= config["early_brake_s"]:
        return VehicleControl(brake=0.72)
    rear_x, rear_y = rear_xy(vehicle)
    target = runtime.lane_ahead(ego_id, 8)
    desired_yaw = math.atan2(target.y - rear_y, target.x - rear_x)
    error = math.remainder(desired_yaw - vehicle["yaw"], 2 * math.pi)
    steer = float(np.clip(math.atan(2 * 2.86 * math.sin(error) / 8), -0.4, 0.4))
    error_mps = (config["npc_speed_mps"] if triggered else 7) - vehicle["bus"]["longitudinal_speed_mps"]
    return VehicleControl(steer, float(np.clip(error_mps * .25, 0, .65)),
                          float(np.clip(-error_mps * .15, 0, .5)))


def run(library, scenario, *, early_brake, trace_path=None, config=DEFAULT_CUTIN, contact_mesh=None, host_attitude=False):
    with EsminiRuntime(library, scenario) as runtime:
        ego_id, npc_id = runtime.object_id("Ego"), runtime.object_id("OverTaker")
        initial_ego, initial_npc = runtime.state(ego_id), runtime.state(npc_id)
        if contact_mesh is None:
            vertices, triangles = fixture_mesh(runtime, ego_id)
        else:
            with np.load(contact_mesh) as mesh:
                vertices, triangles = mesh["vertices"], mesh["triangles"]
        spawn = (initial_ego.x - REAR_AXLE_X * math.cos(initial_ego.yaw),
                 initial_ego.y - REAR_AXLE_X * math.sin(initial_ego.yaw),
                 initial_ego.z + NOMINAL_SPAWN_CLEARANCE)
        npc = ScenarioActor(1, obstacle_center(initial_npc),
                            (initial_npc.length / 2, initial_npc.width / 2, initial_npc.height / 2),
                            initial_npc.yaw, initial_npc.speed)
        assert initial_ego.lane_id != initial_npc.lane_id, "expected two adjacent lanes"
        simulator = PhysXSimulator(vertices, triangles, spawn, initial_ego.yaw, actors=(npc,))
        try:
            records = []
            state = simulator.state()
            for step in range(math.ceil(config["duration_s"] / FIXED_DT - 1e-9)):
                ego = state.vehicle
                x, y = rear_xy(ego)
                speed = ego["bus"]["longitudinal_speed_mps"]
                command = host_control(runtime, ego_id, ego, step * FIXED_DT, early_brake,
                                       any(name == TRIGGER for name, _ in runtime.conditions), config)
                pitch_roll = None
                if host_attitude:
                    qx, qy, qz, qw = ego["orientation"]
                    pitch = math.asin(np.clip(2 * (qw * qy - qz * qx), -1., 1.))
                    roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
                    pitch_roll = (pitch, roll)
                runtime.report_external_ego(ego_id, x, y, ego["yaw"], speed, pitch_roll=pitch_roll)
                runtime.step(FIXED_DT)
                synced, scenario_npc = runtime.state(ego_id), runtime.state(npc_id)
                center = obstacle_center(scenario_npc)
                simulator.set_actor_target(npc.id, center, scenario_npc.yaw)
                state = simulator.step(command, FIXED_DT)
                native_npc = state.actors[npc.id]
                records.append({
                    "tick": step + 1, "time_s": runtime.time,
                    "ego_host_x_m": x, "ego_host_y_m": y, "ego_host_speed_mps": speed,
                    "ego_esmini_x_m": synced.x, "ego_esmini_y_m": synced.y, "ego_esmini_speed_mps": synced.speed,
                    "ego_yaw_error_rad": abs(math.remainder(ego["yaw"] - synced.yaw, 2 * math.pi)),
                    "ego_lane_id": synced.lane_id, "ego_s_m": synced.s, "ego_t_m": synced.t,
                    "npc_x_m": scenario_npc.x, "npc_y_m": scenario_npc.y, "npc_s_m": scenario_npc.s,
                    "npc_speed_mps": scenario_npc.speed,
                    "npc_lane_id": scenario_npc.lane_id, "npc_lane_offset_m": scenario_npc.lane_offset, "npc_t_m": scenario_npc.t,
                    "gap_m": scenario_npc.s - synced.s, "brake": command.brake,
                    "ego_sync_error_m": math.hypot(x - synced.x, y - synced.y),
                    "npc_sync_error_m": math.dist(center, native_npc["position"]),
                    "collision": any(c["actor_id"] == npc.id for c in state.vehicle["chassis_contacts"]),
                })
                if contact_mesh is not None:
                    # Host inputs refer to the preceding tick, actor poses to the completed step.
                    wheels = state.vehicle["wheels"]
                    after_x, after_y = rear_xy(state.vehicle)
                    records[-1].update(
                        ego_after_x_m=after_x, ego_after_y_m=after_y,
                        host_time_s=ego["time"], ego_yaw_rad=ego["yaw"], ego_synced_yaw_rad=synced.yaw,
                        ego_synced_pitch_rad=synced.pitch, ego_synced_roll_rad=synced.roll,
                        ego_pitch_rad=pitch_roll[0] if pitch_roll else None,
                        ego_roll_rad=pitch_roll[1] if pitch_roll else None,
                        npc_box_yaw_rad=native_npc["yaw"], throttle=command.throttle, steering_rad=command.steering_rad,
                        ego_contact_count=sum(w["contact"] for w in wheels),
                        ego_lane_offset_m=synced.lane_offset, ego_road_z_m=synced.z,
                        npc_road_z_m=scenario_npc.z, npc_yaw_rad=scenario_npc.yaw,
                        npc_box_x_m=native_npc["position"][0], npc_box_y_m=native_npc["position"][1],
                        npc_box_bottom_m=native_npc["position"][2] - scenario_npc.height / 2,
                        npc_half_length_m=scenario_npc.length / 2, npc_half_width_m=scenario_npc.width / 2,
                        npc_center_x_m=scenario_npc.center_x, npc_center_y_m=scenario_npc.center_y,
                    )
            if trace_path is not None:
                with trace_path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, records[0].keys())
                    writer.writeheader()
                    writer.writerows(records)
            triggers = [time for name, time in runtime.conditions if name == TRIGGER]
            storyboard = [event for event in runtime.storyboard if event[1] == "CutInAction"]
            return {
                "triggers_s": triggers, "cut_in_action_states": storyboard,
                **({"frames": replay_frames(records, triggers, storyboard)} if trace_path is None else {}),
                "initial_npc_lane": initial_npc.lane_id, "target_lane": initial_ego.lane_id,
                "final_npc_lane": records[-1]["npc_lane_id"],
                "final_lane_offset_m": records[-1]["npc_lane_offset_m"],
                "min_gap_m": min(row["gap_m"] for row in records),
                "max_ego_position_error_m": max(row["ego_sync_error_m"] for row in records),
                "max_ego_yaw_error_rad": max(row["ego_yaw_error_rad"] for row in records),
                "max_ego_speed_error_mps": max(abs(row["ego_host_speed_mps"] - row["ego_esmini_speed_mps"])
                                                 for row in records),
                "max_npc_position_error_m": max(row["npc_sync_error_m"] for row in records),
                "max_clock_error_s": max(abs(row["tick"] * FIXED_DT - row["time_s"]) for row in records),
                "collision": any(row["collision"] for row in records),
                "speed_at_4s_mps": records[round(4 / FIXED_DT) - 1]["ego_host_speed_mps"],
                "trigger_sample": (min(records, key=lambda row: abs(row["time_s"] - triggers[0])) if triggers else None),
            }
        finally:
            simulator.close()


def replay_frames(records, triggers, storyboard):
    # Keep the native trigger/completion ticks plus a 20 Hz playback trace.
    noteworthy_ticks = {round(time / FIXED_DT) for time in [*triggers, *(event[0] for event in storyboard)]}
    keys = ("time_s", "ego_s_m", "ego_t_m", "npc_s_m", "npc_t_m", "gap_m")
    return [{key: row[key] for key in keys} for row in records
            if row["tick"] in noteworthy_ticks or row["tick"] % 5 == 1 or row is records[-1]]


def run_editor(config, package):
    source = package / "resources/xosc/cut-in.xosc"
    library = package / "bin/libesminiLib.so"
    with TemporaryDirectory(prefix="roadworld-cutin-") as output:
        scenario = Path(output) / "cutin.xosc"
        derivative(source, scenario, config)
        return {
            "config": config, "road": "e6mini.xodr",
            "approach": run(library, scenario, early_brake=False, config=config),
            "early_brake": run(library, scenario, early_brake=True, config=config),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--esmini", type=Path, default=PACKAGE, help="extracted official v3.12.1 Linux demo package")
    parser.add_argument("--output", type=Path, default=ROOT / ".artifacts/esmini-cutin")
    parser.add_argument("--editor", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.editor:
        print(json.dumps(run_editor(cutin_document(json.load(sys.stdin)), args.esmini), allow_nan=False))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    library = args.esmini / "bin/libesminiLib.so"
    source = args.esmini / "resources/xosc/cut-in.xosc"
    road = args.esmini / "resources/xodr/e6mini.xodr"
    scenario = args.output / "host-distance-cutin.xosc"
    derivative(source, scenario)
    with EsminiRuntime(library, source) as runtime:
        while runtime.time < DURATION_S and not runtime.finished:
            runtime.step(FIXED_DT)
        upstream = [time for name, time in runtime.conditions if name == TRIGGER]

    baseline = run(library, scenario, early_brake=False, trace_path=args.output / "approach.csv")
    braking = run(library, scenario, early_brake=True, trace_path=args.output / "early-brake.csv")
    repeat = run(library, scenario, early_brake=False, trace_path=args.output / "approach-repeat.csv")
    before_brake = round(BRAKE_TIME_S / FIXED_DT)
    with (args.output / "approach.csv").open() as a, (args.output / "early-brake.csv").open() as b:
        same_prefix = all(next(a) == next(b) for _ in range(before_brake + 1))  # + CSV header
    report = {
        "esmini_release": ESMINI_RELEASE, "library_sha256": file_sha256(library),
        "upstream_xosc_sha256": file_sha256(source), "opendrive_sha256": file_sha256(road),
        "derivative_xosc_sha256": file_sha256(scenario),
        "scope": "headless PhysX ego and an esmini kinematic NPC on the official e6mini road",
        "dt_s": FIXED_DT, "duration_s": DURATION_S, "threshold_m": THRESHOLD_M,
        "early_braking_start_s": BRAKE_TIME_S, "official_unmodified_time_headway_triggers_s": upstream,
        "approach": baseline, "early_brake": braking, "repeat_matches": baseline == repeat,
        "runs_match_until_braking": same_prefix,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    assert len(upstream) == 1 and len(baseline["triggers_s"]) == 1 and not braking["triggers_s"], report
    assert baseline["initial_npc_lane"] != baseline["target_lane"] == baseline["final_npc_lane"], baseline
    assert abs(baseline["final_lane_offset_m"]) < .05, baseline
    assert braking["final_npc_lane"] == braking["initial_npc_lane"], braking
    trigger = baseline["trigger_sample"]
    # Ego feed and NPC movement are sampled within one host tick.
    assert 0 < THRESHOLD_M - trigger["gap_m"] <= (
        abs(trigger["ego_host_speed_mps"] - trigger["npc_speed_mps"]) * FIXED_DT + 1e-3
    ), trigger
    assert same_prefix and braking["speed_at_4s_mps"] < baseline["speed_at_4s_mps"], report
    assert braking["min_gap_m"] > THRESHOLD_M, braking
    assert [state[3] for state in baseline["cut_in_action_states"]] == [2, 3], baseline
    assert baseline == repeat, "baseline repeat changed"
    for result in (baseline, braking):
        assert result["max_ego_position_error_m"] < 1e-7 and result["max_ego_speed_error_mps"] < 1e-7, result
        assert result["max_ego_yaw_error_rad"] < 1e-7, result
        assert result["max_clock_error_s"] < 1e-8 and result["max_npc_position_error_m"] < 1e-4, result
        assert not result["collision"], result
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
