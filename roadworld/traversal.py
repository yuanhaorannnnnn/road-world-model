"""Sample and replay the state-feedback drive with one numerical contract.

Digests refer to the values in the physics trace, not the float32 track
used for viewing. At boundary k, the observed samples up to and including
k are committed, together with the decisions strictly before k. The next
decision is deliberately left open for a controller or human driver.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import struct

import numpy as np

from .engines import REFERENCE_CHASSIS_CLEARANCE_M
from .runtime import ACTUATOR_DELAY_MS, CONTROL_MS, PHYSICS_MS


SAMPLE_COLUMNS = (
    "time_ms", "x", "y", "z", "qx", "qy", "qz", "qw", "speed_mps", "forward_mps",
    "yaw_rate_rad_s", "steer_rad", "throttle", "brake", "steer_command_rad",
    "wheel_hit_bits", "wheel_contact_bits", "chassis_contacts",
)
DECISION_COLUMNS = (
    "time_ms", "station_m", "left_m", "yaw_ref_rad", "target_mps",
    "steer_rad", "throttle", "brake",
)
TIMING = dict(physics=PHYSICS_MS, control=CONTROL_MS, actuation=ACTUATOR_DELAY_MS)
CHECKPOINTS = "roadworld.control-boundaries.v1"
SAMPLE = struct.Struct("<30d")
DECISION = struct.Struct("<8d")


def initialise(engines, start, end):
    route = engines.route
    if route is None or not route.s[0] <= start < end <= route.end:
        raise ValueError("Start must be on the route before the end")
    x,y,yaw=route.at(start)
    height=engines.height_at(x,y)
    if height is None or not np.isfinite(height):
        raise ValueError("No support under initial pose")
    pose=((x,y,height+REFERENCE_CHASSIS_CLEARANCE_M),yaw)
    factory=engines.physics_factory
    return replace(engines, controller="external", controller_factory=None, spawn=pose[0], yaw=yaw,
                   physics_factory=lambda actors: factory(actors, ego_pose=pose))


def sample(session):
    v,control=session.vehicle,session.applied
    bus=v["bus"]
    hits=sum((1<<j) for j,w in enumerate(v["wheels"]) if w.get("query_hit"))
    contacts=sum((1<<j) for j,w in enumerate(v["wheels"]) if w.get("contact"))
    return (
        session.elapsed_ms,*v["position"],*v["orientation"],bus["speed_mps"],
        bus["longitudinal_speed_mps"],bus["yaw_rate_rad_s"],bus["front_steer_rad"],
        control.throttle,control.brake,control.steering_rad,hits,contacts,len(v["chassis_contacts"]),
    ),[w["position"]for w in v["wheels"]]


def decision(elapsed_ms, progress, command):
    return (elapsed_ms,progress.metres,progress.lateral_m,progress.reference_yaw_rad,
            progress.target_mps,command["steering_rad"],command["throttle"],command["brake"])


def trace_digest():
    return sha256(CHECKPOINTS.encode("ascii")+b"\0")


def sample_digest(digest, state, wheels):
    digest.update(SAMPLE.pack(*state,*(v for p in wheels for v in p)))


def checkpoints(physics,decisions,wheels):
    """Build a fixed 32-byte fingerprint at every eligible boundary."""
    n=len(physics)
    if (len(decisions)<2 or physics.shape!=(n,len(SAMPLE_COLUMNS)) or wheels.shape!=(n,4,3)
            or decisions.shape!=(len(decisions),len(DECISION_COLUMNS))
            or not all(np.isfinite(a).all() for a in (physics,decisions,wheels))
            or CONTROL_MS%PHYSICS_MS or (len(decisions)-1)*CONTROL_MS!=(n-1)*PHYSICS_MS
            or not np.array_equal(physics[:,0],np.arange(n)*PHYSICS_MS)
            or not np.array_equal(decisions[:,0],np.arange(len(decisions))*CONTROL_MS)):
        raise ValueError("Expected complete aligned physics and decision samples")
    samples=np.ascontiguousarray(np.column_stack((physics,wheels.reshape(n,-1))),dtype="<f8")
    actions=np.ascontiguousarray(decisions,dtype="<f8")
    stream=memoryview(samples).cast("B")
    h=trace_digest()
    rows=[]
    start=0
    for k,action in enumerate(actions):
        stop=(k*(CONTROL_MS//PHYSICS_MS)+1)*SAMPLE.size
        h.update(stream[start:stop])
        rows.append(h.digest())
        h.update(action)
        start=stop
    return b"".join(rows)
