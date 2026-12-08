"""Project Chrono HMMWV adapter. Its SDK runs in an isolated Python process."""

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
from select import select
from subprocess import PIPE, Popen, TimeoutExpired
import sys
from tempfile import TemporaryDirectory
from time import monotonic


class ChronoSimulator:
    supports_reverse = False

    def __init__(self, vertices, triangles, spawn, yaw, *, actors, python, sdk_prefix=None, data_dir=None, friction=0.7):
        import numpy as np

        self.temp = TemporaryDirectory(prefix="roadworld-chrono-")
        self.process = None
        self.targets = {}
        self.read_buffer = bytearray()
        try:
            mesh = Path(self.temp.name) / "contact.obj"
            with mesh.open("w") as obj:
                np.savetxt(obj, vertices, fmt="v %.9g %.9g %.9g")
                np.savetxt(obj, triangles + 1, fmt="f %d %d %d")
            env = os.environ.copy()
            for name in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME"):
                env.pop(name, None)
            python = Path(python).expanduser().resolve()
            if sdk_prefix:
                sdk = Path(sdk_prefix).expanduser().resolve()
                env["PYTHONPATH"] = str(sdk / "lib/python3.12/site-packages")
                env["LD_LIBRARY_PATH"] = os.pathsep.join(map(str, (sdk / "lib", python.parent.parent / "lib")))
            self.process = Popen([str(python), "-u", __file__],
                                 stdin=PIPE, stdout=PIPE, env=env)
            self.current = self._request({"mesh": str(mesh), "spawn": spawn, "yaw": yaw,
                                          "actors": [asdict(actor) for actor in actors],
                                          "data_dir": data_dir, "friction": friction}, timeout=60)
        except BaseException:
            self.close()
            raise

    def _request(self, payload, *, timeout=10):
        from .protocol import WorldState

        process = self.process
        deadline = monotonic() + timeout
        process.stdin.write((json.dumps(payload, allow_nan=False) + "\n").encode())
        process.stdin.flush()
        while monotonic() < deadline:
            while (end := self.read_buffer.find(b"\n")) != -1:
                line = bytes(self.read_buffer[:end])
                del self.read_buffer[:end + 1]
                if line.startswith(b"ROADWORLD "):
                    message = json.loads(line.removeprefix(b"ROADWORLD "))
                    if "error" in message:
                        raise RuntimeError(f"Chrono: {message['error']}")
                    return WorldState(message["vehicle"], {int(key): value for key, value in message["actors"].items()})
            ready, _, _ = select([process.stdout], [], [], max(0, deadline - monotonic()))
            if not ready:
                break
            output = os.read(process.stdout.fileno(), 65536)
            if not output:
                raise RuntimeError("Chrono worker exited without a state")
            self.read_buffer.extend(output)
        raise TimeoutError("Chrono worker did not return a state")

    def state(self):
        return self.current

    def step(self, control, dt_s):
        self.current = self._request({"control": control.as_dict(), "dt_s": dt_s, "targets": self.targets})
        self.targets = {}
        return self.current

    def set_actor_target(self, actor_id, position, yaw):
        self.targets[actor_id] = (position, yaw)

    def close(self):
        if self.process:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=2)
            except TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process.stdout.close()
        self.temp.cleanup()


def _worker(options):
    import pychrono as chrono
    import pychrono.vehicle as veh

    def xyz(vector):
        return [vector.x, vector.y, vector.z]

    def pose(position, rotation):
        return {"position": xyz(position), "orientation": [rotation.e1, rotation.e2, rotation.e3, rotation.e0]}

    vec = chrono.ChVector3d
    def z_rotation(yaw):
        return chrono.ChQuaterniond(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))

    if options["data_dir"]:
        veh.SetVehicleDataPath(str(Path(options["data_dir"]).resolve()) + "/")
    model = veh.HMMWV_Full()
    model.SetContactMethod(chrono.ChContactMethod_NSC)
    model.SetChassisCollisionType(veh.CollisionType_NONE)
    model.SetInitPosition(chrono.ChCoordsysd(vec(*options["spawn"]), z_rotation(options["yaw"])))
    model.SetEngineType(veh.EngineModelType_SIMPLE)
    model.SetTransmissionType(veh.TransmissionModelType_AUTOMATIC_SIMPLE_MAP)
    model.SetDriveType(veh.DrivelineTypeWV_AWD)
    model.SetTireType(veh.TireModelType_RIGID)
    model.SetTireStepSize(0.001)
    model.Initialize()
    system = model.GetSystem()
    system.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
    vehicle = model.GetVehicle()
    chassis = model.GetChassisBody()
    chassis.SetName("roadworld-ego")
    steering_limit = vehicle.GetMaxSteeringAngle()

    surface_material = chrono.ChContactMaterialNSC()
    surface_material.SetFriction(options["friction"])
    # Use the reference scene's box so the comparison does not inherit the donor HMMWV hull.
    chassis_box = chrono.ChCollisionShapeBox(surface_material, 4.5, 1.72, 0.92)
    chassis.AddCollisionShape(chassis_box, chrono.ChFramed(vec(0, 0, 0.24), chrono.QUNIT))
    wheel_indices = [(axle, side) for axle in range(2) for side in (veh.LEFT, veh.RIGHT)]
    ego_wheel_family = 11
    for axle, side in wheel_indices:
        wheel_body = vehicle.GetWheel(axle, side).GetSpindle()
        # Isolate the wheels from the scene's chassis collision proxy.
        wheel_body.GetCollisionModel().SetFamily(ego_wheel_family)
    chassis.GetCollisionModel().DisallowCollisionsWith(ego_wheel_family)
    chassis.EnableCollision(True)
    terrain = veh.RigidTerrain(system)
    patch = terrain.AddPatch(surface_material, chrono.CSYSNORM, options["mesh"])
    terrain.Initialize()
    patch.GetGroundBody().SetName("roadworld-terrain")

    actors = {}
    actor_names = {}
    for actor in options["actors"]:
        body = chrono.ChBodyEasyBox(*(2 * x for x in actor["half_extents"]), 1000, False, True, surface_material)
        name = f"roadworld-actor-{actor['id']}"
        body.SetName(name)
        body.SetFixed(True)
        body.SetPos(vec(*actor["position"]))
        body.SetRot(z_rotation(actor["yaw"]))
        system.AddBody(body)
        actors[actor["id"]] = body
        actor_names[name] = actor["id"]

    contacts = []

    class ContactReport(chrono.ReportContactCallback):
        error = None

        def OnReportContact(self, *args):
            try:
                self.record(*args)
            except Exception as error:
                self.error = error
                return False
            return True

        def record(self, p_a, p_b, plane, distance, radius, forces, torques, a, b, constraint_offset=None):
            body_a, body_b = chrono.CastContactableToChBody(a), chrono.CastContactableToChBody(b)
            name_a = body_a.GetName() if body_a else ""
            name_b = body_b.GetName() if body_b else ""
            if "roadworld-ego" not in (name_a, name_b):
                return
            ego_a = name_a == "roadworld-ego"
            other = name_b if ego_a else name_a
            actor_id = actor_names.get(other)
            if actor_id is None and other not in road_bodies:
                return
            impulse = plane * forces * integration_step
            normal = plane * vec(1, 0, 0)
            sign = -1 if ego_a else 1
            contacts.append({
                "other": "road" if actor_id is None else "obstacle", "actor_id": actor_id,
                "position": xyz(p_a if ego_a else p_b), "normal": [sign * x for x in xyz(normal)],
                "impulse": [sign * x for x in xyz(impulse)], "separation": distance,
            })

    road_bodies = {patch.GetGroundBody().GetName()}
    report = ContactReport()
    inputs = veh.DriverInputs()
    integration_step = 0.001

    def state():
        wheels = []
        rotation = chassis.GetFrameRefToAbs().GetRot()
        steering_angles = []
        for axle, side in wheel_indices:
            wheel_rotation = vehicle.GetSpindleRot(axle, side)
            wheel = pose(vehicle.GetSpindlePos(axle, side), wheel_rotation)
            if axle == 0:
                lateral = rotation.RotateBack(wheel_rotation.Rotate(vec(0, 1, 0)))
                sign = 1 if lateral.y >= 0 else -1
                steering_angles.append(math.atan2(-sign * lateral.x, sign * lateral.y))
            force = vehicle.GetTire(axle, side).ReportTireForce(terrain).force
            wheels.append({**wheel, "contact": force.z > 1., "load": max(0., force.z)})
        velocity = chassis.GetPosDt()
        longitudinal = velocity.Dot(rotation.Rotate(vec(1, 0, 0)))
        bus = {
            "speed_mps": velocity.Length(), "longitudinal_speed_mps": longitudinal,
            "yaw_rate_rad_s": chassis.GetAngVelParent().z, "front_steer_rad": sum(steering_angles) / 2,
            "gear": "forward", "throttle": inputs.m_throttle, "brake": inputs.m_braking,
            "wheel_contact": [wheel["contact"] for wheel in wheels],
        }
        return {
            "vehicle": {**pose(chassis.GetFrameRefToAbs().GetPos(), rotation), "bus": bus,
                        "wheels": wheels, "chassis_contacts": contacts},
            "actors": {key: pose(body.GetPos(), body.GetRot()) for key, body in actors.items()},
        }

    yield state()
    for line in sys.stdin:
        command = json.loads(line)
        for key, (position, yaw) in command["targets"].items():
            actors[int(key)].SetPos(vec(*position))
            actors[int(key)].SetRot(z_rotation(yaw))
        control = command["control"]
        inputs.m_steering = min(1., max(-1., control["steering_rad"] / steering_limit))
        inputs.m_throttle, inputs.m_braking = control["throttle"], control["brake"]
        contacts.clear()
        count = round(command["dt_s"] / 0.001)
        integration_step = command["dt_s"] / count
        for _ in range(count):
            time_s = system.GetChTime()
            terrain.Synchronize(time_s)
            model.Synchronize(time_s, inputs, terrain)
            terrain.Advance(integration_step)
            model.Advance(integration_step)
            system.GetContactContainer().ReportAllContacts(report)
            if report.error is not None:
                raise report.error
        yield state()


if __name__ == "__main__":
    try:
        for snapshot in _worker(json.loads(sys.stdin.readline())):
            print("ROADWORLD " + json.dumps(snapshot, allow_nan=False), flush=True)
    except Exception as error:
        print("ROADWORLD " + json.dumps({"error": str(error)}), flush=True)
        raise
