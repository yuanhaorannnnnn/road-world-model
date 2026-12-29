"""Translate between the native Vehicle2 adapter and platform v1."""

from .physics import PhysXVehicle
from .protocol import STEERING_LIMIT_RAD, VehicleControl, WorldState


class PhysXSimulator:
    def __init__(self, vertices, triangles, spawn, yaw, *, actors, fixtures=(), **options):
        actors = tuple(actors)
        self.static = {q.id: q.kind for q in fixtures}
        if len(self.static) != len(fixtures) or any(a.id in self.static for a in actors):
            raise ValueError("duplicate static fixture or traffic ID")
        actors += tuple(fixtures)
        self.actor_ids = tuple(actor.id for actor in actors)
        obstacles = tuple((actor.position, actor.half_extents, actor.yaw) for actor in actors)
        models = tuple(getattr(actor, "model", "saloon") for actor in actors)
        self.vehicle = PhysXVehicle(vertices, triangles, spawn, yaw, obstacles=obstacles,
                                    obstacle_models=models, **options)

    @property
    def supports_reverse(self):
        return self.vehicle.supports_reverse

    def state(self) -> WorldState:
        return self._world_state(self.vehicle.state())

    def step(self, control: VehicleControl, dt_s: float) -> WorldState:
        state = self.vehicle.step(throttle=control.throttle, brake=control.brake,
                                  steer=control.steering_rad / STEERING_LIMIT_RAD, dt=dt_s,
                                  gear=control.gear)
        return self._world_state(state)

    def set_state(self, position, orientation, linear_velocity, angular_velocity=(0.0, 0.0, 0.0),
                  wheel_omega=(0.0, 0.0, 0.0, 0.0), steer=0.0, tick=0) -> WorldState:
        state = self.vehicle.set_state(position, orientation, linear_velocity, angular_velocity,
                                       wheel_omega, steer=steer, tick=tick)
        return self._world_state(state)

    def set_actor_target(self, actor_id, position, yaw):
        if actor_id in self.static:
            raise ValueError("cannot move a fixed fixture")
        self.vehicle.set_obstacle_target(self.actor_ids.index(actor_id), position, yaw)

    def close(self):
        self.vehicle.close()

    def _world_state(self, native):
        vehicle = {key: value for key, value in native.items() if key != "obstacles"}
        vehicle["chassis_contacts"] = [
            {**contact, "actor_id": self.actor_ids[contact["obstacle_index"]]
             if contact["obstacle_index"] is not None else None}
            for contact in native["chassis_contacts"]
        ]
        for contact in vehicle["chassis_contacts"]:
            key = contact["actor_id"]
            if key in self.static:
                contact.update(other="fixture", actor_id=None, fixture_id=key, fixture_kind=self.static[key])
        moving = {k: v for k, v in zip(self.actor_ids, native["obstacles"], strict=True) if k not in self.static}
        return WorldState(vehicle=vehicle, actors=moving)
