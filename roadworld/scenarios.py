"""Actor requirements for the built-in driving scenarios."""

from dataclasses import dataclass


SCENARIOS = ("straight", "branch", "collision", "solo")
FRONT_VEHICLE_ID = 1
FRONT_HALF_EXTENTS = (2.15, 0.88, 0.67)


@dataclass(frozen=True)
class ScenarioActor:
    id: int
    position: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    yaw: float
    speed_mps: float
    model: str = "saloon"


def scenario_actors(name, front_spawn, yaw):
    if name == "solo":
        return ()
    if front_spawn is None:
        raise ValueError(f"{name} requires a front vehicle spawn within the reconstructed road")
    return (ScenarioActor(FRONT_VEHICLE_ID, front_spawn, FRONT_HALF_EXTENTS,
                          yaw, 0.0 if name == "collision" else 2.0),)
