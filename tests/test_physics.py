import math

import numpy as np
from numpy.testing import assert_allclose

from roadworld.physics import FIXED_DT, PhysXVehicle


FACES = [[0, 1, 2], [0, 2, 3]]
FLAT = np.array([[-10, -8, 0], [40, -8, 0], [40, 8, 0], [-10, 8, 0]], dtype=float)


def test_fixed_step_branch_acceleration_and_braking():
    with PhysXVehicle(FLAT, FACES) as car:
        traces = []
        for steer in (0.0, 0.0, -0.30):
            trace = [car.reset()]
            for step in range(300):
                trace.append(car.step(
                    throttle=0.40 if step >= 100 else 0,
                    brake=0.65 if step < 100 else 0,
                    steer=steer if step >= 160 else 0,
                ))
            traces.append(trace)
        straight, replay, turn = traces
        assert straight == replay
        assert straight[:161] == turn[:161]
        assert turn[-1]["time"] == 300 * FIXED_DT
        assert turn[-1]["contact_sample_time"] == 299 * FIXED_DT
        assert turn[-1]["position"][1] < straight[-1]["position"][1] - 0.35
        assert turn[-1]["yaw"] < -0.13
        assert turn[-1]["bus"]["front_steer_rad"] < 0
        assert straight[-1]["speed"] > 3
        assert all(wheel["contact"] and wheel["load"] > 0 for wheel in straight[-1]["wheels"])
        for _ in range(150):
            stopped = car.step(brake=1)
        assert stopped["speed"] < 0.1


def test_cross_slope_drives_wheel_normals_and_body_roll():
    grade = 0.075
    sloped_road = FLAT.copy()
    sloped_road[:, 2] = grade * FLAT[:, 1]
    with PhysXVehicle(sloped_road, FACES) as car:
        for _ in range(120):
            state = car.step(brake=0.65)
    normal = np.array([0, -grade, 1]) / math.hypot(grade, 1)
    assert all(wheel["contact"] for wheel in state["wheels"])
    assert_allclose([wheel["contact_normal"] for wheel in state["wheels"]], [normal] * 4, atol=1e-5)
    assert state["orientation"][0] > 0.025


def test_sweep_reaches_curb_top_before_centerline_raycast():
    # The 0.11 m step contains separate road, vertical face and sidewalk quads.
    vertices, triangles = [], []
    for y1, z1, y2, z2 in [(-8, 0.11, -1.3, 0.11), (-1.3, 0.11, -1.3, 0), (-1.3, 0, 8, 0)]:
        triangles.extend([[index + len(vertices) for index in face] for face in FACES])
        vertices.extend([[-10, y1, z1], [40, y1, z1], [40, y2, z2], [-10, y2, z2]])
    first_front_right = {}
    for query in ("sweep", "raycast"):
        with PhysXVehicle(vertices, triangles, query=query) as car:
            for step in range(450):
                state = car.step(
                    throttle=0.30 if step >= 100 else 0,
                    brake=0.65 if step < 100 else 0,
                    steer=-0.18 if step >= 100 else 0,
                )
                left, right = state["wheels"][:2]
                point = right["contact_position"]
                if point and point[2] > 0.105 and right["contact"]:
                    assert abs(left["contact_position"][2]) < 1e-3
                    assert state["speed"] < 4
                    first_front_right[query] = step
                    break
    assert first_front_right["raycast"] - first_front_right["sweep"] >= 12


def test_controlled_obstacle_owns_collider_and_changes_chassis_response():
    obstacles = (((8, 0, 0.65), (1, 1, 0.65)),)
    with PhysXVehicle(FLAT, FACES, obstacles=obstacles) as car:
        for step in range(420):
            impact = car.step(throttle=0.38 if step >= 80 else 0, brake=0.6 if step < 80 else 0)
            contacts = [pt for pt in impact["chassis_contacts"] if pt["impulse"][0] < -100]
            if contacts:
                break
        assert contacts and contacts[0]["other"] == "obstacle" and contacts[0]["obstacle_index"] == 0
        assert contacts[0]["normal"][0] < -0.95
        assert impact["position"][0] < 5
        assert impact["speed"] < 1

        car.reset()
        for step in range(420):
            car.set_obstacle_target(0, (8, min(step * 0.025, 3), 0.65), yaw=0.04)
            pass_through = car.step(throttle=0.38 if step >= 80 else 0, brake=0.6 if step < 80 else 0)
            assert not pass_through["chassis_contacts"]
        assert_allclose(pass_through["obstacles"][0]["position"], [8, 3, 0.65], atol=1e-6)
        assert pass_through["position"][0] > 9
        assert pass_through["speed"] > 5
        assert not any(wheel["query_hit"] for wheel in car.reset(spawn=(10, 20, 0.54))["wheels"])


def test_obstacle_yaw_matches_initial_spec_before_step_and_after_reset():
    oriented = ((8, 0, 0.65), (1, 0.5, 0.65), 0.61)
    legacy = ((12, 3, 0.65), (1, 0.5, 0.65))
    with PhysXVehicle(FLAT, FACES, obstacles=(oriented, legacy)) as car:
        initial = car.state()
        assert initial["tick"] == 0
        assert_allclose([actor["yaw"] for actor in initial["obstacles"]], [0.61, 0], atol=1e-6)
        car.set_obstacle_target(0, (8, 1, 0.65), yaw=-0.40)
        assert_allclose(car.step()["obstacles"][0]["yaw"], -0.40, atol=1e-6)
        reset = car.reset(yaw=0.32)
        assert reset["tick"] == 0
        assert_allclose([actor["yaw"] for actor in reset["obstacles"]], [0.61, 0], atol=1e-6)


def test_chassis_collides_with_a_vertical_face_of_the_same_road_mesh():
    wall = [[5, -3, 0], [5, -3, 2], [5, 3, 2], [5, 3, 0]]
    vertices = np.vstack([FLAT, wall])
    triangles = FACES + [[4, 5, 6], [4, 6, 7]]
    with PhysXVehicle(vertices, triangles) as car:
        for step in range(350):
            state = car.step(throttle=0.35 if step >= 70 else 0, brake=0.6 if step < 70 else 0)
            impulse = [pt for pt in state["chassis_contacts"] if pt["impulse"][0] < -100]
            if impulse:
                break
        assert impulse and impulse[0]["other"] == "road" and impulse[0]["obstacle_index"] is None
        assert state["position"][0] < 3


def test_reverse_uses_vehicle_transmission_and_brakes_before_switching_direction():
    with PhysXVehicle(FLAT, FACES) as vehicle:
        for _ in range(120):
            vehicle.step(brake=.7)
        initial_x = vehicle.state()["position"][0]
        for _ in range(120):
            state = vehicle.step(throttle=.35, gear="reverse")
        assert state["bus"]["gear"] == "reverse"
        assert state["bus"]["longitudinal_speed_mps"] < -.5
        assert state["position"][0] < initial_x - .5
        blocked = vehicle.step(throttle=.35)
        assert blocked["bus"]["gear"] == "reverse" and blocked["bus"]["brake"] == 1
        for _ in range(150):
            state = vehicle.step(throttle=.35)
        assert state["bus"]["gear"] == "forward"
        assert state["bus"]["longitudinal_speed_mps"] > .5
