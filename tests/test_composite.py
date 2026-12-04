import unittest

import numpy as np

from roadworld.composite import VehicleInstance, render_vehicles, vehicle_triangles


def _camera():
    pose = np.eye(4)
    pose[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    pose[2, 3] = .67
    return pose


def _vehicle(x, actor_id):
    pose = np.eye(4)
    pose[:3, 3] = [x, 0, .67]
    return VehicleInstance(pose, (2.15, .88, .67), actor_id)


class CompositeTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((90, 160, 3), [46, 48, 49], dtype=np.uint8)
        self.depth = np.full((90, 160), np.nan, dtype=np.float32)
        self.k = np.array([[134, 0, 79.5], [0, 134, 44.5], [0, 0, 1]])

    def test_vehicle_hits_and_scene_occlusion(self):
        vehicle = _vehicle(7, 81)
        unobscured, actor_z, actor_ids = render_vehicles(self.rgb, self.depth, _camera(), self.k, [vehicle])
        hits = actor_ids == 81
        self.assertGreater(hits.sum(), 700)
        self.assertTrue(np.all(actor_z[hits] > 4.8))
        self.assertTrue(np.all(actor_z[hits] < 9.2))
        self.assertGreater(np.unique(unobscured[hits], axis=0).shape[0], 10)
        self.assertTrue(np.array_equal(unobscured[~hits], self.rgb[~hits]))
        self.assertTrue(np.isnan(actor_z[~hits]).all())

        # A measured depth discontinuity masks only the half of the vehicle
        # behind it. The source RGB and scene-depth arrays remain untouched.
        self.depth[:, :80] = 4
        self.depth[:, 80:] = 20
        output, output_z, visible = render_vehicles(self.rgb, self.depth, _camera(), self.k, [vehicle])
        self.assertFalse(visible[:, :80].any())
        self.assertTrue(np.array_equal(visible[:, 80:], actor_ids[:, 80:]))
        self.assertTrue(np.array_equal(output[:, :80], self.rgb[:, :80]))
        self.assertTrue(np.all(output_z[:, :80] == 4))
        self.assertTrue(np.all(self.depth[:, 80:] == 20))

    def test_actor_hits_follow_the_nearest_vehicle_in_any_input_order(self):
        near = _vehicle(8, 1)
        far = _vehicle(12, 2)
        _, _, near_id = render_vehicles(self.rgb, self.depth, _camera(), self.k, [near])
        _, _, far_id = render_vehicles(self.rgb, self.depth, _camera(), self.k, [far])
        overlap = (near_id == 1) & (far_id == 2)
        self.assertGreater(overlap.sum(), 200)
        for order in ([near, far], [far, near]):
            _, final_depth, hits = render_vehicles(self.rgb, self.depth, _camera(), self.k, order)
            self.assertTrue(np.all(hits[overlap] == 1))
            self.assertTrue(np.isfinite(final_depth[overlap]).all())

    def test_tire_shadow_changes_measured_road_without_changing_depth(self):
        y = np.arange(self.depth.shape[0], dtype=float) + .5 - self.k[1, 2]
        road_z = .67 * self.k[1, 1] / y[y > 0]
        self.depth[y > 0] = road_z[:, None]
        image, depth, ids = render_vehicles(self.rgb, self.depth, _camera(), self.k, [_vehicle(7, 1)])
        shadow = (ids == 0) & (image[:, :, 0] < self.rgb[:, :, 0])
        self.assertGreater(shadow.sum(), 50)
        self.assertTrue(np.all(depth[shadow] == self.depth[shadow]))
        self.assertTrue(np.isfinite(self.depth[shadow]).all())

    def test_wheel_geometry_uses_all_native_world_poses(self):
        vehicle = _vehicle(10, 1)
        vehicle.wheel_radius = .32
        vehicle.wheel_poses = np.broadcast_to(np.eye(4), (4, 4, 4)).copy()
        vehicle.wheel_poses[:, :3, 3] = [[11, 1, .32], [11, -1, .38], [9, 1, .46], [9, -1, .51]]
        world, rgb = vehicle_triangles(vehicle)
        self.assertEqual(rgb.shape, (len(world), 3))
        vertices = world.reshape(-1, 3)
        for x, y, z in vehicle.wheel_poses[:, :3, 3]:
            tire = vertices[(np.abs(vertices[:, 0] - x) < .34) & (np.abs(vertices[:, 1] - y) < .145)]
            self.assertGreater(len(tire), 40)
            self.assertAlmostEqual(float(tire[:, 2].min()), z - .32, places=5)

    def test_near_plane_triangle_clipping_leaves_finite_hit_depth(self):
        vehicle = _vehicle(1.95, 4)
        vehicle.pose[1, 3] = 1.10
        _, z, mask = render_vehicles(self.rgb, self.depth, _camera(), self.k, [vehicle])
        self.assertTrue((mask == 4).any())
        self.assertTrue(np.isfinite(z[mask == 4]).all())
        self.assertGreaterEqual(z[mask == 4].min(), .07999)


if __name__ == "__main__":
    unittest.main()
