import json

import numpy as np
from numpy.testing import assert_allclose

from roadworld.lidar import LidarActor, LidarConfig, LidarRenderer, VisibleGeometry


def pose(x=0.0, y=0.0, z=0.0):
    result = np.eye(4)
    result[:3, 3] = [x, y, z]
    return result


def three_forward_beams():
    return LidarConfig([0.0, 0.25, 0.75], [0, 0, 0], [0.0] * 3, [0.0] * 3,
                       T_body_sensor=pose(z=1.0), max_range_m=20.0)


def wall(x):
    return np.array([[x, -6, 0], [x, 6, 0], [x, 0, 6]])


def test_beam_times_pose_and_nearest_actor():
    scene = VisibleGeometry([[10, 0, 1]], [[-1, 0, 0]], 1.0)
    renderer = LidarRenderer(scene, three_forward_beams())
    fixed = renderer.render(1.0, 2.0, lambda _: pose())
    moving = renderer.render(1.0, 2.0, lambda time: pose(x=2 * (time - 1)))
    assert_allclose(fixed.ranges_m, [10.0, 10.0, 10.0])
    assert_allclose(moving.beam_times_s, [1.0, 1.25, 1.75])
    assert_allclose(moving.ranges_m, [10.0, 9.5, 8.5])
    assert_allclose(moving.origins_world_m, [[0, 0, 1], [0.5, 0, 1], [1.5, 0, 1]])
    assert_allclose(moving.points_world_m, [[10, 0, 1]] * 3)

    actor = LidarActor("lead", wall(0), [[0, 1, 2]], lambda time: pose(x=2 + 12 * (time - 1)))
    scan = renderer.render(1.0, 2.0, lambda time: pose(x=2 * (time - 1)), [actor])
    assert_allclose(scan.ranges_m, [2.0, 4.5, 8.5])
    assert scan.hit_actor_ids.tolist() == ["lead", "lead", None]
    payload = scan.as_dict()
    assert payload["intensities"] == [None] * 3
    assert payload["intensity_valid"] == [False] * 3
    assert payload["intensity_model"] == "unavailable"
    json.dumps(payload, allow_nan=False)


def test_invalid_range_and_surface_intensity_are_distinct():
    config = LidarConfig([0.0, 0.25, 0.75], [0, 0, 0], [0.0, np.pi / 2, np.pi], [0.0] * 3,
                         T_body_sensor=pose(z=1.0), max_range_m=15.0)
    scene = VisibleGeometry(vertices=wall(8), faces=[[0, 1, 2]], triangle_intensity=0.8,
                            bounds=[[-30, -30], [30, 30]],
                            unknown_boxes=[[[-6, -2, 0], [-3, 2, 2]]],
                            coverage_complete=True)
    renderer = LidarRenderer(scene, config)
    scan = renderer.render(0, 0.1, lambda _: pose())
    assert scan.status.tolist() == ["hit", "no_return", "unknown_coverage"]
    assert scan.as_dict()["intensities"] == [0.8, None, None]
    assert scan.as_dict()["intensity_model"] == "surface_attribute_only"
    assert scan.as_dict()["ranges_m"] == [8.0, None, None]
    assert renderer.render(0, 0.1, lambda _: pose(z=0, y=40)).status.tolist() == [
        "outside_valid_domain",
    ] * 3


def test_unknown_box_blocks_background_and_blind_zone_does_not_see_through():
    surfels = [[0.2, 0, 1], [10, 0, 1]]
    normals = [[1, 0, 0]] * 2
    config = LidarConfig([0.0], [0], [0.0], [0.0], T_body_sensor=pose(z=1.0),
                         min_range_m=0.5)
    scene = VisibleGeometry(surfels, normals, 1.0)
    assert LidarRenderer(scene, config).render(0, 0.1, lambda _: pose()).status.tolist() == [
        "below_min_range",
    ]
    scene = VisibleGeometry(surfels[1:], normals[1:], 1.0,
                            unknown_boxes=[[[2, -1, 0], [4, 1, 2]]])
    scan = LidarRenderer(scene, config).render(0, 0.1, lambda _: pose())
    assert scan.status.tolist() == ["unknown_coverage"]
    assert scan.as_dict()["points_world_m"] == [None]


def test_npz_pose_rotation_and_surfels_ray_extent(tmp_path):
    path = tmp_path / "visible_surface.npz"
    # >12 primitives forces internal tree traversal. An off-axis disc overlaps
    # the ray even though its centre is outside the emitter's sight line.
    points = np.array([[value, 8, 0] for value in range(-30, 30)] + [[0.4, 6, 0], [0, 9, 0]])
    normals = np.repeat([[0, -1, 0]], len(points), axis=0)
    np.savez(path, points=points, normals=normals, radius_m=0.5,
             lidar_valid_bounds=np.array([[-40, -40], [40, 40]]))
    lidar = LidarRenderer(VisibleGeometry.from_npz(path),
                          LidarConfig([0.0], [0], [0.0], [0.0], T_body_sensor=pose()))
    rotation = pose()
    rotation[:2, :2] = [[0, -1], [1, 0]]
    scan = lidar.render(0, 0.1, lambda _: rotation)
    assert_allclose(scan.ranges_m, [6.0])
    assert_allclose(scan.points_world_m, [[0.0, 6.0, 0.0]])


def test_spatially_ordered_bvh_keeps_full_ray_geometry_and_unknowns(tmp_path):
    rng = np.random.default_rng(730)
    # Slices straddling 12 discs exercise one leaf, partially filled levels,
    # and the boundary between two reduction blocks.
    for count in (1, 12, 13, 51, 237, 99_017):
        xyz = rng.uniform([1., -2., -1.], [20., 2., 3.], (count, 3)).astype("<f4")
        normals = rng.normal(size=xyz.shape).astype("<f4")
        radius = rng.uniform(.065, .284, count).astype("<f4")
        im = rng.uniform(.1, .9, count)
        path = tmp_path/"linear.npz"
        np.savez(path, points=xyz, normals=normals, radius_m=radius, intensity=im,
                 spatial_order="roadworld.ordered-discs.v1")
        packed = VisibleGeometry.from_npz(path)
        default = VisibleGeometry(xyz, normals, radius, intensity=im)
        config = LidarConfig.preview(azimuth_steps=13)
        first, second = [
            LidarRenderer(model,config).render(0.,.1,lambda t:pose(x=2*t))
            for model in (packed,default)]
        np.testing.assert_array_equal(first.status,second.status)
        np.testing.assert_array_equal(first.ranges_m,second.ranges_m)
        np.testing.assert_array_equal(first.points_world_m,second.points_world_m)


def test_ordering_is_an_optimization_not_a_way_to_skip_validation():
    import pytest
    packed = {"spatial_order":"roadworld.ordered-discs.v1"}
    for p, n, r in (([[0.,0.,1.]],[[0.,0.,0.]],.1),
                    ([[np.nan,1.,1.]],[[0.,0.,1.]],.1),
                    ([[0.,0.,1.]],[[0.,0.,1.]],0.)):
        with pytest.raises(ValueError):
            VisibleGeometry(p,n,r,**packed)
    with pytest.raises(ValueError,match="disc-only"):
        VisibleGeometry([[0.,0.,1.]],[[0.,0.,1.]],.09,vertices=wall(4)[0],
                        faces=[[0,1,2]],**packed)
    with pytest.raises(ValueError,match="disc-only"):
        VisibleGeometry([[0.,0.,1.]],[[0.,0.,1.]],.09,spatial_order="other")
