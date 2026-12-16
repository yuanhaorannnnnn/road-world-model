#!/usr/bin/env python3
"""Prepare a traceable Waymo 002 road package from the local converted drive."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.scene import RoadSurface, file_sha256


CAMERAS = ('FRONT', 'FRONT_LEFT', 'FRONT_RIGHT', 'SIDE_LEFT', 'SIDE_RIGHT')
HOLDOUT = (10, 20, 30, 40, 50, 60, 70)
SOURCE_FRAMES = range(81)
BOUNDS = np.array([[-16.0, -27.0, -2.0], [138.0, 27.0, 22.0]])
PROJECTION_FRAMES = (0, 10, 20, 30, 40, 50)


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + '\n', encoding="utf-8")


def calibration(source, output):
    stamps = json.loads((source / 'timestamps.json').read_text(encoding="utf-8"))
    first_stamp = stamps['FRAME']['000000']
    raw_ego = np.array([
        np.loadtxt(path) for path in sorted((source / 'ego_pose').glob('??????.txt'))
    ])
    yaw = np.arctan2(raw_ego[0, 1, 0], raw_ego[0, 0, 0])
    world_from_waymo = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    world_from_waymo[:3, :3] = [[c, s, 0], [-s, c, 0], [0, 0, 1]]
    world_from_waymo[:3, 3] = -world_from_waymo[:3, :3] @ raw_ego[0, :3, 3]
    waymo_from_gaussian = np.eye(4)
    waymo_from_gaussian[:3, 3] = raw_ego[:, :3, 3].mean(axis=0)
    world_from_ego = world_from_waymo @ raw_ego

    cameras = []
    for camera_id, name in enumerate(CAMERAS):
        intrinsics = np.loadtxt(source / 'intrinsics' / f'{camera_id}.txt')
        extrinsic = np.loadtxt(source / 'extrinsics' / f'{camera_id}.txt')
        with Image.open(source / 'images' / f'000000_{camera_id}.png', formats=['PNG']) as image:
            width, height = image.size
        fx, fy, cx, cy = intrinsics[:4]
        camera_egos = np.array([
            np.loadtxt(source / 'ego_pose' / f'{frame:06d}_{camera_id}.txt')
            for frame in range(len(raw_ego))
        ])
        cameras.append({
            'id': camera_id, 'name': name, 'width': width, 'height': height,
            'K': [[fx, 0., cx], [0., fy, cy], [0., 0., 1.]],
            'distortion_model': 'brown_conrady', 'distortion_k1_k2_p1_p2_k3': intrinsics[4:].tolist(),
            'ego_from_camera': extrinsic.tolist(),
            'pose_timestamp_s': [stamps[name][f'{i:06d}'] - first_stamp for i in range(len(raw_ego))],
            'world_from_camera': (world_from_waymo @ camera_egos @ extrinsic).tolist(),
            'ego_pose_equal_to_frame_pose_count': int(np.sum(np.all(camera_egos == raw_ego, axis=(1, 2)))),
            'image_path_template': f'images/{{frame:06d}}_{camera_id}.png',
        })
    calibrated = {
        'transform_convention': 'column vectors, target_from_source',
        'world_axes': ['initial ego heading', 'left', 'gravity up'],
        'ego_axes': ['forward', 'left', 'up'],
        'camera_axes': ['right', 'down', 'forward'],
        'unit': 'metre',
        'world_from_waymo': world_from_waymo.tolist(),
        'world_from_gaussian': (world_from_waymo @ waymo_from_gaussian).tolist(),
        'unix_time_origin_s': first_stamp,
        'frame_timestamp_s': [stamps['FRAME'][f'{i:06d}'] - first_stamp for i in range(len(raw_ego))],
        'world_from_ego': world_from_ego.tolist(), 'cameras': cameras,
        'camera_timestamp_semantics': 'converted pose timestamps; the front camera pose equals the frame pose in the source, per-row exposure unknown',
        'lidar_return_semantics': 'first-return XYZ in frame ego; five scanners combined',
    }
    write_json(output / 'calibration.json', calibrated)
    return world_from_ego, calibrated


def moving_boxes(path):
    boxes = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        next(stream)
        for row in stream:
            frame, _, kind, _, h, w, length, x, y, z, heading, *_ = row.split()
            if kind in ('vehicle', 'pedestrian', 'cyclist'):
                boxes[int(frame)].append(tuple(map(float, (length, w, h, x, y, z, heading))))
    return boxes


def remove_tracked_points(points, boxes):
    excluded = np.zeros(len(points), dtype=bool)
    for length, width, height, x, y, z, heading in boxes:
        x_off = points[:, 0] - x
        y_off = points[:, 1] - y
        c, s = np.cos(heading), np.sin(heading)
        excluded |= (
            (np.abs(c * x_off + s * y_off) <= length / 2 + .20)
            & (np.abs(-s * x_off + c * y_off) <= width / 2 + .20)
            & (np.abs(points[:, 2] - z) <= height / 2 + .15)
        )
    return ~excluded


def static_projection_check(frame_cloud, saved_projection, calibr):
    front = calibr['cameras'][0]
    intrinsic = np.array(front['K'])
    optical_from_ego = np.linalg.inv(front['ego_from_camera'])
    k1, k2, p1, p2, k3 = front['distortion_k1_k2_p1_p2_k3']
    errors, central = [], []
    for frame in PROJECTION_FRAMES:
        mapped = saved_projection[frame].reshape(-1, 2, 3)
        rows, cameras = np.where(mapped[..., 0] == 0)
        ego = frame_cloud[frame][rows]
        optical = ego @ optical_from_ego[:3, :3].T + optical_from_ego[:3, 3]
        in_front = optical[:, 2] > 7.
        optical = optical[in_front]
        recorded_uv = mapped[rows, cameras, 1:][in_front]
        u, v = (optical[:, :2] / optical[:, 2:]).T
        r_squared = u * u + v * v
        radial = 1. + r_squared * (k1 + r_squared * (k2 + k3 * r_squared))
        distorted_u = u * radial + 2 * p1 * u * v + p2 * (r_squared + 2 * u * u)
        distorted_v = v * radial + 2 * p2 * u * v + p1 * (r_squared + 2 * v * v)
        predicted_uv = np.column_stack((distorted_u, distorted_v)) @ intrinsic[:2, :2] + intrinsic[:2, 2]
        residual = np.linalg.norm(predicted_uv - recorded_uv, axis=1)
        errors.append(residual)
        central.append(residual[r_squared < .03])
    errors = np.concatenate(errors)
    central = np.concatenate(central)
    dt = np.asarray(front['pose_timestamp_s']) - calibr['frame_timestamp_s']
    return {
        'frames': list(PROJECTION_FRAMES), 'camera_id': 0, 'min_optical_z_m': 7.0,
        'front_pose_files_matching_frame_pose': front['ego_pose_equal_to_frame_pose_count'],
        'front_pose_timestamp_minus_frame_s_min_max': [float(dt.min()), float(dt.max())],
        'projected_points': len(errors), 'euclidean_p50_px': float(np.median(errors)),
        'euclidean_p95_px': float(np.quantile(errors, .95)),
        'central_normalized_radius_squared_limit': .03, 'central_points': len(central),
        'central_euclidean_p95_px': float(np.quantile(central, .95)),
        'method': 'static Brown-conrady projection against saved Waymo camera pixels; no per-ray/row timing correction',
    }


def acquisition(source, poses, calibrated, output):
    boxes = moving_boxes(source / 'track/track_info.txt')
    # This Street Gaussians conversion writes a pickled dictionary of per-frame arrays.
    # The CLI therefore expects the trusted local converted sequence, not arbitrary NPZ input.
    with np.load(source / 'pointcloud.npz', allow_pickle=True) as archive:
        frame_cloud = archive['pointcloud'].item()
        reprojection = static_projection_check(frame_cloud, archive['camera_projection'].item(), calibrated)
    building = []
    heldout = []
    heldout_frame = []
    removed = 0
    for frame in SOURCE_FRAMES:
        raw = frame_cloud[frame]
        pose = poses[frame]
        points = raw @ pose[:3, :3].T + pose[:3, 3]
        crop = np.all((points >= BOUNDS[0]) & (points <= BOUNDS[1]), axis=1)
        valid = remove_tracked_points(raw[crop], boxes[frame])
        removed += int(valid.size - valid.sum())
        points = points[crop][valid].astype(np.float32)
        if frame in HOLDOUT:
            # Deterministic subsample keeps the archive bounded while preserving provenance.
            stride = max(1, int(np.ceil(len(points) / 30_000)))
            heldout.append(points[::stride])
            heldout_frame.append(np.full(len(points[::stride]), frame, dtype=np.int16))
        else:
            building.append(points)
    references = np.concatenate(heldout)
    reference_frames = np.concatenate(heldout_frame)
    np.savez_compressed(output / 'same_drive_returns.npz',
                        points=references, frame_index=reference_frames,
                        world_from_ego=poses[list(HOLDOUT)], frames=np.array(HOLDOUT))
    return np.concatenate(building), references, reference_frames, removed, reprojection


def contact_vertices(points):
    # Constrain the candidate layer to the traversed road/curb corridor. This scene
    # has a single ground layer; fitting from the full urban cloud would bridge walls.
    x = np.arange(4., 96.01, .5)
    y = np.round(np.r_[np.arange(-3.05, -1.65, .05), np.arange(-1.65, 8.26, .15)], 3)
    x_p, y_p, z_p = points.T
    low = ((x_p >= x[0] - 1) & (x_p <= x[-1] + 1)
           & (y_p >= y[0] - .25) & (y_p <= y[-1] + .25) & (z_p >= -.45) & (z_p <= .52))
    roads = points[low]
    roads = roads[np.argsort(roads[:, 0])]
    z = np.full((len(x), len(y)), np.nan, dtype=np.float32)
    counts = np.zeros(z.shape, dtype=np.int32)
    # Nearest observed pavement layer in short longitudinal sections, with tighter
    # lateral support through the measured slope break on the right.
    radii = np.where(y < -1.70, .038, .105)
    starts = np.searchsorted(roads[:, 0], x - .66)
    stops = np.searchsorted(roads[:, 0], x + .66)
    for i, (start, stop) in enumerate(zip(starts, stops)):
        stripe = roads[start:stop, 1:]
        for j, (center, radius) in enumerate(zip(y, radii)):
            heights = stripe[np.abs(stripe[:, 0] - center) < radius, 1]
            if len(heights) < 9:
                continue
            ordered = np.sort(heights)
            lower = ordered[int(.18 * (len(ordered) - 1))]
            layer = ordered[np.abs(ordered - lower) <= .04]
            if len(layer) < 6:
                continue
            counts[i, j] = len(layer)
            z[i, j] = np.median(layer)
    # The right shoulder beyond the straight curb sample has mixed foliage and
    # an intermittently supported lower layer. Omit it from physical queries.
    z[(x[:, None] > 55.) & (y[None, :] < -1.80)] = np.nan
    return x, y, z, counts


def contact_mesh(points, output):
    return write_contact_grid(*contact_vertices(points), output, classify_right_edge=True)


def write_contact_grid(x, y, z, counts, output, *, classify_right_edge=False):
    xx, yy = np.meshgrid(x, y, indexing='ij')
    vertices = np.stack((xx, yy, z), axis=-1).reshape(-1, 3).astype(np.float32)
    index = sliding_window_view(np.arange(len(vertices), dtype=np.int32).reshape(z.shape), (2, 2))
    valid = np.isfinite(vertices[index, 2]).all(axis=(-2, -1))
    i00, i01, i10, i11 = index[valid].reshape(-1, 4).T
    triangles = np.concatenate((np.stack((i00, i10, i11), axis=1), np.stack((i00, i11, i01), axis=1)))
    # Remove unused and unsupported vertices from the physics mesh; keep support
    # information (including holes) in the separately versioned query grid.
    used, inverse = np.unique(triangles, return_inverse=True)
    vertices = vertices[used]
    triangles = inverse.reshape(-1, 3).astype(np.int32)
    p0, p1, p2 = np.moveaxis(vertices[triangles], 1, 0)
    norms = np.cross(p1 - p0, p2 - p0)
    assert np.all(norms[:, 2] > 0)
    if not len(triangles):
        raise ValueError("no supported contact triangles")
    material = np.zeros(len(triangles), dtype=np.uint8)
    if classify_right_edge:
        y_mid = vertices[triangles, 1].mean(axis=1)
        curb = ((y_mid < -1.8) & (norms[:, 1] > norms[:, 2] * .36))
        material = np.where(curb, 1, np.where(y_mid < -2.44, 2, 0)).astype(np.uint8)
    np.savez_compressed(output / 'contact_mesh.npz', vertices=vertices, triangles=triangles, material_ids=material)
    np.savez_compressed(output / 'coverage.npz', x_m=x, y_m=y, vertex_z_m=z,
                        vertex_support_count=counts, valid_cells=valid)
    cell_area = np.diff(x)[:, None] * np.diff(y)[None, :]
    return {
        'bounds_xy_m': [[float(x[0]), float(y[0])], [float(x[-1]), float(y[-1])]],
        'vertices': len(vertices), 'triangles': len(triangles),
        **({'right_edge_steep_facets': int((material == 1).sum())} if classify_right_edge else {}),
        'observed_area_fraction': float(cell_area[valid].sum() / cell_area.sum()),
        'supported_area_m2': float(cell_area[valid].sum()),
        'unsupported_cells': int(valid.size - valid.sum()),
    }


def visible_surface(points, output, *, bounds=BOUNDS, colors=None, canonical_normals=False,spacing=.20):
    scale=spacing/.20
    voxel = np.floor((points - bounds[0]) / spacing).astype(np.int32)
    dims = (np.floor((bounds[1] - bounds[0]) / spacing) + 1).astype(int)
    voxel_ids = np.ravel_multi_index(voxel.T, tuple(dims))
    _, inverse, counts = np.unique(voxel_ids, return_inverse=True, return_counts=True)
    observed = counts >= 2
    centers = np.column_stack([np.bincount(inverse, weights=axis)[observed] for axis in points.T])
    centers /= counts[observed, None]
    if len(centers) < 9:
        raise ValueError("not enough repeated surface observations")
    extra = {}
    if colors is not None:
        rgb = np.column_stack([np.bincount(inverse, weights=axis)[observed] for axis in colors.T])
        extra['rgb'] = np.rint(rgb / counts[observed, None]).astype(np.uint8)
    tree = cKDTree(centers)
    normals = np.empty_like(centers)
    radii = np.empty(len(centers))
    # Thin local surfels support ray intersections while limiting unsupported gap
    # filling. Highly unstructured foliage remains a geometry approximation.
    for start in range(0, len(centers), 30_000):
        end = min(start + 30_000, len(centers))
        distance, index = tree.query(centers[start:end], k=9, workers=4)
        neighbors = centers[index]
        delta = neighbors - neighbors.mean(axis=1, keepdims=True)
        eigenvalues, eigenvectors = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
        normal = eigenvectors[:, :, 0]
        major = np.argmax(np.abs(normal), axis=1)
        normal *= np.where(normal[np.arange(len(normal)), major] < 0, -1., 1.)[:, None]
        normals[start:end] = normal
        rough = eigenvalues[:, 0] / np.maximum(eigenvalues.sum(axis=-1), 1e-8)
        radii[start:end] = np.clip(distance[:, 4] * np.where(rough < .07, .65, .45), .09*scale, .24*scale)
    xy_resolution = .5
    xy_bins = np.floor((centers[:, :2] - bounds[0, :2]) / xy_resolution).astype(np.int32)
    xy_shape = tuple((np.ceil((bounds[1, :2] - bounds[0, :2]) / xy_resolution) + 1).astype(int))
    supported_xy = np.zeros(xy_shape, dtype=bool)
    supported_xy[tuple(xy_bins.T)] = True
    if canonical_normals:
        # Unit vectors at a fixed precision. BLAS implementations can disagree
        # on the least significant bits of PCA components near zero. Clear
        # negative zero too, so a build of the same fixture has the same ID.
        normals = np.round(normals, decimals=7) + 0.0
    np.savez_compressed(output / 'visible_surface.npz', points=centers.astype(np.float32),
                        normals=normals.astype(np.float32), radius_m=radii.astype(np.float32),
                        input_support_count=counts[observed].astype(np.int32),
                        lidar_valid_bounds=bounds,
                        observed_xy=supported_xy, observed_xy_origin_m=bounds[0, :2],
                        observed_xy_resolution_m=xy_resolution, **extra)
    return {'surfels': len(centers), 'voxel_spacing_m': spacing, 'crop_bounds_xyz_m': bounds.tolist(),
            'observed_xy_cell_m': xy_resolution, 'observed_xy_cells': int(supported_xy.sum())}


def geometry_evidence(heldout, reference_frames, output, poses):
    road = RoadSurface(output / 'coverage.npz')
    x, y, z = heldout.T
    asphalt = ((x >= 5.) & (x <= 95.) & (y >= -1.8) & (y <= 8.15) & (z >= -.3) & (z <= .48))
    query_z, _ = road.heights(heldout[asphalt, :2])
    valid = np.isfinite(query_z)
    residual = query_z[valid] - z[asphalt][valid]
    if len(residual) < 100:
        raise ValueError('Too few held-out same-drive asphalt candidates with mesh support')
    profile_x = np.array([17.284, 25., 32., 48., 70., 85.])
    profile_y = np.round(np.arange(-2.80, -.499, .025), 3)
    xx, yy = np.meshgrid(profile_x, profile_y, indexing='ij')
    expected_z, expected_normal = road.heights(np.stack((xx, yy), axis=-1))
    measured_z = np.full_like(xx, np.nan)
    counts = np.zeros_like(xx, dtype=int)
    for i, distance in enumerate(profile_x):
        stripe = heldout[(np.abs(x - distance) < 1.) & (z > -.35) & (z < .40)]
        for j, offset in enumerate(profile_y):
            vals = stripe[np.abs(stripe[:, 1] - offset) < .06, 2]
            counts[i, j] = len(vals)
            if len(vals) >= 4:
                measured_z[i, j] = np.quantile(vals, .20)
    np.savez_compressed(output / 'same_drive_sections.npz', x_m=profile_x, y_m=profile_y,
                        fit_z_m=expected_z, heldout_z_q20_m=measured_z, heldout_counts=counts,
                        fit_normal=expected_normal)
    section_metrics = []
    for i in range(4):
        in_profile = np.isfinite(expected_z[i]) & np.isfinite(measured_z[i])
        outside_z, _ = road.heights([profile_x[i], -2.65])
        inside_z, _ = road.heights([profile_x[i], -2.05])
        section_metrics.append({
            'x_m': float(profile_x[i]), 'matched_profile_bins': int(in_profile.sum()),
            'fit_minus_return_q20_abs_p95_m': float(np.quantile(np.abs(
                expected_z[i, in_profile] - measured_z[i, in_profile]), .95)),
            'surface_rise_from_y_minus_2_05_to_minus_2_65_m': float(outside_z - inside_z),
        })
    first_ego = poses[10]
    ground_z, normal = road.heights(first_ego[:2, 3])
    if not np.isfinite(ground_z):
        raise ValueError('Reference spawn must have measured contact support')
    yaw = np.arctan2(first_ego[1, 0], first_ego[0, 0])
    spawn = {'source_frame': 10, 'x_m': first_ego[0, 3], 'y_m': first_ego[1, 3],
             'yaw_rad': yaw, 'road_z_m': float(ground_z), 'road_normal': normal.tolist(),
             'recorded_ego_origin_z_m': first_ego[2, 3]}
    global_metrics = {'selection': 'held-back positive returns in an asphalt corridor and near-ground height envelope',
                      'near_ground_envelope_m': [-.3, .48], 'asphalt_xy_m': [[5., -1.8], [95., 8.15]],
                      'candidates': int(asphalt.sum()), 'mesh_covered_candidates': int(valid.sum()),
                      'residual_median_m': float(np.median(residual)),
                      'residual_abs_p50_m': float(np.quantile(np.abs(residual), .50)),
                      'residual_abs_p95_m': float(np.quantile(np.abs(residual), .95)),
                      'count_by_frame': {str(i): int(np.sum(reference_frames[asphalt][valid] == i)) for i in HOLDOUT}}
    return spawn, {'reference_kind': 'same-drive LiDAR sweeps excluded from contact and visible geometry fitting',
                   'independent_survey': False, 'independent_off_trajectory_drive': False,
                   'asphalt_point_to_surface_vertical': global_metrics,
                   'sections': 'same_drive_sections.npz', 'conditional_profile_statistics': section_metrics}


def build(source, training, output):
    inputs = ['pointcloud.npz', 'timestamps.json', 'track/track_info.txt']
    checkpoint = training / 'trained_model/iteration_50000.pth'
    poses, calibrated = calibration(source, output)
    print('Wrote calibrated cameras and vehicle track', flush=True)
    fit, heldout, reference_frames, removed, reprojection = acquisition(source, poses, calibrated, output)
    contact = contact_mesh(fit, output)
    spawn, diagnostics = geometry_evidence(heldout, reference_frames, output, poses)
    print('Wrote fitted contact mesh', spawn, flush=True)
    lidar = visible_surface(fit, output)
    files = ['calibration.json', 'contact_mesh.npz', 'coverage.npz', 'same_drive_returns.npz',
             'same_drive_sections.npz', 'visible_surface.npz']
    segment_list = source.parents[3] / 'script/waymo/waymo_splits/segment_list_train.txt'
    raw_id = segment_list.read_text(encoding="utf-8").splitlines()[2] if segment_list.is_file() else None
    manifest = {
        'id': 'waymo002-v1', 'schema_version': 1, 'unit': 'm', 'handedness': 'right',
        'world_axes': ['initial ego heading', 'left', 'gravity up'],
        'source': {'dataset': 'Waymo Open Dataset Perception; Street Gaussians local converted training 002',
                   'source_id': '002', 'path': str(source),
                   'inputs_sha256': {name: file_sha256(source / name) for name in inputs},
                   'raw_dataset_segment_id': raw_id,
                   'segment_id_basis': 'Street Gaussians zero-based 002 conversion split; raw TFRecord unavailable',
                   'distribution': 'local prototype; follow upstream data terms'},
        'build': {'frames': list(SOURCE_FRAMES), 'excluded_reference_frames': list(HOLDOUT),
                  'converted_returns_after_crop_and_exclusion': len(fit),
                  'track_box_filtered_returns': removed,
                  'reference_returns_after_crop_exclusion_and_subsample': len(heldout),
                  'track_box_exclusion': 'annotated vehicle, pedestrian, cyclist; unannotated residuals possible'},
        'calibration': 'calibration.json', 'calibration_diagnostic': reprojection,
        'contact': {'mesh': 'contact_mesh.npz', 'coverage': 'coverage.npz', **contact,
                    'curb_model': 'piecewise-planar measured height transition along the right side',
                    'unknown': 'outside mesh or right shoulder after x=55 m; return coverage is incomplete',
                    'material_ids': {'0': 'asphalt', '1': 'steep right-edge transition', '2': 'right-side shoulder'},
                    'material_friction_measurement': None},
        'lidar': {'surface': 'visible_surface.npz', **lidar,
                  'unsupported_directions': 'surfel misses do not encode measured no-returns',
                  'scan_origin_beam_times_ring_intensity_miss_labels': None},
        'rgb': {'checkpoint': str(checkpoint), 'checkpoint_sha256': file_sha256(checkpoint),
                'source_camera_id': 0, 'trained_frames': [0, 198], 'independent_reference': False,
                'validity': 'near capture trajectory only assessed by renderer diagnostics'},
        'spawn': spawn, 'source_returns_reference': 'same_drive_returns.npz',
        'evidence': diagnostics,
        'derived_sha256': {name: file_sha256(output / name) for name in files},
    }
    write_json(output / 'manifest.json', manifest)
    return files + ['manifest.json'], lidar['surfels']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--training', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    source, training, output = args.source.resolve(), args.training.resolve(), args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.waymo002-build-') as staged:
        stage = Path(staged)
        files, surfels = build(source, training, stage)
        output.mkdir(exist_ok=True)
        for name in files:
            (stage / name).replace(output / name)
    print(f'Wrote {output} with {surfels:,} visible surfels', flush=True)


if __name__ == '__main__':
    main()
