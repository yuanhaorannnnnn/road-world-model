"""Versioned synchronous sampling from the same Vehicle2 session and task camera as Studio."""

from dataclasses import replace
from itertools import product
import json
import math
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from PIL import Image

from . import traffic
from .box_projection import box, projection
from .camera import _rigid_transform, inspection_mount, mounted_pose
from .engines import open_engines
from .maneuver import maneuver_document
from .novel_view import classify
from .path_driver import PathDriver
from .physics import CHASSIS_CENTER, CHASSIS_HALF_EXTENTS, library_path
from .policy_check import digest, encode, policy_sources
from .protocol import MAX_SCENARIO_DURATION_S, RequestError, choice, control_request, fields, number
from .runtime import EGO_VEHICLE_ID, TRACE_WINDOW_S, Session, pose_matrix
from .scene import file_sha256
from .scenarios import FRONT_VEHICLE_ID, FRONT_HALF_EXTENTS
from .visual_layers import parent_key

RECIPE = "roadworld.synth-recipe.v1"
MANIFEST = "roadworld.synth-export.v1"
SOURCES = ["unknown", "direct_surface", "cross_view", "completion", "synthetic_actor"]
DEFAULTS = dict(
    offset_m=[0],
    yaw_deg=[0],
    traffic_speed_mps=[None],
    cutin_offset_m=[None],
    exposure_ev=[0],
    width=[640],
    fps=[10],
    appearance=[None],
)
VIEWS = ("front", "left", "right", "rear", "observer")
PLANES = ("rgb.png", "depth.npy", "source.png", "instance.png")


def _pin(item):
    fields(item, ("world_id", "world_version"))
    key, version = item.get("world_id"), item.get("world_version")
    if (
        not isinstance(key, str)
        or not key
        or key in (".", "..")
        or "/" in key
        or "\\" in key
        or not key.isprintable()
        or not isinstance(version, str)
        or not re.fullmatch("[0-9a-f]{64}", version)
    ):
        raise RequestError("expected world_id and lowercase world_version SHA-256")


def _validate_recording(rec, world_id, world_version):
    if not isinstance(rec, dict):
        raise RequestError("invalid recording payload")
    fields(rec, ("schema", "world_id", "world_version", "tick_ms", "controls"))
    if rec.get("schema") != "roadworld.controls.v1":
        raise RequestError("expected roadworld.controls.v1 recording")
    if rec.get("world_id") != world_id or rec.get("world_version") != world_version:
        raise RequestError("recording does not match recipe world", 409)
    if rec.get("tick_ms") not in (50, 100):
        raise RequestError("recording tick_ms must be 50 or 100")
    controls = rec.get("controls")
    if not isinstance(controls, list) or not controls or len(controls) > 2000:
        raise RequestError("recording controls must be a non-empty list (max 2000)")
    for item in controls:
        if not isinstance(item, dict):
            raise RequestError("invalid recording control entry")
        control_request(item)


def variants(recipe):
    fields(
        recipe,
        (
            "schema",
            "world_id",
            "world_version",
            "split",
            "scenario",
            "path",
            "model",
            "recording",
            "maneuver",
            "traffic",
            "dimensions",
            "cameras",
            "initial_speed_mps",
            "frames_per_variant",
            "max_samples",
            "min_support",
            "low_support",
            "lidar_steps",
            "lidar_mode",
        ),
    )
    if "model" in recipe and "recording" in recipe:
        raise RequestError("choose either model or recording, not both")
    if "model" in recipe:
        m = recipe["model"]
        if not isinstance(m, dict):
            raise RequestError("invalid model selector")
        fields(m, ("id", "sha256"))
        mid, msha = m.get("id"), m.get("sha256")
        if not isinstance(mid, str) or not mid or mid == "human" or not re.fullmatch("[A-Za-z0-9_-]{1,64}", mid):
            raise RequestError("invalid model id")
        if not isinstance(msha, str) or not re.fullmatch("[0-9a-f]{64}", msha):
            raise RequestError("invalid model sha256")
    if "recording" in recipe:
        _validate_recording(recipe["recording"], recipe.get("world_id"), recipe.get("world_version"))
    choice(recipe.get("lidar_mode", "geometric"), "lidar_mode", ("geometric", "physical"))
    if recipe.get("schema") != RECIPE:
        raise RequestError("expected " + RECIPE)
    _pin({k: recipe.get(k) for k in ("world_id", "world_version")})
    choice(recipe.get("split"), "split", ("train", "val", "blind"))
    mode = choice(
        recipe.get("scenario", "straight"),
        "scenario",
        ("straight", "solo", "collision", "cutin", "traffic"),
    )
    choice(recipe.get("path", "route"), "path", ("route",))
    number(recipe.get("initial_speed_mps", 0), "initial_speed_mps", 0, 40)
    duration = math.inf  # Only traffic and cut-in have an independent stop time.
    if mode == "traffic":
        doc = traffic.document(recipe.get("traffic"))
        duration = doc["duration_s"]
        if doc.get("variants"):
            raise RequestError("select one traffic plan before synthesis")
        if any(a.get("appearance") for a in doc["actors"]):
            raise RequestError("only built-in vehicle geometry is supported")
    elif "traffic" in recipe:
        raise RequestError("traffic needs scenario=traffic")
    if mode == "cutin":
        if isinstance(recipe.get("maneuver"), dict) and "path" in recipe["maneuver"]:
            raise RequestError("set path at recipe level")
        duration = maneuver_document(recipe.get("maneuver", {}))["duration_s"]
    elif "maneuver" in recipe:
        raise RequestError("maneuver needs scenario=cutin")
    number(recipe.get("min_support", 0), "min_support", 0, 1)
    choice(recipe.get("low_support", "mark"), "low_support", ("mark", "filter"))
    views = recipe.get("cameras", ["front"])
    if (
        not isinstance(views, list)
        or not views
        or any(v not in VIEWS for v in views)
        or len(set(views)) != len(views)
    ):
        raise RequestError("expected distinct camera names")
    for k, lo, hi in (("max_samples", 1, 10000), ("frames_per_variant", 1, 6000), ("lidar_steps", 8, 720)):
        v = recipe.get(k, 60 if k == "lidar_steps" else None)
        if type(v) is not int or not lo <= v <= hi:
            raise RequestError("invalid " + k)
    dims = recipe.get("dimensions", {})
    fields(dims, DEFAULTS)
    grid = {**DEFAULTS, **dims}
    count = recipe["frames_per_variant"]
    for k, values in grid.items():
        if not isinstance(values, list) or not values or len(values) > 256:
            raise RequestError("invalid dimension " + k)
        count *= len(values)
        for v in values:
            if k == "appearance":
                if v is not None:
                    _pin(v)
            elif k == "width":
                if type(v) is not int or not 96 <= v <= 3840:
                    raise RequestError("invalid camera width")
            elif k == "fps":
                if (
                    type(v) is not int
                    or v not in (1, 2, 4, 5, 10, 20)
                    or (recipe["frames_per_variant"] - 1) / v > MAX_SCENARIO_DURATION_S
                ):
                    raise RequestError(f"use 1/2/4/5/10/20 fps for at most {MAX_SCENARIO_DURATION_S:g} seconds")
                if 0.1 + (recipe["frames_per_variant"] - 1) / v > duration + 1e-8:
                    raise RequestError("samples exceed scenario duration")
            elif k == "cutin_offset_m":
                if v is not None and (mode != "cutin" or abs(number(v, k, -7, 7)) < 2):
                    raise RequestError("invalid cut-in offset")
            elif k == "traffic_speed_mps":
                if v is not None:
                    if mode not in ("straight", "cutin"):
                        raise RequestError("speed sweep needs straight or cutin")
                    number(v, k, 1 if mode == "cutin" else 0, 15)
            else:
                maximum = {"offset_m": 12, "yaw_deg": 45, "exposure_ev": 3}[k]
                number(v, k, -maximum, maximum)
    if count > recipe["max_samples"]:
        raise RequestError("Cartesian product exceeds max_samples", 413)
    return [dict(zip(grid, values)) for values in product(*grid.values())]


def bindings(recipe, catalog):
    plan = variants(recipe)
    base = catalog.get(recipe["world_id"])
    if not base or base.version != recipe["world_version"]:
        raise RequestError("unknown or changed world", 409)
    result = []
    for variant in plan:
        pin = variant["appearance"]
        world = base
        if pin:
            world = catalog.get(pin["world_id"])
            if not world or world.version != pin["world_version"] or parent_key(world, catalog) != base.key:
                raise RequestError("appearance does not match the base world", 409)
        result.append((variant, world))
    return result


def _open(world, width, steps, appearance, lidar_mode="geometric"):
    engine, status = open_engines(world.package, None, None, width, steps, appearance_dir=appearance,
                                  lidar_mode=lidar_mode)
    if not engine:
        raise ValueError(status.get("error", "sensors unavailable"))
    if status["road"]["manifest_sha256"] != world.version:
        raise ValueError("world changed during activation")
    if world.appearance_bound and status["camera"].get("appearance_sha256") != world.appearance_digest:
        raise ValueError("appearance changed during activation")
    return engine


def _session(engine, recipe, v, *, models=None):
    mode = recipe.get("scenario", "straight")
    path = recipe.get("path", "route")
    has_model = "model" in recipe
    has_recording = "recording" in recipe
    if (not has_model and not has_recording or mode == "cutin") and engine.route is None:
        raise ValueError("missing reference route")
    doc = traffic.document(recipe["traffic"]) if mode == "traffic" else None
    x, y, _ = engine.spawn
    yaw = engine.yaw
    if doc:
        x, y, yaw = (doc["ego"][k] for k in traffic.POSE)
    x -= math.sin(yaw) * v["offset_m"]
    y += math.cos(yaw) * v["offset_m"]
    yaw += math.radians(v["yaw_deg"])
    z = engine.height_at(x, y)
    if z is None:
        raise ValueError("variant outside contact surface")
    initial = ((x, y, z + engine.spawn[2] - engine.height_at(*engine.spawn[:2])), yaw)
    if doc:
        doc["ego"] = dict(x_m=x, y_m=y, yaw_rad=yaw)

    def physics(actors, *, ego_pose=None):
        return engine.physics_factory(actors, ego_pose=ego_pose or initial)

    if has_model:
        if models is None:
            raise ValueError("model hub unavailable for model-driven synthesis")
        m = recipe["model"]
        bound = models.bind(engine, m["id"], m["sha256"])
        active = replace(bound, physics_factory=physics)
        use_sensors = True
    else:
        active = replace(engine, physics_factory=physics, controller="external", controller_factory=None)
        use_sensors = False
    maneuver = None
    if mode == "cutin":
        data = dict(recipe.get("maneuver", {}), path=path)
        for key, dim in (("offset_m", "cutin_offset_m"), ("speed_mps", "traffic_speed_mps")):
            if v[dim] is not None:
                data[key] = v[dim]
        maneuver = maneuver_document(data)
    # The first capture is at 100 ms. Dataset verification replays every 10 ms from zero.
    last_frame_s = .1 + (recipe["frames_per_variant"] - 1) / v["fps"]
    return Session(active, mode, "cockpit", sensors=use_sensors, maneuver=maneuver, traffic=doc,
                   initial_speed_mps=recipe.get("initial_speed_mps", 0.0),
                   trace_window_s=max(TRACE_WINDOW_S, math.ceil(last_frame_s)))


class Readout:
    def __init__(self, view):
        self.view = view

    def pose(self, initial):
        angle = math.radians(dict(front=0, left=90, right=-90, rear=180, observer=0)[self.view])
        c, s = math.cos(angle), math.sin(angle)
        # Rotate about optical up at the calibrated centre, preserving the complete mount.
        self.expected = initial @ np.array([[c, 0, -s, 0], [0, 1, 0, 0], [s, 0, c, 0], [0, 0, 0, 1]])
        return self.expected.copy()

    def observe(self, frame, K, rgb, ids, z):
        if not np.allclose(frame.world_from_camera, self.expected, rtol=0, atol=1e-6):
            raise ValueError("camera ignored the requested pose")
        self.frame, self.K, self.rgb, self.ids, self.z = frame, np.asarray(K, float), rgb, ids, z


def provenance(readout, provider):
    frame = readout.frame
    source = getattr(frame, "ray_source", None)
    if source is None:
        source = (np.isfinite(frame.depth_z_m) & (frame.depth_z_m > 0)).astype(np.uint8)
    blend = getattr(frame, "blend", None)
    codes = classify(
        source,
        learned=blend,
        interpolated=getattr(frame, "fill", None),
        actors=readout.ids,
        neural=provider == "streetcrafter",
    )
    result = np.array([0, 1, 2, 0, 3, 2, 3, 3, 4, 3], np.uint8)[codes]
    if blend is not None:
        result[(blend > 0) & (readout.ids == 0)] = 3
    return result


def _boxes(session):
    ego = session._pose_at(session.elapsed_ms / 1000)
    items = [box(EGO_VEHICLE_ID, ego, CHASSIS_HALF_EXTENTS, CHASSIS_CENTER)]
    for spec in session.scenario_actors:
        state = session.actors[spec.id] if session.traffic else session.actor
        items.append(
            box(spec.id, pose_matrix(state["position"], state["orientation"]), state["half_extents"])
        )
    return items


def _camera(session, view, items, ev, folder):
    engine = session.engines
    t = session.elapsed_ms / 1000
    ego = session._pose_at(t)
    actor = session._pose_at(t, actor=True) if session.front_actor else None
    override = wheels = None
    if view == "observer":
        # Rigid inspection boom, unlike the horizon-stabilised UI chase view.
        override = mounted_pose(ego, inspection_mount())
        wheels = session._wheels_at_camera_midpoint(session.elapsed_ms)
    options = {}
    if session.traffic:
        options["participants"] = [
            (spec, session._pose_at(t, participant=k)) for k, spec in session.traffic.specs.items()
        ]
    lens = Readout(view)
    engine.render_camera(
        engine.recorded_time_origin_s + t, ego, actor, override, wheels, readout=lens, **options
    )
    ids = lens.ids
    if not set(np.unique(ids)) <= {0, *(item["track_id"] for item in items)}:
        raise ValueError("untracked instance")
    depth = np.array(lens.frame.depth_z_m, dtype="<f4", copy=True)
    depth[ids != 0] = lens.z[ids != 0]
    depth[(depth <= 0) | ~np.isfinite(depth)] = np.nan
    source = provenance(lens, engine.status["camera"]["provider"])
    valid = np.isin(source, (1, 2)) & np.isfinite(depth)
    rgb = lens.rgb if not ev else np.clip(lens.rgb.astype(float) * 2**ev, 0, 255).astype(np.uint8)
    folder.mkdir()
    Image.fromarray(rgb).save(folder / "rgb.png", compress_level=2)
    Image.fromarray(source).save(folder / "source.png")
    Image.fromarray(ids.astype(np.uint16)).save(folder / "instance.png")
    np.save(folder / "depth.npy", depth, allow_pickle=False)
    return dict(
        width=depth.shape[1],
        height=depth.shape[0],
        support=float(valid.mean()),
        ego_from_camera=(np.linalg.inv(ego) @ lens.expected).tolist(),
        world_from_camera=lens.expected.tolist(),
        K=lens.K.tolist(),
        boxes=[projection(item, lens.expected, lens.K, ids) for item in items],
    )


def _frame(session, recipe, v, path):
    path.mkdir()
    items = _boxes(session)
    cameras = {
        name: _camera(session, name, items, v["exposure_ev"], path / name)
        for name in recipe.get("cameras", ["front"])
    }
    support = min(cam["support"] for cam in cameras.values())
    low = support < recipe.get("min_support", 0)
    if low and recipe.get("low_support") == "filter":
        from shutil import rmtree

        rmtree(path)
        return None, items, support
    scan, _ = session._acquire_lidar(session.elapsed_ms - 100, session.elapsed_ms)
    (path / "lidar.json").write_bytes(encode(scan.unpack()))
    return (
        dict(time_s=session.elapsed_ms / 1000, low_support=low, boxes=items, cameras=cameras),
        items,
        support,
    )


def _build(engine):
    camera = engine.status["camera"]
    names = policy_sources(camera["provider"], camera.get("rasterize_mode"))
    root = Path(__file__).parent
    names = (
        *names,
        "synthesize.py",
        "box_projection.py",
        "lidar_materials.py",
        "vehicle_collider.py",
        "novel_view.py",
        "route.py",
        "path_driver.py",
        "traffic.py",
        "traffic_motion.py",
        "traffic_events.py",
        "maneuver.py",
    )
    source = engine.status["road"].get("source")
    return dict(
        synthetic=bool(isinstance(source, dict) and source.get("synthetic")),
        code_sha256={p: file_sha256(root / p) for p in names},
        physx_sha256=file_sha256(library_path()),
        numpy=np.__version__,
        lidar_beams=engine.status["lidar"]["beams"],
        lidar_mode=engine.status["lidar"]["mode"],
        lidar=engine.status["lidar"],
        collider_model=engine.status["physics"].get("collider_model"),
        camera={
            k: v
            for k, v in camera.items()
            if k.endswith("_sha256")
            or k
            in ("backend", "provider", "runtime", "width", "height", "gpu", "cuda_driver", "cuda_toolkit")
        },
    )


def _trajectory(samples):
    return [
        dict(
            time_s=t,
            positions_m={str(b["track_id"]): [r[3] for r in b["world_from_box"][:3]] for b in boxes},
        )
        for t, boxes in samples
    ]


def generate(recipe, catalog, out, *, appearance=None, models=None, progress=lambda *_: None, cancel=lambda: False):
    start = perf_counter()
    grid = bindings(recipe, catalog)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("output directory must be empty")
    manifest = dict(
        schema=MANIFEST,
        recipe=recipe,
        lidar_mode=recipe.get("lidar_mode", "geometric"),
        recipe_sha256=digest(encode(recipe)),
        world_id=recipe["world_id"],
        world_version=recipe["world_version"],
        split=recipe["split"],
        sources=SOURCES,
        builds={},
        variants=[],
        frames=[],
        filtered=[],
    )
    previous = engine = None
    count = 0

    def check():
        if cancel():
            raise InterruptedError("cancelled")

    for i, (v, world) in enumerate(grid):
        check()
        key = (world.key, v["width"])
        if key != previous:
            engine = _open(world, v["width"], recipe.get("lidar_steps", 60), appearance,
                           recipe.get("lidar_mode", "geometric"))
            previous = key
        build = _build(engine)
        build_id = digest(encode(build))
        manifest["builds"][build_id] = build
        manifest["variants"].append(dict(parameters=v, build_sha256=build_id))
        if engine.status["camera"]["width"] != v["width"]:
            raise ValueError("renderer ignored the requested width")
        has_model = "model" in recipe
        recording = recipe.get("recording")
        driver = None if (has_model or recording) else PathDriver(engine.route)
        session = _session(engine, recipe, v, models=models)
        samples = []
        pending = []
        try:
            for j in range(recipe["frames_per_variant"]):
                target = 100 + j * (1000 // v["fps"])
                while session.elapsed_ms < target:
                    check()
                    request = {}
                    if has_model:
                        pass  # Session._tick invokes the bound controller.
                    elif recording:
                        controls = recording["controls"]
                        idx = session.elapsed_ms // recording["tick_ms"]
                        request["control"] = (
                            controls[idx]
                            if idx < len(controls)
                            else {"steering_rad": 0.0, "throttle": 0.0, "brake": 1.0}
                        )
                    else:
                        request["control"] = driver.drive(session.vehicle)
                    if v["traffic_speed_mps"] is not None and session.scenario == "straight":
                        request["actor"] = {"speed_mps": v["traffic_speed_mps"]}
                    session.advance(request)
                    if session.terminal and not (
                        session.terminal == "scenario_complete" and session.elapsed_ms == target
                    ):
                        raise ValueError(
                            f"variant {i} stopped at {session.elapsed_ms} ms: {session.terminal}"
                        )
                name = f"v{i:04d}-f{j:05d}"
                frame, items, support = _frame(session, recipe, v, out / name)
                samples.append((target / 1000, items))
                if frame is None:
                    manifest["filtered"].append(dict(id=name, support=support))
                else:
                    pending.append((j, name, frame))
                count += 1
                progress(count, name if frame else None, frame)
            # Preserve the integration grid, including states between scan/camera samples.
            trace = dict(
                physics_samples=list(session.journal["physics_samples"]),
                actuation=list(session.journal["actuation"]),
                events=list(session.journal["events"]),
            )
            raw = encode(trace)
            (out / f"v{i:04d}-physics.json").write_bytes(raw)
            manifest["variants"][-1]["physics_sha256"] = digest(raw)
        finally:
            session.close()
        track = _trajectory(samples)
        for j, name, frame in pending:
            check()
            frame.update(history=track[max(0, j - 10) : j], future=track[j + 1 : j + 11])
            root = out / name
            (root / "labels.json").write_bytes(encode(frame))
            files = {
                p.relative_to(root).as_posix(): file_sha256(p)
                for p in sorted(root.rglob("*"))
                if p.is_file()
            }
            manifest["frames"].append(dict(id=name, files=files))
    check()
    manifest.update(samples=count, elapsed_s=perf_counter() - start)
    manifest["samples_per_s"] = count / manifest["elapsed_s"]
    (out / "build.json").write_bytes(encode(dict(lidar_mode=manifest["lidar_mode"], builds=manifest["builds"])))
    raw = encode(manifest)
    (out / "manifest.json").write_bytes(raw)
    (out / "manifest.sha256").write_text(digest(raw) + "\n")
    return manifest


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _verify_returns(scan, mode, n):
    from .lidar import return_models
    from .lidar_materials import Material

    allowed = {"hit", "unknown_coverage", "no_return", "outside_valid_domain", "below_min_range"}
    physical = mode == "physical"
    if physical:
        allowed.add("raydrop")
    _require(scan.get("lidar_mode", "geometric") == mode
             and len(scan["status"]) == n and set(scan["status"]) <= allowed,
             "invalid LiDAR status or mode")
    fields = ("intensities", "intensity_valid", "ranges_m", "points_world_m", "hit_actor_ids")
    _require(all(len(scan[k]) == n for k in fields), "invalid LiDAR payload length")
    for i, status in enumerate(scan["status"]):
        value = scan["intensities"][i]
        _require(scan["intensity_valid"][i] is (value is not None), "invalid intensity flag")
        if status != "hit":
            _require(all(scan[k][i] is None for k in fields if k != "intensity_valid"),
                     "non-hit carries a measurement")
        elif physical:
            _require(type(value) in (float, int) and 0 <= value <= 1, "invalid physical intensity")
    if physical:
        dropped = scan["status"].count("raydrop")
        raw = scan["status"].count("hit") + dropped
        counts = scan["material_summary"]
        _require(scan.get("hardware_calibrated") is False
                 and all(scan.get(k) == v for k, v in return_models(mode).items())
                 and scan["raw_hit_count"] == raw and scan["raydrop_count"] == dropped
                 and scan["raydrop_fraction"] == dropped / max(raw, 1)
                 and set(counts) <= set(Material.__members__)
                 and all(type(v) is int and v > 0 for v in counts.values())
                 and sum(counts.values()) == raw, "invalid physical return metadata")


def _verify_frame(path, recipe, build, expected_time, state):
    frame = json.loads((path / "labels.json").read_bytes())
    scan = json.loads((path / "lidar.json").read_bytes())
    _require(
        frame["time_s"] == expected_time == scan["sample_end_s"]
        and abs(scan["sample_start_s"] - expected_time + 0.1) < 1e-8,
        "sensor clocks differ",
    )
    n = build["lidar_beams"]
    _verify_returns(scan, recipe.get("lidar_mode", "geometric"), n)
    times = np.asarray(scan["beam_times_s"])
    _require(
        len(times) == n and (times >= scan["sample_start_s"]).all() and (times < expected_time).all(),
        "invalid beam times",
    )
    hits = np.asarray(scan["status"]) == "hit"
    origins = np.asarray(scan["origins_world_m"])
    directions = np.asarray(scan["directions_world"])
    ranges = np.asarray(scan["ranges_m"], float)
    points = np.array([p if p is not None else [np.nan] * 3 for p in scan["points_world_m"]], float)
    _require(
        origins.shape == directions.shape == points.shape == (n, 3)
        and ranges.shape == hits.shape == (n,)
        and np.isfinite(origins).all()
        and np.allclose(np.linalg.norm(directions, axis=1), 1)
        and np.array_equal(hits, np.isfinite(ranges))
        and np.array_equal(hits, np.isfinite(points).all(axis=1))
        and np.allclose(points[hits], origins[hits] + directions[hits] * ranges[hits, None]),
        "invalid point cloud",
    )
    labels = frame["boxes"]
    tracked = {b["track_id"] for b in labels}
    _require(EGO_VEHICLE_ID in tracked and len(tracked) == len(labels), "invalid track ids")
    actors = state.get("actors", {})
    if not actors and state["actor"]:
        actors = {str(FRONT_VEHICLE_ID): state["actor"]}
    _require(tracked == {EGO_VEHICLE_ID, *map(int, actors)}, "incomplete actor set")
    for b in labels:
        transform = _rigid_transform(b["world_from_box"], "box")
        is_ego = b["track_id"] == EGO_VEHICLE_ID
        sample = state["vehicle"] if is_ego else actors[str(b["track_id"])]
        expected = pose_matrix(sample["position"], sample["orientation"])
        if is_ego:
            expected[:3, 3] += expected[:3, :3] @ CHASSIS_CENTER
        _require(np.allclose(transform, expected, atol=1e-8, rtol=0), "box and physics disagree")
        half = np.asarray(b["size_m"]) / 2
        reference_half = CHASSIS_HALF_EXTENTS if is_ego else sample.get("half_extents", FRONT_HALF_EXTENTS)
        _require(
            half.shape == (3,)
            and (half > 0).all()
            and np.allclose(half, reference_half)
            and np.allclose(box(b["track_id"], transform, half)["corners_world_m"], b["corners_world_m"]),
            "invalid box corners",
        )
    _require(set(frame["cameras"]) == set(recipe.get("cameras", ["front"])), "camera list differs")
    for view, meta in frame["cameras"].items():
        folder = path / view
        pose = _rigid_transform(meta["world_from_camera"], "camera")
        body = pose_matrix(state["vehicle"]["position"], state["vehicle"]["orientation"])
        mount = _rigid_transform(meta["ego_from_camera"], "camera mount")
        _require(np.allclose(body @ mount, pose, rtol=0, atol=1e-7), "camera and chassis disagree")
        K = np.array(meta["K"], float)
        w, h = meta["width"], meta["height"]
        _require(
            (w, h) == (build["camera"]["width"], build["camera"]["height"])
            and K.shape == (3, 3)
            and np.isfinite(K).all()
            and K[0, 0] > 0
            and K[1, 1] > 0,
            "invalid calibration",
        )
        with Image.open(folder / "rgb.png") as rgb:
            _require(rgb.mode == "RGB" and rgb.size == (w, h), "invalid image")
            rgb.load()
        depth = np.load(folder / "depth.npy", allow_pickle=False)
        with Image.open(folder / "instance.png") as im:
            ids = np.array(im)
        with Image.open(folder / "source.png") as im:
            source = np.array(im)
        _require(
            depth.shape == ids.shape == source.shape == (h, w)
            and depth.dtype == np.dtype("<f4")
            and (np.isnan(depth) | (np.isfinite(depth) & (depth > 0))).all(),
            "invalid depth",
        )
        _require(
            set(np.unique(ids)) <= tracked | {0}
            and source.max() < len(SOURCES)
            and np.array_equal(ids != 0, source == 4)
            and np.isfinite(depth[ids != 0]).all(),
            "invalid masks",
        )
        support = np.mean(np.isin(source, (1, 2)) & np.isfinite(depth))
        _require(support == meta["support"], "support mismatch")
        _require([projection(b, pose, K, ids) for b in labels] == meta["boxes"], "projection mismatch")
    low = min(c["support"] for c in frame["cameras"].values()) < recipe.get("min_support", 0)
    _require(
        frame["low_support"] == low and not (low and recipe.get("low_support") == "filter"),
        "support gate mismatch",
    )
    return frame


def verify(directory):
    """Offline integrity and internal geometry checks. No GPU, world, controller or native load."""
    root = Path(directory)
    _require(
        not root.is_symlink() and not any(p.is_symlink() for p in root.rglob("*")), "symlink in dataset"
    )
    raw = (root / "manifest.json").read_bytes()
    _require((root / "manifest.sha256").read_text().strip() == digest(raw), "manifest checksum")
    m = json.loads(raw)
    r = m["recipe"]
    plan = variants(r)
    _require(
        m["schema"] == MANIFEST
        and m["sources"] == SOURCES
        and m["recipe_sha256"] == digest(encode(r))
        and all(m[k] == r[k] for k in ("world_id", "world_version", "split")),
        "recipe or world mismatch",
    )
    _require(
        [v["parameters"] for v in m["variants"]] == plan
        and {v["build_sha256"] for v in m["variants"]} == set(m["builds"])
        and all(digest(encode(b)) == k for k, b in m["builds"].items()),
        "build mismatch",
    )
    frames = {f["id"]: f for f in m["frames"]}
    dropped = {f["id"]: f for f in m["filtered"]}
    size = r["frames_per_variant"]
    names = {f"v{i:04d}-f{j:05d}" for i in range(len(plan)) for j in range(size)}
    _require(
        len(names) == m["samples"] == len(m["frames"]) + len(m["filtered"])
        and frames.keys() | dropped.keys() == names,
        "incomplete sample inventory",
    )
    traces = {f"v{i:04d}-physics.json" for i in range(len(plan))}
    mode = r.get("lidar_mode", "geometric")
    _require(m.get("lidar_mode", "geometric") == mode
             and all(b.get("lidar_mode", "geometric") == mode for b in m["builds"].values()),
             "LiDAR build mode mismatch")
    if "lidar_mode" in m:  # legacy v1 archives have only the embedded build inventory
        traces.add("build.json")
        _require((root / "build.json").read_bytes() == encode(dict(lidar_mode=mode, builds=m["builds"])),
                 "build inventory mismatch")
    _require(
        {p.name for p in root.iterdir()} == set(frames) | traces | {"manifest.json", "manifest.sha256"},
        "unexpected dataset contents",
    )
    files = {"labels.json", "lidar.json"} | {
        f"{v}/{p}" for v in r.get("cameras", ["front"]) for p in PLANES
    }
    for i, v in enumerate(plan):
        build = m["builds"][m["variants"][i]["build_sha256"]]
        raw = (root / f"v{i:04d}-physics.json").read_bytes()
        _require(digest(raw) == m["variants"][i]["physics_sha256"], "physics checksum")
        states = json.loads(raw)["physics_samples"]
        period = 1000 // v["fps"]
        _require(
            len(states) == 11 + (size - 1) * period // 10
            and all(state["time_s"] == j / 100 for j, state in enumerate(states)),
            "physics clock mismatch",
        )
        positions = {}
        mounts = {}
        for j in range(size):
            key = f"v{i:04d}-f{j:05d}"
            if key in dropped:
                _require(
                    r.get("low_support") == "filter" and 0 <= dropped[key]["support"] < r["min_support"],
                    "invalid filtered sample",
                )
                continue
            path = root / key
            _require(
                set(frames[key]["files"])
                == files
                == {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()},
                "frame file inventory mismatch",
            )
            for name in files:
                _require(file_sha256(path / name) == frames[key]["files"][name], f"checksum: {key}/{name}")
            frame = _verify_frame(path, r, build, (100 + j * period) / 1000, states[10 + j * period // 10])
            for view, cam in frame["cameras"].items():
                mount = cam["ego_from_camera"]
                _require(
                    np.allclose(mounts.setdefault(view, mount), mount, rtol=0, atol=1e-7), "mount drift"
                )
            current = _trajectory([(frame["time_s"], frame["boxes"])])[0]
            samples = frame["history"] + [current] + frame["future"]
            first = max(0, j - 10)
            _require(
                len(frame["history"]) == j - first and len(frame["future"]) == min(10, size - j - 1),
                "invalid trajectory length",
            )
            for index, point in enumerate(samples, first):
                _require(
                    point["time_s"] == (100 + index * period) / 1000
                    and positions.setdefault(index, point) == point,
                    "inconsistent trajectory",
                )
    return dict(verified=True, recipe_sha256=m["recipe_sha256"], frames=len(frames), filtered=len(dropped))


verify_dataset = verify
