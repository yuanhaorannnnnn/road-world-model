# Road World Model

[简体中文](README_zh.md) · [Roadmap](ROADMAP.md) · [Product & Functional Architecture (中文)](docs/product-architecture.md) · [Studio guide (中文)](docs/studio.md) · [Reconstruction and experiments (中文)](docs/lab-workflows.md) · [Architecture review (中文)](docs/architecture-review.md) · [Verification (中文)](docs/verification.md)

**Ground autonomous driving evaluation and synthetic training data in high-fidelity reconstructions of real roads.**

Roadworld is a local high-fidelity road world platform supporting both large-scale real-city 3D modeling and vehicle-capture neural reconstruction behind one unified world standard. The same world assets, procedural scenario editor and GPU/physics/sensor kernel power traceable closed-loop algorithm evaluation as well as programmatic batch generation of labeled synthetic training data.

- **Four-workspace Studio v2** (`Worlds` / `Studio` / `Evaluate` / `Synthesize`): switch seamlessly between the 7.03 km Zürich city district, captured Waymo segments and procedural worlds for 3D exploration, scenario authoring, 10 Hz closed-loop driving, model evaluation and synthetic batch generation.
- **Model Hub & anti-shortcut probes** ([API & recipe guide](examples/task-a1.md)): attach human, rule, built-in plugin or allowlisted local HTTP external trained policies (`--model-endpoint`) with SHA-256 session binding and a 5-condition sensor intervention probe to flag ego-status shortcuts.
- **Synthetic data factory** (`Synthesize` and `tools/synthesize_batch.py`): sweep variations on the exact same GPU/PhysX kernel to export synchronized multi-camera RGB, metric depth, LiDAR, 2D/3D boxes, 16-bit instance masks, trajectories and per-pixel source guardrails, independently readback-verified before ZIP download.
- **Drive** with a keyboard, touch controls or a planner. Vehicle motion changes subsequent camera and geometric LiDAR observations, with rigid 6-DoF chassis pitch/roll coupled into sensor extrinsics.
- **Arrange traffic** with [conditional events](docs/traffic-events.md), a [reference path and IDM following](docs/traffic-motion.md). Compare a heading adjustment with continuous path following.
- **Review repairs** using two self-contained synthetic examples. Open the [repair viewer](docs/repair-archive.md) from the library to compare withheld views and inspect pixel sources.
- **Inspect** trajectories, gaps, contact triangles and oriented surfels. Move the camera independently, trace a pixel into 3D, compare projections across two cameras or export a textured single-sided GLB.
- **Compare worlds** using fixed parameters and pinned versions. The report distinguishes completed trials, interruptions and unsupported starts.
- **Review evidence** from held-out images, depth, sensor deliveries and commands. An event may still fire on a misregistered road. Geometry needs its own checks.
- **Take a comparison offline** in a single HTML file with both physical timelines, a matched camera pair at one instant, available evidence and optional 3D geometry.

With the optional [Zürich lakeshore package](docs/district.md), inspect 7.03 km of connected city roads. Switch between the aerial mesh and interpreted streets, check the geometry and take over from a replay. The municipal assets stay local. For a reproducible offline build from prepared inputs see [district construction](docs/district-build.md).

## Quickstart

Generate three sample worlds locally without recorded data or trained weights. Every built-in simulation camera uses the [GPU runtime](docs/gpu-camera.md). Use Linux x86-64, Python 3.10, CMake 3.24+, Ninja, Clang 18, Git, Node.js, npm, an NVIDIA GPU, the CUDA Toolkit including nvJPEG, EGL and OpenGL 4.5 development headers, and a WebGL 2 browser. Initial setup fetches dependencies and the pinned PhysX source.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt pybind11==3.1.0
export ROADWORLD_PYTHON="$PWD/.venv/bin/python"
python -m tools.build_vision
ROADWORLD_PHYSX_JOBS=2 ./tools/build_physx.sh
npm ci --prefix web/preview
npm run build --prefix web/preview
./studio.sh --lab --port 8930
```

Open the [local library](http://127.0.0.1:8930/). The first start builds geometry, calibrated images and held-out checks. Use `--sample` to build only the two fast road fixtures. Put `--lab` or `--sample` first on the command line.

| First visit | Action in the Chinese interface | What to inspect |
|---|---|---|
| Arch bridge · 海湾廊桥 | 错位对照 | Shift only the reconstruction camera by 1 m and compare colour and depth at the same reference pixels |
| Arch bridge · 海湾廊桥 | 路面范围 → [原图标线](docs/studio.md#原图标线) | Mark original camera pixels, inspect held-out error and locate a vehicle crossing in an existing experiment |
| Arch bridge · 海湾廊桥 | 探索空间 → 取景 → 三维取景 | Inspect visible triangles in 表面, or trace the same point in another view using 双机位 |
| Arch bridge · 海湾廊桥 | 三维取景 → [原始点](docs/studio.md#原始点对照) → 定位分歧 | Trace a depth disagreement to an original input point. Toggle the two possible depths and export the unchanged observation alongside the comparison |
| Test range · 坡道试验场 | 场景编排 → 运行对照 | A trigger at about 4.94 s versus the early-braking state at that instant. Change lateral offset to +3.5 m to find a coverage gap |
| Curved bridge · 弧形高架 | 沿参考轨迹 or 沿起点航向 | Compare following the reference with continuing on the initial heading |
| Test range · 坡道试验场 | 观测对照 → 扫描制动 → 制动依据 | Inspect scan delivery, the first brake request, actuation and the no-lead control |
| Arch bridge · 海湾廊桥 | 观测对照 → 控制器输入 → 亮度探针 | Replace only the JPEG or withhold a scan. Trace commands, motion and later observations. [Run a trusted controller](docs/studio.md#控制器输入) from the CLI |
| Library | 接入世界 → 设计道路 | Adjust curvature, grade and width, inspect the starting pose, then take the new world into the editor |

Install trusted local packages under `assets/generated/worlds/<id>/`. Use `./studio.sh --port 8930` for this library and the optional installed `assets/waymo002-v1` primary. Use `ROADWORLD_LIBRARY=/path/to/worlds ./studio.sh --port 8930` for a standalone collection. Restart after changing assets.

```bash
# In the activated environment. The output directory must be new.
python tools/build_point_world.py --id my-road --npz /path/to/road.npz
python tools/verify_world.py --world assets/generated/worlds/my-road --out .artifacts/my-road-pair
```

Supply finite metric `points[N,3]` and a ground-level `route[M,3]` in one right-handed world frame. Optional `rgb[N,3]` uses uint8. Optional `check_points[K,3]` are for evaluation. Use `--synthetic` for generated input. The [Studio guide](docs/studio.md) covers PLY sequences, calibrated cameras, Gaussian registration and report formats.

Once the fixtures exist, a numerical sweep can also run locally without any server, renderer or browser. It retains both attempts, including incomplete trajectories. Exit 2 indicates identical runs with at least one interrupted or unsupported case. See the [verification guide](docs/verification.md).

```bash
out=$(mktemp -d)
python tools/verify_transfer.py --library assets/generated/examples --out "$out/comparison"
```

In the cross-world dialog, select **三维复盘** to generate a standalone 3D study. Run the current column or compare both paths and both sides. Pick a cell to inspect the last measured sample, synchronize the two driving policies or download the plan to run again. The [study guide](docs/studio.md#跨世界三维复盘) covers independent playback and command-line verification.

## System Architecture

A Roadworld experiment holds a world version and its starting state fixed, changes a driving decision and checks when the trajectories first differ. A different experiment shifts the map to check whether the spatial evidence detects a registration error. The two controls answer different questions.

<p align="center">
  <a href="docs/architecture.png"><img src="docs/architecture.png" alt="Roadworld loop from versioned road layers through GPU images, LiDAR, controller and vehicle dynamics to replay and independent checks" width="100%"></a>
</p>
<p align="center">
  <a href="docs/architecture.svg">Editable SVG</a> · <a href="docs/architecture.png">Full resolution</a> · <a href="docs/architecture.zh-CN.png">中文图</a>
</p>

| Layer | Inputs and outputs | What to check |
|---|---|---|
| World | Calibrated images, metric points and routes, survey meshes or procedural roads | Version and coordinate frame, contact domain, visible geometry and source coverage |
| Actors | Vehicle geometry and fitted appearance, initial state and motion rules | Which parts have measurements, which behaviors can react to the ego vehicle |
| Runtime | GPU camera, geometric LiDAR and vehicle bus → controller → delayed actuation → next state | Capture and delivery time, command history, actual motion |
| Evidence | Shared history, trajectory forks, paired views, cross-world and mirrored trials | Repeatability, held-out residuals, missing observations and interrupted runs |

**Worlds and actors.** The local right-handed frame uses metres with +X forward, +Y left and +Z up. A tire contact query uses the supported road triangles. A camera uses a separately selected appearance and depth provider. The scan intersects visible surfaces and moving geometry at individual beam times. A fitted color sample alone cannot extend any of these geometric domains.

**Execution.** Select the renderer, simulator and control source at startup with `--components`. The built-in [task cameras](docs/gpu-camera.md) use NVIDIA GPUs. Static SG and StreetCrafter checkpoints render through gsplat. Wall-clock measurements stay separate from the simulation trace. The default dynamics model is PhysX Vehicle2. The optional Chrono adapter represents a different vehicle. Browser exploration and offline Cycles renders are outside the task camera path.

**Clock.** [Session](roadworld/runtime.py) advances physics every 10 ms. The ordinary control step is 50 ms and the synchronous step is 100 ms. A command incurs a 30 ms delay from availability. The camera and LiDAR each sample at 10 Hz. Camera exposure and delivery take 20 ms each in simulation time. LiDAR delivery follows the end of a scan by 30 ms.

**Reproduction.** See the [scenario and feedback workflows](docs/lab-workflows.md), [architecture review](docs/architecture-review.md) and [verification guide](docs/verification.md). The OpenX example, independent esminiLib tests and native scenarios use their own distance and timing definitions.

---

## Optional captured Gaussian environment

### 1. External assets for the Waymo 002 adapter

The Git checkout **does not** include Waymo Open Dataset files, trained 3DGS checkpoints, road packages, or third-party binary releases. Before launching the default Waymo `002` stack, prepare:

| Asset | Expected Local Path (Default) | Notes |
|---|---|---|
| Trained 3DGS checkpoint | Declared in `assets/waymo002-v1/manifest.json` (or `--checkpoint <path>`) | Pretrained `Street Gaussians` Waymo `002` model (`iteration_50000.pth`); no StreetCrafter training or off-track distillation is run here. |
| Converted Waymo `002` drive | `$STREET_GAUSSIANS_ROOT/data/waymo/training/002/` | Only required when rebuilding `assets/waymo002-v1/` via `tools/build_scene.py`. Raw Waymo TFRecords are not assumed. |
| Versioned road package | `assets/waymo002-v1/` | Generated by `tools/build_scene.py`; verified at startup against `manifest.json` SHA-256 digests (`derived_sha256` and default checkpoint). |
| Official `esmini v3.12.1` Linux demo *(optional)* | `.deps/esmini-3.12.1/` (or `--esmini <dir>`) | Only required for standalone `esminiLib + PhysX` cut-in verification; `libesminiLib.so` SHA-256 is verified for C ABI safety. |

### 2. Install & Build

Install the [gsplat environment](environment-gsplat.yml) for Gaussian worlds, then build the GPU module with that Python. The original SC environment remains available for recorded-actor diagnostics. See [GPU cameras](docs/gpu-camera.md) for build and timing details.

```bash
conda env create -p "$PWD/.deps/gsplat-env" -f environment-gsplat.yml
export ROADWORLD_PYTHON="$PWD/.deps/gsplat-env/bin/python"
"$ROADWORLD_PYTHON" -m tools.build_vision
# Optional for upstream SC diagnostics only
# ./tools/setup_sc.sh

# Build native NVIDIA PhysX 5.6.1 Vehicle2 binding (.deps/roadworld-physx-build/libroadworld_physx.so)
./tools/build_physx.sh
```

<details>
<summary>Environment variables & optional road package rebuild</summary>

- `ROADWORLD_SC_ENV`: override Conda prefix (default `.deps/sc-env`).
- `ROADWORLD_SC_ROOT`: point to an existing `zju3dv/street_crafter` checkout pinned at `8f365f6a53e49a7afc645fa4847a8aad59c5fc9c`.
- `ROADWORLD_PYTHON`: override Python executable used by `./drive.sh`.
- `ROADWORLD_PHYSX_LIB`: override path to `libroadworld_physx.so`.
- `ROADWORLD_CPUSET` (or `.runtime/cpuset`): optional CPU affinity applied by `tools/sc_runtime_env.sh`.

To rebuild `assets/waymo002-v1/` from a local `Street Gaussians` conversion and training output:

```bash
./.deps/sc-env/bin/python tools/build_scene.py \
  --source "$STREET_GAUSSIANS_ROOT/data/waymo/training/002" \
  --training "$STREET_GAUSSIANS_ROOT/output/waymo_full_exp/waymo_train_002" \
  --output assets/waymo002-v1
```

</details>

### 3. Launch Driving Cockpit

Start the local HTTP service on `127.0.0.1:8927`:

```bash
./drive.sh
```

Wait until all subsystems report ready (`True None`):

```bash
curl -fsS http://127.0.0.1:8927/api/status \
  | python3 -c 'import json,sys; s=json.load(sys.stdin); print(s["ready"], s["error"])'
```

Open **[http://127.0.0.1:8927/?mode=sync](http://127.0.0.1:8927/?mode=sync)** for `10 Hz` synchronous driving (or `http://127.0.0.1:8927/` for the default cockpit view, where the simulation settings switch between batched, synchronous, and asynchronous modes).

- **Controls**: `W` / `↑` throttle, `S` / `↓` brake, `A` / `D` or `←` / `→` steer (Web UI cap `±0.5 rad`; protocol limit `±30°`), `G` toggle `D`/`R` gear, `Space` pause/resume, `R` reset, `V` switch camera (`cockpit` front-facing / `chase` follow). Touch pedals are available on narrow screens.
- **Paused view switching**: Resume with `Space` before driving. Switching camera views while paused advances 1–2 neutral control ticks to expose a fresh frame from the target view, then returns to pause.
- **Camera resolution**: Defaults to the calibrated Waymo `002` `FRONT` camera (`1920 × 1280`). Pass `./drive.sh --camera-width 768` to scale render width proportionally (valid range `96–3840`).
- **Built-in scenarios**:
  - `straight`: kinematic lead vehicle travels along the reference lane at `2 m/s`.
  - `collision`: stationary lead vehicle placed `9.0 m` ahead; accelerating triggers PhysX rigid chassis collision events, while early braking stops short. Leaving the valid contact surface terminates with `outside_contact_domain` (`R` to reset).
  - `branch`: applies a preset steering input (`-0.08 rad`) after tick 40 when no manual/external control overrides it.
  - `solo`: ego vehicle only (`actors = ()`).

---

## Captured Road Package & Sensor Timing

### Asset Split (`assets/waymo002-v1/`)

| Subsystem | Asset File(s) | Alignment & Representation | Scope / Calibration Boundary |
|---|---|---|---|
| **3DGS Visual Background** | `iteration_50000.pth` + `calibration.json` | Loaded directly by `roadworld/gpu/checkpoint.py` via gsplat; `world_from_gaussian` & `ego_from_camera` in `road_world`. Sky cubemap converts SG linear RGB to SC logits at load time (`--camera-config` supports `"checkpoint_format": "street_crafter"` for native SC logits). | Trained on frames `[0, 198]`; static background + sky only (`recorded_actors: "disabled"`). No StreetCrafter training or off-track distillation. Dynamic vehicles are depth-composited by `roadworld/gpu/vehicles.py` and CUDA. |
| **Physical Contact Surface** | `contact_mesh.npz` + `coverage.npz` | Piecewise-planar triangle mesh & height/normal lookup grid fitted from frames `0..80` (excluding holdout `[10..70]` and tracked dynamic boxes). `material_ids`: `0` asphalt, `1` steep right-edge curb, `2` right shoulder. | Valid domain `X ∈ [4.0, 96.0] m`, `Y ∈ [-3.05, 8.25] m`; right shoulder for `x > 55 m` is excluded. Road friction is unmeasured (`material_friction_measurement: null`). |
| **Geometric LiDAR Surface** | `visible_surface.npz` | `250,321` voxel-fitted surfels (`0.20 m` spacing) intersected via Numba BVH (`roadworld/lidar.py`) together with the front actor proxy mesh. | **Uncalibrated geometry preview** (`hardware_calibrated: false`). Virtual beam schedule; misses report `unknown_coverage` or `outside_valid_domain` rather than measured no-return truth. |

### Virtual Clock & Execution Modes

All simulation timestamps are measured in simulation seconds from run start (`run_id`).

- **Fixed substeps & delays**: Physics substep `10 ms`; actuator delay `30 ms`; camera `10 Hz` (`100 ms` period, `20 ms` global midpoint exposure, `20 ms` delivery delay); geometric LiDAR `10 Hz` (`100 ms` scan duration, `30 ms` delivery delay).
- **10 Hz Synchronous Mode (`synchronous_mode: true` / `/?mode=sync`)**: Primary closed-loop evaluation mode. Each `POST /api/sessions/{id}/advance` executes exactly one `100 ms` tick (`10 × 10 ms` physics substeps), triggers camera rendering on the `10 Hz` clock, and returns the sampled camera observation header and timestamps before the caller submits the next control.
- **Batched Default HTTP Mode (default `POST /api/sessions` when neither mode flag is set)**: Steps in `50 ms` ticks (`5 × 10 ms` substeps) and accepts `steps ∈ [1, 40]` per `/advance` (with optional `observations: "latest"` to skip intermediate unrecorded frames).
- **Asynchronous Mode (`asynchronous_mode: true` / `/?mode=async`)**: Background thread advances at `50 ms` ticks targeting wall-clock real time (slowing down if rendering exceeds real time). Clients submit control or `paused` via `POST /api/sessions/{id}/control` and poll `GET /api/sessions/{id}`.
- **Trace Retention Window**: Exported `roadworld.trace.v1` JSON retains a rolling window of approximately **60 simulation seconds**; check `retention` / `trace_retention` fields for completeness.

---

## Pluggable Components & Protocol v1

The defaults are `physx` and `manual`. A point package uses `points` or `projective` if matching calibrated imagery is present. Raw Gaussian packages retain the `streetcrafter` provider name for direct gsplat inference. Fitted layers use `layered`. Override any slot with `--components components.json`. Only trusted local startup configuration can name a Python factory. Read `/api/status?world=<id>` for the active providers.

```json
{
  "control_source": { "provider": "external" }
}
```

```bash
./drive.sh --components components.json
```

### Component Matrix & Factory Contracts

| Role | Default Built-in | Built-in / Repository Alternatives | Factory Interface (`roadworld.protocol` v1) |
|---|---|---|---|
| `renderer` | `points` / `projective` / `streetcrafter` / `layered` / `scenery` / `district` with GPU output | `roadworld.mesh_camera:open_camera` (`Pyrender` headless EGL/OSMesa rendering `contact_mesh.npz` directly for geometry-only closed-loop comparison) | `factory(package, manifest, calibration, *, checkpoint=None, **options) -> (camera, asset_status)`. Camera exposes `width`, `height`, `K`, and `draw(world_from_ego, sample_time_s, *, world_from_camera=None) -> CameraFrame` (`uint8` RGB, metric optical depth `depth_z_m`, `alpha`, pose, timestamp). Dynamic vehicle compositing and JPEG encoding stay unified in `roadworld/engines.py`. |
| `simulator` | `physx` (`NVIDIA PhysX 5 Vehicle2` + rigid obstacle boxes + reverse gear) | `roadworld.chrono_adapter:ChronoSimulator` (`Project Chrono` `HMMWV_Full`, rigid tires, Bullet collision, `1 ms` internal step inside `10 ms` platform step, isolated Python 3.12 subprocess; forward only) | `factory(vertices, triangles, spawn, yaw, *, actors, **options) -> sim`. Exposes `state() -> WorldState`, `step(control: VehicleControl, dt_s) -> WorldState`, `set_actor_target(actor_id, position, yaw)`, `close()`, and optional `supports_reverse`. Fresh instance per session/reset. |
| `control_source` | `manual` (Web cockpit keyboard/touch) | `external` (independent process over synchronous HTTP `/advance`) or custom `module:factory` in-process planner | In-process: `factory(**options) -> plan(observation)`. Invoked on the next control tick after each delivered camera frame with `run_id`, `tick`, `time_s`, `vehicle` (with `bus`), `camera` (`stamp`, `jpeg`), and latest delivered `lidar` (nullable); returns `VehicleControl` or dict. External: create a `synchronous_mode: true` session, call `/advance` once without `control` for the initial frame, then step with `run_id`, `expected_tick`, and `control`. |

### Protocol v1 Summary (`roadworld/protocol.py`)

Interface boundaries draw conceptual inspiration from [CARLA](https://carla.readthedocs.io/en/latest/python_api/) (world snapshot, sensors, vehicle control), [ASAM OSI](https://www.asam.net/static_downloads/ASAM_OSI_reference-documentation_v3.5.0/structosi3_1_1SensorData.html) (separation of measurement time and data availability time), and [aiSim](https://aimotive.com/en/aisim-specifications) (external renderer, dynamics, and sensor boundaries), implemented with this repository's Python and HTTP schemas:

- **World State**: `WorldState(vehicle, actors)` in right-handed metric `road_world` (`+X` forward, `+Y` left, `+Z` up) with body-to-world XYZW unit quaternions. `vehicle.bus` standardizes `speed_mps`, `longitudinal_speed_mps`, `yaw_rate_rad_s`, `front_steer_rad`, and `gear` (`forward` / `reverse`). Wheels follow `[FL, FR, RL, RR]` ordering; `chassis_contacts` map obstacle collisions to platform `actor_id` (`null` for road contact).
- **Sensor Observations**: Pre-compositing `CameraFrame` carries RGB8, metric optical depth Z (`+X` right, `+Y` down, `+Z` forward), and alpha. Over HTTP, cameras deliver JPEG plus intrinsics, pose, `sensor_id`, `sequence`, `sample_start_s`, `sample_end_s`, and `delivery_time_s`; geometric LiDAR delivers world-coordinate JSON with the same timestamp header.
- **Control**: `VehicleControl(steering_rad, throttle, brake, gear)` with positive-left steering in radians and pedals in `[0, 1]`. Both HTTP and in-process controllers pass through the same validator and actuation timing log.

### Backend Comparison (`tools/compare_backends.py`)

<details>
<summary>Setup & usage for Pyrender mesh camera, Project Chrono HMMWV, and cross-backend comparison</summary>

- **Pyrender mesh renderer**: Install `pyrender` and `trimesh` in an isolated environment, export `PYOPENGL_PLATFORM=egl` (or `osmesa`), and configure `"renderer": { "provider": "roadworld.mesh_camera:open_camera" }` (omit `--checkpoint`).
- **Project Chrono simulator**: Install a Python 3.12 environment with the Vehicle module (e.g., `projectchrono::pychrono=9.0.1=py312hf1de3a3_6463`), then configure `"simulator": { "provider": "roadworld.chrono_adapter:ChronoSimulator", "options": { "python": "/path/to/chrono-py312/bin/python" } }` (pass `sdk_prefix` if using a manually unpacked SDK). Chrono loads the same road mesh as a `RigidTerrain` with a chassis box matching the reference vehicle dimensions while filtering self-wheel contacts.
- **Side-by-side comparison** (run each service on the same road package and `--camera-width`):

```bash
python -m tools.compare_backends \
  --baseline http://127.0.0.1:8927 \
  --renderer http://127.0.0.1:8928 \
  --simulator http://127.0.0.1:8929 \
  --out .artifacts/backend-comparison
```

> Note: `ChronoSimulator` (`HMMWV_Full`) and `PhysXSimulator` use different reference vehicle models; trajectory differences cannot be attributed to the physics solver alone.

</details>

---

## Spatial and Gaussian inspection

Open 探索空间 from the library. WebGL 2 reads versioned points, finite oriented surfels and contact triangles. Pick a surfel to inspect its original support count, normal and radius. A mesh click queries simulation ground height. 自由漫游 renders the world's own static camera. Select pixels to export the observation and a 3D measurement.

For Gaussian worlds, use the npm build above, then export a matching Spark preview from an installed StreetCrafter environment. The following example keeps the optional GLB exporter dependency separate.

```bash
./.deps/sc-env/bin/python -m pip install --target .runtime/preview-python --no-deps 'trimesh==4.8.3'
PYTHONPATH="$PWD/.runtime/preview-python" ./.deps/sc-env/bin/python -m tools.build_preview --versioned --road assets/waymo002-v1
./studio.sh --port 8930
```

The exporter writes `web/preview/data/<road digest>/`. Studio checks the road, mesh, rigid transform, weights and sky encoding. Spark and the full Gaussian PLY load on demand for 3DGS or overlay inspection. The Waymo 002 PLY is about 147 MiB. Off-trajectory views can contain gaps.

---

## Camera Recording & Reverse Gear

- **Camera Recording**: Select `cockpit` or `chase` view, start a task with camera recording enabled from the cockpit menu, and finish with save/download. The camera view stays locked during an active recording; paused periods without new simulation samples do not write duplicate frames. Frames are written asynchronously to `.artifacts/recordings/<recording-id>/` (overridable via `--recordings-dir`) as raw JPEGs, per-frame pose/timestamp `frames.jsonl`, and `manifest.json`, and become downloadable as a ZIP archive once finalized. If the server process is killed abruptly, already flushed JPEGs and `frames.jsonl` remain recoverable on disk.
- **Reverse Gear**: Press `G` to toggle `D`/`R` and `W`/`↑` to apply throttle (`S`/`↓` remains brake; gear shifts decelerate before reversing direction). Reverse requires building `libroadworld_physx.so` from the current `native/physics/vehicle.cpp` source (`supports_reverse: true`; `ChronoSimulator` currently supports forward gear only).

---

## Scenario Editing & Validation Scopes

The editor opens a side-vehicle cut-in by default. Use projected centre separation or station difference along a reference path. 驾驶台运行 sends the scenario to the selected world. Paired experiments use their own sessions. A registered replay can use rear-axle distance and a displaced road as a geometry control.

### 1. Lead braking and OpenX

The [braking editor](http://127.0.0.1:8930/scenario-editor/?scene=brake) places two vehicles on supported ground in the selected world. Set initial speed, braking time, deceleration and duration. Keep a version-scoped draft, run `scenario="editor"` and export `roadworld.trace.v1`.

Exchange covers a two-vehicle linear braking subset of OpenSCENARIO 1.0. The OpenDRIVE 1.7 reference is a schematic corridor. Contact uses the selected package mesh. Surveyed lane and curb topology require independent inputs.

### 2. Standalone `esminiLib + PhysX` Side-Vehicle Cut-In Contrast

This standalone verification path couples `esminiLib v3.12.1` (kinematic NPC lane-change orchestration) with `NVIDIA PhysX 5 Vehicle2` (host ego dynamics) on the official **`e6mini.xodr`** map—completely independent of `assets/waymo002-v1/`, `Session`, and 3DGS rendering.

- **Map & clock scope**: Generates a test contact strip directly by sampling lane elevation and crossfall from `e6mini.xodr`, and steps `EsminiRuntime` and `PhysXSimulator` lockstep at `FIXED_DT = 0.01 s` (`10 ms`).
- **Paired contrast**: Reproduces the upstream time-headway fixture, then derives a distance-triggered cut-in (`RelativeDistanceCondition`) and runs two paired trajectories: **Normal Approach** (cut-in triggers and NPC merges into ego's lane) vs **Early Brake** (ego brakes early so gap stays above threshold and cut-in does not trigger).
- **CLI & Web UI**:
  1. Extract the official [esmini v3.12.1 Linux demo](https://github.com/esmini/esmini/releases/tag/v3.12.1) to `.deps/esmini-3.12.1/` (or pass `--esmini <dir>`).
  2. Run the headless verification script (writes per-step CSVs, derived `.xosc`, and `summary.json` under `.artifacts/esmini-cutin/`):

```bash
./.deps/sc-env/bin/python tools/verify_esmini_cutin.py
```

  3. Or open **[http://127.0.0.1:8927/scenario-editor/cutin.html](http://127.0.0.1:8927/scenario-editor/cutin.html)** to edit lanes, road stations `s`, NPC speed, trigger distance, early-brake time, and duration on the `e6mini` road coordinates, then compare both trajectories and jump directly to the trigger frame.

---

## Verification Commands & Known Boundaries

For a running GPU lab, use `python -m pytest -q tests`, `node --test tests/*.cjs` and `python tools/verify_studio.py --url http://127.0.0.1:8930 --out .artifacts/studio-check`. Install pytest, Playwright and Google Chrome separately for testing. `tools/verify_transfer.py` can re-run a saved multi-world manifest against localhost. See [verification notes](docs/verification.md) for incomplete results and negative controls.

The following commands exercise the captured Gaussian and esmini environments.

Run the following commands from the repository root (if your machine uses CPU affinity in `.runtime/cpuset`, keep the same cpuset when running `pytest` and `tools/verify_drive.py`):

```bash
# Unit and protocol tests
./.deps/sc-env/bin/python -m pytest

# Geometric LiDAR check against held-out same-drive Waymo 002 returns [10..70]
./.deps/sc-env/bin/python tools/lidar_verify.py assets/waymo002-v1

# StreetCrafter single-camera smoke test (pose shift, chase pose, repeatability)
./.deps/sc-env/bin/python -m tools.camera_smoke \
  --scene assets/waymo002-v1 \
  --checkpoint "$STREET_GAUSSIANS_ROOT/output/waymo_full_exp/waymo_train_002/trained_model/iteration_50000.pth" \
  --output .deps/camera-smoke

# Live HTTP closed-loop & timing contract verification (requires ./drive.sh running)
./.deps/sc-env/bin/python tools/verify_drive.py --url http://127.0.0.1:8927

# Standalone esminiLib + PhysX cut-in contrast (requires .deps/esmini-3.12.1/)
./.deps/sc-env/bin/python tools/verify_esmini_cutin.py
```

### Known Boundaries

- **Off-trajectory rendering & untrained views**: The default Waymo `002` checkpoint is trained on capture frames `[0, 198]` without StreetCrafter diffusion training or off-track distillation. Large yaw deviations and chase views can exhibit holes or blur; no independent off-trajectory ground-truth drive has been validated.
- **Fitted geometry & uncalibrated sensors**: Both the PhysX contact mesh and LiDAR surfels are fitted from converted Waymo `002` point clouds (source segment ID `segment-1005081002024129653_5313_150_5333_150_with_camera_labels` from the Street Gaussians conversion split; raw TFRecords are not verified here). `tools/lidar_verify.py` evaluates against same-drive held-out frames `[10..70]` without per-beam raw timestamps, calibrated intensity, or measured empty-return ground truth.
- **Uncalibrated vehicle dynamics**: Road surface friction (`null`) and PhysX/Chrono vehicle parameters are simulation defaults, and lead/cut-in actors follow kinematic trajectories; results are software-in-the-loop simulation outputs rather than calibrated real-vehicle dynamics or crash tests.

---

## Upstream Dependencies & Asset Terms

- **StreetCrafter**: Installed separately by `tools/setup_sc.sh` from [zju3dv/street_crafter](https://github.com/zju3dv/street_crafter) under its upstream [non-commercial research/academic license](https://github.com/zju3dv/street_crafter/blob/main/LICENSE).
- **Street Gaussians & Waymo Open Dataset**: Default Waymo `002` checkpoint format and converted drive follow [zju3dv/street_gaussians](https://github.com/zju3dv/street_gaussians) and remain governed by upstream Waymo Open Dataset terms. Neither raw data nor weights are distributed in this repository.
- **Physics, Scenario & Rendering Ecosystem**: [NVIDIA PhysX 5](https://github.com/NVIDIA-Omniverse/PhysX) (`107.3-physx-5.6.1`), [Project Chrono](https://projectchrono.org/) (optional), [esmini](https://github.com/esmini/esmini) (`v3.12.1`, optional), [scenariogeneration](https://github.com/pyoscx/scenariogeneration) (`0.16.3`), [gsplat](https://github.com/nerfstudio-project/gsplat) (`1.4.0`), [nvdiffrast](https://github.com/NVlabs/nvdiffrast) (`0.4.0`), and [Pyrender](https://github.com/mmatl/pyrender) (optional).
