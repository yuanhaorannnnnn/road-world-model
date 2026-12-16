<div align="center">

# Road World Model

**From visual fidelity of captured roads to contact-capable, closed-loop physical fidelity**

[English](README.md) · [简体中文](README_zh.md) · [Roadmap](ROADMAP.md) · [Architecture](#system-architecture) · [Quickstart](#quickstart) · [Pluggable Backends](#pluggable-components--protocol-v1) · [Scenarios](#scenario-editing--validation-scopes)

</div>

**Road World Model** is a closed-loop driving simulation prototype built from real-world captured road data (currently verified on a converted **Waymo 002** sequence). Rather than treating neural rendering as an open-loop replay, the runtime splits the same captured drive into aligned **3D Gaussian Splatting (3DGS) visual assets** and **physical contact/LiDAR geometry** in a shared metric coordinate frame (`road_world`), then couples a replaceable **Renderer**, **Simulator** (vehicle dynamics, rigid collision, and optional scenario orchestration), and **Planner / Control Source** around a deterministic simulation clock.

- **Aligned visual and physical representations**: Loads an existing `Street Gaussians` Waymo `002` checkpoint (`iteration_50000.pth`) through the official `StreetCrafter` native renderer for novel-view RGB, metric depth, and sky synthesis, while driving an `NVIDIA PhysX 5 Vehicle2` reference vehicle over a LiDAR-fitted road and curb contact mesh with rigid chassis obstacle collision.
- **Pluggable backends on the same road package**: Swaps the renderer (`Pyrender` contact-mesh camera), dynamics simulator (`Project Chrono` HMMWV in an isolated Python 3.12 process), or control source (manual cockpit, in-process Python factory, or external synchronous HTTP planner) through `--components` without changing the road package or observation contracts.
- **Scenario editing with explicit validation boundaries**: Provides a top-down lead-vehicle braking editor on the captured Waymo contact mesh (with OpenSCENARIO 1.0 `.xosc` / schematic OpenDRIVE 1.7 `.xodr` exchange) alongside a separate `esminiLib + PhysX` cut-in contrast runner on the official `e6mini.xodr` road.

---

## System Architecture

<p align="center">
  <img src="docs/architecture.png" alt="Road World Model Closed-Loop Architecture" width="100%">
</p>
<p align="center">
  <em>Vector source: <a href="docs/architecture.svg">docs/architecture.svg</a> · High-resolution export: <a href="docs/architecture.png">docs/architecture.png</a></em>
</p>

**(a) Captured road asset split (`tools/build_scene.py` → `assets/waymo002-v1/`).** A single converted Waymo `002` drive is split into aligned metric assets in the right-handed `road_world` frame (`+X` forward, `+Y` left, `+Z` up): static background 3DGS weights (`iteration_50000.pth`) and camera calibration (`calibration.json`) feed the visual renderer, while point-cloud-fitted `contact_mesh.npz` / `coverage.npz` feed physical tire–road contact and `visible_surface.npz` (250,321 surfels) feeds geometric BVH LiDAR raycasting.

**(b) Three pluggable runtime slots (`roadworld/components.py`).** Startup JSON (`--components`) selects `renderer`, `simulator`, and `control_source` independently against `roadworld.protocol` v1 contracts. The default stack runs `streetcrafter`, `physx`, and `manual`; `Pyrender` (`roadworld.mesh_camera:open_camera`) and `Project Chrono` (`roadworld.chrono_adapter:ChronoSimulator`) serve as drop-in alternatives on the same road package, and third-party planners connect through either an in-process `plan(observation)` factory or the `external` synchronous HTTP interface.

**(c) Closed-loop timing (`roadworld/runtime.py`).** Each loop follows **Sensor Observations → Vehicle Control → World State & Unified Tick → Next-Frame Observation**. Physics integrates at a fixed `10 ms` substep (`PHYSICS_MS = 10`), actuation commands enter a `30 ms` delay queue, and both camera (`20 ms` exposure + `20 ms` delivery) and geometric LiDAR (`30 ms` delivery) sample at `10 Hz` in simulation time. In **10 Hz synchronous mode** (`synchronous_mode: true` / `/?mode=sync`), each `POST /api/sessions/{id}/advance` executes one `100 ms` tick (`10 × 10 ms` substeps) and returns the newly sampled camera observation before waiting for the next control step.

**(d) Separated scenario scopes.** Lead-vehicle braking editing (`web/scenario-editor/`) runs inside the main Waymo `Session` on the measured contact mesh. Side-vehicle cut-in verification (`tools/verify_esmini_cutin.py`, `/scenario-editor/cutin.html`) runs on a separate test contact strip sampled from official `e6mini.xodr`, stepping `esminiLib` and `PhysXSimulator` directly at `10 ms` (`FIXED_DT = 0.01 s`) without the Waymo `Session` or 3DGS renderer.

---

## Quickstart

### 1. Required External Assets (Not Bundled)

The Git checkout **does not** include Waymo Open Dataset files, trained 3DGS checkpoints, road packages, or third-party binary releases. Before launching the default Waymo `002` stack, prepare:

| Asset | Expected Local Path (Default) | Notes |
|---|---|---|
| Trained 3DGS checkpoint | Declared in `assets/waymo002-v1/manifest.json` (or `--checkpoint <path>`) | Pretrained `Street Gaussians` Waymo `002` model (`iteration_50000.pth`); no StreetCrafter training or off-track distillation is run here. |
| Converted Waymo `002` drive | `$STREET_GAUSSIANS_ROOT/data/waymo/training/002/` | Only required when rebuilding `assets/waymo002-v1/` via `tools/build_scene.py`. Raw Waymo TFRecords are not assumed. |
| Versioned road package | `assets/waymo002-v1/` | Generated by `tools/build_scene.py`; verified at startup against `manifest.json` SHA-256 digests (`derived_sha256` and default checkpoint). |
| Official `esmini v3.12.1` Linux demo *(optional)* | `.deps/esmini-3.12.1/` (or `--esmini <dir>`) | Only required for standalone `esminiLib + PhysX` cut-in verification; `libesminiLib.so` SHA-256 is verified for C ABI safety. |

### 2. Install & Build

Requires Linux `x86_64`, Conda, an NVIDIA GPU with CUDA 11.8-compatible driver, and `cmake` / `ninja` / `clang-18` / `clang++-18` for native PhysX.

```bash
# 1. Install pinned StreetCrafter inference environment into .deps/sc-env
./tools/setup_sc.sh

# 2. Build native NVIDIA PhysX 5.6.1 Vehicle2 binding (.deps/roadworld-physx-build/libroadworld_physx.so)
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

Open **[http://127.0.0.1:8927/?mode=sync](http://127.0.0.1:8927/?mode=sync)** for `10 Hz` synchronous driving (or `http://127.0.0.1:8927/` for the default cockpit view, where the topbar selector switches between batched, synchronous, and asynchronous modes).

- **Controls**: `W` / `↑` throttle, `S` / `↓` brake, `A` / `D` or `←` / `→` steer (Web UI cap `±0.5 rad`; protocol limit `±30°`), `G` toggle `D`/`R` gear, `Space` pause/resume, `R` reset, `V` switch camera (`cockpit` front-facing / `chase` follow). Touch pedals are available on narrow screens.
- **Paused view switching**: Resume with `Space` before driving. Switching camera views while paused advances 1–2 neutral control ticks to expose a fresh frame from the target view, then returns to pause.
- **Camera resolution**: Defaults to the calibrated Waymo `002` `FRONT` camera (`1920 × 1280`). Pass `./drive.sh --camera-width 768` to scale render width proportionally (valid range `96–1920`).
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
| **3DGS Visual Background** | `iteration_50000.pth` + `calibration.json` | Loaded by native `StreetGaussianModel` (`roadworld/sc_scene.py`); `world_from_gaussian` & `ego_from_camera` in `road_world`. Sky cubemap converts SG linear RGB to SC logits at load time (`--camera-config` supports `"checkpoint_format": "street_crafter"` for native SC logits). | Trained on frames `[0, 198]`; static background + sky only (`recorded_actors: "disabled"`). No StreetCrafter training or off-track distillation. Dynamic ego/front meshes are depth-composited in `roadworld/composite.py`. |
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

Without `--components`, the service loads `streetcrafter`, `physx`, and `manual`. Passing `--components components.json` selects any subset independently; `/api/status` reports the active providers. Custom providers use `python_module:factory` installed in the service environment and may pass keyword `options`.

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
| `renderer` | `streetcrafter` (`StreetGaussianRenderer` + `composite.py`) | `roadworld.mesh_camera:open_camera` (`Pyrender` headless EGL/OSMesa rendering `contact_mesh.npz` directly for geometry-only closed-loop comparison) | `factory(package, manifest, calibration, *, checkpoint=None, **options) -> (camera, asset_status)`. Camera exposes `width`, `height`, `K`, and `draw(world_from_ego, sample_time_s, *, world_from_camera=None) -> CameraFrame` (`uint8` RGB, metric optical depth `depth_z_m`, `alpha`, pose, timestamp). Dynamic vehicle compositing and JPEG encoding stay unified in `roadworld/engines.py`. |
| `simulator` | `physx` (`NVIDIA PhysX 5 Vehicle2` + rigid obstacle boxes + reverse gear) | `roadworld.chrono_adapter:ChronoSimulator` (`Project Chrono` `HMMWV_Full`, rigid tires, Bullet collision, `1 ms` internal step inside `10 ms` platform step, isolated Python 3.12 subprocess; forward only) | `factory(vertices, triangles, spawn, yaw, *, actors, **options) -> sim`. Exposes `state() -> WorldState`, `step(control: VehicleControl, dt_s) -> WorldState`, `set_actor_target(actor_id, position, yaw)`, `close()`, and optional `supports_reverse`. Fresh instance per session/reset. |
| `control_source` | `manual` (Web cockpit keyboard/touch) | `external` (independent process over synchronous HTTP `/advance`) or custom `module:factory` in-process planner *(reserved for third-party planners)* | In-process: `factory(**options) -> plan(observation)`. Invoked on the next control tick after each delivered camera frame with `run_id`, `tick`, `time_s`, `vehicle` (with `bus`), `camera` (`stamp`, `jpeg`), and latest delivered `lidar` (nullable); returns `VehicleControl` or dict. External: create a `synchronous_mode: true` session, call `/advance` once without `control` for the initial frame, then step with `run_id`, `expected_tick`, and `control`. |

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

## Road Asset Inspection Preview

The cockpit **Road Assets** link opens an interactive browser viewer (`web/preview`) that displays the static 3DGS background PLY (`Spark`), the PhysX contact triangle mesh (`.glb`), or both overlaid from the same camera pose. Clicking the mesh queries the simulated road elevation and surface normal via `/api/road/surface`; on Waymo `002`, the curb shortcut jumps directly to a steep right-edge contact sample.

Build the local preview bundle once inside a checkout that has the StreetCrafter environment and road package ready:

```bash
npm ci --prefix web/preview
npm run build --prefix web/preview
./.deps/sc-env/bin/python -m pip install --target .runtime/preview-python --no-deps 'trimesh==4.8.3'
PYTHONPATH="$PWD/.runtime/preview-python" ./.deps/sc-env/bin/python -m tools.build_preview
./drive.sh
```

`tools/build_preview.py` writes fingerprinted assets under `web/preview/data/` (Waymo `002` PLY is ~147 MiB; requires WebGL2). The viewer verifies that the preview's road package, contact mesh, and checkpoint SHA-256 digests match the running simulator. Free-camera views far from the capture trajectory may exhibit holes or blur; closed-loop driving cameras continue to use `StreetCrafter`.

---

## Camera Recording & Reverse Gear

- **Camera Recording**: Select `cockpit` or `chase` view, start a task with camera recording enabled from the cockpit menu, and finish with save/download. The camera view stays locked during an active recording; paused periods without new simulation samples do not write duplicate frames. Frames are written asynchronously to `.artifacts/recordings/<recording-id>/` (overridable via `--recordings-dir`) as raw JPEGs, per-frame pose/timestamp `frames.jsonl`, and `manifest.json`, and become downloadable as a ZIP archive once finalized. If the server process is killed abruptly, already flushed JPEGs and `frames.jsonl` remain recoverable on disk.
- **Reverse Gear**: Press `G` to toggle `D`/`R` and `W`/`↑` to apply throttle (`S`/`↓` remains brake; gear shifts decelerate before reversing direction). Reverse requires building `libroadworld_physx.so` from the current `native/physics/vehicle.cpp` source (`supports_reverse: true`; `ChronoSimulator` currently supports forward gear only).

---

## Scenario Editing & Validation Scopes

Scenario orchestration is split across two explicitly separated scopes so captured-road physics and external OpenDRIVE map validation are never conflated:

### 1. Captured-Road Lead-Vehicle Braking (`web/scenario-editor/`)

Open **[http://127.0.0.1:8927/scenario-editor/](http://127.0.0.1:8927/scenario-editor/)** (or click **Scenario Editor** in the cockpit).

- **Map & physics scope**: Operates directly on the top-down valid coverage tiles of the captured Waymo `002` `contact_mesh.npz`. Users place ego and lead vehicles, configure lead initial speed, brake trigger time, linear deceleration, and duration, and save named drafts in browser storage.
- **Closed-loop execution & metrics**: Runs inside the main `Session` (`scenario: "editor"`) under manual or external ego control, reporting collision occurrence, minimum center-to-center distance, brake trigger time, and lead stop position (also embedded in `roadworld.trace.v1`).
- **OpenX exchange (`roadworld/openx.py`)**: Uses `scenariogeneration==0.16.3` to import/export OpenSCENARIO XML 1.0 `.xosc` (two reference vehicles, world-coordinate spawns, immediate initial speed, simulation-time linear braking to standstill, timed stop) and download a companion OpenDRIVE 1.7 `.xodr` schematic reference corridor in the same coordinate frame. Closed-loop tire contact still uses the measured contact mesh; the `.xodr` does not reconstruct real lane or curb topology.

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
