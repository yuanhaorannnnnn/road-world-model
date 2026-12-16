<div align="center">

# Road World Model

**从实采道路的视觉保真，走向可接触、可闭环的物理保真**

[English](README.md) · [简体中文](README_zh.md) · [产品路线图](ROADMAP_zh.md) · [系统架构](#系统架构) · [快速上手](#快速上手) · [可替换组件](#可替换组件与协议-v1) · [场景编辑与验证](#场景编辑与验证范围)

</div>

**Road World Model** 是一个基于实采道路数据（当前验证于本地转换的 **Waymo 002** 序列）构建的自动驾驶闭环仿真原型。系统不把神经渲染停留在开环回放，而是将同一段实采道路在统一米制坐标系（`road_world`）下对齐拆分为 **3DGS 视觉资产** 与 **物理接触/LiDAR 几何**，并通过统一的仿真时钟与数据协议（`roadworld.protocol` v1），将可替换的 **Renderer**、**Simulator**（动力学、碰撞与可选场景编排）和 **Planner / Control Source** 组织为闭环运行时。

- **视觉与物理同源对齐**：通过官方 `StreetCrafter` 原生渲染器加载现成 `Street Gaussians` Waymo `002` 权重（`iteration_50000.pth`）生成新视角 RGB、米制深度与天空；同时由 `NVIDIA PhysX 5 Vehicle2` 在实采点云拟合的路面/路缘网格上执行轮胎接触与刚体底盘碰撞。
- **在同一路包上选择后端**：启动时通过 `--components` 独立选择渲染器（备选 `Pyrender` 接触网格相机）、动力学仿真器（备选独立进程运行的 `Project Chrono` HMMWV）或控制源（当前默认手动驾驶台，预留进程内规划工厂与外部 HTTP 同步规划器），不改动路包与观测契约。
- **区分地图与验证边界的场景编排**：内置实采接触网格俯视图上的「前车制动」编辑器（支持 OpenSCENARIO 1.0 `.xosc` / 参考 OpenDRIVE 1.7 `.xodr` 交换），以及独立运行于官方 `e6mini.xodr` 的 `esminiLib + PhysX` 旁车切入对照入口。

---

## 系统架构

<p align="center">
  <img src="docs/architecture.png" alt="Road World Model Closed-Loop Architecture" width="100%">
</p>
<p align="center">
  <em>矢量源文件：<a href="docs/architecture.svg">docs/architecture.svg</a> · 高清导出：<a href="docs/architecture.png">docs/architecture.png</a></em>
</p>

**(a) 实采道路资产拆解（`tools/build_scene.py` → `assets/waymo002-v1/`）。** 同一段转换后的 Waymo `002` 行程在右手米制 `road_world` 系（`+X` 前、`+Y` 左、`+Z` 上）下对齐拆分为两路资产：静态背景 3DGS 权重（`iteration_50000.pth`）与相机标定（`calibration.json`）供给视觉渲染；实采点云拟合的 `contact_mesh.npz` / `coverage.npz` 供给物理接触与高程查询，`visible_surface.npz`（250,321 个面元）供给几何 BVH LiDAR 射线求交。

**(b) 三个可替换组件边界（`roadworld/components.py`）。** 启动 JSON（`--components`）按 `roadworld.protocol` v1 契约独立选择 `renderer`、`simulator` 与 `control_source`。默认组合为 `streetcrafter`、`physx` 与 `manual`；同路包下可切换 `Pyrender`（`roadworld.mesh_camera:open_camera`）与 `Project Chrono`（`roadworld.chrono_adapter:ChronoSimulator`），第三方规划器通过进程内 `plan(observation)` 工厂或 `external` 同步 HTTP 接口接入。

**(c) 闭环数据流与统一时序（`roadworld/runtime.py`）。** 闭环沿 **传感器观测 → 车辆控制 → 世界状态与统一 Tick → 下一帧观测** 运转。物理固定子步 `10 ms`（`PHYSICS_MS = 10`），执行器延迟 `30 ms`，相机（曝光 `20 ms` + 交付 `20 ms`）与几何 LiDAR（交付 `30 ms`）均按仿真时间 `10 Hz` 采样。在 **10 Hz 同步模式**（`synchronous_mode: true` / `/?mode=sync`）下，每次 `POST /api/sessions/{id}/advance` 推进一个 `100 ms` Tick（`10 × 10 ms` 物理子步），返回本步采样的相机观测与时间戳后等待调用方下一步控制。

**(d) 明确隔离的两类场景验证范围。** 「前车制动」编辑器（`web/scenario-editor/`）在 Waymo 实采接触网格与主 `Session` 内闭环执行；「旁车切入」对照验证（`tools/verify_esmini_cutin.py`、`/scenario-editor/cutin.html`）则在官方 `e6mini.xodr` 采样生成的测试接触带上独立运行，以 `10 ms`（`FIXED_DT = 0.01 s`）直接步进 `esminiLib` 与 `PhysXSimulator`，不经过 Waymo `Session` 与 3DGS 渲染。

---

## 快速上手

### 1. 必要外部资产（仓库不包含）

本仓库 **不包含** Waymo 原始/转换数据、已训练 3DGS 权重、道路资产包或第三方二进制发布包。启动默认 Waymo `002` 闭环前，需自行准备：

| 外部资产 | 默认本机位置 | 说明 |
|---|---|---|
| 已训练 3DGS 权重 | 由 `assets/waymo002-v1/manifest.json` 声明（或 `--checkpoint <path>`） | 现成 `Street Gaussians` Waymo `002` 权重（`iteration_50000.pth`）；本原型未进行 StreetCrafter 训练与偏轨蒸馏。 |
| Waymo `002` 转换目录 | `$STREET_GAUSSIANS_ROOT/data/waymo/training/002/` | 仅在通过 `tools/build_scene.py` 重建 `assets/waymo002-v1/` 时需要；不假设原始 TFRecord 可用。 |
| 版本化道路资产包 | `assets/waymo002-v1/` | 由 `tools/build_scene.py` 生成；启动时校验 `manifest.json` 中的 `derived_sha256` 与默认 checkpoint SHA-256。 |
| 官方 `esmini v3.12.1` Linux demo（可选） | `.deps/esmini-3.12.1/`（或 `--esmini <dir>`） | 仅独立旁车切入验证需要；适配器会校验 `libesminiLib.so` 的 SHA-256 以匹配 C ABI。 |

### 2. 环境安装与编译

需 Linux `x86_64`、Conda、支持 CUDA 11.8 的 NVIDIA GPU 驱动，以及用于编译原生 PhysX 的 `cmake`、`ninja`、`clang-18` / `clang++-18`。

```bash
# 1. 在 .deps/sc-env 安装固定版本的 StreetCrafter 推理环境与依赖
./tools/setup_sc.sh

# 2. 编译原生 NVIDIA PhysX 5.6.1 Vehicle2 适配库（.deps/roadworld-physx-build/libroadworld_physx.so）
./tools/build_physx.sh
```

<details>
<summary>环境变量覆盖与道路资产包重建命令</summary>

- `ROADWORLD_SC_ENV`：覆盖 Conda 前缀（默认 `.deps/sc-env`）。
- `ROADWORLD_SC_ROOT`：指向已有的 `zju3dv/street_crafter` 目录（须位于固定提交 `8f365f6a53e49a7afc645fa4847a8aad59c5fc9c`）。
- `ROADWORLD_PYTHON`：覆盖 `./drive.sh` 使用的 Python 可执行文件。
- `ROADWORLD_PHYSX_LIB`：覆盖 `libroadworld_physx.so` 路径。
- `ROADWORLD_CPUSET`（或 `.runtime/cpuset`）：可选 CPU 亲和配置，由 `tools/sc_runtime_env.sh` 读取。

从本地 `Street Gaussians` 转换数据与训练产物重建 `assets/waymo002-v1/`：

```bash
./.deps/sc-env/bin/python tools/build_scene.py \
  --source "$STREET_GAUSSIANS_ROOT/data/waymo/training/002" \
  --training "$STREET_GAUSSIANS_ROOT/output/waymo_full_exp/waymo_train_002" \
  --output assets/waymo002-v1
```

</details>

### 3. 启动驾驶台

在仓库根目录启动本机服务（默认监听 `127.0.0.1:8927`）：

```bash
./drive.sh
```

可在另一终端确认所有子引擎就绪（正常输出 `True None`）：

```bash
curl -fsS http://127.0.0.1:8927/api/status \
  | python3 -c 'import json,sys; s=json.load(sys.stdin); print(s["ready"], s["error"])'
```

打开 **[http://127.0.0.1:8927/?mode=sync](http://127.0.0.1:8927/?mode=sync)** 进入 `10 Hz` 同步驾驶（或直接访问 `http://127.0.0.1:8927/`，通过顶部「仿真模式」下拉框切换批量推进 / 同步 / 异步模式）。

- **操作键位**：`W` / `↑` 油门，`S` / `↓` 制动，`A` / `D` 或 `←` / `→` 转向（Web UI 上限 `±0.5 rad`，协议上限 `±30°`），`G` 切换 D／R 挡，`Space` 暂停/继续，`R` 重置，`V` 切换视角（`cockpit` 车载前向 / `chase` 车后跟拍）；窄屏支持触屏踏板。
- **暂停态切视角**：按键前若处于暂停需先按 `Space` 或点「继续」。暂停状态下切换视角会推进 1–2 步中性控制步以获取目标视角新曝光帧，随后保持暂停。
- **相机分辨率**：默认沿用道路包标定的 Waymo `002` `FRONT` 相机（`1920 × 1280`），可用 `./drive.sh --camera-width 768` 按比例缩小出帧宽度（范围 `96–1920`）。
- **内置场景**：
  - `straight`：前车代理以 `2 m/s` 沿参考车道前行。
  - `collision`：前车静止于前方 `9.0 m`；持续加速可触发 PhysX 刚体底盘碰撞告警，提前制动可刹停。驶出有效路面报 `outside_contact_domain` 终止，按 `R` 重置。
  - `branch`：无手动/外部接管时，在第 40 Tick 后输出预设转向（`-0.08 rad`）。
  - `solo`：仅生成自车（`actors = ()`）。

---

## 实采道路资产包与虚拟时序

### 资产拆解（`assets/waymo002-v1/`）

| 子系统 | 资产文件 | 对齐与表征 | 范围与标定边界 |
|---|---|---|---|
| **3DGS 视觉背景** | `iteration_50000.pth` + `calibration.json` | 由 `StreetCrafter` 原生 `StreetGaussianModel` 加载（`roadworld/sc_scene.py`），在 `road_world` 下统一 `world_from_gaussian` 与 `ego_from_camera`。加载旧 SG 权重时自动将线性 RGB 天空转为 SC logits（原生 SC 权重需在 `--camera-config` 指定 `"checkpoint_format": "street_crafter"`）。 | 权重训练帧 `[0, 198]`；仅静态背景与天空（`recorded_actors: "disabled"`），未做 SC 训练与偏轨蒸馏。自车与前车网格及阴影由 `roadworld/composite.py` 做深度遮挡合成。 |
| **物理接触表面** | `contact_mesh.npz` + `coverage.npz` | 由帧 `0..80`（剔除留出帧 `[10..70]` 及标注动态框）点云拟合的分片平面三角网与查询网格。`material_ids`：`0` 沥青、`1` 右侧路缘陡坡、`2` 右侧路肩。 | 有效域 `X ∈ [4.0, 96.0] m`、`Y ∈ [-3.05, 8.25] m`，`x > 55 m` 右侧路肩已剔除。路面摩擦系数未实测（`material_friction_measurement: null`）。 |
| **几何 LiDAR 表面** | `visible_surface.npz` | `250,321` 个体素拟合面元（间距 `0.20 m`），结合前车代理网格执行 Numba BVH 射线求交（`roadworld/lidar.py`）。 | **未设备标定的几何预览**（`hardware_calibrated: false`）。使用虚拟扫描时序，未命中仅返回 `unknown_coverage` 或 `outside_valid_domain`。 |

### 虚拟时钟与运行模式

所有时间均按同一次运行（`run_id`）的仿真秒计算：

- **固定子步与延迟**：物理子步 `10 ms`，执行器延迟 `30 ms`；相机 `10 Hz`（周期 `100 ms`、全局中点曝光 `20 ms`、交付延迟 `20 ms`）；几何 LiDAR `10 Hz`（扫描 `100 ms`、交付延迟 `30 ms`）。
- **10 Hz 同步模式（`synchronous_mode: true` / `/?mode=sync`）**：主推闭环评测模式。每次 `POST /api/sessions/{id}/advance` 严格推进一个 `100 ms` Tick（`10 × 10 ms` 物理子步），按 `10 Hz` 采样时钟渲染并返回本步相机观测头与时间戳，等待调用方返回下一步控制。
- **批量默认 HTTP 模式（`POST /api/sessions` 未传模式标志时的默认接口行为）**：按 `50 ms` Tick（`5 × 10 ms` 子步）推进，单次 `/advance` 可请求 `steps ∈ [1, 40]`（支持 `observations: "latest"` 跳过未录制中间帧）。
- **异步模式（`asynchronous_mode: true` / `/?mode=async`）**：服务端后台线程以 `50 ms` 固定步长推进，墙钟尽量贴合实时（渲染变慢时仿真同步放慢）。客户端通过 `POST /api/sessions/{id}/control` 提交控制或 `paused`，用 `GET /api/sessions/{id}` 读取快照。
- **轨迹窗口**：导出的 `roadworld.trace.v1` JSON 仅保留最近约 **60 仿真秒**滚动窗口，是否完整以 `retention` / `trace_retention` 字段为准。

---

## 可替换组件与协议 v1

不传 `--components` 时默认加载 `streetcrafter`、`physx` 和 `manual`。传入 `--components components.json` 可独立替换任一组件，`/api/status` 返回实际生效的 provider。自定义组件以 `python_module:factory` 形式加载并支持传递 `options`。

```json
{
  "control_source": { "provider": "external" }
}
```

```bash
./drive.sh --components components.json
```

### 组件能力与工厂契约

| 配置键 | 默认内置 | 仓库备选 / 预留 | 工厂接口（`roadworld.protocol` v1） |
|---|---|---|---|
| `renderer` | `streetcrafter`（`StreetGaussianRenderer` + `composite.py`） | `roadworld.mesh_camera:open_camera`（`Pyrender` 无头 EGL/OSMesa 直接渲染 `contact_mesh.npz`，用于几何闭环对照） | `factory(package, manifest, calibration, *, checkpoint=None, **options) -> (camera, asset_status)`。相机对象提供 `width`、`height`、`K` 及 `draw(world_from_ego, sample_time_s, *, world_from_camera=None) -> CameraFrame`（uint8 RGB、米制光轴 Z 深度、alpha、位姿与时间）。动态车体合成与 JPEG 编码在 `roadworld/engines.py` 统一执行。 |
| `simulator` | `physx`（`NVIDIA PhysX 5 Vehicle2` + 刚体障碍物碰撞 + 倒车） | `roadworld.chrono_adapter:ChronoSimulator`（`Project Chrono` `HMMWV_Full`，刚性胎 + Bullet 碰撞，`10 ms` 步内跑 `1 ms` 子步，独立 Python 3.12 子进程；仅前进挡） | `factory(vertices, triangles, spawn, yaw, *, actors, **options) -> sim`。提供 `state() -> WorldState`、`step(control: VehicleControl, dt_s) -> WorldState`、`set_actor_target(actor_id, position, yaw)`、`close()` 及可选 `supports_reverse`。每次新建或重置会话创建独立实例。 |
| `control_source` | `manual`（Web 驾驶台手动控制） | `external`（独立进程经同步 HTTP `/advance` 闭环）或自定义 `module:factory` 进程内规划器 *（第三方接入预留）* | 进程内：`factory(**options) -> plan(observation)`。每交付一帧相机图像，在下一控制 Tick 传入 `run_id`、`tick`、`time_s`、`vehicle`（含 `bus`）、`camera`（`stamp`、`jpeg`）及最近 `lidar`（可空），返回 `VehicleControl` 或同字段字典。独立进程：创建 `synchronous_mode: true` 会话，先以无 `control` 的 `/advance` 取首帧，再携 `run_id`、`expected_tick` 与 `control` 推进。 |

### 平台数据协议 v1（`roadworld/protocol.py`）

接口分层参考 [CARLA](https://carla.readthedocs.io/en/latest/python_api/)（世界快照、传感器、车辆控制）、[ASAM OSI](https://www.asam.net/static_downloads/ASAM_OSI_reference-documentation_v3.5.0/structosi3_1_1SensorData.html)（测量时间与数据可用时间分离）及 [aiSim](https://aimotive.com/en/aisim-specifications)（外部渲染、动力学与传感器分层），采用本项目的 Python 与 HTTP 数据结构：

- **世界状态**：`WorldState(vehicle, actors)` 采用右手米制 `road_world`（`+X` 前、`+Y` 左、`+Z` 上）与 body-to-world XYZW 单位四元数；`vehicle.bus` 统一输出 `speed_mps`、`longitudinal_speed_mps`、`yaw_rate_rad_s`、`front_steer_rad` 与 `gear`（`forward` / `reverse`）；车轮按 `[FL, FR, RL, RR]` 排序；`chassis_contacts` 将障碍物碰撞映射到平台 `actor_id`（路面接触为 `null`）。
- **传感器观测**：合成前 `CameraFrame` 包含 RGB8、光轴米制深度 Z（`+X` 右、`+Y` 下、`+Z` 前）与 alpha；HTTP 对外输出 JPEG 相机帧与世界坐标 JSON 几何 LiDAR，统一携带 `sensor_id`、`sequence`、`sample_start_s`、`sample_end_s` 与 `delivery_time_s`。
- **车辆控制**：`VehicleControl(steering_rad, throttle, brake, gear)`，转向左正弧度、油门/制动位于 `[0, 1]`，HTTP 与进程内规划共用同一校验与执行器时序记录。

<details>
<summary>Pyrender、Project Chrono 独立配置与多后端对照命令（tools/compare_backends.py）</summary>

- **Pyrender 网格相机**：在隔离环境安装 `pyrender` 与 `trimesh`，启动前设置 `PYOPENGL_PLATFORM=egl`（或 `osmesa`），配置 `"renderer": { "provider": "roadworld.mesh_camera:open_camera" }`（不传 `--checkpoint`）。
- **Project Chrono 动力学**：在独立 Python 3.12 环境安装含 Vehicle 模块的发布包（如 `projectchrono::pychrono=9.0.1=py312hf1de3a3_6463`），配置 `"simulator": { "provider": "roadworld.chrono_adapter:ChronoSimulator", "options": { "python": "/path/to/chrono-py312/bin/python" } }`（手动解包 SDK 时另传 `sdk_prefix`）。
- **同路包、同控制流对照**（三个服务须使用同一路包与相同 `--camera-width`）：

```bash
python -m tools.compare_backends \
  --baseline http://127.0.0.1:8927 \
  --renderer http://127.0.0.1:8928 \
  --simulator http://127.0.0.1:8929 \
  --out .artifacts/backend-comparison
```

> 注：Chrono（`HMMWV_Full`）与 PhysX 使用不同参考车型，实测轨迹差异不可直接归因于求解器本身。

</details>

---

## 实采道路资产预览

驾驶台的「道路资产」入口在新标签页打开浏览器预览（`web/preview`），支持独立查看 3DGS 背景点云（`Spark`）、PhysX 接触三角网（`.glb`），或在同一相机视角下叠加核对。点击网格可通过 `/api/road/surface` 读取仿真高程与法向；Waymo `002` 页面提供「定位路缘」快捷跳转。

在已具备 StreetCrafter 环境与道路包的 checkout 中构建一次：

```bash
npm ci --prefix web/preview
npm run build --prefix web/preview
./.deps/sc-env/bin/python -m pip install --target .runtime/preview-python --no-deps 'trimesh==4.8.3'
PYTHONPATH="$PWD/.runtime/preview-python" ./.deps/sc-env/bin/python -m tools.build_preview
./drive.sh
```

导出器在 `web/preview/data/` 下生成带指纹的资产（Waymo `002` PLY 约 147 MiB，需浏览器支持 WebGL2），页面自动校验预览与当前仿真实例的道路包、接触网格与权重 SHA-256 一致性。远离采集轨迹的自由视角可能出现模糊或空洞，闭环驾驶相机继续使用 `StreetCrafter`。

---

## 相机录制与倒车

- **相机录制**：选择「车载前向」或「车后跟拍」，从驾驶台「开始任务」菜单启用录制，结束时点击「结束并保存」。录制期间锁定相机视角，暂停期间无新采样则不写入重复帧。后台线程将原始 JPEG、逐帧位姿/时间戳 `frames.jsonl` 与汇总 `manifest.json` 落盘至 `.artifacts/recordings/<录制 ID>/`（可用 `--recordings-dir` 覆盖），收尾后开放 ZIP 下载；若进程意外终止，已写出的 JPEG 与索引仍可在目录中恢复。
- **倒车挡位**：按 `G` 切换 D／R，再按 `W` / `↑` 给油（`S` / `↓` 仍为制动，切挡先减速再换向）。倒车需使用本提交的 `native/physics/vehicle.cpp` 编译 `libroadworld_physx.so`（`supports_reverse: true`；`ChronoSimulator` 当前仅支持前进）。

---

## 场景编辑与验证范围

系统显式区分两条地图与验证路径，避免将标准路网切入用例与实采道路闭环混为一谈：

### 1. 实采道路 · 前车制动编辑器（`web/scenario-editor/`）

打开 **[http://127.0.0.1:8927/scenario-editor/](http://127.0.0.1:8927/scenario-editor/)**（或从驾驶台进入）。

- **地图与闭环范围**：直接在 Waymo `002` 实采 `contact_mesh.npz` 的俯视有效覆盖格上摆放自车与前车，配置前车初速、制动触发时间、线性减速度与场景时长，草稿按名称保存在当前浏览器。运行在主 `Session`（`scenario: "editor"`）内执行，结束后展示碰撞标志、最小中心距、制动触发时间与刹停位置，并写入 `roadworld.trace.v1`。
- **OpenX 文件交换（`roadworld/openx.py`）**：复用 `scenariogeneration==0.16.3` 导入/导出 OpenSCENARIO XML 1.0 `.xosc`（双参考车辆、世界坐标起点、初速、按仿真时间触发的线性制动与定时结束）及同坐标系参考 OpenDRIVE 1.7 `.xodr`。闭环物理仍使用实采接触网格，参考 `.xodr` 不包含实测车道或路缘拓扑重建。

### 2. 独立入口 · `esminiLib + PhysX` 旁车切入对照

该独立验证路径在官方 **`e6mini.xodr`** 上联合 `esminiLib v3.12.1`（运动学旁车换道编排）与 `NVIDIA PhysX 5 Vehicle2`（宿主自车动力学），完全独立于 `assets/waymo002-v1/`、`Session` 与 3DGS 渲染。

- **地图与步进粒度**：由 `e6mini.xodr` 车道高程与横坡采样生成测试接触带，宿主以 `FIXED_DT = 0.01 s`（`10 ms`）直接同步步进 `EsminiRuntime` 与 `PhysXSimulator`。
- **对照实验**：先复验官方原版时距用例，再在同一距离触发用例（`RelativeDistanceCondition`）中对比 **正常接近**（触发旁车切入换道）与 **提前制动**（保持车距大于阈值、不触发切入）。
- **命令行与可视化编辑**：
  1. 将官方 [esmini v3.12.1 Linux demo](https://github.com/esmini/esmini/releases/tag/v3.12.1) 解压到 `.deps/esmini-3.12.1/`（或通过 `--esmini <dir>` 指定）。
  2. 运行无头验证脚本（在 `.artifacts/esmini-cutin/` 输出逐步 CSV、派生 `.xosc` 与 `summary.json`）：

```bash
./.deps/sc-env/bin/python tools/verify_esmini_cutin.py
```

  3. 或访问 **[http://127.0.0.1:8927/scenario-editor/cutin.html](http://127.0.0.1:8927/scenario-editor/cutin.html)**，在 `e6mini` 道路坐标视图下调整车道、里程 `s`、旁车车速、切入阈值、提前制动时刻与运行时长，切换两组轨迹并跳至触发帧。

---

## 复验命令与已知边界

在仓库根目录执行（若本机在 `.runtime/cpuset` 配置了 CPU 亲和，运行 `pytest` 与 `tools/verify_drive.py` 时保持一致）：

```bash
# 单元测试与协议校验
./.deps/sc-env/bin/python -m pytest

# 几何 LiDAR 与同行程留出帧 [10..70] 对比
./.deps/sc-env/bin/python tools/lidar_verify.py assets/waymo002-v1

# StreetCrafter 单帧与位姿响应冒烟测试
./.deps/sc-env/bin/python -m tools.camera_smoke \
  --scene assets/waymo002-v1 \
  --checkpoint "$STREET_GAUSSIANS_ROOT/output/waymo_full_exp/waymo_train_002/trained_model/iteration_50000.pth" \
  --output .deps/camera-smoke

# 实时 HTTP 闭环与时序契约校验（需先启动 ./drive.sh）
./.deps/sc-env/bin/python tools/verify_drive.py --url http://127.0.0.1:8927

# 独立 esminiLib + PhysX 切入对照验证（需准备 .deps/esmini-3.12.1/）
./.deps/sc-env/bin/python tools/verify_esmini_cutin.py
```

### 已知边界

- **偏轨画质与未训练视角**：默认 Waymo `002` 权重仅在 `[0, 198]` 帧训练，未开展 StreetCrafter 扩散训练与偏轨蒸馏；大角度偏航及车外跟拍可能出现空洞或模糊，尚缺独立偏轨实采真值验证。
- **几何拟合与未标定传感器**：接触网格与 LiDAR 面元均拟合自转换后的 Waymo `002` 点云（对应段 ID `segment-1005081002024129653_5313_150_5333_150_with_camera_labels`；原始 TFRecord 不可用）。`tools/lidar_verify.py` 仅作同行程留出帧 `[10..70]` 几何对比，缺少原始逐束时间戳、标定反射强度与实车空回波真值。
- **动力学未实车标定**：路面摩擦系数（`null`）与 PhysX/Chrono 参考车参数为软件在环仿真设定，前车/旁车走运动学代理，不等同实车动力学或碰撞标定结果。

---

## 上游依赖与数据条款

- **StreetCrafter**：由 `tools/setup_sc.sh` 从 [zju3dv/street_crafter](https://github.com/zju3dv/street_crafter) 单独安装，遵循其上游[非商业科研/教学许可](https://github.com/zju3dv/street_crafter/blob/main/LICENSE)。
- **Street Gaussians 与 Waymo Open Dataset**：默认 Waymo `002` 权重格式与转换数据源自 [zju3dv/street_gaussians](https://github.com/zju3dv/street_gaussians)，使用须遵循上游 Waymo Open Dataset 数据条款；本仓库不分发权重与原始数据。
- **物理、场景与渲染生态**：[NVIDIA PhysX 5](https://github.com/NVIDIA-Omniverse/PhysX)（`107.3-physx-5.6.1`）、[Project Chrono](https://projectchrono.org/)（可选）、[esmini](https://github.com/esmini/esmini)（`v3.12.1`，可选）、[scenariogeneration](https://github.com/pyoscx/scenariogeneration)（`0.16.3`）、[gsplat](https://github.com/nerfstudio-project/gsplat)（`1.4.0`）、[nvdiffrast](https://github.com/NVlabs/nvdiffrast)（`0.4.0`）与 [Pyrender](https://github.com/mmatl/pyrender)（可选）。
