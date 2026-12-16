# Road World Model

[English](README.md) · [产品路线图](ROADMAP_zh.md) · [产品定位与功能架构](docs/product-architecture.md) · [工作台手册](docs/studio.md) · [重建、分支和批量评测](docs/lab-workflows.md) · [架构与代码评审](docs/architecture-review.md) · [实验与验证](docs/verification.md)

**以高保真真实场景还原建模为底座，评测验证驾驶算法，并生产训练用合成数据。**

Roadworld 是面向自动驾驶的高保真道路世界平台，平等支持真实城市/路段三维精建与实车采集数据神经重建。在同一套统一世界底座和 GPU/物理/传感引擎上，既可接入算法执行可追溯的闭环评测与场景编辑，也可通过程序化变体批量生产带自动真值标注的训练用合成数据。

- **四工作区一体化工作台**（`Worlds` / `Studio` / `Evaluate` / `Synthesize`）：在同一界面切换苏黎世 7.03 km 实景街区、Waymo 实采路段与程序试验场，完成三维漫游、多车编排、10 Hz 闭环驾驶、模型评测与合成批产。
- **Model Hub 与反作弊自检**（[接口与配方说明](examples/task-a1.md)）：支持人工、规则、内置插件与白名单本机 HTTP 外部已训练模型（`--model-endpoint`），内置 5 条件信号通路自检（置黑图像/屏蔽扫描/无前车对照）拦截 Ego-Status 捷径。
- **合成数据工厂**（`Synthesize` 与 `tools/synthesize_batch.py`）：复用同一世界与 GPU/PhysX 内核，按配方笛卡尔积扫参批量输出多机位 RGB、米制深度、LiDAR、2D/3D 框、16-bit 实例掩码、轨迹与逐像素来源护栏掩码，并通过独立回读校验后导出 ZIP。
- **驾驶**可以接收键盘、触控或控制器输入。物理状态决定下一帧图像和几何扫描，6-DoF 底盘姿态实时耦合相机与 LiDAR 外参。
- **多车编排**支持[事件条件与动作](docs/traffic-events.md)、[参考轨迹与 IDM 跟驰](docs/traffic-motion.md)。可以单独校准车头，或让车辆沿参考轨迹行驶。
- **修复复核**内置廊桥和车体两个合成示例。从世界库打开[复核页](docs/repair-archive.md)，对比留出画面，追溯[路面](docs/static-repair.md)与[车体](docs/actor-repair.md)的颜色来源。
- **空间**可以查看同一时刻的车距、轨迹、网格和定向面元。相机可以独立漫游。将一次取景转成可选点的三维观测、导出带纹理的 GLB，或用第二台相机检查空间偏差。
- **跨世界对照**固定参数和版本，在多条道路上复跑同一场景，分开记录完成、中断和起点不支持。
- **核验**可以追到参考图、深度、输入帧和控制时序。场景如期触发，只回答触发条件是否达成。空间配准还要检查标线或独立参考。
- **离线交互报告**把一个时刻的同机位画面、完整双轨和已有证据放进单个 HTML。可选写入三维几何，断网后也能旋转视角、拖动时间轴和核对交点。

已有本地街区数据时，可打开[苏黎世湖岸](docs/district.md)。在全长 7.03 km 的城市主线上切换航测与重建、核验建筑和标线、从回放中接管驾驶。

## 快速上手

本地可生成三个样例世界，无需实采数据或训练权重。仿真任务统一使用 [GPU 相机](docs/gpu-camera.md)。需要 Linux x86-64、Python 3.10、CMake 3.24+、Ninja、Clang 18、Git、Node.js、npm、NVIDIA GPU、CUDA Toolkit（含 nvJPEG）、EGL 与 OpenGL 4.5 开发文件，以及 WebGL 2 浏览器。首次安装会获取依赖和指定版本的 PhysX 源码。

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

打开 [本地世界库](http://127.0.0.1:8930/)。首次启动要先生成几何、标定图像与留出检查。`--sample` 只生成坡道和弯桥，启动更快。`--lab` 和 `--sample` 必须放在脚本的第一个参数位置。

| 第一次打开 | 建议操作 | 可以检查什么 |
|---|---|---|
| 海湾廊桥 | 选「错位对照」，切换颜色和深度 | 只移动渲染相机 1 m 对同一张参考图的影响 |
| 海湾廊桥 | 路面范围 → [原图标线](docs/studio.md#原图标线) | 在原始机位点选路面标线，检查留出点误差，追到已有切入轨迹的交点 |
| 海湾廊桥 | 探索空间 → 取景 → 三维取景 | 「表面」检查三角面与背面缺失。「双机位」定位另一个视角中的像素 |
| 海湾廊桥 | 三维取景 → [原始点](docs/studio.md#原始点对照) → 定位分歧 | 在斜视图切换两种深度，追到参与重建的原始点，导出同像素的对照数据 |
| 坡道试验场 | 选「场景编排」并运行默认切入 | 约 4.94 s 的触发帧和同刻的提前制动组。横向偏移改为 +3.5 m 后检查网格缺口 |
| 弧形高架 | 在「沿参考轨迹」与「沿起点航向」之间切换 | 弯道上直推和跟踪参考轨迹的不同结果 |
| 坡道试验场 | 观测对照 → 扫描制动 → 制动依据 | 控制器何时收到回波、何时请求制动，无前车时会不会误触发 |
| 海湾廊桥 | 观测对照 → 控制器输入 → 亮度探针 | 置黑图像或屏蔽扫描，核对指令、车辆位姿和后续观测。可用[自选控制器](docs/studio.md#控制器输入)在本地复跑 |
| 世界库 | 接入世界 → 设计道路 | 调整坡度、弯曲和宽度，验证起点，保存生成记录，将新世界带入编排 |

已有道路包放在 `assets/generated/worlds/<id>/`。运行 `./studio.sh --port 8930` 使用本地库。已有的 `assets/waymo002-v1` 在安装时可作为主世界。可通过 `ROADWORLD_LIBRARY=/path/to/worlds ./studio.sh --port 8930` 使用独立目录。仅接入可信输入，切换资产后重启。导入 NPZ、PLY、标定图像和高斯权重的格式见[工作台手册](docs/studio.md) · [重建、分支和批量评测](docs/lab-workflows.md)。

只需数值复跑时，在生成过样例的目录可直接运行以下命令。两次独立运行的原始轨迹、中断记录、版本和摘要保存在新目录。无需启动浏览器、渲染器或 HTTP 服务。遇到中断或起点不支持，结果一致时返回 2，详见[退出码和对照条件](docs/verification.md)。

```bash
out=$(mktemp -d)
python tools/verify_transfer.py --library assets/generated/examples --out "$out/comparison"
```

在「跨世界对照」点「三维复盘」，可以只跑当前条件，或同时比较左右侧和两种路径。页面能旋转、锁定时刻，点击某格查看触发与中断。下载的 HTML 在离线时仍可用。命令行也能[合并多份数值结果并重算](docs/studio.md#跨世界三维复盘)。

## 系统架构

要看驾驶决策的影响，先固定世界版本与物理历史，只改变自车指令，再寻找车辆首次出现运动差异的时刻。要检查空间配准，另做路网错位对照，核对越线位置与留出标线之间的残差。

<p align="center">
  <a href="docs/architecture.zh-CN.png"><img src="docs/architecture.zh-CN.png" alt="Roadworld 跨世界闭环仿真架构，从世界库、GPU 相机与几何扫描到控制、车辆动力学、分支与证据" width="100%"></a>
</p>
<p align="center">
  <a href="docs/architecture.zh-CN.svg">中文矢量源图</a> · <a href="docs/architecture.zh-CN.png">中文高清图</a> · <a href="docs/architecture.svg">English SVG</a> · <a href="docs/architecture.png">English PNG</a>
</p>

| 层次 | 主要输入和输出 | 核查重点 |
|---|---|---|
| 道路世界 | 标定照片、米制点云与轨迹、航测网格或程序生成的道路 | 版本、坐标系、接触范围、可见几何和实采覆盖 |
| 交通参与者 | 车体几何与拟合外观、起点、运动规则 | 哪些部位有观测，哪些行为会响应自车 |
| 任务执行 | GPU 相机、几何扫描、车身总线 → 控制器 → 执行器 → 新状态 | 采集、交付、指令生效和实际运动的时刻 |
| 复核 | 共同历史、驾驶分支、同机位对照、跨道路与镜像试验 | 复跑一致性、留出误差、缺失观测和提前中断 |

**几何和外观。** 道路使用右手米制坐标，+X 向前、+Y 向左、+Z 向上。轮胎接触查询道路三角面，相机按所选外观和深度来源生成图像，几何雷达按每束光的发射时刻与可见表面和动态车体求交。单纯补色不会新增碰撞面或激光回波。

**任务执行。** 启动时用 `--components` 分别选择渲染器、动力学和控制源。内置[任务相机](docs/gpu-camera.md)统一使用 NVIDIA GPU。SG 与 StreetCrafter 静态权重由 gsplat 直接读取。默认车辆动力学使用 PhysX Vehicle2，可选 Chrono 适配器使用另一车型。网页三维探索和 Cycles 离线精绘各自独立。

**时间关系。** [Session](roadworld/runtime.py) 每 10 ms 推进一次物理。常规控制步为 50 ms，同步步为 100 ms。指令可用后延迟 30 ms 生效。相机和激光雷达均为仿真时间 10 Hz，相机曝光和交付延迟各为 20 ms，激光扫描完成后延迟 30 ms 交付。机器耗时单独记录。

**复验。** 参阅[场景与反馈实验](docs/lab-workflows.md)、[架构评审](docs/architecture-review.md)和[复核条件](docs/verification.md)。OpenX 交换、独立 esminiLib 实验及内置场景分别保留各自的距离定义和时钟。

---

## 可选的实采高斯驾驶环境

### 1. Waymo 002 适配器需要的外部资产

本仓库 **不包含** Waymo 原始/转换数据、已训练 3DGS 权重、道路资产包或第三方二进制发布包。启动默认 Waymo `002` 闭环前，需自行准备：

| 外部资产 | 默认本机位置 | 说明 |
|---|---|---|
| 已训练 3DGS 权重 | 由 `assets/waymo002-v1/manifest.json` 声明（或 `--checkpoint <path>`） | 现成 `Street Gaussians` Waymo `002` 权重（`iteration_50000.pth`）；本原型未进行 StreetCrafter 训练与偏轨蒸馏。 |
| Waymo `002` 转换目录 | `$STREET_GAUSSIANS_ROOT/data/waymo/training/002/` | 仅在通过 `tools/build_scene.py` 重建 `assets/waymo002-v1/` 时需要；不假设原始 TFRecord 可用。 |
| 版本化道路资产包 | `assets/waymo002-v1/` | 由 `tools/build_scene.py` 生成；启动时校验 `manifest.json` 中的 `derived_sha256` 与默认 checkpoint SHA-256。 |
| 官方 `esmini v3.12.1` Linux demo（可选） | `.deps/esmini-3.12.1/`（或 `--esmini <dir>`） | 仅使用 esmini 的实验需要；适配器会校验 `libesminiLib.so` 的 SHA-256 以匹配 C ABI。 |

### 2. 环境安装与编译

先按[任务相机配置](docs/gpu-camera.md)创建 `.deps/gsplat-env` 并编译本机 GPU 模块。运行静态高斯任务可直接使用该环境。下方 StreetCrafter 安装仅供需要原工程的捕获诊断和训练流程。切换 Python 版本后请复核扩展 ABI。

```bash
# 可选，使用原工程的诊断工具时运行
# ./tools/setup_sc.sh

# 编译原生 NVIDIA PhysX 5.6.1 Vehicle2 适配库（.deps/roadworld-physx-build/libroadworld_physx.so）
./tools/build_physx.sh
```

<details>
<summary>环境变量覆盖与道路资产包重建命令</summary>

- `ROADWORLD_SC_ENV`：覆盖 Conda 前缀（默认 `.deps/sc-env`）。
- `ROADWORLD_SC_ROOT`：指向已有的 `zju3dv/street_crafter` 目录（须位于固定提交 `8f365f6a53e49a7afc645fa4847a8aad59c5fc9c`）。
- `ROADWORLD_PYTHON`：覆盖 `./drive.sh` 使用的 Python 可执行文件。
- `ROADWORLD_PHYSX_LIB`：覆盖 `libroadworld_physx.so` 路径。
- `ROADWORLD_CPUSET`（或 `.runtime/cpuset`）：可选 CPU 亲和配置，由 `tools/sc_runtime_env.sh` 读取。

如需重建已有样例，用本地 `Street Gaussians` 转换数据与训练产物生成 `assets/waymo002-v1/`：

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
- **相机分辨率**：默认沿用道路包标定的 Waymo `002` `FRONT` 相机（`1920 × 1280`），可用 `./drive.sh --camera-width 768` 按比例调整出帧宽度（范围 `96–3840`）。
- **内置场景**：
  - `straight`：前车代理以 `2 m/s` 沿起始方向前行。
  - `collision`：前车静止于前方 `9.0 m`；持续加速可触发 PhysX 刚体底盘碰撞告警，提前制动可刹停。驶出有效路面报 `outside_contact_domain` 终止，按 `R` 重置。
  - `branch`：无手动/外部接管时，在第 40 Tick 后输出预设转向（`-0.08 rad`）。
  - `solo`：仅生成自车（`actors = ()`）。

---

## 实采道路资产包与虚拟时序

### 资产拆解（`assets/waymo002-v1/`）

| 子系统 | 资产文件 | 对齐与表征 | 范围与标定边界 |
|---|---|---|---|
| **3DGS 视觉背景** | `iteration_50000.pth` + `calibration.json` | 由 `roadworld/gpu/checkpoint.py` 直接读取，使用 gsplat 推理，在 `road_world` 下统一 `world_from_gaussian` 与 `ego_from_camera`。加载旧 SG 权重时自动将线性 RGB 天空转为 SC logits（原生 SC 权重需在 `--camera-config` 指定 `"checkpoint_format": "street_crafter"`）。 | 权重训练帧 `[0, 198]`；仅静态背景与天空（`recorded_actors: "disabled"`），未做 SC 训练与偏轨蒸馏。自车、交通车和阴影由 `roadworld/gpu/vehicles.py` 及 CUDA 按光轴深度合成。 |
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

默认使用 `physx` 和 `manual`。渲染器跟随道路包选择。点云包用 `points`，有匹配标定图像时用 `projective`，原始高斯包沿用 `streetcrafter` 资产入口，直接用 gsplat；融合包用 `layered`。传入 `--components components.json` 可覆盖任意组件。服务启动时只从可信本地配置加载工厂。用 `/api/status?world=<id>` 检查当前生效的 provider。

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
| `renderer` | `points` / `projective` / `layered` / `streetcrafter` / `scenery` / `district`，统一 GPU 交付 | `roadworld.mesh_camera:open_camera`（`Pyrender` 无头 EGL/OSMesa 直接渲染 `contact_mesh.npz`，用于几何闭环对照） | `factory(package, manifest, calibration, *, checkpoint=None, **options) -> (camera, asset_status)`。相机对象提供 `width`、`height`、`K` 及 `draw(world_from_ego, sample_time_s, *, world_from_camera=None) -> CameraFrame`（uint8 RGB、米制光轴 Z 深度、alpha、位姿与时间）。动态车体合成与 JPEG 编码在 `roadworld/engines.py` 统一执行。 |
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

## 空间与高斯预览

从世界库进入「探索空间」。WebGL 2 直接读取版本匹配的点、定向面元和接触三角面。点选面元可查体素支撑点数、法向和半径。点选接触网格可与仿真高度查询比对。「自由漫游」使用世界自身的相机，选中像素后可导出完整取景和三维测量。

已安装 StreetCrafter 环境和本地权重时，可另行导出 Spark 使用的高斯背景。使用上方快速上手中的 npm 命令构建前端，并在单独目录安装预览依赖。

```bash
./.deps/sc-env/bin/python -m pip install --target .runtime/preview-python --no-deps 'trimesh==4.8.3'
PYTHONPATH="$PWD/.runtime/preview-python" ./.deps/sc-env/bin/python -m tools.build_preview --versioned --road assets/waymo002-v1
./studio.sh --port 8930
```

高斯预览文件写入 `web/preview/data/<道路摘要>/`。加载时检查道路、网格、坐标变换、权重及天空编码。只有选择 3DGS 或叠加层才按需加载 Spark 与完整高斯点。Waymo 002 的完整 PLY 约 147 MiB。偏离采集机位时仍可能有空洞。

---

## 相机录制与倒车

- **相机录制**：选择「前视」或「车后」，再选「开始驾驶」→「录制相机」，结束时点击「结束并保存」。录制期间锁定相机视角，暂停期间无新采样则不写入重复帧。后台线程将原始 JPEG、逐帧位姿/时间戳 `frames.jsonl` 与汇总 `manifest.json` 落盘至 `.artifacts/recordings/<录制 ID>/`（可用 `--recordings-dir` 覆盖），收尾后开放 ZIP 下载；若进程意外终止，已写出的 JPEG 与索引仍可在目录中恢复。
- **倒车挡位**：按 `G` 切换 D／R，再按 `W` / `↑` 给油（`S` / `↓` 仍为制动，切挡先减速再换向）。倒车需使用本提交的 `native/physics/vehicle.cpp` 编译 `libroadworld_physx.so`（`supports_reverse: true`；`ChronoSimulator` 当前仅支持前进）。

---

## 场景编辑与验证范围

世界库的「场景编排」默认打开旁车切入。可用中心纵距或参考轨迹里程差作为触发量。「驾驶台运行」把参数送进当前世界。对照实验另建独立会话。已有的配准报告按两车后轴间距回放，侧向平移作为几何负对照。

### 1. 前车制动与 OpenX

[前车制动编辑器](http://127.0.0.1:8930/scenario-editor/?scene=brake)支持在当前世界的有效网格内摆放两车，修改起点、速度、制动时刻、减速度与结束时间。可按世界版本保存草稿，运行 `scenario="editor"` 并导出 `roadworld.trace.v1`。

交换范围为 OpenSCENARIO 1.0 中的两车线性制动子集。参考 OpenDRIVE 1.7 描述同坐标系内的示意走廊。轮胎接触仍使用当前道路包的网格。示意走廊不能提供实测车道拓扑或路缘真值。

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

先看[独立样例和跨道路复验](docs/verification.md)。以下命令针对已安装的实采高斯和 esmini 环境。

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
