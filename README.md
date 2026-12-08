# Road World Model（Waymo 002 闭环驾驶原型）

基于本地 **Waymo 002** 转换数据构建的闭环道路驾驶原型。

## 快速开车

- **直接访问驾驶台**：[http://127.0.0.1:8927/](http://127.0.0.1:8927/)
- **未启动服务时**：在仓库目录执行 `./drive.sh`（默认 `.deps/sc-env/bin/python`，可用 `ROADWORLD_PYTHON` 覆盖，本机入口保持 `127.0.0.1:8927`），保持终端打开。
  ```bash
  cd /media/yhr/2T/road-world-model
  ./drive.sh
  ```
  若页面停在启动提示，可在另一终端检查所有引擎是否就绪。正常输出为 `True None`。
  ```bash
  curl -fsS http://127.0.0.1:8927/api/status | python3 -c 'import json,sys; s=json.load(sys.stdin); print(s["ready"], s["error"])'
  ```
- **键位与驾驶规则**：
  - `W` / `↑` 油门，`S` / `↓` 制动，`A` / `D` 或 `←` / `→` 转向（Web UI 请求上限 `±0.5 rad`），`Space` 暂停/继续，`R` 重置，`V` 切换视角（`chase` 跟拍 / `cockpit` 车载）；窄屏可开启触屏踏板。
  - **按键前若已暂停，需先按 `Space` 或点“继续”**。暂停状态下切视角通常会推进 1–2 步中性输入（`0` 转角/油门/制动）的控制步，取得目标视角新曝光帧后继续保持暂停，并非零步同时看两视角。
- **场景与碰撞对照**：
  - **直行道路**（`straight`）：前方代理车以 `2 m/s` 沿参考车道前行。
  - **碰撞测试**（`collision`）：前车静止在前方 `9.0 m`；持续加速可触发 PhysX 刚体底盘碰撞告警，提前踩制动可刹停。驶出有效路面报 `outside_contact_domain` 终止，按 `R` 重置。

## 系统组成与时序

- **视觉渲染**：输入仍为 `Street Gaussians`（SG）现成 Waymo `002` 已训练权重（`iteration_50000.pth`），由单独安装的官方 `StreetCrafter`（SC）原生 `StreetGaussianModel` 加载，并由 `StreetGaussianRenderer.render_novel_view` 单帧生成背景 RGB、深度、透明度与天空（SC 内部依赖 `gsplat`、`nvdiffrast`）。旧 SG 天空参数为线性 RGB，SC 接受 logits，兼容转换仅在加载时执行；**本轮未进行 StreetCrafter 训练与偏轨蒸馏**。保留既有相机时序、坐标换算及仿真自车/前车的网格遮挡合成；录制交通流不进入驾驶页。
- **动力学与接触**：`NVIDIA PhysX 5 Vehicle2` 参考车与实采点云拟合的路面/路缘网格接触，支持刚体障碍物底盘碰撞事件；前车按场景走运动学代理。
- **几何 LiDAR**：在 `visible_surface.npz`（250,321 个体素拟合面元）与前车代理网格上做 BVH 射线求交，属于**未设备标定的几何预览**（`hardware_calibrated: false`）。
- **虚拟时序**：物理子步 `10 ms`，执行器延迟 `30 ms`。相机和 LiDAR 均按 `10 Hz` 采样。相机曝光与交付延迟各 `20 ms`，LiDAR 交付延迟 `30 ms`。默认会话按 `50 ms` Tick 推进，可一次请求推进多个 Tick。
- **同步模式**：打开驾驶台的 `/?mode=sync`，或在 `POST /api/sessions` 中传 `{"synchronous_mode":true}`。每次 `POST /api/sessions/{id}/advance` 推进一个 `100 ms` Tick，执行 10 个物理子步。相机按自己的采样时钟触发渲染，响应返回本步采样的相机观测及时间戳。调用方用完这一帧再请求下一步。LiDAR 保留自己的采样与交付时序。以上频率均按仿真时间计算。
- **异步模式**：在驾驶台顶部「仿真模式」选「异步」，也可打开 `/?mode=async` 或创建会话时传 `{"asynchronous_mode":true}`。服务端自行按 `50 ms` 固定步长推进，墙钟以实时速度为目标，渲染慢时仿真也会放慢。相机仍按 `100 ms` 仿真时间采样并触发 SC。客户端用 `POST /api/sessions/{id}/control` 提交控制或 `paused`，用 `GET /api/sessions/{id}` 读取最新快照。切换模式会创建新会话。
- **轨迹窗口**：导出 `roadworld.trace.v1` JSON 仅保留最近约 **60 仿真秒**有限窗口，超过该窗口会丢弃早期帧与指令，是否完整以返回中的 `retention` / `trace_retention` 字段为准，勿声称完整记录全过程。

## 环境、编译与本地路径

- **本地路径与校验范围**（`assets/waymo002-v1/manifest.json` 仅校验**默认 checkpoint 与 `derived_sha256` 派生文件**的 SHA-256，不校验环境或所有输入源文件）：
  - 默认道路资产包：`assets/waymo002-v1/`
  - 默认视觉权重：`/media/yhr/2T/street_gaussians/output/waymo_full_exp/waymo_train_002/trained_model/iteration_50000.pth`
  - 默认按 SG 权重解释天空参数。`--checkpoint` 仅指定文件；若另行测试原生 SC 的天空 logits，须在完整的 `--camera-config` 里指定 `"checkpoint_format": "street_crafter"`。本次线上验收覆盖的是上述 002 权重与立方体天空。
  - 转换源目录：`/media/yhr/2T/street_gaussians/data/waymo/training/002/`（Street Gaussians 转换数据，仅标注对应段 ID `segment-1005081002024129653_5313_150_5333_150_with_camera_labels`；**原始 TFRecord 不可用，勿把转换目录当已核验原始 TFRecord**）
- **SC 运行环境与依赖**（新依赖前缀 `.deps/sc-env`）：
  - 本机使用 Linux x86_64 和支持 CUDA 11.8 的 NVIDIA 驱动。在仓库根目录运行 `./tools/setup_sc.sh` 安装固定版本的源码与依赖；首次编译扩展用 CUDA 11.8 和兼容的 GCC 11 工具链。可用 `ROADWORLD_SC_ROOT` 指定现有 SC 源码目录。安装和启动默认共用 `.deps/sc-env`，用 `ROADWORLD_SC_ENV` 可选择其他前缀。
  - `StreetCrafter` 源代码单独安装，保留上游许可证链接：[StreetCrafter LICENSE](https://github.com/zju3dv/street_crafter/blob/main/LICENSE)（[zju3dv/street_crafter](https://github.com/zju3dv/street_crafter)，非商业科研/教学许可）；原权重来自 [Street Gaussians 项目](https://github.com/zju3dv/street_gaussians)。Waymo 采集数据单独提供，本仓库不包含权重和原始数据。
- **编译原生 PhysX**（`107.3-physx-5.6.1`，需 `cmake`、`ninja`、`clang-18`/`clang++-18`，产物 `.deps/roadworld-physx-build/libroadworld_physx.so`，可用 `ROADWORLD_PHYSX_LIB` 覆盖）：
  ```bash
  ./tools/build_physx.sh
  ```
- **重建道路资产包**（可选，仓库内 `assets/waymo002-v1` 已就绪）：
  ```bash
  ./.deps/sc-env/bin/python tools/build_scene.py \
    --source /media/yhr/2T/street_gaussians/data/waymo/training/002 \
    --training /media/yhr/2T/street_gaussians/output/waymo_full_exp/waymo_train_002 \
    --output assets/waymo002-v1
  ```

## 待验证命令与独立真值边界

以下命令可复验 SC 的实际相机输出、几何扫描和 HTTP 驾驶行为。`./drive.sh` 默认读取 `.runtime/cpuset`（或 `ROADWORLD_CPUSET`）绑核；在本机直接运行 `pytest` 与 `tools/verify_drive.py` 时，保持既有的 `.runtime/cpuset` CPU 亲和（例如本机为 `taskset -c 16-23`，仅适用于当前主机）与源数据本地边界：

```bash
cd /media/yhr/2T/road-world-model
taskset -c 16-23 ./.deps/sc-env/bin/python -m pytest
./.deps/sc-env/bin/python tools/lidar_verify.py assets/waymo002-v1
./.deps/sc-env/bin/python -m tools.camera_smoke \
  --scene assets/waymo002-v1 \
  --checkpoint /media/yhr/2T/street_gaussians/output/waymo_full_exp/waymo_train_002/trained_model/iteration_50000.pth \
  --output .deps/camera-smoke
# 以下 HTTP 闭环与前端检查需先启动 ./drive.sh（http://127.0.0.1:8927）
taskset -c 16-23 ./.deps/sc-env/bin/python tools/verify_drive.py --url http://127.0.0.1:8927
```

**已知边界**：
- **偏轨画质与未训练边界**：输入权重训练帧为 `[0, 198]`，本轮未做 StreetCrafter 训练与偏轨蒸馏；大角度偏航和车外跟拍可能出现空洞或模糊，已在 Waymo 002 同位姿样例上对比更换前后的图像与遮挡，尚缺独立偏轨实采验证。
- **几何拟合与传感器近似**：接触网格（`X∈[4.0, 96.0] m, Y∈[-3.05, 8.25] m`，`x>55 m` 右侧路肩已剔除）与 LiDAR 面元均由实采点云拟合；`lidar_verify.py` 仅作同行程留出帧 `[10..70]` 对比，逐束时刻使用虚拟扫描配置，缺少原始逐束时间、反射强度与实车空回波真值（未命中仅返回 `unknown_coverage`）。
- **动力学未实车标定**：路面摩擦系数（`null`）与 PhysX 参考车动力学参数均为仿真设定，前车按场景走运动学代理，不等同实车碰撞或实车力学标定结果。

## 驾驶台相机

默认使用车载前向视角，输出与道路包指定的采集相机标定一致。Waymo 002 使用 `FRONT` 相机的 **1920 × 1280**，浏览器按原始比例缩放显示。可以切换车后跟拍，也可以用 `./drive.sh --camera-width 768` 让后端按比例降低出帧分辨率。

## 实采道路资产预览

驾驶台的「道路资产」入口在新标签页打开预览。可以独立查看 3DGS、物理网格，或在同一视角叠加检查。点击网格读取仿真路面高程与法向。Waymo 002 的「定位路缘」可直接跳到一个有接触三角面的样例。

在已有 StreetCrafter 环境和道路包的 checkout 中构建一次：

```bash
npm ci --prefix web/preview
npm run build --prefix web/preview
./.deps/sc-env/bin/python -m pip install --target .runtime/preview-python --no-deps 'trimesh==4.8.3'
PYTHONPATH="$PWD/.runtime/preview-python" ./.deps/sc-env/bin/python -m tools.build_preview
./drive.sh
```

导出器用 StreetCrafter 的背景 PLY 导出和道路 manifest 指定的 PhysX 接触网格生成预览。Waymo 002 的 PLY 约 147 MiB，浏览器需要 WebGL2。生成文件位于 `web/preview/data/`，随本地服务读取。页面会核对预览和当前仿真实例的道路包、接触网格与权重指纹。Spark 显示静态重建背景，闭环相机继续使用 StreetCrafter。远离采集路径时，自由视角可能出现模糊或空洞。

## 相机录制与倒车

选择「车载前向」或「车后跟拍」，打开「开始任务」菜单，选择「不录制」或「录制相机」。结束时点「结束任务」或「结束并保存」。录制期间使用同一台相机，暂停期间没有新的仿真采样就不会写入新帧。重置、仿真终止或正常关闭会话时也会收尾。相机帧由后台线程保存。排队的帧与索引写完后页面才开放 ZIP 下载，本机原始文件保存在 `.artifacts/recordings/<录制 ID>/`。可以用 `--recordings-dir` 指定目录。

每份文件包含原始 JPEG、逐帧时间戳与相机位姿的 `frames.jsonl`、以及汇总 `manifest.json`。快速推进时，录制会保留全量相机采样，LiDAR 沿用既有采样设置。直接强制结束进程时，已写出的 JPEG 和逐帧索引仍在目录中，可从原文件恢复。

按 `G` 切换 D／R，再按 `W` / `↑` 给油。`S` / `↓` 仍是制动，切挡时会先减速再改变行驶方向。倒车需要用本提交的原生源文件重新编译 PhysX 适配库。

## 配置可替换组件

不传 `--components` 时，沿用 StreetCrafter、PhysX Vehicle2 和原有驾驶台控制。启动时用 JSON 文件独立选择三个组件。下面只切换控制源，其余保持默认。

```json
{
  "control_source": { "provider": "external" }
}
```

```bash
./drive.sh --components components.json
```

`/api/status` 返回实际加载的 provider。配置来自本机操作者。自定义 provider 采用 `python_module:factory`，模块须安装在服务的 Python 环境中。自定义条目可配 `options`，按关键字参数交给对应工厂。内置组件继续用既有启动参数配置。

| 配置键 | 内置 provider | 自定义工厂接口 |
|---|---|---|
| `renderer` | `streetcrafter` | `factory(package, manifest, calibration, *, checkpoint=None, **options)` → `(相机对象, 资产来源信息)`。提供 `width`、`height`、`K` 和 `draw(world_from_ego, sample_time_s, *, world_from_camera=None)`，返回 `CameraFrame`（uint8 RGB、米制光轴 Z 深度、alpha、相机位姿与时间）。跟拍用显式相机位姿，车载视角从车身位姿和标定外参求得。适配器负责选择、加载并校验资产格式。`--checkpoint` 是可选的资产覆盖参数，由所选适配器解释。闭环继续统一做动态车辆合成和 JPEG 编码。 |
| `simulator` | `physx` | `factory(vertices, triangles, spawn, yaw, *, actors, **options)` → 新车辆仿真实例。提供 `state() -> WorldState`、`step(control: VehicleControl, dt_s) -> WorldState`、`set_actor_target(actor_id, position, yaw)`、`close()`。输入按米、弧度和 10 ms 物理子步，支持倒车的适配器声明 `supports_reverse`。每次新建或重置会话创建独立实例。 |
| `control_source` | `manual`、`external` | `factory(**options)` → 每次运行独立的 `plan(observation)`。每收到一帧已交付相机图像，在下一控制 Tick 传入 `run_id`、`tick`、`time_s`、`vehicle`（包含 `bus`）、`camera.stamp`、`camera.jpeg` 和最近已交付的 `lidar`（可能为空）。返回 `VehicleControl` 或同字段字典。首帧前用中性控制，算法异常时停止该次运行。进程内算法调用会占用该会话的 Tick。 |

**独立进程 Planner** 用 `external`。创建 `synchronous_mode: true` 的会话，先用无 `control` 的 `advance` 取首帧。按返回的观测 URL 读取 JPEG、几何 LiDAR，从快照读取 `vehicle.bus`。算法准备好后，用同一会话的 `run_id`、当前 `expected_tick` 和输出的 `control` 请求下一步。外部模式没有场景预设驾驶，模型启动前不会自动给油。已交付的 LiDAR 可能早于相机，按各自的采样和交付时间对齐。

三种组件共享米制道路坐标系。替换控制源时保留固定仿真时钟、执行器延迟及录制路径，几何 LiDAR 使用道路面的独立观测链。

### 平台数据协议 v1

协议由 `roadworld.protocol` 定义。HTTP 仍使用原有 `vehicle`、`actor`、`control` 和 `observations` 字段。会话快照、追踪、观测头和相机录制加入 `protocol_version`、`session_id`、`run_id`、`frame_id`，旧录制的读取路径不变。

- **世界状态** · `WorldState(vehicle, actors)` 中的前车用平台 actor ID 查找。右手系 `road_world` 为 X 前、Y 左、Z 上，位置用米，姿态用 body-to-world 的 XYZW 单位四元数。自车总线统一 `speed_mps`、`longitudinal_speed_mps`、`yaw_rate_rad_s`、`front_steer_rad`、`gear`。轮子数量由车辆提供，参考车辆按左前、右前、左后、右后排序。接触的 `actor_id` 指向平台对象，地面接触为 null。各适配器可以附带诊断字段。PhysX 适配层将障碍物索引映射为 actor ID，并负责弧度到原生归一化转向的转换。
- **传感器观测** · 图像合成前使用 `CameraFrame` 的 RGB8、光轴深度（米）和 alpha。对外相机传输为 JPEG，随帧给出内参、相机位姿、尺寸、`sensor_id`、`sequence` 和 `encoding`。几何 LiDAR 传输为 JSON，点使用世界坐标。序号按传感器种类在同一次 run 内递增。所有时间是从 run 开始的仿真秒。每条观测保留 `sample_start_s`、`sample_end_s` 和 `delivery_time_s`，录制逐帧索引沿用同一观测头。
- **控制** · `VehicleControl` 的转向是弧度、左转为正，油门与制动为 [0, 1]，挡位为 `forward` / `reverse`。同一个校验入口接收 HTTP 和进程内算法输出。执行记录分别保存请求 Tick、生成时间、可用时间、计划生效时间和实际物理生效时间。

接口分层参考 [CARLA 的世界快照、传感器和车辆控制](https://carla.readthedocs.io/en/latest/python_api/)、[ASAM OSI 对测量时间和数据可用时间的区分](https://www.asam.net/static_downloads/ASAM_OSI_reference-documentation_v3.5.0/structosi3_1_1SensorData.html)，以及 [aiSim 的外部渲染、车辆动力学和传感器接口](https://aimotive.com/en/aisim-specifications)。平台 v1 使用本项目的 Python 与 HTTP 数据格式。

### 同道路换后端

`POST /api/sessions` 的 `"scenario":"solo"` 只生成自车。直行、分叉、碰撞场景各自声明前车，Simulator 工厂收到的是场景的 `ScenarioActor` 列表。平台状态可表示零参与者和非四轮车型。

- 网格相机 provider 为 `roadworld.mesh_camera:open_camera`。在隔离环境安装 Pyrender，启动前设置 `PYOPENGL_PLATFORM=egl`。它直接加载路包的接触网格，以 OpenGL 输出 RGB 和光轴深度。画面用于几何闭环对照。
- Chrono provider 为 `roadworld.chrono_adapter:ChronoSimulator`。用独立 Python 3.12 环境安装含 Vehicle 模块的 Project Chrono 发布构建，例如 `projectchrono::pychrono=9.0.1=py312hf1de3a3_6463`。配置 `options.python` 指向该环境的 Python；手动解包官方 SDK 时另传 `sdk_prefix`。它用 HMMWV 动力学、刚性轮胎及 Bullet 碰撞。车身采用与 PhysX 参考车等尺寸的碰撞盒，过滤自车轮胎与该盒之间的接触。它加载同一三角网为刚性地形，10 ms 平台物理步内用 1 ms 内部步长。此适配器支持前进、转向和制动。
- 用 `python -m tools.compare_backends --baseline URL --renderer URL --simulator URL --out .artifacts/backend-comparison` 运行对照。每个服务使用同一个路包和相同的 `--camera-width`。支持先测任一候选。Chrono 与 PhysX 使用不同的参考车型，实测差异不能归因于求解器本身。

### 场景编辑器

驾驶台的「场景编辑器」入口也可直接打开 [本机场景编辑器](http://127.0.0.1:8927/scenario-editor/)。在实采接触网格的俯视图放置自车与前车，调整前车初速、制动触发时间、减速度和场景时限。场景可按名称保存在当前浏览器。运行结束后驾驶台显示碰撞、最小中心距、制动触发时间与刹停位置，轨迹导出包含场景定义和判据。

文件交换复用 `scenariogeneration`。当前 `.xosc` 范围为 OpenSCENARIO XML 1.0 的两个参考车辆、世界坐标起点、初始速度、按仿真时间触发的线性制动和定时结束。下载的 OpenDRIVE 1.7 `.xodr` 是同坐标系的参考道路，用于配套交换。闭环仍使用实采接触网格，参考道路的车道、断面及拓扑未做实测重建。前车沿给定航向按脚本运动，自车沿用手动或外部控制源。

### esminiLib 场景执行验证

这个独立入口在 esmini 官方 `e6mini.xodr` 上复用切入场景的换道动作。宿主用 PhysX Vehicle2 解算自车，esminiLib 编排运动学旁车。运行先检查原版时距用例，再在同一个距离触发用例中对比正常接近和提前制动。

将 [esmini v3.12.1 Linux demo](https://github.com/esmini/esmini/releases/tag/v3.12.1) 解压到 `.deps/esmini-3.12.1/`，或将解压后的 `esmini-demo` 目录传给 `--esmini`。适配器校验该发布包的动态库，以匹配 C ABI。使用已有含 NumPy 的 PhysX 运行环境：

```bash
./.deps/sc-env/bin/python tools/verify_esmini_cutin.py
```

默认在 `.artifacts/esmini-cutin/` 写入逐步 CSV、派生 `.xosc` 和 `summary.json`。CSV 每行记录该步发布的上一已提交自车状态、esmini 回读状态以及同一步生效的旁车姿态。该入口使用由 OpenDRIVE 采样生成的测试接触带。Waymo 场景编辑器和实采路网对齐属于单独的集成。

驾驶台的 [旁车切入编辑器](http://127.0.0.1:8927/scenario-editor/cutin.html) 使用同一个执行器。可调整两车车道与道路里程、旁车速度、切入阈值、提前制动时间和运行时长。一次运行会产生两组轨迹，页面可切换结果并跳到触发帧。草稿保存在当前浏览器。车道视图按 e6mini 路网的道路坐标展开。
