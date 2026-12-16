# A2 闭环矩阵与离线复核

仅用于仿真。矩阵使用 A1 的 ModelHub、PhysX 和任务相机。下面的命令在仓库根执行。模型目录、依赖和证据均放在 Git 之外。独立工作树可把 ROOT 指向共享资产所在的主仓库。

## 启动与绑定

分别在四个终端执行对应命令。先设置相同的环境。

```bash
ROOT=/media/yhr/2T/road-world-model
A="$ROOT/.deps/adapters-env/bin/python"
M="$ROOT/.artifacts/models"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
"$A" -m tools.adapters.openpilot_policy --host 127.0.0.1 --port 8100 --model-dir "$M/openpilot/v0.10.0" --version v0.10.0
"$A" -m tools.adapters.openpilot_policy --host 127.0.0.1 --port 8101 --model-dir "$M/openpilot/v0.11.0" --version v0.11.0
"$A" -m tools.adapters.tfv5_policy --host 127.0.0.1 --port 8102 --model-dir "$M/tfv5" --version all_towns-0030
"$A" -m tools.adapters.openpilot_policy --host 127.0.0.1 --port 8103 --model-dir "$M/openpilot/v1.0-big" --version v1.0-big
```

适配器默认 CPU。TFv5 可加 `--device cuda`。openpilot 需要 ONNX Runtime 的 CUDAExecutionProvider 才能选 cuda。服务使用单进程串行推理。无需下载 timm 预训练参数或安装 CARLA。仅加载可信的本地权重。

给现有工作台启动命令追加四个独立的 `--model-endpoint http://127.0.0.1:8100/step` 参数，分别使用 8100、8101、8102、8103 端口。只允许启动时列出的地址。用工作台的 Python 环境运行下面的例子，调整服务端口和道路包目录。示例先读取本地包的版本，然后在新启动的服务中各注册一次。现有注册可从 GET /api/models 取回，重复注册会返回 409。

```python
from pathlib import Path
from urllib.request import Request, urlopen
import json

api = "http://127.0.0.1:8080/api/"
def post(path, obj):
    request = Request(api + path, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    with urlopen(request) as response:
        return json.load(response)

from roadworld.worlds import read_package
world = read_package(Path("assets/generated/examples/test-range"), None)
models = []
for i, (key, version) in enumerate([("op10","v0.10.0"), ("op11","v0.11.0"), ("tfv5","all_towns-0030"), ("opbig","v1.0-big")]):
    config = dict(id=key, name=key, version=version, kind="http_external",
                  endpoint=f"http://127.0.0.1:{8100+i}/step", timeout_ms=2000,
                  sensors=["camera","lidar"] if key == "tfv5" else ["camera"])
    Path(key+".json").write_text(json.dumps(config))
    entry = post("models/register", config)
    models.append(dict(id=key, sha256=entry["sha256"]))
spec = dict(schema="roadworld.eval-matrix.v1", width=256, lidar_steps=120,
            worlds=[dict(id=world.key, version=world.version)], models=models,
            scenarios=[dict(id=name, scenario="cutin", path="heading", duration_s=2, offset_m=0,
                            maneuver=dict(trigger_s=t, distance_m=9, speed_mps=2, change_s=1, offset_m=3))
                       for name, t in [("late",0.70), ("early",0.20)]])
Path("spec.json").write_text(json.dumps(spec))
print(post("evaluate/jobs",spec)["id"])
```

ModelHub 的 sha256 锁定注册配置与本机桥接代码。独立服务端的实际模型文件需另外保存 SHA-256。更换服务时同步更新 version、重新注册并刷新配方。请求体仅含 version 与 observation，响应仅含 version 与 control。X-Roadworld-Stream 是每个控制器实例的新随机键，仅供时序隔离。策略接收 JPEG、扫描极坐标、总线及采样时钟，不接收位姿、场景、参与者或目标标签。

## 队列、CLI 与证据

- POST /api/evaluate/jobs 接收配方。GET 同路径返回 jobs，GET /api/evaluate/jobs/{id} 返回任务详情。POST /api/evaluate/jobs/{id}/cancel 发送空 JSON 对象。队列串行执行，最多保留 8 个任务，满时回收最早的终态任务。完成后用 report 和 download 地址获取 report.html 与 ZIP。
- 进度 completed 是已处理格数。counts.completed 只统计完整且两次完全一致的格。启动条件缺失或人工驾驶记 unsupported。执行中断、控制器失败、复跑不一致记 interrupted。取消只保留已处理格的进度，不发布半成品。未触发的切入以 trigger_s=null 表示。
- 默认 width=512、lidar_steps=120。场景支持 straight、branch、collision、solo 和 cutin。模型始终控制自车，path=route 要求存在参考轨迹，切入旁车跟随该轨迹。场景 offset_m 调整自车起点，maneuver.offset_m 是旁车相对道路参考线的偏移。trigger_s 是绝对仿真时间，可按 10 ms 设定，与距离条件 trigger_m 互斥。duration_s 为 0.1–30 秒，步长 50 ms。每份配方最多 128 格、512 对，HTTP 另有限制帧像素与扫描量。
- 内置 image、scan、ego-only 可直接用 GET /api/models 的 id 与 sha256，无需外部进程或注册参数。CLI 与服务使用相同道路包、相机外观目录和版本。输出可以是空目录或新 ZIP。

```bash
python -m tools.evaluate_matrix --spec spec.json --library assets/generated/examples --out matrix.zip \
  --model-endpoint http://127.0.0.1:8100/step --register op10.json \
  --model-endpoint http://127.0.0.1:8101/step --register op11.json \
  --model-endpoint http://127.0.0.1:8102/step --register tfv5.json \
  --model-endpoint http://127.0.0.1:8103/step --register opbig.json
python -m tools.evaluate_matrix --verify matrix.zip
python -m tools.evaluate_matrix --verify report.html
```

ZIP 内的 manifest.json 记录配方、绑定、构建、逐格结果和文件摘要。traces/ 含 10 ms 运动样本、传感器摘要、JPEG 缩略图、总线、指令、实际执行时间和事件。相同复跑保存第二次摘要，发生分歧时保留两份轨迹。pairs/ 含首个差异附近的双前视图。同机位指同一车载相机安装位置，车辆分离后世界位姿可能不同。未存完整原始传感器流。离线校验 ZIP 或目录会重算格状态、指标、差异和 HTML。单独校验 HTML 仅检查嵌入清单和展示一致性。校验不能替代可信外部摘要或重新仿真。

差值方向为 B − A。仅比较同世界内同场景换模型或同模型换场景，按共同时间点精确比较。输入时刻是策略读取时刻，最早 50 ms，之后每 100 ms 一次。首个输入差异含总线，另列相机和扫描的首次差异。执行时刻取两端实际生效记录，缺失时保留计划时间。不同模型可能先产生不同指令，后续画面才分离。起点变化也可能使运动先分离。时序证据本身不能证明唯一因果来源。

## 固定转换与限制

- openpilot 将前视 JPEG 缩放到 512×256，按 [上游 luma 排列](https://github.com/commaai/openpilot/blob/v0.10.0/selfdrive/modeld/transforms/loadyuv.cl) 生成 I420 的 Y00、Y10、Y01、Y11、U、V。宽窄输入共用画面，无独立宽角标定。按 200 ms 间隔取前帧和 25 步特征，缺帧补零。两版 desire 或 desire_pulse 均置零，traffic_convention 固定为 [1,0]。两份策略均输出单个 33×15 的 plan 均值及其对数尺度，无独立曲率头。取第 8 号索引即 625 ms 处的预测，参考 [上游曲率公式](https://github.com/commaai/openpilot/blob/v0.10.0/selfdrive/controls/lib/drive_helpers.py)，使用 (2 × yaw / 0.625 − 初始 yaw_rate) / max(车速, 2)，转为 Roadworld 左正方向时反号。纵向为预测加速度加上预测速度误差除以 2 秒。
- v1.0-big 目录内的 `big_driving_supercombo.onnx` 自动优先于双文件模式。每次输入两路相同前视图，action_t 两项均设为 0.625 s。三组 state 队列按流键隔离，时间不递增时从全零重启，每步回填三组 next_state。最多保留最近 32 个流。通过元数据取出 plan 与原始四维 action，统一用上述 plan 跟踪器出指令，action 留作诊断。按工作台的 10 Hz 前向，不补造帧。
- TFv5 采用 all_towns 的 RegNet、四级融合、Transformer decoder、航点 GRU 和速度分类头。RGB 先缩放至 1024×512，去掉底部 128 行。按预览 LiDAR 的 1.95 m 安装高度还原命中点，Y 反号。按 config.json 在 ±32 m 范围内以 4 px/m 栅格化，按 0.2 m 分层，每格截断至 5 个点并归一化。use_ground_plane=0 和首层单通道权重要求只送地上层。无扫描时输入全零。固定 LANEFOLLOW 与前方 25 m 目标点，不含真实导航。取第 3 个航点做纯追踪，目标速度用 8 个类别的概率期望，速度误差除以 2 秒。
- 两者统一用 2.8 m 轴距的自行车模型换算转角，限制 ±30°，油门与制动分别按 3、6 m/s² 饱和。以上跟踪器仅用于同一仿真平台的条件对照，未做实车标定。

## 复验

在具备 PhysX 的环境设置 ROADWORLD_PHYSX_LIB 和 ROADWORLD_MODELS。执行 `python -m pytest tests/test_task_a1.py tests/test_task_a2.py -q -s`。A2 复用 A1 测试相机与进程内 HTTP 报文，真实权重测试打印同一观测的单模态对照、5 次预热后计时样本及中位数。缺少权重或推理依赖时检查跳过项。宿主机验收另需真实 GPU 任务相机、四个 TCP 端口、外部策略超时与取消、API 和 CLI 同配方核验。
