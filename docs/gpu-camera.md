# 仿真任务相机

[工作台](studio.md) · [控制器验证](verification.md) · [苏黎世湖岸](district.md)

同一次曝光里，物理引擎先给出车辆姿态。GPU 结合内外参生成背景、处理遮挡、绘制车身和车轮，再合成可选的车辆外观并用 nvJPEG 编码。控制器在交付时刻看到这张 JPEG。驾驶页默认显示交付原帧。点左下角 **GPU** 查看本帧和近 30 帧耗时、硬件、分辨率、曝光与可读取时刻，或保存整幅原帧。苏黎世可以主动切到「三维街景」观察另一种光照。浏览器重绘不参与驾驶决策、录制和观测摘要。

## 选择环境

需要 Linux x86-64、NVIDIA GPU 和驱动、支持 EGL 的桌面 OpenGL 4.5、CUDA Toolkit（含 nvcc 和 nvJPEG 开发文件）、CMake 3.24 以上、Ninja、支持 C++17 的 CUDA 主机编译器和当前 Python 开发头文件。任务相机的构建使用 [pybind11](https://github.com/pybind/pybind11) 连接 Python 与本机 CUDA 和图形接口。GL/EGL 使用系统开发包。PyTorch 环境自带的 CUDA 运行库不能代替 nvcc。以下命令在仓库根目录执行。先按 [README](../README_zh.md) 构建 PhysX 和 Web 资源。

```bash
# 含直接高斯推理的完整环境。已有兼容环境可跳过创建。
conda env create -p "$PWD/.deps/gsplat-env" -f environment-gsplat.yml
export ROADWORLD_PYTHON="$PWD/.deps/gsplat-env/bin/python"
"$ROADWORLD_PYTHON" -m tools.build_vision
./studio.sh --port 8930
```

仅运行点云、标定纹理与网格样例时，可用安装了 `requirements-cpu.txt` 和 `pybind11` 的 Python 编译相机。这些样例运行时仍需要 GPU。已配置 `.deps/sc-env` 也可以显式选用。启动器优先使用 `ROADWORLD_PYTHON`，然后是默认 gsplat 环境、SC 环境和本地 `.venv`。显式设置 `ROADWORLD_SC_ENV` 可选定另一个 SC 环境。`./studio.sh --gsplat` 保留为独立高斯训练入口。`--cpu` 和旧设置 `ROADWORLD_PORTABLE_SPLATS=1` 已从任务启动中停用。将原命令中的 `--cpu` 移除并撤销旧环境变量。找不到显卡、EGL 与 CUDA 不能共享当前设备、源码和已编译模块不一致时，激活任务会给出失败原因。不会转由 CPU 绘制。

模块位于 `.deps/roadworld-vision/`，与 Python ABI、设备架构和工具链相关。可用 `CUDACXX` 选择 nvcc。跨机编译时由 `--arch` 指定架构，例如 RTX 4090 为 `89`。原生代码、CMake 配置或着色器变更后须重新构建并重启服务。切换旧软件版本时须同时使用相应的源码、Web 构建、依赖和本机模块。保留既有道路目录和实验原件，禁止用新图覆盖旧观测。

## 传感器和时间

| 输入资产 | 任务图像 | 决定车辆遮挡的数据 |
| --- | --- | --- |
| 定向面元 | CUDA 投影与相交 | 受支持的可见面元 |
| 多视角纹理 | CUDA 几何筛选、投色及可选视差 | 标定几何和路面，扩展点云与纯估色不遮挡 |
| 高斯融合 | gsplat 叠加标定图像 | 始终使用引导几何 |
| 静态 SG 或 SC 权重 | 直接读取背景、球谐、姿态与浮点天空，使用 gsplat | 经透明度筛选的光轴期望深度 |
| 程序布景 | EGL / OpenGL 网格与光照 | 保持原道路面元的光轴深度 |
| 实景街区 | EGL / OpenGL 流式网格与材质 | 中心光线的光轴深度，与接触面独立 |

提前准备街区起点、按已知运动方向在后台核验和解码相邻图块。新姿态仍须重新判断可见性。支持 [ARB_sample_locations](https://registry.khronos.org/OpenGL/extensions/ARB/ARB_sample_locations.txt) 的设备对网格颜色采用四个覆盖样本，保留中心样本测深。其他设备仍用 GPU 单样本，实际值见 `mesh_color_samples`。车辆反射取自当前背景的低频光照估计，非光线追踪。相机输出的视觉深度不能证明物理接触、道路配准或实采真值。

`/api/status` 的 `camera` 包含设备、渲染后端、二进制与源码摘要、编解码器。`provider` 是资产或适配入口。历史名称 `streetcrafter` 的任务背景由 gsplat 直接读出。训练与旧的捕获轨迹诊断仍可使用原工程。自行显式配置 `module:factory` 后，外部背景由插件负责，公共车辆合成和编码仍在 GPU，产品不对插件的内部路径作保证。

- 物理步 10 ms，相机每 100 ms 曝光，曝光持续 20 ms，交付再延迟 20 ms。第 1 帧的姿态取 0.010 s，最早 0.040 s 可读，普通闭环控制器在 0.050 s 取得。批量请求可按既有 `observations` 语义选择保留全部传感器样本。
- 时钟独立。驾驶页的相机耗时从发出渲染请求到该帧 JPEG 和元数据可取，包含排队，排除物理、传感器模拟延迟、网络和浏览器。页面 FPS 是浏览器接收并显示新图片的速率。`camera_metrics` 只出现在会话快照，与已交付的运行 ID 和序号绑定。输入包、录制和轨迹均不包含机器用时。
- PhysX、激光雷达、数据准备、无图物理分支和旧档案复算各保留原职责。离线核验已保存的控制器包可不启用 GPU。新同机位包中 `roadworld.gpu.actors.v1` 表示复合时须使用 GPU；旧包按其投影版本重新检查。配对核验逐像素比较标签和颜色，重放跨版本差异会如实报告。

## 行驶中 4K 单相机验收

使用每一组独立的新目录。`--world` 接受任意符合道路包协议的世界。高斯融合与带标定照片的道路需要指定匹配的 `--appearance-dir`。真实驾驶使用源标定，以下测试另存 90° 水平视场、16∶9 的针孔标定，保留原车载外参。

```bash
world=assets/generated/worlds/test-range
out=$(mktemp -d)
"$ROADWORLD_PYTHON" -m tools.benchmark_camera --world "$world" \
  --width 3840 --moving --hz 30 --warm 35 --count 90 --out "$out/moving"
"$ROADWORLD_PYTHON" -m tools.benchmark_camera --check "$out/moving"
```

参考时钟从调用会话推进到 Python 控制器拿到同一帧的 JPEG，另列单相机时间、完整推进时间和冷启动。每次推进包括真实车辆物理与激光扫描。移动测试以纵向速度反馈驱动单车，须检查实际位移和终止原因。30 Hz 是墙钟请求节拍，`--hz 0` 表示不限速。每次请求处理完整相机周期，不跳帧追赶。输出的 `frames.jsonl` 含预热、首尾样本及全部帧摘要和时标。`--check` 离线重算交付、姿态、时钟、分位数与首尾图像。保留全部帧的摘要，JPEG 只保存测量窗口首尾。

同机不同引擎比较时同时记录场景、镜头、渲染设置、输出路径、并行传感器和控制器。车载组报告实际窗口内的交付数除以持续时间。P95 同时输出与本机车载参考一致的向下取整序位和线性插值，比较时保持同一算法。报告应包括最慢帧、50 ms 和 33.33 ms 内的帧数、重复、缺失与乱序。单机单相机测量不能推断多相机、外部分发或跨地图画质等价。
