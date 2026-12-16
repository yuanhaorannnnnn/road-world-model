# 从道路采集到多世界评测

[工作台](studio.md) · [多车事件与驾驶对照](traffic-events.md) · [实验范围](verification.md) · [湖岸街区](district.md) · [静态修复](static-repair.md) · [车体修复](actor-repair.md)

## 先把一次驾驶变成可以复查的实验

用已配置好的 `./studio.sh --lab --port 8930` 启动本机程序样例，从[世界库](http://127.0.0.1:8930/)进入「海湾廊桥」。样例和已有实采道路分开。要在已准备的本机库上做同样的实验，去掉 `--lab`。下表列出七个可以单独检查的环节。需要相机标定、扫描、重建权重或对象采集数据的入口只在相应服务和输入可用时出现。

| 想知道什么 | 从哪里进入 | 能检查的内容 |
| --- | --- | --- |
| 如何把自己的采集转成可驾驶道路 | 世界库 → 道路重建 | 相机分布、点云、物理表面、留出图像、训练和版本注册。需要已知尺度和外参 |
| 一次制动究竟何时起作用 | 反事实分支 | 从同一分支和时刻改变输入，查看观测、命令、生效及运动的先后 |
| 旁车是否会回应自车 | 多车编排 | 分清定时动作、按条件切入、跟驰和实采轨迹回放。固定轨迹不会响应自车 |
| 把物体移到另一处，遮挡会怎样变化 | 多车编排中的对象选择及预览 | 检查可见部分、刚体姿态与对应外观。未拍到的背面、变形或行为意图不能由此求出 |
| 一离开采集轨迹，哪些像素还可信 | 取景或分支画面 → 偏轨扫描 | 区分几何支撑、标定投色、学习颜色与插值。看起来连续的颜色也可能缺少深度 |
| 如何复用一段中文实验描述 | 多车编排 → 场景描述 | 本地规则解析。先看预览，再应用到场景。无法识别的句子会提示更改 |
| 换一条路是否仍能复现 | 多车编排 → 批量评测 | 固定计划、世界版本、控制器和物理构建。将完成、中断、未到达及不支持分开 |

可直接使用以下一组输入。

> 清空交通。时长 14 秒。<br>
> 前方 20 米，向左偏 3.5 米，放一辆蓝色轿车，速度 4 米每秒，纵距小于 16 米时用 3 秒切入。<br>
> 对照 2.5 秒自车制动 72%。

1. 查看起点、两车朝向、间距和车身位置。比较预览与运行结果。车身能放下不代表后续路线有支撑。
2. 查看两组在同一时刻的速度、间距和车道关系。在反事实分支再复制一组相同输入作为重复对照。提前制动改变了是否触发切入，不自动证明道路几何正确。
3. 增加扫描反馈和屏蔽扫描两种条件。在相同路线、相同初始状态中观察首次指令差异。两种条件都制动时，保留其他障碍和缺测的可能性。
4. 在另一条路上重试，或在批量评测中同时选择多条路。镜像改变的是参与者相对位置及朝向。遇到道路边界，保留终止前的实际帧。

本地命令行可复跑已导出的计划。`library` 内必须有计划引用的每个版本，`trial-a` 首次运行前应不存在。中断后使用第二条继续，完成后使用第三条对照。导入计划不会从报告里加载任意代码。

```bash
python -m tools.benchmark run --plan plan.json --worlds-dir library --out trial-a
python -m tools.benchmark resume trial-a --worlds-dir library
python -m tools.benchmark audit trial-a/evidence.zip --worlds-dir library
```

去掉最后一条的 `--worlds-dir library` 可核查记录本身。提供本机原始道路包才会重新执行试验。检查输出的 `verified`、`replayed`、`counts` 和 `mismatches`。完成数与可重复轨迹数的分母不同。

## 用同一组相机比较两个重建版本

已有标定的本机采集包可通过「道路重建」导入。制作 ZIP 的输入约定见 [pack_capture](../tools/pack_capture.py) 与 [capture_bundle](../roadworld/capture_bundle.py)。其中的静态米制道路需要坐标和尺度，图像需要相机内外参、采集时刻和遮罩。先保留检查帧，再拟合或训练。缺少这些信息的单张照片不能直接建立可计量的道路。采集包和带留出证据的版本可能包含实拍影像。

使用 `./studio.sh --gsplat --port 8930` 可以单独启动已安装的 [gsplat 环境](../environment-gsplat.yml)。该路径处理兼容的背景及天空，使用 Torch 和 gsplat 训练、推理、输出可移植图层。[GPU 相机](gpu-camera.md)直接读取完整高斯图层或已绑定的静态高斯权重。原 StreetCrafter 工程可用于独立诊断与训练。训练方法不同的进度文件不能互相续跑。

以下示例假设当前目录能访问准备好的 `road`、`appearance`、`source` 和留出标定 `source/checks.json`。`fit-a`、`check-a`、`layers/demo-a` 是不同的新目录。只处理自己可信、获准使用的本机数据。

```bash
python -m tools.train_world --gsplat --world road --appearance appearance \
  --out fit-a --width 640 --steps 960 --primitives 320000 --seed 17 --degree 1
python -m tools.verify_reconstruction --world road --appearance appearance \
  --source source --rig source/checks.json --fit fit-a --out check-a --gsplat
python -m tools.package_splats --world road --appearance appearance --fit fit-a \
  --out layers/demo-a --id demo-a
```

训练中使用 Ctrl+C 请求安全暂停。用相同输入和参数追加 `--resume` 继续。打包时如确实需要随版本保存本机画面对照，可追加 `--checks check-a`。使用另一配方得到 `check-b` 后，在 CPU 环境也可比较。

```bash
python -m tools.compare_fits --check prior check-a --check next check-b \
  --role gaussian --out compare-gaussian.json
python -m tools.compare_fits --check prior check-a --check next check-b \
  --role layered --out compare-layered.json
```

每个 `--check` 指向一个已验证的原始检查目录。工具先按采集时刻和相机配对，回算原始统计，再逐像素核对参照图、标定、相机位姿、掩码、基准图及引导深度。任何一次测量缺帧或输入对不上时停止比较。主输出中的误差按有效像素加权，RGB 通道范围 0–255。

| 字段 | 含义 |
| --- | --- |
| `domains.static` | 全部静态区域，包括某个渲染结果缺少几何的像素 |
| `domains.common` | 点云、投色和**全部**被比较的高斯版本都有深度的静态像素 |
| `domains.other` | 静态区域中不满足上述条件的像素。无样本时误差为 `null` |
| `cameras`、`views` | 分相机和逐帧的表现。先查覆盖减少处、损失增加处，再读总体误差 |

偏移相机和原始参考的差异能揭示对位姿变化的敏感性。真实偏移位置的影像需要另行采集。图像误差也不能说明制动决策是否合理。
