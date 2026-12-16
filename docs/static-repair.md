# 静态遮挡修复与证据复查

用其他机位的已标定静态颜色，恢复留出画面中被指定掩码挡住的部分。先看 `support.png` 确认哪里有依据，再把 `projected.png`、`repaired.png` 与 `reference.png` 对照。黑色有三种可能，分别是原图动态或无效区域已被清零、请求修复但缺证据、实际采样颜色接近黑。请用掩码和来源区分。

这是离线 RGB 实验。工具只读点云道路、标定图像包和目标机位，不写回采集数据，不增加或改动视觉深度、接触网格、车辆遮挡、扫描和控制器输入。它不能证明被真车持续挡住的物体原本是什么，也不能从未观测区域推断新几何。

## 运行

从项目根目录用已有 Python 3.10 CPU 环境执行。依赖见 [requirements-cpu.txt](../requirements-cpu.txt)。无需模型权重。输出目录必须是新路径，且位于道路、源图像和纹理包目录外。

用廊桥样例从空目录开始。用 `build_reference_world.py` 生成合成道路与标定图像。已有 [工作台样例](verification.md) 时可直接把 `lab` 指向 `assets/generated/lab` 并跳过生成。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
lab=/tmp/roadworld-repair-lab
python tools/build_reference_world.py --root "$lab"
python tools/repair_view.py --world "$lab/worlds/arc-bay" \
  --appearance-dir "$lab/appearance" --rig "$lab/inputs/arc-bay/checks.json" \
  --frames axis-9,offset-9,axis-93,offset-93 --out /tmp/roadworld-repair-arc
```

实采需要本地已有的转换序列及对应版本道路包。`WAYMO_TRAINING` 指向含 `031`、`173` 子目录的本机输入根目录。原始数据不随工具分发。

```bash
for road in 031 173
do
  python tools/repair_view.py --world "assets/generated/worlds/lidar-$road" \
    --appearance-dir assets/generated/appearance --converted "$WAYMO_TRAINING/$road" \
    --frames 9@0,29@0,49@0,69@0,89@0,109@0 --out "/tmp/roadworld-repair-$road"
done
```

默认掩码与内容无关。中心矩形占宽度的 3/8 到 5/8、高度的 1/2 到 3/4，左上矩形占两方向的 1/8 到 1/4，起止坐标向下取整，右、下不含。也可传 `--mask hole.png`，使用与**去畸变缩放后的画面**相同尺寸的单通道二值 PNG。白色 255 指待修区域，黑色 0 保留输入，整批共用此掩码。实采示例为 960 × 640，廊桥为 640 × 400。

录制道路要求证明检查帧使用保留的扫描或位于建图扫描集之外。所有传感器中与目标同 `capture_id` 的来源、同一图像文件摘要及重复曝光都拒绝。拆分依赖输入元数据和文件身份，不能识别被改名再编码且伪造采集 ID 的副本。合成机位和训练图像分开，几何留出记为 `unknown`。

## 颜色从哪里来

1. 目标只使用已有点面或网格支撑的正光轴 Z，单位为米。排除目标天空、视觉扩展和无深度的补色假设。投影以像素中心 `(x + 0.5, y + 0.5)` 计算。目标 RGB 和标签只参与掩码外保留及事后评分。
2. 沿用 [原投影相机](../roadworld/appearance.py) 的选帧、可见性、主/备用相机次序与距离权重。每个来源必须是静态样本，光轴深度差不得超过现有的 `0.24 + 2 × z / width` 米。逐像素核对原投影的支持、来源位和 RGB，发现不一致就停止，不交付部分结果。
3. 在原有供色点的四个相邻像素均通过静态和深度检查时，用双线性颜色代替单个像素。任一检查失败就保留该来源的原采样。没有原投影支持的像素保持空缺。[extended_color](../roadworld/extended_color.py) 会继续查找其他机位，这里不扩大候选范围。
4. `--shift-left-m` 默认为 1。负对照只偏移取色变换，目标深度、原选帧和距离权重不变。误差在正常与错位都能取到颜色的静态交集比较。错位后仍可能有多帧一致的颜色，例如均匀路面。
5. 源图像包可能把较粗的视觉扩展层深度烘入静态图层。逐个重绘供色机位的主深度，检查烘入值并标出涉及扩展层的采样邻域。需要严格排除此类来源时，只看 `scores.primary_sources` 与 `scores.primary_projected`。

参考 [Deep Blending 作者项目](https://www-sop.inria.fr/reves/publis/2018/HPPFDB18/) 对多视角贡献进行分解，项目页提供代码与数据入口。本实现保留既有投影权重，未学习融合模型。首轮双源检查借鉴 [Polarimetric PatchMatch 的几何一致性方法](https://openaccess.thecvf.com/content/WACV2024/papers/Zhao_Polarimetric_PatchMatch_Multi-View_Stereo_WACV_2024_paper.pdf#page=4)，只使用深度往返检查，没有偏振输入。[SPIn-NeRF 作者项目](https://spinnerf3d.github.io/) 提供同场景有无物体的配对采集设计。本地两条实采道路缺少这类独立无遮挡参照，评价范围止于人工遮挡下原本可见的静态像素。上述外部数据和模型均未用于本次运行。

## 读取结果

- `summary.json` 仅包含固定字段、实采或合成标志、帧数、负对照位移、计数及分数，适合单独用于界面。空域的 MAE 为 `null`。没有道路名、帧 ID、文件路径、摘要、位姿和图像。
- `report.json` 是本地详证，记录版本、校验摘要、相机内外参、来源、留出状态、逐帧和汇总结果。每帧按输入次序保存到 `000/`、`001/` 等。详证和帧目录可能含采集内容，按原数据权限保留在本机。
- `input.png` 已遮挡，`mask.png` 白色为请求区域。`reference.png` 是经标定校正且动态与无效区域已清零的目标参考。`projected.png` 是原投影，`repaired.png` 是候选。输入掩码外保持不变。
- `support.png` 白色为有投影来源，`risk.png` 白色为有审查标记，`source_context.png` 白色表示至少一个来源使用了扩展深度邻域。三者互相独立判读。标记不等同于已知错误。
- `evidence.npz` 用 `allow_pickle=False` 读取。`flat` 是掩码内像素在整帧的行优先扁平索引。每行的 `reason` 为 0 有来源、1 无主深度、2 无可见静态来源。`target_layer` 为 0 排除、1 静态、2 天空。`target_z_m` 是参与查询的已有光轴深度。`native_source` 沿用投影相机的来源码。
- `indices[j]` 指向纹理包第几个视角。若 `contributors & (1 << j)` 非零，`uv[:,j]` 给出源图连续坐标，`weights[:,j]` 是归一化前权重，`dz_m[:,j]` 是源中心样本与预测深度的绝对差。`interpolated` 和 `source_context` 按同一位序记录双线性及扩展层。按位序累加颜色乘权重，再除以权重和取最近偶数舍入。`shifted_` 前缀记录负对照，共用 `flat` 和 `indices`。
- `risk` 可按位组合。1 仅一时刻，2 各通道来源颜色跨度的平均值超过 20，4 至少一个来源回退最近邻，8 使用备用相机，16 目标网格支撑。`confidence` 以独立曝光时刻数、深度降权比例和颜色分歧排序，不是概率。颜色分歧尺度沿用项目 `parallax.MAX_COST` 的量级，没有外部验收含义。

检查一个实际像素的来源，下面默认选第一个支持像素。

```python
import json
from pathlib import Path
import numpy as np

root = Path("/tmp/roadworld-repair-arc")
report = json.loads((root / "report.json").read_text())
with np.load(root / "000/evidence.npz", allow_pickle=False) as a:
    hits = np.flatnonzero(a["reason"] == 0)
    if hits.size:
        r = hits[0]
        print("y, x", divmod(int(a["flat"][r]), report["rows"][0]["size"][0]))
        for j, source in enumerate(a["indices"]):
            if int(a["contributors"][r]) & (1 << j):
                print(report["donors"][str(source)]["frame"], a["uv"][r, j], a["weights"][r, j])
```

## 复验与限制

首轮在 031、173 的 7、27、47、67、87、107 号前视曝光做双源一致性筛选。它在自己的支持域优于单帧供色，却输给同域原投影。031 的原投影与双源 MAE 为 2.897 和 3.369，173 为 2.678 和 2.763。031 有 42,068 个原投影可评分像素因双源四邻域深度条件失去支持，路面呈条纹。固定双源配对和权重，仅把双线性换回最近邻，两路误差还会上升。因此保留原投影的来源与权重，只改变合规邻域的采样。

下表使用运行示例中另外选定的 12 个实采和 4 个合成曝光。分母是遮挡内目标静态像素。颜色误差为所有可评分像素的 RGB 通道绝对差之和除以三倍像素数，量程 0–255。主比较包含所有未改变的支持像素。最后一列另用正常与错位的共同支持域。

| 道路 | 支持 / 静态 | 静态覆盖 | 首个合规来源 | 原投影 → 修复 | 正常 → 左移 1 m |
|---|---:|---:|---:|---:|---:|
| 031 | 158,778 / 274,677 | 57.81% | 4.209 | 3.478 → 3.406 | 2.510 → 13.376 |
| 173 | 124,363 / 140,224 | 88.69% | 3.669 | 3.253 → 3.174 | 2.718 → 9.902 |
| 合成廊桥 | 65,073 / 69,090 | 94.19% | 5.703 | 5.029 → 4.858 | 4.280 → 14.188 |

逐帧 MAE 都下降，收益较小，覆盖未增加。剔除源侧扩展后，031 的 153,000 个像素从 3.347 降至 3.275，173 的 123,052 个像素从 3.239 降至 3.160。标记风险和未标记像素的 MAE 分别为 031 的 4.209 与 2.007，173 的 3.930 与 2.776。标记是审查线索，不能据此把无标记像素判成正确。

031 仍缺 115,899 个目标静态像素，173 仍缺 15,861 个。173 另外有 38,732 个取到颜色但缺静态真值的像素，其中 42 个落在目标天空掩码，说明几何和图层可能冲突。原图被排除的动态区域缺少无遮挡参照，不能计为恢复成功。确认曝光与开发曝光共享道路、相机和采集链，帧间相关。该结果没有验证独立道路、真实去车后的像素、离轨机位或几何精度。

```bash
python -m pytest -q tests/test_static_repair.py tests/test_appearance.py tests/test_parallax.py
```
