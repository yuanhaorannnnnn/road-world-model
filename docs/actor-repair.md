# 修复车体可见区的颜色

适合处理已知某几帧有坏色块、其他时刻还能看到同一位置的刚性车体。先在 **fit 裁剪图** 上标出损伤矩形，再用别的时间组重投影。只修改新版本 `object.npz` 中的 `source_colours[:, :3]`。原采集、原拟合、Gaussian 本体的颜色与透明度、图集透明度、深度矩、车体尺寸和几何都保留。没有新表面、深度、碰撞体或扫描回波。缺失的背面、挡住的轮胎和破碎的轮廓仍未知。

## 从已有资产生成候选

在仓库根目录、已安装 CPU 依赖的 Python 环境执行。准备与原训练逐项匹配的采集目录和未修复的拟合目录。以下标注举例用的是本地 173 号记录中 10 号车的一个训练裁剪，替换成自己的图片编号和坐标。**只标真正损伤的区域**，同一批已知坏框要一并列出，以免相互借色。

```json
{
  "schema": "roadworld.actor-defects.v1",
  "regions": [
    {"capture_id": "4", "camera_id": "0", "box": [41, 40, 65, 84]}
  ]
}
```

保存为 `boxes.json`。`box` 顺序为左、上、右、下，单位为裁剪图像素，左上含、右下不含。重叠框取并集。只能引用 `actor.json` 中的 `fit` 组，不能引用 `check`。一次最多 4,096 个框、2,000,000 个待检查像素。手动候选始终写新目录。

```bash
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES=''
python tools/repair_actor.py --capture capture --run trained --regions boxes.json --out candidate
python tools/repair_actor.py --capture capture --run trained --audit candidate
python tools/repair_actor.py --capture capture --run trained --regions boxes.json --estimator single --out strict
python tools/repair_actor.py --capture capture --run trained --detect --out diagnosis
python tools/repair_actor.py --capture capture --run trained --audit diagnosis
python tools/repair_actor.py --capture capture --run trained --detect --conservative --out guarded
python tools/repair_actor.py --capture capture --run trained --audit guarded
```

- 默认 `mean` 取所有有效供体等权平均，按 RGB 码值分通道取整，属于估计色。即使只有一个有效供体，或多个供体意见不一致，也会提出候选。分别看 `one_available` 和 `conflicting`。需要一致证据时再对照 `single`。
- `single` 取各通道中位数附近的一名真实供体，要求至少两个时间组在三个通道上的最大差均不超过 24 个码值，且支持者占有效供体的严格多数。它能追到一处原像素，但仍可能从相邻表面取色。
- `--detect` 仅输出 `diagnostic.json`、`provenance.npz` 和留出对照，不输出可加载模型。它要求跨时多数、最大通道残差至少 64，并且 3×3 邻域至少 5 个候选。反光、文字、姿态误差和真实坏色可产生同样残差。诊断只能提示检查位置。
- `--detect --conservative` 使用前后时刻的供体，另用未参与取色的视角核查候选。`diagnostic.json` 中的 `repair.guard` 说明拒绝原因，`provenance.npz` 的 `flags` 可同时记录多项风险。跨所有帧持续存在的损伤可能全部漏检，反光和字样仍有误改风险。此模式只生成诊断，保守筛选不能保证实采恢复更好。`roadworld.actor-guard-diagnostic.v1` 可用 `--audit` 复核，暂不进入旧版 ZIP 查看器。
- `--audit` 从原件重算编辑、逐项比较图集与模型数组，再复算留出光学样本和分数，核验预览文件摘要。保留完整候选目录、原拟合和原采集。现有 `ObjectLibrary` 能加载候选，但其通用下载包不包含 `provenance.npz`，不能代替本地复验目录。

## 看懂一处修改

`report.json` 中的 `repair.parent_sha256` 和 `parent_report_sha256` 指向原模型和原报告。`repair.before` 与 `summary.guided` 分别是旧、新版本的留出分数。各 `check-*.png` 从左至右是参考、裸 Gaussian、带图集的渲染、裸 Gaussian 横移 0.5 m。比较两个版本的**第三格**。第四格沿用原拟合对照，与本实验中单独错移供体的对照不同。

`provenance.npz` 每行对应一个请求像素。`target` 和 `donors` 是展平图集索引，缺失为 −1。`weights` 逐项列出权重，未接受行全零。`before`、`after` 是原色与候选色。`selected` 仅在 `single` 接受时指向一个供体。`support` 是接近中位数代表色的有效供体数，`consensus` 是多数判定，`status` 对应报告的 `status_names`。均值按整数和除以有效数量后取最近偶数，避免用近似 float32 权重重建时出现半整数偏差。每个参与估计的来源像素可按以下方式定位。

```python
import json
from pathlib import Path
import numpy as np

root = Path("candidate")
record = json.loads((root / "report.json").read_text())["repair"]
with np.load(root / "provenance.npz", allow_pickle=False) as data:
    def locate(pixel):
        idx = int(np.searchsorted(data["offsets"], pixel, side="right") - 1)
        view = record["fit_views"][idx]
        y, x = divmod(int(pixel - data["offsets"][idx]), view["width"])
        return view["capture_id"], view["camera_id"], x, y

    for i in np.flatnonzero(np.any(data["before"] != data["after"], axis=1))[:1]:
        print(locate(data["target"][i]), data["before"][i], data["after"][i])
        for source, weight in zip(data["donors"][i], data["weights"][i]):
            if weight > 0:
                print(locate(source), float(weight))
```

投影使用车体局部坐标和已有图集光学深度矩。每帧先剔除相同 capture、相同时刻、完全相同的预乘 RGB 数组和夹角超过 60° 的供体，再取方向最近的最多 8 组，每组一帧。仅在目标和来源的图集 alpha 均至少 128 时考虑，供体不能位于任何已标注坏框中。最近像素的投影深度偏差需在合并光学标准差的 2 倍内。无有效来源则原样保留。光学矩来自同一拟合，不能证明物体深度或独立视角。以上参数是固定的候选规则，未作质量验收门槛。加载时原文件哈希和数值图集必须匹配，只有跨数值库重算相机逆矩阵乘积允许浮点舍入量级的偏差，最大值记录在 `matrix_recompute_max_abs`。最终使用原模型的矩阵。

## 2026-12-16 本机验证

按原 `actor.json` 时间组留出。每 3 个 fit 时间组从第 2 组起，对组内所有相机在有效前景包围框中央的约 1/3 宽、1/2 高矩形交替注入黑色或洋红色。损伤副本重新拟合 32 步，严格沿用原种子与预算。原版颜色未进入受损拟合或修复。只用 fit 供体，check 只计分。模型选择用到这批对照结果，尚无独立新记录证明默认策略最优。

下表是各车先按有效前景像素计算，再在组内按车等权平均的**留出预乘 RGB MAE**，量纲 0–255，越低越好。错位组仅将单供体算法的供体投影沿相机 X 轴偏置 +0.5 m。未注入诊断与原版比较。

| 数据 | 原版 | 损伤 | 标注均值 | 标注单供体 | 错位单供体 | 损伤诊断 | 未注入诊断 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 173 实采 9 辆，69 幅 | 13.216 | 19.030 | 13.431 | 13.711 | 15.878 | 14.447 | 13.364 |
| 合成 4 辆，32 幅 | 18.737 | 23.475 | 21.831 | 22.891 | 23.141 | 23.161 | 18.729 |

- 均值相对受损模型，85 个留出画面改善、16 个持平。实采可见坏框覆盖 53,889 / 53,957，含 105 个仅一个供体、4,460 个未达多数。合成覆盖 41,015 / 41,087，含 6,555 个仅一个供体、22,783 个未达多数。无供体对照 13 辆均零改动。遮罩和 Gaussian 本体不动，裸 Gaussian 仍含原拟合的坏色。
- 未注入诊断有 10 辆退化、1 辆持平、2 辆改善。错位单供体在 12 辆上仍比损伤输入分数低，单独的误差下降证明不了配准正确。
- 173 只有一次采集。8 辆车的训练视角跨度约 0.61°–5.45°，另 1 辆约 68.37°。遮罩来自运动区域、车框和训练点投影的交集。4 个合成车共用生成器。该实验只能说明已知位置的受控坏色能否缓解。不能据此承诺修好未知自然损伤、未见背面、几何或跨记录泛化。

## 研究依据与替代路线

| 论文与作者实现 | 对本工具的启发与差异 |
|---|---|
| [Street Gaussians](https://arxiv.org/abs/2401.01339) 与 [车辆模型实现](https://github.com/zju3dv/street_gaussians/blob/main/lib/models/gaussian_model_actor.py) | 车辆独立局部表达适合跨时借色。论文优化姿态和动态外观，本工具固定姿态和支撑。 |
| [RobustNeRF](https://openaccess.thecvf.com/content/CVPR2023/papers/Sabour_RobustNeRF_Ignoring_Distractors_With_Robust_Losses_CVPR_2023_paper.pdf) 与 [鲁棒遮罩实现](https://github.com/google-research/multinerf/blob/main/internal/robustnerf.py) | 残差与局部一致性可作异常提示。此处只在已有图集上检查邻域，不优化 NeRF。 |
| [WildGaussians](https://arxiv.org/abs/2407.08447) 与 [不确定性模型](https://github.com/jkulhanek/wild-gaussians/blob/main/wildgaussians/method.py) | 学习 DINO 不确定性与成像差异，对未知遮挡有价值。需要训练及模型依赖，不能把其场景成绩换算成本工具的裁剪误差。 |
| [3DGS-HPC](https://arxiv.org/abs/2603.07587) 与 [作者实现](https://github.com/cnhaox/3DGS-HPC) | 联合感知与光度信息并按图块判断。这里没有感知网络，保留了仅靠颜色会误判反光的失败样本。 |
| [逐视图 Gaussian 留一过滤预印本](https://arxiv.org/abs/2608.26951) | 冻结表示、排除自身视图、从其他视角验证。这里的 Gaussian 由所有 fit 共同拟合，只在色彩供体层排除同组，无法等价地移除该帧对模型的训练影响。 |

这些论文用于比较方法条件。未下载权重或运行其训练管线，表中数值均来自本地同一渲染链。
