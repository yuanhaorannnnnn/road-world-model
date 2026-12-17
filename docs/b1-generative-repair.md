# B1 离轨视角和移除车辆后的 RGB 修复

`roadworld.generative-repair.v1` 仅用于离线实验。1–6 m 离轨视角由上游提供。移除车辆时，先由上游确定移除后暴露的空洞，仍在场的车辆始终受保护。模块不读写深度、几何、碰撞体或传感器状态，也不改变运行时默认值。

## 像素权限

沿用 `synthesize.provenance()` 的五类 uint8 编码。请勿直接传入原始 `ray_source` 或 `novel_view.classify()` 的十类编码。

| 编码 | 含义 | 操作 |
|---|---|---|
| 0 | 未知、缺失、角域天空 | 可写 |
| 1 | 实测表面或渲染支持 | 锁定 |
| 2 | 几何上的标定跨视角投影 | 锁定 |
| 3 | 补全、学习或插值颜色 | 可写 |
| 4 | 合成车辆或其他代理 | 锁定 |

`apply_repair(rgb, provenance, backend, mask=...)` 将可写域与可选布尔掩码取交集。空域直接返回副本。后端只拿副本，合成器只写交集，整个交集标为 3。`changed_mask` 仅表示 RGB 变化。独立复核发现越界写入、来源升级或锁定像素任一通道改变时立即报错。

- `pushpull` 调用 `novel_view._continue` 做归一化金字塔延拓。
- `telea` 调用 OpenCV Telea，邻域半径 3 px。
- `hybrid_pushpull_telea` 在距锁定区 1 px 处取 Telea，从 1 到 4 px 平滑过渡到推拉法，内部使用推拉法。三个 CPU 后端均无权重，忽略条件图。
- `--feather-px N` 只在可写域内侧用推拉颜色向预测值平滑过渡，默认 0。
- 离线 3DGS 蒸馏可先用 `select_pseudo_views(frames)`。每项提供 `hole_fraction` 和到最近源视角的 `baseline_m`。按输入顺序取空洞率 1%–65%、基线至少 0.5 m 的前 24 个下标。该函数仅选帧。

## 复现实验

每帧目录需有 `input.png` 和评分真值 `reference.png`。通用数据再提供 `provenance.png`、五类 `source.png` 或 `provenance.npy`，可加二值 `mask.png`。无来源图时要求显式掩码，范围外记 1，范围内记 0。对于 repair44，在掩码内按 `support.png` 从 `projected.png` 恢复并锁定编码 2，剩余空洞才进入评分。若只给支持图，支持位置保留输入颜色。

在本 worktree 根目录执行。CPU 复测可将 `arc-bay` 换成 `031` 或 `173`。

```bash
ROOT=/media/yhr/2T/road-world-model
SUITE="$ROOT/.artifacts/horizon-20261215/experiment/repair44/verified/arc-bay"
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. "$ROOT/.deps/adapters-env/bin/python" tools/repair_generative.py \
  --suite-dir "$SUITE" --max-frames 4 --save-panels --out .artifacts/b1/arc-bay-cpu
```

**NVIDIA non-commercial / R&D license (nvidia/difix_ref; SD-Turbo terms)**。仅限非商业研发。RTX 4090 主机需在兼容的 torch、diffusers、transformers、peft 环境执行。仅加载可信本地目录的 `pipeline_difix.py` 和权重，使用 `trust_remote_code=True`、`local_files_only=True`。默认 float16，先对可写黑洞做推拉预填充，按 8 的倍数补边，执行一步 `remove degradation`，timestep 199，guidance 0，最后裁回原尺寸。可用 `--max-side 1024` 限制推理尺寸。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for mode in aligned blank_ref shifted_ref; do
  extra=()
  if [[ "$mode" != aligned ]]; then extra=(--negative-control "$mode"); fi
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python tools/repair_generative.py \
    --suite-dir "$SUITE" --max-frames 4 --backends pushpull,telea,hybrid_pushpull_telea,difix_ref \
    --model-dir "$ROOT/.artifacts/models/difix_ref" --device cuda --save-panels \
    --out ".artifacts/b1/arc-bay-$mode" "${extra[@]}"
done
```

模型优先使用独立的 `conditioning.png`。缺省会把评分真值同时用作条件图，报告标为 `oracle`，仅供敏感性诊断。负对照只清零条件图或右移 32 px 并补零，评分真值保持原样。相同排序下各组按帧序号固定采样种子。对照图从左到右为实际输入、修复、真值、绝对误差 ×4、输出来源。

## CPU 实测与停止条件

OpenCV 4.10.0，按路径排序取各组 000–003，羽化关闭。三个后端各自覆盖 162,066 个可写像素、5,777,134 个锁定像素，锁定 RGB 和来源变化均为 0。统计包括空洞中的所有类别，与原归档仅统计有支持静态表面的分数口径不同。

| 数据 | 后端 | MAE ↓ | PSNR dB ↑ | 接缝梯度 | 真值梯度 |
|---|---|---:|---:|---:|---:|
| arc-bay 合成 | pushpull | 20.174 | 17.415 | 11.011 | 14.891 |
| | telea | 20.253 | 16.979 | 8.233 | 14.891 |
| | hybrid_pushpull_telea | 19.348 | 17.581 | 8.233 | 14.891 |
| 031 实采 | pushpull | 29.677 | 15.850 | 11.807 | 8.382 |
| | telea | 24.920 | 16.389 | 7.781 | 8.382 |
| | hybrid_pushpull_telea | 28.520 | 16.051 | 7.781 | 8.382 |
| 173 实采 | pushpull | 51.854 | 12.169 | 12.389 | 6.339 |
| | telea | 46.217 | 11.435 | 5.675 | 6.339 |
| | hybrid_pushpull_telea | 51.656 | 12.056 | 5.675 | 6.339 |

混合方法在 arc-bay 的 MAE 最低，额外羽化 2 / 4 px 后分别升至 19.991 / 20.109。实采两组的 Telea MAE 最低，但 173 的 PSNR 同时下降。接缝梯度低于真值可能意味着过度平滑。**difix_ref 实际推理、1–6 m 离轨与车辆移除视觉验收待主机 RTX 4090 完成。**

`summary.json` 的 `backends.<name>` 含逐帧和汇总指标。MAE 与 SSIM 按可写像素加权，SSIM 取包围盒内的可写窗口中心。PSNR 从汇总 MSE 计算，上限 99 dB。接缝按四邻域跨界像素对计算平均通道绝对差，车辆边界另列。空域指标为 null。

只有 `locked_intact` 为真、汇总 MAE 严格优于同批 pushpull 且没有 `seam_regression` 时，`default_enable_allowed` 才为真。缺少基线或有效像素时比较结果为 null。任一帧非全黑可写区的接缝梯度比输入高出 15% 以上即判回退。本次各组输入空洞均为全黑，该项未检验非黑场景。标志仅供离线筛选，不自动启用后端。

## RTX 4090 `nvidia/difix_ref` 实测（2026-12-17）

运行环境：单卡 RTX 4090，`.deps/repair-env`（`torch 2.4.0`、`diffusers 0.25.1`、`transformers 4.46.3`、`huggingface-hub 0.23.5`、`peft 0.13.2`），`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，float16，单步推理（`timestep=199`、`guidance_scale=0.0`）。注意：`repair44` 样例未附独立 `conditioning.png`，故 `aligned` 组将 `reference.png` 用作条件图（`oracle` 敏感性诊断），并通过 `shifted_ref`（右移 32 px）与 `blank_ref`（全黑）做负对照。

| 数据集 / 条件 | 后端 | MAE ↓ | PSNR dB ↑ | 锁定像素改动 | 吞吐 |
|---|---|---:|---:|---:|---|
| `arc-bay` aligned (4 帧, oracle ref) | pushpull | 20.174 | 17.415 | 0 | CPU |
| | telea | 20.253 | 16.979 | 0 | CPU |
| | hybrid_pushpull_telea | 19.348 | 17.581 | 0 | CPU |
| | **difix_ref** | **16.540** | **18.630** | **0** | **~15.5 FPS** |
| `arc-bay` shifted_ref (32 px 负对照) | difix_ref | 19.861 | 17.499 | 0 | ~15.5 FPS |
| `arc-bay` blank_ref (全黑负对照) | difix_ref | 20.427 | 17.349 | 0 | ~15.5 FPS |
| `Waymo 031` aligned (2 帧, oracle ref) | pushpull | 31.160 | 15.473 | 0 | CPU |
| | telea | 25.880 | 16.226 | 0 | CPU |
| | difix_ref | 27.620 | 16.175 | 0 | ~6.0 FPS |

结论：所有锁定像素（`1/2/4`）均保持零改动；`difix_ref` 对条件图对齐高度敏感（`16.540` → `19.861` → `20.427`），无独立对齐参考图或使用全黑参考图时不优于 `pushpull`。因此生产离线蒸馏必须提供真实近邻干净校准视角，且默认保持关闭（受 NVIDIA 非商业研发许可约束）。
