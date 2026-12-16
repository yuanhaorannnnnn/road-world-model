# B3 车辆碰撞体与 LiDAR 回波

在工作树根目录运行。构建只读共享的 PhysX SDK，库和报告都留在当前工作树。测试使用 A1 的 CPU 参考相机和进程内请求，不需要服务端口。

```bash
ROOT=/media/yhr/2T/road-world-model
P="$ROOT/.deps/gsplat-env/bin/python"
OUT="$PWD/.artifacts/task-b3"
cmake -S native/physics -B "$OUT/physx-build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++-18 \
  -DPHYSX_ROOT_DIR="$ROOT/.deps/PhysX/physx" \
  -DPHYSX_LIB_DIR="$ROOT/.deps/physx-sdk-build/bin/linux.x86_64/release"
cmake --build "$OUT/physx-build" -j4
export ROADWORLD_PHYSX_LIB="$OUT/physx-build/libroadworld_physx.so"
export ROADWORLD_MODELS="$ROOT/.artifacts/models"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
"$P" -m tools.audit_physics_visual --out "$OUT/audit.json"
PYTHONPATH="$PWD:$ROOT/.deps/adapters-env/lib/python3.10/site-packages" \
  "$P" -m pytest -q tests/test_physics.py tests/test_lidar.py tests/test_task_a1.py \
  tests/test_task_a2.py tests/test_task_b3.py -rs
"$ROOT/.deps/adapters-env/bin/python" -m pytest -q -s tests/test_task_b3.py
```

## 碰撞体

同帧对照使用真实网格 ID 掩码和逐子盒投影的并集。表中为 640×360 CPU 参考结果，IoU 取帧均值，边缘距离取每帧双向 P95 的最大值。

| 场景 | 自车 IoU | 自车 P95 px | 交通车 IoU | 交通车 P95 px |
|---|---|---|---|---|
| brake | 0.711 → 0.833 | 16 → 10 | 0.660 → 0.885 | 6.59 → 1.41 |
| ramp | 0.711 → 0.833 | 16 → 10 | 0.691 → 0.898 | 8.92 → 2.00 |
| curb | 0.711 → 0.834 | 16 → 10 | 0.670 → 0.878 | 7.06 → 1.41 |
| pass | 0.711 → 0.833 | 16 → 10 | 0.684 → 0.907 | 29 → 6.71 |

六块车身子盒沿用网格的纵向车顶曲线。交通车另有四个轮盒。自车底面最低为质心下 0.22 m，轮胎接地继续交给 Vehicle2。旧库自动报告 `single_box`，缺少复合能力时应重建库。数据集保留原有标注框，像素实例来自网格。碰撞包络仍有近似，独立运行的坡道轨迹出现最大 4.89 mm 横向差异，车轮接触序列相同。

## 切换与复核

- 默认 `geometric`。启动参数、矩阵和合成 CLI 均支持 `--lidar-mode physical`。矩阵 spec 和合成 recipe 也可写顶层 `"lidar_mode": "physical"`，显式 CLI 参数优先。
- `POST /api/lidar/mode` 发送 `{"mode":"physical"}` 或 `{"mode":"geometric"}`。世界由现有 `?world=` 选择。该世界有多个驾驶会话时追加 `session_id` 查询参数。变更作用于指定会话及该世界后续新会话，已采集的排队回波保留原模式。`GET /api/status` 返回世界当前默认值。
- Python 可用 `LidarConfig.preview(120, return_mode="physical", raydrop_seed=0)`。种子为无符号 64 位整数。每束按种子、扫描起点毫秒和原始束序号确定抽样。掉点保留 `raydrop`，距离、强度、点坐标和 actor ID 均为空。材质统计包含掉点前的全部有效命中，比例为 `raydrop_count / max(raw_hit_count, 1)`。
- 沿用 A1/A2 的输入文件和主机任务相机。下列命令假定模型已绑定、输入文件可用且输出目录为空。

```bash
"$P" -m tools.evaluate_matrix --spec matrix.json --lidar-mode physical --out matrix-physical
"$P" -m tools.evaluate_matrix --verify matrix-physical
"$P" -m tools.synthesize_batch --recipe recipe.json --lidar-mode physical --out dataset-physical
"$P" -m tools.synthesize_batch --verify dataset-physical
```

TFv5 CPU 单帧对照固定相机、车速和时间。有效回波 412 → 325，81 个 BEV 格变化，目标速度 19.0333 → 18.9968 m/s，转向 0.024719 → 0.023953 rad。该适配器只使用点数直方图，差异来自掉点。单帧敏感性不能证明闭环性能提升。

`hardware_calibrated: false`，`intensity_model: physical_material_approx`。车辆使用网格材质，静态场景优先显式材质，其次使用测量分类、颜色和法向的程序化近似，无信息时使用通用表面。尚无真实 Velodyne 或 Waymo 强度标定，无多回波、雨雾或透明穿透。
