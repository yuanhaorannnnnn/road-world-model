# 三城街道道具

在仓库根目录运行。隔离 worktree 中可以把 `ROOT` 设为主仓库绝对路径。输出目录须为空或尚未创建。

```bash
ROOT=.
DATA=/tmp/roadworld-city-input
"$ROOT/.artifacts/horizon-20261215/blender/bin/python" tools/generate_city_props.py \
  --out "$DATA/props" --render-contact-sheet
CITY_PROPS_DIR="$DATA/props" "$ROOT/.deps/adapters-env/bin/python" -m pytest -q tests/test_city_props.py
```

可省略 `--render-contact-sheet`。开启时，从 NPZ 还原尺寸与材质，用 Cycles CPU 每像素 4 样本渲染到 `/tmp/city-props-*/contact.png`，路径见命令输出。按下表顺序，前七种在上半张，其余在下半张。每种从上到下为 LOD0、LOD1、LOD2。各列独立取景，同一家族三档共用取景范围。

## 实测三角形数

Blender 4.3.0 求值后统计，每项为一个实例在对应档位的三角形数。

| 家族 | LOD0 近景 | LOD1 行车 | LOD2 远景 |
|---|---:|---:|---:|
| tree_broadleaf | 13464 | 1272 | 392 |
| tree_palm | 5404 | 1216 | 488 |
| tree_banyan_street | 14420 | 1682 | 452 |
| streetlight_hk | 908 | 328 | 98 |
| streetlight_nyc | 2388 | 728 | 172 |
| streetlight_sf | 2592 | 944 | 228 |
| traffic_signal_mast | 1364 | 584 | 186 |
| tram_pole_hk | 1584 | 580 | 144 |
| tram_pole_sf | 2200 | 700 | 174 |
| bollard | 644 | 160 | 32 |
| bench | 736 | 336 | 120 |
| bus_shelter | 1036 | 348 | 168 |
| fire_hydrant_nyc | 1240 | 392 | 148 |

## 接入 city-plan.v1

以下片段以 `--data-root "$DATA"` 为基准。按需取用条目，保留完整的 `scale_m`。生成的 `props/manifest.json` 内路径相对清单目录，下方已补上 `props/` 前缀。

```json
{
  "asset_catalog": {
    "tree_broadleaf": {"lods": ["props/tree_broadleaf-lod0.npz", "props/tree_broadleaf-lod1.npz", "props/tree_broadleaf-lod2.npz"], "scale_m": [7.47, 6.34, 9.4]},
    "tree_palm": {"lods": ["props/tree_palm-lod0.npz", "props/tree_palm-lod1.npz", "props/tree_palm-lod2.npz"], "scale_m": [6.55, 6.5, 10.08]},
    "tree_banyan_street": {"lods": ["props/tree_banyan_street-lod0.npz", "props/tree_banyan_street-lod1.npz", "props/tree_banyan_street-lod2.npz"], "scale_m": [9.26, 7.76, 7.33]},
    "streetlight_hk": {"lods": ["props/streetlight_hk-lod0.npz", "props/streetlight_hk-lod1.npz", "props/streetlight_hk-lod2.npz"], "scale_m": [6.44, 0.53, 9.48]},
    "streetlight_nyc": {"lods": ["props/streetlight_nyc-lod0.npz", "props/streetlight_nyc-lod1.npz", "props/streetlight_nyc-lod2.npz"], "scale_m": [4.14, 0.73, 7.51]},
    "streetlight_sf": {"lods": ["props/streetlight_sf-lod0.npz", "props/streetlight_sf-lod1.npz", "props/streetlight_sf-lod2.npz"], "scale_m": [2.37, 0.69, 6.24]},
    "traffic_signal_mast": {"lods": ["props/traffic_signal_mast-lod0.npz", "props/traffic_signal_mast-lod1.npz", "props/traffic_signal_mast-lod2.npz"], "scale_m": [13.81, 0.96, 7.29]},
    "tram_pole_hk": {"lods": ["props/tram_pole_hk-lod0.npz", "props/tram_pole_hk-lod1.npz", "props/tram_pole_hk-lod2.npz"], "scale_m": [7.29, 0.53, 7.92]},
    "tram_pole_sf": {"lods": ["props/tram_pole_sf-lod0.npz", "props/tram_pole_sf-lod1.npz", "props/tram_pole_sf-lod2.npz"], "scale_m": [8.48, 0.53, 8.14]},
    "bollard": {"lods": ["props/bollard-lod0.npz", "props/bollard-lod1.npz", "props/bollard-lod2.npz"], "scale_m": [0.28, 0.28, 1.04]},
    "bench": {"lods": ["props/bench-lod0.npz", "props/bench-lod1.npz", "props/bench-lod2.npz"], "scale_m": [1.92, 0.78, 0.95]},
    "bus_shelter": {"lods": ["props/bus_shelter-lod0.npz", "props/bus_shelter-lod1.npz", "props/bus_shelter-lod2.npz"], "scale_m": [4.37, 1.78, 2.52]},
    "fire_hydrant_nyc": {"lods": ["props/fire_hydrant_nyc-lod0.npz", "props/fire_hydrant_nyc-lod1.npz", "props/fire_hydrant_nyc-lod2.npz"], "scale_m": [0.63, 0.63, 1.03]}
  }
}
```

沿用 [三城计划](city-expansion.md) 现有的 `placements` 时，把选中的条目**键名**改为下表列名，文件名和尺度不变。例如把 `tree_palm` 条目的键改为 `tree`，即可复用旧金山的树木点位。三城共用 `signal` → `traffic_signal_mast` 和 `bench` → `bench`。新增家族需要对应的点位或间距规则。

| 城市 | `tree` | `streetlight` | `tram-pole` |
|---|---|---|---|
| hk-island-north | tree_banyan_street | streetlight_hk | tram_pole_hk |
| nyc-manhattan-west | tree_broadleaf | streetlight_nyc | — |
| sf-embarcadero | tree_palm | streetlight_sf | tram_pole_sf |

模型按右手 Z-up 米制构造。灯杆和树干以杆脚为原点，长椅与候车亭以地面投影的局部参考点为原点。悬臂伸向 +X，信号面、座椅和候车亭开口朝 −Y。用 `angle_deg` 绕 +Z 旋转。实际摆放要结合街道方向、净空和现场点位校准。

- 三档共用按原点对称的 XY 包络与从地面算起的高度，向上取整至厘米。NPZ 的 XY 在 ±0.5 内，Z 在 0–1 内。每档的 `bounds` 是归一化最小点和最大点。局部米制顶点为 `vertices * scale_m`，法线为 `normalize(normals / scale_m)`。单侧悬臂的 X 尺度包含另一侧预留空间。
- Geometry Nodes 复制分枝和羽叶，经过 Realize Instances 后由 `bake_city_asset.py` 烘焙。每个三角形的 `material_ids` 索引一行常量 Principled PBR，依次为线性 RGB、roughness、metallic。树冠使用实体叶团和折面叶片，候车亭留空通视，红灯与行人信号为静态配色。
- 这些是可复用的程序化模板，尺寸与样式未按单个街口测绘。离线测试覆盖模板、编译和 district 回读，真实走廊的摆放、切换效果和 GPU 性能需另验。
