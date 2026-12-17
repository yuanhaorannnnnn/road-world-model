# 5–7 km 城市走廊

`examples/cities/*.plan.json` 是三份完整走廊的输入清单。每个城市都需要配准后的道路、分类点云、建筑、正射影像与本地道具。下载索引只完成选片准备，不能据此认定实景质量已经达到 Zürich 标准。

## 主机流程

三城起始清单见 `examples/cities/selections/`。当前计划采用 [GIS 预处理](city-preparation.md) 输出的本地米制坐标。

在仓库根目录运行。按需替换 `PY`，在隔离 worktree 中可以指向主仓库的 Python。把 `CITY` 依次设为 `hk-island-north`、`nyc-manhattan-west`、`sf-embarcadero`。

```bash
PY=.deps/adapters-env/bin/python
CITY=hk-island-north
DATA=.artifacts/cities/$CITY
PLAN=examples/cities/$CITY.plan.json
WORLD=assets/generated/districts/$CITY

"$PY" tools/build_city_district.py --plan "$PLAN" --validate-plan
"$PY" tools/fetch_city_data.py --city "$CITY" --full --out "$DATA" --dry-run
# 以下下载只在联网主机执行。直连时加 --no-proxy
"$PY" tools/fetch_city_data.py --city "$CITY" --full --out "$DATA"
# 按下文选择资源，再转换到 prepared/ 和 props/
"$PY" tools/fetch_city_data.py --city "$CITY" --full --out "$DATA" --resources "$DATA/selection.json"
"$PY" tools/build_city_district.py --plan "$PLAN" --data-root "$DATA" --out "$WORLD"
"$PY" -m tools.verify_district "$WORLD"
```

`--pilot` 只缩小取数范围，建议用独立的 `--out`。下载器保留 `raw/` 和 `sources.meta.json`，记录 URL、时间、许可说明和已取得文件的 SHA-256。计划、参考页的摘要为空。已有下载记录时，预演另存到 `sources.dry-run.meta.json`。按版本分目录，避免复用旧元数据。

| 城市 | 下载与选片 | 署名和准备 |
|---|---|---|
| Hong Kong Island North | [PlanD](https://pdmap.pland.gov.hk/) 的 UTF-16 TSV 和 OBJ。试片 `tile_24_27`。按 E 834000–837500、N 815400–816600 相交条件锁定本地索引中的 66 片。检查 [DATA.GOV.HK](https://data.gov.hk/) CKAN 结果的资源清单。 | HKSAR Government，Planning Department / Lands Department / CEDD。Open3Dhk、iB1000 车道路线、轨道和灯柱、DOP5000、CEDD 2020 分类点云。保留各产品条款。HK1980 EPSG:2326，**LHT**，沿实际左行车道排序，勿镜像坐标。 |
| Lower Manhattan West | [NYC Open Data](https://opendata.cityofnewyork.us/) 的 Planimetrics、DOT 信号与照明、LION，选 OTI/DCP CityGML LoD2、3–6 英寸正射和 OTI 或 [USGS 3DEP](https://apps.nationalmap.gov/downloader/) 的相交点云片。 | City of New York，OTI / DCP / DOT 和 USGS。核对各版 NYC Open Data 与影像再分发条款。EPSG:2263，RHT。 |
| Embarcadero | [DataSF](https://data.sfgov.org/) Streets CNN、Building Footprints、SFMTA signals、F-Market 轨道与正射。[OpenTopography](https://portal.opentopography.org/) 目录按 bbox 检索，在 [NOAA](https://coast.noaa.gov/dataviewer/) 选对应 LAZ。 | City and County of San Francisco / SFMTA，NOAA / OpenTopography。CC0 标注限指定的 2025 Bay-Delta QL1 点云，发布前核对批次。EPSG:2227，RHT。 |

NYC/SF 首次下载的是目录查询和选片信息。按 `raw/*.json` 确认官方发布机构、年份、几何字段和许可。试片和全段都可用 `selection.json` 固定版本，格式如下。把占位值换成已核对的资源。普通 HTTPS 下载行用 `url` 取代 `socrata_id` 和 `geometry`，可加 `expected_sha256`。Socrata 默认使用当前范围，达 50000 行时改为多份不同文件名的 `bbox` 子区并在预处理时按源 ID 去重。需要供应商交互导出的文件也应保存原始凭据。沙箱仅验证了本地索引、真实港岛试片和离线流程，在线接口、下载授权与版本仍需在主机核对。

```json
{"city":"nyc-manhattan-west","mode":"full","resources":[
  {"file":"roadbed.geojson","socrata_id":"xxxx-xxxx","geometry":"the_geom","license":"填入该版本的许可"}
]}
```

## roadworld.city-plan.v1

以三个计划为字段示例。路径相对 `--data-root`，省略时相对计划文件。先裁剪到走廊，统一水平投影与垂直基准。美国两个 EPSG 的原生单位是 US survey foot，`origin_xy_m` 始终为米。输入 `frame: projected` 表示已经换算为米的投影坐标，`us-ft` 对 XYZ 乘 `1200/3937`，`local` 表示已平移。经纬度 GeoJSON 需先重投影。OBJ、CityGML、点云可分别设 `obj_frame`、`citygml_frame`、`lidar_frame`。编译器在 float64 中应用矩阵和减原点，输出右手 Z-up 米制坐标。

- `centerline_json` 读 `{"frame":"local","points":[[-100,0,2],[100,0,2]],"width_m":12}` 或 XYZ 数组。用 iB1000、LION 或 CNN 选取一条有方向、连续、带高程的行车路线。全段长度按水平弧长检查，需 5000–7000 m。章节按里程均分。
- `planimetrics_geojson` 和可选 `curbs_geojson` 支持 Polygon、带孔 MultiPolygon 和带 `width_m` 的线。将源字段归一到 `properties.kind` 的 `roadbed/curb/sidewalk/crosswalk/median/plaza`。全段要求六类齐全，路线仅经过路床和过街区域。高程由地面点插值，缺测点采用路线高程。路缘、人行道等相对抬升为估计值。单层稀疏网格无法表达同 XY 的上下层道路，须先选层。上限 400 万有效格、1 亿轴网格点，超限先裁剪或调 `spacing_m`。
- `obj_tiles` 可用裸 OBJ 或内含 MTL、贴图和同目录 `config.json` 的 ZIP。PlanD 自动应用 `model_transform`。纽约预先提取引用已展开的 LoD2 GML Polygon。旧金山 `footprints_geojson` 用建筑内 class 6 的 80 分位估计平屋顶，缺测时用 `height_m` 或 `heights` 指定的属性、常数或 ID 高度表。轨道线写入 `tramways_geojson`，每条用 `gauge_m` 标注实测轨距。
- `lidar_npz_or_las` 可给单文件、列表或相对 glob。LAS/LAZ 分批读，NPZ 给 `points[N,3]`、整数 `classification[N]` 和可选 `rgb[N,3]`。按类体素聚合，保留支持数、PCA 法向和未知覆盖，分类 2/11 支撑地面，6 支撑屋顶。预留内存容纳裁剪后点集和空间索引。全段拒绝无地面、无建筑或沿线地面缺口超限的数据。仅离线测试可用 `profile: fixture`（省略时默认），缺点云时记录 `mesh-sampled`。v1 要求 `source.synthetic=false`，须同时看 `profile` 和来源，勿发布测试数据。
- `ortho` 使用同基准北朝上的 RGB GeoTIFF，或 `{"path":"ortho.jpg","bounds_xy_m":[[xmin,ymin],[xmax,ymax]],"frame":"projected"}`。影像需覆盖裁剪后的点与地面块。可给 `poster_jpg`，默认生成带比例尺的俯视高程图。

## 可复用资产与运行时

Blender 4.3 仅制作道具或独立参考图。把局部基点置于原点，使用米制，Geometry Nodes 导出前 Realize Instances。以下命令将一个 collection 的求值网格、法线和常量 Principled PBR 参数烘成 NPZ。可选 `--plate elevation.jpg` 使用当前相机做 Cycles 离线渲染。

```bash
.artifacts/horizon-20261215/blender/bin/python tools/bake_city_asset.py lamp.blend \
  --collection Asset --out "$DATA/props/streetlight-0.npz"
```

每个 `asset_catalog` 家族的 `lods` 依次给精细、行车、远景三个模板。NPZ 使用 `vertices/triangles`，可附 `normals/material_ids/pbr`，PBR 每行是线性 RGB、roughness、metallic。贴图模板须为可由 `roadworld.district.geometry.primitives` 读取的自包含 district GLB。Python 通过现有 `trees/instances` 槽复用模板。`placements` 可用 `{"asset":"streetlight","points_geojson":"prepared/streetlight.geojson"}` 或 `{"asset":"tree","spacing_m":15,"left_m":8,"start_m":30,"angle_deg":90}`。XY 点自动贴地，XYZ 保留原高程。正偏移向行进方向左侧。模板按运行时的实例包围盒约定归一化，并通过 `scale_m` 给实际尺寸。

`layers` 负责近景与阴影，`survey` 按 L10–12 切换，大图增加 L13/14，行车使用固定 L12。Three.js 和 OpenGL 4.5 负责显示，PhysX 读取接触网格。结构校验使用 `read_package`、`Catalogue` 和 `tools.verify_district`。四条轨迹是运动学预览，未生成 PhysX 接管证书，不能据此做 `--traverse` 或宣称运行时和视觉验收通过。

本次 `.deps/adapters-env` 有 NumPy、SciPy、Pillow 和 pytest，缺 `pyproj`、`shapely`、`trimesh`、`laspy`、`lazrs`、`rasterio`、`mapbox_earcut`、`bpy`。预处理可另用 GIS 环境。LAS 需 laspy，LAZ 加 lazrs，GeoTIFF 窗口读取需 rasterio，带内环建筑需 mapbox-earcut。普通 NPZ、已配准图片和 OBJ 流程无需上述包。单独的 Blender 环境已验证可导出 NPZ。

## 香港试片复核

本地 `tile_24_27_OBJ.zip` 的 `model_transform` 将 OBJ 平移到 HK1980。减去计划原点后，XY 范围为 `[-250, 0] × [-150, 100]` m，与索引一致。L12 行车层保留全部 1,157,073 个三角形。CPU 俯视可辨道路和工地，路面视角仍可见粘连车辆、错位路面和悬浮碎片。200 m 合成测试线没有与真实路高对齐，不能用来确定实际出生点。全段验收时需把同一位置的正射、分类地面、接触高度与行车视角逐段对照，检查摄影测量中的临时物体和桥下遮挡。
