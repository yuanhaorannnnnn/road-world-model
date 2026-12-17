# 三城 GIS 预处理

使用 `.deps/gis-env/bin/python`。在独立 worktree 中将 `PY` 指向主仓库环境。下列命令均可离线运行。下载预演会生成计划文件，请为它指定独立目录。

```bash
PY=.deps/gis-env/bin/python
CITY=nyc-manhattan-west
DATA=.artifacts/cities/$CITY
SELECTION=examples/cities/selections/$CITY.selection.json
"$PY" tools/fetch_city_data.py --city "$CITY" --full --resources "$SELECTION" --dry-run --out ".artifacts/dry/$CITY"
"$PY" tools/prepare_city_inputs.py --city "$CITY" --raw-dir "$DATA/raw" --catalog-only
"$PY" tools/prepare_city_inputs.py --city "$CITY" --synthetic-smoke
# 取得路线和矢量数据后
"$PY" tools/prepare_city_inputs.py --city "$CITY" --raw-dir "$DATA/raw" --validate-only
"$PY" tools/prepare_city_inputs.py --city "$CITY" --raw-dir "$DATA/raw" --out-dir "$DATA/prepared"
```

## 目录与版本

- 清单记录本机目录的 SHA-256、可见的发布时间、图层 ID 和字段。Socrata 查询返回在线版本，取数时核对版本，保留原始文件及下载回执。重新查询即使只有计时字段变化也会改变摘要，需复核后更新清单。下载器对 50000 行及以上的导出报错，此时进一步细分 bbox，检查跨边界长要素。预处理按数据集、图层、源 ID 去重，冲突报错。
- `--catalog-only` 对照当前快照，列出缺失、变化及新增的 CKAN 或 DataSF 候选项，不下载或自动采信候选。查阅各清单的 `manual`、`resources` 和 `license`。标为 `reference` 的记录仅供查阅。许可字段缺失时保留待核状态。
- NYC 选了 DOT 广场面、行人提前放行信号交叉口及抬升式过街点。过街点另存到 `raised_crosswalk_points.geojson`，需要补过街面或带宽度的线。还需核对信号杆位置、补照明、正射及 DCP LION 26c。核实 CityGML 的 LoD、单位与高程基准。12 片 3DEP 属同一纽约批次，须检查屋顶与地面分类、覆盖。
- SF 本地五个查询均无结果。重查 DataSF 的街道、建筑、信号、F 线、影像数据发布页。NOAA 数据号 14673 的获取步骤在清单中。轨道需核实实测线位，运营路线不能证明轨道位置。
- 香港的 66 片由原下载器按网格获取。CKAN 资源记录到齐后先核实机构、版本、条款及下载方式。计划 bbox 仅 3.5 × 1.2 km，检查真实路线与 OBJ、航空数据交集，覆盖不足时应扩选并更新计划与清单。

## 原始文件

把单层文件或解压的 `.gdb` 目录放在 `raw/` 顶层。使用清单的文件名，或用 `centerline`、`lion`、`cnn`、六种路面名、`footprints`、`streetlight`、`traffic_signal`、`tree`、`bench`、`tram-pole`、`tramways` 命名。GeoJSON 默认经纬度，支持旧式命名 CRS。CSV 支持 WKT、longitude/latitude、lon/lat 或带显式 CRS 的 x/y。Shapefile 需同名 .dbf 与 .prj，缺投影可显式指定。FGDB 需带 OpenFileGDB 的 pyogrio，未安装时可从数据提供方导出 Shapefile 或 GeoJSON。

可选的 `raw/prep.json` 按源文件覆盖默认值。示例的图层、字段、代码和途经点只说明用法，使用前按实际数据核准。一个 GDB 可配置多个图层。

```json
{
  "files": {
    "roads.gdb": [
      {"layer": "lion", "role": "centerline", "id_field": "SegmentID", "direction_field": "TrafDir", "where": {"level": ["ground"]}},
      {"layer": "surface", "kind_field": "code", "kinds": {"1": "roadbed", "2": "sidewalk", "3": "curb"}}
    ],
    "fixtures.csv": {"role": "streetlight", "crs": "EPSG:2263"},
    "roadbed-0.geojson": {"id_field": null},
    "blocks.shp": {"role": "footprints", "height_field": "height_ft", "height_scale": 0.3048},
    "survey.laz": {"crs": "EPSG:2263", "z_unit": "us-ft"},
    "unrelated.csv": {"ignore": true}
  },
  "waypoints_crs": "EPSG:4326",
  "waypoints": [[-74.015, 40.704], [-74.012, 40.722], [-74.009, 40.739], [-74.005, 40.756]],
  "snap_m": 0.4,
  "road_width_m": 12,
  "contact_radius_m": 25
}
```

- 映射可用 `width_field` 和 `width_scale`，默认识别 `width_m`、`height_m`。每个分片用相同的 `dataset` 与 `id_field`。无唯一 ID 时显式设 `id_field: null`，使用标准化几何摘要。源数据为本地米制才可声明 `crs: local`。
- 在输入中筛选真实可通行车道，排除不同层级、非道路和逆向车道。按 W/A/T 或 FT/TF/双向连接端点。单链默认香港向东、美国向北，受单行方向约束。分叉路网沿有向最短路连接途经点，默认使用粗略城市提示，务必复核路段。交通规则写入路线，不做坐标镜像或自动推断车道偏移。缺 Z 的路线用零值并标注，编译器按地面点拟合。
- LAS/LAZ 分批转为分类 NPZ，排除 withheld 和 synthetic。GeoTIFF 要求带 CRS 的 8-bit RGB，按窗口重投影拼接。支持独立或 ZIP 内展开引用的 GML Polygon，保留三维环供编译器使用。无垂直轴时 Z 默认沿用投影单位，经纬度默认米，可指定 `m`、`ft` 或 `us-ft`。需事先统一垂直基准。
- 三份计划按 `local` 读入预处理数据。香港原始 OBJ 仍走投影变换。旧版已投影且未平移的输入须配用原计划或重新预处理。SF 与香港缺路床时按分段宽度缓冲，缺路缘和人行道时分别外扩 0.3 m 和 2 m，记录推导来源。轨距按城市赋值。信号和 SF 轨道同时写入计划需要的 `signal.geojson`、`f-market.geojson`。

## 验收范围

`--validate-only` 只检查目录、矢量和路线，无写入。转换写入新目录或空目录，允许分阶段准备。先看 `preparation.json` 中的缺失图层、放置点、目录和文件。空图层不代表已实测。完整构建另需原下载回执、覆盖全线的点云和影像、六类路面、建筑与道具，按 [城市扩展流程](city-expansion.md) 验证。合成测试不构成实景验收。
