# 从本地测绘资料重建街区

面向已有原始资料和中间成果的制作者。仅查看、接管或比对已安装的世界，见[桌面操作](district.md)。这套命令目前实现苏黎世湖岸的适配器。换城市时坐标原点、数据层、车道线、地标规则和实际控制路线都需要独立准备和核查。

## 输入和边界

构建计划是本地 JSON，模式为 `roadworld.local-district.v1`，固定 `adapter` 为 `zurich-lake`。`id` 是本地世界标识，`title` 是显示名称，`credit` 记录署名。`inputs` 中的每条路径相对计划文件所在目录。`plates` 中每张审阅后的照片包含 `id`、`name`、`file`、`sha256`、`station` 和实际渲染的 `pose`。照片由外部渲染步骤生成。相机对应的内容版本和局限应另作记录。

| 输入键 | 准备的内容 |
| --- | --- |
| `site`、`terrain`、`markings`、`points` | 市政资料、三维建筑与航测切片的本地索引，带高程基准的地形，标线资料，岸边点云切片 |
| `cycle_models` | 可选。Blender 烘焙的四种自行车网格 NPZ。与顶层 `cycle_models_sha256` 配对 |
| `planting`、`moorings`、`neighbours`、`limits` | 植物原型、系泊清单、外圈道路和裁切边界 |
| `regional`、`cover`、`masses`、`materials` | 远景高程、地表、建筑体量、渲染材质及其引用 |
| `street`、`buildings`、`survey`、`geometry` | 前三层独立构建目录和合并后几何目录 |
| `diagnostics`、`visits`、`models`、`cameras` | 贴地与净空记录、立面投影和视角、立面渲染、建筑观察视角文件 |
| `quality`、`paint`、`returns`、`inspection` | 路线与标线复核、扫描返回和检查资料 |
| `trial`、`traverse`、`repeat`、`pair` | 物理路面、两次完整驾驶记录、成对的局部切入实验 |

需另备 `examples/zurich` 下的路线、车站、开口和地标设计。发布源码不附带全部市政文件、派生缓存、离线渲染及闭环记录。数据获取、坐标转换、证据采集和挑选摄影视角均在此命令之外。按[资料来源](district-sources.md)记录授权与选择过程。仅对受信本地输入运行，使用新目录并保留原始计划和来源摘要。

带屋顶剖面的版本在计划顶层设 `"roof_profiles": true`。重算 `diagnostics` 时从建筑原始轮廓确定剖面，加载 L14 航测网格及 2024 swissSURFACE3D 建筑回波。保留同一垂线的全部交点和同一窗口的最高、最低面影像。重建诊断目录须与计划选项一致，缺一项或意外混入旧观测均拒收。`package` 阶段才从待交付的 GLB 按实体求街景高程，复核会重新求交。只改了模型时也要重新打包。原有无剖面的构建计划仍可使用。

### 可选的自行车与停车架

在安装了 `bpy` 的 Python 环境或 Blender 脚本环境准备网格。生成工具使用 Python 模块入口，已在 Blender 4.3 的 `bpy` 环境运行。

```sh
python -m tools.corridor.cycle_blender bikes.npz --blend bikes.blend
sha256sum bikes.npz
```

将 NPZ 路径和摘要写入计划，保留源工程。用市政停车点的 `velo` 数据和 [cycle_stands.csv](../examples/zurich/cycle_stands.csv) 生成车架。东、北为 LV95 坐标。首尾两组偏移都是相对停车点的米数，`site=bay` 表示根据标线辨认的路边停车带。可用停放位置还取决于实际地面、树木和净空。重新合并街景时须保留 `cycle-parking.json`。只变更模型或缺少清单会阻止打包。在不带停放层的计划中省略两项输入。

`plates` 项可用 `parking_id` 指向本地模型采用的点位。打包时保留展示用的 JPEG 和缩略图及各自的摘要。全景对应视角只在用户选中时读入大图。标为 `compare` 的旧画面与当前画面共用构图，不能作为独立观测。

## 分层重建

在项目根目录执行，设置 `W` 为含计划和输入的本地目录。下例设定 `inputs.street` 为 `out/street`，其他输出同名，`inputs.cameras` 指向 `out/cameras.json`。实际输出需与计划里的相对路径对应。离线几何步骤使用带 NumPy、SciPy、Numba、Shapely、OpenCV、pyproj 等依赖的 Python 环境。独立的 `BPY` 解释器需要 Blender Python API 和 NumPy。几何工具和 Blender 不参与日常预览服务。

```sh
export PYTHONPATH="$PWD"
p="$W/plan.json"
for layer in street buildings survey; do
    python -m tools.build_district "$layer" "$p" --out "$W/out/$layer" || exit 1
done
g="$W/out/geometry"
python -m tools.build_district combine "$p" --out "$g"
python -m tools.build_district diagnostics "$p" --out "$W/out/diagnostics"
python -m tools.build_district projections "$p" --out "$W/out/projections"
"$BPY" -m tools.corridor.visit_views "$g" "$W/out/projections" "$W/out/visits"
"$BPY" -m tools.corridor.parcel_views "$g" "$W/out/cameras.json"
"$BPY" -m tools.corridor.render_elevations "$g" "$W/out/visits" "$W/out/models" \
    --materials "$W/materials" --device CPU --samples 16
```

`street`、`buildings`、`survey` 可以分别重建。每层的 `receipt.json` 记录计划原始字节的 SHA-256 和每份输出的 SHA-256。合并时拒绝混用不同计划、缺项、新增文件、符号链接和重名。更改计划文件的格式也会改变该摘要。计划摘要本身不验证放在同一路径下的全部输入。更换同名资料或代码时应保存新版本并重建受影响的步骤。

`diagnostics` 独立检查地面、物理接触和离散的净空样本。`projections` 在航测切片中投影建筑立面。`visit_views` 与 `parcel_views` 在合并几何上选取可见位置。`render_elevations` 可以用 `--device OPTIX` 或用 `--reuse` 提供上一轮经过核对的立面结果。不同设备、库版本和渲染种子可能改变图像字节。对照成像时保留输入、旧图和参数。

## 成品与重演

```sh
python -m tools.build_district package "$p" --out "$W/catalogue/zurich-lake"
python -m tools.verify_district "$W/catalogue/zurich-lake" --traverse --out "$W/verified.json"
```

核验一个已有版本时，在 `package` 后追加 `--expect "$VERSION_SHA256"` 并选新输出。版本不一致时不保留目标目录。比对旧包需保留原始图片、投影、视角、运行记录和元数据的确切字节。单独复用这些资料可以验证装配过程，不能由此断言已重新采集和渲染。最后按照[反馈实验](district.md)核对同一世界的图像或扫描、控制、姿态和下一次观测。

## 铁路、电车与接触网

街道构建保留 `line-*.geojson` 的 `art=32`、`name`、`linienart_txt`、要素标识与原折线。附加的运营方图层按 `tram{名称}-{east,west}.geojson` 放到数据目录，来源和 SHA-256 使用同名的 `.meta.json`。本地方案使用 `pylon`、`span`、`copper`、`anchor`、`brace`、`hook`、`bracepts`、`running`、`track`、`frog` 和 `turnout`。支撑网输入成组使用，电车钢轨与轴线要成对绑定。只提供市政轴线的地块不可宣称有 VBZ 实测对照。

先生成路面，再从路面三角形读高，最后扫掠两条轨头。覆盖线和同系统隧道门内延长段分别记录。道口小幅起伏使用加密截面和分段坡度平滑，不跨越抬高区。`rail-sections.json` 逐块记载来源、行号和截面数，`tram-support.json` 记录立柱与各段悬挂线端点的依据。在 `package` 时从实际 GLB 逐片读回内缘、立柱圆环和线段。将标定正射影像切成 50 m 的本地图块，保留源摘要和没有覆盖的位置。打包后运行 `python -m tools.verify_district WORLD --traverse`，无须原始 GIS 环境即可重算轨道对照。复算时校验图块归属、完整性与来源绑定，未重新读取原始 GeoTIFF。统计以截面为单位，含分块重复端点和自适应加密点。
