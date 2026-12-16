# Roadworld 工作台

[启动与依赖](../README_zh.md) · [GPU 任务相机与计时](gpu-camera.md) · [架构与代码评审](architecture-review.md) · [实验与验证](verification.md) · [重建、分支和批量评测](lab-workflows.md)

第一次使用时，先在项目根目录执行 `./studio.sh --lab --port 8930`，打开[世界库](http://127.0.0.1:8930/)。首次安装步骤见上方启动说明。前端为中文，直接读取本地服务提供的世界和观测。停止服务用终端中的 Ctrl+C。

已装有本地街区包的工作台可使用 [苏黎世湖岸](district.md)。在默认世界库中打开「漫游全线」，核对同视角航测网格、立面和跨航次标线，或从回放中的一个时刻分叉驾驶。

## 从一个问题开始

**如果提前制动，旁车还会切入吗？**

1. 在「坡道试验场」打开「场景编排」。初始纵距 20 m，旁车在右侧 3.5 m，速度 4 m/s。道路朝向由起点决定。拖动旁车可以修改相对位置，俯视图获得焦点后可用方向键细调。
2. 选择「运行对照」。查看触发帧，切换正常接近和提前制动。两组使用同一物理时间。观察车距、实际制动量、触发和完成的先后顺序。
3. 切到「空间」，旋转视角。左侧工具可显示轨迹、车名、面元或跟随自车。点右侧相机画面返回「驾驶」。播放时小窗标有该图像的实际时刻。暂停并等待重渲染完成，再逐帧比较。
4. 将旁车横向偏移改成 `+3.5` m，保持其他参数，重新运行。坡道左侧有意留下网格缺口。可以定位到最后一个成功样本及下一次失败的查询，导出中断记录。没有走完的时间段保持未知。
5. 回到世界库选「跨世界对照」，或直接在编排页使用此按钮。清单中各世界共享同一组输入，按顺序执行。即使另一个世界正好适合从对侧切入，也不会自动换边。可以中途停止，已开始的世界完成后才停。

「驾驶台运行」可用手动输入或启动时指定的控制源驾驶。普通切入对照用车辆当前状态计算控制量。若要观察传感器送达对决策的影响，使用下文的「观测对照」。

### 跨世界三维复盘

**同一条弯路，旁车从右侧切入能跑多远？** 打开弧形高架，把旁车纵距设为 20 m、横向偏移设为 −3.5 m、速度设为 4 m/s。保留 16 m 触发距离、3 s 横移、2.5 s 提前制动请求和 14 s 时限。点「跨世界对照」，选择要检查的道路，再点「三维复盘」。

- **当前条件**只测一列。**对比路径和切入侧别**保持其余输入不变，把起点航向、参考轨迹与左右两侧组合成四列。第一列保留当前条件。每次都重新运行两遍，用内置 PhysX 的状态反馈规则。没有相机输入、扫描输入或自定义控制器。入口会按已完成次数显示进度。中途停止时，正在执行的物理试验可以先结束，随后丢弃这次请求的结果。
- 当前条件已有结果时，网页只送出世界 ID、版本、场景参数及已有数值记录摘要。生成的复盘会将首跑与这个摘要比较，其他列只比较两次新记录。发生差异时点击带红点的格子，切换「首跑」「复跑」，在「原始记录」核对 SHA-256。既有清单、工作台近期回放和驾驶会话保持不变。
- **读格子。** 蓝格是完整试验，标记正常接近组的触发时刻或未触发。橙格显示中断前最后一个样本，若此前已触发还会另列该时刻。灰格缺少起始条件，没有轨迹。首屏优先挑选只改变一项输入、结果从完成变成中断的一对条件，能这样比较时先显示完整的一组。
- **同刻看车。** 拖动纵距图或逐样本前进，分别点「正常接近」「提前制动」。勾选「切换时锁定时刻」再换格。目标试验没有这一帧时，页面会说明原时刻缺失，时间轴只到实际记录的最后一帧。没有运行的驾驶策略不补造数据。换路径还会改变自车跟踪目标和纵距定义，结果不能只归因于旁车。
- **保存。** 「下载 HTML」保留可独立打开的整份复盘。三维视图需要 WebGL 2，压缩记录需浏览器支持 `DecompressionStream("deflate-raw")`。没有 WebGL 时仍能查看轨迹数值。ZIP 保存点云、接触网格、两辆展示车、两次清单、输入和运行环境摘要、完整物理记录。相同的物理记录只存一份。文件包含道路几何与位置，请按来源权限保管。
- **复用。** 「导出复跑清单」保存当前列全部选中世界、输入和当前这一次的结果，可在「跨世界对照」载入。「原始记录」还能下载单格的数值 JSON。独立 HTML 可以在服务停止后使用。

**命令行。** 直接读取同一组世界包的 `verify_transfer.py --library` 输出，按给出的目录顺序排成多列。仅有 HTTP 清单时，先用 `--plan 清单.json --library 道路库 --out 新目录` 生成完整记录。下面按默认值比较弯桥和坡道的右侧切入。独立运行时需先生成过 `--sample` 或 `--lab` 并激活对应 Python 环境。

```bash
lib=assets/generated/examples
out=$(mktemp -d)
for path in heading route; do
  code=0
  python tools/verify_transfer.py --library "$lib" \
    --params "{\"path\":\"$path\",\"offset_m\":-3.5}" --out "$out/$path" || code=$?
  printf '%s exit=%s\n' "$path" "$code"
  if [ "$code" != 0 ] && [ "$code" != 2 ]; then break; fi
done
python tools/export_study.py --library "$lib" --runs "$out/heading" "$out/route" \
  --out "$out/study.html"
python tools/export_study.py --check "$out/study.html" --require-current-viewer \
  --library "$lib" --repeat
```

`--check` 直接读取 HTML 或 ZIP 中的数据，不执行其中的 JavaScript。它会核对每次的输入、结果、完整或中断记录和摘要。`--require-current-viewer` 另查 HTML 及脚本与本机模板是否一致。提供 `--library` 后重建空间几何比较，`--repeat` 再独立运行每格一次，逐项与两次原记录核对。`repeat_identity` 单列本次 Python、PhysX 二进制和代码摘要有无变化。数值可以复现时，环境标识仍可能不同。

`export_study.py` 输出的 `first_pass` 分列完成、中断和缺条件。退出码 0 表示记录检查一致，包括一致地中断。发现首跑与复跑或原清单不同时返回 1，仍可输出标明差异的复盘。输入无效、缺文件或本地复算不一致也返回 1，命令行参数错误另计。输出不覆盖已有文件。当前上限为 ZIP 96 MiB、解压后 256 MiB、2,048 项。超过时按世界或条件拆分。

**主世界在另一目录时。** 可以在 `verify_transfer.py` 和 `export_study.py` 的 `--library` 后另加 `--road`。这与启动工作台时选择主道路的语义相同。下例分别对应 `--lab` 和本机安装的实采主世界。文件名替换为实际下载的 HTML。

```bash
python tools/export_study.py --check roadworld-study.html --require-current-viewer --repeat \
  --library assets/generated/examples --road assets/generated/lab/worlds/arc-bay

python tools/export_study.py --check roadworld-study.html --require-current-viewer --repeat \
  --library assets/generated/worlds --road assets/waymo002-v1
```

### 先看道路能支持什么

世界库可按外部导入、程序生成、标线、留出视角、深度检查或配准切入筛选。筛选中，顶部入口跟随可见结果，清除筛选后回到手选世界。没有匹配项时不能从原入口启动另一条路。世界名可以相同，区分实验请看「路面范围」下的「数据来源与版本」。

打开「路面范围」，先选沿参考轨迹或沿起点航向，再选择左右间隔。三条线是中心和相对左右偏移的地面查询位置，没有车道语义。底图按米制等比例显示接触网格，方向沿路径首尾连线，左侧为起点一端。虚线和叉号表示缺口。高差图以中心起点为零，高低方向为独立刻度。可拖动两幅图、滑块或用方向键选样本，点表格中的距离跳到该行第一次缺少地面的位置。

「漫游至此处」把相机移动到所选里程的参考轨迹中心，保留相机相对起点的安装偏移。侧线断开时，中心仍可能有网格。如果选的是起点航向、参考轨迹不可用或中心缺失，入口会标为「从起点漫游」。此操作不改变车辆出生点、驾驶条件或编排草稿。

「采样数据」导出 `roadworld.road-profile.v1`。三条线分别按 `offsets_m` 中的有符号横向偏移计算。每行从水平里程开始，后接左、中、右三组世界 XYZ，缺高程为 `null`。`first_missing` 记录样本下标，`null` 代表该线在本次采样中未见缺口。间隔通常为 0.25 m，超过 1 km 的路径最多取 4,001 个位置，最后一点取精确终点。原网格有效单元按 X 外层、Y 内层、每字节低位优先编码在 `grid.valid_xy_bits_lsb`。采样点之间可能有缺口，车辆外廓和车轮还需运行时验证。

### 原图标线

这条路径适合检查一条看得清楚的标线与车的空间关系。照片、车辆轨迹、拟合线和留出点可以分开追溯。真实道路需要有标定的原图，只有点云时请保留「未核验」。

**用廊桥试一次。** 使用 `./studio.sh --lab` 的海湾廊桥，先在「场景编排」跑一对切入轨迹，回到世界库，打开「路面范围」→「原图标线」。合成示例会自动打开。蓝点帧用于拟合，绿点帧留作检查。

1. 选择本车道的一条边线。在 `axis-9` 上标近处的虚线中心，在 `axis-37` 上标同一条虚线的远处。可多选点。同一条物理标线一直使用同一名称。留出帧的相机向左平移并升高，不能按画面左右重新命名。
2. 到 `offset-37` 的留出图，找同一段，点选清晰的标线中心。滚轮或加减按钮缩放，按钮中的百分比相对完整画面。放大后拖动画面平移。点选或拖动已有标记调整位置。方向键每次移动 0.5 个原图像素，按住 Shift 每次移动 5 个像素。横纵数字可直接输入。
3. 选择「关联已有轨迹」。如果在新页刚完成编排，点击刷新图标。选择「核验标线」，查看原结果和左右各移 1 m 的结果。可点击留出点返回其原图。预测线只在拟合区间内按接触网格高程投影，图中没有计算遮挡，线段穿过其他车辆不表示识别了被挡住的漆面。
4. 检查交点列表。车辆中心的交点时刻由相邻两个物理样本线性插值。留出点能包围该位置时，显示交点相对留出插值的有符号法向距离。「最近帧」另开回放，停在最近的真实物理样本。此时轨迹不变，预览线也不会覆盖回放里已有的证据。
5. 「保存标注」保存 `roadworld.marks.v1`，可以继续标注。「保存核验记录」保存包含标注、结果、已有轨迹和交点的 `roadworld.mark-preview.v1`，无需继续保留原服务会话。两项均不含原图。结果预览后再修改的标注，应与事先固定的留出检验区分开。

**准备自己的输入。** 先选择互不重复的拟合和留出帧，至少各一帧。下例使用已生成的廊桥。通用标定格式见下方「标定图像」。标线只需原图、相机内参、畸变、尺寸与曝光姿态。准备包时不会读取天空、动态物体遮罩或参考深度。转换后的前视序列可用 `--converted-front path/to/sequence` 替换 `--rig`，帧 ID 用十进制整数。

```bash
world=assets/generated/lab/worlds/arc-bay
rig=assets/generated/lab/inputs/arc-bay/checks.json
out=$(mktemp -d)
python tools/prepare_marks.py --world "$world" --rig "$rig" \
  --fit axis-9,axis-37,axis-65,axis-93 \
  --check offset-9,offset-37,offset-65,offset-93 --out "$out/cameras.zip"
```

在同版道路的「原图标线」中打开 ZIP。浏览器逐张核对原字节摘要、尺寸与分组。工作台的核验请求包含相机参数、摘要、标注坐标和可选的轨迹编号，图像字节留在浏览器。ZIP 本身含原始照片，避免存入 Web 目录。仅使用经授权的本地资料。每包最多 24 帧、96 MiB，每张不超过 2400 万像素。当前交互核验一次最多 12 个标线名、192 个点，元数据与标注合计不超过 64 KiB。

**从原始文件重算。** 下面的文件名按浏览器保存位置替换。有完整关联轨迹时，`--repeat` 用内置 PhysX 重跑两种驾驶策略并比对全部记录。没有关联轨迹的预览省略该选项。核验用到的相机、帧用途和图像字节任一变化，均须回查原始输入。第二条命令在新目录生成正式标线文件，重启时可用 `--evidence-dir` 指向该目录。浏览器不会自行写入已有世界。

```bash
python tools/verify_mark_preview.py --world "$world" --rig "$rig" \
  --preview arc-bay-mark-preview.json --repeat
python tools/measure_lanes.py --world "$world" --rig "$rig" \
  --marks arc-bay-marks.json --shift-m 1 --out "$out/evidence"
```

### 俯视编辑

切到「俯视编辑」，用鼠标拖动旁车。方向键每次移动 0.1 m，按住 Shift 时每次移动 0.01 m。在前车制动模式下，回车键切换选中的车辆。滚轮或加减键调整比例，拖动空白处平移，按数字 0 回到两车起点。右上角定位按钮可切换全网格和两车视野。

青色标尺显示布置时设定的纵距和横向偏移。选择参考轨迹时，标尺沿轨迹弯折。底部中心距是直线距离。切入条件按运行中每个物理步的实际位置计算，车辆重合前可能已经触发。斜纹表示接触网格没有覆盖。车辆是方向图标，在小比例下会放大。位置和碰撞判断须看运行记录。

### 看懂距离和时间

| 入口 | 距离 | 触发与控制 |
|---|---|---|
| 沿起点航向 | 两车中心差在起点方向的投影 | 固定航向，横向按余弦过渡 |
| 沿参考轨迹 | 两车投影到有向折线后的里程差 | 里程按水平面弧长计算，参考轨迹末端不外推 |
| 已配准路网 | 已存报告中的后轴间距 | 独立的 esmini 事件及实际回调时刻，允许与跨过阈值的物理步不同 |
| 前车制动 | 主会话中的两车中心距 | 当前道路网格内摆放，设定前车减速度和开始时刻 |

偏左为正。车辆中心距、后轴距和车身净间隙是不同的量。达到触发条件与实际车身接触分别记录。主仿真步长 10 ms，常规控制周期 50 ms，同步模式下每次 HTTP 推进 100 ms。执行器延迟 30 ms。用户看到的帧率和虚拟时间独立。

「沿参考轨迹」只接受有限、不自交、无相邻重合点且起点落在路径上的参考线。路线几何可用也不保证路面处处有接触支持。没有可用路线的世界仍可使用起点航向。前车制动编辑器另支持 OpenSCENARIO 1.0 的两车线性制动子集，随附 OpenDRIVE 是示意走廊。

## 驾驶、检查和复跑

从世界库选「进入驾驶」→「开始驾驶」。`W/S` 对应油门和制动，`A/D` 转向，`Space` 暂停，`V` 切换车后和前视，`G` 切换 D/R，`R` 重置。触控布局提供踏板。驾驶台切到「空间」后可检查当前会话的历史样本，拖动历史游标不会重写仿真状态。主动录制在开始时选择，结束后下载 ZIP。长会话导出的轨迹有保留窗口，先看 `retention`。

- 「最近对照」保留当前服务中的最后 8 份交互报告。重启前导出 HTML 或 JSON。编排草稿和保存的机位留在本浏览器，按世界及道路版本隔离。
- 「复跑报告」接受本地切入、观测对照的实验 JSON、离线 HTML 或报告里的完整 ZIP。导入只读取记录，并向服务发送支持的场景参数。旧轨迹用于比较，不会直接变成当前会话状态。配准报告来自独立实验，按原工具复核。
- 「跨世界对照」另有「载入清单」「导出清单」。已完成、运行中断和起点不支持分开计数。打开某行时重新计算并核对完整报告摘要。批量测量本身不挤出最近的交互报告。
- 观测、文件与输出目录均可能包含图像和位姿。只在获准环境保存或传递它们。浏览器不接受任意服务器路径、Python 模块或模型上传。操作员在启动前指定受信目录。

### 让读者看见同一个时刻

在回放里暂停，打开「同机位」。两组用同一台相机和相同背景，区别来自该时刻车身的位置与可见性。可查看叠影、拖动分界线或查看车辆掩码。放大局部可以检查一处像素在两组中分别属于谁。变换机位的跟车画面有助于驾驶观察，但两张跟车图不能直接按屏幕像素判断位移。

有配准记录的世界在「空间」里可切换原路网和移位对照。其余有标线证据的世界可在「标线交点」看车辆中心穿过各条拟合线的全部时刻，点时间跳到相应位置。一次切入可能有多次交点。没有观测、超出拟合区间或提前中断时，未观测部分保持未知。

| 想交给复核者的材料 | 在哪里保存 | 可检查的范围 |
|---|---|---|
| 一份可以直接打开的对照 | 导出对照 → 离线交互报告 · HTML | 一个光学时刻、两条完整物理轨迹、已有证据。勾选三维模型后可旋转、逐帧查看车辆和模型 |
| 原始记录 | 离线报告 → 数据包 | 完整 ZIP。含实验 JSON、同机位 ZIP、可选几何和标线。无需执行页面脚本即可校验 |
| 数值计算 | 导出对照 → 完整报告 · JSON 或 CSV | JSON 用于完整复跑。CSV 用于表格分析 |
| 只看一对图片 | 同机位 → 导出复核数据 | 两张图、静态背景、遮挡深度、车辆归属和相机参数 |
| 静态阅读 | 离线报告 → 打印 | 可用浏览器另存为 PDF，完整时间轴及图层交互保留在 HTML |

独立 HTML 的相机画面锁定导出时刻。移动时间轴可检查其他时刻的物理状态与空间位置，不会在离线环境重新渲染相机。模型中未嵌入训练权重或原始实采序列。打开自己生成或受信的 HTML 即可阅读。陌生文件先用命令行检查。用 `--require-current-viewer` 对照本机同版本的查看器和完整内容，换过前端版本后字节可能不同。

```bash
python tools/verify_review.py --review comparison.html --save-zip review.zip
python tools/verify_review.py --review review.zip --world path/to/world --repeat
python tools/verify_paired_view.py --pair pair.zip --report comparison.json
```

普通切入复跑只用动力学。有图像投影的观测对照还要指定 `--appearance-dir`。已配准的 esmini 记录需用原始输入和专用工具验证。若要核对标注所用图像，给 `verify_review.py` 添加 `--images` 和完整原图路径列表。

### 观测对照

选择「观测对照」→「扫描制动」。在起点前方 9 m 放置静止前车，运行四个独立的 3 秒会话。

| 会话 | 唯一的干预或用途 |
|---|---|
| 正常接收 | 示例控制器读取已送达的几何扫描 |
| 再跑一次 | 检查观测、指令和物理样本是否重现 |
| 屏蔽扫描 | 继续计算扫描和相机，只在控制器入口移除扫描 |
| 无前车 | 去掉前车，检查路面或其他背景是否也触发制动 |

打开「制动依据」查看光束采样时刻、整帧交付、控制器请求、生效时间和第一处状态差异。控制器用距离、水平角、垂直角、命中状态以及已知安装高度。类别和离地高度由仿真器事后解释。无车时也制动就不能把制动归因于前车。没有接触只描述这个仿真窗口。

把同一控制器接入驾驶台可运行以下命令。相机有新交付时插件才作出决策。启动后的示例实验始终使用固定的内置控制器，自己的控制器在驾驶会话中运行。

```bash
./studio.sh --sample --components examples/scan-feedback.json --port 8930
```

自定义插件从 [scan_example.py](../roadworld/scan_example.py) 和 [scan-feedback.json](../examples/scan-feedback.json) 起步。工厂在每个会话或重置时创建独立的可调用对象，接收 `observation`，返回 `VehicleControl` 或可校验的控制字典。外部进程可以使用 `external` 和同步 HTTP。服务只加载启动配置允许的工厂。

### 控制器输入

在「观测对照」中选择「控制器输入」。亮度探针按前视图像的平均亮度改变油门，用来检查图像通路。扫描示例只根据前方窄带回波请求制动。两者都没有物体识别能力。每组从相同道路和静止前车条件独立开始，包含原始输入、基准复跑、传入同尺寸黑图、移除扫描和同时干预。每次有新图像送达才请求控制量。

「查看报告」里先切换「相机输出」和「传入图像」。置黑时，相机依然在渲染，交给控制器的字节已被替换。点击「指令生效」或「位姿不同」，可以查看对应物理步两组自车中心的距离。下方画面来自最近一次不早于该时刻的决策，采样、送达与决策分别标时。只有位姿变化后才开始采样的实际回波与图像，才计入后续观测差异。没有变化的通道与未完成的运行分别说明。

在本页离开前保存 HTML。世界库的「复跑报告」可读取内置示例的受限输入报告，按道路版本匹配，按当前相机与扫描配置重跑。它只向服务发送内置示例名称，比较两份实验 JSON 及其中的输入摘要。分辨率、权重或可执行文件改变都可能出现差异。浏览器不会根据报告加载插件。

#### 自选控制器

以下命令适用于已经编译 GPU 相机并启动过 `--sample` 或 `--lab` 的环境。用本地受信任的 `module:factory` 替换 [image-probe.json](../examples/image-probe.json) 中的 `provider`，即可试验自己的控制器。模块必须已安装或在当前 Python 的导入路径中。配置只含 `control_source`，可给工厂传 `options`。每组重新创建控制器实例，进程级全局状态仍可能共享。命令行默认相机宽 384、60 个扫描方位，复跑网页报告时按原值设置 `--camera-width` 和 `--lidar-azimuth-steps`，后者是报告中光束数除以 8。纹理世界另传 `--appearance-dir`。

```bash
out=$(mktemp -d)
world=assets/generated/examples/test-range
python tools/verify_policy.py --world "$world" --signals-only \
  --components examples/image-probe.json --out "$out/first"
python tools/verify_policy.py --check "$out/first/policy.html" --require-current-viewer
python tools/verify_policy.py --world "$world" --signals-only \
  --components examples/image-probe.json --against "$out/first/policy.zip" --out "$out/repeated"
```

- 网页使用受限接口。`--signals-only` 只把时钟、相机内参与 JPEG、扫描时序与回波、车身总线字段传给回调。原接口还含世界位姿、可见框和对象 ID。只有控制器入口受干预，感知设备和正常驾驶会话的协议不变。进程内 Python 代码有本机权限，这个过滤器不提供进程隔离。
- `--check` 只读取 HTML 中的记录或 ZIP，核查摘要、输入重建、物理位姿、时序、干预与汇总。加 `--require-current-viewer` 后还将 HTML 与本地模板重生成的字节逐一核对。离线校验不执行报告中的脚本，也不重新计算图像或车辆动力学。需要重跑时明确指定道路、组件和 `--against`。
- `policy.zip` 中 `policy.json` 记录五组指令、位姿、接触时刻和输入摘要。`inputs.zip` 以摘要为文件名保存去掉临时会话标识和链接的原始输入。`pictures.bin` 保存原 JPEG 与替换黑图，按 `index.json` 中的偏移和长度读取。即使过滤了回调参数，证据包仍含完整的仿真标注和原始观测，请留在授权环境。
- 无差异也可以是有效观测。检查成功且全部完成、基准复现时返回 0。运行中断或基准不一致返回 2。与旧记录不符或校验错误返回 1。命令参数错误另计。文件摘要可以核对内容一致性，不能证明来源可信。

**一份旧结果在本机复跑有差异。** 用 `--against` 后，报告不同时查看输出的 `difference`。若 `identity_only` 为真，记录中的代码、配置或 PhysX 文件标识有差异，其余实验记录相同。仍然返回 1。若 `cases` 有内容，先看受影响的试验，再看 `first`。每个下标从 0 开始，缺少的时刻为 `null`。按控制器收到输入的时刻比较原始记录 `packet_sha256` 和实际传给它的 `supplied_packet_sha256`。相机、扫描、发出指令、生效指令和物理位姿分别记录差异。同刻差异不能单独证明哪一步造成了下一步的改变。

```bash
python tools/verify_policy.py --check this-run/policy.zip --against previous/policy.zip
```

## 从画面到三维位置

在「探索空间」拖动旋转，滚轮或双指缩放。空间概览会淡化部分前景以露出路面。检查原始几何时切到「点云」「面元」或「接触网格」。有匹配导出资产才显示 3DGS 和叠加层。

- **面元**按原始中心、半径和法向显示有限圆盘。点击后返回射线与最近交点，未命中也可导出。支撑点数统计同一体素内参与计算的输入点，不能视为独立样本数或置信度。法向未统一朝上。
- **自由漫游**用鼠标或触控拖动转向。`W A S D` 平移，`R F` 升降。参考轨迹进度条沿道路移动相机，用可查询路面的高程差保持相对高度。「回起点」恢复初始光学位姿。这里不放置车辆，不执行控制器。
- **检查像素**把漫游画面带到「取景」，重新生成该机位，检查 JPEG 摘要。直接「取景」也可选当前空间机位。使用驾驶相机内参，空间观察镜头的视场角可能不同。
- **空间定位**只对有限深度开放。可先「设为起点」，再选第二个像素。方向键按一个像素移动，Shift 加方向键按十个。两点直距是三维弦长。导出测量 JSON，点「返回取景」导出同一观测的 ZIP，可在别处离线检查。换层不会改变底层测量，换机位会清除起点。

```bash
python tools/verify_measurement.py --measurement points.json --view view.zip
# 有对应版本道路包时，还可检查同一 XY 的地面高程
python tools/verify_measurement.py --measurement points.json --view view.zip --world path/to/world
```

「取景」中的「复核测量」重新渲染指定机位，比较图像、深度、来源、位置及距离。只有观测文件时，离线工具可以检查数据内部一致性，`contact_checked` 为 `false`。一对共同被修改的文件不能自行证明真实性。

### 三维取景与表面导出

在「取景」中打开「三维取景」。用「原机位」对准原图，切换斜视或俯视看遮挡关系。拖动和远端裁剪只改变显示。旋转时可以抽样，停止后显示完整结果。点选始终回到原始像素和相机深度，测量起点与二维取景共用。点到空洞时保留原选择。若 8 个屏幕像素内另有可见点，界面会显示相隔的屏幕距离和该邻点深度。只有点击「选邻点」才改测该点，它可能属于另一物体。

- 「点云」和「来源」可导出 PLY。每个有深度的原像素对应一个点，保留行列、颜色、光轴 Z、来源和可用的着色帧编号。
- 「表面」只连接同层且满足局部几何条件的相邻射线。约束可减少轮廓处的拉伸，也会漏掉一部分真实陡面。背面与断口不封闭。法向着色按可见三角面的世界法向显示，不改变导出贴图。选择时取原始像素，不能把三角形内插当作额外观测。
- 「导出 GLB」包含未裁剪的可见三角面和**完整取景 JPEG**，包括未贴到表面的区域。导出前留意图像使用权限。文件采用右手米制，坐标原点在光心，GLB 的 XYZ 依次对应道路的 YZX。还原世界位置时先恢复轴顺序，再加上 `asset.extras.world_from_camera` 的平移列。每个顶点的 `_SUPPORT` 和纹理坐标保留来源及原像素中心。材质按原色显示，独立查看器如只看到背面可转到原机位一侧。
- 两种导出均使用当前帧的完整数据。另存「原取景 ZIP」供复验。这些几何可用于看图与定位，不可直接替换物理接触网格。

```bash
python tools/verify_observation.py --view view.zip --cloud observation.ply --exact-rgb
python tools/verify_surface.py --view view.zip --model surface.glb
# 也可从取景 ZIP 直接生成新的 GLB，随后读回检查
python tools/verify_surface.py --view view.zip --out regenerated.glb
```

不同 JPEG 解码器可能在色度上采样时产生舍入差异。省略 `--exact-rgb` 仍会报告颜色差异，点位置和来源检查不变。

### 原始点对照

打开海湾廊桥的「探索空间」→「取景」→「三维取景」→「原始点」。先看斜视图，选「定位分歧」。同一像素可能既有近处的桥拱，又有远处的楼。白圈表示当前绘制的位置，虚线把该像素中心射线上的两种深度连起来。切回原机位，两端投影重合。切换「替代深度」只移动分歧点，底栏保留两种读数。可点击右侧差异图精调选点。切回「点云」后测量和导出仍使用原取景。

**如何判读。** 只在扩展面元提供深度的像素内查找原始点。先排除重建时未用的检查帧，再按扩展层的裁剪范围选点。将每个点按取景相机投影，每像素取光轴 Z 大于 0.1 m 的最近点，同深度保留输入中较早的一行。原始点更近用青色标记，更远用粉色，深色区域没有这组对照。两种深度相差超过 0.42 m 时，替代方案采用原始点的 Z。0.42 m 来自当前扩展面元的最大半径，仅用于提示分歧。原始点可能来自被挡住的表面，不能直接据此决定哪一组正确。

**接入自己的输入。** 先按下文接入点云，并用同一份原始输入和 `--context` 构建标定图像包。给原始点建立单独索引，重启工作台。默认本机库从 `assets/generated/returns` 读取，外部库用 `--returns-dir` 明确指定。选 `--lab` 会生成配套的合成练习。没有对应索引的世界不显示「原始点」入口。

```bash
python tools/prepare_returns.py --world assets/generated/worlds/road-a \
  --source /path/to/road.npz --out assets/generated/returns
```

**核验导出。** 「对照 ZIP」包含原始 `view.zip`、`source.json`、实际投影点 `returns.ply`、替代的 `alternative.f32` 和汇总 `comparison.json`。替代文件的格式与原始深度相同。图像仍然属于原取景，不随深度重新着色。PLY 中的 XYZ 是输入点的真实坐标，投影可落在像素内任意位置。网页显示的替代位置沿像素中心射线计算。NPZ 的点序号从 0 开始。PLY 来源按拟合扫描的先后顺序连接，`fit_index` 是连接后的下标，界面会拆回帧号与该帧过滤无效点后的下标。原始点索引、图像和导出物按采集数据的权限保管。

```bash
arc=assets/generated/lab
world="$arc/worlds/arc-bay"
points="$arc/inputs/arc-bay/road.npz"
python tools/verify_returns.py --bundle arc-bay-returns.zip \
  --world "$world" --source "$points" --view arc-bay-view.zip
out=$(mktemp -d)
python tools/evaluate_returns.py --world "$world" --source "$points" \
  --bundle arc-bay-returns.zip --analytic-bridge --out "$out/reference"
```

仅有对照 ZIP 时，可单独运行 `verify_returns.py --bundle 文件名`，这能复算所附点的位置、选用规则与深度。给出 `--world` 和 `--source` 才会搜索所有原始点、检查最近点和遗漏。单独下载过「原取景 ZIP」时还可用 `--view` 做逐字节核对。实采项目可将第二条命令的 `--analytic-bridge` 换为 `--reference-depth reference.npz`。文件包含标量字符串 `view_json_sha256` 和同尺寸浮点矩阵 `depth_z_m`，单位为米，缺失为 NaN。参考文件应来自同一光学位姿、内参和像素中心，来源及独立性需单独确认。没有共同像素时写出空统计，退出码为 2。

### 两个机位看到的是同一处吗

「双机位」以当前取景为 A。B 可选邻近机位、已存机位或原位重拍。邻近机位沿 A 的水平朝向前移 1.5 m、向左 0.75 m。选一点观察它投到 B 的位置。正值表示 A 点投影比 B 记录得远，负值表示更近。色彩在绝对差达到 1 m 时饱和，数据保留实际数值。可定位第 95 百分位的具体样本，也可展开反向统计。

切换「B 外参左移 1 m」只改分析使用的 B 位姿，沿相机光学 X 负向移动。两张图均不重拍。指标在同一方向的原外参与错位条件都有深度支持的点上计算。镜头后方、画面外部、目标无深度分别记录。共同支持只表示能够计算，遮挡、深度近似和视差都会产生差值。均匀平面可能在外参移动后仍然没有深度差。

```bash
python tools/verify_overlap.py --bundle overlap.zip
python tools/verify_overlap.py --views a.zip b.zip --out comparison-of-views.json
```

### 取景 ZIP

`view.json` 记录世界、版本、渲染器、内参 `K`、`world_from_camera` 和载荷摘要。`color.jpg` 是完整画幅，`depth.f32` 是从左上开始、逐行、小端 float32 的光轴 Z，单位米，缺失为 NaN。对零基像素 `(u,v)`，求 `d = inv(K) @ [u+0.5, v+0.5, 1]`，用 `Z * d / d[2]` 得相机坐标，再做相机到世界的刚体变换。

| `support.u8` | 含义 |
|---|---|
| 0 | 无有限深度 |
| 1 | 主渲染深度，可来自面元或高斯估计 |
| 2 | 主面元与静态图像投影 |
| 3 | 仅按方向取天空颜色 |
| 4 / 5 | 接触三角面，无 / 有静态图像投影 |
| 6 / 7 | 扩展面元估计，无 / 有静态图像投影 |
| 8 | 多视图估色，未给出深度 |

投影模式下 `contributors.u8` 的第 i 位表示 `reprojection.views[i]` 参与了该像素着色，最多 8 个候选。统计在 JPEG 编码前完成。可选 `sensitivity.u8` 仅检查扩展层，0 表示未检查，1 表示变化较小，2 表示半径减半后失去深度，3 表示深度变化超过 `view.json` 中的扰动量。这不是误差界。扩展层和估色不会改变接触、几何扫描或前车遮挡。

「扩展取色」可继续从更多标定帧寻找静态可见颜色，只对主层、接触面或扩展面元已有深度且未投色的位置生效。此时可选的 `additional.u16` 按小端 uint16 保存，0 表示未使用额外帧，其余值减一后索引 `additional_views`。扩展取色用于漫游、取景和同机位检查，驾驶传感器保持原配置。

## 接入道路与重建资产

### 先用浏览器创建一个世界

选择「接入世界」→「设计道路」。调整几何后旋转查看道路、起点投影和接触覆盖。可以下载输入示例 NPZ、道路包和生成记录。用「从点云重建」导入自己准备的米制 NPZ。导入程序生成的输入时请如实选择「程序生成」。生成记录中的摘要用于绑定原始输入，不包含完整 NPZ。

浏览器入口只向本机服务提交所选文件。文件最大 32 MiB，解压后的数组合计最多 64 MiB，单项最多 100 万行。大规模点云走下面的命令行工具。只有本地默认可写库提供「在本机库中持久保存」选项，默认未勾选。样例和外部库只在当前服务内加入新世界。已存在的标识无法覆盖，临时世界在服务退出时清理。

```bash
python tools/rebuild_world.py --record design.json --out /path/to/new-design
python tools/rebuild_world.py --record imported.json --npz input.npz --out /path/to/new-import
```

先激活 Python 环境。以下路径是示例。每个新包、构建输出和核验目录应各自独立。选择一个已有库时还可设置 `ROADWORLD_PRIMARY`、`ROADWORLD_APPEARANCE`、`ROADWORLD_EVIDENCE`。首个参数使用 `--sample` 或 `--lab` 时，脚本改用样例专属目录。原始数据无需放入 Web 根目录。

### 1. 几何

```bash
python tools/build_point_world.py --id road-a --title "测试道路" --npz /path/to/road.npz
python tools/build_point_world.py --id road-b --sequence /path/to/sequence --count 60 --stride 2
```

| 输入 | 约定 |
|---|---|
| NPZ | `points[N,3]` 为静态点，`route[M,3]` 为有序地面参考线。可提供 `rgb[N,3]` uint8 和独立的 `check_points[K,3]`。数组直接按米制、右手坐标读取，不加载 pickle |
| 逐帧 PLY | `ego_pose/000000.txt` 是车体到来源世界的 4×4 位姿。`lidar/background/000000.ply` 提供车体坐标 XYZ 和 `red/green/blue`。可选 `mask` 为零时丢弃。首帧去平移和偏航，保留重力方向。每五个输入的第五帧留给点云检查，全部输入的姿态仍可用于轨迹先验 |

道路系 XYZ 向前、向左、向上，单位米。轨迹给出粗略高程先验。`--spawn-m` 按轨迹起点里程选择出生点，默认 10 m。`--radius` 默认 7 m。`--follow-route` 让该道路默认沿参考轨迹试验。合成输入应加 `--synthetic`。源点需先剔除动态交通参与者。接触面采用单值高度场，桥下和桥上等同一 XY 的不同地面应拆开处理。

### 2. 标定图像

把多相机帧写成 `roadworld.rig.v1`。`version` 为 `manifest.json` 原始字节的 SHA-256，帧 ID 与相机 ID 应能唯一标识视角。同一曝光组共用 `capture_id`。实际可读的完整样本见 `--lab` 生成的 `assets/generated/lab/inputs/arc-bay/survey.json` 和 `checks.json`。

```json
{
  "schema": "roadworld.rig.v1",
  "world": "road-a",
  "version": "<manifest SHA-256>",
  "frames": {
    "frame1": {
      "image": "rgb/one.png",
      "dynamic_mask": "mask/one.png",
      "sky_mask": "sky/one.png",
      "camera_id": "front",
      "capture_id": "1",
      "size": [640,400],
      "K": [[480,0,320],[0,480,200],[0,0,1]],
      "distortion_k1_k2_p1_p2_k3": [0,0,0,0,0],
      "world_from_camera": [[0,0,1,0],[-1,0,0,0],[0,-1,0,2],[0,0,0,1]]
    }
  }
}
```

使用原始针孔内参和畸变。光学轴为右、下、前。相机位姿变换到当前道路世界。示例矩阵只描述示意机位，导入时必须使用自己的标定。相对路径限制在 JSON 所在目录内。动态遮罩非零即排除，天空遮罩非零用于方向着色。遮罩与输入图尺寸必须一致。以下命令假定输入已经包含列出的各帧。

```bash
python tools/build_appearance.py --world assets/generated/worlds/road-a \
  --rig /path/to/survey.json --frames frame1,frame2,frame3 \
  --context /path/to/road.npz --parallax
```

`--context` 可省略。指定时提供构建当前道路的同一 NPZ 或 PLY 目录。`--parallax` 从有重叠的同相机静态视角建立颜色候选。若没有足够的观测就保留缺口。检查帧不能同时用来构建纹理。已转换的多相机输入也可使用 `--converted /path/to/sequence --frames 0@0,4@0,0@1,4@1`，需与建路时的原点位姿和坐标变换一致。

### 3. 高斯背景

已知局部道路和高斯坐标之间的刚体变换时，可用下面的绑定文件另外创建一个世界，原包保持原状。检查点来自本地可信的 Street Gaussians 或 StreetCrafter 背景格式，需要 CPU PyTorch 作导入检查，实际相机需要配置好的 CUDA 与 StreetCrafter 运行环境。

```json
{
  "schema": "roadworld.gaussian-binding.v1",
  "world": "road-a",
  "version": "<source manifest SHA-256>",
  "checkpoint_sha256": "<checkpoint SHA-256>",
  "checkpoint_format": "street_gaussians",
  "basis": "说明对齐依据与适用范围",
  "world_from_gaussian": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
}
```

仅当两坐标系确实重合才用单位阵。尺度变化、镜像和未确定的外参需要先在上游解决。`street_gaussians` 对应 RGB 天空立方体，`street_crafter` 对应 logit 天空，也支持无天空的静态背景。模型需有兼容的 float32 背景张量和 0–3 阶球谐系数。普通点云或任意 PLY 不能直接当作检查点。

```bash
python tools/bind_gaussian.py --world assets/generated/worlds/road-a --id road-a-gs \
  --checkpoint /path/to/weights.pth --binding /path/to/binding.json
python -m tools.build_preview --road assets/generated/worlds/road-a-gs --versioned
```

导出依赖见[预览环境](../README_zh.md#空间与高斯预览)。新包记录本机检查点路径和摘要。移动到新环境需重新指定对应文件。导出高斯背景供本机浏览器检查时，将生成包含高斯参数的派生 PLY。原始观测、权重、派生数据和录制请分别按来源权限管理。
