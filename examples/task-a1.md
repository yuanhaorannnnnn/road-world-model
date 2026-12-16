# Model Hub、合成数据与外参核验

## 本机模型

服务须监听 127.0.0.1。POST 使用 application/json。浏览器从同源工作台调用。注册表随服务进程退出清空，同一 ID 在进程内不能改写。GET /api/models 返回 models。预置 human、image、scan、ego-only，后三者用于诊断。

POST /api/models/register 示例

```json
{"id":"my-scan","name":"扫描探针","kind":"python_plugin","plugin":"scan","version":"1"}
```

Python 只接受内置 image 和 scan，规则用 kind=rule 与 plugin=ego-only。浏览器不能指定导入名、源码或路径。外部策略先在服务启动参数中列出允许的完整地址，例如 `--model-endpoint http://127.0.0.1:8123/step`，可重复。注册请求示例

```json
{"id":"local-v3","name":"本机同步策略","kind":"http_external","version":"v3","endpoint":"http://127.0.0.1:8123/step","sensors":["camera","lidar"],"timeout_ms":500}
```

策略接收 POST JSON，顶层含 version 与 observation。观测按 policy_check 的 signals_only 白名单裁剪，camera.jpeg_base64 为 JPEG，lidar 可为 null。每次请求独立，响应示例为 `{"version":"v3","control":{"throttle":0.2}}`。要求 HTTP 200，不跟随重定向。sha256 固定本地实现与配置，服务端版本由对端声明，不能证明远端权重内容。timeout_ms 是同步网络超时，仿真交付和执行延迟沿用 Session。

POST /api/models/probe 传 model_id、sha256、world_id、world_version。POST /api/sessions 可在原参数上增加 model_id 和 model_sha256，建议配合固定世界查询参数及 view=cockpit。自检用固定静止前车、驾驶位、五个独立 3 s 运行。结果含输入开始变化、首个指令变化、执行时间、姿态变化及后续传感器反馈。shortcut_suspected 只表示这些干预下没有观察到指令变化，阈值未触发也会如此。sensor_response 不证明安全驾驶能力。复跑不稳定、运行中断或输入无法比较时返回 inconclusive。

## 合成配方

[synth-recipe.json](synth-recipe.json) 绑定一版 test-range，使用前先比对 GET /api/worlds 的版本。仅使用本机已安装的包。CLI 和队列均使用内置 PhysX、任务相机和可见几何扫描。

```sh
python -m tools.synthesize_batch --recipe examples/synth-recipe.json --out .artifacts/task-a1/sample
python -m tools.synthesize_batch --verify .artifacts/task-a1/sample
python -m tools.audit_physics_visual --out .artifacts/task-a1/audit.json
```

CLI 可重复指定 --library 指向各包的父目录，通过 --appearance 指定与 Studio 相同的观测库。输出目录须为空。--verify 仅读档，不启动相机或物理库。校验覆盖摘要、清单、10 ms 物理时钟、轨迹、投影、实例、光轴深度、来源比例和逐束几何关系。摘要用于检测不一致，无法认证同时重写文件和清单的作者。

POST /api/synthesize/jobs 直接发送配方。GET 同路径列出任务，GET /api/synthesize/jobs/{id} 查看 completed/total、首个保留帧的 preview 和通过校验后的 download。preview.jpeg_base64 为缩略图，框和内参沿用原图像素坐标。POST /api/synthesize/jobs/{id}/cancel 发送 {}。单进程串行，最多保留 8 个任务，满时优先移除最早的终态任务，退出时清空。下载为 ZIP。大配方用 CLI。

- split 只接受 train、val、blind，每个导出只归一个分割。跨配方数据重叠须由上游划分治理。
- scenario 支持 straight、collision、solo、cutin（可附 maneuver）、traffic（附 roadworld.traffic.v1 原始场景）。path 可选 heading 或 route，route 需要世界参考线。交通车使用内置模板和现有运动编排。offset_m 向左为正，yaw_deg 绕上轴为正，作用在自车初始位姿。traffic_speed_mps 调整 straight 或 cutin 前车，cutin_offset_m 调整切入车。
- dimensions 的列表做笛卡尔积，乘以 frames_per_variant 超过 max_samples 则拒绝。width 按标定宽高比缩放，fps 可选 1、2、4、5、10、20。exposure_ev 为输出 RGB 上的曝光增益，不改变场景光源。appearance 接受 null 或同一基础世界的外观子包引用对象，含 world_id、world_version。
- cameras 可选 front、left、right、rear、observer。前四个机位共用前相机光心与标定，绕光学上轴旋转。observer 是可见自车的刚性外置机位。相机以 0.1 s 为首帧，扫描为截至该时刻的 100 ms 窗口，20 fps 时相邻扫描重叠。轨迹 history 和 future 各保留同一变体内至多 10 个采样点，边界不外推。
- labels.json 的世界坐标为米制右手系，track_id 在变体内稳定，2 为自车。3D 框取实际碰撞盒，自车盒中心在底盘系上方 0.24 m。projected_xyxy 来自裁剪后的碰撞盒，visible_xyxy 来自可见实例像素，右下界不含，无可见像素为 null。轮胎、遮挡和车身造型会产生差异。instance.png 为 16 位实例 ID，0 为背景。depth.npy 为 float32 光轴 Z（米），缺测为 NaN。
- source.png 中 0 未知，1 直接表面支撑，2 跨视角投色，3 补全或估计，4 合成车。直接支撑表示渲染表面有几何支撑，不能当作实拍 RGB 证明。min_support 取各机位中最低的有效像素比例，仅计 1、2 且有正深度。low_support=mark 保留并标记，filter 仅保留过滤记录和独立物理轨迹。
- 外参审计默认以共享车体网格做 CPU 参考光栅化，--gpu 切换至 GPU 车体绘制。50 m 误差按垂直归一化投影差乘以 5000 cm，参考为独立 SciPy 四元数旋转。LiDAR 比较前向水平束 50 m 处高度。轮廓统计比较可见车身和完整投影盒，包含遮挡影响，边缘误差为双向最近像素距离的 P95。
