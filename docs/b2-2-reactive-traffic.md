# B2-2 反应式交通

`roadworld.reactive-traffic.v1` 使用 B2-1 的有向车道图和信号时钟。独立模拟器在 CPU 上运行，支持 0–64 个智能体，另可输入一辆外部自车。原 `roadworld.traffic.v1` 仍用原来的校验器、行为和 12 车上限。

## 最小示例

```python
from roadworld.lane_graph import Lane, LaneGraph
from roadworld.signals import SignalController, SignalGroup
from roadworld.traffic_reactive import AgentState, IDMParams, ReactiveTrafficSim

graph = LaneGraph([Lane("A", [[0, 0, 0], [300, 0, 0]], 3.5,
                        stop_line_s_m=60, signal_group_id="g")])
signals = SignalController([SignalGroup("g", [("red", 15), ("green", 20), ("yellow", 3)])])
sim = ReactiveTrafficSim(graph, [AgentState(1, "A", 0, 10, idm=IDMParams(v0_mps=12))],
                         signals=signals, respawn=True)
for i in range(1200):
    states = sim.step(0.05, time_s=i * 0.05)
print(sim.diagnostics)
```

- 已有世界或 Waymo 片段可用 `LaneGraph.from_reference_route(route, height_at=height_at)`。跨层路网应提供各层真实 XYZ。岔路按声明次序取第一个高差不超过 2 m 的后继。
- `time_s` 是步首绝对时间，默认 0。建议每步 10–50 ms。可传 `ego_state=AgentState(...)` 或含 `position` 和 `speed_mps` 的字典，也接受 Session 的 `vehicle`。外部自车只被观测。
- 返回以 ID 为键的不可变状态记录。坐标为道路表面，`s_m` 和 `speed_mps` 沿车道纵向计量。换道中保留起始车道及 `target_lane_id`。驶出无后继的车道即移除，`respawn=True` 时沿用原 ID 回到原车道入口，净距不足就排队。
- `to_document()` 保存初始配置，`ReactiveTrafficSim.from_document(doc)` 从零时刻重建。文档含 `schema`、`graph`、`agents`、可选 `signals`、`mobil`、`respawn` 和护栏参数。外部自车轨迹与时钟由调用者重放。

## 行为和约束

| kind | 期望速度 m/s | 长 × 宽 × 高 m | 横向加速度上限 m/s² |
|---|---:|---|---:|
| vehicle | 13.9 | 4.5 × 1.8 × 1.5 | 4.5 |
| cyclist | 5.0 | 1.8 × 0.7 × 1.6 | 2.5 |
| pedestrian | 1.4 | 0.6 × 0.6 × 1.7 | 2.0 |

**IDM** 取期望速度与车道限速的较小值，`v0_mps=0` 可固定停放。默认停车净距 2 m、时距 1.5 s、加速 2 m/s²、舒适制动 2.5 m/s²、指数 4、紧急制动 8 m/s²。用 `ahead_of` 计算弧长差，再扣掉两方半车长。红黄灯虚拟前车的净距为 `stop_line_s_m - s_m - length_m/2`。车头越线、绿灯、关灯均放行。黄灯剩余距离小于舒适制动距离时，保留通行决定至清场。

**冲突区** 按半径和半车长计算进入、离开时刻。车辆为已占用或预计 2 s 内进入的 VRU 让行。若车辆已进入，或 1.5 s 内到达且制动余量不足，未进入的 VRU 等待。外部自车在此窗口内按无法控制处理。带信号的人行横道缺省使用首个冲突区入口作为停车线。

**MOBIL** 对左右同类平行直道比较 `Δa_self + 0.3 × (Δa_new_follower + Δa_old_follower) > 0.2 m/s²`，新后车加速度须至少为 −4 m/s²。按稳定 ID 顺序预留空隙，换道完成后冷却 3 s。过短、弯曲或不平行的路段保持跟驰。传 `mobil=None` 关闭换道。

**护栏** 将纵向加速度限在 [−8, 2] m/s²，默认曲率上限 0.25 m⁻¹、偏航角速度上限 1 rad/s。换道使用按距离参数化的五次曲线，依据一、二阶导数峰值和纵向制动能力选取长度。停车时横移也停止。弯道按弦中点间的航向变化预限速。诊断记录发生限幅的智能体步数 `clamps_count`、离散峰值 `max_lat_accel_mps2`、闭合时的最小 `min_ttc_s`（无样本为 null）及出入场次数。初始重叠、制动距离不足和不连续几何仍可能造成碰撞或路径失真。

## 接入边界

`Session(engines, "solo", reactive_traffic=sim)` 从计划初态建立独立副本，用物理自车和 10 ms 时钟驱动，reset 恢复初态。使用整数 ID 1–65535，2 留给自车。不可同时传旧计划。PhysX 参与者固定，需关闭 respawn，首个离场触发 `reactive_exit` 并结束。VRU 沿用按尺寸缩放的车辆代理，未加入专用行人或自行车网格。

将来可将 SMART（约 85 MB）等模型的轨迹转换为车道、纵向加速度和横移提案，先做信号、让行与后车安全检查，再用 `validate_maneuver` 拒绝或用 `clamp_transition` 限幅，最后经相同积分和诊断路径执行。当前无模型依赖。例子中 `clamp_transition(5, 0.05, 1)` 将横移限制在约 1.95 mm，检查覆盖两采样点之间的峰值。
