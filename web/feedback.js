// A delivered range controls the example. Actor identity and terrain height
// are diagnostics from the simulator, never inputs to its decision rule.
RW.scanDetails = function (report, { summary, geometry, list, compare }) {
  const { byId: $, text, icon } = RW;
  const { inputs, evidence } = report;
  const { cases, checks, first_physics_difference_s: split } = evidence;
  const first = cases.delivered.first_brake;
  const o = first?.observation;
  const ray = o?.beam;
  const yes = (value) => (value == null ? "证据不足" : value ? "一致" : "有差异");
  const time = (value) => (value == null ? "未发生" : value.toFixed(3) + " s");
  const lead = checks.triggered_by_front_actor;
  const outcome = !first
    ? "未发出制动"
    : !lead
      ? "命中静态背景"
      : !checks.solo_no_brake
        ? "无前车仍制动"
        : "命中仿真前车";
  list(summary, [
    ["仿真", report.simulator],
    ["场景", "静止前车 · " + inputs.duration_s + " s"],
    ["初始中心纵距", inputs.distance_m.toFixed(2) + " m"],
    ["几何扫描", inputs.beams + " 束 / 圈 · 未标定"],
    ["相机", inputs.camera.provider + " · " + inputs.camera.width + " × " + inputs.camera.height],
    ["控制器", report.policy],
    ["前向触发距离", inputs.limit_m + " m"],
    ["控制周期", report.control_step_s * 1000 + " ms"],
    ["执行延迟", report.actuator_delay_s * 1000 + " ms"],
    ["物理采样", (1 / report.dt).toFixed(0) + " Hz"],
  ]);
  summary.append(
    text(
      "p",
      "两组都计算相机与扫描。控制器随新相机帧运行，决策仅读取扫描几何。屏蔽组在输入端移除扫描，保留相机和物理推进。另用独立会话重复原组，并移除仿真前车检查误触发。",
    ),
  );
  document.querySelector('[data-tab="geometry"]').textContent = "制动依据";
  for (const b of document.querySelectorAll('[data-do="validation"]')) {
    b.hidden = false;
    b.innerHTML = icon("measure") + "制动依据";
    if (b.classList.contains("verify")) {
      b.append(text("span", outcome));
      b.classList.toggle("caution", !evidence.all_observed);
    }
  }
  geometry.append(text("h3", outcome));
  const say = checks.solo_no_brake
    ? "移除仿真前车后，示例控制器未制动。"
    : "移除仿真前车后仍制动，不能把制动归因于前车。";
  geometry.append(text("p", say + "回波类别由仿真器事后提供，控制器本身不识别物体。"));
  if (ray) {
    const height = ray.height_above_surface_m;
    list(geometry, [
      ["触发回波", "第 " + o.lidar_sequence + " 次扫描 · 束索引 " + ray.index],
      ["命中点 XYZ（m）", ray.point.map((x) => x.toFixed(3)).join(", ")],
      ["命中点相对网格高差", height == null ? "无网格支持" : (1000 * height).toFixed(1) + " mm"],
      ["前向距离", o.nearest_forward_m.toFixed(3) + " m"],
      ["光束采样", time(ray.beam_time_s)],
      ["扫描送达", time(o.lidar_delivery_s)],
      ["发出制动", time(o.time_s)],
      ["制动生效", time(first.effective_s)],
      ["首个不同位姿", time(split)],
    ]);
    const button = text("button", "查看触发回波", "btn primary");
    button.id = "show-beam";
    button.insertAdjacentHTML("afterbegin", icon("eye"));
    button.onclick = () => {
      $("details").close();
      compare(o.time_s);
    };
    geometry.append(button);
  }
  const contacts = (c) =>
    !c.chassis_contacts_s.length ? inputs.duration_s + " s 内无接触" : time(c.chassis_contacts_s[0]) + " 接触";
  geometry.append(text("h3", "干预与额外检查"));
  list(geometry, [
    ["正常接收", contacts(cases.delivered)],
    ["屏蔽扫描", contacts(cases.withheld)],
    ["无前车制动指令", time(cases.solo.first_brake?.observation.time_s)],
    ["制动前观测摘要", yes(checks.identical_inputs_up_to_intervention)],
    ["独立会话重复", yes(checks.repeated)],
  ]);
  geometry.append(
    text(
      "p",
      "观测摘要比较送达后、屏蔽前的图像和扫描输入。光束在扫描周期内逐束采样，回放车辆显示选定时刻的位姿。只验证示例控制链。",
    ),
  );
};
