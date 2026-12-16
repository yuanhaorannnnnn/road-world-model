import { label, sec, reason } from "./future-display.js";
const { byId: $, text } = RW;
const policies = {
  brake: ["制动", "保持行驶方向的反馈控制，用给定强度制动。"],
  accelerate: ["加速", "保持行驶方向的反馈控制，直接指定油门。"],
  coast: ["滑行", "松开油门和制动，保留方向反馈。"],
  left: ["左转", "短时施加正转角，随后回到速度和方向反馈。"],
  right: ["右转", "短时施加负转角，随后回到速度和方向反馈。"],
  follow: ["状态跟随", "按当前速度与方向修正控制，切入场景还会跟踪旁车触发状态。"],
  scan: ["扫描反馈", "只读已到送达时间的几何扫描。前方近距离回波触发制动，未收到时按示例规则给油。"],
  withheld: ["屏蔽扫描", "保留同一套扫描与决策时钟，传给扫描控制器的输入始终为空。用于检查有无观测对驾驶的影响。"],
  hold: ["保持输入", "不新增驾驶指令。排队指令和原先的预设继续执行，不恢复外部控制器的内部状态。"],
  repeat: ["原样复跑", "从原始起点重新运行这条轨迹，核对物理状态、输入和事件。"],
};
export const policyName = (k) => policies[k]?.[0] || k;
export function sheet(issue) {
  let doc, driver, source, when;
  const form = $("create");
  const input = (n) => form.elements.namedItem(n);
  for (const [key, [name]] of Object.entries(policies)) {
    const b = text("button", name);
    b.type = "button";
    b.dataset.policy = key;
    b.onclick = () => select(key);
    $("actions").append(b);
  }
  function select(key) {
    driver = key;
    for (const b of $("actions").children) b.setAttribute("aria-pressed", String(key === b.dataset.policy));
    const turn = key === "left" || key === "right";
    $("meaning").textContent = policies[key][1];
    $("amount").hidden = !["brake", "accelerate", "left", "right"].includes(key);
    input("level").max = turn ? 0.36 : 1;
    input("level").value = turn ? 0.07 : key === "accelerate" ? 0.65 : 0.72;
    $("unit").textContent = turn ? "转角幅值 · rad" : key === "brake" ? "制动强度 · 0–1" : "油门开度 · 0–1";
    $("hold").hidden = ["repeat", "scan", "withheld", "follow"].includes(key);
    input("seconds").value = turn ? 1 : 0;
    input("seconds").step = doc.scene.period / 1000;
    input("seconds").max = doc.scene.duration_ms / 1000;
    input("title").value = policies[key][0] + " · " + sec(when);
    const command = Math.ceil(when / doc.scene.period) * doc.scene.period;
    $("timing").textContent =
      key === "repeat"
        ? "复跑包含原有分叉历史。记录有差异时会分别保留。"
        : key === "hold"
          ? "不重发已排队指令。持续时间为 0 表示维持到结束。"
          : "发令 " +
            sec(command) +
            "　→　预计生效 " +
            sec(command + doc.actuator_ms) +
            ($("hold").hidden ? "" : "。持续时间为 0 表示维持到结束。");
  }
  form.onsubmit = (e) => {
    e.preventDefault();
    const action = { policy: driver, at_ms: when };
    if (!$("amount").hidden) action.level = Number(input("level").value);
    if (!$("hold").hidden) action.hold_ms = Math.round(Number(input("seconds").value) * 1000);
    $("fork-sheet").close();
    issue({ parent: source.id, action, name: input("title").value.trim() });
  };
  return (data, node, ms) => {
    doc = data;
    when = ms;
    source = node;
    $("fork-ms").textContent = sec(ms);
    $("from").textContent = "沿用 " + label(node) + " · " + node.name + " 在此刻之前的记录。";
    select(node.action.policy === "brake" ? "follow" : "brake");
    $("fork-sheet").showModal();
  };
}
export function proof(lab, node, more) {
  const p = node.proof;
  $("method").textContent =
    (lab.restored ? "已从清单复跑并核对各分支。" : "") +
    "每条轨迹从同一世界的初始状态重新积分。分支核对物理前缀与下一次发令前的队列。相机画面按采样位姿重绘。";
  $("details").replaceChildren();
  $("extra").replaceChildren();
  const field = (k, v) => $("details").append(text("dt", k), text("dd", String(v)));
  field("世界版本", lab.version);
  field("物理 / 控制 / 执行延迟", lab.physics_ms + " / " + lab.scene.period + " / " + lab.actuator_ms + " ms");
  field("本次分支", label(node) + " · " + node.name);
  field("运行结果", reason(node.stop) + " · " + sec(node.end_ms));
  if (p) {
    field("共享过去", p.sample_count.toLocaleString() + " 个物理采样");
    field("分叉时刻", sec(p.time_ms));
    field("继承的待执行指令", p.inherited.length + " 条");
    field("下个控制边界", sec(p.command_ms));
    field("首个新增指令生效", sec(p.effective_ms));
    field("首次运动差异", sec(p.first_motion_difference_ms));
    field("共同历史摘要", p.prefix_sha256);
    field("控制边界摘要", p.command_state_sha256);
  }
  if (lab.live) {
    field("驾驶暂停点", sec(lab.live.until_ms));
    field("源记录重放", node.live?.history_sha256 === lab.live.physics_sha256 ? "轨迹和状态一致" : "未核对");
    field("记录中省略的观测", lab.live.skipped + " 帧");
    field(
      "观测记录",
      lab.live.sensors.filter((s) => s.status === "delivered").length +
        " 已送达 · " +
        lab.live.sensors.filter((s) => s.status === "pending").length +
        " 待送达",
    );
    $("extra").append(text("p", "只记录暂停点保留的传感器摘要。重绘与扫描重算单列，不恢复用户控制器的私有状态。"));
  }
  field("轨迹 SHA-256", node.trajectory_sha256);
  field("指令 SHA-256", node.actuation_sha256);
  function show(name, value) {
    const details = document.createElement("details");
    details.append(text("summary", name), text("pre", JSON.stringify(value, null, 2)));
    $("extra").append(details);
  }
  show("场景和操作", { scene: lab.scene, action: node.action, queue: p?.inherited });
  if (lab.live) show("驾驶暂停时的观测摘要", lab.live.sensors);
  if (node.actions?.length) show("事件条件复核", node.actions);
  show("事件记录", node.events);
  if (more.scans.length) show("扫描与送达记录", more.scans);
  show("发令与施加时刻", more.actuation);
  $("proof").showModal();
}
