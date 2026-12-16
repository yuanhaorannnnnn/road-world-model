import { surface, label, sec, speed, eventAt, reason, complete, colors } from "./future-display.js";
import { compareActions } from "./event-review.js";
import { outcomeLine } from "./traffic-events.mjs";
import { sheet, proof } from "./future-actions.js";
const { byId: $, text, json, url, params, icon } = RW;
const names = {
  cutin: "旁车切入",
  solo: "单车驾驶",
  straight: "直行跟车",
  branch: "转向驾驶",
  collision: "静止前车",
  editor: "前车制动",
  traffic: "多车编排",
};
let world,
  viewport,
  lab,
  picked,
  other,
  index = 0,
  limit = 0,
  token = 0,
  running = false,
  busy = false;
const nodes = (id) => lab.nodes.find((n) => n.id === id);
const ms = () => index * lab.physics_ms;
const endpoint = (suffix = "") => url("/api/futures" + suffix, world);
const inside = (suffix = "") => endpoint("/" + lab.id + suffix);
const stamp = (n) => label(n) + "　" + n.name;
const selected = (n) => (n === picked ? colors.picked : n === other ? colors.other : colors.old);
const eventMs = (n) => {
  const t = eventAt(n, "cutin_trigger");
  return Number.isFinite(t) ? Math.round(t * 1000) : null;
};
const format = (x) => (Number.isFinite(x) ? x.toFixed(2) + " m" : "—");
const sceneName = () => lab.scene.traffic?.name || names[lab.scene.scenario] || "驾驶";
const announce = (message = "") => {
  $("alert").hidden = !message;
  $("alert").querySelector("span").textContent = message;
};
function stop() {
  running = false;
  token++;
  $("play").innerHTML = icon("play");
  $("play").setAttribute("aria-label", "播放");
}
async function work(message, fn) {
  if (busy) return;
  busy = true;
  stop();
  announce();
  $("busy").textContent = message;
  $("busy").hidden = false;
  $("fork").disabled = true;
  try {
    await fn();
  } catch (e) {
    announce(e.message);
    if (!lab) {
      $("splash").querySelector("span").hidden = true;
      $("splash").querySelector("h1").textContent = "本次实验没有可用轨迹";
      $("splash").querySelector("p").textContent = e.message;
      $("edit").hidden = false;
    }
  } finally {
    busy = false;
    $("busy").hidden = true;
    if (picked) eligibility();
  }
}
function eligibility() {
  const start = picked.action.at_ms;
  const tick = lab.scene.period;
  const allocated = Math.ceil(ms() / tick) * tick;
  const msg =
    ms() < start
      ? "请切回此前的父分支"
      : allocated >= picked.end_ms
        ? "请选择仍有下一个控制周期的时刻"
        : lab.nodes.length >= 12
          ? "分支数量达到上限，请导出记录"
          : "";
  $("fork").disabled = busy || !!msg;
  $("fork").title = msg;
}
function tree() {
  const root = $("tree");
  root.replaceChildren();
  const choices = $("versus");
  choices.replaceChildren();
  for (const n of lab.nodes) {
    const b = text("button", "", "node");
    b.setAttribute("aria-pressed", String(n === picked));
    b.dataset.key = n.id;
    const tag = text("span", label(n), "tag");
    tag.style.background = selected(n);
    b.append(tag);
    b.style.setProperty("--indent", Math.min(3, n.depth) * 21 + "px");
    b.dataset.child = n.parent ? "yes" : "no";
    const info = text("div");
    const from = n.parent
      ? "从 " + label(nodes(n.parent)) + " · " + sec(n.action.at_ms)
      : lab.live
        ? "暂停点 · " + sec(n.action.at_ms)
        : "初始条件";
    info.append(text("b", n.name), text("small", from));
    const trigger = eventMs(n);
    const end = !complete(n)
      ? "中断 " + sec(n.end_ms)
      : trigger !== null
        ? sec(trigger) + " 切入"
        : lab.scene.scenario === "cutin"
          ? "未触发"
          : outcomeLine(n.actions) || sec(n.end_ms);
    const state = text("span", end, "branch-state" + (!complete(n) ? " warn" : ""));
    b.title = n.name + " · " + reason(n.stop);
    b.append(info, state);
    b.onclick = () => work("读取同刻数据", () => select(n.id, n.parent || lab.nodes[1]?.id, ms()));
    root.append(b);
    if (n !== picked || lab.nodes.length === 1) choices.add(new Option(stamp(n), n.id, false, n === other));
  }
  choices.disabled = lab.nodes.length === 1;
  const button = root.querySelector('[aria-pressed="true"]');
  if (button.offsetTop > root.clientHeight)
    root.scrollTop = button.offsetTop - root.offsetTop - root.clientHeight * 0.48;
}
function ruler() {
  const end = limit * lab.physics_ms;
  const percent = (t) => (100 * t) / end + "%";
  const timeline = $("lanes"),
    cues = $("cues");
  timeline.replaceChildren();
  cues.replaceChildren();
  const add = (when, caption, color) => {
    if (!Number.isFinite(when) || when > end) return;
    const b = text("button", caption + "　" + sec(when));
    const dot = text("i");
    dot.style.background = color;
    b.prepend(dot);
    b.onclick = () => {
      stop();
      seek(Math.round(when / lab.physics_ms));
    };
    cues.append(b);
  };
  const cut = picked.proof;
  if (cut) {
    add(cut.time_ms, "分叉", colors.old);
    if (cut.command_ms !== cut.time_ms) add(cut.command_ms, "控制边界", colors.picked);
    if (picked.action.policy !== "repeat") {
      add(cut.effective_ms, "指令生效", colors.picked);
      add(cut.first_motion_difference_ms, "首次运动差异", colors.picked);
      for (const a of lab.scene.traffic?.actors || [])
        add(cut.participants?.[a.id]?.first_pose_difference_ms, a.name + "轨迹变化", a.paint);
    }
  } else if (lab.live) add(lab.live.until_ms, "驾驶暂停点", colors.picked);
  for (const n of new Set([other, picked])) {
    const row = text("div", "", "lane"),
      color = selected(n);
    const time = n.action.at_ms;
    const before = text("i", "", "past"),
      after = text("i", "", "future"),
      stroke = text("i", "", "stroke");
    before.style.width = percent(time);
    after.style.left = percent(time);
    after.style.width = percent(n.end_ms - time);
    after.style.background = color;
    stroke.style.width = percent(n.end_ms);
    stroke.style.background = color;
    row.append(before, after, stroke);
    if (time) {
      const split = text("i", "", "hinge");
      split.style.left = percent(time);
      row.append(split);
    }
    for (const e of n.events.filter((e) =>
      [
        "cutin_trigger",
        "action_trigger",
        "action_complete",
        "chassis_collision",
        "lead_brake",
        "lead_outside_contact_domain",
        "traffic_outside_contact_domain",
        "traffic_outside_route",
        "traffic_route_ambiguous",
        "idm_leader",
        "idm_release",
        "kinematic_overlap",
        "outside_contact_domain",
      ].includes(e.type),
    )) {
      const t = Math.round(e.time_s * 1000);
      const dot = text("i", "", "mark");
      dot.style.left = percent(t);
      dot.style.background = colors.event;
      row.append(dot);
      add(
        t,
        label(n) +
          " " +
          ({
            cutin_trigger: "切入",
            traffic_outside_route: "超出参考轨迹",
            traffic_route_ambiguous: "沿路位置不唯一",
            idm_leader: "#" + e.actor_id + " 跟随 #" + e.leader_id,
            idm_release: "#" + e.actor_id + " 结束跟随",
            action_trigger: "#" + e.actor_id + " 事件 " + e.event + " 开始",
            action_complete: "#" + e.actor_id + " 事件 " + e.event + " 完成",
            chassis_collision: "接触",
            lead_brake: "前车制动",
            kinematic_overlap: "运动学重叠",
          }[e.type] || "中断"),
        color,
      );
    }
    timeline.append(row);
  }
  $("ticks").replaceChildren();
  const count = window.innerWidth < 600 ? 4 : 7;
  for (let i = 0; i <= count; i++) $("ticks").append(text("span", Number(((i * end) / 1000 / count).toFixed(2)) + "s"));
  $("scrub").max = limit;
  $("seconds").max = end / 1000;
  $("length").textContent = "/ " + sec(end);
  const top = document.createElement("tr");
  top.append(text("th", "当前状态"));
  for (const n of [other, picked]) {
    const cell = text("th", label(n) + (n === picked ? " · 选中" : " · 参照"));
    cell.style.color = selected(n);
    top.append(cell);
  }
  $("names").replaceChildren(top);
  $("basis").textContent =
    lab.scene.scenario === "solo"
      ? "单车场景，没有旁车纵距。"
      : (lab.scene.maneuver?.path === "route" ? "纵距沿参考线的弧长计算。" : "纵距投影到起点航向。") + "使用车辆中心。";
  if (lab.scene.traffic) $("basis").textContent = "交通车使用运动学模型。速度读数为规则或轨迹设定值。";
}
function updateValues(a, b) {
  const rows = $("values");
  rows.replaceChildren();
  for (const [caption, measure] of [
    ["自车速度", speed],
    ...(lab.scene.traffic
      ? lab.scene.traffic.actors.map((actor) => [actor.name, (f) => speed(f.actors[actor.id])])
      : [["中心纵距", (f) => format(f.gap)]]),
    ["油门 / 制动", (f) => Math.round(100 * f.throttle) + " / " + Math.round(100 * f.brake) + "%"],
    ["转向指令", (f) => RW.digits((f.steering_rad * 180) / Math.PI, 1) + "°"],
    ["车身接触", (f) => (f.contact ? "有" : "无")],
  ]) {
    const tr = document.createElement("tr");
    tr.append(text("td", caption), text("td", a ? measure(a) : "—"), text("td", b ? measure(b) : "—"));
    rows.append(tr);
  }
}
function finding(a, b) {
  const p = picked.proof;
  let heading, body, extra;
  if (!a || !b) {
    const absent = !a ? other : picked;
    heading = "缺少同刻样本";
    body = label(absent) + " 在 " + sec(absent.end_ms) + " 结束。" + reason(absent.stop) + "。";
    extra = "中断后的速度、位置和风险均无法由这次记录判断。";
  } else if (picked === other) {
    heading = lab.live ? "从这段驾驶继续" : "当前只有一条轨迹";
    body = lab.live
      ? "已核对原始驾驶轨迹和暂停点的物理状态，保留 " + lab.live.pending.length + " 条待执行指令。"
      : "拖动时间轴，选择改变驾驶动作的时刻。";
    extra = "新分支会使用独立仿真，不会改变之前的驾驶记录。";
  } else {
    const dx = b.ego[0] - a.ego[0],
      dy = b.ego[1] - a.ego[1];
    const delta = 3.6 * (b.speed - a.speed);
    heading = "自车位置相距 " + format(Math.hypot(dx, dy));
    body =
      Math.abs(delta) < 0.005
        ? "两侧速度相同。"
        : label(picked) +
          " 比 " +
          label(other) +
          (delta < 0 ? " 慢 " : " 快 ") +
          Math.abs(delta).toFixed(2) +
          " km/h。";
    if (lab.scene.scenario === "cutin") {
      for (const n of [other, picked]) {
        const t = eventMs(n);
        body += " " + label(n) + (t !== null && t <= ms() ? " 已在 " + sec(t) + " 触发切入。" : " 此刻尚未触发。");
      }
    }
    if (p && picked.parent === other.id) {
      if (p.participants) {
        const changed = lab.scene.traffic.actors.filter((a) =>
          Number.isFinite(p.participants[a.id]?.first_pose_difference_ms),
        );
        body +=
          " " +
          (changed.length
            ? changed
                .map((a) => a.name + "在 " + sec(p.participants[a.id].first_pose_difference_ms) + " 首次偏离")
                .join("，") + "。"
            : "共同时段内交通车轨迹一致。");
      }
      extra = p.same_run
        ? "整段物理记录、指令与事件一致。"
        : "已核对分叉前 " +
          p.sample_count.toLocaleString() +
          " 个采样。" +
          (p.inherited.length ? "继承 " + p.inherited.length + " 条未执行指令。" : "");
    } else extra = "当前对照不一定是直接父子，差异可能来自多次决策。";
  }
  $("finding-title").textContent = heading;
  $("observation").textContent = body;
  $("qualifier").textContent = extra;
}
function seek(i) {
  if (!picked?.samples || !other?.samples) return;
  index = Math.max(0, Math.min(limit, Math.round(i)));
  $("scrub").value = index;
  if (document.activeElement !== $("seconds")) $("seconds").value = (ms() / 1000).toFixed(2);
  $("playhead").style.left = (limit ? (100 * index) / limit : 0) + "%";
  $("clock").textContent = (ms() / 1000).toFixed(2);
  $("sweep").hidden = !world?.sweeps || ms() > picked.end_ms;
  $("sweep").href = url("/sweep.html", world, { lab: lab.id, node: picked.id, ms: ms() });
  $("now").textContent = sec(ms());
  $("stage-flag").textContent =
    ms() < picked.action.at_ms
      ? "分叉前"
      : picked.proof
        ? ms() === picked.action.at_ms
          ? "分叉点"
          : stamp(picked)
        : stamp(picked);
  $("previous").disabled = !index;
  $("next").disabled = index === limit;
  const a = other.samples[index],
    b = picked.samples[index];
  updateValues(a, b);
  finding(a, b);
  eligibility();
  viewport.seek(index);
}
function play() {
  if (running) {
    stop();
    return;
  }
  if (index === limit) seek(0);
  const at = index,
    now = performance.now(),
    id = ++token;
  running = true;
  $("play").innerHTML = icon("pause");
  $("play").setAttribute("aria-label", "暂停");
  const frame = () => {
    if (id !== token) return;
    const i = at + Math.floor(((performance.now() - now) * Number($("rate").value)) / lab.physics_ms);
    if (i !== index) seek(i);
    if (index < limit) requestAnimationFrame(frame);
    else stop();
  };
  requestAnimationFrame(frame);
}

async function select(nodeId, versus, at) {
  stop();
  picked = nodes(nodeId) || lab.nodes.at(-1);
  other = nodes(versus) || nodes(picked.parent) || lab.nodes[0];
  if (other === picked && lab.nodes.length > 1) other = lab.nodes.find((n) => n !== picked);
  limit = Math.max(picked.end_ms, other.end_ms) / lab.physics_ms;
  const target = Math.max(0, Math.min(limit, Math.round(at / lab.physics_ms)));
  $("splash").hidden = true;
  document.querySelector("main").hidden = false;
  $("export").disabled = false;
  $("title").textContent = lab.live ? "驾驶暂停点" : sceneName();
  $("summary").textContent =
    lab.nodes.length + " 条轨迹 · " + lab.physics_ms + " ms 物理采样 · " + lab.scene.period + " ms 控制周期";
  tree();
  ruler();
  await viewport.show(lab, picked, other, target);
  compareActions($("event-comparison"),lab.scene.traffic,picked===other?[picked]:[other,picked],t=>{
    stop();
    seek(Math.round(t*1000/lab.physics_ms));
  });
  seek(target);
  const page = url("/futures.html", world, { lab: lab.id, node: picked.id, ref: other.id });
  history.replaceState(null, "", page);
}
async function openLab(data, nodeId, reference, at) {
  lab = data;
  for (const [i, node] of lab.nodes.entries()) {
    node.index = i;
    node.depth = node.parent ? nodes(node.parent).depth + 1 : 0;
  }
  await select(nodeId, reference, at ?? lab.nodes.at(-1).action.at_ms);
}
const create = sheet((payload) =>
  work("重放输入并核对分叉前的状态", async () => {
    const result = await json(inside("/branch"), payload);
    const n = result.nodes.at(-1);
    await openLab(result, n.id, n.parent, Math.min(n.end_ms, n.action.at_ms + 2000));
    if (payload.action.policy === "repeat" && !n.proof.same_run) announce("本次复跑结果有差异，请查看指令和状态摘要。");
  }),
);
function branch() {
  if (busy || $("fork").disabled) return;
  stop();
  create(lab, picked, ms());
}
async function evidence() {
  const which = picked;
  const records = await json(inside("/" + which.id + "/evidence"));
  proof(lab, which, records);
}
$("fork").onclick = branch;
$("rate").onchange = () => {
  if (running) {
    stop();
    play();
  }
};
$("previous").onclick = () => {
  stop();
  seek(index - 1);
};
$("next").onclick = () => {
  stop();
  seek(index + 1);
};
$("play").onclick = play;
$("scrub").oninput = (e) => {
  stop();
  seek(Number(e.target.value));
};
$("seconds").onfocus = stop;
$("seconds").onchange = (e) => {
  if (e.target.value) seek((Number(e.target.value) * 1000) / lab.physics_ms);
  e.target.value = (ms() / 1000).toFixed(2);
};
$("seconds").onkeydown = (e) => {
  if (e.key === "Enter") e.target.blur();
};
$("versus").onchange = (e) => work("读取参照", () => select(picked.id, e.target.value, ms()));
$("audit").onclick = $("info").onclick = () => work("核对本次记录", evidence);
$("export").onclick = () => {
  stop();
  $("plan").href = inside("/plan");
  $("archive").href = inside("/archive");
  $("files").showModal();
};
$("open").onclick = () => {
  stop();
  $("input").click();
};
$("input").onchange = (e) => {
  const file = e.target.files?.[0];
  e.target.value = "";
  if (!file) return;
  work("复跑所有分支并逐条核对", async () => {
    if (file.size > 4 * 1024 * 1024) throw new Error("清单超过 4 MiB。完整 ZIP 中请取出 plan.json。");
    let plan;
    try {
      plan = JSON.parse(await file.text());
    } catch {
      throw new Error("请选择分支复跑 JSON。");
    }
    if (plan.world !== world.id || plan.version !== world.version) throw new Error("清单的世界或版本与当前页面不同。");
    // Preserve the original numeric representation through the checksum boundary.
    const reply = await fetch(endpoint("/restore"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: file,
    });
    const data = await reply.json();
    if (!reply.ok) throw new Error(data.error || "清单复跑未完成。");
    await openLab(data);
    $("summary").textContent = "复跑一致 · " + $("summary").textContent;
  });
};
$("history").onclick = () =>
  work("读取实验记录", async () => {
    const history = await json(endpoint());
    $("records").replaceChildren();
    if (!history.length) $("records").append(text("p", "这个世界还没有分支实验。"));
    for (const h of history) {
      const b = text("button", h.name);
      b.append(text("small", (names[h.scenario] || "驾驶") + " · " + h.nodes + " 条轨迹 · " + h.id.slice(0, 8)));
      b.onclick = () => {
        $("past").close();
        work("读取实验", async () => openLab(await json(endpoint("/" + h.id))));
      };
      $("records").append(b);
    }
    $("past").showModal();
  });
$("alert").querySelector("button").onclick = () => announce();
for (const b of document.querySelectorAll("dialog .close")) b.onclick = () => b.closest("dialog").close();
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
window.addEventListener("keydown", (e) => {
  if (
    !picked ||
    busy ||
    document.querySelector("dialog[open]") ||
    ["INPUT", "SELECT", "TEXTAREA", "BUTTON", "A"].includes(e.target.tagName)
  )
    return;
  if (e.key === " ") {
    e.preventDefault();
    play();
  }
  if (e.key === "ArrowLeft") $("previous").click();
  if (e.key === "ArrowRight") $("next").click();
  if (e.key.toLowerCase() === "b") branch();
});
async function start() {
  world = await RW.selected();
  $("world").textContent = RW.friendly(world);
  $("world").title = $("world").textContent;
  $("edit").href = url("/scenario-editor/", world);
  viewport = surface(world, announce);
  if (!world.futures) throw new Error("当前服务未加载分支功能。请打开新版 Studio。");
  const live = new URLSearchParams(location.hash.slice(1)).get("live");
  const existing = params.get("lab");
  const run = params.get("run");
  let data;
  if (live) {
    const [session, run_id, tick] = live.split(",");
    data = await json(endpoint("/live"), { session, run_id, tick: Number(tick) });
    await openLab(data, "base", "base", data.live.until_ms);
    return;
  }
  if (existing) {
    if (!/^[a-f0-9]{32}$/.test(existing)) throw new Error("无效的实验标识。");
    const at = Number(params.get("ms"));
    await openLab(
      await json(endpoint("/" + existing)),
      params.get("node"),
      params.get("ref"),
      params.has("ms") && Number.isFinite(at) ? at : undefined,
    );
    return;
  }
  if (run) data = await json(endpoint("/replay"), { run });
  else {
    const maneuver = await json(url("/api/comparisons", world));
    data = await json(endpoint(), { name: "正常接近", scene: { scenario: "cutin", maneuver } });
  }
  const origin = data.nodes[0],
    t = eventMs(origin),
    early = Math.round(data.scene.maneuver.early_brake_s * 1000);
  if (early < origin.end_ms - data.scene.period) {
    data = await json(endpoint("/" + data.id + "/branch"), {
      parent: "base",
      action: { policy: "brake", at_ms: early },
      name: "提前制动",
    });
  }
  let at = params.has("ms") ? Number(params.get("ms")) : Math.min(origin.end_ms, t === null ? early + 1000 : t + 750);
  if (!Number.isFinite(at)) at = early;
  const active = run && params.get("case") === "approach" ? "base" : data.nodes.at(-1).id;
  await openLab(data, active, null, at);
}
work("核对物理记录", start);
