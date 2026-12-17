import { mountWorld } from "/preview/viewer.bundle.js";
import {
  actors,
  EGO,
  pick,
  preview,
  move,
  behavior,
  routed,
  following,
  routeMode,
  suggest,
  mark,
  sketch,
  guides,
  neighbours,
  packet,
  unpack,
  Revisions,
} from "./traffic-model.mjs";
import { timeline, describe, seconds, camera } from "./traffic-time.js";
import { routeEditor, routePanel } from "./route-editor.js";
import { eventEditor } from "./event-editor.js";
import { removeActor } from "./traffic-events.mjs";
import { renderActions } from "./event-review.js";
import { objects } from "./traffic-objects.js";
import { environmentToggle } from "./scene-context.js";
import { writer, comparisons, executeVariants } from "./traffic-story.js";
const { byId: $, text, url, json, scope, save } = RW;
const query = (selector) => document.querySelector(selector);
const hide = (name, value) => ($(name).hidden = !!value);
const set = (key, v) => ($(key).textContent = v);
const show = (key, v) => {
  const input = $(key);
  if (document.activeElement !== input || (input.type === "number" && input.value === "")) input.value = v;
};
const numeric = (key, v, d = 3) => show(key, Number.isFinite(v) ? Number(v.toFixed(d)) : "");
const degree = 180 / Math.PI;
const metre = (n) => (Number.isFinite(n) ? n.toFixed(2) + " m" : "—");
let world,
  viewer,
  defaults,
  clock,
  cam,
  revisions,
  selected = 1,
  t = 0,
  view = "scene",
  busy = false,
  startSpeeds = {},
  reviews = new Map(),
  library = null,
  sample = null,
  drawing = null,
  run = null,
  valid = false,
  revision = 0,
  timer,
  validation;
const key = () => scope(world) + ".traffic";
const localKey = () => key() + ".draft";
const doc = () => revisions.doc;
const actor = () => pick(doc(), selected);
const api = (path) => url("/api/traffic" + path, world);
const at = (id) => (id === EGO ? sample?.ego : sample?.actors?.[id]?.pose);
const road = (x, y) => viewer.getGround(x, y);
const canMove = (id) => {
  const a = pick(doc(), id);
  return !!a && !routed(a) && !run && !busy && !clock.running && (t === 0 || a.behavior === "keys");
};
function message(msg = "") {
  $("message").querySelector("span").textContent = msg;
  hide("message", !msg);
}
$("message").querySelector("button").onclick = () => message();
function status(title, details, bad = false) {
  set("validity", title);
  set("scope", details);
  $("validity").classList.toggle("bad", bad);
}
function toolbar() {
  for (const id of ["run", "drive"]) $(id).disabled = busy || !valid;
  $("benchmark").disabled = busy || !valid;
  hide("run", run);
  hide("fork", !run);
  hide("camera", !run);
  if (run) hide("key", true);
  hide("default", run);
  hide("compose-actions", run);
  const template = !run && library && structuredClone(doc());
  const unmatched = !run && library ? library.match(template) : 0;
  hide("match-objects", !unmatched);
  if (unmatched)
    $("match-objects").onclick = () => {
      change(template);
      message("已匹配 " + unmatched + " 辆车。预演时切到跟拍查看相机外观。");
    };
  hide("tracked", run || !defaults.recorded?.traffic?.actors?.length || defaults.recorded?.sha256 === undefined);
  hide("add", run);
  hide("summary", !run);
  hide("scene-fields", run);
  hide("fields", run);
  hide("readings", !run);
  $("add").disabled = doc().actors.length >= defaults.limit;
  $("undo").disabled = busy || !!run || !revisions.before.length;
  $("redo").disabled = busy || !!run || !revisions.after.length;
  $("main").inert = busy;
  document.body.classList.toggle("busy", busy);
  set("mode-label", run ? "物理回放 · 10 ms" : "草图 · 未运行");
}
function storeWorking() {
  try {
    sessionStorage.setItem(key(), JSON.stringify(doc()));
  } catch (e) {
    message("浏览器未能保留场景，请导出文件。");
  }
}
async function check() {
  clearTimeout(timer);
  validation?.abort();
  validation = new AbortController();
  const n = ++revision;
  try {
    const d = await json(api("/validate"), doc(), validation.signal);
    if (n !== revision || run) return false;
    valid = true;
    startSpeeds = d.initial_mps;
    initialSpeed(actor());
    storeWorking();
    status("起点已核对", "车辆中心均有路面支撑，起点碰撞盒未重叠。运行预演可检查后续轨迹。");
    return d;
  } catch (e) {
    if (e.name !== "AbortError" && n === revision && !run) {
      valid = false;
      status("暂时无法运行", e.message, true);
      set("state", e.message);
      $("state").dataset.bad = "true";
    }
    return false;
  } finally {
    if (n === revision) toolbar();
  }
}
function recheck() {
  revision++;
  startSpeeds = {};
  validation?.abort();
  clearTimeout(timer);
  valid = false;
  status("正在核对起点", "检查车辆中心和碰撞盒");
  timer = setTimeout(check, 190);
  toolbar();
}
async function lock(action) {
  if (busy) return;
  busy = true;
  clock.stop();
  message();
  toolbar();
  try {
    await action();
  } catch (e) {
    message(e.message);
    if (!run) recheck();
  } finally {
    busy = false;
    toolbar();
    viewer.selectActor(selected);
  }
}
function initialSpeed(a) {
  const v = startSpeeds[a.id];
  $("initial").placeholder = Number.isFinite(v) ? "自动 " + v.toFixed(2) : a.behavior === "idm" ? "按期望速度" : "按间距";
}
function panel() {
  library?.render();
  const a = actor(),
    ego = a.id === EGO;
  set("title", a.name);
  $("swatch").style.background = a.paint;
  hide("remove", run || ego);
  hide("source", !a.source);
  if (a.source)
    set(
      "source",
      "轨迹 " +
        a.source.track +
        " · " +
        (a.source.edited ? "已编辑" : "导入标注") +
        " · 来源摘要 " +
        a.source.sha256.slice(0, 12) +
        "…",
    );
  const entry = doc().actors.find((x) => x.source && reviews.has(x.source.sha256));
  const review = entry && reviews.get(entry.source.sha256);
  hide("provenance", !review);
  if (review) {
    const sum = review.decisions.selected || 0;
    set("trace-note", "源文件共 " + review.count + " 条标注，" + sum + " 条覆盖所选时段与路面。移除车辆只影响动态层。");
    $("download-review").onclick = () =>
      save(new Blob([JSON.stringify(review, null, 2)], { type: "application/json" }), "traffic-review.json");
    const source = a.source && reviews.get(a.source.sha256)?.tracks?.find((x) => x.track === a.source.track);
    if (source && Number.isFinite(source.median_bottom_minus_road_m)) {
      $("source").textContent +=
        "。原标注框底与路面高差中位数 " + source.median_bottom_minus_road_m.toFixed(3) + " m。";
    }
  }
  if (run) {
    events();
    return;
  }
  hide("spec", ego);
  hide("dimensions", ego);
  hide("align", ego || a.behavior === "merge" || routed(a));
  if (ego) return;
  show("actor-name", a.name);
  show("model", a.model);
  show("paint", a.paint);
  show("behavior", a.behavior);
  routePanel(a, defaults.route_available);
  for (const option of $("behavior").options) option.disabled = routed(a) && !routeMode(option.value);
  numeric("speed", a.speed_mps);
  numeric("headway", a.headway_s);
  numeric("gap", a.gap_m);
  const follow = following(a);
  hide("initial-line", !follow);
  $("speed-fields").classList.toggle("pair-grid", follow);
  numeric("initial", a.initial_mps);
  initialSpeed(a);
  hide("following", !follow);
  hide("merging", a.behavior !== "merge");
  numeric("trigger-distance", a.trigger_m);
  numeric("change-duration", a.change_s);
  const sequence = a.behavior === "sequence";
  set("event-caption", sequence ? a.events.length + " 个事件" : "条件与动作");
  hide("dynamics", !["cruise", "yield", "idm", "merge", "sequence"].includes(a.behavior));
  set("speed-label", a.behavior === "idm" ? "期望速度" : follow ? "巡航上限" : sequence ? "起步速度" : "速度");
  set(
    "rule",
    {
      parked: "固定在起点。其他车辆仍能看到它并与它接触。",
      cruise: "车速保持不变，不随自车制动而改变。",
      idm: "按前车净距、相对速度和期望时距调速。起步速度留空时使用期望速度。",
      yield: "按上一步的前车间距调速，沿起始方向直行。起步速度留空时按初始间距计算。",
      merge: "从自车侧前方平行出发。中心纵距小于设定值后切向自车起始行驶线。预演可见实际轨迹。",
      sequence: "按顺序判断触发条件。预演后可查看每个事件的依据。",
      keys: "按关键帧插值，不响应其他车辆。选取时间后拖动车身即可落点。",
    }[a.behavior],
  );
  for (const [i, name] of ["length", "width", "height"].entries()) numeric(name, a.size_m[i]);
  set("box-label", a.size_m.map((x) => Number(x.toFixed(2))).join(" × ") + " m");
}
function poseFields(a) {
  const keys = a.behavior === "keys",
    i = neighbours(a, t);
  const p = preview(a, t);
  const lock = !canMove(a.id);
  set("pose-name", keys ? "轨迹 · " + seconds(t) : "起点与朝向");
  for (const [name, n] of [
    ["x", p?.x_m],
    ["y", p?.y_m],
    ["yaw", p?.yaw_rad * degree],
  ]) {
    numeric(name, n);
    $(name).disabled = lock || (a.behavior === "merge" && name === "yaw");
  }
  $("align").disabled = lock;
  hide("key", !keys || run);
  $("key").disabled = lock || i.index >= 0;
  $("key").title = i.index < 0 ? "在当前时刻插入关键帧" : "该时刻已有关键帧";
  hide("key-actions", !keys);
  $("prev-key").disabled = !i.previous;
  $("next-key").disabled = !i.next || i.next.time_s > doc().duration_s;
  $("drop-key").disabled = i.index <= 0 || i.index === a.keys?.length - 1;
  set(
    "pose-tip",
    keys
      ? i.index >= 0
        ? "第 " + (i.index + 1) + " / " + a.keys.length + " 个关键帧。"
        : p
          ? "当前为插值姿态。修改位置将生成关键帧。"
          : "当前时刻没有轨迹。请补充终点或缩短时长。"
      : routed(a)
        ? "方向取自参考轨迹，起点坐标保持不变。"
        : lock
        ? "返回起点即可编辑。"
        : "世界坐标以米为单位，航向从 +X 轴逆时针计算。",
  );
}
function events() {
  const box = $("events");
  box.replaceChildren();
  renderActions($("event-review"), doc(), run.node, (seconds) => {
    clock.stop();
    clock.goto(seconds);
  }, selected);
  const list = run.node.events.filter(
    (e) =>
      (e.actor_id === selected && !["action_trigger", "action_complete"].includes(e.type)) ||
      e.actors?.includes(selected) ||
      e.leader_id === selected ||
      (selected === EGO && ["chassis_collision", "outside_contact_domain"].includes(e.type)),
  );
  list.forEach((e) => {
    const b = text("button", describe(e, doc()));
    b.append(text("small", seconds(e.time_s)));
    b.onclick = () => clock.goto(e.time_s);
    box.append(b);
  });
  if (!list.length && !$("event-review").childElementCount) box.append(text("p", "此车没有单独记录的事件。", "note"));
}
function readings(a) {
  const pos = at(a.id),
    extra = sample.actors[a.id],
    metric = run.node.participants?.[a.id];
  const dl = $("readings").querySelector("dl");
  dl.replaceChildren();
  const item = (k, v) => dl.append(text("dt", k), text("dd", v));
  item(
    "坐标 X / Y",
    pos
      .slice(0, 2)
      .map((x) => x.toFixed(2))
      .join(" / ") + " m",
  );
  item(a.id === EGO ? "纵向速度" : "运动速度", ((extra?.speed ?? sample.speed) * 3.6).toFixed(1) + " km/h");
  if (!extra) {
    item("油门 / 制动", Math.round(sample.throttle * 100) + " / " + Math.round(sample.brake * 100) + "%");
    item("车身接触", sample.contact ? "有" : "无");
  } else {
    item("距自车中心", metre(Math.hypot(pos[0] - sample.ego[0], pos[1] - sample.ego[1])));
    if (routed(a)) item("行驶路径", "沿参考轨迹");
    if (following(a)) {
      item(a.behavior === "idm" ? "上一步领车" : "上一步让速对象", extra.leader ? pick(doc(), extra.leader)?.name : "无");
      item(routed(a) ? "上一步沿路净距" : "上一步前向间距", metre(extra.gap));
    }
    item("全程最近中心距", metre(metric.min_centre_m) + " · " + seconds(metric.nearest_ms / 1000));
  }
}
function render(atTime) {
  t = atTime;
  const a = actor();
  let tip,
    bad = false;
  if (run) {
    const i = Math.min(run.frames.length - 1, Math.round(t * 100));
    sample = run.frames[i];
    viewer.seek(i);
    readings(a);
    if (!$("photo").hidden) cam.request(run.id, i * 10);
    const stop = run.node.stop === "scenario_complete" ? "完成" : "中断";
    bad = stop === "中断" && i === run.frames.length - 1;
    tip = bad ? run.problem : seconds(t) + " · " + (i === run.frames.length - 1 ? stop : "物理回放");
  } else {
    sample = sketch(drawing || doc(), t, road);
    viewer.sketch(sample);
    poseFields(pick(drawing || doc(), selected));
    bad = sample.missing.length > 0;
    tip = bad
      ? sample.missing.join("、") + " 在此刻没有受支持的位置"
      : t === 0
        ? routed(a)
          ? "起点已锁定，预演后可看实际行驶路径"
          : a.behavior === "merge"
          ? "拖动车身定位，条件切入车辆与自车平行"
          : "拖动车身定位，拖动前方蓝点转向"
        : "草图仅移动匀速直行和关键帧车辆，其他路径在预演时计算";
  }
  $("state").dataset.bad = String(bad);
  set("state", tip);
}
function select(id) {
  if (!pick(doc(), id)) return;
  selected = id;
  clock.stop();
  clock.highlight(id);
  viewer.selectActor(id);
  panel();
  render(t);
}
function poseEdit(id, delta) {
  if (!canMove(id)) return;
  const next = structuredClone(doc());
  move(next, pick(next, id), t, delta);
  return next;
}
const pointer = {
  ego: true,
  select,
  canMove,
  unsupported() {
    set("state", "该处没有接触路面，保留上一个可用位置");
    $("state").dataset.bad = "true";
  },
  preview(id, delta) {
    drawing = poseEdit(id, delta);
    render(t);
  },
  commit(id, cancel) {
    const next = drawing;
    drawing = null;
    if (cancel || !next) return render(t);
    change(next, id, t);
  },
};
function cameraMode(value) {
  if (value && !run) return;
  if (value) {
    $("photo").hidden = false;
    $("shot").textContent = "正在重绘…";
    $("camera").setAttribute("aria-pressed", "true");
    cam.request(run.id, Math.round(t * 1000));
  } else {
    cam.close();
    $("camera").setAttribute("aria-pressed", "false");
  }
  for (const b of document.querySelectorAll("[data-plane]"))
    b.setAttribute("aria-pressed", String(!value && b.dataset.plane === view));
  query(".viewbar .tools").hidden = value;
  hide("follow-view", !value);
  hide("focus", value);
}
async function update(id = selected, atTime = 0, fit = false) {
  clock.stop();
  cameraMode(false);
  drawing = null;
  selected = pick(doc(), id) ? id : (doc().actors[0]?.id ?? EGO);
  t = Math.max(0, Math.min(atTime, doc().duration_s));
  if (!run) {
    show("name", doc().name);
    numeric("duration", doc().duration_s, 2);
    recheck();
  }
  await viewer.traffic(doc(), pointer);
  clock.build(doc(), selected, run?.node);
  comparisons(doc(), run, change);
  if (run) viewer.setFrames(run.frames, Math.round(t * 100));
  else viewer.arrange(sketch(doc(), t, road), guides(doc(), road));
  viewer.selectActor(selected);
  panel();
  clock.goto(t);
  if (fit) viewer.compose(view);
  toolbar();
}
function change(next, id = selected, atTime = t, fit = false) {
  if (run || busy) return;
  message();
  revisions.push(next);
  update(id, atTime, fit).catch((e) => message(e.message));
}
function edit(fn, atTime = t) {
  if (run || busy) return;
  const next = structuredClone(doc()),
    a = pick(next, selected);
  try {
    fn(next, a);
    mark(a);
    change(next, a.id, atTime);
  } catch (e) {
    message(e.message);
  }
}
function undo(redo = false) {
  if (run || busy) return;
  message();
  redo ? revisions.redo() : revisions.undo();
  update(selected, t).catch((e) => message(e.message));
}
function binds() {
  const setField = (id, fn, number = false) => {
    const input = $(id);
    input.onchange = () => {
      if (!input.checkValidity() || !input.value.trim()) {
        input.reportValidity();
        message("请填写有效的" + (input.parentElement.innerText.trim().split("\n")[0] || "数值"));
        input.blur();
        show("name", doc().name);
        numeric("duration", doc().duration_s, 2);
        panel();
        render(t);
        return;
      }
      fn(number ? input.valueAsNumber : input.value.trim());
    };
  };
  setField("name", (v) => change({ ...doc(), name: v }));
  setField(
    "duration",
    (v) => {
      const d = structuredClone(doc());
      for (const a of d.actors) {
        if (a.behavior !== "keys" || a.source || a.keys.at(-1).time_s >= v) continue;
        a.keys.push({ ...a.keys.at(-1), time_s: v });
      }
      d.duration_s = v;
      change(d, selected, Math.min(v, t));
    },
    true,
  );
  setField("actor-name", (v) => edit((d, a) => (a.name = v)));
  setField("paint", (v) => edit((d, a) => (a.paint = v)));
  setField("model", (v) =>
    edit((d, a) => {
      a.model = v;
      delete a.appearance;
      a.size_m = defaults.styles[v].slice();
    }),
  );
  routeEditor({
    doc, current: actor, world, available: defaults.route_available, stop: clock.stop, change, edit,
    align: (plan, signal) => json(api("/align"), plan, signal),
  });
  const openEvents = eventEditor({
    doc, current: actor, initial: (id) => startSpeeds[id], change, stop: clock.stop,
    validate: (plan, signal) => json(api("/validate"), plan, signal),
  });
  $("event-edit").onclick = openEvents;
  setField("behavior", (v) => {
    if (v === "sequence") {
      $("behavior").value = actor().behavior;
      openEvents();
    } else edit((d, a) => behavior(d, a, v), 0);
  });
  $("initial").onchange = () => {
    const el = $("initial");
    if (!el.checkValidity()) {
      el.reportValidity();
      el.value = actor().initial_mps ?? "";
      return;
    }
    const v = el.valueAsNumber;
    edit((d, a) => {
      if (Number.isFinite(v)) a.initial_mps = v;
      else delete a.initial_mps;
    });
  };
  for (const [id, field] of [
    ["speed", "speed_mps"],
    ["trigger-distance", "trigger_m"],
    ["change-duration", "change_s"],
    ["headway", "headway_s"],
    ["gap", "gap_m"],
  ])
    setField(id, (v) => edit((d, a) => (a[field] = v)), true);
  for (const [i, id] of ["length", "width", "height"].entries())
    setField(id, (v) => edit((d, a) => (a.size_m[i] = v)), true);
  for (const [id, field, unit] of [
    ["x", "x_m", 1],
    ["y", "y_m", 1],
    ["yaw", "yaw_rad", degree],
  ])
    setField(id, (v) => edit((d, a) => move(d, a, t, { [field]: v / unit })), true);
  $("align").onclick = () => edit((d, a) => move(d, a, t, { yaw_rad: d.ego.yaw_rad }));
  $("key").onclick = () => edit((d, a) => move(d, a, t, {}));
  $("prev-key").onclick = () => clock.goto(neighbours(actor(), t).previous.time_s);
  $("next-key").onclick = () => clock.goto(neighbours(actor(), t).next.time_s);
  $("drop-key").onclick = () =>
    edit((d, a) => {
      a.keys.splice(neighbours(a, t).index, 1);
    });
  $("remove").onclick = () => {
    try {
      change(removeActor(doc(), selected), EGO, 0);
    } catch (error) {
      message(error.message);
    }
  };
  $("add").onclick = () => {
    try {
      const a = suggest(doc(), road, defaults.styles);
      change({ ...doc(), actors: [...doc().actors, a].sort((a, b) => a.id - b.id) }, a.id, 0, true);
    } catch (e) {
      message(e.message);
    }
  };
  $("default").onclick = () => change(structuredClone(defaults.traffic), 1, 0, true);
  $("undo").onclick = () => undo();
  $("redo").onclick = () => undo(true);
  $("focus").onclick = () => {
    const pose = at(selected);
    if (pose) viewer.compose(view, pose.slice(0, 3));
  };
  $("fit").onclick = () => {
    cameraMode(false);
    viewer.compose(view);
  };
  for (const b of document.querySelectorAll("[data-plane]"))
    b.onclick = () => {
      view = b.dataset.plane;
      cameraMode(false);
      viewer.compose(view);
    };
  $("camera").onclick = () => cameraMode(true);
  $("follow-view").onchange = () => {
    if (!run || $("photo").hidden) return;
    cam.close();
    cameraMode(true);
  };
  addEventListener("keydown", (e) => {
    if (busy || query("dialog[open]") || e.target.matches("input,textarea,select,[contenteditable]")) return;
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      undo(e.shiftKey);
    }
    if (e.code === "Space" && !e.target.closest("button,a")) {
      e.preventDefault();
      clock.play();
    }
    if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
      e.preventDefault();
      clock.goto(t + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 0.1 : 0.01));
    }
  });
}
async function rehearse() {
  const result = await check();
  if (!result) throw new Error($("scope").textContent);
  set("state", "正在用 PhysX 计算整段轨迹…");
  const data = await json(url("/api/futures", world), {
    name: "基准驾驶",
    scene: { scenario: "traffic", traffic: result.traffic },
  });
  const { frames } = await json(url("/api/futures/" + data.id + "/base/frames", world));
  const node = data.nodes[0],
    done = node.stop === "scenario_complete",
    last = node.events.find((e) => e.type === node.stop);
  if (!frames.length || !frames[0].actors || frames.length - 1 !== node.end_ms / 10)
    throw new Error("没有完整的多车物理样本。");
  const problem = last ? describe(last, doc()) + " · " + seconds(last.time_s) : "中断于 " + seconds(node.end_ms / 1000);
  const contacts = node.events.filter((e) => e.type === "chassis_collision").length;
  const overlaps = node.events.filter((e) => e.type === "kinematic_overlap").length;
  const variants = await executeVariants(world, data, (tip) => set("state", tip));
  run = { id: data.id, frames, node, problem, comparisons: variants };
  $("fork").href = variants.find((r) => r.href)?.href || url("/futures.html", world, { lab: data.id });
  set("result", (done ? "预演完成" : "预演中断") + " · " + seconds(node.end_ms / 1000));
  set(
    "outcome",
    (done ? "" : problem + "。") +
      "记录 " +
      frames.length.toLocaleString() +
      " 个物理时刻，" +
      contacts +
      " 次车身接触，" +
      overlaps +
      " 次运动学车盒重叠。",
  );
  status(
    done ? "已计算到场景终点" : "保留中断前记录",
    done
      ? "状态反馈控制自车的航向和车速，不自动避障。交通车按目标移动，车盒重叠只作单独记录。"
      : "第一个无路面支撑的目标已拒绝。后续时刻未推演。",
    !done,
  );
  await update(selected, done ? 0 : node.end_ms / 1000, true);
  if (done) clock.play();
}
function files() {
  const dialog = $("file-dialog");
  const open = () => {
    clock.stop();
    set("file-world", RW.friendly(world) + " · " + world.version.slice(0, 12));
    set("file-note", "导出车辆、轨迹、事件、驾驶对照和道路版本。原始图像留在本机。");
    $("open").disabled = !localStorage.getItem(localKey());
    dialog.showModal();
  };
  const report = (e) => set("file-note", e.message);
  const load = async (raw) => {
    const parsed = JSON.parse(raw);
    let data;
    if (parsed?.schema === "roadworld.tracks.v1") {
      data = await json(api("/tracks"), { tracks: parsed, duration_s: doc().duration_s, frame: 0 });
      reviews.set(data.review.source_sha256, data.review);
      if (!data.traffic.actors.length) {
        save(new Blob([JSON.stringify(data.review, null, 2)], { type: "application/json" }), "traffic-review.json");
        throw new Error("没有轨迹连续覆盖所选时长和接触路面。已导出筛选记录。");
      }
    } else data = await json(api("/validate"), unpack(world, parsed));
    run = null;
    dialog.close();
    change(data.traffic, data.traffic.actors[0]?.id ?? EGO, 0, true);
  };
  const encode = async () => {
    const result = await json(api("/validate"), doc());
    return JSON.stringify(packet(world, result.traffic), null, 2);
  };
  $("files").onclick = open;
  $("save").onclick = async () => {
    try {
      localStorage.setItem(localKey(), await encode());
      $("open").disabled = false;
      set("file-note", "已保存在当前浏览器和道路版本下。");
    } catch (e) {
      report(e);
    }
  };
  $("export").onclick = async () => {
    try {
      save(new Blob([await encode()], { type: "application/json" }), "roadworld-traffic-" + world.id + ".json");
      dialog.close();
    } catch (e) {
      report(e);
    }
  };
  $("import").onclick = () => $("upload").click();
  $("upload").onchange = async () => {
    try {
      const f = $("upload").files[0];
      if (!f) return;
      if (f.size > 15 * 1024 * 1024) throw new Error("请选择小于 15 MB 的场景或轨迹 JSON。");
      await load(await f.text());
    } catch (e) {
      report(e);
    } finally {
      $("upload").value = "";
    }
  };
  $("open").onclick = () => load(localStorage.getItem(localKey())).catch(report);
  window.addEventListener("message", async (ev) => {
    if (ev.origin !== location.origin || !ev.source) return;
    const msg = ev.data || {};
    if (msg.type === "roadworld:traffic:get") {
      try {
        const result = await json(api("/validate"), doc());
        ev.source.postMessage({
          type: "roadworld:traffic:doc",
          reqId: msg.reqId,
          ok: true,
          traffic: result.traffic,
          world: { id: world.id, version: world.version },
        }, location.origin);
      } catch (e) {
        ev.source.postMessage({
          type: "roadworld:traffic:doc",
          reqId: msg.reqId,
          ok: false,
          error: e?.message || String(e),
        }, location.origin);
      }
    } else if (msg.type === "roadworld:traffic:load" && msg.traffic) {
      try {
        change(msg.traffic, msg.traffic.actors?.[0]?.id ?? EGO, 0, true);
        ev.source.postMessage({ type: "roadworld:traffic:loaded", reqId: msg.reqId, ok: true }, location.origin);
      } catch (e) {
        ev.source.postMessage({ type: "roadworld:traffic:loaded", reqId: msg.reqId, ok: false, error: e?.message || String(e) }, location.origin);
      }
    }
  });
}
async function start() {
  world = await RW.selected();
  if (!world.traffic) throw new Error("当前服务版本未启用多车编排。");
  document.title = RW.friendly(world) + " · 多车编排";
  $("road").href = url("/index.html", world);
  set("road", RW.friendly(world));
  for (const mode of ["brake", "cutin"]) $(mode).href = url("/scenario-editor/", world, { scene: mode });
  defaults = await json(api(""));
  const recorded = defaults.recorded;
  if (recorded?.error) message(recorded.error);
  if (recorded?.traffic) {
    reviews.set(recorded.review.source_sha256, recorded.review);
    $("tracked").append(text("span", " · " + recorded.traffic.actors.length + " 辆"));
    $("tracked").onclick = () => change(structuredClone(recorded.traffic), recorded.traffic.actors[0]?.id, 0, true);
  }
  let starting = defaults.traffic;
  try {
    const stored = sessionStorage.getItem(key());
    if (stored) starting = (await json(api("/validate"), JSON.parse(stored))).traffic;
  } catch (e) {
    message("此前草稿未能通过检查，已恢复示例。");
  }
  revisions = new Revisions(starting);
  cam = camera(world, message);
  clock = timeline({ select, onSeek: render });
  hide("main", false);
  hide("splash", true);
  viewer = await mountWorld($("viewport"), world, { actors: true, gridStep: 5, onError: message, onWarning: message, districtButton: $("environment") });
  if (world.scenery) {
    $("follow-view").value = "elevated";
    environmentToggle(viewer, message);
  }
  binds();
  files();
  writer({ world, doc, road, change, pause: clock.stop });
  $("run").onclick = () => lock(rehearse);
  hide("benchmark", !world.benchmarks);
  $("benchmark").onclick = () =>
    lock(async () => {
      const result = await json(api("/validate"), doc());
      sessionStorage.setItem(key(), JSON.stringify(result.traffic));
      location.assign(url("/benchmark.html", world, { draft: "traffic" }));
    });
  if (world.objects) {
    try {
      library = await objects({
        pause: clock.stop,
        current: actor,
        modify: (fn) => {
          const next = structuredClone(doc());
          fn(pick(next, selected));
          change(next);
        },
        notice: message,
      });
    } catch (e) {
      message("外观库未载入，仍可使用模板。" + e.message);
    }
  }
  $("resume").onclick = () =>
    lock(async () => {
      run = null;
      await update(selected, 0, true);
    });
  $("drive").onclick = () =>
    lock(async () => {
      const result = await json(api("/validate"), doc());
      sessionStorage.setItem(key(), JSON.stringify(result.traffic));
      location.assign(url("/drive.html", world, { scenario: "traffic" }));
    });
  let layout = innerWidth;
  addEventListener("resize", () => {
    if (layout === innerWidth) return;
    layout = innerWidth;
    viewer.resize();
    viewer.compose(view);
  });
  addEventListener("pagehide", (e) => {
    clock.stop();
    cam.close();
    if (!e.persisted) viewer.destroy();
  });
  addEventListener("pageshow", (e) => {
    if (e.persisted) {
      cameraMode(false);
      viewer.resize();
    }
  });
  await update(starting.actors[0]?.id ?? EGO, 0, true);
}
start().catch((e) => {
  hide("main", true);
  hide("splash", false);
  query("#splash h2").textContent = "未能打开多车场景";
  query("#splash p").textContent = e.message;
  query("#splash a").hidden = false;
});
