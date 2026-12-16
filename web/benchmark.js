import { planView } from "./plan-view.js";
import { states, active, cellText, key, actual } from "./bench-data.mjs";
import { reader } from "./bench-inspector.js";
const { byId: $, url, json, params, friendly, scope, text, save, icon } = RW;
const put = (id, v) => {
  $(id).textContent = v;
};
const hide = (id, v) => {
  $(id).hidden = !!v;
};
const ref = ({ id, version }) => ({ id, version });
let world,
  library,
  scene,
  targets = [],
  options = [],
  ready,
  estimateId = 0,
  run,
  timer,
  requestId = 0,
  inspector,
  stopped = false;
const endpoint = (suffix = "") => url("/api/benchmarks" + suffix, world);
const getWorld = (id) => library.find((w) => w.id === id);
const label = (id) => (getWorld(id) ? friendly(getWorld(id)) : id);
function warning(msg = "") {
  $("warning").querySelector("span").textContent = msg;
  hide("warning", !msg);
  if (msg) $("warning").scrollIntoView({ block: "nearest" });
}
$("warning").querySelector("button").onclick = () => warning();
function loading(error) {
  if (error) warning(error.message);
  hide("loading", true);
}
function targetsList(worlds) {
  const picks = worlds.map((w) => w.id);
  const container = $("targets");
  container.replaceChildren();
  targets = [];
  const requested = worlds.map((w) => getWorld(w.id));
  const groups = new Set(requested.map(RW.roadId));
  const values = [...requested, ...RW.onePerRoad(library, world).filter((w) => !groups.has(RW.roadId(w)))];
  for (const w of values) {
    const line = text("label", "", "road"),
      check = text("input");
    check.type = "checkbox";
    check.checked = picks.includes(w.id);
    check.disabled = !w.available || !w.version;
    check.dataset.world = w.id;
    check.onchange = estimate;
    const art = text("div", "", "art");
    art.innerHTML = icon("cube");
    if (w.available) {
      const image = new Image();
      image.alt = "";
      image.loading = "lazy";
      image.onerror = () => image.remove();
      image.src = url("/api/road/cover.jpg", w);
      art.append(image);
    }
    const title = text("span", friendly(w), "label");
    title.dir = "auto";
    title.append(text("small", (w.id === world.id ? "来源 · " : "") + (w.available ? RW.type(w) : "不可用")));
    const info = text("span", w.route_length_m ? Math.round(w.route_length_m).toLocaleString() + " m" : "—", "measure");
    const area = text("small", w.area_m2 ? Math.round(w.area_m2).toLocaleString() + " m²" : "面积未知");
    if (w.area_m2) area.append(text("span", " 接触路面"));
    area.title = "接触路面面积";
    info.append(area);
    const version = text("code", w.version?.slice(0, 11) || "版本缺失");
    version.title = w.version || w.error || "";
    line.append(check, art, title, info, version);
    container.append(line);
    if (!check.disabled) targets.push({ check, w });
  }
  $("all").onclick = () => {
    const select = !targets.every((t) => t.check.checked);
    for (const { check } of targets) check.checked = select;
    estimate();
  };
}
function use(doc, caption, plan = null) {
  scene = doc;
  put("title", doc.name);
  put("summary", doc.actors.length + 1 + " 辆 · " + doc.duration_s + " s");
  put("source", caption + " · " + friendly(world));
  planView($("map"), doc);
  targetsList(plan?.worlds || RW.onePerRoad(library, world).filter((w) => w.available && w.version));
  const list = doc.variants?.slice() || [];
  if (!list.length && doc.duration_s >= 0.2) {
    const ms = Math.min(2500, Math.floor((doc.duration_s * 1000) / 3 / 50) * 50);
    list.push({ name: "提前制动", action: { policy: "brake", at_ms: ms, level: 0.72, hold_ms: 0 } });
  }
  $("variants").replaceChildren();
  options = list.map((v, i) => {
    const row = text("label"),
      field = text("input");
    field.type = "checkbox";
    field.checked = !plan || i < (doc.variants?.length || 0);
    field.onchange = estimate;
    const description = text("span", v.name);
    if (!v.name.startsWith(v.action.at_ms / 1000 + " s ")) description.append(text("small", actual(v.action)));
    row.append(field, description);
    $("variants").append(row);
    return { field, v };
  });
  $("scan").checked = plan?.scan ?? false;
  $("mirror").checked = plan?.mirror ?? false;
  $("repeats").value = plan?.repeats ?? 2;
  estimate();
}
function payload() {
  const variants = options.filter((x) => x.field.checked).map((x) => x.v);
  const traffic = { ...scene, variants };
  return {
    schema: "roadworld.benchmark.v1",
    origin: ref(world),
    worlds: targets.filter((t) => t.check.checked).map((t) => ref(t.w)),
    mirror: $("mirror").checked,
    scan: $("scan").checked,
    repeats: Number($("repeats").value),
    traffic,
  };
}
async function estimate() {
  const stamp = ++estimateId;
  ready = null;
  $("estimate").dataset.error = "false";
  $("launch").disabled = $("download-plan").disabled = true;
  const input = payload();
  const n = input.worlds.length;
  put("chosen", n + " / " + targets.length);
  put("all", n === targets.length ? "清空选择" : "全选");
  hide("scan-note", !input.scan);
  hide("mirror-note", !input.mirror);
  if (!n) {
    put("estimate", "请至少选择一条道路。");
    return;
  }
  put("estimate", "核对版本与驾驶条件…");
  try {
    const check = await json(endpoint("/preview"), input);
    if (stamp !== estimateId) return;
    const spec = check.spec;
    put(
      "estimate",
      n +
        " 条路 × " +
        (input.mirror ? 2 : 1) +
        " 种布局 × " +
        spec.conditions.length +
        " 种条件 × " +
        spec.repeats +
        " 轮，共 " +
        spec.total +
        " 次",
    );
    ready = check.plan;
    $("launch").disabled = $("download-plan").disabled = false;
  } catch (e) {
    if (stamp !== estimateId) return;
    $("estimate").dataset.error = "true";
    put("estimate", e.message);
  }
}
$("download-plan").onclick = () => {
  if (ready) save(new Blob([JSON.stringify(ready, null, 2)], { type: "application/json" }), "evaluation-plan.json");
};
$("import").onclick = () => $("choose").click();
$("choose").onchange = async () => {
  try {
    const file = $("choose").files[0];
    if (!file) return;
    if (file.size > 4 * 1024 * 1024) throw Error("请选择 4 MB 以内的评测计划 JSON。");
    const doc = JSON.parse(await file.text());
    if (doc?.schema !== "roadworld.benchmark.v1") throw Error("请选择从评测页导出的计划。");
    if (doc.origin?.id !== world.id) throw Error("请从来源世界 " + label(doc.origin?.id) + " 导入这份计划。");
    const { plan } = await json(endpoint("/preview"), doc);
    warning();
    use(plan.traffic, "已导入的计划", plan);
  } catch (e) {
    warning(e.message);
  } finally {
    $("choose").value = "";
  }
};
for (const name of ["scan", "mirror", "repeats"]) $(name).onchange = () => estimate();
$("launch").onclick = async () => {
  if (!ready) return;
  const lock = $("plan");
  lock.inert = true;
  warning();
  try {
    const data = await json(endpoint(), ready);
    begin(data);
  } catch (e) {
    warning(e.message);
  } finally {
    lock.inert = false;
  }
};

function matrix(spec) {
  const table = $("grid");
  table.replaceChildren();
  const cols = table.createTHead().insertRow();
  cols.append(text("th", "道路 / 布局"));
  for (const item of spec.conditions) {
    const head = text("th", item.name);
    head.scope = "col";
    head.dir = "auto";
    head.title = actual(item.action);
    cols.append(head);
  }
  const body = table.createTBody();
  spec.scenarios.forEach((s, row) => {
    const line = body.insertRow();
    const name = text("th", label(s.road));
    name.scope = "row";
    name.dir = "auto";
    name.title = s.road + " · " + s.version;
    name.append(text("span", s.reflected ? "镜像" : "原布局"));
    line.append(name);
    spec.conditions.forEach((item, column) => {
      const b = text("button", "等待");
      b.id = "trial-" + key(row, column);
      b.disabled = true;
      b.onclick = () => {
        const c = run.cells.find((c) => c.row === row && c.column === column);
        if (!c) return;
        inspector.show(run, c, 0, true);
        highlight();
      };
      line.insertCell().append(b);
    });
  });
}
function highlight() {
  for (const btn of $("grid").querySelectorAll("button")) {
    const on = btn.id === "trial-" + inspector.key;
    btn.setAttribute("aria-pressed", String(on));
    btn.classList.toggle("active", on);
  }
}
function paint() {
  const current = run.current;
  const spec = run.spec;
  const metric = $("metric").value;
  const map = new Map(run.cells.map((r) => [key(r.row, r.column), r]));
  for (const [i, scene] of spec.scenarios.entries())
    for (const [j, mode] of spec.conditions.entries()) {
      const at = key(i, j),
        b = $("trial-" + at),
        r = map.get(at);
      const busy = current?.row === i && current?.column === j && active(run.state);
      const [title, foot, kind] = r ? cellText(r, metric, spec, run.has_merge) : [busy ? "计算中" : "等待", "", ""];
      const status = busy && r ? "正在计算第 " + (current.pass_index + 1) + " 轮" : foot;
      const sig = JSON.stringify([title, status, kind, busy]);
      if (sig === b.dataset.sig) continue;
      b.dataset.sig = sig;
      b.disabled = !r;
      b.className = kind;
      b.setAttribute(
        "aria-label",
        [label(scene.road), scene.reflected ? "镜像" : "原布局", mode.name, title, status].join(" "),
      );
      const info = text("b", title);
      if (busy) info.prepend(text("i", "", "mark"));
      b.replaceChildren(info);
      if (status) b.append(text("small", status));
    }
  highlight();
}
$("metric").onchange = () => paint();
function update(data) {
  run = data;
  const { spec, current, state, counts, finished, total = spec.total } = data;
  hide("pause", state !== "running");
  hide("resume", state !== "paused");
  hide("archive", !data.checked);
  $("archive").href = endpoint("/" + data.id + "/evidence.zip");
  $("run-plan").href = endpoint("/" + data.id + "/plan");
  put("stage", states[state]);
  put("amount", finished + " / " + total + " 次");
  $("meter").max = total;
  $("meter").value = finished;
  put(
    "activity",
    data.error ||
      (current && active(state)
        ? label(current.road) +
          " · " +
          (current.reflected ? "镜像" : "原布局") +
          " · " +
          current.name +
          " · 第 " +
          (current.pass_index + 1) +
          " 轮"
        : state === "paused"
          ? "记录已保留。继续时会先核对尚未结束的组合。"
          : data.checked
            ? "证据包含计划、道路版本、运行环境、逐时刻轨迹和控制记录。"
            : "正在核对输入与原始记录。"),
  );
  const cells = spec.conditions.length * spec.scenarios.length;
  put(
    "counts",
    "首轮 " +
      data.cells.length +
      " / " +
      cells +
      " 组　" +
      counts.completed +
      " 完成 · " +
      counts.interrupted +
      " 中断 · " +
      counts.unsupported +
      " 起点不支持 · " +
      counts.unreached +
      " 未到发令时刻" +
      (counts.failed ? " · " + counts.failed + " 失败" : ""),
  );
  put("matrix-note", "点选任意已运行的单元格，核对逐时刻证据。中断后的时间不计入比较。");
  put(
    "repeat-note",
    spec.repeats === 1
      ? "本次只运行一轮，尚未检验重复性。"
      : data.repeated +
          " 组轨迹重复一致" +
          (data.mismatches ? "，" + data.mismatches + " 组存在差异。" : "。未生成轨迹的组合不计入重复一致。"),
  );
  $("repeat-note").classList.toggle("bad", data.mismatches > 0);
  if (!inspector.key && data.cells.length) inspector.show(data, data.cells[0]);
  else inspector.update(data);
  paint();
}
function stopPoll() {
  clearTimeout(timer);
  requestId++;
}
function poll() {
  stopPoll();
  if (stopped || !run || !active(run.state)) return;
  const stamp = requestId,
    id = run.id;
  timer = setTimeout(
    async () => {
      try {
        const next = await json(endpoint("/" + id));
        if (stamp !== requestId) return;
        update(next);
        poll();
      } catch (e) {
        if (stamp === requestId) warning("进度读取失败，请从评测记录重新打开。" + e.message);
      }
    },
    document.hidden ? 2800 : 850,
  );
}
function begin(data) {
  stopPoll();
  warning();
  hide("loading", true);
  hide("plan", true);
  hide("again", false);
  hide("edit", true);
  hide("run", false);
  history.replaceState(null, "", url("/benchmark.html", world, { job: data.id }));
  inspector.reset();
  put("run-title", data.spec.name);
  put(
    "context",
    data.spec.scenarios.length +
      " 种道路布局 · " +
      data.spec.conditions.length +
      " 种驾驶条件 · " +
      data.spec.repeats +
      " 轮 · 每次 " +
      data.spec.duration_s +
      " s",
  );
  $("context").title = data.spec.plan_sha256;
  matrix(data.spec);
  update(data);
  scrollTo(0, 0);
  poll();
}
for (const op of ["pause", "resume"])
  $(op).onclick = async () => {
    const id = run.id;
    stopPoll();
    $(op).disabled = true;
    try {
      const next = await json(endpoint("/" + id + "/" + op), {});
      if (run?.id === id) update(next);
    } catch (e) {
      warning(e.message);
    } finally {
      $(op).disabled = false;
      poll();
    }
  };
$("again").onclick = () => {
  stopPoll();
  run = null;
  inspector.reset();
  warning();
  hide("run", true);
  hide("again", true);
  hide("plan", false);
  hide("edit", false);
  history.replaceState(null, "", url("/benchmark.html", world));
  scrollTo(0, 0);
};

async function recent() {
  const dialog = $("history-dialog");
  const box = $("jobs");
  try {
    const { jobs } = await json(endpoint());
    box.replaceChildren();
    put(
      "recent-note",
      label(world.id) + " · " + (jobs.length ? "只保留在当前服务中，关闭服务前请先导出。" : "暂无评测记录。"),
    );
    for (const job of jobs) {
      const article = text("article"),
        desc = text("div"),
        actions = text("div", "", "history-actions");
      const title = text("b", job.name);
      title.dir = "auto";
      desc.append(
        title,
        text(
          "small",
          states[job.state] + " · " + job.finished + " / " + job.total + " 次 · " + job.plan_sha256.slice(0, 10),
        ),
      );
      const open = text("button", "打开", "btn");
      open.onclick = async () => {
        try {
          const fresh = await json(endpoint("/" + job.id));
          dialog.close();
          begin(fresh);
        } catch (e) {
          put("recent-note", e.message);
        }
      };
      actions.append(open);
      if (!active(job.state)) {
        const trash = text("button", "清理", "btn");
        trash.onclick = async () => {
          if (!confirm("从当前服务中清理这份评测和原始记录？已导出的文件不受影响。")) return;
          const response = await fetch(endpoint("/" + job.id), { method: "DELETE" });
          if (!response.ok) return put("recent-note", (await response.json()).error);
          if (run?.id === job.id) $("again").click();
          await recent();
        };
        actions.append(trash);
      }
      article.append(desc, actions);
      box.append(article);
    }
    if (!dialog.open) dialog.showModal();
  } catch (e) {
    warning(e.message);
  }
}
$("history-dialog").querySelector(".close").onclick = () => $("history-dialog").close();
$("history").onclick = recent;
async function start() {
  world = await RW.selected();
  if (!world.benchmarks) throw Error("当前服务未开放本机评测。");
  const catalog = await json("/api/worlds");
  library = catalog.worlds;
  put("road", friendly(world));
  $("road").href = url("/index.html", world);
  $("edit").href = url("/traffic.html", world);
  inspector = reader(endpoint, label, warning);
  let source, caption;
  try {
    const stored = sessionStorage.getItem(scope(world) + ".traffic");
    if (stored) {
      source = (await json(url("/api/traffic/validate", world), JSON.parse(stored))).traffic;
      caption = "当前编排";
    }
  } catch (e) {
    warning("编排草稿无法使用。" + e.message);
  }
  if (!source) {
    if (params.get("draft") === "traffic") throw Error("没有找到刚才的编排，请返回场景后重新进入。");
    source = (await json(url("/api/traffic", world))).traffic;
    caption = "示例场景";
  }
  use(source, caption);
  hide("loading", true);
  hide("plan", false);
  const id = params.get("job");
  if (id && /^[a-f0-9]{32}$/.test(id)) begin(await json(endpoint("/" + id)));
}
addEventListener("pagehide", () => {
  stopped = true;
  stopPoll();
});
addEventListener("pageshow", () => {
  stopped = false;
  poll();
});
start().catch(loading);
