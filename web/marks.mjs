import { labels, label, groups, fieldKey, readKit, loadMarks, count, total, assert } from "./marking-data.mjs";
import { mountImage, colors } from "./marking-canvas.mjs";
import { showResults } from "./marking-results.mjs";

const { byId: $, text, json, url, friendly, save } = RW;
let world,
  kit,
  frame,
  marks,
  selected = null,
  report,
  view = {},
  saved = "",
  edges = [],
  runs = [];
let past = [],
  future = [],
  revision = 0,
  checking = false,
  loading = false;
const active = () => kit.info.frames[frame];
const here = () => marks[active().group][frame];
const dirty = () => marks && saved !== JSON.stringify(marks);
const color = (key) => colors[Math.max(0, edges.indexOf(key)) % colors.length];
const points = () => Object.entries(here()).flatMap(([edge, rows]) => rows.map((uv, index) => ({ edge, index, uv })));
const equal = (a, b) => a && b && a.edge === b.edge && a.index === b.index;
function notify(message = "", alert = false) {
  $("notice").hidden = !message;
  $("notice").classList.toggle("error", alert);
  $("notice").querySelector("span").textContent = message;
}
$("notice").querySelector("button").onclick = () => notify();
const display = mountImage({
  get: () => ({ camera: active(), points: points(), selected, color, curves: report?.curves, ...view }),
  select,
  move,
  add,
  remove,
  notify,
});
function write(doc, suffix) {
  save(
    new Blob([JSON.stringify(doc, null, 2) + "\n"], { type: "application/json" }),
    world.id + "-" + suffix + ".json",
  );
}
function saveMarks() {
  write(marks, "marks");
  saved = JSON.stringify(marks);
  controls();
}
async function mayReplace() {
  if (!dirty()) return true;
  const d = $("replace");
  d.returnValue = "";
  d.showModal();
  const answer = await new Promise((resolve) => (d.onclose = () => resolve(d.returnValue)));
  if (answer === "save") saveMarks();
  return ["save", "discard"].includes(answer);
}
function controls() {
  $("kit-open").disabled = $("pick").disabled = $("sample").disabled = !world || loading || checking;
  $("marks-open").disabled = !kit || loading || checking;
  $("marks-save").disabled = !marks || (!dirty() && !total(marks)) || loading;
  if (!marks) return;
  $("calculate").disabled = checking || loading || !total(marks);
  $("calculate").setAttribute("aria-busy", String(checking));
  $("draft").textContent = checking ? "计算中…" : dirty() ? "尚未保存" : total(marks) ? "已保存" : "";
  $("undo").disabled = past.length === 0;
  $("redo").disabled = future.length === 0;
}
function frameControls() {
  const a = active(),
    idx = kit.order.indexOf(frame);
  $("frame-key").textContent = frame;
  $("frame-key").title = frame;
  $("size").textContent = a.size.join(" × ");
  $("usage").textContent = a.group === "fit" ? "拟合" : "留出";
  $("usage").dataset.group = a.group;
  $("instruction").textContent =
    a.group === "fit"
      ? "沿同一条标线选取近点和远点。不同帧上的同一条线沿用相同名称。"
      : "独立标记同名标线。留出点仅用于核验，不参与拟合。";
  $("previous").disabled = idx === 0;
  $("next").disabled = idx === kit.order.length - 1;
  $("tip").textContent = report ? "按路面高程投影 · 未判断遮挡" : "点选标注 · 放大后拖动画面";
  for (const button of $("strip").children) {
    const f = button.dataset.frame;
    const data = marks[kit.info.frames[f].group][f];
    const n = Object.values(data).reduce((a, b) => a + b.length, 0);
    button.setAttribute("aria-pressed", String(f === frame));
    button.querySelector("small").textContent = n || "";
  }
}
function present() {
  const list = $("points");
  const current = points();
  selected = current.find((p) => equal(p, selected)) || null;
  $("n-here").textContent = "本帧标注 · " + current.length;
  if (selected) $("edge").value = selected.edge;
  $("active-color").style.backgroundColor = color($("edge").value);
  list.replaceChildren();
  if (!current.length) list.append(text("p", "本帧还没有标记。", "empty"));
  for (const item of current) {
    const b = text("button", "", "mark-row");
    const pin = text("i");
    pin.style.backgroundColor = color(item.edge);
    b.append(pin, text("b", label(item.edge)), text("span", item.uv.map((n) => Number(n.toFixed(2))).join(", ")));
    b.setAttribute("aria-pressed", String(!!equal(item, selected)));
    b.onclick = () => {
      select(item);
      display.reveal(item.uv);
      $("image").focus({ preventScroll: true });
    };
    list.append(b);
  }
  const selectedEl = list.querySelector("[aria-pressed=true]");
  if (selectedEl) list.scrollTop = selectedEl.offsetTop - list.clientHeight / 2 + selectedEl.clientHeight / 2;
  $("adjust").hidden = !selected;
  if (selected)
    for (const [i, id] of ["u", "v"].entries()) {
      $(id).value = selected.uv[i];
      $(id).max = active().size[i] - 1;
    }
  $("roles").replaceChildren();
  for (const group of groups) {
    const frames = Object.values(marks[group]);
    const n = frames.filter((fields) => Object.values(fields).some((x) => x.length)).length;
    const row = text("div");
    row.dataset.group = group;
    row.append(
      text("span", group === "fit" ? "拟合" : "留出"),
      text("b", count(marks, group) + " 点"),
      text("small", n + "/" + frames.length + " 帧"),
    );
    $("roles").append(row);
  }
  frameControls();
  controls();
  display.paint();
}
function select(item) {
  selected = item;
  present();
}
function showFrame(name, target = null) {
  if (!kit.order.includes(name)) return;
  if (report) for (const b of $("held").children) b.removeAttribute("aria-pressed");
  const changed = name !== frame;
  frame = name;
  selected = target;
  if (changed) display.load(kit.blobs.get(frame));
  else if (target) display.reveal(target.uv);
  present();
  const track = $("strip"),
    b = track.children[kit.order.indexOf(frame)];
  const origin = b.offsetLeft;
  if (origin < track.scrollLeft || origin + b.offsetWidth > track.scrollLeft + track.clientWidth)
    track.scrollLeft = origin - (track.clientWidth - b.offsetWidth) / 2;
}
function relative(delta) {
  if (kit) showFrame(kit.order[kit.order.indexOf(frame) + delta]);
}
function setOptions(prefer) {
  const used = new Set(groups.flatMap((g) => Object.values(marks[g]).flatMap((e) => Object.keys(e))));
  const names = [...new Set([...used, ...labels.keys(), ...edges])].slice(0, 12);
  edges = names;
  $("edge").replaceChildren(...names.map((name) => new Option(label(name), name)));
  if (names.includes(prefer)) $("edge").value = prefer;
}
function readerMode(reading) {
  $("result").hidden = !reading;
  $("editing").hidden = reading;
  $("review-actions").hidden = !reading;
  $("mark-actions").hidden = reading;
  $("shift-tag").hidden = !reading;
  $("topic").textContent = reading ? "核验预览" : "标记原图";
  if (!reading) {
    report = null;
    view = {};
  }
  $("side").scrollTop = 0;
  display.update();
  present();
}
function replaceAll(doc) {
  marks = doc;
  saved = JSON.stringify(marks);
  edges = [];
  past = [];
  future = [];
  selected = null;
  revision++;
  setOptions();
  readerMode(false);
  notify();
}
function snapshot() {
  return { frame, selected, marks: structuredClone(marks), edge: $("edge").value };
}
function restore(from, to) {
  if (report || !from.length || loading) return;
  to.push(snapshot());
  const state = from.pop();
  marks = state.marks;
  revision++;
  setOptions(state.edge);
  showFrame(state.frame, state.selected);
  notify();
}
function mutate(change) {
  if (report || loading) return;
  past.push(snapshot());
  if (past.length > 80) past.shift();
  future = [];
  revision++;
  change();
  notify();
  present();
}
function duplicate(uv, skip = null) {
  const found = points().some((p) => !equal(p, skip) && p.uv[0] === uv[0] && p.uv[1] === uv[1]);
  if (found) notify("本帧已使用此像素，请选择其他位置。", true);
  return found;
}
function add(uv) {
  if (total(marks) >= 192) {
    notify("本次已标记 192 个点，请先保存。", true);
    return;
  }
  if (duplicate(uv)) return;
  mutate(() => {
    const edge = $("edge").value;
    if (!Object.hasOwn(here(), edge)) here()[edge] = [];
    selected = { edge, index: here()[edge].push(uv) - 1, uv };
  });
}
function move(item, uv) {
  if (!item || duplicate(uv, item)) return;
  if (item.uv[0] === uv[0] && item.uv[1] === uv[1]) return;
  mutate(() => {
    here()[item.edge][item.index] = uv;
    selected = { ...item, uv };
  });
}
function remove() {
  if (selected)
    mutate(() => {
      here()[selected.edge].splice(selected.index, 1);
      if (!here()[selected.edge].length) delete here()[selected.edge];
      selected = null;
    });
}
function updateUV() {
  if (!selected) return;
  const uv = [$("u").valueAsNumber, $("v").valueAsNumber];
  if (uv.every((n, i) => Number.isFinite(n) && n >= 0 && n < active().size[i])) {
    move(selected, uv);
    display.reveal(selected.uv);
  } else notify("坐标超出原图。", true);
  present();
}
function paintStrip() {
  const strip = $("strip");
  strip.replaceChildren();
  for (const name of kit.order) {
    const f = kit.info.frames[name];
    const button = text("button");
    button.dataset.frame = name;
    button.dataset.group = f.group;
    button.title = (f.group === "fit" ? "拟合 · " : "留出 · ") + name;
    button.setAttribute("aria-label", button.title);
    button.append(kit.thumbs.get(name), text("span", name), text("small"));
    button.onclick = () => showFrame(name);
    strip.append(button);
  }
}
async function openKit(file) {
  if (loading || !(await mayReplace())) return;
  loading = true;
  controls();
  try {
    if (!file) {
      notify("正在打开合成示例…");
      const res = await fetch(url("/api/road/mark-example", world));
      assert(res.ok, "合成示例未安装，请选择本机图像包。");
      file = await res.blob();
    }
    const imported = await readKit(file, world, storedEntries, (n, max) =>
      notify("正在核对原图 " + (n + 1) + " / " + max),
    );
    kit = imported;
    frame = kit.order[0];
    $("intro").hidden = true;
    $("layout").hidden = false;
    $("provenance").textContent = "相机与原图 SHA-256 · " + kit.info.camera_sha256;
    paintStrip();
    display.load(kit.blobs.get(frame));
    replaceAll(kit.marks);
    $("strip").scrollLeft = 0;
  } catch (e) {
    notify(e.message, true);
  } finally {
    loading = false;
    controls();
  }
}
async function importMarks(file) {
  if (!file || loading || !kit || !(await mayReplace())) return;
  try {
    assert(file.size < 65536, "标注 JSON 过大。");
    const raw = JSON.parse(await file.text());
    const next = loadMarks(raw, kit.info, kit.order);
    replaceAll(next);
    showFrame(kit.order.find((f) => Object.values(next[kit.info.frames[f].group][f]).some((v) => v.length)) || frame);
  } catch (e) {
    notify(e.message, true);
  }
}
function showRun() {
  const match = runs.find((v) => v.id === $("run").value);
  $("run-description").textContent = match
    ? (match.inputs.path === "route" ? "沿轨迹" : "沿航向") + " · " + match.inputs.offset_m + " m"
    : "可先在新页运行切入对照，再刷新。";
}
function catalog(data) {
  const key = $("run").value;
  runs = (data.recent || []).filter(
    (item) => item.kind === "local" && item.world === world.id && item.version === world.version,
  );
  $("run").replaceChildren(
    new Option("只核验标线", ""),
    ...runs.map((v) => new Option(v.name + " · " + v.id.slice(0, 6), v.id)),
  );
  if (runs.some((v) => v.id === key)) $("run").value = key;
  showRun();
}
async function calculate() {
  if (checking || !marks || !total(marks)) return;
  checking = true;
  controls();
  const rev = revision,
    run = $("run").value;
  try {
    const body = { frames: kit.frames, marks, ...(run ? { run } : {}) };
    assert(new TextEncoder().encode(JSON.stringify(body)).length <= 65536, "标注与相机记录超过 64 KiB，请缩小帧组。");
    const result = await json(url("/api/road/mark-preview", world), body);
    if (rev !== revision || run !== $("run").value) {
      notify("标注或轨迹已更新，请重新核验。");
      return;
    }
    assert(
      result.version === world.version && result.world === world.id && result.camera_sha256 === marks.camera_sha256,
      "版本或帧组已变化。",
    );
    notify();
    report = result;
    readerMode(true);
    showResults(
      world,
      result,
      (s) => {
        const rows = marks[s.group][s.frame][s.edge];
        const index = rows.findIndex((p) => p[0] === s.uv[0] && p[1] === s.uv[1]);
        showFrame(s.frame, { edge: s.edge, index, uv: s.uv });
      },
      (state) => {
        view = state;
        display.paint();
      },
    );
    const f = kit.order.find(
      (f) => kit.frames[f].group === "check" && Object.values(marks.check[f]).some((v) => v.length),
    );
    if (f) showFrame(f);
  } catch (e) {
    notify(e.message, true);
  } finally {
    checking = false;
    controls();
  }
}
function setup() {
  $("previous").onclick = () => relative(-1);
  $("next").onclick = () => relative(1);
  $("kit-open").onclick = $("pick").onclick = () => $("kit-file").click();
  $("sample").onclick = () => openKit();
  $("marks-open").onclick = () => $("marks-file").click();
  for (const [key, fn] of [
    ["kit-file", openKit],
    ["marks-file", importMarks],
  ]) {
    $(key).onchange = (e) => {
      const f = e.target.files[0];
      e.target.value = "";
      if (f) fn(f);
    };
  }
  $("marks-save").onclick = saveMarks;
  $("calculate").onclick = calculate;
  $("edit").onclick = () => readerMode(false);
  $("download").onclick = () => write({ ...report, marks }, "mark-preview");
  $("edge").onchange = () => select(null);
  $("remove").onclick = remove;
  $("u").onchange = $("v").onchange = updateUV;
  $("undo").onclick = () => restore(past, future);
  $("redo").onclick = () => restore(future, past);
  $("run").onchange = showRun;
  $("refresh").onclick = async () => {
    try {
      catalog(await json("/api/worlds"));
      notify(runs.length ? "可关联 " + runs.length + " 份完整对照。" : "当前版本还没有完整对照。");
    } catch (e) {
      notify(e.message, true);
    }
  };
  $("help").onclick = () => $("tips").showModal();
  $("tips").querySelector(".close").onclick = () => $("tips").close();
  $("new-edge").onclick = () => {
    $("line-name").value = "";
    $("line-error").textContent = "";
    $("new").showModal();
  };
  $("cancel-new").onclick = () => $("new").close();
  $("new").querySelector("form").onsubmit = (e) => {
    e.preventDefault();
    const name = $("line-name").value.trim();
    if (!fieldKey(name) || edges.includes(name) || edges.some((k) => label(k) === name)) {
      $("line-error").textContent = "请使用新的标线名称。";
      return;
    }
    if (edges.length >= 12) {
      $("line-error").textContent = "选项已满，请使用现有标线。";
      return;
    }
    edges.push(name);
    $("edge").add(new Option(name, name));
    $("edge").value = name;
    select(null);
    $("new").close();
  };
  document.addEventListener("keydown", (e) => {
    if (!marks || e.target.matches("input,select,textarea") || document.querySelector("dialog[open]")) return;
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      e.shiftKey ? restore(future, past) : restore(past, future);
    }
    if (e.key === "PageDown" || e.key === "PageUp") {
      e.preventDefault();
      relative(e.key === "PageDown" ? 1 : -1);
    }
  });
  window.onbeforeunload = (e) => {
    if (dirty()) {
      e.preventDefault();
      e.returnValue = "";
    }
  };
}
async function start() {
  setup();
  world = await RW.selected();
  $("world-name").textContent = friendly(world);
  $("source-world").textContent = friendly(world);
  document.title = friendly(world) + " · 原图标线";
  $("editor").href = url("/scenario-editor/", world);
  $("command").textContent =
    "python tools/prepare_marks.py --world assets/generated/worlds/" +
    world.id +
    " --rig path/to/rig.json --fit a,b --check c,d --out marks.zip";
  $("intro-text").textContent = "选择已分好拟合帧与留出帧的图像包。按原始像素标注，核验横向偏差，再与车辆轨迹比较。";
  $("sample").hidden = !world.mark_example;
  controls();
  catalog(await json("/api/worlds"));
  if (world.mark_example) await openKit();
}
start().catch((e) => {
  $("intro-text").textContent = e.message;
  notify(e.message, true);
});
