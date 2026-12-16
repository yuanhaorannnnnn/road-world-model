import { viewer, labels } from "./reconstruction-view.js";
import { contrast, descriptions } from "./fit-data.mjs";
import { scoreDomain } from "./score-domain.js";
const { byId: $, text, url, json, icon, friendly } = RW;
const api = "/api/reconstruction";
const plural = (n) => new Intl.NumberFormat("zh-CN").format(n);
const form = (id, name) => $(id).elements.namedItem(name);
const fmt = (n) => (typeof n === "number" ? n.toFixed(2) : "缺少支持");
const stage = viewer(warn);
const status = {
  ready: "已检查输入",
  running: "正在重建",
  stopping: "正在停止",
  paused: "已暂停",
  cancelled: "已取消",
  failed: "未完成",
  done: "已完成",
};
const phases = {
  road: "构建接触路面",
  photos: "投影标定照片",
  verify: "核对输入版本",
  rays: "采样空间射线",
  surface: "估计面元方向",
  fit: "优化高斯",
  export: "导出本地模型",
  check: "检查留出视角",
  bind: "创建驾驶与探索版本",
};
let config,
  worlds = [],
  chosen = null,
  active = null,
  training = null,
  poll,
  locked = false,
  sequence = 0;
function warn(message = "") {
  $("notice").hidden = !message;
  $("notice").querySelector("span").textContent = message;
}
function busy(value) {
  locked = Boolean(value);
  $("loading").hidden = !value;
  $("loading").textContent = value || "";
  for (const el of document.querySelectorAll(
    "#upload,#example,#bake,#new-fit,#refine,#register,#control,#new,#remove,#fit button",
  ))
    el.disabled = locked;
}
async function execute(label, fn) {
  if (locked) return;
  warn();
  busy(label);
  try {
    await fn();
  } catch (e) {
    warn(e.message || "操作未完成。");
  } finally {
    busy();
  }
}
function facts(id, list) {
  $(id).replaceChildren();
  for (const [k, v] of list) $(id).append(text("dt", k), text("dd", v));
}
function statusLine(job) {
  return job.storage ? (job.storage === "library" ? "已保存" : "本次可用") : status[job.state];
}
function showLibrary() {
  const enabled = worlds.filter((w) => w.available && w.photography && w.appearance_sha256);
  $("sources").replaceChildren();
  $("source-actions").hidden = !enabled.length;
  $("new-fit").hidden = !config.gpu;
  $("gpu-note").textContent = config.gpu
    ? "从标定照片训练新外观，保留原始路面。使用本机 " +
      (config.fit_runtime === "gsplat" ? "gsplat 渲染。" : "StreetCrafter 渲染。")
    : "当前服务没有 CUDA 训练环境。仍可导入采集并重建多视角纹理。";
  if (!enabled.length)
    $("start-note").textContent = "还没有附带标定照片的世界。先接入一个多相机采集包，或用点云创建道路。";
  for (const w of enabled) {
    const btn = document.createElement("button");
    btn.className = "source";
    btn.dataset.key = w.id;
    const image = new Image();
    image.src = url("/api/road/cover.jpg", w);
    image.alt = "";
    const info = text("div");
    info.append(
      text("b", friendly(w)),
      text("small", w.photography.sensors + " 台相机 · " + w.photography.images + " 张照片"),
    );
    btn.append(image, info);
    btn.insertAdjacentHTML("beforeend", icon("arrow"));
    btn.onclick = () => choose(w);
    $("sources").append(btn);
  }
  const priority = enabled.find((w) => w.id === RW.params.get("world"));
  if (priority && RW.params.has("version") && priority.version !== RW.params.get("version"))
    throw new Error("当前道路版本已更新，请从世界库重新打开。");
  choose(priority || enabled.find((w) => w.id === chosen?.id) || enabled[0] || worlds.find((w) => w.available));
}
function choose(w) {
  chosen = w;
  if (w) {
    $("backdrop").src = url("/api/road/cover.jpg", w);
    $("credit").textContent = "本地世界　" + friendly(w);
  } else {
    $("backdrop").removeAttribute("src");
    $("credit").textContent = "";
  }
  for (const b of $("sources").children) b.setAttribute("aria-pressed", String(w?.id === b.dataset.key));
}
function historyList() {
  $("tasks").disabled = !config.jobs.length;
  $("count").textContent = config.jobs.length;
  $("runs").replaceChildren();
  for (const entry of config.jobs) {
    const button = text("button", "", "job"),
      info = text("div");
    info.append(
      text("b", entry.title || "新采集包"),
      text(
        "small",
        (entry.kind === "train" ? "高斯训练" : "多视角重建") +
          " · " +
          statusLine(entry) +
          " · " +
          entry.job.slice(0, 6),
      ),
    );
    button.append(info);
    button.insertAdjacentHTML("beforeend", icon("arrow"));
    button.onclick = () => {
      $("history").close();
      execute("读取重建记录", async () => setJob(await json(api + "/" + entry.job)));
    };
    $("runs").append(button);
  }
}
async function refresh() {
  config = await json(api);
  if (config.mode === "off") throw new Error("此服务没有启用重建，请在本机通过 Studio 打开。");
  $("sample-link").hidden = $("example").hidden = !config.example;
  historyList();
}
function capture(job) {
  const m = job.inspection;
  $("input-kind").textContent =
    (m.synthetic ? "程序生成" : "本地采集") + " · " + (m.pixels / 1e6).toFixed(1) + " 百万像素";
  facts("summary", [
    ["地面参考线", m.length_m.toFixed(1) + " m"],
    ["静态点云", plural(m.points) + " 点"],
    ["照片", Object.keys(m.cameras).length + " 台相机 · " + m.train + " 张训练"],
    ["留出检查", m.checks ? m.checks + " 张" : "未提供"],
  ]);
  form("build", "title").value = m.synthetic ? "合成道路" : "实采道路";
  form("build", "id").value = "capture-" + job.job.slice(0, 8);
  form("build", "spawn_m").value = Math.min(10, Math.floor(m.length_m * 0.25));
  form("build", "spawn_m").max = Math.floor(10 * m.length_m - 1) / 10;
  const widths = m.views.filter((v) => v.split === "fit").map((v) => v.size[0]);
  form("build", "width").value = [1280, 960, 640, 384].find((n) => n <= Math.min(...widths) && n <= 640) || 384;
}
function working(job) {
  const training = job.kind === "train",
    p = job.progress;
  $("work-type").textContent = (training ? "高斯训练" : "多视角重建") + " · " + statusLine(job);
  $("work-title").textContent = job.title || "重建道路";
  const rows = training
    ? [
        ["输入世界", job.source],
        ["高斯预算", plural(job.recipe.primitives)],
        ["训练迭代", plural(job.recipe.steps) + " 步"],
      ]
    : [
        ["照片", job.inspection.train + " 张训练"],
        ["留出", job.inspection.checks + " 张"],
      ];
  facts("work-data", rows);
  $("phase").textContent = job.state === "running" ? phases[p?.phase] || "启动本地计算" : statusLine(job);
  $("fraction").textContent = p ? plural(p.current) + " / " + plural(p.total) : "";
  const meter = document.querySelector("progress");
  if (!p || p.current === 0) meter.removeAttribute("value");
  else meter.value = (100 * p.current) / p.total;
  const done = ["failed", "cancelled"].includes(job.state);
  meter.hidden = done;
  $("control").hidden =
    done ||
    job.state === "stopping" ||
    (training && job.state === "running" && !["rays", "fit", "surface"].includes(p?.phase));
  $("control").innerHTML =
    job.state === "paused"
      ? icon("play") + "继续训练"
      : training
        ? icon("pause") + "暂停训练"
        : icon("stop") + "停止构建";
  $("progress-help").textContent =
    job.problem ||
    (job.state === "paused"
      ? "进度已写入本次工作区。请在停止本地服务前继续。"
      : job.state === "cancelled"
        ? "没有加入世界库。"
        : "可返回世界库继续工作，从重建记录查看进度。");
}
function saveText() {
  $("save-note").textContent = $("save").checked
    ? active.result.attached_review
      ? "一并保存训练纹理、遮罩后的留出图和对照画面。"
      : "保存世界和训练纹理，留出图在本次服务结束时清理。"
    : "仅在本次服务中使用。停止服务后版本将被清理。";
}
function chart(summary, group) {
  $("scores").replaceChildren();
  const scores = Object.entries(summary.mae);
  const worst = Math.max(1, ...scores.map(([, score]) => score || 0));
  for (const [key, value] of scores) {
    const line = text("div", "", "score"),
      bar = text("i", "");
    bar.style.width = (value ? (100 * value) / worst : 0) + "%";
    line.append(text("span", labels[key]), bar, text("b", fmt(value)));
    $("scores").append(line);
  }
  $("score-note").textContent =
    (summary.pixels ? plural(summary.pixels) + " 个像素的平均颜色误差，越低越好。" : "所选范围没有可比较的像素。") +
    descriptions[group];
}
function outcome(job) {
  const r = job.result,
    neural = r.renderer === "layered";
  const w = { id: r.world, version: r.version };
  $("result-type").textContent = neural
    ? "高斯分层重建 · " + plural(r.primitives) + " 个高斯"
    : "多视角纹理 · " + r.source.views + " 张照片";
  $("result-name").textContent = r.title;
  $("version").textContent = r.world + "　/　" + r.version.slice(0, 12);
  $("scope").textContent = r.checks ? r.checks + " 个视角" : "无独立留出";
  $("domain").hidden = !r.checks;
  $("scores").hidden = !r.checks;
  $("contrast").textContent = "";
  if (r.checks) {
    const scopes = r.comparison.domains;
    scoreDomain($("domain"), (key) => chart(scopes[key], key));
    const tradeoff = contrast(scopes.static.mae, scopes.common.mae);
    $("contrast").textContent = tradeoff + "留出照片用于核对画面，路面几何仍需独立测量。";
  } else {
    $("score-note").textContent = "这里显示参与重建的图像，不能据此判断换视角后的精度。";
  }
  $("download").href = api + "/" + job.job + "/report";
  $("publish").hidden = !!job.storage;
  $("registered").hidden = !job.storage;
  $("save").parentElement.hidden = config.mode !== "library";
  $("save").checked = false;
  saveText();
  $("storage").textContent = job.storage === "library" ? "已保存到本机世界库" : "本次工作区内可用";
  $("drive").href = url("/drive.html", w, { view: "chase" });
  $("editor").href = url("/scenario-editor/", w);
  $("space").href = url("/preview/", w);
  $("review").hidden = !r.attached_review;
  $("review").href = url("/fit-review.html", w);
  $("refine").hidden = neural || !config.gpu;
  $("no-cuda").textContent = !neural && !config.gpu ? "当前环境可驾驶和检查纹理，训练高斯需要本地 CUDA 组件。" : "";
}
function setJob(next) {
  clearTimeout(poll);
  const current = ++sequence;
  active = next || null;
  const screen = active?.state === "ready" ? "capture" : active?.result ? "outcome" : active ? "working" : "start";
  for (const key of ["start", "capture", "working", "outcome"]) $(key).hidden = key !== screen;
  $("new").hidden = screen === "start";
  $("remove").hidden = !active || !!active.storage || ["running", "stopping"].includes(active.state);
  $("small-intro").hidden = screen !== "start";
  const path = new URL(location.href);
  if (active) path.searchParams.set("job", active.job);
  else path.searchParams.delete("job");
  history.replaceState(null, "", path);
  if (screen === "working") {
    working(active);
    if (["running", "stopping"].includes(active.state))
      poll = setTimeout(async () => {
        try {
          const data = await json(api + "/" + active.job);
          if (current !== sequence) return;
          setJob(data);
          if (!["running", "stopping"].includes(data.state)) await refresh();
        } catch (e) {
          warn(e.message);
        }
      }, 700);
  }
  if (screen === "capture") capture(active);
  if (screen === "outcome") outcome(active);
  stage.show(active);
  const cover = screen === "working" && !active.inspection;
  const target = document.querySelector(".welcome-text");
  target.hidden = cover;
  if (cover) {
    const src = worlds.find((w) => w.id === active.source);
    if (src) choose(src);
    else if (active.parent) {
      $("backdrop").src = api + "/" + active.parent + "/sample/0/texture";
      $("credit").textContent = "源世界　" + active.source;
    }
  }
  if (!active) showLibrary();
}
async function upload(file) {
  if (!file) return;
  if (!file.size || file.size > config.limit) throw new Error("请选择 256 MiB 以内的采集 ZIP。");
  const bytes = await file.arrayBuffer();
  const digest = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)), (v) =>
    v.toString(16).padStart(2, "0"),
  ).join("");
  const response = await fetch(api + "/inspect", {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream", "X-Roadworld-Digest": digest },
    body: bytes,
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "采集包读取失败");
  await refresh();
  setJob(result);
}
function askFit(source) {
  training = source;
  $("review-option").hidden = $("review-note").hidden = !(source.parent && source.checks);
  $("attach-review").checked = false;
  $("fit-source").textContent = source.title + " · " + source.world + " · " + source.version.slice(0, 10);
  form("fit", "title").value = Array.from(source.title).slice(0, 56).join("") + " · 高斯";
  const slug =
    source.world
      .toLowerCase()
      .replace(/[^a-z0-9_-]/g, "-")
      .slice(0, 45)
      .replace(/^[-_]+/, "") || "road";
  form("fit", "id").value = slug + "-gs-" + crypto.randomUUID().slice(0, 6);
  form("fit", "profile").onchange();
  $("train-dialog").showModal();
}
form("fit", "profile").onchange = () => {
  const recipe = config.profiles[form("fit", "profile").value];
  $("budget").textContent =
    plural(recipe.primitives) +
    " 个高斯上限 · " +
    plural(recipe.steps) +
    " 步 · 图宽至多 " +
    recipe.width +
    " px。仅用本机 GPU，保留源世界。";
};
$("fit").onsubmit = (e) => {
  e.preventDefault();
  $("train-dialog").close();
  execute("准备训练", async () => {
    const { world, version, parent } = training;
    const job = await json(api + "/train", {
      world,
      version,
      parent,
      attach_review: $("attach-review").checked,
      ...Object.fromEntries(new FormData($("fit"))),
    });
    await refresh();
    setJob(job);
  });
};
$("build").onsubmit = (e) => {
  e.preventDefault();
  execute("启动重建", async () => {
    const data = Object.fromEntries(new FormData($("build")));
    for (const k of ["width", "radius_m", "spawn_m"]) data[k] = Number(data[k]);
    data.follow_route = !!data.follow_route;
    const job = await json(api + "/" + active.job + "/build", data);
    await refresh();
    setJob(job);
  });
};
$("save").onchange = saveText;
$("register").onclick = () =>
  execute("核验相机、扫描与车辆起点", async () => {
    const job = await json(api + "/" + active.job + "/register", {
      version: active.result.version,
      persist: $("save").checked,
    });
    try {
      localStorage.setItem("roadworld.library.selected", active.result.world);
    } catch {}
    worlds = (await json("/api/worlds")).worlds;
    await refresh();
    setJob(job);
  });
$("control").onclick = () =>
  execute("同步任务状态", async () => {
    const next = await json(api + "/" + active.job + "/" + (active.state === "paused" ? "resume" : "stop"), {});
    setJob(next);
  });
$("new-fit").onclick = () => chosen && askFit({ world: chosen.id, title: friendly(chosen), version: chosen.version });
$("refine").onclick = () => askFit({ ...active.result, parent: active.job });
$("tasks").onclick = () =>
  execute("读取任务", async () => {
    await refresh();
    $("history").showModal();
  });
$("upload").onclick = () => $("file").click();
$("example").onclick = () =>
  execute("读取合成采集包", async () => {
    const r = await fetch(api + "/example.zip");
    if (!r.ok) throw new Error("合成采集包未安装。可使用自己的采集包。");
    await upload(await r.blob());
  });
$("file").onchange = (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  execute("检查照片、位姿与点云", () => upload(f));
};
$("new").onclick = () => {
  warn();
  setJob(null);
};
$("remove").onclick = () => {
  if (!confirm("清除此草稿、输入和重建记录？已保存世界不受影响。")) return;
  execute("清理本次草稿", async () => {
    const res = await fetch(api + "/" + active.job, { method: "DELETE" });
    if (!res.ok) throw new Error((await res.json()).error);
    await refresh();
    setJob(null);
  });
};
$("format").onclick = $("help").onclick = () => $("input-format").showModal();
for (const btn of document.querySelectorAll("dialog .close")) btn.onclick = () => btn.closest("dialog").close();
$("notice").querySelector("button").onclick = () => warn();
const studio = document.querySelector(".studio");
window.addEventListener("dragover", (e) => {
  e.preventDefault();
  if (!active) studio.classList.add("dropping");
});
window.addEventListener("dragleave", () => studio.classList.remove("dropping"));
window.addEventListener("drop", (e) => {
  e.preventDefault();
  studio.classList.remove("dropping");
  if (active || !config) return;
  execute("检查采集文件", () => upload(e.dataTransfer.files[0]));
});
execute("打开本机工作区", async () => {
  const catalog = await json("/api/worlds");
  worlds = catalog.worlds;
  await refresh();
  const key = RW.params.get("job");
  const entry = key && config.jobs.find((j) => j.job === key);
  setJob(entry ? await json(api + "/" + entry.job) : null);
  if (key && !entry) warn("原草稿已清理，可从世界库打开保留的版本。");
});
