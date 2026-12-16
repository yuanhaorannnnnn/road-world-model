import {
  models,
  layers,
  calibrated,
  pixels,
  rgbError,
  domains,
  descriptions,
  count,
  included,
  colorScore,
  contrast,
} from "./fit-data.mjs";
import { scoreDomain } from "./score-domain.js";
const { byId: $, url, text, json, friendly, save } = RW;
const put = (id, msg) => ($(id).textContent = msg);
const photo = $("photo"),
  ctx = photo.getContext("2d", { alpha: false });
const fmt = (v) => (Number.isFinite(v) ? v.toFixed(2) : "—");
const uniq = (rows, key) => new Set(rows.map((v) => v[key])).size;
let world,
  doc,
  current = 0,
  output,
  data,
  split = 0.5,
  mode = "split",
  group = "static",
  role = "layered",
  abort;
const buttons = [...document.querySelectorAll("[data-mode]")];
function fit() {
  const w = $("stage").clientWidth,
    h = $("stage").clientHeight;
  const scale = Math.min(w / photo.width, h / photo.height);
  $("frame").style.width = photo.width * scale + "px";
  $("frame").style.height = photo.height * scale + "px";
}
function inspect(x, y) {
  if (!data) return;
  const i = (y * photo.width + x) * 4,
    s = data.sources[i];
  const detail =
    mode === "blend"
      ? "高斯权重 " +
        Math.round((100 * data.sources[i + 1]) / 255) +
        "% · 插值 " +
        Math.round((100 * data.sources[i + 2]) / 255) +
        "%"
      : s === 1
        ? included(data, i, role === "shifted" ? "pair" : group)
          ? "误差 " + fmt(rgbError(data.reference, data[role], i) / 3)
          : "静态 · 不在选定范围"
        : s === 2
          ? "天空 · 不计入静态误差"
          : "遮罩 · 不计入静态误差";
  put("position", x + ", " + y + "　" + detail);
}
function draw() {
  if (!data) return;
  photo.dataset.mode = mode;
  pixels(data, output.data, mode, role, split, photo.width, group);
  ctx.putImageData(output, 0, 0);
  $("divider").hidden = $("left").hidden = $("slide").hidden = mode !== "split";
  $("legend").hidden = mode === "split";
  $("divider").style.left = split * 100 + "%";
  $("split").value = split * 1000;
  put(
    "right",
    mode === "blend"
      ? "高斯融合 · 颜色来源"
      : models[role] + (mode === "difference" ? " · " + (role === "shifted" ? "两机位交集" : domains[group]) : ""),
  );
  for (const b of buttons) b.setAttribute("aria-pressed", String(mode === b.dataset.mode));
  for (const b of document.querySelectorAll("[data-model]"))
    b.setAttribute("aria-pressed", String((mode === "blend" ? "layered" : role) === b.dataset.model));
  const map = $("legend");
  map.replaceChildren();
  if (mode === "difference")
    map.append(text("span", "0"), text("i", "", "gradient"), text("span", "≥ 64"), text("span", "灰色未计入"));
  else if (mode === "blend")
    for (const [name, color] of [
      ["高斯", "#2869fb"],
      ["纹理引导", "#8ce0c3"],
      ["插值", "#b66ddc"],
    ]) {
      const marker = text("i");
      marker.style.background = color;
      map.append(marker, text("span", name));
    }
  inspect(Math.min(photo.width - 1, Math.floor(split * photo.width)), Math.floor(photo.height / 2));
}
function seek(v) {
  split = Math.min(1, Math.max(0, v));
  draw();
}
function pointer(e) {
  if (!data) return;
  const b = photo.getBoundingClientRect();
  if (mode === "split" && photo.hasPointerCapture(e.pointerId)) seek((e.clientX - b.x) / b.width);
  const x = Math.max(0, Math.min(photo.width - 1, Math.floor(((e.clientX - b.x) / b.width) * photo.width)));
  const y = Math.max(0, Math.min(photo.height - 1, Math.floor(((e.clientY - b.y) / b.height) * photo.height)));
  inspect(x, y);
}
photo.onpointerdown = (e) => {
  if (e.isPrimary && e.button === 0) {
    photo.setPointerCapture(e.pointerId);
    pointer(e);
  }
};
photo.onpointermove = pointer;
$("split").oninput = (e) => seek(e.target.value / 1000);
$("reset").onclick = () => seek(0.5);
for (const b of buttons)
  b.onclick = () => {
    mode = b.dataset.mode;
    draw();
  };
new ResizeObserver(fit).observe($("stage"));
function showScores() {
  const row = doc.views[current];
  $("models").replaceChildren();
  const n = count(row, group);
  put("range-note", (n ? "本张 " + n.toLocaleString() + " 个像素。" : "本张在此范围没有样本。") + descriptions[group]);
  const quality = (field) =>
    Object.fromEntries(["texture", "layered"].map((k) => [k, colorScore(doc.total, k, field)]));
  put("contrast", contrast(quality("static"), quality("common")));
  for (const [k, label] of Object.entries(models)) {
    const btn = k === "shifted" ? $("shift") : text("button", "", "score");
    const field = k === "shifted" ? "pair" : group;
    btn.replaceChildren(
      text("span", label),
      text("span", fmt(colorScore(row, k, field))),
      text("span", fmt(colorScore(doc.total, k, field))),
    );
    btn.dataset.model = k;
    btn.onclick = () => {
      role = k;
      if (mode === "blend") mode = "split";
      draw();
    };
    if (k !== "shifted") $("models").append(btn);
  }
  const a = row.scores.gaussian.pair.mae,
    b = row.scores.shifted.pair.mae;
  put(
    "finding",
    row.pair
      ? "本张在两种机位都可见的 " +
          row.pair.toLocaleString() +
          " 个静态像素上，原位 " +
          fmt(a) +
          "，错位 " +
          fmt(b) +
          "。" +
          (b <= a ? "错位没有增加误差。" : "")
      : "本张没有共同可见的静态像素。",
  );
  const host = $("details");
  host.replaceChildren();
  for (const [key, value] of [
    ["图像编号", row.frame],
    ["采集时刻编号", row.capture],
    ["相机", row.camera],
    ["静态像素", row.static.toLocaleString()],
    ["共同可见", row.common.toLocaleString()],
    ["其余静态", count(row, "other").toLocaleString()],
    ["排除天空", row.sky.toLocaleString()],
    ["遮罩排除", row.masked.toLocaleString()],
    ["背景高斯", world.gaussian_binding.background_count.toLocaleString()],
    ["原路面版本", doc.source_version],
    ["权重摘要", doc.checkpoint_sha256],
    ["原始核验数组摘要", row.archive_sha256],
    ["画面对照摘要", row.plate_sha256],
  ])
    host.append(text("dt", key), text("dd", value));
}
async function select(i) {
  current = i;
  abort?.abort();
  const ctl = (abort = new AbortController());
  const row = doc.views[i];
  data = null;
  $("image").value = String(i);
  $("prev").disabled = !i;
  $("next").disabled = i === doc.views.length - 1;
  $("pending").hidden = false;
  put("pending", "核对图像与像素误差…");
  $("frame").style.visibility = "hidden";
  $("position").textContent = "";
  $("scores").inert = $("shift").disabled = true;
  for (const [j, b] of [...$("strip").children].entries()) b.setAttribute("aria-pressed", String(i === j));
  const thumb = $("strip").children[i];
  if (thumb) $("strip").scrollLeft = thumb.offsetLeft - $("strip").offsetLeft - 15;
  showScores();
  try {
    const file = await fetch(url("/api/road/fit-review", world, { frame: i }), { signal: ctl.signal });
    if (!file.ok) throw Error((await file.json()).error);
    const raw = await file.arrayBuffer();
    const digest = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", raw)), (b) =>
      b.toString(16).padStart(2, "0"),
    ).join("");
    if (digest !== row.plate_sha256) throw Error("图像摘要与核验记录不一致。");
    const target = await createImageBitmap(new Blob([raw], { type: "image/png" }), { colorSpaceConversion: "none" });
    try {
      if (ctl.signal.aborted) return;
      const [w, h] = row.size;
      if (target.width !== 2 * w || target.height !== 4 * h) throw Error("核验图尺寸错误。");
      const temp = document.createElement("canvas");
      temp.width = w;
      temp.height = h;
      const c = temp.getContext("2d", { willReadFrequently: true, alpha: false }),
        all = {};
      layers.forEach((name, j) => {
        c.drawImage(target, (j % 2) * w, Math.floor(j / 2) * h, w, h, 0, 0, w, h);
        all[name] = c.getImageData(0, 0, w, h).data;
      });
      calibrated(all, row);
      photo.width = w;
      photo.height = h;
      data = all;
      output = ctx.createImageData(w, h);
      $("frame").style.visibility = "";
      fit();
      draw();
      $("pending").hidden = true;
      $("scores").inert = $("shift").disabled = false;
    } finally {
      target.close();
    }
  } catch (e) {
    if (!ctl.signal.aborted) put("pending", e.message);
  }
}
async function start() {
  world = await RW.selected();
  $("world").href = url("/index.html", world);
  put("world", friendly(world));
  $("explore").href = url("/preview/", world);
  $("drive").href = url("/drive.html", world, { view: "chase" });
  doc = await json(url("/api/road/fit-review", world));
  if (
    doc.schema !== "roadworld.fit-review.v1" ||
    doc.source_version !== world.gaussian_binding?.parent_version ||
    doc.views.length !== world.fit_checks
  )
    throw Error("道路与核验版本不匹配。");
  put("heading", world.synthetic ? "合成画面核验" : "实拍画面核验");
  put(
    "extent",
    doc.views.length +
      " 张留出图 · " +
      uniq(doc.views, "capture") +
      (world.synthetic ? " 个虚拟机位" : " 个采集时刻") +
      " · " +
      uniq(doc.views, "camera") +
      " 台相机",
  );
  put(
    "origin",
    world.synthetic
      ? "参考图由同一场景的虚拟相机生成，只检验合成条件下的成像。"
      : "这些照片未参与外观拟合。黑色遮罩、天空不计入静态误差。照片来自同一次采集，不能代替独立道路测量。",
  );
  put(
    "shift-note",
    "把相机向" +
      (doc.shift_left_m > 0 ? "左" : "右") +
      "平移 " +
      Math.abs(doc.shift_left_m) +
      " m，仍与原图比较。只计算两种机位都可见的静态像素。",
  );
  const renderer = {
    "roadworld.cpu-gaussian.v1": "CPU",
    "roadworld.gsplat.v1": "gsplat",
    streetcrafter: "StreetCrafter",
  }[doc.backend];
  if (renderer) $("origin").append(text("span", " 本页使用归档的 " + renderer + " 画面。"));
  $("download").onclick = () =>
    save(new Blob([JSON.stringify(doc, null, 2)], { type: "application/json" }), "fit-review.json");
  for (const [i, row] of doc.views.entries()) {
    const label = world.synthetic ? row.frame : "时刻 " + row.capture + " · 相机 " + row.camera;
    $("image").add(new Option(label + (world.synthetic ? " · " + row.group : ""), String(i)));
    const b = text("button");
    b.append(text("b", label), text("span"));
    b.onclick = () => select(i);
    $("strip").append(b);
  }
  scoreDomain($("domain"), (value) => {
    group = value;
    if (role === "shifted") role = "gaussian";
    for (const [i, button] of [...$("strip").children].entries()) {
      button.lastElementChild.textContent = "融合 " + fmt(colorScore(doc.views[i], "layered", group));
    }
    if (data) {
      showScores();
      draw();
    }
  });
  $("image").onchange = (e) => select(Number(e.target.value));
  $("prev").onclick = () => select(current - 1);
  $("next").onclick = () => select(current + 1);
  $("notice").hidden = true;
  $("workspace").hidden = false;
  await select(0);
}
start().catch((e) => put("notice", e.message));
