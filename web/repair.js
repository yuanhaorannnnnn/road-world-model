import { archive, MAX_ARCHIVE, verifyPixels } from "./repair-data.mjs";
import { scores, sample, identity, atlas, colors } from "./repair-evidence.js";

const { byId: $, text } = RW;
const all = (sel) => Array.from(document.querySelectorAll(sel));
const ctx = $("photo").getContext("2d", { alpha: false });
const buffer = document.createElement("canvas"),
  paint = buffer.getContext("2d", { willReadFrequently: true });
const tint = document.createElement("canvas");
const demos = { bridge: "海湾廊桥", vehicle: "紧凑型车" };
const captions = { input: "遮挡输入", reference: "留出图", projected: "原投影", before: "修复前", shifted: "错位对照" };
const explanation = {
  none: "拖动分界线对照，点击画面查看像素依据。",
  support: "从其他视角取色的区域",
  risk: "风险标记",
  context: "依赖扩展几何的来源",
  changed: "前景与改色像素",
};
let current,
  viewIndex,
  bitmap,
  left,
  point,
  token = 0,
  ticket = 0,
  tab = "scores";
const view = () => current.meta.views[viewIndex];
function notice(s = "") {
  $("message").hidden = !s;
  $("message").textContent = s;
}
function fail(e) {
  notice(
    e instanceof RangeError || e instanceof TypeError || e instanceof SyntaxError
      ? "文件格式不完整。请使用重新导出的复核 ZIP。"
      : e.message,
  );
}
function section(name) {
  if (!current) return;
  tab = name;
  for (const b of all("[data-section]")) {
    b.setAttribute("aria-pressed", String(b.dataset.section === name));
    $(b.dataset.section).hidden = b.dataset.section !== name;
  }
  $("crosshair").hidden = name !== "sample";
  document.querySelector("aside").scrollTop = 0;
}
function inspect() {
  const v = view();
  $("crosshair").style.left = ((point.x + 0.5) / v.width) * 100 + "%";
  $("crosshair").style.top = ((point.y + 0.5) / v.height) * 100 + "%";
  sample(current, v, bitmap, point, left);
}
function resize() {
  if (!current) return;
  const v = view(),
    host = $("studio");
  const scale = Math.min(host.clientWidth / v.width, host.clientHeight / v.height);
  $("optic").style.width = Math.floor(v.width * scale) + "px";
  $("optic").style.height = Math.floor(v.height * scale) + "px";
}
function draw() {
  if (!current || !bitmap) return;
  const { width: w, height: h } = view(),
    cut = Number($("wipe").value) / 1000;
  const start = current.meta.columns.indexOf(left) * w;
  ctx.drawImage(bitmap, w, 0, w, h, 0, 0, w, h);
  if (cut > 0) {
    const split = Math.round(w * cut);
    ctx.drawImage(bitmap, start, 0, split, h, 0, 0, split, h);
  }
  if ($("overlay").value !== "none") ctx.drawImage(tint, 0, 0);
  $("optic").style.setProperty("--x", cut * 100 + "%");
  $("lhs").hidden = cut < 0.19;
  $("rhs").hidden = cut > 0.81;
  $("wipe").setAttribute("aria-valuetext", captions[left] + " " + Math.round(cut * 100) + "%");
}
function compare(name) {
  left = name;
  $("lhs").textContent = captions[name];
  for (const b of $("pairs").children) b.setAttribute("aria-pressed", String(b.dataset.pair === name));
  inspect();
  draw();
}
function overlay() {
  const what = $("overlay").value,
    leg = $("legend");
  leg.replaceChildren();
  if (what === "none") {
    leg.textContent = explanation.none;
    draw();
    return;
  }
  const { width: w, height: h, plane } = view(),
    data = current.files.get(plane);
  tint.width = w;
  tint.height = h;
  const layer = tint.getContext("2d"),
    pixels = layer.createImageData(w, h);
  const ramps = {
    support: [
      ["可评分", colors.good],
      ["无静态真值", colors.unknown],
      ["缺少来源", colors.missing],
    ],
    risk: [
      ["颜色分歧", "#fa765d"],
      ["单次采集", colors.unknown],
      ["其他标记", "#9f8bfa"],
    ],
    context: [["来源使用了扩展几何", "#f48f3b"]],
    changed: [
      ["颜色变化", "#18c8a4"],
      ["其余有效前景", colors.good],
      ["无效区域", colors.missing],
    ],
  };
  const tintValues = ramps[what].map(([name, color]) => {
    const t = text("span", name),
      i = text("i");
    i.style.setProperty("--tint", color);
    t.prepend(i);
    leg.append(t);
    return [1, 3, 5].map((k) => parseInt(color.slice(k, k + 2), 16));
  });
  leg.append(text("span", "按候选统计"));
  for (let i = 0; i < data.length; i += 4) {
    const state = data[i],
      flag = data[i + 1];
    const key =
      what === "support"
        ? [null, 2, 0, 1][state]
        : what === "risk"
          ? flag & 2
            ? 0
            : flag & 1
              ? 1
              : flag
                ? 2
                : null
          : what === "context"
            ? data[i + 3]
              ? 0
              : null
            : !state
              ? 2
              : data[i + 2]
                ? 0
                : flag
                  ? 1
                  : null;
    if (key == null) continue;
    pixels.data.set(tintValues[key], i);
    pixels.data[i + 3] = 119;
  }
  layer.putImageData(pixels, 0, 0);
  draw();
}
function thumbnail(to, image, v) {
  to.width = 144;
  to.height = 96;
  const g = to.getContext("2d"),
    scale = Math.min(to.width / v.width, to.height / v.height);
  const w = v.width * scale,
    h = v.height * scale;
  g.drawImage(image, v.width, 0, v.width, v.height, (144 - w) / 2, (96 - h) / 2, w, h);
}
const decode = (data, options = {}) =>
  createImageBitmap(new Blob([data], { type: "image/png" }), { colorSpaceConversion: "none", ...options });
async function film(record) {
  const host = $("film");
  host.replaceChildren();
  const items = record.meta.views.map((v, i) => {
    const b = text("button"),
      name = text("span"),
      canvas = text("canvas");
    name.append(text("b", v.frame), text("small", "相机 " + v.camera_id));
    b.type = "button";
    b.dataset.i = i;
    b.onclick = () => openView(record, i).catch(fail);
    b.title = "机位 " + v.frame;
    b.append(canvas, name);
    host.append(b);
    return { canvas, v };
  });
  for (const { canvas, v } of items) {
    if (record !== current) return;
    const bmp = await decode(record.files.get(v.image), {
      resizeWidth: 144 * record.meta.columns.length,
      resizeHeight: 96,
    });
    thumbnail(canvas, bmp, { width: 144, height: 96 });
    bmp.close();
  }
}
function setup(record, demo) {
  const m = record.meta,
    actor = m.kind === "actor";
  const models = new Map([["saloon", "轿车"], ["estate", "旅行车"], ["van", "厢式车"], ["compact", "紧凑型车"]]);
  const name = demos[demo] || (actor ? models.get(m.name) : null) || m.name;
  document.title = name + " · 修复复核";
  $("title").textContent = name + " · " + (actor ? "车辆外观" : "静态遮挡");
  $("rhs").textContent = m.diagnostic ? "诊断预览" : "修复候选";
  $("scope").value = "one";
  $("wipe").value = 490;
  $("identity").open = false;
  for (const b of all("[data-demo]")) b.setAttribute("aria-pressed", String(b.dataset.demo === demo));
  $("pairs").replaceChildren();
  for (const name of m.columns.filter((k) => k !== "repair")) {
    const b = text("button", captions[name]);
    b.type = "button";
    b.dataset.pair = name;
    b.onclick = () => compare(name);
    $("pairs").append(b);
  }
  $("overlay").replaceChildren(new Option("不叠加图层", "none"));
  for (const key of actor ? ["changed"] : ["support", "risk", "context"])
    $("overlay").add(
      new Option({ support: "取色覆盖", risk: "风险标记", context: "扩展几何", changed: "改色位置" }[key], key),
    );
  $("record").max = Math.max(1, m.atlas?.changed || 0);
  $("record").value = 1;
  $("atlas-tab").hidden = !actor;
  $("work").hidden = false;
  film(record).catch((e) => {
    if (record === current) fail(e);
  });
  identity(record);
  atlas(record);
  section("scores");
  left = m.columns[0];
}
function initialPoint(m, v, plane) {
  const x = Math.floor(v.width * 0.54),
    y = Math.floor(v.height * 0.61);
  let best = { x, y },
    dist = Infinity;
  const actor = m.kind === "actor";
  for (let p = 0; p < plane.length; p += 4) {
    if (actor ? !plane[p + 2] : plane[p] !== 2) continue;
    const u = (p / 4) % v.width,
      k = Math.floor(p / 4 / v.width);
    const d = (x - u) ** 2 + (y - k) ** 2;
    if (d < dist) {
      best = { x: u, y: k };
      dist = d;
    }
  }
  return best;
}
async function openView(record, i, demo) {
  if (i < 0 || i >= record.meta.views.length) return;
  const id = ++ticket,
    m = record.meta,
    v = m.views[i],
    w = v.width,
    h = v.height,
    plane = record.files.get(v.plane);
  const bmp = await decode(record.files.get(v.image));
  if (id !== ticket) {
    bmp.close();
    return;
  }
  try {
    buffer.width = w * m.columns.length;
    buffer.height = h;
    paint.drawImage(bmp, 0, 0);
    verifyPixels(m, v, plane, paint.getImageData(0, 0, buffer.width, h).data);
  } catch (e) {
    bmp.close();
    throw e;
  } finally {
    buffer.width = 1;
    buffer.height = 1;
  }
  bitmap?.close();
  bitmap = bmp;
  const fresh = record !== current;
  current = record;
  viewIndex = i;
  if (fresh) setup(record, demo);
  $("caption").textContent = [
    m.synthetic ? "合成样例" : "外部采集",
    m.diagnostic ? "自动诊断 · 未生成模型" : "留出复核",
    v.frame,
    w + " × " + h,
    m.views.length + " / " + m.total_views + " 个机位在包内",
  ].join("　·　");
  $("photo").width = w;
  $("photo").height = h;
  $("number").textContent = i + 1 + " / " + m.views.length;
  $("previous").disabled = i === 0;
  $("next").disabled = i === m.views.length - 1;
  for (const b of $("film").children) b.setAttribute("aria-pressed", String(Number(b.dataset.i) === i));
  const active = $("film").children[i];
  $("film").scrollLeft =
    active.offsetLeft -
    $("film").children[0].offsetLeft -
    active.parentElement.clientWidth / 2 +
    active.clientWidth / 2;
  point = initialPoint(m, v, plane);
  scores(m, v);
  resize();
  compare(left);
  overlay();
  notice(m.diagnostic ? "当前为自动诊断预览。未生成可用车体模型，请先手动复核改动。" : "");
}
async function openFile(file, demo) {
  const id = ++token;
  ticket++;
  notice();
  $("work").setAttribute("aria-busy", "true");
  try {
    if (demo) {
      if (!Object.hasOwn(demos, demo)) throw new Error("请先选取一个样例。");
      const ans = await fetch("/repair-samples/" + demo + ".zip");
      if (!ans.ok) throw new Error("本机未安装样例。可打开已导出的复核 ZIP。");
      file = await ans.blob();
    }
    if (!file || file.size > MAX_ARCHIVE) throw new Error("请选择不超过 256 MiB 的 ZIP 复核包。");
    const a = await archive(new Uint8Array(await file.arrayBuffer()));
    if (id !== token) return;
    await openView(a, 0, demo);
    if (demo && id === token && location.search !== "?sample="+demo) history.replaceState(null, "", "?sample=" + demo);
  } catch (e) {
    if (id === token) {
      fail(e);
      if (!current) $("caption").textContent = "打开本机生成的 ZIP，或选择合成样例。";
    }
  } finally {
    if (id === token) $("work").removeAttribute("aria-busy");
  }
}

$("photo").onclick = (e) => {
  const v = view(),
    box = $("photo").getBoundingClientRect();
  point = {
    x: Math.min(v.width - 1, Math.max(0, Math.floor((v.width * (e.clientX - box.x)) / box.width))),
    y: Math.min(v.height - 1, Math.max(0, Math.floor((v.height * (e.clientY - box.y)) / box.height))),
  };
  inspect();
  section("sample");
};
$("photo").onkeydown = (e) => {
  const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if (!move) return;
  e.preventDefault();
  const v = view(),
    d = e.shiftKey ? 10 : 1;
  point.x = Math.max(0, Math.min(v.width - 1, point.x + d * move[0]));
  point.y = Math.max(0, Math.min(v.height - 1, point.y + d * move[1]));
  inspect();
  section("sample");
};
$("previous").onclick = () => openView(current, viewIndex - 1).catch(fail);
$("next").onclick = () => openView(current, viewIndex + 1).catch(fail);
$("overlay").onchange = overlay;
$("wipe").oninput = draw;
$("record").oninput = () => atlas(current);
$("scope").onchange = () => scores(current.meta, view());
$("reset").onclick = () => {
  $("wipe").value = 490;
  $("overlay").value = "none";
  point = initialPoint(current.meta, view(), current.files.get(view().plane));
  overlay();
  compare(current.meta.columns[0]);
  section("scores");
};
$("metadata").onclick = () =>
  RW.save(new Blob([JSON.stringify(current.meta, null, 2)], { type: "application/json" }), "repair-manifest.json");
for (const b of all("[data-section]")) b.onclick = () => section(b.dataset.section);
for (const b of all("[data-demo]")) b.onclick = () => openFile(null, b.dataset.demo);
$("open").onclick = () => $("local").click();
$("local").onchange = (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (f) openFile(f);
};
$("help").onclick = () => $("guide").showModal();
$("close-guide").onclick = () => $("guide").close();
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files.length === 1) openFile(e.dataTransfer.files[0]);
  else notice("每次选择一份 ZIP 复核包。");
});
window.addEventListener("pagehide", (e) => {
  if (!e.persisted) bitmap?.close();
});
new ResizeObserver(resize).observe($("studio"));
openFile(null, RW.params.get("sample") === "vehicle" ? "vehicle" : "bridge");
