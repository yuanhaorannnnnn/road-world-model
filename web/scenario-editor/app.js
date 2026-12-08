"use strict";

const form = document.querySelector("#editor");
const canvas = document.querySelector("#map");
const ctx = canvas.getContext("2d");
const status = document.querySelector("#status");
const run = document.querySelector("#run");
const input = name => form.elements.namedItem(name);
const format = (value, digits = 2) => Number(value).toFixed(digits);
const key = "roadworld.scenarioEditorDrafts";
const saved = document.querySelector("#saved");
const load = document.querySelector("#load");
let coverage = null;
let projection = null;
let drag = null;
let focus = null;

async function api(action, doc) {
  const options = doc === undefined ? undefined : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(doc)
  };
  const response = await fetch(`/api/scenario-editor/${action}`, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || data.message || "服务暂不可用");
  return data;
}

function inform(message, error = false) {
  status.textContent = message;
  status.dataset.error = error;
}

function documentFromForm() {
  const actor = role => Object.fromEntries(["x_m", "y_m", "yaw_rad"].map(field => [
    field, input(`${role}.${field}`).valueAsNumber
  ]));
  return {
    name: input("name").value.trim(), ego: actor("ego"),
    lead: { ...actor("lead"), speed_mps: input("lead.speed_mps").valueAsNumber },
    brake: {
      time_s: input("brake.time_s").valueAsNumber,
      deceleration_mps2: input("brake.deceleration_mps2").valueAsNumber
    },
    duration_s: input("duration_s").valueAsNumber
  };
}

function populate(doc) {
  for (const [name, value] of Object.entries(doc)) {
    if (typeof value === "object") {
      for (const [field, item] of Object.entries(value)) input(`${name}.${field}`).value = item;
    } else input(name).value = value;
  }
  redraw();
}

function draw() {
  if (!coverage?.tiles.length) return;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * ratio);
  canvas.height = Math.round(h * ratio);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const tiles = coverage.tiles;
  const minX = Math.min(...tiles.map(tile => tile[0]));
  const maxX = Math.max(...tiles.map(tile => tile[2]));
  const minY = Math.min(...tiles.map(tile => tile[1]));
  const maxY = Math.max(...tiles.map(tile => tile[3]));
  const [a, b] = focus || [minX, maxX];
  const scale = Math.max(.1, Math.min((w - 42) / (b - a), (h - 63) / (maxY - minY)));
  const px = x => w / 2 + (x - (a + b) / 2) * scale;
  const py = y => h / 2 - (y - (minY + maxY) / 2) * scale;
  ctx.strokeStyle = "#1c2838";
  ctx.fillStyle = "#a1afc0";
  ctx.font = "11px system-ui";
  for (let x = Math.ceil(a / 10) * 10; x <= b; x += 10) {
    const column = px(x);
    ctx.beginPath();
    ctx.moveTo(column, 0);
    ctx.lineTo(column, h - 24);
    ctx.stroke();
    ctx.fillText(`${x} m`, column + 4, h - 10);
  }
  ctx.fillStyle = "#26394a";
  for (const [x0,y0,x1,y1] of tiles) ctx.fillRect(px(x0),py(y1), (x1-x0)*scale + .35,(y1-y0)*scale + .35);
  const doc = documentFromForm();
  const markers = {};
  for (const [role, color] of [["ego", "#38bdf8"], ["lead", "#fbb753"]]) {
    const {x_m, y_m, yaw_rad} = doc[role];
    if (![x_m,y_m,yaw_rad].every(Number.isFinite)) continue;
    markers[role] = [px(x_m),py(y_m)];
    const [x,y] = markers[role];
    ctx.save(); ctx.translate(x,y); ctx.rotate(-yaw_rad);
    const length = Math.max(18,4.3*scale), width = Math.max(9,1.8*scale);
    ctx.fillStyle = color; ctx.fillRect(-length/2,-width/2,length,width);
    ctx.fillStyle = "#0c1119";
    ctx.beginPath(); ctx.moveTo(length/2-3,0); ctx.lineTo(length/2-9,-3); ctx.lineTo(length/2-9,3); ctx.fill();
    ctx.restore();
    ctx.fillStyle = color;
    ctx.fillText(role === "ego" ? "自车" : "前车", x - 12, y - Math.max(12,scale * 1.4));
  }
  projection = { markers, world: (x,y) => [a + (x-px(a))/scale, minY - (y-py(minY))/scale] };
}

function redraw() {
  const doc = documentFromForm();
  const distance = Math.hypot(doc.lead.x_m - doc.ego.x_m, doc.lead.y_m - doc.ego.y_m);
  const earliestStop = doc.brake.time_s + doc.lead.speed_mps / doc.brake.deceleration_mps2;
  const { tiles = [] } = coverage || {};
  const covered = pose => tiles.some(([x0,y0,x1,y1]) => pose.x_m >= x0 && pose.x_m <= x1 && pose.y_m >= y0 && pose.y_m <= y1);
  document.querySelector("#separation").textContent = Number.isFinite(distance) ? `初始中心距 ${format(distance)} m` : "";
  document.querySelector("#estimate").textContent = Number.isFinite(earliestStop)
    ? `预计在 ${format(earliestStop)} s 刹停。运行时按仿真步触发。` : "";
  run.disabled = !doc.name || !form.checkValidity() || !covered(doc.ego) || !covered(doc.lead) ||
    distance < 4.5 || !(earliestStop <= doc.duration_s);
  if (coverage) {
    const warning = !covered(doc.ego) || !covered(doc.lead) ? "起点必须位于道路覆盖范围内。" :
      distance < 4.5 ? "两车初始中心距至少 4.5 m。" :
      earliestStop > doc.duration_s ? "结束时间需允许前车刹停。" : null;
    if (warning) inform(warning, true);
    else if (status.dataset.error === "true") inform("可运行或保存当前场景。");
  }
  draw();
}

function fitActors() {
  const {ego, lead} = documentFromForm();
  if (![ego.x_m, lead.x_m].every(Number.isFinite)) return;
  const center = (ego.x_m + lead.x_m) / 2, span = Math.max(28, Math.abs(ego.x_m-lead.x_m)+14);
  focus = [center-span/2, center+span/2];
  draw();
}

form.addEventListener("input", redraw);
new ResizeObserver(draw).observe(canvas);
document.querySelector("#fit").onclick = () => {
  if (focus) { focus = null; draw(); } else fitActors();
};
canvas.onpointerdown = event => {
  if (!projection) return;
  const point = [event.offsetX,event.offsetY];
  const nearest = Object.entries(projection.markers).map(([role,[x,y]]) => [role,Math.hypot(x-point[0],y-point[1])])
    .sort((a,b) => a[1]-b[1])[0];
  if (!nearest || nearest[1] > 23) return;
  drag = nearest[0];
  canvas.setPointerCapture(event.pointerId);
};
canvas.onpointermove = event => {
  if (!drag) return;
  const [x,y] = projection.world(event.offsetX,event.offsetY);
  input(`${drag}.x_m`).value = format(x,3);
  input(`${drag}.y_m`).value = format(y,3);
  redraw();
};
canvas.onlostpointercapture = () => { drag = null; };

async function report(task) {
  try { await task(); } catch (error) { inform(error.message || "操作失败", true); }
}

function drafts() {
  return JSON.parse(localStorage.getItem(key) || "[]");
}

function refreshDrafts(selected = "") {
  saved.replaceChildren(new Option("已保存场景", ""), ...drafts().map(doc => new Option(doc.name,doc.name)));
  saved.value = selected;
  load.disabled = !saved.value;
}

document.querySelector("#save").onclick = () => report(() => {
  if (!form.reportValidity()) return;
  const doc = documentFromForm();
  if (!doc.name) throw new Error("请输入场景名称。");
  localStorage.setItem(key, JSON.stringify([...drafts().filter(old => old.name !== doc.name), doc]));
  refreshDrafts(doc.name);
  inform(`已保存「${doc.name}」。修改名称后可另存为新场景。`);
});
saved.onchange = () => { load.disabled = !saved.value; };
load.onclick = () => report(() => {
  const draft = drafts().find(doc => doc.name === saved.value);
  if (!draft) throw new Error("找不到所选场景。");
  populate(draft);
  fitActors();
  inform(`已加载「${draft.name}」。`);
});
const fileInput = document.querySelector("#import-file");
document.querySelector("#import").onclick = () => fileInput.click();
fileInput.onchange = () => report(async () => {
  const file = fileInput.files[0];
  fileInput.value = "";
  if (!file) return;
  if (file.size > 60000) throw new Error("请选择小于 60 KB 的 .xosc 文件。");
  populate(await api("import", {xosc: await file.text()}));
  fitActors();
  inform("OpenSCENARIO 已导入。");
});
document.querySelector("#export").onclick = () => report(async () => {
  if (!form.reportValidity()) return;
  const doc = documentFromForm();
  const {xosc} = await api("export", doc);
  const url = URL.createObjectURL(new Blob([xosc], {type: "application/xml"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = doc.name.replace(/[\\/:*?"<>|]/g,"_") + ".xosc";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
  inform("OpenSCENARIO 已导出。配套参考道路可单独下载。");
});
form.onsubmit = event => {
  event.preventDefault();
  if (run.disabled) return;
  report(() => {
    sessionStorage.setItem("roadworld.editorScenario", JSON.stringify(documentFromForm()));
    location.href = "/?scenario=editor";
  });
};

report(async () => {
  const [doc, surface] = await Promise.all([api("default"),api("coverage")]);
  coverage = surface;
  document.querySelector("#road-id").textContent = surface.id;
  const recent = sessionStorage.getItem("roadworld.editorScenario");
  populate(recent ? JSON.parse(recent) : doc);
  fitActors();
  refreshDrafts();
  inform("放置两车并设置制动事件后，即可运行。");
});
