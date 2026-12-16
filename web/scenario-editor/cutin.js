"use strict";

const form = document.querySelector("#editor");
const el = (id) => document.getElementById(id);
const fields = [...form.querySelectorAll("[name]")];
const endpoint = "/api/scenario-editor/cutin";
const draftKey = "roadworld.cutinDraft";
const batchNames = { approach: "正常接近", early_brake: "提前制动" };
let defaults = null;
let output = null;
let selected = "approach";
let running = false;
let playTimer = null;
let drag = null;
let editableDomain = null;
const road = el("road");
const actors = road.querySelectorAll(".vehicle-marker");
const mapHelp = el("map-help");
const editHelp = mapHelp.textContent;
const timeline = el("timeline");
const svgNamespace = "http://www.w3.org/2000/svg";

function parameters() {
  return Object.fromEntries(
    fields.map((field) => [field.name, field.type === "number" ? field.valueAsNumber : Number(field.value)]),
  );
}

function writeParameters(values) {
  for (const field of fields) field.value = values[field.name];
  changed();
}

function status(message, error = false) {
  el("status").textContent = message;
  el("status").dataset.error = error;
}

async function request(data) {
  const response = await fetch(
    endpoint,
    data === undefined
      ? undefined
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        },
  );
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "仿真服务暂不可用");
  return result;
}

function activeRun() {
  return output?.[selected];
}

const metres = (value) => value.toFixed(2);
const seconds = (value) => `${value.toFixed(2)} s`;

function setMapEditable(enabled) {
  road.dataset.editable = String(enabled);
  for (const actor of actors) {
    actor.setAttribute("tabindex", enabled ? "0" : "-1");
    actor.setAttribute("aria-disabled", String(!enabled));
  }
}

function render() {
  const data = parameters();
  if (Object.values(data).some((value) => !Number.isFinite(value))) return;
  const batch = activeRun();
  const frames = batch?.frames;
  const frameIndex = Number(timeline.value);
  const first = frames?.[0];
  const frame = frames?.[frameIndex];
  const fallbackT = (lane) => (lane + 0.5) * 3.65;
  const egoT = first?.ego_t_m ?? fallbackT(data.ego_lane);
  const npcT = first?.npc_t_m ?? fallbackT(data.npc_lane);
  const [upper, lower] = data.ego_lane === -2 ? [egoT, npcT] : [npcT, egoT];
  const lowS = drag?.lowS ?? (output ? Math.floor(Math.min(data.ego_s_m, data.npc_s_m) / 10) * 10 - 10 : 20);
  const horizon = output
    ? Math.max(
        ...Object.keys(batchNames).flatMap((name) =>
          output[name].frames.map((row) => Math.max(row.ego_s_m, row.npc_s_m)),
        ),
      )
    : data.npc_s_m + data.duration_s * data.npc_speed_mps;
  const highS = drag?.highS ?? Math.ceil(Math.max(horizon, output ? lowS + 40 : 110) / 10) * 10;
  editableDomain = { lowS, highS };
  const x = (s) => 54 + ((s - lowS) * 600) / (highS - lowS);
  const y = (t) => 68 + ((upper - t) * 56) / Math.max(0.5, upper - lower);

  for (const [car, t] of [
    ["ego", egoT],
    ["npc", npcT],
  ]) {
    const actor = el(`${car}-car`);
    const position = form.elements.namedItem(`${car}_s_m`);
    const s = frame?.[`${car}_s_m`] ?? data[`${car}_s_m`];
    const markerY = frame ? y(frame[`${car}_t_m`] ?? t) : data[`${car}_lane`] === -2 ? 68 : 124;
    actor.setAttribute("transform", `translate(${x(s)} ${markerY})`);
    actor.setAttribute("aria-valuemin", position.min);
    actor.setAttribute("aria-valuemax", position.max);
    actor.setAttribute("aria-valuenow", data[`${car}_s_m`]);
    actor.setAttribute("aria-valuetext", `${metres(data[`${car}_s_m`])} 米`);
    el(`${car}-trail`).setAttribute(
      "points",
      frames
        ?.slice(0, frameIndex + 1)
        .map((row) => `${x(row[`${car}_s_m`])},${y(row[`${car}_t_m`])}`)
        .join(" ") ?? "",
    );
  }
  const scale = el("road-scale");
  const labels = [];
  const spacing = highS - lowS > 90 ? 20 : 10;
  for (let s = lowS; s <= highS; s += spacing) {
    const label = document.createElementNS(svgNamespace, "text");
    label.setAttribute("x", x(s));
    label.setAttribute("y", "177");
    label.setAttribute("text-anchor", "middle");
    label.textContent = `${s} m`;
    labels.push(label);
  }
  scale.replaceChildren(...labels);
  el("clock").textContent = frame ? seconds(frame.time_s) : "起始位置";
  el("gap").textContent = `纵向距离 ${RW.gapLabel(frame?.gap_m ?? data.npc_s_m - data.ego_s_m, data.threshold_m)} m`;
}

function stopPlayback() {
  clearTimeout(playTimer);
  playTimer = null;
  el("play").textContent = "播放";
}

function changed() {
  output = null;
  stopPlayback();
  el("results").hidden = el("data").hidden = true;
  el("edit-start").hidden = true;
  mapHelp.textContent = editHelp;
  render();
  const error = draftError();
  setMapEditable(Boolean(defaults && !running));
  el("run").disabled = running || !defaults || Boolean(error);
  if (defaults) status(error || "参数已就绪。运行后查看正常接近与提前制动的对照。", Boolean(error));
}

function draftError() {
  const p = parameters();
  if (p.ego_lane === p.npc_lane) return "将两辆车放在相邻车道后再运行。";
  if (p.npc_s_m - p.ego_s_m <= p.threshold_m) return "旁车须位于自车前方，初始距离须大于切入距离。";
  if (p.early_brake_s >= p.duration_s) return "提前制动时刻须小于运行时长。";
  return null;
}

function roadPoint(event) {
  return new DOMPoint(event.clientX, event.clientY).matrixTransform(road.getScreenCTM().inverse());
}

road.onpointerdown = (event) => {
  const actor = event.target.closest(".vehicle-marker");
  if (!actor || !defaults || running || output || drag || !editableDomain || event.button !== 0) return;
  const { x, y } = roadPoint(event);
  const role = actor.dataset.actor;
  const { lowS, highS } = editableDomain;
  const start = parameters()[`${role}_s_m`];
  if (!Number.isFinite(start)) return;
  actor.focus();
  drag = {
    role,
    lowS,
    highS,
    x,
    y,
    moved: false,
    pointerId: event.pointerId,
    offset: x - (54 + ((start - lowS) * 600) / (highS - lowS)),
  };
  road.setPointerCapture(event.pointerId);
};

function moveVehicle(event) {
  if (!drag || drag.pointerId !== event.pointerId) return;
  const { x, y } = roadPoint(event);
  if (!drag.moved && Math.hypot(x - drag.x, y - drag.y) < 1) return;
  drag.moved = true;
  const { role, lowS, highS, offset } = drag;
  const position = form.elements.namedItem(`${role}_s_m`);
  const s = lowS + ((x - offset - 54) * (highS - lowS)) / 600;
  position.value = Math.max(+position.min, Math.min(+position.max, Math.round(s * 10) / 10));
  form.elements.namedItem(`${role}_lane`).value = y < 96 ? "-2" : "-3";
  changed();
}

road.onpointermove = moveVehicle;
road.onpointerup = (event) => {
  moveVehicle(event);
  endDrag(event);
};
road.onpointercancel = road.onlostpointercapture = endDrag;

function endDrag(event) {
  if (drag?.pointerId !== event.pointerId) return;
  drag = null;
  render();
}

road.addEventListener("keydown", (event) => {
  const role = event.target.dataset.actor;
  if (!role || !defaults || running || output || drag || event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
  const position = form.elements.namedItem(`${role}_s_m`);
  if (!Number.isFinite(position.valueAsNumber)) return;
  event.preventDefault();
  const step = (event.shiftKey ? 0.01 : 0.1) * (event.key === "ArrowLeft" ? -1 : 1);
  const s = Math.round((position.valueAsNumber + step) * 100) / 100;
  position.value = Math.max(+position.min, Math.min(+position.max, s));
  changed();
});

el("edit-start").onclick = changed;

function showRun(name, keepTime = true) {
  const t = keepTime && activeRun()?.frames?.[Number(timeline.value)]?.time_s;
  stopPlayback();
  selected = name;
  const batch = activeRun();
  setMapEditable(false);
  el("edit-start").hidden = false;
  mapHelp.textContent = "正在回放。点「编辑起点」可重新摆车。";
  timeline.max = batch.frames.length - 1;
  timeline.value = t
    ? batch.frames.reduce(
        (near, f, i) => (Math.abs(f.time_s - t) < Math.abs(batch.frames[near].time_s - t) ? i : near),
        0,
      )
    : "0";
  for (const key of Object.keys(batchNames)) el(key).setAttribute("aria-pressed", key === name);
  el("jump").disabled = !batch.triggers_s.length;
  render();
}

function summary(batch, { duration_s: duration, threshold_m }) {
  const time = batch.triggers_s[0];
  const state =
    time === undefined
      ? `${duration} s 内未触发`
      : `${seconds(time)} 触发 · ${RW.gapLabel(batch.trigger_sample.gap_m, threshold_m)} m`;
  return `${state} · 最终车道 ${batch.final_npc_lane}${batch.collision ? " · 碰撞" : ""}`;
}

function setBusy(busy) {
  running = busy;
  for (const field of fields) field.disabled = busy;
  for (const id of ["save", "load", "reset", "run"]) el(id).disabled = busy || !defaults;
  el("run").disabled ||= Boolean(draftError());
  setMapEditable(Boolean(defaults && !busy && !output));
  el("run").textContent = busy ? "正在运行…" : "运行对照";
}

form.addEventListener("input", (event) => {
  if (event.target !== timeline && !running) changed();
});
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!defaults || running || !form.reportValidity() || draftError()) return;
  const data = parameters();
  changed();
  setBusy(true);
  status("正在独立样例路网上运行两组 esmini 与 PhysX 仿真。");
  try {
    output = await request(data);
    el("approach-result").textContent = summary(output.approach, data);
    el("brake-result").textContent = summary(output.early_brake, data);
    el("results").hidden = el("data").hidden = false;
    showRun("approach", false);
    status("对照完成。切换策略会定位到最近的回放采样。");
  } catch (error) {
    status(error.message, true);
  } finally {
    setBusy(false);
  }
});

for (const name of Object.keys(batchNames)) el(name).onclick = () => showRun(name);
timeline.oninput = () => {
  stopPlayback();
  render();
};
el("jump").onclick = () => {
  stopPlayback();
  const { frames, triggers_s } = activeRun();
  timeline.value = frames.findIndex((frame) => frame.time_s >= triggers_s[0] - 1e-8);
  render();
};
el("play").onclick = () => {
  if (playTimer !== null) return stopPlayback();
  const frames = activeRun().frames;
  if (+timeline.value === frames.length - 1) timeline.value = "0";
  el("play").textContent = "暂停";
  const advance = () => {
    const index = Number(timeline.value);
    render();
    if (index >= frames.length - 1) return stopPlayback();
    playTimer = setTimeout(
      () => {
        timeline.value = index + 1;
        advance();
      },
      Math.max(1, 1000 * (frames[index + 1].time_s - frames[index].time_s)),
    );
  };
  advance();
};
el("save").onclick = () => {
  if (!form.reportValidity()) return;
  try {
    localStorage.setItem(draftKey, JSON.stringify(parameters()));
    status("草稿已保存到当前浏览器。");
  } catch (error) {
    status(error.message, true);
  }
};
el("load").onclick = () => {
  try {
    const draft = localStorage.getItem(draftKey);
    if (!draft) return status("此浏览器没有切入场景草稿。", true);
    writeParameters(JSON.parse(draft));
    status("已加载本机草稿。");
  } catch (error) {
    status(error.message, true);
  }
};
el("reset").onclick = () => writeParameters(defaults);
request()
  .then((data) => {
    defaults = data;
    writeParameters(data);
    setBusy(false);
  })
  .catch((error) => status(error.message, true));

el("data").onclick = () => {
  if (!output) return;
  const record = {
    schema: "roadworld.example.v1",
    road: "e6mini.xodr",
    gap_basis: "esmini_feed",
    inputs: parameters(),
    runs: output,
  };
  RW.save(new Blob([JSON.stringify(record, null, 2)], { type: "application/json" }), "e6mini.json");
};
