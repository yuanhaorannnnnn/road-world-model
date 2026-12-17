/* Workspace 4: Synthesize — Honest Synthetic Data Factory
 * 3 clear primary sections: (1) Clip & Scenario, (2) Raw Sensors, (3) Labels/GT (no fake toggles),
 * plus (4) collapsed Advanced (domain randomization & provenance guardrail).
 */
import {
  cancelSynthesizeJob,
  deleteScenario,
  getScenario,
  getSynthesizeJob,
  submitSynthesizeJob,
  worldQuery,
} from "./api.js";

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

const CAMERA_VIEWS = [
  { id: "front", label: "前视" },
  { id: "left", label: "左视" },
  { id: "right", label: "右视" },
  { id: "rear", label: "后视" },
  { id: "observer", label: "观察视角" },
];

const FPS_OPTIONS = [1, 2, 4, 5, 10, 20];
const WIDTH_OPTIONS = [640, 1280, 1920, 3840];
const LIDAR_STEPS_OPTIONS = [30, 60, 120, 360];

import {
  buildScenarioItems,
  openScenarioPicker,
  renderScenarioSummary,
} from "./scenario-picker.js";

const REAL_LABELS = [
  { name: "米制深度（float32）", file: "depth.npy" },
  { name: "车辆实例 ID（仅动态车）", file: "instance.png" },
  { name: "2D/3D 框、跟踪 ID 与 ±10 帧轨迹", file: "labels.json" },
  { name: "逐像素来源掩码", file: "source.png" },
  { name: "10 ms 物理步状态与事件", file: "physics.json" },
];

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "—";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  return `${Math.max(0.1, bytes / 1024 ** 2).toFixed(1)} MB`;
}

export function createSynthesizeView(ctx) {
  const state = {
    scenario: "straight",
    egoMode: "route", // route | model | recorded
    modelId: "",
    recording: null,
    recordingName: "",
    recordingError: null,
    durationS: 5,
    fps: 10,
    cameras: new Set(["front"]),
    width: 1280,
    lidarMode: "geometric",
    lidarSteps: 60,
    // Advanced (collapsed by default)
    lateralOffsets: "0",
    yawPerturbDeg: "0",
    exposureEv: "0",
    split: "train",
    minSupportRatio: 0.25,
    lowSupport: "mark",
    // Preview & active job
    previewLateralM: 0.0,
    previewUrl: null,
    previewMeta: null,
    previewBasePose: null,
    previewBaseWorldKey: null,
    previewLoading: false,
    previewError: null,
    activeJob: null,
    jobPollTimer: null,
  };

  function parseNums(str, fallback) {
    const arr = String(str || "")
      .split(/[,，\s]+/)
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n));
    return arr.length ? arr : fallback;
  }

  function framesPerClip() {
    const fps = FPS_OPTIONS.includes(Number(state.fps)) ? Number(state.fps) : 10;
    const dur = Math.max(0.5, Math.min(30, Number(state.durationS) || 5));
    const raw = Math.max(1, Math.round(dur * fps));
    const maxByDuration = Math.floor(30 * fps) + 1;
    return Math.min(600, maxByDuration, raw);
  }

  function buildRecipe() {
    const w = ctx.currentWorld();
    const v = ctx.state.sharedVariation || {};
    const offsets = parseNums(state.lateralOffsets, [0]);
    const yaws = parseNums(state.yawPerturbDeg, [0]);
    const evs = parseNums(state.exposureEv, [0]);
    const fps = FPS_OPTIONS.includes(Number(state.fps)) ? Number(state.fps) : 10;
    const width = Math.max(96, Math.min(3840, Number(state.width) || 1280));
    const fpc = framesPerClip();
    const variantCount = offsets.length * yaws.length * evs.length;
    const totalSamples = variantCount * fpc;
    const cameras = CAMERA_VIEWS.map((c) => c.id).filter((id) => state.cameras.has(id));
    if (!cameras.length) cameras.push("front");

    const isSavedScenario = String(state.scenario || "").startsWith("sc_");
    const savedDoc = isSavedScenario ? ctx.state.scenarioCache?.get(state.scenario) || null : null;
    const scenarioType = isSavedScenario ? "traffic" : state.scenario;

    const dimensions = {
      offset_m: offsets,
      yaw_deg: yaws,
      exposure_ev: evs,
      width: [width],
      fps: [fps],
    };
    if (scenarioType === "straight" || scenarioType === "cutin") {
      dimensions.traffic_speed_mps = [Number(v.actorSpeedMps || 2.0)];
    }

    const allModels = (ctx.state.a1Caps?.models || []).filter((m) => m.id !== "human");
    const pickedModel = state.egoMode === "model" ? allModels.find((m) => m.id === state.modelId) || null : null;

    const recipe = {
      schema: "roadworld.synth-recipe.v1",
      world_id: w?.id || null,
      world_version: w?.version || null,
      split: state.split,
      scenario: scenarioType,
      path: "route",
      dimensions,
      cameras,
      frames_per_variant: fpc,
      max_samples: Math.min(10000, Math.max(totalSamples, 40)),
      lidar_steps: Math.max(8, Math.min(720, Number(state.lidarSteps) || 60)),
      lidar_mode: state.lidarMode,
      min_support: Number(state.minSupportRatio),
      low_support: state.lowSupport,
    };
    if (savedDoc?.traffic) {
      recipe.traffic = savedDoc.traffic;
    }
    if (pickedModel) {
      recipe.model = { id: pickedModel.id, sha256: pickedModel.sha256 };
    } else if (state.egoMode === "recorded" && state.recording) {
      recipe.recording = state.recording;
    }
    return recipe;
  }

  function estimateBytes(recipe, totalFrames) {
    const width = recipe.dimensions.width[0] || 1280;
    const height = Math.round(width * 0.625);
    const pixels = width * height;
    const perCam = pixels * (0.35 + 4.0 + 0.25); // rgb png + depth f32 + instance/source png
    const perFrame = perCam * recipe.cameras.length + 120_000 * (recipe.lidar_steps / 60);
    return perFrame * totalFrames;
  }

  function shiftPoseLateral(base, leftM) {
    const yaw = Math.atan2(base[1][2], base[0][2]);
    const out = base.map((r) => [...r]);
    out[0][3] += -Math.sin(yaw) * leftM;
    out[1][3] += Math.cos(yaw) * leftM;
    return out;
  }

  async function renderLivePreview() {
    const w = ctx.currentWorld();
    if (!w?.available || state.previewLoading) return;
    state.previewLoading = true;
    state.previewError = null;
    render();
    try {
      const worldKey = `${w.id}:${w.version}`;
      if (state.previewBaseWorldKey !== worldKey) {
        state.previewBasePose = null;
        state.previewBaseWorldKey = worldKey;
      }
      const lat = Number(state.previewLateralM) || 0;
      let res;
      if (lat === 0 || !state.previewBasePose) {
        res = await fetch(`/api/road/view.jpg${worldQuery(w)}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({}),
        });
        if (res.ok) {
          const hdr0 = res.headers.get("X-Roadworld-View");
          const info0 = hdr0 ? JSON.parse(hdr0) : null;
          if (info0?.world_from_camera) state.previewBasePose = info0.world_from_camera;
        }
      }
      if (lat !== 0 && state.previewBasePose) {
        res = await fetch(`/api/road/view.jpg${worldQuery(w)}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ world_from_camera: shiftPoseLateral(state.previewBasePose, lat) }),
        });
      }
      if (!res || !res.ok) {
        throw new Error(`GPU 抽检失败 (HTTP ${res?.status ?? "ERR"})`);
      }
      const blob = await res.blob();
      if (state.previewUrl && state.previewUrl.startsWith("blob:")) URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = URL.createObjectURL(blob);
      const hdr = res.headers.get("X-Roadworld-View");
      if (hdr) {
        const info = JSON.parse(hdr);
        const totalPx = Math.max(1, (info.width || 1) * (info.height || 1));
        const missing = (info.counts?.[0] || 0) + (info.counts?.[3] || 0) + (info.counts?.[8] || 0);
        const depthCov = ((1 - missing / totalPx) * 100).toFixed(1);
        const rgbSup = info.reprojection?.supported_rgb_fraction != null
          ? ` · 实采支撑 ${(info.reprojection.supported_rgb_fraction * 100).toFixed(1)}%`
          : "";
        state.previewMeta = `GPU 抽检 ${info.width}×${info.height} · 横移 ${lat >= 0 ? "+" : ""}${lat.toFixed(1)}m · 深度覆盖 ${depthCov}%${rgbSup}`;
      } else {
        state.previewMeta = `GPU 抽检 · 横移 ${lat >= 0 ? "+" : ""}${lat.toFixed(1)}m`;
      }
      ctx.toast("已完成 GPU 机位抽检");
    } catch (e) {
      state.previewError = e.message;
    } finally {
      state.previewLoading = false;
      render();
    }
  }

  function downloadRecipe() {
    const recipe = buildRecipe();
    const blob = new Blob([JSON.stringify(recipe, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `roadworld-synth-${recipe.world_id || "world"}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
    ctx.toast("已导出合成配方 JSON");
  }

  function pollJob(jobId) {
    clearTimeout(state.jobPollTimer);
    state.jobPollTimer = setTimeout(async () => {
      try {
        const info = await getSynthesizeJob(jobId);
        state.activeJob = info;
        if (info.status === "completed") {
          ctx.toast(`批产完成并通过校验（${info.completed}/${info.total} 帧）`);
        } else if (info.status === "failed") {
          ctx.toast(`批产失败：${info.error || "failed"}`);
        } else if (info.status === "cancelled") {
          ctx.toast("批产任务已取消");
        } else {
          pollJob(jobId);
        }
        if (ctx.state.workspace === "synthesize") render();
      } catch (e) {
        ctx.toast(`轮询失败：${e.message}`);
      }
    }, 500);
  }

  async function submitBatchJob() {
    const recipe = buildRecipe();
    if (!ctx.state.a1Caps?.synthesizeJobs) {
      downloadRecipe();
      ctx.toast("后台批产接口未启用，已导出配方 JSON");
      return;
    }
    try {
      const data = await submitSynthesizeJob(recipe);
      state.activeJob = data;
      ctx.toast(`已提交 GPU 批产任务：${String(data.id || "").slice(0, 8)}`);
      render();
      if (data.id) pollJob(data.id);
    } catch (e) {
      ctx.toast(`提交失败：${e.message}`);
    }
  }

  async function cancelActiveJob() {
    if (!state.activeJob?.id) return;
    try {
      await cancelSynthesizeJob(state.activeJob.id);
      ctx.toast("已发送取消指令");
      pollJob(state.activeJob.id);
    } catch (e) {
      ctx.toast(`取消失败：${e.message}`);
    }
  }

  function render() {
    const el = document.getElementById("view-synthesize");
    if (!el) return;
    if (ctx.state.pendingRecording) {
      const pending = ctx.state.pendingRecording;
      ctx.state.pendingRecording = null;
      state.egoMode = "recorded";
      state.recording = pending.doc;
      state.recordingName = pending.name || "recording.json";
      state.recordingError = null;
    }
    const w = ctx.currentWorld();
    const recipe = buildRecipe();
    const variantCount =
      recipe.dimensions.offset_m.length *
      recipe.dimensions.yaw_deg.length *
      recipe.dimensions.exposure_ev.length;
    const fpc = recipe.frames_per_variant;
    const totalFrames = variantCount * fpc;
    const totalImages = totalFrames * recipe.cameras.length;
    const estSize = formatBytes(estimateBytes(recipe, totalFrames));
    const overLimit = totalFrames > 10000;
    const a1Ready = Boolean(ctx.state.a1Caps?.synthesizeJobs);
    const previewSrc = state.previewUrl || (w?.available ? `/api/road/cover.jpg${worldQuery(w)}` : "");
    const cliCmd = `python -m tools.synthesize_batch --recipe roadworld-synth-${w?.id || "world"}.json --out .artifacts/synth-${w?.id || "run"}`;

    const hasRoute = Boolean(w?.route_length_m);
    const allModels = (ctx.state.a1Caps?.models || []).filter((m) => m.id !== "human");
    const realModels = allModels.filter((m) => m.kind === "http_external");
    const debugModels = allModels.filter((m) => m.kind !== "http_external");
    if (state.egoMode === "model" && !allModels.some((m) => m.id === state.modelId) && realModels.length) {
      state.modelId = realModels[0].id;
    }
    const routeBlocked = state.egoMode === "route" && !hasRoute;
    const modelBlocked = state.egoMode === "model" && !allModels.some((m) => m.id === state.modelId);
    const recBlocked = state.egoMode === "recorded" && !state.recording;
    const isSavedSc = String(state.scenario || "").startsWith("sc_");
    const savedScMeta = isSavedSc ? (ctx.state.savedScenarios || []).find((s) => s.id === state.scenario) || null : null;
    const savedScDoc = isSavedSc ? ctx.state.scenarioCache?.get(state.scenario) || null : null;
    if (isSavedSc && savedScMeta && !savedScDoc) {
      getScenario(state.scenario).then((full) => {
        ctx.state.scenarioCache?.set(full.id, full);
        if (ctx.state.workspace === "synthesize" && state.scenario === full.id) render();
      }).catch(() => {});
    }
    const scWorldMismatch = Boolean(savedScMeta && w && (savedScMeta.world_id !== w.id || savedScMeta.world_version !== w.version));
    const scLoading = Boolean(isSavedSc && !savedScDoc);
    const recWorldMismatch =
      state.egoMode === "recorded" &&
      state.recording &&
      (state.recording.world_id !== w?.id || state.recording.world_version !== w?.version);
    const submitBlocked = overLimit || !w?.available || routeBlocked || modelBlocked || recBlocked || recWorldMismatch || scWorldMismatch || scLoading;
    const submitLabel = overLimit
      ? "超出 10,000 帧上限"
      : scWorldMismatch
        ? "所选编排场景属于其他地图"
        : scLoading
          ? "正在加载编排场景…"
          : routeBlocked
        ? "当前地图无参考路线"
        : modelBlocked
          ? "请先选择驾驶模型"
          : recBlocked
            ? "请先导入录制轨迹"
            : recWorldMismatch
              ? "录制与当前地图不匹配"
              : a1Ready
                ? "提交后台 GPU 批产"
                : "导出配方 JSON";

    el.innerHTML = `
      <div class="te-split">
        <!-- LEFT RECIPE RAIL -->
        <aside class="te-rail" aria-label="合成数据配置">
          <div class="te-sec">
            <div class="te-kicker">
              <span>SYNTHESIZE · 合成数据</span>
              <span class="te-tag te-tag-orange">CASE 2</span>
            </div>
            <h1 class="te-h1">${escapeHtml(w?.title || "—")}</h1>
          </div>

          <div class="te-sec">
            <div class="te-kicker">
              <span>1. Clip 与场景</span>
              <span class="mono" id="synth-fpc">${fpc} 帧 / Clip</span>
            </div>
            <div>
              <div class="te-kicker" style="margin-bottom:4px"><span>测试场景</span></div>
              ${renderScenarioSummary({
                selectedIds: [state.scenario],
                multiple: false,
                actionPrefix: "synth-sc",
                items: buildScenarioItems(ctx.state.savedScenarios, { forSynth: true, worlds: ctx.state.worlds }),
              })}
              ${scWorldMismatch ? `<div class="te-hint-box warn" style="margin-top:6px">该编排场景属于其他地图，请切换地图或更换场景。</div>` : ""}
            </div>
            <div>
              <div class="te-kicker" style="margin-bottom:4px"><span>主车驾驶方式</span></div>
              <div class="te-seg" role="tablist" aria-label="主车驾驶方式">
                ${[
                  ["route", "沿参考路线"],
                  ["model", "使用模型"],
                  ["recorded", "导入录制"],
                ].map(([k, lbl]) => `<button type="button" class="te-seg-btn ${state.egoMode === k ? "active" : ""}" data-ego-mode="${k}">${lbl}</button>`).join("")}
              </div>
            </div>
            ${state.egoMode === "route" ? (
              hasRoute
                ? `<p class="te-desc" style="font-size:11px">沿当前地图参考路线（${Number(w.route_length_m).toFixed(0)} m）自动行驶，可在下方「高级」叠加横向偏轨。</p>`
                : `<div class="te-hint-box warn">当前地图无参考路线，无法沿线自动行驶。请切到「使用模型」或「导入录制」。</div>`
            ) : state.egoMode === "model" ? `
              <div style="display:flex;gap:6px;align-items:center">
                <select class="te-select" data-synth="modelId" aria-label="选择采集模型" style="flex:1">
                  ${!state.modelId ? `<option value="">请选择模型…</option>` : ""}
                  ${realModels.length ? `
                    <optgroup label="已挂载驾驶模型">
                      ${realModels.map((m) => `<option value="${escapeHtml(m.id)}" ${state.modelId === m.id ? "selected" : ""}>${escapeHtml(m.name || m.id)}</option>`).join("")}
                    </optgroup>
                  ` : ""}
                  ${debugModels.length ? `
                    <optgroup label="内置调试探针">
                      ${debugModels.map((m) => `<option value="${escapeHtml(m.id)}" ${state.modelId === m.id ? "selected" : ""}>${escapeHtml(m.name || m.id)}</option>`).join("")}
                    </optgroup>
                  ` : ""}
                </select>
                <button type="button" class="te-btn te-btn-sm" data-action="refresh-models" style="padding:0 8px" title="刷新模型列表">↻</button>
              </div>
              <p class="te-desc" style="font-size:11px">由选定模型闭环驾驶并同步输出全套真值，适合失败样本回流（DAgger）。</p>
            ` : `
              <input type="file" id="synth-rec-file" accept=".json,application/json" hidden>
              <div class="te-btn-grid">
                <button type="button" class="te-btn te-btn-sm" data-action="pick-rec"><span>选择录制 JSON</span><span class="mono">+</span></button>
                <button type="button" class="te-btn te-btn-sm" data-action="go-record"><span>去实时试驾录制</span><span class="mono">→</span></button>
              </div>
              ${state.recording ? `
                <div class="te-hint-box ${recWorldMismatch ? "warn" : ""}" style="display:flex;justify-content:space-between;align-items:center;gap:8px">
                  <span>${escapeHtml(state.recordingName || "recording.json")} · ${state.recording.controls.length} 步（约 ${(state.recording.controls.length * state.recording.tick_ms / 1000).toFixed(1)} s）${recWorldMismatch ? " · 地图不匹配" : ""}</span>
                  <button type="button" class="te-btn te-btn-sm" style="height:22px;padding:0 6px;font-size:10.5px" data-action="clear-rec">清除</button>
                </div>
              ` : state.recordingError ? `
                <div class="te-hint-box warn">${escapeHtml(state.recordingError)}</div>
              ` : `
                <p class="te-desc" style="font-size:11px">先在「Studio · 02 实时试驾」流畅开一遍并点「送入合成数据」，或在此导入 <code>roadworld.controls.v1</code> JSON 离线出真值。</p>
              `}
            `}
            <div class="te-btn-grid">
              <div>
                <div class="te-kicker" style="margin-bottom:4px"><span>Clip 时长 (秒)</span></div>
                <input class="te-input mono" type="number" min="1" max="30" step="1" data-synth="durationS" value="${state.durationS}">
              </div>
              <div>
                <div class="te-kicker" style="margin-bottom:4px"><span>采样频率 (Hz)</span></div>
                <select class="te-select mono" data-synth="fps">
                  ${FPS_OPTIONS.map((f) => `<option value="${f}" ${Number(state.fps) === f ? "selected" : ""}>${f} Hz</option>`).join("")}
                </select>
              </div>
            </div>
            <p class="te-desc" style="font-size:11px">单条最长 30 s / 600 帧（${state.durationS} s × ${state.fps} Hz = ${fpc} 帧）。</p>
          </div>

          <div class="te-sec">
            <div class="te-kicker">
              <span>2. 原始传感器数据（Raw）</span>
              <span class="mono">${recipe.cameras.length} 相机 + LiDAR</span>
            </div>
            <div>
              <div class="te-kicker" style="margin-bottom:6px"><span>相机视角（可多选，至少 1 个）</span></div>
              <div class="te-chip-grid">
                ${CAMERA_VIEWS.map((c) => `
                  <button type="button" class="te-chip ${state.cameras.has(c.id) ? "active" : ""}" data-toggle-cam="${c.id}" aria-pressed="${state.cameras.has(c.id)}">
                    <span>${c.label}</span><span class="mono" style="font-size:10px;opacity:0.75">${c.id}</span>
                  </button>
                `).join("")}
              </div>
            </div>
            <div class="te-btn-grid">
              <div>
                <div class="te-kicker" style="margin-bottom:4px"><span>图像宽度 (px)</span></div>
                <select class="te-select mono" data-synth="width">
                  ${WIDTH_OPTIONS.map((px) => `<option value="${px}" ${Number(state.width) === px ? "selected" : ""}>${px} px</option>`).join("")}
                </select>
              </div>
              <div>
                <div class="te-kicker" style="margin-bottom:4px"><span>LiDAR 单圈步数</span></div>
                <select class="te-select mono" data-synth="lidarSteps">
                  ${LIDAR_STEPS_OPTIONS.map((st) => `<option value="${st}" ${Number(state.lidarSteps) === st ? "selected" : ""}>${st} steps</option>`).join("")}
                </select>
              </div>
            </div>
            <div>
              <div class="te-kicker" style="margin-bottom:4px"><span>LiDAR 返回模型</span></div>
              <select class="te-select mono" data-synth="lidarMode">
                <option value="geometric" ${state.lidarMode === "geometric" ? "selected" : ""}>geometric · 几何最近面</option>
                <option value="physical" ${state.lidarMode === "physical" ? "selected" : ""}>physical · 材质反射+Raydrop</option>
              </select>
            </div>
            <div class="te-hint-box">
              图像高度按相机内参比例自动匹配。当前 LiDAR 随相机采样时刻同步输出（每次 100 ms 窗口，<code>lidar.json</code>），暂不支持与相机分开设置独立 Hz。
            </div>
          </div>

          <div class="te-sec">
            <div class="te-kicker">
              <span>3. 标注信息（Labels）</span>
              <span class="mono">固定全量随帧产出</span>
            </div>
            <div class="te-gt-list">
              ${REAL_LABELS.map((item) => `
                <div class="te-gt-row">
                  <span>${item.name}</span>
                  <code>${item.file}</code>
                </div>
              `).join("")}
            </div>
            <p class="te-desc" style="font-size:11px">
              当前后端会固定一起写入以上 5 项真值以通过独立校验。密集光流与静态语义分割尚未实现，暂未提供。
            </p>
          </div>

          <div class="te-sec" style="border-bottom:0">
            <details class="te-details">
              <summary>高级：批量扰动与质检（${variantCount} 条 Clip）</summary>
              <div class="te-details-body">
                <div>
                  <div class="te-kicker" style="margin-bottom:4px"><span>横向偏轨扫参 (m)</span><span class="mono">${recipe.dimensions.offset_m.length} 组</span></div>
                  <input class="te-input mono" data-synth="lateralOffsets" value="${escapeHtml(state.lateralOffsets)}" placeholder="0 或 -1.0, 0, 1.0">
                </div>
                <div>
                  <div class="te-kicker" style="margin-bottom:4px"><span>航向扰动 (°)</span><span class="mono">${recipe.dimensions.yaw_deg.length} 组</span></div>
                  <input class="te-input mono" data-synth="yawPerturbDeg" value="${escapeHtml(state.yawPerturbDeg)}" placeholder="0 或 -2, 0, 2">
                </div>
                <div>
                  <div class="te-kicker" style="margin-bottom:4px"><span>曝光偏移 (EV)</span><span class="mono">${recipe.dimensions.exposure_ev.length} 组</span></div>
                  <input class="te-input mono" data-synth="exposureEv" value="${escapeHtml(state.exposureEv)}" placeholder="0 或 -0.5, 0, 0.5">
                </div>
                <div class="te-btn-grid">
                  <div>
                    <div class="te-kicker" style="margin-bottom:4px"><span>数据隔离域</span></div>
                    <select class="te-select mono" data-synth="split">
                      <option value="train" ${state.split === "train" ? "selected" : ""}>train</option>
                      <option value="val" ${state.split === "val" ? "selected" : ""}>val</option>
                      <option value="blind" ${state.split === "blind" ? "selected" : ""}>blind</option>
                    </select>
                  </div>
                  <div>
                    <div class="te-kicker" style="margin-bottom:4px"><span>低支撑帧处理</span></div>
                    <select class="te-select" data-synth="lowSupport">
                      <option value="mark" ${state.lowSupport === "mark" ? "selected" : ""}>标记保留</option>
                      <option value="filter" ${state.lowSupport === "filter" ? "selected" : ""}>自动过滤</option>
                    </select>
                  </div>
                </div>
                <div>
                  <div class="te-kicker" style="margin-bottom:4px"><span>最低实采支撑阈值</span><span class="mono">${Math.round(state.minSupportRatio * 100)}%</span></div>
                  <input class="te-range" type="range" min="0" max="1" step="0.05" data-synth="minSupportRatio" value="${state.minSupportRatio}">
                </div>
              </div>
            </details>
          </div>

          <div class="te-rail-foot">
            <button class="te-btn te-btn-orange" data-action="submit-batch" ${submitBlocked ? "disabled" : ""}>
              <span>${submitLabel}</span><span class="mono">→</span>
            </button>
            <div class="te-btn-grid">
              <button class="te-btn te-btn-sm" data-action="export-recipe"><span>导出 JSON</span><span class="mono">↓</span></button>
              <button class="te-btn te-btn-sm" data-action="copy-cli"><span>复制 CLI</span><span class="mono">COPY</span></button>
            </div>
          </div>
        </aside>

        <!-- RIGHT PREVIEW & SCALE DECK -->
        <section class="te-aperture-col" aria-label="抽检预览与数据规模">
          <div class="te-ruler-bar mono">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
              <span class="te-tag ${a1Ready ? "te-tag-orange" : "te-tag-dark"}">${a1Ready ? "GPU QUEUE READY" : "RECIPE ONLY"}</span>
              <span>${state.durationS}s @ ${state.fps}Hz</span>
              <span>${recipe.cameras.length} CAM · ${state.width}px</span>
              <span>LIDAR:${state.lidarMode.toUpperCase()}</span>
              <span>SPLIT:${state.split.toUpperCase()}</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px">
              <span>横移(m)</span>
              <input class="te-input mono" type="number" step="0.5" style="width:66px;height:28px" data-synth="previewLateralM" value="${state.previewLateralM}">
              <button class="te-btn te-btn-sm te-btn-dark" data-action="render-preview" ${state.previewLoading || !w?.available ? "disabled" : ""}>
                ${state.previewLoading ? "渲染中…" : "实时抽检一帧"}
              </button>
            </div>
          </div>

          <div class="te-aperture">
            ${previewSrc
              ? `<img src="${previewSrc}" alt="合成数据抽检预览">`
              : `<span class="mono" style="color:#888">NO PREVIEW</span>`}
            <div class="te-aperture-badge mono">${state.previewUrl ? "LIVE GPU 抽检" : "静态封面"} · ${recipe.cameras.length} 视角 · ${state.width}px</div>
            ${state.previewMeta ? `<div class="te-aperture-rec mono" style="background:rgba(14,15,17,0.86)">${escapeHtml(state.previewMeta)}</div>` : ""}
          </div>

          <div class="te-deck">
            <div class="te-deck-cell">
              <div class="te-kicker"><span>本次数据规模</span><span id="synth-batch-variants" class="mono">${variantCount} 条 Clip</span></div>
              <div id="synth-batch-frames" class="te-deck-big mono">${totalFrames.toLocaleString()} 帧</div>
              <div class="mono" style="font-size:11px;color:var(--ink-2)">${totalImages.toLocaleString()} 张相机图 · ${totalFrames.toLocaleString()} 帧 LiDAR</div>
            </div>

            <div class="te-deck-cell">
              <div class="te-kicker">
                <span>${state.activeJob ? `任务 #${String(state.activeJob.id).slice(0, 8).toUpperCase()}` : "预估体积（粗略估算）"}</span>
                <span class="mono">${state.activeJob ? String(state.activeJob.status).toUpperCase() : "未压缩估算"}</span>
              </div>
              ${state.activeJob ? `
                <div class="mono" style="font-size:12px">
                  进度 ${state.activeJob.completed ?? 0} / ${state.activeJob.total ?? totalFrames}
                  ${state.activeJob.samples_per_s ? ` · ${Number(state.activeJob.samples_per_s).toFixed(1)} 帧/s` : ""}
                </div>
                <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
                  ${state.activeJob.download ? `<a class="te-btn te-btn-sm te-btn-orange" href="${state.activeJob.download}">下载校验 ZIP</a>` : ""}
                  ${["queued", "running", "verifying"].includes(state.activeJob.status) ? `<button class="te-btn te-btn-sm" data-action="cancel-job">取消任务</button>` : ""}
                  ${state.activeJob.error ? `<span class="mono" style="font-size:10.5px;color:#c81e1e">${escapeHtml(state.activeJob.error)}</span>` : ""}
                </div>
              ` : `
                <div class="te-deck-big mono" id="synth-est-size">≈ ${estSize}</div>
                <div style="font-size:11px;color:var(--ink-2)">
                  ${state.previewError
                    ? `<span style="color:#c81e1e">${escapeHtml(state.previewError)}</span>`
                    : `含 RGB + 深度 + 实例 + 框/轨迹 + LiDAR`}
                </div>
              `}
            </div>

            <div class="te-deck-cell">
              <div class="te-kicker"><span>命令行复现</span><span class="mono">CLI</span></div>
              <pre class="te-code" style="max-height:66px;padding:6px 8px;font-size:10px">${escapeHtml(cliCmd)}</pre>
            </div>
          </div>
        </section>
      </div>
    `;

    el.querySelectorAll("[data-synth]").forEach((inp) => {
      const evName = inp.tagName === "SELECT" || inp.type === "range" ? "change" : "input";
      inp.addEventListener(evName, () => {
        const k = inp.dataset.synth;
        state[k] = inp.type === "number" || inp.type === "range" ? Number(inp.value) : inp.value;
        if (k === "previewLateralM") return;
        const preserveFocus = inp.tagName === "INPUT" && inp.type !== "range";
        const selStart = preserveFocus ? inp.selectionStart : null;
        render();
        if (preserveFocus) {
          const next = el.querySelector(`[data-synth="${k}"]`);
          if (next) {
            next.focus();
            if (selStart != null && next.setSelectionRange) {
              try { next.setSelectionRange(selStart, selStart); } catch { /* number input */ }
            }
          }
        }
      });
    });

    el.querySelectorAll("[data-toggle-cam]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.toggleCam;
        if (state.cameras.has(id)) {
          if (state.cameras.size <= 1) {
            ctx.toast("至少需要保留 1 个相机视角");
            return;
          }
          state.cameras.delete(id);
        } else {
          state.cameras.add(id);
        }
        render();
      });
    });

    el.querySelector("[data-synth-sc-open]")?.addEventListener("click", () => {
      openScenarioPicker({
        title: "选择合成场景",
        multiple: false,
        selectedIds: [state.scenario],
        items: buildScenarioItems(ctx.state.savedScenarios, { forSynth: true, worlds: ctx.state.worlds }),
        onConfirm: async (ids) => {
          if (ids[0]) {
            state.scenario = ids[0];
            if (state.scenario.startsWith("sc_") && !ctx.state.scenarioCache?.has(state.scenario)) {
              try {
                const full = await getScenario(state.scenario);
                ctx.state.scenarioCache?.set(full.id, full);
              } catch (e) {
                ctx.toast(`加载场景失败：${e.message}`);
              }
            }
          }
          render();
        },
        onDelete: async (id) => {
          try {
            await deleteScenario(id);
            ctx.state.scenarioCache?.delete(id);
            if (state.scenario === id) state.scenario = "straight";
            await ctx.refreshScenarios?.();
            ctx.toast("已删除场景");
          } catch (e) {
            ctx.toast(`删除失败：${e.message}`);
            throw e;
          }
        },
      });
    });

    el.querySelectorAll("[data-ego-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.egoMode = btn.dataset.egoMode;
        if (state.egoMode === "model" && !state.modelId && realModels.length) {
          state.modelId = realModels[0].id;
        }
        render();
      });
    });

    el.querySelector("[data-action='refresh-models']")?.addEventListener("click", async () => {
      await ctx.refreshModels?.();
      ctx.toast("已刷新模型列表");
    });

    el.querySelector("[data-action='pick-rec']")?.addEventListener("click", () => {
      el.querySelector("#synth-rec-file")?.click();
    });
    el.querySelector("#synth-rec-file")?.addEventListener("change", async (ev) => {
      const file = ev.target.files?.[0];
      if (!file) return;
      state.recordingError = null;
      try {
        const doc = JSON.parse(await file.text());
        if (doc?.schema !== "roadworld.controls.v1" || !Array.isArray(doc.controls) || !doc.controls.length) {
          throw new Error("请导入从「03 闭环驾驶」导出的 roadworld.controls.v1 轨迹 JSON");
        }
        state.recording = doc;
        state.recordingName = file.name;
        ctx.toast(`已载入 ${doc.controls.length} 步手动控制轨迹`);
      } catch (e) {
        state.recording = null;
        state.recordingName = "";
        state.recordingError = e.message;
      }
      render();
    });
    el.querySelector("[data-action='clear-rec']")?.addEventListener("click", () => {
      state.recording = null;
      state.recordingName = "";
      state.recordingError = null;
      render();
    });
    el.querySelector("[data-action='go-record']")?.addEventListener("click", () => {
      ctx.navigate("studio", "drive");
    });

    el.querySelector("[data-action='render-preview']")?.addEventListener("click", renderLivePreview);
    el.querySelector("[data-action='submit-batch']")?.addEventListener("click", submitBatchJob);
    el.querySelector("[data-action='export-recipe']")?.addEventListener("click", downloadRecipe);
    el.querySelector("[data-action='copy-cli']")?.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(cliCmd);
        ctx.toast("已复制命令行");
      } catch {
        ctx.toast("复制失败，请手动复制");
      }
    });
    el.querySelector("[data-action='cancel-job']")?.addEventListener("click", cancelActiveJob);
  }

  return { render };
}
