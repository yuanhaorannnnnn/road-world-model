/* Workspace 4: Synthesize — Swiss Hardware Synthetic Training Data Factory
 * Tactile toggle switches for 8 zero-cost GT channels, live GPU aperture preview,
 * per-pixel provenance guardrail, and seamless Task A1 batch queue integration.
 */
import {
  cancelSynthesizeJob,
  getSynthesizeJob,
  submitSynthesizeJob,
  worldQuery,
} from "./api.js";

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function createSynthesizeView(ctx) {
  const state = {
    lateralOffsets: "0.0, 1.0",
    yawPerturbDeg: "0, 2",
    resolution: "1280x720",
    fps: 10,
    framesPerVariant: 10,
    split: "train",
    lidarMode: "geometric",
    minSupportRatio: 0.25,
    outputs: {
      rgb: true,
      depth: true,
      lidar: true,
      boxes3d: true,
      segmentation: true,
      opticalFlow: false,
      trajectories: true,
      qualityMask: true,
    },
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

  function buildRecipe() {
    const w = ctx.currentWorld();
    const v = ctx.state.sharedVariation || {};
    const offsets = parseNums(state.lateralOffsets, [0]);
    const yaws = parseNums(state.yawPerturbDeg, [0]);
    const [width] = state.resolution.split("x").map(Number);
    const framesPerVariant = Math.max(1, Number(state.framesPerVariant) || 10);
    const totalSamples = offsets.length * yaws.length * framesPerVariant;
    const cameras = state.outputs.rgb ? ["front", "observer"] : ["front"];
    return {
      schema: "roadworld.synth-recipe.v1",
      world_id: w?.id || null,
      world_version: w?.version || null,
      split: state.split,
      scenario: "straight",
      path: "heading",
      dimensions: {
        offset_m: offsets,
        yaw_deg: yaws,
        traffic_speed_mps: [Number(v.actorSpeedMps || 2.0)],
        exposure_ev: [0],
        width: [width || 640],
        fps: [Number(state.fps) || 10],
      },
      cameras,
      frames_per_variant: framesPerVariant,
      max_samples: Math.max(totalSamples, 40),
      lidar_steps: 60,
      lidar_mode: state.lidarMode,
      min_support: Number(state.minSupportRatio),
      low_support: state.outputs.qualityMask ? "mark" : "filter",
    };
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
          ? ` · RGB SUPPORT ${(info.reprojection.supported_rgb_fraction * 100).toFixed(1)}%`
          : "";
        state.previewMeta = `LIVE GPU ${info.width}x${info.height} · LATERAL ${lat >= 0 ? "+" : ""}${lat.toFixed(1)}m · DEPTH ${depthCov}%${rgbSup}`;
      } else {
        state.previewMeta = `LIVE GPU FRAME · LATERAL ${lat >= 0 ? "+" : ""}${lat.toFixed(1)}m`;
      }
      ctx.toast("已完成真实 GPU 机位抽检渲染");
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
    ctx.toast("已导出 roadworld.synth-recipe.v1 配方");
  }

  function pollJob(jobId) {
    clearTimeout(state.jobPollTimer);
    state.jobPollTimer = setTimeout(async () => {
      try {
        const info = await getSynthesizeJob(jobId);
        state.activeJob = info;
        if (info.status === "completed") {
          ctx.toast(`批产完成并过独立校验（${info.completed}/${info.total} 帧）`);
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
      ctx.toast("后台批产接口待 Task A1 合入，已导出配方供无头 CLI 执行");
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
    const w = ctx.currentWorld();
    const recipe = buildRecipe();
    const variantCount =
      recipe.dimensions.offset_m.length *
      recipe.dimensions.yaw_deg.length;
    const totalFrames = variantCount * recipe.frames_per_variant;
    const enabledCount = Object.values(state.outputs).filter(Boolean).length;
    const a1Ready = Boolean(ctx.state.a1Caps?.synthesizeJobs);
    const previewSrc = state.previewUrl || (w?.available ? `/api/road/cover.jpg${worldQuery(w)}` : "");
    const cliCmd = `python -m tools.synthesize_batch --recipe roadworld-synth-${w?.id || "world"}.json --out .artifacts/synth-${w?.id || "run"}`;

    const gtChannels = [
      ["rgb", "多视角 RGB 光学帧"],
      ["depth", "米制深度 float32"],
      ["lidar", "物理级 LiDAR 点云"],
      ["boxes3d", "2D/3D 框与跟踪 ID"],
      ["segmentation", "实例 / 语义分割"],
      ["opticalFlow", "密集光流真值"],
      ["trajectories", "自车与周车轨迹"],
      ["qualityMask", "逐像素来源护栏掩码"],
    ];

    el.innerHTML = `
      <div class="te-split">
        <!-- LEFT RECIPE & TOGGLE RAIL -->
        <aside class="te-rail" aria-label="合成数据配方控制台">
          <div class="te-sec">
            <div class="te-kicker">
              <span>SYNTHESIZE · 合成数据工厂</span>
              <span class="te-tag te-tag-orange">CASE 2</span>
            </div>
            <h1 class="te-h1">${escapeHtml(w?.title || "—")}</h1>
            <div class="te-kicker">
              <span>横向偏轨扫参 (m)</span>
              <span class="mono">${recipe.dimensions.offset_m.length} STEPS</span>
            </div>
            <input class="te-input mono" data-synth="lateralOffsets" value="${escapeHtml(state.lateralOffsets)}">

            <div class="te-kicker">
              <span>航向扰动 (°)</span>
              <span class="mono">${recipe.dimensions.yaw_deg.length} STEPS</span>
            </div>
            <input class="te-input mono" data-synth="yawPerturbDeg" value="${escapeHtml(state.yawPerturbDeg)}">

            <div class="te-btn-grid">
              <div>
                <div class="te-kicker" style="margin-bottom:4px"><span>分辨率</span></div>
                <select class="te-select mono" data-synth="resolution">
                  ${["3840x2160", "1920x1280", "1280x720", "640x400"].map((r) => `<option value="${r}" ${state.resolution === r ? "selected" : ""}>${r}</option>`).join("")}
                </select>
              </div>
              <div>
                <div class="te-kicker" style="margin-bottom:4px"><span>单变体帧数</span></div>
                <input class="te-input mono" type="number" min="1" max="600" data-synth="framesPerVariant" value="${state.framesPerVariant}">
              </div>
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
                <div class="te-kicker" style="margin-bottom:4px"><span>LiDAR 模型</span><span class="mono">B3</span></div>
                <select class="te-select mono" data-synth="lidarMode">
                  <option value="geometric" ${state.lidarMode === "geometric" ? "selected" : ""}>geometric</option>
                  <option value="physical" ${state.lidarMode === "physical" ? "selected" : ""}>physical</option>
                </select>
              </div>
            </div>
            <div>
              <div class="te-kicker" style="margin-bottom:4px"><span>最低实采支撑</span><span class="mono">${Math.round(state.minSupportRatio * 100)}%</span></div>
              <input class="te-range" type="range" min="0.1" max="1" step="0.05" data-synth="minSupportRatio" value="${state.minSupportRatio}">
            </div>
          </div>

          <div class="te-sec">
            <div class="te-kicker">
              <span>ZERO-COST GT · 零成本真值通道</span>
              <span class="mono">${enabledCount} / ${gtChannels.length} ON</span>
            </div>
            <div>
              ${gtChannels.map(([k, lbl]) => `
                <div class="te-toggle-row">
                  <span>${lbl}</span>
                  <button class="te-toggle ${state.outputs[k] ? "on" : ""}" role="switch" aria-checked="${Boolean(state.outputs[k])}" aria-label="${lbl}" data-toggle-out="${k}"></button>
                </div>
              `).join("")}
            </div>
          </div>

          <div class="te-sec" style="margin-top:auto;border-bottom:0">
            <button class="te-btn te-btn-orange" data-action="submit-batch">
              <span>${a1Ready ? "提交后台 GPU 批产队列" : "导出配方 JSON · V1"}</span><span class="mono">→</span>
            </button>
            <div class="te-btn-grid">
              <button class="te-btn te-btn-sm" data-action="export-recipe"><span>导出 JSON</span><span class="mono">↓</span></button>
              <button class="te-btn te-btn-sm" data-action="copy-cli"><span>复制 CLI</span><span class="mono">COPY</span></button>
            </div>
          </div>
        </aside>

        <!-- RIGHT WYSIWYG GPU APERTURE & BATCH DECK -->
        <section class="te-aperture-col" aria-label="同内核 GPU 抽检与批产面板">
          <div class="te-ruler-bar mono">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
              <span class="te-tag ${a1Ready ? "te-tag-orange" : "te-tag-dark"}">${a1Ready ? "A1 QUEUE ONLINE" : "RECIPE + LIVE PROBE READY"}</span>
              <span>SPLIT:${state.split.toUpperCase()}</span>
              <span>LIDAR:${state.lidarMode.toUpperCase()}</span>
              <span>RES:${state.resolution}</span>
              <span>SHA:${escapeHtml((w?.version || "—").slice(0, 10))}</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px">
              <span>LATERAL(m)</span>
              <input class="te-input mono" type="number" step="0.5" style="width:66px;height:28px" data-synth="previewLateralM" value="${state.previewLateralM}">
              <button class="te-btn te-btn-sm te-btn-dark" data-action="render-preview" ${state.previewLoading || !w?.available ? "disabled" : ""}>
                ${state.previewLoading ? "渲染中…" : "实时抽检一帧"}
              </button>
            </div>
          </div>

          <div class="te-aperture">
            ${previewSrc
              ? `<img src="${previewSrc}" alt="GPU 合成数据抽检预览">`
              : `<span class="mono" style="color:#888">NO WORLD SIGNAL</span>`}
            <div class="te-aperture-badge mono">WYSIWYG KERNEL · ${state.resolution} · ${enabledCount} CHANNELS</div>
            <div class="te-aperture-rec mono">PROVENANCE GUARDRAIL ≥ ${Math.round(state.minSupportRatio * 100)}%</div>
          </div>

          <div class="te-deck">
            <div class="te-deck-cell">
              <div class="te-kicker"><span>BATCH SCALE</span><span id="synth-batch-variants" class="mono">${variantCount} VARIANTS</span></div>
              <div id="synth-batch-frames" class="te-deck-big mono">${totalFrames.toLocaleString()}</div>
              <div class="mono" style="font-size:11px;color:var(--ink-2)">MULTIMODAL FRAMES</div>
            </div>

            <div class="te-deck-cell">
              <div class="te-kicker">
                <span>${state.activeJob ? `JOB ${String(state.activeJob.id).slice(0, 8).toUpperCase()}` : "REALISM GUARDRAIL · 真实度护栏"}</span>
                <span class="mono">${state.activeJob ? String(state.activeJob.status).toUpperCase() : state.outputs.qualityMask ? "ACTIVE" : "OFF"}</span>
              </div>
              ${state.activeJob ? `
                <div class="mono" style="font-size:12px">
                  进度 ${state.activeJob.completed ?? 0} / ${state.activeJob.total ?? totalFrames}
                  ${state.activeJob.samples_per_s ? ` · ${Number(state.activeJob.samples_per_s).toFixed(1)} samples/s` : ""}
                </div>
                <div style="display:flex;gap:6px;align-items:center">
                  ${state.activeJob.download ? `<a class="te-btn te-btn-sm te-btn-orange" href="${state.activeJob.download}">下载校验 ZIP</a>` : ""}
                  ${["queued", "running", "verifying"].includes(state.activeJob.status) ? `<button class="te-btn te-btn-sm" data-action="cancel-job">取消任务</button>` : ""}
                  ${state.activeJob.error ? `<span class="mono" style="font-size:10.5px;color:#c81e1e">${escapeHtml(state.activeJob.error)}</span>` : ""}
                </div>
              ` : `
                <p class="te-desc" style="font-size:11.5px;line-height:1.5">
                  每帧附带像素级来源掩码（实采观测 / 跨视角 / 生成 / 未知），低于 <strong>${Math.round(state.minSupportRatio * 100)}%</strong> 支撑比的帧自动标记/拦截。
                </p>
                ${state.previewError
                  ? `<span class="mono" style="font-size:10.5px;color:#c81e1e">${escapeHtml(state.previewError)}</span>`
                  : state.previewMeta
                    ? `<span class="mono" style="font-size:10.5px;color:var(--ink-2)">${escapeHtml(state.previewMeta)}</span>`
                    : `<span class="mono" style="font-size:10.5px;color:var(--ink-2)">SAME KERNEL AS EVALUATE</span>`}
              `}
            </div>

            <div class="te-deck-cell">
              <div class="te-kicker"><span>HEADLESS CLI</span><span class="mono">HIGH THROUGHPUT</span></div>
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
        if (inp.tagName === "SELECT" || inp.type === "range") {
          render();
        } else {
          const r = buildRecipe();
          const vc = r.dimensions.offset_m.length * r.dimensions.yaw_deg.length;
          const tf = vc * r.frames_per_variant;
          const vEl = el.querySelector("#synth-batch-variants");
          const fEl = el.querySelector("#synth-batch-frames");
          if (vEl) vEl.textContent = `${vc} VARIANTS`;
          if (fEl) fEl.textContent = tf.toLocaleString();
        }
      });
    });
    el.querySelectorAll("[data-toggle-out]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.toggleOut;
        state.outputs[k] = !state.outputs[k];
        render();
      });
    });
    const rp = el.querySelector("[data-action='render-preview']");
    if (rp) rp.addEventListener("click", () => renderLivePreview());
    const er = el.querySelector("[data-action='export-recipe']");
    if (er) er.addEventListener("click", () => downloadRecipe());
    const sb = el.querySelector("[data-action='submit-batch']");
    if (sb) sb.addEventListener("click", () => submitBatchJob());
    const cj = el.querySelector("[data-action='cancel-job']");
    if (cj) cj.addEventListener("click", () => cancelActiveJob());
    const cc = el.querySelector("[data-action='copy-cli']");
    if (cc) {
      cc.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(cliCmd);
          ctx.toast("已复制无头批产命令");
        } catch {
          ctx.toast("请手动复制右侧命令");
        }
      });
    }
  }

  return { render };
}
