/* Workspace 3: Evaluate — Swiss Data Matrix for Model Hub, N×M×K Closed-Loop Batch Runs & Causal Forensics */
import {
  cancelEvaluateJob,
  getEvaluateJob,
  listComparisons,
  listEvaluateJobs,
  probeModel,
  runInputProbeExperiment,
  runScanExperiment,
  runTransferSweep,
  submitEvaluateJob,
  worldQuery,
} from "./api.js";

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function fmtSec(v) {
  return v != null && Number.isFinite(Number(v)) ? `${Number(v).toFixed(2)} s` : "—";
}

export function createEvaluateView(ctx) {
  const state = {
    tab: "models", // models | runs | compare
    runningProbe: false,
    probeType: "image",
    probeResult: null,
    probeError: null,
    selectedWorlds: new Set(),
    selectedModels: new Set(),
    selectedScenarios: new Set(["straight", "cutin"]),
    sweepPath: "heading",
    sweepOffsetM: 0.0,
    durationS: 6.0,
    lidarMode: "geometric",
    sweepRunning: false,
    sweepResult: null,
    sweepError: null,
    activeMatrixJob: null,
    matrixPollTimer: null,
    matrixJobs: [],
    comparisons: [],
    compLoaded: false,
  };

  function ensureDefaults() {
    if (!state.selectedWorlds.size && ctx.state.worlds?.length) {
      for (const w of ctx.state.worlds.filter((x) => !x.visual_parent && x.available).slice(0, 3)) {
        state.selectedWorlds.add(w.id);
      }
    }
    const hubModels = (ctx.state.a1Caps?.models || []).filter((m) => m.id !== "human");
    if (!state.selectedModels.size && hubModels.length) {
      const externals = hubModels.filter((m) => m.kind === "http_external");
      const picks = externals.length >= 2 ? externals.slice(0, 3) : hubModels.slice(0, 2);
      for (const m of picks) state.selectedModels.add(m.id);
    }
  }

  async function refreshComparisons() {
    try {
      const data = await listComparisons();
      state.comparisons = Array.isArray(data) ? data : (data?.comparisons || data?.recent || []);
      state.compLoaded = true;
    } catch {
      state.comparisons = ctx.state.catalog?.recent || [];
      state.compLoaded = true;
    }
    if (ctx.state.a1Caps?.evalMatrix) {
      try {
        const ej = await listEvaluateJobs();
        state.matrixJobs = Array.isArray(ej?.jobs) ? ej.jobs : [];
        if (!state.activeMatrixJob && state.matrixJobs.length) {
          state.activeMatrixJob = await getEvaluateJob(state.matrixJobs[0].id);
        }
      } catch {
        // optional
      }
    }
    if (ctx.state.workspace === "evaluate" && (state.tab === "compare" || state.tab === "runs")) render();
  }

  async function runProbe(kind) {
    const w = ctx.currentWorld();
    if (!w?.available || state.runningProbe) return;
    state.runningProbe = true;
    state.probeError = null;
    state.probeResult = null;
    render();
    try {
      let res;
      if (kind === "hub" && ctx.state.a1Caps?.modelHub) {
        const models = ctx.state.a1Caps.models || [];
        const target = models.find((m) => m.id === state.probeType) || models.find((m) => m.id !== "human") || models[0];
        if (!target) throw new Error("未找到可检模型");
        res = await probeModel({
          model_id: target.id,
          sha256: target.sha256,
          world_id: w.id,
          world_version: w.version,
        });
      } else {
        res = kind === "scan"
          ? await runScanExperiment(w)
          : await runInputProbeExperiment(w, state.probeType);
      }
      state.probeResult = { kind, world: w.title, data: res };
      ctx.toast(res?.verdict ? `Model Hub 信号判定：${res.verdict}` : "信号通路反作弊自检完成");
    } catch (e) {
      state.probeError = e.message;
    } finally {
      state.runningProbe = false;
      render();
    }
  }

  function pollMatrixJob(jobId) {
    clearTimeout(state.matrixPollTimer);
    state.matrixPollTimer = setTimeout(async () => {
      try {
        const detail = await getEvaluateJob(jobId);
        state.activeMatrixJob = detail;
        if (detail.status === "completed") {
          state.sweepRunning = false;
          ctx.toast(`批量矩阵评测完成（${detail.counts?.completed ?? 0} 完成）`);
        } else if (detail.status === "failed") {
          state.sweepRunning = false;
          state.sweepError = detail.error || "matrix job failed";
          ctx.toast(`批量评测失败：${state.sweepError}`);
        } else if (detail.status === "cancelled") {
          state.sweepRunning = false;
          ctx.toast("批量评测已取消");
        } else {
          pollMatrixJob(jobId);
        }
        if (ctx.state.workspace === "evaluate") render();
      } catch (e) {
        state.sweepRunning = false;
        state.sweepError = e.message;
        if (ctx.state.workspace === "evaluate") render();
      }
    }, 550);
  }

  async function cancelMatrix() {
    if (!state.activeMatrixJob?.id) return;
    try {
      await cancelEvaluateJob(state.activeMatrixJob.id);
      ctx.toast("已发送取消指令");
      pollMatrixJob(state.activeMatrixJob.id);
    } catch (e) {
      ctx.toast(`取消失败：${e.message}`);
    }
  }

  async function runBatchEval() {
    const worldIds = Array.from(state.selectedWorlds);
    if (!worldIds.length || state.sweepRunning) return;
    state.sweepRunning = true;
    state.sweepError = null;
    state.sweepResult = null;
    render();
    try {
      if (ctx.state.a1Caps?.evalMatrix) {
        const allWorlds = ctx.state.worlds || [];
        const allModels = ctx.state.a1Caps?.models || [];
        const worlds = worldIds
          .map((id) => allWorlds.find((w) => w.id === id))
          .filter(Boolean)
          .map((w) => ({ id: w.id, version: w.version }));
        const models = Array.from(state.selectedModels)
          .map((id) => allModels.find((m) => m.id === id))
          .filter(Boolean)
          .map((m) => ({ id: m.id, sha256: m.sha256 }));
        if (!models.length) throw new Error("请至少勾选一个被测模型");
        const scList = Array.from(state.selectedScenarios);
        if (!scList.length) throw new Error("请至少勾选一个评测场景");
        const v = ctx.state.sharedVariation || {};
        const scenarios = scList.map((sc) => ({
          id: `${sc}-${state.sweepPath}`,
          scenario: sc,
          path: state.sweepPath,
          offset_m: Number(state.sweepOffsetM) || 0,
          duration_s: Number(state.durationS || v.durationS || 6.0),
        }));
        const job = await submitEvaluateJob({
          schema: "roadworld.eval-matrix.v1",
          worlds,
          scenarios,
          models,
          lidar_mode: state.lidarMode,
        });
        state.activeMatrixJob = job;
        ctx.toast(`已提交 ${worlds.length}×${scenarios.length}×${models.length} 闭环矩阵任务`);
        render();
        if (job.id) pollMatrixJob(job.id);
        return;
      }

      const v = ctx.state.sharedVariation || {};
      const res = await runTransferSweep(worldIds, {
        path: state.sweepPath,
        offset_m: Number(state.sweepOffsetM),
        other_speed_mps: Number(v.actorSpeedMps || 4.0),
        trigger_gap_m: Number(v.triggerGapM || 16.0),
        duration_s: Number(v.durationS || 10.0),
      });
      state.sweepResult = res;
      state.sweepRunning = false;
      ctx.toast(`跨世界批量评测完成（${worldIds.length} 个世界）`);
      render();
    } catch (e) {
      state.sweepError = e.message;
      state.sweepRunning = false;
      render();
    }
  }

  function renderLeftControls() {
    const w = ctx.currentWorld();
    const qs = worldQuery(w);
    const a1Ready = Boolean(ctx.state.a1Caps?.modelHub);
    const matrixReady = Boolean(ctx.state.a1Caps?.evalMatrix);

    if (state.tab === "models") {
      const hubModels = (ctx.state.a1Caps?.models || []).filter((m) => m.id !== "human");
      if (a1Ready && hubModels.length && !hubModels.some((m) => m.id === state.probeType)) {
        state.probeType = hubModels[0].id;
      }
      return `
        <div class="te-sec">
          <div class="te-kicker">
            <span>ANTI-SHORTCUT PROBE</span>
            <span class="te-tag ${a1Ready ? "te-tag-orange" : ""}">${a1Ready ? "MODEL HUB LIVE" : "BASELINE"}</span>
          </div>
          <p class="te-desc">在当前世界（<strong>${escapeHtml(w?.title || "—")}</strong>）执行 5 条件传感器干预，核验模型是否真正依赖相机/LiDAR 而非 Ego-Status 捷径。</p>
          <select class="te-select" data-action="probe-type" aria-label="选择待检模型">
            ${a1Ready && hubModels.length
              ? hubModels.map((m) => `<option value="${escapeHtml(m.id)}" ${state.probeType === m.id ? "selected" : ""}>${escapeHtml(m.name)} (${escapeHtml(m.kind)})</option>`).join("")
              : `<option value="image" ${state.probeType === "image" ? "selected" : ""}>亮度探针（相机图像通路）</option>
                 <option value="scan" ${state.probeType === "scan" ? "selected" : ""}>扫描示例（LiDAR 通路）</option>`}
          </select>
          <button class="te-btn te-btn-orange" data-action="run-inputs-probe" ${state.runningProbe || !w?.available ? "disabled" : ""}>
            <span>${state.runningProbe ? "执行 5 条件干预中…" : a1Ready ? "运行 Model Hub 5 条件自检" : "运行 5 组输入干预自检"}</span><span class="mono">▶</span>
          </button>
          <button class="te-btn" data-action="run-scan-probe" ${state.runningProbe || !w?.available ? "disabled" : ""}>
            <span>运行 4 组扫描制动对照</span><span class="mono">→</span>
          </button>
          ${state.probeError ? `<div class="te-tag te-tag-orange">${escapeHtml(state.probeError)}</div>` : ""}
        </div>

        <div class="te-sec" style="border-bottom:0">
          <div class="te-kicker"><span>EVALUATION PROTOCOL</span><span class="mono">STRICT</span></div>
          <p class="te-desc">评测铁律：不以规则示例控制器冒充已训练驾驶模型；固定世界 SHA-256、物理步 10 ms 与 30 ms 执行延迟。</p>
          <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:4px">
            <span class="te-tag mono">COLLIDER: ${escapeHtml((ctx.state.status?.physics?.collider_model || "compound").toUpperCase())}</span>
            <span class="te-tag mono">LIDAR: ${escapeHtml((ctx.state.status?.lidar?.mode || "geometric").toUpperCase())}</span>
          </div>
        </div>
      `;
    }

    if (state.tab === "runs") {
      ensureDefaults();
      const worlds = (ctx.state.worlds || []).filter((x) => !x.visual_parent && x.available);
      const models = (ctx.state.a1Caps?.models || []).filter((m) => m.id !== "human");
      const totalCells =
        state.selectedWorlds.size *
        Math.max(1, state.selectedScenarios.size) *
        Math.max(1, matrixReady ? state.selectedModels.size : 1);

      return `
        ${matrixReady ? `
          <div class="te-sec">
            <div class="te-kicker">
              <span>01 / MODELS · 参评模型</span>
              <span class="mono">${state.selectedModels.size} / ${models.length}</span>
            </div>
            <div class="te-check-list" style="max-height:145px;overflow-y:auto">
              ${models.map((m) => `
                <div class="te-check-item">
                  <label>
                    <input type="checkbox" data-pick-model="${escapeHtml(m.id)}" ${state.selectedModels.has(m.id) ? "checked" : ""}>
                    <span>${escapeHtml(m.name || m.id)}</span>
                  </label>
                  <span class="mono" style="font-size:10px;color:var(--ink-2)">${escapeHtml(m.kind || "")}</span>
                </div>
              `).join("")}
            </div>
          </div>
        ` : ""}

        <div class="te-sec">
          <div class="te-kicker">
            <span>${matrixReady ? "02 / WORLDS · 目标世界" : "TARGET WORLDS · 批量矩阵"}</span>
            <span class="mono">${state.selectedWorlds.size} / ${worlds.length}</span>
          </div>
          <div class="te-check-list" style="max-height:170px;overflow-y:auto">
            ${worlds.map((item) => `
              <div class="te-check-item">
                <label>
                  <input type="checkbox" data-pick-world="${escapeHtml(item.id)}" ${state.selectedWorlds.has(item.id) ? "checked" : ""}>
                  <span>${escapeHtml(item.title)}</span>
                </label>
                <span class="mono" style="font-size:10.5px;color:var(--ink-2)">${escapeHtml(item.renderer || "")}</span>
              </div>
            `).join("")}
          </div>
        </div>

        <div class="te-sec" style="border-bottom:0">
          ${matrixReady ? `
            <div class="te-kicker"><span>03 / SCENARIOS · 评测场景</span><span class="mono">${totalCells} CELLS</span></div>
            <div class="te-check-list">
              ${[
                ["straight", "直行前车跟驰 (straight)"],
                ["cutin", "旁车切入博弈 (cutin)"],
                ["collision", "静止障碍避撞 (collision)"],
              ].map(([k, lbl]) => `
                <div class="te-check-item">
                  <label>
                    <input type="checkbox" data-pick-scenario="${k}" ${state.selectedScenarios.has(k) ? "checked" : ""}>
                    <span>${lbl}</span>
                  </label>
                </div>
              `).join("")}
            </div>
          ` : ""}
          <div class="te-btn-grid">
            <div>
              <div class="te-kicker" style="margin-bottom:4px"><span>行驶参考线</span></div>
              <select class="te-select" data-action="sweep-path">
                <option value="heading" ${state.sweepPath === "heading" ? "selected" : ""}>沿起点航向</option>
                <option value="route" ${state.sweepPath === "route" ? "selected" : ""}>沿参考轨迹</option>
              </select>
            </div>
            <div>
              <div class="te-kicker" style="margin-bottom:4px"><span>单次时长 s</span></div>
              <input class="te-input mono" type="number" step="1" min="2" max="30" data-action="sweep-duration" value="${state.durationS}">
            </div>
          </div>
          ${matrixReady ? `
            <div>
              <div class="te-kicker" style="margin-bottom:4px"><span>LiDAR 返回模型</span><span class="mono">B3</span></div>
              <select class="te-select mono" data-action="sweep-lidar-mode">
                <option value="geometric" ${state.lidarMode === "geometric" ? "selected" : ""}>geometric · 几何最近面</option>
                <option value="physical" ${state.lidarMode === "physical" ? "selected" : ""}>physical · 材质反射+Raydrop</option>
              </select>
            </div>
          ` : ""}
          <button class="te-btn te-btn-orange" data-action="run-sweep" ${state.sweepRunning || !state.selectedWorlds.size ? "disabled" : ""}>
            <span>${state.sweepRunning ? "批量执行中…" : matrixReady ? `发起 ${totalCells} 格闭环矩阵` : "发起跨世界批量评测"}</span><span class="mono">▶</span>
          </button>
          <button class="te-btn te-btn-sm" data-modal-title="高级跨世界评测队列" data-modal-url="/benchmark.html${qs}">
            <span>高级评测计划队列</span><span class="mono">↗</span>
          </button>
          ${state.sweepError ? `<div class="te-tag te-tag-orange">${escapeHtml(state.sweepError)}</div>` : ""}
        </div>
      `;
    }

    return `
      <div class="te-sec">
        <div class="te-kicker"><span>CAUSAL FORENSICS · 1.3</span><span class="mono">CHAIN</span></div>
        <p class="te-desc">追踪 <strong>传感器输入 → 模型指令 → +30 ms 执行延迟 → 物理后果</strong> 的首次差异链，输出离线断网可复核 HTML/ZIP 证据包。</p>
        <button class="te-btn te-btn-orange" data-modal-title="反事实时间分支 · ${escapeHtml(w?.title || "")}" data-modal-url="/futures.html${qs}">
          <span>打开反事实时间分支</span><span class="mono">↗</span>
        </button>
        <button class="te-btn" data-action="refresh-comp"><span>刷新矩阵与对照记录</span><span class="mono">↻</span></button>
      </div>
      ${state.matrixJobs.length ? `
        <div class="te-sec" style="border-bottom:0">
          <div class="te-kicker"><span>MATRIX JOBS · 历史矩阵</span><span class="mono">${state.matrixJobs.length}</span></div>
          <div class="te-check-list">
            ${state.matrixJobs.slice(0, 6).map((j) => `
              <button class="te-world-row ${state.activeMatrixJob?.id === j.id ? "active" : ""}" style="padding:8px 10px" data-load-matrix="${escapeHtml(j.id)}">
                <span class="te-row-idx mono">${escapeHtml(String(j.id).slice(0, 4))}</span>
                <div style="min-width:0">
                  <div class="te-row-title mono" style="font-size:11.5px">${escapeHtml(String(j.status || "").toUpperCase())}</div>
                  <div class="te-row-sub mono">${j.completed ?? 0}/${j.total ?? 0} cells</div>
                </div>
              </button>
            `).join("")}
          </div>
        </div>
      ` : ""}
    `;
  }

  function renderDivergenceCards(job) {
    const divs = job?.divergences || [];
    if (!divs.length) return "";
    const cellById = Object.fromEntries((job.cells || []).map((c) => [c.id, c]));
    const reportUrl = job.report || job.report_url;
    return `
      <section class="te-sheet">
        <div class="te-sheet-head">
          <span class="mono" style="font-weight:700">FIRST-DIVERGENCE CAUSAL CHAIN · 模型首次差异归因</span>
          <div style="display:flex;gap:6px;align-items:center">
            <span class="te-tag te-tag-orange">${divs.length} PAIRS</span>
            ${reportUrl ? `<a class="te-btn te-btn-sm te-btn-dark" href="${reportUrl}" target="_blank">离线归因 HTML</a>` : ""}
            ${job.download ? `<a class="te-btn te-btn-sm" href="${job.download}">下载 ZIP</a>` : ""}
          </div>
        </div>
        <div class="te-sheet-body" style="gap:16px">
          ${divs.map((d) => {
            const ca = cellById[d.a] || {};
            const cb = cellById[d.b] || {};
            const labelA = d.kind === "scenario" ? `${ca.model || d.a} · ${ca.scenario || ""}` : (ca.model || d.a);
            const labelB = d.kind === "scenario" ? `${cb.model || d.b} · ${cb.scenario || ""}` : (cb.model || d.b);
            const cmdStr = d.command_delta
              ? `Δsteer ${Number(d.command_delta.steering_rad || 0).toFixed(3)} · Δthr ${Number(d.command_delta.throttle || 0).toFixed(2)} · Δbrk ${Number(d.command_delta.brake || 0).toFixed(2)}`
              : "未检出控制分叉";
            const outGap = d.outcome_delta?.min_center_distance_m;
            const outStr = outGap != null ? `Δ最小距 ${outGap >= 0 ? "+" : ""}${Number(outGap).toFixed(2)} m` : (d.outcome_delta?.terminal || []).join(" / ");
            const actT = d.actuation_s ?? d.scheduled_actuation_s;
            return `
            <div style="display:flex;flex-direction:column;gap:10px;padding-bottom:14px;border-bottom:1px solid var(--line)">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
                <strong style="font-size:13.5px">${escapeHtml(d.world || ca.world || "—")} · ${escapeHtml(d.kind === "model" ? (ca.scenario || "—") : "场景反事实对照")}</strong>
                <div style="display:flex;gap:6px;align-items:center">
                  ${d.same_inputs_through_command ? `<span class="te-tag">SAME INPUT → DIFF CMD</span>` : ""}
                  <span class="te-tag te-tag-dark">A: ${escapeHtml(labelA)}</span>
                  <span class="mono" style="font-size:11px">VS</span>
                  <span class="te-tag te-tag-orange">B: ${escapeHtml(labelB)}</span>
                </div>
              </div>
              <div class="te-causal-grid mono">
                <div class="te-causal-step">
                  <div class="te-kicker"><span>01 INPUT DIFF</span></div>
                  <strong style="font-size:16px">${fmtSec(d.first_input_diff_s)}</strong>
                  <span style="font-size:10.5px;color:var(--ink-2)">${d.input_channels?.length ? d.input_channels.join(", ") : "同输入"}</span>
                </div>
                <div class="te-causal-step highlight">
                  <div class="te-kicker"><span>02 COMMAND DIFF</span></div>
                  <strong style="font-size:16px">${fmtSec(d.first_command_diff_s)}</strong>
                  <span style="font-size:10.5px;opacity:0.84">${escapeHtml(cmdStr)}</span>
                </div>
                <div class="te-causal-step">
                  <div class="te-kicker"><span>03 ACTUATION (+${d.actuator_delay_ms ?? 30}MS)</span></div>
                  <strong style="font-size:16px">${fmtSec(actT)}</strong>
                  <span style="font-size:10.5px;color:var(--ink-2)">${d.actuation_s != null ? "执行器实际生效" : "计划生效时刻"}</span>
                </div>
                <div class="te-causal-step">
                  <div class="te-kicker"><span>04 PHYSICS OUTCOME</span></div>
                  <strong style="font-size:16px">${fmtSec(d.first_motion_diff_s)}</strong>
                  <span style="font-size:10.5px;color:var(--ink-2)">${escapeHtml(outStr || "运动分离")}</span>
                </div>
              </div>
              ${d.thumbnails?.a && d.thumbnails?.b ? `
                <div class="te-pair-frames">
                  <div class="te-pair-frame">
                    <img src="data:image/jpeg;base64,${d.thumbnails.a}" alt="Model A frame">
                    <div class="te-pair-cap mono"><span>A · ${escapeHtml(labelA)}</span><span>${fmtSec(d.thumbnails.time_s)}</span></div>
                  </div>
                  <div class="te-pair-frame">
                    <img src="data:image/jpeg;base64,${d.thumbnails.b}" alt="Model B frame">
                    <div class="te-pair-cap mono"><span>B · ${escapeHtml(labelB)}</span><span>${fmtSec(d.thumbnails.time_s)}</span></div>
                  </div>
                </div>
              ` : ""}
            </div>
          `;
          }).join("")}
        </div>
      </section>
    `;
  }

  function renderRightContent() {
    const st = ctx.state.status || {};
    const activeProvider = st.control_source?.provider || st.components?.control_source?.provider || "manual";
    const a1Ready = Boolean(ctx.state.a1Caps?.modelHub);

    if (state.tab === "models") {
      const models = a1Ready && ctx.state.a1Caps.models.length
        ? ctx.state.a1Caps.models.map((m) => ({
            id: m.id,
            name: m.name || m.id,
            kind: m.kind || "plugin",
            status: m.kind === "http_external" ? "HTTP LIVE" : m.id === "human" ? "HUMAN" : "REGISTERED",
            sensors: Array.isArray(m.sensors) && m.sensors.length ? m.sensors.join(" · ").toUpperCase() : "BUS ONLY",
            note: `v:${m.version || "1"} · sha256:${String(m.sha256 || "").slice(0, 12)}${m.endpoint ? ` · ${m.endpoint}` : ""}`,
          }))
        : [
            {
              id: "active-runtime",
              name: `运行时控制源 (${activeProvider})`,
              kind: activeProvider === "manual" ? "HUMAN" : "PLUGIN",
              status: "ACTIVE",
              sensors: "GPU CAM 10Hz · LIDAR 10Hz · BUS",
              note: "由启动 --components 挂载；外部已训练模型可通过 --model-endpoint 挂载。",
            },
          ];

      return `
        <section class="te-sheet">
          <div class="te-sheet-head">
            <span class="mono" style="font-weight:700">01 / MODEL HUB · 被测算法与控制源</span>
            <span class="te-tag ${a1Ready ? "te-tag-orange" : ""}">${a1Ready ? "MODEL HUB READY" : "BASELINE"}</span>
          </div>
          <div style="overflow-x:auto">
            <table class="te-table">
              <thead>
                <tr><th>ID</th><th>控制源 / 模型</th><th>传感器观测接口</th><th>状态</th><th>版本与摘要</th></tr>
              </thead>
              <tbody>
                ${models.map((m) => `
                  <tr>
                    <td class="mono">${escapeHtml(m.id || "—")}</td>
                    <td><strong>${escapeHtml(m.name)}</strong></td>
                    <td class="mono" style="font-size:11px;color:var(--ink-2)">${escapeHtml(m.sensors || "—")}</td>
                    <td><span class="te-tag ${m.status === "HTTP LIVE" ? "te-tag-orange" : m.status === "ACTIVE" ? "te-tag-dark" : ""}">${escapeHtml(m.status || m.kind || "READY")}</span></td>
                    <td class="mono" style="color:var(--ink-2);font-size:11.5px">${escapeHtml(m.note || "")}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        </section>

        <section class="te-sheet">
          <div class="te-sheet-head">
            <span class="mono" style="font-weight:700">02 / SIGNAL PROBE OUTPUT · 通路干预实证</span>
            ${state.probeResult?.data?.verdict
              ? `<span class="te-tag ${state.probeResult.data.verdict === "sensor_response" ? "te-tag-dark" : "te-tag-orange"}">${escapeHtml(state.probeResult.data.verdict.toUpperCase())}</span>`
              : state.probeResult?.data?.id
                ? `<a class="te-btn te-btn-sm" href="/api/comparisons/${encodeURIComponent(state.probeResult.data.id)}/review.html" target="_blank">下载离线复核 HTML</a>`
                : `<span class="te-tag">STANDBY</span>`}
          </div>
          <div class="te-sheet-body">
            ${state.probeResult
              ? `<pre class="te-code">${escapeHtml(JSON.stringify(state.probeResult.data?.summary || state.probeResult.data, null, 2).slice(0, 2600))}</pre>`
              : `<p class="te-desc">在左侧选择待检模型并运行 5 条件传感器干预，此处将展示首次控制指令差异、生效延迟与防捷径判定结论。</p>`}
          </div>
        </section>
      `;
    }

    if (state.tab === "runs") {
      const job = state.activeMatrixJob;
      const cells = job?.cells || [];
      const legacyRows = state.sweepResult?.results || state.sweepResult?.rows || [];
      const counts = job?.counts || state.sweepResult?.counts;

      return `
        <section class="te-sheet">
          <div class="te-sheet-head">
            <span class="mono" style="font-weight:700">
              ${job ? `MATRIX JOB ${String(job.id).slice(0, 8).toUpperCase()} · ${String(job.status || "").toUpperCase()} (${job.completed ?? 0}/${job.total ?? 0})` : "BATCH EVALUATION MATRIX · 完成 / 中断 / 不支持严格分列"}
            </span>
            <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
              ${job?.lidar_mode ? `<span class="te-tag ${job.lidar_mode === "physical" ? "te-tag-orange" : ""} mono">LIDAR:${escapeHtml(String(job.lidar_mode).toUpperCase())}</span>` : ""}
              ${counts ? `
                <span class="te-tag te-tag-dark">COMPLETED ${counts.completed ?? 0}</span>
                <span class="te-tag te-tag-orange">INTERRUPTED ${counts.interrupted ?? 0}</span>
                <span class="te-tag">UNSUPPORTED ${counts.unsupported ?? 0}</span>
              ` : `<span class="te-tag">AWAITING RUN</span>`}
              ${job && ["queued", "running", "verifying"].includes(job.status) ? `<button class="te-btn te-btn-sm" data-action="cancel-matrix">取消</button>` : ""}
              ${(job?.report || job?.report_url) ? `<a class="te-btn te-btn-sm te-btn-dark" href="${job.report || job.report_url}" target="_blank">离线归因 HTML</a>` : ""}
              ${job?.download ? `<a class="te-btn te-btn-sm te-btn-orange" href="${job.download}">下载 ZIP</a>` : ""}
            </div>
          </div>
          ${cells.length ? `
            <div style="overflow-x:auto">
              <table class="te-table">
                <thead><tr><th>世界</th><th>场景</th><th>模型</th><th>结果分类</th><th>行驶里程 / 最小车距</th><th>说明 / 终止原因</th></tr></thead>
                <tbody>
                  ${cells.map((c) => {
                    const stLabel = c.status || "interrupted";
                    const cls = stLabel === "completed" ? "te-tag-dark" : stLabel === "unsupported" ? "" : "te-tag-orange";
                    const travel = c.travel_m ?? c.progress_m;
                    const gap = c.min_center_distance_m ?? c.min_gap_m;
                    return `
                      <tr>
                        <td><strong>${escapeHtml(c.world_title || c.world || c.world_id || "—")}</strong></td>
                        <td class="mono">${escapeHtml(c.scenario || c.scenario_id || "—")}</td>
                        <td class="mono">${escapeHtml(c.model || c.model_id || "—")}</td>
                        <td><span class="te-tag ${cls}">${escapeHtml(stLabel.toUpperCase())}</span></td>
                        <td class="mono">${travel != null ? `${Number(travel).toFixed(1)} m` : "—"} / ${gap != null ? `${Number(gap).toFixed(2)} m` : "—"}</td>
                        <td style="color:var(--ink-2)">${escapeHtml(c.reason || c.terminal || c.error || "正常完成")}</td>
                      </tr>
                    `;
                  }).join("")}
                </tbody>
              </table>
            </div>
          ` : legacyRows.length ? `
            <div style="overflow-x:auto">
              <table class="te-table">
                <thead><tr><th>世界</th><th>结果分类</th><th>触发时刻</th><th>说明 / 终止原因</th></tr></thead>
                <tbody>
                  ${legacyRows.map((r) => {
                    const stLabel = r.status || (r.ok ? "completed" : "interrupted");
                    const cls = stLabel === "completed" ? "te-tag-dark" : stLabel === "unsupported" ? "" : "te-tag-orange";
                    return `
                      <tr>
                        <td><strong>${escapeHtml(r.title || r.world || "—")}</strong></td>
                        <td><span class="te-tag ${cls}">${escapeHtml(stLabel.toUpperCase())}</span></td>
                        <td class="mono">${fmtSec(r.trigger_time_s)}</td>
                        <td style="color:var(--ink-2)">${escapeHtml(r.reason || r.error || "正常完成对照")}</td>
                      </tr>
                    `;
                  }).join("")}
                </tbody>
              </table>
            </div>
          ` : `
            <div class="te-sheet-body">
              <p class="te-desc">在左侧勾选参评模型、高保真世界与评测场景，发起正交批量评测。系统固定世界 SHA-256 与 10 ms 物理时钟，严格分列完成、中断与不支持样本，并自动生成模型间首次差异归因链。</p>
            </div>
          `}
        </section>
        ${job?.divergences?.length ? renderDivergenceCards(job) : ""}
      `;
    }

    const items = state.comparisons || [];
    return `
      ${state.activeMatrixJob?.divergences?.length ? renderDivergenceCards(state.activeMatrixJob) : ""}
      <section class="te-sheet">
        <div class="te-sheet-head">
          <span class="mono" style="font-weight:700">COUNTERFACTUAL COMPARISONS · 历史归因对照记录</span>
          <span class="te-tag mono">${items.length} RECORDS</span>
        </div>
        ${items.length ? `
          <div style="overflow-x:auto">
            <table class="te-table">
              <thead><tr><th>编号 ID</th><th>世界</th><th>类型</th><th>操作</th></tr></thead>
              <tbody>
                ${items.map((c) => `
                  <tr>
                    <td class="mono">${escapeHtml(c.id || "—")}</td>
                    <td><strong>${escapeHtml(c.world_title || c.world || "—")}</strong></td>
                    <td><span class="te-tag">${escapeHtml(c.kind || "comparison")}</span></td>
                    <td style="display:flex;gap:6px">
                      <button class="te-btn te-btn-sm te-btn-dark" data-modal-title="归因复盘 · ${escapeHtml(c.id)}" data-modal-url="/replay.html?comparison=${encodeURIComponent(c.id)}">回放</button>
                      <a class="te-btn te-btn-sm" href="/api/comparisons/${encodeURIComponent(c.id)}/review.html" target="_blank">离线 HTML</a>
                    </td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        ` : `
          <div class="te-sheet-body">
            <p class="te-desc">在「02 Runs」完成一次双模型批量评测后，此处会自动展示首次差异因果链、同机位分歧帧与离线证据包。</p>
          </div>
        `}
      </section>
    `;
  }

  function setTab(t) {
    if (["models", "runs", "compare"].includes(t)) state.tab = t;
    if ((state.tab === "compare" || state.tab === "runs") && !state.compLoaded) refreshComparisons();
    render();
  }

  function render() {
    const el = document.getElementById("view-evaluate");
    if (!el) return;

    el.innerHTML = `
      <div class="te-split">
        <aside class="te-rail" aria-label="评测控制台">
          <div class="te-sec">
            <div class="te-kicker"><span>EVALUATE · 闭环评测中心</span><span class="te-tag te-tag-dark">CASE 1</span></div>
            <h1 class="te-h1">算法闭环验证</h1>
            <div class="te-seg" role="tablist" aria-label="评测子视图">
              <button class="te-seg-btn ${state.tab === "models" ? "active" : ""}" data-eval-tab="models">01 Models</button>
              <button class="te-seg-btn ${state.tab === "runs" ? "active" : ""}" data-eval-tab="runs">02 Runs</button>
              <button class="te-seg-btn ${state.tab === "compare" ? "active" : ""}" data-eval-tab="compare">03 Compare</button>
            </div>
          </div>
          ${renderLeftControls()}
        </aside>

        <section class="te-work-scroll" aria-label="评测数据矩阵">
          ${renderRightContent()}
        </section>
      </div>
    `;

    el.querySelectorAll("[data-eval-tab]").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.evalTab)));
    const pt = el.querySelector("[data-action='probe-type']");
    if (pt) pt.addEventListener("change", () => { state.probeType = pt.value; });
    const rip = el.querySelector("[data-action='run-inputs-probe']");
    if (rip) rip.addEventListener("click", () => runProbe(ctx.state.a1Caps?.modelHub ? "hub" : "inputs"));
    const rsp = el.querySelector("[data-action='run-scan-probe']");
    if (rsp) rsp.addEventListener("click", () => runProbe("scan"));

    el.querySelectorAll("[data-pick-model]").forEach((chk) => {
      chk.addEventListener("change", () => {
        if (chk.checked) state.selectedModels.add(chk.dataset.pickModel);
        else state.selectedModels.delete(chk.dataset.pickModel);
        render();
      });
    });
    el.querySelectorAll("[data-pick-world]").forEach((chk) => {
      chk.addEventListener("change", () => {
        if (chk.checked) state.selectedWorlds.add(chk.dataset.pickWorld);
        else state.selectedWorlds.delete(chk.dataset.pickWorld);
        render();
      });
    });
    el.querySelectorAll("[data-pick-scenario]").forEach((chk) => {
      chk.addEventListener("change", () => {
        if (chk.checked) state.selectedScenarios.add(chk.dataset.pickScenario);
        else state.selectedScenarios.delete(chk.dataset.pickScenario);
        render();
      });
    });
    const sp = el.querySelector("[data-action='sweep-path']");
    if (sp) sp.addEventListener("change", () => { state.sweepPath = sp.value; });
    const sd = el.querySelector("[data-action='sweep-duration']");
    if (sd) sd.addEventListener("input", () => { state.durationS = Number(sd.value) || 6.0; });
    const slm = el.querySelector("[data-action='sweep-lidar-mode']");
    if (slm) slm.addEventListener("change", () => { state.lidarMode = slm.value; });
    const rs = el.querySelector("[data-action='run-sweep']");
    if (rs) rs.addEventListener("click", () => runBatchEval());
    const cm = el.querySelector("[data-action='cancel-matrix']");
    if (cm) cm.addEventListener("click", () => cancelMatrix());
    const rc = el.querySelector("[data-action='refresh-comp']");
    if (rc) rc.addEventListener("click", () => refreshComparisons());
    el.querySelectorAll("[data-load-matrix]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          state.activeMatrixJob = await getEvaluateJob(btn.dataset.loadMatrix);
          render();
        } catch (e) {
          ctx.toast(`读取失败：${e.message}`);
        }
      });
    });
    el.querySelectorAll("[data-modal-url]").forEach((b) => {
      b.addEventListener("click", () => ctx.openModal(b.dataset.modalTitle, b.dataset.modalUrl));
    });
  }

  return { render, setTab };
}
