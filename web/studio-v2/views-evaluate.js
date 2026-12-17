/* Workspace 3: Evaluate — Clean 2-Tab Evaluation & Model Hub
 * Tab 1 (default): 运行评测 — pick model(s), world(s), built-in scenario(s), run, inspect results & conditional divergence comparison.
 * Tab 2: 模型库 — real mounted models vs debug probes, read-only sensor declarations, per-model anti-shortcut probe.
 */
import {
  cancelEvaluateJob,
  deleteScenario,
  getEvaluateJob,
  getScenario,
  listComparisons,
  listEvaluateJobs,
  probeModel,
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

function sensorTags(m) {
  const list = Array.isArray(m?.sensors) ? m.sensors : [];
  if (!list.length) return `<span class="te-tag">BUS</span>`;
  return list.map((s) => `<span class="te-tag">${escapeHtml(String(s).toUpperCase())}</span>`).join("");
}

function verdictBadge(verdict) {
  if (!verdict) return `<span class="te-tag">未体检</span>`;
  if (verdict === "sensor_response") return `<span class="te-tag te-tag-dark">已响应传感器</span>`;
  if (verdict === "shortcut_suspected") return `<span class="te-tag te-tag-orange">疑似未看传感器</span>`;
  return `<span class="te-tag">结论待定</span>`;
}

import {
  SCENARIO_SUITES,
  buildScenarioItems,
  openScenarioPicker,
  renderScenarioSummary,
} from "./scenario-picker.js";

export function createEvaluateView(ctx) {
  const state = {
    tab: "run", // run | models
    runningProbeId: null,
    probeResult: null,
    probeError: null,
    selectedWorlds: new Set(),
    selectedModels: new Set(),
    selectedScenarios: new Set(["straight"]),
    defaultsApplied: false,
    sweepPath: "route",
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
    historyLoaded: false,
  };

  function allModels() {
    return (ctx.state.a1Caps?.models || []).filter((m) => m.id !== "human");
  }

  function splitModels() {
    const models = allModels();
    return {
      real: models.filter((m) => m.kind === "http_external"),
      debug: models.filter((m) => m.kind !== "http_external"),
    };
  }

  function ensureDefaults() {
    const w = ctx.currentWorld();
    if (!state.selectedWorlds.size && w?.available) {
      state.selectedWorlds.add(w.visual_parent || w.id);
    } else if (!state.selectedWorlds.size && ctx.state.worlds?.length) {
      const first = ctx.state.worlds.find((x) => !x.visual_parent && x.available);
      if (first) state.selectedWorlds.add(first.id);
    }
    const { real } = splitModels();
    if (!state.defaultsApplied) {
      if (real.length) {
        state.selectedModels.add(real[0].id);
        state.defaultsApplied = true;
      }
    }
    // Prune any model that is no longer mounted.
    const validIds = new Set(allModels().map((m) => m.id));
    for (const id of Array.from(state.selectedModels)) {
      if (!validIds.has(id)) state.selectedModels.delete(id);
    }
  }

  async function refreshHistory() {
    try {
      const data = await listComparisons();
      state.comparisons = Array.isArray(data) ? data : (data?.comparisons || data?.recent || []);
    } catch {
      state.comparisons = ctx.state.catalog?.recent || [];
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
    state.historyLoaded = true;
    if (ctx.state.workspace === "evaluate") render();
  }

  async function runModelProbe(modelId) {
    const w = ctx.currentWorld();
    if (!w?.available || state.runningProbeId) return;
    const target = allModels().find((m) => m.id === modelId);
    if (!target) return;
    state.runningProbeId = modelId;
    state.probeError = null;
    state.probeResult = null;
    render();
    try {
      const res = await probeModel({
        model_id: target.id,
        sha256: target.sha256,
        world_id: w.id,
        world_version: w.version,
      });
      state.probeResult = { model: target.name || target.id, world: w.title, data: res };
      await ctx.refreshModels?.();
      ctx.toast(`通路体检完成：${target.name || target.id} → ${res?.verdict || "done"}`);
    } catch (e) {
      state.probeError = `${target.name || target.id}：${e.message}`;
    } finally {
      state.runningProbeId = null;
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
          ctx.toast(`评测完成（${detail.counts?.completed ?? 0} 项完成）`);
          refreshHistory();
        } else if (detail.status === "failed") {
          state.sweepRunning = false;
          state.sweepError = detail.error || "评测任务失败";
          ctx.toast(`评测失败：${state.sweepError}`);
        } else if (detail.status === "cancelled") {
          state.sweepRunning = false;
          ctx.toast("评测已取消");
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
        const models = allModels();
        const worlds = worldIds
          .map((id) => allWorlds.find((w) => w.id === id))
          .filter(Boolean)
          .map((w) => ({ id: w.id, version: w.version }));
        const pickedModels = Array.from(state.selectedModels)
          .map((id) => models.find((m) => m.id === id))
          .filter(Boolean)
          .map((m) => ({ id: m.id, sha256: m.sha256 }));
        if (!pickedModels.length) throw new Error("请先勾选至少一个模型");
        const scList = Array.from(state.selectedScenarios);
        if (!scList.length) throw new Error("请先勾选至少一个内置场景");
        const v = ctx.state.sharedVariation || {};
        const scenarios = [];
        for (const sc of scList) {
          if (sc.startsWith("sc_")) {
            let full = ctx.state.scenarioCache?.get(sc);
            if (!full) {
              full = await getScenario(sc);
              ctx.state.scenarioCache?.set(sc, full);
            }
            scenarios.push({
              id: full.id,
              scenario: "traffic",
              path: "route",
              offset_m: Number(state.sweepOffsetM) || 0,
              duration_s: Math.min(Number(state.durationS || v.durationS || 6.0), Number(full.duration_s || 30)),
              traffic: full.traffic,
              world_id: full.world_id,
              world_version: full.world_version,
            });
          } else {
            scenarios.push({
              id: `${sc}-${state.sweepPath}`,
              scenario: sc,
              path: state.sweepPath,
              offset_m: Number(state.sweepOffsetM) || 0,
              duration_s: Number(state.durationS || v.durationS || 6.0),
            });
          }
        }
        const job = await submitEvaluateJob({
          schema: "roadworld.eval-matrix.v1",
          worlds,
          scenarios,
          models: pickedModels,
          lidar_mode: state.lidarMode,
        });
        state.activeMatrixJob = job;
        ctx.toast(`已发起 ${worlds.length * scenarios.length * pickedModels.length} 项闭环评测`);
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
      ctx.toast(`评测完成（${worldIds.length} 个世界）`);
      render();
    } catch (e) {
      state.sweepError = e.message;
      state.sweepRunning = false;
      render();
    }
  }

  function renderDivergenceCards(job) {
    const divs = job?.divergences || [];
    if (!divs.length) return "";
    const cellById = Object.fromEntries((job.cells || []).map((c) => [c.id, c]));
    const reportUrl = job.report || job.report_url;
    return `
      <section class="te-sheet">
        <div class="te-sheet-head">
          <span class="mono" style="font-weight:700">模型对比与首次差异归因</span>
          <div style="display:flex;gap:6px;align-items:center">
            <span class="te-tag te-tag-orange">${divs.length} 组对比</span>
            ${reportUrl ? `<a class="te-btn te-btn-sm te-btn-dark" href="${reportUrl}" target="_blank">离线归因 HTML</a>` : ""}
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
                <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
                  ${d.same_inputs_through_command ? `<span class="te-tag">同输入 → 不同指令</span>` : ""}
                  <span class="te-tag te-tag-dark">A: ${escapeHtml(labelA)}</span>
                  <span class="mono" style="font-size:11px">VS</span>
                  <span class="te-tag te-tag-orange">B: ${escapeHtml(labelB)}</span>
                </div>
              </div>
              <div class="te-causal-grid mono">
                <div class="te-causal-step">
                  <div class="te-kicker"><span>01 首次输入差异</span></div>
                  <strong style="font-size:16px">${fmtSec(d.first_input_diff_s)}</strong>
                  <span style="font-size:10.5px;color:var(--ink-2)">${d.input_channels?.length ? d.input_channels.join(", ") : "同输入"}</span>
                </div>
                <div class="te-causal-step highlight">
                  <div class="te-kicker"><span>02 首次指令差异</span></div>
                  <strong style="font-size:16px">${fmtSec(d.first_command_diff_s)}</strong>
                  <span style="font-size:10.5px;opacity:0.84">${escapeHtml(cmdStr)}</span>
                </div>
                <div class="te-causal-step">
                  <div class="te-kicker"><span>03 执行生效 (+${d.actuator_delay_ms ?? 30}ms)</span></div>
                  <strong style="font-size:16px">${fmtSec(actT)}</strong>
                  <span style="font-size:10.5px;color:var(--ink-2)">${d.actuation_s != null ? "执行器实际生效" : "计划生效时刻"}</span>
                </div>
                <div class="te-causal-step">
                  <div class="te-kicker"><span>04 物理后果</span></div>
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

  function renderRunLeft() {
    ensureDefaults();
    const w = ctx.currentWorld();
    const qs = worldQuery(w);
    const matrixReady = Boolean(ctx.state.a1Caps?.evalMatrix);
    const curId = w?.visual_parent || w?.id;
    const worlds = (ctx.state.worlds || [])
      .filter((x) => !x.visual_parent && x.available)
      .slice()
      .sort((a, b) => {
        if (a.id === curId) return -1;
        if (b.id === curId) return 1;
        return 0;
      });
    const { real, debug } = splitModels();
    const mCount = matrixReady ? state.selectedModels.size : 1;
    const wCount = state.selectedWorlds.size;
    const sCount = matrixReady ? state.selectedScenarios.size : 1;
    const totalCells = mCount * wCount * sCount;

    const modelRow = (m) => `
      <div class="te-check-item" style="align-items:flex-start;gap:8px">
        <label style="flex:1;min-width:0;align-items:flex-start">
          <input type="checkbox" style="margin-top:3px" data-pick-model="${escapeHtml(m.id)}" ${state.selectedModels.has(m.id) ? "checked" : ""}>
          <span style="display:flex;flex-direction:column;gap:3px;min-width:0">
            <strong style="font-size:12.5px;overflow:hidden;text-overflow:ellipsis">${escapeHtml(m.name || m.id)}</strong>
            <span style="display:flex;gap:4px;flex-wrap:wrap">${sensorTags(m)}</span>
          </span>
        </label>
        <span class="mono" style="font-size:10px;color:var(--ink-2)">v${escapeHtml(m.version || "1")}</span>
      </div>
    `;

    return `
      ${matrixReady ? `
        <div class="te-sec">
          <div class="te-kicker">
            <span>1. 选择模型</span>
            <button class="te-btn te-btn-sm" data-action="refresh-models" style="height:22px;padding:0 7px;font-size:10.5px">↻ 刷新</button>
          </div>
          ${real.length ? `
            <div class="te-check-list">${real.map(modelRow).join("")}</div>
          ` : `
            <div class="te-hint-box warn">
              尚未挂载真实驾驶模型。请用 <code>./studio.sh --with-models --port 8930</code> 启动，或在「模型库」点击刷新。
            </div>
          `}
          ${debug.length ? `
            <details class="te-details" ${!real.length ? "" : ""}>
              <summary>内置调试探针（非训练模型 · ${debug.length}）</summary>
              <div class="te-details-body" style="padding:0">
                <div class="te-check-list" style="border:0">${debug.map(modelRow).join("")}</div>
              </div>
            </details>
          ` : ""}
          <p class="te-desc" style="font-size:11px">传感器观测由模型自行声明（只读标签），无需手动重复配置。</p>
        </div>
      ` : ""}

      <div class="te-sec">
        <div class="te-kicker">
          <span>2. 选择地图</span>
          <span class="mono">已选 ${wCount} / ${worlds.length}</span>
        </div>
        <div class="te-check-list" style="max-height:118px;overflow-y:auto">
          ${worlds.map((item) => `
            <div class="te-check-item">
              <label>
                <input type="checkbox" data-pick-world="${escapeHtml(item.id)}" ${state.selectedWorlds.has(item.id) ? "checked" : ""}>
                <span>${escapeHtml(item.title)}</span>
              </label>
            </div>
          `).join("")}
        </div>
      </div>

      ${matrixReady ? `
        <div class="te-sec">
          <div class="te-kicker">
            <span>3. 测试场景</span>
            <span class="mono">已选 ${sCount} 个</span>
          </div>
          ${renderScenarioSummary({
            selectedIds: state.selectedScenarios,
            multiple: true,
            actionPrefix: "eval-sc",
            items: buildScenarioItems(ctx.state.savedScenarios, { forEval: true, worlds: ctx.state.worlds }),
          })}
        </div>
      ` : ""}

      <div class="te-sec" style="border-bottom:0">
        <details class="te-details">
          <summary>高级设置（时长 / LiDAR）</summary>
          <div class="te-details-body">
            <div>
              <div class="te-kicker" style="margin-bottom:4px"><span>单次时长 (s)</span></div>
              <input class="te-input mono" type="number" step="1" min="2" max="30" data-action="sweep-duration" value="${state.durationS}">
            </div>
            ${matrixReady ? `
              <div>
                <div class="te-kicker" style="margin-bottom:4px"><span>LiDAR 返回模型</span></div>
                <select class="te-select mono" data-action="sweep-lidar-mode">
                  <option value="geometric" ${state.lidarMode === "geometric" ? "selected" : ""}>geometric · 几何最近面</option>
                  <option value="physical" ${state.lidarMode === "physical" ? "selected" : ""}>physical · 材质反射+Raydrop</option>
                </select>
              </div>
            ` : ""}
            <button class="te-btn te-btn-sm" data-modal-title="高级跨世界评测队列" data-modal-url="/benchmark.html${qs}">
              <span>打开高级评测队列</span><span class="mono">↗</span>
            </button>
          </div>
        </details>
      </div>

      <div class="te-rail-foot">
        <div class="te-kicker mono">
          <span>${mCount} 模型 × ${wCount} 地图 × ${sCount} 场景</span>
          <strong>${totalCells} 项</strong>
        </div>
        <button class="te-btn te-btn-orange" data-action="run-sweep" ${state.sweepRunning || totalCells === 0 ? "disabled" : ""}>
          <span>${state.sweepRunning ? "评测执行中…" : "开始评测"}</span><span class="mono">▶</span>
        </button>
        ${state.sweepError ? `<div class="te-hint-box warn">${escapeHtml(state.sweepError)}</div>` : ""}
      </div>
    `;
  }

  function renderRunRight() {
    const job = state.activeMatrixJob;
    const cells = job?.cells || [];
    const legacyRows = state.sweepResult?.results || state.sweepResult?.rows || [];
    const counts = job?.counts || state.sweepResult?.counts;
    const hasDivergences = Boolean(job?.divergences?.length);

    return `
      ${cells.length || job ? `
        <section class="te-sheet">
          <div class="te-sheet-head">
            <span class="mono" style="font-weight:700">
              评测结果 · #${escapeHtml(String(job.id).slice(0, 8).toUpperCase())}（${job.completed ?? 0}/${job.total ?? 0}）
            </span>
            <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
              ${job.lidar_mode ? `<span class="te-tag ${job.lidar_mode === "physical" ? "te-tag-orange" : ""} mono">LIDAR:${escapeHtml(String(job.lidar_mode).toUpperCase())}</span>` : ""}
              ${counts ? `
                <span class="te-tag te-tag-dark">完成 ${counts.completed ?? 0}</span>
                ${counts.interrupted ? `<span class="te-tag te-tag-orange">中断 ${counts.interrupted}</span>` : ""}
                ${counts.unsupported ? `<span class="te-tag">不支持 ${counts.unsupported}</span>` : ""}
              ` : `<span class="te-tag">${escapeHtml(String(job.status || "").toUpperCase())}</span>`}
              ${["queued", "running", "verifying"].includes(job.status) ? `<button class="te-btn te-btn-sm" data-action="cancel-matrix">取消</button>` : ""}
              ${(job.report || job.report_url) ? `<a class="te-btn te-btn-sm te-btn-dark" href="${job.report || job.report_url}" target="_blank">离线报告 HTML</a>` : ""}
              ${job.download ? `<a class="te-btn te-btn-sm te-btn-orange" href="${job.download}">下载 ZIP</a>` : ""}
            </div>
          </div>
          ${cells.length ? `
            <div style="overflow-x:auto">
              <table class="te-table">
                <thead><tr><th>地图</th><th>场景</th><th>模型</th><th>状态</th><th>里程 / 最小车距</th><th>说明</th></tr></thead>
                <tbody>
                  ${cells.map((c) => {
                    const stLabel = c.status || "interrupted";
                    const stText = stLabel === "completed" ? "完成" : stLabel === "unsupported" ? "不支持" : stLabel === "running" ? "运行中" : "中断";
                    const cls = stLabel === "completed" ? "te-tag-dark" : stLabel === "unsupported" ? "" : "te-tag-orange";
                    const travel = c.travel_m ?? c.progress_m;
                    const gap = c.min_center_distance_m ?? c.min_gap_m;
                    return `
                      <tr>
                        <td><strong>${escapeHtml(c.world_title || c.world || c.world_id || "—")}</strong></td>
                        <td>${escapeHtml(c.scenario || c.scenario_id || "—")}</td>
                        <td class="mono">${escapeHtml(c.model || c.model_id || "—")}</td>
                        <td><span class="te-tag ${cls}">${stText}</span></td>
                        <td class="mono">${travel != null ? `${Number(travel).toFixed(1)} m` : "—"} / ${gap != null ? `${Number(gap).toFixed(2)} m` : "—"}</td>
                        <td style="color:var(--ink-2)">${escapeHtml(c.reason || c.terminal || c.error || "正常完成")}</td>
                      </tr>
                    `;
                  }).join("")}
                </tbody>
              </table>
            </div>
          ` : `<div class="te-sheet-body"><p class="te-desc">任务正在初始化，请稍候…</p></div>`}
          ${job.status === "completed" && !hasDivergences ? `
            <div class="te-sheet-body" style="padding-top:10px;border-top:1px solid var(--line-soft)">
              <div class="te-hint-box">单模型评测已完成。如需查看双模型因果对比，在左侧多勾选 1 个模型重新运行即可自动生成首次差异归因链。</div>
            </div>
          ` : ""}
        </section>
      ` : legacyRows.length ? `
        <section class="te-sheet">
          <div class="te-sheet-head"><span class="mono" style="font-weight:700">评测结果</span></div>
          <div style="overflow-x:auto">
            <table class="te-table">
              <thead><tr><th>地图</th><th>状态</th><th>触发时刻</th><th>说明</th></tr></thead>
              <tbody>
                ${legacyRows.map((r) => `
                  <tr>
                    <td><strong>${escapeHtml(r.title || r.world || "—")}</strong></td>
                    <td><span class="te-tag ${r.ok ? "te-tag-dark" : "te-tag-orange"}">${r.ok ? "完成" : "中断"}</span></td>
                    <td class="mono">${fmtSec(r.trigger_time_s)}</td>
                    <td style="color:var(--ink-2)">${escapeHtml(r.reason || r.error || "正常完成")}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        </section>
      ` : `
        <section class="te-sheet">
          <div class="te-sheet-head"><span class="mono" style="font-weight:700">准备就绪</span><span class="te-tag">3 步开始</span></div>
          <div class="te-sheet-body">
            <p class="te-desc">
              1. 在左侧勾选 <strong>1 个或多个模型</strong>（模型自带传感器配置，无需重复设置）<br>
              2. 选择 <strong>地图</strong> 与 <strong>内置测试场景</strong>（直行 / 切入 / 静止障碍）<br>
              3. 点击左下角 <strong>「开始评测」</strong>。勾选 ≥ 2 个模型时，跑完会自动出现双模型对比归因。
            </p>
          </div>
        </section>
      `}

      ${hasDivergences ? renderDivergenceCards(job) : ""}

      ${state.matrixJobs.length ? `
        <section class="te-sheet">
          <div class="te-sheet-head">
            <span class="mono" style="font-weight:700">历史评测记录</span>
            <button class="te-btn te-btn-sm" data-action="refresh-history">↻ 刷新</button>
          </div>
          <div style="overflow-x:auto">
            <table class="te-table">
              <thead><tr><th>任务 ID</th><th>状态</th><th>进度</th><th>操作</th></tr></thead>
              <tbody>
                ${state.matrixJobs.slice(0, 10).map((j) => `
                  <tr>
                    <td class="mono">${escapeHtml(String(j.id).slice(0, 8).toUpperCase())}</td>
                    <td><span class="te-tag ${j.status === "completed" ? "te-tag-dark" : ""}">${escapeHtml(String(j.status || "").toUpperCase())}</span></td>
                    <td class="mono">${j.completed ?? 0} / ${j.total ?? 0}</td>
                    <td><button class="te-btn te-btn-sm ${state.activeMatrixJob?.id === j.id ? "te-btn-dark" : ""}" data-load-matrix="${escapeHtml(j.id)}">查看结果</button></td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        </section>
      ` : ""}

      ${state.comparisons.length ? `
        <details class="te-details">
          <summary>历史对照回放记录（${state.comparisons.length}）</summary>
          <div style="overflow-x:auto">
            <table class="te-table">
              <thead><tr><th>编号</th><th>地图</th><th>类型</th><th>操作</th></tr></thead>
              <tbody>
                ${state.comparisons.map((c) => `
                  <tr>
                    <td class="mono">${escapeHtml(c.id || "—")}</td>
                    <td><strong>${escapeHtml(c.world_title || c.world || "—")}</strong></td>
                    <td><span class="te-tag">${escapeHtml(c.kind || "comparison")}</span></td>
                    <td style="display:flex;gap:6px">
                      <button class="te-btn te-btn-sm te-btn-dark" data-modal-title="回放 · ${escapeHtml(c.id)}" data-modal-url="/replay.html?comparison=${encodeURIComponent(c.id)}">回放</button>
                      <a class="te-btn te-btn-sm" href="/api/comparisons/${encodeURIComponent(c.id)}/review.html" target="_blank">HTML</a>
                    </td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        </details>
      ` : ""}
    `;
  }

  function renderModelsLeft() {
    const w = ctx.currentWorld();
    const { real, debug } = splitModels();
    return `
      <div class="te-sec">
        <div class="te-kicker"><span>模型库状态</span><span class="mono">${real.length} 真实 / ${debug.length} 探针</span></div>
        <p class="te-desc">
          右侧列出当前已注册的模型与调试探针。点击任意模型的 <strong>「通路体检」</strong>，会在当前地图（<strong>${escapeHtml(w?.title || "—")}</strong>）执行 5 条件传感器干预，确认模型真的在看相机 / LiDAR。
        </p>
        <button class="te-btn" data-action="refresh-models"><span>刷新模型列表</span><span class="mono">↻</span></button>
        ${state.probeError ? `<div class="te-hint-box warn">${escapeHtml(state.probeError)}</div>` : ""}
      </div>
      <div class="te-sec" style="border-bottom:0">
        <div class="te-kicker"><span>一键挂载本地模型</span><span class="mono">CLI</span></div>
        <p class="te-desc" style="font-size:11.5px">在终端用下面命令启动，会自动拉起所有已下载的 GPU 驾驶模型并注册到此页：</p>
        <pre class="te-code" style="font-size:10.5px">./studio.sh --with-models --port 8930</pre>
      </div>
    `;
  }

  function renderModelsRight() {
    const w = ctx.currentWorld();
    const { real, debug } = splitModels();
    const tableRow = (m) => `
      <tr>
        <td>
          <strong>${escapeHtml(m.name || m.id)}</strong>
          <div class="mono" style="font-size:10.5px;color:var(--ink-2)">${escapeHtml(m.id)} · v${escapeHtml(m.version || "1")}</div>
        </td>
        <td><div style="display:flex;gap:4px;flex-wrap:wrap">${sensorTags(m)}</div></td>
        <td>${verdictBadge(m.last_probe?.verdict)}</td>
        <td class="mono" style="font-size:11px;color:var(--ink-2)">${escapeHtml(String(m.sha256 || "").slice(0, 12))}${m.endpoint ? `<br>${escapeHtml(m.endpoint)}` : ""}</td>
        <td>
          <div style="display:flex;gap:6px;flex-wrap:wrap">
            <button class="te-btn te-btn-sm ${state.runningProbeId === m.id ? "te-btn-orange" : ""}" data-probe-model="${escapeHtml(m.id)}" ${Boolean(state.runningProbeId) || !w?.available ? "disabled" : ""}>
              ${state.runningProbeId === m.id ? "体检中…" : "通路体检"}
            </button>
            ${m.last_probe ? `<button class="te-btn te-btn-sm" data-view-probe="${escapeHtml(m.id)}">查看</button>` : ""}
          </div>
        </td>
      </tr>
    `;

    return `
      <section class="te-sheet">
        <div class="te-sheet-head">
          <span class="mono" style="font-weight:700">已挂载驾驶模型</span>
          <span class="te-tag ${real.length ? "te-tag-orange" : ""}">${real.length} ONLINE</span>
        </div>
        ${real.length ? `
          <div style="overflow-x:auto">
            <table class="te-table">
              <thead><tr><th>模型</th><th>声明传感器</th><th>上次体检</th><th>摘要 / 端点</th><th>操作</th></tr></thead>
              <tbody>${real.map(tableRow).join("")}</tbody>
            </table>
          </div>
        ` : `
          <div class="te-sheet-body">
            <p class="te-desc">当前没有已挂载的外部驾驶模型。请运行 <code>./studio.sh --with-models --port 8930</code> 后点击左侧刷新。</p>
          </div>
        `}
      </section>

      <details class="te-details" ${!real.length ? "open" : ""}>
        <summary>内置调试探针（仅用于链路验证，非训练模型 · ${debug.length}）</summary>
        <div style="overflow-x:auto">
          <table class="te-table">
            <thead><tr><th>探针</th><th>声明传感器</th><th>上次体检</th><th>摘要</th><th>操作</th></tr></thead>
            <tbody>${debug.map(tableRow).join("")}</tbody>
          </table>
        </div>
      </details>

      ${state.probeResult ? `
        <section class="te-sheet">
          <div class="te-sheet-head">
            <span class="mono" style="font-weight:700">体检结果 · ${escapeHtml(state.probeResult.model)} @ ${escapeHtml(state.probeResult.world || "—")}</span>
            ${verdictBadge(state.probeResult.data?.verdict)}
          </div>
          <div class="te-sheet-body">
            <pre class="te-code">${escapeHtml(JSON.stringify(state.probeResult.data?.summary || state.probeResult.data, null, 2).slice(0, 2600))}</pre>
          </div>
        </section>
      ` : ""}
    `;
  }

  function setTab(t) {
    if (t === "models") state.tab = "models";
    else state.tab = "run"; // normalize legacy "runs" / "compare"
    if (state.tab === "run" && !state.historyLoaded) refreshHistory();
    render();
  }

  function render() {
    const el = document.getElementById("view-evaluate");
    if (!el) return;
    if (state.tab === "run" && !state.historyLoaded) refreshHistory();

    el.innerHTML = `
      <div class="te-split">
        <aside class="te-rail" aria-label="评测控制台">
          <div class="te-sec">
            <div class="te-kicker"><span>EVALUATE · 闭环评测</span><span class="te-tag te-tag-dark">CASE 1</span></div>
            <h1 class="te-h1">闭环评测</h1>
            <div class="te-seg" role="tablist" aria-label="评测子视图">
              <button class="te-seg-btn ${state.tab === "run" ? "active" : ""}" data-eval-tab="run">运行评测</button>
              <button class="te-seg-btn ${state.tab === "models" ? "active" : ""}" data-eval-tab="models">模型库</button>
            </div>
          </div>
          ${state.tab === "run" ? renderRunLeft() : renderModelsLeft()}
        </aside>

        <section class="te-work-scroll" aria-label="评测结果与模型库">
          ${state.tab === "run" ? renderRunRight() : renderModelsRight()}
        </section>
      </div>
    `;

    el.querySelectorAll("[data-eval-tab]").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.evalTab)));
    el.querySelectorAll("[data-action='refresh-models']").forEach((b) => {
      b.addEventListener("click", async () => {
        await ctx.refreshModels?.();
        ctx.toast("已刷新模型列表");
      });
    });
    el.querySelectorAll("[data-probe-model]").forEach((b) => {
      b.addEventListener("click", () => runModelProbe(b.dataset.probeModel));
    });
    el.querySelectorAll("[data-view-probe]").forEach((b) => {
      b.addEventListener("click", () => {
        const m = allModels().find((x) => x.id === b.dataset.viewProbe);
        if (m?.last_probe) {
          state.probeResult = { model: m.name || m.id, world: m.last_probe.world, data: m.last_probe };
          render();
        }
      });
    });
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
    el.querySelector("[data-eval-sc-open]")?.addEventListener("click", () => {
      openScenarioPicker({
        title: "选择评测场景",
        multiple: true,
        selectedIds: Array.from(state.selectedScenarios),
        items: buildScenarioItems(ctx.state.savedScenarios, { forEval: true, worlds: ctx.state.worlds }),
        suites: SCENARIO_SUITES,
        onConfirm: (ids) => {
          state.selectedScenarios = new Set(ids);
          render();
        },
        onDelete: async (id) => {
          try {
            await deleteScenario(id);
            ctx.state.scenarioCache?.delete(id);
            state.selectedScenarios.delete(id);
            await ctx.refreshScenarios?.();
            ctx.toast("已删除场景");
          } catch (e) {
            ctx.toast(`删除失败：${e.message}`);
            throw e;
          }
        },
      });
    });
    el.querySelectorAll("[data-eval-sc-remove]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedScenarios.delete(btn.dataset.evalScRemove);
        render();
      });
    });
    const sd = el.querySelector("[data-action='sweep-duration']");
    if (sd) sd.addEventListener("input", () => { state.durationS = Math.max(2, Math.min(30, Number(sd.value) || 6)); });
    const slm = el.querySelector("[data-action='sweep-lidar-mode']");
    if (slm) slm.addEventListener("change", () => { state.lidarMode = slm.value; });
    const rs = el.querySelector("[data-action='run-sweep']");
    if (rs) rs.addEventListener("click", () => runBatchEval());
    const cm = el.querySelector("[data-action='cancel-matrix']");
    if (cm) cm.addEventListener("click", () => cancelMatrix());
    const rh = el.querySelector("[data-action='refresh-history']");
    if (rh) rh.addEventListener("click", () => refreshHistory());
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
