/* Workspace 3: Evaluate — Swiss Data Matrix for Model Hub, Closed-Loop Batch Runs & Counterfactual Forensics */
import {
  listComparisons,
  probeModel,
  runInputProbeExperiment,
  runScanExperiment,
  runTransferSweep,
  worldQuery,
} from "./api.js";

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function createEvaluateView(ctx) {
  const state = {
    tab: "models", // models | runs | compare
    runningProbe: false,
    probeType: "image",
    probeResult: null,
    probeError: null,
    selectedWorlds: new Set(),
    sweepPath: "route",
    sweepOffsetM: -3.5,
    sweepRunning: false,
    sweepResult: null,
    sweepError: null,
    comparisons: [],
    compLoaded: false,
  };

  function ensureDefaults() {
    if (!state.selectedWorlds.size && ctx.state.worlds?.length) {
      for (const w of ctx.state.worlds.filter((x) => !x.visual_parent && x.available).slice(0, 4)) {
        state.selectedWorlds.add(w.id);
      }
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
    if (ctx.state.workspace === "evaluate" && state.tab === "compare") render();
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

  async function runBatchEval() {
    const ids = Array.from(state.selectedWorlds);
    if (!ids.length || state.sweepRunning) return;
    state.sweepRunning = true;
    state.sweepError = null;
    state.sweepResult = null;
    render();
    try {
      const v = ctx.state.sharedVariation || {};
      const res = await runTransferSweep(ids, {
        path: state.sweepPath,
        offset_m: Number(state.sweepOffsetM),
        other_speed_mps: Number(v.actorSpeedMps || 4.0),
        trigger_gap_m: Number(v.triggerGapM || 16.0),
        duration_s: Number(v.durationS || 10.0),
      });
      state.sweepResult = res;
      ctx.toast(`跨世界批量评测完成（${ids.length} 个世界）`);
    } catch (e) {
      state.sweepError = e.message;
    } finally {
      state.sweepRunning = false;
      render();
    }
  }

  function renderLeftControls() {
    const w = ctx.currentWorld();
    const qs = worldQuery(w);
    const a1Ready = Boolean(ctx.state.a1Caps?.modelHub);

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
        </div>
      `;
    }

    if (state.tab === "runs") {
      ensureDefaults();
      const worlds = (ctx.state.worlds || []).filter((x) => !x.visual_parent && x.available);
      return `
        <div class="te-sec">
          <div class="te-kicker">
            <span>TARGET WORLDS · 批量矩阵</span>
            <span class="mono">${state.selectedWorlds.size} / ${worlds.length}</span>
          </div>
          <div class="te-check-list" style="max-height:240px;overflow-y:auto">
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
          <div class="te-btn-grid">
            <div>
              <div class="te-kicker" style="margin-bottom:4px"><span>行驶参考线</span></div>
              <select class="te-select" data-action="sweep-path">
                <option value="route" ${state.sweepPath === "route" ? "selected" : ""}>沿参考轨迹</option>
                <option value="heading" ${state.sweepPath === "heading" ? "selected" : ""}>沿起点航向</option>
              </select>
            </div>
            <div>
              <div class="te-kicker" style="margin-bottom:4px"><span>横向偏移 m</span></div>
              <input class="te-input mono" type="number" step="0.5" data-action="sweep-offset" value="${state.sweepOffsetM}">
            </div>
          </div>
          <button class="te-btn te-btn-orange" data-action="run-sweep" ${state.sweepRunning || !state.selectedWorlds.size ? "disabled" : ""}>
            <span>${state.sweepRunning ? "批量执行中…" : "发起跨世界批量评测"}</span><span class="mono">▶</span>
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
        <div class="te-kicker"><span>CAUSAL FORENSICS</span><span class="mono">CHAIN</span></div>
        <p class="te-desc">追踪 <strong>传感器输入 → 模型指令 → 30 ms 执行延迟 → 物理后果</strong> 的首次差异链，输出离线断网可复核的 HTML/ZIP 证据包。</p>
        <button class="te-btn te-btn-orange" data-modal-title="反事实时间分支 · ${escapeHtml(w?.title || "")}" data-modal-url="/futures.html${qs}">
          <span>打开反事实时间分支</span><span class="mono">↗</span>
        </button>
        <button class="te-btn" data-action="refresh-comp"><span>刷新历史对照记录</span><span class="mono">↻</span></button>
      </div>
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
              note: "由启动 --components 挂载；外部已训练模型可通过同步 HTTP 或 A1 /api/models 动态注册接入。",
            },
            {
              id: "probe-image",
              name: "图像亮度反作弊探针 (image-probe)",
              kind: "PROBE",
              status: "READY",
              sensors: "FRONT JPEG (RESTRICTED)",
              note: "对比原输入与置黑输入，拦截只依赖自车状态 (Ego-Status) 的捷径策略。",
            },
            {
              id: "probe-scan",
              name: "扫描制动通路示例 (scan-feedback)",
              kind: "PROBE",
              status: "READY",
              sensors: "NARROW-BAND GEOMETRIC LIDAR",
              note: "对比正常、复跑、屏蔽扫描与无前车四组，验证传感器交付时钟与误触发边界。",
            },
          ];

      return `
        <section class="te-sheet">
          <div class="te-sheet-head">
            <span class="mono" style="font-weight:700">01 / MODEL HUB · 被测算法与控制源</span>
            <span class="te-tag ${a1Ready ? "te-tag-orange" : ""}">${a1Ready ? "A1 /api/models READY" : "BASELINE · A1 IN PROGRESS"}</span>
          </div>
          <div style="overflow-x:auto">
            <table class="te-table">
              <thead>
                <tr><th>ID</th><th>控制源 / 模型</th><th>传感器观测接口</th><th>状态</th><th>说明</th></tr>
              </thead>
              <tbody>
                ${models.map((m) => `
                  <tr>
                    <td class="mono">${escapeHtml(m.id || "—")}</td>
                    <td><strong>${escapeHtml(m.name)}</strong></td>
                    <td class="mono" style="font-size:11px;color:var(--ink-2)">${escapeHtml(m.sensors || "—")}</td>
                    <td><span class="te-tag ${m.status === "ACTIVE" ? "te-tag-dark" : ""}">${escapeHtml(m.status || m.kind || "READY")}</span></td>
                    <td style="color:var(--ink-2);font-size:12px">${escapeHtml(m.note || "")}</td>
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
              : `<p class="te-desc">在左侧选择探针并点击运行，此处将展示首次控制指令差异、生效延迟与传感器干预对照数据。</p>`}
          </div>
        </section>
      `;
    }

    if (state.tab === "runs") {
      const rows = state.sweepResult?.results || state.sweepResult?.rows || [];
      return `
        <section class="te-sheet">
          <div class="te-sheet-head">
            <span class="mono" style="font-weight:700">BATCH EVALUATION MATRIX · 完成 / 中断 / 不支持严格分列</span>
            ${state.sweepResult?.counts ? `
              <div style="display:flex;gap:6px">
                <span class="te-tag te-tag-dark">COMPLETED ${state.sweepResult.counts.completed ?? 0}</span>
                <span class="te-tag te-tag-orange">INTERRUPTED ${state.sweepResult.counts.interrupted ?? 0}</span>
                <span class="te-tag">UNSUPPORTED ${state.sweepResult.counts.unsupported ?? 0}</span>
              </div>
            ` : `<span class="te-tag">AWAITING RUN</span>`}
          </div>
          ${rows.length ? `
            <div style="overflow-x:auto">
              <table class="te-table">
                <thead><tr><th>世界</th><th>结果分类</th><th>触发时刻</th><th>说明 / 终止原因</th></tr></thead>
                <tbody>
                  ${rows.map((r) => {
                    const st = r.status || (r.ok ? "completed" : "interrupted");
                    const cls = st === "completed" ? "te-tag-dark" : st === "unsupported" ? "" : "te-tag-orange";
                    return `
                      <tr>
                        <td><strong>${escapeHtml(r.title || r.world || "—")}</strong></td>
                        <td><span class="te-tag ${cls}">${escapeHtml(st.toUpperCase())}</span></td>
                        <td class="mono">${r.trigger_time_s != null ? `${Number(r.trigger_time_s).toFixed(2)} s` : "—"}</td>
                        <td style="color:var(--ink-2)">${escapeHtml(r.reason || r.error || "正常完成对照")}</td>
                      </tr>
                    `;
                  }).join("")}
                </tbody>
              </table>
            </div>
          ` : state.sweepResult ? `
            <div class="te-sheet-body"><pre class="te-code">${escapeHtml(JSON.stringify(state.sweepResult, null, 2).slice(0, 2600))}</pre></div>
          ` : `
            <div class="te-sheet-body">
              <p class="te-desc">在左侧勾选多个真实世界或试验场，点击「发起跨世界批量评测」。系统将固定场景变体与世界 SHA-256 版本，按独立物理时钟执行并把完成、中断与不支持样本严格分列展示。</p>
            </div>
          `}
        </section>
      `;
    }

    const items = state.comparisons || [];
    return `
      <section class="te-sheet">
        <div class="te-sheet-head">
          <span class="mono" style="font-weight:700">COUNTERFACTUAL COMPARISONS · 归因对照记录</span>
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
            <p class="te-desc">当前服务暂无近期对照记录。可先在「01 Models」运行信号反作弊自检，或在左侧打开反事实时间分支生成对照包。</p>
          </div>
        `}
      </section>
    `;
  }

  function setTab(t) {
    if (["models", "runs", "compare"].includes(t)) state.tab = t;
    if (state.tab === "compare" && !state.compLoaded) refreshComparisons();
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

    el.querySelectorAll("[data-pick-world]").forEach((chk) => {
      chk.addEventListener("change", () => {
        if (chk.checked) state.selectedWorlds.add(chk.dataset.pickWorld);
        else state.selectedWorlds.delete(chk.dataset.pickWorld);
        render();
      });
    });
    const sp = el.querySelector("[data-action='sweep-path']");
    if (sp) sp.addEventListener("change", () => { state.sweepPath = sp.value; });
    const so = el.querySelector("[data-action='sweep-offset']");
    if (so) so.addEventListener("input", () => { state.sweepOffsetM = Number(so.value); });
    const rs = el.querySelector("[data-action='run-sweep']");
    if (rs) rs.addEventListener("click", () => runBatchEval());
    const rc = el.querySelector("[data-action='refresh-comp']");
    if (rc) rc.addEventListener("click", () => refreshComparisons());
    el.querySelectorAll("[data-modal-url]").forEach((b) => {
      b.addEventListener("click", () => ctx.openModal(b.dataset.modalTitle, b.dataset.modalUrl));
    });
  }

  return { render, setTab };
}
