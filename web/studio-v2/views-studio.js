/* Workspace 2: Studio — Authoring & Single-Run Debugger (Compose · Live Drive / Replay) */
import {
  advanceDriveSession,
  createDriveSession,
  deleteDriveSession,
  deleteScenario,
  getScenario,
  saveScenario,
  setLidarMode,
  worldQuery,
} from "./api.js";

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function createStudioView(ctx) {
  const state = {
    mode: "compose", // compose | drive
    drawerOpen: true,
    sessionId: null,
    runId: null,
    tick: 0,
    camera: "cockpit",
    scenario: "straight",
    modelId: "human",
    lidarMode: null,
    lidarBusy: false,
    running: false,
    paused: true,
    frameUrl: null,
    telemetry: null,
    driveErr: null,
    starting: false,
    keys: new Set(),
    gear: "forward",
    loopTimer: null,
    advancing: false,
    recordedControls: [],
    recordedTickMs: 100,
    variation: {
      lateralOffsets: "0.0",
      cutinLeadTime: "0.0",
      actorSpeedMps: 4.0,
      triggerGapM: 16.0,
      durationS: 10.0,
    },
  };

  function allModels() {
    return ctx.state.a1Caps?.models || [];
  }

  function selectedModel() {
    if (!state.modelId || state.modelId === "human") return null;
    return allModels().find((m) => m.id === state.modelId) || null;
  }

  function stopDriveLoop() {
    state.running = false;
    state.paused = true;
    if (state.loopTimer) {
      clearTimeout(state.loopTimer);
      state.loopTimer = null;
    }
  }

  async function destroySession() {
    stopDriveLoop();
    state.starting = false;
    state.frameUrl = null;
    state.telemetry = null;
    state.driveErr = null;
    state.keys.clear();
    state.recordedControls = [];
    if (state.sessionId) {
      const id = state.sessionId;
      state.sessionId = null;
      await deleteDriveSession(id);
    }
  }

  async function startDriveSession() {
    const w = ctx.currentWorld();
    if (!w?.available || state.starting) return;
    await destroySession();
    state.starting = true;
    state.driveErr = null;
    render();
    try {
      const model = selectedModel();
      const opts = {
        scenario: state.scenario,
        camera: state.camera,
      };
      if (model) {
        opts.model_id = model.id;
        opts.model_sha256 = model.sha256;
      }
      const s = await createDriveSession(w, opts);
      state.sessionId = s.session_id;
      state.runId = s.run_id;
      state.tick = s.tick || 0;
      state.telemetry = s;
      state.recordedControls = [];
      state.recordedTickMs = Math.round((s.fixed_delta_seconds || 0.1) * 1000);
      const step0 = await advanceDriveSession(state.sessionId, {
        run_id: state.runId,
        expected_tick: state.tick,
      });
      state.starting = false;
      state.paused = false;
      state.running = true;
      applyStep(step0);
      document.activeElement?.blur?.();
      scheduleLoop();
      updateDriveHud();
      ctx.toast(`已进入实时试驾（${model ? model.name : "人工 WASD / 方向键"}）`);
    } catch (e) {
      state.starting = false;
      state.driveErr = e.message;
      render();
    }
  }

  function currentControl() {
    const throttle = state.keys.has("KeyW") || state.keys.has("ArrowUp") ? 0.55 : 0.0;
    const brake = state.keys.has("KeyS") || state.keys.has("ArrowDown") ? 0.72 : 0.0;
    let steering = 0.0;
    if (state.keys.has("KeyA") || state.keys.has("ArrowLeft")) steering += 0.22;
    if (state.keys.has("KeyD") || state.keys.has("ArrowRight")) steering -= 0.22;
    return { steering_rad: steering, throttle, brake, gear: state.gear };
  }

  function applyStep(res) {
    const hadFrame = Boolean(state.frameUrl);
    state.tick = res.tick ?? state.tick;
    state.runId = res.run_id ?? state.runId;
    state.telemetry = res;
    const camUrl = res.observations?.camera?.url || res.frame_url || res.camera?.url;
    if (camUrl) {
      state.frameUrl = `${camUrl}${camUrl.includes("?") ? "&" : "?"}t=${Date.now()}`;
    } else if (state.sessionId) {
      state.frameUrl = `/api/sessions/${encodeURIComponent(state.sessionId)}/camera?tick=${state.tick}&_=${Date.now()}`;
    }
    if (!hadFrame && state.frameUrl) {
      render();
    } else {
      updateDriveHud();
    }
  }

  async function stepOnce() {
    if (!state.sessionId || state.advancing) return;
    state.advancing = true;
    try {
      const payload = {
        run_id: state.runId,
        expected_tick: state.tick,
      };
      // Backend returns HTTP 409 if manual control is sent to a model-bound session.
      const manual = !selectedModel();
      if (manual) {
        payload.control = currentControl();
      }
      const res = await advanceDriveSession(state.sessionId, payload);
      if (manual && state.recordedControls.length < 2000) {
        state.recordedControls.push({ ...payload.control });
      }
      applyStep(res);
      if (res.terminated || res.terminal) {
        stopDriveLoop();
        const reason = res.termination_reason || res.terminal || res.error || "ended";
        state.driveErr = res.error ? `${reason}: ${res.error}` : null;
        ctx.toast(`仿真终止：${reason}`);
        render();
      }
    } catch (e) {
      state.driveErr = e.message;
      stopDriveLoop();
      ctx.toast(`推进失败：${e.message}`);
      render();
    } finally {
      state.advancing = false;
    }
  }

  function scheduleLoop() {
    if (!state.running || state.paused) return;
    state.loopTimer = setTimeout(async () => {
      await stepOnce();
      if (state.running && !state.paused) scheduleLoop();
    }, 105);
  }

  function updateDriveHud() {
    const el = document.getElementById("view-studio");
    if (!el || state.mode !== "drive") return;
    const img = el.querySelector("#studio-drive-img");
    if (img && state.frameUrl) img.src = state.frameUrl;
    const bus = state.telemetry?.state?.vehicle?.bus || state.telemetry?.vehicle?.bus || {};
    const tVal = el.querySelector("#hud-time");
    const vVal = el.querySelector("#hud-speed");
    const gVal = el.querySelector("#hud-gear");
    const cVal = el.querySelector("#hud-contact");
    const elapsedS = state.telemetry?.elapsed_ms != null ? state.telemetry.elapsed_ms / 1000 : (state.telemetry?.time_s ?? state.tick * 0.1);
    if (tVal) tVal.textContent = `${elapsedS.toFixed(2)} s`;
    if (vVal) vVal.textContent = `${((bus.speed_mps ?? 0) * 3.6).toFixed(1)} km/h`;
    if (gVal) gVal.textContent = state.gear === "reverse" ? "R" : "D";
    if (cVal) {
      const contacts = state.telemetry?.state?.vehicle?.chassis_contacts || state.telemetry?.vehicle?.chassis_contacts || [];
      cVal.textContent = contacts.length ? `COLLISION (${contacts.length})` : "CONTACT OK";
      cVal.className = `te-tag ${contacts.length ? "te-tag-orange" : "te-tag-dark"}`;
    }
    const playBtn = el.querySelector("[data-action='toggle-play']");
    if (playBtn) playBtn.textContent = state.paused ? "继续 (Space)" : "暂停 (Space)";
    const recBtn = el.querySelector("[data-action='export-controls']");
    if (recBtn) {
      recBtn.disabled = state.recordedControls.length === 0;
      recBtn.textContent = state.recordedControls.length ? `导出 JSON (${state.recordedControls.length})` : "导出 JSON";
    }
    const sendRecBtn = el.querySelector("[data-action='send-controls-synth']");
    if (sendRecBtn) {
      sendRecBtn.disabled = state.recordedControls.length === 0;
    }
  }

  const DRIVE_CODES = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]);
  window.addEventListener("keydown", (ev) => {
    if (ctx.state.workspace !== "studio" || state.mode !== "drive") return;
    if (ev.ctrlKey || ev.altKey || ev.metaKey) return;
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (!selectedModel() && DRIVE_CODES.has(ev.code)) {
      ev.preventDefault();
      state.keys.add(ev.code);
      if (state.sessionId && state.paused) {
        state.paused = false;
        state.running = true;
        scheduleLoop();
        updateDriveHud();
      }
    } else if (ev.code === "Space" && state.sessionId) {
      ev.preventDefault();
      state.paused = !state.paused;
      state.running = !state.paused;
      if (!state.paused) scheduleLoop();
      updateDriveHud();
    } else if (!selectedModel() && ev.code === "KeyG") {
      ev.preventDefault();
      state.gear = state.gear === "forward" ? "reverse" : "forward";
      updateDriveHud();
    }
  });
  window.addEventListener("keyup", (ev) => {
    if (state.keys.has(ev.code)) {
      ev.preventDefault();
      state.keys.delete(ev.code);
    }
  });
  window.addEventListener("blur", () => state.keys.clear());

  function setMode(mode) {
    if (mode === "explore") {
      ctx.navigate("worlds", "explore");
      return;
    }
    if (mode && ["compose", "drive"].includes(mode)) {
      if (state.mode === "drive" && mode !== "drive") stopDriveLoop();
      state.mode = mode;
    }
    render();
  }

  function requestTrafficDoc() {
    return new Promise((resolve, reject) => {
      const frame = document.getElementById("studio-compose-frame");
      if (!frame?.contentWindow) {
        reject(new Error("编排视图尚未就绪，请稍候重试"));
        return;
      }
      const reqId = `req_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
      const timer = setTimeout(() => {
        window.removeEventListener("message", onMsg);
        reject(new Error("读取编排场景超时，请确认地图已完成加载"));
      }, 6000);
      function onMsg(ev) {
        if (ev.origin !== location.origin) return;
        const msg = ev.data || {};
        if (msg.type === "roadworld:traffic:doc" && msg.reqId === reqId) {
          clearTimeout(timer);
          window.removeEventListener("message", onMsg);
          if (msg.ok) resolve(msg);
          else reject(new Error(msg.error || "场景校验失败"));
        }
      }
      window.addEventListener("message", onMsg);
      frame.contentWindow.postMessage({ type: "roadworld:traffic:get", reqId }, location.origin);
    });
  }

  function loadTrafficIntoFrame(trafficDoc) {
    return new Promise((resolve, reject) => {
      const frame = document.getElementById("studio-compose-frame");
      if (!frame?.contentWindow) {
        reject(new Error("编排视图尚未就绪"));
        return;
      }
      const reqId = `load_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
      const timer = setTimeout(() => {
        window.removeEventListener("message", onMsg);
        reject(new Error("载入场景超时"));
      }, 5000);
      function onMsg(ev) {
        if (ev.origin !== location.origin) return;
        const msg = ev.data || {};
        if (msg.type === "roadworld:traffic:loaded" && msg.reqId === reqId) {
          clearTimeout(timer);
          window.removeEventListener("message", onMsg);
          if (msg.ok) resolve();
          else reject(new Error(msg.error || "载入失败"));
        }
      }
      window.addEventListener("message", onMsg);
      frame.contentWindow.postMessage({ type: "roadworld:traffic:load", reqId, traffic: trafficDoc }, location.origin);
    });
  }

  async function openSaveScenarioModal() {
    const w = ctx.currentWorld();
    if (!w) return;
    let payload;
    try {
      payload = await requestTrafficDoc();
    } catch (e) {
      ctx.toast(e.message);
      return;
    }
    const backdrop = document.getElementById("app-modal");
    const heading = document.getElementById("modal-title");
    const body = document.getElementById("modal-body");
    if (!backdrop || !heading || !body) return;
    const defaultName = `${w.title} 场景 ${new Date().toTimeString().slice(0, 5)}`;
    const npcs = payload.traffic?.actors?.length ?? 0;
    const dur = payload.traffic?.duration_s ?? 0;
    heading.textContent = "保存到场景库";
    body.innerHTML = `
      <div class="te-picker" style="padding:20px;gap:14px;overflow-y:auto">
        <div class="te-hint-box">
          将当前编排的场景（<strong>${escapeHtml(w.title)}</strong> · ${npcs} 辆 NPC · ${dur} s）保存到场景库。保存后即可在 <strong>03 闭环评测</strong> 和 <strong>04 合成数据</strong> 的「选择场景 → 我编排的」中直接选用。
        </div>
        <div>
          <div class="te-kicker" style="margin-bottom:5px"><span>场景名称</span><span class="mono">必填</span></div>
          <input class="te-input" id="save-sc-name" value="${escapeHtml(defaultName)}" maxlength="96">
        </div>
        <div>
          <div class="te-kicker" style="margin-bottom:5px"><span>简短说明</span><span class="mono">可选</span></div>
          <input class="te-input" id="save-sc-desc" placeholder="例如：右车提前 0.5 s 切入，主车测试制动" maxlength="280">
        </div>
        <div>
          <div class="te-kicker" style="margin-bottom:5px"><span>标签（逗号分隔）</span><span class="mono">便于 100+ 场景筛选</span></div>
          <input class="te-input" id="save-sc-tags" value="自编" placeholder="切入, 博弈, 弯道">
        </div>
        <div id="save-sc-err" class="te-hint-box warn" style="display:none"></div>
        <div style="margin-top:auto;display:flex;justify-content:flex-end;gap:8px;padding-top:12px;border-top:1px solid var(--line)">
          <button type="button" class="te-btn te-btn-sm" id="save-sc-cancel">取消</button>
          <button type="button" class="te-btn te-btn-sm te-btn-orange" id="save-sc-ok">保存并入库</button>
        </div>
      </div>
    `;
    backdrop.classList.add("open");
    const nameInp = body.querySelector("#save-sc-name");
    setTimeout(() => { nameInp?.focus(); nameInp?.select(); }, 0);
    body.querySelector("#save-sc-cancel").onclick = () => ctx.closeModal();
    body.querySelector("#save-sc-ok").onclick = async () => {
      const btn = body.querySelector("#save-sc-ok");
      const errEl = body.querySelector("#save-sc-err");
      const name = body.querySelector("#save-sc-name").value.trim();
      const desc = body.querySelector("#save-sc-desc").value.trim();
      const tags = body.querySelector("#save-sc-tags").value.split(/[,，\s]+/).map((s) => s.trim()).filter(Boolean);
      if (!name) {
        errEl.textContent = "请输入场景名称";
        errEl.style.display = "block";
        return;
      }
      btn.disabled = true;
      btn.textContent = "保存中…";
      errEl.style.display = "none";
      try {
        const saved = await saveScenario({
          name,
          desc,
          tags,
          world_id: payload.world?.id || w.id,
          world_version: payload.world?.version || w.version,
          traffic: payload.traffic,
        });
        ctx.state.scenarioCache?.set(saved.id, { ...saved, traffic: payload.traffic });
        await ctx.refreshScenarios?.();
        ctx.closeModal();
        ctx.toast(`已保存「${saved.name}」到场景库`);
      } catch (e) {
        errEl.textContent = e.message;
        errEl.style.display = "block";
        btn.disabled = false;
        btn.textContent = "保存并入库";
      }
    };
  }

  function openSavedScenariosModal() {
    const w = ctx.currentWorld();
    const backdrop = document.getElementById("app-modal");
    const heading = document.getElementById("modal-title");
    const body = document.getElementById("modal-body");
    if (!backdrop || !heading || !body) return;
    const renderList = () => {
      const rows = (ctx.state.savedScenarios || []).filter((s) => !w || (s.world_id === w.id && s.world_version === w.version));
      heading.textContent = `已存场景 · ${w?.title || ""}（${rows.length}）`;
      body.innerHTML = `
        <div class="te-picker">
          <div class="te-picker-list">
            ${rows.length ? rows.map((s) => `
              <div class="te-picker-row" style="cursor:default;align-items:center">
                <div style="flex:1;min-width:0">
                  <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
                    <strong>${escapeHtml(s.name)}</strong>
                    <span class="mono" style="font-size:10.5px;color:var(--ink-2)">${escapeHtml(s.id)}</span>
                    ${(s.tags || []).map((t) => `<span class="te-tag">${escapeHtml(t)}</span>`).join("")}
                  </div>
                  <div style="font-size:12px;color:var(--ink-2);margin-top:2px">${escapeHtml(s.desc || "无说明")} · ${s.npcs} NPC · ${s.duration_s} s</div>
                </div>
                <div style="display:flex;gap:6px">
                  <button type="button" class="te-btn te-btn-sm te-btn-dark" data-lib-load="${escapeHtml(s.id)}">载入编辑</button>
                  <button type="button" class="te-btn te-btn-sm" data-lib-del="${escapeHtml(s.id)}">删除</button>
                </div>
              </div>
            `).join("") : `<div style="padding:36px 20px;text-align:center;color:var(--ink-2);font-size:12.5px">当前地图还没有已保存的编排场景。点上方橙色「保存到场景库」即可入库。</div>`}
          </div>
          <div class="te-picker-foot">
            <span style="font-size:12px;color:var(--ink-2)">已存场景会自动同步到 03 闭环评测 与 04 合成数据</span>
            <button type="button" class="te-btn te-btn-sm" id="lib-close">关闭</button>
          </div>
        </div>
      `;
      body.querySelector("#lib-close").onclick = () => ctx.closeModal();
      body.querySelectorAll("[data-lib-load]").forEach((btn) => {
        btn.onclick = async () => {
          try {
            const full = await getScenario(btn.dataset.libLoad);
            await loadTrafficIntoFrame(full.traffic);
            ctx.closeModal();
            ctx.toast(`已载入「${full.name}」`);
          } catch (e) {
            ctx.toast(`载入失败：${e.message}`);
          }
        };
      });
      body.querySelectorAll("[data-lib-del]").forEach((btn) => {
        btn.onclick = async () => {
          try {
            await deleteScenario(btn.dataset.libDel);
            ctx.state.scenarioCache?.delete(btn.dataset.libDel);
            await ctx.refreshScenarios?.();
            renderList();
            ctx.toast("已删除场景");
          } catch (e) {
            ctx.toast(`删除失败：${e.message}`);
          }
        };
      });
    };
    backdrop.classList.add("open");
    renderList();
  }

  function render() {
    const el = document.getElementById("view-studio");
    if (!el) return;
    const w = ctx.currentWorld();
    const qs = worldQuery(w);
    const embedQs = worldQuery(w, { embed: 1 });
    ctx.state.sharedVariation = state.variation;

    const composeUrl = `/traffic.html${embedQs}`;

    const models = allModels();
    const realModels = models.filter((m) => m.kind === "http_external");
    const debugModels = models.filter((m) => m.kind !== "http_external" && m.id !== "human");
    if (state.modelId !== "human" && !models.some((m) => m.id === state.modelId)) {
      state.modelId = "human";
    }
    const activeModel = selectedModel();
    const scenarioLabels = {
      straight: "直行前车",
      collision: "静止障碍",
      solo: "单车自由",
    };

    el.innerHTML = `
      <div class="te-subbar">
        <div style="display:flex;align-items:center;gap:12px">
          <div class="te-seg" role="tablist" aria-label="Studio 模式">
            <button class="te-seg-btn ${state.mode === "compose" ? "active" : ""}" data-studio-mode="compose">01 场景编排</button>
            <button class="te-seg-btn ${state.mode === "drive" ? "active" : ""}" data-studio-mode="drive">02 实时试驾</button>
          </div>
          <span class="te-tag mono">${escapeHtml(w?.id || "—")}</span>
        </div>

        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          ${state.mode === "compose" ? `
            <button class="te-btn te-btn-sm te-btn-orange" data-action="save-scenario" ${!w?.available ? "disabled" : ""}>
              <span>保存到场景库</span><span class="mono">+</span>
            </button>
            <button class="te-btn te-btn-sm" data-action="open-saved-scenarios">
              <span>已存场景 (${(ctx.state.savedScenarios || []).filter((s) => w && s.world_id === w.id && s.world_version === w.version).length})</span>
            </button>
            <button class="te-btn te-btn-sm ${state.drawerOpen ? "te-btn-dark" : ""}" data-action="toggle-drawer">
              <span>${state.drawerOpen ? "收起变体抽屉" : "展开变体抽屉"}</span>
            </button>
          ` : ""}
          ${state.mode === "drive" ? `
            <select class="te-select" data-action="drive-model" aria-label="选择控制源" style="width:196px;height:29px;font-size:11.5px">
              <option value="human" ${state.modelId === "human" ? "selected" : ""}>控制源：人工 WASD</option>
              ${realModels.length ? `
                <optgroup label="已挂载驾驶模型">
                  ${realModels.map((m) => `<option value="${escapeHtml(m.id)}" ${state.modelId === m.id ? "selected" : ""}>模型：${escapeHtml(m.name || m.id)}</option>`).join("")}
                </optgroup>
              ` : ""}
              ${debugModels.length ? `
                <optgroup label="内置调试探针（非训练模型）">
                  ${debugModels.map((m) => `<option value="${escapeHtml(m.id)}" ${state.modelId === m.id ? "selected" : ""}>探针：${escapeHtml(m.name || m.id)}</option>`).join("")}
                </optgroup>
              ` : ""}
            </select>
            <button class="te-btn te-btn-sm" data-action="refresh-models" title="刷新已挂载模型列表" style="padding:0 8px">↻</button>
            <select class="te-select" data-action="drive-camera" style="width:128px;height:29px;font-size:11.5px">
              <option value="cockpit" ${state.camera === "cockpit" ? "selected" : ""}>前视任务相机</option>
              <option value="chase" ${state.camera === "chase" ? "selected" : ""}>车后跟拍</option>
            </select>
            <select class="te-select" data-action="drive-scenario" style="width:108px;height:29px;font-size:11.5px">
              <option value="straight" ${state.scenario === "straight" ? "selected" : ""}>直行前车</option>
              <option value="collision" ${state.scenario === "collision" ? "selected" : ""}>静止障碍</option>
              <option value="solo" ${state.scenario === "solo" ? "selected" : ""}>单车自由</option>
            </select>
            <select class="te-select mono" data-action="drive-lidar-mode" aria-label="LiDAR 返回模型" style="width:162px;height:29px;font-size:11px" ${state.lidarBusy ? "disabled" : ""}>
              <option value="geometric" ${(state.lidarMode || ctx.state.status?.lidar?.mode || "geometric") === "geometric" ? "selected" : ""}>LiDAR: 几何</option>
              <option value="physical" ${(state.lidarMode || ctx.state.status?.lidar?.mode || "geometric") === "physical" ? "selected" : ""}>LiDAR: 物理+Raydrop</option>
            </select>
            <button class="te-btn te-btn-sm" data-modal-title="反事实时间分支 · ${escapeHtml(w?.title || "")}" data-modal-url="/futures.html${qs}">Fork 分叉</button>
          ` : ""}
        </div>
      </div>

      <div class="te-studio-body">
        ${state.mode === "compose" ? `
          <iframe id="studio-compose-frame" class="te-iframe" style="flex:1" src="${composeUrl}" title="多车场景编排"></iframe>
          ${state.drawerOpen ? `
            <aside class="te-studio-drawer" aria-label="程序化变体配方">
              <div class="te-sec">
                <div class="te-kicker"><span>VARIATIONS · 共享变体配方</span><span class="mono">SHARED</span></div>
                <p class="te-desc">同一组参数同时带入 <strong>闭环评测</strong> 与 <strong>合成数据</strong>。</p>
              </div>
              <div class="te-sec">
                <div class="te-kicker"><span>横向偏轨扫参 (m)</span><span class="mono">CSV</span></div>
                <input class="te-input mono" data-var="lateralOffsets" value="${escapeHtml(state.variation.lateralOffsets)}">

                <div class="te-kicker" style="margin-top:4px"><span>切入时机偏移 (s)</span><span class="mono">负值=提前</span></div>
                <input class="te-input mono" data-var="cutinLeadTime" value="${escapeHtml(state.variation.cutinLeadTime)}">

                <div class="te-btn-grid" style="margin-top:4px">
                  <div>
                    <div class="te-kicker" style="margin-bottom:4px"><span>旁车速度 m/s</span></div>
                    <input class="te-input mono" type="number" step="0.5" data-var="actorSpeedMps" value="${state.variation.actorSpeedMps}">
                  </div>
                  <div>
                    <div class="te-kicker" style="margin-bottom:4px"><span>触发纵距 m</span></div>
                    <input class="te-input mono" type="number" step="1" data-var="triggerGapM" value="${state.variation.triggerGapM}">
                  </div>
                </div>

                <div class="te-kicker" style="margin-top:4px"><span>单次时长 (s)</span></div>
                <input class="te-input mono" type="number" step="1" data-var="durationS" value="${state.variation.durationS}">
              </div>
              <div class="te-sec" style="border-bottom:0">
                <button class="te-btn te-btn-orange" data-action="send-eval"><span>带入闭环评测</span><span class="mono">03 →</span></button>
                <button class="te-btn te-btn-dark" data-action="send-synth"><span>带入合成数据</span><span class="mono">04 →</span></button>
              </div>
            </aside>
          ` : ""}
        ` : `
          <div class="te-aperture-col" style="flex:1">
            <div class="te-aperture">
              ${state.frameUrl
                ? `<img id="studio-drive-img" src="${state.frameUrl}" alt="GPU 实时任务相机帧">`
                : `<div class="te-sheet" style="max-width:460px">
                     <div class="te-sheet-head">
                       <span>CLOSED-LOOP DRIVE · 10 HZ</span>
                       <span class="te-tag te-tag-orange">PHYSX + GPU</span>
                     </div>
                     <div class="te-sheet-body">
                       <p class="te-desc">
                         当前世界：<strong>${escapeHtml(w?.title || "—")}</strong><br>
                         控制源：<strong>${escapeHtml(activeModel ? activeModel.name : "人工 WASD")}</strong> · 场景：<strong>${scenarioLabels[state.scenario] || state.scenario}</strong>
                       </p>
                       ${!realModels.length ? `<div class="te-hint-box">尚未挂载真实驾驶模型。如需在此直接挂模型试驾，请使用 <code>./studio.sh --with-models --port 8930</code> 启动。</div>` : ""}
                       ${state.driveErr ? `<div class="te-hint-box warn">${escapeHtml(state.driveErr)}</div>` : ""}
                       <button class="te-btn te-btn-orange" data-action="start-drive" ${state.starting ? "disabled" : ""}><span>${state.starting ? "正在启动仿真…" : "启动实时试驾"}</span><span class="mono">▶</span></button>
                     </div>
                   </div>`}
              <div class="te-aperture-badge mono">
                ${escapeHtml(activeModel ? activeModel.name : "MANUAL")} · ${state.camera === "cockpit" ? "前视" : "跟拍"} · ${scenarioLabels[state.scenario] || state.scenario}
              </div>
              ${state.frameUrl && state.driveErr ? `<div class="te-aperture-rec mono">${escapeHtml(state.driveErr)}</div>` : ""}
            </div>

            <div class="te-deck" style="grid-template-columns: 320px minmax(0, 1fr) 260px">
              <div class="te-deck-cell">
                <div class="te-kicker">
                  <span>TRANSPORT</span>
                  <span class="mono">${activeModel ? "模型驾驶 · SPACE" : "WASD · G · SPACE"}</span>
                </div>
                <div style="display:flex;gap:6px;flex-wrap:wrap">
                  <button class="te-btn te-btn-sm te-btn-orange" data-action="start-drive">${state.sessionId ? "重置" : "启动"}</button>
                  <button class="te-btn te-btn-sm" data-action="toggle-play" ${!state.sessionId ? "disabled" : ""}>${state.paused ? "继续 (Space)" : "暂停 (Space)"}</button>
                  <button class="te-btn te-btn-sm" data-action="step-once" ${!state.sessionId ? "disabled" : ""}>+100ms</button>
                  ${!activeModel ? `<button class="te-btn te-btn-sm te-btn-dark" data-action="send-controls-synth" ${state.recordedControls.length === 0 ? "disabled" : ""} title="直接将本次手开轨迹带入「合成数据」">送入合成数据 →</button>` : ""}
                  ${!activeModel ? `<button class="te-btn te-btn-sm" data-action="export-controls" ${state.recordedControls.length === 0 ? "disabled" : ""} title="下载 roadworld.controls.v1 JSON">${state.recordedControls.length ? `导出 JSON (${state.recordedControls.length})` : "导出 JSON"}</button>` : ""}
                </div>
              </div>
              <div class="te-deck-cell">
                <div class="te-kicker"><span>TELEMETRY · 10 MS PHYSICS</span><span class="mono">30 MS ACTUATION</span></div>
                <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px" class="mono">
                  <div><div style="font-size:10px;color:var(--ink-2)">TIME</div><strong id="hud-time" style="font-size:18px">0.00 s</strong></div>
                  <div><div style="font-size:10px;color:var(--ink-2)">SPEED</div><strong id="hud-speed" style="font-size:18px">0.0 km/h</strong></div>
                  <div><div style="font-size:10px;color:var(--ink-2)">GEAR</div><strong id="hud-gear" style="font-size:18px">${state.gear === "reverse" ? "R" : "D"}</strong></div>
                </div>
              </div>
              <div class="te-deck-cell">
                <div class="te-kicker"><span>CHASSIS & SENSOR</span><span id="hud-contact" class="te-tag te-tag-dark">READY</span></div>
                <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
                  ${activeModel ? `<span class="te-tag te-tag-orange mono">${escapeHtml((activeModel.sensors || []).join("+").toUpperCase() || "BUS")}</span>` : ""}
                  <span class="te-tag mono">${escapeHtml((ctx.state.status?.physics?.collider_model || "compound").toUpperCase())}</span>
                  <span class="te-tag ${(state.lidarMode || ctx.state.status?.lidar?.mode) === "physical" ? "te-tag-orange" : ""} mono">LIDAR:${escapeHtml((state.lidarMode || ctx.state.status?.lidar?.mode || "geometric").toUpperCase())}</span>
                </div>
              </div>
            </div>
          </div>
        `}
      </div>
    `;

    el.querySelectorAll("[data-studio-mode]").forEach((btn) => {
      btn.addEventListener("click", () => setMode(btn.dataset.studioMode));
    });
    el.querySelector("[data-action='save-scenario']")?.addEventListener("click", () => openSaveScenarioModal());
    el.querySelector("[data-action='open-saved-scenarios']")?.addEventListener("click", () => openSavedScenariosModal());
    el.querySelectorAll("[data-action='toggle-drawer']").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.drawerOpen = !state.drawerOpen;
        render();
      });
    });
    el.querySelectorAll("[data-var]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const k = inp.dataset.var;
        state.variation[k] = inp.type === "number" ? Number(inp.value) : inp.value;
        ctx.state.sharedVariation = state.variation;
      });
    });
    const sendEval = el.querySelector("[data-action='send-eval']");
    if (sendEval) sendEval.addEventListener("click", () => { ctx.navigate("evaluate", "run"); ctx.toast("已将变体参数带入闭环评测"); });
    const sendSynth = el.querySelector("[data-action='send-synth']");
    if (sendSynth) sendSynth.addEventListener("click", () => { ctx.navigate("synthesize"); ctx.toast("已将变体参数带入合成数据"); });

    el.querySelectorAll("[data-action='start-drive']").forEach((btn) => btn.addEventListener("click", () => startDriveSession()));
    const playBtn = el.querySelector("[data-action='toggle-play']");
    if (playBtn) {
      playBtn.addEventListener("click", () => {
        if (!state.sessionId) return;
        state.paused = !state.paused;
        state.running = !state.paused;
        if (!state.paused) scheduleLoop();
        updateDriveHud();
      });
    }
    const stepBtn = el.querySelector("[data-action='step-once']");
    if (stepBtn) stepBtn.addEventListener("click", () => stepOnce());
    const buildControlsDoc = () => ({
      schema: "roadworld.controls.v1",
      world_id: w.id,
      world_version: w.version,
      tick_ms: state.recordedTickMs === 50 ? 50 : 100,
      controls: state.recordedControls.map((c) => ({ ...c })),
    });
    const sendRecBtn = el.querySelector("[data-action='send-controls-synth']");
    if (sendRecBtn) {
      sendRecBtn.addEventListener("click", () => {
        if (!state.recordedControls.length || !w) return;
        const doc = buildControlsDoc();
        ctx.state.pendingRecording = {
          name: "实时试驾录制",
          doc,
        };
        ctx.navigate("synthesize");
        ctx.toast(`已将 ${doc.controls.length} 步手开轨迹送入「合成数据」`);
      });
    }
    const recBtn = el.querySelector("[data-action='export-controls']");
    if (recBtn) {
      recBtn.addEventListener("click", () => {
        if (!state.recordedControls.length || !w) return;
        const doc = buildControlsDoc();
        const blob = new Blob([JSON.stringify(doc, null, 2)], { type: "application/json" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = `roadworld-controls-${w.id}-${doc.controls.length}.json`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1500);
        ctx.toast("已导出手开轨迹 JSON");
      });
    }

    const modelSel = el.querySelector("[data-action='drive-model']");
    if (modelSel) {
      modelSel.addEventListener("change", () => {
        state.modelId = modelSel.value;
        if (state.sessionId) startDriveSession();
        else render();
      });
    }
    const refBtn = el.querySelector("[data-action='refresh-models']");
    if (refBtn) {
      refBtn.addEventListener("click", async () => {
        await ctx.refreshModels?.();
        ctx.toast("已刷新模型列表");
      });
    }
    const camSel = el.querySelector("[data-action='drive-camera']");
    if (camSel) camSel.addEventListener("change", () => { state.camera = camSel.value; if (state.sessionId) startDriveSession(); else render(); });
    const scSel = el.querySelector("[data-action='drive-scenario']");
    if (scSel) scSel.addEventListener("change", () => { state.scenario = scSel.value; if (state.sessionId) startDriveSession(); else render(); });
    const lmSel = el.querySelector("[data-action='drive-lidar-mode']");
    if (lmSel) {
      lmSel.addEventListener("change", async () => {
        const nextMode = lmSel.value;
        state.lidarBusy = true;
        render();
        try {
          const res = await setLidarMode(w, nextMode, state.sessionId);
          state.lidarMode = res?.lidar_mode || nextMode;
          if (ctx.state.status?.lidar) {
            ctx.state.status.lidar = { ...ctx.state.status.lidar, ...(res?.lidar || {}), mode: state.lidarMode };
          }
          ctx.toast(`LiDAR 已切换为 ${state.lidarMode === "physical" ? "物理材质 + Raydrop" : "几何最近面"}`);
        } catch (e) {
          ctx.toast(`切换 LiDAR 模式失败：${e.message}`);
        } finally {
          state.lidarBusy = false;
          render();
        }
      });
    }
    el.querySelectorAll("[data-modal-url]").forEach((btn) => {
      btn.addEventListener("click", () => ctx.openModal(btn.dataset.modalTitle, btn.dataset.modalUrl));
    });
    if (state.mode === "drive" && state.sessionId) updateDriveHud();
    if (state.mode === "drive" && !state.sessionId && !state.starting && !state.driveErr && w?.available && ctx.state.workspace === "studio") {
      setTimeout(() => {
        if (state.mode === "drive" && !state.sessionId && !state.starting && !state.driveErr && ctx.state.workspace === "studio") {
          startDriveSession();
        }
      }, 0);
    }
  }

  return { render, setMode, destroySession };
}
