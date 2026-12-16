/* Workspace 2: Studio — Swiss Instrument Sub-Toolbar + Full-Bleed Spatial Stage (Explore · Compose · Drive) */
import {
  advanceDriveSession,
  createDriveSession,
  deleteDriveSession,
  setLidarMode,
  worldQuery,
} from "./api.js";

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function createStudioView(ctx) {
  const state = {
    mode: "explore", // explore | compose | drive
    drawerOpen: true,
    sessionId: null,
    runId: null,
    tick: 0,
    camera: "cockpit",
    scenario: "straight",
    lidarMode: null,
    lidarBusy: false,
    running: false,
    paused: true,
    frameUrl: null,
    telemetry: null,
    driveErr: null,
    keys: new Set(),
    gear: "forward",
    loopTimer: null,
    advancing: false,
    variation: {
      lateralOffsets: "-2.0, 0.0, 2.0",
      cutinLeadTime: "0.0, -0.5",
      actorSpeedMps: 4.0,
      triggerGapM: 16.0,
      durationS: 10.0,
    },
  };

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
    if (state.sessionId) {
      const id = state.sessionId;
      state.sessionId = null;
      await deleteDriveSession(id);
    }
  }

  async function startDriveSession() {
    const w = ctx.currentWorld();
    if (!w?.available) return;
    await destroySession();
    state.driveErr = null;
    render();
    try {
      const s = await createDriveSession(w, {
        scenario: state.scenario,
        camera: state.camera,
      });
      state.sessionId = s.session_id;
      state.runId = s.run_id;
      state.tick = s.tick || 0;
      state.telemetry = s;
      const step0 = await advanceDriveSession(state.sessionId, {
        run_id: state.runId,
        expected_tick: state.tick,
      });
      applyStep(step0);
      ctx.toast("已启动 10 Hz 同步闭环驾驶会话");
    } catch (e) {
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
      const res = await advanceDriveSession(state.sessionId, {
        run_id: state.runId,
        expected_tick: state.tick,
        control: currentControl(),
      });
      applyStep(res);
      if (res.terminated) {
        stopDriveLoop();
        ctx.toast(`仿真终止：${res.termination_reason || "ended"}`);
        updateDriveHud();
      }
    } catch (e) {
      state.driveErr = e.message;
      stopDriveLoop();
      updateDriveHud();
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
  }

  window.addEventListener("keydown", (ev) => {
    if (ctx.state.workspace !== "studio" || state.mode !== "drive") return;
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (["KeyW", "KeyA", "KeyS", "KeyD", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(ev.code)) {
      state.keys.add(ev.code);
    } else if (ev.code === "Space" && state.sessionId) {
      ev.preventDefault();
      state.paused = !state.paused;
      state.running = !state.paused;
      if (!state.paused) scheduleLoop();
      updateDriveHud();
    } else if (ev.code === "KeyG") {
      state.gear = state.gear === "forward" ? "reverse" : "forward";
      updateDriveHud();
    }
  });
  window.addEventListener("keyup", (ev) => state.keys.delete(ev.code));

  function setMode(mode) {
    if (mode && ["explore", "compose", "drive"].includes(mode)) {
      if (state.mode === "drive" && mode !== "drive") stopDriveLoop();
      state.mode = mode;
    }
    render();
  }

  function render() {
    const el = document.getElementById("view-studio");
    if (!el) return;
    const w = ctx.currentWorld();
    const qs = worldQuery(w);
    const embedQs = worldQuery(w, { embed: 1 });
    ctx.state.sharedVariation = state.variation;

    const exploreUrl = w?.district ? `/district.html${embedQs}` : `/preview/index.html${embedQs}`;
    const composeUrl = `/traffic.html${embedQs}`;

    el.innerHTML = `
      <div class="te-subbar">
        <div style="display:flex;align-items:center;gap:12px">
          <div class="te-seg" role="tablist" aria-label="Studio 模式">
            <button class="te-seg-btn ${state.mode === "explore" ? "active" : ""}" data-studio-mode="explore">01 Explore 漫游</button>
            <button class="te-seg-btn ${state.mode === "compose" ? "active" : ""}" data-studio-mode="compose">02 Compose 编排</button>
            <button class="te-seg-btn ${state.mode === "drive" ? "active" : ""}" data-studio-mode="drive">03 Drive 闭环驾驶</button>
          </div>
          <span class="te-tag mono">${escapeHtml(w?.id || "—")}</span>
        </div>

        <div style="display:flex;align-items:center;gap:8px">
          ${state.mode === "compose" ? `
            <button class="te-btn te-btn-sm ${state.drawerOpen ? "te-btn-dark" : ""}" data-action="toggle-drawer">
              <span>${state.drawerOpen ? "收起变体抽屉" : "展开变体抽屉"}</span>
            </button>
          ` : ""}
          ${state.mode === "drive" ? `
            <select class="te-select" data-action="drive-camera" style="width:136px;height:29px;font-size:11.5px">
              <option value="cockpit" ${state.camera === "cockpit" ? "selected" : ""}>前视任务相机</option>
              <option value="chase" ${state.camera === "chase" ? "selected" : ""}>车后跟拍</option>
            </select>
            <select class="te-select" data-action="drive-scenario" style="width:116px;height:29px;font-size:11.5px">
              <option value="straight" ${state.scenario === "straight" ? "selected" : ""}>直行前车</option>
              <option value="collision" ${state.scenario === "collision" ? "selected" : ""}>静止障碍</option>
              <option value="solo" ${state.scenario === "solo" ? "selected" : ""}>单车自由</option>
            </select>
            <select class="te-select mono" data-action="drive-lidar-mode" aria-label="LiDAR 返回模型" style="width:172px;height:29px;font-size:11px" ${state.lidarBusy ? "disabled" : ""}>
              <option value="geometric" ${(state.lidarMode || ctx.state.status?.lidar?.mode || "geometric") === "geometric" ? "selected" : ""}>LiDAR: 几何</option>
              <option value="physical" ${(state.lidarMode || ctx.state.status?.lidar?.mode || "geometric") === "physical" ? "selected" : ""}>LiDAR: 物理+Raydrop</option>
            </select>
            <button class="te-btn te-btn-sm" data-modal-title="反事实时间分支 · ${escapeHtml(w?.title || "")}" data-modal-url="/futures.html${qs}">Fork 分叉</button>
          ` : ""}
        </div>
      </div>

      <div class="te-studio-body">
        ${state.mode === "explore" ? `
          <iframe class="te-iframe" src="${exploreUrl}" title="三维空间漫游"></iframe>
        ` : state.mode === "compose" ? `
          <iframe class="te-iframe" style="flex:1" src="${composeUrl}" title="多车场景编排"></iframe>
          ${state.drawerOpen ? `
            <aside class="te-studio-drawer" aria-label="程序化变体配方">
              <div class="te-sec">
                <div class="te-kicker"><span>VARIATIONS · 共享变体配方</span><span class="mono">SHARED</span></div>
                <p class="te-desc">同一组参数同时驱动 <strong>Evaluate 批量评测</strong> 与 <strong>Synthesize 合成批产</strong>，确保评测与训练同源。</p>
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
                <button class="te-btn te-btn-orange" data-action="send-eval"><span>带入 Evaluate 评测</span><span class="mono">03 →</span></button>
                <button class="te-btn te-btn-dark" data-action="send-synth"><span>带入 Synthesize 批产</span><span class="mono">04 →</span></button>
              </div>
            </aside>
          ` : ""}
        ` : `
          <div class="te-aperture-col" style="flex:1">
            <div class="te-aperture">
              ${state.frameUrl
                ? `<img id="studio-drive-img" src="${state.frameUrl}" alt="GPU 实时任务相机帧">`
                : `<div class="te-sheet" style="max-width:440px">
                     <div class="te-sheet-head">
                       <span>CLOSED-LOOP DRIVE · 10 HZ SYNCHRONOUS</span>
                       <span class="te-tag te-tag-orange">PHYSX + GPU</span>
                     </div>
                     <div class="te-sheet-body">
                       <p class="te-desc">当前世界：<strong>${escapeHtml(w?.title || "—")}</strong>。点击启动创建 PhysX 物理引擎与任务相机同步闭环会话。</p>
                       ${state.driveErr ? `<div class="te-tag te-tag-orange">${escapeHtml(state.driveErr)}</div>` : ""}
                       <div class="te-btn-grid">
                         <button class="te-btn te-btn-orange" data-action="start-drive"><span>启动闭环会话</span><span class="mono">▶</span></button>
                         <button class="te-btn" data-action="open-legacy-drive"><span>完整录制页</span><span class="mono">↗</span></button>
                       </div>
                     </div>
                   </div>`}
              <div class="te-aperture-badge mono">TASK CAMERA · ${state.camera.toUpperCase()} · ${state.scenario.toUpperCase()}</div>
            </div>

            <div class="te-deck">
              <div class="te-deck-cell">
                <div class="te-kicker"><span>TRANSPORT</span><span class="mono">WASD · G · SPACE</span></div>
                <div style="display:flex;gap:6px;flex-wrap:wrap">
                  <button class="te-btn te-btn-sm te-btn-orange" data-action="start-drive">${state.sessionId ? "重置" : "启动"}</button>
                  <button class="te-btn te-btn-sm" data-action="toggle-play" ${!state.sessionId ? "disabled" : ""}>${state.paused ? "继续 (Space)" : "暂停 (Space)"}</button>
                  <button class="te-btn te-btn-sm" data-action="step-once" ${!state.sessionId ? "disabled" : ""}>+100ms</button>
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
                  <span class="te-tag mono">${escapeHtml((ctx.state.status?.physics?.collider_model || "compound").toUpperCase())}</span>
                  <span class="te-tag ${(state.lidarMode || ctx.state.status?.lidar?.mode) === "physical" ? "te-tag-orange" : ""} mono">LIDAR:${escapeHtml((state.lidarMode || ctx.state.status?.lidar?.mode || "geometric").toUpperCase())}</span>
                  <button class="te-btn te-btn-sm" data-action="open-legacy-drive"><span>录制台</span><span class="mono">↗</span></button>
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
    if (sendEval) sendEval.addEventListener("click", () => { ctx.navigate("evaluate", "runs"); ctx.toast("已将变体参数带入 Evaluate"); });
    const sendSynth = el.querySelector("[data-action='send-synth']");
    if (sendSynth) sendSynth.addEventListener("click", () => { ctx.navigate("synthesize"); ctx.toast("已将变体参数带入 Synthesize"); });

    el.querySelectorAll("[data-action='start-drive']").forEach((btn) => btn.addEventListener("click", () => startDriveSession()));
    el.querySelectorAll("[data-action='open-legacy-drive']").forEach((btn) => {
      btn.addEventListener("click", () => ctx.openModal(`完整驾驶录制 · ${w?.title || ""}`, `/drive.html${qs}`));
    });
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
    const camSel = el.querySelector("[data-action='drive-camera']");
    if (camSel) camSel.addEventListener("change", () => { state.camera = camSel.value; if (state.sessionId) startDriveSession(); });
    const scSel = el.querySelector("[data-action='drive-scenario']");
    if (scSel) scSel.addEventListener("change", () => { state.scenario = scSel.value; if (state.sessionId) startDriveSession(); });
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
  }

  return { render, setMode, destroySession };
}
