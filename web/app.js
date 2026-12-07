(() => {
  "use strict";

  const TICK_SECONDS = 0.05;
  const MAX_STEER_RAD = 0.5;
  const WARMUP_MAX_STEPS = 4;
  const FPS_WINDOW_MS = 1500;
  const MAX_CONSECUTIVE_ADVANCE_ERRORS = 3;
  const MAX_VIEW_SYNC_ATTEMPTS = 4;
  const MAX_RESET_ATTEMPTS = 3;

  const SCENARIO_LABELS = {
    straight: "直行道路",
    collision: "碰撞测试",
  };

  const VIEW_LABELS = {
    chase: "车后跟拍",
    cockpit: "车载相机",
  };

  const dom = {
    statusPill: document.getElementById("backend-status-pill"),
    statusText: document.getElementById("backend-status-text"),
    scenarioButtons: Array.from(document.querySelectorAll("#scenario-group .seg-btn")),
    viewButtons: Array.from(document.querySelectorAll("#view-group .seg-btn")),
    btnPause: document.getElementById("btn-pause"),
    btnPauseLabel: document.getElementById("btn-pause-label"),
    iconPause: document.getElementById("icon-pause"),
    iconPlay: document.getElementById("icon-play"),
    btnReset: document.getElementById("btn-reset"),
    btnTrace: document.getElementById("btn-trace"),
    btnTouchToggle: document.getElementById("btn-touch-toggle"),
    stage: document.getElementById("stage"),
    cameraSlot: document.getElementById("camera-slot"),
    stagePlaceholder: document.getElementById("stage-placeholder"),
    placeholderTitle: document.getElementById("placeholder-title"),
    placeholderDetail: document.getElementById("placeholder-detail"),
    subsystemGrid: document.getElementById("subsystem-grid"),
    subRoad: document.getElementById("sub-road"),
    subPhysics: document.getElementById("sub-physics"),
    subCamera: document.getElementById("sub-camera"),
    subLidar: document.getElementById("sub-lidar"),
    btnRetryInit: document.getElementById("btn-retry-init"),
    hudScenario: document.getElementById("hud-scenario"),
    hudView: document.getElementById("hud-view"),
    hudTick: document.getElementById("hud-tick"),
    hudTime: document.getElementById("hud-time"),
    hudFps: document.getElementById("hud-fps"),
    collisionBadge: document.getElementById("collision-badge"),
    collisionText: document.getElementById("collision-text"),
    stageBanner: document.getElementById("stage-banner"),
    stageBannerText: document.getElementById("stage-banner-text"),
    stageBannerAction: document.getElementById("stage-banner-action"),
    lidarPip: document.getElementById("lidar-pip"),
    lidarSlot: document.getElementById("lidar-slot"),
    btnLidarClose: document.getElementById("btn-lidar-close"),
    touchControls: document.getElementById("touch-controls"),
    drivePads: Array.from(document.querySelectorAll(".drive-pad")),
    speedKmh: document.getElementById("speed-kmh"),
    speedMs: document.getElementById("speed-ms"),
    yawReadout: document.getElementById("yaw-readout"),
    steerFillLeft: document.getElementById("steer-fill-left"),
    steerFillRight: document.getElementById("steer-fill-right"),
    steerValue: document.getElementById("steer-value"),
    throttleFill: document.getElementById("throttle-fill"),
    throttleValue: document.getElementById("throttle-value"),
    brakeFill: document.getElementById("brake-fill"),
    brakeValue: document.getElementById("brake-value"),
    scenarioHint: document.getElementById("scenario-hint"),
    feedbackLine: document.getElementById("feedback-line"),
  };

  const state = {
    runEpoch: 0,
    viewEpoch: 0,
    sessionId: null,
    runId: null,
    scenario: "straight",
    view: "chase",
    tick: 0,
    timeS: 0,
    terminal: false,
    userPaused: false,
    haltedOnError: false,
    creatingSession: false,
    hasFrame: false,
    displayedRunId: "",
    displayedTick: -1,
    displayedView: null,
    lastSnapshot: null,
    seenCollisionKeys: new Set(),
    collisionCount: 0,
    lastCollisionTime: null,
    lidarDismissed: false,
    emaRttMs: 50,
    consecutiveAdvanceErrors: 0,
    consecutiveConflicts: 0,
    frameTimestamps: [],
    pumpRunning: false,
    pendingReset: null,
    activeReset: null,
    pendingViewSync: false,
    viewSyncAttempts: 0,
    warmupRemaining: 0,
    cameraImgEl: null,
    lidarImgEl: null,
    sleepResolve: null,
    sleepTimer: null,
    statusTimer: null,
    waitStartedAt: 0,
    waitTickTimer: null,
    touchVisible: false,
    control: {
      steering_rad: 0,
      throttle: 0,
      brake: 0,
    },
    lastInputSampleAt: performance.now(),
  };

  const pressedKeys = new Set();
  const activePointers = new Map(); // pointerId -> "left" | "right" | "throttle" | "brake"

  function clamp(val, min, max) {
    return Math.max(min, Math.min(max, val));
  }

  function formatError(err) {
    if (!err) return "未知错误";
    if (err.name === "AbortError") return "请求超时，后端响应较慢";
    return err.message || String(err);
  }

  async function fetchJson(url, options = {}, timeoutMs = 15000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const resp = await fetch(url, {
        ...options,
        signal: controller.signal,
        headers: {
          "Content-Type": "application/json",
          ...(options.headers || {}),
        },
      });
      const text = await resp.text();
      let data = null;
      if (text) {
        try {
          data = JSON.parse(text);
        } catch {
          data = null;
        }
      }
      if (!resp.ok) {
        const detail =
          (data && (data.error || data.detail || data.message)) ||
          text ||
          `HTTP ${resp.status}`;
        const error = new Error(detail);
        error.status = resp.status;
        error.payload = data;
        throw error;
      }
      return data;
    } finally {
      clearTimeout(timer);
    }
  }

  function sleepInterruptible(ms) {
    return new Promise((resolve) => {
      state.sleepResolve = resolve;
      state.sleepTimer = setTimeout(() => {
        state.sleepTimer = null;
        state.sleepResolve = null;
        resolve();
      }, ms);
    });
  }

  function wakePumpSleep() {
    if (state.sleepTimer !== null) {
      clearTimeout(state.sleepTimer);
      state.sleepTimer = null;
    }
    if (state.sleepResolve) {
      const resolve = state.sleepResolve;
      state.sleepResolve = null;
      resolve();
    }
  }

  function setStatusPill(tone, text) {
    dom.statusPill.dataset.tone = tone;
    dom.statusText.textContent = text;
  }

  function setFeedback(tone, text) {
    if (!text) {
      dom.feedbackLine.hidden = true;
      dom.feedbackLine.textContent = "";
      dom.feedbackLine.dataset.tone = "neutral";
      return;
    }
    dom.feedbackLine.hidden = false;
    dom.feedbackLine.dataset.tone = tone;
    dom.feedbackLine.textContent = text;
  }

  function showBanner(tone, text, actionLabel, onAction) {
    dom.stageBanner.hidden = false;
    dom.stageBanner.dataset.tone = tone;
    dom.stageBannerText.textContent = text;
    if (actionLabel && typeof onAction === "function") {
      dom.stageBannerAction.hidden = false;
      dom.stageBannerAction.textContent = actionLabel;
      dom.stageBannerAction.onclick = () => {
        dom.stageBannerAction.blur();
        onAction();
      };
    } else {
      dom.stageBannerAction.hidden = true;
      dom.stageBannerAction.onclick = null;
    }
  }

  function hideBanner() {
    dom.stageBanner.hidden = true;
    dom.stageBannerText.textContent = "";
    dom.stageBannerAction.hidden = true;
    dom.stageBannerAction.onclick = null;
  }

  function startWaitElapsed(title, baseDetail) {
    if (!state.waitStartedAt) {
      state.waitStartedAt = performance.now();
    }
    dom.stagePlaceholder.hidden = false;
    dom.placeholderTitle.textContent = title;
    const updateElapsed = () => {
      const sec = ((performance.now() - state.waitStartedAt) / 1000).toFixed(1);
      dom.placeholderDetail.textContent = `${baseDetail}（已等待 ${sec} s）`;
    };
    updateElapsed();
    if (state.waitTickTimer) clearInterval(state.waitTickTimer);
    state.waitTickTimer = setInterval(updateElapsed, 200);
  }

  function stopWaitElapsed() {
    state.waitStartedAt = 0;
    if (state.waitTickTimer) {
      clearInterval(state.waitTickTimer);
      state.waitTickTimer = null;
    }
  }

  function renderSubsystems(status) {
    if (!status) {
      dom.subsystemGrid.hidden = true;
      return;
    }
    dom.subsystemGrid.hidden = false;
    const setItem = (el, label, ok) => {
      const ready = Boolean(ok);
      el.dataset.ok = String(ready);
      el.textContent = `${label}: ${ready ? "就绪" : "未就绪"}`;
    };
    setItem(dom.subRoad, "道路", status.road);
    setItem(dom.subPhysics, "物理", status.physics);
    setItem(dom.subCamera, "高斯相机", status.camera);
    setItem(dom.subLidar, "几何扫描", status.lidar);
  }

  function getActiveIntent() {
    const left =
      pressedKeys.has("KeyA") ||
      pressedKeys.has("ArrowLeft") ||
      hasActivePointer("left");
    const right =
      pressedKeys.has("KeyD") ||
      pressedKeys.has("ArrowRight") ||
      hasActivePointer("right");
    const throttle =
      pressedKeys.has("KeyW") ||
      pressedKeys.has("ArrowUp") ||
      hasActivePointer("throttle");
    const brake =
      pressedKeys.has("KeyS") ||
      pressedKeys.has("ArrowDown") ||
      hasActivePointer("brake");

    return {
      steerDir: (left ? 1 : 0) - (right ? 1 : 0), // 正值=左转，负值=右转
      throttle: throttle ? 1 : 0,
      brake: brake ? 1 : 0,
    };
  }

  function hasActivePointer(action) {
    for (const val of activePointers.values()) {
      if (val === action) return true;
    }
    return false;
  }

  function stepControlState() {
    const now = performance.now();
    const dt = Math.min(0.25, Math.max(0.01, (now - state.lastInputSampleAt) / 1000));
    state.lastInputSampleAt = now;

    const intent = getActiveIntent();
    const targetSteer = intent.steerDir * MAX_STEER_RAD;

    if (intent.steerDir === 0) {
      state.control.steering_rad = 0;
    } else if (Math.sign(state.control.steering_rad) !== intent.steerDir) {
      // 首次按下立即给出明显转向响应，再快速平滑到 ±0.5 rad
      state.control.steering_rad = intent.steerDir * 0.25;
    } else {
      const slew = 3.0 * dt;
      const diff = targetSteer - state.control.steering_rad;
      if (Math.abs(diff) <= slew) {
        state.control.steering_rad = targetSteer;
      } else {
        state.control.steering_rad += Math.sign(diff) * slew;
      }
    }

    state.control.steering_rad = clamp(state.control.steering_rad, -MAX_STEER_RAD, MAX_STEER_RAD);
    state.control.throttle = clamp(intent.throttle, 0, 1);
    state.control.brake = clamp(intent.brake, 0, 1);

    renderControlMeters();
    return {
      steering_rad: Number(state.control.steering_rad.toFixed(4)),
      throttle: state.control.throttle,
      brake: state.control.brake,
    };
  }

  function renderControlMeters() {
    const steer = state.control.steering_rad;
    const throttle = state.control.throttle;
    const brake = state.control.brake;

    const steerRatio = clamp(Math.abs(steer) / MAX_STEER_RAD, 0, 1) * 50;
    if (steer > 0.005) {
      dom.steerFillLeft.style.width = `${steerRatio.toFixed(1)}%`;
      dom.steerFillRight.style.width = "0%";
      dom.steerValue.textContent = `+${steer.toFixed(2)} rad 左`;
    } else if (steer < -0.005) {
      dom.steerFillLeft.style.width = "0%";
      dom.steerFillRight.style.width = `${steerRatio.toFixed(1)}%`;
      dom.steerValue.textContent = `${steer.toFixed(2)} rad 右`;
    } else {
      dom.steerFillLeft.style.width = "0%";
      dom.steerFillRight.style.width = "0%";
      dom.steerValue.textContent = "0.00 rad";
    }

    dom.throttleFill.style.width = `${(throttle * 100).toFixed(0)}%`;
    dom.throttleValue.textContent = `${(throttle * 100).toFixed(0)}%`;
    dom.brakeFill.style.width = `${(brake * 100).toFixed(0)}%`;
    dom.brakeValue.textContent = `${(brake * 100).toFixed(0)}%`;

    for (const pad of dom.drivePads) {
      const action = pad.dataset.control;
      const active =
        (action === "left" && (pressedKeys.has("KeyA") || pressedKeys.has("ArrowLeft") || hasActivePointer("left"))) ||
        (action === "right" && (pressedKeys.has("KeyD") || pressedKeys.has("ArrowRight") || hasActivePointer("right"))) ||
        (action === "throttle" && (pressedKeys.has("KeyW") || pressedKeys.has("ArrowUp") || hasActivePointer("throttle"))) ||
        (action === "brake" && (pressedKeys.has("KeyS") || pressedKeys.has("ArrowDown") || hasActivePointer("brake")));
      pad.classList.toggle("is-pressed", active);
    }
  }

  function clearAllInputs() {
    pressedKeys.clear();
    activePointers.clear();
    state.control.steering_rad = 0;
    state.control.throttle = 0;
    state.control.brake = 0;
    renderControlMeters();
  }

  function updateDisplayedViewHUD() {
    if (state.hasFrame && state.displayedView) {
      dom.hudView.textContent = VIEW_LABELS[state.displayedView] || state.displayedView;
    } else {
      dom.hudView.textContent = "—";
    }
  }

  function updateScenarioViewUI() {
    for (const btn of dom.scenarioButtons) {
      const active = btn.dataset.scenario === state.scenario;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
    for (const btn of dom.viewButtons) {
      const active = btn.dataset.view === state.view;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
    dom.hudScenario.textContent = SCENARIO_LABELS[state.scenario] || state.scenario;
    updateDisplayedViewHUD();

    if (state.scenario === "collision") {
      dom.scenarioHint.textContent =
        "碰撞测试就绪：按住 W / ↑（或触屏“油门”）加速前冲，撞击前方目标后触发真实底盘碰撞反馈。";
    } else {
      dom.scenarioHint.textContent =
        "当前为直行道路场景：W/↑ 加速、S/↓ 制动、A/D 转向；切换上方“碰撞测试”可验证障碍碰撞。";
    }
  }

  function updatePauseUI() {
    dom.btnPause.setAttribute("aria-pressed", String(state.userPaused));
    dom.btnPauseLabel.textContent = state.userPaused ? "继续" : "暂停";
    dom.iconPause.hidden = state.userPaused;
    dom.iconPlay.hidden = !state.userPaused;
    if (state.terminal) {
      dom.hudFps.textContent = "已终止";
    } else if (state.userPaused) {
      dom.hudFps.textContent = "已暂停";
    }
  }

  function updateSessionButtons() {
    const hasSession = Boolean(state.sessionId);
    dom.btnReset.disabled = !hasSession;
    dom.btnTrace.disabled = !hasSession;
    dom.btnPause.disabled = !hasSession || state.terminal;
  }

  function computeRealFps() {
    if (state.userPaused || state.terminal || document.hidden) return null;
    const now = performance.now();
    while (state.frameTimestamps.length > 0 && now - state.frameTimestamps[0] > FPS_WINDOW_MS) {
      state.frameTimestamps.shift();
    }
    if (state.frameTimestamps.length < 2) return null;
    const spanMs = state.frameTimestamps[state.frameTimestamps.length - 1] - state.frameTimestamps[0];
    if (spanMs <= 0) return null;
    return ((state.frameTimestamps.length - 1) * 1000) / spanMs;
  }

  function recordFrameDelivery() {
    if (state.terminal) {
      dom.hudFps.textContent = "已终止";
      return;
    }
    if (state.userPaused) {
      dom.hudFps.textContent = "已暂停";
      return;
    }
    state.frameTimestamps.push(performance.now());
    const fps = computeRealFps();
    dom.hudFps.textContent = fps !== null ? `${fps.toFixed(1)} FPS` : "计算中";
  }

  function getCollisionEventKey(ev) {
    const timeKey = typeof ev.time_s === "number" ? ev.time_s.toFixed(4) : String(ev.time_s ?? "");
    const otherKey = ev.other ?? "";
    const actorKey = ev.actor_id ?? "";
    const obsIdx = ev.contact && ev.contact.obstacle_index !== undefined ? ev.contact.obstacle_index : "";
    return `${timeKey}|${otherKey}|${actorKey}|${obsIdx}`;
  }

  function detectCollision(snapshot) {
    const events = Array.isArray(snapshot && snapshot.events) ? snapshot.events : [];
    const collisionEvents = events.filter((ev) => ev && ev.type === "chassis_collision");
    const newEvents = [];
    const occCounts = new Map();
    for (const ev of collisionEvents) {
      const baseKey = getCollisionEventKey(ev);
      const occ = (occCounts.get(baseKey) || 0) + 1;
      occCounts.set(baseKey, occ);
      const key = `${baseKey}#${occ}`;
      if (!state.seenCollisionKeys.has(key)) {
        state.seenCollisionKeys.add(key);
        newEvents.push(ev);
      }
    }
    return {
      collisionEvents,
      newEvents,
      hasNewCollision: newEvents.length > 0,
    };
  }

  function extractSpeedMs(vehicle) {
    if (!vehicle) return null;
    if (typeof vehicle.speed === "number" && Number.isFinite(vehicle.speed)) {
      return vehicle.speed;
    }
    if (Array.isArray(vehicle.velocity) && vehicle.velocity.length >= 2) {
      const nums = vehicle.velocity.slice(0, 3).map(Number);
      if (nums.every((n) => Number.isFinite(n))) {
        return Math.hypot(...nums);
      }
    }
    return null;
  }

  function syncStatusPillFromSnapshot(snapshot) {
    const snapStatus = (snapshot && snapshot.status) || {};
    const terminalReason = snapStatus.terminal || null;
    state.terminal = Boolean(terminalReason || snapStatus.ready === false);

    if (state.terminal) {
      if (terminalReason === "outside_contact_domain") {
        setStatusPill("warn", "已驶出有效路面");
      } else if (terminalReason === "physics_failure") {
        setStatusPill("error", "物理异常终止");
      } else if (terminalReason === "sensor_failure") {
        setStatusPill("error", "传感器异常终止");
      } else if (snapStatus.error) {
        setStatusPill("error", "引擎异常终止");
      } else {
        setStatusPill("warn", "运行已终止");
      }
      dom.hudFps.textContent = "已终止";
    } else if (!state.haltedOnError) {
      setStatusPill("ready", "后端就绪");
    }
    return { snapStatus, terminalReason };
  }

  function updateLidarFromSnapshot(snapshot) {
    const lidar = snapshot && snapshot.observations && snapshot.observations.lidar;
    if (lidar && lidar.url && !state.lidarDismissed) {
      dom.lidarPip.hidden = false;
      if (!state.lidarImgEl) {
        const img = document.createElement("img");
        img.alt = "几何扫描 LiDAR 观测预览";
        dom.lidarSlot.appendChild(img);
        state.lidarImgEl = img;
      }
      if (state.lidarImgEl.dataset.srcUrl !== lidar.url) {
        state.lidarImgEl.dataset.srcUrl = lidar.url;
        state.lidarImgEl.src = lidar.url;
      }
    } else if (!lidar || !lidar.url) {
      dom.lidarPip.hidden = true;
    }
  }

  function recordAuthoritativeRunState(snapshot) {
    if (!snapshot) return false;
    const isNewRun = Boolean(snapshot.run_id && snapshot.run_id !== state.runId);
    if (isNewRun) {
      state.seenCollisionKeys.clear();
      state.collisionCount = 0;
      state.lastCollisionTime = null;
    }
    state.lastSnapshot = snapshot;
    if (snapshot.session_id) state.sessionId = snapshot.session_id;
    if (snapshot.run_id) state.runId = snapshot.run_id;
    if (typeof snapshot.tick === "number") state.tick = snapshot.tick;
    if (typeof snapshot.time_s === "number") state.timeS = snapshot.time_s;
    return isNewRun;
  }

  function formatTerminalBanner(terminalReason, snapStatus, timeVal) {
    if (terminalReason === "outside_contact_domain") {
      return {
        tone: "warn",
        msg: `车辆已驶出有效路面接触域，本次运行已终止（t=${timeVal.toFixed(2)}s）`,
      };
    }
    if (terminalReason === "physics_failure") {
      return {
        tone: "danger",
        msg: snapStatus.error
          ? `物理引擎异常终止（physics_failure）：${snapStatus.error}`
          : `物理引擎异常终止（physics_failure，t=${timeVal.toFixed(2)}s）`,
      };
    }
    if (terminalReason === "sensor_failure") {
      return {
        tone: "danger",
        msg: snapStatus.error
          ? `传感器渲染异常终止（sensor_failure）：${snapStatus.error}`
          : `传感器渲染异常终止（sensor_failure，t=${timeVal.toFixed(2)}s）`,
      };
    }
    if (terminalReason) {
      return {
        tone: "danger",
        msg: snapStatus.error
          ? `运行已终止（${terminalReason}）：${snapStatus.error}`
          : `运行已终止（${terminalReason}，t=${timeVal.toFixed(2)}s）`,
      };
    }
    return {
      tone: snapStatus.error ? "danger" : "warn",
      msg: snapStatus.error ? `仿真引擎已停止：${snapStatus.error}` : `当前运行已停止（t=${timeVal.toFixed(2)}s）`,
    };
  }

  function applySnapshotTelemetry(snapshot, options = {}) {
    if (!snapshot) return;
    if (
      snapshot.run_id &&
      state.runId &&
      snapshot.run_id === state.runId &&
      typeof snapshot.tick === "number" &&
      snapshot.tick < state.tick
    ) {
      return;
    }

    recordAuthoritativeRunState(snapshot);

    dom.hudTick.textContent = `Tick ${state.tick}`;
    const timeVal = typeof snapshot.time_s === "number" ? snapshot.time_s : state.tick * TICK_SECONDS;
    dom.hudTime.textContent = `${timeVal.toFixed(2)} s`;

    const speedMs = extractSpeedMs(snapshot.vehicle);
    if (speedMs !== null) {
      const kmh = speedMs * 3.6;
      dom.speedKmh.textContent = Math.abs(kmh) < 0.05 ? "0.0" : kmh.toFixed(1);
      dom.speedMs.textContent = `${speedMs.toFixed(2)} m/s`;
    } else {
      dom.speedKmh.textContent = "—";
      dom.speedMs.textContent = "— m/s";
    }

    const yaw = snapshot.vehicle && snapshot.vehicle.yaw;
    if (typeof yaw === "number" && Number.isFinite(yaw)) {
      const deg = (yaw * 180) / Math.PI;
      dom.yawReadout.textContent = `航向 ${deg.toFixed(1)}°`;
    } else {
      dom.yawReadout.textContent = "航向 —";
    }

    const collision = detectCollision(snapshot);
    if (collision.hasNewCollision) {
      const latest = collision.newEvents[collision.newEvents.length - 1];
      state.collisionCount += collision.newEvents.length;
      state.lastCollisionTime = typeof latest.time_s === "number" ? latest.time_s : timeVal;
      dom.stage.dataset.collision = "true";
      dom.stage.dataset.collisionFlash = "false";
      void dom.stage.offsetWidth;
      dom.stage.dataset.collisionFlash = "true";
      dom.collisionBadge.dataset.state = "collided";
      const tLabel = state.lastCollisionTime !== null ? ` · t=${state.lastCollisionTime.toFixed(2)}s` : "";
      dom.collisionText.textContent = `底盘碰撞${tLabel}`;
      setFeedback("collision", `实车底盘碰撞反馈已触发${tLabel}，可点击“重置”再次试撞。`);
    } else if (state.collisionCount === 0) {
      dom.stage.dataset.collision = "false";
      dom.stage.dataset.collisionFlash = "false";
      dom.collisionBadge.dataset.state = "clear";
      dom.collisionText.textContent = "底盘未碰撞";
    }

    const { snapStatus, terminalReason } = syncStatusPillFromSnapshot(snapshot);

    if (snapStatus.error) {
      setFeedback("error", `仿真错误: ${snapStatus.error}`);
    }

    if (state.terminal) {
      state.pendingViewSync = false;
      const terminalInfo = formatTerminalBanner(terminalReason, snapStatus, timeVal);
      showBanner(terminalInfo.tone, terminalInfo.msg, "重置场景", () => {
        triggerReset(state.scenario, state.view);
      });
    } else if (state.userPaused) {
      showBanner("warn", "仿真已暂停，按 Space 或点击“继续”恢复推进");
    } else if (!snapStatus.error) {
      hideBanner();
    }

    if (!options.deferLidar) {
      updateLidarFromSnapshot(snapshot);
    }

    updateSessionButtons();
  }

  function preloadImage(url, timeoutMs = 6000) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      let settled = false;
      const done = (fn, val) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        img.onload = null;
        img.onerror = null;
        fn(val);
      };
      const timer = setTimeout(() => done(reject, new Error(`图像加载超时: ${url}`)), timeoutMs);

      img.onload = async () => {
        if (typeof img.decode === "function") {
          await img.decode().catch(() => {});
        }
        done(resolve, img);
      };

      img.onerror = () => done(reject, new Error(`图像加载失败: ${url}`));
      img.src = url;
    });
  }

  async function presentCameraFromSnapshot(snapshot, reqRunEpoch, reqViewEpoch) {
    const cam = snapshot.observations && snapshot.observations.camera;
    if (!cam || !cam.url) {
      return false;
    }
    const url = cam.url;
    const camView = cam.view || snapshot.view || state.view;

    // 丢弃旧视角画面（除非尚无任何画面且运行已终止）
    if (
      (reqViewEpoch !== state.viewEpoch || camView !== state.view) &&
      !(state.terminal && !state.hasFrame)
    ) {
      return false;
    }

    // 同一帧 URL 已在展示时，直接校准显示视角而不重加载或虚增 FPS
    if (state.cameraImgEl && state.cameraImgEl.dataset.srcUrl === url && state.hasFrame) {
      state.displayedView = camView;
      updateDisplayedViewHUD();
      return true;
    }

    let img;
    try {
      img = await preloadImage(url);
    } catch (err) {
      if (reqRunEpoch !== state.runEpoch) return false;
      setFeedback("warn", formatError(err));
      return false;
    }

    // 丢弃过时帧：runEpoch、run_id、视角或 tick 落后时绝不覆盖新状态
    if (reqRunEpoch !== state.runEpoch || state.pendingReset || state.activeReset) return false;
    if (snapshot.run_id && state.runId && snapshot.run_id !== state.runId) return false;
    if (
      (reqViewEpoch !== state.viewEpoch || camView !== state.view) &&
      !(state.terminal && !state.hasFrame)
    ) {
      return false;
    }
    if (
      snapshot.run_id === state.displayedRunId &&
      typeof snapshot.tick === "number" &&
      snapshot.tick < state.displayedTick
    ) {
      return false;
    }

    img.className = "camera-feed";
    img.alt = "StreetCrafter 道路高斯逐帧渲染驾驶画面";
    img.dataset.srcUrl = url;
    dom.cameraSlot.replaceChildren(img);
    state.cameraImgEl = img;
    dom.cameraSlot.hidden = false;
    dom.stagePlaceholder.hidden = true;
    stopWaitElapsed();
    state.hasFrame = true;
    state.warmupRemaining = 0;
    state.displayedRunId = snapshot.run_id || state.runId || "";
    state.displayedTick = typeof snapshot.tick === "number" ? snapshot.tick : state.tick;
    state.displayedView = camView;
    updateDisplayedViewHUD();
    recordFrameDelivery();
    return true;
  }

  function handleSessionLost(err) {
    state.runEpoch += 1;
    state.sessionId = null;
    state.runId = null;
    state.hasFrame = false;
    state.displayedRunId = "";
    state.displayedTick = -1;
    state.displayedView = null;
    state.pendingReset = null;
    state.pendingViewSync = false;
    state.seenCollisionKeys.clear();
    state.collisionCount = 0;
    state.lastCollisionTime = null;
    updateDisplayedViewHUD();
    updateSessionButtons();
    setStatusPill("pending", "会话已失效，重连中");
    setFeedback("warn", `会话失效 (${formatError(err)})，正在重新检查后端状态...`);
    scheduleStatusCheck(600);
  }

  function haltPumpOnError(message, pillText = "推进中断") {
    state.haltedOnError = true;
    setStatusPill("error", pillText);
    showBanner("danger", message, "继续重试", () => {
      state.consecutiveAdvanceErrors = 0;
      state.consecutiveConflicts = 0;
      state.viewSyncAttempts = 0;
      state.haltedOnError = false;
      if (state.displayedView !== state.view && state.sessionId && !state.terminal) {
        state.pendingViewSync = true;
      }
      hideBanner();
      setStatusPill("ready", "后端就绪");
      schedulePump();
    });
  }

  async function finalizeResetSnapshot(snapshot, reqRunEpoch) {
    applySnapshotTelemetry(snapshot, { deferLidar: true });
    if (snapshot.view && snapshot.view !== state.view && !state.terminal) {
      state.pendingViewSync = true;
    }
    const gotImg = await presentCameraFromSnapshot(snapshot, reqRunEpoch, state.viewEpoch);
    if (!gotImg && reqRunEpoch === state.runEpoch && !state.pendingReset) {
      state.warmupRemaining = WARMUP_MAX_STEPS;
    }
    if (reqRunEpoch === state.runEpoch && !state.pendingReset) {
      updateLidarFromSnapshot(snapshot);
    }
    if (reqRunEpoch === state.runEpoch && !state.pendingReset && !state.userPaused && !state.terminal) {
      hideBanner();
    }
  }

  async function resyncAfterAdvanceFailure(err, reqRunEpoch, reqRunId, expectedTick) {
    if (!state.sessionId || reqRunEpoch !== state.runEpoch || state.pendingReset || state.activeReset) return;
    const isConflict = err.status === 409;

    let latest = null;
    try {
      latest = await fetchJson(
        `/api/sessions/${encodeURIComponent(state.sessionId)}`,
        { method: "GET" },
        15000
      );
    } catch (syncErr) {
      if (reqRunEpoch !== state.runEpoch || state.pendingReset || state.activeReset) return;
      if (syncErr.status === 404) {
        handleSessionLost(syncErr);
        return;
      }
      state.consecutiveAdvanceErrors += 1;
      const errText = formatError(syncErr);
      setFeedback("error", `同步会话失败 (${state.consecutiveAdvanceErrors}/${MAX_CONSECUTIVE_ADVANCE_ERRORS}): ${errText}`);
      if (state.consecutiveAdvanceErrors >= MAX_CONSECUTIVE_ADVANCE_ERRORS) {
        haltPumpOnError(`连续推进失败：${errText}`);
      } else {
        await sleepInterruptible(400);
      }
      return;
    }

    if (reqRunEpoch !== state.runEpoch || state.pendingReset || state.activeReset || !latest) return;

    const progressed =
      latest.tick !== expectedTick ||
      (latest.run_id && latest.run_id !== reqRunId) ||
      Boolean(latest.status && latest.status.terminal);

    // 先以服务端权威快照更新状态，再决定是否还需推进；绝不重放旧踏板控制
    applySnapshotTelemetry(latest, { deferLidar: true });

    let viewSynced = false;
    if (!state.terminal) {
      const cam = latest.observations && latest.observations.camera;
      const camView = (cam && cam.view) || latest.view;
      const viewMatchesDesired = !camView || camView === state.view;
      if (cam && cam.url && (viewMatchesDesired || !state.hasFrame)) {
        const shown = await presentCameraFromSnapshot(latest, reqRunEpoch, state.viewEpoch);
        if (reqRunEpoch !== state.runEpoch || state.pendingReset || state.activeReset) return;
        if (shown && state.displayedView === state.view && latest.view === state.view) {
          state.pendingViewSync = false;
          state.viewSyncAttempts = 0;
          viewSynced = true;
        }
      }
      if (!viewSynced && (state.pendingViewSync || state.displayedView !== state.view || latest.view !== state.view)) {
        if (state.userPaused) {
          state.viewSyncAttempts += 1;
          if (state.viewSyncAttempts >= MAX_VIEW_SYNC_ATTEMPTS) {
            state.pendingViewSync = false;
            setFeedback("warn", `暂停切换视角未收到目标画面（${VIEW_LABELS[state.view] || state.view}），可点击视角按钮重试或继续推进。`);
          } else {
            state.pendingViewSync = true;
          }
        } else {
          state.pendingViewSync = true;
        }
      }
    }

    if (reqRunEpoch === state.runEpoch && !state.pendingReset && !state.activeReset) {
      updateLidarFromSnapshot(latest);
    }

    if (isConflict) {
      if (progressed) {
        state.consecutiveAdvanceErrors = 0;
        state.consecutiveConflicts = 0;
        state.haltedOnError = false;
        return;
      }
      state.consecutiveConflicts += 1;
      if (state.consecutiveConflicts >= MAX_CONSECUTIVE_ADVANCE_ERRORS) {
        haltPumpOnError(`状态同步冲突（当前 Tick ${state.tick}）`, "状态冲突中断");
      } else {
        await sleepInterruptible(200);
      }
      return;
    }

    if (progressed && (viewSynced || state.terminal || !state.pendingViewSync)) {
      state.consecutiveAdvanceErrors = 0;
      state.consecutiveConflicts = 0;
      state.haltedOnError = false;
      return;
    }

    state.consecutiveAdvanceErrors += 1;
    const errText = formatError(err);
    setFeedback("error", `推进失败 (${state.consecutiveAdvanceErrors}/${MAX_CONSECUTIVE_ADVANCE_ERRORS}): ${errText}`);
    if (state.consecutiveAdvanceErrors >= MAX_CONSECUTIVE_ADVANCE_ERRORS) {
      haltPumpOnError(`连续推进失败：${errText}`);
    } else {
      await sleepInterruptible(progressed ? 120 : 400);
    }
  }

  async function performAdvance({ forceOneStep, neutral }) {
    if (!state.sessionId) return;
    const reqRunEpoch = state.runEpoch;
    const reqViewEpoch = state.viewEpoch;
    const reqRunId = state.runId;
    const reqView = state.view;
    const expectedTick = state.tick;

    const control = neutral
      ? { steering_rad: 0, throttle: 0, brake: 0 }
      : stepControlState();

    // 暂停/同步视角时根据当前 tick 奇偶选择 1 或 2 步，确保跨过 100 ms 相机采样与投递边界
    const needViewFrame = state.pendingViewSync && state.displayedView !== reqView;
    const adaptiveSteps = forceOneStep
      ? (needViewFrame && expectedTick % 2 === 1 ? 2 : 1)
      : clamp(Math.round(state.emaRttMs / 55), 1, 4);

    const payload = {
      steps: adaptiveSteps,
      control,
      view: reqView,
      run_id: reqRunId,
      expected_tick: expectedTick,
    };
    if (adaptiveSteps > 1) {
      payload.observations = "latest";
    }

    const t0 = performance.now();
    let snapshot = null;
    try {
      snapshot = await fetchJson(
        `/api/sessions/${encodeURIComponent(state.sessionId)}/advance`,
        {
          method: "POST",
          body: JSON.stringify(payload),
        },
        15000
      );
    } catch (err) {
      if (reqRunEpoch !== state.runEpoch || state.pendingReset || state.activeReset) return;

      if (err.status === 404) {
        handleSessionLost(err);
        return;
      }

      await resyncAfterAdvanceFailure(err, reqRunEpoch, reqRunId, expectedTick);
      return;
    }

    const rtt = performance.now() - t0;
    state.emaRttMs = state.emaRttMs * 0.7 + rtt * 0.3;
    state.consecutiveAdvanceErrors = 0;
    state.consecutiveConflicts = 0;
    state.haltedOnError = false;

    // 丢弃跨会话/跨轮次过时响应；同一运行内即使刚切换视角也须收取权威 tick
    if (reqRunEpoch !== state.runEpoch || state.pendingReset || state.activeReset) return;
    if (!snapshot || (snapshot.session_id && snapshot.session_id !== state.sessionId)) return;
    if (snapshot.run_id && state.runId && snapshot.run_id !== state.runId) return;

    applySnapshotTelemetry(snapshot, { deferLidar: true });
    if (state.pendingReset || state.activeReset) return;

    const cam = snapshot.observations && snapshot.observations.camera;
    const camView = (cam && cam.view) || snapshot.view;
    const viewMatchesDesired = reqViewEpoch === state.viewEpoch && (!camView || camView === state.view);

    if (viewMatchesDesired || (state.terminal && !state.hasFrame)) {
      const shown = await presentCameraFromSnapshot(snapshot, reqRunEpoch, reqViewEpoch);
      if (reqRunEpoch !== state.runEpoch || state.pendingReset || state.activeReset) return;
      if (shown && state.displayedView === state.view && snapshot.view === state.view) {
        state.pendingViewSync = false;
        state.viewSyncAttempts = 0;
      } else if (!state.terminal && (state.pendingViewSync || state.displayedView !== state.view || snapshot.view !== state.view)) {
        if (state.userPaused) {
          state.viewSyncAttempts += 1;
          if (state.viewSyncAttempts >= MAX_VIEW_SYNC_ATTEMPTS) {
            state.pendingViewSync = false;
            setFeedback("warn", `暂停切换视角未收到目标画面（${VIEW_LABELS[state.view] || state.view}），可点击视角按钮重试或继续推进。`);
          } else {
            state.pendingViewSync = true;
          }
        } else {
          state.pendingViewSync = true;
        }
      }
    } else if (!state.terminal) {
      // 旧视角渲染帧不覆盖当前目标视角，交由下一轮推进对齐目标视角真实画面
      state.pendingViewSync = true;
    }

    if (reqRunEpoch === state.runEpoch && !state.pendingReset && !state.activeReset) {
      updateLidarFromSnapshot(snapshot);
    }
  }

  async function performReset(req) {
    if (!state.sessionId) return;
    req.baseRunId = state.runId;

    state.hasFrame = false;
    state.displayedRunId = "";
    state.displayedTick = -1;
    state.displayedView = null;
    state.warmupRemaining = 0;
    state.terminal = false;
    state.haltedOnError = false;
    state.consecutiveAdvanceErrors = 0;
    state.consecutiveConflicts = 0;
    state.viewSyncAttempts = 0;
    state.seenCollisionKeys.clear();
    state.collisionCount = 0;
    state.lastCollisionTime = null;
    state.frameTimestamps = [];
    clearAllInputs();
    updateDisplayedViewHUD();
    updateSessionButtons();

    dom.stage.dataset.collision = "false";
    dom.stage.dataset.collisionFlash = "false";
    dom.collisionBadge.dataset.state = "clear";
    dom.collisionText.textContent = "底盘未碰撞";
    dom.hudFps.textContent = state.userPaused ? "已暂停" : "计算中";
    setFeedback("neutral", "");
    showBanner("info", `正在重置为“${SCENARIO_LABELS[req.scenario] || req.scenario}”...`);

    let snapshot = null;
    try {
      snapshot = await fetchJson(
        `/api/sessions/${encodeURIComponent(state.sessionId)}/reset`,
        {
          method: "POST",
          body: JSON.stringify({
            scenario: req.scenario,
            view: req.view,
            run_id: req.baseRunId,
          }),
        },
        30000
      );
    } catch (err) {
      if (!state.sessionId) return;
      if (err.status === 404) {
        handleSessionLost(err);
        return;
      }

      // 409 或失去 ACK：先做权威 GET，更新 run_id/tick 后按最新意图决定是否还需重置
      let latest = null;
      try {
        latest = await fetchJson(
          `/api/sessions/${encodeURIComponent(state.sessionId)}`,
          { method: "GET" },
          15000
        );
      } catch (syncErr) {
        if (!state.sessionId) return;
        if (syncErr.status === 404) {
          handleSessionLost(syncErr);
          return;
        }
        if (state.pendingReset || req.runEpoch !== state.runEpoch) {
          return;
        }
        const nextAttempt = (req.attempt || 0) + 1;
        if (nextAttempt < MAX_RESET_ATTEMPTS) {
          await sleepInterruptible(300);
          if (!state.sessionId || state.pendingReset || req.runEpoch !== state.runEpoch) return;
          state.pendingReset = {
            scenario: state.scenario,
            view: state.view,
            runEpoch: state.runEpoch,
            attempt: nextAttempt,
          };
          return;
        }
        const errText = formatError(syncErr);
        setFeedback("error", `重置失败: ${errText}`);
        showBanner("danger", `重置失败: ${errText}`, "重试重置", () => {
          triggerReset(state.scenario, state.view);
        });
        return;
      }

      if (!state.sessionId || !latest) return;
      recordAuthoritativeRunState(latest);

      // 若在途期间已有新目标排队，交由下一轮 pump 使用最新 run_id 执行，不渲染旧画面
      if (state.pendingReset || req.runEpoch !== state.runEpoch) {
        return;
      }

      const latestTerminal = Boolean(latest.status && (latest.status.terminal || latest.status.ready === false));
      const resetAlreadySucceeded =
        Boolean(latest.run_id && latest.run_id !== req.baseRunId) &&
        latest.tick === 0 &&
        latest.scenario === state.scenario &&
        !latestTerminal;

      if (resetAlreadySucceeded) {
        await finalizeResetSnapshot(latest, req.runEpoch);
        return;
      }

      const nextAttempt = (req.attempt || 0) + 1;
      if (nextAttempt < MAX_RESET_ATTEMPTS) {
        await sleepInterruptible(200);
        if (!state.sessionId || state.pendingReset || req.runEpoch !== state.runEpoch) return;
        state.pendingReset = {
          scenario: state.scenario,
          view: state.view,
          runEpoch: state.runEpoch,
          attempt: nextAttempt,
        };
        return;
      }

      const errText = formatError(err);
      setFeedback("error", `重置失败: ${errText}`);
      showBanner("danger", `重置失败: ${errText}`, "重试重置", () => {
        triggerReset(state.scenario, state.view);
      });
      return;
    }

    if (!state.sessionId || !snapshot) return;

    // 无论随后是否被更新的重置覆盖，都先记录本次成功 ACK 的权威 run_id/tick
    recordAuthoritativeRunState(snapshot);

    // 若用户已在途点击了 B 或发起了更新重置，丢弃陈旧画面与旧场景，立即执行最新目标
    if (state.pendingReset || req.runEpoch !== state.runEpoch) {
      return;
    }

    if (snapshot.scenario && snapshot.scenario !== state.scenario) {
      state.pendingReset = {
        scenario: state.scenario,
        view: state.view,
        runEpoch: state.runEpoch,
        attempt: 0,
      };
      return;
    }

    await finalizeResetSnapshot(snapshot, req.runEpoch);
  }

  async function pumpLoop() {
    if (state.pumpRunning) return;
    state.pumpRunning = true;
    try {
      while (true) {
        if (state.pendingReset) {
          const req = state.pendingReset;
          state.pendingReset = null;
          state.activeReset = req;
          try {
            await performReset(req);
          } finally {
            if (state.activeReset === req) {
              state.activeReset = null;
            }
          }
          continue;
        }
        if (!state.sessionId) break;

        if (state.pendingViewSync) {
          if (state.terminal) {
            state.pendingViewSync = false;
            continue;
          }
          if (state.haltedOnError) {
            break;
          }
          await performAdvance({ forceOneStep: true, neutral: state.userPaused });
          continue;
        }

        if (state.warmupRemaining > 0 && !state.hasFrame && !state.terminal && !state.haltedOnError) {
          state.warmupRemaining -= 1;
          await performAdvance({ forceOneStep: true, neutral: true });
          if (!state.hasFrame && state.warmupRemaining === 0 && !state.haltedOnError && !state.pendingReset) {
            stopWaitElapsed();
            dom.placeholderTitle.textContent = "等待首帧相机画面";
            dom.placeholderDetail.textContent =
              "会话已建立但暂未收到 camera.url，系统将继续在后台推进，或可尝试重置场景。";
            dom.btnRetryInit.hidden = false;
            dom.btnRetryInit.textContent = "重置会话";
            dom.btnRetryInit.onclick = () => triggerReset(state.scenario, state.view);
          }
          continue;
        }

        if (state.userPaused || document.hidden || state.terminal || state.haltedOnError) {
          break;
        }

        const stepStart = performance.now();
        await performAdvance({ forceOneStep: false, neutral: false });
        if (state.pendingReset || state.pendingViewSync) continue;

        const targetMs = clamp(Math.round(state.emaRttMs / 55), 1, 4) * (TICK_SECONDS * 1000);
        const elapsed = performance.now() - stepStart;
        if (elapsed < targetMs) {
          await sleepInterruptible(targetMs - elapsed);
        }
      }
    } finally {
      state.pumpRunning = false;
      const needMore =
        Boolean(state.pendingReset) ||
        (Boolean(state.sessionId) && state.pendingViewSync && !state.terminal && !state.haltedOnError) ||
        (Boolean(state.sessionId) &&
          state.warmupRemaining > 0 &&
          !state.hasFrame &&
          !state.terminal &&
          !state.haltedOnError) ||
        (Boolean(state.sessionId) &&
          !state.userPaused &&
          !document.hidden &&
          !state.terminal &&
          !state.haltedOnError);
      if (needMore) {
        schedulePump();
      }
    }
  }

  function schedulePump() {
    if (!state.pumpRunning) {
      void pumpLoop();
    } else {
      wakePumpSleep();
    }
  }

  function triggerReset(nextScenario, nextView) {
    const targetScenario = nextScenario || state.scenario;
    const targetView = nextView || state.view;
    state.scenario = targetScenario;
    state.view = targetView;
    state.viewSyncAttempts = 0;
    updateScenarioViewUI();

    if (!state.sessionId) {
      state.runEpoch += 1;
      state.viewEpoch += 1;
      if (!state.creatingSession) {
        scheduleStatusCheck(0);
      }
      return;
    }

    // 在途连按 R 或重复点击同目标 reset 时合并到当前在途重置，确保合理终止
    if (
      state.activeReset &&
      !state.pendingReset &&
      state.activeReset.scenario === targetScenario &&
      state.activeReset.view === targetView
    ) {
      return;
    }

    // 若排队目标被切回与在途 reset 相同的目标，取消多余排队并接管当前在途 reset
    if (
      state.activeReset &&
      state.pendingReset &&
      state.activeReset.scenario === targetScenario &&
      state.activeReset.view === targetView
    ) {
      state.pendingReset = null;
      state.viewEpoch += 1;
      state.pendingViewSync = false;
      state.activeReset.runEpoch = state.runEpoch;
      return;
    }

    state.runEpoch += 1;
    state.viewEpoch += 1;
    state.pendingViewSync = false;
    state.pendingReset = {
      scenario: targetScenario,
      view: targetView,
      runEpoch: state.runEpoch,
      attempt: 0,
    };
    schedulePump();
  }

  function triggerViewSwitch(nextView) {
    if (
      nextView === state.view &&
      (state.displayedView === nextView || state.pendingViewSync || state.pendingReset || state.activeReset || !state.hasFrame)
    ) {
      return;
    }
    if (state.terminal) {
      setFeedback("warn", "当前运行已终止，请点击“重置”后再切换视角。");
      return;
    }
    state.viewEpoch += 1;
    state.view = nextView;
    state.viewSyncAttempts = 0;
    state.consecutiveAdvanceErrors = 0;
    state.consecutiveConflicts = 0;
    state.haltedOnError = false;
    updateScenarioViewUI();

    if (!state.sessionId) return;
    if (state.pendingReset) {
      state.pendingReset.view = nextView;
    } else {
      state.pendingViewSync = true;
    }
    schedulePump();
  }

  async function createSingleSession() {
    if (state.sessionId || state.creatingSession) return;
    state.creatingSession = true;
    const reqRunEpoch = ++state.runEpoch;
    const reqViewEpoch = ++state.viewEpoch;
    startWaitElapsed("正在创建实车驾驶会话", `初始化${SCENARIO_LABELS[state.scenario]}场景与 StreetCrafter 逐帧相机渲染`);
    dom.btnRetryInit.hidden = true;
    setStatusPill("pending", "创建会话中");

    let snapshot = null;
    try {
      snapshot = await fetchJson(
        "/api/sessions",
        {
          method: "POST",
          body: JSON.stringify({
            scenario: state.scenario,
            view: state.view,
          }),
        },
        35000
      );
    } catch (err) {
      state.creatingSession = false;
      stopWaitElapsed();
      const errText = formatError(err);
      setStatusPill("error", "会话创建失败");
      dom.stagePlaceholder.hidden = false;
      dom.placeholderTitle.textContent = "创建驾驶会话失败";
      dom.placeholderDetail.textContent = errText;
      dom.btnRetryInit.hidden = false;
      dom.btnRetryInit.textContent = "重试连接";
      dom.btnRetryInit.onclick = () => checkBackendStatus();
      setFeedback("error", `POST /api/sessions 失败: ${errText}`);
      // 若后端尚未就绪（503/网络恢复），温和回退至状态检查而非死状态
      scheduleStatusCheck(3000);
      return;
    }

    state.creatingSession = false;
    if (!snapshot || !snapshot.session_id) {
      stopWaitElapsed();
      setStatusPill("error", "会话响应无效");
      dom.placeholderTitle.textContent = "后端返回无效会话数据";
      dom.placeholderDetail.textContent = "POST /api/sessions 未返回 session_id。";
      dom.btnRetryInit.hidden = false;
      dom.btnRetryInit.onclick = () => checkBackendStatus();
      return;
    }

    state.sessionId = snapshot.session_id;
    state.runId = snapshot.run_id || "";
    setFeedback("neutral", "");
    applySnapshotTelemetry(snapshot, { deferLidar: true });

    // 若用户在创建会话期间切换了场景或视角，立即排队重置对齐
    if (
      (snapshot.scenario && snapshot.scenario !== state.scenario) ||
      (snapshot.view && snapshot.view !== state.view)
    ) {
      triggerReset(state.scenario, state.view);
      return;
    }

    const gotImg = await presentCameraFromSnapshot(snapshot, reqRunEpoch, reqViewEpoch);
    if (!gotImg && reqRunEpoch === state.runEpoch) {
      state.warmupRemaining = WARMUP_MAX_STEPS;
    }
    if (reqRunEpoch === state.runEpoch) {
      updateLidarFromSnapshot(snapshot);
    }
    schedulePump();
  }

  function scheduleStatusCheck(delayMs) {
    if (state.statusTimer) {
      clearTimeout(state.statusTimer);
      state.statusTimer = null;
    }
    state.statusTimer = setTimeout(() => {
      state.statusTimer = null;
      void checkBackendStatus();
    }, delayMs);
  }

  async function checkBackendStatus() {
    if (state.sessionId || state.creatingSession) return;
    if (!state.waitStartedAt) {
      startWaitElapsed("正在检测后端服务", "请求 /api/status 检查场景与渲染引擎状态");
    }
    dom.btnRetryInit.hidden = true;

    let status = null;
    try {
      status = await fetchJson("/api/status", { method: "GET" }, 15000);
    } catch (err) {
      stopWaitElapsed();
      const errText = formatError(err);
      setStatusPill("error", "后端未连通");
      dom.stagePlaceholder.hidden = false;
      dom.placeholderTitle.textContent = "无法连接仿真后端";
      dom.placeholderDetail.textContent = `/api/status 请求失败：${errText}。系统将自动重检，也可手动重试。`;
      dom.subsystemGrid.hidden = true;
      dom.btnRetryInit.hidden = false;
      dom.btnRetryInit.textContent = "立即重检";
      dom.btnRetryInit.onclick = () => checkBackendStatus();
      setFeedback("error", `后端状态检查失败: ${errText}`);
      scheduleStatusCheck(2500);
      return;
    }

    renderSubsystems(status);

    if (!status || !status.ready) {
      stopWaitElapsed();
      setStatusPill("pending", "等待后端场景就绪");
      dom.stagePlaceholder.hidden = false;
      dom.placeholderTitle.textContent = "后端暂无可用场景或正在初始化";
      dom.placeholderDetail.textContent =
        (status && status.error) ||
        "道路、物理引擎或 StreetCrafter 相机尚未全部就绪，系统正自动等待后端准备完成。";
      dom.btnRetryInit.hidden = false;
      dom.btnRetryInit.textContent = "立即重检";
      dom.btnRetryInit.onclick = () => checkBackendStatus();
      if (status && status.error) {
        setFeedback("warn", `后端状态提示: ${status.error}`);
      }
      scheduleStatusCheck(2000);
      return;
    }

    await createSingleSession();
  }

  async function exportTraceJson() {
    if (!state.sessionId) return;
    const prevText = dom.btnTrace.querySelector("span").textContent;
    dom.btnTrace.disabled = true;
    dom.btnTrace.querySelector("span").textContent = "导出中...";
    try {
      const data = await fetchJson(
        `/api/sessions/${encodeURIComponent(state.sessionId)}/trace`,
        { method: "GET" },
        20000
      );
      const jsonStr = JSON.stringify(data, null, 2);
      const blob = new Blob([jsonStr], { type: "application/json;charset=utf-8" });
      const blobUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = blobUrl;
      link.download = `roadworld-trace-${state.sessionId}-tick${state.tick}.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
      setFeedback("neutral", `已导出真实轨迹 JSON（Tick ${state.tick}）。`);
    } catch (err) {
      setFeedback("error", `导出轨迹失败: ${formatError(err)}`);
    } finally {
      dom.btnTrace.querySelector("span").textContent = prevText;
      updateSessionButtons();
    }
  }

  function togglePause() {
    if (!state.sessionId || state.terminal) return;
    state.userPaused = !state.userPaused;
    updatePauseUI();
    if (state.userPaused) {
      showBanner("warn", "仿真已暂停，按 Space 或点击“继续”恢复推进");
    } else {
      state.frameTimestamps = [];
      if (state.displayedView !== state.view && !state.pendingReset && !state.activeReset) {
        state.viewSyncAttempts = 0;
        state.pendingViewSync = true;
      }
      hideBanner();
      schedulePump();
    }
  }

  function setTouchControlsVisible(visible) {
    state.touchVisible = visible;
    dom.touchControls.hidden = !visible;
    dom.btnTouchToggle.setAttribute("aria-pressed", String(visible));
  }

  function bindEvents() {
    for (const btn of dom.scenarioButtons) {
      btn.addEventListener("click", () => {
        btn.blur();
        const nextScenario = btn.dataset.scenario;
        if (nextScenario && nextScenario !== state.scenario) {
          triggerReset(nextScenario, state.view);
        }
      });
    }

    for (const btn of dom.viewButtons) {
      btn.addEventListener("click", () => {
        btn.blur();
        const nextView = btn.dataset.view;
        if (nextView) {
          triggerViewSwitch(nextView);
        }
      });
    }

    dom.btnPause.addEventListener("click", () => {
      dom.btnPause.blur();
      togglePause();
    });

    dom.btnReset.addEventListener("click", () => {
      dom.btnReset.blur();
      triggerReset(state.scenario, state.view);
    });

    dom.btnTrace.addEventListener("click", () => {
      dom.btnTrace.blur();
      void exportTraceJson();
    });

    dom.btnTouchToggle.addEventListener("click", () => {
      dom.btnTouchToggle.blur();
      setTouchControlsVisible(!state.touchVisible);
    });

    dom.btnLidarClose.addEventListener("click", () => {
      state.lidarDismissed = true;
      dom.lidarPip.hidden = true;
    });

    // 键盘驾驶控制
    const DRIVE_CODES = new Set([
      "KeyW",
      "KeyA",
      "KeyS",
      "KeyD",
      "ArrowUp",
      "ArrowDown",
      "ArrowLeft",
      "ArrowRight",
    ]);

    window.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const tag = document.activeElement && document.activeElement.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

      if (DRIVE_CODES.has(e.code)) {
        e.preventDefault();
        if (!pressedKeys.has(e.code)) {
          pressedKeys.add(e.code);
          renderControlMeters();
          if (state.userPaused && !state.terminal) {
            showBanner("warn", "当前处于暂停状态，按 Space 或点击“继续”即可驾驶");
          }
        }
        return;
      }

      if (e.code === "Space") {
        e.preventDefault();
        if (!e.repeat) togglePause();
        return;
      }

      if (e.code === "KeyR" && !e.repeat) {
        e.preventDefault();
        triggerReset(state.scenario, state.view);
        return;
      }

      if (e.code === "KeyV" && !e.repeat) {
        e.preventDefault();
        triggerViewSwitch(state.view === "chase" ? "cockpit" : "chase");
      }
    });

    window.addEventListener("keyup", (e) => {
      if (DRIVE_CODES.has(e.code)) {
        pressedKeys.delete(e.code);
        renderControlMeters();
      }
    });

    // 触屏 / 鼠标长按与多指组合
    for (const pad of dom.drivePads) {
      const action = pad.dataset.control;
      pad.addEventListener("contextmenu", (e) => e.preventDefault());

      pad.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        if (typeof pad.setPointerCapture === "function") {
          try {
            pad.setPointerCapture(e.pointerId);
          } catch {
            // 忽略不支持指针捕获的合成事件
          }
        }
        activePointers.set(e.pointerId, action);
        renderControlMeters();
        if (state.userPaused && !state.terminal) {
          showBanner("warn", "当前处于暂停状态，点击“继续”即可驾驶");
        }
      });

      const releasePointer = (e) => {
        if (activePointers.delete(e.pointerId)) {
          renderControlMeters();
        }
      };

      pad.addEventListener("pointerup", releasePointer);
      pad.addEventListener("pointercancel", releasePointer);
      pad.addEventListener("lostpointercapture", releasePointer);
    }

    // 失焦与页面隐藏清空按键，同时挂起推进
    window.addEventListener("blur", clearAllInputs);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        clearAllInputs();
      } else {
        state.frameTimestamps = [];
        schedulePump();
      }
    });
  }

  function init() {
    const isCoarsePointer =
      typeof window.matchMedia === "function" &&
      (window.matchMedia("(pointer: coarse)").matches || window.matchMedia("(max-width: 720px)").matches);
    setTouchControlsVisible(isCoarsePointer);

    updateScenarioViewUI();
    updatePauseUI();
    updateSessionButtons();
    renderControlMeters();
    bindEvents();
    void checkBackendStatus();
  }

  init();
})();
