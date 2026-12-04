(() => {
  "use strict";

  const TICK_SECONDS = 0.05;
  const MAX_STEER_RAD = 0.5;
  const WARMUP_MAX_STEPS = 4;
  const FPS_WINDOW_MS = 1500;
  const MAX_CONSECUTIVE_ADVANCE_ERRORS = 3;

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
    epoch: 0,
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
    displayedView: "chase",
    lastSnapshot: null,
    collisionCount: 0,
    lastCollisionTime: null,
    lidarDismissed: false,
    emaRttMs: 50,
    consecutiveAdvanceErrors: 0,
    frameTimestamps: [],
    pumpRunning: false,
    pendingReset: null,
    pendingViewSync: false,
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
    setItem(dom.subCamera, "相机", status.camera);
    setItem(dom.subLidar, "雷达", status.lidar);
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
    dom.hudView.textContent = VIEW_LABELS[state.view] || state.view;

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
    if (state.userPaused) {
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
    state.frameTimestamps.push(performance.now());
    const fps = computeRealFps();
    dom.hudFps.textContent = fps !== null ? `${fps.toFixed(1)} FPS` : "计算中";
  }

  function detectCollision(snapshot) {
    const vehicle = snapshot && snapshot.vehicle ? snapshot.vehicle : {};
    const contacts = vehicle.chassis_contacts;
    let inContact = false;
    if (typeof contacts === "number") {
      inContact = contacts > 0;
    } else if (typeof contacts === "boolean") {
      inContact = contacts;
    } else if (Array.isArray(contacts)) {
      inContact = contacts.length > 0;
    } else if (contacts && typeof contacts === "object") {
      inContact = Boolean(contacts.count > 0 || contacts.active);
    }

    const events = Array.isArray(snapshot && snapshot.events) ? snapshot.events : [];
    const collisionEvents = events.filter((ev) => ev && ev.type === "chassis_collision");
    return {
      inContact,
      collisionEvents,
      hasCollision: inContact || collisionEvents.length > 0,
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

  function applySnapshotTelemetry(snapshot) {
    state.lastSnapshot = snapshot;
    if (snapshot.session_id) state.sessionId = snapshot.session_id;
    if (snapshot.run_id) state.runId = snapshot.run_id;
    if (typeof snapshot.tick === "number") state.tick = snapshot.tick;
    if (typeof snapshot.time_s === "number") state.timeS = snapshot.time_s;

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
    if (collision.hasCollision) {
      const wasCollided = state.collisionCount > 0;
      if (collision.collisionEvents.length > 0) {
        const latest = collision.collisionEvents[collision.collisionEvents.length - 1];
        state.lastCollisionTime = typeof latest.time_s === "number" ? latest.time_s : timeVal;
        state.collisionCount = Math.max(state.collisionCount + (collision.inContact ? 0 : 1), collision.collisionEvents.length);
      } else {
        state.collisionCount += 1;
        state.lastCollisionTime = timeVal;
      }
      dom.stage.dataset.collision = "true";
      if (!wasCollided || collision.inContact) {
        dom.stage.dataset.collisionFlash = "false";
        void dom.stage.offsetWidth;
        dom.stage.dataset.collisionFlash = "true";
      }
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

    const snapStatus = snapshot.status || {};
    state.terminal = Boolean(snapStatus.terminal);

    if (snapStatus.error) {
      setFeedback("error", `仿真错误: ${snapStatus.error}`);
    }

    if (state.terminal) {
      const msg =
        state.collisionCount > 0
          ? `已触发碰撞并终止本次运行（t=${timeVal.toFixed(2)}s）`
          : "当前运行已结束";
      showBanner(state.collisionCount > 0 ? "danger" : "warn", msg, "重置场景", () => {
        triggerReset(state.scenario, state.view);
      });
    } else if (state.userPaused) {
      showBanner("warn", "仿真已暂停，按 Space 或点击“继续”恢复推进");
    } else if (!snapStatus.error) {
      hideBanner();
    }

    const lidar = snapshot.observations && snapshot.observations.lidar;
    if (lidar && lidar.url && !state.lidarDismissed) {
      dom.lidarPip.hidden = false;
      if (!state.lidarImgEl) {
        const img = document.createElement("img");
        img.alt = "实车 LiDAR 点云渲染";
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

    updateSessionButtons();
  }

  function preloadImage(url, timeoutMs = 6000) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      let settled = false;
      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        reject(new Error(`图像加载超时: ${url}`));
      }, timeoutMs);

      img.onload = async () => {
        if (settled) return;
        try {
          if (typeof img.decode === "function") {
            await img.decode().catch(() => {});
          }
        } finally {
          if (!settled) {
            settled = true;
            clearTimeout(timer);
            resolve(url);
          }
        }
      };

      img.onerror = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(new Error(`图像加载失败: ${url}`));
      };

      img.src = url;
    });
  }

  async function presentCameraFromSnapshot(snapshot, reqEpoch) {
    const cam = snapshot.observations && snapshot.observations.camera;
    if (!cam || !cam.url) {
      return false;
    }
    const url = cam.url;
    try {
      await preloadImage(url);
    } catch (err) {
      if (reqEpoch !== state.epoch) return false;
      setFeedback("warn", formatError(err));
      return false;
    }

    // 丢弃过时帧：epoch、run_id 或 tick 落后时绝不覆盖新状态
    if (reqEpoch !== state.epoch) return false;
    if (snapshot.run_id && state.runId && snapshot.run_id !== state.runId) return false;
    if (
      snapshot.run_id === state.displayedRunId &&
      typeof snapshot.tick === "number" &&
      snapshot.tick < state.displayedTick
    ) {
      return false;
    }

    if (!state.cameraImgEl) {
      const img = document.createElement("img");
      img.className = "camera-feed";
      img.alt = "实车道路高斯渲染驾驶画面";
      dom.cameraSlot.appendChild(img);
      state.cameraImgEl = img;
    }
    state.cameraImgEl.src = url;
    dom.cameraSlot.hidden = false;
    dom.stagePlaceholder.hidden = true;
    stopWaitElapsed();
    state.hasFrame = true;
    state.warmupRemaining = 0;
    state.displayedRunId = snapshot.run_id || state.runId || "";
    state.displayedTick = typeof snapshot.tick === "number" ? snapshot.tick : state.tick;
    state.displayedView = snapshot.view || state.view;
    recordFrameDelivery();
    return true;
  }

  async function performAdvance({ forceOneStep, neutral }) {
    if (!state.sessionId) return;
    const reqEpoch = state.epoch;
    const reqRunId = state.runId;
    const reqView = state.view;
    const expectedTick = state.tick;

    const control = neutral
      ? { steering_rad: 0, throttle: 0, brake: 0 }
      : stepControlState();

    const adaptiveSteps = forceOneStep
      ? 1
      : clamp(Math.round(state.emaRttMs / 55), 1, 4);

    const t0 = performance.now();
    let snapshot = null;
    try {
      snapshot = await fetchJson(
        `/api/sessions/${encodeURIComponent(state.sessionId)}/advance`,
        {
          method: "POST",
          body: JSON.stringify({
            steps: adaptiveSteps,
            control,
            view: reqView,
            run_id: reqRunId,
            expected_tick: expectedTick,
          }),
        },
        15000
      );
    } catch (err) {
      if (reqEpoch !== state.epoch) return;

      if (err.status === 404) {
        // 后端会话失效时清理状态并重建唯一会话
        state.sessionId = null;
        state.runId = null;
        state.hasFrame = false;
        updateSessionButtons();
        setStatusPill("pending", "会话已失效，重连中");
        setFeedback("warn", `会话失效 (${formatError(err)})，正在重新检查后端状态...`);
        scheduleStatusCheck(600);
        return;
      }

      state.consecutiveAdvanceErrors += 1;
      const errText = formatError(err);
      setFeedback("error", `推进失败 (${state.consecutiveAdvanceErrors}/${MAX_CONSECUTIVE_ADVANCE_ERRORS}): ${errText}`);

      if (state.consecutiveAdvanceErrors >= MAX_CONSECUTIVE_ADVANCE_ERRORS) {
        state.haltedOnError = true;
        setStatusPill("error", "推进中断");
        showBanner("danger", `连续推进失败：${errText}`, "继续重试", () => {
          state.consecutiveAdvanceErrors = 0;
          state.haltedOnError = false;
          hideBanner();
          setStatusPill("ready", "后端就绪");
          schedulePump();
        });
      } else {
        await sleepInterruptible(400);
      }
      return;
    }

    const rtt = performance.now() - t0;
    state.emaRttMs = state.emaRttMs * 0.7 + rtt * 0.3;
    state.consecutiveAdvanceErrors = 0;
    if (state.haltedOnError) {
      state.haltedOnError = false;
      setStatusPill("ready", "后端就绪");
    }

    // 丢弃并发期间过时响应
    if (reqEpoch !== state.epoch) return;
    if (!snapshot) return;

    applySnapshotTelemetry(snapshot);
    await presentCameraFromSnapshot(snapshot, reqEpoch);
  }

  async function performReset(req) {
    if (!state.sessionId) return;
    const reqEpoch = req.epoch;

    state.hasFrame = false;
    state.warmupRemaining = 0;
    state.terminal = false;
    state.haltedOnError = false;
    state.consecutiveAdvanceErrors = 0;
    state.collisionCount = 0;
    state.lastCollisionTime = null;
    state.frameTimestamps = [];
    state.displayedTick = -1;
    clearAllInputs();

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
            run_id: state.runId,
          }),
        },
        30000
      );
    } catch (err) {
      if (reqEpoch !== state.epoch) return;
      const errText = formatError(err);
      setFeedback("error", `重置失败: ${errText}`);
      showBanner("danger", `重置失败: ${errText}`, "重试重置", () => {
        triggerReset(state.scenario, state.view);
      });
      if (err.status === 404) {
        state.sessionId = null;
        updateSessionButtons();
        scheduleStatusCheck(500);
      }
      return;
    }

    if (reqEpoch !== state.epoch || !snapshot) return;

    state.scenario = snapshot.scenario || req.scenario;
    state.view = snapshot.view || req.view;
    updateScenarioViewUI();
    applySnapshotTelemetry(snapshot);

    const gotImg = await presentCameraFromSnapshot(snapshot, reqEpoch);
    if (!gotImg && reqEpoch === state.epoch) {
      state.warmupRemaining = WARMUP_MAX_STEPS;
    }
    if (reqEpoch === state.epoch && !state.userPaused && !state.terminal) {
      hideBanner();
    }
  }

  async function pumpLoop() {
    if (state.pumpRunning) return;
    state.pumpRunning = true;
    try {
      while (true) {
        if (state.pendingReset) {
          const req = state.pendingReset;
          state.pendingReset = null;
          await performReset(req);
          continue;
        }
        if (!state.sessionId) break;

        if (state.pendingViewSync) {
          state.pendingViewSync = false;
          if (!state.terminal) {
            await performAdvance({ forceOneStep: true, neutral: state.userPaused });
            continue;
          }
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
        (Boolean(state.sessionId) && state.pendingViewSync && !state.terminal) ||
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
    state.epoch += 1;
    state.scenario = nextScenario;
    state.view = nextView;
    updateScenarioViewUI();

    if (!state.sessionId) {
      if (!state.creatingSession) {
        scheduleStatusCheck(0);
      }
      return;
    }

    state.pendingViewSync = false;
    state.pendingReset = {
      scenario: nextScenario,
      view: nextView,
      epoch: state.epoch,
    };
    schedulePump();
  }

  function triggerViewSwitch(nextView) {
    if (nextView === state.view) return;
    state.epoch += 1;
    state.view = nextView;
    updateScenarioViewUI();

    if (!state.sessionId) return;
    if (state.pendingReset) {
      state.pendingReset.view = nextView;
      state.pendingReset.epoch = state.epoch;
    } else {
      state.pendingViewSync = true;
    }
    schedulePump();
  }

  async function createSingleSession() {
    if (state.sessionId || state.creatingSession) return;
    state.creatingSession = true;
    const reqEpoch = ++state.epoch;
    startWaitElapsed("正在创建实车驾驶会话", `初始化${SCENARIO_LABELS[state.scenario]}场景与相机渲染`);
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
    setStatusPill("ready", "后端就绪");
    setFeedback("neutral", "");
    applySnapshotTelemetry(snapshot);

    // 若用户在创建会话期间切换了场景或视角，立即排队重置对齐
    if (
      (snapshot.scenario && snapshot.scenario !== state.scenario) ||
      (snapshot.view && snapshot.view !== state.view)
    ) {
      triggerReset(state.scenario, state.view);
      return;
    }

    const gotImg = await presentCameraFromSnapshot(snapshot, reqEpoch);
    if (!gotImg && reqEpoch === state.epoch) {
      state.warmupRemaining = WARMUP_MAX_STEPS;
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
        "道路、物理引擎或高斯相机尚未全部就绪，系统正自动等待后端准备完成。";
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
        if (nextView && nextView !== state.view) {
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
