(() => {
  "use strict";

  const TICK_SECONDS = 0.05;
  const query = new URLSearchParams(location.search);
  const simulationMode = query.get("mode");
  let editorScenario = null,
    trafficScenario = null,
    cutinScenario = null,
    world = null,
    map = null;
  let autoStartEditor = false;
  let streetFeed = null;
  const cameraMeter = RW.attachCameraMeter();
  const idle = new Set();
  const MAX_STEER_RAD = 0.5;
  const FPS_WINDOW_MS = 1500;
  const MAX_ERRORS = 3;
  const MAX_SYNC_STEPS = 4;

  const SCENARIO_LABELS = {
    straight: "直行跟车",
    collision: "静止前车",
    solo: "单车驾驶",
    editor: "前车制动",
    cutin: "旁车切入",
    traffic: "多车编排",
  };
  const VIEW_LABELS = { chase: "车后跟拍", elevated: "高位跟拍", cockpit: "车载前向" };
  const CONTROL_KEYS = {
    KeyW: "throttle",
    ArrowUp: "throttle",
    KeyS: "brake",
    ArrowDown: "brake",
    KeyA: "left",
    ArrowLeft: "left",
    KeyD: "right",
    ArrowRight: "right",
  };
  const SUBSYSTEMS = [
    ["sub-road", "道路", "road"],
    ["sub-physics", "物理", "physics"],
    ["sub-camera", "相机", "camera"],
    ["sub-lidar", "几何扫描", "lidar"],
  ];
  const TERMINAL_META = {
    task_finished: { pill: ["ready", "任务已结束"], tone: "info", prefix: "任务已结束（仿真时间" },
    outside_contact_domain: { pill: ["warn", "已驶出有效路面"], tone: "warn" },
    reference_exhausted: {
      pill: ["warn", "已到参考轨迹终点"],
      tone: "warn",
      prefix: "旁车下一步超出参考轨迹（仿真时间",
    },
    reference_projection_unavailable: {
      pill: ["warn", "无法投影到轨迹"],
      tone: "warn",
      prefix: "无法确定车辆在轨迹上的位置（仿真时间",
    },
    lead_outside_contact_domain: {
      pill: ["warn", "旁车缺少接触路面"],
      tone: "warn",
      prefix: "旁车下一步离开接触网格（仿真时间",
    },
    physics_failure: { pill: ["error", "物理异常终止"], tone: "danger", prefix: "物理引擎异常终止（physics_failure" },
    controller_failure: {
      pill: ["error", "驾驶算法异常终止"],
      tone: "danger",
      prefix: "驾驶算法异常终止（controller_failure",
    },
    sensor_failure: { pill: ["error", "传感器异常终止"], tone: "danger", prefix: "传感器渲染异常终止（sensor_failure" },
  };

  const els = {};
  const el = (id) => (els[id] ||= document.getElementById(id));
  const qAll = (sel) => Array.from(document.querySelectorAll(sel));
  const scenarioButtons = qAll("#scenario-group .seg-btn");
  const viewButtons = qAll("#view-group .seg-btn");
  const drivePads = qAll(".drive-pad");

  const isCoarsePointer =
    typeof window.matchMedia === "function" &&
    (window.matchMedia("(pointer: coarse)").matches || window.matchMedia("(max-width: 720px)").matches);

  // 单一目标态（desired）：仅由用户交互更新，驱动主循环收敛
  const desired = {
    scenario: "straight",
    view: Object.hasOwn(VIEW_LABELS, query.get("view")) ? query.get("view") : "cockpit",
    gear: "forward",
    paused: true,
    taskStarted: false,
    resetSeq: 0,
    viewSeq: 0,
    lidarDismissed: true,
    touchVisible: isCoarsePointer,
    pauseBannerText: "",
  };

  // 单一权威快照态（auth）与已解码展示态（shown）
  const auth = { snap: null, ackedResetSeq: 0, seenCollisions: new Set(), collisionCount: 0 };
  const shown = { runId: "", tick: -1, view: null, fpsStamps: [], coverage: null, camera: {} };

  const loop = {
    running: false,
    wakeSleep: null,
    halted: false,
    errors: 0,
    conflicts: 0,
    syncAttempts: 0,
    syncExhausted: false,
    inFlightReset: null,
    taskAction: null,
    savePoll: null,
    emaRttMs: 50,
    control: { steering_rad: 0, throttle: 0, brake: 0 },
    lastSampleAt: performance.now(),
    waitStartedAt: 0,
    waitTimer: null,
  };

  const pressedKeys = new Set();
  const pendingKeyActions = new Set();
  const activePointers = new Map();

  const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
  const hasSession = () => Boolean(auth.snap?.session_id);
  const hasFrame = () => shown.view !== null;
  const isSnapTerminal = (s) => Boolean(s?.status?.terminal || s?.status?.ready === false);
  const isTerminal = () => !loop.inFlightReset && isSnapTerminal(auth.snap);
  const needsReset = () => hasSession() && auth.ackedResetSeq !== desired.resetSeq;
  const needsSync = () =>
    hasSession() &&
    !isTerminal() &&
    !loop.syncExhausted &&
    (!hasFrame() || shown.view !== desired.view || auth.snap.view !== desired.view);

  const shouldPauseAsync = () => document.hidden || (desired.paused && (desired.taskStarted || !needsSync()));

  const formatError = (err) =>
    !err ? "未知错误" : err.name === "AbortError" ? "请求超时，后端响应较慢" : err.message || String(err);

  const resetErrors = () => {
    loop.errors = 0;
    loop.conflicts = 0;
    loop.halted = false;
  };

  async function fetchJson(url, body = null, timeoutMs = 15000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const opts = {
        method: body !== null ? "POST" : "GET",
        signal: controller.signal,
        headers: { "Content-Type": "application/json" },
      };
      if (body !== null) opts.body = JSON.stringify(body);
      const resp = await fetch(url, opts);
      const text = await resp.text();
      let data = null;
      try {
        data = text ? JSON.parse(text) : null;
      } catch {}
      if (!resp.ok) {
        const err = new Error((data && (data.error || data.detail || data.message)) || text || `HTTP ${resp.status}`);
        err.status = resp.status;
        err.payload = data;
        throw err;
      }
      return data;
    } finally {
      clearTimeout(timer);
    }
  }

  const requestSession = (suffix = "", body = null, timeoutMs = 15000) =>
    fetchJson(`/api/sessions/${encodeURIComponent(auth.snap.session_id)}${suffix}`, body, timeoutMs);

  const sleep = (ms) =>
    new Promise((resolve) => {
      const done = () => {
        clearTimeout(timer);
        loop.wakeSleep = null;
        resolve();
      };
      const timer = setTimeout(done, ms);
      loop.wakeSleep = done;
    });

  const wakeLoop = () => (loop.running ? loop.wakeSleep?.() : void commandLoop());

  const setPill = (tone, text) => {
    el("backend-status-pill").dataset.tone = tone;
    el("backend-status-text").textContent = text;
  };

  const setFeedback = (tone, text) => {
    const node = el("feedback-line");
    node.hidden = !text;
    node.dataset.tone = text ? tone : "neutral";
    node.textContent = text || "";
  };

  const setActionBtn = (btn, label, onAction) => {
    const ok = Boolean(label && onAction);
    btn.hidden = !ok;
    if (ok) btn.textContent = label;
    btn.onclick = ok
      ? () => {
          btn.blur();
          onAction();
        }
      : null;
  };

  const setBanner = (tone, text, actionLabel, onAction) => {
    const banner = el("stage-banner");
    banner.hidden = !text;
    if (text) banner.dataset.tone = tone;
    el("stage-banner-text").textContent = text || "";
    setActionBtn(el("stage-banner-action"), text ? actionLabel : null, onAction);
  };

  function stopWaitElapsed() {
    loop.waitStartedAt = 0;
    if (loop.waitTimer) {
      clearInterval(loop.waitTimer);
      loop.waitTimer = null;
    }
  }

  function setPlaceholder(title, detail, { elapsed = false, actionLabel = null, onAction = null } = {}) {
    el("stage-placeholder").hidden = false;
    el("placeholder-title").textContent = title;
    if (elapsed) {
      if (!loop.waitStartedAt) loop.waitStartedAt = performance.now();
      const update = () => {
        el("placeholder-detail").textContent =
          `${detail}（已等待 ${((performance.now() - loop.waitStartedAt) / 1000).toFixed(1)} s）`;
      };
      update();
      if (loop.waitTimer) clearInterval(loop.waitTimer);
      loop.waitTimer = setInterval(update, 200);
    } else {
      stopWaitElapsed();
      el("placeholder-detail").textContent = detail;
    }
    setActionBtn(el("btn-retry-init"), actionLabel, onAction);
  }

  function renderSubsystems(status) {
    el("subsystem-grid").hidden = !status;
    if (!status) return;
    for (const [id, label, key] of SUBSYSTEMS) {
      const item = el(id);
      const ready = Boolean(status[key]?.ready);
      item.dataset.ok = String(ready);
      item.textContent = `${label} · ${ready ? "就绪" : "未就绪"}`;
    }
  }

  function isActionActive(action) {
    if (pendingKeyActions.has(action)) return true;
    for (const code of pressedKeys) if (CONTROL_KEYS[code] === action) return true;
    for (const val of activePointers.values()) if (val === action) return true;
    return false;
  }

  function stepControlState() {
    const now = performance.now();
    const dt = clamp((now - loop.lastSampleAt) / 1000, 0.01, 0.25);
    loop.lastSampleAt = now;
    const dir = (isActionActive("left") ? 1 : 0) - (isActionActive("right") ? 1 : 0);
    let steer = loop.control.steering_rad;
    if (dir === 0) steer = 0;
    else if (Math.sign(steer) !== dir)
      steer = dir * 0.25; // 首次按下立即给出明显转向响应
    else {
      const diff = dir * MAX_STEER_RAD - steer;
      const slew = 3.0 * dt;
      steer = Math.abs(diff) <= slew ? dir * MAX_STEER_RAD : steer + Math.sign(diff) * slew;
    }
    loop.control = {
      steering_rad: clamp(steer, -MAX_STEER_RAD, MAX_STEER_RAD),
      throttle: isActionActive("throttle") ? 1 : 0,
      brake: isActionActive("brake") ? 1 : 0,
    };
    pendingKeyActions.clear();
    renderControlMeters();
    return {
      ...loop.control,
      steering_rad: Number(loop.control.steering_rad.toFixed(4)),
      ...(desired.gear === "reverse" ? { gear: "reverse" } : {}),
    };
  }

  function renderControlMeters() {
    const { steering_rad: steer, throttle, brake } = loop.control;
    const steerPct = `${(clamp(Math.abs(steer) / MAX_STEER_RAD, 0, 1) * 50).toFixed(1)}%`;
    el("steer-fill-left").style.width = steer > 0.005 ? steerPct : "0%";
    el("steer-fill-right").style.width = steer < -0.005 ? steerPct : "0%";
    el("steer-value").textContent =
      steer > 0.005 ? `+${steer.toFixed(2)} rad 左` : steer < -0.005 ? `${steer.toFixed(2)} rad 右` : "0.00 rad";
    for (const [name, val] of [
      ["throttle", throttle],
      ["brake", brake],
    ]) {
      const pct = `${(val * 100).toFixed(0)}%`;
      el(`${name}-fill`).style.width = pct;
      el(`${name}-value`).textContent = pct;
    }
    for (const pad of drivePads) pad.classList.toggle("is-pressed", isActionActive(pad.dataset.control));
  }

  function clearAllInputs() {
    pendingKeyActions.clear();
    pressedKeys.clear();
    activePointers.clear();
    Object.assign(loop.control, { steering_rad: 0, throttle: 0, brake: 0 });
    renderControlMeters();
  }

  function setCollisionUI(collided, timeVal) {
    const stage = el("stage");
    stage.dataset.collision = String(collided);
    stage.dataset.collisionFlash = "false";
    if (collided) {
      void stage.offsetWidth;
      stage.dataset.collisionFlash = "true";
      el("collision-badge").dataset.state = "collided";
      const tLabel = timeVal !== null ? ` · t=${timeVal.toFixed(2)}s` : "";
      el("collision-text").textContent = `底盘碰撞${tLabel}`;
      setFeedback("collision", `仿真记录到车身接触${tLabel}。`);
    } else {
      el("collision-badge").dataset.state = "clear";
      el("collision-text").textContent = "底盘未碰撞";
    }
  }

  function clearDisplayedRun() {
    streetFeed?.reset();
    cameraMeter();
    shown.runId = "";
    shown.tick = -1;
    shown.view = null;
    shown.coverage = null;
    if (el("settings").open) RW.frameInfo(el("frame-info"), null);
    shown.fpsStamps = [];
    auth.seenCollisions.clear();
    auth.collisionCount = 0;
  }

  function extractSpeedMs(v) {
    if (typeof v?.speed === "number" && Number.isFinite(v.speed)) return v.speed;
    if (Array.isArray(v?.velocity) && v.velocity.length >= 2) {
      const nums = v.velocity.slice(0, 3).map(Number);
      if (nums.every(Number.isFinite)) return Math.hypot(...nums);
    }
    return null;
  }

  // 共用 DOM 状态投影：将 desired + auth + shown 投影到控件、HUD、提示、状态栏与 LiDAR
  function projectUI() {
    for (const [buttons, key, current] of [
      [scenarioButtons, "scenario", desired.scenario],
      [viewButtons, "view", desired.view],
    ]) {
      for (const btn of buttons) {
        const active = btn.dataset[key] === current;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", String(active));
      }
    }
    el("hud-scenario").textContent = SCENARIO_LABELS[desired.scenario] || desired.scenario;
    el("hud-view").textContent = shown.view ? VIEW_LABELS[shown.view] || shown.view : "—";
    const manual = auth.snap?.capabilities?.manual_control !== false;
    el("scenario-hint").textContent = !manual
      ? auth.snap.control_source === "external"
        ? "车辆由外部进程通过会话 API 控制。"
        : "车辆由当前配置的控制器驾驶。"
      : {
          editor: "前车按脚本制动。你可以驾驶自车，结束后检查接触事件和轨迹。",
          traffic: "直接驾驶自车。跟驰车辆会按前一物理步的间距调整速度，轨迹车辆按关键帧移动。",
          cutin:
            cutinScenario?.path === "route"
              ? "两车中心沿参考轨迹的弧长差低于触发值时，旁车开始横移。"
              : "旁车在两车中心纵距低于触发值时开始横移。驾驶方式会改变是否触发及触发时刻。",
          collision: "前车保持静止，可检查车身接触事件与车辆动力学。",
          solo: "道路上只放置自车，驾驶范围受接触网格限制。",
          straight: "前车沿起始方向行驶，用键盘或触屏控制自车。",
        }[desired.scenario];
    const terminal = isTerminal();
    const active = hasSession();
    el("btn-pause").setAttribute("aria-pressed", String(desired.paused));
    el("btn-pause-label").textContent = desired.paused ? "继续" : "暂停";
    el("icon-pause").toggleAttribute("hidden", desired.paused);
    el("icon-play").toggleAttribute("hidden", !desired.paused);
    el("btn-reset").disabled = !active;
    el("btn-trace").disabled = !active;
    const recording = auth.snap?.recording;
    const recordingActive = recording?.status === "recording";
    for (const btn of viewButtons) btn.disabled = recordingActive || loop.taskAction?.action === "recording";
    const reverseActual = auth.snap?.vehicle?.bus?.gear === "reverse";
    const reverseWanted = manual ? desired.gear === "reverse" : reverseActual;
    const gearIndicator = el("gear-indicator");
    gearIndicator.dataset.reverse = String(reverseActual);
    gearIndicator.textContent =
      reverseWanted === reverseActual ? (reverseActual ? "R 倒车" : "D 前进") : reverseWanted ? "换 R 中" : "换 D 中";

    const saving = recording?.status === "saving";
    el("simulation-mode").disabled =
      (desired.taskStarted && !terminal) || recordingActive || saving || Boolean(loop.taskAction);
    el("mode-hint").textContent = el("simulation-mode").disabled
      ? "结束当前驾驶并等待录制保存后，可切换仿真模式。"
      : "切换模式会创建新会话。";
    el("gear-indicator").disabled = !manual || !desired.taskStarted || terminal || !auth.snap?.capabilities?.reverse;
    el("show-space").disabled =
      !active || !hasFrame() || needsReset() || Boolean(loop.inFlightReset || loop.taskAction);
    el("inset").disabled = el("show-space").disabled;
    el("btn-lidar").setAttribute("aria-pressed", String(!desired.lidarDismissed));
    el("live-state").textContent = !active
      ? "连接中"
      : terminal
        ? "驾驶结束"
        : !desired.taskStarted
          ? "等待开始"
          : desired.paused
            ? "已暂停"
            : recordingActive
              ? "正在录制"
              : "闭环驾驶";
    document.body.dataset.running = String(desired.taskStarted && !terminal && !desired.paused);
    document.body.dataset.touch = String(manual && desired.touchVisible);
    document.body.dataset.manual = String(manual);
    el("meters").hidden = !manual || !desired.taskStarted || terminal || desired.paused;
    el("gear-indicator").title = auth.snap?.capabilities?.reverse ? "切换前进或倒车（G）" : "当前后端不支持倒车";
    const start = el("btn-start-task");
    el("task-start-menu").hidden = desired.taskStarted;
    const startDisabled =
      !active || !hasFrame() || terminal || needsReset() || Boolean(loop.inFlightReset || loop.taskAction);
    start.setAttribute("aria-disabled", String(startDisabled));
    el("start-without-recording").disabled = startDisabled;
    el("start-with-recording").disabled = startDisabled || saving || !auth.snap?.capabilities?.recording;
    el("start-camera-label").textContent = saving ? "上次录制正在保存" : VIEW_LABELS[desired.view];
    const taskControlsDisabled =
      !active || !desired.taskStarted || terminal || !auth.snap?.capabilities?.recording || Boolean(loop.taskAction);
    el("btn-finish").disabled = taskControlsDisabled;
    el("btn-finish").hidden = !desired.taskStarted || terminal;
    el("btn-finish-label").textContent = recordingActive ? "结束并保存" : "结束驾驶";
    const saved = recording?.status === "saved";
    const download = el("recording-download");
    download.hidden = !saved;
    if (saved) download.href = RW.url(recording.download_url, world);
    else download.removeAttribute("href");
    const summary = el("recording-status");
    summary.hidden = !recording;
    const previous = recording && recording.run_id !== auth.snap.run_id ? "上次录制 · " : "";
    const incomplete = recording?.reason === "write_queue_full" ? "写入跟不上，录制未完整保存" : "录制未完整保存";
    summary.textContent = !recording
      ? ""
      : recordingActive
        ? `正在录制 ${VIEW_LABELS[recording.view]}`
        : saving
          ? `${previous}正在保存相机数据…`
          : `${previous}${saved ? "已保存" : incomplete} · ${recording.frame_count} 帧`;
    summary.title = recording?.directory || "";
    if (saving) pollRecording();

    el("btn-pause").disabled = !active || !desired.taskStarted || terminal;
    el("btn-pause").hidden = !desired.taskStarted || terminal;
    el("btn-fork").hidden =
      !world?.futures ||
      !active ||
      !desired.taskStarted ||
      terminal ||
      !desired.paused ||
      (auth.snap.asynchronous_mode && !auth.snap.paused);
    el("touch-controls").hidden =
      !manual || !desired.touchVisible || !desired.taskStarted || terminal || desired.paused;
    el("btn-touch-toggle").disabled = !manual;
    el("btn-touch-toggle").setAttribute("aria-pressed", String(desired.touchVisible));
    if (terminal) el("hud-fps").textContent = "已终止";
    else if (!desired.taskStarted) el("hud-fps").textContent = "待开始";
    else if (desired.paused) el("hud-fps").textContent = "已暂停";

    const snap = auth.snap;
    if (!snap) {
      el("lidar-pip").hidden = true;
      return;
    }

    const tick = typeof snap.tick === "number" ? snap.tick : 0;
    const timeVal = typeof snap.time_s === "number" ? snap.time_s : tick * (snap.fixed_delta_seconds ?? TICK_SECONDS);
    el("hud-tick").textContent = `Tick ${tick}`;
    el("hud-time").textContent = `${timeVal.toFixed(2)} s`;

    const speedMs = extractSpeedMs(snap.vehicle);
    const kmh = speedMs !== null ? speedMs * 3.6 : null;
    el("speed-kmh").textContent = kmh === null ? "—" : Math.abs(kmh) < 0.05 ? "0.0" : kmh.toFixed(1);
    el("speed-ms").textContent = speedMs === null ? "— m/s" : `${speedMs.toFixed(2)} m/s`;
    const q = snap.vehicle?.orientation;
    const yaw =
      snap.vehicle?.yaw ??
      (q ? Math.atan2(2 * (q[0] * q[1] + q[3] * q[2]), 1 - 2 * (q[1] * q[1] + q[2] * q[2])) : null);
    document.querySelector(".gauge i").style.width = Math.min(100, Math.abs(kmh || 0) / 1.2) + "%";
    el("gap-label").hidden = !snap.actor;
    const angle =
      snap.scenario === "editor"
        ? editorScenario.ego.yaw_rad
        : snap.scenario === "traffic"
          ? trafficScenario.ego.yaw_rad
          : world?.spawn?.yaw_rad || 0;
    if (snap.actor) {
      const ego = snap.vehicle.position,
        other = snap.actor.position;
      const distance =
        snap.scenario === "cutin"
          ? snap.cutin_gap_m
          : (other[0] - ego[0]) * Math.cos(angle) + (other[1] - ego[1]) * Math.sin(angle);
      el("gap-title").textContent = snap.maneuver?.path === "route" ? "轨迹纵距" : "中心纵距";
      if (snap.scenario === "traffic") el("gap-title").textContent = "#" + snap.actor.id + " 纵距";
      el("gap").textContent = distance == null ? "—" : distance.toFixed(2) + " m";
    }
    const latestEvent = snap.events
      ?.filter((e) =>
        ["lead_brake", "cutin_trigger", "cutin_complete", "actor_outside_contact_domain"].includes(e.type),
      )
      .at(-1);
    el("scenario-progress").hidden = !latestEvent;
    if (latestEvent)
      el("scenario-progress").textContent =
        latestEvent.time_s.toFixed(2) +
        " s · " +
        {
          lead_brake: "前车制动",
          cutin_trigger: "触发切入",
          cutin_complete: "切入完成",
          actor_outside_contact_domain: "前车离开接触网格",
        }[latestEvent.type];
    el("inset").hidden = !map || !desired.lidarDismissed || !hasFrame();
    const pose = (entity) => (entity ? [...entity.position, ...entity.orientation] : null);
    if (!el("inset").hidden)
      map({
        ego: pose(snap.vehicle),
        npc: pose(snap.actor),
        actors:
          snap.actors && Object.fromEntries(Object.entries(snap.actors).map(([key, p]) => [key, { pose: pose(p) }])),
      });

    el("yaw-readout").textContent =
      typeof yaw === "number" && Number.isFinite(yaw) ? `航向 ${((yaw * 180) / Math.PI).toFixed(1)}°` : "航向 —";

    if (loop.halted || loop.inFlightReset) return;
    const snapStatus = snap.status || {};
    if (terminal) {
      const reason = snapStatus.terminal || null;
      const meta = TERMINAL_META[reason];
      const [pillTone, pillText] =
        reason === "scenario_complete"
          ? ["ready", "场景已完成"]
          : meta
            ? meta.pill
            : [snapStatus.error ? "error" : "warn", snapStatus.error ? "引擎异常终止" : "运行已终止"];
      setPill(pillTone, pillText);
      const t = timeVal.toFixed(2);
      const result = snap.scenario_result;
      const scenarioSummary = result
        ? [
            reason === "scenario_complete" ? "场景执行完成" : `场景结束（${reason}）`,
            result.collision ? "与前车碰撞" : "未与前车碰撞",
            result.min_center_distance_m === null ? null : `最小中心距 ${result.min_center_distance_m.toFixed(2)} m`,
            result.brake_time_s === null ? null : `制动触发 ${result.brake_time_s.toFixed(2)} s`,
            result.stop_position_m
              ? `刹停于 (${result.stop_position_m
                  .slice(0, 2)
                  .map((v) => v.toFixed(2))
                  .join(", ")}) m`
              : null,
          ]
            .filter(Boolean)
            .join(" · ")
        : null;
      const cutinSummary =
        snap.scenario === "cutin" && reason === "scenario_complete"
          ? [
              "切入实验结束",
              snap.events.some((e) => e.type === "cutin_trigger") ? "已触发" : "未触发",
              auth.collisionCount ? "存在接触" : "未记录到车身接触",
            ].join(" · ")
          : null;
      const msg =
        (snap.scenario === "traffic" && reason === "scenario_complete"
          ? "多车场景完成 · " + t + " s · " + (auth.collisionCount ? "有车身接触" : "未记录到车身接触")
          : null) ||
        (reason === "traffic_outside_contact_domain" ? "交通车下一步缺少路面支撑，轨迹停在 " + t + " s。" : null) ||
        (reason === "traffic_outside_route" ? "交通车下一步超出参考轨迹，轨迹停在 " + t + " s。" : null) ||
        (reason === "traffic_route_ambiguous" ? "交通车的沿路位置不唯一，轨迹停在 " + t + " s。" : null) ||
        cutinSummary ||
        scenarioSummary ||
        (reason === "task_finished"
          ? `任务已结束（t=${t}s）`
          : reason === "outside_contact_domain"
            ? `车辆已驶出有效路面接触域，本次运行已终止（t=${t}s）`
            : reason
              ? `${meta ? meta.prefix : `运行已终止（${reason}`}${snapStatus.error ? `）：${snapStatus.error}` : `，t=${t}s）`}`
              : snapStatus.error
                ? `仿真引擎已停止：${snapStatus.error}`
                : `当前运行已停止（t=${t}s）`);
      setBanner(
        reason === "scenario_complete"
          ? result?.collision
            ? "warn"
            : "info"
          : meta
            ? meta.tone
            : snapStatus.error
              ? "danger"
              : "warn",
        msg,
        "重置场景",
        () => requestReset(desired.scenario, desired.view, true),
      );
      return;
    }

    setPill("ready", "后端就绪");
    if (!desired.taskStarted) setBanner(null, "");
    else if (desired.paused) setBanner("warn", desired.pauseBannerText || "驾驶已暂停");
    else if (!snapStatus.error) setBanner(null, "");
  }

  function showLidar(snapshot) {
    const lidarUrl = snapshot.observations?.lidar?.url;
    el("lidar-pip").hidden = !lidarUrl || desired.lidarDismissed;
    if (lidarUrl && !desired.lidarDismissed) {
      const slot = el("lidar-slot");
      const img =
        slot.firstElementChild ||
        slot.appendChild(Object.assign(document.createElement("img"), { alt: "几何扫描 LiDAR 观测预览" }));
      if (img.dataset.srcUrl !== lidarUrl) {
        img.dataset.srcUrl = lidarUrl;
        img.src = lidarUrl;
      }
    }
  }

  function recordFrameDelivery() {
    if (isTerminal() || desired.paused || document.hidden) return;
    const now = performance.now();
    shown.fpsStamps.push(now);
    while (shown.fpsStamps.length > 0 && now - shown.fpsStamps[0] > FPS_WINDOW_MS) shown.fpsStamps.shift();
    const len = shown.fpsStamps.length;
    const spanMs = len >= 2 ? shown.fpsStamps[len - 1] - shown.fpsStamps[0] : 0;
    el("hud-fps").textContent = spanMs > 0 ? `画面 ${(((len - 1) * 1000) / spanMs).toFixed(1)} FPS` : "计算中";
  }

  // 收取权威快照（重置期间仍收下新 run_id），仅在未过期时投射事件与 UI
  function acceptSnapshot(snapshot, project = true) {
    if (!snapshot) return false;
    const curSnap = auth.snap;
    if (
      snapshot.run_id &&
      curSnap?.run_id &&
      snapshot.run_id === curSnap.run_id &&
      typeof snapshot.tick === "number" &&
      typeof curSnap.tick === "number" &&
      snapshot.tick < curSnap.tick
    ) {
      return false;
    }
    if (snapshot.run_id && snapshot.run_id !== curSnap?.run_id) {
      auth.seenCollisions.clear();
      auth.collisionCount = 0;
    }
    const priorRecording = curSnap?.recording;
    if (
      priorRecording &&
      snapshot.recording?.id === priorRecording.id &&
      ["saved", "failed"].includes(priorRecording.status) &&
      snapshot.recording.status === "saving"
    ) {
      snapshot.recording = priorRecording;
    }
    auth.snap = snapshot;
    if (!project) return true;

    const newCollisions = [];
    const occCounts = new Map();
    for (const ev of Array.isArray(snapshot.events) ? snapshot.events : []) {
      if (ev?.type !== "chassis_collision") continue;
      const tKey = typeof ev.time_s === "number" ? ev.time_s.toFixed(4) : String(ev.time_s ?? "");
      const base = `${tKey}|${ev.other ?? ""}|${ev.actor_id ?? ""}|${ev.contact?.obstacle_index ?? ""}`;
      const occ = (occCounts.get(base) || 0) + 1;
      occCounts.set(base, occ);
      const key = `${base}#${occ}`;
      if (!auth.seenCollisions.has(key)) {
        auth.seenCollisions.add(key);
        newCollisions.push(ev);
      }
    }
    if (newCollisions.length > 0) {
      const latest = newCollisions[newCollisions.length - 1];
      auth.collisionCount += newCollisions.length;
      const fallbackT =
        typeof snapshot.time_s === "number"
          ? snapshot.time_s
          : (snapshot.tick || 0) * (snapshot.fixed_delta_seconds ?? TICK_SECONDS);
      setCollisionUI(true, typeof latest.time_s === "number" ? latest.time_s : fallbackT);
    } else if (auth.collisionCount === 0) {
      setCollisionUI(false, null);
    }
    if (snapshot.status?.error) setFeedback("error", `仿真错误: ${snapshot.status.error}`);
    projectUI();
    return true;
  }

  function preloadImage(url, timeoutMs = 6000) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      let settled = false;
      const done = (fn, val) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        img.onload = img.onerror = null;
        fn(val);
      };
      const timer = setTimeout(() => done(reject, new Error(`图像加载超时: ${url}`)), timeoutMs);
      img.onload = async () => {
        if (typeof img.decode === "function") await img.decode().catch(() => {});
        done(resolve, img);
      };
      img.onerror = () => done(reject, new Error(`图像加载失败: ${url}`));
      img.src = url;
    });
  }

  function positionFeed() {
    const img = el("camera-slot").firstElementChild;
    if (!img || !img.naturalWidth || !img.clientWidth) return;
    const full = Math.max(img.clientWidth, (img.clientHeight * img.naturalWidth) / img.naturalHeight);
    const offset =
      full === img.clientWidth || document.body.classList.contains("full-frame")
        ? 0.5
        : RW.imageLeft(shown.framing || RW.framing(), img.clientWidth, full) / (img.clientWidth - full);
    img.style.objectPosition = 100 * offset + "% 50%";
    streetFeed?.refresh();
  }
  new ResizeObserver(positionFeed).observe(el("camera-slot"));
  async function syncMedia(snapshot, reqResetSeq, reqViewSeq) {
    const cam = snapshot.observations?.camera;
    const camView = cam?.view || snapshot.view || desired.view;
    const isInvalidView = () =>
      (reqViewSeq !== desired.viewSeq || camView !== desired.view) && !(isTerminal() && !hasFrame());

    if (cam?.url && !isInvalidView()) {
      const currentImg = el("camera-slot").firstElementChild;
      if (currentImg && currentImg.dataset.srcUrl === cam.url && hasFrame()) {
        shown.view = camView;
        streetFeed?.status(snapshot);
      } else {
        let img = null;
        try {
          img = await preloadImage(cam.url);
        } catch (err) {
          if (reqResetSeq === desired.resetSeq) setFeedback("warn", formatError(err));
        }
        if (
          img &&
          reqResetSeq === desired.resetSeq &&
          !needsReset() &&
          !isInvalidView() &&
          (!snapshot.run_id || snapshot.run_id === auth.snap?.run_id) &&
          !(snapshot.run_id === shown.runId && typeof snapshot.tick === "number" && snapshot.tick < shown.tick)
        ) {
          img.className = "camera-feed";
          img.alt = "仿真相机驾驶画面";
          img.dataset.srcUrl = cam.url;
          img.dataset.run = snapshot.run_id;
          img.dataset.time = String(cam.pose_time_s ?? cam.sample_start_s);
          img.dataset.view = camView;
          el("camera-slot").replaceChildren(img);
          el("camera-slot").hidden = false;
          el("stage-placeholder").hidden = true;
          stopWaitElapsed();
          shown.runId = snapshot.run_id || auth.snap?.run_id || "";
          shown.tick = typeof snapshot.tick === "number" ? snapshot.tick : 0;
          shown.view = camView;
          shown.framing = RW.framing(cam.actor_visible_bounds);
          positionFeed();
          streetFeed?.present(snapshot,img);
          cameraMeter(shown.camera, cam, snapshot.camera_metrics);
          shown.coverage = { ...cam.coverage, view: camView, time_s: cam.pose_time_s ?? cam.sample_start_s };
          if (el("settings").open) RW.frameInfo(el("frame-info"), shown.coverage, shown.camera);
          recordFrameDelivery();
        }
      }
    }
    if (reqResetSeq !== desired.resetSeq) return;
    if (hasFrame() && shown.view === desired.view && snapshot.view === desired.view) {
      loop.syncAttempts = 0;
      loop.syncExhausted = false;
    }
    showLidar(snapshot);
    if (autoStartEditor && ["editor", "cutin", "traffic"].includes(snapshot.scenario) && hasFrame() && !isTerminal()) {
      autoStartEditor = false;
      startTask();
    } else {
      projectUI();
    }
  }

  function loseSession(err) {
    auth.snap = null;
    desired.taskStarted = false;
    desired.paused = true;
    desired.gear = "forward";
    loop.taskAction = null;
    auth.ackedResetSeq = desired.resetSeq;
    loop.inFlightReset = null;
    resetErrors();
    loop.syncAttempts = 0;
    loop.syncExhausted = false;
    clearDisplayedRun();
    projectUI();
    setPill("pending", "会话已失效，重连中");
    setFeedback("warn", `会话失效 (${formatError(err)})，正在重新检查后端状态...`);
  }

  function haltLoop(bannerMsg, pillText, actionLabel, onAction) {
    loop.halted = true;
    if (pillText) setPill("error", pillText);
    setBanner("danger", bannerMsg, actionLabel, onAction);
  }

  // 共用会话命令执行与失败取证：404 断线重连，否则拉取权威 GET 快照并核对 resetSeq
  async function execSessionPost(path, body, timeoutMs, reqResetSeq) {
    try {
      return { ok: true, snap: await requestSession(path, body, timeoutMs) };
    } catch (err) {
      if (!hasSession() || (path === "/advance" && reqResetSeq !== desired.resetSeq)) return { aborted: true };
      if (err.status === 404) {
        loseSession(err);
        await sleep(600);
        return { aborted: true };
      }
      try {
        const latest = await requestSession();
        return { ok: false, err, latest, stale: reqResetSeq !== desired.resetSeq };
      } catch (syncErr) {
        if (path === "/advance" && reqResetSeq !== desired.resetSeq) return { aborted: true };
        if (syncErr.status === 404) {
          loseSession(syncErr);
          await sleep(600);
          return { aborted: true };
        }
        return { ok: false, err, syncErr, stale: reqResetSeq !== desired.resetSeq };
      }
    }
  }

  async function failAdvance(prefix, err, delayMs) {
    const errText = formatError(err);
    loop.errors += 1;
    setFeedback("error", `${prefix} (${loop.errors}/${MAX_ERRORS}): ${errText}`);
    if (loop.errors >= MAX_ERRORS) {
      haltLoop(`连续推进失败：${errText}`, "推进中断", "继续重试", retryAfterError);
    } else {
      await sleep(delayMs);
    }
  }

  function retryAfterError() {
    resetErrors();
    loop.syncAttempts = 0;
    loop.syncExhausted = false;
    setBanner(null, "");
    projectUI();
    wakeLoop();
  }

  async function runBootstrap() {
    const failBoot = async (pillTone, pillText, title, detail, btnLabel, fbTone, fbText, delayMs) => {
      setPill(pillTone, pillText);
      setPlaceholder(title, detail, {
        actionLabel: btnLabel,
        onAction: () => {
          loop.halted = false;
          wakeLoop();
        },
      });
      if (fbText) setFeedback(fbTone, fbText);
      if (delayMs > 0) await sleep(delayMs);
      else loop.halted = true;
    };

    if (!loop.waitStartedAt) setPlaceholder("正在打开道路世界", "检查物理引擎和渲染器", { elapsed: true });
    else setActionBtn(el("btn-retry-init"), null, null);

    let status;
    try {
      status = await fetchJson(RW.url("/api/status", world));
    } catch (err) {
      const msg = formatError(err);
      renderSubsystems(null);
      return failBoot(
        "error",
        "后端未连通",
        "无法连接仿真后端",
        `/api/status 请求失败：${msg}。系统将自动重检，也可手动重试。`,
        "立即重检",
        "error",
        `后端状态检查失败: ${msg}`,
        2500,
      );
    }

    renderSubsystems(status);
    if (!status?.ready) {
      return failBoot(
        "pending",
        "等待后端场景就绪",
        "后端暂无可用场景或正在初始化",
        status?.error || "道路、物理引擎或相机尚未就绪。",
        "立即重检",
        "warn",
        status?.error ? `后端状态提示: ${status.error}` : null,
        2000,
      );
    }

    shown.camera = status.camera || {};
    el("driver-source").textContent = RW.controllerName(status.control_source?.provider);
    const renderer = RW.cameraRenderer(shown.camera);
    const simulator = status.physics?.backend || "物理引擎";
    el("brand-spec").textContent = [shown.camera.gpu, renderer, "几何 LiDAR"].filter(Boolean).join(" · ");
    el("provenance-line").textContent = `视觉 ${renderer} · 道路 ${status.road?.id || "实采重建"} · 物理 ${simulator}`;

    const reqResetSeq = desired.resetSeq;
    const reqViewSeq = desired.viewSeq;
    setPlaceholder("正在创建驾驶会话", `初始化${SCENARIO_LABELS[desired.scenario]}场景与 ${renderer} 相机`, {
      elapsed: true,
    });
    setPill("pending", "创建会话中");

    let snapshot;
    const sessionOptions = { scenario: desired.scenario, view: desired.view };
    if (desired.scenario === "traffic") sessionOptions.traffic = trafficScenario;
    if (desired.scenario === "editor") sessionOptions.editor = editorScenario;
    if (desired.scenario === "cutin") {
      const { name, ...maneuver } = cutinScenario;
      sessionOptions.maneuver = maneuver;
    }
    if (simulationMode === "sync") sessionOptions.synchronous_mode = true;
    if (simulationMode === "async") sessionOptions.asynchronous_mode = true;
    try {
      snapshot = await fetchJson(RW.url("/api/sessions", world), sessionOptions, 35000);
    } catch (err) {
      const msg = formatError(err);
      return failBoot(
        "error",
        "会话创建失败",
        "创建驾驶会话失败",
        msg,
        "重试连接",
        "error",
        `POST /api/sessions 失败: ${msg}`,
        3000,
      );
    }

    if (!snapshot?.session_id || snapshot.world_id !== world.id || snapshot.world_version !== world.version) {
      return failBoot(
        "error",
        "会话响应无效",
        "后端返回无效会话数据",
        "POST /api/sessions 未返回 session_id。",
        "重新连接",
        null,
        null,
        0,
      );
    }

    setFeedback("neutral", "");
    acceptSnapshot(snapshot);
    if (
      (snapshot.scenario && snapshot.scenario !== desired.scenario) ||
      (snapshot.view && snapshot.view !== desired.view)
    ) {
      requestReset(desired.scenario, desired.view);
      return;
    }
    if (reqResetSeq === desired.resetSeq) {
      auth.ackedResetSeq = reqResetSeq;
      await syncMedia(snapshot, reqResetSeq, reqViewSeq);
    }
  }

  async function runReset() {
    const reqResetSeq = desired.resetSeq;
    const reqViewSeq = desired.viewSeq;
    const reqScenario = desired.scenario;
    const reqView = desired.view;
    const baseRunId = auth.snap.run_id;
    loop.inFlightReset = { scenario: reqScenario, view: reqView, seq: reqResetSeq };

    clearDisplayedRun();
    clearAllInputs();
    loop.syncAttempts = 0;
    loop.syncExhausted = false;
    setCollisionUI(false, null);
    setFeedback("neutral", "");
    projectUI();
    el("hud-fps").textContent = desired.paused ? "已暂停" : "计算中";
    setBanner("info", `正在重置为“${SCENARIO_LABELS[reqScenario] || reqScenario}”...`);

    let snapshot = null;
    try {
      const res = await execSessionPost(
        "/reset",
        { scenario: reqScenario, view: reqView, run_id: baseRunId },
        30000,
        reqResetSeq,
      );
      if (res.aborted) return;
      if (res.ok) {
        snapshot = res.snap;
      } else {
        if (res.latest) acceptSnapshot(res.latest, false);
        if (res.stale) {
          resetErrors();
          return;
        }
        const latest = res.latest;
        const resetDone =
          Boolean(latest?.run_id && latest.run_id !== baseRunId) &&
          latest.tick === 0 &&
          latest.scenario === desired.scenario &&
          !isSnapTerminal(latest);
        if (resetDone) {
          snapshot = latest;
        } else {
          if (++loop.errors < MAX_ERRORS) {
            await sleep(res.syncErr ? 300 : 200);
          } else {
            auth.ackedResetSeq = reqResetSeq;
            loop.syncExhausted = true;
            resetErrors();
            const message = `重置失败: ${formatError(res.syncErr || res.err)}`;
            setFeedback("error", message);
            setBanner("danger", message, "重试重置", () => requestReset(desired.scenario, desired.view, true));
          }
          return;
        }
      }
    } finally {
      loop.inFlightReset = null;
    }

    if (!hasSession() || !snapshot) return;
    // 即使已有更新的重置排队，仍先收下本次成功 ACK 的权威 run_id/tick
    const stale = reqResetSeq !== desired.resetSeq || snapshot.scenario !== desired.scenario;
    acceptSnapshot(snapshot, !stale);
    if (stale) return;

    auth.ackedResetSeq = reqResetSeq;
    resetErrors();
    await syncMedia(snapshot, reqResetSeq, reqViewSeq);
  }

  async function runAdvance(syncMode) {
    const reqResetSeq = desired.resetSeq;
    const reqViewSeq = desired.viewSeq;
    const reqRunId = auth.snap.run_id;
    const reqView = desired.view;
    const expectedTick = auth.snap.tick;
    const asynchronous = auth.snap.asynchronous_mode;
    const neutral = asynchronous ? desired.paused || document.hidden : syncMode && (desired.paused || !hasFrame());
    const payload = { view: reqView, run_id: reqRunId };
    if (auth.snap.capabilities?.manual_control !== false) {
      payload.control = neutral
        ? { steering_rad: 0, throttle: 0, brake: 0, ...(desired.gear === "reverse" ? { gear: "reverse" } : {}) }
        : stepControlState();
    }
    if (asynchronous) {
      payload.paused = shouldPauseAsync();
    } else {
      // 在 50 ms 会话中，换视角时推进到下一次相机交付。
      const steps = auth.snap.synchronous_mode
        ? 1
        : syncMode
          ? expectedTick % 2 === 1
            ? 2
            : 1
          : clamp(Math.round(loop.emaRttMs / 55), 1, 4);
      Object.assign(payload, { steps, expected_tick: expectedTick });
      if (steps > 1) payload.observations = "latest";
    }

    const t0 = performance.now();
    const res = await execSessionPost(asynchronous ? "/control" : "/advance", payload, 15000, reqResetSeq);
    if (res.aborted) return;

    if (res.ok) {
      loop.emaRttMs = loop.emaRttMs * 0.7 + (performance.now() - t0) * 0.3;
      resetErrors();
      const snapshot = res.snap;
      if (reqResetSeq !== desired.resetSeq || !snapshot) return;
      if (snapshot.session_id && snapshot.session_id !== auth.snap.session_id) return;
      if (snapshot.run_id && snapshot.run_id !== reqRunId) return;
      if (!acceptSnapshot(snapshot)) return;
      await syncMedia(res.snap, reqResetSeq, reqViewSeq);
      if (reqResetSeq === desired.resetSeq) noteSyncProgress(syncMode);
      return;
    }

    if (res.stale) return;
    if (res.syncErr) {
      await failAdvance("同步会话失败", res.syncErr, 400);
      return;
    }

    const latest = res.latest;
    if (!latest) return;
    const progressed =
      latest.tick !== expectedTick || (latest.run_id && latest.run_id !== reqRunId) || isSnapTerminal(latest);

    // 先以服务端权威快照更新状态，再决定是否继续；绝不重放旧踏板控制
    acceptSnapshot(latest);
    await syncMedia(latest, reqResetSeq, reqViewSeq);
    if (reqResetSeq !== desired.resetSeq) return;

    if (res.err.status === 409) {
      if (progressed) {
        resetErrors();
        noteSyncProgress(syncMode);
        return;
      }
      if (++loop.conflicts >= MAX_ERRORS) {
        haltLoop(`状态同步冲突（当前 Tick ${auth.snap.tick}）`, "状态冲突中断", "继续重试", retryAfterError);
      } else {
        await sleep(200);
      }
      return;
    }

    if (progressed && (!needsSync() || isTerminal())) return resetErrors();
    noteSyncProgress(syncMode);
    await failAdvance("推进失败", res.err, progressed ? 120 : 400);
  }

  function noteSyncProgress(syncMode) {
    if (!syncMode || !needsSync() || ++loop.syncAttempts < MAX_SYNC_STEPS) return;
    loop.syncExhausted = true;
    if (!hasFrame() && !loop.halted && !needsReset()) {
      setPlaceholder("等待首帧相机画面", "会话已建立但暂未收到 camera.url，系统将继续在后台推进，或可尝试重置场景。", {
        actionLabel: "重置会话",
        onAction: () => requestReset(desired.scenario, desired.view, true),
      });
    } else if (desired.paused) {
      setFeedback(
        "warn",
        `暂停切换视角未收到目标画面（${VIEW_LABELS[desired.view] || desired.view}），可点击视角按钮重试或继续推进。`,
      );
    }
  }

  function nextTask() {
    if (loop.taskAction && hasSession()) return "taskAction";
    if (loop.halted) return null;
    if (!hasSession()) return "bootstrap";
    if (needsReset()) return "reset";
    if (auth.snap.asynchronous_mode) {
      if (isTerminal()) return null;
      return !shouldPauseAsync() || !auth.snap.paused ? "drive" : null;
    }
    if (needsSync()) return "sync";
    if (!desired.paused && !document.hidden && !isTerminal()) return "drive";
    return null;
  }

  async function commandLoop() {
    if (loop.running) return;
    loop.running = true;
    try {
      for (;;) {
        const task = nextTask();
        if (!task) break;
        if (task === "taskAction") await runTaskAction();
        else if (task === "bootstrap") await runBootstrap();
        else if (task === "reset") await runReset();
        else if (task === "sync") await runAdvance(true);
        else {
          const stepStart = performance.now();
          await runAdvance(false);
          if (nextTask() !== "drive") continue;
          const targetMs =
            auth.snap.synchronous_mode || auth.snap.asynchronous_mode
              ? auth.snap.fixed_delta_seconds * 1000
              : clamp(Math.round(loop.emaRttMs / 55), 1, 4) * (TICK_SECONDS * 1000);
          const elapsed = performance.now() - stepStart;
          if (elapsed < targetMs) await sleep(targetMs - elapsed);
        }
      }
    } finally {
      loop.running = false;
      if (nextTask()) wakeLoop();
      else {
        for (const resolve of idle) resolve();
        idle.clear();
      }
    }
  }

  function requestReset(nextScenario, nextView, force = false) {
    const targetScenario = nextScenario || desired.scenario;
    const targetView = nextView || desired.view;
    desired.scenario = targetScenario;
    autoStartEditor = false;
    desired.view = targetView;
    desired.taskStarted = false;
    desired.paused = true;
    desired.pauseBannerText = "";
    desired.gear = "forward";
    loop.syncAttempts = 0;
    loop.syncExhausted = false;
    resetErrors();

    const sameInFlight =
      !force && loop.inFlightReset?.scenario === targetScenario && loop.inFlightReset?.view === targetView;
    if (sameInFlight) {
      desired.resetSeq = loop.inFlightReset.seq;
    } else {
      desired.resetSeq += 1;
      desired.viewSeq += 1;
    }
    projectUI();
    wakeLoop();
  }

  function requestView(nextView) {
    if (auth.snap?.recording?.status === "recording" || loop.taskAction?.action === "recording") return;
    if (nextView === desired.view && (shown.view === nextView || !loop.syncExhausted || needsReset() || !hasFrame()))
      return;
    if (isTerminal()) return setFeedback("warn", "当前运行已终止，请点击“重置”后再切换视角。");
    desired.view = nextView;
    desired.viewSeq += 1;
    loop.syncAttempts = 0;
    loop.syncExhausted = false;
    resetErrors();
    projectUI();
    wakeLoop();
  }

  function startTask() {
    if (!hasSession() || !hasFrame() || isTerminal() || needsReset() || loop.inFlightReset) return;
    clearAllInputs();
    desired.taskStarted = true;
    desired.paused = false;
    shown.fpsStamps = [];
    projectUI();
    wakeLoop();
  }

  function togglePause() {
    if (!hasSession() || !desired.taskStarted || isTerminal()) return;
    desired.paused = !desired.paused;
    if (desired.paused) clearAllInputs();
    pendingKeyActions.clear();
    desired.pauseBannerText = "";
    if (!desired.paused) {
      shown.fpsStamps = [];
      loop.syncAttempts = 0;
      loop.syncExhausted = false;
    }
    projectUI();
    wakeLoop();
  }

  function toggleGear() {
    if (
      !hasSession() ||
      !desired.taskStarted ||
      isTerminal() ||
      !auth.snap.capabilities?.reverse ||
      auth.snap.capabilities?.manual_control === false
    )
      return;
    clearAllInputs();
    desired.gear = desired.gear === "reverse" ? "forward" : "reverse";
    projectUI();
    wakeLoop();
  }

  function pollRecording() {
    if (loop.savePoll !== null) return;
    const { session_id: sessionId, recording } = auth.snap;
    loop.savePoll = setTimeout(async () => {
      try {
        if (auth.snap?.session_id !== sessionId || auth.snap.recording?.id !== recording.id) return;
        const response = await requestSession();
        if (
          auth.snap?.session_id === sessionId &&
          auth.snap.recording?.id === recording.id &&
          response.recording?.id === recording.id
        )
          auth.snap.recording = response.recording;
      } catch {
        // A temporary connection error must not turn an active save into a failed one.
      } finally {
        loop.savePoll = null;
        projectUI();
      }
    }, 350);
  }

  function queueTaskAction(action) {
    if (!hasSession() || isTerminal() || !auth.snap.capabilities?.recording || loop.taskAction) return;
    if (action === "finish" ? !desired.taskStarted : el("start-with-recording").disabled) return;
    loop.taskAction = { action, runId: auth.snap.run_id, view: desired.view };
    projectUI();
    wakeLoop();
  }

  async function runTaskAction() {
    const { action, runId, view } = loop.taskAction;
    try {
      const body = { run_id: runId };
      if (action === "recording") body.view = view;
      const snapshot = await requestSession(`/${action}`, body);
      acceptSnapshot(snapshot);
      if (action === "recording" && snapshot.recording?.status === "recording" && !needsReset()) startTask();
    } catch (error) {
      const latest = await requestSession().catch(() => null);
      if (latest) acceptSnapshot(latest);
      if (
        latest?.run_id === runId &&
        action === "recording" &&
        latest.recording?.status === "recording" &&
        !needsReset()
      ) {
        startTask();
      } else if (action !== "finish" || !latest?.status?.terminal) {
        setFeedback("warn", `任务操作未确认：${formatError(error)}`);
      }
    } finally {
      loop.taskAction = null;
      projectUI();
    }
  }

  async function exportTraceJson() {
    if (!hasSession()) return;
    const btn = el("btn-trace");
    const label = btn.querySelector("span");
    const prevText = label.textContent;
    btn.disabled = true;
    label.textContent = "导出中...";
    try {
      const { session_id, run_id } = auth.snap;
      const data = await requestSession("/trace?run_id=" + encodeURIComponent(run_id), null, 20000);
      if (data.session_id !== session_id || data.run_id !== run_id) throw new Error("运行已切换，请重试导出。");
      const blobUrl = URL.createObjectURL(
        new Blob([JSON.stringify(data, null, 2)], { type: "application/json;charset=utf-8" }),
      );
      const link = document.createElement("a");
      link.href = blobUrl;
      link.download = `roadworld-trace-${session_id}-${run_id}.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
      setFeedback("neutral", `已导出当前运行的轨迹（${data.physics_samples.length} 个物理样本）。`);
    } catch (err) {
      setFeedback("error", `导出轨迹失败: ${formatError(err)}`);
    } finally {
      label.textContent = prevText;
      projectUI();
    }
  }

  function bindEvents() {
    const mode = el("simulation-mode");
    mode.value = ["sync", "async"].includes(simulationMode) ? simulationMode : "";
    mode.addEventListener("change", () => {
      const url = new URL(location.href);
      if (mode.value) url.searchParams.set("mode", mode.value);
      else url.searchParams.delete("mode");
      url.searchParams.set("view", desired.view);
      if (!["editor", "cutin", "traffic"].includes(desired.scenario)) url.searchParams.delete("scenario");
      location.assign(url);
    });
    const onClick = (btn, fn) =>
      btn.addEventListener("click", () => {
        btn.blur();
        fn(btn);
      });
    const warnPaused = (via) => {
      if (desired.paused && !isTerminal()) {
        desired.pauseBannerText = `当前处于暂停状态，${via}点击“继续”即可驾驶`;
        projectUI();
      }
    };

    for (const [buttons, attr, handler] of [
      [
        scenarioButtons,
        "scenario",
        (s) => {
          const menu = el("scenario-menu");
          menu.open = false;
          menu.querySelector("summary").focus();
          if (s !== desired.scenario) requestReset(s, desired.view);
        },
      ],
      [viewButtons, "view", requestView],
    ]) {
      for (const btn of buttons) onClick(btn, () => btn.dataset[attr] && handler(btn.dataset[attr]));
    }
    for (const [id, fn] of [
      ["btn-pause", togglePause],
      ["btn-reset", () => requestReset(desired.scenario, desired.view)],
      ["btn-trace", () => void exportTraceJson()],
      [
        "start-without-recording",
        () => {
          el("task-start-menu").open = false;
          startTask();
        },
      ],
      [
        "start-with-recording",
        () => {
          el("task-start-menu").open = false;
          queueTaskAction("recording");
        },
      ],
      ["btn-finish", () => queueTaskAction("finish")],
      [
        "btn-touch-toggle",
        () => {
          desired.touchVisible = !desired.touchVisible;
          projectUI();
        },
      ],
    ]) {
      onClick(el(id), fn);
    }
    for (const menu of [el("scenario-menu"), el("task-start-menu")]) {
      const trigger = menu.querySelector("summary");
      trigger.addEventListener("click", (event) => {
        if (trigger.getAttribute("aria-disabled") === "true") event.preventDefault();
      });
      document.addEventListener("click", (event) => {
        if (menu.open && !menu.contains(event.target)) menu.open = false;
      });
      menu.addEventListener("keydown", (event) => {
        if (event.code === "Escape" && menu.open) {
          menu.open = false;
          trigger.focus();
        }
      });
    }
    function lidar(show) {
      desired.lidarDismissed = !show;
      if (auth.snap) showLidar(auth.snap);
      projectUI();
    }
    el("btn-lidar-close").onclick = () => lidar(false);
    el("btn-lidar").onclick = () => lidar(desired.lidarDismissed);
    onClick(el("gear-indicator"), toggleGear);
    onClick(el("btn-fit"), (btn) => {
      btn.setAttribute("aria-pressed", String(document.body.classList.toggle("full-frame")));
      positionFeed();
    });
    const full = el("full");
    full.hidden = !document.fullscreenEnabled;
    full.onclick = () =>
      document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
    document.addEventListener(
      "fullscreenchange",
      () => (full.innerHTML = RW.icon(document.fullscreenElement ? "exit" : "expand")),
    );
    const pause = () => {
      clearAllInputs();
      if (desired.taskStarted && !desired.paused && !isTerminal()) togglePause();
      return loop.running ? new Promise((resolve) => idle.add(resolve)) : Promise.resolve();
    };
    el("btn-fork").onclick = async () => {
      const button = el("btn-fork");
      button.disabled = true;
      try {
        await pause();
        const s = auth.snap;
        if (!s || !desired.paused || isTerminal() || (s.asynchronous_mode && !s.paused)) return;
        // The child takes an immutable copy on the server. Keep this paused
        // driving session in its own tab and omit session IDs from HTTP URLs.
        const location = RW.url("/futures.html", world) + "#live=" + [s.session_id, s.run_id, s.tick].join(",");
        window.open(location, "_blank", "noopener");
      } finally {
        button.disabled = false;
      }
    };
    RW.mountSessionSpace({
      pause,
      latest: () => auth.snap,
      trace: (id) => requestSession("/trace?run_id=" + encodeURIComponent(id), null, 20000),
    });
    el("info").onclick = () => {
      pause();
      RW.frameInfo(el("frame-info"), shown.coverage, shown.camera);
      el("settings").showModal();
    };
    el("settings").querySelector(".close").onclick = () => el("settings").close();
    el("scenario-menu").addEventListener("toggle", () => {
      if (el("scenario-menu").open) pause();
    });

    const KEY_ACTIONS = {
      Space: togglePause,
      KeyG: toggleGear,
      KeyR: () => requestReset(desired.scenario, desired.view),
      KeyV: () => {
        const views = viewButtons.map(button => button.dataset.view);
        requestView(views[(views.indexOf(desired.view)+1)%views.length]);
      },
    };
    window.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || el("settings").open || !el("session-space").hidden) return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.code in CONTROL_KEYS) {
        if (auth.snap?.capabilities?.manual_control === false) return;
        e.preventDefault();
        if (!pressedKeys.has(e.code)) {
          pressedKeys.add(e.code);
          // 保留短于控制采样间隔的点按，直至下一条控制指令。
          if (desired.taskStarted && !desired.paused && !isTerminal()) pendingKeyActions.add(CONTROL_KEYS[e.code]);
          renderControlMeters();
          warnPaused("按 Space 或");
        }
      } else if (e.code in KEY_ACTIONS) {
        e.preventDefault();
        if (!e.repeat) KEY_ACTIONS[e.code]();
      }
    });
    window.addEventListener("keyup", (e) => {
      if (e.code in CONTROL_KEYS && pressedKeys.delete(e.code)) renderControlMeters();
    });

    for (const pad of drivePads) {
      const action = pad.dataset.control;
      pad.addEventListener("contextmenu", (e) => e.preventDefault());
      pad.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        try {
          pad.setPointerCapture?.(e.pointerId);
        } catch {}
        activePointers.set(e.pointerId, action);
        renderControlMeters();
        warnPaused("");
      });
      const release = (e) => activePointers.delete(e.pointerId) && renderControlMeters();
      for (const evt of ["pointerup", "pointercancel", "lostpointercapture"]) pad.addEventListener(evt, release);
    }

    window.addEventListener("blur", clearAllInputs);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) clearAllInputs();
      else shown.fpsStamps = [];
      wakeLoop();
    });
    window.addEventListener("pagehide", () => {
      const snapshot = auth.snap;
      if (!snapshot?.asynchronous_mode || snapshot.paused) return;
      const url = `/api/sessions/${encodeURIComponent(snapshot.session_id)}/control`;
      const body = JSON.stringify({
        run_id: snapshot.run_id,
        paused: true,
        ...(snapshot.capabilities?.manual_control === false ? {} : { control: {} }),
      });
      fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body, keepalive: true }).catch(
        () => {},
      );
    });
  }

  async function init() {
    world = await RW.selected();
    el("world-name").textContent = RW.friendly(world);
    document.title = RW.friendly(world) + " · 驾驶";
    for (const link of qAll("a[data-world]")) link.href = RW.url(link.getAttribute("href"), world);
    map = RW.mountInset(el("mapmini"), world);
    const scenario = query.get("scenario");
    el("traffic-link").hidden = !world.traffic;
    if (scenario === "editor" || scenario === "cutin" || scenario === "traffic") {
      const data =
        sessionStorage.getItem(RW.scope(world) + "." + scenario) ||
        (!query.has("world") && scenario === "editor" ? sessionStorage.getItem("roadworld.editorScenario") : null);
      if (!data) throw new Error("未找到当前道路版本的场景，请从场景编排重新进入。");
      const doc = JSON.parse(data);
      if (scenario === "editor") editorScenario = doc;
      else if (scenario === "traffic") trafficScenario = doc;
      else cutinScenario = doc;
      desired.scenario = scenario;
      SCENARIO_LABELS[scenario] = doc.name || SCENARIO_LABELS[scenario];
      const option = document.querySelector('[data-scenario="' + scenario + '"]');
      option.hidden = false;
      option.textContent = SCENARIO_LABELS[scenario];
      el("editor-link").href = RW.url("/scenario-editor/", world, { scene: scenario === "editor" ? "brake" : "cutin" });
      if (scenario === "traffic") el("editor-link").href = RW.url("/traffic.html", world);
      autoStartEditor = true;
    }
    if(world.district){
      // An optional browser redraw never replaces a sensor observation.
      let disposed=false;
      addEventListener("pagehide",event=>{
        if(!event.persisted){disposed=true;streetFeed?.close();}
      });
      import("/preview/viewer.bundle.js").then(bundle=>bundle.loadStreetFeed(world,trafficScenario))
        .then(feed=>{
          if(disposed){feed.close();return;}
          streetFeed=feed;
          const img=el("camera-slot").firstElementChild;
          if(img && auth.snap)feed.present(auth.snap,img);
        })
        .catch(()=>{if(!disposed)setFeedback("warn","无法加载三维街景，正在显示仿真相机原帧。");});
    }
    projectUI();
    renderControlMeters();
    bindEvents();
    wakeLoop();
  }
  init().catch((error) => {
    setPlaceholder("未能开始驾驶", error.message);
    el("reselect").hidden = false;
  });
})();
