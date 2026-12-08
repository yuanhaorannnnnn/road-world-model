(() => {
  "use strict";

  const TICK_SECONDS = 0.05;
  const query = new URLSearchParams(location.search);
  const simulationMode = query.get("mode");
  let editorScenario = null;
  if (query.get("scenario") === "editor") {
    try { editorScenario = JSON.parse(sessionStorage.getItem("roadworld.editorScenario")); }
    catch { editorScenario = null; }
  }
  let autoStartEditor = Boolean(editorScenario);
  const MAX_STEER_RAD = 0.5;
  const FPS_WINDOW_MS = 1500;
  const MAX_ERRORS = 3;
  const MAX_SYNC_STEPS = 4;

  const SCENARIO_LABELS = { straight: "直行道路", collision: "碰撞测试", editor: editorScenario?.name || "编辑场景" };
  const VIEW_LABELS = { chase: "车后跟拍", cockpit: "车载前向" };
  const CONTROL_KEYS = {
    KeyW: "throttle", ArrowUp: "throttle",
    KeyS: "brake", ArrowDown: "brake",
    KeyA: "left", ArrowLeft: "left",
    KeyD: "right", ArrowRight: "right",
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
    physics_failure: { pill: ["error", "物理异常终止"], tone: "danger", prefix: "物理引擎异常终止（physics_failure" },
    controller_failure: { pill: ["error", "驾驶算法异常终止"], tone: "danger", prefix: "驾驶算法异常终止（controller_failure" },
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
    scenario: editorScenario ? "editor" : "straight",
    view: "cockpit",
    gear: "forward",
    paused: true,
    taskStarted: false,
    resetSeq: 0,
    viewSeq: 0,
    lidarDismissed: false,
    touchVisible: isCoarsePointer,
    pauseBannerText: "",
  };

  // 单一权威快照态（auth）与已解码展示态（shown）
  const auth = { snap: null, ackedResetSeq: 0, seenCollisions: new Set(), collisionCount: 0 };
  const shown = { runId: "", tick: -1, view: null, fpsStamps: [] };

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
    hasSession() && !isTerminal() && !loop.syncExhausted &&
    (!hasFrame() || shown.view !== desired.view || auth.snap.view !== desired.view);

  const shouldPauseAsync = () => document.hidden || (desired.paused && (desired.taskStarted || !needsSync()));

  const formatError = (err) =>
    !err ? "未知错误" : err.name === "AbortError" ? "请求超时，后端响应较慢" : err.message || String(err);

  const resetErrors = () => { loop.errors = 0; loop.conflicts = 0; loop.halted = false; };

  async function fetchJson(url, body = null, timeoutMs = 15000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const opts = { method: body !== null ? "POST" : "GET", signal: controller.signal, headers: { "Content-Type": "application/json" } };
      if (body !== null) opts.body = JSON.stringify(body);
      const resp = await fetch(url, opts);
      const text = await resp.text();
      let data = null;
      try { data = text ? JSON.parse(text) : null; } catch {}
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

  const sleep = (ms) => new Promise((resolve) => {
    const done = () => { clearTimeout(timer); loop.wakeSleep = null; resolve(); };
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
    btn.onclick = ok ? () => { btn.blur(); onAction(); } : null;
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
    if (loop.waitTimer) { clearInterval(loop.waitTimer); loop.waitTimer = null; }
  }

  function setPlaceholder(title, detail, { elapsed = false, actionLabel = null, onAction = null } = {}) {
    el("stage-placeholder").hidden = false;
    el("placeholder-title").textContent = title;
    if (elapsed) {
      if (!loop.waitStartedAt) loop.waitStartedAt = performance.now();
      const update = () => {
        el("placeholder-detail").textContent = `${detail}（已等待 ${((performance.now() - loop.waitStartedAt) / 1000).toFixed(1)} s）`;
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
      const ready = Boolean(status[key]);
      item.dataset.ok = String(ready);
      item.textContent = `${label}: ${ready ? "就绪" : "未就绪"}`;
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
    else if (Math.sign(steer) !== dir) steer = dir * 0.25; // 首次按下立即给出明显转向响应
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
    return { ...loop.control, steering_rad: Number(loop.control.steering_rad.toFixed(4)),
      ...(desired.gear === "reverse" ? { gear: "reverse" } : {}) };
  }

  function renderControlMeters() {
    const { steering_rad: steer, throttle, brake } = loop.control;
    const steerPct = `${(clamp(Math.abs(steer) / MAX_STEER_RAD, 0, 1) * 50).toFixed(1)}%`;
    el("steer-fill-left").style.width = steer > 0.005 ? steerPct : "0%";
    el("steer-fill-right").style.width = steer < -0.005 ? steerPct : "0%";
    el("steer-value").textContent =
      steer > 0.005 ? `+${steer.toFixed(2)} rad 左` : steer < -0.005 ? `${steer.toFixed(2)} rad 右` : "0.00 rad";
    for (const [name, val] of [["throttle", throttle], ["brake", brake]]) {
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
      setFeedback("collision", `实车底盘碰撞反馈已触发${tLabel}，可点击“重置”再次试撞。`);
    } else {
      el("collision-badge").dataset.state = "clear";
      el("collision-text").textContent = "底盘未碰撞";
    }
  }

  function clearDisplayedRun() {
    shown.runId = "";
    shown.tick = -1;
    shown.view = null;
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
    for (const [buttons, key, current] of [[scenarioButtons, "scenario", desired.scenario], [viewButtons, "view", desired.view]]) {
      for (const btn of buttons) {
        const active = btn.dataset[key] === current;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", String(active));
      }
    }
    el("hud-scenario").textContent = SCENARIO_LABELS[desired.scenario] || desired.scenario;
    el("hud-view").textContent = shown.view ? VIEW_LABELS[shown.view] || shown.view : "—";
    const manual = auth.snap?.capabilities?.manual_control !== false;
    el("scenario-hint").textContent = !manual ?
      (auth.snap.control_source === "external" ? "外部进程通过会话 API 提交控制。" : "当前由配置的驾驶算法控制车辆。") :
      desired.scenario === "editor"
        ? "前车按场景脚本制动。你可以驾驶自车，结束后查看判据和导出轨迹。"
        : desired.scenario === "collision"
        ? "碰撞测试就绪：按住 W / ↑（或触屏“油门”）加速前冲，撞击前方目标后触发真实底盘碰撞反馈。"
        : "当前为直行道路场景：W/↑ 加速、S/↓ 制动、A/D 转向；可在「场景」菜单切换碰撞测试。";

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
    gearIndicator.textContent = reverseWanted === reverseActual ? (reverseActual ? "R 倒车" : "D 前进")
      : (reverseWanted ? "换 R 中" : "换 D 中");

    const saving = recording?.status === "saving";
    el("simulation-mode").disabled = recordingActive || saving || Boolean(loop.taskAction);
    const start = el("btn-start-task");
    el("task-start-menu").hidden = desired.taskStarted;
    const startDisabled = !active || !hasFrame() || terminal || needsReset() ||
      Boolean(loop.inFlightReset || loop.taskAction);
    start.setAttribute("aria-disabled", String(startDisabled));
    el("start-without-recording").disabled = startDisabled;
    el("start-with-recording").disabled = startDisabled || saving || !auth.snap?.capabilities?.recording;
    el("start-camera-label").textContent = saving ? "上次录制正在保存" : VIEW_LABELS[desired.view];
    const taskControlsDisabled = !active || !desired.taskStarted || terminal ||
      !auth.snap?.capabilities?.recording || Boolean(loop.taskAction);
    el("btn-finish").disabled = taskControlsDisabled;
    el("btn-finish").hidden = !desired.taskStarted || terminal;
    el("btn-finish-label").textContent = recordingActive ? "结束并保存" : "结束任务";
    const saved = recording?.status === "saved";
    const download = el("recording-download");
    download.hidden = !saved;
    if (saved) download.href = recording.download_url;
    else download.removeAttribute("href");
    const summary = el("recording-status");
    summary.hidden = !recording;
    const previous = recording && recording.run_id !== auth.snap.run_id ? "上次录制 · " : "";
    const incomplete = recording?.reason === "write_queue_full" ? "写入跟不上，录制未完整保存" : "录制未完整保存";
    summary.textContent = !recording ? "" : recordingActive ? `正在录制 ${VIEW_LABELS[recording.view]}`
      : saving ? `${previous}正在保存相机数据…` :
        `${previous}${saved ? "已保存" : incomplete} · ${recording.frame_count} 帧 · ${recording.directory}`;
    if (saving) pollRecording();

    el("btn-pause").disabled = !active || !desired.taskStarted || terminal;
    el("btn-pause").hidden = !desired.taskStarted || terminal;
    el("touch-controls").hidden = !manual || !desired.touchVisible;
    el("btn-touch-toggle").disabled = !manual;
    el("btn-touch-toggle").setAttribute("aria-pressed", String(desired.touchVisible));
    if (terminal) el("hud-fps").textContent = "已终止";
    else if (!desired.taskStarted) el("hud-fps").textContent = "待开始";
    else if (desired.paused) el("hud-fps").textContent = "已暂停";

    const snap = auth.snap;
    if (!snap) { el("lidar-pip").hidden = true; return; }

    const tick = typeof snap.tick === "number" ? snap.tick : 0;
    const timeVal = typeof snap.time_s === "number" ? snap.time_s : tick * (snap.fixed_delta_seconds ?? TICK_SECONDS);
    el("hud-tick").textContent = `Tick ${tick}`;
    el("hud-time").textContent = `${timeVal.toFixed(2)} s`;

    const speedMs = extractSpeedMs(snap.vehicle);
    const kmh = speedMs !== null ? speedMs * 3.6 : null;
    el("speed-kmh").textContent = kmh === null ? "—" : Math.abs(kmh) < 0.05 ? "0.0" : kmh.toFixed(1);
    el("speed-ms").textContent = speedMs === null ? "— m/s" : `${speedMs.toFixed(2)} m/s`;
    const yaw = snap.vehicle?.yaw;
    el("yaw-readout").textContent =
      typeof yaw === "number" && Number.isFinite(yaw) ? `航向 ${((yaw * 180) / Math.PI).toFixed(1)}°` : "航向 —";

    if (loop.halted || loop.inFlightReset) return;
    const snapStatus = snap.status || {};
    if (terminal) {
      const reason = snapStatus.terminal || null;
      const meta = TERMINAL_META[reason];
      const [pillTone, pillText] = reason === "scenario_complete" ? ["ready", "场景已完成"] : meta ? meta.pill : [snapStatus.error ? "error" : "warn", snapStatus.error ? "引擎异常终止" : "运行已终止"];
      setPill(pillTone, pillText);
      const t = timeVal.toFixed(2);
      const result = snap.scenario_result;
      const scenarioSummary = result ? [
        reason === "scenario_complete" ? "场景执行完成" : `场景结束（${reason}）`,
        result.collision ? "与前车碰撞" : "未与前车碰撞",
        result.min_center_distance_m === null ? null : `最小中心距 ${result.min_center_distance_m.toFixed(2)} m`,
        result.brake_time_s === null ? null : `制动触发 ${result.brake_time_s.toFixed(2)} s`,
        result.stop_position_m ? `刹停 X=${result.stop_position_m[0].toFixed(2)} m` : null,
      ].filter(Boolean).join(" · ") : null;
      const msg = scenarioSummary || (
        reason === "task_finished"
          ? `任务已结束（t=${t}s）`
          : reason === "outside_contact_domain"
          ? `车辆已驶出有效路面接触域，本次运行已终止（t=${t}s）`
          : reason
          ? `${meta ? meta.prefix : `运行已终止（${reason}`}${snapStatus.error ? `）：${snapStatus.error}` : `，t=${t}s）`}`
          : snapStatus.error ? `仿真引擎已停止：${snapStatus.error}` : `当前运行已停止（t=${t}s）`);
      setBanner(reason === "scenario_complete" ? (result?.collision ? "warn" : "info") : meta ? meta.tone : snapStatus.error ? "danger" : "warn", msg, "重置场景", () => requestReset(desired.scenario, desired.view, true));
      return;
    }

    setPill("ready", "后端就绪");
    if (!desired.taskStarted) setBanner(null, "");
    else if (desired.paused) setBanner("warn", desired.pauseBannerText || "仿真已暂停，按 Space 或点击“继续”恢复推进");
    else if (!snapStatus.error) setBanner(null, "");
  }

  function showLidar(snapshot) {
    const lidarUrl = snapshot.observations?.lidar?.url;
    el("lidar-pip").hidden = !lidarUrl || desired.lidarDismissed;
    if (lidarUrl && !desired.lidarDismissed) {
      const slot = el("lidar-slot");
      const img = slot.firstElementChild || slot.appendChild(Object.assign(document.createElement("img"), { alt: "几何扫描 LiDAR 观测预览" }));
      if (img.dataset.srcUrl !== lidarUrl) { img.dataset.srcUrl = lidarUrl; img.src = lidarUrl; }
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
      snapshot.run_id && curSnap?.run_id && snapshot.run_id === curSnap.run_id &&
      typeof snapshot.tick === "number" && typeof curSnap.tick === "number" && snapshot.tick < curSnap.tick
    ) {
      return false;
    }
    if (snapshot.run_id && snapshot.run_id !== curSnap?.run_id) {
      auth.seenCollisions.clear();
      auth.collisionCount = 0;
    }
    const priorRecording = curSnap?.recording;
    if (priorRecording && snapshot.recording?.id === priorRecording.id &&
      ["saved", "failed"].includes(priorRecording.status) && snapshot.recording.status === "saving") {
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
      if (!auth.seenCollisions.has(key)) { auth.seenCollisions.add(key); newCollisions.push(ev); }
    }
    if (newCollisions.length > 0) {
      const latest = newCollisions[newCollisions.length - 1];
      auth.collisionCount += newCollisions.length;
      const fallbackT = typeof snapshot.time_s === "number" ? snapshot.time_s :
        (snapshot.tick || 0) * (snapshot.fixed_delta_seconds ?? TICK_SECONDS);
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
      img.onload = async () => { if (typeof img.decode === "function") await img.decode().catch(() => {}); done(resolve, img); };
      img.onerror = () => done(reject, new Error(`图像加载失败: ${url}`));
      img.src = url;
    });
  }

  async function syncMedia(snapshot, reqResetSeq, reqViewSeq) {
    const cam = snapshot.observations?.camera;
    const camView = cam?.view || snapshot.view || desired.view;
    const isInvalidView = () =>
      (reqViewSeq !== desired.viewSeq || camView !== desired.view) && !(isTerminal() && !hasFrame());

    if (cam?.url && !isInvalidView()) {
      const currentImg = el("camera-slot").firstElementChild;
      if (currentImg && currentImg.dataset.srcUrl === cam.url && hasFrame()) {
        shown.view = camView;
      } else {
        let img = null;
        try { img = await preloadImage(cam.url); }
        catch (err) { if (reqResetSeq === desired.resetSeq) setFeedback("warn", formatError(err)); }
        if (
          img && reqResetSeq === desired.resetSeq && !needsReset() && !isInvalidView() &&
          (!snapshot.run_id || snapshot.run_id === auth.snap?.run_id) &&
          !(snapshot.run_id === shown.runId && typeof snapshot.tick === "number" && snapshot.tick < shown.tick)
        ) {
          img.className = "camera-feed";
          img.alt = "仿真相机驾驶画面";
          img.dataset.srcUrl = cam.url;
          el("camera-slot").replaceChildren(img);
          el("camera-slot").hidden = false;
          el("stage-placeholder").hidden = true;
          stopWaitElapsed();
          shown.runId = snapshot.run_id || auth.snap?.run_id || "";
          shown.tick = typeof snapshot.tick === "number" ? snapshot.tick : 0;
          shown.view = camView;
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
    if (autoStartEditor && snapshot.scenario === "editor" && hasFrame() && !isTerminal()) {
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
      if (err.status === 404) { loseSession(err); await sleep(600); return { aborted: true }; }
      try {
        const latest = await requestSession();
        return { ok: false, err, latest, stale: reqResetSeq !== desired.resetSeq };
      } catch (syncErr) {
        if (path === "/advance" && reqResetSeq !== desired.resetSeq) return { aborted: true };
        if (syncErr.status === 404) { loseSession(syncErr); await sleep(600); return { aborted: true }; }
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
      setPlaceholder(title, detail, { actionLabel: btnLabel, onAction: () => { loop.halted = false; wakeLoop(); } });
      if (fbText) setFeedback(fbTone, fbText);
      if (delayMs > 0) await sleep(delayMs);
      else loop.halted = true;
    };

    if (!loop.waitStartedAt) setPlaceholder("正在检测后端服务", "请求 /api/status 检查场景与渲染引擎状态", { elapsed: true });
    else setActionBtn(el("btn-retry-init"), null, null);

    let status;
    try { status = await fetchJson("/api/status"); }
    catch (err) {
      const msg = formatError(err);
      renderSubsystems(null);
      return failBoot("error", "后端未连通", "无法连接仿真后端",
        `/api/status 请求失败：${msg}。系统将自动重检，也可手动重试。`, "立即重检", "error", `后端状态检查失败: ${msg}`, 2500);
    }

    renderSubsystems(status);
    if (!status?.ready) {
      return failBoot("pending", "等待后端场景就绪", "后端暂无可用场景或正在初始化",
        status?.error || "道路、物理引擎或相机尚未全部就绪，系统正自动等待后端准备完成。",
        "立即重检", "warn", status?.error ? `后端状态提示: ${status.error}` : null, 2000);
    }

    const renderer = status.camera?.provider === "streetcrafter" ? "StreetCrafter" : status.camera?.backend || "相机";
    const simulator = status.physics?.backend || "物理引擎";
    el("brand-spec").textContent = `${renderer} · 几何 LiDAR 预览`;
    el("provenance-line").textContent = `视觉 ${renderer} · 道路 ${status.road?.id || "实采重建"} · 物理 ${simulator}`;

    const reqResetSeq = desired.resetSeq;
    const reqViewSeq = desired.viewSeq;
    setPlaceholder("正在创建实车驾驶会话", `初始化${SCENARIO_LABELS[desired.scenario]}场景与 ${renderer} 相机`, { elapsed: true });
    setPill("pending", "创建会话中");

    let snapshot;
    const sessionOptions = { scenario: desired.scenario, view: desired.view };
    if (desired.scenario === "editor") sessionOptions.editor = editorScenario;
    if (simulationMode === "sync") sessionOptions.synchronous_mode = true;
    if (simulationMode === "async") sessionOptions.asynchronous_mode = true;
    try { snapshot = await fetchJson("/api/sessions", sessionOptions, 35000); }
    catch (err) {
      const msg = formatError(err);
      return failBoot("error", "会话创建失败", "创建驾驶会话失败", msg, "重试连接", "error", `POST /api/sessions 失败: ${msg}`, 3000);
    }

    if (!snapshot?.session_id) {
      return failBoot("error", "会话响应无效", "后端返回无效会话数据", "POST /api/sessions 未返回 session_id。", "重新连接", null, null, 0);
    }

    setFeedback("neutral", "");
    acceptSnapshot(snapshot);
    if ((snapshot.scenario && snapshot.scenario !== desired.scenario) || (snapshot.view && snapshot.view !== desired.view)) {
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
      const res = await execSessionPost("/reset", { scenario: reqScenario, view: reqView, run_id: baseRunId }, 30000, reqResetSeq);
      if (res.aborted) return;
      if (res.ok) {
        snapshot = res.snap;
      } else {
        if (res.latest) acceptSnapshot(res.latest, false);
        if (res.stale) { resetErrors(); return; }
        const latest = res.latest;
        const resetDone =
          Boolean(latest?.run_id && latest.run_id !== baseRunId) &&
          latest.tick === 0 && latest.scenario === desired.scenario && !isSnapTerminal(latest);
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
      payload.control = neutral ? { steering_rad: 0, throttle: 0, brake: 0,
        ...(desired.gear === "reverse" ? { gear: "reverse" } : {}) } : stepControlState();
    }
    if (asynchronous) {
      payload.paused = shouldPauseAsync();
    } else {
      // 在 50 ms 会话中，换视角时推进到下一次相机交付。
      const steps = auth.snap.synchronous_mode ? 1 :
        syncMode ? (expectedTick % 2 === 1 ? 2 : 1) : clamp(Math.round(loop.emaRttMs / 55), 1, 4);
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
    const progressed = latest.tick !== expectedTick || (latest.run_id && latest.run_id !== reqRunId) || isSnapTerminal(latest);

    // 先以服务端权威快照更新状态，再决定是否继续；绝不重放旧踏板控制
    acceptSnapshot(latest);
    await syncMedia(latest, reqResetSeq, reqViewSeq);
    if (reqResetSeq !== desired.resetSeq) return;

    if (res.err.status === 409) {
      if (progressed) { resetErrors(); noteSyncProgress(syncMode); return; }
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
      setPlaceholder(
        "等待首帧相机画面",
        "会话已建立但暂未收到 camera.url，系统将继续在后台推进，或可尝试重置场景。",
        { actionLabel: "重置会话", onAction: () => requestReset(desired.scenario, desired.view, true) }
      );
    } else if (desired.paused) {
      setFeedback("warn", `暂停切换视角未收到目标画面（${VIEW_LABELS[desired.view] || desired.view}），可点击视角按钮重试或继续推进。`);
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
          const targetMs = (auth.snap.synchronous_mode || auth.snap.asynchronous_mode) ? auth.snap.fixed_delta_seconds * 1000 :
            clamp(Math.round(loop.emaRttMs / 55), 1, 4) * (TICK_SECONDS * 1000);
          const elapsed = performance.now() - stepStart;
          if (elapsed < targetMs) await sleep(targetMs - elapsed);
        }
      }
    } finally {
      loop.running = false;
      if (nextTask()) wakeLoop();
    }
  }

  function requestReset(nextScenario, nextView, force = false) {
    const targetScenario = nextScenario || desired.scenario;
    const targetView = nextView || desired.view;
    desired.scenario = targetScenario;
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
    if (nextView === desired.view && (shown.view === nextView || !loop.syncExhausted || needsReset() || !hasFrame())) return;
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
    if (!hasSession() || !desired.taskStarted || isTerminal() || !auth.snap.capabilities?.reverse ||
      auth.snap.capabilities?.manual_control === false) return;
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
        if (auth.snap?.session_id === sessionId && auth.snap.recording?.id === recording.id &&
          response.recording?.id === recording.id) auth.snap.recording = response.recording;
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
      if (latest?.run_id === runId && action === "recording" &&
        latest.recording?.status === "recording" && !needsReset()) {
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
      const data = await requestSession("/trace", null, 20000);
      const blobUrl = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json;charset=utf-8" }));
      const link = document.createElement("a");
      link.href = blobUrl;
      link.download = `roadworld-trace-${auth.snap.session_id}-tick${auth.snap.tick || 0}.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
      setFeedback("neutral", `已导出真实轨迹 JSON（Tick ${auth.snap.tick || 0}）。`);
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
      location.assign(url);
    });
    const onClick = (btn, fn) => btn.addEventListener("click", () => { btn.blur(); fn(btn); });
    const warnPaused = (via) => {
      if (desired.paused && !isTerminal()) {
        desired.pauseBannerText = `当前处于暂停状态，${via}点击“继续”即可驾驶`;
        projectUI();
      }
    };

    for (const [buttons, attr, handler] of [
      [scenarioButtons, "scenario", (s) => {
        const menu = el("scenario-menu");
        menu.open = false;
        menu.querySelector("summary").focus();
        if (s !== desired.scenario) requestReset(s, desired.view);
      }],
      [viewButtons, "view", requestView],
    ]) {
      for (const btn of buttons) onClick(btn, () => btn.dataset[attr] && handler(btn.dataset[attr]));
    }
    for (const [id, fn] of [
      ["btn-pause", togglePause],
      ["btn-reset", () => requestReset(desired.scenario, desired.view)],
      ["btn-trace", () => void exportTraceJson()],
      ["start-without-recording", () => { el("task-start-menu").open = false; startTask(); }],
      ["start-with-recording", () => { el("task-start-menu").open = false; queueTaskAction("recording"); }],
      ["btn-finish", () => queueTaskAction("finish")],
      ["btn-touch-toggle", () => { desired.touchVisible = !desired.touchVisible; projectUI(); }],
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
    el("btn-lidar-close").addEventListener("click", () => { desired.lidarDismissed = true; el("lidar-pip").hidden = true; });

    const KEY_ACTIONS = {
      Space: togglePause,
      KeyG: toggleGear,
      KeyR: () => requestReset(desired.scenario, desired.view),
      KeyV: () => requestView(desired.view === "chase" ? "cockpit" : "chase"),
    };
    window.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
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
        try { pad.setPointerCapture?.(e.pointerId); } catch {}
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
      const body = JSON.stringify({ run_id: snapshot.run_id, paused: true,
        ...(snapshot.capabilities?.manual_control === false ? {} : { control: {} }) });
      fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body, keepalive: true })
        .catch(() => {});
    });
  }

  projectUI();
  renderControlMeters();
  bindEvents();
  wakeLoop();
})();
