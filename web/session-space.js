RW.controllerName = (key) =>
  ({ manual: "驾驶台", external: "外部进程", "roadworld.scan_example:controller": "几何扫描示例" })[key] ||
  key ||
  "未知";
// Read-only inspection of a paused run. Selecting a physics sample here never
// issues control or advance requests and does not rewind an external controller.
RW.mountSessionSpace = function ({ pause, latest, trace }) {
  const { byId: $, text } = RW;
  const cursor = $("trace-cursor");
  let viewer,
    pending,
    run,
    frames = [],
    generation = 0;
  const toPose = (state) => (state ? [...state.position, ...state.orientation] : null);
  const eventNames = {
    cutin_trigger: "触发切入",
    cutin_complete: "切入完成",
    chassis_collision: "车身接触",
    task_finished: "驾驶结束",
    lead_brake: "前车制动",
    scenario_complete: "场景完成",
    actor_outside_contact_domain: "前车离开接触网格",
    traffic_outside_contact_domain: "交通车下一步缺少路面支撑",
    traffic_outside_route: "交通车下一步超出参考轨迹",
    traffic_route_ambiguous: "交通车的沿路位置不唯一",
    idm_leader: "选定领车",
    idm_release: "不再跟随",
    yield_start: "开始跟驰",
    yield_release: "恢复巡航",
    kinematic_overlap: "运动学车辆重叠",
    outside_contact_domain: "自车离开接触网格",
    lead_outside_contact_domain: "旁车离开接触网格",
    reference_exhausted: "参考轨迹到达终点",
    reference_projection_unavailable: "无法投影到参考轨迹",
  };
  const time = (t) => t.toFixed(2) + " s";
  const xyz = (pose) =>
    pose
      .slice(0, 3)
      .map((n) => n.toFixed(2))
      .join(", ") + " m";
  function commandAt(sample) {
    const root = $("command-data");
    root.replaceChildren();
    const item = (k, v) => root.append(text("dt", k), text("dd", v));
    const code = run.engines.control_source?.provider;
    item("控制来源", RW.controllerName(code));
    item(
      "会话步长 / 执行延迟",
      Math.round(run.control_step_s * 1000) + " / " + Math.round(run.actuator_delay_s * 1000) + " ms",
    );
    // An actuation stamped at t affects the following physics interval.
    const command = run.actuation.findLast(
      (c) => c.result === "applied" && c.effective_time_s != null && c.effective_time_s < sample.t - 1e-8,
    );
    const note = $("input-note");
    if (!command) {
      note.textContent = run.retention.complete ? "当前样本之前尚无生效指令。" : "保留窗口中没有更早的生效指令。";
      return;
    }
    item("发出", time(command.generated_time_s));
    item("生效", time(command.effective_time_s));
    item("油门 / 制动", command.value.throttle.toFixed(2) + " / " + command.value.brake.toFixed(2));
    item("转向", command.value.steering_rad.toFixed(3) + " rad");
    if (command.input_sequences) {
      for (const [id, name] of [
        ["camera", "相机"],
        ["lidar", "几何扫描"],
      ]) {
        const seq = command.input_sequences[id];
        const found = run.observations.find((o) => o.device === id && o.sequence === seq);
        item(
          name,
          seq == null
            ? "尚未送达"
            : "#" + seq + " · " + (found ? time(found.delivery_time_s) + " 送达" : "已移出保留窗口"),
        );
      }
      note.textContent = "列出传给控制器的观测。判断控制器是否依赖某项输入，需要单独的干预实验。";
    } else note.textContent = "该指令作用于选中时刻之前的物理步。未记录观测依赖。";
  }
  function view(space) {
    document.body.classList.toggle("inspecting", space);
    $("stage").hidden = space;
    $("session-space").hidden = !space;
    $("show-drive").setAttribute("aria-pressed", String(!space));
    $("show-space").setAttribute("aria-pressed", String(space));
    $("info").disabled = space;
  }
  function project(anchors) {
    for (const [role, key] of [
      ["ego", "driver"],
      ["npc", "other"],
    ]) {
      const pos = anchors[role];
      $(key).hidden = !pos;
      if (pos) {
        $(key).style.left = pos[0] * 100 + "%";
        $(key).style.top = pos[1] * 100 + "%";
      }
    }
  }
  function seek(i, focus = false) {
    const sample = frames[i];
    if (!sample) return;
    cursor.value = i;
    cursor.setAttribute("aria-valuetext", time(sample.t));
    $("step-prev").disabled = i === 0;
    $("step-next").disabled = i === frames.length - 1;
    $("sample-time").textContent = time(sample.t);
    const metrics = $("sample-data");
    metrics.replaceChildren();
    function item(k, v) {
      metrics.append(text("dt", k), text("dd", v));
    }
    item("自车", xyz(sample.ego));
    if (sample.actors) {
      for (const a of run.create.traffic.actors) item(a.name, xyz(sample.actors[a.id].pose));
    } else if (sample.npc) {
      item($("other").textContent, xyz(sample.npc));
      item("平面中心距", Math.hypot(sample.npc[0] - sample.ego[0], sample.npc[1] - sample.ego[1]).toFixed(2) + " m");
    }
    const history = run.frames.find((f) => Math.abs(f.time_s - sample.t) < 1e-7);
    if (history) item("纵向速度", (history.vehicle.bus.longitudinal_speed_mps * 3.6).toFixed(1) + " km/h");
    const events = run.events.filter((e) => Math.abs(e.time_s - sample.t) < 1e-7);
    if (events.length) item("事件", events.map((e) => eventNames[e.type] || e.type).join(" · "));
    commandAt(sample);
    viewer?.seek(i);
    if (focus) viewer?.home();
  }
  const setNote = (msg) => {
    $("space-status").textContent = msg;
    $("space-status").hidden = !msg;
  };
  async function enter() {
    if (!$("session-space").hidden) return;
    const id = ++generation;
    const snapshot = latest();
    if (!snapshot?.run_id) return;
    view(true);
    frames = [];
    project({});
    $("recenter").disabled = cursor.disabled = $("step-prev").disabled = $("step-next").disabled = true;
    $("sample-data").replaceChildren();
    $("trace-events").replaceChildren();
    $("retention").textContent = "";
    for (const name of ["sample-time", "trace-start", "trace-end"]) $(name).textContent = "—";
    $("inspect-title").textContent = $("hud-scenario").textContent;
    $("return-drive").hidden = true;
    $("drive-viewport").style.visibility = "hidden";
    setNote("正在同步本次驾驶轨迹…");
    try {
      await pause();
      if (generation !== id) return;
      const snap = latest();
      if (!snap || snap.run_id !== snapshot.run_id || (snap.asynchronous_mode && !snap.paused && !snap.status.terminal))
        throw new Error("会话尚未稳定，请返回驾驶后重试。");
      $("inspect-state").textContent = snap.status.terminal ? "本次驾驶已结束" : "驾驶已暂停";
      $("other").textContent = snap.scenario === "cutin" ? "旁车" : "前车";
      const img = $("camera-slot").querySelector("img");
      if (img && img.dataset.run === snap.run_id) {
        $("return-drive").querySelector("img").src = img.currentSrc;
        $("return-drive").hidden = false;
        $("latest-view").textContent = "最近观测 · " + time(+img.dataset.time);
      }
      const world = await RW.selected();
      if (world.id !== snap.world_id || world.version !== snap.world_version)
        throw new Error("世界版本已切换，请重新打开驾驶台。");
      const data = await trace(snap.run_id);
      if (id !== generation) return;
      if (
        data.run_id !== snap.run_id ||
        !data.physics_samples?.length ||
        data.engines.road.manifest_sha256 !== world.version
      )
        throw new Error("未取得当前道路版本的完整运行标识。");
      run = data;
      $("actuation").open = run.actuation.some((c) => c.source === "controller");
      frames = run.physics_samples.map((f) => ({
        ego: toPose(f.vehicle),
        npc: toPose(f.actor),
        t: f.time_s,
        actors: f.actors && Object.fromEntries(Object.entries(f.actors).map(([k, p]) => [k, { pose: toPose(p) }])),
      }));
      cursor.max = frames.length - 1;
      $("trace-start").textContent = time(frames[0].t);
      $("trace-end").textContent = time(frames.at(-1).t);
      $("retention").textContent =
        (data.retention.complete ? "轨迹从起点开始。" : "仅保留最近 " + data.retention.window_s + " s。") +
        "拖动标尺查看物理状态。返回驾驶后，仿真从暂停处继续。";
      // An applied command affects the next integration interval. A sample
      // exactly at the effective time still shows the previous command.
      const brake = run.actuation.find(
        (c) => c.source === "controller" && c.result === "applied" && c.value.brake > 0 && c.effective_time_s != null,
      );
      if (brake) {
        const i = frames.findIndex((f) => f.t > brake.effective_time_s + 1e-8);
        if (i >= 0 && frames[i].t - brake.effective_time_s <= data.physics_step_s + 1e-8) {
          const jump = text("button", data.retention.complete ? "首个制动物理步" : "窗口内首个制动物理步");
          jump.id = "brake-step";
          jump.append(text("b", time(frames[i].t)));
          jump.onclick = () => {
            seek(i, true);
            $("actuation").open = true;
          };
          $("trace-events").append(jump);
        }
      }
      for (const event of run.events) {
        if (event.time_s < frames[0].t) continue;
        const el = text("button", eventNames[event.type] || event.type);
        el.append(text("b", time(event.time_s)));
        el.onclick = () => seek(Math.round((event.time_s - frames[0].t) / data.physics_step_s), true);
        $("trace-events").append(el);
      }
      seek(frames.length - 1);
      if (!pending)
        pending = import("/preview/viewer.bundle.js").then((bundle) =>
          bundle.mountWorld($("drive-viewport"), world, {
            actors: true,
            districtButton: $("space-street"),
            onWarning: setNote,
            onProject: project,
            onError: setNote,
          }),
        );
      viewer = await pending;
      if (id !== generation) return;
      viewer.resize();
      await viewer.traffic(run.create.traffic);
      if (id !== generation) return;
      viewer.setFrames(frames, frames.length - 1);
      viewer.home();
      $("drive-viewport").style.visibility = "visible";
      $("recenter").disabled = false;
      setNote("");
    } catch (error) {
      if (generation === id) setNote("空间检查不可用 · " + error.message);
    } finally {
      if (id === generation) {
        cursor.disabled = !frames.length;
        seek(frames.length - 1);
      }
    }
  }
  function exit() {
    ++generation;
    view(false);
  }
  $("show-space").onclick = $("inset").onclick = enter;
  $("show-drive").onclick = $("return-drive").onclick = exit;
  $("recenter").onclick = () => viewer?.home();
  cursor.oninput = () => seek(+cursor.value, true);
  $("step-prev").onclick = () => seek(+cursor.value - 1, true);
  $("step-next").onclick = () => seek(+cursor.value + 1, true);
  addEventListener("keydown", (e) => {
    if ($("session-space").hidden) return;
    if (e.key === "Escape") exit();
    if (e.target === cursor || cursor.disabled) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      seek(+cursor.value + (e.key === "ArrowLeft" ? -1 : 1), true);
    }
  });
  addEventListener("pagehide", (e) => {
    if (!e.persisted) viewer?.destroy();
  });
};
