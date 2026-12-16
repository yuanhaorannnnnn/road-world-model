(async () => {
  "use strict";
  const { byId: $, json, url, save, params, scope, icon } = RW;
  const w = await RW.selected();
  $("traffic").hidden = !w.traffic;
  $("traffic").onclick = () => location.assign(url("/traffic.html", w));
  const form = $("editor"),
    field = (k) => form.elements.namedItem(k);
  const number = (k) => field(k).valueAsNumber;
  const api = (action, data) => json(url("/api/scenario-editor/" + action, w), data);
  const saved = $("saved"),
    files = $("file-dialog"),
    status = $("status");
  const narrow = matchMedia("(max-width:815px)");
  const dockStatus = () => document.querySelector(narrow.matches ? "aside" : "footer").prepend(status);
  narrow.addEventListener("change", dockStatus);
  dockStatus();
  const [coverage, proposed, lead, reference] = await Promise.all([
    api("coverage"),
    json(url("/api/comparisons", w)),
    api("default").catch(() => null),
    json(url("/api/road/route", w)),
  ]);
  const route = RW.referencePath(reference);
  $("path-choice").hidden = !route;
  if (coverage.id !== w.id) throw new Error("接触区域与当前道路不匹配。");
  const defaults = { cutin: { name: "旁车切入", ...proposed }, brake: lead };
  const current = { cutin: null, brake: null };
  const storage = (suffix) => scope(w) + ".scenarios." + suffix;
  const plan = RW.planView($("map"), w, coverage.tiles, move);
  const covered = (x, y) => coverage.tiles.some(([l, b, r, t]) => x >= l && x <= r && y >= b && y <= t);
  const spawn = w.spawn,
    c = Math.cos(spawn.yaw_rad),
    s = Math.sin(spawn.yaw_rad);
  let mode,
    cutin = true,
    spatial = true,
    viewer,
    viewError,
    busy = false,
    valid = false,
    raf = 0;
  let failure;
  const active = () => scope(w) + "." + (cutin ? "cutin" : "editor");
  const formats = { cutin: ".json", brake: ".xosc" };
  const pose = (role) => Object.fromEntries(["x_m", "y_m", "yaw_rad"].map((k) => [k, number(role + "." + k)]));
  const cutinFields = Object.keys(proposed).filter((k) => k !== "path");
  const name = () => field("name").value.trim();
  const maneuver = () => ({
    ...Object.fromEntries(cutinFields.map((k) => [k, number(k)])),
    ...(field("path").value === "route" ? { path: "route" } : {}),
  });
  function documentFromForm() {
    if (cutin) return { name: name(), ...maneuver() };
    return {
      name: name(),
      ego: pose("ego"),
      lead: { ...pose("lead"), speed_mps: number("lead.speed_mps") },
      brake: { time_s: number("brake.time_s"), deceleration_mps2: number("brake.deceleration_mps2") },
      duration_s: number("duration_s"),
    };
  }
  function inform(message, error = false) {
    status.textContent = message;
    status.dataset.error = String(error);
    status.dataset.busy = String(busy);
    if (files.open && error) {
      $("file-error").hidden = false;
      $("file-error").textContent = message;
    }
  }
  function report(fn) {
    return async (e) => {
      if (busy) return;
      try {
        await fn(e);
      } catch (error) {
        if (error.failure?.world === w.id && error.failure.version === w.version) {
          failure = error.failure;
          redraw();
          if (narrow.matches) status.scrollIntoView({ block: "center" });
        } else inform(error.message, true);
      }
    };
  }
  function showFailure() {
    const trial = failure.runs[failure.failed_case];
    const event = trial.events.find((e) => e.unsupported_xy_m);
    const exhausted = trial.events.find((e) => e.type === "reference_exhausted");
    inform(
      failure.error +
        (exhausted
          ? "下一步需要 " + exhausted.station_m.toFixed(3) + " m，可用 " + exhausted.end_m.toFixed(3) + " m。"
          : ""),
      true,
    );
    if (event) {
      const locate = RW.text("button", "定位缺口");
      locate.id = "locate-failure";
      locate.onclick = () => {
        changeView("plan");
        plan.fitFailure();
        $("map").scrollIntoView({ block: "center" });
      };
      status.append(locate);
    }
    const download = RW.text("button", "导出中断记录");
    download.id = "save-failure";
    download.onclick = () =>
      save(new Blob([JSON.stringify(failure, null, 2)], { type: "application/json" }), "interrupted.json");
    status.append(download);
    return event ? { event, frames: trial.frames } : null;
  }
  function setValues(doc) {
    const fields = Object.keys(defaults[mode]);
    if (!doc || typeof doc.name !== "string") throw new Error("草稿格式无法识别。");
    const values = {};
    for (const key of fields) {
      if (key === "path") continue;
      const ref = defaults[mode][key];
      if (typeof ref === "object") {
        for (const k of Object.keys(ref)) values[key + "." + k] = doc[key]?.[k];
      } else values[key] = doc[key];
    }
    if (Object.entries(values).some(([k, v]) => k !== "name" && !Number.isFinite(v)))
      throw new Error("参数不完整，请检查输入文件。");
    if (cutin) {
      if (doc.path != null && !(route && doc.path === "route") && doc.path !== "heading")
        throw new Error("此场景的行驶方向不可用。");
      field("path").value = doc.path || "heading";
    }
    for (const [k, v] of Object.entries(values)) field(k).value = v;
    plan.reset();
    redraw();
    viewer?.home();
  }
  function activate(next) {
    if (busy || next === mode) return;
    if (!defaults[next]) {
      inform("当前世界没有默认前车起点，可以继续编排旁车切入。", true);
      return;
    }
    // Keep unfinished edits (including cleared fields) in this tab only.
    if (mode)
      current[mode] = Object.fromEntries(
        [...form.elements].filter((el) => el.name && !el.disabled).map((el) => [el.name, el.value]),
      );
    mode = next;
    cutin = next === "cutin";
    for (const el of document.querySelectorAll("[data-mode]")) {
      const on = el.dataset.mode === mode;
      el.setAttribute("aria-pressed", String(on));
      const section = $(el.dataset.mode);
      section.hidden = !on;
      for (const input of section.querySelectorAll("input,select")) input.disabled = !on;
    }
    field("duration_s").min = cutin ? 2 : 0.1;
    field("duration_s").max = cutin ? 30 : 60;
    $("run").innerHTML = icon("play") + (cutin ? "运行对照" : "运行场景");
    $("manual").hidden = !cutin;
    $("multi").hidden = !cutin;
    $("npc").textContent = cutin ? "旁车" : "前车";
    $("description").textContent = cutin
      ? "两组自车使用相同起点和状态反馈控制。对照组在设定时刻发出制动指令。"
      : "前车按设定减速度制动，自车由驾驶台或已配置的控制器操控。";
    $("guide").textContent = cutin ? "未切入时的旁车路径" : "预计刹停路径";
    $("anchor").hidden = !cutin || (!w.registered && !w.alignment);
    $("road").hidden = cutin;
    $("format").textContent = cutin ? "切入参数 · JSON" : "OpenSCENARIO · XOSC";
    $("format-help").textContent = cutin
      ? "可从当前道路版本的参数文件、对照报告或中断记录载入切入参数。"
      : "导入和导出前车制动场景子集。XODR 表示参考方向与范围，未拟合实际标线。";
    $("import-file").accept = cutin ? ".json" : ".xosc,.xml";
    $("scope").textContent = RW.friendly(w) + " · " + (cutin ? "旁车切入" : "前车制动") + " · 仅保存在当前浏览器";
    const href = url("/scenario-editor/", w, { scene: mode });
    history.replaceState(null, "", href);
    setValues(defaults[mode]);
    if (current[mode]) {
      for (const [k, v] of Object.entries(current[mode])) field(k).value = v;
      redraw();
    } else {
      try {
        const stored = JSON.parse(sessionStorage.getItem(active()));
        if (stored) setValues(stored);
      } catch {
        inform("上次场景数据不可读，已载入默认参数。", true);
      }
    }
    hint();
  }
  function hint() {
    $("hint").textContent = spatial
      ? viewer
        ? "拖动旋转 · 在俯视图移动起点"
        : "正在载入三维空间…"
      : viewError
        ? "空间不可用，已切换为俯视编辑"
        : (cutin ? "拖动旁车" : "拖动两车，回车切换选择") + " · 方向键微调 · 滚轮缩放 · 0 归位";
  }
  function changeView(next) {
    spatial = next === "spatial";
    $("viewport").hidden = !spatial;
    $("map").hidden = spatial;
    $("plan-key").hidden = spatial;
    planTitle();
    $("ego").hidden = $("npc").hidden = true;
    for (const b of document.querySelectorAll("[data-view]"))
      b.setAttribute("aria-pressed", String(b.dataset.view === next));
    if (spatial) viewer?.resize();
    hint();
    redraw();
  }
  $("map").addEventListener("planviewchange",planTitle);
  function planTitle() {
    const title = spatial ? "重置视角" : plan.fitted() ? "查看全部接触网格" : "定位两车";
    $("fit").title = title;
    $("fit").setAttribute("aria-label", title);
  }
  function move(role, x, y) {
    if (busy) return;
    if (cutin) {
      if (role === "ego") return;
      const local =
        field("path").value === "route"
          ? route.project(x, y)
          : [(x - spawn.x_m) * c + (y - spawn.y_m) * s, (y - spawn.y_m) * c - (x - spawn.x_m) * s];
      if (!local) return;
      field("distance_m").value = local[0].toFixed(3);
      field("offset_m").value = local[1].toFixed(3);
    } else {
      const k = role === "ego" ? "ego" : "lead";
      field(k + ".x_m").value = x.toFixed(3);
      field(k + ".y_m").value = y.toFixed(3);
    }
    redraw();
  }
  function layout(doc) {
    const ego = cutin ? spawn : doc.ego;
    const along = cutin && doc.path === "route";
    const npc = along
      ? route.at(doc.distance_m, doc.offset_m) || { x_m: NaN, y_m: NaN, yaw_rad: NaN }
      : cutin
        ? {
            x_m: spawn.x_m + doc.distance_m * c - doc.offset_m * s,
            y_m: spawn.y_m + doc.distance_m * s + doc.offset_m * c,
            yaw_rad: spawn.yaw_rad,
          }
        : doc.lead;
    const speed = cutin ? doc.speed_mps : doc.lead.speed_mps;
    const time = cutin ? doc.duration_s : doc.brake.time_s + speed / doc.brake.deceleration_mps2;
    const span = cutin ? time * speed : speed * (doc.brake.time_s + (0.5 * speed) / doc.brake.deceleration_mps2);
    const count = Math.max(1, Math.min(1800, Math.ceil(span / 0.23)));
    const points = [];
    if ([span, npc.x_m, npc.y_m, npc.yaw_rad].every(Number.isFinite) && span > 0 && span <= 1200) {
      for (let j = 0; j <= count; j++) {
        const d = (span * j) / count;
        if (along) {
          const p = route.at(doc.distance_m + d, doc.offset_m);
          if (!p) break;
          points.push([p.x_m, p.y_m]);
          continue;
        }
        points.push([npc.x_m + d * Math.cos(npc.yaw_rad), npc.y_m + d * Math.sin(npc.yaw_rad)]);
      }
    }
    const distance = Math.hypot(npc.x_m - ego.x_m, npc.y_m - ego.y_m);
    const issue = !doc.name
      ? "请填写场景名称。"
      : !form.checkValidity()
        ? "请检查参数的取值范围。"
        : along && doc.distance_m > route.end
          ? "旁车起点越过参考轨迹终点。请减小初始纵距。"
          : !covered(ego.x_m, ego.y_m) || !covered(npc.x_m, npc.y_m)
            ? "车辆起点超出接触网格，请移动到有覆盖的位置。"
            : cutin && Math.abs(doc.offset_m) < 2
              ? "旁车横向偏移的绝对值至少为 2 m。"
              : cutin && doc.distance_m <= doc.trigger_m
                ? "初始纵距应大于触发纵距。"
                : cutin && Math.max(doc.change_s, doc.early_brake_s) >= doc.duration_s
                  ? "仿真时限须长于切入用时和制动时刻。"
                  : !cutin && distance < 4.5
                    ? "两车初始中心距至少 4.5 m。"
                    : !cutin && time > doc.duration_s
                      ? "请延长时限，确保前车有时间刹停。"
                      : null;
    const gap = points.find(([x, y]) => !covered(x, y));
    const warning = gap
      ? cutin
        ? "若旁车保持偏移，约 " + ((points.indexOf(gap) * time) / count).toFixed(2) + " s 后可能离开网格。"
        : "预计刹停路径有网格缺口。"
      : along && doc.distance_m + span > route.end
        ? "旁车需要 " +
          (doc.distance_m + span).toFixed(3) +
          " m，参考轨迹只有 " +
          route.end.toFixed(3) +
          " m。越过终点会中断实验。"
        : "";
    return { poses: { ego, npc }, guide: [{ points, color: 0xffac54 }], distance, time, issue, warning };
  }
  function redraw() {
    if (!mode || busy) return;
    const doc = documentFromForm(),
      preview = layout(doc);
    if (cutin) {
      const along = doc.path === "route";
      $("origin-copy").textContent = along
        ? "起点后有 " + route.end.toFixed(2) + " m 参考轨迹。向左为正，向右为负。"
        : "以自车起点为原点，向左为正，向右为负。";
      $("distance-copy").textContent = along
        ? "中心沿轨迹的水平弧长差低于设定值时切入。参考轨迹不代表实测车道。"
        : "中心纵距低于设定值时，旁车开始横移。距离沿自车初始航向计算。";
    }
    const { distance, time, issue, warning } = preview;
    $("separation").textContent = Number.isFinite(distance) ? "初始中心距 " + distance.toFixed(2) + " m" : "";
    $("estimate").textContent = Number.isFinite(time) ? "预计在 " + time.toFixed(2) + " s 刹停。" : "";
    valid = !issue;
    $("manual").disabled = $("run").disabled = !valid;
    $("save").disabled = !valid;
    $("multi").disabled = !valid || !cutin;
    if (
      failure &&
      (!cutin ||
        failure.name !== doc.name ||
        failure.inputs.path !== doc.path ||
        Object.keys(failure.inputs).some((k) => failure.inputs[k] !== doc[k]))
    )
      failure = null;
    if (!failure) inform(issue || warning || "两车起点均在接触网格内。实际路径以运行结果为准。", !!(issue || warning));
    const partial = failure && showFailure();
    if (!spatial && partial) $("hint").textContent = "实线为已运行轨迹 · 红圈为无路面支持的位置";
    else if (!spatial) hint();
    cancelAnimationFrame(raf);
    if (spatial) raf = requestAnimationFrame(() => viewer?.arrange(preview.poses, preview.guide));
    else {
      const ruler = RW.planScale(preview.poses, cutin ? doc : null, route);
      const condition = $("plan-condition");
      condition.hidden = !cutin || !Number.isFinite(doc.trigger_m);
      condition.textContent = condition.hidden ? "" : "切入条件　纵距 < " + doc.trigger_m + " m";
      $("map").setAttribute("aria-label", [
        cutin ? "调整旁车起点" : "调整两车起点",
        ruler?.main, ruler?.lateral, condition.textContent, $("hint").textContent,
      ].filter(Boolean).join("，"));
      plan.draw(preview.poses, preview.guide, cutin, partial, ruler);
      planTitle();
    }
  }
  function drafts() {
    const raw = localStorage.getItem(storage(mode));
    const doc = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(doc)) throw new Error("草稿记录无法读取。");
    return doc;
  }
  let choices = [];
  function list() {
    choices = drafts().map((doc) => ({ doc, label: doc.name }));
    if (!cutin) {
      try {
        for (const old of JSON.parse(localStorage.getItem("roadworld.scenarioEditorDrafts") || "[]")) {
          if (old?.name) choices.push({ doc: old, label: old.name + " · 旧版，未绑定道路" });
        }
      } catch {
        /* Legacy drafts are read-only. */
      }
    }
    saved.replaceChildren(new Option("选择草稿", ""), ...choices.map((choice, i) => new Option(choice.label, i)));
    saved.onchange();
  }
  saved.onchange = () => {
    $("load").disabled = saved.value === "";
  };
  $("files").onclick = report(() => {
    $("file-error").hidden = true;
    files.showModal();
    list();
  });
  files.querySelector(".close").onclick = () => files.close();
  $("save").onclick = report(() => {
    if (!valid) return;
    const doc = documentFromForm();
    const others = drafts().filter((d) => d.name !== doc.name);
    localStorage.setItem(storage(mode), JSON.stringify([...others, doc]));
    inform("已保存「" + doc.name + "」。更改名称可另存一份。");
  });
  $("load").onclick = report(() => {
    const entry = choices[+saved.value];
    if (!entry || saved.value === "") return;
    setValues(entry.doc);
    files.close();
  });
  $("reset").onclick = report(() => setValues(defaults[mode]));
  $("import").onclick = () => $("import-file").click();
  $("import-file").onchange = report(async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    const expected = mode;
    if (file.size > (cutin ? 16000000 : 60000)) throw new Error(cutin ? "文件超过 16 MB。" : "XOSC 文件超过 60 KB。");
    let doc;
    if (cutin) {
      const input = JSON.parse(await file.text());
      const model =
        input.schema === "roadworld.maneuver.v1" ||
        input.schema === "roadworld.failed_comparison.v1" ||
        (input.schema === "roadworld.comparison.v1" && input.kind === "local");
      if (!model || input.world !== w.id || input.version !== w.version)
        throw new Error("请选择当前世界版本的偏移切入参数或对照报告。");
      doc = { ...input.inputs, name: input.name || "旁车切入" };
    } else doc = await api("import", { xosc: await file.text() });
    if (expected !== mode || !files.open) return;
    setValues(doc);
    files.close();
  });
  $("export").onclick = report(async () => {
    if (!valid) throw new Error("请先修正场景参数。");
    const doc = documentFromForm();
    const data = cutin
      ? new Blob(
          [
            JSON.stringify(
              { schema: "roadworld.maneuver.v1", world: w.id, version: w.version, name: doc.name, inputs: maneuver() },
              null,
              2,
            ),
          ],
          { type: "application/json" },
        )
      : new Blob([(await api("export", doc)).xosc], { type: "application/xml" });
    save(data, doc.name.replace(/[\\/:*?"<>|]/g, "_") + formats[mode]);
    files.close();
  });
  function start() {
    if (!valid || busy) return;
    sessionStorage.setItem(active(), JSON.stringify(documentFromForm()));
    location.assign(url("/drive.html", w, { scenario: cutin ? "cutin" : "editor" }));
  }
  $("manual").onclick = report(start);
  const transfer = RW.transfers(w, setValues);
  const openTransfer = (restore) => transfer({ name: name(), maneuver: maneuver() }, restore);
  $("multi").onclick = report(() => openTransfer(false));
  form.onsubmit = report(async (e) => {
    e.preventDefault();
    if (!valid) return;
    if (!cutin) {
      start();
      return;
    }
    const doc = documentFromForm(),
      params = maneuver();
    failure = null;
    try {
      sessionStorage.setItem(active(), JSON.stringify(doc));
    } catch {}
    busy = true;
    for (const el of document.querySelectorAll("button,input,select"))
      if (!el.disabled) {
        el.disabled = true;
        el.dataset.locked = "true";
      }
    $("run").setAttribute("aria-busy", "true");
    $("run").textContent = "运行中…";
    inform("正在用同一起点分别运行正常接近与提前制动。");
    try {
      const pair = await json(url("/api/comparisons", w), { maneuver: params, name: doc.name });
      if (!pair.id || pair.world !== w.id || pair.version !== w.version) throw new Error("运行结果与当前道路不匹配。");
      location.assign(url("/replay.html", w, { run: pair.id, view: "world" }));
    } finally {
      busy = false;
      for (const el of document.querySelectorAll("[data-locked]")) {
        el.disabled = false;
        delete el.dataset.locked;
      }
      $("run").removeAttribute("aria-busy");
      $("run").innerHTML = icon("play") + "运行对照";
      status.dataset.busy = "false";
    }
  });
  form.oninput = redraw;
  for (const b of document.querySelectorAll("[data-mode]")) b.onclick = () => activate(b.dataset.mode);
  for (const b of document.querySelectorAll("[data-view]")) b.onclick = () => changeView(b.dataset.view);
  $("fit").onclick = () => {
    if (spatial) viewer?.home();
    else {
      plan.toggle();
      planTitle();
    }
  };
  planTitle();
  $("files").disabled = false;
  $("road-id").textContent = RW.friendly(w);
  $("road").href = url("/api/scenario-editor/road", w);
  $("anchor").href = url("/replay.html", w, { run: "registered", view: "world" });
  if (!w.registered && w.alignment) {
    $("anchor").href = url("/preview/", w, { inspect: "lanes" });
    $("anchor").innerHTML = icon("measure") + "查看标线核验";
  }
  document.title = "场景编排 · " + RW.friendly(w);
  activate(params.get("scene") === "brake" && lead ? "brake" : "cutin");
  if (cutin && ["worlds", "last"].includes(params.get("panel"))) {
    try {
      await openTransfer(params.get("panel") === "last");
    } catch (error) {
      inform(error.message, true);
    }
  }
  if (cutin && params.get("panel") === "failure") {
    try {
      const key = scope(w) + ".interruption";
      const data = JSON.parse(sessionStorage.getItem(key));
      if (data?.schema !== "roadworld.failed_comparison.v1" || data.world !== w.id || data.version !== w.version)
        throw new Error("此中断记录不可用，请从跨世界清单复跑。");
      setValues({ name: data.name, ...data.inputs });
      failure = data;
      changeView("plan");
      redraw();
      if (showFailure()) plan.fitFailure();
    } catch (error) {
      inform(error.message, true);
    }
  }
  try {
    const { mountWorld } = await import("/preview/viewer.bundle.js");
    viewer = await mountWorld($("viewport"), w, {
      actors: true,
      districtButton: $("street-layer"),
      onProject: (positions) => {
        for (const role of ["ego", "npc"]) {
          const el = $(role),
            p = positions[role];
          el.hidden = !spatial || !p;
          if (p) {
            el.style.left = p[0] * 100 + "%";
            el.style.top = p[1] * 100 + "%";
          }
        }
      },
      onWarning: (warning) => inform(warning, true),
      onError: (warning) => inform(warning, true),
    });
    redraw();
    hint();
    addEventListener("pagehide", (e) => {
      if (!e.persisted) viewer.destroy();
    });
  } catch (error) {
    viewError = error.message;
    document.querySelector('[data-view="spatial"]').disabled = true;
    changeView("plan");
    $("hint").title = viewError;
  }
})().catch((error) => {
  const el = document.getElementById("status");
  el.textContent = error.message;
  el.dataset.error = "true";
});
