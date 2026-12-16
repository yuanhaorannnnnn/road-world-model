(async function showReview() {
  const { byId: $, text: el } = RW;
  const set = (id, value) => {
    $(id).textContent = value;
  };
  const press = (node, active) => node.setAttribute("aria-pressed", String(active));
  const time = (t, d = 2) => (Number.isFinite(t) ? t.toFixed(d) + " s" : "—");
  const signed = (x) => (Number.isFinite(x) ? (x > 0 ? "+" : "") + x.toFixed(3) + " m" : "—");

  const data = await reviewData();
  const { index, report: r, camera, runs, crossings, alignment } = data;
  const keys = camera.samples.map((s) => s.case);
  const scan = r.kind === "scan",
    registered = r.kind === "registered";
  const names = keys.map((k) => RW.caseNames(r.kind)[k]);
  const basis = registered ? "后轴间距" : r.gap_basis === "route_centers" ? "轨迹纵距" : "中心纵距";
  const triggers = scan ? null : (r.inputs.threshold_m ?? r.inputs.trigger_m);
  const event = (which, type) => runs[which].events.find((e) => e.type === type);
  const times = runs[0].frames.map((f) => f.t),
    end = times.length - 1;
  const frames = (i) => runs.map((run) => run.frames[i]);
  const beam = scan ? r.evidence.cases.delivered.first_brake?.observation.beam : null;
  const actors = ["自车", scan ? "前车" : "旁车"];
  const driver = scan
    ? "扫描干预"
    : registered
      ? "路网切入"
      : r.gap_basis === "route_centers"
        ? "沿参考轨迹切入"
        : "沿起点航向切入";
  const renderer =
    { streetcrafter: "高斯重建", layered: "高斯融合", projective: index.synthetic ? "多视角投影" : "实拍投影", points: "点云重建" }[
      camera.assets.provider
    ] || camera.assets.provider;
  document.title = [index.title, driver, "Roadworld"].join(" · ");
  set("road", index.title);
  set("input-kind", index.synthetic ? "合成世界" : "本地道路");
  set("study", driver);
  set("revision", r.version.slice(0, 12));
  set("distance-heading", basis);
  set("duration", "/ " + time(times[end]));
  document.querySelector('[data-key="gap"]').textContent = basis;
  const rows = names.map((name, i) => {
    const row = $("states").tBodies[0].insertRow();
    row.insertCell().append(el("span", name, i ? "dot b" : "dot"));
    return [row.insertCell(), row.insertCell(), row.insertCell()];
  });
  set("capture", "静帧 · " + time(camera.time_s));
  set(
    "still",
    "左图为" + names[0] + "，右图为" + names[1] + "。两图共用 " + time(camera.time_s) + " 的模拟机位和背景。",
  );
  set("pixels", camera.width + " × " + camera.height + " · " + renderer);
  const photoCaption = (text) => set("caption", text + (camera.additional_views ? "已启用扩展取色。" : ""));
  $("stage").style.setProperty("--ratio", camera.width / camera.height);
  $("first").alt = names[0] + "在 " + time(camera.time_s) + " 的模拟画面";
  $("second").alt = names[1] + "在 " + time(camera.time_s) + " 的模拟画面";
  for (const [i, id] of ["show-a", "show-b"].entries()) {
    set(id, names[i]);
    $(id).className = i ? "dot b" : "dot";
    $(id).onclick = () => wipe(i ? 0 : 1000);
  }
  function wipe(v, echo = false) {
    $("blend").hidden = !echo;
    $("wipe").hidden = echo;
    $("camera").classList.toggle("edge", echo || v === 1000 || v === 0);
    press($("echo"), echo);
    press($("centre"), !echo && v !== 1000 && v !== 0);
    if (echo)
      photoCaption(
        camera.changed_ids
          ? "同一机位叠影。蓝色与青色分别标出两种策略下的车身差异。"
          : "两组车辆标签完全相同。可切换画面查看原图。",
      );
    else if (v === 0 || v === 1000)
      photoCaption("同一机位 · " + names[v === 0 ? 1 : 0] + "。选择另一组或滑动查看同刻画面。");
    else photoCaption("沿分界线左右拖动。两组使用相同的背景画面及相机位姿。");
    $("wipe").value = v;
    $("camera").style.setProperty("--position", v / 10 + "%");
    $("wipe").setAttribute("aria-valuetext", names[0] + " " + Math.round(v / 10) + "%");
    press($("show-a"), v === 1000);
    press($("show-b"), v === 0);
  }
  $("wipe").oninput = (e) => wipe(+e.target.value);
  $("centre").onclick = () => wipe(500);
  await data.loadPictures();
  const masks = await data.masks();
  if (masks) {
    const blend = $("blend");
    blend.width = camera.width;
    blend.height = camera.height;
    const ctx = blend.getContext("2d", { alpha: false, willReadFrequently: true });
    drawPairedOverlay(
      ctx,
      { images: [$("first"), $("second")], masks },
      [
        [85, 169, 255],
        [69, 241, 199],
      ],
      "echo",
    );
    $("echo").hidden = false;
    $("echo").onclick = () => wipe(500, true);
  }
  wipe(masks ? 500 : 1000, !!masks);

  let at = camera.frame,
    which = 0,
    metric = "gap",
    space = false,
    mesh = false,
    reference = null;
  let viewer,
    pending,
    selectedRay,
    drawn = -1,
    animation = 0,
    playing = false;
  let canUseSpace = index.spatial;
  const display = (id, yes) => {
    $(id).hidden = !yes;
  };
  const show = () => {
    display("photograph", !space);
    display("scene", space);
    press($("photo"), !space);
    press($("space"), space);
    if (space) openScene();
  };
  function updateScene() {
    if (!space) return;
    const ray = reference?.ray;
    $("scene-a").parentElement.hidden = !!ray;
    if (ray) {
      set("scene-time", "采集帧 " + ray.frame);
      set("scene-caption", ray.label + " · 像素 " + ray.uv.join(", ") + " 对应的路面交点。此处仅显示采集几何。");
      display("control", true);
      press($("control"), true);
      set("control", "返回轨迹");
      if (viewer && selectedRay !== ray) {
        viewer.setFrames([]);
        drawn = -1;
        viewer.compare(false);
        if (alignment) viewer.lanes(alignment);
        viewer.locateRay(ray);
        selectedRay = ray;
      }
      return;
    }
    if (selectedRay) {
      selectedRay = null;
      viewer.locateRay(null);
      viewer.home();
    }
    set("scene-time", time(times[at]) + " · " + (mesh ? "接触网格" : "道路与轨迹"));
    for (const [i, id] of ["scene-a", "scene-b"].entries()) press($(id), i === which);
    const negative = reference?.registered;
    const flash = reference?.beam;
    const line = reference?.hit;
    let caption = "蓝线为自车，橙线为" + actors[1] + "。拖动旋转，滚轮或双指缩放。";
    if (negative) caption = "粉色虚线为错位组旁车轨迹，绿色点为留出标记。车辆仍显示原路网的记录。";
    if (flash) caption = "青线为触发制动的光束，采样时刻 " + time(beam.beam_time_s, 4) + "。车辆显示指令时刻。";
    if (line) {
      const shift = reference.shift;
      const label = shift === 0 ? "原拟合" : (shift > 0 ? "标线左移 " : "标线右移 ") + Math.abs(shift) + " m";
      caption = label + " · 黄圈为 " + time(line.time_s, 3) + " 的插值交点。车辆显示最近物理样本。";
    }
    set("scene-caption", caption);
    display("control", (registered && which === 0) || Boolean(line || flash));
    press($("control"), !!reference);
    set("control", registered ? "错位轨迹" : line ? "清除交点" : "隐藏光束");
    if (!viewer) return;
    if (drawn !== which) {
      viewer.setFrames(runs[which].frames, at);
      drawn = which;
    } else viewer.seek(at);
    if (alignment) viewer.lanes(line ? alignment : null, reference?.shift || 0, false, line?.xyz_m);
    viewer.compare(Boolean(negative || flash));
  }
  async function openScene() {
    updateScene();
    if (viewer) {
      viewer.resize();
      return;
    }
    if (pending) return;
    set("space-status", "正在读取内嵌模型…");
    try {
      pending = window.mountRoadworld($("viewport"), index, {
        actors: true,
        actorHeight: r.actor_half_extents[2],
        egoHeight: registered ? 0.54 : 0.59,
        evidence: registered ? r.evidence : null,
        beam,
        readGeometry: data.readGeometry,
        onError: (message) => set("space-status", message),
      });
      viewer = await pending;
      set("space-status", "");
      updateScene();
      if (space && reference?.beam) viewer.focusBeam();
      if (space && reference?.hit) viewer.focusPoint(reference.hit.xyz_m);
    } catch (e) {
      canUseSpace = false;
      set("space-status", e.message + " 可继续查看静帧和轨迹。");
    }
  }
  function stop() {
    playing = false;
    cancelAnimationFrame(animation);
    $("play").setAttribute("aria-label", "播放轨迹");
    $("play").querySelector("path").setAttribute("d", "M6 3v18l14-9Z");
  }
  function go(n, key = which, ref = null) {
    stop();
    which = key;
    at = Math.min(end, Math.max(0, n));
    reference = ref;
    if (canUseSpace && !space) {
      space = true;
      show();
    }
    if (viewer) {
      if (ref?.beam) viewer.focusBeam();
      else if (ref?.hit) viewer.focusPoint(ref.hit.xyz_m);
      else if (ref && !ref.ray) viewer.home();
    }
    sample();
  }
  $("photo").onclick = () => {
    stop();
    space = false;
    at = camera.frame;
    reference = null;
    show();
    sample();
  };
  $("space").onclick = () => {
    space = true;
    show();
    sample();
  };
  display("modes", index.spatial);
  for (const [i, id] of ["scene-a", "scene-b"].entries()) {
    set(id, names[i]);
    $(id).onclick = () => {
      which = i;
      reference = null;
      updateScene();
      viewer?.home();
    };
  }
  $("layer").onclick = async () => {
    if (!viewer) return;
    mesh = !mesh;
    press($("layer"), mesh);
    await viewer.layer(mesh ? "mesh" : "survey");
    updateScene();
  };
  $("home").onclick = () => (selectedRay ? viewer.locateRay(selectedRay) : viewer?.home());
  $("control").onclick = () => {
    reference = reference ? null : { registered: true };
    updateScene();
    viewer?.home();
  };
  $("prev").onclick = () => go(at - 1);
  $("next").onclick = () => go(at + 1);
  $("seek").max = end;
  $("seek").oninput = (e) => go(+e.target.value);
  $("play").onclick = () => {
    if (playing) {
      stop();
      return;
    }
    if (at === end) at = 0;
    reference = null;
    if (canUseSpace && !space) {
      space = true;
      show();
    }
    playing = true;
    $("play").setAttribute("aria-label", "暂停轨迹");
    $("play").querySelector("path").setAttribute("d", "M6 4h4v16H6zM15 4h4v16h-4z");
    const from = times[at],
      start = performance.now();
    function frame(now) {
      while (at < end && times[at + 1] <= from + (now - start) / 1000) at++;
      sample();
      if (at === end) stop();
      else animation = requestAnimationFrame(frame);
    }
    animation = requestAnimationFrame(frame);
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  const eventNames = {
    brake_command: "请求制动",
    brake_applied: registered ? "提前制动" : "制动生效",
    below: "低于阈值",
    cutin_trigger: "切入触发",
    cutin_complete: "切入完成",
    cross: "后轴越线",
    chassis_collision: "车身接触",
    scan_delivered: "扫描送达",
    speed_regulation: "调速",
  };
  const moments = runs.flatMap((run, i) => run.events.map((e) => ({ ...e, i }))).sort((a, b) => a.time_s - b.time_s);
  for (const e of moments) {
    const b = el("button", "", e.i ? "b" : "a");
    b.title = names[e.i] + " · " + (eventNames[e.type] || e.type);
    const both = moments.some((x) => x.i !== e.i && x.type === e.type);
    b.append(el("b", time(e.time_s)), (both ? names[e.i] + " · " : "") + (eventNames[e.type] || e.type));
    const n = Math.max(0, Math.min(end, Math.round((e.time_s - times[0]) / r.dt)));
    b.onclick = () => go(n, e.i);
    e.at = n;
    e.button = b;
    $("events").append(b);
  }
  const aside = registered ? "回调与物理步分开记录。" : scan ? "控制器只读取扫描几何。" : "策略读取车辆状态。";
  set(
    "sampling",
    "每组 " +
      times.length.toLocaleString("zh-CN") +
      " 个样本 · 物理步长 " +
      Math.round(r.dt * 1000) +
      " ms · 共同前缀 " +
      r.matched_prefix_samples +
      " 个样本。" +
      aside +
      (index.spatial ? "拖动曲线可切换到三维回放。" : "曲线只更新数值，静帧保持在 " + time(camera.time_s) + "。"),
  );
  const series = (key) =>
    runs.map((run) => run.frames.map((f) => f[key] * (key === "speed" ? 3.6 : key === "brake" ? 100 : 1)));
  let values = series(metric);
  function chart() {
    const canvas = $("curves"),
      { width: w, height: h } = canvas.getBoundingClientRect();
    if (w < 90 || h < 30) return;
    const ratio = Math.min(devicePixelRatio, 3);
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    const c = canvas.getContext("2d");
    c.scale(ratio, ratio);
    const x = (n) => 48 + ((w - 57) * n) / end;
    const rule = metric === "gap" && !scan ? triggers : null;
    const bounds = values.flat().concat(Number.isFinite(rule) ? [rule] : []);
    let lo = Math.floor(Math.min(...bounds)),
      hi = Math.ceil(Math.max(...bounds));
    if (metric === "brake") {
      lo = 0;
      hi = 100;
    }
    if (hi <= lo) hi = lo + 1;
    const y = (v) => 10 + ((h - 38) * (hi - v)) / (hi - lo);
    const line = (x0, y0, x1, y1, color, width = 1) => {
      c.beginPath();
      c.strokeStyle = color;
      c.lineWidth = width;
      c.moveTo(x0, y0);
      c.lineTo(x1, y1);
      c.stroke();
    };
    c.font = "11px Arial, sans-serif";
    c.fillStyle = "#54637a";
    c.textBaseline = "middle";
    c.textAlign = "right";
    const unit = metric === "gap" ? " m" : metric === "speed" ? " km/h" : "%";
    for (const v of [lo, hi, (lo + hi) / 2]) {
      line(48, y(v), w - 9, y(v), "#dfe5ee");
      c.fillText(v + unit, 42, y(v), 42);
    }
    if (Number.isFinite(rule)) {
      c.setLineDash([5, 5]);
      line(48, y(rule), w - 9, y(rule), "#876781");
      c.setLineDash([]);
    }
    for (let i = 0; i <= (w < 480 ? 4 : 7); i++) {
      const n = Math.round((i * end) / (w < 480 ? 4 : 7));
      c.textAlign = n === 0 ? "left" : n === end ? "right" : "center";
      c.fillText(Number(times[n].toFixed(2)) + " s", x(n), h - 9);
    }
    for (const [k, color] of [
      [1, "#00796c"],
      [0, "#205bef"],
    ]) {
      c.beginPath();
      c.strokeStyle = color;
      c.lineWidth = 2.15;
      values[k].forEach((v, i) => c.lineTo(x(i), y(v)));
      c.stroke();
      c.beginPath();
      c.arc(x(at), y(values[k][at]), 4.5, 0, 2 * Math.PI);
      c.fillStyle = color;
      c.fill();
      c.lineWidth = 1.5;
      c.strokeStyle = "white";
      c.stroke();
    }
    line(x(at), 2, x(at), h - 23, "#17243e", 1.2);
  }
  for (const button of $("axis").children)
    button.onclick = () => {
      metric = button.dataset.key;
      values = series(metric);
      for (const b of $("axis").children) press(b, b === button);
      sample();
    };
  const gap = (value) => RW.gapLabel(value, triggers);
  function sample() {
    const [a, b] = frames(at);
    set("clock", time(a.t));
    set("instant", "样本 " + at);
    $("seek").value = at;
    $("seek").setAttribute("aria-valuetext", time(a.t));
    [a, b].forEach((f, i) => {
      const values = [gap(f.gap) + " m", (f.speed * 3.6).toFixed(1) + " km/h", (f.brake * 100).toFixed(1) + "%"];
      rows[i].forEach((td, k) => (td.textContent = values[k]));
    });
    const dist = Math.hypot(...a.ego.slice(0, 3).map((v, n) => v - b.ego[n]));
    const hint = metric === "gap" && !scan ? " · 虚线为 " + triggers + " m 阈值" : "";
    set("delta", "两组自车中心相距 " + dist.toFixed(2) + " m" + hint);
    for (const e of moments) press(e.button, e.at === at);
    $("prev").disabled = at === 0;
    $("next").disabled = at === end;
    chart();
    updateScene();
  }
  findings(data, { el, $, set, time, signed, names, go, keys, event });
  if (data.exposures) rayPicker(data, (ray) => go(at, which, { ray }));
  function fact(label, value) {
    $("facts").append(el("dt", label), el("dd", value));
  }
  fact("世界", r.world);
  fact("道路版本", r.version);
  fact("模拟器", r.simulator + " · " + r.policy);
  fact("同机位", time(camera.time_s) + " · " + camera.width + " × " + camera.height + " · " + renderer);
  fact(
    "可见车辆像素",
    names
      .map(
        (name, i) =>
          name +
          " " +
          camera.visible_pixels[i]
            .slice(1)
            .reduce((a, b) => a + b, 0)
            .toLocaleString("zh-CN"),
      )
      .join(" / "),
  );
  fact(
    "标签变化",
    camera.changed_ids.toLocaleString("zh-CN") + " 像素，统计背景、自车与" + actors[1] + "之间的可见类别变化。",
  );
  fact("几何", index.spatial ? "接触网格、原始点云与显示用车辆模型" : "本次导出未附带三维模型");
  fact("数据包摘要", data.hash);
  const attachments = [
    ["comparison.json", "实验 JSON"],
    ["pair.zip", "同机位 ZIP"],
  ];
  if (alignment) attachments.push(["alignment.json", "标线 JSON"], ["crossings.json", "交点 JSON"]);
  else if (data.exposures) attachments.push(["cameras.json", "标线相机 JSON"]);
  for (const [name, text] of attachments) {
    const b = el("button", text + " ↓");
    b.onclick = () => data.save(name);
    $("attachments").append(b);
  }
  set("inputs", JSON.stringify({ inputs: r.inputs, files: index.sha256, camera: camera.assets }, null, 2));
  set(
    "check",
    (data.checked ? "已核对数据包和各文件的 SHA-256。" : "当前环境无法计算摘要，请使用离线复核工具。") +
      "附件来自同一次导出，未在此重新运行模拟器。",
  );
  $("print").onclick = () => window.print();
  $("download").disabled = false;
  $("download").onclick = () => data.save();
  $("download").title = "保存完整数据包 · " + (data.size / 1048576).toFixed(1) + " MiB";
  display("load", false);
  display("overview", true);
  sample();
  new ResizeObserver(chart).observe($("plot"));
  addEventListener("beforeprint", () => {
    stop();
    chart();
  });
  addEventListener("afterprint", chart);
})().catch((error) => {
  document.getElementById("load").className = "error";
  document.getElementById("load").textContent = "无法载入这份记录。" + error.message;
  document.getElementById("load").hidden = false;
});
