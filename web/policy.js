(async () => {
  const { byId: $, text } = RW;
  const seconds = (t) => (t == null ? "—" : t.toFixed(2) + " s");
  const labels = { black: "图像置黑", withheld: "屏蔽扫描", both: "同时干预" };
  const assert = (ok) => {
    if (!ok) throw new Error("控制器记录不完整或内容已变化。请检查原始 ZIP。");
  };
  const field = $("evidence");
  const raw = decodeRecord(field.textContent),
    signature = field.dataset.sha256;
  field.remove();
  const { files, index, report } = await RW.openPolicy(raw, signature);
  const pictures = files.get("pictures.bin");
  const { runs, summary } = report,
    ref = runs.reference,
    results = summary.conditions;
  const image = (id) => {
    const [pos, n] = index.images[id];
    assert(pos >= 0 && n > 0 && pos + n <= pictures.byteLength);
    return URL.createObjectURL(new Blob([pictures.subarray(pos, pos + n)], { type: "image/jpeg" }));
  };
  const choose = (prop, value) =>
    document
      .querySelectorAll("[data-" + prop + "]")
      .forEach((el) => el.setAttribute("aria-pressed", String(el.dataset[prop] === value)));
  const timeKinds = [
    ["改变输入", "changed_input_s"],
    ["指令不同", "first_command_s"],
    ["指令生效", "effective_s"],
    ["位姿不同", "first_pose_s"],
    ["新画面有差异", "later_camera_delivery_s"],
    ["新扫描有差异", "later_scan_delivery_s"],
  ];
  const headlines = {
    feedback_seen: "车辆响应后，新观测也发生变化",
    pose_only: "位姿不同，未见后续观测差异",
    commands_only: "指令不同，未见位姿差异",
    same_commands: "输入不同，控制指令相同",
    incomplete: "运行中断，证据不完整",
    unstable: "基准未复现，无法归因",
    inconclusive: "现有记录无法区分原因",
  };
  let which = Object.keys(labels).find((k) => results[k].result === "feedback_seen") || "black",
    source = "actual",
    graph = "speed";
  const seek = $("seek");
  const run = () => runs[which],
    result = () => results[which];
  const active = () => Number(seek.value);
  const iAt = (t) => {
    const i = ref.observations.findIndex((a) => a.time_s >= t - 1e-8);
    return i < 0 ? ref.observations.length - 1 : i;
  };
  function jump(i, eventKey = null) {
    seek.value = Math.min(+seek.max, Math.max(0, i));
    show(eventKey);
  }
  function chain() {
    const host = $("chain");
    host.replaceChildren();
    const r = result();
    const valid = !["incomplete", "unstable", "inconclusive"].includes(r.result);
    for (const [label, key] of timeKinds) {
      const when = valid ? r[key] : null;
      const button = text("button");
      button.append(text("span", label), text("b", seconds(when)));
      button.disabled = when == null;
      if (when != null) {
        button.dataset.index = String(Math.min(+seek.max, iAt(when)));
        button.dataset.event = key;
        button.title = "核对这一物理步，画面选中此时或下一次决策";
        button.onclick = () => jump(Number(button.dataset.index), key);
      }
      host.append(button);
    }
  }
  function cells(node, pairs) {
    node.replaceChildren();
    for (const [k, v] of pairs) node.append(text("dt", k), text("dd", v ?? "—"));
  }
  function details(id, trace, i) {
    const panel = $(id),
      o = trace.observations[i],
      cmd = trace.commands[i];
    const photo = panel.querySelector("img");
    if (photo.src) URL.revokeObjectURL(photo.src);
    if (!o) {
      photo.removeAttribute("src");
      panel.querySelector("small").textContent = "无完整决策";
      panel.querySelector("dl").replaceChildren();
      return;
    }
    photo.src = image(source === "actual" ? o.camera_sha256 : o.supplied_camera);
    panel.querySelector("small").textContent =
      "采样 " + seconds(o.camera_start_s) + " · 送达 " + seconds(o.camera_delivery_s);
    const pct = (k) => (cmd ? (100 * cmd.value[k]).toFixed(1) + "%" : "—");
    const scan = o.scan_sha256 == null ? "未送达" : o.supplied_scan ? "第 " + o.scan_sequence + " 帧" : "已屏蔽";
    cells(panel.querySelector("dl"), [
      ["输入扫描", scan],
      ["油门 / 制动", pct("throttle") + " / " + pct("brake")],
      ["转向", cmd ? cmd.value.steering_rad.toFixed(3) + " rad" : "—"],
      ["当前车速", o.speed_mps.toFixed(2) + " m/s"],
    ]);
  }
  function focus(event, a, b) {
    const detail = $("focus-detail");
    for (const el of $("chain").children) {
      const selected = !!event && el.dataset.event === event;
      el.classList.toggle("at", selected);
      el.setAttribute("aria-pressed", String(selected));
    }
    const t = event ? result()[event] : a?.time_s;
    if (t == null || !a || !b) {
      detail.textContent = "两组缺少可配对的决策。";
      return;
    }
    const index = Math.round(t / report.dt);
    const x = ref.poses[index]?.vehicle,
      y = run().poses[index]?.vehicle;
    if (!x || !y) {
      detail.textContent = "缺少同刻位姿。";
      return;
    }
    const d = Math.hypot(...x.position.map((v, i) => v - y.position[i]));
    const offset = d === 0 ? "0 m" : d < 0.001 ? "< 1 mm" : d < 1 ? (d * 1000).toFixed(1) + " mm" : d.toFixed(3) + " m";
    const hint = a.time_s !== t ? " · 下方显示随后 " + seconds(a.time_s) + " 的决策" : " · 与下方决策同刻";
    detail.textContent = seconds(t) + " 物理样本 · 两组自车中心相距 " + offset + hint;
  }
  function show(eventKey = null) {
    const i = active(),
      r = run(),
      a = ref.observations[i],
      b = r.observations[i];
    $("clock").textContent = a ? "决策 " + seconds(a.time_s) : "无决策";
    seek.setAttribute("aria-valuetext", $("clock").textContent);
    $("prev").disabled = i === 0;
    $("next").disabled = i >= +seek.max;
    $("other").querySelector("b").textContent = source === "given" ? labels[which] : "干预组";
    choose("source", source);
    focus(eventKey, a, b);
    details("base", ref, i);
    details("other", r, i);
    const key = source === "actual" ? "camera_sha256" : "supplied_camera";
    const title = source === "actual" ? "此刻两组相机输出的图像" : "传给控制器的两张图像";
    const verb = a && b ? (a[key] === b[key] ? "字节相同。" : "字节不同。") : "无法配对。";
    const reading =
      b && b.camera_sha256 !== b.supplied_camera
        ? source === "actual"
          ? " 干预组的控制器收到黑图，切到「传入图像」查看。"
          : " 黑图只替换控制器输入，相机仍在渲染。"
        : "";
    $("moment").textContent = title + verb + reading;
    plot();
  }
  function plot() {
    const chart = $("plot"),
      NS = chart.namespaceURI;
    const attribute = graph === "speed" ? "车速（m/s）" : graph === "steering_rad" ? "请求转角（rad）" : "请求量（%）";
    $("unit").textContent = attribute;
    $("other-name").textContent = labels[which];
    $("interpret").textContent =
      graph === "speed"
        ? "每次请求前读取车辆总线车速。两条轨迹可能重合。"
        : "显示发出的控制请求。实际生效时间由执行器延迟决定。";
    chart.replaceChildren();
    choose("graph", graph);
    function svg(tag, attrs, label) {
      const el = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
      if (label != null) el.textContent = label;
      chart.append(el);
    }
    const lines = [ref, run()].map((r) =>
      graph === "speed"
        ? r.observations.map((s) => [s.time_s, s.speed_mps])
        : r.commands.map((s) => [s.generated_time_s, s.value[graph] * (graph === "steering_rad" ? 1 : 100)]),
    );
    const all = lines.flatMap((l) => l.map((p) => p[1]));
    const low = Math.min(0, ...all),
      high = Math.max(graph === "steering_rad" ? 0.01 : 1, ...all);
    const width = Math.max(275, Math.min(1060, chart.clientWidth));
    const left = 49,
      span = width - left - 17;
    chart.setAttribute("viewBox", "0 0 " + width + " 176");
    const x = (t) => left + (span * t) / report.duration_s,
      y = (v) => 143 - (124 * (v - low)) / (high - low);
    for (const z of [low, (low + high) / 2, high]) {
      svg("path", { d: "M" + left + " " + y(z) + "H" + (left + span), class: "guide" });
      svg(
        "text",
        { x: left - 8, y: y(z) + 5, "text-anchor": "end" },
        Number(z.toFixed(graph === "steering_rad" ? 3 : 2)),
      );
    }
    for (const t of [0, 1, 2, 3]) svg("text", { x: x(t), y: 169, "text-anchor": "middle" }, t + " s");
    const i = active();
    const contacts = $("contacts");
    contacts.replaceChildren();
    for (const [k, trial] of [ref, run()].entries()) {
      const t = trial.contacts_s[0];
      const label = k ? labels[which] : "原始输入";
      const info = t != null ? "首次接触 " + seconds(t) : trial.terminal ? "运行中断" : "窗口内无接触";
      contacts.append(text("span", label + " · " + info));
      if (t != null) svg("path", { d: "M" + x(t) + " 8V145", class: k ? "hit second" : "hit" });
    }
    if (ref.observations[i]) svg("path", { d: "M" + x(ref.observations[i].time_s) + " 8V148", class: "focus" });
    lines.forEach((line, k) => {
      if (!line.length) return;
      const d = line
        .map(
          ([t, v], j) =>
            (j ? (graph === "speed" ? "L" : "H") : "M") + x(t) + (j && graph !== "speed" ? "V" : " ") + y(v),
        )
        .join("");
      svg("path", { d, class: k ? "intervention" : "reference" });
      if (line[i])
        svg("circle", {
          cx: x(line[i][0]),
          cy: y(line[i][1]),
          r: width < 620 ? 3.7 : 5,
          class: k ? "intervention" : "reference",
        });
    });
    chart.onpointerdown = (e) => {
      const b = chart.getBoundingClientRect();
      const time = ((((e.clientX - b.left) / b.width) * width - left) / span) * report.duration_s;
      const i = ref.observations.reduce(
        (best, next, j, series) => (Math.abs(next.time_s - time) < Math.abs(series[best].time_s - time) ? j : best),
        0,
      );
      jump(i);
    };
  }
  function title(r) {
    if (r.result !== "feedback_seen") return headlines[r.result];
    const i = iAt(r.first_command_s);
    const a = ref.commands[i].value,
      b = run().commands[i].value;
    if (which === "black" && a.throttle > b.throttle && report.name === "roadworld.image_probe:controller")
      return "图像置黑后，油门请求降低";
    if (which === "withheld" && a.brake > 0 && run().commands.every((c) => c.value.brake === 0))
      return "屏蔽扫描后未请求制动";
    return headlines[r.result];
  }
  function change(value) {
    which = value;
    choose("case", value);
    seek.max = Math.max(0, Math.min(ref.observations.length, run().observations.length) - 1);
    seek.disabled = +seek.max === 0;
    const r = result(),
      leader = r.first_command_s ?? r.changed_input_s ?? 0;
    $("headline").textContent = title(r);
    $("headline").dataset.outcome = r.result;
    const basis = report.signals_only ? "已过滤仿真真值字段" : "保留原插件接口中的仿真标注";
    const condition = {
      black: "把交给控制器的图像换成同尺寸黑图",
      withheld: "在控制器入口移除几何扫描",
      both: "在控制器入口同时置黑图像、移除扫描",
    };
    const compare =
      r.result === "same_commands"
        ? "在这段时间窗口里未观察到动作差异。"
        : r.first_command_s != null && r.common_deliveries && summary.repeated && r.complete
          ? "截至首次不同指令，两组收到的原始观测与车辆状态相同。"
          : "结论只覆盖已记录的样本。";
    const finding = r.result === "feedback_seen" ? "两组位姿改变后，新的观测也出现差异。" : "";
    const scope =
      r.result === "feedback_seen" && report.name === "roadworld.scan_example:controller"
        ? "回波也可能来自路面。请在「扫描制动」中移除前车复核。"
        : "";
    $("explanation").textContent = condition[value] + "。" + basis + "。" + compare + finding + scope;
    chain();
    const event = r.first_command_s != null ? "first_command_s" : "changed_input_s";
    jump(iAt(leader), $("chain").querySelector('[data-event="' + event + '"]') ? event : null);
  }
  for (const button of document.querySelectorAll("[data-case]")) button.onclick = () => change(button.dataset.case);
  for (const button of document.querySelectorAll("[data-source]"))
    button.onclick = () => {
      source = button.dataset.source;
      show($("chain").querySelector(".at")?.dataset.event);
    };
  for (const button of document.querySelectorAll("[data-graph]"))
    button.onclick = () => {
      graph = button.dataset.graph;
      plot();
    };
  window.addEventListener("resize", plot);
  seek.oninput = () => show();
  $("prev").onclick = () => jump(active() - 1);
  $("next").onclick = () => jump(active() + 1);
  $("download").disabled = false;
  $("download").onclick = () => RW.save(new Blob([raw], { type: "application/zip" }), report.world + "-policy.zip");
  $("metadata").onclick = () =>
    RW.save(new Blob([files.get("policy.json")], { type: "application/json" }), report.world + "-policy.json");
  $("road").textContent = report.world;
  $("probe-name").textContent =
    report.name === "roadworld.image_probe:controller"
      ? "亮度探针"
      : report.name === "roadworld.scan_example:controller"
        ? "扫描示例"
        : "自选控制器";
  $("contract").textContent = report.signals_only ? "总线与信号" : "原始接口";
  $("repeat").textContent = summary.repeated ? "基准复跑一致" : "基准未复现";
  $("repeat").className = summary.repeated ? "ok" : "issue";
  const type =
    report.name === "roadworld.image_probe:controller"
      ? "亮度信号探针，仅读取图像均值。用于检查接口，不代表驾驶表现。"
      : report.name === "roadworld.scan_example:controller"
        ? "扫描示例，仅读取前方窄带几何回波。"
        : "自选控制器，输入依赖由提供方说明。";
  const identity = report.identity;
  cells($("conditions"), [
    ["控制器", report.name],
    ["用途", type],
    ["起始条件", (report.camera.provider === "district" ? "实地资料重建" :
      report.synthetic ? "程序生成" : "外部导入") + " · 静止前车"],
    ["计划时长", report.duration_s + " s × 5 组"],
    ...Object.entries(runs)
      .filter(([, r]) => r.terminal)
      .map(([k, r]) => [
        { reference: "基准", repeat: "复跑", ...labels }[k],
        seconds(r.poses.at(-1).time_s) + " · " + r.terminal,
      ]),
    ["模拟器", report.simulator],
    ["相机", report.camera.provider + " · " + report.camera.width + " × " + report.camera.height],
    ...(report.camera.provider === "district" ? [
      ["相机来源", "仿真相机原帧 · " + report.camera.backend],
      ["街区资源摘要", report.camera.asset_sha256],
    ] : []),
    ["几何扫描", report.beams + " 束 / 圈"],
    ["物理步长", 1000 * report.dt + " ms"],
    ["控制步长", 1000 * report.control_step_s + " ms，随新交付图像决策"],
    ["执行器延迟", 1000 * report.delay_s + " ms"],
    ["道路版本", report.version],
    ["控制器文件", identity.provider_module_sha256],
    ["配置摘要", identity.config_sha256],
    ["记录摘要", signature],
  ]);
  $("footer").textContent =
    (crypto.subtle ? "已核对内嵌记录的 SHA-256" : "浏览器不支持摘要检查，请用命令行复核") +
    " · 只在获准的环境中保留或传递实验文件。";
  $("loading").hidden = true;
  document.querySelector("main").hidden = false;
  change(which);
})().catch((e) => {
  document.querySelector("main").hidden = true;
  const note = document.getElementById("loading");
  note.hidden = false;
  note.textContent = e.message;
});
