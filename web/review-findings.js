// Evidence summaries stay separate from the image renderer. In particular a
// displaced line or a shifted road is never treated as another driving policy.
function findings(data, ui) {
  const { report: r, runs, index, crossings, alignment } = data;
  const { el, $, set, time, signed, names, go, keys, event } = ui;
  const input = r.inputs,
    registered = r.kind === "registered",
    scan = r.kind === "scan",
    ev = r.evidence;
  const analysis = $("analysis");
  const text = (copy, cls = "") => analysis.append(el("p", copy, cls));
  const heading = (copy) => analysis.append(el("h3", copy));
  const headline = (what, why) => {
    set("headline", what);
    set("lead", why);
  };
  function note(overline, message, flag = false) {
    set("what", overline);
    set("insight", message);
    $("insight").closest("a").classList.toggle("alert", flag);
  }
  function intro(title, copy) {
    set("inspection-heading", title);
    set("inspection-note", copy);
  }
  function table(host, heads, rows) {
    const t = el("table"),
      h = t.createTHead().insertRow(),
      body = t.createTBody();
    heads.forEach((label) => h.append(el("th", label)));
    for (const row of rows) {
      const tr = body.insertRow();
      for (const value of row) {
        const td = tr.insertCell();
        td.append(value instanceof Node ? value : String(value));
      }
    }
    host.append(t);
  }
  function jump(label, n, which = 0, ref = null) {
    const b = el("button", label, "jump");
    b.title = "定位至 " + time(runs[which].frames[n].t);
    b.onclick = () => {
      go(n, which, ref);
      $("stage").scrollIntoView({ block: "center" });
    };
    return b;
  }
  function highlight(i, value) {
    const row = el("div", "", "summary");
    row.append(el("span", names[i], i ? "dot b" : "dot"), el("strong", value));
    $("highlights").append(row);
  }
  function residuals(rows) {
    const scale = Math.max(...rows.map(([, n]) => n ?? 0), 1e-7);
    const bands = el("div", "", "bands");
    for (const [n, [label, value]] of rows.entries()) {
      const row = el("div", "", n ? "band shift" : "band"),
        bar = el("div"),
        fill = el("i");
      const ok = Number.isFinite(value);
      if (ok) fill.style.width = (100 * value) / scale + "%";
      bar.append(fill);
      row.append(el("span", label), bar, el("strong", ok ? value.toFixed(3) + " m" : "证据不足"));
      bands.append(row);
    }
    analysis.append(bands);
  }
  const duration = input.duration_s + " s";
  if (scan) {
    const { cases, checks } = ev;
    const brake = cases.delivered.first_brake,
      obs = brake?.observation;
    const hit = obs?.beam;
    const contact = cases.withheld.chassis_contacts_s.at(0);
    if (!checks.solo_no_brake) {
      headline(
        "移除前车后，仍然制动",
        "无前车对照也在 " +
          time(cases.solo.first_brake.observation.time_s) +
          " 发出了制动指令。仅凭这次制动，无法认定控制器识别了前车。",
      );
    } else if (ev.all_observed) {
      headline(
        "屏蔽扫描后，两车发生接触",
        "同一控制器在收到扫描时于 " +
          time(obs.time_s) +
          " 请求制动。只在控制器入口移除扫描，车身在 " +
          time(contact) +
          " 发生接触。",
      );
    } else {
      headline("扫描干预没有复现全部预期", "四次会话分别检验重复性、扫描送达和前车是否必要。请逐项查看下方记录。");
    }
    for (const [i, key] of keys.entries()) {
      const t = cases[key].chassis_contacts_s.at(0);
      highlight(i, t == null ? duration + " 内无接触" : time(t) + " 接触");
    }
    note(
      "归因检查 · 无前车",
      checks.solo_no_brake ? "未发出制动指令" : "仍有制动，前车归因证据不足",
      !checks.solo_no_brake,
    );
    intro(
      "扫描改变了什么",
      "独立运行四次。只屏蔽交给控制器的扫描，仿真器仍然计算传感器输出。无前车组用来检查背景误触发。",
    );
    heading("逐次检查");
    table(
      analysis,
      ["会话", "制动指令", "制动生效", "首次接触"],
      ["delivered", "repeat", "withheld", "solo"].map((key, i) => {
        const run = cases[key],
          f = run.first_brake;
        return [
          ["正常接收", "重复运行", "屏蔽扫描", "无前车"][i],
          time(f?.observation.time_s),
          time(f?.effective_s),
          i === 3 ? "不适用" : time(run.chassis_contacts_s[0]),
        ];
      }),
    );
    text(checks.repeated ? "重复会话的完整记录一致。" : "重复会话的记录存在差异。");
    if (obs) {
      heading("从首次制动回看扫描");
      text(
        "命中光束在 " +
          time(hit?.beam_time_s, 4) +
          " 采样。该帧扫描于 " +
          time(obs.lidar_delivery_s) +
          " 送达，控制器在 " +
          time(obs.time_s) +
          " 请求制动。" +
          (ev.first_physics_difference_s != null
            ? "两组物理样本首次在 " + time(ev.first_physics_difference_s) + " 出现差异。"
            : "未检测到物理样本差异。"),
      );
      if (hit) {
        const n = runs[0].frames.findIndex((f) => f.t >= obs.time_s);
        if (n >= 0) analysis.append(jump("定位至指令 · " + time(obs.time_s), n, 0, { beam: true }));
      }
      text(
        (checks.triggered_by_front_actor ? "触发光束命中前车。" : "触发光束没有命中前车。") +
          (checks.solo_no_brake ? "无车对照未制动。" : "无车对照也有制动，归因证据不足。") +
          "命中对象是仿真器事后标注，控制器只接收几何观测。",
        "callout",
      );
    } else text("没有发现正常接收组的制动指令。", "callout");
    text(
      "无接触仅描述本次 " + duration + " 窗口。重复会话和无车组保存汇总，完整的两条回放轨迹来自正常接收与屏蔽扫描组。",
    );
    return;
  }

  const triggers = [event(0, "cutin_trigger"), event(1, "cutin_trigger")];
  const condition = triggers.map((e) => Boolean(e)).join(",");
  const titles = {
    "true,false": "提前制动后，切入未触发",
    "true,true": "两种策略均触发切入",
    "false,true": "仅提前制动组触发切入",
    "false,false": "两种策略均未触发切入",
  };
  const early = event(1, "brake_applied")?.time_s;
  headline(
    titles[condition],
    (early == null
      ? "输入设定在 " + time(input.early_brake_s) + " 提前制动。"
      : "提前制动组在 " + time(early) + (registered ? " 开始制动。" : " 制动生效。")) +
      "两组使用同一" +
      (registered ? "路网" : "道路") +
      "和初始条件，比较 " +
      duration +
      " 内旁车的反应。",
  );
  triggers.forEach((e, i) => highlight(i, e ? time(e.time_s) + " 触发" : duration + " 内未触发"));

  if (registered) {
    const a = ev.original,
      b = ev.shifted,
      g = ev.registration;
    const delta = ev.shift_m + " m",
      reg = "左移 " + delta;
    const same = Math.abs(ev.shifted_trigger_s - triggers[0].time_s) < 1e-7;
    const residual = (mark) => signed(mark.y_minus_interpolated_check_m);
    const threshold = input.threshold_m;
    const shifted = ev.shifted_measurements?.find((f) => f.gap < threshold)?.t;
    note(
      "路网" + reg + " · " + (same ? "触发时刻相同" : "触发时刻变化"),
      "越线横差 " + residual(a) + " → " + residual(b),
      true,
    );
    intro(
      "触发与空间位置",
      "固定正常接近策略，将路网整体" + reg + " 后复跑。这一组用来检验错位能否被发现，不参加驾驶策略排名。",
    );
    heading("路网错位对照");
    table(
      analysis,
      ["路网", "后轴距 < " + threshold + " m", "触发", "越线", "越线横差"],
      [
        ["原路网", time(event(0, "below")?.time_s), time(triggers[0].time_s), time(a.time_s), residual(a)],
        [reg, time(shifted), time(ev.shifted_trigger_s), time(b.time_s), el("strong", residual(b), "emphasis")],
      ],
    );
    text(
      "后轴间距首次低于阈值至事件回调，原路网相隔 " +
        Math.round(ev.trigger_lag_s * 1000) +
        " ms" +
        (shifted == null
          ? "。错位组缺少原始后轴记录。"
          : "，错位组相隔 " + Math.round(ev.shifted_lag_s * 1000) + " ms。") +
        "这段时差只描述物理采样与事件回调的关系。",
    );
    const idx = runs[0].frames.findIndex((f) => f.t >= a.time_s - 1e-8);
    if (idx >= 0) analysis.append(jump("检查后轴越线 · " + time(a.time_s), idx, 0, { registered: true }));
    heading("留出点横向绝对残差 · P95");
    residuals([
      ["原路网", g.held_out_abs_p95_m],
      [reg, g.shifted_left_1m_abs_p95_m],
    ]);
    text(
      "使用 " +
        g.held_out_points +
        " 个同次采集的留出点，另有 " +
        g.unsupported_points +
        " 个标记缺少路面支持。表中越线横差取旁车后轴 Y 减去同一 X 处留出分界线插值，和点集的法向残差分开计算。",
    );
    text(
      (same ? "两次触发时刻相同。仅核对事件，会漏掉本次路网错位。" : "对照中的触发时刻有变化。") +
        "留出标线可检查相对位置，无法给出绝对测绘精度。",
      "callout",
    );
    text("三维显示由原始后轴位置再估算车体中心和高度，车辆姿态含近似。几何核验使用后轴记录。");
    return;
  }

  if (!crossings) {
    note("几何核验", "缺少配套留出标线，越线证据不足");
    intro("证据覆盖范围", "本次轨迹有触发和制动记录，未附带独立于拟合过程的标线观测。");
    heading("可复核的内容");
    text(
      "可对齐两组物理样本，检查相对纵距、控制量和场景事件。输入属于" +
        (index.synthetic ? "合成道路" : "本地道路") +
        "，轨迹按车辆状态计算。",
    );
    text("没有留出标线，无法据此判断车道边界、车辆实际越线或道路的绝对空间精度。", "callout");
    return;
  }

  const ref = alignment.reference,
    lines = Object.entries(crossings.lines);
  const options = lines.filter(([, v]) => Object.keys(v.cases).length);
  const totals = (k) =>
    Object.values(crossings.lines).reduce((n, l) => n + (l.cases?.[k]?.npc.original.crossings.length || 0), 0);
  const count = totals(keys[0]);
  note("旁车中心 · 正常接近", count ? count + " 个标线交点，查看方向和留出距离" : "在拟合覆盖内未发现过线", count > 1);
  intro(
    "几何与事件分开看",
    "沿轨迹逐段检查车辆中心是否穿过拟合标线。在两次物理采样之间做线性插值，同一条线可有多个交点。",
  );
  heading("标线交点");
  if (options.length) {
    const filters = el("div", "", "filters");
    const selector = (label, pairs) => {
      const s = el("select");
      s.setAttribute("aria-label", label);
      pairs.forEach(([k, name]) => s.add(new Option(name, k)));
      filters.append(s);
      return s;
    };
    const who = selector(
      "驾驶策略",
      keys.map((k, i) => [k, names[i]]),
    );
    const actor = selector("车辆", [
      ["npc", "旁车"],
      ["ego", "自车"],
    ]);
    const edge = selector(
      "标线",
      options.map(([k]) => [k, { ego_left: "左侧标线", ego_right: "右侧标线" }[k] || k]),
    );
    edge.value = (options.find(([, v]) => v.cases[keys[0]].npc.original.crossings.length > 0) || options[0])[0];
    const block = el("div");
    function paint() {
      block.replaceChildren();
      block.append(
        el("p", [who, actor, edge].map((control) => control.selectedOptions[0].text).join(" · "), "print-selection"),
      );
      const items = crossings.lines[edge.value].cases[who.value][actor.value];
      const which = keys.indexOf(who.value);
      const end = event(which, "cutin_complete")?.time_s;
      const rows = [];
      for (const series of Object.values(items)) {
        const shift = series.shift_m;
        const title = !shift ? "原拟合" : (shift > 0 ? "左移 " : "右移 ") + Math.abs(shift) + " m";
        if (!series.crossings.length) {
          rows.push([title, "—", series.fit_samples > 0 ? "无交点" : "证据不足", "—", "—"]);
          continue;
        }
        for (const hit of series.crossings) {
          const f = hit.reference,
            seen = f.status === "bracketed";
          const late = actor.value === "npc" && hit.time_s > end;
          const direction = (hit.direction === "towards_left" ? "向左" : "向右") + (late ? " · 指令后" : "");
          rows.push([
            title,
            jump(time(hit.time_s, 3), hit.nearest_index, which, { hit, shift }),
            direction,
            seen ? f.span_m.toFixed(2) + " m" : "—",
            seen ? signed(f.normal_residual_m) : "证据不足",
          ]);
        }
      }
      table(block, ["标线", "交点时刻", "运动", "留出跨度", "法向残差"], rows);
      const base = items.original;
      block.append(
        el(
          "p",
          "拟合覆盖 " +
            base.fit_samples +
            " / " +
            crossings.samples +
            " 个时刻。恰好在线 " +
            base.exact_on_line.length +
            " 个样本，排除 " +
            base.excluded.length +
            " 段。点击交点定位到最近的物理采样。",
        ),
      );
    }
    for (const node of filters.children) node.onchange = paint;
    analysis.append(filters, block);
    paint();
  } else text("未取得足够的标记来拟合边界。");
  heading("留出点绝对残差 · P95");
  const shift = alignment.shift_m + " m";
  residuals([
    ["原拟合", ref.abs_p95_m],
    ["标线左移 " + shift, alignment.left.abs_p95_m],
    ["标线右移 " + shift, alignment.right.abs_p95_m],
  ]);
  text(
    ref.n +
      " 个点参与留出统计，" +
      alignment.outside_fit_span +
      " 个在拟合范围外，" +
      alignment.unsupported_points +
      " 个缺少接触面支持。错位对照只移动标线，不重跑策略。",
  );
  text(
    "交点记录描述中心与标线的相交，不能证明真实换道。留出跨度越大，线性插值越难反映中间的弯曲。同次采集的标记无法确定绝对测绘精度。",
    "callout",
  );
}

// A captured pixel belongs to an optical exposure, never to a simulated
// vehicle tick. Keep unsupported points selectable but do not invent a hit.
function rayPicker(data, locate) {
  const { text: el, byId: $ } = RW;
  const { alignment, report, exposures, index } = data;
  const marks = alignment || report.evidence.registration;
  const samples = marks.samples;
  if (!samples?.length) return;
  const names = { ego_left: "左侧标线", ego_right: "右侧标线", divider: "分界线", left: "左侧标线", right: "右侧标线" };
  const tag = (sample) => (sample.group === "check" ? "留出" : "拟合");
  const details = el("details");
  details.id = "pixel-rays";
  const controls = el("div", "", "filters");
  const menu = el("select");
  menu.setAttribute("aria-label", "标记像素");
  let preferred = -1;
  let supported = 0;
  for (const [n, row] of samples.entries()) {
    const label = [
      tag(row),
      "帧 " + row.frame,
      names[row.edge] || row.edge,
      "(" + row.uv.join(", ") + ")",
      row.xyz_m ? "" : "无支持",
    ];
    menu.add(new Option(label.filter(Boolean).join(" · "), n));
    if (row.xyz_m) {
      supported++;
      if (preferred < 0 && row.group === "check") preferred = n;
    }
  }
  menu.selectedIndex = Math.max(0, preferred);
  const button = el("button", "查看射线", "jump");
  button.id = "inspect-ray";
  button.hidden = !index.spatial;
  const message = el("p"),
    digest = el("code");
  function draw() {
    const row = samples[menu.selectedIndex],
      c = exposures[row.frame],
      point = row.xyz_m;
    const origin = c.world_from_camera.slice(0, 3).map((r) => r[3]);
    digest.textContent = "图像 SHA-256 · " + c.image_sha256;
    button.disabled = !point;
    message.textContent =
      "原图 " +
      c.size.join(" × ") +
      "。" +
      (point
        ? "交点 XYZ（m） " +
          point.map((v) => v.toFixed(3)).join("，") +
          "。距镜头 " +
          Math.hypot(...origin.map((x, i) => x - point[i])).toFixed(2) +
          " m。"
        : "该像素射线未命中接触网格。此处没有可定位的路面标记。");
    button.onclick = () => {
      if (!point) return;
      locate({
        origin,
        corners: [null],
        points: [point],
        ground: [null],
        label: tag(row) + "点",
        frame: row.frame,
        uv: row.uv,
      });
      $("stage").scrollIntoView({ block: "center" });
    };
  }
  menu.onchange = draw;
  controls.append(menu, button);
  details.append(
    el("summary", "查看标记像素 · " + supported + " / " + samples.length + " 个有路面支持"),
    el("p", "使用采集相机的原生标定。记录只保留像素、机位和原图摘要，无法据此判断标记是否选在真实标线上。"),
    controls,
    message,
    digest,
  );
  $("analysis").append(details);
  draw();
}
