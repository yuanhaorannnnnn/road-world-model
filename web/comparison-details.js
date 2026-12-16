// Keep event timestamps, physical observations and geometric evidence separate.
RW.comparisonDetails = function (report, w, { seek, compare, endpoint, selected, locate }) {
  const { byId: $, text, save, icon } = RW;
  const inputs = report.inputs,
    registered = report.kind === "registered";
  const scan = report.kind === "scan";
  const threshold = scan ? null : (inputs.threshold_m ?? inputs.trigger_m);
  const gapLabel = (gap) => RW.gapLabel(gap, threshold);
  const labels = RW.caseNames(report.kind);
  const keys = Object.keys(labels);
  const along = report.gap_basis === "route_centers";
  const basis = registered ? "后轴间距" : along ? "轨迹纵距" : "中心纵距";
  const eventLabels = {
    below: basis + "小于 " + (inputs.threshold_m ?? inputs.trigger_m) + " m",
    scan_delivered: "触发扫描送达",
    brake_command: scan ? "发出制动指令" : "发出提前制动指令",
    brake_applied: scan ? "制动生效" : registered ? "提前制动" : "提前制动生效",
    speed_regulation: "调速制动",
    cutin_trigger: "触发切入",
    cross: "后轴越线",
    cutin_complete: registered ? "换道完成" : "切入完成",
    chassis_collision: "车身接触",
  };
  const name = (e) => eventLabels[e.type] || e.type;
  const row = (root, k, v) => root.append(text("dt", k), text("dd", v));
  const fmtM = (x) => x.toFixed(2) + " m",
    time = (v) => v.toFixed(2) + " s";
  const trigger = (k) => report.runs[k].events.find((e) => e.type === (scan ? "brake_applied" : "cutin_trigger"));
  const describe = (k) => {
    if (!scan) return trigger(k) ? time(trigger(k).time_s) + " 触发切入" : inputs.duration_s + " s 内未触发";
    const collision = report.runs[k].events.find((e) => e.type === "chassis_collision");
    return collision ? time(collision.time_s) + " 车身接触" : inputs.duration_s + " s 内无接触";
  };
  function list(root, rows) {
    const dl = text("dl", "");
    for (const [k, v] of rows) row(dl, k, v);
    root.append(dl);
    return dl;
  }
  const summary = $("summary"),
    geometry = $("geometry");
  const a = report.runs[keys[0]],
    b = report.runs[keys[1]];
  summary.append(
    text("h3", RW.friendly(w) + " · " + (scan ? "观测对照" : registered ? "车道配准实验" : "偏移切入实验")),
  );
  if (scan) RW.scanDetails(report, { summary, geometry, list, compare });
  else {
    const common = [
      ["仿真", report.simulator],
      ["状态采样", (1 / report.dt).toFixed(0) + " Hz"],
      [
        "距离",
        registered
          ? "沿拟合道路方向的后轴间距"
          : along
            ? "两车中心投影到参考轨迹后的水平弧长差"
            : "沿初始航向的双车中心投影差",
      ],
      ["旁车纵向速度", (inputs.speed_mps ?? inputs.npc_speed_mps) + " m/s"],
      ["触发距离", (inputs.threshold_m ?? inputs.trigger_m) + " m"],
      ["计划制动", time(inputs.early_brake_s)],
      ["运行时限", time(inputs.duration_s)],
      ["制动前一致样本", report.matched_prefix_samples + " 组"],
    ];
    if (registered) common.push(["跨过间距阈值至触发回调", (report.evidence.trigger_lag_s * 1000).toFixed(0) + " ms"]);
    else
      common.push(
        ["初始纵距", fmtM(inputs.distance_m)],
        ["横向偏移", fmtM(inputs.offset_m) + "（左正右负）"],
        ["控制周期", report.control_step_s * 1000 + " ms"],
        ["执行延迟", report.actuator_delay_s * 1000 + " ms"],
        ["切入用时", time(inputs.change_s)],
      );
    list(summary, common);
    summary.append(
      text(
        "p",
        registered
          ? "归档实验以 esmini 编排旁车，PhysX 推进自车。回放画面按轨迹重渲染，车高参考网格，末帧沿用最后姿态。间距按同一物理时刻计算，触发回调与跨过间距阈值的时差不代表制动延迟。"
          : "两组参考控制器直接读取车辆状态，使用同一物理后端和执行延迟。画面按需重渲染，未用于控制决策。" +
              (along
                ? "旁车按参考轨迹等弧长前进，按余弦曲线横移。自车转向参考前方 4 m 处的航向。"
                : "旁车沿初始方向匀速前进，按余弦曲线横移。"),
      ),
    );
  }
  summary.append(text("p", basis + "不等于车身净距。重渲染只供观察，视点偏离采集轨迹时可能出现空洞或模糊。"));
  const version = text("details", "");
  version.append(text("summary", "数据版本与轨迹摘要"));
  const hashes = [
    ["世界 ID", w.id],
    ["道路包", w.version],
    [labels[keys[0]], a.trajectory_sha256],
    [labels[keys[1]], b.trajectory_sha256],
  ];
  if (registered) hashes.push(["原始实验", report.evidence.summary_sha256]);
  list(version, hashes);
  version.append(
    text(
      "p",
      registered ? "SHA-256 对应输入道路包、两组原始 CSV 和验证汇总。" : "SHA-256 对应输入道路包和各组物理位姿序列。",
    ),
  );
  summary.append(version);
  if (!registered) {
    const button = text("button", "按相同输入复跑", "btn");
    button.id = "repeat";
    const result = text("div", "");
    result.id = "repeat-result";
    result.setAttribute("role", "status");
    button.onclick = async () => {
      button.disabled = true;
      result.textContent = "正在重新运行两组驾驶策略…";
      try {
        RW.describeRepeat(result, await RW.repeat(report, w), w);
      } catch (error) {
        result.textContent = error.message;
      } finally {
        button.disabled = false;
        result.scrollIntoView({ block: "nearest" });
      }
    };
    summary.append(button, result);
  }
  function jump(e, key) {
    const button = text("button", name(e));
    button.append(text("b", time(e.time_s)));
    button.onclick = () => {
      $("details").close();
      seek(e.time_s, key);
    };
    return button;
  }
  for (const key of keys) {
    const run = report.runs[key],
      box = text("div", "", "eventList");
    box.append(text("h3", labels[key]));
    for (const e of run.events) box.append(jump(e, key));
    const counts = run.frames.slice(1).map((f) => f.contacts);
    const min = counts.length && counts.every(Number.isInteger) ? Math.min(...counts) : null;
    const hits = run.events.filter((e) => e.type === "chassis_collision").length;
    box.append(
      text(
        "p",
        describe(key) +
          " · 最小" +
          basis +
          " " +
          gapLabel(run.min_gap) +
          " m · " +
          hits +
          " 次车身接触事件" +
          (min == null ? "" : " · 最少 " + min + " 轮接地"),
      ),
    );
    $("events").append(box);
  }
  let checkCrossings;
  if (!registered && !scan) {
    geometry.append(text("h3", "车道位置缺少独立核验"));
    geometry.append(
      text(
        "p",
        (along ? "本次实验沿地面参考轨迹计算纵距和横向偏移。" : "本次实验按起点航向和横向偏移运行。") +
          "可以比较两种控制策略的轨迹和触发时刻，无法判断是否在真实车道分界线上完成换道。",
      ),
    );
    if (along) {
      geometry.append(text("h3", "自车偏离参考轨迹的最大横向距离"));
      list(
        geometry,
        keys.map((k) => [labels[k], fmtM(Math.max(...report.runs[k].frames.map((f) => Math.abs(f.ego_offset_m))))]),
      );
      geometry.append(text("p", "该值描述控制器跟随参考轨迹的情况，不能用来推断道路重建或车道配准精度。"));
    }
    if (w.alignment) {
      checkCrossings = RW.crossingPanel(w, report, labels, endpoint, selected, locate);
      const link = text("a", "查看同次采集的标线检查", "btn");
      link.href = RW.url("/preview/", w, { inspect: "lanes" });
      geometry.append(
        text("p", "本次使用 " + w.alignment.checks + " 个可比较的标线留出点。拟合标线未参与运动控制。"),
        link,
      );
    }
    if (w.registered) {
      const link = text("a", "查看同一道路的车道配准实验", "btn");
      link.href = RW.url("/replay.html", w, { run: "registered", view: "world" });
      geometry.append(link);
    }
  } else if (registered) {
    const evidence = report.evidence,
      reg = evidence.registration;
    const residual = (value) => (value >= 0 ? "+" : "") + value.toFixed(3) + " m";
    const d0 = residual(evidence.original.y_minus_interpolated_check_m);
    const d1 = residual(evidence.shifted.y_minus_interpolated_check_m);
    geometry.append(text("h3", "路网错位后，切入是否仍然触发？"));
    const table = text("table", "");
    const nominal = trigger("approach").time_s;
    const control = evidence.shifted_measurements;
    const at = (frames, t) => frames.find((f) => Math.abs(f.t - t) < 1e-7);
    const below = (frames) => frames.find((f) => f.gap < inputs.threshold_m);
    const lag = (value) => Math.round(value * 1000) + " ms";
    for (const [i, values] of [
      ["核验项", "原路网", "左移 " + evidence.shift_m + " m"],
      ...(control
        ? [["同刻纵距低于 " + inputs.threshold_m + " m", time(below(a.frames).t), time(below(control).t)]]
        : []),
      ["触发回调", time(nominal), time(evidence.shifted_trigger_s)],
      ...(control
        ? [
            ["两者时差", lag(evidence.trigger_lag_s), lag(evidence.shifted_lag_s)],
            [
              "触发时同刻纵距",
              gapLabel(at(a.frames, nominal).gap) + " m",
              gapLabel(at(control, evidence.shifted_trigger_s).gap) + " m",
            ],
          ]
        : []),
      ["后轴越线", time(evidence.original.time_s), time(evidence.shifted.time_s)],
      ["越线横向差", d0, d1],
    ].entries()) {
      const tr = text("tr", "");
      for (const value of values) tr.append(text(i ? "td" : "th", value));
      table.append(tr);
    }
    geometry.append(
      table,
      text("p", "错位组是负对照，沿用正常接近策略。两组都能触发，事件时间无法单独证明车道对齐。"),
      text(
        "p",
        "同刻纵距取物理步完成后的两车后轴位置。esmini 收到的是上一步自车状态。横向差为越线位置 Y 减去同一 X 处留出分界线的插值。",
      ),
    );
    const toggle = text("button", "查看错位轨迹与留出点", "btn primary");
    toggle.insertAdjacentHTML("afterbegin", icon("measure"));
    toggle.id = "show-shift";
    toggle.onclick = () => {
      $("details").close();
      compare(evidence.original.time_s);
    };
    geometry.append(toggle, text("h3", "留出标线 · 横向绝对残差 P95"));
    list(
      geometry,
      Object.entries({ left: "左边线", divider: "分界线", right: "右边线" }).map(([id, k]) => {
        const item = reg.held_out_by_edge[id];
        return [k, item ? item.abs_p95_m.toFixed(3) + " m · " + item.n + " 点" : "缺少观测"];
      }),
    );
    const fit = reg.samples.filter((s) => s.group === "fit" && s.xyz_m).length;
    geometry.append(
      text(
        "p",
        fit +
          " 个拟合点，" +
          reg.held_out_points +
          " 个检查点，" +
          reg.unsupported_points +
          " 个无网格支持。检查点来自同次采集，可能重复覆盖同一段标线。越线位置来自插值，缺少独立测量和精度预算。",
      ),
    );
    document.querySelectorAll('[data-do="validation"]').forEach((button) => (button.hidden = false));
    document.querySelector(".verify span").textContent = d0 + " → " + d1;
  }
  function tab(id) {
    if (id === "geometry") void checkCrossings?.();
    for (const b of document.querySelectorAll("[data-tab]")) {
      const selected = b.dataset.tab === id;
      b.setAttribute("aria-pressed", String(selected));
      $(b.dataset.tab).hidden = !selected;
    }
    if (!$("details").open) $("details").showModal();
    $("details").scrollTop = 0;
  }
  for (const b of document.querySelectorAll("[data-tab]")) b.onclick = () => tab(b.dataset.tab);
  function exportFile(format) {
    const slug = (w.id + "-" + (report.id || report.kind)).replace(/[^a-zA-Z0-9_.-]/g, "_");
    if (format === "json") {
      save(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }), slug + ".json");
    } else {
      const extra = along ? ["ego_station_m", "ego_offset_m", "npc_station_m", "npc_offset_m"] : [];
      const axles = registered && report.evidence.shifted_measurements;
      const raw = ["ego_rear_x_m", "ego_rear_y_m", "npc_rear_x_m", "npc_rear_y_m", "feed_gap_m"];
      const rear = (f) => [...f.ego_rear_xy, ...f.npc_rear_xy, f.feed_gap_m];
      const columns = [
        "gap_m",
        "speed_mps",
        "brake",
        "throttle",
        "steering_rad",
        "wheel_contacts",
        ...extra,
        ...(axles ? raw : []),
        ...["ego", "npc"].flatMap((r) => ["x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"].map((k) => r + "_" + k)),
      ];
      const rows = [
        [
          "time_s",
          "gap_basis",
          ...keys.flatMap((k) => columns.map((c) => k + "_" + c)),
          ...(axles ? ["gap_m", ...raw].map((k) => "shift_control_" + k) : []),
        ].join(","),
      ];
      for (const [i, f] of a.frames.entries()) {
        rows.push(
          [
            f.t,
            report.gap_basis,
            ...[f, b.frames[i]].flatMap((g) => [
              g.gap,
              g.speed,
              g.brake,
              g.throttle,
              g.steering_rad,
              g.contacts,
              ...extra.map((k) => g[k]),
              ...(axles ? rear(g) : []),
              ...g.ego,
              ...g.npc,
            ]),
            ...(axles ? [axles[i].gap, ...rear(axles[i])] : []),
          ].join(","),
        );
      }
      save(new Blob([rows.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" }), slug + ".csv");
    }
    $("export").close();
  }
  return { tab, exportFile, describe, name, labels, basis, trigger, keys, gapLabel };
};
