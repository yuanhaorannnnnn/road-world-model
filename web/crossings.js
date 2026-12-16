// This check overlays independently fitted lines on an existing trajectory.
// Moving the fitted lines must never initiate a new experiment or move a car.
RW.crossingPanel = function (w, report, labels, endpoint, selected, locate) {
  const { byId: $, text, url, json, save } = RW;
  const box = text("section", "");
  box.id = "crossings";
  $("geometry").prepend(box);
  for (const btn of document.querySelectorAll('[data-do="validation"]')) btn.hidden = false;
  document.querySelector(".verify span").textContent = "标线交点";
  const selector = (title, entries) => {
    const element = text("select", "");
    element.setAttribute("aria-label", title);
    for (const [key, label] of entries) element.add(new Option(label, key));
    element.onchange = paint;
    return element;
  };
  let doc,
    marks,
    edge,
    who,
    actor,
    loading = false;
  const output = text("div", "", "cross-list");
  const signed = (value) => (value > 0 ? "+" : "") + RW.digits(value) + " m";
  const edgeName = (k) => ({ centre: "中心线", ego_left: "左侧标线", ego_right: "右侧标线" })[k] || k;
  const condition = (v) => (v === 0 ? "原拟合" : (v > 0 ? "左移 " : "右移 ") + Math.abs(v) + " m");
  const mm = (v) => RW.digits(v, 2) + " m";
  const time = (t) => RW.digits(t, 3) + " s";
  function locateLine(entry, hit) {
    $("details").close();
    locate(marks, who.value, entry.shift_m, edge.selectedOptions[0].text, hit);
  }
  function hitItem(result, hit) {
    const start = hit.indices[0],
      end = hit.indices[1];
    const ref = hit.reference;
    const row = text("div", "", "cross-hit");
    const jump = text("button", time(hit.time_s));
    const nearest = report.runs[who.value].frames[hit.nearest_index];
    jump.title = "定位至最近物理样本 " + nearest.t.toFixed(2) + " s";
    jump.dataset.at = hit.nearest_index;
    jump.onclick = () => locateLine(result, hit);
    const direction = hit.direction === "towards_left" ? "向左" : "向右";
    const delta = ref.status === "bracketed" ? signed(ref.normal_residual_m) : "证据不足";
    const status = text("b", delta);
    if (ref.status !== "bracketed") status.className = "unresolved";
    const late =
      actor.value === "npc" &&
      report.runs[who.value].events.some((e) => e.type === "cutin_complete" && e.time_s < hit.time_s);
    row.append(jump, text("span", direction + (late ? " · 指令结束后" : "")), status);
    const detail = text("details", "");
    const hint =
      ref.status === "bracketed"
        ? "留出帧 " + [...new Set(ref.frames)].join(" / ") + " · 间隔 " + mm(ref.span_m)
        : {
            outside_check_span: "超出留出点范围",
            ambiguous_checks: "同一里程有多个参考点",
            no_checks: "没有可用留出点",
          }[ref.status] || "缺少参考";
    detail.append(
      text("summary", hint),
      text(
        "p",
        "物理样本 " +
          start +
          " 与 " +
          end +
          " 之间线性插值。点击时刻定位到 " +
          nearest.t.toFixed(2) +
          " s 的记录，黄圈表示估计的交点。",
      ),
      text(
        "p",
        "交点 XY（m） " +
          hit.xyz_m
            .slice(0, 2)
            .map((a) => RW.digits(a))
            .join(", "),
      ),
    );
    if (ref.status === "bracketed") {
      const donors = ref.indices.map((i) => marks.samples[i]);
      for (const item of new Set(donors)) {
        detail.append(text("p", "帧 " + item.frame + " · 原图像素 " + item.uv.join(", ") + " · 纵向 " + mm(item.u_m)));
      }
    }
    row.append(detail);
    return row;
  }
  function paint() {
    output.replaceChildren();
    const data = doc.lines[edge.value].cases[who.value]?.[actor.value];
    if (!data) {
      output.append(text("p", "没有足够的标注来拟合这条线。"));
      return;
    }
    for (const key of ["original", "left", "right"]) {
      const result = data[key];
      const row = text("section", "", "cross-line");
      row.dataset.condition = key;
      const title = text("div", "", "cross-title");
      const overlay = text("button", "同刻叠加");
      overlay.title = "在当前物理时刻叠加标线";
      overlay.onclick = () => locateLine(result);
      title.append(
        text("b", condition(result.shift_m)),
        text("small", "范围内 " + result.fit_samples + " / " + doc.samples + " 帧"),
        overlay,
      );
      row.append(title);
      for (const hit of result.crossings) row.append(hitItem(result, hit));
      if (!result.crossings.length)
        row.append(text("p", result.fit_samples > 1 ? "拟合范围内未确认穿越" : "缺少拟合范围内的连续采样"));
      if (result.exact_on_line.length)
        row.append(text("p", result.exact_on_line.length + " 段样本恰好在线上，单独保留。"));
      if (result.excluded.length)
        row.append(text("p", "另有 " + result.excluded.length + " 次符号变化超出拟合或路面支持范围。"));
      output.append(row);
    }
  }
  function create() {
    const choices = text("div", "", "cross-pick");
    edge = selector(
      "拟合标线",
      Object.keys(doc.lines).map((k) => [k, edgeName(k)]),
    );
    who = selector("驾驶策略", Object.entries(labels));
    who.value = selected();
    actor = selector("车辆中心", [
      ["npc", "旁车中心"],
      ["ego", "自车中心"],
    ]);
    const first = Object.entries(doc.lines).find(([, v]) => v.cases.approach?.npc.original.crossings.length);
    if (first) edge.value = first[0];
    choices.append(edge, who, actor);
    const saveFile = (title, document, kind) => {
      const trigger = text("button", title, "btn");
      trigger.onclick = () =>
        save(new Blob([JSON.stringify(document, null, 2)], { type: "application/json" }), w.id + "-" + kind + ".json");
      return trigger;
    };
    const exports = text("div", "", "cross-files");
    exports.append(saveFile("导出交点", doc, "crossings"), saveFile("导出标线", marks, "alignment"));
    box.replaceChildren(
      text("h3", "车辆中心何时穿过标线？"),
      choices,
      text("p", "点选时刻查看交点。右列为交点相对同一纵向位置留出标线插值的法向差，向左为正。"),
      output,
      text("p", "错位组只平移拟合标线。车辆轨迹和驾驶决策完全相同。留出点来自同次采集，相隔较远时插值可能遗漏弯曲。"),
      exports,
    );
    paint();
  }
  return async () => {
    if (doc) {
      who.value = selected();
      paint();
      return;
    }
    if (loading) return;
    loading = true;
    box.textContent = "正在核对两车轨迹与标线…";
    try {
      const [results, samples] = await Promise.all([
        json(url(endpoint + "/crossings", w)),
        json(url("/api/road/alignment", w)),
      ]);
      if (
        !samples ||
        results.schema !== "roadworld.crossings.v1" ||
        !Object.keys(results.lines).length ||
        [results, samples].some((d) => d.world !== w.id || d.version !== w.version) ||
        results.samples !== report.runs.approach.frames.length
      )
        throw new Error("交点证据与当前道路或轨迹不符。");
      marks = samples;
      doc = results;
      create();
    } catch (error) {
      doc = null;
      box.textContent = "交点未核实。" + error.message;
    } finally {
      loading = false;
    }
  };
};
