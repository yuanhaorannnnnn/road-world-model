import { label } from "./marking-data.mjs";
const { byId: $, text, url } = RW;
const offset = (v) => (v == null ? "—" : (v > 0 ? "+" : "") + v.toFixed(3) + " m");
const caption = { no_surface: "无接触面", outside_fit_span: "区间外", insufficient_fit: "拟合点不足", fit: "用于拟合" };
const source = { original: "reference", left: "left", right: "right" };
const residual = { original: "error_m", left: "left_error_m", right: "right_error_m" };
export function showResults(world, report, chooseSample, redraw) {
  const a = report.alignment,
    cross = report.crossings;
  const view = { condition: "original", filter: "" };
  const edges = Object.keys(a.boundaries);
  const filter = $("line-filter");
  filter.replaceChildren(new Option("全部标线", ""), ...edges.map((name) => new Option(label(name), name)));
  $("score-count").textContent = a.reference.n + " 个可比点";
  $("verdict").textContent = {
    both_increased: "原拟合的留出误差较小，向两侧移位后均增大。",
    insufficient_evidence: "没有同名标线在拟合范围内的留出点，暂时无法比较。",
    not_separated: "至少一个方向的移位没有增大误差，这组观测不足以区分错位。",
  }[a.relative_control];
  const excluded = [
    ["unsupported_points", "无接触面"],
    ["outside_fit_span", "区间外"],
    ["insufficient_fit", "拟合点不足"],
  ]
    .filter(([key]) => a[key] > 0)
    .map(([key, name]) => name + " " + a[key])
    .join(" · ");
  $("scope-note").textContent =
    "全部 " +
    a.samples.length +
    " 点 · 参与拟合 " +
    a.fitted_points +
    " · 可比留出 " +
    a.reference.n +
    (excluded ? " · " + excluded : "");
  for (const button of document.querySelectorAll("[data-condition]")) {
    const name = button.dataset.condition;
    const v = a[source[name]].abs_p95_m;
    button.querySelector("b").textContent = v == null ? "—" : v.toFixed(3) + " m";
    button.onclick = () => {
      view.condition = name;
      paint();
    };
  }
  $("run-check").hidden = !cross;
  function crossings() {
    if (!cross) return;
    const who = $("branch").value,
      actor = $("vehicle").value;
    const host = $("hits");
    host.replaceChildren();
    const ordered = [];
    let count = 0,
      excluded = 0,
      available = 0,
      touches = 0;
    for (const name of edges) {
      if (view.filter && name !== view.filter) continue;
      const row = cross.lines[name].cases[who]?.[actor]?.[view.condition];
      if (!row) continue;
      available += row.fit_samples;
      touches += row.exact_on_line.length;
      excluded += row.excluded.length;
      for (const hit of row.crossings) {
        const ref = hit.reference;
        const a = text("a", "", "hit");
        a.href = url("/replay.html", world, {
          run: report.run.id,
          sample: hit.nearest_index,
          branch: who,
          view: "world",
        });
        a.target = "_blank";
        a.rel = "noopener";
        a.title = "在新页查看最近的物理样本。标注预览不会写入回放。";
        const h = text("span", label(name) + " · " + hit.time_s.toFixed(3) + " s");
        h.append(
          text(
            "small",
            ref.status === "bracketed" ? "相对留出插值 " + offset(ref.normal_residual_m) : "缺少可比留出插值",
          ),
        );
        const jump = text("span", "最近帧 ↗");
        a.append(h, jump);
        ordered.push({ time: hit.time_s, link: a });
        count++;
      }
    }
    for (const item of ordered.sort((a, b) => a.time - b.time)) host.append(item.link);
    if (!count) host.append(text("p", available ? "拟合范围内未确认穿越。" : "轨迹与拟合线缺少共同范围。", "fine"));
    if (excluded || touches)
      host.append(
        text("p", ["排除 " + excluded + " 次区间外或缺地面的变化", "恰好在线 " + touches + " 段"].join(" · "), "fine"),
      );
    host.append(text("p", report.run.name + " · 最近帧仅定位车辆，回放保留原有证据。", "fine"));
  }
  function paint() {
    $("shift-tag").textContent = { original: "原拟合", left: "拟合线左移 1 m", right: "拟合线右移 1 m" }[
      view.condition
    ];
    for (const b of document.querySelectorAll("[data-condition]"))
      b.setAttribute("aria-pressed", String(b.dataset.condition === view.condition));
    view.filter = filter.value;
    const box = $("held");
    box.replaceChildren();
    const rows = a.samples.filter((s) => s.group === "check" && (!view.filter || view.filter === s.edge));
    for (const sample of rows) {
      const b = text("button", "", "mark-row");
      const name = text("b", label(sample.edge));
      name.append(text("small", sample.frame + " · " + sample.uv.join(", ")));
      b.append(
        name,
        text("span", sample.status === "check" ? offset(sample[residual[view.condition]]) : caption[sample.status]),
      );
      b.dataset.state = sample.status;
      b.onclick = () => {
        chooseSample(sample);
        for (const row of box.children) row.setAttribute("aria-pressed", String(row === b));
      };
      box.append(b);
    }
    if (!rows.length) box.append(text("p", "还没有对应的留出标注。", "fine"));
    crossings();
    redraw(view);
  }
  $("branch").onchange = $("vehicle").onchange = crossings;
  filter.onchange = paint;
  paint();
}
