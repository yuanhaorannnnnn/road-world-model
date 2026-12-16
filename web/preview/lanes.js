RW.laneInspector = async function (world, viewer, survey) {
  const { byId: $, text, url, json, save } = RW;
  const data = await json(url("/api/road/alignment", world));
  if (!data || data.version !== world.version || data.world !== world.id) throw new Error("标线核验与当前世界不匹配。");
  const fmt = (res) => (res == null ? "—" : res.toFixed(3) + " m");
  const signed = (x) => (x >= 0 ? "+" : "") + fmt(x);
  const labels = { centre: "中心线", ego_left: "左边线", ego_right: "右边线" };
  const results = document.querySelector(".lane-key");
  let value = 0;
  function selected(show) {
    $("lanes").hidden = !show;
    results.hidden = !show;
    document.querySelector(".probe").hidden = show;
    $("lanes-tab").setAttribute("aria-pressed", String(show));
    $("surface-tab").setAttribute("aria-pressed", String(!show));
    if (show) survey();
    viewer.lanes(show ? data : null, value, true);
  }
  $("inspector-tabs").hidden = false;
  $("lanes-tab").onclick = () => selected(true);
  $("surface-tab").onclick = () => selected(false);
  $("line-stats").textContent =
    world.alignment.edges + " 条有检查点的标线 · " + data.reference.n + " 个可比点。下方为横向绝对残差 P95。";
  $("control").textContent = {
    insufficient_evidence: "缺少同一标线上的区间内检查点，无法比较。",
    both_increased: "两侧错位后的残差都增大。这里只移动拟合线，没有改变车辆控制。",
    not_separated: "至少一个错位方向的残差没有增大，本次检查无法区分这两种情况。",
  }[data.relative_control];
  const notes = $("exclusions");
  for (const [key, summary] of Object.entries(data.boundaries)) {
    const line = text("div", labels[key] || key);
    line.append(
      text(
        "b",
        summary.held_out?.n ? fmt(summary.held_out.abs_p95_m) + " · " + summary.held_out.n + " 点" : "证据不足",
      ),
    );
    notes.append(line);
  }
  notes.append(
    text(
      "p",
      [
        data.fitted_points + " 个拟合点",
        data.unsupported_points + " 个无网格支持",
        data.outside_fit_span + " 个超出拟合区间",
        data.insufficient_fit ? data.insufficient_fit + " 个缺少拟合条件" : "",
      ]
        .filter(Boolean)
        .join("，") + "。",
    ),
  );
  const buttons = [];
  function choose(shift) {
    value = shift;
    for (const b of buttons) b.setAttribute("aria-pressed", String(+b.dataset.shift === shift));
    viewer.lanes(data, shift);
    $("checks").replaceChildren();
    for (const sample of data.samples.filter((s) => s.group === "check")) {
      const row = text(
        "button",
        (labels[sample.edge] || sample.edge) + " · 帧 " + sample.frame + " · y " + sample.uv[1] + " px",
      );
      const code = sample.status;
      row.append(
        text(
          "b",
          code === "check"
            ? signed(sample.error_m - shift)
            : code === "outside_fit_span"
              ? "区间外"
              : code === "no_surface"
                ? "无支持"
                : "证据不足",
        ),
      );
      row.disabled = !sample.xyz_m;
      row.title = "像素 " + sample.uv.join(", ") + " · " + (row.disabled ? "未命中" : "定位到检查点");
      row.onclick = () => {
        for (const other of $("checks").children) other.setAttribute("aria-pressed", String(other === row));
        viewer.focusPoint(sample.xyz_m);
      };
      $("checks").append(row);
    }
  }
  for (const [key, caption, d] of [
    ["reference", "原拟合", 0],
    ["left", "左移 " + data.shift_m + " m", data.shift_m],
    ["right", "右移 " + data.shift_m + " m", -data.shift_m],
  ]) {
    const button = text("button", caption);
    button.dataset.shift = d;
    button.append(text("b", fmt(data[key].abs_p95_m)));
    button.disabled = !data.reference.n;
    button.onclick = () => choose(d);
    buttons.push(button);
    $("shifts").append(button);
  }
  $("save-alignment").onclick = () =>
    save(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }), world.id + "-alignment.json");
  choose(0);
  selected(RW.params.get("inspect") === "lanes");
};
