const { byId: $, text, json } = RW;
const endpoint = "/api/objects";
const s = (id, value) => ($(id).textContent = value);
const line = (m = "") => {
  $("object-message").hidden = !m;
  s("object-message", m);
};
function matches(actor, card) {
  return !!actor.source && card.track === actor.source.track && card.source_sha256 === actor.source.sha256;
}
export async function objects({ pause, current, modify, notice }) {
  const dialog = $("object-dialog"),
    list = $("object-list"),
    host = $("object-viewport");
  let data = await json(endpoint),
    items = data.objects,
    selected = null,
    at = 0,
    viewer = null,
    ticket = 0,
    busy = false;
  if (data.errors.length) notice(data.errors.join("。"));
  const path = (key) => endpoint + "/" + selected.id + "/" + key;
  const see = (point) => {
    at = point;
    $("object-sheet").src = path(at + ".png");
    s("object-stamp", at + 1 + " / " + selected.checks);
    $("earlier").disabled = at <= 0;
    $("later").disabled = at + 1 >= selected.checks;
  };
  function controls() {
    $("attach").disabled = !selected || busy;
    $("object-open").disabled = busy;
    $("detach").disabled = busy || !current().appearance;
    list.disabled = !items.length || busy;
  }
  function render() {
    const a = current();
    $("appearance").hidden = a.id === 2;
    const item = items.find((o) => o.id === a.appearance);
    s("object-name", item ? item.name + " · 高斯" : "车漆与模板");
  }
  function reset(kind = "surface") {
    dialog
      .querySelectorAll("[data-object-mode]")
      .forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.objectMode === kind)));
    viewer?.anchors(kind === "anchors");
  }
  async function show(key) {
    const turn = ++ticket;
    line();
    selected = items.find((o) => o.id === key) || items.find((o) => matches(current(), o)) || items[0];
    list.replaceChildren();
    if (!selected) list.append(new Option("未载入外观", ""));
    for (const item of items)
      list.append(
        new Option(
          item.name + (matches(current(), item) ? " · 同一轨迹" : "") + (item.ephemeral ? " · 临时" : ""),
          item.id,
        ),
      );
    if (selected) list.value = selected.id;
    for (const id of ["object-study", "object-show", "object-summary", "object-viewport"]) $(id).hidden = !selected;
    $("object-empty").hidden = !!selected;
    $("object-angle").hidden = !selected?.bearings?.length;
    $("object-origin-view").hidden = !selected?.bearings?.length;
    dialog.querySelector(".object-view-buttons").hidden = !selected;
    $("object-fit").hidden = !data.fit;
    controls();
    if (!selected) return;
    s(
      "object-origin",
      selected.count.toLocaleString() +
        " 个高斯 · " +
        selected.training +
        " 张拟合图 · " +
        selected.checks +
        " 张留出图",
    );
    const ref =
      selected.silhouette === "box_constrained_motion"
        ? "联合掩码与测点投影圈定的前景可能包含背景。"
        : selected.geometry === "authored_surface"
          ? "外观和几何来自同一合成模型。"
          : "使用采集包中的掩码与测点。";
    s("object-limit", ref + "检查时刻不参与拟合。方向权重只影响驾驶画面，偏离采集视角时会更多使用车漆。");
    const labels = selected.summary.guided
      ? ["原图", "高斯", "源图融合", "错位 0.5 m"]
      : ["原图", "初始化", "高斯", "错位 0.5 m"];
    dialog.querySelector(".object-stages").replaceChildren(...labels.map((v) => text("span", v)));
    const metrics = $("object-scores");
    metrics.replaceChildren();
    for (const [name, title] of [
      ["fit", "高斯"],
      ...(selected.summary.guided ? [["guided", "源图融合"]] : [["before", "初始"]]),
      ["shifted", "错位"],
    ]) {
      const metric = text("div"),
        value = selected.summary[name]?.foreground_mae;
      metric.append(text("small", title), text("strong", Number.isFinite(value) ? value.toFixed(2) : "—"));
      metrics.append(metric);
    }
    $("object-download").href = path("result.zip");
    $("object-sheet").hidden = false;
    see(0);
    host.style.opacity = 0;
    try {
      const [{ mountActor }, raw] = await Promise.all([
        import("/preview/actor.bundle.js"),
        fetch(path("points.f32")).then((r) => {
          if (!r.ok) throw new Error("未能载入测点");
          return r.arrayBuffer();
        }),
      ]);
      if (turn !== ticket || !dialog.open) return;
      viewer ??= mountActor(host);
      viewer.load(raw, selected.count, selected.size_m, selected.bearings, (angle, weight) => {
        s("object-angle", "距最近视角 " + Math.round(angle) + "° · 方向权重 " + Math.round(weight * 100) + "%");
      });
      host.style.opacity = 1;
      reset();
    } catch (e) {
      if (turn === ticket) line("三维对象预览暂不可用。" + e.message);
    }
  }
  $("object-sheet").onerror = () => {
    $("object-sheet").hidden = true;
    line("未找到留出的对照图。");
  };
  $("appearance").onclick = () => {
    pause();
    s("object-for", "· " + current().name);
    dialog.showModal();
    show(current().appearance);
  };
  dialog.onclose = () => {
    ticket++;
    viewer?.destroy();
    viewer = null;
    render();
  };
  dialog.oncancel = (e) => {
    if (busy) e.preventDefault();
  };
  $("earlier").onclick = () => see(at - 1);
  $("later").onclick = () => see(at + 1);
  $("object-front").onclick = () => viewer?.reset(1);
  $("object-origin-view").onclick = () => viewer?.reset();
  $("object-back").onclick = () => viewer?.reset(-1);
  for (const b of dialog.querySelectorAll("[data-object-mode]")) b.onclick = () => reset(b.dataset.objectMode);
  list.onchange = () => show(list.value);
  $("attach").onclick = () => {
    modify((a) => (a.appearance = selected.id));
    dialog.close();
  };
  $("detach").onclick = () => {
    modify((a) => delete a.appearance);
    dialog.close();
  };
  $("object-open").onclick = () => $("object-file").click();
  $("object-file").onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    if (file.size > 32 * 1024 ** 2) {
      line("需要小于 32 MiB 的 ZIP 采集包。");
      return;
    }
    busy = true;
    controls();
    dialog.querySelector(".close").disabled = true;
    line("正在用多时刻观测拟合车身，并用留出图像核对…");
    try {
      const response = await fetch(endpoint + "/fit", {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: file,
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "外观拟合未完成。");
      items = (await json(endpoint)).objects;
      await show(result.id);
      line("外观已拟合。旋转查看未覆盖的方向，再决定是否用于此车。");
    } catch (e) {
      line(e.message);
    } finally {
      busy = false;
      controls();
      dialog.querySelector(".close").disabled = false;
    }
  };
  function match(doc) {
    let n = 0;
    for (const a of doc.actors) {
      const found = items.filter((card) => matches(a, card));
      if (found.length !== 1 || a.appearance) continue;
      a.appearance = found[0].id;
      n++;
    }
    return n;
  }
  return { render, match };
}
