// One immutable maneuver, one versioned request at a time. Only the compact
// summaries stay in this tab. A detailed replay requires a fresh matching run.
RW.transfers = function (source, edit) {
  const { byId: $, text, url, json, friendly, save, scope } = RW;
  const panel = $("transfer-panel"),
    root = $("world-results"),
    status = $("transfer-status");
  const all = $("transfer-all"),
    go = $("transfer-run"),
    stop = $("transfer-stop");
  const storage = scope(source) + ".transfer";
  const endpoint = "/api/experiments/transfer",
    schema = "roadworld.transfer.v1";
  const fields = ["distance_m", "offset_m", "speed_mps", "trigger_m", "change_s", "early_brake_s", "duration_s"];
  const seconds = (t) => t.toFixed(2) + " s";
  const same = (a, b) => {
    if (a === b) return true;
    if (!a || !b || typeof a !== "object" || typeof b !== "object" || Array.isArray(a) !== Array.isArray(b))
      return false;
    return (
      Object.keys(a).length === Object.keys(b).length &&
      Object.keys(a).every((k) => Object.hasOwn(b, k) && same(a[k], b[k]))
    );
  };
  let worlds = [],
    entries = [],
    spec,
    running = false,
    cancel = false,
    opening = false;
  const selected = () => entries.filter((e) => e.checked && e.world?.available);
  const message = (s, warning = false) => {
    status.textContent = s;
    status.classList.toggle("problem", warning);
  };
  const packet = () => ({
    schema,
    ...spec,
    worlds: entries.map(({ id, title, version, checked, result, error }) => ({
      id,
      title,
      version,
      checked,
      result,
      error,
    })),
  });
  function remember() {
    try {
      sessionStorage.setItem(storage, JSON.stringify(packet()));
      return true;
    } catch {
      return false;
    }
  }
  function controls() {
    const lock = running || opening;
    const n = selected().length;
    const eligible = entries.filter((e) => e.world?.available).length;
    const prior = entries.filter((e) => e.checked && e.result).length;
    all.indeterminate = n > 0 && n < eligible;
    all.checked = !!eligible && n === eligible;
    all.disabled = lock || !eligible;
    for (const id of ["load-transfer", "transfer-close", "transfer-edit"]) $(id).disabled = lock;
    $("save-transfer").disabled = lock || !entries.length;
    $("study-export").disabled = lock || !n;
    go.disabled = lock || n === 0;
    go.hidden = running;
    go.querySelector("span").textContent = (prior ? "复跑 " : "运行 ") + n + " 个世界";
    stop.hidden = !running;
    stop.disabled = cancel;
    for (const e of entries) {
      if (e.checkbox) e.checkbox.disabled = lock || !e.world?.available;
      if (e.action) e.action.disabled = lock;
    }
  }
  function title() {
    const p = spec.maneuver;
    $("transfer-name").textContent = spec.name + " · " + (p.path === "route" ? "沿参考轨迹" : "沿起点航向");
    $("transfer-inputs").replaceChildren(
      ...[
        "初距 " + p.distance_m + " m",
        (p.offset_m > 0 ? "偏左 " : "偏右 ") + Math.abs(p.offset_m) + " m",
        "旁车 " + p.speed_mps + " m/s",
        "低于 " + p.trigger_m + " m 触发",
        "横移 " + p.change_s + " s",
        p.early_brake_s + " s 发制动指令",
        "时限 " + p.duration_s + " s",
      ].map((label) => text("span", label)),
    );
  }
  function timing(run, label) {
    const item = text("div", "", "trial");
    item.append(text("small", label));
    if (!run) {
      item.append(text("span", "未运行"));
      return item;
    }
    const hit = run.trigger_s;
    const stopped = run.termination !== "scenario_complete";
    const caption = hit != null ? seconds(hit) + " 触发" : stopped ? "停止前未触发" : "未触发";
    item.append(text("b", caption));
    const bar = text("div", "", "strip");
    const scale = (t) => Math.max(0, Math.min(100, (t * 100) / spec.maneuver.duration_s)) + "%";
    const span = text("i", "");
    span.style.width = scale(run.end_s);
    bar.append(span);
    if (stopped) bar.classList.add("stopped");
    if (hit != null) {
      const point = text("i", "", "trigger");
      point.style.left = scale(hit);
      bar.append(point);
    }
    if (run.brake_s != null) {
      const mark = text("i", "", "brake");
      mark.style.left = scale(run.brake_s);
      bar.append(mark);
    }
    const desc = [
      stopped ? seconds(run.end_s) + " 中断" : null,
      run.brake_s != null ? seconds(run.brake_s) + " 制动" : null,
      run.contact_s != null ? seconds(run.contact_s) + " 接触" : null,
    ]
      .filter(Boolean)
      .join(" · ");
    item.append(
      bar,
      text(
        "small",
        desc ||
          "最小纵距 " + (run.min_gap_m == null ? "未知" : RW.gapLabel(run.min_gap_m, spec.maneuver.trigger_m) + " m"),
      ),
    );
    return item;
  }
  function details(e, result) {
    const action = text("button", result.outcome === "completed" ? "打开回放" : "定位中断", "btn");
    e.action = action;
    action.disabled = running || opening;
    action.onclick = () => openReport(e);
    return action;
  }
  function update(e) {
    const item = e.node;
    const result = e.result;
    const phase = e.state || result?.outcome || "idle";
    item.dataset.outcome = phase;
    item.classList.toggle("unchecked", !e.checked);
    const body = e.body;
    body.replaceChildren();
    e.action = null;
    if (!result || e.state) {
      const note =
        e.state === "working" ? "正在运行两组策略…" : e.state === "queued" ? "等待运行" : e.error || "尚未运行";
      body.append(text("p", note, e.error ? "unavailable" : "waiting"));
      return;
    }
    const final = text("div", "", "verdict");
    const title = { completed: "已完成", unsupported: "起点不支持", interrupted: "已中断" }[phase];
    final.append(text("span", title));
    if (e.comparison) {
      final.append(text("small", e.comparison === "same" ? "复跑一致" : "发现差异", e.comparison));
    } else if (e.imported) {
      final.append(text("small", "清单记录"));
    }
    const actions = text("div", "", "trial-actions");
    if (phase === "unsupported") {
      body.append(text("p", result.error, "unavailable"), final);
    } else {
      body.append(timing(result.runs.approach, "正常接近"), timing(result.runs.early_brake, "提前制动"), final);
      actions.append(details(e, result));
      body.append(actions);
    }
    if (phase === "interrupted") body.append(text("p", result.error, "failure-note"));
    if (e.previous && e.comparison === "different") {
      const diff = text("p", "", "failure-note");
      const diffs = [];
      for (const [k, label] of [
        ["approach", "正常接近"],
        ["early_brake", "提前制动"],
      ]) {
        if (!same(e.previous.runs[k], result.runs[k])) diffs.push(label);
      }
      diff.textContent = (diffs.join("、") || "输入或报告摘要") + "与上次不同，当前结果已更新。";
      body.append(diff);
    }
  }
  function render() {
    title();
    root.replaceChildren();
    for (const e of entries) {
      const item = (e.node = text("div", "", "transfer-row"));
      const check = text("label", "", "road-pick");
      const box = (e.checkbox = document.createElement("input"));
      box.type = "checkbox";
      box.checked = e.checked;
      box.setAttribute("aria-label", e.title);
      box.onchange = () => {
        e.checked = box.checked;
        update(e);
        controls();
      };
      check.append(box);
      if (e.world?.available) {
        const image = new Image();
        image.alt = "";
        image.loading = "lazy";
        image.src = url("/api/road/cover.jpg", e.world);
        check.append(image);
      }
      const name = text("span", "");
      name.append(text("b", e.title), text("small", e.version?.slice(0, 10) || "未就绪"));
      name.title = e.version || e.id;
      check.append(name);
      e.body = text("div", "", "transfer-data");
      item.append(check, e.body);
      root.append(item);
      update(e);
    }
    controls();
  }
  function preset(sourceSpec, previous = null) {
    spec = sourceSpec;
    const prior = new Map((previous || []).map((r) => [r.id, r]));
    const roads = RW.onePerRoad(worlds, source);
    const extra = worlds.filter((w) => prior.has(w.id) && !roads.includes(w));
    entries = [...roads, ...extra].map((w) => {
      const old = prior.get(w.id);
      const stale = old && old.version !== w.version;
      const entry = {
        id: w.id,
        version: w.version,
        title: friendly(w),
        world: w,
        checked: w.available && (old ? !stale && old.checked : !previous),
      };
      if (stale) {
        entry.error = "版本已更换。选中后可用新版本另跑，旧数据不参与比较。";
      } else if (!w.available) {
        entry.error = "本机未就绪";
      } else if (old?.result) {
        entry.result = old.result;
        entry.imported = true;
      } else if (old?.error) entry.error = old.error;
      return entry;
    });
    if (previous) {
      for (const p of previous)
        if (!worlds.some((w) => w.id === p.id)) {
          entries.push({ id: p.id, title: p.title, version: p.version, checked: false, error: "清单中的世界未安装" });
        }
    }
    render();
    message(
      previous
        ? "已载入清单。未安装和版本不符的世界不会自动复跑。"
        : "按列表顺序逐个运行。中断或不支持的世界会单独保留。",
    );
  }
  function load(data) {
    const p = data?.maneuver;
    if (
      data?.schema !== schema ||
      !Array.isArray(data.worlds) ||
      !data.worlds.length ||
      typeof data.name !== "string" ||
      !p ||
      fields.some((k) => !Number.isFinite(p[k])) ||
      Object.keys(p).some((k) => !fields.includes(k) && !(k === "path" && p[k] === "route")) ||
      new Set(data.worlds.map((w) => w.id)).size !== data.worlds.length
    )
      throw new Error("请选择导出的跨世界清单。");
    for (const w of data.worlds) {
      const r = w.result;
      if (
        typeof w.id !== "string" ||
        typeof w.title !== "string" ||
        typeof w.checked !== "boolean" ||
        (w.version != null && typeof w.version !== "string")
      )
        throw new Error("清单缺少道路标识。");
      if (!r) continue;
      if (
        r.schema !== "roadworld.transfer-row.v1" ||
        r.world !== w.id ||
        r.version !== w.version ||
        !["completed", "interrupted", "unsupported"].includes(r.outcome) ||
        !r.runs ||
        !same(r.inputs, p) ||
        r.name !== data.name ||
        !/^[a-f0-9]{64}$/.test(r.report_sha256)
      )
        throw new Error("清单内有不同版本或不同参数的实验。");
      for (const run of Object.values(r.runs)) {
        if (
          !Number.isFinite(run.end_s) ||
          ["trigger_s", "brake_s", "contact_s", "min_gap_m"].some((k) => run[k] != null && !Number.isFinite(run[k]))
        )
          throw new Error("实验测量值无效。");
      }
    }
    preset({ name: data.name, maneuver: p }, data.worlds);
  }
  async function openReport(e) {
    if (opening || running) return;
    opening = true;
    controls();
    message("按原输入复算并检查完整报告摘要…");
    try {
      const result = await json(url(endpoint, e.world), { ...spec, open_sha256: e.result.report_sha256 });
      const { failure, id, ...row } = result;
      if (!same(row, e.result)) throw new Error("摘要以外的清单内容与本次运行不符，请复跑清单。");
      if (remember()) history.replaceState(null, "", url("/scenario-editor/", source, { panel: "last" }));
      if (id) location.assign(url("/replay.html", e.world, { run: id, view: "world" }));
      else if (failure) {
        sessionStorage.setItem(scope(e.world) + ".interruption", JSON.stringify(failure));
        location.assign(url("/scenario-editor/", e.world, { panel: "failure" }));
      }
    } catch (err) {
      message(err.message, true);
    } finally {
      opening = false;
      controls();
    }
  }
  async function run() {
    if (opening || running || !selected().length) return;
    const queue = selected();
    cancel = false;
    running = true;
    for (const e of queue) {
      e.previous = e.result;
      e.result = null;
      e.error = null;
      e.comparison = null;
      e.imported = false;
      e.state = "queued";
      update(e);
    }
    controls();
    try {
      for (const [i, e] of queue.entries()) {
        if (cancel) break;
        e.state = "working";
        update(e);
        message(i + 1 + " / " + queue.length + "　" + e.title);
        try {
          const result = await json(url(endpoint, e.world), spec);
          if (result.world !== e.id || result.version !== e.version || !same(spec.maneuver, result.inputs))
            throw new Error("返回数据与固定输入不一致。");
          e.result = result;
          if (e.previous) e.comparison = same(e.previous, result) ? "same" : "different";
        } catch (error) {
          e.error = "未取得结果 · " + error.message;
        }
        e.state = null;
        update(e);
      }
    } finally {
      for (const e of queue)
        if (e.state) {
          e.state = null;
          e.error = "本次未运行";
          update(e);
        }
      running = false;
      controls();
      const count = (k) => queue.filter((e) => e.result?.outcome === k).length;
      const equal = queue.filter((e) => e.comparison === "same").length;
      const changed = queue.filter((e) => e.comparison === "different").length;
      let result =
        "完成 " +
        count("completed") +
        "　中断 " +
        count("interrupted") +
        "　起点不支持 " +
        count("unsupported") +
        "　无结果 " +
        queue.filter((e) => !e.result).length;
      if (equal + changed) result += "　复跑一致 " + equal + "　不同 " + changed;
      if (!remember()) result += "　请导出以保留结果";
      message(result, !!changed);
    }
  }
  all.onchange = () => {
    for (const e of entries)
      if (e.world?.available) {
        e.checked = e.checkbox.checked = all.checked;
        update(e);
      }
    controls();
  };
  $("transfer-edit").onclick = () => {
    try {
      edit({ name: spec.name, ...spec.maneuver });
      panel.close();
    } catch (err) {
      message(err.message, true);
    }
  };
  $("load-transfer").onclick = () => $("transfer-file").click();
  $("transfer-file").onchange = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file || running || opening) return;
    try {
      if (file.size > 16000000) throw new Error("清单超过 16 MB。");
      const data = JSON.parse(await file.text());
      if (!running && !opening) load(data);
    } catch (err) {
      message("无法载入 · " + err.message, true);
    }
  };
  $("save-transfer").onclick = () =>
    save(new Blob([JSON.stringify(packet(), null, 2)], { type: "application/json" }), "roadworld-transfer.json");
  const study = RW.studyExport(source);
  $("study-export").onclick = () => study(spec, selected());
  go.onclick = run;
  stop.onclick = () => {
    cancel = true;
    controls();
    message("当前世界完成后停止。");
  };
  $("transfer-close").onclick = () => panel.close();
  panel.oncancel = (e) => {
    if (running || opening) e.preventDefault();
  };
  return async (doc, restore = false) => {
    const next = { name: doc.name, maneuver: doc.maneuver };
    worlds = (await json("/api/worlds")).worlds;
    if (restore && sessionStorage.getItem(storage)) {
      load(JSON.parse(sessionStorage.getItem(storage)));
    } else if (!spec || !same(next, spec)) preset(next);
    panel.showModal();
  };
};
