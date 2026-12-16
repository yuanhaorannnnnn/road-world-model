(async function study() {
  const { byId: $, text: el } = RW;
  const put = (id, text) => ($(id).textContent = text);
  const press = (node, active) => node.setAttribute("aria-pressed", String(active));
  const seconds = (n) => n.toFixed(2) + " s";
  const sign = (n) => (n > 0 ? "+" : "") + n + " m";
  const side = (p) => (p.offset_m > 0 ? "左" : "右");
  const path = (p) => (p.path === "route" ? "参考轨迹" : "起点航向");
  const label = (p) => "沿" + path(p) + " · 旁车在" + side(p) + "侧 " + Math.abs(p.offset_m) + " m";
  const fields = [
    ["distance_m", "初始纵距", "m"],
    ["speed_mps", "旁车速度", "m/s"],
    ["offset_m", "横向偏移", "m"],
    ["trigger_m", "触发纵距", "m"],
    ["change_s", "横移用时", "s"],
    ["early_brake_s", "提前制动请求", "s"],
  ];
  const desc = (list, k, v) => {
    const item = el("div");
    item.append(el("dt", k), el("dd", v));
    list.append(item);
  };
  const data = await readStudy();
  const {
    columns: cols,
    doc: { worlds },
  } = data;
  const simCount = worlds.length * cols.length;
  const matrix = $("matrix");
  const cells = [];
  const titles = worlds.map((w) => w.title || w.id);
  const trialName = cols[0].name;
  const sameInputs = cols.every(
    (c) =>
      Object.entries(c.maneuver).every(([k, v]) => k === "path" || k === "offset_m" || cols[0].maneuver[k] === v) &&
      Math.abs(c.maneuver.offset_m) === Math.abs(cols[0].maneuver.offset_m),
  );
  let pass = 0,
    wi,
    ci,
    row,
    rev = 0,
    pinned = null,
    requestedArm = null,
    configuring = false;
  const rowAt = (i, j) => cols[j].rows[i].passes[pass];
  function alternate(p, q) {
    const keys = new Set([...Object.keys(p), ...Object.keys(q)]);
    const diff = Array.from(keys).filter((k) => p[k] !== q[k]);
    if (diff.length !== 1) return;
    const key = diff[0];
    if (key === "path") return "沿" + path(q);
    if (key === "offset_m" && p[key] === -q[key]) return "旁车从" + side(q) + "侧切入";
    if (key === "duration_s") return "时限 " + q[key] + " s";
    const line = fields.find((x) => x[0] === key);
    if (line) return line[1] + " " + q[key] + " " + line[2];
  }
  function initial() {
    // Prefer two directly comparable results that expose a change of outcome.
    // Otherwise use the first complete pair, then any observed prefix.
    let best = -1,
      spot = [0, 0];
    for (const [i] of worlds.entries())
      for (const [j, c] of cols.entries()) {
        const r = rowAt(i, j);
        const other = cols.some((v, k) => alternate(c.maneuver, v.maneuver) && rowAt(i, k).outcome === "interrupted");
        const score = r.outcome === "completed" ? (other ? 3 : 2) : r.outcome === "interrupted" ? 1 : 0;
        if (score > best) {
          best = score;
          spot = [i, j];
        }
      }
    return spot;
  }
  function resultLabel(r) {
    if (r.outcome === "unsupported") return "缺条件";
    if (r.outcome === "interrupted") return seconds(r.time_s) + " 中断";
    const t = r.runs.approach.trigger_s;
    return t == null ? "未触发" : seconds(t) + " 触发";
  }
  function table() {
    const head = matrix.createTHead().insertRow();
    head.append(el("th", "世界 / 条件"));
    matrix.style.minWidth = (cols.length <= 4 ? 70 + cols.length * 58 : 120 + cols.length * 76) + "px";
    for (const [j, c] of cols.entries()) {
      const p = c.maneuver;
      const th = el("th", path(p));
      th.scope = "col";
      th.append(el("b", (sameInputs ? "" : j + 1 + " · ") + side(p) + "侧"));
      th.title = label(p);
      head.append(th);
    }
    const body = matrix.createTBody();
    for (const [i, w] of worlds.entries()) {
      const tr = body.insertRow();
      const th = el("th", titles[i]);
      th.scope = "row";
      th.title = w.id;
      tr.append(th);
      const line = [];
      for (const [j] of cols.entries()) {
        const b = el("button");
        b.dataset.world = String(i);
        b.dataset.column = String(j);
        b.onclick = () => select(i, j, { scroll: true });
        b.onkeydown = (e) => {
          const dir = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key];
          if (!dir) return;
          e.preventDefault();
          cells[i + dir[0]]?.[j + dir[1]]?.focus();
        };
        line.push(b);
        tr.insertCell().append(b);
      }
      cells.push(line);
    }
  }
  function fillTable() {
    let different = 0;
    const outcomes = { completed: 0, interrupted: 0, unsupported: 0 };
    for (const [i, line] of cells.entries())
      for (const [j, b] of line.entries()) {
        const r = rowAt(i, j),
          mark = cols[j].rows[i].state;
        outcomes[r.outcome]++;
        const drift = !mark.repeat_match || mark.saved_match === false;
        different += Number(drift);
        b.className = r.outcome + (drift ? " drift" : "");
        b.replaceChildren();
        const trigger = r.runs.approach?.trigger_s;
        if (r.outcome === "interrupted") {
          b.append("停 " + r.time_s.toFixed(2));
          if (trigger != null) b.append(el("small", "触发 " + trigger.toFixed(2)));
        } else if (r.outcome === "completed") {
          b.append(trigger == null ? "未触发" : seconds(trigger));
        } else b.append("缺条件");
        const meaning = titles[i] + " · " + label(r.inputs) + " · " + resultLabel(r) + (drift ? " · 记录有差异" : "");
        b.title = meaning;
        b.setAttribute("aria-label", meaning);
      }
    const count = $("counts");
    count.replaceChildren();
    for (const [k, name] of [
      ["completed", "完成"],
      ["interrupted", "中断"],
      ["unsupported", "缺条件"],
    ])
      count.append(el("span", outcomes[k] + " " + name, k));
    if (different) count.append(el("b", different + " 组与复跑或旧清单不同", "warning"));
    const duration = cols.every((c) => c.maneuver.duration_s === cols[0].maneuver.duration_s)
      ? cols[0].maneuver.duration_s + " s · "
      : "";
    put("scope", worlds.length + " 个世界 · " + cols.length + " 组输入 · " + duration + "状态反馈");
    put(
      "reading",
      "蓝格为正常接近的触发时刻。橙格为中断前最后一刻（秒）。灰格无轨迹。" + (different ? "红点表示记录有差异。" : ""),
    );
    press($("first"), pass === 0);
    press($("second"), pass === 1);
  }
  const player = studyPlayer(data, () => {
    if (configuring) return;
    if ($("lock").checked) {
      pinned = player.time;
      requestedArm = player.arm;
      if (!$("unmatched").hidden) details();
    }
    updateLink();
  });
  function updateLink() {
    const q = new URLSearchParams({ w: wi + 1, c: ci + 1, n: pass + 1 });
    if (player.arm) {
      q.set("arm", player.arm);
      q.set("t", player.time.toFixed(2));
    }
    try {
      history.replaceState(null, "", "#" + q);
    } catch {
      /* Embedded readers may disable history. */
    }
  }
  function details() {
    const p = row.inputs,
      r = row.runs.approach,
      b = row.runs.early_brake;
    const state = cols[ci].rows[wi].state;
    const basis = row.gap_basis === "route_centers" ? "沿参考轨迹量两车中心的纵距" : "将两车中心间距投影到起点航向";
    const flags = [];
    let title = resultLabel(row),
      reason;
    if (row.outcome === "unsupported") {
      title = "此条件下无法开始";
      reason = row.error;
    } else if (row.outcome === "interrupted") {
      if (r.trigger_s != null) title = seconds(r.trigger_s) + " 触发，" + seconds(row.time_s) + " 中断";
      reason = row.error + (b ? "" : " 提前制动组未运行。");
      const failure = row.runs[row.failed_case].events.find((e) => e.type === row.termination);
      if (Number.isFinite(failure?.query_time_s)) reason += " 查询时刻为 " + seconds(failure.query_time_s) + "。";
    } else {
      const claim = (v) => (v.trigger_s == null ? p.duration_s + " s 内未触发" : seconds(v.trigger_s) + " 触发");
      title = "正常接近" + (r.trigger_s == null ? "，" : " ") + claim(r);
      reason = "提前制动组" + (b.trigger_s == null ? "在 " : "于 ") + claim(b) + "。";
      if (Number.isFinite(b.brake_s)) reason += "制动于 " + seconds(b.brake_s) + " 生效。";
    }
    if (!state.repeat_match) flags.push("首跑与复跑不同。");
    if (state.saved_match === false) flags.push("首跑与载入清单不同。");
    const missing = [];
    if (pinned != null && Math.abs((player.time ?? Infinity) - pinned) > 0.0001)
      missing.push("未记录锁定的 " + seconds(pinned) + "。");
    if (requestedArm && player.arm && requestedArm !== player.arm)
      missing.push(RW.caseNames("local")[requestedArm] + "组未运行。");
    $("unmatched").hidden = !missing.length;
    put("unmatched", missing.join("") + (missing.length ? "下方仅显示现有样本。" : ""));
    if (row.outcome === "unsupported") flags.push(...missing);
    put("finding", title);
    $("explanation").replaceChildren();
    if (flags.length) $("explanation").append(el("span", flags.join("") + " ", "drift"));
    $("explanation").append(
      reason + (row.outcome === "unsupported" ? "" : " " + basis + "，小于 " + p.trigger_m + " m 时触发。"),
    );
    $("opposites").replaceChildren();
    for (const [j, c] of cols.entries()) {
      const change = alternate(p, c.maneuver);
      if (!change) continue;
      const other = rowAt(wi, j);
      const link = el("button");
      link.append(el("span", change), el("b", resultLabel(other) + " →"));
      link.onclick = () => select(wi, j, { scroll: true });
      $("opposites").append(link);
    }
    const dl = $("settings");
    dl.replaceChildren();
    for (const [key, name, unit] of fields) desc(dl, name, key === "offset_m" ? sign(p[key]) : p[key] + " " + unit);
    if (!sameInputs) desc(dl, "观察时限", p.duration_s + " s");
    const tests = cols.flatMap((c) => c.rows.map((x) => x.state));
    const match = tests.filter((x) => x.repeat_match).length;
    put(
      "limits",
      match +
        " / " +
        simCount +
        " 组首跑与复跑的完整记录一致。这里使用车辆状态控制自车，距离按车身中心计算。改变路径时，旁车运动、自车跟踪目标与纵距定义会一起变化。三维点云和接触网格只用于检查记录，未验证车道配准或真实偏轨画面。",
    );
  }
  function records() {
    const c = cols[ci],
      s = c.rows[wi].state;
    const list = $("hashes");
    list.replaceChildren();
    put("record-name", titles[wi] + " · " + label(row.inputs) + " · " + (pass ? "复跑" : "首跑"));
    desc(list, "世界版本", row.version);
    desc(list, "本次物理记录", row.report_sha256);
    desc(list, "另一次物理记录", c.rows[wi].passes[1 - pass].report_sha256);
    desc(list, "PhysX 二进制文件", c.physx_sha256);
    desc(list, "代码摘要清单", c.code_sha256);
    desc(list, "实验包 SHA-256", data.hash);
    const note = cols.some((x) => x.physx_sha256 !== c.physx_sha256 || x.code_sha256 !== c.code_sha256)
      ? " 各列使用的代码或运行库标识不同。"
      : "";
    put(
      "identity",
      (s.repeat_match ? "两次记录相同。" : "两次记录不同。") +
        (s.saved_match == null ? "没有预存结果。" : s.saved_match ? "首跑与原清单相同。" : "首跑与原清单不同。") +
        note +
        " 摘要只能核对内容一致性。",
    );
  }
  async function select(i, j, options = {}) {
    const token = ++rev;
    if (wi != null) press(cells[wi][ci], false);
    wi = i;
    ci = j;
    row = rowAt(i, j);
    const road = worlds[i];
    press(cells[i][j], true);
    const cell = cells[i][j],
      parent = $("table-frame");
    const left = cell.getBoundingClientRect().left - parent.getBoundingClientRect().left;
    const cover = matrix.querySelector("th").offsetWidth;
    if (left < cover || left + cell.offsetWidth > parent.clientWidth) parent.scrollLeft += left - cover - 5;
    player.reset();
    put("kind", (road.synthetic ? "程序生成" : "重建道路") + " · " + (pass ? "复跑" : "首跑"));
    put("title", titles[i]);
    put("condition", label(row.inputs));
    put("now", "");
    put("stage-note", "");
    $("absent").hidden = true;
    $("study").setAttribute("aria-busy", "true");
    $("viewport").removeAttribute("data-ready");
    if (options.scroll && matchMedia("(max-width:930px)").matches) $("viewport").scrollIntoView({ block: "start" });
    try {
      const report = await data.record(row);
      if (token !== rev) return;
      const arm = requestedArm || options.arm;
      configuring = true;
      const loading = player.load(i, report, arm, pinned ?? options.t);
      configuring = false;
      if (row.outcome === "unsupported") {
        $("absent").hidden = false;
        put("absent", row.error + " 本页仅显示现有几何。");
      }
      details();
      updateLink();
      await loading;
      if (token !== rev) return;
      $("viewport").dataset.ready = "yes";
    } catch (error) {
      if (token !== rev) return;
      put("space-status", error.message);
      details();
    } finally {
      if (token === rev) $("study").setAttribute("aria-busy", "false");
    }
  }
  function changePass(n) {
    if (n === pass) return;
    pass = n;
    fillTable();
    select(wi, ci, { t: player.time, arm: player.arm, scroll: true });
  }
  $("lock").onchange = () => {
    pinned = $("lock").checked ? player.time : null;
    requestedArm = $("lock").checked ? player.arm : null;
    details();
  };
  $("first").onclick = () => changePass(0);
  $("second").onclick = () => changePass(1);
  $("save-all").onclick = data.archive;
  $("save-row").onclick = () => data.saveRow(row);
  $("save-plan").onclick = $("save-version").onclick = () => data.savePlan(ci, pass);
  $("source").onclick = () => {
    player.pause();
    records();
    $("records").showModal();
  };
  $("close").onclick = () => $("records").close();
  $("source").disabled = $("save-all").disabled = false;
  put("integrity", data.verified ? "已核对文件摘要" : "尚未核对摘要");
  $("integrity").classList.toggle("valid", data.verified);
  put("name", trialName);
  document.title = trialName + " · 跨世界复盘 · Roadworld";
  const deep = new URLSearchParams(location.hash.slice(1));
  if (deep.get("n") === "2") pass = 1;
  let start = initial(),
    opts = {};
  const index = (k, max) => {
    const n = Number(deep.get(k));
    return Number.isInteger(n) && n > 0 && n <= max ? n - 1 : null;
  };
  const w = index("w", worlds.length),
    c = index("c", cols.length);
  if (w != null && c != null) {
    start = [w, c];
    const seconds = deep.get("t");
    if (seconds && /^\d{1,2}(\.\d{1,3})?$/.test(seconds)) opts.t = +seconds;
    if (["approach", "early_brake"].includes(deep.get("arm"))) opts.arm = deep.get("arm");
  }
  table();
  fillTable();
  $("study").hidden = false;
  $("progress").hidden = true;
  await select(...start, opts);
})().catch((error) => {
  document.getElementById("study").hidden = true;
  const p = document.getElementById("progress");
  p.hidden = false;
  p.textContent = "无法读取实验包。" + error.message;
});
