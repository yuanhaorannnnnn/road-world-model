import { finding, ran, time, metres, policy, pairColumns, key } from "./bench-data.mjs";
const { byId: $, text, url, json } = RW;

function tracePlot(series, root, at, markers) {
  const canvas = $("chart");
  const w = canvas.clientWidth,
    h = canvas.clientHeight;
  if (!w || !h) return;
  const scale = devicePixelRatio || 1;
  canvas.width = w * scale;
  canvas.height = h * scale;
  const c = canvas.getContext("2d");
  c.scale(scale, scale);
  const sets = [series, root].filter(Boolean);
  const speeds = sets.flatMap((d) => d.points.map((p) => 3.6 * p[0]));
  const lo = Math.min(0, Math.floor(Math.min(...speeds) / 5) * 5);
  const hi = Math.max(5, Math.ceil(Math.max(...speeds) / 5) * 5);
  const end = Math.max(...sets.map((d) => d.summary.end_ms), 10);
  const x = (t) => 6 + ((w - 12) * t) / end;
  const y = (s) => 16 + ((h - 37) * (hi - s)) / (hi - lo);
  c.font = "11px Arial, sans-serif";
  c.lineWidth = 1;
  function line(x0, y0, x1, y1, color) {
    c.beginPath();
    c.moveTo(x0, y0);
    c.lineTo(x1, y1);
    c.strokeStyle = color;
    c.stroke();
  }
  for (const speed of [hi, (hi + lo) * 0.5, lo]) {
    c.fillStyle = "#596a83";
    line(6, y(speed), w - 6, y(speed), "#dde3ed");
    c.fillText(speed + (speed === hi ? " km/h" : ""), 6, y(speed) - 3);
  }
  c.fillText("0 s", 6, h - 3);
  c.textAlign = "right";
  c.fillText(time(end), w - 6, h - 3);
  c.setLineDash([3, 4]);
  for (const m of markers) if (m.ms <= end) line(x(m.ms), 9, x(m.ms), h - 20, m.impact ? "#c24a42" : "#99afce");
  for (const item of sets.slice().reverse()) {
    const primary = item === series;
    c.setLineDash(primary ? [] : [5, 4]);
    c.strokeStyle = primary ? "#205bef" : "#69798f";
    c.beginPath();
    c.lineWidth = 2;
    item.points.forEach((p, i) => c.lineTo(x(i * 10), y(3.6 * p[0])));
    c.stroke();
  }
  c.lineWidth = 1;
  c.setLineDash([]);
  line(x(at), 10, x(at), h - 20, "#1a315cb2");
  for (const item of sets) {
    const p = item.points[at / 10];
    if (!p) continue;
    c.fillStyle = item === series ? "#205bef" : "#69798f";
    c.beginPath();
    c.arc(x(at), y(3.6 * p[0]), 3.7, 0, Math.PI * 2);
    c.fill();
  }
}
function clocks(row, pair) {
  const list = [];
  const add = (name, ms, impact = false) => {
    if (Number.isFinite(ms)) list.push({ name, ms, impact });
  };
  for (const e of row.triggers) add("#" + e.id + " 开始切入", e.ms);
  for (const e of row.actions || []) {
    const title = "#" + e.actor_id + " 事件 " + e.event + (e.action === "speed" ? " 调速" : " 横移");
    if (e.started_s != null) add(title, Math.round(e.started_s * 1000));
    if (e.status === "completed") add(title + "完成", Math.round(e.observed_until_s * 1000));
  }
  add("首次车身接触", row.first_contact_ms, true);
  if (pair) {
    add("扫描结束", pair.sample_end_ms);
    add("扫描送达", pair.delivery_ms);
    add("指令首次不同", pair.changed_decision_ms);
    add("扫描组指令生效", pair.applied_ms);
    add("运动首次不同", pair.first_difference_ms);
  } else if (row.column) {
    add("控制器发令", row.command_ms);
    add("首条指令生效", row.effective_ms);
    add("运动首次不同", row.first_difference_ms);
  }
  if (row.status === "interrupted") add("中断", row.end_ms);
  return list.sort((a, b) => a.ms - b.ms);
}

export function reader(endpoint, label, warning) {
  let active, run, controller, redraw;
  const select = $("pass"),
    cursor = $("seek");
  function reset() {
    controller?.abort();
    redraw = null;
    active = run = null;
    $("placeholder").textContent = "第一条轨迹完成后，可以在这里检查控制、事件和传感器证据。";
    $("placeholder").hidden = false;
    $("inspector").hidden = true;
  }
  new ResizeObserver(() => redraw?.()).observe($("chart"));
  async function show(data, record, pass = 0, scroll = false, keepTime = false) {
    const { row, column } = record;
    const { spec, id } = data;
    const scene = spec.scenarios[row];
    const name = spec.conditions[column].name;
    run = data;
    controller?.abort();
    const current = (controller = new AbortController());
    const oldTime = Number(cursor.value);
    active = { row, column, pass_index: pass };
    if (!keepTime) $("reading").scrollTop = 0;
    redraw = null;
    $("placeholder").hidden = true;
    $("inspector").hidden = false;
    $("inspect").disabled = false;
    $("condition").textContent = name;
    $("location").textContent =
      label(scene.road) + " · " + (scene.reflected ? "镜像" : "原布局") + " · " + scene.version.slice(0, 10);
    $("measurement").hidden = true;
    $("conclusion").textContent = "正在读取本轮记录…";
    $("conclusion").className = "";
    $("digest").textContent = "";
    select.replaceChildren(
      ...Array.from({ length: record.passes }, (_, i) => new Option("第 " + (i + 1) + " 轮", String(i))),
    );
    select.disabled = record.passes === 1;
    select.value = String(pass);
    select.onchange = () => show(run, record, Number(select.value));
    $("raw").href = endpoint("/" + id + "/data/" + [row, column, pass].join("/"));
    if (scroll && matchMedia("(max-width:965px)").matches) $("reading").scrollIntoView({ block: "start" });
    const trace = (col) => json(endpoint("/" + id + "/trace/" + [row, col, pass].join("/")), undefined, current.signal);
    try {
      const pair = pairColumns(spec);
      const other = pair.includes(column) ? pair.find((v) => v !== column) : null;
      const available = other != null && data.cells.some((c) => c.row === row && c.column === other && c.passes > pass);
      const ref = available ? other : column ? 0 : null;
      const [series, root] = await Promise.all([trace(column), ref != null ? trace(ref) : null]);
      if (current.signal.aborted) return;
      const r = series.summary;
      const prefix = r.evidence_sha256.slice(0, 14);
      $("digest").textContent = "SHA256 · " + prefix + "…";
      $("digest").title = r.evidence_sha256;
      const proof = available ? r.range_pair || root?.summary?.range_pair : null;
      $("conclusion").textContent = finding(r, data.has_merge, proof);
      $("conclusion").className = r.contact_count ? "bad" : r.status !== "completed" ? "alert" : "";
      if (!ran(r)) return;
      const compare = root && ran(root.summary) ? root : null;
      $("measurement").hidden = false;
      const moments = clocks(r, proof);
      const firstAction = r.actions?.filter((a) => a.started_s != null).sort((a,b)=>a.started_s-b.started_s)[0];
      const actionMs = firstAction ? Math.round(1000*firstAction.started_s) : null;
      const begin =
        proof?.changed_decision_ms ?? actionMs ?? r.triggers[0]?.ms ?? r.first_contact_ms ?? r.first_difference_ms ?? r.end_ms;
      cursor.max = Math.max(series.points.length, compare?.points.length || 0) - 1;
      cursor.value = String(keepTime ? oldTime : Math.round(begin / 10));
      const times = $("clock"),
        stats = $("evidence");
      times.replaceChildren();
      stats.replaceChildren();
      if (moments.length) times.append(text("h3", proof ? "扫描与屏蔽对照" : "事件顺序"));
      for (const m of moments) {
        const button = text("button");
        button.append(text("span", m.name), text("b", time(m.ms)));
        button.onclick = () => {
          cursor.value = m.ms / 10;
          redraw();
        };
        button.dataset.ms = m.ms;
        times.append(button);
      }
      const detail = (title, value) => {
        const line = text("div");
        line.append(text("span", title), text("b", value));
        stats.append(line);
      };
      if (proof) {
        if (proof.geometry_matched) detail("几何相同的扫描", proof.matched_decisions + " 帧");
        if (proof.paired_decision) {
          detail("该次扫描的最近前向回波", metres(proof.nearest_x_m));
          const input = (c) =>
            c.brake
              ? "制动 " + Math.round(c.brake * 100) + "%"
              : c.throttle
                ? "油门 " + Math.round(c.throttle * 100) + "%"
                : "滑行";
          detail("首次不同指令 · 读取扫描", input(proof.control));
          detail("首次不同指令 · 屏蔽扫描", input(proof.blind_control));
        }
      }
      if (r.scan_count) detail("控制器读取 / 生成的扫描", r.delivered_count + " / " + r.scan_count);
      if (r.nearest_id) detail("最近中心距 · #" + r.nearest_id, metres(r.centre_m));
      detail("车身接触 / 交通车重叠", r.contact_count + " / " + r.overlap_count);
      detail("记录至", time(r.end_ms));
      if (compare) detail("共同观察至", time(Math.min(r.end_ms, compare.summary.end_ms)));
      if (record.repeat_match === false) stats.append(text("p", "重复结果存在差异，请切换轮次逐项检查。", "bad"));
      const values = $("values");
      const reading = (n, item) => {
        const line = text("div");
        const title = text("span", n);
        const value = text("b");
        line.append(title, value);
        values.append(line);
        return (i) => {
          const p = item.points[i];
          value.textContent = p
            ? (3.6 * p[0]).toFixed(1) +
              " km/h · " +
              (p[1] > 0
                ? "制动 " + Math.round(p[1] * 100) + "%"
                : p[2] > 0
                  ? "油门 " + Math.round(p[2] * 100) + "%"
                  : "滑行")
            : "无此刻样本";
        };
      };
      values.replaceChildren();
      const change = [reading(policy(spec.conditions[column].action), series)];
      if (compare) change.push(reading("参考 · " + policy(spec.conditions[ref].action), compare));
      redraw = () => {
        const tick = Number(cursor.value);
        $("read-time").textContent = time(tick * 10);
        for (const value of change) value(tick);
        tracePlot(series, compare, tick * 10, moments);
        for (const b of times.querySelectorAll("button"))
          b.classList.toggle("selected", Number(b.dataset.ms) === tick * 10);
      };
      cursor.oninput = redraw;
      $("chart").onclick = (e) => {
        cursor.value = String(
          Math.round(((e.offsetX - 6) / Math.max(1, e.currentTarget.clientWidth - 12)) * Number(cursor.max)),
        );
        redraw();
      };
      redraw();
      $("inspect").onclick = async () => {
        const ms = Number(cursor.value) * 10;
        $("inspect").disabled = true;
        $("inspect").lastChild.textContent = "正在复跑与核对…";
        try {
          const v = await json(endpoint("/" + id + "/open"), active);
          if (!current.signal.aborted)
            location.assign(
              url("/futures.html", { id: v.world, version: v.version }, { lab: v.lab, node: v.node, ref: v.ref, ms }),
            );
        } catch (e) {
          warning(e.message);
        } finally {
          $("inspect").disabled = false;
          $("inspect").lastChild.textContent = "在三维中复跑";
        }
      };
    } catch (e) {
      if (e.name !== "AbortError") $("conclusion").textContent = e.message;
    }
  }
  return {
    reset,
    show,
    get key() {
      return active ? key(active.row, active.column) : null;
    },
    update(data) {
      if (!active || !run || !run.cells.length) return;
      const same = (r) => r.row === active.row && r.column === active.column;
      const entry = data.cells.find(same);
      if (!entry) return;
      const pair = pairColumns(data.spec);
      const hit = (r) => r.row === active.row && r.column !== active.column && pair.includes(r.column);
      if (
        entry.passes !== run.cells.find(same)?.passes ||
        (pair.includes(active.column) && data.cells.find(hit)?.passes !== run.cells.find(hit)?.passes)
      )
        show(data, entry, active.pass_index, false, true);
      else run = data;
    },
  };
}
