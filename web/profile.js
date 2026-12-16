// A world can show its geometric coverage before the simulator or its
// renderer is opened. Missing surface remains a distinct state in both plots.
(() => {
  const { byId: $, text, url, json } = RW;
  const panel = $("info"),
    root = $("profile"),
    state = $("profile-state"),
    map = $("profile-map"),
    chart = $("profile-height"),
    slider = $("profile-s"),
    path = $("profile-path"),
    spacing = $("profile-offset"),
    walk = $("profile-walk");
  const names = ["左侧", "中心", "右侧"],
    ink = ["#62baff", "#ffffff", "#69edc5"],
    missing = "#ffa09e";
  const metres = (value, n = 2) => Number(value.toFixed(n)) + " m";
  let world, request, record, xy, fit, rowCells, extent;
  const entry = () => record.samples[Number(slider.value)];
  const end = () => record.samples.at(-1)[0];

  function context(node) {
    const w = node.clientWidth,
      h = node.clientHeight,
      d = Math.min(2, devicePixelRatio);
    if (node.width !== Math.round(w * d)) node.width = Math.round(w * d);
    if (node.height !== Math.round(h * d)) node.height = Math.round(h * d);
    const ctx = node.getContext("2d");
    ctx.setTransform(d, 0, 0, d, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.font = '11px "Google Sans",Arial,sans-serif';
    return { ctx, w, h };
  }
  function path2d(ctx, points, color, width = 1, dashes = []) {
    ctx.beginPath();
    let drawing = false;
    for (const p of points) {
      if (p == null) {
        drawing = false;
        continue;
      }
      if (drawing) ctx.lineTo(...p);
      else ctx.moveTo(...p);
      drawing = true;
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dashes);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  function dot(ctx, x, y, color, r = 3) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = "#111d2d";
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }
  function prepare() {
    const rows = record.samples,
      a = rows[0],
      b = rows.at(-1);
    const yaw = Math.atan2(b[5] - a[5], b[4] - a[4]),
      c = Math.cos(yaw),
      s = Math.sin(yaw);
    const { x_m: X, y_m: Y, valid_xy_bits_lsb: bits } = record.grid;
    const decoded = atob(bits);
    const valid = (x, y) => {
      const k = x * (Y.length - 1) + y;
      return decoded.charCodeAt(k >> 3) & (1 << (k & 7));
    };
    const bounds = [Infinity, Infinity, -Infinity, -Infinity];
    const local = (x, y) => {
      const u = (x - a[4]) * c + (y - a[5]) * s,
        v = (x - a[4]) * s - (y - a[5]) * c;
      bounds[0] = Math.min(bounds[0], u);
      bounds[1] = Math.min(bounds[1], v);
      bounds[2] = Math.max(bounds[2], u);
      bounds[3] = Math.max(bounds[3], v);
      return [u, v];
    };
    // Run-length rectangles trace exactly the union of supported cells.
    const cells = new Path2D();
    for (let i = 0; i < X.length - 1; i++) {
      let start = null;
      for (let j = 0; j < Y.length; j++) {
        if (j < Y.length - 1 && valid(i, j)) {
          start ??= j;
          continue;
        }
        if (start == null) continue;
        cells.moveTo(...local(X[i], Y[start]));
        cells.lineTo(...local(X[i], Y[j]));
        cells.lineTo(...local(X[i + 1], Y[j]));
        cells.lineTo(...local(X[i + 1], Y[start]));
        cells.closePath();
        start = null;
      }
    }
    const offsets = names.map((_, k) => rows.map((r) => local(r[1 + 3 * k], r[2 + 3 * k])));
    const values = rows.flatMap((r) => [r[3], r[6], r[9]]).filter((z) => z != null);
    const low = Math.min(...values),
      high = Math.max(...values);
    extent = { cells, bounds, offsets, low, high };
  }
  function plan() {
    const { ctx, w, h } = context(map);
    const {
      cells,
      bounds: [l, t, r, b],
      offsets,
    } = extent;
    const scale = Math.min((w - 44) / Math.max(0.01, r - l), (h - 64) / Math.max(0.01, b - t));
    const left = (w - scale * (r + l)) / 2,
      top = (h - scale * (t + b)) / 2 + 5;
    fit = ([u, v]) => [left + scale * u, top + scale * v];
    const size = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].find((x) => x * scale >= 31) || 1000;
    const step = size * scale;
    ctx.beginPath();
    for (let i = left % step; i < w; i += step) {
      ctx.moveTo(i, 0);
      ctx.lineTo(i, h);
    }
    for (let j = top % step; j < h; j += step) {
      ctx.moveTo(0, j);
      ctx.lineTo(w, j);
    }
    ctx.strokeStyle = "#b7ddff15";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.save();
    ctx.translate(left, top);
    ctx.scale(scale, scale);
    ctx.fillStyle = "#3e5770";
    ctx.fill(cells);
    ctx.restore();
    const n = Number(slider.value);
    let selected = [];
    for (const k of [0, 2, 1]) {
      const track = offsets[k].map(fit);
      if (k === 1) xy = track;
      selected[k] = track[n];
      path2d(ctx, track, missing, 1.6, [3, 5]);
      path2d(
        ctx,
        track.map((p, i) => (record.samples[i][3 + 3 * k] == null ? null : p)),
        ink[k],
        k === 1 ? 2.25 : 1.7,
      );
    }
    path2d(ctx, selected, "#ffffffb0", 1.2);
    dot(ctx, ...xy[0], "#b8bdff", 5);
    for (const [k, [x, y]] of selected.entries()) {
      if (entry()[3 + 3 * k] != null) dot(ctx, x, y, ink[k], k === 1 ? 5 : 4);
      else {
        path2d(
          ctx,
          [
            [x - 3, y - 3],
            [x + 3, y + 3],
          ],
          missing,
          2,
        );
        path2d(
          ctx,
          [
            [x + 3, y - 3],
            [x - 3, y + 3],
          ],
          missing,
          2,
        );
      }
    }
    ctx.fillStyle = "#b8cce2";
    const line = w - 19;
    ctx.textAlign = "right";
    ctx.fillText(metres(size), line - step - 7, h - 11);
    path2d(
      ctx,
      [
        [line - step, h - 17],
        [line - step, h - 13],
        [line, h - 13],
        [line, h - 17],
      ],
      "#b8cce2",
      1,
    );
  }
  function elevation() {
    const { ctx, w, h } = context(chart);
    const { low, high } = extent;
    const centre = (high + low) / 2,
      span = Math.max(0.1, high - low);
    const x = (s) => (s * w) / end(),
      y = (z) => (h - 24) * (0.5 - (z - centre) / span) + 12;
    const base = record.samples[0][6];
    const ticks = [low, high];
    for (const z of high - low < 0.1 ? [centre] : ticks) {
      path2d(
        ctx,
        [
          [0, y(z)],
          [w, y(z)],
        ],
        "#8198b753",
        1,
        [2, 4],
      );
      ctx.fillStyle = "#aec1d7";
      ctx.fillText(metres(z - base), 2, z === low ? Math.min(h - 1, y(z) + 11) : y(z) - 4);
    }
    const selected = entry(),
      at = x(selected[0]);
    path2d(
      ctx,
      [
        [at, 0],
        [at, h],
      ],
      "#afc6df",
      1.15,
    );
    for (const k of [0, 2, 1]) {
      const index = 3 + 3 * k;
      path2d(
        ctx,
        record.samples.map((row) => (row[index] == null ? null : [x(row[0]), y(row[index])])),
        ink[k],
        k === 1 ? 2 : 1.6,
      );
      if (selected[index] != null) dot(ctx, at, y(selected[index]), ink[k], 4);
    }
  }
  function draw() {
    if (!panel.open || !record || root.hidden || !map.clientWidth) return;
    plan();
    elevation();
  }
  function update() {
    const row = entry(),
      origin = record.samples[0][6];
    for (let k = 0; k < 3; k++) {
      const z = row[3 + 3 * k];
      rowCells[k].classList.toggle("missing", z == null);
      rowCells[k].textContent = z == null ? "无网格" : metres(z - origin, 3);
    }
    const s = metres(row[0]);
    $("profile-readout").textContent = "前方 " + s;
    slider.setAttribute("aria-valuetext", "前方 " + s);
    const canMove = record.path === "route" && row[6] != null;
    walk.href = url("/preview/", world, { inspect: "walk", station: canMove ? row[0] : null });
    walk.lastChild.textContent = canMove && row[0] > 0 ? "漫游至此处" : "从起点漫游";
    draw();
  }
  function present(s) {
    const rows = record.samples;
    if (!rows.length || rows[0][6] == null || end() <= 0) throw new Error("起点缺少接触网格，无法比较高差。");
    prepare();
    path.value = record.path;
    path.querySelector('[value="route"]').disabled = !record.route_available;
    slider.max = rows.length - 1;
    slider.value = Math.min(rows.length - 1, Math.round(s / record.step_m));
    $("profile-end").textContent = metres(end());
    $("profile-scope").textContent =
      "每 " +
      metres(record.step_m, 3) +
      " 查询一次地面。点按首个缺口可定位。采样间可能还有空隙，未检查车宽或轮胎接触。";
    rowCells = [];
    const table = $("profile-rows");
    table.replaceChildren();
    for (const [k, name] of names.entries()) {
      const row = text("tr"),
        label = text("th", name),
        cell = text("td"),
        missing = record.first_missing[k];
      label.scope = "row";
      const last = text("td");
      if (missing == null) last.textContent = "未见";
      else {
        const button = text("button", metres(rows[missing][0]));
        button.title = "定位" + name + "首个缺失样本";
        button.onclick = () => {
          slider.value = missing;
          update();
        };
        last.append(button);
      }
      rowCells.push(cell);
      row.append(label, cell, last);
      table.append(row);
    }
    root.hidden = false;
    root.inert = false;
    state.textContent = "";
    update();
  }
  async function load(mode, s = 0) {
    request?.abort();
    const job = (request = new AbortController());
    root.inert = true;
    state.textContent = "正在读取接触网格…";
    try {
      const result = await json(
        url("/api/road/profile", world, { path: mode, offset_m: spacing.value }),
        undefined,
        job.signal,
      );
      if (job !== request || !panel.open) return;
      if (
        result.world !== world.id ||
        result.version !== world.version ||
        result.schema !== "roadworld.road-profile.v1"
      )
        throw new Error("道路版本已变化，请重新打开世界库。");
      record = result;
      present(s);
    } catch (e) {
      if (request !== job || job.signal.aborted) return;
      root.hidden = true;
      state.textContent = e.message;
      record = null;
    }
  }
  slider.oninput = update;
  for (const node of [map, chart]) {
    const change = (e) => {
      if (!record || !xy) return;
      const rect = node.getBoundingClientRect();
      const x = e.clientX - rect.left,
        y = e.clientY - rect.top;
      if (node === map) {
        let chosen = 0,
          best = Infinity;
        xy.forEach(([u, v], i) => {
          const d = (u - x) ** 2 + (v - y) ** 2;
          if (d < best) {
            best = d;
            chosen = i;
          }
        });
        slider.value = chosen;
      } else slider.value = Math.max(0, Math.min(+slider.max, Math.round(((x / rect.width) * end()) / record.step_m)));
      update();
    };
    node.onpointerdown = (e) => {
      if (e.button === 0) {
        node.setPointerCapture(e.pointerId);
        change(e);
      }
    };
    node.onpointermove = (e) => {
      if (node.hasPointerCapture(e.pointerId)) change(e);
    };
  }
  path.onchange = () => load(path.value, entry()[0]);
  spacing.onchange = () => load(path.value, entry()[0]);
  $("profile-download").onclick = () =>
    RW.save(new Blob([JSON.stringify(record, null, 2)], { type: "application/json" }), world.id + "-profile.json");
  const observer = new ResizeObserver(draw);
  observer.observe(map);
  panel.addEventListener("close", () => {
    if (!panel.open) {
      request?.abort();
      record = xy = extent = null;
    }
  });
  RW.openProfile = (w) => {
    world = w;
    record = xy = extent = null;
    spacing.value = "3.5";
    $("profile-facts").open = false;
    root.hidden = true;
    panel.showModal();
    panel.scrollTop = 0;
    load("auto");
  };
})();
