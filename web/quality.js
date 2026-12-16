(async () => {
  "use strict";
  const { byId: $, text, url, json, save } = RW;
  const note = $("loading"),
    canvas = $("measured"),
    ctx = canvas.getContext("2d", { alpha: false });
  const split = $("split"),
    divider = $("divider"),
    pose = $("pose");
  const number = (n) => n.toLocaleString("zh-CN");
  const score = (v) => (v == null ? "—" : v.toFixed(2));
  const regions = {
    static: {
      bit: 1,
      count: "common",
      keys: [
        ["几何面元", "static_before"],
        ["重建", "static_after"],
      ],
    },
    ground: {
      bit: 2,
      count: "ground",
      keys: [
        ["几何面元", "ground_before"],
        ["重建", "ground_after"],
      ],
    },
    extra: {
      bit: 4,
      count: "shared_extra",
      keys: [
        ["不补色", "unchanged"],
        ["仅旋转", "rotation"],
        ["视差估色", "calibrated"],
      ],
    },
    shift: {
      bit: 16,
      count: "visible_pair",
      keys: [
        ["原位", "registered_rgb"],
        ["错位", "shifted_rgb"],
      ],
    },
  };
  let grid,
    world,
    doc,
    rows,
    request,
    mode = "reference",
    region = "static",
    index = 0,
    x = 0,
    y = 0;
  const shiftLabel = () =>
    doc.camera_shift
      ? (doc.camera_shift.left_m > 0 ? "左移 " : "右移 ") + Math.abs(doc.camera_shift.left_m) + " m"
      : "";
  const cursor = () => ($("cursor").textContent = grid.describe(x, y, regions[region].bit, mode === "z"));
  function resize() {
    if (!grid || split.hidden) return;
    const plate = $("plate"),
      k = Math.min(plate.clientWidth / canvas.width, plate.clientHeight / canvas.height);
    split.style.width = k * canvas.width + "px";
    split.style.height = k * canvas.height + "px";
  }
  function draw() {
    $("scale").hidden = !["map", "z"].includes(mode) || !grid;
    $("scale-hi").textContent = mode === "z" ? "≥ 100%" : "≥ 64";
    $("slide").hidden = mode === "map" || !grid;
    if (!grid) return;
    if (mode === "map") {
      ctx.putImageData(grid.heatmap(regions[region].bit), 0, 0);
    } else {
      const fraction = Number(divider.value) / 100,
        dx = Math.round(canvas.width * fraction);
      const left = mode === "reference" ? 0 : region === "shift" ? 1 : region === "extra" ? 5 : 2;
      $("left").textContent =
        left === 0
          ? world.synthetic
            ? "合成参考"
            : "参考图"
          : left === 1
            ? "原位"
            : left === 2
              ? "几何面元"
              : "仅旋转";
      $("right").textContent = region === "shift" ? shiftLabel() : region === "extra" ? "视差估色" : "重建";
      $("line").style.left = fraction * 100 + "%";
      const a = mode === "z" ? grid.heatmap(16, 0) : left ? grid.tiles[left] : grid.display;
      const b = mode === "z" ? grid.heatmap(16, 1) : region === "shift" ? grid.tiles.at(-2) : grid.tiles[1];
      if (dx > 0) ctx.putImageData(a, 0, 0, 0, 0, dx, canvas.height);
      if (dx < canvas.width) ctx.putImageData(b, 0, 0, dx, 0, canvas.width - dx, canvas.height);
    }
    $("line").hidden = mode === "map";
    $("left").hidden = mode === "map" || Number(divider.value) < 24;
    $("right").hidden = mode === "map" || Number(divider.value) > 76;
    cursor();
  }

  function pointer(e, drag) {
    if (!grid) return;
    const rect = canvas.getBoundingClientRect();
    const fx = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const fy = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
    x = Math.min(canvas.width - 1, Math.floor(canvas.width * fx));
    y = Math.min(canvas.height - 1, Math.floor(canvas.height * fy));
    if (drag && mode !== "map") {
      divider.value = fx * 100;
      draw();
    } else cursor();
  }
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    pointer(e, true);
  };
  canvas.onpointermove = (e) => pointer(e, canvas.hasPointerCapture(e.pointerId));
  canvas.onkeydown = (e) => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key) || mode === "map") return;
    e.preventDefault();
    divider.value = Number(divider.value) + (e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 10 : 1);
    draw();
  };
  divider.oninput = draw;
  $("center").onclick = () => {
    divider.value = 50;
    draw();
  };
  new ResizeObserver(resize).observe($("plate"));
  function radio(field, change) {
    const buttons = document.querySelectorAll("[data-" + field + "]");
    for (const b of buttons)
      b.onclick = () => {
        for (const other of buttons) other.setAttribute("aria-pressed", String(b === other));
        change(b.dataset[field]);
      };
  }
  radio("mode", (v) => {
    mode = v;
    draw();
  });
  radio("region", (v) => {
    if (!rows) return;
    region = v;
    if (v !== "shift" && mode === "z") document.querySelector('[data-mode="map"]').click();
    fill();
    draw();
  });

  function shiftSummary(row) {
    const box = $("shift-metrics"),
      active = region === "shift";
    box.hidden = !active;
    document.querySelector('[data-mode="z"]').hidden = !active;
    document.querySelector('[data-mode="control"]').textContent = active ? "原位对照" : "基线对照";
    $("chart-title").textContent = active ? "错位后的 RGB 误差" : "各视角重建误差";
    if (!active) return;
    const stats = doc.camera_shift.stats;
    box.replaceChildren(text("h2", "光轴相对误差"));
    const percent = (n) => (n == null ? "—" : (100 * n).toFixed(2) + "%");
    const append = (label, a, b) => {
      const line = text("div", "");
      line.append(text("span", label), text("span", a), text("span", b));
      box.append(line);
    };
    append("全部视角", "原位", "错位");
    for (const [field, label] of [
      ["absrel", "平均值"],
      ["median", "中位数"],
      ["p95", "P95"],
    ]) {
      append(label, percent(stats.pooled.original[field]), percent(stats.pooled.displaced[field]));
    }
    const group = stats.groups[row.camera_group];
    const pair = [group.original, group.displaced].map((a) => percent(a.absrel)).join(" → ");
    box.append(
      text(
        "p",
        "当前组 · " + row.camera_group + "，共 " + number(group.count) + " 个像素，平均相对误差 " + pair + "。",
      ),
    );
  }

  function fill() {
    const cfg = regions[region],
      row = rows[index],
      tt = doc.totals;
    shiftSummary(row);
    const key = cfg.keys.at(-1)[1],
      all = tt[key];
    const aggregate = (name) => rows.reduce((n, r) => n + r[name], 0);
    const collection = $("metrics");
    collection.replaceChildren();
    function add(a, b, c, cls) {
      const item = text("div", "", cls);
      item.append(text("span", a), text("span", b), text("span", c));
      collection.append(item);
    }
    add("方法", "当前视角", "全部视角", "labels");
    for (const [title, field] of cfg.keys)
      add(title, score(row[field]), score(tt[field].mae), field === key ? "final" : "");
    add("像素数", number(row[cfg.count]), number(all.pixels), "counts");
    $("region-note").textContent = {
      static: "参考图标为静态且两种渲染方式都有深度的共同像素，排除天空。",
      ground: "在共同静态像素内，面元投影点距同处接触面的垂向差不超过 " + doc.ground_band_m + " m。",
      extra: "原先没有深度或天空颜色的静态像素，仅比较旋转和视差两种估色都能覆盖的位置。",
      shift: "只把渲染相机" + shiftLabel() + "，保持道路、参考图和参考深度不变。比较三者都有深度的静态像素。",
    }[region];
    $("mask-info").textContent =
      region === "extra"
        ? "全部新增静态估色覆盖 " +
          number(tt.all_extra.pixels) +
          " / " +
          number(aggregate("vacant")) +
          " 个空白像素，误差 " +
          score(tt.all_extra.mae) +
          "。另有 " +
          number(aggregate("extra_sky")) +
          " 个落在参考图的天空区域、" +
          number(aggregate("extra_invalid")) +
          " 个落在无效区，均未计入。"
        : region === "shift"
          ? "该帧有 " + number(row.reference_pixels) + " 个有效参考像素。深度图封顶 100%，统计使用原值。"
          : "全部视角按像素汇总。当前视角有 " + number(row.static) + " 个参考静态像素。";
    const container = $("samples");
    container.replaceChildren();
    let worst = -1,
      peak = -1;
    rows.forEach((r, i) => {
      if (r[key] != null && r[key] > peak) {
        worst = i;
        peak = r[key];
      }
    });
    rows.forEach((r, i) => {
      const btn = text("button", "");
      btn.setAttribute("aria-pressed", String(i === index));
      btn.title =
        "相机 " + r.camera_id + " · 帧 " + r.capture_id + " · " + (r[key] == null ? "无可比像素" : score(r[key]));
      btn.setAttribute("aria-label", btn.title);
      const bar = text("i", "");
      bar.style.height = r[key] != null ? Math.max(4, (100 * r[key]) / Math.max(peak, 0.01)) + "%" : "2px";
      btn.append(bar);
      btn.onclick = () => select(i, true);
      container.append(btn);
    });
    $("worst").disabled = worst < 0;
    $("worst").onclick = () => select(worst, true);
    $("sample-note").textContent =
      worst === -1
        ? "该区域没有可比像素。"
        : "当前 " +
          (index + 1) +
          " / " +
          rows.length +
          "　最大 " +
          score(peak) +
          " · 相机 " +
          rows[worst].camera_id +
          " · 帧 " +
          rows[worst].capture_id;
    $("limits").textContent =
      region === "shift"
        ? "错位是一项负对照。相机侧移时，平整路面可保持相同深度。请同时查看分布尾部与色差，不能只凭中位数认定配准正确。"
        : region === "extra"
          ? "视差匹配只补颜色。重复纹理、低纹理和遮挡会造成错配，这些像素没有可用深度。"
          : "近地颜色误差无法证明接触面位置准确。扩展点云在物体边缘可能有大幅深度偏差，不用于接触、几何扫描或车辆遮挡。";
    const list = $("sources");
    list.replaceChildren();
    for (const [k, v] of [
      ["道路包", doc.version],
      ["纹理包", doc.appearance_sha256],
      ["检查图像", row.source_sha256.image],
      ["对照图", row.atlas?.sha256],
      ["机位样本", doc.camera_shift?.samples_sha256],
    ]) {
      if (v) list.append(text("dt", k), text("dd", v));
    }
  }
  async function select(n, fromChart = false) {
    request?.abort();
    const active = (request = new AbortController());
    index = n;
    const row = rows[n];
    pose.value = n;
    $("back").disabled = n === 0;
    $("next").disabled = n === rows.length - 1;
    grid = null;
    split.hidden = true;
    note.hidden = false;
    $("save-grid").disabled = true;
    $("cursor").textContent = "";
    $("recheck").textContent = "已核对道路、纹理包和逐帧统计。";
    fill();
    draw();
    if (fromChart && matchMedia("(max-width:830px)").matches) {
      document.querySelector(".compare").scrollIntoView({ block: "start" });
    }
    if (!row.atlas) {
      note.textContent = "本次检查只保留了数值。生成报告时可加 --include-views 保存对照图。";
      return;
    }
    note.textContent = "正在复算当前视角…";
    try {
      const res = await fetch(url("/api/road/appearance-check", world, { view: n }), { signal: active.signal });
      if (!res.ok) throw new Error("该帧对照图缺失或已变更。");
      const result = await RW.loadCheckGrid(await res.blob(), row, !!doc.totals.calibrated);
      if (request !== active) return;
      grid = result;
      $("recheck").textContent = "该帧图像摘要、逐像素分组计数与 RGB 误差均已复算一致。";
      $("save-grid").disabled = false;
      $("save-grid").onclick = () => save(result.blob, "view-" + row.atlas.sha256 + ".png");
      canvas.width = row.atlas.width;
      canvas.height = row.atlas.height;
      x = Math.floor(canvas.width / 2);
      y = Math.floor(canvas.height / 2);
      split.hidden = false;
      note.hidden = true;
      resize();
      draw();
    } catch (error) {
      if (request === active) {
        note.textContent = error.message;
        $("recheck").textContent = "无法从图像复核此帧，请检查本地导出文件。";
      }
    }
  }
  try {
    world = await RW.selected();
    RW.depthReport(world);
    $("world-title").textContent = RW.friendly(world);
    $("take-photo").href = url("/preview/", world, { inspect: "camera" });
    document.title = RW.friendly(world) + " · 留出视角";
    doc = await json(url("/api/road/appearance-check", world));
    if (
      !doc ||
      doc.world !== world.id ||
      doc.version !== world.version ||
      doc.appearance_sha256 !== world.appearance_sha256
    )
      throw new Error("当前世界没有与渲染资产匹配的留出视角记录。");
    rows = doc.rows;
    const sensors = new Set(rows.map((r) => r.camera_id)).size,
      captures = new Set(rows.map((r) => r.capture_id)).size;
    $("exposures").textContent = sensors + " 台相机 · " + captures + " 个采集时刻";
    $("summary").textContent =
      "用 " + rows.length + " 张未参与纹理构建的参考图，在相同机位检查重建。斜纹区为动态物体或无效区域。";
    $("scope-note").textContent =
      (doc.geometry_holdout === "unknown" ? "无法核实几何输入是否也已留出。" : "检查时刻没有用于拟合点云。") +
      "误差只描述这些采集机位的颜色还原，不能外推到任意视角或其他道路。";
    if (world.synthetic) {
      document.querySelector('[data-mode="reference"]').textContent = "参考对照";
      $("exposures").textContent = "合成参照 · " + rows.length + " 个留出视角";
      $("summary").textContent = "使用合成参考图检查同一机位的重建结果，参考图未用于纹理构建。";
      $("scope-note").textContent = "这是合成场景的内部检查，不代表实采精度。";
    }
    document.querySelector('[data-region="extra"]').hidden = !doc.totals.calibrated;
    if (doc.camera_shift) {
      $("save-pose").hidden = false;
      $("save-pose").href = url("/api/road/appearance-check", world, { samples: 1 });
      const choice = document.querySelector('[data-region="shift"]');
      choice.hidden = false;
      choice.click();
      document.querySelector('[data-mode="control"]').click();
    }
    $("report").hidden = false;
    $("save").onclick = $("save-data").onclick = () =>
      save(
        new Blob([JSON.stringify(doc, null, 2)], { type: "application/json" }),
        doc.version + ".appearance-check.json",
      );
    $("back").onclick = () => select(index - 1);
    $("next").onclick = () => select(index + 1);
    rows.forEach((row, i) => pose.add(new Option("相机 " + row.camera_id + "　帧 " + row.capture_id, i)));
    pose.disabled = false;
    pose.onchange = () => select(Number(pose.value));
    await select(0);
  } catch (error) {
    note.textContent = error.message;
  }
})();
