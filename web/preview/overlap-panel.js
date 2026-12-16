// This panel reuses the frozen camera view as A. The comparison camera is
// rendered once per explicit choice. Toggling the displaced calibration is
// a local calculation on those two fixed observations.
RW.overlapPanel = function (world, { frame, bookmark, decode, viewer, selection, probe }) {
  const { byId: $, text } = RW;
  const root = $("overlap"),
    options = $("ov-from"),
    save = $("ov-export");
  const canvas = $("ov-photo");
  const context = canvas.getContext("2d", { alpha: false });
  const conditions = ["reported", "displaced"];
  const buttons = [...root.querySelectorAll("[data-offset]")];
  const fmt = (v) => v.toLocaleString("zh-CN");
  const metres = (v) => v.toFixed(3) + " m";
  const title = (id, t) => {
    $(id).textContent = t;
  };
  let result,
    controller,
    worker,
    active = false,
    offset = 0,
    pointCheck;
  const current = (c) => c === controller && !c.signal.aborted;
  function stop() {
    save.disabled = true;
    controller?.abort();
    controller = null;
    worker?.terminate();
    worker = null;
    result?.b.bitmap.close();
    result = null;
    $("ov-result").hidden = true;
    $("ov-retry").hidden = true;
    $("overlap-key").hidden = true;
    title("ov-wait", "");
    if (active) viewer()?.color(false);
  }
  function display(visible) {
    active = visible;
    $("obs-thumb").querySelector("span").textContent = visible ? "机位 A" : "原取景";
    root.hidden = !visible;
    $("overlap-key").hidden = !(active && result);
    if (!visible) return;
    options.querySelector('[value="bookmark"]').disabled = !bookmark();
    if (result) apply();
    else if (!controller) request();
  }
  function buffer(record) {
    const { info, bitmap, manifestDigest } = record;
    const copy = document.createElement("canvas");
    copy.width = info.width;
    copy.height = info.height;
    const ctx = copy.getContext("2d", { alpha: false, willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0);
    const rgba = ctx.getImageData(0, 0, copy.width, copy.height).data;
    copy.width = copy.height = 1;
    return { info, manifestDigest, rgba, depth: record.depth.slice() };
  }
  async function request() {
    stop();
    const c = (controller = new AbortController());
    const a = frame();
    const basis = options.value;
    offset = 0;
    const body = { world_from_camera: basis === "bookmark" ? bookmark() : a.info.world_from_camera };
    if (a.info.reprojection?.additional_policy) body.extended = true;
    if (basis === "step") Object.assign(body, { forward_m: 1.5, left_m: 0.75 });
    title("ov-wait", "正在渲染第二个机位…");
    let b;
    const fail = (e) => {
      if (!current(c)) return;
      if (b && result?.b !== b) b.bitmap.close();
      stop();
      title("ov-wait", e.message || "无法计算两次观测。");
      $("ov-retry").hidden = false;
    };
    try {
      const res = await fetch(RW.url("/api/road/view", world), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: c.signal,
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error((await res.json()).error || "没有第二机位。");
      b = await decode(await res.blob());
      if (!current(c)) {
        b.bitmap.close();
        return;
      }
      title("ov-wait", "正在核对双向投影和共同支持范围…");
      ({ pointCheck } = await import("/preview/overlap.mjs"));
      if (!current(c)) {
        b.bitmap.close();
        return;
      }
      worker = new Worker("/preview/overlap-worker.mjs", { type: "module" });
      c.signal.addEventListener("abort", () => b.bitmap.close(), { once: true });
      worker.onerror = fail;
      worker.onmessage = ({ data }) => {
        if (!current(c)) return;
        worker.terminate();
        worker = null;
        if (data.error) {
          fail(new Error(data.error));
          return;
        }
        result = { a, b, ...data };
        title("ov-wait", "");
        $("ov-result").hidden = false;
        save.disabled = false;
        title(
          "ov-placement",
          { step: "沿 A 前进 1.5 m、左移 0.75 m", bookmark: "已保存机位", same: "在 A 原位重新取景" }[basis] +
            " · 相距 " +
            data.report.separation_m.toFixed(2) +
            " m",
        );
        renderResults();
        if (active) apply();
      };
      const left = buffer(a),
        right = buffer(b);
      worker.postMessage({ a: left, b: right }, [
        left.rgba.buffer,
        left.depth.buffer,
        right.rgba.buffer,
        right.depth.buffer,
      ]);
    } catch (e) {
      fail(e);
    }
  }
  function table(host, labels, rows) {
    const t = text("table"),
      h = t.createTHead().insertRow(),
      body = t.createTBody();
    labels.forEach((label) => h.append(text("th", label)));
    for (const row of rows) {
      const tr = body.insertRow();
      for (const v of row) tr.insertCell().textContent = v;
    }
    host.append(t);
  }
  function renderResults() {
    const { ab, ba } = result.report;
    const heads = ["A → B", "原外参", "错位后"];
    for (const [i, entry] of [ab, ba].entries()) {
      const host = $(i ? "ov-reverse" : "ov-primary");
      host.replaceChildren();
      const part = entry.source_finite ? (100 * entry.shared) / entry.source_finite : 0;
      host.append(text("p", fmt(entry.shared) + " / " + fmt(entry.source_finite) + " 点 · " + part.toFixed(1) + "%"));
      const rows = [
        ["中位绝对差", "median_abs_m"],
        ["绝对差 P95", "p95_abs_m"],
        ["颜色 MAE", "rgb_mae"],
      ].map(([label, k]) => [
        label,
        ...conditions.map((tag) => {
          const value = entry[tag].common?.[k];
          return value == null ? "—" : k === "rgb_mae" ? value.toFixed(2) : metres(value);
        }),
      ]);
      table(host, [i ? "B → A" : heads[0], ...heads.slice(1)], rows);
    }
    const reasons = $("ov-reasons");
    reasons.replaceChildren();
    for (const [i, entry] of [ab, ba].entries()) {
      const labels = [
        ["镜头后方", "behind"],
        ["超出画面", "outside"],
        ["缺少目标深度", "missing"],
        ["双侧有深度", "paired"],
      ];
      table(
        reasons,
        [i ? "B → A" : "A → B", ...heads.slice(1)],
        labels.map(([label, key]) => [label, ...conditions.map((k) => fmt(entry[k][key]))]),
      );
    }
    const a = ab.reported.common,
      b = ab.displaced.common;
    title(
      "ov-effect",
      a && b
        ? "A → B 的中位绝对差在错位后" +
            (a.median_abs_m === b.median_abs_m
              ? "不变。"
              : (b.median_abs_m > a.median_abs_m ? "增加 " : "减小 ") +
                metres(Math.abs(a.median_abs_m - b.median_abs_m)) +
                "。")
        : "没有共同支持点，无法判断错位影响。",
    );
  }
  function paintSelection() {
    if (!active || !result) return;
    const { a, b } = result;
    const { last } = selection();
    const w = (canvas.width = b.info.width),
      h = (canvas.height = b.info.height);
    context.drawImage(b.bitmap, 0, 0);
    const line = $("ov-match");
    if (!last) {
      line.textContent = "在 A 的三维视图选点，查看它落在 B 的位置。";
      return;
    }
    const index = last.pixel[1] * a.info.width + last.pixel[0];
    const d = pointCheck(a, b, index, offset === 1);
    if (d.pixel) {
      const [x, y] = d.pixel;
      context.beginPath();
      context.arc(x + 0.5, y + 0.5, w * 0.019, 0, 2 * Math.PI);
      context.lineWidth = w * 0.013;
      context.strokeStyle = "#0b1523";
      context.stroke();
      context.lineWidth = w * 0.0065;
      context.strokeStyle = "#fff";
      context.stroke();
      context.fillStyle = "#58f7e2";
      context.fillRect(x - w * 0.004, y - w * 0.004, w * 0.008, w * 0.008);
    }
    if (d.reason) {
      line.textContent = d.reason + "，此处没有可比深度。";
      return;
    }
    const common = result.colors[offset][index] !== 2;
    const start = "B 像素 " + d.pixel.join(", ") + " · ";
    const metric = (d.difference > 0 ? "+" : "") + metres(d.difference);
    const details =
      "投影深度 " +
      metres(d.prediction) +
      "，B 观测 " +
      metres(d.z) +
      "。" +
      (common ? "" : "另一条件缺深度，未计入共同统计。");
    line.replaceChildren(text("span", start), text("b", metric), text("small", details));
  }
  function apply() {
    if (!active || !result) return;
    $("overlap-key").hidden = false;
    $("ov-probe").disabled = result.probes[offset] < 0;
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(i === offset)));
    viewer().compare(result.colors[offset]);
    paintSelection();
  }
  for (const button of buttons)
    button.onclick = () => {
      offset = Number(button.dataset.offset);
      apply();
    };
  $("ov-probe").onclick = () => {
    if (!result) return;
    const j = result.probes[offset],
      w = result.a.info.width;
    if (j >= 0) {
      probe(j % w, Math.floor(j / w));
      root.scrollTop = 0;
    }
  };
  save.onclick = async () => {
    const version = controller,
      pair = result;
    if (!pair) return;
    save.disabled = true;
    try {
      const { zipSync } = await import("/preview/observation.bundle.js");
      const inputs = await Promise.all([pair.a.blob.arrayBuffer(), pair.b.blob.arrayBuffer()]);
      if (!current(version) || !active) return;
      const archive = zipSync(
        {
          "a.zip": new Uint8Array(inputs[0]),
          "b.zip": new Uint8Array(inputs[1]),
          "overlap.json": new TextEncoder().encode(JSON.stringify(pair.report, null, 2)),
        },
        { level: 0, mtime: new Date(2000, 0, 1) },
      );
      RW.save(new Blob([archive], { type: "application/zip" }), world.id + "-overlap.zip");
    } catch (e) {
      if (current(version)) title("ov-wait", e.message);
    } finally {
      if (current(version)) save.disabled = false;
    }
  };
  options.onchange = request;
  $("ov-retry").onclick = request;
  return {
    show: display,
    selection: paintSelection,
    clear() {
      display(false);
      stop();
      options.value = "step";
      root.scrollTop = 0;
      canvas.width = canvas.height = 1;
    },
  };
};
