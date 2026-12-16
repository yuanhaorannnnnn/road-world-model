// A frame is an observation, never a simulator step. Use its actual calibration
// for pixel centres. Missing optical depth never yields a world coordinate.
RW.viewInspector = function (w, viewer, unzip) {
  const { byId: $, text } = RW;
  const dialog = $("sensor"),
    canvas = $("view-canvas"),
    ctx = canvas.getContext("2d", { alpha: false });
  const state = $("view-state"),
    base = $("view-base"),
    slider = $("divider");
  const key = RW.scope(w) + ".saved-pose";
  const depthColors = ["#86f3d1", "#27bbcc", "#407aff", "#493aaf", "#252243"];
  const colors = ["#141f31", "#92a7bf", "#477dff", "#6adac4", "#ad7bc6", "#ecb45f", "#b96866", "#f386ab", "#eef675"];
  const descriptions = [
    "无深度",
    "渲染深度",
    "图像与面元",
    "天空方向",
    "接触网格",
    "图像与网格",
    "扩展估计",
    "图像与扩展层",
    "多视图估色",
  ];
  const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  const swatches = colors.map(rgb),
    scale = depthColors.map(rgb);
  const rimColors = ["#182538", "#649fe0", "#ffe080", "#ff7494"],
    rimSwatches = rimColors.map(rgb);
  const rimLabels = ["非扩展区域", "变化较小", "失去深度", "深度突变"];
  const sensitivityControl = dialog.querySelector('[data-film="sensitivity"]');
  const mixControl = dialog.querySelector('[data-film="mix"]');
  let bookmark,
    orbit,
    serial = 0,
    queued,
    active = false,
    current,
    layer = "color",
    u = 0,
    v = 0;
  const sliders = [];
  const projective = w.renderer === "projective";
  const extended = $("extend-color"),
    findExtra = $("find-extra");
  $("view-extra").hidden = !projective;
  extended.onchange = () => render();
  findExtra.onclick = () => {
    if (!current?.additional) return;
    const ids = current.additional;
    // Pick the closest additional colour in image space.
    let best = -1,
      cost = Infinity;
    const width = current.info.width;
    for (let i = 0; i < ids.length; i++) {
      if (!ids[i]) continue;
      const x = i % width,
        y = Math.floor(i / width),
        d = (x - u) ** 2 + (y - v) ** 2;
      if (d < cost) {
        best = i;
        cost = d;
      }
    }
    if (best >= 0) {
      select(best % width, Math.floor(best / width));
      canvas.focus({ preventScroll: true });
    }
  };
  const ruler = RW.pixelRuler(w, viewer, dialog, canvas, descriptions);
  const observation = RW.observationPanel(w, {
    frame: () => current,
    unzip,
    bookmark: () => bookmark,
    decode,
    ruler,
    select,
    palette: swatches,
    descriptions,
    key: (e) => canvas.onkeydown(e),
    focus: () => canvas.focus({ preventScroll: true }),
  });
  let walkPose = null,
    receiptPose = null;
  if (projective || ["layered","points","scenery"].includes(w.renderer)) descriptions[1] = "几何面元";
  const canSave = () => {
    base.querySelector('[value="saved"]').disabled = !bookmark;
  };
  try {
    bookmark = JSON.parse(localStorage.getItem(key))?.pose;
  } catch {}
  canSave();
  const camera = () => ({ spawn: null, saved: bookmark, walk: walkPose, receipt: receiptPose, orbit })[base.value];
  $("sweep-view").hidden = !w.sweeps;
  $("sweep-view").onclick = () => {
    if (!current) return;
    try {
      const id = crypto.randomUUID();
      sessionStorage.setItem(RW.scope(w) + ".scan", JSON.stringify({ id, pose: current.info.world_from_camera }));
      location.assign(RW.url("/sweep.html", w, { pose: id }));
    } catch (e) {
      $("saved-note").textContent = e.message;
    }
  };
  const ready = (ok) => {
    $("sweep-view").disabled = !ok;
    $("pin-view").disabled = $("export-view").disabled = !ok;
    $("open-observation").disabled = !ok || !current.info.counts.some((n, i) => n > 0 && ![0, 3, 8].includes(i));
    canvas.hidden = !ok;
    state.hidden = ok;
  };
  const label = (title, color) => {
    const node = text("span", title);
    if (color) {
      const swatch = text("i", "");
      swatch.style.background = color;
      node.prepend(swatch);
    }
    return node;
  };
  function makeKey() {
    const root = $("view-key");
    root.replaceChildren();
    slider.hidden = layer !== "compare";
    if (!current) return;
    const { info } = current;
    if (layer === "color") {
      const [absent, , , sky] = info.counts;
      const estimate = info.counts[8] || 0;
      root.append(
        label("有限深度 " + (100 * (1 - (absent + sky + estimate) / (info.width * info.height))).toFixed(1) + "%"),
      );
      if (info.reprojection)
        root.append(label("图像着色 " + (100 * info.reprojection.supported_rgb_fraction).toFixed(1) + "%"));
      if (current.additional)
        root.append(label("其中扩展取色占全图 " + (100 * info.reprojection.additional_rgb_fraction).toFixed(1) + "%"));
      else root.append(label("点选画面检查像素"));
    } else if (layer === "mix") {
      root.append(label("原几何 / 纹理", "#314560"), label("高斯着色", "#2ddac0"), label("图像插值", "#fb9554"));
    } else if (layer === "source") {
      info.counts.forEach((count, i) => {
        if (count) root.append(label(descriptions[i], colors[i]));
      });
    } else if (layer === "sensitivity") {
      rimLabels.forEach((title, i) => root.append(label(title, rimColors[i])));
    } else {
      const bar = text("i", "", "scale");
      bar.style.background = "linear-gradient(90deg," + depthColors.join(",") + ")";
      root.append(label("0 m"), bar, label("≥ 80 m"), label("无深度", colors[0]));
    }
  }
  const palette = Array.from({ length: 1025 }, (_, i) => {
    const value = (i / 1024) * (scale.length - 1),
      left = Math.min(scale.length - 2, Math.floor(value)),
      t = value - left;
    return scale[left].map((c, j) => Math.round(c * (1 - t) + scale[left + 1][j] * t));
  });
  function layerImage(name) {
    if (current[name]) return current[name];
    const { info, depth, support } = current;
    const image = ctx.createImageData(info.width, info.height);
    for (let i = 0; i < support.length; i++) {
      const color =
        name === "mixMap"
          ? mixture(current.blend[i], current.fill[i])
          : name === "sensitivityMap"
            ? rimSwatches[current.sensitivity[i]]
            : name === "sourceMap"
              ? swatches[support[i]]
              : Number.isFinite(depth[i])
                ? palette[Math.round(Math.min(1, depth[i] / 80) * 1024)]
                : swatches[0];
      const p = i * 4;
      image.data[p] = color[0];
      image.data[p + 1] = color[1];
      image.data[p + 2] = color[2];
      image.data[p + 3] = 255;
    }
    current[name] = image;
    return image;
  }
  function mixture(learned, fill) {
    const original = 255 - learned - fill;
    return [
      49 * original + 45 * learned + 251 * fill,
      69 * original + 218 * learned + 149 * fill,
      96 * original + 192 * learned + 84 * fill,
    ].map((v) => Math.round(v / 255));
  }
  function values(mark) {
    if (!current) return;
    const { info, depth, support, contributors } = current,
      index = v * info.width + u;
    const z = depth[index];
    const root = $("ray");
    const add = (title, value, metric) => root.append(text("dt", title), text("dd", value, metric ? "metric" : ""));
    root.replaceChildren();
    add("像素", u + ", " + v, true);
    add("来源", descriptions[support[index]]);
    if (current.blend) {
      const part = (v) => ((100 * v) / 255).toFixed(1) + "%";
      add("高斯 / 插值", part(current.blend[index]) + " / " + part(current.fill[index]));
      add("原始图层权重", part(255 - current.blend[index] - current.fill[index]));
    }
    if (current.sensitivity?.[index]) add("面元半径减半", rimLabels[current.sensitivity[index]]);
    if (contributors) {
      const ids = RW.optics.donorNames(current, index);
      add(current.additional?.[index] ? "扩展着色帧" : "着色帧", ids.join(" · ") || "未使用图像", !!ids.length);
    }
    if (mark) {
      const point = mark.xyz_m;
      add(support[index] >= 6 ? "估计深度" : "光轴深度", z.toFixed(3) + " m", true);
      add("XYZ（m）", point.map((x) => RW.digits(x, 2)).join(", "), true);
      const ground = mark.ground_z_m;
      add("同处路面", ground == null ? "无接触网格" : "高程 " + RW.digits(ground) + " m", ground != null);
    } else {
      add("光轴深度", "无有限深度");
      add("XYZ（m）", "无法确定");
      add("同处路面", "无法定位");
    }
  }
  function draw() {
    if (!current) return;
    const { width, height } = current.info;
    if (layer === "color" || layer === "compare") ctx.drawImage(current.bitmap, 0, 0);
    if (layer === "depth" || layer === "source")
      ctx.putImageData(layerImage(layer === "depth" ? "zMap" : "sourceMap"), 0, 0);
    if (layer === "sensitivity") ctx.putImageData(layerImage("sensitivityMap"), 0, 0);
    if (layer === "mix" && current.blend) ctx.putImageData(layerImage("mixMap"), 0, 0);
    if (layer === "compare") {
      const x = Math.round((width * Number(slider.value)) / 100);
      if (x < width) ctx.putImageData(layerImage("zMap"), 0, 0, x, 0, width - x, height);
      ctx.fillStyle = "white";
      ctx.fillRect(x - 1, 0, 2, height);
    }
    const scale = Math.max(1, canvas.width / Math.max(1, canvas.clientWidth));
    const mark = ruler.mark(current, u, v, ctx, scale);
    ctx.beginPath();
    ctx.arc(u + 0.5, v + 0.5, 6 * scale, 0, Math.PI * 2);
    ctx.strokeStyle = "#132438";
    ctx.lineWidth = 3.5 * scale;
    ctx.stroke();
    ctx.strokeStyle = "white";
    ctx.lineWidth = 1.7 * scale;
    ctx.stroke();
    ctx.fillStyle = "white";
    ctx.fillRect(u + 0.5 - scale, v + 0.5 - scale, 2 * scale, 2 * scale);
    values(mark);
  }
  canvas.addEventListener("redraw", draw);
  function select(x, y) {
    if (!current) return;
    u = Math.max(0, Math.min(canvas.width - 1, Math.floor(x)));
    v = Math.max(0, Math.min(canvas.height - 1, Math.floor(y)));
    draw();
  }
  canvas.onclick = (e) => {
    const rect = canvas.getBoundingClientRect();
    select(
      ((e.clientX - rect.left) * canvas.width) / rect.width,
      ((e.clientY - rect.top) * canvas.height) / rect.height,
    );
  };
  canvas.onkeydown = (e) => {
    const delta = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!delta) return;
    e.preventDefault();
    const step = e.shiftKey ? 10 : 1;
    select(u + delta[0] * step, v + delta[1] * step);
  };
  for (const b of $("view-layers").children)
    b.onclick = () => {
      layer = b.dataset.film;
      for (const other of $("view-layers").children) other.setAttribute("aria-pressed", String(b === other));
      updateNote();
      makeKey();
      draw();
    };
  slider.oninput = draw;
  const drop = (retainPreview = false) => {
    observation.clear();
    ruler.clear();
    const retain = retainPreview && !canvas.hidden;
    current?.bitmap.close();
    current = null;
    ready(false);
    if (retain) canvas.hidden = false;
    canvas.classList.toggle("pending", retain);
    $("ray").replaceChildren();
    $("view-key").replaceChildren();
    $("view-shape").textContent = $("saved-note").textContent = "";
  };
  async function decode(blob) {
    const files = unzip(new Uint8Array(await blob.arrayBuffer()));
    const info = JSON.parse(new TextDecoder().decode(files["view.json"]));
    if (Object.keys(info.sha256).some((k) => !(k in files))) throw new Error("取景文件不完整。");
    for (const [key, raw] of Object.entries(files)) {
      if (key === "view.json") continue;
      const digest = await crypto.subtle.digest("SHA-256", raw);
      const actual = Array.from(new Uint8Array(digest), (n) => n.toString(16).padStart(2, "0")).join("");
      if (actual !== info.sha256[key]) throw new Error("取景文件摘要不一致。");
    }
    const support = files["support.u8"],
      raw = files["depth.f32"],
      contributors = files["contributors.u8"];
    const blend = files["blend.u8"],
      fill = files["fill.u8"];
    if (
      !!blend !== !!fill ||
      (blend &&
        (blend.length !== support.length || fill.length !== support.length || blend.some((v, i) => v + fill[i] > 255)))
    )
      throw new Error("外观权重与像素不一致。");
    const sensitivity = files["sensitivity.u8"];
    const extra = files["additional.u16"];
    if (
      info.schema !== "roadworld.view.v1" ||
      info.world !== w.id ||
      info.version !== w.version ||
      (w.appearance_sha256 && w.appearance_sha256 !== info.renderer.appearance_sha256) ||
      (sensitivity && sensitivity.length !== support.length) ||
      raw.length !== info.width * info.height * 4 ||
      support.length !== info.width * info.height ||
      (contributors && contributors.length !== support.length) ||
      !!extra !== Array.isArray(info.additional_views) ||
      (extra && (!contributors || extra.length !== support.length * 2))
    )
      throw new Error("取景数据与当前世界不匹配。");
    const depth = new Float32Array(support.length);
    const floats = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    for (let i = 0; i < depth.length; i++) depth[i] = floats.getFloat32(4 * i, true);
    let additional;
    if (extra) {
      const data = new DataView(extra.buffer, extra.byteOffset, extra.byteLength);
      additional = new Uint16Array(support.length);
      let count = 0;
      for (let i = 0; i < additional.length; i++) {
        const code = data.getUint16(2 * i, true);
        if (!code) continue;
        if (code > info.additional_views.length || contributors[i] || ![2, 5, 7].includes(support[i]))
          throw new Error("扩展着色帧不匹配。");
        additional[i] = code;
        count++;
      }
      if (count / support.length !== info.reprojection.additional_rgb_fraction)
        throw new Error("扩展取色覆盖率不一致。");
    }
    const bitmap = await createImageBitmap(new Blob([files["color.jpg"]], { type: "image/jpeg" }));
    if (bitmap.width !== info.width || bitmap.height !== info.height) {
      bitmap.close();
      throw new Error("图像与深度尺寸不匹配。");
    }
    const hash = await crypto.subtle.digest("SHA-256", files["view.json"]);
    const manifestDigest = Array.from(new Uint8Array(hash), (n) => n.toString(16).padStart(2, "0")).join("");
    return {
      blob,
      info,
      depth,
      bitmap,
      jpeg: files["color.jpg"],
      support,
      contributors,
      blend,
      fill,
      sensitivity,
      additional,
      manifestDigest,
    };
  }
  async function drain() {
    active = true;
    while (queued) {
      const job = queued;
      queued = null;
      try {
        const res = await fetch(RW.url("/api/road/view", w), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(job.pose),
        });
        if (!res.ok) throw new Error((await res.json()).error || "机位不可用。");
        const observation = await decode(await res.blob());
        if (job.serial !== serial || !dialog.open) {
          observation.bitmap.close();
          continue;
        }
        const { width, height } = observation.info;
        current = observation;
        observation.request = job.pose;
        findExtra.disabled = !current.additional || !current.info.reprojection.additional_rgb_fraction;
        canvas.width = width;
        canvas.height = height;
        sensitivityControl.hidden = !current.sensitivity;
        mixControl.hidden = !current.blend;
        if (!current.blend && layer === "mix") dialog.querySelector('[data-film="color"]').click();
        if (!current.sensitivity && layer === "sensitivity") dialog.querySelector('[data-film="color"]').click();
        if (job.expected && job.expected !== observation.info.sha256["color.jpg"]) {
          throw new Error("机位复算的图像已改变。请重新打开漫游并核对渲染版本。");
        }
        if (job.reset) {
          u = Math.floor(width * 0.5);
          v = Math.floor(height * 0.68);
        }
        if (job.pixel) [u, v] = job.pixel;
        if (job.receipt) {
          ruler.restore(observation, job.receipt);
          $("saved-note").textContent = "复算一致，已核对图像、深度、来源和测量值。";
        }
        $("view-shape").textContent = width + " × " + height;
        canvas.classList.remove("pending");
        ready(true);
        updateNote();
        makeKey();
        draw();
      } catch (error) {
        if (job.serial === serial && dialog.open) {
          drop();
          state.textContent = error.message;
        }
      }
    }
    active = false;
  }
  function render(reset = false, selection = {}) {
    if (!dialog.open) return;
    drop(!reset);
    const pose = Object.fromEntries(sliders.map((s) => [s.name, s.valueAsNumber]));
    findExtra.disabled = true;
    if (extended.checked && projective) pose.extended = true;
    if (camera()) pose.world_from_camera = camera();
    state.textContent = "正在渲染当前机位…";
    queued = { pose, serial: ++serial, reset, ...selection };
    if (!active) void drain();
  }
  for (const [name, caption, min, max, step, unit] of [
    ["forward_m", "向前", -10, Math.min(200, Math.ceil(w.route_length_m || 100)), 0.5, " m"],
    ["left_m", "向左", -8, 8, 0.1, " m"],
    ["up_m", "升高", -1.5, 16, 0.1, " m"],
    ["yaw_deg", "左转", -180, 180, 1, "°"],
    ["pitch_deg", "仰角", -70, 65, 1, "°"],
  ]) {
    const row = text("label", caption),
      input = text("input", ""),
      output = text("output", "");
    Object.assign(input, { name, type: "range", min, max, step, value: 0 });
    input.setAttribute("aria-label", caption);
    const show = () => (output.textContent = (input.valueAsNumber > 0 ? "+" : "") + input.value + unit);
    input.oninput = () => {
      show();
      ++serial;
      queued = null;
      drop(true);
      state.textContent = "松开滑块更新画面";
    };
    input.onchange = () => render();
    input.onpointerup = () =>
      requestAnimationFrame(() => {
        if (!current && !active && !queued && dialog.open) render();
      });
    show();
    row.append(input, output);
    $("adjust").append(row);
    sliders.push(input);
  }
  function reset(selection = {}) {
    for (const input of sliders) {
      input.value = 0;
      input.oninput();
    }
    render(true, selection);
  }
  base.onchange = () => reset();
  $("reset-view").onclick = () => reset();
  $("export-view").onclick = () => {
    if (current) RW.save(current.blob, w.id + "-view.zip");
  };
  $("load-measurement").onclick = () => $("measurement-file").click();
  $("measurement-file").onchange = async (e) => {
    const file = e.target.files?.[0],
      id = serial;
    e.target.value = "";
    if (!file) return;
    try {
      if (file.size > 262144) throw new Error("请选择单次导出的测量 JSON。");
      const m = JSON.parse(await file.text());
      if (id !== serial || !dialog.open) return;
      if (m?.schema !== "roadworld.measurement.v1" || m.world !== w.id || m.version !== w.version)
        throw new Error("请选择同一世界和版本的测量 JSON。");
      if (
        !Array.isArray(m.points) ||
        ![1, 2].includes(m.points.length) ||
        !Array.isArray(m.world_from_camera) ||
        m.points.some(
          (p) =>
            !Array.isArray(p.pixel) ||
            p.pixel.length !== 2 ||
            p.pixel.some((x, i) => !Number.isInteger(x) || x < 0 || x >= (i ? m.height : m.width)),
        )
      )
        throw new Error("机位或像素记录不完整。");
      receiptPose = m.world_from_camera;
      extended.checked = projective && !!m.sha256?.["additional.u16"];
      base.querySelector('[value="receipt"]').hidden = false;
      base.value = "receipt";
      reset({ pixel: m.points.at(-1).pixel, receipt: m });
    } catch (error) {
      if (id === serial && dialog.open) {
        $("saved-note").textContent = error.message;
        $("saved-note").scrollIntoView({ block: "nearest" });
      }
    }
  };
  $("pin-view").onclick = () => {
    if (!current) return;
    try {
      const entry = { pose: current.info.world_from_camera };
      localStorage.setItem(key, JSON.stringify(entry));
      bookmark = entry.pose;
      canSave();
      $("saved-note").textContent = "已保存在此浏览器，可从基准机位列表重新载入。";
    } catch {
      $("saved-note").textContent = "浏览器无法保存机位。请导出 ZIP 留存参数。";
    }
  };
  $("view-world").textContent = RW.friendly(w);
  function updateNote() {
    if (layer === "mix") {
      $("view-note").textContent =
        "每种颜色对应当前像素的混合比例。高斯着色和插值可能填补没有深度的位置，不能据此测量距离。";
      return;
    }
    $("view-note").textContent =
      layer === "sensitivity" && current?.sensitivity
        ? "仅检查扩展层。面元半径减半后，黄色位置失去深度，红色位置的光轴距离变化超过 " +
          current.info.perturbation.difference_m +
          " m。蓝色区域仍可能有误差。原深度保持不变。"
        : current?.additional
          ? "扩展取色只补充有深度的未着色位置，使用更远的标定帧。遮挡边缘可能错色，深度与驾驶观测保持原样。"
          : w.scenery
            ? "合成环境只改变画面。深度来自原始几何面元，天空、树林和楼宇等背景不额外提供测量。"
          : projective
            ? "着色帧标出参与投影的图像。天空和多视图估色没有深度。扩展点云只供观察。"
            : w.renderer === "layered"
              ? "颜色来自标定照片与高斯模型。深度沿用几何层，未观测区域的插值不会遮挡车辆。"
              : w.renderer === "streetcrafter"
                ? "高斯深度由渲染器估计。远离采集视角时可能失真，不能替代接触网格或测量。"
                : "深度来自当前渲染器。数值沿镜头光轴计算，未命中时保留空缺。";
  }
  updateNote();
  dialog.querySelector(".close").onclick = () => dialog.close();
  dialog.onclose = () => {
    if (dialog.open || ruler.active()) return;
    ++serial;
    queued = null;
    drop();
  };
  dialog.addEventListener("discard", () => drop());
  $("open-view").disabled = false;
  $("open-view").onclick = () => {
    orbit = viewer.opticalPose();
    dialog.showModal();
    dialog.scrollTop = 0;
    base.value = "spawn";
    reset();
  };
  if (RW.params.get("inspect") === "camera") $("open-view").click();
  return (info, pixel) => {
    extended.checked = !!info.reprojection?.additional_policy;
    walkPose = info.world_from_camera;
    base.querySelector('[value="walk"]').hidden = false;
    orbit = viewer.opticalPose();
    dialog.showModal();
    dialog.scrollTop = 0;
    dialog.querySelector(".sensor-side").scrollTop = 0;
    base.value = "walk";
    // Coming from the live colour camera should preserve what was selected
    // even if a sensitivity or depth layer was examined earlier.
    dialog.querySelector('[data-film="color"]').click();
    reset({ pixel, expected: info.jpeg_sha256 });
  };
};
