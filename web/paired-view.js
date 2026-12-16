// One background, two physically sampled trajectories. Never infer labels
// from RGB. Shadows can change colour without changing the visible vehicle.
RW.pairedInspector = function (w, endpoint, report, details, timeline, seek) {
  const { byId: $, text } = RW;
  const dialog = $("paired"),
    screen = $("pair-screen"),
    canvas = $("pair-picture");
  const ctx = canvas.getContext("2d", { alpha: false, willReadFrequently: true });
  const bar = $("pair-seek"),
    divider = $("pair-divider"),
    state = $("pair-state");
  const save = $("pair-save"),
    names = details.keys.map((k) => details.labels[k]);
  const { t, index } = timeline;
  const steps = $("pair-events");
  const scan = report.kind === "scan";
  const labels = ["背景", scan ? "前车" : "旁车", "自车"];
  const lens = RW.pairLens(screen, names, labels);
  const extra = $("pair-extra");
  extra.hidden = w.renderer !== "projective";
  extra.onclick = () => {
    extra.setAttribute("aria-pressed", String(extra.getAttribute("aria-pressed") !== "true"));
    select(+bar.value);
  };
  let pixel;
  const colors = [
    [89, 208, 255],
    [213, 166, 255],
  ];
  const buttons = dialog.querySelectorAll("[data-pair]");
  let active = false,
    requested,
    pending,
    ready,
    start,
    timer,
    mode = "echo";
  const valid = (job) => dialog.open && job === requested;
  const release = (item) => item?.images.forEach((image) => image.close());
  const unit = (n) => n.toLocaleString("zh-CN");

  $("pair-road").textContent = RW.friendly(w);
  bar.max = t.length - 1;
  function marker(at, title) {
    const key = index(at);
    if (steps.querySelector('[data-index="' + key + '"]')) return;
    const btn = text("button", title);
    btn.dataset.index = key;
    btn.title = title + " · " + t[key].toFixed(2) + " s";
    btn.onclick = () => select(key);
    steps.append(btn);
  }
  marker(t[0], "起点");
  const important = scan
    ? [
        [0, "brake_command", "制动"],
        [0, "brake_applied", "生效"],
        [1, "chassis_collision", "接触"],
      ]
    : [
        [1, "brake_command", "制动"],
        [1, "brake_applied", "生效"],
        [0, "cutin_trigger", "触发"],
        [0, "cross", "越线"],
        [0, "cutin_complete", "完成"],
      ];
  for (const [i, type, caption] of important) {
    const e = report.runs[details.keys[i]].events.find((e) => e.type === type);
    if (e) marker(e.time_s, caption);
  }
  if (steps.childElementCount < 4) marker(t.at(-1), "结束");

  function resize() {
    if (!dialog.open || !ready) return;
    const room = screen.parentNode;
    const scale = Math.min(room.clientWidth / canvas.width, room.clientHeight / canvas.height);
    screen.style.width = canvas.width * scale + "px";
    screen.style.height = canvas.height * scale + "px";
    lens.place(ready, canvas.width * scale, canvas.height * scale);
  }
  new ResizeObserver(resize).observe(screen.parentNode);
  function stats(at) {
    const samples = details.keys.map((key) => report.runs[key].frames[at]);
    samples.forEach((f, i) => {
      const gap = text("strong", details.gapLabel(f.gap) + " m");
      gap.title = details.basis + " " + f.gap + " m";
      $(i ? "pair-b" : "pair-a").replaceChildren(
        text("b", names[i]),
        gap,
        text("small", details.basis),
        text("small", "车速 " + (Math.abs(f.speed) * 3.6).toFixed(1) + " km/h"),
      );
    });
    const [a, b] = samples;
    const distance = Math.hypot(...a.ego.slice(0, 3).map((v, i) => v - b.ego[i]));
    $("pair-distance").textContent = (distance > 0 && distance < 0.005 ? "< 0.01" : distance.toFixed(2)) + " m";
    $("pair-distance").title = "两次自车参考点的三维距离 " + distance + " m";
    $("pair-prev").disabled = at === 0;
    $("pair-next").disabled = at === t.length - 1;
    $("pair-time").textContent = t[at].toFixed(2) + " s";
    bar.style.setProperty("--progress", (100 * at) / (t.length - 1) + "%");
    bar.setAttribute("aria-valuetext", $("pair-time").textContent);
    for (const btn of steps.children) btn.setAttribute("aria-current", String(+btn.dataset.index === at));
  }
  function wipe() {
    if (!ready || mode !== "wipe") return;
    const [a, b] = ready.images;
    const fraction = +divider.value / 1000;
    const x = Math.round(canvas.width * fraction);
    ctx.drawImage(b, 0, 0);
    if (x) ctx.drawImage(a, 0, 0, x, canvas.height, 0, 0, x, canvas.height);
    screen.style.setProperty("--split", 100 * fraction + "%");
    divider.setAttribute("aria-valuetext", names[0] + " " + (fraction * 100).toFixed(1) + "%");
  }
  function paint() {
    dialog.dataset.display = mode;
    divider.hidden = mode !== "wipe";
    canvas.tabIndex = mode === "wipe" ? -1 : 0;
    if (ready && mode === "wipe") lens.reset();
    $("pair-cursor").hidden = true;
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.pair === mode));
    $("pair-help").textContent = {
      echo: "共用跟拍机位 · 彩色轮廓为两种策略的合成车身",
      wipe: "左右拖动查看同一时刻 · 原图使用同一静态背景",
      mask: "颜色标明各组可见车身 · 白色为两组重合部分",
    }[mode];
    if (ready) {
      if (mode === "wipe") wipe();
      else drawPairedOverlay(ctx, ready, colors, mode);
    }
  }
  function pixelAt(x, y) {
    if (!ready || mode === "wipe") return;
    const rect = canvas.getBoundingClientRect();
    if (x < 0 || x >= canvas.width || y < 0 || y >= canvas.height) return;
    pixel = [x, y];
    const values = ready.masks.map((m) => labels[m[y * canvas.width + x]]);
    const cursor = $("pair-cursor");
    cursor.hidden = false;
    const precise = lens.draw(x, y, true);
    cursor.classList.toggle("position", precise);
    if (precise) {
      cursor.textContent = x + ", " + y;
      cursor.style.left = "50%";
      cursor.style.top = "";
      return;
    }
    const [mx, my] = [(x / canvas.width) * rect.width, (y / canvas.height) * rect.height];
    cursor.replaceChildren(
      text("span", x + ", " + y),
      text("b", names[0] + " · " + values[0]),
      text("b", names[1] + " · " + values[1]),
    );
    cursor.style.left = Math.max(0, Math.min(rect.width - cursor.offsetWidth, mx + 14)) + "px";
    cursor.style.top =
      Math.max(
        0,
        Math.min(rect.height - cursor.offsetHeight, y > canvas.height * 0.45 ? my - cursor.offsetHeight - 14 : my + 14),
      ) + "px";
  }
  canvas.onpointermove = canvas.onpointerdown = (e) => {
    const rect = canvas.getBoundingClientRect();
    pixelAt(
      Math.floor(((e.clientX - rect.left) * canvas.width) / rect.width),
      Math.floor(((e.clientY - rect.top) * canvas.height) / rect.height),
    );
  };
  canvas.onkeydown = (e) => {
    if (!ready) return;
    const shift = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!shift) return;
    e.preventDefault();
    const [x, y] = pixel ?? [Math.floor(canvas.width / 2), Math.floor(canvas.height / 2)];
    pixelAt(x + shift[0] * (e.shiftKey ? 10 : 1), y + shift[1] * (e.shiftKey ? 10 : 1));
  };
  canvas.onpointerleave = (e) => {
    if (e.pointerType !== "touch") {
      $("pair-cursor").hidden = true;
      lens.reset();
    }
  };
  async function decode(raw, at, unzipSync) {
    const files = unzipSync(new Uint8Array(raw), {
      filter: ({ name }) => ["pair.json", "first.png", "second.png", "first.u8", "second.u8"].includes(name),
    });
    const info = JSON.parse(new TextDecoder().decode(files["pair.json"]));
    const same = (s, i) => {
      const key = details.keys[i],
        f = report.runs[key].frames[at];
      return (
        s.case === key &&
        f.gap === s.gap &&
        f.speed === s.speed &&
        ["npc", "ego"].every((k) => s[k].length === 7 && f[k].every((v, j) => v === s[k][j]))
      );
    };
    if (
      info.schema !== "roadworld.paired-view.v1" ||
      info.world !== w.id ||
      info.version !== w.version ||
      info.frame !== at ||
      info.time_s !== t[at] ||
      info.samples.length !== 2 ||
      !info.samples.every(same)
    ) {
      throw new Error("图像与当前世界或物理样本不匹配。");
    }
    const masks = [files["first.u8"], files["second.u8"]];
    if (masks.some((a) => a.length !== info.width * info.height)) throw new Error("车辆掩码尺寸异常。");
    const result = { raw, info, masks, images: [] };
    try {
      for (const name of ["first.png", "second.png"]) {
        const image = await createImageBitmap(new Blob([files[name]], { type: "image/png" }));
        result.images.push(image);
        if (image.width !== info.width || image.height !== info.height) throw new Error("取景尺寸与标定不一致。");
      }
    } catch (e) {
      release(result);
      throw e;
    }
    return result;
  }
  async function run() {
    if (active) return;
    active = true;
    while (pending) {
      const job = pending;
      pending = null;
      try {
        const { unzipSync } = await import("/preview/viewer.bundle.js");
        if (!valid(job)) continue;
        const resp = await fetch(
          RW.url(endpoint + "/pair.zip", w, { frame: job.at, extended: job.extended ? 1 : null }),
        );
        if (!resp.ok) throw new Error((await resp.json()).error || "未能生成同机位画面。");
        const raw = await resp.arrayBuffer();
        if (!valid(job)) continue;
        const result = await decode(raw, job.at, unzipSync);
        if (!valid(job)) {
          release(result);
          continue;
        }
        if (!!result.info.additional_views !== job.extended) {
          release(result);
          throw new Error("取色模式不一致。");
        }
        ready = result;
        const { width, height, changed_ids: count } = ready.info;
        canvas.width = width;
        canvas.height = height;
        resize();
        paint();
        screen.hidden = false;
        state.hidden = true;
        save.disabled = false;
        $("pair-count").textContent = count
          ? unit(count) + " / " + unit(width * height) + " 像素的车辆归属不同"
          : "当前可见车辆掩码一致";
        if (job.extended)
          $("pair-count").append(
            " · 扩展取色 " + (result.info.reprojection.additional_rgb_fraction * 100).toFixed(1) + "%",
          );
        canvas.dataset.frame = String(job.at);
      } catch (e) {
        if (!valid(job)) continue;
        const retry = text("button", "重试");
        retry.onclick = () => select(job.at);
        state.replaceChildren(e.message, retry);
        state.hidden = false;
      }
    }
    active = false;
  }
  function select(at, interactive = false) {
    clearTimeout(timer);
    pending = null;
    release(ready);
    lens.clear();
    pixel = null;
    ready = null;
    bar.value = at;
    stats(at);
    screen.hidden = true;
    delete canvas.dataset.frame;
    state.hidden = false;
    state.textContent = "正在合成 " + t[at].toFixed(2) + " s 的两组画面…";
    $("pair-count").textContent = "";
    save.disabled = true;
    const job = (requested = { at, extended: extra.getAttribute("aria-pressed") === "true" });
    timer = setTimeout(
      () => {
        if (valid(job)) {
          pending = job;
          void run();
        }
      },
      interactive ? 130 : 0,
    );
  }
  for (const b of buttons)
    b.onclick = () => {
      mode = b.dataset.pair;
      paint();
    };
  divider.oninput = wipe;
  bar.oninput = () => select(+bar.value, true);
  $("pair-prev").onclick = () => select(Math.max(0, +bar.value - 1));
  $("pair-next").onclick = () => select(Math.min(t.length - 1, +bar.value + 1));
  save.onclick = () => {
    if (!ready) return;
    RW.save(
      new Blob([ready.raw], { type: "application/zip" }),
      w.id +
        "-" +
        ready.info.kind +
        "-" +
        ready.info.frame +
        (ready.info.additional_views ? "-extended" : "") +
        "-pair.zip",
    );
  };
  dialog.onclose = () => {
    if (dialog.open) return;
    lens.clear();
    clearTimeout(timer);
    requested = pending = null;
    release(ready);
    ready = null;
    if (+bar.value !== start) seek(t[+bar.value]);
  };
  return (at) => {
    start = at;
    dialog.showModal();
    paint();
    select(at);
  };
};
