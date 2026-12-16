(async () => {
  const { byId: $, params, url, json, icon, friendly } = RW;
  const each = (selector, action) => document.querySelectorAll(selector).forEach(action);
  const action = (name) => document.querySelector('[data-do="' + name + '"]');
  const press = (element, yes) => element.setAttribute("aria-pressed", String(yes));
  const w = await RW.selected();
  const id = params.get("run") || "registered",
    endpoint = "/api/comparisons/" + encodeURIComponent(id);
  const report = await json(url(endpoint, w));
  if (report.world !== w.id || report.version !== w.version || report.schema !== "roadworld.comparison.v1")
    throw new Error("实验数据与当前道路版本不匹配。");
  const registered = report.kind === "registered";
  const scan = report.kind === "scan";
  action("fork").hidden = !w.futures || report.policy !== "state_feedback" || report.scenario !== "cutin";
  const [first, second] = Object.keys(RW.caseNames(report.kind));
  let key = first,
    i = 0,
    inSpace = false,
    cam = "chase",
    labels = true,
    paths = true,
    follow = false,
    inset = true,
    negative = false;
  let viewer,
    viewerPromise,
    positions,
    anchor,
    playing = false,
    generation = 0;
  let imageKey,
    queued,
    active = false,
    playingSince = 0,
    playOrigin,
    lastPreview = 0;
  let animation = 0;
  function schedule() {
    cancelAnimationFrame(animation);
    animation = requestAnimationFrame(nextFrame);
  }
  const hero = $("hero"),
    monitor = document.querySelector("#monitor img");
  const cache = new Map();
  let framing = RW.framing();
  const frames = () => report.runs[key].frames;
  const details = RW.comparisonDetails(report, w, {
    seek,
    compare: showNegative,
    endpoint,
    selected: () => key,
    locate: showCrossing,
  });
  const timeline = RW.timeline(report, details, seek);
  const { t, index, critical } = timeline;
  const map = RW.mountInset($("mapmini"), w);
  const maxSpeed = Math.max(
    1,
    ...Object.values(report.runs).flatMap((run) => run.frames.map((f) => Math.abs(f.speed))),
  );
  $("name").textContent = friendly(w);
  document.title = (report.name || "旁车切入") + " · " + friendly(w);
  each("#studio h1", (e) => {
    e.textContent = report.name || "旁车切入";
    e.title = e.textContent;
  });
  each(
    ".source",
    (e) =>
      (e.textContent = scan
        ? "观测干预回放"
        : registered
          ? "车道配准回放"
          : report.gap_basis === "route_centers"
            ? "沿轨迹切入回放"
            : "偏移切入回放"),
  );
  each(".basis", (e) => (e.textContent = details.basis));
  const baseLayers = registered ? "点云 · 接触网格 · 拟合标线" : "点云 · 接触网格";
  $("layers").textContent = baseLayers;
  if (scan) {
    $("actor-role").textContent = "前车";
    document.querySelector(".tracker span:nth-child(2)").lastChild.textContent = "前车";
    $("evidence-key").textContent = "青色为触发光束 · 粉色为采样时的命中点";
    $("back").href = "/index.html";
    $("back").removeAttribute("data-world");
    $("back").innerHTML = icon("back") + "返回世界库";
    $("edit").hidden = true;
    document.body.classList.add("scan");
  }
  for (const [n, mode] of details.keys.entries()) {
    const title = details.labels[mode];
    const button = document.querySelectorAll(".modes [data-mode]")[n];
    const selector = document.querySelectorAll(".decision [data-mode]")[n];
    button.dataset.mode = selector.dataset.mode = mode;
    button.querySelector("span").firstChild.textContent = title;
    selector.lastChild.textContent = title;
    document.querySelectorAll(".chartLegend i")[n].nextSibling.textContent = title;
    button.querySelector("small").textContent = details.describe(mode);
  }
  $("problem").hidden = true;
  $("studio").hidden = false;
  each("a[data-world]", (e) => (e.href = url(e.getAttribute("href"), w)));

  function placeLabel(role, point) {
    const label = $(role + "Label");
    const box = $("world");
    const visible = labels && point && point[0] > 0.035 && point[0] < 0.965 && point[1] > 0.1 && point[1] < 0.96;
    label.hidden = !visible;
    if (!visible) return;
    const half = label.offsetWidth / 2 + 8;
    const x = point[0] * box.clientWidth;
    const shift = Math.max(half - x, Math.min(0, box.clientWidth - half - x));
    label.style.left = x + "px";
    label.style.top = 100 * point[1] + "%";
    label.firstElementChild.style.transform = "translateX(" + shift + "px)";
  }
  function place() {
    if (inSpace) {
      placeLabel("ego", positions?.ego);
      placeLabel("npc", positions?.npc);
      return;
    }
    const box = $("world"),
      width = box.clientWidth,
      height = box.clientHeight;
    const aspect = hero.naturalWidth / hero.naturalHeight;
    if (!width || !height || !Number.isFinite(aspect) || !imageKey) {
      placeLabel("npc");
      return;
    }
    const narrow = width / height < 1.1;
    const full = Math.max(width, height * aspect);
    const imageWidth = narrow
      ? Math.max(width, Math.min(width * 2.44, full, (width * 0.84) / Math.max(0.01, framing.right - framing.left)))
      : full;
    const imageHeight = imageWidth / aspect;
    const left = RW.imageLeft(framing, width, imageWidth);
    const top = height * (narrow ? 0.47 : 0.5) - imageHeight * 0.5;
    const plane = $("cameraPlane");
    Object.assign(plane.style, {
      width: imageWidth + "px",
      height: imageHeight + "px",
      left: left + "px",
      top: top + "px",
    });
    plane.classList.toggle("fade", imageHeight < height);
    placeLabel("npc", anchor && [(left + anchor[0] * imageWidth) / width, (top + anchor[1] * imageHeight) / height]);
  }
  function imageId(at) {
    return [key, cam, at].join("/");
  }

  // Only one image is rendered at a time. Rapid seeks coalesce. A stale
  // request never changes the timestamp, the active policy or either camera.
  function fetchImage(at, commit, preview = false) {
    const request = { at, commit, key, cam, tag: imageId(at), generation };
    queued = request;
    if (!commit && !preview && imageKey !== request.tag) {
      imageKey = null;
      anchor = null;
      hero.hidden = monitor.hidden = true;
      $("previewTime").hidden = true;
      RW.frameInfo($("frame-info"), null);
      $("cameraError").hidden = false;
      $("cameraError").textContent = "正在重渲染…";
      $("previewMode").textContent = "重渲染中";
      if (!inSpace) placeLabel("npc");
    }
    if (!active) void drain();
  }
  async function drain() {
    active = true;
    while (queued) {
      const job = queued;
      queued = null;
      try {
        let entry = cache.get(job.tag);
        if (!entry) {
          const res = await fetch(url(endpoint + "/camera", w, { case: job.key, view: job.cam, frame: job.at }));
          if (!res.ok) throw new Error((await res.json()).error || "当前视角不可用");
          const src = URL.createObjectURL(await res.blob());
          try {
            const img = new Image();
            img.src = src;
            await img.decode();
            entry = {
              img,
              src,
              anchor: JSON.parse(res.headers.get("X-Actor-Anchor") || "null"),
              coverage: JSON.parse(res.headers.get("X-View-Coverage") || "null"),
            };
          } catch (error) {
            URL.revokeObjectURL(src);
            throw error;
          }
          cache.set(job.tag, entry);
          if (cache.size > 16) {
            const oldest = cache.keys().next().value;
            URL.revokeObjectURL(cache.get(oldest).src);
            cache.delete(oldest);
          }
        }
        if (job.generation !== generation || queued) continue;
        if (job.commit) {
          i = job.at;
          paint();
        }
        imageKey = job.tag;
        anchor = entry.anchor;
        framing = RW.framing(entry.coverage?.actor_visible_bounds);
        RW.frameInfo($("frame-info"), entry.coverage);
        hero.src = monitor.src = entry.src;
        hero.hidden = monitor.hidden = false;
        $("previewTime").textContent = t[job.at].toFixed(2) + " s";
        $("previewTime").hidden = !(playing && inSpace);
        hero.dataset.frame = String(job.at);
        hero.dataset.case = job.key;
        hero.dataset.view = job.cam;
        $("cameraError").hidden = true;
        monitor.alt = RW.cameraNames[job.cam] + "视角";
        $("previewMode").innerHTML = icon("camera") + monitor.alt;
        place();
        if (playing && !inSpace) schedule();
      } catch (error) {
        if (job.generation !== generation || queued) continue;
        pause();
        imageKey = null;
        anchor = null;
        hero.hidden = monitor.hidden = true;
        $("previewTime").hidden = true;
        RW.frameInfo($("frame-info"), null);
        if (!inSpace) placeLabel("npc");
        $("cameraError").textContent = error.message;
        $("cameraError").hidden = false;
        $("previewMode").textContent = "画面不可用";
      }
    }
    active = false;
  }
  hero.onload = place;
  for (const id of ["normalGap", "earlyGap"]) {
    $(id).replaceChildren(document.createTextNode(""), RW.text("span", "m"));
  }
  function paint() {
    const f = frames()[i],
      normal = report.runs[first].frames[i],
      early = report.runs[second].frames[i];
    timeline.paint(i, key);
    $("speed").textContent = (Math.abs(f.speed) * 3.6).toFixed(1);
    document.querySelector(".dial i").style.width = (100 * Math.abs(f.speed)) / maxSpeed + "%";
    $("distance").textContent = $("npcGap").textContent = details.gapLabel(f.gap) + " m";
    $("distance").title = $("npcGap").title = f.gap + " m";
    $("egoSpeed").textContent = $("speed").textContent + " km/h";
    for (const [node, value] of [
      [$("normalGap"), normal.gap],
      [$("earlyGap"), early.gap],
    ]) {
      node.firstChild.textContent = details.gapLabel(value) + " ";
      node.title = value + " m";
    }
    const diff = early.gap - normal.gap;
    $("delta").innerHTML =
      (scan ? "屏蔽扫描后，" : "提前制动后，") +
      details.basis +
      (diff === 0
        ? "相同"
        : Math.abs(diff) < 0.005
          ? "相差不足 5 mm"
          : (diff > 0 ? "多 " : "少 ") + "<strong>" + Math.abs(diff).toFixed(2) + " m</strong>");
    if (inSpace) viewer?.seek(i);
    else if (inset) map(f, frames(), report.evidence?.registration);
  }
  function seek(time, which = key) {
    pause();
    generation++;
    const changed = which !== key;
    key = which;
    i = index(time);
    if (negative && (changed || scan)) clearNegative();
    if (changed && viewer) viewer.setFrames(frames(), i);
    each("[data-mode]", (e) => press(e, e.dataset.mode === key));
    paint();
    fetchImage(i, false);
  }
  function play() {
    if (playing) {
      pause();
      return;
    }
    if (scan && negative) clearNegative();
    if (i === t.length - 1) seek(t[0]);
    playing = true;
    const button = action("play");
    button.innerHTML = icon("pause");
    button.title = "暂停";
    button.setAttribute("aria-label", button.title);
    playingSince = performance.now();
    playOrigin = t[i];
    $("previewTime").hidden = !inSpace || !imageKey;
    if (inSpace || !active) schedule();
  }
  function pause() {
    if (!playing) return;
    playing = false;
    generation++;
    queued = null;
    cancelAnimationFrame(animation);
    $("previewTime").hidden = true;
    const button = action("play");
    button.innerHTML = icon("play");
    button.title = "播放回放";
    button.setAttribute("aria-label", button.title);
    if (imageKey !== imageId(i)) fetchImage(i, false);
  }
  function nextFrame(now) {
    if (!playing || (!inSpace && active)) return;
    if (i >= t.length - 1) {
      pause();
      return;
    }
    const due = playOrigin + (now - playingSince) / 1000;
    if (due < t[i + 1]) {
      schedule();
      return;
    }
    // No artificial frames. Preserve exact events even on slower renderers.
    const next = critical.find((v) => v > i) ?? t.length - 1;
    const at = Math.min(next, Math.max(i + 1, index(Math.min(due, t[i] + 0.2))));
    if (!inSpace) {
      fetchImage(at, true);
      return;
    }
    // Spatial playback follows recorded physics samples even on a slow
    // camera. Timestamp the asynchronous inset and resync on pause.
    i = at;
    paint();
    if (!active && now - lastPreview >= 180 && !document.body.classList.contains("folded")) {
      lastPreview = now;
      fetchImage(i, false, true);
    }
    schedule();
  }
  function showError(message) {
    $("spaceError").textContent = message;
    $("spaceError").hidden = false;
  }
  async function mount() {
    if (viewer) return viewer;
    if (!viewerPromise) {
      showError("正在读取三维空间…");
      viewerPromise = import("/preview/viewer.bundle.js")
        .then((bundle) =>
          bundle.mountWorld($("viewport"), w, {
            actors: true,
            districtButton: $("street-layer"),
            onLayer: (layer) => {
              if (!w.district) return;
              const discs=action("discs");
              const surfels=layer==="surfels";
              press(discs,surfels);
              const title=surfels?"切换到接触网格":"切换到定向面元";
              discs.title=title;
              discs.setAttribute("aria-label",title);
              $("layers").textContent=layer==="district"?"重建街景 · 仿真轨迹":surfels?"定向面元":baseLayers;
            },
            actorHeight: report.actor_half_extents[2],
            egoHeight: registered ? 0.54 : 0.59,
            npcAsset: url(endpoint + "/npc.ply", w),
            evidence: registered ? report.evidence : null,
            beam: scan ? report.evidence.cases.delivered.first_brake?.observation.beam : null,
            onProject: (p) => {
              if (inSpace) {
                positions = p;
                place();
              }
            },
            onOrbit: () => {
              follow = false;
              press(action("focus"), false);
            },
            onError: showError,
            onWarning: showError,
          }),
        )
        .then((v) => {
          viewer = v;
          viewer.setFrames(frames(), i);
          viewer.paths(paths);
          viewer.compare(negative);
          if ($("spaceError").textContent === "正在读取三维空间…") $("spaceError").hidden = true;
          return v;
        })
        .catch((e) => {
          showError("无法打开三维空间 · " + e.message);
          return null;
        });
    }
    return viewerPromise;
  }
  function layout(space) {
    if (space !== inSpace) pause();
    inSpace = space;
    document.body.classList.toggle("world-mode", space);
    document.body.classList.toggle("drive", !space);
    each("nav [data-layout]", (e) => press(e, (e.dataset.layout === "world") === space));
    const target = new URL(location.href);
    target.searchParams.set("view", space ? "world" : "drive");
    history.replaceState(null, "", target);
    if (space) {
      placeLabel("npc");
      placeLabel("ego");
      mount().then((v) => {
        if (v && inSpace) {
          v.resize();
          v.seek(i);
        }
      });
    } else {
      if (inset) map(frames()[i], frames(), report.evidence?.registration);
      place();
    }
    timeline.resize();
  }
  let lineSelection;
  function showCrossing(alignment, which, shift, title, hit) {
    clearNegative();
    const at = hit?.nearest_index ?? i;
    seek(t[at], which);
    const selection = (lineSelection = { alignment, shift, hit });
    negative = true;
    $("negative").hidden = false;
    $("evidence-key").textContent = [
      title + (shift ? (shift > 0 ? "左移 " : "右移 ") + Math.abs(shift) + " m" : " · 原拟合"),
      hit ? "黄圈为 " + hit.time_s.toFixed(3) + " s 交点" : "保持当前时刻",
      shift ? "粉色为错位线" : "绿色为留出点",
    ].join(" · ");
    layout(true);
    follow = false;
    press(action("focus"), false);
    mount().then((v) => {
      if (!v || lineSelection !== selection) return;
      v.lanes(alignment, shift, false, hit?.xyz_m);
      v.home();
    });
  }
  function showNegative(time) {
    seek(time, first);
    negative = true;
    $("negative").hidden = false;
    layout(true);
    follow = false;
    press(action("focus"), false);
    mount().then((v) => {
      v?.compare(negative);
      if (negative && scan) v?.focusBeam();
      else v?.home();
    });
  }
  function clearNegative() {
    if (lineSelection) viewer?.lanes(null);
    lineSelection = null;
    negative = false;
    $("negative").hidden = true;
    viewer?.compare(false);
    if (scan && !follow) viewer?.home();
  }
  function switchCam(view) {
    cam = view;
    for (const c of Object.keys(RW.cameraNames)) press(action(c), cam === c);
    seek(t[i]);
  }
  function tags() {
    labels = !labels;
    each('[data-do="tags"]', (e) => press(e, labels));
    place();
  }
  const showPair = RW.pairedInspector(w, endpoint, report, details, timeline, seek);
  let exporting;
  const exportDialog = $("export");
  exportDialog.addEventListener("close", () => {
    exporting?.abort();
    exporting = null;
  });
  function preparing(yes) {
    for (const e of exportDialog.querySelectorAll("input, [data-do=review]")) e.disabled = yes;
  }
  async function exportReview() {
    if (exporting) return;
    const work = (exporting = new AbortController());
    const step = i;
    const status = $("review-status");
    preparing(true);
    status.className = "";
    status.textContent = "正在生成同机位画面和离线记录…";
    try {
      const path = url(endpoint + "/review.html", w, {
        frame: step,
        spatial: Number($("review-spatial").checked),
        extended: Number($("review-extra").checked),
      });
      const res = await fetch(path, { signal: work.signal });
      if (!res.ok) throw new Error((await res.json()).error || "报告生成失败。");
      const blob = await res.blob();
      if (exporting !== work || !exportDialog.open) return;
      const slug = [w.id, report.id || report.kind, step].join("-").replace(/[^a-zA-Z0-9_.-]/g, "_");
      RW.save(blob, slug + ".html");
      status.textContent = "已生成 " + (blob.size / 1048576).toFixed(1) + " MiB 报告，正在下载。";
    } catch (error) {
      if (exporting !== work || work.signal.aborted) return;
      status.className = "error";
      status.textContent = error.message;
    } finally {
      if (exporting === work) {
        exporting = null;
        preparing(false);
      }
    }
  }
  const handlers = {
    fork() {
      pause();
      const frame = report.runs[key]?.frames[i];
      if (frame) location.assign(url("/futures.html", w, { run: id, ms: Math.round(frame.t * 1000), case: key }));
    },
    pair: () => {
      pause();
      showPair(i);
    },
    play,
    prev: () => seek(t[Math.max(i - 1, 0)]),
    next: () => seek(t[Math.min(i + 1, t.length - 1)]),
    cockpit: () => switchCam("cockpit"),
    elevated: () => switchCam("elevated"),
    chase: () => switchCam("chase"),
    fold: () => {
      document.body.classList.toggle("folded");
      press(action("fold"), document.body.classList.contains("folded"));
    },
    zoom: () => viewer?.zoom(0.76),
    out: () => viewer?.zoom(1.32),
    focus: () => {
      if (!viewer) return;
      follow = !follow;
      press(action("focus"), follow);
      viewer.follow(follow);
    },
    path: () => {
      paths = !paths;
      press(action("path"), paths);
      viewer?.paths(paths);
    },
    discs: async (button) => {
      if (!viewer) return;
      pause();
      button.disabled = true;
      const on = button.getAttribute("aria-pressed") !== "true";
      try {
        await viewer.layer(on ? "surfels" : "survey");
        press(button, on);
        const label = on ? "切换到接触网格" : "切换到定向面元";
        button.setAttribute("aria-label", label);
        button.title = label;
        $("layers").textContent = on ? "定向面元" + (registered ? " · 拟合标线" : "") : baseLayers;
      } catch (error) {
        showError(error.message);
      } finally {
        button.disabled = false;
      }
    },
    tags,
    overlay: () => {
      inset = !inset;
      press(action("overlay"), inset);
      $("inset").hidden = !inset;
      paint();
    },
    notes: () => {
      pause();
      details.tab("summary");
    },
    validation: () => {
      pause();
      details.tab("geometry");
    },
    removeNegative: clearNegative,
    export: () => {
      pause();
      preparing(false);
      $("review-status").textContent = "";
      $("review-time").textContent = t[i].toFixed(2) + " s";
      $("review-extra").parentElement.hidden = w.renderer !== "projective";
      $("review-extra").checked = $("pair-extra").getAttribute("aria-pressed") === "true";
      exportDialog.showModal();
    },
    review: exportReview,
    csv: () => details.exportFile("csv"),
    json: () => details.exportFile("json"),
    close: (e) => e.closest("dialog").close(),
    fullscreen: () => {
      if (document.fullscreenElement) document.exitFullscreen();
      else document.documentElement.requestFullscreen();
    },
  };
  each("[data-do]", (e) => (e.onclick = () => handlers[e.dataset.do](e)));
  each("[data-layout]", (e) => (e.onclick = () => layout(e.dataset.layout === "world")));
  each("[data-mode]", (e) => (e.onclick = () => seek(t[i], e.dataset.mode)));
  press(action("path"), true);
  press(action("overlay"), true);
  each('[data-do="tags"]', (e) => press(e, true));
  action("fullscreen").hidden = !document.fullscreenEnabled;
  document.addEventListener(
    "fullscreenchange",
    () => (action("fullscreen").innerHTML = icon(document.fullscreenElement ? "exit" : "expand")),
  );
  document.addEventListener("keydown", (e) => {
    if (document.querySelector("dialog[open]") || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.code === "Space" && e.target.closest("a,button")) return;
    if (e.code === "Space" || e.code === "ArrowLeft" || e.code === "ArrowRight") {
      e.preventDefault();
      if (e.code === "Space") {
        if (!e.repeat) play();
      } else handlers[e.code === "ArrowLeft" ? "prev" : "next"]();
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });
  addEventListener("pagehide", (e) => {
    pause();
    if (!e.persisted) {
      viewer?.destroy();
      for (const entry of cache.values()) URL.revokeObjectURL(entry.src);
    }
  });
  new ResizeObserver(place).observe($("world"));
  const contact = scan ? report.runs[second].events.find((e) => e.type === "chassis_collision") : null;
  const start = contact?.time_s ?? details.trigger(key)?.time_s ?? frames().reduce((a, b) => (b.gap < a.gap ? b : a)).t;
  i = index(start);
  // A geometric crossing can lie between samples. Jump only to a real,
  // explicitly named sample of this local run and keep its original clock.
  const sample = params.get("sample");
  const branch = params.get("branch");
  if (
    report.kind === "local" &&
    [first, second].includes(branch) &&
    /^(0|[1-9]\d*)$/.test(sample) &&
    Number(sample) < t.length
  ) {
    i = Number(sample);
    key = branch;
    each("[data-mode]", (e) => press(e, e.dataset.mode === key));
  }
  layout(params.get("view") === "world");
  switchCam("chase");
})().catch((error) => {
  RW.byId("studio").hidden = true;
  const panel = RW.byId("problem");
  panel.hidden = false;
  panel.querySelector("h1").textContent = "未能打开实验";
  panel.querySelector("p").textContent = error.message;
});
