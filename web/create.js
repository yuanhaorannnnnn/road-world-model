// Previews stay outside the active catalog until the user explicitly joins
// that exact version. Input files are read only by a user-initiated preview.
(async () => {
  const { byId: $, json, text, save, url } = RW;
  const form = $("settings"),
    field = (name) => form.elements.namedItem(name);
  const stage = $("stage"),
    status = $("status"),
    message = $("problem");
  const layers = [...stage.querySelectorAll("[data-layer]")];
  const sceneButtons = [...stage.querySelectorAll("button")];
  const modes = ["design", "file"];
  const [config, catalog] = await Promise.all([json("/api/builds"), json("/api/worlds")]);
  if (!["library", "session"].includes(config.mode))
    throw new Error("当前服务未启用本地构建。请从世界库选择点云工作区。");
  const known = new Set(catalog.worlds.map((w) => w.id));
  let number = 1;
  while (known.has("road-" + String(number).padStart(2, "0"))) number++;
  const fresh = String(number).padStart(2, "0");
  field("id").value = "road-" + fresh;
  const designs = RW.designSelector(config, catalog, () => {
    selectDesign();
    change(false, true);
  });
  if (designs.recipe) {
    const { spawn_m, radius_m, follow_route } = designs.recipe;
    field("spawn_m").value = spawn_m;
    field("radius_m").value = radius_m;
    field("follow_route").checked = follow_route;
  }
  let titleEdited = false;
  field("title").addEventListener("input", () => {
    titleEdited = true;
  });
  const sliders = {};
  const inputs = {
    length_m: ["路段长度", "m", 1],
    width_m: ["路面宽度", "m", 0.5],
    turn_deg: ["总转角", "°", 1],
    grade_pct: ["纵坡", "%", 0.5],
  };
  for (const [name, [title, unit, step]] of Object.entries(inputs)) {
    const row = text("label", title),
      input = text("input", ""),
      output = text("output", "");
    sliders[name] = input;
    Object.assign(input, {
      name,
      type: "range",
      min: config.limits[name][0],
      max: config.limits[name][1],
      step,
      value: designs.recipe?.design[name] ?? config.design[name],
    });
    if (designs.recipe && input.valueAsNumber !== designs.recipe.design[name]) {
      input.step = "any";
      input.value = designs.recipe.design[name];
    }
    input.setAttribute("aria-label", title);
    input.oninput = () => {
      const n = input.valueAsNumber;
      const label = name === "turn_deg" && n ? (n > 0 ? "左转 " : "右转 ") + Math.abs(n) : String(n);
      output.textContent = label + (unit === "m" ? " " : "") + unit;
      input.setAttribute("aria-valuetext", output.textContent);
      input.style.setProperty("--portion", (100 * (n - Number(input.min))) / (input.max - input.min) + "%");
    };
    input.oninput();
    row.append(output, input);
    $("sliders").append(row);
  }
  let source,
    file,
    current,
    viewer,
    pending,
    active = false,
    token = 0,
    timer,
    layerRevision = 0,
    registering = false,
    mode = "survey",
    near = false;
  const pressed = (el, value) => el.setAttribute("aria-pressed", String(value));
  const count = (x) => x.toLocaleString("zh-CN");
  const fileSize = (n) => (n / 1048576).toFixed(2) + " MiB";
  const scenic = (layer) => ["scenery", "support"].includes(layer);
  function selectDesign() {
    const useScene = source === "design" && designs.scene;
    mode = useScene ? "scenery" : "survey";
    if (!titleEdited) field("title").value = (source === "design" ? designs.name : "点云道路") + " " + fresh;
    near = false;
    for (const button of layers) if (scenic(button.dataset.layer)) button.hidden = !useScene;
    $("landscape").hidden = !useScene;
    field("seed").disabled = !useScene;
    $("based-on").hidden = source !== "design" || !designs.recipe;
    tools();
  }
  function problem(msg = "") {
    message.hidden = !msg;
    message.textContent = msg;
  }
  function notice(msg = "") {
    $("notice").hidden = !msg;
    $("notice-label").textContent = msg;
    $("blueprint").hidden = true;
  }
  function tools() {
    for (const button of sceneButtons) button.disabled = !viewer || !current;
    for (const button of layers) pressed(button, button.dataset.layer === mode);
    pressed($("near"), near);
    $("crossing").hidden = !scenic(mode);
    $("scene-note").hidden = !current || !viewer || !scenic(mode);
    $("scene-note").textContent = mode === "support" ? "青色 · 接触网格" : "合成环境 · 仅影响画面";
    $("scene-note").classList.toggle("support", mode === "support");
    $("scale").hidden = mode !== "survey";
    if (scenic(mode)) $("spawn").hidden = true;
    stage.querySelector(".legend").hidden = !current || !viewer || scenic(mode);
    $("export-world").disabled = !current;
    $("sample").disabled = !current || !current.spec.design;
    $("landscape").disabled = !current?.spec.scenery;
    $("preview").disabled = source !== "file" || !file || registering;
    $("join").disabled = !current || registering || !!current?.storage;
  }
  function drop() {
    layerRevision++;
    $("start-camera").hidden = true;
    viewer?.destroy();
    viewer = null;
    $("spawn").hidden = true;
    stage.querySelector(".legend").hidden = true;
  }
  function clear() {
    layerRevision++;
    const old = current;
    current = null;
    if (!old?.storage && old?.ticket) void discard(old.ticket);
    for (const id of ["length", "area", "surfels", "error"]) $(id).textContent = "—";
    $("diagnostic").hidden = true;
    $("limit").hidden = true;
    $("start-camera").hidden = true;
    tools();
  }
  function info() {
    const { world, remaining_m, reference_xy, supported_samples, nominal_reach_m: reach, spec, inputs } = current;
    $("length").textContent = world.route_length_m.toFixed(1) + " m";
    $("area").textContent = count(Math.round(world.area_m2)) + " m²";
    $("surfels").textContent = count(world.surfels);
    const p95 = world.evidence.absolute_p95_m;
    $("error").textContent = p95 == null ? "未测量" : (p95 * 100).toFixed(2) + " cm";
    $("support").textContent =
      "参考线有支撑 " +
      count(supported_samples) +
      " / " +
      count(reference_xy.length) +
      " 点。" +
      (p95 == null
        ? inputs.check_points
          ? "检查点没有共同路面支持。"
          : "未提供留出检查点。"
        : "可比检查点 " +
          count(world.evidence.covered_points) +
          " / " +
          count(inputs.check_points) +
          "。" +
          (spec.design ? "与建模点来自同一函数，仅反映拟合误差。" : "请另行核实检查点是否独立。"));
    const short = spec.follow_route && remaining_m < reach;
    $("limit").hidden = spec.follow_route && !short;
    $("limit").classList.toggle("caution", short);
    $("limit").textContent = spec.follow_route
      ? "起点后还剩 " +
        remaining_m.toFixed(1) +
        " m。" +
        (short
          ? "默认切入要求至少 " + reach + " m，旁车可能提前到达终点。"
          : "默认切入的旁车沿参考线行驶，侧向支撑需在实验中检查。")
      : "沿起点航向编排，弯道可能超出接触范围。";
    $("diagnostic").hidden = false;
    const backdrop = !!world.scenery;
    $("camera-heading").textContent = $("camera-title").textContent = backdrop ? "起点相机" : "起点投影";
    $("thumb").alt = $("camera-full").alt = backdrop ? "跟拍机位下的合成道路环境" : "沿道路起点方向投影得到的点云";
    $("camera-note").textContent = backdrop
      ? "从起点的跟拍机位渲染。环境提供合成画面，路面接触、几何深度和激光回波仍由原始道路数据决定。"
      : "虚拟相机采用跟拍机位，只投影当前点云。深色背景表示没有可见面元。";
    $("thumb").onload = () => {
      if (current && $("thumb").src.includes(current.ticket)) $("start-camera").hidden = near;
    };
    $("thumb").src = "/api/builds/" + current.ticket + "/cover.jpg";
    status.textContent = "预览已就绪";
    stage.classList.remove("pending");
    tools();
  }
  async function display(record, rev) {
    const { mountWorld } = await import("/preview/viewer.bundle.js");
    if (rev !== token) return;
    drop();
    const spacing = record.world.route_length_m <= 200 ? 10 : Math.ceil(record.world.route_length_m / 200) * 10;
    $("scale").textContent = "网格间距 " + spacing + " m";
    const view = await mountWorld($("viewport"), record.world, {
      assetRoot: "/api/builds/" + record.ticket + "/",
      gridStep: spacing,
      onSpawn: (xy) => {
        if (rev !== token) return;
        const marker = $("spawn");
        marker.hidden = !xy || near || scenic(mode);
        if (xy) {
          marker.style.left = 100 * xy[0] + "%";
          marker.style.top = 100 * xy[1] + "%";
        }
      },
      onOrbit: () => {
        near = false;
        $("start-camera").hidden = !current;
        pressed($("near"), false);
      },
      onError: (msg) => {
        if (rev === token) problem(msg);
      },
    });
    try {
      if (rev !== token) {
        view.destroy();
        return;
      }
      view.arrange({}, [{ points: record.reference_xy, color: 0x3070ff }]);
      await view.layer(mode);
      if (rev !== token) {
        view.destroy();
        return;
      }
      if (near) view.nearRoad();
      else if (scenic(mode)) view.frameLandscape();
      viewer = view;
      notice();
    } catch (error) {
      view.destroy();
      throw error;
    }
  }
  async function discard(ticket) {
    try {
      await fetch("/api/builds/" + ticket, { method: "DELETE", keepalive: true });
    } catch {} // The server also releases unregistered drafts on shutdown.
  }
  function validation() {
    const id = field("id").value;
    if (!field("id").validity.valid) return "标识以小写字母或数字开头，可用连字符和下划线。";
    if (known.has(id)) return "这个世界标识已存在，请换一个。";
    if (!field("title").value.trim()) return "请填写世界名称。";
    if (source === "design" && designs.scene && !field("seed").validity.valid)
      return "环境种子须为 0 至 999999 的整数。";
    if (!field("radius_m").validity.valid) return "拟合半径范围为 2 至 30 m。";
    if (!field("spawn_m").validity.valid) return "请填写有效的起点里程。";
    if (source === "design" && field("spawn_m").valueAsNumber >= sliders.length_m.valueAsNumber)
      return "起点里程须小于道路长度。";
    return "";
  }
  function spec() {
    const plan = {
      id: field("id").value,
      title: field("title").value.trim(),
      radius_m: field("radius_m").valueAsNumber,
      spawn_m: field("spawn_m").valueAsNumber,
      follow_route: field("follow_route").checked,
    };
    if (source === "design") {
      plan.design = Object.fromEntries(Object.entries(sliders).map(([key, el]) => [key, el.valueAsNumber]));
      if (designs.scene) plan.scenery = designs.options;
    } else plan.synthetic = field("kind").value === "synthetic";
    return plan;
  }
  async function preview(job) {
    if (!job.input) return json("/api/builds", job.spec);
    const digest = await crypto.subtle.digest("SHA-256", await job.input.arrayBuffer());
    if (job.rev !== token) return;
    job.spec.input_sha256 = Array.from(new Uint8Array(digest), (n) => n.toString(16).padStart(2, "0")).join("");
    const res = await fetch("/api/builds", {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Roadworld-Spec": encodeURIComponent(JSON.stringify(job.spec)),
      },
      body: job.input,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "点云预览失败。");
    return data;
  }
  async function render() {
    if (active) return;
    active = true;
    while (pending) {
      const job = pending;
      pending = null;
      let row;
      try {
        row = await preview(job);
        if (!row) continue;
        if (job.rev === token) {
          $("notice-label").textContent = row.world.scenery ? "正在核对环境模型与道路版本…" : "正在载入道路几何…";
          try {
            await display(row, job.rev);
          } catch (e) {
            if (job.rev === token) {
              drop();
              notice("无法显示三维预览");
              problem(e.message);
            }
          }
        }
        if (job.rev !== token) {
          await discard(row.ticket);
          continue;
        }
        current = row;
        info();
      } catch (e) {
        if (row) await discard(row.ticket);
        if (job.rev !== token) continue;
        current = null;
        drop();
        tools();
        status.textContent = "未完成";
        notice("请检查输入后重新构建");
        problem(e.message);
      }
    }
    active = false;
  }
  function change(auto = false, now = false) {
    if (registering || current?.storage) return;
    token++;
    clearTimeout(timer);
    pending = null;
    problem();
    clear();
    stage.classList.add("pending");
    const error = validation();
    if (error || (!auto && source === "file") || (source === "file" && !file)) {
      drop();
      status.textContent = "待构建";
      notice(error ? "请检查输入" : file ? "点云已选择，等待构建" : "选择文件后可在此预览三维道路");
      problem(error);
      return;
    }
    const job = { rev: token, spec: spec(), input: source === "file" ? file : null };
    status.textContent = "正在构建";
    notice(job.spec.scenery ? "正在生成" + designs.name + "与接触网格…" : "正在拟合路面与可见几何…");
    if (job.spec.design) RW.planView(job.spec);
    timer = setTimeout(
      () => {
        if (job.rev === token) {
          pending = job;
          void render();
        }
      },
      now ? 0 : 420,
    );
  }
  function select(which) {
    if (source === which || registering) return;
    source = which;
    drop();
    for (const key of modes) pressed($(key), key === source);
    $("shape").hidden = source !== "design";
    $("upload").hidden = !$("shape").hidden;
    selectDesign();
    change(false, true);
  }
  function attach(f) {
    if (!f || registering) return;
    file = f;
    const error = !/\.npz$/i.test(f.name) || !f.size || f.size > config.max_file_bytes;
    if (error) file = null;
    $("filename").textContent = file ? f.name : "选择或拖入 NPZ 文件";
    $("filesize").textContent = file ? fileSize(f.size) + " · 点击可更换文件" : "包含 points 与 route · 最大 32 MiB";
    change();
    if (error) problem("请选择 32 MiB 以内的非空 NPZ 文件。");
  }
  $("choose").onclick = () => $("cloud").click();
  $("cloud").onchange = (e) => {
    attach(e.target.files[0]);
    e.target.value = "";
  };
  for (const name of ["dragover", "dragleave", "drop"])
    $("choose").addEventListener(name, (e) => {
      e.preventDefault();
      $("choose").classList.toggle("over", name === "dragover");
      if (name === "drop") attach(e.dataTransfer.files[0]);
    });
  for (const key of modes) $(key).onclick = () => select(key);
  form.addEventListener("input", (e) => {
    if (e.target.id !== "cloud") change();
  });
  form.onsubmit = (e) => {
    e.preventDefault();
    change(true, true);
  };
  $("defaults").onclick = () => {
    for (const [name, slider] of Object.entries(sliders)) {
      slider.value = config.design[name];
      slider.oninput();
    }
    change(false, true);
  };
  for (const b of layers)
    b.onclick = async () => {
      const view = viewer;
      const id = ++layerRevision;
      const next = b.dataset.layer;
      if (!view || !current) return;
      try {
        if (scenic(next) && !scenic(mode)) notice("正在核对环境模型与道路版本…");
        await view.layer(next);
        if (view === viewer && id === layerRevision) {
          const changed = scenic(mode) !== scenic(next);
          mode = next;
          if (changed && !near) scenic(mode) ? view.frameLandscape() : view.home();
          if (changed && near) view.nearRoad();
          notice();
          problem();
          tools();
        }
      } catch (e) {
        if (view === viewer && id === layerRevision) {
          notice();
          problem(e.message);
        }
      }
    };
  $("crossing").onclick = () => {
    near = false;
    $("start-camera").hidden = false;
    viewer.frameLandscape();
    tools();
  };
  $("near").onclick = () => {
    near = !near;
    $("start-camera").hidden = near;
    near ? viewer.nearRoad() : viewer.home();
    tools();
  };
  $("home").onclick = () => {
    near = false;
    $("start-camera").hidden = false;
    viewer.home();
    tools();
  };
  $("plus").onclick = () => viewer.zoom(0.75);
  $("minus").onclick = () => viewer.zoom(1.33);
  $("guide").onclick = () => $("help").showModal();
  $("start-camera").onclick = () => {
    $("camera-full").src = $("thumb").src;
    $("camera-panel").showModal();
  };
  $("camera-panel").querySelector(".close").onclick = () => $("camera-panel").close();
  $("close-help").onclick = $("help").querySelector(".close").onclick = () => $("help").close();
  $("storage").hidden = config.mode !== "library";
  function lifetime() {
    $("lifetime").textContent = $("persist").checked
      ? "在已配置的本地世界库中新建独立目录。不会替换已有文件。"
      : "仅当前会话可用。服务停止后清除，请先下载道路包留存。";
  }
  $("persist").onchange = lifetime;
  lifetime();
  async function download(suffix) {
    if (!current) return;
    const job = current;
    try {
      const response = await fetch("/api/builds/" + job.ticket + "/" + suffix);
      if (!response.ok) throw new Error((await response.json()).error);
      save(
        await response.blob(),
        job.world.id + (suffix === "world.zip" ? "-world.zip" : suffix === "scenery.glb" ? "-scenery.glb" : ".npz"),
      );
    } catch (e) {
      problem(e.message);
    }
  }
  $("export-world").onclick = () => download("world.zip");
  $("sample").onclick = () => download("input.npz");
  $("landscape").onclick = () => download("scenery.glb");
  function joined(row) {
    current = row;
    const w = row.world;
    try {
      localStorage.setItem("roadworld.library.selected", w.id);
    } catch {}
    $("form-section").hidden = $("finish").hidden = true;
    $("result").hidden = false;
    $("created-title").textContent = RW.friendly(w);
    $("created-note").textContent =
      (row.storage === "library" ? "道路包已保存到本机。" : "此世界随仿真服务关闭而释放，请先下载道路包。") +
      " 物理与相机已通过启动检查。";
    for (const [id, href] of Object.entries({
      drive: "/drive.html",
      explore: "/preview/",
      edit: catalog.traffic ? "/traffic.html" : "/scenario-editor/",
    }))
      $(id).href = url(href, w);
    for (const [label, value] of [
      ["标识", w.id],
      ["静态点", count(row.inputs.points)],
      ["参考点", count(row.inputs.coordinates)],
      ["来源", row.spec.design ? "参数生成" : w.synthetic ? "导入 · 程序生成" : "外部导入"],
      ...(w.scenery
        ? [
            ["合成环境", w.scenery.name + " · 种子 " + w.scenery.seed],
            ["环境三角面", count(w.scenery.triangles)],
          ]
        : []),
      ["输入 SHA-256", row.inputs.sha256],
      ["版本 SHA-256", w.version],
    ])
      $("facts").append(text("dt", label), text("dd", value));
    $("download").onclick = () =>
      save(
        new Blob(
          [
            JSON.stringify(
              {
                schema: "roadworld.build.v1",
                spec: row.spec,
                inputs: row.inputs,
                scenery: w.scenery ?? undefined,
                version: w.version,
                evidence: w.evidence,
              },
              null,
              2,
            ),
          ],
          { type: "application/json" },
        ),
        w.id + "-build.json",
      );
    document.querySelector("aside").scrollTop = 0;
    if (matchMedia("(max-width: 800px)").matches) $("result").scrollIntoView({ block: "start" });
  }
  $("join").onclick = async () => {
    if (!current || registering) return;
    registering = true;
    problem();
    tools();
    const row = current;
    status.textContent = "正在检查物理与相机";
    const lockable = [...form.elements, $("design"), $("file"), $("persist")];
    const restore = lockable.map((e) => e.disabled);
    lockable.forEach((el) => (el.disabled = true));
    try {
      const result = await json("/api/builds/" + row.ticket + "/register", {
        version: row.world.version,
        persist: $("persist").checked,
      });
      if (result.world.version !== row.world.version) throw new Error("返回的世界版本与预览不一致。");
      joined(result);
    } catch (e) {
      problem(e.message);
      status.textContent = "加入未完成";
    } finally {
      registering = false;
      lockable.forEach((el, i) => (el.disabled = restore[i]));
      tools();
    }
  };
  window.addEventListener("pagehide", (e) => {
    if (e.persisted) return;
    token++;
    pending = null;
    clearTimeout(timer);
    if (!registering && current && !current.storage) void discard(current.ticket);
    drop();
  });
  select(RW.params.get("source") === "file" ? "file" : "design");
})().catch((e) => {
  const panel = RW.byId("notice");
  panel.hidden = false;
  panel.textContent = e.message;
  RW.byId("status").textContent = "暂不可用";
});
