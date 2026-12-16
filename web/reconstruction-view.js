const { byId: $, text, icon } = RW;
export const labels = {
  reference: "采集参考",
  points: "点云",
  texture: "多视角纹理",
  gaussian: "纯高斯",
  layered: "分层结果",
  shifted: "高斯 · 左移 1 m",
  support: "颜色来源",
};

export function viewer(error) {
  let model = null,
    job = null,
    mode = null,
    step = 0,
    group = "all",
    indices = [],
    items = [],
    generation = 0;
  const buttons = [...document.querySelectorAll("button[data-mode]")];
  const filters = [...document.querySelectorAll("button[data-filter]")];
  const src = (i, key) =>
    "/api/reconstruction/" + job.job + (mode === "compare" ? "/sample/" + i + "/" + key : "/source/" + i);
  function reset() {
    resize(1);
    $("wipe").value = 45;
    split();
    model?.reset();
  }
  function split() {
    $("screen").style.setProperty("--pos", $("wipe").value + "%");
  }
  function resize(n) {
    const el = $("frame");
    el.style.transform = "scale(" + n + ")";
    el.dataset.zoom = n;
  }
  function zoom(e) {
    if (mode === "space") return;
    e.preventDefault();
    const rect = $("picture").getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width,
      y = (e.clientY - rect.top) / rect.height;
    const n = Math.max(1, Math.min(6, ($("frame").dataset.zoom || 1) * Math.exp(-e.deltaY * 0.0015)));
    $("frame").style.transformOrigin = x * 100 + "% " + y * 100 + "%";
    resize(n);
    // Inverse-transform the wipe so it remains exactly at the pointer.
    $("frame").dataset.origin = x;
    split();
  }
  function updateSplit() {
    const n = Number($("frame").dataset.zoom || 1),
      x = Number($("frame").dataset.origin || 0.5);
    const left = (x + ($("wipe").value / 100 - x) / n) * 100;
    $("before").style.clipPath = "inset(0 " + (100 - left) + "% 0 0)";
  }
  function display() {
    const row = items[step];
    if (!row) return;
    if (mode === "space") {
      model?.highlight(step);
      $("legend-main").innerHTML =
        '<i></i>训练　<i style="background:#ffb454"></i>留出　<i style="background:#c5ff50"></i>当前';
      $("legend-note").textContent = "拖动旋转 · 点选相机 · 滚轮缩放";
    } else if (mode === "photos") {
      $("after").src = src(step);
      $("legend-main").textContent = (row.split === "check" ? "留出" : "训练") + " · " + row.size.join(" × ");
      $("legend-note").textContent = "深色区域已排除";
    } else {
      $("before").src = src(step, $("left").value);
      $("after").src = src(step, $("right").value);
      updateSplit();
    }
    const position = indices.indexOf(step);
    $("prev").disabled = position <= 0;
    $("next").disabled = position === indices.length - 1;
    $("number").textContent = position + 1 + " / " + indices.length;
    $("shot").textContent = row.camera + "　" + row.frame;
    $("shot").title = $("shot").textContent;
    for (const thumb of $("film").children) thumb.setAttribute("aria-pressed", String(+thumb.dataset.index === step));
    $("film").querySelector('[aria-pressed="true"]')?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
  function select(i) {
    step = i;
    if (!indices.includes(i)) {
      filter("all");
      return;
    }
    display();
  }
  function filter(f) {
    group = f;
    indices = items.map((_, i) => i).filter((i) => group === "all" || items[i].split === group);
    if (!indices.includes(step)) step = indices[0] || 0;
    for (const btn of filters) {
      btn.setAttribute("aria-pressed", String(btn.dataset.filter === group));
      btn.hidden =
        mode === "compare"
          ? btn.dataset.filter !== "all"
          : !items.some((v) => btn.dataset.filter === "all" || v.split === btn.dataset.filter);
    }
    filters[0].textContent = mode === "compare" ? (job.result.checks ? "留出视角" : "训练视图") : "全部";
    $("film").replaceChildren();
    for (const i of indices) {
      const row = items[i];
      const btn = document.createElement("button");
      const im = new Image();
      im.loading = "lazy";
      im.alt = "";
      im.decoding = "async";
      im.src = src(i, job.result?.renderer === "layered" ? "layered" : "texture");
      btn.dataset.index = i;
      btn.title = row.frame;
      btn.setAttribute("aria-label", "视图 " + (i + 1) + " · " + row.frame);
      btn.append(im);
      if (row.split === "check") btn.append(text("span", "留出", "tag test"));
      btn.onclick = () => select(i);
      $("film").append(btn);
    }
    display();
  }
  function compare() {
    for (const id of ["left", "right"]) {
      const node = $(id);
      node.replaceChildren();
      for (const key of Object.keys(items[0].images)) node.add(new Option(labels[key], key));
    }
    $("left").value = items[0].images.layered ? "texture" : "reference";
    $("right").value = items[0].images.layered ? "layered" : "texture";
    showPrediction();
  }
  function showPrediction() {
    const visible = [$("left").value, $("right").value].includes("support");
    $("support-note").hidden = !visible;
  }
  function switchMode(next) {
    generation++;
    mode = next;
    for (const btn of buttons) {
      btn.hidden = btn.dataset.mode === "compare" ? !job?.result : !job?.inspection;
      btn.setAttribute("aria-pressed", String(next === btn.dataset.mode));
    }
    $("welcome").hidden = next !== "home";
    $("screen").classList.toggle("home", next === "home");
    $("modes").hidden = $("reel").hidden = next === "home";
    $("frustum").hidden = next !== "space";
    $("picture").hidden = next === "space" || next === "home";
    $("legends").hidden = next === "compare" || next === "home";
    $("wipe").hidden = $("divider").hidden = $("pair").hidden = $("before").hidden = next !== "compare";
    $("support-note").hidden = true;
    $("recenter").hidden = next !== "space";
    if (next === "home") return;
    items =
      next === "compare"
        ? job.result.checks
          ? job.result.comparison.views
          : [job.result.preview]
        : job.inspection.views;
    if (next === "compare") compare();
    reset();
    filter(next === "compare" ? "all" : group);
    if (next === "space" && !model) space(generation);
  }
  async function space(id) {
    try {
      const [module, raw] = await Promise.all([
        import("/preview/survey.bundle.js"),
        fetch("/api/reconstruction/" + job.job + "/survey.f32").then((r) => {
          if (!r.ok) throw new Error();
          return r.arrayBuffer();
        }),
      ]);
      if (id !== generation || mode !== "space") return;
      model = module.survey($("frustum"), raw, job.inspection, select);
      model.highlight(step);
    } catch (e) {
      if (id !== generation) return;
      error("三维相机分布暂时无法显示。可继续核对照片和标定。");
      switchMode("photos");
    }
  }
  function expand(flag) {
    document.body.classList.toggle("full", flag);
    $("expand").innerHTML = icon(flag ? "exit" : "expand");
    $("expand").title = flag ? "还原画面" : "展开画面";
    $("expand").setAttribute("aria-label", $("expand").title);
  }
  $("expand").onclick = () => expand(!document.body.classList.contains("full"));
  $("recenter").onclick = () => model?.reset(true);
  $("reset").onclick = () => {
    reset();
    updateSplit();
  };
  $("wipe").oninput = () => {
    split();
    updateSplit();
  };
  $("picture").addEventListener(
    "wheel",
    (e) => {
      zoom(e);
      updateSplit();
    },
    { passive: false },
  );
  $("picture").ondblclick = () => {
    reset();
    updateSplit();
  };
  for (const id of ["left", "right"])
    $(id).onchange = () => {
      display();
      showPrediction();
    };
  for (const b of buttons)
    b.onclick = () => {
      step = 0;
      group = "all";
      switchMode(b.dataset.mode);
    };
  for (const b of filters) b.onclick = () => filter(b.dataset.filter);
  $("prev").onclick = () => {
    if (indices.indexOf(step) > 0) select(indices[indices.indexOf(step) - 1]);
  };
  $("next").onclick = () => {
    if (indices.indexOf(step) < indices.length - 1) select(indices[indices.indexOf(step) + 1]);
  };
  window.addEventListener("keydown", (e) => {
    if (document.querySelector("dialog[open]")) return;
    if (e.key === "Escape" && document.body.classList.contains("full")) expand(false);
    if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) || !mode || mode === "home") return;
    if (e.key === "ArrowLeft") $("prev").click();
    if (e.key === "ArrowRight") $("next").click();
  });
  return {
    show(next) {
      if (next?.job === job?.job && next?.result?.version === job?.result?.version && mode !== null) {
        job = next;
        return;
      }
      model?.dispose();
      model = null;
      job = next;
      step = 0;
      group = "all";
      expand(false);
      switchMode(job?.result ? "compare" : job?.inspection ? "space" : "home");
    },
  };
}
