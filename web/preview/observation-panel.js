// The ruler and the original photo remain the source of pixel coordinates.
// The 3D window changes only the observer, never the simulation or the data.
RW.observationPanel = function (
  world,
  { frame, ruler, select, palette, descriptions, key, focus, bookmark, decode, unzip },
) {
  const { byId: $, text } = RW;
  const dialog = $("observation");
  const message = $("obs-message"),
    range = $("obs-range"),
    legend = $("obs-legend");
  const anchor = $("obs-anchor"),
    save = $("obs-save");
  const glb = $("obs-glb"),
    normal = $("obs-normal"),
    hint = $("obs-help").textContent;
  const title = (id, s) => {
    $(id).textContent = s;
  };
  const format = (n) => n.toLocaleString("zh-CN");
  const overlap = RW.overlapPanel(world, {
    frame,
    bookmark,
    decode,
    selection: ruler.selection,
    viewer: () => viewer,
    probe: (u, v) => {
      look("camera");
      range.value = 1000;
      changeRange();
      pick([u, v]);
    },
  });
  const returns = RW.returnPanel(world, {
    frame,
    unzip,
    selection: ruler.selection,
    viewer: () => viewer,
    probe: (u, v) => {
      pick([u, v]);
      viewer?.draw();
    },
  });
  let viewer,
    generation = 0,
    surface = null,
    cutoff = Infinity,
    timer;
  function preview(first, last) {
    const thumb = $("obs-thumb").querySelector("canvas"),
      { bitmap } = frame();
    thumb.width = 400;
    thumb.height = Math.round((400 * bitmap.height) / bitmap.width);
    const ctx = thumb.getContext("2d");
    ctx.drawImage(bitmap, 0, 0, thumb.width, thumb.height);
    for (const [i, item] of [first, last].entries()) {
      if (!item) continue;
      const x = ((item.pixel[0] + 0.5) * thumb.width) / bitmap.width,
        y = ((item.pixel[1] + 0.5) * thumb.height) / bitmap.height;
      ctx.beginPath();
      ctx.arc(x, y, i ? 8 : 10, 0, 2 * Math.PI);
      ctx.lineWidth = 7;
      ctx.strokeStyle = "#0b1630";
      ctx.stroke();
      ctx.lineWidth = 4;
      ctx.strokeStyle = i ? "white" : "#ffcd73";
      ctx.stroke();
    }
  }
  function explain() {
    const { first, last } = ruler.selection();
    const clipped = [first, last].some((p) => p && p.optical_z_m > cutoff);
    const missing = [first, last].some((p) => p && p.ground_z_m == null);
    title(
      "obs-limits",
      (clipped ? "有测量点已超出显示范围。" : "") + (missing ? "有测量点的水平位置缺少接触网格。" : ""),
    );
  }
  function status() {
    const { first, last } = ruler.selection();
    const blank = "—";
    title("obs-pixel", last ? last.pixel.join(", ") : blank);
    title("obs-z", last ? last.optical_z_m.toFixed(3) + " m" : blank);
    title("obs-kind", last ? descriptions[last.source] : blank);
    title(
      "obs-ground",
      !last ? blank : last.ground_z_m == null ? "无网格" : "高程 " + last.ground_z_m.toFixed(2) + " m",
    );
    title(
      "obs-distance",
      first && last ? Math.hypot(...last.xyz_m.map((x, i) => x - first.xyz_m[i])).toFixed(3) + " m" : blank,
    );
    anchor.disabled = !viewer || !(first || last);
    anchor.lastChild.textContent = first ? "清除起点" : "设为起点";
    $("obs-back").disabled = !last;
    $("obs-receipt").disabled = !last;
    preview(first, last);
    explain();
    overlap.selection();
    returns.selection();
  }
  function notice(copy) {
    clearTimeout(timer);
    message.textContent = copy;
    timer = setTimeout(() => {
      message.textContent = "";
    }, 2200);
  }
  function clearSuggestion() {
    if (message.querySelector("button")) message.replaceChildren();
  }
  function pick(pixel, nearby) {
    if (nearby) {
      clearTimeout(timer);
      const [u, v] = nearby.pixel;
      const current = frame();
      const depth = current.depth[v * current.info.width + u];
      const details = text("span", "这里没有可选深度点");
      details.append(text("small", "邻点相距 " + nearby.offset.toFixed(1) + " px，深度 " + depth.toFixed(2) + " m"));
      const button = text("button", "选邻点");
      button.title = "按屏幕距离查找。邻点来自原像素 " + nearby.pixel.join(", ") + "，可能位于另一表面。";
      button.onclick = () => {
        if (!viewer || !message.contains(button)) return;
        pick(nearby.pixel);
        viewer.draw();
        notice("已选原像素 " + nearby.pixel.join(", ") + "。邻点可能位于另一表面。");
      };
      message.replaceChildren(details, button);
      return;
    }
    if (!pixel) {
      notice("这里没有可选深度点。保留上次选择。");
      return;
    }
    message.textContent = "";
    select(...pixel);
    status();
  }
  function changeRange() {
    if (!viewer) return;
    clearSuggestion();
    const fraction = Number(range.value) / 1000;
    const z =
      fraction === 1 ? viewer.farthest : Math.fround(viewer.nearest * (viewer.farthest / viewer.nearest) ** fraction);
    cutoff = z;
    const visible = viewer.truncate(z);
    const note = fraction === 1 ? "全部" : z.toFixed(1) + " m";
    title(
      "obs-count",
      surface ? "全图 " + format(surface.triangles) + " 面" : format(visible) + " / " + format(viewer.count) + " 点",
    );
    title("obs-far", note);
    range.setAttribute("aria-valuetext", note);
    explain();
  }
  function release() {
    ++generation;
    clearSuggestion();
    clearTimeout(timer);
    overlap.clear();
    returns.clear();
    viewer?.destroy();
    viewer = null;
  }
  function groupbuttons(field, change) {
    const buttons = dialog.querySelectorAll("[data-" + field + "]");
    function choose(value) {
      clearSuggestion();
      for (const e of buttons) e.setAttribute("aria-pressed", String(e.dataset[field] === value));
      change(value);
    }
    for (const e of buttons)
      e.onclick = () => {
        if (viewer) choose(e.dataset[field]);
      };
    return choose;
  }
  const look = groupbuttons("look", (mode) => viewer?.preset(mode));
  const ink = groupbuttons("ink", (mode) => {
    const support = mode === "support";
    const build = mode === "surface";
    const original = mode === "returns";
    surface = null;
    if (!glb.hidden && glb.disabled) message.textContent = "";
    glb.hidden = !build;
    glb.disabled = true;
    save.hidden = build || original;
    $("obs-work").classList.toggle("two-views", original || mode === "overlap");
    dialog.classList.toggle("return-mode", original);
    if (original) range.value = 1000;
    $("obs-skin").hidden = true;
    $("obs-z").previousElementSibling.textContent = original ? "取景深度" : "光轴深度";
    title("obs-help", original ? "白圈是当前绘制的位置。虚线连接同一像素的两种深度。切回点云可测量原取景。" : hint);
    viewer?.color(support);
    legend.hidden = !support;
    overlap.show(mode === "overlap");
    returns.show(original);
    if (build) {
      clearTimeout(timer);
      message.textContent = "正在连接同层的相邻深度点…";
    }
    viewer?.shell.show(build, (model, error) => {
      message.textContent = "";
      if (!model) {
        ink("rgb");
        notice(error);
        return;
      }
      surface = model;
      glb.disabled = false;
      $("obs-skin").hidden = false;
      normal.setAttribute("aria-pressed", "false");
      viewer.shell.normals(false);
      const n = viewer.count - surface.vertices;
      title(
        "obs-help",
        "只连接相邻深度点，保留断层和空洞。" +
          (n ? format(n) + " 个点未成面。" : "") +
          "点选仍测原像素。GLB 含整张取景图，裁剪仅影响显示。",
      );
      changeRange();
    });
    if (viewer && !build) changeRange();
  });
  normal.onclick = () => {
    const on = normal.getAttribute("aria-pressed") !== "true";
    normal.setAttribute("aria-pressed", String(on));
    viewer?.shell.normals(on);
  };
  glb.onclick = () => {
    if (!viewer || !surface) return;
    try {
      RW.save(viewer.shell.export(), world.id + "-surface.glb");
      notice("GLB 含完整取景图与 " + format(surface.triangles) + " 个三角面。原取景 ZIP 可用于复核。");
    } catch (e) {
      notice(e.message);
    }
  };
  function failure(e) {
    clearTimeout(timer);
    message.textContent = e.message || String(e);
    save.disabled = true;
    glb.disabled = true;
    range.disabled = true;
  }
  $("open-observation").onclick = async () => {
    const current = frame();
    if (!current || dialog.open) return;
    release();
    const id = generation;
    $("obs-a").hidden = $("obs-b").hidden = true;
    $("obs-line").style.display = "none";
    $("obs-moving").hidden = true;
    save.disabled = range.disabled = true;
    cutoff = Infinity;
    range.value = 1000;
    message.textContent = "正在按原相机标定还原三维位置…";
    title("obs-count", "");
    title("obs-far", "");
    title("obs-world", RW.friendly(world));
    look("angle");
    ink("rgb");
    status();
    dialog.showModal();
    await new Promise(requestAnimationFrame);
    try {
      const { mountObservation } = await import("/preview/observation.bundle.js");
      if (id !== generation || !dialog.open || current !== frame()) return;
      viewer = mountObservation(current, {
        palette,
        pick,
        orbit: () => {
          clearSuggestion();
          dialog.querySelectorAll("[data-look]").forEach((e) => e.setAttribute("aria-pressed", "false"));
        },
        selection: ruler.selection,
        peer: returns.peer,
        key: (e) => {
          clearSuggestion();
          key(e);
          status();
        },
        lost: () => failure(new Error("图形设备不可用。关闭后可重新打开。")),
      });
      status();
      legend.replaceChildren();
      current.info.counts.forEach((n, i) => {
        if (n && ![0, 3, 8].includes(i)) {
          const row = text("span", descriptions[i]),
            dot = text("i");
          dot.style.background = "rgb(" + palette[i].join(",") + ")";
          row.prepend(dot);
          legend.append(row);
        }
      });
      message.textContent = "";
      save.disabled = range.disabled = false;
      changeRange();
    } catch (e) {
      failure(e);
    }
  };
  anchor.onclick = () => {
    clearSuggestion();
    ruler.anchor();
    status();
    viewer?.draw();
  };
  range.oninput = changeRange;
  save.onclick = () => {
    if (!viewer) return;
    try {
      RW.save(viewer.ply(), world.id + "-observation.ply");
      notice("已导出全部 " + format(viewer.count) + " 点，包含原始像素与来源编号。");
    } catch (error) {
      failure(error);
    }
  };
  $("obs-source").onclick = () => {
    const current = frame();
    if (current) RW.save(current.blob, world.id + "-view.zip");
  };
  $("obs-close").onclick = () => dialog.close();
  $("obs-receipt").onclick = ruler.saveCurrent;
  $("obs-thumb").onclick = $("obs-back").onclick = () => {
    dialog.close();
    focus();
  };
  dialog.onclose = () => {
    if (!dialog.open) release();
  };
  return {
    clear() {
      if (dialog.open) dialog.close();
      release();
    },
  };
};
