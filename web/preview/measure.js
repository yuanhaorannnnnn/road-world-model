// One or two rays of one immutable optical observation. A point reconstructed
// from depth is distinct from a ground lookup at the same horizontal position.
RW.pixelRuler = function (world, viewer, dialog, canvas, descriptions) {
  const { byId: $, text, optics } = RW;
  const pane = $("pixel-inspection"),
    button = $("ray-anchor"),
    locate = $("locate-ray");
  const caption = $("measurement"),
    thumb = $("ray-image");
  const diff = (p, q) => p.map((x, i) => x - q[i]);
  const dist = (p, q) => Math.hypot(...diff(p, q));
  const same = (a, b) => {
    if (a === b) return true;
    if (typeof a === "number" && typeof b === "number" && Number.isFinite(a) && Number.isFinite(b))
      return Math.abs(a - b) <= 1e-8;
    if (!a || !b || typeof a !== "object" || typeof b !== "object" || Array.isArray(a) !== Array.isArray(b))
      return false;
    return (
      Object.keys(a).length === Object.keys(b).length &&
      Object.keys(a).every((k) => Object.hasOwn(b, k) && same(a[k], b[k]))
    );
  };
  const metres = (v) => RW.digits(v) + " m";
  let current, first, last, visible, report;
  const sample = (u, v) => {
    const { info, support, depth, sensitivity } = current;
    const i = v * info.width + u,
      z = depth[i],
      source = support[i];
    const xyz = optics.rayPoint(info, u + 0.5, v + 0.5, z);
    if (!xyz) return null;
    return {
      pixel: [u, v],
      source,
      optical_z_m: z,
      xyz_m: xyz,
      range_m: dist(optics.position(info.world_from_camera), xyz),
      ground_z_m: viewer.getGround(xyz[0], xyz[1]),
      sensitivity: sensitivity?.[i] ?? null,
      donors: optics.donorNames(current, i),
    };
  };
  function record() {
    const { world, version, renderer, K, width, height, world_from_camera, sha256 } = current.info;
    const points = first ? [first, last] : [last];
    const delta = first ? diff(last.xyz_m, first.xyz_m) : null;
    return {
      schema: "roadworld.measurement.v1",
      world,
      version,
      renderer,
      K,
      width,
      height,
      world_from_camera,
      pixel_centres: "u+0.5, v+0.5",
      sha256,
      points,
      delta_m: delta,
      distance_m: delta ? Math.hypot(...delta) : null,
    };
  }
  const hide = () => {
    if (!pane.hidden) viewer.locateRay(null);
    pane.hidden = true;
    visible = false;
  };
  const clear = () => {
    hide();
    first = last = current = report = null;
    caption.textContent = "";
    button.disabled = locate.disabled = true;
    button.lastChild.textContent = "设为起点";
  };
  function update() {
    button.disabled = !(first || last);
    locate.disabled = !last;
    button.lastChild.textContent = first ? "清除起点" : "设为起点";
    caption.textContent =
      first && last
        ? "两点直距 " + metres(dist(first.xyz_m, last.xyz_m)) + " · 高差 " + metres(last.xyz_m[2] - first.xyz_m[2])
        : last
          ? "点选两个有深度的像素，可估算三维直线距离。"
          : "此像素没有可定位的深度。";
  }
  function underline(ctx, scale) {
    if (!first) return;
    const [a, b] = first.pixel;
    ctx.save();
    if (last) {
      ctx.beginPath();
      ctx.moveTo(a + 0.5, b + 0.5);
      ctx.lineTo(last.pixel[0] + 0.5, last.pixel[1] + 0.5);
      ctx.strokeStyle = "#1a2548";
      ctx.lineWidth = 4 * scale;
      ctx.stroke();
      ctx.strokeStyle = "#ffde87";
      ctx.lineWidth = 2 * scale;
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(a + 0.5, b + 0.5, 5 * scale, 0, Math.PI * 2);
    ctx.fillStyle = "#ffd379";
    ctx.fill();
    ctx.strokeStyle = "#132438";
    ctx.lineWidth = 2 * scale;
    ctx.stroke();
    ctx.restore();
  }
  const anchor = () => {
    first = first ? null : last;
    canvas.dispatchEvent(new Event("redraw"));
  };
  button.onclick = () => {
    canvas.focus({ preventScroll: true });
    anchor();
  };
  const focus = () => {
    const { points } = report;
    const z = Math.min(1.4, ...points.map((p) => p.optical_z_m * 0.5));
    viewer.locateRay({
      origin: optics.position(report.world_from_camera),
      corners: optics.frustum(report, z),
      label: report.distance_m == null ? "镜头到点 " + metres(points[0].range_m) : "直距 " + metres(report.distance_m),
      points: points.map((p) => p.xyz_m),
      ground: points.map((p) => p.ground_z_m),
    });
  };
  locate.onclick = () => {
    if (!last || !current) return;
    report = record();
    visible = true;
    dialog.close();
    const rows = $("located-values");
    rows.replaceChildren();
    const add = (k, v) => rows.append(text("dt", k), text("dd", v));
    thumb.width = canvas.width;
    thumb.height = canvas.height;
    thumb.getContext("2d").drawImage(canvas, 0, 0);
    const pp = report.points;
    for (const [i, m] of pp.entries()) {
      add((pp.length === 1 ? "像素" : i ? "终点" : "起点") + " · " + m.pixel.join(", "), descriptions[m.source]);
      add("XYZ（m）", m.xyz_m.map((x) => RW.digits(x, 2)).join(", "));
    }
    if (first) {
      add("两点直距", metres(report.distance_m));
      add("终点相对高度", metres(report.delta_m[2]));
    } else {
      add("光轴深度", metres(last.optical_z_m));
      add("镜头到点", metres(last.range_m));
    }
    add("相对路面高差", last.ground_z_m == null ? "无网格覆盖" : metres(last.xyz_m[2] - last.ground_z_m));
    $("located-note").textContent =
      (pp.some((p) => p.source === 6 || p.source === 7) ? "含扩展点云估计。" : "") +
      "蓝线沿像素射线显示，青线指向同处路面。标记可穿透遮挡，距离由渲染深度推算。";
    if (!$("lanes").hidden) $("surface-tab").click();
    pane.hidden = false;
    pane.parentElement.scrollTop = 0;
    $("locate-heading").focus({ preventScroll: true });
    document.getElementById("stage").scrollIntoView({ block: "nearest" });
    focus();
  };
  function download(data) {
    if (data)
      RW.save(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }), world.id + "-measurement.json");
  }
  $("save-ray").onclick = () => download(report);
  $("refocus-ray").onclick = focus;
  $("clear-rays").onclick = () => {
    clear();
    dialog.dispatchEvent(new Event("discard"));
  };
  $("reopen-image").onclick = () => {
    hide();
    dialog.showModal();
    dialog.scrollTop = 0;
    canvas.focus({ preventScroll: true });
  };
  return {
    clear,
    anchor,
    saveCurrent: () => {
      if (last) download(record());
    },
    selection: () => ({ first, last }),
    active: () => visible,
    mark(frame, u, v, ctx, scale) {
      current = frame;
      last = sample(u, v);
      underline(ctx, scale);
      update();
      return last;
    },
    restore(frame, receipt) {
      current = frame;
      const points = receipt.points.map((p) => sample(...p.pixel));
      if (points.includes(null)) throw new Error("原测量点没有可复算的深度。");
      last = points.pop();
      first = points[0] || null;
      if (!same(record(), receipt)) throw new Error("原测量与本次复算不符，请检查渲染资产、图像和测量值。");
    },
  };
};
