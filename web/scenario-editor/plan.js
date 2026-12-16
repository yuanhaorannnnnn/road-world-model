// The plan view is rotated into the spawn frame. All API and draft poses
// remain in the original metric world, even for a road pointing along +Y.
RW.planView = function (canvas, w, tiles, move) {
  const ctx = canvas.getContext("2d");
  // Directional symbols only. Screen minimization changes the outline at long
  // ranges. Neither the outline nor the label is used for contact queries.
  function vehicleGlyph(ctx, w, h, role, focused) {
    const ego = role === "ego";
    const light = ego ? "#a7d3ff" : "#ffda97";
    const paint = ego ? "#4591ee" : "#fb9837";
    const shade = ego ? "#2868ac" : "#bd5e1d";
    const glass = "#183246";
    ctx.save();
    if (focused) {
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.roundRect(-w / 2 - 4, -h / 2 - 4, w + 8, h + 8, h * 0.34);
      ctx.stroke();
    }
    ctx.scale(w, h);
    const contour = (a, b, c, d, r, fill) => {
      ctx.beginPath();
      ctx.roundRect(a, b, c, d, r);
      ctx.fillStyle = fill;
      ctx.fill();
    };
    const polygon = (points, fill) => {
      ctx.beginPath();
      for (const p of points) ctx.lineTo(...p);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
    };
    const gradient = ctx.createLinearGradient(0, -0.5, 0, 0.5);
    gradient.addColorStop(0, light);
    gradient.addColorStop(0.18, paint);
    gradient.addColorStop(0.82, paint);
    gradient.addColorStop(1, shade);
    contour(-0.506, -0.464, 1.015, 1, 0.14, "#071928a8");
    contour(-0.5, -0.5, 1, 1, 0.154, gradient);
    if (w > 38) {
      contour(-0.481, -0.472, 0.96, 0.921, 0.124, gradient);
      for (const s of [1, -1]) {
        ctx.save();
        ctx.scale(1, s);
        contour(-0.507, 0.205, 0.029, 0.202, 0.013, "#ff6268");
        contour(0.459, 0.192, 0.033, 0.197, 0.012, "#f7fff7");
        contour(0.185, 0.435, 0.066, 0.131, 0.025, light);
        polygon(
          [
            [-0.363, 0.301],
            [-0.263, 0.431],
            [0.225, 0.431],
            [0.099, 0.29],
          ],
          glass,
        );
        polygon(
          [
            [-0.09, 0.34],
            [-0.084, 0.432],
            [-0.06, 0.432],
            [-0.067, 0.32],
          ],
          paint,
        );
        polygon(
          [
            [0.287, 0.274],
            [0.446, 0.218],
            [0.3, 0.326],
          ],
          light,
        );
        ctx.restore();
      }
      polygon(
        [
          [0.102, -0.302],
          [0.25, -0.392],
          [0.282, -0.325],
          [0.298, 0],
          [0.282, 0.325],
          [0.25, 0.392],
          [0.102, 0.302],
        ],
        glass,
      );
      polygon(
        [
          [-0.261, -0.277],
          [-0.391, -0.349],
          [-0.417, 0],
          [-0.391, 0.349],
          [-0.261, 0.277],
        ],
        glass,
      );
      contour(-0.297, -0.326, 0.416, 0.652, 0.07, gradient);
      contour(-0.308, -0.299, 0.408, 0.042, 0.02, light);
    }
    polygon(
      [
        [0.287, -0.15],
        [0.404, 0],
        [0.287, 0.15],
      ],
      "#0e2b42",
    );
    ctx.restore();
    if (w > 48) {
      ctx.beginPath();
      ctx.arc(0, 0, 3.65, 0, Math.PI * 2);
      ctx.fillStyle = "#102536";
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = "#fcfeff";
      ctx.stroke();
    }
  }
  const { x_m: x0, y_m: y0, yaw_rad: yaw } = w.spawn;
  const c = Math.cos(yaw),
    s = Math.sin(yaw);
  const local = (x, y) => [(x - x0) * c + (y - y0) * s, (y - y0) * c - (x - x0) * s];
  const world = (x, y) => [x0 + c * x - s * y, y0 + s * x + c * y];
  const support = new Path2D();
  let low = [Infinity, Infinity],
    high = [-Infinity, -Infinity];
  for (const [x, y, u, v] of tiles) {
    support.rect(x, y, u - x + 0.002, v - y + 0.002);
    for (const [a, b] of [
      [x, y],
      [u, v],
      [x, v],
      [u, y],
    ]) {
      const p = local(a, b);
      for (let i = 0; i < 2; i++) {
        low[i] = Math.min(low[i], p[i]);
        high[i] = Math.max(high[i], p[i]);
      }
    }
  }
  let drag,
    pan,
    anchor,
    manual,
    selected = "npc",
    frame,
    fit = true,
    last;
  function draw(poses, guide, cutin, partial, ruler) {
    last = [poses, guide, cutin, partial, ruler];
    const width = canvas.clientWidth,
      height = canvas.clientHeight;
    if (width <= 34 || height <= 113) return;
    const ratio = Math.min(devicePixelRatio, 2);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const ego = local(poses.ego.x_m, poses.ego.y_m),
      npc = local(poses.npc.x_m, poses.npc.y_m);
    const missing = partial && local(...partial.event.unsupported_xy_m);
    const complete = [...ego, ...npc, poses.ego.yaw_rad, poses.npc.yaw_rad].every(Number.isFinite);
    if (!drag || !frame) {
      const points = !complete ? [[0, 0]] : missing ? [ego, npc, missing] : [ego, npc];
      if (fit && !missing && ruler) for (const p of ruler.axis) points.push(local(...p));
      const [x, y] = [0, 1].map((i) => points.map((p) => p[i]));
      const center = manual
        ? manual.center
        : fit
          ? [(Math.min(...x) + Math.max(...x)) / 2, (Math.min(...y) + Math.max(...y)) / 2]
          : [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2];
      const span = fit
        ? [Math.max(29, Math.max(...x) - Math.min(...x) + 13), Math.max(13, Math.max(...y) - Math.min(...y) + 8)]
        : [high[0] - low[0], high[1] - low[1]];
      const scale =
        manual?.scale ?? Math.min((width - 34) / Math.max(span[0], 1), (height - 113) / Math.max(span[1], 1));
      const minScale = Math.min(
        scale,
        (width - 34) / Math.max(high[0] - low[0], 1),
        (height - 113) / Math.max(high[1] - low[1], 1),
      );
      const maxScale = Math.max(100, width / 12);
      const px = (x) => width / 2 + (x - center[0]) * scale,
        py = (y) => height / 2 - (y - center[1]) * scale;
      frame = {
        px,
        py,
        center,
        scale,
        minScale,
        maxScale,
        markers: {},
        inverse: (x, y) => world((x - px(0)) / scale, (py(0) - y) / scale),
      };
    }
    const { px, py, scale, markers } = frame;
    const font = getComputedStyle(canvas).fontFamily;
    const screen = (p) => {
      const [x, y] = local(...p);
      return [px(x), py(y)];
    };
    const ink = "#aceadc";
    function path(points, colour, weight = 1, dash = []) {
      ctx.strokeStyle = colour;
      ctx.setLineDash(dash);
      ctx.lineWidth = weight;
      ctx.beginPath();
      for (const p of points) ctx.lineTo(...p);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    function rectangle(x, y, w, h, r, colour) {
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, r);
      ctx.fillStyle = colour;
      ctx.fill();
    }
    ctx.fillStyle = "#111e2d";
    ctx.fillRect(0, 0, width, height);
    for (let i = -height; i < width + 1; i += 11)
      path(
        [
          [i, height],
          [i + height, 0],
        ],
        "#8196ae25",
      );
    ctx.save();
    ctx.translate(px(0), py(0));
    ctx.scale(scale, -scale);
    ctx.rotate(-yaw);
    ctx.translate(-x0, -y0);
    ctx.fillStyle = "#26394c";
    ctx.fill(support);
    ctx.restore();
    // The grid is in the launch frame. Drawing it across both areas keeps
    // distance ticks legible even when the coverage fills the viewport.
    const interval = scale > 15 ? 5 : scale > 6 ? 10 : Math.max(20, Math.ceil(50 / scale / 20) * 20);
    const tick = interval / 5;
    const grid = (fn, end, vertical) => {
      const n = Math.ceil(end / (scale * tick)) + 2;
      const first = Math.floor((vertical ? -px(0) : py(0) - end) / (tick * scale));
      for (let k = first; k < first + n; k++) {
        const coord = Math.round(fn(k * tick)) + 0.5;
        const major = k % 5 === 0;
        path(
          vertical
            ? [
                [coord, 0],
                [coord, height],
              ]
            : [
                [0, coord],
                [width, coord],
              ],
          k === 0 ? "#b9d3e13b" : major ? "#a6bedd24" : "#b4cce912",
        );
        if (major && vertical && coord > 16 && coord < width - 26) {
          ctx.fillStyle = "#becddb";
          ctx.font = "11px " + font;
          ctx.fillText(k * tick + " m", coord + 5, height - (width <= 780 && height > 490 ? 117 : 79));
        }
      }
    };
    grid(px, width, true);
    grid(py, height, false);
    if (!complete) {
      frame = null;
      ctx.font = "500 14px " + font;
      const label = "请补全有效的起点参数";
      const w = ctx.measureText(label).width;
      rectangle(width / 2 - w / 2 - 16, height / 2 - 21, w + 32, 42, 9, "#142536");
      ctx.fillStyle = "#fbe2c4";
      ctx.fillText(label, width / 2 - w / 2, height / 2 + 5);
      return;
    }
    ctx.save();
    ctx.translate(px(0), py(0));
    ctx.scale(scale, -scale);
    ctx.rotate(-yaw);
    ctx.translate(-x0, -y0);
    ctx.clip(support);
    for (const segment of guide)
      path(segment.points, "#" + segment.color.toString(16).padStart(6, "0"), 2 / scale, [7 / scale, 5 / scale]);
    ctx.restore();
    if (partial) {
      for (const role of ["ego", "npc"])
        path(
          partial.frames.map((f) => screen(f[role])),
          role === "ego" ? "#85b9ff" : "#ffb24a",
          3,
        );
    }

    const reserved = [];
    const bounds = {
      left: 10,
      right: width - 10,
      top: 75,
      bottom: height - (width <= 780 && height > 490 ? 111 : 66),
    };
    const tag = (anchor, text, candidates, colour, fill, emphasis = false) => {
      ctx.font = (emphasis ? "600 14px " : "550 12px ") + font;
      const w = Math.ceil(ctx.measureText(text).width) + (emphasis ? 26 : 20),
        h = emphasis ? 32 : 25;
      const pt = RW.placeDimension(anchor, { width: w, height: h, candidates }, bounds, reserved);
      if (!pt) return;
      const [x, y] = pt;
      rectangle(x, y, w, h, emphasis ? 8 : 6, fill);
      ctx.fillStyle = colour;
      ctx.fillText(text, x + (emphasis ? 13 : 10), y + (emphasis ? 21 : 17));
    };

    const axis = ruler?.axis.map(screen);
    const normal = ruler?.normal?.map(screen);
    const measure = (fit || manual) && !partial && axis && scale > 3.8;
    if (measure) {
      path(axis, ink, 1.6);
      if (normal) {
        path(normal, ink, 1.5, [4, 3]);
        const [x, y] = normal[0];
        rectangle(x - 3.5, y - 3.5, 7, 7, 2, ink);
      }
    }
    for (const role of ["ego", "npc"]) {
      const pose = poses[role];
      const p = role === "ego" ? ego : npc;
      const x = px(p[0]),
        y = py(p[1]);
      markers[role] = [x, y];
      if (!Number.isFinite(pose.yaw_rad)) continue;
      const turn = yaw - pose.yaw_rad;
      const length = Math.max(19, (role === "ego" ? 4.5 : 4.3) * scale);
      const breadth = Math.max(9, 1.8 * scale);
      const ext = (a, b) => 0.5 * (Math.abs(a * Math.cos(turn)) + Math.abs(b * Math.sin(turn)));
      const dx = ext(length, breadth),
        dy = ext(breadth, length);
      reserved.push([x - dx, y - dy, x + dx, y + dy]);
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(turn);
      vehicleGlyph(ctx, length, breadth, role, role === selected && document.activeElement === canvas);
      ctx.restore();
    }
    for (const role of ["ego", "npc"]) {
      const label = role === "ego" ? "自车" : cutin ? "旁车" : "前车";
      const dy = Math.max(scale * 1.2, 16) + 16;
      const displace = Math.max(31, scale * 2.38) + 30;
      tag(
        markers[role],
        label,
        [
          [0, -dy],
          [0, dy],
          [-displace, 0],
          [displace, 0],
        ],
        "#112239",
        role === "ego" ? "#badaff" : "#ffd7a5",
      );
    }
    if (measure) {
      const mid = (p) => (p.length === 2 ? [(p[1][0] + p[0][0]) / 2, (p[1][1] + p[0][1]) / 2] : p[p.length >> 1]);
      tag(
        mid(axis),
        ruler.main,
        [
          [0, 0],
          [0, 39],
          [0, -39],
          [0, 66],
          [0, -66],
        ],
        "#142b32",
        ink,
        true,
      );
      if (normal) {
        const pt = mid(normal);
        const dir = normal[0][1] < normal[1][1] ? -1 : 1;
        const dx = Math.max(72, scale * 2.2 + 68);
        tag(
          pt,
          ruler.lateral,
          [
            [66, 0],
            [-66, 0],
            [dx, dir * 21],
            [-dx, dir * 21],
            [0, dir * (Math.abs(normal[1][1] - pt[1]) + 41)],
          ],
          ink,
          "#132334",
          true,
        );
      }
    }

    if (missing) {
      const x = px(missing[0]),
        y = py(missing[1]);
      ctx.beginPath();
      ctx.arc(x, y, 9, 0, Math.PI * 2);
      ctx.strokeStyle = "white";
      ctx.lineWidth = 6;
      ctx.stroke();
      ctx.strokeStyle = "#b82645";
      ctx.lineWidth = 3;
      ctx.stroke();
      const label = partial.event.query_time_s.toFixed(2) + " s";
      const left = Math.min(width - 72, Math.max(6, x - 30));
      ctx.fillStyle = "#9f1f3b";
      ctx.beginPath();
      ctx.roundRect(left, y + 16, 62, 23, 6);
      ctx.fill();
      ctx.fillStyle = "white";
      ctx.fillText(label, left + 9, y + 32);
    }
  }
  const refresh = () => last && draw(...last);
  canvas.tabIndex = 0;
  new ResizeObserver(refresh).observe(canvas);
  canvas.onpointerdown = (e) => {
    if (!frame || e.button !== 0 || !e.isPrimary) return;
    const hits = Object.entries(frame.markers)
      .map(([role, [x, y]]) => [role, Math.hypot(x - e.offsetX, y - e.offsetY)])
      .sort((a, b) => a[1] - b[1]);
    const [key, radius] = hits[0] || [];
    if (!key || radius > Math.max(21, 2.3 * frame.scale) || frame.scale < 2.2 || (key === "ego" && last[2])) {
      pan = [e.offsetX, e.offsetY, ...frame.center];
    } else {
      selected = key;
      drag = key;
      anchor = [e.offsetX - frame.markers[key][0], e.offsetY - frame.markers[key][1]];
    }
    canvas.setPointerCapture(e.pointerId);
    refresh();
  };
  canvas.onpointermove = (e) => {
    if (!frame || !e.isPrimary) return;
    if (pan) {
      const [x, y, u, v] = pan,
        scale = frame.scale;
      manual = { scale, center: [u + (x - e.offsetX) / scale, v + (e.offsetY - y) / scale] };
      navigate();
    } else if (drag) move(drag, ...frame.inverse(e.offsetX - anchor[0], e.offsetY - anchor[1]));
  };
  canvas.onlostpointercapture = () => {
    drag = pan = null;
    refresh();
  };
  function navigate() {
    fit = false;
    refresh();
    canvas.dispatchEvent(new Event("planviewchange"));
  }
  function zoom(x, y, factor) {
    if (!frame || pan || drag) return;
    manual = RW.zoomPlan(frame, [x - canvas.clientWidth / 2, canvas.clientHeight / 2 - y], factor);
    navigate();
  }
  canvas.addEventListener(
    "wheel",
    (e) => {
      if (e.ctrlKey || e.metaKey || !frame || e.deltaY === 0) return;
      e.preventDefault();
      const delta = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? canvas.clientHeight : 1);
      zoom(e.offsetX, e.offsetY, Math.exp(Math.max(-0.48, Math.min(0.48, -delta * 0.0026))));
    },
    { passive: false },
  );
  canvas.onfocus = canvas.onblur = refresh;
  canvas.onkeydown = (e) => {
    if (!last || !frame || e.ctrlKey || e.metaKey) return;
    if (["+", "-", "=", "0"].includes(e.key)) {
      e.preventDefault();
      if (e.key === "0") {
        fit = true;
        manual = null;
        refresh();
        canvas.dispatchEvent(new Event("planviewchange"));
      } else zoom(canvas.clientWidth / 2, canvas.clientHeight / 2, e.key === "-" ? 0.8 : 1.25);
      return;
    }
    if (e.key === "Enter" && !last[2]) {
      selected = selected === "ego" ? "npc" : "ego";
      refresh();
      return;
    }
    const delta = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (!delta) return;
    e.preventDefault();
    if (last[2]) selected = "npc";
    const pose = last[0][selected],
      p = local(pose.x_m, pose.y_m);
    const step = e.shiftKey ? 0.01 : 0.1;
    move(selected, ...world(p[0] + delta[0] * step, p[1] + delta[1] * step));
  };
  return {
    draw,
    fitted: () => fit,
    fitFailure() {
      manual = null;
      fit = true;
      refresh();
    },
    toggle() {
      manual = null;
      fit = !fit;
      refresh();
      return fit;
    },
    reset() {
      manual = null;
      fit = true;
      refresh();
    },
  };
};
