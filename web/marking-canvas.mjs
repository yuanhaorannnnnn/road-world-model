import { windowAt, project } from "./marking-data.mjs";

const clamp = (x, lo, hi) => Math.min(hi, Math.max(x, lo));
export const colors = ["#72ceff", "#8cfad5", "#e0afff", "#ffc675", "#b8c2ff", "#ffabc1"];
// Inside a frame CSS coordinates, camera pixels and the high-DPI drawing
// buffer stay separate. Marking never reads a resampled JPEG or thumbnail.
export function mountImage({ get, select, move, add, remove, notify }) {
  const $ = RW.byId,
    canvas = $("image"),
    area = $("viewport"),
    ctx = canvas.getContext("2d");
  let bitmap,
    generation = 0,
    zoom = 1,
    shift = [0, 0],
    cursor = null,
    lens = true,
    gesture = null,
    drawId;
  const geometry = () => windowAt([bitmap.width, bitmap.height], area.clientWidth, area.clientHeight, zoom, shift);
  const paint = () => {
    if (!drawId) drawId = requestAnimationFrame(draw);
  };
  const background = "#101a29";
  const fit = () => {
    zoom = 1;
    shift = [0, 0];
    cursor = null;
    gesture = null;
    paint();
  };
  function resize() {
    const dpr = Math.min(2, devicePixelRatio);
    canvas.width = Math.round(dpr * area.clientWidth);
    canvas.height = Math.round(dpr * area.clientHeight);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    paint();
  }
  function update() {
    gesture = null;
    cursor = null;
    paint();
  }
  async function load(blob) {
    const token = ++generation;
    fit();
    bitmap?.close();
    bitmap = null;
    $("busy").hidden = false;
    try {
      const next = await createImageBitmap(blob);
      if (token !== generation) {
        next.close();
        return;
      }
      bitmap = next;
    } catch (e) {
      if (token === generation) notify("原图解码失败，请重新打开图像包。");
    } finally {
      if (token === generation) {
        $("busy").hidden = true;
        resize();
      }
    }
  }
  function zoomAt(ratio, x = area.clientWidth / 2, y = area.clientHeight / 2) {
    if (!bitmap) return;
    const before = geometry();
    const px = before.toPixel([x, y]);
    zoom = clamp(zoom * ratio, 1, 16);
    const base = windowAt([bitmap.width, bitmap.height], area.clientWidth, area.clientHeight, zoom);
    shift = base.toScreen(px).map((v, i) => [x, y][i] - v);
    const g = geometry();
    shift = g.offset.map((v, i) => v - base.offset[i]);
    cursor = null;
    paint();
  }
  function reveal(uv) {
    if (!bitmap) return;
    const xy = geometry().toScreen(uv);
    if (xy[0] < 12 || xy[0] > area.clientWidth - 12 || xy[1] < 12 || xy[1] > area.clientHeight - 12) {
      shift = xy.map((v, i) => shift[i] + [area.clientWidth, area.clientHeight][i] * 0.5 - v);
    }
    paint();
  }
  function circle(x, y, r, color, width, fill) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (width) {
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      ctx.stroke();
    }
  }
  function drawGuide(data, g) {
    for (const [key, sets] of Object.entries(data.curves)) {
      if (data.filter && key !== data.filter) continue;
      let prev = false;
      ctx.beginPath();
      for (const point of sets[data.condition]) {
        const xy = project(data.camera, point);
        if (xy) {
          ctx[prev ? "lineTo" : "moveTo"](...g.toScreen(xy));
          prev = true;
        } else prev = false;
      }
      ctx.lineWidth = 4.5;
      ctx.strokeStyle = "#061532aa";
      ctx.stroke();
      ctx.lineWidth = 2;
      ctx.strokeStyle = data.color(key);
      if (data.condition !== "original") ctx.setLineDash([8, 5]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  function draw() {
    drawId = null;
    const width = area.clientWidth,
      height = area.clientHeight;
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, width, height);
    if (!bitmap || !width || !height) return;
    const g = geometry();
    const [ox, oy] = g.offset,
      w = bitmap.width * g.scale,
      h = bitmap.height * g.scale;
    const data = get();
    ctx.imageSmoothingEnabled = g.scale < 3;
    ctx.drawImage(bitmap, ox, oy, w, h);
    ctx.save();
    ctx.beginPath();
    ctx.rect(ox, oy, w, h);
    ctx.clip();
    if (data.curves) drawGuide(data, g);
    for (const p of data.points) {
      const chosen = p.edge === data.selected?.edge && p.index === data.selected?.index;
      const pos = chosen && gesture?.drag ? gesture.uv : p.uv;
      const [x, y] = g.toScreen(pos);
      const ink = data.color(p.edge);
      if (chosen) circle(x, y, 11, "white", 1.8, "#192a4077");
      circle(x, y, chosen ? 6 : 5, "#041526", 2.2, ink);
      circle(x, y, 1.55, null, 0, "#0b1c32");
    }
    ctx.restore();
    const uv = gesture?.uv || cursor || data.selected?.uv;
    $("coordinate").textContent = uv ? "X " + uv[0].toFixed(2) + "   Y " + uv[1].toFixed(2) : "原图像素";
    $("fit").textContent = Math.round(100 * zoom) + "%";
    $("out").disabled = zoom <= 1;
    $("in").disabled = zoom >= 16;
    if (uv && lens && (cursor || gesture?.uv) && !data.curves) {
      const p = g.toScreen(uv),
        r = Math.min(61, width * 0.14, height * 0.21);
      const x = p[0] > width / 2 ? r + 14 : width - r - 14,
        y = r + 12;
      ctx.save();
      circle(x, y, r, null, 0, background);
      ctx.clip();
      ctx.imageSmoothingEnabled = false;
      const scale = Math.max(6, Math.min(18, g.scale * 3));
      ctx.drawImage(
        bitmap,
        x - (uv[0] + 0.5) * scale,
        y - (uv[1] + 0.5) * scale,
        bitmap.width * scale,
        bitmap.height * scale,
      );
      ctx.beginPath();
      for (const d of [-1, 1]) {
        ctx.moveTo(x + 3 * d, y);
        ctx.lineTo(x + r * d, y);
        ctx.moveTo(x, y + 3 * d);
        ctx.lineTo(x, y + r * d);
      }
      ctx.strokeStyle = "#071622bd";
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.strokeStyle = "#94ffdd";
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.restore();
      circle(x, y, r, "#fff", 2);
    }
  }
  const point = (e) => {
    const r = canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };
  const pixel = (p) =>
    geometry()
      .toPixel(p)
      .map((n, i) => clamp(Math.round(n * 4) / 4, 0, [bitmap.width, bitmap.height][i] - 1));
  function nearest(p, r) {
    const data = get();
    const g = geometry();
    let hit = null;
    for (const item of data.points) {
      const [x, y] = g.toScreen(item.uv);
      const d = Math.hypot(x - p[0], y - p[1]);
      if (d < r) {
        r = d;
        hit = item;
      }
    }
    return hit;
  }
  canvas.onpointerdown = (e) => {
    if (!bitmap || e.button !== 0 || gesture || !e.isPrimary) return;
    canvas.focus({ preventScroll: true });
    const p = point(e);
    if (!geometry().inside(p)) return;
    canvas.setPointerCapture(e.pointerId);
    const near = nearest(p, e.pointerType === "touch" ? 15 : 8);
    gesture = { id: e.pointerId, origin: p, base: shift.slice(), near, moved: false };
    if (near) select(near);
    cursor = pixel(p);
    paint();
  };
  canvas.onpointermove = (e) => {
    if (!bitmap) return;
    const p = point(e);
    if (gesture) {
      if (e.pointerId !== gesture.id) return;
      const distance = p.map((n, i) => n - gesture.origin[i]);
      if (Math.hypot(...distance) > 3) gesture.moved = true;
      if (gesture.moved) {
        if (gesture.near && !get().curves) {
          gesture.drag = true;
          gesture.uv = pixel(p);
        } else if (zoom > 1) {
          shift = gesture.base.map((n, i) => n + distance[i]);
          const unshifted = windowAt([bitmap.width, bitmap.height], area.clientWidth, area.clientHeight, zoom);
          shift = geometry().offset.map((v, i) => v - unshifted.offset[i]);
          cursor = null;
          paint();
          return;
        }
      }
    }
    cursor = geometry().inside(p) ? pixel(p) : null;
    paint();
  };
  canvas.onpointerup = (e) => {
    if (!gesture || gesture.id !== e.pointerId) return;
    const g = gesture;
    gesture = null;
    const p = point(e);
    if (g.drag && g.uv) move(g.near, g.uv);
    else if (!g.near && !g.moved && bitmap && geometry().inside(p) && !get().curves) add(pixel(p));
    cursor = null;
    paint();
  };
  canvas.onpointerleave = () => {
    cursor = null;
    paint();
  };
  canvas.onlostpointercapture = canvas.onpointercancel = () => {
    gesture = null;
    cursor = null;
    paint();
  };
  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!bitmap || e.ctrlKey) return;
      e.preventDefault();
      zoomAt(e.deltaY < 0 ? 1.25 : 0.8, ...point(e));
    },
    { passive: false },
  );
  canvas.onkeydown = (e) => {
    const focus = get().selected;
    if (["Backspace", "Delete"].includes(e.key) && !get().curves && focus) {
      e.preventDefault();
      remove();
      return;
    }
    const dir = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (dir && !get().curves && focus && bitmap) {
      e.preventDefault();
      const uv = dir.map((n, i) =>
        clamp(focus.uv[i] + n * (e.shiftKey ? 5 : 0.5), 0, [bitmap.width, bitmap.height][i] - 1),
      );
      cursor = null;
      move(focus, uv);
      reveal(uv);
    }
  };
  $("out").onclick = () => zoomAt(1 / 1.5);
  $("in").onclick = () => zoomAt(1.5);
  $("fit").onclick = fit;
  $("lens").onclick = () => {
    lens = !lens;
    $("lens").setAttribute("aria-pressed", String(lens));
    paint();
  };
  new ResizeObserver(resize).observe(area);
  return { load, paint, update, reveal };
}
