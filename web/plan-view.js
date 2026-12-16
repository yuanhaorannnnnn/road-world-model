// Orthographic sketch of the actual initial poses. Sample the same ground
// query as the 3D editor. A coloured pixel only establishes centre support.
import { actors, locate, EGO } from "./traffic-model.mjs";

export function planView(canvas, doc, ground) {
  const ctx = canvas.getContext("2d");
  const yaw = doc.ego.yaw_rad,
    c = Math.cos(yaw),
    s = Math.sin(yaw);
  const list = actors(doc).map((a) => {
    const dx = a.pose.x_m - doc.ego.x_m,
      dy = a.pose.y_m - doc.ego.y_m;
    return { a, x: c * dx + s * dy, y: -s * dx + c * dy, z: a.pose.yaw_rad - yaw };
  });
  const w = canvas.width / 2,
    h = canvas.height / 2;
  const x0 = Math.min(...list.map((p) => p.x)) - 6,
    x1 = Math.max(...list.map((p) => p.x)) + 7;
  const y0 = Math.min(...list.map((p) => p.y)) - 5,
    y1 = Math.max(...list.map((p) => p.y)) + 5;
  const scale = Math.min(w / Math.max(32, x1 - x0), (h - 24) / Math.max(12, y1 - y0));
  const xOffset = w * 0.5 - (x0 + x1) * 0.5 * scale,
    yOffset = (h - 8) * 0.5 + (y0 + y1) * 0.5 * scale;
  ctx.setTransform(2, 0, 0, 2, 0, 0);
  ctx.fillStyle = "#d7e1ee";
  ctx.fillRect(0, 0, w, h);
  if (ground) {
    ctx.fillStyle = "#f7faff";
    const step = 2;
    for (let sy = 0; sy < h; sy += step)
      for (let sx = 0; sx < w; sx += step) {
        const point = locate(doc.ego, (sx + step / 2 - xOffset) / scale, (yOffset - sy - step / 2) / scale);
        if (ground(point.x_m, point.y_m) != null) ctx.fillRect(sx, sy, step, step);
      }
  }
  const grid = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000, 10000].find((u) => u * scale >= 36) || 10000;
  ctx.beginPath();
  ctx.fillStyle = "#a7b8cdab";
  for (let x = xOffset % (scale * grid); x < w; x += scale * grid)
    for (let y = yOffset % (scale * grid); y < h; y += scale * grid) ctx.fillRect(x - 1, y - 1, 2, 2);
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "#5684cb99";
  ctx.moveTo(0, yOffset);
  ctx.lineTo(w - 21, yOffset);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.strokeStyle = "#4770af";
  ctx.beginPath();
  ctx.moveTo(w - 22, yOffset - 4);
  ctx.lineTo(w - 15, yOffset);
  ctx.lineTo(w - 22, yOffset + 4);
  ctx.stroke();
  ctx.font = "bold 12px Arial, sans-serif";
  ctx.fillStyle = "#475e7a";
  ctx.fillText(grid + " m", 14, h - 11);
  ctx.fillRect(14, h - 7, grid * scale, 1.5);
  ctx.fillRect(14, h - 10, 1.5, 3);
  ctx.fillRect(14 + grid * scale - 1.5, h - 10, 1.5, 3);
  ctx.textAlign = "right";
  ctx.fillText(ground ? "浅色  接触路面" : "相对位置", w - 13, h - 10);
  for (const { a, x, y, z } of list) {
    const cx = xOffset + x * scale,
      cy = yOffset - y * scale;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-z);
    const [length, width] = a.size_m.map((n) => Math.max(3, n * scale));
    ctx.beginPath();
    ctx.roundRect(-length / 2, -width / 2, length, width, Math.min(5, width * 0.3));
    ctx.fillStyle = a.paint;
    ctx.fill();
    ctx.strokeStyle = "#182e5090";
    ctx.stroke();
    if (length > 12) {
      ctx.fillStyle = "#153556aa";
      ctx.beginPath();
      ctx.roundRect(-0.32 * length, -0.4 * width, 0.57 * length, 0.8 * width, 3);
      ctx.fill();
      ctx.fillStyle = a.paint;
      ctx.fillRect(-length * 0.2, -width * 0.37, length * 0.3, width * 0.74);
      ctx.fillStyle = "#f9feff";
      ctx.fillRect(0.4 * length, -0.35 * width, 2, 0.7 * width);
    }
    ctx.restore();
    if (list.length <= 7 && scale > 2.5) {
      ctx.textAlign = "center";
      ctx.fillStyle = a.id === EGO ? "#205bef" : "#223143";
      const label = a.id === EGO ? "自车" : "#" + a.id;
      ctx.fillText(label, cx, cy - width / 2 - 5);
    }
  }
}
