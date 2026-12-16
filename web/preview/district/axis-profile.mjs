// A point cloud in distance / height space. No visual line is allowed to
// bridge missing observations, or connect the ground to an overpass.
const layers = [
  ["ground", "地面", "#8ff4d6", 3.5],
  ["fringe", "接续", "#f9c1a1", 3],
  ["structures", "构筑物", "#d8abff", 3],
  ["contact", "接触", "#ffd267", 2],
  ["aerial", "航测", "#8cbae3", 1.3],
];
export function profileRange(rows, index, width) {
  const n = Math.min(rows.length, Math.max(32, Math.round(width / 4)));
  const begin = Math.max(0, Math.min(rows.length - n, index - Math.floor(n / 2)));
  const points = rows.slice(begin, begin + n);
  const heights = [];
  for (const p of points) for (const [key] of layers) if (Number.isFinite(p[key])) heights.push(p[key]);
  let low = heights.length ? Math.min(...heights) : null;
  let high = heights.length ? Math.max(...heights) : null;
  if (low !== null) {
    const margin = Math.max(0.18, (high - low) * 0.13);
    low -= margin;
    high += margin;
  }
  return { points, low, high, begin };
}

export function profile(g, w, h, rows, index, offset, key) {
  g.fillStyle = "#142639";
  g.fillRect(0, 0, w, h);
  g.font = "12px sans-serif";
  const { points, low, high, begin } = profileRange(rows, index, w);
  const x0 = 72,
    x1 = w - 24,
    y0 = w < 475 ? 143 : 119,
    y1 = h - 108;
  if (high == null || y1 - y0 < 52) {
    g.fillStyle = "#f1fbff";
    g.textAlign = "center";
    g.fillText(high == null ? "此段没有高程记录" : "放大窗口后查看剖面", w / 2, h / 2);
    return null;
  }
  const r0 = points[0].s,
    r1 = points.at(-1).s;
  const x = (m) => x0 + ((x1 - x0) * (m - r0)) / (r1 - r0);
  const y = (z) => y1 - ((y1 - y0) * (z - low)) / (high - low);
  let left = w < 475 ? 18 : 31;
  for (const [field, label, tint] of layers) {
    g.fillStyle = tint;
    g.beginPath();
    g.arc(left, y0 - 31, 4.25, 0, 2 * Math.PI);
    g.fill();
    g.fillStyle = field === key ? "#fff" : "#c3d3de";
    g.fillText(label, left + 9, y0 - 27);
    left += g.measureText(label).width + (w < 475 ? 24 : 34);
  }
  g.textAlign = "right";
  const n = Math.max(2, Math.min(8, Math.floor((y1 - y0) / 52)));
  const decimal = (high - low) / n < 0.08 ? 3 : 2;
  for (let i = 0; i <= n; i++) {
    const z = low + ((high - low) * i) / n;
    g.fillStyle = "#b8d5ed";
    g.fillText((z + offset).toFixed(decimal), x0 - 10, y(z) + 4);
    g.fillStyle = "#a7c6e632";
    g.fillRect(x0, y(z), x1 - x0, 1);
  }
  const ticks = Math.max(2, Math.floor((x1 - x0) / 99));
  for (let i = 0; i <= ticks; i++) {
    const m = r0 + ((r1 - r0) * i) / ticks;
    g.textAlign = i === 0 ? "left" : i === ticks ? "right" : "center";
    g.fillStyle = "#b8d5ed";
    g.fillText(m.toFixed(1) + " m", x(m), y1 + 21);
    g.fillStyle = "#a7c6e622";
    g.fillRect(x(m), y0, 1, y1 - y0);
  }
  const p = rows[index];
  g.fillStyle = "#f7fcff88";
  g.fillRect(x(p.s) - 0.6, y0, 1.2, y1 - y0);
  for (const [field, , tint, size] of layers) {
    g.fillStyle = tint;
    for (const q of points) {
      if (!Number.isFinite(q[field])) continue;
      g.beginPath();
      g.arc(x(q.s), y(q[field]), size, 0, 2 * Math.PI);
      g.fill();
    }
  }
  if (Number.isFinite(p[key])) {
    g.strokeStyle = "#fff";
    g.lineWidth = 1.8;
    g.beginPath();
    g.arc(x(p.s), y(p[key]), 7.2, 0, 2 * Math.PI);
    g.stroke();
  } else {
    g.fillStyle = "#fda77e";
    g.fillRect(x(p.s) - 2, y0, 4, 16);
  }
  return (sx) => {
    const pos = points.reduce(
      (best, t, j) => (Math.abs(x(t.s) - sx) < Math.abs(x(points[best].s) - sx) ? j : best),
      0,
    );
    return begin + pos;
  };
}
