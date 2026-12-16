// Metric preview of the same directed polyline returned by the simulator.
// Do not extrapolate a turn or use its height as a contact surface.
RW.referencePath = function (doc) {
  if (!doc) return null;
  const vertices = doc.vertices;
  const end = doc.end_m;
  function at(s, offset = 0) {
    if (!Number.isFinite(s) || s < vertices[0][0] || s > end) return null;
    let lo = 0,
      hi = vertices.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (vertices[mid][0] <= s) lo = mid;
      else hi = mid;
    }
    const a = vertices[lo],
      b = vertices[hi],
      t = (s - a[0]) / (b[0] - a[0]);
    const interp = (i) => a[i] + t * (b[i] - a[i]);
    const yaw_rad = interp(3);
    return { x_m: interp(1) - Math.sin(yaw_rad) * offset, y_m: interp(2) + Math.cos(yaw_rad) * offset, yaw_rad };
  }
  function project(x, y) {
    let nearest = Infinity,
      s;
    for (let i = 1; i < vertices.length; i++) {
      const a = vertices[i - 1],
        b = vertices[i];
      const dx = b[1] - a[1],
        dy = b[2] - a[2];
      const f = Math.max(0, Math.min(1, ((x - a[1]) * dx + (y - a[2]) * dy) / (dx * dx + dy * dy)));
      const d = (x - a[1] - dx * f) ** 2 + (y - a[2] - dy * f) ** 2;
      if (d < nearest) {
        nearest = d;
        s = a[0] + (b[0] - a[0]) * f;
      }
    }
    const p = at(s);
    if (!p) return null;
    return [s, Math.cos(p.yaw_rad) * (y - p.y_m) - Math.sin(p.yaw_rad) * (x - p.x_m)];
  }
  return { at, project, start: vertices[0][0], end };
};
