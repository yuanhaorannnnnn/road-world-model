// Measurements for authoring. They describe the requested starting layout.
// Trigger events are evaluated from projected simulated positions in runtime.py.
RW.planScale = function (poses, spec, route) {
  const { ego, npc } = poses;
  const point = (p) => [p.x_m, p.y_m];
  const a = point(ego),
    b = point(npc);
  if (![...a, ...b].every(Number.isFinite)) return null;
  const direct = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const metres = (m) => (m !== 0 && Math.abs(m) < 0.005 ? "< 0.01" : Math.abs(m).toFixed(2)) + " m";
  if (!spec) return { axis: [a, b], main: "中心直距 " + metres(direct), direct };
  const { distance_m: d, offset_m: l } = spec;
  if (![d, l].every(Number.isFinite) || d < 0 || d > 100) return null;
  const along = spec.path === "route";
  let axis;
  if (along) {
    if (!route || d > route.end || route.start > 0) return null;
    // Keep changes of direction visible. Omit the guide at reference gaps.
    const intervals = Math.max(2, 2 * Math.ceil(d));
    axis = [];
    for (let i = 0; i <= intervals; i++) {
      const p = route.at(i === intervals ? d : (d * i) / intervals);
      if (!p || !point(p).every(Number.isFinite)) return null;
      axis.push(point(p));
    }
  } else {
    if (!Number.isFinite(ego.yaw_rad)) return null;
    axis = [a, [a[0] + Math.cos(ego.yaw_rad) * d, a[1] + Math.sin(ego.yaw_rad) * d]];
  }
  return {
    axis,
    direct,
    main: (along ? "沿轨迹 " : "沿航向 ") + metres(d),
    normal: [axis.at(-1), b],
    lateral: (l === 0 ? "横移 " : l > 0 ? "向左 " : "向右 ") + metres(l),
    distance: d,
    offset: l,
  };
};

// Place a label close to its own dimension without covering either car,
// another label or the action bars. At overview scale omit what will not fit.
RW.placeDimension = function (anchor, options, bounds, reserved) {
  const { width: w, height: h, candidates } = options;
  for (const [dx, dy] of candidates) {
    const x = anchor[0] + dx - w / 2,
      y = anchor[1] + dy - h / 2;
    if (x < bounds.left || x + w > bounds.right || y < bounds.top || y + h > bounds.bottom) continue;
    if (reserved.some(([l, t, r, b]) => x < r + 5 && x + w > l - 5 && y < b + 5 && y + h > t - 5)) continue;
    reserved.push([x, y, x + w, y + h]);
    return [x, y];
  }
  return null;
};

// Canvas deltas are in CSS pixels, Y down. Never write navigational gestures
// into a draft. Return a new viewport, retaining the point under the cursor.
RW.zoomPlan = function (frame, cursor, factor) {
  const scale = Math.max(frame.minScale, Math.min(frame.maxScale, factor * frame.scale));
  const center = frame.center.map((c, i) => c + cursor[i] * (1 / frame.scale - 1 / scale));
  return { scale, center };
};
