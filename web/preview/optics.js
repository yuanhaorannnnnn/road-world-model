// Coordinates agree with the simulator: optical +Z forward, +X right, +Y down.
// Keep motion in metres. Neither rotation nor navigation invents a range.
RW.optics = (() => {
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  function rayPoint(info, x, y, z) {
    if (!(Number.isFinite(z) && z > 0)) return null;
    const [a, b, c] = info.K;
    // Invert the full calibration, including a possible skew, then normalise
    // by optical Z. The two input coordinates already include any half-pixel.
    const p = a[0] - x * c[0],
      q = a[1] - x * c[1],
      t = x * c[2] - a[2];
    const r = b[0] - y * c[0],
      s = b[1] - y * c[1],
      h = y * c[2] - b[2];
    const det = p * s - q * r;
    if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;
    const u = (t * s - q * h) / det,
      v = (p * h - t * r) / det;
    return info.world_from_camera.slice(0, 3).map((row) => (row[0] * u + row[1] * v + row[2]) * z + row[3]);
  }
  const position = (m) => m.slice(0, 3).map((row) => row[3]);
  function frustum(info, depth) {
    const { width: w, height: h } = info;
    return [
      [0, 0],
      [w, 0],
      [w, h],
      [0, h],
    ].map(([x, y]) => rayPoint(info, x, y, depth));
  }
  function rotate(m, yaw, pitch) {
    // World up for heading, camera right for pitch. Recompute from the
    // reference axes, avoiding accumulated drift in long gestures.
    const u = Math.cos(yaw),
      v = Math.sin(yaw),
      a = Math.cos(pitch),
      b = Math.sin(pitch);
    return m.map((row, i) => {
      if (i === 3) return [...row];
      const f = (j) => (i === 0 ? u * m[0][j] - v * m[1][j] : i === 1 ? v * m[0][j] + u * m[1][j] : row[j]);
      return [f(0), a * f(1) + b * f(2), a * f(2) - b * f(1), row[3]];
    });
  }
  function translate(m, forward, left, up, yaw) {
    const c = Math.cos(yaw),
      s = Math.sin(yaw),
      out = m.map((r) => [...r]);
    out[0][3] += c * forward - s * left;
    out[1][3] += s * forward + c * left;
    out[2][3] += up;
    return out;
  }
  function heading(m) {
    return Math.atan2(m[1][2], m[0][2]);
  }
  // Carry the calibrated offset from the route origin in its local frame.
  // Position follows the reference; use only supported terrain for elevation.
  function atStation(origin, path, station, getGround) {
    const zero = path.at(0),
      target = path.at(station);
    if (!zero || !target) return null;
    if (station === 0) return origin.map((row) => [...row]);
    const z0 = getGround(zero.x_m, zero.y_m),
      z = getGround(target.x_m, target.y_m);
    if (!Number.isFinite(z) || !Number.isFinite(z0)) return null;
    const angle = target.yaw_rad - zero.yaw_rad,
      c = Math.cos(angle),
      s = Math.sin(angle);
    const [ox, oy, oz] = position(origin);
    const dx = ox - zero.x_m,
      dy = oy - zero.y_m;
    const moved = rotate(origin, angle, 0);
    moved[0][3] = target.x_m + c * dx - s * dy;
    moved[1][3] = target.y_m + s * dx + c * dy;
    moved[2][3] = oz + (z - z0);
    return moved;
  }
  function donorNames({ info, contributors, additional }, index) {
    const extra = additional?.[index];
    if (extra) return [info.additional_views[extra - 1]];
    return contributors ? info.reprojection.views.filter((_, i) => contributors[index] & (1 << i)) : [];
  }
  return { clamp, rayPoint, frustum, position, heading, rotate, translate, atStation, donorNames };
})();
