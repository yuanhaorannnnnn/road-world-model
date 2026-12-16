// Each vertex corresponds to one pixel of the immutable calibrated view.
// Optical Z is not range. Sky, angular colour and missing depth have no XYZ.
export function samples(frame, rgba) {
  const { info, depth, support } = frame;
  const { width: w, height: h, counts: hist, world_from_camera: m } = info;
  const [a, b, c] = info.K;
  if (
    depth.length !== w * h ||
    support.length !== depth.length ||
    rgba.length !== 4 * depth.length ||
    w > 65535 ||
    h > 65535 ||
    depth.length >= 2 ** 24 ||
    c[0] !== 0 ||
    c[1] !== 0 ||
    c[2] !== 1
  )
    throw new Error("观测尺寸或内参不支持逐像素反投影。");
  const det = a[0] * b[1] - a[1] * b[0];
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) throw new Error("相机内参不可逆。");
  const count = hist[1] + hist[2] + hist[4] + hist[5] + hist[6] + hist[7];
  if (!Number.isSafeInteger(count) || count < 1 || count > w * h) throw new Error("本次取景没有可用的深度点。");
  const positions = new Float32Array(3 * count);
  const colors = new Uint8Array(3 * count);
  const pixels = new Float32Array(count);
  const sources = new Uint8Array(count);
  const distances = new Float32Array(count);
  const distribution = [];
  const every = Math.max(1, Math.floor(count / 2048));
  let j = 0,
    farthest = 0,
    nearest = Infinity;
  for (let i = 0; i < depth.length; ++i) {
    const z = depth[i],
      code = support[i];
    const finite = Number.isFinite(z) && z > 0;
    if (code > 8 || finite !== (code !== 0 && code !== 3 && code !== 8)) throw new Error("深度与像素来源不一致。");
    if (!finite) continue;
    const u = (i % w) + 0.5 - a[2],
      v = Math.floor(i / w) + 0.5 - b[2];
    const x = (u * b[1] - v * a[1]) / det,
      y = (v * a[0] - u * b[0]) / det;
    for (let k = 0; k < 3; ++k) {
      const r = m[k];
      positions[j * 3 + k] = (r[0] * x + r[1] * y + r[2]) * z + r[3];
      colors[j * 3 + k] = rgba[i * 4 + k];
      if (!Number.isFinite(positions[j * 3 + k])) throw new Error("坐标超出范围。");
    }
    pixels[j] = i;
    sources[j] = code;
    distances[j] = z;
    farthest = Math.max(z, farthest);
    nearest = Math.min(z, nearest);
    if (j % every === 0) distribution.push(z);
    ++j;
  }
  if (j !== count) throw new Error("空间样本数与记录不一致。");
  distribution.sort((a, b) => a - b);
  return {
    count,
    positions,
    colors,
    pixels,
    sources,
    distances,
    farthest,
    nearest,
    median: distribution[Math.floor(distribution.length * 0.5)],
  };
}

export function packPLY(data, frame) {
  const { positions, colors, pixels, sources, distances, count } = data;
  const { info, manifestDigest, sensitivity, contributors, additional } = frame;
  if (!/^[a-f0-9]{64}$/.test(manifestDigest)) throw new Error("缺少取景摘要。");
  const header = [
    "ply",
    "format binary_little_endian 1.0",
    "comment roadworld.observation-points.v1",
    "comment view_json_sha256 " + manifestDigest,
    "comment XYZ world metres. RGB decoded JPEG. Pixel origin top left. Samples at u+0.5 v+0.5.",
    "comment support, sensitivity (255 if absent), contributors and additional map to the companion view.zip.",
    "element vertex " + count,
    "property float x",
    "property float y",
    "property float z",
    "property uchar red",
    "property uchar green",
    "property uchar blue",
    "property ushort u",
    "property ushort v",
    "property uchar support",
    "property float optical_z_m",
    "property uchar sensitivity",
    "property uchar contributors",
    "property ushort additional",
    "end_header",
    "",
  ].join("\n");
  const parts = [header];
  const chunk = 65536;
  for (let first = 0; first < count; first += chunk) {
    const n = Math.min(count - first, chunk);
    const rows = new DataView(new ArrayBuffer(n * 28));
    for (let i = 0; i < n; i++) {
      const j = first + i,
        p = pixels[j],
        offset = 28 * i;
      for (let k = 0; k < 3; k++) {
        rows.setFloat32(offset + k * 4, positions[3 * j + k], true);
        rows.setUint8(offset + 12 + k, colors[3 * j + k]);
      }
      rows.setUint16(offset + 15, p % info.width, true);
      rows.setUint16(offset + 17, Math.floor(p / info.width), true);
      rows.setUint8(offset + 19, sources[j]);
      rows.setFloat32(offset + 20, distances[j], true);
      rows.setUint8(offset + 24, sensitivity?.[p] ?? 255);
      rows.setUint8(offset + 25, contributors?.[p] ?? 0);
      rows.setUint16(offset + 26, additional?.[p] ?? 0, true);
    }
    parts.push(rows);
  }
  return new Blob(parts, { type: "application/octet-stream" });
}

// The scene ID buffer stores (native pixel index + 1). Return a suggestion
// separately from a hit. A nearby sample may belong to a different surface.
export function readPick(rgba, width, cx, cy, sx, sy, radius, depth, cutoff) {
  let best = null;
  for (let p = 0; p < rgba.length; p += 4) {
    const id = rgba[p] + 256 * rgba[p + 1] + 65536 * rgba[p + 2] - 1;
    if (id < 0 || !Number.isFinite(depth[id]) || depth[id] > cutoff) continue;
    const dx = (((p / 4) % width) - cx) / sx,
      dy = (Math.floor(p / 4 / width) - cy) / sy;
    const offset = Math.hypot(dx, dy);
    if (offset > radius || (best && (offset > best.offset || (offset === best.offset && id >= best.id)))) continue;
    if (offset === 0) return { id, offset };
    best = { id, offset };
  }
  return best;
}
