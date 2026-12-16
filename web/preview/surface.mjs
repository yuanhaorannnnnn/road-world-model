// A camera-facing visual shell. It never participates in a road query,
// collision, scanner, depth map or camera render. Indices preserve pixel order.
function basis(info) {
  const [a, b, c] = info.K;
  const det = a[0] * b[1] - a[1] * b[0];
  if (!Number.isFinite(det) || det < 1e-12 || c[0] !== 0 || c[1] !== 0 || c[2] !== 1)
    throw new Error("需要有效的针孔相机内参。");
  return (u, v) => [(u * b[1] - v * a[1]) / det, (v * a[0] - u * b[0]) / det];
}

export function triangles({ info, depth: z, support }) {
  const { width: w, height: h } = info,
    n = w * h;
  if (!Number.isSafeInteger(n) || n > 4096 * 2160 || w < 2 || h < 2 || n !== z.length || n !== support.length)
    throw new Error("取景尺寸不适合构建表面。");
  const invert = basis(info);
  const spacing = (u, v) => Math.hypot(...invert(u, v));
  const layer = (i) => support[i] >= 6;
  const curved = (a, b, d, s) => {
    const p = z[a],
      q = z[b],
      r = z[d];
    return Number.isFinite(r) && layer(a) === layer(d) && Math.abs(1 / p - 2 / q + 1 / r) * Math.min(p, q, r) <= s;
  };
  function connected(a, b, previous, next, s) {
    const p = z[a],
      q = z[b];
    if (!Number.isFinite(p) || !Number.isFinite(q) || layer(a) !== layer(b)) return false;
    if (Math.abs(p - q) <= 8 * s * Math.min(p, q)) return true;
    // Inverse optical depth is affine on the projection of a plane.
    return (previous && curved(2 * a - b, a, b, s)) || (next && curved(a, b, 2 * b - a, s));
  }
  const sx = spacing(1, 0),
    sy = spacing(0, 1),
    sa = spacing(1, 1),
    sb = spacing(-1, 1);
  const horizontal = new Uint8Array(n),
    vertical = new Uint8Array(n);
  for (let j = 0; j < h; j++)
    for (let i = 0; i < w; i++) {
      const a = j * w + i;
      if (i + 1 < w) horizontal[a] = +connected(a, a + 1, i > 0, i + 2 < w, sx);
      if (j + 1 < h) vertical[a] = +connected(a, a + w, j > 0, j + 2 < h, sy);
    }
  const ids = new Uint32Array((w - 1) * (h - 1) * 6);
  let size = 0;
  function add(a, b, c) {
    ids[size++] = a;
    ids[size++] = b;
    ids[size++] = c;
  }
  for (let j = 0; j < h - 1; j++)
    for (let i = 0; i < w - 1; i++) {
      const a = j * w + i,
        b = a + 1,
        c = a + w,
        d = c + 1;
      const main = Number.isFinite(z[a]) && Number.isFinite(z[d]);
      const alt = Number.isFinite(z[b]) && Number.isFinite(z[c]);
      if (!main && !alt) continue;
      const ad = main && (!alt || Math.abs(z[a] - z[d]) <= Math.abs(z[b] - z[c]));
      const top = horizontal[a],
        bottom = horizontal[c],
        left = vertical[a],
        right = vertical[b];
      const before = j > 0 && (ad ? i > 0 : i + 2 < w),
        after = j + 2 < h && (ad ? i + 2 < w : i > 0);
      const step = ad ? sa : sb;
      if (!connected(ad ? a : b, ad ? d : c, before, after, step)) {
        // The extreme corner has no third sample along this diagonal.
        if (
          before ||
          after ||
          !top ||
          !bottom ||
          !left ||
          !right ||
          Math.abs(1 / z[a] + 1 / z[d] - 1 / z[b] - 1 / z[c]) * Math.min(z[a], z[b], z[c], z[d]) > step
        )
          continue;
      }
      if (ad) {
        if (left && bottom) add(a, c, d);
        if (top && right) add(a, d, b);
      } else {
        if (top && left) add(a, c, b);
        if (right && bottom) add(b, c, d);
      }
    }
  return ids.subarray(0, size);
}

export function surface(frame) {
  const { info, depth, support } = frame;
  const { width: w, height: h, world_from_camera: m } = info;
  const ids = triangles(frame);
  if (!ids.length) throw new Error("没有能连接的相邻深度点。可导出 PLY 查看单点。");
  const invert = basis(info),
    map = new Uint32Array(w * h);
  for (const i of ids) map[i] = 1;
  let count = 0;
  for (const flag of map) count += flag;
  const xyz = new Float32Array(3 * count),
    uv = new Float32Array(2 * count),
    codes = new Float32Array(count);
  const min = [Infinity, Infinity, Infinity],
    max = [-Infinity, -Infinity, -Infinity];
  let j = 0;
  for (let i = 0; i < map.length; i++) {
    if (!map[i]) continue;
    map[i] = j;
    const u = (i % w) + 0.5,
      v = Math.floor(i / w) + 0.5;
    const [x, y] = invert(u - info.K[0][2], v - info.K[1][2]);
    uv[2 * j] = u / w;
    uv[2 * j + 1] = v / h;
    codes[j] = support[i];
    // Store relative to the camera centre to keep float32 precision on large maps.
    for (let d = 0; d < 3; d++) {
      const axis = m[(d + 1) % 3],
        k = 3 * j + d;
      xyz[k] = (axis[0] * x + axis[1] * y + axis[2]) * depth[i];
      if (!Number.isFinite(xyz[k])) throw new Error("表面坐标超出范围。");
      min[d] = Math.min(min[d], xyz[k]);
      max[d] = Math.max(max[d], xyz[k]);
    }
    ++j;
  }
  for (let i = 0; i < ids.length; i++) ids[i] = map[ids[i]];
  return { xyz, uv, codes, indices: ids, min, max };
}

export function packSurface(mesh, frame) {
  const { info, manifestDigest, jpeg } = frame;
  if (!jpeg || !/^[a-f0-9]{64}$/.test(manifestDigest)) throw new Error("缺少取景摘要或原图。");
  if (new Uint8Array(Uint16Array.of(1).buffer)[0] !== 1) throw new Error("无法写入小端网格数据。");
  const { xyz, uv, codes, indices, min, max } = mesh;
  const { world, version, world_from_camera, K, width, height } = info;
  const extras = {
    schema: "roadworld.visible-surface.v1",
    world,
    version,
    view_json_sha256: manifestDigest,
    jpeg_sha256: info.sha256["color.jpg"],
    axes: "camera origin; glTF XYZ = road YZX in metres",
    world_from_camera,
    K,
    width,
    height,
    purpose: "single observed side, visual only",
  };
  const buffers = [xyz, uv, codes, indices, jpeg];
  let bytes = 0;
  const bufferViews = buffers.map((buffer, i) => {
    const view = { buffer: 0, byteOffset: bytes, byteLength: buffer.byteLength };
    if (i < 4) view.target = i === 3 ? 34963 : 34962;
    bytes += buffer.byteLength;
    return view;
  });
  const doc = {
    asset: { version: "2.0", generator: "Roadworld", extras },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, name: "Visible surface" }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1, _SUPPORT: 2 }, indices: 3, material: 0 }] }],
    extensionsUsed: ["KHR_materials_unlit"],
    materials: [
      {
        extensions: { KHR_materials_unlit: {} },
        pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicFactor: 0, roughnessFactor: 1 },
      },
    ],
    textures: [{ sampler: 0, source: 0 }],
    samplers: [{ magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33071 }],
    images: [{ bufferView: 4, mimeType: "image/jpeg" }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: codes.length, type: "VEC3", min, max },
      { bufferView: 1, componentType: 5126, count: codes.length, type: "VEC2" },
      { bufferView: 2, componentType: 5126, count: codes.length, type: "SCALAR" },
      { bufferView: 3, componentType: 5125, count: indices.length, type: "SCALAR" },
    ],
    bufferViews,
    buffers: [{ byteLength: bytes }],
  };
  const json = new TextEncoder().encode(JSON.stringify(doc));
  const tail = new Uint8Array(-bytes & 3),
    space = new Uint8Array(-json.byteLength & 3).fill(32);
  const js = json.byteLength + space.byteLength;
  const bin = bytes + tail.byteLength;
  return new Blob(
    [
      Uint32Array.of(0x46546c67, 2, 28 + js + bin, js, 0x4e4f534a),
      json,
      space,
      Uint32Array.of(bin, 0x004e4942),
      ...buffers,
      tail,
    ],
    { type: "model/gltf-binary" },
  );
}
