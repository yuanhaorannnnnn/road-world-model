// Camera coordinates refer to pixel centres. These projections are
// visual guides, independent of the server's inverse mesh intersections.
export const labels = new Map([
  ["ego_left", "本车道左线"],
  ["ego_right", "本车道右线"],
  ["outer_left", "左侧外边线"],
  ["outer_right", "右侧外边线"],
  ["centre", "中心线"],
]);
export const label = (key) => labels.get(key) ?? key;
export const groups = ["fit", "check"];
export const frameFields = ["size", "world_from_camera", "K", "distortion_k1_k2_p1_p2_k3", "image_sha256", "group"];
export const assert = (test, message) => {
  if (!test) throw new Error(message);
};
export function fieldKey(key) {
  return (
    typeof key === "string" &&
    key.trim() === key &&
    key.length > 0 &&
    [...key].length <= 64 &&
    !/[\u0000-\u001f\u007f-\u009f]/.test(key) &&
    !["__proto__", "constructor", "prototype"].includes(key)
  );
}
export function project(camera, point) {
  if (!point) return null;
  const { world_from_camera: p, K: k, distortion_k1_k2_p1_p2_k3: d } = camera;
  const v = point.map((x, i) => x - p[i][3]);
  const dot = (j) => v[0] * p[0][j] + v[1] * p[1][j] + v[2] * p[2][j];
  const z = dot(2);
  if (!(z > 0.01)) return null;
  const x = dot(0) / z,
    y = dot(1) / z;
  const r2 = x * x + y * y;
  const radial = 1 + r2 * (d[0] + r2 * (d[1] + r2 * d[4]));
  const u = k[0][0] * (x * radial + 2 * d[2] * x * y + d[3] * (r2 + 2 * x * x)) + k[0][2];
  const w = k[1][1] * (y * radial + 2 * d[3] * x * y + d[2] * (r2 + 2 * y * y)) + k[1][2];
  return Number.isFinite(u + w) && u >= 0 && u < camera.size[0] && w >= 0 && w < camera.size[1] ? [u, w] : null;
}
export function windowAt(size, width, height, zoom = 1, translation = [0, 0]) {
  const scale = zoom * Math.min(width / size[0], height / size[1]);
  const offset = size.map((n, i) => {
    const gap = ([width, height][i] - n * scale) * 0.5;
    return gap + Math.max(Math.min(gap, 0), Math.min(Math.max(-gap, 0), translation[i]));
  });
  const toScreen = (xy) => xy.map((n, i) => offset[i] + (n + 0.5) * scale);
  const toPixel = (xy) => xy.map((n, i) => (n - offset[i]) / scale - 0.5);
  const inside = (xy) => xy.every((n, i) => n >= offset[i] && n < offset[i] + size[i] * scale);
  return { scale, offset, toScreen, toPixel, inside };
}
export const count = (marks, group) =>
  Object.values(marks[group]).reduce((n, frame) => n + Object.values(frame).reduce((n, v) => n + v.length, 0), 0);
export const total = (marks) => count(marks, "fit") + count(marks, "check");
export function emptyMarks(info, order) {
  const doc = {
    schema: "roadworld.marks.v1",
    world: info.world,
    version: info.version,
    camera_sha256: info.camera_sha256,
    frames_sha256: {},
    fit: {},
    check: {},
  };
  if (info.rig_sha256) doc.rig_sha256 = info.rig_sha256;
  for (const name of order) {
    const c = info.frames[name];
    doc.frames_sha256[name] = c.image_sha256;
    doc[c.group][name] = {};
  }
  return doc;
}
function dictionary(x) {
  return x && typeof x === "object" && !Array.isArray(x);
}
export function loadMarks(raw, info, order) {
  const doc = emptyMarks(info, order);
  assert(
    raw?.schema === doc.schema && raw.world === doc.world && raw.version === doc.version,
    "标注和当前道路版本不符。",
  );
  assert(
    (raw.rig_sha256 ?? null) === (doc.rig_sha256 ?? null) &&
      (!Object.hasOwn(raw, "camera_sha256") || raw.camera_sha256 === doc.camera_sha256),
    "标定或分组已变化。",
  );
  assert(
    dictionary(raw.frames_sha256) && Object.keys(raw.frames_sha256).length === order.length,
    "图像数量与当前包不符。",
  );
  const edges = new Set();
  for (const group of groups) {
    assert(
      dictionary(raw[group]) && Object.keys(raw[group]).length === Object.keys(doc[group]).length,
      "拟合或留出组不符。",
    );
    for (const f of Object.keys(doc[group])) {
      const frame = raw[group][f],
        cam = info.frames[f];
      assert(dictionary(frame) && raw.frames_sha256[f] === cam.image_sha256, "标注缺少匹配的原图或分组。");
      const used = new Set();
      for (const [edge, pixels] of Object.entries(frame)) {
        assert(fieldKey(edge) && Array.isArray(pixels), "标线名称或像素格式不正确。");
        edges.add(edge);
        for (const uv of pixels) {
          assert(
            Array.isArray(uv) && uv.length === 2 && uv.every((v, i) => Number.isFinite(v) && v >= 0 && v < cam.size[i]),
            "标注超出原图。",
          );
          const key = uv.join(",");
          assert(!used.has(key), "同一帧不能使用重复点。");
          used.add(key);
        }
        doc[group][f][edge] = pixels;
      }
    }
  }
  assert(edges.size <= 12 && total(doc) <= 192, "本次超过 12 条标线或 192 个点。");
  if (typeof raw.observation_note === "string" && raw.observation_note.length <= 2048)
    doc.observation_note = raw.observation_note;
  return doc;
}
export function cameraRecords(info) {
  return Object.fromEntries(
    Object.entries(info.frames).map(([name, frame]) => [
      name,
      Object.fromEntries(frameFields.map((k) => [k, frame[k]])),
    ]),
  );
}
const hash = async (bytes) =>
  Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)), (n) => n.toString(16).padStart(2, "0")).join(
    "",
  );
export async function readKit(file, world, readEntries, progress = () => {}) {
  assert(crypto.subtle, "本机摘要检查不可用，请在回环地址中打开。");
  assert(file.size > 0 && file.size <= 96 * 1024 ** 2, "请选择不超过 96 MiB 的标注图像包。");
  const files = readEntries(new Uint8Array(await file.arrayBuffer()));
  assert(
    files.size === 2 && files.has("index.json") && files.has("photos.bin") && files.get("index.json").length <= 65536,
    "请选择 prepare_marks.py 生成的图像包。",
  );
  const info = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(files.get("index.json")));
  assert(
    info?.schema === "roadworld.mark-kit.v1" && info.world === world.id && info.version === world.version,
    "图像包和当前道路版本不符。",
  );
  assert(dictionary(info.frames) && /^[a-f\d]{64}$/.test(info.camera_sha256), "缺少相机记录。");
  const photos = files.get("photos.bin");
  assert((await hash(photos)) === info.photos_sha256, "图像包的内容已改变。");
  const order = Object.keys(info.frames).sort((a, b) => info.frames[a].start - info.frames[b].start);
  assert(
    order.length >= 2 &&
      order.length <= 24 &&
      groups.every((group) => order.some((k) => info.frames[k].group === group)),
    "需要分离的拟合和留出帧。",
  );
  const used = new Set(),
    blobs = new Map(),
    thumbs = new Map();
  let cursor = 0;
  for (const name of order) {
    progress(blobs.size, order.length);
    const c = info.frames[name];
    const { size, start, length, image_sha256, mime, group } = c;
    assert(
      fieldKey(name) &&
        groups.includes(group) &&
        Array.isArray(size) &&
        size.length === 2 &&
        size.every((v) => Number.isInteger(v) && v > 0 && v <= 16384) &&
        size[0] * size[1] <= 24e6,
      "原图名称、尺寸或分组无效。",
    );
    assert(
      start === cursor && Number.isInteger(length) && length > 0 && cursor + length <= photos.length,
      "原图数据不完整。",
    );
    const bytes = photos.subarray(cursor, cursor + length);
    const png = mime === "image/png" && bytes[0] === 137 && bytes[1] === 80 && bytes[2] === 78 && bytes[3] === 71;
    const jpeg = mime === "image/jpeg" && bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255;
    assert(
      (png || jpeg) && (await hash(bytes)) === image_sha256 && !used.has(image_sha256),
      "图片重复、已更改或格式不符。",
    );
    used.add(image_sha256);
    const blob = new Blob([bytes], { type: mime });
    // Decode one full frame at a time. Retain thumbnails and original bytes.
    const photo = await createImageBitmap(blob);
    try {
      assert(photo.width === size[0] && photo.height === size[1], "原图尺寸与相机记录不同。");
      const thumb = document.createElement("canvas");
      thumb.width = 152;
      thumb.height = 94;
      const scale = Math.min(thumb.width / photo.width, thumb.height / photo.height);
      thumb
        .getContext("2d")
        .drawImage(
          photo,
          (152 - scale * photo.width) / 2,
          (94 - scale * photo.height) / 2,
          scale * photo.width,
          scale * photo.height,
        );
      thumbs.set(name, thumb);
    } finally {
      photo.close();
    }
    blobs.set(name, blob);
    cursor += length;
  }
  assert(cursor === photos.length, "原图包包含未引用的内容。");
  return { info, order, blobs, thumbs, frames: cameraRecords(info), marks: emptyMarks(info, order) };
}
