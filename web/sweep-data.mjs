export const categories = [
  "未覆盖",
  "表面渲染",
  "标定投影",
  "天空方向",
  "扩展估计",
  "多视图估色",
  "高斯补色",
  "图像插值",
  "车辆网格",
  "高斯渲染",
];
export const palette = [
  "#162338",
  "#3478d8",
  "#28b8af",
  "#93cafa",
  "#be8fdd",
  "#ecbc57",
  "#eb7d8a",
  "#ed9d55",
  "#e9eef5",
  "#6a8fe9",
];
export const changes = ["保留原图", "邻域插值", "天空延展"];
export const voids = ["#7289a4", "#ef795a", "#ffe681", "#35cfbf", "#dce5f1"];
export const digest = async (raw) =>
  Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", raw)), (v) => v.toString(16).padStart(2, "0")).join(
    "",
  );
export const offset = (x) => (x === 0 ? "中心" : (x > 0 ? "左 " : "右 ") + Number(Math.abs(x).toFixed(2)) + " m");
export const pc = (n, total) => (total ? ((100 * n) / total).toFixed(1) + "%" : "—");
export function positions(length, radius) {
  if (![5, 9].includes(length) || !Number.isFinite(radius) || radius <= 0 || radius > 12)
    throw new Error("请检查扫描参数。");
  return Array.from({ length }, (_, i) => radius * (1 - (i * 2) / (length - 1)));
}
export function order(n) {
  const half = Math.floor(n / 2);
  return Array.from({ length: n }, (_, i) => half + (i % 2 ? 1 : -1) * Math.ceil(i / 2));
}
export function verify(a, b) {
  for (const k of [
    "world",
    "version",
    "renderer",
    "source_pose",
    "K",
    "width",
    "height",
    "sample_time_s",
    "code_sha256",
  ])
    if (JSON.stringify(a[k]) !== JSON.stringify(b[k])) throw new Error("机位基准或渲染版本已改变。");
  if (a.branch?.state_sha256 !== b.branch?.state_sha256) throw new Error("分支的物理状态已改变。");
}
export function readPlanes(files, info) {
  const n = info.width * info.height;
  function read(name) {
    const raw = files[name];
    if (!raw || raw.length !== n) throw new Error("像素图层大小不一致。");
    return raw;
  }
  const source = read("sources.u8"),
    change = read("completion.u8"),
    support = read("support.u8");
  const floats = files["depth.f32"],
    ids = files["actors.u16"];
  if (floats.length !== 4 * n || ids.length !== 2 * n) throw new Error("深度或车辆标识缺失。");
  const d = new DataView(floats.buffer, floats.byteOffset, floats.byteLength),
    a = new DataView(ids.buffer, ids.byteOffset, ids.byteLength);
  const depth = new Float32Array(n),
    actors = new Uint16Array(n);
  let covered = 0,
    blank = 0,
    nocover = 0;
  for (let i = 0; i < n; i++) {
    depth[i] = d.getFloat32(4 * i, true);
    actors[i] = a.getUint16(2 * i, true);
    if (
      source[i] >= categories.length ||
      change[i] >= changes.length ||
      (change[i] && source[i]) ||
      !!actors[i] !== (source[i] === 8)
    )
      throw new Error("像素来源与车辆不匹配。");
    covered += change[i] > 0;
    blank += source[i] === 0 && !change[i];
    nocover += !actors[i] && !Number.isFinite(depth[i]);
  }
  const stats = info.stats;
  if (covered !== stats.display_inferred || blank !== stats.left_blank || nocover !== stats.no_background_depth)
    throw new Error("像素总数与图层不一致。");
  const blend = files["blend.u8"] && read("blend.u8"),
    fill = files["fill.u8"] && read("fill.u8");
  if (!!blend !== !!fill || blend?.some((x, i) => x + fill[i] > 255)) throw new Error("外观混合权重无效。");
  return { source, change, support, depth, actors, blend, fill };
}
export async function load(raw, unzip, world, at, seed) {
  const files = unzip(raw),
    info = JSON.parse(new TextDecoder().decode(files["frame.json"]));
  if (
    info.schema !== "roadworld.sweep-view.v1" ||
    info.world !== world.id ||
    info.version !== world.version ||
    info.left_m !== at
  )
    throw new Error("返回的机位或道路版本不同。");
  if (seed) verify(seed, info);
  await Promise.all(
    Object.entries(info.sha256).map(async ([key, want]) => {
      if (!files[key] || (await digest(files[key])) !== want) throw new Error("图层摘要不一致。");
    }),
  );
  const planes = readPlanes(files, info);
  const image = async (name) => {
    const img = await createImageBitmap(new Blob([files[name + ".png"]], { type: "image/png" }));
    if (img.width !== info.width || img.height !== info.height) {
      img.close();
      throw new Error("图像尺寸不匹配。");
    }
    return img;
  };
  const original = await image("original");
  try {
    const display = await image("display");
    return {
      raw,
      info,
      original,
      display,
      ...planes,
      close: () => {
        original.close();
        display.close();
      },
    };
  } catch (e) {
    original.close();
    throw e;
  }
}
export async function pack(frames, zip) {
  const files = {},
    index = { schema: "roadworld.sweep.v1", world: frames[0].info.world, version: frames[0].info.version, frames: [] };
  for (const frame of frames) {
    verify(frames[0].info, frame.info);
    const file = "position-" + index.frames.length + ".zip";
    files[file] = frame.raw;
    index.frames.push({ file, sha256: await digest(frame.raw), left_m: frame.info.left_m, stats: frame.info.stats });
  }
  files["sweep.json"] = new TextEncoder().encode(JSON.stringify(index, null, 2));
  return new Blob([zip(files, { level: 0 })], { type: "application/zip" });
}
