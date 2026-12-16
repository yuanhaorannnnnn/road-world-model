// The camera images stay on this device. Read only the bounded, stored ZIP
// created by tools/export_repair.py. Neither file paths nor scripts are used.
export const MAX_ARCHIVE = 256 * 1024 ** 2;
const decoder = new TextDecoder("utf-8", { fatal: true });
const integer = (n, limit = Number.MAX_SAFE_INTEGER) => Number.isSafeInteger(n) && n >= 0 && n <= limit;
const digestPattern = /^[0-9a-f]{64}$/;
const dataView = (bytes) => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
const bits = Uint8Array.from({ length: 256 }, (_, v) => v.toString(2).replaceAll("0", "").length);
const check = (ok, note = "复核包格式与导出工具不一致。") => {
  if (!ok) throw new Error(note);
};
const errorMessage = "记录与画面不匹配。请用未修改的复核包。";
const title = (v) => typeof v === "string" && v.length > 0 && v.length <= 180 && !/[\x00-\x1f]/.test(v);
const crcTable = Uint32Array.from({ length: 256 }, (_, i) => {
  let c = i;
  for (let j = 0; j < 8; j++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
function crc32(raw) {
  let crc = ~0;
  for (let i = 0; i < raw.length; i++) crc = (crc >>> 8) ^ crcTable[(crc ^ raw[i]) & 255];
  return ~crc >>> 0;
}
async function sha256(data) {
  check(globalThis.crypto?.subtle, "摘要核对需要本机回环地址或 HTTPS。");
  const bytes = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}
function filesFrom(raw) {
  check(
    raw instanceof Uint8Array && raw.length >= 22 && raw.length <= MAX_ARCHIVE,
    "请选择不超过 256 MiB 的 ZIP 复核包。",
  );
  const b = dataView(raw),
    e = raw.length - 22;
  check(b.getUint32(e, true) === 0x06054b50 && !b.getUint32(e + 4, true) && !b.getUint16(e + 20, true));
  const count = b.getUint16(e + 10, true),
    index = b.getUint32(e + 16, true);
  check(count >= 3 && count <= 194 && b.getUint16(e + 8, true) === count && index + b.getUint32(e + 12, true) === e);
  const files = new Map();
  let offset = 0,
    dir = index;
  for (let i = 0; i < count; i++) {
    check(dir + 46 <= e && b.getUint32(dir, true) === 0x02014b50 && b.getUint32(dir + 42, true) === offset);
    check(!b.getUint32(dir + 8, true) && !b.getUint32(dir + 30, true) && !b.getUint16(dir + 34, true));
    const n = b.getUint16(dir + 28, true),
      length = b.getUint32(dir + 20, true),
      crc = b.getUint32(dir + 16, true);
    check(n > 0 && n <= 48 && dir + 46 + n <= e && length === b.getUint32(dir + 24, true));
    const name = decoder.decode(raw.subarray(dir + 46, dir + 46 + n));
    check(/^(manifest\.json|atlas\.bin|v\d{3}\.(?:u8|bin|png))$/.test(name) && !files.has(name));
    const start = offset + 30 + n;
    check(start + length <= index && b.getUint32(offset, true) === 0x04034b50 && !b.getUint32(offset + 6, true));
    check(
      b.getUint32(offset + 14, true) === crc &&
        b.getUint32(offset + 18, true) === length &&
        b.getUint32(offset + 22, true) === length,
    );
    check(b.getUint32(offset + 26, true) === n && decoder.decode(raw.subarray(offset + 30, start)) === name);
    const data = raw.subarray(start, start + length);
    check(crc32(data) === crc, errorMessage);
    files.set(name, data);
    offset = start + length;
    dir += 46 + n;
  }
  check(offset === index && dir === e);
  return files;
}

function verifyScores(row, kind, limit) {
  const { counts: c, scores: s } = row;
  check(c && s && ["requested", "supported", "scored", "changed"].every((k) => integer(c[k], limit)));
  check(c.scored <= c.supported && c.supported <= c.requested && c.changed <= c.requested);
  if (kind === "static") {
    check(integer(c.static, c.requested) && integer(c.risk_pixels, c.requested) && c.scored <= c.static);
    check(
      c.unscored_support === c.supported - c.scored &&
        c.unsupported === c.requested - c.supported &&
        s.projected?.pixels === c.scored &&
        s.repair_vs_shifted?.pixels === s.shifted_common?.pixels,
    );
  } else check(s.before?.pixels === c.scored);
  check(s.repair?.pixels === c.scored && s.shifted);
  for (const score of Object.values(s)) {
    const { pixels, absolute_error: loss, mae } = score;
    check(
      integer(pixels, c.requested) && integer(loss, pixels * 765) && mae === (pixels ? loss / (3 * pixels) : null),
      errorMessage,
    );
  }
}
function verifyViews(m, files) {
  const staticMode = m.kind === "static";
  const fields = staticMode
    ? ["input", "repair", "reference", "projected", "shifted"]
    : ["before", "repair", "reference", "shifted"];
  check(JSON.stringify(m.columns) === JSON.stringify(fields));
  check(typeof m.synthetic === "boolean" && typeof m.diagnostic === "boolean" && title(m.name));
  check(digestPattern.test(m.report_sha256) && digestPattern.test(m.version));
  check(Array.isArray(m.views) && m.views.length && m.views.length <= 64);
  const names = new Set();
  const get = (name) => {
    check(files.has(name) && !names.has(name));
    names.add(name);
    return files.get(name);
  };
  let size = 0;
  for (const v of m.views) {
    const { width: w, height: h } = v;
    check(
      integer(w, 2048) &&
        integer(h, 2048) &&
        w > 0 &&
        h > 0 &&
        integer(v.index, 999) &&
        title(v.frame) &&
        title(v.camera_id),
    );
    verifyScores(v, m.kind, w * h);
    size += w * h;
    const id = "v" + String(v.index).padStart(3, "0");
    check(v.image === id + ".png" && v.plane === id + ".u8");
    const image = dataView(get(v.image));
    check(
      image.byteLength >= 33 &&
        image.getUint32(0) === 0x89504e47 &&
        image.getUint32(4) === 0x0d0a1a0a &&
        image.getUint32(12) === 0x49484452 &&
        image.getUint32(16) === w * fields.length &&
        image.getUint32(20) === h &&
        image.getUint16(24) === 0x0802,
      errorMessage,
    );
    const plane = get(v.plane);
    check(plane.byteLength === 4 * w * h);
    if (staticMode) {
      check(v.details === id + ".bin" && Array.isArray(v.donors) && v.donors.length > 0 && v.donors.length <= 8);
      for (const d of v.donors) check(title(d.frame) && title(d.camera_id) && digestPattern.test(d.image_sha256));
      verifyStatic(v, plane, dataView(get(v.details)));
    }
  }
  if (!staticMode) {
    check(m.atlas?.file === "atlas.bin" && Array.isArray(m.atlas.views));
    const data = dataView(get(m.atlas.file));
    check(integer(m.atlas.changed, 2000000) && data.byteLength === 76 * m.atlas.changed);
    let start = 0;
    for (const v of m.atlas.views) {
      check(
        v.offset === start &&
          title(v.frame) &&
          title(v.camera_id) &&
          integer(v.width, 4096) &&
          integer(v.height, 4096) &&
          v.width > 0 &&
          v.height > 0,
      );
      start += v.width * v.height;
    }
    for (let n = 0; n < data.byteLength; n += 76) {
      check(data.getUint32(n, true) < start && data.getUint8(n + 10) <= 1 && data.getUint8(n + 11) <= 8);
      let sum = 0;
      for (let j = 0; j < 8; j++) {
        const i = data.getInt32(n + 12 + j * 8, true),
          w = data.getFloat32(n + 16 + j * 8, true);
        check(i >= -1 && i < start && w >= 0 && w <= 1 && (i !== -1 || w === 0));
        sum += w;
      }
      check(Math.abs(sum - 1) < 1e-5, errorMessage);
    }
  }
  check(names.size === files.size);
  verifyScores(m, m.kind, size);
  for (const [k, v] of Object.entries(m.counts))
    check(integer(v) && m.views.reduce((n, row) => n + row.counts[k], 0) === v, errorMessage);
  for (const [k, s] of Object.entries(m.scores))
    for (const part of ["pixels", "absolute_error"])
      check(m.views.reduce((n, v) => n + v.scores[k][part], 0) === s[part], errorMessage);
}

function verifyStatic(row, plane, data) {
  const n = row.counts.requested,
    mask = (1 << row.donors.length) - 1;
  let next = 32 * n,
    last = -1,
    selected = 0;
  for (let p = 0; p < plane.length; p += 4) {
    check(plane[p] <= 3 && plane[p + 1] <= 31 && plane[p + 2] <= 8);
    if (plane[p]) selected++;
  }
  check(selected === n && next <= data.byteLength);
  for (let pos = 0; pos < 32 * n; pos += 32) {
    const i = data.getUint32(pos, true),
      flags = data.getUint8(pos + 6);
    check(i > last && i < plane.length / 4 && data.getUint32(pos + 28, true) === next, errorMessage);
    last = i;
    check(plane[i * 4] === (flags ? (data.getUint8(pos + 7) === 1 ? 2 : 3) : 1) && bits[flags] === plane[i * 4 + 2]);
    for (const d of [pos + 4, pos + 8]) {
      const code = data.getUint8(d),
        slots = data.getUint8(d + 2);
      check(code <= 2 && slots <= mask && !!slots === (code === 0) && !(data.getUint8(d + 1) & ~slots));
      let sum = 0;
      for (let j = 0; j < bits[slots]; j++) {
        check(next + 16 <= data.byteLength);
        const w = data.getFloat32(next + 8, true);
        check(
          Number.isFinite(data.getFloat32(next, true)) &&
            Number.isFinite(data.getFloat32(next + 4, true)) &&
            Number.isFinite(data.getFloat32(next + 12, true)) &&
            w >= 0 &&
            w <= 1,
          errorMessage,
        );
        sum += w;
        next += 16;
      }
      if (slots) check(Math.abs(sum - 1) < 1e-5, errorMessage);
    }
  }
  check(next === data.byteLength);
}

export async function archive(raw) {
  const files = filesFrom(raw),
    bytes = files.get("manifest.json");
  check(bytes?.length <= 4 * 1024 ** 2);
  const meta = JSON.parse(decoder.decode(bytes));
  files.delete("manifest.json");
  check(
    meta?.schema === "roadworld.repair-archive.v1" && ["static", "actor"].includes(meta.kind),
    "请选择由修复工具导出的复核 ZIP。",
  );
  check(Object.keys(meta.files).length === files.size);
  for (const [name, data] of files) {
    const expected = meta.files[name];
    check(expected?.bytes === data.length && (await sha256(data)) === expected.sha256, errorMessage);
  }
  verifyViews(meta, files);
  return { meta, files, hash: await sha256(raw) };
}

export function pixelInfo(view, files, flat, shifted = false) {
  const plane = files.get(view.plane);
  check(integer(flat, view.width * view.height - 1));
  const [state, flags, num, ctx] = plane.subarray(flat * 4, flat * 4 + 4);
  if (!view.details) return { valid: !!state, foreground: !!flags, changed: !!num, coverage: ctx / 255 };
  if (!state) return { state };
  const data = dataView(files.get(view.details));
  let l = 0,
    r = view.counts.requested;
  while (l < r) {
    const i = (l + r) >> 1;
    if (data.getUint32(i * 32, true) < flat) l = i + 1;
    else r = i;
  }
  const base = l * 32,
    d = base + (shifted ? 8 : 4);
  check(data.getUint32(base, true) === flat, errorMessage);
  const reason = data.getUint8(d),
    slots = data.getUint8(d + 2),
    interp = data.getUint8(d + 1);
  const context = shifted ? data.getUint8(base + 11) : ctx;
  let next = data.getUint32(base + 28, true) + (shifted ? 16 * bits[data.getUint8(base + 6)] : 0);
  const sources = [];
  for (const [j, v] of view.donors.entries()) {
    if (!(slots & (1 << j))) continue;
    sources.push({
      ...v,
      u: data.getFloat32(next, true),
      v: data.getFloat32(next + 4, true),
      weight: data.getFloat32(next + 8, true),
      dz: data.getFloat32(next + 12, true),
      interpolated: !!(interp & (1 << j)),
      context: !!(context & (1 << j)),
    });
    next += 16;
  }
  return {
    state,
    flags,
    reason,
    sources,
    layer: data.getUint8(base + 7),
    z: data.getFloat32(base + 12, true),
    spread: data.getFloat32(base + 16, true),
  };
}

// These are training crops, never held-out image coordinates.
export function atlasInfo({ meta, files }, i) {
  const a = meta.atlas;
  if (!a || !integer(i, a.changed - 1)) return null;
  const row = dataView(files.get(a.file)),
    p = i * 76;
  function locate(flat) {
    const v = a.views.findLast((v) => v.offset <= flat);
    return { ...v, x: (flat - v.offset) % v.width, y: Math.floor((flat - v.offset) / v.width) };
  }
  const sources = [];
  for (let n = 0; n < 8; n++) {
    const key = row.getInt32(p + 12 + n * 8, true),
      weight = row.getFloat32(p + 16 + n * 8, true);
    if (key >= 0 && weight > 0) sources.push({ ...locate(key), weight });
  }
  const rgb = (x) => Array.from({ length: 3 }, (_, k) => row.getUint8(p + x + k));
  return {
    target: locate(row.getUint32(p, true)),
    before: rgb(4),
    after: rgb(7),
    agree: !!row.getUint8(p + 10),
    sources,
  };
}

export function verifyPixels(meta, v, plane, pixels) {
  const width = v.width,
    h = v.height,
    stride = width * meta.columns.length * 4,
    object = meta.kind === "actor";
  check(pixels.length === stride * h);
  let count = 0,
    before = 0,
    after = 0,
    support = 0;
  for (let i = 0; i < width * h; i++) {
    const j = Math.floor(i / width) * stride + (i % width) * 4;
    const state = plane[i * 4];
    if (object) check(state <= 1 && plane[i * 4 + 1] <= 1 && plane[i * 4 + 2] <= 1);
    if (object ? state : state >= 2) support++;
    if (!(object ? state && plane[i * 4 + 1] : state === 2)) continue;
    count++;
    for (let c = 0; c < 3; c++) {
      const ref = pixels[j + 8 * width + c];
      before += Math.abs(ref - pixels[j + (object ? 0 : 12 * width) + c]);
      after += Math.abs(ref - pixels[j + 4 * width + c]);
    }
  }
  check(
    count === v.counts.scored &&
      support === v.counts.supported &&
      after === v.scores.repair.absolute_error &&
      before === (object ? v.scores.before : v.scores.projected).absolute_error,
    errorMessage,
  );
  return count;
}
