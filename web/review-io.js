// The exporter writes ordinary ZIP archives. Parse only the local headers
// from this controlled format. Embedded PNGs are already compressed, so the
// offline UI can show them without expanding the depth and ID planes.
function storedEntries(bytes, nested = false) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  const files = new Map();
  const names = new Set();
  let at = 0;
  while (view.getUint32(at, true) === 0x04034b50) {
    const flags = view.getUint16(at + 6, true);
    const encoding = view.getUint16(at + 8, true);
    const size = view.getUint32(at + 18, true);
    const length = view.getUint16(at + 26, true);
    const start = at + 30 + length + view.getUint16(at + 28, true);
    const name = new TextDecoder().decode(bytes.subarray(at + 30, at + 30 + length));
    if (
      flags ||
      (encoding !== 0 && !(nested && encoding === 8)) ||
      !/^[a-z0-9.-]+$/.test(name) ||
      names.has(name) ||
      names.size >= 15 ||
      start + size > bytes.length
    )
      throw new Error("记录中的文件结构与导出格式不一致。");
    names.add(name);
    if (!encoding || name === "first.u8" || name === "second.u8") files.set(name, bytes.subarray(start, start + size));
    at = start + size;
  }
  if (view.getUint32(at, true) !== 0x02014b50) throw new Error("数据包不完整。");
  return files;
}

async function reviewData() {
  const field = document.getElementById("evidence");
  const base64 = field.textContent;
  const hash = field.dataset.sha256;
  field.remove();
  return openRecord(decodeRecord(base64), hash);
}

function decodeRecord(base64) {
  return Uint8Array.fromBase64
    ? Uint8Array.fromBase64(base64)
    : (() => {
        const str = atob(base64);
        const result = new Uint8Array(str.length);
        for (let i = 0; i < str.length; i++) result[i] = str.charCodeAt(i);
        return result;
      })();
}

async function openRecord(raw, hash) {
  if (raw.length > 96 * 1024 ** 2) throw new Error("离线数据包超过 96 MiB。");
  async function check(bytes, expected) {
    if (!crypto.subtle) return;
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    if (Array.from(digest, (n) => n.toString(16).padStart(2, "0")).join("") !== expected)
      throw new Error("数据摘要不符。请改用原始导出文件。");
  }
  if (hash !== null) await check(raw, hash);
  const files = storedEntries(raw);
  const json = (entries, name) => JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(entries.get(name)));
  const index = json(files, "index.json");
  if (index.schema !== "roadworld.review.v1" || Object.keys(index.sha256).length + 1 !== files.size)
    throw new Error("无法识别离线报告的版本。");
  for (const [name, digest] of Object.entries(index.sha256)) {
    if (!files.has(name)) throw new Error("缺少文件 " + name);
    await check(files.get(name), digest);
  }
  const report = json(files, "comparison.json");
  const pair = storedEntries(files.get("pair.zip"), true);
  const camera = json(pair, "pair.json");
  const alignment = files.has("alignment.json") ? json(files, "alignment.json") : null;
  const exposures = files.has("cameras.json") ? json(files, "cameras.json") : alignment?.frames;
  const crossings = files.has("crossings.json") ? json(files, "crossings.json") : null;
  if (
    camera.schema !== "roadworld.paired-view.v1" ||
    report.schema !== "roadworld.comparison.v1" ||
    report.kind !== index.kind ||
    report.kind !== camera.kind ||
    [report, camera, alignment, crossings]
      .filter(Boolean)
      .some((d) => d.version !== index.version || d.world !== index.world) ||
    camera.samples.length !== 2 ||
    camera.samples.some((s) => {
      const f = report.runs[s.case].frames[camera.frame];
      return (
        !f ||
        f.t !== camera.time_s ||
        f.gap !== s.gap ||
        f.speed !== s.speed ||
        ["ego", "npc"].some((role) => f[role].some((v, i) => v !== s[role][i]))
      );
    })
  )
    throw new Error("同机位采样与报告的世界、时间或姿态不一致。");
  const runs = camera.samples.map((sample) => report.runs[sample.case]);
  if (runs[0].frames.length !== runs[1].frames.length || runs[0].frames.some((f, i) => f.t !== runs[1].frames[i].t))
    throw new Error("两组轨迹没有相同的物理采样时刻。");
  const slug = (index.world + "-" + report.kind + "-" + camera.frame).replace(/[^a-zA-Z0-9._-]/g, "_");
  function save(name) {
    const a = document.createElement("a");
    a.download = slug + "-" + (name || "review.zip");
    const type = name?.endsWith(".json") ? "application/json" : "application/zip";
    a.href = URL.createObjectURL(new Blob([name ? files.get(name) : raw], { type }));
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 15000);
  }
  async function loadPictures() {
    await Promise.all(
      ["first", "second"].map(async (stem) => {
        const name = stem + ".png";
        const image = document.getElementById(stem);
        if (!pair.has(name)) throw new Error("缺少静帧。");
        await check(pair.get(name), camera.sha256[name]);
        image.src = URL.createObjectURL(new Blob([pair.get(name)], { type: "image/png" }));
        await image.decode();
        if (image.naturalWidth !== camera.width || image.naturalHeight !== camera.height)
          throw new Error("画面尺寸与相机记录不一致。");
      }),
    );
  }
  function readGeometry(name) {
    const ply = files.get(name + ".ply");
    if (!ply) throw new Error("报告中没有对应的空间数据。");
    return ply.slice().buffer;
  }
  async function masks() {
    let decoder;
    try {
      decoder = () => new DecompressionStream("deflate-raw");
      decoder();
    } catch {
      return null;
    }
    const n = camera.width * camera.height;
    if (n > 1920 * 8192) throw new Error("画面尺寸超出范围。");
    return Promise.all(
      ["first.u8", "second.u8"].map(async (name) => {
        const buffer = new Uint8Array(n);
        const reader = new Blob([pair.get(name)]).stream().pipeThrough(decoder()).getReader();
        let i = 0;
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          if (i + value.length > n) {
            await reader.cancel();
            throw new Error("车辆标签超出图像范围。");
          }
          buffer.set(value, i);
          i += value.length;
        }
        if (i !== n) throw new Error("车辆标签数量错误。");
        await check(buffer, camera.sha256[name]);
        return buffer;
      }),
    );
  }
  return {
    index,
    report,
    camera,
    alignment,
    exposures,
    crossings,
    runs,
    readGeometry,
    masks,
    save,
    loadPictures,
    hash,
    checked: Boolean(crypto.subtle),
    size: raw.length,
  };
}
