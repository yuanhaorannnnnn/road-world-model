// A study has many independent trajectories. Keep them compressed until the
// reader selects a cell. Only the original ZIP bytes are ever downloaded.
async function readStudy() {
  const field = document.getElementById("evidence");
  const hash = field.dataset.sha256;
  const bytes = decodeRecord(field.textContent);
  field.remove();
  const mb = 1024 ** 2;
  const decoder = new TextDecoder("utf-8", { fatal: true });
  const json = (data) => JSON.parse(decoder.decode(data));
  const fail = () => {
    throw new Error("记录不完整或与摘要不符，请重新导出。");
  };
  if (bytes.length > 96 * mb) fail();
  async function check(data, expected) {
    if (!crypto.subtle) return;
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
    if (Array.from(digest, (n) => n.toString(16).padStart(2, "0")).join("") !== expected) fail();
  }
  await check(bytes, hash);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  const files = new Map();
  let at = 0,
    total = 0;
  while (view.getUint32(at, true) === 0x04034b50) {
    const flags = view.getUint16(at + 6, true);
    const format = view.getUint16(at + 8, true);
    const length = view.getUint32(at + 18, true);
    const size = view.getUint32(at + 22, true);
    const n = view.getUint16(at + 26, true);
    const start = at + 30 + n + view.getUint16(at + 28, true);
    const name = decoder.decode(bytes.subarray(at + 30, at + 30 + n));
    total += size;
    if (
      flags ||
      ![0, 8].includes(format) ||
      (!format && length !== size) ||
      total > 256 * mb ||
      start + length > bytes.length ||
      files.size >= 2048 ||
      files.has(name) ||
      !/^[a-z0-9.-]+$/.test(name)
    )
      fail();
    files.set(name, { compressed: format === 8, size, raw: bytes.subarray(start, start + length) });
    at = start + length;
  }
  if (view.getUint32(at, true) !== 0x02014b50 || files.get("study.json")?.compressed !== false) fail();
  const doc = json(files.get("study.json").raw);
  if (
    doc.schema !== "roadworld.study.v1" ||
    Object.keys(doc.sha256).length + 1 !== files.size ||
    !doc.worlds.length ||
    !doc.columns.length
  )
    fail();
  for (const name of Object.keys(doc.sha256)) if (!files.has(name)) fail();

  async function file(name) {
    const part = files.get(name);
    if (!part || !doc.sha256[name]) fail();
    let data = part.raw;
    if (part.compressed) {
      let decompress;
      try {
        decompress = new DecompressionStream("deflate-raw");
      } catch {
        throw new Error("浏览器无法解压轨迹。可以查阅结果表或下载 ZIP。");
      }
      const reader = new Blob([part.raw]).stream().pipeThrough(decompress).getReader();
      data = new Uint8Array(part.size);
      let i = 0;
      while (true) {
        const next = await reader.read();
        if (next.done) break;
        if (i + next.value.length > part.size) {
          await reader.cancel();
          fail();
        }
        data.set(next.value, i);
        i += next.value.length;
      }
      if (i !== part.size) fail();
    }
    await check(data, doc.sha256[name]);
    return data;
  }
  async function shape(index) {
    const roles = ["ego", "npc", "mesh", "points"];
    const buffers = new Map();
    await Promise.all(
      roles.map(async (k, i) => {
        const data = await file((i > 1 ? "w" + index + "-" : "") + k + ".ply");
        buffers.set(k, data.byteLength === data.buffer.byteLength ? data.buffer : data.slice().buffer);
      }),
    );
    return (role) => buffers.get(role);
  }
  const columns = [];
  for (const [i, source] of doc.columns.entries()) {
    const [a, b, summary] = await Promise.all(
      ["run-1", "run-2", "summary"].map(async (name) => json(await file("c" + i + "-" + name + ".json"))),
    );
    const lookup = (plan) => new Map(plan.worlds.map((w) => [w.id, w]));
    const first = lookup(a),
      second = lookup(b),
      checks = new Map(summary.checks.map((x) => [x.world, x]));
    const rows = doc.worlds.map((w) => {
      const pair = [first.get(w.id), second.get(w.id)];
      const state = checks.get(w.id);
      if (
        !state ||
        pair.some(
          (x) =>
            x?.version !== w.version ||
            x.result?.version !== w.version ||
            x.result.world !== w.id ||
            doc.sha256["r-" + x.result.report_sha256 + ".json"] !== x.result.report_sha256,
        )
      )
        fail();
      return { state, passes: pair.map((x) => x.result) };
    });
    columns.push({ ...source, rows });
  }
  const filename = (row) => "r-" + row.report_sha256 + ".json";
  const give = (data, name, type = "application/json") => RW.save(new Blob([data], { type }), name);
  return {
    doc,
    columns,
    shape,
    hash,
    verified: Boolean(crypto.subtle),
    size: bytes.length,
    async record(row) {
      const report = json(await file(filename(row)));
      if (report.world !== row.world || report.version !== row.version) fail();
      return report;
    },
    archive: () => give(bytes, "roadworld-study.zip", "application/zip"),
    async saveRow(row) {
      give(await file(filename(row)), "report-" + row.report_sha256.slice(0, 12) + ".json");
    },
    async savePlan(i, pass) {
      give(
        await file("c" + i + "-run-" + (pass + 1) + ".json"),
        "roadworld-transfer-" + (i + 1) + "-" + (pass + 1) + ".json",
      );
    },
  };
}
