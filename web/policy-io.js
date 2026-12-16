// The original inputs stay compressed. No code, URLs or providers are
// resolved from the record. The offline CLI also checks physics and timing.
RW.openPolicy = async function (raw, signature) {
  const assert = (ok) => {
    if (!ok) throw new Error("控制器记录不完整或内容已变化。请检查原始 ZIP。");
  };
  const check = async (bytes, expected) => {
    if (!crypto.subtle) return;
    const sum = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    assert(Array.from(sum, (n) => n.toString(16).padStart(2, "0")).join("") === expected);
  };
  assert(raw.length <= 96 * 1024 ** 2);
  if (signature !== null) await check(raw, signature);
  const files = storedEntries(raw);
  function load(name, max) {
    const bytes = files.get(name);
    assert(bytes && bytes.byteLength <= max);
    return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  }
  const index = load("index.json", 65536);
  assert(index.schema === "roadworld.controller-check.v1" && files.size === 4);
  for (const key of ["policy.json", "pictures.bin", "inputs.zip"]) {
    assert(files.has(key));
    await check(files.get(key), index.sha256[key]);
  }
  const report = load("policy.json", 8 * 1024 ** 2);
  assert(report.schema === index.schema);
  return { files, index, report };
};
