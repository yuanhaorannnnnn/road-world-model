const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFile } = require("node:fs/promises");
const { join } = require("node:path");
const source = (key) => readFile(join(__dirname, "../web/repair-samples", key + ".zip"));
if (!globalThis.crypto) globalThis.crypto = require("node:crypto").webcrypto;

test("Static example is synthetic. Source coordinates exist only for supported pixels", async () => {
  const { archive, pixelInfo } = await import("../web/repair-data.mjs");
  const { meta, files } = await archive(await source("bridge"));
  assert.ok(meta.synthetic && !meta.diagnostic);
  assert.equal(meta.kind, "static");
  assert.equal(meta.views.length, 2);
  for (const v of meta.views) {
    const plane = files.get(v.plane);
    let inside = 0,
      empty = 0,
      hasOther = false;
    for (let i = 0; i < v.width * v.height; i++) {
      const state = plane[i * 4];
      if (!state) continue;
      const p = pixelInfo(v, files, i);
      if (state === 1) {
        empty++;
        assert.equal(p.sources.length, 0);
        continue;
      }
      inside++;
      assert.equal(p.sources.length, plane[4 * i + 2]);
      assert.ok(Math.abs(p.sources.reduce((n, s) => n + s.weight, 0) - 1) < 1e-5);
      if (!hasOther && JSON.stringify(p.sources) !== JSON.stringify(pixelInfo(v, files, i, true).sources))
        hasOther = true;
    }
    assert.equal(inside, v.counts.supported);
    assert.equal(empty, v.counts.unsupported);
    assert.ok(hasOther);
    assert.throws(() => pixelInfo(v, files, -1));
    assert.throws(() => pixelInfo(v, files, v.width * v.height));
  }
});
test("Vehicle atlas evidence stays separate from held-out image coordinates", async () => {
  const { archive, atlasInfo, pixelInfo } = await import("../web/repair-data.mjs");
  const r = await archive(await source("vehicle"));
  const { meta, files } = r;
  assert.equal(meta.kind, "actor");
  assert.ok(meta.synthetic && !meta.diagnostic);
  const first = atlasInfo(r, 0),
    last = atlasInfo(r, meta.atlas.changed - 1);
  assert.equal(atlasInfo(r, meta.atlas.changed), null);
  for (const p of [first, last]) {
    assert.notDeepEqual(p.before, p.after);
    assert.ok(p.sources.length > 0);
    assert.ok(Math.abs(p.sources.reduce((n, s) => n + s.weight, 0) - 1) < 1e-5);
    for (const s of p.sources) assert.ok(s.x >= 0 && s.y >= 0 && s.x < s.width && s.y < s.height);
  }
  const view = meta.views[0],
    plane = files.get(view.plane);
  const at = plane.findIndex((n, i) => n === 1 && i % 4 === 2);
  assert.ok(at > 0);
  const p = pixelInfo(view, files, Math.floor(at / 4));
  assert.ok(p.changed && !p.sources);
});
test("Truncation, unexpected file names, altered data and inconsistent RGB totals are rejected", async () => {
  const { archive, verifyPixels } = await import("../web/repair-data.mjs");
  const raw = await source("vehicle");
  await assert.rejects(archive(raw.subarray(0, raw.length - 8)));
  const wrong = Buffer.from(raw);
  wrong[wrong.indexOf("manifest.json")] = 47;
  await assert.rejects(archive(wrong));
  raw[raw.length >> 1] ^= 1;
  await assert.rejects(archive(raw));
  const meta = { kind: "actor", columns: ["before", "repair", "reference", "shifted"] };
  const v = {
    width: 1,
    height: 1,
    counts: { scored: 1, supported: 1 },
    scores: { before: { absolute_error: 30 }, repair: { absolute_error: 3 } },
  };
  const plane = new Uint8Array([1, 1, 1, 255]);
  const pixels = new Uint8Array([0, 0, 0, 255, 9, 9, 9, 255, 10, 10, 10, 255, 0, 0, 0, 255]);
  assert.equal(verifyPixels(meta, v, plane, pixels), 1);
  pixels[5]++;
  assert.throws(() => verifyPixels(meta, v, plane, pixels));
});
