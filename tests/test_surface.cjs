const { test } = require("node:test");
const assert = require("node:assert/strict");
const api = import("../web/preview/surface.mjs");
function fixture(width = 100, height = 60) {
  const n = width * height;
  return {
    info: {
      width,
      height,
      world: "test",
      version: "x",
      sha256: { "color.jpg": "a".repeat(64) },
      K: [
        [80, 0, 51.3],
        [0, 70, 29.1],
        [0, 0, 1],
      ],
      world_from_camera: [
        [0, 0, 1, 1e8],
        [-1, 0, 0, 300],
        [0, -1, 0, 17],
        [0, 0, 0, 1],
      ],
    },
    depth: new Float32Array(n).fill(12),
    support: new Uint8Array(n).fill(2),
    manifestDigest: "f".repeat(64),
    jpeg: new Uint8Array([255, 216, 5, 255, 217]),
  };
}
test("a plane continues through extreme corners, but not across an unsupported step", async () => {
  const { triangles } = await api;
  for (const [w, h] of [
    [100, 60],
    [100, 2],
    [2, 60],
    [2, 2],
  ]) {
    const frame = fixture(w, h);
    const count = 6 * (w - 1) * (h - 1);
    assert.equal(triangles(frame).length, count);
    for (let p = 0; p < w * h; p++) frame.depth[p] = 1 / ((p % w) * 0.07 + 0.03);
    assert.equal(triangles(frame).length, w > 2 ? count : 0);
  }
  const frame = fixture();
  for (let p = 0; p < 6000; p++) {
    frame.depth[p] = p % 100 < 50 ? 18 : 6;
    frame.support[p] = p % 100 < 24 ? 7 : 2;
  }
  const index = triangles(frame);
  assert.equal(index.length, 6 * 97 * 59);
  for (let i = 0; i < index.length; i += 3) {
    const group = Array.from(index.subarray(i, i + 3));
    for (const attr of ["support", "depth"]) assert.equal(new Set(group.map((id) => frame[attr][id])).size, 1);
  }
});
test("a missing corner cannot contribute a vertex or hide the opposite triangle", async () => {
  const { triangles, surface } = await api;
  for (let i = 0; i < 4; i++) {
    const frame = fixture(2, 2);
    frame.depth[i] = NaN;
    frame.support[i] = 0;
    assert.deepEqual(
      Array.from(triangles(frame)).sort(),
      [0, 1, 2, 3].filter((j) => j !== i),
    );
    frame.depth.fill(NaN);
    frame.support.fill(0);
    assert.throws(() => surface(frame));
  }
});
test("GLB uses the original texture, camera-local position precision and aligned chunks", async () => {
  const { surface, packSurface } = await api;
  const frame = fixture(6, 4),
    mesh = surface(frame);
  assert.equal(mesh.codes.length, 24);
  assert.equal(mesh.indices.length, 90);
  assert.deepEqual(
    Array.from(mesh.xyz.slice(0, 3)),
    [(12 * (51.3 - 0.5)) / 80, (12 * (29.1 - 0.5)) / 70, 12].map(Math.fround),
  );
  const data = Buffer.from(await packSurface(mesh, frame).arrayBuffer());
  assert.equal(data.readUInt32LE(0), 0x46546c67);
  assert.equal(data.readUInt32LE(8), data.length);
  const size = data.readUInt32LE(12);
  assert.equal(size % 4, 0);
  const doc = JSON.parse(data.subarray(20, 20 + size));
  assert.equal(doc.accessors[3].count, 90);
  assert.equal(doc.asset.extras.world_from_camera[0][3], 1e8);
  const image = doc.bufferViews[4],
    start = 28 + size + image.byteOffset;
  assert.deepEqual(data.subarray(start, start + image.byteLength), Buffer.from(frame.jpeg));
  assert.equal(data.length % 4, 0);
});
test("a background miss distinguishes a nearby point from an exact hit", async () => {
  const { readPick } = await import("../web/preview/observation-data.mjs");
  const depth = new Float32Array([3, 4, NaN, 9]),
    rgba = new Uint8Array(3 * 3 * 4);
  const pick = (radius, limit = 6) => readPick(rgba, 3, 1, 1, 2, 2, radius, depth, limit);
  assert.equal(pick(1), null);
  rgba[4 * 3] = 2;
  rgba[4 * 5] = 1;
  rgba[4 * 4] = 3;
  assert.deepEqual(pick(1), { id: 0, offset: 0.5 });
  assert.equal(pick(0.45), null);
  assert.equal(pick(2, 2), null);
  rgba[4 * 4] = 4;
  assert.deepEqual(pick(2), { id: 0, offset: 0.5 });
  assert.deepEqual(pick(2, 10), { id: 3, offset: 0 });
});
