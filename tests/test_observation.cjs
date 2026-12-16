const { test } = require("node:test");
const assert = require("node:assert/strict");
const cloud = import("../web/preview/observation-data.mjs");
function sample() {
  const info = {
    width: 4,
    height: 2,
    counts: [1, 1, 1, 1, 0, 1, 1, 1, 1],
    K: [
      [4, 0.5, 1.5],
      [0, 5, 0.5],
      [0, 0, 1],
    ],
    world_from_camera: [
      [0, 0, 1, 20],
      [-1, 0, 0, 4],
      [0, -1, 0, 2],
      [0, 0, 0, 1],
    ],
  };
  const frame = {
    info,
    manifestDigest: "a".repeat(64),
    depth: new Float32Array([NaN, 5, 4, NaN, 8, 3, 2, NaN]),
    support: new Uint8Array([0, 1, 2, 3, 5, 6, 7, 8]),
    additional: new Uint16Array([0, 0, 4, 0, 0, 0, 2, 0]),
  };
  const rgba = Uint8Array.from({ length: 32 }, (_, i) => i + 8);
  return { frame, rgba };
}
test("backprojection preserves optical Z, rotation and native pixel identities despite missing depths", async () => {
  const { samples, packPLY } = await cloud;
  const { frame, rgba } = sample();
  const points = samples(frame, rgba);
  assert.equal(points.count, 5);
  assert.deepEqual([...points.pixels], [1, 2, 4, 5, 6]);
  assert.deepEqual([...points.positions.slice(0, 6)], [25, 4, 2, 24, 3, 2]);
  assert.ok(Math.abs(points.positions[7] - 6.2) < 1e-6);
  assert.ok(Math.abs(points.positions[8] - 0.4) < 1e-6);
  assert.deepEqual([...points.colors.slice(0, 3)], [12, 13, 14]);
  const file = await packPLY(points, frame).arrayBuffer();
  const index = Buffer.from(file).indexOf("end_header\n") + "end_header\n".length;
  const row = new DataView(file, index);
  assert.equal(row.byteLength, 5 * 28);
  assert.equal(row.getUint16(15, true), 1);
  assert.equal(row.getUint8(19), 1);
  assert.equal(row.getFloat32(20, true), 5);
  assert.equal(row.getUint8(24), 255);
  assert.equal(row.getUint16(28 + 26, true), 4);
  assert.equal(row.getUint16(56 + 17, true), 1);
  assert.equal(row.getUint8(112 + 19), 7);
});
test("an inconsistent frame cannot silently produce a plausible point cloud", async () => {
  const { samples } = await cloud;
  for (const edit of [
    (f) => (f.depth[0] = 1),
    (f) => (f.support[1] = 8),
    (f) => (f.depth[4] = -1),
    (f) => f.info.counts[5]++,
    (f) => (f.info.K[0][0] = 0),
    (f) => f.info.width++,
  ]) {
    const { frame, rgba } = sample();
    edit(frame);
    assert.throws(() => samples(frame, rgba));
  }
});
