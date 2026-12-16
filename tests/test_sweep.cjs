const test = require("node:test");
const assert = require("node:assert/strict");
test("Camera rail is ordered by offset and scheduled from centre", async () => {
  const { positions, order, verify } = await import("../web/sweep-data.mjs");
  assert.deepEqual(positions(5, 4), [4, 2, 0, -2, -4]);
  assert.deepEqual(order(5), [2, 3, 1, 4, 0]);
  assert.deepEqual(order(9).sort(), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
  assert.throws(() => positions(4, 1));
  assert.throws(() => verify({ world: "A" }, { world: "B" }));
  assert.throws(() => verify({ branch: { state_sha256: "x" } }, { branch: { state_sha256: "y" } }));
});
test("A visible colour does not silently imply depth", async () => {
  const { readPlanes } = await import("../web/sweep-data.mjs");
  const info = { width: 2, height: 1, stats: { display_inferred: 1, left_blank: 0, no_background_depth: 1 } };
  const planes = {
    "support.u8": new Uint8Array([0, 5]),
    "sources.u8": new Uint8Array([0, 8]),
    "completion.u8": new Uint8Array([1, 0]),
    "actors.u16": new Uint8Array([0, 0, 2, 0]),
    "depth.f32": new Uint8Array(new Float32Array([NaN, 2.3]).buffer),
  };
  assert.ok(Number.isNaN(readPlanes(planes, info).depth[0]));
  planes["completion.u8"][1] = 2;
  assert.throws(() => readPlanes(planes, info));
});
