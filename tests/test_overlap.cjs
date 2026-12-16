const { test } = require("node:test");
const assert = require("node:assert/strict");
const { createHash, webcrypto } = require("node:crypto");
globalThis.crypto ??= webcrypto;
const math = import("../web/preview/overlap.mjs");

function sample() {
  const info = {
    world: "plane",
    version: "v",
    renderer: "known",
    sample_time_s: 0,
    width: 5,
    height: 3,
    K: [
      [4, 0, 2.5],
      [0, 4, 1.5],
      [0, 0, 1],
    ],
    world_from_camera: [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ],
  };
  const rgba = new Uint8Array(15 * 4);
  for (let i = 0; i < 15; i++) rgba.set([(i % 5) * 30, (i % 5) * 30, (i % 5) * 30, 255], 4 * i);
  return { info, rgba, depth: new Float32Array(15).fill(4), manifestDigest: "a" };
}

test("a wrong extrinsic can leave plane depth unchanged", async () => {
  const { compareViews, pointCheck } = await math;
  const a = sample(),
    b = sample();
  const { report, probes, colors } = await compareViews(a, b);
  for (const side of ["ab", "ba"]) {
    const q = report[side];
    assert.equal(q.shared, 12);
    assert.equal(q.reported.paired, 15);
    assert.equal(q.displaced.outside, 3);
    assert.equal(q.reported.common.rgb_mae, 0);
    assert.equal(q.displaced.common.rgb_mae, 30);
    for (const key of ["reported", "displaced"]) assert.equal(q[key].common.p95_abs_m, 0);
  }
  const hits = Buffer.from(Array(3).fill([3, 3, 3, 3, 1]).flat());
  assert.equal(report.ab.support_sha256, createHash("sha256").update(hits).digest("hex"));
  assert.deepEqual(probes, [0, 0]);
  assert.deepEqual(Array.from(colors[0].slice(0, 5)), [0, 0, 0, 0, 2]);
  assert.deepEqual(pointCheck(a, b, 1, true), { pixel: [2, 0], z: 4, prediction: 4, difference: 0 });
  assert.ok(pointCheck(a, b, 4, true).reason);
});

test("missing depth, occlusion and a disjoint frustum have different outcomes", async () => {
  const { compareViews, pointCheck } = await math;
  const a = sample(),
    b = sample();
  for (let i = 0; i < 15; i += 5) {
    b.depth[i + 1] = NaN;
    b.depth[i + 3] = 2;
  }
  const { report, colors, probes } = await compareViews(a, b);
  assert.equal(report.ab.reported.missing, 3);
  assert.equal(report.ab.shared, 6);
  assert.equal(report.ab.reported.common.positive, 3);
  assert.equal(report.ab.reported.common.median_abs_m, 0);
  assert.equal(report.ab.reported.common.p95_abs_m, 2);
  assert.deepEqual(Array.from(colors[0].slice(0, 5)), [2, 2, 0, 1, 2]);
  assert.equal(pointCheck(a, b, probes[0]).difference, 2);
  assert.equal(pointCheck(a, b, probes[1], true).difference, 2);
  assert.ok(pointCheck(a, b, 1).reason);
  b.info.world_from_camera[2][3] = 5;
  const no = await compareViews(a, b);
  assert.equal(no.report.ab.reported.behind, 15);
  assert.equal(no.report.ab.reported.all_paired, null);
  assert.equal(no.report.ab.displaced.common, null);
  assert.deepEqual(no.probes, [-1, -1]);
  a.depth.fill(NaN);
  assert.equal((await compareViews(a, b)).report.ab.source_finite, 0);
});

test("refuse incompatible or incomplete observations", async () => {
  const { compareViews } = await math;
  for (const change of [
    { world: "other" },
    { version: "old" },
    { sample_time_s: 1 },
    { renderer: "other" },
    { reprojection: { additional_policy: "more" } },
    { width: 8 },
    {
      K: [
        [4, 0, 0],
        [0, 0, 0],
        [0, 0, 1],
      ],
    },
  ]) {
    const b = sample();
    Object.assign(b.info, change);
    await assert.rejects(compareViews(sample(), b));
  }
});
