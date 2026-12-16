const { test } = require("node:test");
const assert = require("node:assert/strict");

async function fixture() {
  const helpers = await import("../web/fit-data.mjs");
  const { layers, models } = helpers;
  const bytes = (list) => Uint8ClampedArray.from(list.flatMap((rgb) => [...rgb, 255]));
  const solid = (n) => [n, n, n];
  const data = Object.fromEntries(layers.map((k) => [k, bytes([0, 0, 0, 0].map(solid))]));
  data.sources = bytes([
    [1, 0, 0],
    [1, 25, 230],
    [2, 0, 0],
    [0, 0, 0],
  ]);
  data.support = bytes([
    [255, 255, 255],
    [0, 255, 0],
    [0, 0, 0],
    [0, 0, 0],
  ]);
  const row = { size: [4, 1], static: 2, common: 1, pair: 2, sky: 1, masked: 1, scores: {} };
  for (const k of Object.keys(models)) {
    const [a, b] = k === "texture" ? [1, 12] : [4, 2];
    data[k] = bytes([a, b, 117, 136].map(solid));
    const staticSet = { pixels: 2, abs_sum: 3 * (a + b), mae: (a + b) / 2 };
    row.scores[k] = { static: staticSet, common: { pixels: 1, abs_sum: 3 * a, mae: a }, pair: { ...staticSet } };
  }
  return { helpers, data, row };
}

test("separate all static pixels from the shared region and the unmatched complement", async () => {
  const {
    helpers: { calibrated, colorScore, contrast, count },
    data,
    row,
  } = await fixture();
  calibrated(data, row);
  assert.equal(colorScore(row, "texture", "static"), 6.5);
  assert.equal(colorScore(row, "texture", "common"), 1);
  assert.equal(colorScore(row, "texture", "other"), 12);
  assert.equal(count(row, "other"), 1);
  const total = { texture: 6.5, layered: 3 },
    common = { texture: 1, layered: 4 };
  assert.match(contrast(total, common), /共同可见区，纹理误差更低/);
  assert.equal(contrast(total, total), "");
  assert.equal(contrast(total, { ...common, layered: null }), "");
  row.common = 2;
  assert.equal(colorScore(row, "texture", "other"), null);
});
test("excluded and shifted pixels stay out of the wrong error map", async () => {
  const {
    helpers: { pixels },
    data,
  } = await fixture();
  const dst = new Uint8ClampedArray(16),
    gray = [76, 85, 99, 255];
  const pixel = (i) => Array.from(dst.slice(i * 4, i * 4 + 4));
  pixels(data, dst, "difference", "layered", 0.5, 4, "common");
  assert.notDeepEqual(pixel(0), gray);
  assert.deepEqual(pixel(1), gray);
  pixels(data, dst, "difference", "layered", 0.5, 4, "other");
  assert.deepEqual(pixel(0), gray);
  assert.notDeepEqual(pixel(1), gray);
  pixels(data, dst, "difference", "shifted", 0.5, 4, "other");
  for (const i of [0, 1]) assert.notDeepEqual(pixel(i), gray);
  for (const i of [2, 3]) assert.deepEqual(pixel(i), gray);
});
test("changing common support, a reported mean or a pair sum invalidates the frame", async () => {
  for (const edit of [
    (d) => {
      d.support[0] = 0;
      d.support[4] = 255;
    },
    (d, r) => {
      r.scores.texture.static.mae = 0;
    },
    (d, r) => {
      r.scores.shifted.pair.abs_sum++;
    },
    (d) => {
      d.sources[6]++;
    },
  ]) {
    const {
      helpers: { calibrated },
      data,
      row,
    } = await fixture();
    edit(data, row);
    assert.throws(() => calibrated(data, row));
  }
});
