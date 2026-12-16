// Run with node --test tests/test_optics.cjs. All numbers are synthetic.
const { test } = require("node:test");
const assert = require("node:assert/strict");
globalThis.RW = {};
require("../web/scenario-editor/route.js");
require("../web/preview/optics.js");
const { atStation, rayPoint, position, rotate, frustum, translate, heading } = RW.optics;
const m = [
  [0, 0, 1, 1],
  [-1, 0, 0, 0],
  [0, -1, 0, 2],
  [0, 0, 0, 1],
];
const info = {
  K: [
    [6, 1, 4],
    [0, 7, 3],
    [0, 0, 1],
  ],
  width: 8,
  height: 6,
  world_from_camera: m,
};
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, a + " vs " + b);
test("pixel centre, optical z, off-centre principal point and skew", () => {
  const [X, Y, Z] = rayPoint(info, 1.5, 4.5, 8);
  close(X, 9);
  close((7 * (2 - Z)) / 8 + 3, 4.5);
  close((6 * -Y) / 8 + (2 - Z) / 8 + 4, 1.5);
  assert.equal(rayPoint(info, 2, 3, NaN), null);
  assert.equal(rayPoint(info, 2, 3, -1), null);
  assert.deepEqual(rayPoint(info, 4, 3, 5), [6, 0, 2]);
  for (const corner of frustum(info, 1.5)) close(corner[0], 2.5);
});
test("translation and yaw in the road plane, pitch around camera right", () => {
  const turned = rotate(m, Math.PI / 2, Math.PI / 6);
  close(heading(turned), Math.PI / 2);
  const [x, y, z] = position(translate(turned, 5, 1, -0.5, heading(turned)));
  close(x, 0);
  close(y, 5);
  close(z, 1.5);
  const center = rayPoint({ ...info, world_from_camera: turned }, 4, 3, 2);
  close(center[0], 1);
  close(center[1], Math.sqrt(3));
  close(center[2], 3);
  assert.deepEqual(position(m), [1, 0, 2]);
});
test("reference camera transport rotates the rig offset without extrapolating", () => {
  const path = RW.referencePath({
    end_m: 40,
    vertices: [
      [-10, -10, 0, 0],
      [0, 0, 0, 0],
      [20, 20, 0, Math.PI / 4],
      [40, 20, 20, Math.PI / 2],
    ],
  });
  const ground = (x, y) => y / 10;
  assert.deepEqual(atStation(m, path, 0, ground), m);
  const moved = atStation(m, path, 40, ground);
  const [x, y, z] = position(moved);
  close(x, 20);
  close(y, 21);
  close(z, 4);
  close(heading(moved), Math.PI / 2);
  assert.equal(atStation(m, path, 41, ground), null);
  assert.equal(atStation(m, path, -11, ground), null);
  assert.equal(
    atStation(m, path, 19, () => null),
    null,
  );
});
test("additional calibrated donors can reference positions outside the eight primary slots", () => {
  const values = {
    info: {
      reprojection: { views: ["v0", "v3", "v5"] },
      additional_views: Array.from({ length: 261 }, (_, i) => "v" + i),
    },
    contributors: new Uint8Array([5, 0, 0]),
    additional: new Uint16Array([0, 261, 0]),
  };
  assert.deepEqual(RW.optics.donorNames(values, 0), ["v0", "v5"]);
  assert.deepEqual(RW.optics.donorNames(values, 1), ["v260"]);
  assert.deepEqual(RW.optics.donorNames(values, 2), []);
  assert.deepEqual(RW.optics.donorNames({}, 0), []);
});
