const { test } = require("node:test");
const assert = require("node:assert/strict");
globalThis.RW = {};
require("../web/scenario-editor/route.js");
require("../web/scenario-editor/plan-scale.js");

const ego = { x_m: 13, y_m: 8, yaw_rad: Math.PI / 2 },
  npc = { x_m: 10, y_m: 12, yaw_rad: Math.PI / 2 };
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-8);

test("distance along heading, signed offset and direct distance have distinct meanings", () => {
  const result = RW.planScale({ ego, npc }, { distance_m: 4, offset_m: 3 });
  assert.equal(result.main, "沿航向 4.00 m");
  assert.equal(result.lateral, "向左 3.00 m");
  assert.equal(result.direct, 5);
  assert.deepEqual(result.axis, [
    [13, 8],
    [13, 12],
  ]);
  assert.deepEqual(result.normal, [
    [13, 12],
    [10, 12],
  ]);
  const brake = RW.planScale({ ego, npc });
  assert.equal(brake.main, "中心直距 5.00 m");
  assert.equal(brake.normal, undefined);
});

test("on a bend, dimension follows the authored stations, not the chord or a lane delimiter", () => {
  const path = RW.referencePath({
    end_m: 7,
    vertices: [
      [0, 13, 8, Math.PI / 2],
      [4, 13, 12, Math.PI / 2],
      [7, 10, 12, Math.PI],
    ],
  });
  const spec = { distance_m: 7, offset_m: -1.25, path: "route" };
  const other = path.at(7, spec.offset_m);
  const r = RW.planScale({ ego, npc: other }, spec, path);
  assert.equal(r.main, "沿轨迹 7.00 m");
  assert.equal(r.lateral, "向右 1.25 m");
  assert.deepEqual(r.axis[8], [13, 12]);
  assert.deepEqual(r.normal[0], [10, 12]);
  assert.deepEqual(r.normal[1], [other.x_m, other.y_m]);
  assert.equal(RW.planScale({ ego, npc }, spec, null), null);
  assert.equal(RW.planScale({ ego, npc }, { ...spec, distance_m: 7.01 }, path), null);
  assert.equal(RW.planScale({ ego, npc: { ...other, x_m: NaN } }, spec, path), null);
  assert.equal(RW.planScale({ ego, npc }, { ...spec, offset_m: NaN }, path), null);
});

test("labels move away from cars and controls, then yield to an occupied overview", () => {
  const occupied = [[30, 30, 50, 50]];
  const b = { left: 0, top: 20, right: 120, bottom: 100 };
  const t = {
    width: 30,
    height: 20,
    candidates: [
      [0, 0],
      [0, -25],
      [40, 0],
    ],
  };
  assert.deepEqual(RW.placeDimension([40, 40], t, b, occupied), [65, 30]);
  assert.equal(RW.placeDimension([40, 40], t, b, occupied), null);
  assert.equal(occupied.length, 2);
});

test("scale changes keep the world point beneath the cursor fixed, including at both limits", () => {
  const f = { scale: 4, minScale: 1, maxScale: 10, center: [31.4, -99.2] };
  const pt = [45, -5];
  for (const factor of [0.01, 0.75, 2, 13]) {
    const next = RW.zoomPlan(f, pt, factor);
    assert.ok(next.scale >= 1 && next.scale <= 10);
    for (const i of [0, 1]) near(f.center[i] + pt[i] / f.scale, next.center[i] + pt[i] / next.scale);
  }
  assert.deepEqual(f.center, [31.4, -99.2]);
});
