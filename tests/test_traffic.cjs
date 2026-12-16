const test = require("node:test");
const assert = require("node:assert/strict");

const pose = { x_m: 10, y_m: 12, yaw_rad: Math.PI / 2 };
function scene() {
  return {
    name: "道路",
    duration_s: 4,
    ego: { ...pose },
    actors: [
      {
        id: 1,
        name: "前车",
        behavior: "cruise",
        pose: { ...pose, y_m: 21 },
        speed_mps: 4,
        size_m: [4.3, 1.76, 1.34],
        paint: "#112233",
        keys: [],
      },
    ],
  };
}
test("Free sketch motion is distinct from state feedback", async () => {
  const { sketch, behavior } = await import("../web/traffic-model.mjs");
  const d = scene();
  let f = sketch(d, 2, () => 0);
  assert.equal(f.actors[1].pose[1], 29);
  behavior(d, d.actors[0], "yield");
  f = sketch(d, 2, () => 0);
  assert.equal(f.actors[1].pose[1], 21);
  const hidden = sketch(d, 2, (x, y) => (y > 15 ? null : 0));
  assert.deepEqual(hidden.actors, {});
  assert.deepEqual(hidden.missing, ["前车"]);
});
test("Measured timing is not quantized by the 10 ms scrubber", async () => {
  const { neighbours, preview, behavior, move } = await import("../web/traffic-model.mjs");
  const d = scene(),
    a = d.actors[0];
  behavior(d, a, "keys");
  move(d, a, 1.002, { x_m: 12 });
  a.source = { edited: false };
  assert.deepEqual(neighbours(a, 1).index, 1);
  const y = a.keys[1].y_m;
  move(d, a, 1, { x_m: 11.5 });
  assert.equal(a.keys.length, 3);
  assert.equal(a.keys[1].time_s, 1.002);
  assert.equal(a.keys[1].y_m, y);
  assert.equal(a.source.edited, true);
  assert.ok(preview(a, 1).x_m < 11.5);
  assert.ok(preview(a, 4.01) === null);
});
test("Moving the ego, undo and road identity", async () => {
  const { Revisions, packet, unpack, move, pick, EGO } = await import("../web/traffic-model.mjs");
  const d = scene(),
    undo = new Revisions(d),
    n = structuredClone(d);
  move(n, pick(n, EGO), 0, { x_m: 12.4 });
  undo.push(n);
  assert.equal(undo.doc.ego.x_m, 12.4);
  undo.undo();
  assert.equal(undo.doc.ego.x_m, 10);
  undo.redo();
  const road = { id: "a", version: "one" };
  assert.deepEqual(unpack(road, packet(road, undo.doc)), n);
  assert.throws(() => unpack({ ...road, version: "two" }, packet(road, n)));
});
