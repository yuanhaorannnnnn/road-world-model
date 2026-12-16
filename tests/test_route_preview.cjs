const test = require("node:test");
const assert = require("node:assert/strict");
const world = { id: "bend", version: "fixed" };
const draft = () => ({
  name: "Road",
  duration_s: 5,
  ego: { x_m: 0, y_m: -10, yaw_rad: 0 },
  actors: [
    {
      id: 1,
      name: "car",
      pose: { x_m: 0, y_m: -2, yaw_rad: -0.3 },
      behavior: "cruise",
      speed_mps: 6,
      keys: [],
      source: { edited: false },
    },
  ],
});
async function preview(doc) {
  const { requestAlignment, checkedPreview } = await import("../web/route-preview.mjs");
  const request = requestAlignment(doc, 1, true);
  const before = doc.actors[0].pose;
  const after = { ...before, yaw_rad: 0 };
  request.traffic.actors[0].pose = after;
  const result = {
    world: world.id,
    version: world.version,
    traffic: request.traffic,
    alignment: { id: 1, before, after, offset_m: -2, station_m: 10, delta_yaw_rad: 0.3 },
    geometry: {
      span_m: 2,
      reference_xy_m: [
        [0, 0],
        [2, 0],
      ],
      path_xy_m: [
        [0, -2],
        [2, -2],
      ],
    },
  };
  return { result, checked: checkedPreview(doc, 1, world, result) };
}
test("Route approval changes heading explicitly, preserves XY and is one undo step", async () => {
  const { acceptPreview, plot } = await import("../web/route-preview.mjs");
  const { Revisions, guides, preview: pose, move } = await import("../web/traffic-model.mjs");
  const original = draft();
  const { checked } = await preview(original);
  const once = acceptPreview(original, 1, checked, false);
  const linked = acceptPreview(original, 1, checked, true);
  assert.deepEqual(original, draft());
  assert.deepEqual(once.actors[0].pose, { x_m: 0, y_m: -2, yaw_rad: 0 });
  assert.equal(once.actors[0].path, undefined);
  assert.deepEqual(linked.actors[0].pose, once.actors[0].pose);
  assert.equal(linked.actors[0].source.edited, true);
  assert.equal(linked.actors[0].path, "route");
  assert.equal(pose(linked.actors[0], 3).x_m, 0);
  assert.equal(pose(once.actors[0], 3).x_m, 18);
  assert.deepEqual(
    guides(linked, () => 1),
    [],
  );
  assert.throws(() => move(linked, linked.actors[0], 0, { x_m: 7 }), /解除/);
  const view = plot(checked);
  assert.ok(view.turn > 17 && view.turn < 18);
  assert.ok(parseFloat(view.reference.split(",")[1]) < parseFloat(view.offset.split(",")[1]));
  const stack = new Revisions(original);
  stack.push(linked);
  stack.undo();
  assert.deepEqual(stack.doc, draft());
  stack.redo();
  assert.deepEqual(stack.doc, linked);
  assert.throws(() => acceptPreview(stack.doc, 1, checked, true), /草稿/);
  assert.throws(() => acceptPreview(original, 3, checked, true), /草稿/);
});
test("Invalid alignment receipts, missing references and incompatible actions stay blocked", async () => {
  const { requestAlignment, checkedPreview, acceptPreview } = await import("../web/route-preview.mjs");
  const { behavior } = await import("../web/traffic-model.mjs");
  const d = draft();
  const { result } = await preview(d);
  assert.throws(() => requestAlignment(d, 1, false), /缺少/);
  for (const change of [
    (r) => (r.version = "wrong"),
    (r) => (r.world = "wrong"),
    (r) => r.alignment.after.x_m++,
    (r) => (r.alignment.id = 3),
    (r) => (r.geometry.path_xy_m[1][0] = NaN),
    (r) => (r.geometry.reference_xy_m = []),
  ]) {
    const r = structuredClone(result);
    change(r);
    assert.throws(() => checkedPreview(d, 1, world, r));
  }
  result.geometry.span_m = 0;
  const end = checkedPreview(d, 1, world, result);
  assert.throws(() => acceptPreview(d, 1, end, true), /前方/);
  const a = d.actors[0];
  behavior(d, a, "sequence");
  a.events[0].action.kind = "shift";
  assert.throws(() => requestAlignment(d, 1, true), /横移/);
  behavior(d, a, "yield");
  a.initial_mps = 0;
  behavior(d, a, "idm");
  assert.equal(a.initial_mps, 0);
  behavior(d, a, "yield");
  assert.equal(a.initial_mps, 0);
  behavior(d, a, "idm");
  a.path = "route";
  assert.throws(() => behavior(d, a, "merge"), /先解除/);
  behavior(d, a, "sequence");
  assert.equal(a.speed_mps, 0);
  assert.equal(a.initial_mps, undefined);
  assert.equal(a.path, "route");
});
