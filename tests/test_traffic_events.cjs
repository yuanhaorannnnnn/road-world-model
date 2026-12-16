const { test } = require("node:test");
const assert = require("node:assert/strict");
globalThis.location = { search: "" };
globalThis.window = globalThis;
globalThis.document = { addEventListener() {} };
require("../web/world.js");
const logic = import("../web/traffic-events.mjs");
const traffic = import("../web/traffic-model.mjs");
const base = () => ({
  duration_s: 5,
  ego: { x_m: 0, y_m: 0, yaw_rad: 0 },
  actors: [
    {
      id: 1,
      name: "前车",
      behavior: "yield",
      pose: { x_m: 10, y_m: 0, yaw_rad: 0 },
      initial_mps: 3.5,
      speed_mps: 5,
      keys: [],
      source: { track: "user" },
    },
    { id: 3, name: "侧车", behavior: "cruise", pose: { x_m: 12, y_m: 3, yaw_rad: 0 }, speed_mps: 4 },
  ],
});
test("One card per road, explicit choices outlive preferred fusion", () => {
  const raw = { id: "road", available: true, renderer: "projective" },
    gs = { id: "fit", available: true, visual_parent: "road", renderer: "layered" };
  const opts = { preferFusion: true };
  for (const rows of [
    [raw, gs],
    [gs, raw],
  ]) {
    assert.deepEqual(RW.onePerRoad(rows, null, opts), [gs]);
    assert.deepEqual(RW.onePerRoad(rows, raw, opts), [raw]);
    assert.deepEqual(RW.onePerRoad(rows, gs), [gs]);
    assert.deepEqual(RW.onePerRoad(rows), [raw]);
  }
  assert.deepEqual(RW.onePerRoad([raw, { ...gs, available: false }], null, opts), [raw]);
  assert.deepEqual(RW.onePerRoad([raw, { ...gs, error: "missing" }], null, opts), [raw]);
});
test("A program is one reversible edit and does not fabricate a pre-run trajectory", async () => {
  const { behavior, Revisions, preview } = await traffic;
  const { addBrake } = await logic;
  const r = new Revisions(base());
  const d = structuredClone(r.doc),
    a = d.actors[0];
  behavior(d, a, "sequence");
  assert.equal(a.events[0].when[0][1].reference, 2);
  assert.equal(a.speed_mps, 3.5);
  assert.equal(a.initial_mps, undefined);
  assert.ok(a.source.edited);
  assert.deepEqual(preview(a, 4), a.pose);
  addBrake(d);
  addBrake(d);
  assert.equal(d.variants.length, 1);
  r.push(d);
  r.undo();
  assert.deepEqual(r.doc, base());
  r.redo();
  assert.equal(r.doc.actors[0].events.length, 2);
  const b = structuredClone(d);
  behavior(b, b.actors[0], "cruise");
  assert.equal(b.actors[0].events, undefined);
});
test("Deleting a reference cannot silently transfer its identity", async () => {
  const { behavior } = await traffic;
  const { removeActor } = await logic;
  const d = base();
  behavior(d, d.actors[0], "sequence");
  d.actors[0].events[0].when[0][1].reference = 3;
  assert.throws(() => removeActor(d, 3), /引用/);
  assert.equal(removeActor(d, 1).actors.length, 1);
  assert.equal(d.actors.length, 2);
});
test("Copies have independent conditions and obey limits", async () => {
  const { rearrange, preset, actionSpeed } = await logic;
  const rows = preset(2, 5);
  assert.equal(rearrange(rows, 0, "copy", 5), 1);
  rows[1].when[0][0].value = 3;
  assert.equal(rows[0].when[0][0].value, 0.5);
  assert.equal(rearrange(rows, 1, "up", 5), 0);
  assert.equal(rows[0].when[0][0].value, 3);
  rows[0].action.speed_mps = 5;
  rows[1].action = { kind: "shift", left_m: 0.6, duration_s: 1 };
  assert.equal(actionSpeed({ events: rows, speed_mps: 7 }, 2), 5);
  assert.equal(rearrange(rows, 0, "down", 5), 1);
  for (let i = 0; i < 10; i++) rearrange(rows, 0, "add", 5);
  assert.equal(rows.length, 8);
  for (let i = 0; i < 10; i++) rearrange(rows, 0, "remove", 5);
  assert.equal(rows.length, 1);
  assert.equal(preset(2, 0.1)[0].action.duration_s, 0.1);
});
test("Counterexamples must preserve the side of a threshold, hold interval and eligibility", async () => {
  const { explainMissing, observed, actionTitle, preset } = await logic;
  const data = preset(2, 5)[0],
    names = new Map([[2, "自车"]]);
  const group = { minimum: [0, 0], maximum: [2, 1.999999], longest_s: null };
  const outcome = () => explainMissing(data, { status: "untriggered", groups: [group] }, names);
  assert.equal(observed(0.00001, 0), "0.00001");
  assert.match(outcome(), /1\.999999 m\/s/);
  group.maximum[1] = 3;
  assert.match(outcome(), /从未同时/);
  group.longest_s = 0;
  assert.match(outcome(), /0\.00 s/);
  assert.match(explainMissing(data, { status: "blocked" }, names), /前一个/);
  assert.match(actionTitle({ kind: "shift", left_m: -0.5 }), /向右/);
  const { cellText, finding } = await import("../web/bench-data.mjs");
  const row = {
    status: "completed",
    actions: [{ started_s: 0, status: "completed" }, { status: "untriggered" }],
    triggers: [],
    passes: 2,
    contact_count: 0,
  };
  assert.equal(cellText(row, "event", { repeats: 2 }, false)[0], "触发 1/2");
  assert.match(finding(row, false), /触发 1\/2/);
  assert.doesNotMatch(finding(row, false), /切入/);
});
