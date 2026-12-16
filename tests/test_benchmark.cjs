const test = require("node:test");
const assert = require("node:assert/strict");

test("Censored events, missing starts and repeats have distinct labels", async () => {
  const { finding, cellText, repeatLabel } = await import("../web/bench-data.mjs");
  const spec = { repeats: 2 },
    cell = {
      status: "interrupted",
      stop: "traffic_outside_contact_domain",
      end_ms: 520,
      passes: 2,
      repeat_match: true,
      contact_count: 0,
      triggers: [],
    };
  assert.equal(repeatLabel(cell, spec), "2 轮一致");
  assert.match(finding(cell, true), /中断前未观察/);
  assert.deepEqual(cellText(cell, "event", spec, true).slice(0, 2), ["此前未切入", "中断 0.52 s"]);
  const missing = { status: "unsupported", reason: "起点缺失", repeat_match: null, passes: 2 };
  assert.equal(finding(missing, true), "起点缺失");
  assert.equal(repeatLabel(missing, spec), "无可比轨迹");
  assert.match(cellText({ ...cell, triggers: [{ ms: 310 }] }, "event", spec, true)[0], /0.31/);
  assert.match(cellText({ ...cell, repeat_match: false }, "event", spec, true)[1], /差异/);
});
test("Matched decisions are separate from contact and motion", async () => {
  const { pairColumns, finding } = await import("../web/bench-data.mjs");
  const spec = {
    conditions: [
      { action: { at_ms: 2500, policy: "scan" } },
      { action: { policy: "withheld", at_ms: 0 } },
      { action: { policy: "scan", at_ms: 0 } },
    ],
  };
  assert.deepEqual(pairColumns(spec), [2, 1]);
  const r = { status: "completed", triggers: [], contact_count: 1, first_contact_ms: 6740 };
  const proof = {
    geometry_matched: true,
    paired_decision: true,
    first_contact_ms: 6740,
    changed_decision_ms: 6750,
    first_difference_ms: 6790,
  };
  assert.match(finding(r, false, proof), /早于指令分歧 10 ms/);
  assert.match(finding(r, false, { ...proof, geometry_matched: false }), /无法归因/);
  assert.match(finding(r, false, { ...proof, changed_decision_ms: null }), /共同观察/);
});
test("Merge controls adhere to the ego heading and remove stale parameters", async () => {
  const { actors, behavior, move } = await import("../web/traffic-model.mjs");
  const a = {
    pose: { x_m: 3, y_m: 20, yaw_rad: 0 },
    size_m: [4, 2, 1],
    id: 1,
    behavior: "yield",
    initial_mps: 4,
    speed_mps: 6,
  };
  const doc = { duration_s: 8, ego: { x_m: 0, y_m: 0, yaw_rad: Math.PI / 2 }, actors: [a] };
  behavior(doc, a, "merge");
  assert.equal(a.trigger_m, 16);
  assert.equal(a.change_s, 3);
  assert.equal(a.initial_mps, undefined);
  move(doc, actors(doc)[0], 0, { yaw_rad: 0.9 });
  assert.equal(a.pose.yaw_rad, 0.9);
  move(doc, a, 0, { yaw_rad: 0.1 });
  assert.equal(a.pose.yaw_rad, 0.9);
  behavior(doc, a, "cruise");
  assert.equal(a.trigger_m, undefined);
  assert.equal(a.change_s, undefined);
});
