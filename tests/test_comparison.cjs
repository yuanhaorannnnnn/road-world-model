const { test } = require("node:test");
const assert = require("node:assert/strict");
globalThis.location = { search: "" };
globalThis.window = globalThis;
globalThis.document = { addEventListener() {} };
require("../web/world.js");
const { gapLabel } = RW;

test("rounded labels preserve the strict gap comparison", () => {
  assert.equal(gapLabel(15.999652415782158, 16), "< 16");
  assert.equal(gapLabel(16.00001, 16), "> 16");
  assert.equal(gapLabel(16, 16), "16.00");
  assert.equal(gapLabel(16.003, 16.003), "16.003");
  assert.equal(gapLabel(16.004, 16.003), "> 16.003");
  assert.equal(gapLabel(16.006, 16.007), "< 16.007");
  assert.equal(gapLabel(15.9094, 16), "15.91");
});

test("a scan compares centre gaps independently of its range trigger", () => {
  assert.equal(gapLabel(15.9997, null), "16.00");
  assert.equal(gapLabel(-0.0002, null), "< 0");
  assert.equal(gapLabel(0.0002, null), "> 0");
  assert.equal(gapLabel(0, null), "0.00");
});
