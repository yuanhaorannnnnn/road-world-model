const { test } = require("node:test");
const assert = require("node:assert/strict");

const core = import("../web/preview/district/axis-model.mjs");

function samples() {
  const missing = NaN;
  const rows = [
    [0, 9, 2, 0, missing, 0, 4.2, 0],
    [0.5, 9.5, 2, missing, 1.1, 1.3, 4.3, missing],
    [0.6, 9.6, 2, missing, missing, missing, 5.6, missing],
  ];
  const axis_sections = {
    schema: "roadworld.axis-sections.v1",
    encoding: "float64-le",
    step_m: 0.5,
    columns: "s x y ground fringe structures aerial contact".split(" "),
    rows: 3,
    sha256: "f".repeat(64),
  };
  const branches = [
    {
      begin: 0,
      count: 3,
      name: "main-axis-River",
      length: 0.6,
      mesh_hits: 1,
      supplement_hits: 1,
      photographic_hits: 3,
      support_hits: 1,
    },
  ];
  let view = new DataView(new ArrayBuffer(192));
  rows.flat().forEach((val, i) => view.setFloat64(8 * i, val, true));
  return [{ axis_sections, branches }, view.buffer];
}

test("coincident surfaces remain independent, including zero elevation", async () => {
  const { axisSections, branchName, exportAxis } = await core;
  const [proof, raw] = samples();
  const [branch] = axisSections(proof, raw);
  assert.equal(branchName(branch.name), "River · 主轴");
  assert.equal(branchName("Lake-Road-3"), "Lake-Road · 曲线 4");
  assert.equal(branch.rows[0].contact, 0);
  const p = branch.rows[1];
  assert.equal(p.ground, null);
  assert.equal(p.fringe, 1.1);
  assert.equal(p.structures, 1.3);
  assert.equal(p.contact, null);
  const data = exportAxis({ id: "example", version: "7" }, { proof, origin: [0, 1, 2] }, branch, p);
  assert.equal(data.station_m, 0.5);
  assert.equal(data.samples.length, 3);
  assert.equal(data.sha256, proof.axis_sections.sha256);
});

test("station/counter corruption cannot create a contact measurement", async () => {
  const { axisSections } = await core;
  const [proof, raw] = samples();
  assert.throws(() => axisSections(proof, raw.slice(1)));
  proof.branches[0].support_hits = 2;
  assert.throws(() => axisSections(proof, raw));
  proof.branches[0].support_hits = 1;
  new DataView(raw).setFloat64(128, 0.712, true);
  assert.throws(() => axisSections(proof, raw));
});

test("missing runs do not join across overlapping branches", async () => {
  const { axisSections, missingSpans } = await core;
  const b = axisSections(...samples())[0];
  assert.deepEqual(missingSpans([b, b], "contact"), [
    { branch: 0, begin: 1, end: 2 },
    { branch: 1, begin: 1, end: 2 },
  ]);
  assert.deepEqual(missingSpans([b], "aerial"), []);
});

test("nearest driven point is projected onto the guide, not snapped to the closest sample", async () => {
  const { nearestDrive, nearestSample } = await core;
  const line = [
    { x: 3, y: 4, survey: 27 },
    { x: 3, y: 8, survey: 31 },
  ];
  const q = { x: 4, y: 7 };
  assert.equal(nearestSample(line, q).index, 1);
  assert.deepEqual(nearestDrive(line, q), { survey: 30, distance: 1 });
  assert.deepEqual(nearestDrive(line, { x: 3, y: 11 }), { survey: 31, distance: 3 });
  assert.throws(() => nearestDrive([line[0]], q));
});

test("a profile covers endpoints and missing heights do not turn into sea level", async () => {
  const { profileRange } = await import("../web/preview/district/axis-profile.mjs");
  const row = Array.from({ length: 1000 }, (_, i) => ({
    s: i / 2,
    ground: null,
    contact: null,
    structures: i === 0 ? 21 : null,
  }));
  let r = profileRange(row, 0, 400);
  assert.equal(r.begin, 0);
  assert.equal(r.points.length, 100);
  assert.ok(r.low > 20 && r.low < 21 && r.high > 21);
  r = profileRange(row, 999, 400);
  assert.equal(r.begin, 900);
  assert.equal(r.points.at(-1), row.at(-1));
  assert.equal(r.low, null);
  assert.equal(r.high, null);
});
