const assert=require("node:assert/strict");
const test=require("node:test");
const load=()=>import("../web/preview/district/opening-model.mjs");
const sheet={profile:"drawing",grid:{size:[400,250],spacing_m:.05},
  details:{plan:"roadworld.reveals.v1",cuts:[[5,2.5,2.1,1.8,"pair",880,1512],[11,9.5,1.25,2.9,"portal",0,1450]]}};

test("Opening outlines retain the image origin and inside coverage after selecting a pixel",async()=>{
  const {openings,openingAt,openingLabel}=await load();
  const q=openings(sheet);
  assert.equal(q.length,2);
  assert.equal(q[0].u,.25);
  assert.equal(q[0].v,.2);
  assert.equal(openingAt(q,{u:.227,v:.256}),q[0]);
  assert.ok(openingLabel(q[0]).includes("58.2%"));
  assert.equal(openingAt(q,{u:.25,v:.8}),undefined);
  assert.ok(openingLabel(q[1]).includes("0.0%"));
  assert.deepEqual(openings({...sheet,profile:"villa"}),[]);
});

test("Keyboard steps stay in this building, wrapping once in either direction",async()=>{
  const {openings,neighbour}=await load();
  const q=openings(sheet);
  assert.equal(neighbour(q,null,1),q[0]);
  assert.equal(neighbour(q,null,-1),q.at(-1));
  assert.equal(neighbour(q,q[1],1),q[0]);
  assert.equal(neighbour([],null,1),null);
});
test("Only a matched bay may report a surveyed depth",async()=>{
  const {openings,openingLabel}=await load();
  const details={...sheet.details,cuts:sheet.details.cuts.map(box=>[...box])};
  details.cuts[0][4]="oriel";
  details.measured_bays=[{part:"volume",cuts:[0],projection_m:.9621}];
  const q=openings({...sheet,details});
  assert.match(openingLabel(q[0]),/测绘外挑 0\.96 m/);
  assert.equal(q[0].bay.part,"volume");
  assert.doesNotMatch(openingLabel(q[1]),/外挑/);
});
