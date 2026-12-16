const test = require("node:test");
const assert = require("node:assert/strict");
const logic = import("../web/preview/district/track-model.mjs");

function fixture(){
  const summary={schema:"roadworld.track-comparison.v1",rows:1,gauges:{VBZ:1,SBB:1.435},
    index:{sha256:"survey"},table:{sha256:"actual"},half_cut_m:1,
    columns:"x y z nx ny width_m dz_m minus_m plus_m minus_hits plus_hits source part section axis_hits axis_m".split(" ")};
  const row={key:"observed.5",operator:"VBZ",hidden:false};
  const index={schema:"roadworld.track-reference.v1",sources:[row],
    operator_lines:[{key:"survey.2",xy:[[1,2],[2,3]]}],operator_axes:[],
    ledger:{chunks:[{source:row.key,operator:"VBZ",rows:1}]}};
  const raw=new Float64Array([1,2,10,.6,.8,1,0,.94,.06,1,1,0,0,0,1,-.44]);
  return {summary,index,raw};
}

test("A centred-width comparison and a lateral comparison answer different questions",async()=>{
  const {makeSections,observe,measure,exportTrack}=await logic;
  const {summary,index,raw}=fixture();
  const book=makeSections(summary,index,raw.buffer);
  const p=book.corners.mid;
  assert.equal(observe(p),"single");
  assert(Math.abs(measure(p).offset-.44)<1e-8);
  assert.equal(measure(p).delta,0);
  const data=exportTrack({id:"w",version:"abc"},{proof:{railway:summary}},book,p);
  assert.equal(data.inputs.table,"actual");
  assert.equal(data.comparison.span_m,1);
  assert(Math.abs(data.comparison.alternate_minus_reference_span_m-.435)<1e-9);
});

test("One rail on either side can belong to two different tracks",async()=>{
  const {makeSections,observe,measure}=await logic;
  const {summary,index,raw}=fixture();
  raw[14]=2;raw[15]=NaN;
  const {corners}=makeSections(summary,index,raw.buffer);
  assert.equal(observe(corners.cross),"ambiguous");
  assert.equal(measure(corners.cross),null);
  assert.equal(corners.gap,null);
  raw[14]=1;raw[15]=.4;
  assert.equal(observe(makeSections(summary,index,raw.buffer).rows[0]),"ambiguous");
  raw[14]=0;raw[15]=NaN;
  assert.equal(observe(makeSections(summary,index,raw.buffer).rows[0]),"missing");
});

test("No available reference, an absent observation and a corrupt record stay distinct",async()=>{
  const {makeSections,measure,observe}=await logic;
  const {summary,index,raw}=fixture();
  raw[9]=0;raw[7]=NaN;
  assert.equal(observe(makeSections(summary,index,raw.buffer).rows[0]),"missing");
  raw[9]=1;
  assert.throws(()=>makeSections(summary,index,raw.buffer));
  raw[9]=0;raw[10]=0;raw[8]=NaN;
  raw[14]=0;raw[15]=NaN;
  index.sources[0].operator=index.ledger.chunks[0].operator="SBB";
  const p=makeSections(summary,index,raw.buffer).rows[0];
  assert.equal(observe(p),"unavailable");assert.equal(measure(p),null);
  assert.throws(()=>makeSections(summary,index,new ArrayBuffer(112)));
  index.sources[0].hidden=true;
  assert.throws(()=>makeSections(summary,index,raw.buffer));
});

test("Rotated view, picking, and three-dimensional target share a centre",async()=>{
  const {localFrame,eyeAt,nearestSection}=await logic;
  const p={x:10,y:4,z:7,nx:.6,ny:.8};
  const {toXY,screen}=localFrame(p,700,440,14);
  assert.deepEqual(screen(p.x,p.y),[350,220]);
  assert(Math.hypot(...screen(10.6,4.8).map((v,i)=>v-[400,220][i]))<1e-9);
  const points=toXY(...screen(6.4,7.2));
  assert(Math.hypot(points[0]-6.4,points[1]-7.2)<1e-9);
  assert.deepEqual(eyeAt(p,300).pose.target,[10,4,7]);
  assert.equal(nearestSection([{x:20,y:30},p],10.1,4),p);
});
