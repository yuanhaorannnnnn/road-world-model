const { test } = require("node:test");
const assert = require("node:assert/strict");
const core = import("../web/preview/district/roof-model.mjs");

function fixture() {
  const data = [
    [0, 0, 20, 4.1, 4.13, 4.22, .18, .21, 4.1],
    [.25, .25, 20, 4.1, 36, 4.15, 0, -.23, 4],
    [.5, .5, 20, 4.1, 36, NaN, NaN, NaN, 4.1],
    [.75, .75, 20, NaN, NaN, NaN, NaN, NaN, NaN],
  ];
  const buildings = [{id:"A",egid:1}];
  const line = {id:"A",a:[0,20],b:[.75,20],tag:"span",start:0,count:4,hits:[3,3,2,3,3,2],multiple:2,peak:[1,-32]};
  const h = {
    schema:"roadworld.roof-profiles.v1",encoding:"float64-le",size:512,radius_m:.4,
    crossings:{encoding:"uint32-prefix-float64-le",entries:6,merge_m:.000001,sha256:"a".repeat(64)},
    columns:"s x y solid aerial return return_dx return_dy model".split(" "),step_m:.25,
    rows:4,plates:[{id:"A",region:[-16,5,38.4]}],lines:[line],classification:6,mesh_level:14,
    sources:{},sha256:"b".repeat(64)
  };
  const body = new Float64Array(data.flat()).buffer;
  const layers = new ArrayBuffer(20+8*6);
  new Uint32Array(layers,0,5).set([0,1,4,6,6]);
  const value = new DataView(layers);
  [4.13,36,34,4.12,36,4.19].forEach((z,i)=>value.setFloat64(20+8*i,z,true));
  return {h,buildings,line,body,layers};
}

test("the first surface is not replaced even when the bottom is closer to the model",async()=>{
  const {h,line,buildings,body,layers}=fixture();
  const {roofIndex,decodeRoof,nextGroup,pickOnTransect,exportProfile}=await core;
  const index=roofIndex(h,buildings);
  assert.equal(index.highest.id,"A");
  assert.equal(index.samples,4);
  assert.equal(index.multiple,2);
  const stack=decodeRoof(h,body,layers)(line);
  assert.equal(stack.peak,1);
  assert.equal(stack.points[1].difference,-32);
  assert.deepEqual(stack.points[1].layers,[36,34,4.12]);
  assert.equal(stack.points[3].difference,null);
  assert.equal(nextGroup(stack.points,3,p=>p.layers.length>1),1);
  assert.equal(nextGroup(stack.points,1,p=>p.layers.length>1),1);
  assert.equal(pickOnTransect(line,.51,-40),2);
  assert.equal(pickOnTransect(line,-.53,60),0);
  assert.equal(pickOnTransect(line,1.5,1),3);
  const file=exportProfile({id:"test",version:"rev"}, {structures:{profiles:h}, origin:[2,4,7]},
     index.groups.get("A"),stack,1,"lower");
  assert.equal(file.points[1].model_minus_first_m,-32);
  assert.deepEqual(file.points[1].return_2024_m,[.25,19.77,4.15]);
  assert.deepEqual(file.points[3].aerial_layers_m,[]);
  assert.equal(file.points[3].return_2024_m,null);
  assert.equal(file.points[3].street_model_m,null);
});

test("no crossing, offset or peak can be silently relabelled",async()=>{
  const {roofIndex,decodeRoof}=await core;
  for(const mutate of [
    f=>f.h.lines[0].hits[0]--,
    f=>f.h.lines[0].peak[1]=0,
    f=>f.line.b[0]=.6,
    f=>new DataView(f.layers).setFloat64(28,34,true),
    f=>new DataView(f.layers).setUint32(4,2,true),
    f=>new Float64Array(f.body)[15]=.42,
    f=>f.h.plates[0].id="B",
    f=>f.h.lines.push(f.line),
    f=>f.h.columns[3]="height",
    f=>f.h.crossings.entries=7,
    f=>f.line.start=1,
  ]){
    const f=fixture();
    mutate(f);
    assert.throws(()=>{roofIndex(f.h,f.buildings);decodeRoof(f.h,f.body,f.layers)(f.line);},/建筑记录/);
  }
});

test("selected supplemental sections never change automatic totals or ordering",async()=>{
  const {h,line,buildings}=fixture(),{roofIndex}=await core;
  h.lines.push({...line,start:4,tag:"section-1",peak:[1,-200]});
  h.rows=8;
  const index=roofIndex(h,buildings);
  assert.equal(index.samples,4);
  assert.equal(index.multiple,2);
  assert.equal(index.highest.peak[1],-32);
});
