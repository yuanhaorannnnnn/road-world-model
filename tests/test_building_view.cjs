const test=require("node:test");
const assert=require("node:assert/strict");
const view = (name) => import("../web/preview/district/" + name + ".mjs");

test("A face identifies a building within an atlas, never the adjacent parcel",async()=>{
  const {identify,taggedFaces}=await view("structure-model");
  const tag=r=>taggedFaces({extras:{building_spans:r}},10);
  const spans=tag([[0,3,"left"],[5,10,"right"]]);
  assert.equal(identify(spans,2),"left");
  assert.equal(identify(spans,3),null);
  assert.equal(identify(spans,5),"right");
  assert.equal(identify(spans,10),null);
  assert.deepEqual(taggedFaces({},12),[]);
  for(const bad of [[[7,11,"a"]],[[0,6,"a"],[5,7,"b"]],[[0,1.5,"text"]],[[0,2,"../a"]]])
    assert.throws(()=>tag(bad));
});

test("An address, registry number, or alternative German spelling finds one consistent solid",async()=>{
  const {structureBook,structureKey}=await view("structure-model");
  const {viewpoint}=await view("elevation-model");
  const left={id:"edge",egid:314,addresses:["Bürkliplatz 1","Talstrasse 2"],survey_m:42,
    registry:{status:1004,use:1220},framing:{pose:{eye:[1,2,3]}}};
  const right={id:"gone",egid:354,addresses:[],survey_m:103,registry:{status:1007,removed:2018,use:1122}};
  const doc={plates:{},structures:{items:[left,right]},elevations:{items:[{id:"mark",gid:"edge"}]}};
  const index=structureBook(doc);
  for(const s of ["buerkli","burkli","Bürkliplatz1","Talstraße 2","办公","314"]){
    assert.deepEqual(index.search(s),[left]);
  }
  assert.deepEqual(index.search("","views"),[left]);
  assert.deepEqual(index.search("","retired"),[right]);
  assert.deepEqual(index.search("354"),[right]);
  assert.equal(index.nearby(87),right);
  assert.equal(index.nearby(45,"retired"),right);
  const visit=viewpoint(doc,structureKey(left));
  assert.equal(visit.structure,left.id);
  assert.equal(visit.pose,left.framing.pose);
  assert.equal(viewpoint(doc,"building:nope"),null);
});
