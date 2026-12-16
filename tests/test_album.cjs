const test = require("node:test");
const assert = require("node:assert/strict");
const get = () => import("../web/preview/district/album.mjs");
test("Filmstrip follows road distance, retains same-station order and omits paired references",async()=>{
  const {visibleShots}=await get();
  const items={cover:{station:200,compare:"photo"},lab:{station:23},
    close:{station:23},photo:{station:200},end:{station:6800}};
  assert.deepEqual(visibleShots(items),["lab","close","cover","end"]);
});
test("Both photographs keep the same cursor anchor as magnification changes",async()=>{
  const {zoomAround,constrainZoom}=await get();
  const initial=constrainZoom(1),x=.22,y=-.384;
  const state=zoomAround(initial,2,x,y);
  assert.equal((x-state.x)/state.z,x);
  assert.equal((y-state.y)/state.z,y);
  const last=zoomAround(state,10,x,y);
  assert.equal(last.z,4);
  assert.equal((x-last.x)/last.z,x);
  assert.equal((y-last.y)/last.z,y);
  assert.deepEqual(zoomAround(last,.25,x,y),initial);
});
test("Dragging at any supported magnification never reveals the letterbox",async()=>{
  const {constrainZoom}=await get();
  for(const z of [.01,1,1.1,2,4,12]){
    const v=constrainZoom(z,2,-1.719);
    assert.equal(v.z/2-v.x,.5);
    assert.equal(v.z/2+v.y,.5);
  }
});
