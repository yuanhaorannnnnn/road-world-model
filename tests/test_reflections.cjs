const test = require("node:test");
const assert = require("node:assert/strict");
const optics = () => import("../web/preview/district/reflections.mjs");
const near = (a,b) => assert.ok(Math.abs(a-b)<2e-8, a+" differs from "+b);

function library(t){
  try {
    return require(require.resolve("three",{paths:[__dirname+"/../web/preview"]}));
  } catch (e){
    if(e.code!=="MODULE_NOT_FOUND")throw e;
    t.skip("Install web/preview dependencies to test Three.js camera and target state");
  }
}

test("Oblique lake plane preserves the image and rejects objects underwater",async t=>{
  const T=library(t);if(!T)return;
  const {lakeView}=await optics();
  const v=(...a)=>new T.Vector3(...a);
  for(const height of [.45,9,72])for(const shift of [0,.47,-.29]){
    const water=5.74,y=-193;
    const camera=new T.PerspectiveCamera(54,1.8,.21,23000);
    const reflected=new T.PerspectiveCamera(),uv=new T.Matrix4();
    camera.up.set(0,0,1);
    camera.position.set(-670,y-56,water+height);
    camera.lookAt(v(-662,y,water));
    camera.updateMatrixWorld();
    camera.projectionMatrix.elements[8]=shift;
    camera.projectionMatrix.elements[9]=-.11;
    assert.ok(lakeView(camera,water,reflected,uv));
    near(reflected.position.z,water-height);
    const q=v(-652,y+5,water);
    const reflectedPixel=q.clone().applyMatrix4(uv),pixel=q.clone().project(camera);
    near(pixel.x,-reflectedPixel.x);
    near(pixel.y,reflectedPixel.y);
    assert.ok(q.clone().add(v(0,0,.18)).project(reflected).z>=-1);
    assert.ok(q.clone().sub(v(0,0,.18)).project(reflected).z< -1);
    camera.position.z=water+.01;
    assert.equal(lakeView(camera,water,reflected,uv),false);
  }
});

test("Offscreen views are complete before use, settle at rest and drop stale light on change",async t=>{
  const T=library(t);if(!T)return;
  const {surrounding,bindings,inEnvironment}=await optics();
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(44,1.7,.21,23000);
  const car=new T.Group(),buildings=new T.Group(),water=new T.Group();
  water.name="Water";
  inEnvironment(buildings);inEnvironment(water);
  let active=null,requests=0,faces=[],fail=false;
  const u=bindings(),original={};
  const renderer={shadowMap:{needsUpdate:true},getActiveCubeFace:()=>0,getActiveMipmapLevel:()=>0,
    getRenderTarget:()=>original,setRenderTarget:(target,n)=>{active=target;if(target!==original)faces.push(n);},
    render(s,c){
      assert.equal(s,scene);assert.ok(c.layers.test(buildings.layers));
      assert.ok(c.layers.test(water.layers));assert.equal(c.layers.test(car.layers),false);
      assert.equal(u.local.rwSurround.value,null);
      assert.equal(renderer.shadowMap.needsUpdate,false);
      if(fail)throw Error("interrupted");
    }};
  const controller=surrounding(renderer,scene,camera,u,()=>requests++);
  const state={reflections:true,version:"street",lens:"follow",daylight:{height:25,bearing:216,cloud:2}};
  const pose={x:0,y:0,z:4};
  function run(ready=true){
    controller.begin(state,pose,ready,null);
    const stats=controller.finish(state,ready);
    if(stats?.pending){
      assert.equal(active,original);assert.ok(renderer.shadowMap.needsUpdate);
    }
    return stats;
  }
  assert.equal(run(false).faces,0);
  for(let i=0;i<3;i++)assert.equal(run().local,false);
  assert.deepEqual(faces,[0,1,2,3,4,5]);
  assert.equal(requests,3);
  assert.deepEqual(run(),{local:true,water:false,pending:false,faces:0,cycles:1});
  assert.equal(run().pending,false);
  assert.equal(requests,3);
  state.daylight.height=48;
  assert.equal(run().local,false);
  state.version="survey";assert.equal(run(),null);
  assert.equal(u.local.rwSurround.value,null);
  state.version="street";state.playing=true;
  assert.equal(run().faces,1);
  for(let i=1;i<6;i++)run();
  assert.equal(run().local,true);
  pose.x=41;fail=true;
  assert.throws(run,/interrupted/);assert.equal(active,original);
  assert.ok(renderer.shadowMap.needsUpdate);
  controller.close();controller.close();
  assert.equal(u.local.rwSurround.value,null);
});

test("Moving probe cross-fades cleanly across two cubemaps without overwriting either",async t=>{
  const T=library(t);if(!T)return;
  const {surrounding,bindings}=await optics();
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(44,1.7,.21,23000);
  const u=bindings(),original={},seenTargets=new Set();
  const renderer={shadowMap:{needsUpdate:true},getActiveCubeFace:()=>0,getActiveMipmapLevel:()=>0,
    getRenderTarget:()=>original,setRenderTarget:(target)=>{if(target&&target!==original)seenTargets.add(target);},
    render(){
      assert.equal(u.local.rwSurround.value,null);
      assert.equal(u.local.rwSurroundPrev.value,null);
    }};
  const c=surrounding(renderer,scene,camera,u,()=>{});
  const state={reflections:true,version:"street",lens:"follow",playing:true,daylight:{height:25,bearing:216,cloud:2}};
  const pose={x:0,y:0,z:4};
  const step=()=>{c.begin(state,pose,true,null);return c.finish(state,true);};
  // Complete first probe at x=0 (6 frames while moving)
  for(let i=0;i<6;i++)step();
  const firstTex=u.local.rwSurround.value;
  assert.ok(firstTex);
  // Move 5 m to trigger second probe; complete it
  pose.x=5;
  for(let i=0;i<6;i++)step();
  const secondTex=u.local.rwSurround.value;
  assert.ok(secondTex&&secondTex!==firstTex);
  // Immediately after commit, rwSurroundPrev holds the first probe and rwBlend starts at 0
  assert.equal(u.local.rwSurroundPrev.value,firstTex);
  assert.equal(u.local.rwBlend.value,0);
  // On next frame, rwBlend advances smoothly strictly inside (0, 1) and never hard-snaps to 1
  c.begin(state,pose,true,null);
  assert.ok(u.local.rwBlend.value>0&&u.local.rwBlend.value<1);
  assert.ok(u.local.rwReflect.value>0&&u.local.rwReflect.value<=1);
  // Starting a 3rd probe while blending must allocate a 3rd distinct render target
  pose.x=10;
  c.begin(state,pose,true,null);
  c.finish(state,true);
  assert.equal(seenTargets.size,3);
  // Smooth distance fade instead of hard 1->0 blackout at 21 m
  pose.x=26; // 21 m from second probe at x=5
  c.begin(state,pose,true,null);
  assert.ok(u.local.rwReflect.value>0&&u.local.rwReflect.value<1);
  c.close();
});
