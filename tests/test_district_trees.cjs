const test=require("node:test");
const assert=require("node:assert/strict");
const district=name=>import("../web/preview/district/"+name+".mjs");
const three=()=>import("../web/preview/node_modules/three/build/three.module.js");
const tiers=[0,1,2].map(key=>({key,bounds:[[-.6,-.6,0],[.6,.6,1]]}));
const tree={id:"oak.1",family:"oak",base_m:[0,0,0],scale_m:[7,8,15],angle_rad:.7};
const doc={instances:[tree],trees:{oak:tiers},layers:{},survey:{roots:[]},
  light:{azimuth_from_east_deg:211,altitude_deg:33}};
function view(r,reduced=false){
  return {eye:[r,0,0],reach:reduced?157:208,reduced,visible:()=>true,casts:()=>true};
}
const weights=batch=>[...batch.groves].map(([row,items])=>[row.key,items[0].fade]);

test("Desktop and reduced tree rings partition every Bayer sample at draw cadence",async()=>{
  const {selectScene,treeBatches}=await district("stream");
  for(const [reduced,a,b,c,d,end] of [[false,20,34,64,88,208],[true,12,20,34,50,157]]){
    const {candidates}=selectScene(doc,view(25,reduced),()=>true);
    const at=r=>weights(treeBatches(candidates,[r,0],reduced));
    for(const [lo,hi,tier] of [[a,b,0],[c,d,1]]){
      assert.deepEqual(at(lo),[[tier,1]]);
      assert.deepEqual(at(hi),[[tier+1,1]]);
      assert.deepEqual(at((lo+hi)/2),[[tier,.5],[tier+1,-.5]]);
      let prev=1;
      for(let k=1;k<100;k++){
        const [[i,w],[j,inverse]]=at(lo+(hi-lo)*k/100);
        assert.equal(i,tier); assert.equal(j,tier+1);
        assert.ok(w<prev && prev-w<.016 && w===-inverse);
        for(let p=0;p<16;p++){
          const keep=f=>((p+.5)/16<Math.abs(f))!==(f<0);
          assert.notEqual(keep(w),keep(inverse));
        }
        prev=w;
      }
    }
    assert.deepEqual(at(end-48),[[2,1]]);
    assert.deepEqual(at(end-24),[[2,.5]]);
    assert.deepEqual(at(end),[]);
  }
});

test("Downloads keep a full fallback, pin both rows and settle while stopped",async()=>{
  const {selectScene,treeBatches}=await district("stream");
  const v=view(27);
  const plan=keys=>selectScene(doc,v,r=>keys.includes(r.key));
  for(const keys of [[0],[1],[2],[0,2]]){
    const {candidates,wanted}=plan(keys);
    assert.deepEqual([...wanted.keys()].sort(),[0,1,2]);
    assert.ok(wanted.get(1).cost>=64);
    const batch=treeBatches(candidates,v.eye,false);
    assert.deepEqual(weights(batch),[[keys[0],1]]);
  }
  let batch=treeBatches(plan([2]).candidates,v.eye,false);
  for(let i=1;i<=30;i++){
    const before=batch.history.get(tree).level;
    batch=treeBatches(plan(i<4?[0,2]:[0,1,2]).candidates,v.eye,false,batch.history,i*24);
    assert.ok(Math.abs(batch.history.get(tree).level-before)<.101);
    assert.ok(batch.groves.size>0);
  }
  assert.equal(batch.settling,false);
  assert.deepEqual(weights(batch),[[0,.5],[1,-.5]]);
});

test("Off-screen casters stay on tier 2 across both cuts, independent of colour visibility",async()=>{
  const {selectScene}=await district("stream");
  for(const d of [19,24.9,25.1,34,53.9,54.1,72.9,73.1,89,105]){
    const v=view(d);
    v.visible=()=>false;
    const {casters,wanted,candidates}=selectScene(doc,v,()=>true);
    assert.deepEqual([...casters],[[tiers[2],[tree]]]);
    assert.ok(wanted.has(2));
    if(d>55)assert.equal(candidates.length,0);
    assert.equal(selectScene(doc,v,r=>r.key!==2).casters.size,0);
    assert.equal(selectScene(doc,{...v,raw:true},()=>true).casters.size,0);
  }
});

test("Tree shader and shadow proxy have separate masks, matrices and lifetimes",async()=>{
  const T=await three();
  const {vegetation}=await district("layer");
  const {districtSurface,dispose}=await district("materials");
  const street=new T.MeshStandardMaterial({map:new T.Texture(),alphaToCoverage:true,side:T.DoubleSide});
  districtSurface(street,160,96,true,false);
  const shader={...T.ShaderLib.standard};
  street.onBeforeCompile(shader);
  assert.match(shader.vertexShader,/vLodFade=aLodFade/);
  assert.match(shader.fragmentShader,/keep==\(vLodFade<0\./);
  assert.doesNotMatch(shader.fragmentShader,/USE_INSTANCING/);
  const block={street,geo:new T.BoxGeometry(),label:"Foliage"};
  const asset={parts:[block],images:new Map()};
  vegetation(asset,[tree],true);
  const caster=block.caster;
  const snapshot=caster.instanceMatrix.array.slice();
  assert.ok(caster.castShadow && !caster.material.colorWrite && !caster.material.depthWrite);
  assert.equal(caster.material.map,street.map);
  assert.equal(caster.material.alphaTest,.5);
  for(const n of [1,18,2]){
    vegetation(asset,Array.from({length:n},()=>({tree,fade:-.25})));
    const {instances}=block;
    assert.ok(!instances.castShadow && instances.receiveShadow);
    const fade=instances.geometry.getAttribute("aLodFade");
    assert.ok(fade.isInstancedBufferAttribute && fade.itemSize===1);
    assert.equal(fade.getX(n-1),-.25);
    assert.equal(caster.count,1);
    assert.deepEqual(caster.instanceMatrix.array,snapshot);
  }
  let released=0;
  for(const x of [caster,caster.material,block.instances])x.addEventListener("dispose",()=>released++);
  dispose(asset);
  assert.equal(released,3);
});

test("Directional shadow grid is texel aligned and receivers fade inside every side",async()=>{
  const T=await three();
  const {lights}=await district("layer");
  const {districtSurface}=await district("materials");
  for(const [reduced,half,size] of [[false,96,3072],[true,64,1536]]){
    const scene=new T.Scene();
    scene.fog=new T.FogExp2();
    const air={tint:{value:new T.Vector3()},sun:{value:new T.Vector3()},density:{},beam:{}};
    const lamp=lights(new T.Group(),scene,{},{air},doc,reduced,half);
    lamp.configure(null,false);
    const {sun}=lamp;
    assert.equal(sun.shadow.mapSize.x,size);
    assert.equal(sun.shadow.camera.left,-half);
    const step=2*half/size*16;
    for(let i=0;i<240;i++){
      const eye=new T.Vector3(i*.5,0,1);
      const prev=sun.target.position.clone();
      lamp.update(eye);
      const delta=sun.target.position.distanceTo(prev)/step;
      assert.ok(Math.abs(delta**2-Math.round(delta**2))<1e-9);
      assert.ok(sun.target.position.distanceTo(eye)+half-6+3*step/16<half);
      if(i<140)assert.ok(lamp.casts(tree,tiers[2]));
    }
    const mat=new T.MeshStandardMaterial(),shader={...T.ShaderLib.standard};
    districtSurface(mat,reduced?109:160,half,false,true);
    mat.onBeforeCompile(shader);
    assert.ok(shader.fragmentShader.includes(
      `directionalLightShadow.shadowIntensity*(1.-smoothstep(${half-26}.,${half-6}.,length(vViewPosition)))`));
    assert.match(shader.fragmentShader,/rwThreshold\(\)>=1\.-smoothstep/);
    lamp.dispose();
  }
});
