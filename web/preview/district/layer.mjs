// One world-space layer for exploration, scene editing and review. The
// scene, camera, controls, dynamic actors and WebGL context belong to the host.
import * as T from "three";
import { selectScene, treeBatches, Stream, reader as worldReader } from "./stream.mjs";
import { library, dispose } from "./materials.mjs";
import {inEnvironment} from "./reflections.mjs";
import {studioSun,radiance,domeVertex,domeFragment} from "./daylight.mjs";

const v=(...xyz)=>new T.Vector3(...xyz);
const up=v(0,0,1);
const angle=Math.PI/180;

export function lights(group,scene,renderer,surfaces,doc,reduced,half){
  const sun=new T.DirectionalLight();
  const dir=v(),axis=v(),top=v();
  const standard=studioSun(doc.light);
  const uniforms={skyMap:{value:surfaces.sky},clearSky:{value:surfaces.fair},
    cumulus:{value:surfaces.scattered},lightVector:{value:dir},
    overcast:{value:0},lowSun:{value:0},heading:{value:0},airTint:surfaces.air.tint};
  const dome=new T.Mesh(new T.BoxGeometry(2,2,2),new T.ShaderMaterial({
    uniforms,vertexShader:domeVertex,fragmentShader:domeFragment,
    side:T.BackSide,depthWrite:false,
  }));
  dome.name="Sky";
  dome.frustumCulled=false;
  dome.renderOrder=105;
  dome.matrixAutoUpdate=false;
  group.add(dome);
  sun.castShadow=true;
  const size=reduced?1536:3072;
  sun.shadow.mapSize.set(size,size);
  Object.assign(sun.shadow.camera,{left:-half,right:half,top:half,bottom:-half,near:1,far:320});
  sun.shadow.camera.up.copy(up);
  sun.shadow.camera.updateProjectionMatrix();
  // Express the receiver offset in world-space texels. The oblique sun
  // otherwise paints parallel bands across nearly horizontal triangles.
  const pitch=2*half/size;
  sun.shadow.bias=-.41*pitch/319;
  group.add(sun,sun.target);
  inEnvironment(sun);
  inEnvironment(dome);
  let target=null,previous;
  function configure(input,raw){
    const now=raw||!input?standard:input;
    const key=[raw,now.bearing,now.height,now.cloud].join("/");
    if(previous===key)return;
    previous=key;
    const r=radiance(now);
    dir.fromArray(r.from);axis.crossVectors(up,dir).normalize();top.crossVectors(dir,axis);
    sun.visible=dome.visible=!raw;
    sun.color.setRGB(...r.tint);
    sun.intensity=r.beam;
    sun.shadow.radius=.93+.64*r.cloud;
    sun.shadow.normalBias=pitch*(1.53*sun.shadow.radius+.35);
    uniforms.overcast.value=r.cloud;
    uniforms.lowSun.value=r.dusk;
    uniforms.heading.value=r.azimuth/360;
    surfaces.air.tint.value.fromArray(r.atmosphere);
    surfaces.air.density.value=r.density;
    surfaces.air.sun.value.copy(dir);
    surfaces.air.beam.value=r.beam;
    scene.background=raw?surfaces.sky:null;
    scene.environment=raw?surfaces.sky:surfaces.scattered;
    scene.environmentIntensity=raw?.82:r.env;
    scene.environmentRotation.set(Math.PI/2,0,(r.azimuth+36)*angle,"XYZ");
    scene.fog.density=.000712+.00084*r.cloud;
    scene.fog.color.setRGB(...r.atmosphere).multiplyScalar(1.14);
    renderer.toneMappingExposure=raw?1.17:r.exposure;
    target=null;
    return true;
  }
  function dispose(){
    sun.shadow.dispose();
    dome.geometry.dispose();
    dome.material.dispose();
  }
  const update=at=>{
    // A stable world-space light grid avoids shimmering as the car travels.
    const x=axis.dot(at),y=top.dot(at),z=dir.dot(at);
    const step=pitch*16;
    const aligned=n=>Math.round(n/step)*step;
    const point=axis.clone().multiplyScalar(aligned(x)).addScaledVector(top,aligned(y))
      .addScaledVector(dir,aligned(z));
    const changed=!target || point.distanceToSquared(target)>.1;
    if(changed){
      target=point;
      sun.target.position.copy(target);
      sun.position.copy(target).addScaledVector(dir,160);
    }
    return changed;
  };
  // Bound each transformed tier-2 crown in light space, independently of
  // the viewing direction. Leave room for a 4 m plan interval and snapping.
  const delta=v(),spheres=new WeakMap();
  const casts=(tree,row)=>{
    let sphere=spheres.get(tree);
    if(!sphere){
      const box=new T.Box3(v(...row.bounds[0]),v(...row.bounds[1]));
      box.min.multiply(v(...tree.scale_m));
      box.max.multiply(v(...tree.scale_m));
      sphere=box.getBoundingSphere(new T.Sphere());
      sphere.center.applyAxisAngle(up,tree.angle_rad).add(v(...tree.base_m));
      spheres.set(tree,sphere);
    }
    delta.subVectors(sphere.center,target);
    const pad=sphere.radius+8;
    return Math.abs(delta.dot(axis))<half+pad && Math.abs(delta.dot(top))<half+pad &&
      Math.abs(delta.dot(dir))<160+pad;
  };
  return {sun,update,casts,configure,dispose,reset:()=>{previous=null;}};
}
// Three uses the source material's map and alphaTest for its depth pass.
// Disable both writes in the main pass so the proxy cannot occlude colour,
// contact AO or picking. Never attach the colour LOD shader to the proxy.
function shadowOnly(street){
  return new T.MeshBasicMaterial({side:street.side,map:street.map,
    alphaTest:street.alphaToCoverage ? .5 : street.alphaTest,colorWrite:false,depthWrite:false});
}

export function vegetation(asset,items,shadow=false){
  const slot=shadow?"caster":"instances";
  // A changing threshold alone does not invalidate either matrix buffer.
  const previous=asset.colours;
  const moved=shadow || previous?.length!==items.length || items.some((item,i)=>item.tree!==previous[i].tree);
  if(!shadow)asset.colours=items;
  const transform=new T.Matrix4(),scale=v();
  for(const block of asset.parts) {
    let mesh=block[slot];
    if(!mesh || mesh.instanceMatrix.count<items.length){
      const capacity=T.MathUtils.ceilPowerOfTwo(Math.max(16,items.length));
      if(mesh){
        mesh.removeFromParent();
        mesh.dispose();
        // Release the old GPU attribute before replacing aLodFade.
        if(!shadow)block.geo.dispose();
      }
      const mat=shadow?(mesh?.material??shadowOnly(block.street)):block.street;
      mesh=new T.InstancedMesh(block.geo,mat,capacity);
      mesh.name=shadow?"Tree shadow":block.label;
      mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
      if(!shadow)block.geo.setAttribute("aLodFade",
        new T.InstancedBufferAttribute(new Float32Array(capacity),1).setUsage(T.DynamicDrawUsage));
      mesh.castShadow=shadow;
      mesh.receiveShadow=!shadow;
      mesh.frustumCulled=false;
      block[slot]=mesh;
    }
    mesh.count=items.length;
    const weights=block.geo.getAttribute("aLodFade");
    for(let i=0;i<items.length;i++){
      if(moved){
        const t=shadow?items[i]:items[i].tree;
        transform.makeRotationZ(t.angle_rad).scale(scale.fromArray(t.scale_m)).setPosition(...t.base_m);
        mesh.setMatrixAt(i,transform);
      }
      if(!shadow)weights.setX(i,items[i].fade);
    }
    if(!shadow)weights.needsUpdate=true;
    if(moved){
      mesh.instanceMatrix.needsUpdate=true;
      mesh.boundingSphere=null;
    }
  }
}

function appearance(scene,sky,doc){
  scene.background=scene.environment=sky;
  // Three inverts the angles while retaining the Euler order. Rotate about
  // local Z first; otherwise the horizon tilts when solar azimuth changes.
  scene.backgroundRotation.set(Math.PI/2,0,(doc.light.azimuth_from_east_deg+36)*angle,"XYZ");
  scene.environmentRotation.copy(scene.backgroundRotation);
  scene.environmentIntensity=.82;
  scene.backgroundIntensity=.91;
  scene.fog=new T.FogExp2(0xc9d7e7,.00129);
}

export async function districtLayer({scene,camera,renderer,doc,reader,signal,reduced,invalidate,optics}){
  const reach=reduced?157:208, near=reach-48, half=reduced?64:96;
  const surfaces=await library(reader,doc,signal,near,Math.min(renderer.capabilities.getMaxAnisotropy(),reduced?4:8),optics,half);
  const group=new T.Group();
  group.name="Roadworld street";
  group.visible=false;
  scene.add(group);
  const lamp=lights(group,scene,renderer,surfaces,doc,reduced,half);
  let lastPose,lastRaw,lastPlan=0,prev=new Set(),prevCasters=new Map();
  let candidates=[],colours=new Set(),history=new Map();
  let dirty=true,changed=true,closed=false,stats;
  const stream=new Stream({decode:surfaces.decode,dispose,limit:(reduced?264:565)*1024*1024,
    parallel:reduced?4:7,changed:()=>{changed=true;invalidate();}});
  const releaseBuffers=()=>{
    // Remove disposal hooks for the old GL objects while their context is
    // still lost. Keep images and geometry arrays to re-upload on restore.
    const held=new Set([surfaces.sky,surfaces.fair,surfaces.scattered]);
    const add=mesh=>{
      if(!mesh?.isMesh)return;
      held.add(mesh.geometry);
      held.add(mesh.material);
      if(mesh.isInstancedMesh)held.add(mesh);
    };
    scene.traverse(add);
    for(const asset of stream.live.values()){
      for(const p of asset.parts){
        add(p.mesh); add(p.instances); add(p.caster);
        held.add(p.street);
        if(p.raw)held.add(p.raw);
      }
    }
    for(const item of held) {
      if(item.isMaterial)for(const tex of Object.values(item))if(tex?.isTexture)held.add(tex);
    }
    lamp.sun.shadow.dispose();
    lamp.sun.shadow.map=null;
    lamp.sun.shadow.mapPass=null;
    held.forEach(obj=>obj.dispose());
  };
  const frustum=new T.Frustum(), aabb=new T.Box3();
  const boundsVisible=([min,max])=>{
    aabb.min.set(min[0]-8,min[1]-8,(min[2]??-20)-4);
    aabb.max.set(max[0]+8,max[1]+8,(max[2]??380)+4);
    return frustum.intersectsBox(aabb);
  };
  const select=(raw,eye,forward,now)=>{
    const offset=eye.z>75?1.34:1;
    const limits=(reduced?[920,398,165,94,42]:[1360,530,252,127,74]).map(x=>x*offset);
    frustum.setFromProjectionMatrix(new T.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse));
    const view={eye:eye.toArray(),visible:boundsVisible,casts:lamp.casts,raw,reduced,reach,near,limits};
    const plan=selectScene(doc,view,stream.ready);
    const {wanted,solids,survey,casters}=plan;
    candidates=plan.candidates;
    const next=new Set();
    function show(row) {
      const tile=stream.use(row);
      for(const part of tile.parts){
        if(!raw && (part.label==="WaterCapture" || part.label==="Transient")) continue;
        part.mesh.material=raw?part.raw:part.street;
        if (!part.mesh.material)throw Error("航测表面缺少纹理或材质。");
        next.add(part.mesh);
      }
    }
    solids.forEach(show);
    survey.forEach(show);
    for(const [row,trees] of casters){
      const asset=stream.use(row), previous=prevCasters.get(row);
      if(previous?.length!==trees.length || trees.some((t,i)=>t!==previous[i])){
        vegetation(asset,trees,true);
        dirty=true;
      }
      for(const part of asset.parts)next.add(part.caster);
    }
    prevCasters=casters;
    for(const obj of prev)if(!next.has(obj)){
      group.remove(obj);
      if(obj.castShadow)dirty=true;
    }
    for(const obj of next)if(!prev.has(obj)){
      if(optics)inEnvironment(obj);
      group.add(obj);
      if(obj.castShadow)dirty=true;
    }
    prev=next;
    stream.plan(wanted);
    lastPose={eye:eye.clone(),forward:forward.clone(),fov:camera.fov,aspect:camera.aspect};
    lastRaw=raw;
    changed=false;
    lastPlan=now;
    return {solids:solids.length,photos:survey.length};
  };
  const drawTrees=(eye,now)=>{
    const batches=treeBatches(candidates,eye.toArray(),reduced,history,now);
    history=batches.history;
    if(batches.settling)invalidate();
    const next=new Set();
    for(const [row,items] of batches.groves){
      const asset=stream.use(row);
      vegetation(asset,items);
      for(const {instances} of asset.parts){
        next.add(instances);
        if(colours.has(instances))continue;
        if(optics)inEnvironment(instances);
        group.add(instances);
      }
    }
    for(const mesh of colours)if(!next.has(mesh))group.remove(mesh);
    colours=next;
  };

  const water=doc.layers.water?.find(row=>row.bounds[0][2]===row.bounds[1][2]);
  let original;
  function enabled(on) {
    if (group.visible===on) return;
    group.visible=on;
    if(on) {
      original={
        toneMapping:renderer.toneMapping, exposure:renderer.toneMappingExposure,
        shadow:renderer.shadowMap.enabled, auto:renderer.shadowMap.autoUpdate,shadowType:renderer.shadowMap.type,
        environment:scene.environment, background:scene.background, fog:scene.fog,
        environmentIntensity:scene.environmentIntensity, backgroundIntensity:scene.backgroundIntensity,
        backgroundRotation:scene.backgroundRotation.clone(),environmentRotation:scene.environmentRotation.clone()
      };
      appearance(scene,surfaces.sky,doc);
      lamp.reset();
      renderer.toneMapping=T.AgXToneMapping;
      renderer.toneMappingExposure=1.17;
      renderer.shadowMap.enabled=true;
      renderer.shadowMap.type=T.PCFShadowMap;
      renderer.shadowMap.autoUpdate=false;
      dirty=changed=true;
    } else {
      renderer.toneMapping=original.toneMapping;
      renderer.toneMappingExposure=original.exposure;
      renderer.shadowMap.enabled=original.shadow;
      renderer.shadowMap.type=original.shadowType;
      renderer.shadowMap.autoUpdate=original.auto;
      renderer.shadowMap.needsUpdate=true;
      for(const k of ["environment","background","fog","environmentIntensity","backgroundIntensity"])scene[k]=original[k];
      scene.backgroundRotation.copy(original.backgroundRotation);
      scene.environmentRotation.copy(original.environmentRotation);
      // A hidden host must stop requesting tiles, including in-flight ones.
      stream.plan(new Map());
      history.clear();
      prevCasters.clear();
      original=null;
    }
  }
  function update({raw=false,pose,state,now=performance.now(),layout=false,playing=false,motion=false}){
    if(!group.visible || closed)return;
    const eye=camera.position;
    const forward=camera.getWorldDirection(v());
    const moved=!lastPose || lastPose.eye.distanceToSquared(eye)>16 ||
      lastPose.forward.dot(forward)<.998 || Math.abs(lastPose.fov-camera.fov)>.62 ||
      lastPose.aspect!==camera.aspect;
    if(lamp.configure(state.daylight,raw))changed=true;
    const snapped=lamp.update(eye);
    if(changed || layout || moved || raw!==lastRaw || (playing && now-lastPlan>200)){
      stats=select(raw,eye,forward,now);
    }
    surfaces.contact(pose,state);
    drawTrees(eye,now);
    lamp.sun.shadow.needsUpdate=dirty || motion || snapped;
    renderer.shadowMap.autoUpdate=false;
    renderer.shadowMap.needsUpdate=!raw && lamp.sun.shadow.needsUpdate;
    dirty=false;
    return {...stats,trees:history.size,...stream.status()};
  }
  function close(){
    if(closed)return;
    enabled(false);
    closed=true;
    group.removeFromParent();
    stream.close();
    lamp.dispose();
    surfaces.close();
  }
  const lake=()=>water&&stream.ready(water)?stream.live.get(water.key)?.parts.find(p=>p.label==="Water")?.mesh:null;
  return {enabled,update,close,releaseBuffers,lake,visible:()=>prev,retry:()=>stream.retry(),errors:stream.errors};
}

function shadowPose(ego,npc){
  const origin=[0,0,-1e4,0,0,0,1];
  const [x,y,z,qx,qy,qz,qw]=ego||origin;
  const [ox,oy,oz,oqx,oqy,oqz,oqw]=npc||origin;
  return {x,y,z,qx,qy,qz,qw,ox,oy,oz,oqx,oqy,oqz,oqw};
}

// Adapt to an existing OrbitControls viewer. Switching the surface never
// changes the controller, contact raycaster, recorded poses, or actor IDs.
export async function attachDistrict(world,context) {
  const {renderer,camera,signal,invalidate}=context;
  const reader=worldReader(world);
  const doc=await RW.json(reader.location(),undefined,signal);
  if(doc?.schema!=="roadworld.district.v1" || doc.id!==world.id)throw Error("世界与街区目录不匹配。");
  const layer=await districtLayer({...context,doc,reader,reduced:(navigator.deviceMemory??8)<6});
  let visible=false;
  const toggle=(on)=>{
    if(visible===on)return;
    visible=on;
    layer.enabled(on);
    if(!on)delete renderer.domElement.dataset.district;
    invalidate();
  };
  function draw(ego,npc){
    if(!visible)return;
    const state={mode:npc?"pair":"tour",shot:!ego};
    const info=layer.update({state,pose:shadowPose(ego,npc),
      playing:true,motion:true});
    renderer.domElement.dataset.district=JSON.stringify(info);
    return info;
  }
  return {doc,toggle,draw,close:layer.close,retry:layer.retry,releaseBuffers:layer.releaseBuffers};
}
