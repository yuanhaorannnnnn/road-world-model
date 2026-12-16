// One world-space layer for exploration, scene editing and review. The
// scene, camera, controls, dynamic actors and WebGL context belong to the host.
import * as T from "three";
import { selectScene, Stream, reader as worldReader } from "./stream.mjs";
import { library, dispose } from "./materials.mjs";
import {inEnvironment} from "./reflections.mjs";
import {studioSun,radiance,domeVertex,domeFragment} from "./daylight.mjs";

const v=(...xyz)=>new T.Vector3(...xyz);
const up=v(0,0,1);
const angle=Math.PI/180;

function lights(group,scene,renderer,surfaces,doc,reduced){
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
  Object.assign(sun.shadow.camera,{left:-54,right:54,top:54,bottom:-54,near:1,far:260});
  sun.shadow.camera.up.copy(up);
  sun.shadow.camera.updateProjectionMatrix();
  // Express the receiver offset in world-space texels. The oblique sun
  // otherwise paints parallel bands across nearly horizontal triangles.
  const pitch=108/size;
  sun.shadow.bias=-.41*pitch/259;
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
  }
  function dispose(){
    sun.shadow.dispose();
    dome.geometry.dispose();
    dome.material.dispose();
  }
  const update=(at,dirty)=>{
    // A stable world-space light grid avoids shimmering as the car travels.
    const x=axis.dot(at),y=top.dot(at),z=dir.dot(at);
    const step=108/size*128;
    const aligned=n=>Math.round(n/step)*step;
    const point=axis.clone().multiplyScalar(aligned(x)).addScaledVector(top,aligned(y))
      .addScaledVector(dir,aligned(z));
    const changed=!target || point.distanceToSquared(target)>.1;
    if(changed){
      target=point;
      sun.target.position.copy(target);
      sun.position.copy(target).addScaledVector(dir,143);
    }
    sun.shadow.needsUpdate=dirty || changed;
  };
  return {sun,update,configure,dispose,reset:()=>{previous=null;}};
}
function vegetation(asset,trees){
  for(const block of asset.parts) {
    if(!block.instances || block.instances.instanceMatrix.count<trees.length) {
      if(block.instances){
        block.instances.removeFromParent();
        block.instances.dispose();
      }
      const mesh=new T.InstancedMesh(block.geo,block.street,T.MathUtils.ceilPowerOfTwo(Math.max(16,trees.length)));
      mesh.name=block.label;
      mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
      mesh.castShadow=mesh.receiveShadow=true;
      mesh.frustumCulled=false;
      block.instances=mesh;
    }
    const mesh=block.instances;
    mesh.count=trees.length;
    const transform=new T.Matrix4();
    for(let i=0;i<trees.length;i++){
      const t=trees[i];
      transform.makeRotationZ(t.angle_rad).scale(v(...t.scale_m)).setPosition(...t.base_m);
      mesh.setMatrixAt(i,transform);
    }
    mesh.instanceMatrix.needsUpdate=true;
    mesh.boundingSphere=null;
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
  const reach=reduced?157:208, near=reach-48;
  const surfaces=await library(reader,doc,signal,near,Math.min(renderer.capabilities.getMaxAnisotropy(),reduced?4:8),optics);
  const group=new T.Group();
  group.name="Roadworld street";
  group.visible=false;
  scene.add(group);
  const lamp=lights(group,scene,renderer,surfaces,doc,reduced);
  let lastPose,lastRaw,lastPlan=0,prev=new Set(),prevGrove="";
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
        add(p.mesh); add(p.instances);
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
    const view={eye:eye.toArray(),visible:boundsVisible,raw,reduced,reach,near,limits};
    const {wanted,solids,survey,groves}=selectScene(doc,view,stream.ready);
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
    const grove=[...groves].map(([row,trees])=>row.key+trees.map(t=>t.id).join("|")).join("/");
    if(prevGrove!==grove)dirty=true;
    for(const [row,trees] of groves) {
      const asset=stream.use(row);
      if(prevGrove!==grove) vegetation(asset,trees);
      for(const part of asset.parts)next.add(part.instances);
    }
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
    prevGrove=grove;
    stream.plan(wanted);
    lastPose={eye:eye.clone(),forward:forward.clone(),fov:camera.fov,aspect:camera.aspect};
    lastRaw=raw;
    changed=false;
    lastPlan=now;
    return {solids:solids.length,photos:survey.length,trees:[...groves.values()].reduce((s,x)=>s+x.length,0)};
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
      original=null;
    }
  }
  function update({raw=false,pose,state,now=performance.now(),layout=false,playing=false,motion=false,focus}){
    if(!group.visible || closed)return;
    const eye=camera.position;
    const forward=camera.getWorldDirection(v());
    const moved=!lastPose || lastPose.eye.distanceToSquared(eye)>16 ||
      lastPose.forward.dot(forward)<.998 || Math.abs(lastPose.fov-camera.fov)>.62 ||
      lastPose.aspect!==camera.aspect;
    if(changed || layout || moved || raw!==lastRaw || (playing && now-lastPlan>200)){
      stats=select(raw,eye,forward,now);
    }
    surfaces.contact(pose,state);
    lamp.configure(state.daylight,raw);
    lamp.update(focus,dirty||motion);
    renderer.shadowMap.autoUpdate=false;
    renderer.shadowMap.needsUpdate=!raw && lamp.sun.shadow.needsUpdate;
    dirty=false;
    return {...stats,...stream.status()};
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
  function draw(ego,npc,focus){
    if(!visible)return;
    const state={mode:npc?"pair":"tour",shot:!ego};
    const info=layer.update({state,pose:shadowPose(ego,npc),
      playing:true,motion:true,focus:focus || camera.position});
    renderer.domElement.dataset.district=JSON.stringify(info);
    return info;
  }
  return {doc,toggle,draw,close:layer.close,retry:layer.retry,releaseBuffers:layer.releaseBuffers};
}
