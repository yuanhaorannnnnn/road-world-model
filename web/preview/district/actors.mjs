import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { adjust } from "./materials.mjs";
import { specular } from "./reflections.mjs";
import { shiftPoint } from "./tracks.mjs";

export function position(p, other=false) {
  return other ? new T.Vector3(p.ox,p.oy,p.oz) : new T.Vector3(p.x,p.y,p.z);
}
export function rotation(p, other=false) {
  const q=new T.Quaternion();
  return other?q.set(p.oqx,p.oqy,p.oqz,p.oqw):q.set(p.qx,p.qy,p.qz,p.qw);
}
function penumbra(z){
  const plane=new T.Mesh(new T.PlaneGeometry(6.34,3.15),new T.ShaderMaterial({
    transparent:true,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1,
    vertexShader:`
      varying vec2 q;
      void main(){
        q=uv*2.-1.;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
      }`,
    fragmentShader:`
      varying vec2 q;
      void main(){
        vec2 xy=abs(q);
        vec2 d=max(xy-vec2(.41,.23),vec2(0.));
        float shade=exp(-7.3*dot(d,d))*(1.-smoothstep(.61,.99,max(xy.x,xy.y)));
        gl_FragColor=vec4(.012,.018,.029,shade*.59);
        #include <colorspace_fragment>
      }`
  }));
  plane.position.z=z;
  return plane;
}
function rig(root,role) {
  const body=root.getObjectByName(role);
  const ego=role==="ego";
  const wheels=[],lamps=[];
  if(!body || !body.userData.radius_m)throw Error("缺少可动模型。");
  body.traverse(obj=>{
    if(Number.isInteger(obj.userData.axle)) wheels.push(obj);
    if(!obj.isMesh)return;
    obj.castShadow=obj.receiveShadow=true;
    if(["Enamel","Tail","Strip"].includes(obj.material.name)) {
      obj.material=obj.material.clone();
      if(obj.material.name==="Enamel"){
        obj.material.color.set(ego?"#e4ebf1":"#396684");
        obj.material.roughness=.228;
        obj.material.metalness=.43;
      } else lamps.push(obj.material);
    }
  });
  if(wheels.length!==4)throw Error("车轮节点不完整。");
  // Wheel nodes are in the chassis basis. Preserve the authored positions
  // for older traces, and use measured hub positions when recorded.
  for(const w of wheels)w.userData.nominal=w.position.toArray();
  const shadow=penumbra(ego?-.537:-.615);
  body.add(shadow);
  function move(p,metres) {
    body.position.copy(position(p,!ego));
    body.quaternion.copy(rotation(p,!ego));
    const inverse=body.quaternion.clone().normalize().invert();
    for(const wheel of wheels){
      const nominal=wheel.userData.nominal;
      const index=2*wheel.userData.axle+(nominal[1]<0?1:0);
      const x="w"+index;
      if(ego&&p.wheelMatrices){
        const wheelFrame=p.wheelMatrices[index];
        wheel.position.setFromMatrixPosition(wheelFrame).sub(body.position).applyQuaternion(inverse);
        wheel.quaternion.setFromRotationMatrix(wheelFrame).premultiply(inverse).normalize();
        continue;
      }
      if(ego&&Number.isFinite(p[x+"x"])){
        wheel.position.set(p[x+"x"],p[x+"y"],p[x+"z"]).sub(body.position).applyQuaternion(inverse);
      }else wheel.position.fromArray(nominal);
      wheel.rotation.set(0,metres/body.userData.radius_m,ego && wheel.userData.axle===0?p.steer:0,"ZYX");
    }
    for(const lamp of lamps) lamp.emissiveIntensity=(lamp.name==="Strip" ? .83 : .13)+(ego?Math.min(4,p.brake*8):0);
  }
  return {body,move,shadow,wheels};
}

// The tyre rotates about local Y. Preserve the suspension's complete hub
// transform, but keep the brake calliper aligned to the steered axle.
function detailedWheels(model,unit,dimensions) {
  const rolling=model.getObjectByName("rolling"),fixed=model.getObjectByName("upright");
  if(!rolling&&!fixed)return ()=>{};
  if(!rolling||!fixed)throw Error("近景车轮缺少配套部件。");
  const axis=new T.Vector3(0,1,0),temp=new T.Vector3();
  const radius=unit.body.userData.radius_m;
  const width=dimensions?.half_width_m??(unit.body.name==="ego"?.158:.14);
  const pairs=unit.wheels.map(hub=>{
    const side=hub.userData.nominal[1]>0?1:-1;
    function mount(template){
      const part=template.clone(true);
      part.scale.set(radius,side*width,radius);
      part.traverse(p=>{
        if(p.isMesh)p.castShadow=p.receiveShadow=true;
      });
      unit.body.add(part);
      return part;
    }
    return {hub,tire:mount(rolling),brake:mount(fixed)};
  });
  return (eye,focus)=>{
    const near=focus||eye&&eye.distanceToSquared(unit.body.position)<17*17;
    for(const {hub,tire,brake} of pairs){
      hub.visible=!near;tire.visible=brake.visible=!!near;
      if(!near)continue;
      tire.position.copy(hub.position);brake.position.copy(hub.position);
      tire.quaternion.copy(hub.quaternion);
      brake.quaternion.setFromUnitVectors(axis,temp.copy(axis).applyQuaternion(hub.quaternion));
    }
  };
}
// A translucent overlay marks an earlier experiment. It has no collider,
// lighting contribution, penumbra or sensor identity in the current one.
function referenceCar(template){
  const body=template.clone(true);
  const mat=new T.ShaderMaterial({
    transparent:true,depthWrite:false,toneMapped:false,
    vertexShader:`varying float edge;
      void main(){
        vec4 v=modelViewMatrix*vec4(position,1.);
        edge=1.-clamp(dot(normalize(normalMatrix*normal),normalize(-v.xyz)),0.,1.);
        gl_Position=projectionMatrix*v;
      }`,
    fragmentShader:`varying float edge;
      void main(){
        gl_FragColor=vec4(mix(vec3(.066,.38,.68),vec3(.42,.88,1.),edge),.23+.46*edge*edge);
        #include <colorspace_fragment>
      }`,
  });
  const wheels=[],shadows=[];
  body.traverse(obj=>{
    if(Number.isInteger(obj.userData.axle))wheels.push(obj);
    if(!obj.isMesh)return;
    if(obj.material.isShaderMaterial)shadows.push(obj);
    obj.castShadow=obj.receiveShadow=false;
    obj.material=mat;
  });
  for(const shadow of shadows)shadow.removeFromParent();
  return {body,move(p){
    body.position.copy(position(p));body.quaternion.copy(rotation(p));
    for(const w of wheels)w.rotation.set(0,p.station/body.userData.radius_m,w.userData.axle===0?p.steer:0,"ZYX");
  }};
}

function ribbon(points,color,alpha) {
  const coords=[],indices=[];
  points.forEach((point,i)=>{
    if(!point)return;
    const [x,y,z,nx,ny]=point;
    const half=.078;
    coords.push(x-nx*half,y-ny*half,z,x+nx*half,y+ny*half,z);
    const a=coords.length/3-2;
    if (i && points[i-1])indices.push(a-2,a-1,a,a,a-1,a+1);
  });
  const geo=new T.BufferGeometry();
  geo.setAttribute("position",new T.Float32BufferAttribute(coords,3));
  geo.setIndex(indices);
  const mat=new T.MeshBasicMaterial({side:T.DoubleSide,color,toneMapped:false,transparent:true,
    forceSinglePass:true,opacity:alpha,depthWrite:false,depthTest:true});
  const band=new T.Mesh(geo,mat);
  band.renderOrder=2;
  return band;
}
async function replayKit(doc,reader,signal){
  if(!doc.rig){
    const response=await fetch("/preview/roadplay.glb?rig=2",{signal});
    if(!response.ok)throw Error("读取本地回放车型失败。");
    return response.arrayBuffer();
  }
  const raw=await reader.read(doc.rig,signal);
  const head=new DataView(raw);
  const size=head.getUint32(12,true);
  if(head.getUint32(0,true)!==0x46546c67||head.getUint32(8,true)!==raw.byteLength||
     size>1048576||size>raw.byteLength-28)throw Error("车辆模型头部不完整。");
  const glb=JSON.parse(new TextDecoder().decode(new Uint8Array(raw,20,size)));
  if(glb.buffers?.length!==1||glb.buffers[0].uri!==undefined||glb.images||glb.textures||
     glb.animations||glb.skins||![12,14].includes(glb.nodes?.length)||glb.extensionsRequired)
    throw Error("回放车型必须是内嵌的静态车辆组件。");
  return raw;
}

export async function actors(scene,doc,tracks,signal,reader,optics) {
  const manager=new T.LoadingManager();
  manager.setURLModifier(()=>{throw Error("车辆组件不能引用外部文件。");});
  const model=await new GLTFLoader(manager).parseAsync(await replayKit(doc,reader,signal),"");
  const ego=rig(model.scene,"ego"), actor=rig(model.scene,"actor");
  const group=new T.Group();
  const prior=referenceCar(ego.body);
  const updateEgo=detailedWheels(model.scene,ego,doc.rig?.roles.ego);
  const updateActor=detailedWheels(model.scene,actor,doc.rig?.roles.actor);
  if(optics){
    for(const unit of [ego,actor])unit.body.traverse(obj=>{
      if(!obj.isMesh)return;
      const name=obj.material.name;
      const local=specular(name,optics.local);
      if(local)adjust(obj.material,"vehicle "+name,local);
    });
  }
  group.add(ego.body,actor.body,prior.body);
  scene.add(group);
  const overlays=new Map();
  const divider=tracks&&doc.experiment.comparison.crossing.divider;
  if(divider) for(const shift of [0,1,-1]){
    const surface=divider.height_m?.[String(shift)];
    const curve=divider.samples.map((sample,i)=>{
      const [x,y,z]=shiftPoint(sample,shift,tracks.guide);
      if(surface && !Number.isFinite(surface[i]))return null;
      return [x,y,surface?surface[i]+.032:z+.15,sample[3],sample[4]];
    });
    const stripe=ribbon(curve,shift===0?0x52fac2:0xffb24e,.88);
    overlays.set(shift,stripe);
    group.add(stripe);
  }
  function show(p,{mode,lens,shot,shift,ghost,version,hub},eye) {
    const pair=mode==="pair";
    ego.body.visible=!shot && lens!=="driver";
    actor.body.visible=pair;
    ego.shadow.visible=actor.shadow.visible=version==="survey";
    prior.body.visible=!!ghost;
    if(ghost)prior.move(ghost);
    if(ego.body.visible){
      ego.move(p,p.station);updateEgo(eye,!!hub);
    }
    if(pair){
      actor.move(p,p.station+p.gap);updateActor(eye,false);
    }
    for (const [which,line] of overlays) line.visible=pair && which===shift;
  }
  function close(){
    group.removeFromParent();
    const resources=new Set();
    group.traverse(obj=>{
      if(obj.isMesh){
        resources.add(obj.geometry);
        resources.add(obj.material);
      }
    });
    resources.forEach(x=>x.dispose());
  }
  return {show,close,ego:ego.body,actor:actor.body};
}
