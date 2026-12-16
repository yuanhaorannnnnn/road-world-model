// A separate WebGL presentation of a delivered observation. This module
// never sends controls, advances physics, or writes into the camera image.
import * as T from "three";
import { reader } from "./stream.mjs";
import { districtLayer } from "./layer.mjs";
import { actors } from "./actors.mjs";
import { release } from "../geometry.js";
import { exposure,projection } from "./pinhole.mjs";

const matrix=rows=>new T.Matrix4().set(...rows.flat());
const v=(...xyz)=>new T.Vector3(...xyz);
function place(obj,rows) {
  const m=matrix(rows);
  obj.position.setFromMatrixPosition(m);
  obj.quaternion.setFromRotationMatrix(m).normalize();
}
function pose(p,rows,prefix="") {
  if(!rows)return;
  const m=matrix(rows);
  const q=new T.Quaternion().setFromRotationMatrix(m).normalize();
  for(const [i,axis] of [..."xyz"].entries())p[prefix+axis]=m.elements[12+i];
  for(const axis of "xyzw")p[prefix+"q"+axis]=q[axis];
}

async function trafficBodies(scene,traffic,signal){
  const objects=new Map();
  if(!traffic?.actors?.length)return {objects,close(){}};
  const {fleetModels,vehicleShell}=await import("../fleet.js");
  const {asset,models}=await fleetModels(signal);
  const group=new T.Group();
  scene.add(group);
  function close(){
    group.removeFromParent();
    group.traverse(x=>x.material?.dispose());
    release(asset.scene);
  }
  try{
    for(const spec of traffic.actors){
      const car=vehicleShell(models,spec);
      objects.set(spec.id,car);
      group.add(car);
    }
  }catch(e){close();throw e;}
  return {objects,close};
}

async function rendererFor(world,traffic,host,signal,refresh,lost) {
  const files=reader(world);
  const doc=await RW.json(files.location(),undefined,signal);
  if(doc?.schema!=="roadworld.district.v1" || doc.id!==world.id)throw Error("街区数据与当前道路不一致。");
  const canvas=document.createElement("canvas");
  canvas.setAttribute("aria-label","按仿真相机的曝光时刻与标定重绘的三维街景");
  const context=canvas.getContext("webgl2",{alpha:false,antialias:true,powerPreference:"high-performance"});
  if(!context)throw Error("设备未提供 WebGL 2。");
  const renderer=new T.WebGLRenderer({canvas,context,antialias:true,alpha:false});
  renderer.debug.onShaderError=()=>{throw Error("街区着色器不可用。");};
  canvas.addEventListener("webglcontextlost",lost,{signal});
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(47,1,.17,35000);
  const reduced=(navigator.deviceMemory??8)<6;
  let last=null,closed=false;
  const parts=await Promise.allSettled([
    districtLayer({scene,camera,renderer,doc,reader:files,signal,reduced,invalidate:refresh}),
    actors(scene,doc,null,signal,files), trafficBodies(scene,traffic,signal)
  ]);
  const bad=parts.find(r=>r.status==="rejected");
  if(bad || signal.aborted || context.isContextLost()){
    for(const item of parts)if(item.status==="fulfilled")item.value.close();
    renderer.dispose();
    signal.throwIfAborted();
    throw bad?.reason??Error("街景设备未就绪。");
  }
  const [street,rigs,fleet]=parts.map(r=>r.value);
  host.replaceChildren(canvas);
  street.enabled(true);
  function frame(record,img) {
    const {camera:cam,specs,participants,wheels,key}=record;
    if(closed || context.isContextLost())throw Error("街景设备不可用。");
    const {K,width:w,height:h}=cam;
    // Keep the same optical rectangle, even in cover mode or at a custom
    // principal point. The browser applies the camera slot's existing crop.
    const ratio=Math.max(img.clientWidth/w,img.clientHeight/h)*(devicePixelRatio||1);
    const scale=Math.min(Math.sqrt((reduced?1.6e6:4.2e6)/(w*h)),Math.max(1,ratio));
    const W=Math.round(scale*w), H=Math.round(scale*h);
    const layout=canvas.width!==W || canvas.height!==H;
    if(layout)renderer.setSize(W,H,false);
    canvas.style.objectPosition=img.style.objectPosition;
    const tr=matrix(cam.world_from_camera).scale(v(1,-1,-1));
    camera.position.setFromMatrixPosition(tr);
    camera.quaternion.setFromRotationMatrix(tr).normalize();
    camera.aspect=w/h;
    camera.fov=2*Math.atan(h/(2*K[1][1]))*180/Math.PI;
    camera.projectionMatrix.set(...projection(K,w,h,camera.near,camera.far));
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    camera.updateMatrixWorld();
    const p={station:0,gap:0,brake:0,steer:0};
    pose(p,cam.world_from_ego);
    pose(p,cam.world_from_front_actor,"o");
    if(wheels)p.wheelMatrices=wheels.map(matrix);
    const state={mode:cam.world_from_front_actor?"pair":"tour",version:"street",
                 lens:cam.view==="cockpit"?"driver":"follow"};
    rigs.show(p,state,camera.position);
    for(const obj of fleet.objects.values())obj.visible=false;
    for(const spec of specs){
      const obj=fleet.objects.get(spec.id);
      if(!obj)throw Error("车辆外观尚未载入。");
      place(obj,participants[spec.id]);
      obj.visible=true;
    }
    const focus=camera.position.clone().addScaledVector(camera.getWorldDirection(v()),20.);
    const info=street.update({state,pose:p,focus,playing:true,layout,motion:key!==last});
    renderer.render(scene,camera);
    if(!renderer.info.render.calls || context.isContextLost())throw Error("街景未能完整绘制。");
    const k=cam.sequence;
    canvas.dataset.metrics=JSON.stringify({...info,run:cam.run_id,sequence:k,view:cam.view,
      seconds:cam.pose_time_s,vehicles:specs.length+(cam.world_from_front_actor?1:0)+(wheels?1:0),
      basis:camera.matrixWorld.toArray(),projection:camera.projectionMatrix.toArray(),
      calls:renderer.info.render.calls,triangles:renderer.info.render.triangles});
    last=key;
    return info;
  }
  function close(){
    if(closed)return;
    closed=true;
    street.close();rigs.close();fleet.close();
    scene.clear();
    canvas.remove();
    renderer.dispose();
  }
  return {frame,close,retry:street.retry};
}

export function mountStreetFeed(world,traffic){
  const $=RW.byId,host=$("street-feed"),controls=$("feed-controls");
  const a=$("show-street"),b=$("show-sensor"),note=$("feed-note");
  let chosen=false,latest=null,presenter=null,request=null,raf=0,problem="",dirty=false;
  // A new session starts on the same encoded image the task consumes.
  const active=()=>chosen;
  const describe=(visible,why="")=>{
    host.hidden=!visible;
    controls.dataset.source=visible?"street":"sensor";
    a.setAttribute("aria-pressed",String(visible));
    b.setAttribute("aria-pressed",String(!visible));
    note.textContent=why || (visible ? (latest?.recording?"重绘预览 · 录制仍用相机原帧":"浏览器重绘") : "");
    note.hidden=!note.textContent;
    a.setAttribute("aria-busy",String(!!active()&&!!latest?.record&&!visible&&!problem&&!dirty));
    a.title=problem?"重试街景 · "+problem:"沿用相机标定和同刻车辆位置重绘，材质和光照为外观模拟。录制和控制器仍使用仿真相机帧。";
  };
  function abandon(){
    if(raf)cancelAnimationFrame(raf);
    raf=0;
    request?.abort();
    request=null;
    presenter?.close();
    presenter=null;
    dirty=false;
    host.hidden=true;
  }
  function fail(error){
    abandon();
    problem=error?.message||"图形设备未就绪。";
    describe(false,"正显示相机原帧 · 可重试街景");
  }
  function refresh(){
    if(!raf && active() && !problem && !document.hidden)raf=requestAnimationFrame(draw);
  }
  async function draw(){
    raf=0;
    if(!latest || !active() || problem || document.hidden)return;
    if(!presenter){
      if(request)return;
      const controller=request=new AbortController();
      try{
        const model=await rendererFor(world,traffic,host,controller.signal,refresh,
          ()=>{if(controller===request)fail(Error("图形设备中断。"));});
        if(request!==controller){model.close();return;}
        presenter=model;refresh();
      }catch(e){if(request===controller)fail(e);}
      return;
    }
    show();
  }
  // The JPEG and canvas share a paint. Waiting for the next animation frame
  // here would expose an alternating pair of materials on each delivery.
  function show(){
    const {img,record}=latest;
    if(!img.isConnected||!record||!img.clientWidth||document.hidden){
      describe(false);
      return;
    }
    try{
      const stats=presenter.frame(record,img);
      dirty=!!stats.bad;
      const ok=!dirty && !stats.urgent && stats.solids>0;
      describe(ok,dirty?"图块缺失 · 点街景重试":!ok?"相机原帧 · 正在载入街景":"");
    }catch(e){fail(e);}
  }
  function update(){
    if(!latest || !active()){describe(false);return;}
    if(problem){describe(false,"街景不可用 · 可重试");return;}
    if(!latest.record){describe(false,"同刻姿态不完整 · 相机原帧");return;}
    if(presenter){
      if(raf)cancelAnimationFrame(raf);
      raf=0;
      show();
      return;
    }
    describe(false,"相机原帧 · 正在载入街景");
    refresh();
  }
  function present(snapshot,img){
    controls.hidden=false;
    latest={img,record:exposure(world,snapshot,img,traffic),
            manual:snapshot.capabilities?.manual_control===true,recording:snapshot.recording?.status==="recording"};
    update();
  }
  function reset(){
    chosen=false;
    latest=null;
    describe(false);
    controls.hidden=true;
  }
  function status(snapshot){
    if(!latest || latest.img.dataset.run!==snapshot.run_id)return;
    const recording=snapshot.recording?.status==="recording";
    const manual=snapshot.capabilities?.manual_control===true;
    if(recording!==latest.recording || manual!==latest.manual){
      Object.assign(latest,{manual,recording});
      update();
    }
  }
  function onVisible(){if(!document.hidden)update();}
  document.addEventListener("visibilitychange",onVisible);
  a.onclick=()=>{
    chosen=true;
    problem="";
    if(dirty)presenter?.retry();
    update();
  };
  b.onclick=()=>{chosen=false;describe(false);};
  function close(){
    document.removeEventListener("visibilitychange",onVisible);
    abandon();
    latest=null;
  }
  return {present,refresh,status,reset,close};
}
