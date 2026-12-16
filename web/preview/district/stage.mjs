import * as T from "three";
import { districtLayer } from "./layer.mjs";
import { actors, position, rotation } from "./actors.mjs";
import { orientOrbit } from "./sight.mjs";
import { clamp } from "./tracks.mjs";
import { viewpoint } from "./elevation-model.mjs";
import { targeting } from "./structure-focus.mjs";
import { bindings,surrounding } from "./reflections.mjs";
import { ambientPass } from "./contact.mjs";

const v=(...xyz)=>new T.Vector3(...xyz);
const up=v(0,0,1);
const angle=Math.PI/180;
export function defaults(pair=false) {
  return {
    heading:0, pitch:0, ox:0, oy:0, zoom:1, turn:pair?1.14:-.52,
    altitude:pair?1.29:.59, radius:pair?24:49,
  };
}
function look(view,pose,pivot,second,pan,aspect,selected,frame) {
  const {lens}=view;
  const pair=view.mode==="pair";
  const eye=v(),target=v();
  let hfov=68,subjects;
  const structure=selected && view.shot?.startsWith("building:");
  if(view.hub && !pair){
    const i=view.hub.wheel,k="w"+i;
    const pivot=v(pose[k+"x"],pose[k+"y"],pose[k+"z"]);
    const q=rotation(pose);
    const side=i%2===0?1:-1;
    eye.copy(pivot).add(v(i<2 ? -.98 : .98,side*2.71,.997).applyQuaternion(q));
    target.copy(pivot);
    const toRight=v().subVectors(target,eye).cross(up).normalize();
    if(aspect>1.32)target.addScaledVector(toRight,.391);
    hfov=48;
  }else if(selected) {
    eye.fromArray(selected.eye);
    target.fromArray(selected.target);
    hfov=2*Math.atan(18/selected.lens)/angle;
    if(structure){
      const relative=eye.clone().sub(target);
      const distance=relative.length()*Math.sqrt(pan.zoom);
      const heading=Math.atan2(relative.y,relative.x)+pan.heading*1.5;
      const pitch=clamp(Math.asin(relative.z/relative.length())+pan.pitch,.019,1.543);
      const horizontal=Math.cos(pitch)*distance;
      eye.copy(target).add(v(horizontal*Math.cos(heading),horizontal*Math.sin(heading),distance*Math.sin(pitch)));
    }
  } else if(lens==="orbit") {
    // Keep all four poses in the frame, even as the alternative car stops.
    // Switching driving policy must not recenter the shared orbit camera.
    target.copy(position(pivot));
    const dir=v(1,0,0).applyQuaternion(rotation(pivot));
    let radius=pan.radius;
    let positions;
    if(pair) {
      positions=[target.clone(),position(pivot,true),position(second),position(second,true)];
      const distances=positions.map(p=>p.clone().sub(positions[0]).dot(dir));
      const lo=Math.min(...distances),hi=Math.max(...distances);
      target.copy(positions[distances.indexOf(lo)]).lerp(positions[distances.indexOf(hi)],.5);
    }
    subjects=positions??[target.clone()];
    target.z+=.27;
    const azimuth=Math.atan2(dir.y,dir.x)+Math.PI+pan.turn+(pair && frame.height<270 ? .33 : 0);
    hfov=58;
    if(pair){
      const toward=v(-Math.cos(azimuth)*Math.cos(pan.altitude),-Math.sin(azimuth)*Math.cos(pan.altitude),-Math.sin(pan.altitude));
      const right=toward.clone().cross(up).normalize();
      const upward=right.clone().cross(toward);
      const pixels=frame.canvasHeight*.5*clamp(aspect,1.07,2.1)/Math.tan(.5*hfov*angle);
      const required=positions.map(p=>{
        const d=p.clone().sub(target);
        const projected=Math.max((Math.abs(d.dot(right))+2.77)*2/frame.width,
          (Math.abs(d.dot(upward))+2.7)*2/frame.height);
        return pixels*projected-d.dot(toward)+1.4;
      });
      radius=pan.radius/24*Math.max(21,...required);
    }
    target.add(v(pan.ox,pan.oy,0));
    const ground=radius*Math.cos(pan.altitude);
    eye.copy(target).add(v(ground*Math.cos(azimuth),ground*Math.sin(azimuth),radius*Math.sin(pan.altitude)));
  } else {
    const q=rotation(pose), at=position(pose);
    if(lens==="follow") {
      eye.copy(at).add(v(-9.15,.31,2.03).applyQuaternion(q));
      target.copy(at).add(v(4.1,.31,.26).applyQuaternion(q));
      hfov=62;
    } else {
      eye.copy(at).add(v(1.24,.27,1.04).applyQuaternion(q));
      target.copy(eye).add(v(35,0,-.87).applyQuaternion(q));
      hfov=2*Math.atan(640/906)/angle;
    }
  }
  if(!structure && (lens!=="orbit" || selected)){
    const d=target.clone().sub(eye);
    const phi=clamp(Math.atan2(d.z,Math.hypot(d.x,d.y))+pan.pitch,-1.37,1.42);
    const theta=Math.atan2(d.y,d.x)+pan.heading;
    target.copy(eye).add(v(Math.cos(theta)*Math.cos(phi),Math.sin(theta)*Math.cos(phi),Math.sin(phi)));
  }
  const vertical=2*Math.atan(Math.tan(.5*hfov*angle)*(structure?Math.sqrt(pan.zoom):pan.zoom)/clamp(aspect,1.07,2.1))/angle;
  return {eye,target,subjects,fov:clamp(vertical,19,93)};
}

export async function stage(host,doc,tracks,reader,signal,{invalidate,contextLost,pending,reduced}){
  const canvas=document.createElement("canvas");
  let renderer;
  const ctx=canvas.getContext("webgl2",{antialias:true,alpha:false,powerPreference:"high-performance"});
  if(!ctx)throw Error("设备未提供 WebGL 2，可浏览离线取景。");
  renderer=new T.WebGLRenderer({canvas,context:ctx,antialias:true,powerPreference:"high-performance"});
  renderer.debug.onShaderError=(gl,program,vertex,fragment)=>{
    if(gl.isContextLost())return;
    console.error("Roadworld shader",gl.getProgramInfoLog(program),gl.getShaderInfoLog(vertex),gl.getShaderInfoLog(fragment));
    throw Error("实时材质未能加载完整。可重试或查看离线取景。");
  };
  // A device reset can happen while asynchronous textures are being decoded.
  // Observe it before the first await. Empty frames are never reported ready.
  let disposed=false,suspended=false,recovery,interruptions=0;
  let releaseBuffers;
  let layout=true;
  function interrupted(event){
    event?.preventDefault();
    if(disposed || signal.aborted || suspended)return;
    suspended=true;
    interruptions++;
    releaseBuffers?.();
    pending(true);
    recovery=setTimeout(()=>{if(!disposed && suspended && !signal.aborted)contextLost();},10000);
  }
  function restored(){
    if(disposed || signal.aborted)return;
    clearTimeout(recovery);
    suspended=false;
    if(releaseBuffers)ambient=ambientPass(renderer,reduced);
    layout=true;
    pending(false);
    invalidate();
  }
  canvas.addEventListener("webglcontextlost",interrupted,{signal});
  canvas.addEventListener("webglcontextrestored",restored,{signal});
  if(ctx.isContextLost())interrupted();
  canvas.setAttribute("aria-label","实时三维视窗。拖动转向，滚轮缩放，按 R 复位。");
  canvas.setAttribute("tabindex","0");
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFShadowMap;
  renderer.toneMapping=T.AgXToneMapping;
  renderer.toneMappingExposure=1.17;
  renderer.outputColorSpace=T.SRGBColorSpace;
  const scene=new T.Scene();
  const camera=new T.PerspectiveCamera(48,1,.21,23000);
  camera.up.copy(up);
  const optics=!reduced&&renderer.extensions.has("EXT_color_buffer_float")?bindings():null;
  const reflections=optics&&surrounding(renderer,scene,camera,optics,invalidate);
  const parts=await Promise.allSettled([
    districtLayer({scene,camera,renderer,doc,reader,signal,reduced,invalidate,optics}),
    actors(scene,doc,tracks,signal,reader,optics),
  ]);
  const failed=parts.find(r=>r.status==="rejected");
  if(failed || signal.aborted){
    disposed=true;
    clearTimeout(recovery);
    for (const r of parts) if(r.status==="fulfilled")r.value.close();
    renderer.dispose();
    signal.throwIfAborted();
    throw failed.reason;
  }
  const [street,cars]=parts.map(r=>r.value);
  street.enabled(true);
  const buildings=targeting(scene,camera,canvas,doc.structures);
  let ambient=ambientPass(renderer,reduced);
  releaseBuffers=()=>{
    reflections?.close();
    buildings?.release();
    street.releaseBuffers();
    ambient?.close();
    ambient=null;
  };
  let lastTime=-1,lastLens="";
  // Fit the comparison in actual unoccupied pixels. Both policies share
  // the projection, including the safe rectangle on a portrait phone.
  function safeFrame(width,height) {
    const panel=document.getElementById("pair-panel").getBoundingClientRect();
    const controls=document.getElementById("controls").getBoundingClientRect();
    const layers=document.querySelector(".appearance").getBoundingClientRect();
    const rightOfPanel=width>=805 || (width>=570 && height<=550);
    const top=Math.max(layers.bottom+28,96);
    const bottom=(rightOfPanel?controls.top:panel.top)-14;
    const left=rightOfPanel?panel.right+12:14;
    const right=width-14;
    return {cx:(right+left)*.5,cy:(top+bottom)*.5,width:Math.max(90,right-left),
            height:Math.max(80,bottom-top),canvasHeight:height};
  }
  function draw(state,pose,pan,now=performance.now(),home=false){
    if(disposed || suspended)return;
    if(ctx.isContextLost())return interrupted();
    const w=host.clientWidth,h=host.clientHeight;
    if(!w || !h)return;
    if(layout){
      camera.aspect=w/h;
      renderer.setPixelRatio(Math.min(devicePixelRatio||1,reduced?1.35:1.85,Math.sqrt((reduced?1.4e6:3.8e6)/(w*h))));
      renderer.setSize(w,h,false);
    }
    const raw=state.version==="survey";
    const pair=state.mode==="pair";
    const frame=pair?safeFrame(w,h):null;
    const pivot=pair?tracks.approach.at(state.time):pose;
    const other=pair?tracks.early_brake.at(state.time):null;
    const selected=viewpoint(doc,state.shot)?.pose;
    const project=trial=>look(state,pose,pivot,other,trial,camera.aspect,selected,frame);
    if(home && !selected && state.lens==="orbit"){
      Object.assign(pan,orientOrbit(doc.instances,pan,project));
    }
    const p=project(pan);
    const forward=p.target.clone().sub(p.eye).normalize();
    camera.position.copy(p.eye);
    camera.fov=p.fov;
    camera.lookAt(p.target);
    camera.updateProjectionMatrix();
    if(pair && state.lens==="orbit"){
      camera.projectionMatrix.elements[8]=1-2*frame.cx/w;
      camera.projectionMatrix.elements[9]=2*frame.cy/h-1;
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    }
    if(state.building && state.shot?.startsWith("building:") && w>=805){
      // The panel occupies real screen space. Shift the principal point
      // and keep the whole building, including its silhouette, in view.
      const right=document.getElementById("building-panel").getBoundingClientRect();
      const scale=clamp((right.x-14)/w,.52,1);
      camera.projectionMatrix.elements[0]*=scale;
      camera.projectionMatrix.elements[5]*=scale;
      camera.projectionMatrix.elements[8]=1-scale;
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    }
    camera.updateMatrixWorld();
    cars.show(pose,state,camera.position);
    const focus=p.eye.clone().addScaledVector(forward,Math.min(29,state.lens==="orbit"?pan.radius*.75:19));
    const motion=lastTime!==state.time || lastLens!==state.lens;
    const stats=street.update({raw,pose,state,now,layout,playing:state.playing,motion,focus});
    const contact=!!ambient&&!raw&&state.contactShadows;
    buildings?.update(street.visible(),state.building,!raw&&state.highlightBuilding);
    const settled=stats.waiting===0;
    reflections?.begin(state,pose,settled,street.lake());
    let geometry;
    if(ambient&&!raw)geometry=ambient.draw(scene,camera,contact);
    else {renderer.render(scene,camera);geometry={...renderer.info.render};}
    if(ctx.isContextLost())return interrupted();
    if(!geometry.calls)throw Error("实时渲染没有产生画面。");
    const reflection=reflections?.finish(state,settled)??null;
    if(ctx.isContextLost())return interrupted();
    lastTime=state.time;lastLens=state.lens;
    layout=false;
    return {...stats,calls:geometry.calls,triangles:geometry.triangles,contact,reflection,
      daylight:raw?null:state.daylight,hasOcclusion:!!ambient,interruptions,eye:p.eye.toArray(),direction:forward.toArray()};
  }
  function project(p) {
    const ndc=p.clone().project(camera);
    if(Math.abs(ndc.z)>1 || Math.abs(ndc.x)>1 || Math.abs(ndc.y)>1)return;
    return [(ndc.x*.5+.5)*host.clientWidth,(.5-ndc.y*.5)*host.clientHeight];
  }
  function resize(){layout=true;invalidate();}
  const measure=new ResizeObserver(resize);
  measure.observe(host);
  host.append(canvas);
  function close(){
    if(disposed)return;
    disposed=true;
    clearTimeout(recovery);
    measure.disconnect();
    canvas.remove();
    ambient?.close();
    reflections?.close();
    buildings?.close();
    street.close();
    cars.close();
    scene.clear();
    renderer.dispose();
  }
  return {draw,canvas,project,pickBuilding:buildings?.pick,close,retry:street.retry,errors:street.errors,
    hasReflections:!!reflections,get hasOcclusion(){return !!ambient;}};
}
