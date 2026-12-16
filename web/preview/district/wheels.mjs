import * as T from "three";
import {hubFrame,hubLink,signedMillimetres,wheelNames} from "./wheel-model.mjs";

const el=s=>RW.byId("wheel-"+s);
const screen=RW.byId("screen");
const vector=p=>new T.Vector3().fromArray(p);
function attr(node,attrs){
  for(const [name,value]of Object.entries(attrs))node.setAttribute(name,String(value));
}
export function wheels(world,doc,track,reader,controls,signal){
  const audit=doc.proof?.wheel_alignment;
  if(!audit||!doc.rig)return null;
  const {state,pause,move,reset,notify}=controls;
  const tabs=[...el("tabs").children];
  let frame,cache,request=0;
  const close=()=>{
    request++;
    if(!state.hub)return;
    delete state.hub;
    delete screen.dataset.hub;
    el("check").hidden=true;
    el("probe").toggleAttribute("hidden",true);
    reset();
  };
  function update(index,wheel,preserve=false){
    frame=hubFrame(track,audit,cache,index);
    const row=frame.wheels[wheel];
    state.hub={wheel,index};
    screen.dataset.hub=String(wheel);
    el("check").hidden=false;
    tabs.forEach((b,i)=>b.setAttribute("aria-pressed",String(i===wheel)));
    el("time").textContent=frame.seconds.toFixed(2)+" s　·　第 "+(index+1).toLocaleString()+" 帧";
    el("asphalt").textContent=signedMillimetres(row.asphalt.signed_m);
    el("support").textContent=signedMillimetres(row.support.signed_m);
    el("note").textContent="竖线从"+wheelNames[wheel]+"轮心下移标称半径 "+Math.round(audit.radius_m*1000)+
      " mm。白线标出显示路面。正值表示轮胎底部偏高。此处不计算轮胎受力。";
    el("prev").disabled=index===0;
    el("next").disabled=index===track.rows-1;
    move(frame.seconds,preserve);
  }
  async function open(index,wheel=0,preserve=false){
    pause();
    const ticket=++request;
    try{
      if(!cache)cache=await reader.read(audit.sections,signal);
      if(request!==ticket||signal.aborted)return;
      update(index,wheel,preserve);
    }catch(e){
      if(!signal.aborted&&request===ticket){close();notify(e.message);}
    }
  }
  function jump(name){
    const worst=audit[name].worst;
    if(worst)return open(worst.control_index,audit.order.indexOf(worst.wheel));
  }
  function at(seconds){
    const [i,u]=track.bracket(seconds);
    return open(u>.5?i+1:i,state.hub?.wheel??0);
  }
  function step(sign){
    if(!state.hub)return;
    const {index,wheel}=state.hub;
    update(Math.min(track.rows-1,Math.max(0,index+sign)),wheel,true);
  }
  function draw(scene){
    if(!state.hub)return;
    const row=frame.wheels[state.hub.wheel];
    const hub=vector(row.hub_m),bottom=hub.clone();
    bottom.z=row.nominal_bottom_m;
    const a=scene.project(hub),b=scene.project(bottom);
    const edge=row.asphalt.surface_z_m;
    const c=edge==null?null:scene.project(hub.clone().setZ(edge));
    el("probe").toggleAttribute("hidden",!a||!b);
    if(!a||!b)return;
    attr(el("axis"),{x1:a[0],y1:a[1],x2:b[0],y2:b[1]});
    attr(el("centre"),{cx:a[0],cy:a[1]});
    attr(el("base"),{cx:b[0],cy:b[1]});
    el("level").toggleAttribute("hidden",!c);
    if(c)attr(el("level"),{x1:c[0]-18,y1:c[1],x2:c[0]+18,y2:c[1]});
  }
  tabs.forEach((button,i)=>{button.onclick=()=>update(state.hub.index,i);});
  el("close").onclick=close;
  el("prev").onclick=()=>step(-1);
  el("next").onclick=()=>step(1);
  for(const [id,key]of [["jump","displayed_asphalt"],["ground","physical_support"]]){
    el(id).disabled=!audit[key].worst;
    el(id).onclick=()=>jump(key);
  }
  el("save").onclick=()=>{
    const data={schema:"roadworld.wheel-section.v1",world:world.id,version:world.version,
      active:audit.order[state.hub.wheel],rig_sha256:doc.rig.sha256,track_sha256:audit.track_sha256,
      sections_sha256:audit.sections_sha256,radius_m:audit.radius_m,reference:doc.reference,origin:doc.origin,
      ...frame,survey_station_m:controls.survey(),guide_sha256:doc.tracks.guide.sha256,
      along_track:"station_m starts at the driving spawn, survey_station_m at the survey origin used in the viewer.",
      limits:"Vertical distances beneath recorded hubs using nominal radius. No tyre deformation or force."};
    RW.save(new Blob([JSON.stringify(data,null,2)+"\n"],{type:"application/json"}),
      world.id+"-wheels-"+state.hub.index+".json");
  };
  function deep(){
    const key=hubLink(RW.params,track.rows);
    if(!key||state.mode!=="tour"||state.shot)return false;
    open(key.index,key.wheel,true);
    return true;
  }
  return {open,jump,at,close,step,draw,deep};
}
