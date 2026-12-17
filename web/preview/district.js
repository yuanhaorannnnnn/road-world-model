import * as T from "three";
import {Track, journey, loadOptions, clamp, distanceLabel, durationLabel} from "./district/tracks.mjs";
import {reader} from "./district/stream.mjs";
import {stage,defaults} from "./district/stage.mjs";
import {gesture,cameraOptions} from "./district/pointer.mjs";
import {atlas} from "./district/map.mjs";
import {proof} from "./district/proof.mjs";
import {coverage} from "./district/axis.mjs";
import {trackInspection} from "./district/track-inspection.mjs";
import {roofProfiles} from "./district/roof.mjs";
import {takeover} from "./district/takeover.mjs";
import {inspection} from "./district/inspection.mjs";
import {album} from "./district/album.mjs";
import {elevations} from "./district/elevations.mjs";
import {lightPanel} from "./district/light-panel.mjs";
import {sunOptions} from "./district/daylight.mjs";
import {buildings} from "./district/structures.mjs";
import {wheels} from "./district/wheels.mjs";
import {viewpoint} from "./district/elevation-model.mjs";

const {byId:$,text,icon,url}=RW;
const pressed=(node,on)=>node.setAttribute("aria-pressed",String(!!on));
const copy=(id,body)=>{const node=$(id); if(node.textContent!==body)node.textContent=body;};
const clock=t=>Number.isFinite(t)?t.toFixed(2)+" s":"";
const setBtn=(id,symbol,label)=>{
  const node=$(id);
  node.innerHTML=icon(symbol);
  node.title=label;
  node.setAttribute("aria-label",label);
};
const lifetime=new AbortController();
const {signal}=lifetime;
let toastID, albumView, cleanup, broken=false;
function message(str){
  copy("toast",str);
  $("toast").hidden=false;
  clearTimeout(toastID);
  toastID=setTimeout(()=>{$("toast").hidden=true;},3200);
}
function fatal(e){
  if(signal.aborted || broken)return;
  broken=true;
  cleanup?.();
  $("screen").classList.remove("clean");
  $("loading").hidden=false;
  $("workspace").hidden=true;
  $("reveal").hidden=true;
  $("resume").hidden=false;
  $("progress").hidden=true;
  $("show-offline").hidden=!albumView;
  $("book").disabled=!albumView;
  $("proof").disabled=$("tour").disabled=$("pair").disabled=true;
  copy("loading-title","实时视窗未就绪");
  copy("loading-text",e?.message||"无法打开该街区。请回到世界库重试。");
  if(albumView)$("show-offline").onclick=$("book").onclick=()=>albumView.open(true);
  console.warn("Roadworld",e);
}
for(const dialog of document.querySelectorAll("dialog")){
  dialog.querySelector(".close").onclick=()=>dialog.close();
  dialog.addEventListener("click",event=>{
    if(event.target!==dialog)return;
    const {left,right,top,bottom}=dialog.getBoundingClientRect();
    if (event.clientX<left || event.clientX>right || event.clientY<top || event.clientY>bottom)dialog.close();
  });
}
$("reload").onclick=()=>location.reload();
const commands=["tour","pair","proof","book"];
for(const name of commands)$(name).disabled=true;

async function start(){
  const w=await RW.selected();
  $("library").href=url("/index.html",w);
  if (!w.district)throw Error("这个世界没有可漫游的街区。");
  document.title=RW.friendly(w)+" · Roadworld";
  copy("title",RW.friendly(w));
  $("drive").href=url("/drive.html",w,{view:"chase"});
  $("arrange").href=url(w.traffic?"/traffic.html":"/scenario-editor/",w);
  const assets=reader(w),doc=await RW.json(assets.location(),undefined,signal);
  if(doc?.schema!=="roadworld.district.v1" || doc.id!==w.id)throw Error("世界与街区目录不匹配。");
  copy("credit",doc.meta.label);
  copy("loading-title",RW.friendly(w));
  copy("loading-text","读取 "+distanceLabel(doc.meta.survey_length_m)+" 轨迹和取景");
  const tracks=Object.fromEntries(await Promise.all(Object.entries(doc.tracks).map(async([key,row])=>
    [key,new Track(row,await assets.read(row,signal))])));
  const route=journey(tracks,doc), {params}=RW;
  const state=loadOptions(params,doc,tracks,route);
  state.daylight=sunOptions(params,doc.light);
  const pair=()=>state.mode==="pair";
  const road=()=>tracks[state.run];
  const pan=cameraOptions(defaults(pair()),params);
  let frameHome=!Object.keys(pan).some(key=>params.has(key));
  let scene,illumination,wheelUI,registry,raf=0,lastrender=0,laststep=0,marks=[],locked=false;
  let previousTour=pair()?route.timeAt(doc.meta.entry_m):state.time;
  let previousLens=pair()?"follow":state.lens;
  const trigger=route.event("approach","cutin_trigger");
  let pairTime=pair()?state.time:trigger??0;
  let pairRun=pair()?state.run:"approach";
  let pairLens=pair()?state.lens:"orbit";
  const seek=$("seek");
  const reduced=matchMedia("(max-width: 710px)").matches || (navigator.deviceMemory??8)<6;
  const fps=reduced?24:36;
  const survey=()=>state.shot?viewpoint(doc,state.shot).station:route.surveyAt(road().at(state.time));
  const invalidate=()=>{
    if(!raf && scene && !signal.aborted && !broken && !document.hidden)raf=requestAnimationFrame(render);
  };
  const cameraHome=()=>{Object.assign(pan,defaults(pair()));frameHome=true;invalidate();};
  const running=on=>{
    const was=state.playing;
    state.playing=!!on;
    if(was!==state.playing)laststep=0;
    setBtn("play",state.playing?"pause":"play",state.playing?"暂停回放 · 空格":"开始回放 · 空格");
    invalidate();
  };
  const pause=()=>running(false);
  function changeTime(t,notify=true){
    registry?.close();wheelUI?.close();
    state.time=clamp(t,0,road().end);
    if(state.shot){
      state.shot=null;cameraHome();modes();
    }
    if(state.time>=road().end && state.playing)pause();
    if(notify)invalidate();
  }
  function toggle(){
    registry?.close();wheelUI?.close();
    if(!state.playing && state.time>=road().end)changeTime(0);
    if(state.shot){state.shot=null;cameraHome();modes();}
    running(!state.playing);
  }
  function mode(next){
    if(state.mode===next)return;
    registry?.close();wheelUI?.close();
    pause();
    if(pair()){
      pairTime=state.time;pairRun=state.run;pairLens=state.lens;
    }else{
      previousTour=state.time;previousLens=state.lens;
    }
    state.mode=next;
    state.run=pair()?pairRun:"traverse";
    state.time=pair()?pairTime:previousTour;
    state.lens=pair()?pairLens:previousLens;
    state.shot=null;
    state.speed=1;
    cameraHome();
    modes();
  }
  const jump=m=>{pause();mode("tour");changeTime(route.timeAt(m));cameraHome();};
  const jumpEvent=(run,t,shift=state.shift)=>{
    pause();mode("pair");state.run=run;state.shift=shift;
    changeTime(t);modes();
  };
  const visit=key=>{
    jump(viewpoint(doc,key).station);
    state.shot=key;
    state.version="street";
    cameraHome();
    modes();
  };
  const download=()=>{
    const file={
      schema:"roadworld.district-review.v1",world:w.id,version:w.version,bindings:doc.bindings,
      selection:{...state,projection:pan,survey_station_m:survey()},meta:doc.meta,
      samples:Object.fromEntries((pair()?["approach","early_brake"]:["traverse"]).map(k=>[k,tracks[k].at(state.time)])),
      reference:doc.reference,origin:doc.origin,chapters:doc.chapters,summary:doc.summary,
      visual_tracks:doc.tracks,experiment:doc.experiment,proof:doc.proof,
      elevations:doc.elevations?{source:doc.elevations.register,models:doc.elevations.models,
        shared_source:doc.elevations.shared_source,current:viewpoint(doc,state.shot)?.id}:undefined,
      inspection:doc.inspection?{analysis:doc.inspection.analysis,observations:doc.inspection.observations,
        markings:doc.inspection.markings}:undefined,
      limitations:[
        ...(doc.proof.parking?["Municipal site locations with interpreted stands and illustrative occupancy. Tyre samples check the displayed surface only."]:[]),
        "Stored trajectory, visual pose interpolation between samples. Dynamics were run with state feedback.",
        "Daylight and local shading are display settings. No recorded action or sensor measurement changes.",
        "Registration controls move the interpreted line only. The crossing reference interpolates held columns of the same orthophoto.",
        ...(doc.inspection?["The second acquisition checks contrast peaks. A new association is made for each shift."]:[]),
        "Heights use reserved returns from different strips of the same survey. No independent ground truth."
      ]
    };
    RW.save(new Blob([JSON.stringify(file,null,2)+"\n"],{type:"application/json"}),w.id+"-evidence-"+w.version.slice(0,10)+".json");
  };
  const map=atlas(doc,tracks.guide,route,assets,jump,pause);
  let savedView;
  const live=takeover(w,doc,tracks.traverse,{
    seconds:()=>state.time,invalidate,message,
    enter:()=>{
      registry?.close();wheelUI?.close();
      pause();
      savedView={state:{...state},pan:{...pan}};
      state.version="street";state.shot=null;
      $("screen").classList.remove("clean");$("reveal").hidden=true;
      if(savedView.state.shot)cameraHome();
      modes();
    },
    leave:()=>{
      if(savedView){
        Object.assign(state,savedView.state);
        Object.assign(pan,savedView.pan);
        frameHome=false;
        savedView=null;
      }
      if(!broken&&!signal.aborted)modes();
    }
  },signal);
  const inspector=inspection(w,doc,route,assets,{pause,jumpEvent,
    street:m=>{jump(m);state.version="street";chooseLens("follow");}},signal);
  const inspect=()=>inspector?.open(pair()?{focus:"crossing"}:{station:survey()});
  $("paint-open").onclick=inspect;
  let firstDraw=true;
  const elevationsView=elevations(w,doc,assets,{pause,visit},signal);
  const compareWalls=()=>elevationsView?.open(survey(),viewpoint(doc,state.shot)?.id);
  $("facade-open").onclick=compareWalls;
  wheelUI=wheels(w,doc,tracks.traverse,assets,{
    state,survey,pause:()=>{registry?.close();pause();mode("tour");illumination?.close();},notify:message,
    move:(seconds,preserve)=>{
      state.time=seconds;state.shot=null;state.lens="follow";state.version="street";
      if(!preserve)cameraHome();
      modes();
    },
    reset:()=>{cameraHome();modes();}
  },signal);
  const axis=coverage(w,doc,tracks.guide,assets,jump,signal);
  if(axis) {
    $("axis-open").hidden=false;
    $("axis-open").onclick=()=>{$("map").close();axis.open(survey());};
  }
  const roofs=roofProfiles(w,doc,assets,pause,row=>{
    if(pair())mode("tour");
    wheelUI?.close();
    visit("building:"+row.id);
    registry?.open("all",row);
  },signal);
  const gauge=trackInspection(w,doc,tracks.guide,assets,visit,pause,signal);
  const sources=proof(w,doc,route,tracks,{gauge,jump,jumpEvent,pause,download,inspect:inspector?.open,axis,roofs,
    walls:elevationsView,compareWalls,wheels:wheelUI,visit,
    structures:doc.structures?filter=>{
      if(pair())mode("tour");
      wheelUI?.close();registry?.open(filter);
    }:null});
  albumView=album(doc,assets,visit,pause);
  cleanup=()=>{
    cancelAnimationFrame(raf);raf=0;
    live?.end();
    map.close();
    scene?.close();
    scene=null;
  };
  copy("loading-text","准备光照、路面与车辆");
  scene=await stage($("stage"),doc,tracks,assets,signal,{invalidate,reduced,
    pending:lost=>{
      if(lost){
        pause();live?.pause();
        $("loading").hidden=false;
        $("screen").classList.remove("clean");
        $("reveal").hidden=true;
        commands.forEach(id=>$(id).disabled=true);
      }
      copy("loading-text",lost?"图形设备暂时中断，正在恢复视角":"正在重绘当前视角");
    },
    contextLost:()=>fatal(Error("图形上下文已中断。重新加载可恢复视角。"))});
  // The feature may first become available after a context restore.
  // Preserve the user's request independently of device readiness.
  state.reflections=params.get("reflect")!=="0";
  state.contactShadows=params.get("contact")!=="0";
  illumination=lightPanel({state,doc,signal,invalidate,hasReflections:scene.hasReflections,hasOcclusion:scene.hasOcclusion});
  registry=buildings(w,doc,assets,tracks.guide,scene,{
    state,pause,survey,visit,invalidate,message,roofs,
    jump:m=>{jump(m);chooseLens("follow");},
    closeConflicts:()=>{wheelUI?.close();illumination?.close();},
    compare:row=>elevationsView?.open(row.station_m,row.id)
  },signal);
  gesture(scene.canvas,state,pan,()=>{frameHome=false;invalidate();},signal);
  if(!scene.canvas.getContext("webgl2").isContextLost())copy("loading-text","按当前位置加载三维街区");
  function chooseLens(key){
    registry?.close();wheelUI?.close();
    state.shot=null;
    if(state.lens!==key)state.lens=key;
    cameraHome();
    modes();
  }
  function compare(){
    const c=route.crossing(state.run,state.shift);
    const label=!c || c.state==="insufficient"?"越线证据不足":c.state==="no_crossing"?"邻车未越线":
      "邻车中心越线  "+clock(c.time_s)+"  ↗";
    const hit=Number.isFinite(c?.time_s);
    $("crossing").disabled=!hit;
    $("crossing").dataset.offset=String(state.shift!==0);
    copy("crossing",label);
    $("crossing").onclick=hit?()=>jumpEvent(state.run,c.time_s):null;
    const delta=c?.relative_to_linear_interpolation_m;
    copy("crossing-note", Number.isFinite(delta)?
      "与留出插值差 "+delta.toFixed(3)+" m · "+(c.on_painted_stroke?"在线段内":"在虚线间隔内"):
      "事后平移只改分界线，保留原始轨迹。");
    for(const btn of $("shift").children)pressed(btn,Number(btn.dataset.shift)===state.shift);
    pressed($("normal"),state.run==="approach");
    pressed($("braking"),state.run==="early_brake");
    copy("normal-event",trigger==null?"未触发切入":clock(trigger)+" 触发切入");
    const brake=route.event("early_brake","brake_applied");
    copy("braking-event",brake==null?"未见制动":clock(brake)+" 制动生效");
  }
  function timeline() {
    seek.max=road().end;
    copy("duration",durationLabel(road().end,pair()));
    const speeds=pair()?[.25,.5,1,2]:[.5,1,2,4,8,16];
    $("rate").replaceChildren(...speeds.map(x=>new Option(x+"×",x)));
    $("rate").value=state.speed;
    const moments=[
      [route.event("early_brake","brake_applied"),"制动生效","early_brake"],
      [trigger,"切入触发","approach"],
      [route.crossing("approach",state.shift)?.time_s,"邻车越线","approach"],
      [route.event("approach","cutin_complete"),"切入完成","approach"],
    ].filter(([t])=>Number.isFinite(t)).sort((a,b)=>a[0]-b[0]);
    marks=pair()?moments:doc.chapters.map(c=>[route.timeAt(c.from_m),c.name]);
    $("ticks").replaceChildren(...marks.map(([t])=>{
      const el=document.createElement("i");el.style.left=(t/road().end*100)+"%";return el;
    }));
    const actions=pair()?marks:[[0,"从起点播放"],[road().end,"终点"]];
    $("markers").replaceChildren(...actions.map(([t,label,run])=>{
      const b=text("button",label);
      b.title=label+" · "+durationLabel(t,pair());
      b.onclick=()=>{if(pair())jumpEvent(run,t);else{pause();changeTime(t);if(t===0)running(true);}};
      return b;
    }));
  }
  function modes(){
    illumination?.sync();registry?.sync();
    $("screen").dataset.mode=state.mode;
    $("screen").dataset.layer=state.version;
    $("screen").dataset.view=state.shot?"plate":state.lens;
    $("pair-panel").hidden=!pair();
    $("locator").hidden=pair();
    $("back-to-car").hidden=!state.shot;
    $("gauge-return").hidden=!state.shot?.startsWith("track:");
    pressed($("tour"),!pair());
    pressed($("pair"),pair());
    for(const k of ["follow","driver","orbit"])pressed($(k),state.lens===k && !state.shot);
    for(const k of ["street","survey"])pressed($(k),k===state.version);
    copy("surface-note",state.version==="survey"?"原始航测形态 · 多级网格":"航测与推断细节 · 实时着色");
    if(pair())compare();
    timeline();
    invalidate();
  }
  function skip(dir){
    pause();
    const next=dir>0?marks.find(([t])=>t>state.time+.008):
      marks.slice().reverse().find(([t])=>t<state.time-.008);
    const target=next?.[0]??(dir===1?road().end:0);
    if(pair() && next)jumpEvent(next[2],target);
    else changeTime(target);
  }
  function choose(run){
    state.run=run;
    compare();
    invalidate();
  }
  function detail(p,m,info,branch){
    const i=route.chapter(m);
    const row=doc.chapters[i];
    copy("kilometres",pair()?"切入对照 · 同刻沿程中心距":
      state.shot?"取景机位 · 约 "+distanceLabel(m):
      String(i+1).padStart(2,"0")+" / "+String(doc.chapters.length).padStart(2,"0")+"　"+distanceLabel(m));
    copy("chapter",branch&&!branch.located?"沿程位置未知":state.shot?viewpoint(doc,state.shot).name:row.name);
    copy("speed",(Math.max(0,p.speed)*3.6).toFixed(1));
    const percent=x=>x<.005?"<1%":Math.round(x*100)+"%";
    copy("input",p.brake>0?"制动 "+percent(p.brake):p.throttle>0?"油门 "+percent(p.throttle):"滑行");
    copy("route-pos",pair()?(state.run==="approach"?"正常接近":"提前制动"):"海拔 "+(tracks.guide.at(m).z+doc.origin[2]).toFixed(1)+" m");
    $("telemetry").hidden=!!state.shot;
    if(pair()){
      copy("normal-value",tracks.approach.at(state.time).gap.toFixed(2)+" m");
      copy("braking-value",tracks.early_brake.at(state.time).gap.toFixed(2)+" m");
    } else if(!live?.active)map.update(m);
    wheelUI?.draw(scene);
    const prior=branch?.ghost;
    const tag=$("take-tag");
    const anchor=prior?scene.project(new T.Vector3(prior.x,prior.y,prior.z+1.456)):null;
    tag.hidden=!anchor||anchor[1]<110||anchor[1]>innerHeight-139;
    if(!tag.hidden){
      const [x,y]=anchor;
      tag.style.left=x+"px";tag.style.top=(y-11)+"px";
      tag.hidden=document.elementFromPoint(x,y-21)!==scene.canvas;
    }
    for (const [id,x,y,z] of [["ego-tag",p.x,p.y,p.z],["actor-tag",p.ox,p.oy,p.oz]]){
      const node=$(id);
      const proj=pair() && state.lens==="orbit"?scene.project(new T.Vector3(x,y,z+1.35)):null;
      node.hidden=!proj || proj[1]<115 || proj[1]>innerHeight-131;
      if(!node.hidden){
        const [left,point]=proj;
        const top=point-Math.min(21,innerHeight*.019);
        const obscured=document.elementFromPoint(left,top-16);
        node.hidden=obscured!==scene.canvas;
        node.style.left=left+"px";node.style.top=top+"px";
      }
    }
    $("position").dataset.state=info.bad?"failed":info.waiting?"pending":"ready";
    copy("status",info.bad?info.bad+" 个图块未就绪":info.waiting?"加载中 · "+info.waiting:
      branch?"物理仿真":pair()?"切入回放":state.shot?"三维取景":"闭环轨迹");
    $("retry").hidden=!info.bad;
    $("retry").title=[...scene.errors.keys()].slice(0,4).join(" · ");
    const clockLabel=durationLabel(state.time,pair());
    copy("time",clockLabel);
    seek.setAttribute("aria-valuetext",clockLabel+" · "+row.name);
    if(!locked)seek.value=state.time;
    seek.style.setProperty("--filled",100*state.time/road().end+"%");
    illumination?.supported(info.hasOcclusion);
    const stats=scene.canvas.dataset;
    stats.bearing=String(Math.atan2(info.direction[1],info.direction[0]));
    stats.metrics=JSON.stringify({...info,seconds:branch?.time??state.time,
      survey:branch&&!branch.located?null:m,run:branch?.run??state.run,lens:state.lens,layer:state.version,
      ...(branch?{ghost:!!branch.ghost,control:$("screen").dataset.control}:{}),
    });
    if(!$("loading").hidden && (!info.waiting || (!info.urgent && info.count-info.waiting>12))){
      $("loading").hidden=true;
      $("workspace").hidden=false;
      invalidate();
      commands.forEach(id=>$(id).disabled=false);
      if(firstDraw){firstDraw=false;if(!wheelUI?.deep()&&!elevationsView?.deep()&&!registry?.deep())inspector?.deep();}
    }
  }
  function render(now){
    raf=0;
    if(signal.aborted || !scene || broken)return;
    if(now-lastrender<1000/fps-.6){invalidate();return;}
    lastrender=now;
    try {
      if(state.playing){
        const dt=laststep?Math.min(.42,(now-laststep)*.001):0;
        laststep=now;
        changeTime(state.time+dt*state.speed,false);
      }
      const branch=live?.frame(now,state.lens);
      const p=branch?.pose??road().at(state.time);
      const m=branch?clamp(tracks.guide.at(p.station,"station").survey,0,route.distance):survey();
      const view=branch?{...state,mode:"live",time:branch.time,playing:branch.playing,ghost:branch.ghost}:state;
      const info=scene.draw(view,p,pan,now,frameHome);
      if(info){frameHome=false;detail(p,m,info,branch);}
      if(state.playing||branch?.playing)invalidate();
    }catch(e){fatal(e);}
  }
  $("tour").onclick=()=>mode("tour");
  $("pair").onclick=()=>mode("pair");
  $("back-to-car").onclick=()=>chooseLens("follow");
  $("book").onclick=()=>albumView.open(false,state.shot);
  $("proof").onclick=()=>sources.open(state,survey());
  $("export").onclick=download;
  $("guide").onclick=()=>{pause();live?.pause();$("tips").showModal();};
  for(const k of ["street","survey"])$(k).onclick=()=>{state.version=k;modes();};
  for(const k of ["follow","driver","orbit"])$(k).onclick=()=>chooseLens(k);
  for(const b of $("shift").children)b.onclick=()=>{state.shift=Number(b.dataset.shift);compare();timeline();invalidate();};
  $("normal").onclick=()=>choose("approach");
  $("braking").onclick=()=>choose("early_brake");
  $("home").onclick=cameraHome;
  $("play").onclick=toggle;
  $("previous").onclick=()=>skip(-1);
  $("next").onclick=()=>skip(1);
  $("rate").onchange=e=>{state.speed=Number(e.target.value);e.target.blur();};
  $("retry").onclick=()=>scene.retry();
  seek.oninput=()=>{pause();changeTime(Number(seek.value));};
  seek.onpointerdown=()=>{locked=true;pause();};
  for(const type of ["lostpointercapture","pointercancel","pointerup","blur"])seek.addEventListener(type,()=>{
    locked=false;
    $("tip").hidden=true;
  });
  seek.onpointermove=e=>{
    const box=seek.getBoundingClientRect();
    const x=clamp(e.clientX-box.left,0,box.width);
    const t=clamp((x-6)/(box.width-12),0,1)*road().end;
    const spot=route.surveyAt(road().at(t));
    copy("tip",pair()?clock(t)+" · "+road().at(t).gap.toFixed(2)+" m":
      doc.chapters[route.chapter(spot)].name+" · "+distanceLabel(spot));
    $("tip").hidden=false;
    const edge=$("tip").offsetWidth*.5+10;
    $("tip").style.left=clamp(x,edge-box.left,innerWidth-edge-box.left)+"px";
  };
  seek.onpointerleave=()=>{$("tip").hidden=true;};
  $("copy").onclick=async()=>{
    const view={mode:state.mode,run:state.run,t:state.time.toFixed(5),lens:state.lens,layer:state.version,
      shift:state.shift,shot:state.shot,...state.daylight,contact:Number(state.contactShadows),reflect:Number(state.reflections),
      hub:state.hub?.wheel,sample:state.hub?.index,building:state.building,
      collection:state.building?registry.group:undefined,tint:state.building?Number(state.highlightBuilding):undefined};
    for(const [k,v] of Object.entries(pan))view[k]=v.toFixed(6);
    const link=location.origin+url("/district.html",w,view);
    try {
      await navigator.clipboard.writeText(link);
      message("已复制当前视角，需在本机同一服务打开。");
    }catch{
      window.prompt("复制本机视角链接",link);
    }
  };
  const fullscreen=async()=>{
    try{
      if(document.fullscreenElement)await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    }catch{message("当前窗口不支持全屏");}
  };
  $("maximize").onclick=fullscreen;
  $("maximize").hidden=!document.fullscreenEnabled;
  document.addEventListener("fullscreenchange",()=>{
    setBtn("maximize",document.fullscreenElement?"exit":"expand",document.fullscreenElement?"退出全屏":"全屏");
  });
  const focus=()=> {
    registry?.close();illumination?.close();
    const on=$("screen").classList.toggle("clean");
    $("reveal").hidden=!on;
    scene.canvas.focus({preventScroll:true});
  };
  $("focus").onclick=$("reveal").onclick=focus;
  let showTimer=0;
  $("screen").addEventListener("pointermove",()=>{
    if(!$("screen").classList.contains("clean"))return;
    $("screen").classList.add("active");
    clearTimeout(showTimer);
    showTimer=setTimeout(()=>$("screen").classList.remove("active"),1800);
  });
  document.addEventListener("visibilitychange",()=>{
    if(document.hidden){pause();live?.pause();}else invalidate();
  });
  document.addEventListener("keydown",e=>{
    if(e.ctrlKey || e.altKey || e.metaKey || document.querySelector("dialog[open]") ||
      e.target.closest("select,input,textarea,a") || $("loading").hidden===false)return;
    const k=(e.key||"").toLowerCase();
    if(live?.handleKey(e,k))return;
    if(e.isComposing)return;
    if(registry?.key(e,k)){e.preventDefault();return;}
    if(state.hub&&["escape","arrowleft","arrowright"].includes(k)){
      if(k==="escape")wheelUI.close();
      else wheelUI.step(k==="arrowleft"?-1:1);
      e.preventDefault();return;
    }
    if(state.hub&&["b","l","v"].includes(k))return;
    if(k==="t"&&live&&!pair()&&!state.shot){e.preventDefault();live.open();return;}
    if(k===" " && e.target.closest("button") && e.target.matches(":focus-visible"))return;
    const actions={
      " ":toggle,"m":map.open,"v":inspect,"b":compareWalls,"l":illumination.toggle,"r":cameraHome,"h":focus,"f":fullscreen,
      "1":()=>chooseLens("follow"),"2":()=>chooseLens("driver"),"3":()=>chooseLens("orbit"),
      arrowleft:()=>{pause();changeTime(state.time-(pair()?.1:3));},
      arrowright:()=>{pause();changeTime(state.time+(pair()?.1:3));},
      escape:()=>{if(!$("reveal").hidden)focus();},
    };
    if(Object.hasOwn(actions,k)){
      e.preventDefault();
      actions[k]();
    }
  },{capture:true,signal});
  $("workspace").hidden=false;
  modes();
  invalidate();
}
window.addEventListener("pagehide",e=>{
  if(!e.persisted){
    lifetime.abort();
    cleanup?.();
  }
});
start().catch(fatal);
