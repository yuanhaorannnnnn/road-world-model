import {startTick,blendState,inputFor,speedGraph,splitMetric,stopMessage} from "./live-model.mjs";

const {byId:$,text,icon}=RW;
const el=id=>$("take-"+id);
const set=(id,s)=>{const node=el(id); if(node.textContent!==s)node.textContent=s;};
const pressed=(button,value)=>button.setAttribute("aria-pressed",String(!!value));
const moment=seconds=>seconds.toFixed(2)+" s";
const speed=v=>(v*3.6).toFixed(1);
const controls=["play","step","brake"];
const CODE_TO_INPUT={KeyW:"w",KeyA:"a",KeyS:"s",KeyD:"d",ArrowUp:"w",ArrowLeft:"a",ArrowDown:"s",ArrowRight:"d"};
const keyOf=e=>CODE_TO_INPUT[e.code]||(e.code==="Space"?" ":e.code==="Escape"?"escape":e.code==="Period"?".":e.code==="KeyB"?"b":(e.key||"").toLowerCase());
const notEditable=e=>!e.target.closest("input,select,textarea,a,dialog")&&!document.querySelector("dialog[open]");

export function takeover(world,doc,track,actions,signal){
  const certificate=doc.experiment.boundaries;
  if(!certificate)return null;
  const period=doc.experiment.traverse.timing_ms.control;
  const root=$("screen"),keys=new Set(),pads=[...el("inputs").children].filter(n=>n.tagName==="BUTTON");
  let active=null,showReference=true;
  el("go").hidden=$("key-take").hidden=$("hint-take").hidden=el("tips").hidden=false;
  const path=(id="",action="")=>RW.url("/api/takeovers"+(id?"/"+id:"")+action,world);
  const exists=a=>a===active&&!signal.aborted;
  const usable=a=>a?.ack?.ready&&!a.ack.terminal&&!a.fault;
  const showKeys=()=>pads.forEach(b=>pressed(b,keys.has(b.dataset.input)));
  const command=(a,name,body)=>RW.json(path(a.id,name),body);
  const remove=async(id,attempt=0)=>{
    if(!id)return;
    try{
      const result=await fetch(path(id),{method:"DELETE",keepalive:true});
      if(result.status===409&&attempt<3)setTimeout(()=>remove(id,attempt+1),200*(1+attempt));
    }catch{/* The service also bounds inactive sessions. */}
  };
  function update(a){
    if(!exists(a)||!a.ack?.ready)return;
    const live=a.ack;
    const p=live.pose;
    const original=track.at(p.seconds);
    if(el("play").dataset.running!==String(a.running)){
      el("play").dataset.running=String(a.running);
      el("play").innerHTML=icon(a.running?"pause":"play");
      el("play").setAttribute("aria-label",a.running?"暂停仿真":"开始仿真");
    }
    for(const id of controls)el(id).disabled=!usable(a);
    el("step").disabled=!usable(a)||a.running||a.pending;
    el("save").disabled=a.pending||a.saving||!!a.fault;
    el("again").disabled=a.pending||a.saving;
    el("brake").dataset.braking=String(a.remaining>0);
    set("brake",a.remaining>0?"制动 "+(a.remaining*period/1000).toFixed(2)+" s":"制动 1 s");
    set("time",moment(p.seconds));
    set("distance",live.reference_match?"与原轨迹一致":splitMetric(p,original));
    el("speeds").replaceChildren(text("span","当前 "+speed(p.speed)),"原轨迹 "+speed(original.speed)+" km/h");
    const receipt=live.first_change;
    if(receipt){
      const label=receipt.effective_ms==null?"尚未执行":
        "执行 "+(receipt.effective_ms/1000).toFixed(3)+" s";
      set("receipt","首次改动 "+moment(receipt.command_ms/1000)+" → "+label);
    }else set("receipt","复核了 "+Math.round(p.seconds*1000/live.timing_ms.physics).toLocaleString("zh-CN")+" 个物理步");
    el("card").dataset.warning=String(!!a.fault||!!live.warning||!!live.first_unsupported_ms);
    const hint=live.terminal?stopMessage(live.terminal):live.warning?`⚠ ${live.warning}`:a.remaining?"试刹后恢复手动":
      "手动接管 · W 油门 · S 制动 · AD/方向键 转向 · 空格启停";
    const prefix=live.terminal?"":a.running?"运行中 · ":"已暂停 · ";
    set("state",a.fault||prefix+hint);
    for(const b of pads)b.disabled=!usable(a);
    showKeys();
    root.dataset.tick=String(live.tick);
    root.dataset.control=a.mode;
  }
  function pause(){
    const a=active;if(!a)return;
    a.running=false;a.stopAt=null;
    keys.clear();update(a);actions.invalidate();
  }
  function play(){
    const a=active;
    if(!usable(a))return;
    if(a.running)return pause();
    a.running=true;a.next=performance.now();
    update(a);actions.invalidate();
  }
  function choose(mode){
    const a=active;if(!usable(a))return;
    if(mode==="manual"&&a.mode!=="manual")a.steer=a.ack.pose.steer;
    if(mode!=="manual")keys.clear();
    a.mode=mode;a.remaining=0;a.stopAt=null;
    update(a);
  }
  function brake(){
    const a=active;if(!usable(a))return;
    choose("brake");
    a.remaining=Math.round(1000/period);
    if(!a.running){
      a.stopAt=a.ack.tick+Math.round(3500/period)+(a.pending?1:0);
      play();
    }
    update(a);
  }
  function drive(k,on){
    const a=active;if(!usable(a))return;
    if(on){
      if(a.mode!=="manual")choose("manual");
      keys.add(k);
      if(!a.running)play();
    }else keys.delete(k);
    showKeys();
  }
  function accept(a,ack){
    if(ack.world!==world.id||ack.version!==world.version||ack.at_tick!==a.at||
       ack.timing_ms.control!==period||ack.end_tick!==certificate.rows-1||
       !Number.isInteger(ack.tick)||ack.tick<0||ack.tick>ack.end_tick||
       ack.session_id!==a.id||!Number.isFinite(ack.pose?.seconds))
      throw Error("本次驾驶与所选轨迹不匹配。");
    for(const [i,point]of ack.wheel_centres.entries()){
      if(point.length!==3||!point.every(Number.isFinite))throw Error("轮心位置无效。");
      for(const [j,axis]of ["x","y","z"].entries())ack.pose["w"+i+axis]=point[j];
    }
    a.ack=ack;
  }
  function push(a){
    const p=a.ack.pose;
    if(!a.rows.length){
      for(let t=Math.max(0,p.seconds-6);t<p.seconds-.015;t+=period/1000){
        const original=track.at(t).speed;
        a.rows.push({seconds:t,current:original,original});
      }
    }
    a.rows.push({seconds:p.seconds,current:p.speed,original:track.at(p.seconds).speed});
    while(a.rows[0].seconds<p.seconds-6.001)a.rows.shift();
    speedGraph(el("graph"),a.rows);
  }
  async function advance(){
    const a=active;
    if(!usable(a)||a.pending||a.saving)return;
    const last=a.ack;
    const input={mode:a.mode};
    if(input.mode==="manual"){
      input.control=inputFor(keys,a.steer,period,last.pose.speed);
      a.steer=input.control.steering_rad;
    }
    if(input.mode==="brake")a.remaining--;
    a.pending=true;
    try{
      const ack=await command(a,"/advance",{tick:last.tick,action:input});
      if(!exists(a))return;
      if(ack.tick!==last.tick+1||!ack.ready)throw Error("接管步数与请求不一致。");
      accept(a,ack);
      a.origin=last.pose;
      a.changedAt=performance.now();
      if(a.mode==="brake"&&!a.remaining)a.mode="manual";
      if(ack.terminal||a.stopAt!==null&&ack.tick>=a.stopAt)pause();
      push(a);
    }catch(e){
      if(!exists(a))return;
      // If a response was interrupted, do not send the control a second time.
      pause();
      try{
        const ack=await command(a,"",undefined);
        if(!exists(a))return;
        if(![last.tick,last.tick+1].includes(ack.tick))throw e;
        accept(a,ack);
        if(last.tick===ack.tick&&input.mode==="brake")a.remaining++;
        if(a.mode==="brake"&&!a.remaining)a.mode="manual";
        a.origin=null;push(a);
        actions.message("连接中断过，已同步状态并暂停。");
      }catch{
        a.fault=e.message||"接管中断，请返回回放。";
      }
    }finally{
      if(exists(a)){
        a.pending=false;update(a);actions.invalidate();
      }
    }
  }
  async function begin(at){
    if(active)end();
    const a={at,id:null,running:false,rows:[],mode:"manual",remaining:0,stopAt:null,
      pending:false,saving:false,steer:0,origin:null,ack:null,changedAt:0};
    active=a;
    actions.enter();
    root.dataset.live="waiting";
    $("location").disabled=true;
    set("title","正在复现原轨迹");
    set("progress","载入相同版本的道路与动力学");
    const meter=el("meter");
    meter.hidden=false;meter.value=0;
    set("start",moment(at*period/1000)+" 起");
    el("retry").hidden=true;
    el("save").disabled=true;
    try{
      const first=await RW.json(path(),{at_tick:at,instant:true});
      a.id=first.session_id;
      if(!exists(a)){remove(a.id);return;}
      accept(a,first);
      while(!a.ack.ready){
        const t=a.ack.tick;
        meter.value=t/Math.max(1,a.at);
        set("progress",moment(t*period/1000)+" ／ "+moment(a.at*period/1000));
        const next=await command(a,"/advance",{tick:t});
        if(!exists(a))return;
        if(next.tick<=t||next.tick>a.at||!next.reference_match)throw Error("恢复过程偏离原轨迹。");
        accept(a,next);
      }
      if(a.ack.tick!==at||!a.ack.reference_match)throw Error("未能复现全部前序驾驶。");
      a.steer=a.ack.pose.steer||0;
      a.origin=a.ack.pose;
      a.changedAt=performance.now();
      a.running=true;
      a.next=performance.now();
      root.dataset.live="ready";
      document.activeElement?.blur?.();
      window.focus();
      update(a);push(a);actions.invalidate();
    }catch(e){
      if(!exists(a))return;
      remove(a.id);a.id=null;
      set("title","未能复现接管点");
      meter.hidden=true;el("retry").hidden=false;
      set("progress",e?.message||"本地仿真服务不可用。");
    }
  }
  function end(){
    const a=active;if(!a)return;
    pause();active=null;remove(a.id);
    delete root.dataset.live;delete root.dataset.tick;delete root.dataset.control;
    $("location").disabled=false;
    el("tag").hidden=true;actions.leave();
  }
  function open(){
    if(active)return;
    begin(startTick(actions.seconds(),period,certificate.rows-1));
  }
  function frame(now,lens){
    const a=active;
    if(!a?.ack?.ready||root.dataset.live!=="ready")return null;
    if(a.running&&!a.pending&&now>=a.next){
      a.next=Math.max(a.next+period,now+.18*period);
      advance();
    }
    const {pose:b}=a.ack;
    const f=(now-a.changedAt)/period;
    const p=a.running&&f<1?blendState(a.origin,b,f):b;
    const old=track.at(p.seconds);
    const usablePosition=p.station!=null;
    const ghost=showReference&&!a.ack.reference_match&&Math.hypot(old.x-p.x,old.y-p.y)>(lens==="driver"?3.6:1.14)?old:null;
    return {pose:usablePosition?p:{...p,station:a.origin?.station??old.station},ghost,
        playing:a.running,run:"takeover",time:p.seconds,located:usablePosition};
  }
  async function save(){
    const a=active;if(!a||a.pending)return;
    pause();a.saving=true;update(a);
    try{
      const doc=await command(a,"/record");
      if(!exists(a))return;
      if(doc.result.state_sha256!==a.ack.state_sha256)throw Error("当前状态与接管记录不一致。");
      RW.save(new Blob([JSON.stringify(doc,null,2)+"\n"],{type:"application/json"}),
        [world.id,"takeover",a.at,a.ack.tick].join("-")+".json");
      actions.message("已下载控制记录，可在当前世界版本复跑。");
    }catch(e){
      if(exists(a))actions.message(e.message||"下载失败。");
    }finally{
      if(exists(a)){a.saving=false;update(a);}
    }
  }
  el("go").onclick=open;
  el("exit").onclick=el("cancel").onclick=end;
  el("play").onclick=play;
  el("brake").onclick=brake;
  el("step").onclick=()=>{if(!active?.running)advance();};
  el("retry").onclick=el("again").onclick=()=>{if(active)begin(active.at);};
  el("save").onclick=save;
  el("reference").onclick=()=>{
    showReference=!showReference;pressed(el("reference"),showReference);
    actions.invalidate();
  };
  for(const b of pads){
    b.addEventListener("pointerdown",e=>{
      e.preventDefault();b.setPointerCapture(e.pointerId);drive(b.dataset.input,true);
    });
    for(const k of ["pointercancel","lostpointercapture","pointerup"])b.addEventListener(k,()=>drive(b.dataset.input,false));
  }
  window.addEventListener("blur",pause,{signal});
  window.addEventListener("pagehide",pause,{signal});
  document.addEventListener("keyup",e=>{
    const mapped=keyOf(e);
    if(keys.has(mapped)){
      e.preventDefault();
      drive(mapped,false);
    }
  },{signal});
  function handleKey(e,k){
    if(!active)return false;
    if(!notEditable(e))return true;
    const mapped=keyOf(e)||k;
    if(!["w","a","s","d"," ","b",".","escape"].includes(mapped))
      return !["r","f","h","1","2","3"].includes(mapped);
    e.preventDefault();
    e.stopPropagation();
    e.stopImmediatePropagation();
    if(e.repeat)return true;
    if(mapped==="escape"){
      if(root.classList.contains("clean"))$("reveal").click();
      else if(active.running)pause();
      else end();
    }else if(mapped===" ")play();
    else if(mapped==="b")brake();
    else if(mapped==="."){if(!active.running)advance();}
    else drive(mapped,true);
    return true;
  }
  return {open,pause,handleKey,frame,end,get active(){return !!active;}};
}
