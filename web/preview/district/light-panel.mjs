import {presets,studioSun,wrap} from "./daylight.mjs";
const el=id=>RW.byId("sun-"+id);

export function lightPanel({state,doc,invalidate,signal,hasOcclusion,hasReflections}){
  const controls=["bearing","height","cloud"];
  const panel=el("panel"),button=el("open"),dial=el("compass"),point=el("point");
  const choices=presets.map(item=>{
    const b=RW.text("button",item.name);
    b.id="sun-"+item.id;
    b.onclick=()=>change(item);
    el("presets").append(b);
    return b;
  });
  function update(){
    const value=state.daylight;
    for(const k of controls)el(k).value=value[k];
    el("az").textContent=value.bearing+"°";
    el("el").textContent=value.height+"°";
    el("sky").textContent=value.cloud+"%";
    const a=value.bearing*Math.PI/180,d=47*(1-value.height/90);
    const x=66+d*Math.sin(a),y=66-d*Math.cos(a);
    point.setAttribute("cx",x);point.setAttribute("cy",y);
    el("ray").setAttribute("d","M66 66L"+x+" "+y);
    el("occlusion").checked=state.contactShadows;
    el("reflect").checked=state.reflections;
    choices.forEach((b,i)=>{
      const on=controls.every(k=>value[k]===presets[i][k]);
      b.setAttribute("aria-pressed",String(on));
    });
    button.title="模拟光照 · "+value.bearing+"° / "+value.height+"° · L";
  }
  function supported(available){
    const option=RW.byId("shade-option");
    if(option.hidden===available)option.hidden=!available;
  }
  RW.byId("reflect-option").hidden=!hasReflections;
  el("reflect").onchange=()=>{state.reflections=el("reflect").checked;invalidate();};
  supported(hasOcclusion);
  function change(value){
    state.daylight=Object.fromEntries(controls.map(k=>[k,value[k]]));
    update();
    invalidate();
  }
  el("occlusion").onchange=()=>{state.contactShadows=el("occlusion").checked;invalidate();};
  for(const key of controls)el(key).oninput=e=>change({...state.daylight,[key]:Number(e.target.value)});
  function drag(e){
    if(!dial.hasPointerCapture(e.pointerId))return;
    const box=dial.getBoundingClientRect();
    const x=(e.clientX-box.x)*132/box.width-66,y=(e.clientY-box.y)*132/box.height-66;
    change({bearing:wrap(Math.round(Math.atan2(x,-y)*180/Math.PI)),
      height:Math.max(5,Math.min(82,Math.round(90*(1-Math.hypot(x,y)/47)))),cloud:state.daylight.cloud});
  }
  dial.onpointerdown=e=>{
    if(e.button!==0||!e.isPrimary)return;
    dial.setPointerCapture(e.pointerId);
    drag(e);
  };
  dial.onpointermove=drag;
  function close(focus=false){
    panel.hidden=true;
    button.setAttribute("aria-expanded","false");
    if(focus)button.focus({preventScroll:true});
  }
  el("reset").onclick=()=>change(studioSun(doc.light));
  el("close").onclick=()=>close(true);
  function toggle(){
    if(state.version!=="street"||RW.byId("screen").hasAttribute("data-live"))return;
    if(!panel.hidden)return close(true);
    panel.hidden=false;update();
    button.setAttribute("aria-expanded","true");
  }
  button.onclick=toggle;
  document.addEventListener("pointerdown",ev=>{
    if(!panel.hidden&&!panel.contains(ev.target)&&!button.contains(ev.target))close();
  },{signal,capture:true});
  document.addEventListener("keydown",ev=>{
    if(ev.key==="Escape"&&!panel.hidden){
      close(true);ev.preventDefault();ev.stopPropagation();
    }
  },{signal,capture:true});
  update();
  return {toggle,close,supported,sync(){
    button.hidden=state.version!=="street";
    if(button.hidden||RW.byId("screen").hasAttribute("data-live"))close();
  }};
}
