import { clamp } from "./tracks.mjs";

const intervals={
  heading:[-Math.PI*2,Math.PI*2],pitch:[-1.45,1.45],zoom:[.4,1.6],turn:[-Math.PI*2,Math.PI*2],
  ox:[-180,180],oy:[-180,180],radius:[5,218],altitude:[.075,Math.PI*.492]
};
export function cameraOptions(options,params){
  const out={...options};
  for(const [key,limits] of Object.entries(intervals)){
    const x=params.get(key);
    if(x?.trim() && Number.isFinite(Number(x)))out[key]=clamp(Number(x),...limits);
  }
  return out;
}
export function gesture(canvas,state,params,render,signal){
  const pointers=new Map();
  const orbit=()=>state.lens==="orbit" && !state.shot;
  const set=(prop,value)=>{params[prop]=clamp(value,...intervals[prop]);};
  const updateAngle=(name,value)=>{
    params[name]=value>Math.PI?value-Math.PI*2:value < -Math.PI?value+Math.PI*2:value;
  };
  function zoom(factor) {
    const key=orbit()?"radius":"zoom";
    set(key,params[key]*factor);
    render();
  }
  const length=()=>{
    const [a,b]=Array.from(pointers.values());
    return b?Math.hypot(b.x-a.x,b.y-a.y):0;
  };
  canvas.addEventListener("pointerdown",e=>{
    if(e.button!==0 && e.button!==2)return;
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
  },{signal});
  canvas.addEventListener("pointermove",e=>{
    if(!pointers.has(e.pointerId))return;
    const old=length(),last=pointers.get(e.pointerId);
    const x=e.clientX-last.x,y=e.clientY-last.y;
    pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
    if(pointers.size>1) {
      const dist=length();
      if(old>3 && dist>3)zoom(old/dist);
      return;
    }
    if(orbit()) {
      if(e.shiftKey || (e.buttons & 2)){
        const unit=params.radius*.94/canvas.clientHeight;
        const forward=Number(canvas.dataset.bearing)||0;
        set("ox",params.ox+unit*(-Math.sin(forward)*x+Math.cos(forward)*y));
        set("oy",params.oy+unit*(Math.cos(forward)*x+Math.sin(forward)*y));
      } else {
        updateAngle("turn",params.turn-x*.006);
        set("altitude",params.altitude+y*.0048);
      }
    } else {
      updateAngle("heading",params.heading+x*.004*params.zoom);
      set("pitch",params.pitch+y*.004*params.zoom);
    }
    render();
  },{signal});
  for(const event of ["pointerup","pointercancel","lostpointercapture"])canvas.addEventListener(event,e=>{
    pointers.delete(e.pointerId);
  },{signal});
  canvas.addEventListener("contextmenu",e=>e.preventDefault(),{signal});
  canvas.addEventListener("wheel",e=>{
    e.preventDefault();
    const dy=e.deltaY*(e.deltaMode===1?18:1);
    zoom(Math.exp(clamp(dy*.0018,-.33,.33)));
  },{signal,passive:false});
}
