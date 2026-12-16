// North-up building footprints and the actual guide polyline in the
// registered metric frame. The footprint is never used for a 3-D hit.
import {retired} from "./structure-model.mjs";

export function plan(canvas,items,guide,onSelect,signal){
  const context=canvas.getContext("2d");
  const outlines=new Map();
  for(const item of items) {
    const path=new Path2D();
    for(const polygon of item.footprint_m){
      for(const ring of polygon){
        path.moveTo(...ring[0]);
        for(let i=1;i<ring.length;i++)path.lineTo(...ring[i]);
        path.closePath();
      }
    }
    outlines.set(item,path);
  }
  let row=null,screenToWorld,visible;
  const centreline=new Path2D();
  const station=guide.index("survey");
  for(let i=0;i<station.length;i+=4){
    const v=guide.at(station[i]);
    if(i===0)centreline.moveTo(v.x,v.y);
    else centreline.lineTo(v.x,v.y);
  }
  const tip=guide.at(station.at(-1));
  centreline.lineTo(tip.x,tip.y);
  function draw(){
    if(!row||!context)return;
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    const ratio=Math.min(devicePixelRatio||1,2);
    canvas.width=Math.round(w*ratio);
    canvas.height=Math.round(h*ratio);
    const [lo,hi]=row.bounds_m;
    const dx=hi[0]-lo[0],dy=hi[1]-lo[1];
    const cx=.5*(lo[0]+hi[0]),cy=.5*(lo[1]+hi[1]);
    const fit=Math.min(w/Math.max(89,dx*1.6),h/Math.max(52,dy*1.49));
    const g=context;
    const scale=(x,y)=>[(x-cx)*fit+w/2,(cy-y)*fit+h/2];
    screenToWorld=(x,y)=>[(x-w/2)/fit+cx,(h/2-y)/fit+cy];
    const mark=retired(row)?"#ffbd74":"#82f4d4";
    g.setTransform(ratio,0,0,ratio,0,0);
    g.fillStyle="#0a1520";g.fillRect(0,0,w,h);
    const stride=[5,10,20,50,100].find(m=>m*fit>16)??200;
    g.save();
    g.translate(w/2,h/2);
    g.scale(fit,-fit);
    g.translate(-cx,-cy);
    const [left,top]=screenToWorld(0,0),[right,bottom]=screenToWorld(w,h);
    g.lineWidth=1/fit;g.strokeStyle="#95c9f010";
    g.beginPath();
    for(let x=Math.ceil(left/stride)*stride;x<right;x+=stride){
      g.moveTo(x,bottom);g.lineTo(x,top);
    }
    for(let y=Math.ceil(bottom/stride)*stride;y<top;y+=stride){
      g.moveTo(left,y);g.lineTo(right,y);
    }
    g.stroke();
    g.strokeStyle="#5182ae51";g.lineWidth=5/fit;g.stroke(centreline);
    g.lineWidth=1.4/fit;g.strokeStyle="#96b7f6";g.stroke(centreline);
    visible=[];
    for (const item of items){
      const [a,b]=item.bounds_m;
      if(b[0]<left||a[0]>right||b[1]<bottom||a[1]>top)continue;
      if(item===row)continue;
      const path=outlines.get(item);
      g.lineWidth=.86/fit;
      g.fillStyle=retired(item)?"#604732":"#223a4c";g.fill(path,"evenodd");
      g.strokeStyle=retired(item)?"#f2a870":"#5d788d";g.stroke(path);
      visible.push(item);
    }
    const shape=outlines.get(row);
    g.lineWidth=1.42/fit;g.fillStyle=mark+"61";g.fill(shape,"evenodd");
    g.strokeStyle=mark;g.stroke(shape);
    g.restore();
    const [x,y]=scale(...row.anchor_m);
    g.beginPath();g.arc(x,y,3.5,0,Math.PI*2);
    g.fillStyle=mark;g.fill();g.strokeStyle="#101c29";g.lineWidth=1.3;g.stroke();
    g.font="500 10px system-ui";
    g.fillStyle="#081422d9";g.fillRect(7,h-25,68+stride*fit,21);
    g.strokeStyle=g.fillStyle="#d5e7f7";
    g.beginPath();g.moveTo(14,h-16);g.lineTo(14,h-12);g.lineTo(14+stride*fit,h-12);
    g.lineTo(14+stride*fit,h-16);g.stroke();g.fillText(stride+" m",21+stride*fit,h-11);
    g.fillStyle="#081422bd";g.fillRect(w-31,6,23,36);
    g.fillStyle="#e6f2ff";g.fillText("N",w-23,19);
    g.beginPath();g.moveTo(w-19.5,22);g.lineTo(w-15,36);
    g.lineTo(w-19.5,33);g.lineTo(w-24,36);g.closePath();g.fill();
  }
  function at(e){
    if(!screenToWorld||!context)return null;
    const [x,y]=screenToWorld(e.offsetX,e.offsetY);
    context.save();context.resetTransform();
    const matches=item=>context.isPointInPath(outlines.get(item),x,y,"evenodd");
    const found=matches(row)?null:visible.find(matches);
    context.restore();
    return found;
  }
  canvas.addEventListener("click",e=>{const item=at(e);if(item)onSelect(item);},{signal});
  canvas.addEventListener("pointermove",e=>{canvas.style.cursor=at(e)?"pointer":"default";},{signal});
  const size=new ResizeObserver(draw);
  size.observe(canvas);
  signal.addEventListener("abort",()=>size.disconnect(),{once:true});
  return item=>{row=item;draw();};
}
