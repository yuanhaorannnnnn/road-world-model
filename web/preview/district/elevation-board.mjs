import {openings,openingAt,openingLabel,neighbour,outline} from "./opening-model.mjs";
import {clamp} from "./tracks.mjs";
import {position, sampleBox, scaleTick} from "./elevation-model.mjs";

const centre=()=>({u:.5,v:.5});
const levels=[1,1.5,2,3,4,6,8];

// Draw from the projection rectangles, never stretch the two images to
// independent panel sizes. Keep the original support mask at full resolution.
export function board(el,signal) {
  const canvas=el("image"),ctx=canvas.getContext("2d"),cut=el("cut");
  const cross=document.createElement("canvas");
  cross.id="facade-cross";cross.setAttribute("aria-hidden","true");canvas.after(cross);
  const lines=cross.getContext("2d");
  function unobserved(f,width,height){
    ctx.save();
    ctx.beginPath();ctx.rect(f.left,f.top,f.width,f.height);ctx.clip();
    ctx.fillStyle="#152333";ctx.fillRect(0,0,width,height);
    ctx.beginPath();
    for(let i=0;i<width+height;i+=10){ctx.moveTo(i,0);ctx.lineTo(i-height,height);}
    ctx.lineWidth=1;ctx.strokeStyle="#68829c63";ctx.stroke();
    ctx.restore();
  }
  const marker=el("position"),tick=el("tick");
  let grid,source,model,mask,frames=[],zoom=0,focus=centre(),wipe=false,locked,hover;
  let dragging,redraw=0,items=[],marked=false;
  const note=el("help"),showCuts=el("outlines");
  const compact=()=>marked&&items.length>0;
  function identify(data){
    const on=compact(),hit=on?openingAt(items,data):null;
    if(on)outline(lines,frames,items,hit);
    note.toggleAttribute("data-opening",!!hit);
    const text=hit?openingLabel(hit):on?"在两幅图中核对边界，点按锁定":"移动指针核对同一点，点按锁定";
    if(note.textContent!==text)note.textContent=text;
    const count=hit?(hit.index+1)+" / "+items.length:String(items.length);
    showCuts.textContent=(hit?"开口 ":"开口标注 ")+count;
    showCuts.setAttribute("aria-pressed",String(on));
    el("openings").hidden=!items.length;
    for(const k of ["backward","forward"])el(k).hidden=!on||items.length<2;
  }
  // Both the crosshair and its share link use the very same texel centre.
  const current=()=>locked||hover;
  const move=ev=>{
    const r=canvas.getBoundingClientRect();
    return [ev.clientX-r.left,ev.clientY-r.top];
  };
  function sample(point){
    if(!source||!frames.length)return null;
    const [x,y]=point;
    const f=frames.length===1?frames[0]:frames[+(x>=canvas.clientWidth/2)];
    if(y<f.start || y>f.end)return null;
    const u=(x-f.left)/f.width,v=(y-f.top)/f.height;
    const hit=position(grid,u,v);
    return hit?{...hit,u:(hit.x+.5)/grid.size[0],v:(hit.y+.5)/grid.size[1]}:null;
  }
  function mark(){
    lines.clearRect(0,0,cross.clientWidth,cross.clientHeight);
    const data=current();
    identify(data);
    marker.textContent="";
    if(!data || !mask || !frames.length)return;
    const {x,y,u,v}=data;
    const seen=mask[(y*grid.size[0]+x)*4+3]===255;
    marker.dataset.observed=seen?"yes":"no";
    const coordinates=[(x+.5)*grid.spacing_m,(grid.size[1]-y-.5)*grid.spacing_m];
    marker.textContent=(locked?"已锁定 · ":"")+(seen?"有投影":"无投影")+
      "　右 "+coordinates[0].toFixed(2)+" m　上 "+coordinates[1].toFixed(2)+" m";
    for(const f of frames){
      const px=f.left+f.width*u,py=f.top+f.height*v;
      if(px<f.x||px>f.x+f.span||py<f.start||py>f.end)continue;
      lines.save();
      lines.beginPath();lines.rect(f.x,f.start,f.span,f.end-f.start);lines.clip();
      const color=seen?"#a5ffe0":"#ffce93";
      lines.beginPath();
      lines.moveTo(f.x,py);lines.lineTo(px-6,py);
      lines.moveTo(px+6,py);lines.lineTo(f.x+f.span,py);
      lines.moveTo(px,f.start);lines.lineTo(px,py-6);
      lines.moveTo(px,py+6);lines.lineTo(px,f.end);
      lines.moveTo(px+5,py);lines.arc(px,py,5,0,Math.PI*2);
      lines.lineWidth=3;lines.strokeStyle="#07101a7b";lines.stroke();
      lines.lineWidth=1.1;lines.strokeStyle=color;lines.stroke();
      lines.restore();
    }
  }
  function draw(){
    redraw=0;
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    const dpr=clamp(window.devicePixelRatio||1,1,2);
    for(const g of [ctx,lines]){
      if(g.canvas.width!==Math.round(w*dpr)||g.canvas.height!==Math.round(h*dpr)){
        g.canvas.width=Math.round(w*dpr);g.canvas.height=Math.round(h*dpr);
      }
      g.setTransform(g.canvas.width/w,0,0,g.canvas.height/h,0,0);
      g.clearRect(0,0,w,h);
    }
    const start=h<440?39:51,end=h-(h<440?37:49);
    const half=w*.5,pad=Math.min(18,.03*w),cols=wipe?1:2;
    const span=w/cols;
    const fraction=Number(cut.value)/100;
    cut.hidden=!source||!wipe;
    for(const [name,on] of [["two",!wipe],["wipe",wipe]]){
      el(name).setAttribute("aria-pressed",String(on));
    }
    el("fit").textContent=levels[zoom]+"×";
    el("in").disabled=!source||zoom===levels.length-1;
    el("out").disabled=!source||!zoom;
    tick.hidden=!source;
    marker.textContent="";
    if(!source)return;
    frames=Array.from({length:cols},(_,i)=>{
      const x=i*span;
      const area=sampleBox(x+pad,start,span-2*pad,end-start,grid,levels[zoom],focus);
      return {...area,x,span,start,end};
    });
    const visible=frames[0];
    const left=Math.max(visible.left,0),right=Math.min(w,visible.left+visible.width);
    const seam=wipe?left+fraction*(right-left):half;
    cut.style.left=(left-12)+"px";
    cut.style.width=(right-left+24)+"px";
    cut.setAttribute("aria-valuetext",cut.value+"% 航测投影");
    const rule=scaleTick(visible.width,grid);
    tick.style.width=rule.pixels+"px";tick.textContent=rule.metres+" m";
    ctx.imageSmoothingQuality="high";
    for(const [i,img] of [source,model].entries()){
      const f=frames[wipe?0:i];
      ctx.save();
      ctx.beginPath();ctx.rect(i?seam:0,start,i?w-seam:seam,end-start);ctx.clip();
      if(i===0)unobserved(f,w,h);
      ctx.drawImage(img,f.left,f.top,f.width,f.height);
      ctx.strokeStyle="#ddf2ff3b";ctx.lineWidth=1;
      ctx.strokeRect(f.left+.5,f.top+.5,f.width-1,f.height-1);
      ctx.restore();
    }
    ctx.fillStyle=wipe?"#eefaffed":"#e5f5ff30";
    ctx.fillRect(Math.round(seam),wipe?start:0,wipe?2:1,wipe?end-start:h);
    mark();
  }
  function requestDraw(){
    if(!redraw)redraw=requestAnimationFrame(draw);
  }
  const observer=new ResizeObserver(requestDraw);
  observer.observe(canvas);
  function release(){
    source?.close();model?.close();
    mask=source=model=locked=hover=dragging=null;
    frames=[];
    items=[];marked=false;identify(null);
    cut.hidden=true;
    marker.textContent="";
    tick.hidden=true;
    for(const g of [ctx,lines])g.clearRect(0,0,g.canvas.width,g.canvas.height);
    cancelAnimationFrame(redraw);redraw=0;
  }
  signal.addEventListener("abort",()=>{observer.disconnect();release();},{once:true});
  function set(row,a,b,mode=false,split=50,restore={}){
    release();
    grid=row.grid;
    items=openings(row);marked=restore.marks===true&&items.length>0;
    const data=document.createElement("canvas");
    data.width=a.width;data.height=a.height;
    const surface=data.getContext("2d",{willReadFrequently:true});
    surface.drawImage(a,0,0);mask=surface.getImageData(0,0,a.width,a.height).data;
    source=a;model=b;focus=centre();wipe=mode;
    zoom=Math.max(0,levels.indexOf(restore.mag));
    const {u,v,x,y}=restore;
    if(zoom && u>=0 && v>=0 && u<=1 && v<=1)focus={u,v};
    if(Number.isInteger(x)&&Number.isInteger(y)){
      const u=(x+.5)/a.width,v=(y+.5)/a.height;
      const hit=position(grid,u,v);
      if(hit)locked={...hit,u,v};
    }
    canvas.setAttribute("aria-label",row.address+"，左侧为航测网格正投影，右侧为模型正投影，斜纹为缺测");
    cut.value=String(clamp(split,0,100));
    draw();
  }
  function magnify(step,spot=current()){
    if(!source)return;
    const next=clamp(zoom+step,0,levels.length-1);
    if(zoom===next&&step)return;
    if(!step||!next)focus=centre();
    else if(spot)focus={u:spot.u,v:spot.v};
    zoom=step?next:0;
    hover=null;
    requestDraw();
  }
  const select=on=>{
    wipe=on;hover=null;
    cancelAnimationFrame(redraw);draw();
    if(on && !cut.hidden)cut.focus({preventScroll:true});
  };
  showCuts.onclick=()=>{marked=!marked;mark();};
  function stepBox(direction){
    const item=neighbour(items,openingAt(items,current()),direction);
    if(!item)return;
    const hit=position(grid,item.u,item.v);
    locked={...hit,u:(hit.x+.5)/grid.size[0],v:(hit.y+.5)/grid.size[1]};
    if(zoom)focus={u:locked.u,v:locked.v};
    hover=null;requestDraw();
  }
  el("backward").onclick=()=>stepBox(-1);el("forward").onclick=()=>stepBox(1);
  el("wipe").onclick=()=>select(true);el("two").onclick=()=>select(false);
  el("in").onclick=()=>magnify(1);el("out").onclick=()=>magnify(-1);
  el("fit").onclick=()=>magnify(0);
  cut.oninput=requestDraw;
  canvas.onpointermove=e=>{
    const point=move(e);
    if(dragging && dragging.id===e.pointerId){
      const dx=point[0]-dragging.x,dy=point[1]-dragging.y;
      if(dragging.moved||Math.hypot(dx,dy)>4){
        dragging.moved=true;
        if(zoom){
          const f=frames[0];
          focus={u:clamp(dragging.u-dx/f.width,0,1),v:clamp(dragging.v-dy/f.height,0,1)};
          hover=null;requestDraw();
        }
        return;
      }
    }
    if(!locked){hover=sample(point);mark();}
  };
  canvas.onpointerleave=()=>{hover=null;mark();};
  canvas.onpointerdown=e=>{
    if(!source||e.button!==0||!e.isPrimary)return;
    const [x,y]=move(e);
    dragging={...focus,x,y,id:e.pointerId,moved:false};
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointerup=e=>{
    if(dragging?.id!==e.pointerId)return;
    if(!dragging.moved){
      hover=sample(move(e));locked=locked?null:hover;mark();
    }
    dragging=null;
  };
  canvas.onlostpointercapture=canvas.onpointercancel=()=>{dragging=null;};
  canvas.onwheel=e=>{
    if(e.ctrlKey||e.deltaY===0)return;
    e.preventDefault();
    magnify(e.deltaY<0?1:-1,locked||sample(move(e)));
  };
  canvas.onkeydown=e=>{
    const cmd={"+":1,"=":1,"-":-1,"0":0};
    if(Object.hasOwn(cmd,e.key)){magnify(cmd[e.key]);e.preventDefault();}
  };
  return {set,release,
    state:()=>({layout:wipe?"wipe":"two",split:Number(cut.value),magnification:levels[zoom],
      focus,marks:compact(),opening:compact()&&locked?openingAt(items,locked)??null:null,sample:locked?{...locked,projected:mask[(locked.y*grid.size[0]+locked.x)*4+3]===255}:null})};
}
