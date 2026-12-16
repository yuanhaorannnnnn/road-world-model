import {facadeKey, nearest} from "./elevation-model.mjs";
import {board} from "./elevation-board.mjs";
import {distanceLabel} from "./tracks.mjs";

const el=key=>RW.byId("facade-"+key);
const percent=v=>(100*v).toFixed(1)+"%";
const count=v=>v.toLocaleString("zh-CN");

export function elevations(world,doc,reader,{pause,visit},signal){
  const book=doc.elevations,dialog=RW.byId("facade");
  if(!book?.items?.length)return null;
  const rows=book.items,select=el("choice"),viewer=board(el,signal);
  const {render}=book;
  let selected,task,mode,feedbackID,ready=false;
  const clear=()=>{
    task?.abort();task=null;ready=false;viewer.release();
    for(const name of ["original","render"])el(name).removeAttribute("href");
    el("save").disabled=true;el("feedback").hidden=true;
    clearTimeout(feedbackID);
  };
  signal.addEventListener("abort",clear,{once:true});
  function feedback(value){
    el("feedback").textContent=value;
    el("feedback").hidden=false;
    clearTimeout(feedbackID);feedbackID=setTimeout(()=>{el("feedback").hidden=true;},2900);
  }
  const labels=new Map();
  for(const row of rows){
    const label=distanceLabel(row.station_m)+"　"+row.address;
    labels.set(label,(labels.get(label)||0)+1);
  }
  for(const [i,row] of rows.entries()){
    const label=distanceLabel(row.station_m)+"　"+row.address;
    const side=labels.get(label)>1?"　"+row.width_m.toFixed(1)+" m":"";
    const cuts=row.details?.cuts?.length;
    const item=RW.text("option",label+side+(cuts?"　·　"+cuts+" 处标注":""));
    item.value=row.id;
    item.dataset.index=i;
    select.append(item);
  }
  el("open").hidden=RW.byId("key-facade").hidden=RW.byId("hint-facade").hidden=false;
  function describe(row){
    select.value=row.id;
    const {grid}=row,number=String(select.selectedIndex+1).padStart(2,"0");
    el("name").textContent=row.address;
    const plan=row.details||{};
    const inferred=plan.cuts?.length?"开口位置由航测图判读。框内有投影仍可能被遮挡。":
      plan.assumed_rise_m?"玻璃折面凸起 "+plan.assumed_rise_m+" m 为估计。":
      plan.sign==="interpretation"?"展廊图案与标牌为推断。":"斜纹处缺少投影，覆盖区域可能有遮挡。";
    el("basis").textContent=inferred+"模型使用同一份航测资料，无法独立验证精度。";
    el("detail").hidden=!row.framing?.detail;
    const chapter=doc.chapters.find(c=>row.station_m<=c.to_m);
    el("place").textContent=[chapter?.name,distanceLabel(row.station_m),"立面宽 "+row.width_m.toFixed(2)+" m",
      "EGID "+row.egid].filter(Boolean).join("　·　");
    el("counter").textContent=number+" / "+rows.length;
    el("share").textContent=el("fill").style.width=percent(row.occupied/row.samples);
    const step=Number((grid.spacing_m*100).toFixed(2));
    el("stats").textContent=count(row.occupied)+" / "+count(row.samples)+" 像素　·　采样间隔 "+step+
      " cm　·　"+render.engine+" 等比例正投影";
  }
  async function show(row,options){
    if(ready)mode=viewer.state().layout;
    clear();
    selected=row;
    describe(row);
    task=new AbortController();
    const local=task.signal;
    dialog.setAttribute("aria-busy","true");
    el("status").textContent="正在读取同一平面的两幅图…";
    el("retry").hidden=true;
    const pairs=[[row.projection,"original",1],[row.illustration,"render",render.scale]];
    const pending=[];
    try{
      const buffers=await Promise.all(pairs.map(([file])=>reader.read(file,local)));
      for(const [i,[file,name,scale]] of pairs.entries()){
        local.throwIfAborted();
        const bitmap=await createImageBitmap(new Blob([buffers[i]],{type:"image/png"}));
        pending.push(bitmap);
        const [w,h]=row.grid.size;
        if(bitmap.width!==w*scale || bitmap.height!==h*scale)throw Error("两幅图的投影比例不一致。");
        local.throwIfAborted();
        const link=el(name);
        link.download=world.id+"-"+row.id+"-"+name+".png";
        link.href=reader.location(file);
      }
      viewer.set(row,pending[0],pending[1],options?.layout?options.layout==="wipe":mode==="wipe",
        options?.split??50,options);
      pending.length=0;
      ready=true;
      el("status").textContent="";
      dialog.setAttribute("aria-busy","false");
      el("save").disabled=false;
    }catch(error){
      if(local.aborted)return;
      clear();
      el("status").textContent="无法核对这个立面。"+error.message;
      el("retry").hidden=false;
    }finally{for(const image of pending)image.close();}
  }
  function step(delta){
    const i=(select.selectedIndex+delta+rows.length)%rows.length;
    show(rows[i]);
  }
  function open(m,id,view){
    pause();
    const row=rows.find(item=>item.id===id)||nearest(rows,m);
    if(!dialog.open)dialog.showModal();
    dialog.querySelector(".facade-sheet").scrollTop=0;
    show(row,view);
  }
  el("next").onclick=()=>step(1);el("prev").onclick=()=>step(-1);
  el("retry").onclick=()=>show(selected);
  select.onchange=()=>show(rows[select.selectedIndex]);
  el("visit").onclick=()=>{dialog.close();visit(facadeKey(selected));};
  el("detail").onclick=()=>{dialog.close();visit(facadeKey(selected,true));};
  el("save").onclick=()=>{
    if(!ready)return;
    const proof={schema:"roadworld.elevation-review.v1",world:world.id,version:world.version,
      reference:doc.reference,origin:doc.origin,source:doc.meta.label,method:book.method,
      shared_source:book.shared_source,inputs:{survey:book.register,models:book.models},
      render,entry:selected,view:viewer.state(),
      limitations:[
        "Both sides share the same source survey. Geometry and openings are partially inferred.",
        "Authored rectangles use the top-left origin in metres. Counts include only pixel centres inside each rectangle.",
        "Coverage counts finite projections in a rectangle, including occluders. It is not an accuracy score.",
        "Corner error measures camera framing only. A selected point is on the projection plane, not a 3D hit."
      ]};
    RW.save(new Blob([JSON.stringify(proof,null,2)+"\n"],{type:"application/json"}),
      world.id+"-"+selected.id+"-"+world.version.slice(0,10)+".json");
  };
  el("link").onclick=async()=>{
    const view=ready?viewer.state():null;
    const link=location.origin+RW.url("/district.html",world,{facade:selected.id,m:selected.station_m,
      layout:view?.layout,split:view?.split,mag:view?.magnification,u:view?.focus.u,v:view?.focus.v,
      px:view?.sample?.x,py:view?.sample?.y,marks:view?.marks?1:undefined});
    try{
      await navigator.clipboard.writeText(link);
      feedback("已复制，请在同一台电脑的本地服务打开");
    }catch{window.prompt("复制本机对照链接",link);}
  };
  dialog.addEventListener("keydown",e=>{
    if(e.target.closest("input,select")||e.metaKey||e.ctrlKey||e.altKey)return;
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){
      step(e.key==="ArrowLeft"?-1:1);
      e.preventDefault();
    }
  });
  dialog.addEventListener("close",()=>{if(!dialog.open)clear();});
  function deep(){
    const p=RW.params,id=p.get("facade");
    if(!id||!rows.some(r=>r.id===id))return false;
    const number=k=>p.get(k)?.trim()&&Number.isFinite(+p.get(k))?+p.get(k):undefined;
    open(doc.meta.entry_m,id,{layout:p.get("layout"),split:number("split"),mag:number("mag"),
      u:number("u"),v:number("v"),x:number("px"),y:number("py"),marks:number("marks")===1});
    return true;
  }
  const weakest=()=>rows.reduce((a,b)=>a.occupied/a.samples>b.occupied/b.samples?b:a);
  return {open,deep,weakest};
}
