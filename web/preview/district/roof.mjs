import {buildingName} from "./structure-model.mjs";
import {roofIndex,decodeRoof,exportProfile,pickOnTransect,nextGroup} from "./roof-model.mjs";
import {projection,sectionChart} from "./roof-chart.mjs";

const el=name=>RW.byId(name?"roof-"+name:"roof");
const set=(key,value)=>{el(key).textContent=value;};
const finite=Number.isFinite;
const nm=v=>v.toLocaleString("zh-CN");
const m=(v,digits=2)=>finite(v)?v.toFixed(digits)+" m":"缺测";
const many=p=>p.layers.length>1;
const signed=v=>finite(v)?(Math.abs(v)<.005?"":v<0?"−":"+")+m(Math.abs(v)):"无法比较";
const metresFromOrigin=(offset,z)=>finite(z)?m(z+offset):"缺测";

export function roofProfiles(world,doc,assets,pause,locate,signal){
  const header=doc.structures?.profiles;
  if(!header)return null;
  const index=roofIndex(header,doc.structures.items);
  const dlg=el(), map=el("map"),chart=el("graph"),select=el("line"),scrub=el("at");
  const options=Array.from(dlg.querySelectorAll("[data-surface]"));
  const keys=Array.from(dlg.querySelectorAll("[data-roof-key]"));
  const [east,north,base]=doc.origin;
  let entry,profile,image,decode,pending,request,view="upper",at=0,inverse,readX;
  const hidden=new Set();
  const position=z=>metresFromOrigin(base,z);
  const reload=()=>open(entry.building.id);
  const dispose=()=>{
    request?.abort();request=null;
    image?.close();image=null;profile=null;
  };
  function status(message,retry=false) {
    el("message").hidden=!message;
    el("retry").hidden=!retry;
    set("status",message);
    el("body").hidden=el("foot").hidden=!!message;
    el("save").disabled=!!message;
  }
  function draw(){
    if(!dlg.open||!image||!profile||el("body").hidden||!map.clientWidth)return;
    const a=projection(map,entry,image,{profile,index:at},view);
    inverse=a.toWorld;
    el("scale").style.width=a.bar+"px";
    set("scale",a.step+" m");
    readX=sectionChart(chart,profile,at,hidden,view,base);
  }
  function focusPoint(i) {
    if(!profile)return;
    const {line,points}=profile;
    at=Math.round(Math.max(0,Math.min(points.length-1,i)));
    const p=points[at],n=p.layers.length;
    scrub.max=points.length-1;
    scrub.value=at;
    scrub.setAttribute("aria-valuetext",m(p.s)+"，第 "+(at+1)+" 个点");
    el("prev").disabled=!at;
    el("next").disabled=at===points.length-1;
    set("position",m(p.s)+"　·　"+nm(at+1)+" / "+nm(points.length));
    set("delta",signed(p.difference));
    for(const k of ["solid","aerial","laser","model"])set("z-"+k,position(p[k]));
    set("count",n?"航测交面 × "+n:"航测无交面");
    const stack=el("stack");
    stack.replaceChildren(...p.layers.map((z,j)=>RW.text("span",position(z),
      j===(view==="lower"?n-1:0)?"seen":"")));
    stack.scrollLeft=view==="lower"?stack.scrollWidth:0;
    const gap=n>1?p.layers[0]-p.layers[n-1]:null;
    let note= n===0 ? "这个位置没有航测网格交点。缺测处不补值。" :
      n===1 ? "此处只有一个航测交面。单层也可能是树冠或其他遮挡物。" :
        "上下相隔 "+m(gap)+"，同一处可能有树冠、吊臂和屋面。";
    if(view==="lower"&&n>1)note+=" 高差仍按最高面计算。";
    else note+=" 航测参与建模，不能独立验证精度。";
    set("note",note);
    set("crs","LV95　"+(east+p.x).toFixed(2)+"  /  "+(north+p.y).toFixed(2)+"　·　LN02");
    set("offset",finite(p.laser)?"最近建筑回波偏离 "+m(Math.hypot(p.dx,p.dy)):"0.4 m 内无建筑回波");
    set("paired","可比位置 "+nm(line.hits[4])+" / "+nm(line.count));
    draw();
  }
  function changeView(next){
    view=next;
    for(const button of options)button.setAttribute("aria-pressed",String(button.dataset.surface===next));
    focusPoint(at);
  }
  function lineAt(line){
    profile=decode(line);
    const extra=entry.lines.length>1;
    select.hidden=!extra;el("main").hidden=extra;
    select.value=line.tag;
    set("main","长轴剖面　"+m(profile.length,1));
    const count=line.multiple;
    set("multiple",count?"多层交点 "+nm(count)+" 处":"未见多层");
    el("multiple").disabled=!count;
    el("largest").disabled=profile.peak===null;
    focusPoint(profile.peak??Math.floor(line.count/2));
  }
  async function load(){
    if(decode)return;
    if(!pending)pending=Promise.all([assets.read(header,signal),assets.read(header.crossings,signal)])
      .then(([a,b])=>{decode=decodeRoof(header,a,b);})
      .finally(()=>{pending=null;});
    await pending;
  }
  async function open(gid){
    const row=index.groups.get(gid);
    if(!row)return;
    pause();
    dispose();entry=row;
    const controller=new AbortController();
    request=controller;
    hidden.clear();
    for(const key of keys)key.setAttribute("aria-pressed","true");
    changeView("upper");
    const b=row.building;
    set("title",buildingName(b));
    set("context","屋顶剖面　 /　EGID "+b.egid+"　 /　沿线 "+(b.survey_m/1000).toFixed(2)+" km"+
      (b.registry?.status===1007?"　 /　登记已拆":""));
    status("正在核对航测投影和高度…");
    if(!dlg.open)dlg.showModal();
    dlg.scrollTop=0;
    try{
      const [,pixels]=await Promise.all([load(),assets.read(row.plate,controller.signal)]);
      if(request!==controller||!dlg.open)return;
      const bitmap=await createImageBitmap(new Blob([pixels],{type:"image/jpeg"}));
      if(request!==controller||!dlg.open){bitmap.close();return;}
      image=bitmap;
      if(image.width!==header.size*2||image.height!==header.size)throw Error("航测投影尺寸与记录不符。");
      const part=row.plate.valid/(header.size**2);
      set("source","2025 航测网格"+(part<1?" · 斜纹为缺测":"")+"  /  Stadt Zürich");
      select.replaceChildren(...row.lines.map((l,j)=>{
        const name=l.tag==="span"?"长轴剖面":"补充剖面 "+j;
        return new Option(name+" · "+m(Math.hypot(l.b[1]-l.a[1],l.b[0]-l.a[0]),1),l.tag);
      }));
      status("");
      lineAt(row.primary);
    }catch(e){
      if(request===controller&&!controller.signal.aborted)status(e.message||"未能读取屋顶剖面。",true);
    }
  }
  function pick(canvas,read) {
    const update=e=>{
      if(!profile)return;
      const r=canvas.getBoundingClientRect();
      focusPoint(read(e.clientX-r.left,e.clientY-r.top));
    };
    canvas.addEventListener("pointerdown",e=>{
      if(e.button||!e.isPrimary)return;
      e.preventDefault();canvas.setPointerCapture(e.pointerId);
      scrub.focus({preventScroll:true});update(e);
    },{signal});
    canvas.addEventListener("pointermove",e=>{
      if(e.isPrimary&&canvas.hasPointerCapture(e.pointerId))update(e);
    },{signal});
  }
  pick(chart,x=>readX(x));
  pick(map,(x,y)=>pickOnTransect(profile.line,...inverse(x,y)));
  select.onchange=()=>{
    try{lineAt(entry.lines.find(l=>l.tag===select.value));}
    catch(e){status(e.message,true);}
  };
  el("multiple").onclick=()=>focusPoint(nextGroup(profile.points,at,many));
  el("largest").onclick=()=>focusPoint(profile.peak);
  el("prev").onclick=()=>focusPoint(at-1);
  el("next").onclick=()=>focusPoint(at+1);
  scrub.oninput=()=>focusPoint(Number(scrub.value));
  el("retry").onclick=reload;
  el("locate").onclick=()=>{dlg.close();locate(entry.building);};
  for(const button of options)button.onclick=()=>changeView(button.dataset.surface);
  for(const key of keys){
    key.title="切换曲线显示，数值保留全部数据层";
    key.onclick=()=>{
      const k=key.dataset.roofKey;
      if(hidden.has(k))hidden.delete(k);
      else if(hidden.size===keys.length-1)return;
      else hidden.add(k);
      key.setAttribute("aria-pressed",String(!hidden.has(k)));
      draw();
    };
  }
  el("save").onclick=()=>{
    if(!profile)return;
    const content=exportProfile(world,doc,entry,profile,at,view);
    RW.save(new Blob([JSON.stringify(content,null,2)+"\n"],{type:"application/json"}),
            world.id+"-roof-"+entry.building.id+"-"+profile.line.tag+".json");
  };
  dlg.addEventListener("keydown",e=>{
    if(!profile||e.altKey||e.ctrlKey||e.metaKey||e.target===select||e.target===scrub)return;
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){
      e.preventDefault();focusPoint(at+(e.key==="ArrowLeft"?-1:1));
    }
  },{signal});
  dlg.addEventListener("close",()=>{if(!dlg.open)dispose();},{signal});
  const observer=new ResizeObserver(draw);
  observer.observe(map);observer.observe(chart);
  signal.addEventListener("abort",()=>{observer.disconnect();dispose();},{once:true});
  return {open,index};
}
