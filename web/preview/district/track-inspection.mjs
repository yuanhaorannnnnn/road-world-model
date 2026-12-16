import {nearestDrive} from "./axis-model.mjs";
import {makeSections,observe,measure,nearestSection,exportTrack,eyeAt,storedStations} from "./track-model.mjs";
import {sectionMap,sectionRule} from "./track-map.mjs";

const {byId:$,text}=RW;
const meters=d=>d.toFixed(3)+" m";
function gap(v){
  const d=Math.abs(v)*1000;
  return d===0?"0 mm":d<1?"< 1 mm":d<100?d.toFixed(1)+" mm":(d/10).toFixed(1)+" cm";
}

export function trackInspection(world,doc,guide,assets,visit,pause,signal){
  const meta=doc.proof?.railway;
  if(!meta)return null;
  const dlg=$("gauge"),rows=$("gauge-values"),plan=$("gauge-plan"),rule=$("gauge-rule");
  const picker=$("gauge-axis"),at=$("gauge-at"),wrong=$("gauge-wrong");
  const cases=[...dlg.querySelectorAll("[data-case]")],sizes=[...dlg.querySelectorAll("[data-size]")];
  const photo=$("gauge-photo"),refs=$("gauge-refs");
  let book,point,drive,pending,scale=12,undo=null,scheduled=0;
  const cache=new Map(),failed=new Set();
  const pinned=()=>point&&book.groups.get(point.asset);
  const held=el=>el.getAttribute("aria-pressed")==="true";
  const pressed=(el,v)=>el.setAttribute("aria-pressed",String(!!v));
  const draw=()=>{
    if(scheduled)return;
    scheduled=requestAnimationFrame(()=>{
      scheduled=0;
      if(!dlg.open||!point||$("gauge-work").hidden)return;
      const bitmaps=visibleTiles();
      undo=sectionMap(plan,point,book,{scale,control:wrong.checked,reference:held(refs),
        photo:held(photo),bitmaps,metadata:meta.aerial});
      sectionRule(rule,point,wrong.checked);
    });
  };
  function visibleTiles(){
    const head=meta.aerial,tiles=[],edge=head.step_m;
    const enabled=held(photo);
    const active=new Set();
    let missing=false;
    if(enabled){
      const radius=scale/Math.sqrt(2);
      const visible=([x,y])=>point.x>=x*edge-radius&&point.x<=(x+1)*edge+radius&&
        point.y>=y*edge-radius&&point.y<=(y+1)*edge+radius;
      missing=head.missing.some(visible);
      for(const tile of head.tiles){
        if(!visible(tile.cell))continue;
        const key=tile.key;
        active.add(key);
        if(failed.has(key)){missing=true;continue;}
        const item=cache.get(key);
        if(item?.image)tiles.push(item);
        else if(!item)load(tile);
      }
    }
    for(const [key,entry]of cache){
      if(active.has(key))continue;
      entry.abort.abort();entry.image?.close();cache.delete(key);
    }
    $("gauge-credit").textContent=(!enabled?"平面截线 · 两侧各 1 m":missing?"部分航片缺失 · 仅看线位":
      tiles.length<active.size?"读取航片…":head.credit);
    return tiles;
  }
  async function load(tile){
    const key=tile.key,abort=new AbortController(),entry={tile,abort};
    cache.set(key,entry);
    try{
      const bytes=await assets.read(tile,abort.signal);
      const image=await createImageBitmap(new Blob([bytes],{type:"image/jpeg"}));
      if(abort.signal.aborted){image.close();return;}
      if(image.height!==meta.aerial.size_px||image.width!==image.height){
        image.close();throw Error("航片尺寸与地理范围不符");
      }
      entry.image=image;
    }catch(err){
      if(abort.signal.aborted)return;
      failed.add(key);
    }
    draw();
  }
  function release(){
    for(const e of cache.values()){e.abort.abort();e.image?.close();}
    cache.clear();failed.clear();
    if(scheduled)cancelAnimationFrame(scheduled);
    scheduled=0;undo=null;
  }
  function selection(p){
    if(!p)return;
    point=p;
    undo=null;
    const group=pinned(),n=group.samples.length;
    const status=observe(p),m=measure(p);
    if(!m)wrong.checked=false;
    wrong.disabled=!m;
    $("gauge-control").hidden=!m;
    refs.hidden=!p.comparable;
    rule.classList.toggle("control",wrong.checked);
    picker.value=String(p.asset);
    at.max=String(n-1);at.value=String(p.cursor);
    at.disabled=n<2;
    $("gauge-prev").disabled=!p.cursor;
    $("gauge-next").disabled=p.cursor===n-1;
    $("gauge-no").textContent=(p.cursor+1)+" / "+n;
    for(const b of cases){
      const q=book.corners[b.dataset.case];
      b.disabled=!q;pressed(b,q===p);
    }
    $("gauge-gap").textContent=m?gap(m.delta):"—";
    $("gauge-mid").textContent=m?gap(m.offset):"—";
    rows.replaceChildren();
    const add=(k,v)=>rows.append(text("dt",k),text("dd",v));
    add("模型内缘间距",meters(p.width));
    if(m){
      add("VBZ 线位间距",meters(m.span));
      if(wrong.checked)add("错用轨距后相差",gap(m.control));
      add("中心相对资料",Math.abs(m.offset)<.001?"接近重合":m.offset>0?"偏右":"偏左");
    }else{
      add("名义轨距",meters(meta.gauges[p.system]));
      add("轨线交点",p.comparable?"左 "+p.na+" · 右 "+p.nb+" · 轴线 "+p.axes:"缺少参照");
    }
    const details={
      ambiguous:"轨道可能交叉，或轴线与钢轨不匹配。保留原始交点，暂不计算偏差。",
      missing:"钢轨与轴线交点不全。当前范围无法计算间距和中心差。",
      unavailable:"当前轨道只有构造记录，缺少另一套钢轨线位。不能从名义轨距判断现场位置。",
      single:wrong.checked?"红点只在当前截面演示另一种轨距。中心保持原位，模型和行车记录都不会变。":
        "沿白色截线比较两侧交点。资料的更新时期和测绘来源可能不同，差值不能当作现场定位精度。",
    };
    $("gauge-note").textContent=p.na===1&&p.nb===1&&p.axes>1
      ?"两侧各有一个钢轨交点，但截线穿过 "+p.axes+" 条轴线。直接相减会得到 "+gap(p.width-p.left-p.right)+" 的表观间距差，可能混用了不同轨道。"
      :details[status];
    draw();
  }
  function shift(n){
    const list=pinned().samples;
    selection(list[Math.max(0,Math.min(list.length-1,point.cursor+n))]);
  }
  function toggle(btn){
    if(btn===photo&&!held(btn))failed.clear();
    pressed(btn,!held(btn));draw();
  }
  for(const b of cases)b.onclick=()=>selection(book.corners[b.dataset.case]);
  for(const b of sizes)b.onclick=()=>{
    scale=Number(b.dataset.size);
    for(const e of sizes)pressed(e,b===e);
    draw();
  };
  picker.onchange=()=>selection(book.groups.get(Number(picker.value)).samples[0]);
  at.oninput=()=>selection(pinned().samples[at.valueAsNumber]);
  wrong.onchange=()=>selection(point);
  $("gauge-prev").onclick=()=>shift(-1);
  $("gauge-next").onclick=()=>shift(1);
  photo.onclick=()=>toggle(photo);
  refs.onclick=()=>toggle(refs);
  plan.onclick=e=>{
    if(!undo)return;
    const [x,y]=undo(e.offsetX,e.offsetY);
    selection(nearestSection(book.rows,x,y));
  };
  dlg.addEventListener("keydown",e=>{
    if(!point||$("gauge-work").hidden||["INPUT","SELECT"].includes(e.target.tagName))return;
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){
      e.preventDefault();shift(e.key==="ArrowRight"?1:-1);
    }
  },{signal});
  $("gauge-save").onclick=()=>{
    const json=JSON.stringify(exportTrack(world,doc,book,point),null,2)+"\n";
    RW.save(new Blob([json],{type:"application/json"}),world.id+"-track-"+point.i+"-"+world.version.slice(0,10)+".json");
  };
  $("gauge-view").onclick=()=>{
    const anchor=nearestDrive(drive,point);
    const key="track:"+point.i;
    storedStations.set(doc,{key,view:eyeAt(point,anchor.survey)});
    dlg.close();visit(key);
  };
  const watcher=new ResizeObserver(draw);watcher.observe(plan);
  dlg.addEventListener("close",()=>{if(!dlg.open)release();},{signal});
  signal.addEventListener("abort",()=>{release();watcher.disconnect();storedStations.delete(doc);},{once:true});
  async function fetchRecords(){
    const [data,raw]=await Promise.all([assets.read(meta.index,signal),assets.read(meta.table,signal)]);
    const loaded=makeSections(meta,JSON.parse(new TextDecoder().decode(data)),raw);
    drive=Array.from(guide.index(guide.columns[0]),s=>guide.at(s));
    const choices=[...loaded.groups.entries()].map(([k,group])=>{
      const s=nearestDrive(drive,group.samples[0]).survey;
      const tag=group.system==="SBB"?"SBB 铁路":"VBZ 电车";
      return {s,k,name:tag+" · "+group.short+"　起点约 "+(s/1000).toFixed(2)+" km"};
    });
    choices.sort((a,b)=>a.s-b.s);
    picker.replaceChildren(...choices.map(r=>new Option(r.name,String(r.k))));
    return loaded;
  }
  async function open(which="keep"){
    pause();
    if(!dlg.open)dlg.showModal();
    $("gauge-work").hidden=true;$("gauge-opening").hidden=false;
    $("gauge-retry").hidden=true;$("gauge-save").disabled=true;
    $("gauge-status").textContent="读取钢轨截面与运营方资料…";
    try{
      if(!book){pending??=fetchRecords();book=await pending;}
      if(!dlg.open)return;
      $("gauge-work").hidden=false;$("gauge-opening").hidden=true;
      $("gauge-save").disabled=false;
      selection((which==="keep"?point:book.corners[which])||book.corners.mid||book.rows[0]);
    }catch(err){
      pending=null;
      if(!dlg.open||signal.aborted)return;
      $("gauge-status").textContent=err.message;
      $("gauge-retry").hidden=false;
      $("gauge-retry").onclick=()=>open(which);
    }
  }
  $("gauge-return").onclick=()=>open();
  return {open};
}
