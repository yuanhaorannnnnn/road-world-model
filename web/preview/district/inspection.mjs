import {epochs, conditions, conditionName, signed, nearest, summaryView, lineIndex,
        selectedLines, referenceRows, crop, validateReport} from "./section.mjs";
import {paintSeries,paintChip} from "./painter.mjs";
import {clamp} from "./tracks.mjs";

const {byId:$,text}=RW;
const el=id=>$("paint-"+id);
const pressed=(b,state)=>b.setAttribute("aria-pressed",String(!!state));
const write=(key,s)=>{el(key).textContent=s;};
const toNumber=x=>x!=null&&String(x).trim()!==""&&Number.isFinite(Number(x))?Number(x):null;
const locationLabel=(x,d=0)=>x.toLocaleString("zh-CN",{maximumFractionDigits:d})+" m";
const viewName=(i,n)=>i===n?"越线处":"截面 "+(i+1);
const ready=x=>x?.status==="matched";
const label=x=>ready(x)?signed(x.error_m):x?.status==="contested"?"峰位冲突":x?"缺测":"无预测";
const pauseButtons=["back","next","event","worst","missing","select","visit","link","save"];
function problem(node,message,retry){
  const button=text("button","重试");
  button.onclick=retry;
  node.replaceChildren(text("span",message),button);
  node.hidden=false;
}

export function inspection(world,doc,route,reader,actions,signal){
  const meta=doc.inspection,dlg=$("paint"),entry=el("open");
  if(!meta)return null;
  entry.hidden=$("key-paint").hidden=$("hint-paint").hidden=false;
  const {regular:n,sections:anchors}=meta,selector=el("select");
  const source=el("source"),held=el("held"),pair=[source,held];
  const timeline=el("seek"),tip=el("tip"),feedback=el("feedback"),review=el("review"),wait=el("wait");
  let data,series,index=0,condition=conditions[0],stripe=null,zoom=false,raw=false,loading,views,rows,active,coords;
  let readId=0,media,activeId=-1;
  const buttons=[...el("tests").querySelectorAll("button")];
  const standard=anchors.slice(0,n);
  const crossing=route.crossing("approach",0);
  const onChange=()=>{tip.hidden=true;};
  const current=()=>anchors[index];
  const draw=focus=>{
    if(!views||activeId!==index||!rows)return;
    const grid=data.grids[index];
    const offset=active?.pairs[1]?.expected_m??active?.pairs[0]?.expected_m??0;
    const window=crop(grid.bounds,grid.held,offset,zoom);
    coords=epochs.map((k,e)=>paintChip(pair[e],views[e],window,grid[k],rows[e],condition,stripe,raw,focus));
  };
  function dropImages(){
    if(views)for(const item of views)item.close();
    coords=views=null;
    activeId=-1;
  }
  async function photos(){
    const here=index,anchor=current();
    media?.abort();media=new AbortController();
    const thisLoad=media;
    dropImages();
    wait.textContent="校验两期影像";wait.hidden=false;
    const results=await Promise.allSettled(epochs.map(async k=>{
      const bytes=await reader.read(anchor[k],thisLoad.signal);
      const frame=await createImageBitmap(new Blob([bytes],{type:"image/png"}));
      if(frame.width!==384||frame.height!==384){
        frame.close();throw Error("影像尺寸不匹配。");
      }
      return frame;
    }));
    const ok=results.filter(r=>r.status==="fulfilled").map(r=>r.value);
    if(ok.length!==2||thisLoad.signal.aborted||here!==index||!dlg.open){
      for(const image of ok)image.close();
      if(!thisLoad.signal.aborted&&here===index&&dlg.open){
        problem(wait,"影像对未通过校验，已隐藏两个画面。",photos);
      }
      return;
    }
    views=ok;activeId=here;draw();wait.hidden=true;
  }
  function explain(){
    const output=el("readout");
    output.replaceChildren();
    const near=index===n;
    if(!active){
      output.append(text("p","此处没有可供比对的预测标线。浅色空圈只表示影像候选峰。"));
      return;
    }
    const observed=active.pairs[1],id=active.mark.stripe;
    const prediction=rows[1].predictions.find(r=>r.stripe===id);
    const prefix="#"+id+" · "+(active.mark.ink==="yellow"?"黄线":"白线");
    output.append(text("strong",prefix+(prediction?(prediction.stroke?" · 线段内":" · 虚线间隔内"):"")));
    if(ready(observed)){
      const peak=rows[1].candidates[observed.peak];
      const support=peak.samples+" 列，沿程 "+peak.along_m[0].toFixed(1)+" 至 "+peak.along_m.at(-1).toFixed(1)+" m";
      output.append(text("p","预测 "+signed(observed.expected_m)+"，观测 "+signed(observed.observed_m)+
        "。取自 "+support+"。"));
      if(observed.competing_peaks.length)output.append(text("p","附近还有位置相近的候选峰，匹配有歧义。"));
      if(condition!==conditions[0]){
        const prior=rows[1].associations.reference.pairs.find(x=>x.stripe===id);
        if(ready(prior)&&prior.peak!==observed.peak)
          output.append(text("p","平移后改配到另一个峰，两个误差使用的观测不同。"));
      }
    }else{
      output.append(text("p",observed?.status==="contested"?
        "候选峰已配给别的标线。此处缺少独立匹配。":"未找到可匹配的影像峰。遮挡、标线间隙或外观变化都可能造成缺测。"));
    }
    if(near){
      output.append(text("p","取邻车中心原位越线的截面。平移仅改变预测线位，未重跑车辆，此处单独统计。"));
    }else{
      output.append(text("p","偏差取预测减观测，向左为正。点选标线可在两张影像中定位。"));
    }
  }
  function selectLine(line){
    active=line;
    stripe=line?.mark.stripe??null;
    for(const b of el("lines").querySelectorAll("button"))pressed(b,Number(b.dataset.stripe)===stripe);
    explain();draw();
  }
  function compose(){
    series=summaryView(data,condition);
    rows=referenceRows(data,index);
    const isCross=index===n,station=current().station_m;
    dlg.dataset.section=String(index);
    dlg.dataset.test=condition;
    const association=rows[1].associations[condition];
    write("street",rows[1].street+" · "+locationLabel(station,3));
    el("back").disabled=index===0;
    el("next").disabled=index===n-1;
    el("worst").disabled=series.worst<0;
    el("missing").disabled=!series.absent.length;
    selector.value=String(index);
    pressed(el("event"),isCross);
    pressed(el("worst"),series.worst===index);
    pressed(el("missing"),series.absent.includes(index));
    write("value",association.median_error_m==null?"证据不足":signed(association.median_error_m));
    write("count",association.pairs.length?association.pairs.filter(ready).length+" / "+association.pairs.length+" 条匹配":"无预测线位");
    for(const b of buttons)pressed(b,b.dataset.test===condition);
    const list=el("lines");
    list.replaceChildren();
    const h=text("div");
    h.append(text("span","标线"),text("span","2025"),text("span","2026"));
    list.append(h);
    const all=selectedLines(rows,condition);
    for(const item of all){
      const b=text("button"),id=item.mark.stripe;
      b.dataset.stripe=id;
      const name=text("span"),ink=text("i");ink.dataset.ink=item.mark.ink;
      name.append(ink,text("span","#"+id));
      b.append(name,...item.pairs.map(p=>text("span",label(p),ready(p)?null:"unseen")));
      b.onclick=()=>selectLine(item);
      list.append(b);
    }
    if(!all.length)list.hidden=true;
    else list.hidden=false;
    selectLine(all[lineIndex(all,stripe)]);
    const picked=list.querySelector('button[aria-pressed=true]');
    if(picked&&picked.offsetTop+picked.offsetHeight>list.clientHeight)
      list.scrollTop=Math.max(0,picked.getBoundingClientRect().bottom-list.getBoundingClientRect().bottom+list.scrollTop+2);
    else list.scrollTop=0;
    write("support","全线 · "+series.matched+" / "+n+" 处有匹配");
    const common=series.common.reference.supported;
    write("compare",!common?"三组无共同观测位置":common+" 处共同位置的平均绝对偏差　"+
      conditions.map((key,i)=>conditionName[i]+" "+series.common[key].mae_m.toFixed(3)+" m").join("　"));
    write("end",(doc.meta.survey_length_m/1000).toFixed(2)+" km");
    const pos=current().station_m/doc.meta.survey_length_m;
    paintSeries(el("plot"),series,index,pos);
    timeline.value=String(isCross?nearest(standard,station):index);
    timeline.setAttribute("aria-valuetext",viewName(index,n)+"，"+locationLabel(station,3));
    const visit=el("visit");
    visit.lastChild.textContent=isCross?"查看越线":"回到街景";
    visit.disabled=!!(isCross&&!Number.isFinite(crossing?.time_s));
  }
  function move(i,nextStripe=null){
    if(!data||!dlg.open)return;
    index=clamp(i,0,n);
    stripe=nextStripe??(index===n?data.crossing_stripe:null);
    compose();
    if(index!==activeId)photos();
  }
  function change(step){
    if(index!==n)return move(clamp(index+step,0,n-1));
    const after=standard.findIndex(a=>a.station_m>current().station_m);
    move(clamp((after<0?n:after)+(step<0?-1:0),0,n-1));
  }
  function together(event){
    const rect=event.currentTarget.getBoundingClientRect();
    return [384*(event.clientX-rect.left)/rect.width,384*(event.clientY-rect.top)/rect.height];
  }
  pair.forEach((canvas,i)=>{
    canvas.onpointermove=e=>draw(together(e));
    canvas.onpointerleave=()=>draw();
    canvas.onclick=e=>{
      if(!coords||raw)return;
      const [x,y]=together(e);
      const closest=coords[i].map(({where:[u,v],stripe})=>[Math.hypot(x-u,y-v),stripe]).sort((a,b)=>a[0]-b[0])[0];
      if(closest && closest[0]<27){
        el("lines").querySelector('button[data-stripe="'+closest[1]+'"]')?.click();
      }
    };
  });
  for(const b of buttons)b.onclick=()=>{condition=b.dataset.test;compose();};
  el("event").onclick=()=>move(n);
  el("worst").onclick=()=>move(series.worst);
  el("missing").onclick=()=>move(series.absent.find(i=>i>index)??series.absent[0]);
  el("visit").onclick=()=>{
    dlg.close();
    if(index===n)actions.jumpEvent("approach",crossing.time_s,0);
    else actions.street(current().station_m);
  };
  el("zoom").onclick=()=>{zoom=!zoom;pressed(el("zoom"),zoom);draw();};
  el("raw").onclick=()=>{raw=!raw;pressed(el("raw"),raw);draw();};
  el("back").onclick=()=>change(-1);
  el("next").onclick=()=>change(1);
  selector.onchange=()=>move(Number(selector.value));
  timeline.max=String(n-1);
  timeline.oninput=()=>move(Number(timeline.value));
  timeline.onpointermove=e=>{
    if(!series)return;
    const rect=timeline.getBoundingClientRect();
    const x=clamp(e.clientX-rect.left,0,rect.width);
    const i=clamp(Math.round((x-7)/(rect.width-14)*(n-1)),0,n-1);
    tip.textContent=locationLabel(anchors[i].station_m)+" · "+signed(series.values[i]);
    tip.hidden=false;tip.style.left=clamp(x,92,rect.width-92)+"px";
  };
  timeline.onpointerleave=onChange;
  dlg.addEventListener("keydown",e=>{
    if(!data||e.target.matches("select,input")||e.altKey||e.ctrlKey||e.metaKey)return;
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){
      e.preventDefault();change(e.key==="ArrowLeft"?-1:1);
    }
  });
  dlg.addEventListener("close",()=>{
    readId++;media?.abort();dropImages();onChange();
  });
  signal.addEventListener("abort",()=>{media?.abort();dropImages();},{once:true});
  function deepLink(){
    return location.origin+RW.url("/district.html",world,{m:current().station_m,
      inspect:index===n?"crossing":index,test:condition,stripe,zoom:zoom?1:null,raw:raw?1:null});
  }
  el("link").onclick=async()=>{
    const link=deepLink();
    try{
      await navigator.clipboard.writeText(link);
      write("street","已复制当前核验链接 · 仅本机同一服务可用");
      const position=index;
      setTimeout(()=>{if(index===position&&rows)write("street",rows[1].street+" · "+locationLabel(current().station_m,3));},2000);
    }catch{window.prompt("复制本机核验链接",link);}
  };
  el("save").onclick=()=>{
    const file={schema:"roadworld.paint-section.v1",world:world.id,version:world.version,
      index,condition,selected_stripe:stripe,regular:index<n,reference:doc.reference,inputs:doc.bindings,
      chip:current(),acquisition:data.ledger.chips[index],pixel_metres:data.pixel_m,grid:data.grids[index],
      along_m:data.along_m,source:rows[0],held:rows[1],survey:doc.proof.second_view,
      analysis:meta.analysis,detector_inputs:meta.observations,markings:meta.markings,
      limitations:["Contrast peaks are candidates, not ground truth. Missing observations are not zero.",
        "All three predictions rematch independently. The same section may have different matches.",
        "The extra sample uses the original crossing. Shifting the predictions does not rerun physics."]};
    RW.save(new Blob([JSON.stringify(file,null,2)+"\n"],{type:"application/json"}),
      world.id+"-section-"+(index===n?"crossing":String(index+1))+"-"+condition+".json");
  };
  for(const [i,anchor] of anchors.entries()){
    const option=text("option",(i===n?"越线 · ":String(i+1).padStart(3,"0")+" ／ "+n+"　")+locationLabel(anchor.station_m,3));
    option.value=String(i);selector.append(option);
  }
  async function open({station,focus,at,test,line,expanded=false,original=false}={}){
    actions.pause();
    if(!dlg.open)dlg.showModal();
    const mine=++readId;
    onChange();
    el("body").scrollTop=0;el("method").open=false;
    zoom=expanded;raw=original;
    pressed(el("raw"),raw);pressed(el("zoom"),zoom);
    condition=conditions.includes(test)?test:conditions[0];
    if(!data){
      pauseButtons.forEach(k=>el(k).disabled=true);
      review.hidden=true;
      write("feedback","正在核对两期采集记录");
      try{
        if(!loading)loading=reader.read(meta.analysis,signal).then(buffer=>
          validateReport(meta,JSON.parse(new TextDecoder().decode(buffer)))).finally(()=>{loading=null;});
        const found=await loading;
        if(mine!==readId||!dlg.open)return;
        data=found;
        write("code","SHA-256  "+data.result_sha256);
        write("method-text","以 2025 年底图解释标线，冻结预测与提取方法后，使用 2026 年夏季独立航摄影像复核。"+
          "从 25 m 起每 50 m 取一处，共 "+n+" 处。另在原位越线处取一张，主线统计不包含此图。"+
          "2025 年影像点取自 0.1 m 间距的原采样带，2026 年按截面坐标采样。");
      }catch{
        if(mine===readId&&dlg.open)problem(feedback,"核验记录不可用，街景仍可查看。",()=>open({station,focus,at,test,line}));
        return;
      }
    }
    pauseButtons.forEach(k=>el(k).disabled=false);
    feedback.replaceChildren();review.hidden=false;
    let i=Number.isInteger(at)&&at>=0&&at<n?at:nearest(standard,station??doc.meta.entry_m);
    if(focus==="crossing")i=n;
    if(focus==="worst")i=Math.max(0,summaryView(data,condition).worst);
    move(i,line);
  }
  const deep=()=>{
    const query=RW.params;
    if(!query.has("inspect"))return;
    const to=query.get("inspect");
    open({focus:to,at:toNumber(to),station:toNumber(query.get("m")),test:query.get("test"),
      line:toNumber(query.get("stripe")),expanded:query.get("zoom")==="1",original:query.get("raw")==="1"});
  };
  return {open,deep};
}
