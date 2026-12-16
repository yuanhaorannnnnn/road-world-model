import {buildingName,buildingUse,structureBook,structureKey,retired} from "./structure-model.mjs";
import {plan} from "./structure-map.mjs";
import {distanceLabel} from "./tracks.mjs";

const el=id=>RW.byId("building-"+id);
const format=n=>n.toLocaleString("zh-CN");
const status=row=>retired(row)?"retired":"ordinary";
const removal=row=>(row.registry?.removed?row.registry.removed+" 年":"")+"登记已拆";

export function buildings(world,doc,reader,guide,scene,options,signal){
  if(!doc.structures||!scene.pickBuilding)return null;
  const {state,pause,survey,visit,jump,closeConflicts,compare,invalidate,message}=options;
  const book=structureBook(doc);
  const screen=RW.byId("screen"),panel=el("panel"),query=el("query");
  const candidates=el("results"),filters=el("filters");
  const tabs={all:"沿线",views:"有对照",retired:"已拆"};
  let group="all",rows=book.list,selected=null,hit=null,metadata,pointer,version;
  const mark=plan(el("plan"),book.list,guide,item=>show(item,true),signal);
  const set=(id,value)=>{el(id).textContent=value;};
  const edition=doc.structures.source?.edition;
  const enabled=()=>state.mode==="tour"&&!state.hub&&!screen.hasAttribute("data-live")&&
    !screen.classList.contains("clean");
  const active=()=>!panel.hidden;
  const help=()=>RW.byId("loading").hidden&&!document.querySelector("dialog[open]");
  el("open").hidden=RW.byId("key-building").hidden=RW.byId("hint-building").hidden=false;
  for(const button of filters.children){
    const k=button.dataset.group;
    const n=book.search("",k).length;
    button.hidden=!n;
    button.textContent=tabs[k]+" "+n;
    button.onclick=()=>{
      if(k===group)return;
      chooseFilter(k);
      show(book.nearby(selected.survey_m,k),true);
    };
  }
  function chooseFilter(k){
    group=k;
    rows=book.search("",group);
    for(const b of filters.children)b.setAttribute("aria-pressed",String(b.dataset.group===k));
  }
  function paint(){
    const row=selected;
    set("centre",state.shot===structureKey(row)?"复位机位":"定位建筑");
    const register=row.registry;
    panel.dataset.status=status(row);
    panel.dataset.solid=row.id;
    const index=rows.indexOf(row);
    el("prev").disabled=index<=0;
    el("next").disabled=index>=rows.length-1;
    set("index",distanceLabel(row.survey_m)+"　·　"+format(index+1)+" / "+format(rows.length));
    set("name",buildingName(row));
    el("name").title=row.addresses.join(" / ");
    const year=register?.built?"建于 "+register.built+" 年":"建造年份未知";
    set("caption",buildingUse(row)+"　·　"+year+(register?.storeys?"　·　登记 "+register.storeys+" 层":""));
    el("caption").title="登记层数可能计入阁楼或地下层，不能据此推定外墙窗排。";
    const problems=[];
    if(retired(row))problems.push(removal(row)+"，模型保留以供比对。");
    if(register?.built>2025)problems.push("登记建成年份晚于航测。");
    if(row.registry_offset_m>0)problems.push("登记点在轮廓外 "+row.registry_offset_m.toFixed(2)+" m。");
    if(!row.framing.visible)problems.push("自动机位未看到这栋楼。");
    set("alert",problems.join(""));el("alert").hidden=!problems.length;
    const views=book.views.get(row.id);
    el("compare").hidden=!views?.length;
    const metrics=[
      ["建筑编号","EGID "+row.egid],
      ["可用投影",row.planes?format(row.rectified)+" / "+format(row.planes)+" 面":"独立构件建模"],
    ];
    if(row.continued_finish?.length){
      metrics.push(["同楼推断饰面",format(row.continued_finish.length)+" 面"]);
    }
    if(row.opening_candidates){
      const extra=row.inferred_recesses>0?" · "+format(row.inferred_recesses)+" 处内凹":"";
      metrics.push(["窗洞候选",format(row.opening_candidates)+" 处"+extra]);
    }
    else if(views)metrics.push(["可核对立面",views.length+" 面"]);
    else metrics.push(["模型占地",format(Math.round(row.area_m2))+" m²"]);
    el("stats").replaceChildren(...metrics.flatMap(([label,value])=>[RW.text("dt",label),RW.text("dd",value)]));
    let provenance=edition?"登记 "+edition+" · ":"";
    if(state.version==="survey")provenance+="切回街景可点选建筑";
    else if(retired(row))provenance+="年代冲突，现状待核";
    else if(hit)provenance+="点选时略过树冠和街道设施";
    else if(state.shot===structureKey(row))provenance+="拖动环绕，单击改选";
    else provenance+="单击街景或小图改选";
    el("source").title="窗洞从同次航测影像推断，内凹深度按模型设定。点选使用带有归属的模型表面，略过树冠及街道设施。";
    el("highlight").disabled=state.version!=="street";
    set("source",provenance);
    version=state.version;
    mark(row);
  }
  function show(row,fly=false,pick=null){
    if(!row)return;
    pause();closeConflicts();
    if(!rows.includes(row))chooseFilter("all");
    setSearch(false);
    if(fly)visit(structureKey(row));
    selected=row;hit=pick;
    panel.hidden=false;
    screen.dataset.building=state.building=row.id;
    el("open").setAttribute("aria-expanded","true");
    el("main").scrollTop=0;
    paint();invalidate();
  }
  function move(sign){
    if(!active()||!selected)return;
    const index=rows.indexOf(selected);
    show(rows[index+sign],true);
  }
  function close(){
    if(!active())return;
    const focus=panel.contains(document.activeElement);
    delete state.building;
    delete screen.dataset.building;
    panel.hidden=true;
    selected=null;hit=null;
    el("open").setAttribute("aria-expanded","false");
    if(focus)scene.canvas.focus({preventScroll:true});
    invalidate();
  }
  function open(group="all",preferred=null){
    if(!enabled())return;
    chooseFilter(group);
    const prior=preferred||book.list.find(v=>structureKey(v)===state.shot);
    if(prior&&rows.includes(prior))return show(prior);
    if(state.version==="street"&&group==="all"){
      for(const [x,y] of [[.67,.47],[.35,.48],[.51,.41],[.82,.45],[.17,.41]]){
        const snap=scene.pickBuilding(innerWidth*x,innerHeight*y);
        if(snap)return show(book.byID(snap.id),false,snap);
      }
    }
    show(book.nearby(survey(),group),true);
  }
  function sync(){
    if(active()&&(!enabled()||state.playing))return close();
    if(active()&&version!==state.version)paint();
  }
  function toggle(){
    if(!enabled())return;
    if(active())close();
    else open();
  }

  // Use the same identity and the same measured station across all filters.
  // Search spans the complete building list, including records without addresses.
  function results(){
    const matches=book.search(query.value);
    const fragment=document.createDocumentFragment();
    for(const row of matches){
      const button=RW.text("button");
      button.dataset.status=status(row);
      button.dataset.solid=row.id;
      const descriptor=retired(row)?removal(row):"EGID "+row.egid;
      button.append(RW.text("span",buildingName(row)),RW.text("small",distanceLabel(row.survey_m)+"　"+descriptor));
      button.setAttribute("aria-current",String(row===selected));
      button.onclick=()=>{chooseFilter("all");show(row,true);el("search").focus({preventScroll:true});};
      fragment.append(button);
    }
    candidates.replaceChildren(fragment);
    candidates.scrollTop=0;
    el("none").hidden=!!matches.length;
    set("search",format(matches.length)+" 栋 · 返回档案");
    el("search").insertAdjacentHTML("afterbegin",RW.icon("back"));
    if(!query.value)candidates.querySelector("[aria-current=true]")?.scrollIntoView({block:"nearest"});
  }
  function setSearch(on){
    if(el("find").hidden===!on)return;
    el("find").hidden=!on;el("main").hidden=on;
    el("search").setAttribute("aria-expanded",String(on));
    if(on){
      query.value="";results();query.focus({preventScroll:true});
    }else{
      el("search").innerHTML=RW.icon("search")+"查找建筑";
      candidates.replaceChildren();
      if(selected)mark(selected);
    }
  }
  el("search").onclick=()=>setSearch(el("find").hidden);
  query.oninput=results;
  panel.addEventListener("keydown",e=>{
    if(e.isComposing)return;
    if(!el("find").hidden){
      if(e.key==="Escape"){
        e.preventDefault();e.stopPropagation();
        setSearch(false);el("search").focus({preventScroll:true});
      }else if(e.key==="Enter"&&e.target===query){
        e.preventDefault();candidates.firstElementChild?.click();
      }else if(["ArrowUp","ArrowDown"].includes(e.key)){
        e.preventDefault();
        const next=e.key==="ArrowDown";
        const target=e.target===query?(next?candidates.firstElementChild:candidates.lastElementChild):
          next?e.target.nextElementSibling:e.target.previousElementSibling;
        (target??query).focus();
      }
      e.stopPropagation();
    }
  },{signal});
  function colour(on){
    state.highlightBuilding=on;
    el("highlight").setAttribute("aria-pressed",String(on));
    invalidate();
  }
  colour(RW.params.get("tint")!=="0");
  el("highlight").onclick=()=>colour(!state.highlightBuilding);
  el("look").onclick=()=>show(selected,true);
  el("roof").hidden=!options.roofs;
  el("roof").onclick=()=>options.roofs?.open(selected?.id);
  el("station").onclick=()=>{const at=selected.survey_m;close();jump(at);};
  el("compare").onclick=()=>{
    const sheet=book.views.get(selected.id)?.[0];
    if(sheet)compare(sheet);
  };
  el("save").onclick=async()=>{
    const row=selected;
    const pick=hit;
    const layer=state.version;
    el("save").disabled=true;
    try{
      const table=doc.structures;
      if(!metadata){
        const raw=await reader.read(table.openings,signal);
        metadata=JSON.parse(new TextDecoder().decode(raw));
        if(metadata.schema!=="roadworld.opening-proposals.v1")throw Error("无法核对窗洞坐标。");
      }
      const images=book.views.get(row.id)??[];
      const samples=metadata.items[row.id]??[];
      if(samples.reduce((n,s)=>n+s.xzwh_m.length,0)!==row.opening_candidates)throw Error("候选数量与模型不一致。");
      if("inferred_recesses" in row && (samples.some(s=>!Array.isArray(s.setback_mask)||
        s.setback_mask.length!==s.xzwh_m.length||s.setback_mask.some(v=>typeof v!=="boolean")) ||
        samples.reduce((n,s)=>n+s.setback_mask.filter(Boolean).length,0)!==row.inferred_recesses))
        throw Error("窗洞内凹记录与模型不一致。");
      const data={schema:"roadworld.building-review.v1",world:world.id,version:world.version,
        source:table.source,geometry_sha256:table.geometry_sha256,views_sha256:table.views_sha256,
        reference:doc.reference,origin:doc.origin,record:row,layer,hit:pick,
        views:images.map(v=>v.id),opening_file_sha256:table.openings.sha256,openings:samples,
        scope:"Window proposals and virtual views are estimates from the same scene. No occupancy or present condition is inferred."};
      RW.save(new Blob([JSON.stringify(data,null,2)+"\n"],{type:"application/json"}),
        world.id+"-building-"+row.egid+".json");
    }catch(e){
      if(!signal.aborted){metadata=null;message(e.message);}
    }finally{el("save").disabled=false;}
  };
  el("prev").onclick=()=>move(-1);el("next").onclick=()=>move(1);
  el("open").onclick=toggle;el("close").onclick=close;
  const canvas=scene.canvas;
  function point(e){
    if(!enabled()||state.playing||!help()||state.version!=="street")return;
    const info=scene.pickBuilding(e.clientX,e.clientY);
    if(info)show(book.byID(info.id),false,info);
    else message("此处没有可识别的建筑表面。");
  }
  canvas.addEventListener("pointerdown",e=>{
    pointer=e.button===0&&e.isPrimary?[e.clientX,e.clientY,e.pointerId]:null;
  },{signal});
  canvas.addEventListener("pointermove",e=>{
    if(pointer&&Math.hypot(e.clientX-pointer[0],e.clientY-pointer[1])>4)pointer=null;
  },{signal});
  canvas.addEventListener("pointerup",e=>{
    if(active()&&pointer&&pointer[2]===e.pointerId&&Math.hypot(e.clientX-pointer[0],e.clientY-pointer[1])<=4)point(e);
    pointer=null;
  },{signal});
  canvas.addEventListener("dblclick",e=>{if(!active())point(e);},{signal});
  function deep(){
    const choice=book.byID(RW.params.get("building"));
    if(!choice||!enabled())return false;
    const filter=RW.params.get("collection");
    const filterOK=Object.hasOwn(tabs,filter)&&book.search("",filter).includes(choice);
    open(filterOK?filter:"all",choice);
    if(RW.params.get("roof")==="1")options.roofs?.open(choice.id);
    return true;
  }
  function key(e,k){
    if(!enabled())return false;
    if(k==="i")toggle();
    else if(!active())return false;
    else if(k==="escape")close();
    else if(k==="arrowleft"||k==="arrowright")move(k==="arrowleft"?-1:1);
    else if(k==="l"){close();return false;}
    else return false;
    return true;
  }
  chooseFilter("all");
  return {sync,key,open,deep,close,book,active,get group(){return group;}};
}
