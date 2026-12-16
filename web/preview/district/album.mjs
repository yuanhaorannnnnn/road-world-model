
// Motion is in fractions of the displayed image. Both layers use one affine
// transform. The vertical comparison boundary stays fixed in screen space.
export function constrainZoom(zoom, x=0, y=0) {
  const z=Math.max(1, Math.min(4,zoom));
  const limit=(z-1)/2;
  const bound=v=>Math.min(limit,Math.max(-limit,v));
  return {z,x:bound(x),y:bound(y)};
}
export function zoomAround(state,level,x,y){
  const z=Math.max(1,Math.min(4,level));
  return constrainZoom(z,x-(x-state.x)*z/state.z,y-(y-state.y)*z/state.z);
}
export function visibleShots(plates){
  const old=new Set(Object.values(plates).map(p=>p.compare).filter(Boolean));
  return Object.keys(plates).filter(id=>!old.has(id)).sort((a,b)=>plates[a].station-plates[b].station);
}

export function album(doc,reader,visit,pause){
  const {byId:$,text}=RW;
  const dlg=$("album"),plates=doc.plates, buttons=new Map();
  const ids=visibleShots(plates);
  const reveal=$("reveal-view"),current=$("picture"),before=$("prior");
  const viewport=$("shot-image"),status=$("shot-status"),strip=$("filmstrip");
  const zoom=$("shot-zoom"),toggle=$("shot-overview");
  let key=ids.includes("cover")?"cover":ids[0],initialized=false,offline=false;
  let transfer,view=constrainZoom(1),drag=null;
  const showing=()=>dlg.dataset.catalog==="true";
  const resources=new Set();
  const distance=shot=>(shot.station/1000).toFixed(2)+" km";
  function release(){
    transfer?.abort();
    current.removeAttribute("src");before.removeAttribute("src");
    for(const url of resources)URL.revokeObjectURL(url);
    resources.clear();
  }
  function split(){
    // The range's movable thumb is 22px wide, its centre traverses w - 22px.
    const k=Number(reveal.value);
    dlg.style.setProperty("--split","calc("+k+"% + "+(11-.22*k)+"px)");
  }
  reveal.oninput=split;
  function place(v){
    view=v;
    viewport.style.setProperty("--zoom",String(view.z));
    viewport.style.setProperty("--sx",view.x*100+"%");
    viewport.style.setProperty("--sy",view.y*100+"%");
    viewport.dataset.zoom=String(view.z>1);
    zoom.textContent=Number(view.z.toFixed(1))+"×";
    zoom.setAttribute("aria-label","取景倍率 "+zoom.textContent+"，点击更改");
  }
  function magnify(e,factor){
    if(zoom.disabled)return;
    const r=viewport.getBoundingClientRect();
    place(zoomAround(view,factor,(e.clientX-r.left)/r.width-.5,(e.clientY-r.top)/r.height-.5));
  }
  viewport.addEventListener("wheel",e=>{
    if(e.ctrlKey||e.metaKey||!status.hidden||!e.deltaY)return;
    e.preventDefault();
    magnify(e,view.z*(e.deltaY>0 ? .8 : 1.25));
  },{passive:false});
  viewport.ondblclick=e=>{if(e.target!==reveal||view.z>1)magnify(e,view.z>1?1:2);};
  viewport.addEventListener("pointerdown",e=>{
    if(e.button!==0||view.z<=1||!status.hidden||!e.isPrimary)return;
    const r=viewport.getBoundingClientRect();
    const handle=11+reveal.valueAsNumber*(r.width-22)*.01;
    if(!reveal.hidden&&Math.abs(e.clientX-r.left-handle)<19)return;
    e.preventDefault();
    viewport.setPointerCapture(e.pointerId);
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,start:view};
  },true);
  viewport.onpointermove=e=>{
    if(drag?.id!==e.pointerId)return;
    const {x,y,start}=drag,rect=viewport.getBoundingClientRect();
    place(constrainZoom(start.z,start.x+(e.clientX-x)/rect.width,
      start.y+(e.clientY-y)/rect.height));
  };
  viewport.onlostpointercapture=()=>{drag=null;};
  zoom.onclick=()=>place(constrainZoom(view.z<2?2:view.z<4?4:1));

  // Fetch and decode the pair as a unit. Never leave a previous photograph
  // under a new title, including a failed request, quick navigation or retry.
  async function display(shot,older){
    release();
    place(constrainZoom(1));
    const controller=new AbortController();
    transfer=controller;
    const {signal}=controller;
    $("before").hidden=$("plate-keys").hidden=reveal.hidden=true;
    status.hidden=false;
    $("picture-error").textContent="正在核对取景…";
    $("shot-retry").hidden=true;
    zoom.disabled=$("visit").disabled=true;
    dlg.setAttribute("aria-busy","true");
    async function decode(row){
      const bytes=await reader.read(row,signal);
      signal.throwIfAborted();
      const url=URL.createObjectURL(new Blob([bytes],{type:"image/jpeg"}));
      resources.add(url);
      const img=new Image();
      img.src=url;
      await img.decode();
      if(img.naturalWidth!==row.size[0]||img.naturalHeight!==row.size[1])throw Error("图像尺寸与取景记录不符。");
      return url;
    }
    try{
      const [image,reference]=await Promise.all([decode(shot),older&&decode(older)]);
      if(signal.aborted)return;
      current.src=image;current.alt=shot.name;
      if(older){
        before.src=reference;before.alt=older.name;
        $("old-title").textContent=older.name;
        $("new-title").textContent=older.medium==="aerial"?"重建街景":shot.name;
        reveal.value="43";split();
      }
      await Promise.all([current.decode(),older&&before.decode()]);
      if(signal.aborted)return;
      status.hidden=true;
      $("before").hidden=$("plate-keys").hidden=reveal.hidden=!older;
      zoom.disabled=showing();
      $("visit").disabled=false;
      dlg.setAttribute("aria-busy","false");
    }catch(err){
      if(signal.aborted)return;
      release();
      $("picture-error").textContent=err.message||"无法读取这张取景。";
      $("shot-retry").hidden=false;
      dlg.setAttribute("aria-busy","false");
    }
  }
  function select(id,load=true){
    key=id;
    const shot=plates[id],older=plates[shot.compare];
    $("shot-title").textContent=shot.name;
    $("shot-tag").textContent=(shot.medium==="aerial"?"航测表面":"Blender · Cycles")+"　"+shot.size.join(" × ");
    $("shot-counter").textContent=(ids.indexOf(id)+1)+" / "+ids.length;
    $("shot-position").textContent=distance(shot);
    $("shot-note").textContent=shot.caption||"离线渲染，进入三维视窗后可从同一机位继续探索。";
    $("visit").hidden=offline||!shot.pose;
    for(const [name,button]of buttons)button.setAttribute("aria-pressed",String(name===id));
    buttons.get(id).scrollIntoView({block:"nearest",inline:"nearest"});
    if(load)display(shot,older);
  }
  function overview(on){
    dlg.dataset.catalog=String(on);
    toggle.setAttribute("aria-pressed",String(on));
    toggle.textContent=on?"返回单张":"全部取景";
    zoom.disabled=on||!status.hidden;
    if(on)release();
    strip.scrollTo({top:0,left:0});
    select(key,!on);
  }
  function setup(){
    for(const name of ids){
      const shot=plates[name];
      const btn=text("button"),img=new Image();
      btn.onclick=()=>{
        if(showing()){key=name;overview(false);}
        else select(name);
      };
      img.alt="";img.loading="lazy";img.decoding="async";
      img.src=reader.location(shot.thumbnail||shot);
      btn.append(img,text("span",shot.name),text("small",distance(shot),"shot-distance"));
      btn.title=shot.name;
      strip.append(btn);
      buttons.set(name,btn);
    }
    initialized=true;
  }
  function open(only=false,id=null){
    pause();offline=only;
    if(!initialized)setup();
    if(id&&buttons.has(id))key=id;
    dlg.showModal();
    overview(false);
  }
  const advance=n=>select(ids[(ids.indexOf(key)+n+ids.length)%ids.length],!showing());
  $("shot-prev").onclick=()=>advance(-1);
  $("shot-next").onclick=()=>advance(1);
  $("shot-retry").onclick=()=>select(key);
  toggle.onclick=()=>overview(!showing());
  $("visit").onclick=()=>{dlg.close();visit(key);};
  dlg.addEventListener("close",()=>{if(!dlg.open)release();});
  dlg.addEventListener("cancel",e=>{if(showing()){e.preventDefault();overview(false);}});
  dlg.addEventListener("keydown",e=>{
    if(e.target===reveal || !["ArrowLeft","ArrowRight"].includes(e.key))return;
    advance(e.key==="ArrowLeft"?-1:1);
    e.preventDefault();
  });
  return {open};
}
