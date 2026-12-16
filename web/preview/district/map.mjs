import { distanceLabel,clamp } from "./tracks.mjs";
const {byId:$,text}=RW;
function dot(g,x,y,r,fill,line) {
  g.beginPath();g.arc(x,y,r,0,2*Math.PI);
  g.fillStyle=fill;g.fill();
  g.strokeStyle=line;g.lineWidth=1.4;g.stroke();
}

export function atlas(doc,road,route,reader,jump,pause) {
  const dlg=$("map"),preview=$("local-map"),chart=$("atlas");
  const points=[];
  for(let m=0;m<route.distance;m+=2)points.push(road.at(m));
  points.push(road.at(route.distance));
  const dots=doc.chapters.map(row=>road.at(row.focus_m));
  const table=doc.textures.atlas;
  const bounds=table?.bounds ?? [[Math.min(...points.map(x=>x.x))-90,Math.min(...points.map(x=>x.y))-90],
    [Math.max(...points.map(x=>x.x))+90,Math.max(...points.map(x=>x.y))+90]];
  const [[west,south],[east,north]]=bounds;
  const image=new Image();
  let loaded=false, projected=[],last=null,cacheKey;
  if(table) {
    image.onload=()=>{loaded=true;refresh();};
    image.onerror=()=>{$("chart-credit").textContent="未加载底图 · 仅显示路线";};
    image.src=reader.location(table);
    $("chart-credit").textContent=table.credit;
  } else $("chart-credit").textContent="仅显示路线";
  function draw(canvas,survey,global) {
    const width=canvas.clientWidth,height=canvas.clientHeight;
    if (!height || !width)return;
    const ratio=Math.min(2.5,devicePixelRatio||1);
    const current=road.at(survey);
    const g=canvas.getContext("2d");
    if (canvas.width!==Math.round(width*ratio) || canvas.height!==Math.round(height*ratio)){
      canvas.width=Math.round(width*ratio);
      canvas.height=Math.round(height*ratio);
    }
    g.setTransform(ratio,0,0,ratio,0,0);
    const scale=global?Math.min(width/(east-west),height/(north-south)):Math.min(width/520,height/360);
    const cx=global?(west+east)/2:current.x,cy=global?(north+south)/2:current.y;
    const screen=({x,y})=>[width*.5+scale*(x-cx),height*.5-scale*(y-cy)];
    g.fillStyle="#192a3a";g.fillRect(0,0,width,height);
    const [x,y]=screen({x:west,y:north});
    const w=(east-west)*scale,h=(north-south)*scale;
    if(loaded){
      g.imageSmoothingQuality="high";
      g.drawImage(image,x,y,w,h);
    }
    if(global) {
      projected=points.map(p=>screen(p));
      // Larger white land margins are avoided on landscape phones while
      // still fitting the full calibrated north-up route at its true aspect.
      g.fillStyle="#dce8fa0a";
      g.fillRect(x,y,w,h);
    }
    g.lineCap="round";g.lineJoin="round";
    const path=new Path2D(), travelled=new Path2D();
    const range=global?points:points.slice(Math.max(0,Math.floor((survey-590)/2)),Math.ceil((survey+590)/2));
    for (const p of range){
      const [u,v]=screen(p);
      path.lineTo(u,v);
      if(p.survey<=survey)travelled.lineTo(u,v);
    }
    for(const [line,size,color] of [[path,7,"#081c30b3"],[path,3,"#d1dfed"],[travelled,3.3,"#83f4cd"]]){
      g.strokeStyle=color;g.lineWidth=size;g.stroke(line);
    }
    if(global) {
      dots.forEach((p,i)=>{
        const [x,y]=screen(p),active=i===route.chapter(survey);
        dot(g,x,y,active?5:3.3,active?"#98fadd":"white","#142b42");
      });
      for(const [p,key,right] of [[points[0],"起点",false],[points.at(-1),"终点",true]]){
        const [u,v]=screen(p);
        g.textAlign=right?"left":"right";
        g.fillStyle="#f4f8ff";g.font="12px sans-serif";
        g.fillText(key,u+(right?9:-9),v+3);
      }
    }
    g.save();
    g.translate(...screen(current));g.rotate(-current.yaw);
    dot(g,0,0,16,"#8affd72b","#8affd773");
    g.fillStyle="#a9ffe2";g.strokeStyle="#0b2439";g.lineWidth=1.8;
    g.beginPath();g.moveTo(12,0);g.lineTo(-7,7);g.lineTo(-4,0);g.lineTo(-7,-7);g.closePath();g.fill();g.stroke();
    g.restore();
  }
  function seek(m){jump(m);dlg.close();}
  $("chart").addEventListener("click",e=>{
    const box=chart.getBoundingClientRect();
    const x=e.clientX-box.left, y=e.clientY-box.top;
    let dist=Infinity, index=0;
    projected.forEach(([u,v],i)=>{
      const d=(u-x)**2+(v-y)**2;
      if(d<dist){dist=d;index=i;}
    });
    if(projected.length)seek(points[index].survey);
  });
  const rows=doc.chapters.map((c,i)=>{
    const button=text("button");
    button.append(text("span",String(i+1).padStart(2,"0")),text("b",c.name),text("small",c.caption),
      text("span",distanceLabel(c.from_m)));
    button.onclick=()=>seek(c.focus_m);
    $("sections").append(button);
    return button;
  });
  function refresh(){
    cacheKey=null;
    if(last!=null)update(last);
  }
  function update(m){
    last=clamp(m,0,route.distance);
    const key=Math.floor(last*1.2);
    if(cacheKey===key)return;
    cacheKey=key;
    if(!dlg.open)draw(preview,last,false);
    if(dlg.open) {
      draw(chart,last,true);
      rows.forEach((b,i)=>b.setAttribute("aria-pressed",String(i===route.chapter(last))));
    }
  }
  const observer=new ResizeObserver(refresh);
  observer.observe(chart);observer.observe(preview);
  function open() {
    pause();
    if(!dlg.open)dlg.showModal();
    refresh();
    rows[route.chapter(last)]?.scrollIntoView({block:"nearest"});
  }
  $("locator").onclick=$("location").onclick=open;
  $("map-title").textContent="全线 · "+distanceLabel(route.distance);
  return {open,update,close:()=>observer.disconnect()};
}
