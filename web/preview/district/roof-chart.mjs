// North stays up. A single transformation drives both images, footprints,
// sample markers and the inverse hit-test, including a cropped viewport.
const finite = Number.isFinite;

function paint(canvas) {
  const ratio = Math.min(2.5, window.devicePixelRatio || 1);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const px = Math.round(w * ratio), py = Math.round(h * ratio);
  if (canvas.width !== px || canvas.height !== py) {
    canvas.width = px;
    canvas.height = py;
  }
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, w, h);
  g.lineCap = "round";
  g.lineJoin = "round";
  return { g, w, h };
}

function rule(g, x, y, u, v, ink, pen=1) {
  g.strokeStyle=ink; g.lineWidth=pen;
  g.beginPath(); g.moveTo(x,y);g.lineTo(u,v);g.stroke();
}
function dot(g,x,y,r,fill,ink,pen=1.5) {
  g.beginPath();g.arc(x,y,r,0,Math.PI*2);
  g.fillStyle=fill;g.fill();
  if (ink){g.strokeStyle=ink;g.lineWidth=pen;g.stroke();}
}

export function projection(canvas, entry, image, state, which) {
  const {g,w,h} = paint(canvas);
  const [west,south,extent]=entry.plate.region;
  const {profile,index}=state;
  const {line}=profile;
  const aspect=Math.max(w,h);
  const side=Math.min(aspect, Math.min(w,h)*1.16);
  const x0=(w-side)/2, scale=side/extent;
  // Keep both ends clear of the switch, including long north-south sections.
  const upper=(h+side)/2-(Math.max(line.a[1],line.b[1])-south)*scale;
  const y0=(h-side)/2 + Math.max(0,(w<470 ? 74 : 86)-upper);
  const map=([x,y])=>[x0+(x-west)*scale, y0+side-(y-south)*scale];
  const width=image.width / 2;
  g.fillStyle="#14202d";g.fillRect(0,0,w,h);
  g.drawImage(image,which==="lower"?width:0,0,width,image.height,x0,y0,side,side);
  const ink="#75f5dc",night="#0d3441";
  for(const poly of entry.building.footprint_m){
    g.beginPath();
    for(const ring of poly){
      ring.forEach((p,i)=>i?g.lineTo(...map(p)):g.moveTo(...map(p)));
      g.closePath();
    }
    g.strokeStyle="#0b2037aa";g.lineWidth=2.6;g.stroke();
    g.strokeStyle="#f6ffffdd";g.lineWidth=1.26;g.stroke();
  }
  const [ax,ay]=map(line.a),[bx,by]=map(line.b);
  rule(g,ax,ay,bx,by,"#113536ad",5);
  rule(g,ax,ay,bx,by,ink,2.25);
  const span=Math.hypot(ax-bx,ay-by);
  const u=(bx-ax)/span,v=(by-ay)/span;
  g.font="650 11px Arial";g.textAlign="center";g.textBaseline="middle";
  for(const [x,y,text,sign] of [[ax,ay,"A",-1],[bx,by,"B",1]]){
    const a=x+16*u*sign,b=y+16*v*sign;
    dot(g,x,y,2.75,ink,night,1);
    dot(g,a,b,9.7,night,ink,1);
    g.fillStyle="#fff";g.fillText(text,a,b+.4);
  }
  const p=profile.points[index];
  const [x,y]=map([p.x,p.y]);
  dot(g,x,y,11,"#1effc43d","#102c40a8",2);
  dot(g,x,y,6,"#fff","#143c48",2);
  dot(g,x,y,2.5,"#00836b");
  const cx=w-30,cy=26;
  dot(g,cx,cy+6,16,"#102133aa");
  g.fillStyle="white";g.fillText("N",cx,cy);
  g.beginPath();g.moveTo(cx,cy+6);g.lineTo(cx-4,cy+15);g.lineTo(cx,cy+13);g.lineTo(cx+4,cy+15);g.closePath();g.fill();
  const step=[100,50,20,10,5,2,1].find(v=>v*scale<=Math.min(w*.226,91))??1;
  return {step,bar:scale*step,toWorld:(a,b)=>[west+(a-x0)/scale,south+(side-b+y0)/scale]};
}

function tickStep(range) {
  const pow=10**Math.floor(Math.log10(range));
  return pow * [1,2,2.5,5,10].find(v=>v*pow>=range);
}

export function sectionChart(canvas,profile,at,hidden,view,base) {
  const {points,length}=profile;
  const {g,w,h}=paint(canvas);
  const sx=64,ex=w-14,sy=14,ey=h-29;
  const green="#007e76",blue="#1854df",slate="#627485",plum="#844ea2";
  let min=Infinity,max=-Infinity;
  for(const p of points){
    for(const key of ["laser","solid","model"]) {
      if(hidden.has(key)||!finite(p[key]))continue;
      min=Math.min(min,p[key]);max=Math.max(max,p[key]);
    }
    if(!hidden.has("aerial")){
      for(const z of p.layers){min=Math.min(min,z);max=Math.max(max,z);}
    }
  }
  const select=offset=>Math.max(0,Math.min(points.length-1,Math.round((offset-sx)*(points.length-1)/(ex-sx))));
  if(!finite(min)) {
    g.fillStyle="#53677a";g.textAlign="center";g.font='13px "Google Sans",Arial,sans-serif';
    g.fillText("当前选中的来源在这条剖面上没有数据",w/2,h/2);
    return select;
  }
  const range=Math.max(1.25,max-min);
  const pad=Math.max(0.12,.5*(range-max+min)+range*.08);
  const start=min-pad,end=max+pad;
  const px=s=>sx+(ex-sx)*s/length;
  const py=z=>ey-(ey-sy)*(z-start)/(end-start);
  const tick=tickStep((end-start)/Math.max(3,Math.floor((ey-sy)/32)));
  g.font='11px "Google Sans",Arial,sans-serif';
  g.fillStyle="#5e7186";
  g.textAlign="right";g.textBaseline="middle";
  const dm=tick>=1?1:2;
  for(let z=Math.ceil((start+base)/tick)*tick;z<=end+base+1e-8;z+=tick){
    const y=py(z-base);
    rule(g,sx,y,ex,y,"#dce4ed");
    g.fillText(z.toFixed(dm)+" m",sx-9,y);
  }
  const dx=tickStep(length/Math.max(2,Math.floor((ex-sx)/85)));
  g.textBaseline="alphabetic";g.textAlign="center";
  const endText=length.toFixed(2)+" m   B";
  const endWidth=g.measureText(endText).width;
  for(let m=dx;m<length;m+=dx){
    const text=Number(m.toFixed(2))+" m";
    if(px(m)+g.measureText(text).width/2+12>ex-endWidth)break;
    rule(g,px(m),sy,px(m),ey,"#eef2f6");
    g.fillText(text,px(m),ey+19);
  }
  g.textAlign="left";g.fillText("A",sx-4,ey+19);
  g.textAlign="right";g.fillText(endText,ex+4,ey+19);
  rule(g,sx,sy,sx,ey,"#d5dfeb");rule(g,sx,ey,ex,ey,"#d5dfeb");
  const line=(field,color,width,dash=[])=>{
    if(hidden.has(field))return;
    let on=false;
    g.beginPath();
    for(const p of points){
      const z=p[field];
      if(!finite(z)){on=false;continue;}
      if(on)g.lineTo(px(p.s),py(z));else g.moveTo(px(p.s),py(z));
      on=true;
    }
    g.strokeStyle=color;g.setLineDash(dash);g.lineWidth=width;g.stroke();g.setLineDash([]);
  };
  // Dashes and points remain distinguishable when several records agree.
  line("model",blue,2.7);
  line("solid",slate,1.4,[5,5]);
  for(const p of points) {
    const x=px(p.s);
    if(!hidden.has("laser") && finite(p.laser))dot(g,x,py(p.laser),1.53,plum+"b9");
    if(!hidden.has("aerial")){
      for(let j=p.layers.length-1;j>=0;j--){
        const chosen=j===(view==="lower"?p.layers.length-1:0);
        dot(g,x,py(p.layers[j]),chosen?1.72:1.32,chosen?green:green+"57");
      }
    }
  }
  const active=points[at],x=px(active.s);
  rule(g,x,sy,x,ey,"#14263961",1.25);
  if (!hidden.has("aerial") && !hidden.has("model") && finite(active.difference))
    rule(g,x,py(active.aerial),x,py(active.model),"#253e62",1.6);
  for(const [key,color,r] of [["solid",slate,4.8],["laser",plum,4],["model",blue,3.5]]){
    if(finite(active[key])&&!hidden.has(key))dot(g,x,py(active[key]),r,"#fff",color,1.8);
  }
  if(!hidden.has("aerial")){
    const selected=view==="lower"?active.layers.length-1:0;
    active.layers.forEach((z,i)=>dot(g,x,py(z),i===selected?3.8:2.2,i===selected?green:"#fff",i===selected?"#fff":green,1.45));
  }
  return select;
}
