import {localFrame,measure} from "./track-model.mjs";

function paint(node) {
  const w=node.clientWidth,h=node.clientHeight;
  const d=Math.min(2.5,devicePixelRatio||1);
  node.width=Math.round(w*d);node.height=Math.round(h*d);
  const g=node.getContext("2d");
  g.setTransform(d,0,0,d,0,0);
  return {w,h,g};
}

const mint="#79ffcf",gold="#ffd078",ice="#e3edff",ink="#07131f",red="#fd918e";
function line(g,a,b,color,weight=1,dash=[]){
  g.beginPath();g.moveTo(...a);g.lineTo(...b);
  g.strokeStyle=color;g.lineWidth=weight;g.setLineDash(dash);g.stroke();g.setLineDash([]);
}
function dot(g,x,y,c,r=4){
  g.fillStyle=c;g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fill();g.strokeStyle=ink;g.lineWidth=1.4;g.stroke();
}

export function sectionMap(node,p,book,{scale,control,reference,photo,bitmaps,metadata}){
  const {w,h,g}=paint(node);
  if(!w||!h)return null;
  const f=localFrame(p,w,h,scale),s=f.s;
  g.fillStyle="#152332";g.fillRect(0,0,w,h);
  g.save();
  g.translate(w/2,h/2);
  g.transform(s*p.nx,s*p.ny,s*p.ny,-s*p.nx,0,0);
  g.translate(-p.x,-p.y);
  if(photo){
    g.save();g.scale(1,-1);
    const edge=metadata.step_m;
    for(const {image,tile}of bitmaps){
      const [x,y]=tile.cell;
      g.drawImage(image,edge*x,-edge*(y+1),edge,edge);
    }
    g.restore();
  }
  g.save();g.resetTransform();
  g.fillStyle=photo?"#08162470":"#08162433";
  g.fillRect(0,0,node.width,node.height);g.restore();
  if(!photo||!bitmaps.length){
    for(const i of [0,1]){
      const e=i?p.y:p.x;
      for(let t=Math.floor(e-scale);t<e+scale;t++){
        const m=scale+1;
        line(g,i?[p.x-m,t]:[t,p.y-m],i?[p.x+m,t]:[t,p.y+m],"#bed9f21a",1/s);
      }
    }
  }
  const side=scale*.8;
  const inFrame=(x,y)=>Math.abs(x-p.x)<side+1.1&&Math.abs(y-p.y)<side+1.1;
  g.lineJoin="round";
  const trace=(color,width,dash=[])=>{
    g.strokeStyle=color;g.lineWidth=width/s;g.setLineDash(dash.map(r=>r/s));g.stroke();g.setLineDash([]);
  };
  // Never connect pieces across a cut, a portal, or two different tracks.
  const current=book.parts.filter(chain=>chain.some(v=>inFrame(v.x,v.y)));
  for(const strong of [false,true]){
    g.beginPath();
    for(const chain of current){
      if((chain[0].asset===p.asset)!==strong)continue;
      for(const k of [-1,1]){
        chain.forEach((v,i)=>{
          const d=k*v.width*.5;
          if(i===0)g.moveTo(v.x+v.nx*d,v.y+v.ny*d);
          else g.lineTo(v.x+v.nx*d,v.y+v.ny*d);
        });
      }
    }
    trace("#07131f9c",strong?6.2:3.7);
    trace(strong?mint:"#9ff4db87",strong?3.65:1.72);
  }
  if(reference&&p.comparable){
    g.beginPath();
    for(const {xy,box:[x0,y0,x1,y1]} of book.lines){
      if(x0>p.x+side||x1<p.x-side||y0>p.y+side||y1<p.y-side)continue;
      g.moveTo(...xy[0]);for(let i=1;i<xy.length;i++)g.lineTo(...xy[i]);
    }
    trace(ink,3.6,[7,5]);trace(gold,2.1,[7,5]);
    g.beginPath();
    for(const {xy,box:[x0,y0,x1,y1]} of book.axes){
      if(x0>p.x+side||x1<p.x-side||y0>p.y+side||y1<p.y-side)continue;
      g.moveTo(...xy[0]);for(let i=1;i<xy.length;i++)g.lineTo(...xy[i]);
    }
    trace("#ffdfa8bf",1.2,[2,5]);
  }
  g.restore();
  const x=w/2,y=h/2;
  line(g,[0,y],[w,y],"#fcffff90",1,[2,6]);
  line(g,[x-s,y],[x+s,y],ice,2);
  for(const k of [-1,1]){
    line(g,[x+k*s,y-6],[x+k*s,y+6],ice,1.5);
    dot(g,x+k*s*p.width/2,y,mint,5.1);
    if(control&&measure(p))dot(g,x+k*s*measure(p).other/2,y,red,5);
  }
  dot(g,x,y,ice,3.1);
  if(reference&&p.comparable){
    for(const m of [-p.left,p.right])if(Number.isFinite(m))dot(g,x+s*m,y,gold,3.6);
  }
  g.font="600 12px system-ui,sans-serif";
  g.fillStyle=ice;g.shadowColor="#001527";g.shadowBlur=3;
  const size=scale>16?2:1;
  g.fillText(size+" m",20,h-36);
  line(g,[20,h-28],[20+size*s,h-28],ice,2.5);
  for(const end of [20,20+size*s])line(g,[end,h-33],[end,h-25],ice,1.5);
  const cx=w-38,cy=h-49;
  g.save();g.translate(cx,cy);g.rotate(Math.atan2(p.ny,p.nx));
  g.beginPath();g.moveTo(0,-14);g.lineTo(6,9);g.lineTo(0,4);g.lineTo(-6,9);g.closePath();g.fill();
  g.restore();
  g.textAlign="center";g.fillText("N",cx,cy+28);
  return f.toXY;
}

export function sectionRule(node,p,control){
  const {w,h,g}=paint(node);
  const c=w/2+12,s=(w-112)/2;
  const b=measure(p);
  g.fillStyle="#0f1d2c";g.fillRect(0,0,w,h);
  g.font="12px system-ui,sans-serif";g.textBaseline="middle";
  for(let i=-10;i<=10;i++){
    const x=c+s*i/10;
    line(g,[x,13],[x,h-26],i===0?"#c5d3e580":i%5===0?"#aac1da36":"#9ec5ff0e",1,i===0?[3,3]:[]);
    if(i%5===0){
      g.fillStyle="#9db0c7";g.textAlign="center";
      g.fillText(i===0?"0":(i/10).toFixed(1)+" m",x,h-13);
    }
  }
  function band(y,label,col,a,b){
    g.textAlign="left";g.fillStyle=col;g.fillText(label,15,y);
    if(Number.isFinite(a)&&Number.isFinite(b))line(g,[c+a*s,y],[c+b*s,y],col,2.4);
    for(const m of [a,b])if(Number.isFinite(m)){
      line(g,[c+m*s,y-6],[c+m*s,y+6],col,3);
    }
    if(Number.isFinite(a+b))dot(g,c+(a+b)*s/2,y,col,4);
  }
  band(22,"模型",mint,-p.width/2,p.width/2);
  if(b&&Math.abs(b.offset)>.001){
    line(g,[c,23],[c-b.offset*s,54],"#cedce799",1,[2,3]);
  }
  band(54,"资料",gold,b?-p.left:NaN,b?p.right:NaN);
  if(!b){
    g.fillStyle="#a5bbce";g.textAlign="center";g.fillText("没有唯一匹配",c,54);
  }
  if(control&&b)band(84,"错轨",red,-b.other/2,b.other/2);
}
