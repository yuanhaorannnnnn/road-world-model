import {point} from "./section.mjs";

function segment(g,points,width,ink,pattern=[]){
  g.beginPath();
  for(const p of points)g.lineTo(...p);
  g.strokeStyle=ink;
  g.lineWidth=width;
  g.setLineDash(pattern);
  g.stroke();
  g.setLineDash([]);
}
function circle(g,p,r,colour,stroke,w=1.5){
  g.beginPath();g.arc(...p,r,0,2*Math.PI);
  g.fillStyle=colour;g.fill();
  g.lineWidth=w;g.strokeStyle=stroke;g.stroke();
}
export function paintChip(canvas,image,window,grid,obs,key,stripe,raw,focus){
  const g=canvas.getContext("2d",{alpha:false});
  const unit=canvas.width/384;
  g.setTransform(unit,0,0,unit,0,0);
  const [u,v,size]=window;
  g.imageSmoothingEnabled=true;
  g.drawImage(image,u,v,size,size,0,0,384,384);
  const screen=([x,y])=>[(x-u)*384/size,(y-v)*384/size];
  const centre=grid[Math.floor(grid.length/2)];
  const at=d=>screen(point(centre,d));
  const along=(index,x)=>screen(point(grid[index],x));
  const targets=[];
  const close=size<200;
  if(!raw){
    g.save();
    g.lineJoin="round";
    g.lineCap="round";
    const [begin,end]=[at(-15.2),at(15.2)];
    segment(g,[begin,end],close?95:24,"#071c3854");
    segment(g,[begin,end],1.05,"#f3fcff96",[3,4]);
    // Unassociated alternatives are retained as dim, hollow circles.
    for(const candidate of obs.candidates){
      circle(g,at(candidate.location_m),3,"#121c2966","#ffe9b7bc",1.2);
    }
    const pairs=obs.associations[key].pairs;
    const first=pairs.find(p=>p.stripe===stripe);
    for(const a of [...pairs.filter(p=>p!==first),...(first?[first]:[])]){
      const active=a===first;
      const prediction=obs.predictions.find(m=>m.stripe===a.stripe);
      const where=at(a.expected_m);
      const trace=grid.slice(4,-4).map(f=>screen(point(f,a.expected_m)));
      targets.push({where,stripe:a.stripe});
      segment(g,trace,active?5.5:3.8,"#07264aeb");
      segment(g,trace,active?3.4:2.1,active?"#62d4ff":"#aaeaff",prediction.stroke?[]:[5,4]);
      if(a.status==="matched"){
        const seen=at(a.observed_m);
        const peak=obs.candidates[a.peak];
        if(active && close){
          for(let j=0;j<peak.samples;j++){
            const i=Math.round(peak.along_m[j]*10)+16;
            circle(g,along(i,peak.observed_m[j]),1.5,"#ffd468","#512c00",.75);
          }
        }
        if(Math.abs(a.error_m)>.17)segment(g,[where,seen],1.7,"#ffd268");
        circle(g,seen,active?4:3.25,"#ffca39","#663009",1.5);
      }
      if(active){
        circle(g,where,close?10:8,"#0d589322","#f9fdff",1.75);
        const [x,y]=where;
        const x1=x>310?x-29:x+29,y1=y<82?y+37:y-37;
        segment(g,[[x,y],[x1,y1]],1.15,"#f9fdff");
        g.font="600 12px Arial,sans-serif";
        const label="#"+a.stripe;
        const w=g.measureText(label).width+14;
        g.fillStyle="#0c2138";
        g.beginPath();g.roundRect(x1-w/2,y1-10,w,20,5);g.fill();
        g.textAlign="center";g.textBaseline="middle";g.fillStyle="white";g.fillText(label,x1,y1+.5);
      }
    }
    g.restore();
  }
  if(focus){
    const [x,y]=focus;
    for(const w of [3.2,1.4]){
      const line=w>2?"#071a2ae6":"#fff";
      segment(g,[[x-10,y],[x+10,y]],w,line);
      segment(g,[[x,y-10],[x,y+10]],w,line);
    }
  }
  g.save();
  g.font="bold 12px Arial,sans-serif";
  g.textAlign="center";g.textBaseline="middle";
  g.shadowOffsetY=1;g.shadowBlur=4;g.shadowColor="#061425";
  g.fillStyle="white";
  g.fillText("N",357,18);
  g.beginPath();g.moveTo(357,26);g.lineTo(363,46);g.lineTo(357,41);g.lineTo(351,46);g.closePath();g.fill();
  const m=close?2:5,len=m*3840/size;
  const x=358-len,y=361;
  segment(g,[[x,y-5],[x,y],[x+len,y],[x+len,y-5]],2.25,"white");
  g.fillText(m+" m",x+len*.5,y-12);
  g.restore();
  return targets;
}

export function paintSeries(canvas,items,cursor,crossing){
  const g=canvas.getContext("2d");
  const w=canvas.width,h=canvas.height;
  g.clearRect(0,0,w,h);
  const size=(w-28)/items.values.length;
  const anchor=i=>14+size*(i+.5);
  const height=n=>Math.max(5,Math.abs(n)/Math.max(.01,items.peak)*(h-26));
  g.fillStyle="#e4eaf2";
  g.fillRect(0,h-9,w,2);
  g.fillStyle="#becde1";g.fillRect(0,h-9-(h-26)*.5,w,1);
  for(const [i,x] of items.values.entries()){
    if(x==null){
      circle(g,[anchor(i),h-8],4.3,"#8f9aaa","white",1.2);
      continue;
    }
    const bar=height(x);
    g.fillStyle=cursor===i?"#003fba":i===items.worst?"#b36a2e":"#5487d4";
    g.fillRect(anchor(i)-size*.31,h-9-bar,size*.62,bar);
  }
  const p=cursor<items.values.length?anchor(cursor):14+(w-28)*crossing;
  segment(g,[[p,4],[p,h]],2.6,"#0b3166");
  circle(g,[p,7],5.7,"#0b3166","#fff",1.7);
}
