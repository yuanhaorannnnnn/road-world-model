// The schedule is top-left based. The public point readout, on the other
// hand, is height above the lower-left grid corner. Never mix the two.
const kinds={sash:"窗",single:"单窗",pair:"双扇窗",wide:"横窗",gate:"卷帘门",display:"橱窗",
  portal:"门",porch:"带篷入口",shade:"遮阳篷",blind:"百叶帘",oriel:"凸窗",shutters:"外窗板",
  terrace:"阳台门",panel:"封板",grille:"格栅",loggia:"阳台开口",vault:"饰顶窗",factory:"格窗",slot:"条窗"};

export function openings(row){
  const {details,grid}=row;
  if(row.profile!=="drawing"||details?.plan!=="roadworld.reveals.v1")return [];
  const [w,h]=grid.size.map(n=>n*grid.spacing_m);
  const volumes=new Map();
  for(const bay of details.measured_bays||[]){
    for(const index of bay.cuts)volumes.set(index,bay);
  }
  return details.cuts.map(([x,y,width,height,kind,supported,samples],i)=>{
    return {index:i,kind,bay:volumes.get(i),label:kinds[kind]||"开口",width,height,supported,samples,
      u:x/w,v:y/h,du:width/w,dv:height/h};
  });
}

export function openingAt(entries,spot){
  return spot&&entries.find(r=>spot.u>=r.u-r.du/2&&spot.u<r.u+r.du/2&&
    spot.v>=r.v-r.dv/2&&spot.v<r.v+r.dv/2);
}

export function openingLabel(entry){
  const {label,width,height,supported,samples}=entry;
  const part=(100*supported/samples).toFixed(1);
  const extra=entry.bay?"　测绘外挑 "+entry.bay.projection_m.toFixed(2)+" m":"";
  return "推断"+label+"　"+width.toFixed(2)+" × "+height.toFixed(2)+" m"+extra+"　框内投影 "+part+"%";
}

export function neighbour(entries,current,direction){
  if(!entries.length)return null;
  const i=current?.index??(direction>0?-1:0);
  return entries[(i+direction+entries.length)%entries.length];
}

export function outline(ctx,frames,items,active){
  // A single copy when wiping, one per viewport when side by side.
  for(const f of frames){
    ctx.save();
    ctx.beginPath();ctx.rect(f.x,f.start,f.span,f.end-f.start);ctx.clip();
    for(const entry of items){
      const x=f.left+(entry.u-entry.du/2)*f.width;
      const y=f.top+(entry.v-entry.dv/2)*f.height;
      const w=entry.du*f.width,h=entry.dv*f.height;
      const on=entry===active;
      if(on){
        ctx.fillStyle="#7affe331";ctx.fillRect(x,y,w,h);
      }
      ctx.lineWidth=on?3.65:2.74;ctx.strokeStyle="#081a29b5";ctx.strokeRect(x,y,w,h);
      ctx.lineWidth=on?2:1;
      ctx.strokeStyle=on?"#9effe1":entry.supported===0?"#ffcf92":"#ecf9ffd0";
      ctx.strokeRect(x,y,w,h);
      if(!on)continue;
      const arm=Math.max(1,Math.min(w*.22,h*.22,10));
      ctx.lineWidth=3.3;ctx.beginPath();
      for(const [a,i] of [[x,1],[x+w,-1]])for(const [b,j]of [[y,1],[y+h,-1]]){
        ctx.moveTo(a+arm*i,b);ctx.lineTo(a,b);ctx.lineTo(a,b+arm*j);
      }
      ctx.stroke();
    }
    ctx.restore();
  }
}
