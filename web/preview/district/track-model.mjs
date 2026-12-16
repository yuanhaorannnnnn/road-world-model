// A section is oriented from the negative to the positive rail head.
// Its local X axis therefore always points right on both the map and ruler.
const names="x y z nx ny width_m dz_m minus_m plus_m minus_hits plus_hits source part section axis_hits axis_m";
export const storedStations=new WeakMap();
const fail=()=>{throw Error("轨道截面与当前世界的几何记录不一致。");};

export function observe(p) {
  if(!p.comparable)return "unavailable";
  if(p.na>1||p.nb>1||p.axes>1)return "ambiguous";
  if(!p.na||!p.nb||!p.axes)return "missing";
  if(!(p.axis > -p.left && p.axis < p.right))return "ambiguous";
  return "single";
}

export function measure(p){
  if(observe(p)!=="single")return null;
  const span=p.left+p.right;
  const other=p.system==="VBZ"?1.435:1;
  return {span,offset:(p.left-p.right)/2,delta:p.width-span,other,control:other-span};
}

export function makeSections(summary, index, raw) {
  if(summary.schema!=="roadworld.track-comparison.v1" || index.schema!=="roadworld.track-reference.v1"
    ||summary.columns.join(" ")!==names || summary.rows*128!==raw.byteLength
    ||summary.half_cut_m!==1||summary.gauges.VBZ!==1||summary.gauges.SBB!==1.435)fail();
  const rows=[],groups=new Map(),parts=[];
  const view=new DataView(raw);
  const corners={gap:null,mid:null,cross:null,multi:null,empty:null,unmatched:null};
  const active=index.operator_lines.length>0;
  for(let i=0;i<summary.rows;i++){
    const v=j=>view.getFloat64((i*16+j)*8,true);
    const x=v(0),y=v(1),z=v(2),nx=v(3),ny=v(4),width=v(5),dz=v(6);
    const left=v(7),right=v(8),na=v(9),nb=v(10),asset=v(11),chunk=v(12),at=v(13),axes=v(14),centre=v(15);
    const axis=index.sources[asset],clip=index.ledger.chunks[chunk];
    if(!axis||!clip||clip.source!==axis.key||clip.operator!==axis.operator||axis.hidden
      ||![x,y,z,nx,ny,width,dz].every(Number.isFinite)||!(width>0)||Math.abs(Math.hypot(nx,ny)-1)>1e-8
      ||![asset,chunk,at,na,nb,axes].every(t=>Number.isSafeInteger(t)&&t>=0)
      ||at>=clip.rows||summary.gauges[axis.operator]==null)fail();
    for(const [n,m]of [[na,left],[nb,right]]){
      if(n===1?!(Number.isFinite(m)&&m>0&&m<=1):!Number.isNaN(m))fail();
    }
    const comparable=active&&axis.operator==="VBZ";
    if(!comparable&&(na!==0||nb!==0||axes!==0))fail();
    if(axes===1?(!Number.isFinite(centre)||Math.abs(centre)>1):!Number.isNaN(centre))fail();
    const group=groups.get(asset)??{system:axis.operator,code:axis.key,short:axis.key.split(".").at(-1),samples:[]};
    groups.set(asset,group);
    const p={x,y,z,nx,ny,width,dz,left,right,na,nb,axes,axis:centre,asset,chunk,at,i,system:group.system,comparable,
      cursor:group.samples.length,code:group.code};
    group.samples.push(p);
    const piece=parts[chunk]??=[];
    if(at!==piece.length)fail();
    piece.push(p);
    rows.push(p);
    const status=observe(p);
    if(na===1&&nb===1&&axes>1){
      const value=q=>Math.abs(q.width-q.left-q.right);
      if(!corners.cross||value(p)>value(corners.cross))corners.cross=p;
    }
    if(status==="single"){
      const r=measure(p);
      if(!corners.mid||Math.abs(r.offset)>Math.abs(measure(corners.mid).offset))corners.mid=p;
      if(!corners.gap||Math.abs(r.delta)>Math.abs(measure(corners.gap).delta))corners.gap=p;
    }else if(status==="ambiguous")corners.multi??=p;
    else if(status==="missing")corners.empty??=p;
    else corners.unmatched??=p;
  }
  if(parts.length!==index.ledger.chunks.length||!index.ledger.chunks.every((r,i)=>parts[i]?.length===r.rows))fail();
  const bounded=list=>list.map(r=>{
    const x=r.xy.map(v=>v[0]), y=r.xy.map(v=>v[1]);
    return {...r,box:[Math.min(...x),Math.min(...y),Math.max(...x),Math.max(...y)]};
  });
  return {index,rows,groups,parts,corners,lines:bounded(index.operator_lines),axes:bounded(index.operator_axes)};
}

export function nearestSection(rows,x,y) {
  let q=null,d=Infinity;
  for(const p of rows){
    const m=(p.x-x)**2+(p.y-y)**2;
    if(m<d){q=p;d=m;}
  }
  return q;
}

export function eyeAt(p,station){
  const target=[p.x,p.y,p.z];
  return {name:p.system+" · 轨道截面",station,
    pose:{target,eye:[p.x+p.ny*4.8,p.y-p.nx*4.8,p.z+3.4],lens:31}};
}

export function localFrame(p,w,h,scale){
  const s=Math.max(w,h)/scale;
  return {s,screen:(x,y)=>[w/2+s*(p.nx*(x-p.x)+p.ny*(y-p.y)),h/2+s*(p.ny*(x-p.x)-p.nx*(y-p.y))],
    toXY:(x,y)=>[p.x+(p.nx*(x-w/2)+p.ny*(y-h/2))/s,p.y+(p.ny*(x-w/2)-p.nx*(y-h/2))/s]};
}

export function exportTrack(world,doc,book,p){
  const r=measure(p),header=doc.proof.railway;
  return {schema:"roadworld.track-readout.v1",world:world.id,version:world.version,
    reference:doc.reference,origin:doc.origin,
    inputs:{table:header.table.sha256,index:header.index.sha256,digests:book.index.digests},
    source:book.index.sources[p.asset],tile:book.index.ledger.chunks[p.chunk],
    model:{row:p.i,section:p.at,centre_m:[p.x,p.y,p.z],normal:[p.nx,p.ny],inner_width_m:p.width,
      height_difference_m:p.dz,expected_m:header.gauges[p.system]},
    comparison:{status:observe(p),counts:[p.na,p.nb],operator_axis_hits:p.axes,operator_axis_m:p.axes===1?p.axis:null,half_cut_m:header.half_cut_m,
      negative_side_m:p.na===1?p.left:null,positive_side_m:p.nb===1?p.right:null,
      span_m:r?.span??null,model_minus_reference_span_m:r?.delta??null,model_minus_reference_centre_m:r?.offset??null,
      alternate_gauge_m:r?.other??null,alternate_minus_reference_span_m:r?.control??null},
    note:"Displayed cross-section against operator lines. Not an independent position survey. Alternate gauge is a width control only."};
}
