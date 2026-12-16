// One station, two acquisition epochs, three independent associations.
// The held crossing close-up never enters the route-wide denominator.
export const conditions=["reference","left_shift","right_shift"];
export const conditionName=["原位","左移 1 m","右移 1 m"];
export const epochs=["source","held"];
export function nearest(anchors,station){
  return anchors.reduce((chosen,here,i)=>Math.abs(here.station_m-station)<
    Math.abs(anchors[chosen].station_m-station)?i:chosen,0);
}
export function signed(n,digits=3){
  if(!Number.isFinite(n))return "缺测";
  const v=n.toFixed(digits);
  if(n!==0 && Number(v)===0)return (n<0?"右偏不足 ":"左偏不足 ")+(10**(-digits)).toFixed(digits)+" m";
  return (Number(v)>0?"+":"")+v.replace("-","−")+" m";
}
export function referenceRows(report,index){
  return epochs.map(k=>{
    const group=report.findings[k];
    return index===group.rows.length?group.near_crossing:group.rows[index];
  });
}
export function summaryView(report,condition){
  const data=report.findings.held;
  const values=data.rows.map(row=>row.associations[condition].median_error_m);
  let worst=-1;
  const absent=[];
  for(const [i,x] of values.entries()){
    if(!Number.isFinite(x))absent.push(i);
    else if(worst<0||Math.abs(x)>Math.abs(values[worst]))worst=i;
  }
  return {values,worst,absent,matched:data.summary.coverage[condition].supported,
    common:data.summary.common_stations,peak:worst<0?0:Math.abs(values[worst])};
}
export function selectedLines(rows,condition){
  const [source,held]=rows;
  const all=new Map();
  for(const r of [held,source])for(const m of r.predictions)if(!all.has(m.stripe))all.set(m.stripe,m);
  return [...all.values()].sort((a,b)=>b.left_m-a.left_m).map(mark=>{
    const pairs=rows.map(r=>r.associations[condition].pairs.find(p=>p.stripe===mark.stripe));
    return {mark,pairs};
  });
}
export function lineIndex(lines,id){
  const chosen=lines.findIndex(r=>r.mark.stripe===id);
  if(chosen>=0)return chosen;
  let worst=-1;
  for(const [i,{pairs}]of lines.entries()){
    if(Number.isFinite(pairs[1]?.error_m) && (worst<0 ||
      Math.abs(pairs[1].error_m)>Math.abs(lines[worst].pairs[1].error_m)))worst=i;
  }
  return worst<0 && lines.length?0:worst;
}

// Positions use image-edge coordinates, north up. Each sampled station has
// its own left vector; changing the direction at a junction must not rotate
// an entire curved strip as though it were a rigid planar photograph.
export function point(frame,offset) {
  return [frame[0]+frame[2]*offset,frame[1]+frame[3]*offset];
}
export function crop(bounds,grid,where,zoom){
  const size=(bounds[2]-bounds[0])*10;
  const [u,v]=point(grid[Math.floor(grid.length/2)],where);
  const side=zoom?size/3.85:size;
  const a=x=>Math.max(0,Math.min(size-side,x-.5*side));
  return [a(u),a(v),side];
}
export function validateReport(meta,data){
  const bad=()=>{throw Error("核验记录与本地影像不匹配。");};
  if(!data || meta.schema!=="roadworld.paint-audit.v1" || data.schema!==meta.schema ||
     data.pixel_m!==.1 || !Array.isArray(data.along_m) || data.along_m.length!==33 ||
     !Array.isArray(data.grids) || data.grids.length!==meta.regular+1 ||
     data.findings?.schema!=="roadworld.orthophoto-comparison.v1")bad();
  for(const k of epochs)if(data.findings[k].rows.length!==meta.regular)bad();
  for(const [i,section]of meta.sections.entries()){
    const grid=data.grids[i],rows=referenceRows(data,i);
    if(data.ledger.chips[i]?.sha256!==section.held.sha256 ||
       Math.abs(rows[1].station_m-section.station_m)>1e-6 ||
       Math.abs(rows[0].station_m-section.station_m)>.051 ||
       !Array.isArray(grid.bounds) || grid.bounds.length!==4 || !grid.bounds.every(Number.isFinite) ||
       Math.abs(grid.bounds[2]-grid.bounds[0]-38.4)>1e-5 ||
       Math.abs(grid.bounds[3]-grid.bounds[1]-38.4)>1e-5)bad();
    for(const [e,k] of epochs.entries()){
      if(grid[k].length!==data.along_m.length||
        grid[k].some(r=>r.length!==4||!r.every(Number.isFinite)))bad();
      const row=rows[e];
      for(const suggestion of row.candidates){
        if(!Number.isFinite(suggestion.location_m)||suggestion.observed_m.length!==suggestion.samples||
           suggestion.along_m.length!==suggestion.samples)bad();
      }
      for(const key of conditions){
        const pair=row.associations[key];
        if(pair.pairs.length!==row.predictions.length ||
           !(pair.median_error_m===null||Number.isFinite(pair.median_error_m)))bad();
        for(const a of pair.pairs){
          if(!Number.isFinite(a.expected_m)||!row.predictions.some(m=>m.stripe===a.stripe))bad();
          if(a.status==="matched"&&(!Number.isFinite(a.error_m)||
            a.observed_m!==row.candidates[a.peak]?.location_m ||
            Math.abs(a.expected_m-a.observed_m-a.error_m)>1e-6))bad();
        }
      }
    }
  }
  return data;
}
