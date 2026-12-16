// A facade comparison is a metric projection. A visit is a perspective
// camera in the scene. Keep these out of the deck of rendered postcards.
import {selectedView} from "./structure-model.mjs";
import {storedStations} from "./track-model.mjs";

export const facadeKey=(row,close=false)=>(close?"detail:":"elevation:")+row.id;

export function viewpoint(doc,key) {
  if(!key)return null;
  if(key.startsWith("track:")){const entry=storedStations.get(doc);return entry?.key===key?entry.view:null;}
  if(key.startsWith("building:"))return selectedView(doc,key);
  if(Object.hasOwn(doc.plates,key))return doc.plates[key];
  const close=key.startsWith("detail:");
  if(!close&&!key.startsWith("elevation:"))return null;
  const row=doc.elevations?.items.find(item=>facadeKey(item,close)===key);
  const pose=close?row?.framing?.detail?.visit:row?.visit;
  return pose?{name:row.address+(close?" · 近景":""),pose,station:row.station_m,id:row.id}:null;
}

export function nearest(rows,m){
  return rows.reduce((p,r)=>Math.abs(r.station_m-m)<Math.abs(p.station_m-m)?r:p);
}

export function position(grid,u,v){
  // Image origin is upper left. The recorded frame starts at the lower left.
  const [w,h]=grid.size;
  if(!(0<=u&&u<1&&0<=v&&v<1))return null;
  const x=Math.floor(w*u),y=Math.floor(h*v);
  const local=grid.corner_m.map((p,i)=>p+grid.spacing_m*
    ((x+.5)*grid.right[i]+(h-y-.5)*grid.up[i]));
  return {x,y,local};
}

export function scaleTick(pixels,grid){
  // A single readable 1–2–5 interval near a tenth of the visible board.
  const pxPerMetre=pixels/(grid.size[0]*grid.spacing_m);
  const target=92/pxPerMetre, decade=10**Math.floor(Math.log10(target));
  const metres=decade*(target/decade<2?1:target/decade<5?2:5);
  return {metres:Number(metres.toPrecision(5)),pixels:metres*pxPerMetre};
}

export function sampleBox(x,y,w,h,grid,zoom,point){
  const ar=grid.size[0]/grid.size[1];
  const width=Math.min(w,h*ar)*zoom,height=width/ar;
  // With a locked sample, magnification stays centred near that position.
  // Clamp edges so dragging cannot throw an image outside the canvas.
  const axis=(span,full,p)=>full<=span?(span-full)/2:Math.max(span-full,Math.min(0,span*.5-p*full));
  return {left:x+axis(w,width,point.u),top:y+axis(h,height,point.v),width,height};
}
