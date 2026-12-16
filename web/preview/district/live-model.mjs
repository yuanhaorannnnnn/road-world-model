import {clamp,lerp} from "./tracks.mjs";

// Simulation time is integer ticks. Playback time can sit between ticks.
// Choose the most recent available boundary, never a future state.
export function startTick(seconds,period,last){
  const ticks=seconds*1000/period;
  const nearest=Math.round(ticks);
  // The track encodes sample times in float32. Recognise the exact encoded
  // boundary, without rounding arbitrary scrubbing times into the future.
  const edge=nearest*period/1000;
  return clamp(seconds===edge || seconds===Math.fround(edge)?nearest:Math.floor(ticks),0,last);
}
export function inputFor(keys,previous,period,speed){
  const turn=Number(keys.has("a"))-Number(keys.has("d"));
  const limit=clamp(3.1/(Math.max(0,speed)+4.5),.12,.39);
  const rate=(turn?1.09:1.78)*period/1000;
  const steering_rad=previous+clamp(turn*limit-previous,-rate,rate);
  return {steering_rad,throttle:keys.has("w")&&!keys.has("s")?.68:0,brake:keys.has("s")?.81:0};
}
export function blendState(a,b,t){
  if(!a || t>=1)return b;
  if(t<=0)return a;
  const p={...a};
  for(const k of ["seconds","station","left","x","y","z","speed","steer"]){
    if(a[k]!=null&&b[k]!=null)p[k]=lerp(a[k],b[k],t);
  }
  for(let i=0;i<4;i++)for(const axis of "xyz"){
    const k="w"+i+axis;
    if(Number.isFinite(a[k])&&Number.isFinite(b[k]))p[k]=lerp(a[k],b[k],t);
  }
  const names=["qx","qy","qz","qw"];
  const sign=names.reduce((d,k)=>d+a[k]*b[k],0)<0?-1:1;
  let m=0;
  for(const k of names){
    p[k]=lerp(a[k],sign*b[k],t);
    m+=p[k]*p[k];
  }
  if(m<1e-8)return b;
  for(const k of names)p[k]/=Math.sqrt(m);
  return p;
}
export function splitMetric(branch,before){
  if(branch.station==null)return "无法沿程定位";
  const gap=branch.station-before.station;
  if(Math.abs(gap)<.005)return "沿程相差 < 0.01 m";
  return "沿程"+(gap<0?"落后 ":"领先 ")+Math.abs(gap).toFixed(2)+" m";
}
export function stopMessage(code) {
  return ({wheel_query_miss:"车轮失去路面支持",reference_unavailable:"已离开导引线范围",
    end_of_comparison:"已到原轨迹终点"})[code]||"仿真已终止";
}
export function speedGraph(canvas,rows){
  const g=canvas.getContext("2d"),w=canvas.width,h=canvas.height;
  g.clearRect(0,0,w,h);
  if(!rows.length)return;
  const end=rows.at(-1).seconds;
  const speed=Math.max(12,...rows.map(p=>Math.max(p.current,p.original)));
  const x=t=>w*(1-(end-t)/6),y=v=>h-6-(h-17)*Math.max(0,v)/speed;
  g.lineWidth=1.2;g.strokeStyle="#cfe5ff35";
  for(const v of [0,.5,1]){
    g.beginPath();g.moveTo(0,y(speed*v));g.lineTo(w,y(speed*v));g.stroke();
  }
  for(const [key,c]of [["original","#e6eff9"],["current","#87f5d3"]]){
    g.strokeStyle=g.fillStyle=c;
    g.lineJoin=g.lineCap="round";g.lineWidth=key==="current"?4:2.7;
    g.beginPath();
    for(const p of rows)g.lineTo(x(p.seconds),y(p[key]));
    g.stroke();
    g.beginPath();g.arc(w-5,y(rows.at(-1)[key]),4.5,0,Math.PI*2);g.fill();
  }
}
