import {viewpoint} from "./elevation-model.mjs";

// Each input owns its coordinate. Time, guide station and survey station are
// distinct; this also works on a road whose start is not the experiment origin.
export const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
export const lerp = (a, b, u) => a + (b - a) * u;
const hold = new Set(["hits", "contacts", "throttle", "brake"]);
const quaternion = ["qx", "qy", "qz", "qw"];
export class Track {
  constructor(desc, bytes) {
    const { rows, columns } = desc;
    if (!Number.isInteger(rows) || rows < 2 || !Array.isArray(columns) ||
        !columns.length || new Set(columns).size !== columns.length ||
        columns.some((key) => typeof key !== "string" || !/^[a-z][a-z0-9_]*$/.test(key)) ||
        bytes.byteLength !== rows * columns.length * 4) throw Error("轨迹列与文件大小不一致。");
    this.columns = columns;
    this.rows = rows;
    this.length = columns.length;
    this.values = new Float32Array(bytes);
    if (new Uint8Array(new Uint16Array([1]).buffer)[0] !== 1) {
      const view = new DataView(bytes);
      for (let i=0;i<this.values.length;i++) this.values[i]=view.getFloat32(i*4,true);
    }
    if (!this.values.every(Number.isFinite)) throw Error("轨迹含有无效坐标。");
    this.axes = new Map();
    this.rotations = ["", "o"].map(prefix => quaternion.map(k => columns.indexOf(prefix+k)))
      .filter(q => q.every(i => i >= 0));
    this.index(columns[0]);
  }
  index(key, runningMax = false) {
    if (this.axes.has(key)) return this.axes.get(key);
    const c = this.columns.indexOf(key);
    if (c === -1) throw Error("缺少轨迹坐标 " + key);
    const values = new Float32Array(this.rows);
    for(let i=0; i<this.rows; i++){
      const x = this.values[i*this.length+c];
      if (i && !runningMax && x <= values[i-1]) throw Error("轨迹坐标必须递增。");
      values[i] = i && runningMax ? Math.max(values[i-1], x) : x;
    }
    this.axes.set(key, values);
    return values;
  }
  get end() { return this.index(this.columns[0]).at(-1); }
  bracket(x,key = this.columns[0]) {
    const coord = this.index(key);
    if (!Number.isFinite(x)) throw Error("位置参数无效。");
    if (x <= coord[0]) return [0,0];
    if (x > coord.at(-1)) return [this.rows-1,0];
    let left=0,right=this.rows-1;
    while (right>left+1) {
      const mid=(left+right)>>1;
      if(coord[mid] < x) left=mid;
      else right=mid;
    }
    // If the car rolls back, seeking a station means its first passage.
    // Return that exact sample, including its stepwise control fields.
    if(coord[right]===x)return [right,0];
    return [left, (x-coord[left])/(coord[right]-coord[left])];
  }
  at(x, key) {
    const [i,u] = this.bracket(x,key);
    const {values:a, columns, length:n} = this;
    const j = i*n, k = Math.min(this.rows-1,i+1)*n;
    const result = Object.create(null);
    for (let c=0;c<n;c++) {
      const label=columns[c], p=a[j+c], q=a[k+c];
      if(hold.has(label)) result[label]=p;
      else if(label === "yaw") result[label]=p + u*Math.atan2(Math.sin(q-p),Math.cos(q-p));
      else result[label]=lerp(p, q, u);
    }
    // Neighbouring physical samples are 10 or 50 ms apart. Interpolate poses
    // on one quaternion hemisphere; never interpolate a discrete sensor flag.
    for(const indices of this.rotations) {
      const sign = indices.reduce((sum,c) => sum+a[j+c]*a[k+c], 0) < 0 ? -1 : 1;
      let mag = 0;
      for (const c of indices) {
        const v = lerp(a[j+c], sign*a[k+c], u);
        mag += v*v;
        result[columns[c]]=v;
      }
      if (mag < 1e-6) throw Error("无效的姿态四元数。");
      const inv=1/Math.sqrt(mag);
      for (const c of indices) result[columns[c]]*=inv;
    }
    return result;
  }
}

export function journey(tracks, doc) {
  const { guide, traverse }=tracks;
  guide.index("station");
  // Very small backwards movements are possible around rest. Seeking should
  // use first passage, while forward playback retains every physical sample.
  traverse.index("station", true);
  const { chapters, meta }=doc;
  const distance=meta.survey_length_m;
  const chapter = metres => chapters.findIndex((e,i) => e.to_m>metres || i===chapters.length-1);
  const timeAt = m => m>=distance-1e-5 ? traverse.end : m<=0 ? 0 :
      traverse.at(guide.at(m).station, "station").seconds;
  const surveyAt = p => p.seconds>=traverse.end ? distance : clamp(guide.at(p.station, "station").survey,0,distance);
  const event=(key,type) => doc.experiment.comparison.runs[key].events.find(row=>row.type===type)?.time_s;
  const crossing=(key,shift) => doc.experiment.comparison.crossing.runs[key].find(row=>row.shift_m===shift);
  return { distance, chapter, timeAt, surveyAt, event, crossing };
}

export function shiftPoint([at,x,y,nx,ny], shift, guide) {
  return [x + nx*shift,y + ny*shift,guide.at(at).z];
}

export function loadOptions(params, doc, tracks, route) {
  const one=(key,values,defaultValue) => values.includes(params.get(key)) ? params.get(key) : defaultValue;
  const value=(key,init) => params.get(key)?.trim() && Number.isFinite(Number(params.get(key))) ? Number(params.get(key)) : init;
  const mode=one("mode",["tour","space","pair"],"tour");
  const pair=mode==="pair";
  const view=pair?null:viewpoint(doc,params.get("shot"));
  const shot=view?params.get("shot"):null;
  const m=clamp(value("m",view?.station??doc.meta.entry_m),0,route.distance);
  const run=pair ? one("run",["approach","early_brake"],"approach") : "traverse";
  const time=clamp(value("t",pair ? (route.event("approach","cutin_trigger") ?? 0) : route.timeAt(m)),0,tracks[run].end);
  return {
    mode:pair?"pair":"tour", run, time, shot,
    lens:one("lens", ["follow","driver","orbit"], mode==="space" || pair ? "orbit":"follow"),
    version:one("layer",["survey","street"],"street"),
    shift:Number(one("shift",["0","-1","1"],"0")),speed:1,playing:false,
  };
}

export const durationLabel = (t,pair=false) => pair ? t.toFixed(2) + " s" :
  Math.floor(t/60) + ":" + String(Math.floor(t%60)).padStart(2,"0");
export const distanceLabel = (m) => (m/1000).toFixed(2)+" km";
