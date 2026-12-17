// A photographic hierarchy is a partition, not a bag of meshes. A parent
// may stay on screen while any child is in flight. Never draw both.
export function distance(box, [x,y]){
  const [a,b]=box;
  return Math.hypot(Math.max(a[0]-x,0,x-b[0]),Math.max(a[1]-y,0,y-b[1]));
}
function radius(box, [x,y]){
  return Math.hypot(Math.max(Math.abs(box[0][0]-x),Math.abs(box[1][0]-x)),
    Math.max(Math.abs(box[0][1]-y),Math.abs(box[1][1]-y)));
}

export function photoPlan(source,{eye,raw,visible,limits,near}, ready, request){
  function add(label) {
    const node=source.nodes[label];
    const d=distance(node.box,eye);
    if (d>limits[0] || (d>46 && !visible(node.box))) return {filled:true, entries:[]};
    const tiers=node.levels, base=tiers[0];
    const needed=(row)=>raw || !row.materials || row.materials.some(name =>
      name!=="WaterCapture" && name!=="Transient" && (name!=="Capture" || radius(row.bounds,eye)>near));
    const split=node.children.length && d < limits[base.level-9];
    let partial=[];
    if(split) {
      let filled=true;
      for(const child of node.children){
        const selection=add(child);
        if(!selection.filled)filled=false;
        partial.push(...selection.entries);
      }
      if(filled) return {filled,entries:partial};
    }
    let choice=base;
    for(let i=1;i<tiers.length;i++)if(d<limits[tiers[i].level-10])choice=tiers[i];
    if(!needed(choice))return {filled:true,entries:split?partial:[]};
    const priority=(raw?10:76) + d*.48 + (choice.level-10)*3;
    request(choice,priority);
    if(ready(choice)) return {filled:true,entries:[choice]};
    // Prefer an already decoded sibling tier over temporary empty streets.
    const live=tiers.find(row=>row!==choice && needed(row) && ready(row));
    if(live) {
      request(live,priority+60);
      return {filled:true,entries:[live]};
    }
    return {filled:false,entries:partial};
  }
  return source.roots.flatMap(root=>add(root).entries);
}

const priority={ground:0, places:6, buildings:10, water:14, details:18, shore:21, harbour:30, fringe:43,
  planting:44,relief:69};

const fullRings=[20,34,64,88], smallRings=[12,20,34,50];
function smooth(a,b,x){
  const t=Math.max(0,Math.min(1,(x-a)/(b-a)));
  return t*t*(3-2*t);
}
function append(groups,row,item){
  if(!groups.has(row))groups.set(row,[]);
  groups.get(row).push(item);
}

// Re-evaluate only the visible candidates at draw cadence. Streaming may
// lag the eye by 4 m, which is a significant part of the first ring.
export function treeBatches(candidates,eye,reduced,history=new Map(),now=0){
  const [a,b,c,d]=reduced?smallRings:fullRings;
  const groves=new Map(), next=new Map();
  let settling=false;
  for(const {tree,range,tiers} of candidates){
    const r=Math.hypot(tree.base_m[0]-eye[0],tree.base_m[1]-eye[1]);
    if(r>=range)continue;
    const desired=smooth(a,b,r)+smooth(c,d,r);
    // A seek directly into the far fade must still reach zero at range.
    const prior=r<range-48?history.get(tree):null;
    const first=tiers.findIndex(Boolean),last=tiers.findLastIndex(Boolean);
    // Never strand half the mask on an absent tier. If the middle tier
    // arrives out of order, finish any direct 0/2 swap before using it.
    const gap=first===0 && last===2 && (!tiers[1] || (prior?.gap && prior.settling));
    const target=gap ? (desired<1?0:2) : Math.min(last,Math.max(first,desired));
    let level=target;
    if(prior && (prior.waiting || prior.settling || gap)){
      const step=Math.min(.2,Math.max(0,now-prior.now)/240);
      level=prior.level+Math.max(-step,Math.min(step,target-prior.level));
    }
    const moving=level!==target;
    settling ||= moving || (gap && !!tiers[1]);
    next.set(tree,{level,now,gap,waiting:desired!==target,settling:moving});
    const lo=gap && moving?0:Math.floor(level),hi=gap && moving?2:Math.ceil(level);
    if(lo===hi) {
      append(groves,tiers[lo],{tree,fade:1-smooth(range-48,range,r)});
    }else{
      const w=(hi-level)/(hi-lo);
      append(groves,tiers[lo],{tree,fade:w});
      append(groves,tiers[hi],{tree,fade:-w});
    }
  }
  return {groves,history:next,settling};
}

export function selectScene(doc, view, ready) {
  const {raw,eye,visible,reach,reduced}=view;
  const wanted = new Map(), solids=[], candidates=[], casters=new Map();
  const request=(row,cost) => {
    const prior=wanted.get(row.key);
    if (!prior || cost<prior.cost) wanted.set(row.key,{row,cost});
  };
  if(!raw) {
    for(const [layer,rows] of Object.entries(doc.layers)) {
      for (const row of rows) {
        const d=distance(row.bounds,eye);
        const global=layer==="water" || layer==="relief";
        if (!global && (d>reach || (d>59 && !visible(row.bounds)))) continue;
        request(row,(priority[layer]??50)+(global?0:d*.56));
        if (ready(row)) solids.push(row);
      }
    }
    const [,endNear,,endFar]=reduced?smallRings:fullRings;
    for(const tree of doc.instances) {
      const [x,y,z]=tree.base_m;
      const tiers=doc.trees[tree.family],caster=tiers[2];
      // Camera visibility and even the colour range are irrelevant for a
      // tree casting onto the road from outside the picture.
      if(view.casts?.(tree,caster)){
        request(caster,8);
        if(ready(caster))append(casters,caster,tree);
      }
      const range=tree.id.startsWith("laser.")?Math.max(reach,reduced?268:371):reach;
      const dx=x-eye[0],dy=y-eye[1];
      if(dx*dx+dy*dy>(range+13)**2)continue;
      const d=Math.hypot(dx,dy);
      if(d>55 && !visible([[x-10,y-10,z-2],[x+10,y+10,z+tree.scale_m[2]+4]]))continue;
      // Preload both sides before entering the ring; pin any live fallback.
      const live=tiers.map(row=>ready(row)?row:null);
      const resident=live.some(Boolean);
      // Optional upgrades must not make streetFeed revert to the sensor.
      const cost=(resident?64:12)+d*.56;
      request(caster,cost);
      if(d<endFar+12)request(tiers[1],cost+1);
      if(d<endNear+12)request(tiers[0],cost+2);
      if(resident){
        for(const row of live)if(row)request(row,38+d);
        candidates.push({tree,range,tiers:live});
      }
    }
  }
  const survey=photoPlan(doc.survey, view,ready,request);
  return {wanted,solids,candidates,casters,survey};
}

// Only pinned (currently requested) assets can keep a resource above the
// budget. All other entries are evicted by byte-weighted resident usage.
export class Stream {
  constructor({decode,limit,parallel,changed,dispose}) {
    this.decode=decode;
    this.dispose=dispose;
    this.limit=limit;
    this.parallel=parallel;
    this.changed=changed;
    this.queue=[];
    this.live=new Map();
    this.busy=new Map();
    this.errors=new Map();
    this.desired=new Map();
    this.bytes=0;
    this.downloaded=0;
    this.evicted=0;
    this.stopped=false;
  }
  ready = row => this.live.has(row.key);
  use(row) {
    const item=this.live.get(row.key);
    if(!item)return null;
    this.live.delete(row.key);
    this.live.set(row.key,item);
    return item;
  }
  status() {
    let waiting=0, bad=0, urgent=0;
    for (const [key,r] of this.desired) {
      if (this.errors.has(key)) bad++;
      else if (!this.live.has(key)) {
        waiting++;
        if(r.cost<64)urgent++;
      }
    }
    return {waiting,bad,urgent,count:this.desired.size,resident:this.live.size,bytes:this.bytes,
      downloaded:this.downloaded,evicted:this.evicted};
  }
  plan(wanted) {
    if(this.stopped)return;
    this.desired=wanted;
    for (const [key,controller] of this.busy) if(!wanted.has(key))controller.abort();
    this.queue=[...wanted.values()].filter(({row})=>
      !this.ready(row) && !this.busy.has(row.key) && !this.errors.has(row.key)
    ).sort((a,b)=>a.cost-b.cost);
    for(const [key,item] of this.live) {
      if(this.bytes<=this.limit)break;
      if(wanted.has(key))continue;
      this.live.delete(key);
      this.bytes-=item.size;
      this.dispose(item);
      this.evicted++;
    }
    this.pump();
  }
  retry(){
    this.errors.clear();
    this.plan(this.desired);
    this.changed();
  }
  pump(){
    while (!this.stopped && this.busy.size<this.parallel && this.queue.length) {
      const {row}=this.queue.shift();
      const controller=new AbortController();
      this.busy.set(row.key,controller);
      this.run(row,controller.signal);
    }
  }
  async run(row,signal){
    const key=row.key;
    try {
      const item=await this.decode(row,signal);
      if(this.stopped || !this.desired.has(key)) this.dispose(item);
      else {
        this.live.set(key,item);
        this.bytes+=item.size;
        this.downloaded+=row.bytes;
      }
    } catch(error) {
      if(!signal.aborted && !this.stopped){
        this.errors.set(key,String(error?.message||error));
        console.warn("Roadworld",key,error);
      }
    } finally {
      this.busy.delete(key);
      if(!this.stopped){
        this.pump();
        this.changed();
      }
    }
  }
  close(){
    this.stopped=true;
    for (const c of this.busy.values()) c.abort();
    for (const item of this.live.values()) this.dispose(item);
    this.live.clear();
    this.busy.clear();
    this.errors.clear();
    this.queue=[];
    this.bytes=0;
  }
}

export function reader(world){
  const location=row=>RW.url("/api/road/district",world,row?{asset:row.sha256}:{});
  async function read(row,signal){
    const response=await fetch(location(row),{signal});
    if(!response.ok)throw Error(response.status===409?"世界版本已变更，请回到世界库重新打开。":"未能读取街区数据。");
    const bytes=await response.arrayBuffer();
    // The server verifies before sending bytes. Recheck the browser cache too.
    if(bytes.byteLength!==row.bytes)throw Error("街区文件不完整。");
    if(crypto.subtle) {
      const digest=[...new Uint8Array(await crypto.subtle.digest("SHA-256",bytes))]
        .map(x=>x.toString(16).padStart(2,"0")).join("");
      if(digest!==row.sha256)throw Error("街区文件的指纹已变化。");
    }
    signal?.throwIfAborted();
    return bytes;
  }
  return {read,location};
}
