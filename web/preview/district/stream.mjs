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

export function selectScene(doc, view, ready) {
  const {raw,eye,visible,reach,reduced}=view;
  const wanted = new Map(), solids=[], groves=new Map();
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
    for(const tree of doc.instances) {
      const [x,y,z]=tree.base_m;
      const d=Math.hypot(x-eye[0],y-eye[1]);
      const range=tree.id.startsWith("laser.")?Math.max(reach,reduced?268:371):reach;
      if (d>range+13 || (d>55 && !visible([[x-10,y-10,z-2],[x+10,y+10,z+tree.scale_m[2]+4]]))) continue;
      const level=d<(reduced?13:25)?0:d<(reduced?38:73)?1:2;
      const tiers=doc.trees[tree.family], selected=tiers[level];
      request(selected,12+d*.56);
      const row=ready(selected)?selected:tiers.find(ready);
      if(row) {
        request(row,38+d);
        if (!groves.has(row)) groves.set(row,[]);
        groves.get(row).push(tree);
      }
    }
  }
  const survey=photoPlan(doc.survey, view,ready,request);
  return {wanted,solids,groves,survey};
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
