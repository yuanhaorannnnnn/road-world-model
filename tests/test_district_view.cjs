const test = require("node:test");
const assert = require("node:assert/strict");
const view = (name) => import("../web/preview/district/" + name + ".mjs");
const near = (a,b,eps=1e-6) => assert.ok(Math.abs(a-b) <= eps, a+" differs from "+b);

test("Track passage is distinct from time playback across rollback and a stop", async () => {
  const {Track,journey,loadOptions,shiftPoint} = await view("tracks");
  const series = (keys,data) => new Track({columns:keys.split(" "),rows:data.length},
                                          new Float32Array(data.flat()).buffer);
  const guide=series("survey station z", [[0,-9,5],[10,0,6],[20,9,7]]);
  const traverse=series("seconds station hits", [[0,-9,3],[1,0,7],[2,0,1],[3,-1,2],[4,9,15]]);
  const tracks={guide,traverse,approach:traverse,early_brake:traverse};
  const doc={meta:{survey_length_m:20,entry_m:10},chapters:[{to_m:10},{to_m:20}],
    plates:{one:{}},experiment:{comparison:{runs:{approach:{events:[{type:"cutin_trigger",time_s:3}]},
      early_brake:{events:[]}},crossing:{runs:{approach:[{shift_m:1,state:"insufficient"}]}}}}};
  const route=journey(tracks,doc);
  assert.equal(route.timeAt(10),1);
  assert.equal(route.timeAt(20),4);
  assert.equal(route.chapter(10),1);
  assert.equal(traverse.at(2.1).hits,1);
  assert.equal(traverse.at(2).hits,1);
  assert.equal(traverse.at(3).station,-1);
  assert.equal(traverse.at(0,"station").hits,7);
  assert.deepEqual(shiftPoint([10,42,27,0,-1],1,guide),[42,26,6]);
  assert.equal(route.crossing("approach",1).state,"insufficient");
  assert.equal(route.event("early_brake","cutin_trigger"),undefined);
  const options=loadOptions(new URLSearchParams("mode=pair&run=early_brake&shift=3&shot=one"),doc,tracks,route);
  assert.equal(options.time,3);
  assert.equal(options.shift,0);
  assert.equal(options.shot,null);
  assert.equal(options.run,"early_brake");
  assert.equal(options.lens,"orbit");
  assert.throws(()=>traverse.at(NaN));
  assert.throws(()=>series("t x", [[1,0],[1,1]]));
  assert.throws(()=>series("t t", [[0,1],[1,1]]));
  assert.throws(()=>series("t x", [[0,1],[1,Infinity]]));
});

test("Heading and quaternion interpolate on the shorter arc; controls are held", async()=>{
  const {Track} = await view("tracks");
  const x=new Track({rows:2,columns:["t","yaw","qx","qy","qz","qw","brake"]},
    new Float32Array([0,Math.PI-.1,0,0,0,1,0,1,-Math.PI+.1,0,0,0,-1,.8]).buffer);
  const middle=x.at(.5);
  near(middle.yaw,Math.PI);
  near(middle.qw,1);
  near(middle.brake,0);
  near(x.at(1).brake,.8);
});

test("Intervention tick is exact after a float32 track round trip", async()=>{
  const {startTick,inputFor,blendState,splitMetric,stopMessage} = await view("live-model");
  for(let tick=0;tick<=14303;tick++){
    const seconds=tick*.05;
    assert.equal(startTick(Math.fround(seconds),50,14303),tick);
    if(tick)assert.equal(startTick(seconds-.0001,50,14303),tick-1);
  }
  assert.equal(startTick(315.04999999,50,14303),6300);
  const cmd=inputFor(new Set(["a","s","w"]),0,50,6);
  assert.equal(cmd.throttle,0);
  assert.ok(cmd.brake>0 && cmd.steering_rad>0);
  const base={seconds:0,station:2,left:0,x:10,y:2,z:3,speed:6,steer:0,brake:0,
              w0x:1,qx:0,qy:0,qz:0,qw:1};
  const pose=blendState(base,{...base,station:3,qw:-1,brake:.9,w0x:2},.5);
  assert.equal(pose.qw,1);
  assert.equal(pose.brake,0);
  assert.equal(pose.w0x,1.5);
  assert.match(splitMetric({station:null},base),/定位/);
  assert.match(splitMetric({station:1},base),/落后/);
  assert.match(stopMessage("wheel_query_miss"),/路面支持/);
});

test("Initial framing uses a clear ray without deleting or modifying the canopy",async()=>{
  const {orientOrbit}=await view("sight");
  const init={turn:0,altitude:.53,radius:48};
  const target={x:0,y:0,z:1};
  const project=({turn,altitude,radius})=>({target,subjects:[target],
    eye:{x:radius*Math.cos(turn)*Math.cos(altitude),y:radius*Math.sin(turn)*Math.cos(altitude),
         z:1+radius*Math.sin(altitude)}});
  const trees=[{base_m:[20,0,0],scale_m:[9,9,19]}];
  const copy=JSON.stringify(trees);
  const moved=orientOrbit(trees,init,project);
  assert.notDeepEqual(moved,init);
  assert.equal(moved.radius,init.radius);
  assert.deepEqual(orientOrbit(trees,init,project),moved);
  assert.equal(JSON.stringify(trees),copy);
  assert.equal(orientOrbit([],init,project),init);
  assert.equal(orientOrbit([{base_m:[-20,0,0],scale_m:[9,9,19]}],init,project),init);
});

test("Map matching shows loss of evidence and keeps the extra crossing separate", async()=>{
  const {referenceRows,summaryView,selectedLines,signed,lineIndex,point}=await view("section");
  const row=(error)=>({predictions:[{stripe:17,left_m:1}],
    associations:{reference:{median_error_m:error,pairs:[{stripe:17,error_m:error}]}}});
  const survey={rows:[row(.04),row(null),row(-1.53)],near_crossing:row(7.8),
    summary:{coverage:{reference:{supported:2}},common_stations:{reference:{requested:1}}}};
  const data={findings:{source:survey,held:survey}};
  const summary=summaryView(data,"reference");
  assert.equal(summary.worst,2);
  assert.equal(summary.matched,2);
  assert.deepEqual(summary.absent,[1]);
  assert.equal(summary.peak,1.53);
  assert.equal(referenceRows(data,3)[0],survey.near_crossing);
  const marks=selectedLines(referenceRows(data,1),"reference");
  assert.equal(lineIndex(marks,17),0);
  assert.equal(marks[0].pairs[1].error_m,null);
  assert.equal(signed(null),"缺测");
  assert.equal(signed(.0001),"左偏不足 0.001 m");
  assert.deepEqual(point([17,20,-2,3],2),[13,26]);
});

test("Aerial loader never draws a parent and its descendants at the same time",async()=>{
  const {photoPlan}=await view("stream");
  const cell=(key,level,children=[])=>({box:[[0,0],[6,5]],levels:[{key,level}],children});
  const survey={roots:["r"],nodes:{r:cell("r",10,["l","h"]),l:cell("l",11),h:cell("h",11)}};
  const v={raw:true,eye:[2,2],visible:()=>true,limits:[100,50,10],near:1};
  const select=keys=>photoPlan(survey,v,row=>keys.includes(row.key),()=>{}).map(r=>r.key);
  assert.deepEqual(select(["r","l"]),["r"]);
  assert.deepEqual(select(["r","l","h"]),["l","h"]);
  assert.deepEqual(select(["l"]),["l"]);
  assert.deepEqual(select([]),[]);
  const {glb}=await view("glb");
  assert.throws(()=>glb(new ArrayBuffer(12),{}));
});


test("A calibrated optical ray lands on the same pixel with a non-central principal point",async()=>{
  const {projection,rigid}=await view("pinhole");
  const k=[[608,0,368.8],[0,592,227.1],[0,0,1]];
  const p=projection(k,840,482);
  for(const [x,y,z] of [[-.38,.1,2],[.17,-.51,3],[18,11,84],[0,0,.39]]){
    const clip=[0,1,2,3].map(row=>[x,-y,-z,1].reduce((n,v,i)=>n+v*p[4*row+i],0));
    near((1+clip[0]/clip[3])*420,608*x/z+368.8,1.e-10);
    near((1-clip[1]/clip[3])*241,592*y/z+227.1,1.e-10);
  }
  assert.throws(()=>projection(k,0,168));
  assert.throws(()=>projection(k,840,482,.1,Infinity));
  assert.throws(()=>projection([[1,.1,0],k[1],k[2]],840,482));
  const pose=[[0,-1,0,23],[1,0,0,8],[0,0,1,.2],[0,0,0,1]];
  assert.equal(rigid(pose),true);
  pose[0][1]=1;
  assert.equal(rigid(pose),false);
  pose[0][1]=-.5;
  assert.equal(rigid(pose),false);
});

test("Street pixels may only be redrawn from the delivered exposure and its actors",async()=>{
  const {exposure}=await view("pinhole");
  const m=[[1,0,0,3],[0,1,0,8],[0,0,1,2],[0,0,0,1]];
  const world={id:"scene",version:"123"};
  const t={sequence:3,run_id:"run1",pose_time_s:.21};
  const c={...t,view:"chase",exposure_model:"midpoint_global",url:"raw.jpg",width:512,height:288,
    world_from_camera:m,world_from_ego:m,world_from_front_actor:m};
  const img={dataset:{srcUrl:c.url,run:t.run_id,time:".21",view:c.view},naturalWidth:512,naturalHeight:288};
  const wheels={...t,world_from_wheels:[m,m,m,m]};
  const s={observations:{camera:c},world_id:"scene",world_version:"123",run_id:t.run_id,display_frame:wheels};
  assert.equal(exposure(world,s,img).key,"run1/3");
  const bad=[
    {...s,run_id:"run2"},{...s,world_version:"other"},{...s,display_frame:null},
    {...s,display_frame:{...wheels,pose_time_s:.31}},
    {...s,display_frame:{...wheels,sequence:4}},
    {...s,display_frame:{...wheels,world_from_wheels:[m,m,m]}},
    {...s,observations:{camera:{...c,world_from_camera:[]}}},
    {...s,observations:{camera:{...c,exposure_model:"rolling"}}}
  ];
  for(const wrong of bad)assert.equal(exposure(world,wrong,img),null);
  assert.equal(exposure(world,s,{...img,naturalWidth:516}),null);
  assert.equal(exposure(world,s,{...img,dataset:{...img.dataset,srcUrl:"prev.jpg"}}),null);
  c.view=img.dataset.view="cockpit";
  delete s.display_frame;
  assert.equal(exposure(world,s,img).wheels,null);
  delete c.world_from_front_actor;
  c.world_from_actors={first:m,second:m};
  s.scenario="traffic";
  for(const ids of [[],["first","first"],["first","other"]])
    assert.equal(exposure(world,s,img,{actors:ids.map(id=>({id}))}),null);
  assert.equal(exposure(world,s,img,{actors:[{id:"second"},{id:"first"}]}).specs.length,2);
});

test("A visit locates the same elevation on the replay guide without becoming a postcard",async()=>{
  const {facadeKey,viewpoint,nearest}=await view("elevation-model");
  const {loadOptions}=await view("tracks");
  const items=[{id:"east-1",address:"A",station_m:10,visit:{lens:25}},
               {id:"east-2",address:"B",station_m:76,visit:{lens:20}}];
  const doc={plates:{one:{name:"One"}},elevations:{items},meta:{entry_m:20}};
  const shot=facadeKey(items[1]);
  const route={distance:90,timeAt:x=>x/2,event:()=>4};
  const tracks={traverse:{end:48},approach:{end:14}};
  const p=new URLSearchParams({shot});
  assert.equal(nearest(items,44).address,"B");
  assert.equal(viewpoint(doc,shot).pose.lens,20);
  assert.equal(viewpoint(doc,"one").name,"One");
  assert.equal(viewpoint(doc,"toString"),null);
  assert.equal(viewpoint({plates:{}},shot),null);
  assert.equal(loadOptions(p,doc,tracks,route).time,38);
  p.set("mode","pair");
  assert.equal(loadOptions(p,doc,tracks,route).shot,null);
  assert.equal(Object.keys(doc.plates).length,1);
});

test("Projection sampling retains lower-left edges, top-down pixels, scale and zoom bounds",async()=>{
  const {position,sampleBox,scaleTick}=await view("elevation-model");
  const grid={size:[4,2],spacing_m:.5,corner_m:[0,80,20],right:[0,-1,0],up:[0,0,1]};
  assert.deepEqual(position(grid,0,0),{x:0,y:0,local:[0,79.75,20.75]});
  assert.deepEqual(position(grid,.9,.9),{x:3,y:1,local:[0,78.25,20.25]});
  for(const [x,y]of [[1,0],[-1,0],[0,1],[0,-.01],[NaN,0]])assert.equal(position(grid,x,y),null);
  const first=sampleBox(7,10,200,400,grid,1,{u:0,v:1});
  assert.deepEqual(first,{left:7,top:160,width:200,height:100});
  const enlarged=sampleBox(7,10,200,400,grid,6,{u:0,v:1});
  assert.deepEqual(enlarged,{left:7,top:-190,width:1200,height:600});
  for(const w of [50,135,280,917,1867]){
    const tick=scaleTick(w,grid);
    near(tick.metres/tick.pixels,2/w);
  }
});

test("Compass bearings, shared display settings and source coordinates are distinct",async()=>{
  const {wrap,studioSun,radiance,direction,sunOptions,presets}=await view("daylight");
  const source={azimuth_from_east_deg:211,altitude_deg:33};
  assert.deepEqual(studioSun(source),{bearing:239,height:33,cloud:24});
  assert.deepEqual(sunOptions(new URLSearchParams("height=-1&cloud=119&bearing=not-a-number"),source),
                   {height:5,cloud:100,bearing:239});
  for(const degrees of [0,90,180,270,359]){
    const sun={bearing:degrees,height:45,cloud:0};
    const light=radiance(sun);
    const [x,y,z]=direction(sun);
    near(Math.hypot(x,y,z),1);
    near(z,Math.sqrt(.5));
    near(wrap(Math.atan2(y,x)*180/Math.PI),light.azimuth);
    assert.deepEqual(sunOptions(new URLSearchParams(sun),source),sun);
  }
  assert.ok(radiance(presets[1]).beam>radiance(presets[3]).beam);
  assert.equal(source.azimuth_from_east_deg,211);
});
test("Only an existing detail view can be restored from a street catalogue",async()=>{
  const {viewpoint,facadeKey}=await view("elevation-model");
  const row={id:"zero",visit:{lens:20},station_m:7,address:"A"};
  const doc={plates:{},elevations:{items:[row]}};
  assert.equal(viewpoint(doc,facadeKey(row,true)),null);
  row.framing={detail:{visit:{lens:33}}};
  assert.equal(viewpoint(doc,facadeKey(row,true)).pose.lens,33);
  assert.equal(viewpoint(doc,facadeKey(row)).pose.lens,20);
});

test("Wheel sections read signed vertical distances for one control tick, with missing surfaces",async()=>{
  const {hubFrame,hubLink,signedMillimetres}=await view("wheel-model");
  const order=["fl","fr","rl","rr"],rows=2;
  const track={rows,index:()=>[0,.05],at:t=>Object.fromEntries([
    ["station",t*10],...order.flatMap((_,i)=>[["w"+i+"x",i],["w"+i+"y",0],["w"+i+"z",1.34+t]])])};
  const data=new Float32Array(2*8).fill(1);
  data[9]=NaN;
  const result=hubFrame(track,{order,rows,radius_m:.343},data.buffer,1);
  assert.equal(result.station_m,.5);
  assert.equal(result.wheels[0].support.signed_m,null);
  assert.equal(signedMillimetres(result.wheels[0].asphalt.signed_m),"+47.0 mm");
  assert.equal(signedMillimetres(-.003),"-3.0 mm");
  assert.equal(signedMillimetres(null),"缺测");
  assert.throws(()=>hubFrame(track,{order,rows,radius_m:.343},data.buffer,2));
  assert.deepEqual(hubLink(new URLSearchParams("hub=1&sample=0"),2),{wheel:1,index:0});
  for(const q of ["hub=-1&sample=0","hub=3&sample=2","hub=3&sample=-1","hub=4&sample=1","hub=1",""]){
    assert.equal(hubLink(new URLSearchParams(q),2),null);
  }
});
