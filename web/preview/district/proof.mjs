import { clamp } from "./tracks.mjs";
const {byId:$,text}=RW;
const fmt = x=>x.toLocaleString("zh-CN");
const metres=(v,decimals=3)=>Number.isFinite(v)?v.toFixed(decimals)+" m":"证据不足";
const time=v=>Number.isFinite(v)?v.toFixed(2)+" s":"未记录";
const ratio=record=>fmt(record.supported)+" / "+fmt(record.requested);

export function pairedEvidence(doc,route,tracks,shift,t) {
  const ref=tracks.approach.at(t), alternative=tracks.early_brake.at(t);
  const start=route.event("approach","cutin_trigger");
  const end=route.event("approach","cutin_complete");
  const command=route.event("early_brake","brake_command");
  const applied=route.event("early_brake","brake_applied");
  const a=route.crossing("approach",shift), b=route.crossing("early_brake",shift);
  const result=x=>!x || x.state==="insufficient"?"证据不足":x.state==="no_crossing"?"未越线":
    time(x.time_s)+(x.on_painted_stroke?" · 线段内":" · 虚线间隔内");
  const delta=a?.relative_to_linear_interpolation_m;
  return [
    ["切入触发 → 完成",time(start)+" → "+time(end)+" · 正常接近"],
    ["提前制动",time(command)+" 发出 → "+time(applied)+" 生效 · "+
      (route.event("early_brake","cutin_trigger")!=null?"已触发切入":"未触发切入")],
    [time(t)+" 中心距",metres(ref.gap,2)+" ／ "+metres(alternative.gap,2)],
    [time(t)+" 自车速度",ref.speed.toFixed(2)+" ／ "+alternative.speed.toFixed(2)+" m/s"],
    ["正常接近越线",result(a)],["提前制动越线",result(b)],
    ["横向差 · 正常接近",metres(delta,4)+(a?.bracket_m?" · 留出位置 "+a.bracket_m.join("、")+" m":"")],
  ];
}

function paintPlot(parent,checks,distance,jump) {
  const fig=text("figure"),canvas=text("canvas"),caption=text("figcaption");
  const opts=checks.filter(([,d])=>Number.isFinite(d));
  const max=Math.max(.0001,...opts.map(([,d])=>Math.abs(d)));
  const title="沿程标线偏差 · 向上为正，灰点表示没有观测。点选可定位。";
  canvas.width=1260;canvas.height=160;canvas.setAttribute("aria-label",title);
  canvas.style.cursor="crosshair";
  const g=canvas.getContext("2d");
  g.fillStyle="#f1f5fa";g.fillRect(0,0,1260,160);
  g.fillStyle="#b5c7d6";g.fillRect(0,80,1260,1.5);
  for (const [m,d] of checks) {
    const x=1250*m/distance+5;
    if (!Number.isFinite(d)){
      g.fillStyle="#8395ab";g.fillRect(x-2.8,77,5.6,6);
    } else {
      g.fillStyle=d>=0?"#1965d7":"#198272";
      g.fillRect(x-2.5,80,5,-Math.sign(d||1)*Math.max(3,68*Math.abs(d)/max));
    }
  }
  const find=e=>{
    const box=canvas.getBoundingClientRect(),m=clamp((e.clientX-box.left)/box.width,0,1)*distance;
    return checks.reduce((best,item)=>Math.abs(item[0]-m)<Math.abs(best[0]-m)?item:best);
  };
  canvas.onpointermove=e=>{
    const [station,d]=find(e);
    caption.textContent=fmt(station)+" m · "+(Number.isFinite(d)?metres(d,4):"没有足够的标线观测");
  };
  canvas.onpointerleave=()=>{caption.textContent=title;};
  canvas.onclick=e=>jump(find(e)[0]);
  caption.textContent=title;
  fig.append(canvas,caption);parent.append(fig);
}
export function proof(world,doc,route,tracks,controls) {
  const {meta,experiment,proof,summary}=doc;
  const {height,road,overhead,paint}=proof;
  const t=experiment.traverse;
  const dlg=$("sources"),root=$("facts");
  const metric=(parent,list)=>{
    const dl=text("dl");
    for(const [title,value]of list)dl.append(text("dt",title),text("dd",String(value)));
    parent.append(dl);
  };
  const section=(title,rows,note)=>{
    const s=text("section");
    s.append(text("h3",title));
    metric(s,rows);
    if(note)s.append(text("p",note));
    root.append(s);
    return s;
  };
  const actions=(p,items)=>{
    const div=text("div","","action-row");
    for(const [name,cb] of items){
      const a=text(typeof cb==="string"?"a":"button",name);
      if(typeof cb==="string")a.href=cb;
      else a.onclick=()=>{dlg.close();cb();};
      div.append(a);
    }
    p.append(div);
  };
  function compose(state,survey) {
    const pair=state.mode==="pair";
    const shift=pair?state.shift:0;
    const seconds=pair?state.time:route.event("approach","cutin_trigger")??0;
    const event=route.crossing("approach",shift);
    root.replaceChildren();
    const experimentSection=()=>{
      const label=shift>0?"分界线左移 1 m":shift<0?"分界线右移 1 m":"原位分界线";
      const box=section("切入对照 · "+label,pairedEvidence(doc,route,tracks,shift,seconds),
        "同刻数值依次为正常接近、提前制动。中心距沿导引线计算。事件按 "+
        Math.round(experiment.comparison.dt*1000)+" ms 物理步记录，显示帧间用插值。越线取邻车中心第一次从左侧跨过解释性分界线的时刻。");
      box.append(text("p","平移分界线仅用于事后错位检查，控制与轨迹固定。横向差相对同一张正射影像中两侧留出位置的线性插值，越线处没有独立现场量测。"));
      actions(box,[
        ["切入时刻",()=>controls.jumpEvent("approach",route.event("approach","cutin_trigger")??0,shift)],
        ["制动生效",()=>controls.jumpEvent("early_brake",route.event("early_brake","brake_applied")??0,shift)],
        ...(Number.isFinite(event?.time_s)?[["越线时刻",()=>controls.jumpEvent("approach",event.time_s,shift)]]:[]),
        ...(controls.inspect?[["核对原位越线处",()=>controls.inspect({focus:"crossing"})]]:[]),
      ]);
    };
    const full=()=>{
      const box=section("主线回放 · "+metres(survey,1),[
        ["道路轴线",metres(meta.survey_length_m,2)+" · "+doc.chapters.length+" 段"],
        ["平面行驶距离",metres(t.travelled_xy_m,2)+" · "+time(t.simulation_s)],
        ["末次采样",Number.isFinite(t.stopped_station_m-t.target_m)?
          (t.stopped_station_m>t.target_m?"越过目标 ":t.stopped_station_m<t.target_m?"距目标 ":"到达目标 ")+
          metres(Math.abs(t.stopped_station_m-t.target_m))+" · "+t.end_mps.toFixed(3)+" m/s":"终点数据不足"],
        ["闭环控制","PhysX · "+t.timing_ms.physics+" ms 物理步 · "+t.timing_ms.control+" ms 控制周期"],
        ["动作延迟",t.timing_ms.actuation+" ms · "+fmt(t.unexpected_actuation_samples)+" 个异常步"],
        ["重复遍历",fmt(t.physics_samples)+" 次物理采样与 "+fmt(t.decisions)+" 个决策时刻逐项一致"],
        ["车轮查询缺失",fmt(t.wheel_query_miss.length)+" 个区间"],
        ["相对导引线偏差","P95 "+metres(t.p95_abs_crosstrack_m)+" · 最大 "+metres(t.max_abs_crosstrack_m)],
      ],"控制器读车辆状态并跟踪解释性导引线。回放按控制周期抽取已有轨迹，未使用相机或激光完成驾驶。支路单独核对几何覆盖。");
      actions(box,[["全线起点",()=>controls.jump(0)],["偏差最大处",()=>controls.jump(route.surveyAt({station:t.worst_station_m}))],
        ["下载依据",()=>controls.download()]]);
    };
    if(pair){experimentSection();full();}else{full();experimentSection();}
    if(controls.wheels){
      const audit=proof.wheel_alignment, road=audit.displayed_asphalt, support=audit.physical_support;
      const p95=a=>a.supported?(a.p95_abs_m*1000).toFixed(1)+" mm":"缺测";
      const frame=section("车轮与路面",[
        ["显示路面",ratio(road)+" 次有投影 · 绝对高差 P95 为 "+p95(road)],
        ["物理接触面",ratio(support)+" 次有支撑 · 绝对高差 P95 为 "+p95(support)]
      ],"取每个控制时刻的四个轮心，减去标称半径后，与轮心正下方的两层路面分别比较。数值不代表轮胎形变或接地力。");
      actions(frame,[
        ...(!pair?[["核对当前帧",()=>controls.wheels.at(state.time)]]:[]),
        ...(road.worst?[["最大显示高差",()=>controls.wheels.jump("displayed_asphalt")]]:[]),
        ...(support.worst?[["最大接触面高差",()=>controls.wheels.jump("physical_support")]]:[]),
      ]);
    }
    if(controls.structures && doc.structures){
      const {items,source}=doc.structures;
      const old=items.filter(v=>v.registry?.status===1007);
      const zone=section("沿线建筑与年代",[
        ["建筑模型",fmt(items.length)+" 栋 · 匹配建筑登记 "+fmt(items.filter(v=>v.registry).length)+" 栋"],
        ["登记已拆",old.length+" 栋"],
        ["窗洞候选",fmt(items.reduce((n,v)=>n+v.opening_candidates,0))+" 处"],
        ...(items.some(v=>"inferred_recesses" in v)?
          [["其中模型内凹",fmt(items.reduce((n,v)=>n+(v.inferred_recesses??0),0))+" 处 · 深度为推断"]]:[]),
        ...(items.some(v=>v.continued_finish?.length)?
          [["饰面沿用同栋配色",fmt(items.reduce((n,v)=>n+(v.continued_finish?.length??0),0))+" 面 · 不计入核对立面"]]:[]),
      ],"街景融合了 2025 年航测与"+(source?" "+source.edition+" 的登记表。":"测绘外壳。")+
        "已拆建筑仍保留模型。窗洞为影像推断，登记层数可能包含阁楼或地下层。");
      actions(zone,[["逐栋查看",()=>controls.structures("all")],
        ...(old.length?[["查拆除记录",()=>controls.structures("retired")]]:[])]);
    }
    if(controls.roofs){
      const {highest,samples,multiple,observed}=controls.roofs.index;
      const sectionRoof=section("屋顶与上方遮挡",[
        ["自动剖面",fmt(doc.structures.items.length)+" 条 · 共 "+fmt(samples)+" 个采样点"],
        ["航测网格",fmt(observed)+" 点有交面 · 其中 "+fmt(multiple)+" 点有多层"],
        ...(highest?[["最大绝对高差",metres(Math.abs(highest.peak[1]),2)+" · 街景模型与航测最高面"]]:[]),
      ],"沿每栋建筑的长轴方向取剖面。高处的树冠、吊臂也会进入航测。附加剖面单独查看，不重复计数。");
      if(highest)actions(sectionRoof,[["查看最大高差",()=>controls.roofs.open(highest.id)]]);
    }
    if(controls.gauge){
      const {systems,overhead:power}=proof.railway;
      const rail=systems.VBZ;
      const board=section("轨道与架空线",[
        ["截面记录",fmt(proof.railway.rows)+" 个 · 含分块接缝"],
        ...(rail?.reference?[
          ["VBZ 线位单一匹配",fmt(rail.matched)+" / "+fmt(rail.rows)],
          ["多重交点 · 缺测",fmt(rail.ambiguous)+" · "+fmt(rail.unobserved)],
          ["最大中心差",metres(rail.reference.lateral_midpoint.max_abs_m)],
        ]:[]),
        ...(power?[["登记支撑杆",fmt(power.placed)+" 根 · "+fmt(power.registered_top.supported)+" 根有顶部高程"]]:[]),
      ],"模型按市政中心线生成，另用运营方图层核对。间距接近也可能整体错位。SBB 缺少对应的第二组钢轨资料。");
      actions(board,[["查看轨道截面",()=>controls.gauge.open("mid")]]);
    }
    if(proof.parking){
      const book=proof.parking;
      const {candidates,sites,stands,illustrative,skipped,skipped_bikes}=book.counts;
      const tyres=book.support.tyre_to_displayed_ground;
      const visits=Object.entries(doc.plates).filter(([,shot])=>Number.isInteger(shot.parking_id)&&shot.pose);
      visits.sort(([,a],[,b])=>Math.abs(a.station-survey)-Math.abs(b.station-survey));
      const omit=m=>fmt(Object.values(m).reduce((a,b)=>a+b,0));
      const board=section("路边停放 · 实景与推断",[
        ["核对的停车点",fmt(candidates)+" 处 · 其中 "+fmt(sites)+" 处放入模型"],
        ["街景示意",fmt(stands)+" 组车架 · "+fmt(illustrative)+" 辆自行车"],
        ["轮胎接地点",ratio(tyres)+" 个可查到显示路面"],
        ["保留空位",omit(skipped)+" 组车架、"+omit(skipped_bikes)+" 辆车未放置"],
      ],"市政数据提供停车点和容量。车架排布参照航拍，车型与占用情况为推断。地面支撑不足或空间有冲突时保留空位。此处只检查显示模型。");
      const save=()=>{
        const payload={world:world.id,version:world.version,reference:doc.reference,
          origin:doc.origin,parking:book,views:Object.fromEntries(visits),
          note:"Street scenery. No individual bicycle, parking occupancy or motion is observed."};
        RW.save(new Blob([JSON.stringify(payload,null,2)+"\n"],{type:"application/json"}),world.id+"-parking-"+world.version.slice(0,10)+".json");
      };
      const nearby=visits.find(([key])=>key!==state.shot);
      actions(board,[...(nearby?[["前往附近机位 · "+nearby[1].name,()=>controls.visit(nearby[0])]]:[]),["导出停放记录",save]]);
    }
    if(controls.walls){
      const rows=doc.elevations.items,low=controls.walls.weakest();
      const board=section("建筑立面",[
        ["同一取景范围",new Set(rows.map(r=>r.gid)).size+" 个建筑对象 · "+rows.length+" 个立面"],
        ["投影覆盖最少",low.address+" · "+(100*low.occupied/low.samples).toFixed(1)+"%"],
      ],"两侧共用参与建模的城市航测网格。正投影能帮助辨认遮挡和推断内容，不能作为独立测量。");
      actions(board,[["核对附近建筑",controls.compareWalls],
        ["查看缺测最多处",()=>controls.walls.open(low.station_m,low.id)]]);
    }
    if(controls.inspect&&proof.second_view){
      const audit=proof.second_view.held;
      const observed=audit.coverage.reference,common=audit.common_stations;
      const external=section("标线核验 · 另一次航摄",[
        ["2026 夏季影像",ratio(observed)+" 处有匹配 · "+fmt(observed.missing)+" 处缺测"],
        ["标线匹配",fmt(audit.matched_lines)+" / "+fmt(audit.reference_lines)+" 条"],
        ["截面绝对偏差","平均 "+metres(observed.mae_m)+" · 最大 "+metres(observed.max_abs_m)],
        ["三组共同位置",common.reference.supported+" 处 · 原位平均 "+metres(common.reference.mae_m)],
        ["平移后重新匹配","左 1 m 为 "+metres(common.left_shift.mae_m)+" · 右 1 m 为 "+metres(common.right_shift.mae_m)],
      ],"按 2025 年影像解释标线，固定方法后用 2026 年影像找反差峰。每次平移单独匹配，可能选中相邻标线。多期数据没有现场测量可作绝对基准。");
      actions(external,[["核对附近标线",()=>controls.inspect({station:survey})],
        ["查看最大偏差",()=>controls.inspect({focus:"worst"})]]);
    }
    const s=section("标线检查 · 同一正射影像留出",[
      ["有效位置",ratio(paint.reference)+" · 缺 "+fmt(paint.reference.missing)+" 处"],
      ["横向绝对偏差","平均 "+metres(paint.reference.mae_m,4)+" · 最大 "+metres(paint.reference.max_abs_m)],
      ["整体平移对照","左 1 m 后平均 "+metres(paint.left_shift.mae_m)+" · 右 1 m 后平均 "+metres(paint.right_shift.mae_m)],
    ],"检查位置没有参与局部拟合，仍共享同源底图和人工初值。树影、磨损与遮挡会影响判断。");
    const seek=m=>{dlg.close();controls.jump(m);};
    paintPlot(s,proof.checks,route.distance,seek);
    const worst=proof.checks.reduce((a,b)=>Math.abs(a[1]??0)>Math.abs(b[1]??0)?a:b);
    actions(s,[["查看 "+fmt(worst[0])+" m 处",()=>controls.jump(worst[0])]]);
    const band=height.centre_band_1m, base=height.all, overheadDrive=overhead.drive;
    section("激光高程与接触面",[
      ["导引线两侧 1 m 内",ratio(band)+" · 缺 "+fmt(band.missing)],
      ["带内绝对偏差","平均 "+metres(band.mae_m,4)+" · 最大 "+metres(band.max_abs_m)],
      ["全部留出点",ratio(base)+" · 最大偏差 "+metres(base.max_abs_m)],
      ["显示路面与接触面",ratio(road["0"])+" · 平均绝对差 "+metres(road["0"].mae_m,4)],
    ],"高程用同次航测中不同航带的留出点检查，无法推断绝对精度。显示路面与接触面共享输入，仅检查两者的一致性。");
    const model=summary.structures;
    const notes=section("实时画面与数据边界",[
      ["空间资料",meta.label],
      ["坐标系",doc.reference.horizontal+" · "+doc.reference.vertical+" · Z 向上"],
      ["建筑与树木",fmt(model.buildings)+" 栋建筑 · "+fmt(summary.trees)+" 株树木实例"],
      ["墙面外观",fmt(model.photographed)+" 栋有航测贴图 · "+fmt(model.openings)+" 处推断开口"],
      ["主线最高级航测网格",fmt(overheadDrive.locations-overheadDrive.missing)+" / "+fmt(overheadDrive.locations)+" 个点有垂直投影"],
      ["投影与接触面高差","绝对值 P95 "+metres(overheadDrive.photogrammetry_minus_ground.p95_abs_m,2)],
    ],"树冠、高架或停放车辆会遮挡路面。航测网格由多级细节流式加载，地面附近可见缺面与拉伸。重建街景含推断的门窗、设施、树形与光照。车辆是仿真叠加，静态装饰不参与物理碰撞。");
    notes.append(text("p","相机按场景表面生成模拟图像和深度。激光使用单独的稀疏测量面，没有回波不能推断空间为空。实时着色、离线 Cycles 与相机像素不同。"));
    if(controls.axis)actions(notes,[["在地图核对高度与缺测",()=>controls.axis.open(survey)]]);
    const branches=text("details");branches.append(text("summary","逐段查看几何覆盖"));
    metric(branches,proof.branches.map(row=>[row.name,fmt(row.mesh_hits)+" / "+fmt(row.count)+" 地面层 · "+(row.supplement_hits?fmt(row.supplement_hits)+" 处另层路面 · ":"")+
      fmt(row.photographic_hits)+" 航测 · "+fmt(row.support_hits)+" 接触"]));
    notes.append(branches);
    if(summary.transit){
      const station=text("details");
      const stops=Object.values(summary.transit);
      station.append(text("summary",stops.length+" 处车站的建模依据"));
      station.append(text("p","车站名称取自州交通站点名录，轮廓取自市政三维建筑。下表列出各构筑物平面中心到站点参考坐标的距离。一个站点可以服务多个站台，距离不能用作建模误差。"));
      metric(station,stops.map(stop=>[stop.name,stop.reference_offsets_m.map(d=>metres(d,1)).join(" · ")]));
      station.append(text("p","站台构件、玻璃雨棚、座椅和灯具根据公开资料推断。时刻牌与钟面仅作示意。"));
      notes.append(station);
    }
    if(summary.boundaries?.length){
      const solids=summary.boundaries.reduce((count,r)=>count+r.federal_solids,0);
      notes.append(text("p","市界外另有 "+solids+" 个联邦建筑模型。位置与外形取自 swissBUILDINGS3D，"+
        "门窗为推断。"+fmt(summary.canopy_candidates)+" 组树冠根据激光分布推断。边界外的延伸街景不增加可驾驶里程。"));
    }
    if(summary.regional_context){
      const context=summary.regional_context;
      notes.append(text("p","远景结合 "+fmt(context.overviews)+" 块正射影像概览、区域地形与 "+
        fmt(context.shapes)+" 处简化建筑。建筑平面用轮廓外接矩形近似，外观按屋顶颜色推断。"+
        "远景只提供空间参照，不参与接触、传感器或标线精度核验。"));
    }
    const credits=text("details");credits.append(text("summary","资料来源与署名"));
    credits.append(text("p","Stadt Zürich · Amtliche Vermessung、3D-Mesh 2025、建筑、树木、道路与市政设施。"+
      "©swisstopo · SWISSIMAGE、swissSURFACE3D、swissBUILDINGS3D、swissTLMRegio。材质与天空来自 Poly Haven（CC0）。"));
    if(summary.transit)credits.append(text("p","GIS-ZH · Haltestellen des öffentlichen Verkehrs（CC0）。构造参考 Stadt Zürich VBZ、Ganz Baukeramik、Ryf Partner 和 Hochparterre。"));
    if(proof.second_view)credits.append(text("p",proof.second_view.provider+" · "+proof.second_view.layer+" · "+proof.second_view.acquisition));
    const regional=proof.regional_attribution;
    if(regional)credits.append(text("p",regional.product+" "+regional.edition+" · "+regional.attribution));
    notes.append(credits);
    actions(notes,[["场景编排",RW.url(world.traffic?"/traffic.html":"/scenario-editor/",world)],
      ["几何检查",RW.url("/preview/",world)],["世界库",RW.url("/index.html",world)]]);
    const id=text("details");id.append(text("summary","世界与输入指纹 · SHA-256"));
    metric(id,[["本地世界",world.version],["生成轨迹的道路包",experiment.trial_version],
      ["来源清单",proof.source_inventory_sha256],["全线物理采样",t.physics_sha256],["切入对照",experiment.comparison.sha256],
      ...Object.entries(doc.bindings)]);
    notes.append(id);
  }
  return { open(state,m){
    controls.pause();
    compose(state,m);
    dlg.showModal();
    root.scrollTop=0;
  }};
}
