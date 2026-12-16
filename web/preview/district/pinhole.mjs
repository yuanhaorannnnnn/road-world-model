// Geometric contract shared by the screen and the pixel reprojection test.
// The optical basis is (right, down, forward); WebGL is (right, up, back).
export function projection(K,width,height,near=.17,far=35000) {
  if(!Array.isArray(K) || K.length!==3 || K.some(row=>!Array.isArray(row) ||
    row.length!==3 || !row.every(Number.isFinite)) || !Number.isInteger(width) || !Number.isInteger(height) ||
    width<=0 || height<=0 || K[0][0]<=0 || K[1][1]<=0 || K[0][1] || K[1][0] ||
    K[2][0] || K[2][1] || K[2][2]!==1 || !Number.isFinite(far) || !(near>0 && far>near))throw Error("相机标定缺失或不受支持。");
  return [
    2*K[0][0]/width,0,1-2*K[0][2]/width,0,
    0,2*K[1][1]/height,2*K[1][2]/height-1,0,
    0,0,-(far+near)/(far-near),-2*near*far/(far-near),
    0,0,-1,0,
  ];
}

export function rigid(rows) {
  if(!Array.isArray(rows) || rows.length!==4 || rows.some(r=>!Array.isArray(r) ||
     r.length!==4 || !r.every(Number.isFinite)) || rows[3].some((v,i)=>v!==(i===3?1:0)))return false;
  for(let r=0;r<3;r++)for(let c=0;c<=r;c++){
    const dot=rows[r][0]*rows[c][0]+rows[r][1]*rows[c][1]+rows[r][2]*rows[c][2];
    if(Math.abs(dot-(r===c?1:0))>.0001)return false;
  }
  const [[a,b,c],[d,e,f],[g,h,i]]=rows;
  return a*(e*i-h*f)+b*(g*f-i*d)+c*(d*h-e*g)>.999;
}

// No extrapolation from a newer state. Every solid belongs to this exposure.
export function exposure(world,snapshot,img,traffic){
  if(!world?.version || !world.id || !snapshot?.run_id || !img?.dataset)return null;
  const camera=snapshot.observations?.camera;
  const wheels=snapshot.display_frame;
  if(!camera?.url || !Number.isSafeInteger(camera.sequence) || camera.sequence<0 ||
      !Number.isFinite(camera.pose_time_s) || camera.pose_time_s<0 || !img.dataset.time ||
      !["cockpit","chase","elevated"].includes(camera.view) ||
      camera.run_id!==snapshot.run_id || world.version!==snapshot.world_version ||
      world.id!==snapshot.world_id || camera.exposure_model!=="midpoint_global" ||
      camera.view!==img.dataset.view || img.dataset.srcUrl!==camera.url ||
      camera.width!==img.naturalWidth || camera.height!==img.naturalHeight ||
      img.dataset.run!==snapshot.run_id || camera.pose_time_s!==Number(img.dataset.time) ||
      !rigid(camera.world_from_camera) || !rigid(camera.world_from_ego) ||
      (camera.world_from_front_actor!=null && !rigid(camera.world_from_front_actor)))return null;
  if(camera.view!=="cockpit" && (!wheels || wheels.sequence!==camera.sequence ||
      wheels.run_id!==camera.run_id || wheels.pose_time_s!==camera.pose_time_s ||
      !Array.isArray(wheels.world_from_wheels) || wheels.world_from_wheels.length!==4 ||
      !wheels.world_from_wheels.every(rigid)))return null;
  const participants=camera.world_from_actors??{};
  const specs=snapshot.scenario==="traffic"?traffic?.actors:[];
  if(!Array.isArray(specs) || Array.isArray(participants) || typeof participants!=="object" ||
      specs.length!==Object.keys(participants).length || new Set(specs.map(s=>s?.id)).size!==specs.length ||
      !specs.every(spec=>spec?.id && Object.hasOwn(participants,spec.id) && rigid(participants[spec.id])))return null;
  return {camera,specs,participants,
    wheels:camera.view==="cockpit"?null:wheels.world_from_wheels,
    key:camera.run_id+"/"+camera.sequence};
}
