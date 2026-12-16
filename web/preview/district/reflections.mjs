import * as T from "three";

// Only static street objects participate. The optical trick never includes
// a replay overlay, a counterfactual vehicle, a cursor or the street labels.
const environment=4, dryLand=5;
export function inEnvironment(mesh){
  mesh.layers.enable(environment);
  if(mesh.name!=="Water")mesh.layers.enable(dryLand);
}

export function bindings(){
  return {
    local:{rwSurround:{value:null},rwCentre:{value:new T.Vector3()},rwReflect:{value:0}},
    lake:{rwPlanar:{value:null},rwMatrix:{value:new T.Matrix4()},rwPlane:{value:0},rwWater:{value:0}},
  };
}

// Blend a local image into the *specular* term. Keep diffuse, direct light,
// brake lights and the background illumination on rough surfaces. Use a
// sphere approximation for nearby parallax; the capture has no depth.
const weights={
  Glass:[.135,.76,.93,.76],Glazing:[.274,.59,.84,.54],Ripple:[.448,.451,.77,.69],
  SmokedGlass:[.193,.62,.63,.84],Enamel:[.104,.75,1.48,.85],
  Milled:[.32,.57,1.67,.38],Alloy:[.29,.65,2.54,.51],
};
export function specular(name,uniforms){
  if(!uniforms||!Object.hasOwn(weights,name))return;
  const [normal,grazing,lod,keep]=weights[name];
  return {uniforms,preamble:`
    uniform samplerCube rwSurround;
    uniform vec3 rwCentre;
    uniform float rwReflect;`,
    after:`
      if(rwReflect>0.){
        vec3 ray=normalize(rwP-cameraPosition);
        vec3 N=inverseTransformDirection(normal,viewMatrix);
        vec3 R=reflect(ray,N);
        vec3 delta=rwP-rwCentre;
        float metres=length(delta);
        float scale=clamp(metres*.61,24.,82.);
        vec3 direction=normalize(R+delta/max(scale,metres*1.18));
        vec3 local=textureLod(rwSurround,direction,${lod.toFixed(2)}).rgb;
        float fresnel=pow(1.-clamp(dot(-ray,N),0.,1.),4.);
        float factor=rwReflect*(1.-smoothstep(57.,148.,metres));
        vec3 surface=max(vec3(0.),outgoingLight-reflectedLight.indirectSpecular*${keep.toFixed(2)});
        float spec=${normal.toFixed(3)}+${grazing.toFixed(3)}*fresnel;
        vec3 target=surface*(1.-spec*.79)+min(local,vec3(4.7))*spec;
        outgoingLight=mix(outgoingLight,target,factor);
      }`};
}

export function planar(uniforms){
  return {uniforms,preamble:`
    uniform sampler2D rwPlanar;
    uniform mat4 rwMatrix;
    uniform float rwPlane,rwWater;`,
    after:`
      if(rwWater>0. && abs(rwP.z-rwPlane)<.027){
        vec4 clip=rwMatrix*vec4(rwP,1.);
        if(clip.w>.01){
          vec2 uv=clip.xy/clip.w*.5+.5;
          vec3 I=normalize(rwP-cameraPosition);
          vec3 slope=inverseTransformDirection(normal,viewMatrix);
          vec3 wobble=reflect(I,slope)-reflect(I,vec3(0.,0.,1.));
          vec2 offset=(rwMatrix*vec4(wobble,0.)).xy*.16;
          uv+=offset*(1.-.65*smoothstep(25.,147.,clip.w));
          vec2 border=min(uv,1.-uv);
          float weight=smoothstep(0.,.059,min(border.x,border.y));
          vec3 local=texture2D(rwPlanar,clamp(uv,.001,.999)).rgb;
          float fresnel=pow(1.-clamp(dot(-I,slope),0.,1.),4.);
          float k=.176+.774*fresnel;
          vec3 body=outgoingLight-reflectedLight.indirectSpecular*.91;
          vec3 reflection=mix(max(body,vec3(.0)),min(local,vec3(5.)),k);
          outgoingLight=mix(outgoingLight,reflection,weight);
        }
      }`};
}

// Reflect a Z-up camera across the surveyed lake. Clip what is below its
// modelled surface, including underwater triangles behind a quay wall.
// The off-axis projection remains valid for a shifted comparison viewport.
export function lakeView(camera,level,virtual,matrix){
  if(camera.position.z-level<=.055)return false;
  const direction=camera.getWorldDirection(new T.Vector3());
  const normal=new T.Vector3(0,0,1);
  virtual.position.copy(camera.position);
  virtual.position.z=level*2-camera.position.z;
  virtual.up.set(0,1,0).applyQuaternion(camera.quaternion).reflect(normal);
  virtual.lookAt(direction.reflect(normal).add(virtual.position));
  virtual.updateMatrixWorld();
  const projection=virtual.projectionMatrix.copy(camera.projectionMatrix);
  // Reflection reverses the horizontal camera axis. A shifted principal
  // point must be reflected too, or one edge loses reflected coverage.
  projection.elements[8]*=-1;
  matrix.multiplyMatrices(projection,virtual.matrixWorldInverse);
  const plane=new T.Plane(normal,-level+.015).applyMatrix4(virtual.matrixWorldInverse);
  const n=plane.normal;
  const clip=new T.Vector4(n.x,n.y,n.z,plane.constant);
  // Oblique near-plane clipping, Eric Lengyel. Use the actual inverse
  // projection to keep this independent of near, far, FOV and viewport.
  const corner=new T.Vector4(Math.sign(n.x),Math.sign(n.y),1,1)
    .applyMatrix4(virtual.projectionMatrixInverse.copy(projection).invert());
  const denom=clip.dot(corner);
  if(denom<1e-5)return false;
  clip.multiplyScalar(2/denom);
  const e=projection.elements;
  e[2]=clip.x;e[6]=clip.y;e[10]=clip.z+1;e[14]=clip.w;
  virtual.projectionMatrixInverse.copy(projection).invert();
  return true;
}

// A constant level is defined only for a flat water mesh. Plazas, swimming
// pools and other local bodies of water can retain separate elevations.
function lakeSamples(mesh){
  if(!mesh)return;
  const p=mesh.geometry.getAttribute("position");
  const level=p.getZ(0);
  const cells=new Map(),step=16;
  for(let j=0;j<p.count;j++){
    if(Math.abs(p.getZ(j)-level)>.01)return;
    const x=p.getX(j),y=p.getY(j);
    cells.set(Math.round(x/step)*100000+Math.round(y/step),new T.Vector3(x,y,level));
  }
  const points=[...cells.values()];
  const matrix=new T.Matrix4(),clip=new T.Vector3();
  function seen(camera){
    const p=camera.position;
    const limit=(190+Math.min(160,Math.abs(p.z-level)))**2;
    if(p.z<level+.055)return false;
    matrix.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
    for(const q of points){
      if(q.distanceToSquared(p)>limit)continue;
      clip.copy(q).applyMatrix4(matrix);
      if(clip.z<1&&clip.z>0&&Math.abs(clip.x)<1.16&&Math.abs(clip.y)<1.22)return true;
    }
    return false;
  }
  return {seen,level};
}

export function surrounding(renderer,scene,camera,uniforms,invalidate){
  const {local,lake}=uniforms;
  const virtual=new T.PerspectiveCamera();
  virtual.layers.set(dryLand);
  const orientation=new T.CubeCamera(.26,21800,null);
  orientation.layers.set(environment);
  orientation.coordinateSystem=T.WebGLCoordinateSystem;
  orientation.updateCoordinateSystem();
  const point=new T.Vector3(),centre=new T.Vector3();
  const frame=new T.Matrix4(),offline=new T.Matrix4();
  const targets=[];
  let mirror,basin,source,current=0,face=0,light="",committed="",cycles=0;
  let latest=null,flat=false,settled=false,calm=false;
  const size=192;
  function clear(){
    local.rwReflect.value=lake.rwWater.value=0;
    local.rwSurround.value=lake.rwPlanar.value=null;
    flat=calm=settled=false;
    committed=light="";
    face=0;
  }
  function close(){
    clear();mirror?.dispose();mirror=null;
    targets.splice(0).forEach(t=>t.dispose());
    basin=source=latest=null;
  }
  function begin(state,pose,ready,water){
    const able=state.reflections&&state.version==="street";
    if(!able){clear();return;}
    const d=state.daylight, preset=[d.bearing,d.height,d.cloud].join("/");
    if(light!==preset){
      clear();
      light=preset;
    }
    if(source!==water){
      source=water;
      basin=lakeSamples(water);
      flat=false;
    }
    // The car is the local reference even in a tight wheel view. On
    // visits, use the viewer's location instead of the off-screen car.
    if(state.shot||state.lens==="orbit")point.copy(camera.position);
    else point.set(pose.x,pose.y,pose.z+.94);
    if(face>0&&point.distanceToSquared(centre)>14*14)face=0;
    if(committed&&point.distanceToSquared(local.rwCentre.value)>20*20)committed="";
    if(!ready)settled=calm=false;
    frame.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
    if(flat&&(!frame.equals(offline)||!ready))flat=false;
    local.rwReflect.value=committed?1:0;
    lake.rwWater.value=Number(!!mirror&&!!basin&&(flat||basin.seen(camera))&&Math.abs(camera.position.z-(latest?.z??1e5))<1.6&&
      latest?.distanceToSquared(camera.position)<36&&lake.rwPlanar.value!==null);
  }
  function finish(state,ready){
    if(!light)return null;
    const moving=!!state.playing;
    const close=committed&&local.rwCentre.value.distanceToSquared(point)<(moving?5.4**2:.0225);
    const needLocal=face!==0||!close||(ready&&!settled);
    const needWater=!!basin&&(!flat||!mirror)&&basin.seen(camera);
    const summary={local:!!local.rwReflect.value,water:!!lake.rwWater.value,
      cycles,pending:false,faces:0};
    if((!needLocal&&!needWater)||(!ready&&!moving))return summary;
    const previous=renderer.getRenderTarget();
    const prevFace=renderer.getActiveCubeFace(),mip=renderer.getActiveMipmapLevel();
    const restore=renderer.shadowMap.needsUpdate;
    // Keep a complete, stable six-face image while rendering its successor.
    // No dynamic sampler is ever bound to the active colour attachment.
    const prior=local.rwSurround.value;
    local.rwSurround.value=null;
    local.rwReflect.value=0;
    lake.rwWater.value=0;
    lake.rwPlanar.value=null;
    try{
      renderer.shadowMap.needsUpdate=false;
      if(needWater&&lakeView(camera,basin.level,virtual,lake.rwMatrix.value)){
        const w=Math.min(896,Math.max(384,renderer.domElement.width>>1));
        const h=Math.round(w/camera.aspect);
        if(!mirror)mirror=new T.WebGLRenderTarget(w,h,{type:T.HalfFloatType});
        mirror.setSize(w,h);
        renderer.setRenderTarget(mirror);
        renderer.render(scene,virtual);
        lake.rwPlane.value=basin.level;
        offline.copy(frame);
        latest=camera.position.clone();
        flat=true;
        summary.pending=true;
      }
      if(needLocal){
        if(face===0){
          centre.copy(point);
          calm=ready;
          orientation.position.copy(centre);
          orientation.updateMatrixWorld(true);
        }
        if(!targets[current])targets[current]=new T.WebGLCubeRenderTarget(size,{
          type:T.HalfFloatType,minFilter:T.LinearMipmapLinearFilter});
        const target=targets[current];
        const count=moving?1:2;
        for(let i=0;i<count&&face<6;i++){
          target.texture.generateMipmaps=face===5;
          renderer.setRenderTarget(target,face);
          renderer.render(scene,orientation.children[face++]);
          summary.faces++;
        }
        summary.pending=true;
        if(face===6){
          settled=calm&&ready;
          committed=light;
          local.rwCentre.value.copy(centre);
          local.rwSurround.value=target.texture;
          face=0;cycles++;
          current^=1;
        }
      }
    }finally{
      local.rwSurround.value??=prior;
      lake.rwPlanar.value=mirror?.texture??null;
      renderer.setRenderTarget(previous,prevFace,mip);
      renderer.shadowMap.needsUpdate=restore;
    }
    if(summary.pending)invalidate();
    return summary;
  }
  return {begin,finish,close};
}
