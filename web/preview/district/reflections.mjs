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
    local:{rwSurround:{value:null},rwSurroundPrev:{value:null},rwCentre:{value:new T.Vector3()},
      rwCentrePrev:{value:new T.Vector3()},rwReflect:{value:0},rwBlend:{value:1}},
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
    uniform samplerCube rwSurround,rwSurroundPrev;
    uniform vec3 rwCentre,rwCentrePrev;
    uniform float rwReflect,rwBlend;
    vec3 rwSampleProbe(samplerCube cube,vec3 pos,vec3 orig,vec3 R,out float metres){
      vec3 delta=pos-orig;
      metres=length(delta);
      float scale=clamp(metres*.61,24.,82.);
      return textureLod(cube,normalize(R+delta/max(scale,metres*1.18)),${lod.toFixed(2)}).rgb;
    }`,
    after:`
      if(rwReflect>0.){
        vec3 ray=normalize(rwP-cameraPosition);
        vec3 N=inverseTransformDirection(normal,viewMatrix);
        vec3 R=reflect(ray,N);
        float mCurr;
        vec3 local=rwSampleProbe(rwSurround,rwP,rwCentre,R,mCurr);
        float metres=mCurr;
        if(rwBlend<.999){
          float mPrev;
          vec3 prev=rwSampleProbe(rwSurroundPrev,rwP,rwCentrePrev,R,mPrev);
          local=mix(prev,local,rwBlend);
          metres=mix(mPrev,mCurr,rwBlend);
        }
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
          outgoingLight=mix(outgoingLight,reflection,weight*rwWater);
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
  const targets=[null,null,null];
  let mirror,basin,source,active=-1,prevIdx=-1,staging=0,face=0,light="",committed="",cycles=0;
  let latest=null,flat=false,settled=false,calm=false;
  let blendT=1,reflectFade=0,waterFade=0,lastTick=0;
  const size=192, BLEND_S=.45, FADE_S=.35, WATER_S=.25;
  const smooth=t=>{const x=Math.max(0,Math.min(1,t));return x*x*(3-2*x);};
  const nowS=()=>typeof performance!=="undefined"?performance.now()*.001:Date.now()*.001;
  const pickStaging=()=>{for(let i=0;i<3;i++)if(i!==active&&i!==prevIdx)return i;return 0;};
  function clear(){
    local.rwReflect.value=lake.rwWater.value=0;
    local.rwBlend.value=1;
    local.rwSurround.value=local.rwSurroundPrev.value=lake.rwPlanar.value=null;
    active=prevIdx=-1;staging=0;blendT=1;reflectFade=waterFade=0;lastTick=0;
    flat=calm=settled=false;
    committed=light="";
    face=0;
  }
  function close(){
    clear();mirror?.dispose();mirror=null;
    for(let i=0;i<targets.length;i++){targets[i]?.dispose();targets[i]=null;}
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
    const tNow=nowS();
    const dt=lastTick?Math.max(1/120,Math.min(.1,tNow-lastTick)):1/60;
    lastTick=tNow;
    if(face>0&&point.distanceToSquared(centre)>14*14)face=0;
    if(!ready)settled=calm=false;
    frame.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
    if(flat&&(!frame.equals(offline)||!ready))flat=false;
    if(committed&&active>=0){
      if(blendT<1){
        blendT=Math.min(1,blendT+dt/BLEND_S);
        if(blendT>=1)prevIdx=-1;
      }
      if(reflectFade<1)reflectFade=Math.min(1,reflectFade+dt/FADE_S);
      const dist=Math.sqrt(point.distanceToSquared(local.rwCentre.value));
      const distFade=1-smooth((dist-18)/18);
      local.rwReflect.value=smooth(reflectFade)*distFade;
      local.rwBlend.value=prevIdx>=0?smooth(blendT):1;
      local.rwSurround.value=targets[active]?.texture??null;
      local.rwSurroundPrev.value=prevIdx>=0?(targets[prevIdx]?.texture??local.rwSurround.value):local.rwSurround.value;
    }else{
      local.rwReflect.value=0;
      local.rwBlend.value=1;
    }
    const wantWater=Boolean(mirror&&basin&&(flat||basin.seen(camera))&&Math.abs(camera.position.z-(latest?.z??1e5))<1.6&&
      latest?.distanceToSquared(camera.position)<64&&lake.rwPlanar.value!==null);
    const wStep=dt/WATER_S;
    waterFade=wantWater?Math.min(1,waterFade+wStep):Math.max(0,waterFade-wStep);
    lake.rwWater.value=lake.rwPlanar.value?smooth(waterFade):0;
  }
  function finish(state,ready){
    if(!light)return null;
    const moving=!!state.playing;
    const close=committed&&active>=0&&local.rwCentre.value.distanceToSquared(point)<(moving?4.0**2:.0225);
    const fading=(committed&&active>=0&&(blendT<1||reflectFade<1))||(waterFade>0&&waterFade<1);
    const needLocal=face!==0||!close||(ready&&!settled);
    const needWater=!!basin&&(!flat||!mirror)&&basin.seen(camera);
    const summary={local:local.rwReflect.value>0,water:lake.rwWater.value>0,
      cycles,pending:fading,faces:0};
    if((!needLocal&&!needWater)||(!ready&&!moving)){
      if(summary.pending)invalidate();
      return summary;
    }
    const previous=renderer.getRenderTarget();
    const prevFace=renderer.getActiveCubeFace(),mip=renderer.getActiveMipmapLevel();
    const restore=renderer.shadowMap.needsUpdate;
    // Keep both active and prior cubemaps unbound while rendering into the third
    // staging slot so WebGL2 never sees a feedback loop during cross-fade.
    const priorCurr=local.rwSurround.value;
    const priorPrev=local.rwSurroundPrev.value;
    local.rwSurround.value=null;
    local.rwSurroundPrev.value=null;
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
          staging=pickStaging();
          centre.copy(point);
          calm=ready;
          orientation.position.copy(centre);
          orientation.updateMatrixWorld(true);
        }
        if(!targets[staging])targets[staging]=new T.WebGLCubeRenderTarget(size,{
          type:T.HalfFloatType,minFilter:T.LinearMipmapLinearFilter});
        const target=targets[staging];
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
          const hadActive=committed&&active>=0;
          if(hadActive){
            prevIdx=active;
            local.rwCentrePrev.value.copy(local.rwCentre.value);
            local.rwSurroundPrev.value=targets[prevIdx].texture;
            blendT=0;
            local.rwBlend.value=0;
          }else{
            prevIdx=-1;
            local.rwSurroundPrev.value=target.texture;
            blendT=1;
            local.rwBlend.value=1;
            reflectFade=moving?0:1;
          }
          active=staging;
          committed=light;
          local.rwCentre.value.copy(centre);
          local.rwSurround.value=target.texture;
          face=0;cycles++;
          staging=pickStaging();
        }
      }
    }finally{
      local.rwSurround.value??=priorCurr;
      local.rwSurroundPrev.value??=priorPrev;
      lake.rwPlanar.value=mirror?.texture??null;
      renderer.setRenderTarget(previous,prevFace,mip);
      renderer.shadowMap.needsUpdate=restore;
    }
    if(summary.pending)invalidate();
    return summary;
  }
  return {begin,finish,close};
}
