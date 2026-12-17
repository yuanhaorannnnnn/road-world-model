import * as T from "three";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import {aggregate,drive,walk,stripe,bark,leaves,surfaces} from "./surfacing.mjs";
import { planar,specular } from "./reflections.mjs";
import { glb } from "./glb.mjs";

const palette={
  Asphalt:["asphalt",7.3,7.3,[.86,.89,1]],
  Grass:["grass",4.65,4.65,[.56,1.12,1.87]],
  Timber:["wood",1.72,1.72,[1,.96,.91]],
  Bark:["bark",1.38,2.56,[.96,.97,1]],
};
const photo=new Set(["Aerial","Backdrop","Capture","WaterCapture","Transient"]);
const stone=new Set(["Sidewalk","Stone","Paving","Wall","Tile","Gravel","Mulch","Paint","Trim"]);
const noise=`
float rwHash(vec2 p) {
    vec3 v = fract(vec3(p.xyx)*vec3(.1031,.11369,.13787));
    v += dot(v,v.yzx+19.19);
    return fract((v.x+v.y)*v.z);
}
float rwNoise(vec2 p){
    vec2 ip=floor(p), f=fract(p);
    f=f*f*(3.-2.*f);
    return mix(mix(rwHash(ip),rwHash(ip+vec2(1,0)),f.x),
               mix(rwHash(ip+vec2(0,1)),rwHash(ip+vec2(1,1)),f.x),f.y);
}
`;
export function adjust(mat,key,{color="",normal="",after="",preamble="",uniforms={}}){
  mat.customProgramCacheKey=()=>key;
  mat.onBeforeCompile=shader=>{
    Object.assign(shader.uniforms,uniforms);
    shader.vertexShader="varying vec3 rwP;\n"+shader.vertexShader.replace(
      "#include <project_vertex>", `#include <project_vertex>
        vec4 rwVertex=vec4(transformed,1.);
        #ifdef USE_INSTANCING
          rwVertex=instanceMatrix*rwVertex;
        #endif
        rwP=(modelMatrix*rwVertex).xyz;`);
    shader.fragmentShader="varying vec3 rwP;\n"+noise+preamble+"\n"+shader.fragmentShader
      .replace("#include <color_fragment>", "#include <color_fragment>\n"+color)
      .replace("#include <normal_fragment_maps>", "#include <normal_fragment_maps>\n"+normal)
      .replace("#include <opaque_fragment>", after+"\n#include <opaque_fragment>");
  };
}
// Half-bin centres make 0 and 1 exact. Both sides of a cut use the same
// threshold, including equality, irrespective of draw order or depth.
const bayer=`
float rwThreshold(){
  const int ranks[16]=int[16](0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5);
  ivec2 pixel=ivec2(gl_FragCoord.xy)&3;
  return (float(ranks[pixel.y*4+pixel.x])+.5)/16.;
}
`;

export function districtSurface(mat,near,half,tree,building){
  if(!mat.isMeshStandardMaterial)return;
  const compile=mat.onBeforeCompile, key=mat.customProgramCacheKey();
  // Apply only to the directional shadow term, before direct lighting.
  // View-space radius also protects high walls from the light-box edge.
  const lights=T.ShaderChunk.lights_fragment_begin.replace("directionalLightShadow.shadowIntensity",
    `directionalLightShadow.shadowIntensity*(1.-smoothstep(${half-26}.,${half-6}.,length(vViewPosition)))`);
  mat.customProgramCacheKey=()=>[key,half,near,tree,building].join("/");
  mat.onBeforeCompile=shader=>{
    compile.call(mat,shader);
    shader.fragmentShader=shader.fragmentShader.replace("#include <lights_fragment_begin>",lights);
    if(tree){
      // USE_INSTANCING is vertex-only in Three. Scope both stages to
      // catalogue tree assets, not to non-instanced Foliage in other tiles.
      shader.vertexShader=`attribute float aLodFade;
        flat varying float vLodFade;
      `+shader.vertexShader.replace("#include <project_vertex>",`#include <project_vertex>
        vLodFade=aLodFade;`);
      shader.fragmentShader=bayer+"flat varying float vLodFade;\n"+
        shader.fragmentShader.replace("#include <opaque_fragment>",`
          bool keep=rwThreshold()<abs(vLodFade);
          if(keep==(vLodFade<0.))discard;
          #include <opaque_fragment>`);
    }else if(building){
      shader.fragmentShader=bayer+shader.fragmentShader.replace("#include <opaque_fragment>",`
        float rangeXY=length((vViewPosition*mat3(viewMatrix)).xy);
        if(rwThreshold()>=1.-smoothstep(${near}.,${near+48}.,rangeXY))discard;
        #include <opaque_fragment>`);
    }
  };
}

const aerialTint=`
    float rwY=dot(diffuseColor.rgb,vec3(.2126,.7152,.0722));
    diffuseColor.rgb=mix(vec3(rwY),diffuseColor.rgb,.72)*.82;
    float rwFog=smoothstep(36.,1610.,distance(cameraPosition,rwP));
    diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.53,.631,.743),.049+.44*rwFog);`;
const slope=`
    vec2 p=rwP.xy*vec2(.86,3.6);
    float rwFar=smoothstep(90.,660.,distance(cameraPosition.xy,rwP.xy));
    vec2 rwWave=vec2(rwNoise(p),rwNoise(p.yx+3.27))-.5;
    rwWave+= (vec2(rwNoise(p*4.85),rwNoise(p.yx*4.25))-.5) * (.52-rwFar*.42);
    rwWave+= (vec2(rwNoise(p*.19),rwNoise(p.yx*.19))-.5) * .35;
    vec3 rwN=normalize(vec3(rwWave*vec2(.109,.172)*(1.-.68*rwFar),1.));
    normal=normalize((viewMatrix*vec4(rwN,0.)).xyz);`;
const varied=`
    vec2 rwUV=rwP.xy+rwP.z*vec2(.71,.39);
    float rwMacro=.5*rwNoise(rwUV*.22)+.3*rwNoise(rwUV*1.19)+.2*rwNoise(rwUV*4.83);
    float rwFine=(rwNoise(rwUV*64.)-.5)*(1.-smoothstep(.0025,.012,length(fwidth(rwUV))));
    diffuseColor.rgb*=.61+.66*rwMacro+.29*rwFine;`;
// Ambient contact is evaluated on the real receiving surface so it
// follows banked roads, grade changes, rail inlays and painted crossings.
const groundShade=`
uniform vec3 rwEgo;
uniform vec3 rwActor;
uniform vec4 rwHeading;
float rwContact(vec3 p,vec2 heading){
  if(abs(p.z)>1.65 || max(abs(p.x),abs(p.y))>3.86) return 1.;
  vec2 q=vec2(dot(p.xy,heading),dot(p.xy,vec2(-heading.y,heading.x)));
  vec2 outside=max(abs(q)-vec2(1.54,.52),0.);
  float body=exp(-2.45*dot(outside,outside));
  float sides=abs(q.y)-.784;
  float axles=abs(q.x+.16)-1.43;
  float contact=exp(-12.*axles*axles-34.*sides*sides);
  float fade=smoothstep(.03,.29,-p.z)*(1.-smoothstep(.78,1.56,-p.z));
  return 1.-fade*min(.94,.68*body+.59*contact);
}
`;
const receive=`
  outgoingLight*=rwContact(rwP-rwEgo,rwHeading.xy)*rwContact(rwP-rwActor,rwHeading.zw);
`;
function undercarriage(){
  const rwEgo={value:new T.Vector3()},rwActor={value:new T.Vector3()},rwHeading={value:new T.Vector4()};
  const heading=(p,k)=>[1.-2.*(p[k+"y"]**2+p[k+"z"]**2),2.*(p[k+"x"]*p[k+"y"]+p[k+"w"]*p[k+"z"])];
  function update(p,state){
    const actor=state.mode==="pair";
    if(!state.shot)rwEgo.value.set(p.x,p.y,p.z);
    else rwEgo.value.set(0,0,-1e4);
    if(actor)rwActor.value.set(p.ox,p.oy,p.oz);
    else rwActor.value.set(0,0,-1e4);
    rwHeading.value.set(...heading(p,"q"),...(actor?heading(p,"oq"):[1,0]));
  }
  return {uniforms:{rwEgo,rwActor,rwHeading},update};
}
const meadow=`
    float rwDry=rwNoise(rwP.xy*.142)*.7+rwNoise(rwP.xy*.57)*.3;
    float rwFibre=rwNoise(rwP.xy*21.5)-.5;
    float rwBlade=dot(diffuseColor.rgb,vec3(.43,.55,.02));
    vec3 rwMeadow=mix(vec3(.38,.756,.24),vec3(.825,.962,.36),smoothstep(.24,.82,rwDry));
    diffuseColor.rgb=rwBlade*rwMeadow*(1.+.51*rwFibre*(1.-smoothstep(.004,.027,length(fwidth(rwP.xy)))));
`;
const patch=`
    vec2 rwAlt=mat2(.817,.576,-.576,.817)*p/4.83;
    vec3 rwStone=texture2D(rwMix,rwAlt).rgb;
    float rwL=dot(rwStone,vec3(.362,.488,.15));
    vec3 rwBase=mix(rwStone*vec3(1.47,2.21,3.59),vec3(rwL*1.99),.71);
    float rwWear=smoothstep(.36,.775,rwNoise(p*.087)*.7+rwNoise(p*.39)*.3);
    diffuseColor.rgb=mix(diffuseColor.rgb,rwBase,clamp(.872-rwWear*.71,.1,.98));
`;
const asphalt=`
    vec2 p=rwP.xy;
    float rwWeather=rwNoise(p*.13)*.61+rwNoise(p*.44)*.27+rwNoise(p*3.5)*.12;
    diffuseColor.rgb*=mix(vec3(.57,.58,.61),vec3(1.25,1.27,1.28),smoothstep(.13,.84,rwWeather));`;

function material(part,images,tiles,raw,near,shade,air,optics,finish) {
  const m=part.mat,key=m.name,pbr=m.pbrMetallicRoughness;
  const map=images.get(part.image) || null;
  const params={
    side:m.doubleSided ? T.DoubleSide:T.FrontSide,
    map,color:new T.Color().fromArray(pbr.baseColorFactor??[1,1,1]),
    vertexColors:!!part.tint,
  };
  if (photo.has(key)) {
    const out=new T.MeshBasicMaterial({...params,fog:false,toneMapped:!raw});
    if(!raw){
      const cutoff=key==="Capture";
      adjust(out,"aerial"+cutoff+near,{preamble:cutoff?bayer:"",color:(cutoff?`
        if(rwThreshold()<1.-smoothstep(${near}.,${near+48}.,distance(rwP.xy,cameraPosition.xy)))discard;
      `:"")+aerialTint});
    }
    return out;
  }
  if(key==="Relief" || key==="Basin" || key==="Horizon") {
    const out=new T.MeshBasicMaterial({...params,fog:false});
    adjust(out,"relief"+key,{uniforms:{rwAir:air.tint,rwExtinction:air.density,rwSunDir:air.sun,rwBeam:air.beam},
      preamble:"uniform vec3 rwAir,rwSunDir;uniform float rwExtinction,rwBeam;",
      color:`
      float metres=distance(rwP,cameraPosition);
      float transmission=exp(-rwExtinction*metres);
      float glare=pow(max(0.,dot(normalize(rwP-cameraPosition),rwSunDir)),6.);
      vec3 veil=rwAir+vec3(.057,.039,.021)*glare*rwBeam;
      diffuseColor.rgb=mix(veil,diffuseColor.rgb*${key==="Basin"?"vec3(1.40,1.44,1.46)":"1.0"}*(.84+.049*rwBeam),transmission);`});
    return out;
  }
  Object.assign(params,{metalness:pbr.metallicFactor,roughness:pbr.roughnessFactor,
    alphaTest:m.alphaMode==="MASK"?m.alphaCutoff:0,flatShading:!part.normal});
  if(finish && !map){
    const [slot,,,tint]=finish;
    Object.assign(params,{map:tiles[slot+"_diff"],normalMap:tiles[slot+"_nor_gl"],
          roughnessMap:tiles[slot+"_rough"],normalScale:new T.Vector2(.59,.59),
          color:new T.Color().fromArray(tint),vertexColors:false,roughness:1.06});
  }
  const mat=new T.MeshStandardMaterial(params);
  mat.name=key;
  if(finish&&finish===surfaces[key]){
    if(key==="Asphalt"){
      adjust(mat,"street surfacing",{color:drive,after:receive,preamble:aggregate+groundShade,
        uniforms:{...shade.uniforms,rwWeathered:{value:tiles.asphalt_diff},rwRepaired:{value:tiles.worn_diff}}});
      mat.normalScale.setScalar(.53);
      mat.roughness=.93;
    }else{
      adjust(mat,"pedestrian",{color:walk,after:receive,preamble:groundShade,uniforms:shade.uniforms});
      mat.normalScale.setScalar(finish[0]==="ballast"?.98:.463);
    }
    return mat;
  }
  switch(key){
    case "Asphalt":{
      const worn=tiles.worn_diff;
      const source=worn?asphalt.replace("float rwWeather=",patch+"float rwWeather="):asphalt;
      const uniforms=worn?{...shade.uniforms,rwMix:{value:worn}}:shade.uniforms;
      adjust(mat,"asphalt"+!!worn,{color:source,after:receive,
        preamble:groundShade+(worn?"uniform sampler2D rwMix;":""),uniforms});
      break;
    }
    case "Bark":
      mat.normalMap=null;mat.roughnessMap=null;mat.roughness=.84;
      adjust(mat,"bark",{color:bark});
      break;
    case "Paint":
      adjust(mat,"marking",{color:stripe,after:receive,preamble:groundShade,uniforms:shade.uniforms});
      break;
    case "Grass":
      adjust(mat,"meadow",{color:meadow,after:receive,preamble:groundShade,uniforms:shade.uniforms});
      break;
    case "Water":
      mat.color.setRGB(.25,.51,.45);
      mat.roughness=.104;
      mat.metalness=.2;
      adjust(mat,"water",{normal:slope,...optics?planar(optics.lake):{}});
      break;
    case "Foliage":
      mat.alphaToCoverage=true;
      mat.alphaTest=Math.max(.24,mat.alphaTest-.14);
      adjust(mat,"foliage",{after:leaves,preamble:"uniform vec3 rwSunDir;uniform float rwBeam;",
        uniforms:{rwSunDir:air.sun,rwBeam:air.beam}});
      break;
    case "Ripple":
    case "Glazing":
      mat.transparent=true;
      mat.opacity=pbr.baseColorFactor[3];
      mat.depthWrite=false;
      mat.forceSinglePass=true;
      break;
    case "Glass":
      mat.roughness=.09;
      mat.metalness=.41;
      break;
    case "Lamp":
    case "Letter":
      mat.emissive.setRGB(.082,.082,.068);
      break;
    default:
      if(stone.has(key)) {
        if(["Sidewalk","Paving"].includes(key))mat.color.setRGB(.8,.81,.846);
        if(["Sidewalk","Paving","Gravel"].includes(key)){
          adjust(mat,"receivers",{color:varied,after:receive,preamble:groundShade,uniforms:shade.uniforms});
        }else adjust(mat,"stone",{color:varied});
      }
  }
  const local=specular(key,optics?.local);
  if(local)adjust(mat,"architectural "+key,local);
  return mat;
}
export async function bitmap(blob,aniso=4,color=true,repeat=false){
  const data=await createImageBitmap(blob,{premultiplyAlpha:"none",colorSpaceConversion:"none"});
  const t=new T.Texture(data);
  t.flipY=false;
  t.anisotropy=aniso;
  if(color)t.colorSpace=T.SRGBColorSpace;
  if(repeat)t.wrapS=t.wrapT=T.RepeatWrapping;
  t.needsUpdate=true;
  return t;
}
function hdr(buffer) {
  const {data,width,height,type}=new HDRLoader().setDataType(T.FloatType).parse(buffer);
  // The sun is represented by the shadow-casting directional source. Limit
  // its baked hotspot in the diffuse environment, as in the Cycles rig.
  const half=new Uint16Array(data.length);
  for(let i=0;i<data.length;i++)half[i]=T.DataUtils.toHalfFloat(Math.min(3.1,data[i]));
  const tex=new T.DataTexture(half,width,height,T.RGBAFormat,T.HalfFloatType);
  tex.mapping=T.EquirectangularReflectionMapping;
  tex.colorSpace=T.LinearSRGBColorSpace;
  tex.minFilter=tex.magFilter=T.LinearFilter;
  tex.flipY=true;
  tex.needsUpdate=true;
  return tex;
}
function freeTexture(t){
  t.dispose();
  t.image?.close?.();
}

export async function library(reader,doc,signal,near,aniso,optics,half) {
  const tiles={},shade=undercarriage();
  const trees=new Set(Object.values(doc.trees).flat());
  const isolated=new Map(doc.structures?.items.filter(v=>v.whole).map(v=>[v.block,v.id])??[]);
  const air={tint:{value:new T.Vector3()},density:{value:0},sun:{value:new T.Vector3()},beam:{value:0}};
  const names=["sky",...Object.values(palette).flatMap(([k]) =>
    ["_diff","_rough","_nor_gl"].map(ext=>k+ext))];
  if(doc.textures.worn_diff)names.push("worn_diff");
  const skies=new Set(["sky","fair","scattered"]);
  for(const key of ["fair","scattered"])if(doc.textures[key])names.push(key);
  const paved=doc.textures.worn_diff&&["fine","paver"].every(tag=>
    ["_diff","_nor_gl","_rough"].every(suffix=>doc.textures[tag+suffix]));
  if(paved)for(const key of ["fine","paver"])names.push(key+"_diff",key+"_nor_gl",key+"_rough");
  const gravel=["ballast_diff","ballast_nor_gl","ballast_rough"];
  const ballasted=gravel.every(k=>doc.textures[k]);
  if(ballasted)names.push(...gravel);
  const results=await Promise.allSettled(names.map(async key=>{
    const data=await reader.read(doc.textures[key],signal);
    tiles[key]= skies.has(key) ? hdr(data) :
      await bitmap(new Blob([data],{type:"image/jpeg"}),aniso,key.endsWith("_diff"),true);
  }));
  const close=()=>Object.values(tiles).forEach(freeTexture);
  const bad=results.find(row=>row.status==="rejected");
  if(bad || signal.aborted){
    close();
    signal.throwIfAborted();
    throw bad.reason;
  }
  async function decode(row,abort){
    const doc=glb(await reader.read(row,abort),row);
    const asset={parts:[],images:new Map(),size:row.bytes};
    try {
      // Avoid sharing a GPU texture across evictable tiles. An atlas shared
      // by several primitives in a single cell is decoded exactly once.
      for(const [n,image] of doc.images){
        const tex=await bitmap(image,Math.min(4,aniso));
        asset.images.set(n,tex);
        asset.size+=Math.ceil(tex.image.width*tex.image.height*9.34);
        abort.throwIfAborted();
      }
      for(const p of doc.parts){
        const {position,index,normal,tint}=p,label=p.mat.name;
        const geo=new T.BufferGeometry();
        const record={geo,label,disposed:false};
        asset.parts.push(record);
        let uv=p.uv;
        const tile=surfaces[label];
        const available=tile?.[0]==="ballast"?ballasted:paved;
        const flat=available&&row.key.startsWith("ground/")&&tile;
        const finish=flat||palette[label];
        if(!uv && finish){
          const [,sx,sy]=finish,planar=flat||label==="Asphalt"||label==="Grass";
          uv=new Float32Array(position.length/3*2);
          for(let j=0,i=0;j<position.length;j+=3,i+=2){
            const [x,y,z]=[position[j],position[j+1],position[j+2]];
            uv[i]=(x+(planar?0:y*.54))/sx;
            uv[i+1]=(planar?-y:-z-.39*y)/sy;
          }
          asset.size+=uv.byteLength;
        }
        geo.setAttribute("position",new T.BufferAttribute(position,3));
        geo.setIndex(new T.BufferAttribute(index,1));
        if(normal)geo.setAttribute("normal",new T.BufferAttribute(normal,3));
        if(tint)geo.setAttribute("color",new T.BufferAttribute(tint,4,true));
        if(uv)geo.setAttribute("uv",new T.BufferAttribute(uv,2));
        geo.computeBoundingSphere();
        for(const stream of [position,index,normal,tint,uv])asset.size+=stream?.byteLength??0;
        record.street=material(p,asset.images,tiles,false,near,shade,air,optics,finish);
        districtSurface(record.street,near,half,trees.has(row),row.key.startsWith("buildings/"));
        if(photo.has(label)) record.raw=material(p,asset.images,tiles,true,near);
        const mesh=new T.Mesh(geo,record.street);
        mesh.name=label;
        mesh.userData.primitive=asset.parts.length-1;
        const spans=p.spans;
        if(spans.length)mesh.userData.structures=spans;
        if(isolated.has(row.key))mesh.userData.structures=[[0,index.length/3,isolated.get(row.key)]];
        mesh.castShadow=mesh.receiveShadow=!record.raw && !["Water","Relief","Basin","Horizon","Margin","Glazing"].includes(label);
        mesh.matrixAutoUpdate=false;
        record.mesh=mesh;
      }
      return asset;
    } catch(error){
      dispose(asset);
      throw error;
    }
  }
  return {decode,sky:tiles.sky,fair:tiles.fair??tiles.sky,scattered:tiles.scattered??tiles.sky,air,close,contact:shade.update};
}

export function dispose(asset){
  for(const {mesh,geo,street,raw,instances,caster} of asset.parts){
    mesh?.removeFromParent();
    if(instances) {
      instances.removeFromParent();
      instances.dispose();
    }
    if(caster){
      caster.removeFromParent();
      caster.dispose();
      caster.material.dispose();
    }
    geo.dispose();
    street?.dispose();
    raw?.dispose();
  }
  for(const image of asset.images.values())freeTexture(image);
}
