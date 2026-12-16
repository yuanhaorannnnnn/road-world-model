import * as T from "three";
import {GTAOShader,generateMagicSquareNoise} from "three/addons/shaders/GTAOShader.js";
import {FullScreenQuad} from "three/addons/postprocessing/Pass.js";

// A display-only pass. Reuse the depth buffer that saw the real materials,
// alpha-tested crowns and instancing. Do not substitute a normal override
// material or request a second copy of the street. Distances are in metres.
const composite=`
  varying vec2 vUv;
  uniform sampler2D surfaces,visibility;
  uniform highp sampler2D zBuffer;
  uniform vec2 zTerms;
  uniform bool useContact;
  void main(){
    vec3 value=texture2D(surfaces,vUv).rgb;
    float raw=texture2D(zBuffer,vUv).x;
    float z=zTerms.x/(raw*2.-1.+zTerms.y);
    if(useContact && raw<1. && z<136.){
      vec2 size=vec2(textureSize(visibility,0));
      vec2 centre=vUv*size-.5;
      vec2 pivot=floor(centre+.5);
      float weight=0.,lit=0.;
      // Bilateral reconstruction in metric depth prevents a dark sky band
      // or an outline around thin overhead wires and distant ridges.
      for(int j=-1;j<=1;j++){
        for(int i=-1;i<=1;i++){
          vec2 pixel=pivot+vec2(float(i),float(j));
          vec2 s=texture2D(visibility,(pixel+.5)/size).rg;
          vec2 xy=centre-pixel;
          float dz=abs(s.y-z)/(.039+.0041*z);
          float factor=exp2(-.967*dot(xy,xy)-dz*dz*1.2);
          if(s.y>0.){lit+=s.x*factor;weight+=factor;}
        }
      }
      float ao=(lit+.027)/(weight+.027);
      float fade=1.-smoothstep(69.,136.,z);
      // Bound the effect on exposed faces and highlights. Direct sun is
      // already shadow-tested by the world-fixed directional light.
      float intensity=dot(value,vec3(.2126,.7152,.0722));
      float damp=1.-.71*smoothstep(.23,.91,intensity);
      value*=mix(1.,pow(clamp(ao,.08,1.),1.30),.79*damp*fade);
    }
    // A modest log-space contrast adjustment before the AgX display
    // transform. Do not grade the untouched survey panorama.
    value=.181*pow(max(value,vec3(0.))/.181,vec3(1.094));
    gl_FragColor=vec4(value,1.);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;

export function ambientPass(renderer,reduced){
  const gl=renderer.getContext();
  const hdr=renderer.extensions.has("EXT_color_buffer_float");
  const status={hdr,reduced};
  const record=()=>{renderer.domElement.dataset.occlusion=JSON.stringify(status);};
  if(reduced||!hdr){record();return null;}
  const allowed=format=>new Set(gl.getInternalformatParameter(gl.RENDERBUFFER,format,gl.SAMPLES));
  const enabled=allowed(gl.RGBA16F),depth=allowed(gl.DEPTH_COMPONENT24);
  const samples=[4,2].find(n=>enabled.has(n)&&depth.has(n));
  Object.assign(status,{samples,color:[...enabled],depth:[...depth]});record();
  if(!samples)return null;
  const sceneTarget=new T.WebGLRenderTarget(2,2,{type:T.HalfFloatType,samples,depthBuffer:true,
    depthTexture:new T.DepthTexture(2,2,T.UnsignedIntType)});
  const aoTarget=new T.WebGLRenderTarget(2,2,{type:T.HalfFloatType,format:T.RGFormat,
    depthBuffer:false,magFilter:T.NearestFilter,minFilter:T.NearestFilter});
  const noise=generateMagicSquareNoise(5);
  const knobs=T.UniformsUtils.clone(GTAOShader.uniforms);
  const occlusion=new T.ShaderMaterial({
    uniforms:knobs,defines:{...GTAOShader.defines,NORMAL_VECTOR_TYPE:0,SAMPLES:12,
      FRAGMENT_OUTPUT:"vec4(ao,-viewPos.z,0.,1.)"},
    vertexShader:GTAOShader.vertexShader,fragmentShader:GTAOShader.fragmentShader,
    depthTest:false,depthWrite:false,blending:T.NoBlending,toneMapped:false,
  });
  knobs.tDepth.value=sceneTarget.depthTexture;
  knobs.tNoise.value=noise;
  knobs.radius.value=1.07;knobs.thickness.value=.74;knobs.distanceExponent.value=1.86;
  knobs.distanceFallOff.value=.86;
  const zTerms=new T.Vector2();
  const output=new T.ShaderMaterial({uniforms:{
    surfaces:{value:sceneTarget.texture},zBuffer:{value:sceneTarget.depthTexture},
    visibility:{value:aoTarget.texture},useContact:{value:true},zTerms:{value:zTerms}},
    vertexShader:GTAOShader.vertexShader,fragmentShader:composite,
    blending:T.NoBlending,depthTest:false,depthWrite:false});
  const quad=new FullScreenQuad(occlusion);
  const clearColor=new T.Color();
  function draw(scene,camera,contact=true){
    const {width,height}=renderer.domElement;
    sceneTarget.setSize(width,height);
    aoTarget.setSize(Math.ceil(width*.625),Math.ceil(height*.625));
    const uniforms=knobs;
    uniforms.resolution.value.set(aoTarget.width,aoTarget.height);
    uniforms.cameraNear.value=camera.near;
    uniforms.cameraFar.value=camera.far;
    uniforms.cameraProjectionMatrix.value.copy(camera.projectionMatrix);
    uniforms.cameraProjectionMatrixInverse.value.copy(camera.projectionMatrixInverse);
    const p=camera.projectionMatrix.elements;
    zTerms.set(p[14],p[10]);
    const previous=renderer.getRenderTarget();
    const alpha=renderer.getClearAlpha();
    renderer.getClearColor(clearColor);
    try{
      renderer.setRenderTarget(sceneTarget);
      renderer.render(scene,camera);
      const metrics={...renderer.info.render};
      if(contact){
        renderer.setRenderTarget(aoTarget);
        renderer.setClearColor(0,0);
        quad.material=occlusion;quad.render(renderer);
      }
      output.uniforms.useContact.value=contact;
      output.uniforms.visibility.value=contact?aoTarget.texture:null;
      renderer.setRenderTarget(previous);
      quad.material=output;quad.render(renderer);
      return metrics;
    }finally{
      renderer.setRenderTarget(previous);
      renderer.setClearColor(clearColor,alpha);
    }
  }
  function close(){
    sceneTarget.dispose();aoTarget.dispose();noise.dispose();
    occlusion.dispose();output.dispose();quad.dispose();
  }
  return {draw,close};
}
