// Local landscape display. Surface IDs and metric UVs correspond to
// roadworld/scenery/{geometry,gltf,light}. No result is used as a probe depth.
const atmosphere = /* glsl */ `
  uniform sampler2D dome;
  vec3 skyLight(vec3 r) {
    vec2 coord = vec2(.5 + atan(r.y,r.x) * .15915494309, asin(clamp(r.z,0.,1.)) * .63661977237);
    return texture2D(dome, coord).rgb;
  }
`;

export const skyProgram = {
  vertexShader: /* glsl */ `
    varying vec3 ray;
    void main(){
      ray=position;
      vec4 at=projectionMatrix*vec4(mat3(viewMatrix)*position,1.);
      gl_Position=at.xyww;
    }
  `,
  fragmentShader: /* glsl */ `
    ${atmosphere}
    varying vec3 ray;
    void main(){gl_FragColor=vec4(skyLight(normalize(ray)),1.);}
  `,
};

export const landscapeProgram = {
  vertexShader: /* glsl */ `
    varying vec3 p;
    varying vec2 coords;
    varying vec3 base;
    void main(){
      vec4 point=modelMatrix*vec4(position,1.);
      p=point.xyz;
      coords=uv;
      base=mix(color.rgb * 12.92, 1.055*pow(color.rgb,vec3(1./2.4))-.055,
        step(vec3(.0031308),color.rgb));
      gl_Position=projectionMatrix*viewMatrix*point;
    }
  `,
  fragmentShader: /* glsl */ `
    ${atmosphere}
    uniform vec3 sun;
    uniform vec4 chart;
    uniform vec2 offset;
    uniform float halfWidth;
    uniform float gloss;
    uniform float water;
    uniform bool passMirror;
    uniform sampler2D refraction;
    uniform sampler2D solar;
    uniform sampler2D grain;
    uniform vec2 extent;
    varying vec3 p;
    varying vec2 coords;
    varying vec3 base;

    float unitValue(float v){return clamp(v,0.,1.);}
    vec3 sampleGrain(vec2 st) {return texture2D(grain,st+.5/512.).rgb;}
    float openLight(vec2 ij){
      vec2 value=texture2D(solar,(ij+.5)/chart.w).rg;
      float depth=dot(value,vec2(65280.,255.))*(1./128.)-100.;
      return step(depth,p.z+.081);
    }
    float shadowWeight(){
      vec2 t=(p.xy+chart.xy*p.z)*chart.z+offset-.5;
      if(min(t.x,t.y)<0.||max(t.x,t.y)>=chart.w-1.) return 1.;
      vec2 v=floor(t),q=fract(t);
      return mix(mix(openLight(v),openLight(v+vec2(1.,0.)),q.x),
                 mix(openLight(v+vec2(0.,1.)),openLight(v+vec2(1.,1.)),q.x),q.y);
    }
    vec3 road(){
      float t=(coords.x*2.-1.)*halfWidth;
      float s=coords.y*14.;
      float a=sampleGrain(vec2(s,t)*.29).g;
      float b=sampleGrain(vec2(s*.094,t*.25)).r;
      float c=sampleGrain(vec2(s*.022,t*.29)).b;
      float wear=abs(abs(mod(t+1.78,3.56)-1.78)-.87);
      float brightness=1.+.42*(a-.5)+.19*(b-.5)+.12*(c-.5)-.07*exp(-wear*wear/.082);
      float blur=max(.013,fwidth(t));
      float stripe=unitValue((.086-abs(abs(t)-1.78))/blur+.5)
                  *unitValue((1.58-abs(mod(s,7.)-1.575))/max(.015,fwidth(s))+.5);
      float edge=unitValue((.092-abs(abs(t)-halfWidth+.33))/blur+.5);
      float mark=max(stripe,edge)*unitValue(1.62-.78*b-.74*c);
      float value=mix(96.*brightness,196.+39.*a+13.*c,mark);
      value*=.74+.26*unitValue((halfWidth-abs(t))*4.);
      if(mod(s,18.)<.045)value*=.78;
      return value*vec3(.956,1.,1.042)/255.;
    }
    vec3 sea(vec3 ray,float light){
      float wave=sampleGrain(vec2(p.x*.028+p.y*.015,p.y*.19)).b;
      float ripple=sampleGrain(vec2(p.x*.073,p.y*.28)).r;
      float gain=(wave-.5)*.13+(ripple-.5)*.22;
      float fresnel=pow(1.-unitValue(-ray.z+gain),4.);
      float sparkle=(.47+.53*ripple)*pow(unitValue(dot(reflect(ray,vec3(0.,0.,1.)),sun)+gain),45.);
      vec3 hue=vec3(22.+121.*fresnel+18.*wave+140.*sparkle,110.+71.*fresnel+39.*gain+119.*sparkle,
                    137.+64.*fresnel+47.*gain+93.*sparkle)/255.;
      float q=sampleGrain(p.xy*vec2(.139,.225)).r-.5;
      float v=sampleGrain(p.xy*vec2(.09,1.37)).g-.5;
      vec2 duv=vec2(q*.022-v*.013,-v*.035-q*.051);
      vec3 mirror=texture2D(refraction,clamp(gl_FragCoord.xy/extent+duv,vec2(.001),vec2(.999))).rgb;
      float amount=.31+.45*pow(1.-unitValue(-ray.z),2.);
      return mix(hue,mirror*vec3(.76,.89,.97),amount)*mix(vec3(.63,.68,.74),vec3(1.),light);
    }
    void main(){
      if(passMirror && p.z<=water+.001)discard;
      vec3 dir=p-cameraPosition;
      float distanceM=max(length(dir),.001);
      vec3 ray=dir/distanceM;
      vec3 n=normalize(cross(dFdx(p),dFdy(p)));
      if(dot(ray,n)>0.)n=-n;
      float diffuse=max(0.,dot(sun,n));
      float light=shadowWeight();
      vec3 hue=base;
      float albedo=1.;
      #if SURFACE == 1
        hue=road();
      #elif SURFACE == 7
        albedo=.89+.16*sampleGrain(vec2(p.x*.14+p.y*.03,p.z*.17+p.y*.21)).r;
        if(abs(mod(coords.x+2.,4.)-2.)<.029)albedo*=.68;
      #elif SURFACE == 3
        float f=sampleGrain(p.xy*.006).r;
        diffuse=diffuse*.32+.34;
        albedo=.69+.5*f+.18*sampleGrain(vec2(p.x*.053+p.z*.04,p.y*.052)).b;
        hue+=unitValue((coords.x+.065*(f-.5)+.046*n.z-.267)*38.)*vec3(139.,123.,134.)/255.;
      #elif SURFACE == 8
        albedo=.85+.37*sampleGrain(vec2(p.x*.029+p.z*.03,p.y*.027+p.z*.07)).b;
        hue.g+=.106*unitValue((n.z-.4)*2.);
      #elif SURFACE == 4
        albedo=.84+.43*sampleGrain(vec2(p.x*.08,p.y*.1+p.z*.1)).r;
        diffuse=.21+.68*diffuse;
      #elif SURFACE == 5
        vec2 windowCoord=coords*vec2(16.,8.);
        vec2 edge=fract(windowCoord);
        float pane=fract(sin(dot(floor(windowCoord),vec2(31.1,218.37)))*1231.31);
        vec3 echo=reflect(ray,n);
        hue=mix(hue,skyLight(echo),.44*unitValue(7.*echo.z));
        albedo=(.76+.31*pane+.19*abs(dot(ray,n)))*(1.-.24*unitValue(-echo.z*6.));
        if(edge.x<.061||edge.y<.093)albedo*=.54;
        else if(edge.y>.83)albedo*=1.26;
        else if(pane>.948)hue=vec3(378.,272.,164.)/255.;
      #endif
      float direct=diffuse*light;
      float shine=(39.+106.*gloss)*pow(unitValue(dot(reflect(ray,n),sun)),18.+145.*gloss)*light/255.;
      vec3 irradiance=vec3(.513,.574,.668)+.077*n.z+vec3(.64,.591,.505)*direct;
      vec3 result=hue*albedo*irradiance+shine;
      #if SURFACE == 2
        result=sea(ray,light);
      #endif
      float haze=1.-exp(-distanceM*.00185);
      vec3 air=(vec3(179.,207.,225.)+vec3(36.,24.,12.)*pow(unitValue(dot(ray,sun)),7.))/255.;
      gl_FragColor=vec4(mix(result,air,haze),1.);
    }
  `,
};
