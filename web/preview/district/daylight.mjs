// Angles in the catalogue turn from +X towards +Y. Controls are compass
// bearings, clockwise from grid north. These are art-directed conditions.
export const wrap=deg=>((deg%360)+360)%360;
const constrain=(v,a,b)=>Math.max(a,Math.min(b,v));
const radians=Math.PI/180;

export function studioSun(light) {
  return {bearing:wrap(90-light.azimuth_from_east_deg),height:light.altitude_deg,cloud:24};
}
export const presets=[
  {id:"east",name:"晨光",bearing:108,height:17,cloud:12},
  {id:"clear",name:"晴昼",bearing:177,height:58,cloud:6},
  {id:"west",name:"斜阳",bearing:263,height:13,cloud:9},
  {id:"soft",name:"阴天",bearing:210,height:39,cloud:93}
];

export function sunOptions(params,light) {
  const init=studioSun(light);
  function read(key,a,b){
    const value=params.get(key);
    return value?.trim()&&Number.isFinite(+value)?constrain(Math.round(+value),a,b):init[key];
  }
  return {bearing:read("bearing",0,359),height:read("height",5,82),cloud:read("cloud",0,100)};
}
export function direction({bearing,height}){
  const zenith=height*radians,yaw=bearing*radians;
  return [Math.cos(zenith)*Math.sin(yaw),Math.cos(zenith)*Math.cos(yaw),Math.sin(zenith)];
}
export function radiance(sun){
  const from=direction(sun);
  const elevation=from[2],cloud=sun.cloud*.01;
  const dusk=(1-constrain((elevation-.092)/.597,0,1))**1.85*(1.-cloud*.74);
  const power=(1-Math.pow(cloud,1.46)*.98);
  return {from,cloud,dusk,azimuth:wrap(90-sun.bearing),
    beam:(5.11+2.47*elevation)*power,
    tint:[1.,.949-.314*dusk,.837-.52*dusk],
    env:.768+1.034*cloud*cloud+.073*elevation-.101*dusk,
    exposure:1.027+.288*dusk+.137*cloud,
    atmosphere:[.265+.115*dusk+.129*cloud,.372+.033*dusk+.071*cloud,.542-.126*dusk+.019*cloud],
    density:.000102+.000175*cloud+.000038*dusk};
}

// Camera-facing dome. The static sky retains the survey-independent HDRI
// for reflections. The sun lobe, horizon colour and cloud density move
// together here. No sky is painted over the survey or recorded sensors.
export const domeVertex=`
varying vec3 rwDirection;
void main() {
  rwDirection=position;
  vec4 clip=projectionMatrix*vec4(mat3(viewMatrix)*position,1.);
  gl_Position=clip.xyww;
}`;
export const domeFragment=`
uniform vec3 lightVector,airTint;
uniform float overcast,lowSun,heading;
uniform sampler2D skyMap,clearSky,cumulus;
varying vec3 rwDirection;
const float tau=6.283185307179586;
void main(){
  vec3 d=normalize(rwDirection);
  float elev=asin(clamp(d.z,-1.,1.));
  vec2 image=vec2(fract(.6+heading-atan(d.y,d.x)/tau),.5+elev*2./tau);
  vec3 hdr=texture2D(skyMap,image).rgb;
  float horizon=pow(max(0.,1.-max(d.z,0.)),10.);
  float solar=max(dot(d,lightVector),0.);
  // All three panoramas use the same radiometric convention. Remove the
  // baked solar cores; keep cloud gradients and draw just one moving sun.
  vec3 sky=texture2D(clearSky,image).rgb;
  vec3 fragmentCloud=texture2D(cumulus,image).rgb;
  vec3 sourceSun=vec3(.8*cos(heading*tau),.8*sin(heading*tau),.6);
  float core=smoothstep(.967,.998,dot(d,sourceSun));
  vec3 fair=mix(min(sky*vec3(1.11,1.47,2.17),vec3(1.383)),vec3(.325,.547,.773),core);
  vec3 broken=mix(min(fragmentCloud*vec3(1.084,1.19,1.51),vec3(2.28)),vec3(1.05,1.17,1.34),core);
  vec3 cloud=mix(fair,broken,smoothstep(.072,.635,overcast));
  cloud*=mix(vec3(1.),vec3(.691,.666,.751),lowSun);
  float grey=dot(hdr,vec3(.299,.587,.114));
  vec3 dull=(.273+vec3(.395)*min(1.68,grey))*vec3(.87,.974,1.08);
  vec3 rgb=mix(cloud,dull,smoothstep(.58,.945,overcast));
  vec3 rim=airTint+vec3(.077,.069,.064)+vec3(.58,.209,.047)*lowSun*pow(solar,4.);
  rgb=mix(rgb,rim,horizon*.563);
  vec3 sunlight=mix(vec3(.973,.909,.792),vec3(1.,.56,.193),lowSun);
  float radius=length(lightVector-d);
  float scatter=.197*pow(solar,7.)+.54*pow(solar,43.)+1.19*exp(-radius*13.);
  float disc=1.-smoothstep(.0043,.0057,radius);
  rgb+=sunlight*(scatter+10.*disc)*pow(1.-overcast,1.65);
  gl_FragColor=vec4(max(rgb,vec3(.0)),1.);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;
