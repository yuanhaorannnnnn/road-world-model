// The physical pavement, road marking coordinates and measurement RGB
// stay in the package. This library only shades the interactive streetscape.
export const surfaces={
  Ballast:["ballast",1.87,1.87,[1.33,1.32,1.34]],
  Shingle:["ballast",1.87,1.87,[1.42,1.37,1.34]],
  Asphalt:["fine",3.21,3.21,[1.12,1.13,1.13]],
  Sidewalk:["fine",2.44,2.44,[3.02,2.994,2.967]],
  Paving:["paver",2.52,2.52,[1.21,1.307,1.54]],
};

export const aggregate=`
uniform sampler2D rwWeathered,rwRepaired;
// Randomise orientation and offset at the scale of whole patches. The
// perimeter mask goes to zero before any coordinate discontinuity.
vec4 rwPatch(sampler2D source,vec2 p,float scale,vec2 seed){
  vec2 cell=p/scale+seed;
  vec2 sector=floor(cell);
  vec2 pos=fract(cell)-.5;
  float angle=rwHash(sector)*6.2831853;
  mat2 rotation=mat2(cos(angle),sin(angle),-sin(angle),cos(angle));
  vec2 uv=rotation*pos+vec2(rwHash(sector+.3),rwHash(sector*1.7-.19));
  vec3 tex=textureGrad(source,uv,rotation*dFdx(p)/scale,rotation*dFdy(p)/scale).rgb;
  float fade=1.-smoothstep(.28,.493,max(abs(pos.x),abs(pos.y)));
  return vec4(tex,fade);
}
`;
export const drive=`
  vec2 p=rwP.xy;
  vec4 old=rwPatch(rwWeathered,p,5.22,vec2(.27,.88));
  vec4 seal=rwPatch(rwRepaired,p,3.56,vec2(.69,.16));
  float age=.65*rwNoise(p*.072)+.28*rwNoise(p*.323)+.07*rwNoise(p*1.34);
  float grain=dot(seal.rgb,vec3(.232,.638,.13));
  vec3 dry=mix(seal.rgb*vec3(.997,1.42,2.06),vec3(1.596*grain),.72);
  float shade=.786+.391*rwNoise(p*.14)+.183*(rwNoise(p*.85)-.5);
  vec3 base=diffuseColor.rgb*shade;
  vec3 patina=mix(base,dry,seal.a*smoothstep(.24,.86,1.-age)*.56);
  float k=smoothstep(.137,.734,age)*old.a;
  float flecks=dot(old.rgb,vec3(.26,.63,.11));
  float cracks=1.-smoothstep(.012,.042,flecks);
  vec3 pebbles=min(old.rgb*vec3(.736,.761,.884),vec3(.223));
  diffuseColor.rgb=mix(patina,pebbles,k*(.467+.441*cracks));
  float noiseFade=1.-smoothstep(.009,.042,length(fwidth(p)));
  diffuseColor.rgb*=1.+(rwNoise(p*81.)-.5)*.352*noiseFade;
  float wetness=smoothstep(.199,.721,age);
  diffuseColor.rgb*=.894+.166*wetness;
`;

export const walk=`
    float rwOxide=.54*rwNoise(rwP.xy*.213)+.34*rwNoise(rwP.xy*.981)+.12*rwNoise(rwP.xy*11.);
    diffuseColor.rgb*=mix(vec3(.742,.714,.69),vec3(1.162,1.206,1.23),rwOxide);
`;

export const stripe=`
    float wear=rwNoise(rwP.xy*12.11)*.37+rwNoise(rwP.xy*1.21)*.29+rwNoise(rwP.xy*79.19)*.34;
    float scale=1.-smoothstep(.012,.085,length(fwidth(rwP.xy)));
    float porosity=(1.-smoothstep(.13,.481,wear))*.57*scale;
    diffuseColor.rgb*=vec3(1.006,1.,.944)*(.851+.148*scale)-porosity;
`;

// Tree meshes share one normalised crown and trunk. A trunk's unscaled UVs
// would stretch a few square centimetres of bark across its entire height.
// Use the ground frame and blend orthogonal projections at the branch forks.
export const bark=`
    vec3 rwCross=cross(dFdx(rwP),dFdy(rwP));
    vec3 rwW=pow(abs(normalize(rwCross)),vec3(3.));
    rwW/=max(.0001,rwW.x+rwW.y+rwW.z);
    vec3 rwBark=texture2D(map,rwP.yz*vec2(.877,-.641)).rgb*rwW.x
               +texture2D(map,rwP.xz*vec2(.877,-.641)).rgb*rwW.y
               +texture2D(map,rwP.xy*vec2(.877,-.641)).rgb*rwW.z;
    float rwPatch=rwNoise(rwP.xy*.449+rwP.z*.628);
    float rwLichen=smoothstep(.517,.911,rwNoise(rwP.xy*3.74+rwP.z*2.79));
    vec3 rwT=mix(vec3(1.022,1.039,.979),vec3(.883,1.173,.79),rwLichen);
    diffuseColor.rgb=mix(rwBark,vec3(dot(rwBark,vec3(.3,.61,.09))),.28)*rwT*(.76+.55*rwPatch);
`;
export const leaves=`
    vec3 rwN=inverseTransformDirection(normal,viewMatrix);
    float rwInside=clamp(rwN.z*.5+.5,0.,1.);
    vec3 albedo=diffuseColor.rgb;
    float rwBack=pow(max(0.,dot(normalize(rwP-cameraPosition),rwSunDir)),3.);
    float rwTwig=rwNoise(rwP.xy*.34+rwP.z*.573);
    vec3 flux=vec3(.81,.98,.74)*(.86+.2*rwInside+.158*(rwTwig-.5));
    outgoingLight*=flux;
    outgoingLight+=albedo*vec3(.197,.243,.073)*(.32+.26*rwBack*rwBeam)*(gl_FrontFacing?.73:1.);
`;
