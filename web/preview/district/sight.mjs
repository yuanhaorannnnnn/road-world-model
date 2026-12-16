// Choose a starting orbit once. The vegetation stays in the scene. The
// returned heading and elevation become ordinary camera controls that may be
// dragged, shared and played back without the camera steering itself.
const candidates=[];
for(const rise of [0,.14,.28,.45,.64,.82]) {
  for(const turn of [0,.19,-.19,.38,-.38,.6,-.6,.87,-.87,1.22,-1.22,1.57,-1.57]){
    candidates.push({rise,turn,cost:Math.hypot(turn,rise*1.24)});
  }
}
candidates.sort((a,b)=>a.cost-b.cost);

// Distance from an eye-to-subject segment to a conservative ellipsoid in
// units of its radii. Scale in the district catalogue is diameter and height.
function separation(eye,subject,crown){
  const {x,y,z,rx,ry,rz}=crown;
  const vx=(eye.x-subject.x)/rx,vy=(eye.y-subject.y)/ry,vz=(eye.z-subject.z)/rz;
  const px=(subject.x-x)/rx,py=(subject.y-y)/ry,pz=(subject.z-z)/rz;
  const u=Math.min(1,Math.max(0,-(vx*px+vy*py+vz*pz)/(vx*vx+vy*vy+vz*vz||1)));
  return (px+vx*u)**2+(py+vy*u)**2+(pz+vz*u)**2;
}

export function orientOrbit(trees,initial,project){
  const shot=project(initial);
  const distance=Math.hypot(shot.eye.x-shot.target.x,shot.eye.y-shot.target.y,shot.eye.z-shot.target.z);
  const crowns=[];
  for(const tree of trees){
    const [x,y,z]=tree.base_m,[a,b,h]=tree.scale_m;
    const r=Math.max(a,b)*.53+1.3;
    if((x-shot.target.x)**2+(y-shot.target.y)**2>(distance+r+4)**2)continue;
    crowns.push({x,y,z:z+.65*h,rx:r,ry:r,rz:h*.41+1.25});
    crowns.push({x,y,z:z+.21*h,rx:1.24,ry:1.24,rz:h*.29});
  }
  if(!crowns.length)return initial;
  let best=initial,bestScore=0;
  for(const {rise,turn,cost} of candidates){
    const altitude=Math.min(1.51,initial.altitude+rise);
    if(rise && initial.altitude>=1.51)continue;
    const trial=cost?{...initial,turn:initial.turn+turn,altitude}:initial;
    const {subjects,eye}=cost?project(trial):shot;
    let closest=Infinity;
    for(const point of subjects){
      for(const crown of crowns)closest=Math.min(closest,separation(eye,point,crown));
    }
    if(closest>=1)return trial;
    // On very dense avenues keep the least obstructed real view. Do not
    // switch to a mock background when all candidates remain obstructed.
    if(closest>bestScore){bestScore=closest;best=trial;}
  }
  return best;
}
