import * as T from "three";
import { identify,retired } from "./structure-model.mjs";

// One temporary, indexed mesh for each selected triangle run. Rebase only
// that run's vertices, never the source geometry belonging to the tile cache.
// A copied position stream can be released on selection change or eviction.
function overlay(src,first,last,material){
  const tri=src.geometry.index.array.slice(3*first,3*last);
  let lo=Infinity,hi=-1;
  for(const i of tri){lo=Math.min(lo,i);hi=Math.max(hi,i);}
  for(let j=0;j<tri.length;j++)tri[j]-=lo;
  const p=src.geometry.attributes.position.array.slice(lo*3,(hi+1)*3);
  const geo=new T.BufferGeometry();
  geo.setAttribute("position",new T.BufferAttribute(p,3));
  geo.setIndex(new T.BufferAttribute(tri,1));
  const node=new T.Mesh(geo,material);
  node.renderOrder=4;
  node.matrixAutoUpdate=false;
  return node;
}

export function targeting(scene,camera,canvas,table){
  if(!table)return null;
  const records=new Map(table.items.map(item=>[item.id,item]));
  const highlight=new T.Group();
  highlight.name="Selected structure";
  scene.add(highlight);
  const material=new T.ShaderMaterial({
    transparent:true,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-.45,polygonOffsetUnits:-1,
    side:T.DoubleSide,forceSinglePass:true,toneMapped:false,
    uniforms:{accent:{value:new T.Color()}},
    vertexShader:`
      varying vec3 sight;
      void main(){
        vec4 p=modelViewMatrix*vec4(position,1.);
        sight=p.xyz;
        gl_Position=projectionMatrix*p;
      }`,
    fragmentShader:`
      varying vec3 sight;
      uniform vec3 accent;
      void main(){
        vec3 n=normalize(cross(dFdx(sight),dFdy(sight)));
        float edge=1.-abs(dot(n,normalize(sight)));
        gl_FragColor=vec4(accent,.045+.125*edge*edge);
        #include <colorspace_fragment>
      }`,
  });
  const active=new Map();
  let selection,visible;
  function remove(src){
    for(const node of active.get(src)){
      highlight.remove(node);
      node.geometry.dispose();
    }
    active.delete(src);
  }
  function clear(){
    for(const key of active.keys())remove(key);
  }
  function update(objects,id,show){
    visible=objects;
    if(id!==selection){
      clear();selection=id;
    }
    highlight.visible=show&&!!selection;
    if(!selection)return;
    for(const src of active.keys())if(!objects.has(src))remove(src);
    if(!show)return;
    const row=records.get(id);
    if(!row)return;
    material.uniforms.accent.value.set(retired(row)?"#f8ab59":"#5bedd1");
    for(const src of objects){
      if(!src.userData.structures||active.has(src))continue;
      const nodes=[];
      for(const [first,last,key] of src.userData.structures){
        if(key!==id)continue;
        const node=overlay(src,first,last,material);
        nodes.push(node);highlight.add(node);
      }
      if(nodes.length)active.set(src,nodes);
    }
  }
  function pick(clientX,clientY){
    if(!visible)return null;
    const rect=canvas.getBoundingClientRect();
    const caster=new T.Raycaster();
    caster.setFromCamera({x:2*(clientX-rect.left)/rect.width-1,y:1-2*(clientY-rect.top)/rect.height},camera);
    caster.near=camera.near;
    caster.far=210;
    // Never substitute a nearby untagged building, even in a dense courtyard.
    // Skip alpha-tested foliage, signs and scenic proxies. Keep the actual
    // occlusion by other tagged solids and the ground.
    const candidates=[...visible].filter(o=>o.userData.structures ||
      ["Asphalt","Sidewalk","Grass","Paving","Water"].includes(o.name));
    const hit=caster.intersectObjects(candidates,false)[0];
    if(!hit)return null;
    const key=identify(hit.object.userData.structures,hit.faceIndex);
    if(!key||!records.has(key))return null;
    return {id:key,local_m:hit.point.toArray(),material:hit.object.name,
      triangle_index:hit.faceIndex,primitive_index:hit.object.userData.primitive};
  }
  function release(){
    clear();selection=null;
    material.dispose();
  }
  return {pick,update,release,close(){release();highlight.removeFromParent();}};
}
