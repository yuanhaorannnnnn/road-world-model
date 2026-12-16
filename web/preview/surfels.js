import * as THREE from "three";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";

// A finite disc in world coordinates, not a camera-facing circle. The same
// centre, radius and unoriented normal are used for rendering and picking.
export async function loadDiscs(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error((await response.json()).error || "无法读取定向面元。");
  const parser = new PLYLoader();
  parser.setCustomPropertyNameMapping({ sizeCount: ["radius_m", "input_support_count"] });
  const source = parser.parse(await response.arrayBuffer());
  const { position, normal, sizeCount, color } = source.attributes;
  if (!normal || !sizeCount || !position.count || normal.count !== position.count || sizeCount.count !== position.count)
    throw new Error("面元几何不完整。");
  const positions = position.array,
    normals = normal.array,
    extra = sizeCount.array;
  let maxCount = -1;
  for (let i = 1; i < extra.length; i += 2) maxCount = Math.max(extra[i], maxCount);
  const geometry = new THREE.InstancedBufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3));
  geometry.setIndex([0, 1, 2, 0, 2, 3]);
  geometry.instanceCount = position.count;
  geometry.setAttribute("centre", new THREE.InstancedBufferAttribute(positions, 3));
  geometry.setAttribute("axis", new THREE.InstancedBufferAttribute(normals, 3));
  geometry.setAttribute("sizeCount", new THREE.InstancedBufferAttribute(extra, 2));
  if (color) geometry.setAttribute("discRGB", new THREE.InstancedBufferAttribute(color.array, 3));
  source.dispose();
  const material = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    defines: color ? { DISK_RGB: 1 } : {},
    uniforms: { density: { value: false }, maxCount: { value: Math.max(maxCount, 2) } },
    vertexShader: `
      attribute vec3 centre;
      attribute vec3 axis;
      attribute vec2 sizeCount;
      #ifdef DISK_RGB
        attribute vec3 discRGB;
      #endif
      uniform bool density;
      uniform float maxCount;
      varying vec2 local;
      varying vec3 tint;
      void main(){
        vec3 n=normalize(axis);
        vec3 aux=abs(n.z)>.95?vec3(1,0,0):vec3(0,0,1);
        vec3 t=normalize(cross(n,aux));
        vec3 b=cross(n,t);
        local=position.xy;
        vec3 vertex=centre+(local.x*t+local.y*b)*sizeCount.x;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(vertex,1.);
        if(density&&sizeCount.y>0.){
          float k=clamp(log2(max(1.,sizeCount.y))/log2(maxCount),0.,1.);
          vec3 low=vec3(.015,.026,.093),mid=vec3(.034,.23,.81),high=vec3(.23,.98,.65);
          tint=k<.5?mix(low,mid,k*2.):mix(mid,high,(k-.5)*2.);
        }else{
          #ifdef DISK_RGB
            tint=discRGB;
          #else
            float shade=abs(dot(n,normalize(vec3(-.37,-.35,.83))));
            tint=mix(vec3(.03,.065,.115),vec3(.36,.54,.65),shade);
          #endif
        }
      }`,
    fragmentShader: `
      varying vec2 local;
      varying vec3 tint;
      void main(){
        if(dot(local,local)>1.)discard;
        gl_FragColor=vec4(tint,1.);
        #include <colorspace_fragment>
      }`,
  });
  const object = new THREE.Mesh(geometry, material);
  object.frustumCulled = false;
  object.visible = false;
  function probe(ray, near, far) {
    const { origin: o, direction: d } = ray;
    let best = far,
      index = -1;
    for (let i = 0; i < position.count; i++) {
      const x = positions[3 * i] - o.x,
        y = positions[3 * i + 1] - o.y,
        z = positions[3 * i + 2] - o.z;
      const a = normals[3 * i],
        b = normals[3 * i + 1],
        c = normals[3 * i + 2];
      const denom = d.x * a + d.y * b + d.z * c;
      if (Math.abs(denom) < 1e-12) continue;
      const distance = (x * a + y * b + z * c) / denom;
      if (distance < near || distance >= best) continue;
      const dx = x - d.x * distance,
        dy = y - d.y * distance,
        dz = z - d.z * distance;
      if (dx * dx + dy * dy + dz * dz > extra[2 * i] ** 2) continue;
      best = distance;
      index = i;
    }
    const request = { origin: o.toArray(), direction: d.toArray(), near_m: near, far_m: far };
    if (index < 0) return { request, hit: null };
    const count = extra[2 * index + 1];
    return {
      request,
      hit: {
        index,
        point: ray.at(best, new THREE.Vector3()).toArray(),
        distance_m: best,
        normal: new THREE.Vector3().fromBufferAttribute(normal, index).normalize().toArray(),
        centre: new THREE.Vector3().fromBufferAttribute(position, index).toArray(),
        radius_m: extra[2 * index],
        input_support_count: count < 0 ? null : count,
      },
    };
  }
  return {
    object,
    probe,
    hasRGB: !!color,
    maxCount,
    density: (enabled) => {
      material.uniforms.density.value = enabled;
    },
  };
}
