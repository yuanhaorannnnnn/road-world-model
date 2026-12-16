// Render the exact indices, camera-relative positions and UVs exported to
// glTF. The colour presentation does not invent a normal or close a hole.
import * as THREE from "three";
import { packSurface } from "./surface.mjs";

const vertexShader = `
  uniform vec3 axis;
  varying vec2 texel;
  varying vec3 localPosition;
  varying float opticalZ;
  void main(){
    texel = uv;
    localPosition = position.zxy;
    opticalZ = dot(axis,localPosition);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
  }`;
const fragmentShader = `
  uniform sampler2D source;
  uniform vec2 size;
  uniform bool picking, normals, clipped;
  uniform float cutoff;
  varying vec2 texel;
  varying vec3 localPosition;
  varying float opticalZ;
  void main(){
    vec3 n = normalize(cross(dFdx(localPosition), dFdy(localPosition)));
    if(clipped && opticalZ>cutoff) discard;
    if(picking){
      vec2 xy = floor(texel * size);
      uint index=uint(xy.y*size.x+xy.x)+1u;
      gl_FragColor=vec4(vec3(float(index & 255u),float((index>>8u)&255u),float((index>>16u)&255u))/255.,1.);
    }else{
      vec3 rgb=normals ? .5 + .5*n : texture2D(source,texel).rgb;
      gl_FragColor=vec4(rgb,1.);
    }
  }`;

export function visibleSurface(scene, frame, uniforms, draw) {
  const { info, depth, support } = frame;
  let worker,
    model,
    mesh,
    active = false;
  function attach(data) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(data.xyz, 3));
    geometry.setAttribute("uv", new THREE.BufferAttribute(data.uv, 2));
    geometry.setIndex(new THREE.BufferAttribute(data.indices, 1));
    const texture = new THREE.Texture(frame.bitmap);
    texture.flipY = false;
    texture.generateMipmaps = false;
    texture.minFilter = texture.magFilter = THREE.NearestFilter;
    texture.needsUpdate = true;
    const m = info.world_from_camera;
    const mat = new THREE.ShaderMaterial({
      uniforms: {
        picking: uniforms.picking,
        cutoff: uniforms.cutoff,
        clipped: { value: false },
        normals: { value: false },
        source: { value: texture },
        axis: { value: new THREE.Vector3(m[0][2], m[1][2], m[2][2]) },
        size: { value: new THREE.Vector2(info.width, info.height) },
      },
      blending: THREE.NoBlending,
      vertexShader,
      fragmentShader,
    });
    mesh = new THREE.Mesh(geometry, mat);
    mesh.matrixAutoUpdate = false;
    mesh.matrix.set(0, 0, 1, m[0][3], 1, 0, 0, m[1][3], 0, 1, 0, m[2][3], 0, 0, 0, 1);
    mesh.frustumCulled = false;
    scene.add(mesh);
    model = data;
  }
  function describe() {
    return { vertices: model.codes.length, triangles: model.indices.length / 3 };
  }
  function stop() {
    worker?.terminate();
    worker = null;
  }
  return {
    show(on, done) {
      active = on;
      if (!on) {
        stop();
        draw();
        return;
      }
      if (mesh) {
        draw();
        done(describe());
        return;
      }
      if (worker) return;
      function fail(message) {
        stop();
        done(null, message);
      }
      try {
        const job = (worker = new Worker("/preview/surface-worker.mjs", { type: "module" }));
        job.onmessage = ({ data }) => {
          if (worker !== job) return;
          stop();
          if (data.error) {
            done(null, data.error);
            return;
          }
          attach(data);
          draw();
          done(describe());
        };
        job.onerror = (e) => {
          if (job === worker) fail(e.message || "无法构建可见表面。");
        };
        job.postMessage({ info, depth, support });
      } catch (error) {
        fail(error.message);
      }
    },
    visible(fast) {
      if (!mesh) return false;
      mesh.material.uniforms.clipped.value = uniforms.cutoff.value < uniforms.farthest.value;
      mesh.visible = active && !fast;
      return mesh.visible;
    },
    normals(value) {
      if (mesh) mesh.material.uniforms.normals.value = value;
      draw();
    },
    export() {
      if (!active || !model) throw new Error("可见表面尚未生成。");
      return packSurface(model, frame);
    },
    dispose() {
      stop();
      if (!mesh) return;
      scene.remove(mesh);
      mesh.geometry.dispose();
      mesh.material.uniforms.source.value.dispose();
      mesh.material.dispose();
      mesh = null;
      model = null;
    },
  };
}
