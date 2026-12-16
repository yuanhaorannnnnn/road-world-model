// Isolated Z-up rigid object viewer. Project the *same* symmetric covariance
// as the CPU evaluator and order translucent footprints from far to near.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const vertexShader = `
attribute vec3 center, rowX, rowY, rowZ;
attribute vec4 pigment;
uniform vec2 viewport;
uniform bool anchors;
varying vec2 delta;
varying vec4 rgba;
void main(){
  vec3 c=(modelViewMatrix*vec4(center,1.)).xyz;
  vec4 clip=projectionMatrix*vec4(c,1.);
  if(c.z>=-.05){
    gl_Position=vec4(2.,2.,2.,1.);
    return;
  }
  float d=-1./c.z;
  mat3 R=mat3(modelViewMatrix);
  mat3 covariance=R*mat3(rowX,rowY,rowZ)*transpose(R);
  vec3 u=vec3(1.,0.,c.x*d)*(.5*viewport.x*projectionMatrix[0][0]*d);
  vec3 v=vec3(0.,1.,c.y*d)*(.5*viewport.y*projectionMatrix[1][1]*d);
  float a=sqrt(max(.25,dot(u,covariance*u)+.25));
  float b=dot(u,covariance*v)/a;
  float k=sqrt(max(.25,dot(v,covariance*v)+.25-b*b));
  delta=position.xy*3.;
  vec2 offset=mat2(a,b,0.,k)*delta;
  if(anchors) offset=delta*.93;
  clip.xy+=2.*offset*clip.w/viewport;
  gl_Position=clip;
  rgba=pigment;
}`;
const fragmentShader = `
varying vec2 delta;
varying vec4 rgba;
uniform bool anchors;
void main(){
 float d=dot(delta,delta);
 if(d>9.)discard;
 float weight=anchors?1.-smoothstep(1.,8.,d):rgba.w*exp(-.5*d);
 gl_FragColor=vec4(anchors?mix(vec3(.24,.59,.93),rgba.rgb,.42):rgba.rgb,weight);
}`;
export function mountActor(host) {
  const scene = new THREE.Scene(),
    camera = new THREE.PerspectiveCamera(32, 1, 0.05, 100);
  camera.up.set(0, 0, 1);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75));
  host.append(renderer.domElement);
  renderer.domElement.setAttribute("aria-label", "拖动旋转高斯对象，滚轮缩放");
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enablePan = false;
  controls.minDistance = 1;
  controls.maxDistance = 40;
  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    vertexShader,
    fragmentShader,
    uniforms: { viewport: { value: new THREE.Vector2() }, anchors: { value: false } },
  });
  material.forceSinglePass = true;
  let looks = [],
    activity,
    raw,
    order,
    depth,
    mesh,
    buffer,
    ticket = 0,
    length = 5,
    home = true;
  function draw() {
    if (ticket || !mesh) return;
    ticket = requestAnimationFrame(() => {
      ticket = 0;
      const d = camera.getWorldDirection(new THREE.Vector3());
      if (activity && looks.length) {
        const nearest = Math.max(...looks.map((p) => -p.dot(d)));
        activity((Math.acos(THREE.MathUtils.clamp(nearest, -1, 1)) * 180) / Math.PI, Math.max(0, nearest) ** 4);
      }
      for (let i = 0; i < order.length; i++)
        depth[i] = d.x * raw[16 * i] + d.y * raw[16 * i + 1] + d.z * raw[16 * i + 2];
      order.sort((a, b) => depth[b] - depth[a]);
      for (let i = 0; i < order.length; i++) {
        const j = 16 * order[i];
        for (let k = 0; k < 16; k++) buffer.array[16 * i + k] = raw[j + k];
      }
      buffer.needsUpdate = true;
      renderer.render(scene, camera);
    });
  }
  function reset(side = 0) {
    const distance = (length * 1.36) / (2 * Math.tan(THREE.MathUtils.degToRad(16)) * Math.min(camera.aspect, 1.8));
    const observed = side === 0 && looks.length;
    camera.position
      .copy(observed ? looks[0] : new THREE.Vector3(0.79 * (side || -1), -0.7, 0.33))
      .normalize()
      .multiplyScalar(Math.max(distance, length * 0.91));
    controls.target.set(0, 0, 0);
    controls.update();
    home = true;
    draw();
  }
  function resize() {
    if (host.clientWidth < 1 || host.clientHeight < 1) return;
    renderer.setSize(host.clientWidth, host.clientHeight, false);
    renderer.getDrawingBufferSize(material.uniforms.viewport.value);
    camera.aspect = host.clientWidth / host.clientHeight;
    camera.updateProjectionMatrix();
    if (home) reset();
    else draw();
  }
  function load(data, n, dims, directions = [], update) {
    looks = directions.map((a) => new THREE.Vector3(...a));
    activity = update;
    if (data.byteLength !== 64 * n) throw new Error("外观点数与索引不一致。");
    raw = new Float32Array(data);
    if (mesh) {
      mesh.removeFromParent();
      mesh.geometry.dispose();
    }
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, -1, 1, 0, 1, 1, 0], 3));
    geometry.setIndex([0, 1, 2, 2, 1, 3]);
    order = Uint32Array.from({ length: n }, (_, i) => i);
    depth = new Float32Array(n);
    buffer = new THREE.InstancedInterleavedBuffer(new Float32Array(16 * n), 16, 1);
    for (const [i, name] of ["center", "rowX", "rowY", "rowZ", "pigment"].entries()) {
      geometry.setAttribute(name, new THREE.InterleavedBufferAttribute(buffer, i === 4 ? 4 : 3, i * 3));
    }
    geometry.instanceCount = n;
    mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    scene.add(mesh);
    length = dims[0];
    resize();
    reset();
  }
  controls.addEventListener("start", () => (home = false));
  controls.addEventListener("change", draw);
  const observer = new ResizeObserver(resize);
  observer.observe(host);
  resize();
  return {
    load,
    reset,
    anchors(active) {
      material.uniforms.anchors.value = active;
      draw();
    },
    destroy() {
      observer.disconnect();
      cancelAnimationFrame(ticket);
      controls.dispose();
      mesh?.geometry.dispose();
      material.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}
