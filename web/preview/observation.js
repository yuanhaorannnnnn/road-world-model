// A depth sample is a point, not a filled surface. All orbit views and the
// pick pass use the same positions, visibility test and pixel identities.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { samples, packPLY, readPick } from "./observation-data.mjs";
import { visibleSurface } from "./visible-surface.js";
export { zipSync } from "three/addons/libs/fflate.module.js";

const vertexShader = `
  attribute float pixel, sourceCode, opticalZ;
  attribute float difference;
  attribute float candidate;
  attribute vec3 original;
  uniform float focalRatio, cutoff, stride;
  uniform bool showSupport, compare, alternative;
  uniform vec3 eye;
  uniform vec3 palette[9];
  varying vec3 rgb, pixelCode;
  void main(){
    // The alternative moves only indicated samples on their original
    // centre rays. Picking retains the immutable source pixel identity.
    float z=alternative&&candidate>0.?candidate:opticalZ;
    vec3 xyz=z==opticalZ?position:eye+(position-eye)*(z/opticalZ);
    vec4 clip = projectionMatrix * modelViewMatrix * vec4(xyz,1.);
    if(opticalZ>cutoff || clip.w<=0.) {
      gl_Position=vec4(2.,2.,2.,1.);
      gl_PointSize=1.;
      return;
    }
    uint index=uint(pixel)+1u;
    pixelCode=vec3(float(index & 255u),float((index>>8u)&255u),float(index>>16u))/255.;
    rgb=showSupport?palette[int(sourceCode)]:original;
    if(compare){
      vec3 nearColor=vec3(.12,.93,.87),farColor=vec3(1.,.31,.46);
      float l=dot(original,vec3(.22,.69,.09));
      rgb=difference>1.?vec3(.09,.135,.20)+.16*l:
        mix(vec3(.38+.56*l),difference<0.?nearColor:farColor,abs(difference));
    }
    gl_Position=clip;
    gl_PointSize=clamp(focalRatio * z / clip.w * stride, 1., 6.);
  }`;
const fragmentShader = `
  uniform bool picking;
  varying vec3 rgb,pixelCode;
  void main(){gl_FragColor=vec4(picking?pixelCode:rgb,1.0);}`;

export function mountObservation(frame, callbacks) {
  const $ = RW.byId,
    { info, bitmap } = frame;
  const host = $("obs-scene");
  const { width: w, height: h } = info;
  const copy = document.createElement("canvas");
  copy.width = w;
  copy.height = h;
  const ctx = copy.getContext("2d", { alpha: false, willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  const data = samples(frame, ctx.getImageData(0, 0, w, h).data);
  copy.width = copy.height = 1;
  const canvas = document.createElement("canvas");
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", "单帧反投影。拖动旋转，双指缩放，点选三维样本，方向键精调原像素。");
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false });
  if (!gl) throw new Error("此设备无法打开 WebGL 2，可返回查看像素和原始深度。");
  const renderer = new THREE.WebGLRenderer({ canvas, context: gl, antialias: false });
  const clear = 0x0d1523;
  renderer.setClearColor(clear);
  host.append(canvas);
  const scene = new THREE.Scene();
  const geo = new THREE.BufferGeometry();
  for (const [name, array, count, normalized] of [
    ["position", data.positions, 3],
    ["original", data.colors, 3, true],
    ["sourceCode", data.sources, 1],
    ["pixel", data.pixels, 1],
    ["opticalZ", data.distances, 1],
  ])
    geo.setAttribute(name, new THREE.BufferAttribute(array, count, !!normalized));
  const uniforms = {
    focalRatio: { value: 1 },
    stride: { value: 1 },
    cutoff: { value: data.farthest },
    farthest: { value: data.farthest },
    palette: { value: callbacks.palette.map((rgb) => new THREE.Vector3(...rgb.map((v) => v / 255))) },
    showSupport: { value: false },
    compare: { value: false },
    alternative: { value: false },
    eye: { value: new THREE.Vector3(...info.world_from_camera.slice(0, 3).map((r) => r[3])) },
    picking: { value: false },
  };
  const material = new THREE.ShaderMaterial({ uniforms, vertexShader, fragmentShader, blending: THREE.NoBlending });
  material.defaultAttributeValues.difference = [0];
  material.defaultAttributeValues.candidate = [0];
  const points = new THREE.Points(geo, material);
  points.frustumCulled = false;
  scene.add(points);
  const skip = Math.ceil(Math.sqrt(data.count / 230000));
  let sparse;
  if (skip > 1) {
    const kept = [];
    for (let j = 0; j < data.count; j++) {
      const id = data.pixels[j];
      if ((id % w) % skip === 0 && Math.floor(id / w) % skip === 0) kept.push(j);
    }
    if (kept.length) sparse = new THREE.Uint32BufferAttribute(kept, 1);
  }
  const camera = new THREE.PerspectiveCamera(44, 1, 0.01, Math.max(2000, data.farthest * 5));
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = false;
  controls.minDistance = 0.05;
  controls.maxDistance = camera.far * 0.6;
  controls.screenSpacePanning = true;
  const pose = new THREE.Matrix4().set(...info.world_from_camera.flat());
  const eye = new THREE.Vector3().setFromMatrixPosition(pose);
  const axis = (i) => new THREE.Vector3().setFromMatrixColumn(pose, i).normalize();
  const forward = axis(2),
    right = axis(0),
    up = axis(1).negate();
  const distance = THREE.MathUtils.clamp(data.median, 2, 42);
  const target = eye.clone().addScaledVector(forward, distance);
  const buffer = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: true });
  let mode = "angle",
    alternateDepth = null,
    raf = 0,
    settle,
    down,
    dragging = false,
    closed = false;
  const draw = () => {
    if (!raf && !closed)
      raf = requestAnimationFrame(() => {
        raf = 0;
        if (!closed) paint(dragging);
      });
  };
  const shell = visibleSurface(scene, frame, uniforms, draw);
  const anchors = () => {
    camera.updateMatrixWorld();
    const { first, last } = callbacks.selection();
    function locate(item, marker, next) {
      marker.hidden = true;
      if (!item || item.optical_z_m > uniforms.cutoff.value) return;
      const v = new THREE.Vector3(...item.xyz_m);
      if (next > 0 && next !== item.optical_z_m)
        v.sub(eye)
          .multiplyScalar(next / item.optical_z_m)
          .add(eye);
      v.project(camera);
      if (Math.max(Math.abs(v.x), Math.abs(v.y), Math.abs(v.z)) > 1) return;
      const x = (v.x + 1) * 0.5,
        y = (1 - v.y) * 0.5;
      marker.hidden = false;
      marker.style.left = x * 100 + "%";
      marker.style.top = y * 100 + "%";
      return [x, y];
    }
    function join(line, a, b) {
      line.style.display = a && b ? "" : "none";
      if (!a || !b) return;
      line.setAttribute("x1", 100 * a[0] + "%");
      line.setAttribute("y1", 100 * a[1] + "%");
      line.setAttribute("x2", 100 * b[0] + "%");
      line.setAttribute("y2", 100 * b[1] + "%");
    }
    const a = locate(first, $("obs-a"));
    const b = locate(last, $("obs-b"), last && alternateDepth?.[last.pixel[1] * w + last.pixel[0]]);
    join($("obs-line"), a, b);
    const twin = $("ret-peer");
    const other = callbacks.peer(last);
    const c = locate(other > 0 ? last : null, twin, other);
    // The two estimates coincide in a view through the original optical centre.
    if (b && c && Math.hypot((b[0] - c[0]) * host.clientWidth, (b[1] - c[1]) * host.clientHeight) < 13)
      twin.hidden = true;
    join($("ret-join"), b, twin.hidden ? null : c);
  };
  function paint(fast = false) {
    const approx = !!(fast && sparse);
    geo.setIndex(approx ? sparse : null);
    uniforms.stride.value = approx ? skip : 1;
    points.visible = !shell.visible(approx);
    renderer.render(scene, camera);
    anchors();
    $("obs-moving").hidden = !approx;
  }
  function projection() {
    camera.aspect = canvas.width / canvas.height;
    camera.updateProjectionMatrix();
    const [a, b] = info.K;
    if (mode === "camera") {
      // Preserve the native principal point and skew. Letterbox instead
      // of stretching a calibrated photo to fit an arbitrary viewport.
      const uv = Math.min(canvas.width / w, canvas.height / h);
      const sx = (2 * uv) / canvas.width,
        sy = (2 * uv) / canvas.height;
      const p = camera.projectionMatrix.elements;
      p[0] = sx * a[0];
      p[4] = -sx * a[1];
      p[8] = sx * (w / 2 - a[2]);
      p[1] = -sy * b[0];
      p[5] = sy * b[1];
      p[9] = sy * (b[2] - h / 2);
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    }
    uniforms.focalRatio.value = (1.18 * camera.projectionMatrix.elements[5] * canvas.height) / (2 * b[1]);
  }
  function resize() {
    if (!host.clientWidth || !host.clientHeight || closed) return;
    const dpr = Math.min(devicePixelRatio, 1.65);
    renderer.setSize(Math.round(host.clientWidth * dpr), Math.round(host.clientHeight * dpr), false);
    buffer.setSize(canvas.width, canvas.height);
    projection();
    draw();
  }
  // Frame the body of the visible reconstruction. A handful of distant
  // horizon rays should not force the foreground into a corner. This
  // changes only the orbit camera, never the sample set or the export.
  function composeOrbit() {
    const v = new THREE.Vector3();
    for (let turn = 0; turn < 3; turn++) {
      const x = [],
        y = [];
      camera.updateMatrixWorld();
      const step = Math.ceil(data.count / 4096);
      for (let i = 0; i < data.count; i += step) {
        v.fromArray(data.positions, 3 * i).applyMatrix4(camera.matrixWorldInverse);
        if (v.z >= -camera.near) continue;
        x.push(-v.x / v.z);
        y.push(-v.y / v.z);
      }
      if (!x.length) return;
      const extents = (a) => {
        a.sort((p, q) => p - q);
        const pad = Math.floor(a.length * 0.012);
        const lo = a[pad],
          hi = a[a.length - 1 - pad];
        return [(lo + hi) / 2, Math.max(Math.abs(lo), Math.abs(hi))];
      };
      const [dx, sx] = extents(x),
        [dy, sy] = extents(y);
      if (turn === 2) {
        const scale = Math.max(sx / (camera.aspect * 0.86), sy / 0.77);
        camera.fov = THREE.MathUtils.clamp(2 * THREE.MathUtils.radToDeg(Math.atan(scale)), 22, 88);
      } else {
        const radius = controls.target.distanceTo(camera.position);
        v.set(dx, dy, -1).applyQuaternion(camera.quaternion).setLength(radius);
        controls.target.copy(camera.position).add(v);
        controls.update();
      }
    }
  }
  function preset(name) {
    mode = name;
    const at = target.clone();
    let delta;
    if (name === "camera") {
      delta = eye.clone().sub(at);
    } else if (name === "above") {
      delta = up
        .clone()
        .multiplyScalar(distance * 2.8)
        .addScaledVector(forward, -distance * 0.24);
    } else {
      delta = forward
        .clone()
        .multiplyScalar(-distance * 1.26)
        .addScaledVector(right, distance * 0.91)
        .addScaledVector(up, distance * 0.56);
    }
    camera.position.copy(at).add(delta);
    camera.fov = 44;
    controls.target.copy(at);
    controls.update();
    if (name === "camera") {
      camera.position.copy(eye);
      camera.quaternion.setFromRotationMatrix(pose.clone().scale(new THREE.Vector3(1, -1, -1))).normalize();
    } else composeOrbit();
    projection();
    draw();
  }
  function pick(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor(((clientX - rect.left) * canvas.width) / rect.width);
    const y = canvas.height - 1 - Math.floor(((clientY - rect.top) * canvas.height) / rect.height);
    if (x < 0 || x >= canvas.width || y < 0 || y >= canvas.height) return;
    // Read only the click and a small neighbourhood. A neighbouring sample
    // is never accepted as the original click or silently set as a ruler end.
    const sx = canvas.width / rect.width,
      sy = canvas.height / rect.height;
    const radius = 8,
      rx = Math.ceil(radius * sx),
      ry = Math.ceil(radius * sy);
    const x0 = Math.max(0, x - rx),
      y0 = Math.max(0, y - ry);
    const rw = Math.min(canvas.width, x + rx + 1) - x0,
      rh = Math.min(canvas.height, y + ry + 1) - y0;
    const result = new Uint8Array(4 * rw * rh);
    geo.setIndex(null);
    points.visible = !shell.visible(false);
    uniforms.stride.value = 1;
    uniforms.picking.value = true;
    buffer.scissor.set(x0, y0, rw, rh);
    buffer.scissorTest = true;
    renderer.setRenderTarget(buffer);
    renderer.setClearColor(0);
    try {
      renderer.render(scene, camera);
      renderer.readRenderTargetPixels(buffer, x0, y0, rw, rh, result);
    } finally {
      renderer.setRenderTarget(null);
      renderer.setClearColor(clear);
      uniforms.picking.value = false;
    }
    const hit = readPick(result, rw, x - x0, y - y0, sx, sy, radius, frame.depth, uniforms.cutoff.value);
    const uv = hit ? [hit.id % w, Math.floor(hit.id / w)] : null;
    if (hit?.offset) callbacks.pick(null, { pixel: uv, offset: hit.offset });
    else callbacks.pick(uv);
    draw();
  }
  canvas.addEventListener("pointerdown", (e) => {
    down = e.isPrimary && e.button === 0 ? [e.clientX, e.clientY] : null;
  });
  canvas.addEventListener("pointercancel", () => {
    down = null;
  });
  canvas.addEventListener("pointerup", (e) => {
    if (down && e.isPrimary && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4) pick(e.clientX, e.clientY);
    down = null;
  });
  canvas.onkeydown = (e) => {
    callbacks.key(e);
    draw();
  };
  controls.addEventListener("change", () => {
    if (dragging) callbacks.orbit();
    draw();
  });
  controls.addEventListener("start", () => {
    dragging = true;
    clearTimeout(settle);
  });
  controls.addEventListener("end", () => {
    clearTimeout(settle);
    settle = setTimeout(() => {
      dragging = false;
      draw();
    }, 90);
  });
  canvas.addEventListener("webglcontextlost", (e) => {
    if (!closed) {
      e.preventDefault();
      callbacks.lost();
    }
  });
  const observer = new ResizeObserver(resize);
  observer.observe(host);
  resize();
  preset(mode);
  return {
    count: data.count,
    shell,
    nearest: data.nearest,
    farthest: data.farthest,
    preset,
    draw,
    color(on) {
      uniforms.showSupport.value = on;
      uniforms.compare.value = false;
      uniforms.alternative.value = false;
      alternateDepth = null;
      draw();
    },
    compare(shades, alternative = null) {
      function copyPlane(name, plane) {
        let signal = geo.getAttribute(name);
        if (!signal) {
          signal = new THREE.BufferAttribute(new Float32Array(data.count), 1);
          geo.setAttribute(name, signal);
        }
        for (let j = 0; j < data.count; j++) signal.array[j] = plane[data.pixels[j]];
        signal.needsUpdate = true;
      }
      copyPlane("difference", shades);
      if (alternative) copyPlane("candidate", alternative);
      alternateDepth = alternative;
      uniforms.alternative.value = !!alternative;
      uniforms.compare.value = true;
      draw();
    },
    truncate(z) {
      uniforms.cutoff.value = z;
      let displayed = 0;
      for (const d of data.distances) if (d <= z) displayed++;
      draw();
      return displayed;
    },
    ply() {
      return packPLY(data, frame);
    },
    destroy() {
      closed = true;
      clearTimeout(settle);
      cancelAnimationFrame(raf);
      observer.disconnect();
      controls.dispose();
      shell.dispose();
      geo.dispose();
      material.dispose();
      buffer.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
    },
  };
}
