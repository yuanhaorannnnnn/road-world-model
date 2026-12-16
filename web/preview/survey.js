import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

function frustum(view, depth) {
  const m = new THREE.Matrix4().set(...view.pose.flat());
  const [w, h] = view.size;
  const [[fx, , cx], [, fy, cy]] = view.K;
  const ray = (x, y) => new THREE.Vector3(((x - cx) / fx) * depth, ((y - cy) / fy) * depth, depth).applyMatrix4(m);
  const center = new THREE.Vector3().setFromMatrixPosition(m);
  const corners = [ray(0, 0), ray(w, 0), ray(w, h), ray(0, h)];
  const points = [];
  corners.forEach((p, i) => points.push(center, p, p, corners[(i + 1) % 4]));
  const g = new THREE.BufferGeometry().setFromPoints(points);
  const material = new THREE.LineBasicMaterial({
    color: view.split === "fit" ? 0x66bcff : 0xffbc69,
    depthTest: false,
    transparent: true,
  });
  const object = new THREE.LineSegments(g, material);
  object.userData = { center, view };
  return object;
}

export function survey(element, raw, info, select) {
  const scene = new THREE.Scene();
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "low-power" });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  element.replaceChildren(renderer.domElement);
  const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 20000);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.maxPolarAngle = Math.PI * 0.53;
  controls.minDistance = 1;
  const route = info.route.map((p) => new THREE.Vector3(...p));
  const box = new THREE.Box3().setFromPoints(route);
  const center = box.getCenter(new THREE.Vector3());
  const span = Math.max(12, box.getSize(new THREE.Vector3()).length());
  const along = route.at(-1).clone().sub(route[0]).normalize();
  const side = new THREE.Vector3(along.y, -along.x, 0);
  if (side.length() < 0.1) side.set(0, -1, 0);
  const rgb = new Float32Array(raw),
    geom = new THREE.BufferGeometry();
  const v = new THREE.InterleavedBuffer(rgb, 6);
  geom.setAttribute("position", new THREE.InterleavedBufferAttribute(v, 3, 0));
  const colors = new Float32Array(rgb.length / 2);
  for (let i = 0; i < rgb.length; i += 6) {
    const c = new THREE.Color().setRGB(rgb[i + 3], rgb[i + 4], rgb[i + 5], THREE.SRGBColorSpace);
    c.multiplyScalar(0.77).toArray(colors, i / 2);
  }
  geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  const cloud = new THREE.Points(
    geom,
    new THREE.PointsMaterial({ size: 1.65 * renderer.getPixelRatio(), sizeAttenuation: false, vertexColors: true }),
  );
  scene.add(cloud);
  const grid = new THREE.GridHelper(Math.ceil((span * 1.5) / 5) * 5, Math.ceil((span * 1.5) / 5), 0x345272, 0x23364d);
  grid.rotation.x = Math.PI * 0.5;
  grid.position.copy(center);
  grid.position.z = box.min.z - 0.6;
  grid.material.transparent = true;
  grid.material.opacity = 0.58;
  scene.add(grid);
  const routeLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(route),
    new THREE.LineBasicMaterial({ color: 0xb8fff0, depthTest: false, transparent: true }),
  );
  routeLine.renderOrder = 1;
  scene.add(routeLine);
  const frusta = info.views.map((view) => frustum(view, Math.min(3, Math.max(0.55, span * 0.017))));
  scene.add(...frusta);
  let pending = false,
    dead = false,
    active = 0;
  function draw() {
    if (dead || pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      if (!dead) renderer.render(scene, camera);
    });
  }
  const resize = () => {
    const { clientWidth: w, clientHeight: h } = element;
    if (!w || !h) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    draw();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(element);
  controls.addEventListener("change", draw);
  function reset(focus = false) {
    const origin = focus ? frusta[active].userData.center : center;
    const size = focus ? Math.max(10, span * 0.22) : span * Math.max(0.88, 1.3 / camera.aspect);
    camera.position
      .copy(origin)
      .addScaledVector(side, size * 0.8)
      .addScaledVector(along, -size * 0.45);
    camera.position.z += size * 0.56;
    controls.target.copy(origin);
    controls.update();
    draw();
  }
  function highlight(index) {
    active = index;
    frusta.forEach((obj, i) => {
      obj.material.opacity = i === active ? 1 : 0.76;
      obj.material.color.set(i === active ? 0xc5ff50 : obj.userData.view.split === "fit" ? 0x79caff : 0xffb454);
      obj.renderOrder = i === active ? 4 : 2;
    });
    draw();
  }
  let down;
  renderer.domElement.onpointerdown = (event) => {
    down = [event.clientX, event.clientY];
  };
  renderer.domElement.onclick = (event) => {
    if (!down || Math.hypot(down[0] - event.clientX, down[1] - event.clientY) > 5) return;
    const rect = renderer.domElement.getBoundingClientRect();
    let nearest = 18,
      choice;
    frusta.forEach((f, i) => {
      const p = f.userData.center.clone().project(camera);
      const distance = Math.hypot(
        rect.left + (p.x + 1) * rect.width * 0.5 - event.clientX,
        rect.top + (1 - p.y) * rect.height * 0.5 - event.clientY,
      );
      if (p.z > -1 && p.z < 1 && distance < nearest) {
        nearest = distance;
        choice = i;
      }
    });
    if (choice !== undefined) select(choice);
  };
  resize();
  reset();
  highlight(0);
  return {
    highlight,
    reset,
    dispose() {
      dead = true;
      observer.disconnect();
      controls.dispose();
      scene.traverse((obj) => {
        obj.geometry?.dispose();
        obj.material?.dispose();
      });
      renderer.dispose();
      renderer.forceContextLoss();
      element.replaceChildren();
    },
  };
}
