import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

const get = (id) => document.getElementById(id);
const loadStatus = get("load-status");
const buttons = Array.from(document.querySelectorAll("[data-mode]"));
const hint = "拖动旋转 · 滚轮缩放 · 点击网格查询 · 按住右键平移";

async function readJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function showDigest(id, digest) {
  const label = get(id);
  label.textContent = digest.slice(0, 12);
  label.title = digest;
}

async function start() {
  const data = await readJson("data/index.json").catch(() => {
    throw new Error("找不到预览资产。请按 README 导出道路包。");
  });
  get("asset-id").textContent = `${data.id} · ${data.splats.toLocaleString()} 高斯点 · ${data.triangles.toLocaleString()} 三角面`;
  for (const key of ["manifest", "mesh", "checkpoint"]) {
    showDigest(`${key}-digest`, data[`${key}_sha256`]);
  }
  const status = readJson("/api/status").then((runtime) => {
    const roadMatches = runtime.road?.manifest_sha256 === data.manifest_sha256 &&
      runtime.road?.asset_sha256?.[runtime.road.contact.mesh] === data.mesh_sha256;
    const cameraMatches = runtime.camera?.checkpoint_sha256 === data.checkpoint_sha256;
    get("runtime-match").textContent = roadMatches && cameraMatches ? "道路与权重一致" :
      roadMatches ? "道路一致，权重未匹配" : "道路包不匹配";
    return roadMatches;
  }).catch(() => {
    get("runtime-match").textContent = "仿真实例不可用";
    return false;
  });

  const viewport = get("viewport");
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  renderer.setClearColor(0x0b0d10);
  viewport.append(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(49, 1, 0.1, 1500);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.minDistance = 0.75;
  controls.maxDistance = 240;
  controls.maxPolarAngle = Math.PI / 2 + 0.06;

  let pendingFrame = 0;
  function draw() {
    if (pendingFrame) return;
    pendingFrame = requestAnimationFrame(() => {
      pendingFrame = 0;
      renderer.render(scene, camera);
    });
  }
  controls.addEventListener("change", draw);
  new ResizeObserver(() => {
    const { clientWidth: width, clientHeight: height } = viewport;
    if (!width || !height) return;
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
    draw();
  }).observe(viewport);

  const { scene: mesh } = await new GLTFLoader().loadAsync(`data/${data.assets["contact.glb"]}`);
  mesh.rotation.x = Math.PI / 2;
  scene.add(mesh);
  const solid = [];
  const wire = [];
  const meshColors = new Map([["asphalt", 0x145568], ["steep_right-edge_transition", 0xf59e0b],
    ["right-side_shoulder", 0x347760]]);
  mesh.traverse((node) => {
    if (!node.isMesh) return;
    const color = meshColors.get(node.name) ?? 0x145568;
    node.material = new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide });
    solid.push(node);
  });
  for (const node of solid) {
    const surface = new THREE.LineSegments(new THREE.WireframeGeometry(node.geometry),
      new THREE.LineBasicMaterial({ color: 0x77d8fa, opacity: .38, transparent: true, depthTest: false }));
    surface.renderOrder = 5;
    node.add(surface);
    // The parent stays visible so wireframe transforms and triangle picking stay in the same frame.
    wire.push(surface);
  }
  mesh.updateMatrixWorld(true);

  const marker = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 1.3, 0xfacc15, .23, .14);
  marker.visible = false;
  marker.traverse((node) => {
    if (node.material) node.material.depthTest = false;
    node.renderOrder = 6;
  });
  scene.add(marker);

  const [min, max] = data.bounds.map((coords) => new THREE.Vector3(...coords));
  function lookAt(target, offset) {
    controls.target.copy(target);
    camera.position.copy(target).add(new THREE.Vector3(...offset));
    controls.update();
    draw();
  }
  function overview() {
    const width = max.x - min.x;
    lookAt(min.clone().lerp(max, .5), [-width * .59, -width * .53, width * .61]);
  }
  get("home-view").disabled = false;
  get("home-view").addEventListener("click", overview);
  overview();

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const normalMatrix = new THREE.Matrix3();
  let pick = 0;
  const xyz = (coords) => coords.map((value) => value.toFixed(3)).join(", ");
  async function probe(hit) {
    const point = hit.point;
    const meshNormal = hit.face.normal.clone().applyNormalMatrix(normalMatrix.getNormalMatrix(hit.object.matrixWorld));
    if (meshNormal.z < 0) meshNormal.negate();
    const request = ++pick;
    marker.visible = false;
    get("surface-summary").textContent = "查询中…";
    for (const id of ["position", "normal", "delta", "angle"]) get(`surface-${id}`).textContent = "—";
    draw();
    if (!(await status)) {
      if (request === pick) get("surface-summary").textContent = "仿真与预览道路包未匹配，无法对照路面查询。";
      return;
    }
    try {
      const result = await readJson(`/api/road/surface?${new URLSearchParams({ x: point.x, y: point.y })}`);
      if (request !== pick) return;
      if (!result.position) {
        get("surface-summary").textContent = "该位置没有有效路面覆盖。";
        return;
      }
      get("surface-summary").textContent = "命中仿真路面";
      get("surface-position").textContent = xyz(result.position);
      get("surface-normal").textContent = xyz(result.normal);
      get("surface-delta").textContent = `${(Math.abs(point.z - result.position[2]) * 1000).toFixed(2)} mm`;
      const roadNormal = new THREE.Vector3(...result.normal);
      get("surface-angle").textContent = `${THREE.MathUtils.radToDeg(meshNormal.angleTo(roadNormal)).toFixed(2)}°`;
      marker.position.set(...result.position);
      marker.setDirection(roadNormal);
      marker.visible = true;
      draw();
    } catch (error) {
      if (request === pick) get("surface-summary").textContent = `查询失败（${error.message}）`;
    }
  }

  if (data.curb) {
    const curb = new THREE.Vector3(...data.curb);
    const button = get("curb-view");
    button.disabled = false;
    button.hidden = false;
    function frameCurb() {
      lookAt(curb, [-9, -curb.y, 1.8]);
    }
    frameCurb();
    button.addEventListener("click", () => {
      frameCurb();
      raycaster.set(new THREE.Vector3(curb.x, curb.y, max.z + 1), new THREE.Vector3(0, 0, -1));
      const hit = raycaster.intersectObjects(solid, false)[0];
      if (hit) void probe(hit);
    });
  }
  let press;
  const canvas = renderer.domElement;
  canvas.addEventListener("pointerdown", (event) => {
    press = event.isPrimary && event.button === 0 ? [event.clientX, event.clientY] : null;
  });
  canvas.addEventListener("pointercancel", () => { press = null; });
  canvas.addEventListener("pointerup", (event) => {
    const down = press;
    press = null;
    if (!event.isPrimary || !down || Math.hypot(event.clientX - down[0], event.clientY - down[1]) > 4) return;
    const box = canvas.getBoundingClientRect();
    pointer.set(2 * (event.clientX - box.left) / box.width - 1, 1 - 2 * (event.clientY - box.top) / box.height);
    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObjects(solid, false)[0];
    if (hit) void probe(hit);
    else {
      ++pick;
      marker.visible = false;
      get("surface-summary").textContent = "该方向未命中道路网格。";
      for (const id of ["position", "normal", "delta", "angle"]) get(`surface-${id}`).textContent = "—";
      draw();
    }
  });

  let splats;
  function mode(value) {
    for (const node of solid) node.material.visible = value === "mesh";
    for (const node of wire) node.visible = value !== "splats";
    if (splats) splats.visible = value !== "mesh";
    for (const button of buttons) {
      const active = button.dataset.mode === value;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", String(active));
    }
    draw();
  }
  mode("mesh");
  loadStatus.textContent = "道路网格已就绪，正在加载 3DGS…";
  const spark = new SparkRenderer({ renderer, onDirty: draw });
  scene.add(spark);
  try {
    splats = new SplatMesh({ url: `data/${data.assets["background.ply"]}`, extSplats: true,
      lod: true, raycastable: false, editable: false });
    splats.visible = false;
    splats.applyMatrix4(new THREE.Matrix4().set(...data.world_from_gaussian.flat()));
    scene.add(splats);
    await splats.initialized;
    if (!(splats.extSplats?.lodSplats?.numSplats || splats.extSplats?.numSplats)) throw new Error("读到的高斯点数量为零");
    for (const button of buttons) {
      button.disabled = false;
      button.addEventListener("click", () => mode(button.dataset.mode));
    }
    mode("overlay");
    loadStatus.textContent = hint;
  } catch (error) {
    loadStatus.textContent = `3DGS 加载失败，仍可检查物理网格（${error.message}）。`;
  }
}

start().catch((error) => {
  loadStatus.textContent = `预览未就绪（${error.message}）`;
});
