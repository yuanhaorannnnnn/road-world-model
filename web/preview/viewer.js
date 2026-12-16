import * as THREE from "three";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
export { unzipSync, zipSync } from "three/addons/libs/fflate.module.js";
import { loadDiscs } from "./surfels.js";
import {
  alignmentLayer,
  cloud,
  elevation,
  opticalRays,
  path,
  referenceGrid,
  registration,
  release,
  track,
} from "./geometry.js";

const vec = (...values) => new THREE.Vector3(...values);
const roles = ["ego", "npc"];
const loadSpark = ROADWORLD_OFFLINE ? null : () => import("@sparkjsdev/spark");
const loadFleet = ROADWORLD_OFFLINE ? null : () => import("./fleet.js");
const loadDistrict = ROADWORLD_OFFLINE ? null : () => import("./district/layer.mjs");
const loadScenery = ROADWORLD_OFFLINE ? null : () => import("./scenery.js");
const tint = { ego: 0x539dfd, npc: 0xff9d3e };

// Only the local drive page opts in. Keep the offline reader independent
// of HTTP geometry, sensor timing and district assets.
export async function loadStreetFeed(world,traffic){
  if(ROADWORLD_OFFLINE)throw Error("离线结果不含街区图块。");
  const {mountStreetFeed}=await import("./district/feed.mjs");
  return mountStreetFeed(world,traffic);
}

async function readGeometry(url, signal) {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error("未能读取空间数据 · HTTP " + res.status);
  return new PLYLoader().parse(await res.arrayBuffer());
}

// Use the learned environment in the same Gaussian frame as the server.
// Outside training coverage a neutral canvas remains visible.
async function environment(data) {
  if (!data.assets["sky0.png"]) return;
  const faces = Array.from({ length: 6 }, (_, i) => data.assets["sky" + i + ".png"]);
  const texture = await new THREE.CubeTextureLoader().loadAsync(faces);
  texture.colorSpace = THREE.SRGBColorSpace;
  const orientation = new THREE.Matrix3()
    .setFromMatrix4(new THREE.Matrix4().set(...data.world_from_gaussian.flat()))
    .transpose();
  const backdrop = new THREE.Mesh(
    new THREE.BoxGeometry(2, 2, 2),
    new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      depthTest: false,
      uniforms: { sky: { value: texture }, orientation: { value: orientation } },
      vertexShader: `varying vec3 direction;
      void main(){ direction=position; vec4 clip=projectionMatrix*vec4(mat3(viewMatrix)*position,1.);
      gl_Position=clip.xyww; }`,
      fragmentShader: `uniform samplerCube sky;
      uniform mat3 orientation; varying vec3 direction;
      void main(){ vec3 rgb=textureCube(sky,orientation*direction).rgb;
        float weight=smoothstep(.001,.035,max(max(rgb.r,rgb.g),rgb.b));
        gl_FragColor=vec4(mix(vec3(.862,.896,.937),rgb,weight),1.);
        #include <colorspace_fragment>
      }`,
    }),
  );
  backdrop.frustumCulled = false;
  backdrop.renderOrder = -1;
  return backdrop;
}

export async function mountWorld(container, world, options = {}) {
  const abort = new AbortController();
  const api = (name) => RW.url((options.assetRoot || "/api/road/") + name, world);
  const load = (name) => {
    if (ROADWORLD_OFFLINE) return new PLYLoader().parse(options.readGeometry(name));
    return readGeometry((name === "npc" && options.npcAsset) || api(name + ".ply"), abort.signal);
  };
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-label", "道路空间，拖动旋转，双指缩放，右键平移");
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
  if (!gl) throw new Error("此浏览器未启用 WebGL 2，可继续使用驾驶视图。");
  const renderer = new THREE.WebGLRenderer({ canvas, context: gl, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.65));
  renderer.setClearColor(0xeef2f7);
  container.append(canvas);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(17, 1, 0.09, 2400);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, canvas);
  controls.maxPolarAngle = Math.PI / 2 + 0.06;
  controls.minDistance = 0.65;
  controls.maxDistance = 560;
  controls.enableDamping = false;
  controls.screenSpacePanning = false;
  const yaw = world.spawn.yaw_rad;
  const forward = vec(Math.cos(yaw), Math.sin(yaw), 0);
  const lateral = vec(-forward.y, forward.x, 0);
  const basis = (x, y, z) => forward.clone().multiplyScalar(x).addScaledVector(lateral, y).setZ(z);
  const spawn = vec(world.spawn.x_m, world.spawn.y_m, world.spawn.road_z_m);
  const look = (target, offset, fov) => {
    controls.target.copy(target);
    camera.position.copy(target).add(offset);
    camera.fov = fov;
    camera.updateProjectionMatrix();
    controls.update();
    draw();
  };

  const vehicles = {},
    clouds = [],
    paths = new THREE.Group();
  let annotations = [];
  let alternatives = [];
  let fleet,
    fleetTask,
    multicar = false;
  const controller = {};
  let mesh, box, wire, ground, preview, splats, spark, sky, loadPromise, optical;
  let grid, shadow;
  let landscape, sceneryTask, contactTint;
  let street, streetTask, streetStatus=null, streetWarning=false;
  const streetButton = world.district && loadDistrict ? options.districtButton : null;
  const studioLights = [];
  const immersion = v => v==="district" || scenic(v);
  let landscapeShot = "crossing";
  const scenic = v => v === "scenery" || v === "support";
  let alignment,
    markers,
    renderFrame = 0,
    frames = [],
    current,
    following = false,
    dead = false;
  let pathsEnabled = true,
    activeLayer = "survey",
    tracks = [],
    autoFrame = true;
  const observer = new ResizeObserver(resize);
  const anchor = (pose) => {
    if (!pose) return;
    const p = vec(...pose.slice(0, 3));
    p.z += 0.82;
    p.project(camera);
    if (Math.max(Math.abs(p.x), Math.abs(p.y), Math.abs(p.z)) > 1) return;
    return [(1 + p.x) / 2, (1 - p.y) / 2];
  };
  function draw() {
    if (dead || renderFrame) return;
    renderFrame = requestAnimationFrame(() => {
      renderFrame = 0;
      if (dead || !container.clientWidth || !container.clientHeight) return;
      for (const p of clouds) {
        const uniforms = p.material.uniforms;
        uniforms.focus.value.copy(controls.target);
        uniforms.scale.value = canvas.height * camera.projectionMatrix.elements[5] * 0.5;
      }
      camera.updateMatrixWorld();
      if (landscape?.group.visible) landscape.draw(renderer,scene,camera);
      if (activeLayer==="district") {
        try {
          streetStatus=street.draw(current?.ego,multicar?null:current?.npc,controls.target);
          if (streetStatus.bad && !streetWarning) {
            streetWarning=true;
            options.onWarning?.("部分街区未加载。点按图层键重试。");
          }
          updateStreetButton();
          renderer.render(scene,camera);
        } catch (error) {
          // Keep editing and the independent support view available.
          streetStatus=null;
          streetWarning=false;
          activeLayer="survey";
          updateLayer();
          options.onWarning?.("街景加载失败，已保留几何视图。"+error.message);
        }
      } else renderer.render(scene, camera);
      fleet?.project();
      for (const { node, point } of annotations) {
        const p = point.clone().project(camera);
        node.hidden = p.z < -1 || p.z > 1 || Math.abs(p.y) > 0.94 || Math.abs(p.x) > 0.94;
        node.style.left = (1 + p.x) * 50 + "%";
        node.style.top = (1 - p.y) * 50 + "%";
      }
      if (current)
        options.onProject?.({
          ego: anchor(current.ego),
          npc: multicar ? null : anchor(current.npc),
          alternatives: alternatives.map((a) => ({ id: a.id, ego: a.ego.visible ? anchor(a.pose) : null })),
        });
      options.onSpawn?.(anchor(spawn.toArray()));
    });
  }
  function resize() {
    const { clientWidth: w, clientHeight: h } = container;
    if (!w || !h) return;
    camera.aspect = w / h;
    renderer.setSize(w, h, false);
    camera.updateProjectionMatrix();
    if (box && autoFrame) {
      if (scenic(activeLayer) && !current?.ego) frameLandscape(landscapeShot);
      else home();
    }
    draw();
  }
  function frameActors(near = false) {
    if (!current?.ego) return;
    const p = vec(...current.ego.slice(0, 3)),
      q = current.npc ? vec(...current.npc.slice(0, 3)) : p;
    const group = [p];
    if (!near) {
      group.push(q, ...(fleet?.centres() || []));
      for (const a of alternatives) {
        if (a.ego.visible) group.push(a.ego.position);
        if (a.npc.visible) group.push(a.npc.position);
      }
    }
    // A telephoto view from across the street can put a facade between
    // the lens and the cars. Frame from above the road and reserve room
    // for each car (including ghost branches) in both screen dimensions.
    if (immersion(activeLayer)) {
      const center = new THREE.Box3().setFromPoints(group).getCenter(vec());
      center.z += 0.3;
      const eye = (camera.aspect >= 1 ? basis(-0.45, -1, 4.8) : basis(-1, -0.24, 5)).normalize();
      const right = camera.up.clone().cross(eye).normalize();
      const up = eye.clone().cross(right);
      const fov = 39, slope = Math.tan(THREE.MathUtils.degToRad(fov * 0.5));
      let range = near ? 18 : 24;
      for (const point of group) {
        const rel = point.clone().sub(center);
        const extent = Math.max((Math.abs(rel.dot(right)) + 3.7) / (camera.aspect * 0.88),
          (Math.abs(rel.dot(up)) + 3.7) / 0.69);
        range = Math.max(range, rel.dot(eye) + 1.4 + extent / slope);
      }
      look(center, eye.multiplyScalar(range), fov);
      return;
    }
    let separation = p.distanceTo(q);
    const target = near ? p : p.clone().lerp(q, 0.5);
    if (!near && (alternatives.length || multicar)) {
      const bounds = new THREE.Box3().setFromPoints(group);
      separation = bounds.getSize(vec()).length();
      bounds.getCenter(target);
    }
    target.z += near ? 0.4 : 1.35;
    const span = near ? 27 : Math.max(29, Math.min(102, separation * 1.96), Math.min(61, camera.aspect * 33));
    const distance = Math.max(span / Math.max(camera.aspect, 0.25), 18) / (2 * Math.tan(THREE.MathUtils.degToRad(8.5)));
    look(target, basis(-0.88, -1.34, 1).normalize().multiplyScalar(distance), 17);
  }
  function frameLandscape(shot="crossing") {
    if (!landscape || !scenic(activeLayer)) return;
    landscapeShot=shot;
    autoFrame=true;
    following=false;
    const {target,eye,fov}=landscape.frame(world,camera.aspect,shot);
    look(target,eye.sub(target),fov);
  }
  function home() {
    autoFrame = true;
    following = false;
    if (scenic(activeLayer) && !current?.ego) return frameLandscape("home");
    if (current?.ego) frameActors();
    else if(activeLayer==="district")look(spawn.clone().add(basis(10,0,.9)),basis(-17,-8,24),42);
    else {
      const diagonal = box.getSize(vec()).length();
      const span = diagonal * Math.max(1.1 / camera.aspect, 0.77);
      const distance = span / (2 * Math.tan(THREE.MathUtils.degToRad(9.5)));
      look(
        box.getCenter(vec()).add(vec(0, 0, 1.8)),
        basis(-0.91, -1.22, 0.99).normalize().multiplyScalar(distance),
        19,
      );
    }
  }
  function nearRoad(target = spawn) {
    if (scenic(activeLayer) && !current?.ego) return frameLandscape("near");
    autoFrame = false;
    following = false;
    const fov = Math.min(44, THREE.MathUtils.radToDeg(2 * Math.atan(0.465 / camera.aspect)));
    look(target.clone().add(basis(9, 0, 0.92)), basis(-11.5, -0.03, 1.24), fov);
  }
  function updateStreetButton(){
    if(!streetButton)return;
    const on=activeLayer==="district";
    const bad=on && streetStatus?.bad;
    const busy=Boolean(on && streetStatus?.waiting);
    const label=bad?"重试街区图块":on?"查看点云与接触面":"显示重建街景";
    if(streetButton.title!==label){
      streetButton.setAttribute("aria-label",label);
      streetButton.title=label;
    }
    streetButton.setAttribute("aria-pressed",String(on));
    streetButton.setAttribute("aria-busy",String(busy));
    streetButton.dataset.error=String(!!bad);
  }
  function updateLayer() {
    const v = activeLayer;
    street?.toggle(v==="district");
    for(const source of studioLights)source.visible=v!=="district";
    canvas.dataset.layer=v;
    updateStreetButton();
    options.onLayer?.(v);
    if (landscape) {
      landscape.group.visible=scenic(v);
      contactTint.visible=v==="support";
      paths.visible=pathsEnabled && (v!=="scenery" || !!current?.ego);
    }
    if (grid) grid.visible = v === "survey";
    if (shadow) shadow.visible = v === "survey";
    if (discs) discs.object.visible = v === "surfels";
    mesh.material.visible = v === "mesh" || v === "survey";
    wire.visible = v === "mesh" || v === "overlay" || v === "survey";
    wire.material.opacity = v === "survey" ? 0.053 : v === "mesh" ? 0.32 : 0.52;
    wire.material.color.set(v === "overlay" ? 0x41eafb : 0xa6c0df);
    for (const points of clouds) {
      points.visible = points.userData.context
        ? v === "context"
        : v === "survey" || (v === "points" && points === clouds[0]);
      points.material.uniforms.cutaway.value = v === "survey" ? 1 : 0;
    }
    if (splats) splats.visible = spark.visible = ["splats", "overlay"].includes(v);
    if (sky) sky.visible = v === "splats" || v === "overlay";
    draw();
  }
  async function loadFull() {
    if (!loadSpark) throw new Error("离线报告仅包含道路几何与轨迹。");
    if (!preview?.assets["background.ply"]) throw new Error("没有与当前道路包和权重匹配的高斯预览。");
    const { SparkRenderer, SplatMesh } = await loadSpark();
    if (dead) return;
    const budget = Math.min(760000, Math.max(180000, Math.round(canvas.width * canvas.height * 0.6)));
    spark = new SparkRenderer({
      renderer,
      onDirty: draw,
      lodSplatCount: budget,
      lodRenderScale: 1.3,
      maxPixelRadius: 400,
    });
    scene.add(spark);
    splats = new SplatMesh({
      url: preview.assets["background.ply"],
      extSplats: true,
      lod: true,
      raycastable: false,
      editable: false,
    });
    splats.visible = false;
    splats.applyMatrix4(new THREE.Matrix4().set(...preview.world_from_gaussian.flat()));
    scene.add(splats);
    await splats.initialized;
    if (dead) return;
    if (!(splats.extSplats?.lodSplats?.numSplats || splats.extSplats?.numSplats)) throw new Error("没有可见的高斯点。");
    sky = await environment(preview);
    if (sky && !dead) scene.add(sky);
    draw();
  }
  let layerToken = 0;
  let extra, discs, discPromise;
  async function initializeScenery(){
    if (!loadScenery || !world.scenery) throw Error("当前世界不包含合成环境。");
    const {loadLandscape,frameLandscape:frame}=await loadScenery();
    const result=await loadLandscape(api("scenery.glb"),world.scenery,abort.signal);
    if (dead) {
      result.dispose();
      return;
    }
    landscape={...result,frame};
    contactTint=new THREE.Mesh(mesh.geometry,new THREE.MeshBasicMaterial({
      color:0x38f6c0,transparent:true,opacity:.38,depthTest:false,depthWrite:false,side:THREE.DoubleSide,
    }));
    contactTint.renderOrder=3;
    contactTint.visible=false;
    scene.add(landscape.group,contactTint);
  }
  async function initializeDistrict(){
    if(!loadDistrict || !world.district)throw Error("没有对应的实景街区。");
    const {attachDistrict}=await loadDistrict();
    if(dead)return;
    const result=await attachDistrict(world,{scene,camera,renderer,signal:abort.signal,invalidate:draw});
    if(dead){result.close();return;}
    street=result;
    streetStatus=null;
  }
  async function layer(v) {
    const token = ++layerToken;
    if(v==="district"){
      streetTask??=initializeDistrict().catch(error=>{streetTask=null;throw error;});
      await streetTask;
    }
    if (scenic(v)){
      sceneryTask??=initializeScenery().catch(error=>{sceneryTask=null;throw error});
      await sceneryTask;
    }
    if (v === "surfels") {
      discPromise ??= loadDiscs(api("surfels.ply"), abort.signal)
        .then((result) => {
          if (dead) {
            release(result.object);
            return;
          }
          discs = result;
          scene.add(discs.object);
          options.onDiscs?.({ hasRGB: discs.hasRGB, maxCount: discs.maxCount });
        })
        .catch((error) => {
          discPromise = null;
          throw error;
        });
      await discPromise;
    }
    if (v === "context") {
      extra ??= load("context")
        .then((geometry) => {
          if (dead) {
            geometry.dispose();
            return;
          }
          const points = cloud(geometry, false, ground, lateral);
          points.userData.context = true;
          points.visible = false;
          clouds.push(points);
          scene.add(points);
        })
        .catch((error) => {
          extra = null;
          throw error;
        });
      await extra;
    }
    if (["overlay", "splats"].includes(v)) {
      loadPromise ??= loadFull();
      await loadPromise;
    }
    if (dead || token !== layerToken) return;
    if ((v === "surfels") !== (activeLayer === "surfels")) {
      ++probeId;
      marker.visible = false;
    }
    if (immersion(v)) marker.visible=false;
    const refit = autoFrame && !following && current?.ego && immersion(activeLayer) !== immersion(v);
    activeLayer = v;
    updateLayer();
    if (refit) frameActors();
  }
  let probeId = 0;
  const marker = new THREE.ArrowHelper(vec(0, 0, 1), vec(), 1.26, 0xf9a132, 0.22, 0.15);
  marker.visible = false;
  marker.traverse((node) => {
    if (node.material) node.material.depthTest = false;
    node.renderOrder = 6;
  });
  scene.add(marker);
  async function probe(hit) {
    const id = ++probeId;
    marker.visible = false;
    draw();
    if (!hit) {
      options.onProbe?.({ message: "未命中接触网格，此处没有可查询的路面。" });
      return;
    }
    const p = hit.point,
      normal = hit.face.normal.clone();
    if (normal.z < 0) normal.negate();
    options.onProbe?.({ message: "正在查询仿真路面…" });
    try {
      const result = await RW.json(RW.url("/api/road/surface", world, { x: p.x, y: p.y }), undefined, abort.signal);
      if (id !== probeId || dead) return;
      if (!result.position) {
        options.onProbe?.({ message: "仿真路面在此处没有覆盖。" });
        return;
      }
      const direction = vec(...result.normal);
      marker.position.set(...result.position);
      marker.setDirection(direction);
      marker.visible = true;
      options.onProbe?.({
        ...result,
        message: "命中接触网格",
        delta: Math.abs(p.z - result.position[2]),
        angle: THREE.MathUtils.radToDeg(normal.angleTo(direction)),
      });
      draw();
    } catch (error) {
      if (id === probeId && !dead) options.onProbe?.({ message: error.message });
    }
  }
  const ray = new THREE.Raycaster();
  let down;
  if (options.onProbe) {
    canvas.addEventListener("pointerdown", (e) => {
      down = e.isPrimary && e.button === 0 ? [e.clientX, e.clientY] : null;
    });
    canvas.addEventListener("pointercancel", () => {
      down = null;
    });
    canvas.addEventListener("pointerup", (e) => {
      if (immersion(activeLayer)) return;
      if (!mesh || !down || !e.isPrimary || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
      const rect = canvas.getBoundingClientRect();
      ray.setFromCamera(
        new THREE.Vector2(
          (2 * (e.clientX - rect.left)) / rect.width - 1,
          1 - (2 * (e.clientY - rect.top)) / rect.height,
        ),
        camera,
      );
      if (activeLayer === "surfels") {
        const cosine = ray.ray.direction.dot(camera.getWorldDirection(vec()));
        const result = discs.probe(ray.ray, camera.near / cosine, camera.far / cosine);
        marker.visible = !!result.hit;
        if (result.hit) {
          marker.position.fromArray(result.hit.point);
          marker.setDirection(vec(...result.hit.normal));
        }
        options.onDiscProbe?.(result);
        draw();
        return;
      }
      probe(ray.intersectObject(mesh, false)[0]);
    });
  }
  function curb() {
    if (!preview?.curb) return;
    autoFrame = false;
    const target = vec(...preview.curb);
    look(target, basis(-9, 2.4, 1.8), 47);
    ray.set(target.clone().add(vec(0, 0, 5)), vec(0, 0, -1));
    probe(ray.intersectObject(mesh, false)[0]);
  }
  function setFrames(data, index = 0) {
    frames = data;
    fleet?.trails(data);
    for (const p of tracks) release(p.group);
    tracks = (multicar ? ["ego"] : roles)
      .map((role) =>
        track(frames, role, tint[role], role === "ego" ? (options.egoHeight ?? 0.59) : (options.actorHeight ?? 0.67)),
      )
      .filter(Boolean);
    for (const item of tracks) paths.add(item.group);
    seek(index);
  }
  // Counterfactuals are visual overlays, never physics or occlusion inputs.
  // Do not keep the last pose visible beyond an early termination.
  function setAlternatives(series) {
    fleet?.alternatives(series);
    for (const alt of alternatives) {
      for (const role of roles) {
        const mesh = alt[role];
        mesh.removeFromParent();
        mesh.material.dispose();
      }
      release(alt.track?.group);
    }
    alternatives = series.map(({ id, frames, color, start = 0 }) => {
      const alt = { id, frames, start };
      for (const role of roles) {
        const obj = new THREE.Mesh(
          vehicles[role].geometry,
          new THREE.MeshBasicMaterial({
            color: role === "ego" ? color : 0xe9903f,
            transparent: true,
            depthWrite: false,
            opacity: role === "ego" ? 0.62 : 0.43,
          }),
        );
        obj.renderOrder = 5;
        obj.visible = false;
        scene.add(obj);
        alt[role] = obj;
      }
      alt.track = track(frames.slice(start), "ego", color, options.egoHeight ?? 0.59);
      if (alt.track) paths.add(alt.track.group);
      return alt;
    });
  }
  function arrange(poses, segments = []) {
    // Editor guides are hypotheses. Use only supported ground and never
    // interpolate a trail through a missing span or unknown vehicle position.
    const frame = {};
    for (const role of roles) {
      const pose = poses[role];
      if (!pose) continue;
      const { x_m: x, y_m: y, yaw_rad: a } = pose;
      const z = ground(x, y);
      if (z !== null && Number.isFinite(a))
        frame[role] = [x, y, z + (role === "ego" ? 0.59 : 0.67), 0, 0, Math.sin(a / 2), Math.cos(a / 2)];
    }
    setFrames([poses.actors ? poses : frame]);
    for (const { points, color } of segments) {
      let section = [];
      const flush = () => {
        if (section.length > 1) {
          const line = path(section, color, 0.16, { dash: 0.46, gap: 0.36 });
          paths.add(line);
          tracks.push({ group: line, seek() {} });
        }
        section = [];
      };
      for (const [x, y] of points) {
        const z = ground(x, y);
        if (z == null) flush();
        else section.push([x, y, z + 0.09]);
      }
      flush();
    }
    draw();
  }
  function seek(index) {
    const previous = current;
    current = frames[index];
    for (const role of roles) {
      const actor = vehicles[role];
      if (!actor) continue;
      const pose = multicar && role === "npc" ? null : current?.[role];
      actor.visible = !!pose;
      if (pose) {
        actor.position.fromArray(pose);
        actor.quaternion.fromArray(pose, 3).normalize();
      }
    }
    for (const p of tracks) p.seek(index);
    for (const alt of alternatives) {
      const other = alt.frames[index];
      for (const role of roles) {
        const pose = multicar && role === "npc" ? null : other?.[role],
          actor = alt[role];
        const ref = current?.[role];
        actor.visible = !!pose && (!ref || pose.some((v, i) => Math.abs(v - ref[i]) > 1e-5));
        if (actor.visible) {
          actor.position.fromArray(pose);
          actor.quaternion.fromArray(pose, 3).normalize();
        }
      }
      alt.pose = other?.ego;
      alt.track?.seek(Math.min(index, alt.frames.length - 1) - alt.start);
    }
    fleet?.seek(current, index);
    shadow?.positionLight();
    if (previous?.ego && current?.ego && following) {
      const delta = vec(...current.ego.slice(0, 3)).sub(vec(...previous.ego.slice(0, 3)));
      controls.target.add(delta);
      camera.position.add(delta);
      controls.update();
    } else if (autoFrame && current?.ego) frameActors();
    draw();
  }
  function destroy() {
    if (dead) return;
    dead = true;
    abort.abort();
    cancelAnimationFrame(renderFrame);
    observer.disconnect();
    controls.dispose();
    street?.close();
    landscape?.dispose();
    fleet?.destroy();
    splats?.removeFromParent();
    splats?.dispose();
    spark?.removeFromParent();
    spark?.dispose();
    sky?.material.uniforms.sky.value.dispose();
    shadow?.light.shadow.dispose();
    release(scene);
    renderer.dispose();
    if (options.assetRoot) renderer.forceContextLoss();
    for (const a of annotations) a.node.remove();
    canvas.remove();
  }
  controls.addEventListener("start", () => {
    autoFrame = false;
    following = false;
    options.onOrbit?.();
  });
  controls.addEventListener("change", draw);
  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    if (dead) return;
    street?.releaseBuffers();
    options.onError?.("图形设备暂不可用，请刷新页面。");
  });
  observer.observe(container);
  resize();
  try {
    const [surface, samples, info, ...actors] = await Promise.all([
      load("mesh"),
      load("points"),
      !ROADWORLD_OFFLINE && ["streetcrafter", "layered"].includes(world.renderer)
        ? RW.json(api("preview")).catch((error) => {
            options.onWarning?.(error.message);
            return null;
          })
        : null,
      ...(options.actors ? roles.map(load) : []),
    ]);
    preview = info;
    surface.computeBoundingBox();
    box = surface.boundingBox;
    if (!box || box.isEmpty()) throw new Error("没有有效接触网格。");
    const extent = box.getSize(vec()).length();
    controls.maxDistance = Math.max(controls.maxDistance, extent * 7);
    camera.far = Math.max(camera.far, controls.maxDistance * 2);
    surface.computeVertexNormals();
    mesh = new THREE.Mesh(
      surface,
      new THREE.MeshStandardMaterial({
        color: 0x394859,
        roughness: 0.95,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      }),
    );
    wire = new THREE.Mesh(
      surface,
      new THREE.MeshBasicMaterial({
        color: 0x75899d,
        wireframe: true,
        transparent: true,
        opacity: 0.065,
        depthWrite: false,
      }),
    );
    wire.renderOrder = 2;
    scene.add(mesh, wire, paths);
    const skyLight = new THREE.HemisphereLight(0xeaf2ff, 0xb6c8da, 1.76);
    skyLight.position.set(0, 0, 1);
    scene.add(skyLight);
    const sun = new THREE.DirectionalLight(0xfffdf4, 2.15);
    sun.position.copy(basis(-0.25, -0.5, 1));
    scene.add(sun);
    studioLights.push(skyLight,sun);
    ground = elevation(surface);
    if (options.gridStep) {
      grid = referenceGrid(box, options.gridStep);
      scene.add(grid);
    }
    if (options.actors) {
      // Only the overview has a display light. Reuse the real support
      // triangles so a shadow can never span an uncovered piece of road.
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      renderer.shadowMap.autoUpdate = false;
      sun.castShadow = true;
      sun.shadow.mapSize.set(768, 768);
      sun.shadow.bias = -0.00012;
      sun.shadow.normalBias = 0.01;
      const receiver = new THREE.Mesh(
        surface,
        new THREE.ShadowMaterial({ color: 0x07122c, opacity: 0.49, depthWrite: false }),
      );
      receiver.position.z = 0.026;
      receiver.renderOrder = 2;
      receiver.receiveShadow = true;
      scene.add(receiver, sun.target);
      const towards = basis(-0.25, -0.5, 1).normalize();
      shadow = {
        light: sun,
        set visible(on) {
          receiver.visible = on;
          sun.castShadow = on;
          renderer.shadowMap.needsUpdate = on;
        },
        positionLight() {
          const p = vehicles.ego,
            q = vehicles.npc;
          if (!p?.visible && !q?.visible) return;
          const a = p.visible ? p.position : q.position,
            b = q.visible ? q.position : a;
          const bounds = new THREE.Box3().setFromPoints([a, b, ...(fleet?.centres() || [])]);
          const half = Math.max(9, bounds.getSize(vec()).length() / 2 + 5);
          sun.target.position.copy(a).lerp(b, 0.5);
          if (multicar) bounds.getCenter(sun.target.position);
          sun.position.copy(sun.target.position).addScaledVector(towards, half + 20);
          Object.assign(sun.shadow.camera, {
            left: -half,
            right: half,
            top: half,
            bottom: -half,
            near: 0.1,
            far: half * 2 + 40,
          });
          sun.shadow.camera.updateProjectionMatrix();
          renderer.shadowMap.needsUpdate = true;
        },
      };
    }
    clouds.push(cloud(samples, false, ground, lateral, !!options.gridStep));
    if (preview?.assets["centres.ply"]) {
      try {
        clouds.push(cloud(await readGeometry(preview.assets["centres.ply"], abort.signal), true, ground, lateral));
      } catch (error) {
        options.onWarning?.(error.message);
      }
    }
    scene.add(...clouds);
    if (options.evidence) {
      markers = registration(options.evidence, box, ground);
      scene.add(markers.group);
    }
    if (options.beam) {
      const { origin, point } = options.beam;
      const beam = new THREE.Group();
      const laser = path([origin, point], 0x2df4e3, 0.068);
      const hit = new THREE.Mesh(
        new THREE.SphereGeometry(0.13, 20, 12),
        new THREE.MeshBasicMaterial({ color: 0xfa347b }),
      );
      hit.position.fromArray(point);
      laser.material.depthTest = hit.material.depthTest = false;
      laser.renderOrder = 6;
      hit.renderOrder = 7;
      beam.add(laser, hit);
      beam.visible = false;
      markers = { comparison: beam };
      scene.add(beam);
    }
    actors.forEach((geometry, i) => {
      geometry.computeVertexNormals();
      const vehicle = new THREE.Mesh(
        geometry,
        new THREE.MeshStandardMaterial({
          vertexColors: true,
          side: THREE.DoubleSide,
          roughness: 0.55,
          metalness: 0.06,
        }),
      );
      vehicle.visible = false;
      vehicle.castShadow = true;
      vehicles[roles[i]] = vehicle;
      scene.add(vehicle);
    });
    updateLayer();
    home();
    Object.assign(controller, {
      preview,
      home,
      nearRoad: () => nearRoad(),
      frameLandscape,
      curb,
      draw,
      layer,
      resize,
      seek,
      setFrames,
      setAlternatives,
      async traffic(doc, settings) {
        if (doc) {
          if (!loadFleet || !vehicles.ego) throw new Error("此视图没有可编辑的交通层。");
          fleetTask ??= loadFleet().then(({ createFleet }) =>
            createFleet({
              scene,
              canvas,
              container,
              controls,
              mesh,
              camera,
              ground,
              ego: vehicles.ego,
              draw,
              signal: abort.signal,
            }),
          );
          try {
            fleet = await fleetTask;
          } catch (e) {
            fleetTask = null;
            throw e;
          }
        }
        multicar = !!doc;
        fleet?.configure(doc, settings);
        fleet?.paths(pathsEnabled);
        draw();
      },
      selectActor(id) {
        fleet?.pick(id);
      },
      sketch(frame) {
        frames = [frame];
        seek(0);
      },
      compose(view = "scene", target) {
        autoFrame = false;
        following = false;
        const positions = [vehicles.ego?.visible && vehicles.ego.position, ...(fleet?.centres() || [])].filter(Boolean);
        if (!positions.length) return home();
        const bounds = new THREE.Box3().setFromPoints(positions);
        const focus = target ? vec(...target) : bounds.getCenter(vec());
        const top = view === "top";
        const diagonal = bounds.getSize(vec()).length();
        const span = target ? 11 : Math.max(19, diagonal + 10);
        const distance =
          Math.max(span / Math.max(camera.aspect, 0.4), top ? span * 0.72 : span * 0.59) /
          (2 * Math.tan(THREE.MathUtils.degToRad(13.5)));
        if (activeLayer==="district" && !top && !target && current?.ego) return frameActors();
        const offset = top ? basis(-0.001, -1, 1e3) :
          activeLayer==="district" ? basis(-.75,-1,2.83) : basis(-0.78, -1.3, 1.01);
        look(focus, offset.normalize().multiplyScalar(distance), 27);
      },
      arrange,
      destroy,
      opticalPose() {
        camera.updateMatrixWorld();
        // Scene camera looks down -Z, optical camera along +Z with Y down.
        const values = camera.matrixWorld
          .clone()
          .scale(vec(1, -1, -1))
          .transpose().elements;
        return [0, 4, 8, 12].map((i) => values.slice(i, i + 4));
      },
      locateRay(measurement) {
        release(optical);
        optical = null;
        for (const a of annotations) a.node.remove();
        annotations = [];
        controls.maxDistance = 560;
        camera.far = 2400;
        camera.updateProjectionMatrix();
        if (!measurement) {
          draw();
          return;
        }
        autoFrame = following = false;
        optical = opticalRays(measurement);
        scene.add(optical);
        const bounds = new THREE.Box3().setFromObject(optical);
        const span = Math.max(4, bounds.getSize(vec()).length());
        const distance = (span * 1.23) / Math.min(1, camera.aspect) / (2 * Math.tan(THREE.MathUtils.degToRad(15)));
        controls.maxDistance = Math.max(560, distance * 1.5);
        camera.far = Math.max(2400, distance * 2 + span);
        const a = vec(...measurement.origin),
          b = vec(...measurement.points.at(-1)).sub(a);
        const side = Math.atan2(b.y, b.x) - Math.PI * (camera.aspect < 1 ? 0.31 : 0.62);
        const notes = [
          [measurement.origin, "镜头", ""],
          [measurement.points.at(-1), measurement.label, "estimate"],
        ];
        annotations = notes.map(([at, title, type]) => {
          const node = RW.text("span", title, "optical-label " + type);
          container.append(node);
          return { node, point: vec(...at) };
        });
        look(
          bounds.getCenter(vec()),
          vec(Math.cos(side), Math.sin(side), 0.66).normalize().multiplyScalar(distance),
          30,
        );
      },
      lanes(report, shift = 0, zoom = false, crossing = null) {
        if (!report) {
          if (alignment) alignment.total.visible = false;
          draw();
          return;
        }
        if (!alignment) {
          alignment = alignmentLayer(report, ground);
          scene.add(alignment.total);
        }
        alignment.total.visible = true;
        alignment.displace(shift, crossing);
        if (zoom && !alignment.box.isEmpty()) {
          autoFrame = false;
          const span = alignment.box.getSize(vec()).length();
          const distance =
            Math.max(18, Math.max(1.08 / camera.aspect, 0.79) * span) / (2 * Math.tan(THREE.MathUtils.degToRad(10.5)));
          look(
            alignment.box.getCenter(vec()).add(vec(0, 0, 1.1)),
            basis(-1.1, -1.4, 1.34).normalize().multiplyScalar(distance),
            21,
          );
        }
        draw();
      },
      focusPoint(point) {
        autoFrame = false;
        look(vec(...point), basis(-7, -6, 12), 31);
      },
      focusBeam() {
        if (!options.beam) return;
        autoFrame = false;
        following = false;
        const { origin, point } = options.beam;
        const start = vec(...(current?.ego?.slice(0, 3) || origin)),
          finish = vec(...(current?.npc?.slice(0, 3) || point));
        const span = start.distanceTo(finish) + 7.5;
        const distance =
          Math.max(8.9, span / Math.max(camera.aspect, 0.25)) / (2 * Math.tan(THREE.MathUtils.degToRad(16.5)));
        look(
          start.lerp(finish, 0.5).add(vec(0, 0, 0.81)),
          basis(-0.42, -1.19, 0.61).normalize().multiplyScalar(distance),
          33,
        );
      },
      getGround(x, y) {
        ground ??= elevation(surface);
        return ground(x, y);
      },
      density(on) {
        discs?.density(on);
        draw();
      },
      zoom(factor) {
        autoFrame = false;
        const delta = camera.position.clone().sub(controls.target);
        camera.position.copy(controls.target).add(delta.multiplyScalar(factor));
        controls.update();
        draw();
      },
      follow(on) {
        following = on;
        autoFrame = false;
        if (on) frameActors(true);
        else home();
      },
      paths(on) {
        pathsEnabled = on;
        paths.visible = pathsEnabled;
        draw();
      },
      compare(on) {
        if (markers) {
          markers.comparison.visible = on;
          draw();
        }
      },
    });
    if(streetButton){
      camera.far=Math.max(camera.far,23000);
      camera.near=.205;
      camera.updateProjectionMatrix();
      const show=async()=>{
        if(streetButton.disabled || dead)return;
        if(activeLayer==="district" && streetStatus?.bad){
          streetWarning=false;
          street.retry();
          return;
        }
        streetButton.disabled=true;
        streetButton.setAttribute("aria-busy","true");
        try{
          await layer(activeLayer==="district"?"survey":"district");
        }catch(error){
          if(!dead)options.onWarning?.("无法显示街景，几何视图可用。"+error.message);
        }finally{
          updateStreetButton();
          streetButton.disabled=false;
        }
      };
      streetButton.hidden=false;
      streetButton.addEventListener("click",show,{signal:abort.signal});
      streetButton.dataset.street="true";
      await show();
    }
    return controller;
  } catch (error) {
    destroy();
    throw error;
  }
}
