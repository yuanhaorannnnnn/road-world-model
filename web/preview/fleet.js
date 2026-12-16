// Local PBR shells, independent of the measurement passes. Positions use
// native right-handed Z-up centres, never glTF's default world rotation.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { path, release, track } from "./geometry.js";

const vec = (...xyz) => new THREE.Vector3(...xyz);
const egoID = 2;
const shade = (hex) => new THREE.Color(hex).lerp(new THREE.Color(0x152840), 0.27).getStyle();

// Linear light, warm white softbox above and a cool horizon for reflection.
// This is editor illumination only, not inferred lighting of the road scan.
function studio() {
  const W = 256,
    H = 128,
    rgba = new Uint16Array(W * H * 4);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const n = y / H,
        u = x / W,
        lobe = 6 * Math.exp(-Math.pow((n - 0.72) * 18, 2)) * ((u > 0.28 && u < 0.45) || (u > 0.72 && u < 0.95) ? 1 : 0);
      const horizon = 0.52 * Math.exp(-Math.pow((n - 0.53) * 32, 2));
      const gradient = 0.11 + 0.52 * n * n;
      const values = [
        gradient * 0.87 + lobe + horizon,
        gradient * 0.94 + lobe + horizon,
        gradient * 1.17 + lobe + horizon,
        1,
      ];
      for (let i = 0; i < 4; i++) rgba[(y * W + x) * 4 + i] = THREE.DataUtils.toHalfFloat(values[i]);
    }
  const env = new THREE.DataTexture(rgba, W, H, THREE.RGBAFormat, THREE.HalfFloatType);
  env.mapping = THREE.EquirectangularReflectionMapping;
  env.needsUpdate = true;
  return env;
}

function marker(size) {
  const box = new THREE.Group(),
    a = size[0] * 0.5 + 0.3,
    b = size[1] * 0.5 + 0.25;
  for (const i of [-1, 1])
    for (const j of [-1, 1]) {
      box.add(
        path(
          [
            [i * (a - 0.72), j * b, 0.18],
            [i * a, j * b, 0.18],
            [i * a, j * (b - 0.65), 0.18],
          ],
          0x70e4ff,
          0.117,
        ),
      );
    }
  const pivot = new THREE.Mesh(
    new THREE.SphereGeometry(0.28, 20, 12),
    new THREE.MeshBasicMaterial({ color: 0x4ad9ff }),
  );
  pivot.position.set(a + 1.06, 0, 0.32);
  const dot = new THREE.Mesh(
    new THREE.TorusGeometry(0.305, 0.051, 10, 36),
    new THREE.MeshBasicMaterial({ color: 0xffffff }),
  );
  pivot.add(dot);
  box.add(
    pivot,
    path(
      [
        [a, 0, 0.31],
        [a + 1, 0, 0.31],
      ],
      0x70e4ff,
      0.08,
    ),
  );
  box.userData.pivot = pivot;
  return box;
}
function place(object, p) {
  object.visible = !!p;
  if (!p) return;
  object.position.fromArray(p);
  object.quaternion.fromArray(p, 3).normalize();
  object.updateMatrixWorld();
}

export async function fleetModels(signal) {
  const r = await fetch("/preview/fleet.glb", { signal });
  if (!r.ok) throw new Error("未能读取本地车型库。");
  const asset = await new GLTFLoader().parseAsync(await r.arrayBuffer(), "");
  if (signal.aborted) {
    release(asset.scene);
    throw new DOMException("已关闭视图", "AbortError");
  }
  return {asset,models:new Map(asset.scene.children.map((obj) => [obj.name, obj]))};
}

export function vehicleShell(models,spec,environment) {
  const obj=models.get(spec.model || "saloon")?.clone(true);
  if (!obj) throw new Error("找不到车辆几何。");
  const box=obj.userData.box_m;
  if(!box || box.length!==3)throw new Error("本地模型缺少实际尺寸。");
  obj.scale.fromArray(spec.size_m.map((v,i)=>v/box[i]));
  obj.traverse(m=>{
    if(!m.isMesh)return;
    m.castShadow=true;
    m.material=m.material.clone();
    if(m.material.name==="Enamel")m.material.color.set(spec.paint);
    if(environment)m.material.envMap=environment;
    m.material.envMapIntensity=1.08;
    m.material.side=THREE.DoubleSide;
  });
  return obj;
}

export async function createFleet({ scene, canvas, container, controls, mesh, camera, ground, ego, draw, signal }) {
  const {asset,models}=await fleetModels(signal);
  const environment = studio();
  const group = new THREE.Group();
  const routes = new THREE.Group();
  scene.add(group, routes);
  let selected = null,
    options = {},
    specs = [],
    items = [],
    actions,
    drag,
    paths = [],
    ghosts = [],
    moved = false;
  const ray = new THREE.Raycaster(),
    plane = new THREE.Plane(vec(0, 0, 1), 0);
  const hit = (e) => {
    const b = canvas.getBoundingClientRect();
    ray.setFromCamera(
      new THREE.Vector2((2 * (e.clientX - b.left)) / b.width - 1, 1 - (2 * (e.clientY - b.top)) / b.height),
      camera,
    );
  };
  const projected = () => ray.ray.intersectPlane(plane, vec());
  const pointer = (event) => {
    if (event.button !== 0 || !event.isPrimary || drag) return;
    hit(event);
    const ring = items.find((i) => i.ring?.visible && ray.intersectObject(i.ring.userData.pivot, true).length);
    const match = ring || items.find((i) => i.car.visible && ray.intersectObject(i.proxy, false).length);
    if (!match) return;
    const pos = match.car.position.clone();
    plane.constant = -pos.z;
    const origin = projected();
    if (!origin) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    controls.enabled = false;
    canvas.setPointerCapture(event.pointerId);
    const { id } = match.spec;
    moved = false;
    drag = {
      id,
      pointer: event.pointerId,
      spin: !!ring,
      pos,
      origin,
      x: event.clientX,
      y: event.clientY,
      allow: options.canMove?.(id),
    };
    options.select?.(id);
    if (!drag) return;
    canvas.style.cursor = "grabbing";
  };
  function move(event) {
    if (event.pointerId !== drag?.pointer) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    if (!drag.allow) return;
    if (!moved && Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 3) return;
    hit(event);
    const p = projected();
    if (!p) return;
    let data;
    if (drag.spin) {
      data = { yaw_rad: Math.atan2(p.y - drag.pos.y, p.x - drag.pos.x) };
    } else {
      const to = p.sub(drag.origin).add(drag.pos);
      data = { x_m: to.x, y_m: to.y };
      if (ground(to.x, to.y) === null) {
        canvas.style.cursor = "not-allowed";
        options.unsupported?.();
        return;
      }
      canvas.style.cursor = "grabbing";
    }
    moved = true;
    options.preview?.(drag.id, data);
  }
  function finish(event) {
    if (event.pointerId !== drag?.pointer) return;
    const restore = event.type !== "pointerup";
    const id = drag.id;
    drag = null;
    canvas.style.cursor = "";
    controls.enabled = true;
    if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
    if (moved) options.commit?.(id, restore);
    moved = false;
  }
  function clean() {
    actions?.abort();
    for (const { car, tag, ring, proxy } of items) {
      tag?.remove();
      if (ring) release(ring);
      if (car !== ego)
        car.traverse((o) => {
          if (o.isMesh) o.material.dispose();
        });
      if (proxy) release(proxy);
    }
    for (const g of ghosts) release(g.box);
    ghosts = [];
    items = [];
    group.clear();
    selected = null;
    for (const p of paths) release(p.group);
    paths = [];
  }
  function configure(doc, settings = {}) {
    clean();
    options = settings;
    specs = doc?.actors || [];
    if (!doc) return;
    actions = new AbortController();
    if (options.select) {
      for (const [type, fn] of Object.entries({
        pointerdown: pointer,
        pointermove: move,
        pointerup: finish,
        pointercancel: finish,
        lostpointercapture: finish,
      }))
        canvas.addEventListener(type, fn, { signal: actions.signal, capture: true });
    }
    const actors = options.ego
      ? [{ id: egoID, name: "自车", paint: "#205bef", size_m: [4.5, 1.72, 1.32] }, ...specs]
      : specs;
    for (const spec of actors) {
      const isEgo = spec.id === egoID;
      const obj = isEgo ? ego : vehicleShell(models,spec,environment);
      if (!obj) throw new Error("找不到车辆几何。");
      if (!isEgo) {
        obj.visible = false;
        group.add(obj);
      }
      const item = { car: obj, spec };
      if (options.select) {
        item.ring = marker(spec.size_m);
        item.ring.visible = false;
        item.proxy = new THREE.Mesh(
          new THREE.BoxGeometry(...spec.size_m),
          new THREE.MeshBasicMaterial({ visible: false }),
        );
        group.add(item.ring, item.proxy);
      }
      const tag = document.createElement(options.select ? "button" : "span");
      tag.textContent =
        specs.length > 5 && !isEgo
          ? "#" + spec.id
          : Array.from(spec.name).length > 9
            ? Array.from(spec.name).slice(0, 8).join("") + "…"
            : spec.name;
      tag.title = spec.name;
      tag.style.setProperty("--paint", shade(spec.paint));
      tag.className = "rw-actor";
      tag.dataset.actor = spec.id;
      tag.hidden = true;
      if (options.select) tag.onclick = () => options.select(spec.id);
      container.append(tag);
      items.push({ ...item, tag });
    }
  }
  function position() {
    for (const { car, spec, tag, ring, proxy } of items) {
      if (proxy) {
        proxy.visible = car.visible;
        if (car.visible) {
          proxy.position.copy(car.position);
          proxy.quaternion.copy(car.quaternion);
          proxy.updateMatrixWorld();
        }
        ring.visible = car.visible && spec.id === selected && spec.behavior !== "merge" && !!options.canMove?.(spec.id);
        if (ring.visible) {
          ring.position.copy(car.position);
          ring.position.z = ground(car.position.x, car.position.y) ?? car.position.z - spec.size_m[2] / 2;
          ring.quaternion.copy(car.quaternion);
          ring.updateMatrixWorld();
        }
      }
      if (tag) tag.dataset.selected = String(selected === spec.id);
    }
  }
  function project() {
    if (!items.length) return;
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      placed = [];
    for (const item of [...items].sort((a, b) => Number(b.spec.id === selected) - Number(a.spec.id === selected))) {
      const { car, tag, spec } = item;
      if (!car.visible) {
        tag.hidden = true;
        continue;
      }
      const p = car.position.clone();
      p.z += spec.size_m[2] * 0.65;
      p.project(camera);
      const x = ((p.x + 1) * w) / 2,
        y = ((1 - p.y) * h) / 2;
      tag.hidden = p.z > 1 || p.z < -1 || x < 8 || y < 32 || x > w - 8 || y > h + 16;
      if (tag.hidden) continue;
      const half = tag.offsetWidth / 2;
      const left = Math.max(half + 6, Math.min(w - half - 6, x));
      let top = y - 15;
      for (
        let i = 0;
        i < 3 && placed.some((b) => Math.abs(b.x - left) < half + b.half + 4 && Math.abs(b.y - top) < 30);
        i++
      )
        top -= 31;
      if (top < 26 || (spec.id !== selected && y - top > 87)) {
        tag.hidden = true;
        continue;
      }
      tag.style.left = left + "px";
      tag.style.top = top + "px";
      tag.style.setProperty("--stem", Math.max(4, y - top - 2) + "px");
      placed.push({ x: left, y: top, half });
    }
  }
  function trails(frames) {
    for (const p of paths) release(p.group);
    paths = [];
    if (!frames[0]?.actors || frames.length < 2) return;
    for (const spec of specs) {
      const poses = frames.map((f) => ({ p: f.actors[spec.id]?.pose }));
      if (poses.some((f) => !f.p)) continue;
      const t = track(poses, "p", spec.paint, spec.size_m[2] / 2);
      if (t) {
        paths.push(t);
        routes.add(t.group);
      }
    }
  }
  function alternatives(series) {
    for (const g of ghosts) release(g.box);
    ghosts = [];
    for (const { frames, color } of series)
      for (const spec of specs) {
        if (!frames[0]?.actors) continue;
        const geom = new THREE.BoxGeometry(...spec.size_m);
        const box = new THREE.LineSegments(
          new THREE.EdgesGeometry(geom),
          new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.78 }),
        );
        geom.dispose();
        box.visible = false;
        ghosts.push({ box, frames, id: spec.id });
        group.add(box);
      }
  }
  function seek(frame, index) {
    for (const { car, spec } of items) if (car !== ego) place(car, frame?.actors?.[spec.id]?.pose);
    for (const p of paths) p.seek(index);
    for (const g of ghosts) {
      const ref = frame?.actors?.[g.id]?.pose,
        pose = g.frames[index]?.actors?.[g.id]?.pose;
      place(g.box, pose && (!ref || pose.some((x, i) => Math.abs(x - ref[i]) > 0.00001)) ? pose : null);
    }
    position();
  }
  return {
    configure,
    project,
    seek,
    trails,
    alternatives,
    pick(id) {
      selected = id;
      position();
      draw();
    },
    centres() {
      return items.filter((i) => i.car.visible).map((i) => i.car.position);
    },
    paths(value) {
      routes.visible = value;
    },
    destroy() {
      clean();
      routes.removeFromParent();
      group.removeFromParent();
      environment.dispose();
      release(asset.scene);
    },
  };
}
