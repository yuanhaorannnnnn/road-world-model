// Pure operations on a metre-based scene. A sketch is not a simulation.
// Reactive cars and the physical ego stay pinned until PhysX is run.
import {preset} from './traffic-events.mjs';
export const EGO = 2;
export const policies = { cruise: "匀速", yield: "跟驰", idm: "IDM", keys: "轨迹", parked: "静止", ego: "自车", merge: "切入", sequence: "事件" };
export const paint = ["#2671bb", "#9a78c6", "#d47739", "#189989", "#5e7d97", "#b74a65"];
export const actors = (doc) => [
  { id: EGO, name: "自车", paint: "#205bef", pose: doc.ego, behavior: "ego", size_m: [4.5, 1.72, 1.32] },
  ...doc.actors,
];
export const pick = (doc, id) => actors(doc).find((a) => a.id === id);
export const time = (seconds) => Math.round(seconds * 100) / 100;
export const coord = (p) => ({ x_m: p.x_m, y_m: p.y_m, yaw_rad: p.yaw_rad });
export const angle = (a) => Math.atan2(Math.sin(a), Math.cos(a));
export const locate = (p, d, side = 0) => ({
  x_m: p.x_m + d * Math.cos(p.yaw_rad) - side * Math.sin(p.yaw_rad),
  y_m: p.y_m + d * Math.sin(p.yaw_rad) + side * Math.cos(p.yaw_rad),
  yaw_rad: p.yaw_rad,
});
export const mark = (item) => {
  if (item.source) item.source.edited = true;
};
const epsilon = 1e-7;
export function neighbours(item, t, exact = false) {
  const keys = item.keys || [];
  const stamp = (k) => (exact ? k.time_s : time(k.time_s));
  const at = keys.findIndex((k) => stamp(k) >= t - epsilon);
  const on = at >= 0 && Math.abs(t - stamp(keys[at])) < epsilon;
  const previous = at < 0 ? keys.at(-1) : at > 0 ? keys[at - 1] : null;
  return { index: on ? at : -1, previous, next: at < 0 ? null : keys[at + Number(on)] };
}
export const following = (a) => ["yield", "idm"].includes(a.behavior);
export const routed = (a) => a.path === "route";
export const routeMode = (mode) => ["cruise", "sequence", "idm"].includes(mode);
export function routeBlock(a, available) {
  if (!available) return "这条道路缺少有向参考轨迹";
  if (!routeMode(a.behavior)) return "可用于匀速、IDM 跟驰或调速事件";
  if (a.events?.some((e) => e.action.kind !== "speed")) return "横移事件与沿轨迹行驶不兼容";
  return "";
}
export function preview(a, t) {
  if (routed(a)) return { ...a.pose };
  if (a.behavior === "cruise") return locate(a.pose, a.speed_mps * t);
  if (a.behavior !== "keys") return { ...a.pose };
  const { index, previous, next } = neighbours(a, t, true);
  if (index >= 0) return coord(a.keys[index]);
  if (!previous || !next) return null;
  const f = (t - previous.time_s) / (next.time_s - previous.time_s);
  return {
    x_m: previous.x_m + (next.x_m - previous.x_m) * f,
    y_m: previous.y_m + (next.y_m - previous.y_m) * f,
    yaw_rad: angle(previous.yaw_rad + f * angle(next.yaw_rad - previous.yaw_rad)),
  };
}
export function move(doc, item, t, delta) {
  if (routed(item)) throw new Error("请先解除跟路，再调整起点。");
  const key = item.behavior === "keys";
  if (!key && t !== 0) throw new Error("返回起点，或选择关键帧轨迹。");
  const pos = { ...(preview(item, t) || coord(item.keys.at(-1))), ...delta };
  if (item.behavior === "merge") pos.yaw_rad = doc.ego.yaw_rad;
  if (item.id === EGO && "yaw_rad" in delta) {
    for (const a of doc.actors)
      if (a.behavior === "merge") {
        a.pose.yaw_rad = pos.yaw_rad;
        mark(a);
      }
  }
  if (!t) Object.assign(item.pose, pos);
  if (key) {
    const { index } = neighbours(item, t);
    if (index !== -1) item.keys[index] = { ...item.keys[index], ...delta };
    else {
      item.keys.push({ ...pos, time_s: t });
      item.keys.sort((a, b) => a.time_s - b.time_s);
    }
  }
  mark(item);
}
export function behavior(doc, item, next) {
  if (item.behavior === next) return;
  if (routed(item) && !routeMode(next)) throw new Error("请先解除跟路，再切换这项行为。");
  if (next === "sequence" && item.initial_mps != null) item.speed_mps = item.initial_mps;
  if (!["yield", "idm"].includes(next)) delete item.initial_mps;
  delete item.events;
  if (next === "sequence") item.events = preset(EGO, doc.duration_s);
  delete item.trigger_m;
  delete item.change_s;
  if (next === "merge") {
    const { x_m: x, y_m: y, yaw_rad: yaw } = doc.ego;
    const distance = (item.pose.x_m - x) * Math.cos(yaw) + (item.pose.y_m - y) * Math.sin(yaw);
    item.trigger_m = Math.min(100, Math.max(0.5, time(distance * 0.8)));
    item.change_s = Math.max(0.5, Math.min(3, time(doc.duration_s * 0.5)));
    item.pose.yaw_rad = yaw;
    if (!item.speed_mps) item.speed_mps = 4;
  }
  if (next === "keys") {
    const dest = locate(item.pose, item.speed_mps * doc.duration_s);
    item.keys = [
      { time_s: 0, ...item.pose },
      { time_s: doc.duration_s, ...dest },
    ];
  } else item.keys = [];
  item.behavior = next;
  if (next === "parked") item.speed_mps = 0;
  mark(item);
}
function distant(p, item) {
  const a = item.pose,
    dx = p.x_m - a.x_m,
    dy = p.y_m - a.y_m,
    c = Math.cos(a.yaw_rad),
    s = Math.sin(a.yaw_rad);
  return (
    Math.abs(c * dx + s * dy) > (4.3 + item.size_m[0]) / 2 + 0.6 ||
    Math.abs(c * dy - s * dx) > (1.76 + item.size_m[1]) / 2 + 0.45
  );
}
export function suggest(doc, road, styles) {
  const list = actors(doc);
  let id = 1;
  while (list.some((a) => a.id === id)) id++;
  for (const d of [8, 14, 23, 29, 35, 0, -7, -14, 5, 20, 42]) {
    for (const side of [3.45, -3.45, 0, 6.9, -6.9]) {
      const p = locate(doc.ego, d, side);
      if (road(p.x_m, p.y_m) == null || !list.every((a) => distant(p, a))) continue;
      return {
        id,
        name: "车辆 " + id,
        model: "saloon",
        behavior: "parked",
        pose: p,
        size_m: [...styles.saloon],
        paint: paint[list.length % paint.length],
        speed_mps: 0,
        headway_s: 1.4,
        gap_m: 2,
        keys: [],
      };
    }
  }
  throw new Error("附近没有找到空闲位置。请先移动已有车辆。");
}
export function sketch(doc, t, road) {
  const frame = { ego: null, npc: null, actors: {}, missing: [] };
  for (const a of actors(doc)) {
    const p = preview(a, t);
    const z = p ? road(p.x_m, p.y_m) : null;
    if (z == null) {
      frame.missing.push(a.name);
      continue;
    }
    const lift = a.id === EGO ? 0.59 : a.size_m[2] / 2;
    const pose = [p.x_m, p.y_m, z + lift, 0, 0, Math.sin(p.yaw_rad / 2), Math.cos(p.yaw_rad / 2)];
    if (a.id === EGO) frame.ego = pose;
    else frame.actors[a.id] = { pose };
  }
  return frame;
}
export function guides(doc, road) {
  const out = [];
  for (const a of doc.actors) {
    if (routed(a) || !["keys", "cruise"].includes(a.behavior)) continue;
    const stamps = new Set((a.keys || []).filter((k) => k.time_s <= doc.duration_s).map((k) => k.time_s));
    for (let i = 0; i <= 120; i++) stamps.add((doc.duration_s * i) / 120);
    let path = [];
    const flush = () => {
      if (path.length > 1) out.push({ points: path, color: a.paint });
      path = [];
    };
    for (const t of [...stamps].sort((a, b) => a - b)) {
      const p = preview(a, t);
      if (!p || road(p.x_m, p.y_m) == null) {
        flush();
        continue;
      }
      if (path.length) {
        const [x, y] = path.at(-1);
        if (Math.hypot(p.x_m - x, p.y_m - y) < 0.005) continue;
      }
      path.push([p.x_m, p.y_m]);
    }
    flush();
  }
  return out;
}
export function packet(world, traffic) {
  return { schema: "roadworld.traffic-scene.v1", world: world.id, version: world.version, traffic };
}
export function unpack(world, data) {
  if (data?.schema !== "roadworld.traffic-scene.v1" || data.world !== world.id || data.version !== world.version)
    throw new Error("场景与当前道路版本不同，请在原世界打开。");
  return data.traffic;
}
export class Revisions {
  constructor(initial) {
    this.doc = initial;
    this.before = [];
    this.after = [];
  }
  push(next) {
    if (JSON.stringify(this.doc) === JSON.stringify(next)) return false;
    this.before.push(this.doc);
    if (this.before.length > 40) this.before.shift();
    this.after = [];
    this.doc = next;
    return true;
  }
  undo() {
    if (this.before.length) {
      this.after.push(this.doc);
      this.doc = this.before.pop();
    }
  }
  redo() {
    if (this.after.length) {
      this.before.push(this.doc);
      this.doc = this.after.pop();
    }
  }
}
