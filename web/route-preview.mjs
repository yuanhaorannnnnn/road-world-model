// Metric projection in the tangent frame. Only the service knows the road curve.
import { pick, mark, routeBlock, routed } from "./traffic-model.mjs";

export function requestAlignment(doc, id, available) {
  const traffic = structuredClone(doc);
  const actor = pick(traffic, id);
  if (!actor) throw new Error("未找到这辆车。");
  const issue = routeBlock(actor, available);
  if (issue) throw new Error(issue);
  actor.path = "route";
  return { traffic, id };
}

export function checkedPreview(original, id, world, result) {
  const current = pick(original, id);
  const { traffic, alignment: a, geometry: g } = result;
  const target = traffic && pick(traffic, id);
  const same = (p, q) => p && q && ["x_m", "y_m"].every((k) => Number.isFinite(p[k]) && p[k] === q[k]);
  if (
    !current ||
    a?.id !== id ||
    world.id !== result.world ||
    world.version !== result.version ||
    !target ||
    !routed(target) ||
    !same(a.before, current.pose) ||
    !same(a.before, a.after) ||
    !same(a.after, target.pose) ||
    current.pose.yaw_rad !== a.before.yaw_rad ||
    target.pose.yaw_rad !== a.after.yaw_rad ||
    ![a.before.yaw_rad, a.after.yaw_rad, a.delta_yaw_rad, a.station_m, a.offset_m].every(Number.isFinite)
  )
    throw new Error("校准结果与所选世界、车辆或起点不一致。请重新预览。");
  const path = g?.path_xy_m;
  if (
    !Array.isArray(path) ||
    path.length < 1 ||
    path.length > 65 ||
    !Array.isArray(g.reference_xy_m) ||
    path.length !== g.reference_xy_m.length ||
    ![...path, ...g.reference_xy_m].every((p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite)) ||
    path[0][0] !== a.before.x_m ||
    path[0][1] !== a.before.y_m ||
    !Number.isFinite(g.span_m) ||
    g.span_m < 0 ||
    g.span_m > 32
  )
    throw new Error("没有完整的参考轨迹预览，未修改场景。");
  return { before: original, id, traffic, alignment: a, geometry: g };
}
export function acceptPreview(doc, id, checked, follow) {
  if (!checked || doc !== checked.before || id !== checked.id) throw new Error("草稿或选中车辆已改变，请重新预览。");
  if (follow && !checked.geometry.span_m) throw new Error("前方已无可用轨迹。");
  const next = structuredClone(checked.traffic);
  const a = pick(next, id);
  if (!follow) delete a.path;
  if (routed(a) !== routed(pick(doc, id)) || checked.alignment.delta_yaw_rad !== 0) mark(a);
  return next;
}

export function plot({ alignment: a, geometry: g }) {
  const { x_m, y_m, yaw_rad } = a.after;
  const c = Math.cos(yaw_rad),
    s = Math.sin(yaw_rad);
  function local([x, y]) {
    return [(x - x_m) * c + (y - y_m) * s, (x - x_m) * s - (y - y_m) * c];
  }
  const path = g.path_xy_m.map(local),
    ref = g.reference_xy_m.map(local);
  // Reserve space for the original heading and vehicle. Y on screen points down.
  const bounds = [...path, ...ref, [-5, -4], [7, 4]];
  const xx = bounds.map((p) => p[0]),
    yy = bounds.map((p) => p[1]);
  const scale = Math.min(480 / (Math.max(...xx) - Math.min(...xx)), 136 / (Math.max(...yy) - Math.min(...yy)));
  const x = 264 - ((Math.max(...xx) + Math.min(...xx)) * scale) / 2;
  const y = 86 - ((Math.max(...yy) + Math.min(...yy)) * scale) / 2;
  const line = (points) =>
    points.map(([u, v]) => (x + u * scale).toFixed(2) + "," + (y + v * scale).toFixed(2)).join(" ");
  return { x, y, scale, reference: line(ref), offset: line(path), turn: (a.delta_yaw_rad * 180) / Math.PI };
}
