// Operations on scene documents. The server owns validation and actual trigger times.
export const MAX_EVENTS = 8,
  MAX_GROUPS = 4,
  MAX_TERMS = 4;
export const metrics = {
  clock: "仿真时刻",
  elapsed: "等待时间",
  speed: "车速",
  range: "中心距",
  longitudinal: "相对纵距",
};
export const status = {
  completed: "已完成",
  interrupted: "执行中断",
  untriggered: "未触发",
  blocked: "前序未完成",
  unobserved: "无后续采样",
};
export const unit = (metric) => (["elapsed", "clock"].includes(metric) ? "s" : metric === "speed" ? "m/s" : "m");
export const rule = (term) => (term.op === "lte" ? "≤" : "≥");
export function condition(metric, ego, duration) {
  switch (metric) {
    case "elapsed":
    case "clock":
      return { metric, value: Math.min(duration, 0.5) };
    case "speed":
      return { metric, reference: ego, op: "gte", value: 2 };
    case "longitudinal":
    case "range":
      return { metric, reference: ego, op: "lte", value: 12 };
    default:
      throw new Error("条件类型无效");
  }
}
export function nextEvent(duration) {
  return {
    when: [[{ metric: "elapsed", value: Math.min(0.3, Math.max(0, duration - 1)) }]],
    hold_s: 0,
    action: { kind: "speed", speed_mps: 4, duration_s: Math.min(duration, 1) },
  };
}
export function preset(ego, duration) {
  if (duration < 3) return [nextEvent(duration)];
  return [
    {
      when: [[condition("clock", ego, duration), condition("speed", ego, duration)]],
      hold_s: 0.2,
      action: { kind: "speed", speed_mps: 1, duration_s: 1 },
    },
    nextEvent(duration),
  ];
}
export function referencedBy(doc, id) {
  return doc.actors.filter(
    (a) => a.id !== id && a.events?.some((e) => e.when.some((g) => g.some((t) => t.reference === id))),
  );
}
export function removeActor(doc, id) {
  const sources = referencedBy(doc, id);
  if (sources.length)
    throw new Error(sources.map((a) => a.name).join("、") + " 的事件仍引用这辆车。请先更改参考车辆。");
  return { ...doc, actors: doc.actors.filter((a) => a.id !== id) };
}
export function actionTitle(a) {
  if (a.kind === "speed") return "调速至 " + (a.speed_mps ?? "—") + " m/s";
  return (a.left_m < 0 ? "向右 " : "向左 ") + (Number.isFinite(a.left_m) ? Math.abs(a.left_m) : "—") + " m";
}
export function actionSpeed(actor, i) {
  for (let j = i - 1; j >= 0; --j) {
    const a = actor.events[j].action;
    if (a.kind === "speed") return a.speed_mps;
  }
  return actor.speed_mps;
}
export function rearrange(rows, index, op, duration) {
  if (!rows[index]) return index;
  if (op === "add" || op === "copy") {
    if (rows.length >= MAX_EVENTS) return index;
    const added = op === "add" ? nextEvent(duration) : structuredClone(rows[index]);
    const target = op === "add" ? rows.length : index + 1;
    rows.splice(target, 0, added);
    return target;
  }
  if (op === "remove") {
    if (rows.length > 1) rows.splice(index, 1);
    return Math.min(index, rows.length - 1);
  }
  if (op !== "up" && op !== "down") return index;
  const target = index + (op === "up" ? -1 : 1);
  if (!rows[target]) return index;
  [rows[target], rows[index]] = [rows[index], rows[target]];
  return target;
}
export function withBrake(doc) {
  const variants = doc.variants || [];
  return variants.find((v) => v.action.at_ms === 400 && v.action.policy === "brake");
}
export function addBrake(doc) {
  if (withBrake(doc)) return;
  const variants = (doc.variants ||= []);
  if (doc.duration_s <= 0.4 || variants.length >= 6) throw new Error("需要超过 0.40 s 的场景和空闲的对照名额。");
  let name = "提前制动",
    index = 1;
  while (variants.some((v) => v.name === name)) name = "提前制动 " + ++index;
  variants.push({ name, action: { at_ms: 400, policy: "brake" } });
}
export function termName(t, names) {
  const reference = names.get(t.reference);
  const who = reference || "车辆 " + t.reference;
  if (t.metric === "speed") return reference === "自车" ? "自车纵速" : who + "车速";
  if (t.metric === "range") return "与" + who + "的中心距";
  if (t.metric === "longitudinal") return "相对" + who + "纵距";
  return metrics[t.metric];
}
// A rounded value must not change which side of an inclusive threshold it is on.
export function observed(v, threshold) {
  const short = Number(v.toFixed(3));
  return Math.sign(short - threshold) === Math.sign(v - threshold) ? String(short) : String(v);
}
export function explainMissing(item, row, names) {
  if (row.status !== "untriggered")
    return {
      unobserved: "前序结束后没有可继续判定的物理步。",
      blocked: "等待前一个事件完成，尚未开始判断。",
    }[row.status];
  return item.when
    .map((g, i) => {
      const w = row.groups[i];
      const never = [];
      for (const [j, t] of g.entries()) {
        const lower = t.op === "lte";
        const limit = lower ? w.minimum[j] : w.maximum[j];
        if (lower ? limit <= t.value : limit >= t.value) continue;
        never.push(
          termName(t, names) +
            (lower ? "最低 " : "最高 ") +
            observed(limit, t.value) +
            " " +
            unit(t.metric) +
            "，要求 " +
            rule(t) +
            " " +
            t.value +
            " " +
            unit(t.metric),
        );
      }
      const reason = never.length
        ? never.join("。")
        : w.longest_s == null
          ? "各项从未同时成立"
          : "最长连续成立 " + w.longest_s.toFixed(2) + " s，要求 " + item.hold_s.toFixed(2) + " s";
      return (item.when.length > 1 ? "组 " + (i + 1) + " · " : "") + reason + "。";
    })
    .join(" ");
}
export function outcomeLine(actions) {
  if (!actions?.length) return "";
  const fired = actions.filter((r) => r.started_s != null).length;
  const done = actions.filter((r) => r.status === "completed").length;
  return "触发 " + fired + "/" + actions.length + (fired !== done ? "，完成 " + done : "");
}
