// Duration, censoring and observed events are independent.
import { outcomeLine } from "./traffic-events.mjs";
export const states = {
  running: "计算中",
  pausing: "当前试验结束后暂停",
  paused: "已暂停",
  auditing: "正在核对证据包",
  complete: "证据已核对",
  failed: "评测中断",
};
export const outcomes = {
  completed: "完成",
  interrupted: "中断",
  unsupported: "起点不支持",
  unreached: "未到发令时刻",
  failed: "运行失败",
};
export const active = (state) => ["running", "pausing", "auditing"].includes(state);
export const ran = (row) => ["completed", "interrupted"].includes(row?.status);
export const time = (ms) => (Number.isFinite(ms) ? (ms / 1000).toFixed(2) + " s" : "—");
export const metres = (m) => (Number.isFinite(m) ? m.toFixed(2) + " m" : "—");
export const key = (row, column) => row + "-" + column;
export const policy = (action) =>
  ({
    brake: "制动",
    accelerate: "加速",
    left: "左转",
    right: "右转",
    coast: "滑行",
    hold: "保持输入",
    manual: "自定操作",
    follow: "状态反馈",
    repeat: "原样复跑",
    scan: "扫描反馈",
    withheld: "屏蔽扫描",
  })[action.policy] || action.policy;

export function actual(action) {
  const degree = ["left", "right"].includes(action.policy);
  const amount = Number.isFinite(action.level)
    ? degree
      ? ((action.level * 180) / Math.PI).toFixed(2) + "°"
      : Number((action.level * 100).toFixed(2)) + "%"
    : "";
  return (
    time(action.at_ms) + " · " + policy(action) + amount + (action.hold_ms ? " · 持续 " + time(action.hold_ms) : "")
  );
}

export function repeatLabel(row, spec) {
  if (row.repeat_match === false) return "复跑有差异";
  if (row.repeat_match) return row.passes + " 轮一致";
  if (row.passes < spec.repeats) return row.passes + " / " + spec.repeats + " 轮";
  return ran(row) ? "仅一轮" : "无可比轨迹";
}

export function cellText(row, metric, spec, merge) {
  const done = row.status === "completed";
  const contact = row.contact_count > 0;
  const repeated = repeatLabel(row, spec);
  if (!ran(row)) return [outcomes[row.status], metric === "repeat" ? repeated : "没有轨迹", "muted"];
  const result = done ? "完成" : "中断 " + time(row.end_ms);
  const impact = contact ? "接触 " + time(row.first_contact_ms) : done ? "无接触" : "此前无接触";
  const trig = row.triggers[0];
  const event = trig ? "切入 " + time(trig.ms) : done ? "未触发切入" : "此前未切入";
  let title,
    note = contact ? "接触 " + time(row.first_contact_ms) : "无车身接触";
  switch (metric) {
    case "repeat":
      title = repeated;
      note = result;
      break;
    case "contact":
      title = impact;
      note = result;
      break;
    case "travel":
      title = metres(row.travel_m);
      note = result;
      break;
    case "distance":
      title = row.nearest_id ? metres(row.centre_m) : "没有交通车";
      note = result;
      break;
    default:
      title = outcomeLine(row.actions) || (merge ? event : impact);
      note = (merge || row.actions) && contact ? impact : result;
  }
  if (!done && note !== result) note = result + (contact ? " · 有接触" : "");
  if (row.repeat_match === false) note = "复跑有差异";
  return [title, note, (!done ? "alert" : contact ? "contact" : "") + (row.repeat_match === false ? " drift" : "")];
}
export function pairColumns(spec) {
  const indices = ["scan", "withheld"].map((k) =>
    spec.conditions.findIndex((c) => c.action.policy === k && c.action.at_ms === 0),
  );
  return indices.includes(-1) ? [] : indices;
}

export function finding(r, hasMerge, pair) {
  if (!ran(r)) return r.reason || outcomes[r.status];
  const words = [];
  if (r.status === "interrupted")
    words.push(
      time(r.end_ms) +
        " 中断，" +
        ({
          traffic_outside_contact_domain: "交通车下一步缺少路面支撑",
          traffic_outside_route: "交通车下一步超出参考轨迹",
          traffic_route_ambiguous: "交通车的沿路位置不唯一",
          outside_contact_domain: "自车驶出接触路面",
        }[
          r.stop
        ] || r.stop) +
        "。",
    );
  if (r.actions?.length) words.push((r.status === "interrupted" ? "中断前" : "") + outcomeLine(r.actions) + " 个编排事件。");
  if (hasMerge)
    words.push(
      r.triggers.length
        ? "首次切入发生在 " + time(r.triggers[0].ms) + "。"
        : r.status === "completed"
          ? "全程未触发切入。"
          : "中断前未观察到切入。",
    );
  if (r.contact_count) words.push(time(r.first_contact_ms) + " 发生首次车身接触。");
  else words.push((r.status === "completed" ? "全程" : "中断前") + "未记录车身接触。");
  if (pair) {
    if (!pair.geometry_matched) words.push("缺少匹配的扫描输入，无法归因。");
    else if (pair.changed_decision_ms == null) words.push("两组的扫描决策在共同观察期内一致。");
    else if (!pair.paired_decision) words.push("扫描决策前轨迹已有差异，无法单独归因。");
    else if (pair.first_contact_ms != null && pair.first_contact_ms < pair.changed_decision_ms)
      words.push("扫描组首次接触早于指令分歧 " + (pair.changed_decision_ms - pair.first_contact_ms) + " ms。");
    else if (
      pair.first_contact_ms != null &&
      pair.first_difference_ms != null &&
      pair.first_contact_ms < pair.first_difference_ms
    )
      words.push("扫描组首次接触时，两组运动还没有分开。");
    else words.push("屏蔽扫描改变了控制指令。");
  }
  return words.join("");
}
