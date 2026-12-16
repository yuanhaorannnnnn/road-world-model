import { actors } from "./traffic-model.mjs";
import { actionTitle, explainMissing, observed, outcomeLine, rule, status, termName, unit } from "./traffic-events.mjs";
const { text } = RW;
const stamp = (s) => s.toFixed(2) + " s";
const number = (v) => Number(v.toFixed(3));
function target(seconds, title, seek) {
  const b = text("button", stamp(seconds) + " · " + title);
  b.type = "button";
  b.dataset.at = String(seconds);
  b.onclick = () => seek(seconds);
  return b;
}
function facts(item, t, names) {
  const g = item.when[t.group - 1];
  const conditions = g.map(
    (term, i) =>
      termName(term, names) +
      " " +
      observed(t.values[i], term.value) +
      " " +
      unit(term.metric) +
      " " +
      rule(term) +
      " " +
      term.value +
      " " +
      unit(term.metric),
  );
  const hold = item.hold_s ? "，连续 " + stamp(item.hold_s) : "";
  return (item.when.length > 1 ? "组 " + t.group + " · " : "") + conditions.join("，") + hold + "。";
}
function entry(actor, row, trigger, names, seek, multi, stopped) {
  const item = actor.events[row.event - 1];
  const box = text("article");
  box.dataset.status = row.status;
  box.dataset.event = String(row.event);
  const title = text("h3");
  const name = (multi ? actor.name + " · " : "") + "事件 " + row.event;
  const label = stopped && row.status === "untriggered" ? "中断前未触发" : status[row.status];
  title.append(text("span", name + "　" + actionTitle(item.action)), text("small", label));
  box.append(title);
  if (trigger) {
    box.append(target(trigger.time_s, "开始动作", seek), text("p", facts(item, trigger, names)));
    if (trigger.held_from_s !== trigger.time_s) box.append(target(trigger.held_from_s, "条件开始连续成立", seek));
    const metric =
      item.action.kind === "speed"
        ? "速度指令 " + number(row.from_mps) + " → " + number(row.to_mps) + " m/s"
        : "实际横移 " + (row.left_m < 0 ? "向右 " : "向左 ") + Math.abs(number(row.left_m)) + " m";
    box.append(
      target(row.observed_until_s, row.status === "completed" ? "动作完成" : "最后采样", seek),
      text("p", metric + "，前进 " + number(row.forward_m) + " m。"),
    );
  } else {
    box.append(text("p", explainMissing(item, row, names)));
    if (row.samples) box.append(target(row.eligible_s, "开始判断 · " + row.samples + " 次采样", seek));
  }
  return box;
}
export function renderActions(host, doc, node, seek, selected) {
  host.replaceChildren();
  const rows = (node.actions || []).filter((r) => selected == null || selected === r.actor_id);
  if (!rows.length) return;
  const names = new Map(actors(doc).map((a) => [a.id, a.name]));
  const stopped = node.stop !== "scenario_complete";
  for (const row of rows) {
    const actor = doc.actors.find((a) => a.id === row.actor_id);
    const trigger = node.events.find(
      (e) => e.type === "action_trigger" && e.actor_id === actor.id && e.event === row.event,
    );
    host.append(entry(actor, row, trigger, names, seek, selected == null, stopped));
  }
}
export function compareActions(host, doc, nodes, seek) {
  host.replaceChildren();
  host.hidden = !nodes.some((n) => n.actions?.length);
  if (host.hidden) return;
  host.append(text("h2", "事件依据"));
  for (const n of nodes) {
    const detail = text("details"),
      cards = text("div", "", "action-review");
    const summary = text("summary", n.name + " · " + outcomeLine(n.actions));
    renderActions(cards, doc, n, seek);
    detail.append(summary, cards);
    host.append(detail);
  }
}
