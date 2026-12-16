import { planView } from "./plan-view.js";
import { outcomeLine } from "./traffic-events.mjs";
const { byId: $, text, icon, json, url } = RW;
const examples = [
  [
    "旁车切入",
    "清空交通。时长 14 秒。\n前方 20 米，向左偏 3.5 米，放一辆蓝色轿车，速度 4 米每秒，纵距小于 16 米时用 3 秒切入。\n对照 2.5 秒自车制动 72%。",
  ],
  [
    "前车制动",
    "清空交通。时长 8 秒。\n前方十八米放一辆银色旅行车，时速十八公里。\n前车在第三秒开始刹车，用两秒停下。\n对照两秒自车制动百分之七十。",
  ],
  [
    "后车跟驰",
    "清空交通。时长 8 秒。\n前方 14 米放一辆白色两厢车，速度 4 米每秒。\n后方 9 米放一辆蓝色轿车，速度 6 米每秒，跟驰，时距 1.6 秒。\n对照 1.6 秒自车制动 72%。",
  ],
  ["驾驶对照", "清空对照。\n对照 2 秒自车制动 75%。\n对照 2 秒自车松开油门。\n对照 2 秒自车向右转向 4 度，持续 1 秒。"],
];
export function writer({ world, doc, road, change, pause }) {
  const dialog = $("story"),
    field = $("story-text"),
    tip = $("story-message"),
    preview = $("story-preview"),
    apply = $("story-apply");
  let controller, proposal, original;
  function map(d, root) {
    $("story-size").textContent = d.actors.length + 1 + " 辆 · " + d.duration_s + " s";
    $("story-context").textContent = root ? "当前起点" : "应用后的起点";
    planView($("story-map"), d, road);
  }
  function reset() {
    controller?.abort();
    controller = null;
    apply.disabled = true;
    preview.disabled = !field.value.trim();
    proposal = null;
    $("story-steps").replaceChildren();
    tip.classList.remove("bad");
    tip.textContent = "预览会核对起点和车辆重叠，驾驶过程将在运行预演后计算。";
    if ($("story-context").textContent !== "当前起点") map(doc(), true);
    [...$("story-examples").children].forEach((btn, i) =>
      btn.setAttribute("aria-pressed", String(field.value === examples[i][1])),
    );
  }
  examples.forEach(([name, script]) => {
    const button = text("button", name);
    button.onclick = () => {
      field.value = script;
      reset();
      field.focus();
    };
    $("story-examples").append(button);
  });
  field.oninput = reset;
  $("compose").onclick = () => {
    pause();
    original = doc();
    if (!field.value) field.value = examples[0][1];
    reset();
    map(original, true);
    dialog.showModal();
    dialog.scrollTop = 0;
  };
  dialog.querySelector(".close").onclick = () => dialog.close();
  dialog.onclose = () => controller?.abort();
  preview.onclick = async () => {
    reset();
    const token = (controller = new AbortController());
    preview.disabled = true;
    tip.textContent = "正在核对交通计划与接触路面…";
    try {
      const result = await json(
        url("/api/traffic/compose", world),
        { text: field.value, traffic: original },
        token.signal,
      );
      if (token.signal.aborted) return;
      if (result.version !== world.version || result.sha256 !== result.proposal.after || original !== doc())
        throw Error("场景已变化，请重新打开。");
      proposal = result;
      map(result.traffic, false);
      const { before, after, steps } = result.proposal;
      for (const step of steps) {
        const row = text("li");
        row.append(text("div", step.description));
        const note = step.defaults.join("");
        if (note) row.append(text("small", note));
        row.title = "原句　" + step.clause;
        $("story-steps").append(row);
      }
      const same = before === after;
      tip.textContent = same ? "计划与当前场景相同。" : result.traffic.name + " · 起点通过检查，尚未运行。";
      apply.disabled = same;
      if (matchMedia("(max-width:720px)").matches) $("story-context").scrollIntoView({ block: "start" });
    } catch (e) {
      if (token.signal.aborted) return;
      tip.classList.add("bad");
      tip.textContent = e.message;
      tip.scrollIntoView({ block: "nearest" });
    } finally {
      if (!token.signal.aborted) preview.disabled = false;
    }
  };
  field.onkeydown = (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !e.isComposing) {
      e.preventDefault();
      preview.click();
    }
  };
  apply.onclick = () => {
    if (!proposal || apply.disabled || original !== doc()) return;
    const {
      traffic,
      proposal: { steps },
    } = proposal;
    const item = steps.find((s) => traffic.actors.some((a) => a.id === s.actor));
    dialog.close();
    change(traffic, item?.actor ?? traffic.actors[0]?.id ?? 2, 0, true);
  };
}
export function comparisons(doc, run, change) {
  const host = $("variants");
  host.replaceChildren();
  const items = doc.variants || [];
  host.hidden = !items.length;
  if (!items.length) return;
  host.append(text("h3", run ? "预演对照" : "驾驶对照 · 运行预演时生成"));
  items.forEach((v, index) => {
    const r = run?.comparisons[index];
    const row = text("div", "", "line");
    const label = text(r?.href ? "a" : "span", v.name);
    if (r) {
      if (r.href) label.href = r.href;
      label.append(text("small", r.result, r.bad ? "bad" : ""));
    } else {
      const del = text("button", "", "icon-btn");
      del.title = "移除" + v.name;
      del.setAttribute("aria-label", del.title);
      del.innerHTML = icon("x");
      del.onclick = () => {
        const next = { ...doc, variants: items.filter((_, i) => i !== index) };
        if (!next.variants.length) delete next.variants;
        change(next);
      };
      row.append(del);
    }
    row.prepend(label);
    host.append(row);
  });
}

export async function executeVariants(world, data, report) {
  const list = data.scene.traffic.variants || [];
  const base = data.nodes[0],
    results = [];
  for (const [i, v] of list.entries()) {
    report("正在计算驾驶对照 " + (i + 1) + " / " + list.length);
    const stamp = v.action.at_ms;
    if (Math.ceil(stamp / data.scene.period) * data.scene.period >= base.end_ms) {
      results.push({ bad: true, result: "未执行，基准在指令发出前中断" });
      continue;
    }
    try {
      const batch = await json(url("/api/futures/" + data.id + "/branch", world), { parent: "base", ...v });
      const n = batch.nodes.at(-1);
      const bad = n.stop !== "scenario_complete";
      const href = url("/futures.html", world, {
        lab: data.id,
        node: n.id,
        ref: "base",
        ms: Math.min(n.end_ms, base.end_ms, stamp + 2000),
      });
      const outcome = outcomeLine(n.actions);
      results.push({ href, bad, result: (bad ? "中断" : "完成") + " · " + (n.end_ms / 1000).toFixed(2) + " s" +
          (outcome ? " · " + outcome : "") });
    } catch (e) {
      results.push({ bad: true, result: "无法计算，" + e.message });
    }
  }
  return results;
}
