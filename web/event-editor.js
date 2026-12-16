import { EGO, actors, pick, behavior, mark, policies, routed } from "./traffic-model.mjs";
import {
  MAX_EVENTS,
  MAX_TERMS,
  MAX_GROUPS,
  actionTitle,
  actionSpeed,
  rearrange,
  condition,
  metrics,
  unit,
  withBrake,
  addBrake,
} from "./traffic-events.mjs";

const { byId: $, text, icon } = RW;
const item = (id) => $("event-" + id);
const pad = (n) => String(n).padStart(2, "0");
const sec = (n) => (n == null ? "—" : n.toFixed(2) + " s");

function select(name, labels, value, fn) {
  const el = text("select");
  el.setAttribute("aria-label", name);
  for (const [val, label] of Object.entries(labels)) el.add(new Option(label, val));
  el.value = value;
  el.onchange = () => fn(el.value);
  return el;
}
function number(name, value, min, max, save, step = "any") {
  const input = text("input");
  input.type = "number";
  input.required = true;
  input.setAttribute("aria-label", name);
  Object.assign(input, { min, max, step, value: value ?? "" });
  input.oninput = () => save(Number.isFinite(input.valueAsNumber) ? input.valueAsNumber : null);
  return input;
}
function control(caption, children) {
  const el = text("label", caption);
  el.append(...children);
  return el;
}
function button(name, fn, symbol) {
  const el = text("button", "", "pair");
  el.type = "button";
  el.onclick = fn;
  el.setAttribute("aria-label", name);
  if (symbol) {
    el.innerHTML = icon(symbol);
    el.title = name;
  } else el.textContent = name;
  return el;
}

// Local action time only. Conditional start times require a simulated run.
function profile(actor, i) {
  const wrap = item("profile");
  const a = actor.events[i].action;
  wrap.replaceChildren();
  const speed = a.kind === "speed";
  const start = speed ? actionSpeed(actor, i) : 0,
    end = speed ? a.speed_mps : a.left_m;
  if (![start, end, a.duration_s].every(Number.isFinite) || a.duration_s <= 0) return;
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 180 44");
  svg.setAttribute("aria-hidden", "true");
  const line = (tag, attrs) => {
    const el = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    svg.append(el);
  };
  const d = start === end ? 0 : Math.sign(end - start);
  const lo = 22 + 14 * d,
    hi = 22 - 14 * d;
  const curve = speed ? "L171 " + hi : "C86 " + lo + " 94 " + hi + " 171 " + hi;
  line("path", { d: "M9 8H171 M9 22H171 M9 36H171", stroke: "#c8d7ed", "stroke-dasharray": "2 3" });
  line("path", { d: "M9 " + lo + " " + curve, stroke: "currentColor", "stroke-width": 2.2, fill: "none" });
  for (const [cx, cy] of [
    [9, lo],
    [171, hi],
  ])
    line("circle", { cx, cy, r: 3.8, fill: "currentColor" });
  const info = text("div");
  info.append(
    text("b", speed ? start + " → " + end + " m/s" : actionTitle(a)),
    text("small", sec(a.duration_s) + " · " + (speed ? "线性调速" : "沿起始航向前进，平滑横移")),
  );
  wrap.append(svg, info);
}

export function eventEditor({ doc, current, initial, change, validate, stop }) {
  const dialog = item("dialog"),
    form = item("form");
  let draft, original, actor, currentIndex, request, people;
  const row = () => actor.events[currentIndex];
  function note(message = "", bad = false) {
    item("feedback").textContent = message;
    item("feedback").classList.toggle("bad", bad);
  }
  function refresh() {
    item("list").replaceChildren();
    actor.events.forEach((r, i) => {
      const b = button("事件 " + (i + 1), () => pickEvent(i));
      b.replaceChildren(
        text("span", pad(i + 1)),
        text("strong", actionTitle(r.action)),
        text(
          "small",
          r.when.length === 1
            ? r.when[0].length + " 个条件 · " + sec(r.action.duration_s)
            : r.when.length + " 组条件 · " + sec(r.action.duration_s),
        ),
      );
      b.setAttribute("aria-current", String(currentIndex === i));
      item("list").append(b);
    });
    item("add").disabled = actor.events.length >= MAX_EVENTS;
    const ops = {
      up: currentIndex === 0,
      down: currentIndex === actor.events.length - 1,
      remove: actor.events.length === 1,
      copy: item("add").disabled,
    };
    for (const el of item("tools").children) el.disabled = ops[el.dataset.op];
    profile(actor, currentIndex);
  }
  function pickEvent(i) {
    currentIndex = i;
    render();
    item("stage").scrollTop = 0;
    item("list").children[i].scrollIntoView({ block: "nearest" });
  }
  function changeOrder(op) {
    pickEvent(rearrange(actor.events, currentIndex, op, draft.duration_s));
  }
  function termLine(group, k, j) {
    const term = group[j],
      metric = term.metric;
    const el = text("div", "", "term");
    const tag = "组 " + (k + 1) + " 条件 " + (j + 1);
    const clock = unit(metric) === "s";
    el.append(text("span", j ? "且" : "当"));
    el.append(
      select(tag + " 类型", metrics, metric, (v) => {
        group[j] = condition(v, EGO, draft.duration_s);
        render();
      }),
    );
    if (!clock) {
      const choices = people.filter((p) => metric === "speed" || p.id !== actor.id);
      el.append(
        select(
          tag + " 参考车辆",
          Object.fromEntries(choices.map((a) => [a.id, a.name + " · " + a.id])),
          term.reference,
          (v) => (term.reference = Number(v)),
        ),
      );
      el.append(select(tag + " 比较", { gte: "≥", lte: "≤" }, term.op, (v) => (term.op = v)));
    } else {
      el.append(
        text("span", metric === "clock" || !currentIndex ? "从场景起点起" : "从上个动作结束起", "term-origin"),
        text("span", "≥", "term-op"),
      );
    }
    const min = metric === "longitudinal" ? -30000 : metric === "speed" ? -100 : 0;
    const max = metric === "speed" ? 100 : clock ? draft.duration_s : 30000;
    el.append(
      number(tag + " 阈值", term.value, min, max, (v) => (term.value = v), clock ? "0.01" : "any"),
      text("small", unit(metric)),
    );
    const remove = button(
      "移除" + tag,
      () => {
        if (group.length === 1) row().when.splice(k, 1);
        else group.splice(j, 1);
        render();
      },
      "x",
    );
    remove.disabled = group.length === 1 && row().when.length === 1;
    el.append(remove);
    return el;
  }
  function renderGroups() {
    const groups = row().when;
    const host = item("conditions");
    host.replaceChildren();
    const used = new Set();
    groups.forEach((group, i) => {
      const block = text("section", "", "condition-block");
      const bar = text("div", "", "line");
      bar.append(text("h3", groups.length === 1 ? "触发条件" : (i ? "或 · " : "") + "条件组 " + (i + 1)));
      const add = button("添加条件", () => {
        const next = group.some((t) => t.metric === "speed") ? "range" : "speed";
        group.push(condition(next, EGO, draft.duration_s));
        render();
      });
      add.disabled = group.length >= MAX_TERMS;
      bar.append(add);
      if (groups.length > 1)
        bar.append(
          button("移除本组", () => {
            groups.splice(i, 1);
            render();
          }),
        );
      block.append(bar);
      group.forEach((t, j) => {
        used.add(t.metric);
        block.append(termLine(group, i, j));
      });
      host.append(block);
    });
    item("or").disabled = groups.length >= MAX_GROUPS;
    item("hold").value = row().hold_s ?? "";
    item("hold").max = draft.duration_s;
    const hints = [groups.length > 1 ? "同组须同时满足，任一组持续达标即触发。" : "所有条件须同时满足。"];
    if (used.has("longitudinal")) hints.push("沿自车初始朝向投影，本车在参考车前方为正。");
    if (used.has("range")) hints.push("中心距取两车中心的平面距离。");
    if (used.has("speed")) hints.push("自车取实测纵速，交通车取运动学速度。");
    item("explain").textContent = hints.join("");
  }
  function renderAction() {
    const a = row().action;
    const kind = select(
      "动作类型",
      routed(actor) ? { speed: "调速" } : { speed: "调速", left: "向左横移", right: "向右横移" },
      a.kind === "speed" ? "speed" : a.left_m < 0 ? "right" : "left",
      (v) => {
        const previous = row().action;
        row().action =
          v === "speed"
            ? { kind: v, speed_mps: actionSpeed(actor, currentIndex), duration_s: previous.duration_s }
            : {
                kind: "shift",
                left_m: (v === "left" ? 1 : -1) * Math.abs(previous.left_m || 3.5),
                duration_s: previous.duration_s,
              };
        render();
      },
    );
    const speed = a.kind === "speed";
    const value = speed
      ? number("目标速度", a.speed_mps, 0, 45, (v) => {
          a.speed_mps = v;
          refresh();
        })
      : number("横移距离", a.left_m === null ? null : Math.abs(a.left_m), 0.001, 12, (v) => {
          a.left_m = v === null ? null : kind.value === "left" ? v : -v;
          refresh();
        });
    const duration = number(
      "动作时长",
      a.duration_s,
      0.01,
      draft.duration_s,
      (v) => {
        a.duration_s = v;
        refresh();
      },
      "0.01",
    );
    item("action").replaceChildren(
      control("方式", [kind]),
      control(speed ? "目标速度 · m/s" : "横移距离 · m", [value]),
      control("动作时长 · s", [duration]),
    );
  }
  function render() {
    item("index").textContent = "事件 " + pad(currentIndex + 1);
    renderGroups();
    renderAction();
    refresh();
  }
  function close() {
    request?.abort();
    request = null;
    form.inert = false;
    dialog.close();
  }
  function present() {
    stop();
    original = doc();
    const id = current().id;
    if (id === EGO) return;
    draft = structuredClone(original);
    actor = pick(draft, id);
    const before = actor.behavior;
    if (before === "yield" && actor.initial_mps == null && Number.isFinite(initial(id))) actor.speed_mps = initial(id);
    behavior(draft, actor, "sequence");
    people = actors(draft);
    item("speed").value = actor.speed_mps;
    item("context").textContent = actor.name + " · " + sec(draft.duration_s) + " 场景 · " +
      (routed(actor) ? "沿参考轨迹，仅支持调速" : "10 ms 物理步");
    const has = !!withBrake(draft);
    const disabled = has || draft.duration_s <= 0.4 || draft.variants?.length >= 6;
    item("brake").checked = has;
    item("brake").disabled = !!disabled;
    item("brake-label").textContent = has
      ? "已含自车 0.40 s 制动对照"
      : disabled
        ? "对照已满或时长不足"
        : "同时对照自车在 0.40 s 制动";
    note(
      before === "sequence"
        ? "预演后可核对每个事件的实测值。"
        : "应用后将替换原有" + policies[before] + "行为，可整体撤销。",
    );
    currentIndex = 0;
    render();
    dialog.showModal();
    item("stage").scrollTop = 0;
    item("list").parentElement.scrollTop = 0;
  }
  item("tools").onclick = (e) => {
    if (e.target.dataset.op) changeOrder(e.target.dataset.op);
  };
  item("add").onclick = () => changeOrder("add");
  item("hold").oninput = (e) => {
    row().hold_s = Number.isFinite(e.target.valueAsNumber) ? e.target.valueAsNumber : null;
  };
  item("speed").oninput = (e) => {
    actor.speed_mps = Number.isFinite(e.target.valueAsNumber) ? e.target.valueAsNumber : null;
    profile(actor, currentIndex);
  };
  item("or").onclick = () => {
    row().when.push([condition("range", EGO, draft.duration_s)]);
    render();
    item("conditions").lastElementChild.scrollIntoView({ block: "nearest" });
  };
  item("cancel").onclick = item("close").onclick = close;
  dialog.oncancel = (e) => {
    e.preventDefault();
    close();
  };
  form.onsubmit = async (e) => {
    e.preventDefault();
    if (request || !form.reportValidity()) return;
    const check = (request = new AbortController());
    form.inert = true;
    note("核对条件、车辆引用和起点…");
    try {
      const plan = structuredClone(draft);
      if (item("brake").checked) addBrake(plan);
      if (JSON.stringify(actor) !== JSON.stringify(pick(original, actor.id))) mark(pick(plan, actor.id));
      const result = await validate(plan, check.signal);
      if (request !== check) return;
      if (original !== doc()) throw new Error("当前场景已变更，请重新打开编排。");
      close();
      change(result.traffic, actor.id, 0);
    } catch (err) {
      if (request !== check) return;
      request = null;
      form.inert = false;
      const n = Number(err.message.match(/的事件 (\d+)/)?.[1]);
      if (0 < n && n <= actor.events.length) pickEvent(n - 1);
      note(err.message, true);
    }
  };
  return present;
}
