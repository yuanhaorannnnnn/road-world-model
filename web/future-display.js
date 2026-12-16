// A view consumes immutable poses only. Neither timeline seeks nor camera reads advance a session.
import { environmentToggle } from "./scene-context.js";
const { byId: $, json, url } = RW;
export const colors = { picked: "#205bef", other: "#087b6d", event: "#c36121", old: "#71829a" };
const letters = "ABCDEFGHIJKL";
export const label = (node) => letters[node.index];
export const sec = (ms) => (Number.isFinite(ms) ? (ms / 1000).toFixed(2) + " s" : "—");
export const speed = (f) => (f ? RW.digits(f.speed * 3.6, 1) + " km/h" : "—");
export const eventAt = (node, name) => node.events.find((e) => e.type === name)?.time_s;
export const reason = (stop) =>
  ({
    horizon: "到达时限",
    scenario_complete: "场景已完成",
    lead_outside_contact_domain: "旁车驶出接触路面",
    outside_contact_domain: "自车驶出接触路面",
    actor_outside_contact_domain: "前车驶出接触路面",
    traffic_outside_contact_domain: "交通车下一步缺少路面支撑",
    traffic_outside_route: "交通车下一步超出参考轨迹",
    traffic_route_ambiguous: "交通车的沿路位置不唯一",
    reference_exhausted: "参考线已到终点",
    reference_projection_unavailable: "无法唯一投影到参考线",
  })[stop] || stop;
export const complete = (n) => ["scenario_complete", "horizon"].includes(n.stop);
export function surface(w, warn) {
  let lab,
    picked,
    other,
    view = "space",
    viewer,
    assembly,
    all = false,
    index = 0,
    revision = 0;
  let busy = false,
    next = null,
    rendered = null;
  const cache = new Map(),
    pictures = new Map();
  const figures = [...document.querySelectorAll("#duet figure")];
  const buttons = document.querySelectorAll("#modes button");
  const ref = (key, path) => url("/api/futures/" + lab.id + "/" + key + "/" + path, w);
  async function load(node) {
    const name = lab.id + "." + node.id;
    if (!cache.has(name)) {
      const task = json(ref(node.id, "frames"))
        .then((d) => d.frames)
        .catch((e) => {
          cache.delete(name);
          throw e;
        });
      cache.set(name, task);
    }
    return await cache.get(name);
  }
  function mark(id, p, caption) {
    const obj = $(id);
    obj.hidden = !p;
    if (!p) return;
    obj.textContent = caption;
    const W = $("marks").clientWidth,
      H = $("marks").clientHeight;
    const margin = obj.offsetWidth * 0.5 + 10;
    obj.style.left = Math.min(W - margin, Math.max(margin, p[0] * W)) + "px";
    obj.style.top = Math.min(H - 50, Math.max(74, p[1] * H)) + "px";
  }
  function project(positions) {
    if (!picked || !other) return;
    mark("ego", positions.ego, label(picked) + " · 自车");
    mark("npc", positions.npc, lab.scene.scenario === "cutin" ? "旁车" : "前车");
    const second = positions.alternatives?.find((a) => a.id === other.id);
    mark("ghost", second?.ego, label(other) + " · 参照");
  }
  async function mount() {
    if (assembly) return assembly;
    assembly = import("/preview/viewer.bundle.js")
      .then(({ mountWorld }) =>
        mountWorld($("viewport"), w, { actors: true, onProject: project, onWarning: warn, onError: warn, gridStep: 5, districtButton: $("environment") }),
      )
      .then((v) => {
        viewer = v;
        if (w.scenery) environmentToggle(v, warn);
        return v;
      })
      .catch((e) => {
        warn("三维视图暂不可用。" + e.message);
        buttons[0].disabled = true;
        if (view === "space") mode("chase");
        return null;
      });
    return assembly;
  }
  async function display() {
    const ticket = ++revision;
    const same = other.id === picked.id;
    const extras = all ? lab.nodes.filter((n) => n !== picked) : same ? [] : [other];
    const [v, cases] = await Promise.all([
      mount(),
      Promise.all(
        extras.map(async (n) => ({
          id: n.id,
          frames: await load(n),
          start: Math.round(Math.min(n.action.at_ms, picked.action.at_ms) / lab.physics_ms),
          color: n === other ? colors.other : colors.old,
        })),
      ),
    ]);
    if (ticket !== revision || !v) return;
    await v.traffic(lab.scene.traffic);
    if (ticket !== revision) return;
    v.setAlternatives(cases);
    const frames = await load(picked);
    if (ticket !== revision) return;
    v.setFrames(frames, index);
    v.home();
    $("all").setAttribute("aria-pressed", String(all));
  }
  async function capture(uri) {
    if (pictures.has(uri)) return pictures.get(uri);
    const r = await fetch(uri);
    if (!r.ok) throw new Error((await r.json()).error || "相机未就绪");
    const meta = JSON.parse(r.headers.get("X-Roadworld-Frame"));
    const blob = await r.blob();
    const output = { src: URL.createObjectURL(blob), meta };
    pictures.set(uri, output);
    if (pictures.size > 32) {
      const key = pictures.keys().next().value;
      URL.revokeObjectURL(pictures.get(key).src);
      pictures.delete(key);
    }
    return output;
  }
  function paint(job, pair) {
    figures.forEach((fig, i) => {
      const shot = pair[i],
        node = job.nodes[i];
      const image = fig.querySelector("img"),
        caption = fig.querySelector("figcaption");
      image.hidden = !shot;
      if (shot) {
        image.src = shot.src;
        image.dataset.view = shot.meta.view;
        image.dataset.ms = String(shot.meta.time_ms);
        const f = node.samples[job.index];
        caption.textContent = label(node) + "　" + node.name + "　" + speed(f) + " · " + sec(job.ms);
      } else {
        caption.textContent = label(node) + "　" + node.name;
        image.removeAttribute("src");
      }
      fig.querySelector(".empty").textContent = shot ? "" : reason(node.stop) + " · " + sec(node.end_ms);
    });
    $("view-note").textContent = "同刻重绘 · " + sec(job.ms) + " · 不作为控制器输入";
    rendered = job;
  }
  async function render() {
    if (busy) return;
    busy = true;
    try {
      while (next && view !== "space") {
        const job = next;
        next = null;
        if (rendered?.key === job.key) continue;
        const pair = await Promise.all(job.urls.map((u) => (u ? capture(u) : null)));
        if (job.rev !== revision || view !== job.view) continue;
        if (
          pair.some(
            (s, i) =>
              s &&
              (s.meta.time_ms !== job.ms ||
                s.meta.node !== job.nodes[i].id ||
                s.meta.version !== w.version ||
                s.meta.view !== job.view ||
                s.meta.world !== w.id ||
                s.meta.kind !== "pose_render"),
          )
        )
          throw new Error("重绘时刻与当前实验不同。");
        // Both sides move together. Never combine a late image with a new pose.
        paint(job, pair);
      }
    } catch (e) {
      warn(e.message);
      $("view-note").textContent = "重绘未完成";
      for (const fig of figures) fig.querySelector("img").hidden = true;
      rendered = null;
    } finally {
      busy = false;
    }
  }
  function seek(i) {
    index = i;
    if (view === "space") {
      viewer?.seek(i);
      $("view-note").textContent =
        !picked.samples[i] || !other.samples[i]
          ? "一条轨迹已结束 · 仅显示仍有记录的车辆"
          : all
            ? "多分支 · 半透明车辆表示其他结果"
            : "实色为选中分支 · 半透明为参照";
    } else {
      const ms = i * lab.physics_ms;
      const nodes = [other, picked];
      const urls = nodes.map((n) => (ms <= n.end_ms ? ref(n.id, "camera.jpg") + "&ms=" + ms + "&view=" + view : null));
      next = { ms, nodes, view, index: i, urls, rev: revision, key: urls.join("|") + ms };
      if (rendered?.key !== next.key) {
        $("view-note").textContent = rendered ? "已显示 " + sec(rendered.ms) + " · 正在同步" : "正在重绘两侧视角";
      }
      render();
    }
  }
  function mode(name) {
    view = name;
    $("duet").hidden = name === "space";
    $("viewport").hidden = $("marks").hidden = $("space-tools").hidden = name !== "space";
    for (const btn of buttons) btn.setAttribute("aria-pressed", String(btn.dataset.view === name));
    next = null;
    rendered = null;
    if (name === "space") viewer?.resize();
    else
      for (const fig of figures) {
        fig.querySelector("img").hidden = true;
        fig.querySelector(".empty").textContent = "正在重绘";
        fig.querySelector("figcaption").textContent = "";
      }
    if (picked) seek(index);
  }
  $("home").onclick = () => viewer?.home();
  $("all").onclick = async () => {
    all = !all;
    try {
      await display();
      seek(index);
    } catch (e) {
      warn(e.message);
    }
  };
  for (const btn of buttons) btn.onclick = () => mode(btn.dataset.view);
  window.addEventListener("pagehide", (e) => {
    if (e.persisted) return;
    viewer?.destroy();
    for (const item of pictures.values()) URL.revokeObjectURL(item.src);
  });
  return {
    async show(data, selected, reference, at) {
      if (lab?.id !== data.id) cache.clear();
      lab = data;
      picked = selected;
      other = reference;
      index = at;
      [picked.samples, other.samples] = await Promise.all([load(picked), load(other)]);
      $("all").disabled = lab.nodes.length < 3;
      // No WebGL dependency for reading the time series and camera views.
      display().catch((e) => warn(e.message));
      mode(view);
    },
    seek,
    mode: () => view,
  };
}
