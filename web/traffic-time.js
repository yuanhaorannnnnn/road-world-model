import { actors, time, policies, EGO } from "./traffic-model.mjs";
const { byId: $, icon, text } = RW;
export const seconds = (t) => t.toFixed(2) + " s";
export function timeline({ select, onSeek }) {
  let duration = 0,
    position = 0,
    playing = false,
    revision = 0;
  const percent = (t) => (duration ? Math.min(100, (t * 100) / duration) : 0) + "%";
  function stop() {
    playing = false;
    revision++;
    $("play").innerHTML = icon("play");
    $("play").title = "播放";
    $("play").setAttribute("aria-label", "播放");
  }
  function seek(t) {
    position = time(Math.max(0, Math.min(duration, t)));
    $("seek").value = Math.round(position * 100);
    $("time").value = position.toFixed(2);
    $("lanes").style.setProperty("--percent", percent(position));
    for (const key of $("rows").querySelectorAll(".point"))
      key.classList.toggle("active", Math.abs(Number(key.dataset.at) - position) < 0.00001);
    onSeek(position);
  }
  function play() {
    if (playing) {
      stop();
      seek(position);
      return;
    }
    if (position >= duration) seek(0);
    playing = true;
    const id = ++revision,
      start = performance.now(),
      base = position;
    $("play").innerHTML = icon("pause");
    $("play").title = "暂停";
    $("play").setAttribute("aria-label", "暂停");
    function tick(now) {
      if (id !== revision) return;
      const t = time(base + (now - start) / 1000);
      if (t !== position) seek(t);
      if (position >= duration) {
        stop();
        seek(position);
      } else requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }
  const goto = (t) => {
    stop();
    seek(t);
  };
  $("play").onclick = play;
  $("origin").onclick = () => goto(0);
  $("time").onfocus = stop;
  $("time").onkeydown = (e) => {
    if (e.key === "Enter") e.target.blur();
  };
  $("time").onchange = () => goto($("time").valueAsNumber || 0);
  $("seek").oninput = () => goto(Number($("seek").value) / 100);
  const highlight = (id) => {
    for (const btn of $("rows").querySelectorAll("[data-id]"))
      btn.setAttribute("aria-pressed", String(Number(btn.dataset.id) === id));
  };
  function build(doc, id, result) {
    duration = result ? result.end_ms / 1000 : doc.duration_s;
    $("seek").max = Math.round(duration * 100);
    $("time").max = duration;
    $("end").textContent = "/ " + seconds(duration);
    $("ticks").replaceChildren();
    $("rows").replaceChildren();
    const count = Math.min(innerWidth > 980 ? 8 : 4, Math.max(1, Math.round(duration)));
    $("lanes").style.setProperty("--step", 100 / count + "%");
    for (let i = 0; i <= count; i++) {
      const cue = text("span", Number(((duration * i) / count).toFixed(2)) + "s");
      cue.style.left = (100 * i) / count + "%";
      $("ticks").append(cue);
    }
    $("count").textContent = "车辆 · " + (doc.actors.length + 1);
    for (const actor of actors(doc)) {
      const row = text("div", "", "lane"),
        button = text("button"),
        swatch = text("i"),
        rail = text("div", "", "rail");
      swatch.style.background = actor.paint;
      row.style.setProperty("--color", actor.paint);
      button.dataset.id = actor.id;
      button.title = actor.name + (actor.path === "route" ? " · 沿参考轨迹" : "");
      button.append(
        swatch,
        text("span", actor.name),
        text("small", actor.id === EGO ? "物理" : policies[actor.behavior]),
      );
      button.onclick = () => select(actor.id);
      const segment = text("span", "", "span");
      segment.style.width = "100%";
      rail.append(segment);
      rail.onclick = (e) => {
        const rect = rail.getBoundingClientRect();
        select(actor.id);
        goto(((e.clientX - rect.left) / rect.width) * duration);
      };
      let visible;
      if (result)
        visible = result.events
          .filter((e) => e.actor_id === actor.id)
          .map((e) => ({ time_s: e.time_s, title: describe(e, doc) }));
      else if (actor.behavior === "keys") visible = actor.keys;
      // All keys remain in the document. Avoid stacking hundreds of focus
      // targets on top of each other on imported 10 Hz trajectories.
      let prior = -Infinity;
      for (const key of visible || []) {
        if (key.time_s > duration) continue;
        if (key.time_s - prior < duration / 48 && key !== visible.at(-1)) continue;
        prior = key.time_s;
        const dot = text("button", "", "point");
        dot.dataset.at = key.time_s;
        dot.title = actor.name + " " + (key.title || "关键帧") + " · " + seconds(key.time_s);
        dot.setAttribute("aria-label", dot.title);
        dot.style.left = percent(key.time_s);
        dot.onclick = (e) => {
          e.stopPropagation();
          select(actor.id);
          goto(key.time_s);
        };
        rail.append(dot);
      }
      row.append(button, rail);
      $("rows").append(row);
    }
    highlight(id);
  }
  return {
    stop,
    play,
    goto,
    build,
    highlight,
    get running() {
      return playing;
    },
  };
}
export function describe(e, doc) {
  const name = (id) => actors(doc).find((a) => a.id === id)?.name || "车辆 " + id;
  const who = name(e.actor_id);
  return (
    {
      traffic_outside_contact_domain: who + "下一步缺少路面支撑",
      outside_contact_domain: "自车驶出路面",
      kinematic_overlap: e.actors?.map(name).join("、") + "运动学盒重叠",
      traffic_outside_route: who + "下一步超出参考轨迹",
      traffic_route_ambiguous: who + "无法确定唯一的沿路位置",
      idm_leader: who + "将" + name(e.leader_id) + "选为领车",
      idm_release: who + "不再跟随" + name(e.previous_id),
      yield_start: who + "跟随" + name(e.leader_id),
      yield_release: who + "恢复巡航",
      action_trigger: who + " · 事件 " + e.event + (e.action === "speed" ? " 调速" : " 横移"),
      action_complete: who + " · 事件 " + e.event + " 完成",
      cutin_trigger: who + "开始切入",
      cutin_complete: who + "完成切入",
      chassis_collision: "自车接触" + (e.actor_id ? who : "环境"),
    }[e.type] || e.type
  );
}
export function camera(world, message) {
  let current = null,
    loading = false,
    generation = 0,
    ticket = 0,
    shownUrl;
  function close() {
    generation++;
    current = null;
    ticket++;
    if (shownUrl) {
      URL.revokeObjectURL(shownUrl);
      shownUrl = null;
    }
    $("photo").hidden = true;
    $("photo").querySelector("img").removeAttribute("src");
  }
  function request(id, ms) {
    current = { id, ms, view: $("follow-view").value, rev: ++ticket, generation };
    pump();
  }
  async function pump() {
    if (loading || !current) return;
    const { id, ms, view, rev, generation: epoch } = current;
    current = null;
    loading = true;
    const img = $("photo").querySelector("img");
    try {
      const res = await fetch(RW.url("/api/futures/" + id + "/base/camera.jpg", world, { view, ms }));
      if (!res.ok) throw new Error((await res.json()).error);
      const meta = JSON.parse(res.headers.get("X-Roadworld-Frame"));
      if (
        meta.time_ms !== ms ||
        meta.view !== view ||
        meta.node !== "base" ||
        meta.kind !== "pose_render" ||
        meta.world !== world.id ||
        meta.version !== world.version
      )
        throw new Error("相机姿态不一致。");
      const data = await res.blob();
      if ($("photo").hidden || epoch !== generation || $("camera").getAttribute("aria-pressed") !== "true") return;
      if (current && current.id !== id) return;
      const object = URL.createObjectURL(data);
      if (shownUrl) URL.revokeObjectURL(shownUrl);
      shownUrl = object;
      img.src = object;
      img.dataset.view = view;
      img.dataset.ms = String(ms);
      img.hidden = false;
      const skins = Object.values(meta.appearance || {});
      const weighted = skins.filter((v) => v.status === "layered").length;
      const budget = skins.filter((v) => v.status === "shell_only_budget").length;
      $("shot").textContent =
        RW.cameraNames[view] +
        "姿态重绘 · " +
        seconds(ms / 1000) +
        (skins.length ? " · 高斯参与 " + weighted + " 辆" : "") +
        (budget ? " · 超额回退 " + budget + " 辆" : "");
    } catch (e) {
      if (rev === ticket) {
        img.hidden = true;
        $("shot").textContent = "没有对应图像";
        message(e.message);
      }
    } finally {
      loading = false;
      if (current) pump();
    }
  }
  return { close, request };
}
