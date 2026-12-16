// A player always has one immutable branch and a time in that branch's
// physical samples. No interpolation, no extra physics and no held end frame.
function studyPlayer(data, onChange) {
  const { byId: $, text: el, gapLabel } = RW;
  const names = RW.caseNames("local"),
    arms = Object.keys(names);
  const colors = { approach: "#205bef", early_brake: "#007764" };
  const events = {
    cutin_trigger: "触发",
    cutin_complete: "切入完成",
    brake_command: "制动请求",
    brake_applied: "制动生效",
    chassis_collision: "车身接触",
  };
  const buttons = ["mesh", "follow", "home"];
  let viewer,
    mounted,
    serial = 0,
    frame = 0,
    active = null,
    selection,
    current,
    epoch,
    loop,
    grid = false,
    following = false;
  const press = (id, yes) => $(id).setAttribute("aria-pressed", String(yes));
  const show = (id, visible) => ($(id).hidden = !visible);
  const text = (id, value) => ($(id).textContent = value);
  const time = (t) => t.toFixed(2) + " s";
  const last = () => current.frames.length - 1;
  const t = () => current?.frames[frame]?.t;
  const near = (seconds) => Math.max(0, Math.min(last(), Math.round(seconds / selection.physics_step_s)));
  const point = (branch) => (branch?.frames[frame]?.t === t() ? branch?.frames[frame] : null);
  const cues = () =>
    Object.values(selection.runs)
      .flatMap((r) => r.events.filter((e) => events[e.type] && e.time_s <= current.frames.at(-1).t))
      .sort((a, b) => a.time_s - b.time_s);
  function label(role, location) {
    show(role, Boolean(location));
    if (!location) return;
    $(role).style.left = location[0] * 100 + "%";
    $(role).style.top = location[1] * 100 + "%";
  }
  function project({ ego, npc }) {
    if (
      ego &&
      npc &&
      Math.abs(ego[0] - npc[0]) * $("space").clientWidth < 54 &&
      Math.abs(ego[1] - npc[1]) * $("space").clientHeight < 29
    )
      npc = [npc[0], npc[1] - 30 / $("space").clientHeight];
    label("ego", ego);
    label("npc", npc);
  }
  function paint() {
    const seconds = t();
    $("seek").value = String(frame);
    $("seek").setAttribute("aria-valuetext", time(seconds));
    $("cursor").style.left = (100 * frame) / Math.max(last(), 1) + "%";
    text("now", time(seconds));
    text("clock", seconds.toFixed(2) + " / " + time(current.frames.at(-1).t));
    $("back").disabled = frame === 0;
    $("next").disabled = frame === last();
    $("play").disabled = last() === 0;
    const end = selection.failed_case === active && frame === last();
    const event = current.events.find((e) => events[e.type] && e.time_s === seconds);
    text("stage-note", names[active] + (end ? " · 中断" : event ? " · " + events[event.type] : ""));
    for (const key of arms) {
      const branch = selection.runs[key],
        sample = point(branch);
      const node = $(key);
      node.disabled = !branch;
      press(key, key === active);
      node.querySelector("b").textContent = Number.isFinite(sample?.gap)
        ? gapLabel(sample.gap, selection.inputs.trigger_m) + " m"
        : "—";
      node.querySelector("small").textContent = sample
        ? (sample.speed * 3.6).toFixed(1) + " km/h · 制动量 " + (sample.brake * 100).toFixed(1) + "%"
        : branch
          ? "该时刻没有记录"
          : "本组未运行";
    }
    for (const item of $("marks").children)
      item.setAttribute("aria-pressed", String(Number(item.dataset.frame) === frame));
  }
  function move(to) {
    frame = Math.max(0, Math.min(to, last()));
    paint();
    viewer?.seek(frame);
  }
  function pause() {
    cancelAnimationFrame(loop);
    loop = 0;
    $("play").setAttribute("aria-label", "播放");
    $("play-glyph").setAttribute("d", "M7 4l13 8-13 8z");
  }
  function update() {
    if (!loop) return;
    const index = near((performance.now() - epoch) / 1000);
    if (index !== frame) move(index);
    if (frame === last()) {
      pause();
      onChange();
    } else loop = requestAnimationFrame(update);
  }
  $("play").onclick = () => {
    if (loop) {
      pause();
      onChange();
      return;
    }
    if (frame === last()) move(0);
    epoch = performance.now() - t() * 1000;
    $("play").setAttribute("aria-label", "暂停");
    $("play-glyph").setAttribute("d", "M6 5h4v14H6zM14 5h4v14h-4z");
    loop = requestAnimationFrame(update);
  };
  function scrub(index) {
    pause();
    move(index);
    onChange();
  }
  $("seek").oninput = (event) => scrub(+event.target.value);
  $("back").onclick = () => scrub(frame - 1);
  $("next").onclick = () => scrub(frame + 1);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && loop) {
      pause();
      onChange();
    }
  });

  function chart() {
    const threshold = selection.inputs.trigger_m;
    const samples = Object.values(selection.runs)
      .flatMap((r) => r.frames.slice(0, current.frames.length).map((f) => f.gap))
      .filter(Number.isFinite);
    const bottom = Math.min(threshold, ...samples),
      top = Math.max(threshold, ...samples),
      span = top - bottom || 1;
    const y = (value) => 88 - (76 * (value - bottom)) / span;
    const x = (i) => (1000 * i) / Math.max(1, last());
    $("lines").replaceChildren();
    function path(d, color, width, options = {}) {
      const node = document.createElementNS("http://www.w3.org/2000/svg", "path");
      for (const [key, v] of Object.entries({
        d,
        stroke: color,
        "stroke-width": width,
        "vector-effect": "non-scaling-stroke",
        fill: "none",
        ...options,
      }))
        node.setAttribute(key, v);
      $("lines").append(node);
    }
    path("M0 " + y(threshold) + "H1000", "#7588a3", 1, { "stroke-dasharray": "3 4" });
    text("threshold", threshold + " m");
    $("threshold").style.top = y(threshold) + "%";
    for (const key of arms) {
      const branch = selection.runs[key];
      if (!branch) continue;
      let d = "",
        start = true;
      for (const [i, f] of branch.frames.entries()) {
        if (i > last()) break;
        if (!Number.isFinite(f.gap)) {
          start = true;
          continue;
        }
        d += (start ? "M" : "L") + x(i).toFixed(2) + " " + y(f.gap).toFixed(3);
        start = false;
      }
      path(d, colors[key], key === active ? 2 : 1.4);
    }
    const stop = active === selection.failed_case;
    const marks = new Set();
    $("marks").replaceChildren();
    function add(value, caption, key) {
      if (marks.has(caption + value)) return;
      marks.add(caption + value);
      const button = el("button", time(value) + "  " + caption);
      button.dataset.frame = String(near(value));
      button.onclick = () => {
        if (key && key !== active) arm(key, value);
        else scrub(near(value));
      };
      $("marks").append(button);
    }
    for (const entry of cues()) {
      const source = arms.find((key) => selection.runs[key]?.events.includes(entry));
      const multiple =
        Object.values(selection.runs).filter((b) => b.events.some((e) => e.type === entry.type)).length > 1;
      add(entry.time_s, (multiple ? names[source] + " " : "") + events[entry.type], source);
    }
    add(current.frames.at(-1).t, stop ? "中断" : "结束", active);
  }
  function arm(key, seconds) {
    pause();
    active = key;
    current = selection.runs[key];
    const at =
      seconds ??
      (selection.failed_case === key
        ? current.frames.at(-1).t
        : (current.events.find((e) => e.type === "cutin_trigger")?.time_s ??
          current.events.find((e) => e.type === "brake_applied")?.time_s ??
          current.frames.at(-1).t));
    frame = near(at);
    $("seek").max = String(last());
    chart();
    paint();
    viewer?.setFrames(current.frames, frame);
    onChange();
  }
  for (const key of arms) $(key).onclick = () => arm(key, t());

  function follow(on) {
    following = on;
    press("follow", on);
    viewer?.follow(on);
  }
  $("follow").onclick = () => follow(!following);
  $("home").onclick = () => follow(false);
  $("mesh").onclick = () => {
    grid = !grid;
    press("mesh", grid);
    viewer?.layer(grid ? "mesh" : "survey");
  };
  function controls(enabled) {
    for (const id of buttons) $(id).disabled = !enabled || (id === "follow" && !current);
  }
  function reset() {
    pause();
    serial++;
    current = selection = active = null;
    frame = 0;
    controls(false);
    following = false;
    press("follow", false);
    show("ego", false);
    show("npc", false);
    if (viewer) {
      viewer.setFrames([]);
      viewer.home();
    }
    show("player", false);
    text("space-status", "正在读取轨迹…");
  }
  async function load(index, report, key, seconds) {
    selection = report;
    const token = serial;
    if (mounted !== index) {
      viewer?.destroy();
      viewer = null;
      mounted = null;
    }
    if (report.runs.approach) {
      show("player", true);
      arm(report.runs[key] ? key : report.failed_case || "approach", seconds);
    } else {
      text("now", "无轨迹");
      text("stage-note", "未能开始");
    }
    if (!viewer) {
      text("space-status", "正在读取三维几何…");
      try {
        const readGeometry = await data.shape(index);
        if (token !== serial) return;
        const created = await window.mountRoadworld($("space"), data.doc.worlds[index], {
          actors: true,
          assetRoot: "offline",
          actorHeight: data.doc.actor_half_extents[2],
          readGeometry,
          onProject: project,
          onOrbit: () => {
            following = false;
            press("follow", false);
          },
          onError: (message) => {
            text("space-status", message);
            controls(false);
          },
        });
        if (token !== serial) {
          created.destroy();
          return;
        }
        viewer = created;
        mounted = index;
        viewer.layer(grid ? "mesh" : "survey");
      } catch {
        if (token === serial) text("space-status", "三维视图需要 WebGL 2。可继续查看数值和时间轴。");
        return;
      }
    }
    text("space-status", "");
    viewer.setFrames(current?.frames || [], frame);
    viewer.home();
    controls(true);
  }
  return {
    pause,
    reset,
    load,
    get time() {
      return t();
    },
    get arm() {
      return active;
    },
  };
}
