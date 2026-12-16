RW.timeline = function (report, details, onSeek) {
  const { byId: $, text } = RW;
  const [main, alternative] = details.keys;
  const normal = report.runs[main],
    early = report.runs[alternative];
  const t = normal.frames.map((f) => f.t),
    end = t.at(-1);
  if (
    !Number.isFinite(end) ||
    end <= 0 ||
    early.frames.length !== t.length ||
    t.some((v, i) => v !== early.frames[i].t || (i > 0 && v <= t[i - 1]))
  )
    throw new Error("轨迹时间轴不一致，无法进行同刻对照。");
  const index = (value) => {
    const estimated = Math.max(0, Math.min(t.length - 1, Math.round((value - t[0]) / report.dt)));
    if (Math.abs(value - t[estimated]) < 1e-6) return estimated;
    return t.reduce((near, v, i) => (Math.abs(v - value) < Math.abs(t[near] - value) ? i : near), 0);
  };
  const gaps = [...normal.frames, ...early.frames].map((f) => f.gap);
  const min = Math.min(...gaps),
    max = Math.max(...gaps);
  const range = Math.max(5, max - min);
  const step = [1, 2, 5, 10, 20, 50, 100, 200].find((s) => s >= range / 5) || 200;
  const low = Math.floor(min / step) * step - step * 0.5;
  const high = Math.ceil(max / step) * step + step * 0.5;
  const y = (v) => 72 - (72 * (v - low)) / (high - low);
  const graph = (run, color) => {
    const points = run.frames
      .map((f, i) => (i ? "L" : "M") + ((1400 * f.t) / end).toFixed(2) + " " + y(f.gap).toFixed(2))
      .join("");
    return '<path d="' + points + '" stroke="' + color + '" vector-effect="non-scaling-stroke"/>';
  };
  const levels = [high - step * 1.5, low + step * 1.5];
  const marks = Array.from(document.querySelectorAll(".ordinate"));
  $("curve").innerHTML =
    levels
      .map((v, i) => {
        marks[i].textContent = v + " m";
        return '<path d="M0 ' + y(v) + ' H1400" stroke="#dae2f1" stroke-width="1" stroke-dasharray="3 4"/>';
      })
      .join("") +
    graph(normal, "#235bfa") +
    graph(early, "#9461d6");
  const markers = document.querySelector(".markers");
  const critical = [];
  const brake =
    early.events.find((e) => e.type === "brake_command") || early.events.find((e) => e.type === "brake_applied");
  const short = { cutin_trigger: "触发", cutin_complete: "完成", cross: "越线", chassis_collision: "接触" };
  const events = normal.events.filter((e) => short[e.type]).map((e) => [e, main, short[e.type]]);
  if (brake) events.push([brake, alternative, "提前制动"]);
  if (report.kind === "scan") {
    for (const event of normal.events) if (event.type === "brake_applied") events.push([event, main, "制动生效"]);
    for (const event of early.events)
      if (event.type === "chassis_collision") events.push([event, alternative, "屏蔽后接触"]);
  }
  for (const [event, key, label] of events.sort((a, b) => a[0].time_s - b[0].time_s)) {
    const i = index(event.time_s);
    const button = text("button", label);
    button.dataset.tick = i;
    button.dataset.run = key;
    button.title = details.labels[key] + " · " + details.name(event) + " · " + t[i].toFixed(2) + " s";
    button.setAttribute("aria-label", button.title);
    button.style.left = (100 * t[i]) / end + "%";
    button.onclick = () => onSeek(t[i], key);
    markers.append(button);
    critical.push(i);
  }
  for (const run of [normal, early]) for (const event of run.events) critical.push(index(event.time_s));
  critical.sort((x, y) => x - y);
  function resize() {
    const width = $("rail").clientWidth;
    if (!width) return;
    const curve = $("curve");
    marks.forEach((element, i) => {
      element.style.top =
        curve.getBoundingClientRect().top -
        $("rail").getBoundingClientRect().top +
        (y(levels[i]) * curve.clientHeight) / 72 -
        element.clientHeight / 2 +
        "px";
      element.hidden = i > 0 && levels[0] === levels[1];
    });
    const n = Math.max(2, Math.min(7, Math.floor(width / 42)));
    $("ticks").replaceChildren();
    for (let i = 0; i <= n; i++) {
      const sec = (i * end) / n;
      $("ticks").append(text("span", Number(sec.toFixed(1)) + "s"));
    }
    let last = -5;
    for (const b of markers.children) {
      b.classList.remove("crowded");
      const x = (t[Number(b.dataset.tick)] / end) * width;
      const half = b.clientWidth / 2;
      const shift = Math.max(half - x, Math.min(width - x - half, 0));
      b.style.setProperty("--shift", shift + "px");
      const crowded = x + shift - half < last + 3;
      b.classList.toggle("crowded", crowded);
      if (!crowded) last = x + shift + half;
    }
  }
  const observer = new ResizeObserver(resize);
  observer.observe($("rail"));
  $("seek").max = t.length - 1;
  $("seek").oninput = () => onSeek(t[+$("seek").value]);
  $("duration").textContent = end.toFixed(2) + " s";
  const list = document.querySelector("aside .eventList");
  let active;
  function paint(i, key) {
    const now = t[i],
      run = report.runs[key];
    if (active !== key) {
      active = key;
      list.replaceChildren(text("h2", details.labels[key] + "事件"));
      if (!run.events.length) list.append(text("p", "本次未记录到事件。"));
      for (const event of run.events) {
        const b = text("button", details.name(event));
        b.append(text("b", event.time_s.toFixed(2) + " s"));
        b.onclick = () => onSeek(event.time_s, key);
        b.dataset.tick = index(event.time_s);
        b.dataset.run = key;
        list.append(b);
      }
    }
    $("clock").textContent = now.toFixed(2).padStart(5, "0");
    $("refTime").textContent = now.toFixed(2) + " s";
    $("rail").style.setProperty("--progress", (100 * now) / end + "%");
    $("seek").value = i;
    $("seek").setAttribute("aria-valuetext", now.toFixed(2) + " 秒");
    for (const b of document.querySelectorAll("[data-tick]"))
      b.setAttribute("aria-current", String(+b.dataset.tick === i && b.dataset.run === key));
    const event = run.events.find((e) => index(e.time_s) === i);
    $("event").textContent = event ? details.name(event) : i === 0 ? "起点" : i === t.length - 1 ? "结束" : "";
    document.querySelector('[data-do="prev"]').disabled = !i;
    document.querySelector('[data-do="next"]').disabled = i === t.length - 1;
  }
  return { t, index, paint, resize, critical };
};
