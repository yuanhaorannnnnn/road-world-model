import { unzipSync, zipSync } from "/preview/viewer.bundle.js";
import { categories, changes, palette, voids, pc, load, pack, positions, order, offset } from "./sweep-data.mjs";
const { byId: $, params, text, json, url, save, icon } = RW;
const img = $("image"),
  ctx = img.getContext("2d", { alpha: false }),
  capture = $("capture");
const main = document.querySelector("main");
let world,
  base = {},
  frames = [],
  rail = [],
  active = 0,
  x = -1,
  y = -1,
  mode = "split",
  time = null,
  playback = null,
  controller,
  lock = false,
  node;
const num = (n) => n.toLocaleString();
const set = (id, value) => ($(id).textContent = value);
const selected = () => frames[active];
const error = (msg = "") => {
  set("error", msg);
  $("error").hidden = !msg;
};
const counted = (id, caption, value) => $(id).append(text("dt", caption), text("dd", value));
function pause() {
  if (playback) clearInterval(playback);
  playback = null;
  $("play").innerHTML = icon("play");
  $("play").setAttribute("aria-label", "往返播放");
}
function dispose() {
  pause();
  for (const f of frames) f?.close();
  frames = [];
}
function size() {
  const frame = selected();
  if (!frame) return;
  const { width, height } = frame.info,
    view = $("film");
  const scale = Math.min(view.clientWidth / width, view.clientHeight / height);
  capture.style.width = width * scale + "px";
  capture.style.height = height * scale + "px";
}
function probe() {
  const f = selected();
  if (!f) return;
  const { width, height } = f.info,
    i = y * width + x;
  const z = f.depth[i],
    actor = f.actors[i];
  $("locus").style.left = (100 * (x + 0.5)) / width + "%";
  $("locus").style.top = (100 * (y + 0.5)) / height + "%";
  set("uv", x + ", " + y);
  $("pixel").replaceChildren();
  counted("pixel", "原始来源", actor ? "车辆 #" + actor : categories[f.source[i]]);
  counted("pixel", "本次显示", changes[f.change[i]]);
  counted("pixel", "光轴深度", Number.isFinite(z) ? z.toFixed(3) + " m" : "缺测");
  if (f.blend && !actor) {
    counted("pixel", "高斯 / 既有插值", pc(f.blend[i], 255) + " / " + pc(f.fill[i], 255));
  }
  set(
    "note",
    actor
      ? "深度由车辆外形网格计算。拟合外观不改变车身轮廓。"
      : Number.isFinite(z)
        ? "光轴深度来自渲染记录，不能直接当作可行驶路面。"
        : "即使屏幕上有颜色，这个像素也无法提供空间坐标。",
  );
}
const hex = (v) => [1, 3, 5].map((i) => parseInt(v.slice(i, i + 2), 16));
function classify(frame) {
  const map = ctx.createImageData(img.width, img.height);
  const table = palette.map(hex),
    missing = voids.map(hex);
  for (let i = 0; i < frame.source.length; i++) {
    const code = frame.source[i],
      p = i * 4;
    const kind = code === 8 ? 4 : frame.change[i] ? 3 : code === 0 ? 1 : !Number.isFinite(frame.depth[i]) ? 2 : 0;
    const color = mode === "origin" ? table[code] : missing[kind];
    map.data[p] = color[0];
    map.data[p + 1] = color[1];
    map.data[p + 2] = color[2];
    map.data[p + 3] = 255;
  }
  ctx.putImageData(map, 0, 0);
}
function legend() {
  const root = $("legend"),
    f = selected();
  root.replaceChildren();
  const add = (copy, color) => {
    const item = text("span", copy);
    if (color) {
      const dot = text("i");
      dot.style.background = color;
      item.prepend(dot);
    }
    root.append(item);
  };
  if (!f) return;
  if (mode === "origin") {
    f.info.stats.source_pixels.forEach((n, i) => {
      if (n) add(categories[i], palette[i]);
    });
  } else if (mode === "missing") ["有深度", "未覆盖", "仅颜色", "本次补色", "车辆"].forEach((n, i) => add(n, voids[i]));
  else if (mode === "split") add("补色 " + pc(f.info.stats.display_inferred, f.info.stats.total));
  else add(f.info.width + " × " + f.info.height + " · 原始渲染");
}
function paint() {
  const f = selected();
  if (!f) return;
  const split = mode === "split";
  for (const id of ["flag", "bar", "rule"]) $(id).hidden = !split;
  if (mode === "original" || split) {
    ctx.drawImage(f.original, 0, 0);
    if (split) {
      const right = Math.round((img.width * Number($("bar").value)) / 100);
      if (right < img.width)
        ctx.drawImage(f.display, right, 0, img.width - right, img.height, right, 0, img.width - right, img.height);
      $("rule").style.left = $("bar").value + "%";
    }
  } else classify(f);
  probe();
}
function graph() {
  const root = $("distribution");
  root.replaceChildren();
  for (const [i, at] of rail.entries()) {
    const btn = text("button"),
      line = text("div"),
      value = text("i");
    const f = frames[i];
    btn.disabled = !f;
    btn.setAttribute("aria-pressed", String(i === active));
    const data = f?.info.stats;
    const p = data ? pc(data.no_background_depth, data.background) : "—";
    value.style.width = p === "—" ? "0%" : p;
    line.append(value);
    btn.append(text("span", offset(at)), line, text("small", p));
    btn.onclick = () => {
      pause();
      select(i);
    };
    root.append(btn);
  }
}
function values(f) {
  const s = f.info.stats;
  $("values").replaceChildren();
  counted("values", "原先未覆盖", num(s.raw_void) + " px");
  counted("values", "显示补色", num(s.display_inferred) + " px");
  counted("values", "仍然留空", num(s.left_blank) + " px");
  if (s.vehicle) counted("values", "车辆占画面", pc(s.vehicle, s.total));
  set(
    "limit",
    s.display_inferred
      ? "补色只用于显示。缺测深度与物理状态保持不变。"
      : "当前机位没有可补的空缺。此处没有同机位真值图，不能判断重建误差。",
  );
}
function select(i) {
  const f = frames[i];
  if (!f) return;
  active = i;
  const { width, height } = f.info;
  capture.hidden = true;
  img.width = width;
  img.height = height;
  if (x < 0 || x >= width || y >= height) {
    x = Math.floor(width * 0.5);
    y = Math.floor(height * 0.59);
  }
  capture.hidden = false;
  $("waiting").hidden = true;
  $("hole").disabled = !f.info.stats.display_inferred;
  set("position", offset(rail[i]));
  for (const [j, btn] of [...$("tiles").children].entries()) {
    btn.setAttribute("aria-pressed", String(j === i));
    $("track").children[j].classList.toggle("picked", i === j);
  }
  size();
  values(f);
  legend();
  paint();
  graph();
}
function placeholder() {
  const tiles = $("tiles"),
    track = $("track");
  tiles.replaceChildren();
  track.replaceChildren();
  tiles.parentNode.style.setProperty("--n", rail.length);
  rail.forEach((at, i) => {
    const btn = text("button"),
      thumb = text("canvas");
    btn.title = offset(at);
    btn.disabled = true;
    btn.setAttribute("aria-label", offset(at));
    btn.append(thumb, text("span", at === 0 ? "中心" : (at > 0 ? "+" : "−") + Number(Math.abs(at).toFixed(2)) + " m"));
    btn.onclick = () => {
      pause();
      select(i);
    };
    tiles.append(btn);
    track.append(text("i"));
  });
  $("values").replaceChildren();
  $("pixel").replaceChildren();
  $("legend").replaceChildren();
  set("waiting", "正在渲染中心机位");
  set("note", "");
  set("limit", "");
  set("position", "");
  $("waiting").hidden = false;
  capture.hidden = true;
  $("hole").disabled = true;
  graph();
}
function thumb(i, f) {
  const btn = $("tiles").children[i],
    c = btn.querySelector("canvas");
  c.width = 320;
  c.height = Math.round((320 * f.info.height) / f.info.width);
  c.getContext("2d").drawImage(f.original, 0, 0, c.width, c.height);
  btn.disabled = false;
}
function loading(value) {
  lock = value;
  for (const key of ["view", "seconds", "radius", "count"]) $(key).disabled = value;
  $("scan").innerHTML = icon(value ? "stop" : "camera") + (value ? "停止扫描" : "重新扫描");
  $("scan").setAttribute("aria-busy", String(value));
  $("play").disabled = value || frames.filter(Boolean).length !== rail.length;
  $("export").disabled = !!value || !frames.some(Boolean);
}
async function scan() {
  if (lock) {
    controller.abort();
    return;
  }
  error();
  let origin = "初始相机";
  const query = { ...base };
  if (node) {
    if (!$("seconds").checkValidity() || !$("seconds").value) {
      $("seconds").reportValidity();
      return;
    }
    time = Math.round($("seconds").valueAsNumber * 1000);
    query.time_ms = time;
    query.view = $("view").value;
    origin = node.name + " · " + (time / 1000).toFixed(2) + " s";
    $("back").href = url("/futures.html", world, { lab: base.lab, node: node.id, ms: time });
  } else if (base.pose) origin = "自选机位";
  dispose();
  x = -1;
  set("origin", origin);
  controller = new AbortController();
  rail = positions(Number($("count").value), Number($("radius").value));
  const indices = order(rail.length);
  active = indices[0];
  placeholder();
  loading(true);
  let progress = 0;
  try {
    for (const i of indices) {
      set("loading", "渲染 " + (progress + 1) + " / " + rail.length);
      const res = await fetch(url("/api/road/sweep", world), {
        method: "POST",
        body: JSON.stringify({ ...query, left_m: rail[i] }),
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
      });
      if (!res.ok) throw new Error((await res.json()).error || "当前机位不可用。");
      const f = await load(
        new Uint8Array(await res.arrayBuffer()),
        unzipSync,
        world,
        rail[i],
        frames[indices[0]]?.info,
      );
      if (controller.signal.aborted) {
        f.close();
        throw new DOMException("已停止", "AbortError");
      }
      frames[i] = f;
      thumb(i, f);
      progress++;
      if (progress === 1) {
        select(i);
        set("version", "世界 " + world.version + (f.info.branch ? " · 状态 " + f.info.branch.state_sha256 : ""));
      } else graph();
    }
    set("loading", "已生成 " + rail.length + " 个机位");
  } catch (e) {
    if (e.name !== "AbortError") error(e.message);
    set("loading", "已停止 · 保留 " + progress + " 个机位");
    if (!progress) set("waiting", "没有可用画面");
  } finally {
    loading(false);
  }
}
function sweep() {
  if (playback) return pause();
  let direction = active === rail.length - 1 ? -1 : 1;
  $("play").innerHTML = icon("pause");
  $("play").setAttribute("aria-label", "暂停");
  playback = setInterval(() => {
    select(active + direction);
    if (active === 0 || active === rail.length - 1) direction *= -1;
  }, 560);
}
function point(u, v) {
  const f = selected();
  if (!f) return;
  x = Math.max(0, Math.min(f.info.width - 1, Math.floor(u)));
  y = Math.max(0, Math.min(f.info.height - 1, Math.floor(v)));
  probe();
}
function find() {
  const f = selected();
  if (!f) return;
  let d = Infinity,
    p;
  const w = f.info.width;
  for (let i = 0; i < f.change.length; i++)
    if (f.change[i]) {
      const a = i % w,
        b = Math.floor(i / w),
        r = (a - x) ** 2 + (b - y) ** 2;
      if (r < d) {
        p = [a, b];
        d = r;
      }
    }
  if (p) {
    pause();
    point(...p);
  }
}
function wire() {
  new ResizeObserver(size).observe($("film"));
  $("bar").oninput = paint;
  $("play").onclick = sweep;
  $("hole").onclick = find;
  $("scan").onclick = scan;
  $("help").onclick = () => $("guide").showModal();
  for (const b of $("modes").children)
    b.onclick = () => {
      mode = b.dataset.mode;
      for (const z of $("modes").children) z.setAttribute("aria-pressed", String(b === z));
      legend();
      paint();
    };
  $("rule").onpointerdown = (e) => {
    e.preventDefault();
    $("rule").setPointerCapture(e.pointerId);
  };
  $("rule").onpointermove = (e) => {
    if (!$("rule").hasPointerCapture(e.pointerId)) return;
    const r = img.getBoundingClientRect();
    $("bar").value = (100 * (e.clientX - r.left)) / r.width;
    paint();
  };
  img.onclick = (e) => {
    pause();
    const rect = img.getBoundingClientRect();
    point(((e.clientX - rect.left) * img.width) / rect.width, ((e.clientY - rect.top) * img.height) / rect.height);
  };
  img.onkeydown = (e) => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (d) {
      e.preventDefault();
      pause();
      point(x + d[0], y + d[1]);
    }
  };
  $("export").onclick = async () => {
    $("export").disabled = true;
    try {
    const data = await pack(frames.filter(Boolean), zipSync);
      save(data, "sweep.zip");
    } catch (e) {
      error(e.message);
    } finally {
      $("export").disabled = false;
    }
  };
  addEventListener("pagehide", (e) => {
    controller?.abort();
    pause();
    if (!e.persisted) dispose();
  });
}
async function start() {
  world = await RW.selected();
  if (!world.sweeps) throw new Error("请打开支持机位对照的本地服务。");
  set("world", RW.friendly(world));
  $("world").href = url("/index.html", world);
  document.title = RW.friendly(world) + " · 偏轨扫描";
  $("back").href = url("/preview/", world);
  set("description", "固定朝向与投影，横移相机。点选机位对照补色与真实缺口。");
  if (params.has("lab")) {
    const labId = params.get("lab");
    if (!/^[0-9a-f]{32}$/.test(labId)) throw new Error("无效的分支 ID。");
    const lab = await json(url("/api/futures/" + labId, world));
    node = lab.nodes.find((a) => a.id === params.get("node"));
    time = Number(params.get("ms"));
    if (!node || !Number.isSafeInteger(time) || time < 0 || time > node.end_ms || time % lab.physics_ms !== 0)
      throw new Error("分支在此时刻没有物理样本。");
    base = { lab: labId, node: node.id };
    $("seconds").value = (time / 1000).toFixed(2);
    $("seconds").max = node.end_ms / 1000;
    $("branch").hidden = false;
    $("back").querySelector("span").textContent = "返回分支";
    set("description", "锁定同一时刻的车辆状态，只移动镜头。不会向控制器发送画面。");
  } else if (params.has("pose")) {
    const saved = JSON.parse(sessionStorage.getItem(RW.scope(world) + ".scan") || "null");
    if (!saved || saved.id !== params.get("pose")) throw new Error("自选机位已过期，请在空间视图中重新取景。");
    base.pose = { world_from_camera: saved.pose };
  }
  main.hidden = false;
  wire();
  await scan();
}
start().catch((e) => error(e.message));
