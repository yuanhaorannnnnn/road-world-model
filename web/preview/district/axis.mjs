import { axisSections, branchName, nearestDrive, nearestSample, missingSpans, exportAxis } from "./axis-model.mjs";
import { clamp } from "./tracks.mjs";

const { byId: $, text } = RW;
const fm = (n) => n.toLocaleString("zh-CN");
const metres = (v, d = 2) => v.toFixed(d) + " m";
const good = "#75f9d7",
  missing = "#ff9872";
const naming = { ground: "地面层", contact: "接触面", aerial: "航测投影" };
import { profile } from "./axis-profile.mjs";
const present = (p, key) => Number.isFinite(p[key]);

function paint(node) {
  const ratio = Math.min(2.5, devicePixelRatio || 1);
  const w = node.clientWidth,
    h = node.clientHeight;
  node.width = Math.round(w * ratio);
  node.height = Math.round(h * ratio);
  const g = node.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { g, w, h };
}

export function coverage(world, doc, guide, assets, jump, signal) {
  const header = doc.proof?.axis_sections,
    dlg = $("axis");
  if (!header) return null;
  const picker = $("axis-list"),
    scrub = $("axis-at"),
    map = $("axis-map"),
    strip = $("axis-strip");
  const atlas = doc.textures.atlas;
  let paths, drive, image, fetching, inverse;
  let active = 0,
    index = 0,
    field = "contact",
    zoom = "branch",
    gaps = [],
    anchor = null;
  const branch = () => paths[active];
  const point = () => branch().rows[index];
  const states = (key) => [...dlg.querySelectorAll("[data-" + key + "]")];
  const zooms = states("zoom"),
    measures = states("measure");
  function switchField(next) {
    field = next;
    gaps = missingSpans(paths, field);
    $("axis-missing").disabled = !gaps.length;
    for (const btn of measures) btn.setAttribute("aria-pressed", String(btn.dataset.measure === field));
    update();
  }
  function paintStrip() {
    const { g, w, h } = paint(strip);
    const rows = branch().rows;
    g.fillStyle = "#138976";
    g.fillRect(0, 4, w, h - 8);
    g.fillStyle = "#d96842";
    for (const span of gaps) {
      if (span.branch !== active) continue;
      const left = (span.begin * w) / rows.length;
      g.fillRect(Math.min(w - 2, left), 4, Math.max(2, ((span.end - span.begin + 1) * w) / rows.length), h - 8);
    }
    const x = clamp((index * w) / (rows.length - 1), 3, w - 3);
    g.fillStyle = "#fff";
    g.fillRect(x - 3, 0, 6, h);
    g.fillStyle = "#182e43";
    g.fillRect(x - 1.6, 0, 3.2, h);
  }
  function paintMap() {
    const { g, w, h } = paint(map);
    if (!w || !h) return;
    const selected = branch(),
      here = point();
    const graph = zoom === "profile";
    $("axis-credit").textContent = graph
      ? "横轴为本段里程 · 纵轴为 " + doc.reference.vertical + " 高度，单位为米"
      : image?.naturalWidth
        ? atlas.credit
        : "未载入底图 · 仅显示测点";
    map.setAttribute(
      "aria-label",
      graph ? "轴线纵向剖面，点选测点或使用样本滑块" : "点选地图查看轴线样本，或使用样本滑块",
    );
    if (graph) {
      inverse = profile(g, w, h, selected.rows, index, doc.origin[2], field);
      return;
    }
    const area = zoom === "all" ? paths : [selected];
    let xmin = Infinity,
      xmax = -Infinity,
      ymin = Infinity,
      ymax = -Infinity;
    for (const segment of area)
      for (const p of segment.rows) {
        xmin = Math.min(xmin, p.x);
        xmax = Math.max(xmax, p.x);
        ymin = Math.min(ymin, p.y);
        ymax = Math.max(ymax, p.y);
      }
    const cx = zoom === "point" ? here.x : (xmin + xmax) / 2;
    const cy = zoom === "point" ? here.y : (ymin + ymax) / 2;
    const scale =
      zoom === "point"
        ? Math.min(w, h) / 91
        : Math.min((w - 96) / Math.max(104, xmax - xmin), (h - 178) / Math.max(88, ymax - ymin));
    if (scale <= 0) return;
    const px = (x) => w / 2 + (x - cx) * scale,
      py = (y) => h / 2 - (y - cy) * scale;
    inverse = (x, y) => ({ x: cx + (x - w / 2) / scale, y: cy - (y - h / 2) / scale });
    g.fillStyle = "#1a2b3c";
    g.fillRect(0, 0, w, h);
    if (image?.naturalWidth) {
      const [[l, b], [r, t]] = atlas.bounds;
      g.drawImage(image, px(l), py(t), (r - l) * scale, (t - b) * scale);
      g.fillStyle = "#0b142538";
      g.fillRect(0, 0, w, h);
    }
    g.lineJoin = "round";
    g.lineCap = "round";
    function trace(rows, stroke, width, step = 1) {
      g.beginPath();
      g.strokeStyle = stroke;
      g.lineWidth = width;
      for (let i = 0; i < rows.length; i += step) g.lineTo(px(rows[i].x), py(rows[i].y));
      const last = rows.at(-1);
      g.lineTo(px(last.x), py(last.y));
      g.stroke();
    }
    for (const b of paths) if (b !== selected) trace(b.rows, "#e1ebfd70", 1.7, 5);
    trace(selected.rows, "#071b2d", 7);
    trace(selected.rows, good, 3.7);
    for (const span of gaps) {
      if (span.branch !== active) continue;
      const rows = selected.rows.slice(span.begin, span.end + 1);
      if (rows.length > 1) trace(rows, missing, 4);
      const p = rows[0];
      g.fillStyle = missing;
      g.beginPath();
      g.arc(px(p.x), py(p.y), 3.3, 0, 2 * Math.PI);
      g.fill();
    }
    const x = px(here.x),
      y = py(here.y);
    g.beginPath();
    g.arc(x, y, 8.5, 0, Math.PI * 2);
    g.fillStyle = "#102634";
    g.fill();
    g.lineWidth = 2;
    g.strokeStyle = "#fff";
    g.stroke();
    g.fillStyle = present(here, field) ? good : missing;
    g.beginPath();
    g.arc(x, y, 4.5, 0, Math.PI * 2);
    g.fill();
    const len = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].filter((v) => v * scale < Math.min(0.2 * w, 85)).at(-1);
    if (len && w > 410) {
      g.fillStyle = "#f6fbff";
      g.fillRect(w - 21 - len * scale, h - 49, len * scale, 2);
      g.font = "12px sans-serif";
      g.textAlign = "right";
      g.fillText(len + " m", w - 21, h - 56);
    }
  }
  function update() {
    if (!paths || !dlg.open) return;
    const r = branch(),
      p = point(),
      available = present(p, field);
    picker.value = String(active);
    scrub.max = r.rows.length - 1;
    scrub.value = String(index);
    scrub.setAttribute("aria-valuetext", metres(p.s));
    for (const btn of zooms) btn.setAttribute("aria-pressed", String(zoom === btn.dataset.zoom));
    $("axis-field").textContent = naming[field] + " · 当前测点";
    $("axis-present").textContent = available ? "有记录" : "缺测";
    $("axis-present").dataset.gap = !available;
    const hits = r.rows.reduce((n, p) => n + Number(present(p, field)), 0);
    $("axis-hits").textContent = fm(hits) + " / " + fm(r.count) + " 个位置有记录";
    $("axis-gaps").textContent = "缺 " + fm(r.count - hits);
    $("axis-position").textContent = metres(p.s);
    $("axis-prev").disabled = index === 0;
    $("axis-next").disabled = index === r.count - 1;
    $("axis-coordinate").textContent =
      "LV95   E " + (p.x + doc.origin[0]).toFixed(2) + "   N " + (p.y + doc.origin[1]).toFixed(2);
    const values = $("axis-values");
    values.replaceChildren();
    for (const [label, value] of [
      ["地面层", p.ground],
      ["接续路面", p.fringe],
      ["构筑物路面", p.structures],
      ["航测顶面", p.aerial],
      ["物理接触面", p.contact],
      ["地面层 − 接触面", p.ground != null && p.contact != null ? p.ground - p.contact : null],
    ]) {
      const diff = label.includes("−");
      const dd = text(
        "dd",
        value == null ? (diff ? "证据不足" : "—") : metres(value + (diff ? 0 : doc.origin[2]), 3),
      );
      dd.dataset.gap = diff && value == null;
      values.append(text("dt", label), dd);
    }
    const bridge = p.ground == null && (p.fringe != null || p.structures != null);
    $("axis-note").textContent = bridge
      ? "这里可见另一层铺装。该层独立记录，保留地面层的缺测。"
      : field === "aerial"
        ? "航测取垂直方向最高交点，可能命中树冠、车辆或桥面。"
        : p.contact == null
          ? "此坐标没有接触高度。可查看附近的行驶轨迹。"
          : "各层高度采用 " + doc.reference.vertical + " 高程基准。空项表示没有该层记录。";
    anchor = nearestDrive(drive, p);
    $("axis-drive").textContent = "查看最近行车位置 · 相距 " + metres(anchor.distance, 1);
    paintMap();
    paintStrip();
  }
  function select(b, i, mode = zoom) {
    active = b;
    index = clamp(i, 0, branch().count - 1);
    zoom = mode;
    update();
  }
  for (const btn of zooms) btn.onclick = () => select(active, index, btn.dataset.zoom);
  for (const btn of measures) btn.onclick = () => switchField(btn.dataset.measure);
  picker.onchange = () => select(Number(picker.value), 0, zoom === "profile" ? zoom : "branch");
  scrub.oninput = () => select(active, Number(scrub.value));
  $("axis-prev").onclick = () => select(active, index - 1);
  $("axis-next").onclick = () => select(active, index + 1);
  $("axis-missing").onclick = () => {
    const gap = gaps.find((g) => g.branch > active || (g.branch === active && g.begin > index)) || gaps[0];
    if (gap) select(gap.branch, gap.begin, zoom === "profile" ? zoom : "point");
  };
  map.onclick = (e) => {
    if (!inverse) return;
    if (zoom === "profile") {
      select(active, inverse(e.offsetX));
      return;
    }
    const p = inverse(e.offsetX, e.offsetY);
    let dist = Infinity,
      target;
    for (const [i, b] of paths.entries()) {
      if (zoom !== "all" && i !== active) continue;
      const candidate = nearestSample(b.rows, p);
      if (candidate.distance < dist) {
        dist = candidate.distance;
        target = [i, candidate.index];
      }
    }
    if (target) select(...target);
  };
  strip.onclick = (e) => select(active, Math.round(((branch().count - 1) * e.offsetX) / strip.clientWidth));
  $("axis-drive").onclick = () => {
    dlg.close();
    jump(anchor.survey);
  };
  $("axis-download").onclick = () => {
    const file = exportAxis(world, doc, branch(), point());
    RW.save(new Blob([JSON.stringify(file)], { type: "application/json" }), world.id + "-axis-" + active + ".json");
  };
  const observer = new ResizeObserver(() => {
    if (paths && dlg.open) update();
  });
  observer.observe(map);
  signal?.addEventListener("abort", () => observer.disconnect(), { once: true });
  async function load() {
    const body = await assets.read(header, signal);
    const values = axisSections(doc.proof, body);
    drive = Array.from(guide.index(guide.columns[0]), (s) => guide.at(s));
    picker.replaceChildren(...values.map((v, i) => new Option(branchName(v.name), String(i))));
    paths = values;
    $("axis-credit").textContent = atlas?.credit ?? doc.meta.label;
    if (atlas) {
      image = new Image();
      image.onload = () => {
        if (paths && dlg.open) paintMap();
      };
      image.src = assets.location(atlas);
    }
  }
  async function open(survey) {
    if (dlg.open) return;
    dlg.showModal();
    $("axis-message").textContent = "正在核对测点…";
    try {
      await (fetching ??= load());
      if (!dlg.open || signal?.aborted) return;
      $("axis-message").hidden = true;
      $("axis-grid").hidden = false;
      $("axis-download").disabled = false;
      const near = guide.at(survey);
      let best = Infinity;
      for (const [i, r] of paths.entries()) {
        const q = nearestSample(r.rows, near);
        if (q.distance < best) {
          best = q.distance;
          active = i;
          index = q.index;
        }
      }
      zoom = "branch";
      switchField("contact");
      picker.focus({ preventScroll: true });
    } catch (e) {
      fetching = null;
      $("axis-grid").hidden = true;
      $("axis-download").disabled = true;
      $("axis-message").hidden = false;
      $("axis-message").textContent = e.message || "轴线数据暂时不可用。";
    }
  }
  return { open };
}
