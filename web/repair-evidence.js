import { atlasInfo, pixelInfo } from "./repair-data.mjs";
const { byId: $, text } = RW;
const fmt = (v) => v.toLocaleString("zh-CN");
const pc = (n, d) => (d ? ((n * 100) / d).toFixed(1) + "%" : "—");
const mae = (s) => (s?.mae == null ? "—" : s.mae.toFixed(3));
export const colors = { good: "#2867df", unknown: "#ecaa43", missing: "#8597b3", moved: "#187e75" };
function row(dl, k, v, tint) {
  const dt = text("dt", k);
  if (tint) {
    const swatch = text("i", "", "mark");
    swatch.style.setProperty("--tint", tint);
    dt.prepend(swatch);
  }
  dl.append(dt, text("dd", v));
}
function scoreLine(label, score, impact = "") {
  const wrap = text("div"),
    b = text("b", mae(score));
  b.dataset.impact = impact;
  wrap.append(text("small", label), b);
  return wrap;
}
export function scores(meta, item) {
  const object = meta.kind === "actor";
  const { scores: s, counts: c } = $("scope").value === "all" ? meta : item;
  const left = object ? s.before : s.projected,
    right = s.repair;
  const change = left.mae != null && right.mae != null ? right.mae - left.mae : null;
  const impact = change === null || !change ? "" : change > 0 ? "worse" : "better";
  $("scoreline").replaceChildren(
    scoreLine(object ? "修复前" : "原投影", left),
    text("span", "→"),
    scoreLine(meta.diagnostic ? "诊断预览" : "修复候选", right, impact),
  );
  $("term").textContent = object ? "前景 RGB 误差" : "静态 RGB 误差";
  const msg = $("verdict");
  msg.dataset.impact = impact;
  msg.textContent =
    change === null
      ? "没有共同评分像素"
      : !change
        ? "平均绝对误差持平"
        : (change < 0 ? "平均绝对误差降低 " : "平均绝对误差升高 ") +
          (Math.abs(change) < 0.0005 ? "不足 0.001" : Math.abs(change).toFixed(3));
  $("domain").textContent =
    fmt(c.scored) +
    " 个" +
    (object ? "有效前景像素，使用预乘颜色。" : "有观测依据的静态像素。") +
    "按通道取平均绝对误差，范围 0–255。";
  const stats = $("coverage"),
    bar = $("distribution"),
    test = $("control");
  const pieces = object
    ? [
        ["可评分前景", c.scored, colors.good],
        ["有效背景", c.supported - c.scored, colors.unknown],
        ["无效区域", c.requested - c.supported, colors.missing],
      ]
    : [
        ["可评分", c.scored, colors.good],
        ["已取色，缺少静态真值", c.unscored_support, colors.unknown],
        ["缺少来源", c.unsupported, colors.missing],
      ];
  $("coverage-label").textContent = object ? "留出画面" : "遮挡区 · " + fmt(c.requested) + " 像素";
  stats.replaceChildren();
  bar.replaceChildren();
  bar.setAttribute("aria-label", pieces.map(([k, n]) => k + " " + pc(n, c.requested)).join("，"));
  for (const [label, n, color] of pieces) {
    if (n) {
      const segment = text("span");
      segment.style.setProperty("--tint", color);
      segment.style.width = (n / c.requested) * 100 + "%";
      segment.title = label + " " + pc(n, c.requested);
      bar.append(segment);
    }
    row(stats, label, fmt(n), color);
  }
  if (object) row(stats, "有效区改色", fmt(c.changed));
  else row(stats, "静态覆盖率", pc(c.scored, c.static));
  $("control-label").textContent = object ? "错位检查 · 裸高斯" : "错位检查 · 左移 " + meta.shift_left_m + " m";
  test.replaceChildren();
  if (object) {
    row(test, "错位 0.5 m 的前景误差", mae(s.shifted));
    $("meaning").textContent = "错位列仅用原始高斯投影。候选使用图集融合，不能把两者之差全部归因于错位。";
  } else {
    row(test, "共同评分像素", fmt(s.shifted_common.pixels));
    row(test, "对齐 / 错位误差", mae(s.repair_vs_shifted) + " / " + mae(s.shifted_common));
    $("meaning").textContent = "仅比较原位置和错位后都有来源的像素。补色不会新增深度、激光回波或接触面。";
  }
}
function witness(el, head, tail, detail) {
  const entry = text("div", "", "source"),
    line = text("div", "", "between");
  line.append(text("b", head), text("em", tail));
  entry.append(line, text("span", detail));
  el.append(entry);
}
function chip(rgb) {
  const swatch = text("span");
  swatch.className = "mark";
  swatch.style.setProperty("--tint", "rgb(" + rgb.join(",") + ")");
  return swatch;
}
export function atlas(record) {
  const a = record.meta.atlas,
    v = $("record"),
    host = $("record-value");
  host.replaceChildren();
  if (!a) return;
  const rec = atlasInfo(record, Number(v.value) - 1);
  $("record-number").textContent = rec ? fmt(Number(v.value)) + " / " + fmt(a.changed) : "无改色";
  v.hidden = !rec;
  if (!rec) return;
  const label = (p) => "帧 " + p.frame + " · 相机 " + p.camera_id + " · (" + p.x + ", " + p.y + ")";
  const change = text("p", label(rec.target));
  const rgb = text("p");
  rgb.append(
    chip(rec.before),
    rec.before.join(" "),
    document.createTextNode("　→　"),
    chip(rec.after),
    rec.after.join(" "),
  );
  const intro = text("div", "", "atlas-intro");
  intro.append(change, rgb, text("p", rec.agree ? "来源颜色一致" : "来源不足或存在分歧，须目检。", "muted"));
  host.append(intro);
  for (const s of rec.sources) witness(host, "训练裁剪", pc(s.weight, 1), label(s));
}
export function sample(record, v, bitmap, point, compare) {
  const m = record.meta,
    actor = m.kind === "actor";
  const { x, y } = point,
    i = y * v.width + x,
    host = $("witness"),
    patches = $("patches");
  host.replaceChildren();
  patches.replaceChildren();
  const wrong = compare === "shifted" && !actor;
  const p = pixelInfo(v, record.files, i, wrong);
  $("position").textContent = "X " + x + "　Y " + y;
  for (const [column, caption] of [
    [compare, "左侧"],
    ["repair", m.diagnostic ? "诊断图" : "候选"],
    ["reference", "留出图"],
  ]) {
    if (column === "reference" && caption === "左侧") continue;
    const canvas = text("canvas"),
      item = text("div");
    const col = m.columns.indexOf(column);
    const size = actor ? 23 : 39,
      h = (size - 1) / 2;
    canvas.width = canvas.height = size;
    const ctx = canvas.getContext("2d"),
      lx = Math.max(0, x - h),
      ly = Math.max(0, y - h);
    const w = Math.min(v.width, x + h + 1) - lx,
      height = Math.min(v.height, y + h + 1) - ly;
    ctx.drawImage(bitmap, col * v.width + lx, ly, w, height, lx - x + h, ly - y + h, w, height);
    const rgb = ctx.getImageData(h, h, 1, 1).data.slice(0, 3);
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 0.65;
    ctx.strokeRect(h - 1, h - 1, 3, 3);
    ctx.strokeStyle = "#16438c";
    ctx.lineWidth = 0.45;
    ctx.strokeRect(h - 0.4, h - 0.4, 1.8, 1.8);
    item.append(canvas, text("small", caption), text("b", rgb.join(" ")));
    patches.append(item);
  }
  const info = $("classification");
  if (actor) {
    info.textContent = !p.valid ? "无有效观测" : p.foreground ? "参与前景误差计算" : "有效背景，不计入前景误差";
    const dl = text("dl");
    row(dl, "候选不透明度", pc(p.coverage, 1));
    row(dl, "有效区颜色变化", p.valid ? (p.changed ? "有变化" : "无变化") : "—");
    host.append(dl, text("p", "留出像素由多个高斯和图集采样共同合成。可在「训练图集」逐条审查改色来源。", "muted"));
    return;
  }
  if (!p.state) {
    info.textContent = "位于遮挡区外";
    host.append(text("p", "这里保留留出画面原色，不计入修复误差。", "muted"));
    return;
  }
  const phrase = wrong ? "错位对照" : "修复候选";
  const meaning =
    p.reason === 1
      ? "缺少主深度"
      : p.reason === 2
        ? "没有可见的静态来源"
        : p.layer !== 1
          ? "可取色，缺少静态真值"
          : "有来源和留出观测";
  info.textContent = phrase + " · " + meaning;
  const dl = text("dl");
  row(dl, "目标类别", ["排除区", "静态", "天空"][p.layer] || "未知");
  row(dl, "原位光轴深度", Number.isFinite(p.z) ? p.z.toFixed(3) + " m" : "无支持");
  if (p.sources.length) row(dl, "来源视角", String(p.sources.length));
  host.append(dl);
  if (!wrong && p.flags) {
    const labels = ["仅一次采集", "颜色分歧", "最近邻采样", "其他相机", "路面网格支撑"].filter(
      (s, i) => p.flags & (1 << i),
    );
    host.append(text("p", labels.join(" · "), "flag"));
  }
  for (const d of p.sources)
    witness(
      host,
      d.frame + " · " + d.camera_id,
      pc(d.weight, 1),
      "(" +
        d.u.toFixed(2) +
        ", " +
        d.v.toFixed(2) +
        ") · " +
        (d.interpolated ? "双线性" : "最近邻") +
        " · 深度差 " +
        d.dz.toFixed(3) +
        " m" +
        (d.context ? " · 扩展几何" : ""),
    );
}
export function identity({ meta: m, hash }) {
  const list = $("details");
  list.replaceChildren();
  row(list, "版本", m.version);
  row(list, "候选报告", m.report_sha256);
  if (m.parent_sha256) row(list, "原素材", m.parent_sha256);
  row(list, "ZIP 摘要", hash);
  $("notice").textContent = "已核对文件摘要和当前机位的误差，不能由此证明来源真实性。" + m.warning;
}
