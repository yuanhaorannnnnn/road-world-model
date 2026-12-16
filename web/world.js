// One navigation context for the catalog, editors, session and review. Do
// not carry over an ID or draft when the underlying road package changes.
(() => {
  const params = new URLSearchParams(location.search);
  const byId = (id) => document.getElementById(id);
  const digits = (value, places = 3) => Number(value.toFixed(places)).toFixed(places);
  // A centimetre readout must not change the side of a strict trigger or turn
  // an overtake into a zero gap. The unrounded number remains in the export.
  function gapLabel(gap, threshold) {
    const label = gap.toFixed(2);
    const rounded = Number(label);
    if (Number.isFinite(threshold)) {
      if (gap < threshold && rounded >= threshold) return "< " + threshold;
      if (gap > threshold && rounded <= threshold) return "> " + threshold;
      if (gap === threshold && rounded !== gap) return String(gap);
    }
    if (rounded === 0 && gap !== 0) return gap < 0 ? "< 0" : "> 0";
    return label;
  }
  const icon = (id) => '<svg aria-hidden="true"><use href="/icons.svg#' + id + '"/></svg>';
  const text = (tag, copy = "", className) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    node.textContent = copy;
    return node;
  };
  function url(path, world, options = {}) {
    const target = new URL(path, location.origin);
    for (const [key, value] of Object.entries({
      world: world?.id ?? params.get("world"),
      version: world?.version ?? params.get("version"),
      ...options,
    })) {
      if (value != null) target.searchParams.set(key, value);
    }
    return target.pathname + target.search;
  }
  async function json(path, body, signal) {
    const res = await fetch(path, {
      signal,
      ...(body === undefined
        ? {}
        : {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          }),
    });
    const data = await res.json();
    if (!res.ok) {
      const error = new Error(data.error || "服务暂不可用");
      if (data.schema === "roadworld.failed_comparison.v1") error.failure = data;
      throw error;
    }
    return data;
  }
  const friendly = (w) =>
    w.title !== w.id ? w.title : w.source_id && w.source ? [w.source.split(" ")[0], w.source_id].join(" ") : w.id;
  const rendererName = (w) =>
    w.renderer === "district" ? "航测与激光重建" :
    w.renderer === "scenery"
      ? "三维环境 · " + w.scenery.name
      : w.renderer === "layered"
        ? "高斯融合 · gsplat"
        : w.renderer === "streetcrafter"
          ? "高斯重建"
          : w.renderer === "projective"
            ? (w.synthetic ? "多视角投影" : "实拍投影")
            : w.renderer === "points"
              ? "点云重建"
              : "自定义渲染";
  const type = (w) => (w.synthetic ? "程序生成" : rendererName(w));
  const roadId = (w) => w.visual_parent || w.id;
  function onePerRoad(worlds, selected, {preferFusion = false} = {}) {
    const priority = (w) => {
      if (w.id === selected?.id) return 4;
      if (!w.available) return 0;
      if (preferFusion && w.renderer === "layered" && !w.error) return 3;
      return w.visual_parent ? 1 : 2;
    };
    const roads = new Map();
    for (const w of worlds) {
      const group = roadId(w),
        other = roads.get(group);
      if (!other || priority(w) > priority(other)) roads.set(group, w);
    }
    return [...roads.values()];
  }
  async function selected() {
    const catalog = await json("/api/worlds");
    const key = params.get("world") || catalog.default;
    const world = catalog.worlds.find((entry) => entry.id === key);
    if (!world) throw new Error("找不到这个世界，请返回世界库重新选择。");
    if (params.has("version") && params.get("version") !== world.version)
      throw new Error("道路包已更新，请从世界库重新打开。");
    if (!world.available) throw new Error(world.error || "道路包未就绪。");
    return {
      ...world,
      buildable: ["library", "session"].includes(catalog.build_mode),
      futures: catalog.futures === true,
      traffic: catalog.traffic === true,
      benchmarks: catalog.benchmarks === true,
      objects: catalog.objects === true,
      sweeps: catalog.sweeps === true,
    };
  }
  const scope = (w) => "roadworld." + w.id + "." + w.version;
  function framing(bounds) {
    // Keep both visible vehicle silhouettes in the crop, with space for
    // labels. Do not widen the original camera or assume a fixed road axis.
    const boxes = Object.values(bounds || {});
    if (!boxes.length) return { left: 0.5, right: 0.5 };
    return { left: Math.min(...boxes.map((b) => b[0])), right: Math.max(...boxes.map((b) => b[2])) };
  }
  function imageLeft(framing, viewport, image) {
    const { left, right } = framing;
    const margin = 0.08 * viewport;
    const lower = Math.max(viewport - image, margin - left * image);
    const upper = Math.min(0, viewport - margin - right * image);
    if (lower <= upper) return Math.max(lower, Math.min(upper, (viewport - image) * 0.5));
    return Math.min(0, Math.max(viewport - image, (viewport - (left + right) * image) / 2));
  }
  function save(blob, filename) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }
  function wire(root = document) {
    root
      .querySelectorAll("[data-icon]")
      .forEach((node) => node.insertAdjacentHTML("afterbegin", icon(node.dataset.icon)));
    for (const link of root.querySelectorAll("a[data-world]")) link.href = url(link.getAttribute("href"));
  }
  const caseNames = (kind) =>
    kind === "scan"
      ? { delivered: "正常接收", withheld: "屏蔽扫描" }
      : { approach: "正常接近", early_brake: "提前制动" };
  window.RW = {
    cameraNames: Object.freeze({ chase: "车后", elevated: "高位", cockpit: "前视" }),
    caseNames,
    params,
    byId,
    icon,
    text,
    url,
    json,
    friendly,
    type,
    rendererName,
    roadId,
    onePerRoad,
    selected,
    scope,
    save,
    wire,
    framing,
    imageLeft,
    digits,
    gapLabel,
  };
  document.addEventListener("DOMContentLoaded", () => wire());
})();
