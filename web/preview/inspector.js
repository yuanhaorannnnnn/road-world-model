(async () => {
  const { byId: $, selected, url, json, friendly, type } = RW;
  const status = $("load-status");
  const modes = Array.from(document.querySelectorAll("[data-mode]"));
  const warning = (message) => {
    $("warning").textContent = message;
    $("warning").hidden = false;
  };
  const probe = (hit) => {
    $("surface-summary").textContent = hit.message;
    const xyz = (v) => v?.map((x) => RW.digits(x)).join(", ") || "—";
    $("surface-position").textContent = xyz(hit.position);
    $("surface-normal").textContent = xyz(hit.normal);
    $("surface-delta").textContent = hit.position ? (hit.delta * 1000).toFixed(2) + " mm" : "—";
    $("surface-angle").textContent = hit.position ? hit.angle.toFixed(2) + "°" : "—";
  };
  try {
    const w = await selected();
    RW.depthReport(w);
    $("asset-id").textContent = friendly(w);
    $("drive").href = url("/drive.html", w);
    $("arrange").href = url(w.traffic ? "/traffic.html" : "/scenario-editor/", w);
    $("open-sweep").hidden = !w.sweeps;
    $("open-sweep").href = url("/sweep.html", w);
    $("name").textContent = friendly(w);
    document.title = friendly(w) + " · 探索空间";
    $("inventory").textContent = [
      type(w),
      w.triangles?.toLocaleString() + " 个接触三角面",
      w.surfels?.toLocaleString() + " 面元",
    ].join(" · ");
    if (w.checked_views) {
      $("quality").hidden = false;
      $("quality").href = url("/quality.html", w);
      $("quality").querySelector("span").textContent = "核验 " + w.checked_views + " 个留出视角";
    }
    if (w.registered) {
      $("review").href = url("/replay.html", w, { run: "registered", view: "world" });
      $("review").hidden = false;
    }
    const [bundle, runtime] = await Promise.all([
      import("/preview/viewer.bundle.js").catch(() => {
        throw new Error("空间组件未就绪，请在项目根目录运行 npm run build --prefix web/preview。");
      }),
      json(url("/api/status", w)),
    ]);
    const road = runtime.road;
    if (!runtime.ready || road.manifest_sha256 !== w.version)
      throw new Error(runtime.error || "当前道路版本与预览不匹配。");
    const renderDigest =
      runtime.camera.checkpoint_sha256 ||
      runtime.camera.appearance_sha256 ||
      runtime.camera.scenery_sha256 ||
      runtime.camera.asset_sha256;
    for (const [k, d] of Object.entries({
      manifest: w.version,
      mesh: road.asset_sha256[road.contact.mesh],
      checkpoint: renderDigest,
    })) {
      $(k + "-digest").textContent = d?.slice(0, 12) || "未使用";
      $(k + "-digest").title = d || "";
    }
    $("runtime-match").textContent = "接触网格与运行版本一致";
    let discData;
    function onDiscProbe({ request, hit }) {
      $("disc-note").textContent = hit ? "命中面元 #" + hit.index : "这条射线没有命中面元。";
      const report = {
        schema: "roadworld.disc-probe.v1",
        world: w.id,
        version: w.version,
        surface_sha256: w.surfel_sha256,
        request,
        hit,
      };
      const rows = $("disc-data");
      rows.replaceChildren();
      if (hit) {
        const vec = (v) => v.map((x) => RW.digits(x)).join(", ");
        const z = viewer.getGround(...hit.point);
        for (const [label, value] of [
          ["中心 XYZ（m）", vec(hit.centre)],
          ["法向", vec(hit.normal)],
          ["半径", (hit.radius_m * 100).toFixed(1) + " cm"],
          ["支撑点数", hit.input_support_count ?? "未记录"],
          ["交点 XYZ（m）", vec(hit.point)],
          ["镜头到交点", hit.distance_m.toFixed(3) + " m"],
          ["交点相对路面", z == null ? "无接触网格" : RW.digits(hit.point[2] - z) + " m"],
        ])
          rows.append(RW.text("dt", label), RW.text("dd", value));
      }
      $("save-disc").disabled = false;
      $("save-disc").onclick = () =>
        RW.save(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }), w.id + "-disc.json");
    }
    const viewer = await bundle.mountWorld($("viewport"), w, {
      onWarning: warning,
      onProbe: probe,
      onError: warning,
      onDiscs: (data) => (discData = data),
      onDiscProbe,
    });
    if (w.scenery) {
      $("landscape-name").textContent = friendly(w) === w.scenery.name ? "合成环境" : w.scenery.name;
      $("landscape-size").textContent = w.scenery.triangles.toLocaleString() + " 个环境三角面 · 种子 " + w.scenery.seed;
      $("scene-asset").href = url("/api/road/scenery.glb", w);
      $("scene-asset").download = w.id + "-scenery.glb";
      $("remix").href = url("/create.html", w, { source: "design" });
      $("remix").hidden = !w.buildable || !Number.isFinite(w.scenery.spawn_m);
      $("crossing-view").onclick = () => viewer.frameLandscape();
    }
    $("density").onclick = () => {
      const on = $("density").getAttribute("aria-pressed") !== "true";
      $("density").setAttribute("aria-pressed", String(on));
      $("density-key").hidden = !on;
      viewer.density(on);
    };
    const inspect = RW.viewInspector(w, viewer, bundle.unzipSync);
    RW.walk(w, viewer, inspect);
    const data = viewer.preview;
    if (data) {
      $("runtime-match").textContent = "道路包、网格和高斯权重一致";
      $("inventory").textContent += " · " + data.splats.toLocaleString() + " 高斯点";
    }
    const hint = "拖动旋转 · 双指或滚轮缩放 · 点选网格查询";
    const scope = {
      scenery: "这是合成环境。选择接触范围可查看车辆能得到路面支撑的区域。",
      support: "青色投影是车辆接触网格。为展示完整范围，覆盖面透过前景显示。切换接触网格可查询高程。",
      survey:
        "为看清路面，空间视图会淡出前景遮挡物。" +
        (data?.assets["centres.ply"] ? "此处叠加了着色的高斯中心与道路面元。" : "点云来自此包的几何面元。"),
      points: "道路包的几何面元，保留原有空洞。无颜色记录时使用统一着色。",
      mesh: "仅显示参与物理接触的三角面。网格外无高程支持。",
      context: "仅显示更大范围、较粗的视觉面元。只用于补充画面，物理接触、几何扫描与车辆遮挡均使用原有几何。",
      splats: "高斯背景只代表已重建区域，偏离采集视角可能出现空洞。未观测环境以浅灰显示。",
      overlay: "同一视角下的高斯背景与接触网格。两层可见范围不一定相同。",
    };
    const activate = (v) => {
      for (const b of modes) b.setAttribute("aria-pressed", String(b.dataset.mode === v));
      const discs = v === "surfels";
      const scenery = ["scenery", "support"].includes(v);
      $("landscape-info").hidden = !scenery;
      if (scenery && !$("lanes").hidden) $("surface-tab").click();
      $("disc").hidden = !discs;
      document.querySelector(".disc-tools").hidden = !discs || !(discData?.maxCount > 0);
      if (discs) {
        if (!$("lanes").hidden) $("surface-tab").click();
        $("density-key").querySelector("span").textContent = String(discData.maxCount);
        scope.surfels =
          "按实际半径和法向显示定向圆盘。" +
          (discData.hasRGB ? "颜色来自面元记录。" : "此包没有面元原色，默认按法向着色。") +
          "面元不代表连续的接触面。";
      }
      document.querySelector(".probe").hidden = scenery || discs || !$("lanes").hidden;
      $("inspector-tabs").hidden = discs || scenery || !w.alignment;
      $("scope").textContent = scope[v];
      status.textContent = hint;
      if (scenery)
        status.textContent = v === "support" ? "青色 · 车辆接触网格" : "合成环境 · 拖动旋转 · 滚轮或双指缩放";
      if (discs) status.textContent = "拖动旋转 · 点选面元查看支撑点数与法向";
    };
    let token = 0,
      first = true,
      firstScene = true;
    for (const b of modes) {
      const name = b.dataset.mode,
        full = ["overlay", "splats"].includes(name);
      if (full && !data) continue;
      const scenery = ["scenery", "support"].includes(name);
      if (scenery && !w.scenery) continue;
      if (name === "context" && !w.photography?.context) continue;
      b.hidden = b.disabled = false;
      b.onclick = async () => {
        const id = ++token;
        if (full) status.textContent = "正在载入完整高斯背景…";
        if (scenery) status.textContent = "正在核对环境与道路版本…";
        if (name === "surfels") status.textContent = "正在载入面元法向和半径…";
        try {
          await viewer.layer(name);
          if (token !== id) return;
          if (scenery && firstScene) {
            viewer.frameLandscape();
            firstScene = false;
          }
          if (full && first) {
            viewer.nearRoad();
            first = false;
          }
          activate(name);
        } catch (e) {
          if (token === id) {
            status.textContent = "当前图层加载失败，其他图层仍可使用。";
            warning(e.message);
          }
        }
      };
    }
    for (const [id, action] of Object.entries({
      "home-view": viewer.home,
      "near-view": viewer.nearRoad,
      "zoom-in": () => viewer.zoom(0.75),
      "zoom-out": () => viewer.zoom(1.33),
      "curb-view": data?.curb && viewer.curb,
    })) {
      if (action) {
        $(id).disabled = $(id).hidden = false;
        $(id).onclick = action;
      }
    }
    activate("survey");
    if (w.scenery) {
      const initial = RW.params.get("layer") === "support" ? "support" : "scenery";
      await modes.find((b) => b.dataset.mode === initial).onclick();
    }
    if (w.alignment) {
      await RW.laneInspector(w, viewer, () => document.querySelector('[data-mode="survey"]').click());
    }
    addEventListener("pagehide", (e) => {
      if (!e.persisted) viewer.destroy();
    });
  } catch (e) {
    status.textContent = "当前空间不可用";
    warning(e.message);
    $("runtime-match").textContent = "未完成核对";
  }
})();
