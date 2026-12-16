// The source label belongs to the delivered image. A browser's optional
// redraw, compositor FPS and simulation timestamps are separate quantities.
(() => {
  const names = {
    "oriented-discs": "定向面元",
    projective: "多视角投影",
    landscape: "三维布景",
    district: "街区网格",
    "guided-gsplat": "gsplat · 多视角融合",
    gsplat: "gsplat",
    external: "外部底图 · GPU 合成",
  };
  RW.cameraRenderer = (camera) => {
    const type = /^roadworld\.gpu\.([a-z-]+)\.v\d+$/.exec(camera.backend || "")?.[1];
    return names[type] || camera.backend || "相机";
  };

  const format = (ms) => ms.toFixed(ms < 10 ? 2 : 1) + " ms";
  function chart(samples) {
    const bound = Math.max(5, Math.ceil(Math.max(...samples) / 5) * 5);
    const pts = samples.map((t, i) => [272 - (samples.length - i - 1) * (268 / 29), 46 - 44 * t / bound]);
    const line = "M" + pts.map((p) => p.join(" ")).join(" L");
    const $ = RW.byId;
    $("meter-dot").setAttribute("cx", pts.at(-1)[0]);
    $("meter-dot").setAttribute("cy", pts.at(-1)[1]);
    $("meter-line").setAttribute("d", line);
    $("meter-fill").setAttribute("d", line + " V46 H" + pts[0][0] + " Z");
    $("meter-plot").setAttribute("aria-label", "最近 " + samples.length + " 帧，最慢 " + format(Math.max(...samples)));
  }

  RW.attachCameraMeter = () => {
    const $ = RW.byId, pulse = $("camera-pulse"), panel = $("camera-meter");
    const save = $("meter-save"), error = $("meter-error");
    let current = null;
    if (!panel.showPopover) {
      panel.hidden = true;
      return () => {};
    }
    function show() {
      if (!current || !panel.matches(":popover-open")) return;
      const { sensor, stamp, costs } = current;
      const seq = costs.render_ms, sorted = [...seq].sort((a, b) => a - b);
      const at = (seq.length - 1) * 0.95;
      const lo = Math.floor(at), hi = Math.ceil(at);
      const p95 = sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo);
      $("meter-seq").textContent = "#" + stamp.sequence;
      $("meter-device").textContent = sensor.gpu;
      $("meter-last").textContent = format(seq.at(-1));
      $("meter-window").textContent = "P95 · 近 " + seq.length + " 帧";
      $("meter-p95").textContent = format(p95);
      $("meter-source").textContent = RW.cameraRenderer(sensor) + " · " + sensor.codec;
      $("meter-cadence").textContent = stamp.width + " × " + stamp.height + " · " + 1000 / costs.period_ms + " Hz";
      $("meter-time").textContent = stamp.pose_time_s.toFixed(3) + " s";
      $("meter-delivery").textContent = stamp.delivery_time_s.toFixed(3) + " s";
      $("meter-size").textContent = Math.ceil(costs.bytes / 1024) + " KiB";
      chart(seq);
    }

    // Pin the displayed receipt at click time even if a later one arrives
    // during download. Never download the browser's WebGL rendering.
    save.onclick = async () => {
      if (!current) return;
      const { stamp, costs } = current;
      save.disabled = true;
      error.hidden = true;
      try {
        const response = await fetch(stamp.url, { cache: "no-store" });
        if (!response.ok) throw Error("expired");
        const frame = await response.blob();
        if (frame.type !== "image/jpeg" || frame.size !== costs.bytes) throw Error("invalid frame");
        RW.save(frame, "roadworld-" + stamp.run_id.slice(0, 8) + "-" + stamp.view + "-" + stamp.sequence + ".jpg");
      } catch {
        if (current?.stamp.run_id === stamp.run_id) {
          error.textContent = "原帧已不可用，请暂停后保存最新画面。";
          error.hidden = false;
        }
      } finally {
        save.disabled = false;
      }
    };
    panel.addEventListener("toggle", show);
    return (sensor, stamp, costs) => {
      if (sensor?.runtime !== "gpu" || !stamp || !costs || !costs.render_ms.length ||
          stamp.sequence !== costs.sequence || stamp.run_id !== costs.run_id) {
        current = null;
        pulse.hidden = true;
        if (panel.matches(":popover-open")) panel.hidePopover();
        error.hidden = true;
        return;
      }
      current = { sensor, stamp, costs };
      pulse.hidden = false;
      $("camera-cost").textContent = format(costs.render_ms.at(-1));
      show();
    };
  };
})();
