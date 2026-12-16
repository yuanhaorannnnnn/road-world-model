// Optional input provenance. Never overwrite the active view, its measurements
// or the source image when the user compares another geometric hypothesis.
RW.returnPanel = function (world, { frame, unzip, selection, viewer, probe }) {
  const $ = RW.byId,
    panel = $("returns"),
    image = $("return-map");
  const button = document.querySelector('[data-ink="returns"]');
  button.hidden = !world.fit_points || world.renderer !== "projective";
  const save = $("return-export"),
    retry = $("return-retry");
  let active = false,
    pending,
    record,
    base,
    branch = false,
    step = 0;
  const count = (n) => n.toLocaleString("zh-CN");
  const set = (name, value) => {
    $(name).textContent = value;
  };
  const units = (n) => n.toFixed(3) + " m";
  const width = () => frame().info.width;
  const canvas = image.getContext("2d", { alpha: false, willReadFrequently: true });
  function paintMap() {
    const current = frame();
    const { width, height } = current.info;
    image.width = width;
    image.height = height;
    canvas.drawImage(current.bitmap, 0, 0);
    base = canvas.getImageData(0, 0, width, height);
    const c = base.data;
    for (let k = 0; k < record.shades.length; k++) {
      const d = record.shades[k],
        i = k * 4;
      const l = c[i] * 0.22 + c[i + 1] * 0.69 + c[i + 2] * 0.09;
      if (d > 1) {
        c[i] = 19 + 0.22 * l;
        c[i + 1] = 30 + 0.22 * l;
        c[i + 2] = 49 + 0.22 * l;
      } else {
        const weight = Math.abs(d),
          gray = (1 - weight) * (96 + 0.56 * l);
        c[i] = gray + (d < 0 ? 31 : 255) * weight;
        c[i + 1] = gray + (d < 0 ? 237 : 79) * weight;
        c[i + 2] = gray + (d < 0 ? 222 : 117) * weight;
      }
    }
  }
  function refresh() {
    if (!active || !record) return;
    const p = selection().last;
    const pixel = p ? p.pixel[1] * width() + p.pixel[0] : -1;
    const hit = record.lookup(pixel);
    canvas.putImageData(base, 0, 0);
    if (p) {
      canvas.beginPath();
      canvas.arc(p.pixel[0] + 0.5, p.pixel[1] + 0.5, image.width * 0.018, 0, 2 * Math.PI);
      canvas.lineWidth = image.width * 0.014;
      canvas.strokeStyle = "#102333";
      canvas.stroke();
      canvas.lineWidth = image.width * 0.006;
      canvas.strokeStyle = "#fff";
      canvas.stroke();
    }
    $("ret-reading").hidden = !hit;
    $("ret-empty").hidden = !!hit;
    set("ret-live", hit ? units(hit.z) : "—");
    set("ret-gap", hit ? (hit.z > hit.estimated ? "+" : "") + units(hit.z - hit.estimated) : "—");
    if (!hit) {
      set(
        "ret-empty",
        !record.summary.extended
          ? "当前机位没有扩展深度。"
          : !record.summary.matched
            ? "扩展层没有同像素的原始点。"
            : !p
              ? "选取有深度的像素，或定位一处分歧。"
              : frame().support[pixel] < 6
                ? "所选像素不在扩展层。"
                : "这个像素没有原始点落入。",
      );
      return;
    }
    set("ret-point", (hit.capture == null ? "NPZ · " : "扫描 " + hit.capture + " · ") + "点序号 " + count(hit.row));
    set("ret-base", units(hit.estimated));
    set("ret-direct", units(hit.z));
    const delta = hit.z - hit.estimated;
    set("ret-delta", (delta > 0 ? "+" : "") + units(delta));
    $("ret-delta").className = Math.abs(delta) > 0.0005 ? (delta < 0 ? "nearer" : "further") : "";
    set("ret-action", hit.substitute ? "沿像素中心改用原始点深度" : "保留扩展深度");
    set("ret-xyz", "原始点 XYZ（m）  " + hit.xyz.map((z) => z.toFixed(3)).join(" · "));
  }
  function draw() {
    if (!active || !record || !viewer()) return;
    $("return-main").setAttribute("aria-pressed", String(!branch));
    $("return-alt").setAttribute("aria-pressed", String(branch));
    viewer().compare(record.shades, branch ? record.depth : null);
    set("ret-mode", branch ? "替代深度" : "原取景深度");
    $("ret-mode").hidden = false;
    refresh();
  }
  function jump() {
    if (!record?.highlights.length || !active) return;
    const list = record.highlights;
    // Sample consecutive image bands in scan order. Never select by an error
    // against a held-out measurement. Those are not available in this panel.
    const n = Math.min(12, list.length);
    const next = list[Math.floor((((step++ % n) + 0.5) * list.length) / n)];
    probe(next % width(), Math.floor(next / width()));
    set("ret-next-text", "下一处分歧");
  }
  $("return-next").onclick = jump;
  image.onclick = (e) => {
    if (!record || !active) return;
    const r = image.getBoundingClientRect();
    probe(
      Math.floor(((e.clientX - r.left) * image.width) / r.width),
      Math.floor(((e.clientY - r.top) * image.height) / r.height),
    );
  };
  $("return-main").onclick = () => {
    branch = false;
    draw();
  };
  $("return-alt").onclick = () => {
    branch = true;
    draw();
  };
  save.onclick = () => {
    if (active && record) RW.save(record.blob, world.id + "-returns.zip");
  };
  async function request() {
    if (pending || !active) return;
    const a = frame();
    const job = (pending = new AbortController());
    const isCurrent = () => pending === job && a === frame() && !job.signal.aborted;
    retry.hidden = true;
    save.disabled = true;
    $("return-result").hidden = true;
    set("return-wait", "正在将重建用的原始点投到当前机位…");
    try {
      const res = await fetch(RW.url("/api/road/returns", world), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ view_json_sha256: a.manifestDigest, camera: a.request }),
        signal: job.signal,
      });
      if (!res.ok) throw new Error((await res.json()).error || "没有原始点对照。");
      const blob = await res.blob();
      const { readReturns } = await import("./return-data.mjs");
      if (!isCurrent()) return;
      const result = await readReturns(a, unzip(new Uint8Array(await blob.arrayBuffer())));
      if (!isCurrent()) return;
      record = { ...result, blob };
      const { matched, extended, changed, separation_m } = result.summary;
      set("return-wait", "");
      set("ret-mm", separation_m);
      set("ret-coverage", count(matched) + " / " + count(extended));
      set("ret-changed", count(changed));
      set("ret-next-text", "定位分歧");
      $("return-next").hidden = !changed;
      $("return-alt").disabled = !changed;
      $("return-result").hidden = false;
      paintMap();
      save.disabled = false;
      draw();
    } catch (e) {
      if (!isCurrent()) return;
      set("return-wait", e.message);
      retry.hidden = false;
    } finally {
      if (isCurrent()) pending = null;
    }
  }
  retry.onclick = request;
  function show(on) {
    active = on;
    panel.hidden = !on;
    $("ret-mode").hidden = true;
    set("ret-live", "—");
    set("ret-gap", "—");
    if (!on) return;
    branch = false;
    if (record) draw();
    else request();
  }
  return {
    show,
    selection: refresh,
    peer(item) {
      if (!item || !active || !record) return;
      const pixel = item.pixel[1] * width() + item.pixel[0];
      if (record.depth[pixel] !== item.optical_z_m) return branch ? item.optical_z_m : record.depth[pixel];
    },
    clear() {
      show(false);
      pending?.abort();
      record = base = pending = null;
      step = 0;
      save.disabled = true;
      panel.scrollTop = 0;
      image.width = image.height = 1;
    },
  };
};
