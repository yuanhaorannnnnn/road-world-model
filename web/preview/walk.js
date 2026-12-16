// Static, calibrated free camera. At most one request is in flight. Keep just
// the newest requested pose, and inspect only the last fully decoded image.
RW.walk = function (world, viewer, inspect) {
  const { byId: $, url, json, icon, optics } = RW;
  const { clamp, heading, position, rotate, translate, atStation } = optics;
  const modal = $("walk"),
    image = $("walk-image"),
    photo = $("walk-photo");
  const field = $("walk-field"),
    status = $("walk-status"),
    target = $("walk-aim");
  const pick = $("walk-pick"),
    play = $("walk-play"),
    slider = $("walk-s");
  const cue = field.querySelector(".walk-cue"),
    mini = field.querySelector(".walk-map");
  const steps = [...modal.querySelectorAll(".walk-pad [data-key]")];
  const keys = new Set();
  const allowed = new Set(["a", "s", "d", "w", "r", "f", "arrowup", "arrowdown", "arrowleft", "arrowright"]);
  const limit = 1.43;
  const cadence = 100;
  let arrival = RW.params.get("inspect") === "walk" ? RW.params.get("station") : null;
  let origin,
    base,
    current,
    path,
    request = null,
    active = false,
    opening = 0,
    serial = 0;
  let yaw = 0,
    pitch = 0,
    station = 0,
    free = false,
    playing = false,
    u,
    v;
  let frame = 0,
    last = 0,
    down,
    startAt = -Infinity,
    timer = 0,
    loaded = false;
  $("walk-name").textContent = RW.friendly(world);
  function show(message = "") {
    status.textContent = message;
    status.hidden = !message;
  }
  function fit() {
    if (!current) return;
    const scale = Math.min(field.clientWidth / current.width, field.clientHeight / current.height);
    photo.style.width = Math.floor(current.width * scale) + "px";
    photo.style.height = Math.floor(current.height * scale) + "px";
    place();
  }
  const observer = new ResizeObserver(fit);
  observer.observe(field);
  function place() {
    target.style.left = ((u + 0.5) / current.width) * 100 + "%";
    target.style.top = ((v + 0.5) / current.height) * 100 + "%";
    target.title = u + ", " + v;
    pick.title = "查看像素 " + u + ", " + v + " 的颜色、深度与来源";
  }
  function mapView(info) {
    const map = $("walk-map"),
      ctx = map.getContext("2d");
    const m = info.world_from_camera,
      [x, y, z] = position(m);
    const ground = viewer.getGround(x, y);
    $("walk-height").textContent = ground == null ? "此处无接触网格" : "相对路面 " + (z - ground).toFixed(2) + " m";
    $("walk-position").textContent = [x, y, z].map((v, i) => "XYZ"[i] + " " + v.toFixed(1)).join("  ") + " m";
    // Fixed map orientation follows the initial road heading, not the lens.
    const h = world.spawn.yaw_rad,
      c = Math.cos(h),
      s = Math.sin(h);
    const at = (px, py) => [177 + 5 * (c * (px - x) + s * (py - y)), 100 - 5 * (c * (py - y) - s * (px - x))];
    ctx.clearRect(0, 0, map.width, map.height);
    ctx.strokeStyle = "#cedef320";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let j = 0; j <= 354; j += 25) {
      ctx.moveTo(j, 0);
      ctx.lineTo(j, 200);
      ctx.moveTo(0, j);
      ctx.lineTo(354, j);
    }
    ctx.stroke();
    if (path) {
      const projection = path.project(x, y),
        start = projection?.[0] ?? 0;
      const from = Math.max(path.start, start - 60),
        to = Math.min(path.end, start + 60);
      ctx.strokeStyle = "#c3d8e6";
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i <= 96; i++) {
        const p = path.at(Math.min(to, from + ((to - from) * i) / 96));
        if (p) ctx.lineTo(...at(p.x_m, p.y_m));
      }
      ctx.stroke();
    }
    const ray = (u, v) => optics.rayPoint(info, u, v, 17);
    const left = ray(0, info.height / 2),
      right = ray(info.width, info.height / 2);
    if (left && right) {
      ctx.beginPath();
      ctx.moveTo(177, 100);
      ctx.lineTo(...at(...left));
      ctx.lineTo(...at(...right));
      ctx.closePath();
      ctx.fillStyle = "#7af2ce50";
      ctx.fill();
      ctx.strokeStyle = "#96f4d2";
      ctx.stroke();
    }
    ctx.fillStyle = "#f7fffe";
    ctx.beginPath();
    ctx.arc(177, 100, 7.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = "#1862ec";
    ctx.beginPath();
    ctx.arc(177, 100, 4, 0, 2 * Math.PI);
    ctx.fill();
  }
  function showFrame(info, bitmap, job) {
    current = info;
    if (!origin) {
      base = origin = info.world_from_camera;
      u = Math.floor(info.width / 2);
      v = Math.floor(info.height * 0.67);
    }
    image.width = info.width;
    image.height = info.height;
    image.getContext("2d", { alpha: false }).drawImage(bitmap, 0, 0);
    image.dataset.sha256 = info.jpeg_sha256;
    photo.hidden = cue.hidden = mini.hidden = false;
    const n = info.width * info.height,
      counts = info.counts;
    $("walk-coverage").textContent =
      "有限深度 " + (100 * (1 - (counts[0] + counts[3] + counts[8]) / n)).toFixed(1) + "%";
    $("walk-source").textContent = info.reprojection
      ? "图像投影 " + (100 * info.reprojection.supported_rgb_fraction).toFixed(1) + "%"
      : RW.rendererName(world);
    fit();
    mapView(info);
    if (job.serial === serial) {
      pick.disabled = false;
      show();
      if (arrival != null) {
        const value = Number(arrival);
        arrival = null;
        if (!path || !Number.isFinite(value) || value < 0 || value > path.end) {
          show("所选位置超出可用参考轨迹。当前显示起点。");
        } else if (value > 0 && moveTo(value)) {
          show("正在生成所选位置的画面…");
          commit();
        }
      }
    }
  }
  async function pump() {
    if (active || !request || !modal.open) return;
    const wait = cadence - (performance.now() - startAt);
    if (wait > 1) {
      if (!timer)
        timer = setTimeout(() => {
          timer = 0;
          void pump();
        }, Math.ceil(wait));
      return;
    }
    const job = request;
    request = null;
    active = true;
    startAt = performance.now();
    let bitmap;
    try {
      const res = await fetch(url("/api/road/view.jpg", world), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(job.body),
      });
      if (!res.ok) throw new Error((await res.json()).error || "漫游机位不可用。");
      const info = JSON.parse(res.headers.get("X-Roadworld-View"));
      if (
        info?.schema !== "roadworld.view-preview.v1" ||
        info.world !== world.id ||
        info.version !== world.version ||
        (world.appearance_sha256 && info.renderer.appearance_sha256 !== world.appearance_sha256)
      )
        throw new Error("画面版本与所选世界不一致，请重新进入。");
      bitmap = await createImageBitmap(await res.blob());
      if (bitmap.width !== info.width || bitmap.height !== info.height) throw new Error("相机画幅与返回数据不一致。");
      if (job.opening === opening && modal.open) showFrame(info, bitmap, job);
    } catch (error) {
      if (job.opening === opening && modal.open) {
        stop();
        request = null;
        show(error.message);
      }
    } finally {
      bitmap?.close();
      active = false;
      if (request) void pump();
    }
  }
  function commit() {
    if (!modal.open) return;
    pick.disabled = true;
    request = { opening, serial: ++serial, body: base ? { world_from_camera: rotate(base, yaw, pitch) } : {} };
    if ($("walk-extra").getAttribute("aria-pressed") === "true") request.body.extended = true;
    void pump();
  }
  function labelStation() {
    slider.value = station;
    const digits = Number.isInteger(station * 10) ? 1 : 2;
    $("walk-station").textContent = free ? "自由位置" : (station > 0 ? "+" : "") + station.toFixed(digits) + " m";
  }
  function moveTo(s) {
    if (!origin || !path) return false;
    const next = clamp(s, path.start, path.end);
    const pose = atStation(origin, path, next, viewer.getGround);
    if (!pose) {
      toggle(false);
      labelStation();
      show("这里没有接触网格，已停在上一机位。");
      return false;
    }
    base = pose;
    station = next;
    free = false;
    labelStation();
    return true;
  }
  function tick(t) {
    frame = 0;
    if (!modal.open || !base || document.hidden) return stop();
    const dt = clamp((t - last) * 0.001, 0, 0.12);
    last = t;
    let update = false;
    if (playing) {
      update = moveTo(station + dt * 4);
      if (station >= path.end) toggle(false);
    }
    if (keys.size) {
      const delta = (a, b) => Number(keys.has(a)) - Number(keys.has(b));
      const f = delta("w", "s"),
        l = delta("a", "d"),
        h = delta("r", "f");
      yaw += dt * delta("arrowleft", "arrowright");
      pitch = clamp(pitch + dt * delta("arrowup", "arrowdown"), -limit, limit);
      if (f || l || h) {
        free = true;
        labelStation();
        const step = (dt * 4) / Math.max(1, Math.hypot(f, l));
        base = translate(base, f * step, l * step, h * dt * 2, heading(base) + yaw);
      }
      update = true;
    }
    if (update) commit();
    if (keys.size || playing) frame = requestAnimationFrame(tick);
  }
  function animate() {
    if (frame) return;
    last = performance.now() - 16;
    frame = requestAnimationFrame(tick);
  }
  function toggle(value) {
    playing = value;
    const name = value ? "暂停漫游" : "沿参考轨迹前进";
    play.innerHTML = icon(value ? "pause" : "play");
    play.title = name;
    play.setAttribute("aria-label", name);
    if (playing) animate();
  }
  function stop() {
    down = null;
    keys.clear();
    toggle(false);
    cancelAnimationFrame(frame);
    frame = 0;
    for (const key of steps) key.classList.remove("pressed");
  }
  function press(key) {
    if (!base || keys.has(key)) return;
    if (!key.startsWith("arrow")) toggle(false);
    keys.add(key);
    steps.find((b) => b.dataset.key === key)?.classList.add("pressed");
    // A single tap moves a small, deterministic step even between two paints.
    const [f, l, h] = { w: [1, 0, 0], a: [0, 1, 0], s: [-1, 0, 0], d: [0, -1, 0], r: [0, 0, 1], f: [0, 0, -1] }[
      key
    ] || [0, 0, 0];
    if (f || l || h) {
      free = true;
      labelStation();
      base = translate(base, f * 0.22, l * 0.22, h * 0.1, heading(base) + yaw);
    } else {
      yaw += 0.032 * (Number(key === "arrowleft") - Number(key === "arrowright"));
      pitch = clamp(pitch + 0.032 * (Number(key === "arrowup") - Number(key === "arrowdown")), -limit, limit);
    }
    commit();
    animate();
  }
  function release(key) {
    keys.delete(key);
    steps.find((b) => b.dataset.key === key)?.classList.remove("pressed");
  }
  modal.onkeydown = (e) => {
    const key = e.key.toLowerCase();
    if (e.metaKey || e.altKey || e.ctrlKey) return;
    if (key.startsWith("arrow") && e.target === slider) return;
    if (allowed.has(key)) {
      e.preventDefault();
      if (!e.repeat) press(key);
    } else if (e.key === " " && e.target === image && path) {
      e.preventDefault();
      if (!e.repeat) play.click();
    }
  };
  modal.onkeyup = (e) => release(e.key.toLowerCase());
  for (const b of steps) {
    b.onpointerdown = (e) => {
      if (e.button !== 0) return;
      b.setPointerCapture(e.pointerId);
      press(b.dataset.key);
    };
    b.onlostpointercapture = () => release(b.dataset.key);
    b.onclick = (e) => {
      if (e.detail === 0) {
        press(b.dataset.key);
        release(b.dataset.key);
      }
    };
  }
  play.onclick = () => {
    if (!path || !origin) return;
    if (playing) {
      toggle(false);
      return;
    }
    stop();
    if (free || station >= path.end) {
      const s = station >= path.end ? 0 : (path.project(...position(base))?.[0] ?? station);
      if (!moveTo(s)) return;
    }
    toggle(true);
  };
  slider.oninput = () => {
    stop();
    if (moveTo(slider.valueAsNumber)) commit();
  };
  image.onpointerdown = (e) => {
    if (!e.isPrimary || e.button !== 0 || !base) return;
    image.setPointerCapture(e.pointerId);
    down = { x: e.clientX, y: e.clientY, yaw, pitch, moved: false };
  };
  image.onpointermove = (e) => {
    if (!down || !e.isPrimary) return;
    const x = e.clientX - down.x,
      y = e.clientY - down.y;
    if (!down.moved && Math.hypot(x, y) < 3) return;
    down.moved = true;
    yaw = down.yaw + 2 * Math.atan((x * 0.9) / image.clientWidth);
    pitch = clamp(down.pitch + 2 * Math.atan((y * 0.7) / image.clientHeight), -limit, limit);
    commit();
  };
  image.onpointerup = (e) => {
    if (!down || !e.isPrimary) return;
    if (!down.moved && current) {
      stop();
      const box = image.getBoundingClientRect();
      u = clamp(Math.floor(((e.clientX - box.left) / box.width) * current.width), 0, current.width - 1);
      v = clamp(Math.floor(((e.clientY - box.top) / box.height) * current.height), 0, current.height - 1);
      place();
    }
    down = null;
  };
  image.onpointercancel = () => {
    down = null;
  };
  pick.onclick = () => {
    if (!current || pick.disabled) return;
    stop();
    modal.close();
    inspect(current, [u, v]);
  };
  function reset() {
    stop();
    station = pitch = yaw = 0;
    base = origin;
    free = false;
    if (origin) {
      u = Math.floor(current.width * 0.5);
      v = Math.floor(current.height * 0.67);
    }
    labelStation();
    commit();
  }
  $("walk-extra").hidden = world.renderer !== "projective";
  $("walk-extra").onclick = () => {
    const button = $("walk-extra");
    button.setAttribute("aria-pressed", String(button.getAttribute("aria-pressed") !== "true"));
    commit();
  };
  $("walk-reset").onclick = reset;
  $("walk-close").onclick = () => modal.close();
  $("walk-in").disabled = false;
  $("walk-in").onclick = async () => {
    const mine = ++opening;
    modal.showModal();
    show("正在生成起点视角…");
    if (arrival == null) reset();
    if (!loaded) {
      try {
        path = RW.referencePath(await json(url("/api/road/route", world)));
        loaded = true;
      } catch {
        path = null;
      }
    }
    if (mine !== opening || !modal.open) return;
    if (path) {
      slider.min = Math.ceil(path.start * 100) / 100;
      slider.max = Math.floor(path.end * 100) / 100;
      labelStation();
      $("walk-route").hidden = false;
    }
    if (arrival != null) reset();
  };
  modal.onclose = () => {
    if (modal.open) return;
    arrival = null;
    ++opening;
    stop();
    request = null;
    clearTimeout(timer);
    timer = 0;
    origin = base = current = null;
    photo.hidden = cue.hidden = mini.hidden = pick.disabled = true;
    delete image.dataset.sha256;
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && modal.open) stop();
  });
  addEventListener("blur", () => {
    if (modal.open) stop();
  });
  addEventListener("pagehide", () => {
    if (modal.open) modal.close();
  });
  if (RW.params.get("inspect") === "walk") $("walk-in").click();
};
