/* Workspace 1: Worlds — Swiss Hardware Index, Jet-Black Optical Aperture & Live Profile Oscilloscope */
import { loadRoadProfile, worldQuery } from "./api.js";

function routeMeta(w) {
  if (w.district) return { code: "PATH A", label: "路线 A · 城市三维精建", short: "CITY" };
  if (w.synthetic) return { code: "LAB", label: "程序化试验场", short: "SYNTH" };
  return { code: "PATH B", label: "路线 B · 实采神经重建", short: "CAPTURE" };
}

function shortHash(v) {
  return v ? String(v).slice(0, 10) : "—";
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function defaultPathMode(w) {
  if (!w) return "route";
  if (w.district || w.synthetic || w.scenery?.follow_route) return "route";
  if (w.route === false || /002/.test(String(w.id || ""))) return "heading";
  return "route";
}

export function createWorldsView(ctx) {
  const state = {
    filter: "all",
    search: "",
    profilePath: "route",
    profileOffset: 3.5,
    profileData: null,
    profileError: null,
    profileWorldKey: null,
    lastWorldId: null,
  };

  function primaryWorlds() {
    const rank = (w) => (w.district ? 0 : !w.synthetic ? 1 : 2);
    return (ctx.state.worlds || [])
      .filter((w) => !w.visual_parent)
      .slice()
      .sort((a, b) => rank(a) - rank(b));
  }

  function looksFor(world) {
    if (!world) return [];
    const rootId = world.visual_parent || world.id;
    return (ctx.state.worlds || []).filter((w) => w.id === rootId || w.visual_parent === rootId);
  }

  function filteredWorlds() {
    const q = state.search.trim().toLowerCase();
    return primaryWorlds().filter((w) => {
      if (state.filter === "city" && !w.district) return false;
      if (state.filter === "capture" && (w.synthetic || w.district)) return false;
      if (state.filter === "synthetic" && !w.synthetic) return false;
      if (q && !(`${w.title} ${w.id} ${w.source || ""} ${w.renderer || ""}`).toLowerCase().includes(q)) return false;
      return true;
    });
  }

  function updateProfileDeck() {
    const el = document.getElementById("view-worlds");
    if (!el) return;
    const prof = state.profileData;
    const routeLenM = prof?.samples?.length ? prof.samples[prof.samples.length - 1][0] : null;
    const routeLenLabel = routeLenM != null ? (routeLenM >= 1000 ? `${(routeLenM / 1000).toFixed(2)} km` : `${routeLenM.toFixed(0)} m`) : "—";
    const gapsSummary = state.profileError
      ? "UNAVAILABLE"
      : prof?.first_missing
        ? Object.entries(prof.first_missing).every(([, v]) => v === null)
          ? "0 GAPS · CLEAN"
          : Object.entries(prof.first_missing).map(([k, v]) => `${k}:${v === null ? "OK" : "#" + v}`).join(" ")
        : "SAMPLING…";

    const modeEl = el.querySelector("#worlds-profile-mode");
    const lenEl = el.querySelector("#worlds-profile-len");
    const gapsEl = el.querySelector("#worlds-profile-gaps");
    const toggleBtn = el.querySelector("[data-action='toggle-profile-path']");
    if (modeEl) modeEl.textContent = state.profilePath.toUpperCase();
    if (lenEl) lenEl.textContent = routeLenLabel;
    if (gapsEl) gapsEl.textContent = gapsSummary;
    if (toggleBtn) toggleBtn.textContent = state.profilePath === "route" ? "切航向" : "切参考线";
    if (state.profileData) {
      drawProfileCanvas(el.querySelector("#worlds-profile-canvas"), state.profileData);
    }
  }

  async function ensureProfile(world, forceMode = null) {
    if (!world || !world.available) return;
    if (forceMode) {
      state.profilePath = forceMode;
    } else if (state.lastWorldId !== world.id) {
      state.lastWorldId = world.id;
      state.profilePath = defaultPathMode(world);
    }
    const key = `${world.id}:${world.version}:${state.profilePath}:${state.profileOffset}`;
    if (state.profileWorldKey === key) return;
    state.profileWorldKey = key;
    state.profileData = null;
    state.profileError = null;
    try {
      state.profileData = await loadRoadProfile(world, state.profilePath, state.profileOffset);
    } catch (e) {
      if (state.profilePath === "route" && e.status === 422) {
        state.profilePath = "heading";
        state.profileWorldKey = `${world.id}:${world.version}:heading:${state.profileOffset}`;
        try {
          state.profileData = await loadRoadProfile(world, "heading", state.profileOffset);
        } catch (e2) {
          state.profileError = e2.message;
        }
      } else {
        state.profileError = e.message;
      }
    }
    if (ctx.state.workspace === "worlds") updateProfileDeck();
  }

  function drawProfileCanvas(canvas, profile) {
    if (!canvas || !profile?.samples?.length) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(260, Math.round((rect.width || 420) * dpr));
    const h = Math.max(68, Math.round((rect.height || 76) * dpr));
    canvas.width = w;
    canvas.height = h;
    const g = canvas.getContext("2d");
    g.clearRect(0, 0, w, h);

    const rows = profile.samples;
    const sMax = Math.max(1, rows[rows.length - 1][0] || 1);
    const zs = [];
    for (const r of rows) {
      for (const idx of [3, 6, 9]) {
        if (typeof r[idx] === "number" && Number.isFinite(r[idx])) zs.push(r[idx]);
      }
    }
    const zMin = zs.length ? Math.min(...zs) : -1;
    const zMax = zs.length ? Math.max(...zs) : 1;
    const zSpan = Math.max(0.4, zMax - zMin);

    const pad = { l: 34 * dpr, r: 10 * dpr, t: 10 * dpr, b: 14 * dpr };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    // Precision technical hairline grid
    g.strokeStyle = "#dcdfe3";
    g.lineWidth = dpr;
    for (let i = 0; i <= 2; i++) {
      const y = Math.round(pad.t + (ph * i) / 2) + 0.5;
      g.beginPath();
      g.moveTo(pad.l, y);
      g.lineTo(w - pad.r, y);
      g.stroke();
    }

    const series = [
      { idx: 3, color: "#7e838c", width: 1.1 },
      { idx: 9, color: "#0e0f11", width: 1.1 },
      { idx: 6, color: "#ff4800", width: 2.0 },
    ];
    for (const ser of series) {
      g.strokeStyle = ser.color;
      g.lineWidth = ser.width * dpr;
      g.beginPath();
      let pen = false;
      for (const r of rows) {
        const z = r[ser.idx];
        if (typeof z !== "number" || !Number.isFinite(z)) {
          pen = false;
          continue;
        }
        const x = pad.l + (r[0] / sMax) * pw;
        const y = pad.t + (1 - (z - zMin) / zSpan) * ph;
        if (!pen) {
          g.moveTo(x, y);
          pen = true;
        } else {
          g.lineTo(x, y);
        }
      }
      g.stroke();
    }

    g.fillStyle = "#555961";
    g.font = `${9 * dpr}px "DejaVu Sans Mono", monospace`;
    g.fillText(`${zMax.toFixed(1)}m`, 3 * dpr, pad.t + 6 * dpr);
    g.fillText(`${zMin.toFixed(1)}m`, 3 * dpr, h - pad.b + 1 * dpr);
    g.fillText(`0m`, pad.l, h - 3 * dpr);
    g.fillText(`${sMax.toFixed(0)}m`, w - pad.r - 30 * dpr, h - 3 * dpr);
  }

  function render() {
    const el = document.getElementById("view-worlds");
    if (!el) return;
    const w = ctx.currentWorld();
    const list = filteredWorlds();
    const allCount = primaryWorlds().length;
    const meta = w ? routeMeta(w) : { code: "INIT", label: "加载中", short: "—" };
    const looks = looksFor(w);
    const qs = worldQuery(w);
    const coverSrc = w?.available ? `/api/road/cover.jpg${qs}` : "";

    if (w?.available) ensureProfile(w);

    const prof = state.profileData;
    const routeLenM = prof?.samples?.length ? prof.samples[prof.samples.length - 1][0] : null;
    const routeLenLabel = routeLenM != null ? (routeLenM >= 1000 ? `${(routeLenM / 1000).toFixed(2)} km` : `${routeLenM.toFixed(0)} m`) : "—";
    const gapsSummary = state.profileError
      ? "UNAVAILABLE"
      : prof?.first_missing
        ? Object.entries(prof.first_missing).every(([, v]) => v === null)
          ? "0 GAPS · CLEAN"
          : Object.entries(prof.first_missing).map(([k, v]) => `${k}:${v === null ? "OK" : "#" + v}`).join(" ")
        : "SAMPLING…";

    el.innerHTML = `
      <div class="te-split">
        <!-- LEFT INSTRUMENT RAIL -->
        <aside class="te-rail" aria-label="世界目录与操作台">
          <div class="te-sec">
            <div class="te-kicker">
              <span>${meta.label}</span>
              <span class="mono">SHA ${shortHash(w?.version)}</span>
            </div>
            <h1 class="te-h1">${w ? escapeHtml(w.title) : "正在读取世界库…"}</h1>
            <p class="te-desc">
              ${w?.district
                ? "大尺度真实城市三维精建世界，含航测地形、建筑立面与道路标线，直通 Studio、闭环评测与合成数据工厂。"
                : w?.synthetic
                  ? "程序化高保真试验场，适合快速验证多车编排、反作弊探针、跨世界迁移与合成配方。"
                  : "实车采集神经重建道路世界（标定多视角 / 3DGS / 分离物理接触面），支持闭环驾驶与偏轨合成批产。"}
            </p>
            ${looks.length > 1 ? `
              <select class="te-select" data-action="pick-look" aria-label="切换世界外观">
                ${looks.map((lk) => `<option value="${escapeHtml(lk.id)}" ${lk.id === w.id ? "selected" : ""}>外观 · ${escapeHtml(lk.title)}</option>`).join("")}
              </select>
            ` : ""}
            <button class="te-btn te-btn-orange" data-nav="studio:explore" ${!w?.available ? "disabled" : ""}>
              <span>启动空间舞台 · STUDIO</span><span class="mono">→</span>
            </button>
            <div class="te-btn-grid">
              <button class="te-btn te-btn-sm" data-nav="evaluate" ${!w?.available ? "disabled" : ""}>
                <span>闭环评测</span><span class="mono">03</span>
              </button>
              <button class="te-btn te-btn-sm" data-nav="synthesize" ${!w?.available ? "disabled" : ""}>
                <span>合成工厂</span><span class="mono">04</span>
              </button>
            </div>
          </div>

          <div class="te-sec" style="padding-bottom:12px">
            <div class="te-kicker">
              <span>WORLD INDEX · 世界资产</span>
              <span class="mono">${list.length} / ${allCount}</span>
            </div>
            <div class="te-seg" role="tablist" aria-label="按来源筛选">
              ${[
                ["all", "全部"],
                ["city", "城市"],
                ["capture", "实采"],
                ["synthetic", "试验场"],
              ].map(([k, lbl]) => `<button class="te-seg-btn ${state.filter === k ? "active" : ""}" data-filter="${k}">${lbl}</button>`).join("")}
            </div>
            <input class="te-input" type="search" placeholder="筛选名称、ID 或渲染器…" value="${escapeHtml(state.search)}" data-action="search-world">
          </div>

          <div class="te-world-list" role="listbox" aria-label="世界列表">
            ${list.map((item, idx) => {
              const rb = routeMeta(item);
              const isSelected = w && (w.id === item.id || w.visual_parent === item.id);
              const num = String(idx + 1).padStart(2, "0");
              return `
                <button class="te-world-row ${isSelected ? "active" : ""}" data-select-world="${escapeHtml(item.id)}" role="option" aria-selected="${isSelected}">
                  <span class="te-row-idx mono">${num}</span>
                  <div style="min-width:0">
                    <div class="te-row-title">${escapeHtml(item.title)}</div>
                    <div class="te-row-sub mono">${escapeHtml(item.renderer || "—")} · ${shortHash(item.version)}</div>
                  </div>
                  <span class="te-tag ${isSelected ? "te-tag-orange" : ""}">${rb.short}</span>
                </button>
              `;
            }).join("")}
            ${!list.length ? `<div class="te-sec" style="color:var(--ink-2);font-size:12px">无匹配世界资产</div>` : ""}
          </div>

          <div class="te-sec" style="margin-top:auto;border-top:1px solid var(--line);border-bottom:0">
            <div class="te-kicker"><span>BUILD & INGEST · 构建入口</span></div>
            <div class="te-btn-grid">
              ${ctx.state.catalog?.reconstruction
                ? `<button class="te-btn te-btn-sm" data-modal-title="路线 B · 实车采集重建" data-modal-url="/reconstruction.html"><span>实采重建</span><span class="mono">+</span></button>`
                : `<button class="te-btn te-btn-sm" data-modal-title="修复复核" data-modal-url="/repair.html"><span>修复复核</span><span class="mono">↗</span></button>`}
              <button class="te-btn te-btn-sm" data-modal-title="新建 / 导入道路世界" data-modal-url="/create.html"><span>导入点云</span><span class="mono">+</span></button>
            </div>
          </div>
        </aside>

        <!-- RIGHT OPTICAL APERTURE + PROFILE DECK -->
        <section class="te-aperture-col" aria-label="光学取景窗与几何剖面">
          <div class="te-ruler-bar mono">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
              <span class="te-tag te-tag-dark">${meta.code}</span>
              <span>ID:${escapeHtml(w?.id || "—")}</span>
              <span>RENDERER:${escapeHtml(w?.renderer || "—")}</span>
              ${w?.registered ? `<span class="te-tag">REGISTERED</span>` : ""}
              ${w?.checked_views ? `<span class="te-tag">VIEWS:${w.checked_views}</span>` : ""}
            </div>
            <div style="display:flex;align-items:center;gap:6px">
              <button class="te-btn te-btn-sm" data-modal-title="原图标线校核 · ${escapeHtml(w?.title || "")}" data-modal-url="/marks.html${qs}">标线</button>
              <button class="te-btn te-btn-sm" data-modal-title="静态/车体修复复核 · ${escapeHtml(w?.title || "")}" data-modal-url="/repair.html">修复</button>
              ${w?.checked_views ? `<button class="te-btn te-btn-sm" data-modal-title="留出视角对照 · ${escapeHtml(w?.title || "")}" data-modal-url="/quality.html${qs}">留出</button>` : ""}
              <button class="te-btn te-btn-sm" data-modal-title="偏轨退化扫描 · ${escapeHtml(w?.title || "")}" data-modal-url="/sweep.html${qs}">偏轨</button>
            </div>
          </div>

          <div class="te-aperture">
            ${coverSrc
              ? `<img src="${coverSrc}" alt="${escapeHtml(w?.title || "道路世界光学帧")}">`
              : `<span class="mono" style="color:#888">NO SIGNAL</span>`}
            <div class="te-aperture-badge mono">OPTICAL APERTURE · ${escapeHtml(w?.renderer || "GPU")} · ${escapeHtml(w?.depth_checked ? "DEPTH VERIFIED" : "CONTACT MESH")}</div>
            <div class="te-aperture-rec mono">GPU LIVE · 4K KERNEL</div>
          </div>

          <div class="te-deck">
            <div class="te-deck-cell">
              <div class="te-kicker"><span>CONTACT PROFILE</span><span id="worlds-profile-mode" class="mono">${state.profilePath.toUpperCase()}</span></div>
              <div id="worlds-profile-len" class="te-deck-big mono">${routeLenLabel}</div>
              <div id="worlds-profile-gaps" class="mono" style="font-size:11px;color:var(--ink-2)">${escapeHtml(gapsSummary)}</div>
            </div>

            <div class="te-deck-cell" style="padding:10px 14px">
              <div class="te-kicker" style="margin-bottom:4px">
                <span>沿程高程剖面 · <span style="color:var(--orange)">━ 中心</span> / ━ ±${state.profileOffset}m</span>
                <div style="display:flex;gap:6px">
                  <button class="te-btn te-btn-sm" style="height:22px;padding:0 7px;font-size:10.5px" data-action="toggle-profile-path">${state.profilePath === "route" ? "切航向" : "切参考线"}</button>
                </div>
              </div>
              ${state.profileError
                ? `<div class="mono" style="font-size:11px;color:#c81e1e;padding:18px 0">${escapeHtml(state.profileError)}</div>`
                : `<canvas id="worlds-profile-canvas" class="te-profile-canvas"></canvas>`}
            </div>

            <div class="te-deck-cell">
              <div class="te-kicker"><span>DIRECT LAUNCH</span><span class="mono">STAGE</span></div>
              <div style="display:flex;flex-direction:column;gap:6px">
                <button class="te-btn te-btn-sm te-btn-dark" data-nav="studio:compose" ${!w?.available ? "disabled" : ""}>
                  <span>场景编排 · COMPOSE</span><span class="mono">→</span>
                </button>
                <button class="te-btn te-btn-sm" data-nav="studio:drive" ${!w?.available ? "disabled" : ""}>
                  <span>闭环驾驶 · DRIVE 10HZ</span><span class="mono">→</span>
                </button>
              </div>
            </div>
          </div>
        </section>
      </div>
    `;

    el.querySelectorAll("[data-select-world]").forEach((row) => {
      row.addEventListener("click", () => {
        ctx.selectWorld(row.dataset.selectWorld);
      });
    });
    el.querySelectorAll("[data-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.filter = btn.dataset.filter;
        render();
      });
    });
    const searchInput = el.querySelector("[data-action='search-world']");
    if (searchInput) {
      searchInput.addEventListener("input", (ev) => {
        state.search = ev.target.value;
        render();
        const next = el.querySelector("[data-action='search-world']");
        if (next) {
          next.focus();
          next.setSelectionRange(state.search.length, state.search.length);
        }
      });
    }
    const lookSel = el.querySelector("[data-action='pick-look']");
    if (lookSel) lookSel.addEventListener("change", () => ctx.selectWorld(lookSel.value));
    const togglePath = el.querySelector("[data-action='toggle-profile-path']");
    if (togglePath) {
      togglePath.addEventListener("click", () => {
        const nextMode = state.profilePath === "route" ? "heading" : "route";
        ensureProfile(ctx.currentWorld(), nextMode);
      });
    }
    el.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [ws, sub] = btn.dataset.nav.split(":");
        ctx.navigate(ws, sub);
      });
    });
    el.querySelectorAll("[data-modal-url]").forEach((btn) => {
      btn.addEventListener("click", () => ctx.openModal(btn.dataset.modalTitle, btn.dataset.modalUrl));
    });

    if (state.profileData) {
      drawProfileCanvas(el.querySelector("#worlds-profile-canvas"), state.profileData);
    }
  }

  return { render };
}
