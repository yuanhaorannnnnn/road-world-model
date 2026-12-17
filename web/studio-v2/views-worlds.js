/* Workspace 1: Worlds — Unified Launcher Hub & In-Place 3D Explore */
import { worldQuery } from "./api.js";

function routeMeta(w) {
  if (w.district) return { code: "CITY", label: "城市三维精建", short: "城市" };
  if (w.synthetic) return { code: "LAB", label: "程序化试验场", short: "试验场" };
  return { code: "CAPTURE", label: "实采神经重建", short: "实采" };
}

function shortHash(v) {
  return v ? String(v).slice(0, 10) : "—";
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function createWorldsView(ctx) {
  const state = {
    filter: "all",
    search: "",
    exploring: false,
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

  function setExploring(flag) {
    state.exploring = Boolean(flag);
    render();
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

    if (state.exploring && w?.available) {
      const embedQs = worldQuery(w, { embed: 1 });
      const exploreUrl = w.district ? `/district.html${embedQs}` : `/preview/index.html${embedQs}`;
      el.innerHTML = `
        <div class="te-subbar">
          <div style="display:flex;align-items:center;gap:10px;min-width:0">
            <button class="te-btn te-btn-sm" data-action="exit-explore"><span>←</span><span>返回世界库</span></button>
            <strong style="font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${escapeHtml(w.title)}</strong>
            <span class="te-tag te-tag-dark">${meta.label}</span>
            ${looks.length > 1 ? `
              <select class="te-select" data-action="pick-look" aria-label="切换世界外观" style="width:auto;min-width:136px;height:29px;font-size:11.5px">
                ${looks.map((lk) => `<option value="${escapeHtml(lk.id)}" ${lk.id === w.id ? "selected" : ""}>外观：${escapeHtml(lk.title)}</option>`).join("")}
              </select>
            ` : ""}
          </div>
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
            <button class="te-btn te-btn-sm" data-nav="studio:compose"><span>场景编排</span><span class="mono">→</span></button>
            <button class="te-btn te-btn-sm" data-nav="studio:drive"><span>实时试驾</span><span class="mono">→</span></button>
            <button class="te-btn te-btn-sm" data-nav="evaluate:run"><span>闭环评测</span><span class="mono">03</span></button>
            <button class="te-btn te-btn-sm" data-nav="synthesize"><span>合成数据</span><span class="mono">04</span></button>
          </div>
        </div>
        <div class="te-studio-body">
          <iframe id="worlds-explore-frame" class="te-iframe" src="${exploreUrl}" title="三维空间漫游 · ${escapeHtml(w.title)}"></iframe>
        </div>
      `;
      const exFrame = el.querySelector("#worlds-explore-frame");
      exFrame?.addEventListener("load", () => { try { exFrame.contentWindow?.focus(); } catch { /* ignore */ } });
      el.querySelector("[data-action='exit-explore']")?.addEventListener("click", () => ctx.navigate("worlds"));
      const lookSel = el.querySelector("[data-action='pick-look']");
      if (lookSel) lookSel.addEventListener("change", () => ctx.selectWorld(lookSel.value));
      el.querySelectorAll("[data-nav]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const [ws, sub] = btn.dataset.nav.split(":");
          ctx.navigate(ws, sub);
        });
      });
      return;
    }

    const desc = w?.district
      ? "真实城市三维精建世界，含地形、建筑立面与道路标线。点封面直接进入 3D 漫游，或下方一键进入编排、评测与数据生成。"
      : w?.synthetic
        ? "程序化试验场，适合快速调试多车编排、模型闭环与合成数据配方。"
        : "实车采集神经重建道路世界（标定多视角 / 3DGS / 物理接触面），支持闭环评测与偏轨数据生成。";

    el.innerHTML = `
      <div class="te-split">
        <!-- LEFT WORLD SELECTOR -->
        <aside class="te-rail" aria-label="世界列表">
          <div class="te-sec" style="padding-bottom:12px">
            <div class="te-kicker">
              <span>WORLDS · 世界库</span>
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
            <input class="te-input" type="search" placeholder="搜索地图名称、ID…" value="${escapeHtml(state.search)}" data-action="search-world">
          </div>

          <div class="te-world-list" role="listbox" aria-label="世界列表（双击进入探索）">
            ${list.map((item, idx) => {
              const rb = routeMeta(item);
              const isSelected = w && (w.id === item.id || w.visual_parent === item.id);
              const num = String(idx + 1).padStart(2, "0");
              return `
                <button class="te-world-row ${isSelected ? "active" : ""}" data-select-world="${escapeHtml(item.id)}" role="option" aria-selected="${isSelected}" title="单击预览，双击进入 3D 探索">
                  <span class="te-row-idx mono">${num}</span>
                  <div style="min-width:0">
                    <div class="te-row-title">${escapeHtml(item.title)}</div>
                    <div class="te-row-sub mono">${escapeHtml(item.renderer || "—")} · ${shortHash(item.version)}</div>
                  </div>
                  <span class="te-tag ${isSelected ? "te-tag-orange" : ""}">${rb.short}</span>
                </button>
              `;
            }).join("")}
            ${!list.length ? `<div class="te-sec" style="color:var(--ink-2);font-size:12px">无匹配世界</div>` : ""}
          </div>

          <div class="te-rail-foot">
            <div class="te-kicker"><span>新增地图</span><span class="mono">IMPORT</span></div>
            <div class="te-btn-grid">
              ${ctx.state.catalog?.reconstruction
                ? `<button class="te-btn te-btn-sm" data-modal-title="实车采集重建" data-modal-url="/reconstruction.html"><span>实采重建</span><span class="mono">+</span></button>`
                : ""}
              <button class="te-btn te-btn-sm" data-modal-title="导入点云世界" data-modal-url="/create.html"><span>导入点云</span><span class="mono">+</span></button>
            </div>
          </div>
        </aside>

        <!-- RIGHT HUB STAGE: CLICKABLE COVER + UNIFIED LAUNCH DOCK -->
        <section class="te-aperture-col" aria-label="当前世界预览与直达入口">
          <div class="te-ruler-bar mono">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
              <span class="te-tag te-tag-dark">${meta.label}</span>
              <span>ID:${escapeHtml(w?.id || "—")}</span>
              <span>RENDERER:${escapeHtml(w?.renderer || "—")}</span>
              <span>SHA:${shortHash(w?.version)}</span>
            </div>
            <div style="display:flex;align-items:center;gap:8px">
              ${looks.length > 1 ? `
                <select class="te-select" data-action="pick-look" aria-label="切换世界外观" style="width:auto;min-width:140px;height:29px;font-size:11.5px">
                  ${looks.map((lk) => `<option value="${escapeHtml(lk.id)}" ${lk.id === w.id ? "selected" : ""}>外观：${escapeHtml(lk.title)}</option>`).join("")}
                </select>
              ` : ""}
            </div>
          </div>

          <div class="te-aperture ${w?.available ? "te-aperture-link" : ""}" ${w?.available ? 'data-action="enter-explore" role="button" tabindex="0" aria-label="点击进入 3D 漫游"' : ""}>
            ${coverSrc
              ? `<img src="${coverSrc}" alt="${escapeHtml(w?.title || "世界封面")}">`
              : `<span class="mono" style="color:#888">NO PREVIEW</span>`}
            <div class="te-aperture-badge mono">COVER · ${escapeHtml(w?.renderer || "GPU")}</div>
            ${w?.available ? `<div class="te-aperture-cta"><span>点击进入 3D 漫游</span><span class="mono">→</span></div>` : ""}
          </div>

          <div class="te-launch-dock" aria-label="直达工作区">
            <div class="te-launch-head">
              <div style="display:flex;flex-direction:column;gap:4px;min-width:0">
                <h1 class="te-h1">${w ? escapeHtml(w.title) : "正在读取世界库…"}</h1>
                <p class="te-desc">${desc}</p>
              </div>
            </div>
            <div class="te-launch-actions">
              <button class="te-btn te-btn-orange te-launch-btn" data-action="enter-explore" ${!w?.available ? "disabled" : ""}>
                <span class="te-launch-btn-text">
                  <span>3D 漫游</span>
                  <span class="te-launch-btn-sub">查看 / 回放 / 接管</span>
                </span>
                <span class="mono">→</span>
              </button>
              <button class="te-btn te-launch-btn" data-nav="studio:compose" ${!w?.available ? "disabled" : ""}>
                <span class="te-launch-btn-text">
                  <span>场景编排</span>
                  <span class="te-launch-btn-sub">摆车与事件编排</span>
                </span>
                <span class="mono">→</span>
              </button>
              <button class="te-btn te-launch-btn" data-nav="studio:drive" ${!w?.available ? "disabled" : ""}>
                <span class="te-launch-btn-text">
                  <span>实时试驾</span>
                  <span class="te-launch-btn-sub">10 Hz 回灌 / 挂模型</span>
                </span>
                <span class="mono">→</span>
              </button>
              <button class="te-btn te-launch-btn" data-nav="evaluate:run" ${!w?.available ? "disabled" : ""}>
                <span class="te-launch-btn-text">
                  <span>闭环评测</span>
                  <span class="te-launch-btn-sub">跑模型与复盘</span>
                </span>
                <span class="mono">03</span>
              </button>
              <button class="te-btn te-launch-btn" data-nav="synthesize" ${!w?.available ? "disabled" : ""}>
                <span class="te-launch-btn-text">
                  <span>合成数据</span>
                  <span class="te-launch-btn-sub">配置传感器与标注</span>
                </span>
                <span class="mono">04</span>
              </button>
            </div>
          </div>
        </section>
      </div>
    `;

    el.querySelectorAll("[data-select-world]").forEach((row) => {
      row.addEventListener("click", () => {
        ctx.selectWorld(row.dataset.selectWorld);
      });
      row.addEventListener("dblclick", () => {
        ctx.selectWorld(row.dataset.selectWorld);
        ctx.navigate("worlds", "explore");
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
    el.querySelectorAll("[data-action='enter-explore']").forEach((btn) => {
      const go = () => ctx.navigate("worlds", "explore");
      btn.addEventListener("click", go);
      if (btn.getAttribute("role") === "button") {
        btn.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            go();
          }
        });
      }
    });
    el.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [ws, sub] = btn.dataset.nav.split(":");
        ctx.navigate(ws, sub);
      });
    });
    el.querySelectorAll("[data-modal-url]").forEach((btn) => {
      btn.addEventListener("click", () => {
        ctx.openModal(btn.dataset.modalTitle, btn.dataset.modalUrl);
      });
    });
  }

  return { render, setExploring };
}
