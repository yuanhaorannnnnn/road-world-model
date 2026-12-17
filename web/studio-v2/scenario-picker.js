/* Shared Reusable Scenario Picker Modal (built to scale to 100+ scenarios per map).
 * Used by both 03 Evaluate (multi-select) and 04 Synthesize (single-select).
 */

export const SCENARIO_CATALOG = [
  {
    id: "straight",
    label: "直行跟驰",
    desc: "前车匀速直行，测试跟车距离与车道保持",
    source: "builtin",
    sourceLabel: "平台内置",
    tags: ["跟驰"],
    durationS: 30,
    npcs: 1,
    evalSupported: true,
    synthSupported: true,
  },
  {
    id: "cutin",
    label: "旁车切入",
    desc: "邻道车辆切入本道，测试制动响应与避让博弈",
    source: "builtin",
    sourceLabel: "平台内置",
    tags: ["切入", "博弈"],
    durationS: 14,
    npcs: 1,
    evalSupported: true,
    synthSupported: true,
  },
  {
    id: "collision",
    label: "静止障碍",
    desc: "前方静止目标占道，测试紧急刹停能力",
    source: "builtin",
    sourceLabel: "平台内置",
    tags: ["避障", "安全"],
    durationS: 30,
    npcs: 1,
    evalSupported: true,
    synthSupported: true,
  },
  {
    id: "solo",
    label: "单车自由",
    desc: "无 NPC 干扰的空路采集与基础巡航验证",
    source: "builtin",
    sourceLabel: "平台内置",
    tags: ["自由"],
    durationS: 30,
    npcs: 0,
    evalSupported: false,
    synthSupported: true,
  },
];

export const SCENARIO_SUITES = [
  { id: "smoke", label: "快速冒烟", ids: ["straight", "cutin"] },
  { id: "all-builtin", label: "全部内置", ids: ["straight", "cutin", "collision"] },
];

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function buildScenarioItems(saved = [], { forEval = false, forSynth = false, worlds = [] } = {}) {
  const worldNames = new Map((worlds || []).map((w) => [w.id, w.title]));
  const authored = (saved || []).map((s) => ({
    id: s.id,
    label: s.name || s.id,
    desc: s.desc || `自编多车场景（${worldNames.get(s.world_id) || s.world_id}）`,
    source: "authored",
    sourceLabel: "我编排的",
    tags: Array.isArray(s.tags) ? s.tags : [],
    durationS: Number(s.duration_s) || 10,
    npcs: Number(s.npcs) || 0,
    worldId: s.world_id,
    worldVersion: s.world_version,
    worldTitle: worldNames.get(s.world_id) || s.world_id,
    evalSupported: true,
    synthSupported: true,
  }));
  const all = [...authored, ...SCENARIO_CATALOG];
  return all.filter((s) => (!forEval || s.evalSupported) && (!forSynth || s.synthSupported));
}

export function scenarioById(id, items = SCENARIO_CATALOG) {
  return (items || SCENARIO_CATALOG).find((s) => s.id === id)
    || SCENARIO_CATALOG.find((s) => s.id === id)
    || { id, label: id, desc: "", tags: [], sourceLabel: "自定义" };
}

export function renderScenarioSummary({ selectedIds, multiple = true, maxChips = 6, actionPrefix = "sc", items = SCENARIO_CATALOG }) {
  const list = Array.from(selectedIds || []);
  const shown = list.slice(0, maxChips);
  const extra = Math.max(0, list.length - shown.length);
  return `
    <div class="te-sc-box">
      <div class="te-sc-chips">
        ${shown.length
          ? shown.map((id) => {
              const sc = scenarioById(id, items);
              return `
                <span class="te-sc-chip">
                  <span>${escapeHtml(sc.label)}</span>
                  ${multiple ? `<button type="button" data-${actionPrefix}-remove="${escapeHtml(id)}" aria-label="移除 ${escapeHtml(sc.label)}">×</button>` : ""}
                </span>
              `;
            }).join("")
          : `<span style="font-size:11.5px;color:var(--ink-2)">尚未选择场景</span>`}
        ${extra ? `<span class="te-tag mono">+${extra}</span>` : ""}
      </div>
      <button type="button" class="te-btn te-btn-sm" data-${actionPrefix}-open>
        <span>${multiple ? "选择场景（支持多选 / 搜索）" : "更换场景（支持搜索）"}</span>
        <span class="mono">…</span>
      </button>
    </div>
  `;
}

export function openScenarioPicker({
  title = "选择测试场景",
  multiple = true,
  selectedIds = [],
  items = SCENARIO_CATALOG,
  suites = SCENARIO_SUITES,
  onConfirm,
  onDelete,
}) {
  const backdrop = document.getElementById("app-modal");
  const heading = document.getElementById("modal-title");
  const body = document.getElementById("modal-body");
  if (!backdrop || !heading || !body) return;

  const state = {
    query: "",
    source: "all", // all | builtin | authored | openx
    tag: "all",
    draft: new Set(selectedIds),
  };

  const allTags = Array.from(new Set(items.flatMap((s) => s.tags || [])));

  function filtered() {
    const q = state.query.trim().toLowerCase();
    return items.filter((s) => {
      if (state.source !== "all" && s.source !== state.source) return false;
      if (state.tag !== "all" && !(s.tags || []).includes(state.tag)) return false;
      if (q && !(`${s.label} ${s.id} ${s.desc} ${(s.tags || []).join(" ")}`).toLowerCase().includes(q)) return false;
      return true;
    });
  }

  function close() {
    backdrop.classList.remove("open");
    body.innerHTML = "";
  }

  function render() {
    const rows = filtered();
    const validIds = new Set(items.map((x) => x.id));
    heading.textContent = `${title} · 共 ${items.length} 个`;
    body.innerHTML = `
      <div class="te-picker">
        <div class="te-picker-bar">
          <input class="te-input" type="search" id="sc-picker-search" placeholder="搜索场景名称、描述、标签或 ID…" value="${escapeHtml(state.query)}">
          <div class="te-seg" role="tablist" aria-label="按来源筛选" style="flex:none;width:auto">
            ${[
              ["all", "全部"],
              ["builtin", "平台内置"],
              ["authored", "我编排的"],
              ["openx", "OpenX"],
            ].map(([k, lbl]) => `<button type="button" class="te-seg-btn ${state.source === k ? "active" : ""}" data-p-src="${k}">${lbl}</button>`).join("")}
          </div>
        </div>

        <div class="te-picker-tags">
          <div class="te-chip-grid">
            <button type="button" class="te-chip ${state.tag === "all" ? "active" : ""}" data-p-tag="all">全部标签</button>
            ${allTags.map((t) => `<button type="button" class="te-chip ${state.tag === t ? "active" : ""}" data-p-tag="${escapeHtml(t)}">${escapeHtml(t)}</button>`).join("")}
          </div>
          ${multiple ? `
            <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
              ${suites.map((su) => {
                const count = su.ids.filter((id) => validIds.has(id)).length;
                return count ? `<button type="button" class="te-btn te-btn-sm" data-p-suite="${escapeHtml(su.id)}">套件：${escapeHtml(su.label)} (${count})</button>` : "";
              }).join("")}
              <button type="button" class="te-btn te-btn-sm" data-p-all>全选当前 (${rows.length})</button>
              <button type="button" class="te-btn te-btn-sm" data-p-clear>清空</button>
            </div>
          ` : ""}
        </div>

        <div class="te-picker-list" role="listbox" aria-multiselectable="${multiple}">
          ${rows.length ? rows.map((s) => {
            const checked = state.draft.has(s.id);
            return `
              <label class="te-picker-row ${checked ? "active" : ""}">
                <input type="${multiple ? "checkbox" : "radio"}" name="sc-picker-item" data-p-pick="${escapeHtml(s.id)}" ${checked ? "checked" : ""}>
                <div style="min-width:0;flex:1">
                  <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
                    <strong style="font-size:13px">${escapeHtml(s.label)}</strong>
                    <span class="mono" style="font-size:10.5px;color:var(--ink-2)">${escapeHtml(s.id)}</span>
                    ${(s.tags || []).map((t) => `<span class="te-tag">${escapeHtml(t)}</span>`).join("")}
                  </div>
                  <div style="font-size:12px;color:var(--ink-2);margin-top:2px">${escapeHtml(s.desc)}</div>
                </div>
                <div class="mono" style="font-size:11px;color:var(--ink-2);text-align:right;white-space:nowrap;display:flex;align-items:center;gap:10px">
                  <div>
                    <div>${escapeHtml(s.sourceLabel)}${s.worldTitle ? ` · ${escapeHtml(s.worldTitle)}` : ""}</div>
                    <div>≤ ${s.durationS}s · ${s.npcs} NPC</div>
                  </div>
                  ${s.source === "authored" && onDelete ? `<button type="button" class="te-btn te-btn-sm" style="height:24px;padding:0 7px;font-size:10.5px" data-p-del="${escapeHtml(s.id)}">删除</button>` : ""}
                </div>
              </label>
            `;
          }).join("") : `
            <div style="padding:36px 20px;text-align:center;color:var(--ink-2);font-size:12.5px">
              ${state.source === "authored" || state.source === "openx"
                ? "当前来源暂无已入库场景。后续在「Studio · 场景编排」保存或导入 OpenX 场景后会自动出现在这里。"
                : "没有匹配的场景，请调整搜索词或标签。"}
            </div>
          `}
        </div>

        <div class="te-picker-foot">
          <span class="mono" style="font-size:12px">已选 <strong>${state.draft.size}</strong> 个场景（当前筛选显示 ${rows.length} / ${items.length}）</span>
          <div style="display:flex;gap:8px">
            <button type="button" class="te-btn te-btn-sm" data-p-cancel>取消</button>
            <button type="button" class="te-btn te-btn-sm te-btn-orange" data-p-ok ${state.draft.size === 0 ? "disabled" : ""}>确认选择</button>
          </div>
        </div>
      </div>
    `;

    const search = body.querySelector("#sc-picker-search");
    if (search) {
      search.addEventListener("input", () => {
        state.query = search.value;
        const pos = search.selectionStart;
        render();
        const next = body.querySelector("#sc-picker-search");
        if (next) {
          next.focus();
          if (pos != null) next.setSelectionRange(pos, pos);
        }
      });
    }
    body.querySelectorAll("[data-p-src]").forEach((b) => b.addEventListener("click", () => { state.source = b.dataset.pSrc; render(); }));
    body.querySelectorAll("[data-p-tag]").forEach((b) => b.addEventListener("click", () => { state.tag = b.dataset.pTag; render(); }));
    body.querySelectorAll("[data-p-suite]").forEach((b) => {
      b.addEventListener("click", () => {
        const su = suites.find((x) => x.id === b.dataset.pSuite);
        if (!su) return;
        state.draft = new Set(su.ids.filter((id) => validIds.has(id)));
        render();
      });
    });
    body.querySelector("[data-p-all]")?.addEventListener("click", () => {
      for (const r of filtered()) state.draft.add(r.id);
      render();
    });
    body.querySelector("[data-p-clear]")?.addEventListener("click", () => {
      state.draft.clear();
      render();
    });
    body.querySelectorAll("[data-p-pick]").forEach((inp) => {
      inp.addEventListener("change", () => {
        const id = inp.dataset.pPick;
        if (multiple) {
          if (inp.checked) state.draft.add(id);
          else state.draft.delete(id);
        } else {
          state.draft = new Set([id]);
        }
        render();
      });
    });
    body.querySelectorAll("[data-p-del]").forEach((btn) => {
      btn.addEventListener("click", async (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        const id = btn.dataset.pDel;
        try {
          await onDelete?.(id);
          items = items.filter((x) => x.id !== id);
          state.draft.delete(id);
          render();
        } catch {
          // caller toasts error
        }
      });
    });
    body.querySelector("[data-p-cancel]")?.addEventListener("click", close);
    body.querySelector("[data-p-ok]")?.addEventListener("click", () => {
      const result = Array.from(state.draft);
      close();
      onConfirm?.(result);
    });
  }

  backdrop.classList.add("open");
  render();
  setTimeout(() => body.querySelector("#sc-picker-search")?.focus(), 0);
}
