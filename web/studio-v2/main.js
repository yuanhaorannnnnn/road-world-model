/* Roadworld Studio v2 — Teenage Engineering Unified Shell Controller */
import { listModels, listScenarios, loadStatus, loadWorlds, probeA1Capabilities } from "./api.js";
import { createEvaluateView } from "./views-evaluate.js";
import { createStudioView } from "./views-studio.js";
import { createSynthesizeView } from "./views-synthesize.js";
import { createWorldsView } from "./views-worlds.js";

const VALID_WORKSPACES = ["worlds", "studio", "evaluate", "synthesize"];

const state = {
  workspace: "worlds",
  catalog: null,
  worlds: [],
  currentWorldId: null,
  status: null,
  a1Caps: { modelHub: false, synthesizeJobs: false, models: [] },
  savedScenarios: [],
  scenarioCache: new Map(),
  sharedVariation: null,
  pendingRecording: null,
};

let toastTimer = null;

function toast(msg) {
  const el = document.getElementById("app-toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
}

function currentWorld() {
  return state.worlds.find((w) => w.id === state.currentWorldId) || state.worlds[0] || null;
}

function openModal(title, url) {
  const backdrop = document.getElementById("app-modal");
  const heading = document.getElementById("modal-title");
  const body = document.getElementById("modal-body");
  if (!backdrop || !heading || !body) return;
  heading.textContent = title || "INSPECTOR";
  body.innerHTML = `<iframe class="te-iframe" src="${url}" title="${title || "INSPECTOR"}"></iframe>`;
  backdrop.classList.add("open");
}

function closeModal() {
  const backdrop = document.getElementById("app-modal");
  const body = document.getElementById("modal-body");
  if (backdrop) backdrop.classList.remove("open");
  if (body) body.innerHTML = "";
}

async function refreshModels() {
  try {
    const m = await listModels();
    state.a1Caps = {
      ...state.a1Caps,
      modelHub: true,
      models: Array.isArray(m?.models) ? m.models : [],
    };
  } catch {
    // keep previous state
  }
  views[state.workspace]?.render();
  return state.a1Caps.models || [];
}

async function refreshScenarios() {
  try {
    const res = await listScenarios();
    state.savedScenarios = Array.isArray(res?.scenarios) ? res.scenarios : [];
  } catch {
    // keep previous state
  }
  views[state.workspace]?.render();
  return state.savedScenarios;
}

const ctx = {
  state,
  currentWorld,
  selectWorld,
  navigate,
  openModal,
  closeModal,
  refreshModels,
  refreshScenarios,
  toast,
};

const views = {
  worlds: createWorldsView(ctx),
  studio: createStudioView(ctx),
  evaluate: createEvaluateView(ctx),
  synthesize: createSynthesizeView(ctx),
};

function renderTopbar() {
  const sel = document.getElementById("top-world-select");
  if (sel) {
    const activeRoot = currentWorld()?.visual_parent || currentWorld()?.id;
    sel.innerHTML = state.worlds
      .filter((w) => !w.visual_parent)
      .map((w) => `<option value="${w.id}" ${w.id === activeRoot ? "selected" : ""}>${w.title}</option>`)
      .join("");
  }

  document.querySelectorAll(".te-tab").forEach((btn) => {
    const active = btn.dataset.ws === state.workspace;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });

  document.querySelectorAll(".workspace-view").forEach((v) => {
    v.classList.toggle("active", v.id === `view-${state.workspace}`);
  });

  const dot = document.getElementById("top-status-dot");
  const txt = document.getElementById("top-status-text");
  const gpuPill = document.getElementById("top-gpu-pill");
  const st = state.status;

  if (dot && txt) {
    if (!state.catalog) {
      dot.className = "te-led idle";
      txt.textContent = "CONNECTING";
    } else if (st?.error) {
      dot.className = "te-led err";
      txt.textContent = "DEGRADED";
    } else {
      dot.className = "te-led";
      txt.textContent = "ONLINE";
    }
  }
  if (gpuPill) {
    const gpu = st?.camera?.gpu || currentWorld()?.camera_device || st?.camera?.backend || "GPU READY";
    gpuPill.textContent = String(gpu).toUpperCase();
  }
}

async function refreshStatus() {
  const w = currentWorld();
  if (!w) return;
  try {
    state.status = await loadStatus(w);
  } catch {
    state.status = null;
  }
  renderTopbar();
}

function selectWorld(id) {
  if (!id || !state.worlds.some((w) => w.id === id)) return;
  if (state.workspace === "studio" && state.currentWorldId !== id) {
    views.studio.destroySession?.();
  }
  state.currentWorldId = id;
  localStorage.setItem("roadworld.v2.world", id);
  renderTopbar();
  views[state.workspace]?.render();
  refreshStatus();
}

function navigate(ws, sub) {
  if (ws === "studio" && sub === "explore") {
    ws = "worlds";
    sub = "explore";
  }
  if (!VALID_WORKSPACES.includes(ws)) ws = "worlds";
  if (state.workspace === "studio" && ws !== "studio") {
    views.studio.destroySession?.();
  }
  state.workspace = ws;
  const hash = sub ? `#${ws}/${sub}` : `#${ws}`;
  if (location.hash !== hash) history.replaceState(null, "", hash);
  renderTopbar();
  if (ws === "worlds") views.worlds.setExploring?.(sub === "explore");
  else if (ws === "studio" && sub) views.studio.setMode(sub);
  else if (ws === "evaluate" && sub) views.evaluate.setTab(sub);
  else views[ws]?.render();
}

function parseHash() {
  const raw = location.hash.replace(/^#/, "");
  const [ws, sub] = raw.split("/");
  return { ws: VALID_WORKSPACES.includes(ws) ? ws : "worlds", sub };
}

async function boot() {
  document.querySelectorAll(".te-tab").forEach((btn) => {
    btn.addEventListener("click", () => navigate(btn.dataset.ws));
  });
  const sel = document.getElementById("top-world-select");
  if (sel) sel.addEventListener("change", () => selectWorld(sel.value));
  const closeBtn = document.getElementById("modal-close");
  if (closeBtn) closeBtn.addEventListener("click", closeModal);
  const backdrop = document.getElementById("app-modal");
  if (backdrop) {
    backdrop.addEventListener("click", (ev) => {
      if (ev.target === backdrop) closeModal();
    });
  }
  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") closeModal();
  });
  window.addEventListener("hashchange", () => {
    const { ws, sub } = parseHash();
    navigate(ws, sub);
  });

  try {
    const catalog = await loadWorlds();
    state.catalog = catalog;
    state.worlds = catalog.worlds || [];
    state.a1Caps = await probeA1Capabilities();
    try {
      const scRes = await listScenarios();
      state.savedScenarios = Array.isArray(scRes?.scenarios) ? scRes.scenarios : [];
    } catch {
      state.savedScenarios = [];
    }
    const saved = localStorage.getItem("roadworld.v2.world");
    const initial =
      state.worlds.find((w) => w.id === saved && w.available) ||
      state.worlds.find((w) => w.district && w.available) ||
      state.worlds.find((w) => w.available) ||
      state.worlds[0];
    state.currentWorldId = initial?.id || null;
  } catch (e) {
    toast(`无法连接本地服务：${e.message}`);
  }

  const { ws, sub } = parseHash();
  navigate(ws, sub);
  refreshStatus();
}

boot();
