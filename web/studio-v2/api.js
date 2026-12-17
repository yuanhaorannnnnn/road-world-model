/* Roadworld Studio v2 — Unified Backend API Client
 * Connects directly to existing /api/* endpoints and gracefully detects
 * upcoming Task A1 endpoints (/api/models, /api/synthesize/jobs).
 */

export function worldQuery(world, extra = {}) {
  const q = new URLSearchParams();
  if (world?.id) q.set("world", world.id);
  if (world?.version) q.set("version", world.version);
  for (const [k, v] of Object.entries(extra)) {
    if (v !== undefined && v !== null && v !== "") q.set(k, String(v));
  }
  const s = q.toString();
  return s ? `?${s}` : "";
}

export async function apiJson(path, options = {}) {
  const init = {
    method: options.method || "GET",
    headers: { Accept: "application/json", ...(options.headers || {}) },
  };
  if (options.body !== undefined) {
    init.body = typeof options.body === "string" ? options.body : JSON.stringify(options.body);
    init.headers["Content-Type"] = "application/json";
  }
  const res = await fetch(path, init);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { raw: text };
  }
  if (!res.ok) {
    const msg = data?.error || data?.detail || `HTTP ${res.status}`;
    const err = new Error(msg);
    err.status = res.status;
    err.payload = data;
    throw err;
  }
  return data;
}

export async function loadWorlds() {
  return apiJson("/api/worlds");
}

export async function loadStatus(world) {
  return apiJson(`/api/status${worldQuery(world)}`);
}

export async function setLidarMode(world, mode, sessionId = null) {
  const extra = sessionId ? { session_id: sessionId } : {};
  return apiJson(`/api/lidar/mode${worldQuery(world, extra)}`, {
    method: "POST",
    body: { mode },
  });
}

export async function loadRoadProfile(world, pathMode = "route", offsetM = 3.5) {
  return apiJson(`/api/road/profile${worldQuery(world, { path: pathMode, offset_m: offsetM })}`);
}

export async function renderRoadView(world, body) {
  return apiJson(`/api/road/view${worldQuery(world)}`, { method: "POST", body });
}

export async function listComparisons() {
  return apiJson("/api/comparisons");
}

export async function runScanExperiment(world) {
  return apiJson(`/api/experiments/scan${worldQuery(world)}`, { method: "POST", body: {} });
}

export async function runInputProbeExperiment(world, probe = "image") {
  return apiJson(`/api/experiments/inputs${worldQuery(world)}`, {
    method: "POST",
    body: { probe },
  });
}

export async function runTransferSweep(worldIds, params) {
  return apiJson("/api/experiments/transfer", {
    method: "POST",
    body: { worlds: worldIds, params },
  });
}

export async function createDriveSession(world, opts = {}) {
  const body = {
    scenario: opts.scenario || "straight",
    view: opts.camera || "cockpit",
    synchronous_mode: true,
  };
  if (opts.model_id && opts.model_sha256) {
    body.model_id = opts.model_id;
    body.model_sha256 = opts.model_sha256;
  }
  return apiJson(`/api/sessions${worldQuery(world)}`, {
    method: "POST",
    body,
  });
}

export async function advanceDriveSession(sessionId, payload) {
  return apiJson(`/api/sessions/${encodeURIComponent(sessionId)}/advance`, {
    method: "POST",
    body: payload,
  });
}

export async function deleteDriveSession(sessionId) {
  try {
    await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
  } catch {
    // best effort cleanup
  }
}

/* Task A1 Model Hub & Synthesize Queue APIs */
export async function listModels() {
  return apiJson("/api/models");
}

export async function probeModel(payload) {
  return apiJson("/api/models/probe", { method: "POST", body: payload });
}

export async function listSynthesizeJobs() {
  return apiJson("/api/synthesize/jobs");
}

export async function submitSynthesizeJob(recipe) {
  return apiJson("/api/synthesize/jobs", { method: "POST", body: recipe });
}

export async function getSynthesizeJob(jobId) {
  return apiJson(`/api/synthesize/jobs/${encodeURIComponent(jobId)}`);
}

export async function cancelSynthesizeJob(jobId) {
  return apiJson(`/api/synthesize/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST", body: {} });
}

/* Task A2 Evaluation Matrix & Causal Forensics APIs */
export async function listEvaluateJobs() {
  return apiJson("/api/evaluate/jobs");
}

export async function submitEvaluateJob(spec) {
  return apiJson("/api/evaluate/jobs", { method: "POST", body: spec });
}

export async function getEvaluateJob(jobId) {
  return apiJson(`/api/evaluate/jobs/${encodeURIComponent(jobId)}`);
}

export async function cancelEvaluateJob(jobId) {
  return apiJson(`/api/evaluate/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST", body: {} });
}

/* Persistent Authored Scenario Library APIs */
export async function listScenarios(world = null) {
  const qs = world ? worldQuery(world) : "";
  return apiJson(`/api/scenarios${qs}`);
}

export async function getScenario(id) {
  return apiJson(`/api/scenarios/${encodeURIComponent(id)}`);
}

export async function saveScenario(payload) {
  return apiJson("/api/scenarios", { method: "POST", body: payload });
}

export async function deleteScenario(id) {
  return apiJson(`/api/scenarios/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export async function probeA1Capabilities() {
  const caps = {
    modelHub: false,
    synthesizeJobs: false,
    evalMatrix: false,
    models: [],
    jobs: [],
    evalJobs: [],
  };
  try {
    const m = await listModels();
    caps.modelHub = true;
    caps.models = Array.isArray(m?.models) ? m.models : [];
  } catch {
    caps.modelHub = false;
  }
  try {
    const j = await listSynthesizeJobs();
    caps.synthesizeJobs = true;
    caps.jobs = Array.isArray(j?.jobs) ? j.jobs : [];
  } catch {
    caps.synthesizeJobs = false;
  }
  try {
    const ej = await listEvaluateJobs();
    caps.evalMatrix = true;
    caps.evalJobs = Array.isArray(ej?.jobs) ? ej.jobs : [];
  } catch {
    caps.evalMatrix = false;
  }
  return caps;
}
