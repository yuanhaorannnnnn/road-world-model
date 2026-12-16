// Send IDs, versions and numeric digests only. No client-supplied code,
// geometry, paths or previous summaries are rendered into the new report.
RW.studyExport = function (source) {
  const { byId: $, save, url } = RW;
  const dialog = $("study-options"),
    preview = $("study-preview"),
    progress = $("study-progress");
  const choice = dialog.querySelector("fieldset");
  let plan, active, previewUrl;
  function message(value, warning = false) {
    progress.textContent = value;
    progress.classList.toggle("problem", warning);
  }
  function describe() {
    const n = plan.worlds.length;
    const k = $("study-four").checked ? 4 : 1;
    message(n + " 个世界 × " + k + " 组条件 · 运行 " + 2 * n * k + " 次");
  }
  function busy(value) {
    choice.disabled = value;
    $("study-amount").hidden = !value;
    $("study-run").hidden = value;
    $("study-abort").hidden = !value;
    if (value) $("study-abort").focus();
  }
  function abort() {
    if (!active) return;
    active.abort();
    message("已停止请求。正在计算的单次试验结束后释放资源。");
  }
  function show(blob, matched) {
    const frame = document.createElement("iframe");
    frame.title = "可离线查看的三维复盘";
    frame.setAttribute("sandbox", "allow-scripts allow-downloads");
    previewUrl = URL.createObjectURL(blob);
    frame.src = previewUrl;
    const note = $("study-repeat");
    note.classList.toggle("problem", !matched);
    const pinned = plan.worlds.filter((w) => w.saved_report_sha256).length;
    note.textContent = matched
      ? "两次记录一致" + (pinned ? " · 已核对 " + pinned + " 份原摘要" : "")
      : "记录有差异，请查看带红点的条件。";
    $("study-host").replaceChildren(frame);
    $("study-save").onclick = () => save(blob, "roadworld-study.html");
    dialog.close();
    preview.showModal();
  }
  // A native dialog queues "close" after returning focus. Drop the WebGL
  // document first, so a quick second export never overlaps the last one.
  function closePreview() {
    $("study-host").replaceChildren();
    $("study-save").onclick = null;
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    preview.close();
  }
  preview.oncancel = (event) => {
    event.preventDefault();
    closePreview();
  };
  $("study-back").onclick = closePreview;
  $("study-close").onclick = () => {
    abort();
    dialog.close();
  };
  dialog.oncancel = abort;
  $("study-abort").onclick = abort;
  choice.onchange = describe;

  // Show only server-reported completions during this specific POST.
  // A status request can fail without discarding an otherwise usable response.
  function watch(endpoint, headers, total, request) {
    const amount = $("study-amount");
    amount.max = total;
    amount.value = 0;
    message("准备 " + total + " 次试验…");
    let timer,
      stopped = false;
    async function check() {
      try {
        const response = await fetch(endpoint, { headers, signal: request.signal });
        if (!response.ok) return;
        const state = await response.json();
        if (stopped || request.signal.aborted || state.total !== total) return;
        amount.value = state.completed;
        const name =
          state.stage === "trial" ? names.get(state.world) : state.stage === "geometry" ? "整理模型" : "写入离线页面";
        message("已完成 " + state.completed + " / " + total + " · " + name);
      } catch {
        // The export's own response carries any error.
      } finally {
        if (!stopped && !request.signal.aborted) timer = setTimeout(check, 750);
      }
    }
    timer = setTimeout(check, 500);
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }
  let names;
  $("study-run").onclick = async () => {
    if (active || !dialog.open) return;
    const request = new AbortController();
    active = request;
    busy(true);
    const variants = choice.querySelector(":checked").value;
    const count = plan.worlds.length * (variants === "current" ? 2 : 8);
    const endpoint = url("/api/experiments/study", source);
    const token = Array.from(crypto.getRandomValues(new Uint8Array(16)), (v) => v.toString(16).padStart(2, "0")).join(
      "",
    );
    const headers = { "X-Roadworld-Progress": token };
    const stop = watch(endpoint, headers, count, request);
    try {
      const response = await fetch(endpoint, {
        method: "POST",
        signal: request.signal,
        headers: { "Content-Type": "application/json", ...headers },
        body: JSON.stringify({ ...plan, variants }),
      });
      if (!response.ok) throw new Error((await response.json()).error || "生成失败，请检查世界版本。");
      if (!response.headers.get("Content-Type")?.startsWith("text/html")) throw new Error("本地服务未返回复盘页面。");
      stop();
      message("正在读取三维记录…");
      const blob = await response.blob();
      if (!request.signal.aborted && dialog.open) show(blob, response.headers.get("X-Roadworld-Consistent") === "yes");
    } catch (error) {
      if (!request.signal.aborted) message(error.message, true);
    } finally {
      stop();
      active = null;
      busy(false);
    }
  };
  return (spec, entries) => {
    if (active || !entries.length) return;
    names = new Map(entries.map((e) => [e.id, e.title]));
    plan = {
      name: spec.name,
      maneuver: spec.maneuver,
      worlds: entries.map((e) => ({
        id: e.id,
        version: e.version,
        saved_report_sha256: e.result?.report_sha256,
      })),
    };
    const p = spec.maneuver;
    $("study-description").textContent =
      plan.name + " · " + p.duration_s + " s。生成后可逐格切换世界、锁定时刻，或下载单个 HTML 离线查看。";
    $("study-current").textContent =
      (p.path === "route" ? "沿参考轨迹" : "沿起点航向") +
      "，旁车在" +
      (p.offset_m > 0 ? "左" : "右") +
      "侧 " +
      Math.abs(p.offset_m) +
      " m。";
    $("study-one").checked = true;
    describe();
    dialog.showModal();
  };
};
