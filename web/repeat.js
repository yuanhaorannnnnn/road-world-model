// Import reports locally. Only validated scalar experiment inputs are sent
// to the selected simulator, never the file or its saved poses.
async function readTrial(file) {
  // HTML is an opaque container. Never run a script or create a document
  // from an imported report, even when a digest matches its own index.
  if (/\.(html|zip)$/i.test(file.name)) {
    if (file.size > 132 * 1024 ** 2) throw new Error("离线报告过大。");
    if (!crypto.subtle) throw new Error("当前环境无法校验文件，请使用本机回环地址。");
    let raw,
      hash = null;
    if (/\.html$/i.test(file.name)) {
      const text = await file.text();
      const prefix = '<script id="evidence" type="application/octet-stream" data-sha256="';
      const start = text.indexOf(prefix);
      const data = start + prefix.length;
      const end = text.indexOf("</script>", data);
      hash = text.slice(data, data + 64);
      if (start < 0 || end <= data + 66 || text.slice(data + 64, data + 66) !== '">' || !/^[a-f0-9]{64}$/.test(hash))
        throw new Error("未找到 Roadworld 导出的内嵌记录。");
      raw = decodeRecord(text.slice(data + 66, end));
    } else raw = new Uint8Array(await file.arrayBuffer());
    if (RW.openPolicy && storedEntries(raw).has("policy.json")) return (await RW.openPolicy(raw, hash)).report;
    return (await openRecord(raw, hash)).report;
  }
  if (file.size > 16000000) throw new Error("报告超过 16 MB。");
  try {
    return JSON.parse(await file.text());
  } catch {
    throw new Error("无法读取报告，请选择完整的实验 JSON、离线 HTML 或其中的 ZIP。");
  }
}
RW.readComparison = async function (file, worlds) {
  const report = await readTrial(file);
  if (report?.schema === "roadworld.controller-check.v1" && RW.selectProbe) return RW.selectProbe(report, worlds);
  const scan = report?.kind === "scan";
  if (
    report?.schema !== "roadworld.comparison.v1" ||
    !["local", "scan"].includes(report.kind) ||
    report.gap_basis !== (report.inputs?.path === "route" ? "route_centers" : "projected_centers")
  )
    throw new Error("这里只复跑偏移切入和观测报告。车道配准实验需用原始 esmini 输入复核。");
  const world = worlds.find((w) => w.id === report.world && w.version === report.version && w.available);
  if (!world) throw new Error("当前库中没有匹配报告版本的可用世界。");
  if (
    (report.name != null && typeof report.name !== "string") ||
    !report.inputs ||
    Array.isArray(report.inputs) ||
    (!scan &&
      !Object.entries(report.inputs).every(([key, value]) =>
        key === "path" ? value === "route" : Number.isFinite(value),
      )) ||
    !Object.keys(RW.caseNames(report.kind)).every(
      (k) =>
        Array.isArray(report.runs?.[k]?.frames) &&
        report.runs[k].frames.length > 0 &&
        /^[0-9a-f]{64}$/.test(report.runs[k].trajectory_sha256),
    )
  )
    throw new Error("报告缺少输入、物理轨迹或 SHA-256。");
  return { report, world };
};

// Exact comparison of JSON values, independent of property order.
function equalRecord(a, b) {
  if (a === b) return true;
  if (!a || !b || typeof a !== "object" || typeof b !== "object" || Array.isArray(a) !== Array.isArray(b)) return false;
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every((k) => Object.hasOwn(b, k) && equalRecord(a[k], b[k]));
}

RW.repeat = async function (report, world) {
  if (report.world !== world.id || report.version !== world.version || !["local", "scan"].includes(report.kind))
    throw new Error("报告与世界不匹配。");
  const scan = report.kind === "scan";
  const pair = scan
    ? await RW.json(RW.url("/api/experiments/scan", world), {})
    : await RW.json(RW.url("/api/comparisons", world), { name: report.name || "旁车切入", maneuver: report.inputs });
  if (pair.world !== world.id || pair.version !== world.version || pair.kind !== report.kind || !pair.id)
    throw new Error("复跑版本不匹配。");
  const equal = equalRecord;
  const checks = {};
  for (const k of Object.keys(RW.caseNames(report.kind))) {
    const a = report.runs[k],
      b = pair.runs[k];
    const diff = b.frames.findIndex((f, i) => !equal(a.frames[i], f));
    checks[k] = {
      poses: a.trajectory_sha256 === b.trajectory_sha256,
      samples: diff < 0 && a.frames.length === b.frames.length,
      first_difference_s: diff >= 0 ? b.frames[diff].t : null,
      feedback: !scan || (equal(a.observations, b.observations) && equal(a.commands, b.commands)),
      events: equal(a.events, b.events),
      minimum: a.min_gap === b.min_gap && a.termination === b.termination,
    };
  }
  const setup = [
    "inputs",
    "simulator",
    "control_step_s",
    "physics_step_s",
    "dt",
    "actuator_delay_s",
    "policy",
    "matched_prefix_samples",
    "actor_half_extents",
    "gap_basis",
    "scenario",
  ].every((k) => equal(report[k], pair[k]));
  const evidence = !scan || equal(report.evidence, pair.evidence);
  const match =
    setup &&
    evidence &&
    Object.values(checks).every((c) => c.poses && c.samples && c.events && c.minimum && c.feedback);
  return { id: pair.id, kind: report.kind, setup, match, checks, evidence };
};

RW.describeRepeat = function (host, summary, world) {
  const { text, url } = RW;
  host.replaceChildren(text("h3", summary.match ? "两组复跑结果一致" : "复跑发现差异"));
  const list = text("dl", "");
  const row = (label, value) => list.append(text("dt", label), text("dd", value));
  row("运行条件", summary.setup ? "一致" : "有差异");
  if (summary.kind === "scan") row("干预证据", summary.evidence ? "一致" : "有差异");
  for (const [key, caption] of Object.entries(RW.caseNames(summary.kind))) {
    const c = summary.checks[key];
    const changes = [
      !c.poses && "位姿摘要",
      !c.samples && "物理样本",
      !c.events && "事件",
      !c.minimum && "最小纵距或结束状态",
      !c.feedback && "观测或指令",
    ].filter(Boolean);
    const msg = changes.length
      ? changes.join("、") +
        "不同" +
        (c.first_difference_s != null ? "，首个不同样本 " + c.first_difference_s.toFixed(2) + " s" : "")
      : "位姿、样本与事件一致";
    row(caption, msg);
  }
  const link = text("a", "打开复跑结果", "btn primary");
  link.href = url("/replay.html", world, { run: summary.id, view: "world" });
  host.append(list, text("p", "只核对相同版本下的实验输出。该检查不判断标注、渲染保真度或实车表现。"), link);
};
