// Survey curves can overlap or reverse. Never concatenate distances,
// infer a height from another layer or count a bridge as a wheel contact.
const cols = "s x y ground fringe structures aerial contact".split(" ");
const schema = "roadworld.axis-sections.v1";
const finite = Number.isFinite;
const fail = () => {
  throw Error("轴线样本与本地几何记录不一致。");
};

export function axisSections(proof, bytes) {
  const { axis_sections: h, branches } = proof;
  if (
    h.schema !== schema ||
    h.encoding !== "float64-le" ||
    h.step_m !== 0.5 ||
    h.columns?.join(".") !== cols.join(".") ||
    h.rows * 64 !== bytes.byteLength ||
    !Array.isArray(branches) ||
    !branches.length
  )
    fail();
  const v = new DataView(bytes);
  let begin = 0;
  const result = branches.map((r) => {
    if (
      r.begin !== begin ||
      !finite(r.length) ||
      !(r.length > 0) ||
      r.count !== Math.ceil(r.length * 2) + 1 ||
      begin + r.count > h.rows
    )
      fail();
    let a = 0,
      b = 0,
      c = 0,
      d = 0;
    const rows = [];
    for (let i = 0; i < r.count; i++) {
      const p = {};
      for (let k = 0; k < 8; k++) {
        const value = v.getFloat64(64 * (begin + i) + 8 * k, true);
        if (!finite(value) && (k < 3 || !Number.isNaN(value))) fail();
        p[cols[k]] = finite(value) ? value : null;
      }
      if (p.s !== (i === r.count - 1 ? r.length : i * 0.5)) fail();
      const prev = rows.at(-1);
      if (prev && Math.hypot(p.x - prev.x, p.y - prev.y) > p.s - prev.s + 1e-7) fail();
      if (p.ground !== null) a++;
      else if (p.fringe !== null || p.structures !== null) b++;
      if (p.aerial !== null) c++;
      if (p.contact !== null) d++;
      rows.push(p);
    }
    if (a !== r.mesh_hits || b !== r.supplement_hits || c !== r.photographic_hits || d !== r.support_hits) fail();
    begin += r.count;
    return { ...r, rows };
  });
  if (begin !== h.rows) fail();
  return result;
}

export function branchName(name) {
  return name.startsWith("main-axis-")
    ? name.slice(10) + " · 主轴"
    : name.replace(/-(\d+)$/, (_, index) => " · 曲线 " + (Number(index) + 1));
}

export function nearestSample(rows, p) {
  let best = Infinity,
    index = -1;
  for (let i = 0; i < rows.length; i++) {
    const q = rows[i],
      d = (q.x - p.x) ** 2 + (q.y - p.y) ** 2;
    if (d < best) {
      best = d;
      index = i;
    }
  }
  return { index, distance: Math.sqrt(best) };
}

export function nearestDrive(points, q) {
  let delta = Infinity,
    survey;
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1],
      b = points[i],
      x = b.x - a.x,
      y = b.y - a.y;
    if (!x && !y) continue;
    const f = Math.max(0, Math.min(1, ((q.x - a.x) * x + (q.y - a.y) * y) / (x * x + y * y)));
    const distance = Math.hypot(q.x - a.x - f * x, q.y - a.y - f * y);
    if (distance < delta) {
      delta = distance;
      survey = a.survey + f * (b.survey - a.survey);
    }
  }
  if (!finite(survey)) fail();
  return { distance: delta, survey };
}

// A contiguous gap has one entry per curve, even when it reaches an endpoint.
export function missingSpans(branches, field) {
  const spans = [];
  branches.forEach(({ rows }, branch) => {
    rows.forEach((p, i) => {
      if (p[field] != null) return;
      if (i === 0 || rows[i - 1][field] != null) spans.push({ branch, begin: i, end: i });
      else spans.at(-1).end = i;
    });
  });
  return spans;
}

export function exportAxis(world, doc, branch, p) {
  return {
    schema: "roadworld.axis-export.v1",
    world: world.id,
    version: world.version,
    sha256: doc.proof.axis_sections.sha256,
    reference: doc.reference,
    origin: doc.origin,
    layer: "Local heights above origin. Null means no sample. No inferred driving support.",
    name: branch.name,
    station_m: p.s,
    samples: branch.rows,
  };
}
