// Preserve every aerial crossing. Neither the building nor the point cloud
// is allowed to influence which surface is displayed as the first return.
const columns = "s x y solid aerial return return_dx return_dy model".split(" ");
const fail = () => { throw Error("屋顶剖面与建筑记录不一致。"); };
const num = Number.isFinite;
const near = (a, b, eps = 1e-7) => num(a) && num(b) && Math.abs(a - b) <= eps;

export function roofIndex(header, buildings) {
  if (header?.schema !== "roadworld.roof-profiles.v1" || header.encoding !== "float64-le" ||
      header.columns?.join() !== columns.join() || header.size !== 512 ||
      header.crossings?.encoding !== "uint32-prefix-float64-le" ||
      !Array.isArray(header.lines) || !Array.isArray(header.plates)) fail();
  const groups = new Map(buildings.map(b => [b.id, { building: b, lines: [] }]));
  for (const a of header.plates) {
    const entry = groups.get(a.id);
    if (!entry || entry.plate || a.region?.length !== 3 || !a.region.every(num) || !(a.region[2] > 0)) fail();
    entry.plate = a;
  }
  let next = 0, highest = null, samples = 0, multiple = 0, observed = 0;
  for (const line of header.lines) {
    const entry = groups.get(line.id);
    if (!entry?.plate || line.start !== next || !Number.isInteger(line.count) || line.count < 2 ||
        line.hits?.length !== 6 || entry.lines.some(x => x.tag === line.tag)) fail();
    entry.lines.push(line);
    next += line.count;
    if (line.tag !== "span") continue;
    entry.primary = line;
    samples += line.count;
    multiple += line.multiple;
    observed += line.hits[1];
    if (num(line.peak[1]) && (!highest || Math.abs(line.peak[1]) > Math.abs(highest.peak[1]))) highest = line;
  }
  if (next !== header.rows || [...groups.values()].some(g => !g.primary)) fail();
  return { groups, highest, samples, multiple, observed };
}

export function decodeRoof(header, body, crossings) {
  const raw = new DataView(body), stack = new DataView(crossings);
  const skip = (header.rows + 1) * 4;
  if (body.byteLength !== header.rows * 72 || crossings.byteLength !== skip + header.crossings.entries * 8 ||
      stack.getUint32(0, true) !== 0 || stack.getUint32(skip - 4, true) !== header.crossings.entries) fail();
  return (line) => {
    const length = Math.hypot(line.b[0] - line.a[0], line.b[1] - line.a[1]);
    const hits = [0,0,0,0,0,0];
    let multiple = 0, peak = null, signed = null;
    const points = Array.from({ length: line.count }, (_, i) => {
      const row = line.start + i;
      const vals = columns.map((_, j) => raw.getFloat64(row * 72 + j * 8, true));
      if (vals.some(v => !num(v) && !Number.isNaN(v))) fail();
      const [s,x,y,solid,aerial,laser,dx,dy,model] = vals;
      const u = i / (line.count - 1);
      if (!near(s, u * length) || !near(x, (1 - u) * line.a[0] + u * line.b[0]) ||
          !near(y, (1 - u) * line.a[1] + u * line.b[1]) || num(laser) !== num(dx) ||
          num(laser) !== num(dy) || Math.hypot(dx, dy) > header.radius_m + 1e-8) fail();
      const lo = stack.getUint32(4 * row, true), hi = stack.getUint32(4 * row + 4, true);
      if (hi < lo || hi > header.crossings.entries || num(aerial) !== (hi > lo)) fail();
      const layers = [];
      for (let k = lo; k < hi; k++) {
        const z = stack.getFloat64(skip + 8 * k, true);
        if (!num(z) || (k === lo && z !== aerial) ||
            (k > lo && layers[layers.length-1] - z <= header.crossings.merge_m)) fail();
        layers.push(z);
      }
      if (layers.length > 1) multiple++;
      const ok = [solid, aerial, laser, model].map(num);
      const pair = ok[1] && ok[3];
      [...ok,pair,ok.every(Boolean)].forEach((v,j)=>{ if(v) hits[j]++; });
      const difference = pair ? model - aerial : null;
      if (pair && (peak === null || Math.abs(difference) > Math.abs(signed))) {
        peak = i; signed = difference;
      }
      return { s, x, y, model, solid, aerial, laser, dx, dy, layers, difference };
    });
    if (multiple !== line.multiple || hits.some((v, k) => line.hits[k] !== v) || line.peak[0] !== peak ||
        (peak === null ? line.peak[1] !== null : !near(line.peak[1],signed,5.1e-7))) fail();
    return { points, peak, length, line };
  };
}

export function pickOnTransect(line, x, y) {
  const dx = line.b[0] - line.a[0], dy = line.b[1] - line.a[1];
  const along = ((x-line.a[0]) * dx + (y-line.a[1]) * dy) / (dx*dx+dy*dy);
  return Math.round(Math.max(0, Math.min(1, along)) * (line.count - 1));
}

export function nextGroup(points, at, predicate) {
  // Jump to the start of the next run, not another sample in the same gap.
  for(let k=1;k<=points.length;k++){
    const i = (at+k)%points.length;
    if (predicate(points[i]) && (!i || !predicate(points[i-1]))) return i;
  }
  return at;
}

export function exportProfile(world, doc, entry, profile, selected, view) {
  const h = doc.structures.profiles;
  const { line, points } = profile;
  const finite = v=> num(v) ? v : null;
  return {
    schema:"roadworld.roof-review.v1", world:world.id, version:world.version, reference:doc.reference,
    origin_m:doc.origin, building:entry.building, plate:entry.plate, line, selected, view,
    inputs:{table_sha256:h.sha256, crossings_sha256:h.crossings.sha256,
      sources:h.sources, mesh_level:h.mesh_level, class:h.classification,
      max_return_offset_m:h.radius_m, merge_m:h.crossings.merge_m},
    scope:"Local XYZ in metres. The surface visible from above may be a tree or a crane. These data are not independent of reconstruction.",
    points:points.map(p=>({
      s_m:p.s, xy_m:[p.x,p.y], municipal_roof_m:finite(p.solid), aerial_layers_m:p.layers,
      return_2024_m:num(p.laser)?[p.x+p.dx,p.y+p.dy,p.laser]:null, street_model_m:finite(p.model),
      model_minus_first_m:p.difference,
    })),
  };
}
