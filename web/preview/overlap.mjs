// Side-effect free so the same projection is used for a picked A pixel
// and for a full, independently checked forward and reverse worker pass.
const SCHEMA = "roadworld.view-overlap.v1";
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = ([a, b, c], [d, e, f]) => [b * f - c * e, c * d - a * f, a * e - b * d];
const transpose = (m) => m[0].map((_, i) => m.map((row) => row[i]));
const mul = (a, b) => a.map((row) => transpose(b).map((col) => dot(row, col)));
function inverse(m) {
  const [a, b, c] = m;
  const cofactors = [cross(b, c), cross(c, a), cross(a, b)];
  const d = dot(a, cofactors[0]);
  if (!Number.isFinite(d) || Math.abs(d) < 1e-10) throw new Error("机位标定不可逆。");
  return transpose(cofactors.map((row) => row.map((v) => v / d)));
}
function camera(info, offset = 0) {
  if (info.K[2][0] !== 0 || info.K[2][1] !== 0 || info.K[2][2] !== 1) throw new Error("需要光轴深度和针孔相机内参。");
  const axes = info.world_from_camera.slice(0, 3);
  return { rotation: axes.map((row) => row.slice(0, 3)), origin: axes.map((row) => row[3] - offset * row[0]) };
}
const rounded = (x) => Math.floor(x * 1e8 + 0.5) / 1e8;

export function projector(source, target, sourceLeft = 0, targetLeft = 0) {
  const src = camera(source, sourceLeft),
    dst = camera(target, targetLeft);
  const toPixel = mul(target.K, inverse(dst.rotation));
  const [u, v, z] = mul(mul(toPixel, src.rotation), inverse(source.K));
  const diff = src.origin.map((x, i) => x - dst.origin[i]);
  const [du, dv, dz] = toPixel.map((row) => dot(row, diff));
  const { width: w, height: h } = target;
  return (i, depth, out = {}) => {
    const x = (i % source.width) + 0.5,
      y = Math.floor(i / source.width) + 0.5;
    const d = (out.z = (z[0] * x + z[1] * y + z[2]) * depth + dz);
    if (!(d > 0)) return -2;
    const a = Math.floor(rounded(((u[0] * x + u[1] * y + u[2]) * depth + du) / d));
    const b = Math.floor(rounded(((v[0] * x + v[1] * y + v[2]) * depth + dv) / d));
    return a < 0 || a >= w || b < 0 || b >= h ? -1 : b * w + a;
  };
}

export function pointCheck(source, target, sourceIndex, displace = false) {
  const p = projector(source.info, target.info, 0, Number(displace));
  const detail = {};
  const t = p(sourceIndex, source.depth[sourceIndex], detail);
  if (t < 0) return { reason: t === -2 ? "位于 B 镜头后方" : "超出 B 的画面" };
  const pixel = [t % target.info.width, Math.floor(t / target.info.width)];
  const z = target.depth[t];
  if (!Number.isFinite(z)) return { reason: "B 像素没有深度", pixel };
  return { pixel, z, prediction: detail.z, difference: rounded(detail.z - z) };
}

function collect() {
  return { n: 0, positive: 0, negative: 0, sum: 0, absolute: 0, rgb: 0 };
}
function add(stats, dz, rgb) {
  stats.n++;
  stats.positive += Number(dz > 0);
  stats.negative += Number(dz < 0);
  stats.sum += dz;
  stats.absolute += Math.abs(dz);
  stats.rgb += rgb;
}
function result(stats, arr) {
  if (!stats.n) return null;
  const n = stats.n;
  const sorted = arr.subarray(0, n).sort();
  return {
    median_abs_m: sorted[Math.ceil(0.5 * n) - 1],
    p95_abs_m: sorted[Math.ceil(0.95 * n) - 1],
    mean_abs_m: stats.absolute / n,
    signed_mean_m: stats.sum / n,
    positive: stats.positive,
    negative: stats.negative,
    rgb_mae: stats.rgb / (3 * n),
  };
}
function colour(a, b, i, j) {
  const x = 4 * i,
    y = 4 * j;
  return Math.abs(a[x] - b[y]) + Math.abs(a[x + 1] - b[y + 1]) + Math.abs(a[x + 2] - b[y + 2]);
}
function collectDirection(source, target, forward) {
  const n = source.depth.length;
  const hits = new Uint8Array(n);
  const output = { source_finite: 0, shared: 0 };
  const errors = [new Float64Array(n), new Float64Array(n)];
  for (let i = 0; i < n; i++) if (Number.isFinite(source.depth[i])) output.source_finite++;
  // First collect actual supports. The shifted projection uses the exact
  // same JPEG and depth, never a second render of the displaced camera.
  const columns = ["reported", "displaced"];
  const fns = columns.map((_, k) => projector(source.info, target.info, forward ? 0 : k, forward ? k : 0));
  for (const [k, name] of columns.entries()) {
    const p = fns[k],
      value = { z: 0 };
    const counts = (output[name] = { behind: 0, outside: 0, missing: 0, paired: 0 });
    for (let i = 0; i < n; i++) {
      const m = source.depth[i];
      if (!Number.isFinite(m)) continue;
      const j = p(i, m, value);
      if (j === -2) counts.behind++;
      else if (j === -1) counts.outside++;
      else if (!Number.isFinite(target.depth[j])) counts.missing++;
      else {
        hits[i] |= 1 << k;
        counts.paired++;
        errors[k][i] = rounded(value.z - target.depth[j]);
      }
    }
  }
  for (const h of hits) if (h === 3) output.shared++;
  const scratch = new Float64Array(output.source_finite);
  const probes = [];
  const colors = [];
  for (const [k, name] of columns.entries()) {
    const p = fns[k],
      value = { z: 0 },
      full = collect(),
      common = collect();
    const shades = forward ? new Float32Array(n).fill(2) : null;
    for (let i = 0; i < n; i++)
      if (hits[i] & (1 << k)) {
        const error = errors[k][i];
        const diff = colour(source.rgba, target.rgba, i, p(i, source.depth[i], value));
        scratch[full.n] = Math.abs(error);
        add(full, error, diff);
        if (hits[i] === 3) {
          add(common, error, diff);
          if (shades) shades[i] = Math.sign(error) * Math.min(1, Math.sqrt(Math.abs(error)));
        }
      }
    output[name].all_paired = result(full, scratch);
    let write = 0;
    for (let i = 0; i < n; i++) if (hits[i] === 3) scratch[write++] = Math.abs(errors[k][i]);
    const metrics = (output[name].common = result(common, scratch));
    if (forward) {
      colors.push(shades);
      const marker = metrics ? errors[k].findIndex((v, i) => hits[i] === 3 && Math.abs(v) === metrics.p95_abs_m) : -1;
      probes.push(marker);
    }
  }
  return { output, hits, colors, probes };
}
async function direction(a, b, forward) {
  const { output, hits, colors, probes } = collectDirection(a, b, forward);
  const digest = await crypto.subtle.digest("SHA-256", hits);
  output.support_sha256 = Array.from(new Uint8Array(digest), (n) => n.toString(16).padStart(2, "0")).join("");
  return { output, colors, probes };
}

export async function compareViews(a, b) {
  for (const f of [a, b]) {
    const n = f.info.width * f.info.height;
    if (f.depth.length !== n || f.rgba.length !== 4 * n || !f.manifestDigest) throw new Error("取景数据不完整。");
  }
  if (
    ["world", "version", "sample_time_s"].some((k) => a.info[k] !== b.info[k]) ||
    a.info.reprojection?.additional_policy !== b.info.reprojection?.additional_policy ||
    JSON.stringify(a.info.renderer) !== JSON.stringify(b.info.renderer)
  )
    throw new Error("两次取景的世界、相机资产、颜色选项或采样时刻不同。");
  const ab = await direction(a, b, true);
  const ba = await direction(b, a, false);
  const delta = camera(a.info).origin.map((v, i) => v - b.info.world_from_camera[i][3]);
  const report = {
    schema: SCHEMA,
    world: a.info.world,
    version: a.info.version,
    a_sha256: a.manifestDigest,
    b_sha256: b.manifestDigest,
    separation_m: Math.hypot(...delta),
    change: "translate_only_camera_b_by_minus_one_local_x_metre",
    ab: ab.output,
    ba: ba.output,
  };
  return { report, colors: ab.colors, probes: ab.probes };
}
