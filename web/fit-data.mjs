// Eight lossless panels. Last two use raw byte values for the applicability masks.
export const models = {
  points: "几何面元",
  texture: "多视角纹理",
  gaussian: "独立高斯",
  layered: "高斯融合",
  shifted: "错位高斯",
};
export const layers = ["reference", ...Object.keys(models), "sources", "support"];
export const domains = {
  static: "全部静态",
  common: "共同可见",
  other: "其余静态",
};
export const descriptions = {
  static: "含缺少深度的区域，天空和遮罩除外。",
  common: "只比较各方法都有深度的静态像素。",
  other: "至少一种方法缺少深度，只比较颜色。",
};
export function count(row, group) {
  return group === "other" ? row.static - row.common : row[group];
}
export function colorScore(row, role, group) {
  const n = count(row, group);
  if (!n) return null;
  const scores = row.scores[role];
  return group === "other" ? (scores.static.abs_sum - scores.common.abs_sum) / (3 * n) : scores[group].mae;
}
export function contrast(all, shared) {
  if (!all || !shared || ![all.texture, all.layered, shared.texture, shared.layered].every(Number.isFinite)) return "";
  const a = all.layered - all.texture,
    b = shared.layered - shared.texture;
  if (a * b >= 0) return "";
  return a < 0
    ? "看全部静态像素，融合误差更低。只看共同可见区，纹理误差更低。"
    : "看全部静态像素，纹理误差更低。只看共同可见区，融合误差更低。";
}
export function included(data, i, group) {
  if (data.sources[i] !== 1) return false;
  if (group === "pair") return Boolean(data.support[i + 1]);
  if (group === "common") return Boolean(data.support[i]);
  if (group === "other") return !data.support[i];
  return group === "static";
}
export function calibrated(data, row) {
  const n = row.size[0] * row.size[1];
  for (const k of layers) if (data[k]?.length !== n * 4) throw Error("图像尺寸不一致。");
  const counts = { static: 0, common: 0, pair: 0, sky: 0, masked: 0 };
  const keys = Object.keys(models);
  const sums = Object.fromEntries(keys.map((k) => [k, { static: 0, common: 0, pair: 0 }]));
  for (let i = 0; i < n * 4; i += 4) {
    const src = data.sources[i];
    if (
      src > 2 ||
      data.sources[i + 1] + data.sources[i + 2] > 255 ||
      (src !== 1 && (data.support[i] || data.support[i + 1]))
    )
      throw Error("测量范围与原始遮罩不一致。");
    if (src !== 1) {
      counts[src === 2 ? "sky" : "masked"]++;
      continue;
    }
    counts.static++;
    if (data.support[i]) counts.common++;
    if (data.support[i + 1]) counts.pair++;
    for (const k of keys) {
      const d = rgbError(data.reference, data[k], i);
      sums[k].static += d;
      if (data.support[i]) sums[k].common += d;
      if (data.support[i + 1]) sums[k].pair += d;
    }
  }
  const valid = (k, group) => {
    const metric = row.scores[k][group],
      total = counts[group],
      abs = sums[k][group];
    return metric?.pixels === total && metric.abs_sum === abs && metric.mae === (total ? abs / (3 * total) : null);
  };
  if (
    Object.entries(counts).some(([key, n]) => row[key] !== n) ||
    keys.some((k) => !valid(k, "static") || (k !== "shifted" && !valid(k, "common"))) ||
    !valid("shifted", "pair") ||
    !valid("gaussian", "pair")
  )
    throw Error("图像像素与核验误差不一致。");
}
export function rgbError(a, b, i) {
  return Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]);
}
export function pixels(data, dst, mode, role, split, width, domain = "static") {
  const base = data.reference,
    other = data[role];
  const palette = [
    [14, 36, 56],
    [22, 141, 179],
    [173, 227, 203],
    [255, 227, 84],
  ];
  for (let i = 0; i < base.length; i += 4) {
    dst[i + 3] = 255;
    if (mode === "split") {
      const col = (i / 4) % width;
      const sample = col < split * width ? base : other;
      dst[i] = sample[i];
      dst[i + 1] = sample[i + 1];
      dst[i + 2] = sample[i + 2];
    } else if (mode === "blend") {
      const a = data.sources[i + 1] / 255,
        b = data.sources[i + 2] / 255,
        c = 1 - a - b;
      dst[i] = 40 * a + 182 * b + 140 * c;
      dst[i + 1] = 105 * a + 109 * b + 224 * c;
      dst[i + 2] = 251 * a + 220 * b + 195 * c;
    } else if (!included(data, i, role === "shifted" ? "pair" : domain)) {
      dst[i] = 76;
      dst[i + 1] = 85;
      dst[i + 2] = 99;
    } else {
      const f = Math.min(3, rgbError(base, other, i) / 64);
      const j = Math.min(2, Math.floor(f)),
        t = f - j;
      for (let k = 0; k < 3; k++) dst[i + k] = palette[j][k] * (1 - t) + palette[j + 1][k] * t;
    }
  }
}
