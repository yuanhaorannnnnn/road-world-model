// White pixels in the ownership view belong to the same simulated actor
// in both policies. A switch between two different actors is striped.
function drawPairedOverlay(ctx, ready, colors, mode) {
  const {
    images: [a, b],
    masks: [ma, mb],
  } = ready;
  const { width: w, height: h } = ctx.canvas;
  ctx.drawImage(a, 0, 0);
  const img = ctx.getImageData(0, 0, w, h),
    left = img.data;
  ctx.drawImage(b, 0, 0);
  const right = ctx.getImageData(0, 0, w, h).data;
  for (let p = 0; p < ma.length; p++) {
    const i = p * 4,
      x = ma[p],
      y = mb[p];
    const which = x && y ? (((p % w) + Math.floor(p / w)) >> 2) & 1 : x ? 0 : 1;
    const tint = colors[which];
    if (mode === "mask") {
      const l = (left[i] * 0.2 + left[i + 1] * 0.7 + left[i + 2] * 0.1) * 0.26;
      const same = !!x && x === y;
      left[i] = x !== y ? tint[0] : same ? 248 : 8 + l;
      left[i + 1] = x !== y ? tint[1] : same ? 248 : 15 + l;
      left[i + 2] = x !== y ? tint[2] : same ? 248 : 27 + l;
    } else if (x !== y) {
      const mask = which ? mb : ma;
      const edge = p % w === 0 || p % w === w - 1 || !mask[p - 1] || !mask[p + 1] || !mask[p - w] || !mask[p + w];
      for (let c = 0; c < 3; c++) {
        const base = which ? right[i + c] : left[i + c];
        left[i + c] = edge ? tint[c] : 0.64 * base + 0.36 * tint[c];
      }
    } else {
      for (let c = 0; c < 3; c++) left[i + c] = (left[i + c] + right[i + c]) * 0.5;
    }
  }
  ctx.putImageData(img, 0, 0);
}
