// Decode lossless tiles at source resolution. Never use a CSS-scaled image,
// a resampled canvas or a lossy display encoding to recompute an error.
(() => {
  function distance(a, b, p) {
    return Math.abs(a[p] - b[p]) + Math.abs(a[p + 1] - b[p + 1]) + Math.abs(a[p + 2] - b[p + 2]);
  }
  const palette = [
    [19, 35, 72],
    [43, 95, 167],
    [58, 187, 193],
    [191, 236, 167],
    [254, 215, 119],
    [254, 128, 83],
  ];
  const scale = Array.from({ length: 193 }, (_, d) => {
    const step = (d * (palette.length - 1)) / 192,
      i = Math.min(palette.length - 2, Math.floor(step));
    return palette[i].map((c, k) => Math.round(c + (palette[i + 1][k] - c) * (step - i)));
  });

  function recount(tiles, row) {
    const [reference, image, points, flags, unchanged, rotation] = tiles;
    const checks = [
      [
        1,
        "common",
        [
          ["static_before", points],
          ["static_after", image],
        ],
      ],
      [
        2,
        "ground",
        [
          ["ground_before", points],
          ["ground_after", image],
        ],
      ],
    ];
    if (row.shared_extra != null)
      checks.push(
        [
          4,
          "shared_extra",
          [
            ["unchanged", unchanged],
            ["rotation", rotation],
            ["calibrated", image],
          ],
        ],
        [8, "extra_static", [["all_extra", image]]],
      );
    if (row.visible_pair != null)
      checks.push([
        16,
        "visible_pair",
        [
          ["registered_rgb", image],
          ["shifted_rgb", tiles.at(-2)],
        ],
      ]);
    for (const [bit, field, keys] of checks) {
      for (const [key, candidate] of keys) {
        let n = 0,
          sum = 0;
        for (let p = 0; p < flags.data.length; p += 4) {
          if (!(flags.data[p] & bit)) continue;
          n++;
          sum += distance(candidate.data, reference.data, p);
        }
        if (n !== row[field] || (n ? Math.round(row[key] * n * 3) !== sum : row[key] !== null)) {
          throw new Error("逐像素复算与该帧报告不一致。");
        }
      }
    }
  }

  async function load(blob, row, hasControls) {
    const { width: w, height: h, sha256 } = row.atlas;
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", await blob.arrayBuffer()));
    if (Array.from(hash, (x) => x.toString(16).padStart(2, "0")).join("") !== sha256)
      throw new Error("图像摘要与该视角的核验记录不符。");
    const source = await createImageBitmap(blob, { colorSpaceConversion: "none" });
    const tiles = [];
    try {
      if (source.width !== 2 * w || source.height !== (2 + Number(hasControls) + Number(row.visible_pair != null)) * h)
        throw new Error("对照图尺寸不一致。");
      const buffer = document.createElement("canvas");
      buffer.width = w;
      buffer.height = h;
      const ctx = buffer.getContext("2d", { alpha: false, willReadFrequently: true });
      for (let y = 0; y < source.height; y += h)
        for (let x = 0; x < source.width; x += w) {
          ctx.drawImage(source, x, y, w, h, 0, 0, w, h);
          tiles.push(ctx.getImageData(0, 0, w, h));
        }
    } finally {
      source.close();
    }
    recount(tiles, row);
    const ref = tiles[0].data,
      image = tiles[1].data,
      flags = tiles[3].data;
    // The original invalid area is black in the exported grid. Hatch only
    // the display copy so it cannot be mistaken for a reconstruction hole.
    const display = new ImageData(new Uint8ClampedArray(ref), w, h);
    for (let p = 0; p < flags.length; p += 4) {
      if (flags[p + 2] !== 0) continue;
      const stripe = (((p / 4) % w) + Math.floor(p / (w * 4))) % 14 < 3;
      display.data[p] = stripe ? 67 : 36;
      display.data[p + 1] = stripe ? 83 : 49;
      display.data[p + 2] = stripe ? 105 : 68;
    }
    const sourceNames = [
      "无投影",
      "几何面元",
      "图像与面元",
      "天空方向",
      "接触网格",
      "图像与网格",
      "扩展估计",
      "图像与扩展层",
      "多视图估色",
    ];
    const maps = new Map();
    function heatmap(bit, depthChannel = null) {
      const key = bit + "-" + depthChannel;
      if (maps.has(key)) return maps.get(key);
      const result = new ImageData(w, h);
      const arr = result.data;
      const target = bit === 16 ? tiles.at(-2).data : image;
      for (let p = 0; p < arr.length; p += 4) {
        if (flags[p] & bit) {
          const step =
            depthChannel == null
              ? Math.min(192, distance(ref, target, p))
              : Math.round((tiles.at(-1).data[p + depthChannel] * 192) / 255);
          const colour = scale[step];
          arr[p] = colour[0];
          arr[p + 1] = colour[1];
          arr[p + 2] = colour[2];
        } else {
          const grey = (ref[p] + ref[p + 1] + ref[p + 2]) / 18 + 24;
          arr[p] = grey;
          arr[p + 1] = grey + 2;
          arr[p + 2] = grey + 6;
        }
        arr[p + 3] = 255;
      }
      maps.set(key, result);
      return result;
    }
    function describe(u, v, bit, depthMode) {
      const p = (v * w + u) * 4;
      const included = (flags[p] & bit) !== 0;
      if (included && bit === 16) {
        const z = tiles.at(-1).data;
        const pct = (v) => (v === 255 ? "≥100%" : ((v * 100) / 255).toFixed(1) + "%");
        const pair = depthMode
          ? [pct(z[p]), pct(z[p + 1])]
          : [image, tiles.at(-2).data].map((a) => (distance(ref, a, p) / 3).toFixed(2));
        return u + ", " + v + "    /    " + (depthMode ? "相对深度误差约 " : "RGB 误差 ") + pair.join(" → ");
      }
      const label = included
        ? "误差 " + (distance(ref, image, p) / 3).toFixed(2)
        : flags[p + 2] === 0
          ? "遮罩或边界 · 未计入"
          : flags[p + 2] === 2
            ? "参考天空 · 未计入"
            : "当前区域外 · 未计入";
      return [u + ", " + v, sourceNames[flags[p + 1]], label].join("   /   ");
    }
    return { tiles, display, heatmap, describe, blob };
  }
  RW.loadCheckGrid = load;
})();
