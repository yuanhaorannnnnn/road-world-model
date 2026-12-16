// Original points are at subpixel coordinates. Only the alternative depth
// is placed on the centre ray. No colours are inferred from this archive.
const sha = async (data) =>
  Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", data)), (x) => x.toString(16).padStart(2, "0")).join(
    "",
  );
function ensure(ok) {
  if (!ok) throw new Error("原始点对照与取景或像素记录不一致。");
}

export async function readReturns(frame, files) {
  const encoder = new TextEncoder();
  const parse = (name) => JSON.parse(new TextDecoder().decode(files[name]));
  const summary = parse("comparison.json");
  const source = parse("source.json");
  const { width, height, world, version, counts } = frame.info;
  const { matched, extended, changed } = summary;
  ensure(
    summary.schema === "roadworld.return-check.v1" &&
      source.schema === "roadworld.fit-points.v1" &&
      summary.world === world &&
      summary.version === version &&
      source.world === world &&
      source.version === version &&
      frame.manifestDigest === summary.view_json_sha256 &&
      extended === counts[6] + counts[7] &&
      Number.isInteger(matched) &&
      matched >= 0 &&
      matched <= extended &&
      summary.separation_m === 0.42 &&
      Object.keys(files).length === 5 &&
      Array.isArray(source.frames) &&
      source.frames.reduce((n, r) => n + r.count, 0) === source.points,
  );
  for (const key of ["view.zip", "source.json", "alternative.f32", "returns.ply"]) {
    ensure(files[key] && (await sha(files[key])) === summary.sha256[key]);
  }
  ensure((await sha(await frame.blob.arrayBuffer())) === summary.sha256["view.zip"]);
  const count = width * height;
  const ply = files["returns.ply"],
    alt = files["alternative.f32"];
  const stride = 45,
    offset = ply.length - stride * matched;
  ensure(offset >= 0 && offset <= 1024 && alt.length === count * 4);
  const header = new TextDecoder().decode(ply.subarray(0, offset));
  ensure(
    header.startsWith(
      "ply\nformat binary_little_endian 1.0\ncomment roadworld.projected-returns.v1\ncomment view_json_sha256 " +
        frame.manifestDigest +
        "\n",
    ) &&
      header.endsWith(
        "element vertex " +
          matched +
          "\nproperty double x\nproperty double y\nproperty double z\nproperty double optical_z_m\nproperty uint fit_index\nproperty ushort u\nproperty ushort v\nproperty float estimated_z_m\nproperty uchar substitute\nend_header\n",
      ) &&
      encoder.encode(header).length === offset,
  );
  const bytes = new DataView(ply.buffer, ply.byteOffset + offset, stride * matched);
  const proposed = new DataView(alt.buffer, alt.byteOffset, alt.byteLength);
  const table = new Int32Array(count).fill(-1);
  const shades = new Float32Array(count).fill(2);
  const depth = frame.depth.slice();
  const highlights = [];
  let last = -1;
  const pose = frame.info.world_from_camera,
    [a, b] = frame.info.K;
  const xyz = (at) => [0, 8, 16].map((k) => bytes.getFloat64(at + k, true));
  for (let i = 0; i < matched; i++) {
    const at = i * stride;
    const u = bytes.getUint16(at + 36, true),
      v = bytes.getUint16(at + 38, true),
      pixel = v * width + u;
    const z = bytes.getFloat64(at + 24, true);
    const rawIndex = bytes.getUint32(at + 32, true);
    const estimated = bytes.getFloat32(at + 40, true),
      diff = z - estimated;
    ensure(
      rawIndex < source.points &&
        u < width &&
        v < height &&
        pixel > last &&
        (frame.support[pixel] === 6 || frame.support[pixel] === 7) &&
        z > 0.1 &&
        estimated === frame.depth[pixel] &&
        bytes.getUint8(at + 44) === Number(Math.abs(diff) > summary.separation_m),
    );
    const q = xyz(at);
    const x = q[0] - pose[0][3],
      y = q[1] - pose[1][3],
      t = q[2] - pose[2][3];
    const component = (k) => x * pose[0][k] + y * pose[1][k] + t * pose[2][k];
    ensure(
      Math.abs(component(2) - z) < 1e-9 &&
        Math.floor((a[0] * component(0)) / z + a[2]) === u &&
        Math.floor((b[1] * component(1)) / z + b[2]) === v,
    );
    last = pixel;
    table[pixel] = at;
    shades[pixel] = Math.max(-1, Math.min(1, diff));
    if (bytes.getUint8(at + 44)) {
      depth[pixel] = z;
      highlights.push(pixel);
    }
  }
  ensure(highlights.length === changed);
  for (let i = 0; i < count; i++) ensure(Object.is(proposed.getFloat32(i * 4, true), depth[i]));
  const lookup = (pixel) => {
    const at = table[pixel];
    if (at == null || at < 0) return null;
    const z = bytes.getFloat64(at + 24, true);
    let row = bytes.getUint32(at + 32, true);
    for (const block of source.frames) {
      if (row < block.count)
        return {
          z,
          estimated: frame.depth[pixel],
          xyz: xyz(at),
          row,
          capture: block.capture,
          substitute: !!bytes.getUint8(at + 44),
        };
      row -= block.count;
    }
    ensure(false);
  };
  return { lookup, highlights, shades, depth, summary };
}
