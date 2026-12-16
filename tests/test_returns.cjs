const { test } = require("node:test");
const assert = require("node:assert/strict");
const { createHash, webcrypto } = require("node:crypto");
globalThis.crypto ??= webcrypto;
const mod = import("../web/preview/return-data.mjs");
const json = (o) => Buffer.from(JSON.stringify(o));
const hash = (data) => createHash("sha256").update(data).digest("hex");
function make() {
  const view = Buffer.from("immutable view bytes");
  const frame = {
    manifestDigest: "2".repeat(64),
    blob: new Blob([view]),
    info: {
      width: 3,
      height: 1,
      world: "unit",
      version: "3".repeat(64),
      K: [
        [2, 0, 0.5],
        [0, 2, 0.5],
        [0, 0, 1],
      ],
      counts: [0, 1, 0, 0, 0, 0, 1, 1, 0],
      world_from_camera: [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
      ],
    },
    depth: Float32Array.from([1, 4, 5]),
    support: Uint8Array.from([1, 6, 7]),
  };
  const world = { world: frame.info.world, version: frame.info.version };
  const source = {
    ...world,
    schema: "roadworld.fit-points.v1",
    points: 7,
    frames: [
      { count: 2, capture: 2 },
      { count: 5, capture: 4 },
    ],
  };
  const meta = {
    ...world,
    schema: "roadworld.return-check.v1",
    matched: 2,
    extended: 2,
    changed: 1,
    separation_m: 0.42,
    view_json_sha256: frame.manifestDigest,
  };
  const header = Buffer.from(
    [
      "ply",
      "format binary_little_endian 1.0",
      "comment roadworld.projected-returns.v1",
      "comment view_json_sha256 " + frame.manifestDigest,
      "element vertex 2",
      "property double x",
      "property double y",
      "property double z",
      "property double optical_z_m",
      "property uint fit_index",
      "property ushort u",
      "property ushort v",
      "property float estimated_z_m",
      "property uchar substitute",
      "end_header",
      "",
    ].join("\n"),
  );
  const ply = Buffer.alloc(header.length + 90);
  header.copy(ply);
  for (const [i, z, index, x] of [
    [0, 2, 3, 1.12],
    [1, 5.25, 0, 5.25],
  ]) {
    const a = header.length + 45 * i;
    ply.writeDoubleLE(x, a);
    ply.writeDoubleLE(z, a + 16);
    ply.writeDoubleLE(z, a + 24);
    ply.writeUInt32LE(index, a + 32);
    ply.writeUInt16LE(i + 1, a + 36);
    ply.writeFloatLE(i + 4, a + 40);
    ply[a + 44] = 1 - i;
  }
  const depth = Buffer.from(Float32Array.from([1, 2, 5]).buffer);
  const pack = () => {
    const files = { "view.zip": view, "source.json": json(source), "returns.ply": ply, "alternative.f32": depth };
    meta.sha256 = Object.fromEntries(Object.entries(files).map(([k, v]) => [k, hash(v)]));
    return { ...files, "comparison.json": json(meta) };
  };
  return { frame, source, pack, ply, depth, meta };
}
test("a second depth shares the exact pixel and preserves actual subpixel XYZ", async () => {
  const { frame, pack } = make();
  const record = await (await mod).readReturns(frame, pack());
  assert.deepEqual(record.lookup(1), { z: 2, estimated: 4, xyz: [1.12, 0, 2], row: 1, capture: 4, substitute: true });
  assert.equal(record.lookup(0), null);
  assert.equal(record.lookup(2).substitute, false);
  assert.deepEqual([...record.depth], [1, 2, 5]);
  assert.deepEqual([...frame.depth], [1, 4, 5]);
  assert.deepEqual(record.highlights, [1]);
  assert.deepEqual([...record.shades], [2, -1, 0.25]);
});
test("a rehashed changed point, unaltered pixel, frame or branch count cannot replace the active view", async () => {
  for (const change of [
    (x) => x.ply.writeDoubleLE(4, x.ply.length - 90),
    (x) => x.depth.writeFloatLE(8, 0),
    (x) => (x.meta.changed = 0),
    (x) => (x.source.version = "4".repeat(64)),
    (x) => (x.frame.blob = new Blob(["different"])),
  ]) {
    const fixture = make();
    change(fixture);
    await assert.rejects((await mod).readReturns(fixture.frame, fixture.pack()), /不一致/);
  }
});
