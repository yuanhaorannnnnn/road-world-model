const { test } = require("node:test");
const assert = require("node:assert/strict");
const math = import("../web/marking-data.mjs");

function camera(group = "fit") {
  return {
    size: [640, 400],
    K: [
      [480, 0, 320],
      [0, 480, 200],
      [0, 0, 1],
    ],
    world_from_camera: [
      [0, 0, 1, 9],
      [-1, 0, 0, 0],
      [0, -1, 0, 2],
      [0, 0, 0, 1],
    ],
    distortion_k1_k2_p1_p2_k3: [0.15, -0.017, 0.001, 0.003, -0.099],
    image_sha256: (group === "fit" ? "a" : "b").repeat(64),
    group,
  };
}
test("projection matches a rotated Brown-Conrady rig and rejects non-projectable points", async () => {
  const { project } = await math;
  const c = camera();
  assert.equal(project(c, [8, 0, 2]), null);
  assert.equal(project(c, [10, 22, 0]), null);
  assert.equal(project(c, null), null);
  assert.deepEqual(project(c, [30, 0, 2]), [320, 200]);
  // Reference pixel from cv2.projectPoints with optical XYZ [2,-1,15].
  const pt = project(c, [24, -2, 3]);
  assert.ok(Math.abs(pt[0] - 384.2873931851852) < 1e-10);
  assert.ok(Math.abs(pt[1] - 167.88297007407408) < 1e-10);
});
test("letterboxing and pan keep native pixel centres invertible", async () => {
  const { windowAt } = await math;
  const size = [1920, 1280];
  for (const [width, height] of [
    [320, 174],
    [843, 722],
    [1090, 311],
    [1500, 966],
  ]) {
    for (const zoom of [1, 1.5, 5.0625, 16]) {
      for (const shift of [
        [0, 0],
        [51, -82],
        [1e5, -1e5],
      ]) {
        const g = windowAt(size, width, height, zoom, shift);
        for (const xy of [
          [0, 0],
          [1919, 1279],
          [389.25, 1108.5],
        ]) {
          const roundtrip = g.toPixel(g.toScreen(xy));
          assert.ok(Math.hypot(xy[0] - roundtrip[0], xy[1] - roundtrip[1]) < 1e-10);
        }
        assert.ok(g.inside([width / 2, height / 2]));
      }
    }
  }
  const g = windowAt([10, 5], 100, 100);
  assert.deepEqual(g.toScreen([0, 0]), [5, 30]);
  assert.deepEqual(g.toScreen([9, 4]), [95, 70]);
  assert.equal(g.inside([20, 15]), false);
});
test("annotation import checks provenance, group identity, dimensions and native coordinates", async () => {
  const { loadMarks, emptyMarks, total, cameraRecords } = await math;
  const info = {
    world: "test",
    version: "v1",
    camera_sha256: "c".repeat(64),
    rig_sha256: "d".repeat(64),
    frames: { "01": camera(), "02": camera("check") },
  };
  const names = Object.keys(info.frames);
  const original = emptyMarks(info, names);
  original.fit["01"].inside = [
    [1, 1],
    [2, 3],
  ];
  original.check["02"].inside = [[3, 6]];
  assert.equal(total(original), 3);
  assert.deepEqual(loadMarks(original, info, names), original);
  for (const alter of [
    (x) => (x.version = "v2"),
    (x) => (x.frames_sha256["01"] = "old"),
    (x) => (x.camera_sha256 = "new"),
    (x) => x.fit["01"].inside.push([500, -5]),
    (x) => (x.fit["01"].another = [[2, 3]]),
    (x) => (x.check["02"].constructor = []),
    (x) => x.fit["01"].inside.push([Infinity, 50]),
    (x) => (x.rig_sha256 = null),
    (x) => (x.check = {}),
    (x) => (x.fit["01"].inside = [[640, 400]]),
    (x) => (x.check["02"].inside = [["3", 5]]),
  ]) {
    const changed = structuredClone(original);
    alter(changed);
    assert.throws(() => loadMarks(changed, info, names));
  }
  info.frames["01"].path = "/somewhere";
  info.frames["01"].raw = "image bytes";
  assert.deepEqual(cameraRecords(info)["01"], camera());
});
