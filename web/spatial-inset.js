// A small map derived from the active world's support tiles and vehicle poses.
// No lane boundaries are invented on worlds without a registration.
RW.mountInset = function (host, world) {
  const canvas = document.createElement("canvas");
  canvas.width = 524;
  canvas.height = 312;
  canvas.setAttribute("aria-hidden", "true");
  host.replaceChildren(canvas);
  const ctx = canvas.getContext("2d");
  const tiles = new Path2D();
  const heading = world.spawn.yaw_rad;
  let last;
  RW.json(RW.url("/api/scenario-editor/coverage", world))
    .then((data) => {
      if (data.id !== world.id) return;
      for (const [x, y, x2, y2] of data.tiles) tiles.rect(x, y, x2 - x + 0.002, y2 - y + 0.002);
      if (last) paint(...last);
    })
    .catch(() => {
      host.title = "未取得接触区域，仅显示车辆位置";
    });
  function paint(frame, frames = [], registration) {
    last = [frame, frames, registration];
    if (!frame?.ego) return;
    const ego = frame.ego,
      other = frame.npc || ego;
    const poses = [ego, other, ...Object.values(frame.actors || {}).map((a) => a.pose)];
    const mid = [0, 1].map((i) => (Math.max(...poses.map((p) => p[i])) + Math.min(...poses.map((p) => p[i]))) * 0.5);
    const scale = frame.actors
      ? Math.min(5.9, 57 / Math.max(1, ...poses.map((p) => Math.hypot(p[0] - mid[0], p[1] - mid[1]))))
      : Math.min(5.9, 167 / Math.max(1, Math.hypot(other[0] - ego[0], other[1] - ego[1])));
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    ctx.clearRect(0, 0, 262, 156);
    ctx.fillStyle = "#8899ae44";
    for (let x = 2; x < 262; x += 10) for (let y = 2; y < 156; y += 10) ctx.fillRect(x, y, 1.3, 1.3);
    ctx.translate(frame.npc ? 131 : 98, 87);
    ctx.rotate(-0.28);
    ctx.scale(scale, -scale);
    ctx.rotate(-heading);
    ctx.translate(-mid[0], -mid[1]);
    ctx.fillStyle = "#2b3742";
    ctx.fill(tiles);
    if (registration) {
      ctx.save();
      ctx.clip(tiles);
      ctx.strokeStyle = "#a7bacc";
      ctx.lineWidth = 0.19;
      for (const [edge, y] of Object.entries(registration.intercepts_m)) {
        ctx.setLineDash(edge === "right" ? [] : [2.4, 1.5]);
        ctx.beginPath();
        for (const x of [ego[0] - 150, ego[0] + 150]) ctx.lineTo(x, Math.tan(registration.heading_rad) * x + y);
        ctx.stroke();
      }
      ctx.restore();
    }
    for (const role of ["ego", ...(frame.actors ? Object.keys(frame.actors) : ["npc"])]) {
      const pose = frame[role] ?? frame.actors?.[role]?.pose;
      if (!pose) continue;
      const color = role === "ego" ? "#9df4d8" : "#ffbd71";
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4 / scale;
      ctx.beginPath();
      ctx.setLineDash([4 / scale, 2 / scale]);
      for (let i = 0; i < frames.length; i += Math.max(1, Math.floor(frames.length / 140))) {
        const p = frames[i][role] ?? frames[i].actors?.[role]?.pose;
        if (p) ctx.lineTo(p[0], p[1]);
      }
      ctx.stroke();
      ctx.translate(pose[0], pose[1]);
      const [, , , qx, qy, qz, qw] = pose;
      ctx.rotate(Math.atan2(2 * (qx * qy + qw * qz), 1 - 2 * (qy * qy + qz * qz)));
      ctx.scale(Math.max(1, 3.2 / scale), Math.max(1, 3.2 / scale));
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.roundRect(-2.15, -0.96, 4.3, 1.92, 0.48);
      ctx.fill();
      ctx.strokeStyle = "#253645";
      ctx.setLineDash([]);
      ctx.lineWidth = 0.27;
      ctx.beginPath();
      ctx.moveTo(0.2, 0.56);
      ctx.lineTo(0.87, 0);
      ctx.lineTo(0.2, -0.56);
      ctx.stroke();
      ctx.restore();
    }
  }
  return paint;
};
