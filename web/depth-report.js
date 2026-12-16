// The depth check uses a separate sample and denominator from the RGB report.
RW.depthReport = function (w) {
  const { byId: $, text, url, json, save } = RW;
  const links = document.querySelectorAll("[data-depth-check]");
  if (!w.depth_checked) return;
  const dialog = document.createElement("dialog");
  dialog.className = "depth-report";
  dialog.setAttribute("aria-labelledby", "z-title");
  dialog.innerHTML = `
    <button class="icon-btn close" data-icon="x" aria-label="关闭深度检查"></button>
    <h2 id="z-title">扩展点云深度</h2>
    <p role="status" id="z-note">正在读取检查记录…</p>
    <div id="z-body" hidden>
      <table><caption>光轴距离的绝对相对误差</caption>
        <thead><tr><th>方法</th><th>中位数</th><th>P95</th></tr></thead>
        <tbody></tbody>
      </table>
      <p>用参考距离作分母。对照方法沿用画面中最近的已有深度。两种方法比较同一批像素，动态区域和天空均未参与。</p>
      <p id="z-limit"></p>
      <div id="z-groups"></div>
      <p>三维取景使用扩展点云补充画面。它不参与物理接触、几何扫描或车辆遮挡。</p>
      <div>
        <button class="btn" data-icon="export" id="z-json">核验记录</button>
        <a class="btn" data-icon="file" id="z-values">样本 NPZ</a>
      </div>
    </div>`;
  RW.wire(dialog);
  document.body.append(dialog);
  dialog.querySelector(".close").onclick = () => dialog.close();
  const format = (x) => (x == null ? "—" : (100 * x).toFixed(2) + "%");
  let ready = false;
  async function open() {
    dialog.showModal();
    if (ready) return;
    try {
      const doc = await json(url("/api/road/context-check", w));
      if (!doc || doc.version !== w.version || doc.appearance_sha256 !== w.appearance_sha256)
        throw new Error("当前纹理包没有对应的深度记录。");
      const { measured, nearest } = doc.stats;
      const poses = doc.rows.length;
      const total = doc.rows.reduce((n, r) => n + r.extended, 0);
      $("z-note").textContent =
        poses +
        (w.synthetic ? " 个合成" : " 个参考") +
        "机位共新增 " +
        total.toLocaleString() +
        " 个深度像素。其中 " +
        measured.count.toLocaleString() +
        " 个像素同时有参考点和最近邻对照。" +
        (measured.count ? "" : "样本不足，无法判断误差。");
      const tbody = dialog.querySelector("tbody");
      for (const [name, stats] of [
        ["复制邻近深度", nearest],
        ["扩展点云", measured],
      ]) {
        const row = text("tr", "");
        row.append(text("td", name), text("td", format(stats.median)), text("td", format(stats.p95)));
        tbody.append(row);
      }
      const dt = doc.rows.map((r) => r.camera_minus_frame_s).filter(Number.isFinite);
      const offset =
        dt.length === poses
          ? "相机曝光与帧参考时刻最多相差 " + (1000 * Math.max(...dt.map(Math.abs))).toFixed(1) + " ms。"
          : "未提供完整的曝光时差。";
      $("z-limit").textContent =
        (doc.geometry_holdout === "unknown" ? "测量点是否独立留出尚未核实。" : "测量点未用于几何拟合。") +
        offset +
        "边缘可能出现较大偏差，结果只适用于有回波的检查点。";
      if (w.synthetic) $("z-limit").textContent = "使用合成场景的参考点。这里仅检查扩展层，物体边缘可能出现较大偏差。";
      const { sensitive, other } = doc.stats;
      const groups = $("z-groups");
      groups.replaceChildren(text("h3", "缩小面元后，哪些位置会变化？"));
      groups.append(
        text(
          "p",
          "面元半径减半后，失去深度或光轴距离变化超过 " +
            doc.perturbation.difference_m +
            " m 的像素列入敏感区。此分组不修改原有深度。",
        ),
      );
      for (const [name, g] of [
        ["敏感区", sensitive],
        ["其余扩展区域", other],
      ]) {
        const line = text("div", "");
        line.append(text("span", name + " · " + g.count.toLocaleString() + " 点"), text("b", "P95　" + format(g.p95)));
        groups.append(line);
      }
      $("z-json").onclick = () =>
        save(new Blob([JSON.stringify(doc, null, 2)], { type: "application/json" }), w.version + ".context-check.json");
      $("z-values").href = url("/api/road/context-check", w, { samples: 1 });
      $("z-values").download = w.version + ".context-check.npz";
      $("z-body").hidden = false;
      ready = true;
    } catch (err) {
      $("z-note").textContent = err.message;
    }
  }
  for (const link of links) {
    link.hidden = false;
    link.onclick = open;
  }
};
