// All fractions describe the decoded camera's original field of view, before
// virtual vehicles are drawn. Cropping the display never changes the ratios.
RW.frameInfo = function (panel, frame, status = {}) {
  const { text } = RW;
  panel.replaceChildren();
  if (!frame || !Number.isFinite(frame.background_depth_fraction)) {
    panel.append(text("p", "当前画面还没有可用的覆盖数据。"));
    return;
  }
  const percent = (value) => (100 * value).toFixed(1) + "%";
  const depth = frame.background_depth_fraction;
  const photo = frame.supported_rgb_fraction;
  const sky = frame.angular_sky_fraction;
  const color = frame.parallax_fraction || 0;
  const view = RW.cameraNames[frame.view] || "相机";
  const scenery = frame.scenery_sha256 ?? status.scenery_sha256;
  const policy = { approach: "正常接近", early_brake: "提前制动", delivered: "正常接收", withheld: "屏蔽扫描" }[
    frame.case
  ];
  panel.append(
    text(
      "h3",
      [policy, view, Number.isFinite(frame.time_s) ? frame.time_s.toFixed(3) + " s" : ""].filter(Boolean).join(" · "),
    ),
  );
  const parts = Number.isFinite(photo)
    ? [
        ["图像投影", photo, "#205bef"],
        ["其余几何", depth - photo, "#659bc6"],
        ["天空颜色", sky, "#8cdac9"],
        ...(color ? [["多视图估色", color, "#ab95d9"]] : []),
        ["无投影", 1 - depth - sky - color, "#dbe0ea"],
      ]
    : [
        ["有深度", depth, "#205bef"],
        ["无深度", 1 - depth, "#dbe0ea"],
      ];
  const bar = text("div", "", "support-strip"),
    key = text("div", "", "support-key");
  bar.setAttribute("aria-hidden", "true");
  for (const [title, ratio, color] of parts) {
    const block = text("i", ""),
      swatch = text("i", "");
    swatch.style.background = block.style.background = color;
    block.style.width = Math.max(0, ratio) * 100 + "%";
    bar.append(block);
    const part = text("span", title);
    part.prepend(swatch);
    part.append(text("b", percent(Math.max(0, ratio))));
    key.append(part);
  }
  panel.append(bar, key);
  const provider = frame.provider ?? status.provider;
  const names = {
    layered: "高斯融合",
    points: "定向面元",
    projective: "多视角投影",
    streetcrafter: "高斯重建",
  };
  const rows = text("dl", "");
  const add = (k, v) => rows.append(text("dt", k), text("dd", v));
  add("渲染方式", names[provider] || provider || "未提供");
  add("有限深度", percent(depth));
  if (Number.isFinite(photo)) {
    add("网格补充或替换深度", percent(frame.contact_projection_fraction));
    if (frame.context_fraction != null) add("扩展点云估计深度", percent(frame.context_fraction));
    add("候选图像帧", frame.views?.join(" · ") || "无同向图像");
  }
  panel.append(
    rows,
    text(
      "p",
      scenery
        ? "合成布景只提供画面。深度和车辆遮挡来自原始面元，布景里的树木、楼房和水面没有新增激光回波或碰撞面。"
        : Number.isFinite(photo)
          ? "比例按添加车辆前的完整画面统计。图像投影要求深度相容，天空和多视图估色均无深度。扩展点云只供观察，不参与接触、扫描或车辆遮挡。覆盖率无法说明几何是否准确。"
          : "比例按添加车辆前的完整画面统计。有限深度表示渲染器给出了距离，无法据此判断位置精度。",
    ),
  );
  const sha =
    scenery ??
    frame.appearance_sha256 ??
    frame.checkpoint_sha256 ??
    frame.asset_sha256 ??
    status.appearance_sha256 ??
    status.checkpoint_sha256 ??
    status.asset_sha256;
  if (sha) {
    const details = text("details", "");
    details.append(text("summary", "渲染资产 SHA-256"), text("code", sha));
    panel.append(details);
  }
};
