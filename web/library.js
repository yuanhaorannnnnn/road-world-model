(() => {
  const { byId: $, json, text, url, type, friendly, icon } = RW;
  const selectedKey = "roadworld.library.selected";
  let worlds = [],
    current,
    preferred;
  const family = (w) => worlds.filter((v) => RW.roadId(w) === RW.roadId(v));
  function looks(w) {
    const versions = family(w);
    $("looks").hidden = versions.length < 2 && !w.fit_checks;
    $("look-field").hidden = versions.length < 2;
    $("look").replaceChildren(
      ...versions.map((v) => {
        const label = RW.rendererName(v);
        const twins = versions.filter((u) => RW.rendererName(u) === label);
        const option = new Option(label + (twins.length > 1 ? " · " + v.id : ""), v.id);
        option.disabled = !v.available;
        return option;
      }),
    );
    $("look").value = w.id;
    $("look").onchange = () => {
      const next = versions.find((v) => v.id === $("look").value);
      if (!next) return;
      $("search").value = "";
      $("filter").value = "any";
      feature(next);
      list();
    };
    $("fit-evidence").hidden = !w.fit_checks;
    if (w.fit_checks) {
      $("fit-evidence").href = url("/fit-review.html", w);
      $("fit-evidence").querySelector("span").textContent = (w.synthetic ? "合成核验" : "实拍核验") + " · " + w.fit_checks + " 张";
    }
  }
  function feature(w, remember = true) {
    current = w;
    if (remember) {
      preferred = w;
      try {
        localStorage.setItem(selectedKey, w.id);
      } catch {}
    }
    const name = friendly(w);
    looks(w);
    $("world-title").textContent = name;
    $("world-title").title = name;
    $("world-title").classList.toggle("long-name", Array.from(name).length > 14);
    $("kind").innerHTML =
      icon("cube") +
      type(w) +
      (w.available && !w.loaded && !["projective", "layered","scenery","district"].includes(w.renderer) ? " · 几何预览" : "");
    $("area").textContent = w.district
      ? (w.district.survey_length_m / 1000).toFixed(2) + " km · " + w.district.chapters.length + " 段 · Cycles 封面"
      : w.area_m2 ? Math.round(w.area_m2).toLocaleString() + " m² 接触路面" : "";
    const cover = $("feature-image");
    cover.hidden = true;
    const target = url("/api/road/cover.jpg", w);
    cover.onload = () => {
      if (w === current) cover.hidden = false;
    };
    cover.onerror = () => {
      if (w === current) {
        cover.hidden = true;
        $("error").hidden = false;
        $("error").textContent = "当前引擎未能生成预览，请检查道路包和渲染配置。";
      }
    };
    $("error").hidden = w.available;
    $("error").textContent = w.error || "";
    if (w.available) cover.src = target;
    document.querySelector(".launch").hidden = !w.available;
    $("drive").href = url("/drive.html", w, { view: "chase" });
    $("make-scene").href = w.photography ? url("/reconstruction.html", w) : "/reconstruction.html";
    $("inspect").href = url(w.district ? "/district.html" : "/preview/", w);
    $("inspect").innerHTML = w.district ? icon("path") + "漫游全线" : icon("cube") + "探索空间";
    $("drive").classList.toggle("light", !w.district);
    $("inspect").classList.toggle("light", !!w.district);
    $("inspect").style.order = w.district ? "-1" : "";
    $("edit").href = url(w.traffic ? "/traffic.html" : "/scenario-editor/", w);
    $("futures").href = url("/futures.html", w);
    $("transfer").hidden = !w.available || RW.onePerRoad(worlds, w).length < 2;
    $("transfer").href = url("/scenario-editor/", w, { panel: "worlds" });
    $("batch").hidden = !w.available || !w.benchmarks;
    $("batch").href = url("/benchmark.html", w);
    $("scan").hidden = !w.available;
    $("evidence").hidden = !w.registered && !w.alignment && !w.pose_checked;
    $("evidence").querySelector("span").innerHTML =
      icon(w.registered ? "trajectory" : "measure") + (w.registered ? "切入验证" : "标线核验");
    $("evidence").href = w.registered
      ? url("/replay.html", w, { run: "registered", view: "world" })
      : url("/preview/", w, { inspect: "lanes" });
    if (w.pose_checked && !w.registered && !w.alignment) {
      $("evidence").querySelector("span").innerHTML = icon("measure") + "错位对照";
      $("evidence").href = url("/quality.html", w);
    }
    $("details").hidden = !w.available;
    if (w.district) {
      $("evidence").hidden = !w.available;
      $("evidence").querySelector("span").innerHTML = icon("trajectory") + "切入对照";
      $("evidence").href = url("/district.html", w, { mode: "pair" });
    }
    $("details").title =
      w.loaded || ["projective", "layered","scenery","district"].includes(w.renderer) ? "世界详情" : "世界详情 · 预览仅显示几何面元";
    for (const node of $("cards").children) node.setAttribute("aria-pressed", String(node.dataset.id === w.id));
  }
  function list() {
    const q = $("search").value.trim().toLowerCase(),
      f = $("filter").value;
    $("cards").replaceChildren();
    const accepts = {
      any: () => true,
      capture: (w) => !w.synthetic,
      synthetic: (w) => w.synthetic,
      mark: (w) => w.registered || w.alignment || w.district,
      image: (w) => w.checked_views > 0 || w.fit_checks > 0,
      depth: (w) => w.depth_checked,
      registered: (w) => w.registered,
    };
    const filtered = RW.onePerRoad(
      worlds.filter(
        (w) =>
          accepts[f](w) &&
          [friendly(w), w.id, type(w), RW.rendererName(w), w.renderer === "projective" ? "多视角纹理" : "", w.source, ...(w.district?.chapters || [])].join(" ").toLowerCase().includes(q),
      ),
      preferred,
      {preferFusion:true},
    );
    $("empty").hidden = !!filtered.length;
    $("count").textContent = filtered.length;
    // Keep every launch command scoped to a visible result. Temporary
    // searches must not replace the user's last explicitly selected world.
    if (!filtered.length && worlds.length) {
      current = null;
      $("looks").hidden = true;
      $("world-title").textContent = "未找到匹配的世界";
      $("world-title").removeAttribute("title");
      $("world-title").classList.remove("long-name");
      $("kind").textContent = "筛选结果";
      $("area").textContent = "";
      $("feature-image").hidden =
        $("details").hidden =
        $("scan").hidden =
        $("evidence").hidden =
        $("transfer").hidden =
        $("batch").hidden =
        $("error").hidden =
          true;
      document.querySelector(".launch").hidden = true;
      return;
    }
    for (const w of filtered) {
      const card = document.createElement("button");
      card.className = "world-card";
      card.dataset.id = w.id;
      card.setAttribute("aria-pressed", String(w.id === current?.id));
      const art = document.createElement("div");
      art.className = "cover";
      const img = new Image();
      img.alt = "";
      img.loading = "lazy";
      if (w.available) img.src = url("/api/road/cover.jpg", w);
      img.onerror = () => (img.hidden = true);
      art.append(img, text("span", w.available ? type(w) : "不可用", "tag"));
      const versions = family(w);
      if (versions.length > 1) art.append(text("span", versions.length + " 种外观", "look-count"));
      const row = text("div", "", "name");
      const arrow = text("span", "");
      arrow.innerHTML = icon("link");
      row.append(text("b", friendly(w)), arrow);
      const subtitle = [
        w.district ? (w.district.survey_length_m / 1000).toFixed(2) + " km 全线" :
          w.route_length_m ? Math.round(w.route_length_m) + " m 轨迹" : "",
        w.area_m2 ? Math.round(w.area_m2).toLocaleString() + " m² 接触路面" : "",
        w.district ? w.district.chapters.length + " 段" : w.registered
          ? "有配准对照"
          : w.alignment
            ? w.alignment.checks + " 个标线检查点"
            : w.fit_checks || w.checked_views
              ? (w.fit_checks || w.checked_views) + " 张留出图"
              : "",
      ]
        .filter(Boolean)
        .join("  ·  ");
      card.append(art, row, text("span", w.error || subtitle || w.id, "note"));
      card.onclick = () => {
        feature(w);
        $("feature").scrollIntoView({
          block: "nearest",
          behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
        });
      };
      $("cards").append(card);
    }
    const match = filtered.includes(preferred) ? preferred : filtered.find((w) => w.available) || filtered[0];
    if (match && current !== match) feature(match, false);
  }
  $("details").onclick = () => {
    const w = current;
    $("info").querySelector("h2").textContent = friendly(w);
    $("quality").hidden = !w.checked_views && !w.fit_checks;
    $("quality").href = url(w.fit_checks ? "/fit-review.html" : "/quality.html", w);
    $("marking").href = url("/marks.html", w);
    $("facts").replaceChildren();
    const stats = w.evidence?.absolute_p95_m ?? w.evidence?.asphalt_point_to_surface_vertical?.residual_abs_p95_m;
    for (const [k, v] of [
      ["世界 ID", w.id],
      ["数据来源", w.source],
      ["渲染方式", RW.rendererName(w)],
      ...(w.district ? [
        ["覆盖范围", w.district.chapters.join(" → ")],
        ["空间资料", w.district.label],
        ["场景说明", "街景结合航测与推断细节。驾驶使用独立接触面，激光使用稀疏采样面。"],
      ] : []),
      ...(w.scenery ? [
        ["环境种子", String(w.scenery.seed)],
        ["合成外观", "只改变画面。环境三角面不参与碰撞或扫描。"],
        ["环境 GLB · SHA-256",w.scenery.glb_sha256],
      ] : []),
      ...(w.photography
        ? [
            [
              w.synthetic ? "合成输入" : "采集视角",
              w.photography.sensors + " 台相机 · " + w.photography.images + " 张图像",
            ],
            ["纹理包 SHA-256", w.appearance_sha256],
          ]
        : []),
      ...(w.gaussian_binding
        ? [
            ["几何来源", w.gaussian_binding.parent],
            ["高斯背景", w.gaussian_binding.background_count.toLocaleString() + " 个高斯点"],
            ["坐标变换依据", w.gaussian_binding.basis],
            ["绑定文件 SHA-256", w.gaussian_binding.binding_sha256],
          ]
        : []),
      ["接触三角面", w.triangles?.toLocaleString()],
      ["几何面元", w.surfels?.toLocaleString()],
      [
        "配准证据",
        w.registered
          ? "同次采集留出标线"
          : w.alignment
            ? w.alignment.edges + " 条有留出检查的标线"
            : w.pose_checked
              ? "相机错位负对照"
              : "未提供标线观测",
      ],
      ["垂向残差 P95", stats == null ? "无留出样本" : (stats * 100).toFixed(1) + " cm"],
      ["版本 SHA-256", w.version],
    ]) {
      $("facts").append(text("dt", k), text("dd", v || "未提供"));
    }
    $("validity").textContent = w.synthetic
      ? "程序构造的测试输入，不代表实采精度。"
      : "残差仅对应本包给定的近地筛选范围。生成视角、可见点云和可行驶接触域各有不同的覆盖边界。";
    RW.openProfile(w);
  };
  $("search").oninput = $("filter").onchange = list;
  $("clear").onclick = () => {
    $("search").value = "";
    $("filter").value = "any";
    list();
  };
  document.querySelectorAll("dialog .close").forEach((x) => (x.onclick = () => x.closest("dialog").close()));
  $("add").onclick = () => {
    $("format").onchange();
    $("onboarding").showModal();
  };
  $("format").onchange = () => {
    const [spec, command] = {
      npz: [
        "提供静态 points 和地面参考线 route，均为 N×3 的右手米制 XYZ。可加 uint8 的 rgb 和独立 check_points。",
        "tools/build_point_world.py --id my-road --npz /path/to/road.npz",
      ],
      ply: [
        "目录包含 ego_pose/000000.txt 等 4×4 位姿，以及 lidar/background/000000.ply 等车体坐标系静态 XYZRGB。默认读取 36 帧，帧间隔为 2。",
        "tools/build_point_world.py --id my-road --sequence /path/to/sequence",
      ],
      rig: [
        "为点云世界附加多视角纹理。标定文件绑定当前道路版本，逐帧指定图像、动态遮罩、天空遮罩、相机内外参和畸变。保留独立帧用于检查。",
        "tools/build_appearance.py --world assets/generated/worlds/my-road --rig /path/to/rig.json --frames frame1,frame2",
      ],
      gaussian: [
        "将本地 Street Gaussians 或 StreetCrafter 背景权重绑定到已有道路。绑定 JSON 指定世界版本、权重摘要、格式和米制刚体变换。生成独立世界。运行需要 CUDA。",
        "tools/bind_gaussian.py --world assets/generated/worlds/my-road --id my-road-gs --checkpoint /path/to/model.pth --binding /path/to/binding.json",
      ],
      range: ["生成可重复的坡道、横坡及一处路面缺口，不依赖客户数据或 GPU。", "tools/build_sample_world.py"],
      v1: [
        "将完整的可信道路包放在库目录下的独立子目录内。manifest.json 须包含唯一 ID、标定、碰撞网格、几何面元和文件哈希。",
        "",
      ],
    }[$("format").value];
    $("spec").textContent = spec;
    $("command").textContent = command ? "python " + command : "";
    $("command").hidden = $("copy").hidden = !command;
    $("copy").innerHTML = icon("copy") + "复制命令";
  };
  $("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText($("command").textContent);
      $("copy").textContent = "已复制";
    } catch {
      $("copy").textContent = "请手动复制上方命令";
    }
  };
  $("refresh").onclick = () => location.reload();
  RW.setupExperiments(() => current, historyRows);
  function historyRows(items) {
    $("history").replaceChildren();
    for (const item of items) {
      const w = worlds.find((entry) => entry.id === item.world && entry.version === item.version);
      if (!w) continue;
      const a = text("a", "");
      a.href = url("/replay.html", w, { run: item.id, view: "world" });
      a.dataset.run = item.id;
      const title = text("div", "");
      title.append(text("b", item.name), text("small", friendly(w) + " · " + item.id.slice(0, 8)));
      a.append(title);
      const scan = item.kind === "scan";
      const cases = scan
        ? [
            ["正常接收", item.triggers.delivered],
            ["屏蔽扫描", item.triggers.withheld],
          ]
        : [
            ["正常接近", item.triggers.approach],
            ["提前制动", item.triggers.early_brake],
          ];
      for (const [label, value] of cases) {
        const state = text("div", "");
        const event = scan ? "接触" : "触发";
        state.append(
          text("small", label),
          text("span", value == null ? item.inputs.duration_s + " s 内未" + event : value.toFixed(2) + " s " + event),
        );
        a.append(state);
      }
      a.insertAdjacentHTML("beforeend", icon("arrow"));
      $("history").append(a);
    }
    $("recent").hidden = !$("history").children.length;
  }
  let imported;
  $("reproduce").onclick = () => $("verify").showModal();
  $("open-report").onclick = () => $("report-file").click();
  $("report-file").onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    $("repeat-result").replaceChildren();
    $("rerun").hidden = true;
    $("open-report").disabled = true;
    imported = null;
    $("import-note").textContent = "正在核对实验记录与世界版本…";
    try {
      imported = await RW.readComparison(file, worlds);
      const { report, world } = imported;
      $("import-note").textContent =
        friendly(world) +
        " · " +
        (imported.spec
          ? imported.spec.title + " · 5 组 × 3 s"
          : (report.name || "旁车切入") + " · " + report.inputs.duration_s + " s");
      $("rerun").hidden = false;
    } catch (error) {
      $("import-note").textContent = error.message;
    } finally {
      $("open-report").disabled = false;
    }
  };
  $("rerun").onclick = async () => {
    $("open-report").disabled = $("rerun").disabled = true;
    $("repeat-result").textContent = imported.spec
      ? "正在运行五组输入检查…"
      : imported.report.kind === "scan"
        ? "正在运行四组扫描对照…"
        : "正在运行两组驾驶策略…";
    try {
      if (imported.spec) {
        await RW.repeatProbe($("repeat-result"), imported);
        $("rerun").hidden = true;
        return;
      }
      const result = await RW.repeat(imported.report, imported.world);
      RW.describeRepeat($("repeat-result"), result, imported.world);
      $("rerun").hidden = true;
      json("/api/worlds")
        .then((data) => historyRows(data.recent))
        .catch(() => {});
    } catch (error) {
      $("repeat-result").textContent = error.message;
    } finally {
      $("open-report").disabled = $("rerun").disabled = false;
    }
  };
  addEventListener("pageshow", (e) => {
    if (e.persisted) location.reload();
  });
  json("/api/worlds")
    .then((data) => {
      worlds = data.worlds;
      $("futures").hidden = !data.futures;
      for (const w of data.worlds) {
        w.traffic = data.traffic === true;
        w.benchmarks = data.benchmarks === true;
      }
      const canBuild = ["session", "library"].includes(data.build_mode);
      $("build-entry").hidden = !canBuild;
      $("make-scene").hidden = $("capture-entry").hidden = !data.reconstruction;
      $("cli-options").open = !canBuild;
      historyRows(data.recent || []);
      $("connection").textContent = "本地工作区";
      for (const e of data.errors)
        $("problems")
          .querySelector("ul")
          .append(text("li", e.directory + " · " + e.error));
      $("problems").hidden = !data.errors.length;
      let chosen;
      try {
        chosen = localStorage.getItem(selectedKey);
      } catch {}
      const direct = worlds.find(
        (w) => w.id === RW.params.get("world") && (!RW.params.has("version") || w.version === RW.params.get("version")),
      );
      const active =
        direct || worlds.find((w) => w.available && w.id === chosen) ||
        worlds.find((w) => w.available && w.district) || RW.onePerRoad(worlds,null,{preferFusion:true}).find((w) => w.available) || worlds[0];
      if (!active) {
        $("world-title").textContent = "接入第一个世界";
        $("error").textContent = canBuild
          ? "试着设计一条弯道，或用自己的米制点云重建路面。"
          : "从本机接入已构建的道路包。可用 ./studio.sh --sample 体验两条内置道路。";
        $("kind").textContent = "本地世界库";
        $("error").hidden = false;
        $("count").textContent = "0";
        $("open-empty").hidden = false;
        $("open-empty").onclick = () => $("add").click();
        return;
      }
      preferred = active;
      list();
    })
    .catch((e) => {
      $("connection").textContent = "连接未就绪";
      $("world-title").textContent = "世界库暂不可用";
      $("error").hidden = false;
      $("error").textContent = e.message;
    });
})();
