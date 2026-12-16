// The instant plan is a scale drawing of the authored horizontal arc. It never
// supplies geometry to the simulator or substitutes for a completed 3D build.
(() => {
  const { byId: $, text } = RW;

  RW.planView = (plan) => {
    const { length_m: length, width_m: width, turn_deg: turn, grade_pct: grade } = plan.design;
    const radians = (turn * Math.PI) / 180;
    const k = radians / length;
    const span = k === 0 ? length : (2 * Math.sin(radians / 2)) / k;
    const rise = k === 0 ? 0 : (2 * Math.sin(radians / 4) ** 2) / k;
    const scale = Math.min(268 / (span + width), 100 / (Math.abs(rise) + width));
    const point = (s) => {
      const u = s - length / 2,
        a = k * u;
      const x = k === 0 ? u : Math.sin(a) / k;
      const y = k === 0 ? 0 : (2 * Math.sin(a / 2) ** 2) / k;
      return [150 + x * scale, 63 - (y - rise / 2) * scale];
    };
    const path = Array.from(
      { length: 49 },
      (_, i) =>
        (i ? "L" : "M") +
        point((length * i) / 48)
          .map((n) => n.toFixed(2))
          .join(" "),
    ).join(" ");
    $("road-plan").setAttribute("d", path);
    $("road-plan").setAttribute("stroke-width", width * scale);
    $("medial").setAttribute("d", path);
    const [x, y] = point(plan.spawn_m);
    $("origin").setAttribute("cx", x);
    $("origin").setAttribute("cy", y);
    $("profile").textContent = [
      length + " m × " + width + " m",
      turn ? (turn > 0 ? "左转 " : "右转 ") + Math.abs(turn) + "°" : "直行",
      "纵坡 " + (grade > 0 ? "+" : "") + grade + "%",
    ].join(" · ");
    $("blueprint").hidden = false;
  };

  RW.designSelector = (config, catalog, reset) => {
    const seed = $("settings").elements.namedItem("seed");
    const items = config.scenery || {};
    const options = Object.entries(items);
    let style = options[0]?.[0] || "survey";
    const choices = new Map();
    const set = (key) => {
      style = key;
      for (const [value, button] of choices) button.setAttribute("aria-pressed", String(key === value));
      seed.disabled = $("seed-control").hidden = key === "survey";
    };
    $("habitat").hidden = !options.length;
    for (const [value, label] of [...options, ["survey", "仅道路"]]) {
      const button = text("button");
      button.type = "button";
      button.dataset.style = value;
      const image = text("img");
      image.alt = "";
      image.src = "/scenery/" + encodeURIComponent(value) + ".webp";
      button.append(image, text("span", label));
      button.onclick = () => {
        if (style === value) return;
        set(value);
        reset();
      };
      choices.set(value, button);
      $("styles").append(button);
    }
    $("shuffle").onclick = () => {
      const draw = crypto.getRandomValues(new Uint32Array(1))[0];
      seed.value = ((seed.valueAsNumber || 0) + 1 + (draw % 999999)) % 1000000;
      reset();
    };
    let recipe;
    if (RW.params.get("source") === "design" && RW.params.has("world")) {
      const origin = catalog.worlds.find((w) => w.id === RW.params.get("world"));
      recipe = origin?.scenery;
      if (!origin || !origin.available || RW.params.get("version") !== origin.version)
        throw Error("原世界已更新或不可用。请在世界库重新选择。");
      if (!recipe?.design || !Object.hasOwn(items, recipe.style) || !Number.isFinite(recipe.spawn_m))
        throw Error("原世界没有完整的道路设计记录。请从世界库新建道路。");
      seed.value = recipe.seed;
      style = recipe.style;
      const source = $("based-on");
      source.querySelector("span").textContent = "复制自 " + RW.friendly(origin);
      source.href = RW.url("/preview/", origin);
      source.hidden = false;
    }
    set(style);
    return {
      recipe,
      get scene() {
        return style !== "survey";
      },
      get name() {
        return items[style] || "弯道试验";
      },
      get options() {
        return { style, seed: seed.valueAsNumber };
      },
    };
  };
})();
