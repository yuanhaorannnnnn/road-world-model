// Native-colour crops at a *shared* screen coordinate. They use the original
// branch bitmaps, never the tinted composite or the label map of a third run.
RW.pairLens = function (screen, names, labels) {
  const { text } = RW,
    room = screen.parentElement;
  const marker = text("div", "", "lens-marker");
  marker.hidden = true;
  screen.append(marker);
  const sides = names.map((name, i) => {
    const panel = text("figure", "", "lens");
    const head = text("figcaption", ""),
      title = text("b", name),
      value = text("span", "原色局部");
    const photo = text("canvas", "");
    photo.setAttribute("aria-label", name + " · 同一局部原色");
    photo.width = 480;
    photo.height = 300;
    head.append(title, value);
    panel.append(photo, head);
    panel.hidden = true;
    panel.dataset.side = i;
    room.append(panel);
    return { panel, photo, value };
  });
  let record, focus, placed, origin, extent;
  function clear() {
    for (const side of sides) side.panel.hidden = true;
    marker.hidden = true;
    record = placed = focus = null;
    screen.style.transform = "";
  }
  function draw(x, y, active = false) {
    if (!record) return false;
    focus = [x, y, active];
    if (!placed) return false;
    const {
      info: { width, height },
      images,
      masks,
    } = record;
    const sw = Math.min(width, Math.ceil(active ? width * 0.115 : extent));
    const sh = Math.min(height, Math.round(sw * 0.625));
    const x0 = Math.max(0, Math.min(width - sw, Math.floor(x - sw * 0.5)));
    const y0 = Math.max(0, Math.min(height - sh, Math.floor(y - sh * 0.5)));
    marker.hidden = !active;
    if (active) {
      marker.style.left = (100 * (x + 0.5)) / width + "%";
      marker.style.top = (100 * (y + 0.5)) / height + "%";
    }
    sides.forEach(({ photo, value }, i) => {
      const ctx = photo.getContext("2d", { alpha: false });
      ctx.drawImage(images[i], x0, y0, sw, sh, 0, 0, photo.width, photo.height);
      value.textContent = active ? labels[masks[i][y * width + x]] : "原色局部";
      if (!active) return;
      ctx.beginPath();
      ctx.arc(((x + 0.5 - x0) / sw) * photo.width, ((y + 0.5 - y0) / sh) * photo.height, 10, 0, 2 * Math.PI);
      ctx.lineWidth = 6;
      ctx.strokeStyle = "#152233";
      ctx.stroke();
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#fff";
      ctx.stroke();
    });
    return true;
  }
  function place(item, w, h) {
    const W = room.clientWidth,
      H = room.clientHeight;
    const side = (W - w) * 0.5,
      lower = H - h;
    const beside = side >= 156 && H >= 210;
    const below = !beside && lower >= 132 && W >= 290;
    placed = beside || below;
    const wide = beside ? Math.min(side - 32, 258) : Math.min(W * 0.5 - 20, (lower - 44) * 1.6, 255);
    screen.style.transform = below ? "translateY(-" + (wide * 0.625 + 40) * 0.5 + "px)" : "";
    sides.forEach(({ panel, value }, i) => {
      panel.hidden = !placed;
      if (!placed) return;
      panel.style.width = wide + "px";
      const cx = beside ? (i ? W - side * 0.5 : side * 0.5) : W / 2 + (i ? 1 : -1) * (wide * 0.5 + 6);
      panel.style.left = cx + "px";
      panel.style.top = (beside ? H * 0.5 : (H + h) * 0.5 + 8) + "px";
      if (!focus?.[2]) value.textContent = "原色局部";
    });
    if (record !== item) {
      const { width, height } = item.info;
      record = item;
      // Centre the initial unmodified crops on the two simulated ego masks.
      let left = width,
        top = height,
        right = -1,
        bottom = -1;
      const [a, b] = item.masks;
      for (let j = 0; j < a.length; j++)
        if (a[j] === 2 || b[j] === 2) {
          const x = j % width,
            y = Math.floor(j / width);
          left = Math.min(left, x);
          top = Math.min(top, y);
          right = Math.max(right, x);
          bottom = Math.max(bottom, y);
        }
      focus = origin = [Math.floor((right + left) / 2), Math.floor((bottom + top) / 2)];
      extent = Math.max(width * 0.245, 1.22 * (right - left + 1), 1.22 * 1.6 * (bottom - top + 1));
    }
    if (placed) draw(...focus);
    else marker.hidden = true;
  }
  function reset() {
    if (record && focus?.[2]) draw(...origin);
  }
  return { clear, place, draw, reset };
};
