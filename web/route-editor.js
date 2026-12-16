import { routed, routeBlock, routeMode, mark } from "./traffic-model.mjs";
import { requestAlignment, checkedPreview, acceptPreview, plot } from "./route-preview.mjs";
const { byId: $ } = RW;
const text = (id, value) => ($(id).textContent = value);
const meters = (n) => n.toFixed(2) + " m";
const degrees = (n, signed = false) =>
  (signed && n >= 0.005 ? "+" : "") + (Math.abs(n) < 0.005 ? 0 : n).toFixed(2) + "°";

export function routePanel(actor, available) {
  $("route-controls").hidden = !routeMode(actor.behavior);
  const block = routeBlock(actor, available),
    active = routed(actor);
  $("route-preview").disabled = !!block;
  $("route-clear").hidden = !active;
  $("route-note").hidden = !block && !active;
  $("route-controls").classList.toggle("following", active);
  text("route-mode", active ? "沿参考轨迹" : "沿起始方向");
  text("route-action", block ? "跟路不可用" : active ? "查看路径" : "校准与跟路");
  text("route-note", block || (active ? "起点已锁定。解除跟路后可调整位置，已校准的方向保留。" : ""));
}

function render(checked) {
  const { alignment: a, geometry: g } = checked;
  const p = plot(checked);
  $("route-ref").setAttribute("points", p.reference);
  $("route-offset").setAttribute("points", p.offset);
  $("route-origin").setAttribute("transform", `translate(${p.x}, ${p.y})`);
  $("route-before").setAttribute("transform", `rotate(${p.turn})`);
  text("route-span", "前方 " + meters(g.span_m));
  text("route-delta", degrees(p.turn, true));
  text(
    "route-offset-m",
    Math.abs(a.offset_m) < 0.005 ? "在线上" : (a.offset_m > 0 ? "左 " : "右 ") + meters(Math.abs(a.offset_m)),
  );
  text("route-station", meters(a.station_m));
  text(
    "route-point",
    `起点不动，X ${meters(a.before.x_m)}，Y ${meters(a.before.y_m)}。车头从 ${degrees((a.before.yaw_rad * 180) / Math.PI)} 调至 ${degrees((a.after.yaw_rad * 180) / Math.PI)}。`,
  );
  $("route-apply").disabled =
    !g.span_m || (routed(checked.before.actors.find((x) => x.id === checked.id)) && Math.abs(a.delta_yaw_rad) < 1e-12);
  $("route-once").textContent = routed(checked.before.actors.find((x) => x.id === checked.id))
    ? "改为仅校准方向"
    : "仅校准方向";
  $("route-result").hidden = false;
}

export function routeEditor({ doc, current, world, available, stop, align, edit, change }) {
  const modal = $("route-dialog");
  let pending, candidate;
  function fail(e) {
    $("route-error").hidden = false;
    text("route-error", e.message);
  }
  const close = () => {
    pending?.abort();
    pending = null;
    candidate = null;
  };
  modal.onclose = close;
  $("route-preview").onclick = async () => {
    stop();
    close();
    const original = doc(),
      actor = current(),
      request = (pending = new AbortController());
    $("route-error").hidden = true;
    $("route-result").hidden = true;
    text("route-about", actor.name + " · 正在核对起点…");
    modal.showModal();
    try {
      const result = await align(requestAlignment(original, actor.id, available), request.signal);
      if (pending !== request || !modal.open) return;
      candidate = checkedPreview(original, actor.id, world, result);
      render(candidate);
      text("route-about", actor.name + " · 按道路参考轨迹的切线对齐车头");
    } catch (e) {
      if (pending !== request || request.signal.aborted) return;
      text("route-about", actor.name + " · 保留原草稿");
      fail(e);
    }
  };
  $("route-cancel").onclick = () => modal.close();
  const apply = (follow) => {
    try {
      const id = current().id;
      const next = acceptPreview(doc(), id, candidate, follow);
      modal.close();
      change(next, id, 0);
    } catch (e) {
      fail(e);
    }
  };
  $("route-once").onclick = () => apply(false);
  $("route-apply").onclick = () => apply(true);
  $("route-clear").onclick = () =>
    edit((_, a) => {
      delete a.path;
      mark(a);
    }, 0);
}
