// Only the RGB backdrop changes. The editor's ground probe, paths and
// vehicle handles remain in the same coordinate frame in either mode.
export function environmentToggle(viewer, warn) {
  const button = RW.byId("environment");
  button.hidden = false;
  let shown = false;
  async function switchLayer() {
    if (button.disabled) return;
    button.disabled = true;
    button.setAttribute("aria-busy", "true");
    try {
      await viewer.layer(shown ? "survey" : "scenery");
      shown = !shown;
      button.setAttribute("aria-pressed", String(shown));
      button.title = shown ? "隐藏合成环境，查看原始几何" : "显示合成环境";
    } catch (error) {
      if (error.name !== "AbortError") warn("环境切换失败。" + error.message);
    } finally {
      button.disabled = false;
      button.removeAttribute("aria-busy");
    }
  }
  button.onclick = switchLayer;
  void switchLayer();
}
