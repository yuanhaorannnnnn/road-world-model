import { domains } from "./fit-data.mjs";

// Keep choices in the same order on the build result and on archived views.
export function scoreDomain(host, change, initial = "static") {
  host.replaceChildren();
  host.setAttribute("role", "group");
  host.setAttribute("aria-label", "比较哪些静态像素");
  const set = (key) => {
    for (const b of host.children) b.setAttribute("aria-pressed", String(b.dataset.domain === key));
    change(key);
  };
  for (const [key, name] of Object.entries(domains)) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = name;
    b.dataset.domain = key;
    b.onclick = () => set(key);
    host.append(b);
  }
  set(initial);
}
