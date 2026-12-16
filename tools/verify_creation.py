"""Build an original road and reimport its metric input through Studio.

Use an isolated local --lab or session-only catalog. Adds two temporary
worlds, never requests persistent storage, and compares entire trajectories.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from zipfile import ZipFile
from playwright.sync_api import sync_playwright, expect


def inspect(archive, world):
    with ZipFile(archive) as z:
        key = world["id"] + "/"
        manifest = z.read(key + "manifest.json")
        assert sha256(manifest).hexdigest() == world["version"]
        doc = json.loads(manifest)
        for name, h in doc["derived_sha256"].items():
            assert sha256(z.read(key + name)).hexdigest() == h
        return doc


def check(browser, origin, out, device, width, height, source):
    context = browser.new_context(
        viewport=dict(width=width, height=height), is_mobile=width <= 500, has_touch=width <= 500
    )
    p = context.new_page()
    p.set_default_timeout(22000)
    errors = []
    states = {}
    attempts = []
    p.on("pageerror", lambda err: errors.append(str(err)))
    p.on(
        "console",
        lambda m: errors.append(m.text[:480])
        if m.type == "error" and not m.text.startswith("Failed to load resource")
        else None,
    )

    def response(r):
        path = urlsplit(r.url).path
        if path == "/api/builds" and r.request.method == "POST":
            attempts.append(r.status)
        if r.status >= 400 and not (r.status == 400 and path == "/api/builds"):
            errors.append((r.status, path))

    p.on("response", response)

    def shot(name):
        p.evaluate("document.fonts.ready")
        p.wait_for_timeout(250)
        shape = p.evaluate("""()=>({width:document.documentElement.scrollWidth,
            controls:[...document.querySelectorAll('button,#metrics,.names,.bar,.viewport,.links,#created-title,.tools')].filter(e=>e.offsetWidth&&e.scrollWidth>e.clientWidth+3).map(e=>e.id||e.className),
            page:document.documentElement.scrollHeight})""")
        file = out / f"{device}-{name}.png"
        p.screenshot(path=file, full_page=True, timeout=50000)
        states[name] = dict(shape=shape, sha256=sha256(file.read_bytes()).hexdigest())
        print(device, name, shape, flush=True)
        assert shape["width"] <= width and not shape["controls"], shape

    loc = p.locator

    def click(selector):
        loc(selector).click()

    def download(selector, name):
        with p.expect_download() as event:
            click(selector)
        path = out / name
        event.value.save_as(path)
        return path

    def ready():
        expect(loc("#join")).to_be_enabled()
        expect(loc("#viewport canvas")).to_be_visible()
        expect(loc("#problem")).to_be_hidden()
        expect(loc("#spawn")).to_be_visible()
        expect(loc("#start-camera")).to_be_visible()

    def catalog():
        return context.request.get(origin + "/api/worlds").json()

    try:
        p.goto(origin + "/index.html")
        before = catalog()
        assert before["build_mode"] in ("library", "session")
        click("#add")
        expect(loc("#build-entry")).to_be_visible()
        shot("entry")
        click("#build-entry a:" + ("last-child" if source else "first-child"))
        p.wait_for_url("**/create.html*")
        if source:
            expect(loc("#choose")).to_be_visible()
            shot("import")
            click("#guide")
            shot("format")
            click("#close-help")
            loc("#cloud").set_input_files(
                {"name": "incomplete.npz", "mimeType": "application/octet-stream", "buffer": b"incomplete"}
            )
            assert not attempts
            click("#preview")
            expect(loc("#problem")).to_contain_text("无法读取 NPZ")
            assert attempts == [400]
            shot("bad")
            loc("#cloud").set_input_files(source)
            loc('[name="kind"]').select_option("synthetic")
            click("#preview")
            ready()
            shot("reconstructed")
        else:
            ready()
            shot("first")
            click("#start-camera")
            expect(loc("#camera-full")).to_be_visible()
            shot("camera")
            p.keyboard.press("Escape")
            click('[data-layer="mesh"]')
            expect(loc('[data-layer="mesh"]')).to_have_attribute("aria-pressed", "true")
            shot("contact")
            click('[data-layer="surfels"]')
            expect(loc('[data-layer="surfels"]')).to_have_attribute("aria-pressed", "true")
            click("#near")
            shot("near")
            click("#home")
            click('[data-layer="survey"]')
            # Coalesce continuous edits and avoid assigning an old response.
            loc('[name="length_m"]').evaluate(
                """el=>{for(const n of [150,90,132,80]){el.value=n;el.dispatchEvent(new Event("input",{bubbles:true}))}}"""
            )
            ready()
            expect(loc("#limit")).to_contain_text("可能提前")
            expect(loc("#limit")).to_be_in_viewport()
            shot("short")
            click("#defaults")
            ready()
            expect(loc("#limit")).not_to_contain_text("可能提前")
            download("#sample", "design.npz")
        assert len(catalog()["worlds"]) == len(before["worlds"])
        ident = loc('[name="id"]').input_value()
        if loc("#persist").is_visible():
            expect(loc("#persist")).not_to_be_checked()
        bundle = download("#export-world", device + "-world.zip")
        click("#join")
        expect(loc("#result")).to_be_visible(timeout=60000)
        shot("created")
        created = catalog()
        assert len(created["worlds"]) == len(before["worlds"]) + 1
        world = next(w for w in created["worlds"] if w["id"] == ident)
        assert world["synthetic"] and world["available"]
        manifest = inspect(bundle, world)
        receipt = json.loads(download("#download", device + "-build.json").read_bytes())
        assert receipt["version"] == world["version"]
        assert receipt["inputs"]["sha256"] == sha256((out / "design.npz").read_bytes()).hexdigest()
        assert bundle.read_bytes() == download("#export-world", device + "-joined.zip").read_bytes()
        click("#edit")
        p.wait_for_url("**/scenario-editor/?**")
        expect(loc("#run")).to_be_enabled()
        shot("arrange")
        click("#run")
        p.wait_for_url("**/replay.html?**")
        expect(loc("#hero")).to_have_attribute("data-case", "approach")
        expect(loc("#viewport canvas")).to_be_visible()
        shot("drive")
        run = parse_qs(urlsplit(p.url).query)["run"][0]
        report = context.request.get(origin + "/api/comparisons/" + run + "?world=" + ident).json()
        assert report["version"] == world["version"] and report["gap_basis"] == "route_centers"
        (out / (device + "-comparison.json")).write_text(json.dumps(report, allow_nan=False))
        times = lambda key: [
            e["time_s"] for e in report["runs"][key]["events"] if e["type"] == "cutin_trigger"
        ]
        assert times("approach") and not times("early_brake")
        assert not errors, errors
        return dict(
            id=ident,
            version=world["version"],
            state=states,
            derived=manifest["derived_sha256"],
            trigger_s=times("approach")[0],
            errors=errors,
            build_statuses=attempts,
        )
    except Exception:
        p.screenshot(path=out / (device + "-failure.png"), full_page=True)
        print(errors, attempts, p.url, flush=True)
        raise
    finally:
        context.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8930")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if urlsplit(args.url).hostname != "127.0.0.1":
        parser.error("use an isolated local studio")
    args.out.mkdir(parents=True, exist_ok=False)
    with sync_playwright() as p:
        b = p.chromium.launch(
            channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        )
        try:
            original = check(b, args.url.rstrip("/"), args.out, "design", 1440, 900, None)
            second = check(b, args.url.rstrip("/"), args.out, "import", 390, 844, args.out / "design.npz")
        finally:
            b.close()
    assert original["derived"] == second["derived"] and original["version"] != second["version"]
    a, b = (json.loads((args.out / f"{name}-comparison.json").read_bytes()) for name in ("design", "import"))
    assert a["runs"] == b["runs"] and a["inputs"] == b["inputs"]
    (args.out / "summary.json").write_text(
        json.dumps(dict(design=original, reimport=second, identical_runs=True), indent=2)
    )
    print("Two independently registered worlds, identical geometry and both full policy traces.", flush=True)


if __name__ == "__main__":
    main()
