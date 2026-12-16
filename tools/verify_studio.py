"""Exercise the sample world's complete browser flow against a temporary local studio.

Start ./studio.sh --lab --port 8930 (or --sample for the two fast fixtures).
This test runs comparisons and uses an ephemeral browser profile. It does
not modify operator road packages.
"""

import argparse
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile
from urllib.parse import urlsplit, parse_qs

from playwright.sync_api import sync_playwright, expect


def check_marking(page, output, device, shot):
    """Use actual pointer events at native camera coordinates of synthetic paint."""
    locate = page.locator
    run = parse_qs(urlsplit(page.url).query)["run"][0]
    origin = page.url.split("/replay.html")[0]
    trial = page.request.get(origin + "/api/comparisons/" + run + "?world=arc-bay").json()
    left = trial["inputs"]["offset_m"] > 0
    edge = "ego_left" if left else "ego_right"
    page.goto(origin + "/index.html")
    locate('.world-card[data-id="arc-bay"]').click()
    locate("#details").click()
    locate("#marking").click()
    expect(locate("#frame-key")).to_have_text("axis-9")
    locate("#edge").select_option(edge)

    def mark(frame, x, y):
        locate(f'[data-frame="{frame}"]').click()
        expect(locate("#frame-key")).to_have_text(frame)
        expect(locate("#busy")).to_be_hidden()
        view = locate("#image")
        view.scroll_into_view_if_needed()
        box = view.bounding_box()
        scale = min(box["width"] / 640, box["height"] / 400)
        # Native pinhole pixel indices refer to centres.
        at = dict(
            x=box["width"] * 0.5 + (x + 0.5 - 320) * scale, y=box["height"] * 0.5 + (y + 0.5 - 200) * scale
        )
        if device == "mobile":
            view.tap(position=at)
        else:
            view.click(position=at)
        expect(locate("#adjust")).to_be_visible()
        assert abs(float(locate("#u").input_value()) - x) * scale <= 2
        assert abs(float(locate("#v").input_value()) - y) * scale <= 2

    mark("axis-9", 258 if left else 382, 269)
    mark("axis-37", 290.5 if left else 349.5, 233)
    mark("offset-37", 320 if left else 437, 281.5)
    mark("offset-37", 320 if left else 398.5, 254.5)
    locate("#undo").click()
    expect(locate("#points button")).to_have_count(1)
    locate("#redo").click()
    expect(locate("#points button")).to_have_count(2)
    with page.expect_download() as raw:
        locate("#marks-save").click()
    raw.value.save_as(output / f"{device}-marks.json")
    shot("native-pixels")
    locate("#run").select_option(run)
    locate("#calculate").click()
    expect(locate("#score-count")).to_contain_text("2 个可比点")
    expect(locate("#hits .hit")).to_have_count(1)
    locate('[data-condition="left"]').click()
    expect(locate("#shift-tag")).to_contain_text("左移")
    shot("marks-shifted")
    with page.expect_download() as saved:
        locate("#download").click()
    saved.value.save_as(output / f"{device}-marks-preview.json")
    doc = json.loads(saved.value.path().read_bytes())
    assert doc["trial"] == trial and doc["alignment"]["relative_control"] == "both_increased"
    assert doc["marks"] == json.loads(raw.value.path().read_bytes())
    assert doc["marks"]["fit"].keys().isdisjoint(doc["marks"]["check"])


def check_policy(page, device, output, shot):
    """Exercise only trusted probes. Imported HTML is never rendered."""
    locate = page.locator
    filename = output / f"{device}-policy.html"
    probe = "image" if device == "desktop" else "scan"
    locate("#scan").click()
    shot("experiment")
    locate('[data-study="inputs"]').click()
    locate(f'[name=probe][value="{probe}"]').check()
    shot("probe")
    locate("#run-inputs").click()
    if device == "mobile":
        # Closing the dialog must not lose a completed experiment.
        locate("#scan-setup .close").click()
    area = "#probe-result" if device == "mobile" else "#scan-status"
    download = locate(area + " [download]")
    expect(download).to_be_visible(timeout=120000)
    expect(locate(area)).to_contain_text("已完成")
    with page.expect_download() as offline:
        download.click()
    offline.value.save_as(filename)
    shot("probe-ready")
    with page.expect_popup() as popup:
        locate(area + " [target=_blank]").click()
    view = popup.value
    try:
        expect(view.locator("#headline")).to_have_attribute("data-outcome", "feedback_seen")
        expect(view.locator("#repeat")).to_contain_text("复跑一致")
        expect(view.locator("[data-case][aria-pressed=true]")).to_have_attribute(
            "data-case", "black" if probe == "image" else "withheld"
        )
        view.locator("[data-event=first_pose_s]").click()
        expect(view.locator("#focus-detail")).to_contain_text("随后")
        view.locator("[data-case=both]").click()
        view.locator("[data-source=given]").click()
        expect(view.locator("#moment")).to_contain_text("黑图")
        assert view.evaluate("document.documentElement.scrollWidth <= innerWidth")
        view.screenshot(path=output / f"{device}-input-report.png", full_page=True)
    finally:
        view.close()
    if device == "desktop":
        locate("#scan-setup .close").click()
    locate("#reproduce").click()
    locate("#report-file").set_input_files(str(filename))
    expect(locate("#rerun")).to_be_visible()
    locate("#rerun").click()
    expect(locate("#repeat-result h3")).to_have_text("五组记录完全一致", timeout=120000)
    shot("probe-repeat")
    locate("#verify .close").click()
    return sha256(filename.read_bytes()).hexdigest()


def check_study(page, output, device, rows, shot):
    """Check both recorded passes and the exact embedded, downloadable ZIP."""
    find = page.locator
    find("#study-export").click()
    find("#study-four").check()
    shot("study-options")
    find("#study-run").click()
    expect(find("#study-preview")).to_be_visible(timeout=120000)
    view = page.frame_locator("#study-host iframe")
    expect(view.locator("#viewport[data-ready=yes]")).to_be_visible(timeout=20000)
    expect(view.locator("#space canvas")).to_have_count(1)
    expect(view.locator("#matrix td")).to_have_count(4 * len(rows))
    expect(find("#study-repeat")).to_contain_text(f"已核对 {len(rows)} 份原摘要")
    shot("study")
    with page.expect_download() as download:
        find("#study-save").click()
    target = output / f"{device}-study.html"
    download.value.save_as(target)
    page_data = target.read_bytes()
    start = page_data.index(b'data-sha256="') + len(b'data-sha256="')
    raw = b64decode(page_data[start + 66 : page_data.index(b"</script>", start)], validate=True)
    assert sha256(raw).hexdigest().encode() == page_data[start : start + 64]
    with page.expect_download() as bundle:
        view.locator("#save-all").click()
    assert bundle.value.path().read_bytes() == raw
    with ZipFile(BytesIO(raw)) as z:
        study = json.loads(z.read("study.json"))
        assert study["schema"] == "roadworld.study.v1" and len(study["columns"]) == 4
        assert all(sha256(z.read(k)).hexdigest() == v for k, v in study["sha256"].items())
        for col in range(4):
            assert z.read(f"c{col}-run-1.json") == z.read(f"c{col}-run-2.json")
        initial = json.loads(z.read("c0-run-1.json"))
        assert {w["id"]: w["result"] for w in initial["worlds"]} == rows
        index = next(i for i, w in enumerate(study["worlds"]) if w["id"] == "blue-curve")
    view.locator(f'#matrix [data-world="{index}"][data-column="0"]').click()
    expect(view.locator("#viewport[data-ready=yes]")).to_be_visible()
    expect(view.locator("#early_brake")).to_be_disabled()
    stop = rows["blue-curve"]["runs"]["approach"]["samples"] - 1
    expect(view.locator("#seek")).to_have_attribute("max", str(stop))
    view.locator("#second").click()
    expect(view.locator("#viewport[data-ready=yes]")).to_be_visible()
    shot("study-stop")
    find("#study-back").click()
    expect(find("#study-host iframe")).to_have_count(0)
    expect(find("#transfer-panel")).to_be_visible()


def check(browser, origin, output, device, width, height):
    context = browser.new_context(
        viewport={"width": width, "height": height},
        has_touch=device == "mobile",
        is_mobile=device == "mobile",
    )
    page = context.new_page()
    page.set_default_timeout(30000)
    errors = []
    expected_interruptions = []
    visits = {}
    page.on("pageerror", lambda error: errors.append(str(error)))

    def inspect_response(response):
        if response.status == 422 and urlsplit(response.url).path == "/api/comparisons":
            expected_interruptions.append(response)
        elif response.status >= 400:
            errors.append(f"{response.status} {response.url}")

    page.on("response", inspect_response)
    page.on(
        "requestfailed",
        lambda request: errors.append(str(request.failure))
        if request.failure and "ERR_ABORTED" not in request.failure
        else None,
    )
    locate = page.locator

    def click(selector):
        locate(selector).click()

    def shot(label):
        page.evaluate("document.fonts.ready")
        page.evaluate("new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done())))")
        dimensions = page.evaluate(
            "[document.documentElement.scrollWidth,document.documentElement.scrollHeight]"
        )
        assert dimensions[0] <= width, (label, dimensions)
        filename = output / f"{device}-{label}.png"
        page.screenshot(path=filename, full_page=True, timeout=50000)
        visits[label] = {
            "viewport": [width, height],
            "page": dimensions,
            "file": filename.name,
            "sha256": sha256(filename.read_bytes()).hexdigest(),
        }

    try:
        page.goto(origin + "/index.html")
        expect(locate('.world-card[data-id="test-range"]')).to_be_visible()
        lab = locate('.world-card[data-id="arc-bay"]')
        if lab.count():
            lab.click()
            expect(locate("#feature-image")).to_be_visible()
            shot("lab")
            click("#evidence")
            expect(locate("#recheck")).to_contain_text("复算一致")
            expect(locate('[data-region="shift"]')).to_have_attribute("aria-pressed", "true")
            shot("pose")
            click('[data-mode="z"]')
            locate("#measured").focus()
            page.keyboard.press("Shift+ArrowRight")
            expect(locate("#divider")).to_have_value("60")
            shot("depth-error")
            with page.expect_download() as saved:
                click("#save")
            check_doc = json.loads(saved.value.path().read_bytes())
            assert check_doc["world"] == "arc-bay" and check_doc["camera_shift"]["left_m"] == 1
            assert len(check_doc["rows"]) == 8
            for group in check_doc["camera_shift"]["stats"]["groups"].values():
                assert group["count"] > 0
                for key in ("rgb_mae", "absrel"):
                    assert group["original"][key] < group["displaced"][key]
            for i in range(1, 8):
                locate("#pose").select_option(str(i))
                expect(locate("#recheck")).to_contain_text("复算一致")
                expect(locate("#sources")).to_contain_text(check_doc["rows"][i]["atlas"]["sha256"])
            click('[data-mode="map"]')
            shot("shift-error")
            click('[data-region="static"]')
            click('[data-mode="reference"]')
            shot("reference")
            click("details summary")
            with page.expect_download() as data:
                click("#save-pose")
            assert (
                sha256(data.value.path().read_bytes()).hexdigest()
                == check_doc["camera_shift"]["samples_sha256"]
            )
            click("[data-depth-check]")
            expect(locate("#z-groups")).to_contain_text("敏感区")
            shot("depth-report")
            with page.expect_download() as z_report:
                click("#z-json")
            with page.expect_download() as z_samples:
                click("#z-values")
            assert (
                json.loads(z_report.value.path().read_bytes())["sample_sha256"]
                == sha256(z_samples.value.path().read_bytes()).hexdigest()
            )
            click(".depth-report .close")
            click("#take-photo")
            expect(locate("#view-canvas")).to_be_visible()
            click("[data-film=sensitivity]")
            shot("support")
            with page.expect_download() as package:
                click("#export-view")
            with ZipFile(package.value.path()) as archive:
                mask = archive.read("support.u8")
                risk = archive.read("sensitivity.u8")
                assert len(risk) == len(mask) and set(risk) <= {0, 1, 2, 3} and any(risk)
                assert all((r > 0) == (m in (6, 7)) for r, m in zip(risk, mask))
            click("#sensor .close")
            click('[data-mode="surfels"]')
            expect(locate('[data-mode="surfels"]')).to_have_attribute("aria-pressed", "true")
            click("#near-view")
            click("#density")
            expect(locate("#density-key")).to_be_visible()
            box = locate("#viewport canvas").bounding_box()
            page.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.6)
            expect(locate("#disc-note")).to_contain_text("命中面元")
            with page.expect_download() as picked:
                click("#save-disc")
            sample = json.loads(picked.value.path().read_bytes())
            assert sample["version"] == check_doc["version"] and sample["hit"]["input_support_count"] >= 2
            assert sample["hit"]["radius_m"] > 0
            shot("surfel")
            click('[data-mode="survey"]')
            click("#walk-in")
            expect(locate("#walk-pick")).to_be_enabled()
            image = locate("#walk-image")
            first = image.get_attribute("data-sha256")
            click('.walk-pad [data-key="a"]')
            expect(locate("#walk-pick")).to_be_enabled()
            assert image.get_attribute("data-sha256") != first
            click("#walk-reset")
            expect(image).to_have_attribute("data-sha256", first)
            locate("#walk-s").evaluate("""el=>{
              for (const v of [1, 9, 5, 12]) {
                 el.value = v;
                 el.dispatchEvent(new Event('input'));
              }
            }""")
            expect(locate("#walk-pick")).to_be_enabled()
            expect(locate("#walk-station")).to_contain_text("12.0 m")
            locked = image.get_attribute("data-sha256")
            assert locked != first
            shot("walk")
            click("#walk-pick")
            click("#ray-anchor")
            expect(locate('[data-film="color"]')).to_have_attribute("aria-pressed", "true")
            for _ in range(7):
                page.keyboard.press("Shift+ArrowRight")
            expect(locate("#measurement")).to_contain_text("两点直距")
            with page.expect_download() as view:
                click("#export-view")
            view.value.save_as(output / f"{device}-view.zip")
            with ZipFile(view.value.path()) as archive:
                assert sha256(archive.read("color.jpg")).hexdigest() == locked
                view_hash = sha256(archive.read("view.json")).hexdigest()
            click("#open-observation")
            expect(locate("#obs-save")).to_be_enabled()
            shot("observation")
            click('[data-look="camera"]')
            expect(locate("#obs-distance")).not_to_have_text("—")
            with page.expect_download() as observation:
                click("#obs-save")
            observation.value.save_as(output / f"{device}-observation.ply")
            with observation.value.path().open("rb") as stream:
                assert view_hash.encode() in stream.read(2048)
            with page.expect_download() as selected:
                click("#obs-receipt")
            from_cloud = json.loads(selected.value.path().read_bytes())
            click('[data-ink="surface"]')
            expect(locate("#obs-glb")).to_be_enabled(timeout=30000)
            shot("visible-surface")
            click("#obs-normal")
            expect(locate("#obs-normal")).to_have_attribute("aria-pressed", "true")
            with page.expect_download() as surface:
                click("#obs-glb")
            surface.value.save_as(output / f"{device}-surface.glb")
            with surface.value.path().open("rb") as stream:
                header = stream.read(4096)
                assert header.startswith(b"glTF") and view_hash.encode() in header
            click('[data-ink="overlap"]')
            expect(locate("#ov-result")).to_be_visible(timeout=45000)
            shot("overlap")
            with page.expect_download() as pair:
                click("#ov-export")
            pair.value.save_as(output / f"{device}-overlap.zip")
            with ZipFile(pair.value.path()) as archive:
                report = json.loads(archive.read("overlap.json"))
                assert report["a_sha256"] == view_hash
                assert report["ab"]["shared"] > 0 and report["ba"]["shared"] > 0
            # Changing the displayed depth hypothesis must leave the ruler,
            # observation and original pixel receipt unchanged.
            click('[data-ink="returns"]')
            expect(locate("#return-export")).to_be_enabled(timeout=45000)
            expect(locate("#obs-receipt")).to_be_hidden()
            shot("original-returns")
            click("#return-alt")
            expect(locate("#ret-mode")).to_have_text("替代深度")
            shot("alternate-depth")
            with page.expect_download() as returns:
                click("#return-export")
            returns.value.save_as(output / f"{device}-returns.zip")
            with ZipFile(returns.value.path()) as archive:
                result = json.loads(archive.read("comparison.json"))
                assert result["view_json_sha256"] == view_hash
                assert archive.read("view.zip") == view.value.path().read_bytes()
                assert 0 < result["changed"] <= result["matched"] <= result["extended"]
            click('[data-ink="rgb"]')
            click("#obs-back")
            click("#locate-ray")
            expect(locate("#pixel-inspection")).to_be_visible()
            shot("rays")
            with page.expect_download() as measurement:
                click("#save-ray")
            measurement.value.save_as(output / f"{device}-measurement.json")
            value = json.loads(measurement.value.path().read_bytes())
            assert value == from_cloud
            assert value["distance_m"] > 0 and len(value["points"]) == 2
            click("#reopen-image")
            for recorded, selector, msg in (
                ({**value, "distance_m": value["distance_m"] + 1}, "#view-state", "不符"),
                (value, "#saved-note", "复算一致"),
            ):
                locate("#measurement-file").set_input_files(
                    {
                        "name": "points.json",
                        "mimeType": "application/json",
                        "buffer": json.dumps(recorded).encode(),
                    }
                )
                expect(locate(selector)).to_contain_text(msg)
            click("#sensor .close")
            click("#arrange")
            expect(locate("#npc")).to_be_visible()
            click("#run")
            page.wait_for_url("**/replay.html?**")
            expect(locate("#monitor img")).to_be_visible()
            expect(locate("#egoLabel")).to_be_visible()
            shot("arc-review")
            frozen = locate("#seek").input_value()
            click("[data-do=discs]")
            expect(locate("[data-do=discs]")).to_have_attribute("aria-pressed", "true")
            assert locate("#seek").input_value() == frozen
            shot("arc-discs")
            click("[data-do=discs]")
            expect(locate("[data-do=discs]")).to_have_attribute("aria-pressed", "false")
            click("#monitor")
            expect(locate("#hero")).to_be_visible()
            shot("arc-drive")
            check_marking(page, output, device, shot)
            page.goto(origin + "/index.html")
        click('.world-card[data-id="test-range"]')
        expect(locate("#feature-image")).to_be_visible()
        shot("library")
        policy = check_policy(page, device, output, shot)
        locate("#search").fill("blue-curve")
        expect(locate(".world-card")).to_have_count(1)
        assert "world=blue-curve" in locate("#drive").get_attribute("href")
        locate("#search").fill("missing-world")
        expect(locate("#drive")).to_be_hidden()
        click("#clear")
        assert "world=test-range" in locate("#drive").get_attribute("href")
        click("#details")
        expect(locate("#profile")).to_be_visible()
        click("#profile-rows tr:first-child button")
        expect(locate("#profile-readout")).to_contain_text("34.25 m")
        expect(locate("#profile-rows tr:first-child .missing")).to_be_visible()
        assert "station=34.25" in locate("#profile-walk").get_attribute("href")
        shot("profile")
        with page.expect_download() as profile:
            click("#profile-download")
        profile.value.save_as(output / f"{device}-profile.json")
        snapshot = json.loads(profile.value.path().read_bytes())
        assert snapshot["world"] == "test-range" and snapshot["first_missing"][0] == 137
        click("#info .close")
        click("#edit")
        expect(locate("#npc")).to_be_visible()
        expect(locate('[name="offset_m"]')).to_have_value("-3.5")
        shot("arrange")
        # Send the same proposal to every fixture: the curved road must
        # interrupt a heading-only run, even though it has a usable route.
        history = context.request.get(origin + "/api/worlds").json()["recent"]
        click("#multi")
        click("#transfer-run")
        expect(locate("#transfer-status")).to_contain_text("起点不支持", timeout=60000)
        with page.expect_download() as manifest:
            click("#save-transfer")
        plan = manifest.value.path().read_bytes()
        batch = json.loads(plan)
        assert batch["schema"] == "roadworld.transfer.v1" and batch["maneuver"]["offset_m"] == -3.5
        rows = {entry["id"]: entry["result"] for entry in batch["worlds"]}
        assert all(entry["inputs"] == batch["maneuver"] for entry in rows.values())
        assert rows["test-range"]["outcome"] == "completed"
        assert rows["blue-curve"]["outcome"] == "interrupted"
        assert rows["blue-curve"]["runs"]["approach"]["termination"] != "scenario_complete"
        locate("#transfer-file").set_input_files(
            {"name": "trials.json", "mimeType": "application/json", "buffer": plan}
        )
        expect(locate("#transfer-status")).to_contain_text("已载入清单")
        click("#transfer-run")
        expect(locate("#transfer-status")).to_contain_text(f"复跑一致 {len(rows)}", timeout=60000)
        assert context.request.get(origin + "/api/worlds").json()["recent"] == history
        (output / f"{device}-transfer.json").write_bytes(plan)
        shot("transfer")
        check_study(page, output, device, rows, shot)
        assert context.request.get(origin + "/api/worlds").json()["recent"] == history
        click("#transfer-close")
        click("[data-view=plan]")
        locate("#map").focus()
        page.keyboard.press("ArrowRight")
        page.keyboard.press("Shift+ArrowRight")
        assert abs(float(locate("[name=distance_m]").input_value()) - 20.11) < 1e-7
        click("#save")
        click("#reset")
        click("#files")
        locate("#saved").select_option("0")
        click("#load")
        assert abs(float(locate("[name=distance_m]").input_value()) - 20.11) < 1e-7
        click("#reset")
        locate("[name=offset_m]").fill("3.5")
        click("#run")
        expect(locate("#locate-failure")).to_be_visible()
        click("#locate-failure")
        expect(locate("#status")).to_contain_text("3.55 s")
        shot("interrupted")
        with page.expect_download() as download:
            click("#save-failure")
        saved = download.value.path().read_bytes()
        failed = json.loads(saved)
        assert failed["schema"] == "roadworld.failed_comparison.v1" and failed["failed_case"] == "approach"
        assert failed["runs"]["approach"]["events"][-1]["query_time_s"] == 3.56
        assert len(expected_interruptions) == 1 and failed == expected_interruptions[0].json()
        click("#reset")
        click("#files")
        locate("#import-file").set_input_files(
            {"name": "partial.json", "mimeType": "application/json", "buffer": saved}
        )
        expect(locate("[name=offset_m]")).to_have_value("3.5")
        click("#reset")
        click("#run")
        page.wait_for_url("**/replay.html?**")
        expect(locate("#egoLabel")).to_be_visible()
        expect(locate("#monitor img")).to_be_visible()
        run_id = parse_qs(urlsplit(page.url).query)["run"][0]
        report = context.request.get(origin + "/api/comparisons/" + run_id + "?world=test-range").json()
        runs = report["runs"]
        assert report["gap_basis"] == "projected_centers"
        trigger = next(e["time_s"] for e in runs["approach"]["events"] if e["type"] == "cutin_trigger")
        assert not any(e["type"] == "cutin_trigger" for e in runs["early_brake"]["events"])
        frame = round(trigger / report["dt"])
        expect(locate("#clock")).to_have_text(f"{trigger:05.2f}")
        shot("space")
        click('[data-do="pair"]')
        expect(locate("#pair-picture")).to_have_attribute("data-frame", str(frame), timeout=25000)
        expect(locate("#pair-count")).to_contain_text("归属不同")
        shot("pair-echo")
        with page.expect_download() as matched:
            click("#pair-save")
        pair = output / f"{device}-pair.zip"
        matched.value.save_as(pair)
        with ZipFile(pair) as raw:
            meta = json.loads(raw.read("pair.json"))
            assert meta["world"] == report["world"] and meta["version"] == report["version"]
            assert meta["frame"] == frame and meta["time_s"] == trigger
            assert meta["samples"][0]["ego"] == runs["approach"]["frames"][frame]["ego"]
            assert meta["samples"][1]["ego"] == runs["early_brake"]["frames"][frame]["ego"]
            assert all(sha256(raw.read(k)).hexdigest() == v for k, v in meta["sha256"].items())
            masks = [raw.read(stem + ".u8") for stem in meta["order"]]
            assert sum(x != y for x, y in zip(*masks, strict=True)) == meta["changed_ids"]
        click('[data-pair="wipe"]')
        locate("#pair-divider").focus()
        page.keyboard.press("ArrowRight")
        expect(locate("#pair-divider")).to_have_value("501")
        shot("pair-slide")
        click('[data-pair="mask"]')
        shot("pair-mask")
        click("#pair-events button:first-child")
        expect(locate("#pair-picture")).to_have_attribute("data-frame", "0")
        expect(locate("#pair-count")).to_contain_text("一致")
        click(f'#pair-events [data-index="{frame}"]')
        expect(locate("#pair-picture")).to_have_attribute("data-frame", str(frame))
        page.keyboard.press("Escape")
        expect(locate("#paired")).to_be_hidden()
        click(".modes [data-mode=early_brake]")
        expect(locate("#hero")).to_have_attribute("data-case", "early_brake")
        expect(locate("#clock")).to_have_text(f"{trigger:05.2f}")
        early = runs["early_brake"]["frames"][frame]
        expect(locate("#earlyGap")).to_have_text(f"{early['gap']:.2f} m")
        click('[data-do="play"]')
        expect(locate("#previewTime")).to_be_visible()
        page.wait_for_function("n=>Number(document.querySelector('#seek').value)>n", arg=frame + 25)
        click('[data-do="play"]')
        expect(locate("#previewTime")).to_be_hidden()
        index = int(locate("#seek").input_value())
        expect(locate("#hero")).to_have_attribute("data-frame", str(index))
        click('[data-do="notes"]')
        click('[data-tab="frame-info"]')
        expect(locate("#frame-info")).to_contain_text(f"{runs['early_brake']['frames'][index]['t']:.3f} s")
        expect(locate("#frame-info")).to_contain_text("定向面元")
        shot("frame")
        click("#details .close")
        click("#monitor")
        expect(locate("#hero")).to_be_visible()
        shot("drive")
        # A rapid sequence of seeks must not let an older render replace the latest state.
        page.evaluate("""()=>{const input=document.querySelector('#seek');
          for(const n of [20,230,160,32]){input.value=n;input.dispatchEvent(new Event("input"))}}""")
        expect(locate("#hero")).to_have_attribute("data-frame", "32")
        page.keyboard.press("ArrowRight")
        expect(locate("#hero")).to_have_attribute("data-frame", "33")
        click('[data-do="export"]')
        expect(locate("#review-time")).to_have_text("0.33 s")
        # The viewer includes no executable data from a supplied report.
        # Exercise both the optional local PLY copy and the lightweight form.
        if device == "mobile":
            locate("#review-spatial").uncheck()
        shot("export")
        with page.expect_download(timeout=45000) as download:
            click('[data-do="review"]')
        review = output / f"{device}-review.html"
        download.value.save_as(review)
        html = review.read_bytes()
        assert b'data-sha256="' in html and b'content="default-src' in html
        start = html.index(b'data-sha256="') + len(b'data-sha256="')
        data = b64decode(html[start + 66 : html.index(b"</script>", start)], validate=True)
        assert sha256(data).hexdigest().encode() == html[start : start + 64]
        with ZipFile(BytesIO(data)) as package:
            assert ("points.ply" in package.namelist()) == (device != "mobile")
            assert json.loads(package.read("comparison.json")) == report
            with ZipFile(BytesIO(package.read("pair.zip"))) as sample:
                assert json.loads(sample.read("pair.json"))["frame"] == 33
        with page.expect_download() as event:
            click('[data-do="json"]')
        original = event.value.path().read_bytes()
        assert json.loads(original) == report
        (output / f"{device}-comparison.json").write_bytes(original)
        click("a.identity")
        expect(locate(f'[data-run="{run_id}"]')).to_be_visible()
        click("#reproduce")

        def repeat(data, match, name="trial.json", mime="application/json"):
            locate("#report-file").set_input_files({"name": name, "mimeType": mime, "buffer": data})
            click("#rerun")
            expect(locate("#repeat-result h3")).to_have_text("两组复跑结果一致" if match else "复跑发现差异")

        # This string would set a flag if the text were interpreted as HTML.
        untrusted = b"<script>window.executedImportedCode = true;</script>" + html
        repeat(untrusted, True, "trial.html", "text/html")
        assert not page.evaluate("Boolean(window.executedImportedCode)")
        repeat(data, True, "trial.zip", "application/zip")
        changed = html.replace(b'data-sha256="', b'data-sha256="!', 1)
        locate("#report-file").set_input_files(
            {"name": "damaged.html", "mimeType": "text/html", "buffer": changed}
        )
        expect(locate("#import-note")).to_contain_text("未找到")
        expect(locate("#rerun")).to_be_hidden()
        repeat(original, True)
        shot("repeat")
        altered = json.loads(original)
        altered["runs"]["approach"]["frames"][frame]["gap"] += 1
        repeat(json.dumps(altered).encode(), False)
        expect(locate("#repeat-result")).to_contain_text("物理样本不同")
        shot("difference")
        click("#verify .close")
        click("#drive")
        expect(locate("#camera-slot img")).to_be_visible()
        click("#btn-start-task")
        click("#start-without-recording")
        if device == "mobile":
            pad = locate('[data-control="throttle"]').bounding_box()
            page.mouse.move(pad["x"] + 20, pad["y"] + 20)
            page.mouse.down()
        else:
            page.keyboard.down("w")
        page.wait_for_function("parseFloat(document.querySelector('#speed-kmh').textContent)>3")
        if device == "mobile":
            page.mouse.up()
        else:
            page.keyboard.up("w")
        path = urlsplit(locate("#camera-slot img").get_attribute("src")).path.rsplit("/", 1)[0]
        click("#show-space")
        expect(locate("#driver")).to_be_visible()
        current = context.request.get(origin + path).json()
        assert current["world_id"] == "test-range"
        locate("#trace-cursor").focus()
        page.keyboard.press("Home")
        expect(locate("#sample-time")).to_have_text("0.00 s")
        shot("inspect")
        final = context.request.get(origin + path).json()
        assert (current["tick"], current["run_id"]) == (final["tick"], final["run_id"])
        click("#show-drive")
        click("#btn-lidar")
        expect(locate("#lidar-pip img")).to_be_visible()
        shot("paused")
        click("#btn-finish")
        expect(locate("#live-state")).to_have_text("驾驶结束")
        page.goto(origin + "/index.html")
        click('.world-card[data-id="blue-curve"]')
        click("#inspect")
        click("#open-view")
        expect(locate("#view-canvas")).to_be_visible()
        click('[data-film="compare"]')
        shot("camera")
        with page.expect_download() as archive:
            click("#export-view")
        with ZipFile(archive.value.path()) as z:
            view = json.loads(z.read("view.json"))
            assert view["world"] == "blue-curve"
            assert len(z.read("depth.f32")) == view["width"] * view["height"] * 4
            for key, digest in view["sha256"].items():
                assert sha256(z.read(key)).hexdigest() == digest
        click("#sensor .close")
        click("#arrange")
        expect(locate("#npc")).to_be_visible()
        expect(locate('[name="path"]')).to_have_value("route")
        shot("curve-arrange")
        locate('[name="path"]').select_option("heading")
        expect(locate("#status")).to_contain_text("可能离开网格")
        locate('[name="path"]').select_option("route")
        click("#run")
        page.wait_for_url("**/replay.html?**")
        expect(locate("#egoLabel")).to_be_visible()
        expect(locate("#monitor img")).to_be_visible()
        expect(locate(".chartLegend .basis")).to_have_text("轨迹纵距")
        shot("curve")
        click('[data-do="notes"]')
        click('[data-tab="geometry"]')
        expect(locate("#geometry")).to_contain_text("最大横向距离")
        click("#details .close")
        click("#monitor")
        expect(locate("#hero")).to_be_visible()
        shot("curve-chase")
        click('[data-do="export"]')
        with page.expect_download() as curve:
            click('[data-do="json"]')
        click("a.identity")
        click("#reproduce")
        saved_curve = curve.value.path().read_bytes()
        assert json.loads(saved_curve)["gap_basis"] == "route_centers"
        repeat(saved_curve, True)
        assert not errors and len(expected_interruptions) == 1, errors
        return dict(
            device=device,
            policy_sha256=policy,
            world_version=report["version"],
            curve_version=view["version"],
            trigger_s=trigger,
            retained_tick=final["tick"],
            views=visits,
            errors=errors,
        )
    finally:
        context.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8930")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if urlsplit(args.url).hostname != "127.0.0.1":
        parser.error("use a local isolated service")
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome",
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        try:
            for device, w, h in (("desktop", 1440, 900), ("mobile", 390, 844)):
                results.append(check(browser, args.url.rstrip("/"), args.out, device, w, h))
                print(device, results[-1]["trigger_s"], "passed", flush=True)
        finally:
            browser.close()
    (args.out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
