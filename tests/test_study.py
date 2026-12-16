"""An offline study preserves both attempts, including a valid prefix of a failed one."""

from hashlib import sha256
from io import BytesIO
import json
from shutil import copytree
from zipfile import ZipFile

import pytest

from tools.build_point_world import build
from tools.build_sample_world import sample
from tools.export_study import WEB, archive, render, verify
from tools.verify_transfer import run


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("cross-road")
    library = root / "library"
    folder = library / "north"
    title = "north </script> 复现"
    build(folder, "north", title, *sample(), None, dict(dataset="generated", synthetic=True))
    dirs = []
    for i, (offset, status) in enumerate([(-3.5, 0), (3.5, 2), (7, 2)]):
        out = root / str(i)
        assert run(None, out, {"offset_m": offset}, None, library=library) == status
        dirs.append(out)
    return library, dirs, archive(dirs, library)


def test_study_preserves_attempts_and_pins_views(study):
    library, dirs, data = study
    assert data == archive(dirs, library)
    with ZipFile(BytesIO(data)) as z:
        assert len([name for name in z.namelist() if name.startswith("r-")]) == 3
        for i, path in enumerate(dirs):
            for trial in (1, 2):
                assert z.read(f"c{i}-run-{trial}.json") == (path / f"run-{trial}.json").read_bytes()
                blob = (path / "reports" / f"{trial}-0001.json").read_bytes()
                assert z.read("r-" + sha256(blob).hexdigest() + ".json") == blob
        assert json.loads(z.read("c1-summary.json"))["checks"][0]["stop_time_s"] == 3.55
        assert z.read("w0-mesh.ply").startswith(b"ply")
    info = verify(data, library=library, repeat=True)
    assert info["first_pass"] == dict(completed=1, interrupted=1, unsupported=1)
    assert info["identical"] and info["repeat_identity"]["matches"]
    assert info["geometry_checked"] and info["simulation_repeated"]
    assert not verify(data)["geometry_checked"]
    with pytest.raises(ValueError, match="library"):
        verify(data, repeat=True)


@pytest.mark.skipif(
    not (WEB / "preview/offline.bundle.js").exists(), reason="requires the offline WebGL build"
)
def test_study_html_is_inert_and_can_be_checked_without_running_it(study):
    library, _, data = study
    page = render(data)
    assert page.count(b"</script>") == 2 and b"north </script>" not in page
    assert str(library).encode() not in page
    assert verify(page, current=True)["archive_sha256"] == sha256(data).hexdigest()
    with pytest.raises(ValueError, match="HTML"):
        verify(page.replace(b"<title>", b"<title>edited", 1), current=True)
    with pytest.raises(ValueError, match="digest"):
        verify(page.replace(sha256(data).hexdigest().encode(), b"0" * 64, 1))


@pytest.mark.parametrize(
    "filename", ["reports/2-0001.json", "summary.json", "run-2.json", "input.json", "runtime.json"]
)
def test_study_rejects_edits_to_critical_fields(study, tmp_path, filename):
    library, dirs, _ = study
    src = copytree(dirs[0], tmp_path / "edited")
    path = src / filename
    value = json.loads(path.read_bytes())
    if filename.startswith("reports/"):
        value["runs"]["approach"]["frames"][5]["ego"][0] += 0.1
    elif filename == "summary.json":
        value["checks"][0]["outcome"] = "unsupported"
    elif filename == "run-2.json":
        value["worlds"][0]["result"]["runs"]["approach"]["trigger_s"] = 4.30
    elif filename == "input.json":
        value["worlds"][0]["version"] = "c" * 64
    else:
        value["physx_library_sha256"] = "unknown"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        archive([src], library)


def test_existing_drift_is_not_hidden_by_two_matching_new_runs(study, tmp_path):
    library, dirs, _ = study
    previous = json.loads((dirs[0] / "run-1.json").read_bytes())
    previous["worlds"][0]["result"]["report_sha256"] = "9" * 64
    out = tmp_path / "prior"
    assert run(None, out, {}, previous, library=library) == 1
    info = verify(archive([out], library))
    assert info["differing_saved"] == 1 and info["differing_repeats"] == 0 and not info["identical"]


def test_numeric_repeat_and_engine_identity_reported_separately(study, tmp_path):
    library, dirs, _ = study
    prior = copytree(dirs[2], tmp_path / "prior")
    path = prior / "runtime.json"
    old = json.loads(path.read_bytes())
    old["physx_library_sha256"] = "a" * 64
    path.write_text(json.dumps(old))
    info = verify(archive([prior], library), library=library, repeat=True)
    assert info["identical"] and info["simulation_repeated"]
    assert info["repeat_identity"]["differing_fields_by_column"] == [["physx_library_sha256"]]
    assert info["repeat_identity"]["matches"] is False


def catalog_request(study):
    from roadworld.api import Application

    library, dirs, _ = study

    def unexpected(*_, **__):
        raise AssertionError("the study must not enter the live engine")

    app = Application(
        None, {"catalog_only": True}, library=library, load_world=unexpected, load_dynamics=unexpected
    )
    previous = json.loads((dirs[0] / "run-1.json").read_bytes())
    (world,) = previous["worlds"]
    request = dict(
        worlds=[
            dict(
                id=world["id"], version=world["version"], saved_report_sha256=world["result"]["report_sha256"]
            )
        ],
        variants="current",
        name=previous["name"],
        maneuver=previous["maneuver"],
    )
    return app, request


@pytest.mark.skipif(
    not (WEB / "preview/offline.bundle.js").exists(), reason="requires the offline WebGL build"
)
def test_same_column_and_four_way_export_leave_the_live_catalog_alone(study):
    from roadworld.study_api import build

    app, body = catalog_request(study)
    try:
        initial, matched = build(app, body)
        assert matched
        stats = verify(initial, library=app.library, current=True)
        assert stats["columns"] == 1 and stats["first_pass"]["completed"] == 1
        body["variants"] = "both_paths_and_sides"
        body["worlds"][0]["saved_report_sha256"] = "a" * 64
        page, matched = build(app, body)
        assert not matched
        stats = verify(page, library=app.library, current=True)
        assert stats["columns"] == 4 and stats["differing_saved"] == 1
        assert not stats["differing_repeats"] and not stats["identical"]
        assert not app.sessions and not app.recent() and app.primary.engines is None
    finally:
        app.close()


def test_browser_study_validates_entire_selection_before_start(study):
    from roadworld.protocol import RequestError
    from roadworld.study_api import requested

    app, body = catalog_request(study)
    try:
        w = body["worlds"][0]
        for bad in [
            dict(maneuver=None),
            dict(worlds=[]),
            dict(variants="unknown"),
            dict(worlds=[w, w]),
            dict(worlds=[{**w, "version": "old"}]),
            dict(worlds=[{**w, "saved_report_sha256": False}]),
            dict(worlds=[{**w, "id": "absent"}]),
            dict(worlds=[{**w, "path": "local"}]),
            dict(worlds=[{"id": w["id"]}]),
            dict(controller="a.b"),
            dict(name=""),
        ]:
            with pytest.raises(RequestError):
                requested(app, {**body, **bad})
        _, _, _, config = requested(app, {**body, "variants": "both_paths_and_sides"})
        assert [(x.get("path", "heading"), x["offset_m"]) for x in config] == [
            ("heading", -3.5),
            ("heading", 3.5),
            ("route", -3.5),
            ("route", 3.5),
        ]
        for p in config:
            assert all(p[k] == v for k, v in body["maneuver"].items() if k != "offset_m")
    finally:
        app.close()


@pytest.mark.skipif(
    not (WEB / "preview/offline.bundle.js").exists(), reason="requires the offline WebGL build"
)
def test_client_can_stop_export_without_blocking_the_next_request(study):
    from roadworld.protocol import RequestError
    from roadworld.study_api import build

    app, body = catalog_request(study)
    probes = 0

    def disconnect():
        nonlocal probes
        probes += 1
        if probes == 3:
            with pytest.raises(RequestError) as conflict:
                build(app, body)
            assert conflict.value.status == 409
            raise ConnectionAbortedError()

    try:
        with pytest.raises(ConnectionAbortedError):
            build(app, body, disconnect)
        assert probes == 3 and build(app, body)[1] is True
        assert not app.sessions and not app.recent()
    finally:
        app.close()


def test_explicit_primary_outside_library_and_existing_duplicate(study, tmp_path):
    from tools.verify_transfer import inventory

    library, _, data = study
    external = tmp_path / "independent"
    external.mkdir()
    primary = library / "north"
    assert set(inventory(external, primary)) == {"north"}
    assert set(inventory(library, primary)) == {"north"}
    assert verify(data, library=external, road=primary)["geometry_checked"]
    with pytest.raises(ValueError, match="--library"):
        verify(data, road=primary)
    copytree(primary, external / "duplicate")
    with pytest.raises(ValueError, match="duplicate world"):
        inventory(external, primary)
