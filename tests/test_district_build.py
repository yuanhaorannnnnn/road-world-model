"""Only complete, reviewed district pieces can be combined or installed."""

from hashlib import sha256
import json

import pytest

from tools.build_district import Plan, SCHEMA, COMPONENTS, _component, assemble, destination


def make(tmp_path, **changes):
    data = dict(
        schema=SCHEMA,
        adapter="zurich-lake",
        id="example",
        title="North Quay",
        credit="Study",
        inputs={k: k for k in COMPONENTS},
    )
    data.update(changes)
    path = tmp_path / "build.json"
    path.write_text(json.dumps(data))
    return Plan(path)


def emit(plan, name, folder, file=None):
    def draw(spec, to, progress):
        (to / (file or name)).write_bytes(b"asset")
        return {"size": 5}

    _component(plan, name, folder / name, draw)


def test_combine_frozen_components(tmp_path):
    plan = make(tmp_path)
    for name in COMPONENTS:
        emit(plan, name, tmp_path)
    out = tmp_path / "city"
    info = assemble(plan, "combine", out)
    assert info["files"] == 3
    assert sorted(p.name for p in out.iterdir()) == sorted(COMPONENTS)
    with pytest.raises(FileExistsError):
        assemble(plan, "combine", out)
    assert plan.fingerprint == info["plan_sha256"]
    assert (out / "street").read_bytes() == b"asset"


@pytest.mark.parametrize("fault", ["swap", "alias", "edit", "duplicate", "unexpected", "missing"])
def test_failures_leave_no_partial_copy(tmp_path, fault):
    plan = make(tmp_path)
    for key in COMPONENTS:
        emit(plan, key, tmp_path, "one" if fault == "duplicate" else None)
    part = tmp_path / "buildings" / "contents" / "buildings"
    if fault == "edit":
        part.write_bytes(b"other")
    if fault == "swap":
        plan = make(tmp_path, title="A different edition")
    if fault == "unexpected":
        (part.parent / "other").write_bytes(b"")
    if fault == "alias":
        (part.parent / "other").symlink_to(part)
    if fault == "missing":
        part.unlink()
    with pytest.raises(ValueError):
        assemble(plan, "combine", tmp_path / "new")
    assert not (tmp_path / "new").exists()
    assert not list(tmp_path.glob(".district-step-*"))
    assert (tmp_path / "street" / "receipt.json").is_file()


def test_plan_keeps_assets_local_and_pins_each_reviewed_image(tmp_path):
    path = tmp_path / "camera.png"
    path.write_bytes(b"source")
    plan = make(
        tmp_path, plates=[dict(id="first", file=path.name, sha256=sha256(path.read_bytes()).hexdigest())]
    )
    assert plan.photos()[0]["file"] == path
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="Changed plate"):
        plan.photos()
    for path in ("../file.png", "https://example.org", str(tmp_path)):
        with pytest.raises(ValueError, match="relative path"):
            plan.local(path)
    (tmp_path / "nested").symlink_to(tmp_path.parent)
    with pytest.raises(ValueError, match="Invalid local input"):
        plan.local("nested")
    with pytest.raises(ValueError, match="local world ID"):
        make(tmp_path, id="a/b")
    with pytest.raises(ValueError, match="complete district digest"):
        assemble(plan, "package", tmp_path / "out", expected="bad")


def test_do_not_replace_a_workspace_created_while_building(tmp_path):
    out = tmp_path / "district"
    with pytest.raises(FileExistsError):
        with destination(out) as temp:
            temp.mkdir()
            out.mkdir()
            (out / "new").write_bytes(b"concurrent")
    assert (out / "new").read_bytes() == b"concurrent"


def test_duplicate_plan_entries_cannot_change_the_destination(tmp_path):
    path = tmp_path / "build.json"
    path.write_text('{"inputs": {}, "inputs": {}}')
    with pytest.raises(ValueError, match="Duplicate plan entry"):
        Plan(path)


def test_plan_cannot_silently_drop_or_inherit_roof_measurements(tmp_path):
    inputs = dict(diagnostics="drape")
    dest = tmp_path / "drape"
    dest.mkdir()
    assert make(tmp_path, inputs=inputs).diagnostics() == dest
    with pytest.raises(ValueError, match="boolean"):
        make(tmp_path, inputs=inputs, roof_profiles="yes")
    plan = make(tmp_path, inputs=inputs, roof_profiles=True)
    with pytest.raises(ValueError, match="Roof observations"):
        plan.diagnostics()
    (dest / "roof-profiles.npz").touch()
    (dest / "roof-views").mkdir()
    with pytest.raises(ValueError, match="Roof observations"):
        plan.diagnostics()
    (dest / "roof-crossings.npz").touch()
    assert plan.diagnostics() == dest
    with pytest.raises(ValueError, match="Roof observations"):
        make(tmp_path, inputs=inputs).diagnostics()
