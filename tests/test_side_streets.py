"""The area shown next to a road is bounded by actual layer coverage."""

from hashlib import sha256
import json

import pytest

from tools.corridor.parcel_views import combine, fingerprint


def setup_site(tmp_path):
    shapely = pytest.importorskip("shapely", minversion="2")
    from tools.corridor.streetscape import Extension

    (tmp_path / "mesh").mkdir()
    (tmp_path / "sources").mkdir()
    spine = shapely.LineString([(0, 0), (1000, 0)])
    plan = tmp_path / "mesh/context.json"
    return shapely, spine, plan, lambda: Extension(tmp_path, spine)


def layer(folder, name, box, crs="EPSG:2056"):
    url = f"https://example.invalid/wfs?BBOX={box},{crs}&srsName={crs}"
    (folder / f"sources/{name}.meta.json").write_text(json.dumps({"url": url}))


def test_optional_extension_preserves_existing_core_and_data_gaps(tmp_path):
    geometry, spine, plan, make = setup_site(tmp_path)
    core = spine.buffer(51.0)
    assert make().grow(core, 51) is core
    raw = b'{"schema":"roadworld.visual-context.v1","radius_m":164,"setback_m":196}'
    plan.write_bytes(raw)
    with pytest.raises(ValueError, match="source envelopes"):
        make()
    layer(tmp_path, "av-1", "0,-212,342,212")
    layer(tmp_path, "av-2", "481,-212,1000,212")
    layer(tmp_path, "roof-1", "5,-120,980,199")
    extension = make()
    assert extension.receipt == dict(json.loads(raw), sha256=sha256(raw).hexdigest())
    region = extension.grow(core, 51)
    assert region.covers(core)
    assert region.contains(geometry.Point(242, 145))
    for p in ((11, 65), (250, -121), (600, 165), (402, 71)):
        assert not region.contains(geometry.Point(p))
    layer(tmp_path, "roof-2", "0,0,500,100", "EPSG:4326")
    with pytest.raises(ValueError, match="Expected LV95"):
        make()


@pytest.mark.parametrize("radius, setback", [(False, 40), (100, 99), (55, 500), (0, 112), (3, "66")])
def test_invalid_extent(tmp_path, radius, setback):
    _, _, plan, make = setup_site(tmp_path)
    plan.write_text(
        json.dumps(dict(schema="roadworld.visual-context.v1", radius_m=radius, setback_m=setback))
    )
    with pytest.raises(ValueError, match="Invalid extent"):
        make()


def test_camera_shards_must_account_for_same_buildings_in_order(tmp_path):
    rows = [dict(id=str(i), parcel=dict(anchor_m=[x, 0])) for i, x in enumerate([0, 140, 6, 310, 414])]
    path = tmp_path / "architecture.json"
    path.write_text(json.dumps(rows))
    stamp = fingerprint(tmp_path)
    parts = [tmp_path / str(j) for j in range(2)]
    out = tmp_path / "out"
    for i, ids in enumerate((["0", "2", "3"], ["1", "4"])):
        shard = dict(inputs_sha256=stamp, partition=[i, 2], items=dict.fromkeys(ids, {}))
        parts[i].write_text(json.dumps(shard))
    with pytest.raises(ValueError, match="order"):
        combine(tmp_path, out, parts[::-1])
    combine(tmp_path, out, parts)
    assert list(json.loads(out.read_bytes())["items"]) == ["0", "2", "1", "3", "4"]
    with pytest.raises(FileExistsError):
        combine(tmp_path, out, parts)
    shard["items"].pop("4")
    parts[1].write_text(json.dumps(shard))
    with pytest.raises(ValueError, match="Missing or duplicated"):
        combine(tmp_path, out, parts)
    (tmp_path / "capture.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="different district"):
        combine(tmp_path, out, parts)
