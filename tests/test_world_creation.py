"""World creation through the same application and native components as Studio."""

from hashlib import sha256
from io import BytesIO
import json
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile
import numpy as np
import pytest

from roadworld.api import Application, Server
from roadworld.engines import open_engines
from roadworld.point_import import MAX_ROWS, point_archive, point_input, specification
from roadworld.protocol import RequestError
from roadworld.road_design import make_road


def application(root, mode):
    return Application(
        None,
        {"ready": False, "catalog_only": True},
        library=root,
        load_world=lambda p: open_engines(p, None, None, 384, 12),
        build_mode=mode,
    )


@pytest.mark.parametrize(
    "args",
    [
        dict(points=np.zeros((8, 2))),
        dict(points=np.ones((4, 3), object)),
        dict(points=np.zeros((4, 3), complex)),
        dict(extra=np.zeros((3, 3))),
        dict(rgb=np.ones((4, 3), float)),
        dict(rgb=np.ones((3, 3), np.uint8)),
        dict(route=np.full((2, 3), np.nan)),
        dict(points=np.full((2, 3), 1.0e10)),
        dict(points=np.ones((1, 3))),
    ],
)
def test_invalid_matrix(args):
    with pytest.raises(RequestError):
        point_input(point_archive({**dict(points=np.ones((4, 3)), route=np.ones((2, 3))), **args}))


def test_nonstandard_layout_and_oversized_declaration():
    source = {
        "points": np.asfortranarray(np.arange(21, dtype=">f4").reshape(7, 3)),
        "route": np.arange(6).reshape(2, 3),
    }
    for k, v in point_input(point_archive(source)).items():
        np.testing.assert_array_equal(v, source[k])
    header = BytesIO()
    np.lib.format.write_array_header_1_0(
        header, {"descr": "<f4", "shape": (MAX_ROWS + 1, 3), "fortran_order": False}
    )
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("points.npy", header.getvalue())
        archive.writestr("route.npy", b"")
    with pytest.raises(RequestError, match="points"):
        point_input(data.getvalue())


def test_spec_only_accepts_known_fields_and_never_paths():
    for raw in (
        {"id": "../q"},
        {"id": "lane/02"},
        {"id": "AB"},
        {"id": "abc", "title": "x\n"},
        {"id": "ok", "design": {}, "module": "x"},
        {"id": "test", "synthetic": 1},
        {"id": "test", "design": {"grade_pct": -5.5}},
        {"id": "test", "design": {"length_m": float("nan")}},
    ):
        with pytest.raises(RequestError):
            specification(raw)


def test_session_isolated_registrations_and_immutable_identity(tmp_path):
    app = application(tmp_path, "session")
    shop = app.workshop
    try:
        row = shop.stage({"id": "bend", "title": "左弯", "design": {"turn_deg": 43}})
        ticket = row["ticket"]
        spec = {"version": row["world"]["version"]}
        assert not app.worlds and not list(tmp_path.iterdir()) and row["storage"] is None
        assert row["world"]["synthetic"] and row["inputs"]["points"] > 1000
        assert shop.read(ticket, "mesh.ply")[0].startswith(b"ply")
        assert shop.read(ticket, "points.ply")[0].startswith(b"ply")
        cloud = shop.read(ticket, "input.npz")[0]
        assert sha256(cloud).hexdigest() == row["inputs"]["sha256"]
        with pytest.raises(RequestError):
            shop.read(ticket, "manifest.json")
        with pytest.raises(RequestError):
            shop.register(ticket, {**spec, "persist": True})
        with pytest.raises(RequestError):
            shop.register(ticket, {"version": "stale"})
        assert not app.worlds
        joined = shop.register(ticket, spec)
        assert app.primary.key == "bend" and joined == shop.register(ticket, spec)
        assert joined["storage"] == "session" and not list(tmp_path.iterdir())
        package = app.primary.package
        assert package.is_dir()
        with pytest.raises(RequestError):
            shop.discard(ticket)
        with pytest.raises(RequestError):
            shop.stage(row["spec"])
        with pytest.raises(RequestError, match="SHA-256"):
            shop.stage({"id": "wrong", "input_sha256": "0" * 64, "synthetic": True}, cloud)
        uploaded = shop.stage(
            {"id": "input", "input_sha256": sha256(cloud).hexdigest(), "synthetic": True}, cloud
        )
        assert uploaded["world"]["triangles"] == row["world"]["triangles"]
        assert uploaded["world"]["surfel_sha256"] == row["world"]["surfel_sha256"]
        with pytest.raises(RequestError):
            shop.read(uploaded["ticket"], "input.npz")
        shop.discard(uploaded["ticket"])
        with pytest.raises(RequestError):
            shop.read(uploaded["ticket"], "mesh.ply")
    finally:
        app.close()
    assert not package.exists()


def test_explicit_persistence_download_and_restart(tmp_path):
    app = application(tmp_path, "library")
    shop = app.workshop
    try:
        row = shop.stage({"id": "metric", "design": {"turn_deg": -38, "grade_pct": -1.8}})
        ticket = row["ticket"]
        target = tmp_path / "metric"
        # An already existing folder, even one without a manifest, belongs to the user.
        target.mkdir()
        note = target / "other.txt"
        note.write_text("keep")
        action = {"version": row["world"]["version"], "persist": True}
        with pytest.raises(RequestError):
            shop.register(ticket, action)
        assert not app.worlds and note.read_text() == "keep"
        target.rename(tmp_path / "preexisting")
        before = shop.read(ticket, "world.zip")[0]
        assert shop.register(ticket, action)["storage"] == "library"
        assert shop.read(ticket, "world.zip")[0] == before
        with ZipFile(BytesIO(before)) as z:
            assert {f.filename for f in z.infolist()} == {"metric/" + p.name for p in target.iterdir()}
            for name in z.namelist():
                assert z.read(name) == (tmp_path / name).read_bytes()
        assert app.primary.prepare().engines is not None
    finally:
        app.close()
    fresh = application(tmp_path, "off")
    try:
        assert fresh.workshop is None and list(fresh.worlds) == ["metric"]
        assert fresh.primary.version == action["version"]
        assert fresh.primary.prepare().engines is not None
    finally:
        fresh.close()


def test_import_http_envelope_and_no_implicit_registration(tmp_path):
    app = application(tmp_path, "session")
    with Server(("127.0.0.1", 0), app) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        origin = "http://127.0.0.1:" + str(server.server_address[1])

        def request(suffix="", status=200, raw=None, media="application/json", **headers):
            values = {"Origin": origin, "Content-Type": media, **headers}
            try:
                res = urlopen(Request(origin + "/api/builds" + suffix, data=raw, headers=values), timeout=20)
            except HTTPError as e:
                res = e
            with res:
                assert res.status == status
                return json.loads(res.read())

        try:
            assert request()["mode"] == "session"
            example = point_archive(make_road({"length_m": 90}))
            meta = quote(
                json.dumps(
                    dict(
                        id="file", title="测试导入", input_sha256=sha256(example).hexdigest(), synthetic=True
                    )
                )
            )
            request(status=403, raw=b"{}", Origin="null")
            request(status=415, raw=b"{}", media="text/plain")
            request(status=400, raw=b"test", media="application/octet-stream")
            stage = request(
                status=201, raw=example, media="application/octet-stream", **{"X-Roadworld-Spec": meta}
            )
            assert not app.worlds and stage["world"]["title"] == "测试导入"
            check = "/" + stage["ticket"] + "/register"
            request(check, 409, b'{"version":"old"}')
            request(check, 201, json.dumps(dict(version=stage["world"]["version"])).encode())
            assert list(app.worlds) == ["file"]
        finally:
            server.shutdown()
            thread.join(3)
