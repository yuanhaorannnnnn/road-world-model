"""Self-contained comparison review. A static presentation around an ordinary ZIP.

The ZIP is the record. The web page does not have to be executed to inspect it.
Only the requested world geometry and one common-camera render are embedded.
No manifest paths, source archives, model weights or live connection are needed.
"""

from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from threading import Lock
from zipfile import ZipFile, ZipInfo

from .crossings import crossing_report
from .mark_rays import registered_cameras
from .paired_view import paired_view
from .protocol import RequestError
from .worlds import vehicle_asset

SCHEMA = "roadworld.review.v1"
MAX_ARCHIVE = 96 * 1024**2
GEOMETRY = ("mesh.ply", "points.ply", "ego.ply", "npc.ply")
_REVIEW = Lock()


def encode(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def geometry(world, report):
    yield "mesh.ply", world.geometry(True)
    yield "points.ply", world.geometry(False)
    yield "ego.ply", vehicle_asset("ego")
    yield "npc.ply", vehicle_asset("npc", tuple(report["actor_half_extents"]))


def description(world):
    # Do not export a machine-specific path, loader error or source file list.
    summary = world.describe()
    return dict(
        title=summary["title"],
        synthetic=summary["synthetic"],
        spawn={k: summary["spawn"][k] for k in ("x_m", "y_m", "road_z_m", "yaw_rad")},
    )


def archive(world, report, pair, alignment, spatial):
    files = {"comparison.json": encode(report), "pair.zip": pair}
    if report["kind"] == "local" and alignment:
        files["alignment.json"] = encode(alignment)
        files["crossings.json"] = encode(crossing_report(world, report, alignment))
    if report["kind"] == "registered":
        marks = report["evidence"]["registration"]
        if all("uv" in sample for sample in marks["samples"]):
            files["cameras.json"] = encode(registered_cameras(world, marks))
    if spatial:
        for name, data in geometry(world, report):
            files[name] = data
            if sum(map(len, files.values())) > MAX_ARCHIVE:
                raise RequestError("空间数据过大，请取消勾选三维模型后再导出。", 413)
    files["index.json"] = encode(
        dict(
            schema=SCHEMA,
            kind=report["kind"],
            world=world.key,
            version=world.version,
            **description(world),
            spatial=spatial,
            sha256={key: sha256(value).hexdigest() for key, value in files.items()},
        )
    )
    # Known sizes, stored entries, fixed timestamps. The file: reader needs
    # no decompression, and can point directly into pair.zip for its two PNGs.
    buffer = BytesIO()
    with ZipFile(buffer, "w") as package:
        for name, value in files.items():
            package.writestr(ZipInfo(name), value)
    if buffer.tell() > MAX_ARCHIVE:
        raise RequestError("对照记录过大，请分别导出实验数据和同机位画面。", 413)
    return buffer.getvalue()


def render(web, raw, spatial):
    scripts = ["world.js", "paired-overlay.js", "review-io.js", "review-findings.js", "review.js"]
    if spatial:
        scripts.insert(0, "preview/offline.bundle.js")
    return standalone(web, raw, "review", scripts)


def standalone(web, raw, template, scripts):
    """Only trusted application templates and scripts. Evidence stays inert."""

    def source(name):
        return (web / name).read_text(encoding="utf-8").encode()

    body = source(template + ".html")
    logic = b"\n;\n".join(source(name) for name in scripts)
    if b"</script" in logic.lower():
        raise ValueError("unsafe inline script delimiter")
    for marker, piece in (
        (b"{{style}}", source(template + ".css")),
        (b"{{mark}}", source("mark.svg")),
        (b"{{integrity}}", b64encode(sha256(logic).digest())),
        (b"{{script}}", logic),
        (b"{{digest}}", sha256(raw).hexdigest().encode()),
        (b"{{data}}", b64encode(raw)),
    ):
        if body.count(marker) != 1:
            raise ValueError("expected one review template marker")
        body = body.replace(marker, piece)
    return body


def review(web, world, report, params, alignment):
    selected = params.get("spatial", ["0"])
    if selected not in (["0"], ["1"]):
        raise RequestError("spatial expects 0 or 1")
    spatial = selected == ["1"]
    if spatial and not (web / "preview/offline.bundle.js").is_file():
        raise RequestError("尚未构建离线三维组件。可取消勾选三维模型。", 503)
    if not _REVIEW.acquire(blocking=False):
        raise RequestError("另一份报告正在生成，请稍后重试。", 409)
    try:
        pair = paired_view(world, report, params)
        raw = archive(world, report, pair, alignment, spatial)
        return render(web, raw, spatial)
    finally:
        _REVIEW.release()
