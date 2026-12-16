"""Inert HTML and a deterministic archive. Verification never invokes a model."""
from base64 import b64decode, b64encode
from html import escape
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .eval_matrix import summaries, grid
from .policy_check import digest, encode

FORMAT = "roadworld.eval-evidence.v1"
MARKER = b"<!--roadworld-manifest "
STYLE = """
body{font:16px/1.55 system-ui,sans-serif;color:#131e30;margin:4vw auto;padding:0 4vw;max-width:1060px;
font-variant-numeric:tabular-nums;overflow-wrap:anywhere}p,small{color:#56667b}
h1,h2{line-height:1.25;margin-bottom:.4em}h2{font-size:1.25rem}
b,.completed{color:#00796c}.interrupted,.unsupported{color:#a32a53}
section{border-top:2px solid #131e30;margin:2em 0;padding-top:.45em;break-inside:avoid}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:left}
th,td{padding:9px;border-bottom:1px solid #dce3ec}th{background:#f3f6fb}
.scroll{overflow-x:auto}.pair,.chain{display:grid;grid-template-columns:repeat(2,1fr);gap:.8em}
.chain{grid-template-columns:repeat(4,1fr);margin:1em 0}
.chain div{padding:.75em;background:#f3f6fb;border-left:3px solid #205bef}
strong{display:block;font-size:1.35em}img{display:block;width:100%;max-width:400px;margin:.4em 0}
pre{white-space:pre-wrap;word-break:break-all;font-size:14px}summary{cursor:pointer;color:#205bef}
@media(max-width:650px){.chain{grid-template-columns:1fr 1fr}body{font-size:15px}}
"""


def fmt(x):
    return "—" if x is None else escape(f"{x:.6g}" if type(x) is float else str(x))


def report(manifest):
    raw = encode(manifest)
    cells = {c["id"]: c for c in manifest["cells"]}
    html = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; img-src data:; style-src 'unsafe-inline'\">",
        f"<title>Roadworld · 闭环评测</title><style>{STYLE}</style><body>",
        "<small>ROADWORLD　/　EVALUATE　　01.3</small><h1>闭环评测矩阵</h1>",
        "　".join(
            f'<b class="{escape(k)}">{fmt(v)} {escape(k)}</b>'
            for k, v in sorted(manifest["counts"].items())
        ),
        "<p>每格独立复跑。仅 completed 通过完整时长与一致性检查。距离按两车平面中心计算，破折号表示无记录。</p>",
        '<div class="scroll"><table><tr><th>格</th><th>世界</th><th>场景</th><th>模型</th><th>状态</th><th>触发 s</th><th>结束 s</th><th>最近 m</th><th>碰撞</th><th>原因</th></tr>',
    ]
    if "lidar_mode" in manifest:
        html.insert(-1, f'<p>LiDAR · {fmt(manifest["lidar_mode"])}　·　未做硬件标定</p>')
    for c in cells.values():
        values = [
            c[k]
            for k in (
                "id",
                "world",
                "scenario",
                "model",
                "status",
                "trigger_s",
                "elapsed_s",
                "min_center_distance_m",
                "collision",
                "reason",
            )
        ]
        html.append("<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in values) + "</tr>")
    html.append(
        "</table></div><p>模拟时钟以秒计。比较方向为 B − A。输入按策略读取时刻对齐，运动每 10 ms 采样。时间先后仅记录可观测分离，后续输入可能来自运动反馈。</p>"
    )
    for pair in manifest["divergences"]:
        a, b = (cells[pair[k]] for k in ("a", "b"))

        def label(c):
            return " · ".join(fmt(c[k]) for k in ("id", "scenario", "model"))

        tag = "完整复跑" if pair["comparable"] else "证据不完整"
        html.append(
            f'<section><small>{fmt(a["world"])}　/　{tag}</small><h2>{label(a)}　→　{label(b)}</h2><div class="chain">'
        )
        for title, key in (
            ("输入差异", "first_input_diff_s"),
            ("指令差异", "first_command_diff_s"),
            ("实际执行 +30 ms", "actuation_s"),
            ("运动分离", "first_motion_diff_s"),
        ):
            html.append(f"<div>{title}<strong>{fmt(pair[key])}</strong></div>")
        html.append("</div>")
        if pair["same_inputs_through_command"]:
            html.append("<p>首次不同指令之前及当次输入一致。此后出现的信号差异不能解释该指令。</p>")
        thumbs = pair["thumbnails"]
        if thumbs:
            html.append(f'<small>同一前视机位　·　策略读取于 {fmt(thumbs["time_s"])} s</small><div class="pair">')
            for key, c in (("a", a), ("b", b)):
                html.append(
                    f'<div><img alt="{key}" src="data:image/jpeg;base64,{escape(thumbs[key])}">{key.upper()}　{label(c)}</div>'
                )
            html.append("</div>")
        d = pair["command_delta"] or {}
        html.append(
            f'<p>转向 {fmt(d.get("steering_rad"))} rad　油门 {fmt(d.get("throttle"))}　制动 {fmt(d.get("brake"))}　最近距离变化 {fmt(pair["outcome_delta"]["min_center_distance_m"])} m</p>'
        )
        html.append(
            details("时间、指令与结果明细", {k: v for k, v in pair.items() if k != "thumbnails"}) + "</section>"
        )
    html.append(details("配方、构建与逐格记录", {k: v for k, v in manifest.items() if k != "divergences"}))
    html.append(f"<p>Manifest SHA-256　{digest(raw)}</p></body></html>\n")
    return "".join(html).encode() + MARKER + b64encode(raw) + b"-->"


def details(title, item):
    return f"<details><summary>{title}</summary><pre>{escape(json.dumps(item,ensure_ascii=False,indent=2,sort_keys=True))}</pre></details>"


def _files(records, result):
    for i, record in enumerate(records):
        yield f"traces/c{i:04d}.json", encode(record)
    for i, pair in enumerate(result["divergences"]):
        if pair["thumbnails"]:
            for key in ("a", "b"):
                yield f"pairs/p{i:04d}-{key}.jpg", b64decode(pair["thumbnails"][key], validate=True)


def write(root, spec, records, builds, cancel):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("output directory must be empty")
    result = summaries(spec, records)
    files = {}
    for name, data in _files(records, result):
        if cancel():
            raise InterruptedError
        target = root / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(data)
        files[name] = digest(data)
    manifest = dict(schema=FORMAT, spec=spec, builds=builds, files=files, **result)
    manifest["lidar_mode"] = spec.get("lidar_mode", "geometric")
    (root / "manifest.json").write_bytes(encode(manifest))
    (root / "report.html").write_bytes(report(manifest))
    return manifest


def pack(root, path, cancel=lambda: False):
    with ZipFile(path, "x") as archive:
        for p in sorted(root.rglob("*")):
            if cancel():
                raise InterruptedError
            if p.is_file():
                archive.writestr(
                    ZipInfo(p.relative_to(root).as_posix()), p.read_bytes(), compress_type=ZIP_DEFLATED
                )


def _check(names, read):
    manifest = json.loads(read("manifest.json"))
    spec = manifest["spec"]
    records = [json.loads(read(f"traces/c{i:04d}.json")) for i, _ in enumerate(grid(spec))]
    result = summaries(spec, records)
    files = {}
    for name, data in _files(records, result):
        if read(name) != data:
            raise ValueError("checksum mismatch: " + name)
        files[name] = digest(data)
    expected = dict(schema=FORMAT, spec=spec, builds=manifest["builds"], files=files, **result)
    if "lidar_mode" in manifest or "lidar_mode" in spec:
        expected["lidar_mode"] = spec.get("lidar_mode", "geometric")
        if any(b.get("lidar_mode") != expected["lidar_mode"]
               for b in manifest["builds"]["worlds"].values() if "error" not in b):
            raise ValueError("LiDAR build mode mismatch")
    if (
        names != set(files) | {"manifest.json", "report.html"}
        or read("manifest.json") != encode(expected)
        or read("report.html") != report(expected)
    ):
        raise ValueError("evidence checksum or summary mismatch")
    return dict(verified="traces", counts=result["counts"], manifest_sha256=digest(encode(expected)))


def verify(path):
    path = Path(path)
    if path.is_dir():
        entries = list(path.rglob("*"))
        if any(p.is_symlink() for p in entries):
            raise ValueError("unexpected symlink")
        return _check(
            {p.relative_to(path).as_posix() for p in entries if p.is_file()},
            lambda name: (path / name).read_bytes(),
        )
    if path.suffix == ".html":
        page = path.read_bytes()
        raw = b64decode(page.rsplit(MARKER, 1)[-1][:-3], validate=True)
        manifest = json.loads(raw)
        if manifest["schema"] != FORMAT or report(manifest) != page:
            raise ValueError("report checksum mismatch")
        return dict(verified="html", counts=manifest["counts"], manifest_sha256=digest(raw))
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        if (
            len(names) != len(archive.infolist())
            or sum(e.file_size for e in archive.infolist()) > 1024**3
        ):
            raise ValueError("duplicate or oversized evidence")
        return _check(names, archive.read)
