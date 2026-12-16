"""Build offline studies from versioned, direct PhysX comparisons.

A numerical digest unifies identical attempts. Each manifest and runtime
identity is retained verbatim. No rendering engine or capture is required.
"""

from hashlib import sha256
from io import BytesIO
import re
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from .protocol import RequestError
from .review import MAX_ARCHIVE, description, encode, standalone
from .scenarios import FRONT_HALF_EXTENTS
from .worlds import vehicle_asset

SCHEMA = "roadworld.study.v1"
MAX_RAW = 256 * 1024**2
MAX_ENTRIES = 2048


def digest(raw):
    return sha256(raw).hexdigest()


def index(files, worlds, columns):
    return dict(
        schema=SCHEMA,
        worlds=worlds,
        columns=columns,
        actor_half_extents=FRONT_HALF_EXTENTS,
        sha256={k: digest(v) for k, v in files.items()},
    )


def column(config, identical, runtime):
    return dict(
        name=config["name"],
        maneuver=config["maneuver"],
        identical=identical,
        physx_sha256=runtime["physx_library_sha256"],
        code_sha256=digest(encode(runtime["code_sha256"])),
    )


class StudyArchive:
    def __init__(self):
        self.files = {}
        self.total = 0

    def add(self, name, raw):
        if name in self.files:
            if self.files[name] != raw:
                raise ValueError("conflicting study files")
            return
        self.total += len(raw)
        if len(self.files) >= MAX_ENTRIES or self.total > MAX_RAW:
            raise RequestError("实验包过大，请减少世界或输入条件的数量。", 413)
        self.files[name] = raw

    def complete(self, description, checkpoint=None):
        self.add("study.json", encode(description))
        data = BytesIO()
        with ZipFile(data, "w") as z:
            for name, raw in sorted(self.files.items()):
                if checkpoint:
                    checkpoint()
                mode = ZIP_DEFLATED if name.startswith("r-") or name.endswith(".ply") else ZIP_STORED
                z.writestr(ZipInfo(name), raw, compress_type=mode, compresslevel=4)
        if data.tell() > MAX_ARCHIVE:
            raise RequestError("压缩后超过 96 MiB，请减少世界或输入条件的数量。", 413)
        return data.getvalue()


def shapes(worlds, catalog):
    yield "ego.ply", vehicle_asset("ego")
    yield "npc.ply", vehicle_asset("npc", FRONT_HALF_EXTENTS)
    for i, expected in enumerate(worlds):
        w = catalog[expected["id"]]
        if expected != metadata(w):
            raise ValueError("world, origin or version changed")
        for role in ("mesh", "points"):
            yield f"w{i}-{role}.ply", w.geometry(role == "mesh")


def metadata(world):
    meta = description(world)
    source = world.manifest.get("source")
    if meta["title"] == world.key and isinstance(source, dict):
        # Use the catalog's display convention without exporting paths or
        # the original source manifest.
        dataset = str(source.get("dataset") or "").split()
        tag = str(source.get("source_id") or "")
        if dataset and re.fullmatch(r"[\w.-]{1,40}", dataset[0]) and re.fullmatch(r"[\w-]{1,24}", tag):
            meta["title"] = dataset[0] + " " + tag
    return dict(id=world.key, version=world.version, **meta)


def render(web, raw):
    return standalone(
        web,
        raw,
        "study",
        [
            "preview/offline.bundle.js",
            "world.js",
            "review-io.js",
            "study-io.js",
            "study-player.js",
            "study.js",
        ],
    )
