"""Local persistent scenario library for authored traffic plans (roadworld.scenario.v1)."""

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from threading import Lock
from uuid import uuid4

from . import traffic
from .model_hub import local
from .policy_check import digest, encode
from .protocol import RequestError, fields

SCHEMA = "roadworld.scenario.v1"
ID_RE = re.compile(r"^sc_[0-9a-f]{12}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_SCENARIOS = 1000


def _clean_tags(raw):
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > 16:
        raise RequestError("tags must be a list of at most 16 short strings")
    out = []
    for item in raw:
        if not isinstance(item, str):
            raise RequestError("each tag must be a string")
        text = item.strip()
        if text and len(text) <= 24 and text.isprintable() and text not in out:
            out.append(text)
    return out


class ScenarioLibrary:
    def __init__(self, root):
        self.root = Path(root).resolve() if root is not None else None
        self.lock = Lock()
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
        self._memory = {}

    def _summary(self, item):
        return {k: deepcopy(v) for k, v in item.items() if k != "traffic"}

    def _read_all(self):
        if self.root is None:
            return list(self._memory.values())
        items = []
        for p in self.root.glob("sc_*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if data.get("schema") == SCHEMA and ID_RE.fullmatch(str(data.get("id", ""))):
                    items.append(data)
            except (OSError, ValueError, TypeError):
                continue
        items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return items

    def list(self, *, world_id=None, world_version=None):
        with self.lock:
            items = self._read_all()
        if world_id is not None:
            items = [x for x in items if x.get("world_id") == world_id]
        if world_version is not None:
            items = [x for x in items if x.get("world_version") == world_version]
        return [self._summary(x) for x in items]

    def get(self, ident):
        if not isinstance(ident, str) or not ID_RE.fullmatch(ident):
            raise RequestError("invalid scenario id", 404)
        with self.lock:
            if self.root is None:
                item = self._memory.get(ident)
                if not item:
                    raise RequestError("scenario not found", 404)
                return deepcopy(item)
            path = self.root / f"{ident}.json"
            if not path.is_file():
                raise RequestError("scenario not found", 404)
            return json.loads(path.read_text(encoding="utf-8"))

    def create(self, body):
        if not isinstance(body, dict):
            raise RequestError("expected JSON object")
        fields(body, ("name", "desc", "tags", "world_id", "world_version", "traffic"))
        name = body.get("name")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 96 or not name.isprintable():
            raise RequestError("name must be 1..96 printable characters")
        desc = body.get("desc", "")
        if not isinstance(desc, str) or len(desc) > 280 or (desc and not desc.replace("\n", " ").isprintable()):
            raise RequestError("desc must be a string up to 280 characters")
        world_id = body.get("world_id")
        world_version = body.get("world_version")
        if not isinstance(world_id, str) or not world_id.strip() or len(world_id) > 128:
            raise RequestError("missing world_id")
        if not isinstance(world_version, str) or not SHA_RE.fullmatch(world_version):
            raise RequestError("invalid world_version")
        tags = _clean_tags(body.get("tags"))
        doc = traffic.document(body.get("traffic"))
        if doc.get("variants"):
            raise RequestError("select one traffic variant before saving to library")

        ident = f"sc_{uuid4().hex[:12]}"
        record = dict(
            schema=SCHEMA,
            id=ident,
            name=name.strip(),
            desc=desc.strip(),
            tags=tags,
            world_id=world_id,
            world_version=world_version,
            duration_s=float(doc["duration_s"]),
            npcs=len(doc["actors"]),
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            traffic=doc,
        )
        record["sha256"] = digest(encode(doc))

        with self.lock:
            existing = self._read_all()
            if len(existing) >= MAX_SCENARIOS:
                raise RequestError("scenario library full", 429)
            if self.root is None:
                self._memory[ident] = record
            else:
                target = self.root / f"{ident}.json"
                tmp = self.root / f".{ident}.tmp"
                tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                tmp.replace(target)
        return self._summary(record)

    def delete(self, ident):
        if not isinstance(ident, str) or not ID_RE.fullmatch(ident):
            raise RequestError("invalid scenario id", 404)
        with self.lock:
            if self.root is None:
                if ident not in self._memory:
                    raise RequestError("scenario not found", 404)
                del self._memory[ident]
                return {"deleted": ident}
            path = self.root / f"{ident}.json"
            if not path.is_file():
                raise RequestError("scenario not found", 404)
            path.unlink()
        return {"deleted": ident}


def handle(handler, method, path, params):
    local(handler, method)
    lib = handler.server.app.scenarios
    if not path and method == "GET":
        world_id = params.get("world", [None])[0]
        world_version = params.get("version", [None])[0]
        return handler._json(dict(scenarios=lib.list(world_id=world_id, world_version=world_version)))
    if not path and method == "POST":
        return handler._json(lib.create(handler._body(limit=2 * 1024 * 1024)), 201)
    if len(path) == 1 and method == "GET":
        return handler._json(lib.get(path[0]))
    if len(path) == 1 and method == "DELETE":
        return handler._json(lib.delete(path[0]))
    raise RequestError("unknown scenario endpoint", 404)
