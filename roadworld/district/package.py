"""Version-pinned urban blocks. Asset requests use a digest, never a path.

The small, hashed road package binds the catalogue. The catalogue binds
each self-contained file. Serving a poster never parses a mesh, importing
a district never loads Blender, and a changed tile cannot be substituted
after the user opens a session.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import re

from .geometry import checked_path, verified


SCHEMA = "roadworld.district.v1"
AUDIT = "roadworld.paint-audit.v1"
MAX_CATALOGUE = 48*1024**2
INDEX = "district.json"
CITY = "city"
KINDS = {
    ".glb": "model/gltf-binary",
    ".jpg": "image/jpeg",
    ".hdr": "image/vnd.radiance",
    ".bin": "application/octet-stream",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
}
DIGEST = re.compile(r"[0-9a-f]{64}")
ASSET = re.compile(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+\.(glb|jpg|hdr|bin|json|png)")


def _number(a):
    return type(a) in (float, int) and abs(a)<1.e30 and math.isfinite(a)


def _vector(a,n):
    return isinstance(a,list) and len(a)==n and all(_number(x) for x in a)


def _bounds(a,n):
    return (isinstance(a,list) and len(a)==2 and _vector(a[0],n) and _vector(a[1],n)
            and all(x<=y for x,y in zip(*a)))


def validate(manifest):
    meta = manifest.get("district")
    rgb = manifest.get("rgb",{})
    files = manifest.get("derived_sha256")
    if (not isinstance(meta,dict) or meta.get("schema")!=SCHEMA or not isinstance(rgb,dict)
            or rgb.get("renderer")!="district" or not isinstance(files,dict)):
        raise ValueError("missing measured district descriptor")
    if not {INDEX,"poster.jpg"}.issubset(files) or not all(
            isinstance(files[k],str) and DIGEST.fullmatch(files[k]) for k in (INDEX,"poster.jpg")):
        raise ValueError("district requires a bound catalogue and poster")
    if (not isinstance(meta.get("label"),str) or not meta["label"].strip()
            or not _number(meta.get("survey_length_m")) or meta["survey_length_m"]<=0.
            or not _number(meta.get("entry_m")) or not 0<=meta["entry_m"]<=meta["survey_length_m"]
            or not isinstance(meta.get("chapters"),list) or not meta["chapters"]
            or any(not isinstance(c,str) or not c.strip() for c in meta["chapters"])
            or type(meta.get("asset_count")) is not int or meta["asset_count"]<=0
            or type(meta.get("asset_bytes")) is not int or meta["asset_bytes"]<=0
            or manifest.get("default_path")!="route"
            or not isinstance(manifest.get("source"),dict)
            or manifest["source"].get("synthetic") is not False):
        raise ValueError("invalid district bounds, provenance or counts")
    return meta


def _distinct(pairs):
    result = dict(pairs)
    if len(result)!=len(pairs):
        raise ValueError("Repeated catalogue field")
    return result


def linked_inputs(manifest):
    names = (manifest["calibration"],manifest["contact"]["mesh"],manifest["contact"]["coverage"],
             manifest["lidar"]["surface"])
    return {k:manifest["derived_sha256"][k] for k in names}


class Catalogue:
    def __init__(self, root, manifest, raw=None):
        self.root = Path(root).resolve()
        self.directory = self.root/CITY
        # An asset tree can be installed as a plain directory, not a link to
        # another library. Nested symlinks are also checked before each read.
        if self.directory.resolve()!=self.directory:
            raise ValueError("unexpected district root")
        self.meta = validate(manifest)
        if raw is None:
            size=checked_path(self.root,dict(key=INDEX)).stat().st_size
            if not 0<size<=MAX_CATALOGUE:
                raise ValueError("oversized district catalogue")
            raw = verified(self.root,dict(key=INDEX,bytes=size,sha256=manifest["derived_sha256"][INDEX]))
        if len(raw)>MAX_CATALOGUE or sha256(raw).hexdigest()!=manifest["derived_sha256"][INDEX]:
            raise ValueError("changed district catalogue")
        try:
            doc = json.loads(raw,object_pairs_hook=_distinct)
            json.dumps(doc,allow_nan=False)
        except (TypeError,ValueError,RecursionError) as exc:
            raise ValueError("invalid district JSON") from exc
        try:
            bound=linked_inputs(manifest)
        except (KeyError,TypeError) as exc:
            raise ValueError("invalid district road bindings") from exc
        if (not isinstance(doc,dict) or doc.get("schema")!=SCHEMA or doc.get("id")!=manifest.get("id")
                or doc.get("bindings")!=bound or doc.get("meta")!=self.meta):
            raise ValueError("district is attached to different road assets")
        self.raw,self.doc=raw,doc
        self.by_digest={}
        self.by_name={}
        try:
            self._validate()
        except (KeyError,IndexError,TypeError,AttributeError,OverflowError) as exc:
            raise ValueError("invalid district catalogue fields") from exc
        if doc["plates"]["cover"]["sha256"]!=manifest["derived_sha256"]["poster.jpg"]:
            raise ValueError("poster differs from district cover")
        if ("provenance.json" in manifest["derived_sha256"] and
                manifest["derived_sha256"]["provenance.json"]!=doc.get("proof",{}).get("source_inventory_sha256")):
            raise ValueError("unbound source inventory")

    def _add(self,row,extensions):
        key = row["key"]
        size = row["bytes"]
        digest = row["sha256"]
        if (not isinstance(key,str) or not ASSET.fullmatch(key) or key in self.by_name
                or not key.endswith(extensions) or type(size) is not int or not 1<=size<=64*1024**2
                or not isinstance(digest,str) or not DIGEST.fullmatch(digest)):
            raise ValueError("invalid or duplicate district asset")
        if key.endswith(".glb") and (
                not _bounds(row["bounds"],3) or type(row["faces"]) is not int or row["faces"]<1
                or type(row["vertices"]) is not int or row["vertices"]<3):
            raise ValueError("invalid district geometry")
        previous=self.by_digest.setdefault(digest,row)
        if size!=previous["bytes"] or Path(key).suffix!=Path(previous["key"]).suffix:
            raise ValueError("conflicting district digest")
        self.by_name[key]=row

    def _validate(self):
        doc=self.doc
        layers=doc["layers"]
        if not _vector(doc["origin"],3):
            raise ValueError("missing district origin")
        if not (_number(doc["light"]["azimuth_from_east_deg"]) and _number(doc["light"]["altitude_deg"])):
            raise ValueError("invalid district light")
        if not layers.get("ground"):
            raise ValueError("no surface blocks")
        for rows in layers.values():
            for row in rows:
                self._add(row,".glb")
        for levels in doc["trees"].values():
            if len(levels)!=3:
                raise ValueError("expected three tree levels")
            for row in levels:
                self._add(row,".glb")
        if not isinstance(doc["instances"],list):
            raise ValueError("invalid district trees")
        seen=set()
        for tree in doc["instances"]:
            if (not isinstance(tree["id"],str) or not tree["id"] or tree["id"] in seen
                    or tree["family"] not in doc["trees"] or not _vector(tree["base_m"],3)
                    or not _vector(tree["scale_m"],3) or min(tree["scale_m"])<=0
                    or not _number(tree["angle_rad"])):
                raise ValueError("invalid tree instance")
            seen.add(tree["id"])
        for row in doc["textures"].values():
            self._add(row,(".jpg",".hdr"))
        self._plates(doc["plates"])
        if "structures" in doc:
            from .structures import validate as check_structure_index
            check_structure_index(doc,self._add)
        if "elevations" in doc:
            from .elevations import validate_book
            validate_book(doc, self._add)
        self._tracks(doc["tracks"])
        proof = doc.get("proof", {})
        if "railway" in proof:
            from .track_sections import validate as check_tracks
            check_tracks(proof["railway"])
            self._add(proof["railway"]["index"], ".json")
            self._add(proof["railway"]["table"], ".bin")
            for tile in proof["railway"]["aerial"]["tiles"]:
                self._add(tile,".jpg")
        if "axis_sections" in proof:
            from .axis import validate
            validate(proof["axis_sections"], proof.get("branches"))
            self._add(proof["axis_sections"], ".bin")
        elif any("supplement_hits" in row for row in proof.get("branches", [])):
            raise ValueError("Missing axis sections")
        if "rig" in doc or "wheel_alignment" in doc.get("proof",{}):
            self._registration(doc)
        certificates=doc["experiment"].get("boundaries")
        if certificates is not None:
            from ..traversal import CHECKPOINTS, TIMING
            trial=doc["experiment"]["traverse"]
            self._add(certificates,".bin")
            count=certificates["rows"]
            if (certificates["schema"]!=CHECKPOINTS or type(certificates["stride"]) is not int
                    or certificates["stride"]!=32 or type(count) is not int
                    or count!=doc["tracks"]["traverse"]["rows"] or type(trial["decisions"]) is not int
                    or count!=trial["decisions"] or certificates["bytes"]!=count*32
                    or type(trial["physics_samples"]) is not int or trial["timing_ms"]!=TIMING
                    or any(type(t) is not int for t in trial["timing_ms"].values())
                    or not _number(trial["simulation_s"])
                    or abs((count-1)*TIMING["control"]-trial["simulation_s"]*1000)>.000001
                    or (trial["physics_samples"]-1)*TIMING["physics"]!=(count-1)*TIMING["control"]
                    or any(not _number(trial[k]) for k in ("start_m","target_m","requested_cruise_mps"))
                    or trial["target_m"]<=trial["start_m"] or trial["requested_cruise_mps"]<=0):
                raise ValueError("invalid traversal checkpoint table")
        if "inspection" in doc:
            self._inspection(doc["inspection"])
        self._pyramid(doc["survey"])
        chapters=doc["chapters"]
        if (not chapters or any(not isinstance(c,dict) for c in chapters)
                or [c["name"] for c in chapters]!=self.meta["chapters"]):
            raise ValueError("inconsistent chapters")
        start=0.
        for c in chapters:
            if (not _number(c["from_m"]) or not _number(c["to_m"]) or not _number(c["focus_m"]) or c["from_m"]!=start
                    or c["to_m"]<=start or not c["from_m"]<=c["focus_m"]<=c["to_m"]):
                raise ValueError("non-contiguous survey chapters")
            start=c["to_m"]
        if start!=self.meta["survey_length_m"]:
            raise ValueError("incorrect survey length")
        if (len(self.by_name)!=self.meta["asset_count"]
                or sum(r["bytes"]for r in self.by_name.values())!=self.meta["asset_bytes"]):
            raise ValueError("incomplete district table")

    def _plates(self,plates):
        if "cover" not in plates:
            raise ValueError("missing cover")
        for name,row in plates.items():
            self._add(row,".jpg")
            if "thumbnail" in row:
                thumb=row["thumbnail"]
                self._add(thumb,".jpg")
                if thumb["key"]!=f"stills/{name}.jpg":
                    raise ValueError("incorrect plate thumbnail")
            if (not _number(row["station"]) or not 0<=row["station"]<=self.meta["survey_length_m"]
                    or not isinstance(row["name"],str) or not row["name"]
                    or not _vector(row["size"],2)
                    or any(type(n) is not int or n<1 for n in row["size"])):
                raise ValueError("invalid plate location or image")
            pose=row.get("pose")
            if pose is not None:
                if (not _vector(pose["eye"],3) or not _vector(pose["target"],3)
                        or pose["eye"]==pose["target"] or not _number(pose["lens"])
                        or pose["lens"]<=0 or not _number(pose.get("shift",0))):
                    raise ValueError("invalid plate pose")
            if "compare" in row:
                other=plates[row["compare"]]
                a,b=row["size"],other["size"]
                if (not pose or pose!=other.get("pose") or "compare" in other
                        or not _vector(b,2) or a[0]*b[1]!=a[1]*b[0]):
                    raise ValueError("unmatched plate comparison")

    def _registration(self,doc):
        kit=doc["rig"]
        row=doc["proof"]["wheel_alignment"]
        track=doc["tracks"]["traverse"]
        sections=row["sections"]
        self._add(kit,".glb")
        self._add(sections,".bin")
        if (row["schema"]!="roadworld.hub-section.v1" or row["vehicle_sha256"]!=kit["sha256"]
                or row["sections_sha256"]!=sections["sha256"] or row["track_sha256"]!=track["sha256"]
                or type(row["rows"]) is not int or row["rows"]!=track["rows"]
                or sections["bytes"]!=32*row["rows"] or "w0x" not in track["columns"]
                or not _number(row["radius_m"]) or row["radius_m"]<=0
                or row["radius_m"]!=kit["roles"]["ego"]["radius_m"]
                or row["order"]!=["front_left","front_right","rear_left","rear_right"]):
            raise ValueError("Unbound vehicle registration")
        for name in ("physical_support","displayed_asphalt","road_minus_support"):
            check=row[name]
            a,b,c=[check[k] for k in ("requested","supported","missing")]
            if (any(type(n)is not int or n<0 for n in (a,b,c)) or a!=b+c or a!=track["rows"]*4
                    or b and (not _number(check["p95_abs_m"]) or check["p95_abs_m"]<0)):
                raise ValueError("Invalid wheel sample count")
            if name=="road_minus_support":
                continue
            if not b:
                if "worst" in check:
                    raise ValueError("Unobserved wheel position")
                continue
            worst=check["worst"]
            if (type(worst["control_index"])is not int or not 0<=worst["control_index"]<track["rows"]
                    or worst["wheel"]not in row["order"] or not _number(worst["seconds"])
                    or worst["seconds"]<0 or not _vector(worst["hub_m"],3)
                    or not _number(worst["surface_z_m"]) or not _number(worst["signed_m"])):
                raise ValueError("Invalid wheel position")

    def _tracks(self,tracks):
        for name in ("guide","traverse","approach","early_brake"):
            if name not in tracks:
                raise ValueError("missing district track")
        for name,row in tracks.items():
            self._add(row,".bin")
            columns=row["columns"]
            if (not isinstance(columns,list) or not 1<=len(columns)<=128 or
                    not all(isinstance(k,str) and re.fullmatch("[a-z][a-z0-9_]*",k) for k in columns)
                    or len(columns)!=len(set(columns)) or type(row["rows"]) is not int or row["rows"]<2
                    or row["rows"]*len(columns)*4!=row["bytes"]):
                raise ValueError("invalid track shape")
            if name=="guide":
                fields="survey station x y z yaw"
            else:
                fields="seconds station x y z qx qy qz qw speed steer throttle brake"
                if name in ("approach","early_brake"):
                    fields+=" ox oy oz oqx oqy oqz oqw gap offset"
            wheels={f"w{i}{axis}" for i in range(4) for axis in "xyz"}
            if wheels.intersection(columns) and not wheels.issubset(columns):
                raise ValueError("incomplete wheel centre coordinates")
            if columns[0]!=fields.split()[0] or not set(fields.split()).issubset(columns):
                raise ValueError("invalid track dimensions")

    def _inspection(self,doc):
        sections=doc["sections"]
        if (doc["schema"]!=AUDIT or type(doc["regular"]) is not int or doc["regular"]<1
                or not isinstance(sections,list) or len(sections)!=doc["regular"]+1):
            raise ValueError("invalid paint study")
        for key in ("analysis","markings","observations"):
            self._add(doc[key],".png" if key=="observations" else ".json")
        prior=-1.
        for i,a in enumerate(sections):
            s=a["station_m"]
            if (not _number(s) or not 0<=s<=self.meta["survey_length_m"]
                    or (i<doc["regular"] and prior>=s)):
                raise ValueError("unsorted inspection sections")
            prior=s
            for k in ("source","held"):
                self._add(a[k],".png")

    def _pyramid(self,survey):
        if (survey["schema"]!="roadworld.survey-pyramid.v1" or not isinstance(survey["nodes"],dict)
                or not isinstance(survey["roots"],list) or not survey["roots"]):
            raise ValueError("unsupported photographic hierarchy")
        nodes=survey["nodes"]
        seen=set()
        def visit(label,level):
            if (level>12 or not isinstance(label,str) or label not in nodes or label in seen):
                raise ValueError("ambiguous survey hierarchy")
            seen.add(label)
            node=nodes[label]
            levels=node["levels"]
            if not _bounds(node["box"],2) or not levels or levels[0]["level"]!=level:
                raise ValueError("invalid survey cell")
            last=level-1
            for row in levels:
                if (type(row["level"]) is not int or not last<row["level"]<=14
                        or (level<12 and row["level"]!=level)):
                    raise ValueError("invalid survey resolution")
                self._add(row,".glb")
                last=row["level"]
            if not isinstance(node["children"],list) or len(node["children"])>4:
                raise ValueError("invalid survey children")
            for child in node["children"]:
                visit(child,level+1)
        for root in survey["roots"]:
            visit(root,10)
        if len(seen)!=len(nodes):
            raise ValueError("unreferenced survey cell")

    def read(self,row):
        if self.by_name.get(row["key"])!=row:
            raise ValueError("unlisted district asset")
        return verified(self.directory,row)

    def verify_presence(self):
        for row in self.by_name.values():
            path=checked_path(self.directory,row)
            if path.stat().st_size!=row["bytes"]:
                raise ValueError(f"Size mismatch for {row['key']}")

    def fetch(self,digest):
        row=self.by_digest[digest]
        return self.read(row), KINDS[Path(row["key"]).suffix]


def handle(handler,params,world):
    """Query world and version have already passed App.select."""
    from ..protocol import RequestError
    if ("world" not in params or "version" not in params
            or params["world"]!=[world.key] or params["version"]!=[world.version]):
        raise RequestError("请指定世界和版本。",409)
    if not world.manifest.get("district"):
        raise RequestError("当前世界没有实景街区。",404)
    try:
        source=world.district
        if set(params)=={"world","version"}:
            return handler._write(200,source.raw,"application/json; charset=utf-8")
        if set(params)!={"world","version","asset"} or len(params["asset"])!=1:
            raise RequestError("请指定一个资源。")
        digest=params["asset"][0]
        if digest not in source.by_digest:
            raise RequestError("街区中没有这份资源。",404)
        data,mime=source.fetch(digest)
        return handler._write(200,data,mime,(("ETag",f'"{digest}"'),),
                              cache="private, max-age=31536000, immutable")
    except RequestError:
        raise
    except (KeyError,ValueError,TypeError,OSError) as exc:
        raise RequestError("街区文件不完整或已更改。请检查本地世界版本。",409) from exc
