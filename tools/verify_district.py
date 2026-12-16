"""Audit an installed district offline. No graphics context or WMS required.

    python -m tools.verify_district /path/to/world --traverse
    python -m tools.verify_district /path/to/world --takeover saved.json

The optional dynamics checks require the same vehicle backend as the
recorded world. A digest confirms recorded values, not an accuracy target.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from roadworld.district.geometry import primitives
from roadworld.engines import open_dynamics
from roadworld.takeover import Takeover, reproduce
from roadworld.worlds import read_package


def check_track(row,raw):
    v=np.frombuffer(raw,dtype="<f4").reshape(row["rows"],-1)
    keys=row["columns"]
    if not np.isfinite(v).all() or np.any(np.diff(v[:,0])<=0):
        raise ValueError(f"Discontinuous track {row['key']}")
    if keys[0]=="survey":
        if np.any(np.diff(v[:,keys.index("station")])<=0):
            raise ValueError("Station mapping cannot be inverted")
        return
    for prefix in ("q","oq"):
        rotation=[prefix+k for k in "xyzw"]
        if all(name in keys for name in rotation):
            norm=np.linalg.norm(v[:,[keys.index(name)for name in rotation]].astype(float),axis=1)
            if np.max(np.abs(norm-1.0))>2e-5:
                raise ValueError(f"Invalid vehicle orientation {row['key']}")
    if v[0,0]!=0:
        raise ValueError("Expected first sample at time zero")


def inventory(source):
    totals=Counter()
    table=source.doc.get("structures")
    if table:
        from roadworld.district.structures import ownership,audit as audit_structures
        counts=Counter()
        records={item["id"]:item for item in table["items"]}
    tracks={r["key"]:r for r in source.doc["tracks"].values()}
    for key,row in source.by_name.items():
        raw=source.read(row)
        totals["bytes"]+=len(raw)
        totals["files"]+=1
        if key in tracks:
            check_track(row,raw)
            totals["tracks"]+=1
        if not key.endswith(".glb"):
            continue
        if row==source.doc.get("rig"):
            totals["glb"]+=1
            totals["triangles_all_levels"]+=row["faces"]
            continue
        parts=primitives(raw)
        if table:
            counts.update(ownership(key,parts,records))
        if (row["faces"]!=sum(len(p.indices)for p in parts) or
                row["vertices"]!=sum(len(p.xyz)for p in parts) or
                row.get("materials",sorted({p.label for p in parts}))!=sorted({p.label for p in parts})):
            raise ValueError(f"Inconsistent geometry inventory {key}")
        extent=[np.min([p.xyz.min(0)for p in parts],0),np.max([p.xyz.max(0)for p in parts],0)]
        if np.max(np.abs(np.asarray(row["bounds"])-extent))>.003:
            raise ValueError(f"Inconsistent geometry bounds {key}")
        totals["glb"]+=1
        totals["triangles_all_levels"]+=row["faces"]
    report=dict(totals)
    if table:
        report["structures"]=audit_structures(table,counts,source.read(table["openings"]))
        record=table["source"]
        if record:
            provenance=json.loads((source.root/"provenance.json").read_bytes())
            if provenance.get("building-register")!=record:
                raise ValueError("Register edition differs from provenance")
    return report


def verify(package,*,traverse=False,takeover=None):
    world=read_package(Path(package),None)
    source=world.district
    data=source.doc
    result=dict(schema="roadworld.district-verification.v1",world=world.key,version=world.version,
                inventory=inventory(source),bindings=data["bindings"])
    if "profiles" in data.get("structures", {}):
        from tools.corridor.roof_sections import audit as audit_roofs
        result["roof_profiles"] = audit_roofs(
            data, source.read, json.loads((source.root/"provenance.json").read_bytes())
        )
    if "railway" in data.get("proof", {}):
        from tools.corridor.rail_checks import audit as audit_rail
        result["railway"] = audit_rail(
            data, source.read, json.loads((source.root/"provenance.json").read_bytes()))
    elif any("Railhead" in r.get("materials",[]) for r in data["layers"].get("ground",[])):
        raise ValueError("Missing track evidence")
    if "parking" in data.get("proof", {}):
        from tools.corridor.cycle_checks import measure as check_parking
        results = check_parking(data,source.read,json.loads((source.root/"provenance.json").read_bytes()))
        if results != data["proof"]["parking"]["support"]:
            raise ValueError("Parked bicycle reference heights differ from the published street")
        result["parking"] = dict(counts=data["proof"]["parking"]["counts"], support=results)
    elif "cycle stand" in data.get("summary", {}).get("fittings", {}):
        raise ValueError("Missing parking evidence")
    if "axis_sections" in data.get("proof", {}):
        from tools.corridor.axis_sections import audit as audit_sections
        result["axis_sections"] = audit_sections(
            data, source.read, world.read_asset(world.manifest["contact"]["coverage"]))
    if "rig" in data:
        from tools.corridor.rig_audit import measure
        record=data["proof"]["wheel_alignment"]
        measured,raw=measure(
            data,source.read,world.read_asset(world.manifest["contact"]["coverage"]))
        if source.read(record["sections"])!=raw or measured!={k:v for k,v in record.items() if k!="sections"}:
            raise ValueError("Wheel sections differ from stored heights")
        result["wheel_alignment"]=measured
    if "elevations" in data:
        from tools.corridor.elevation_audit import audit as audit_book
        result["elevations"]=audit_book(data["elevations"],source.read)
    if "inspection" in data:
        from tools.corridor.inspection import replay

        audit=replay(data["inspection"],source.read)
        bound=data["proof"]["second_view"]
        if (audit["result_sha256"]!=bound["result_sha256"] or
                any(audit["summary"][k]!=bound[k] for k in ("held","source"))):
            raise ValueError("Published inspection summary differs from observations")
        result["paint"]=audit
    if traverse or takeover is not None:
        engines=open_dynamics(package,expected_version=world.version)
        if traverse:
            settings=data["experiment"]["boundaries"]
            live=Takeover(world,engines,settings["rows"]-1)
            try:
                state=live.snapshot()
                while not state["ready"]:
                    state=live.request({"tick":state["tick"]})
                result["traverse"]=live.export()["result"]
                if not state["reference_match"] or state["terminal"]!="end_of_comparison":
                    raise ValueError("Run stopped before reaching the recorded trajectory end")
                result["matched_control_boundaries"]=settings["rows"]
                result["matched_display_rows"]=settings["rows"]
                result["matched_physics_samples"]=data["experiment"]["traverse"]["physics_samples"]
            finally:
                live.close()
        if takeover is not None:
            record=json.loads(Path(takeover).read_bytes())
            result["takeover"]=reproduce(world,engines,record)
    result["verified"]=True
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("world",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--traverse",action="store_true",help="Rerun the complete reference drive with physics")
    p.add_argument("--takeover",type=Path,help="Reproduce and compare an exported branch")
    args=p.parse_args()
    result=verify(args.world,traverse=args.traverse,takeover=args.takeover)
    raw=json.dumps(result,indent=2,allow_nan=False)
    if args.out:
        with args.out.open("x",encoding="utf-8")as dst:
            dst.write(raw+"\n")
    print(raw)


if __name__=="__main__":
    main()
