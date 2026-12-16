"""Bind two acquisitions of the same roads without adjusting the model.

The audit is replayable from the installed world without rasterio, the
survey archives, a network connection, a GPU, or re-running dynamics. The
north-up chips are the human-readable context. Keep the actual two sets of
classifier input bytes separately: float32 remapping within different image
windows is not, in general, bit-exact.
"""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from roadworld.scene import file_sha256
from roadworld.district.geometry import verified
from . import second_view as protocol


SCHEMA="roadworld.paint-audit.v1"
EPOCHS=("source","held")
REPORT="roadworld.orthophoto-comparison.v1"


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _record(folder,name):
    asset=folder/name
    return dict(key="evidence/"+name,sha256=file_sha256(asset),bytes=asset.stat().st_size)


def _strip(rows):
    """Pack a pair of strips per section as a single lossless image."""
    arrays=np.asarray(rows)
    count,epochs,across,along,channels=arrays.shape
    if (epochs,across,along,channels)!=(2,len(protocol.ACROSS),len(protocol.ALONG),3):
        raise ValueError("Unexpected observation layout")
    return arrays.transpose(2,0,1,3,4).reshape(across,count*epochs*along,channels)


def _extract(raw,count):
    across,along=len(protocol.ACROSS),len(protocol.ALONG)
    with Image.open(BytesIO(raw)) as image:
        if (image.format!="PNG" or image.mode!="RGB" or image.size!=(count*2*along,across)):
            raise ValueError("Unexpected observation image")
        return np.asarray(image).reshape(across,count,2,along,3).transpose(1,2,0,3,4)


def view_grid(axis,station,bounds):
    """Pixel edge coordinates and left-offset vectors at each sample."""
    position=station+protocol.ALONG
    scale=np.array([1.,-1.])/protocol.NATIVE
    centre=(axis.at(position)-np.asarray(bounds)[[0,3]])*scale
    direction=axis.left(position)*scale
    return np.column_stack([centre,direction]).round(9).tolist()


def _frozen_files(site,paint,divider):
    return {"OrthoRGBZHWMS-capabilities.xml":site.root/"sources/OrthoRGBZHWMS-capabilities.xml",
           "shore_axes.geojson":site.root/"data/shore_axes.geojson",
           "strip.npy":paint/"strip.npy","markings.json":paint/"markings.json",
           "marking-review.json":paint/"v1/marking-review.json",
           "divider.json":divider,"second_view.py":Path(protocol.__file__)}


def prepare(folder,site,paint,divider,out,*,expected_protocol,expected_report):
    """Offline build. Require the protected ledger and pre-existing result."""
    import cv2
    plan=folder/"protocol.json"
    ledger=folder/"index.json"
    report=folder/"comparison.json"
    if file_sha256(plan)!=expected_protocol or file_sha256(report)!=expected_report:
        raise ValueError("Different paint protocol or result")
    data=json.loads(plan.read_bytes())
    index=json.loads(ledger.read_bytes())
    findings=json.loads(report.read_bytes())
    assets={Path(k).name:v for k,v in data["files"].items()}
    paths=_frozen_files(site,paint,divider)
    if (len(assets)!=len(data["files"]) or assets!={k:file_sha256(v) for k,v in paths.items()}
            or expected_protocol!=index["protocol_sha256"] or data["layer"]!=index["layer"]
            or data["size"]!=protocol.WIDTH or data["step"]!=protocol.NATIVE
            or findings["schema"]!=REPORT or findings["chip_ledger_sha256"]!=file_sha256(ledger)):
        raise ValueError("Frozen sources, acquisition or detector changed")
    previous=np.load(paths["strip.npy"],mmap_mode="r")
    events=json.loads(divider.read_bytes())
    projection=events["runs"]["approach"][0]["survey_m"]
    chips=index["chips"]
    expected=np.arange(25.,site.axis.length,50.).tolist()+[projection]
    if ([r["station_m"]for r in chips]!=expected or
            [dict(station_m=r["station_m"],file=r["file"],bounds=r["bounds"])for r in chips]!=data["chips"]):
        raise ValueError("Missing, reordered or misplaced sections")
    out.mkdir(exist_ok=False,parents=True)
    grid=np.arange(protocol.WIDTH)*protocol.NATIVE+.5*protocol.NATIVE
    xy=np.stack(np.meshgrid(grid,grid[::-1]),axis=-1)
    pixels=[]
    maps=[]
    anchors=[]
    with site.photos() as photos:
        for i,chip in enumerate(chips):
            distance=chip["station_m"]
            bounds=chip["bounds"]
            # Only fixed filenames are read, never paths supplied by the server.
            if chip["file"]!=f"view-{i:03d}.png":
                raise ValueError("Unexpected acquisition filename")
            raw=verified(folder,dict(key=chip["file"],bytes=chip["bytes"],sha256=chip["sha256"]))
            with Image.open(BytesIO(raw)) as im:
                if im.format!="PNG" or im.size!=(protocol.WIDTH,)*2:
                    raise ValueError("Unexpected imagery size")
            rgb=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
            held=protocol.sample(site.axis,distance,rgb,bounds)
            j=round(distance/protocol.NATIVE)
            source=previous[:,j-16:j+17]
            pixels.append([source,held])
            asset=dict(station_m=distance)
            visual,valid=photos.sample(xy+np.asarray(bounds[:2]))
            if not valid.all():
                raise ValueError("Original orthophoto does not cover section")
            for tag in EPOCHS:
                key=f"{tag}-{i:03d}.png"
                if tag=="source":
                    Image.fromarray(visual).save(out/key)
                else:
                    (out/key).write_bytes(raw)
                asset[tag]=_record(out,key)
            maps.append(asset)
            anchors.append(dict(bounds=bounds,source=view_grid(site.axis,j*protocol.NATIVE,bounds),
                                held=view_grid(site.axis,distance,bounds)))
    Image.fromarray(_strip(pixels)).save(out/"strips.png")
    shutil.copyfile(paths["markings.json"],out/"markings.json")
    analysis=dict(schema=SCHEMA,files=assets,result_sha256=expected_report,
                  protocol_sha256=expected_protocol,ledger=index,findings=findings,
                  crossing_stripe=events["stripe"],along_m=protocol.ALONG.tolist(),
                  pixel_m=protocol.NATIVE,grids=anchors)
    (out/"analysis.json").write_bytes(_canonical(analysis))
    meta=dict(schema=SCHEMA,regular=len(chips)-1,analysis=_record(out,"analysis.json"),
              observations=_record(out,"strips.png"),markings=_record(out,"markings.json"),sections=maps)
    audit=replay(meta,lambda row:verified(out.parent,row))
    (out.parent/"inspection.json").write_bytes(_canonical(meta))
    return audit


def replay(meta,read):
    """Re-detect and independently rematch all three models for both epochs."""
    data=json.loads(read(meta["analysis"]))
    count=meta["regular"]+1
    if data["schema"]!=SCHEMA or len(meta["sections"])!=count or len(data["grids"])!=count:
        raise ValueError("Bad comparison inventory")
    marks=json.loads(read(meta["markings"]))
    images=_extract(read(meta["observations"]),count)
    old=data["findings"]
    if old["schema"]!=REPORT or data["result_sha256"]!=sha256(_canonical(old)).hexdigest():
        raise ValueError("Different audit result")
    recomputed={}
    for k,epoch in enumerate(EPOCHS):
        expected=old[epoch]
        sections=expected["rows"]+[expected["near_crossing"]]
        rows=[]
        if len(sections)!=count:
            raise ValueError("Missing section result")
        for i,section in enumerate(sections):
            distance=meta["sections"][i]["station_m"]
            if epoch=="source":
                distance=round(distance*10)*.1
            if (abs(section["station_m"]-distance)>1e-8 or
                    data["ledger"]["chips"][i]["sha256"]!=meta["sections"][i]["held"]["sha256"]):
                raise ValueError("Mismatched observation")
            rows.append(protocol.compare(images[i,k],marks,distance,section["street"]))
        near=rows.pop()
        roads={name:protocol.summary([row for row in rows if row["street"]==name])
               for name in sorted({row["street"]for row in rows})}
        recomputed[epoch]=dict(summary=protocol.summary(rows),roads=roads,rows=rows,near_crossing=near)
    valid=np.asarray([[r["associations"]["reference"]["median_error_m"]
                       for r in recomputed[epoch]["rows"]] for epoch in EPOCHS],float)
    common=np.isfinite(valid).all(axis=0)
    shared={epoch:protocol.residual(v[common])for epoch,v in zip(EPOCHS,valid)}
    result=dict(schema=REPORT,observable="colour_contrast_peak",chip_ledger_sha256=old["chip_ledger_sha256"],
                shared=shared,**recomputed)
    fingerprint=sha256(_canonical(result)).hexdigest()
    if fingerprint!=data["result_sha256"]:
        raise ValueError("Observation replay differs from frozen results")
    return dict(result_sha256=fingerprint,sections=meta["regular"],additional_crossing_views=1,
                experiments=count*2*3,summary={tag:recomputed[tag]["summary"] for tag in EPOCHS})


def iter_assets(meta):
    yield from (meta["analysis"],meta["observations"],meta["markings"])
    for row in meta["sections"]:
        yield row["source"]
        yield row["held"]


def install(folder,city,site,divider):
    """Copy inputs only after confirming the exact crossing and axis."""
    meta=json.loads((folder/"inspection.json").read_bytes())
    data=json.loads(verified(folder,meta["analysis"]))
    audit=replay(meta,lambda row:verified(folder,row))
    if (data["files"]["shore_axes.geojson"]!=file_sha256(site.data/"shore_axes.geojson")
            or data["files"]["divider.json"]!=file_sha256(divider)
            or data["files"]["markings.json"]!=meta["markings"]["sha256"]
            or data["files"]["second_view.py"]!=file_sha256(Path(protocol.__file__))):
        raise ValueError("Inspection refers to another input or algorithm")
    (city/"evidence").mkdir()
    for row in iter_assets(meta):
        if len(row["key"].split("/"))!=2 or row["key"].split("/")[0]!="evidence":
            raise ValueError("Unexpected observation key")
        raw=verified(folder,row)
        with (city/row["key"]).open("xb")as stream:
            stream.write(raw)
    proof=dict(held=audit["summary"]["held"],source=audit["summary"]["source"],
               result_sha256=audit["result_sha256"],protocol_sha256=data["protocol_sha256"],
               ledger_sha256=data["findings"]["chip_ledger_sha256"],layer=data["ledger"]["layer"],
               provider=data["ledger"]["provider"],acquisition=data["ledger"]["acquisition"])
    sources={"inspection/"+r["file"]:dict(url=r["url"],dataset=proof["provider"],
                                         sha256=r["sha256"],layer=proof["layer"])
             for r in data["ledger"]["chips"]}
    return meta,proof,sources
