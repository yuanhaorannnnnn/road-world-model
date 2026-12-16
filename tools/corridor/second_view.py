"""Compare frozen paint predictions to an unused orthophoto without refitting.

The observation is an image-space contrast peak, not a survey control point.
The peak detector never receives predicted offsets. Re-run association for
the negative controls so a shifted prediction can match a different line.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

from .diagnostics import residual


NATIVE = .1
WIDTH = 384
SHIFTS = (("reference",0.), ("left_shift",1.), ("right_shift",-1.))
ACROSS = np.round(np.arange(160,-161,-1)*NATIVE,5)
ALONG = np.round(np.arange(-16,17)*NATIVE,5)


def chip_bounds(axis, station):
    centre=np.round(axis.at(station),1)
    return np.round(np.r_[centre-WIDTH*.5*NATIVE,centre+WIDTH*.5*NATIVE],1)


def sample(axis, station, archival_rgb, bounds):
    """EPSG:2056 East and North; bounds are outside pixel edges, north up."""
    if archival_rgb.shape!=(WIDTH,WIDTH,3) or archival_rgb.dtype!=np.uint8:
        raise ValueError("Unexpected orthophoto dimensions or depth")
    box=np.asarray(bounds,dtype=float)
    if not np.allclose(box,chip_bounds(axis,station),atol=1.e-6,rtol=0.):
        raise ValueError("Mismatched section and image bounds")
    xy=axis.strip(station+ALONG, ACROSS)
    uv=(xy-box[[0,3]])*np.array([1.,-1.])/NATIVE-.5
    if uv.min()<0 or uv.max()>=WIDTH-1:
        raise ValueError("Section leaves the available photograph")
    return cv2.remap(archival_rgb,uv.astype("f4"),None,cv2.INTER_LINEAR)


def _peaks(image,ink):
    r,g,b=gaussian_filter1d(image.astype("f4"),1.35,axis=1).transpose(2,0,1)
    lum=.25*r+.6*g+.15*b
    amber=np.minimum(r,g)-b
    neutral=np.abs(r-b)+np.abs(g-.5*(r+b))*.5
    if ink=="white":
        value=lum
        valid=(neutral<42)&(amber<22)&(lum>72)
    else:
        value=.45*lum+.85*amber
        valid=(amber>15)&(r>68)&(g>64)
    blurred=gaussian_filter1d(value,.5,axis=0)
    shoulders=np.maximum(blurred[:-14]+blurred[1:-13]+blurred[2:-12],
                         blurred[14:]+blurred[13:-1]+blurred[12:-2])/3.
    contrast=blurred[7:-7]-shoulders
    if ink=="white":
        contrast-=.22*neutral[7:-7]
    middle=contrast[2:-2]
    good=(valid[9:-9] & (middle>=contrast[1:-3]) & (middle>contrast[3:-1])
        & (middle>(16 if ink=="white" else 12))
        & (middle-.5*(contrast[:-4]+contrast[4:])>6.))
    rows,cols=np.nonzero(good[:,4:-4])
    rows+=2
    cols+=4
    v=contrast[rows,cols]
    a=contrast[rows-1,cols]
    b=contrast[rows+1,cols]
    shift=np.clip(.5*(b-a)/np.maximum(2*v-a-b,1.e-5),-.5,.5)
    return cols,ACROSS[rows+7]-NATIVE*shift,v


def detect(image):
    """Blind, full-width contrast ridges. No manual anchors or model input."""
    if image.shape!=(len(ACROSS),len(ALONG),3) or image.dtype!=np.uint8:
        raise ValueError("Unexpected transverse sample array")
    detected=[]
    for ink in ("white","yellow"):
        cols,x,score=_peaks(image,ink)
        # Consolidate peaks on the same paint line. A column cannot vote twice.
        active=np.ones(len(x),bool)
        for _ in range(len(x)):
            if int(active.sum())<6:
                break
            candidates=np.arange(-15.1,15.101,.05)
            pairs=np.abs(x[active,None]-candidates)<.135
            counts=np.zeros((len(ALONG),len(candidates)),bool)
            np.logical_or.at(counts,cols[active],pairs)
            support=counts.sum(axis=0)
            if support.max()<6:
                break
            quality=np.sum(pairs*score[active,None],axis=0)
            centre=candidates[np.argmax(np.where(support==support.max(),quality,-1.))]
            ids=np.flatnonzero(active & (np.abs(x-centre)<.135))
            strongest=ids[np.lexsort((-score[ids],cols[ids]))]
            ids=strongest[np.unique(cols[strongest],return_index=True)[1]]
            location=float(np.median(x[ids]))
            active[np.abs(x-centre)<.25]=False
            mad=float(np.median(np.abs(x[ids]-location)))
            if mad>.10:
                continue
            detected.append(dict(ink=ink,location_m=location,samples=len(ids),
                  observed_m=x[ids].round(5).tolist(),along_m=ALONG[cols[ids]].tolist(),
                  median_contrast=float(np.median(score[ids])),mad_m=mad))
    return sorted(detected,key=lambda row:row["location_m"])


def predict(markings, station):
    values=[]
    for row in markings:
        if row["ink"] not in ("yellow","white"):
            continue
        q=np.asarray(row["samples"])
        if q[0,0]<=station<=q[-1,0]:
            values.append(dict(stripe=row["index"],ink=row["ink"],
                     left_m=float(np.interp(station,*q.T)),
                     stroke=any(a<=station<=b for a,b in row["strokes"])))
    return values


def associate(marks,candidates,shift):
    if not marks:
        return []
    m,n=len(marks),len(candidates)
    # Maximise cardinality first, then minimise the sum of absolute distances.
    forbidden=(m+1)*4.
    cost=np.full((m,n+m),forbidden)
    for i,mark in enumerate(marks):
        cost[i,n+i]=.5*forbidden
        for j,peak in enumerate(candidates):
            d=abs(mark["left_m"]+shift-peak["location_m"])
            if peak["ink"]==mark["ink"] and d<=1.6:
                cost[i,j]=d
    ii,jj=linear_sum_assignment(cost)
    rows=[]
    for i,j in zip(ii.tolist(),jj.tolist()):
        mark=marks[i]
        row=dict(stripe=mark["stripe"],expected_m=mark["left_m"]+shift)
        feasible=np.flatnonzero(cost[i,:n]<=1.6)
        if j<n:
            row.update(status="matched",peak=j,observed_m=candidates[j]["location_m"],
               error_m=row["expected_m"]-candidates[j]["location_m"],
               competing_peaks=[int(k)for k in feasible if k!=j and cost[i,k]<=cost[i,j]+.2])
        else:
            row.update(status="contested" if len(feasible) else "no_match")
        rows.append(row)
    return rows


def compare(image,markings,station,street):
    candidates=detect(image)
    marks=predict(markings,station)
    row=dict(station_m=float(station),street=street,predictions=marks,candidates=candidates,associations={})
    for name,shift in SHIFTS:
        deps=associate(marks,candidates,shift)
        errors=[r["error_m"]for r in deps if r["status"]=="matched"]
        row["associations"][name]=dict(pairs=deps,status="matched" if errors else
                "no_match" if marks else "no_reference",median_error_m=float(np.median(errors)) if errors else None)
    return row


def summary(chips):
    err=np.asarray([[chip["associations"][key]["median_error_m"] for key,_ in SHIFTS] for chip in chips],float)
    ok=np.isfinite(err).all(axis=1)
    supported=[{v["stripe"] for v in row["associations"]["reference"]["pairs"]
                 if v["status"]=="matched"} for row in chips]
    positions=[v for row in chips for v in row["associations"]["reference"]["pairs"]]
    return dict(requested=len(chips),reference_lines=len(positions),
        matched_lines=sum(map(len,supported)),
        alternatives=sum(bool(v.get("competing_peaks"))for v in positions),
        no_reference=sum(not row["predictions"]for row in chips),
        coverage={key:residual(err[:,i]) for i,(key,_) in enumerate(SHIFTS)},
        common_stations={key:residual(err[ok,i])for i,(key,_) in enumerate(SHIFTS)},
        lower_absolute_on_common={key:int((abs(err[ok,0])<abs(err[ok,i])).sum()) for i,(key,_)in enumerate(SHIFTS)if i})


def evaluate(folder,site,markings,first,projection):
    """Read the frozen image ledger; no fallback to another layer or date."""
    from .zurich import STREETS
    folder=Path(folder)
    meta=json.loads((folder/"index.json").read_bytes())
    sections=[float(v) for v in np.arange(25.,site.axis.length,50.)]
    if sections+[float(projection)]!=[c["station_m"]for c in meta["chips"]]:
        raise ValueError("Missing or reordered WMS sections")
    first_epoch,second_epoch=[],[]
    for j,row in enumerate(meta["chips"]):
        station=row["station_m"]
        key=STREETS[int(np.searchsorted(site.chapters,station,side="right")-1)]
        raw=(folder/row["file"]).read_bytes()
        if sha256(raw).hexdigest()!=row["sha256"]:
            raise ValueError("Changed WMS imagery")
        ortho=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        col=round(station*10)
        delta=col*.1-station
        original=first[:,col-16:col+17,:]
        scene=sample(site.axis,station,ortho[:,:,::-1],row["bounds"])
        first_epoch.append(compare(original,markings,station+delta,key))
        second_epoch.append(compare(scene,markings,station,key))
    both={}
    for label,data in [("source",first_epoch),("held",second_epoch)]:
        focused=data.pop()
        summary_by_road={name:summary([r for r in data if r["street"]==name]) for name in STREETS}
        both[label]=dict(summary=summary(data),roads=summary_by_road,rows=data,near_crossing=focused)
    valid=np.array([[r["associations"]["reference"]["median_error_m"]for r in data]
                    for data in [first_epoch,second_epoch]],float)
    shared=np.isfinite(valid).all(axis=0)
    return dict(schema="roadworld.orthophoto-comparison.v1",observable="colour_contrast_peak",
        chip_ledger_sha256=sha256((folder/"index.json").read_bytes()).hexdigest(),
        shared={k:residual(v[shared])for k,v in zip(("source","held"),valid)},**both)
