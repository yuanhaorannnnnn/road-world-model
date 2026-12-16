"""Interpreted paint and independent-of-fit checks within the same orthophoto.

Anchor pairs express topology and expected locations. Alignment uses columns
away from fixed check stations, in metric road coordinates. Only detected
line peaks can become observations. A regularized dash is never a check.
"""
from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, median_filter

from .diagnostics import residual, intervals


@dataclass
class Stripe:
    ink: str
    width: float
    length: float
    gap: float
    knots: np.ndarray

    def offset(self, stations):
        return PchipInterpolator(*self.knots.T)(stations)

    @classmethod
    def read(cls, path):
        with Path(path).open("r", encoding="utf8") as f:
            rows = csv.DictReader(f)
            result = []
            for row in rows:
                knots = np.array(row["station_offset_pairs"].split(), float).reshape(-1,2)
                if (len(knots)<2 or np.any(np.diff(knots[:,0])<=0)
                        or row["ink"] not in ("white", "yellow", "red")):
                    raise ValueError("Invalid road marking controls")
                result.append(cls(row["ink"], float(row["width_m"]), float(row["stroke_m"]),
                                  float(row["space_m"]), knots))
            return result


def _detect(rgb, prior, color, cols):
    # Ten samples per metre both along and across the municipal reference.
    centre = np.rint((16-prior)*10).astype(int)
    row = np.clip(centre[np.newaxis,:]+np.arange(-16,17)[:,None],0,rgb.shape[0]-1)
    r,g,b = gaussian_filter1d(rgb[row, cols, :].astype(np.float32), 1.35, axis=1).transpose(2,0,1)
    luma = .25*r+.6*g+.15*b
    yellow = np.minimum(r,g)-b
    neutral = abs(r-b)+abs(g-(r+b)/2)*.5
    # Require contrast across *both* edges. Reject a single kerb edge or
    # the entire bright roof of a vehicle as evidence of a stripe.
    source = luma if color=="white" else .45*luma+yellow*.85
    peak = gaussian_filter1d(source, .5, axis=0)
    shoulders = np.maximum(peak[2:-12]+peak[1:-13]+peak[:-14],
                           peak[12:-2]+peak[13:-1]+peak[14:]) / 3
    contrast = peak[7:-7]-shoulders
    if color == "white":
        evidence = (neutral < 42) & (yellow<22) & (luma>72)
        contrast -= .22*neutral[7:-7]
    else:
        evidence = (yellow > 15) & (r>68) & (g>64)
    scores = np.where(evidence[7:-7], contrast, -np.inf)
    indices = np.argmax(scores,axis=0)
    quality = np.max(scores,axis=0)
    good = (quality > (16 if color=="white" else 12)) & (indices>0) & (indices<18)
    idx = np.clip(indices,1,17)
    c = np.arange(len(cols))
    a, v, b = contrast[idx-1,c], contrast[idx,c], contrast[idx+1,c]
    offset = np.clip(.5*(b-a)/np.maximum(2*v-a-b,1.e-5),-.5,.5)
    # Reject extended edges in glass, deep shadows and zebra crossings.
    good &= (v - .5*(contrast[np.clip(idx-2,0,18),c] + contrast[np.clip(idx+2,0,18),c]) > 6)
    locations = 16. - (centre + indices - 9 + offset) * .1
    locations[~good] = np.nan
    return locations, quality


def _regularized(s, prior, observed, held):
    keep = np.isfinite(observed) & ~held
    # A short streak is insufficient to move the line of a whole street.
    if keep.sum() < 10:
        return prior.copy()
    xs, ys = [], []
    bins = np.floor((s-s[0])/5).astype(int)
    for k in np.unique(bins):
        ok = keep & (bins==k)
        if ok.sum() < 7:
            continue
        residuals = observed[ok]-prior[ok]
        centre = np.median(residuals)
        if np.median(abs(residuals-centre)) > .14:
            continue
        xs.append(np.median(s[ok]))
        ys.append(np.clip(centre,-.65,.65))
    if not xs:
        return prior.copy()
    delta = np.interp(s, xs, ys)
    nearest = np.searchsorted(xs,s)
    gaps = np.minimum(abs(s-np.asarray(xs)[np.maximum(0,nearest-1)]),
                      abs(s-np.asarray(xs)[np.minimum(len(xs)-1,nearest)]))
    return prior + gaussian_filter1d(delta*np.clip(1.-np.maximum(gaps-8,0)/15.,0.,1.),18,mode="nearest")


def _painting(s, spec, observed, offset, held):
    if spec.gap == 0 or spec.length==0:
        return [(float(s[0]),float(s[-1]))]
    n = max(1,round(spec.length*10))
    period = max(2,n+round(spec.gap*10))
    base = (np.arange(len(s))%period)<n
    valid = np.isfinite(observed) & (abs(observed-offset)<.18) & ~held
    # Infer phase only within a section. Occluded intervals use that estimate.
    score = np.bincount(np.flatnonzero(valid)%period,minlength=period)
    phase = int(np.argmax([np.roll(score,-k)[:n].sum()for k in range(period)]))
    on = (np.arange(len(s))-phase)%period<n
    return [(a,b) for a,b in intervals(s,on) if b-a>.3]


def trace_one(spec, rgb, serial):
    cols = np.arange(round(spec.knots[0,0]*10),round(spec.knots[-1,0]*10)+1)
    s = cols*.1
    prior = spec.offset(s)
    held = abs(s % 50 - 25) <= 1.6
    if spec.ink == "red":
        observed = np.full(len(s),np.nan)
        offset = prior
    else:
        observed, _ = _detect(rgb,prior,spec.ink,cols)
        offset = _regularized(s,prior,observed,held)
    strokes = _painting(s,spec,observed,offset,held)
    take = np.unique(np.r_[np.arange(0,len(s),5),len(s)-1])
    record = dict(index=serial,ink=spec.ink,width=spec.width,
                  samples=np.column_stack([s[take],offset[take]]).round(4).tolist(),
                  strokes=np.round(strokes,2).tolist(),covered_samples=int((np.isfinite(observed)&~held).sum()),
                  eligible_samples=int((~held).sum()))
    checks = []
    for station in np.arange(25.,s[-1]+1.e-6,50.):
        if station < s[0] or spec.ink=="red":
            continue
        focus = np.abs(s-station) <= 1.2
        test = focus & np.isfinite(observed)
        delta = observed[test]-offset[test]
        note = "measured"
        if test.sum()<6:
            note = "insufficient_contrast"
        elif np.median(abs(delta-np.median(delta))) > .10:
            note = "ambiguous_peak"
        if note=="measured":
            error = float(-np.median(delta))
            ref = float(np.interp(station,s,offset))
            result = dict(prediction_m=ref,observed_equivalent_m=ref-error,error_m=error,
                          measured_s_m=s[test].round(3).tolist(),measured_offsets_m=observed[test].round(4).tolist())
        else:
            result = {}
        checks.append(dict(stripe=serial,ink=spec.ink,station_m=float(station),status=note,
                           samples=int(test.sum()),**result))
    return record,checks


def trace_markings(specifications, rgb, length, output):
    result, checks = [], []
    for index, spec in enumerate(specifications):
        row, holdout = trace_one(spec, rgb, index)
        result.append(row)
        checks.extend(holdout)
    stations = []
    for s in np.arange(25.,length,50.):
        rows = [r for r in checks if r["station_m"]==s]
        values = [r["error_m"] for r in rows if r["status"]=="measured"]
        stations.append(dict(station_m=float(s), measurements=rows,
            status="measured" if values else ("insufficient" if rows else "no_reference"),
            median_error_m=float(np.median(values)) if values else None))
    e = np.array([s["median_error_m"] for s in stations],float)
    report = dict(schema="roadworld.paint-review.v1", interval_m=50,
        first_m=25, excluded_from_refinement_radius_m=1.6, observation_radius_m=1.2,
        basis="same_orthophoto_manual_priors_held_columns", stations=stations,
        reference=residual(e), left_shift=residual(e+1.), right_shift=residual(e-1.))
    output = Path(output)
    output.mkdir(exist_ok=True,parents=True)
    (output/"markings.json").write_text(json.dumps(result,allow_nan=False,separators=(",",":")))
    (output/"marking-review.json").write_text(json.dumps(report,allow_nan=False,indent=1))
    return result,report
