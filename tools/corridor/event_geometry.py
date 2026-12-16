"""Audit a stored trajectory against an independently addressable divider.

Shifts move the registration hypothesis, never the car or controller.
This is a geometry control, not another manoeuvre or a dynamics rerun.
"""
from __future__ import annotations

import numpy as np
import shapely


def first_crossing(time,s,lateral,reference):
    delta=lateral-reference
    valid=np.isfinite(delta)
    down=np.flatnonzero(valid[1:]&valid[:-1]&(delta[:-1]>0)&(delta[1:]<=0))
    if not len(down):
        return {"state":"no_crossing" if valid.all() else "insufficient"}
    i=int(down[0])
    f=float(delta[i]/(delta[i]-delta[i+1]))
    def interpolate(q):
        return float((1.-f)*q[i]+f*q[i+1])
    return dict(state="crossed",time_s=interpolate(time),survey_m=interpolate(s),
                left_m=interpolate(lateral),frame_pair=[i,i+1])


def examine(report,axis,origin,stripe,review,*,shifts=(0.,1.,-1.)):
    anchors=[item for row in review["stations"] for item in row["measurements"]
             if item["stripe"]==stripe["index"] and item["status"]=="measured"]
    st=np.asarray([a["station_m"]for a in anchors])
    delta=np.asarray([a["error_m"] for a in anchors])
    observed=np.asarray([a["observed_equivalent_m"] for a in anchors])
    knots=np.array(stripe["samples"])
    basis=shapely.LineString(axis.xy)
    result={"schema":"roadworld.crossing-audit.v1","basis":"npc_center_v_interpreted_divider",
            "stripe":stripe["index"],"ink":stripe["ink"],"references":anchors,"runs":{}}
    # The driven lane and municipal axis have different origins and normals.
    # Store the actual local divider tangent frame used by the spatial test.
    metre,offset=knots.T
    centre=axis.project(metre,offset)-origin[:2]
    result["divider"]=dict(columns=["survey_m","x_m","y_m","left_x","left_y"],
                           samples=np.column_stack((metre,centre,axis.left(metre))).round(7).tolist(),
                           strokes=stripe["strokes"])
    for mode,trial in report["runs"].items():
        samples=trial["frames"]
        pts=np.asarray([v["npc"][:2]for v in samples])+origin[:2]
        times=np.asarray([v["t"]for v in samples])
        station=shapely.line_locate_point(basis,shapely.points(pts))
        left=(axis.left(station)*(pts-axis.at(station))).sum(axis=1)
        fit=np.interp(station,*knots.T,left=np.nan,right=np.nan)
        runs=[]
        for shift in shifts:
            row=first_crossing(times,station,left,fit+shift)
            row.update(shift_m=shift,trajectory_sha256=trial["trajectory_sha256"])
            if row["state"]=="crossed":
                s=row["survey_m"]
                row["on_painted_stroke"]=any(a<=s<=b for a,b in stripe["strokes"])
                j=int(np.searchsorted(st,s))
                if 0<j<len(st):
                    row["bracket_m"]=st[j-1:j+1].tolist()
                    row["relative_to_linear_interpolation_m"]=row["left_m"]-float(np.interp(s,st,observed))
                    row["bracket_errors_m"]=(delta[j-1:j+1]+shift).tolist()
                    row["on_site_observation"]=False
            runs.append(row)
        result["runs"][mode]=runs
    return result
