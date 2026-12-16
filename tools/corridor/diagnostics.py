"""Explicit denominators for spatial audit. Unobservable rows are kept."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from roadworld.scene import RoadSurface


def residual(delta):
    delta = np.asarray(delta, float)
    mask = np.isfinite(delta)
    stats = dict(requested=int(delta.size), supported=int(mask.sum()), missing=int((~mask).sum()))
    if mask.any():
        d = delta[mask]
        p50, p95, p99, worst = np.percentile(np.abs(d), [50,95,99,100])
        stats.update(mean_signed_m=float(d.mean()), mae_m=float(abs(d).mean()),
                     median_abs_m=float(p50), p95_abs_m=float(p95), p99_abs_m=float(p99),
                     max_abs_m=float(worst))
    return stats


def intervals(stations, flag):
    edge = np.diff(np.r_[False, flag, False].astype(np.int8))
    return [[float(stations[a]),float(stations[b-1])] for a,b in
            zip(np.flatnonzero(edge > 0), np.flatnonzero(edge < 0))]


@njit(cache=True)
def _height_query(xy, vertices, faces):
    """Topmost recorded triangle. Can include vehicles, trees and overpasses."""
    z = np.full(len(xy), -np.inf)
    for ia, ib, ic in faces:
        a, b, c = vertices[ia], vertices[ib], vertices[ic]
        ux, uy = b[0]-a[0], b[1]-a[1]
        vx, vy = c[0]-a[0], c[1]-a[1]
        det = ux*vy-uy*vx
        if abs(det) < 1.e-9:
            continue
        xmin, xmax = min(a[0],b[0],c[0]), max(a[0],b[0],c[0])
        ymin, ymax = min(a[1],b[1],c[1]), max(a[1],b[1],c[1])
        for i in range(len(xy)):
            x,y = xy[i,0],xy[i,1]
            if x<xmin or y<ymin or x>xmax or y>ymax:
                continue
            s = ((x-a[0])*vy-(y-a[1])*vx)/det
            t = (ux*(y-a[1])-uy*(x-a[0]))/det
            if s>=0 and t>=0 and s+t<=1:
                z[i] = max(z[i], a[2]+s*(b[2]-a[2])+t*(c[2]-a[2]))
    return z


def photogrammetry_sample(tiles, xy, level):
    """Intersect vertical rays with actual triangles rather than volume bounds."""
    import shapely
    result = np.full(len(xy),-np.inf)
    keys = [k for k in sorted(tiles.selected) if k.level == level]
    if keys:
        spatial = shapely.STRtree(shapely.points(xy))
        for k in keys:
            indices = spatial.query(shapely.box(*tiles.selected[k].bbox).buffer(.2))
            if not len(indices):
                continue
            for p in tiles.read(k):
                z = _height_query(xy[indices], p.enu.astype(np.float64), p.faces)
                result[indices] = np.maximum(result[indices],z)
    result[~np.isfinite(result)] = np.nan
    return result


def surface_audit(site, guide, origin, package, outside, out):
    """Check excluded ground points, separated by holdout type and swath."""
    package = Path(package)
    surface = RoadSurface(package/"coverage.npz")
    check = np.load(Path(outside)/"checkpoints.npy")
    group = np.load(Path(outside)/"test_types.npy")
    train = np.load(Path(outside)/"train.npy", mmap_mode="r")
    flat = float(np.median(train["z"]))
    xy = np.column_stack([check["x"],check["y"]])
    z, _ = surface.heights(xy)
    delta = z-check["z"]
    flat_error = np.where(np.isfinite(z), flat-check["z"], np.nan)
    path = guide.axis
    dist, ids = cKDTree(path.xy-origin[:2]).query(xy, workers=2)
    station = guide.survey_station[ids]
    index = np.searchsorted(site.chapters[1:-1],station,side="right")
    en = xy.astype(float)+origin[:2]
    tile = en[:,0]//1000*10000 + en[:,1]//1000
    report = {"origin_lv95_ln02_m":origin.tolist(),"flat_relative_height_m":flat}
    rows = {}
    for kind, sel in (("all",np.ones(len(group),bool)),("centre_band_1m",dist<=1.0),
                      ("deck",check["class"]==17),("ground",check["class"]==2)):
        rows[kind] = {}
        for key, i in [("different_strip",1),("same_patch",2)]:
            take = sel & (group==i)
            rows[kind][key] = dict(fitted=residual(delta[take]), flat=residual(flat_error[take]))
    for what, values in (("chapter",index), ("survey_grid",tile)):
        report[what] = {str(int(n)):residual(delta[values==n]) for n in np.unique(values)}
    report["laser"] = rows
    err = np.nan_to_num(abs(delta),nan=-1)
    worst = np.argsort(-err)[:24]
    report["largest"] = [
        dict(check_index=int(i),station_m=float(station[i]),distance_to_route_m=float(dist[i]),
             observed_z_m=float(check["z"][i]),predicted_z_m=float(z[i]),signed_error_m=float(delta[i]),
             en_lv95_m=en[i].tolist(),classification=int(check["class"][i]),
             strip=int(check["strip"][i]),method=int(group[i]))
        for i in worst if np.isfinite(z[i])
    ]
    st = np.unique(np.r_[np.arange(0,path.length,.1), path.length])
    pos = path.strip(st,[-.795,0,.795],reach=1.)-origin[:2]
    z, n = surface.heights(pos)
    report["longitudinal"] = dict(samples=len(st), step_m=.1, guide_length_m=path.length,
        gaps_by_offset={k:intervals(st, ~np.isfinite(v))for k,v in zip(["-0.795","0","0.795"],z)},
        min_guide_z_m=float(np.nanmin(z[1])), max_guide_z_m=float(np.nanmax(z[1])))
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"survey_check.npz", measured=check, group=group, signed_error=delta,
                        station=station.astype("<f4"), distance=dist.astype("<f4"))
    (out/"surface.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    return report



def intersection_stats(stations, z, ground):
    mask = np.isfinite(z)
    paired = mask & np.isfinite(ground)
    dz = z[paired] - ground[paired]
    limits = np.round([dz.min(), dz.max()], 6).tolist() if len(dz) else None
    return dict(samples=int(mask.sum()), paired_samples=len(dz), height_m_range=limits,
                spans_m=intervals(stations, mask))


def drape_audit(folder, xy, stations, coverage, *, tables=("ground","buildings","details","shore","places")):
    """Cast vertical lines through the actual GLB faces at supplied XYs.

    Report all coincident layers separately. The uppermost recorded return
    need not be road: examples include overhead wires, bridges and canopies.
    This check is independent of the dynamics constructor and is not a swept
    volume or visibility certification.
    """
    from roadworld.district.geometry import primitives, verified
    folder=Path(folder)
    layers=defaultdict(lambda:np.full(len(stations),-np.inf))
    import shapely
    spatial=shapely.STRtree(shapely.points(xy))
    ground,_=RoadSurface(coverage).heights(xy)
    for key in tables:
        records=json.loads((folder/(key+".json")).read_bytes())
        for row in records.values():
            lo,hi=np.asarray(row["bounds"])[:,:2]
            indices=spatial.query(shapely.box(*(lo-.003),*(hi+.003)))
            if not len(indices):
                continue
            for part in primitives(verified(folder,row)):
                field=layers[f"{key}/{part.label}"]
                probe=_height_query(xy[indices],part.xyz.astype("f8"),part.indices.astype("i4"))
                field[indices]=np.maximum(field[indices],probe)
    for field in layers.values():
        field[~np.isfinite(field)]=np.nan
    primary=layers["ground/Asphalt"]
    report={"samples":len(ground),"road_minus_contact_m":residual(primary-ground),
            "asphalt_missing":intervals(stations,~np.isfinite(primary)),"intersections":{}}
    for tag,z in sorted(layers.items()):
        mask=np.isfinite(z)
        if not mask.any():
            continue
        report["intersections"][tag]=intersection_stats(stations,z,ground)
    return report, dict(**layers, contact=ground, xy=xy, stations=stations)
