"""Fit finite discs to repeated, classified survey returns.

No triangle from a styled asset, inferred trim, signal or boat becomes a
sensor observation. Reserve the entire held-out road set also for this layer.
The airborne geometry does not establish clear sight lines from a car.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import shapely

from .cloud import sha256


def _xycode(data):
    # Preserve all four bytes of each coordinate; a float->decimal conversion
    # could let one of two duplicate samples across the holdout boundary.
    x = data["x"].astype("<f4",copy=False).view("<u4").astype(np.uint64)
    y = data["y"].astype("<f4",copy=False).view("<u4").astype(np.uint64)
    return (x<<np.uint64(32))|y


def _cloud(paths,envelope,origin,exclude,*,block=600_000):
    shapely.prepare(envelope)
    held=np.unique(_xycode(exclude))
    tally=defaultdict(int)
    result=[]
    for path in paths:
        data=np.load(path,mmap_mode="r")
        for i in range(0,len(data),block):
            p=data[i:i+block]
            # Terrain, vegetation, buildings, bridge decks. Do not hallucinate
            # separate beams for water, the acquisition platform or vehicles.
            p=p[np.isin(p["class"],[2,3,6,17]) & (p["echo"]>0)]
            x=p["x"].astype(float)+origin[0]
            y=p["y"].astype(float)+origin[1]
            p=p[shapely.intersects_xy(envelope,x,y)]
            if not len(p):
                continue
            if len(held):
                codes=_xycode(p)
                near=np.searchsorted(held,codes)
                skip=held[np.minimum(near,len(held)-1)]==codes
                tally["excluded_at_test_xy"]+=int(skip.sum())
                p=p[~skip]
            result.append(p)
            for cl,count in zip(*np.unique(p["class"],return_counts=True)):
                tally[f"class_{cl}"]+=int(count)
    if not result:
        raise ValueError("No return support")
    return np.concatenate(result),dict(tally)


def _centres(data,spacing):
    # One centroid per (cell, class). A canopy must not lift the ground.
    p=np.column_stack([data[k]for k in ("x","y","z")])
    base=np.floor(p.min(0)/spacing)*spacing
    dim=np.floor((p.max(0)-base)/spacing).astype(int)+2
    grid=np.floor((p-base)/spacing).astype(np.int32)
    hashes=np.ravel_multi_index(grid.T,tuple(dim))*32+data["class"]
    index,inverse,counts=np.unique(hashes,return_inverse=True,return_counts=True)
    inverse=inverse.ravel()
    del hashes,grid
    use=counts>=2
    result=np.column_stack([np.bincount(inverse,weights=q)[use]/counts[use]for q in p.T])
    # The airborne sensor's backscatter value is not a calibrated vehicle
    # intensity. Omit it from ray responses; carry class for QA only.
    return result,counts[use].astype("<i4"),(index[use]%32).astype("u1")


def balanced_order(points):
    """Split at the median index even across equal coordinates.

    An ordinary KD tree may choose a different pivot when several positions
    share a coordinate. Keeping exact interval sizes lets the runtime restore
    the spatial partitions from the count alone.
    """
    xyz=np.asarray(points,dtype="<f4")
    order=np.arange(len(points),dtype=np.int64)
    def halves(ids):
        if len(ids)<=12:
            return
        local=xyz[ids]
        axis=np.argmax(local.max(0)-local.min(0))
        mid=len(ids)//2
        ids[:]=ids[np.argpartition(local[:,axis],mid)]
        halves(ids[:mid])
        halves(ids[mid:])
    halves(order)
    return order


def _discs(xyz,classes,spacing):
    normal=np.empty_like(xyz,dtype="<f4")
    radius=np.empty(len(xyz),"<f4")
    for kind in np.unique(classes):
        ids=np.flatnonzero(classes==kind)
        part=xyz[ids]
        if len(part)<9:
            raise ValueError("Not enough surfaces for a local normal")
        tree=cKDTree(part)
        for i in range(0,len(part),28000):
            take=ids[i:i+28000]
            dist,adj=tree.query(xyz[take],k=9,workers=2)
            q=part[adj]
            q-=q.mean(1,keepdims=True)
            val,vec=np.linalg.eigh(np.einsum("nki,nkj->nij",q,q,optimize=False))
            n=vec[:,:,0].copy()
            idx=np.argmax(np.abs(n),axis=1)
            n*=np.where(n[np.arange(len(n)),idx]<0,-1.,1.)[:,None]
            ambiguity=val[:,0]/np.maximum(val.sum(axis=1),1.e-10)
            normal[take]=np.round(n,decimals=7)+0.
            radius[take]=np.clip(dist[:,4]*np.where(ambiguity<.07,.68,.437),spacing*.212,spacing*.89)
    return normal,radius


def build_returns(site,origin,paths,holdout,output,*,width=39.,spacing=.423,progress=lambda s:None):
    hold=np.load(holdout,allow_pickle=False,mmap_mode="r")
    data,counts=_cloud(paths,site.region.buffer(width),origin,hold)
    progress(("classified",len(data),counts))
    xyz,counts_per,kind=_centres(data,spacing)
    del data
    # Use one balanced 3D ordering offline. The runtime can reduce contiguous
    # leaves directly instead of growing millions of Python lists.
    order=balanced_order(xyz)
    xyz=xyz[order]
    counts_per=counts_per[order]
    kind=kind[order]
    progress(("repeated cells",len(xyz)))
    normals,radii=_discs(xyz,kind,spacing)
    progress(("fitted",len(xyz)))
    with site.photos()as photo:
        rgb,valid=photo.sample(xyz[:,:2]+origin[:2])
    if not valid.all():
        raise ValueError(f"Uncovered return colour: {(~valid).sum()}")
    bounds=np.stack([xyz.min(0)-.5,xyz.max(0)+.5])
    name="visible_surface.npz"
    target=Path(output)/name
    target.parent.mkdir(exist_ok=True,parents=True)
    np.savez(target,points=xyz.astype("<f4"),normals=normals,rgb=rgb,radius_m=radii,
             input_support_count=counts_per,survey_class=kind,lidar_valid_bounds=bounds,
             coverage_complete=False,spatial_order="roadworld.ordered-discs.v1")
    return dict(surface=name,surfels=len(xyz),voxel_spacing_m=spacing,
                crop_bounds_xyz_m=bounds.tolist(),normal_decimals=7,classes=counts,
                profile_radius_m=width,unsupported_directions="unknown",
                geometric_source="classified airborne returns; repeated cells only",
                color_source="vertical orthophoto sample",held_out_hash=sha256(Path(holdout)))
