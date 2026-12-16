"""Check rendered solids against actual sampled vehicle poses, without changing physics.

The native chassis box is tested with a 13-axis triangle/box separating-axis
test in vehicle coordinates. Includes thin poles, vertical walls and overhangs
that single ground rays cannot detect. This checks the visual geometry at the
supplied instants. It is not a continuous collision proof or ground truth.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

from roadworld.district.geometry import primitives, verified

HALF=(2.25,.86,.46)
CENTRE=(0.,0.,.24)
STEP=72


@njit(cache=True)
def _separated(triangle,half,ax,ay,az):
    h=abs(ax)*half[0]+abs(ay)*half[1]+abs(az)*half[2]
    a=ax*triangle[0,0]+ay*triangle[0,1]+az*triangle[0,2]
    b=ax*triangle[1,0]+ay*triangle[1,1]+az*triangle[1,2]
    c=ax*triangle[2,0]+ay*triangle[2,1]+az*triangle[2,2]
    return min(a,b,c)>h or max(a,b,c)<-h


@njit(cache=True)
def contacts(local,half):
    """Closed box at the origin against one triangle in the same frame."""
    for k in range(3):
        a,b,c=local[0,k],local[1,k],local[2,k]
        if min(a,b,c)>half[k] or max(a,b,c)<-half[k]:
            return False
    for i in range(3):
        j=(i+1)%3
        x=local[j,0]-local[i,0]
        y=local[j,1]-local[i,1]
        z=local[j,2]-local[i,2]
        if (_separated(local,half,0.,-z,y) or _separated(local,half,z,0.,-x)
                or _separated(local,half,-y,x,0.)):
            return False
    u,v,w=local[1,0]-local[0,0],local[1,1]-local[0,1],local[1,2]-local[0,2]
    r,s,t=local[2,0]-local[0,0],local[2,1]-local[0,1],local[2,2]-local[0,2]
    return not _separated(local,half,v*t-w*s,w*r-u*t,u*s-v*r)


@njit(cache=True)
def _overlap(bounds,low,high):
    return (bounds[0]<=high[0] and bounds[3]>=low[0] and
            bounds[1]<=high[1] and bounds[4]>=low[1] and
            bounds[2]<=high[2] and bounds[5]>=low[2])


@njit(cache=True)
def _test(verts,triangles,ids,segments,poses,centre,axes,half,hit):
    tri=np.empty((3,3),np.float64)
    local=np.empty((3,3),np.float64)
    lo=np.empty(3,np.float64)
    hi=np.empty(3,np.float64)
    for face in range(len(triangles)):
        for r in range(3):
            n=triangles[face,r]
            for d in range(3):
                tri[r,d]=verts[n,d]
        for d in range(3):
            lo[d]=min(tri[0,d],tri[1,d],tri[2,d])
            hi[d]=max(tri[0,d],tri[1,d],tri[2,d])
        for g in ids:
            if not _overlap(segments[g],lo,hi):
                continue
            for p in range(g*STEP,min(len(centre),(g+1)*STEP)):
                if hit[p]>=0 or not _overlap(poses[p],lo,hi):
                    continue
                for i in range(3):
                    x=tri[i,0]-centre[p,0]
                    y=tri[i,1]-centre[p,1]
                    z=tri[i,2]-centre[p,2]
                    for j in range(3):
                        local[i,j]=x*axes[p,0,j]+y*axes[p,1,j]+z*axes[p,2,j]
                if contacts(local,half):
                    hit[p]=face


def intervals(indices):
    if not len(indices):
        return
    offsets=np.r_[0,np.flatnonzero(np.diff(indices)>1)+1,len(indices)]
    for a,b in zip(offsets,offsets[1:]):
        yield int(indices[a]),int(indices[b-1])


class Envelope:
    def __init__(self,pose,half=HALF,local=CENTRE):
        a=np.asarray(pose,dtype=np.float64)
        self.half=np.asarray(half,dtype=np.float64)
        self.offset=np.asarray(local,dtype=np.float64)
        if (a.ndim!=2 or not len(a) or a.shape[1]!=7 or not np.isfinite(a).all()
                or self.half.shape!=(3,) or self.offset.shape!=(3,)
                or np.any(self.half<=0) or not np.isfinite(self.half+self.offset).all()):
            raise ValueError("Expected rigid poses and finite dimensions")
        self.axes=Rotation.from_quat(a[:,3:]).as_matrix()
        self.centre=a[:,:3]+self.axes@self.offset
        r=np.abs(self.axes)@self.half
        starts=np.arange(0,len(a),STEP)
        self.poses=np.column_stack([self.centre-r,self.centre+r])
        self.groups=np.column_stack([np.minimum.reduceat(self.poses[:,:3],starts,axis=0),
                                     np.maximum.reduceat(self.poses[:,3:],starts,axis=0)])

    def nearby(self,bounds):
        lo,hi=np.asarray(bounds)
        return np.flatnonzero(((self.groups[:,:3]<=hi+.002)&
                               (self.groups[:,3:]>=lo-.002)).all(axis=1))

    def hits(self,vertices,indices):
        verts=np.asarray(vertices,dtype=np.float64,order="C")
        tri=np.asarray(indices,dtype=np.int32,order="C")
        if (verts.ndim!=2 or verts.shape[1]!=3 or not np.isfinite(verts).all()
                or tri.ndim!=2 or tri.shape[1]!=3 or tri.min()<0 or tri.max()>=len(verts)):
            raise ValueError("Expected finite indexed triangles")
        groups=self.nearby([verts.min(axis=0),verts.max(axis=0)])
        hit=np.full(len(self.centre),-1,dtype=np.int32)
        if len(groups):
            _test(verts,tri,groups,self.groups,self.poses,self.centre,self.axes,self.half,hit)
        return hit


def inspect(folder,time,xyzq,station,*,half=HALF,local=CENTRE,trees=True,progress=None):
    folder=Path(folder)
    positions=Envelope(xyzq,half,local)
    if (len(time)!=len(xyzq) or len(station)!=len(time)
            or not np.isfinite(np.column_stack([time,station])).all()
            or np.any(np.diff(time)<=0)):
        raise ValueError("Expected synchronous samples")
    data=defaultdict(lambda:dict(rows=0,nearby=0,faces=0))
    collisions=[]
    affected=np.zeros(len(xyzq),bool)
    digest=hashlib.sha256()
    def take(key):
        raw=(folder/(key+".json")).read_bytes()
        digest.update(raw)
        return json.loads(raw)
    def add(key,row,model,transform=None,name=None):
        for part in model:
            v=part.xyz.astype(np.float64)
            if transform is not None:
                rot,offset=transform
                v=v@rot.T+offset
            data[key]["faces"]+=len(part.indices)
            hit=positions.hits(v,part.indices)
            ids=np.flatnonzero(hit>=0)
            if not len(ids):
                continue
            affected[ids]=True
            for a,b in intervals(ids):
                collisions.append(dict(
                    layer=key,source=row["key"],object_id=name,label=part.label,
                    time_s=[float(time[a]),float(time[b])],
                    survey_m=[float(station[a]),float(station[b])],samples=b-a+1,
                    first_face_index=int(hit[a]),first_triangle_m=v[part.indices[hit[a]]].round(5).tolist(),
                ))
    for key in ("ground","buildings","details","shore","places","water","fringe","harbour","planting","relief"):
        if not (folder/(key+".json")).is_file():
            continue
        for row in take(key).values():
            data[key]["rows"]+=1
            if not len(positions.nearby(row["bounds"])):
                continue
            data[key]["nearby"]+=1
            add(key,row,primitives(verified(folder,row)))
        if progress:
            progress((key,data[key],len(collisions)))
    if trees:
        variants=take("trees")
        meshes={}
        for tree in take("avenues")["records"]:
            scale=np.array(tree["scale_m"])
            offset=np.array(tree["base_m"])
            phi=tree["angle_rad"]
            matrix=Rotation.from_euler("z",phi).as_matrix()*scale
            for level,row in enumerate(variants[tree["family"]]):
                key="trees"+str(level)
                data[key]["rows"]+=1
                a,b=np.asarray(row["bounds"])
                c=matrix@((a+b)/2)+offset
                reach=np.abs(matrix)@((b-a)*.5+.002)
                if not len(positions.nearby([c-reach,c+reach])):
                    continue
                data[key]["nearby"]+=1
                if row["key"] not in meshes:
                    meshes[row["key"]]=primitives(verified(folder,row))
                add(key,row,meshes[row["key"]],(matrix,offset),name=tree["id"])
    return dict(schema="roadworld.sampled-clearance.v1",samples=len(time),half_m=list(half),
                local_center_m=list(local),tables=dict(data),table_digest=digest.hexdigest(),
                input_sha256=hashlib.sha256(np.column_stack([time,xyzq,station]).astype("<f8").tobytes()).hexdigest(),
                affected_samples=int(affected.sum()),contacts=sorted(collisions,key=lambda x:x["time_s"][0]),
                scope="authored_solids_and_tree_variants_no_aerial_no_time_interpolation")
