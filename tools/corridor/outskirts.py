"""The outer sight lines. All objects here are visual context.

Use LAS ground and water outside the contact area, smoothly joining the
existing field in the overlap. A canopy maximum is a hypothesis, not a
surveyed trunk or a species observation. Only one template is instantiated
at each accepted peak. Never add it to the municipal inventory.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import shapely

from .construction import UP, coord, unit
from .joinery import spread


class BoundaryGrade:
    def __init__(self, terrain, cloud, t, sign, resolution=.58):
        self.step=resolution
        self.t=t
        self.sign=sign
        self.main=terrain
        self.lo=np.array([-15.,-114.])
        self.hi=np.array([348.,114.])
        self.shape=tuple((np.ceil((self.hi-self.lo)/self.step).astype(int)+1)[::-1])
        xy=np.column_stack([cloud[k]for k in ('x','y')])
        self.axis=np.stack([t.u[:2]*sign,t.v[:2]])
        fp=(xy-t.o[:2])@self.axis.T
        x,y=np.rint((fp-self.lo)/resolution).astype(int).T
        valid=(x>=0)&(y>=0)&(x<self.shape[1])&(y<self.shape[0])
        measure=valid&np.isin(cloud["class"],[2,9])
        ij=(y[measure],x[measure])
        z=np.zeros(self.shape,float)
        w=np.zeros(self.shape,np.int32)
        np.add.at(w,ij,1)
        np.add.at(z,ij,cloud["z"][measure])
        if not w.any():
            raise ValueError("No boundary height coverage")
        z/=np.maximum(w,1)
        self.distance,nearest=ndi.distance_transform_edt(w==0,return_indices=True)
        self.grade=ndi.gaussian_filter(z[tuple(nearest)],1.65)
        self.height=np.zeros(self.shape,np.float32)
        self.hits=np.zeros(self.shape,np.uint16)
        trees=valid&(cloud["class"]==3)
        ij=(y[trees],x[trees])
        np.maximum.at(self.height,ij,cloud["z"][trees])
        np.add.at(self.hits,ij,1)

    def land(self,xy):
        xy=np.asarray(xy,dtype=float)
        loc=(xy.reshape(-1,2)-self.t.o[:2])@self.axis.T
        anchor=self.main.land(xy)
        distance=loc[:,0].reshape(anchor.shape)
        alpha=np.clip((distance-64.)/39.,0.,1.)
        ij=((loc-self.lo)/self.step).T[::-1]
        z=ndi.map_coordinates(self.grade,ij,order=1,mode="nearest").reshape(anchor.shape)
        return np.where(np.isfinite(anchor),anchor*(1.-alpha)+z*alpha,z)

    def grove(self,key,existing,buildings,street):
        # Observed vegetation plus a strong spacing prior. Foliage heights
        # are derived independently of the residential facade texture.
        structures=shapely.union_all([q.footprint for q in buildings]).buffer(1.44)
        for g in (structures,street):
            shapely.prepare(g)
        row,col=np.nonzero((self.height==ndi.maximum_filter(self.height,size=11))&
                          (self.height-self.grade>3.64)&(self.height-self.grade<37.)&
                          (self.distance*self.step<6.))
        hits=ndi.uniform_filter(self.hits.astype(float),size=7)
        order=np.argsort(-self.height[row,col],kind="stable")
        candidates=[(int(row[i]),int(col[i]))for i in order]
        known=cKDTree([p["base_m"][:2]for p in existing]) if existing else None
        keep=[]
        rng=np.random.default_rng(9041+self.sign)
        for i,j in candidates:
            s,y=self.lo+np.array([j,i])*self.step
            if s<1.5 or s>(315. if self.sign<0 else 207.) or abs(y)>84. or hits[i,j]<.66:
                continue
            if self.sign<0 and ((y<-16. and s<111.) or (-34.<y<-22.) or (s<200 and 6.<y<33.)):
                continue
            if self.sign>0 and -45.<y<-25. and s<172.:
                continue
            p=self.t.at(s*self.sign,y,0)[:2]
            if known is not None and known.query(p)[0]<4.1:
                continue
            if shapely.intersects_xy(street,*p) or shapely.intersects_xy(structures,*p):
                continue
            z=float(self.land(p))
            h=float(self.height[i,j]-z)
            if h<3.5 or h>36.:
                continue
            width=np.clip(h*float(rng.uniform(.44,.76)),2.8,14.)
            width=min(width,shapely.distance(street,shapely.Point(p))*1.7+2.21)
            if any((x-s)**2+(v-y)**2<(.38*(width+w))**2 for x,v,w in keep):
                continue
            keep.append((s,y,width))
            family=str(rng.choice(["beech","lime","maple"]))
            if width/h<.35:
                family="upright"
            yield dict(id=f"laser.{key}.{i}.{j}",species="unclassified",family=family,
                       base_m=[*p.round(3),round(z,3)],angle_rad=round(rng.uniform(-np.pi,np.pi),3),
                       scale_m=[round(width,2),round(width*rng.uniform(.87,1.05),2),round(h,2)],
                       inventory_height_m=None,crown_diameter_m=None,top_return_relative_m=round(h,3),
                       position_method="swissSURFACE3D class 3 inferred maximum")


def railway(t,sign,field):
    """Two mainline gauge centre-lines in the visible shoulder."""
    station=spread(.17,317. if sign<0 else 198.,1.313)
    if sign<0:
        baseline=np.interp(station,[0.,44.,96.,133.,181.,227.,266.,317.],[-26.98,-26.46,-25.95,-27.16,-28.64,-29.13,-28.62,-27.15])
    else:
        baseline=np.interp(station,[0.,32.,78.,103.,154.,181.],[-36.174,-34.931,-33.26,-33.16,-34.927,-37.369])
    for side in (-1.,1.):
        s=baseline+side*2.14
        p=t.at(sign*station,s,0.)[:,:2]
        z=field.land(p)+.071
        line=coord(p,z)
        for k in (-1.,1.):
            v=line+t.v*k*.7175
            t.b.strip("Bright",np.stack([v-t.v*.043,v+t.v*.043],axis=1)+UP*.119,"949797")
            t.b.strip("Iron",np.stack([v,v+UP*.116],axis=1),"635954")
        t.b.strip("Gravel",np.stack([line-t.v*1.76,line+t.v*1.76],axis=1)-UP*.067,"847971")
        sleepers=spread(0.,station[-1],.663)
        pts=coord(np.column_stack([np.interp(sleepers,station,a)for a in p.T]),np.interp(sleepers,station,z))
        t.b.boxes("Timber",pts,t.u*.246,t.v*2.579,UP*.142,"68574e")
        q=spread(13.4,station[-1]-7.6,42.3)
        pole=coord(np.column_stack([np.interp(q,station,a)for a in p.T]),np.interp(q,station,z))
        arm=pole+UP*6.87
        offset=t.v*side*2.79
        t.b.rods("Iron",pole+offset-UP*.561,arm+offset+UP*.59,.094,"656963",sides=6)
        t.b.rods("Metal",arm+offset,arm-offset*.16,.056,"797975",sides=6)
        t.b.cable("Iron",line+UP*5.815,.023,"474b4a",sides=4)
