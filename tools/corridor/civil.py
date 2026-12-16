"""Bridge edges, piers and waterside structures.

The plan lines and building shells come from the same projected inventory.
Railings, beam profiles, capstones, steps and boats are interpretations for
the rendered world. Only the separate drive surface participates in PhysX.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
import shapely
from shapely.geometry import Point, LineString

from .buildings import inventory
from .flyover import SPANS
from .construction import (Builder, UP, coord, parts, tessellate, unit, vertical,
                           polyline, ribbon, colour)
from .joinery import Frame, spread, v3, between
from .furniture import DistrictDetail, POLE, STAINLESS, POST, IRON, suspension

FOOTBRIDGE="z41aecb2d000052f0"
QUAI="z41ac437000005e6d"
SCHANZ="z41ac437000005e78"


def guard(base,points,*,style="quai",height=1.116,color="44595a"):
    """A continuous rail, with posts kept on the local grade."""
    if len(points)<2:
        return
    field=np.asarray(points)
    d=np.linalg.norm(np.diff(field,axis=0),axis=1)
    s=np.r_[0.,np.cumsum(d)]
    if s[-1]<.2:
        return
    def sample(span):
        return np.column_stack([np.interp(span,s,v)for v in field.T])
    pitch=2.52 if style=="quai" else 1.916
    ks=spread(0.,s[-1],pitch)
    feet=sample(ks)
    tangents=unit(np.diff(feet,axis=0))
    f=unit(np.vstack([tangents,tangents[-1]]))
    v=unit(np.cross(UP,f))
    base.boxes("Metal",feet+UP*height*.49,f*.064,v*.077,UP*height,color)
    base.boxes("Iron",feet+UP*.048,f*.141,v*.132,UP*.092,"525953")
    base.cable("Metal",field+UP*height,.046 if style=="quai" else .035,color,sides=8)
    if style=="quai":
        for z in (.173,.331,height-.107):
            base.cable("Metal",field+UP*z,.02,color,sides=5)
        inds=np.linspace(.047,.953,15)
        metals=sample((ks[:-1,None]+np.diff(ks)[:,None]*inds).ravel())
        base.rods("Iron",metals+UP*.169,metals+UP*(height-.112),.013,color,sides=4,cap=False)
        base.cable("Bright",field+UP*(height+.024),.027,"95a4a0",sides=7)
        base.cable("Iron",field+.089*UP,.024,IRON,sides=5)
    elif style=="rim":
        for z in np.arange(.181,height-.044,.192):
            base.cable("Metal",field+UP*z,.013,"83908a",sides=4)
    else:
        for z in (.233,.573):
            base.cable("Iron",field+UP*z,.018,color,sides=5)


def box_strip(b,name,line,width,height,tint,*,offset=0.):
    if len(line)<2:
        return
    p=np.array(line)
    border=ribbon(p[:,:2],width)
    edge=np.concatenate([border,np.broadcast_to(p[:,None,2,None],(*border.shape[:2],1))],axis=2)
    edge+=UP*offset
    b.strip(name,edge,tint)
    b.strip(name,edge[:,::-1]-UP*height,tint)
    for i,s in enumerate([-1,1]):
        side=edge[:,i]
        b.strip(name,np.stack([side-UP*height,side],axis=1)[:,::s],tint)


def path_on(base,line,field,*,width=.143,height=.18,color="a4a5a0",layer="Stone"):
    points=polyline(line.coords,1.72)
    if len(points)<2:
        return
    z=field(points)
    pts=coord(points,z)
    box_strip(base,layer,pts,width,height,color)
    return pts


class Civil(DistrictDetail):
    def __init__(self,street):
        super().__init__(street)
        self.origin=street.origin[:2]
        self.site=street.site
        self.structures=inventory(self.site,street.origin)
        self.actual={b.key:b for b in self.structures}
        self.surface=street.height
        self.sea=self.surface.sea

    def quay(self):
        bridge=self.actual[QUAI]
        b=self.record("Quaibrücke",bridge.footprint.centroid.coords[0],[QUAI],
                      "side beams, trolley suspension, maintenance joints and parapet inferred")
        # Start and end at the two bank intersections of the cadastral deck.
        path=self.site.axis
        axis=path.at(2945.)-self.origin
        left=path.left(2945.)
        along=left[::-1]*[1.,-1.]
        verts=shapely.get_coordinates(self.street.main_deck)
        lateral=(verts-axis)@left
        u=(verts-axis)@along
        limits={}
        def loc(station,shift):
            return axis+np.asarray(station)[...,None]*along+np.asarray(shift)[...,None]*left
        def xyz(station,shift):
            p=loc(station,shift)
            delta=np.sign(shift)*min(abs(shift),7.45)
            z=self.surface.road(loc(station,delta))-.01*max(0,abs(shift)-7.45)
            return np.column_stack([p,z+.128])
        for side in (-1,1):
            v=lateral*side>14.21
            lo,hi=u[v].min(),u[v].max()
            limits[side]=lo,hi
            width=np.median(lateral[v])
            stations=spread(lo,hi,1.271)
            edge=xyz(stations,width-side*.113)
            box_strip(b,"Stone",edge,.349,.434,"a29e91",offset=.078)
            box_strip(b,"Trim",edge,.367,.049,"a8a69f",offset=.082)
            box_strip(b,"Iron",edge,.332,.067,"515750",offset=-.239)
            box_strip(b,"Metal",edge,.279,.671,"83918e",offset=-.378)
            box_strip(b,"Trim",edge,.298,.087,"536967",offset=-1.04)
            rail=xyz(stations,width-side*.214)
            guard(b,rail+UP*.071)
            # Expansion gaps in the footpath stop short of the rail bed.
            for st in spread(lo+.15,hi-.15,6.12):
                p=xyz(np.array([st]),side*8.83)[0]
                q=xyz(np.array([st]),width-side*.295)[0]
                t=Frame(b,(p+q)*.5,vertical(along))
                b.boxes("Iron",(p+q)*.5,vertical(along)*.025,q-p,UP*.02,"6f6e6b")
            outer=xyz(stations,side*15.19)
            inner=xyz(stations,side*1.34)
            b.strip("Stone",np.stack([outer-UP*.989,inner-UP*1.129],axis=1),"85837d")
            for v in [2.78,7.149,11.644,14.82]:
                line=xyz(stations,v*side)
                box_strip(b,"Metal",line,.323,.665,"768282",offset=-.971)
                box_strip(b,"Metal",line,.711,.096,"566462",offset=-1.597)
        # Sagging spans and hangers aligned to the city's actual opposing
        # pairs of light fittings. No additional posts in the carriageway.
        rows=[]
        for f in self.site.features("lamps"):
            p=np.array(f["geometry"]["coordinates"][:2])-self.origin
            station=(p-axis)@along
            cross=(p-axis)@left
            if -60.2<station<59.61 and 15.2<abs(cross)<15.75:
                rows.append((station,cross,p))
        for u,v,p in sorted(rows):
            if v<0:
                continue
            q=next((pt for x,y,pt in rows if y<0 and abs(x-u)<.71),None)
            if q is None:
                continue
            high=self.xyz(np.stack([p,q]))+UP*6.429
            suspension(b,*high,sag=.433,r=.019)
            for w in (-1.354,1.444):
                p=loc(u,w)
                h=float(self.surface.road(p))+5.562
                cap=np.r_[p,high[:,2].mean()-.429]
                b.rods("Iron",np.r_[p,h],cap,.022,IRON,sides=5,cap=False)
                b.rods("Trim",cap-UP*.149,cap-UP*.021,.048,"776c5b",sides=7)
        # The visual LoD2 body ends at a constant elevation. Stem caps join the
        # actual four pier solids to the arched, LiDAR-derived driving grade.
        for pier in self.structures:
            if pier.category!="EO12" or not bridge.footprint.intersects(pier.footprint):
                continue
            cen=np.array(pier.footprint.centroid.coords[0])
            z=float(self.surface.road(cen))
            head=Frame(b,np.r_[cen,z],vertical(along))
            head.rect("Stone",0,0,-1.861,2.307,25.856,.945,"93908a")
            head.rect("Stone",0,0,-1.421,2.831,26.557,.402,"b7b6ad")

    def structures_along(self):
        for shell in self.structures:
            if shell.category not in ("EO08","EO25","EO03") or shell.key==QUAI:
                continue
            if shell.key in SPANS:
                continue  # full length parapets and supports follow the curved grade
            pier=shell.category=="EO25"
            if shell.footprint.area<6.:
                continue
            size=shell.footprint.area
            b=self.record("landing" if pier else "elevated structure",
                          shell.footprint.centroid.coords[0],[shell.key],"details inferred")
            edges={}
            for face in shell.roofs:
                v=face[0]
                for p,q in zip(v,v[1:]):
                    key=tuple(sorted([tuple(p.round(2)),tuple(q.round(2))]))
                    edges[key]=None if key in edges else (p,q)
            for pair in edges.values():
                if not pair:
                    continue
                p,q=pair
                d=np.linalg.norm(p[:2]-q[:2])
                if shell.key==SCHANZ and d>.001:
                    # The LoD2 end walls originally terminated at a constant
                    # height and poked up through the two sloping abutments.
                    # Keep their footprints and soffit, resample the top.
                    xy=np.linspace(p[:2],q[:2],max(2,int(np.ceil(d/.5))+1))
                    high=self.surface.road(xy)-.02
                    low=min(float(v[0][:,2].min()) for v in shell.bottom)
                    b.strip("Stone",np.stack([coord(xy,np.full(len(xy),low)),
                                              coord(xy,high)],axis=1),"a39e96")
                if d<(1.945 if pier else 3.23):
                    continue
                width=(q-p)/d
                n=unit(np.cross(UP,width))
                if pier:
                    box_strip(b,"Timber",np.array([p,q]),.182,.277,"71604b",offset=.044)
                    v=p+spread(.275,d-.275,3.75)[:,None]*width
                    low=v.copy()
                    low[:,2]=self.sea-.427
                    b.rods("Bark",low,v+UP*.105,.113,"5b5343",sides=9)
                    b.rods("Iron",v+UP*.074,v+UP*.14,.117,IRON,sides=8)
                    if d>6:
                        top=v[::2]
                        b.rods("Metal",top,top+.608*UP,.096,"636560",sides=8)
                        b.rods("Bright",top+UP*.563,top+UP*.654,.12,STAINLESS,sides=9)
                    # A few boards on top of the measured timber piers.
                    h=p+spread(.09,d-.09,.307)[:,None]*width
                    a1=h+.102*n
                    b1=h-.102*n
                    b.rods("Iron",a1+UP*.044,b1+UP*.044,.005,"564836",sides=4,cap=False)
                elif shell.key==SCHANZ:
                    if d<21:
                        continue
                    mid=(p+q)*.5
                    direction=(q-p)/d
                    closest=self.street.road.distance(Point(mid[:2]))
                    if closest<.31:
                        continue
                    xy=p[:2]+spread(.14,d-.14,1.791)[:,None]*direction[:2]
                    z=np.maximum(self.surface.road(xy)+.127,p[2])
                    guard(b,coord(xy,z),style="rim")
                elif shell.key==FOOTBRIDGE or shell.category=="EO08" and size>180 and d>12:
                    line=np.array([p,q])
                    if abs(q[2]-p[2])>.534*d:
                        continue
                    box_strip(b,"Metal",line,.114,.249,"6c746e",offset=.096)
                    guard(b,line+UP*.094,style="rim",color="647674")
                if not pier and d>11.8 and shell.category=="EO08" and shell.key not in (FOOTBRIDGE,SCHANZ):
                    # Fill the open underside without touching the lower road.
                    if size>570 and d>20.:
                        for v in p+spread(3.,d-3.,21.6)[:,None]*width:
                            if not self.allowed(v[:2]):
                                continue
                            h=float(self.surface.land(v[:2]))
                            if v[2]-h<2.9:
                                continue
                            b.rods("Stone",np.r_[v[:2],h-.32],v-.377*UP,.464,
                                   "9c9c94",sides=11,top=.648)


    def banks(self):
        from .lakehouse import access

        gate=access()
        border=self.street.shore.intersection(self.street.cover)
        raised=self.street.layers["Sidewalk"].union(self.paved).buffer(.683)
        measured=self.street.local(self.site.land("ext",0,6,25)).buffer(.461)
        artificial=raised.union(measured)
        shapely.prepare(artificial)
        for edge in parts(border):
            if edge.geom_type!="LineString" or edge.length<.38:
                continue
            nodes=polyline(edge.coords,1.23)
            if len(nodes)<2:
                continue
            bank=coord(nodes,np.maximum(self.xyz(nodes)[:,2]-.022,self.sea+.072))
            for i in range(0,len(nodes)-1,57):
                p=bank[i:i+58]
                if len(p)<2:
                    continue
                b=self.record("shore",p[len(p)//2,:2],None,"revetment based on official water outline")
                q=p.copy()
                q[:,2]=self.sea-.559
                tag=shapely.intersects_xy(artificial,*p[:,:2].T)
                b.strip("Stone",np.stack([p,q],axis=1),"817f72" if tag.mean()>.45 else "625a45")
                box_strip(b,"Stone",p,.29,.239,"a7a198" if tag.mean()>.45 else "7b7253",offset=.041)
                ribbon_edge=ribbon(p[:,:2],.312)
                top=np.stack([coord(side,p[:,2]+.047)for side in ribbon_edge.transpose(1,0,2)])
                b.rods("Iron",*top,.005,"695f57",sides=4,cap=False)
                high=(tag & (p[:,2]>self.sea+1.08) & ~shapely.intersects_xy(gate,*p[:,:2].T))
                for left,right in np.flatnonzero(np.diff(np.r_[False,high,False])).reshape(-1,2):
                    if right-left>=4:
                        guard(b,p[left:right]+UP*.03,style="low",color="3a4f4b",height=.988)
        for patch in self.site.layers("ext")[0]:
            local=self.street.local(patch)
            if local.area<.55 or not local.intersects(self.street.cover):
                continue
            for polygon in parts(local.intersection(self.street.cover).difference(self.keepout).difference(gate)):
                if polygon.geom_type!="Polygon" or polygon.area<.335:
                    continue
                rings=polyline(polygon.exterior.coords,1.294)
                if len(rings)<3:
                    continue
                a=self.surface.land(rings)
                if not np.isfinite(a).all():
                    continue
                b=self.record("wall",polygon.centroid.coords[0],None,"estimated wall height")
                z=a+(.402 if local.distance(self.street.water)<1. or polygon.area<2. else .666)
                b.strip("Stone",np.stack([coord(rings,z),coord(rings,a-.151)],axis=1),"8c8b83")
                top=tessellate(polygon,cell=2.56).reshape(-1,2)
                if len(top):
                    b.triangles("Stone",coord(top,self.surface.land(top)+np.mean(z-a)),"afa998")

    def kerb_details(self):
        # Instruments, tactile caps and drains are procedural interpretations.
        # Keep a separate provenance entry rather than making up surveyed IDs.
        for seg in parts(self.street.kerbs.intersection(self.street.cover)):
            if seg.geom_type!="LineString" or seg.length<10.:
                continue
            n=max(1,round(seg.length/18.7))
            s=(np.arange(n)+.54)*seg.length/n
            x=shapely.get_coordinates(shapely.line_interpolate_point(seg,s))
            y=shapely.get_coordinates(shapely.line_interpolate_point(seg,s+.18))
            along=unit(y-x)
            for p,f in zip(x,along):
                if np.linalg.norm(f)<.97:
                    continue
                l=f[::-1]*[-1.,1.]
                if not shapely.intersects_xy(self.street.road,*(p+l*.301)):
                    l=-l
                    f=-f
                mid=p+l*.304
                if not shapely.intersects_xy(self.street.road,*mid) or shapely.intersects_xy(self.deck,*mid):
                    continue
                z=float(self.surface.road(mid))+.013
                b=self.record("drain",mid,None,"procedural")
                t=Frame(b,np.r_[mid,z],vertical(f))
                t.rect("Iron",0.,0.,-.023,.545,.36,.066,"3e4241")
                t.rect("Metal",np.linspace(-.222,.222,10),0.,.011,.025,.281,.009,"686b66")
                t.rect("Metal",0.,[-.151,.151],.014,.493,.027,.012,"646462")
        # Sparse, separate utilities on pedestrian surfaces.
        for d in np.arange(31.,self.site.axis.length-10.,43.817):
            for sign in (-1.,1.):
                offset=sign*np.arange(2.,14.,.25)
                xy=self.site.axis.project(d,offset)-self.origin
                take=np.flatnonzero(shapely.intersects_xy(self.floor,*xy.T))
                if len(take)<7:
                    continue
                p=xy[take[4]]
                if not self.allowed(p) or shapely.intersects_xy(self.deck,*p):
                    continue
                q=self.xyz(p)
                if not np.isfinite(q).all():
                    continue
                b=self.record("service hatch",p,None,"procedural")
                t=Frame(b,q+UP*.014,vertical(self.site.axis.left(d)))
                t.stroke("Iron",(0,0,-.062),(0,0,0),.312,"616363",16,cap=True)
                t.stroke("Metal",(0,0,0),(0,0,.006),.274,"7a7a76",16,cap=True)
                offs=np.linspace(-.18,.18,5)
                t.rect("Iron",offs,0,.007,.013,.382,.006,"636562")

    def provide(self,progress=lambda s:None):
        for stage in (self.quay,self.structures_along,self.banks,self.kerb_details):
            stage()
            progress((stage.__name__,dict(self.counts)))
        return self
