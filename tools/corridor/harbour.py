"""Visual mooring hypotheses from contemporaneous SWISSIMAGE and cadastral water.

A photograph of a white patch in the lake does not identify a boat. Keep
the fitted rectangles, colours, neighbouring evidence, and confidence limits
separate from the stylised hulls. No vessels drive the closed-loop actors.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.spatial import cKDTree
import shapely
from shapely.affinity import translate
from shapely.geometry import Point, Polygon, box

from .construction import Builder, UP, unit, vertical, colour
from .joinery import Frame, v3


def _patches(wet, step=128, margin=12):
    lo,hi=np.array(wet.bounds).reshape(2,2)
    x,y=np.floor(lo/step).astype(int)*step
    for west in range(x,int(np.ceil(hi[0])),step):
        for south in range(y,int(np.ceil(hi[1])),step):
            a=box(west,south,west+step,south+step)
            if not wet.intersects(a):
                continue
            b=box(west-margin,south-margin,west+step+margin,south+step+margin)
            yield a,b,wet.intersection(b)


def _sample(src,bounds,rate):
    x1,y1,x2,y2=bounds
    width,height=int((x2-x1)*rate),int((y2-y1)*rate)
    xs=x1+(np.arange(width)+.5)/rate
    ys=y2-(np.arange(height)+.5)/rate
    return src.sample(np.stack(np.meshgrid(xs,ys),axis=-1))


def _boats(rgb,valid,area,crop,water,rate):
    x1,_,_,y2=crop.bounds
    mask=rasterize([(water,1)],out_shape=valid.shape,
           transform=from_origin(x1,y2,1./rate,1./rate),dtype="uint8")
    # Use local contrast in the water, leaves and pier heads masked out.
    lum=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    v=lum.astype("f4")
    base=cv2.blur(v,(107,107))
    blue=rgb[:,:,2].astype("f4")
    warm=rgb[:,:,0].astype("f4")
    g=rgb[:,:,1].astype("f4")
    bal=np.where((blue>g+9)&(g>warm+4),.79,1.)
    fg=(((v>84*bal)&(v>base*1.23))|((blue>81)&(blue>g+24)&(blue>warm+30))|(v>127))
    ink=(fg & valid & mask.astype(bool)).astype("u1")
    ink=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((4,4),"u1"))
    ink=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((3,3),"u1"))
    components,labels,stats,_=cv2.connectedComponentsWithStats(ink)
    for i in range(1,components):
        x,y,w,h,n=stats[i]
        if not (2.15*rate*rate<n<65*rate*rate) or min(w,h)<rate or max(w,h)>17*rate:
            continue
        ix,iy=np.where(labels[y:y+h,x:x+w]==i)
        points=np.column_stack([x+iy,y+ix]).astype("f4")
        center,size,angle=cv2.minAreaRect(points)
        p=np.array([x1,y2])+np.array(center)*[1./rate,-1./rate]
        if not area.covers(Point(p)):
            continue
        long,short=(np.sort(size)[::-1]+1.)/rate
        occupied=n/(long*short*rate*rate)
        if not (3.15<long<15.9 and 1.19<short<4.76 and 1.57<long/short<5.26 and occupied>.429):
            continue
        axis=np.radians(angle+(90. if size[1]>size[0] else 0.))
        f=np.array([np.cos(axis),-np.sin(axis)])
        col=np.percentile(rgb[y+ix,x+iy],58,axis=0)
        yield p,f,long,short,occupied,col


def find_moorings(site,origin,*,extent=158.,rate=6):
    water=site.land("av",32,33)
    outside=site.land("ext",25,8).buffer(.522)
    target=water.intersection(site.region.buffer(extent)).difference(outside)
    target=target.difference(site.land("av",0,1,2,3,4,5,6,7).buffer(2.347))
    target=target.buffer(-1.74).buffer(1.08)
    shapely.prepare(target)
    spots=[]
    with site.photos() as photo:
        for area,crop,wet in _patches(target):
            if wet.area<15:
                continue
            rgb,valid=_sample(photo,crop.bounds,rate)
            spots.extend(_boats(rgb,valid,area,crop,wet,rate))
    if not spots:
        return []
    tree=cKDTree([p for p,*_ in spots])
    records=[]
    for j,(p,f,length,width,occ,rgb) in enumerate(spots):
        neighbours=tree.query_ball_point(p,15.75)
        aligned=[k for k in neighbours if k!=j and abs(f@spots[k][1])>.932
                 and abs((spots[k][0]-p)@f)<5.]
        if not aligned or width<1.36 and len(aligned)<2:
            continue
        d=unit(np.mean([f]+[spots[k][1]*np.sign(f@spots[k][1])for k in aligned],axis=0))
        x,y=p-origin[:2]
        # Flip the pointier end away from the nearest jetty. Direction is not
        # to be inferred as motion or heading of a recorded vehicle.
        a=outside.distance(Point(p+d*length/2))
        b=outside.distance(Point(p-d*length/2))
        if b>a:
            d=-d
        records.append(dict(xy=[round(x,3),round(y,3)],direction=d.round(6).tolist(),
            length=round(length,2),width=round(width,2),peers=len(aligned),
            component_fill=round(occ,3),reference_rgb=rgb.round().astype(int).tolist()))
    return records


def boat(frame,record):
    """Ruled hull stations and a seam-profiled cover in the measured footprint."""
    t=frame
    l=record["length"]*.95
    w=record["width"]*.936
    h=.296+.062*l
    rgb=np.array(record["reference_rgb"])
    cool=rgb[2]-rgb[0]
    canvas="3a5875" if cool>63 else "638196" if cool>34 else "939795" if rgb.mean()<150 else "c6c7bf"
    white="d9dbd3"
    stations=np.array([-.50,-.324,-.091,.114,.269,.381,.459,.50])
    x=stations*l
    half=w*.5*np.array([.758,.906,.991,1.,.892,.688,.379,.04])
    sheer=h*np.array([.73,.732,.738,.788,.819,.908,.97,1.])
    for side in (-1,1):
        # Dark waterline, tumblehome and a rubber rubbing strake.
        for a,b,lo,hi,material,tint in [(.649,.88,-.68,.155,"Iron","32404a"),
                   (.88,1.,.155,.925,"Trim",white),(1.,1.005,.925,1.,"Rubber","283339")]:
            p,q=half*a*side,half*b*side
            u,v=lo*sheer,hi*sheer
            t.panel(material,(x[:-1],p[:-1],u[:-1]),(x[1:],p[1:],u[1:]),
                    (x[1:],q[1:],v[1:]),(x[:-1],q[:-1],v[:-1]),tint)
        t.curve("Bright",v3(x,half*side,sheer),.035,"bbbbaf",5)
        # Cambered fabric deck, with a ridge above the centre of the cockpit.
        ridge=1.03*sheer+h*np.array([.107,.409,.678,.571,.338,.161,.058,.015])
        t.panel("Shade",(x[:-1],half[:-1]*side,sheer[:-1]),(x[1:],half[1:]*side,sheer[1:]),
                (x[1:],0,ridge[1:]),(x[:-1],0,ridge[:-1]),canvas)
        t.curve("Metal",v3(x[3:],half[3:]*side,sheer[3:]+.349),.012,"c2c6bd",5)
        t.stroke("Metal",(x[3:],half[3:]*side,sheer[3:]),
                 (x[3:],half[3:]*side,sheer[3:]+.349),.013,"c6c6bc",5)
        for i in (1,3):
            t.stroke("Trim",(x[i],side*(half[i]+.09),.09),
                     (x[i]+.085,side*(half[i]+.09),.517),.089,"dbdcd4",7,cap=True)
    t.rect("Trim",x[0],0,h*.269,.035,half[0]*2,h*.881,white)
    t.stroke("Metal",(x[0],0,.21),(x[0]-.138,0,.616),.139,"45535b",7,cap=True)
    if l>6.5 and w/l<.341:
        top=1.065*l
        t.stroke("Metal",(0.,0.,.67),(0.,0.,top),.038,"bdc1bb",6,cap=True,top=.024)
        t.stroke("Metal",(0.,0.,top-.04),(x[-1],0.,h),.008,"939a9a",4)
        t.stroke("Metal",(0.,0.,top-.04),(x[0],0.,h),.008,"939a9a",4)
        t.stroke("Metal",(0.,0.,2.073),(x[1],0.,2.026),.049,canvas,5,cap=True)
        t.stroke("Metal",(0.,-w*.35,top*.624),(0.,w*.35,top*.624),.021,white,5)
    else:
        t.stroke("Metal",(x[1],0,h),(x[1]-.185,0,h+.89),.019,"c9c5ba",6,cap=True)
        t.stroke("Lamp",(x[1]-.185,0,h+.88),(x[1]-.185,0,h+.943),.034,white,6,cap=True)


def flotillas(folder,records,sea):
    from collections import defaultdict
    cells=defaultdict(Builder)
    index={}
    for i,r in enumerate(records):
        xy=r["xy"]
        ix,iy=np.floor(np.array(xy)/115).astype(int)
        key=f"e{ix}n{iy}"
        t=Frame(cells[key],[*xy,sea],vertical(r["direction"]))
        boat(t,r)
    for key,cell in cells.items():
        index[key]=cell.materialize().write(folder,f"boats/{key}.glb","harbour")
    (folder/"harbour.json").write_text(json.dumps(index,separators=(",",":")))
    (folder/"harbour-source.json").write_text(json.dumps(records,separators=(",",":"),allow_nan=False))
    return index
