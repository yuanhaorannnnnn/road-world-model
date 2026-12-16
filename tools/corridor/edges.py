"""Visual continuity on both sides of the legal city limits.

The continuation is not part of the reference route, the contact mask or
the distance covered. Follow swissBUILDINGS3D roof and wall vertices. The
road and marking knots outside the municipality were read from SWISSIMAGE
2025. Heights are visual estimates from the classified point cloud.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.affinity import translate

from .buildings import _jpeg, _rings, inventory
from .construction import Builder, UP, coord, tessellate, unit
from .joinery import spread
from .mesh import normals
from .neighbours import ends, facades, selected
from .outskirts import BoundaryGrade, railway
from .flyover import tails
from .shore_end import extend
from .pavement import PIGMENT


def field_mesh(model,domain,field,photo,origin,roofs):
    lo,hi=np.array(domain.bounds).reshape(2,2)
    # A selection by footprint can intersect a building larger than the
    # support square. Never clamp the roof UVs to the edge of an image.
    if roofs:
        points=np.concatenate(roofs)[:,:2]
        lo=np.minimum(lo,points.min(axis=0)-.21)
        hi=np.maximum(hi,points.max(axis=0)+.21)
    dim=np.ceil((hi-lo)/.191).astype(int)
    u,v=np.meshgrid((np.arange(dim[0])+.5)/dim[0],1.-(np.arange(dim[1])+.5)/dim[1])
    uv=np.stack([u,v],axis=-1)
    rgb,valid=photo.sample(lo+origin[:2]+uv*(hi-lo))
    if not valid.all():
        raise ValueError("Boundary uses an uncovered photograph")
    material=model.material("Margin",texture=model.jpeg(_jpeg(rgb),"Federal aerial"),double=True)
    xy=tessellate(domain,cell=1.81).reshape(-1,2)
    terrain=field.land(xy)
    if not np.isfinite(terrain).all():
        raise ValueError("Boundary uses unknown ground")
    xyz,index=np.unique(coord(xy,terrain-.134).round(4),axis=0,return_inverse=True)
    tri=index.reshape(-1,3)
    normal=normals(xyz,tri)
    if roofs:
        top=np.concatenate(roofs)
        p=top.reshape(-1,3,3)
        n=unit(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]))
        n[n[:,2]<0]*=-1
        n[np.linalg.norm(n,axis=1)<.5]=UP
        normal=np.vstack([normal,np.repeat(n,3,axis=0)])
        tri=np.vstack([tri,np.arange(len(top)).reshape(-1,3)+len(xyz)])
        xyz=np.vstack([xyz,top])
    resol=(xyz[:,:2]-lo)/(hi-lo)
    resol[:,1]=1.-resol[:,1]
    if np.any(resol < -1.e-4) or np.any(resol>1.0001):
        raise ValueError("Road edge UVs outside coverage")
    model.primitive(xyz,tri,material,uv=resol,normal=normal)
    return model


def _apron(base,t,field,existing,sign):
    def xy(x,y):
        return t.at(np.asarray(x)*sign,y,0.)[...,:2]

    def paint(x0,x1,y,step,length,kind="white",width=.132,level=.009):
        for a in np.arange(x0,x1,step):
            x=spread(a,min(a+length,x1),.417)
            offset=y(x) if callable(y) else y
            strip=np.stack([xy(x,offset-width/2),xy(x,offset+width/2)],axis=1)
            z=field.land(strip.reshape(-1,2)).reshape(len(strip),2)
            base.strip("Paint",np.concatenate([strip,z[:,:,None]+level],axis=2),PIGMENT[kind])

    def band(center,width,layer,kerbs,avoid=None):
        # The legal cut crosses the road obliquely. Extend under the
        # surveyed junction before subtracting its actual perimeter.
        x=spread(-3.14,201. if sign>0 else 108.,.747)
        axis=center(x)
        perimeter=Polygon(np.vstack([xy(x,axis-width),xy(x,axis+width)[::-1]]))
        area=perimeter.difference(existing.buffer(-.006))
        q=tessellate(area,.563).reshape(-1,2)
        base.triangles(layer,coord(q,field.land(q)-.013),smooth=True)
        for side,size in kerbs:
            y=axis+side*width
            a,b=xy(x,y),xy(x,y+side*size)
            use=np.ones(len(x),bool) if avoid is None else avoid(x,side)
            use &= x>=(-2.4 if sign>0 and side>0 else -.7)
            for run in np.split(np.flatnonzero(use),np.flatnonzero(np.diff(np.flatnonzero(use))>1)+1):
                if len(run)<2:
                    continue
                paths=[a[run],b[run]]
                base.strip("Sidewalk",np.stack([coord(q,field.land(q)+.086)
                                                for q in paths],axis=1),"9b9996")
                h=field.land(paths[0])
                base.strip("Stone",np.stack([coord(paths[0],h-.103),coord(paths[0],h+.091)],axis=1),"858581")

    if sign>0:
        def center(x):
            return np.interp(x,[0.,77.,111.,151.,201.],[.071,-.137,-.252,-.758,-3.446])
        band(center,4.52,"Asphalt",[(-1,1.91),(1,2.616)],
             lambda x,side: (x<38.)|(x>68.)|(side>0))
        # Side road beyond the last measured station.
        p=xy([38.,42.,46.,49.,52.,54.,57.,61.,64.,68.],
             [-4.32,-6.62,-11.13,-17.98,-21.12,-20.74,-12.6,-7.3,-5.5,-4.32])
        q=tessellate(Polygon(p),.57).reshape(-1,2)
        base.triangles("Asphalt",coord(q,field.land(q)-.024),smooth=True)
        paint(1.92,36.88,center,6.235,3.18)
        paint(37.18,77.,center,3.01,1.071)
        paint(77.,201.,center,6.24,3.18)
        paint(2.97,201.,lambda x:center(x)+3.302,6.165,3.11,"yellow")
        paint(4.35,36.5,lambda x:center(x)-3.319,6.2,3.17,"yellow")
        paint(37.67,69.01,lambda x:center(x)-3.896,32.,32.,"red",1.12,.005)
        paint(36.84,69.43,lambda x:center(x)-3.304,2.03,.938,"yellow",.119,.017)
        paint(42.83,64.23,lambda x:center(x)-4.531,1.07,.504)
        paint(70.34,201.,lambda x:center(x)-3.26,6.25,3.21,"yellow")
    else:
        def lake(x):
            return 4.91-.0524*x
        def rail(x):
            return np.interp(x,[0.,16.,46.,88.,108.],[-9.72,-9.98,-10.71,-11.23,-11.51])
        band(lake,3.86,"Asphalt",[(1,2.18)])
        band(rail,5.523,"Asphalt",[(-1,2.32)])
        x=spread(-.03,108.,.953)
        a=xy(x,rail(x)+5.51)
        b=xy(x,lake(x)-3.847)
        base.strip("Grass",np.stack([coord(q,field.land(q)+.035)for q in (a,b)],axis=1))
        for v in (a,b):
            h=field.land(v)
            base.strip("Stone",np.stack([coord(v,h-.101),coord(v,h+.071)],axis=1),"9a9a92")
        paint(.81,108.,lake,6.18,3.1)
        paint(.19,108.,lambda x:lake(x)+2.965,6.16,3.23,"yellow")
        paint(1.51,108.,lambda x:rail(x)+1.722,6.05,3.06)
        paint(2.75,108.,lambda x:rail(x)-1.497,6.09,3.09)
        paint(.61,108.,lambda x:rail(x)-4.514,6.24,3.06,"yellow")


def close_edges(folder,site,origin,terrain,cache,line,clouds):
    table={}
    evidence=[]
    municipal=inventory(site,origin)
    inventory_file=folder/"avenues.json"
    trees=json.loads(inventory_file.read_bytes())
    # Rebuilding a boundary must not duplicate the inferred grove.
    registered=[row for row in trees["records"] if not row["id"].startswith("laser.")]
    inferred=[]
    _,caps=site.support_domain(line.axis)
    coverage=site.carriageway.union(caps,grid_size=.001)
    with site.photos() as photo:
        for name,station,sign,t,region,_ in ends(site,origin):
            length=322. if sign<0 else 214.
            if sign<0:
                region=Polygon(t.at([1.,-length,-length,1.],[-90.,-90.,90.,90.],0.)[:,:2])
            base=t.b=Builder()
            field=BoundaryGrade(terrain,np.load(Path(clouds)/("limits-"+name+".npy")),t,sign)
            nearby=coverage.intersection(translate(region,origin[0],origin[1]).buffer(1.))
            road=translate(nearby,-origin[0],-origin[1])
            _apron(base,t,field,road,sign)
            if sign<0:
                tails(t,field)
                extend(t,field)
            railway(t,sign,field)
            structures=list(selected(cache,origin,municipal,region))
            if sign>0:
                street=Polygon(t.at([0.,212.,212.,0.],[-6.,-9.,3.,6.],0.)[:,:2])
            else:
                street=Polygon(t.at([0.,-152.,-198.,-238.,-322.,-322.,-238.,-198.,-152.,0.],
                                    [-18.,-18.,-16.,-10.,6.,23.,6.,3.,4.,10.],0.)[:,:2])
            grove=list(field.grove(name,registered,structures,street))
            inferred.extend(grove)
            roofs=[]
            count=0
            for b in structures:
                tint=("bcafa1","cec6b8","d6d1bf","bfac95","ddd6ca")[b.egid%5]
                for rings in b.walls:
                    surface=_rings(rings)
                    if surface:
                        count+=1
                        base.triangles("Wall",surface[-1],tint)
                for rings in b.roofs:
                    surface=_rings(rings)
                    if surface:
                        roofs.append(surface[-1])
            m=field_mesh(base.materialize(),region,field,photo,origin,roofs)
            windows=facades(m,structures,field,t.o[:2])
            table[name]=m.write(folder,f"approach/{name}.glb","fringe")
            evidence.append(dict(edge=name,anchor_m=station,visual_only=True,
                                 asset_ids=[b.key for b in structures],egids=[b.egid for b in structures],
                                 inferred_windows=windows,inferred_crowns=len(grove),wall_patches=count,roof_patches=len(roofs),
                                 source="swissBUILDINGS3D 3.0 2025 · ©swisstopo",extent_m=length))
    trees["records"]=registered+inferred
    inventory_file.write_text(json.dumps(trees,allow_nan=False,ensure_ascii=False,separators=(",",":")))
    (folder/"fringe.json").write_text(json.dumps(table,separators=(",",":")))
    (folder/"fringe-source.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=1))
    return evidence
