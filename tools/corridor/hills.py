"""Regional viewshed derived from swisstopo's open 10 m elevations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import shapely
from scipy import ndimage as ndi
from scipy.spatial import Delaunay

from .construction import Builder, colour, coord, unit
from .mesh import Mesh, normals


def read_sheet(path,meta):
    pat = r"swissaltiregio_(\d{4})-(\d{4})_2056_5728.xyz.zip"
    match = re.fullmatch(pat,path.name)
    if not match:
        raise ValueError("Unknown height tile")
    if "1220"+hashlib.sha256(path.read_bytes()).hexdigest()!=meta["file:checksum"].lower():
        raise ValueError("Incorrect height tile checksum")
    corner = np.array([int(x)*1000 for x in match.groups()])
    with ZipFile(path) as archive:
        item,=archive.infolist()
        if item.file_size>55_000_000:
            raise ValueError("Unexpected regional data size")
        with archive.open(item) as f:
            height = np.loadtxt(f,skiprows=1,dtype="f8")
    if height.shape!=(1_000_000,3) or not np.isfinite(height).all():
        raise ValueError(f"Unexpected dimensions for {path.name}")
    x,y,z = height.reshape(1000,1000,3).transpose(2,0,1)
    centres = np.arange(5,10000,10)
    if (not np.all(x==corner[0]+centres[None,:]) or not np.all(y==corner[1]+centres[::-1,None])):
        raise ValueError("Reordered regional grid")
    return corner,z[::-1].astype("f4")


def assemble(directory,dest):
    root=Path(directory)
    catalogue=json.loads((root/"tiles.json").read_bytes())
    tables = [read_sheet(root/key,meta)for key,meta in sorted(catalogue.items())]
    lo=np.min([i for i,_ in tables],axis=0)
    hi=np.max([i for i,_ in tables],axis=0)+10000
    dem = np.full(tuple(((hi-lo)//10)[::-1]),np.nan,"f4")
    for corner,grid in tables:
        x,y=(corner-lo)//10
        dem[y:y+1000,x:x+1000]=grid
    np.savez(dest,lo=lo+5,dem=dem)
    return dict(tiles=len(tables),bbox=[*lo,*hi],z=[np.nanmin(dem),np.nanmax(dem)])


def regional_layers(path, extent, layer="landcover_landcover"):
    """Read a bounding box only, via the GeoPackage's own spatial index."""
    import sqlite3
    if layer not in ("landcover_landcover", "transportation_road", "transportation_railway",
                     "buildings_building", "hydrography_flowingwater"):
        raise ValueError("Unexpected regional table")
    q="tlmregio_" + layer
    with sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        expected=db.execute("SELECT srs_id FROM gpkg_geometry_columns WHERE table_name=?",(q,)).fetchone()
        if expected!=(2056,):
            raise ValueError("Expected national grid")
        records=db.execute(f"""SELECT g.objval,g.geom FROM {q} g
            JOIN rtree_{q}_geom r ON g.id=r.id
            WHERE r.maxx>=? AND r.maxy>=? AND r.minx<=? AND r.miny<=? ORDER BY g.id""", tuple(map(float,extent)))
        for code,b in records:
            if b[:3]!=b"GP\x00" or b[3]&0b11110000 or b[3]&1!=1:
                raise ValueError("Unexpected GeoPackage geometry")
            size=(0,32,48,48,64)[(b[3]>>1)&7]
            geom=shapely.force_2d(shapely.from_wkb(b[8+size:]))
            if not geom.is_valid:
                geom=shapely.make_valid(geom)
            yield code,geom


BIOMES=(
    ("Wiese","889369"),
    ("Siedl","a09f91"),
    ("Wald","52634c"),
    ("See","356579"),
    ("Fels","918c85"),
    ("Geroell","8a897b"),
    ("Gletscher","e5e9e4"),
    ("Sumpf","617650"),
    ("Obstanlage","829045"),
    ("Reben","7e8245"),
    ("Stausee","405f68"),
    ("Stadtzentr","9b9b95"),
)


def cover_grid(cache,topology,dest):
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    with np.load(cache)as f:
        lo,shape=f["lo"]-5,f["dem"].shape
    hi=lo+np.array(shape[::-1])*10
    codes={v:i for i,(v,c)in enumerate(BIOMES)}
    features=regional_layers(topology,[*lo,*hi])
    items=[(g,codes[tag])for tag,g in features if tag in codes]
    mask=rasterize(items,out_shape=shape,transform=from_origin(lo[0],hi[1],10.,10.),dtype="uint8")
    np.save(dest,mask[::-1])
    return np.bincount(mask.ravel())


def regional_model(site,origin,cache,cover_path,*,sea,imagery=None):
    """Multi-resolution context only. Never painted over a supported road.

    Preserve the plan and relative relief far from the city. Lower the common
    base below the municipal surface in the blending band to avoid z fighting.
    National and municipal water observations need not agree on the date.
    """
    with np.load(cache)as f:
        dem,lo=f["dem"],f["lo"]-origin[:2]
    land=np.load(cover_path)
    # Denser where the hills meet the urban fringe, coarser beyond it.
    levels=[(0.,3700.,3),(3700.,8400.,6),(8400.,19_000.,12),(19_000.,65_000.,18)]
    if imagery is not None:
        levels=[(0.,3400.,3),(3400.,7350.,5),(7350.,18_500.,15),(18_500.,65_000.,24)]
    ordinates=[]
    for a,b,step in levels:
        x=np.arange(0,dem.shape[1],step)
        y=np.arange(0,dem.shape[0],step)
        xx,yy=np.meshgrid(x,y)
        d=np.hypot(lo[0]+xx*10,lo[1]+yy*10+1200.)
        mask=(d<b)&(d>=a)&np.isfinite(dem[yy,xx])
        ordinates.append(np.column_stack([xx[mask],yy[mask]]))
    grid=np.vstack(ordinates)
    xy=lo+grid*10.
    x,y=grid.T
    z=dem[y,x].astype(float)-origin[2]
    tag=land[y,x]
    lakes=(tag==3)|(tag==10)
    distance=np.linalg.norm(xy+[0.,1200.],axis=1)
    near=distance<4800.
    dshore=np.full(len(grid),np.inf)
    dshore[near]=shapely.distance(site.region,shapely.points(xy[near]+origin[:2]))
    # A skirt, masked under the measured LiDAR and photographic surfaces.
    # The extra urban coverage continues where the municipal mesh ends.
    # Keep a protective skirt below the route and taper it outside the cut.
    if imagery is None:
        z-=np.clip((1020.-dshore)/710.,0.,1.)*12.5+1.08
    else:
        z-=np.clip((393.-dshore)/212.,0.,1.)*10.5+1.02
    z[lakes & (abs(dem[y,x]-origin[2]-sea)<1.65)]=sea-.19
    cells=Delaunay(xy).simplices
    # The southwest corner of the region has no observations. No chords
    # across it or to invented horizon samples.
    edge=np.linalg.norm(xy[cells]-xy[cells[:,[1,2,0]]],axis=2)
    cells=cells[edge.max(1)<333.]
    xyz=coord(xy,z).astype("f4")
    n=normals(xyz,cells)
    shade=np.clip(.88+.22*n[:,2]-.27*n[:,0]-.08*n[:,1],.72,1.16)
    rgba=np.tile(np.array([0,0,0,255],np.uint8),(len(grid),1))
    rgb=np.array([colour(c)for _,c in BIOMES])[tag]
    rgb*=shade[:,None]
    # Coarse seasonal tints, explicitly not acquired orthophoto textures.
    frost=np.clip((z-1250.)/290.,0.,.68)*np.clip(n[:,2],0.,1.)
    rgb+=frost[:,None]*(colour("dedfde")-rgb)
    rgba[:,:3]=np.rint(np.clip(rgb,0,1)*255).astype(np.uint8)
    m=Mesh()
    mat=m.material("Relief",double=True,roughness=.92)
    if imagery is not None:
        from .skyline import sheet
        pixels,sw,ne,_=imagery
        uv=(xy+origin[:2]-sw)/(ne-sw)
        inside=np.all((uv>=0.)&(uv<=1.),axis=1)
        central=np.all(inside[cells],axis=1)
        near_cells=cells[central]
        a,index=np.unique(near_cells,return_inverse=True)
        tex=m.jpeg(sheet(pixels),"SWISSIMAGE regional overview")
        material=m.material("Basin",double=True,texture=tex,roughness=.92)
        uv[:,1]=1.-uv[:,1]
        m.primitive(xyz[a],index.reshape(-1,3),material,uv=uv[a],normal=n[a])
        cells=cells[~central]
    a,index=np.unique(cells,return_inverse=True)
    m.primitive(xyz[a],index.reshape(-1,3),mat,color=rgba[a],normal=n[a])
    return m
