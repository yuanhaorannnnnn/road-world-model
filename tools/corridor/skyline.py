"""Region surrounding the photographic street.

Neither the reduced imagery nor the building envelopes contribute observations
to the contact surface, reported street alignment, or vehicle controller.
All distances in local coordinates are metres.
"""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image
import shapely

from .construction import UP, colour, unit
from .mesh import Mesh
from .neighbours import _polygons


def _digest(path):
    h=sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def aerial(source):
    """Use only GDAL's internal level 16. A prefix digest is not a file digest."""
    import rasterio
    root=Path(source)
    spec=json.loads((root/"index.json").read_bytes())
    cells={}
    for k,r in spec.items():
        if (r["tile"]!=k or r["spacing_m"]!=1.6 or not k.startswith("swissimage-dop10_")
                or not k.replace("-","").replace("_","").isalnum()):
            raise ValueError("Unexpected overview descriptor")
        x,y=map(int,k.split("_")[-1].split("-"))
        if (x,y) in cells:
            raise ValueError("Duplicate source cell")
        cells[x,y]=r
    lo=np.min(list(cells),axis=0)
    hi=np.max(list(cells),axis=0)+1
    w,h=hi-lo
    if w*h!=len(cells) or max(w,h)>16:
        raise ValueError("Incomplete aerial mosaic")
    rgb=np.empty((h*625,w*625,3),np.uint8)
    for (x,y),r in cells.items():
        f=root/(r["tile"]+".head")
        if not f.stat().st_size==r["bytes"]<=2*1024**2 or _digest(f)!=r["sha256"]:
            raise ValueError("Changed COG prefix")
        with rasterio.io.MemoryFile(f.read_bytes())as mem,mem.open()as dataset:
            if (dataset.crs.to_epsg()!=2056 or dataset.width!=10000 or dataset.height!=10000
                    or dataset.count!=3 or 16 not in dataset.overviews(1)
                    or list(dataset.bounds)!=[x*1000,y*1000,x*1000+1000,y*1000+1000]):
                raise ValueError("Unsupported aerial overview")
            a=dataset.read(out_shape=(3,625,625))
            if sha256(a.tobytes()).hexdigest()!=r["overview_sha256"]:
                raise ValueError("Changed overview pixels")
            i,j=hi[1]-1-y,x-lo[0]
            rgb[i*625:(i+1)*625,j*625:(j+1)*625]=a.transpose(1,2,0)
    return rgb,lo*1000.,hi*1000.,spec


def sheet(rgb,limit=4096):
    picture=Image.fromarray(rgb)
    picture.thumbnail((limit,limit),Image.Resampling.LANCZOS)
    data=BytesIO()
    picture.save(data,format="JPEG",quality=91,subsampling=0)
    return data.getvalue()


def _masses(archive,origin,bounds,expected):
    """Read footprint and eave/ridge bands, without allocating a city DOM."""
    if _digest(archive)!=expected:
        raise ValueError("Changed CityGML")
    lo,hi=bounds
    with ZipFile(archive)as f:
        candidates=[r for r in f.infolist()if r.filename.endswith(".gml")]
        if len(candidates)!=1 or candidates[0].file_size>4*1024**3:
            raise ValueError("Expected a single local CityGML map sheet")
        with f.open(candidates[0]) as document:
            ref=False
            for _,node in ET.iterparse(document,events=("end",)):
                if node.tag.endswith("}Envelope"):
                    if node.get("srsName")!="EPSG:2056" or node.get("srsDimension")!="3":
                        raise ValueError("Unexpected CityGML coordinate system")
                    ref=True
                if not node.tag.endswith("}cityObjectMember"):
                    continue
                if not ref:
                    raise ValueError("Missing georeference")
                member=node.find("{*}Building")
                node.clear()
                if member is None:
                    continue
                key=member.get("{http://www.opengis.net/gml}id")
                if not key:
                    continue
                foot=_polygons(member,"GroundSurface",origin)
                if not foot:
                    continue
                points=np.concatenate([q[0] for q in foot])
                if not ((points[:,:2].max(0)>lo).all() and (points[:,:2].min(0)<hi).all()):
                    continue
                roof=_polygons(member,"RoofSurface",origin)
                if not roof:
                    continue
                xyz=np.concatenate([q[0] for q in roof])
                z=float(points[:,2].min())
                top=float(xyz[:,2].max())
                if top-z<2.6:
                    continue
                extent=points[:,:2].max(0)-points[:,:2].min(0)
                if extent.prod()<19. or extent.max()>390.:
                    continue
                low=float(np.percentile(xyz[:,2],17))
                eave=min(top,max(low,z+2.11))
                for index,rings in enumerate(foot):
                    xy=rings[0][:-1,:2]
                    if len(xy)>=3:
                        yield key+"."+str(index),xy,(z,eave,top)


def cache_mass(path,origin,bounds,dest):
    """A compact cache of polygons, not arbitrary Python objects."""
    path=Path(path)
    ref=json.loads(Path(str(path)+".json").read_bytes())
    keys=[]
    heights=[]
    xy=[]
    for label,outline,z in _masses(path,origin,bounds,ref["sha256"]):
        keys.append(label)
        xy.append(outline)
        heights.append(z)
    if not xy:
        raise ValueError("Empty CityGML intersection")
    starts=np.cumsum([0]+[len(p) for p in xy])
    np.savez_compressed(dest,source=ref["sha256"],origin=origin,bounds=bounds,
                         id=np.array(keys),offsets=starts,xy=np.vstack(xy).astype("<f4"),
                         levels=np.array(heights,dtype="<f4"))
    return len(keys)



def _footprints(path,origin,ground):
    """One rectangle per grouped ground mesh. Never extrude triangles separately."""
    with np.load(path,allow_pickle=False)as f:
        if not np.array_equal(f["origin"],origin):
            raise ValueError("Different local frame for the urban backdrop")
        labels=f["id"]
        offsets=f["offsets"]
        xyz=f["xy"].astype(float)
        z=f["levels"].astype(float)
        source=str(f["source"])
    if (not len(labels) or str(labels[0]).split(".")[-1]!="0" or
            xyz.ndim!=2 or xyz.shape[1]!=2 or not np.isfinite(xyz).all() or
            not np.isfinite(z).all() or offsets.shape!=(len(labels)+1,) or
            offsets[-1]!=len(xyz) or offsets[0]!=0 or np.min(np.diff(offsets))<3):
        raise ValueError("Malformed ground patch cache")
    # Adjacent ground patches with the same federal ID are one footprint.
    starts=np.where(np.char.endswith(labels,".0"))[0]
    unique=np.char.rpartition(labels[starts],".")[:,0]
    if len(np.unique(unique))!=len(unique):
        raise ValueError("Repeated federal building identity")
    first=offsets[starts]
    bounds=np.stack([np.minimum.reduceat(xyz,first,axis=0),
                     np.maximum.reduceat(xyz,first,axis=0)],axis=1)
    center=bounds.mean(axis=1)
    grade=z[starts]
    height=grade[:,2]-grade[:,0]
    area=np.prod(bounds[:,1]-bounds[:,0],axis=1)
    # Keep lower tiers outside the close photographic reconstruction. At
    # long distances retain tall buildings and landmark-scale envelopes.
    distance=ground.query(center)[0]
    keep=((distance>239.) & (distance<4300.) &
          ((distance<1450.) | (height>25.) | (area>1800.)) &
          ((distance<2875.) | (height>39.) | (area>4580.)) &
          (height>3.2) & (area>49.))
    indices=np.repeat(np.arange(len(first)),np.diff(np.r_[first,len(xyz)]))
    points=shapely.multipoints(shapely.points(xyz),indices=indices)
    g=shapely.oriented_envelope(shapely.convex_hull(points[keep]))
    good=shapely.area(g)>37.
    selected=shapely.get_coordinates(g[good]).reshape(-1,5,2)[:,:4]
    return source,unique[keep][good],selected,grade[keep][good],distance[keep][good]


def city_geometry(files, site, origin, context, camera_bounds):
    from scipy.spatial import cKDTree
    rgb,lo,hi,_=context
    path=shapely.get_coordinates(shapely.segmentize(site.region,20.))-origin[:2]
    ground=cKDTree(path)
    sheets=[]
    accepted=[]
    retained=set()
    for file in files:
        sha,ids,outlines,levels,distances=_footprints(file,origin,ground)
        # A CityGML feature can be delivered in more than one map sheet.
        keep=np.array([s not in retained for s in ids],dtype=bool)
        retained.update(ids[keep])
        sheets.append(dict(source=sha,count=int(keep.sum())))
        accepted.append((outlines[keep],levels[keep],distances[keep]))
    footprint,grade,distances=[np.concatenate(items,axis=0)for items in zip(*accepted)]
    if not len(footprint):
        raise ValueError("Empty skyline")
    # The high-detail municipal mesh is more faithful wherever available.
    # Its footprint excludes water and places outside the city boundary.
    centre=footprint.mean(axis=1)
    if camera_bounds:
        coverage=shapely.union_all([shapely.box(*a,*b) for a,b in camera_bounds])
        shapely.prepare(coverage)
        inside=shapely.intersects_xy(coverage,*centre.T)
        valid=~inside | (distances>753.)
        footprint,grade,centre=footprint[valid],grade[valid],centre[valid]
        distances=distances[valid]
    # Orient edge 0 along the long side and construct one hip or flat
    # roof. Eaves and ridge follow measured vertical bands, not floor counts.
    edges=np.roll(footprint,-1,axis=1)-footprint
    l=np.linalg.norm(edges,axis=2)
    flip=l[:,0]<l[:,1]
    footprint[flip]=np.roll(footprint[flip],-1,axis=1)
    base,eave,top=grade.T
    delta=top-eave
    eave=np.maximum(eave,top-np.minimum(l[:,:2].min(1)*.48,8.))
    top=np.where(delta<.89,eave+.06,top)
    long_axis=footprint[:,1]-footprint[:,0]
    p,q=centre-.319*long_axis,centre+.319*long_axis
    def pack(plane,alt):
        return np.concatenate([plane,np.broadcast_to(alt[:,None,None],(*plane.shape[:2],1))],axis=2)
    # Extend down beneath the regional survey skirt, never above the apex.
    verts=np.concatenate([pack(footprint,base-14.),pack(footprint,eave),
                          pack(np.stack([p,q],axis=1),top)],axis=1)
    triangles=np.array([[0,1,4],[1,5,4],[1,2,5],[2,6,5],[2,3,6],[3,7,6],
                        [3,0,7],[0,4,7],[4,5,9],[4,9,8],[5,6,9],[6,7,8],[6,8,9],[7,4,8]],int)
    # Vary the aggregate tone with the real roof colour. Ground shadows
    # within an aerial image are not projected as windows onto facades.
    uv=(centre+origin[:2]-lo)/(hi-lo)
    u=np.clip(uv[:,0]*rgb.shape[1],1,rgb.shape[1]-2).astype(int)
    v=np.clip((1.-uv[:,1])*rgb.shape[0],1,rgb.shape[0]-2).astype(int)
    pixel=sum(rgb[v+y,u+x].astype(float)for y in (-1,0,1)for x in (-1,0,1))/(9*255.)
    tile=np.clip(.77*pixel**2.2+.046,.061,.53)
    wall=np.clip(tile*.56+np.array([.235,.227,.213]),.18,.58)
    shade=.82+.18*(unit(footprint-centre[:,None,:])@np.array([-.75,-.661]))
    # Independent triangles at the eave allow different facade/roof colour.
    positions=np.concatenate([verts,verts[:,4:8]],axis=1)
    triangles[8:]=np.where(triangles[8:]<8,triangles[8:]+6,triangles[8:])
    tint=np.concatenate([
        wall[:,None,:]*shade[:,:,None]*.45,wall[:,None,:]*shade[:,:,None]*.83,
        np.broadcast_to(tile[:,None,:]*1.3,(len(tile),2,3)),tile[:,None,:]*shade[:,:,None]
    ],axis=1)
    tint=np.clip(tint.reshape(-1,3),0.,1.)
    rgba=np.column_stack([np.rint(tint*255.),np.full(len(tint),255)]).astype(np.uint8)
    faces=triangles[None,:,:]+np.arange(len(footprint))[:,None,None]*positions.shape[1]
    return positions.reshape(-1,3),faces.reshape(-1,3),rgba,dict(
        inputs=sheets,shapes=len(footprint),nearest_m=round(float(min(distances)),2),
        farthest_m=round(float(max(distances)),2),form="simple envelopes on oriented plan bounds",
        source="©swisstopo · swissBUILDINGS3D 3.0 · 2025")


def append_skyline(mesh,files,site,origin,context,camera_bounds):
    xyz,tri,rgba,summary=city_geometry(files,site,origin,context,camera_bounds)
    mat=mesh.material("Horizon",double=True,roughness=.88)
    mesh.primitive(xyz,tri,mat,color=rgba)
    return summary
