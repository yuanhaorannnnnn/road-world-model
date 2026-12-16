"""Rebuild selected LoD2 structures and transfer the municipal aerial appearance.

Keep the source XYZ surfaces. Rectify oblique colour observations on the
vertical planes and use orthophotos for roof planes. Openings are estimated
only on visible wall photographs. The procedure is a visual interpretation,
not a facade survey, an indoor model, or a source of collision geometry.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import json
import math

import cv2
import numpy as np
from PIL import Image
import shapely
from shapely.geometry import Polygon, Point, shape
from shapely.affinity import translate

from .construction import UP, Builder, colour, tessellate, unit, vertical
from .reproject import OrthoProjector
from .tiles import texture_atlas


@dataclass
class Building:
    key: str
    egid: int
    category: str
    footprint: object
    distance: float
    walls: list
    roofs: list
    bottom: list


def inventory(site, origin, *, radius=None):
    groups = defaultdict(list)
    for f in site.features("roof"):
        groups[f["properties"]["gid"]].append(f)
    if radius is None and hasattr(site,"streetscape"):
        broad = site.streetscape(51.)
    else:
        broad = site.region.buffer(51. if radius is None else radius)
    shapely.prepare(broad)
    buildings = []
    for gid, collection in groups.items():
        base = next((f for f in collection if f["properties"]["type"]=="GroundSurface"),None)
        if not base:
            continue
        props = base["properties"]
        category = props["art"]
        raw = shapely.force_2d(shape(base["geometry"]))
        if not raw.is_valid:
            raw = shapely.make_valid(raw)
        included = int(props["egid"] or 0) in getattr(site, "visible_parcels", ())
        if not raw.area or not (included or broad.intersects(raw)):
            continue
        if category not in ("EO03","EO08","EO12","EO13","EO25","EO20") and not category.startswith("BB"):
            continue
        distance = raw.distance(site.region)
        footprint = translate(raw,-origin[0],-origin[1])
        geometry = defaultdict(list)
        for f in collection:
            kind = f["properties"]["type"]
            for patch in f["geometry"]["coordinates"]:
                geometry[kind].append([np.asarray(ring,dtype=float)-origin for ring in patch])
        buildings.append(Building(gid, int(props["egid"] or 0), category, footprint,
            distance, geometry["WallSurface"], geometry["RoofSurface"], geometry["GroundSurface"]))
    return sorted(buildings,key=lambda b:b.key)


def _rings(rings, normal=None):
    points = rings[0][:-1]
    if len(points)<3:
        return
    centre = points.mean(axis=0)
    p = points-centre
    if normal is None:
        normal = np.cross(p,np.roll(p,-1,axis=0)).sum(axis=0)
        if np.linalg.norm(normal)<1.e-6:
            return
        normal = unit(normal)
    x = unit(np.cross(UP,normal)) if abs(normal[2])<.98 else unit(np.cross([0.,1.,0.],normal))
    y = np.cross(normal,x)
    frame = np.array([x,y])
    transformed = [(r-centre)@frame.T for r in rings]
    domain = Polygon(transformed[0],transformed[1:])
    if not domain.is_valid:
        domain = domain.buffer(0)
    if domain.area<=1.e-6:
        return
    tri = tessellate(domain)
    if not len(tri):
        return
    # Return measured vertices, including non-planarity of roof sections.
    uv = np.vstack(transformed)
    vertices = np.vstack(rings)
    from scipy.spatial import cKDTree
    dist,idx = cKDTree(uv).query(tri.reshape(-1,2))
    actual = centre+tri.reshape(-1,2)@frame
    actual[dist<.001] = vertices[idx[dist<.001]]
    return centre,frame,normal,domain,actual


def _jpeg(pixels):
    out = BytesIO()
    Image.fromarray(pixels).save(out,quality=97,subsampling=0,format="JPEG")
    return out.getvalue()


DEPTH_BAND = (-2.3,1.65)


def _wall_photo(projector, building, frame, normal, centre, domain, xyz, *, with_depth=False):
    x,y = frame
    # Some source solids have reversed rings. Decide orientation from the
    # measured footprint, never the current view direction.
    q = centre[:2]+normal[:2]*.25
    r = centre[:2]-normal[:2]*.25
    if (building.footprint.covers(Point(q)) and not building.footprint.covers(Point(r))):
        normal, x = -normal,-x
        frame = np.array([x,y])
    local = (xyz-centre) @ frame.T
    size = np.ptp(local,axis=0)
    if min(size)<1.24 or domain.area<3 or abs(normal[2])>.07:
        return
    step = max(.075 if building.distance<32 else .11, size.max()/1140)
    bounds = np.ceil(size/step).astype(int)+6
    origin = centre+(local.min(axis=0)-3*step)@frame
    w,h = bounds
    points,z = projector.project(origin,x,y,(w,h),step,depth=DEPTH_BAND)
    observed = np.isfinite(z)
    detail = int(observed.sum())
    if detail < .16*observed.size:
        return
    # Nearest on the same plane for small occlusions. Unsupported stretches
    # get a uniform sampled plaster tint, never a copied neighbouring photo.
    from scipy.ndimage import distance_transform_edt
    dist, near = distance_transform_edt(~observed,return_indices=True)
    pixels = points[tuple(near)]
    valid = points[observed]
    wall_color = np.percentile(valid[::max(1,len(valid)//5000)],68,axis=0)
    pixels[dist*step>.42] = wall_color
    uv = ((xyz-origin) @ frame.T)/(step*bounds)
    uv[:,1] = 1.-uv[:,1]
    observation=pixels,uv,observed,origin,frame,step
    return (observation, z) if with_depth else observation


def _openings(image, valid, scale):
    """Rectangular contrast features, grouped into plausible rows of panes."""
    h,w = valid.shape
    if w*scale<3.2 or h*scale<2.5:
        return []
    lum = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype(np.float32)
    radius = max(3,int(2.0/scale)) | 1
    smooth = cv2.blur(lum,(radius,radius))
    local = (lum < smooth*.81-2) & valid & (lum<146)
    span = max(2,int(.24/scale))
    kernel = np.ones((span,span),np.uint8)
    mask = cv2.morphologyEx(local.astype(np.uint8),cv2.MORPH_CLOSE,kernel)
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    _,labels,stats,centres = cv2.connectedComponentsWithStats(mask)
    boxes = []
    for i,(x,y,dx,dy,area) in enumerate(stats[1:],1):
        if (not .59<=dx*scale<=3.35 or not .75<=dy*scale<=3.55 or not .3<dx/dy<2.7
                or area<dx*dy*.58 or min(x,y,w-x-dx,h-y-dy)<2):
            continue
        centre = np.array([x+.5*dx, h-y-.5*dy])*scale
        size = np.array([dx,dy])*scale
        tint = image[y:y+dy,x:x+dx].mean((0,1))
        boxes.append((centre,size,tint))
    if len(boxes)<2:
        return []
    aligned=[]
    for centre,extent,values in boxes:
        # A single dark blob is poor evidence for a pane. Require support
        # from another bay in the same row or the floor above / below.
        peers = [(q,wh)for q,wh,c in boxes if (.45<np.linalg.norm(centre-q)<8.
                 and np.min(abs(centre-q))<.43 and np.max(abs(extent-wh))<1.1)]
        if peers:
            aligned.append((centre,extent,values))
    return aligned


def _add_frames(builder, centres, sizes, frame, tone):
    if not len(centres):
        return
    pos, dim = np.array(centres),np.array(sizes)
    u,v = frame
    n = np.cross(u,v)
    w,h = dim[:,0,None],dim[:,1,None]
    trim = np.clip(tone*1.37+.03,.13,.87)
    builder.boxes("Glass",pos+n*.046,u*(w-.07),n*.024,v*(h-.07),tone)
    for side in (-1,1):
        builder.boxes("Trim",pos+n*.079+side*u*(w/2-.03),.068*u,.069*n,h*v,trim)
        builder.boxes("Trim",pos+n*.079+side*v*(h/2-.03),w*u,.069*n,.068*v,trim)
    builder.boxes("Trim",pos+n*.066,u*.046,n*.045,h*v,trim)
    builder.boxes("Stone",pos+.105*n-v*h*.5,u*(w+.18),n*.208,v*.075,"c6c3bd")


def _photographs(model, kind, pages):
    """One material per sheet. Split for the 4k GPU texture ceiling."""
    if not pages:
        return
    try:
        photo, trans = texture_atlas([p[2] for p in pages])
    except ValueError:
        if len(pages)==1:
            raise
        cut = len(pages)//2
        _photographs(model,kind,pages[:cut])
        _photographs(model,kind,pages[cut:])
        return
    mat = model.material(kind,texture=model.jpeg(photo,kind),double=True)
    xyz = np.concatenate([p[0] for p in pages])
    uv = np.concatenate([p[1]*scale+bias for p,(scale,bias) in zip(pages,trans)])
    n = np.concatenate([np.broadcast_to(p[3],p[0].shape) for p in pages])
    model.primitive(xyz,np.arange(len(xyz)).reshape(-1,3),mat,uv=uv,normal=n)


class Structures:
    def __init__(self, site, origin, tiles, photos, *, detailed=(), tower=None,replacements=None,specialists=(),frontages=None,terrain=None):
        self.origin, self.tiles, self.photos = origin, tiles, photos
        self.projector = OrthoProjector(tiles)
        self.inventory = inventory(site,origin)
        self.detailed = set(detailed)
        self.tower = tower
        self.replacements = replacements or {}
        self.specialists = tuple(specialists)
        self.frontages = frontages
        self.drawings = getattr(frontages, "drawings", None)
        from .oriels import Attachments
        self.attachments = Attachments(self.inventory) if self.drawings else None
        from .wall_skin import swatches
        self.finishes = swatches(self.drawings)
        self.sashes = self.register = None
        if terrain is not None:
            from .registry import Register
            from .sashes import Fenestration
            self.register = Register(site, origin, self.inventory)
            self.sashes = Fenestration(terrain)

    def draw(self, group):
        base = Builder()
        walls, roofs, evidence = [],[],[]
        from .ownership import Owners
        owners = Owners()
        for b in owners.watch(group,base,walls,roofs):
            proof = dict(id=b.key,egid=b.egid,category=b.category,near_m=round(b.distance,1),
                         planes=0,rectified=0,opening_candidates=0,pixels=0,observed=0)
            if self.register is not None and b.category.startswith("BB"):
                proof["parcel"] = self.register.describe(b)
            evidence.append(proof)
            if b.key in self.replacements:
                proof["interpreted_landmark"]=self.replacements[b.key]
                continue
            if any(f.draw(b,base,proof) for f in self.specialists):
                continue
            if self.frontages:
                for addition in self.frontages.extras:
                    addition(b,base,proof)
            detail = b.egid in self.detailed and b.category.startswith("BB")
            roof_photo = None
            if b.category.startswith("BB") and b.footprint.area>14. and b.roofs:
                vertices = np.concatenate([rings[0] for rings in b.roofs])
                lo,hi = vertices[:,:2].min(0)-.35,vertices[:,:2].max(0)+.35
                dim = np.ceil((hi-lo)/.12).astype(int)
                if max(dim)<=1500:
                    u = (np.arange(dim[0])+.5)/dim[0]
                    v = (np.arange(dim[1])+.5)/dim[1]
                    coords = np.stack(np.meshgrid(u,v[::-1]),axis=-1)
                    rgb,valid = self.photos.sample(lo+self.origin[:2]+coords*(hi-lo))
                    if valid.all():
                        roof_photo = _jpeg(rgb)
            rough = []
            for rings in b.roofs:
                # A constant LoD2 top can be above or below the road as
                # the grade changes. Let the measured road be the only top
                # on both bridges. Retain the separately modelled piers.
                if b.key in ("z41ac437000005e6d","z41ac437000005e78"):
                    proof["deck_replaced_by_measured_grade"]=True
                    continue
                result = _rings(rings)
                if not result:
                    continue
                *_, n,domain,xyz = result
                if roof_photo is not None:
                    rough.append(xyz)
                else:
                    default = {"EO25":"Timber","EO13":"Metal","EO03":"Metal","EO20":"Stone"}.get(b.category,"Stone")
                    base.triangles(default,xyz)
            if rough:
                xyz = np.concatenate(rough)
                uv = (xyz[:,:2]-lo)/(hi-lo)
                uv[:,1] = 1-uv[:,1]
                geom = xyz.reshape(-1,3,3)
                n = unit(np.cross(geom[:,1]-geom[:,0],geom[:,2]-geom[:,0]))
                n[n[:,2]<0] *= -1
                n[np.linalg.norm(n,axis=1)<.5] = UP
                roofs.append((xyz,uv,roof_photo,np.repeat(n,3,axis=0)))
            for index, patches in enumerate(b.walls):
                if b.key in ("z41ac437000005e6d","z41ac437000005e78"):
                    continue
                result = _rings(patches)
                if not result:
                    continue
                centre,frame,normal,domain,xyz = result
                proof["planes"] += 1
                if not b.category.startswith("BB"):
                    base.triangles("Stone" if b.category in ("EO08","EO12") else "Timber" if b.category=="EO25" else "Metal",xyz)
                    continue
                surface = _wall_photo(self.projector,b,frame,normal,centre,domain,xyz,with_depth=True)
                style = self.finishes.get(b.key)
                tone = style.paint if style else None
                if surface is None:
                    base.triangles("Wall",xyz,tone)
                    continue
                photo, depth = surface
                pix,uv,observed,origin,frame,step = photo
                proof["rectified"] += 1
                proof["pixels"] += int(observed.size)
                proof["observed"] += int(observed.sum())
                n = np.cross(*frame)
                if self.drawings and self.drawings.emit(base,b,index,result,photo,DEPTH_BAND,proof,attachments=self.attachments):
                    continue
                if self.frontages and self.frontages.decorate(
                    base,b,frame,xyz,pix,observed,proof,corner=origin,spacing=step,clip=DEPTH_BAND
                ):
                    walls.append((xyz,uv,_jpeg(pix),n))
                    continue
                if detail and self.tower is not None and self.tower(b,centre,n):
                    walls.append((xyz,uv,_jpeg(pix),n))
                    continue
                if self.sashes:
                    from .wall_skin import finish, continue_finish
                    section, bays = self.sashes.draw(base,b,proof,photo,result,index) or (None,())
                    if section is not None:
                        xyz,uv = section.vertices, section.uv
                    if style:
                        grade = self.sashes.grade(origin,frame,np.ptp((xyz-centre)@frame[0]))
                        if continue_finish(base,style,result,photo,grade,section,bays):
                            proof.setdefault("continued_finish",[]).append([index,style.wall])
                            continue
                    display, strong = finish(pix,observed,depth,step,tone,bays)
                    sheet = proof.setdefault("estimated_finish",dict(planes=0,weighted=0,observed=0))
                    sheet["planes"] += 1
                    sheet["weighted"] += strong
                    sheet["observed"] += int(observed.sum())
                    walls.append((xyz,uv,_jpeg(display),n))
                    continue
                walls.append((xyz,uv,_jpeg(pix),n))
                if b.distance>36. or domain.area<9.:
                    continue
                pts,sizes,values = [],[],[]
                for xy,size,tint in _openings(pix,observed,step):
                    q = origin+xy@frame
                    if not domain.covers(Point((q-centre)@result[1].T)):
                        continue
                    pts.append(q)
                    sizes.append(size)
                    values.append(np.clip(np.maximum(tint/255.,.1)**2.1,.018,.32)*[.69,.87,1.])
                proof["opening_candidates"] += len(pts)
                _add_frames(base,pts,sizes,frame,np.array(values))
            if self.drawings:
                self.drawings.complete(b,proof)
            if b.category.startswith("EO") and b.key!="z41ac437000005e6d":
                for patch in b.bottom:
                    result = _rings(patch)
                    if result:
                        base.triangles("Stone",result[-1])
        model = base.materialize()
        _photographs(model,"Facade",walls)
        _photographs(model,"Roof",roofs)
        owners.attach(model)
        return model, evidence
