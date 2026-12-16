"""Read a clipped, attributed subset of the public federal CityGML archive.

Used at city limits where the municipal inventory stops at a legal boundary.
No changes to driving calibration or the contact domain. EPSG:2056 / LN02.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import shapely
from shapely.geometry import Polygon, box

from .buildings import Building


def _polygons(entry, kind, origin):
    out=[]
    for surface in entry.findall("./{*}boundedBy/{*}"+kind):
        for poly in surface.findall(".//{*}Polygon"):
            rings=[]
            for item in poly.findall(".//{*}posList"):
                x=np.fromstring(item.text,sep=" ",dtype=np.float64).reshape(-1,3)-origin
                if len(x)>3 and np.isfinite(x).all():
                    rings.append(x.round(5))
            if rings:
                out.append(rings)
    return out


def collect(path, origin, roi, expected_sha):
    """Yield only ground-bearing buildings. Separate roof-only objects may
    coincide with them, and must never become new solid boxes in the street."""
    path=Path(path)
    h=sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024*1024),b""):
            h.update(chunk)
    if h.hexdigest()!=expected_sha:
        raise ValueError("Unexpected CityGML archive")
    bounds=np.asarray(roi.bounds).reshape(2,2)+origin[:2]
    with ZipFile(path) as archive:
        candidates=[row for row in archive.infolist() if row.filename.endswith(".gml")]
        if len(candidates)!=1 or candidates[0].file_size>2*1024**3:
            raise ValueError("Expected a single municipal CityGML tile")
        with archive.open(candidates[0]) as stream:
            checked=False
            for _,node in ET.iterparse(stream,events=("end",)):
                name=node.tag.rsplit("}",1)[-1]
                if name=="Envelope" and not checked:
                    if node.get("srsName")!="EPSG:2056" or node.get("srsDimension")!="3":
                        raise ValueError("Unsupported geodetic frame")
                    checked=True
                if name!="cityObjectMember":
                    continue
                if not checked:
                    raise ValueError("Missing geographic envelope")
                entry=node.find("{*}Building")
                if entry is not None:
                    egid=entry.findtext("{*}intAttribute[@name='EGID']/{*}value")
                    if egid and egid.isdigit():
                        ground=_polygons(entry,"GroundSurface",origin)
                        if ground:
                            full=np.vstack([g[0][:,:2]for g in ground])+origin[:2]
                            if (np.all(full.max(0)>=bounds[0]) and np.all(full.min(0)<=bounds[1])):
                                footprint=shapely.union_all([Polygon(p[0][:,:2],[q[:,:2] for q in p[1:]]).buffer(0)
                                                             for p in ground],grid_size=.002)
                                if footprint.area>1. and footprint.intersects(roi):
                                    walls=_polygons(entry,"WallSurface",origin)
                                    roofs=_polygons(entry,"RoofSurface",origin)
                                    uid=entry.get("{http://www.opengis.net/gml}id")
                                    if uid and walls and roofs:
                                        yield Building("federal-"+uid, int(egid), "BB-federal",
                                                       footprint,0.,walls,roofs,ground)
                node.clear()


def cache_buildings(path, site, origin, output, *, reach=176.):
    """Cache exact polygon rings at the two municipal boundaries."""
    meta=json.loads(Path(str(path)+".json").read_text())
    tips=[site.axis.at(d)-origin[:2]for d in (0.,site.axis.length)]
    roi=shapely.union_all([box(x-reach,y-reach,x+reach,y+reach)for x,y in tips])
    def rings(a):
        return [[r.tolist() for r in w] for w in a]
    records=[dict(key=b.key,egid=b.egid,footprint=shapely.to_geojson(b.footprint),
                  bottom=rings(b.bottom),roofs=rings(b.roofs),walls=rings(b.walls))
             for b in collect(path,origin,roi,meta["sha256"])]
    if not records:
        raise ValueError("Missing relevant federal solids")
    doc=dict(source=meta,origin=origin.tolist(),bounds=roi.bounds,buildings=records)
    Path(output).write_text(json.dumps(doc,allow_nan=False,separators=(",",":")))
    return len(records)


def neighbours(file,origin):
    doc=json.loads(Path(file).read_bytes())
    if doc["origin"]!=list(origin):
        raise ValueError("Mismatched national origin")
    def rings(a):
        return [[np.asarray(r) for r in w] for w in a]
    for record in doc["buildings"]:
        yield Building(record["key"],record["egid"],"BB-federal",shapely.from_geojson(record["footprint"]),
                       0.,rings(record["walls"]),rings(record["roofs"]),rings(record["bottom"]))

def selected(cache,origin,structures,region):
    ids={b.egid for b in structures if b.egid}
    municipal=shapely.union_all([b.footprint for b in structures if b.category.startswith("BB")],grid_size=.01)
    for b in neighbours(cache,origin):
        if b.egid in ids or not region.intersects(b.footprint):
            continue
        if municipal.intersection(b.footprint).area>.07*b.footprint.area:
            continue
        yield b


def ends(site,origin):
    from .joinery import Frame

    for name,station,sign in [("approach",0.,-1),("departure",site.axis.length,1)]:
        c=site.axis.at(station)-origin[:2]
        f=site.axis.left(station)[::-1]*[1.,-1.]
        t=Frame(None,[*c,0.],np.r_[f,0.])
        extent=Polygon(t.at(np.array([-1.,214.,214.,-1.])*sign,[-90.,-90.,90.,90.],0.)[:,:2])
        outer=54. if sign>0 else 87.
        road=Polygon(t.at(np.array([.04,211.,211.,.04])*sign,[-outer,-outer,49.,49.],0.)[:,:2])
        yield name,station,sign,t,extent,road


def end_cut(site,origin,structures,cache):
    patches=[]
    for _,_,_,_,region,road in ends(site,origin):
        patches.append(road)
        patches.extend(b.footprint.buffer(.91) for b in selected(cache,origin,structures,region))
    return shapely.union_all(patches)


def _plane_clusters(b):
    """Join triangulated wall patches before inferring a street elevation."""
    from .construction import unit
    from collections import defaultdict

    centre=np.array(b.footprint.centroid.coords[0])
    groups=defaultdict(list)
    for piece in b.walls:
        points=piece[0][:-1].copy()
        if len(points)<3:
            continue
        relative=points-points.mean(axis=0)
        n=unit(np.cross(relative,np.roll(relative,-1,axis=0)).sum(axis=0))
        if abs(n[2])>.015 or np.linalg.norm(n)<.98:
            continue
        n=unit(n[:2])
        if b.footprint.contains(shapely.Point(points[:,:2].mean(axis=0)+n*.073)):
            n=-n
        v=points[:,:2]-centre
        offset=float(np.mean(v@n))
        groups[tuple([*np.rint(n*360).astype(int),round(offset/.081)])].append((n,offset,points))
    for group in groups.values():
        normal=unit(np.mean([p[0]for p in group],axis=0))
        foot=centre+normal*np.mean([p[1] for p in group])
        axis=np.r_[-normal[1],normal[0],0.]
        polygons=[]
        for _,_,points in group:
            uv=np.column_stack([(points[:,:2]-foot)@axis[:2],points[:,2]])
            polygons.append(Polygon(uv).buffer(0))
        result=shapely.union_all(polygons,grid_size=.017)
        if result.area>6:
            yield np.r_[foot,0.],axis,result


def facades(model,buildings,field,viewpoint):
    """Nearby town edge. Openings are estimates based on the solid envelope."""
    from .joinery import Frame, between, spread
    from .construction import Builder

    base=Builder()
    count=0
    for building in buildings:
        distance=building.footprint.distance(shapely.Point(viewpoint))
        for foot,axis,shape in _plane_clusters(building):
            t=Frame(base,foot,axis)
            a,z0,b,z1=shape.bounds
            if b-a<3.3:
                continue
            ground=float(field.land(t.at((a+b)/2,-.21,0.)[:2]))
            if not np.isfinite(ground):
                continue
            z0=max(z0,ground)
            floors=max(0,int((z1-z0+.21)/2.937))
            if not floors:
                continue
            loc=between(spread(a+.179,b-.179,3.32))
            for i in range(floors):
                z=z0+1.543+2.922*i
                w,h=1.177,1.582
                xx=[x for x in loc if shape.contains(box(x-w*.57,z-h*.55,x+w*.57,z+h*.55))]
                if not xx:
                    continue
                xx=np.asarray(xx)
                count+=len(xx)
                shade="395456" if (building.egid+i)%2 else "465355"
                if distance>82.:
                    t.rect("Trim",xx,-.069,z,w+.19,.131,h+.17,"e5e0d3")
                    t.rect("Glass",xx,-.146,z,w,.043,h,shade)
                    t.rect("Iron",xx,-.176,z,.064,.039,h,"d1c9bc")
                    continue
                t.bay(xx,-.032,z,w,h,bar=.065,glass=shade,trim="eadfce",mullions=1)
                for side in (-1,1):
                    t.rect("Trim",xx+side*(w*.716),-.07,z,w*.382,.08,h*.956,"446665")
                    y=np.arange(-.61,.65,.139)
                    t.rect("Iron",xx[:,None]+side*(w*.716),-.114,z+y[None,:],w*.34,.044,.022,"344d50")
            for x in (a+.145,b-.145):
                line=shape.intersection(shapely.LineString([(x,z0),(x,z1)]))
                if not line.is_empty and line.length>2.:
                    q=line.bounds
                    t.stroke("Metal",(x,-.123,q[1]),(x,-.123,q[3]),.046,"897b6b",7)
    if base.items:
        base.materialize(model)
    return count
