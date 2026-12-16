"""Build kerbs, pavements, inlaid rails and road markings in the metric frame.

Paint widths and arrow silhouettes are visual interpretations of aerial
measurements. Signal times and legal manoeuvres cannot be read from them.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from functools import cached_property
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
import shapely
from shapely.geometry import Point, LineString, Polygon
from shapely.affinity import translate

from .construction import (Builder, UP, colour, coord, parts, polyline, ribbon,
                           strip_indices, tessellate, unit, vertical)


PIGMENT = {"white":"e0e1da", "yellow":"efbe38", "red":"c74f43"}
# Physical positions of the stops come from the site recipe. This is a
# small standard drawing vocabulary, not a traffic law annotation.
ARROW = {
    "S": [(-2.8,-.105),(1.0,-.105),(.55,-.5),(2.45,0),(.55,.5),(1.,.105),(-2.8,.105)],
    "L": [(-2.6,-.11),(.87,-.11),(1.25,-.02),(1.5,.21),(1.59,.56),(1.99,.35),
          (1.55,1.25),(.98,.4),(1.36,.59),(1.25,.32),(.8,.11),(-2.6,.11)],
}


def _line_shapes(stations, offsets, axis, origin):
    return axis.project(stations,offsets)-origin[:2]


def _bars(anchor, direction, length, width):
    a,b = unit(direction),unit(direction)[::-1]*[-1,1]
    return Polygon(anchor+np.array([[-length,-width],[length,-width],[length,width],[-length,width]])@np.stack([a,b])*.5)


def _paint_shapes(site, origin, recipe, markings):
    axis = site.axis
    for stripe in json.loads((markings/"markings.json").read_bytes()):
        knots = np.asarray(stripe["samples"])
        path = PchipInterpolator(*knots.T)
        for lo,hi in stripe["strokes"]:
            st = np.linspace(lo,hi,int(np.ceil((hi-lo)/.65))+1)
            points = _line_shapes(st,path(st),axis,origin)
            if len(points)<2:
                continue
            yield stripe["ink"], LineString(points).buffer(stripe["width"]/2, cap_style="flat",join_style="mitre")

    ordered = []
    with (recipe/"crossings.csv").open() as f:
        for row in csv.DictReader(f):
            st,t0,t1,length,skew = map(float,row.values())
            # Exact observed extents vary; identical nominal strip dimensions
            # are used across cars, deep shadows and unobserved ends.
            count = max(2,int(round((t1-t0)/.92)))
            width = (t1-t0)/count
            ahead = axis.left(st)[::-1]*[1.,-1.]
            direction = unit(ahead-skew*axis.left(st))
            strip = []
            for t in t0+(np.arange(count)+.5)*width:
                u = st+(t-.5*(t0+t1))*skew
                center = axis.project(u,t)-origin[:2]
                strip.append(_bars(center,direction,length,.48*width))
            ordered.append(shapely.union_all(strip).convex_hull.buffer(1.8))
            for g in strip:
                yield "yellow",g
    main = shapely.union_all(ordered)
    # Crossings on adjoining streets and the extension through Bellevue.
    for group in json.loads((markings/"crossings.json").read_bytes()):
        if group["inside"]<.43 or group["length"]<3.3:
            continue
        bars = []
        for b in group["bars"]:
            ends = np.asarray(b["points"])-origin[:2]
            bars.append(LineString(ends).buffer(.5*b["width"],cap_style="flat"))
        if not any(main.intersects(bar)for bar in bars):
            for bar in bars:
                yield "yellow",bar

    with (recipe/"stops.csv").open() as f:
        for row in csv.DictReader(f):
            st,lo,hi,travel = [float(row[k]) for k in ("station_m","right_m","left_m","travel")]
            line = axis.project(st,[lo,hi])-origin[:2]
            yield "white",LineString(line).buffer(.17,cap_style="flat")
            arrows = row["arrows"]
            for j,label in enumerate(arrows):
                turns = np.array(ARROW[label if label!="R" else "L"])
                if label=="R":
                    turns[:,1] *= -1
                # Tightly spaced special approaches use a simple stop line.
                if (hi-lo)/len(arrows)<2.22:
                    continue
                y = lo+(hi-lo)*(j+.5)/len(arrows)
                station = st-10*travel
                u = axis.left(station)*travel
                q = axis.project(station,y)-origin[:2]
                if station<0 or station>axis.length:
                    continue
                yield "white",Polygon(q+turns@np.stack([u[::-1]*[1,-1],u]))


class Paint:
    def __init__(self, site, origin, road, recipe, markings):
        shapes = list(_paint_shapes(site,origin,Path(recipe),Path(markings)))
        self.features = []
        for kind, poly in shapes:
            if not poly.is_valid:
                poly = shapely.make_valid(poly)
            clipped = poly.intersection(road, grid_size=.001)
            for g in parts(clipped):
                if g.geom_type=="Polygon" and g.area>.01:
                    self.features.append((kind, g))
        self.tree = shapely.STRtree([row[1]for row in self.features])

    def draw(self, bbox, base, road):
        if not len(road):
            return
        domain = shapely.polygons(road[:,:,:2])
        search = shapely.STRtree(domain)
        indices = self.tree.query(bbox)
        for col in PIGMENT:
            shapes = [self.features[i][1]for i in sorted(indices) if self.features[i][0]==col]
            if not shapes:
                continue
            region = shapely.union_all(shapes,grid_size=.001).intersection(bbox)
            if region.is_empty:
                continue
            # Imprint on *the same triangles* as the rendered asphalt.
            # Sampling a separate elevation field made markings float above
            # rough pavement and cast false shadows at driver eye level.
            xyz = imprint(domain,search,road,region)
            if len(xyz):
                xyz[:,2] += .0008 if col=="red" else .0017
                base.triangles("Paint",xyz,PIGMENT[col])


def imprint(domain, search, road, region):
    a,b = search.query(shapely.get_parts(region),predicate="intersects")
    overlap = shapely.intersection(domain[b],shapely.get_parts(region)[a])
    tri,owner = shapely.get_parts(shapely.constrained_delaunay_triangles(overlap),
                                 return_index=True)
    if not len(tri):
        return np.empty((0,3))
    pts = shapely.get_coordinates(tri).reshape(-1,4,2)[:,:3].copy()
    sign = (pts[:,1,0]-pts[:,0,0])*(pts[:,2,1]-pts[:,0,1])-(pts[:,2,0]-pts[:,0,0])*(pts[:,1,1]-pts[:,0,1])
    pts[sign<0] = pts[sign<0,::-1]
    mask = abs(sign)>2.e-8
    xy = pts[mask]
    v0,v1,v2 = road[b[owner[mask]]].transpose(1,0,2)
    normal = np.cross(v1-v0,v2-v0)
    gradient = -normal[:,:2]/normal[:,2,None]
    height = v0[:,None,2]+np.einsum("ijk,ik->ij",xy-v0[:,None,:2],gradient)
    return coord(xy.reshape(-1,2),height.ravel())


def _polys(geom):
    polygons = [p for p in parts(geom) if p.geom_type=="Polygon" and p.area>1.e-4]
    if not polygons:
        return shapely.Polygon()
    return shapely.union_all(polygons,grid_size=.001)


class Street:
    """Clip survey polygons by block, never by a camera or its path history."""
    def __init__(self, site, origin, height, recipe, markings, driver, *, extent=56.0):
        self.site, self.origin, self.height = site, origin, height
        self.extent = extent
        self.corridor = self.local(site.region)
        self.region = self.visual_domain(extent)
        self.deck = self.local(site.deck)
        self.main_deck = self.local(site.parts[2]).buffer(17).intersection(self.deck)
        self.deck_apron = self.main_deck.buffer(3.4)
        shapely.prepare(self.deck_apron)
        base = self.local(site.carriageway)
        # Cadastre ends at an oblique municipal edge at both ends of the route.
        _,caps = site.support_domain(driver.axis)
        self.road = base.union(self.local(caps), grid_size=.001).intersection(self.region)
        self.water = self.local(site.land("av",32,33))
        self.tracks = self.local(site.land("line",32)).intersection(self.region)
        from .track_source import alignments
        self.alignments = tuple(alignments(site.features("line"), self.local))
        self.parvis = None
        if hasattr(site,"forecourt"):
            from .platz import Parvis

            square,apron=map(self.local,site.forecourt)
            self.parvis=Parvis(square,height)
            self.region=self.region.union(square).union(apron)
        self.layers = self._regions()
        from .basins import Basins
        self.basins=Basins(self.layers["Water"],origin,grade=self.z)
        if self.basins.basins:
            self.layers["Water"]=shapely.difference(self.layers["Water"],
                shapely.union_all(list(self.basins.basins.values())),grid_size=.001)
        self.rail_decks = []
        # A line feature is planimetric. Infer its height from surveyed
        # bridge solids if the line runs *on* (not across) the deck.
        for record in site.features("roof"):
            if record["properties"]["type"]!="RoofSurface" or record["properties"]["art"]!="EO08":
                continue
            for ring in record["geometry"]["coordinates"]:
                verts = np.asarray(ring[0])-self.origin
                poly = Polygon(verts[:,:2]).buffer(.31)
                if not poly.is_valid or poly.area<50. or not self.region.intersects(poly):
                    continue
                if abs(float(np.ptp(verts[:,2])))>.2:
                    continue
                if poly.intersects(self.main_deck):
                    continue
                for part in parts(self.tracks.intersection(poly)):
                    if part.geom_type!="LineString" or part.length<6.0:
                        continue
                    mid=np.array(part.centroid.coords[0])
                    top=float(np.mean(verts[:,2]))
                    if top - float(self.height.land(mid)) > 2.3:
                        self.rail_decks.append((part.buffer(2.66,cap_style="square"),top))
        from .track_grade import RailGrade
        self.track_grade = RailGrade(self)
        self.paint = Paint(site,origin,self.road,recipe,markings)
        self.kerbs = self.road.boundary.intersection(
            self.layers["Sidewalk"].union(self.layers["Grass"]).buffer(.26)).difference(self.track_grade.cuts())
        self.shore = self.water.boundary.intersection(self.region).difference(self.deck.buffer(.15))
        self.cover = self.visual_domain(self.extent - 5.)
        for g in [self.region,self.road,self.water,self.cover]:
            shapely.prepare(g)

    def visual_domain(self,radius):
        if hasattr(self.site,"streetscape"):
            return self.local(self.site.streetscape(radius))
        return self.corridor.buffer(radius)

    def local(self, geom):
        return translate(shapely.force_2d(geom),-self.origin[0],-self.origin[1])

    def _regions(self):
        tg = self.site.land
        out = {"Asphalt":self.road}
        for style, codes in {
            "Sidewalk":(12,13), "Grass":(21,23,24,25,26,29,31), "Gravel":(19,), "Ballast":(14,),
            "Paving":(9,20), "Stone":(17,18), "Mulch":tuple(range(8)), "Water":(16,)
        }.items():
            area = self.local(tg("av",*codes)).intersection(self.region)
            if style=="Sidewalk":
                area = area.union(self.main_deck.difference(self.road))
            if style=="Paving" and self.parvis:
                area=area.difference(self.parvis.parcel,grid_size=.001)
            out[style] = _polys(area.difference(self.road))
        return out

    def z(self, xy, kind):
        if kind=="Asphalt":
            return self.height.finish(xy)
        z = self.height.land(xy)
        if kind=="Sidewalk":
            on_deck = shapely.intersects_xy(self.deck_apron,*xy.T)
            if on_deck.any():
                # Crossfall on the outer pedestrian decks is interpreted.
                q = self.site.parts[2]
                projection = shapely.line_locate_point(q,shapely.points(xy[on_deck]+self.origin[:2]))
                spine = shapely.get_coordinates(shapely.line_interpolate_point(q,projection))-self.origin[:2]
                toward = xy[on_deck]-spine
                edge = spine + unit(toward)*7.45
                z[on_deck] = self.height.road(edge)-.01*np.maximum(0,np.linalg.norm(toward,axis=1)-7.45)
            z += .128
        elif kind=="Paving":
            if self.parvis:
                z=self.parvis.apron_grade(xy,z)
            z += .091
        elif kind=="Ballast":
            z = self.track_grade.ballast(xy, z)
        elif kind=="Grass":
            z += .075
        elif kind=="Stone":
            z += .05
        elif kind=="Water":
            z += .21
        if kind in ("Sidewalk","Grass","Paving","Stone") and hasattr(self,"track_grade"):
            return self.track_grade.lower(xy,z)
        return z

    def _paving(self, base, bbox):
        road = []
        for kind,polygon in self.layers.items():
            clipped = shapely.intersection(polygon,bbox,grid_size=.001)
            clipped=self.basins.cut(kind,clipped)
            if clipped.is_empty:
                continue
            step = {"Asphalt":1.25,"Sidewalk":1.25,"Paving":2.5,"Ballast":1.25}.get(kind,5.)
            xy = tessellate(_polys(clipped),step).reshape(-1,2)
            if not len(xy):
                continue
            z = self.z(xy,kind)
            xyz = coord(xy,z)
            base.triangles(kind,xyz,smooth=True)
            if kind=="Asphalt":
                road = xyz.reshape(-1,3,3)
        self.paint.draw(bbox,base,road)

    def _kerbs(self, base, bbox):
        for item in parts(self.kerbs.intersection(bbox)):
            if item.geom_type!="LineString" or item.length<.08:
                continue
            points = polyline(item.coords,1.)
            if len(points)<2:
                continue
            edge = ribbon(points,.18)
            xy = edge.reshape(-1,2)
            z = self.z(xy, "Sidewalk").reshape(-1,2)
            high = np.concatenate([edge,(z+.015)[...,None]],axis=2)
            for side in (0,1):
                line = high[:,side]
                base.strip("Stone",np.stack([line-UP*.22,line],axis=1),"938e84")
            base.strip("Stone",high,"c7c3b9")
            if len(high)>2:
                base.rods("Stone",high[1:-1,0],high[1:-1,1],.006,"79756f",sides=4,cap=False)

    def rail_height(self, xy):
        z=self.height.land(xy)
        for area,level in self.rail_decks:
            lifted=shapely.intersects_xy(area,*xy.T)
            z=np.where(lifted,np.maximum(z,level+.019),z)
        return z

    def build(self, bbox):
        base = Builder()
        self._paving(base,bbox)
        self.basins.draw(base,bbox)
        if self.parvis:
            self.parvis.paving(base,bbox)
        self._kerbs(base,bbox)
        # The track layer is draped after all ground tiles have been built.
        return base
