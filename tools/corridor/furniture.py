"""Small streetscape assemblies.

The source datasets supply point locations, some types, and very little
height or orientation data. All fittings and the inferred overhead network
are *static visual props*. No signal phase is provided to a controller.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import math

import numpy as np
import shapely
from shapely.geometry import Point
from shapely.ops import nearest_points

from .construction import Builder, UP, coord, parts, unit, vertical, polyline
from .joinery import Frame
from .streetside import WHEELS, receptacle


POLE = "575c5e"
POST = "414b49"
IRON = "424749"
STAINLESS = "bec0b9"
DARK = "252b29"


def pad_points(model):
    x, y = (.793,.507) if "Tisch" in model else (.752,.214)
    return np.array([[-x,-y], [x,-y], [-x,y], [x,y]])


def park_bench(t, model, shade=0, levels=None,base_fraction=1.):
    pads = np.zeros((2,2)) if levels is None else np.asarray(levels).reshape(2,2)
    wood = ["957048","786443","745338","725941","8b6c49"][shade%5]
    table = "Tisch" in model
    if table:
        t.rect("Timber",0.,np.arange(-3,4)*.102,.738,2.007,.095,.06,wood)
        for sign in (-1,1):
            t.rect("Timber",0.,np.arange(-1,2)*.107+sign*.732,.411,2.007,.103,.069,wood)
        for k,x in enumerate((-.793,.793)):
            for j,sign in enumerate((-1,1)):
                h = pads[j,k]
                t.stroke("Iron",(x,sign*.507,h),(x,-sign*.292,.707),.043,POST,5)
                t.rect("Iron",x,sign*.507,h+.009,.13,.129,.024,POST)
        return
    back = not model.startswith("ohne")
    arms = "Armlehnen" in model
    q=np.array([-.752,.752])
    t.rect("Iron",q,0.,.345,.083,.519,.068,POST)
    for j,side in enumerate((-1,1)):
        t.stroke("Metal",(q,.214*base_fraction*side,pads[j]),(q,.154*side,.334),.036,POST,6)
        t.rect("Iron",q,side*.214*base_fraction,pads[j]+.015,.11,.124,.036,POST)
        t.stroke("Bright",(q+.039,side*.214*base_fraction,pads[j]+.026),(q+.039,side*.214*base_fraction,pads[j]+.04),.011,STAINLESS,6,cap=True)
    t.rect("Timber",0,np.arange(-2,3)*.096,.415,1.985,.088,.068,wood)
    if back:
        t.stroke("Metal",(q,.169,.187),(q,.338,.847),.036,POST,6,cap=True)
        t.rect("Timber",0,.265+np.arange(3)*.027,.595+np.arange(3)*.114,
               1.985,.062,.103,wood)
    if arms:
        t.rect("Iron",q,0,.638,.041,.52,.056,POST)
        t.rect("Iron",q,-.221,.521,.04,.04,.201,POST)


def drinking_basin(t):
    t.turning("Stone",0,0,-.102,[(0,.29),(.561,.238),(.629,.427),(.78,.472),(.845,.47),
              (.876,.419),(.86,.37),(.704,.307),(.699,.003)],"b4a996",12)
    t.turning("Water",0,0,.749,[(0,.32),(.006,.001)],"709191",12)
    t.stroke("Metal",(0,.399,.648),(0,.399,1.26),.044,"6c8476",9)
    t.stroke("Metal",(0,.399,1.237),(0,.059,1.237),.027,"6c8476",9,cap=True)


def mast(t,h,*,heavy=False):
    w = .104 if heavy else .078
    t.turning("Metal",0,0,-.163,[(0,w*1.42),(.41,w*1.42),(.563,w*1.18),(.771,w),
                   (h+.161,w*.565),(h+.176,w*.18)],POLE,9)
    t.turning("Iron",0,0,0,[(.125,w*1.46),(.168,w*1.46)],IRON,8)
    t.rect("Metal",0,-w,.779,.069,.021,.241,"858983")


def lamp(t,h,*,heritage=False,over=False):
    if heritage:
        t.turning("Iron",0,0,h,[(0,.038),(.19,.081),(.244,.195),(.261,.205)],POST,10)
        t.turning("Lamp",0,0,h,[(.25,.176),(.63,.229),(.676,.15)],"e6e4d7",8)
        a=np.arange(4)*np.pi/2
        t.stroke("Iron",(.199*np.cos(a),.199*np.sin(a),h+.252),
                 (.245*np.cos(a),.245*np.sin(a),h+.679),.014,POST,4)
        t.turning("Metal",0,0,h,[(.64,.277),(.696,.272),(.83,.062),(.883,.016)],POST,10)
    else:
        t.rect("Metal",0,0,h,.767,.383,.12,"707775")
        t.rect("Lamp",0,0,h-.078,.671,.322,.067,"dae2dc")
        t.rect("Trim",[-.125,.125],0,h-.109,.024,.364,.017,"a7b7b0")
        if over:
            t.stroke("Iron",(0,0,h+.06),(0,0,h+.335),.038,DARK,6)
            t.rect("Metal",0,0,h+.313,.271,.095,.059,DARK)


def suspension(b,p,q,sag=.234,r=.012):
    n=max(3,math.ceil(np.linalg.norm(p-q)*.29))
    u=np.linspace(0,1,n)[:,None]
    line=p+(q-p)*u-4.*u*(1.-u)*sag*UP
    b.cable("Iron",line,r,"383a39",sides=4)


def signal(t,x,y,z,*,pedestrian=False):
    """Dark lenses, never imply a permission or a timing plan."""
    count=2 if pedestrian else 3
    gap=.225 if pedestrian else .265
    w=.29 if pedestrian else .344
    r=.093 if pedestrian else .108
    t.rect("Iron",x,y,z,w,.199,gap*count+.123,DARK)
    t.rect("Trim",x,y-.103,z,w-.038,.012,gap*count+.071,"494e49")
    for i,c in enumerate(("591f19","184033")if pedestrian else ("591e19","624822","1a4135")):
        h=z+((count-1)/2-i)*gap
        t.stroke("Glass",(x,y-.119,h),(x,y-.137,h),r,c,12,cap=True)
        a=np.linspace(0.,np.pi,8)
        u,h=x+np.cos(a)*(r+.016),h+np.sin(a)*(r+.016)
        t.panel("Iron",(u[:-1],y-.119,h[:-1]),(u[1:],y-.119,h[1:]),
                (u[1:],y-.268,h[1:]),(u[:-1],y-.268,h[:-1]),"292c27")


def signal_post(t,span):
    high=bool(span)
    mast(t,5.974 if high else 3.561,heavy=high)
    t.stroke("Iron",(0,-.057,3.071),(0,-.273,3.071),.046,DARK)
    signal(t,0,-.274,3.062)
    t.rect("Metal",0,.027,1.204,.215,.194,.246,"e4b131")
    if high:
        t.stroke("Metal",(0,0,5.74),(span,0,5.824),.086,POLE,8,top=.047,cap=True)
        t.stroke("Metal",(0,0,4.57),(span*.464,0,5.78),.039,POLE,6)
        t.rect("Trim",span,-.042,5.509,.508,.064,1.207,"eeeadc")
        t.rect("Iron",span,-.095,5.509,.448,.083,1.142,DARK)
        signal(t,span,-.226,5.504)


def bollard(t,*,sign=False):
    """Refuge marker. Geometry is inferred from island plan lines."""
    t.turning("Trim",0,0,0,[(0,.141),(.122,.118),(.772,.087),(.864,.077),(.893,.01)],
              "eceae1",8)
    for z in (.427,.631):
        t.turning("Paint",0,0,z,[(0,.122),(.101,.114)],"244fa0",8)
    if not sign:
        return
    t.stroke("Metal",(0,0,.57),(0,0,1.307),.042,POLE)
    t.stroke("Bright",(0,.041,1.211),(0,-.027,1.211),.281,"dfe0dc",24,cap=True)
    t.stroke("Trim",(0,-.031,1.211),(0,-.047,1.211),.254,"204a91",24,cap=True)
    t.stroke("Trim",(-.142,-.056,1.346),(.117,-.056,1.113),.034,"fdfdf4",5,cap=True)
    t.panel("Trim",(.156,-.081,1.067),(.14,-.081,1.276),
            (-.048,-.081,1.073),(.02,-.081,1.068),"f9faf8")



class DistrictDetail:
    """A block index and provenance log, reusable for additional street assets."""
    def __init__(self,street,span=100):
        self.street = street
        self.span = span
        self.cells = defaultdict(Builder)
        self.log = []
        self.counts = Counter()
        self.keepout = street.road.buffer(.236)
        self.shoreline = street.water.difference(street.deck.buffer(.12))
        self.deck = street.main_deck.buffer(1.07)
        self.floor = street.layers["Sidewalk"].buffer(.295)
        self.paved = street.layers["Paving"]
        for layer in (self.keepout,self.deck,self.shoreline,self.floor,self.paved):
            shapely.prepare(layer)

    def xyz(self,xy):
        points=np.array(xy,float).reshape(-1,2)
        z=self.street.height.land(points)
        slab=shapely.intersects_xy(self.floor,*points.T) | shapely.intersects_xy(self.deck,*points.T)
        paving=shapely.intersects_xy(self.paved,*points.T)
        on=shapely.intersects_xy(self.street.road,*points.T)
        z[on]=self.street.height.road(points[on])
        if slab.any():
            z[slab]=self.street.z(points[slab],"Sidewalk")
        z[paving]+=.091
        return coord(points,z).reshape((*np.shape(xy)[:-1],3))

    def record(self,key,xy,source=None,note=None):
        self.counts[key]+=1
        self.log.append(dict(category=key,local_m=np.round(xy,3).tolist(),ids=source,note=note))
        return self.builder(xy)

    def builder(self,xy):
        return self.cells[tuple(np.floor(np.array(xy)[:2]/self.span).astype(int))]

    def address(self,xy):
        x,y=np.floor(np.asarray(xy)[:2]/self.span).astype(int)
        return f"e{x}n{y}"

    def allowed(self,xy):
        return (shapely.intersects_xy(self.street.cover,*xy)
                and not shapely.intersects_xy(self.keepout,*xy)
                and not shapely.intersects_xy(self.shoreline,*xy))

    def emit(self,folder,stem="details"):
        result={}
        for (x,y),b in sorted(self.cells.items()):
            m=b.materialize()
            if not m.faces:
                continue
            key=f"e{x}n{y}"
            result[key]=m.write(folder,f"{stem}/{key}.glb",stem)
        (folder/(stem+".json")).write_text(json.dumps(result,separators=(",",":"),allow_nan=False))
        info=dict(schema="roadworld.assemblies.v1",counts=dict(self.counts),features=self.log)
        (folder/(stem+"-source.json")).write_text(json.dumps(info,separators=(",",":"),
                                                             ensure_ascii=False,allow_nan=False))
        return result


class Fixtures(DistrictDetail):
    def __init__(self,street,recipe,*,skin=None,points=None):
        super().__init__(street)
        self.skin=skin
        self.sitting=[]
        self.recipe=Path(recipe)
        self.origin=street.origin[:2]
        self.site=street.site
        self.spine=street.local(self.site.spine)
        self.refuges=street.local(self.site.land("av",13)).intersection(street.cover)
        self.used = []
        self.poles = []
        self.crossings = []
        # Prevent inferred wire and lamp anchors from landing on any of the
        # neighbouring tracks. Include uncut alignments near the block edges.
        from .track_source import post_exclusion
        self.no_posts = post_exclusion(street.alignments)
        self.walls = []
        self.used_wires = set()
        self.bridge = street.main_deck.buffer(.43)
        self.way = street.road
        self.garden = street.layers["Grass"]
        self.candidates = street.layers["Sidewalk"].union(self.garden).union(self.paved)
        for item in (self.candidates,self.way,self.garden,self.bridge):
            shapely.prepare(item)
        from .quay_wall import QuaySeats
        self.quay=QuaySeats(street,self.items("seats"),points)
        from .tram_grid import ContactGrid, present
        self.transit = ContactGrid(self) if present(self.site) else None

    def items(self,layer):
        for f in self.site.features(layer):
            p = np.asarray(f["geometry"]["coordinates"][:2])-self.origin
            if shapely.intersects_xy(self.street.cover,*p):
                yield p,f["properties"],f["id"]

    def along(self,xy):
        p=Point(xy)
        d=self.spine.project(p)
        c=self.site.axis.at(d)-self.origin
        l=self.site.axis.left(d,reach=5.)
        return d,c,l[::-1]*[1.,-1.],l

    def anchor(self,p,normal,sign):
        q = p+normal*sign*np.arange(.55,25.58,.261)[:,None]
        test = (shapely.contains_xy(self.candidates,*q.T)
              & ~shapely.intersects_xy(self.keepout,*q.T)
              & ~shapely.intersects_xy(self.shoreline,*q.T)
              & ~shapely.intersects_xy(self.no_posts,*q.T))
        idx = np.flatnonzero(test)
        if not len(idx):
            return None
        i = int(idx[0])
        # A signal bollard or a narrow refuge is a poor span anchor.
        return q[next((j for j in range(i+2,i-1,-1)if j<len(q) and test[j]),i)]

    def add_post(self,p,h,*,lamp_count=0,along=None):
        if self.transit is not None:
            registered=self.transit.mounting(p,"suspension",.86)
            if registered is not None:
                return np.r_[registered.foot[:2],min(registered.roof,registered.foot[2]+h)]
        for q,high in reversed(self.poles):
            if abs(h-high)<.42 and np.sum((p-q)**2)<.68:
                return self.xyz(q)+UP*high
        self.poles.append((p,h))
        g=self.xyz(p)
        q=Frame(self.builder(p),g,vertical(along if along is not None else [1,0]))
        mast(q,h,heavy=h>6.)
        return q.at(0,0,h)

    def lamp_support(self, q, height, *, heavy):
        shared=self.transit.mounting(q.o[:2],"lamp",.70) if self.transit else None
        if shared is None:
            mast(q,height,heavy=heavy)
            return
        # Preserve the lighting centroid. Tie its fixture to the actual mast.
        head=q.o+UP*(height-.25)
        base=np.r_[shared.foot[:2],min(shared.roof,head[2])]
        if np.linalg.norm(head-base)>.073:
            q.b.rods("Metal",base,head,.05,POLE,sides=6)
        q.b.rods("Iron",head-UP*.065,head+UP*.25,.084,IRON,sides=6)

    def seats(self):
        tasks=[]
        for layer in ("seats","bins","fount"):
            for xy,attr,oid in self.items(layer):
                if layer=="seats" and self.quay.draw(self,xy,oid):
                    continue
                if not self.allowed(xy):
                    self.record("excluded",xy,[oid],"road or water clearance")
                    continue
                d,c,f,l=self.along(xy)
                if layer=="seats":
                    # Generally toward the lake. Use the short vector to a
                    # nearby bank or path, not an axis extrapolated over land.
                    p=Point(xy)
                    target=nearest_points(p,self.street.shore if self.street.shore.distance(p)<35.
                                         else self.floor.boundary)[1]
                    delta=np.array(target.coords[0])-xy
                    if np.linalg.norm(delta)>.2:
                        l=-unit(delta)
                        f=l[::-1]*[1.,-1.]
                    ends=xy+np.array([-.984,.984])[:,None]*f
                    if any(not self.allowed(p)for p in ends):
                        self.record("excluded",xy,[oid],"inferred seat overlaps clearance")
                        continue
                if layer=="fount" and self.street.basins.contains(attr["brunnennummer"],xy):
                    self.record(layer,xy,[oid],"surveyed basin outline with a separately modelled rim")
                    self.log[-1]["basin"]=str(attr["brunnennummer"])
                    continue
                b = self.record(layer,xy,[oid],"orientation and geometry inferred")
                note = self.log[-1]
                model = attr.get("sitzbankmodelle") or ""
                pads = pad_points(model) if layer=="seats" else None
                if layer=="bins":
                    note.update(type=attr.get("gefaesstyp_txt"), season=attr.get("saison_txt"),
                                nominal=attr.get("dimension_txt"), variant=attr.get("auspraegung_1_txt"))
                    if note["type"]=="Container":
                        pads=WHEELS
                pi = xy[None] if pads is None else xy + pads @ np.stack([f,l])
                tasks.append((b,note,xy,f,pi,model,attr))
        if not tasks:
            return
        # Resolve one batch of point-to-triangle queries per city cut.
        initial=self.xyz(np.array([a[2] for a in tasks]))[:,2]-.018
        points=np.vstack([item[4] for item in tasks])
        z=np.full(len(points),np.nan)
        caps=np.zeros(len(z),dtype=bool)
        if self.skin is not None:
            from .sidewalk import seat_placement
            initial_z=np.repeat(initial,[len(q[4])for q in tasks])
            z,caps=self.skin.fittings(points,initial_z)
            seat_placement(self.skin,tasks,initial,z,caps,self.allowed)
        i=0
        for (b,note,xy,f,pi,model,attr), prior in zip(tasks,initial):
            h=z[i:i+len(pi)]
            rim=caps[i:i+len(pi)]
            i+=len(pi)
            observed=np.isfinite(h)
            levels=np.where(observed,h,prior)
            deck=float(np.max(levels))
            offsets=levels-deck
            note["support"] = {
                "original_z_m": float(prior),
                "base_m": deck,
                "surface": ["shore" if r else ("ground" if ok else None) for r,ok in zip(rim,observed)],
                "pins_m": [[float(x),float(y),float(v) if ok else None]
                           for (x,y),v,ok in zip(pi,h,observed)],
            }
            if self.skin is not None and not observed.all():
                # Keep the observation and its reason. Do not float a prop
                # above open water or secretly move it to the next pavement.
                note["original_category"]=note["category"]
                self.counts[note["category"]]-=1
                self.counts["excluded"]+=1
                note["category"]="excluded"
                note["note"]="support not established at the surveyed centre and inferred footprint"
                continue
            t=Frame(b,np.array([*xy,deck]),vertical(f))
            if note["category"]=="seats":
                pad=shapely.multipoints(t.at([-1.,1.,1.,-1.],[-.25,-.25,.25,.25],0.)[:,:2])
                self.sitting.append(shapely.convex_hull(pad).buffer(.14,join_style="mitre"))
                park_bench(t,model,int(attr["objectid"]),offsets,note.get("seat_base_fraction",1.))
            elif note["category"]=="bins":
                receptacle(t,attr,offsets)
            else:
                drinking_basin(t)

    def lights(self):
        for loc,seat,length in self.quay.seats.values():
            ends=loc+np.array([-.5,.5])[:,None]*seat.forward*length
            self.sitting.append(shapely.LineString(ends).buffer(.5*seat.width+.12,cap_style="square"))
        seats=shapely.STRtree(self.sitting)
        lamps=defaultdict(list)
        for xy,attr,oid in self.items("lamps"):
            if attr.get("art_txt")!="Beleuchtung":
                continue
            lamps[tuple(xy.round(1))].append((xy,attr,oid))
        over=[]
        for group in lamps.values():
            p=group[0][0]
            ids=[v[-1] for v in group]
            a=math.radians(float(group[0][1].get("orientierung") or 0.))
            axis=np.array([math.cos(a),math.sin(a)])
            inset=self.quay.choose_light(p,a)
            if inset or len(seats.query(Point(p),predicate="intersects")):
                self.quay.inset(self,p,axis,ids)
                self.log[-1]["inference"]="shore pattern" if inset else "no space for independent upright"
                continue
            d,center,f,l=self.along(p)
            bridge=shapely.intersects_xy(self.bridge,*p)
            if bridge and 2881.<d<3007. and abs((p-center)@l)>13.:
                g=self.xyz(p)
                q=Frame(self.record("bridge mast",p,ids),g,vertical(f))
                inward=1 if (p-center)@l<0 else -1
                self.lamp_support(q,7.968,heavy=True)
                q.stroke("Metal",(0,0,7.876),(0,1.19*inward,8.084),.046,POLE)
                lamp(q.move(0,1.216*inward,0,90),8.034)
                q.rect("Metal",0,0,5.801,.234,.273,.253,POLE)
                continue
            if shapely.intersects_xy(self.keepout,*p):
                over.append((p,ids,f,l))
                continue
            if shapely.intersects_xy(self.shoreline,*p):
                if self.street.water.boundary.distance(Point(p))>14:
                    self.record("excluded",p,ids,"over open water or unsurveyed pier")
                    continue
                g=np.r_[p,self.street.height.sea+.52]
            else:
                g=self.xyz(p)
            if shapely.intersects_xy(self.shoreline,*p) and not any(
                node.distance(Point(p+self.origin))<.5 for node in self.site.layers("ext")[25]):
                self.record("excluded",p,ids,"outboard")
                continue
            dist=Point(p).distance(self.way)
            ornamental=(d>2090. and d<3750.) and (len(group)>1 or dist>5.4)
            h=(6.82 if len(group)>2 else 3.77) if ornamental else 6.934 if dist<3.6 else 4.451
            b=self.record("standard",p,ids,"height and orientation inferred")
            q=Frame(b,g-UP*.055,vertical(axis))
            self.lamp_support(q,h,heavy=h>6.1)
            if len(group)>1:
                for angle in np.linspace(0.,360.,len(group),endpoint=False):
                    branch=q.move(0,0,h-.572,float(angle))
                    branch.stroke("Metal",(0,0,0),(.729,0,.466),.035,POST,6)
                    branch.stroke("Metal",(.729,0,.466),(.81,0,.677),.032,POST,6)
                    lamp(branch.move(.81,0,0),.652,heritage=ornamental)
            else:
                if not ornamental:
                    q.stroke("Metal",(0,0,h-.2),(.71,0,h),.045,POLE,6,cap=True)
                    lamp(q.move(.708,0,0),h)
                else:
                    lamp(q,h,heritage=True)
        self.suspended(over)

    def suspended(self, lamps):
        if not lamps:
            return
        signals = np.array([entry[0]for entry in lamps])
        seen=set()
        for i,(xy,ids,f,l) in enumerate(lamps):
            if i in seen:
                continue
            delta=signals-xy
            matches=np.flatnonzero((abs(delta@f)<2.612)&(abs(delta@l)<13.6))
            inds=[i]+[j for j in matches if j not in seen and j!=i]
            seen.update(inds)
            pts=signals[inds]
            r=(pts-xy)@l
            a=self.anchor(pts[r.argmin()],l,-1.)
            c=self.anchor(pts[r.argmax()],l,1.)
            floor=self.xyz(xy)
            # Cross-spans are a plausible support for the lamp locations over
            # the street. They are explicitly kept apart from measured poles.
            b=self.record("pendant",xy,[sid for j in inds for sid in lamps[j][1]],
                          "inferred cross-span and supports")
            height=7.471
            top=[]
            for p in (a,c):
                if p is None:
                    continue
                h=np.clip(floor[2]+height+.46-self.xyz(p)[2],6.1,9.7)
                top.append((self.add_post(p,float(h),along=f),p))
            positions=pts[np.argsort(r)]
            previous=None
            if a is not None:
                previous=top[0][0]
            for v in positions:
                pin=np.r_[v,floor[2]+height]
                t=Frame(b,pin,vertical(f))
                lamp(t,-.328,over=True)
                if previous is not None:
                    suspension(b,previous,pin,.087)
                previous=pin
            if c is not None:
                suspension(b,previous,top[-1][0],.087)


    def signals(self):
        junctions=list(self.items("junction"))
        if not junctions:
            return
        centres=np.array([j[0]for j in junctions])
        posts=[]
        with (self.recipe/"stops.csv").open() as f:
            for row in csv.DictReader(f):
                d,lo,hi,sign=map(float,(row[key]for key in ("station_m","right_m","left_m","travel")))
                c=self.site.axis.at(d)-self.origin
                nearest=np.linalg.norm(centres-c,axis=1)
                if nearest.min()>39.:
                    continue
                j=int(nearest.argmin())
                left=self.site.axis.left(d)
                f=sign*left[::-1]*[1.,-1.]
                l=sign*left
                edge=c+left*(lo if sign>0 else hi)+f*1.27
                gap=np.arange(.295,5.,.151)[:,None]
                positions=edge-gap*l
                valid=shapely.intersects_xy(self.candidates,*positions.T) & ~shapely.intersects_xy(self.keepout,*positions.T)
                valid &= ~shapely.intersects_xy(self.shoreline,*positions.T)
                if not valid.any():
                    continue
                q=positions[np.flatnonzero(valid)[0]]
                if any(np.linalg.norm(q-a)<1.12 for a in posts):
                    continue
                posts.append(q)
                b=self.record("signal",q,[junctions[j][2]],"inferred at stop line; no active phase")
                t=Frame(b,self.xyz(q)-UP*.056,-vertical(l))
                signal_post(t,-min(5.076,(hi-lo)*.5+.6) if hi-lo>4.2 else 0.)
        for patch in parts(self.refuges):
            if patch.geom_type!="Polygon" or patch.area<1.7:
                continue
            p=patch.representative_point()
            st,c,f,l=self.along(np.asarray(p.coords[0]))
            dist=p.distance(self.spine)
            if dist>14 or abs(patch.area)>210:
                continue
            xy=np.array(patch.exterior.coords)
            u=(xy-c)@f
            if np.ptp(u)<1.7:
                continue
            zone=patch.buffer(-.255)
            if zone.is_empty:
                continue
            for sign in (-1,1):
                anchor=xy[(sign*u).argmax()]
                a=nearest_points(Point(anchor-f*sign*.647),zone)[1]
                point=np.array(a.coords[0])
                if (not self.allowed(point) or any(np.linalg.norm(point-v)<.954 for v in posts)
                    or Point(point).distance(self.way)>.99):
                    continue
                posts.append(point)
                b=self.record("refuge",point,None,"inferred from island footprint")
                t=Frame(b,self.xyz(point)-UP*.022,sign*vertical(l))
                bollard(t,sign=patch.area>5.8 and dist<8.)

    def rail_anchor(self,xy,l,track_z):
        """Choose an outside anchor or omit it at cuttings and tight joints."""
        offsets = np.array([3.37, 2.97, 3.76, 2.57, 4.31, 2.21, 5.02, 5.85, 6.68, 7.54])
        q = xy + np.column_stack([offsets, -offsets]).reshape(-1, 1) * l
        keep = (shapely.contains_xy(self.street.cover, *q.T)
                & ~shapely.intersects_xy(self.no_posts, *q.T)
                & ~shapely.intersects_xy(self.keepout, *q.T)
                & ~shapely.intersects_xy(self.shoreline, *q.T))
        if not keep.any():
            return None
        options = q[keep]
        floor = self.xyz(options)[:,2]
        # A bridge crossing can put the contact surface far below the
        # track. Never erect a short mast from the road underneath it.
        for pos,z in zip(options,floor):
            if abs(z-track_z) <= 0.75:
                return pos
        return None

    def tracks(self):
        for axis in self.street.alignments:
            if axis.hidden or (axis.tram and self.transit is not None):
                continue
            tram = axis.tram
            for g in self.street.track_grade.outside_tunnels(axis, self.street.cover):
                p=polyline(g.coords,3.65)
                if len(p)<2:
                    continue
                z=self.street.height.road(p) if tram else self.street.rail_height(p)
                if not np.isfinite(z).all():
                    continue
                line=coord(p,z+5.557 if tram else z+5.904)
                b=self.record("catenary" if tram else "railway wire",p[len(p)//2],[axis.key],
                              f"estimated above surveyed {axis.operator} axis")
                b.cable("Metal",line,.014,"3b3931",5)
                if not tram:
                    top=line+UP*.624
                    b.cable("Metal",top,.022,IRON,5)
                    b.rods("Iron",line[::2],top[::2],.009,IRON,sides=4,cap=False)
                count=max(1,round(g.length/(26. if tram else 42.)))
                if g.length<13.72:
                    continue
                for d in np.linspace(.49,g.length-.49,count+1):
                    q=shapely.line_interpolate_point(g,d)
                    xy=np.array(q.coords[0])
                    p2=np.array(shapely.line_interpolate_point(g,d+.46).coords[0])
                    v=unit(p2-xy)
                    if np.linalg.norm(v)<.9:
                        continue
                    l=v[::-1]*[-1,1]
                    st=self.spine.project(q)
                    if 2880<st<3008 and abs(q.distance(self.spine))<8.:
                        # The bridge cross-cables hang from the edge masts.
                        continue
                    if tram:
                        if any(np.linalg.norm(t-xy)<9. for t in self.crossings):
                            continue
                        left=self.anchor(xy,l,1.)
                        right=self.anchor(xy,l,-1.)
                        if left is not None and right is not None:
                            self.crossings.append(xy)
                            high=self.xyz(xy)+UP*5.856
                            for start in (left,right):
                                top=self.add_post(start,6.971,along=v)
                                suspension(b,top-UP*.487,high,.145)
                            b.rods("Iron",high,high-UP*.299,.022,IRON,sides=5,cap=False)
                    else:
                        rail_z=float(self.street.rail_height(xy[None])[0])
                        end=self.rail_anchor(xy,l,rail_z)
                        if end is not None:
                            foot=self.xyz(end)
                            top=self.add_post(end,rail_z+7.341-foot[2],along=v)
                            wire=np.r_[xy,rail_z+5.904]
                            arm=wire+UP*.625
                            b.rods("Metal",top-UP*.607,arm,.029,POLE,sides=6)
                            b.rods("Metal",top-UP*1.904,.79*arm+.21*(top-UP*.607),.029,POLE,sides=6)
                            b.rods("Iron",arm,wire,.012,IRON,sides=5,cap=False)

    def provide(self,progress=lambda s:None):
        for stage in (self.seats,self.lights,self.signals,self.tracks):
            stage()
            progress((stage.__name__,dict(self.counts)))
        return self
