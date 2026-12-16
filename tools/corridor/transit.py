"""Transit buildings in the lakefront corridor.

Footprints, ridge positions and station names come from separate surveys.
A stop reference point is not a pole location. The correspondence lower
down pairs specific measured roofs with a stop. Standard sections and the
Herter pavilion are architectural interpretations, not construction plans.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math

import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import Point
from shapely.ops import nearest_points

from .buildings import _rings
from .construction import UP, coord, unit, vertical
from .joinery import Frame, between, spread, v3


# Roof EGID -> official stop ID. Several islands share one stop record.
SHELTERS={
    302062463:"8591105",302062464:"8591105",302062668:"8591105",
    302031943:"8591317",302031944:"8591317",302066524:"8591352",
    302031904:"8591357",302031888:"8591378",
}
RAIL={302010824:"8503004",302046247:"8503009"}
BELLEVUE={2376968,302040350,302063027,302063028}
DARK="283f46"
BRIGHT="b7c6c8"
TRIM="d9e0dc"
POST="768588"
BLUE="144d9a"
PAPER="f4f4e9"
PEARL="e5dfcb"
TIMBER="ac8360"


def _stops(site):
    path=site.data/"stops-shore.geojson"
    raw=path.read_bytes()
    ref=json.loads((site.root/"sources"/"stops-shore.meta.json").read_bytes())
    if ref["sha256"]!=sha256(raw).hexdigest():
        raise ValueError("Changed public transport station layer")
    doc=json.loads(raw)
    if not doc["crs"]["properties"]["name"].endswith("2056"):
        raise ValueError("Unsupported transit CRS")
    points={}
    for r in doc["features"]:
        key=r["properties"]["nhstid"]
        if key in points or r["geometry"]["type"]!="Point":
            raise ValueError("Expected one point per stop")
        points[key]=r
    return points


def _platform(base,building,field,reference):
    poly=building.footprint.oriented_envelope
    vertices=shapely.get_coordinates(poly)[:4]
    v=np.roll(vertices,-1,axis=0)-vertices
    extent=np.linalg.norm(v,axis=1)
    w,d=extent.max(),extent.min()
    x,y=poly.centroid.coords[0]
    u=vertical(unit(v[extent.argmax()]))
    if reference is not None:
        near=nearest_points(Point(x,y),reference)[1]
        delta=np.array(near.coords[0])-[x,y]
        if delta@np.cross(UP,u)[:2]>0:
            u=-u
    ground=float(field.land([x,y]))+.115
    return Frame(base,[x,y,ground],u),w,d


def seat(t,length,*,back=True,double=False):
    """Slatted hardwood seat and underframe, or a double-sided island bench."""
    loc=spread(-length/2+.119,length/2-.119,1.684)
    for side in (-.142,.142):
        t.rect("Metal",0,side,.384,length-.094,.059,.072,DARK)
        t.rect("Iron",loc,side,.143,.053,.052,.491,POST)
        t.rect("Metal",loc,side,.018,.133,.134,.028,"606764")
    for i in range(-2,3):
        t.rect("Timber",0,.083*i,.449,length,.075,.058,TIMBER)
    if back:
        for j in range(4):
            t.rect("Timber",0,.185+.014*j,.634+j*.079,length,.041,.072,TIMBER)
        t.stroke("Metal",(loc,.144,.387),(loc,.285,.92),.023,POST,7)
    for x in loc[::2]:
        for sign in ((1.,-1.)if double else (1.,)):
            t.curve("Bright",[(x,.11*sign,.432),(x,.11*sign,.644),(x,-.144*sign,.644),
                              (x,-.177*sign,.614),(x,-.177*sign,.447)],.018,BRIGHT)


def timetable(t,x,y,z,width=.82):
    # Print blocks depict diagrams only. Do not fabricate departure times.
    t.rect("Metal",x,y,z,width,.073,1.197,DARK)
    t.rect("Trim",x,y-.047,z,width-.048,.023,1.15,PAPER)
    t.rect("Trim",x,y-.065,z+.487,width-.049,.012,.121,BLUE)
    t.rect("Trim",x,y-.064,z-.087,.012,.009,.882,"9fa7ac")
    rows=np.arange(13)
    for dx in (-.226,.226):
        w=width*(.198+.121*np.cos(.73*rows+dx))
        t.rect("Letter",x+dx*width-.141*width+w*.5,y-.069,z+.304-.055*rows,w,.008,.016,"66727a")
    for i,c in enumerate(("e1b534","3c829d","c3473b","43805f")):
        t.rect("Letter",x+width*(i-1.5)*.211,y-.065,z-.476,width*.175,.013,.029,c)


def stop_board(t,name,length,h=.18):
    w=min(length,max(1.92,len(name)*h*.818+.34))
    t.rect("Metal",0,0,0,w+.043,.138,h+.197,BLUE)
    for side in (0,180):
        f=t.move(0,0,0,side)
        f.rect("Trim",0,-.078,0,w,.027,h+.119,PAPER)
        f.letters(name,0,-.099,-.008,min(h,(w-.14)/len(name)/.81),tracking=.803,color="163459",weight=.064)


def hall(t,w,d,z,name):
    """Shelter sections with an open track side and a curved folded roof."""
    span=.5*w
    edge=.5*d
    back=edge-.268
    count=max(3,round((w-.61)/1.436))
    centres=np.linspace(-span+.328,span-.328,count+1)
    for i in range(count):
        a,b=centres[i:i+2]
        t.panel("Glazing",(a,back,.201),(b,back,.201),(b,back,z-.05),(a,back,z-.05))
        t.rect("Trim",(a+b)*.5,back-.011,1.051,b-a-.034,.021,.021,"d8e4df")
        t.rect("Trim",(a+b)*.5,back+.013,1.051,b-a-.034,.018,.021,"d8e4df")
    for h in (.191,.98,z-.21):
        t.rect("Metal",0,back,h,2*centres[-1],.082,.05,POST)
    t.rect("Metal",centres,back,(z-.15)*.5,.066,.086,z+.157,POST)
    t.rect("Iron",centres,back,.104,.107,.12,.218,DARK)
    t.rect("Metal",centres,0,z-.151,.078,d-.103,.114,POST)
    for sign in (-1,1):
        r=t.move(sign*centres[-1],0,0,90)
        front=max(-edge+.49,-.687)
        r.panel("Glazing",(front,0,.16),(back,0,.16),(back,0,z-.07),(front,0,z-.07))
        r.rect("Metal",front,0,(z-.14)*.5,.069,.063,z+.189,POST)
        for h in (.166,1.05,z-.207):
            r.rect("Metal",(back+front)*.5,0,h,back-front,.087,.048,POST)
    # Bent sheet, seamed cap and gutters. Keep the envelope height.
    y=np.linspace(-edge,edge,12)
    crown=z+.052+.149*(1.-(y/edge)**2)
    t.b.strip("Metal",np.stack([t.at(k*span,y,crown)for k in (-1,1)],axis=1),"9cb7b9")
    t.b.strip("Trim",np.stack([t.at(k*span,y,crown-.114)for k in (-1,1)],axis=1),"cad8d7")
    for x in spread(-span,span,1.48):
        t.curve("Metal",v3(x,y,crown+.011),.018,TRIM)
    for x in (-span,span):
        t.b.strip("Iron",np.stack([t.at(x,y,crown+h)for h in (0,-.128)],axis=1),POST)
    for side in (-1,1):
        t.rect("Metal",0,side*edge,z-.029,w+.046,.089,.183,POST)
        t.rect("Trim",0,side*(edge+.036),z+.043,w+.048,.052,.039,BRIGHT)
        t.stroke("Metal",(side*(span-.39),back-.087,-.11),(side*(span-.39),back-.087,z),.041,POST)
    t.rect("Lamp",0,-.049,z-.211,w-.489,.109,.05,"f1ebce")
    seat(t.move(-.28,back-.448,0),max(1.79,w-3.89))
    timetable(t,centres[-1]-.732,back-.086,1.379,.85)
    if w>9.:timetable(t,centres[0]+.714,back-.086,1.379,.883)
    t.rect("Iron",0,-edge+.109,z-.249,w*.48,.071,.594,DARK)
    stop_board(t.move(0,-edge+.027,z-.224),name,w-.93,.19)
    # Compact ticket point inside the verified plan extent.
    k=t.move(-span+.823,back-.271,0)
    k.rect("Metal",0,0,.891,.703,.37,1.926,"40596d")
    k.rect("Trim",0,-.192,1.24,.659,.049,1.045,"729ba6")
    k.rect("Glass",-.049,-.22,1.337,.439,.038,.369,"203641")
    k.rect("Letter",-.04,-.241,1.362,.327,.012,.052,"b0c3c8")
    k.rect("Iron",0,-.227,.915,.283,.027,.104,"162b36")
    k.rect("Trim",.198,-.234,1.074,.078,.041,.088,"e8c956")
    k.rect("Letter",0,-.234,1.685,.558,.023,.058,PAPER)


def _panel_skin(b,base,cap="dad6c6",soffit="f1eee3"):
    for rings,material,tint in ((b.roofs,"Trim",cap),(b.bottom,"Trim",soffit),(b.walls,"Metal",TRIM)):
        for p in rings:
            result=_rings(p)
            if result:
                base.triangles(material,result[-1],tint)


def _clock(t):
    # A static architectural clock. The simulation clock is separate.
    a=np.linspace(0.,2*math.pi,49)
    x,z=np.cos(a),np.sin(a)
    t.curve("Iron",v3(.51*x,0,.51*z),.042,DARK)
    i=np.arange(48)
    rim=t.at(.507*x,0,.507*z)
    centre=np.tile(t.o,(48,1))
    t.b.triangles("Trim",np.stack([centre,rim[i],rim[i+1]],axis=1),PAPER)
    t.curve("Metal",v3(.465*x,-.017,.465*z),.008,"708080")
    for k in range(12):
        x0,z0=x[k*4],z[k*4]
        t.stroke("Iron",(.383*x0,-.032,.383*z0),(.473*x0,-.032,.473*z0),.011,DARK,5)
    t.stroke("Metal",(-.021,-.041,-.019),(.326,-.041,.261),.016,DARK,7)
    t.stroke("Metal",(.013,-.042,-.041),(-.19,-.042,.17),.025,DARK,7)
    t.stroke("Metal",(0,-.061,0),(0,-.061,-.381),.007,"c43f2c",5)


def _ceramic(t,h,rx=.332):
    t.turning("Stone",0,0,0,[(-.149,rx+.069),(.105,rx+.069),(.189,rx),(h-.283,rx),(h-.093,rx+.08),
                              (h+.099,rx+.348)],"b4afa0",32)
    count=round(rx*2*math.pi/.089)
    a=np.arange(count)*2*math.pi/count
    half=math.pi/count-.009
    for i in range(5):
        lo=.205+i*(h-.506)/5
        hi=lo+(h-.506)/5-.021
        def at(theta,z):
            return (rx+.012)*np.cos(theta),(rx+.012)*np.sin(theta),z
        t.panel("Tile",at(a-half,lo),at(a+half,lo),at(a+half,hi),at(a-half,hi),PEARL)
    t.turning("Metal",0,0,h-.166,[(0,rx+.036),(.03,rx+.041),(.044,rx+.037)],"8c8f83",24)


def _disc_light(t):
    t.turning("Metal",0,0,0,[(-.134,.161),(.116,.151),(.178,.091),(2.343,.078),
                             (2.398,.154),(2.449,.482),(2.50,.579)],"879088",20)
    t.turning("Lamp",0,0,2.494,[(0,.575),(.013,.61),(.06,.613),(.08,.049)],"fff3d6",24)


def _rondell(t,field,b):
    """Rounded triangular roof, three surveyed caps and the central lantern."""
    _panel_skin(b,t.b,"c0bdad")
    for i,r in enumerate(b.roofs):
        p=r[0][:-1]
        if len(p)<3:
            continue
        if i%2==0:
            length=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)
            j=np.argmax(length)
            t.b.rods("Metal",p[j]+UP*.012,p[(j+1)%len(p)]+UP*.012,.014,"dbd9cc",sides=5,cap=False)
    # Top-down municipal photo mesh. Positions follow the caps, not the
    # centroids of the irregular triangulation patches.
    for x,y in [(61.4,833.28),(76.97,852.17),(86.35,829.02)]:
        z=float(field.land([x,y]))+.091
        post=Frame.bearing(t.b,[x,y,z],.0)
        _ceramic(post,12.76-z,.417)
        post.turning("Metal",0,0,13.013-z,[(0,1.38),(.065,1.358),(.107,.37)],"9b9889",28)
        for theta in range(0,360,120):
            foot=post.move(0,0,13.134-z,theta)
            foot.turning("Metal",.62,0,0,[(0,.157),(.121,.153),(.193,.11),(.22,.003)],POST,10)
    ring=Frame.bearing(t.b,[75.19,838.02,8.695],0.)
    # Three benches under the overhang. Individual frame pieces and
    # circular light fixtures are inferred and intentionally not surveyed.
    for angle in (-102,18,138):
        face=ring.move(0.,0.,0.,angle)
        seat(face.move(0.,-8.689,.0),4.465)
        for side in (-1,1):
            _disc_light(face.move(side*2.984,-9.224,.0))
            face.rect("Iron",side*2.893,-7.961,.782,.054,.054,1.64,POST)
            face.rect("Metal",side*2.893,-7.961,.032,.17,.17,.083,POST)
            timetable(face,side*2.893,-8.015,1.287,.741)
        stop_board(face.move(.0,-7.343,3.36),"Bellevue",3.274,.224)
    for r,h in [(7.08,4.418),(7.14,3.99)]:
        ring.turning("Trim",0,0,h,[(-.056,r),(.057,r)],"e6e4db",88)


def _pavilion(t):
    levels=4.499
    t.turning("Wall",0,0,0,[(-.21,7.032),(.16,7.043),(.9,7.035),(levels,7.038)],"e0d8c3",84)
    t.turning("Tile",0,0,0,[(.049,7.125),(.241,7.128),(.29,7.112)],"554f46",86)
    t.turning("Metal",0,0,0,[(3.472,7.154),(3.515,7.247),(3.67,7.245),(3.703,7.165)],"878778",96)
    t.turning("Trim",0,0,0,[(3.7,7.108),(3.81,7.175),(4.41,7.122),(4.495,7.156),
                             (4.515,3.64),(4.768,3.49)],"c7c4b4",96)
    # Silver standing seams on the curved glass skylight.
    t.turning("Glass",0,0,0,[(4.721,3.5),(5.087,3.082),(5.543,2.072),(5.886,.76),(5.946,.12)],"76959e",36)
    for k in range(32):
        r=t.move(0,0,0,11.25*k)
        r.curve("Bright",[(0,3.55,4.736),(0,3.119,5.109),(0,2.105,5.57),(0,.76,5.906),(0,.04,5.964)],.031,TRIM,6)
        if k%2==0:
            r.stroke("Metal",(0,3.58,4.64),(0,7.092,4.516),.014,POST,5)
    t.turning("Metal",0,0,5.928,[(0,.262),(.051,.19),(.077,.01)],"8b968c",20)
    for i in range(30):
        frame=t.move(0,0,0,i*12+3)
        # Faceted storefront, alternating service openings, doors, tilework.
        width=1.474
        base=-7.032
        if i%10 in (0,1):
            frame.rect("Glass",0,base,1.699,width,.117,3.18,"233e42")
            frame.rect("Metal",0,base-.101,.21,width,.096,.18,"79765e")
            frame.rect("Bright",.51,base-.144,1.247,.033,.064,.572,"ddc9a0")
        elif i%10 in (7,8):
            frame.rect("Tile",0,base,1.751,width,.163,3.407,PEARL)
            frame.rect("Iron",np.linspace(-.67,.67,14),base-.085,1.8,.005,.009,3.266,"bcb39e")
            if i%10==7:
                _clock(frame.move(0,base-.156,2.42))
        else:
            frame.bay(0,base,2.068,width,2.507,mullions=0,bar=.061,glass="304b50",
                      trim="898a7e",rail=.759,sill=False)
            frame.rect("Tile",0,base-.055,.553,width,.112,.609,"c9bc9f")
            frame.rect("Bright",0,base-.159,.962,width,.341,.044,BRIGHT)
        frame.rect("Metal",width/2,base-.067,1.807,.059,.151,3.291,"9ba79f")
        frame.rect("Lamp",0,base-.072,3.403,width-.029,.113,.084,"ede3c9")
        frame.rect("Trim",0,base-.131,3.301,width,.116,.105,"8f8073")


def _service_building(t):
    # The service building has semicircular ends and glazed ceramic spandrels.
    for sign in (-1.,1.):
        side=t.move(0.,0.,0.,90.-90.*sign)
        side.rect("Wall",0,-3.71,1.542,15.8,.157,3.419,PEARL)
        x=between(np.linspace(-7.88,7.88,13))
        side.rect("Tile",x,-3.798,.534,1.298,.067,.896,"d8d0bb")
        side.bay(x,-3.847,1.962,1.264,1.886,bar=.06,glass=DARK,trim=POST,mullions=0,sill=True)
        side.rect("Tile",0,-3.841,.178,15.77,.088,.266,"59554d")
        side.rect("Bright",0,-3.96,1.026,15.88,.326,.054,"978b79")
        for k in range(12):
            face=side.move(7.91,0,0,(k+.5)*15)
            face.rect("Wall",0,-3.658,1.491,.981,.212,3.33,PEARL)
            if k in (4,5):
                face.bay(0,-3.74,1.447,.979,2.786,mullions=0,trim=POST,glass="344950")
            else:
                face.bay(0,-3.78,1.962,.975,1.882,mullions=0,trim=POST,glass=DARK)
                face.rect("Tile",0,-3.741,.622,.982,.13,.86,PEARL)
            face.rect("Tile",0,-3.757,.193,.993,.103,.259,"837e70")
        side.turning("Trim",7.92,0,3.176,[(-.153,3.777),(.21,3.84),(.294,.009)],"c1bead",40)
        side.rect("Trim",0,0,3.313,15.86,7.533,.173,TRIM)
        if sign==1:
            stop_board(side.move(0,-4.,2.675),"Bellevue",4.476,.226)
            side.rect("Trim",0,0,3.764,14.331,3.122,.872,"a0a6a2")
            side.rect("Metal",np.linspace(-7.,7.,14),0,4.214,.037,3.265,.054,BRIGHT)


def _satellite(t,w,d,h):
    # Cantilevered waiting roofs on the two outer platforms. Keep the
    # asymmetric perimeter from the roof model, including its rounded ends.
    length=w*.67
    sx=np.linspace(-length*.5,length*.5,max(3,round(length/6.)))
    for x in sx:
        _ceramic(t.move(x,0.,0),h,.18)
    t.rect("Trim",0,0,h-.042,w*.811,.322,.251,"cdc8b7")
    for sign in (-1,1):
        t.rect("Lamp",0,sign*.17,h-.128,w*.744,.081,.043,"e6e3ce")
    for a,b in zip(sx,sx[1:]):
        seat(t.move((a+b)*.5,0.,0.),min(4.15,b-a-1.361),back=False,double=True)
    timetable(t,sx[0],-.256,1.479)
    stop_board(t.move(sx[-1],-.261,2.258),"Bellevue",2.553)


def station(t,width,depth,under,name):
    """Measured station roof with inferred steel arcade, lights and sign."""
    x=spread(-width*.437,width*.437,8.391)
    posts=under-.337
    for y in (-.46,.46):
        t.rect("Metal",x,y,posts*.5,.121,.124,posts+.182,"81908e")
        t.rect("Stone",x,y,.157,.291,.27,.591,"a39c8e")
        t.rect("Metal",x,0,posts+.151,.143,depth*.874,.25,"939795")
        t.stroke("Iron",(x,y,posts-.77),(x,y*5.615,under-.117),.049,POST,6)
    for y in (-depth*.332,depth*.332):
        t.rect("Iron",0,y,under-.238,width*.946,.055,.083,"68695a")
        t.rect("Lamp",between(x),y,under-.291,.43*width/len(x),.139,.056,"f4ebcd")
    for k in range(1,len(x)-1,2):
        stop_board(t.move(x[k],0.,2.596),name,4.58,.197)
        seat(t.move(x[k]+2.942,0.,0.),3.81,double=True,back=False)


class Transit:
    def __init__(self,site,origin,terrain):
        self.stops=_stops(site)
        self.origin=origin
        self.grade=terrain
        self.tracks=translate(site.land("line",32),-origin[0],-origin[1])
        self.road=translate(site.carriageway,-origin[0],-origin[1])

    def draw(self,b,base,proof):
        if b.category!="EO13" and b.egid not in (2376968,302040350):
            return False
        if b.egid in BELLEVUE:
            stop="8576193"
        else:
            stop=SHELTERS.get(b.egid) or RAIL.get(b.egid)
        if stop is None:
            return False
        record=self.stops[stop]
        name=record["properties"]["chstname"].replace("Zürich, ","")
        point=np.array(record["geometry"]["coordinates"][:2])-self.origin[:2]
        centre=np.array(b.footprint.centroid.coords[0])
        distance=float(np.linalg.norm(point-centre))
        if distance>65.:
            raise ValueError("Public stop no longer close to the assigned roof")
        proof["transit"]=dict(stop_id=stop,name=name,distance_m=round(distance,2),
                              shape="survey envelope, architectural details inferred")
        if b.egid==2376968:
            t=Frame.bearing(base,[75.19,838.02,8.695],0.)
            if b.category=="EO13":
                _rondell(t,self.grade,b)
            else:
                _pavilion(t)
        elif b.egid==302040350:
            if b.category=="EO13":
                _panel_skin(b,base)
            else:
                _service_building(Frame.bearing(base,[76.10,807.51,8.651],167.08))
        else:
            tracks=stop=="8591105" or b.egid in RAIL
            front=self.tracks if tracks else self.road
            t,w,d=_platform(base,b,self.grade,front)
            top=float(max(r[0][:,2].max()for r in b.roofs))-t.o[2]
            under=float(min(r[0][:,2].min()for r in b.bottom))-t.o[2]
            if b.egid in SHELTERS:
                hall(t,w,d,top-.197,name)
            else:
                _panel_skin(b,base)
                if b.egid in RAIL:
                    station(t,w,d,under,name)
                else:
                    _satellite(t,w,d,under)
        return True
