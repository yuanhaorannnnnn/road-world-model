"""Utoquai municipal baths. Measured five wings, two pools and entrance hall.

Shell reference: city building EGID 302010403 and the adjacent EO25 decks.
Terraces, stairs and paint are interpreted using the city orthomesh, sport
department site plan and public exterior views. No interiors are asserted.
The local datum (407 m LN02) is measured independently of the water plane.
"""
from __future__ import annotations

from math import pi
import numpy as np
from shapely.geometry import Polygon

from .construction import colour
from .joinery import Frame, between, spread, v3


CHALK="e2e3dd"
WHITE="f2f2e9"
GREY="869597"
RAIL="92a2a1"
DEEP="375252"
DARK="162a2e"
SHEET="9eaca9"
AMBER="a78569"
STAINLESS="c0cacc"
SHADOW="78827f"
DECK=-.785
SEA=-1.26


def _location(base=None):
    return Frame.bearing(base,[231.50,248.70,7.],102.7)


def site_boundary():
    # Each pool is open to the lake. A footprint-only cut would leave the
    # photographed handrails and umbrellas floating between the new wings.
    return Polygon(_location().at([-38.,38.,38.,-38.],[-15.,-15.,23.,23.],0.)[:,:2])


def access():
    # Keep the gangway from the promenade clear through the inferred guard.
    return Polygon(_location().at([-4.26,4.26,4.26,-4.26],[-19.,-19.,-9.,-9.],0.)[:,:2])


def _boarding(t,x,y,z,w,h,*,spacing=.144,tone=CHALK,horizontal=False):
    """Chamfer-shadow lines and painted timber boarding."""
    if horizontal:
        t.rect("Trim",x,y,z,w,.11,h,tone)
        u=between(spread(z-.5*h,z+.5*h,spacing))
        t.rect("Trim",x,y-.058,u,w,.014,.011,SHADOW)
        t.rect("Trim",x,y-.061,u+.013,w,.022,.012,WHITE)
    else:
        u=between(spread(x-.5*w,x+.5*w,spacing))
        t.rect("Trim",x,y,z,w,.122,h,tone)
        t.rect("Trim",u,y-.062,z,.012,.014,h,"a6aaa3")


def _trim(t,width,z0,z1,spacing=1.72):
    x=spread(-width/2+.053,width/2-.053,spacing)
    t.rect("Trim",x,-.086,(z1+z0)/2,.082,.122,z1-z0,WHITE)
    for z,w,h,tone in [(z0+.085,.217,.156,GREY),(z1-.189,.19,.093,WHITE),
                       (z1-.103,.227,.06,SHADOW),(z1-.056,.266,.086,CHALK)]:
        t.rect("Trim",0,-.052,z,width+.095,w,h,tone)


def _hip(t,x,y,w,d,z,rise):
    """Four-way folded sheet roof with raised seams and a rolled edge."""
    t.rect("Trim",x,y,z-.073,w,d,.136,WHITE)
    t.rect("Metal",x,y,z-.012,w+.072,d+.072,.055,SHEET)
    for i in range(4):
        side=t.move(x,y,z,i*90)
        a,b=(w*.5,d*.5) if i%2==0 else (d*.5,w*.5)
        cap=min(a*.25,.265)
        side.panel("Metal",(-a,-b,0),(a,-b,0),(cap,-cap,rise),(-cap,-cap,rise),SHEET)
        side.stroke("Bright",(-a,-b,0),(-cap,-cap,rise),.037,STAINLESS,7)
        xs=between(spread(-a,a,.458))
        side.stroke("Metal",(xs,-b,.025),(xs*cap/a,-cap,rise+.019),.014,RAIL,5)
    t.rect("Metal",x,y,z+rise,.55,.55,.04,GREY)
    t.turning("Bright",x,y,z+rise,[(0,.16),(.11,.06),(.16,.081),(.193,.064),(.352,.015)],GREY)


def _sheet(t,a,b,front,back,z,rise):
    mid=(front+back)*.5
    xs=spread(a,b,.51)
    for edge in (front,back):
        t.panel("Metal",(a,edge,z),(b,edge,z),(b,mid,z+rise),(a,mid,z+rise),SHEET)
        t.stroke("Metal",(xs,edge,z+.024),(xs,mid,z+rise+.024),.013,STAINLESS,6)
        t.stroke("Metal",(a,edge,z),(b,edge,z),.078,"718380",8)
        t.rect("Trim",(a+b)/2,edge,z-.168,b-a,.163,.223,WHITE)
    t.stroke("Metal",(a,mid,z+rise),(b,mid,z+rise),.052,RAIL,9)


def _plank(t,x,y,z,w,d):
    # Deliberately offset the board edges above the surveyed timber plate.
    t.rect("Timber",x,y,z-.061,w,d,.115,"877462")
    ys=between(spread(y-d*.5,y+d*.5,.197))
    tint=(.91+.06*np.cos(ys*17.13)+.055*np.sin(ys*4.4))[:,None]*colour("c3a88c")
    t.rect("Trim",x,ys,z-.013,w,float(ys[1]-ys[0])-.008,.032,tint)


def _parasol(t,x,y,z,r,tone):
    k=12
    top=z+1.91+.28*r
    t.rect("Stone",x,y,z+.044,.55,.55,.083,"b7b6a8")
    t.stroke("Metal",(x,y,z+.07),(x,y,top+.092),.031,STAINLESS,8)
    a=np.linspace(0,pi*2,k+1)
    def ring(theta,q,drop):
        return (x+np.cos(theta)*r*q,y+np.sin(theta)*r*q,top-drop*r)
    for s,e,u,v in [(.012,.46,0.,.09),(.46,.99,.09,.296),(.99,1.,.296,.36)]:
        color=np.where(np.arange(k)[:,None]%2,colour(tone),colour(tone)*.82+colour("f8f2e1")*.18)
        t.panel("Shade",ring(a[:-1],s,u),ring(a[:-1],e,v),ring(a[1:],e,v),ring(a[1:],s,u),color)
    t.stroke("Trim",(x,y,top-.42),ring(a[:-1],.97,.314),.012,"d1cbb7",4)


def _cabin_row(t,length,deck,top,count):
    """Facing outward. Clerestories, planked doors, louvres, iron pulls."""
    centre=(top+deck)*.5
    t.rect("Wall",0,.068,centre,length,.162,top-deck,CHALK)
    spacing=length/count
    x=between(np.linspace(-length*.5,length*.5,count+1))
    h=top-deck
    t.rect("Iron",x,-.024,deck+.42*h,spacing-.132,.042,h*.754,SHADOW)
    t.rect("Trim",x,-.046,deck+.42*h,spacing-.173,.029,h*.738,"d7dedb")
    for dx in (-.25,.0,.25):
        t.rect("Trim",x+dx*spacing,-.064,deck+.42*h,.009,.016,h*.728,"a6b1ab")
    t.rect("Metal",x+spacing*.308,-.091,deck+.98,.108,.051,.042,DEEP)
    t.rect("Glass",x,-.043,top-.361,spacing-.132,.036,.43,DEEP)
    for offset in (0,.116,.232,.348):
        t.rect("Trim",x,-.064,top-.531+offset,spacing-.129,.078,.038,CHALK)
    _trim(t,length,deck,top,spacing)


def _ladder(t,x,y,z):
    for side in (-1,1):
        a=np.linspace(0,pi,13)
        u=x+.311*side
        points=np.vstack([v3(u,y+.17,SEA-.62),v3(u,y-.06+.23*np.cos(a),z+.63+.23*np.sin(a)),
                          v3(u,y-.29,z)])
        t.curve("Bright",points,.026,STAINLESS,7)
    t.rect("Metal",x,y+.17,np.array([-.903,-1.163,-1.425,-1.681]),.649,.147,.057,GREY)


def _life_ring(t,x,y,z,r=.289):
    a=np.linspace(0,pi*2,29)
    tone=np.where((np.arange(len(a)-1)[:,None]//3)%2,colour("fcf4d2"),colour("db4f30"))
    t.stroke("Shade",(x+r*np.sin(a[:-1]),y,z+r*np.cos(a[:-1])),
             (x+r*np.sin(a[1:]),y,z+r*np.cos(a[1:])),.061,tone,sides=7)


def _terrace(t,x,y,z,w,d,rise):
    _plank(t,x,y,z,w,d)
    for side in (-1,1):
        t.rect("Trim",x,y+side*(d*.5-.038),z-.102,w+.095,.148,.239,WHITE)
        t.rect("Trim",x+side*(w*.5-.038),y,z-.102,.148,d,.239,CHALK)
        t.rect("Trim",x,y+side*(d*.5-.056),z+.152,w,.083,.295,CHALK)
        t.rect("Trim",x+side*(w*.5-.056),y,z+.152,.083,d,.295,CHALK)
        t.rail(x,y+side*(d*.5-.052),z+.2,w,h=rise,color=RAIL,gap=.149)
        t.move(x+side*(w*.5-.052),y,z+.2,90).rail(0,0,0,d,h=rise,color=RAIL,gap=.149)


def _wing(t,a,b,y0,y1,z,*,outer=False,centre=False):
    x=(a+b)/2
    y=.5*(y0+y1)
    d=y1-y0
    w=b-a
    cabin=w-(2.02 if outer else 3.24)
    t.rect("Iron",x,y,DECK+.018,cabin+.27,d,.181,DEEP)
    t.rect("Timber",x,y,DECK+.16,cabin,d,.114,AMBER)
    for c in (-1,1):
        posts=spread(y0+.23,y1-.23,2.11)
        t.stroke("Bark",(x+c*(cabin-.23)/2,posts,SEA-1.16),
                  (x+c*(cabin-.23)/2,posts,DECK+.26),.114,"615344",8)
        side=t.move(x+c*cabin/2,y,0,c*90)
        _cabin_row(side,d,DECK+.21,z-.156,int(round(d/1.254)))
        if not outer:
            side.rect("Timber",spread(-d*.5,d*.5,3.46),-.89,(DECK+z)/2,.106,.113,z-DECK-.113,CHALK)
        side.rect("Trim",0,-.09,z-.245,d,.28,.19,SHADOW)
    front=t.move(x,y1,0,180)
    _boarding(front,0,0,(DECK+z)*.5,cabin,z-DECK-.138)
    cols=np.linspace(-cabin*.34,cabin*.34,4 if centre else 3)
    front.bay(cols,-.052,z-1.55,cabin*.206,1.385,mullions=1,trim=WHITE,glass=DEEP,sill=True)
    _trim(front,cabin,DECK,z-.11,cabin*.51)
    front.letters("UTOQUAI" if centre else " ",0,-.158,z-.392,.282,color=DEEP,weight=.061)
    # Deck supports below an open, overhanging upper terrace.
    ys=spread(y0+.16,y1-.166,2.166)
    t.rect("Trim",x,ys,z-.156,w,.113,.158,WHITE)
    _terrace(t,x,y,z,w,d,.73)
    for side in (-1,1):
        t.rect("Trim",x+side*w*.46,y,z-.224,.109,d,.163,WHITE)
    if not centre:
        end=t.move(x,y1+.01,0,180)
        _life_ring(end,0,-.163,DECK+.613)
    if outer:
        _parasol(t,x,y+np.sign(x)*6.15,z,1.72,"e5dcc6")
    elif not centre:
        _parasol(t,x-.5,y+.43,z,1.86,"e4dfcf")
        if x>0:
            _parasol(t,x-.4,y-7.48,z,1.79,"d3cabe")


def _board(t,x,y,z,slope,tone):
    a=np.linspace(0,pi*2,31)
    u=np.cos(a)*.346*(1.-.087*np.sin(a))
    v=1.62+np.sin(a)*1.584
    strip=np.stack([np.column_stack([u+slope*v,v*0-.066,v]),
                    np.column_stack([u+slope*v,v*0+.066,v])],axis=1)
    b=t.move(x,y,z)
    b.b.strip("Shade",b.o+strip@b.axes,tone)
    for side in (-1,1):
        front=b.o+strip[:,int(side>0),:]@b.axes
        middle=b.at(1.6*slope,.066*side,1.6)
        b.b.triangles("Shade",np.stack([np.tile(middle,(len(a)-1,1)),front[:-1],front[1:]],axis=1).reshape(-1,3),tone)
    b.stroke("Trim",(slope*.163,-.07,.163),(slope*3.,-.07,3.),.013,WHITE,4)


def bicycle(t,x,y,z,theta,color):
    u=t.move(x,y,z,theta)
    for wheel in (-.56,.56):
        angles=np.linspace(0.,2*pi,31)
        for radius,bar,shade,slot in ((.334,.024,"292b2b","Rubber"),(.303,.009,"adadad","Bright")):
            u.curve(slot,v3(wheel+radius*np.cos(angles),0,.35+radius*np.sin(angles)),bar,shade,6)
        v=np.arange(14)*pi/7
        u.stroke("Bright",(wheel,0,.35),(wheel+.299*np.cos(v),0,.35+.299*np.sin(v)),.003,"c7c8c6",3)
        u.stroke("Metal",(wheel,-.048,.35),(wheel,.048,.35),.033,"646966",6)
    for a,b in [((-.56,.35),(-.247,.805)),((-.56,.35),(-.115,.338)),
                ((-.115,.338),(.329,.722)),((-.247,.805),(.337,.782)),
                ((-.115,.338),(-.29,.961)),((.565,.35),(.283,.972))]:
        u.stroke("Iron",(a[0],0,a[1]),(b[0],0,b[1]),.022,color,6)
    u.rect("Rubber",-.309,0,.966,.244,.177,.043,"242729")
    u.stroke("Bright",(.289,-.287,.963),(.289,.287,.963),.015,STAINLESS,6)
    for s in (-1,1):
        u.rect("Rubber",.287,.216*s,.962,.038,.117,.041,"292b29")
        u.rect("Iron",-.104,.13*s,.342+s*.14,.104,.112,.033,"2f3434")
    u.curve("Iron",[(0.,-.1,.335),(-.137,-.211,.0)],.009,"656567",5)

def _gate(t):
    # Surveyed central hip steps up from a 9.4 m eave to a lantern roof.
    t.rect("Trim",0,-9.93,3.913,8.827,6.39,.536,CHALK)
    t.rect("Iron",0,-9.93,4.163,9.08,6.955,.081,SHADOW)
    for i in range(4):
        r=t.move(0,-9.93,0,i*90)
        a,b=4.64,2.39
        r.panel("Metal",(-a,-a,4.27),(a,-a,4.27),(b,-b,5.0),(-b,-b,5.0),SHEET)
        u=between(spread(-a,a,.421))
        r.stroke("Metal",(u,-a,4.283),(u*b/a,-b,5.01),.018,"aabbba",6)
        r.stroke("Metal",(-a,-a,4.275),(-b,-b,5.016),.026,RAIL,8)
        r.rect("Trim",0,-2.29,5.165,4.69,.148,.32,CHALK)
        r.rect("Iron",np.linspace(-1.96,1.96,12),-2.391,5.161,.244,.068,.144,GREY)
        r.rect("Trim",0,-4.581,4.209,9.288,.165,.167,WHITE)
    _hip(t,0,-9.93,4.734,4.677,5.327,.414)
    y=-12.839
    _plank(t,0,-12.2,.279,9.334,5.796)
    _plank(t,0,-15.647,.301,8.61,1.19)
    t.rect("Iron",0,-16.201,.3,8.62,.128,.027,"5b645f")
    t.rect("Bright",np.linspace(-4.04,4.04,39),-16.2,.315,.023,.023,.008,STAINLESS)
    t.rect("Trim",0,y,3.492,9.067,.391,1.064,CHALK)
    t.rect("Trim",0,y-.19,3.95,9.183,.143,.134,WHITE)
    t.rect("Iron",0,y-.18,3.02,9.096,.146,.078,"6a817e")
    t.rect("Trim",0,y-.22,3.151,9.116,.126,.149,WHITE)
    t.letters("BAD UTOQUAI",0,y-.239,3.556,.444,color="294b51",weight=.061)
    # Open passage and a ticket counter. Keep daylight visible between
    # the piers instead of closing the passage with a black backing plane.
    t.rect("Timber",0,-7.81,.185,6.82,8.82,.121,AMBER)
    t.rect("Trim",0,-8.37,3.48,7.68,7.13,.274,"d6d3c6")
    # The counter opens to a gap between the wings. Furnish only the
    # public approach, leaving interior circulation unspecified.
    for side in (-1,1):
        t.rect("Trim",side*1.31,-7.92,3.32,.28,6.69,.19,WHITE)
        t.rect("Lamp",side*1.31,-7.92,3.206,.159,5.94,.094,"f6e8ce")
        t.rect("Shade",side*1.864,-9.816,1.96,.752,.074,1.985,"487273")
        t.rect("Trim",side*1.864,-9.867,2.217,.553,.057,.832,"e4e5d8")
        t.rect("Iron",side*1.864,-9.923,np.linspace(1.968,2.403,5),.372,.049,.026,"254445")
        t.rect("Metal",side*.733,-9.462,.84,.196,.443,1.15,"869596")
        t.rect("Lamp",side*.733,-9.693,1.371,.161,.028,.062,"cee3ae")
        t.stroke("Bright",(side*.66,-9.501,1.247),(side*.112,-9.501,1.247),.027,STAINLESS,8)
    _plank(t,0.,-6.678,.269,3.96,5.346)
    t.rect("Timber",0,-4.31,.271,5.464,.271,.136,AMBER)
    for side in (-1,1):
        t.rect("Trim",side*2.69,-6.2,1.78,1.415,5.271,3.29,CHALK)
        edge=t.move(2.*side,-6.18,0,-side*90)
        edge.bay(0,0,2.014,4.12,1.365,mullions=5,sill=False)
        edge.rect("Timber",0,-.159,1.25,4.212,.45,.095,"b59b7e")
        edge.rect("Iron",0,-.074,.756,3.854,.067,.593,"7c948c")
        t.rect("Trim",side*1.433,-4.17,1.835,.113,.116,3.381,WHITE)
        t.rect("Lamp",side*1.451,-5.46,2.978,.046,3.64,.103,"f2e3c3")
    t.rect("Trim",0,-10.57,3.11,6.,4.86,.139,"c5cabd")
    for side in (-1,1):
        t.rect("Iron",side*.933,-11.51,3.014,.398,2.19,.064,DEEP)
        t.rect("Lamp",side*.933,-11.51,2.979,.348,2.106,.052,"f6edd4")
    for sign in (-1,1):
        x=sign*3.468
        t.rect("Wall",x,y+.96,1.665,2.17,1.716,2.87,CHALK)
        _boarding(t,x,y,1.668,2.19,2.87,spacing=.113)
        t.bay(x,y-.045,1.948,1.721,1.785,mullions=3,rail=.68,trim=WHITE,glass="243f46",sill=False)
        t.rect("Trim",x,y-.087,.91,2.174,.31,.092,WHITE)
        # The gate is a real recess, with clerestory and returning side walls.
        t.rect("Trim",sign*2.34,y+1.36,1.674,.308,2.84,2.87,WHITE)
        t.rect("Trim",sign*4.428,-9.96,1.652,.206,5.578,3.11,CHALK)
        t.rect("Glass",sign*1.91,-10.41,1.595,.79,.133,2.542,DEEP)
        t.rect("Trim",sign*1.45,-10.38,1.593,.141,.14,2.568,WHITE)
        t.rect("Trim",sign*1.19,-10.39,1.258,1.273,.076,.064,STAINLESS)
        for post in (2.214,4.48):
            u=sign*post
            t.rect("Trim",u,-13.842,2.1,.193,.181,3.766,WHITE)
            t.rect("Trim",u,-13.842,.51,.267,.241,.516,SHADOW)
            t.rect("Trim",u,-13.842,3.79,.302,.288,.14,CHALK)
            t.stroke("Trim",(u,-13.842,3.34),(u-.575*sign,-13.842,3.982),.062,WHITE,5)
        t.rect("Trim",sign*3.369,-13.826,3.984,2.336,.24,.124,CHALK)
        _board(t,sign*2.494,-14.068,.271,.084*sign,"5a8790" if sign<0 else "bd774d")
    t.rect("Glass",0,-12.69,2.896,4.59,.133,.396,"31484a")
    t.rect("Trim",np.linspace(-2.174,2.174,12),-12.772,2.886,.051,.073,.42,CHALK)
    t.rect("Trim",0,-12.789,2.681,4.52,.141,.077,WHITE)
    t.rect("Timber",0,-14.926,.186,8.99,.718,.106,AMBER)
    for i in (-1,1):
        x=i*3.391
        t.rect("Iron",x,-12.974,.622,.875,.058,.448,DEEP)
        t.rect("Letter",x,-13.009,.698,.557,.025,.06,WHITE)
    for x in (-1.26,1.26):
        t.turning("Metal",x,-13.235,3.749,[(0,.098),(.15,.143),(.25,.027),(.43,.016)],"737c77",12)
        t.turning("Lamp",x,-13.235,3.61,[(0,.082),(.09,.145),(.145,.12)],"f1dbaf",12)


def _promenade(t):
    for side in (-1,1):
        outer=side*33.46
        y=-7.94 if side>0 else -7.51
        z=3.24 if side>0 else 3.117
        t.rect("Trim",outer,y,1.183,3.22,3.359,3.79,CHALK)
        _hip(t,outer,y,4.496,4.413,z,.694)
        for angle in (0,90,180,270):
            c=t.move(outer,y,0,angle)
            _boarding(c,0,-1.711,1.2,3.31,3.625)
            _trim(c.move(0,-1.71,0),3.325,-.554,z,1.09)
            c.bay(0,-1.755,1.923,2.54,1.49,mullions=3,trim=WHITE,sill=False)
        # Side galleries sit behind a stand-off from the promenade.
        a,b=sorted([4.523*side,17.805*side])
        centre=(a+b)/2
        w=b-a
        t.rect("Trim",centre,-7.516,1.03,w,6.112,3.434,CHALK)
        _boarding(t,centre,-10.619,1.487,w,2.497,spacing=.147)
        _sheet(t,a,b,-11.376,-3.775,2.854,.476)
        t.rect("Trim",centre,-4.17,1.081,w,.67,3.379,CHALK)
        t.rect("Trim",centre,-10.74,.388,w,.216,.184,SHADOW)
        x=between(np.linspace(a+.193,b-.193,7))
        if side<0:
            t.bay(x,-10.684,1.628,1.94,2.142,mullions=1,glass="294746",sill=False)
            t.rect("Timber",centre,-10.972,1.144,w,.624,.123,"bb996f")
            t.blind(centre,-10.786,2.645,w-.34,.73,depth=1.66,drop=.327,
                    first="eee4d2",second="df785a")
        else:
            t.bay(x,-10.7,2.132,1.792,.728,mullions=3,bar=.052,rail=.52,trim=WHITE,
                  glass="465958",sill=False,depth=.109)
            t.rect("Trim",np.linspace(a+.119,b-.119,8),-10.738,1.428,.084,.116,2.414,WHITE)
        a,b=sorted([17.714*side,32.*side])
        width=b-a
        u=(a+b)/2
        t.rect("Trim",u,-6.832,.861,width,3.759,3.183,CHALK)
        _sheet(t,a,b,-9.272,-3.987,2.64,.216)
        _boarding(t,u,-8.85,.961,width,3.176)
        _trim(t.move(u,-8.91,0),width,-.648,2.607,1.319)
        t.bay(between(np.linspace(a+.274,b-.274,9)),-8.943,1.856,1.386,.739,mullions=2,
              glass="375455",trim=WHITE,bar=.05,sill=False)
        t.stroke("Metal",(side*17.61,-10.818,.22),(side*17.61,-10.818,2.808),.059,"627778",9)
    for x in (-11.7,-7.38,7.28,11.48):
        _plank(t,x,-13.006,.272,4.252,4.58)
    for x in (-11.811,-7.481):
        _parasol(t,x,-13.078,.276,1.884,"fcbb68")
        t.turning("Metal",x,-13.078,.973,[(0,.718),(.057,.718)],"e5d5b8",14)
        for theta in (0,90,180,270):
            c=t.move(x,-13.078,.29,theta)
            c.rect("Timber",.959,0,.434,.371,.395,.059,"986c49")
            c.rect("Iron",1.118,0,.705,.051,.414,.441,DEEP)
            for side in (-1,1):
                c.rect("Iron",.977,side*.166,.21,.239,.04,.432,DEEP)
    t.rect("Iron",10.,-12.811,.764,10.776,.038,.054,GREY)
    for j in range(14):
        x=5.094+j*.76
        t.stroke("Metal",(x,-12.83,.25),(x,-12.83,.87),.022,GREY,7)
        if j not in (2,7,9):
            bicycle(t,x,-13.522,.281,69+4*(j%7),("244944","737878","913e32","20354a")[j%4])


def lakehouse(b):
    t=_location(b)
    _gate(t)
    _promenade(t)
    for i,(a,right,y0,y1,z) in enumerate([
        (-34.66,-28.96,-3.69,16.89,2.87),
        (-19.04,-11.23,-3.73,16.98,2.87),
        (-3.92,4.54,-2.79,17.76,3.59),
        (11.92,19.62,-3.77,16.85,2.96),
        (29.31,34.89,-4.25,16.67,2.88)]):
        _wing(t,a,right,y0,y1,z,outer=i in (0,4),centre=i==2)
    # Four lake-side courts. Keep open water between the two outer pairs.
    for side in (-1,1):
        x=side*24.32
        _plank(t,x,15.284,DECK+.103,11.76,2.217)
        _plank(t,x,-1.308,DECK+.104,11.604,5.883)
        _plank(t,side*8.01,5.739,DECK+.094,10.296,21.112)
        t.move(x,14.206,DECK,0).rail(0,0,.102,11.298,h=.829,color=WHITE,gap=.168,foot=.21)
        _life_ring(t,x,16.452,.005)
        _ladder(t,x+2.06,16.372,DECK+.124)
        _ladder(t,side*9.738,16.261,DECK+.122)
        _plank(t,side*5.267,18.938,DECK+.24,1.422,6.223)
        t.rect("Metal",side*5.28,18.986,-.099,.182,6.243,.15,WHITE)
        t.rect("Trim",side*5.28,20.47,-.001,.645,4.339,.113,"e6ac61")
        x=side*7.04
        for j in range(9):
            t.rect("Timber",x,16.224-j*.253,DECK+.113+j*.127,3.012,.288,.157,"b09d84")
    for i,(x,y) in enumerate([(-9.6,-.196),(-6.77,-.34),(-9.89,3.28),(-6.77,2.61),(-7.4,5.19)]):
        _parasol(t,x,y,-.61,1.24,"d05a4a" if i%2 else "e8b550")
    _ladder(t.move(33.3,16.62,DECK,90),0,0,.22)
    t.stroke("Metal",(.02,17.59,3.105),(.02,17.59,7.476),.04,WHITE,9)
    t.move(.02,17.59,6.44,-114).flag(0,0,.0,reach=1.571,rise=.47,height=1.016)
