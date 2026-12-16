"""Tiefenbrunnen entry in its local road frame.

Two different levels cross here. The lower surface and contact stay intact.
Plan sections are taken from the two municipal EO08 shells, extended outside
the border with the class-17 returns. The longitudinal profiles follow the
upper returns, not the flat planes connecting the LOD2 end vertices. Stripe
layout was read from SWISSIMAGE 2025. All secondary structures are inferred.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from .construction import UP
from .joinery import Frame, spread

INNER = "z41aeeb980001bb17"
OUTER = "z41aeeb980001bb18"
COLUMNS = {"z41aeeb980001bc4f", "z41aeeb980001bc50", "z41aeeb980001bc51"}

# Signed distance along mainline tangent, right edge, left edge, central
# elevation, in local metres. The Y extent of the outer lane includes a
# strip of parallel parking. The ramps share a seam only below x=-29.
SPANS = {
    INNER: [
        (-110,-86.30,-76.65,18.91),(-95,-77.90,-67.15,19.09),
        (-78,-67.10,-55.72,18.89),(-59,-54.95,-43.40,18.53),
        (-47,-45.89,-35.33,18.30),(-38,-39.33,-29.06,18.04),
        (-29,-34.88,-23.32,17.74),(-20,-30.79,-22.99,17.42),
        (-12,-27.69,-21.26,17.14),(-5,-25.44,-19.36,16.90),
        (0,-24.60,-18.94,16.68),(5,-23.81,-18.14,16.44),
        (15,-22.46,-16.84,15.95),(25,-21.58,-15.99,15.42),
        (35,-21.04,-15.50,14.86),(45,-20.54,-15.00,14.32),
        (55,-20.05,-14.49,13.74),(65,-19.55,-13.98,13.14),
        (75,-19.06,-13.49,12.52),(85,-18.58,-12.98,11.89),
        (95,-18.10,-12.45,11.24),(105,-17.63,-11.91,10.63),
        (115,-17.15,-11.39,10.08),(125,-16.67,-10.91,9.61),
        (135,-16.18,-10.42,9.18),(145,-15.71,-9.91,8.82),
        (154.59,-15.24,-9.45,8.56),
    ],
    OUTER: [
        (-110,-76.65,-61.23,18.72),(-95,-67.15,-53.10,19.01),
        (-78,-55.72,-43.20,18.91),(-59,-43.40,-31.32,18.82),
        (-47,-35.33,-23.23,18.86),(-38,-29.06,-17.05,18.84),
        (-29,-23.32,-10.99,18.80),(-24,-18.90,-7.64,18.77),
        (-18,-14.80,-3.42,18.73),(-12,-10.71,.21,18.63),
        (-6,-6.95,4.22,18.52),(0,-3.41,8.04,18.36),
        (5,-.65,10.62,18.19),(15,4.30,15.30,17.84),
        (25,8.49,19.14,17.43),(35,11.75,22.27,16.97),
        (45,14.31,24.71,16.43),(55,16.24,26.44,15.83),
        (65,17.26,27.44,15.22),(75,18.15,28.17,14.62),
        (85,18.64,28.69,14.03),(95,19.14,29.24,13.43),
        (105,19.62,29.72,12.83),(115,20.08,30.13,12.19),
        (125,20.14,30.28,11.54),(135,20.18,30.39,10.90),
        (145,20.22,30.30,10.25),(147.65,20.24,30.28,10.10),
    ],
}

# The three in-city EO12 shaft centres have measured plan coordinates.
# Outside the border the supports are schematic. Offset from centreline
# where the viaduct must span both the lower streets and the railway.
SHAFTS = {
    INNER: [(-94.,-72.1),(-68.,-54.9),(-42.,-38.8),(-7.,-21.21),
            (43.39,-17.82),(79.,-16.38),(110.,-14.71)],
    OUTER: [(-102.,-63.2),(-76.,-48.1),(-55.,-34.58),(-9.,-1.93),
            (34.28,17.53),(76.11,23.30),(109.,25.15),(134.,25.05)],
}


def spline(span):
    q = np.array(SPANS[span])
    return PchipInterpolator(q[:,0],q[:,1:])


def _support(t, grade, depth, x, y, deck, limits):
    left, right = limits
    if min(y-left,right-y)<.87:
        raise ValueError("Shaft extends outside measured deck")
    ground = float(grade.land(t.at(x,y,0.)[:2]))
    head = deck-depth
    if head-ground < .88:
        return
    p = t.move(x,y,ground,90.)
    height = head-ground
    # Chamfered cap and shadow gap at the neoprene bearing. Axis colour
    # variations belong to the piers only; they never mark drivable lanes.
    p.turning("Stone",0,0,0,[(-.31,.77),(.09,.77),(.21,.636),
              (height-.68,.628),(height-.45,.861)],"aaa89e",24)
    p.rect("Stone",0,0,height-.29,min(4.13,2*min(y-left,right-y)-.31),1.753,.37,"a49f93")
    for n in (-1.,1.):
        edge = n * min(1.372,.53*min(y-left,right-y))
        p.rect("Rubber",edge,0,height-.042,.505,.638,.195,"474845")
    if height>2.41:
        p.stroke("Metal",(0,.682,.245),(0,.682,height-.47),.064,"575a53")
        p.stroke("Metal",(0,.682,.244),(0,.412,-.02),.064,"65625b")
        for z in spread(.541,height-.74,1.676):
            p.stroke("Iron",(0,.682,z),(0,.682,z+.043),.081,"525352")


def _deck(t, field, span, outside):
    from .civil import guard
    inner = span == INNER
    base = t.b
    depth = 1.244 if inner else 1.613
    profile = spline(span)
    lo, hi = (SPANS[span][0][0],0.) if outside else (0.,SPANS[span][-1][0])
    points = spread(lo,hi,.671)
    a,b,z = profile(points).T
    def point(fraction, dz=0., dy=0.):
        return t.at(points,a+fraction*(b-a)+dy,z+dz)
    def strip(label,l,r,tint=None):
        base.strip(label,np.stack([l,r],axis=1),tint)
    strip("Asphalt",point(0.),point(1.),"65686c")
    strip("Stone",point(1.,-.318),point(0.,-.318),"a5a499")
    # Recessed near the edges. The concrete edge does not extend for the
    # entire depth of the box girder.
    strip("Stone",point(.817,-depth),point(.183,-depth),"959288")
    for side,sgn in [(0,1),(1,-1)]:
        start = point(side)
        strip("Stone",start,start-UP*.318,"a5a197")
        strip("Stone",point(side+.118*sgn,-.318),point(side+.183*sgn,-depth),"aaa89d")
        strip("Stone",start,start+UP*.183,"b6b5aa")
        strip("Stone",start+UP*.183,point(side,.183,.35*sgn),"c7c5bc")
        strip("Stone",point(side,.183,.35*sgn),point(side,0.,.35*sgn),"a9a596")
        ridge = point(side,.183,.161*sgn)
        individual = side==(0 if inner else 1)
        visible = np.ones(len(points),bool) if individual else points>-28.8
        guard(base,ridge[visible],style="rim",height=1.085,color="656c69")
        base.cable("Iron",point(side,-.224,-.023*sgn),.027,"6a6962",sides=5)
        base.cable("Metal",point(side,-.376,.27*sgn),.083,"7c827e",sides=8)
        clips = point(side,-.376,.27*sgn)[5::6]
        base.rods("Iron",clips-UP*.122,clips+UP*.117,.023,"4c4d48",sides=6)
    strip("Paint",point(0,.014,.46),point(0,.014,.573))
    if inner:
        # Yellow dashed boundary and a narrow cycle strip.
        for x in np.arange(np.ceil(lo/6.)*6.,hi-.6,6.):
            v = (points>=x)&(points<=x+3.02)
            strip("Paint",point(.29,.013,-.058)[v],point(.29,.013,.058)[v],"ebbd3d")
    else:
        lane = .578
        mask = points>=-49.
        strip("Paint",point(lane,.014,-.084)[mask],point(lane,.014,.084)[mask])
        for x in np.arange(-43.98 if outside else 3.,hi,6.):
            l,r,h = profile(x)
            y = (1.-lane)*l+lane*r
            if x<lo or x+.02>hi:
                continue
            p = t.move(x,y,h+.018)
            p.rect("Paint",0.,1.,0.,.11,2.012,.008)
            p.rect("Paint",0.,2.042,0.,.597,.114,.008)
        # Pavement strip between parking row and guardrail.
        strip("Stone",point(1,.113,-1.975),point(1,0.,-1.975),"aba89b")
        strip("Sidewalk",point(1,.113,-1.975),point(1,.113,-.343),"a7a697")
    for x in np.arange(-89. if outside else 25.,hi-4.,31.5):
        if x<lo or (outside and x< -39. and inner):
            continue
        l,r,h = profile(x)
        t.rect("Rubber",x,.5*(l+r),h+.011,.07,r-l-.732,.022,"434647")
        toward = 1. if inner else -1.
        foot = t.move(x,(l+.181 if inner else r-.181),h+.112)
        foot.stroke("Metal",(0,0,0),(0,0,7.41),.068,"828784",10,top=.047)
        foot.stroke("Metal",(0,0,.02),(0,0,.82),.103,"646a66")
        foot.stroke("Metal",(0,0,7.34),(0,1.38*toward,7.78),.039,"787d7a")
        foot.rect("Metal",0.,1.55*toward,7.757,.31,.689,.126,"636967")
        foot.rect("Lamp",0.,1.55*toward,7.689,.229,.579,.016)
    for x,y in SHAFTS[span]:
        if (x<0)==outside:
            l,r,h = profile(x)
            _support(t,field,depth,x,y,h,(l,r))
    if outside:
        # No unsupported opening between the forked parts where they join.
        if not inner:
            v = points<=-29.
            zi = spline(INNER)(points)[:,2]
            strip("Stone",point(0,-.31)[v],t.at(points,a,zi-.09)[v],"99978f")
    else:
        t.rect("Stone",hi-.44,(a[-1]+b[-1])*.5,z[-1]-depth-.663,.85,b[-1]-a[-1]-.69,2.27,"949186")


def tails(t,field):
    for key in SPANS:
        _deck(t,field,key,True)


class Flyovers:
    def __init__(self,site,origin,terrain):
        self.point = np.r_[site.axis.at(0.)-origin[:2],0.]
        self.along = np.r_[site.axis.left(0.)[::-1]*[1.,-1.],0.]
        self.field = terrain

    def draw(self,b,base,proof):
        if b.key in COLUMNS:
            proof["flyover"] = "EO12 shaft represented with deck"
            return True
        if b.key not in SPANS:
            return False
        t=Frame(base,self.point,self.along)
        outlines=t.local(b.roofs[0][0])
        lo,hi=outlines[:,0].min(),outlines[:,0].max()
        if abs(lo)>.21 or abs(hi-SPANS[b.key][-1][0])>.21:
            raise ValueError("Mismatch between entry frame and surveyed roof")
        _deck(t,self.field,b.key,False)
        proof["flyover"] = "Municipal EO08 envelope, upper LAS grade, inferred structure and markings"
        return True
