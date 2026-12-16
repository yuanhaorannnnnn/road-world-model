"""Visual run-out south of Tiefenbrunnen, in the tangent frame of the entry.

Approach plan observations are knots from SWISSIMAGE 2025, including the
grass island, boat storage and the temporary works. Their detailed contents
are interpretations. Nothing in this file extends the driving corridor.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from shapely.geometry import Polygon

from .construction import UP, coord, unit, tessellate
from .harbour import boat
from .joinery import spread


# x, track-side edge, island edges, lake-side edge. The two halves join
# where the physical median ends and diagonal striping begins.
SECTIONS = np.array([
    [106.,-17.023,-5.977,-4.504,3.216],
    [122.,-17.116,-6.280,-4.58,2.933],
    [143.,-17.078,-6.831,-5.245,2.795],
    [151.,-17.002,-7.224,-5.575,2.751],
    [169.,-16.531,-7.388,-4.857,2.242],
    [186.,-15.532,-7.227,-4.51,1.684],
    [206.,-13.360,-6.732,-4.037,2.038],
    [219.,-11.772,-5.760,-3.38,2.746],
    [238.,-8.112,-2.07,-1.745,4.752],
    [260.,-3.839,2.02,2.02,8.124],
    [286.,.762,6.93,6.93,13.624],
    [317.,7.016,13.607,13.607,20.607],
])


def _lamp(t,field,x,y,side,width,short=False):
    ground=float(field.land(t.at(-x,y,0.)[:2]))
    h=5.61 if short else 8.07
    s=t.move(-x,y,ground)
    s.stroke("Metal",(0.,0.,-.241),(0.,0.,h),.092,"586362",9,top=.052)
    s.stroke("Iron",(0.,0.,.01),(0.,0.,.72),.128,"566261",9)
    s.stroke("Metal",(0.,0.,h-.032),(0.,width*side,h+.31),.039,"767c79",7)
    s.rect("Metal",0.,(width+.173)*side,h+.338,.367,.741,.166,"384744")
    s.rect("Lamp",0.,(width+.173)*side,h+.253,.278,.615,.024)


def _bank(t,field):
    b=t.b
    profile=PchipInterpolator(SECTIONS[:,0],SECTIONS[:,1:])
    def line(x,y,z=0.):
        xy=t.at(-x,y,0.)[...,:2]
        return coord(xy,field.land(xy)+z)
    def surface(v,u,key,tint=None):
        p=Polygon(np.vstack([v[:,:2],u[::-1,:2]]))
        xy=tessellate(p,.624).reshape(-1,2)
        b.triangles(key,coord(xy,field.land(xy)-.013),tint,smooth=True)
    def road(x0,x1,start,end):
        x=spread(x0,x1,.684)
        p=profile(x)
        surface(line(x,p[:,start]),line(x,p[:,end]),"Asphalt")
    road(108.,151.,0,1)
    road(108.,151.,2,3)
    road(151.,317.,0,3)
    x=spread(108.,151.,.614)
    p=profile(x)
    b.strip("Grass",np.stack([line(x,p[:,k],.034)for k in (2,1)],axis=1))
    for k in (0,1,2,3):
        x=spread(108.,317. if k in (0,3)else 151.,.643)
        y=profile(x)[:,k]
        p=line(x,y)
        b.strip("Stone",np.stack([p-UP*.103,p+UP*.093],axis=1),"a29e93")
        if k in (0,3):
            v=line(x,y+(1 if k==3 else -1)*1.97)
            b.strip("Sidewalk",np.stack([p,v],axis=1)+UP*.086,"928e86")
    def dash(x0,x1,k,lateral,length=3.03,step=6.13,dye="e5e2d7"):
        for begin in np.arange(x0,x1-.13,step):
            x=spread(begin,min(x1,begin+length),.456)
            y=profile(x)[:,k]+lateral
            b.strip("Paint",np.stack([line(x,y+.06,.007),line(x,y-.06,.007)],axis=1),dye)
    dash(108.,209.,0,4.032)
    dash(108.,155.,0,7.24)
    dash(108.,164.,3,-3.86)
    dash(108.,317.,0,1.202,dye="eac252")
    dash(108.,317.,3,-1.109,dye="eac252")
    dash(151.,238.,1,0.,88.,88.)
    dash(151.,238.,2,0.,88.,88.)
    dash(238.,317.,1,0.)
    for x0 in np.arange(151.11,234.39,2.26):
        x=spread(x0,x0+1.67,.237)
        v=profile(x)
        y=v[:,1]+(v[:,2]-v[:,1])*np.linspace(0.,1.,len(x))
        b.strip("Paint",np.stack([line(x,y+.18,.008),line(x,y-.18,.008)],axis=1))
    for x in (115.,147.,178.,209.,242.,276.,308.):
        _lamp(t,field,x,profile(x)[3]+.63,-1.,1.07)
    for x in (42.,77.,109.,138.,169.,199.,229.,266.,298.):
        y=-17.1 if x<108. else profile(x)[0]
        _lamp(t,field,x,y-.573,1.,1.328)
    for x in (18.,50.,83.):
        _lamp(t,field,x,4.91-.0524*x+4.493,-1.,1.09)


def _yard(t,field):
    # Parallel rows of boats stored ashore. Their count and covers are
    # schematic. No one-to-one identity is claimed from the overhead view.
    rng=np.random.default_rng(22117)
    for x0,x1,y0,y1,bearing in [(33.,54.,24.,24.,98.),(32.,103.,13.,18.,85.),
                                 (66.,92.,25.,27.,84.),(110.,149.,18.2,23.,83.),
                                 (108.,131.,31.,35.,82.)]:
        for x in np.arange(x0,x1,2.54):
            if rng.random()<.088:
                continue
            y=np.interp(x,[x0,x1],[y0,y1])+rng.uniform(-.17,.17)
            h=float(field.land(t.at(-x,y,0.)[:2]))
            p=t.move(-x,y,h+.735,bearing+rng.uniform(-4.,4.))
            length=float(rng.uniform(5.51,7.45))
            color=([32,54,143],[65,93,143],[158,164,166],[198,197,182])[rng.integers(0,4)]
            boat(p,dict(length=length,width=rng.uniform(1.86,2.17),reference_rgb=color))
            for k in (-1.34,1.34):
                p.rect("Metal",k,0.,-.528,.143,1.729,.146,"636865")
                p.rect("Iron",k,0.,-.782,.436,.37,.426,"646967")
    # Site hoarding follows the 2025 overhead outline of a round excavation.
    x=np.array([117.,151.,185.,201.])
    y=np.array([5.01,4.25,3.69,3.94])
    feet=t.at(-x,y,0.)[:,:2]
    for a,b in zip(feet,feet[1:]):
        n=int(np.ceil(np.linalg.norm(b-a)/2.56))
        p=np.linspace(a,b,n+1)
        p=coord(p,field.land(p))
        t.b.strip("Metal",np.stack([p-UP*.11,p+UP*2.32],axis=1),"b9bdba")
        t.b.rods("Iron",p-UP*.12,p+UP*2.41,.048,"60625e",sides=7)
        t.b.cable("Iron",p+UP*2.228,.042,"454c47",sides=6)
        for i,point in enumerate((p[1:]+p[:-1])*.5):
            u=unit(np.r_[b-a,0.])
            t.b.boxes("Stone",point+UP*.113,u*1.98,np.cross(UP,u)*.485,UP*.26,"a7a49a")
            if i%3==1:
                t.b.boxes("Paint",point+UP*1.672,u*1.912,np.cross(UP,u)*.097,UP*.18,"b73729")
    station=float(field.land(t.at(-174.,20.34,0.)[:2]))
    site=t.move(-174.,20.34,station)
    site.turning("Stone",0.,0.,0.,[(-1.,10.34),(1.644,10.34),(1.644,9.72),(.06,9.72)],"c2bfb5",48)
    for z in (1.85,2.56):
        site.turning("Paint",0.,0.,0.,[(z,10.1),(z+.057,10.1)],"c9924a",48)
    for theta in np.arange(0.,360.,10.):
        site.move(0,0,0,theta).rect("Iron",10.1,0,2.13,.077,.077,1.049,"8e8c73")


def extend(t,field):
    _bank(t,field)
    _yard(t,field)
