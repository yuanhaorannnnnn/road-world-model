"""Place architectural details on measured local planes, metres throughout.

x across the photograph, +y into the wall, +z up. A facade frame can also
describe an inclined bridge, portico, pier or rail car.
"""
from __future__ import annotations

import math

import numpy as np

from .construction import Builder, UP, unit, colour


def v3(x,y,z):
    return np.stack(np.broadcast_arrays(x,y,z),axis=-1)


def spread(a,b,spacing):
    return np.linspace(a,b,max(2,int(np.ceil(abs(b-a)/spacing))+1))


def between(values):
    return (values[:-1]+values[1:])*.5


class Frame:
    def __init__(self, base: Builder, origin, along, inward=None):
        self.b = base
        self.o = np.array(origin,float)
        self.u = unit(along)
        self.v = unit(np.cross(UP,self.u) if inward is None else inward)
        self.z = unit(np.cross(self.u,self.v))
        self.axes = np.stack([self.u,self.v,self.z])
        if not np.allclose(self.axes@self.axes.T,np.eye(3),atol=1.e-5):
            raise ValueError("Expected an orthonormal facade frame")

    @classmethod
    def bearing(cls, base, origin, angle):
        a = math.radians(angle)
        return cls(base,origin,[math.cos(a),math.sin(a),0])

    def at(self,x,y,z):
        return self.o+v3(x,y,z)@self.axes

    def local(self,xyz):
        return (np.asarray(xyz)-self.o)@self.axes.T

    def move(self,x,y,z,angle=0):
        a = math.radians(angle)
        return Frame(self.b,self.at(x,y,z),math.cos(a)*self.u+math.sin(a)*self.v,
                     math.cos(a)*self.v-math.sin(a)*self.u)

    def rect(self,label,x,y,z,w,d,h,color=None):
        x,y,z,w,d,h=np.broadcast_arrays(x,y,z,w,d,h)
        self.b.boxes(label,self.at(x,y,z).reshape(-1,3),w.reshape(-1,1)*self.u,
                     d.reshape(-1,1)*self.v,h.reshape(-1,1)*self.z,color)

    def stroke(self,label,start,end,radius,color=None,sides=8,*,cap=False,top=None):
        self.b.rods(label,self.at(*start),self.at(*end),radius,color,sides=sides,cap=cap,top=top)

    def panel(self,label,a,b,c,d,color=None):
        p=np.stack(np.broadcast_arrays(*[self.at(*v)for v in (a,b,c,d)]),axis=-2)
        self.b.panel(label,p,color)

    def curve(self,label,xyz,radius,color=None,sides=6):
        points = np.asarray(xyz)
        if len(points)>1:
            self.b.cable(label,self.o+points@self.axes,radius,color,sides=sides)

    def turning(self,label,x,y,z,profile,color=None,n=16):
        """Surface of revolution. Profile is a sequence of (height,radius)."""
        v=np.asarray(profile)
        a=np.linspace(0.,2.*np.pi,n+1)
        local=v3(v[:,1,None]*np.cos(a), v[:,1,None]*np.sin(a), v[:,0,None])
        points=np.atleast_2d(self.at(x,y,z))[:,None,None,:]+local@self.axes
        self.b.panel(label,np.stack([points[:,:-1,:-1],points[:,:-1,1:],
                                      points[:,1:,1:],points[:,1:,:-1]],axis=-2),color)

    def bay(self,x,y,z,w,h,*,mullions=2,bar=.057,rail=.76,trim="dedcd2",glass="364a50",
            stone=None,depth=.153, sill=True):
        """Recessed panes with visible return, sill and upper light."""
        x,w,z,h=np.broadcast_arrays(x,w,z,h)
        x,w,z,h=[q.ravel() for q in (x,w,z,h)]
        self.rect("Iron",x,y-.021,z,w,.044,h,"353734")
        self.rect("Glass",x,y-.052,z,w-.061,.022,h-.074,glass)
        for sign in (-1,1):
            self.rect("Trim",x+sign*(w-bar)*.5,y-depth/2,z,bar,depth,h,trim)
            self.rect("Trim",x,y-depth/2,z+sign*(h-bar)*.5,w,depth,bar,trim)
            self.rect("Trim",x+sign*(w/2-bar-.017),y-.094,z,.031,.05,h-2*bar,trim)
        for m in range(mullions):
            self.rect("Trim",x+w*((m+1)/(mullions+1)-.5),y-.095,z,bar*.89,.075,h-.08,trim)
        if rail:
            self.rect("Trim",x,y-.104,z+h*(rail-.5),w,.075,bar,trim)
        if stone:
            for sign in (-1,1):
                self.rect("Stone",x+sign*(w/2+.068),y-.138,z,.135,.203,h+.21,stone)
            self.rect("Stone",x,y-.173,z+h*.5+.075,w+.34,.226,.15,stone)
            self.rect("Stone",x,y-.207,z+h*.5+.156,w+.427,.27,.045,stone)
        if sill:
            self.rect("Stone",x,y-.134,z-h*.5-.044,w+.263,.362,.094,stone or "c9c7ba")

    def blind(self,x,y,z,w,h,*,drop=.63,edge=.13,depth=.65,
              first="4e8892",second=None,count=19):
        positions=np.atleast_1d(x).ravel()
        low=z-h*drop
        if second is None:
            count=1
        for start,c in enumerate([first,second]):
            if c is None:
                continue
            i=np.arange(start,count,2)
            left=(positions[:,None]+w*(i/count-.5)).ravel()
            right=left+w/count
            self.panel("Shade",(left,y,z),(left,y-depth,low),(right,y-depth,low),(right,y,z),c)
            self.rect("Shade",.5*(left+right),y-depth,low-edge/2,w/count,.019,edge,c)
        self.rect("Trim",positions,y-.032,z+.032,w+.09,.132,.098,"c9c9be")
        self.rect("Metal",positions,y-depth,low,w+.033,.031,.029,"b4afa4")
        for k in (-1,1):
            p=positions+k*(w/2-.028)
            self.stroke("Metal",(p,y,low-.21),(p,y-depth,low),.014,"8f9292",5)

    def rail(self,x,y,z,width,*,h=.92,color="3e4a4c",gap=.129,foot=.10,pitch=1.33,glass=False):
        for rise,w in [(h,.055),(foot,.034)]:
            self.rect("Metal",x,y,z+rise,width,w,w,color)
        xs=spread(x-width/2,x+width/2,pitch)
        self.rect("Metal",xs,y,z+h*.49,.042,.056,h,color)
        if glass:
            self.rect("Glass",x,y,z+(h+foot)/2,width,.02,h-foot,"7b9698")
        else:
            u=spread(x-width/2+.1,x+width/2-.1,gap)
            self.rect("Iron",u,y,z+(h+foot)/2,.017,.02,h-foot,color)

    def balcony(self,x,y,z,width,depth,*,wrought=True,tint="425c57",stone="dcd6c4"):
        self.rect("Stone",x,y-depth/2,z,width,depth,.17,stone)
        self.rect("Stone",x,y-depth/2,z-.081,width-.105,depth-.07,.091,"beb8aa")
        front=y-depth+.05
        self.rail(x,front,z+.083,width-.1,color=tint)
        for sign in (-1,1):
            edge=x+sign*(width/2-.055)
            self.move(edge,y-depth/2,z+.083,90).rail(0,0,0,depth-.10,color=tint)
            self.rect("Trim",edge-sign*.18,y-depth*.236,z-.18,.18,.44*depth,.28,stone)
        if wrought:
            m=np.linspace(0.,2*np.pi,17)
            for xpos in between(spread(x-width/2+.15,x+width/2-.15,.57)):
                self.curve("Metal",v3(xpos+.19*np.cos(m),front-.023,z+.59+.31*np.sin(m)),.012,tint,4)

    def pilaster(self,x,y,z0,z1,width=.53,color="d4cab6"):
        h = z1-z0
        self.rect("Stone",x,y,(z0+z1)/2,width,.27,h,color)
        self.rect("Trim",x,y-.143,(z0+z1)/2,width-.136,.035,h-.68,"d7cdbc")
        for z,w,d,t in [(z0+.18,.15,.095,.36),(z0+.39,.19,.15,.074),
                         (z1-.16,.136,.11,.24),(z1-.062,.24,.17,.107)]:
            self.rect("Stone",x,y,z,width+w,.27+d,t,color)

    def arch(self,x,y,spring,radius,*,trim=.11,color="dfd3bd",segments=24):
        a=np.linspace(0,np.pi,segments+1)
        u,v=x+radius*np.cos(a),spring+radius*np.sin(a)
        m,n=x+(radius+trim)*np.cos(a),spring+(radius+trim)*np.sin(a)
        self.panel("Stone",(u[:-1],y,v[:-1]),(m[:-1],y,n[:-1]),
                   (m[1:],y,n[1:]),(u[1:],y,v[1:]),color)
        self.panel("Stone",(u[:-1],y,v[:-1]),(u[1:],y,v[1:]),
                   (u[1:],y+.18,v[1:]),(u[:-1],y+.18,v[:-1]),"a59983")
        self.rect("Stone",x,y,spring+radius+trim*.5,.175,.17,trim+.09,color)

    def flag(self,x,y,z,*,reach=1.6,rise=1.5,height=.87,color="c22e31",cross=True):
        self.stroke("Metal",(x,y,z),(x,y-reach,z+rise),.021,"d4c7a0",10,cap=True)
        self.turning("Metal",x,y-reach,z+rise,[(-.056,.018),(0,.056),(.056,.014)],"c8b48d",10)
        t=np.unique(np.r_[np.linspace(0.,1.,13),.18,.42,.58,.82])
        i,j=np.meshgrid(t,t)
        def point(u,v):
            q=1.-u*height/reach
            return x+height*.118*np.sin(u*7.-v*2.3)*(.56+.44*v), y-reach*q, z+rise*q-height*v
        a,b,c,d=[point(i[p:r,q:s],j[p:r,q:s]) for p,r,q,s in
                 [(0,-1,0,-1),(0,-1,1,None),(1,None,1,None),(1,None,0,-1)]]
        u,v=np.meshgrid(between(t),between(t))
        mask=(((abs(u-.5)<.08)&(abs(v-.5)<.32))|((abs(u-.5)<.32)&(abs(v-.5)<.08))) & cross
        colors=np.where(mask[...,None],colour("fffcf8"),colour(color)).reshape(-1,3)
        self.panel("Shade",a,b,c,d,colors)

    def letters(self,text,x,y,z,h,*,tracking=.96,color="edebe0",weight=.04):
        """Simple raised line lettering for place names, no image decals."""
        for i,c in enumerate(text.upper()):
            b=x+(i-.5*(len(text)-1))*h*tracking
            for path in LETTERS.get(c,()):
                pts=np.asarray(path)
                u=b+(pts[:,0]-3)*h*.112
                v=z+(pts[:,1]-4)*h*.125
                self.stroke("Letter",(u[:-1],y,v[:-1]),(u[1:],y,v[1:]),h*weight,color,6,cap=True)


LETTERS={
 "Ä":[[(0,0),(3,8),(6,0)],[(1,2.8),(5,2.8)],[(1,9),(1,10)],[(5,9),(5,10)]],
 "X":[[(0,0),(6,8)],[(0,8),(6,0)]],
 "A":[[(0,0),(3,8),(6,0)],[(1,2.8),(5,2.8)]],
 "B":[[(0,0),(0,8),(4,8),(5,7),(5,5),(4,4),(0,4)],[(4,4),(6,3),(6,1),(5,0),(0,0)]],
 "C":[[(6,7),(5,8),(2,8),(0,6),(0,2),(2,0),(5,0),(6,1)]],
 "D":[[(0,0),(0,8),(3,8),(5,7),(6,6),(6,2),(5,1),(3,0),(0,0)]],
 "E":[[(6,8),(0,8),(0,0),(6,0)],[(0,4),(5,4)]],
 "F":[[(6,8),(0,8),(0,0)],[(0,4),(5,4)]],
 "G":[[(6,7),(5,8),(2,8),(0,6),(0,2),(2,0),(5,0),(6,1),(6,4),(3,4)]],
 "H":[[(0,8),(0,0)],[(6,8),(6,0)],[(0,4),(6,4)]],
 "I":[[(3,8),(3,0)]],
 "K":[[(0,8),(0,0)],[(6,8),(0,3)],[(2.1,4.8),(6,0)]],
 "L":[[(0,8),(0,0),(6,0)]],
 "M":[[(0,0),(0,8),(3,4),(6,8),(6,0)]],
 "N":[[(0,0),(0,8),(6,0),(6,8)]],
 "O":[[(0,2),(0,6),(1,7.5),(2,8),(4,8),(5,7.5),(6,6),(6,2),(5,1),(4,0),(2,0),(1,.5),(0,2)]],
 "P":[[(0,0),(0,8),(5,8),(6,7),(6,5),(5,4),(0,4)]],
 "Q":[[(0,2),(0,6),(2,8),(4,8),(6,6),(6,2),(4,0),(2,0),(0,2)],[(4,2),(7,-1)]],
 "R":[[(0,0),(0,8),(5,8),(6,7),(6,5),(5,4),(0,4)],[(3,4),(6,0)]],
 "S":[[(6,7),(5,8),(2,8),(0,7),(0,5),(6,3),(6,1),(4,0),(1,0),(0,1)]],
 "T":[[(0,8),(6,8)],[(3,8),(3,0)]],
 "U":[[(0,8),(0,2),(1,1),(2,0),(4,0),(5,1),(6,2),(6,8)]],
 "Ü":[[(0,8),(0,2),(1,0),(5,0),(6,2),(6,8)],[(1,9),(1,10)],[(5,9),(5,10)]],
 "V":[[(0,8),(3,0),(6,8)]],
 "W":[[(0,8),(1,0),(3,4),(5,0),(6,8)]],
 "Z":[[(0,8),(6,8),(0,0),(6,0)]]
}
