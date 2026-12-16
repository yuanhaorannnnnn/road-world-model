"""Sparse multisampling of thin metal triangles, including overhead lines.

A pole or a cable can cover part of many pixels without covering any of
their centres. Rasterise the original triangles against eight subpixel rays.
The independent central ray remains authoritative for depth and occlusion.
"""
from __future__ import annotations

import math

from numba import njit
import numpy as np


@njit(cache=True, nogil=True)
def slender(vertices, faces):
    """Classify by triangle altitude in metres, without fitting to a route."""
    keep = np.zeros(len(faces),np.bool_)
    for i in range(len(faces)):
        a,b,c=faces[i,0],faces[i,1],faces[i,2]
        u,v,w=vertices[b,0]-vertices[a,0],vertices[b,1]-vertices[a,1],vertices[b,2]-vertices[a,2]
        p,q,r=vertices[c,0]-vertices[a,0],vertices[c,1]-vertices[a,1],vertices[c,2]-vertices[a,2]
        longest=max(u*u+v*v+w*w,p*p+q*q+r*r,(u-p)**2+(v-q)**2+(w-r)**2)
        area2=(v*r-w*q)**2+(w*p-u*r)**2+(u*q-v*p)**2
        keep[i]=longest>.32**2 and area2<.052**2*longest
    return keep


@njit(cache=True, inline="always")
def _band(a, b, c, y, left, right):
    # Intersect with the whole pixel band; using its midpoint here drops
    # shallow wires that are only visible along the top or bottom.
    lo,hi=1.e38,-1.e38
    for p,q in ((a,b),(b,c),(c,a)):
        if max(p[1],q[1])<y or min(p[1],q[1])>y+1:
            continue
        dy=q[1]-p[1]
        if abs(dy)<1.e-8:
            lo,hi=min(lo,p[0],q[0]),max(hi,p[0],q[0])
        else:
            t=min(1.,max(0.,(y-p[1])/dy))
            s=min(1.,max(0.,(y+1-p[1])/dy))
            x0=p[0]+(q[0]-p[0])*t
            x1=p[0]+(q[0]-p[0])*s
            lo,hi=min(lo,x0,x1),max(hi,x0,x1)
    if lo>hi:
        return left,left
    return max(left,math.floor(lo)),min(right,math.ceil(hi))


# Eight equal-area strata in either axis. A bit is filled only once even
# along the shared seam of two triangles forming the same cylindrical run.
_X=(1,3,5,7,9,11,13,15)
_Y=(9,3,15,5,11,1,13,7)


@njit(cache=True)
def cover(a, b, c, color, zbuf, ink, mask):
    height,width=zbuf.shape
    ax,ay=a[0],a[1]
    bx,by=b[0],b[1]
    cx,cy=c[0],c[1]
    den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
    if abs(den)<1.e-9:
        return
    x0=max(0,math.floor(min(ax,bx,cx)))
    x1=min(width,math.ceil(max(ax,bx,cx)))
    y0=max(0,math.floor(min(ay,by,cy)))
    y1=min(height,math.ceil(max(ay,by,cy)))
    if x0>=x1 or y0>=y1:
        return
    inv=1./den
    for y in range(y0,y1):
        left,right=x0,x1
        if right-left>12:
            left,right=_band(a,b,c,y,x0,x1)
        for x in range(left,right):
            dx,dy=x+.5-cx,y+.5-cy
            p=((by-cy)*dx+(cx-bx)*dy)*inv
            q=((cy-ay)*dx+(ax-cx)*dy)*inv
            r=1.-p-q
            solid=zbuf[y,x]
            if min(p,q,r)>=-1.e-8:
                z=np.float32(p*a[2]+q*b[2]+r*c[2])
                if z>solid and z>ink[y,x,3]:
                    ink[y,x,3]=z
            bits=mask[y,x]
            if bits==255:
                continue
            count=0
            total=0.
            for i in range(8):
                bit=1<<i
                if bits&bit:
                    continue
                du=_X[i]/16.-.5
                dv=_Y[i]/16.-.5
                u=p+((by-cy)*du+(cx-bx)*dv)*inv
                v=q+((cy-ay)*du+(ax-cx)*dv)*inv
                w=1.-u-v
                if min(u,v,w)<-1.e-8:
                    continue
                iz=u*a[2]+v*b[2]+w*c[2]
                if iz>solid:
                    bits|=bit
                    count+=1
                    total+=iz
            if count:
                mask[y,x]=bits
                fog=1.-math.exp(-max(0.,count/total-36.)*.000888)
                ink[y,x,0]+=count*(color[0]+(177.-color[0])*fog)
                ink[y,x,1]+=count*(color[1]+(193.-color[1])*fog)
                ink[y,x,2]+=count*(color[2]+(209.-color[2])*fog)


@njit(cache=True, nogil=True)
def resolve(ink, mask, rgb, depth):
    for y in range(depth.shape[0]):
        for x in range(depth.shape[1]):
            if ink[y,x,3]>0.:
                depth[y,x]=1./ink[y,x,3]
            bits=mask[y,x]
            if not bits:
                continue
            n=0
            for i in range(8):
                n+=(bits>>i)&1
            for c in range(3):
                rgb[y,x,c]=min(255,int(((8-n)*rgb[y,x,c]+ink[y,x,c])*.125+.5))
