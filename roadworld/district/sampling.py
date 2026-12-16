"""Minification filters for repeated, metre-scaled surface textures.

Only reflected colour is filtered. Polygon coverage, optical depth, and the
returned calibration are evaluated on the original pixel centres.
"""
from __future__ import annotations

import math

from numba import njit
import numpy as np
from PIL import Image


def mipmap(image):
    """Pack halved images into one typed array without size assumptions."""
    height, width = image.shape[:2]
    levels = np.zeros((2*height, width, 4), dtype=np.uint8)
    levels[:height] = image
    current = Image.fromarray(image)
    w, h = width, height
    while min(h, w) > 1:
        w, h = w//2, h//2
        offset = 2*height - 2*h
        current = current.resize((w,h), Image.Resampling.BOX)
        levels[offset:offset+h,:w] = current
    return levels


@njit(cache=True, inline="always")
def _tap(a, w0, h0, level, u, v):
    w, h = w0 >> level, h0 >> level
    start = 2*(h0-h)
    fx = (u-math.floor(u))*w-.5
    fy = (v-math.floor(v))*h-.5
    col = math.floor(fx)
    row = math.floor(fy)
    x0, x1 = (w-1 if col<0 else col), (0 if col+1==w else col+1)
    y0 = start+(h-1 if row<0 else row)
    y1 = start+(0 if row+1==h else row+1)
    s, t = fx-col, fy-row
    p,q,r,z = (1.-s)*(1.-t),s*(1.-t),(1.-s)*t,s*t
    return (p*a[y0,x0,0]+q*a[y0,x1,0]+r*a[y1,x0,0]+z*a[y1,x1,0],
            p*a[y0,x0,1]+q*a[y0,x1,1]+r*a[y1,x0,1]+z*a[y1,x1,1],
            p*a[y0,x0,2]+q*a[y0,x1,2]+r*a[y1,x0,2]+z*a[y1,x1,2])


@njit(cache=True)
def tiled(image, u, v, ux, vx, uy, vy):
    """Approximate the pixel footprint along its projected major axis."""
    w, h = image.shape[1], image.shape[0]//2
    dx = (ux*w)**2+(vx*h)**2
    dy = (uy*w)**2+(vy*h)**2
    if dy > dx:
        dx,dy = dy,dx
        ux,vx = uy,vy
    if dx <= 1.0:
        return _tap(image,w,h,0,u,v)
    elongated = dx > 3.4*dy
    span = math.sqrt(max(dx*.25,dy) if elongated else dx)
    level = 0
    while span>=2. and min(w,h)>>(level+1):
        level += 1
        span *= .5
    # Smooth transitions when the camera crosses a power-of-two boundary.
    other = level+1 if span>1. and min(w,h)>>(level+1) else level
    mix = min(1.,max(0.,span-1.))
    if not elongated:
        a,b,c = _tap(image,w,h,level,u,v)
        if other == level:
            return a,b,c
        d,e,f = _tap(image,w,h,other,u,v)
    else:
        x,y = .25*ux,.25*vx
        a,b,c = _tap(image,w,h,level,u-x,v-y)
        p,q,r = _tap(image,w,h,level,u+x,v+y)
        a,b,c = .5*(a+p),.5*(b+q),.5*(c+r)
        if other == level:
            return a,b,c
        d,e,f = _tap(image,w,h,other,u-x,v-y)
        p,q,r = _tap(image,w,h,other,u+x,v+y)
        d,e,f = .5*(d+p),.5*(e+q),.5*(f+r)
    return a+(d-a)*mix,b+(e-b)*mix,c+(f-c)*mix



@njit(cache=True, inline="always")
def _hash(x, y):
    h=(x*0x1f123bb5+y*0x05491333)&0xffffffff
    h=((h^(h>>16))*0x45d9f3b)&0xffffffff
    return ((h^(h>>16))&0xffff)/65535.


@njit(cache=True)
def variation(x,y):
    i,j=math.floor(x),math.floor(y)
    u,v=x-i,y-j
    u=u*u*(3.-2.*u)
    v=v*v*(3.-2.*v)
    lo=(1.-u)*_hash(i,j)+u*_hash(i+1,j)
    hi=(1.-u)*_hash(i,j+1)+u*_hash(i+1,j+1)
    return lo+(hi-lo)*v


@njit(cache=True)
def asphalt(first, second, u, v, ux, vx, uy, vy):
    # As in the realtime shader, weathering is fixed in metres. Two
    # orientations and non-integer periods avoid repeating a single crack
    # in lockstep with the road markings as a vehicle advances.
    r,g,b=tiled(first,u,v,ux,vx,uy,vy)
    x,y=7.3*u,7.3*v
    c,s=.817*(7.3/4.83),.576*(7.3/4.83)
    d,e,f=tiled(second,c*u-s*v,s*u+c*v,c*ux-s*vx,s*ux+c*vx,c*uy-s*vy,s*uy+c*vy)
    broad=.71*variation(.087*x,.087*y)+.29*variation(.39*x,.39*y)
    phase=min(1.,max(0.,(broad-.26)*2.1))
    blend=.154+.712*phase*phase*(3.-2.*phase)
    light=.845+.174*broad+.127*variation(.76*x,.76*y)
    luma=.362*d+.488*e+.15*f
    return (light*(r*blend+(.36*d+1.068*luma)*(1.-blend)),
            light*(g*blend+(.45*e+1.057*luma)*(1.-blend)),
            light*(b*blend+(.52*f+.997*luma)*(1.-blend)))


@njit(cache=True)
def paving(x,y,footprint):
    # Coarse exposure and aggregate. Fade the aggregate as its wavelength
    # falls below the pixel footprint. No modulation of contact or depth.
    fine=1./(1.+(footprint*48.)**2)
    return .821+.202*variation(x*.58,y*.58)+.138*variation(x*5.1,y*5.1)+(
        .43*fine*(variation(x*73.,y*73.)-.5))
