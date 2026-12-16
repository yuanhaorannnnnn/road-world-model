"""Deterministic CPU optical view of the streamed metric district.

The framebuffer contains synthetic scene depth. It is never substituted for
the laser model, the contact surface, or a measured depth observation.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from ..scenery.raster import _span
from .sampling import asphalt, paving, tiled
from .filaments import cover


FLAT, WRAP, PHOTO, LEAVES, AERIAL, GLASS, WATER, FILAMENT, ROAD, PAVEMENT = range(10)


@njit(cache=True, inline="always")
def _wrap(q):
    return q-math.floor(q)


@njit(cache=True,inline="always")
def _fragment(a,b,c,mode,image,base,zbuf,rgb,surface,other):
    if mode==FILAMENT:
        cover(a,b,c,base,zbuf,rgb,surface)
        return
    height,width=zbuf.shape
    ax,ay=a[0],a[1]
    bx,by=b[0],b[1]
    cx,cy=c[0],c[1]
    den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
    if abs(den)<1.e-9:
        return
    x0=max(0,math.ceil(min(ax,bx,cx)-.50001))
    x1=min(width,math.floor(max(ax,bx,cx)+.50001))
    y0=max(0,math.ceil(min(ay,by,cy)-.50001))
    y1=min(height,math.floor(max(ay,by,cy)+.50001))
    if x0>=x1 or y0>=y1:
        return
    inv=1./den
    h,w=image.shape[:2]
    repeated=mode==WRAP or mode==ROAD
    textured=mode==PHOTO or mode==AERIAL or mode==LEAVES or repeated
    if repeated:
        # Derivatives of UV/z and 1/z are constant over the triangle.
        px,qx=(by-cy)*inv,(cy-ay)*inv
        py,qy=(cx-bx)*inv,(ax-cx)*inv
        wx,wy=px*(a[2]-c[2])+qx*(b[2]-c[2]),py*(a[2]-c[2])+qy*(b[2]-c[2])
        ux,uy=px*(a[3]-c[3])+qx*(b[3]-c[3]),py*(a[3]-c[3])+qy*(b[3]-c[3])
        vx,vy=px*(a[4]-c[4])+qx*(b[4]-c[4]),py*(a[4]-c[4])+qy*(b[4]-c[4])
    for y in range(y0,y1):
        left,right=x0,x1
        if x1-x0>8:
            left,right=_span(a,b,c,y+.5,x0,x1)
        for x in range(left,right):
            dx=x+.5-cx
            dy=y+.5-cy
            p=((by-cy)*dx+(cx-bx)*dy)*inv
            q=((cy-ay)*dx+(ax-cx)*dy)*inv
            r=1.-p-q
            if min(p,q,r)<-1.e-8:
                continue
            iz=p*a[2]+q*b[2]+r*c[2]
            if np.float32(iz)<=zbuf[y,x]:
                continue
            if textured:
                u=(p*a[3]+q*b[3]+r*c[3])/iz
                v=(p*a[4]+q*b[4]+r*c[4])/iz
                if repeated:
                    if mode==ROAD:
                        color=asphalt(image,other,u,v,(ux-u*wx)/iz,(vx-v*wx)/iz,(uy-u*wy)/iz,(vy-v*wy)/iz)
                    else:
                        color=tiled(image,u,v,(ux-u*wx)/iz,(vx-v*wx)/iz,(uy-u*wy)/iz,(vy-v*wy)/iz)
                    for channel in range(3):
                        rgb[y,x,channel]=color[channel]*base[channel]
                    zbuf[y,x]=iz
                    surface[y,x]=mode
                    continue
                fx=min(w-1.,max(0.,u*w-.5))
                fy=min(h-1.,max(0.,v*h-.5))
                x2,y2=int(fx),int(fy)
                x3,y3=min(x2+1,w-1),min(y2+1,h-1)
                if mode==LEAVES and image[y2,x2,3]<125:
                    continue
                tx,ty=fx-x2,fy-y2
                for channel in range(3):
                    a0=(1.-tx)*image[y2,x2,channel]+tx*image[y2,x3,channel]
                    a1=(1.-tx)*image[y3,x2,channel]+tx*image[y3,x3,channel]
                    rgb[y,x,channel]=(a0+(a1-a0)*ty)*base[channel]
            else:
                for channel in range(3):
                    rgb[y,x,channel]=base[channel]
            zbuf[y,x]=iz
            surface[y,x]=mode


@njit(cache=True,nogil=True)
def paint(vertices,faces,colors,mode,image,pose,k,zbuf,rgb,surface,other):
    """Perspective-correct UVs, clipping before division and two-sided walls."""
    near=.109
    n=len(vertices)
    coords=np.empty((n,5),np.float32)
    projected=np.empty((n,5),np.float32)
    reject=np.empty(n,np.uint8)
    height,width=zbuf.shape
    for i in range(n):
        v=vertices[i]
        a=coords[i]
        x,y,z=v[0]-pose[0,3],v[1]-pose[1,3],v[2]-pose[2,3]
        for j in range(3):
            a[j]=x*pose[0,j]+y*pose[1,j]+z*pose[2,j]
        a[3],a[4]=v[3],v[4]
        if a[2]<near:
            reject[i]=1
            continue
        iz=1./a[2]
        p=projected[i]
        p[0],p[1]=a[0]*k[0,0]*iz+k[0,2],a[1]*k[1,1]*iz+k[1,2]
        p[2],p[3],p[4]=iz,a[3]*iz,a[4]*iz
        reject[i]=(2 if p[0]<0 else 4 if p[0]>width else 0)|(8 if p[1]<0 else 16 if p[1]>height else 0)
    clipped=np.empty((4,5),np.float32)
    for i in range(len(faces)):
        ia,ib,ic=faces[i,0],faces[i,1],faces[i,2]
        if (reject[ia]&reject[ib]&reject[ic])!=0:
            continue
        if (reject[ia]|reject[ib]|reject[ic])&1==0:
            _fragment(projected[ia],projected[ib],projected[ic],mode,image,colors[ia],zbuf,rgb,surface,other)
            continue
        size=0
        face=faces[i]
        for j in range(3):
            a,b=coords[face[(j+2)%3]],coords[face[j]]
            if (a[2]>=near)!=(b[2]>=near):
                frac=(near-a[2])/(b[2]-a[2])
                for t in range(5):
                    clipped[size,t]=a[t]+(b[t]-a[t])*frac
                size+=1
            if b[2]>=near:
                for t in range(5):
                    clipped[size,t]=b[t]
                size+=1
        for j in range(size):
            c=clipped[j]
            iz=1./c[2]
            c[0]=c[0]*k[0,0]*iz+k[0,2]
            c[1]=c[1]*k[1,1]*iz+k[1,2]
            c[2]=iz
            c[3]*=iz
            c[4]*=iz
        for j in range(2,size):
            _fragment(clipped[0],clipped[j-1],clipped[j],mode,image,colors[ia],zbuf,rgb,surface,other)


@njit(cache=True,inline="always")
def _limit(channel):
    return min(255,max(0,int(channel+.5)))


@njit(cache=True,inline="always")
def _sky(x,y,z,clouds):
    u=.5+math.atan2(y,x)*.1591549430919+.588
    inv=1./math.sqrt(max(1.e-12,x*x+y*y+z*z))
    v=.5-math.asin(min(.999,max(-.999,z*inv)))*.31830988618
    ix=int(_wrap(u)*clouds.shape[1])%clouds.shape[1]
    iy=min(int(v*clouds.shape[0]),clouds.shape[0]-1)
    return clouds[iy,ix]


@njit(cache=True,nogil=True)
def finish(zbuf,buffer,layers,clouds,shadow,transform,pose,k):
    h,w=zbuf.shape
    result=np.empty((h,w,3),np.uint8)
    depth=np.full((h,w),np.nan,np.float32)
    for y in range(h):
        v=(y+.5-k[1,2])/k[1,1]
        for x in range(w):
            u=(x+.5-k[0,2])/k[0,0]
            rx=u*pose[0,0]+v*pose[0,1]+pose[0,2]
            ry=u*pose[1,0]+v*pose[1,1]+pose[1,2]
            rz=u*pose[2,0]+v*pose[2,1]+pose[2,2]
            if zbuf[y,x]<=0:
                sky=_sky(rx,ry,rz,clouds)
                for i in range(3):
                    result[y,x,i]=sky[i]
                continue
            z=1./zbuf[y,x]
            depth[y,x]=z
            wx,wy,wz=rx*z+pose[0,3],ry*z+pose[1,3],rz*z+pose[2,3]
            mode=layers[y,x]
            r,g,b=buffer[y,x]
            if mode==AERIAL:
                sat=.79
                luma=.254*r+.658*g+.088*b
                r=(luma+(r-luma)*sat)*.884
                g=(luma+(g-luma)*sat)*.881
                b=(luma+(b-luma)*sat)*.902
            elif mode==WATER:
                t=.026*math.sin(wx*2.01-wy*4.33)+.014*math.sin(wx*9.11+wy*3.03)
                a=_sky(rx,ry,abs(rz)+t,clouds)
                mix=.25+.581*math.exp(-abs(rz)*8.)
                r=27.+mix*(a[0]-27.)
                g=68.+mix*(a[1]-68.)
                b=79.+mix*(a[2]-79.)
            elif mode==PAVEMENT:
                light=paving(wx,wy,z/k[0,0])
                r*=light
                g*=light
                b*=light
            elif mode==GLASS:
                a=_sky(rx,ry,abs(rz)*.61,clouds)
                r=.72*r+.164*a[0]
                g=.72*g+.164*a[1]
                b=.72*b+.164*a[2]
            if mode!=AERIAL:
                ix=(wx+transform[0]*wz)*transform[2]+transform[3]-.5
                iy=(wy+transform[1]*wz)*transform[2]+transform[4]-.5
                col,row=math.floor(ix),math.floor(iy)
                if 0<=col<shadow.shape[1]-1 and 0<=row<shadow.shape[0]-1:
                    tx,ty=ix-col,iy-row
                    margin=.092 if mode==WRAP or mode==ROAD or mode==PAVEMENT else .215
                    s=(1.-ty)*((1.-tx)*(shadow[row,col]>wz+margin)+tx*(shadow[row,col+1]>wz+margin))
                    s+=ty*((1.-tx)*(shadow[row+1,col]>wz+margin)+tx*(shadow[row+1,col+1]>wz+margin))
                    r*=1.-.386*s
                    g*=1.-.363*s
                    b*=1.-.302*s
            fog=min(.806,1.-math.exp(-max(0.,z-36.)*.000888))
            result[y,x,0]=_limit(r+(177.-r)*fog)
            result[y,x,1]=_limit(g+(193.-g)*fog)
            result[y,x,2]=_limit(b+(209.-b)*fog)
    return result,depth


@njit(cache=True,nogil=True)
def merge(depth,color,kind,other_z,other_color,other_kind):
    """Keep the first primitive on a tie in reciprocal float32 depth."""
    for y in range(depth.shape[0]):
        for x in range(depth.shape[1]):
            if other_z[y,x]>depth[y,x]:
                depth[y,x]=other_z[y,x]
                kind[y,x]=other_kind[y,x]
                for c in range(3):
                    color[y,x,c]=other_color[y,x,c]
