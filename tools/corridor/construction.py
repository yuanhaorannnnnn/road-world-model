"""Metric construction helpers shared by street furniture, civil works and facades.

Axes stay in the road frame up to the GLB root rotation. Geometry is grouped
by material, not by individual slats, rails, or kerbstones.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import numpy as np
import shapely

from .mesh import Mesh, normals

UP = np.array([0.,0.,1.])

# Display sRGB swatches. Materials are given linear vertex colours in glTF.
# Web and Cycles both resolve the same named material families.
PALETTE = {
    "Asphalt": ("606269",.81,0.),
    "Sidewalk": ("adaaa3",.87,0.),
    "Stone": ("aaa9a4",.78,0.),
    "Paving": ("a9a498",.86,0.),
    "Gravel": ("998c7a",.91,0.),
    "Ballast": ("69665f",.91,0.),
    "Shingle": ("77726b",.92,0.),
    "LinePost": ("5a5f5c",.51,.54),
    "Conductor": ("4f4135",.51,.53),
    "Span": ("47464b",.52,.51),
    "Railhead": ("cad1ce",.31,.73),
    "Railweb": ("633e2e",.72,.36),
    "Crosstie": ("a09b8e",.88,0.),
    "Grass": ("758341",.94,0.),
    "Mulch": ("5b4c38",.9,0.),
    "Paint": ("e4dfcf",.69,0.),
    "Metal": ("7c8186",.40,.62),
    "Bright": ("d4d7d5",.24,.8),
    "Iron": ("44464b",.58,.37),
    "Timber": ("88705a",.84,0.),
    "Bark": ("71644e",.94,0.),
    "Leaves": ("4e7635",.77,0.),
    "Wall": ("d7d2c5",.8,0.),
    "Trim": ("dbdcd6",.58,.06),
    "Tile": ("574e45",.77,0.),
    "Shade": ("548e8a",.72,0.),
    "Glass": ("41616b",.17,.43),
    "Glazing": ("b1d2d6",.095,.12),
    "Ripple": ("8bb7bb",.043,.59),
    "Lamp": ("fffbe3",.29,.03),
    "Rubber": ("272b2b",.77,0.),
    "Water": ("346c78",.17,.21),
    "Signal": ("de452f",.24,.05),
    "Letter": ("f0efeb",.59,.02),
}


@lru_cache(None)
def colour(hex_value):
    c = np.array(list(bytes.fromhex(hex_value.lstrip("#"))),float)/255.
    if c.shape!=(3,):
        raise ValueError("Expected a 6-digit colour")
    return np.where(c<.04045, c/12.92, ((c+.055)/1.055)**2.4)


def unit(vector):
    a = np.asarray(vector,dtype=float)
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-12)


def vertical(uv):
    q = np.asarray(uv,dtype=float)
    return np.concatenate([q, np.zeros((*q.shape[:-1],1))],axis=-1)


def coord(xy,z):
    return np.column_stack([xy,z])


def parts(geom):
    if geom.is_empty:
        return
    if geom.geom_type in ("LineString", "LinearRing","Polygon", "Point"):
        yield geom
        return
    for g in geom.geoms:
        yield from parts(g)


def tessellate(polygon, cell=None):
    """Constrained triangles: keep holes and exact outer corners."""
    if polygon.is_empty:
        return np.empty((0,3,2))
    g = polygon
    if cell:
        bounds = np.asarray(g.bounds).reshape(2,2)
        lo = np.floor(bounds[0]/cell)*cell
        hi = np.ceil(bounds[1]/cell)*cell
        xx, yy = np.meshgrid(np.arange(lo[0],hi[0],cell),np.arange(lo[1],hi[1],cell))
        grid = shapely.box(xx.ravel(),yy.ravel(),xx.ravel()+cell,yy.ravel()+cell)
        g = shapely.intersection(grid, g, grid_size=.001)
    triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(g))
    if not len(triangles):
        return np.empty((0,3,2))
    p = shapely.get_coordinates(triangles).reshape(-1,4,2)[:,:3].copy()
    sign = (p[:,1,0]-p[:,0,0])*(p[:,2,1]-p[:,0,1])-(p[:,2,0]-p[:,0,0])*(p[:,1,1]-p[:,0,1])
    p[sign<0] = p[sign<0,::-1]
    return p[abs(sign)>1.e-8]


def polyline(xy, spacing):
    vertices = np.asarray(xy,float)
    ds = np.linalg.norm(np.diff(vertices,axis=0),axis=1)
    vertices = vertices[np.r_[True,ds>1.e-6]]
    if len(vertices)<2:
        return vertices
    k = np.ceil(ds[ds>1.e-6]/spacing).astype(np.int32)
    a = np.repeat(np.arange(len(k)),k)
    t = (np.arange(len(a))-np.repeat(np.cumsum(k)-k,k))/k[a]
    return np.vstack([vertices[a] + (vertices[a+1]-vertices[a])*t[:,None], vertices[-1]])


def ribbon(xy, width):
    d = unit(np.diff(xy,axis=0))
    normal = d[:,::-1]*[-1,1]
    mid = unit(normal[:-1]+normal[1:])
    mid /= np.maximum(.48, (mid*normal[1:]).sum(axis=1,keepdims=True))
    side = .5*width*np.vstack([normal[0],mid,normal[-1]])
    return np.stack([xy-side,xy+side],axis=1)


def strip_indices(n):
    i = np.arange(n-1,dtype=np.int32)*2
    return (i[:,None,None] + np.array([[0,2,3],[0,3,1]],np.int32)).reshape(-1,3)


class Builder:
    def __init__(self):
        self.items = defaultdict(list)
        self.sprays = []

    def add(self, name, xyz, tri, tint=None, *, normal=None):
        t = np.asarray(tri)
        if not len(t):
            return
        v = np.asarray(xyz, np.float32).reshape(-1,3)
        t = np.asarray(t,np.int32).reshape(-1,3)
        if tint is None:
            tint = PALETTE[name][0]
        if isinstance(tint,str):
            tint = colour(tint)
        colors = np.broadcast_to(np.asarray(tint), v.shape)
        rgba = np.empty((len(v),4),np.uint8)
        rgba[:,:3] = np.maximum(1,np.rint(np.clip(colors,0,1)*255)).astype(np.uint8)
        rgba[:,3] = 255
        if normal is None:
            normal = normals(v,t)
        self.items[name].append((v,t,rgba,np.asarray(normal,np.float32).reshape(-1,3)))

    def triangles(self, name, xyz, tint=None, *, smooth=False):
        p = np.asarray(xyz).reshape(-1,3)
        if not len(p):
            return
        if smooth:
            u,i = np.unique(p.round(5),axis=0,return_inverse=True)
            self.add(name,u,i.reshape(-1,3),tint)
        else:
            self.add(name,p,np.arange(len(p)).reshape(-1,3),tint)

    def panel(self, name, quads, tint=None):
        p = np.asarray(quads).reshape(-1,4,3)
        if not len(p):
            return
        t = np.array([[0,1,2],[0,2,3]],dtype=np.int32)+4*np.arange(len(p))[:,None,None]
        n = unit(np.cross(p[:,1]-p[:,0],p[:,3]-p[:,0]))
        # Never feed a zero normal to glTF.
        keep = np.square(n).sum(axis=1)>.5
        if not keep.all():
            p = p[keep]
            n = n[keep]
            if not len(n):
                return
            t = t[:len(p)]
            if isinstance(tint,np.ndarray) and tint.ndim>1:
                tint = tint[keep]
        if isinstance(tint,np.ndarray) and tint.ndim>1:
            tint = np.repeat(tint,4,axis=0)
        self.add(name,p,t,tint,normal=np.repeat(n,4,axis=0))

    def strip(self, name, xyz, tint=None):
        self.add(name,xyz,strip_indices(len(xyz)),tint)

    def boxes(self, name, centres, along, across, high, tint=None):
        """Batch cuboids with full-size axis vectors and hard-edged normals."""
        o,a,b,h = np.broadcast_arrays(*[np.atleast_2d(np.asarray(x,float))
                                         for x in (centres,along,across,high)])
        b = np.where(np.einsum("ij,ij->i",np.cross(a,b),h)[:,None]<0.,-b,b)
        signs = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                          [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])*.5
        points = o[:,None,:] + signs@np.stack([a,b,h],axis=1)
        quads = points[:,[[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]]
        if isinstance(tint,np.ndarray) and tint.ndim>1:
            tint = np.repeat(tint,6,axis=0)
        self.panel(name,quads,tint)

    def rods(self, name, start, end, r, tint=None, *, top=None, sides=8, cap=True):
        p,q = np.broadcast_arrays(np.atleast_2d(start),np.atleast_2d(end))
        keep = np.linalg.norm(q-p,axis=1)>1.e-6
        if not keep.all():
            if not keep.any():
                return
            r = np.broadcast_to(np.ravel(r), keep.shape)[keep]
            if top is not None:
                top = np.broadcast_to(np.ravel(top), keep.shape)[keep]
            if isinstance(tint,np.ndarray) and tint.ndim>1:
                tint = np.broadcast_to(tint,p.shape)[keep]
            p,q = p[keep],q[keep]
        d = unit(q-p)
        a = unit(np.cross(d, np.where(abs(d[:,2,None])>.92, [0.,1.,0.], UP)))
        b = np.cross(d,a)
        theta = np.arange(sides)*(2*np.pi/sides)
        normal = a[:,None,:]*np.cos(theta)[None,:,None]+b[:,None,:]*np.sin(theta)[None,:,None]
        lo = p[:,None,:]+normal*np.asarray(r).reshape(-1,1,1)
        hi = q[:,None,:]+normal*np.asarray(top if top is not None else r).reshape(-1,1,1)
        verts = np.stack([lo,hi],axis=2)
        j = np.arange(sides)*2
        k = (j+2)%(2*sides)
        t = np.vstack([np.column_stack([j,k,j+1]),np.column_stack([j+1,k,k+1])])
        faces = np.arange(len(p))[:,None,None]*(sides*2)+t[None,:,:]
        col = tint
        if isinstance(tint,np.ndarray) and tint.ndim>1:
            col = np.repeat(tint,2*sides,axis=0)
        self.add(name,verts,faces,col,normal=np.repeat(normal,2,axis=1))
        if cap:
            fan = np.column_stack([np.zeros(sides-2,int),np.arange(1,sides-1),np.arange(2,sides)])
            caps = np.vstack([lo,hi])
            t = np.vstack([np.arange(len(p))[:,None,None]*sides+fan[None,:,::-1],
                         np.arange(len(p),2*len(p))[:,None,None]*sides+fan[None,:,:]])
            col = tint
            if isinstance(tint,np.ndarray) and tint.ndim>1:
                col = np.repeat(np.vstack([tint,tint]),sides,axis=0)
            self.add(name,caps,t,col,normal=np.repeat(np.vstack([-d,d]),sides,axis=0))

    def cable(self, name, points, radius, tint=None, sides=5):
        self.rods(name,points[:-1],points[1:],radius,tint,sides=sides,cap=False)

    def materialize(self, model=None):
        mesh = model or Mesh()
        if self.sprays:
            from .arbor import add_sprays
            add_sprays(mesh,self.sprays)
        for name,buffers in sorted(self.items.items()):
            if not buffers:
                continue
            _,rough,metal = PALETTE[name]
            material = mesh.material(name,roughness=rough,metal=metal,double=True,
                                     opacity=.229 if name=="Glazing" else .493 if name=="Ripple" else None)
            xyz,t,rgba,n = zip(*buffers)
            start = np.cumsum([0]+[len(x) for x in xyz[:-1]])
            indices = np.concatenate([faces+int(i) for faces,i in zip(t,start)])
            mesh.primitive(np.concatenate(xyz),indices,material,color=np.concatenate(rgba),normal=np.concatenate(n))
        return mesh
