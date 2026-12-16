"""Parametric broadleaf stands fitted to the city's trunk and canopy inventory.

The geometry is an interpretation. A tree id identifies the inventory entry,
not a measured branch, leaf or botanical twin. Blender sweeps these growth
curves in tools/corridor/grow_blender.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
import shapely

from .construction import UP, colour, unit
from .mesh import Mesh


VARIANTS = ("chestnut", "plane", "upright", "beech", "lime", "maple")


def skeleton(name, seed):
    """Grow tapered branches towards a stratified set of canopy attractors."""
    rng = np.random.default_rng(seed)
    lower, waist = {
        "plane": (.30,.31), "upright": (.22,.42), "lime": (.25,.35),
        "beech": (.20,.34), "maple": (.27,.31), "chestnut": (.27,.32),
    }[name]
    stem = np.arange(0., .59, .039)
    points = np.column_stack([.011*np.sin(stem*11.),.014*(np.cos(stem*10.)-1),stem])
    points[0,2] = -.035
    points = list(points)
    parents = list(range(-1,len(points)-1))
    # A number of broad, rising scaffold limbs set the overall habit.
    primaries = 9 if name=="upright" else 8
    cloud = []
    for i in range(primaries):
        phi = 2.39996323*i+rng.uniform(-.3,.3)
        root = int(np.argmin(abs(stem-(lower+.027*i))))
        radial = np.array([np.cos(phi),np.sin(phi),0.])
        height = lower+.24+.03*i+rng.uniform(-.045,.03)
        if name=="upright":
            height += .046
        goal = points[root]+radial*rng.uniform(.188,.245)
        goal[2] = height
        mid = (points[root]+goal)*.5 + radial*rng.uniform(.006,.044)-UP*rng.uniform(.015,.052)
        last = root
        for f in np.linspace(.12,1.,8):
            p = (1-f)**2*points[root]+2*f*(1-f)*mid+f**2*goal+rng.normal(size=3)*.006
            parents.append(last)
            last = len(points)
            points.append(p)
        cloud.append(goal + radial*.077 + UP*.033)
    cloud.append(np.array([-.006,.009,.862]))
    points = np.array(points)
    # Smooth boundaries with locally dense groups rather than a uniform ball.
    r = rng.normal(size=(1430,3))
    r = unit(r)*rng.uniform(.10,1.,(len(r),1))**.36
    r *= [.385,.356,waist]
    r[:,2] += 1.-waist-.025
    for group in cloud:
        r = np.vstack([r,group+rng.normal(size=(93,3))*[.067,.065,.066]])
    r = r[(r[:,2]>lower+.014)&(r[:,2]<.98)]
    for _ in range(36):
        if not len(r):
            break
        distance, ids = cKDTree(points).query(r)
        grow = (distance>.046)&(distance<.265)
        if not grow.any():
            break
        influence = unit(r[grow]-points[ids[grow]])
        closest, index = np.unique(ids[grow],return_inverse=True)
        avg = np.zeros((len(closest),3))
        np.add.at(avg,index,influence)
        u = unit(unit(avg)+UP*.12+rng.normal(size=avg.shape)*.19)
        points = np.vstack([points,points[closest]+u*rng.uniform(.031,.042,(len(u),1))])
        parents.extend(closest.tolist())
        r = r[distance>.046]
    # Normalize for instancing: crown diameter one, height one, base at origin.
    points[:,:2] /= np.max(np.ptp(points[:,:2],axis=0))+.087
    points[:,2] /= points[:,2].max()+.032
    parents = np.asarray(parents)
    weight = np.full(len(points), .08)
    last = np.ones(len(points),bool)
    for i in range(len(points)-1,0,-1):
        weight[parents[i]] += weight[i]+(.78 if last[i] else 0.)
        last[parents[i]] = False
    radius = .00072 + .026*(weight/weight[0])**.585
    radius[0] *= 1.68
    radius[1] *= 1.35
    radius[2] *= 1.13
    return points, parents, radius, last


def limbs(points, parents, radius, minimum):
    """Pack maximal chains for a Blender poly-curve, splitting only at forks."""
    children = [[]for _ in points]
    for i in range(1,len(points)):
        if radius[i] >= minimum:
            children[parents[i]].append(i)
    paths = []
    pending = [(0,k) for k in children[0]]
    while pending:
        a,b = pending.pop()
        trace = [a,b]
        while children[b]:
            c = max(children[b],key=lambda i:radius[i])
            pending.extend((b,i) for i in children[b] if i!=c)
            trace.append(c)
            b = c
        rr = radius[trace].copy()
        if a:
            rr[0] = min(rr[0],rr[1]*1.42)
        paths.append(np.column_stack([points[trace],rr]))
    return np.concatenate(paths).astype(np.float32),np.array([len(p)for p in paths],np.int32)


def leaf_atlas(seed, kind):
    """Botanical leaflets and veins on curved, intersecting spray cards."""
    rng = np.random.default_rng(seed)
    side = 384
    atlas = np.zeros((2*side,2*side,4),np.uint8)
    for idx in range(4):
        im = np.zeros((side,side,4),np.uint8)
        def line(start,end,width,c):
            cv2.line(im,tuple(np.rint(start).astype(int)),tuple(np.rint(end).astype(int)),
                     (*c,255),width,cv2.LINE_AA)
        def leaf(start, angle, length, width):
            longitudinal = np.array([np.sin(angle), -np.cos(angle)])*length
            transverse = unit(longitudinal[::-1]*[-1,1])*width
            t = np.linspace(.01,.99,32)
            profile = np.sin(np.pi*t)**.78
            if kind in ("plane","maple"):
                profile *= .92+.21*np.sin(t*5*np.pi+.1)
                profile[5:11] += .08
            profile *= rng.uniform(.88,1.1,len(t))
            spine = start + longitudinal[None,:]*t[:,None] + transverse[None,:]*np.sin(np.pi*t)[:,None]*.10
            v = transverse[None,:]*profile[:,None]
            a = rng.uniform(.69,1.25)
            tone = np.clip(np.array([110,143,65])*a + rng.normal(size=3)*8,16,244).astype(int)
            tint = [int(j)for j in tone]
            poly = np.rint(np.concatenate([spine+v, (spine-v)[::-1]])).astype(np.int32)
            cv2.fillPoly(im,[poly],(*tint,255),cv2.LINE_AA)
            cv2.fillPoly(im,[np.rint(np.concatenate([spine, (spine+v)[::-1]])).astype(np.int32)],
                         (*[int(j*.85)for j in tone],255),cv2.LINE_AA)
            line(start,start+longitudinal*.87,1,[int(min(j*1.21,255)) for j in tone])
        root = np.array([side*.5,side*.98])
        peak = np.array([side*rng.uniform(.4,.6),side*.19])
        line(root,peak,3,[96,95,45])
        for j in range(8):
            f = j/9
            k = (1 if (j+idx)%2 else -1)
            q = root+(peak-root)*(f*.96+.04)
            goal = q+np.array([k*rng.uniform(67,128)*(1.-.25*f),-rng.uniform(45,83)])
            line(q,goal,2,[104,117,56])
            for m in range(5):
                p = q+(goal-q)*(m+1)/5
                angle = k*(.48 if m%2==0 else 1.76)+rng.uniform(-.36,.34)
                length = rng.uniform(43,69)
                leaf(p,angle,length, length*rng.uniform(.23,.37))
        for i in range(6):
            leaf(peak,(i-2.5)*.61,rng.uniform(40,69),17)
        im[:5] = im[-5:] = im[:,:5] = im[:,-5:] = 0
        # Bleed colours into the transparent gutter for trilinear filtering.
        colors = im[:,:,:3].copy()
        bleed = cv2.dilate(colors,np.ones((7,7),np.uint8))
        colors[im[:,:,3]<50] = bleed[im[:,:,3]<50]
        im[:,:,:3] = colors
        y,x = divmod(idx,2)
        atlas[y*side:(y+1)*side,x*side:(x+1)*side] = im
    return atlas


def prepare(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    for k,name in enumerate(VARIANTS):
        p,parent,r,tip = skeleton(name,11317+k)
        data = dict(p=p,parent=parent,radius=r,tip=tip)
        for i,threshold in enumerate((.0,.0022,.0062)):
            data[f"curve{i}"],data[f"counts{i}"] = limbs(p,parent,r,threshold)
        np.savez(folder/f"{name}-growth.npz", **data)


def _crown_profile(vertices,normals,profile):
    """Lift the scaffold and foliage together, retaining trunk base and crown top."""
    if not profile:
        return vertices,normals
    xyz=vertices.copy()
    normal=normals.copy()
    z=xyz[:,2].copy()
    # Inferred branching profile for recently planted trees beside pavement.
    # No inventory coordinates, heights, crown widths or measured limbs change.
    knot=.183
    ratio=float(profile)
    below=(z>=0)&(z<knot)
    above=z>=knot
    xyz[below,2]=z[below]*ratio/knot
    xyz[above,2]=ratio+(z[above]-knot)*(1.-ratio)/(1.-knot)
    normal[below,2]*=knot/ratio
    normal[above,2]*=(1.-knot)/(1.-ratio)
    return xyz,unit(normal)


def canopy(model, growth, texture, lod, seed, profile=0.):
    rng = np.random.default_rng(seed+lod)
    p, parent = growth["p"],growth["parent"]
    tips = np.flatnonzero(growth["tip"])
    if lod==0:
        tips = np.repeat(tips,4)
    else:
        tips = rng.choice(tips,min(len(tips), (0,450,96)[lod]),replace=False)
    n = len(tips)
    bases = p[tips]
    shoot = unit(p[tips]-p[parent[tips]])
    tilt = rng.uniform(-.6,.14,(n,1))
    direction = unit(shoot*.57+unit(rng.normal(size=(n,3)))*.83 + UP*tilt)
    normal = unit(UP+unit(rng.normal(size=(n,3)))*.68)
    right = unit(np.cross(direction,normal))
    normal = unit(np.cross(right,direction))
    length = rng.uniform(.073,.124,(n,1)) * [1.,1.97,3.6][lod]
    span = length*rng.uniform(.72,1.08,(n,1))
    bases = bases-direction*length*(.27 if lod==0 else .47)
    tag = rng.integers(0,4,n)
    # A shallow V on the central vein catches the sun differently on each side.
    template = np.array([[0,0],[.5,0],[1,0],[0,1],[.5,1],[1,1]])
    verts = []
    for u,v in template:
        verts.append(bases+direction*length*(1.-v)+right*span*(u-.5)
                     +normal*(span*(.07 if u==.5 else -.012)))
    vtx = np.stack(verts,axis=1)
    # Far LOD cards cover several shoots. They must not hang substantially
    # lower than the lowest cluster in the high-detail crown.
    low=vtx[:,:,2].min(axis=1)
    vtx[:,:,2]+=np.maximum(.175-low,0.)[:,None]
    tri = np.array([[0,3,1],[1,3,4],[1,4,2],[2,4,5]]) + 6*np.arange(n)[:,None,None]
    uv = (template[None,:,:]*.992+.004+np.column_stack([tag%2,tag//2])[:,None,:])*.5
    shade = rng.uniform(.63,1.15,(n,1))*(.64+.52*bases[:,2,None])
    tint = np.clip(shade*[[.81,1.,.83]],0,1.)
    rgba = np.column_stack([np.rint(tint*255),np.full(n,255)])
    mat = model.material("Foliage",texture=texture,double=True,alpha=.49)
    xyz,normals=_crown_profile(vtx.reshape(-1,3),np.repeat(normal,6,axis=0),profile)
    model.primitive(xyz,tri.reshape(-1,3),mat,uv=uv.reshape(-1,2),
                    normal=normals,color=np.repeat(rgba,6,axis=0))


def compile_trees(folder, output, *, planted_families=None):
    table = {}
    for k,name in enumerate(VARIANTS):
        growth = np.load(Path(folder)/f"{name}-growth.npz")
        bark = np.load(Path(folder)/f"{name}-wood.npz")
        leaf = leaf_atlas(373+k,name)
        for suffix,profile in (("",0.),("-street",.41),("-young",.68)):
            variant=name+suffix
            if (planted_families is None and suffix) or (planted_families is not None and
                                                        variant not in planted_families):
                continue
            table[variant]=_levels(output,variant,k,profile,growth,bark,leaf)
    return table


def _levels(output,variant,k,profile,growth,bark,leaf):
        rows=[]
        for lod in range(3):
            model = Mesh()
            mat = model.material("Bark",colour("847663"),.82,0.,double=True)
            xyz,normal=_crown_profile(bark[f"v{lod}"],bark[f"n{lod}"],profile)
            model.primitive(xyz,bark[f"t{lod}"],mat,normal=normal)
            sampler = model.bin.texture("Leaf clusters",leaf if lod==0 else cv2.resize(
                leaf,(384,384) if lod==1 else (256,256),interpolation=cv2.INTER_AREA))
            canopy(model,growth,sampler,lod,474+k,profile)
            key = f"trees/{variant}-{lod}.glb"
            rows.append(model.write(output,key,"vegetation",species=variant,tier=lod))
        return rows


def planted(site, origin, field, road, *, radius=52.):
    """Source ids and measurements remain inspectable beside each instance."""
    public = site.features("trees")
    inventory = site.features("habitat")
    habitat = {f["properties"]["baumnummer"]:f for f in inventory}
    pt = np.array([f["geometry"]["coordinates"][:2]for f in public])
    registered = cKDTree(pt)
    envelope = site.streetscape(radius) if hasattr(site,"streetscape") else site.region.buffer(radius)
    if hasattr(site, "forecourt"):
        envelope=envelope.union(shapely.union_all(site.forecourt))
    shapely.prepare(envelope)
    footprint = road.local(site.land("av",0,1,2,3,4,5,6,7)).buffer(.2)
    public_way = road.road.buffer(.24)
    streetside = road.road.buffer(4.)
    for g in [footprint, public_way,streetside]:
        shapely.prepare(g)
    records, excluded = [], []
    seen = set()
    for f in [*public,*inventory]:
        props = f["properties"]
        name = str(props["baumnummer"])
        older = "hoehe" in props
        if older and name.startswith("BK_"):
            continue
        xy = np.asarray(f["geometry"]["coordinates"][:2])
        if not shapely.intersects_xy(envelope,*xy):
            continue
        if older and registered.query(xy)[0] < 2.1:
            excluded.append((f["id"],"nearer_municipal_tree"))
            continue
        local = xy-origin[:2]
        if shapely.intersects_xy(public_way,*local):
            excluded.append((f["id"],"overlaps_carriageway"))
            continue
        if shapely.intersects_xy(footprint,*local):
            excluded.append((f["id"],"overlaps_building"))
            continue
        if tuple(xy.round(1)) in seen:
            excluded.append((f["id"],"duplicate_location"))
            continue
        seen.add(tuple(xy.round(1)))
        older_record = habitat.get("BK_"+name,{}).get("properties",{}) if not older else props
        inventory_h = float(older_record.get("hoehe") or 0.)
        diameter = float(props.get("kronendurchmesser") or 0.)
        genus = props.get("baumgattunglat") or (props.get("baumart_lat") or "unbekannt").split(" ")[0]
        family = {"Aesculus":"chestnut", "Platanus":"plane", "Populus":"upright",
                  "Tilia":"lime","Acer":"maple","Quercus":"beech"}.get(genus,"beech")
        oid = int(props["objectid"])
        rng = np.random.default_rng(oid+2000000*int(older))
        if genus=="unbekannt":
            family = str(rng.choice(["plane","beech","maple","lime"]))
        z = float(field.land(local))
        top = float(field.crowns(local)) - z
        h = inventory_h
        if 2. < top < 46. and (h<=0. or abs(h-top)<max(h*.5,4.0)):
            h = .68*top+.32*h if h>0 else top
        if h <= 0:
            h = max(2.,diameter*1.37)
        if diameter>0:
            h = min(h,diameter*2.65+3.1)
        h = float(np.clip(h,1.5,39.))
        width = diameter if diameter else h*rng.uniform(.42,.72)
        width = float(np.clip(width,.19*h,1.1*h))
        if family=="upright":
            width = min(h*.47,width)
        ratio = rng.uniform(.86,1.02)
        if h<11.5 and shapely.intersects_xy(streetside,*local):
            family+="-young" if h<5.5 else "-street"
        records.append(dict(id=f["id"],species=genus, family=family,
            base_m=[*local.round(3),round(z,3)],scale_m=[round(width,2),round(width*ratio,2),round(h,2)],
            angle_rad=round(float(rng.uniform(-np.pi,np.pi)),3),
            inventory_height_m=inventory_h or None, crown_diameter_m=diameter or None,
            top_return_relative_m=round(top,2) if np.isfinite(top) else None,
            position_method=props.get("genauigkeit")))
    return dict(schema="roadworld.avenues.v1", records=records, excluded=excluded)


def topiary(builder, centre, span, rng, count=740):
    """Tapered shoots for clipped trees and ornamental borders in planters."""
    axis = unit(rng.normal(size=(count,3)))
    tilt = rng.uniform(.66,1.,size=(count,1))
    branch = centre+axis*span*tilt
    outward = unit(axis+rng.normal(0.,.54,size=axis.shape))
    right = unit(np.cross(outward,unit(UP+rng.normal(0.,.49,size=axis.shape))))
    normal = unit(np.cross(right,outward))
    width = rng.uniform(.237,.469,(count,1))*min(span)
    length = width*rng.uniform(.73,1.18,(count,1))
    shape=np.array([[0,0],[1,0],[1,1],[0,1]])
    pos=np.stack([branch+outward*length*(.58-v)+right*width*(u-.5)
                  for u,v in shape],axis=1)
    k = rng.integers(0,4,count)
    uv = (shape[None,:,:]*.992+.004+np.column_stack([k%2,k//2])[:,None,:])*.5
    light = rng.uniform(.49,1.17,(count,1))*(.72+.32*axis[:,2,None])
    rgb = np.clip(np.rint(light*[[221.,246.,171.]]),1.,255.)
    rgba = np.column_stack([rgb,np.full(count,255)])
    builder.sprays.append((pos.reshape(-1,3),uv.reshape(-1,2),
                           np.repeat(rgba,4,axis=0),np.repeat(normal,4,axis=0)))


def add_sprays(model, items):
    """A single atlas and draw call per streamed block."""
    p,uv,c,n=map(np.concatenate,zip(*items))
    tri=np.array([[0,3,1],[1,3,2]])+4*np.arange(len(p)//4)[:,None,None]
    texture=model.bin.texture("Planted shoots",leaf_atlas(1579,"beech"))
    mat=model.material("Foliage",texture=texture,double=True,alpha=.49)
    model.primitive(p,tri.reshape(-1,3),mat,uv=uv,color=c,normal=n)
