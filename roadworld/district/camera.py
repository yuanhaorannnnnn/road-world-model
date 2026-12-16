"""Headless metric camera. Each view is computed from the requested pose.

Lighting is an approximation, separate from browser PBR and Cycles. The
z-buffer represents visible simulated triangles including the authored
layers. It is neither sensor ground truth nor the vehicle's support query.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from io import BytesIO
import math
from threading import current_thread

import numpy as np
from numba import njit
from PIL import Image

from ..camera import _rigid_transform
from ..render_worker import allow_parallel, helper
from ..protocol import CameraFrame
from ..scenery.raster import blockers
from . import filaments, raster
from .geometry import primitives, distance
from .lod import DISTRICT, MODEL_CULL, PHOTO_CULL, SURVEY, driving_cut, tree_tiers
from .sampling import mipmap
from .package import Catalogue, INDEX


@dataclass
class Batch:
    label: str
    xyzuv: np.ndarray
    faces: np.ndarray
    shade: np.ndarray
    mode: int
    image: np.ndarray
    wires: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    weather: np.ndarray | None = None
    fade: float = 1.


WHITE=np.full((1,1,4),255,np.uint8)
TILED={"Asphalt":("asphalt_diff",7.3,(.91,.94,1.072)),
       "Ballast":("ballast_diff",1.87,(1.13,1.12,1.13)),
       "Shingle":("ballast_diff",1.87,(1.17,1.15,1.13)),
       "Grass":("grass_diff",3.7,(.781,1.16,1.33)),
       "Timber":("wood_diff",1.8,(.93,.92,.86))}


def _decode(data):
    with Image.open(BytesIO(data))as img:
        if max(img.size)>4096 or img.format not in ("JPEG","PNG"):
            raise ValueError("Unexpected district texture")
        return np.asarray(img.convert("RGBA")).copy()


def _pack(part, sun, textures):
    pbr=part.material["pbrMetallicRoughness"]
    name=part.label
    is_photo=name in ("Capture","WaterCapture","Transient","Backdrop","Aerial")
    is_leaf=name=="Foliage"
    uv=part.uv
    verts=np.zeros((len(part.xyz),5),"<f4")
    verts[:,:3]=part.xyz
    tint=np.asarray(pbr["baseColorFactor"][:3],np.float32)
    base=np.broadcast_to(tint,(len(verts),3)).copy()
    if part.colors is not None:
        base*=part.colors[:,:3].astype(np.float32)/255.
    base=np.power(np.clip(base,0.,1.),1./2.2)
    mode=raster.FLAT
    image=WHITE
    if part.photo is not None:
        image=_decode(part.photo)
        mode=raster.LEAVES if is_leaf else raster.AERIAL if is_photo else raster.PHOTO
        verts[:,3:]=uv
    elif name in TILED:
        mode=raster.ROAD if name=="Asphalt" and "worn_diff" in textures else raster.WRAP
        texture,repeat,mul=TILED[name]
        image=textures[texture]
        verts[:,3:]=part.xyz[:,:2]/repeat
        if name=="Timber":
            verts[:,4]+=part.xyz[:,2]/repeat
        base[:]=mul
    else:
        if name in ("Glass","Ripple"):
            mode=raster.GLASS
        if name=="Water":
            mode=raster.WATER
        if name in ("Sidewalk","Paving","Gravel"):
            mode=raster.PAVEMENT
            base*=.861
        base*=255.
    if part.normal is not None and not is_photo:
        if is_leaf:
            light=.838+.187*np.clip(part.xyz[:,2],0.,1.)
        elif name=="Bark":
            light=np.full(len(base),.83)
        else:
            direct=np.einsum("ij,j->i",part.normal,sun,optimize=False)
            light=np.clip(.791+.42*np.maximum(0.,direct)+.115*part.normal[:,2],.5,1.16)
            if name in ("Facade","Roof","Margin"):
                light=.86+.196*np.maximum(direct,0.)
        base*=light[:,None]
    faces = part.indices.astype("<i4")
    wires = None
    if name in ("Metal", "Iron", "Conductor", "Span") and mode == raster.FLAT:
        use = filaments.slender(verts, faces)
        if use.any():
            which,tri = np.unique(faces[use].ravel(),return_inverse=True)
            wires = verts[which], tri.astype("<i4").reshape(-1,3), base[which]
            faces = faces[~use]
    return Batch(name, verts, faces, base, mode, image, wires, textures.get("worn_diff") if mode==raster.ROAD else None)


def _frustum(eye,k,width,height):
    q=np.array([[k[0,0],0,k[0,2]],[0,k[1,1],k[1,2]],
                [-k[0,0],0,width-k[0,2]],[0,-k[1,1],height-k[1,2]],[0,0,1.]])
    return np.einsum("ik,jk->ij",q,eye[:3,:3],optimize=False)


def _visible(boxes,eye,planes,radius):
    """Conservative AABB rejection before decoding any payload."""
    a,b=boxes[:,0],boxes[:,1]
    centre=(a+b)*.5-eye
    bound=(b-a)*.5+.01
    signed=np.einsum("ij,kj->ik",centre,planes,optimize=False)
    r=np.einsum("ij,kj->ik",bound,np.abs(planes),optimize=False)
    dxy=np.maximum(np.abs(centre[:,:2])-bound[:,:2],0.)
    return np.flatnonzero(((signed+r)>=0.).all(axis=1)&((dxy*dxy).sum(1)<=radius*radius))


def _aligned_tree(record):
    angle=record["angle_rad"]
    x,y,z=record["base_m"]
    a,b,c=record["scale_m"]
    u,v=math.cos(angle),math.sin(angle)
    return np.array([[a*u,-b*v,0.,x],[a*v,b*u,0.,y],[0.,0.,c,z],[0.,0.,0.,1.]])


def _instance(verts,matrix):
    v=verts.copy()
    v[:,:3]=np.einsum("ij,kj->ik",verts[:,:3],matrix[:3,:3],optimize=False)+matrix[:3,3]
    return v


# The software camera has only the calibrated centre sample. Its thresholds
# are sample 0 of surface.frag, including the strict comparison on a tie.
_BAYER = np.array([[0,8,2,10], [12,4,14,6], [3,11,1,9], [15,7,13,5]])


@njit(cache=True)
def _threshold(x, y, phase):
    b = _BAYER[y & 3, x & 3] ^ phase
    return (4 * b + (b & 3) + .5) / 64.


def _tree_mask(v, pose, k, z, fade):
    """Protect unowned samples in the projected tree rectangle during paint."""
    view = (v[:, :3] - pose[:3, 3]) @ pose[:3, :3]
    h, w = z.shape
    x, y = 0, 0
    if np.all(view[:, 2] > .109):
        uv = view[:, :2] / view[:, 2:] * k.diagonal()[:2] + k[:2, 2]
        x, y = np.maximum(np.floor(uv.min(0)).astype(int) - 1, 0)
        w, h = np.maximum(np.ceil(uv.max(0)).astype(int) + 1, 0)
    rect = z[y:h, x:w]
    ranks = _BAYER[np.arange(y, y + rect.shape[0])[:, None] & 3,
                   np.arange(x, x + rect.shape[1]) & 3]
    protect = ((4 * ranks + (ranks & 3) + .5) < abs(fade) * 64.) == (fade < 0)
    saved = rect[protect]
    rect[protect] = np.inf
    return rect, protect, saved


@njit(cache=True)
def _opacity(radius, band):
    t = min(1., max(0., (radius - band[0]) / (band[1] - band[0])))
    return 1. - t * t * (3. - 2. * t)


@njit(cache=True, inline="always")
def _horizontal_ray(x, y, pose, k):
    u = (x + .5 - k[0,2]) / k[0,0]
    v = (y + .5 - k[1,2]) / k[1,1]
    dx = u * pose[0,0] + v * pose[0,1] + pose[0,2]
    dy = u * pose[1,0] + v * pose[1,1] + pose[1,2]
    return math.sqrt(dx * dx + dy * dy)


@njit(cache=True, nogil=True)
def _wire_limits(z, pose, k):
    # Invert smoothstep once per Bayer cell. Filaments compare against this
    # scratch depth only after finish() has already exported metric depth.
    for i in range(4):
        for j in range(4):
            t = .5 - math.sin(math.asin(2. * _threshold(i,j,0) - 1.) / 3.)
            radius = DISTRICT[0] + t * (DISTRICT[1] - DISTRICT[0])
            for y in range(j, z.shape[0], 4):
                for x in range(i, z.shape[1], 4):
                    z[y,x] = max(z[y,x], _horizontal_ray(x,y,pose,k) / radius)


@njit(cache=True, nogil=True)
def _cut(z, capture, backdrop, pose, k):
    """Filter reciprocal depths before merging, never interpolate optical Z."""
    for y in range(z.shape[0]):
        for x in range(z.shape[1]):
            ray = _horizontal_ray(x,y,pose,k)
            rank = _threshold(x, y, 0)
            outer = _threshold(x, y, 5)
            d = ray / z[y,x] if z[y,x] > 0 else math.inf
            if rank >= _opacity(d, DISTRICT):
                z[y,x] = 0.
            if capture[y,x] > 0:
                r = ray / capture[y,x]
                shared = DISTRICT[0] < d and outer < _opacity(d, (DISTRICT[1], MODEL_CULL))
                if (r <= DISTRICT[0] or outer >= _opacity(r, SURVEY) or
                        (r < DISTRICT[1] and rank < _opacity(d if shared else r, DISTRICT))):
                    capture[y,x] = 0.
            if backdrop[y,x] > 0 and outer >= _opacity(ray / backdrop[y,x], SURVEY):
                backdrop[y,x] = 0.


def _pass(objects, h, w, pose, k):
    z = np.zeros((h,w), np.float32)
    rgb = np.zeros((h,w,3), np.float32)
    surface = np.zeros((h,w), np.uint8)
    for v, part in objects:
        other = part.weather if part.mode==raster.ROAD else WHITE
        fade = getattr(part, "fade", 1.)
        if fade != 1.:
            rect, protect, saved = _tree_mask(v, pose, k, z, fade)
        raster.paint(v, part.faces, part.shade, part.mode, part.image, pose, k, z, rgb, surface, other)
        if fade != 1.:
            rect[protect] = saved
    return z, rgb, surface


def _rasterize(objects, h, w, pose, k):
    # Both queues respect asset order. Only contiguous runs can be combined
    # without keeping a full per-pixel winner ID. Compare in stored precision.
    if (not allow_parallel() or current_thread().name.startswith("camera-cpu")
            or len(objects)<6 or h*w>2800000):
        return _pass(objects,h,w,pose,k)
    weights = [len(part.faces) + .28*len(v) for v, part in objects]
    cut = max(1, min(len(objects)-1, int(np.searchsorted(np.cumsum(weights), .44*sum(weights)))+1))
    far = helper.submit(_pass, objects[cut:], h, w, pose, k)
    try:
        first = _pass(objects[:cut], h, w, pose, k)
    finally:
        second = far.result()
    raster.merge(*first, *second)
    return first


class Camera:
    """A size-bounded, per-camera cache. Callers serialize access as for 3DGS."""
    def __init__(self, catalogue, calibration, *, budget=370*1024**2, task=False):
        self.catalogue=catalogue
        self.width=int(calibration["width"])
        self.height=int(calibration["height"])
        self.K=np.asarray(calibration["K"],float)
        self.ego_from_camera=_rigid_transform(calibration["ego_from_camera"],"ego_from_camera")
        if (not 0<self.width<=4096 or not 0<self.height<=4096
                or self.K.shape!=(3,3) or not np.isfinite(self.K).all()
                or min(self.K[0,0],self.K[1,1])<=0. or not np.allclose(self.K[2],[0,0,1.])
                or self.K[1,0] or self.K[0,1]):
            raise ValueError("Bad district calibration")
        self.cache=OrderedDict()
        self.capacity=budget
        self.cache_bytes=0
        self.renders=0
        self.misses=0
        doc=catalogue.doc
        az=math.radians(doc["light"]["azimuth_from_east_deg"])
        elev=math.radians(doc["light"]["altitude_deg"])
        self.sun=np.array([math.cos(az)*math.cos(elev),math.sin(az)*math.cos(elev),math.sin(elev)])
        if self.sun[2]<.1:
            raise ValueError("Illumination must be above the horizon")
        self.materials={}
        if not task:
            self.materials["dome"]=_decode(catalogue.read(doc["textures"]["dome"]))
            for key in ("asphalt_diff","grass_diff","wood_diff","worn_diff","ballast_diff"):
                if key in doc["textures"]:
                    self.materials[key]=mipmap(_decode(catalogue.read(doc["textures"][key])))
        self.models=[row for kind,rows in doc["layers"].items() if kind!="relief" for row in rows]
        self.boxes=np.array([r["bounds"] for r in self.models],float)
        self.lake=next(iter(doc["layers"].get("water", [])), None)
        self.photos=list(driving_cut(doc["survey"]))
        self.photo_boxes=np.asarray([r["bounds"] for r in self.photos],float).reshape(-1,2,3)
        self.instances=doc["instances"]
        self.transforms=[_aligned_tree(t)for t in self.instances]
        self.canopy=np.array([t["base_m"]for t in self.instances],float).reshape(-1,3)
        size=np.array([t["scale_m"]for t in self.instances],float).reshape(-1,3)
        ext=np.column_stack([np.maximum(size[:,0],size[:,1])]*2+[size[:,2]])
        self.forest=np.stack([self.canopy-ext*[.78,.78,.07],self.canopy+ext*[.78,.78,1.18]],axis=1)
        self.shadows=OrderedDict()

    def _mesh(self,row):
        key=row["key"]
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key][0]
        self.misses+=1
        # A thin transparent pane must not occlude the entire world in a
        # first-surface opaque depth pass. Its solid surround remains.
        batches=[_pack(p,self.sun,self.materials)
                 for p in primitives(self.catalogue.read(row)) if p.label!="Glazing"]
        cost=sum(sum(a.nbytes for a in (p.xyzuv,p.shade,p.faces,*(p.wires or ())))+
                 (p.image.nbytes if p.mode in (raster.PHOTO,raster.AERIAL,raster.LEAVES) else 0)
                 for p in batches)
        while self.cache and self.cache_bytes+cost>self.capacity:
            _,(_,old)=self.cache.popitem(last=False)
            self.cache_bytes-=old
        if cost<=self.capacity:
            self.cache[key]=batches,cost
            self.cache_bytes+=cost
        return batches

    def _potential(self,pose,*,margin=0.):
        eye=pose[:3,3]
        doc=self.catalogue.doc
        k=self.K
        if margin:
            # A conservative view for prefetch only. The actual optical
            # frustum always uses the original calibration and exact cut.
            k=k.copy()
            k[0,0]/=1.+margin
            k[1,1]/=1.+margin
        planes=_frustum(pose,k,self.width,self.height)
        visible=_visible(self.boxes,eye,planes,MODEL_CULL)
        queue=[]
        for i in visible:
            row=self.models[i]
            queue.append((distance(row["bounds"],eye),row,None,1.))
        trees=_visible(self.forest,eye,planes,MODEL_CULL)
        if len(trees):
            d=np.linalg.norm(self.canopy[trees,:2]-eye[:2],axis=1)
            for idx,dist in zip(trees,d):
                levels=doc["trees"][self.instances[idx]["family"]]
                for tier,fade in tree_tiers(dist):
                    queue.append((float(dist),levels[tier],self.transforms[idx],fade))
        for i in _visible(self.photo_boxes,eye,planes,PHOTO_CULL):
            row=self.photos[i]
            queue.append((distance(row["bounds"],eye),row,None,1.))
        return sorted(queue,key=lambda item:item[0])

    def _shadow(self,eye):
        # Quantise by geography, never time or motion direction. Returning to
        # a camera after evictions produces the same mask and same frame.
        # Single-map software reference, snapped in whole texels too.
        steps=1504
        scale=steps/384.
        centre=tuple(np.rint(eye[:2]*scale/16.)*16./scale)
        if centre in self.shadows:
            self.shadows.move_to_end(centre)
            return self.shadows[centre]
        key=np.array([-self.sun[0]/self.sun[2],-self.sun[1]/self.sun[2],scale,
                      steps*.5-centre[0]*scale,steps*.5-centre[1]*scale])
        vertices=[]
        indices=[]
        start=0
        def push(p,matrix=None):
            nonlocal start
            v=p.xyzuv if matrix is None else _instance(p.xyzuv,matrix)
            vertices.append(v[:,:3])
            indices.append(p.faces+start)
            start+=len(v)
        for row in self.catalogue.doc["layers"].get("buildings",[]):
            if distance(row["bounds"],centre)>300.:
                continue
            for p in self._mesh(row):
                if p.label not in ("Metal","Glass","Trim"):
                    push(p)
        near=np.flatnonzero(np.sum((self.canopy[:,:2]-centre)**2,axis=1)<300.**2)
        for i in near:
            row=self.catalogue.doc["trees"][self.instances[i]["family"]][2]
            for p in self._mesh(row):
                push(p,self.transforms[i])
        if start:
            z=blockers(np.concatenate(vertices),np.concatenate(indices),None,key,steps)
        else:
            z=np.full((1,1),-100.,np.float32)
        self.shadows[centre]=(key,z)
        if len(self.shadows)>3:
            self.shadows.popitem(last=False)
        return key,z

    def draw(self,ego_pose,sample_time_s,*,world_from_camera=None):
        pose=ego_pose@self.ego_from_camera if world_from_camera is None else world_from_camera
        pose=np.ascontiguousarray(_rigid_transform(pose,"world_from_camera"))
        if np.max(np.abs(pose[:3,3]))>1.e6:
            raise ValueError("District view outside local coordinate frame")
        h,w=self.height,self.width
        groups, photos, background, lake = [], [], [], []
        wires=[]
        light,shadows=self._shadow(pose[:3,3])
        for _,row,transform,fade in self._potential(pose):
            for part in self._mesh(row):
                if part.label in ("WaterCapture","Transient"):
                    continue
                v=part.xyzuv if transform is None else _instance(part.xyzuv,transform)
                if len(part.faces):
                    if part.label in ("Capture", "Aerial"):
                        # Fully hidden foreground must not win the CPU
                        # photo z-buffer over a more distant capture.
                        delta = v[:, :2] - pose[:2,3]
                        outside = np.sum(delta * delta, axis=1) > DISTRICT[0]**2
                        if outside.any():
                            faces = part.faces[outside[part.faces].any(axis=1)]
                            photos.append((v, replace(part,faces=faces)))
                    elif part.label == "Backdrop":
                        background.append((v,part))
                    elif row is self.lake:
                        lake.append((v,part))
                    else:
                        groups.append((v,part if fade == 1. else replace(part,fade=fade)))
                if part.wires:
                    xyz,indices,shade=part.wires
                    if transform is not None:
                        xyz=_instance(xyz,transform)
                    wires.append((xyz,indices,shade))
        z,rgb,surface=_rasterize(groups,h,w,pose,self.K)
        capture=_rasterize(photos,h,w,pose,self.K)
        backdrop=_rasterize(background,h,w,pose,self.K)
        _cut(z,capture[0],backdrop[0],pose,self.K)
        raster.merge(z,rgb,surface,*capture)
        raster.merge(z,rgb,surface,*backdrop)
        del capture,backdrop
        if lake:
            raster.merge(z,rgb,surface,*_pass(lake,h,w,pose,self.K))
        out,depth=raster.finish(z,rgb,surface,self.materials["dome"],shadows,light,pose,self.K)
        if wires:
            _wire_limits(z,pose,self.K)
            surface.fill(0)
            ink=np.zeros((h,w,4),np.float32)
            for vertices,indices,shade in wires:
                raster.paint(vertices,indices,shade,raster.FILAMENT,WHITE,pose,self.K,z,ink,surface,WHITE)
            filaments.resolve(ink,surface,out,depth)
        self.renders+=1
        return CameraFrame(out,depth,np.isfinite(depth).astype(np.float32),pose,sample_time_s)


def open_camera(package,manifest,config,*,checkpoint=None,task=False):
    if checkpoint is not None:
        raise ValueError("A district camera consumes geometry, not a checkpoint")
    view=Camera(Catalogue(package,manifest),config,task=task)
    return view,dict(backend="roadworld.district.cpu.v2",asset_format="district",
                     asset_sha256=manifest["derived_sha256"][INDEX],
                     coverage="Simulated district optical depth; not a measured forward capture.")
