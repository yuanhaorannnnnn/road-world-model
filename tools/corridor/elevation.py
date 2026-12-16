"""Visual elevation fields. None of these inferred values enter physics."""
from __future__ import annotations

from pathlib import Path
from functools import cached_property

import numpy as np
from scipy import ndimage as ndi


def _cells(a, start, step, shape):
    x = np.rint((a["x"]-start[0])/step).astype(np.int32)
    y = np.rint((a["y"]-start[1])/step).astype(np.int32)
    return np.ravel_multi_index((y,x), shape)


def _collect(files, start, step, shape):
    z = np.zeros(shape, "f4")
    top = np.full(shape, -np.inf, "f4")
    count = np.zeros(shape, "u2")
    water = []
    for k in files:
        points = np.load(k,mmap_mode="r")
        for i in range(0,len(points),1_000_000):
            block = points[i:i+1_000_000]
            for code in (2,3,9):
                take = block[block["class"]==code]
                if not len(take):
                    continue
                if code == 9:
                    water.append(take["z"][::100].copy())
                    continue
                flat = _cells(take, start, step, shape)
                if code == 2:
                    np.add.at(z.ravel(),flat,take["z"])
                    np.add.at(count.ravel(),flat,1)
                else:
                    np.maximum.at(top.ravel(),flat,take["z"])
    return z, count, top, np.concatenate(water)


def _fill(values, measured, *, radius=None):
    nearest = ndi.distance_transform_edt(~measured,return_distances=False,return_indices=True)
    data = values[tuple(nearest)]
    if radius is not None:
        for i in range(0,len(data),512):
            stop = min(i+512,len(data))
            target = np.ogrid[i:stop,0:data.shape[1]]
            d = sum((a-b)**2 for a,b in zip(nearest[:,i:stop],target))
            data[i:stop][d>radius**2] = np.nan
    return data


class Elevation:
    def __init__(self, folder):
        root = Path(folder)
        info = np.load(root/"frame.npz")
        self.start = info["start"]
        self.step = float(info["step"])
        self.sea = float(info["sea"])
        for field in ("dtm", "pavement", "canopy"):
            setattr(self,field,np.load(root/f"{field}.npy",mmap_mode="r"))

    def _read(self, grid, xy, order=1, *, output=None):
        xy = np.asarray(xy, dtype=np.float64)
        coords = ((xy.reshape(-1,2) - self.start) / self.step).T[::-1]
        return ndi.map_coordinates(grid,coords,order=order,output=output,mode="constant",
                                   cval=np.nan).reshape(xy.shape[:-1])

    def land(self, xy):
        return self._read(self.dtm,xy)

    def road(self, xy):
        z = self._read(self.pavement,xy)
        return np.where(np.isfinite(z),z,self.land(xy))

    @cached_property
    def _rim(self):
        # A road extrapolation extends the measured contact samples by 6 m.
        # Compute the distance to its *outer* rim in pixel units. Chessboard
        # distance is conservative for a square bilinear stencil.
        steps = ndi.distance_transform_cdt(np.isfinite(self.pavement), metric="chessboard")
        return np.clip(steps,0,255).astype(np.uint8)

    def finish(self, xy):
        """Blend the outermost inferred road into the terrain at its edge."""
        centre = self._read(self.pavement,xy)
        natural = self.land(xy)
        # A radius of two grid diagonals protects interpolation close to
        # measured points. Do not blend an elevated surface through the deck.
        depth = self._read(self._rim,xy,order=1,output=np.float32)
        t = np.clip((depth - 1.47) / max(1., (6. / self.step - 4.) / np.sqrt(2.)),0.,1.)
        t = np.where(abs(centre-natural)>1.4,1.,t*t*(3.-2.*t))
        delta = np.where(np.isfinite(centre),centre-natural,0.)
        return np.where(t>=1.,np.where(np.isfinite(centre),centre,natural),natural+t*delta)

    def crowns(self, xy):
        return self._read(self.canopy,xy,order=0)

    @classmethod
    def build(cls, files, region, origin, contact, output, *, radius=146, step=.625):
        folder = Path(output)
        folder.mkdir(parents=True,exist_ok=True)
        extent = np.asarray(region.bounds).reshape(2,2)-origin[:2]
        start = np.floor((extent[0]-radius)/step)*step
        shape = tuple((np.ceil((extent[1]+radius-start)/step).astype(int)+1)[::-1])
        z, count, trees, water = _collect(files, start, step, shape)
        sea = float(np.median(water))
        measured = count>0
        z /= np.maximum(count,1)
        del count
        # Near-vertical artefacts or pits will be flagged by the separate
        # support builder. This field is only for surroundings and vegetation.
        est = _fill(z,measured)
        del z, measured
        smoothed = ndi.gaussian_filter(est, 2.1, truncate=2.5)
        spikes = abs(smoothed-est)>1.4
        est[spikes] = smoothed[spikes]
        dtm = ndi.gaussian_filter(est, .85)
        del est, smoothed, spikes
        np.save(folder/"land-raw.npy",dtm)
        tops = ndi.maximum_filter(trees, size=5)
        del trees
        np.save(folder/"canopy.npy",tops)
        del tops
        with np.load(Path(contact)/"contact_mesh.npz") as m:
            points = m["vertices"]
        flat = np.ravel_multi_index(tuple(np.rint((points[:,:2]-start)/step).astype(np.int32).T[::-1]),shape)
        # Query a smooth visual extension at the kerb. Each road vertex itself
        # remains on the measured contact mesh for rendered support overlays.
        zx = np.zeros(shape,np.float32)
        count = np.zeros(shape,np.uint8)
        np.add.at(zx.ravel(),flat,points[:,2])
        np.add.at(count.ravel(),flat,1)
        zx /= np.maximum(count,1)
        measured = count>0
        del count
        h = _fill(zx,measured,radius=6/step)
        h[measured] = zx[measured]
        del zx
        dist = ndi.distance_transform_edt(~measured).astype(np.float32)*step
        weight = np.clip((2.9-dist)/2.4,0,1)
        # Keep separated levels (notably deck above water) separate.
        weight *= np.isfinite(h) & (abs(h-dtm)<1.4)
        dtm += np.nan_to_num(h-dtm)*weight
        np.save(folder/"dtm.npy",dtm)
        np.save(folder/"pavement.npy",h)
        np.savez(folder/"frame.npz",start=start,step=step,sea=sea)
        return cls(folder)
