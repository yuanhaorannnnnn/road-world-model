"""Extract grouped yellow crossing stripes from a georeferenced orthophoto."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np
import shapely
from scipy.spatial import cKDTree


@dataclass
class Bar:
    centre: np.ndarray
    tangent: np.ndarray
    length: float
    width: float
    solidity: float

    def endpoints(self):
        half = self.tangent*(.5*self.length)
        return np.stack([self.centre-half, self.centre+half])


def yellow(rgb):
    r,g,b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    return ((np.minimum(r,g)-b > np.maximum(13,g*.2)) & (r>51) &
            (g>49) & (2*abs(r-g)<r*.5))


def extract(rgb, origin, scale):
    keep = yellow(rgb)
    clean = keep.astype(np.uint8)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for points in contours:
        if len(points) < 4:
            continue
        area = cv2.contourArea(points)
        if not .22 < area*scale**2 < 5.5:
            continue
        corners = cv2.boxPoints(cv2.minAreaRect(points)).astype(np.float64)
        edges = corners[[1,2]]-corners[[0,1]]
        size = np.linalg.norm(edges,axis=1)
        if size.min()<=0:
            continue
        idx = int(size.argmax())
        length, width = (size[idx]+1)*scale, (size[1-idx]+1)*scale
        compactness = area/size.prod()
        if (1.55 <= length <= 7.4 and .23 < width < .92 and length>width*3.5 and compactness>.49):
            centre = origin+corners.mean(axis=0)*scale
            tangent = edges[idx]/size[idx]
            yield Bar(centre,tangent,length,width,compactness)


def find_groups(bars):
    if not bars:
        return []
    xy = np.array([b.centre for b in bars])
    directions = np.array([b.tangent for b in bars])
    tree = cKDTree(xy)
    adjacent = [set()for b in bars]
    for i,j in tree.query_pairs(3.6):
        dot = abs(directions[i]@directions[j])
        if dot < .978:
            continue
        d = xy[j]-xy[i]
        u = directions[i]@d
        v = abs(directions[i][0]*d[1]-directions[i][1]*d[0])
        if .56 < v < 3.3 and abs(u)<max(1.16,v*.55):
            adjacent[i].add(j)
            adjacent[j].add(i)
    used = set()
    groups = []
    for i in range(len(bars)):
        if i in used or not adjacent[i]:
            continue
        group, pending = set(), {i}
        while pending:
            k = pending.pop()
            group.add(k)
            pending.update(adjacent[k]-group)
        used.update(group)
        if len(group)<3:
            continue
        indices = sorted(group)
        orientation = directions[indices]
        major = np.mean(np.where((orientation @ orientation[0])[:,None]<0,-orientation,orientation),axis=0)
        major /= np.linalg.norm(major)
        minor = np.array([-major[1],major[0]])
        proj = xy[indices]@minor
        order = np.argsort(proj)
        idx = np.array(indices)[order]
        distances = np.diff(proj[order])
        split = distances/np.maximum(1.,np.round(distances/.96))
        stride = np.median(split)
        if not .74 < stride < 1.20:
            continue
        segments = []
        target = float(np.median([bars[k].length for k in indices]))
        level = float(np.median(xy[indices]@major))
        for k, key in enumerate(idx):
            offset = xy[key] @ minor
            centre = offset*minor + (.75*level + .25*(xy[key]@major))*major
            length = .8*target + .2*bars[key].length
            bar = Bar(centre,major,length,.49*stride,bars[key].solidity)
            segments.append((bar, True))
            if k==len(idx)-1:
                continue
            count = int(np.rint(distances[k]/stride))
            for n in range(1, count):
                c = (offset + n*distances[k]/count)*minor + level*major
                segments.append((Bar(c,major,target,.49*stride,0.),False))
        groups.append(segments)
    return groups


def crossings(site, max_distance=33.):
    """Scan overlapping squares once. Retain a bar in its centre's block only."""
    area = site.region.buffer(max_distance)
    shapely.prepare(area)
    bounds = np.array(area.bounds).reshape(2,2)
    size, pad, scale = 120, 8, .1
    width = int(round((size+2*pad)/scale))
    bars = []
    with site.photos() as photos:
        u = np.arange(width)*scale + .5*scale
        grid = np.stack(np.meshgrid(u, u),axis=-1)
        for x in np.arange(*bounds[:,0], size):
            for y in np.arange(*bounds[:,1], size):
                if not area.intersects(shapely.box(x,y,x+size,y+size)):
                    continue
                origin = np.array([x-pad, y-pad])
                image, _ = photos.sample(grid+origin)
                for bar in extract(image,origin,scale):
                    e,n = bar.centre
                    if x<=e<x+size and y<=n<y+size and shapely.intersects_xy(area,e,n):
                        bars.append(bar)
    return find_groups(bars)
