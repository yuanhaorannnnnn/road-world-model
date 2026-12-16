"""Scale-aware replacement of the municipal photographic surface.

The original triangle set is partitioned (never deleted). 'Capture' is
masked in the editable version and shown again in the source version.
Keep the geographic neighbourhood stable when shifting the viewpoint.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import shapely
from shapely.affinity import translate

from roadworld.district.geometry import distance
from .buildings import inventory
from .construction import Builder, coord, tessellate
from .mesh import aerial_model
from .temporary import swept_geometry


def local(g, origin):
    return translate(shapely.force_2d(g),-origin[0],-origin[1])


class Partition:
    def __init__(self, site, origin, *, water, reach=50.0, structures=None, neighbours_cache=None):
        from .lakehouse import site_boundary
        self.water_level = water
        self.water = local(site.land("av",32,33),origin)
        # The parcel map stops water at the bridge footprints. Continue the
        # lake and the canal *under* the elevated road in the rendered model.
        self.surface = self.water.union(local(site.deck,origin),grid_size=.001)
        self.open_water = self.water.buffer(-.43).difference(local(
            site.land("ext",8,25),origin).buffer(.06))
        self.district = local(site.region,origin)
        if structures is None:
            structures = inventory(site,origin)
        walls = shapely.union_all([b.footprint for b in structures
                                   if b.category.startswith("BB")]).buffer(1.05,quad_segs=4)
        rendered=local(site.streetscape(reach),origin) if hasattr(site,"streetscape") else self.district.buffer(reach)
        self.cut = rendered.union(walls).union(site_boundary())
        if hasattr(site, "forecourt"):
            self.cut=self.cut.union(local(shapely.union_all(site.forecourt),origin))
        if neighbours_cache is not None:
            from .neighbours import end_cut
            self.cut = self.cut.union(end_cut(site,origin,structures,neighbours_cache))
        for area in (self.cut,self.water,self.open_water):
            shapely.prepare(area)

    def __call__(self, xyz, triangles):
        mean = xyz[triangles].mean(axis=1)
        x,y,z = mean.T
        # Open water stays analytic at all distances. Land, on the other
        # hand, needs its capture as a fallback outside the street cut.
        submerged = (shapely.intersects_xy(self.open_water,x,y) |
                     (shapely.intersects_xy(self.water,x,y) & (z < self.water_level+1.65)))
        return shapely.intersects_xy(self.cut,x,y), submerged, swept_geometry(x,y,z)

    def lake(self, folder):
        basin = self.surface
        # Water shares the survey outline, not a proxy drawn over dry land.
        # Include the edges of channels beyond the road-building footprint.
        triangles = tessellate(basin)
        xy = triangles.reshape(-1,2)
        b = Builder()
        b.triangles("Water",coord(xy,np.full(len(xy),self.water_level)),smooth=True)
        row = b.materialize().write(folder,"basin/lake.glb","water")
        (folder/"water.json").write_text(json.dumps({"lake":row},indent=1))
        return row


def _roots(tiles):
    return [k for k in sorted(tiles.selected) if k.level==10]


def photograph(tiles, partition, folder, *, progress=lambda s: None, window=None):
    t0 = time.monotonic()
    count = Counter()
    nodes = {}
    catalogue = {k:(tiers,children)for k,tiers,children in tiles.catalogue()}
    def convert(key):
        levels, children = catalogue[key]
        box = np.asarray(tiles.selected[key].bbox).reshape(2,2)
        if window is not None:
            centre, reaches = window
            dist = distance(box,centre)
            if key.level==10 and dist>reaches[0]:
                return
            if key.level<=11 and dist>reaches[key.level-9]:
                children = []
            if key.level==12 and dist>reaches[-1]:
                levels = levels[:1]
        records = []
        for i, group in enumerate(levels):
            final_level = max(k.level for k in group)
            scene = aerial_model(tiles,group,partition=partition)
            address = f"capture/{key.label}-{final_level}.glb"
            rec = scene.write(folder,address,"capture",source_level=final_level)
            rec["level"] = final_level
            rec["members"] = [k.label for k in group]
            records.append(rec)
            count["files"]+=1
            count["bytes"]+=rec["bytes"]
            count["faces"]+=rec["faces"]
        nodes[key.label] = dict(box=box.round(3).tolist(), levels=records,
                                children=[c.label for c in children])
        if len(nodes)%90==0:
            progress((len(nodes),dict(count),round(time.monotonic()-t0,1)))
        for child in children:
            convert(child)
    roots=_roots(tiles)
    for key in roots:
        convert(key)
    data=dict(schema="roadworld.survey-pyramid.v1",roots=[k.label for k in roots if k.label in nodes],
              nodes=nodes,totals=dict(count))
    (folder/"capture.json").write_text(json.dumps(data,separators=(",",":"),allow_nan=False))
    return data
