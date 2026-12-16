"""Build spatially coherent groups of structures once per district."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import time

from .buildings import Structures
from .construction import Builder
from .landmarks import HOTELS, hotel_plane, bellerive, eden
from .lakehouse import lakehouse
from .temporary import worksite
from . import quays
from .fitout import QuayCanopy
from .theatre import Theatre
from .glasshouse import Glasshouse
from .clubhouse import Clubhouse
from .campus import Campus
from .transit import Transit
from .flyover import Flyovers
from .silk_mill import SilkMill


REPLACEMENTS={"z41aedad70001781e":"lakehouse"}


def specialists(site,origin,terrain):
    if terrain is None:
        return ()
    return (Theatre(),Glasshouse(terrain),Clubhouse(),Campus(),SilkMill(),QuayCanopy(),Flyovers(site,origin,terrain),Transit(site,origin,terrain))


def emit(folder, site, origin, tiles, *, geometry=None, terrain=None, progress=lambda s:None):
    table = {}
    proof = []
    start = time.monotonic()
    with site.photos() as photos:
        architecture = Structures(site,origin,tiles,photos,detailed=HOTELS,tower=hotel_plane,
                                  replacements=REPLACEMENTS,frontages=quays.book(),
                                  specialists=specialists(site,origin,terrain),terrain=terrain)
        blocks = defaultdict(list)
        for building in architecture.inventory:
            if geometry is not None and not geometry.intersects(building.footprint):
                continue
            c = building.footprint.centroid
            blocks[int(c.x//87),int(c.y//87)].append(building)
        for i,((x,y),buildings) in enumerate(sorted(blocks.items())):
            for j in range(0,len(buildings),5):
                group = buildings[j:j+5]
                scene,observations = architecture.draw(group)
                key = f"e{x}n{y}-{j//5}"
                for row in observations:
                    row["block"]=key if scene.faces else None
                proof.extend(observations)
                if not scene.faces:
                    continue
                table[key] = scene.write(folder,"buildings/"+key+".glb","architecture")
            if i%10==0:
                progress(("buildings",i,len(table),len(proof),round(time.monotonic()-start,2)))
    if architecture.register and architecture.register.dataset:
        (folder/"building-register.json").write_text(
            json.dumps(architecture.register.dataset,allow_nan=False,indent=2))
    (folder/"buildings.json").write_text(json.dumps(table,separators=(",",":"),allow_nan=False))
    (folder/"architecture.json").write_text(json.dumps(proof,separators=(",",":"),allow_nan=False))
    return table


def accents(folder):
    table={}
    for detail in (bellerive,eden,lakehouse,worksite):
        b=Builder()
        detail(b)
        label=detail.__name__
        table[label]=b.materialize().write(folder,"landmarks/"+label+".glb","landmark")
    (folder/"places.json").write_text(json.dumps(table,separators=(",",":"),allow_nan=False))
    return table
