"""Offline north-up site drawing with geographic pixel bounds (in local metres).

Draw the national context first, then the more detailed municipal cadastre.
No guessed street network, route or current vehicle location is baked in.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import shapely

from .hills import regional_layers


def cartography(site,origin,directory,*,margin=300.,ppm=1.):
    folder=Path(directory)
    tlm=site.root/"land"/"coverage.gpkg"
    a,b=np.array(site.region.bounds).reshape(2,2)
    step=max(1./ppm,float((b-a).max()+margin*2)/4094.)
    minxy=np.floor((a-margin)/step)*step
    size=np.ceil((b+margin-minxy)/step).astype(int)
    maxxy=minxy+size*step
    area=shapely.box(*minxy,*maxxy)
    north=np.array([minxy[0],maxxy[1]])
    factor=np.array([1.,-1.])/step
    image=np.full((size[1],size[0],3),[49,59,72],np.uint8)
    def pen(geom,color,width=None):
        if geom.is_empty:
            return
        def path(x):
            coords=shapely.get_coordinates(x)
            return np.rint(((coords-north)*factor-.5)*8).astype(np.int32)
        if geom.geom_type=="Polygon":
            loops=[path(geom.exterior)]+[path(r)for r in geom.interiors]
            cv2.fillPoly(image,loops,color,lineType=cv2.LINE_AA,shift=3)
        elif geom.geom_type in ("LineString","LinearRing"):
            cv2.polylines(image,[path(geom)],False,color,max(1,int(round(width/step))),cv2.LINE_AA,shift=3)
        elif hasattr(geom,"geoms"):
            for g in geom.geoms:
                pen(g,color,width)
    def national(layer):
        for label,g in regional_layers(tlm,(*minxy,*maxxy),layer):
            yield label,g.intersection(area)
    water=(17,37,54)
    green=(39,64,66)
    street=(94,107,119)
    building=(73,83,94)
    for name,g in national("landcover_landcover"):
        if name=="See":
            pen(g,water)
        if name=="Wald":
            pen(g,green)
    for name,g in national("hydrography_flowingwater"):
        if name=="Fluss":
            pen(g,water,21.)
    for _,g in national("buildings_building"):
        pen(g,building)
    for name,g in national("transportation_road"):
        pen(g,street,11. if name.startswith("Haupt") else 4.)
    for ids,color in [
        ((21,23,24,25,26,29,31),green), ((16,32,33),water),
        (tuple(range(8)),building), ((12,13),(64,77,87)), ((8,),street)
    ]:
        for i in ids:
            for g in site.layers("av").get(i,()):
                pen(g,color)
    pen(site.carriageway,street)
    for _,g in national("transportation_railway"):
        pen(g,(125,136,145),2.)
    target=folder/"atlas.jpg"
    if not cv2.imwrite(str(target),image[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,93]):
        raise OSError("Unable to save district map")
    chart=dict(origin=list(map(float,origin)),size=size.tolist(),north_up=True,
               bounds=np.round(np.vstack([minxy,maxxy])-origin[:2],6).tolist(),
               credit="Stadt Zürich · Amtliche Vermessung / ©swisstopo · swissTLMRegio",
               sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (folder/"atlas.json").write_text(json.dumps(chart,sort_keys=True))
    return chart
