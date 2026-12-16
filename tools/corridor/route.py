"""A directed measured reference and virtual rig in the Roadworld contract."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np

from roadworld.route import ReferenceRoute
from roadworld.scene import RoadSurface, file_sha256


def calibration(package,source,origin,driver,*,station_m,interval=1.):
    """Copy the bound contact surface. Infer neither lane legality nor height.

    A virtual optical camera has its own calibration. Measurements from the
    mapping aircraft have no forward pinhole camera attached to this car.
    """
    out,source=Path(package),Path(source)
    out.mkdir(exist_ok=True,parents=True)
    for k in ("contact_mesh.npz","coverage.npz"):
        if not (out/k).exists():
            shutil.copyfile(source/k,out/k)
        elif file_sha256(out/k)!=file_sha256(source/k):
            raise ValueError("Road support changed; use a new output version")
    surface=RoadSurface(out/"coverage.npz")
    axis=driver.axis
    samples=np.r_[np.arange(0.,axis.length,interval),axis.length]
    xy=axis.at(samples)-origin[:2]
    heights,_=surface.heights(xy)
    if not np.isfinite(heights).all():
        raise ValueError("Unsampled ground along route")
    xyz=np.column_stack([xy,heights])
    route=ReferenceRoute(xyz,xyz[0])
    target=np.interp(driver.distance(station_m),samples,route.s)
    x,y,yaw=route.at(float(target))
    z=surface.height_at(x,y)
    if z is None:
        raise ValueError("No ground at reference origin")
    spawn=dict(source_frame=0,x_m=x,y_m=y,yaw_rad=yaw,road_z_m=float(z),
               recorded_ego_origin_z_m=float(z),source_station_m=float(station_m))
    camera=dict(id="front",width=1280,height=720,
                K=[[906.,0.,640.],[0.,906.,360.],[0.,0.,1.]],
                ego_from_camera=[[0.,0.,1.,1.24],[-1.,0.,0.,.27],[0.,-1.,0.,1.63],[0.,0.,0.,1.]])
    rig=dict(cameras=[camera],world_from_gaussian=np.eye(4).tolist(),
             frame_timestamp_s=[0.],route_xyz_m=xyz.tolist(),virtual=True,
             survey_station_m=driver.survey(samples).tolist(),source_origin_m=origin.tolist())
    (out/"calibration.json").write_text(json.dumps(rig,allow_nan=False,separators=(",",":"))+"\n")
    return spawn,float(route.end)
