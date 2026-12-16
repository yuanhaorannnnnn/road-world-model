"""Interpret the Wollishofen excavation as one static site at a time.

The 2025 oblique mesh has a tower with several incompatible jib silhouettes.
A horizontal section between z = 47 and 55 m separates them from neighbouring
roofs. Fit x = 0.124 * (y+1805) - 690.97 to the continuous northern silhouette.
The original swept fragments are still available in the aerial layer.
"""
from __future__ import annotations

import numpy as np

from .joinery import Frame, spread

MIDDLE=(-691.1,-1805.95)
ORANGE="e0a229"
LEMON="ecba50"
STEEL="565c5d"
DARK="474c50"
z_ground=9.17


def swept_geometry(x,y,z):
    limits=(x>-728.)&(x<-671.5)&(y>-1828.)&(y<-1768.)
    tower=(x-MIDDLE[0])**2+(y-MIDDLE[1])**2 < 2.7**2
    return (limits & (z>46.1) & (z<57.)) | (tower & (z>15.8) & (z<57.))


def worksite(model):
    t=Frame.bearing(model,[*MIDDLE,0.],82.94)
    t.rect("Stone",0.,0.,z_ground-.27,5.25,5.25,.83,"a49d88")
    for i in range(4):
        side=t.move(0,0,0,90*i)
        side.rect("Metal",0,-.779,30.05,1.67,.117,.116,LEMON)
        side.rect("Iron",.791,-.791,29.91,.144,.144,41.72,ORANGE)
        side.rect("Metal",.791,-.791,9.54,.372,.374,.419,STEEL)
        z=spread(9.5,50.4,1.84)
        side.rect("Metal",0,-.795,z[::2],1.66,.103,.126,LEMON)
        chord=.791*(-1.)**np.arange(len(z))
        side.stroke("Iron",(chord[:-1],-.793,z[:-1]),(chord[1:],-.793,z[1:]),.051,ORANGE,5)
        side.rect("Metal",0,-.806,z[::4],1.86,.165,.146,"bd842c")
    t.rect("Iron",[-.18,.18],-.254,29.94,.043,.041,41.369,STEEL)
    steps=spread(10.,50.,.34)
    t.rect("Metal",0,-.264,steps,.413,.031,.038,"a79f87")
    for z in (18.34,29.52,41.179,48.56):
        t.rect("Metal",0,0,z,1.926,1.881,.134,LEMON)
    t.turning("Iron",0,0,50.23,[(0,1.003),(.42,1.003),(.51,.791),(.68,1.009),(.82,1.009)],DARK,n=16)
    t.rect("Metal",-.13,0,51.199,4.994,3.765,.274,ORANGE)
    t.rect("Iron",.976,-1.238,51.357,2.247,1.374,.136,DARK)
    t.rect("Glass",.989,-1.24,52.184,1.755,1.287,1.52,"2d4249")
    t.rect("Metal",.994,-1.241,53.018,1.908,1.426,.167,LEMON)
    for x in (.137,.55,1.82):
        t.rect("Metal",x,-1.24,52.182,.074,1.306,1.627,LEMON)
    for y in (-1.88,-.606):
        t.rect("Trim",.98,y,52.566,1.789,.064,.067,LEMON)
    # Triangular open truss with a single consistent parked boom.
    xs=spread(-16.41,35.98,1.572)
    for side in (-1.,1.):
        y=side*.686
        t.stroke("Metal",(xs[0],y,51.7),(xs[-1],y,52.23),.082,ORANGE,6)
        z=51.7+(xs-xs[0])*.53/np.ptp(xs)
        t.stroke("Iron",(xs,y,z),(xs,0,z+1.593),.048,LEMON,5)
        t.stroke("Metal",(xs[:-1],y,z[:-1]),(xs[1:],0,z[1:]+1.593),.052,ORANGE,5)
        t.rect("Trim",-11.07,y,51.748,9.479,.106,.181,ORANGE)
        t.rect("Metal",xs[::2],y,z[::2]+.213,.034,.049,.517,LEMON)
    t.stroke("Metal",(xs[0],0,53.292),(xs[-1],0,53.819),.071,LEMON,7)
    t.rect("Metal",xs,0,z,.076,1.454,.088,LEMON)
    t.rect("Stone",np.linspace(-15.743,-12.36,7),0,51.375,.44,1.953,1.596,"9d9993")
    t.rect("Iron",-9.903,0,52.158,2.802,1.161,.811,STEEL)
    t.rect("Trim",-8.054,-.74,52.486,3.01,.048,.853,"e3e2db")
    t.rect("Metal",23.24,0,51.873,1.14,1.79,.32,ORANGE)
    t.stroke("Iron",(23.24,[-.297,.297],51.706),(23.25,[-.018,.018],45.688),.014,STEEL,4)
    t.rect("Metal",23.25,0,45.421,.205,.226,.599,LEMON)
    t.rect("Lamp",35.888,0,53.913,.122,.136,.223,"c04c31")
