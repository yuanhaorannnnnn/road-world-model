"""Profiles interpreted from the city's LoD2 solids and the 2025 oblique mesh.

The engraved names are location labels. Decorative returns, fabric, flags,
glass and plants are an interpretation, not archival meshes or measurements.
"""
from __future__ import annotations

import math
import numpy as np

from .construction import Builder, UP, colour, unit
from .joinery import Frame, between, spread, v3
from .portico import landing, steps


HOTELS = (9011689,158754,158741)


def hotel_plane(building,centre,normal):
    if building.egid not in HOTELS:
        return False
    t=Frame.bearing(None,[251.,316.,7.],-67.4)
    x,y,z=t.local(centre)
    return abs(normal@t.v)>.91 and y<17.5 and -60.<x<59. and z<22.


def bellerive(base):
    """Lower arcade, stepped terrace, 14 bays and copper eaves."""
    t=Frame.bearing(base,[251.,316.,7.],-67.4)
    dark,bronze,green,flint="313b37","8c7852","598a81","bbb0a0"
    honey="d3c3ac"
    # Street return follows the two separately identified cadastral buildings.
    t.rect("Stone",30.835,11.311,2.83,54.13,.116,5.67,honey)
    t.rect("Stone",30.835,11.138,.341,54.13,.343,.571,"8c8274")
    t.rect("Stone",30.835,11.171,np.arange(.82,5.18,.49),54.13,.23,.014,"a89781")
    t.rect("Stone",30.835,11.177,5.265,54.13,.316,.652,"d6c6ac")
    for z,d,h,c in [(5.03,.27,.058,flint),(5.51,.39,.21,"beb29c"),(5.625,.48,.057,green),
                    (5.68,.5,.052,"4b6759")]:
        t.rect("Trim",30.835,11.137,z,54.22,d,h,c)
    storefront=np.r_[np.linspace(6.95,26.18,6),np.linspace(37.22,54.7,6)]
    widths=np.repeat([2.81,2.47],6)
    t.bay(storefront,10.992,2.81,widths,4.30,mullions=3,trim=dark,glass="233836",
          rail=.812,bar=.073,depth=.138,stone=None,sill=False)
    t.rect("Trim",storefront,10.852,2.95,widths,.147,.125,dark)
    t.rect("Metal",storefront,10.771,2.89,widths,.03,.031,bronze)
    t.rect("Metal",storefront,10.819,.927,widths,.121,.425,"39433c")
    t.rect("Metal",storefront,10.748,1.147,widths,.041,.034,bronze)
    t.rect("Iron",storefront,10.776,4.23,widths,.092,.19,dark)
    t.rect("Metal",storefront,10.727,4.304,widths,.033,.026,bronze)
    for sign in (-1,1):
        x=storefront+sign*(widths/2+.168)
        t.rect("Stone",x,11.023,2.7,.328,.461,4.704,honey)
        t.rect("Trim",x,10.784,2.747,.203,.042,4.57,"c6b79e")
        t.rect("Stone",x,10.976,.572,.374,.524,.437,flint)
    # Glazing has visible inner mullions and folded curtains behind the
    # transoms. Six paired shop bays on either side, with unequal pitches.
    for shift in (-.33,0,.33):
        x=storefront+shift*widths
        t.rect("Metal",x,10.923,4.63,.031,.04,.564,bronze)
    t.rect("Metal",storefront,10.897,3.934,widths,.036,.032,"97825c")
    for x in (4.55,10.803,18.498,26.913,36.527,44.2,51.127,56.8):
        t.rect("Metal",x,10.752,2.78,.183,.158,.67,dark)
        t.rect("Lamp",x,10.656,2.782,.112,.056,.47,"e7d5ab")
        t.rect("Metal",x,10.617,2.782,.032,.022,.47,bronze)
    centre=31.86
    t.rect("Iron",centre,11.05,2.49,6.35,.34,3.87,"20241e")
    t.bay(centre,10.867,2.385,5.991,3.55,mullions=5,trim=bronze,
          glass="202d2b",bar=.061,rail=.82,sill=False)
    t.rect("Iron",centre,10.667,3.765,2.865,.433,.69,dark)
    t.letters("HOTEL",centre,10.441,3.79,.18,tracking=1.32,color="ebdbb8")
    for i in (-1,1):
        t.stroke("Metal",(centre+i*.23,10.643,1.393),(centre+i*.23,10.643,2.228),.023,bronze,10,cap=True)
        t.rect("Trim",centre+i*3.09,10.796,2.413,.249,.379,3.82,bronze)
    steps(t,centre,9.8,10.804,6.118,3,.644,.089,flint)
    # The surveyed canopy at this address is a separate EO13 solid.
    t.rect("Metal",centre,7.536,4.49,6.412,.173,.508,dark)
    for z in (4.233,4.716):
        t.rect("Metal",centre,7.45,z,6.489,.08,.054,bronze)
    t.letters("BELLERIVE",centre,7.424,4.484,.235,tracking=1.286,color="f3e6ce")
    for i in (-1,1):
        t.rect("Metal",centre+i*3.166,9.436,4.481,.166,3.937,.506,dark)
        t.rect("Metal",centre+i*3.212,9.407,4.257,.081,3.937,.052,bronze)
        t.stroke("Metal",(centre+i*2.774,7.838,4.755),(centre+i*2.774,11.03,5.331),
                 .027,"705a3f",8,cap=True)
        t.flag(centre+i*2.074,11.03,5.19,reach=2.66,rise=1.355,height=.978,
               color="b5242d" if i>0 else "45594a",cross=i>0)
    t.rect("Metal",np.linspace(28.995,34.746,18),9.387,4.227,.072,3.694,.074,"9d885f")
    # Sheltered winter garden above the glazed shops.
    t.rect("Glass",31.98,11.766,7.001,38.95,.15,2.51,"374d50")
    t.rect("Bright",np.linspace(12.5,51.46,21),11.648,7.019,.083,.168,2.591,"999b94")
    t.rect("Trim",31.988,11.646,7.489,39.11,.138,.082,"afb0a8")
    t.rect("Trim",31.988,13.317,8.318,39.39,3.704,.166,"b7b9af")
    t.rect("Metal",31.988,11.48,8.388,39.49,.25,.098,green)
    t.blind(np.linspace(37.0,50.5,8),11.456,8.32,1.886,1.9,drop=.92,
            depth=.325,first="cecfc1",edge=.09)
    t.rail(31,11.374,5.744,53.21,h=.789,color="64685a",gap=.153)
    # Continuous stone spandrels on the upper storeys.
    t.rect("Wall",31.21,15.15,12.328,55.114,.324,13.396,"e6e0d3")
    x=np.linspace(6.932,56.837,14)
    for j,(h,w,z) in enumerate([(2.219,2.071,7.159),(1.954,1.981,10.86),
                                 (1.928,1.971,13.972),(1.849,1.93,16.916)]):
        level=z-h*.5-.059
        t.rect("Stone",31.21,14.977,level-.043,55.15,.248,.22,"d6ccbc")
        t.rect("Trim",31.21,14.876,level+.037,55.2,.118,.061,"beb8ac")
        t.bay(x,14.933,z,w,h,mullions=2,bar=.075,rail=0,trim="dedcd0",glass="344a53",sill=True)
        t.rect("Trim",x,14.772,z+h*.5+.117,w+.216,.274,.131,"d9d6c9")
        t.rect("Metal",x,14.608,level+.092,w+.352,.481,.335,green)
        t.rect("Metal",x,14.39,level+.253,w+.414,.133,.044,"7c9c8e")
        t.rect("Metal",x,14.38,level-.034,w+.398,.091,.041,"537162")
        if j==1:
            t.blind(x[7:],14.691,z+h*.5+.097,w+.071,h,drop=.968,edge=.127,depth=.272,first="5b9c98")
        if j==2:
            t.blind(x[[11,12]],14.69,z+h*.5+.09,w+.08,h,drop=.4,depth=.55,first="d1cab9")
        if j==3:
            t.blind(x[[12]],14.69,z+h*.5+.09,w+.08,h,drop=.777,depth=.45,first="569e9b")
    for z,y,d,h,c in [(18.599,14.968,.434,.379,"e4dfd3"),(18.87,14.861,.56,.182,"d3d1c7"),
                      (19.012,14.742,.65,.152,"507567"),(19.104,14.691,.705,.071,"578477")]:
        t.rect("Trim",31.25,y,z,55.33,d,h,c)
    dormers=np.array([10.76,14.89,18.65,22.54,26.30,30.12,33.95,37.935,41.61,45.62,49.30,53.48])
    t.rect("Tile",dormers,16.424,20.721,2.283,.224,1.784,"807461")
    t.bay(dormers,16.301,20.644,1.845,1.46,trim="cfcebf",glass="303c41",rail=0,bar=.076)
    t.rect("Metal",dormers,16.33,21.648,2.548,.916,.137,"69766c")
    t.blind(dormers[6:10],16.126,21.4,1.868,1.453,drop=.912,depth=.322,first="72965a")
    # A rhythm of standing seams on the measured front pitch.
    x=spread(7.,55.7,.565)
    keep=np.min(abs(x[:,None]-dormers[None,:]),axis=1)>1.22
    t.stroke("Tile",(x[keep],15.297,19.037),(x[keep],20.14,24.163),.021,"90846a",5)
    for y in (5.36,57.521):
        t.rect("Stone",y,14.971,12.129,.337,.283,12.815,"d9d2c1")
    _hotel_corners(t)
    return t



def eden(base):
    """Western elevation of Eden au Lac; retained glazed dome on measured solid."""
    t=Frame.bearing(base,[251.,316.,7.],-67.4).move(-39.08,0,0)
    ivory,stone,plinth,cream="e1d2bb","c7b9a6","a69885","ddd3c3"
    slate,iron,sky,tile="5a696f","334541","bfcad2","ddd7cd"
    t.rect("Stone",0,12.795,3.093,38.69,.262,6.15,stone)
    t.rect("Trim",0,12.597,np.arange(.83,5.938,.354),38.698,.159,.021,plinth)
    t.rect("Stone",0,12.458,.661,38.75,.291,.89,"b8aa95")
    t.rect("Stone",0,12.408,1.098,38.75,.334,.123,"d1bfac")
    side=np.array([-16.91,-13.72,-9.14,-4.47,4.47,9.14,13.72,16.91])
    w=np.array([2.714,2.708,4.155,2.614,2.614,4.155,2.708,2.714])
    t.bay(side,12.181,3.281,w,3.493,trim="414742",mullions=3,rail=.57,glass="36453e",
         stone=stone,bar=.073)
    for c,d in zip(side,w):
        t.blind(c,11.908,4.933,d+.122,2.25,drop=.51,depth=1.06,edge=.197,
                first="eae8d9",second="405775",count=31)
    # Entry, revolving door and supporting columns.
    t.rect("Iron",0,12.233,2.723,4.664,.44,4.778,"302d25")
    t.bay(0,11.968,2.652,4.17,4.121,trim="a18658",mullions=4,rail=.717,glass="172523",bar=.069)
    arcs=np.linspace(-np.pi,0,16)
    x,y=1.115*np.cos(arcs),11.952+1.015*np.sin(arcs)
    t.panel("Glass",(x[:-1],y[:-1],.833),(x[1:],y[1:],.833),(x[1:],y[1:],3.523),(x[:-1],y[:-1],3.523),"2b3c3a")
    for z in (.833,3.518):
        t.curve("Metal",v3(x,y,z),.072,"b28f5a",7)
    t.stroke("Metal",(x[::3],y[::3],.799),(x[::3],y[::3],3.54),.035,"af9664")
    profile=[(0,.31),(.47,.31),(.5,.325),(.62,.255),(.71,.232),(3.42,.185),
             (3.46,.248),(3.51,.235),(3.61,.28),(3.86,.321),(3.931,.35)]
    t.turning("Stone",[-2.36,2.36],11.849,.843,profile,stone,n=20)
    landing(t)
    t.rect("Metal",0,8.784,5.163,7.652,.184,.534,iron)
    t.rect("Metal",0,8.675,[4.893,5.397],7.792,.09,.043,"967c55")
    t.letters("EDEN AU LAC",0,8.659,5.156,.267,tracking=1.36,color="e4d6b4")
    t.rect("Metal",np.linspace(-3.552,3.538,14),10.761,4.862,.114,4.02,.133,iron)
    for i in (-1,1):
        t.flag(i*2.89,11.865,3.061,reach=2.269,rise=1.542,height=1.012,
               color="c13637" if i>0 else "424e56",cross=i>0)
        t.rect("Metal",3.803*i,10.73,5.163,.106,4.014,.562,iron)
        t.stroke("Metal",(3.417*i,9.424,5.393),(3.417*i,12.093,6.433),.038,iron,cap=True)
    for z,y,width,depth,h,c in [(5.586,12.513,38.931,.421,.222,stone),
                    (5.815,12.363,38.985,.533,.223,"ded0ba"),
                    (6.01,12.38,39.002,.625,.262,"cfc5b1"),
                    (6.18,12.296,39.069,.701,.092,"dfd8c7")]:
        t.rect("Stone",0,y,z,width,depth,h,c)
    t.rect("Trim",spread(-19.29,19.29,.31),12.047,5.73,.136,.154,.159,ivory)
    # Upper bays. A pair of narrow doors and larger returns flank the dome.
    t.rect("Wall",0,15.998,11.62,38.84,.309,10.95,ivory)
    t.rect("Wall",0,15.771,13.607,14.51,.23,14.77,"dfd0b9")
    x=np.array([-16.99,-13.339,-9.99,-8.733,-4.613,4.613,8.733,9.99,13.339,16.99])
    ver=np.array([1.61,1.644,1.044,1.044,1.53,1.53,1.044,1.044,1.644,1.61])
    t.pilaster(np.array([-18.923,-15.17,-11.484,-7.055,7.055,11.484,15.17,18.923]),
               15.694,6.19,16.756,.445,cream)
    t.pilaster(np.array([-6.677,-3.156,3.156,6.677]),15.442,6.19,16.756,.428,stone)
    for j,h in enumerate([8.448,11.58,14.712]):
        t.bay(x,15.56,h,ver,2.438,trim="e0d8ca",stone=cream,mullions=1,bar=.064,rail=.729)
        for a in (-1,1):
            t.balcony(a*9.36,15.378,h-1.204,2.989,.707,stone=stone,tint=iron)
            for c in [4.613,13.339,16.99]:
                t.balcony(a*c,15.406,h-1.204,2.09,.738,stone=stone,tint=iron,wrought=j==1)
            t.blind(a*np.array([4.613,13.339,16.99]),15.315,h+1.29,1.748,2.524,
                    drop=.87 if j==0 else .659,depth=.781,edge=.142,
                    first="ede8d8",second="4d617c",count=17)
            t.blind(a*9.36,15.309,h+1.29,2.449,2.524,drop=.69,depth=.743,edge=.145,
                    first="ede8d8",second="4b5e77",count=23)
    t.rail(0,12.894,6.226,37.89,h=.812,color=iron,pitch=1.7)
    t.pilaster(np.linspace(-18.836,18.836,13),13.014,6.218,7.131,.217,ivory)
    # Central arched salon & bowed ledge.
    t.bay(0,15.572,8.512,4.977,2.592,trim=cream,glass="273e3f",mullions=4,rail=.78,stone=stone)
    t.bay(0,15.562,12.196,4.154,3.176,trim=cream,glass="293941",mullions=1,rail=.75,stone=stone)
    t.arch(0,15.159,13.831,2.141,trim=.266,color=stone)
    t.blind(0,15.176,14.173,4.176,2.011,drop=.617,depth=1.289,first="dddccc",second="536681",count=35)
    t.balcony(0,15.258,10.491,5.62,1.569,tint=iron,stone=stone)
    t.rect("Stone",0,13.731,11.365,5.849,.314,.137,ivory)
    t.turning("Stone",np.linspace(-2.551,2.551,16),13.748,10.55,
              [(0,.096),(.11,.082),(.164,.048),(.446,.095),(.62,.063),(.75,.111)],stone,8)
    for z,d,h in [(16.594,.489,.231),(16.82,.622,.197),(17.018,.72,.216)]:
        t.rect("Stone",0,15.676,z,39.171,d,h,stone if z<16.7 else ivory)
    for i in (-1,1):
        t.rect("Wall",i*13.026,17.854,18.37,11.353,.248,2.516,cream)
        t.bay(i*np.array([9.46,12.89,16.351]),17.715,18.441,1.851,1.817,
              trim=ivory,mullions=1,rail=0)
        t.blind(i*np.array([9.46,12.89,16.351]),17.578,19.393,2.036,2.,drop=.761,depth=.936,
                first="eee9d7",second="455971",count=19)
        t.bay(i*np.array([8.604,9.824,14.827,16.247]),17.747,21.204,1.096,1.712,
              trim=slate,mullions=1,rail=.693)
        for q in [8.604,9.824,14.827,16.247]:
            t.arch(i*q,17.482,22.045,.562,trim=.138,color=slate,segments=12)
        t.stroke("Stone",(0,15.419,24.36),(i*7.345,15.419,21.105),.144,ivory,8)
        t.stroke("Stone",(0,15.499,24.022),(i*6.675,15.499,21.045),.049,stone,6)
        t.pilaster(i*6.35,15.471,17.114,20.954,.397,ivory)
    t.rect("Stone",0,15.42,20.83,14.736,.542,.355,stone)
    t.rect("Trim",0,15.391,21.015,14.917,.594,.11,ivory)
    t.bay([-4.55,-.97,.97,4.55],15.409,18.557,1.35,2.74,mullions=1,rail=.733,trim=stone,stone=ivory)
    t.blind([-1.,1.],15.106,19.99,1.589,2.643,drop=.717,depth=.739,
            first="eae6d8",second="475d74",count=17)
    t.balcony(0,15.086,17.12,4.006,1.151,stone=stone)
    t.arch(0,15.506,21.372,1.42,color=stone)
    a=np.linspace(0,np.pi,25)
    x,z=1.39*np.cos(a),21.372+1.39*np.sin(a)
    t.panel("Glass",(x[:-1],15.56,21.364),(x[1:],15.56,21.364),
            (x[1:],15.56,z[1:]),(x[:-1],15.56,z[:-1]),"243531")
    t.rect("Stone",0,15.493,22.109,.223,.213,1.49,ivory)
    _eden_return(t)
    return t



def _hotel_corners(t):
    """The LoD2 round corners consist of narrow, otherwise untextured facets.

    Coordinates and radii are least-squares circle fits of national-grid
    facade points, NOT normals estimated in the camera or screen frame.
    """
    # Sides of the inner street. Along x points away from the street.
    a=t.move(3.394,34.409,0.,-90.)
    a.rect("Wall",5.345,.018,9.704,10.812,.209,18.47,"d9d3c9")
    centres=np.array([1.395,4.535,7.772])
    for k,z in enumerate((7.188,10.856,13.936,16.893)):
        a.bay(centres,-.104,z,1.746,2.141 if k==0 else 1.804,
              bar=.068,trim="d9d7c9",glass="304249",rail=0)
        a.rect("Trim",centres,-.278,z-1.062,2.14,.401,.166,"648577")
        a.rect("Trim",5.34,-.14,z-1.205,10.81,.182,.086,"b7b2a6")
    a.rect("Trim",5.34,-.104,18.936,10.881,.514,.187,"506457")
    for k in (1.278,4.582,7.825):
        a.bay(k,-.148,2.889,2.374,4.11,mullions=2,bar=.078,trim="34433b",glass="263c3d",
              stone="b7aa9a",rail=.649)
    a.rect("Stone",5.339,-.226,5.249,10.851,.249,.745,"c4b69d")
    a.rect("Stone",5.339,-.266,.469,10.839,.226,.472,"a59b89")
    t.move(3.644,13.341,0.,-90).bay(0,0,2.636,2.078,3.98,trim="4a524a",stone="cabcac")
    for cx,cy,r,lo,hi,pitch in [(6.93,19.49,4.859,135.,230.,3),
                                (57.705,19.565,4.447,-73.,47.,4)]:
        theta=np.linspace(lo,hi,33)
        rad=np.radians(theta)
        u,v=np.cos(rad),np.sin(rad)
        curve=t.move(cx,cy,0.)
        def belt(height,depth,material,tone,offset=.042):
            x,y=(r+offset)*u,(r+offset)*v
            curve.panel(material,(x[:-1],y[:-1],height),(x[1:],y[1:],height),
                        (x[1:],y[1:],height+depth),(x[:-1],y[:-1],height+depth),tone)
        belt(.12,5.49,"Stone","d3c1aa",.017)
        belt(.124,.58,"Stone","a49d8e",.089)
        belt(5.255,.39,"Stone","b4a797",.123)
        belt(5.672,.1,"Trim","548171",.175)
        belt(5.775,13.113,"Wall","e8e1d4",.017)
        belt(18.81,.21,"Trim","578a7b",.155)
        belt(19.02,2.958,"Tile","6d726b",.064)
        for z in [5.927,9.741,12.829,15.924,18.902,21.985]:
            belt(z,.125,"Stone","cac3b1",.089)
            belt(z+.119,.04,"Trim","909583",.135)
        for a in between(np.linspace(lo,hi,pitch+1)):
            phi=math.radians(a)
            q=curve.move((r+.06)*math.cos(phi),(r+.06)*math.sin(phi),0.,a+90.)
            q.bay(0.,0.,2.761,1.938,3.998,trim="435248",glass="263534",rail=.68,
                  bar=.079,stone="baac9d",sill=True)
            q.bay(0.,0.,np.array([7.367,10.859,13.971,16.862]),1.675,1.823,
                  trim="ebe7d9",rail=0.,glass="33484f")
            q.rect("Metal",0.,-.175,np.array([6.341,9.848,12.96,15.852]),2.07,.417,.246,"60877a")
            q.bay(0.,-.033,20.389,1.56,1.445,trim="abb0a2",bar=.063,
                  rail=.71,sill=False,glass="273b3f")
        if cx<20:
            # Location lettering wrapped around the upper stone drum.
            for a,char in zip(np.linspace(154.,212.,9),"BELLERIVE"):
                phi=math.radians(a)
                curve.move((r+.11)*math.cos(phi),(r+.11)*math.sin(phi),0.,a+90.).letters(
                       char,0.,-.039,21.569,.414,weight=.043)


def _eden_return(t):
    """Window rhythms on Kreuzstrasse, measured in a second orthographic pass."""
    for sign in (-1.,1.):
        # Both corners step out towards the oriel on the centre bay.
        x0=19.902 if sign<0. else 19.96
        for y,w,ext,case in [(14.482,3.266,-.53,False),(18.597,4.822,-.02,False),
                             (23.61,5.62,1.13,True),(28.68,4.71,-.031,False)]:
            j=t.move((x0+ext+.015)*sign,y,0,sign*90.)
            top=6.13 if y<16. else 17.058
            j.rect("Stone",0.,.018,3.17,w,.143,6.17,"cfbfa9")
            j.rect("Stone",0.,-.087,.526,w,.226,.58,"afa490")
            j.rect("Stone",0.,-.174,1.074,w,.33,.186,"caba9f")
            j.rect("Stone",0.,-.135,np.arange(1.335,5.841,.398),w,.205,.019,"9d9079")
            j.rect("Trim",0.,-.13,6.,w,.461,.328,"daccb1")
            j.bay(0.,-.255,3.068,2.657 if case else 1.777,2.704 if case else 2.362,
                  trim="484a46",glass="31413e",rail=.667,stone="dac5aa",bar=.08)
            if y<16.:
                j.blind(0.,-.494,4.393,2.229,1.936,depth=.879,drop=.658,
                        first="ece3d8",second="47617c")
                continue
            j.rect("Wall",0.,.026,11.585,w,.227,10.982,"dfd0b8")
            j.rect("Stone",0.,-.089,16.899,w+.048,.554,.335,"cfc3a9")
            j.rect("Trim",0.,-.28,17.062,w+.107,.242,.074,"5c6761")
            j.pilaster([-w/2+.186,w/2-.186],-.141,6.185,16.801,.296,"ddd2c3")
            for k,z in enumerate([8.563,11.573,14.916]):
                j.bay(0.,-.108,z,2.663 if case else 1.623,2.136,trim="e1d8c4",
                      rail=.78,stone="d8cbbb",glass="304047",bar=.069,mullions=2 if case else 1)
                if case:
                    j.rect("Stone",0.,-.296,z-1.323,w,.461,.312,"cbbea7")
                    j.arch(0.,-.338,z+1.206,.882,trim=.167,color="d8cbb8",segments=12)
                else:
                    if k>0 or y<22.:
                        j.blind(0.,-.336,z+1.139,1.851,2.173,depth=.886,drop=.773 if k else .631,
                                first="e4e1d6",second="475b78")
                    j.rect("Trim",0.,-.37,z-1.201,1.947,.453,.177,"c5bba8")
