"""Geometry and colour checks on tiny, redistributable scenes."""
from types import SimpleNamespace

import numpy as np
import pytest

from roadworld.district import filaments, raster
from roadworld.district.camera import WHITE, _rasterize, _pass
from roadworld.district.sampling import mipmap, tiled


def test_repeating_texture_wrap_and_oblique_minification():
    # A step across a repeating seam must blend the same two samples with
    # either sign of UV, without a stripe of clamped colour.
    img = np.zeros((16, 16, 4), np.uint8)
    img[..., :3] = np.tile([0, 254], 8)[None,:,None]
    img[..., 3] = 255
    levels = mipmap(img)
    for u in (0., 1., -1., -7.):
        assert tiled(levels, u, .33, 0., 0., 0., 0.) == (127.,)*3
    assert tiled(levels, .03125, .33, 0., 0., 0., 0.) == (0.,)*3
    for width in (.25, .5, 5., 184.):
        assert tiled(levels, .03125, .33, width, 0., 0., .0625) == pytest.approx((127.,)*3, abs=1e-10)
    # A small non-square texture must never sample padding in its last mip.
    odd = mipmap(np.full((13, 17, 4), 255, np.uint8))
    assert np.allclose(tiled(odd, -.17, -.25, 3., 0., .01, .07), 255.)


def thin_quad(top,bottom):
    points = np.array([[.2,top,.25],[9.8,top,.25],[9.8,bottom,.25],[.2,bottom,.25]],np.float32)
    z = np.zeros((3,10),np.float32)
    z[:,5:7] = .5
    ink = np.zeros((3,10,4),np.float32)
    mask = np.zeros_like(z,np.uint8)
    color = np.full(3,40.,np.float32)
    for _ in range(2):  # front and back, each sample counts once
        for a,b,c in [[0,1,2],[2,3,0]]:
            filaments.cover(points[a],points[b],points[c],color,z,ink,mask)
    rgb = np.full((3,10,3),200,np.uint8)
    depth = np.full((3,10),np.nan,np.float32)
    depth[:,5:7] = 2.
    filaments.resolve(ink,mask,rgb,depth)
    return rgb,depth


def test_cable_changes_coverage_even_if_no_centre_ray_hits():
    rgb,depth=thin_quad(1.,1.25)
    assert (rgb[1,1:5]==160).all() and (rgb[1,7:9]==160).all()
    assert (rgb[1,5:7]==200).all() and (rgb[0]==200).all()
    assert np.isnan(depth[1,1:5]).all()
    assert (depth[1,5:7]==2.).all()
    rgb,depth=thin_quad(1.25,1.75)
    assert (rgb[1,1:5]==120).all() and (depth[1,1:5]==4.).all()
    assert (rgb[1,5:7]==200).all() and (depth[1,5:7]==2.).all()


@pytest.mark.parametrize("threads",("1","2"))
def test_subpasses_keep_the_same_depth_and_the_first_opaque_face(monkeypatch,threads):
    monkeypatch.setenv("ROADWORLD_CPU_THREADS",threads)
    camera=np.eye(4)
    k=np.array([[19.,0.,16.],[0.,17.,12.],[0.,0.,1.]])
    scene=[]
    for z,red in [(7,50),(15,10),(3,158),(6,8),(5,8),(3,87),(6,44),(4,55)]:
        p=np.array([[-2,-2,z,0,0],[2,-2,z,0,0],[0,2,z,0,0]],np.float32)
        part=SimpleNamespace(faces=np.array([[0,1,2]],np.int32),
                             shade=np.array([[red,1,0]]*3,np.float32),
                             mode=raster.FLAT, image=WHITE)
        scene.append((p,part))
    first=_pass(scene,24,32,camera,k)
    merged=_rasterize(scene,24,32,camera,k)
    for a,b in zip(first,merged):
        assert np.array_equal(a,b)
    assert merged[1][12,16,0]==158


def test_clipping_keeps_visible_fragments_in_front_of_near_plane():
    camera=np.eye(4)
    k=np.array([[50.,0.,16.],[0.,50.,12.],[0.,0.,1.]])
    p=np.array([[-.1,-.1,-1,0,0],[.1,-.1,1,0,0],[0,.1,1,0,0]],np.float32)
    part=SimpleNamespace(faces=np.array([[0,1,2]],np.int32),
                         shade=np.full((3,3),100.,np.float32),
                         mode=raster.FLAT,image=WHITE)
    depth,_,_=_pass([(p,part)],24,32,camera,k)
    assert np.any(depth>0.) and np.all(depth<=(1./.109+1.e-4)) and np.isfinite(depth).all()
