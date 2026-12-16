"""Offline tools for metric orthophotos and directed polylines.

All arrays here are in projected east, north (m), and national height (m).
A station is the horizontal distance along the *source* polyline, which is
usually not the centreline of the desired traffic lane. Left is positive.
"""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import numpy as np


class Axis:
    def __init__(self, xy):
        p = np.asarray(xy, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError("Expected a finite list of projected coordinates")
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        self.xy = p[np.r_[True, d > 1e-7]]
        self.s = np.r_[0.0, np.cumsum(d[d > 1e-7])]
        self.length = float(self.s[-1])
        if not self.length:
            raise ValueError("An axis must have nonzero length")

    def at(self, s):
        return np.stack([np.interp(s, self.s, c) for c in self.xy.T], axis=-1)

    def left(self, s, reach=3.0):
        s = np.clip(s, 0, self.length)
        d = self.at(s + reach) - self.at(s - reach)
        norm = np.linalg.norm(d, axis=-1, keepdims=True)
        if np.any(norm < 1e-7):
            raise ValueError("Ambiguous polyline direction")
        return d[..., ::-1] * np.array([-1, 1]) / norm

    def project(self, station, offset, reach=3.0):
        st, t = np.broadcast_arrays(station, offset)
        return self.at(st) + self.left(st, reach) * t[..., None]

    def strip(self, station, offset, reach=3.0):
        st = np.asarray(station)
        return self.at(st) + self.left(st, reach) * np.asarray(offset)[:, None, None]


class Ortho:
    """Block sampler for tiled RGB COGs. Never extrapolate missing tiles."""

    def __init__(self, paths, epsg=2056):
        import rasterio

        self.handles = ExitStack()
        self.files = []
        try:
            for path in sorted(map(Path, paths)):
                ds = self.handles.enter_context(rasterio.open(path))
                if ds.crs.to_epsg() != epsg or ds.count < 3 or ds.dtypes[0] != "uint8":
                    raise ValueError(f"Expected byte RGB in EPSG:{epsg} in {path}")
                self.files.append(ds)
        except Exception:
            self.handles.close()
            raise
        if not self.files:
            raise ValueError("No orthophoto tiles supplied")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.handles.close()

    def sample(self, xy):
        """Return an RGB array and a separate validity mask for xy[...,2]."""
        import cv2
        from rasterio.windows import Window

        xy = np.asarray(xy)
        shape = xy.shape[:-1]
        x, y = xy.reshape(-1, 2).T
        rgb = np.zeros((len(x), 3), dtype=np.uint8)
        valid = np.zeros(len(x), dtype=bool)
        if not len(x):
            return rgb.reshape((*shape, 3)), valid.reshape(shape)
        x0, y0, x1, y1 = x.min(), y.min(), x.max(), y.max()
        for f in self.files:
            b = f.bounds
            if b.left > x1 or b.right <= x0 or b.top < y0 or b.bottom >= y1:
                continue
            ids = np.flatnonzero((x >= b.left) & (x < b.right) & (y <= b.top) & (y > b.bottom))
            if not len(ids):
                continue
            u, v = (~f.transform) * (x[ids], y[ids])
            c, r = max(0, int(u.min()) - 1), max(0, int(v.min()) - 1)
            w = min(int(u.max()) + 2, f.width) - c
            h = min(int(v.max()) + 2, f.height) - r
            img = np.moveaxis(f.read([1, 2, 3], window=Window(c, r, w, h)), 0, -1)
            m = np.column_stack([u - c - 0.5, v - r - 0.5]).astype(np.float32)
            # OpenCV's remap uses signed 16-bit window indices, including in the destination.
            for i in range(0, len(m), 1 << 20):
                chunk = m[i:i + (1 << 20)]
                padded = np.pad(chunk, ((0, -len(chunk) % 256), (0, 0)), mode="edge")
                rgb[ids[i:i+len(chunk)]] = cv2.remap(
                    img, padded.reshape(-1, 256, 2), None, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                ).reshape(-1, 3)[:len(chunk)]
            valid[ids] = True
        return rgb.reshape((*shape, 3)), valid.reshape(shape)


def station_strip(aerial, axis, start, span, radius, ppm, overlay=None):
    """Georeferenced inspection plot. The route travels from left to right."""
    import cv2

    samples = start + np.arange(round(ppm * span)) / ppm
    offsets = radius - np.arange(round(ppm * 2 * radius)) / ppm
    image, mask = aerial.sample(axis.strip(samples, offsets))
    image[~mask | (samples > axis.length)] = (20, 28, 36)
    y0 = round(ppm * radius)
    out = cv2.copyMakeBorder(image, 24, 2, 30, 4, cv2.BORDER_CONSTANT, value=(15, 19, 26))
    col = (86, 241, 247)
    for i in range(0, int(span), 5):
        x = 30 + round(ppm * i)
        if not i % 10:
            cv2.putText(out, str(int(start+i)), (max(0,x-13), 15), cv2.FONT_HERSHEY_SIMPLEX, .37,
                        (214, 228, 236), 1, cv2.LINE_AA)
        for j in range(-int(radius), int(radius) + 1):
            y = 24 + y0 - round(ppm * j)
            if j == 0:
                cv2.line(out, (x-3, y), (x+3, y), col)
            elif i % 10 == 0:
                cv2.line(out, (x-1 if j % 5 == 0 else x, y), (x+1 if j % 5 == 0 else x, y),
                         col if j % 5 == 0 else (32, 182, 201))
            if i == 0 and j % 5 == 0:
                cv2.putText(out, str(j), (1, y+4), cv2.FONT_HERSHEY_SIMPLEX, .39, col, 1, cv2.LINE_AA)
    if overlay is not None:
        overlay(out, samples, y0, ppm)
    return out
