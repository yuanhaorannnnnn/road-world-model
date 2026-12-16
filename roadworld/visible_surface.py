"""Mesh the *visible side* of an optical-Z observation without closing its holes.

The footprint test is a display convention. A continuation of affine inverse
depth along an image line is consistent with a sloping plane. Neither this
exception nor the absence of a depth discontinuity proves a common surface.
"""

import numpy as np


def _connected(z, layer, dx, dy, spacing):
    # Orient the array along this edge so both adjacent samples are slices.
    if dx < 0:
        z, layer = z[:, ::-1], layer[:, ::-1]
        dx = 1
    h, w = z.shape
    y, x = h - dy, w - dx
    a, b = z[:y, :x], z[dy:, dx:]
    edge = np.isfinite(a) & np.isfinite(b) & (layer[:y, :x] == layer[dy:, dx:])
    close = np.abs(a - b) <= 8 * spacing * np.minimum(a, b)
    if x > dx and y > dy:
        # The same triple may be the witness on either side of the middle.
        c = b[dy:, dx:]
        left = a[: y - dy, : x - dx]
        middle = b[: y - dy, : x - dx]
        d2 = np.abs(1 / left - 2 / middle + 1 / c)
        planar = d2 * np.minimum(np.minimum(left, middle), c) <= spacing
        planar &= edge[: y - dy, : x - dx] & edge[dy:, dx:]
        close[: y - dy, : x - dx] |= planar
        close[dy:, dx:] |= planar
    return edge & close


def faces(z, support, k):
    """Return counterclockwise triangles indexed into the original row-major image."""
    z = np.asarray(z, np.float64)
    h, w = z.shape
    if min(h, w) < 2:
        return np.empty((0, 3), np.uint32)
    layer = support >= 6
    inverse = np.linalg.inv(k)
    finite = np.isfinite(z)

    def edges(dx, dy):
        distance = np.linalg.norm(inverse[:2, :2] @ [dx, dy])
        mask = _connected(z, layer, dx, dy, distance)
        return mask[:, ::-1] if dx < 0 else mask

    tl, tr, bl, br = finite[:-1, :-1], finite[:-1, 1:], finite[1:, :-1], finite[1:, 1:]
    main = tl & br & (~(tr & bl) | (np.abs(z[:-1, :-1] - z[1:, 1:]) <= np.abs(z[:-1, 1:] - z[1:, :-1])))
    alt = tr & bl & ~main
    horizontal, vertical = edges(1, 0), edges(0, 1)
    left, right, top, bottom = vertical[:, :-1], vertical[:, 1:], horizontal[:-1], horizontal[1:]
    perimeter = top & bottom & left & right
    # At extreme corners neither collinear witness exists. Test all
    # four sides and the mixed difference of reciprocal depths instead.
    for sign, mask in ((1, main), (-1, alt)):
        connected = edges(sign, 1)
        corners = [(0, w - 2), (h - 2, 0)] if sign > 0 else [(0, 0), (h - 2, w - 2)]
        if min(w, h) == 2:
            # An image only two pixels wide has no diagonal witness on any cell.
            corners = zip(*np.nonzero(perimeter & ~connected))
        for j, i in corners:
            if perimeter[j, i] and not connected[j, i]:
                patch = z[j : j + 2, i : i + 2]
                p, q, r, s = 1 / patch.ravel()
                if abs(p + s - q - r) * patch.min() <= np.linalg.norm(inverse[:2, :2] @ [sign, 1]):
                    connected[j, i] = True
        mask &= connected
    # In optical coordinates Y increases downwards. Each face points back to the lens.
    first, second = main & bl & left & bottom, main & tr & top & right
    third, fourth = alt & tl & top & left, alt & br & bottom & right
    flags = np.stack([first | third, second | fourth], axis=-1)
    j, i, half = np.nonzero(flags)
    ids = (j * w + i).astype(np.uint32)
    offsets = np.array([[0, w, w + 1], [0, w + 1, 1], [0, w, 1], [1, w, w + 1]], np.uint32)
    return ids[:, None] + offsets[half + 2 * alt[j, i]]
