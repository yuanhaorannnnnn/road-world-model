"""Original crossover geometry in metric vehicle coordinates.

The authored parts are dimensioned at runtime for the box and wheel geometry.
Vehicle axes are +X forward, +Y left, and +Z up. The box centre is the origin.
"""

from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator as Curve


def unit(a):
    return a / np.maximum(1e-8, np.linalg.norm(a, axis=-1, keepdims=True))


def v3(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


# Surface material indices are shared by the camera and the inspection model.
# 0 paint, 1 glass, 2 trim, 3 tail, 4 LED, 5 dark panel, 6 brushed metal, 7 tire.
PALETTE = np.array(
    [
        [255, 255, 255],
        [38, 52, 70],
        [32, 36, 40],
        [199, 15, 21],
        [255, 103, 72],
        [14, 14, 19],
        [139, 147, 159],
        [22, 24, 27],
    ],
    dtype=np.uint8,
)


def patch(mesh, grid, kind):
    m, n = grid.shape[:2]
    u, v = np.gradient(grid, axis=(0, 1))
    normal = unit(np.cross(u, v))
    ids = np.arange(m * n).reshape(m, n)
    a, b, c, d = ids[:-1, :-1].ravel(), ids[1:, :-1].ravel(), ids[1:, 1:].ravel(), ids[:-1, 1:].ravel()
    index = np.concatenate((np.stack([a, b, c], 1), np.stack([a, c, d], 1)))
    mat = np.broadcast_to(kind, (m - 1, n - 1)).astype(int).ravel()
    mesh.append((grid.reshape(-1, 3)[index], normal.reshape(-1, 3)[index], np.r_[mat, mat]))


def seq(a, b, n):
    return np.linspace(a, b, n)


def mid(a):
    return (a[1:] + a[:-1]) * 0.5


def profile(t, xy):
    return Curve(*zip(*xy))(t)


def roof_height(xx, model):
    """Normalised longitudinal crown shared by mesh and collision sections."""
    zz = profile(
        xx,
        [
            (-1, 0.654),
            (-0.97, 0.686),
            (-0.863, 0.70),
            (-0.82, 0.733),
            (-0.50, 0.923),
            (-0.357, 0.977),
            (-0.17, 1.0),
            (0.024, 0.992),
            (0.14, 0.966),
            (0.27, 0.907),
            (0.58, 0.661),
            (0.675, 0.63),
            (0.947, 0.531),
            (1, 0.470),
        ],
    )
    # These shells are used by both measurement passes and the GLB authoring tool.
    if model != "saloon":
        shoulder_x, rear, arch_x, nose = {
            "compact": (-0.69, 0.91, 0.17, 0.555),
            "estate": (-0.865, 0.965, 0.21, 0.59),
            "van": (-0.94, 0.982, 0.49, 0.815),
        }[model]
        zz = profile(
            xx,
            [
                (-1.0, 0.654),
                (shoulder_x, rear),
                (-0.14, 1.0),
                (arch_x, 0.974),
                (nose, 0.655),
                (0.925, 0.54),
                (1.0, 0.47),
            ],
        )
    return zz


@lru_cache(maxsize=32)
def body_geometry(half_extents, axle_locations, wheel_radius, wheel_center_z, model="saloon"):
    length, half_width, height = half_extents
    ground = wheel_center_z - wheel_radius
    body_height = height - ground
    mesh = []
    # Normalised quarter sections. X length ±1, Y width ±1. Ground height 0.
    outline = [
        (-1.0, 0.825),
        (-0.978, 0.885),
        (-0.902, 0.966),
        (-0.705, 1),
        (-0.06, 0.968),
        (0.56, 0.999),
        (0.84, 0.968),
        (0.968, 0.855),
        (1, 0.719),
    ]
    belt = [
        (-1.0, 0.643),
        (-0.976, 0.681),
        (-0.88, 0.685),
        (-0.76, 0.675),
        (-0.36, 0.644),
        (0.37, 0.621),
        (0.71, 0.582),
        (0.90, 0.528),
        (1.0, 0.458),
    ]
    x = np.unique(
        np.r_[seq(-1, 1, 79), seq(-1, -0.9, 9), seq(0.9, 1, 8), -0.47, -0.46, -0.04, -0.03, 0.45, 0.46]
    )
    width = profile(x, outline)
    shoulder = profile(x, belt)
    dx = np.minimum(abs(x * length - axle_locations[0]), abs(x * length - axle_locations[1]))
    arch = np.where(
        dx < wheel_radius * 1.12,
        (wheel_radius + np.sqrt(np.maximum((wheel_radius * 1.12) ** 2 - dx**2, 0))) / body_height,
        0.113,
    )
    for side in [-1, 1]:
        base = np.minimum(arch, shoulder - 0.08)
        # rocker, door, crease and curved shoulder
        ys = np.array(
            [0.88, 0.962, 0.975, 0.979, 0.972, 0.976, 0.992, 1, 1, 0.994, 0.973, 0.926, 0.87, 0.817]
        )
        zs = np.array([0, 0.028, 0.079, 0.139, 0.32, 0.505, 0.66, 0.78, 0.86, 0.91, 0.968, 0.994, 1.0, 1.001])
        s = side * width[:, None] * (ys + np.exp(-(dx[:, None] ** 2) / 0.22) * (0.007 * zs))
        z = base[:, None] + (shoulder - base)[:, None] * zs
        mat = np.zeros((len(x) - 1, len(ys) - 1))
        mat[:, :2] = 2
        mat[
            (np.abs(mid(x) + 0.035) < 0.0055)
            | (np.abs(mid(x) - 0.455) < 0.0055)
            | (np.abs(mid(x) + 0.465) < 0.0055),
            2:10,
        ] = 5
        patch(mesh, v3(x[:, None], s, z), mat)
        # Underbody
        patch(mesh, v3(x[:, None], side * width[:, None] * [0, 0.88], 0.111), 2)
        for xa in [-0.34, 0.114]:
            a = seq(xa, xa + 0.074, 9)
            patch(
                mesh,
                v3(
                    a[:, None],
                    side * profile(a, outline)[:, None] * 1.005,
                    profile(a, belt)[:, None] - 0.093 + np.array([0, 0.012]),
                ),
                2,
            )
        # mirrors and stems
        u, t = np.meshgrid(seq(0, 2 * np.pi, 21), seq(-np.pi / 2, np.pi / 2, 13))
        patch(
            mesh,
            v3(
                0.37 + 0.048 * np.cos(u) * np.cos(t),
                side * (1.027 + 0.119 * np.sin(u) * np.cos(t)),
                0.683 + 0.031 * np.sin(t),
            ),
            np.where(mid(t[:, 0])[:, None] > 0.014, 0, 2),
        )
        patch(
            mesh,
            v3(
                0.377 + np.array([[-0.022, 0.022]]),
                side * np.array([0.865, 1.045])[:, None],
                np.array([0.612, 0.682])[:, None],
            ),
            2,
        )
    # roof and windshield continuous surface
    xx = np.unique(np.r_[seq(-1, 1, 76), -0.871, -0.831, -0.42, -0.41, -0.362, 0.121, 0.145, 0.547, 0.572])
    zz = roof_height(xx, model)
    ww = profile(xx, outline) * 0.817
    low = profile(xx, belt)
    tt = np.unique(np.r_[seq(-1, 1, 31), -0.903, -0.88, -0.836, -0.79, 0.79, 0.836, 0.88, 0.903])
    shape = 0.11 * tt**2 + 0.89 * tt**12
    bottom = low[:, None]
    z = bottom + (zz[:, None] - bottom) * (1 - shape)
    y = ww[:, None] * tt
    # upper side glass: steep final transition
    xxm, tm = mid(xx)[:, None], np.abs(mid(tt)[None, :])
    glass = (((xxm > -0.831) & (xxm < -0.41)) | ((xxm > 0.121) & (xxm < 0.547))) & (tm < 0.81)
    panoramic = (xxm > -0.362) & (xxm < 0.121) & (tm < 0.73)
    sideglass = (
        (tm > 0.897)
        & (tm < 0.999)
        & (xxm > -0.693)
        & (xxm < 0.469)
        & (np.abs(xxm + 0.04) > 0.016)
        & (np.abs(xxm + 0.47) > 0.018)
    )
    mat = np.where(glass | panoramic | sideglass, 1, 0)
    if model in ("estate", "compact"):
        rear = (xxm > -0.957) & (xxm < (-0.84 if model == "estate" else -0.63)) & (tm < 0.78)
        upper = (tm > 0.897) & (xxm < -0.505) & (xxm > -0.805)
        mat[(xxm < -0.41) & (tm < 0.89)] = 0
        mat[rear | upper] = 1
    elif model == "van":
        mat[:] = 0
        mat[(xxm > 0.495) & (xxm < 0.795) & (tm < 0.79)] = 1
        mat[(xxm > 0.135) & (xxm < 0.660) & (tm > 0.897)] = 1
        mat[(xxm < -0.954) & (tm < 0.72) & (tm > 0.042)] = 1
        mat[(xxm < 0.125) & (tm > 0.889) & (np.abs(xxm - 0.111) < 0.02)] = 2
    if model == "saloon":
        mat[((xxm < -0.831) & (xxm > -0.871)).ravel()] = 2
    patch(mesh, v3(xx[:, None], y, z), mat)
    if model == "estate":
        # Low-profile roof rails, following the camber of the actual roof.
        rail = seq(-0.776, 0.146, 28)
        arc = seq(0, 2 * np.pi, 10)
        for side in (-1, 1):
            a = 0.756 + 0.019 * np.sin(arc)
            base_z = np.interp(rail, xx, low)[:, None]
            roof = base_z + (np.interp(rail, xx, zz)[:, None] - base_z) * (1 - 0.11 * a**2 - 0.89 * a**12)
            patch(
                mesh,
                v3(
                    rail[:, None],
                    side * np.interp(rail, xx, ww)[:, None] * a,
                    roof + 0.009 + 0.008 * np.cos(arc),
                ),
                6,
            )

    # fascia, bumper, wing and lamps
    def heel(h):
        return profile(
            h,
            [
                (0.109, -0.935),
                (0.166, -0.964),
                (0.232, -0.982),
                (0.30, -0.995),
                (0.376, -0.998),
                (0.442, -0.986),
                (0.513, -0.989),
                (0.55, -1.003),
                (0.588, -0.996),
                (0.64, -0.99),
                (0.68, -0.985),
            ],
        )

    def panel(ay, h, kind, offset=0.0):
        a = np.array(ay)[None, :]
        z = np.asarray(h)[:, None] + 0.016 * a**2
        patch(mesh, v3(heel(z) + 0.011 * a * a + 0.057 * a**8 - offset, a * 0.911, z), kind)

    a = seq(-1, 1, 39)
    h = np.unique(
        np.r_[seq(0.11, 0.655, 30), 0.156, 0.211, 0.242, 0.252, 0.268, 0.314, 0.519, 0.58, 0.602, 0.62, 0.643]
    )
    panel(a, h, np.where(mid(h)[:, None] < 0.229, 2, 0))
    panel(a, [0.49, 0.514, 0.551, 0.575], 2, 0.006)
    panel(a, [0.536, 0.545, 0.554], 3, 0.014)
    panel(a, [0.539, 0.543], 4, 0.016)
    panel(a, [0.621, 0.632, 0.642], 2, 0.019)
    panel(seq(-0.35, 0.35, 25), [0.302, 0.398], 5, 0.016)
    panel(seq(-0.297, 0.297, 19), [0.31, 0.39], 2, 0.021)
    for side in [-1, 1]:
        panel(seq(0.6, 0.964, 21) * side, [0.514, 0.524], 3, 0.014)
        panel(seq(0.912, 0.968, 6) * side, [0.45, 0.52, 0.552], 3, 0.012)
        panel(seq(0.7, 0.889, 9) * side, [0.242, 0.258], 3, 0.005)
        panel(seq(0.44, 0.875, 13) * side, [0.157, 0.204], 5, 0.013)
        for i in range(5):
            q = 0.64 + i * 0.045
            panel(seq(q, q + 0.021, 3) * side, [0.515, 0.531], 4, 0.019)
        for i in range(3):
            panel(seq(0.14 + i * 0.078, 0.152 + i * 0.078, 3) * side, [0.126, 0.209], 5, 0.012)
    # short rear marks, centre registration plate
    for i in range(7):
        q = (i - 3) * 0.05
        panel([q - 0.012, q + 0.012], [0.445, 0.46], 6, 0.006)
    for i in range(9):
        q = (i - 4) * 0.047
        panel([q - 0.009, q + 0.009], [0.338, 0.366], 6, 0.023)
    # front
    u, t = np.meshgrid(seq(-1, 1, 37), seq(0.11, 0.462, 12))
    patch(
        mesh,
        v3(1.004 - 0.055 * u**6 - 0.029 * (t - 0.32) ** 2, u * 0.874, t),
        np.where(mid(t[:, 0])[:, None] < 0.23, 2, 0),
    )
    for side in [-1, 1]:
        patch(
            mesh,
            v3(
                1.01 - 0.052 * np.array([0.5, 0.73, 0.96])[None, :] ** 6,
                side * np.array([0.5, 0.73, 0.96])[None, :] * 0.87,
                np.array([0.396, 0.431])[:, None],
            ),
            6,
        )
    triangles, normals, materials = (np.concatenate(p) for p in zip(*mesh))
    dims = np.array([length, half_width, body_height])
    triangles = triangles * dims + [0, 0, ground]
    return triangles.astype(np.float32), unit(normals / dims).astype(np.float32), materials.astype(np.int8)


RUBBER = (28, 30, 32)
TRIM = (40, 42, 44)
CHROME = (142, 149, 154)


class _Mesh:
    def __init__(self):
        self.triangles = []
        self.colors = []

    def polygon(self, vertices, color, *, reverse=False):
        for i in range(1, len(vertices) - 1):
            triangle = (vertices[0], vertices[i], vertices[i + 1])
            self.triangles.append(triangle[::-1] if reverse else triangle)
            self.colors.append(color)

    def arrays(self):
        return (
            np.asarray(self.triangles, dtype=np.float32),
            np.asarray(self.colors, dtype=np.uint8),
        )


def _join_sections(mesh, sections, material, *, caps=None):
    # Each authored ring already has its outward winding.
    for index, (a, b) in enumerate(zip(sections, sections[1:])):
        for j in range(len(a)):
            k = (j + 1) % len(a)
            mesh.polygon((a[j], b[j], b[k], a[k]), material(index, j))
    if caps is not None:
        mesh.polygon(sections[0], caps)
        mesh.polygon(sections[-1][::-1], caps)


@lru_cache(maxsize=32)
def wheel_geometry(radius, half_width):
    mesh = _Mesh()
    n = 32
    angle = np.arange(n) * (2.0 * np.pi / n)
    rings = [
        (radius * 0.70, -half_width),
        (radius * 0.93, -half_width),
        (radius, -half_width * 0.57),
        (radius, half_width * 0.57),
        (radius * 0.93, half_width),
        (radius * 0.70, half_width),
    ]
    sections = [list(zip(r * np.cos(angle), [y] * n, r * np.sin(angle), strict=True)) for r, y in rings]
    _join_sections(mesh, sections, lambda ring, edge: RUBBER if ring != 2 or edge % 2 else (33, 34, 36))
    for side in (-1, 1):
        y = side * half_width
        center = (0.0, y, 0.0)
        rim = sections[0] if side == -1 else sections[-1]
        for j in range(n):
            k = (j + 1) % n
            mesh.polygon((center, rim[j], rim[k]), CHROME if j % 2 else (87, 93, 100), reverse=side == 1)
            if j % 4:
                # Five physical spokes on each face, with recessed openings.
                inner = (rim[j][0] * 0.25, y * 1.01, rim[j][2] * 0.25)
                outer_a = (rim[j][0] * 0.87, y * 1.01, rim[j][2] * 0.87)
                outer_b = (rim[k][0] * 0.87, y * 1.01, rim[k][2] * 0.87)
                mesh.polygon((inner, outer_a, outer_b), (48, 52, 58), reverse=side == 1)
    return mesh.arrays()
