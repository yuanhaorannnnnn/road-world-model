"""Original crossover geometry in metric vehicle coordinates.

The authored parts are dimensioned at runtime for the box and wheel geometry.
Vehicle axes are +X forward, +Y left, and +Z up. The box centre is the origin.
"""

from functools import lru_cache

import numpy as np


PAINT = (255, 255, 255)
GLASS = (47, 63, 73)
RUBBER = (28, 30, 32)
TRIM = (40, 42, 44)
CHROME = (142, 149, 154)
TAIL = (188, 23, 28)
HEAD = (202, 216, 223)
PLATE = (150, 157, 161)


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


def _shell(mesh, sections, lower_body, part):
    # Points go clockwise around the section when viewed from +X.
    for index, (a, b) in enumerate(zip(sections, sections[1:])):
        for j in range(len(a)):
            k = (j + 1) % len(a)
            mesh.polygon((a[j], b[j], b[k], a[k]), part(index, j))
    mesh.polygon(sections[0], lower_body)
    mesh.polygon(sections[-1][::-1], lower_body)


@lru_cache(maxsize=32)
def body_geometry(half_extents, axle_locations, wheel_radius, wheel_center_z):
    length, width, height = half_extents
    mesh = _Mesh()

    def point(x, y, z):
        return (x * length, y * width, (2.0 * z - 1.0) * height)

    # Fastback silhouette, with a wide rear shoulder and a tapered hood.
    x_profile = np.array([-1.0, -0.97, -0.88, -0.68, -0.25, 0.28, 0.53, 0.78, 0.94, 0.99, 1.0])
    shoulder = np.array([.52, .61, .64, .65, .66, .665, .655, .61, .58, .54, .46])
    width_profile = np.array([.865, .92, .97, 1.0, .96, .96, .99, 1.0, .95, .81, .72])
    arch_width = wheel_radius * 1.11
    skirt = np.clip((wheel_center_z - wheel_radius * .15 + height) / (2 * height), .035, .235)
    samples = {float(x) for x in x_profile}
    for axle in axle_locations:
        for sample in np.linspace(axle - arch_width, axle + arch_width, 9):
            if -length < sample < length:
                samples.add(sample / length)

    sections = []
    for x in sorted(samples):
        upper = float(np.interp(x, x_profile, shoulder))
        w = float(np.interp(x, x_profile, width_profile))
        dx = min(abs(x * length - axle) for axle in axle_locations)
        arch = wheel_center_z + height + np.sqrt(max(0, arch_width**2 - dx**2))
        lower = min(upper - .045, max(skirt, arch / (2 * height))) if dx < arch_width else skirt
        sections.append([
            point(x, -w * .77, skirt), point(x, -w * .98, lower),
            point(x, -w, upper - .085), point(x, -w * .79, upper),
            point(x, w * .79, upper), point(x, w, upper - .085),
            point(x, w * .98, lower), point(x, w * .77, skirt),
        ])
    _shell(mesh, sections, PAINT, lambda _index, edge: TRIM if edge in (0, 6, 7) else PAINT)

    def door_points(side, x0, x1, z0, z1):
        panel = []
        for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1)):
            upper = np.interp(x, x_profile, shoulder) - .085
            w = np.interp(x, x_profile, width_profile)
            side_width = (.98 + .02 * (z - skirt) / (upper - skirt)) * w
            panel.append(point(x, side * (side_width + .006), z))
        return panel

    for side in (-1, 1):
        for x in (-.49, -.056, .443):
            mesh.polygon(door_points(side, x, x + .006, skirt + .038, .552),
                         (51, 61, 65), reverse=side == 1)
        for x in (-.435, -.002):
            mesh.polygon(door_points(side, x, x + .077, .520, .534), CHROME, reverse=side == 1)
        mesh.polygon(door_points(side, -.43, .441, skirt + .033, skirt + .058), TRIM, reverse=side == 1)


    # Glass is part of the same silhouette with colour breaks along its pillars.
    cabin_sections = [
        (-.79, .738, .655, .63, .675),
        (-.55, .742, .65, .62, .868),
        (-.38, .748, .655, .58, .97),
        (-.18, .75, .663, .565, 1.0),
        (.02, .746, .67, .558, .996),
        (.20, .737, .67, .532, .971),
        (.34, .728, .668, .49, .907),
        (.55, .732, .654, .66, .676),
    ]
    sections = [
        [point(x, -w, sill), point(x, -roof_width, roof_height),
         point(x, roof_width, roof_height), point(x, w, sill)]
        for x, w, sill, roof_width, roof_height in cabin_sections
    ]

    def cabin_color(segment, edge):
        if edge == 3:
            return TRIM
        if edge == 1:
            return GLASS if segment in (0, 1, 6) else PAINT
        return PAINT if segment in (0, 6) else GLASS

    _shell(mesh, sections, PAINT, cabin_color)

    # A raised fin and two mounting surfaces are actual roof geometry.
    fin = [
        point(-.28, -.041, .985), point(-.28, .041, .985),
        point(-.03, .014, .995), point(-.03, -.014, .995),
    ]
    tip = point(-.21, 0, 1.04)
    for a, b in zip(fin, fin[1:] + fin[:1], strict=True):
        mesh.polygon((a, b, tip), TRIM)

    # The beltline gives the rear glass, quarter panels and pillars readable edges.
    for side in (-1, 1):
        points = [point(x, side * (w + .013), sill + .008) for x, w, sill, _, _ in cabin_sections]
        low = [point(x, side * (w + .01), sill - .009) for x, w, sill, _, _ in cabin_sections]
        for i in range(len(points) - 1):
            mesh.polygon((points[i], points[i + 1], low[i + 1], low[i]), TRIM, reverse=side == 1)
        for i in (2, 4):
            x, w, sill, roof_width, roof_height = cabin_sections[i]
            mesh.polygon((
                point(x - .021, side * (w + .005), sill),
                point(x + .025, side * (w + .005), sill),
                point(x + .014, side * (roof_width + .006), roof_height),
                point(x - .027, side * (roof_width + .006), roof_height),
            ), TRIM, reverse=side == 1)
        mesh.polygon((
            point(.36, side * .79, .70), point(.53, side * .97, .70),
            point(.49, side * .97, .746), point(.32, side * .78, .735),
        ), PAINT, reverse=side == 1)

    def rear_panel(x, corners, color):
        mesh.polygon([point(x, y, z) for y, z in corners], color, reverse=True)

    rear_panel(-1.003, [(-.785, .473), (.785, .473), (.805, .513), (-.805, .513)], (55, 33, 36))
    rear_panel(-1.005, [(-.62, .493), (.62, .493), (.62, .506), (-.62, .506)], (181, 39, 45))
    for side in (-1, 1):
        rear_panel(-1.006, [(side * y, z) for y, z in (
            (.51, .481), (.773, .483), (.788, .512), (.51, .511),
        )][::side], TAIL)
        rear_panel(-1.007, [(side * y, z) for y, z in (
            (.55, .497), (.739, .497), (.751, .508), (.55, .508),
        )][::side], (249, 62, 64))
    rear_panel(-1.002, [(-.663, skirt + .019), (.663, skirt + .019),
                        (.738, skirt + .111), (-.738, skirt + .111)], TRIM)
    for side in (-1, 1):
        rear_panel(-1.003, [(side * y, z) for y, z in (
            (.59, skirt + .119), (.78, skirt + .119), (.79, skirt + .14), (.59, skirt + .14),
        )][::side], (147, 39, 38))
        rear_panel(-1.004, [(side * y, z) for y, z in (
            (.43, skirt + .039), (.61, skirt + .039), (.65, skirt + .071), (.44, skirt + .071),
        )][::side], (79, 84, 87))
    rear_panel(-1.001, [(-.263, .322), (.263, .322), (.263, .408), (-.263, .408)], (19, 21, 23))
    rear_panel(-1.003, [(-.229, .334), (.229, .334), (.229, .399), (-.229, .399)], PLATE)
    for marker in (-.148, -.095, -.041, .027, .081, .135):
        rear_panel(-1.005, [(marker, .348), (marker + .027, .348),
                             (marker + .027, .384), (marker, .384)], (91, 99, 109))
    rear_panel(-1.003, [(-.055, .455), (.055, .455), (.035, .474), (-.035, .474)], CHROME)

    for side in (-1, 1):
        mesh.polygon([point(x, side * y, z) for x, y, z in (
            (.955, .76, .52), (.951, .93, .532), (.989, .746, .492), (.995, .64, .492),
        )], HEAD, reverse=side == -1)
    return mesh.arrays()


@lru_cache(maxsize=32)
def wheel_geometry(radius, half_width):
    mesh = _Mesh()
    n = 20
    angle = np.arange(n) * (2.0 * np.pi / n)
    rings = [
        (radius * .70, -half_width),
        (radius * .93, -half_width),
        (radius, -half_width * .57),
        (radius, half_width * .57),
        (radius * .93, half_width),
        (radius * .70, half_width),
    ]
    sections = [
        list(zip(r * np.cos(angle), [y] * n, r * np.sin(angle), strict=True))
        for r, y in rings
    ]
    for index, (a, b) in enumerate(zip(sections, sections[1:])):
        for j in range(n):
            k = (j + 1) % n
            color = RUBBER if index != 2 or j % 2 else (33, 34, 36)
            mesh.polygon((a[j], b[j], b[k], a[k]), color)
    for side in (-1, 1):
        y = side * half_width
        center = (0.0, y, 0.0)
        rim = sections[0] if side == -1 else sections[-1]
        for j in range(n):
            k = (j + 1) % n
            mesh.polygon((center, rim[j], rim[k]), CHROME if j % 2 else (87, 93, 100), reverse=side == 1)
            if j % 4:
                # Five physical spokes on each face, with recessed openings.
                inner = (rim[j][0] * .25, y * 1.01, rim[j][2] * .25)
                outer_a = (rim[j][0] * .87, y * 1.01, rim[j][2] * .87)
                outer_b = (rim[k][0] * .87, y * 1.01, rim[k][2] * .87)
                mesh.polygon((inner, outer_a, outer_b), (48, 52, 58), reverse=side == 1)
    return mesh.arrays()
