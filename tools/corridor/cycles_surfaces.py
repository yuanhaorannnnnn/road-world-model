"""World-coordinate PBR materials for road meshes and instanced trees.

Spacing is in metres. All lighting is synthetic and is never baked into the
observed texture or engineering layer.
"""

from __future__ import annotations

import bpy


def node(tree, kind, **kw):
    ob = tree.nodes.new("ShaderNode" + kind)
    for key, val in kw.items():
        setattr(ob, key, val)
    return ob


def inputs(tree, ob, pairs):
    for k, value in pairs:
        if isinstance(value, bpy.types.NodeSocket):
            tree.links.new(value, ob.inputs[k])
        else:
            ob.inputs[k].default_value = value
    return ob


def mix(tree, a, b, factor=1.0, mode="MULTIPLY"):
    m = node(tree, "MixRGB", blend_type=mode)
    return inputs(tree, m, [(0, factor), (1, a), (2, b)]).outputs[0]


def tint(color):
    return tuple(float(a) for a in color[:3]) + (1.0,)


def load(path, linear=False):
    img = bpy.data.images.load(str(path), check_existing=True)
    if linear:
        img.colorspace_settings.name = "Non-Color"
    return img


# key, resolution, horizontal/vertical span of the map, colour gain, normal gain
SAMPLES = {
    "Asphalt": ("clean_asphalt", 2, (3.21, 3.21), (1.04, 1.065, 1.07), 0.56),
    "Repair": ("worn_asphalt", 2, (3.88, 3.88), (1.35, 2.08, 3.26), 0.43),
    "Aged": ("asphalt_02", 2, (5.53, 5.53), (0.674, 0.706, 0.81), 0.44),
    "Sidewalk": ("clean_asphalt", 2, (2.44, 2.44), (2.99, 2.963, 2.929), 0.385),
    "Ballast": ("gravel_stones", 2, (1.87, 1.87), (1.33, 1.32, 1.34), 0.94),
    "Shingle": ("gravel_stones", 2, (1.87, 1.87), (1.42, 1.37, 1.34), 1.08),
    "Paving": ("concrete_pavement", 1, (2.52, 2.52), (1.184, 1.27, 1.49), 0.53),
    "Bark": ("bark_brown_02", 1, (1.14, 1.568), (0.915, 1.029, 1.11), 0.672),
    "Grass": ("aerial_grass_rock", 1, (4.65, 4.65), (0.479, 1.051, 1.33), 0.588),
    "Timber": ("brown_planks_04", 1, (1.72, 1.72), (1.0, 0.96, 0.91), 0.614),
}


class Graph:
    def __init__(self, tree, coords, root):
        self.tree, self.root = tree, root
        self.P = coords
        self.N = node(tree, "NewGeometry").outputs["Normal"]

    def shader(self, kind, *arguments, **params):
        return inputs(self.tree, node(self.tree, kind, **params), list(enumerate(arguments))).outputs[0]

    def vec(self, op, *args):
        return self.shader("VectorMath", *args, operation=op)

    def scalar(self, op, *args):
        return self.shader("Math", *args, operation=op)

    def noise(self, scale, detail=4.0):
        return inputs(
            self.tree,
            node(self.tree, "TexNoise"),
            [(0, self.P), ("Scale", scale), ("Roughness", 0.608), ("Detail", detail)],
        ).outputs["Fac"]

    def remap(self, x, a, b, u, v):
        return self.shader("MapRange", x, a, b, u, v)

    def splits(self, vec):
        return tuple(inputs(self.tree, node(self.tree, "SeparateXYZ"), [(0, vec)]).outputs)

    def dot(self, a, b):
        return inputs(
            self.tree, node(self.tree, "VectorMath", operation="DOT_PRODUCT"), [(0, a), (1, b)]
        ).outputs["Value"]

    def plane(self, name, horizontal, vertical):
        """Use the same world projection for colour, roughness and tangent normal."""
        key, n, span, gain, strength = SAMPLES[name]
        u, v = self.dot(self.P, horizontal), self.dot(self.P, vertical)
        uv = self.shader(
            "CombineXYZ", self.scalar("DIVIDE", u, span[0]), self.scalar("DIVIDE", v, span[1]), 0.0
        )

        def tex(channel):
            img = load(self.root / f"{key}_{channel}_{n}k.jpg", channel != "diff")
            return self.shader("TexImage", uv, image=img)

        color = self.vec("MULTIPLY", tex("diff"), gain)
        rough = tex("rough")
        tx, ty, _ = self.splits(self.vec("SUBTRACT", tex("nor_gl"), (0.5, 0.5, 0.5)))
        dx = self.vec("MULTIPLY", horizontal, tx)
        dy = self.vec("MULTIPLY", vertical, ty)
        gradient = self.vec("MULTIPLY", self.vec("ADD", dx, dy), (strength * 2.0,) * 3)
        return color, rough, gradient

    def triplanar(self, name):
        # Upper tree geometry shares the same model under many transforms.
        # Evaluate all three planes on the final instance in world space.
        x, y, z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        planes = [self.plane(name, u, v) for u, v in [(y, z), (x, z), (x, y)]]
        weights = self.vec("MULTIPLY", self.N, self.N)
        weights = self.vec("MULTIPLY", weights, weights)
        weights = self.vec("DIVIDE", weights, self.dot(weights, (1.0, 1.0, 1.0)))
        w = self.splits(weights)

        def combine(samples):
            a, b, c = [self.vec("MULTIPLY", s, i) for s, i in zip(samples, w)]
            return self.vec("ADD", self.vec("ADD", a, b), c)

        return tuple(combine(samples) for samples in zip(*planes))

    def blend(self, first, second, mask):
        # MixRGB is intended for RGB. Vector gradients carry negative values.
        def separate(a, b):
            return self.vec("ADD", a, self.vec("MULTIPLY", self.vec("SUBTRACT", b, a), mask))

        return tuple(separate(a, b) for a, b in zip(first, second))

    def pavement(self, name):
        f = (1.0, 0.0, 0.0)
        g = (0.0, 1.0, 0.0)
        if not (
            self.root
            / ("clean_asphalt_diff_2k.jpg" if name != "Paving" else "concrete_pavement_diff_1k.jpg")
        ).is_file():
            return self.plane("Aged", f, g)
        base = self.plane(name, f, g)
        if name != "Asphalt":
            return base
        # Continuous masks across mesh and tile boundaries. Restrict fissures
        # to irregular patches instead of stamping the same scar at intervals.
        old = self.plane("Aged", (0.96, 0.28, 0.0), (-0.28, 0.96, 0.0))
        new = self.plane("Repair", (0.6, -0.8, 0.0), (0.8, 0.6, 0.0))
        mask = self.noise(0.137, 5.5)
        patch = self.remap(mask, 0.261, 0.491, 0.785, 0.0)
        wear = self.remap(mask, 0.464, 0.697, 0.0, 0.789)
        return self.blend(self.blend(base, new, patch), old, wear)

    def normal(self, tangent):
        # Project onto the tangent plane of the geometric normal. R + G is
        # not a height field. Adding derivatives of those channels creates
        # false ringing in the sun reflection on a smooth road.
        dot = self.dot(tangent, self.N)
        local = self.vec("SUBTRACT", tangent, self.vec("MULTIPLY", dot, self.N))
        return inputs(
            self.tree,
            node(self.tree, "VectorMath", operation="NORMALIZE"),
            [(0, self.vec("ADD", self.N, local))],
        )


def ground_shader(tree, coords, root, name, swatch):
    g = Graph(tree, coords, root)
    road = name in {"Asphalt", "Sidewalk", "Paving"}
    color, rough, tangent = g.pavement(name) if road else g.triplanar(name)
    color = mix(tree, color, swatch, 0.036 if road else 0.083, "MIX")
    if name == "Grass":
        meadow = g.remap(g.noise(0.157), 0.299, 0.731, 0.0, 1.0)
        green = mix(tree, (0.046, 0.082, 0.021, 1.0), (0.141, 0.178, 0.048, 1.0), meadow, "MIX")
        color = mix(tree, color, green, 0.57, "MIX")
    if name == "Bark":
        lichen = g.remap(g.noise(3.4), 0.517, 0.887, 0.0, 1.0)
        color = mix(tree, color, mix(tree, (1.1, 1.03, 0.97, 1.0), (0.72, 1.27, 0.84, 1.0), lichen, "MIX"))
    shade = g.remap(g.noise(0.143 if road else 0.67, 5.0), 0.31, 0.71, 0.741, 1.191)
    fine = g.remap(g.noise(1.35), 0.272, 0.694, 0.858, 1.156)
    color = mix(tree, mix(tree, color, shade), fine)
    roughness = g.remap(rough, 0.0, 1.0, 0.362 if name == "Asphalt" else 0.478, 0.965)
    return color, roughness, g.normal(tangent)
