"""Build reusable woody skeletons with Blender 4.3+ Geometry Nodes.

Run in the isolated bpy environment after arbor.prepare and before compile_trees.
The evaluated mesh and its normals feed both GLB and Cycles. No camera tricks.
"""

import argparse
from pathlib import Path

import bpy
import numpy as np


if __package__:
    from .sweep_blender import evaluated, sweep
else:
    from sweep_blender import evaluated, sweep


def branches(label, data, counts, sides):
    return evaluated(sweep(label, data, counts, sides))


def build(root, blend=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for file in sorted(root.glob("*-growth.npz")):
        data = np.load(file)
        name = file.stem.rsplit("-", 1)[0]
        result = {}
        for tier, sides in enumerate((8, 6, 5)):
            v, t, n = branches(f"{name} LOD {tier}", data[f"curve{tier}"], data[f"counts{tier}"], sides)
            result[f"v{tier}"] = v
            result[f"t{tier}"] = t
            result[f"n{tier}"] = n
        np.savez(root / f"{name}-wood.npz", **result)
        print(name, [len(result[f"t{i}"]) for i in range(3)], "triangles")
    if blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(blend.resolve()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--blend", type=Path)
    args = p.parse_args()
    build(args.root, args.blend)
