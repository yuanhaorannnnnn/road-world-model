"""Select a complete cut in the photographic quadtree; never stack levels."""
from __future__ import annotations

from .geometry import distance


def select(catalogue, eyes, limits=(1650.,685.,355.,174.,86.)):
    """A covering set shared by all views in a plate. Distances are horizontal."""
    def visit(label, level):
        row = catalogue["nodes"][label]
        d = min(distance(row["box"],xy) for xy in eyes)
        if level==10 and d>limits[0]:
            return
        if row["children"] and d<limits[level-9]:
            for child in row["children"]:
                yield from visit(child, level+1)
            return
        tiers = row["levels"]
        candidate = tiers[0]
        for choice in tiers[1:]:
            if d<limits[choice["level"]-10]:
                candidate = choice
        yield candidate
    for root in catalogue["roots"]:
        yield from visit(root,10)


# All distances are horizontal metres. Keep the streaming guard bands outside
# the last nonzero sample, including on very large tiles straddling a ring.
TREE = (55., 80.)
DISTRICT = (185., 235.)
SURVEY = (760., 840.)
MODEL_CULL = DISTRICT[1] + 25.
PHOTO_CULL = SURVEY[1] + 25.


def driving_cut(survey):
    """Fixed complete cut through L12, falling back to each terminal parent.

    Refining on *nearest* box distance can switch a visible far corner even
    when the nearest corner is hidden. Only frustum/range cull this cut.
    """
    def visit(label):
        node = survey["nodes"][label]
        if node["children"]:
            for child in node["children"]:
                yield from visit(child)
        else:
            yield node["levels"][0]

    for root in survey["roots"]:
        yield from visit(root)


def tree_tiers(distance_m):
    """(tier, signed threshold). Negative selects the inverse of the same mask."""
    lo, hi = TREE
    if distance_m <= lo:
        return ((1, 1.),)
    if distance_m >= hi:
        return ((2, 1.),)
    t = (hi - distance_m) / (hi - lo)
    weight = t * t * (3. - 2. * t)
    return ((1, weight), (2, -weight))
