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
