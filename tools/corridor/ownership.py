"""Per-primitive triangle ranges for reversible building inspection.

A draw call can contain one material for several buildings. Keep contiguous
triangle runs as material batches split across texture pages. Geometry,
triangle order and the rendering budget do not depend on this metadata.
"""

from collections import defaultdict, deque


class Owners:
    def __init__(self):
        self.runs = defaultdict(deque)

    def watch(self, buildings, builder, walls, roofs):
        """Record an end boundary even when a specialist uses 'continue'."""
        offsets = defaultdict(int)
        for building in buildings:
            yield building
            owner = building.key if building.category.startswith("BB") else None
            for name, batches in builder.items.items():
                if name in ("Facade", "Roof"):
                    raise ValueError("Projected sheets and solid materials need distinct names")
                count = sum(len(row[1]) for row in batches[offsets[name] :])
                offsets[name] = len(batches)
                if count:
                    self.runs[name].append((count, owner))
            for name, pages in (("Facade", walls), ("Roof", roofs)):
                count = sum(len(row[0]) // 3 for row in pages[offsets[name] :])
                offsets[name] = len(pages)
                if count:
                    self.runs[name].append((count, owner))

    def attach(self, model):
        for part in model.parts:
            label = model.materials[part["material"]]["name"]
            if label == "Foliage":  # cards from the plant atlas cannot identify a solid
                continue
            output = []
            length = model.bin.accessors[part["indices"]]["count"] // 3
            cursor = 0
            runs = self.runs[label]
            while cursor < length:
                if not runs:
                    raise ValueError(f"Missing geometry ownership for {label}")
                count, owner = runs.popleft()
                taken = min(count, length - cursor)
                if owner:
                    output.append([cursor, cursor + taken, owner])
                cursor += taken
                if taken < count:
                    runs.appendleft((count - taken, owner))
            if output:
                part.setdefault("extras", {})["building_spans"] = output
        if any(self.runs.values()):
            raise ValueError("The geometry writer dropped a tracked triangle range")
