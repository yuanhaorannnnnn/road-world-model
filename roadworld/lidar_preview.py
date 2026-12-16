"""Plot a delivered LiDAR scan in the ego heading at scan start."""

from collections import Counter
from io import BytesIO
from math import hypot

from PIL import Image, ImageDraw


def png(scan):
    image = Image.new("RGB", (400, 290), "#101921")
    draw = ImageDraw.Draw(image)
    center_x, center_y = 200, 136
    max_range = scan["max_range_m"]
    scale = 108 / max_range
    for fraction in (1 / 3, 2 / 3, 1):
        radius = 108 * fraction
        draw.ellipse(
            (center_x - radius, center_y - radius, center_x + radius, center_y + radius), outline="#344954"
        )
    draw.line((center_x, 29, center_x, 242), fill="#2c414c")
    draw.line((92, center_y, 308, center_y), fill="#2c414c")
    draw.text((center_x, 11), "FORWARD", fill="#b6cad4", anchor="mt")
    draw.text((318, center_y), f"{max_range:g} m", fill="#b6cad4", anchor="lm")
    draw.polygon(((center_x, center_y - 4), (center_x - 4, center_y + 4), (center_x + 4, center_y + 4)), "#e2edf1")

    origin = scan["origins_world_m"][0]
    body = scan["world_from_ego_at_start"]
    forward_x, forward_y = body[0][0], body[1][0]
    length = hypot(forward_x, forward_y)
    forward_x, forward_y = forward_x / length, forward_y / length
    counts = Counter(scan["status"])
    actors = 0
    physical = scan.get("lidar_mode") == "physical"
    for i, (status, point, actor) in enumerate(zip(scan["status"], scan["points_world_m"], scan["hit_actor_ids"])):
        if status != "hit":
            continue
        dx, dy = point[0] - origin[0], point[1] - origin[1]
        x = center_x + scale * (forward_y * dx - forward_x * dy)
        y = center_y - scale * (forward_x * dx + forward_y * dy)
        radius = 2 if actor else 1
        actors += bool(actor)
        color = (255, 181, 121) if actor else (98, 215, 221)
        if physical:
            color = tuple(round(c * (.48 + .52 * scan["intensities"][i])) for c in color)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    label = f"Physical LiDAR  |  {counts['raydrop']} dropped" if physical else "Geometry LiDAR"
    category = "vehicle hits" if physical else "front vehicle"
    draw.text(
        (12, 252), f"{label}  |  {counts['hit']} hits  |  {actors} {category}", fill="#b6cad4"
    )
    draw.text(
        (12, 272), f"{counts['unknown_coverage']} unknown  |  {counts['outside_valid_domain']} outside",
        fill="#a9bbc2",
    )
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()
