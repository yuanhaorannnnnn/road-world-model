"""Same-road appearance variants and lossless precomputed comparison plates."""

import json
from pathlib import Path
import re

from .protocol import RequestError
from .worlds import read_package
from .image_evaluation import pool


def parent_key(world, catalog):
    if not world.version:
        return None
    doc = world.manifest
    origin = doc.get("gaussian_binding") or {}
    key = origin.get("parent")
    parent = catalog.get(key)
    if not parent or not parent.version or parent is world or parent.version != origin.get("parent_version"):
        return None
    original = parent.manifest
    if any(
        original.get(k) != doc.get(k) for k in ("contact", "lidar", "spawn", "default_path", "route_length_m")
    ):
        return None
    files = (doc["contact"]["mesh"], doc["contact"]["coverage"], doc["lidar"]["surface"])
    if any(doc["derived_sha256"][k] != original["derived_sha256"][k] for k in files):
        return None

    # Calibration files can differ in formatting or in the camera/model binding.
    # The reference route must not be silently replaced under the same road.
    def route(owner):
        data = json.loads(owner.read_asset(owner.manifest["calibration"]).read())
        return data.get("route_xyz_m")

    return key if route(parent) == route(world) else None


def attach_layers(catalog, root, loader, errors):
    if root is None:
        return
    root = Path(root).resolve(strict=True)
    for path in sorted(root.glob("*/manifest.json")):
        if path.parent.name.startswith("."):
            continue
        try:
            if not path.resolve().is_relative_to(root):
                raise ValueError("layer outside its library")
            world = read_package(path.parent, loader)
            if world.key in catalog or not parent_key(world, catalog):
                raise ValueError("duplicate layer ID or mismatched road version and geometry")
            catalog[world.key] = world
        except (ValueError, KeyError, TypeError, OSError, IndexError, AttributeError, OverflowError) as exc:
            errors.append(dict(directory=path.parent.name, error=str(exc)))


def review(world):
    doc = world.manifest
    if not doc.get("fit_review"):
        raise RequestError("这个版本没有留出画面。", 404)
    saved = json.loads(world.read_asset("fit-review.json").read())
    origin = doc["gaussian_binding"]
    rgb = doc["rgb"]
    if (
        saved["schema"] != "roadworld.fit-review.v1"
        or saved["source"] != origin["parent"]
        or saved["source_version"] != origin["parent_version"]
        or saved["checkpoint_sha256"] != rgb["checkpoint_sha256"]
        or saved["fit_sha256"] != rgb["guide"]["fit_sha256"]
        or not 0 < len(saved["views"]) == doc["fit_review"]["views"] <= 10000
        or any(
            r["plate_sha256"] != doc["derived_sha256"].get(f"fit-{i:04d}.png")
            for i, r in enumerate(saved["views"])
        )
        or pool(saved["views"]) != saved["total"]
    ):
        raise ValueError("review identity or measurements differ")
    return saved


def handle(handler, params, world):
    if handler.server.server_address[0] != "127.0.0.1":
        raise RequestError("留出画面仅在本机服务可用。", 403)
    if (
        not {"world", "version"} <= params.keys()
        or set(params) - {"world", "version", "frame"}
        or any(len(v) != 1 for v in params.values())
    ):
        raise RequestError("请指定唯一的道路和版本。", 409)
    try:
        record = review(world)
        if "frame" not in params:
            return handler._json(record)
        raw = params["frame"][0]
        if not re.fullmatch("[0-9]{1,4}", raw) or int(raw) >= len(record["views"]):
            raise RequestError("留出图像序号无效。", 404)
        return handler._write(200, world.read_asset(f"fit-{int(raw):04d}.png").read(), "image/png")
    except RequestError:
        raise
    except (KeyError, IndexError, ValueError, TypeError, OSError, AttributeError) as exc:
        raise RequestError("当前渲染版本与核验记录不一致。", 409) from exc
