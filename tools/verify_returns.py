"""Check raw-point projection and an alternative depth without rendering.

Add --world and --source to reconstruct the fitting subset from the original
NPZ or PLY sequence. This recomputes the nearest hit over *all* candidate
points independently, including misses. Without those arguments only the
delivered records and their projections can be checked.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.returns import THRESHOLD, VERTEX, check_index, header, index_bytes
from roadworld.scene import file_sha256
from tools.verify_observation import read_view


def decoded(path):
    names = {"returns.ply", "alternative.f32", "source.json", "view.zip"}
    with ZipFile(path) as z:
        if (
            set(z.namelist()) != names | {"comparison.json"}
            or len(z.namelist()) != 5
            or sum(f.file_size for f in z.infolist()) > 384 * 1024**2
        ):
            raise ValueError("invalid projection archive")
        result = json.loads(z.read("comparison.json"))
        parts = {name: z.read(name) for name in names}
    if result["schema"] != "roadworld.return-check.v1" or result["sha256"] != {
        name: sha256(raw).hexdigest() for name, raw in parts.items()
    }:
        raise ValueError("unexpected version or payload digest")
    return result, parts


def project(points, view):
    """Vectorized reference without homogeneous division near the camera."""
    p = view.pose
    optical = (points - p[:3, 3]) @ p[:3, :3]
    z = optical[:, 2]
    k = view.k
    uv = optical[:, :2] * np.diag(k)[:2] / np.where(z > 0.1, z, 1)[:, None] + k[:2, 2]
    good = (z > 0.1) & np.all(uv >= 0, axis=1) & np.all(uv < view.z.shape[::-1], axis=1)
    return z, uv, good


def winners(points, box, view, mask):
    h, w = view.z.shape
    depths = np.full(h * w, np.inf)
    result = np.full(h * w, -1, dtype=np.int64)
    for start in range(0, len(points), 200000):
        chunk = points[start : start + 200000]
        ids = np.flatnonzero(((chunk >= box[0]) & (chunk < box[1])).all(1))
        z, uv, good = project(chunk[ids], view)
        select = np.flatnonzero(good)
        u, v = np.floor(uv[select]).astype(np.int64).T
        visible = mask[v, u]
        pixel = (v * w + u)[visible]
        select = select[visible]
        # Sort by pixel, depth, original order. Earlier blocks win exact ties.
        order = np.lexsort((z[select], pixel))
        if not len(order):
            continue
        index = order[np.r_[True, np.diff(pixel[order]) != 0]]
        p = pixel[index]
        q = select[index]
        closer = z[q] < depths[p]
        depths[p[closer]] = z[q[closer]]
        result[p[closer]] = start + ids[q[closer]]
    return result


def compare_source(world, source, raw, view, mask, pixels, indices, xyz):
    from tools.prepare_returns import fitted

    key, ver, points, bounds, frames = fitted(world, source)

    class Digest:
        def __init__(self):
            self.digest = sha256()

        def write(self, block):
            self.digest.update(block)
            return len(block)

    buf = Digest()
    np.save(buf, points, allow_pickle=False)
    if raw != index_bytes(key, ver, buf.digest.hexdigest(), len(points), bounds, frames):
        raise ValueError("original fit points or version differ")
    hits = winners(points, np.asarray(bounds), view, mask)
    if (
        not np.array_equal(np.flatnonzero(hits >= 0), pixels)
        or not np.array_equal(indices, hits[pixels])
        or not np.array_equal(xyz, points[indices])
    ):
        raise ValueError("projection incomplete or nearest fit point differs")


def verify(bundle, *, world=None, source=None, original=None):
    if (world is None) != (source is None):
        raise ValueError("give both --world and --source")
    summary, files = decoded(bundle)
    view = read_view(BytesIO(files["view.zip"]))
    if original and file_sha256(original) != summary["sha256"]["view.zip"]:
        raise ValueError("different view ZIP")
    if (
        view.manifest != summary["view_json_sha256"]
        or view.info["world"] != summary["world"]
        or view.info["version"] != summary["version"]
        or view.info["renderer"]["provider"] != "projective"
        or view.k[0, 1] != 0
        or view.k[1, 0] != 0
        or min(view.k[0, 0], view.k[1, 1]) <= 0
    ):
        raise ValueError("expected the matching calibrated projective view")
    fit = json.loads(files["source.json"])
    check_index(fit, summary["world"], summary["version"])
    h, w = view.z.shape
    mask = np.isin(view.planes["support.u8"], (6, 7))
    n = summary["matched"]
    if (
        type(n) is not int
        or not 0 <= n <= mask.sum()
        or summary["extended"] != mask.sum()
        or summary["separation_m"] != THRESHOLD
    ):
        raise ValueError("invalid projection counts or change rule")
    ply = files["returns.ply"]
    prefix = header(n, view.manifest)
    if not ply.startswith(prefix) or len(ply) != len(prefix) + VERTEX.itemsize * n:
        raise ValueError("invalid projection vertices")
    rows = np.frombuffer(ply, VERTEX, offset=len(prefix))
    xyz = np.column_stack([rows[name] for name in "xyz"])
    bounds = np.asarray(fit["bounds_m"])
    ids = rows["fit_index"]
    u, v = rows["u"].astype(int), rows["v"].astype(int)
    pixel = v * w + u
    if (
        np.any(ids >= fit["points"])
        or len(np.unique(ids)) != len(ids)
        or not np.isfinite(xyz).all()
        or not ((xyz >= bounds[0]) & (xyz < bounds[1])).all()
        or np.any(u >= w)
        or np.any(v >= h)
        or np.any(np.diff(pixel) <= 0)
        or not mask[v, u].all()
    ):
        raise ValueError("invalid fit index, position or pixel association")
    z, uv, visible = project(xyz, view)
    est = view.z[v, u]
    if (
        not visible.all()
        or not np.array_equal(np.floor(uv).T, [u, v])
        or not np.allclose(z, rows["optical_z_m"], atol=1e-10, rtol=1e-12)
        or not np.array_equal(est, rows["estimated_z_m"])
    ):
        raise ValueError("a return does not project inside the stated pixel or optical depth")
    swap = abs(rows["optical_z_m"] - est) > THRESHOLD
    alternate = view.z.copy()
    alternate[v[swap], u[swap]] = rows["optical_z_m"][swap]
    if (
        not np.array_equal(rows["substitute"], swap)
        or summary["changed"] != swap.sum()
        or files["alternative.f32"] != alternate.tobytes()
    ):
        raise ValueError("the alternative depth or its coverage differs")
    if source is not None:
        compare_source(world, source, files["source.json"], view, mask, pixel, ids, xyz)
    return dict(
        world=summary["world"],
        version=summary["version"],
        view_json_sha256=view.manifest,
        extended=int(mask.sum()),
        matched=n,
        changed=int(swap.sum()),
        unmatched=int(mask.sum()) - n,
        original_view_checked=original is not None,
        original_points_checked=source is not None,
        nearest_checked=source is not None,
        max_numeric_difference_m=float(abs(z - rows["optical_z_m"]).max(initial=0)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--world", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--view", type=Path, help="optional exact original view ZIP")
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                verify(args.bundle, world=args.world, source=args.source, original=args.view), allow_nan=False
            )
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        OSError,
        BadZipFile,
    ) as e:
        raise SystemExit(str(e)) from e


if __name__ == "__main__":
    main()
