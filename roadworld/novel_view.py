"""Separate appearance completion from the raw observation and all geometry.

A camera can see beyond measured support. Classify the origin of every
pixel, and allow a bounded rendering-only continuation of neighbouring
colours. Nothing in this module writes a depth, wheel or occlusion input.
"""

from hashlib import sha256
from pathlib import Path
import numpy as np

METHOD = "roadworld.visual-continuation.v1"
CODE_SHA = sha256(Path(__file__).read_bytes()).hexdigest()
PAINT = {
    0: "missing",
    1: "renderer_or_measured_surface",
    2: "calibrated_rgb_on_geometry",
    3: "angular_sky",
    4: "context_estimate",
    5: "parallax_colour_only",
    6: "learned_without_guide_depth",
    7: "interpolated_without_depth",
    8: "vehicle_proxy",
    9: "learned_with_renderer_depth",
}
FILL = {0: "unchanged", 1: "image_space_interpolation", 2: "sky_continuation"}


def _continue(rgb, observed):
    # Normalised push-pull. Unknown bands receive colour at the nearest
    # pyramid level containing neighbours, without treating void as black.
    import cv2

    valid = observed.astype(np.float32)
    layer = np.dstack((rgb * valid[:, :, None], valid))
    stack = []
    while min(layer.shape[:2]) > 1 and len(stack) < 9:
        stack.append(layer)
        layer = cv2.pyrDown(layer)
    value = layer[:, :, :3] / np.maximum(layer[:, :, 3:], 1.0e-8)
    for level in reversed(stack):
        value = level[:, :, :3] + (1.0 - level[:, :, 3:]) * cv2.resize(
            value, level.shape[1::-1], interpolation=cv2.INTER_LINEAR
        )
    return np.clip(np.rint(value), 0, 255).astype(np.uint8)


def classify(source, *, learned=None, interpolated=None, actors=None, neural=False):
    """A visual source, not a probability. Original geometric support stays separate."""
    if source.dtype != np.uint8 or source.ndim != 2 or source.max() > 8:
        raise ValueError("unexpected ray support")
    codes = np.array([0, 9 if neural else 1, 2, 3, 1, 2, 4, 4, 5], np.uint8)[source]
    if learned is not None:
        if (
            interpolated is None
            or learned.shape != source.shape
            or interpolated.shape != source.shape
            or (
                learned.dtype != np.uint8
                or interpolated.dtype != np.uint8
                or (learned.astype(np.int16) + interpolated > 255).any()
            )
        ):
            raise ValueError("inconsistent mixture weights")
        codes[(source == 0) & (learned > 0)] = 6
        codes[(source == 0) & (interpolated > 0)] = 7
    if actors is not None:
        if actors.shape != source.shape:
            raise ValueError("unregistered vehicle mask")
        codes[actors != 0] = 8
    return codes


def complete(rgb, source, K, pose, *, blend=None, fill=None, actors=None, neural=False):
    """Return a fresh RGB array and two categorical uint8 maps.

    Existing projected observations, inferred model colour and vehicles are
    protected. Unknown sky is extended only above the optical horizon and
    when the image itself contains classified sky. No semantic guess is
    made for an entirely unseen direction.
    """
    import cv2

    if rgb.shape != (*source.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("mismatched camera and support")
    codes = classify(source, learned=blend, interpolated=fill, actors=actors, neural=neural)
    out = rgb.copy()
    inferred = np.zeros_like(codes)
    holes = codes == 0
    if not holes.any() or holes.all() or neural:
        return out, codes, inferred
    height, width = source.shape
    horizon = np.asarray(pose)[2, :3] @ np.linalg.inv(K)
    vertical = (
        horizon[0] * (np.arange(width)[None, :] + 0.5)
        + horizon[1] * (np.arange(height)[:, None] + 0.5)
        + horizon[2]
    )
    sky = codes == 3
    near = np.isin(codes, (1, 2, 4, 5))

    def distance(known):
        if not known.any():
            return np.full(source.shape, np.inf, np.float32)
        return cv2.distanceTransform((~known).astype(np.uint8), cv2.DIST_L2, 5)

    d_sky = distance(sky)
    d_near = distance(near)
    # Cap extension by angular scale instead of a dataset-specific crop.
    focal = float(min(K[0, 0], K[1, 1]))
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError("expected a calibrated perspective")
    upper = holes & (vertical > 0) & (d_sky < 0.25 * focal) & (d_sky <= d_near)
    lower = holes & ~upper & (d_near < 0.075 * focal)
    if not np.isin(codes, (2, 3, 4, 5, 6, 7, 9)).any():
        # A bare cloud has no sky labels. Never extrude an isolated pole or
        # the edge of a road across the outside of the scan. Restrict colour
        # to small interpolated patches surrounded by actual support.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
        boundary = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
        interior = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) <= max(
            4, 0.035 * focal
        )
        interior[boundary] = False
        lower &= interior[labels]
    for domain, use, label in ((near, lower, 1), (sky, upper, 2)):
        if use.any():
            estimate = _continue(rgb, domain)
            out[use] = estimate[use]
            inferred[use] = label
    return out, codes, inferred


def map_stats(codes, inferred, depth):
    if codes.shape != depth.shape or inferred.shape != codes.shape:
        raise ValueError("incompatible maps")
    count = codes.size
    if count == 0 or np.any((inferred != 0) & (codes != 0)) or inferred.max() > 2 or codes.max() > 9:
        raise ValueError("invalid rendering-only map")
    by_code = np.bincount(codes.ravel(), minlength=len(PAINT)).tolist()
    by_fill = np.bincount(inferred.ravel(), minlength=len(FILL)).tolist()
    background = codes != 8
    missing = (codes == 0) & (inferred == 0)
    return dict(
        total=count,
        source_pixels=by_code,
        completion_pixels=by_fill,
        background=int(background.sum()),
        vehicle=by_code[8],
        no_background_depth=int((background & ~np.isfinite(depth)).sum()),
        raw_void=by_code[0],
        left_blank=int(missing.sum()),
        display_inferred=by_fill[1] + by_fill[2],
        geometry_sha256=sha256(np.asarray(depth, dtype="<f4").tobytes()).hexdigest(),
    )


def metrics(reference, mask, rgb, complete_rgb, source, changed):
    """Per-domain errors without treating masked-out pixels as zeros."""
    if np.any(rgb[changed == 0] != complete_rgb[changed == 0]):
        raise ValueError("changed unmarked pixels")
    ret = {}
    for name, area in (
        ("static", mask == 1),
        ("sky", mask == 2),
        ("known", mask != 0),
        ("missing", (source == 0) & (mask != 0)),
        ("filled", (changed != 0) & (mask != 0)),
        ("unfilled", (source == 0) & (changed == 0) & (mask != 0)),
    ):
        subset = reference[area].astype(np.int16)

        def absolute(image):
            return int(abs(subset - image[area]).sum(dtype=np.int64))

        ret[name] = dict(pixels=len(subset), raw=absolute(rgb), finish=absolute(complete_rgb))
    return ret
